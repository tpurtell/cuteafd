#include "memory_failure.h"
#include "blas_owner.h"
#include "cuteafd_tts.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace {

constexpr uint64_t kAlign = 256;
constexpr uint64_t kBlasWorkspaceBytes = 4ULL << 20;
constexpr int kTileFrames = 16;
constexpr int kMaxTileSamples = kTileFrames * CUTEAFD_TTS_SAMPLES_PER_FRAME;  // 30,720
constexpr int64_t kGemmScratchFloats = 6291456;  // 24 MiB (holds max TransConv1d & im2col tiles)

// Model geometry constants (Qwen3-TTS-12Hz-0.6B-CustomVoice)
constexpr int kTalkerHidden = 1024;
constexpr int kTalkerIntermediate = 3072;
constexpr int kTalkerQHeads = 16;
constexpr int kTalkerKvHeads = 8;
constexpr int kTalkerHeadDim = 128;
constexpr int kTalkerVocab = 3072;
constexpr int kTextVocab = 151936;
constexpr int kTextHidden = 2048;
constexpr float kTalkerRmsEps = 1e-6f;
constexpr double kTalkerRopeTheta = 1000000.0;

constexpr int kCpVocab = 2048;
constexpr int kCpMaxPositions = 16;

constexpr int kRvqBins = 2048;
constexpr int kRvqDim = 256;
constexpr int kRvqOutDim = 512;
constexpr float kRvqEps = 1e-5f;

constexpr int kPreLatentDim = 1024;
constexpr int kPreHidden = 512;
constexpr int kPreIntermediate = 1024;
constexpr int kPreHeads = 16;
constexpr int kPreHeadDim = 64;
constexpr int kPreSwaWindow = 72;
constexpr float kPreRmsEps = 1e-5f;
constexpr double kPreRopeTheta = 10000.0;

constexpr int kDecRates[CUTEAFD_TTS_DECODER_BLOCKS] = {8, 5, 4, 3};
constexpr int kDecInCh[CUTEAFD_TTS_DECODER_BLOCKS] = {1536, 768, 384, 192};
constexpr int kDecOutCh[CUTEAFD_TTS_DECODER_BLOCKS] = {768, 384, 192, 96};
constexpr int kResDilations[CUTEAFD_TTS_RESUNITS_PER_BLOCK] = {1, 3, 9};

inline uint64_t align256(uint64_t n) { return (n + (kAlign - 1)) & ~(kAlign - 1); }

__device__ __forceinline__ float tts_bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t tts_f32_to_bf16(float v) {
  const uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16);
}

__device__ __forceinline__ float tts_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float tts_gelu_exact(float x) {
  // Exact PyTorch nn.GELU(approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float tts_warp_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ double tts_splitmix64_uniform(uint64_t seed, uint64_t counter) {
  uint64_t z = seed ^ (counter * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  // Top 53 bits mapped to [0, 1)
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------------------
// Standalone & internal CUDA kernels (all buffer offsets in int64_t)
// ---------------------------------------------------------------------------

__global__ void tts_rope_neox_bf16_kernel(uint16_t* x, int32_t seq_len, int32_t num_heads,
                                          int32_t head_dim, int32_t pos_offset, double theta) {
  const int32_t half = head_dim / 2;
  const int64_t total = static_cast<int64_t>(seq_len) * num_heads * half;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t i = static_cast<int32_t>(idx % half);
  const int64_t head_row = idx / half;
  const int32_t h = static_cast<int32_t>(head_row % num_heads);
  const int32_t t = static_cast<int32_t>(head_row / num_heads);
  const int32_t pos = pos_offset + t;

  const double inv_freq = pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
  const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
  const float c = cosf(angle);
  const float s = sinf(angle);

  const int64_t base = (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  const float x0 = tts_bf16_to_f32(x[base + i]);
  const float x1 = tts_bf16_to_f32(x[base + i + half]);
  x[base + i] = tts_f32_to_bf16(x0 * c - x1 * s);
  x[base + i + half] = tts_f32_to_bf16(x1 * c + x0 * s);
}

__global__ void tts_rope_neox_f32_kernel(float* x, int32_t seq_len, int32_t num_heads,
                                         int32_t head_dim, int32_t pos_offset, double theta) {
  const int32_t half = head_dim / 2;
  const int64_t total = static_cast<int64_t>(seq_len) * num_heads * half;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t i = static_cast<int32_t>(idx % half);
  const int64_t head_row = idx / half;
  const int32_t h = static_cast<int32_t>(head_row % num_heads);
  const int32_t t = static_cast<int32_t>(head_row / num_heads);
  const int32_t pos = pos_offset + t;

  const double inv_freq = pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
  const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
  const float c = cosf(angle);
  const float s = sinf(angle);

  const int64_t base = (static_cast<int64_t>(t) * num_heads + h) * head_dim;
  const float x0 = x[base + i];
  const float x1 = x[base + i + half];
  x[base + i] = x0 * c - x1 * s;
  x[base + i + half] = x1 * c + x0 * s;
}

__global__ void tts_rmsnorm_bf16_kernel(const uint16_t* x, const uint16_t* w, uint16_t* out,
                                        int32_t rows, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * dim;

  float sq = 0.0f;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = tts_bf16_to_f32(x[base + i]);
    sq += v * v;
  }
  __shared__ float s_partial[8];
  sq = tts_warp_sum(sq);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_partial[warp] = sq;
  __syncthreads();
  float total_sq = 0.0f;
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    total_sq = (lane < nwarps) ? s_partial[lane] : 0.0f;
    total_sq = tts_warp_sum(total_sq);
    if (lane == 0) s_partial[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_partial[0];
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = tts_bf16_to_f32(x[base + i]) * inv;
    out[base + i] = tts_f32_to_bf16(v * tts_bf16_to_f32(w[i]));
  }
}

__global__ void tts_rmsnorm_f32_kernel(const float* x, const float* w, float* out,
                                       int32_t rows, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * dim;

  float sq = 0.0f;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = x[base + i];
    sq += v * v;
  }
  __shared__ float s_partial[8];
  sq = tts_warp_sum(sq);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_partial[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float t = (lane < nwarps) ? s_partial[lane] : 0.0f;
    t = tts_warp_sum(t);
    if (lane == 0) s_partial[0] = rsqrtf(t / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_partial[0];
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    out[base + i] = x[base + i] * inv * w[i];
  }
}

// Per-head QK RMSNorm + NeoX rotate_half RoPE + KV cache store (64-bit offsets).
// One block of 64 threads (= head_dim / 2 for head_dim=128) per (t, head_idx) across Q + K + V.
__global__ void tts_qk_rmsnorm_rope_kv_bf16_kernel(
    uint16_t* q, uint16_t* k, const uint16_t* v,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    uint16_t* k_cache, uint16_t* v_cache,
    int32_t seq_len, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float rms_eps, double rope_theta) {
  const int32_t total_heads = num_q_heads + 2 * num_kv_heads;
  const int32_t t = blockIdx.y;
  const int32_t slot = blockIdx.x;
  if (t >= seq_len || slot >= total_heads) return;

  const int32_t half = head_dim / 2;
  const int32_t i = threadIdx.x;
  if (i >= half) return;

  // V copy lane: slot in [num_q_heads + num_kv_heads, total_heads)
  if (slot >= num_q_heads + num_kv_heads) {
    const int32_t kv_h = slot - (num_q_heads + num_kv_heads);
    const int64_t src_base = (static_cast<int64_t>(t) * num_kv_heads + kv_h) * head_dim;
    const int64_t dst_base = (static_cast<int64_t>(pos_offset + t) * num_kv_heads + kv_h) * head_dim;
    v_cache[dst_base + i] = v[src_base + i];
    v_cache[dst_base + i + half] = v[src_base + i + half];
    return;
  }

  const bool is_q = slot < num_q_heads;
  const int32_t h = is_q ? slot : (slot - num_q_heads);
  const int32_t n_heads = is_q ? num_q_heads : num_kv_heads;
  uint16_t* src = is_q ? q : k;
  const uint16_t* nw = is_q ? q_norm_w : k_norm_w;

  const int64_t base = (static_cast<int64_t>(t) * n_heads + h) * head_dim;
  const float raw0 = tts_bf16_to_f32(src[base + i]);
  const float raw1 = tts_bf16_to_f32(src[base + i + half]);

  // RMSNorm over head_dim (2 warps for head_dim=128)
  float sq = raw0 * raw0 + raw1 * raw1;
  sq = tts_warp_sum(sq);
  __shared__ float s_sq[8];
  const int warp = i >> 5;
  const int lane = i & 31;
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  float sum_sq = 0.0f;
  const int nwarps = (half + 31) >> 5;
  for (int w = 0; w < nwarps; ++w) sum_sq += s_sq[w];
  const float inv = rsqrtf(sum_sq / static_cast<float>(head_dim) + rms_eps);

  const float x0 = raw0 * inv * tts_bf16_to_f32(nw[i]);
  const float x1 = raw1 * inv * tts_bf16_to_f32(nw[i + half]);

  const int32_t pos = pos_offset + t;
  const double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
  const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
  const float c = cosf(angle);
  const float s = sinf(angle);

  const uint16_t y0 = tts_f32_to_bf16(x0 * c - x1 * s);
  const uint16_t y1 = tts_f32_to_bf16(x1 * c + x0 * s);

  if (is_q) {
    src[base + i] = y0;
    src[base + i + half] = y1;
  } else {
    const int64_t dst_base = (static_cast<int64_t>(pos_offset + t) * num_kv_heads + h) * head_dim;
    k_cache[dst_base + i] = y0;
    k_cache[dst_base + i + half] = y1;
  }
}

// Causal GQA attention (16Q/8KV, head_dim=128, BF16 KV, exact F32 online softmax).
// 1 warp (32 threads) per (q_row, q_head); each lane holds 4 contiguous dims via uint2 loads.
__global__ void tts_gqa_bf16_kernel(const uint16_t* q, const uint16_t* k_cache,
                                    const uint16_t* v_cache, uint16_t* out,
                                    int32_t q_len, int32_t pos_offset,
                                    int32_t num_q_heads, int32_t num_kv_heads,
                                    int32_t head_dim) {
  const int32_t q_head = blockIdx.x;
  const int32_t q_row = blockIdx.y;
  const int32_t lane = threadIdx.x;  // 0..31
  if (q_row >= q_len || q_head >= num_q_heads || head_dim != 128) return;

  const int32_t group_size = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / group_size;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const int64_t q_base = (static_cast<int64_t>(q_row) * num_q_heads + q_head) * head_dim +
                         static_cast<int64_t>(lane) * 4;
  const uint2 q_pack = *reinterpret_cast<const uint2*>(q + q_base);
  const float q0 = tts_bf16_to_f32(static_cast<uint16_t>(q_pack.x & 0xffffu)) * scale;
  const float q1 = tts_bf16_to_f32(static_cast<uint16_t>(q_pack.x >> 16)) * scale;
  const float q2 = tts_bf16_to_f32(static_cast<uint16_t>(q_pack.y & 0xffffu)) * scale;
  const float q3 = tts_bf16_to_f32(static_cast<uint16_t>(q_pack.y >> 16)) * scale;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m = -CUDART_INF_F;
  float l = 0.0f;

  const int32_t kv_end = pos_offset + q_row;
  const int64_t kv_row_stride = static_cast<int64_t>(num_kv_heads) * head_dim;
  const int64_t kv_head_lane_off = static_cast<int64_t>(kv_head) * head_dim +
                                   static_cast<int64_t>(lane) * 4;

  for (int32_t kv_pos = 0; kv_pos <= kv_end; ++kv_pos) {
    const int64_t kv_off = static_cast<int64_t>(kv_pos) * kv_row_stride + kv_head_lane_off;
    const uint2 k_pack = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const float k0 = tts_bf16_to_f32(static_cast<uint16_t>(k_pack.x & 0xffffu));
    const float k1 = tts_bf16_to_f32(static_cast<uint16_t>(k_pack.x >> 16));
    const float k2 = tts_bf16_to_f32(static_cast<uint16_t>(k_pack.y & 0xffffu));
    const float k3 = tts_bf16_to_f32(static_cast<uint16_t>(k_pack.y >> 16));

    float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
    const float score = tts_warp_sum(dot);

    const float m_new = fmaxf(m, score);
    const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
    const float p = expf(score - m_new);
    l = l * alpha + p;

    const uint2 v_pack = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const float v0 = tts_bf16_to_f32(static_cast<uint16_t>(v_pack.x & 0xffffu));
    const float v1 = tts_bf16_to_f32(static_cast<uint16_t>(v_pack.x >> 16));
    const float v2 = tts_bf16_to_f32(static_cast<uint16_t>(v_pack.y & 0xffffu));
    const float v3 = tts_bf16_to_f32(static_cast<uint16_t>(v_pack.y >> 16));

    acc0 = acc0 * alpha + p * v0;
    acc1 = acc1 * alpha + p * v1;
    acc2 = acc2 * alpha + p * v2;
    acc3 = acc3 * alpha + p * v3;
    m = m_new;
  }

  const float inv_l = 1.0f / l;
  uint2 out_pack;
  out_pack.x = static_cast<uint32_t>(tts_f32_to_bf16(acc0 * inv_l)) |
               (static_cast<uint32_t>(tts_f32_to_bf16(acc1 * inv_l)) << 16);
  out_pack.y = static_cast<uint32_t>(tts_f32_to_bf16(acc2 * inv_l)) |
               (static_cast<uint32_t>(tts_f32_to_bf16(acc3 * inv_l)) << 16);
  *reinterpret_cast<uint2*>(out + q_base) = out_pack;
}

// Causal SWA=72 MHA (16Q/16KV, head_dim=64, explicit F32).
// Exact HF transformers sliding_window_overlay: kv_pos in [max(0, q_pos - window + 1), q_pos].
__global__ void tts_swa_mha_f32_kernel(const float* q, const float* k, const float* v, float* out,
                                       int32_t seq_len, int32_t num_heads, int32_t head_dim,
                                       int32_t sliding_window) {
  const int32_t head = blockIdx.x;
  const int32_t q_row = blockIdx.y;
  const int32_t lane = threadIdx.x;  // 0..31
  if (q_row >= seq_len || head >= num_heads || head_dim != 64) return;

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int64_t row_stride = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t head_lane_off = static_cast<int64_t>(head) * head_dim + static_cast<int64_t>(lane) * 2;
  const int64_t q_off = static_cast<int64_t>(q_row) * row_stride + head_lane_off;

  const float2 qv = *reinterpret_cast<const float2*>(q + q_off);
  const float q0 = qv.x * scale;
  const float q1 = qv.y * scale;

  float acc0 = 0.0f, acc1 = 0.0f;
  float m = -CUDART_INF_F;
  float l = 0.0f;

  const int32_t kv_start = (sliding_window > 0 && q_row >= sliding_window)
                               ? (q_row - sliding_window + 1)
                               : 0;
  for (int32_t kv_pos = kv_start; kv_pos <= q_row; ++kv_pos) {
    const int64_t kv_off = static_cast<int64_t>(kv_pos) * row_stride + head_lane_off;
    const float2 kv = *reinterpret_cast<const float2*>(k + kv_off);
    const float score = tts_warp_sum(q0 * kv.x + q1 * kv.y);

    const float m_new = fmaxf(m, score);
    const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
    const float p = expf(score - m_new);
    l = l * alpha + p;

    const float2 vv = *reinterpret_cast<const float2*>(v + kv_off);
    acc0 = acc0 * alpha + p * vv.x;
    acc1 = acc1 * alpha + p * vv.y;
    m = m_new;
  }

  const float inv_l = 1.0f / l;
  float2 ov;
  ov.x = acc0 * inv_l;
  ov.y = acc1 * inv_l;
  *reinterpret_cast<float2*>(out + q_off) = ov;
}

__global__ void tts_add_bias_silu_bf16_kernel(uint16_t* x, const uint16_t* bias,
                                              int32_t rows, int32_t dim, int32_t apply_silu) {
  const int64_t total = static_cast<int64_t>(rows) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % dim);
  float v = tts_bf16_to_f32(x[idx]) + tts_bf16_to_f32(bias[col]);
  if (apply_silu) v = tts_silu(v);
  x[idx] = tts_f32_to_bf16(v);
}

__global__ void tts_silu_mul_bf16_kernel(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                                         int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float g = tts_bf16_to_f32(gate[idx]);
  const float u = tts_bf16_to_f32(up[idx]);
  out[idx] = tts_f32_to_bf16(tts_silu(g) * u);
}

__global__ void tts_silu_mul_f32_kernel(const float* gate, const float* up, float* out,
                                        int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = tts_silu(gate[idx]) * up[idx];
}

__global__ void tts_residual_add_bf16_kernel(uint16_t* dst, const uint16_t* src, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = tts_f32_to_bf16(tts_bf16_to_f32(dst[idx]) + tts_bf16_to_f32(src[idx]));
}

__global__ void tts_layerscale_residual_f32_kernel(float* dst, const float* src,
                                                   const float* scale, int32_t rows, int32_t dim) {
  const int64_t total = static_cast<int64_t>(rows) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % dim);
  dst[idx] += src[idx] * scale[col];
}

__global__ void tts_add_bias_f32_kernel(float* x, const float* bias, int32_t rows, int32_t dim) {
  const int64_t total = static_cast<int64_t>(rows) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % dim);
  x[idx] += bias[col];
}

__global__ void tts_add_bias_gelu_f32_kernel(float* x, const float* bias, int32_t rows,
                                             int32_t dim) {
  const int64_t total = static_cast<int64_t>(rows) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t col = static_cast<int32_t>(idx % dim);
  x[idx] = tts_gelu_exact(x[idx] + bias[col]);
}

__global__ void tts_add_f32_kernel(float* dst, const float* src, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] += src[idx];
}

__global__ void tts_bf16_to_f32_kernel(const uint16_t* src, float* dst, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = tts_bf16_to_f32(src[idx]);
}

__global__ void tts_f32_to_bf16_kernel(const float* src, uint16_t* dst, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = tts_f32_to_bf16(src[idx]);
}

__global__ void tts_embed_gather_bf16_kernel(const uint16_t* table, const int32_t* ids,
                                             uint16_t* out, int32_t count, int32_t dim,
                                             int32_t vocab_size) {
  const int64_t total = static_cast<int64_t>(count) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t row = static_cast<int32_t>(idx / dim);
  const int32_t col = static_cast<int32_t>(idx % dim);
  int32_t id = ids[row];
  if (id < 0 || id >= vocab_size) id = 0;
  out[idx] = table[static_cast<int64_t>(id) * dim + col];
}

// Assemble exact non_streaming_mode=True Talker prefill embeddings:
// projected_text layout (length = 6 + text_len):
//   [0]=tts_bos, [1]=tts_eos, [2]=tts_pad, [3..5]=role[0..2], [6..6+text_len-1]=text[0..text_len-1]
// Output prefill layout (length = 6 + meta_len + text_len):
//   pos 0..2                       : role[0..2] (text only)
//   pos 3..3+meta_len-1            : tts_pad + codec_embed(meta_codec[i])
//   pos 3+meta_len                 : tts_bos + codec_embed(codec_pad)
//   pos 3+meta_len+1..+text_len    : text[j] + codec_embed(codec_pad)
//   pos 4+meta_len+text_len        : tts_eos + codec_embed(codec_pad)
//   pos 5+meta_len+text_len        : tts_pad + codec_embed(codec_bos)
__global__ void tts_assemble_prefill_bf16_kernel(
    const uint16_t* projected_text, const uint16_t* codec_table,
    const int32_t* meta_codec_ids, int32_t meta_len, int32_t text_len,
    int32_t codec_pad_id, int32_t codec_bos_id,
    uint16_t* out_embeds, int32_t dim) {
  const int32_t prefill_len = 6 + meta_len + text_len;
  const int64_t total = static_cast<int64_t>(prefill_len) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t pos = static_cast<int32_t>(idx / dim);
  const int32_t col = static_cast<int32_t>(idx % dim);

  int32_t text_row = 2;  // default tts_pad
  int32_t codec_id = -1;
  if (pos < 3) {
    text_row = 3 + pos;  // role[pos]
    codec_id = -1;       // text only
  } else if (pos < 3 + meta_len) {
    text_row = 2;  // tts_pad
    codec_id = meta_codec_ids[pos - 3];
  } else if (pos == 3 + meta_len) {
    text_row = 0;  // tts_bos
    codec_id = codec_pad_id;
  } else if (pos < 4 + meta_len + text_len) {
    text_row = 6 + (pos - (4 + meta_len));  // text[j]
    codec_id = codec_pad_id;
  } else if (pos == 4 + meta_len + text_len) {
    text_row = 1;  // tts_eos
    codec_id = codec_pad_id;
  } else {
    text_row = 2;  // tts_pad
    codec_id = codec_bos_id;
  }

  float val = tts_bf16_to_f32(projected_text[static_cast<int64_t>(text_row) * dim + col]);
  if (codec_id >= 0 && codec_id < kTalkerVocab) {
    val += tts_bf16_to_f32(codec_table[static_cast<int64_t>(codec_id) * dim + col]);
  }
  out_embeds[idx] = tts_f32_to_bf16(val);
}

// Assemble next Talker step input embedding:
// sum(talker_codec_embed(c0), cp_codec_embed[0..14](c1..c15)) + tts_pad_embed
struct TtsCpEmbedTables {
  const uint16_t* tables[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];
};

__global__ void tts_sum_codec_plus_pad_bf16_kernel(
    const uint16_t* talker_codec_table, TtsCpEmbedTables cp_tables,
    const uint16_t* tts_pad_embed, const int32_t* frame_codes,
    uint16_t* out_embed, int32_t dim) {
  const int32_t col = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= dim) return;

  const int32_t c0 = frame_codes[0];
  float sum = tts_bf16_to_f32(talker_codec_table[static_cast<int64_t>(c0) * dim + col]);
  for (int k = 0; k < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++k) {
    const int32_t ck = frame_codes[k + 1];
    sum += tts_bf16_to_f32(cp_tables.tables[k][static_cast<int64_t>(ck) * dim + col]);
  }
  sum += tts_bf16_to_f32(tts_pad_embed[col]);
  out_embed[col] = tts_f32_to_bf16(sum);
}

// Assemble Code Predictor 2-token prefill: [past_hidden, talker_codec_embed(c0)]
__global__ void tts_assemble_cp_prefill_bf16_kernel(
    const uint16_t* past_hidden, const uint16_t* talker_codec_table,
    const int32_t* c0_ptr, uint16_t* out_2x_embed, int32_t dim) {
  const int32_t col = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= dim) return;
  const int32_t c0 = *c0_ptr;
  out_2x_embed[col] = past_hidden[col];
  out_2x_embed[static_cast<int64_t>(dim) + col] =
      talker_codec_table[static_cast<int64_t>(c0) * dim + col];
}

// Exact codebook-0 and sub-codebook GPU sampler (1 block of 256 threads, vocab <= 3072).
// - Codebook 0: sign-aware HF repetition_penalty via seen_mask[vocab], suppress [2048..3072)\{eos},
//   min_new_tokens=2 EOS suppression on frames 0..1.
// - Codebooks 1..15: no repetition penalty, no suppression, independent RNG key (seed, frame*16+k).
__global__ void tts_sample_kernel(
    const float* logits_f32, uint8_t* seen_mask, int32_t* out_token,
    int32_t vocab_size, int32_t is_codebook0, int32_t codec_eos_id,
    uint32_t frame_idx, uint32_t codebook_idx, uint32_t min_new_tokens,
    float repetition_penalty, uint32_t do_sample, float temperature,
    uint32_t top_k, float top_p, uint64_t utterance_seed) {
  constexpr int kThreads = 256;
  constexpr int kMaxVocab = 3072;
  constexpr int kMaxTopK = 128;

  __shared__ float s_logits[kMaxVocab];
  __shared__ int32_t s_order[kMaxVocab];
  __shared__ float s_max_val[kThreads];
  __shared__ int32_t s_max_idx[kThreads];
  __shared__ float s_cand_val[kMaxTopK];
  __shared__ int32_t s_cand_idx[kMaxTopK];

  const int tid = threadIdx.x;
  // 1. Load + repetition penalty + suppression + temperature
  const bool apply_temp = (do_sample != 0 && temperature > 0.0f);
  for (int v = tid; v < vocab_size; v += kThreads) {
    float val = logits_f32[v];
    if (is_codebook0) {
      if (seen_mask != nullptr && repetition_penalty != 1.0f && seen_mask[v] != 0) {
        val = (val > 0.0f) ? (val / repetition_penalty) : (val * repetition_penalty);
      }
      if (v >= 2048 && v != codec_eos_id) {
        val = -CUDART_INF_F;
      }
      if (frame_idx < min_new_tokens && v == codec_eos_id) {
        val = -CUDART_INF_F;
      }
    }
    if (apply_temp && isfinite(val)) {
      val /= temperature;
    }
    s_logits[v] = val;
  }
  __syncthreads();

  auto block_argmax = [&](float& best_val_out, int32_t& best_idx_out) {
    float local_val = -CUDART_INF_F;
    int32_t local_idx = vocab_size;
    for (int v = tid; v < vocab_size; v += kThreads) {
      const float val = s_logits[v];
      if (val > local_val || (val == local_val && v < local_idx)) {
        local_val = val;
        local_idx = v;
      }
    }
    s_max_val[tid] = local_val;
    s_max_idx[tid] = local_idx;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const float other_v = s_max_val[tid + stride];
        const int32_t other_i = s_max_idx[tid + stride];
        if (other_v > s_max_val[tid] ||
            (other_v == s_max_val[tid] && other_i < s_max_idx[tid])) {
          s_max_val[tid] = other_v;
          s_max_idx[tid] = other_i;
        }
      }
      __syncthreads();
    }
    best_val_out = s_max_val[0];
    best_idx_out = s_max_idx[0];
  };

  // Greedy path (or temperature <= 0)
  if (!apply_temp) {
    float bv;
    int32_t bi;
    block_argmax(bv, bi);
    if (tid == 0) {
      if (bi >= vocab_size) bi = 0;
      *out_token = bi;
      if (is_codebook0 && seen_mask != nullptr && bi < vocab_size) {
        seen_mask[bi] = 1;
      }
    }
    return;
  }

  // Stochastic path: extract exact top-K candidates in descending order when top_k in [1, kMaxTopK]
  int32_t k = static_cast<int32_t>(top_k);
  if (k <= 0 || k > vocab_size) k = vocab_size;

  if (k <= kMaxTopK) {
    int32_t found = 0;
    for (int step = 0; step < k; ++step) {
      float bv;
      int32_t bi;
      block_argmax(bv, bi);
      if (!isfinite(bv) || bi >= vocab_size) {
        break;
      }
      if (tid == 0) {
        s_cand_val[step] = bv;
        s_cand_idx[step] = bi;
        s_logits[bi] = -CUDART_INF_F;
      }
      found = step + 1;
      __syncthreads();
    }
    if (tid == 0) {
      int32_t chosen = 0;
      if (found > 0) {
        const float max_v = s_cand_val[0];
        double probs[kMaxTopK];
        double sum = 0.0;
        for (int i = 0; i < found; ++i) {
          probs[i] = exp(static_cast<double>(s_cand_val[i] - max_v));
          sum += probs[i];
        }
        int keep = found;
        if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
          double cum = 0.0;
          keep = 1;
          for (int i = 0; i < found; ++i) {
            const double p = probs[i] / sum;
            cum += p;
            keep = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
          }
          sum = 0.0;
          for (int i = 0; i < keep; ++i) sum += probs[i];
        }
        const uint64_t counter = static_cast<uint64_t>(frame_idx) * 16ULL + codebook_idx;
        const double u = tts_splitmix64_uniform(utterance_seed, counter) * sum;
        double acc = 0.0;
        chosen = s_cand_idx[keep - 1];
        for (int i = 0; i < keep; ++i) {
          acc += probs[i];
          if (u < acc) {
            chosen = s_cand_idx[i];
            break;
          }
        }
      }
      *out_token = chosen;
      if (is_codebook0 && seen_mask != nullptr && chosen < vocab_size) {
        seen_mask[chosen] = 1;
      }
    }
    return;
  }

  // General path for large top_k (> 128) or top_k == 0: honors BOTH top_k and top_p exactly.
  float max_v;
  int32_t max_i;
  block_argmax(max_v, max_i);
  if (tid == 0) {
    int32_t chosen = (max_i < vocab_size) ? max_i : 0;
    if (isfinite(max_v)) {
      int n_finite = 0;
      for (int v = 0; v < vocab_size; ++v) {
        if (isfinite(s_logits[v])) {
          s_order[n_finite++] = v;
        }
      }
      const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
      if (n_finite > 0 && k >= n_finite && !use_top_p) {
        double sum = 0.0;
        for (int i = 0; i < n_finite; ++i) {
          sum += exp(static_cast<double>(s_logits[s_order[i]] - max_v));
        }
        const uint64_t counter = static_cast<uint64_t>(frame_idx) * 16ULL + codebook_idx;
        const double u = tts_splitmix64_uniform(utterance_seed, counter) * sum;
        double acc = 0.0;
        chosen = s_order[n_finite - 1];
        for (int i = 0; i < n_finite; ++i) {
          acc += exp(static_cast<double>(s_logits[s_order[i]] - max_v));
          if (u < acc) {
            chosen = s_order[i];
            break;
          }
        }
      } else if (n_finite > 0) {
        // In-place iterative min-heap heapsort into descending (logit, -id) order.
        auto is_worse = [&](int32_t a, int32_t b) {
          const float va = s_logits[a];
          const float vb = s_logits[b];
          return (va < vb) || (va == vb && a > b);
        };
        auto sift_down = [&](int start, int len) {
          int root = start;
          while (true) {
            const int left = root * 2 + 1;
            if (left >= len) break;
            int worst = root;
            if (is_worse(s_order[left], s_order[worst])) worst = left;
            const int right = left + 1;
            if (right < len && is_worse(s_order[right], s_order[worst])) worst = right;
            if (worst == root) break;
            const int32_t tmp = s_order[root];
            s_order[root] = s_order[worst];
            s_order[worst] = tmp;
            root = worst;
          }
        };
        for (int start = (n_finite - 2) / 2; start >= 0; --start) {
          sift_down(start, n_finite);
        }
        for (int end = n_finite - 1; end > 0; --end) {
          const int32_t tmp = s_order[0];
          s_order[0] = s_order[end];
          s_order[end] = tmp;
          sift_down(0, end);
        }

        int keep = (k < n_finite) ? k : n_finite;
        const float top_v = s_logits[s_order[0]];
        double sum = 0.0;
        for (int i = 0; i < keep; ++i) {
          sum += exp(static_cast<double>(s_logits[s_order[i]] - top_v));
        }
        if (use_top_p && sum > 0.0) {
          double cum = 0.0;
          int p_keep = 1;
          for (int i = 0; i < keep; ++i) {
            cum += exp(static_cast<double>(s_logits[s_order[i]] - top_v)) / sum;
            p_keep = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
          }
          keep = p_keep;
          sum = 0.0;
          for (int i = 0; i < keep; ++i) {
            sum += exp(static_cast<double>(s_logits[s_order[i]] - top_v));
          }
        }
        const uint64_t counter = static_cast<uint64_t>(frame_idx) * 16ULL + codebook_idx;
        const double u = tts_splitmix64_uniform(utterance_seed, counter) * sum;
        double acc = 0.0;
        chosen = s_order[keep - 1];
        for (int i = 0; i < keep; ++i) {
          acc += exp(static_cast<double>(s_logits[s_order[i]] - top_v));
          if (u < acc) {
            chosen = s_order[i];
            break;
          }
        }
      }
    }
    *out_token = chosen;
    if (is_codebook0 && seen_mask != nullptr && chosen < vocab_size) {
      seen_mask[chosen] = 1;
    }
  }
}

// ---------------------------------------------------------------------------
// 12Hz Speech Tokenizer Decoder Kernels (Explicit F32)
// ---------------------------------------------------------------------------

// Fused RVQ lookup (zero expanded codebook cache!):
// Computes embedding_sum[code, d] / fmaxf(cluster_usage[code], 1e-5f) inline.
struct TtsRvqRestPtrs {
  const float* embedding_sum[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];
  const float* cluster_usage[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];
};

__global__ void tts_rvq_lookup_first_f32_kernel(
    const int32_t* codes, const float* emb_sum, const float* usage,
    float* out_256, int32_t num_frames) {
  const int64_t total = static_cast<int64_t>(num_frames) * kRvqDim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / kRvqDim);
  const int32_t d = static_cast<int32_t>(idx % kRvqDim);
  int32_t c = codes[static_cast<int64_t>(t) * CUTEAFD_TTS_NUM_CODE_GROUPS + 0];
  if (c < 0 || c >= kRvqBins) c = 0;
  const float u = fmaxf(usage[c], kRvqEps);
  out_256[idx] = emb_sum[static_cast<int64_t>(c) * kRvqDim + d] / u;
}

__global__ void tts_rvq_lookup_rest_sum_f32_kernel(
    const int32_t* codes, TtsRvqRestPtrs ptrs,
    float* out_256, int32_t num_frames) {
  const int64_t total = static_cast<int64_t>(num_frames) * kRvqDim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t t = static_cast<int32_t>(idx / kRvqDim);
  const int32_t d = static_cast<int32_t>(idx % kRvqDim);
  float acc = 0.0f;
  for (int q = 0; q < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++q) {
    int32_t c = codes[static_cast<int64_t>(t) * CUTEAFD_TTS_NUM_CODE_GROUPS + (q + 1)];
    if (c < 0 || c >= kRvqBins) c = 0;
    const float u = fmaxf(ptrs.cluster_usage[q][c], kRvqEps);
    acc += ptrs.embedding_sum[q][static_cast<int64_t>(c) * kRvqDim + d] / u;
  }
  out_256[idx] = acc;
}

// Causal Conv1d im2col reading from [hist(pad, in_c); x(T, in_c)] into col[chunk_t, in_c * k].
// Weight layout is native PyTorch [out_c, in_c, k] -> inner index is ic * k + j!
__global__ void tts_causal_im2col_f32_kernel(
    const float* hist, const float* x, float* col,
    int32_t t0, int32_t chunk_t, int32_t in_c, int32_t k, int32_t dilation) {
  const int32_t pad = (k - 1) * dilation;
  const int64_t row_cols = static_cast<int64_t>(in_c) * k;
  const int64_t total = static_cast<int64_t>(chunk_t) * row_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t local_t = static_cast<int32_t>(idx / row_cols);
  const int32_t rem = static_cast<int32_t>(idx % row_cols);
  const int32_t ic = rem / k;
  const int32_t j = rem % k;

  const int32_t src_t = (t0 + local_t) - (k - 1 - j) * dilation;
  float val = 0.0f;
  if (src_t >= 0) {
    val = x[static_cast<int64_t>(src_t) * in_c + ic];
  } else if (hist != nullptr) {
    val = hist[static_cast<int64_t>(pad + src_t) * in_c + ic];
  }
  col[idx] = val;
}

// Race-free causal history update from old_hist[pad, c] + x[T, c] -> new_hist[pad, c].
__global__ void tts_update_history_f32_kernel(
    const float* old_hist, const float* x, float* new_hist,
    int32_t pad, int32_t seq_len, int32_t channels) {
  const int64_t total = static_cast<int64_t>(pad) * channels;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t i = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t src = seq_len + i;
  if (src < pad) {
    new_hist[idx] = old_hist[static_cast<int64_t>(src) * channels + c];
  } else {
    new_hist[idx] = x[static_cast<int64_t>(src - pad) * channels + c];
  }
}

// Depthwise CausalConv1d(C, C, k=7, groups=C, dilation=1) for ConvNeXtBlock.
__global__ void tts_causal_dwconv7_f32_kernel(
    const float* hist, const float* x, const float* weight, const float* bias,
    float* out, int32_t seq_len, int32_t channels) {
  constexpr int kK = 7;
  constexpr int kPad = 6;
  const int64_t total = static_cast<int64_t>(seq_len) * channels;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t t = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int64_t w_base = static_cast<int64_t>(c) * kK;
  float acc = bias[c];
#pragma unroll
  for (int j = 0; j < kK; ++j) {
    const int32_t src_t = t - (kK - 1 - j);
    float xv = 0.0f;
    if (src_t >= 0) {
      xv = x[static_cast<int64_t>(src_t) * channels + c];
    } else if (hist != nullptr) {
      xv = hist[static_cast<int64_t>(kPad + src_t) * channels + c];
    }
    acc = fmaf(xv, weight[w_base + j], acc);
  }
  out[idx] = acc;
}

// LayerNorm(dim, eps=1e-6) in F32 for ConvNeXtBlock.
__global__ void tts_layernorm_f32_kernel(const float* x, const float* w, const float* b,
                                         float* out, int32_t rows, int32_t dim, float eps) {
  const int32_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t base = static_cast<int64_t>(row) * dim;

  float sum = 0.0f;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) sum += x[base + i];
  __shared__ float s_buf[8];
  __shared__ float s_mean;
  __shared__ float s_inv;
  sum = tts_warp_sum(sum);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_buf[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float t = (lane < nwarps) ? s_buf[lane] : 0.0f;
    t = tts_warp_sum(t);
    if (lane == 0) s_mean = t / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = s_mean;

  float var = 0.0f;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = x[base + i] - mean;
    var += d * d;
  }
  var = tts_warp_sum(var);
  if (lane == 0) s_buf[warp] = var;
  __syncthreads();
  if (warp == 0) {
    const int nwarps = blockDim.x >> 5;
    float t = (lane < nwarps) ? s_buf[lane] : 0.0f;
    t = tts_warp_sum(t);
    if (lane == 0) s_inv = rsqrtf(t / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    out[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
  }
}

// CausalTransConv1d scatter for k == s (upsample 2x):
// Z has shape [T, out_c * s]; out[q*s + r, oc] = bias[oc] + Z[q, oc*s + r].
__global__ void tts_transconv_ks_scatter_f32_kernel(
    const float* z, const float* bias, float* out,
    int32_t in_len, int32_t out_c, int32_t stride) {
  const int64_t out_len = static_cast<int64_t>(in_len) * stride;
  const int64_t total = out_len * out_c;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int64_t out_t = idx / out_c;
  const int32_t oc = static_cast<int32_t>(idx % out_c);
  const int64_t q = out_t / stride;
  const int32_t r = static_cast<int32_t>(out_t % stride);

  const int64_t z_row_stride = static_cast<int64_t>(out_c) * stride;
  out[idx] = bias[oc] + z[q * z_row_stride + static_cast<int64_t>(oc) * stride + r];
}

// CausalTransConv1d overlap-add scatter for k == 2 * s (decoder blocks):
// Z has shape [in_len + 1, out_c * 2 * s] where row 0 is prev_x @ W and row q+1 is x[q] @ W.
// out[q*s + m, oc] = bias[oc] + Z[q+1, oc*2s + m] + Z[q, oc*2s + (m+s)].
__global__ void tts_transconv_2s_scatter_f32_kernel(
    const float* z, const float* bias, float* out,
    int32_t in_len, int32_t out_c, int32_t stride) {
  const int64_t out_len = static_cast<int64_t>(in_len) * stride;
  const int64_t total = out_len * out_c;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int64_t out_t = idx / out_c;
  const int32_t oc = static_cast<int32_t>(idx % out_c);
  const int64_t q = out_t / stride;
  const int32_t m = static_cast<int32_t>(out_t % stride);
  const int32_t k = 2 * stride;

  const int64_t z_row_stride = static_cast<int64_t>(out_c) * k;
  const float cur = z[(q + 1) * z_row_stride + static_cast<int64_t>(oc) * k + m];
  const float prev = z[q * z_row_stride + static_cast<int64_t>(oc) * k + (m + stride)];
  out[idx] = bias[oc] + cur + prev;
}

// SnakeBeta: x + (1.0 / (exp(beta) + 1e-9)) * sin^2(x * exp(alpha))
__global__ void tts_snake_beta_f32_kernel(
    const float* x, const float* alpha, const float* beta, float* out,
    int32_t seq_len, int32_t channels) {
  const int64_t total = static_cast<int64_t>(seq_len) * channels;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t c = static_cast<int32_t>(idx % channels);
  const float xv = x[idx];
  const float a = expf(alpha[c]);
  const float b = expf(beta[c]);
  const float s = sinf(xv * a);
  out[idx] = xv + (1.0f / (b + 1e-9f)) * (s * s);
}

__global__ void tts_clamp_pcm16_f32_kernel(
    const float* x, float* out_f32, int16_t* out_i16, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float c = fminf(1.0f, fmaxf(-1.0f, x[idx]));
  if (out_f32 != nullptr) out_f32[idx] = c;
  if (out_i16 != nullptr) {
    const float scaled = rintf(c * 32767.0f);
    out_i16[idx] = static_cast<int16_t>(fminf(32767.0f, fmaxf(-32768.0f, scaled)));
  }
}

// ---------------------------------------------------------------------------
// Resident Owner & Exact Arena Layout
// ---------------------------------------------------------------------------

struct TtsOwner {
  cuteafd_tts_spec spec{};
  cuteafd_tts_ledger ledger{};
  int device = 0;
  bool weights_committed = false;
  bool faulted = false;
  bool external_backing = false;
  int32_t next_valid_talker_pos = -1;  // -1 until talker_prefill_oracle succeeds
  cudaStream_t stream = nullptr;
  std::shared_ptr<cuteafd::BlasOwner> blas_owner;
  cublasHandle_t blas = nullptr;

  // Three explicit named device arenas (other_bytes == 0)
  uint8_t* weights = nullptr;
  uint8_t* kv_arena = nullptr;
  uint8_t* work_arena = nullptr;

  // KV arena pointers
  uint16_t* talker_k_cache = nullptr;  // [28, max_talker_positions, 8, 128]
  uint16_t* talker_v_cache = nullptr;  // [28, max_talker_positions, 8, 128]
  uint16_t* cp_k_cache = nullptr;      // [5, 16, 8, 128]
  uint16_t* cp_v_cache = nullptr;      // [5, 16, 8, 128]
  float* pre_k_buf = nullptr;          // [max_decode_frames, 1024]
  float* pre_v_buf = nullptr;          // [max_decode_frames, 1024]

  // Workspace arena pointers: Talker & Code Predictor
  uint16_t* t_hidden = nullptr;        // [max_prefill, 1024]
  uint16_t* t_norm = nullptr;          // [max_prefill, 1024]
  uint16_t* t_q = nullptr;             // [max_prefill, 2048]
  uint16_t* t_k = nullptr;             // [max_prefill, 1024]
  uint16_t* t_v = nullptr;             // [max_prefill, 1024]
  uint16_t* t_attn = nullptr;          // [max_prefill, 2048]
  uint16_t* t_proj_out = nullptr;      // [max_prefill, 1024]
  uint16_t* t_gate = nullptr;          // [max_prefill, 3072]
  uint16_t* t_up = nullptr;            // [max_prefill, 3072]
  uint16_t* t_text_raw = nullptr;      // [max_prefill + 6, 2048]
  uint16_t* t_text_fc1 = nullptr;      // [max_prefill + 6, 2048]
  uint16_t* t_text_proj = nullptr;     // [max_prefill + 6, 1024]
  uint16_t* t_past_hidden = nullptr;   // [1024]
  uint16_t* t_tts_pad_embed = nullptr; // [1024]
  float* t_logits_f32 = nullptr;       // [3072]
  uint8_t* t_seen_mask = nullptr;      // [3072]
  int32_t* t_ids = nullptr;            // [max_prefill + 6]
  int32_t* t_meta_ids = nullptr;       // [8]
  int32_t* t_step_codes = nullptr;     // [16]
  int32_t* t_all_codes = nullptr;      // [max_decode_frames * 16]

  // Workspace arena pointers: 12Hz Speech Tokenizer Decoder (Explicit F32)
  float* d_rvq_tmp = nullptr;          // [max_decode_frames, 256]
  float* d_latent = nullptr;           // [max_decode_frames, 512]
  float* d_pre_x = nullptr;            // [max_decode_frames, 1024]
  float* d_pre_h = nullptr;            // [max_decode_frames, 512]
  float* d_pre_norm = nullptr;         // [max_decode_frames, 512]
  float* d_pre_q = nullptr;            // [max_decode_frames, 1024]
  float* d_pre_attn = nullptr;         // [max_decode_frames, 1024]
  float* d_pre_proj = nullptr;         // [max_decode_frames, 512]
  float* d_pre_gate = nullptr;         // [max_decode_frames, 1024]
  float* d_pre_up = nullptr;           // [max_decode_frames, 1024]

  // Stage B causal-tiled buffers (16 frames -> 30,720 * 96 floats = 11.25 MiB each)
  float* d_buf_a = nullptr;            // [kMaxTileSamples * 96]
  float* d_buf_b = nullptr;            // [kMaxTileSamples * 96]
  float* d_buf_res = nullptr;          // [kMaxTileSamples * 96]
  float* d_gemm_scratch = nullptr;     // [kGemmScratchFloats] = 24 MiB
  float* d_convnext_pw = nullptr;      // [kTileFrames * 4 * 4096] = 1 MiB
  float* d_wav_f32 = nullptr;          // [kMaxTileSamples]
  int16_t* d_wav_i16 = nullptr;        // [kMaxTileSamples]

  // Causal conv & transconv history rings (zeroed at start of each decode)
  float* h_upsample_dw[CUTEAFD_TTS_UPSAMPLE_BLOCKS] = {};                // [6, 1024] each
  float* h_dec_in_conv = nullptr;                                         // [6, 1024]
  float* h_dec_trans[CUTEAFD_TTS_DECODER_BLOCKS] = {};                   // [1, in_c] each
  float* h_dec_res[CUTEAFD_TTS_DECODER_BLOCKS][CUTEAFD_TTS_RESUNITS_PER_BLOCK] = {};  // [6*d, out_c]
  float* h_dec_out_conv = nullptr;                                        // [6, 96]
  uint64_t history_begin_offset = 0;
  uint64_t history_total_bytes = 0;

  void* blas_workspace = nullptr;      // 4 MiB
};

inline bool valid_extent(const cuteafd_tts_spec& s, uint64_t off, uint64_t bytes) {
  return (off % kAlign == 0) && off <= s.weight_bytes && bytes <= s.weight_bytes - off;
}

bool valid_talker_layer(const cuteafd_tts_spec& s, const cuteafd_tts_talker_layer_offsets& l) {
  return valid_extent(s, l.input_layernorm, uint64_t(kTalkerHidden) * 2) &&
         valid_extent(s, l.post_attention_layernorm, uint64_t(kTalkerHidden) * 2) &&
         valid_extent(s, l.q_proj, uint64_t(kTalkerQHeads * kTalkerHeadDim) * kTalkerHidden * 2) &&
         valid_extent(s, l.k_proj, uint64_t(kTalkerKvHeads * kTalkerHeadDim) * kTalkerHidden * 2) &&
         valid_extent(s, l.v_proj, uint64_t(kTalkerKvHeads * kTalkerHeadDim) * kTalkerHidden * 2) &&
         valid_extent(s, l.o_proj, uint64_t(kTalkerHidden) * (kTalkerQHeads * kTalkerHeadDim) * 2) &&
         valid_extent(s, l.q_norm, uint64_t(kTalkerHeadDim) * 2) &&
         valid_extent(s, l.k_norm, uint64_t(kTalkerHeadDim) * 2) &&
         valid_extent(s, l.gate_proj, uint64_t(kTalkerIntermediate) * kTalkerHidden * 2) &&
         valid_extent(s, l.up_proj, uint64_t(kTalkerIntermediate) * kTalkerHidden * 2) &&
         valid_extent(s, l.down_proj, uint64_t(kTalkerHidden) * kTalkerIntermediate * 2);
}

bool valid_spec(const cuteafd_tts_spec& s) {
  if (s.abi_version != CUTEAFD_TTS_ABI) return false;
  if (s.max_talker_positions < 64 || s.max_talker_positions > 8192) return false;
  if (s.max_prefill_tokens < 32 || s.max_prefill_tokens > s.max_talker_positions) return false;
  if (s.max_decode_frames < 64 || s.max_decode_frames > 1024) return false;
  if (s.weight_bytes == 0 || (s.weight_bytes % kAlign != 0) || s.weight_bytes > (4ULL << 30)) {
    return false;
  }

  // Talker
  if (!valid_extent(s, s.talker_text_embedding, uint64_t(kTextVocab) * kTextHidden * 2) ||
      !valid_extent(s, s.talker_text_proj_fc1_w, uint64_t(kTextHidden) * kTextHidden * 2) ||
      !valid_extent(s, s.talker_text_proj_fc1_b, uint64_t(kTextHidden) * 2) ||
      !valid_extent(s, s.talker_text_proj_fc2_w, uint64_t(kTalkerHidden) * kTextHidden * 2) ||
      !valid_extent(s, s.talker_text_proj_fc2_b, uint64_t(kTalkerHidden) * 2) ||
      !valid_extent(s, s.talker_codec_embedding, uint64_t(kTalkerVocab) * kTalkerHidden * 2) ||
      !valid_extent(s, s.talker_codec_head, uint64_t(kTalkerVocab) * kTalkerHidden * 2) ||
      !valid_extent(s, s.talker_norm, uint64_t(kTalkerHidden) * 2)) {
    return false;
  }
  for (int i = 0; i < CUTEAFD_TTS_TALKER_LAYERS; ++i) {
    if (!valid_talker_layer(s, s.talker_layers[i])) return false;
  }

  // Code Predictor
  for (int i = 0; i < CUTEAFD_TTS_CP_LAYERS; ++i) {
    if (!valid_talker_layer(s, s.cp_layers[i])) return false;
  }
  if (!valid_extent(s, s.cp_norm, uint64_t(kTalkerHidden) * 2)) return false;
  for (int i = 0; i < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++i) {
    if (!valid_extent(s, s.cp_codec_embedding[i], uint64_t(kCpVocab) * kTalkerHidden * 2) ||
        !valid_extent(s, s.cp_lm_head[i], uint64_t(kCpVocab) * kTalkerHidden * 2)) {
      return false;
    }
  }

  // 12Hz Decoder: Split-RVQ
  if (!valid_extent(s, s.rvq_first_input_proj, uint64_t(kRvqDim) * kRvqOutDim * 4) ||
      !valid_extent(s, s.rvq_first_output_proj, uint64_t(kRvqOutDim) * kRvqDim * 4) ||
      !valid_extent(s, s.rvq_first_cluster_usage, uint64_t(kRvqBins) * 4) ||
      !valid_extent(s, s.rvq_first_embedding_sum, uint64_t(kRvqBins) * kRvqDim * 4) ||
      !valid_extent(s, s.rvq_rest_input_proj, uint64_t(kRvqDim) * kRvqOutDim * 4) ||
      !valid_extent(s, s.rvq_rest_output_proj, uint64_t(kRvqOutDim) * kRvqDim * 4)) {
    return false;
  }
  for (int i = 0; i < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++i) {
    if (!valid_extent(s, s.rvq_rest_cluster_usage[i], uint64_t(kRvqBins) * 4) ||
        !valid_extent(s, s.rvq_rest_embedding_sum[i], uint64_t(kRvqBins) * kRvqDim * 4)) {
      return false;
    }
  }

  // pre_conv & pre_transformer
  if (!valid_extent(s, s.pre_conv_w, uint64_t(kPreLatentDim) * kRvqOutDim * 3 * 4) ||
      !valid_extent(s, s.pre_conv_b, uint64_t(kPreLatentDim) * 4) ||
      !valid_extent(s, s.pre_input_proj_w, uint64_t(kPreHidden) * kPreLatentDim * 4) ||
      !valid_extent(s, s.pre_input_proj_b, uint64_t(kPreHidden) * 4) ||
      !valid_extent(s, s.pre_norm, uint64_t(kPreHidden) * 4) ||
      !valid_extent(s, s.pre_output_proj_w, uint64_t(kPreLatentDim) * kPreHidden * 4) ||
      !valid_extent(s, s.pre_output_proj_b, uint64_t(kPreLatentDim) * 4)) {
    return false;
  }
  for (int i = 0; i < CUTEAFD_TTS_PRE_LAYERS; ++i) {
    const auto& l = s.pre_layers[i];
    const uint64_t proj_dim = uint64_t(kPreHeads) * kPreHeadDim;
    if (!valid_extent(s, l.input_layernorm, uint64_t(kPreHidden) * 4) ||
        !valid_extent(s, l.post_attention_layernorm, uint64_t(kPreHidden) * 4) ||
        !valid_extent(s, l.q_proj, proj_dim * kPreHidden * 4) ||
        !valid_extent(s, l.k_proj, proj_dim * kPreHidden * 4) ||
        !valid_extent(s, l.v_proj, proj_dim * kPreHidden * 4) ||
        !valid_extent(s, l.o_proj, uint64_t(kPreHidden) * proj_dim * 4) ||
        !valid_extent(s, l.self_attn_layer_scale, uint64_t(kPreHidden) * 4) ||
        !valid_extent(s, l.mlp_layer_scale, uint64_t(kPreHidden) * 4) ||
        !valid_extent(s, l.gate_proj, uint64_t(kPreIntermediate) * kPreHidden * 4) ||
        !valid_extent(s, l.up_proj, uint64_t(kPreIntermediate) * kPreHidden * 4) ||
        !valid_extent(s, l.down_proj, uint64_t(kPreHidden) * kPreIntermediate * 4)) {
      return false;
    }
  }

  // upsample blocks
  for (int i = 0; i < CUTEAFD_TTS_UPSAMPLE_BLOCKS; ++i) {
    const auto& u = s.upsample[i];
    if (!valid_extent(s, u.transconv_w, uint64_t(kPreLatentDim) * kPreLatentDim * 2 * 4) ||
        !valid_extent(s, u.transconv_b, uint64_t(kPreLatentDim) * 4) ||
        !valid_extent(s, u.dwconv_w, uint64_t(kPreLatentDim) * 7 * 4) ||
        !valid_extent(s, u.dwconv_b, uint64_t(kPreLatentDim) * 4) ||
        !valid_extent(s, u.norm_w, uint64_t(kPreLatentDim) * 4) ||
        !valid_extent(s, u.norm_b, uint64_t(kPreLatentDim) * 4) ||
        !valid_extent(s, u.pwconv1_w, uint64_t(4 * kPreLatentDim) * kPreLatentDim * 4) ||
        !valid_extent(s, u.pwconv1_b, uint64_t(4 * kPreLatentDim) * 4) ||
        !valid_extent(s, u.pwconv2_w, uint64_t(kPreLatentDim) * (4 * kPreLatentDim) * 4) ||
        !valid_extent(s, u.pwconv2_b, uint64_t(kPreLatentDim) * 4) ||
        !valid_extent(s, u.gamma, uint64_t(kPreLatentDim) * 4)) {
      return false;
    }
  }

  // decoder blocks
  if (!valid_extent(s, s.dec_in_conv_w, uint64_t(1536) * kPreLatentDim * 7 * 4) ||
      !valid_extent(s, s.dec_in_conv_b, uint64_t(1536) * 4) ||
      !valid_extent(s, s.dec_out_snake_alpha, uint64_t(96) * 4) ||
      !valid_extent(s, s.dec_out_snake_beta, uint64_t(96) * 4) ||
      !valid_extent(s, s.dec_out_conv_w, uint64_t(1) * 96 * 7 * 4) ||
      !valid_extent(s, s.dec_out_conv_b, uint64_t(1) * 4)) {
    return false;
  }
  for (int b = 0; b < CUTEAFD_TTS_DECODER_BLOCKS; ++b) {
    const auto& blk = s.dec_blocks[b];
    const uint64_t in_c = kDecInCh[b];
    const uint64_t out_c = kDecOutCh[b];
    const uint64_t k = 2 * uint64_t(kDecRates[b]);
    if (!valid_extent(s, blk.snake_alpha, in_c * 4) ||
        !valid_extent(s, blk.snake_beta, in_c * 4) ||
        !valid_extent(s, blk.transconv_w, in_c * out_c * k * 4) ||
        !valid_extent(s, blk.transconv_b, out_c * 4)) {
      return false;
    }
    for (int r = 0; r < CUTEAFD_TTS_RESUNITS_PER_BLOCK; ++r) {
      const auto& ru = blk.res_units[r];
      if (!valid_extent(s, ru.act1_alpha, out_c * 4) ||
          !valid_extent(s, ru.act1_beta, out_c * 4) ||
          !valid_extent(s, ru.conv1_w, out_c * out_c * 7 * 4) ||
          !valid_extent(s, ru.conv1_b, out_c * 4) ||
          !valid_extent(s, ru.act2_alpha, out_c * 4) ||
          !valid_extent(s, ru.act2_beta, out_c * 4) ||
          !valid_extent(s, ru.conv2_w, out_c * out_c * 1 * 4) ||
          !valid_extent(s, ru.conv2_b, out_c * 4)) {
        return false;
      }
    }
  }
  return true;
}

uint64_t layout_kv(TtsOwner* o) {
  uint64_t cursor = 0;
  auto take = [&](auto& ptr, uint64_t bytes) {
    using P = typename std::remove_reference<decltype(ptr)>::type;
    ptr = o->kv_arena ? reinterpret_cast<P>(o->kv_arena + cursor) : nullptr;
    cursor += align256(bytes);
  };
  const uint64_t talker_layer_elems =
      uint64_t(o->spec.max_talker_positions) * kTalkerKvHeads * kTalkerHeadDim;
  const uint64_t talker_kv_bytes = uint64_t(CUTEAFD_TTS_TALKER_LAYERS) * talker_layer_elems * 2;
  take(o->talker_k_cache, talker_kv_bytes);
  take(o->talker_v_cache, talker_kv_bytes);

  const uint64_t cp_layer_elems = uint64_t(kCpMaxPositions) * kTalkerKvHeads * kTalkerHeadDim;
  const uint64_t cp_kv_bytes = uint64_t(CUTEAFD_TTS_CP_LAYERS) * cp_layer_elems * 2;
  take(o->cp_k_cache, cp_kv_bytes);
  take(o->cp_v_cache, cp_kv_bytes);

  const uint64_t pre_kv_bytes = uint64_t(o->spec.max_decode_frames) * kPreHeads * kPreHeadDim * 4;
  take(o->pre_k_buf, pre_kv_bytes);
  take(o->pre_v_buf, pre_kv_bytes);
  return cursor;
}

uint64_t layout_workspace(TtsOwner* o) {
  uint64_t cursor = 0;
  auto take = [&](auto& ptr, uint64_t bytes) {
    using P = typename std::remove_reference<decltype(ptr)>::type;
    ptr = o->work_arena ? reinterpret_cast<P>(o->work_arena + cursor) : nullptr;
    cursor += align256(bytes);
  };
  const uint64_t mp = o->spec.max_prefill_tokens;
  const uint64_t md = o->spec.max_decode_frames;

  // Talker & Code Predictor scratch
  take(o->t_hidden, mp * kTalkerHidden * 2);
  take(o->t_norm, mp * kTalkerHidden * 2);
  take(o->t_q, mp * (kTalkerQHeads * kTalkerHeadDim) * 2);
  take(o->t_k, mp * (kTalkerKvHeads * kTalkerHeadDim) * 2);
  take(o->t_v, mp * (kTalkerKvHeads * kTalkerHeadDim) * 2);
  take(o->t_attn, mp * (kTalkerQHeads * kTalkerHeadDim) * 2);
  take(o->t_proj_out, mp * kTalkerHidden * 2);
  take(o->t_gate, mp * kTalkerIntermediate * 2);
  take(o->t_up, mp * kTalkerIntermediate * 2);
  take(o->t_text_raw, (mp + 6) * kTextHidden * 2);
  take(o->t_text_fc1, (mp + 6) * kTextHidden * 2);
  take(o->t_text_proj, (mp + 6) * kTalkerHidden * 2);
  take(o->t_past_hidden, uint64_t(kTalkerHidden) * 2);
  take(o->t_tts_pad_embed, uint64_t(kTalkerHidden) * 2);
  take(o->t_logits_f32, uint64_t(kTalkerVocab) * 4);
  take(o->t_seen_mask, uint64_t(kTalkerVocab));
  take(o->t_ids, (mp + 6) * 4);
  take(o->t_meta_ids, 8 * 4);
  take(o->t_step_codes, CUTEAFD_TTS_NUM_CODE_GROUPS * 4);
  take(o->t_all_codes, md * CUTEAFD_TTS_NUM_CODE_GROUPS * 4);

  // 12Hz Decoder Stage A (up to max_decode_frames)
  take(o->d_rvq_tmp, md * kRvqDim * 4);
  take(o->d_latent, md * kRvqOutDim * 4);
  take(o->d_pre_x, md * kPreLatentDim * 4);
  take(o->d_pre_h, md * kPreHidden * 4);
  take(o->d_pre_norm, md * kPreHidden * 4);
  take(o->d_pre_q, md * (kPreHeads * kPreHeadDim) * 4);
  take(o->d_pre_attn, md * (kPreHeads * kPreHeadDim) * 4);
  take(o->d_pre_proj, md * kPreHidden * 4);
  take(o->d_pre_gate, md * kPreIntermediate * 4);
  take(o->d_pre_up, md * kPreIntermediate * 4);

  // 12Hz Decoder Stage B (exact causal tiling over kTileFrames = 16 frames)
  const uint64_t tile_buf_bytes = uint64_t(kMaxTileSamples) * 96 * 4;  // 11.25 MiB
  take(o->d_buf_a, tile_buf_bytes);
  take(o->d_buf_b, tile_buf_bytes);
  take(o->d_buf_res, tile_buf_bytes);
  take(o->d_gemm_scratch, uint64_t(kGemmScratchFloats) * 4);          // 24.00 MiB
  take(o->d_convnext_pw, uint64_t(kTileFrames * 4) * (4 * kPreLatentDim) * 4);
  take(o->d_wav_f32, uint64_t(kMaxTileSamples) * 4);
  take(o->d_wav_i16, uint64_t(kMaxTileSamples) * 2);

  // Causal history rings (contiguous block so one cudaMemsetAsync clears all!)
  o->history_begin_offset = cursor;
  for (int i = 0; i < CUTEAFD_TTS_UPSAMPLE_BLOCKS; ++i) {
    take(o->h_upsample_dw[i], uint64_t(6) * kPreLatentDim * 4);
  }
  take(o->h_dec_in_conv, uint64_t(6) * kPreLatentDim * 4);
  for (int b = 0; b < CUTEAFD_TTS_DECODER_BLOCKS; ++b) {
    take(o->h_dec_trans[b], uint64_t(1) * kDecInCh[b] * 4);
    for (int r = 0; r < CUTEAFD_TTS_RESUNITS_PER_BLOCK; ++r) {
      const uint64_t pad = 6ULL * kResDilations[r];
      take(o->h_dec_res[b][r], pad * kDecOutCh[b] * 4);
    }
  }
  take(o->h_dec_out_conv, uint64_t(6) * 96 * 4);
  o->history_total_bytes = cursor - o->history_begin_offset;

  // cuBLAS workspace
  take(o->blas_workspace, kBlasWorkspaceBytes);
  return cursor;
}

inline const uint16_t* w_bf16(const TtsOwner* o, uint64_t off) {
  return reinterpret_cast<const uint16_t*>(o->weights + off);
}

inline const float* w_f32(const TtsOwner* o, uint64_t off) {
  return reinterpret_cast<const float*>(o->weights + off);
}

inline int32_t bs(cublasStatus_t s) { return cuteafd::raw_cuda_status(s); }

int32_t drain_stream(TtsOwner* o, int32_t first_err) {
  cudaError_t sync = cudaStreamSynchronize(o->stream);
  if (sync != cudaSuccess) {
    o->faulted = true;
    return first_err ? first_err : static_cast<int32_t>(sync);
  }
  return first_err;
}

int32_t linear_bf16(TtsOwner* o, const uint16_t* x, uint64_t w_off,
                    int32_t m, int32_t n, int32_t k, uint16_t* y) {
  int32_t e = bs(cuteafd::bind_blas(o->blas_owner, o->stream, o->blas_workspace,
                                    kBlasWorkspaceBytes, CUBLAS_DEFAULT_MATH,
                                    CUBLAS_ATOMICS_NOT_ALLOWED));
  if (e) return e;
  const float one = 1.0f, zero = 0.0f;
  return bs(cublasGemmEx(o->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                         &one, w_bf16(o, w_off), CUDA_R_16BF, k,
                         x, CUDA_R_16BF, k,
                         &zero, y, CUDA_R_16BF, n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int32_t linear_bf16_to_f32(TtsOwner* o, const uint16_t* x, uint64_t w_off,
                           int32_t m, int32_t n, int32_t k, float* y_f32) {
  int32_t e = bs(cuteafd::bind_blas(o->blas_owner, o->stream, o->blas_workspace,
                                    kBlasWorkspaceBytes, CUBLAS_DEFAULT_MATH,
                                    CUBLAS_ATOMICS_NOT_ALLOWED));
  if (e) return e;
  const float one = 1.0f, zero = 0.0f;
  return bs(cublasGemmEx(o->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                         &one, w_bf16(o, w_off), CUDA_R_16BF, k,
                         x, CUDA_R_16BF, k,
                         &zero, y_f32, CUDA_R_32F, n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int32_t linear_f32(TtsOwner* o, const float* x, uint64_t w_off,
                   int32_t m, int32_t n, int32_t k, float* y) {
  int32_t e = bs(cuteafd::bind_blas(o->blas_owner, o->stream, o->blas_workspace,
                                    kBlasWorkspaceBytes, CUBLAS_PEDANTIC_MATH,
                                    CUBLAS_ATOMICS_NOT_ALLOWED));
  if (e) return e;
  const float one = 1.0f, zero = 0.0f;
  return bs(cublasSgemm(o->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                        &one, w_f32(o, w_off), k, x, k, &zero, y, n));
}

int32_t matmul_f32_nn(TtsOwner* o, const float* x, uint64_t w_off,
                      int32_t m, int32_t n, int32_t k, float* y) {
  int32_t e = bs(cuteafd::bind_blas(o->blas_owner, o->stream, o->blas_workspace,
                                    kBlasWorkspaceBytes, CUBLAS_PEDANTIC_MATH,
                                    CUBLAS_ATOMICS_NOT_ALLOWED));
  if (e) return e;
  const float one = 1.0f, zero = 0.0f;
  return bs(cublasSgemm(o->blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                        &one, w_f32(o, w_off), n, x, k, &zero, y, n));
}

// Run a stack of Qwen3 BF16 transformer layers (Talker 28L or Code Predictor 5L).
int32_t run_qwen3_bf16_layers(TtsOwner* o,
                              const cuteafd_tts_talker_layer_offsets* layers,
                              int32_t num_layers,
                              uint64_t final_norm_off,
                              uint16_t* k_cache_base,
                              uint16_t* v_cache_base,
                              int32_t max_kv_positions,
                              uint16_t* hidden,
                              int32_t seq_len,
                              int32_t pos_offset) {
  const int64_t layer_kv_elems =
      static_cast<int64_t>(max_kv_positions) * kTalkerKvHeads * kTalkerHeadDim;
  const int64_t hidden_elems = static_cast<int64_t>(seq_len) * kTalkerHidden;
  const int64_t ffn_elems = static_cast<int64_t>(seq_len) * kTalkerIntermediate;

  for (int32_t l = 0; l < num_layers; ++l) {
    const auto& ly = layers[l];
    uint16_t* layer_k = k_cache_base + static_cast<int64_t>(l) * layer_kv_elems;
    uint16_t* layer_v = v_cache_base + static_cast<int64_t>(l) * layer_kv_elems;

    tts_rmsnorm_bf16_kernel<<<seq_len, 256, 0, o->stream>>>(
        hidden, w_bf16(o, ly.input_layernorm), o->t_norm, seq_len, kTalkerHidden, kTalkerRmsEps);

    int32_t e = linear_bf16(o, o->t_norm, ly.q_proj, seq_len, kTalkerQHeads * kTalkerHeadDim,
                            kTalkerHidden, o->t_q);
    if (e) return e;
    e = linear_bf16(o, o->t_norm, ly.k_proj, seq_len, kTalkerKvHeads * kTalkerHeadDim,
                    kTalkerHidden, o->t_k);
    if (e) return e;
    e = linear_bf16(o, o->t_norm, ly.v_proj, seq_len, kTalkerKvHeads * kTalkerHeadDim,
                    kTalkerHidden, o->t_v);
    if (e) return e;

    dim3 qk_grid(kTalkerQHeads + 2 * kTalkerKvHeads, seq_len);
    tts_qk_rmsnorm_rope_kv_bf16_kernel<<<qk_grid, kTalkerHeadDim / 2, 0, o->stream>>>(
        o->t_q, o->t_k, o->t_v,
        w_bf16(o, ly.q_norm), w_bf16(o, ly.k_norm),
        layer_k, layer_v,
        seq_len, pos_offset,
        kTalkerQHeads, kTalkerKvHeads, kTalkerHeadDim,
        kTalkerRmsEps, kTalkerRopeTheta);

    dim3 gqa_grid(kTalkerQHeads, seq_len);
    tts_gqa_bf16_kernel<<<gqa_grid, 32, 0, o->stream>>>(
        o->t_q, layer_k, layer_v, o->t_attn,
        seq_len, pos_offset,
        kTalkerQHeads, kTalkerKvHeads, kTalkerHeadDim);

    e = linear_bf16(o, o->t_attn, ly.o_proj, seq_len, kTalkerHidden,
                    kTalkerQHeads * kTalkerHeadDim, o->t_proj_out);
    if (e) return e;
    tts_residual_add_bf16_kernel<<<(hidden_elems + 255) / 256, 256, 0, o->stream>>>(
        hidden, o->t_proj_out, hidden_elems);

    tts_rmsnorm_bf16_kernel<<<seq_len, 256, 0, o->stream>>>(
        hidden, w_bf16(o, ly.post_attention_layernorm), o->t_norm,
        seq_len, kTalkerHidden, kTalkerRmsEps);

    e = linear_bf16(o, o->t_norm, ly.gate_proj, seq_len, kTalkerIntermediate,
                    kTalkerHidden, o->t_gate);
    if (e) return e;
    e = linear_bf16(o, o->t_norm, ly.up_proj, seq_len, kTalkerIntermediate,
                    kTalkerHidden, o->t_up);
    if (e) return e;
    tts_silu_mul_bf16_kernel<<<(ffn_elems + 255) / 256, 256, 0, o->stream>>>(
        o->t_gate, o->t_up, o->t_gate, ffn_elems);
    e = linear_bf16(o, o->t_gate, ly.down_proj, seq_len, kTalkerHidden,
                    kTalkerIntermediate, o->t_proj_out);
    if (e) return e;
    tts_residual_add_bf16_kernel<<<(hidden_elems + 255) / 256, 256, 0, o->stream>>>(
        hidden, o->t_proj_out, hidden_elems);
  }

  tts_rmsnorm_bf16_kernel<<<seq_len, 256, 0, o->stream>>>(
      hidden, w_bf16(o, final_norm_off), hidden, seq_len, kTalkerHidden, kTalkerRmsEps);

  cudaError_t err = cudaGetLastError();
  return static_cast<int32_t>(err);
}

inline bool valid_sampling_scalars(uint32_t do_sample, float temperature, float top_p,
                                   float repetition_penalty) {
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) return false;
  if (do_sample != 0) {
    if (!std::isfinite(temperature) || temperature < 0.0f) return false;
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return false;
  }
  return true;
}

inline bool valid_frame_codes(const int32_t* frame_codes) {
  if (frame_codes == nullptr) return false;
  if (frame_codes[0] < 0 || frame_codes[0] >= kTalkerVocab) return false;
  for (int k = 1; k < CUTEAFD_TTS_NUM_CODE_GROUPS; ++k) {
    if (frame_codes[k] < 0 || frame_codes[k] >= kCpVocab) return false;
  }
  return true;
}

// Validate Talker prefill inputs completely before enqueueing any copies or kernels.
int32_t validate_prefill_input(const TtsOwner* o, const cuteafd_tts_piece_input* in,
                               uint32_t* out_prefill_len) {
  if (in == nullptr) return cudaErrorInvalidValue;
  if (in->meta_codec_len == 0 || in->meta_codec_len > 8) return cudaErrorInvalidValue;
  if (in->text_len > 0 && in->text_ids == nullptr) return cudaErrorInvalidValue;

  const uint64_t total_len =
      6ULL + static_cast<uint64_t>(in->meta_codec_len) + static_cast<uint64_t>(in->text_len);
  if (total_len > static_cast<uint64_t>(o->spec.max_prefill_tokens)) {
    return cudaErrorInvalidValue;
  }
  if (in->codec_pad_id < 0 || in->codec_pad_id >= kTalkerVocab ||
      in->codec_bos_id < 0 || in->codec_bos_id >= kTalkerVocab ||
      in->codec_eos_id < 0 || in->codec_eos_id >= kTalkerVocab) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t i = 0; i < in->meta_codec_len; ++i) {
    if (in->meta_codec_ids[i] < 0 || in->meta_codec_ids[i] >= kTalkerVocab) {
      return cudaErrorInvalidValue;
    }
  }
  if (in->tts_bos_id < 0 || in->tts_bos_id >= kTextVocab ||
      in->tts_eos_id < 0 || in->tts_eos_id >= kTextVocab ||
      in->tts_pad_id < 0 || in->tts_pad_id >= kTextVocab ||
      in->role_ids[0] < 0 || in->role_ids[0] >= kTextVocab ||
      in->role_ids[1] < 0 || in->role_ids[1] >= kTextVocab ||
      in->role_ids[2] < 0 || in->role_ids[2] >= kTextVocab) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t i = 0; i < in->text_len; ++i) {
    if (in->text_ids[i] < 0 || in->text_ids[i] >= kTextVocab) {
      return cudaErrorInvalidValue;
    }
  }
  if (out_prefill_len) *out_prefill_len = static_cast<uint32_t>(total_len);
  return 0;
}

// Run Talker prefill (non_streaming_mode=True). Saves last hidden -> o->t_past_hidden,
// tts_pad_embed -> o->t_tts_pad_embed, and writes logits -> o->t_logits_f32[3072].
int32_t run_talker_prefill(TtsOwner* o, const cuteafd_tts_piece_input* in, uint32_t* out_prefill_len) {
  uint32_t prefill_len = 0;
  int32_t valid_err = validate_prefill_input(o, in, &prefill_len);
  if (valid_err != 0) return valid_err;

  // Build host list of text IDs to project via ResizeMLP:
  // [tts_bos, tts_eos, tts_pad, role[0..2], text[0..text_len-1]]
  const uint32_t n_text_proj = 6 + in->text_len;
  int32_t header_ids[6] = {
      in->tts_bos_id, in->tts_eos_id, in->tts_pad_id,
      in->role_ids[0], in->role_ids[1], in->role_ids[2],
  };
  cudaError_t ce = cudaMemcpyAsync(o->t_ids, header_ids, sizeof(header_ids),
                                   cudaMemcpyHostToDevice, o->stream);
  if (ce != cudaSuccess) return static_cast<int32_t>(ce);
  if (in->text_len > 0) {
    ce = cudaMemcpyAsync(o->t_ids + 6, in->text_ids, size_t(in->text_len) * sizeof(int32_t),
                         cudaMemcpyHostToDevice, o->stream);
    if (ce != cudaSuccess) return static_cast<int32_t>(ce);
  }
  ce = cudaMemcpyAsync(o->t_meta_ids, in->meta_codec_ids,
                       size_t(in->meta_codec_len) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, o->stream);
  if (ce != cudaSuccess) return static_cast<int32_t>(ce);

  // text_embedding gather -> ResizeMLP (fc1 + bias -> SiLU -> fc2 + bias)
  const int64_t raw_elems = static_cast<int64_t>(n_text_proj) * kTextHidden;
  tts_embed_gather_bf16_kernel<<<(raw_elems + 255) / 256, 256, 0, o->stream>>>(
      w_bf16(o, o->spec.talker_text_embedding), o->t_ids, o->t_text_raw,
      static_cast<int32_t>(n_text_proj), kTextHidden, kTextVocab);

  int32_t e = linear_bf16(o, o->t_text_raw, o->spec.talker_text_proj_fc1_w,
                          static_cast<int32_t>(n_text_proj), kTextHidden, kTextHidden, o->t_text_fc1);
  if (e) return e;
  tts_add_bias_silu_bf16_kernel<<<(raw_elems + 255) / 256, 256, 0, o->stream>>>(
      o->t_text_fc1, w_bf16(o, o->spec.talker_text_proj_fc1_b),
      static_cast<int32_t>(n_text_proj), kTextHidden, 1);

  e = linear_bf16(o, o->t_text_fc1, o->spec.talker_text_proj_fc2_w,
                  static_cast<int32_t>(n_text_proj), kTalkerHidden, kTextHidden, o->t_text_proj);
  if (e) return e;
  const int64_t proj_elems = static_cast<int64_t>(n_text_proj) * kTalkerHidden;
  tts_add_bias_silu_bf16_kernel<<<(proj_elems + 255) / 256, 256, 0, o->stream>>>(
      o->t_text_proj, w_bf16(o, o->spec.talker_text_proj_fc2_b),
      static_cast<int32_t>(n_text_proj), kTalkerHidden, 0);

  // Save tts_pad_embed (row 2 of o->t_text_proj) for decode steps
  ce = cudaMemcpyAsync(o->t_tts_pad_embed, o->t_text_proj + 2LL * kTalkerHidden,
                       size_t(kTalkerHidden) * 2, cudaMemcpyDeviceToDevice, o->stream);
  if (ce != cudaSuccess) return static_cast<int32_t>(ce);

  // Assemble exact non_streaming_mode=True prefill embeddings into o->t_hidden
  const int64_t prefill_elems = static_cast<int64_t>(prefill_len) * kTalkerHidden;
  tts_assemble_prefill_bf16_kernel<<<(prefill_elems + 255) / 256, 256, 0, o->stream>>>(
      o->t_text_proj, w_bf16(o, o->spec.talker_codec_embedding),
      o->t_meta_ids, static_cast<int32_t>(in->meta_codec_len),
      static_cast<int32_t>(in->text_len),
      in->codec_pad_id, in->codec_bos_id,
      o->t_hidden, kTalkerHidden);

  // Run 28L Talker prefill at pos_offset = 0
  e = run_qwen3_bf16_layers(o, o->spec.talker_layers, CUTEAFD_TTS_TALKER_LAYERS,
                            o->spec.talker_norm, o->talker_k_cache, o->talker_v_cache,
                            static_cast<int32_t>(o->spec.max_talker_positions),
                            o->t_hidden, static_cast<int32_t>(prefill_len), 0);
  if (e) return e;

  // Save last hidden -> o->t_past_hidden and project -> o->t_logits_f32[3072]
  const uint16_t* last_h = o->t_hidden + static_cast<int64_t>(prefill_len - 1) * kTalkerHidden;
  ce = cudaMemcpyAsync(o->t_past_hidden, last_h, size_t(kTalkerHidden) * 2,
                       cudaMemcpyDeviceToDevice, o->stream);
  if (ce != cudaSuccess) return static_cast<int32_t>(ce);

  e = linear_bf16_to_f32(o, o->t_past_hidden, o->spec.talker_codec_head,
                         1, kTalkerVocab, kTalkerHidden, o->t_logits_f32);
  if (e) return e;

  if (out_prefill_len) *out_prefill_len = prefill_len;
  return 0;
}

// Run one CausalConv1d(in_c -> out_c, k, dilation) over x[T, in_c] -> out[T, out_c],
// using optional causal history ring hist[(k-1)*dilation, in_c].
int32_t run_causal_conv1d_f32(TtsOwner* o,
                              const float* x, float* out, float* hist,
                              uint64_t w_off, uint64_t b_off,
                              int32_t seq_len, int32_t in_c, int32_t out_c,
                              int32_t k, int32_t dilation) {
  const int32_t pad = (k - 1) * dilation;
  if (k == 1 && dilation == 1) {
    int32_t e = linear_f32(o, x, w_off, seq_len, out_c, in_c, out);
    if (e) return e;
    const int64_t total = static_cast<int64_t>(seq_len) * out_c;
    tts_add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, o->stream>>>(
        out, w_f32(o, b_off), seq_len, out_c);
    return static_cast<int32_t>(cudaGetLastError());
  }

  const int64_t row_cols = static_cast<int64_t>(in_c) * k;
  const int32_t max_chunk = static_cast<int32_t>(std::max<int64_t>(1, kGemmScratchFloats / row_cols));
  for (int32_t t0 = 0; t0 < seq_len; t0 += max_chunk) {
    const int32_t chunk_t = std::min(max_chunk, seq_len - t0);
    const int64_t col_elems = static_cast<int64_t>(chunk_t) * row_cols;
    tts_causal_im2col_f32_kernel<<<(col_elems + 255) / 256, 256, 0, o->stream>>>(
        hist, x, o->d_gemm_scratch, t0, chunk_t, in_c, k, dilation);
    int32_t e = linear_f32(o, o->d_gemm_scratch, w_off, chunk_t, out_c,
                           static_cast<int32_t>(row_cols),
                           out + static_cast<int64_t>(t0) * out_c);
    if (e) return e;
    const int64_t out_elems = static_cast<int64_t>(chunk_t) * out_c;
    tts_add_bias_f32_kernel<<<(out_elems + 255) / 256, 256, 0, o->stream>>>(
        out + static_cast<int64_t>(t0) * out_c, w_f32(o, b_off), chunk_t, out_c);
  }

  if (hist != nullptr && pad > 0) {
    const int64_t hist_elems = static_cast<int64_t>(pad) * in_c;
    cudaError_t ce = cudaMemcpyAsync(o->d_gemm_scratch, hist,
                                     size_t(hist_elems) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, o->stream);
    if (ce != cudaSuccess) return static_cast<int32_t>(ce);
    tts_update_history_f32_kernel<<<(hist_elems + 255) / 256, 256, 0, o->stream>>>(
        o->d_gemm_scratch, x, hist, pad, seq_len, in_c);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

// Run 12Hz Speech Tokenizer Decoder (Explicit F32) on device codes o->t_all_codes[num_frames, 16].
int32_t run_decoder_f32(TtsOwner* o, uint32_t num_frames,
                        float* host_out_f32, int16_t* host_out_i16,
                        uint32_t decoded, uint32_t stage_a_frames) {
  if (decoded >= num_frames || num_frames > stage_a_frames ||
      stage_a_frames > o->spec.max_decode_frames) return cudaErrorInvalidValue;
  // cuBLAS can change the F32 reduction order with M. During synthesis the
  // eventual EOS position is unknown, so use the same piece budget for every
  // prefix and whole-piece call. Causal Stage A never reads future rows for
  // a real query. Initialize the unused suffix once for valid RVQ lookups,
  // then let the Talker overwrite it as each new frame is committed.
  const int32_t T = static_cast<int32_t>(stage_a_frames);
  cudaError_t ce;
  if (decoded == 0) {
    if (stage_a_frames > num_frames) {
      ce = cudaMemsetAsync(o->t_all_codes + num_frames * CUTEAFD_TTS_NUM_CODE_GROUPS, 0,
                           size_t(stage_a_frames - num_frames) * CUTEAFD_TTS_NUM_CODE_GROUPS *
                               sizeof(int32_t), o->stream);
      if (ce != cudaSuccess) return static_cast<int32_t>(ce);
    }
    ce = cudaMemsetAsync(o->work_arena + o->history_begin_offset, 0,
                         o->history_total_bytes, o->stream);
    if (ce != cudaSuccess) return static_cast<int32_t>(ce);
  }

  // 1. Split-RVQ decode (fused inline embedding_sum / max(cluster_usage, 1e-5))
  const int64_t rvq_elems = static_cast<int64_t>(T) * kRvqDim;
  tts_rvq_lookup_first_f32_kernel<<<(rvq_elems + 255) / 256, 256, 0, o->stream>>>(
      o->t_all_codes, w_f32(o, o->spec.rvq_first_embedding_sum),
      w_f32(o, o->spec.rvq_first_cluster_usage), o->d_rvq_tmp, T);
  int32_t e = linear_f32(o, o->d_rvq_tmp, o->spec.rvq_first_output_proj,
                         T, kRvqOutDim, kRvqDim, o->d_latent);
  if (e) return e;

  TtsRvqRestPtrs rest_ptrs{};
  for (int q = 0; q < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++q) {
    rest_ptrs.embedding_sum[q] = w_f32(o, o->spec.rvq_rest_embedding_sum[q]);
    rest_ptrs.cluster_usage[q] = w_f32(o, o->spec.rvq_rest_cluster_usage[q]);
  }
  tts_rvq_lookup_rest_sum_f32_kernel<<<(rvq_elems + 255) / 256, 256, 0, o->stream>>>(
      o->t_all_codes, rest_ptrs, o->d_rvq_tmp, T);
  // Reuse d_pre_x[0..T*512] temporarily for rvq_rest.output_proj then sum into d_latent
  e = linear_f32(o, o->d_rvq_tmp, o->spec.rvq_rest_output_proj,
                 T, kRvqOutDim, kRvqDim, o->d_pre_x);
  if (e) return e;
  const int64_t latent_elems = static_cast<int64_t>(T) * kRvqOutDim;
  tts_add_f32_kernel<<<(latent_elems + 255) / 256, 256, 0, o->stream>>>(
      o->d_latent, o->d_pre_x, latent_elems);

  // 2. pre_conv: CausalConv1d(512 -> 1024, k=3, d=1) over full piece (hist=nullptr -> zero pad)
  e = run_causal_conv1d_f32(o, o->d_latent, o->d_pre_x, nullptr,
                            o->spec.pre_conv_w, o->spec.pre_conv_b,
                            T, kRvqOutDim, kPreLatentDim, 3, 1);
  if (e) return e;

  // 3. 8-layer SWA=72 pre_transformer (Explicit F32)
  e = linear_f32(o, o->d_pre_x, o->spec.pre_input_proj_w,
                 T, kPreHidden, kPreLatentDim, o->d_pre_h);
  if (e) return e;
  const int64_t pre_h_elems = static_cast<int64_t>(T) * kPreHidden;
  tts_add_bias_f32_kernel<<<(pre_h_elems + 255) / 256, 256, 0, o->stream>>>(
      o->d_pre_h, w_f32(o, o->spec.pre_input_proj_b), T, kPreHidden);

  const int32_t pre_qkv_dim = kPreHeads * kPreHeadDim;
  const int64_t pre_rope_half_elems = static_cast<int64_t>(T) * kPreHeads * (kPreHeadDim / 2);
  const int64_t pre_ffn_elems = static_cast<int64_t>(T) * kPreIntermediate;

  for (int l = 0; l < CUTEAFD_TTS_PRE_LAYERS; ++l) {
    const auto& ly = o->spec.pre_layers[l];
    tts_rmsnorm_f32_kernel<<<T, 256, 0, o->stream>>>(
        o->d_pre_h, w_f32(o, ly.input_layernorm), o->d_pre_norm, T, kPreHidden, kPreRmsEps);

    e = linear_f32(o, o->d_pre_norm, ly.q_proj, T, pre_qkv_dim, kPreHidden, o->d_pre_q);
    if (e) return e;
    e = linear_f32(o, o->d_pre_norm, ly.k_proj, T, pre_qkv_dim, kPreHidden, o->pre_k_buf);
    if (e) return e;
    e = linear_f32(o, o->d_pre_norm, ly.v_proj, T, pre_qkv_dim, kPreHidden, o->pre_v_buf);
    if (e) return e;

    tts_rope_neox_f32_kernel<<<(pre_rope_half_elems + 255) / 256, 256, 0, o->stream>>>(
        o->d_pre_q, T, kPreHeads, kPreHeadDim, 0, kPreRopeTheta);
    tts_rope_neox_f32_kernel<<<(pre_rope_half_elems + 255) / 256, 256, 0, o->stream>>>(
        o->pre_k_buf, T, kPreHeads, kPreHeadDim, 0, kPreRopeTheta);

    dim3 swa_grid(kPreHeads, T);
    tts_swa_mha_f32_kernel<<<swa_grid, 32, 0, o->stream>>>(
        o->d_pre_q, o->pre_k_buf, o->pre_v_buf, o->d_pre_attn,
        T, kPreHeads, kPreHeadDim, kPreSwaWindow);

    e = linear_f32(o, o->d_pre_attn, ly.o_proj, T, kPreHidden, pre_qkv_dim, o->d_pre_proj);
    if (e) return e;
    tts_layerscale_residual_f32_kernel<<<(pre_h_elems + 255) / 256, 256, 0, o->stream>>>(
        o->d_pre_h, o->d_pre_proj, w_f32(o, ly.self_attn_layer_scale), T, kPreHidden);

    tts_rmsnorm_f32_kernel<<<T, 256, 0, o->stream>>>(
        o->d_pre_h, w_f32(o, ly.post_attention_layernorm), o->d_pre_norm, T, kPreHidden, kPreRmsEps);

    e = linear_f32(o, o->d_pre_norm, ly.gate_proj, T, kPreIntermediate, kPreHidden, o->d_pre_gate);
    if (e) return e;
    e = linear_f32(o, o->d_pre_norm, ly.up_proj, T, kPreIntermediate, kPreHidden, o->d_pre_up);
    if (e) return e;
    tts_silu_mul_f32_kernel<<<(pre_ffn_elems + 255) / 256, 256, 0, o->stream>>>(
        o->d_pre_gate, o->d_pre_up, o->d_pre_gate, pre_ffn_elems);
    e = linear_f32(o, o->d_pre_gate, ly.down_proj, T, kPreHidden, kPreIntermediate, o->d_pre_proj);
    if (e) return e;
    tts_layerscale_residual_f32_kernel<<<(pre_h_elems + 255) / 256, 256, 0, o->stream>>>(
        o->d_pre_h, o->d_pre_proj, w_f32(o, ly.mlp_layer_scale), T, kPreHidden);
  }

  tts_rmsnorm_f32_kernel<<<T, 256, 0, o->stream>>>(
      o->d_pre_h, w_f32(o, o->spec.pre_norm), o->d_pre_h, T, kPreHidden, kPreRmsEps);
  e = linear_f32(o, o->d_pre_h, o->spec.pre_output_proj_w,
                 T, kPreLatentDim, kPreHidden, o->d_pre_x);
  if (e) return e;
  const int64_t pre_out_elems = static_cast<int64_t>(T) * kPreLatentDim;
  tts_add_bias_f32_kernel<<<(pre_out_elems + 255) / 256, 256, 0, o->stream>>>(
      o->d_pre_x, w_f32(o, o->spec.pre_output_proj_b), T, kPreLatentDim);

  // Only advance the convolution and overlap rings for new real frames.
  const int32_t end = static_cast<int32_t>(num_frames);
  for (int32_t tile_start = decoded; tile_start < end; tile_start += kTileFrames) {
    const int32_t tile_frames = std::min(kTileFrames, end - tile_start);
    const float* cur_in = o->d_pre_x + static_cast<int64_t>(tile_start) * kPreLatentDim;
    int32_t cur_len = tile_frames;

    // 4a. 2x upsample (ratios=[2, 2]): CausalTransConv1d(k=2,s=2) + ConvNeXtBlock
    float* cur_buf = o->d_buf_a;
    float* tmp_buf = o->d_buf_b;
    for (int u = 0; u < CUTEAFD_TTS_UPSAMPLE_BLOCKS; ++u) {
      const auto& up = o->spec.upsample[u];
      const float* src = (u == 0) ? cur_in : cur_buf;
      // CausalTransConv1d(1024 -> 1024, k=2, s=2): Z[cur_len, 2048]
      e = matmul_f32_nn(o, src, up.transconv_w, cur_len, kPreLatentDim * 2, kPreLatentDim,
                        o->d_gemm_scratch);
      if (e) return e;
      const int32_t next_len = cur_len * 2;
      const int64_t up_elems = static_cast<int64_t>(next_len) * kPreLatentDim;
      tts_transconv_ks_scatter_f32_kernel<<<(up_elems + 255) / 256, 256, 0, o->stream>>>(
          o->d_gemm_scratch, w_f32(o, up.transconv_b), cur_buf, cur_len, kPreLatentDim, 2);
      cur_len = next_len;

      // ConvNeXtBlock: dwconv(k=7, causal) -> LayerNorm(1e-6) -> pw1(1024->4096) GELU
      // -> pw2(4096->1024) -> * gamma + residual (cur_buf)
      tts_causal_dwconv7_f32_kernel<<<(up_elems + 255) / 256, 256, 0, o->stream>>>(
          o->h_upsample_dw[u], cur_buf, w_f32(o, up.dwconv_w), w_f32(o, up.dwconv_b),
          tmp_buf, cur_len, kPreLatentDim);
      // Race-free dwconv history update
      const int64_t dw_hist_elems = 6LL * kPreLatentDim;
      ce = cudaMemcpyAsync(o->d_gemm_scratch, o->h_upsample_dw[u],
                           size_t(dw_hist_elems) * sizeof(float),
                           cudaMemcpyDeviceToDevice, o->stream);
      if (ce != cudaSuccess) return static_cast<int32_t>(ce);
      tts_update_history_f32_kernel<<<(dw_hist_elems + 255) / 256, 256, 0, o->stream>>>(
          o->d_gemm_scratch, cur_buf, o->h_upsample_dw[u], 6, cur_len, kPreLatentDim);

      tts_layernorm_f32_kernel<<<cur_len, 256, 0, o->stream>>>(
          tmp_buf, w_f32(o, up.norm_w), w_f32(o, up.norm_b),
          o->d_buf_res, cur_len, kPreLatentDim, 1e-6f);

      e = linear_f32(o, o->d_buf_res, up.pwconv1_w, cur_len, 4 * kPreLatentDim,
                     kPreLatentDim, o->d_convnext_pw);
      if (e) return e;
      const int64_t pw_elems = static_cast<int64_t>(cur_len) * (4 * kPreLatentDim);
      tts_add_bias_gelu_f32_kernel<<<(pw_elems + 255) / 256, 256, 0, o->stream>>>(
          o->d_convnext_pw, w_f32(o, up.pwconv1_b), cur_len, 4 * kPreLatentDim);

      e = linear_f32(o, o->d_convnext_pw, up.pwconv2_w, cur_len, kPreLatentDim,
                     4 * kPreLatentDim, tmp_buf);
      if (e) return e;
      tts_add_bias_f32_kernel<<<(up_elems + 255) / 256, 256, 0, o->stream>>>(
          tmp_buf, w_f32(o, up.pwconv2_b), cur_len, kPreLatentDim);

      tts_layerscale_residual_f32_kernel<<<(up_elems + 255) / 256, 256, 0, o->stream>>>(
          cur_buf, tmp_buf, w_f32(o, up.gamma), cur_len, kPreLatentDim);
    }

    // 4b. decoder.0: CausalConv1d(1024 -> 1536, k=7, d=1)
    e = run_causal_conv1d_f32(o, cur_buf, tmp_buf, o->h_dec_in_conv,
                              o->spec.dec_in_conv_w, o->spec.dec_in_conv_b,
                              cur_len, kPreLatentDim, 1536, 7, 1);
    if (e) return e;
    std::swap(cur_buf, tmp_buf);

    // 4c. 4 decoder blocks (rates = [8, 5, 4, 3])
    for (int b = 0; b < CUTEAFD_TTS_DECODER_BLOCKS; ++b) {
      const auto& blk = o->spec.dec_blocks[b];
      const int32_t in_c = kDecInCh[b];
      const int32_t out_c = kDecOutCh[b];
      const int32_t rate = kDecRates[b];
      const int32_t k = 2 * rate;

      // SnakeBeta(in_c): cur_buf -> tmp_buf
      const int64_t in_elems = static_cast<int64_t>(cur_len) * in_c;
      tts_snake_beta_f32_kernel<<<(in_elems + 255) / 256, 256, 0, o->stream>>>(
          cur_buf, w_f32(o, blk.snake_alpha), w_f32(o, blk.snake_beta),
          tmp_buf, cur_len, in_c);

      // CausalTransConv1d(in_c -> out_c, k=2*rate, s=rate) with 1-frame history h_dec_trans[b]
      const int32_t z_cols = out_c * k;
      // Row 0 of Z = prev_x @ W
      e = matmul_f32_nn(o, o->h_dec_trans[b], blk.transconv_w, 1, z_cols, in_c,
                        o->d_gemm_scratch);
      if (e) return e;
      // Rows 1..cur_len of Z = tmp_buf @ W
      e = matmul_f32_nn(o, tmp_buf, blk.transconv_w, cur_len, z_cols, in_c,
                        o->d_gemm_scratch + z_cols);
      if (e) return e;
      // Save last frame of tmp_buf into h_dec_trans[b] for next tile
      ce = cudaMemcpyAsync(o->h_dec_trans[b],
                           tmp_buf + static_cast<int64_t>(cur_len - 1) * in_c,
                           size_t(in_c) * sizeof(float),
                           cudaMemcpyDeviceToDevice, o->stream);
      if (ce != cudaSuccess) return static_cast<int32_t>(ce);

      const int32_t next_len = cur_len * rate;
      const int64_t out_elems = static_cast<int64_t>(next_len) * out_c;
      tts_transconv_2s_scatter_f32_kernel<<<(out_elems + 255) / 256, 256, 0, o->stream>>>(
          o->d_gemm_scratch, w_f32(o, blk.transconv_b), cur_buf, cur_len, out_c, rate);
      cur_len = next_len;

      // 3x ResUnit(d in {1, 3, 9}): cur_buf += conv2(act2(conv1(act1(cur_buf))))
      for (int r = 0; r < CUTEAFD_TTS_RESUNITS_PER_BLOCK; ++r) {
        const auto& ru = blk.res_units[r];
        tts_snake_beta_f32_kernel<<<(out_elems + 255) / 256, 256, 0, o->stream>>>(
            cur_buf, w_f32(o, ru.act1_alpha), w_f32(o, ru.act1_beta),
            tmp_buf, cur_len, out_c);
        e = run_causal_conv1d_f32(o, tmp_buf, o->d_buf_res, o->h_dec_res[b][r],
                                  ru.conv1_w, ru.conv1_b,
                                  cur_len, out_c, out_c, 7, kResDilations[r]);
        if (e) return e;
        tts_snake_beta_f32_kernel<<<(out_elems + 255) / 256, 256, 0, o->stream>>>(
            o->d_buf_res, w_f32(o, ru.act2_alpha), w_f32(o, ru.act2_beta),
            tmp_buf, cur_len, out_c);
        e = run_causal_conv1d_f32(o, tmp_buf, o->d_buf_res, nullptr,
                                  ru.conv2_w, ru.conv2_b,
                                  cur_len, out_c, out_c, 1, 1);
        if (e) return e;
        tts_add_f32_kernel<<<(out_elems + 255) / 256, 256, 0, o->stream>>>(
            cur_buf, o->d_buf_res, out_elems);
      }
    }

    // 4d. decoder.5: SnakeBeta(96) & decoder.6: CausalConv1d(96 -> 1, k=7, d=1)
    const int64_t final_c_elems = static_cast<int64_t>(cur_len) * 96;
    tts_snake_beta_f32_kernel<<<(final_c_elems + 255) / 256, 256, 0, o->stream>>>(
        cur_buf, w_f32(o, o->spec.dec_out_snake_alpha), w_f32(o, o->spec.dec_out_snake_beta),
        tmp_buf, cur_len, 96);
    e = run_causal_conv1d_f32(o, tmp_buf, o->d_wav_f32, o->h_dec_out_conv,
                              o->spec.dec_out_conv_w, o->spec.dec_out_conv_b,
                              cur_len, 96, 1, 7, 1);
    if (e) return e;

    // 4e. Clamp [-1, 1] and convert to PCM16, copy tile to host (stream-ordered!)
    const int64_t sample_offset =
        static_cast<int64_t>(tile_start) * CUTEAFD_TTS_SAMPLES_PER_FRAME;
    tts_clamp_pcm16_f32_kernel<<<(cur_len + 255) / 256, 256, 0, o->stream>>>(
        o->d_wav_f32,
        host_out_f32 ? o->d_wav_f32 : nullptr,
        host_out_i16 ? o->d_wav_i16 : nullptr,
        cur_len);

    if (host_out_f32) {
      ce = cudaMemcpyAsync(host_out_f32 + sample_offset, o->d_wav_f32,
                           size_t(cur_len) * sizeof(float),
                           cudaMemcpyDeviceToHost, o->stream);
      if (ce != cudaSuccess) return static_cast<int32_t>(ce);
    }
    if (host_out_i16) {
      ce = cudaMemcpyAsync(host_out_i16 + sample_offset, o->d_wav_i16,
                           size_t(cur_len) * sizeof(int16_t),
                           cudaMemcpyDeviceToHost, o->stream);
      if (ce != cudaSuccess) return static_cast<int32_t>(ce);
    }
    // Synchronize tile D2H before overwriting d_wav_f32/d_wav_i16 on next tile
    e = drain_stream(o, static_cast<int32_t>(cudaGetLastError()));
    if (e) return e;
  }

  return 0;
}

}  // namespace

// ===========================================================================
// Public Owner C ABI (`cuteafd_tts_*`)
// ===========================================================================

extern "C" int32_t cuteafd_tts_required(const cuteafd_tts_spec* spec, cuteafd_tts_ledger* out) {
  if (!spec || !out || !valid_spec(*spec)) return cudaErrorInvalidValue;
  TtsOwner tmp{};
  tmp.spec = *spec;
  const uint64_t kv_bytes = layout_kv(&tmp);
  const uint64_t work_bytes = layout_workspace(&tmp);
  *out = {};
  out->weights_bytes = spec->weight_bytes;
  out->kv_bytes = kv_bytes;
  out->workspace_bytes = work_bytes;
  out->blas_workspace_bytes = kBlasWorkspaceBytes;
  out->graphs_bytes = 0;
  out->other_bytes = 0;
  out->device_allocations = 0;
  out->utterances = 0;
  out->frames_generated = 0;
  return 0;
}

extern "C" int32_t cuteafd_tts_create(const cuteafd_tts_spec* spec, int32_t device,
                                      uint64_t admitted_bytes, void** out_owner) {
  if (!spec || !out_owner) return cudaErrorInvalidValue;
  *out_owner = nullptr;

  cuteafd_tts_ledger ledger{};
  int32_t e = cuteafd_tts_required(spec, &ledger);
  if (e) return e;
  const uint64_t total_required =
      ledger.weights_bytes + ledger.kv_bytes + ledger.workspace_bytes;
  if (admitted_bytes < total_required) return cudaErrorMemoryAllocation;

  int current = -1;
  e = static_cast<int32_t>(cudaGetDevice(&current));
  if (e) return e;
  if (current != device) {
    e = static_cast<int32_t>(cudaSetDevice(device));
    if (e) return e;
  }

  auto* o = new (std::nothrow) TtsOwner{};
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->ledger = ledger;
  o->device = device;

  auto cleanup = [&](int32_t err) -> int32_t {
    if (o->stream) cudaStreamSynchronize(o->stream);
    o->blas_owner.reset();
    o->blas = nullptr;
    if (o->work_arena) {
      CUTEAFD_TRACK_FREE(o->work_arena, cudaFree(o->work_arena));
      o->work_arena = nullptr;
    }
    if (o->kv_arena) {
      CUTEAFD_TRACK_FREE(o->kv_arena, cudaFree(o->kv_arena));
      o->kv_arena = nullptr;
    }
    if (o->weights) {
      CUTEAFD_TRACK_FREE(o->weights, cudaFree(o->weights));
      o->weights = nullptr;
    }
    if (o->stream) {
      cudaStreamDestroy(o->stream);
      o->stream = nullptr;
    }
    delete o;
    return err;
  };

  e = static_cast<int32_t>(cudaStreamCreateWithFlags(&o->stream, cudaStreamNonBlocking));
  if (e) return cleanup(e);

  e = static_cast<int32_t>(CUTEAFD_TRACK_ALLOC(
      "cudaMalloc", &o->weights, ledger.weights_bytes, 0,
      CUTEAFD_MEMORY_KIND_WEIGHTS, "sidecar/qwen3-tts/weights",
      cudaMalloc(reinterpret_cast<void**>(&o->weights), ledger.weights_bytes)));
  if (e) return cleanup(e);
  ++o->ledger.device_allocations;

  e = static_cast<int32_t>(CUTEAFD_TRACK_ALLOC(
      "cudaMalloc", &o->kv_arena, ledger.kv_bytes, 0,
      CUTEAFD_MEMORY_KIND_KV, "sidecar/qwen3-tts/kv",
      cudaMalloc(reinterpret_cast<void**>(&o->kv_arena), ledger.kv_bytes)));
  if (e) return cleanup(e);
  ++o->ledger.device_allocations;

  e = static_cast<int32_t>(CUTEAFD_TRACK_ALLOC(
      "cudaMalloc", &o->work_arena, ledger.workspace_bytes, 0,
      CUTEAFD_MEMORY_KIND_WORKSPACE, "sidecar/qwen3-tts/workspace",
      cudaMalloc(reinterpret_cast<void**>(&o->work_arena), ledger.workspace_bytes)));
  if (e) return cleanup(e);
  ++o->ledger.device_allocations;

  layout_kv(o);
  layout_workspace(o);

  cublasStatus_t bst = cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-tts/workspace");
  if (bst != CUBLAS_STATUS_SUCCESS) return cleanup(bs(bst));
  o->blas = o->blas_owner->gemm;

  // Zero static weight arena so 256B alignment padding is deterministic.
  e = static_cast<int32_t>(cudaMemsetAsync(o->weights, 0, ledger.weights_bytes, o->stream));
  if (e) return cleanup(e);
  e = drain_stream(o, 0);
  if (e) return cleanup(e);

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_tts_create_external_cold(const cuteafd_tts_spec* spec, int32_t device,
                                                    void** out_owner) {
  if (!spec || !out_owner) return cudaErrorInvalidValue;
  *out_owner = nullptr;

  cuteafd_tts_ledger ledger{};
  int32_t e = cuteafd_tts_required(spec, &ledger);
  if (e) return e;

  int current = -1;
  e = static_cast<int32_t>(cudaGetDevice(&current));
  if (e) return e;
  if (current != device) {
    e = static_cast<int32_t>(cudaSetDevice(device));
    if (e) return e;
  }

  auto* o = new (std::nothrow) TtsOwner{};
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->ledger = ledger;
  o->ledger.device_allocations = 0;
  o->device = device;
  o->external_backing = true;

  auto cleanup = [&](int32_t err) -> int32_t {
    o->blas_owner.reset();
    o->blas = nullptr;
    if (o->stream) {
      cudaStreamDestroy(o->stream);
      o->stream = nullptr;
    }
    delete o;
    return err;
  };

  e = static_cast<int32_t>(cudaStreamCreateWithFlags(&o->stream, cudaStreamNonBlocking));
  if (e) return cleanup(e);

  // Pre-warm thread-local cuBLAS handle & EAGER modules at boot (before primary baseline
  // sampling) while allocating ZERO sidecar weights/KV/workspace arenas.
  cublasStatus_t bst = cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-tts/workspace");
  if (bst != CUBLAS_STATUS_SUCCESS) return cleanup(bs(bst));
  o->blas = o->blas_owner->gemm;

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_tts_bind_external_va(void* owner,
                                                void* weights_va, uint64_t weights_bytes,
                                                void* kv_va, uint64_t kv_bytes,
                                                void* workspace_va, uint64_t workspace_bytes) {
  if (!owner || !weights_va || !kv_va || !workspace_va) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(weights_va) % kAlign) != 0 ||
      (reinterpret_cast<uintptr_t>(kv_va) % kAlign) != 0 ||
      (reinterpret_cast<uintptr_t>(workspace_va) % kAlign) != 0) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<TtsOwner*>(owner);
  if (!o->external_backing || o->weights_committed || o->weights != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (weights_bytes < o->ledger.weights_bytes || kv_bytes < o->ledger.kv_bytes ||
      workspace_bytes < o->ledger.workspace_bytes) {
    return cudaErrorMemoryAllocation;
  }
  o->weights = static_cast<uint8_t*>(weights_va);
  o->kv_arena = static_cast<uint8_t*>(kv_va);
  o->work_arena = static_cast<uint8_t*>(workspace_va);
  // Pure pointer arithmetic across invariant external VAs (zero GPU dereferences while Cold).
  layout_kv(o);
  layout_workspace(o);
  return 0;
}

extern "C" int32_t cuteafd_tts_create_external(const cuteafd_tts_spec* spec, int32_t device,
                                               void* weights_va, uint64_t weights_bytes,
                                               void* kv_va, uint64_t kv_bytes,
                                               void* workspace_va, uint64_t workspace_bytes,
                                               void** out_owner) {
  if (!spec || !out_owner || !weights_va || !kv_va || !workspace_va) {
    return cudaErrorInvalidValue;
  }
  *out_owner = nullptr;
  void* owner = nullptr;
  int32_t e = cuteafd_tts_create_external_cold(spec, device, &owner);
  if (e) return e;
  e = cuteafd_tts_bind_external_va(
      owner, weights_va, weights_bytes, kv_va, kv_bytes, workspace_va, workspace_bytes);
  if (e) {
    (void)cuteafd_tts_destroy(owner);
    return e;
  }
  *out_owner = owner;
  return 0;
}

extern "C" int32_t cuteafd_tts_stream(void* owner, void** out_stream) {
  if (!owner || !out_stream) return cudaErrorInvalidValue;
  *out_stream = static_cast<void*>(static_cast<TtsOwner*>(owner)->stream);
  return 0;
}

extern "C" int32_t cuteafd_tts_invalidate_external(void* owner) {
  if (!owner) return cudaErrorInvalidValue;
  auto* o = static_cast<TtsOwner*>(owner);
  if (!o->external_backing) return cudaErrorInvalidValue;
  o->weights_committed = false;
  o->next_valid_talker_pos = -1;
  return 0;
}

extern "C" int32_t cuteafd_tts_reinit_external(void* owner) {
  if (!owner) return cudaErrorInvalidValue;
  auto* o = static_cast<TtsOwner*>(owner);
  if (!o->external_backing) return cudaErrorInvalidValue;
  if (o->faulted) return cudaErrorIllegalAddress;
  if (!o->weights || !o->kv_arena || !o->work_arena) return cudaErrorInvalidValue;
  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }
  if (!o->blas_owner) {
    cublasStatus_t bst = cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-tts/workspace");
    if (bst != CUBLAS_STATUS_SUCCESS) return bs(bst);
    o->blas = o->blas_owner->gemm;
  }
  // Zero KV and workspace arenas asynchronously on o->stream; caller fences bounded before Resident.
  e = static_cast<int32_t>(cudaMemsetAsync(o->kv_arena, 0, o->ledger.kv_bytes, o->stream));
  if (e) return e;
  e = static_cast<int32_t>(cudaMemsetAsync(o->work_arena, 0, o->ledger.workspace_bytes, o->stream));
  if (e) return e;
  o->next_valid_talker_pos = -1;
  o->weights_committed = true;
  return 0;
}

extern "C" int32_t cuteafd_tts_upload(void* owner, uint64_t offset, const void* data,
                                      uint64_t bytes) {
  if (!owner || !data || bytes == 0) return cudaErrorInvalidValue;
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->external_backing || !o->weights || o->faulted || o->weights_committed) {
    return cudaErrorInvalidValue;
  }
  if (offset > o->spec.weight_bytes || bytes > o->spec.weight_bytes - offset) {
    return cudaErrorInvalidValue;
  }
  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }
  e = static_cast<int32_t>(
      cudaMemcpyAsync(o->weights + offset, data, bytes, cudaMemcpyHostToDevice, o->stream));
  return drain_stream(o, e);
}

extern "C" int32_t cuteafd_tts_commit_weights(void* owner) {
  if (!owner) return cudaErrorInvalidValue;
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted) return cudaErrorIllegalAddress;
  if (o->external_backing || !o->weights || !o->kv_arena || !o->work_arena) {
    return cudaErrorInvalidValue;
  }
  int32_t e = drain_stream(o, 0);
  if (!e) o->weights_committed = true;
  return e;
}

extern "C" int32_t cuteafd_tts_get_ledger(void* owner, cuteafd_tts_ledger* out) {
  if (!owner || !out) return cudaErrorInvalidValue;
  *out = static_cast<TtsOwner*>(owner)->ledger;
  return 0;
}

extern "C" int32_t cuteafd_tts_destroy(void* owner) {
  if (!owner) return 0;
  auto* o = static_cast<TtsOwner*>(owner);
  int cur = -1;
  int32_t first = static_cast<int32_t>(cudaGetDevice(&cur));
  if (!first && cur != o->device) {
    first = static_cast<int32_t>(cudaSetDevice(o->device));
  }
  int32_t drain_err = 0;
  if (o->stream) {
    drain_err = static_cast<int32_t>(cudaStreamSynchronize(o->stream));
  }
  if (drain_err != 0 || o->faulted) {
    // FatalDrainPolicy::FaultEngine: quarantine device backings rather than
    // freeing while GPU work may still be in flight.
    o->faulted = true;
    o->blas_owner.reset();
    o->blas = nullptr;
    return first ? first : (drain_err ? drain_err : static_cast<int32_t>(cudaErrorIllegalAddress));
  }
  o->blas_owner.reset();
  o->blas = nullptr;
  auto save = [&](int32_t err) {
    if (!first) first = err;
  };
  if (o->work_arena) {
    if (!o->external_backing) {
      save(static_cast<int32_t>(CUTEAFD_TRACK_FREE(o->work_arena, cudaFree(o->work_arena))));
    }
    o->work_arena = nullptr;
  }
  if (o->kv_arena) {
    if (!o->external_backing) {
      save(static_cast<int32_t>(CUTEAFD_TRACK_FREE(o->kv_arena, cudaFree(o->kv_arena))));
    }
    o->kv_arena = nullptr;
  }
  if (o->weights) {
    if (!o->external_backing) {
      save(static_cast<int32_t>(CUTEAFD_TRACK_FREE(o->weights, cudaFree(o->weights))));
    }
    o->weights = nullptr;
  }
  if (o->stream) {
    save(static_cast<int32_t>(cudaStreamDestroy(o->stream)));
    o->stream = nullptr;
  }
  delete o;
  return first;
}

extern "C" int32_t cuteafd_tts_synthesize_piece(void* owner,
                                                const cuteafd_tts_piece_input* input,
                                                const cuteafd_tts_sampling_params* sampling,
                                                cuteafd_tts_piece_output* output) {
  return cuteafd_tts_synthesize_grouped(owner, input, sampling, output, nullptr, nullptr);
}

extern "C" int32_t cuteafd_tts_synthesize_grouped(void* owner,
                                                  const cuteafd_tts_piece_input* input,
                                                  const cuteafd_tts_sampling_params* sampling,
                                                  cuteafd_tts_piece_output* output,
                                                  cuteafd_tts_checkpoint checkpoint, void* ctx) {
  if (!owner || !input || !sampling || !output) return cudaErrorInvalidValue;
  // Hold the validated destinations across callbacks. Only a grouped caller
  // receiving tile pointers needs PCM16. Plain synthesis can be F32-only.
  auto* const pcm_i16 = output->out_pcm_i16;
  auto* const pcm_f32 = output->out_pcm_f32;
  auto* const codes = output->out_codes;
  if (checkpoint && !pcm_i16) return cudaErrorInvalidValue;
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted || !o->weights_committed) return cudaErrorInvalidValue;
  if (sampling->max_frames == 0 || sampling->max_frames > o->spec.max_decode_frames) {
    return cudaErrorInvalidValue;
  }
  if (!valid_sampling_scalars(sampling->do_sample, sampling->temperature, sampling->top_p,
                              sampling->repetition_penalty) ||
      !valid_sampling_scalars(sampling->subtalker_do_sample, sampling->subtalker_temperature,
                              sampling->subtalker_top_p, 1.0f)) {
    return cudaErrorInvalidValue;
  }
  uint32_t checked_prefill_len = 0;
  if (validate_prefill_input(o, input, &checked_prefill_len) != 0) {
    return cudaErrorInvalidValue;
  }
  if (static_cast<uint64_t>(checked_prefill_len) + static_cast<uint64_t>(sampling->max_frames) >
      static_cast<uint64_t>(o->spec.max_talker_positions)) {
    return cudaErrorInvalidValue;
  }
  if ((pcm_i16 || pcm_f32) &&
      output->max_samples < uint64_t(sampling->max_frames) * CUTEAFD_TTS_SAMPLES_PER_FRAME) {
    return cudaErrorInvalidValue;
  }

  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }

  // Synthesis overwrites the Talker KV cache and tts_pad embedding, invalidating
  // any earlier talker_prefill_oracle step sequence.
  o->next_valid_talker_pos = -1;
  output->out_num_frames = 0;
  output->out_hit_max_frames = 0;

  // Clear codebook-0 seen mask for this piece
  e = static_cast<int32_t>(cudaMemsetAsync(o->t_seen_mask, 0, kTalkerVocab, o->stream));
  if (e) return drain_stream(o, e);

  // 1. Talker Prefill
  uint32_t prefill_len = 0;
  e = run_talker_prefill(o, input, &prefill_len);
  if (e) return drain_stream(o, e);
  if (prefill_len + sampling->max_frames > o->spec.max_talker_positions) {
    return drain_stream(o, cudaErrorInvalidValue);
  }

  // Sample first codebook-0 token (frame 0)
  tts_sample_kernel<<<1, 256, 0, o->stream>>>(
      o->t_logits_f32, o->t_seen_mask, o->t_step_codes,
      kTalkerVocab, 1, input->codec_eos_id,
      0, 0, sampling->min_new_tokens, sampling->repetition_penalty,
      sampling->do_sample, sampling->temperature, sampling->top_k, sampling->top_p,
      sampling->utterance_seed);

  int32_t h_c0 = 0;
  e = static_cast<int32_t>(
      cudaMemcpyAsync(&h_c0, o->t_step_codes, sizeof(int32_t), cudaMemcpyDeviceToHost, o->stream));
  e = drain_stream(o, e);
  if (e) return e;
  if (o->external_backing && checkpoint && h_c0 != input->codec_eos_id &&
      !checkpoint(ctx, nullptr, 0)) {
    return 0;
  }

  TtsCpEmbedTables cp_tables{};
  for (int k = 0; k < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++k) {
    cp_tables.tables[k] = w_bf16(o, o->spec.cp_codec_embedding[k]);
  }

  uint32_t num_frames = 0;
  uint32_t decoded = 0;
  bool hit_max = false;
  while (num_frames < sampling->max_frames) {
    if (h_c0 == input->codec_eos_id) {
      break;
    }

    // 2. 15-step Code Predictor for frame `num_frames`
    // Step 0 (prefill 2 tokens: [past_hidden, talker_codec_embed(c0)])
    tts_assemble_cp_prefill_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
        o->t_past_hidden, w_bf16(o, o->spec.talker_codec_embedding),
        o->t_step_codes, o->t_hidden, kTalkerHidden);
    e = run_qwen3_bf16_layers(o, o->spec.cp_layers, CUTEAFD_TTS_CP_LAYERS,
                              o->spec.cp_norm, o->cp_k_cache, o->cp_v_cache,
                              kCpMaxPositions, o->t_hidden, 2, 0);
    if (e) return drain_stream(o, e);
    // logits from position 1 -> lm_head[0] -> sample c1
    e = linear_bf16_to_f32(o, o->t_hidden + kTalkerHidden, o->spec.cp_lm_head[0],
                           1, kCpVocab, kTalkerHidden, o->t_logits_f32);
    if (e) return drain_stream(o, e);
    tts_sample_kernel<<<1, 256, 0, o->stream>>>(
        o->t_logits_f32, nullptr, o->t_step_codes + 1,
        kCpVocab, 0, -1,
        num_frames, 1, 0, 1.0f,
        sampling->subtalker_do_sample, sampling->subtalker_temperature,
        sampling->subtalker_top_k, sampling->subtalker_top_p,
        sampling->utterance_seed);

    // Steps k = 1..14 (single-token decode at KV pos k+1)
    for (int k = 1; k < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++k) {
      tts_embed_gather_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
          w_bf16(o, o->spec.cp_codec_embedding[k - 1]), o->t_step_codes + k,
          o->t_hidden, 1, kTalkerHidden, kCpVocab);
      e = run_qwen3_bf16_layers(o, o->spec.cp_layers, CUTEAFD_TTS_CP_LAYERS,
                                o->spec.cp_norm, o->cp_k_cache, o->cp_v_cache,
                                kCpMaxPositions, o->t_hidden, 1, k + 1);
      if (e) return drain_stream(o, e);
      e = linear_bf16_to_f32(o, o->t_hidden, o->spec.cp_lm_head[k],
                             1, kCpVocab, kTalkerHidden, o->t_logits_f32);
      if (e) return drain_stream(o, e);
      tts_sample_kernel<<<1, 256, 0, o->stream>>>(
          o->t_logits_f32, nullptr, o->t_step_codes + (k + 1),
          kCpVocab, 0, -1,
          num_frames, static_cast<uint32_t>(k + 1), 0, 1.0f,
          sampling->subtalker_do_sample, sampling->subtalker_temperature,
          sampling->subtalker_top_k, sampling->subtalker_top_p,
          sampling->utterance_seed);
    }

    // Store full 16-codebook frame into o->t_all_codes[num_frames * 16]
    e = static_cast<int32_t>(cudaMemcpyAsync(
        o->t_all_codes + static_cast<int64_t>(num_frames) * CUTEAFD_TTS_NUM_CODE_GROUPS,
        o->t_step_codes, CUTEAFD_TTS_NUM_CODE_GROUPS * sizeof(int32_t),
        cudaMemcpyDeviceToDevice, o->stream));
    if (e) return drain_stream(o, e);

    ++num_frames;
    if (num_frames == sampling->max_frames) {
      hit_max = true;
      break;
    }

    // 3. Talker next step: sum(all 16 codec embeds) + tts_pad_embed -> 28L Talker
    tts_sum_codec_plus_pad_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
        w_bf16(o, o->spec.talker_codec_embedding), cp_tables,
        o->t_tts_pad_embed, o->t_step_codes, o->t_hidden, kTalkerHidden);
    const int32_t next_pos = static_cast<int32_t>(prefill_len + num_frames - 1);
    e = run_qwen3_bf16_layers(o, o->spec.talker_layers, CUTEAFD_TTS_TALKER_LAYERS,
                              o->spec.talker_norm, o->talker_k_cache, o->talker_v_cache,
                              static_cast<int32_t>(o->spec.max_talker_positions),
                              o->t_hidden, 1, next_pos);
    if (e) return drain_stream(o, e);

    e = static_cast<int32_t>(cudaMemcpyAsync(o->t_past_hidden, o->t_hidden,
                                             size_t(kTalkerHidden) * 2,
                                             cudaMemcpyDeviceToDevice, o->stream));
    if (e) return drain_stream(o, e);

    e = linear_bf16_to_f32(o, o->t_past_hidden, o->spec.talker_codec_head,
                           1, kTalkerVocab, kTalkerHidden, o->t_logits_f32);
    if (e) return drain_stream(o, e);

    tts_sample_kernel<<<1, 256, 0, o->stream>>>(
        o->t_logits_f32, o->t_seen_mask, o->t_step_codes,
        kTalkerVocab, 1, input->codec_eos_id,
        num_frames, 0, sampling->min_new_tokens, sampling->repetition_penalty,
        sampling->do_sample, sampling->temperature, sampling->top_k, sampling->top_p,
        sampling->utterance_seed);

    e = static_cast<int32_t>(cudaMemcpyAsync(&h_c0, o->t_step_codes, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, o->stream));
    e = drain_stream(o, e);
    if (e) return e;
    // The next c0 and absolute frame counter stay live across the handoff.
    // Under elastic VMM (`external_backing`), checkpoint every Talker frame (~7.3 ms)
    // so LaunchGate::close_and_drain(15 ms) can preempt cleanly with zero extra CUDA syncs.
    const uint32_t ckpt_stride = o->external_backing ? 1u : 8u;
    // Yield before decoding too, so a tile never extends a generation turn.
    // With c0 already sampled we know this tile isn't the final one.
    if (checkpoint && num_frames % ckpt_stride == 0 && h_c0 != input->codec_eos_id) {
      if (!checkpoint(ctx, nullptr, 0)) return 0;
      if (num_frames - decoded == kTileFrames) {
        e = run_decoder_f32(o, num_frames, pcm_f32, pcm_i16,
                            decoded, sampling->max_frames);
        if (e) return drain_stream(o, e);
        const auto* pcm = pcm_i16 + decoded * CUTEAFD_TTS_SAMPLES_PER_FRAME;
        if (!checkpoint(ctx, pcm, kTileFrames)) return 0;
        decoded = num_frames;
      }
    }
  }

  if (codes && num_frames > 0) {
    e = static_cast<int32_t>(cudaMemcpyAsync(
        codes, o->t_all_codes,
        size_t(num_frames) * CUTEAFD_TTS_NUM_CODE_GROUPS * sizeof(int32_t),
        cudaMemcpyDeviceToHost, o->stream));
    e = drain_stream(o, e);
    if (e) return e;
  }

  // 4. Decode codes -> explicit-F32 12Hz waveform
  if (num_frames > 0 && (pcm_f32 || pcm_i16)) {
    // The max-frame path exits with the last codes copy still queued.
    if (checkpoint) {
      if (hit_max && (e = drain_stream(o, 0))) return e;
      if (!checkpoint(ctx, nullptr, 0)) return 0;
    }
    // A single tile has never emitted a prefix. Keep its original shape.
    e = run_decoder_f32(o, num_frames, pcm_f32, pcm_i16,
                        decoded, num_frames <= kTileFrames ? num_frames : sampling->max_frames);
    if (e) return drain_stream(o, e);
  }

  output->out_num_frames = num_frames;
  output->out_hit_max_frames = hit_max ? 1u : 0u;
  ++o->ledger.utterances;
  o->ledger.frames_generated += num_frames;
  return 0;
}

extern "C" int32_t cuteafd_tts_decode_codes(void* owner,
                                            const int32_t* codes,
                                            uint32_t num_frames,
                                            float* out_pcm_f32,
                                            int16_t* out_pcm_i16,
                                            uint64_t max_samples) {
  if (!owner || !codes || num_frames == 0 || (!out_pcm_f32 && !out_pcm_i16)) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted || !o->weights_committed || num_frames > o->spec.max_decode_frames) {
    return cudaErrorInvalidValue;
  }
  if (max_samples < uint64_t(num_frames) * CUTEAFD_TTS_SAMPLES_PER_FRAME) {
    return cudaErrorInvalidValue;
  }

  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }

  e = static_cast<int32_t>(cudaMemcpyAsync(
      o->t_all_codes, codes,
      size_t(num_frames) * CUTEAFD_TTS_NUM_CODE_GROUPS * sizeof(int32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return drain_stream(o, e);

  e = run_decoder_f32(o, num_frames, out_pcm_f32, out_pcm_i16, 0, num_frames);
  if (e) return drain_stream(o, e);
  return 0;
}

extern "C" int32_t cuteafd_tts_talker_prefill_oracle(void* owner,
                                                     const cuteafd_tts_piece_input* input,
                                                     float* out_logits_f32,
                                                     float* out_past_hidden_f32,
                                                     uint32_t* out_prefill_len) {
  if (!owner || !input || !out_logits_f32 || !out_past_hidden_f32 || !out_prefill_len) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted || !o->weights_committed) return cudaErrorInvalidValue;
  uint32_t checked_prefill_len = 0;
  if (validate_prefill_input(o, input, &checked_prefill_len) != 0) {
    return cudaErrorInvalidValue;
  }

  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }

  o->next_valid_talker_pos = -1;
  uint32_t prefill_len = 0;
  e = run_talker_prefill(o, input, &prefill_len);
  if (e) return drain_stream(o, e);

  tts_bf16_to_f32_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
      o->t_past_hidden, o->d_wav_f32, kTalkerHidden);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      out_logits_f32, o->t_logits_f32, size_t(kTalkerVocab) * sizeof(float),
      cudaMemcpyDeviceToHost, o->stream));
  if (e) return drain_stream(o, e);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      out_past_hidden_f32, o->d_wav_f32, size_t(kTalkerHidden) * sizeof(float),
      cudaMemcpyDeviceToHost, o->stream));
  e = drain_stream(o, e);
  if (e) return e;
  *out_prefill_len = prefill_len;
  o->next_valid_talker_pos = static_cast<int32_t>(prefill_len);
  return 0;
}

extern "C" int32_t cuteafd_tts_talker_step_oracle(void* owner,
                                                  const int32_t* frame_codes,
                                                  uint32_t position,
                                                  float* out_logits_f32,
                                                  float* out_past_hidden_f32) {
  if (!owner || !frame_codes || !out_logits_f32 || !out_past_hidden_f32) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted || !o->weights_committed ||
      o->next_valid_talker_pos < 0 ||
      position != static_cast<uint32_t>(o->next_valid_talker_pos) ||
      position >= o->spec.max_talker_positions ||
      !valid_frame_codes(frame_codes)) {
    return cudaErrorInvalidValue;
  }

  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }

  o->next_valid_talker_pos = -1;
  e = static_cast<int32_t>(cudaMemcpyAsync(
      o->t_step_codes, frame_codes, CUTEAFD_TTS_NUM_CODE_GROUPS * sizeof(int32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return drain_stream(o, e);

  TtsCpEmbedTables cp_tables{};
  for (int k = 0; k < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++k) {
    cp_tables.tables[k] = w_bf16(o, o->spec.cp_codec_embedding[k]);
  }
  tts_sum_codec_plus_pad_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
      w_bf16(o, o->spec.talker_codec_embedding), cp_tables,
      o->t_tts_pad_embed, o->t_step_codes, o->t_hidden, kTalkerHidden);

  e = run_qwen3_bf16_layers(o, o->spec.talker_layers, CUTEAFD_TTS_TALKER_LAYERS,
                            o->spec.talker_norm, o->talker_k_cache, o->talker_v_cache,
                            static_cast<int32_t>(o->spec.max_talker_positions),
                            o->t_hidden, 1, static_cast<int32_t>(position));
  if (e) return drain_stream(o, e);

  e = static_cast<int32_t>(cudaMemcpyAsync(o->t_past_hidden, o->t_hidden,
                                           size_t(kTalkerHidden) * 2,
                                           cudaMemcpyDeviceToDevice, o->stream));
  if (e) return drain_stream(o, e);

  e = linear_bf16_to_f32(o, o->t_past_hidden, o->spec.talker_codec_head,
                         1, kTalkerVocab, kTalkerHidden, o->t_logits_f32);
  if (e) return drain_stream(o, e);

  tts_bf16_to_f32_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
      o->t_past_hidden, o->d_wav_f32, kTalkerHidden);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      out_logits_f32, o->t_logits_f32, size_t(kTalkerVocab) * sizeof(float),
      cudaMemcpyDeviceToHost, o->stream));
  if (e) return drain_stream(o, e);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      out_past_hidden_f32, o->d_wav_f32, size_t(kTalkerHidden) * sizeof(float),
      cudaMemcpyDeviceToHost, o->stream));
  e = drain_stream(o, e);
  if (e) return e;
  o->next_valid_talker_pos = static_cast<int32_t>(position + 1);
  return 0;
}

extern "C" int32_t cuteafd_tts_code_predictor_oracle(void* owner,
                                                     const float* past_hidden_f32,
                                                     const int32_t* frame_codes,
                                                     float* out_logits_f32) {
  if (!owner || !past_hidden_f32 || !frame_codes || !out_logits_f32) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<TtsOwner*>(owner);
  if (o->faulted || !o->weights_committed || !valid_frame_codes(frame_codes)) {
    return cudaErrorInvalidValue;
  }

  int cur = -1;
  int32_t e = static_cast<int32_t>(cudaGetDevice(&cur));
  if (e) return e;
  if (cur != o->device) {
    e = static_cast<int32_t>(cudaSetDevice(o->device));
    if (e) return e;
  }

  e = static_cast<int32_t>(cudaMemcpyAsync(
      o->d_wav_f32, past_hidden_f32, size_t(kTalkerHidden) * sizeof(float),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return drain_stream(o, e);
  tts_f32_to_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
      o->d_wav_f32, o->t_past_hidden, kTalkerHidden);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      o->t_step_codes, frame_codes, CUTEAFD_TTS_NUM_CODE_GROUPS * sizeof(int32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return drain_stream(o, e);

  // Step 0: [past_hidden, talker_codec_embed(c0)] -> lm_head[0]
  tts_assemble_cp_prefill_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
      o->t_past_hidden, w_bf16(o, o->spec.talker_codec_embedding),
      o->t_step_codes, o->t_hidden, kTalkerHidden);
  e = run_qwen3_bf16_layers(o, o->spec.cp_layers, CUTEAFD_TTS_CP_LAYERS,
                            o->spec.cp_norm, o->cp_k_cache, o->cp_v_cache,
                            kCpMaxPositions, o->t_hidden, 2, 0);
  if (e) return drain_stream(o, e);
  e = linear_bf16_to_f32(o, o->t_hidden + kTalkerHidden, o->spec.cp_lm_head[0],
                         1, kCpVocab, kTalkerHidden, o->t_logits_f32);
  if (e) return drain_stream(o, e);
  e = static_cast<int32_t>(cudaMemcpyAsync(
      out_logits_f32, o->t_logits_f32, size_t(kCpVocab) * sizeof(float),
      cudaMemcpyDeviceToHost, o->stream));
  if (e) return drain_stream(o, e);

  // Steps k = 1..14 (teacher-forced using frame_codes[k])
  for (int k = 1; k < CUTEAFD_TTS_NUM_CODE_GROUPS - 1; ++k) {
    tts_embed_gather_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, o->stream>>>(
        w_bf16(o, o->spec.cp_codec_embedding[k - 1]), o->t_step_codes + k,
        o->t_hidden, 1, kTalkerHidden, kCpVocab);
    e = run_qwen3_bf16_layers(o, o->spec.cp_layers, CUTEAFD_TTS_CP_LAYERS,
                              o->spec.cp_norm, o->cp_k_cache, o->cp_v_cache,
                              kCpMaxPositions, o->t_hidden, 1, k + 1);
    if (e) return drain_stream(o, e);
    e = linear_bf16_to_f32(o, o->t_hidden, o->spec.cp_lm_head[k],
                           1, kCpVocab, kTalkerHidden, o->t_logits_f32);
    if (e) return drain_stream(o, e);
    e = static_cast<int32_t>(cudaMemcpyAsync(
        out_logits_f32 + static_cast<int64_t>(k) * kCpVocab, o->t_logits_f32,
        size_t(kCpVocab) * sizeof(float), cudaMemcpyDeviceToHost, o->stream));
    if (e) return drain_stream(o, e);
  }
  return drain_stream(o, 0);
}

// ===========================================================================
// Standalone Low-Level CUDA Kernel C ABI (`cuteafd_cuda_tts_*`)
// ===========================================================================

extern "C" int32_t cuteafd_cuda_tts_rope_neox_bf16(uint16_t* x, int32_t seq_len, int32_t num_heads,
                                                   int32_t head_dim, int32_t pos_offset,
                                                   double theta, void* stream) {
  if (!x || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t total = static_cast<int64_t>(seq_len) * num_heads * (head_dim / 2);
  tts_rope_neox_bf16_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, seq_len, num_heads, head_dim, pos_offset, theta);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_rope_neox_f32(float* x, int32_t seq_len, int32_t num_heads,
                                                  int32_t head_dim, int32_t pos_offset,
                                                  double theta, void* stream) {
  if (!x || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t total = static_cast<int64_t>(seq_len) * num_heads * (head_dim / 2);
  tts_rope_neox_f32_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, seq_len, num_heads, head_dim, pos_offset, theta);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_qk_rmsnorm_rope_kv_bf16(
    uint16_t* q, uint16_t* k, const uint16_t* v,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    uint16_t* k_cache, uint16_t* v_cache,
    int32_t seq_len, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float rms_eps, double rope_theta, void* stream) {
  if (!q || !k || !v || !q_norm_w || !k_norm_w || !k_cache || !v_cache ||
      seq_len <= 0 || pos_offset < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || (head_dim % 64) != 0 || head_dim > 512) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(num_q_heads + 2 * num_kv_heads, seq_len);
  tts_qk_rmsnorm_rope_kv_bf16_kernel<<<grid, head_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
      q, k, v, q_norm_w, k_norm_w, k_cache, v_cache,
      seq_len, pos_offset, num_q_heads, num_kv_heads, head_dim, rms_eps, rope_theta);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_gqa_bf16(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    uint16_t* out, int32_t q_len, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, void* stream) {
  if (!q || !k_cache || !v_cache || !out || q_len <= 0 || pos_offset < 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
      head_dim != 128) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(num_q_heads, q_len);
  tts_gqa_bf16_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      q, k_cache, v_cache, out, q_len, pos_offset, num_q_heads, num_kv_heads, head_dim);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_swa_mha_f32(
    const float* q, const float* k, const float* v, float* out,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t sliding_window, void* stream) {
  if (!q || !k || !v || !out || seq_len <= 0 || num_heads <= 0 || head_dim != 64) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(num_heads, seq_len);
  tts_swa_mha_f32_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      q, k, v, out, seq_len, num_heads, head_dim, sliding_window);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_sample_codebook0(
    const float* logits_f32, uint8_t* seen_mask, int32_t* out_token,
    int32_t vocab_size, int32_t codec_eos_id, uint32_t frame_idx,
    uint32_t min_new_tokens, float repetition_penalty,
    uint32_t do_sample, float temperature, uint32_t top_k, float top_p,
    uint64_t utterance_seed, void* stream) {
  if (!logits_f32 || !out_token || vocab_size <= 0 || vocab_size > 3072 ||
      !valid_sampling_scalars(do_sample, temperature, top_p, repetition_penalty)) {
    return cudaErrorInvalidValue;
  }
  tts_sample_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, seen_mask, out_token,
      vocab_size, 1, codec_eos_id, frame_idx, 0, min_new_tokens, repetition_penalty,
      do_sample, temperature, top_k, top_p, utterance_seed);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_sample_subcode(
    const float* logits_f32, int32_t* out_token,
    int32_t vocab_size, uint32_t frame_idx, uint32_t codebook_idx,
    uint32_t do_sample, float temperature, uint32_t top_k, float top_p,
    uint64_t utterance_seed, void* stream) {
  if (!logits_f32 || !out_token || vocab_size <= 0 || vocab_size > 3072 ||
      codebook_idx == 0 || codebook_idx >= CUTEAFD_TTS_NUM_CODE_GROUPS ||
      !valid_sampling_scalars(do_sample, temperature, top_p, 1.0f)) {
    return cudaErrorInvalidValue;
  }
  tts_sample_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      logits_f32, nullptr, out_token,
      vocab_size, 0, -1, frame_idx, codebook_idx, 0, 1.0f,
      do_sample, temperature, top_k, top_p, utterance_seed);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_snake_beta_f32(
    const float* x, const float* alpha, const float* beta, float* out,
    int32_t seq_len, int32_t channels, void* stream) {
  if (!x || !alpha || !beta || !out || seq_len <= 0 || channels <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t total = static_cast<int64_t>(seq_len) * channels;
  tts_snake_beta_f32_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, alpha, beta, out, seq_len, channels);
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t cuteafd_cuda_tts_clamp_pcm16_f32(
    const float* x, float* out_f32, int16_t* out_i16, int64_t count, void* stream) {
  if (!x || (!out_f32 && !out_i16) || count <= 0) return cudaErrorInvalidValue;
  tts_clamp_pcm16_f32_kernel<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      x, out_f32, out_i16, count);
  return static_cast<int32_t>(cudaGetLastError());
}
