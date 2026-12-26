#include "memory_failure.h"
// Shared NeoX-RoPE + QK-Norm + Paged BF16 GQA kernels (reusable by #1293)
// and fixed-workspace Qwen3-ASR-0.6B BF16 text decoder runtime.
//
// Invariants enforced throughout:
// - Every pool-scaled KV offset (page_id * page_stride) uses 64-bit int64_t arithmetic.
// - Zero live request counts in compile/cache keys.
// - Decode batching (rows <= 4) uses row-independent warp-GEMV and CTA-per-(row,head)
//   kernels so decode_batch_1 == decode_batch_N is bitwise identical.
#include "cuteafd_qwen3_asr_decoder.h"
#include "cuteafd_media_backings.h"
#include "blas_owner.h"
#include "common.h"
#include "cuteafd_vision.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

namespace {

constexpr uint64_t kBlasBytes = 8ULL << 20;
constexpr int kLayers = CUTEAFD_QWEN3_ASR_DEC_LAYERS;
constexpr int kHidden = CUTEAFD_QWEN3_ASR_DEC_HIDDEN;
constexpr int kIntermediate = CUTEAFD_QWEN3_ASR_DEC_INTERMEDIATE;
constexpr int kQHeads = CUTEAFD_QWEN3_ASR_DEC_Q_HEADS;
constexpr int kKvHeads = CUTEAFD_QWEN3_ASR_DEC_KV_HEADS;
constexpr int kHeadDim = CUTEAFD_QWEN3_ASR_DEC_HEAD_DIM;
constexpr int kQDim = kQHeads * kHeadDim;   // 2048
constexpr int kKvDim = kKvHeads * kHeadDim; // 1024
constexpr int kVocab = CUTEAFD_QWEN3_ASR_DEC_VOCAB;
constexpr int kPageSize = CUTEAFD_QWEN3_ASR_DEC_PAGE_SIZE;
constexpr int kMaxPrefillRows = CUTEAFD_QWEN3_ASR_DEC_MAX_PREFILL_ROWS;
constexpr int kMaxDecodeRows = CUTEAFD_QWEN3_ASR_DEC_MAX_DECODE_ROWS;
constexpr uint32_t kMaxPoolTokens = 65536;

inline uint64_t align256(uint64_t n) { return (n + 255ULL) & ~255ULL; }

// --- Shared Reusable Kernel 1: Per-Head QK-RMSNorm + 1D NeoX RoPE + Paged KV Store ---
// Grid: (rows, num_q_heads + num_kv_heads), Block: head_dim / 2 (up to 128 threads).
__global__ void qwen3_qknorm_neox_rope_kv_store_bf16_kernel(
    uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_table,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float rms_eps,
    float rope_theta) {
  __shared__ float s_sq[128];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t pair = static_cast<int32_t>(threadIdx.x);
  const int32_t half = head_dim / 2;
  if (row >= rows || head >= num_q_heads + num_kv_heads || pair >= half) return;

  const bool is_q = (head < num_q_heads);
  const int32_t local_head = is_q ? head : (head - num_q_heads);
  const int32_t pos = positions[row];
  if (pos < 0) return;

  const uint16_t* src_vec = is_q
      ? (q + (static_cast<int64_t>(row) * num_q_heads + local_head) * head_dim)
      : (k_in + (static_cast<int64_t>(row) * num_kv_heads + local_head) * head_dim);
  const uint16_t* norm_w = is_q ? q_norm_w : k_norm_w;

  const float x0 = bf16_to_f32(src_vec[pair]);
  const float x1 = bf16_to_f32(src_vec[pair + half]);
  s_sq[pair] = x0 * x0 + x1 * x1;
  __syncthreads();

  // Tree reduction over half (power-of-two padded in shared memory or generic).
  if (pair == 0) {
    float total = 0.0f;
    for (int32_t i = 0; i < half; ++i) {
      total += s_sq[i];
    }
    s_sq[0] = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = s_sq[0];

  // Keep FP32 precision across per-head RMSNorm + 1D NeoX RoPE, rounding once to BF16.
  const float n0 = (x0 * inv_rms) * bf16_to_f32(norm_w[pair]);
  const float n1 = (x1 * inv_rms) * bf16_to_f32(norm_w[pair + half]);

  // 1D NeoX half-split rotate_half: d paired with d + head_dim/2
  const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta),
                                    (2.0 * static_cast<double>(pair)) / static_cast<double>(head_dim));
  const double angle = static_cast<double>(pos) * inv_freq;
  double s_d = 0.0, c_d = 0.0;
  sincos(angle, &s_d, &c_d);
  const float c = static_cast<float>(c_d);
  const float s = static_cast<float>(s_d);

  const uint16_t r0 = f32_to_bf16(n0 * c - n1 * s);
  const uint16_t r1 = f32_to_bf16(n1 * c + n0 * s);

  if (is_q) {
    uint16_t* dst_q = q + (static_cast<int64_t>(row) * num_q_heads + local_head) * head_dim;
    dst_q[pair] = r0;
    dst_q[pair + half] = r1;
  } else {
    const int64_t logical_page = static_cast<int64_t>(pos) / static_cast<int64_t>(page_size);
    if (logical_page < 0 || logical_page >= static_cast<int64_t>(max_pages)) return;
    const int64_t slot = static_cast<int64_t>(pos) % static_cast<int64_t>(page_size);
    const int64_t pt_idx = static_cast<int64_t>(row) * static_cast<int64_t>(page_table_stride) + logical_page;
    const int64_t page_id = static_cast<int64_t>(page_table[pt_idx]);
    if (page_id < 0) return;

    // Strictly 64-bit pool-scaled addressing (page_id * page_stride in int64_t).
    const int64_t page_stride =
        static_cast<int64_t>(num_kv_heads) * static_cast<int64_t>(page_size) * static_cast<int64_t>(head_dim);
    const int64_t kv_base =
        page_id * page_stride +
        (static_cast<int64_t>(local_head) * static_cast<int64_t>(page_size) + slot) *
            static_cast<int64_t>(head_dim);

    k_cache[kv_base + pair] = r0;
    k_cache[kv_base + pair + half] = r1;

    const uint16_t* src_v =
        v_in + (static_cast<int64_t>(row) * num_kv_heads + local_head) * head_dim;
    v_cache[kv_base + pair] = src_v[pair];
    v_cache[kv_base + pair + half] = src_v[pair + half];
  }
}

// --- Shared Reusable Kernel 2: Causal Paged BF16 GQA -------------------------
// Keep the original warp reduction tree in both paths. Splitting the online
// softmax across CTAs instead would change rounding in the value recurrence.
__device__ __forceinline__ float gqa_dot(float q0, float q1, float q2, float q3,
                                         const uint16_t* k_vec, int lane) {
  float dot = q0 * bf16_to_f32(k_vec[lane]);
  dot = fmaf(q1, bf16_to_f32(k_vec[lane + 32]), dot);
  dot = fmaf(q2, bf16_to_f32(k_vec[lane + 64]), dot);
  dot = fmaf(q3, bf16_to_f32(k_vec[lane + 96]), dot);

  // Deterministic full-warp reduction (every lane gets identical score).
  dot += __shfl_xor_sync(0xffffffffu, dot, 16);
  dot += __shfl_xor_sync(0xffffffffu, dot, 8);
  dot += __shfl_xor_sync(0xffffffffu, dot, 4);
  dot += __shfl_xor_sync(0xffffffffu, dot, 2);
  dot += __shfl_xor_sync(0xffffffffu, dot, 1);

  return dot;
}

// The MLP gate is dead until after attention and its output projection.
// Reserve the same region per row even for C1. No dynamic workspace or sizing
// decisions based on batch width, and no change to the admission ledger.
constexpr uint64_t kGateBytes = uint64_t(kMaxPrefillRows) * kIntermediate * sizeof(uint16_t);
constexpr int kScoreStride = kGateBytes / (kMaxDecodeRows * kQHeads * sizeof(float));
static_assert(kHeadDim == 128 && kScoreStride == 12288);

__host__ __device__ __forceinline__ bool stage_scores(int length) {
  return length >= 1024 && length <= kScoreStride;
}

__global__ void asr_page_scores(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const int32_t* __restrict__ pages, const int32_t* __restrict__ lengths,
    float* __restrict__ scores, int stride, float scale) {
  const int row = blockIdx.y;
  const int len = lengths[row];
  if (!stage_scores(len)) return;
  const int head = blockIdx.x;
  const int kv_head = head / (kQHeads / kKvHeads);
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int index = row * kQHeads + head;
  const auto* query = q + index * kHeadDim + lane;
  const float q0 = bf16_to_f32(query[0]) * scale;
  const float q1 = bf16_to_f32(query[32]) * scale;
  const float q2 = bf16_to_f32(query[64]) * scale;
  const float q3 = bf16_to_f32(query[96]) * scale;
  for (int lp = blockIdx.z; lp < stride && lp * kPageSize < len; lp += gridDim.z) {
    const int64_t pid = pages[row * stride + lp];
    if (pid < 0) continue;
    const auto* page = k + (pid * kKvHeads + kv_head) * kPageSize * kHeadDim;
    for (int slot = warp; slot < kPageSize; slot += 8) {
      const int t = lp * kPageSize + slot;
      if (t >= len) break;
      const float dot = gqa_dot(q0, q1, q2, q3, page + slot * kHeadDim, lane);
      if (lane == 0) scores[index * kScoreStride + t] = dot;
    }
  }
}

// Fast path for head_dim == 128:
// Grid: (num_q_heads, rows), Block: 128 (4 warps of 32 threads).
// Each warp holds all 128 Q floats (4 per lane), processes tokens t = warp, warp+4, ...
// with ZERO __syncthreads() in the KV loop, then performs one 4-warp FP32 merge at the end.
// Depends ONLY on kv_lens[row] and page_table[row], guaranteeing bitwise batch invariance.
template <bool Staged>
__global__ void gqa_bf16_paged_hd128_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float scale, const float* __restrict__ scores) {
  constexpr int kWarps = 4;
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][128];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (q_head >= num_q_heads || row >= rows) return;

  const int32_t kv_len = kv_lens[row];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (kv_len <= 0) {
    out[(static_cast<int64_t>(row) * num_q_heads + q_head) * 128 + tid] = 0;
    return;
  }

  const int32_t gqa_group = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_group;
  const uint16_t* q_vec = q + (static_cast<int64_t>(row) * num_q_heads + q_head) * 128;

  // Each lane holds 4 elements of Q: d = lane, lane+32, lane+64, lane+96
  const float q0 = bf16_to_f32(q_vec[lane]) * scale;
  const float q1 = bf16_to_f32(q_vec[lane + 32]) * scale;
  const float q2 = bf16_to_f32(q_vec[lane + 64]) * scale;
  const float q3 = bf16_to_f32(q_vec[lane + 96]) * scale;

  const int64_t page_stride =
      static_cast<int64_t>(num_kv_heads) * static_cast<int64_t>(page_size) * 128LL;
  const int64_t pt_row_base = static_cast<int64_t>(row) * static_cast<int64_t>(page_table_stride);

  float m_w = -CUDART_INF_F;
  float l_w = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  const int32_t num_used_pages = (kv_len + page_size - 1) / page_size;
  for (int32_t lp = 0; lp < num_used_pages && lp < max_pages; ++lp) {
    const int64_t page_id = static_cast<int64_t>(page_table[pt_row_base + lp]);
    if (page_id < 0) continue;
    const int64_t page_kv_head_base =
        page_id * page_stride +
        static_cast<int64_t>(kv_head) * static_cast<int64_t>(page_size) * 128LL;
    const int32_t page_tokens = min(page_size, kv_len - lp * page_size);

#pragma unroll (Staged ? 4 : 1)
    for (int32_t slot = warp; slot < page_tokens; slot += kWarps) {
      const int64_t tok_base = page_kv_head_base + static_cast<int64_t>(slot) * 128LL;
      const uint16_t* k_vec = k_cache + tok_base;
      const uint16_t* v_vec = v_cache + tok_base;

      float dot;
      if (Staged && stage_scores(kv_len)) {
        dot = scores[(row * kQHeads + q_head) * kScoreStride + lp * kPageSize + slot];
      } else {
        dot = gqa_dot(q0, q1, q2, q3, k_vec, lane);
      }

      const float new_m = fmaxf(m_w, dot);
      const float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
      const float p = expf(dot - new_m);
      l_w = l_w * alpha + p;
      m_w = new_m;

      a0 = fmaf(p, bf16_to_f32(v_vec[lane]), a0 * alpha);
      a1 = fmaf(p, bf16_to_f32(v_vec[lane + 32]), a1 * alpha);
      a2 = fmaf(p, bf16_to_f32(v_vec[lane + 64]), a2 * alpha);
      a3 = fmaf(p, bf16_to_f32(v_vec[lane + 96]), a3 * alpha);
    }
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_acc[warp][lane] = a0;
  s_acc[warp][lane + 32] = a1;
  s_acc[warp][lane + 64] = a2;
  s_acc[warp][lane + 96] = a3;
  __syncthreads();

  float m_all = -CUDART_INF_F;
  for (int w = 0; w < kWarps; ++w) {
    if (s_l[w] > 0.0f) {
      m_all = fmaxf(m_all, s_m[w]);
    }
  }
  float l_all = 0.0f;
  float acc_all = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    if (s_l[w] > 0.0f) {
      const float scale_w = expf(s_m[w] - m_all);
      l_all += s_l[w] * scale_w;
      acc_all += s_acc[w][tid] * scale_w;
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  out[(static_cast<int64_t>(row) * num_q_heads + q_head) * 128 + tid] = f32_to_bf16(acc_all * inv_l);
}

// Generic even head_dim <= 256 fallback (same 64-bit addressing & batch invariance).
__global__ void gqa_bf16_paged_generic_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float scale) {
  __shared__ float s_dot[256];
  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (q_head >= num_q_heads || row >= rows || d >= head_dim) return;

  const int32_t kv_len = kv_lens[row];
  if (kv_len <= 0) {
    out[(static_cast<int64_t>(row) * num_q_heads + q_head) * head_dim + d] = 0;
    return;
  }
  const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);
  const float q_d = bf16_to_f32(q[(static_cast<int64_t>(row) * num_q_heads + q_head) * head_dim + d]) * scale;
  const int64_t page_stride =
      static_cast<int64_t>(num_kv_heads) * static_cast<int64_t>(page_size) * static_cast<int64_t>(head_dim);
  const int64_t pt_row_base = static_cast<int64_t>(row) * static_cast<int64_t>(page_table_stride);

  float m = -CUDART_INF_F;
  float l = 0.0f;
  float acc = 0.0f;
  const int32_t num_used_pages = (kv_len + page_size - 1) / page_size;
  for (int32_t lp = 0; lp < num_used_pages && lp < max_pages; ++lp) {
    const int64_t page_id = static_cast<int64_t>(page_table[pt_row_base + lp]);
    if (page_id < 0) continue;
    const int64_t head_page_base =
        page_id * page_stride +
        static_cast<int64_t>(kv_head) * static_cast<int64_t>(page_size) * static_cast<int64_t>(head_dim);
    const int32_t page_tokens = min(page_size, kv_len - lp * page_size);
    for (int32_t slot = 0; slot < page_tokens; ++slot) {
      const int64_t tok_base = head_page_base + static_cast<int64_t>(slot) * static_cast<int64_t>(head_dim);
      s_dot[d] = q_d * bf16_to_f32(k_cache[tok_base + d]);
      __syncthreads();
      if (d == 0) {
        float sum = 0.0f;
        for (int32_t i = 0; i < head_dim; ++i) sum += s_dot[i];
        s_dot[0] = sum;
      }
      __syncthreads();
      const float score = s_dot[0];
      const float new_m = fmaxf(m, score);
      const float alpha = (l > 0.0f) ? expf(m - new_m) : 0.0f;
      const float p = expf(score - new_m);
      l = l * alpha + p;
      m = new_m;
      acc = fmaf(p, bf16_to_f32(v_cache[tok_base + d]), acc * alpha);
      __syncthreads();
    }
  }
  out[(static_cast<int64_t>(row) * num_q_heads + q_head) * head_dim + d] =
      f32_to_bf16((l > 0.0f) ? (acc / l) : 0.0f);
}

// --- Decoder Supporting Kernels (Bitwise Batch-Invariant for Decode) ---------

// Row-independent vectorized BF16 warp-GEMV:
// Grid: (ceil(N/4), rows), Block: 128 (4 warps, 1 warp per (row, out_col)).
// Exact same instruction & reduction order for rows=1 and rows=4 -> guaranteed
// bitwise decode_batch_1 == decode_batch_4 across every linear projection & lm_head.
template <bool OutF32>
__global__ void row_independent_gemv_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    void* __restrict__ out_void,
    int32_t rows,
    int32_t n_dim,
    int32_t k_dim) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (col >= n_dim || row >= rows) return;

  const uint16_t* rx = x + static_cast<int64_t>(row) * k_dim;
  const uint16_t* rw = w + static_cast<int64_t>(col) * k_dim;

  float sum = 0.0f;
  const int32_t k_vec = k_dim / 8;
  const uint4* vx = reinterpret_cast<const uint4*>(rx);
  const uint4* vw = reinterpret_cast<const uint4*>(rw);
  for (int32_t i = lane; i < k_vec; i += 32) {
    const uint4 a = vx[i];
    const uint4 b = vw[i];
    const uint16_t* pa = reinterpret_cast<const uint16_t*>(&a);
    const uint16_t* pb = reinterpret_cast<const uint16_t*>(&b);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      sum = fmaf(bf16_to_f32(pa[j]), bf16_to_f32(pb[j]), sum);
    }
  }
  // Handle any tail if k_dim % 8 != 0
  const int32_t tail_start = k_vec * 8;
  for (int32_t k = tail_start + lane; k < k_dim; k += 32) {
    sum = fmaf(bf16_to_f32(rx[k]), bf16_to_f32(rw[k]), sum);
  }

  sum += __shfl_down_sync(0xffffffffu, sum, 16);
  sum += __shfl_down_sync(0xffffffffu, sum, 8);
  sum += __shfl_down_sync(0xffffffffu, sum, 4);
  sum += __shfl_down_sync(0xffffffffu, sum, 2);
  sum += __shfl_down_sync(0xffffffffu, sum, 1);

  if (lane == 0) {
    const int64_t out_idx = static_cast<int64_t>(row) * n_dim + col;
    if constexpr (OutF32) {
      static_cast<float*>(out_void)[out_idx] = sum;
    } else {
      static_cast<uint16_t*>(out_void)[out_idx] = f32_to_bf16(sum);
    }
  }
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int32_t rows,
    int32_t vocab) {
  __shared__ float s_val[256];
  __shared__ uint32_t s_idx[256];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float* rl = logits + static_cast<int64_t>(row) * vocab;

  float best_v = -CUDART_INF_F;
  uint32_t best_i = 0;
  bool has_any = false;
  for (int32_t i = tid; i < vocab; i += 256) {
    const float v = rl[i];
    if (!isnan(v) && (!has_any || v > best_v || (v == best_v && static_cast<uint32_t>(i) < best_i))) {
      best_v = v;
      best_i = static_cast<uint32_t>(i);
      has_any = true;
    }
  }
  s_val[tid] = has_any ? best_v : -CUDART_INF_F;
  s_idx[tid] = has_any ? best_i : 0xffffffffu;
  __syncthreads();

  for (int step = 128; step > 0; step >>= 1) {
    if (tid < step) {
      const float rv = s_val[tid + step];
      const uint32_t ri = s_idx[tid + step];
      const float lv = s_val[tid];
      const uint32_t li = s_idx[tid];
      if (ri != 0xffffffffu &&
          (li == 0xffffffffu || rv > lv || (rv == lv && ri < li))) {
        s_val[tid] = rv;
        s_idx[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_ids[row] = (s_idx[0] == 0xffffffffu) ? 0u : s_idx[0];
  }
}

// --- Decoder Owner & Exact 256 B-Aligned Layout ------------------------------

struct DecoderOwner {
  cuteafd_qwen3_asr_decoder_spec spec{};
  cuteafd_qwen3_asr_decoder_ledger ledger{};
  int device = 0;
  int max_pages = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t sync_event = nullptr;
  std::shared_ptr<cuteafd::BlasOwner> blas_owner;
  cublasHandle_t blas = nullptr;

  unsigned char* weights = nullptr;
  unsigned char* kv = nullptr;
  unsigned char* workspace = nullptr;

  // Workspace pointers (exact 256 B aligned):
  uint16_t* hidden = nullptr;
  uint16_t* norm = nullptr;
  uint16_t* q = nullptr;
  uint16_t* k = nullptr;
  uint16_t* v = nullptr;
  uint16_t* attn_out = nullptr;
  uint16_t* proj_out = nullptr;
  uint16_t* gate = nullptr;
  uint16_t* up = nullptr;
  uint16_t* mlp_mid = nullptr;
  float* logits_f32 = nullptr;
  uint32_t* token_ids = nullptr;
  int32_t* positions = nullptr;
  int32_t* kv_lens = nullptr;
  uint32_t* audio_inject_indices = nullptr;
  int32_t* page_table = nullptr;
  uint32_t* argmax_out = nullptr;
  void* blas_workspace = nullptr;

  bool uploaded = false;
  bool external_backing = false;
};

int bs(cublasStatus_t s) { return cuteafd::raw_cuda_status(s); }

int drain(DecoderOwner* o, int first) {
  cudaError_t e = cudaStreamSynchronize(o->stream);
  return first ? first : static_cast<int>(e);
}

bool extent_ok(const cuteafd_qwen3_asr_decoder_spec& s, uint64_t offset, uint64_t bytes) {
  return (offset % 256ULL) == 0 && offset <= s.weight_bytes && bytes <= (s.weight_bytes - offset);
}

bool validate_decoder_spec(const cuteafd_qwen3_asr_decoder_spec& s) {
  if (s.abi_version != CUTEAFD_QWEN3_ASR_DECODER_ABI) return false;
  if (s.pool_tokens < kPageSize || (s.pool_tokens % kPageSize) != 0 || s.pool_tokens > kMaxPoolTokens)
    return false;
  if (s.tied_lm_head > 1u) return false;
  if (!std::isfinite(s.rms_eps) || s.rms_eps <= 0.0f) return false;
  if (!std::isfinite(s.rope_theta) || s.rope_theta <= 0.0f) return false;
  if (s.weight_bytes == 0 || (s.weight_bytes % 256ULL) != 0 || s.weight_bytes > (4ULL << 30))
    return false;

  const uint64_t emb_bytes = uint64_t(kVocab) * kHidden * 2;
  if (!extent_ok(s, s.embed_tokens_w, emb_bytes) ||
      !extent_ok(s, s.lm_head_w, emb_bytes) ||
      !extent_ok(s, s.final_norm_w, uint64_t(kHidden) * 2)) {
    return false;
  }
  if (s.tied_lm_head == 1u && s.lm_head_w != s.embed_tokens_w) return false;

  for (int i = 0; i < kLayers; ++i) {
    const auto& l = s.layers[i];
    if (!extent_ok(s, l.input_ln_w, uint64_t(kHidden) * 2) ||
        !extent_ok(s, l.post_ln_w, uint64_t(kHidden) * 2) ||
        !extent_ok(s, l.q_norm_w, uint64_t(kHeadDim) * 2) ||
        !extent_ok(s, l.k_norm_w, uint64_t(kHeadDim) * 2) ||
        !extent_ok(s, l.q_w, uint64_t(kQDim) * kHidden * 2) ||
        !extent_ok(s, l.k_w, uint64_t(kKvDim) * kHidden * 2) ||
        !extent_ok(s, l.v_w, uint64_t(kKvDim) * kHidden * 2) ||
        !extent_ok(s, l.o_w, uint64_t(kHidden) * kQDim * 2) ||
        !extent_ok(s, l.gate_w, uint64_t(kIntermediate) * kHidden * 2) ||
        !extent_ok(s, l.up_w, uint64_t(kIntermediate) * kHidden * 2) ||
        !extent_ok(s, l.down_w, uint64_t(kHidden) * kIntermediate * 2)) {
      return false;
    }
  }
  return true;
}

void layout_decoder(DecoderOwner* o) {
  o->max_pages = static_cast<int>(o->spec.pool_tokens / kPageSize);
  const uint64_t kv_bytes =
      uint64_t(kLayers) * 2ULL * uint64_t(o->max_pages) * kKvHeads * kPageSize * kHeadDim * sizeof(uint16_t);

  uint64_t cursor = 0;
  auto take = [&](auto& ptr, uint64_t bytes) {
    using P = typename std::remove_reference<decltype(ptr)>::type;
    ptr = o->workspace ? reinterpret_cast<P>(o->workspace + cursor) : nullptr;
    cursor += align256(bytes);
  };

  take(o->hidden, uint64_t(kMaxPrefillRows) * kHidden * sizeof(uint16_t));
  take(o->norm, uint64_t(kMaxPrefillRows) * kHidden * sizeof(uint16_t));
  take(o->q, uint64_t(kMaxPrefillRows) * kQDim * sizeof(uint16_t));
  take(o->k, uint64_t(kMaxPrefillRows) * kKvDim * sizeof(uint16_t));
  take(o->v, uint64_t(kMaxPrefillRows) * kKvDim * sizeof(uint16_t));
  take(o->attn_out, uint64_t(kMaxPrefillRows) * kQDim * sizeof(uint16_t));
  take(o->proj_out, uint64_t(kMaxPrefillRows) * kHidden * sizeof(uint16_t));
  take(o->gate, kGateBytes);
  take(o->up, uint64_t(kMaxPrefillRows) * kIntermediate * sizeof(uint16_t));
  take(o->mlp_mid, uint64_t(kMaxPrefillRows) * kIntermediate * sizeof(uint16_t));
  take(o->logits_f32, uint64_t(kMaxDecodeRows) * kVocab * sizeof(float));
  take(o->token_ids, uint64_t(kMaxPrefillRows) * sizeof(uint32_t));
  take(o->positions, uint64_t(kMaxPrefillRows) * sizeof(int32_t));
  take(o->kv_lens, uint64_t(kMaxPrefillRows) * sizeof(int32_t));
  take(o->audio_inject_indices, uint64_t(kMaxPrefillRows) * sizeof(uint32_t));
  take(o->page_table, uint64_t(kMaxDecodeRows) * o->max_pages * sizeof(int32_t));
  take(o->argmax_out, uint64_t(kMaxDecodeRows) * sizeof(uint32_t));
  const uint64_t scratch_only = cursor;
  take(o->blas_workspace, kBlasBytes);

  o->ledger.weights = o->spec.weight_bytes;
  o->ledger.kv = kv_bytes;
  o->ledger.scratch = scratch_only;
  o->ledger.blas_workspace = kBlasBytes;
  o->ledger.workspace_total = cursor;
}

const uint16_t* dw(const DecoderOwner* o, uint64_t off) {
  return reinterpret_cast<const uint16_t*>(o->weights + off);
}

uint16_t* layer_k_cache(DecoderOwner* o, int layer) {
  const int64_t elems_per_plane =
      static_cast<int64_t>(o->max_pages) * kKvHeads * kPageSize * kHeadDim;
  return reinterpret_cast<uint16_t*>(o->kv) + static_cast<int64_t>(layer * 2) * elems_per_plane;
}

uint16_t* layer_v_cache(DecoderOwner* o, int layer) {
  const int64_t elems_per_plane =
      static_cast<int64_t>(o->max_pages) * kKvHeads * kPageSize * kHeadDim;
  return reinterpret_cast<uint16_t*>(o->kv) + static_cast<int64_t>(layer * 2 + 1) * elems_per_plane;
}

int bind_decoder_blas(DecoderOwner* o) {
  return bs(cuteafd::bind_blas(
      o->blas_owner, o->stream, o->blas_workspace, kBlasBytes,
      CUBLAS_DEFAULT_MATH, CUBLAS_ATOMICS_NOT_ALLOWED));
}

// Linear dispatch:
// - Decode (rows <= kMaxDecodeRows): row-independent warp-GEMV -> bitwise batch invariance!
// - Prefill (rows > kMaxDecodeRows): cuBLAS Tensor Core GEMM (FP32 accum).
int linear_bf16(
    DecoderOwner* o, const uint16_t* x, uint64_t w_off, int rows, int n, int k, uint16_t* y) {
  if (rows <= kMaxDecodeRows) {
    dim3 grid((n + 3) / 4, rows, 1);
    row_independent_gemv_bf16_kernel<false><<<grid, 128, 0, o->stream>>>(
        x, dw(o, w_off), y, rows, n, k);
    return static_cast<int>(cudaGetLastError());
  }
  int e = bind_decoder_blas(o);
  if (e) return e;
  const float one = 1.0f;
  const float zero = 0.0f;
  return bs(cublasGemmEx(
      o->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
      &one, dw(o, w_off), CUDA_R_16BF, k,
      x, CUDA_R_16BF, k,
      &zero, y, CUDA_R_16BF, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int linear_lm_head_f32(
    DecoderOwner* o, const uint16_t* x, int rows, float* logits_out) {
  // Always rows <= kMaxDecodeRows (1 for prefill tail, 1..4 for decode):
  // guaranteed bitwise identical across decode batch width.
  dim3 grid((kVocab + 3) / 4, rows, 1);
  row_independent_gemv_bf16_kernel<true><<<grid, 128, 0, o->stream>>>(
      x, dw(o, o->spec.lm_head_w), logits_out, rows, kVocab, kHidden);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

// Eager decode already has the validated lengths on the host. Coalesce
// adjacent rows of the same route, never choosing one route for a mixed batch.
// During capture always record the fixed pair: replay can cross either cutoff
// and both kernels consult device lengths. No host readback or graph variants.
extern "C" int32_t cuteafd_qwen3_asr_decode_gqa_bf16_async(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const int32_t* pages, const int32_t* lengths, uint16_t* out,
    float* scores, uint64_t score_bytes, const int32_t* host_lengths,
    int32_t rows, int32_t stride, float scale, void* cuda_stream) {
  auto stream = static_cast<cudaStream_t>(cuda_stream);
  if (!q || !k || !v || !pages || !lengths || !out || !scores || !host_lengths ||
      rows < 1 || rows > kMaxDecodeRows || stride <= 0 || stride > int(kMaxPoolTokens / kPageSize) ||
      score_bytes < kGateBytes || !std::isfinite(scale) || scale <= 0.0f) {
    return cudaErrorInvalidValue;
  }
  cudaStreamCaptureStatus capture;
  if (auto err = cudaStreamIsCapturing(stream, &capture)) return err;
  const bool fixed = capture != cudaStreamCaptureStatusNone;
  for (int first = 0; first < rows;) {
    const bool staged = fixed || stage_scores(host_lengths[first]);
    int end = first + 1;
    while (end < rows && (fixed || stage_scores(host_lengths[end]) == staged)) ++end;
    const int count = end - first;
    const auto* queries = q + first * kQDim;
    const auto* table = pages + static_cast<int64_t>(first) * stride;
    auto* result = out + first * kQDim;
    if (staged) {
      auto* scratch = scores + first * kQHeads * kScoreStride;
      asr_page_scores<<<dim3(kQHeads, count, 32), 256, 0, stream>>>(
          queries, k, table, lengths + first, scratch, stride, scale);
      if (auto err = cudaGetLastError()) return err;
      gqa_bf16_paged_hd128_kernel<true><<<dim3(kQHeads, count), 128, 0, stream>>>(
          queries, k, v, table, lengths + first, result, count, kQHeads, kKvHeads,
          kPageSize, stride, stride, scale, scratch);
    } else {
      gqa_bf16_paged_hd128_kernel<false><<<dim3(kQHeads, count), 128, 0, stream>>>(
          queries, k, v, table, lengths + first, result, count, kQHeads, kKvHeads,
          kPageSize, stride, stride, scale, nullptr);
    }
    if (auto err = cudaGetLastError()) return err;
    first = end;
  }
  return cudaSuccess;
}

namespace {

int run_transformer_layers(
    DecoderOwner* o,
    int rows,
    int page_table_stride,
    const int32_t* host_lengths = nullptr) {
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const int64_t hidden_elems = static_cast<int64_t>(rows) * kHidden;

  for (int layer = 0; layer < kLayers; ++layer) {
    const auto& l = o->spec.layers[layer];

    if (cuteafd_cuda_rmsnorm_bf16_async(
            o->hidden, dw(o, l.input_ln_w), o->norm, rows, kHidden, o->spec.rms_eps,
            o->stream) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }

    int e = linear_bf16(o, o->norm, l.q_w, rows, kQDim, kHidden, o->q);
    if (e) return e;
    e = linear_bf16(o, o->norm, l.k_w, rows, kKvDim, kHidden, o->k);
    if (e) return e;
    e = linear_bf16(o, o->norm, l.v_w, rows, kKvDim, kHidden, o->v);
    if (e) return e;

    uint16_t* kc = layer_k_cache(o, layer);
    uint16_t* vc = layer_v_cache(o, layer);

    if (cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async(
            o->q, o->k, o->v, dw(o, l.q_norm_w), dw(o, l.k_norm_w),
            o->positions, o->page_table, kc, vc,
            rows, kQHeads, kKvHeads, kHeadDim, kPageSize, o->max_pages,
            page_table_stride, o->spec.rms_eps, o->spec.rope_theta,
            static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }

    // Only decode_batch supplies per-row page tables. Prefill uses stride 0.
    if (page_table_stride != 0) {
      // The stream consumes all scores before the gate projection can overwrite them.
      e = cuteafd_qwen3_asr_decode_gqa_bf16_async(
          o->q, kc, vc, o->page_table, o->kv_lens, o->attn_out,
          reinterpret_cast<float*>(o->gate), kGateBytes, host_lengths, rows, page_table_stride,
          attn_scale, o->stream);
      if (e) return e;
    } else if (cuteafd_cuda_gqa_bf16_paged_async(
            o->q, kc, vc, o->page_table, o->kv_lens, o->attn_out,
            rows, kQHeads, kKvHeads, kHeadDim, kPageSize, o->max_pages,
            page_table_stride, attn_scale,
            static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }

    e = linear_bf16(o, o->attn_out, l.o_w, rows, kHidden, kQDim, o->proj_out);
    if (e) return e;
    if (cuteafd_cuda_residual_add_bf16_async(
            o->hidden, o->proj_out, o->hidden, hidden_elems,
            o->stream) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }

    if (cuteafd_cuda_rmsnorm_bf16_async(
            o->hidden, dw(o, l.post_ln_w), o->norm, rows, kHidden, o->spec.rms_eps,
            o->stream) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }

    e = linear_bf16(o, o->norm, l.gate_w, rows, kIntermediate, kHidden, o->gate);
    if (e) return e;
    e = linear_bf16(o, o->norm, l.up_w, rows, kIntermediate, kHidden, o->up);
    if (e) return e;
    if (cuteafd_cuda_qwen3_silu_mul_split_bf16_async(
            o->gate, o->up, o->mlp_mid, rows, kIntermediate,
            static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }
    e = linear_bf16(o, o->mlp_mid, l.down_w, rows, kHidden, kIntermediate, o->proj_out);
    if (e) return e;
    if (cuteafd_cuda_residual_add_bf16_async(
            o->hidden, o->proj_out, o->hidden, hidden_elems,
            o->stream) != CUTEAFD_STATUS_OK) {
      return cudaErrorLaunchFailure;
    }
  }
  return 0;
}

int release_decoder(DecoderOwner* o, uint32_t* released) {
  *released = 0;
  int previous = -1;
  cudaGetDevice(&previous);
  int first = static_cast<int>(cudaSetDevice(o->device));
  if (o->stream) first = drain(o, first);
  o->blas_owner.reset();
  o->blas = nullptr;
  if (o->sync_event) {
    int e = static_cast<int>(cudaEventDestroy(o->sync_event));
    if (!first) first = e;
    o->sync_event = nullptr;
  }
  if (o->weights) {
    if (o->external_backing) {
      o->weights = nullptr;
    } else {
      int e = static_cast<int>(cudaFree(o->weights));
      if (!e) {
        *released |= CUTEAFD_QWEN3_ASR_DEC_RELEASED_WEIGHTS;
        o->weights = nullptr;
      }
      if (!first) first = e;
    }
  }
  if (o->kv) {
    if (o->external_backing) {
      o->kv = nullptr;
    } else {
      int e = static_cast<int>(cudaFree(o->kv));
      if (!e) {
        *released |= CUTEAFD_QWEN3_ASR_DEC_RELEASED_KV;
        o->kv = nullptr;
      }
      if (!first) first = e;
    }
  }
  if (o->workspace) {
    if (o->external_backing) {
      o->workspace = nullptr;
    } else {
      int e = static_cast<int>(cudaFree(o->workspace));
      if (!e) {
        *released |= CUTEAFD_QWEN3_ASR_DEC_RELEASED_WORKSPACE;
        o->workspace = nullptr;
      }
      if (!first) first = e;
    }
  }
  if (o->stream) {
    int e = static_cast<int>(cudaStreamDestroy(o->stream));
    if (!first) first = e;
    o->stream = nullptr;
  }
  if (previous >= 0 && previous != o->device) cudaSetDevice(previous);
  return first;
}

}  // namespace

// --- Public Standalone Reusable Kernels --------------------------------------

extern "C" cuteafd_status_t cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async(
    uint16_t* q,
    const uint16_t* k_in,
    const uint16_t* v_in,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* page_table,
    uint16_t* k_cache,
    uint16_t* v_cache,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float rms_eps,
    float rope_theta,
    void* cuda_stream) {
  if (!q || !k_in || !v_in || !q_norm_w || !k_norm_w || !positions || !page_table ||
      !k_cache || !v_cache) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || (head_dim % 2) != 0 || head_dim > 256 ||
      page_size <= 0 || max_pages <= 0 || page_table_stride < 0 ||
      !std::isfinite(rms_eps) || rms_eps <= 0.0f ||
      !std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(num_q_heads + num_kv_heads), 1);
  dim3 block(static_cast<unsigned int>(head_dim / 2), 1, 1);
  qwen3_qknorm_neox_rope_kv_store_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(cuda_stream)>>>(
      q, k_in, v_in, q_norm_w, k_norm_w, positions, page_table, k_cache, v_cache,
      rows, num_q_heads, num_kv_heads, head_dim, page_size, max_pages,
      page_table_stride, rms_eps, rope_theta);
  return status_from_cuda(cudaGetLastError());
}

extern "C" cuteafd_status_t cuteafd_cuda_gqa_bf16_paged_async(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int32_t* page_table,
    const int32_t* kv_lens,
    uint16_t* out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float scale,
    void* cuda_stream) {
  if (!q || !k_cache || !v_cache || !page_table || !kv_lens || !out) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      (num_q_heads % num_kv_heads) != 0 ||
      head_dim <= 0 || (head_dim % 2) != 0 || head_dim > 256 ||
      page_size <= 0 || max_pages <= 0 || page_table_stride < 0 ||
      !std::isfinite(scale) || scale <= 0.0f) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(rows), 1);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  if (head_dim == 128) {
    gqa_bf16_paged_hd128_kernel<false><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, page_table, kv_lens, out,
        rows, num_q_heads, num_kv_heads, page_size, max_pages, page_table_stride, scale, nullptr);
  } else {
    gqa_bf16_paged_generic_kernel<<<grid, static_cast<unsigned int>(head_dim), 0, stream>>>(
        q, k_cache, v_cache, page_table, kv_lens, out,
        rows, num_q_heads, num_kv_heads, head_dim, page_size, max_pages, page_table_stride, scale);
  }
  return status_from_cuda(cudaGetLastError());
}

extern "C" cuteafd_status_t cuteafd_cuda_qwen3_argmax_f32_async(
    const float* logits,
    uint32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    void* cuda_stream) {
  if (!logits || !out_ids || rows <= 0 || vocab <= 0) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  argmax_f32_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(cuda_stream)>>>(
      logits, out_ids, rows, vocab);
  return status_from_cuda(cudaGetLastError());
}

// --- Public Qwen3-ASR Decoder Owner Lifecycle --------------------------------

extern "C" int32_t cuteafd_qwen3_asr_decoder_required(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    cuteafd_qwen3_asr_decoder_ledger* out) {
  if (!spec || !out || !validate_decoder_spec(*spec)) return cudaErrorInvalidValue;
  DecoderOwner o;
  o.spec = *spec;
  layout_decoder(&o);
  *out = o.ledger;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_create(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    uint64_t admitted_bytes,
    const cuteafd_qwen3_asr_decoder_tags* tags,
    void** out_owner) {
  if (!out_owner || !tags) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  cuteafd_qwen3_asr_decoder_ledger ledger{};
  int e = cuteafd_qwen3_asr_decoder_required(spec, &ledger);
  if (e) return e;
  if (admitted_bytes < ledger.weights + ledger.kv + ledger.workspace_total) {
    return cudaErrorMemoryAllocation;
  }
  e = static_cast<int>(cudaSetDevice(device));
  if (e) return e;

  auto* o = new (std::nothrow) DecoderOwner;
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->device = device;
  o->ledger = ledger;

  auto fail = [&](int rc) -> int32_t {
    uint32_t released = 0;
    release_decoder(o, &released);
    if (o->weights || o->kv || o->workspace) {
      *out_owner = o;
    } else {
      delete o;
    }
    return rc;
  };

  int low = 0, high = 0;
  e = static_cast<int>(cudaDeviceGetStreamPriorityRange(&low, &high));
  if (e) return fail(e);
  e = static_cast<int>(cudaStreamCreateWithPriority(&o->stream, cudaStreamNonBlocking, low));
  if (e) return fail(e);
  e = static_cast<int>(cudaEventCreateWithFlags(&o->sync_event, cudaEventDisableTiming));
  if (e) return fail(e);

  e = cuteafd_media_allocate(
      reinterpret_cast<void**>(&o->weights), ledger.weights, tags->weight_kind, tags->weight_owner);
  if (e) return fail(e);
  ++o->ledger.device_allocations;

  e = cuteafd_media_allocate(
      reinterpret_cast<void**>(&o->kv), ledger.kv, tags->kv_kind, tags->kv_owner);
  if (e) return fail(e);
  ++o->ledger.device_allocations;

  e = cuteafd_media_allocate(
      reinterpret_cast<void**>(&o->workspace), ledger.workspace_total,
      tags->workspace_kind, tags->workspace_owner);
  if (e) return fail(e);
  ++o->ledger.device_allocations;

  layout_decoder(o);

  e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
  if (e) return fail(e);
  o->blas = o->blas_owner->gemm;
  e = bind_decoder_blas(o);
  if (e) return fail(e);

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_create_external_cold(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    void** out_owner) {
  if (!out_owner) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  cuteafd_qwen3_asr_decoder_ledger ledger{};
  int e = cuteafd_qwen3_asr_decoder_required(spec, &ledger);
  if (e) return e;
  e = static_cast<int>(cudaSetDevice(device));
  if (e) return e;

  auto* o = new (std::nothrow) DecoderOwner;
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->device = device;
  o->ledger = ledger;
  o->ledger.device_allocations = 0;
  o->external_backing = true;

  auto fail = [&](int rc) -> int32_t {
    uint32_t released = 0;
    release_decoder(o, &released);
    delete o;
    return rc;
  };

  int low = 0, high = 0;
  e = static_cast<int>(cudaDeviceGetStreamPriorityRange(&low, &high));
  if (e) return fail(e);
  e = static_cast<int>(cudaStreamCreateWithPriority(&o->stream, cudaStreamNonBlocking, low));
  if (e) return fail(e);
  e = static_cast<int>(cudaEventCreateWithFlags(&o->sync_event, cudaEventDisableTiming));
  if (e) return fail(e);

  // Pre-warm thread-local cuBLAS handle at boot (shares the ASR worker thread's BlasOwner
  // with AudioOwner -> 0 B extra VRAM and 0 ms first-wake init) with ZERO sidecar arenas.
  e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
  if (e) return fail(e);
  o->blas = o->blas_owner->gemm;

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_bind_external_va(
    void* opaque,
    void* weights_va,
    uint64_t weights_bytes,
    void* kv_va,
    uint64_t kv_bytes,
    void* workspace_va,
    uint64_t workspace_bytes) {
  if (!opaque || !weights_va || !kv_va || !workspace_va) return cudaErrorInvalidValue;
  if ((reinterpret_cast<uintptr_t>(weights_va) % 256ULL) != 0 ||
      (reinterpret_cast<uintptr_t>(kv_va) % 256ULL) != 0 ||
      (reinterpret_cast<uintptr_t>(workspace_va) % 256ULL) != 0) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->external_backing || o->uploaded || o->weights != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (weights_bytes < o->ledger.weights || kv_bytes < o->ledger.kv ||
      workspace_bytes < o->ledger.workspace_total) {
    return cudaErrorMemoryAllocation;
  }
  o->weights = static_cast<unsigned char*>(weights_va);
  o->kv = static_cast<unsigned char*>(kv_va);
  o->workspace = static_cast<unsigned char*>(workspace_va);
  // Pure pointer arithmetic across invariant external VAs (zero GPU dereferences while Cold).
  layout_decoder(o);
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_create_external(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    void* weights_va,
    uint64_t weights_bytes,
    void* kv_va,
    uint64_t kv_bytes,
    void* workspace_va,
    uint64_t workspace_bytes,
    void** out_owner) {
  if (!out_owner || !weights_va || !kv_va || !workspace_va) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  void* owner = nullptr;
  int e = cuteafd_qwen3_asr_decoder_create_external_cold(spec, device, &owner);
  if (e) return e;
  e = cuteafd_qwen3_asr_decoder_bind_external_va(
      owner, weights_va, weights_bytes, kv_va, kv_bytes, workspace_va, workspace_bytes);
  if (e) {
    (void)cuteafd_qwen3_asr_decoder_destroy(owner);
    return e;
  }
  *out_owner = owner;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_stream(void* opaque, void** out_stream) {
  if (!opaque || !out_stream) return cudaErrorInvalidValue;
  *out_stream = static_cast<void*>(static_cast<DecoderOwner*>(opaque)->stream);
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_invalidate_external(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->external_backing) return cudaErrorInvalidValue;
  o->uploaded = false;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_reinit_external(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->external_backing || !o->weights || !o->kv || !o->workspace) return cudaErrorInvalidValue;
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) {
    e = static_cast<int>(cudaSetDevice(o->device));
    if (e) return e;
  }

  if (!o->blas_owner) {
    e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
    if (e) return e;
    o->blas = o->blas_owner->gemm;
  }
  e = bind_decoder_blas(o);
  if (e) return e;

  // Zero KV cache and workspace asynchronously on o->stream; caller fences bounded before Resident.
  e = static_cast<int>(cudaMemsetAsync(o->kv, 0, o->ledger.kv, o->stream));
  if (e) return e;
  e = static_cast<int>(cudaMemsetAsync(o->workspace, 0, o->ledger.workspace_total, o->stream));
  if (e) return e;
  o->uploaded = true;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_weight_arena(void* opaque, void** out_arena) {
  if (!opaque || !out_arena) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (o->external_backing || !o->weights || o->uploaded) return cudaErrorInvalidValue;
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;
  e = drain(o, static_cast<int>(cudaMemsetAsync(o->weights, 0, o->spec.weight_bytes, o->stream)));
  if (!e) *out_arena = o->weights;
  return e;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_upload_weights(
    void* opaque, const void* host_weights, uint64_t bytes) {
  if (!opaque || !host_weights) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (o->external_backing || !o->weights || o->uploaded || bytes != o->spec.weight_bytes) {
    return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;
  e = static_cast<int>(cudaMemcpyAsync(o->weights, host_weights, bytes, cudaMemcpyHostToDevice, o->stream));
  e = drain(o, e);
  if (!e) o->uploaded = true;
  return e;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_commit_weights(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (o->external_backing || !o->weights || !o->kv || !o->workspace || o->uploaded) {
    return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;
  e = drain(o, 0);
  if (!e) o->uploaded = true;
  return e;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_prefill(
    void* opaque,
    const uint32_t* host_token_ids,
    uint32_t seq_len,
    uint32_t audio_pad_token_id,
    const uint16_t* device_audio_embeds,
    uint32_t audio_token_count,
    void* audio_stream,
    const int32_t* host_page_table,
    uint32_t page_count,
    uint32_t* out_next_token,
    float* host_logits_opt) {
  if (!opaque || !host_token_ids || !host_page_table || !out_next_token) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->uploaded || seq_len == 0 || seq_len > o->spec.pool_tokens) {
    return cudaErrorInvalidValue;
  }
  const uint32_t needed_pages = (seq_len + kPageSize - 1) / kPageSize;
  if (page_count < needed_pages || page_count > static_cast<uint32_t>(o->max_pages)) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t i = 0; i < needed_pages; ++i) {
    if (host_page_table[i] < 0 || host_page_table[i] >= o->max_pages) {
      return cudaErrorInvalidValue;
    }
  }
  if (audio_token_count > 0 && device_audio_embeds == nullptr) {
    return cudaErrorInvalidValue;
  }
  // Verify audio_pad_token_id count matches audio_token_count before touching GPU.
  uint32_t counted_audio = 0;
  for (uint32_t i = 0; i < seq_len; ++i) {
    if (host_token_ids[i] == audio_pad_token_id) ++counted_audio;
  }
  if (counted_audio != audio_token_count) {
    return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;

  // Stream-order audio_embeds production if on another non-blocking stream.
  if (audio_token_count > 0 && audio_stream != nullptr &&
      reinterpret_cast<cudaStream_t>(audio_stream) != o->stream) {
    e = static_cast<int>(cudaEventRecord(o->sync_event, reinterpret_cast<cudaStream_t>(audio_stream)));
    if (e) return drain(o, e);
    e = static_cast<int>(cudaStreamWaitEvent(o->stream, o->sync_event, 0));
    if (e) return drain(o, e);
  }

  e = static_cast<int>(cudaMemcpyAsync(
      o->page_table, host_page_table, size_t(page_count) * sizeof(int32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return drain(o, e);

  std::vector<int32_t> h_pos(seq_len);
  std::vector<int32_t> h_kvl(seq_len);
  std::vector<uint32_t> h_inj;
  h_inj.reserve(audio_token_count);
  std::vector<size_t> chunk_inj_offsets;
  chunk_inj_offsets.push_back(0);
  for (uint32_t start = 0; start < seq_len; start += kMaxPrefillRows) {
    const uint32_t rows = std::min<uint32_t>(kMaxPrefillRows, seq_len - start);
    for (uint32_t r = 0; r < rows; ++r) {
      const int32_t pos = static_cast<int32_t>(start + r);
      h_pos[start + r] = pos;
      h_kvl[start + r] = pos + 1;
      if (host_token_ids[start + r] == audio_pad_token_id) {
        h_inj.push_back(r);
      }
    }
    chunk_inj_offsets.push_back(h_inj.size());
  }

  uint32_t audio_cursor = 0;
  int last_chunk_rows = 0;
  size_t chunk_idx = 0;

  for (uint32_t start = 0; start < seq_len; start += kMaxPrefillRows, ++chunk_idx) {
    const int rows = static_cast<int>(std::min<uint32_t>(kMaxPrefillRows, seq_len - start));
    last_chunk_rows = rows;
    const size_t inj_begin = chunk_inj_offsets[chunk_idx];
    const size_t inj_end = chunk_inj_offsets[chunk_idx + 1];
    const size_t inj_count = inj_end - inj_begin;
    const uint32_t chunk_audio_start = audio_cursor;
    audio_cursor += static_cast<uint32_t>(inj_count);

    e = static_cast<int>(cudaMemcpyAsync(
        o->token_ids, host_token_ids + start, size_t(rows) * sizeof(uint32_t),
        cudaMemcpyHostToDevice, o->stream));
    if (!e) {
      e = static_cast<int>(cudaMemcpyAsync(
          o->positions, h_pos.data() + start, size_t(rows) * sizeof(int32_t),
          cudaMemcpyHostToDevice, o->stream));
    }
    if (!e) {
      e = static_cast<int>(cudaMemcpyAsync(
          o->kv_lens, h_kvl.data() + start, size_t(rows) * sizeof(int32_t),
          cudaMemcpyHostToDevice, o->stream));
    }
    if (e) return drain(o, e);

    if (cuteafd_cuda_embedding_lookup_bf16_async(
            dw(o, o->spec.embed_tokens_w), o->token_ids, o->hidden, rows, kVocab, kHidden,
            o->stream) != CUTEAFD_STATUS_OK) {
      return drain(o, cudaErrorLaunchFailure);
    }

    if (inj_count > 0) {
      e = static_cast<int>(cudaMemcpyAsync(
          o->audio_inject_indices, h_inj.data() + inj_begin, inj_count * sizeof(uint32_t),
          cudaMemcpyHostToDevice, o->stream));
      if (e) return drain(o, e);
      e = cuteafd_embed_inject(
          device_audio_embeds + static_cast<int64_t>(chunk_audio_start) * kHidden,
          o->audio_inject_indices, o->hidden, static_cast<int32_t>(inj_count), rows, kHidden, 1,
          o->stream);
      if (e) return drain(o, e);
    }

    // page_table_stride == 0: all rows in this sequence share page_table[0..max_pages].
    e = run_transformer_layers(o, rows, 0);
    if (e) return drain(o, e);
  }

  // Final RMSNorm + LM Head + Argmax on the final prompt row.
  const uint16_t* last_hidden = o->hidden + static_cast<int64_t>(last_chunk_rows - 1) * kHidden;
  if (cuteafd_cuda_rmsnorm_bf16_async(
          last_hidden, dw(o, o->spec.final_norm_w), o->norm, 1, kHidden, o->spec.rms_eps,
          o->stream) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  e = linear_lm_head_f32(o, o->norm, 1, o->logits_f32);
  if (e) return drain(o, e);

  if (cuteafd_cuda_qwen3_argmax_f32_async(
          o->logits_f32, o->argmax_out, 1, kVocab, static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  e = static_cast<int>(cudaMemcpyAsync(
      out_next_token, o->argmax_out, sizeof(uint32_t), cudaMemcpyDeviceToHost, o->stream));
  if (!e && host_logits_opt != nullptr) {
    e = static_cast<int>(cudaMemcpyAsync(
        host_logits_opt, o->logits_f32, size_t(kVocab) * sizeof(float),
        cudaMemcpyDeviceToHost, o->stream));
  }
  return drain(o, e);
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_prefill_chunk(
    void* opaque,
    const uint32_t* host_token_ids,
    uint32_t start_pos,
    uint32_t chunk_len,
    uint32_t audio_pad_token_id,
    const uint16_t* device_audio_embeds,
    uint32_t audio_offset,
    uint32_t audio_total_tokens,
    void* audio_stream,
    const int32_t* host_page_table,
    uint32_t page_count,
    uint32_t finalize,
    uint32_t* out_next_token_opt,
    float* host_logits_opt) {
  if (!opaque || !host_token_ids || !host_page_table) {
    return cudaErrorInvalidValue;
  }
  if (finalize != 0 && !out_next_token_opt) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->uploaded || chunk_len == 0 || chunk_len > kMaxPrefillRows) {
    return cudaErrorInvalidValue;
  }
  const uint64_t end_pos = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(chunk_len);
  if (end_pos > static_cast<uint64_t>(o->spec.pool_tokens)) {
    return cudaErrorInvalidValue;
  }
  const uint32_t needed_pages = static_cast<uint32_t>((end_pos + kPageSize - 1) / kPageSize);
  if (page_count < needed_pages || page_count > static_cast<uint32_t>(o->max_pages)) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t i = 0; i < needed_pages; ++i) {
    if (host_page_table[i] < 0 || host_page_table[i] >= o->max_pages) {
      return cudaErrorInvalidValue;
    }
  }

  std::vector<int32_t> h_pos(chunk_len);
  std::vector<int32_t> h_kvl(chunk_len);
  std::vector<uint32_t> h_inj;
  for (uint32_t r = 0; r < chunk_len; ++r) {
    const int32_t pos = static_cast<int32_t>(start_pos + r);
    h_pos[r] = pos;
    h_kvl[r] = pos + 1;
    if (host_token_ids[r] == audio_pad_token_id) {
      h_inj.push_back(r);
    }
  }
  const uint64_t inj_count = static_cast<uint64_t>(h_inj.size());
  if (inj_count > 0) {
    if (device_audio_embeds == nullptr ||
        static_cast<uint64_t>(audio_offset) + inj_count > static_cast<uint64_t>(audio_total_tokens)) {
      return cudaErrorInvalidValue;
    }
  }

  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;

  if (inj_count > 0 && audio_stream != nullptr &&
      reinterpret_cast<cudaStream_t>(audio_stream) != o->stream) {
    e = static_cast<int>(cudaEventRecord(o->sync_event, reinterpret_cast<cudaStream_t>(audio_stream)));
    if (e) return drain(o, e);
    e = static_cast<int>(cudaStreamWaitEvent(o->stream, o->sync_event, 0));
    if (e) return drain(o, e);
  }

  e = static_cast<int>(cudaMemcpyAsync(
      o->page_table, host_page_table, size_t(needed_pages) * sizeof(int32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->token_ids, host_token_ids, size_t(chunk_len) * sizeof(uint32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->positions, h_pos.data(), size_t(chunk_len) * sizeof(int32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->kv_lens, h_kvl.data(), size_t(chunk_len) * sizeof(int32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (e) return drain(o, e);

  const int rows = static_cast<int>(chunk_len);
  if (cuteafd_cuda_embedding_lookup_bf16_async(
          dw(o, o->spec.embed_tokens_w), o->token_ids, o->hidden, rows, kVocab, kHidden,
          o->stream) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  if (inj_count > 0) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->audio_inject_indices, h_inj.data(), static_cast<size_t>(inj_count) * sizeof(uint32_t),
        cudaMemcpyHostToDevice, o->stream));
    if (e) return drain(o, e);
    e = cuteafd_embed_inject(
        device_audio_embeds + static_cast<int64_t>(audio_offset) * kHidden,
        o->audio_inject_indices, o->hidden, static_cast<int32_t>(inj_count), rows, kHidden, 1,
        o->stream);
    if (e) return drain(o, e);
  }

  e = run_transformer_layers(o, rows, 0);
  if (e) return drain(o, e);

  if (finalize != 0) {
    const uint16_t* last_hidden = o->hidden + static_cast<int64_t>(rows - 1) * kHidden;
    if (cuteafd_cuda_rmsnorm_bf16_async(
            last_hidden, dw(o, o->spec.final_norm_w), o->norm, 1, kHidden, o->spec.rms_eps,
            o->stream) != CUTEAFD_STATUS_OK) {
      return drain(o, cudaErrorLaunchFailure);
    }

    e = linear_lm_head_f32(o, o->norm, 1, o->logits_f32);
    if (e) return drain(o, e);

    if (cuteafd_cuda_qwen3_argmax_f32_async(
            o->logits_f32, o->argmax_out, 1, kVocab, static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
      return drain(o, cudaErrorLaunchFailure);
    }

    e = static_cast<int>(cudaMemcpyAsync(
        out_next_token_opt, o->argmax_out, sizeof(uint32_t), cudaMemcpyDeviceToHost, o->stream));
    if (!e && host_logits_opt != nullptr) {
      e = static_cast<int>(cudaMemcpyAsync(
          host_logits_opt, o->logits_f32, size_t(kVocab) * sizeof(float),
          cudaMemcpyDeviceToHost, o->stream));
    }
  }
  return drain(o, e);
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_decode_batch(
    void* opaque,
    const uint32_t* host_token_ids,
    const int32_t* host_positions,
    const int32_t* host_page_tables,
    uint32_t batch_rows,
    uint32_t page_table_stride,
    uint32_t* out_next_tokens,
    float* host_logits_opt) {
  if (!opaque || !host_token_ids || !host_positions || !host_page_tables || !out_next_tokens) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (!o->uploaded || batch_rows == 0 || batch_rows > kMaxDecodeRows) {
    return cudaErrorInvalidValue;
  }
  if (page_table_stride == 0 || page_table_stride > static_cast<uint32_t>(o->max_pages)) {
    return cudaErrorInvalidValue;
  }
  int32_t h_kvl[kMaxDecodeRows];
  for (uint32_t r = 0; r < batch_rows; ++r) {
    if (host_positions[r] < 0 || static_cast<uint32_t>(host_positions[r]) >= o->spec.pool_tokens) {
      return cudaErrorInvalidValue;
    }
    const uint32_t req_pages = static_cast<uint32_t>(host_positions[r]) / kPageSize + 1;
    if (req_pages > page_table_stride) return cudaErrorInvalidValue;
    const int32_t* row_pt = host_page_tables + static_cast<size_t>(r) * page_table_stride;
    for (uint32_t p = 0; p < req_pages; ++p) {
      if (row_pt[p] < 0 || row_pt[p] >= o->max_pages) {
        return cudaErrorInvalidValue;
      }
    }
    h_kvl[r] = host_positions[r] + 1;
  }

  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;

  const int rows = static_cast<int>(batch_rows);
  e = static_cast<int>(cudaMemcpyAsync(
      o->token_ids, host_token_ids, size_t(rows) * sizeof(uint32_t),
      cudaMemcpyHostToDevice, o->stream));
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->positions, host_positions, size_t(rows) * sizeof(int32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->kv_lens, h_kvl, size_t(rows) * sizeof(int32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (!e) {
    e = static_cast<int>(cudaMemcpyAsync(
        o->page_table, host_page_tables,
        size_t(rows) * size_t(page_table_stride) * sizeof(int32_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (e) return drain(o, e);

  if (cuteafd_cuda_embedding_lookup_bf16_async(
          dw(o, o->spec.embed_tokens_w), o->token_ids, o->hidden, rows, kVocab, kHidden,
          o->stream) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  e = run_transformer_layers(o, rows, static_cast<int>(page_table_stride), h_kvl);
  if (e) return drain(o, e);

  if (cuteafd_cuda_rmsnorm_bf16_async(
          o->hidden, dw(o, o->spec.final_norm_w), o->norm, rows, kHidden, o->spec.rms_eps,
          o->stream) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  e = linear_lm_head_f32(o, o->norm, rows, o->logits_f32);
  if (e) return drain(o, e);

  if (cuteafd_cuda_qwen3_argmax_f32_async(
          o->logits_f32, o->argmax_out, rows, kVocab, static_cast<void*>(o->stream)) != CUTEAFD_STATUS_OK) {
    return drain(o, cudaErrorLaunchFailure);
  }

  e = static_cast<int>(cudaMemcpyAsync(
      out_next_tokens, o->argmax_out, size_t(rows) * sizeof(uint32_t),
      cudaMemcpyDeviceToHost, o->stream));
  if (!e && host_logits_opt != nullptr) {
    e = static_cast<int>(cudaMemcpyAsync(
        host_logits_opt, o->logits_f32, size_t(rows) * size_t(kVocab) * sizeof(float),
        cudaMemcpyDeviceToHost, o->stream));
  }
  return drain(o, e);
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_get_ledger(
    void* opaque, cuteafd_qwen3_asr_decoder_ledger* out) {
  if (!opaque || !out) return cudaErrorInvalidValue;
  *out = static_cast<DecoderOwner*>(opaque)->ledger;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_get_backings(
    void* opaque, cuteafd_qwen3_asr_decoder_backings* out) {
  if (!opaque || !out) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  if (o->external_backing) {
    *out = {nullptr, 0, nullptr, 0, nullptr, 0};
    return 0;
  }
  *out = {
      o->weights, o->weights ? o->ledger.weights : 0,
      o->kv, o->kv ? o->ledger.kv : 0,
      o->workspace, o->workspace ? o->ledger.workspace_total : 0,
  };
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_destroy_backings(
    void* opaque, uint32_t* released) {
  if (released) *released = 0;
  if (!opaque) return 0;
  if (!released) return cudaErrorInvalidValue;
  auto* o = static_cast<DecoderOwner*>(opaque);
  int first = release_decoder(o, released);
  if (!o->weights && !o->kv && !o->workspace) delete o;
  return first;
}

extern "C" int32_t cuteafd_qwen3_asr_decoder_destroy(void* opaque) {
  uint32_t released = 0;
  return cuteafd_qwen3_asr_decoder_destroy_backings(opaque, &released);
}
