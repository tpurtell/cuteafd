#include "../../../shared/cuda/draft_attention.cuh"
#include "../../../shared/cuda/draft_kv.cuh"
// DFlash2 drafters (incoai/GLM-5.3-DFlash2, incoai/GLM-5.3-Flash-DFlash2): the
// non-GEMM pieces of the context update, the block body and the candidate
// selector.
// GEMMs run through cuBLAS (cuteafd_cuda_linear_bf16_cublas_async); the
// vocabulary head is the engine's.
//
// Every elementwise statement keeps upstream's BF16 boundaries (Qwen3RMSNorm
// rounds the unit-RMS value before the weight; the dynamic convolution rounds
// each of its four accumulations; RoPE rounds each product and the sum; the
// selector's edge and score are BF16). glmrt measured that reassociating these
// in FP32 compounds through the six layers and destroys greedy acceptance.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float r(float v) { return __bfloat162float(__float2bfloat16(v)); }

template <int THREADS>
__device__ float block_sum(float v, float* shared) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = v;
  __syncthreads();
  float total = 0;
  for (int i = 0; i < THREADS / 32; ++i) total += shared[i];
  __syncthreads();
  return total;
}

constexpr int kNormThreads = 512;
constexpr int kMaxHidden = 8192;

// out = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), one block per row.
__global__ void rmsnorm_kernel(const bf16* x, const bf16* w, bf16* out, int width, float eps) {
  __shared__ float partial[kNormThreads / 32];
  const uint64_t row = blockIdx.x;
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += kNormThreads) {
    const float v = f(x[row * width + i]);
    sum += v * v;
  }
  const float inv = rsqrtf(block_sum<kNormThreads>(sum, partial) / width + eps);
  for (int i = threadIdx.x; i < width; i += kNormThreads)
    out[row * width + i] = __float2bfloat16(r(f(x[row * width + i]) * inv) * f(w[i]));
}

// Fast vectorized RMSNorm when width <= 4096 and width % 8 == 0: caches the
// row in registers (zero second DRAM read of x) and uses 16-byte loads/stores.
__global__ void rmsnorm_vec8_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                    bf16* __restrict__ out, int width, float eps) {
  __shared__ float partial[256 / 32];
  const uint64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vecs = width >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x + row * width);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4* o4 = reinterpret_cast<uint4*>(out + row * width);
  float vals[16];
  int count = 0;
  float sum = 0;
  for (int vi = tid; vi < vecs; vi += 256) {
    const uint4 xv = x4[vi];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fp = __bfloat1622float2(xp[e]);
      vals[count * 8 + 2 * e] = fp.x;
      vals[count * 8 + 2 * e + 1] = fp.y;
      sum += fp.x * fp.x + fp.y * fp.y;
    }
    ++count;
  }
  const float inv = rsqrtf(block_sum<256>(sum, partial) / width + eps);
  int idx = 0;
  for (int vi = tid; vi < vecs; vi += 256) {
    const uint4 wv = w4[vi];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fw = __bfloat1622float2(wp[e]);
      const float y0 = r(vals[idx * 8 + 2 * e] * inv) * fw.x;
      const float y1 = r(vals[idx * 8 + 2 * e + 1] * inv) * fw.y;
      op[e] = __floats2bfloat162_rn(y0, y1);
    }
    o4[vi] = ov;
    ++idx;
  }
}

// One side of the two-tap grouped dynamic convolution of block rows.
__device__ __forceinline__ float conv_value(const bf16* source, const bf16* dynamic, const bf16* base, uint64_t row,
                                            int column, int block_rows, int hidden, int group, int side) {
  const int groups = hidden / group, g = column / group;
  const bf16* dyn = dynamic + row * 4 * groups + side * 2 * groups + g;
  const float current = f(source[row * hidden + column]);
  float v = r(current * f(base[(2 * side) * hidden + column]));
  v = r(v + current * f(dyn[0]));
  if (row % block_rows > 0) {
    const float previous = f(source[(row - 1) * hidden + column]);
    v = r(v + r(previous * f(base[(2 * side + 1) * hidden + column])));
    v = r(v + previous * f(dyn[groups]));
  }
  return v;
}

__global__ void conv_kernel(const bf16* source, const bf16* dynamic, const bf16* base, bf16* out, uint64_t total,
                            int block_rows, int hidden, int group) {
  for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < total; i += uint64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16(conv_value(source, dynamic, base, i / hidden, int(i % hidden), block_rows, hidden,
                                         group, 0));
}

// Vectorized 8-BF16 conv side 0 (exact bit-for-bit identical rounding to conv_value).
__global__ void conv_vec8_kernel(const bf16* __restrict__ source, const bf16* __restrict__ dynamic,
                                 const bf16* __restrict__ base, bf16* __restrict__ out, uint64_t total_vecs,
                                 int block_rows, int hidden, int group) {
  const int vecs_per_row = hidden >> 3;
  const int groups = hidden / group;
  const uint4* src4 = reinterpret_cast<const uint4*>(source);
  const uint4* b0_4 = reinterpret_cast<const uint4*>(base);
  const uint4* b1_4 = reinterpret_cast<const uint4*>(base + hidden);
  uint4* out4 = reinterpret_cast<uint4*>(out);
  for (uint64_t vi = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; vi < total_vecs;
       vi += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t row = vi / vecs_per_row;
    const int c_vec = int(vi % vecs_per_row);
    const int g_idx = (c_vec << 3) / group;
    const bf16* dyn = dynamic + row * 4 * groups + g_idx;
    const float d0 = f(dyn[0]);
    const uint4 cur_u = src4[vi];
    const uint4 b0_u = b0_4[c_vec];
    const __nv_bfloat162* cur_p = reinterpret_cast<const __nv_bfloat162*>(&cur_u);
    const __nv_bfloat162* b0_p = reinterpret_cast<const __nv_bfloat162*>(&b0_u);
    const bool has_prev = (row % block_rows) > 0;
    uint4 prev_u = make_uint4(0, 0, 0, 0), b1_u = make_uint4(0, 0, 0, 0);
    float d1 = 0.0f;
    if (has_prev) {
      prev_u = src4[vi - vecs_per_row];
      b1_u = b1_4[c_vec];
      d1 = f(dyn[groups]);
    }
    const __nv_bfloat162* prev_p = reinterpret_cast<const __nv_bfloat162*>(&prev_u);
    const __nv_bfloat162* b1_p = reinterpret_cast<const __nv_bfloat162*>(&b1_u);
    uint4 out_u;
    __nv_bfloat162* out_p = reinterpret_cast<__nv_bfloat162*>(&out_u);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fc = __bfloat1622float2(cur_p[e]);
      const float2 fb0 = __bfloat1622float2(b0_p[e]);
      float v0 = r(r(fc.x * fb0.x) + fc.x * d0);
      float v1 = r(r(fc.y * fb0.y) + fc.y * d0);
      if (has_prev) {
        const float2 fp = __bfloat1622float2(prev_p[e]);
        const float2 fb1 = __bfloat1622float2(b1_p[e]);
        v0 = r(r(v0 + r(fp.x * fb1.x)) + fp.x * d1);
        v1 = r(r(v1 + r(fp.y * fb1.y)) + fp.y * d1);
      }
      out_p[e] = __floats2bfloat162_rn(v0, v1);
    }
    out4[vi] = out_u;
  }
}

// residual_out = bf16(residual + conv1(source)); normalized = RMSNorm(residual_out) * w.
__global__ void conv_residual_norm_kernel(const bf16* source, const bf16* dynamic, const bf16* base,
                                          const bf16* residual, const bf16* w, bf16* residual_out, bf16* normalized,
                                          int block_rows, int hidden, int group, float eps) {
  __shared__ float partial[kNormThreads / 32];
  __shared__ float values[kMaxHidden];
  const uint64_t row = blockIdx.x;
  float sum = 0;
  for (int i = threadIdx.x; i < hidden; i += kNormThreads) {
    const float conv = conv_value(source, dynamic, base, row, i, block_rows, hidden, group, 1);
    const float v = r(f(residual[row * hidden + i]) + conv);
    values[i] = v;
    sum += v * v;
  }
  const float inv = rsqrtf(block_sum<kNormThreads>(sum, partial) / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += kNormThreads) {
    residual_out[row * hidden + i] = __float2bfloat16(values[i]);
    normalized[row * hidden + i] = __float2bfloat16(r(values[i] * inv) * f(w[i]));
  }
}

// Register-cached, vectorized conv_residual_norm for hidden <= 4096 (0 SMEM
// for `values`, 16-byte loads/stores, exact bit-for-bit identical rounding).
// `residual_out` may alias `residual`, so neither carries `__restrict__`.
__global__ void conv_residual_norm_vec8_kernel(const bf16* __restrict__ source, const bf16* __restrict__ dynamic,
                                               const bf16* __restrict__ base, const bf16* residual,
                                               const bf16* __restrict__ w, bf16* residual_out,
                                               bf16* __restrict__ normalized, int block_rows, int hidden, int group,
                                               float eps) {
  __shared__ float partial[256 / 32];
  const uint64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vecs = hidden >> 3;
  const int groups = hidden / group;
  const bool has_prev = (row % block_rows) > 0;
  const uint4* src_cur = reinterpret_cast<const uint4*>(source + row * hidden);
  const uint4* src_prev = has_prev ? reinterpret_cast<const uint4*>(source + (row - 1) * hidden) : src_cur;
  const uint4* b0_4 = reinterpret_cast<const uint4*>(base + 2 * hidden);
  const uint4* b1_4 = reinterpret_cast<const uint4*>(base + 3 * hidden);
  const uint4* res4 = reinterpret_cast<const uint4*>(residual + row * hidden);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4* res_out4 = reinterpret_cast<uint4*>(residual_out + row * hidden);
  uint4* norm_out4 = reinterpret_cast<uint4*>(normalized + row * hidden);
  const bf16* dyn_row = dynamic + row * 4 * groups + 2 * groups;

  float vals[16];
  int count = 0;
  float sum = 0;
  for (int vi = tid; vi < vecs; vi += 256) {
    const int g_idx = (vi << 3) / group;
    const float d0 = f(dyn_row[g_idx]);
    const float d1 = has_prev ? f(dyn_row[g_idx + groups]) : 0.0f;
    const uint4 cur_u = src_cur[vi];
    const uint4 b0_u = b0_4[vi];
    const uint4 res_u = res4[vi];
    const uint4 prev_u = has_prev ? src_prev[vi] : make_uint4(0, 0, 0, 0);
    const uint4 b1_u = has_prev ? b1_4[vi] : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* cur_p = reinterpret_cast<const __nv_bfloat162*>(&cur_u);
    const __nv_bfloat162* b0_p = reinterpret_cast<const __nv_bfloat162*>(&b0_u);
    const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&res_u);
    const __nv_bfloat162* prev_p = reinterpret_cast<const __nv_bfloat162*>(&prev_u);
    const __nv_bfloat162* b1_p = reinterpret_cast<const __nv_bfloat162*>(&b1_u);
    uint4 out_res;
    __nv_bfloat162* out_res_p = reinterpret_cast<__nv_bfloat162*>(&out_res);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fc = __bfloat1622float2(cur_p[e]);
      const float2 fb0 = __bfloat1622float2(b0_p[e]);
      const float2 fr = __bfloat1622float2(res_p[e]);
      float c0 = r(r(fc.x * fb0.x) + fc.x * d0);
      float c1 = r(r(fc.y * fb0.y) + fc.y * d0);
      if (has_prev) {
        const float2 fp = __bfloat1622float2(prev_p[e]);
        const float2 fb1 = __bfloat1622float2(b1_p[e]);
        c0 = r(r(c0 + r(fp.x * fb1.x)) + fp.x * d1);
        c1 = r(r(c1 + r(fp.y * fb1.y)) + fp.y * d1);
      }
      const float v0 = r(fr.x + c0);
      const float v1 = r(fr.y + c1);
      vals[count * 8 + 2 * e] = v0;
      vals[count * 8 + 2 * e + 1] = v1;
      sum += v0 * v0 + v1 * v1;
      out_res_p[e] = __floats2bfloat162_rn(v0, v1);
    }
    res_out4[vi] = out_res;
    ++count;
  }
  const float inv = rsqrtf(block_sum<256>(sum, partial) / hidden + eps);
  int idx = 0;
  for (int vi = tid; vi < vecs; vi += 256) {
    const uint4 wv = w4[vi];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 out_n;
    __nv_bfloat162* out_n_p = reinterpret_cast<__nv_bfloat162*>(&out_n);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fw = __bfloat1622float2(wp[e]);
      const float n0 = r(vals[idx * 8 + 2 * e] * inv) * fw.x;
      const float n1 = r(vals[idx * 8 + 2 * e + 1] * inv) * fw.y;
      out_n_p[e] = __floats2bfloat162_rn(n0, n1);
    }
    norm_out4[vi] = out_n;
    ++idx;
  }
}

// One warp per (row, head) of [q heads | k heads]: per-head RMSNorm, then
// rotate_half RoPE at the row's position; k and v rows go to `slots[row]`
// (skipped when negative) of the [slot, kv_heads, head_dim] caches.
constexpr int kHeadDim = 128;

using cuteafd::draft_attention::RingFormat;

template <int dim, RingFormat format>
__device__ __forceinline__ void qk_rope_body(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, const int64_t* positions,
                               const int32_t* slots, bf16* q_out, bf16* k_out, bf16* v_out, int rows, int heads,
                               int kv_heads, float theta, float eps) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  const int per_row = heads + kv_heads;
  if (warp >= rows * per_row) return;
  const int row = warp / per_row, head = warp % per_row;
  const bool is_q = head < heads;
  const int slot = slots != nullptr ? slots[row] : row;
  if (!is_q && slot < 0) return;
  const uint64_t width = uint64_t(heads + 2 * kv_heads) * dim;
  const bf16* in = qkv + row * width + uint64_t(head) * dim;
  const bf16* norm = is_q ? q_norm : k_norm;
  // Each lane holds dim / 32 elements; RoPE pairs the two head halves.
  float x[dim / 32], sum = 0;
#pragma unroll
  for (int j = 0; j < dim / 32; ++j) {
    x[j] = f(in[lane + 32 * j]);
    sum += x[j] * x[j];
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const float inv = rsqrtf(sum / dim + eps);
#pragma unroll
  for (int j = 0; j < dim / 32; ++j) x[j] = r(r(x[j] * inv) * f(norm[lane + 32 * j]));
  const float position = float(positions[row]);
  float y[dim / 32];
  // First and second half elements (j and j + dim/64) share the exact same frequency i.
#pragma unroll
  for (int j = 0; j < dim / 64; ++j) {
    const int i = lane + 32 * j;
    const float inv_freq = 1.0f / powf(theta, float(2 * i) / dim);
    const float angle = position * inv_freq;
    const float c = r(cosf(angle)), s = r(sinf(angle));
    const int j2 = j + dim / 64;
    y[j] = r(r(x[j] * c) - r(x[j2] * s));
    y[j2] = r(r(x[j2] * c) + r(x[j] * s));
  }
  if (is_q) {
    bf16* out = q_out + (uint64_t(row) * heads + head) * dim;
#pragma unroll
    for (int j = 0; j < dim / 32; ++j) out[lane + 32 * j] = __float2bfloat16(y[j]);
    return;
  }
  const int kv = head - heads;
  const bf16* v_in = qkv + row * width + uint64_t(heads + kv_heads + kv) * dim;
  if constexpr (format != RingFormat::Bf16) {
    float values[dim / 32];
#pragma unroll
    for (int j = 0; j < dim / 32; ++j) values[j] = f(v_in[lane + 32 * j]);
    if constexpr (format == RingFormat::I8) {
      cuteafd::draft_kv::store_int<dim, 8>(k_out, slot, kv, kv_heads, y);
      cuteafd::draft_kv::store_int<dim, 8>(v_out, slot, kv, kv_heads, values);
    } else {
      cuteafd::draft_kv::store<dim>(k_out, slot, kv, kv_heads, y);
      cuteafd::draft_kv::store<dim>(v_out, slot, kv, kv_heads, values);
    }
  } else {
    bf16* k = k_out + (uint64_t(slot) * kv_heads + kv) * dim;
    bf16* v = v_out + (uint64_t(slot) * kv_heads + kv) * dim;
#pragma unroll
    for (int j = 0; j < dim / 32; ++j) {
      k[lane + 32 * j] = __float2bfloat16(y[j]);
      v[lane + 32 * j] = v_in[lane + 32 * j];
    }
  }
}

template <RingFormat format>
__global__ void qk_rope_kernel(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, const int64_t* positions,
                               const int32_t* slots, bf16* q_out, bf16* k_out, bf16* v_out, int rows, int heads,
                               int kv_heads, float theta, float eps) {
  qk_rope_body<128, format>(qkv, q_norm, k_norm, positions, slots, q_out, k_out, v_out,
                           rows, heads, kv_heads, theta, eps);
}

template <RingFormat format>
__global__ void qk_rope_d64_kernel(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, const int64_t* positions,
                               const int32_t* slots, bf16* q_out, bf16* k_out, bf16* v_out, int rows, int heads,
                               int kv_heads, float theta, float eps) {
  qk_rope_body<64, format>(qkv, q_norm, k_norm, positions, slots, q_out, k_out, v_out,
                           rows, heads, kv_heads, theta, eps);
}

__global__ void silu_mul_kernel(const bf16* gate_up, bf16* out, uint64_t rows, int inter) {
  const uint64_t total = rows * inter;
  for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < total; i += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t row = i / inter;
    const int c = int(i % inter);
    const float g = f(gate_up[row * 2 * inter + c]), u = f(gate_up[row * 2 * inter + inter + c]);
    out[i] = __float2bfloat16(r(g / (1.0f + expf(-g))) * u);
  }
}

__global__ void silu_mul_vec8_kernel(const bf16* __restrict__ gate_up, bf16* __restrict__ out, uint64_t rows,
                                     int inter) {
  const int vecs = inter >> 3;
  const uint64_t total_vecs = rows * vecs;
  const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up);
  uint4* out4 = reinterpret_cast<uint4*>(out);
  for (uint64_t vi = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; vi < total_vecs;
       vi += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t row = vi / vecs;
    const int c = int(vi % vecs);
    const uint4 gv = gu4[row * 2 * vecs + c];
    const uint4 uv = gu4[row * 2 * vecs + vecs + c];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 fg = __bfloat1622float2(gp[e]);
      const float2 fu = __bfloat1622float2(up[e]);
      const float y0 = r(fg.x / (1.0f + expf(-fg.x))) * fu.x;
      const float y1 = r(fg.y / (1.0f + expf(-fg.y))) * fu.y;
      op[e] = __floats2bfloat162_rn(y0, y1);
    }
    out4[vi] = ov;
  }
}

// Top-k of each drafted row's BF16-rounded logits (largest first, lower
// index on ties): 64 chunk-local top-ks, then a merge.
constexpr int kTopChunks = 64;
constexpr int kTopThreads = 256;
// 8 statically-indexed register slots cover vocab <= 131,072 (LFM3 128,000);
// 12 cover vocab <= 196,608 (GLM/Kimi); 16 cover <= 262,144 (Muse/Qwen4/Nemo).
constexpr int kTopSmallLocal8 = 8;
constexpr int kTopSmallMaxVocab8 = kTopSmallLocal8 * kTopThreads * kTopChunks;    // 131,072
constexpr int kTopSmallLocal12 = 12;
constexpr int kTopSmallMaxVocab12 = kTopSmallLocal12 * kTopThreads * kTopChunks;  // 196,608
constexpr int kTopSmallLocal16 = 16;
constexpr int kTopSmallMaxVocab16 = kTopSmallLocal16 * kTopThreads * kTopChunks;  // 262,144

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__device__ void block_argmax(float& v, int& i) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
  __shared__ float wv[kTopThreads / 32];
  __shared__ int wi[kTopThreads / 32];
  if (threadIdx.x % 32 == 0) {
    wv[threadIdx.x / 32] = v;
    wi[threadIdx.x / 32] = i;
  }
  __syncthreads();
  v = wv[0];
  i = wi[0];
  for (int w = 1; w < kTopThreads / 32; ++w)
    if (better(wv[w], wi[w], v, i)) {
      v = wv[w];
      i = wi[w];
    }
  __syncthreads();
}

// Fast 100% skew-immune two-phase top-k over a 256-thread chunk:
// 1. Each thread computes its local maximum `t_max` over `kLocal` elements.
// 2. Each of the 8 warps finds the `kTopK`-th largest `t_max` across its 32
//    lanes (5-stage bitonic sort for kTopK=16, 5-shuffle min for kTopK=32).
//    The MAXIMUM across the 8 warps, `thresh = max_w(warp_kth[w])`, is a
//    provable lower bound on the chunk's true kTopK-th largest element AND is
//    immune to cold/unused-token warps (unlike `min_w`).
// 3. Surviving elements (`local[j] >= thresh`) are compacted into SMEM; when
//    `<= 256` survive (every normal and skewed LLM distribution), warp 0
//    extracts the exact top-kTopK in registers. When `> 256` tie at `thresh`,
//    a 1-barrier warp-local exact fallback runs with zero atomic contention.
template <int kTopK, int kLocal>
__device__ __forceinline__ void topk_partial_small_row(const float* in, float* values, int* indices, int chunk, int n,
                                                       int vocab) {
  const int per = (vocab + kTopChunks - 1) / kTopChunks, first = chunk * per, last = min(vocab, first + per);
  float local[kLocal];
  uint32_t alive = 0u;
  float cur_v = -CUDART_INF_F;
  int cur_i = INT32_MAX;
  int cur_j = -1;
#pragma unroll
  for (int j = 0; j < kLocal; ++j) {
    const int idx = first + int(threadIdx.x) + j * kTopThreads;
    if (idx < last) {
      const float v = r(in[idx]);
      local[j] = v;
      alive |= (1u << j);
      if (better(v, idx, cur_v, cur_i)) {
        cur_v = v;
        cur_i = idx;
        cur_j = j;
      }
    } else {
      local[j] = -CUDART_INF_F;
    }
  }

  constexpr int kWarps = kTopThreads / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  // Find each warp's exact kTopK-th largest thread maximum (15 shuffles for k=16, 5 for k=32).
  float wk = cur_v;
  if constexpr (kTopK == 32) {
#pragma unroll
    for (int o = 16; o; o >>= 1) wk = fminf(wk, __shfl_xor_sync(0xffffffffu, wk, o));
  } else {
    // 32-lane descending bitonic sort; lane (kTopK - 1) holds the kTopK-th largest value.
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
      const bool asc = ((lane & k) != 0);  // false => descending
#pragma unroll
      for (int j = k >> 1; j > 0; j >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, wk, j);
        const bool hi = ((lane & j) != 0);
        const bool take_max = (hi == asc);
        wk = take_max ? fmaxf(wk, other) : fminf(wk, other);
      }
    }
    wk = __shfl_sync(0xffffffffu, wk, kTopK - 1);
  }

  constexpr int kCandCap = 256;
  __shared__ float s_wmax[kWarps];
  __shared__ float s_cval[kCandCap];
  __shared__ int s_cidx[kCandCap];
  __shared__ int s_count;
  if (lane == 0) s_wmax[warp] = wk;
  if (threadIdx.x == 0) s_count = 0;
  __syncthreads();

  float thresh = s_wmax[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) thresh = fmaxf(thresh, s_wmax[w]);

#pragma unroll
  for (int j = 0; j < kLocal; ++j) {
    if ((alive & (1u << j)) && local[j] >= thresh) {
      const int pos = atomicAdd(&s_count, 1);
      if (pos < kCandCap) {
        s_cval[pos] = local[j];
        s_cidx[pos] = first + int(threadIdx.x) + j * kTopThreads;
      }
    }
  }
  __syncthreads();

  const int total_cand = s_count;
  if (total_cand <= kCandCap) {
    if (warp == 0) {
      constexpr int kMaxPerLane = kCandCap / 32;
      float cv[kMaxPerLane];
      int ci[kMaxPerLane];
      float mbv = -CUDART_INF_F;
      int mbi = INT32_MAX;
      int mbj = -1;
#pragma unroll
      for (int j = 0; j < kMaxPerLane; ++j) {
        const int pos = lane + j * 32;
        if (pos < total_cand) {
          cv[j] = s_cval[pos];
          ci[j] = s_cidx[pos];
          if (better(cv[j], ci[j], mbv, mbi)) {
            mbv = cv[j];
            mbi = ci[j];
            mbj = j;
          }
        } else {
          cv[j] = -CUDART_INF_F;
          ci[j] = INT32_MAX;
        }
      }
      for (int k = 0; k < kTopK; ++k) {
        float bv = mbv;
        int bi = mbi;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          values[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bv;
          indices[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bi;
        }
        if (mbi == bi && mbj >= 0) {
          ci[mbj] = INT32_MAX;
          mbv = -CUDART_INF_F;
          mbi = INT32_MAX;
          mbj = -1;
#pragma unroll
          for (int j = 0; j < kMaxPerLane; ++j) {
            if (ci[j] != INT32_MAX && better(cv[j], ci[j], mbv, mbi)) {
              mbv = cv[j];
              mbi = ci[j];
              mbj = j;
            }
          }
        }
      }
    }
    return;
  }

  // Exact 1-barrier warp-local fallback when > 256 entries tie at `thresh`
  // (reuses `s_cval`/`s_cidx` since kWarps * kTopK <= 256 = kCandCap).
  for (int k = 0; k < kTopK; ++k) {
    float bv = cur_v;
    int bi = cur_i;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_cval[warp * kTopK + k] = bv;
      s_cidx[warp * kTopK + k] = bi;
    }
    if (cur_i == bi && cur_j >= 0) {
      alive &= ~(1u << cur_j);
      cur_v = -CUDART_INF_F;
      cur_i = INT32_MAX;
      cur_j = -1;
#pragma unroll
      for (int j = 0; j < kLocal; ++j) {
        if (alive & (1u << j)) {
          const int idx = first + int(threadIdx.x) + j * kTopThreads;
          if (better(local[j], idx, cur_v, cur_i)) {
            cur_v = local[j];
            cur_i = idx;
            cur_j = j;
          }
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    constexpr int kMergeLocal = (kWarps * kTopK) / 32;
    float mv[kMergeLocal];
    int mi[kMergeLocal];
    float mbv = -CUDART_INF_F;
    int mbi = INT32_MAX;
    int mbj = -1;
#pragma unroll
    for (int j = 0; j < kMergeLocal; ++j) {
      const int pos = lane + j * 32;
      mv[j] = s_cval[pos];
      mi[j] = s_cidx[pos];
      if (mi[j] != INT32_MAX && better(mv[j], mi[j], mbv, mbi)) {
        mbv = mv[j];
        mbi = mi[j];
        mbj = j;
      }
    }
    for (int k = 0; k < kTopK; ++k) {
      float bv = mbv;
      int bi = mbi;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        values[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bv;
        indices[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bi;
      }
      if (mbi == bi && mbj >= 0) {
        mi[mbj] = INT32_MAX;
        mbv = -CUDART_INF_F;
        mbi = INT32_MAX;
        mbj = -1;
#pragma unroll
        for (int j = 0; j < kMergeLocal; ++j) {
          if (mi[j] != INT32_MAX && better(mv[j], mi[j], mbv, mbi)) {
            mbv = mv[j];
            mbi = mi[j];
            mbj = j;
          }
        }
      }
    }
  }
}

template <int kTopK>
__device__ __forceinline__ void topk_partial_large_row(const float* in, float* values, int* indices, int chunk, int n,
                                                       int vocab) {
  const int64_t per = (int64_t(vocab) + kTopChunks - 1) / kTopChunks;
  const int64_t first = chunk * per, last = min(int64_t(vocab), first + per);
  float local[kTopK];
  int ids[kTopK];
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    local[j] = -CUDART_INF_F;
    ids[j] = INT32_MAX;
  }
  int count = 0;
  // Only each thread's best kTopK can enter the block's best kTopK, regardless
  // of vocabulary size. Scan in strides without a fixed coverage ceiling.
  for (int64_t idx = first + threadIdx.x; idx < last; idx += kTopThreads) {
    const float value = r(in[idx]);
    if (count < kTopK) {
      local[count] = value;
      ids[count++] = int(idx);
    } else {
      int worst = 0;
#pragma unroll
      for (int j = 1; j < kTopK; ++j)
        if (better(local[worst], ids[worst], local[j], ids[j])) worst = j;
      if (better(value, int(idx), local[worst], ids[worst])) {
        local[worst] = value;
        ids[worst] = int(idx);
      }
    }
  }
  for (int k = 0; k < kTopK; ++k) {
    float bv = -CUDART_INF_F;
    int bi = INT32_MAX;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      if (ids[j] != INT32_MAX && better(local[j], ids[j], bv, bi)) {
        bv = local[j];
        bi = ids[j];
      }
    }
    block_argmax(bv, bi);
    if (threadIdx.x == 0) {
      values[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bv;
      indices[(uint64_t(n) * kTopChunks + chunk) * kTopK + k] = bi;
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
      if (ids[j] == bi) ids[j] = INT32_MAX;
  }
}

// Drafted row n is block row 1 + n % drafts of sequence n / drafts.
template <int kTopK, int kLocal>
__global__ void topk_partial_small_kernel(const float* logits, float* values, int* indices, int vocab, int block_rows,
                                          int drafts, int stride) {
  const int chunk = blockIdx.x, n = blockIdx.y;
  const uint64_t row = uint64_t(n / drafts) * block_rows + 1 + n % drafts;
  topk_partial_small_row<kTopK, kLocal>(logits + row * stride, values, indices, chunk, n, vocab);
}

// Drafted row n is block row 1 + n % drafts of sequence n / drafts.
template <int kTopK>
__global__ void topk_partial_kernel(const float* logits, float* values, int* indices, int vocab, int block_rows,
                                    int drafts, int stride) {
  const int chunk = blockIdx.x, n = blockIdx.y;
  const uint64_t row = uint64_t(n / drafts) * block_rows + 1 + n % drafts;
  topk_partial_large_row<kTopK>(logits + row * stride, values, indices, chunk, n, vocab);
}

// Packed contiguous drafted rows [0..rows): row n is logits[n * stride..].
template <int kTopK, int kLocal>
__global__ void topk_partial_small_packed_kernel(const float* logits, float* values, int* indices, int vocab,
                                                 int stride) {
  const int chunk = blockIdx.x, n = blockIdx.y;
  topk_partial_small_row<kTopK, kLocal>(logits + uint64_t(n) * stride, values, indices, chunk, n, vocab);
}

template <int kTopK>
__global__ void topk_partial_packed_kernel(const float* logits, float* values, int* indices, int vocab, int stride) {
  const int chunk = blockIdx.x, n = blockIdx.y;
  topk_partial_large_row<kTopK>(logits + uint64_t(n) * stride, values, indices, chunk, n, vocab);
}

template <int kTopK>
__global__ void topk_merge_kernel(const float* values, const int* indices, float* unary, int* candidates) {
  const int n = blockIdx.x;
  constexpr int kLocal = kTopChunks * kTopK / kTopThreads;
  constexpr int kWarps = kTopThreads / 32;
  float v[kLocal];
  int ix[kLocal];
  float cur_v = -CUDART_INF_F;
  int cur_i = INT32_MAX;
  int cur_j = -1;
#pragma unroll
  for (int j = 0; j < kLocal; ++j) {
    const uint64_t at = uint64_t(n) * kTopChunks * kTopK + threadIdx.x + j * kTopThreads;
    v[j] = values[at];
    ix[j] = indices[at];
    if (ix[j] != INT32_MAX && better(v[j], ix[j], cur_v, cur_i)) {
      cur_v = v[j];
      cur_i = ix[j];
      cur_j = j;
    }
  }

  __shared__ float s_val[kWarps * kTopK];
  __shared__ int s_idx[kWarps * kTopK];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int k = 0; k < kTopK; ++k) {
    float bv = cur_v;
    int bi = cur_i;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp * kTopK + k] = bv;
      s_idx[warp * kTopK + k] = bi;
    }
    if (cur_i == bi && cur_j >= 0) {
      ix[cur_j] = INT32_MAX;
      cur_v = -CUDART_INF_F;
      cur_i = INT32_MAX;
      cur_j = -1;
#pragma unroll
      for (int j = 0; j < kLocal; ++j) {
        if (ix[j] != INT32_MAX && better(v[j], ix[j], cur_v, cur_i)) {
          cur_v = v[j];
          cur_i = ix[j];
          cur_j = j;
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    constexpr int kMergeLocal = (kWarps * kTopK) / 32;
    float mv[kMergeLocal];
    int mi[kMergeLocal];
    float mbv = -CUDART_INF_F;
    int mbi = INT32_MAX;
    int mbj = -1;
#pragma unroll
    for (int j = 0; j < kMergeLocal; ++j) {
      const int pos = lane + j * 32;
      mv[j] = s_val[pos];
      mi[j] = s_idx[pos];
      if (mi[j] != INT32_MAX && better(mv[j], mi[j], mbv, mbi)) {
        mbv = mv[j];
        mbi = mi[j];
        mbj = j;
      }
    }
    for (int k = 0; k < kTopK; ++k) {
      float bv = mbv;
      int bi = mbi;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        unary[n * kTopK + k] = bv;
        candidates[n * kTopK + k] = bi;
      }
      if (mbi == bi && mbj >= 0) {
        mi[mbj] = INT32_MAX;
        mbv = -CUDART_INF_F;
        mbi = INT32_MAX;
        mbj = -1;
#pragma unroll
        for (int j = 0; j < kMergeLocal; ++j) {
          if (mi[j] != INT32_MAX && better(mv[j], mi[j], mbv, mbi)) {
            mbv = mv[j];
            mbi = mi[j];
            mbj = j;
          }
        }
      }
    }
  }
}

// One block per sequence walks its drafted rows: score_k = bf16(unary_k +
// bf16(sum_r bf16(pred[prev, r] * proj[r]) * succ[cand_k, r])); the best
// (lowest rank on ties) becomes the next predecessor. Also writes the margin,
// best probability, entropy and rank over the 16 scores per row.
constexpr int kRank = 256;

template <int kTopK, bool PostSoftcap = false>
__device__ __forceinline__ void select_step(const bf16* pred_cb, const bf16* succ_cb, const bf16* proj,
                                            const int* candidates, const float* unary, uint32_t* tokens,
                                            float* features, int n, float post_softcap, float* conditioned,
                                            float* edges, uint32_t& previous) {
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  conditioned[t] = r(f(pred_cb[uint64_t(previous) * kRank + t]) * f(proj[t]));
  __syncthreads();
  // Warp w scores candidates w and w + 8 (or +8/+16/+24 for top-32).
  for (int k = warp; k < kTopK; k += kRank / 32) {
    const bf16* succ = succ_cb + uint64_t(candidates[uint64_t(n) * kTopK + k]) * kRank;
    float dot = 0;
    for (int j = lane; j < kRank; j += 32) dot = fmaf(conditioned[j], f(succ[j]), dot);
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) {
      const float score = r(unary[uint64_t(n) * kTopK + k] + r(dot));
      if constexpr (PostSoftcap)
        edges[k] = r(post_softcap * r(tanhf(r(score / post_softcap))));
      else
        edges[k] = score;
    }
  }
  __syncthreads();
  if (t == 0) {
    int best = 0;
    for (int k = 1; k < kTopK; ++k)
      if (edges[k] > edges[best]) best = k;
    float runner = -CUDART_INF_F, total = 0, weighted = 0;
    for (int k = 0; k < kTopK; ++k) {
      if (k != best) runner = fmaxf(runner, edges[k]);
      const float shifted = edges[k] - edges[best], mass = expf(shifted);
      total += mass;
      weighted += mass * shifted;
    }
    float* feature = features + uint64_t(n) * 4;
    feature[0] = edges[best] - runner;
    feature[1] = 1.0f / total;
    feature[2] = logf(total) - weighted / total;
    feature[3] = float(best);
    previous = uint32_t(candidates[uint64_t(n) * kTopK + best]);
    tokens[n] = previous;
  }
  __syncthreads();
}

template <int kTopK, bool PostSoftcap = false>
__global__ void select_kernel(const bf16* pred_cb, const bf16* succ_cb, const bf16* projected, const int* candidates,
                              const float* unary, const uint32_t* anchors, uint32_t* tokens, float* features,
                              int block_rows, int drafts, float post_softcap) {
  const int s = blockIdx.x, t = threadIdx.x;
  __shared__ float conditioned[kRank];
  __shared__ float edges[kTopK];
  __shared__ uint32_t previous;
  if (t == 0) previous = anchors[s];
  __syncthreads();
  for (int i = 0; i < drafts; ++i) {
    const int n = s * drafts + i;
    const bf16* proj = projected + (uint64_t(s) * block_rows + 1 + i) * kRank;
    select_step<kTopK, PostSoftcap>(pred_cb, succ_cb, proj, candidates, unary, tokens, features, n, post_softcap,
                                    conditioned, edges, previous);
  }
}

// Ragged/packed variant: sequence s owns contiguous drafted rows
// [seq_offsets[s], seq_offsets[s + 1]) in projected/candidates/unary/tokens/features.
template <int kTopK, bool PostSoftcap = false>
__global__ void select_packed_kernel(const bf16* pred_cb, const bf16* succ_cb, const bf16* projected,
                                     const int* candidates, const float* unary, const uint32_t* anchors,
                                     const uint32_t* seq_offsets, uint32_t* tokens, float* features,
                                     float post_softcap) {
  const int s = blockIdx.x, t = threadIdx.x;
  __shared__ float conditioned[kRank];
  __shared__ float edges[kTopK];
  __shared__ uint32_t previous;
  if (t == 0) previous = anchors[s];
  __syncthreads();
  const uint32_t first = seq_offsets[s];
  const uint32_t end = seq_offsets[s + 1];
  for (uint32_t n = first; n < end; ++n) {
    const bf16* proj = projected + uint64_t(n) * kRank;
    select_step<kTopK, PostSoftcap>(pred_cb, succ_cb, proj, candidates, unary, tokens, features, int(n), post_softcap,
                                    conditioned, edges, previous);
  }
}

// dst[row, offset : offset + width] = src[row, :] (BF16).
__global__ void tap_kernel(const bf16* src, bf16* dst, int width, int stride, int offset) {
  const uint64_t row = blockIdx.y;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < width; i += gridDim.x * blockDim.x * 8)
    *reinterpret_cast<uint4*>(dst + row * stride + offset + i) = *reinterpret_cast<const uint4*>(src + row * width + i);
}

// dst[row, offset : offset + width] = bf16(mean over `hc` of src[row, i, :]) (the
// mHC stream contraction; FP32 sum in stream order, then the division).
__global__ void tap_mean_kernel(const bf16* src, bf16* dst, int width, int hc, int stride, int offset) {
  const uint64_t row = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    float sum = 0;
    for (int k = 0; k < hc; ++k) sum += f(src[(row * hc + k) * width + i]);
    dst[row * stride + offset + i] = __float2bfloat16(sum / float(hc));
  }
}

inline int grid_for(uint64_t total, int threads) {
  const uint64_t blocks = (total + threads - 1) / threads;
  return int(blocks < 8192 ? (blocks ? blocks : 1) : 8192);
}

}  // namespace

extern "C" int32_t cuteafd_glm_dflash_rmsnorm(const void* x, const void* w, void* out, int32_t rows, int32_t width,
                                              float eps, void* stream) {
  if (rows < 1 || width < 1) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if (width <= 4096 && (width % 8) == 0) {
    rmsnorm_vec8_kernel<<<rows, 256, 0, s>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(w), static_cast<bf16*>(out), width, eps);
  } else {
    rmsnorm_kernel<<<rows, kNormThreads, 0, s>>>(
        static_cast<const bf16*>(x), static_cast<const bf16*>(w), static_cast<bf16*>(out), width, eps);
  }
  return cudaGetLastError();
}

// out = conv side 0 of `source` [rows, hidden] with `dynamic` [rows, 4 * hidden / group]
// and `base` [2, 2, hidden]; rows form blocks of `block_rows`.
extern "C" int32_t cuteafd_glm_dflash_conv(const void* source, const void* dynamic, const void* base, void* out,
                                           int32_t rows, int32_t block_rows, int32_t hidden, int32_t group,
                                           void* stream) {
  if (rows < 1 || block_rows < 1 || hidden % group) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if ((hidden % 8) == 0 && (group % 8) == 0) {
    const uint64_t total_vecs = uint64_t(rows) * (hidden >> 3);
    conv_vec8_kernel<<<grid_for(total_vecs, 256), 256, 0, s>>>(
        static_cast<const bf16*>(source), static_cast<const bf16*>(dynamic), static_cast<const bf16*>(base),
        static_cast<bf16*>(out), total_vecs, block_rows, hidden, group);
  } else {
    const uint64_t total = uint64_t(rows) * hidden;
    conv_kernel<<<grid_for(total, 256), 256, 0, s>>>(
        static_cast<const bf16*>(source), static_cast<const bf16*>(dynamic), static_cast<const bf16*>(base),
        static_cast<bf16*>(out), total, block_rows, hidden, group);
  }
  return cudaGetLastError();
}

// residual_out = residual + conv side 1 of `source`; normalized = RMSNorm(residual_out) * w.
// `residual_out` may alias `residual`.
extern "C" int32_t cuteafd_glm_dflash_conv_residual_norm(const void* source, const void* dynamic, const void* base,
                                                         const void* residual, const void* w, void* residual_out,
                                                         void* normalized, int32_t rows, int32_t block_rows,
                                                         int32_t hidden, int32_t group, float eps, void* stream) {
  if (rows < 1 || block_rows < 1 || hidden % group || hidden > kMaxHidden) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if (hidden <= 4096 && (hidden % 8) == 0 && (group % 8) == 0) {
    conv_residual_norm_vec8_kernel<<<rows, 256, 0, s>>>(
        static_cast<const bf16*>(source), static_cast<const bf16*>(dynamic), static_cast<const bf16*>(base),
        static_cast<const bf16*>(residual), static_cast<const bf16*>(w), static_cast<bf16*>(residual_out),
        static_cast<bf16*>(normalized), block_rows, hidden, group, eps);
  } else {
    conv_residual_norm_kernel<<<rows, kNormThreads, 0, s>>>(
        static_cast<const bf16*>(source), static_cast<const bf16*>(dynamic), static_cast<const bf16*>(base),
        static_cast<const bf16*>(residual), static_cast<const bf16*>(w), static_cast<bf16*>(residual_out),
        static_cast<bf16*>(normalized), block_rows, hidden, group, eps);
  }
  return cudaGetLastError();
}

// qkv [rows, (heads + 2 kv_heads) * 128]: q heads -> q_out [rows, heads, 128]
// (normed, roped); k (normed, roped) and v -> row slots[row] (or row when
// slots is null; negative slots are skipped) of k_out/v_out [*, kv_heads, 128].
extern "C" int32_t cuteafd_glm_dflash_qk_rope(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_kernel<RingFormat::Bf16><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

// Workspace bytes cuteafd_glm_dflash_attention needs.
extern "C" uint64_t cuteafd_glm_dflash_attention_workspace(int32_t sequences, int32_t kv_heads, int32_t max_keys) {
  // This ABI admits up to 64 queries per KV head, including smaller launches.
  return cuteafd::draft_attention::workspace(sequences, kv_heads, 2, max_keys, kHeadDim);
}

// out [sequences * block_rows, heads * 128] = softmax(q k^T * scale) v over each
// sequence's context entries (ring slots seq_slots[s] * ring + position % ring
// for positions ctx_ends[s] - ctx_lengths[s] .. ctx_ends[s] - 1; with window > 0
// only those within `window` of the block row's position ctx_ends[s] + row) and
// its block rows (k_block/v_block [rows, kv_heads, 128]; all of them, or with
// `causal` != 0 only rows 0..=row). heads / kv_heads * block_rows must be at most
// 64; max_keys bounds ctx_lengths + block_rows.
extern "C" int32_t cuteafd_glm_dflash_attention(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, kHeadDim, 2, cuteafd::draft_attention::RingFormat::Bf16, scale, static_cast<cudaStream_t>(stream));
}

extern "C" int32_t cuteafd_glm_dflash_silu_mul(const void* gate_up, void* out, int32_t rows, int32_t inter,
                                               void* stream) {
  if (rows < 1 || inter < 1) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if ((inter % 8) == 0) {
    const uint64_t total_vecs = uint64_t(rows) * (inter >> 3);
    silu_mul_vec8_kernel<<<grid_for(total_vecs, 256), 256, 0, s>>>(
        static_cast<const bf16*>(gate_up), static_cast<bf16*>(out), uint64_t(rows), inter);
  } else {
    silu_mul_kernel<<<grid_for(uint64_t(rows) * inter, 256), 256, 0, s>>>(
        static_cast<const bf16*>(gate_up), static_cast<bf16*>(out), uint64_t(rows), inter);
  }
  return cudaGetLastError();
}

// Workspace bytes cuteafd_glm_dflash_topk needs for `rows` drafted rows.
extern "C" uint64_t cuteafd_glm_dflash_topk_workspace(int32_t rows) {
  return uint64_t(rows) * kTopChunks * 16 * 8;
}

// unary/candidates [sequences * drafts, 16] from logits [sequences * block_rows, vocab]
// FP32 (block rows 1..drafts of each sequence).
extern "C" int32_t cuteafd_glm_dflash_topk(const void* logits, void* unary, void* candidates, void* workspace,
                                           int32_t sequences, int32_t block_rows, int32_t drafts, int32_t vocab,
                                           void* stream) {
  if (sequences < 1 || drafts < 1 || drafts >= block_rows || vocab < 16
      || int64_t(sequences) * drafts > 65535)
    return cudaErrorInvalidValue;
  const int rows = sequences * drafts;
  auto* values = static_cast<float*>(workspace);
  auto* indices = reinterpret_cast<int*>(values + uint64_t(rows) * kTopChunks * 16);
  auto s = static_cast<cudaStream_t>(stream);
  if (vocab <= kTopSmallMaxVocab8) {
    topk_partial_small_kernel<16, kTopSmallLocal8><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else if (vocab <= kTopSmallMaxVocab12) {
    topk_partial_small_kernel<16, kTopSmallLocal12><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else if (vocab <= kTopSmallMaxVocab16) {
    topk_partial_small_kernel<16, kTopSmallLocal16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else {
    topk_partial_kernel<16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  }
  topk_merge_kernel<16><<<rows, kTopThreads, 0, s>>>(values, indices, static_cast<float*>(unary),
                                                 static_cast<int*>(candidates));
  return cudaGetLastError();
}

// Width is checkpoint geometry, not a live token count. The legacy top-16
// entry points retain exactly the same specializations and arithmetic.
extern "C" uint64_t cuteafd_dflash_topk_workspace_width(int32_t rows, int32_t top_k) {
  if (rows < 1 || (top_k != 16 && top_k != 32)) return 0;
  return uint64_t(rows) * kTopChunks * top_k * 8;
}

extern "C" int32_t cuteafd_dflash_topk_width(const void* logits, void* unary, void* candidates, void* workspace,
                                             int32_t sequences, int32_t block_rows, int32_t drafts, int32_t vocab,
                                             int32_t top_k, void* stream) {
  if (top_k == 16)
    return cuteafd_glm_dflash_topk(logits, unary, candidates, workspace, sequences, block_rows, drafts, vocab, stream);
  if (top_k != 32 || sequences < 1 || drafts < 1 || drafts >= block_rows || vocab < 32
      || int64_t(sequences) * drafts > 65535)
    return cudaErrorInvalidValue;
  const int rows = sequences * drafts;
  auto* values = static_cast<float*>(workspace);
  auto* indices = reinterpret_cast<int*>(values + uint64_t(rows) * kTopChunks * 32);
  auto s = static_cast<cudaStream_t>(stream);
  if (vocab <= kTopSmallMaxVocab8) {
    topk_partial_small_kernel<32, kTopSmallLocal8><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else if (vocab <= kTopSmallMaxVocab12) {
    topk_partial_small_kernel<32, kTopSmallLocal12><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else if (vocab <= kTopSmallMaxVocab16) {
    topk_partial_small_kernel<32, kTopSmallLocal16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  } else {
    topk_partial_kernel<32><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, vocab);
  }
  topk_merge_kernel<32><<<rows, kTopThreads, 0, s>>>(values, indices, static_cast<float*>(unary),
                                                 static_cast<int*>(candidates));
  return cudaGetLastError();
}

// Separate stored stride and valid vocabulary: padded checkpoint rows cannot
// enter the candidate set even if their logits are larger than valid logits.
extern "C" int32_t cuteafd_dflash_topk_valid(const void* logits, void* unary, void* candidates,
    void* workspace, int32_t sequences, int32_t block_rows, int32_t drafts,
    int32_t vocab, int32_t stride, int32_t top_k, void* stream) {
  if (vocab == stride)
    return cuteafd_dflash_topk_width(logits, unary, candidates, workspace,
        sequences, block_rows, drafts, vocab, top_k, stream);
  if (top_k != 16 || sequences < 1 || drafts < 1 || drafts >= block_rows ||
      vocab < top_k || stride < vocab || int64_t(sequences) * drafts > 65535)
    return cudaErrorInvalidValue;
  const int rows = sequences * drafts;
  auto* values = static_cast<float*>(workspace);
  auto* indices = reinterpret_cast<int*>(values + uint64_t(rows) * kTopChunks * 16);
  auto s = static_cast<cudaStream_t>(stream);
  if (vocab <= kTopSmallMaxVocab8) {
    topk_partial_small_kernel<16, kTopSmallLocal8><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, stride);
  } else if (vocab <= kTopSmallMaxVocab12) {
    topk_partial_small_kernel<16, kTopSmallLocal12><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, stride);
  } else if (vocab <= kTopSmallMaxVocab16) {
    topk_partial_small_kernel<16, kTopSmallLocal16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, stride);
  } else {
    topk_partial_kernel<16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
        static_cast<const float*>(logits), values, indices, vocab, block_rows, drafts, stride);
  }
  topk_merge_kernel<16><<<rows, kTopThreads, 0, s>>>(values, indices,
      static_cast<float*>(unary), static_cast<int*>(candidates));
  return cudaGetLastError();
}

// Top-k over packed contiguous drafted rows [rows, stride] (valid prefix [0, vocab)).
extern "C" int32_t cuteafd_dflash_topk_packed(const void* logits, void* unary, void* candidates,
    void* workspace, int32_t rows, int32_t vocab, int32_t stride, int32_t top_k, void* stream) {
  if (rows < 1 || rows > 65535 || (top_k != 16 && top_k != 32) || vocab < top_k || stride < vocab)
    return cudaErrorInvalidValue;
  auto* values = static_cast<float*>(workspace);
  auto* indices = reinterpret_cast<int*>(values + uint64_t(rows) * kTopChunks * top_k);
  auto s = static_cast<cudaStream_t>(stream);
  if (top_k == 16) {
    if (vocab <= kTopSmallMaxVocab8) {
      topk_partial_small_packed_kernel<16, kTopSmallLocal8><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else if (vocab <= kTopSmallMaxVocab12) {
      topk_partial_small_packed_kernel<16, kTopSmallLocal12><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else if (vocab <= kTopSmallMaxVocab16) {
      topk_partial_small_packed_kernel<16, kTopSmallLocal16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else {
      topk_partial_packed_kernel<16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    }
    topk_merge_kernel<16><<<rows, kTopThreads, 0, s>>>(values, indices,
        static_cast<float*>(unary), static_cast<int*>(candidates));
  } else {
    if (vocab <= kTopSmallMaxVocab8) {
      topk_partial_small_packed_kernel<32, kTopSmallLocal8><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else if (vocab <= kTopSmallMaxVocab12) {
      topk_partial_small_packed_kernel<32, kTopSmallLocal12><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else if (vocab <= kTopSmallMaxVocab16) {
      topk_partial_small_packed_kernel<32, kTopSmallLocal16><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    } else {
      topk_partial_packed_kernel<32><<<dim3(kTopChunks, rows), kTopThreads, 0, s>>>(
          static_cast<const float*>(logits), values, indices, vocab, stride);
    }
    topk_merge_kernel<32><<<rows, kTopThreads, 0, s>>>(values, indices,
        static_cast<float*>(unary), static_cast<int*>(candidates));
  }
  return cudaGetLastError();
}

// tokens [sequences, drafts] U32 and features [sequences, drafts, 4] F32 from the
// selector codebooks [vocab, 256], projected [sequences * block_rows, 256] and the
// top-16 of each drafted row.
extern "C" int32_t cuteafd_glm_dflash_select(const void* pred_cb, const void* succ_cb, const void* projected,
                                             const void* candidates, const void* unary, const void* anchors,
                                             void* tokens, void* features, int32_t sequences, int32_t block_rows,
                                             int32_t drafts, int32_t rank, void* stream) {
  if (sequences < 1 || rank != kRank || drafts < 1 || drafts >= block_rows) return cudaErrorInvalidValue;
  select_kernel<16><<<sequences, kRank, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
      static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
      static_cast<uint32_t*>(tokens), static_cast<float*>(features), block_rows, drafts, 0.0f);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_dflash_select_width(const void* pred_cb, const void* succ_cb, const void* projected,
                                               const void* candidates, const void* unary, const void* anchors,
                                               void* tokens, void* features, int32_t sequences, int32_t block_rows,
                                               int32_t drafts, int32_t rank, int32_t top_k, void* stream) {
  if (top_k == 16)
    return cuteafd_glm_dflash_select(pred_cb, succ_cb, projected, candidates, unary, anchors,
                                   tokens, features, sequences, block_rows, drafts, rank, stream);
  if (top_k != 32 || sequences < 1 || rank != kRank || drafts < 1 || drafts >= block_rows)
    return cudaErrorInvalidValue;
  select_kernel<32><<<sequences, kRank, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
      static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
      static_cast<uint32_t*>(tokens), static_cast<float*>(features), block_rows, drafts, 0.0f);
  return cudaGetLastError();
}

// Post-correction mode: transform every corrected score before selecting and
// computing its probability, including BF16 rounding-induced ties.
extern "C" int32_t cuteafd_dflash_select_post_softcap(const void* pred_cb, const void* succ_cb,
    const void* projected, const void* candidates, const void* unary, const void* anchors,
    void* tokens, void* features, int32_t sequences, int32_t block_rows, int32_t drafts,
    int32_t rank, int32_t top_k, float softcap, void* stream) {
  if (top_k != 16 || sequences < 1 || rank != kRank || drafts < 1 ||
      drafts >= block_rows || !isfinite(softcap) || softcap <= 0.0f)
    return cudaErrorInvalidValue;
  select_kernel<16, true><<<sequences, kRank, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
      static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
      static_cast<uint32_t*>(tokens), static_cast<float*>(features), block_rows, drafts, softcap);
  return cudaGetLastError();
}

// Packed/ragged candidate-selector walk over contiguous live drafted rows.
// `seq_offsets` holds `sequences + 1` monotonic row offsets; `post_softcap == 0.0f`
// disables post-correction softcap.
extern "C" int32_t cuteafd_dflash_select_packed(const void* pred_cb, const void* succ_cb,
    const void* projected, const void* candidates, const void* unary, const void* anchors,
    const void* seq_offsets, void* tokens, void* features, int32_t sequences,
    int32_t rank, int32_t top_k, float post_softcap, void* stream) {
  if (sequences < 1 || rank != kRank || (top_k != 16 && top_k != 32) || !isfinite(post_softcap) || post_softcap < 0.0f)
    return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if (post_softcap > 0.0f) {
    if (top_k != 16) return cudaErrorInvalidValue;
    select_packed_kernel<16, true><<<sequences, kRank, 0, s>>>(
        static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
        static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
        static_cast<const uint32_t*>(seq_offsets), static_cast<uint32_t*>(tokens), static_cast<float*>(features),
        post_softcap);
  } else if (top_k == 16) {
    select_packed_kernel<16, false><<<sequences, kRank, 0, s>>>(
        static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
        static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
        static_cast<const uint32_t*>(seq_offsets), static_cast<uint32_t*>(tokens), static_cast<float*>(features),
        0.0f);
  } else {
    select_packed_kernel<32, false><<<sequences, kRank, 0, s>>>(
        static_cast<const bf16*>(pred_cb), static_cast<const bf16*>(succ_cb), static_cast<const bf16*>(projected),
        static_cast<const int*>(candidates), static_cast<const float*>(unary), static_cast<const uint32_t*>(anchors),
        static_cast<const uint32_t*>(seq_offsets), static_cast<uint32_t*>(tokens), static_cast<float*>(features),
        0.0f);
  }
  return cudaGetLastError();
}

// dst[row, offset : offset + width] = src[row, :] for `rows` BF16 rows (width,
// stride and offset multiples of 8).
extern "C" int32_t cuteafd_glm_dflash_tap(const void* src, void* dst, int32_t rows, int32_t width, int32_t stride,
                                          int32_t offset, void* stream) {
  if (rows < 1 || width % 8 || stride % 8 || offset % 8 || offset + width > stride) return cudaErrorInvalidValue;
  tap_kernel<<<dim3((width / 8 + 255) / 256, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(src), static_cast<bf16*>(dst), width, stride, offset);
  return cudaGetLastError();
}

// dst[row, offset : offset + width] = bf16(mean_i src[row, i]) for `rows` rows of
// `hc` BF16 streams of `width` (the mHC contraction DFlash2 taps).
extern "C" int32_t cuteafd_glm_dflash_tap_mean(const void* src, void* dst, int32_t rows, int32_t width, int32_t hc,
                                               int32_t stride, int32_t offset, void* stream) {
  if (rows < 1 || hc < 1 || width < 1 || offset + width > stride) return cudaErrorInvalidValue;
  tap_mean_kernel<<<dim3((width + 255) / 256, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(src), static_cast<bf16*>(dst), width, hc, stride, offset);
  return cudaGetLastError();
}


extern "C" int32_t cuteafd_glm_dflash_qk_rope_fp8(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_kernel<RingFormat::Fp8><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_glm_dflash_qk_rope_i8(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_kernel<RingFormat::I8><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_glm_dflash_attention_fp8(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, kHeadDim, 2, cuteafd::draft_attention::RingFormat::Fp8, scale, static_cast<cudaStream_t>(stream));
}

extern "C" int32_t cuteafd_glm_dflash_attention_i8(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, kHeadDim, 2, cuteafd::draft_attention::RingFormat::I8, scale, static_cast<cudaStream_t>(stream));
}

// ABI-isomorphic d64 variants: norm weights have 64 elements, RoPE pairs the
// two 32-element halves, and the attention arena admits 64 queries per KV head.
extern "C" int32_t cuteafd_glm_dflash_qk_rope_d64(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_d64_kernel<RingFormat::Bf16><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_glm_dflash_qk_rope_d64_fp8(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_d64_kernel<RingFormat::Fp8><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_glm_dflash_qk_rope_d64_i8(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out, void* k_out,
                                              void* v_out, int32_t rows, int32_t heads, int32_t kv_heads,
                                              float theta, float eps, void* stream) {
  if (rows < 1 || kv_heads < 1 || heads < 0) return cudaErrorInvalidValue;
  const int warps = rows * (heads + kv_heads);
  qk_rope_d64_kernel<RingFormat::I8><<<(warps * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const bf16*>(qkv), static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm),
      static_cast<const int64_t*>(positions), static_cast<const int32_t*>(slots), static_cast<bf16*>(q_out),
      static_cast<bf16*>(k_out), static_cast<bf16*>(v_out), rows, heads, kv_heads, theta, eps);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_glm_dflash_attention_d64(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, 64, 2, cuteafd::draft_attention::RingFormat::Bf16, scale, static_cast<cudaStream_t>(stream));
}

extern "C" int32_t cuteafd_glm_dflash_attention_d64_fp8(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, 64, 2, cuteafd::draft_attention::RingFormat::Fp8, scale, static_cast<cudaStream_t>(stream));
}

extern "C" int32_t cuteafd_glm_dflash_attention_d64_i8(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  return cuteafd::draft_attention::launch(q, k_block, v_block, k_ring, v_ring, seq_slots,
      ctx_lengths, ctx_ends, nullptr, out, workspace, sequences, block_rows, heads, kv_heads,
      ring, max_keys, window, causal != 0, 64, 2, cuteafd::draft_attention::RingFormat::I8, scale, static_cast<cudaStream_t>(stream));
}

extern "C" uint64_t cuteafd_glm_dflash_attention_workspace_d64(int32_t sequences, int32_t kv_heads, int32_t max_keys) {
  // This ABI admits up to 64 queries per KV head, including smaller launches.
  return cuteafd::draft_attention::workspace(sequences, kv_heads, 2, max_keys, 64);
}
