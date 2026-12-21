#include <math_constants.h>
// Muse-Glimmer text. One CTA per RMS row, one warp per GQA result. Neither
// reduction order nor the KV reader depends on the number of other rows.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "../../../shared/cuda/draft_kv.cuh"

namespace {
using B = __nv_bfloat16;
using F8 = __nv_fp8_e4m3;
constexpr int D = 128;
struct Row {
  uint32_t token, position, slot, page_offset;
  const B* media;
};
struct Batch {
  const Row* rows;
  const uint32_t* pages;
  int count, kv_heads, ring, window, format;
  float eps, post_eps, q_scale, multiplier, cap;
  int record_bytes;
  int hidden, local_intermediate, local_vocab;
  float inv_freq[D / 2];
  B* staged;
  const uint32_t *k_signs, *v_signs;
  uint64_t slot_elements;
};
static_assert(sizeof(Row) == 24 && sizeof(Batch) == 360);

__device__ float maximum(float x) {
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
  return x;
}
#include "kv.cuh"

constexpr int record_stride(int format, int kv_heads) {
  int heads = 2 * kv_heads;
  switch (format) {
    case 0: return heads * D * sizeof(B);
    case 1: return (heads * (D + sizeof(float)) + 15) & ~15;
    case 2: return cuteafd::draft_kv::IntPlane<D, 8>::record_bytes(heads);
    case 3: case 5: case 7: return IntRow(kv_heads,false,false).stride;
    case 4: case 6: case 8: return IntRow(kv_heads,true,false).stride;
    default: return 0;
  }
}
static_assert(record_stride(0, 2) == 1024 && record_stride(0, 1) == 512);
static_assert(record_stride(1, 2) == 528 && record_stride(1, 1) == 272);
static_assert(record_stride(2, 2) == 544 && record_stride(2, 1) == 272);

__device__ float sum(float x) {
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffff, x, i);
  return x;
}
__device__ float inv_rms(const B* x, int n, float eps) {
  __shared__ float part[8];
  int t = threadIdx.x;
  float s = 0;
  for (int i = t; i < n; i += blockDim.x) {
    float v = float(x[i]);
    s += v * v;
  }
  s = sum(s);
  if (!(t % 32)) part[t / 32] = s;
  __syncthreads();
  s = sum(t % 32 < blockDim.x / 32 ? part[t % 32] : 0.f);
  return rsqrtf(s / n + eps);
}

enum Op { Embed, Pre, PostAdd, Final, Attention, SwiGLU, Logits, Seal };

__global__ void norm(Batch b, int op, const B* x, const B* w, B* y) {
  int r = blockIdx.x;
  y += r * b.hidden;
  if (op == Embed) {
    Row row = b.rows[r];
    if (row.slot == UINT32_MAX || row.media) {
      for (int i = threadIdx.x; i < b.hidden; i += blockDim.x)
        y[i] = row.slot == UINT32_MAX ? B(0.f) : row.media[i];
      return;
    }
    x += size_t(row.token) * b.hidden;
  } else {
    x += r * b.hidden;
  }
  float a = inv_rms(x, b.hidden, op == PostAdd ? b.post_eps : b.eps);
  for (int i = threadIdx.x; i < b.hidden; i += blockDim.x) {
    float scale = op == Embed ? 1.f : float(w[i]) + (op == Final ? 0.f : 1.f);
    B n = B(float(x[i]) * a * scale);
    y[i] = op == PostAdd ? B(float(y[i]) + float(n)) : n;
  }
}

// Full layers share the 64-token page table. Sliding layers use per-slot
// append rings, including enough extra rows for the complete tentative step.
__device__ size_t record(Batch b, Row row, unsigned p) {
  return b.window ? size_t(row.slot) * b.ring + p % b.ring :
    size_t(b.pages[row.page_offset + p / 64]) * 64 + p % 64;
}
template<int format>
__device__ void store(Batch b, Row row, void* pool, size_t at, int head, float value) {
  int i = threadIdx.x;
  if constexpr (format >= 3) {
    write_row<format>(b,row,pool,at,head,value);
  } else if constexpr (format == 2) {
    // K1 row records with uniform precision are exactly a single plane
    // with twice as many heads, K heads first, then V heads.
    __shared__ float values[D];
    values[i] = value;
    __syncthreads();
    if (i < 32) {
      const float lane[4] = {values[i], values[i+32], values[i+64], values[i+96]};
      cuteafd::draft_kv::store_int<D, 8>(pool, at, head, 2*b.kv_heads, lane);
    }
    __syncthreads();
  } else if constexpr (format == 1) {
    __shared__ float scales[4];
    float m = maximum(fabsf(value));
    if (!(i % 32)) scales[i / 32] = m;
    __syncthreads();
    m = maximum(i % 32 < 4 ? scales[i % 32] : 0.f);
    float s = m > 0 ? m / 448.f : 1.f;
    F8* ptr = static_cast<F8*>(pool) + at * b.record_bytes;
    ptr[head * D + i] = F8(value * __fdiv_rn(1.f, s));
    int used = 2 * b.kv_heads * (D + 4);
    if (head == 0 && used + i < b.record_bytes) ptr[used + i] = F8(0.f);
    if (!i) reinterpret_cast<float*>(ptr + 2 * b.kv_heads * D)[head] = s;
    __syncthreads();
  } else {
    static_cast<B*>(pool)[(at * 2 * b.kv_heads + head) * D + i] = B(value);
  }
}
template<int format>
__device__ float load(Batch b, const void* pool, size_t at, int head, int i) {
  if constexpr (format >= 3) {
    return read_row<format>(b,pool,at,head,i);
  } else if constexpr (format == 2) {
    using Layout = cuteafd::draft_kv::IntPlane<D, 8>;
    int heads = b.kv_heads * 2;
    auto ptr = static_cast<const uint8_t*>(pool) + at * Layout::record_bytes(heads);
    int group = head * 2 + i / 64;
    float scale = float(reinterpret_cast<const __half*>(ptr + Layout::scales_offset(heads))[group]);
    int code = ptr[head * D + i];
    auto zp = ptr + Layout::zps_offset(heads);
    int zero = zp[group];
    return float(B(float(code - zero) * scale));
  }
  if constexpr (format == 1) {
    auto ptr = static_cast<const F8*>(pool) + at * b.record_bytes;
    return float(B(float(ptr[head * D + i]) *
      reinterpret_cast<const float*>(ptr + 2 * b.kv_heads * D)[head]));
  }
  return float(static_cast<const B*>(pool)[(at * 2 * b.kv_heads + head) * D + i]);
}

template<int format>
__global__ void prepare(Batch b, B* q, const B* k, const B* v, void* pool) {
  int r = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
  Row row = b.rows[r];
  if (row.slot == UINT32_MAX) return;
  bool query = h >= b.kv_heads;
  int base = query ? (r * 16 * b.kv_heads + h - b.kv_heads) * D :
                     (r * b.kv_heads + h) * D;
  auto x = (query ? q : k) + base;
  float inv = inv_rms(x, D, b.eps);
  float a = float(B(float(x[i]) * inv));
  if (query) a = float(B(a * b.q_scale));
  if (b.window) {
    float z = float(B(float(x[i ^ 64]) * inv));
    if (query) z = float(B(z * b.q_scale));
    float angle = float(row.position) * b.inv_freq[i % 64];
    float c = float(B(cosf(angle))), s = float(B(sinf(angle)));
    a = float(B(float(B(a * c)) + float(B((i < 64 ? -z : z) * s))));
  }
  // Every thread has read its partner before any in-place query store.
  __syncthreads();
  if constexpr (format == 7) a = rotate_head(a, b.k_signs);
  if (query) q[base + i] = B(a);
  else {
    auto at = record(b, row, row.position);
    float value = float(v[base + i]);
    if constexpr (rotated<format>) value = rotate_head(value, b.v_signs);
    store<format>(b, row, pool, at, h, a);
    store<format>(b, row, pool, at, h + b.kv_heads, value);
  }
}

template<int format>
__global__ void attend(Batch b, const B* q, B* gate, const void* pool) {
  int r = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
  Row row = b.rows[r];
  int base = (r * 16 * b.kv_heads + h) * D + i;
  if (row.slot == UINT32_MAX) {
    for (int j = 0; j < D; j += 32) gate[base+j] = B(0.f);
    return;
  }
  float accum[4] = {}, m = -CUDART_INF_F, denom = 0;
  unsigned first = b.window && row.position >= unsigned(b.window) ?
    row.position + 1 - b.window : 0;
  for (unsigned p = first; p <= row.position; ++p) {
    auto at = record(b, row, p);
    float dot = 0;
    for (int j = 0; j < D; j += 32)
      dot += float(q[base+j]) * load<format>(b, pool, at, h / 16, i+j);
    // This online softmax uses FP32 probabilities and accumulation. Vendor
    // attn_implementation="eager" rounds its materialized probabilities to BF16.
    float score = sum(dot) * 0.08838834764831845f;
    float next = fmaxf(m, score), old = expf(m-next), w = expf(score-next);
    denom = denom * old + w;
    for (int j = 0; j < D; j += 32)
      accum[j/32] = accum[j/32] * old + w * load<format>(b, pool, at, h/16 + b.kv_heads, i+j);
    m = next;
  }
  for (float& v : accum) v = float(B(v / denom));
  if constexpr (rotated<format>) transform<true>(accum,b.v_signs);
  for (int j = 0; j < D; j += 32) {
    B sigmoid = B(1.f / (1.f + expf(-float(gate[base+j]))));
    gate[base+j] = B(accum[j/32] * float(sigmoid));
  }
}

template<int F>
void launch(Batch b, dim3 prep, dim3 attn, B* q, const B* k, B* v, B* gate, void* pool, cudaStream_t stream) {
  prepare<F><<<prep,D,0,stream>>>(b, q, k, v, pool);
  attend<F><<<attn,32,0,stream>>>(b, q, gate, pool);
}

__global__ void swiglu(B* gate, const B* up, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = float(gate[i]);
    gate[i] = B(float(B(g / (1.f + expf(-g)))) * float(up[i]));
  }
}
__global__ void finish(Batch b, float* logits, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    B scaled = B(float(B(logits[i])) * b.multiplier);
    B bounded = B(tanhf(float(B(__fdiv_rn(float(scaled), b.cap)))));
    logits[i] = float(B(float(bounded) * b.cap));
  }
}
} // namespace

extern "C" __attribute__((visibility("default"))) int cuteafd_glimmer_text_v4(
    const void* batch_ptr, int op, __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* y, __nv_bfloat16* gate, void* pool, cudaStream_t stream) {
  const auto* batch = static_cast<const Batch*>(batch_ptr);
  if (!batch || !x || batch->count <= 0 || batch->count > 8192 ||
      (batch->kv_heads != 1 && batch->kv_heads != 2)) return int(cudaErrorInvalidValue);
  Batch b = *batch;
  // Keep row offsets and rounded-up launch sizes in signed int range.
  const int limit = (INT32_MAX - 255) / b.count;
  if (b.hidden <= 0 || b.hidden > limit || b.local_intermediate <= 0 ||
      b.local_intermediate > limit || b.local_vocab <= 0 || b.local_vocab > limit)
    return int(cudaErrorInvalidValue);
  int n;
  switch (op) {
    case Embed: case Pre: case PostAdd: case Final:
      norm<<<b.count,256,0,stream>>>(b, op, x, w, y);
      break;
    case Attention: {
      if (b.record_bytes <= 0 || b.record_bytes != record_stride(b.format, b.kv_heads))
        return int(cudaErrorInvalidValue);
      if ((b.format >= 3 && b.window) ||
          (b.format >= 5 && (!b.staged || !b.slot_elements)) ||
          (b.format >= 7 && !b.v_signs) || (b.format == 7 && !b.k_signs))
        return int(cudaErrorInvalidValue);
      dim3 prep(17 * b.kv_heads, b.count), attn(16 * b.kv_heads, b.count);
      switch (b.format) {
        case 0: launch<0>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 1: launch<1>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 2: launch<2>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 3: launch<3>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 4: launch<4>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 5: launch<5>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 6: launch<6>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 7: launch<7>(b, prep, attn, x, w, y, gate, pool, stream); break;
        case 8: launch<8>(b, prep, attn, x, w, y, gate, pool, stream); break;
      }
      break;
    }
    case Seal: {
      if (b.format < 5 || b.format > 8 || !pool ||
          b.record_bytes != record_stride(b.format,b.kv_heads)) return int(cudaErrorInvalidValue);
      if (b.format == 6 || b.format == 8)
        seal_page<true><<<dim3(b.kv_heads,4),D,0,stream>>>(b.kv_heads,x,static_cast<uint8_t*>(pool));
      else
        seal_page<false><<<dim3(2*b.kv_heads,4),D,0,stream>>>(b.kv_heads,x,static_cast<uint8_t*>(pool));
      break;
    }
    case SwiGLU:
      n = b.count * b.local_intermediate;
      swiglu<<<(n+255)/256,256,0,stream>>>(x, w, n);
      break;
    case Logits:
      n = b.count * b.local_vocab;
      finish<<<(n+255)/256,256,0,stream>>>(b, reinterpret_cast<float*>(x), n);
      break;
    default: return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
