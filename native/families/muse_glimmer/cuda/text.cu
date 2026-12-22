// Muse-Glimmer text pointwise kernels (Stage B): embedding/media scatter,
// RMSNorm / fused residual+RMSNorm, SwiGLU, and logit softcap. Attention,
// QK-norm/RoPE, SWA ring commit, attention output gate, and BMS page sealing
// execute through SparkInfer AOT programs (PROGRAMS.json, glimmer / glimmer2).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using B = __nv_bfloat16;

struct Row {
  uint32_t token;
  uint32_t slot;
  const B* media;
};

struct Batch {
  const Row* rows;
  int count;
  int hidden;
  int local_intermediate;
  int local_vocab;
  float eps;
  float post_eps;
  float multiplier;
  float cap;
};
static_assert(sizeof(Row) == 16 && sizeof(Batch) == 40);

struct alignas(16) Bf16x8 {
  __nv_bfloat162 p[4];
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16);

__host__ __device__ __forceinline__ bool aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

__device__ __forceinline__ float warp_sum(float x) {
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffff, x, i);
  return x;
}

__device__ __forceinline__ float block_reduce_sum(float s, float* part) {
  int t = threadIdx.x;
  s = warp_sum(s);
  if (!(t & 31)) part[t >> 5] = s;
  __syncthreads();
  float total = warp_sum((t & 31) < (blockDim.x >> 5) ? part[t & 31] : 0.f);
  __syncthreads();
  return total;
}

__device__ __forceinline__ float inv_rms_hidden(const B* x, int n, float eps, float* part) {
  float s = 0.f;
  if (((n & 7) == 0) && aligned16(x)) {
    const Bf16x8* x8 = reinterpret_cast<const Bf16x8*>(x);
    int chunks = n >> 3;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      Bf16x8 v = x8[c];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(v.p[k]);
        s += f.x * f.x + f.y * f.y;
      }
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      float v = float(x[i]);
      s += v * v;
    }
  }
  return rsqrtf(block_reduce_sum(s, part) / n + eps);
}

__device__ __forceinline__ Bf16x8 zero_bf16x8() {
  Bf16x8 z;
  __nv_bfloat162 z2 = __floats2bfloat162_rn(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 4; ++k) z.p[k] = z2;
  return z;
}

enum Op {
  Embed = 0,
  Pre = 1,
  PostAdd = 2,
  Final = 3,
  SwiGLU = 4,
  Logits = 5,
  EmbedPre = 6,
  PostAddPre = 7,
  PostAddFinal = 8,
};

__global__ void norm(Batch b, int op, const B* x, const B* w, B* y) {
  __shared__ float part[8];
  int r = blockIdx.x;
  int n = b.hidden;
  y += size_t(r) * n;
  if (op == Embed) {
    Row row = b.rows[r];
    if (row.slot == UINT32_MAX) {
      if (((n & 7) == 0) && aligned16(y)) {
        Bf16x8* y8 = reinterpret_cast<Bf16x8*>(y);
        Bf16x8 z = zero_bf16x8();
        for (int c = threadIdx.x; c < (n >> 3); c += blockDim.x) y8[c] = z;
      } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = B(0.f);
      }
      return;
    }
    if (row.media) {
      if (((n & 7) == 0) && aligned16(row.media) && aligned16(y)) {
        const Bf16x8* m8 = reinterpret_cast<const Bf16x8*>(row.media);
        Bf16x8* y8 = reinterpret_cast<Bf16x8*>(y);
        for (int c = threadIdx.x; c < (n >> 3); c += blockDim.x) y8[c] = m8[c];
      } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = row.media[i];
      }
      return;
    }
    x += size_t(row.token) * n;
  } else {
    x += size_t(r) * n;
  }
  float a = inv_rms_hidden(x, n, op == PostAdd ? b.post_eps : b.eps, part);
  bool vec8 = ((n & 7) == 0) && aligned16(x) && aligned16(y) && (op == Embed || aligned16(w));
  if (vec8) {
    const Bf16x8* x8 = reinterpret_cast<const Bf16x8*>(x);
    const Bf16x8* w8 = op == Embed ? nullptr : reinterpret_cast<const Bf16x8*>(w);
    Bf16x8* y8 = reinterpret_cast<Bf16x8*>(y);
    float bias = op == Final ? 0.f : 1.f;
    for (int c = threadIdx.x; c < (n >> 3); c += blockDim.x) {
      Bf16x8 vx = x8[c];
      Bf16x8 vw = w8 ? w8[c] : zero_bf16x8();
      Bf16x8 vy = op == PostAdd ? y8[c] : zero_bf16x8();
      Bf16x8 vo;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(vx.p[k]);
        float2 fw = w8 ? __bfloat1622float2(vw.p[k]) : make_float2(0.f, 0.f);
        float s0 = op == Embed ? 1.f : (fw.x + bias);
        float s1 = op == Embed ? 1.f : (fw.y + bias);
        B n0 = B(fx.x * a * s0);
        B n1 = B(fx.y * a * s1);
        if (op == PostAdd) {
          float2 fy = __bfloat1622float2(vy.p[k]);
          n0 = B(fy.x + float(n0));
          n1 = B(fy.y + float(n1));
        }
        vo.p[k] = __halves2bfloat162(n0, n1);
      }
      y8[c] = vo;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      float scale = op == Embed ? 1.f : float(w[i]) + (op == Final ? 0.f : 1.f);
      B nv = B(float(x[i]) * a * scale);
      y[i] = op == PostAdd ? B(float(y[i]) + float(nv)) : nv;
    }
  }
}

__global__ void embed_pre_norm(Batch b, const B* embed, const B* pre_w, B* hidden, B* out) {
  __shared__ float part[8];
  int r = blockIdx.x;
  int n = b.hidden;
  hidden += size_t(r) * n;
  out += size_t(r) * n;
  Row row = b.rows[r];
  if (row.slot == UINT32_MAX) {
    if (((n & 7) == 0) && aligned16(hidden) && aligned16(out)) {
      Bf16x8* h8 = reinterpret_cast<Bf16x8*>(hidden);
      Bf16x8* o8 = reinterpret_cast<Bf16x8*>(out);
      Bf16x8 z = zero_bf16x8();
      for (int c = threadIdx.x; c < (n >> 3); c += blockDim.x) {
        h8[c] = z;
        o8[c] = z;
      }
    } else {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        hidden[i] = B(0.f);
        out[i] = B(0.f);
      }
    }
    return;
  }
  float s2 = 0.f;
  if (row.media) {
    const B* media = row.media;
    bool vec8 = ((n & 7) == 0) && aligned16(media) && aligned16(hidden) && aligned16(pre_w) && aligned16(out);
    if (vec8) {
      const Bf16x8* m8 = reinterpret_cast<const Bf16x8*>(media);
      Bf16x8* h8 = reinterpret_cast<Bf16x8*>(hidden);
      int chunks = n >> 3;
      for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        Bf16x8 vm = m8[c];
        h8[c] = vm;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __bfloat1622float2(vm.p[k]);
          s2 += f.x * f.x + f.y * f.y;
        }
      }
      float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
      const Bf16x8* w8 = reinterpret_cast<const Bf16x8*>(pre_w);
      Bf16x8* o8 = reinterpret_cast<Bf16x8*>(out);
      for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        Bf16x8 vh = h8[c];
        Bf16x8 vw = w8[c];
        Bf16x8 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 fh = __bfloat1622float2(vh.p[k]);
          float2 fw = __bfloat1622float2(vw.p[k]);
          vo.p[k] = __halves2bfloat162(B(fh.x * a2 * (fw.x + 1.f)), B(fh.y * a2 * (fw.y + 1.f)));
        }
        o8[c] = vo;
      }
    } else {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        B hv = media[i];
        hidden[i] = hv;
        float f = float(hv);
        s2 += f * f;
      }
      float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = B(float(hidden[i]) * a2 * (float(pre_w[i]) + 1.f));
      }
    }
    return;
  }
  const B* src = embed + size_t(row.token) * n;
  float a1 = inv_rms_hidden(src, n, b.eps, part);
  bool vec8 = ((n & 7) == 0) && aligned16(src) && aligned16(hidden) && aligned16(pre_w) && aligned16(out);
  if (vec8) {
    const Bf16x8* s8 = reinterpret_cast<const Bf16x8*>(src);
    Bf16x8* h8 = reinterpret_cast<Bf16x8*>(hidden);
    int chunks = n >> 3;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      Bf16x8 vs = s8[c];
      Bf16x8 vh;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(vs.p[k]);
        B h0 = B(f.x * a1);
        B h1 = B(f.y * a1);
        float fh0 = float(h0), fh1 = float(h1);
        s2 += fh0 * fh0 + fh1 * fh1;
        vh.p[k] = __halves2bfloat162(h0, h1);
      }
      h8[c] = vh;
    }
    float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
    const Bf16x8* w8 = reinterpret_cast<const Bf16x8*>(pre_w);
    Bf16x8* o8 = reinterpret_cast<Bf16x8*>(out);
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      Bf16x8 vh = h8[c];
      Bf16x8 vw = w8[c];
      Bf16x8 vo;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fh = __bfloat1622float2(vh.p[k]);
        float2 fw = __bfloat1622float2(vw.p[k]);
        vo.p[k] = __halves2bfloat162(B(fh.x * a2 * (fw.x + 1.f)), B(fh.y * a2 * (fw.y + 1.f)));
      }
      o8[c] = vo;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      B hv = B(float(src[i]) * a1);
      hidden[i] = hv;
      float f = float(hv);
      s2 += f * f;
    }
    float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      out[i] = B(float(hidden[i]) * a2 * (float(pre_w[i]) + 1.f));
    }
  }
}

template<bool is_final>
__global__ void post_add_norm(Batch b, const B* x, const B* post_w, B* hidden, const B* next_w, B* out) {
  __shared__ float part[8];
  int r = blockIdx.x;
  int n = b.hidden;
  x += size_t(r) * n;
  hidden += size_t(r) * n;
  out += size_t(r) * n;
  float a1 = inv_rms_hidden(x, n, b.post_eps, part);
  float s2 = 0.f;
  constexpr float next_bias = is_final ? 0.f : 1.f;
  bool vec8 = ((n & 7) == 0) && aligned16(x) && aligned16(post_w) && aligned16(hidden) &&
              aligned16(next_w) && aligned16(out);
  if (vec8) {
    const Bf16x8* x8 = reinterpret_cast<const Bf16x8*>(x);
    const Bf16x8* pw8 = reinterpret_cast<const Bf16x8*>(post_w);
    Bf16x8* h8 = reinterpret_cast<Bf16x8*>(hidden);
    int chunks = n >> 3;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      Bf16x8 vx = x8[c];
      Bf16x8 vp = pw8[c];
      Bf16x8 vy = h8[c];
      Bf16x8 vh;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(vx.p[k]);
        float2 fp = __bfloat1622float2(vp.p[k]);
        float2 fy = __bfloat1622float2(vy.p[k]);
        B n0 = B(fx.x * a1 * (fp.x + 1.f));
        B n1 = B(fx.y * a1 * (fp.y + 1.f));
        B h0 = B(fy.x + float(n0));
        B h1 = B(fy.y + float(n1));
        float fh0 = float(h0), fh1 = float(h1);
        s2 += fh0 * fh0 + fh1 * fh1;
        vh.p[k] = __halves2bfloat162(h0, h1);
      }
      h8[c] = vh;
    }
    float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
    const Bf16x8* nw8 = reinterpret_cast<const Bf16x8*>(next_w);
    Bf16x8* o8 = reinterpret_cast<Bf16x8*>(out);
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
      Bf16x8 vh = h8[c];
      Bf16x8 vw = nw8[c];
      Bf16x8 vo;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fh = __bfloat1622float2(vh.p[k]);
        float2 fw = __bfloat1622float2(vw.p[k]);
        vo.p[k] = __halves2bfloat162(
            B(fh.x * a2 * (fw.x + next_bias)),
            B(fh.y * a2 * (fw.y + next_bias)));
      }
      o8[c] = vo;
    }
  } else {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      B nv = B(float(x[i]) * a1 * (float(post_w[i]) + 1.f));
      B hv = B(float(hidden[i]) + float(nv));
      hidden[i] = hv;
      float fh = float(hv);
      s2 += fh * fh;
    }
    float a2 = rsqrtf(block_reduce_sum(s2, part) / n + b.eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      out[i] = B(float(hidden[i]) * a2 * (float(next_w[i]) + next_bias));
    }
  }
}

__device__ __forceinline__ B silu_mul(B gate_v, B up_v) {
  float g = float(gate_v);
  return B(float(B(g / (1.f + expf(-g)))) * float(up_v));
}

__global__ void swiglu_vec8(B* gate, const B* up, size_t chunks) {
  size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < chunks) {
    Bf16x8* g8 = reinterpret_cast<Bf16x8*>(gate);
    const Bf16x8* u8 = reinterpret_cast<const Bf16x8*>(up);
    Bf16x8 vg = g8[c];
    Bf16x8 vu = u8[c];
    Bf16x8 vo;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      vo.p[k] = __halves2bfloat162(
          silu_mul(__low2bfloat16(vg.p[k]), __low2bfloat16(vu.p[k])),
          silu_mul(__high2bfloat16(vg.p[k]), __high2bfloat16(vu.p[k])));
    }
    g8[c] = vo;
  }
}

__global__ void swiglu(B* gate, const B* up, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    gate[i] = silu_mul(gate[i], up[i]);
  }
}

__device__ __forceinline__ float softcap_logit(float v, float multiplier, float cap) {
  B scaled = B(float(B(v)) * multiplier);
  B bounded = B(tanhf(float(B(__fdiv_rn(float(scaled), cap)))));
  return float(B(float(bounded) * cap));
}

__global__ void finish_vec4(Batch b, float* logits, size_t chunks) {
  size_t c = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < chunks) {
    float4* l4 = reinterpret_cast<float4*>(logits);
    float4 v = l4[c];
    v.x = softcap_logit(v.x, b.multiplier, b.cap);
    v.y = softcap_logit(v.y, b.multiplier, b.cap);
    v.z = softcap_logit(v.z, b.multiplier, b.cap);
    v.w = softcap_logit(v.w, b.multiplier, b.cap);
    l4[c] = v;
  }
}

__global__ void finish(Batch b, float* logits, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    logits[i] = softcap_logit(logits[i], b.multiplier, b.cap);
  }
}
} // namespace

extern "C" __attribute__((visibility("default"))) int cuteafd_glimmer_text_v6(
    const void* batch_ptr, int op, __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* y, __nv_bfloat16* gate, void* pool, cudaStream_t stream) {
  const auto* batch = static_cast<const Batch*>(batch_ptr);
  if (!batch || !x || batch->count <= 0 || batch->count > 8192) {
    return int(cudaErrorInvalidValue);
  }
  Batch b = *batch;
  // Keep row offsets and rounded-up launch sizes in signed int range.
  const int limit = (INT32_MAX - 255) / b.count;
  if (b.hidden <= 0 || b.hidden > limit || b.local_intermediate <= 0 ||
      b.local_intermediate > limit || b.local_vocab <= 0 || b.local_vocab > limit) {
    return int(cudaErrorInvalidValue);
  }
  switch (op) {
    case Embed: case Pre: case PostAdd: case Final:
      if (!y || (op != Embed && !w)) return int(cudaErrorInvalidValue);
      if (op == Embed && !b.rows) return int(cudaErrorInvalidValue);
      norm<<<b.count, 256, 0, stream>>>(b, op, x, w, y);
      break;
    case EmbedPre:
      if (!b.rows || !w || !y || !gate) return int(cudaErrorInvalidValue);
      embed_pre_norm<<<b.count, 256, 0, stream>>>(b, x, w, y, gate);
      break;
    case PostAddPre:
      if (!w || !y || !gate || !pool) return int(cudaErrorInvalidValue);
      post_add_norm<false><<<b.count, 256, 0, stream>>>(b, x, w, y, gate, static_cast<B*>(pool));
      break;
    case PostAddFinal:
      if (!w || !y || !gate || !pool) return int(cudaErrorInvalidValue);
      post_add_norm<true><<<b.count, 256, 0, stream>>>(b, x, w, y, gate, static_cast<B*>(pool));
      break;
    case SwiGLU: {
      if (!w) return int(cudaErrorInvalidValue);
      size_t total = size_t(b.count) * size_t(b.local_intermediate);
      if (((total & 7) == 0) && aligned16(x) && aligned16(w)) {
        size_t chunks = total >> 3;
        swiglu_vec8<<<unsigned((chunks + 255) / 256), 256, 0, stream>>>(x, w, chunks);
      } else {
        swiglu<<<unsigned((total + 255) / 256), 256, 0, stream>>>(x, w, total);
      }
      break;
    }
    case Logits: {
      size_t total = size_t(b.count) * size_t(b.local_vocab);
      if (((total & 3) == 0) && aligned16(x)) {
        size_t chunks = total >> 2;
        finish_vec4<<<unsigned((chunks + 255) / 256), 256, 0, stream>>>(b, reinterpret_cast<float*>(x), chunks);
      } else {
        finish<<<unsigned((total + 255) / 256), 256, 0, stream>>>(b, reinterpret_cast<float*>(x), total);
      }
      break;
    }
    default:
      return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
