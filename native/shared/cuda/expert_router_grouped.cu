#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>
#include "cuteafd_router.h"

namespace {

constexpr int kGroupedMaxRows = 65536;
constexpr int kUngroupedDelegateMaxRows = 4096;
constexpr int kGroupedMaxExperts = 1024;
constexpr int kGroupedMaxTopk = 16;
constexpr int kGroupedMaxGroups = 512;  // experts <= 1024 with group_size >= 2 => n_group <= 512.
constexpr int kGroupMaskWords = (kGroupedMaxGroups + 31) / 32;

struct Top2 {
  float first;
  float second;
  int count;  // Number of valid elements stored: 0, 1, or 2.
};

// Total ordering for group top-2 value slots:
// valid beats empty, non-NaN beats NaN (including `-inf > NaN`), higher value wins.
__device__ __forceinline__ bool top2_val_better(float va, bool ok_a, float vb, bool ok_b) {
  if (!ok_a) return false;
  if (!ok_b) return true;
  const bool a_nan = isnan(va);
  const bool b_nan = isnan(vb);
  if (a_nan != b_nan) return !a_nan;
  if (a_nan) return false;
  return va > vb;
}

__device__ __forceinline__ Top2 insert_top2(Top2 t, float v, bool valid) {
  if (!valid) return t;
  if (top2_val_better(v, true, t.first, t.count >= 1)) {
    t.second = t.first;
    t.first = v;
    t.count = t.count == 0 ? 1 : 2;
  } else if (top2_val_better(v, true, t.second, t.count >= 2)) {
    t.second = v;
    t.count = 2;
  }
  return t;
}

__device__ __forceinline__ Top2 merge_top2(Top2 a, Top2 b) {
  a = insert_top2(a, b.first, b.count >= 1);
  a = insert_top2(a, b.second, b.count >= 2);
  return a;
}

__device__ __forceinline__ Top2 warp_top2_reduce(float val, bool valid) {
  Top2 t{val, -CUDART_INF_F, valid ? 1 : 0};
  for (int offset = 16; offset; offset >>= 1) {
    const float of = __shfl_down_sync(0xffffffffu, t.first, offset);
    const float os = __shfl_down_sync(0xffffffffu, t.second, offset);
    const int oc = __shfl_down_sync(0xffffffffu, t.count, offset);
    t = merge_top2(t, {of, os, oc});
  }
  return t;
}

// Shared total ordering on `(score, index)` pairs across group and expert selection:
//   1. Any valid candidate (`idx != UINT32_MAX`) beats sentinel (`UINT32_MAX`).
//   2. Any non-NaN score beats NaN (including `-inf > NaN`).
//   3. Among non-NaN scores: higher score wins; exact ties break by lower index.
//   4. Among NaN scores: lower index wins.
__device__ __forceinline__ bool better_candidate(
    float score_a, uint32_t idx_a, float score_b, uint32_t idx_b) {
  if (idx_a == UINT32_MAX) return false;
  if (idx_b == UINT32_MAX) return true;
  const bool a_nan = isnan(score_a);
  const bool b_nan = isnan(score_b);
  if (a_nan != b_nan) return !a_nan;
  if (a_nan) return idx_a < idx_b;
  return score_a > score_b || (score_a == score_b && idx_a < idx_b);
}

__device__ __forceinline__ void warp_argmax_reduce(float& v, uint32_t& i) {
  for (int offset = 16; offset; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, offset);
    const uint32_t oi = __shfl_down_sync(0xffffffffu, i, offset);
    if (better_candidate(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
}

__device__ __forceinline__ bool inactive_live_row(uint64_t row, int tid, int topk,
    const uint32_t* live_rows_ptr, uint32_t* ids, float* routing) {
  if (live_rows_ptr && row >= *live_rows_ptr) {
    if (tid < topk) {
      ids[row * topk + tid] = UINT32_MAX;
      routing[row * topk + tid] = 0.0f;
    }
    return true;
  }
  return false;
}

// Group-limited sigmoid/sqrtsoftplus bias top-k selector in a separate TU so
// all existing kernels in `expert_router.cu` remain byte-identical.
// One CTA owns one row (`blockIdx.x`); within the grouped kernel (`n_group > 1`
// or `rows > 4096`), dispatch depends only on static geometry, never on `rows`,
// preserving strict bitwise decode/spec invariance.
template <int BlockThreads, bool Sigmoid, bool LiveRows>
__global__ void __launch_bounds__(BlockThreads) select_grouped_kernel(
    float* scores, const float* bias, uint32_t* ids, float* routing,
    int experts, int topk, int n_group, int topk_group, float scale,
    const uint32_t* live_rows_ptr) {
  constexpr int NumWarps = BlockThreads / 32;
  const uint64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if constexpr (LiveRows) {
    if (inactive_live_row(row, tid, topk, live_rows_ptr, ids, routing)) return;
  }

  __shared__ float choice_smem[BlockThreads];
  __shared__ float group_score[kGroupedMaxGroups];
  __shared__ Top2 warp_top2[NumWarps];
  __shared__ float warp_value[NumWarps];
  __shared__ uint32_t warp_index[NumWarps];
  __shared__ float selected[kGroupedMaxTopk];
  __shared__ uint32_t group_mask[kGroupMaskWords];
  __shared__ uint32_t winner_index;

  float candidate = -CUDART_INF_F;
  uint32_t index = UINT32_MAX;
  if (tid < experts) {
    const float logit = scores[row * experts + tid];
    const float score = Sigmoid ? 1.0f / (1.0f + expf(-logit))
                                : sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
    scores[row * experts + tid] = score;
    candidate = score + bias[tid];
    index = uint32_t(tid);
  }
  if (tid < kGroupMaskWords) group_mask[tid] = 0u;

  if (n_group > 1 && topk_group < n_group) {
    const int group_size = experts / n_group;
    if ((group_size & 31) == 0) {
      // Fast warp-aligned top-2 reduction (e.g., Ling 512/8 => group_size=64 => 2 warps/group,
      // DeepSeek-V3 256/8 => group_size=32 => 1 warp/group).
      const Top2 wt = warp_top2_reduce(candidate, tid < experts);
      if (lane == 0) warp_top2[warp] = wt;
      __syncthreads();
      if (tid < n_group) {
        const int warps_per_group = group_size >> 5;
        const int base_warp = tid * warps_per_group;
        Top2 t = warp_top2[base_warp];
        for (int w = 1; w < warps_per_group; ++w) {
          t = merge_top2(t, warp_top2[base_warp + w]);
        }
        group_score[tid] = t.first + t.second;
      }
      __syncthreads();
    } else {
      // General exact top-2 reduction for any group_size >= 2 (e.g., 16, 20, 3, 2).
      choice_smem[tid] = candidate;
      __syncthreads();
      if (tid < n_group) {
        const int base = tid * group_size;
        Top2 t{-CUDART_INF_F, -CUDART_INF_F, 0};
        for (int j = 0; j < group_size; ++j) {
          t = insert_top2(t, choice_smem[base + j], true);
        }
        group_score[tid] = t.first + t.second;
      }
      __syncthreads();
    }

    // Select `topk_group` groups with largest top-2 sum; lower group index wins exact ties.
    if (n_group <= 32) {
      if (warp == 0) {
        float gv = lane < n_group ? group_score[lane] : -CUDART_INF_F;
        uint32_t gi = lane < n_group ? uint32_t(lane) : UINT32_MAX;
        uint32_t active_mask = 0u;
        for (int r = 0; r < topk_group; ++r) {
          float v = gv;
          uint32_t i = gi;
          warp_argmax_reduce(v, i);
          const uint32_t winner = __shfl_sync(0xffffffffu, i, 0);
          if (lane == 0 && winner < uint32_t(n_group)) {
            active_mask |= (1u << winner);
          }
          if (uint32_t(lane) == winner) {
            gv = -CUDART_INF_F;
            gi = UINT32_MAX;
          }
        }
        if (lane == 0) group_mask[0] = active_mask;
      }
      __syncthreads();
    } else {
      float gv = tid < n_group ? group_score[tid] : -CUDART_INF_F;
      uint32_t gi = tid < n_group ? uint32_t(tid) : UINT32_MAX;
      for (int r = 0; r < topk_group; ++r) {
        float v = gv;
        uint32_t i = gi;
        warp_argmax_reduce(v, i);
        if (lane == 0) {
          warp_value[warp] = v;
          warp_index[warp] = i;
        }
        __syncthreads();
        if (warp == 0) {
          v = lane < NumWarps ? warp_value[lane] : -CUDART_INF_F;
          i = lane < NumWarps ? warp_index[lane] : UINT32_MAX;
          warp_argmax_reduce(v, i);
          if (lane == 0) {
            winner_index = i;
            if (i < uint32_t(n_group)) {
              group_mask[i >> 5] |= (1u << (i & 31));
            }
          }
        }
        __syncthreads();
        if (uint32_t(tid) == winner_index) {
          gv = -CUDART_INF_F;
          gi = UINT32_MAX;
        }
      }
    }

    if (tid < experts) {
      const int g = tid / group_size;
      const bool active = ((group_mask[g >> 5] >> (g & 31)) & 1u) != 0u;
      if (!active) {
        candidate = -CUDART_INF_F;
        index = UINT32_MAX;
      }
    }
  } else {
    __syncthreads();
  }

  // Global top-k over surviving experts: descending corrected score, lower expert ID on ties.
  for (int rank = 0; rank < topk; ++rank) {
    float v = candidate;
    uint32_t i = index;
    warp_argmax_reduce(v, i);
    if (lane == 0) {
      warp_value[warp] = v;
      warp_index[warp] = i;
    }
    __syncthreads();
    if (warp == 0) {
      v = lane < NumWarps ? warp_value[lane] : -CUDART_INF_F;
      i = lane < NumWarps ? warp_index[lane] : UINT32_MAX;
      warp_argmax_reduce(v, i);
      if (lane == 0) {
        winner_index = i;
        ids[row * topk + rank] = i;
        selected[rank] = (i < uint32_t(experts)) ? scores[row * experts + i] : 0.0f;
      }
    }
    __syncthreads();
    if (uint32_t(tid) == winner_index) {
      candidate = -CUDART_INF_F;
      index = UINT32_MAX;
    }
  }
  __syncthreads();
  if (tid < topk) {
    float total = 0.0f;
    for (int j = 0; j < topk; ++j) total += selected[j];
    routing[row * topk + tid] = (selected[tid] / (total + 1e-20f)) * scale;
  }
}

bool span(const void* p, uint64_t n, int alignment) {
  auto a = reinterpret_cast<uintptr_t>(p);
  return a && (a % alignment) == 0 && a <= UINTPTR_MAX - n;
}

bool disjoint(const void* a, uint64_t n, const void* b, uint64_t m) {
  auto x = reinterpret_cast<uintptr_t>(a);
  auto y = reinterpret_cast<uintptr_t>(b);
  return x + n <= y || y + m <= x;
}

bool valid_grouped_params(int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group, float route_scale) {
  if (rows < 1 || rows > kGroupedMaxRows) return false;
  if (experts < 1 || experts > kGroupedMaxExperts) return false;
  if (topk < 1 || topk > kGroupedMaxTopk || topk > experts) return false;
  if (n_group < 1 || n_group > experts || (experts % n_group) != 0) return false;
  if (topk_group < 1 || topk_group > n_group) return false;
  const int32_t group_size = experts / n_group;
  if (n_group > 1 && group_size < 2) return false;
  if (int64_t(topk) > int64_t(topk_group) * int64_t(group_size)) return false;
  if (!isfinite(route_scale)) return false;
  return true;
}

bool valid_grouped_buffers(const void* logits, const void* bias, const void* ids,
    const void* routing, int32_t rows, int32_t experts, int32_t topk,
    const uint32_t* live_rows_ptr) {
  const void* p[] = {logits, bias, ids, routing, live_rows_ptr};
  const uint64_t n[] = {
    uint64_t(rows) * uint64_t(experts) * 4u,
    uint64_t(experts) * 4u,
    uint64_t(rows) * uint64_t(topk) * 4u,
    uint64_t(rows) * uint64_t(topk) * 4u,
    live_rows_ptr ? 4u : 0u,
  };
  for (int i = 0; i < 5; ++i) {
    if (n[i] && !span(p[i], n[i], 4)) return false;
  }
  for (int i = 0; i < 5; ++i) {
    if (!n[i]) continue;
    for (int j = 0; j < i; ++j) {
      if (!n[j]) continue;
      if (i == 4 && j == 1) continue;  // bias and live_rows_ptr are both read-only.
      if (!disjoint(p[i], n[i], p[j], n[j])) return false;
    }
  }
  return true;
}

template <bool LiveRows>
int32_t launch_grouped(float* logits, const float* bias, uint32_t* ids, float* routing,
    int32_t rows, int32_t experts, int32_t topk, int32_t n_group, int32_t topk_group,
    float route_scale, int32_t sigmoid, const uint32_t* live_rows_ptr, void* stream) {
  auto s = reinterpret_cast<cudaStream_t>(stream);
  if (experts > 512) {
    if (sigmoid) {
      select_grouped_kernel<1024, true, LiveRows><<<rows, 1024, 0, s>>>(
          logits, bias, ids, routing, experts, topk, n_group, topk_group, route_scale, live_rows_ptr);
    } else {
      select_grouped_kernel<1024, false, LiveRows><<<rows, 1024, 0, s>>>(
          logits, bias, ids, routing, experts, topk, n_group, topk_group, route_scale, live_rows_ptr);
    }
  } else {
    if (sigmoid) {
      select_grouped_kernel<512, true, LiveRows><<<rows, 512, 0, s>>>(
          logits, bias, ids, routing, experts, topk, n_group, topk_group, route_scale, live_rows_ptr);
    } else {
      select_grouped_kernel<512, false, LiveRows><<<rows, 512, 0, s>>>(
          logits, bias, ids, routing, experts, topk, n_group, topk_group, route_scale, live_rows_ptr);
    }
  }
  return cudaGetLastError();
}

}  // namespace

extern "C" int32_t cuteafd_router_select_grouped(float* logits, const float* bias,
    uint32_t* ids, float* routing, int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group, float route_scale, int32_t sigmoid, void* stream) {
  if (!valid_grouped_params(rows, experts, topk, n_group, topk_group, route_scale) ||
      !valid_grouped_buffers(logits, bias, ids, routing, rows, experts, topk, nullptr)) {
    return cudaErrorInvalidValue;
  }
  if (n_group == 1 && rows <= kUngroupedDelegateMaxRows) {
    return cuteafd_router_select(logits, bias, nullptr, nullptr, ids, routing,
        rows, experts, topk, route_scale, sigmoid, stream);
  }
  return launch_grouped<false>(logits, bias, ids, routing, rows, experts, topk,
      n_group, topk_group, route_scale, sigmoid, nullptr, stream);
}

extern "C" int32_t cuteafd_router_select_grouped_live(float* logits, const float* bias,
    uint32_t* ids, float* routing, int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group, float route_scale, int32_t sigmoid,
    const uint32_t* live_rows_ptr, void* stream) {
  if (!live_rows_ptr) {
    return cuteafd_router_select_grouped(logits, bias, ids, routing, rows, experts, topk,
        n_group, topk_group, route_scale, sigmoid, stream);
  }
  if (!valid_grouped_params(rows, experts, topk, n_group, topk_group, route_scale) ||
      !valid_grouped_buffers(logits, bias, ids, routing, rows, experts, topk, live_rows_ptr)) {
    return cudaErrorInvalidValue;
  }
  if (n_group == 1 && rows <= kUngroupedDelegateMaxRows) {
    return cuteafd_router_select_live(logits, bias, nullptr, nullptr, ids, routing,
        rows, experts, topk, route_scale, sigmoid, live_rows_ptr, stream);
  }
  return launch_grouped<true>(logits, bias, ids, routing, rows, experts, topk,
      n_group, topk_group, route_scale, sigmoid, live_rows_ptr, stream);
}
