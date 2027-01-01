// W8A16 linear for skinny and medium row counts (drafters, FP8 LM heads):
// E4M3 weights with one FP32 scale per output row and 128-wide K block
// ([n, k / 128], the fp8_row_quant layout), BF16 activations, FP32
// accumulation on tensor cores.
//
// Weights are packed at load into mma.m16n8k16 A-fragment order: tiles of
// 16 rows x 32 k, each 32 lanes x 16 bytes, so a warp streams its tile row
// with one coalesced 16-byte load per lane and converts E4M3 pairs straight
// to BF16x2 (exact: every finite E4M3 value is exactly representable in BF16).
//
// W8A16 (`cuteafd_fp8_w8a16_linear`, `cuteafd_fp8_linear` modes 0 and 1, and
// mode 2 for rows <= 8) runs a 2D (N, M)-tiled, 64-K double-buffered BF16-MMA
// (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) kernel with a
// deterministic, shape-only split-K plan (`w8a16_split_plan(n, k)`, never
// depending on `rows`):
// - Zero `row_max_kernel` and zero `pack_x_kernel`.
// - Wide projections (`gate_up`, `lm_head`, etc.) run with `splits = 1`
//   (single launch, zero scratch). Narrow projections (`attn_conv`, `qkv`, `o`,
//   `down`, `fc`) use a small fixed split (2..8) to saturate all SMs at small
//   M while keeping partial buffers inside L2, followed by a vectorized
//   reduction kernel.
// - For M > 16, multiple M-warps cooperatively unpack E4M3 weights once into
//   shared memory (`sW`), cutting global weight reads and unpack instructions
//   up to 4x while holding static SMEM <= 40 KB (2+ CTAs/SM).
// - Every output element sums K-blocks in the exact same deterministic tree
//   regardless of `rows`, guaranteeing strict bitwise row-invariance across
//   all `rows = 1..inf` and exact bit-for-bit identity across modes 0, 1, and
//   mode 2 (`rows <= 8`).
// - Workspace sizing formulas stay ABI-identical for offline admission checks;
//   when `splits > 1` and `rows` exceeds the workspace capacity, host dispatch
//   chunks `rows` cleanly without ever exceeding `workspace_bytes`.
//
// Mode 2 (`W8a8`) for `rows > 8` retains E4M3 per-row, per-128-K-block dynamic
// activation quantization on `mma.m16n8k32`: `9..64` rows keep the existing
// split-K kernel unchanged, `65..255` rows use a deterministic shape-only
// split-K plan (`w8a8_wide_split_plan(rows, n, k)`, bounded by `split_plan(n, k)`
// so the ABI workspace always fits, and keyed on `sm_count()` so RTX SM120
// 188-SM and Spark SM121 48-SM produce different bits on `65..255`, harmless for
// drafts), and `rows >= 256` keeps `splits = 1` so large batches avoid partial
// buffers and multi-pass weight re-reads. Wide dispatches use
// `load_stream`-pipelined `regpipe_w8a8_2d_kernel` (65..255, or fallback when
// `tile < 256`), unpipelined `__ldg` `regpipe_w8a8_2d_kernel<2, 4, false, false>`
// for single-split `n <= 1024` (when `cpasync64` is inactive), and single-split
// `cp.async.cg` 64-K double-buffered `cpasync64_w8a8_2d_kernel` (rows >= 256,
// tile >= 256, n >= 1024).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "gemv_tiles.cuh"

namespace {

using namespace cuteafd::gemv_tiles;

// The smallest power of two >= amax / 448 (Hugh Madden's glm53f-afd
// pow2_scale, bit for bit): BF16 weights with at most E4M3's 3 mantissa bits
// then quantize exactly.
__device__ __forceinline__ float pow2_scale(float amax) {
  const uint32_t b = __float_as_uint(amax);
  int x = int(b >> 23) - 135 + int((b & 0x7FFFFFu) > 0x600000u);
  x = x < -126 ? -126 : (x > 127 ? 127 : x);
  return __uint_as_float(uint32_t(x + 127) << 23);
}

__device__ __forceinline__ uint8_t e4m3(float x) {
  return __nv_fp8_e4m3(x).__x;
}

__device__ __forceinline__ float quant_error(float x, float s) {
  const float d = float(__nv_fp8_e4m3(x / s)) * s - x;
  return d * d;
}

// One warp per (16-row tile, 128-wide K block): per-row scales, then the
// block's four 16 x 32 tiles in A-fragment order.
// `rule`: 0 amax / 448, 1 pow2_scale, 2 whichever leaves the smaller squared
// error over the row's 128 values (1 for an all-zero block).
__global__ void pack_kernel(const __nv_bfloat16* __restrict__ w, uint8_t* __restrict__ packed,
                            float* __restrict__ scale, int n, int k, int rule) {
  const int kb = blockIdx.x, rt = blockIdx.y, lane = threadIdx.x;
  const int kbs = k / 128;
  __shared__ float s_scale[16];
  for (int r = 0; r < 16; ++r) {
    const __nv_bfloat16* row = w + size_t(rt * 16 + r) * k + kb * 128 + lane * 4;
    float x[4], amax = 0.0f;
    for (int j = 0; j < 4; ++j) {
      x[j] = __bfloat162float(row[j]);
      amax = fmaxf(amax, fabsf(x[j]));
    }
    for (int offset = 16; offset; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    const float sa = amax > 0.0f ? amax / 448.0f : 1.0f, sp = amax > 0.0f ? pow2_scale(amax) : 1.0f;
    float s = rule == 1 ? sp : sa;
    if (rule == 2) {
      float ea = 0.0f, ep = 0.0f;
      for (int j = 0; j < 4; ++j) {
        ea += quant_error(x[j], sa);
        ep += quant_error(x[j], sp);
      }
      for (int offset = 16; offset; offset >>= 1) {
        ea += __shfl_xor_sync(0xffffffffu, ea, offset);
        ep += __shfl_xor_sync(0xffffffffu, ep, offset);
      }
      s = ep < ea ? sp : sa;
    }
    if (lane == 0) {
      s_scale[r] = s;
      scale[size_t(rt * 16 + r) * kbs + kb] = s;
    }
  }
  __syncwarp();
  const int g = lane / 4, c = (lane % 4) * 2;
  const float s_lo = s_scale[g], s_hi = s_scale[g + 8];
  const __nv_bfloat16* lo = w + size_t(rt * 16 + g) * k;
  const __nv_bfloat16* hi = w + size_t(rt * 16 + g + 8) * k;
  auto q = [&](const __nv_bfloat16* row, float s, int col) { return e4m3(__bfloat162float(row[col]) / s); };
  for (int kt = 0; kt < 4; ++kt) {
    uint8_t out[16];
    for (int step = 0; step < 2; ++step) {
      const int k0 = kb * 128 + kt * 32 + step * 16 + c;
      uint8_t* o = out + step * 8;
      o[0] = q(lo, s_lo, k0);
      o[1] = q(lo, s_lo, k0 + 1);
      o[2] = q(hi, s_hi, k0);
      o[3] = q(hi, s_hi, k0 + 1);
      o[4] = q(lo, s_lo, k0 + 8);
      o[5] = q(lo, s_lo, k0 + 9);
      o[6] = q(hi, s_hi, k0 + 8);
      o[7] = q(hi, s_hi, k0 + 9);
    }
    uint4 v;
    memcpy(&v, out, 16);
    reinterpret_cast<uint4*>(packed)[(size_t(rt) * (k / 32) + kb * 4 + kt) * 32 + lane] = v;
  }
}

constexpr int kScaleCols = 256;
int row_max_splits(int k) { return (k + kScaleCols - 1) / kScaleCols; }
size_t row_max_bytes(int k, int stride) { return size_t(row_max_splits(k)) * stride * sizeof(float); }

// --- 2D-tiled, 64-K double-buffered W8A16 BF16-MMA kernel -------------------

// Exact lossless E4M3x2 -> BF16x2 conversion (4 PTX instructions, 0 spills):
// every finite E4M3 value (normals, subnormals, signed zeros) converts exactly
// through FP16 -> FP32 -> BF16x2.
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t pair) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
  const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 bv = __floats2bfloat162_rn(fv.x, fv.y);
  uint32_t out;
  memcpy(&out, &bv, 4);
  return out;
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Shape-only deterministic K split for W8A16 (depends strictly on `(n, k, sm_count)`,
// never on `rows`, and never exceeds `split_plan(n, k)`).
inline void w8a16_split_plan(int n, int k, int* kb_per_split, int* splits) {
  const int tiles = n / 16, kbs = k / 128;
  int ref_kb, ref_s;
  split_plan(n, k, &ref_kb, &ref_s);
  const int min_kbs = tiles <= 64 ? 2 : 4;
  const int max_s_k = kbs >= min_kbs * 2 ? (kbs / min_kbs) : 1;
  const int sms = sm_count();
  const int target_warps = kbs >= 64 ? sms * 6 : sms * 4;
  int wanted = (target_warps + tiles - 1) / tiles;
  const int cap = tiles <= 64 ? 8 : 6;
  if (wanted < 1) wanted = 1;
  if (wanted > cap) wanted = cap;
  if (wanted > max_s_k) wanted = max_s_k;
  if (wanted > ref_s) wanted = ref_s;
  *kb_per_split = (kbs + wanted - 1) / wanted;
  *splits = (kbs + *kb_per_split - 1) / *kb_per_split;
}

// 2D-tiled, `K_STAGE`-double-buffered (64 or 128) W8A16 BF16-MMA kernel.
// Both activations (`sX`) and packed E4M3 weights (`sW`) stream through
// 16-byte `cp.async.cg` so global memory fetches overlap 100% with MMA and
// register E4M3->BF16 conversion.
template <int WARPS_N, int WARPS_M, int WARP_GROUPS, int K_STAGE>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, 512 / (WARPS_N * WARPS_M * 32)) w8a16_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, const float* __restrict__ scale,
    void* __restrict__ out, float* __restrict__ partial, int out_f32, int rows, int n, int k, int kb_per_split,
    int splits) {
  static_assert(K_STAGE == 64 || K_STAGE == 128, "K_STAGE must be 64 or 128");
  constexpr int kThreads = WARPS_N * WARPS_M * 32;
  constexpr int kMTile = WARPS_M * WARP_GROUPS * 8;
  constexpr int kCol16 = K_STAGE / 8;         // 8 (64-K) or 16 (128-K) uint4s per row
  constexpr int kKtPerStage = K_STAGE / 32;   // 2 (64-K) or 4 (128-K) kt tiles
  constexpr int kStageW = WARPS_N * kKtPerStage * 32;

  const int kbs = k / 128;
  const int split = blockIdx.z;
  const int kb0 = split * kb_per_split;
  if (kb0 >= kbs) return;
  const int kb1 = min(kbs, kb0 + kb_per_split);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp_id % WARPS_N;
  const int warp_m = warp_id / WARPS_N;
  const int tiles = n / 16;

  const int m_block0 = blockIdx.x * kMTile;
  const int n_tile0 = blockIdx.y * WARPS_N;
  const int rt = n_tile0 + warp_n;
  const bool rt_valid = rt < tiles;
  const int warp_m0 = warp_m * WARP_GROUPS * 8;
  const int g = lane >> 2;
  const int c = (lane & 3) * 2;

  __shared__ uint4 sX[2][kMTile][kCol16];
  __shared__ uint4 sW[2][kStageW];

  auto load_stage = [&](int stage, int kb, int half) {
    constexpr int total_x = kMTile * kCol16;
    const __nv_bfloat16* x_base = x + size_t(kb) * 128 + half * 64;
    if constexpr (total_x / kThreads > 4) {
#pragma unroll 2
      for (int idx = tid; idx < total_x; idx += kThreads) {
        const int ml = idx / kCol16;
        const int col = idx % kCol16;
        const int m_glob = m_block0 + ml;
        const bool valid = m_glob < rows;
        const void* src = valid ? static_cast<const void*>(x_base + size_t(m_glob) * k + col * 8)
                                : static_cast<const void*>(x);
        cp_async_16_z(&sX[stage][ml][col ^ (ml & 7)], src, valid ? 16 : 0);
      }
    } else {
#pragma unroll
      for (int idx = tid; idx < total_x; idx += kThreads) {
        const int ml = idx / kCol16;
        const int col = idx % kCol16;
        const int m_glob = m_block0 + ml;
        const bool valid = m_glob < rows;
        const void* src = valid ? static_cast<const void*>(x_base + size_t(m_glob) * k + col * 8)
                                : static_cast<const void*>(x);
        cp_async_16_z(&sX[stage][ml][col ^ (ml & 7)], src, valid ? 16 : 0);
      }
    }
    if constexpr (kStageW / kThreads > 4) {
#pragma unroll 2
      for (int idx = tid; idx < kStageW; idx += kThreads) {
        const int wn = idx / (kKtPerStage * 32);
        const int w_off = idx % (kKtPerStage * 32);
        const int kt_sub = w_off >> 5;
        const int wl = w_off & 31;
        const int rt_load = n_tile0 + wn;
        const bool valid = rt_load < tiles;
        const void* wsrc =
            valid ? static_cast<const void*>(wp + (size_t(rt_load) * (k / 32) + kb * 4 + half * 2 + kt_sub) * 32 + wl)
                  : static_cast<const void*>(wp);
        cp_async_16_z(&sW[stage][idx], wsrc, valid ? 16 : 0);
      }
    } else {
#pragma unroll
      for (int idx = tid; idx < kStageW; idx += kThreads) {
        const int wn = idx / (kKtPerStage * 32);
        const int w_off = idx % (kKtPerStage * 32);
        const int kt_sub = w_off >> 5;
        const int wl = w_off & 31;
        const int rt_load = n_tile0 + wn;
        const bool valid = rt_load < tiles;
        const void* wsrc =
            valid ? static_cast<const void*>(wp + (size_t(rt_load) * (k / 32) + kb * 4 + half * 2 + kt_sub) * 32 + wl)
                  : static_cast<const void*>(wp);
        cp_async_16_z(&sW[stage][idx], wsrc, valid ? 16 : 0);
      }
    }
    cp_async_commit();
  };

  auto compute_stage = [&](int stage, float (&blk)[WARP_GROUPS][4]) {
    if (!rt_valid) return;
#pragma unroll
    for (int kt_sub = 0; kt_sub < kKtPerStage; ++kt_sub) {
      const uint4 wv = sW[stage][warp_n * (kKtPerStage * 32) + kt_sub * 32 + lane];
      const int col_a = kt_sub * 4 + ((lane >> 3) & 1);
      const int col_b = kt_sub * 4 + 2 + ((lane >> 3) & 1);
      {
        const uint32_t a0[4] = {
            fp8x2_to_bf16x2(wv.x & 0xffffu), fp8x2_to_bf16x2(wv.x >> 16),
            fp8x2_to_bf16x2(wv.y & 0xffffu), fp8x2_to_bf16x2(wv.y >> 16),
        };
        if constexpr (WARP_GROUPS == 1) {
          const int ml = warp_m0 + (lane & 7);
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &sX[stage][ml][col_a ^ (ml & 7)]);
          mma_bf16(blk[0], a0, b0, b1);
        } else {
          const int sub_m = (lane >> 4) * 8 + (lane & 7);
#pragma unroll
          for (int pair = 0; pair < WARP_GROUPS / 2; ++pair) {
            const int ml = warp_m0 + pair * 16 + sub_m;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sX[stage][ml][col_a ^ (ml & 7)]);
            mma_bf16(blk[2 * pair], a0, b0_0, b1_0);
            mma_bf16(blk[2 * pair + 1], a0, b0_1, b1_1);
          }
        }
      }
      {
        const uint32_t a1[4] = {
            fp8x2_to_bf16x2(wv.z & 0xffffu), fp8x2_to_bf16x2(wv.z >> 16),
            fp8x2_to_bf16x2(wv.w & 0xffffu), fp8x2_to_bf16x2(wv.w >> 16),
        };
        if constexpr (WARP_GROUPS == 1) {
          const int ml = warp_m0 + (lane & 7);
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &sX[stage][ml][col_b ^ (ml & 7)]);
          mma_bf16(blk[0], a1, b0, b1);
        } else {
          const int sub_m = (lane >> 4) * 8 + (lane & 7);
#pragma unroll
          for (int pair = 0; pair < WARP_GROUPS / 2; ++pair) {
            const int ml = warp_m0 + pair * 16 + sub_m;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sX[stage][ml][col_b ^ (ml & 7)]);
            mma_bf16(blk[2 * pair], a1, b0_0, b1_0);
            mma_bf16(blk[2 * pair + 1], a1, b0_1, b1_1);
          }
        }
      }
    }
  };

  const float* s_lo = rt_valid ? (scale + size_t(rt * 16 + g) * kbs) : scale;
  const float* s_hi = rt_valid ? (scale + size_t(rt * 16 + g + 8) * kbs) : scale;

  float acc[WARP_GROUPS][4];
#pragma unroll
  for (int i = 0; i < WARP_GROUPS; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  load_stage(0, kb0, 0);
  cp_async_wait_all();
  __syncthreads();

  if constexpr (K_STAGE == 64) {
    for (int kb = kb0; kb < kb1; ++kb) {
      load_stage(1, kb, 1);

      float blk[WARP_GROUPS][4];
#pragma unroll
      for (int i = 0; i < WARP_GROUPS; ++i) {
        blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;
      }
      compute_stage(0, blk);

      cp_async_wait_all();
      __syncthreads();

      if (kb + 1 < kb1) {
        load_stage(0, kb + 1, 0);
      }

      compute_stage(1, blk);

      if (rt_valid) {
        const float lo = __ldg(s_lo + kb);
        const float hi = __ldg(s_hi + kb);
#pragma unroll
        for (int i = 0; i < WARP_GROUPS; ++i) {
          acc[i][0] += blk[i][0] * lo;
          acc[i][1] += blk[i][1] * lo;
          acc[i][2] += blk[i][2] * hi;
          acc[i][3] += blk[i][3] * hi;
        }
      }

      if (kb + 1 < kb1) {
        cp_async_wait_all();
        __syncthreads();
      }
    }
  } else {
    int stage = 0;
    for (int kb = kb0; kb < kb1; ++kb) {
      if (kb + 1 < kb1) {
        load_stage(stage ^ 1, kb + 1, 0);
      }

      float blk[WARP_GROUPS][4];
#pragma unroll
      for (int i = 0; i < WARP_GROUPS; ++i) {
        blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;
      }
      compute_stage(stage, blk);

      if (rt_valid) {
        const float lo = __ldg(s_lo + kb);
        const float hi = __ldg(s_hi + kb);
#pragma unroll
        for (int i = 0; i < WARP_GROUPS; ++i) {
          acc[i][0] += blk[i][0] * lo;
          acc[i][1] += blk[i][1] * lo;
          acc[i][2] += blk[i][2] * hi;
          acc[i][3] += blk[i][3] * hi;
        }
      }

      if (kb + 1 < kb1) {
        cp_async_wait_all();
        __syncthreads();
        stage ^= 1;
      }
    }
  }

  if (!rt_valid) return;
  const int col_lo = rt * 16 + g;
  const int col_hi = col_lo + 8;
  const size_t split_base = size_t(split) * rows;
#pragma unroll
  for (int i = 0; i < WARP_GROUPS; ++i) {
    const int m0 = m_block0 + warp_m0 + i * 8 + c;
    if (m0 < rows) {
      if (splits > 1) {
        partial[(split_base + m0) * n + col_lo] = acc[i][0];
        partial[(split_base + m0) * n + col_hi] = acc[i][2];
      } else if (out_f32) {
        static_cast<float*>(out)[size_t(m0) * n + col_lo] = acc[i][0];
        static_cast<float*>(out)[size_t(m0) * n + col_hi] = acc[i][2];
      } else {
        static_cast<__nv_bfloat16*>(out)[size_t(m0) * n + col_lo] = __float2bfloat16(acc[i][0]);
        static_cast<__nv_bfloat16*>(out)[size_t(m0) * n + col_hi] = __float2bfloat16(acc[i][2]);
      }
    }
    if (m0 + 1 < rows) {
      if (splits > 1) {
        partial[(split_base + m0 + 1) * n + col_lo] = acc[i][1];
        partial[(split_base + m0 + 1) * n + col_hi] = acc[i][3];
      } else if (out_f32) {
        static_cast<float*>(out)[size_t(m0 + 1) * n + col_lo] = acc[i][1];
        static_cast<float*>(out)[size_t(m0 + 1) * n + col_hi] = acc[i][3];
      } else {
        static_cast<__nv_bfloat16*>(out)[size_t(m0 + 1) * n + col_lo] = __float2bfloat16(acc[i][1]);
        static_cast<__nv_bfloat16*>(out)[size_t(m0 + 1) * n + col_hi] = __float2bfloat16(acc[i][3]);
      }
    }
  }
}

// Vectorized deterministic split-K reduction (`n` is a multiple of 16, so
// `total = rows * n` is always a multiple of 16 -> 8-element `uint4` BF16 /
// 2x `float4` F32 stores). Sums splits strictly in `0..splits-1` order.
__global__ void reduce_w8a16_vec8_kernel(const float* __restrict__ partial, void* __restrict__ out, int out_f32,
                                         size_t total, int splits) {
  const size_t total4 = total >> 2;
  const float4* p4 = reinterpret_cast<const float4*>(partial);
  if (out_f32) {
    float4* o4 = static_cast<float4*>(out);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total4; i += size_t(gridDim.x) * blockDim.x) {
      float4 v = p4[i];
      for (int s = 1; s < splits; ++s) {
        const float4 u = p4[size_t(s) * total4 + i];
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      o4[i] = v;
    }
  } else {
    const size_t total8 = total >> 3;
    uint4* o8 = static_cast<uint4*>(out);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total8; i += size_t(gridDim.x) * blockDim.x) {
      float4 a = p4[2 * i];
      float4 b = p4[2 * i + 1];
      for (int s = 1; s < splits; ++s) {
        const size_t base = size_t(s) * total4 + 2 * i;
        const float4 ua = p4[base];
        const float4 ub = p4[base + 1];
        a.x += ua.x; a.y += ua.y; a.z += ua.z; a.w += ua.w;
        b.x += ub.x; b.y += ub.y; b.z += ub.z; b.w += ub.w;
      }
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
      uint4 packed;
      memcpy(&packed.x, &b0, 4);
      memcpy(&packed.y, &b1, 4);
      memcpy(&packed.z, &b2, 4);
      memcpy(&packed.w, &b3, 4);
      o8[i] = packed;
    }
  }
}

// Dispatches every W8A16 call through the exact same shape-only split-K
// reduction tree (`w8a16_split_plan(n, k)`), choosing CTA shape strictly by
// `(rows, n)` while keeping every output row 100% bitwise invariant across
// all row counts `rows = 1..inf`.
int32_t launch_w8a16_bf16(const void* x, const void* packed, const void* scale, void* out, int32_t out_f32,
                          int32_t rows, int32_t k, int32_t n, void* workspace, size_t workspace_bytes,
                          cudaStream_t s) {
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  const auto* wp = static_cast<const uint4*>(packed);
  const auto* sc = static_cast<const float*>(scale);
  const int tiles = n / 16;

  int kb_per_split, splits;
  w8a16_split_plan(n, k, &kb_per_split, &splits);

  int max_chunk = rows;
  float* partial = nullptr;
  if (splits > 1) {
    partial = static_cast<float*>(workspace);
    const size_t row_bytes = size_t(splits) * n * sizeof(float);
    const size_t fit = workspace_bytes / row_bytes;
    if (fit < 1) return cudaErrorInvalidValue;
    if (fit < size_t(rows)) {
      max_chunk = int(fit);
      if (max_chunk >= 128) max_chunk = (max_chunk / 128) * 128;
      else if (max_chunk >= 64) max_chunk = (max_chunk / 64) * 64;
      else if (max_chunk >= 32) max_chunk = (max_chunk / 32) * 32;
    }
  }

  const size_t out_row = size_t(n) * (out_f32 ? 4 : 2);
  for (int first = 0; first < rows; first += max_chunk) {
    const int m = (rows - first) < max_chunk ? (rows - first) : max_chunk;
    const __nv_bfloat16* xm = xb + size_t(first) * k;
    void* om = static_cast<uint8_t*>(out) + size_t(first) * out_row;

    if (m <= 8) {
      if (tiles * splits <= sm_count() * 2) {
        w8a16_bf16_gemm_kernel<1, 1, 1, 128><<<dim3(1, tiles, splits), 32, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      } else {
        w8a16_bf16_gemm_kernel<2, 1, 1, 128><<<dim3(1, (tiles + 1) / 2, splits), 64, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      }
    } else if (m <= 16) {
      if (tiles * splits <= sm_count() * 2) {
        w8a16_bf16_gemm_kernel<1, 1, 2, 128><<<dim3(1, tiles, splits), 32, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      } else {
        w8a16_bf16_gemm_kernel<2, 1, 2, 128><<<dim3(1, (tiles + 1) / 2, splits), 64, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      }
    } else if (m <= 32) {
      // M_TILE = 32, WARPS_M = 1 (zero duplicate M-warp weight unpacks!).
      if (((tiles + 3) / 4) * splits >= sm_count()) {
        w8a16_bf16_gemm_kernel<4, 1, 4, 128><<<dim3(1, (tiles + 3) / 4, splits), 128, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      } else {
        w8a16_bf16_gemm_kernel<2, 1, 4, 128><<<dim3(1, (tiles + 1) / 2, splits), 64, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      }
    } else if (m <= 64) {
      // M_TILE = 64, WARP_GROUPS = 8, WARPS_M = 1 (16 MMAs per weight unpack, zero duplicate unpacks!).
      if (((tiles + 3) / 4) * splits >= sm_count()) {
        w8a16_bf16_gemm_kernel<4, 1, 8, 64><<<dim3(1, (tiles + 3) / 4, splits), 128, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      } else {
        w8a16_bf16_gemm_kernel<2, 1, 8, 64><<<dim3(1, (tiles + 1) / 2, splits), 64, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      }
    } else {
      // M > 64: M_TILE = 128, WARP_GROUPS = 8, WARPS_M = 2 (16 MMAs per unpack, 40 KB SMEM).
      const int mt = (m + 127) / 128;
      if (mt * ((tiles + 3) / 4) * splits >= sm_count()) {
        w8a16_bf16_gemm_kernel<4, 2, 8, 64><<<dim3(mt, (tiles + 3) / 4, splits), 256, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      } else {
        w8a16_bf16_gemm_kernel<2, 2, 8, 64><<<dim3(mt, (tiles + 1) / 2, splits), 128, 0, s>>>(
            xm, wp, sc, om, partial, out_f32, m, n, k, kb_per_split, splits);
      }
    }

    if (splits > 1) {
      const size_t total = size_t(m) * n;
      const size_t items = out_f32 ? (total >> 2) : (total >> 3);
      const int blocks = int((items + 255) / 256 < 4096 ? (items + 255) / 256 : 4096);
      reduce_w8a16_vec8_kernel<<<blocks, 256, 0, s>>>(partial, om, out_f32, total, splits);
    }
  }
  return cudaGetLastError();
}

// --- cuteafd_fp8_linear's W8A8 route (mode 2, rows > 8) ---------------------

// Rows per pass of the wide and W8A8 workspace admission formulas.
constexpr int kWideRows = 128;
// Most rows the W8A8 mode keeps on the W8A16 path (one draft block).
constexpr int kW8a16Rows = 8;

// Four floats to E4M3 (round to nearest, saturating), first in the low byte.
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// W8A8 activations: per row and 128-wide K block, E4M3 at amax / 448 (1 for a
// zero block) in mma.m16n8k32 B-fragment order under the packed weights' K order.
__global__ void pack_x_e4m3_kernel(const __nv_bfloat16* __restrict__ x, uint2* __restrict__ xq,
                                   float* __restrict__ sxa, int rows, int k, int groups, int stride) {
  const int kb = blockIdx.x, group = blockIdx.y, lane = threadIdx.x;
  const int m = group * 8 + lane / 4, c = (lane % 4) * 2;
  float v[4][8];
  float amax = 0.0f;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float lo = 0.0f, hi = 0.0f;
      if (m < rows) {
        const __nv_bfloat162 pair =
            *reinterpret_cast<const __nv_bfloat162*>(x + size_t(m) * k + kb * 128 + kt * 32 + c + 8 * p);
        lo = __low2float(pair);
        hi = __high2float(pair);
      }
      v[kt][2 * p] = lo;
      v[kt][2 * p + 1] = hi;
      amax = fmaxf(amax, fmaxf(fabsf(lo), fabsf(hi)));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const float s = amax > 0.0f ? amax / 448.0f : 1.0f;
  if (lane % 4 == 0) sxa[size_t(kb) * stride + m] = s;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    uint2 q;
    q.x = e4m3x4(v[kt][0] / s, v[kt][1] / s, v[kt][2] / s, v[kt][3] / s);
    q.y = e4m3x4(v[kt][4] / s, v[kt][5] / s, v[kt][6] / s, v[kt][7] / s);
    xq[(size_t(kb * 4 + kt) * groups + group) * 32 + lane] = q;
  }
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int GROUPS>
__global__ void __launch_bounds__(kWarps * 32) gemv_w8a8_kernel(
    const uint4* __restrict__ wp, const float* __restrict__ scale, const uint2* __restrict__ xq,
    const float* __restrict__ sxa, void* __restrict__ out, float* __restrict__ partial, int out_f32, int rows, int n,
    int k, int kb_per_split, int splits, int stride) {
  const int lane = threadIdx.x & 31;
  const int warp = blockIdx.x * kWarps + threadIdx.x / 32;
  const int tiles = n / 16;
  if (warp >= tiles * splits) return;
  const int rt = warp % tiles, split = warp / tiles;
  const int kbs = k / 128;
  const int kb0 = split * kb_per_split, kb1 = min(kbs, kb0 + kb_per_split);
  const int g = lane / 4, c = (lane % 4) * 2;
  float acc[GROUPS][4];
#pragma unroll
  for (int i = 0; i < GROUPS; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  const uint4* wrow = wp + size_t(rt) * (k / 32) * 32 + lane;
  const float* s_lo = scale + size_t(rt * 16 + g) * kbs;
  const float* s_hi = scale + size_t(rt * 16 + g + 8) * kbs;
  uint4 a[4];
  if (kb0 < kb1) {
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) a[kt] = load_stream(wrow + size_t(kb0 * 4 + kt) * 32);
  }
  for (int kb = kb0; kb < kb1; ++kb) {
    uint4 next[4];
    if (kb + 1 < kb1) {
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) next[kt] = load_stream(wrow + size_t((kb + 1) * 4 + kt) * 32);
    }
    float blk[GROUPS][4];
#pragma unroll
    for (int i = 0; i < GROUPS; ++i) blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t af[4] = {__byte_perm(a[kt].x, a[kt].y, 0x5410), __byte_perm(a[kt].x, a[kt].y, 0x7632),
                              __byte_perm(a[kt].z, a[kt].w, 0x5410), __byte_perm(a[kt].z, a[kt].w, 0x7632)};
      const uint2* b = xq + (size_t(kb * 4 + kt) * GROUPS) * 32 + lane;
#pragma unroll
      for (int i = 0; i < GROUPS; ++i) {
        const uint2 bv = __ldg(b + i * 32);
        mma_e4m3(blk[i], af, bv.x, bv.y);
      }
    }
    const float lo = __ldg(s_lo + kb), hi = __ldg(s_hi + kb);
    const float* sk = sxa + size_t(kb) * stride + c;
#pragma unroll
    for (int i = 0; i < GROUPS; ++i) {
      const float2 sa = __ldg(reinterpret_cast<const float2*>(sk + i * 8));
      acc[i][0] += blk[i][0] * (lo * sa.x);
      acc[i][1] += blk[i][1] * (lo * sa.y);
      acc[i][2] += blk[i][2] * (hi * sa.x);
      acc[i][3] += blk[i][3] * (hi * sa.y);
    }
    if (kb + 1 < kb1) {
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) a[kt] = next[kt];
    }
  }
  const int row_lo = rt * 16 + g, row_hi = row_lo + 8;
#pragma unroll
  for (int i = 0; i < GROUPS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int m = i * 8 + c + (j & 1);
      const int col = j < 2 ? row_lo : row_hi;
      if (m >= rows) continue;
      if (splits > 1) {
        partial[(size_t(split) * rows + m) * n + col] = acc[i][j];
      } else if (out_f32) {
        static_cast<float*>(out)[size_t(m) * n + col] = acc[i][j];
      } else {
        static_cast<__nv_bfloat16*>(out)[size_t(m) * n + col] = __float2bfloat16(acc[i][j]);
      }
    }
  }
}

// Deterministic K split for wide W8A8 (mode 2, rows > 64):
// - `rows >= 256` or `kbs > 64` (e.g. DFlash2 `fc`): `splits = 1` so large
//   batches keep full tiles, zero partial buffers, and single-pass weight reads.
// - `65..255`: shape-only split depending strictly on `(n, k, sm_count)`, never
//   exceeding `split_plan(n, k)` so the preserved ABI workspace holds partials.
inline void w8a8_wide_split_plan(int rows, int n, int k, int* kb_per_split, int* splits) {
  const int tiles = n / 16, kbs = k / 128;
  if (rows >= 256 || kbs > 64) {
    *kb_per_split = kbs;
    *splits = 1;
    return;
  }
  int ref_kb, ref_s;
  split_plan(n, k, &ref_kb, &ref_s);
  const int min_kbs = tiles <= 64 ? 2 : 4;
  const int max_s_k = kbs >= min_kbs * 2 ? (kbs / min_kbs) : 1;
  const int cap = tiles <= 16 ? 16 : (tiles <= 64 ? 8 : 4);
  int wanted = (sm_count() * 4 + tiles - 1) / tiles;
  if (wanted < 1) wanted = 1;
  if (wanted > cap) wanted = cap;
  if (wanted > max_s_k) wanted = max_s_k;
  if (wanted > ref_s) wanted = ref_s;
  *kb_per_split = (kbs + wanted - 1) / wanted;
  *splits = (kbs + *kb_per_split - 1) / *kb_per_split;
}

// 2D-grid, `load_stream`-double-buffered W8A8 kernel with optional cross-CTA
// split-K (`blockIdx.z`). Streams packed weights past L1 so reused E4M3
// activations (`xq`) and block scales (`sxa`) stay resident in L1/L2.
template <int WARPS, int GROUPS, bool SPLIT_K, bool PIPELINE = true>
__global__ void __launch_bounds__(WARPS * 32) regpipe_w8a8_2d_kernel(
    const uint4* __restrict__ wp, const float* __restrict__ scale, const uint2* __restrict__ xq,
    const float* __restrict__ sxa, void* __restrict__ out, float* __restrict__ partial, int out_f32, int rows,
    int n, int k, int groups_total, int stride, int kb_per_split) {
  const int lane = threadIdx.x & 31;
  const int rt = blockIdx.y * WARPS + threadIdx.x / 32;
  const int tiles = n / 16;
  if (rt >= tiles) return;
  const int mg = blockIdx.x * GROUPS, m0 = mg * 8;
  const int kbs = k / 128;
  const int kb0 = SPLIT_K ? blockIdx.z * kb_per_split : 0;
  const int kb1 = SPLIT_K ? min(kbs, kb0 + kb_per_split) : kbs;
  if (kb0 >= kb1) return;
  const int g = lane / 4, c = (lane % 4) * 2;
  float acc[GROUPS][4];
#pragma unroll
  for (int i = 0; i < GROUPS; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  const uint4* wrow = wp + size_t(rt) * (k / 32) * 32 + lane;
  const float* s_lo = scale + size_t(rt * 16 + g) * kbs;
  const float* s_hi = scale + size_t(rt * 16 + g + 8) * kbs;
  const uint2* xrow = xq + size_t(mg) * 32 + lane;
  if constexpr (PIPELINE) {
    uint4 a[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) a[kt] = load_stream(wrow + size_t(kb0 * 4 + kt) * 32);
    for (int kb = kb0; kb < kb1; ++kb) {
      uint4 next[4];
      if (kb + 1 < kb1) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) next[kt] = load_stream(wrow + size_t((kb + 1) * 4 + kt) * 32);
      }
      const float lo = __ldg(s_lo + kb), hi = __ldg(s_hi + kb);
      float blk[GROUPS][4];
#pragma unroll
      for (int i = 0; i < GROUPS; ++i) blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t af[4] = {__byte_perm(a[kt].x, a[kt].y, 0x5410), __byte_perm(a[kt].x, a[kt].y, 0x7632),
                                __byte_perm(a[kt].z, a[kt].w, 0x5410), __byte_perm(a[kt].z, a[kt].w, 0x7632)};
        const uint2* b = xrow + size_t((kb * 4 + kt) * groups_total) * 32;
#pragma unroll
        for (int i = 0; i < GROUPS; ++i) {
          const uint2 bv = __ldg(b + i * 32);
          mma_e4m3(blk[i], af, bv.x, bv.y);
        }
      }
      const float* sk = sxa + size_t(kb) * stride + m0 + c;
#pragma unroll
      for (int i = 0; i < GROUPS; ++i) {
        const float2 sa = __ldg(reinterpret_cast<const float2*>(sk + i * 8));
        acc[i][0] += blk[i][0] * (lo * sa.x);
        acc[i][1] += blk[i][1] * (lo * sa.y);
        acc[i][2] += blk[i][2] * (hi * sa.x);
        acc[i][3] += blk[i][3] * (hi * sa.y);
      }
      if (kb + 1 < kb1) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) a[kt] = next[kt];
      }
    }
  } else {
    for (int kb = kb0; kb < kb1; ++kb) {
      uint4 a[4];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) a[kt] = __ldg(wrow + size_t(kb * 4 + kt) * 32);
      const float lo = __ldg(s_lo + kb), hi = __ldg(s_hi + kb);
      float blk[GROUPS][4];
#pragma unroll
      for (int i = 0; i < GROUPS; ++i) blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t af[4] = {__byte_perm(a[kt].x, a[kt].y, 0x5410), __byte_perm(a[kt].x, a[kt].y, 0x7632),
                                __byte_perm(a[kt].z, a[kt].w, 0x5410), __byte_perm(a[kt].z, a[kt].w, 0x7632)};
        const uint2* b = xrow + size_t((kb * 4 + kt) * groups_total) * 32;
#pragma unroll
        for (int i = 0; i < GROUPS; ++i) {
          const uint2 bv = __ldg(b + i * 32);
          mma_e4m3(blk[i], af, bv.x, bv.y);
        }
      }
      const float* sk = sxa + size_t(kb) * stride + m0 + c;
#pragma unroll
      for (int i = 0; i < GROUPS; ++i) {
        const float2 sa = __ldg(reinterpret_cast<const float2*>(sk + i * 8));
        acc[i][0] += blk[i][0] * (lo * sa.x);
        acc[i][1] += blk[i][1] * (lo * sa.y);
        acc[i][2] += blk[i][2] * (hi * sa.x);
        acc[i][3] += blk[i][3] * (hi * sa.y);
      }
    }
  }
  const int row_lo = rt * 16 + g, row_hi = row_lo + 8;
#pragma unroll
  for (int i = 0; i < GROUPS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int m = m0 + i * 8 + c + (j & 1);
      const int col = j < 2 ? row_lo : row_hi;
      if (m >= rows) continue;
      if constexpr (SPLIT_K) {
        partial[(size_t(blockIdx.z) * rows + m) * n + col] = acc[i][j];
      } else if (out_f32) {
        static_cast<float*>(out)[size_t(m) * n + col] = acc[i][j];
      } else {
        static_cast<__nv_bfloat16*>(out)[size_t(m) * n + col] = __float2bfloat16(acc[i][j]);
      }
    }
  }
}

// 64-K double-buffered `cp.async.cg` W8A8 2D kernel for large M (>= 256,
// single-split only): shares both packed weights (`sW`) and E4M3 activations
// (`sX`) across `WARPS_N * WARPS_M` warps in shared memory while executing the
// exact same `[0, kbs)` reduction tree as single-split `regpipe_w8a8_2d_kernel`.
template <int WARPS_N, int WARPS_M, int WARP_GROUPS>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32) cpasync64_w8a8_2d_kernel(
    const uint4* __restrict__ wp, const float* __restrict__ scale, const uint2* __restrict__ xq,
    const float* __restrict__ sxa, void* __restrict__ out, int out_f32, int rows, int n, int k, int groups_total,
    int stride) {
  constexpr int kThreads = WARPS_N * WARPS_M * 32;
  constexpr int kGroupsCTA = WARPS_M * WARP_GROUPS;
  constexpr int kStageX = 2 * kGroupsCTA * 32;  // uint2 per 64-K stage
  constexpr int kStageW = WARPS_N * 2 * 32;     // uint4 per 64-K stage

  const int kbs = k / 128;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WARPS_N;
  const int wm = warp / WARPS_N;
  const int tiles = n / 16;
  const int rt = blockIdx.y * WARPS_N + wn;
  const bool valid_n = rt < tiles;
  const int mg = blockIdx.x * kGroupsCTA, m0 = mg * 8;
  const int wm_g0 = wm * WARP_GROUPS;
  const int g = lane >> 2, c = (lane & 3) * 2;

  __shared__ __align__(16) uint2 sX[2][kStageX];
  __shared__ uint4 sW[2][kStageW];

  auto load_half = [&](int stage, int kb, int half) {
    constexpr int total_x16 = kStageX / 2;
    for (int idx = tid; idx < total_x16; idx += kThreads) {
      const int elem = idx * 2;
      const int kt_sub = elem / (kGroupsCTA * 32);
      const int off = elem % (kGroupsCTA * 32);
      const int grp = off >> 5;
      const int ln = off & 31;
      const void* src = xq + (size_t(kb * 4 + half * 2 + kt_sub) * groups_total + mg + grp) * 32 + ln;
      cp_async_16_z(&sX[stage][elem], src, 16);
    }
    for (int idx = tid; idx < kStageW; idx += kThreads) {
      const int wni = idx / 64;
      const int off = idx & 63;
      const int kt_sub = off >> 5;
      const int ln = off & 31;
      const int rti = blockIdx.y * WARPS_N + wni;
      const bool ok = rti < tiles;
      const void* wsrc =
          ok ? static_cast<const void*>(wp + (size_t(rti) * (k / 32) + kb * 4 + half * 2 + kt_sub) * 32 + ln)
             : static_cast<const void*>(wp);
      cp_async_16_z(&sW[stage][idx], wsrc, ok ? 16 : 0);
    }
    cp_async_commit();
  };

  float acc[WARP_GROUPS][4];
#pragma unroll
  for (int i = 0; i < WARP_GROUPS; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

  const float* s_lo = valid_n ? (scale + size_t(rt * 16 + g) * kbs) : scale;
  const float* s_hi = valid_n ? (scale + size_t(rt * 16 + g + 8) * kbs) : scale;

  load_half(0, 0, 0);
  for (int kb = 0; kb < kbs; ++kb) {
    float blk[WARP_GROUPS][4];
#pragma unroll
    for (int i = 0; i < WARP_GROUPS; ++i) blk[i][0] = blk[i][1] = blk[i][2] = blk[i][3] = 0.0f;

    cp_async_wait_all();
    __syncthreads();
    load_half(1, kb, 1);
    if (valid_n) {
#pragma unroll
      for (int kt_sub = 0; kt_sub < 2; ++kt_sub) {
        const uint4 wv = sW[0][wn * 64 + kt_sub * 32 + lane];
        const uint32_t af[4] = {__byte_perm(wv.x, wv.y, 0x5410), __byte_perm(wv.x, wv.y, 0x7632),
                                __byte_perm(wv.z, wv.w, 0x5410), __byte_perm(wv.z, wv.w, 0x7632)};
#pragma unroll
        for (int i = 0; i < WARP_GROUPS; ++i) {
          const uint2 bv = sX[0][(kt_sub * kGroupsCTA + wm_g0 + i) * 32 + lane];
          mma_e4m3(blk[i], af, bv.x, bv.y);
        }
      }
    }

    cp_async_wait_all();
    __syncthreads();
    if (kb + 1 < kbs) load_half(0, kb + 1, 0);
    if (valid_n) {
#pragma unroll
      for (int kt_sub = 0; kt_sub < 2; ++kt_sub) {
        const uint4 wv = sW[1][wn * 64 + kt_sub * 32 + lane];
        const uint32_t af[4] = {__byte_perm(wv.x, wv.y, 0x5410), __byte_perm(wv.x, wv.y, 0x7632),
                                __byte_perm(wv.z, wv.w, 0x5410), __byte_perm(wv.z, wv.w, 0x7632)};
#pragma unroll
        for (int i = 0; i < WARP_GROUPS; ++i) {
          const uint2 bv = sX[1][(kt_sub * kGroupsCTA + wm_g0 + i) * 32 + lane];
          mma_e4m3(blk[i], af, bv.x, bv.y);
        }
      }
      const float lo = __ldg(s_lo + kb), hi = __ldg(s_hi + kb);
      const float* sk = sxa + size_t(kb) * stride + m0 + wm_g0 * 8 + c;
#pragma unroll
      for (int i = 0; i < WARP_GROUPS; ++i) {
        const float2 sa = __ldg(reinterpret_cast<const float2*>(sk + i * 8));
        acc[i][0] += blk[i][0] * (lo * sa.x);
        acc[i][1] += blk[i][1] * (lo * sa.y);
        acc[i][2] += blk[i][2] * (hi * sa.x);
        acc[i][3] += blk[i][3] * (hi * sa.y);
      }
    }
  }
  if (!valid_n) return;
  const int row_lo = rt * 16 + g, row_hi = row_lo + 8;
#pragma unroll
  for (int i = 0; i < WARP_GROUPS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int m = m0 + (wm_g0 + i) * 8 + c + (j & 1);
      const int col = j < 2 ? row_lo : row_hi;
      if (m >= rows) continue;
      if (out_f32) {
        static_cast<float*>(out)[size_t(m) * n + col] = acc[i][j];
      } else {
        static_cast<__nv_bfloat16*>(out)[size_t(m) * n + col] = __float2bfloat16(acc[i][j]);
      }
    }
  }
}

int w8a8_tile_rows(size_t workspace_bytes, int rows, int k, int n, int gran, int splits) {
  const size_t base = align256(2 * kWideRows * sizeof(float)) + align256(row_max_bytes(k, kWideRows));
  if (workspace_bytes <= base) return 0;
  const size_t avail = workspace_bytes - base;
  const size_t per_row = size_t(k) + size_t(k / 128) * sizeof(float) +
                         (splits > 1 ? size_t(splits) * n * sizeof(float) : 0);
  size_t fits = avail / per_row / gran * gran;
  const size_t want = size_t(rows + gran - 1) / gran * gran;
  if (fits > want) fits = want;
  // `fits` is capped at `want`, so single-pass calls check `partial` against
  // `rows` rather than padded `stride`.
  for (int tile = int(fits); tile >= gran; tile -= gran) {
    const int p_rows = tile < rows ? tile : rows;
    const size_t need = align256(size_t(k) * tile) + align256(size_t(k / 128) * tile * sizeof(float)) +
                        (splits > 1 ? align256(size_t(splits) * p_rows * n * sizeof(float)) : 0);
    if (need <= avail) return tile;
  }
  return 0;
}

__global__ void reduce_w8a8_kernel(const float* __restrict__ partial, void* __restrict__ out, int out_f32, int rows,
                                   int n, int splits) {
  const size_t total = size_t(rows) * n;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    float v = 0.0f;
    for (int s = 0; s < splits; ++s) v += partial[size_t(s) * total + i];
    if (out_f32) {
      static_cast<float*>(out)[i] = v;
    } else {
      static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16(v);
    }
  }
}

int32_t run_wide_w8a8(const void* x, const void* packed, const void* scale, void* out, int32_t out_f32, int32_t rows,
                      int32_t k, int32_t n, int tile, int gran, int kb_per_split, int splits, void* workspace,
                      void* stream) {
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  const size_t base = align256(2 * kWideRows * sizeof(float)) + align256(row_max_bytes(k, kWideRows));
  const uint4* wp = static_cast<const uint4*>(packed);
  const float* sc = static_cast<const float*>(scale);
  const size_t out_row = size_t(n) * (out_f32 ? 4 : 2);
  const int n_tiles = n / 16;
  const int kbs = k / 128;
  for (int first = 0; first < rows; first += tile) {
    const int m = rows - first < tile ? rows - first : tile;
    const bool use_cp64 = (gran == 128) && (m >= 256);
    const int pass_gran = use_cp64 ? 128 : 32;
    const int stride = (m + pass_gran - 1) / pass_gran * pass_gran;
    const int groups = stride / 8;
    const size_t xq_bytes = align256(size_t(k) * stride);
    const size_t sxa_bytes = align256(size_t(kbs) * stride * sizeof(float));
    uint2* xq = reinterpret_cast<uint2*>(ws + base);
    float* sxa = reinterpret_cast<float*>(ws + base + xq_bytes);
    float* partial = splits > 1 ? reinterpret_cast<float*>(ws + base + xq_bytes + sxa_bytes) : nullptr;
    const __nv_bfloat16* xm = static_cast<const __nv_bfloat16*>(x) + size_t(first) * k;
    void* om = static_cast<uint8_t*>(out) + size_t(first) * out_row;
    pack_x_e4m3_kernel<<<dim3(kbs, groups), 32, 0, s>>>(xm, xq, sxa, m, k, groups, stride);
    if (use_cp64) {
      const dim3 grid(stride / 128, (n_tiles + 3) / 4);
      cpasync64_w8a8_2d_kernel<4, 2, 8><<<grid, 256, 0, s>>>(
          wp, sc, xq, sxa, om, out_f32, m, n, k, groups, stride);
    } else if (n <= 1024) {
      if (splits > 1) {
        const dim3 grid(stride / 32, n_tiles, splits);
        regpipe_w8a8_2d_kernel<1, 4, true, true><<<grid, 32, 0, s>>>(
            wp, sc, xq, sxa, om, partial, out_f32, m, n, k, groups, stride, kb_per_split);
      } else {
        const dim3 grid(stride / 32, (n_tiles + 1) / 2);
        regpipe_w8a8_2d_kernel<2, 4, false, false><<<grid, 64, 0, s>>>(
            wp, sc, xq, sxa, om, nullptr, out_f32, m, n, k, groups, stride, kbs);
      }
    } else if (n <= 2048) {
      const dim3 grid(stride / 32, (n_tiles + 1) / 2, splits);
      if (splits > 1) {
        regpipe_w8a8_2d_kernel<2, 4, true><<<grid, 64, 0, s>>>(
            wp, sc, xq, sxa, om, partial, out_f32, m, n, k, groups, stride, kb_per_split);
      } else {
        regpipe_w8a8_2d_kernel<2, 4, false><<<grid, 64, 0, s>>>(
            wp, sc, xq, sxa, om, nullptr, out_f32, m, n, k, groups, stride, kbs);
      }
    } else {
      const dim3 grid(stride / 32, (n_tiles + 3) / 4, splits);
      if (splits > 1) {
        regpipe_w8a8_2d_kernel<4, 4, true><<<grid, 128, 0, s>>>(
            wp, sc, xq, sxa, om, partial, out_f32, m, n, k, groups, stride, kb_per_split);
      } else {
        regpipe_w8a8_2d_kernel<4, 4, false><<<grid, 128, 0, s>>>(
            wp, sc, xq, sxa, om, nullptr, out_f32, m, n, k, groups, stride, kbs);
      }
    }
    if (splits > 1) {
      const size_t total = size_t(m) * n;
      if ((reinterpret_cast<uintptr_t>(om) & 15u) == 0 && (total & 7u) == 0) {
        const size_t items = out_f32 ? (total >> 2) : (total >> 3);
        const int blocks = int((items + 255) / 256 < 4096 ? (items + 255) / 256 : 4096);
        reduce_w8a16_vec8_kernel<<<blocks, 256, 0, s>>>(partial, om, out_f32, total, splits);
      } else {
        const int blocks = int((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
        reduce_w8a8_kernel<<<blocks, 256, 0, s>>>(partial, om, out_f32, m, n, splits);
      }
    }
  }
  return cudaGetLastError();
}

// Preserved workspace sizing contract for offline memory admission checks.
size_t wide_bytes(int rows, int k, int n, bool w8a8) {
  const int m = rows < kWideRows ? rows : kWideRows;
  int kb_per_split, splits;
  split_plan(n, k, &kb_per_split, &splits);
  return align256(2 * kWideRows * sizeof(float)) + align256(row_max_bytes(k, kWideRows)) +
         align256(size_t(k) * kWideRows * 2) +
         (w8a8 ? align256(size_t(k / 128) * kWideRows * sizeof(float)) : 0) +
         (splits > 1 ? align256(size_t(splits) * m * n * sizeof(float)) : 0);
}

constexpr int kModeW8a16 = 0, kModeWide = 1, kModeW8a8 = 2;

int32_t run_w8a8(const void* x, const void* packed, const void* scale, void* out, int32_t out_f32, int32_t rows,
                 int32_t k, int32_t n, void* workspace, size_t workspace_bytes, void* stream) {
  if (rows < 1 || n < 16 || n % 16 || k < 128 || k % 128) return cudaErrorInvalidValue;
  if (workspace_bytes < wide_bytes(rows, k, n, true)) return cudaErrorInvalidValue;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (rows <= kW8a16Rows) {
    return launch_w8a16_bf16(x, packed, scale, out, out_f32, rows, k, n, workspace, workspace_bytes, s);
  }
  if (rows > kMaxRows) {
    int wide_kb_per_split, wide_splits;
    w8a8_wide_split_plan(rows, n, k, &wide_kb_per_split, &wide_splits);
    int gran = (rows >= 256 && n >= 1024 && wide_splits == 1) ? 128 : 32;
    int tile = w8a8_tile_rows(workspace_bytes, rows, k, n, gran, wide_splits);
    if (tile < 256 && gran != 32) {
      gran = 32;
      tile = w8a8_tile_rows(workspace_bytes, rows, k, n, gran, wide_splits);
    }
    if (tile >= gran) {
      return run_wide_w8a8(x, packed, scale, out, out_f32, rows, k, n, tile, gran, wide_kb_per_split, wide_splits,
                           workspace, stream);
    }
  }
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  uint8_t* fragments = ws + align256(2 * kWideRows * sizeof(float)) + align256(row_max_bytes(k, kWideRows));
  uint2* xq = reinterpret_cast<uint2*>(fragments);
  float* sxa = reinterpret_cast<float*>(fragments + align256(size_t(k) * kWideRows * 2));
  float* partial = reinterpret_cast<float*>(fragments + align256(size_t(k) * kWideRows * 2) +
                                            align256(size_t(k / 128) * kWideRows * sizeof(float)));
  int kb_per_split, splits;
  split_plan(n, k, &kb_per_split, &splits);
  const size_t out_row = size_t(n) * (out_f32 ? 4 : 2);
  const int warps = (n / 16) * splits;
  const dim3 grid((warps + kWarps - 1) / kWarps), block(kWarps * 32);
  const uint4* wp = static_cast<const uint4*>(packed);
  const float* sc = static_cast<const float*>(scale);
  for (int first = 0; first < rows; first += kWideRows) {
    const int m = rows - first < kWideRows ? rows - first : kWideRows;
    const __nv_bfloat16* xm = static_cast<const __nv_bfloat16*>(x) + size_t(first) * k;
    void* om = static_cast<uint8_t*>(out) + size_t(first) * out_row;
    if (m <= kW8a16Rows) {
      const int32_t status =
          launch_w8a16_bf16(xm, packed, scale, om, out_f32, m, k, n, workspace, workspace_bytes, s);
      if (status != 0) return status;
      continue;
    }
    const int groups = m <= 16 ? 2 : m <= 32 ? 4 : m <= 64 ? 8 : 16;
    pack_x_e4m3_kernel<<<dim3(k / 128, groups), 32, 0, s>>>(xm, xq, sxa, m, k, groups, kWideRows);
    switch (groups) {
      case 2: gemv_w8a8_kernel<2><<<grid, block, 0, s>>>(wp, sc, xq, sxa, om, partial, out_f32, m, n, k, kb_per_split, splits, kWideRows); break;
      case 4: gemv_w8a8_kernel<4><<<grid, block, 0, s>>>(wp, sc, xq, sxa, om, partial, out_f32, m, n, k, kb_per_split, splits, kWideRows); break;
      case 8: gemv_w8a8_kernel<8><<<grid, block, 0, s>>>(wp, sc, xq, sxa, om, partial, out_f32, m, n, k, kb_per_split, splits, kWideRows); break;
      default: gemv_w8a8_kernel<16><<<grid, block, 0, s>>>(wp, sc, xq, sxa, om, partial, out_f32, m, n, k, kb_per_split, splits, kWideRows); break;
    }
    if (splits > 1) {
      const size_t total = size_t(m) * n;
      const int blocks = int((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
      reduce_w8a8_kernel<<<blocks, 256, 0, s>>>(partial, om, out_f32, m, n, splits);
    }
  }
  return cudaGetLastError();
}

}  // namespace

// Packs a BF16 [n, k] weight (n % 16 == 0, k % 128 == 0) into `packed`
// (n * k bytes, A-fragment order) and `scale` ([n, k / 128] FP32) under
// scale `rule` (0 amax / 448, 1 power of two, 2 the better per block).
extern "C" int32_t cuteafd_fp8_w8a16_pack(const void* w, void* packed, void* scale, int32_t n, int32_t k,
                                          int32_t rule, void* stream) {
  if (n < 16 || n % 16 || k < 128 || k % 128 || rule < 0 || rule > 2) return cudaErrorInvalidValue;
  pack_kernel<<<dim3(k / 128, n / 16), 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(w), static_cast<uint8_t*>(packed), static_cast<float*>(scale), n, k, rule);
  return cudaGetLastError();
}

// Scratch bytes cuteafd_fp8_w8a16_linear needs for these shapes.
extern "C" size_t cuteafd_fp8_w8a16_workspace(int32_t rows, int32_t k, int32_t n) {
  if (n < 16 || k < 128) return 0;
  const int chunk = rows < kMaxRows ? rows : kMaxRows;
  int kb_per_split, splits;
  split_plan(n, k, &kb_per_split, &splits);
  return align256(2 * kMaxRows * sizeof(float)) + align256(row_max_bytes(k, kMaxRows)) +
         align256(size_t(k) * kMaxRows * 2) +
         (splits > 1 ? align256(size_t(splits) * chunk * n * sizeof(float)) : 0);
}

// out [rows, n] (BF16, or FP32 with out_f32) = x [rows, k] BF16 @ W^T for a
// packed weight; `workspace` holds cuteafd_fp8_w8a16_workspace bytes.
extern "C" int32_t cuteafd_fp8_w8a16_linear(const void* x, const void* packed, const void* scale, void* out,
                                            int32_t out_f32, int32_t rows, int32_t k, int32_t n, void* workspace,
                                            size_t workspace_bytes, void* stream) {
  if (rows < 1 || n < 16 || n % 16 || k < 128 || k % 128) return cudaErrorInvalidValue;
  if (workspace_bytes < cuteafd_fp8_w8a16_workspace(rows, k, n)) return cudaErrorInvalidValue;
  return launch_w8a16_bf16(x, packed, scale, out, out_f32, rows, k, n, workspace, workspace_bytes,
                           static_cast<cudaStream_t>(stream));
}

// Scratch bytes cuteafd_fp8_linear needs in `mode`: 0 W8A16, 1 wide (bit-
// identical to mode 0), 2 W8A8 (mode 0 up to 8 rows, E4M3 activations past 8).
extern "C" size_t cuteafd_fp8_linear_workspace(int32_t rows, int32_t k, int32_t n, int32_t mode) {
  if (n < 16 || k < 128) return 0;
  switch (mode) {
    case kModeW8a16: return cuteafd_fp8_w8a16_workspace(rows, k, n);
    case kModeWide: return wide_bytes(rows, k, n, false);
    case kModeW8a8: return wide_bytes(rows, k, n, true);
    default: return 0;
  }
}

// cuteafd_fp8_w8a16_linear in `mode` (see cuteafd_fp8_linear_workspace).
extern "C" int32_t cuteafd_fp8_linear(const void* x, const void* packed, const void* scale, void* out, int32_t out_f32,
                                      int32_t rows, int32_t k, int32_t n, int32_t mode, void* workspace,
                                      size_t workspace_bytes, void* stream) {
  switch (mode) {
    case kModeW8a16:
      return cuteafd_fp8_w8a16_linear(x, packed, scale, out, out_f32, rows, k, n, workspace, workspace_bytes, stream);
    case kModeWide:
      if (rows < 1 || n < 16 || n % 16 || k < 128 || k % 128) return cudaErrorInvalidValue;
      if (workspace_bytes < wide_bytes(rows, k, n, false)) return cudaErrorInvalidValue;
      return launch_w8a16_bf16(x, packed, scale, out, out_f32, rows, k, n, workspace, workspace_bytes,
                               static_cast<cudaStream_t>(stream));
    case kModeW8a8:
      return run_w8a8(x, packed, scale, out, out_f32, rows, k, n, workspace, workspace_bytes, stream);
    default: return cudaErrorInvalidValue;
  }
}
