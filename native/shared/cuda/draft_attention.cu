#include "draft_attention.cuh"
#include "draft_kv.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>
#include <algorithm>
#include <limits.h>
#include <stdint.h>
#include <string.h>

namespace cuteafd::draft_attention {
namespace {
using bf16 = __nv_bfloat16;
constexpr int tile_keys = 32;
constexpr int threads = 128;
constexpr int scalar_keys = 128;
constexpr int scalar_queries = 16;
constexpr int scalar_context = 1024;
// Minimum 32-key tiles per split-K partition (256 keys/partition), independent
// of batch size (`sequences`) so per-sequence reduction order stays bitwise
// batch-invariant while eliminating excessive split-K scratch traffic and
// allowing direct single-pass output write for ctx <= 240.
constexpr int min_tiles_per_partition = 8;

int sm_count() {
  // Cache per calling thread and device, not one card's SM count globally.
  static thread_local int cached_device = -1, cached_count = 0;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return 0;
  if (device != cached_device) {
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
      return 0;
    cached_device = device;
    cached_count = count;
  }
  return cached_count;
}

// Preserved admission capacity formula (must match offline Rust admission).
int partition_capacity(int kv_heads, int slices, int max_keys, int sms) {
  const int tiles = (max_keys + tile_keys - 1) / tile_keys;
  return std::min(tiles, (2 * sms + kv_heads * slices - 1) / (kv_heads * slices));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t out;
  memcpy(&out, &v, 4);
  return out;
}

// Register-resident inline-PTX FlashAttention kernel:
// 4 warps (2 along Q x 2 along D) cover 32 queries x `dim` (64 or 128) over
// 32-key tiles with zero SMEM score/probability/rescale round-trips and 2
// barriers per tile. When `direct_out` is true (`partitions == 1`), writes
// normalized BF16 directly to `out` and skips `merge_kernel`.
template <int dim, RingFormat format, bool paged, bool direct_out>
__global__ void __launch_bounds__(threads) partial_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k_block, const bf16* __restrict__ v_block,
    const bf16* __restrict__ k_ring, const bf16* __restrict__ v_ring, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ lengths, const int32_t* __restrict__ ends, const int32_t* __restrict__ pages,
    int table_width, const bf16* __restrict__ sinks, bf16* __restrict__ out,
    float* __restrict__ partial_o, float* __restrict__ partial_ml, int heads, int kv_heads,
    int block_rows, int ring, int slices, int partitions, int max_partitions,
    int max_keys, int window, bool causal, float scale) {
  constexpr int vecs = dim / 8;       // 16 for dim=128, 8 for dim=64
  constexpr int half_d = dim / 2;     // 64 for dim=128, 32 for dim=64
  constexpr int d_tiles = half_d / 8; // 8 for dim=128, 4 for dim=64

  const int partition = blockIdx.x;
  const int kvh = blockIdx.y / slices;
  const int slice = blockIdx.y % slices;
  const int sequence = blockIdx.z;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int warp_q = warp >> 1; // 0..1 (16 queries each)
  const int warp_d = warp & 1;  // 0..1 (dim/2 each)
  const int g = lane >> 2;      // 0..7
  const int c = (lane & 3) * 2; // 0, 2, 4, 6

  const int group = heads / kv_heads;
  const int queries = group * block_rows;
  const int ctx = lengths[sequence];
  const int end = ends[sequence];
  const int slot = slots[sequence];
  if constexpr (format == RingFormat::I8) {
    if (queries <= scalar_queries && ctx <= scalar_context) return;
  }

  // Partition each sequence solely from its own key length and device capacity,
  // independent of batch size and sibling lengths, for bitwise batch invariance.
  const int total = min(ctx + block_rows, max_keys);
  const int seq_tiles = (total + tile_keys - 1) / tile_keys;
  const int min_wanted = (seq_tiles + min_tiles_per_partition - 1) / min_tiles_per_partition;
  const int seq_wanted = min(min_wanted, max_partitions);
  const int seq_tpp = seq_wanted > 0 ? (seq_tiles + seq_wanted - 1) / seq_wanted : 1;
  const int first = partition * seq_tpp * tile_keys;
  const int last = min(total, first + seq_tpp * tile_keys);

  const uint64_t base = (((uint64_t(sequence) * kv_heads + kvh) * slices + slice)
      * partitions + partition) * queries_per_slice;

  if (!direct_out && first >= last) {
    const int local = t >> 2;
    if ((t & 3) == 0) {
      partial_ml[(base + local) * 2] = -CUDART_INF_F;
      partial_ml[(base + local) * 2 + 1] = 0.0f;
    }
    for (int i = t; i < queries_per_slice * dim; i += threads) partial_o[base * dim + i] = 0.0f;
    return;
  }

  __shared__ uint4 sQ[queries_per_slice][vecs];
  __shared__ uint4 sK[tile_keys][vecs];
  __shared__ uint4 sV[tile_keys][vecs];

  // Cooperative vectorized load of Q slice [32, dim] into XOR-swizzled SMEM.
  for (int i = t; i < queries_per_slice * vecs; i += threads) {
    const int qi_local = i / vecs;
    const int col16 = i % vecs;
    const int qi = slice * queries_per_slice + qi_local;
    uint4 q4 = make_uint4(0, 0, 0, 0);
    if (qi < queries) {
      const int row = qi / group;
      const int head = kvh * group + qi % group;
      const bf16* qp = q + ((uint64_t(sequence) * block_rows + row) * heads + head) * dim + col16 * 8;
      q4 = *reinterpret_cast<const uint4*>(qp);
    }
    sQ[qi_local][col16 ^ (qi_local & 7)] = q4;
  }

  float o_acc[d_tiles][4];
#pragma unroll
  for (int d = 0; d < d_tiles; ++d) {
    o_acc[d][0] = o_acc[d][1] = o_acc[d][2] = o_acc[d][3] = 0.0f;
  }
  float m_lo = -CUDART_INF_F, l_lo = 0.0f;
  float m_hi = -CUDART_INF_F, l_hi = 0.0f;

  const int row_lo_local = warp_q * 16 + g;
  const int row_hi_local = row_lo_local + 8;
  const int q_lo = slice * queries_per_slice + row_lo_local;
  const int q_hi = slice * queries_per_slice + row_hi_local;
  const int row_lo_blk = min(q_lo / group, block_rows - 1);
  const int row_hi_blk = min(q_hi / group, block_rows - 1);
  const int lowest_lo = window > 0 ? end + row_lo_blk - window + 1 : INT32_MIN;
  const int lowest_hi = window > 0 ? end + row_hi_blk - window + 1 : INT32_MIN;

  const int q_ldm_row = warp_q * 16 + (((lane >> 3) & 1) * 8) + (lane & 7);
  const int q_ldm_cbit = lane >> 4;
  const int k_ldm_sub = (lane >> 4) * 8 + (lane & 7);
  const int k_ldm_cbit = (lane >> 3) & 1;
  const int v_ldm_ksub = (((lane >> 3) & 1) * 8) + (lane & 7);
  const int v_ldm_cbit = lane >> 4;

  for (int tile = first; tile < last; tile += tile_keys) {
    // Load K and V for this 32-key tile into XOR-swizzled SMEM.
    for (int i = t; i < tile_keys * vecs; i += threads) {
      const int key = i / vecs;
      const int col16 = i % vecs;
      const int d = col16 * 8;
      const int j = tile + key;
      uint4 k4 = make_uint4(0, 0, 0, 0), v4 = make_uint4(0, 0, 0, 0);
      if (j < last) {
        const bf16 *kp = nullptr, *vp = nullptr;
        if (j < ctx) {
          const int position = end - ctx + j;
          const uint64_t row = paged
              ? uint64_t(pages[uint64_t(sequence) * table_width + position / 64]) * 64 + position % 64
              : uint64_t(slot) * ring + position % ring;
          if constexpr (format == RingFormat::I8) {
            k4 = draft_kv::load8_int<dim, 8>(k_ring, row, kvh, kv_heads, d);
            v4 = draft_kv::load8_int<dim, 8>(v_ring, row, kvh, kv_heads, d);
          } else if constexpr (format == RingFormat::Fp8) {
            k4 = draft_kv::load8<dim>(k_ring, row, kvh, kv_heads, d);
            v4 = draft_kv::load8<dim>(v_ring, row, kvh, kv_heads, d);
          } else {
            const uint64_t at = (row * kv_heads + kvh) * dim + d;
            kp = k_ring + at;
            vp = v_ring + at;
          }
        } else {
          const uint64_t at = ((uint64_t(sequence) * block_rows + j - ctx) * kv_heads + kvh) * dim + d;
          kp = k_block + at;
          vp = v_block + at;
        }
        if (format == RingFormat::Bf16 || j >= ctx) {
          k4 = *reinterpret_cast<const uint4*>(kp);
          v4 = *reinterpret_cast<const uint4*>(vp);
        }
      }
      const int sw = col16 ^ (key & 7);
      sK[key][sw] = k4;
      sV[key][sw] = v4;
    }
    __syncthreads();

    // Score tile S = Q[16, dim] @ K[32, dim]^T -> [16, 32] in registers.
    float score[4][4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      score[kt][0] = score[kt][1] = score[kt][2] = score[kt][3] = 0.0f;
    }
#pragma unroll
    for (int k16 = 0; k16 < dim / 16; ++k16) {
      uint32_t qa[4];
      const int qc = k16 * 2 + q_ldm_cbit;
      ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], &sQ[q_ldm_row][qc ^ (q_ldm_row & 7)]);
      const int kc = k16 * 2 + k_ldm_cbit;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int km = pair * 16 + k_ldm_sub;
        uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
        ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, &sK[km][kc ^ (km & 7)]);
        mma_bf16(score[2 * pair], qa, kb0_0, kb1_0);
        mma_bf16(score[2 * pair + 1], qa, kb0_1, kb1_1);
      }
    }

    // Mask + online softmax + in-register O rescale + BF16 P packing.
    float tm_lo = -CUDART_INF_F, tm_hi = -CUDART_INF_F;
    auto mask_logit = [&](float s_val, int q_idx, int k_pos, int lowest) -> float {
      const bool visible = q_idx < queries && k_pos < last &&
          (k_pos < ctx ? (end - ctx + k_pos >= lowest) : (!causal || (k_pos - ctx <= q_idx / group)));
      return visible ? s_val * scale : -CUDART_INF_F;
    };
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int pos0 = tile + kt * 8 + c;
      const int pos1 = pos0 + 1;
      score[kt][0] = mask_logit(score[kt][0], q_lo, pos0, lowest_lo);
      score[kt][1] = mask_logit(score[kt][1], q_lo, pos1, lowest_lo);
      score[kt][2] = mask_logit(score[kt][2], q_hi, pos0, lowest_hi);
      score[kt][3] = mask_logit(score[kt][3], q_hi, pos1, lowest_hi);
      tm_lo = fmaxf(tm_lo, fmaxf(score[kt][0], score[kt][1]));
      tm_hi = fmaxf(tm_hi, fmaxf(score[kt][2], score[kt][3]));
    }
    tm_lo = fmaxf(tm_lo, __shfl_xor_sync(0xffffffffu, tm_lo, 1));
    tm_lo = fmaxf(tm_lo, __shfl_xor_sync(0xffffffffu, tm_lo, 2));
    tm_hi = fmaxf(tm_hi, __shfl_xor_sync(0xffffffffu, tm_hi, 1));
    tm_hi = fmaxf(tm_hi, __shfl_xor_sync(0xffffffffu, tm_hi, 2));

    const float next_m_lo = fmaxf(m_lo, tm_lo);
    const float next_m_hi = fmaxf(m_hi, tm_hi);
    const float factor_lo = next_m_lo == -CUDART_INF_F ? 1.0f : expf(m_lo - next_m_lo);
    const float factor_hi = next_m_hi == -CUDART_INF_F ? 1.0f : expf(m_hi - next_m_hi);

#pragma unroll
    for (int d = 0; d < d_tiles; ++d) {
      o_acc[d][0] *= factor_lo;
      o_acc[d][1] *= factor_lo;
      o_acc[d][2] *= factor_hi;
      o_acc[d][3] *= factor_hi;
    }

    uint32_t pa[2][4];
    float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int kt0 = 2 * kp;
      const int kt1 = kt0 + 1;
      const float p00 = next_m_lo == -CUDART_INF_F ? 0.0f : expf(score[kt0][0] - next_m_lo);
      const float p01 = next_m_lo == -CUDART_INF_F ? 0.0f : expf(score[kt0][1] - next_m_lo);
      const float p02 = next_m_hi == -CUDART_INF_F ? 0.0f : expf(score[kt0][2] - next_m_hi);
      const float p03 = next_m_hi == -CUDART_INF_F ? 0.0f : expf(score[kt0][3] - next_m_hi);
      const float p10 = next_m_lo == -CUDART_INF_F ? 0.0f : expf(score[kt1][0] - next_m_lo);
      const float p11 = next_m_lo == -CUDART_INF_F ? 0.0f : expf(score[kt1][1] - next_m_lo);
      const float p12 = next_m_hi == -CUDART_INF_F ? 0.0f : expf(score[kt1][2] - next_m_hi);
      const float p13 = next_m_hi == -CUDART_INF_F ? 0.0f : expf(score[kt1][3] - next_m_hi);
      sum_lo += p00 + p01 + p10 + p11;
      sum_hi += p02 + p03 + p12 + p13;
      pa[kp][0] = pack_bf16x2(p00, p01);
      pa[kp][1] = pack_bf16x2(p02, p03);
      pa[kp][2] = pack_bf16x2(p10, p11);
      pa[kp][3] = pack_bf16x2(p12, p13);
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
    l_lo = l_lo * factor_lo + sum_lo;
    l_hi = l_hi * factor_hi + sum_hi;
    m_lo = next_m_lo;
    m_hi = next_m_hi;

    // Accumulate O += P[16, 32] @ V[32, dim/2] directly from registers.
    const int d_base_col16 = warp_d * (vecs / 2);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int vk = kp * 16 + v_ldm_ksub;
#pragma unroll
      for (int dp = 0; dp < d_tiles / 2; ++dp) {
        const int vc = d_base_col16 + dp * 2 + v_ldm_cbit;
        uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
        ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &sV[vk][vc ^ (vk & 7)]);
        mma_bf16(o_acc[2 * dp], pa[kp], vb0_0, vb1_0);
        mma_bf16(o_acc[2 * dp + 1], pa[kp], vb0_1, vb1_1);
      }
    }
    if (tile + tile_keys < last) {
      __syncthreads();
    }
  }

  const int d_base = warp_d * half_d;
  if constexpr (direct_out) {
    auto write_direct = [&](int q_idx, float m_v, float l_v, int elem_off) {
      if (q_idx >= queries) return;
      const int row = q_idx / group;
      const int head = kvh * group + q_idx % group;
      float scale_o = 1.0f;
      float denom = l_v;
      if (sinks != nullptr) {
        const float sink = __bfloat162float(sinks[head]);
        const float m_fin = fmaxf(m_v, sink);
        scale_o = m_v == -CUDART_INF_F ? 0.0f : expf(m_v - m_fin);
        denom = l_v * scale_o + expf(sink - m_fin);
      }
      bf16* dst = out + ((uint64_t(sequence) * block_rows + row) * heads + head) * dim + d_base;
#pragma unroll
      for (int d = 0; d < d_tiles; ++d) {
        const float v0 = sinks != nullptr ? (o_acc[d][elem_off] * scale_o) : o_acc[d][elem_off];
        const float v1 = sinks != nullptr ? (o_acc[d][elem_off + 1] * scale_o) : o_acc[d][elem_off + 1];
        const __nv_bfloat162 pair = __floats2bfloat162_rn(v0 / denom, v1 / denom);
        *reinterpret_cast<__nv_bfloat162*>(dst + d * 8 + c) = pair;
      }
    };
    write_direct(q_lo, m_lo, l_lo, 0);
    write_direct(q_hi, m_hi, l_hi, 2);
  } else {
    float* dst_lo = partial_o + (base + row_lo_local) * dim + d_base;
    float* dst_hi = partial_o + (base + row_hi_local) * dim + d_base;
#pragma unroll
    for (int d = 0; d < d_tiles; ++d) {
      *reinterpret_cast<float2*>(dst_lo + d * 8 + c) = make_float2(o_acc[d][0], o_acc[d][1]);
      *reinterpret_cast<float2*>(dst_hi + d * 8 + c) = make_float2(o_acc[d][2], o_acc[d][3]);
    }
    if (warp_d == 0 && (lane & 3) == 0) {
      partial_ml[(base + row_lo_local) * 2] = m_lo;
      partial_ml[(base + row_lo_local) * 2 + 1] = l_lo;
      partial_ml[(base + row_hi_local) * 2] = m_hi;
      partial_ml[(base + row_hi_local) * 2 + 1] = l_hi;
    }
  }
}

// The original warp-per-query scalar arithmetic wins on skinny, short-context
// shapes. Keep its 128-key chunks, FP32 probabilities and reduction order.
template <int dim, bool windowed, bool has_sink, RingFormat format, bool paged>
__global__ void scalar_partial_kernel(const bf16* q, const bf16* k_block, const bf16* v_block,
    const bf16* k_ring, const bf16* v_ring, const int32_t* slots, const int32_t* lengths,
    const int32_t* ends, const int32_t* pages, int table_width, float* partial_o, float* partial_ml, int heads, int kv_heads,
    int block_rows, int ring, int chunks, int max_keys, int window, bool causal, float scale) {
  const int chunk = blockIdx.x, kvh = blockIdx.y, sequence = blockIdx.z;
  const int group = heads / kv_heads, query = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = query / group, head = kvh * group + query % group;
  const int ctx = lengths[sequence], end = ends[sequence], slot = slots[sequence];
  if constexpr (format == RingFormat::I8) {
    if (ctx > scalar_context) return;
  }
  constexpr bool original_layout = dim == 64 && !windowed && !has_sink;
  constexpr int partial_rows = original_layout ? queries_per_slice : scalar_queries;
  const int total = original_layout ? ctx + block_rows : min(ctx + block_rows, max_keys);
  const int first = chunk * scalar_keys, last = min(total, first + scalar_keys);
  const uint64_t base = ((uint64_t(sequence) * kv_heads + kvh) * chunks + chunk) * partial_rows + query;
  __shared__ float qs[partial_rows][dim];
  __shared__ __nv_bfloat162 ks[tile_keys][dim / 2 + 1];
  __shared__ __nv_bfloat162 vs[tile_keys][dim / 2];
  const bf16* q_row = q + ((uint64_t(sequence) * block_rows + row) * heads + head) * dim;
#pragma unroll
  for (int d = lane; d < dim; d += 32) qs[query][d] = __bfloat162float(q_row[d]);
  float m = -CUDART_INF_F, l = 0, acc[dim / 64] = {};
  float acc_pair[dim / 64] = {};
  const int lowest = windowed ? end + row - window + 1 : INT32_MIN;
  for (int tile = first; tile < last; tile += tile_keys) {
    const int n = min(tile_keys, last - tile);
    __syncthreads();
    for (int i = threadIdx.x; i < tile_keys * (dim / 8); i += blockDim.x) {
      const int key = i / (dim / 8), d = i % (dim / 8) * 8;
      uint4 k4 = make_uint4(0, 0, 0, 0), v4 = make_uint4(0, 0, 0, 0);
      if (key < n) {
        const int j = tile + key;
        const bf16 *kp, *vp;
        if (j < ctx) {
          const int position = end - ctx + j;
          const uint64_t row = paged
              ? uint64_t(pages[uint64_t(sequence) * table_width + position / 64]) * 64 + position % 64
              : uint64_t(slot) * ring + position % ring;
          if constexpr (format == RingFormat::I8) {
            k4 = draft_kv::load8_int<dim, 8>(k_ring, row, kvh, kv_heads, d);
            v4 = draft_kv::load8_int<dim, 8>(v_ring, row, kvh, kv_heads, d);
          } else if constexpr (format == RingFormat::Fp8) {
            k4 = draft_kv::load8<dim>(k_ring, row, kvh, kv_heads, d);
            v4 = draft_kv::load8<dim>(v_ring, row, kvh, kv_heads, d);
          } else {
            const uint64_t at = (row * kv_heads + kvh) * dim + d;
            kp = k_ring + at; vp = v_ring + at;
          }
        } else {
          const uint64_t at = ((uint64_t(sequence) * block_rows + j - ctx) * kv_heads + kvh) * dim + d;
          kp = k_block + at; vp = v_block + at;
        }
        if (format == RingFormat::Bf16 || j >= ctx) {
          k4 = *reinterpret_cast<const uint4*>(kp);
          v4 = *reinterpret_cast<const uint4*>(vp);
        }
      }
      const auto* k2 = reinterpret_cast<const __nv_bfloat162*>(&k4);
#pragma unroll
      for (int e = 0; e < 4; ++e) ks[key][d / 2 + e] = k2[e];
      *reinterpret_cast<uint4*>(&vs[key][d / 2]) = v4;
    }
    __syncthreads();
    float dot = 0;
#pragma unroll 8
    for (int d = 0; d < dim / 2; ++d) {
      const float2 b = __bfloat1622float2(ks[lane][d]);
      dot = fmaf(qs[query][2 * d], b.x, dot);
      dot = fmaf(qs[query][2 * d + 1], b.y, dot);
    }
    const int j = tile + lane;
    const bool visible = lane < n && (j < ctx || !causal || j - ctx <= row)
        && (!windowed || j >= ctx || end - ctx + j >= lowest);
    const float score = visible ? dot * scale : -CUDART_INF_F;
    float tile_max = score;
    for (int o = 16; o; o >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o));
    const float next_m = fmaxf(m, tile_max);
    const float factor = next_m == -CUDART_INF_F ? 1.0f : expf(m - next_m);
    const float p = next_m == -CUDART_INF_F ? 0.0f : expf(score - next_m);
    float tile_sum = p;
    for (int o = 16; o; o >>= 1) tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, o);
    l = l * factor + tile_sum;
    m = next_m;
#pragma unroll
    for (int d = 0; d < dim / 64; ++d) { acc[d] *= factor; acc_pair[d] *= factor; }
    for (int key = 0; key < n; ++key) {
      const float pk = __shfl_sync(0xffffffffu, p, key);
#pragma unroll
      for (int d = 0; d < dim / 64; ++d) {
        const float2 v = __bfloat1622float2(vs[key][lane + 32 * d]);
        acc[d] = fmaf(pk, v.x, acc[d]);
        acc_pair[d] = fmaf(pk, v.y, acc_pair[d]);
      }
    }
  }
  if (lane == 0) { partial_ml[base * 2] = m; partial_ml[base * 2 + 1] = l; }
#pragma unroll
  for (int d = 0; d < dim / 64; ++d) {
    partial_o[base * dim + 2 * lane + 64 * d] = acc[d];
    partial_o[base * dim + 2 * lane + 64 * d + 1] = acc_pair[d];
  }
}

template <int dim, int query_rows = queries_per_slice, bool has_sink = true, bool sliced = true, bool filter_context = false>
__global__ void merge_kernel(const float* partial_o, const float* partial_ml, const bf16* sinks,
    bf16* out, int heads, int kv_heads, int block_rows, int slices, int partitions,
    const int32_t* lengths = nullptr) {
  const int query = blockIdx.x, kvh = blockIdx.y, sequence = blockIdx.z, d = threadIdx.x;
  const int group = heads / kv_heads, row = query / group, head = kvh * group + query % group;
  if constexpr (filter_context) {
    // Scalar and tensor launches reuse scratch, in stream order. Each merge
    // publishes only the rows its corresponding partial kernel computed.
    const bool short_sequence = group * block_rows <= scalar_queries && lengths[sequence] <= scalar_context;
    if (short_sequence == sliced) return;
  }
  const int slice = sliced ? query / query_rows : 0, local = sliced ? query % query_rows : query;
  const uint64_t base = sliced
      ? ((uint64_t(sequence) * kv_heads + kvh) * slices + slice) * partitions
      : (uint64_t(sequence) * kv_heads + kvh) * partitions;
  const float sink = has_sink && sinks ? __bfloat162float(sinks[head]) : -CUDART_INF_F;
  float m = sink;
  for (int p = 0; p < partitions; ++p)
    m = fmaxf(m, partial_ml[((base + p) * query_rows + local) * 2]);
  float l = has_sink && sinks ? expf(sink - m) : 0, value = 0;
  for (int p = 0; p < partitions; ++p) {
    const uint64_t at = (base + p) * query_rows + local;
    const float pm = partial_ml[at * 2];
    if (pm == -CUDART_INF_F) continue;
    const float factor = expf(pm - m);
    l += partial_ml[at * 2 + 1] * factor;
    value += partial_o[at * dim + d] * factor;
  }
  out[((uint64_t(sequence) * block_rows + row) * heads + head) * dim + d] = __float2bfloat16(value / l);
}

template <int dim, RingFormat format, bool paged>
int dispatch_wmma(const void* q, const void* k_block, const void* v_block, const void* k_ring,
    const void* v_ring, const void* slots, const void* lengths, const void* ends, const void* sinks,
    void* out, void* scratch, int sequences, int block_rows, int heads, int kv_heads, int ring,
    int max_keys, int window, bool causal, int admitted_slices, int sms, float scale, cudaStream_t stream,
    const int32_t* pages, int table_width) {
  const int queries = heads / kv_heads * block_rows;
  const int active_slices = (queries + queries_per_slice - 1) / queries_per_slice;
  // Bound max_partitions against the admitted slice count so `active_slices * partitions`
  // never exceeds the workspace admitted by `workspace()`.
  const int max_partitions = (2 * sms + kv_heads * admitted_slices - 1) / (kv_heads * admitted_slices);
  const int tiles = (max_keys + tile_keys - 1) / tile_keys;
  const int min_wanted = (tiles + min_tiles_per_partition - 1) / min_tiles_per_partition;
  const int partitions = std::max(1, std::min(min_wanted, max_partitions));

  if (partitions == 1) {
    partial_kernel<dim, format, paged, true><<<dim3(1, kv_heads * active_slices, sequences), threads, 0, stream>>>(
        static_cast<const bf16*>(q), static_cast<const bf16*>(k_block), static_cast<const bf16*>(v_block),
        static_cast<const bf16*>(k_ring), static_cast<const bf16*>(v_ring), static_cast<const int32_t*>(slots),
        static_cast<const int32_t*>(lengths), static_cast<const int32_t*>(ends), pages, table_width,
        static_cast<const bf16*>(sinks), static_cast<bf16*>(out), nullptr, nullptr, heads,
        kv_heads, block_rows, ring, active_slices, 1, max_partitions, max_keys, window, causal, scale);
    return cudaGetLastError();
  }

  auto* partial_o = static_cast<float*>(scratch);
  auto* partial_ml = partial_o + uint64_t(sequences) * kv_heads * active_slices * partitions * queries_per_slice * dim;
  partial_kernel<dim, format, paged, false><<<dim3(partitions, kv_heads * active_slices, sequences), threads, 0, stream>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k_block), static_cast<const bf16*>(v_block),
      static_cast<const bf16*>(k_ring), static_cast<const bf16*>(v_ring), static_cast<const int32_t*>(slots),
      static_cast<const int32_t*>(lengths), static_cast<const int32_t*>(ends), pages, table_width,
      nullptr, nullptr, partial_o, partial_ml, heads,
      kv_heads, block_rows, ring, active_slices, partitions, max_partitions, max_keys, window, causal, scale);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  merge_kernel<dim, queries_per_slice, true, true, format == RingFormat::I8><<<dim3(queries, kv_heads, sequences), dim, 0, stream>>>(partial_o, partial_ml,
      static_cast<const bf16*>(sinks), static_cast<bf16*>(out), heads, kv_heads, block_rows, active_slices, partitions,
      static_cast<const int32_t*>(lengths));
  return cudaGetLastError();
}

template <int dim, bool windowed, bool has_sink, RingFormat format, bool paged>
int dispatch_scalar(const void* q, const void* k_block, const void* v_block, const void* k_ring,
    const void* v_ring, const void* slots, const void* lengths, const void* ends, const void* sinks,
    void* out, void* scratch, int sequences, int block_rows, int heads, int kv_heads, int ring,
    int max_keys, int window, bool causal, float scale, cudaStream_t stream, const int32_t* pages, int table_width) {
  constexpr int partial_rows = dim == 64 && !windowed && !has_sink ? queries_per_slice : scalar_queries;
  const int queries = heads / kv_heads * block_rows;
  const int chunks = (max_keys + scalar_keys - 1) / scalar_keys;
  auto* partial_o = static_cast<float*>(scratch);
  auto* partial_ml = partial_o + uint64_t(sequences) * kv_heads * chunks * partial_rows * dim;
  scalar_partial_kernel<dim, windowed, has_sink, format, paged><<<dim3(chunks, kv_heads, sequences), queries * 32, 0, stream>>>(
      static_cast<const bf16*>(q), static_cast<const bf16*>(k_block), static_cast<const bf16*>(v_block),
      static_cast<const bf16*>(k_ring), static_cast<const bf16*>(v_ring), static_cast<const int32_t*>(slots),
      static_cast<const int32_t*>(lengths), static_cast<const int32_t*>(ends), pages, table_width, partial_o, partial_ml,
      heads, kv_heads, block_rows, ring, chunks, max_keys, window, causal, scale);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  merge_kernel<dim, partial_rows, has_sink, false, format == RingFormat::I8><<<dim3(queries, kv_heads, sequences), dim, 0, stream>>>(
      partial_o, partial_ml, static_cast<const bf16*>(sinks), static_cast<bf16*>(out),
      heads, kv_heads, block_rows, 1, chunks, static_cast<const int32_t*>(lengths));
  return cudaGetLastError();
}

template <int dim, RingFormat format, bool paged>
int route(const void* q, const void* k_block, const void* v_block, const void* k_ring,
    const void* v_ring, const void* slots, const void* lengths, const void* ends, const void* sinks,
    void* out, void* scratch, int sequences, int block_rows, int heads, int kv_heads, int ring,
    int max_keys, int window, bool causal, int slices, int sms, float scale, cudaStream_t stream, const int32_t* pages, int table_width) {
  const int queries = heads / kv_heads * block_rows;
  // max_keys includes the new block; the boundary is resident context only.
  if (queries <= scalar_queries &&
      (format == RingFormat::I8 || max_keys - block_rows <= scalar_context)) {
    // I8 routes each sequence by its own context length. A large batch bound
    // can cover both sides of the threshold; the device masks the two passes.
    const int scalar_max_keys = std::min(max_keys, scalar_context + block_rows);
#define SCALAR(W, S) dispatch_scalar<dim, W, S, format, paged>(q, k_block, v_block, k_ring, v_ring, slots, lengths, ends, \
    sinks, out, scratch, sequences, block_rows, heads, kv_heads, ring, scalar_max_keys, window, causal, scale, stream, pages, table_width)
    int status;
    if (window > 0) status = sinks ? SCALAR(true, true) : SCALAR(true, false);
    else status = sinks ? SCALAR(false, true) : SCALAR(false, false);
    if (status || max_keys == scalar_max_keys) return status;
#undef SCALAR
  }
  return dispatch_wmma<dim, format, paged>(q, k_block, v_block, k_ring, v_ring, slots, lengths, ends, sinks,
      out, scratch, sequences, block_rows, heads, kv_heads, ring, max_keys, window, causal, slices, sms, scale, stream, pages, table_width);
}
}  // namespace

uint64_t workspace(int sequences, int kv_heads, int slices, int max_keys, int head_dim) {
  if (sequences < 1 || kv_heads < 1 || slices < 1 || max_keys < 1 ||
      (head_dim != 64 && head_dim != 128)) return 0;
  const int sms = sm_count();
  if (sms < 1) return 0;
  const int capacity = partition_capacity(kv_heads, slices, max_keys, sms);
  // Scalar queries bound block_rows too, so its largest total key count is 1040.
  const int scalar_chunks = (std::min(max_keys, scalar_context + scalar_queries) + scalar_keys - 1) / scalar_keys;
  const int scalar_rows = head_dim == 64 ? queries_per_slice : scalar_queries;
  const int rows = std::max(slices * capacity * queries_per_slice, scalar_chunks * scalar_rows);
  return uint64_t(sequences) * kv_heads * rows * (head_dim + 2) * sizeof(float);
}

int launch(const void* q, const void* k_block, const void* v_block, const void* k_ring,
    const void* v_ring, const void* slots, const void* lengths, const void* ends, const void* sinks,
    void* out, void* scratch, int sequences, int block_rows, int heads, int kv_heads, int ring,
    int max_keys, int window, bool causal, int head_dim, int slices, RingFormat format, float scale, cudaStream_t stream, const int32_t* pages, int table_width) {
  if (sequences < 1 || block_rows < 1 || heads < 1 || kv_heads < 1 || heads % kv_heads ||
      ring < 1 || max_keys < block_rows || window < 0 || slices < 1 ||
      (heads / kv_heads * block_rows + queries_per_slice - 1) / queries_per_slice > slices ||
      !q || !k_block || !v_block || !k_ring || !v_ring || !slots || !lengths || !ends || !out || !scratch)
    return cudaErrorInvalidValue;
  const int sms = sm_count();
  if (sms < 1) return cudaErrorInvalidDevice;
#define ROUTE(D, F, P) route<D, F, P>(q, k_block, v_block, k_ring, v_ring, slots, lengths, ends, \
    sinks, out, scratch, sequences, block_rows, heads, kv_heads, ring, max_keys, window, causal, \
    slices, sms, scale, stream, pages, table_width)
  if (pages) {
    // A windowed scan uploads its rebased table (#530): end - ctx + j stays page-relative,
    // and the window bound end + row - window + 1 is unchanged by the rebase.
    if (table_width < (max_keys - block_rows + 63) / 64) return cudaErrorInvalidValue;
    if (format == RingFormat::I8 && head_dim == 128) return ROUTE(128, RingFormat::I8, true);
    if (format == RingFormat::I8 && head_dim == 64) return ROUTE(64, RingFormat::I8, true);
    if (format == RingFormat::Fp8 && head_dim == 128) return ROUTE(128, RingFormat::Fp8, true);
    if (format == RingFormat::Fp8 && head_dim == 64) return ROUTE(64, RingFormat::Fp8, true);
    if (format == RingFormat::Bf16 && head_dim == 128) return ROUTE(128, RingFormat::Bf16, true);
    if (format == RingFormat::Bf16 && head_dim == 64) return ROUTE(64, RingFormat::Bf16, true);
  } else {
    if (format == RingFormat::I8 && head_dim == 128) return ROUTE(128, RingFormat::I8, false);
    if (format == RingFormat::I8 && head_dim == 64) return ROUTE(64, RingFormat::I8, false);
    if (format == RingFormat::Fp8 && head_dim == 128) return ROUTE(128, RingFormat::Fp8, false);
    if (format == RingFormat::Fp8 && head_dim == 64) return ROUTE(64, RingFormat::Fp8, false);
    if (format == RingFormat::Bf16 && head_dim == 128) return ROUTE(128, RingFormat::Bf16, false);
    if (format == RingFormat::Bf16 && head_dim == 64) return ROUTE(64, RingFormat::Bf16, false);
  }
#undef ROUTE
  return cudaErrorInvalidValue;
}
}  // namespace cuteafd::draft_attention
