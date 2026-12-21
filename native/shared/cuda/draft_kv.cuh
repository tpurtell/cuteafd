#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <string.h>

namespace cuteafd::draft_kv {

// Qwen's token/head E4M3 record, planar as in Step-5: codes, FP32
// head descales, then zero padding to a 16-byte row boundary.
__host__ __device__ constexpr uint64_t plane_bytes(int heads, int dim) {
  return (uint64_t(heads) * (dim + 4) + 15) / 16 * 16;
}

template <int dim>
__device__ __forceinline__ void store(void* plane, uint64_t row, int head,
                                    int heads, const float (&values)[dim / 32]) {
  const int lane = threadIdx.x % 32;
  float amax = 0;
#pragma unroll
  for (int j = 0; j < dim / 32; ++j) amax = fmaxf(amax, fabsf(values[j]));
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  const float scale = amax > 0 ? __fdiv_rn(amax, 448.0f) : 1.0f;
  const float inverse = __fdiv_rn(1.0f, scale);
  auto* record = static_cast<uint8_t*>(plane) + row * plane_bytes(heads, dim);
  if (lane == 0) reinterpret_cast<float*>(record + heads * dim)[head] = scale;
#pragma unroll
  for (int j = 0; j < dim / 32; ++j) {
    const float x = values[j] * inverse;
    const float x1 = __shfl_xor_sync(0xffffffffu, x, 1);
    const float x2 = __shfl_xor_sync(0xffffffffu, x, 2);
    const float x3 = __shfl_xor_sync(0xffffffffu, x1, 2);
    if (lane % 4 == 0) {
      const auto lo = __nv_cvt_float2_to_fp8x2(make_float2(x, x1), __NV_SATFINITE, __NV_E4M3);
      const auto hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(record + head * dim + lane + j * 32) = uint32_t(lo) | (uint32_t(hi) << 16);
    }
  }
  if (head == 0 && lane < plane_bytes(heads, dim) - uint64_t(heads) * (dim + 4))
    record[heads * (dim + 4) + lane] = 0;
}

template <int dim>
__device__ __forceinline__ uint4 load8(const void* plane, uint64_t row, int head,
                                     int heads, int d) {
  const auto* record = static_cast<const uint8_t*>(plane) + row * plane_bytes(heads, dim);
  const float scale = reinterpret_cast<const float*>(record + heads * dim)[head];
  const uint64_t codes = *reinterpret_cast<const uint64_t*>(record + head * dim + d);
  uint4 result;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_fp8x2_e4m3 packed;
    packed.__x = uint16_t(codes >> (16 * j));
    const float2 values = static_cast<float2>(packed);
    pairs[j] = __floats2bfloat162_rn(values.x * scale, values.y * scale);
  }
  return result;
}
// K1 version-1 GQA drafter plane: unsigned group64 codes, FP16 group
// scales, per-head packed zero points, then 16-byte row alignment.
// This is the native counterpart of DraftIntKvLayout::plane(). MLA drafter
// records use their separate MLA layout; existing FP8 planes are unchanged.
template <int dim, int bits>
struct IntPlane {
  static_assert(dim > 0 && dim % 64 == 0, "integer KV heads require whole group64s");
  static_assert(bits == 4 || bits == 8, "integer KV codes must be i4 or i8");
  static constexpr int groups = dim / 64;
  static constexpr int head_payload_bytes = dim * bits / 8;
  static constexpr int head_zp_bytes = bits == 8 ? groups : (groups + 1) / 2;
  static constexpr int qmax = (1 << bits) - 1;

  __host__ __device__ static constexpr uint64_t scales_offset(int heads) {
    return uint64_t(heads) * head_payload_bytes;
  }
  __host__ __device__ static constexpr uint64_t zps_offset(int heads) {
    return scales_offset(heads) + uint64_t(heads) * groups * sizeof(__half);
  }
  __host__ __device__ static constexpr uint64_t unaligned_bytes(int heads) {
    return zps_offset(heads) + uint64_t(heads) * head_zp_bytes;
  }
  __host__ __device__ static constexpr uint64_t record_bytes(int heads) {
    return (unaligned_bytes(heads) + 15) / 16 * 16;
  }
};

template <int dim, int bits>
__host__ __device__ constexpr uint64_t int_plane_bytes(int heads) {
  return IntPlane<dim, bits>::record_bytes(heads);
}

__device__ __forceinline__ float int_sanitize(float x) {
  // K1 defines NaN and signed zero as +0 and clamps before range math.
  return isnan(x) || x == 0.0f ? 0.0f : fminf(fmaxf(x, -0x1p126f), 0x1p126f);
}

template <int bits>
__device__ __forceinline__ int int_code(float x, float scale, int zp) {
  constexpr int qmax = (1 << bits) - 1;
  if (scale == 0.0f) return 0;
  const int rounded = __float2int_rn(fminf(fmaxf(__fdiv_rn(x, scale), -float(qmax)), float(qmax)));
  return min(qmax, max(0, rounded + zp));
}

// K1 group64 quantizer shared by plane and interleaved row records.
// The caller owns field offsets and padding for its record layout.
template <int dim, int bits>
__device__ __forceinline__ void store_int_fields(uint8_t* payload, __half* scales,
                                                 uint8_t* zps, const float (&values)[dim / 32]) {
  using Layout = IntPlane<dim, bits>;
  const int lane = threadIdx.x % 32;
  int low_zp = 0;
#pragma unroll
  for (int g = 0; g < Layout::groups; ++g) {
    const float a = int_sanitize(values[2 * g]);
    const float b = int_sanitize(values[2 * g + 1]);
    float lo = fminf(0.0f, fminf(a, b));
    float hi = fmaxf(0.0f, fmaxf(a, b));
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
      lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, offset));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, offset));
    }
    const float qmax = float(Layout::qmax);
    const __half rounded_scale = hi == lo ? __float2half_rn(0.0f) :
        __float2half_ru(fminf(fmaxf(__fdiv_rn(__fsub_rn(hi, lo), qmax), 0x1p-24f), 65504.0f));
    const float scale = __half2float(rounded_scale);
    const int zp = scale == 0.0f ? 0 :
        __float2int_rn(fminf(fmaxf(__fdiv_rn(__fsub_rn(0.0f, lo), scale), 0.0f), qmax));
    const int qa = int_code<bits>(a, scale, zp);
    const int qb = int_code<bits>(b, scale, zp);
    if constexpr (bits == 8) {
      payload[64 * g + lane] = uint8_t(qa);
      payload[64 * g + 32 + lane] = uint8_t(qb);
    } else {
      const int qa_odd = __shfl_xor_sync(0xffffffffu, qa, 1);
      const int qb_odd = __shfl_xor_sync(0xffffffffu, qb, 1);
      if (lane % 2 == 0) {
        payload[32 * g + lane / 2] = uint8_t(qa | (qa_odd << 4));
        payload[32 * g + 16 + lane / 2] = uint8_t(qb | (qb_odd << 4));
      }
    }
    if (lane == 0) {
      scales[g] = rounded_scale;
      if constexpr (bits == 8) {
        zps[g] = uint8_t(zp);
      } else if (g % 2 != 0) {
        zps[g / 2] = uint8_t(low_zp | (zp << 4));
      } else {
        low_zp = zp;
        if (g + 1 == Layout::groups) zps[g / 2] = uint8_t(zp);
      }
    }
  }
}

// One full warp owns one row/head, with lane+32*j input order just like
// store<dim>(). Pass the BF16-rounded projection values to match K1. The
// head owns complete i4 zero-point bytes, including an odd final nibble.
template <int dim, int bits>
__device__ __forceinline__ void store_int(void* plane, uint64_t row, int head,
                                        int heads, const float (&values)[dim / 32]) {
  using Layout = IntPlane<dim, bits>;
  const int lane = threadIdx.x % 32;
  auto* record = static_cast<uint8_t*>(plane) + row * Layout::record_bytes(heads);
  auto* payload = record + head * Layout::head_payload_bytes;
  auto* scales = reinterpret_cast<__half*>(record + Layout::scales_offset(heads)) + head * Layout::groups;
  auto* zps = record + Layout::zps_offset(heads) + head * Layout::head_zp_bytes;
  store_int_fields<dim, bits>(payload, scales, zps, values);
  if (head == 0 && lane < Layout::record_bytes(heads) - Layout::unaligned_bytes(heads))
    record[Layout::unaligned_bytes(heads) + lane] = 0;
}

// Eight consecutive, aligned elements within a group64, returned in the same
// BF16x8 vector shape as the native FP8 reader. K1 rounds (q-zp)*s once.
template <int dim, int bits>
__host__ __device__ __forceinline__ uint4 load8_int(const void* plane, uint64_t row, int head,
                                         int heads, int d) {
  using Layout = IntPlane<dim, bits>;
  const auto* record = static_cast<const uint8_t*>(plane) + row * Layout::record_bytes(heads);
  const auto* payload = record + head * Layout::head_payload_bytes;
  const auto* scales = reinterpret_cast<const __half*>(record + Layout::scales_offset(heads)) + head * Layout::groups;
  const auto* zps = record + Layout::zps_offset(heads) + head * Layout::head_zp_bytes;
  const int group = d / 64;
  const float scale = __half2float(scales[group]);
  int zp;
  uint64_t packed;
  if constexpr (bits == 8) {
    zp = static_cast<int>(static_cast<uint8_t>(zps[group]));
    packed = *reinterpret_cast<const uint64_t*>(payload + d);
  } else {
    zp = (zps[group / 2] >> (4 * (group % 2))) & 15;
    packed = *reinterpret_cast<const uint32_t*>(payload + d / 2);
  }
  __nv_bfloat162 pairs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int q0 = static_cast<int>((packed >> (bits * (2 * j))) & uint64_t(Layout::qmax));
    const int q1 = static_cast<int>((packed >> (bits * (2 * j + 1))) & uint64_t(Layout::qmax));
    // The product of an 8-bit difference and a widened FP16 scale is exact in FP32.
    pairs[j] = __floats2bfloat162_rn(float(q0 - zp) * scale, float(q1 - zp) * scale);
  }
  uint4 result;
  memcpy(&result, pairs, sizeof(result));
  return result;
}
}  // namespace cuteafd::draft_kv
