#include "cuteafd_exl3_wire.h"
#include "cuteafd_experts.h"
#include "expert_hidden.cuh"
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <new>

namespace {
struct Context { int device; };
// Rows are Hidden E4M3 bytes then Hidden/32 UE8M0 scales; Hidden is the process
// expert hidden size (cuteafd_set_expert_hidden), a constant per instantiation.
template<uint64_t Hidden, bool Live = false>
__global__ void decode_wire(const uint8_t* input, __nv_bfloat16* output, uint64_t elements,
                            const uint32_t* live) {
  if constexpr (Live) {
    // Match the signed clamp in route packing, the expert core and the sum.
    const int32_t raw = static_cast<int32_t>(*live);
    if (raw <= 0) return;
    const uint64_t requested = uint64_t(raw) * Hidden;
    if (requested < elements) elements = requested;
  }
  constexpr uint64_t kRow = Hidden + Hidden / 32;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t row = i / Hidden, col = i % Hidden;
    __nv_fp8_e4m3 value; value.__x = input[row * kRow + col];
    __nv_fp8_e8m0 scale; scale.__x = input[row * kRow + Hidden + col / 32];
    output[i] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(value), static_cast<float>(scale)));
  }
}
}

extern "C" int32_t cuteafd_exl3_wire_initialize(void** out) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  if (!out) return cudaErrorInvalidValue;
  *out = nullptr;
  auto* context = new(std::nothrow) Context;
  if (!context) return cudaErrorMemoryAllocation;
  auto status = cudaGetDevice(&context->device);
  cudaFuncAttributes attributes{};
  if (status == cudaSuccess) {
    auto query_attributes = [&](uint32_t width) -> int32_t {
      CUTEAFD_WITH_HIDDEN(width, return cudaFuncGetAttributes(&attributes, decode_wire<kHidden>));
      return cudaErrorInvalidValue;
    };
    status = static_cast<cudaError_t>(query_attributes(hidden));
  }
  if (status != cudaSuccess) { delete context; return status; }
  *out = context; return cudaSuccess;
}
extern "C" void cuteafd_exl3_wire_destroy(void* handle) {
  delete static_cast<Context*>(handle);
}
static int32_t decode(void* handle, const uint8_t* input,
    uint64_t input_bytes, uint16_t* output, uint64_t output_bytes, uint32_t rows, const uint32_t* live, void* stream) {
  uint32_t hidden_u32 = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden_u32);
      hidden_status != cudaSuccess) return hidden_status;
  if (!handle || !input || !output || rows < 1 || rows > 4096) return cudaErrorInvalidValue;
  const uint64_t hidden = hidden_u32;
  const uint64_t in_size = uint64_t(rows) * (hidden + hidden / 32), out_size = uint64_t(rows) * hidden * 2;
  const auto in = reinterpret_cast<uintptr_t>(input), out = reinterpret_cast<uintptr_t>(output);
  if (in % 16 || out % 16 || input_bytes < in_size || output_bytes < out_size ||
      in > UINTPTR_MAX - in_size || out > UINTPTR_MAX - out_size ||
      (in < out + out_size && out < in + in_size)) return cudaErrorInvalidValue;
  if (live) {
    const auto addr = reinterpret_cast<uintptr_t>(live);
    if (hidden != 1536 || rows < 2 || rows > 80 || addr % 16 || addr > UINTPTR_MAX - 16 ||
        (addr < in + in_size && in < addr + 16) || (addr < out + out_size && out < addr + 16))
      return cudaErrorInvalidValue;
  }
  int device = -1; auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  if (device != static_cast<Context*>(handle)->device) return cudaErrorInvalidDevice;
  const uint64_t elements = uint64_t(rows) * hidden;
  const unsigned blocks = static_cast<unsigned>((elements + 255) / 256);
  if (live) {
    decode_wire<1536, true><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, reinterpret_cast<__nv_bfloat16*>(output), elements, live);
    return cudaGetLastError();
  }
  CUTEAFD_WITH_HIDDEN(hidden, decode_wire<kHidden><<<blocks < 1024 ? blocks : 1024, 256, 0,
      static_cast<cudaStream_t>(stream)>>>(input, reinterpret_cast<__nv_bfloat16*>(output), elements, nullptr));
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_exl3_wire_decode(void* handle, const uint8_t* input,
    uint64_t input_bytes, uint16_t* output, uint64_t output_bytes, uint32_t rows, void* stream) {
  return decode(handle, input, input_bytes, output, output_bytes, rows, nullptr, stream);
}

extern "C" int32_t cuteafd_exl3_wire_decode_live(void* handle, const uint8_t* input,
    uint64_t input_bytes, uint16_t* output, uint64_t output_bytes, uint32_t bucket,
    const uint32_t* live, void* stream) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  if (!live) return cudaErrorInvalidValue;
  return decode(handle, input, input_bytes, output, output_bytes, bucket, live, stream);
}

namespace {
// Exact packed tile permutation, not a dequantization or a padded matrix.
// Each CUDA thread copies one 16-byte vector within a 128-byte K4 tile.
__global__ void ergo_pack_units(const uint4* source, uint4* packed,
                               unsigned width, bool down, unsigned vectors) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
       i < vectors; i += gridDim.x * blockDim.x) {
    constexpr unsigned tile_vectors = 8; // 16*16*4 bits
    constexpr unsigned hidden_tiles = 8192 / 16;
    const unsigned tile = i / tile_vectors;
    const unsigned unit = tile / (hidden_tiles * 8);
    const unsigned in_unit = tile % (hidden_tiles * 8);
    unsigned src_tile;
    if (down) {
      // [K128,N128,K16-in-unit,N16-in-unit] from [K16,N16].
      const unsigned slab = in_unit / 64;
      const unsigned k = (in_unit / 8) % 8;
      const unsigned n = in_unit % 8;
      src_tile = (unit * 8 + k) * hidden_tiles + slab * 8 + n;
    } else {
      // [N128,K16,N16-in-unit] from [K16,N16].
      const unsigned k = in_unit / 8;
      const unsigned n = in_unit % 8;
      src_tile = k * (width / 16) + unit * 8 + n;
    }
    packed[i] = source[src_tile * tile_vectors + i % tile_vectors];
  }
}
} // namespace

extern "C" int32_t cuteafd_ergo_exl3_pack_units(
    const uint8_t* input, uint64_t input_bytes, uint8_t* output,
    uint64_t output_bytes, uint32_t width, uint32_t down, void* stream) {
  if (!input || !output || down > 1 ||
      !(width == 512 || width == 640 || width == 768 || width == 1024 ||
        width == 2048 || width == 4096)) return cudaErrorInvalidValue;
  const uint64_t bytes = uint64_t(8192) * width / 2;
  const auto in = reinterpret_cast<uintptr_t>(input);
  const auto out = reinterpret_cast<uintptr_t>(output);
  if (input_bytes < bytes || output_bytes < bytes || in % 16 || out % 16 ||
      in > UINTPTR_MAX - bytes || out > UINTPTR_MAX - bytes ||
      (in < out + bytes && out < in + bytes)) return cudaErrorInvalidValue;
  const unsigned vectors = static_cast<unsigned>(bytes / sizeof(uint4));
  const unsigned blocks = (vectors + 255) / 256;
  ergo_pack_units<<<blocks < 1024 ? blocks : 1024, 256, 0,
      static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const uint4*>(input),
      reinterpret_cast<uint4*>(output), width, down != 0, vectors);
  return cudaGetLastError();
}
