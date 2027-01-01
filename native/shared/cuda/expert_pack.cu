#include "cuteafd_experts.h"
#include "expert_hidden.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include "expert_pack_layout.h"
#include "mxfp4_repack.h"
#include "cuteafd_mxfp4_layouts.h"

namespace {

// Aligned widths retain N256/K128; exact tails use compact N128/K32 tiles.
template<bool Gated, bool Scales>
__global__ void pack(const uint8_t* first, const uint8_t* second, uint8_t* output,
    uint32_t n, uint32_t k, uint32_t n_pad, uint64_t count, bool compact,
    uint64_t begin = 0, uint32_t row_first = 0, uint32_t row_end = UINT32_MAX,
    uint32_t source_first = 0, uint32_t source_rows = UINT32_MAX) {
  for (uint64_t index = begin + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < begin + count; index += uint64_t(gridDim.x) * blockDim.x) {
    uint32_t row, col;
    cuteafd_expert_pack_layout_coordinates(index, Gated ? 2 * n_pad : n, k,
        n_pad, Scales, compact, &row, &col);
    if (row < row_first || row >= row_end) continue;
    const uint8_t* source = first;
    if constexpr (Gated) {
      if (row >= n_pad) { row -= n_pad; source = second; }
    }
    constexpr uint32_t divisor = Scales ? 32 : 8;
    const bool valid = row < n && col < k / divisor && row >= source_first
        && row - source_first < source_rows;
    if constexpr (Scales) {
      output[index] = valid ? source[uint64_t(row - source_first) * (k / divisor) + col] : 0;
    } else {
      reinterpret_cast<uint32_t*>(output)[index] = valid
        ? reinterpret_cast<const uint32_t*>(source)[uint64_t(row - source_first) * (k / divisor) + col] : 0;
    }
  }
}

__global__ void pack_scale_codes(const cuteafd_scale_code_job_t* jobs,
    uint64_t* error) {
  const auto job = jobs[blockIdx.y];
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;
  const uint64_t tiles = (uint64_t(job.columns) + 3) / 4;
  const uint64_t code_bytes = uint64_t(job.stored_rows) * tiles * 2;
  for (uint64_t row = uint64_t(blockIdx.x) * 8 + warp;
       row < job.rows; row += uint64_t(gridDim.x) * 8) {
    const auto source = job.source + row * job.pitch;
    unsigned low = 255, high = 0;
    for (unsigned col = lane; col < job.columns; col += 32) {
      low = min(low, unsigned(source[col]));
      high = max(high, unsigned(source[col]));
    }
    for (unsigned delta = 16; delta; delta /= 2) {
      low = min(low, __shfl_xor_sync(0xffffffff, low, delta));
      high = max(high, __shfl_xor_sync(0xffffffff, high, delta));
    }
    if (high - low > 15) {
      if (!lane) atomicMin(reinterpret_cast<unsigned long long*>(error),
          (uint64_t(blockIdx.y) << 32) | row);
      continue;
    }
    const uint64_t resident = uint64_t(job.start_row) + row;
    if (!lane) job.destination[code_bytes + resident] = uint8_t(low);
    for (uint64_t tile = lane; tile < tiles; tile += 32) {
      uint16_t code = 0;
      for (unsigned byte = 0; byte < 4; ++byte) {
        const uint64_t col = tile * 4 + byte;
        if (col < job.columns) code |= uint16_t(source[col] - low) << (byte * 4);
      }
      const uint64_t tile_start = resident / 256 * 256;
      const uint64_t tile_rows = min(uint64_t(256), uint64_t(job.stored_rows) - tile_start);
      const uint64_t index = tile_start * tiles + tile * tile_rows + resident % 256;
      reinterpret_cast<uint16_t*>(job.destination)[index] = code;
    }
  }
}

bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) {
  const auto av = reinterpret_cast<uintptr_t>(a), bv = reinterpret_cast<uintptr_t>(b);
  return av <= bv ? bv - av < an : av - bv < bn;
}

int32_t expert_packed_sizes_for(uint64_t hidden, uint32_t intermediate,
    uint64_t bytes[4]) {
  if (!bytes || !intermediate || intermediate % 32 != 0 || intermediate > 8192)
    return cudaErrorInvalidValue;
  const uint64_t padded = cuteafd_mxfp4_stored_width(hidden, intermediate);
  if (!padded) return cudaErrorInvalidValue;
  bytes[0] = padded * hidden;
  bytes[1] = padded * hidden / 16;
  bytes[2] = hidden * padded / 2;
  bytes[3] = hidden * padded / 32;
  return cudaSuccess;
}
}

extern "C" int32_t cuteafd_v41_pack_scale_codes_async(
    const cuteafd_scale_code_job_t* jobs, uint32_t count, uint64_t* error,
    void* stream) {
  if (!jobs || !count || count > 65535 || !error ||
      reinterpret_cast<uintptr_t>(error) % 8) return cudaErrorInvalidValue;
  uint32_t max_rows = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& job = jobs[i];
    const uint64_t tiles = (uint64_t(job.columns) + 3) / 4;
    const uint64_t bytes = uint64_t(job.stored_rows) * (tiles * 2 + 1);
    if (!job.source || !job.destination || !job.rows || !job.columns ||
        job.stored_rows % 32 || job.start_row > job.stored_rows ||
        job.rows > job.stored_rows - job.start_row || job.pitch < job.columns ||
        job.columns > job.source_bytes ||
        uint64_t(job.rows - 1) > (job.source_bytes - job.columns) / job.pitch ||
        bytes > job.destination_bytes || reinterpret_cast<uintptr_t>(job.destination) % 2 ||
        overlaps(job.source, job.source_bytes, job.destination, bytes))
      return cudaErrorInvalidValue;
    max_rows = std::max(max_rows, job.rows);
  }
  int device, sms;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  if (sms <= 0) return cudaErrorInvalidDevice;
  const unsigned blocks = std::min((max_rows + 7) / 8, unsigned(sms) * 4);
  pack_scale_codes<<<dim3(blocks, count), 256, 0, static_cast<cudaStream_t>(stream)>>>(jobs, error);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_expert_packed_sizes(uint32_t intermediate,
    uint64_t bytes[4]) {
  // Storage and exported kernels use the same measured geometry contract.
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  return expert_packed_sizes_for(hidden, intermediate, bytes);
}

// Coalesced omitted row tails; never touch the delivered prefix of a row.
extern "C" int32_t cuteafd_zero_pitched_async(void* destination,
    uint64_t destination_bytes, uint64_t pitch, uint64_t width,
    uint64_t rows, void* stream) {
  if (!destination || !width || !rows || pitch < width ||
      width > destination_bytes ||
      rows - 1 > (destination_bytes - width) / pitch)
    return cudaErrorInvalidValue;
  if (rows == 1)
    return cudaMemsetAsync(destination, 0, width, static_cast<cudaStream_t>(stream));
  return cudaMemset2DAsync(destination, pitch, 0, width, rows,
      static_cast<cudaStream_t>(stream));
}

// One plane of the already-fused source image. Reuse the exact mount pack
// instantiations; the caller owns one out-of-place scratch across all planes.
extern "C" int32_t cuteafd_pack_expert_plane_async(
    const uint8_t* source, uint64_t source_bytes, uint8_t* destination,
    uint64_t destination_bytes, uint32_t intermediate, uint32_t plane, void* stream) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  uint64_t sizes[4];
  if (plane >= 4 || !source || !destination ||
      expert_packed_sizes_for(hidden, intermediate, sizes) != cudaSuccess)
    return cudaErrorInvalidValue;
  const auto padded = cuteafd_mxfp4_stored_width(hidden, intermediate);
  const bool compact = padded == intermediate && intermediate % 128;
  const bool gated = plane < 2, scales = plane % 2;
  const uint64_t required = gated ? sizes[plane]
      : uint64_t(hidden) * intermediate / (scales ? 32 : 2);
  if (source_bytes < required || destination_bytes < sizes[plane] ||
      reinterpret_cast<uintptr_t>(source) % 4 ||
      reinterpret_cast<uintptr_t>(destination) % 16 ||
      overlaps(source, required, destination, sizes[plane])) return cudaErrorInvalidValue;
  int device, sms;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  if (sms <= 0) return cudaErrorInvalidDevice;
  const uint64_t count = sizes[plane] / (scales ? 1 : 4);
  const unsigned blocks = static_cast<unsigned>(
      std::min<uint64_t>((count + 255) / 256, uint64_t(sms) * 4));
  auto s = static_cast<cudaStream_t>(stream);
  if (gated && !scales)
    pack<false, false><<<blocks, 256, 0, s>>>(source, nullptr, destination,
        2 * padded, hidden, compact ? padded : 0, sizes[plane] / 4, compact);
  else if (gated)
    pack<false, true><<<blocks, 256, 0, s>>>(source, nullptr, destination,
        2 * padded, hidden, compact ? padded : 0, sizes[plane], compact);
  else if (!scales)
    pack<false, false><<<blocks, 256, 0, s>>>(source, nullptr, destination,
        hidden, intermediate, 0, sizes[plane] / 4, compact);
  else
    pack<false, true><<<blocks, 256, 0, s>>>(source, nullptr, destination,
        hidden, intermediate, 0, sizes[plane], compact);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_pack_expert_window_async(
    const uint8_t* source, uint64_t source_bytes, uint8_t* destination,
    uint64_t destination_bytes, uint32_t intermediate, uint32_t projection,
    uint32_t first, uint32_t rows, void* stream) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  const auto stored = cuteafd_mxfp4_stored_width(hidden, intermediate);
  cuteafd_expert_pack_window window;
  uint64_t sizes[4];
  if (!source || !destination || expert_packed_sizes_for(hidden, intermediate, sizes) != cudaSuccess ||
      !cuteafd_expert_pack_window_geometry(hidden, intermediate, stored,
          projection, first, rows, &window)) return cudaErrorInvalidValue;
  const uint64_t required = uint64_t(rows) * window.k / 2;
  const uint64_t output = sizes[projection == 2 ? 2 : 0];
  if (source_bytes < required || destination_bytes < output ||
      reinterpret_cast<uintptr_t>(source) % 4 ||
      reinterpret_cast<uintptr_t>(destination) % 16 ||
      overlaps(source, required, destination, output)) return cudaErrorInvalidValue;
  int device, sms;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  if (sms <= 0) return cudaErrorInvalidDevice;
  const unsigned blocks = static_cast<unsigned>(
      std::min<uint64_t>((window.count + 255) / 256, uint64_t(sms) * 4));
  pack<false, false><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      source, nullptr, destination, window.n, window.k, window.half,
      window.count, window.compact, window.begin, window.row_first,
      window.row_end, window.row_first, rows);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_pack_expert_weights_async(
    const uint8_t* const sources[3], uint8_t* const destinations[2],
    uint32_t intermediate, void* stream) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  uint64_t sizes[4];
  if (!sources || !destinations || expert_packed_sizes_for(hidden, intermediate, sizes) != cudaSuccess)
    return cudaErrorInvalidValue;
  const uint64_t source_bytes = uint64_t(intermediate) * hidden / 2;
  for (int i = 0; i < 3; ++i)
    if (!sources[i] || reinterpret_cast<uintptr_t>(sources[i]) % 4)
      return cudaErrorInvalidValue;
  for (int i = 0; i < 2; ++i) {
    if (!destinations[i] || reinterpret_cast<uintptr_t>(destinations[i]) % 16)
      return cudaErrorInvalidValue;
    for (int j = 0; j < 3; ++j)
      if (overlaps(destinations[i], sizes[i * 2], sources[j], source_bytes))
        return cudaErrorInvalidValue;
  }
  if (overlaps(destinations[0], sizes[0], destinations[1], sizes[2]))
    return cudaErrorInvalidValue;
  int device, sms;
  auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  if (sms <= 0) return cudaErrorInvalidDevice;
  const auto blocks = unsigned(std::min<uint64_t>((sizes[0] / 4 + 255) / 256,
      uint64_t(sms) * 4));
  const auto padded = cuteafd_mxfp4_stored_width(hidden, intermediate);
  const bool compact = padded == intermediate && intermediate % 128;
  auto s = static_cast<cudaStream_t>(stream);
  pack<true, false><<<blocks, 256, 0, s>>>(sources[1], sources[0], destinations[0],
      intermediate, hidden, padded, sizes[0] / 4, compact);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  pack<false, false><<<blocks, 256, 0, s>>>(sources[2], nullptr, destinations[1],
      hidden, intermediate, 0, sizes[2] / 4, compact);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_pack_expert_async(const uint8_t* const sources[6],
    uint8_t* const destinations[4], uint32_t intermediate, void* stream) {
  uint32_t hidden = 0;
  if (const int32_t hidden_status = cuteafd_require_expert_hidden(&hidden);
      hidden_status != cudaSuccess) return hidden_status;
  uint64_t sizes[4];
  if (!sources || !destinations || expert_packed_sizes_for(hidden, intermediate, sizes) != cudaSuccess)
    return cudaErrorInvalidValue;
  const uint64_t weight_bytes = uint64_t(intermediate) * hidden / 2;
  const uint64_t source_sizes[] = {weight_bytes, weight_bytes, weight_bytes,
    weight_bytes / 16, weight_bytes / 16, weight_bytes / 16};
  for (int i = 0; i < 6; ++i)
    if (!sources[i] || (i < 3 && reinterpret_cast<uintptr_t>(sources[i]) % 4))
      return cudaErrorInvalidValue;
  for (int i = 0; i < 4; ++i) {
    if (!destinations[i] || reinterpret_cast<uintptr_t>(destinations[i]) % 16)
      return cudaErrorInvalidValue;
    for (int j = 0; j < 6; ++j)
      if (overlaps(destinations[i], sizes[i], sources[j], source_sizes[j])) return cudaErrorInvalidValue;
    for (int j = 0; j < i; ++j)
      if (overlaps(destinations[i], sizes[i], destinations[j], sizes[j])) return cudaErrorInvalidValue;
  }
  const uint32_t padded = cuteafd_mxfp4_stored_width(hidden, intermediate);
  const bool compact = padded == intermediate && intermediate % 128;
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  // First half is up (W3), second half gate (W1), stored independently.
  pack<true, false><<<256, 256, 0, cuda_stream>>>(sources[1], sources[0], destinations[0],
      intermediate, hidden, padded, sizes[0] / 4, compact);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  pack<true, true><<<256, 256, 0, cuda_stream>>>(sources[4], sources[3], destinations[1],
      intermediate, hidden, padded, sizes[1], compact);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  pack<false, false><<<256, 256, 0, cuda_stream>>>(sources[2], nullptr, destinations[2],
      hidden, intermediate, 0, sizes[2] / 4, compact);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  pack<false, true><<<256, 256, 0, cuda_stream>>>(sources[5], nullptr, destinations[3],
      hidden, intermediate, 0, sizes[3], compact);
  return cudaGetLastError();
}

namespace mxfp4_repack {
__global__ void repack_weights(const __grid_constant__ Plan p) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t words = p.hidden * p.dst.width / 4;
  if (index < words) weight<true>(p, index);
  if (index < words / 2) weight<false>(p, index);
}

__global__ void repack_scales(const __grid_constant__ Plan p, uint32_t* error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < 2 * p.dst.width * (p.hidden / 128))
    up_gate_scale(p, index % (2 * p.dst.width), index / (2 * p.dst.width));

  const uint32_t row = index / 32, lane = index % 32;
  if (row >= p.hidden) return;
  unsigned low = 255, high = 0;
  for (unsigned group = lane; group < p.dst.width / 32; group += 32) {
    const unsigned exponent = down_scale(p, row, group);
    low = min(low, exponent);
    high = max(high, exponent);
  }
  for (unsigned delta = 16; delta; delta /= 2) {
    low = min(low, __shfl_xor_sync(0xffffffff, low, delta));
    high = max(high, __shfl_xor_sync(0xffffffff, high, delta));
  }
  if (high > 255 || high - low > 15) {
    if (!lane) atomicMin(error, row);
    return;
  }
  for (unsigned tile = lane; tile < (p.dst.width + 127) / 128; tile += 32)
    store_down(p, row, tile, low);
}

static bool validate_and_size(Shard& s, uint32_t hidden, uint32_t* error) {
  // Exact resident widths only. A future padded recipe must supply its
  // distinct stride before it can use this ABI.
  if (!s.width || s.width > 8192 || s.width % 32 || s.first % 32 ||
      s.first > UINT32_MAX - s.width ||
      cuteafd_mxfp4_stored_width(hidden, s.width) != s.width)
    return false;
  const uint64_t values = uint64_t(hidden) * s.width;
  const uint64_t sizes[] = {values, 2 * s.width * (hidden / 64 + 1), values / 2,
                            hidden * (2 * ((s.width + 127) / 128) + 1)};
  for (unsigned i = 0; i < 4; ++i) {
    if (!s.planes[i] || reinterpret_cast<uintptr_t>(s.planes[i]) % 16 ||
        reinterpret_cast<uintptr_t>(s.planes[i]) > UINTPTR_MAX - sizes[i] ||
        s.bytes[i] < sizes[i] || overlaps(error, 4, s.planes[i], sizes[i]))
      return false;
    s.bytes[i] = sizes[i];
    for (unsigned j = 0; j < i; ++j)
      if (overlaps(s.planes[i], sizes[i], s.planes[j], sizes[j])) return false;
  }
  return true;
}
}  // namespace mxfp4_repack

extern "C" int32_t cuteafd_v41_repack_mxfp4_async(
    const cuteafd_mxfp4_shard_t* sources, uint32_t count,
    const cuteafd_mxfp4_shard_t* destination, uint32_t* error, void* stream) {
  using namespace mxfp4_repack;
  Plan p{};
  const auto status = cuteafd_require_expert_hidden(&p.hidden);
  if (status != cudaSuccess) return status;
  if (!sources || !destination || !count || count > 8 || !error ||
      reinterpret_cast<uintptr_t>(error) % 4)
    return cudaErrorInvalidValue;
  p.dst = *destination;
  if (!validate_and_size(p.dst, p.hidden, error)) return cudaErrorInvalidValue;
  const uint32_t end = p.dst.first + p.dst.width;
  uint32_t cursor = p.dst.first;
  for (unsigned i = 0; i < count; ++i) {
    auto s = sources[i];
    if (!validate_and_size(s, p.hidden, error) ||
        (i ? s.first != cursor : s.first > cursor) ||
        s.first + s.width <= cursor || cursor >= end)
      return cudaErrorInvalidValue;
    for (unsigned j = 0; j < 4; ++j)
      for (unsigned k = 0; k < 4; ++k)
        if (overlaps(s.planes[j], s.bytes[j], p.dst.planes[k], p.dst.bytes[k]))
          return cudaErrorInvalidValue;
    cursor = s.first + s.width;
    p.src[i] = s;
  }
  if (cursor < end) return cudaErrorInvalidValue;
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  const auto words = p.hidden * p.dst.width / 4;
  repack_weights<<<(words + 255) / 256, 256, 0, cuda_stream>>>(p);
  const auto launched = cudaGetLastError();
  if (launched != cudaSuccess) return launched;
  const auto scales =
      std::max(p.hidden * 32, 2 * p.dst.width * (p.hidden / 128));
  repack_scales<<<(scales + 255) / 256, 256, 0, cuda_stream>>>(p, error);
  return cudaGetLastError();
}
