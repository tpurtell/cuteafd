// Native expert packer: byte-exact host references for aligned and compact
// storage, plus exactly-once source coverage across the TP4 band partition.
// The compact oracle uses a forward permutation independently of the device's
// inverse lane map. Storage choices come from the generated product policy.
//
// Requires a CUDA device; exits 77 (ctest SKIP) when none is present, or 1 when
// CUTEAFD_REQUIRE_CUDA is set (so a scheduled gate cannot pass by skipping).
#include "cuteafd_experts.h"
#include "cuteafd_mxfp4_layouts.h"

#include <cuda_runtime.h>

#include "../shared/cuda/mxfp4_repack.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kHidden = 5120;
constexpr uint32_t kFullIntermediate = 2304;

struct Case {
  const char* name;
  uint32_t intermediate;  // per-rank LOGICAL width passed to the packer
  uint32_t offset;        // source row/column offset of this rank's band
};

const Case kCases[] = {
    {"tp6", 384, 0},
    {"tp3", 768, 0},
    {"tp2", 1152, 0},
    {"tp4", 576, 0},
    {"full", 2304, 0},
    {"band4/0", 576, 0},
    {"band4/1", 576, 576},
    {"band4/2", 576, 1152},
    {"band4/3", 576, 1728},
};

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "v41 expert pack geometry selftest: %s\n",
                 message.c_str());
    std::exit(1);
  }
}

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "v41 expert pack geometry selftest: %s failed: %s\n",
                 what, cudaGetErrorString(status));
    std::exit(1);
  }
}

uint8_t pattern(uint64_t index, uint32_t salt) {
  uint64_t value = index * 0x9e3779b97f4a7c15ull + uint64_t(salt) * 0x100000001b3ull;
  value ^= value >> 29;
  value *= 0xbf58476d1ce4e5b9ull;
  value ^= value >> 32;
  return static_cast<uint8_t>(value & 0xffu);
}

std::vector<uint8_t> make_source(size_t bytes, uint32_t salt) {
  std::vector<uint8_t> source(bytes);
  for (size_t i = 0; i < bytes; ++i) source[i] = pattern(i, salt);
  return source;
}

// Forward tensor permutation for exact N128/K32 tails.
uint64_t compact_index(uint32_t row, uint32_t col, uint32_t n,
                       uint32_t columns, uint32_t half, bool scales) {
  const uint32_t height = half ? half : n;
  const uint32_t half_index = row / height;
  const uint32_t local_row = row % height;
  const uint32_t nt = local_row / 128;
  const uint32_t rows = std::min(height - nt * 128, uint32_t(128));
  const uint32_t block = scales ? 4 : 16;
  const uint32_t kt = col / block;
  const uint32_t cols = std::min(columns - kt * block, block);
  const uint32_t r = local_row % 128, c = col % block;
  const uint32_t lane = scales ? r * cols + c
      : ((((c / 4 * (rows / 32) + r / 32) * 8 + r % 8) * 4 + c % 4) * 4)
          + (r % 32) / 8;
  return uint64_t(half_index) * height * columns + uint64_t(nt) * 128 * columns
      + uint64_t(kt) * rows * block + lane;
}

// Direct port of the device `pack<Gated,Scales>` index math.
std::vector<uint8_t> reference_pack(bool gated, bool scales, const uint8_t* first,
    const uint8_t* second, uint32_t n, uint32_t k, uint32_t n_pad, uint64_t count) {
  const uint32_t k_tiles = (k + 127) / 128;
  const uint32_t tile_elements = scales ? 1024 : 4096;
  const uint32_t divisor = scales ? 32 : 8;
  std::vector<uint8_t> out(size_t(count) * (scales ? 1 : 4), 0);
  const uint32_t width = gated ? n : k;
  if (cuteafd_mxfp4_stored_width(kHidden, width) == width && width % 128) {
    const uint32_t columns = k / divisor, element = scales ? 1 : 4;
    for (uint32_t row = 0; row < (gated ? 2 * n : n); ++row) {
      const uint8_t* source = gated && row >= n ? second : first;
      const uint32_t source_row = gated ? row % n : row;
      for (uint32_t col = 0; col < columns; ++col) {
        const uint64_t target = compact_index(row, col, gated ? 2 * n : n,
                                              columns, gated ? n : 0, scales);
        require(target < count, "compact reference maps beyond the stored plane");
        std::memcpy(out.data() + target * element,
                    source + (uint64_t(source_row) * columns + col) * element, element);
      }
    }
    return out;
  }
  for (uint64_t index = 0; index < count; ++index) {
    const uint64_t tile = index / tile_elements;
    const uint32_t local = static_cast<uint32_t>(index % tile_elements);
    const uint32_t nt = static_cast<uint32_t>(tile / k_tiles);
    const uint32_t kt = static_cast<uint32_t>(tile % k_tiles);
    uint32_t row = 0, col = 0;
    if (scales) {
      row = nt * 256 + local / 4;
      col = kt * 4 + local % 4;
    } else {
      const uint32_t n8i = local & 3;
      const uint32_t combined = (local >> 2) & 31;
      const uint32_t n8c = (local >> 7) & 7;
      const uint32_t k32 = local >> 10;
      row = nt * 256 + n8c * 32 + n8i * 8 + (combined >> 2);
      col = kt * 16 + k32 * 4 + (combined & 3);
    }
    const uint8_t* source = first;
    if (gated && row >= n_pad) {
      row -= n_pad;
      source = second;
    }
    const bool valid = row < n && col < k / divisor;
    if (scales) {
      out[index] = valid ? source[uint64_t(row) * (k / divisor) + col] : 0;
    } else {
      uint32_t value = 0;
      if (valid)
        std::memcpy(&value, source + (uint64_t(row) * (k / divisor) + col) * 4, 4);
      out[size_t(index) * 4 + 0] = static_cast<uint8_t>(value & 0xffu);
      out[size_t(index) * 4 + 1] = static_cast<uint8_t>((value >> 8) & 0xffu);
      out[size_t(index) * 4 + 2] = static_cast<uint8_t>((value >> 16) & 0xffu);
      out[size_t(index) * 4 + 3] = static_cast<uint8_t>((value >> 24) & 0xffu);
    }
  }
  return out;
}

// w1/w3 are [intermediate, hidden] FP4; s1/s3 are [intermediate, hidden/32].
std::vector<uint8_t> band_rows(const std::vector<uint8_t>& full, uint32_t offset,
    uint32_t rows, uint32_t row_bytes) {
  const uint64_t start = uint64_t(offset) * row_bytes;
  return std::vector<uint8_t>(full.begin() + start,
                              full.begin() + start + uint64_t(rows) * row_bytes);
}

// w2 is [hidden, intermediate] FP4; s2 is [hidden, intermediate/32]. Both are
// sliced on their LAST axis, which is why a band offset is divided by the
// element rate (2 for FP4 bytes, 32 for K32 scales).
std::vector<uint8_t> band_cols(const std::vector<uint8_t>& full, uint32_t rows,
    uint32_t row_bytes_full, uint32_t col_start, uint32_t cols) {
  std::vector<uint8_t> out(uint64_t(rows) * cols);
  for (uint32_t row = 0; row < rows; ++row)
    std::memcpy(out.data() + uint64_t(row) * cols,
                full.data() + uint64_t(row) * row_bytes_full + col_start, cols);
  return out;
}

uint64_t payload_index(uint32_t row, uint32_t col, uint32_t n,
                       uint32_t k, uint32_t half, bool compact) {
  if (compact) return compact_index(row, col, n, k / 8, half, false);
  const uint32_t local_row = row % 256, c = col % 16;
  const uint64_t tile = uint64_t(row / 256) * ((k + 127) / 128) + col / 16;
  const uint32_t local = c / 4 * 1024 + local_row / 32 * 128
      + ((local_row % 8) * 4 + c % 4) * 4 + (local_row % 32) / 8;
  return tile * 4096 + local;
}

void claim_w13(const uint32_t* packed, const uint32_t* w3, const uint32_t* w1,
               uint32_t intermediate, uint32_t offset,
               std::vector<uint8_t>& covered) {
  const uint32_t stored = cuteafd_mxfp4_stored_width(kHidden, intermediate);
  const bool compact = stored == intermediate && intermediate % 128;
  const uint32_t columns = kHidden / 8;
  for (uint32_t gate = 0; gate < 2; ++gate)
    for (uint32_t row = 0; row < intermediate; ++row)
      for (uint32_t col = 0; col < columns; ++col) {
        const uint64_t target = payload_index(gate * stored + row, col, 2 * stored,
                                              kHidden, stored, compact);
        const uint64_t global = uint64_t(gate * kFullIntermediate + offset + row) * columns + col;
        require(global < covered.size() && covered[global] == 0, "W13 source ownership overlaps");
        require(packed[target] == (gate ? w1 : w3)[uint64_t(row) * columns + col],
                "W13 packed word does not match its band source");
        covered[global] = 1;
      }
}

void claim_w2(const uint32_t* packed, const uint32_t* w2, uint32_t intermediate,
              uint32_t offset, std::vector<uint8_t>& covered) {
  const uint32_t stored = cuteafd_mxfp4_stored_width(kHidden, intermediate);
  const bool compact = stored == intermediate && intermediate % 128;
  const uint32_t columns = intermediate / 8;
  for (uint32_t row = 0; row < kHidden; ++row)
    for (uint32_t col = 0; col < columns; ++col) {
      const uint64_t target = payload_index(row, col, kHidden, stored, 0, compact);
      const uint64_t global = uint64_t(row) * (kFullIntermediate / 8) + offset / 8 + col;
      require(global < covered.size() && covered[global] == 0, "W2 source ownership overlaps");
      require(packed[target] == w2[uint64_t(row) * columns + col],
              "W2 packed word does not match its band source");
      covered[global] = 1;
    }
}
using mxfp4_repack::Shard;
using Planes = std::array<std::vector<uint8_t>, 4>;

// Independent direct pack of a TP band using the geometry test's source.
// Vary the S2 minima across K so a plain copy of shard row bases fails.
Planes direct_band(uint32_t first, uint32_t width) {
  constexpr size_t bytes = size_t(kFullIntermediate) * kHidden / 2;
  static const auto w1 = make_source(bytes, 11), w3 = make_source(bytes, 12),
                    w2 = make_source(bytes, 13),
                    scales = make_source(bytes / 16, 16);
  const auto down =
      band_cols(w2, kHidden, kFullIntermediate / 2, first / 2, width / 2);
  Planes out;
  out[0] = reference_pack(true, false, w3.data() + first * kHidden / 2,
                          w1.data() + first * kHidden / 2, width, kHidden,
                          width, width * kHidden / 4);
  out[2] = reference_pack(false, false, down.data(), nullptr, kHidden, width, 0,
                          width * kHidden / 8);
  for (int plane : {1, 3}) {
    const auto rows = plane == 1 ? 2 * width : kHidden;
    const auto groups = (plane == 1 ? kHidden : width) / 32;
    const auto tiles = (groups + 3) / 4;
    auto& data = out[plane];
    data.resize(rows * (2 * tiles + 1));
    for (uint32_t row = 0; row < rows; ++row) {
      auto exponent = [&](uint32_t group) {
        if (plane == 1)
          return 110u + (scales[(first + row % width) * groups + group] % 16) +
                 (row / width) * 3;
        const auto global = first / 32 + group;
        return 110u + global / 6 +
               scales[row * (kFullIntermediate / 32) + global] % 5;
      };
      unsigned low = 255;
      for (uint32_t i = 0; i < groups; ++i) low = std::min(low, exponent(i));
      data[rows * 2 * tiles + row] = low;
      const auto start = row / 256 * 256, height = std::min(256u, rows - start);
      for (uint32_t i = 0; i < groups; ++i) {
        const auto word = start * tiles + (i / 4) * height + row % 256;
        data[2 * word + (i % 4) / 2] |= (exponent(i) - low) << (4 * (i % 2));
      }
    }
  }
  return out;
}

Shard view(Planes& data, uint32_t first, uint32_t width) {
  Shard shard{first, width, {}, {}};
  for (int i = 0; i < 4; ++i) {
    shard.planes[i] = data[i].data();
    shard.bytes[i] = data[i].size();
  }
  return shard;
}

void exercise_repack(std::vector<Shard> inputs, Shard output, bool gpu) {
  if (gpu) {
    auto upload = [](Shard& shard) {
      for (int i = 0; i < 4; ++i) {
        auto host = shard.planes[i];
        check_cuda(cudaMalloc(&shard.planes[i], shard.bytes[i]),
                   "allocate plane");
        check_cuda(cudaMemcpy(shard.planes[i], host, shard.bytes[i],
                              cudaMemcpyHostToDevice),
                   "upload");
      }
    };
    for (auto& input : inputs) upload(input);
    auto dst = output;
    upload(dst);
    uint32_t* error;
    check_cuda(cudaMalloc(&error, 4), "allocate error");
    check_cuda(cudaMemset(error, 255, 4), "clear error");
    auto launch = [&] {
      return cuteafd_v41_repack_mxfp4_async(inputs.data(), inputs.size(), &dst,
                                            error, nullptr);
    };
    auto* saved_error = error;
    error = reinterpret_cast<uint32_t*>(dst.planes[2]);
    require(launch() == cudaErrorInvalidValue, "accepted overlapping error word");
    error = saved_error;
    auto invalid = inputs;
    invalid.resize(9, inputs.back());
    require(cuteafd_v41_repack_mxfp4_async(invalid.data(), 9, &dst, error,
                                             nullptr) == cudaErrorInvalidValue,
            "accepted too many sources");
    if (inputs.size() < 8) {
      auto tail = inputs.back();
      tail.first += tail.width;
      inputs.push_back(tail);
      require(launch() == cudaErrorInvalidValue, "accepted trailing shard");
      inputs.pop_back();
    }
    --dst.bytes[3];
    require(launch() == cudaErrorInvalidValue, "accepted short scale plane");
    ++dst.bytes[3];
    if (inputs.size() > 1) {
      inputs[1].first += 32;
      require(launch() == cudaErrorInvalidValue, "accepted TP gap");
      inputs[1].first -= 64;
      require(launch() == cudaErrorInvalidValue, "accepted TP overlap");
      inputs[1].first += 32;
    }
    auto* saved = dst.planes[0];
    dst.planes[0] = inputs[0].planes[0];
    require(launch() == cudaErrorInvalidValue, "accepted alias");
    dst.planes[0] = reinterpret_cast<uint8_t*>(UINTPTR_MAX - 15);
    require(launch() == cudaErrorInvalidValue, "accepted wrapping plane");
    dst.planes[0] = saved;
    require(launch() == cudaSuccess, "launch repack");
    uint32_t result;
    check_cuda(cudaMemcpy(&result, error, 4, cudaMemcpyDeviceToHost),
               "read error");
    require(result == UINT32_MAX, "unexpected scale span refusal");
    for (int i = 0; i < 4; ++i) {
      check_cuda(cudaMemcpy(output.planes[i], dst.planes[i], dst.bytes[i],
                            cudaMemcpyDeviceToHost),
                 "read plane");
    }
    if (inputs.size() > 1) {
      auto& s = inputs.front();
      const auto bases = s.planes[3] + s.bytes[3] - kHidden;
      check_cuda(cudaMemset(bases + 17, 190, 1), "force span overflow");
      require(launch() == cudaSuccess, "launch invalid span");
      check_cuda(cudaMemcpy(&result, error, 4, cudaMemcpyDeviceToHost),
                 "read span failure");
      require(result == 17, "joined scale overflow did not report row 17");
    }
    if (inputs.size() == 1) {
      // All deltas are 1 and the local span is zero. Only high > 255
      // can reject the non-canonical exponent in this row.
      const auto& s = inputs.front();
      const auto tiles = (s.width + 127) / 128;
      const auto bases = s.planes[3] + s.bytes[3] - kHidden;
      check_cuda(cudaMemset(bases + 9, 255, 1), "force exponent overflow");
      for (uint32_t t = 0; t < tiles; ++t) {
        auto offset = mxfp4_repack::code_offset(9, t, kHidden, tiles);
        check_cuda(cudaMemset(s.planes[3] + 2 * offset, 0x11, 2), "set deltas");
      }
      require(launch() == cudaSuccess, "launch invalid exponent");
      check_cuda(cudaMemcpy(&result, error, 4, cudaMemcpyDeviceToHost),
                 "read exponent failure");
      require(result == 9, "exponent overflow did not report row 9");
    }
    for (int i = 0; i < 4; ++i) {
      check_cuda(cudaFree(dst.planes[i]), "free plane");
      for (auto& s : inputs) check_cuda(cudaFree(s.planes[i]), "free source");
    }
    check_cuda(cudaFree(error), "free error");
    return;
  }
  using namespace mxfp4_repack;
  Plan p{kHidden, output, {}};
  std::copy(inputs.begin(), inputs.end(), p.src);
  for (uint32_t i = 0; i < output.bytes[0] / 4; ++i) weight<true>(p, i);
  for (uint32_t i = 0; i < output.bytes[2] / 4; ++i) weight<false>(p, i);
  for (uint32_t row = 0; row < 2 * output.width; ++row)
    for (uint32_t tile = 0; tile < kHidden / 128; ++tile)
      up_gate_scale(p, row, tile);
  for (uint32_t row = 0; row < kHidden; ++row) {
    unsigned low = 255;
    for (uint32_t i = 0; i < output.width / 32; ++i)
      low = std::min(low, down_scale(p, row, i));
    for (uint32_t tile = 0; tile < (output.width + 127) / 128; ++tile)
      store_down(p, row, tile, low);
  }
}

void round_trip(bool gpu) {
  for (const std::vector<uint32_t>& widths :
       std::vector<std::vector<uint32_t>>{{576, 576, 576, 576},
                                          {768, 768, 768},
                                          {512, 448, 448, 448, 448},
                                          std::vector<uint32_t>(6, 384),
                                          {352, 352, 320, 320, 320, 320, 320},
                                          std::vector<uint32_t>(8, 288)}) {
    std::vector<Planes> original(widths.size());
    std::vector<Shard> spark;
    uint32_t start = 0;
    for (unsigned i = 0; i < widths.size(); ++i) {
      original[i] = direct_band(start, widths[i]);
      spark.push_back(view(original[i], start, widths[i]));
      start += widths[i];
    }
    auto transfer = [&](const std::vector<Shard>& inputs, uint32_t offset,
                        uint32_t width, const Planes& expected) {
      std::vector<Shard> active;
      for (const auto& s : inputs)
        if (s.first + s.width > offset && s.first < offset + width)
          active.push_back(s);
      Planes actual;
      for (int i = 0; i < 4; ++i) actual[i].resize(expected[i].size(), 0xa5);
      exercise_repack(active, view(actual, offset, width), gpu);
      require(actual == expected,
              "MXFP4 TP repack mismatch at " + std::to_string(offset));
      return actual;
    };
    for (uint32_t cards : {1u, 2u}) {
      std::vector<Planes> resident(cards);
      std::vector<Shard> rtx;
      const auto width = kFullIntermediate / cards;
      for (uint32_t rank = 0; rank < cards; ++rank) {
        resident[rank] = transfer(spark, rank * width, width,
                                  direct_band(rank * width, width));
        rtx.push_back(view(resident[rank], rank * width, width));
      }
      for (unsigned i = 0; i < widths.size(); ++i)
        transfer(rtx, spark[i].first, widths[i], original[i]);
    }
  }
  std::puts("MXFP4 coded TP round trips passed");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--repack-cpu") {
    require(cuteafd_v41_repack_mxfp4_async(nullptr, 0, nullptr, nullptr, nullptr)
                == CUTEAFD_EXPERT_HIDDEN_NOT_SET, "repack accepted unset width");
    require(cuteafd_set_expert_hidden(kHidden) == cudaSuccess, "set expert hidden");
    require(cuteafd_v41_repack_mxfp4_async(nullptr, 0, nullptr, nullptr, nullptr)
                == cudaErrorInvalidValue, "repack accepted missing descriptors");
    round_trip(false);
    return 0;
  }
  int devices = 0;
  const bool required = std::getenv("CUTEAFD_REQUIRE_CUDA") != nullptr;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    if (required) {
      std::fprintf(stderr,
                   "v41 expert pack geometry selftest: CUTEAFD_REQUIRE_CUDA is set "
                   "but no CUDA device is present\n");
      return 1;
    }
    std::printf("v41 expert pack geometry selftest: no CUDA device, skipping\n");
    return 77;
  }
  check_cuda(cudaSetDevice(0), "cudaSetDevice");
  require(cuteafd_set_expert_hidden(kHidden) == cudaSuccess,
          "set expert hidden");
  round_trip(true);

  const uint64_t full_weight_bytes = uint64_t(kFullIntermediate) * kHidden / 2;
  const uint64_t full_scale_bytes = full_weight_bytes / 16;
  const std::vector<uint8_t> full_w1 = make_source(full_weight_bytes, 11);
  const std::vector<uint8_t> full_w3 = make_source(full_weight_bytes, 12);
  const std::vector<uint8_t> full_w2 = make_source(full_weight_bytes, 13);
  const std::vector<uint8_t> full_s1 = make_source(full_scale_bytes, 14);
  const std::vector<uint8_t> full_s3 = make_source(full_scale_bytes, 15);
  const std::vector<uint8_t> full_s2 = make_source(full_scale_bytes, 16);

  // Union coverage over the four band cases in the un-padded global layouts.
  // W13 has two logical halves (up then gate): 2*2304 rows x 640 words.
  std::vector<uint8_t> w13_covered(size_t(2) * kFullIntermediate * (kHidden / 8), 0);
  std::vector<uint8_t> w2_covered(size_t(kHidden) * (kFullIntermediate / 8), 0);

  for (const Case& item : kCases) {
    const uint32_t intermediate = item.intermediate;
    const std::string name = item.name;
    uint64_t sizes[4] = {};
    require(cuteafd_expert_packed_sizes(intermediate, sizes) == cudaSuccess,
            name + ": packer rejected the extent");

    const uint64_t weight_bytes = uint64_t(intermediate) * kHidden / 2;
    const uint64_t scale_bytes = weight_bytes / 16;
    const std::vector<uint8_t> w1 = band_rows(full_w1, item.offset, intermediate, kHidden / 2);
    const std::vector<uint8_t> w3 = band_rows(full_w3, item.offset, intermediate, kHidden / 2);
    const std::vector<uint8_t> s1 = band_rows(full_s1, item.offset, intermediate, kHidden / 32);
    const std::vector<uint8_t> s3 = band_rows(full_s3, item.offset, intermediate, kHidden / 32);
    const std::vector<uint8_t> w2 = band_cols(full_w2, kHidden, kFullIntermediate / 2,
                                             item.offset / 2, intermediate / 2);
    const std::vector<uint8_t> s2 = band_cols(full_s2, kHidden, kFullIntermediate / 32,
                                             item.offset / 32, intermediate / 32);
    require(w1.size() == weight_bytes && s2.size() == scale_bytes,
            name + ": band slice extents are wrong");

    const uint8_t* sources[6] = {w1.data(), w3.data(), w2.data(),
                                 s1.data(), s3.data(), s2.data()};
    uint8_t* destinations[4] = {};
    for (int i = 0; i < 4; ++i)
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&destinations[i]), sizes[i]),
                 "cudaMalloc destination");
    require(cuteafd_pack_expert_async(sources, destinations, intermediate,
                                         nullptr) == cudaSuccess,
            name + ": pack launch failed");
    check_cuda(cudaStreamSynchronize(nullptr), "synchronize");

    const uint32_t kernel_intermediate = cuteafd_mxfp4_stored_width(kHidden, intermediate);
    std::vector<uint8_t> expected_w13 = reference_pack(
        /*gated=*/true, /*scales=*/false, w3.data(), w1.data(), intermediate,
        kHidden, kernel_intermediate, sizes[0] / 4);
    std::vector<uint8_t> expected_s13 = reference_pack(
        /*gated=*/true, /*scales=*/true, s3.data(), s1.data(), intermediate,
        kHidden, kernel_intermediate, sizes[1]);
    std::vector<uint8_t> expected_w2 = reference_pack(
        /*gated=*/false, /*scales=*/false, w2.data(), nullptr, kHidden,
        intermediate, 0, sizes[2] / 4);
    std::vector<uint8_t> expected_s2 = reference_pack(
        /*gated=*/false, /*scales=*/true, s2.data(), nullptr, kHidden,
        intermediate, 0, sizes[3]);
    const std::vector<uint8_t>* expected[4] = {&expected_w13, &expected_s13,
                                               &expected_w2, &expected_s2};

    std::array<std::vector<uint8_t>, 4> actual;
    for (int i = 0; i < 4; ++i) {
      actual[i].resize(sizes[i]);
      check_cuda(cudaMemcpy(actual[i].data(), destinations[i], sizes[i],
                            cudaMemcpyDeviceToHost),
                 "copy destination");
      for (size_t byte = 0; byte < actual[i].size(); ++byte)
        if (actual[i][byte] != (*expected[i])[byte]) {
          std::fprintf(stderr,
                       "%s destination %d byte %zu actual=%02x expected=%02x\n",
                       name.c_str(), i, byte, actual[i][byte], (*expected[i])[byte]);
          std::exit(1);
        }
      check_cuda(cudaFree(destinations[i]), "cudaFree destination");
    }

    std::printf("%-8s intermediate=%-4u kernel=%-4u w13=%llu s13=%llu w2=%llu s2=%llu\n",
                name.c_str(), intermediate, kernel_intermediate,
                static_cast<unsigned long long>(sizes[0]),
                static_cast<unsigned long long>(sizes[1]),
                static_cast<unsigned long long>(sizes[2]),
                static_cast<unsigned long long>(sizes[3]));

    // TP4 four-rank logical partition: the four 576-wide bands must claim every
    // un-padded global word exactly once, and each packed word must equal the
    // band's own source word.
    if (name.rfind("band4/", 0) == 0) {
      claim_w13(reinterpret_cast<const uint32_t*>(actual[0].data()),
                reinterpret_cast<const uint32_t*>(w3.data()),
                reinterpret_cast<const uint32_t*>(w1.data()), intermediate, item.offset,
                w13_covered);
      claim_w2(reinterpret_cast<const uint32_t*>(actual[2].data()),
               reinterpret_cast<const uint32_t*>(w2.data()), intermediate, item.offset,
               w2_covered);
    }
  }

  size_t missing_w13 = 0;
  for (uint8_t value : w13_covered) missing_w13 += (value == 0);
  size_t missing_w2 = 0;
  for (uint8_t value : w2_covered) missing_w2 += (value == 0);
  require(missing_w13 == 0 && missing_w2 == 0,
          "band4 partition left " + std::to_string(missing_w13) + " W13 and " +
              std::to_string(missing_w2) + " W2 words uncovered");
  std::printf("band4 partition: %zu W13 + %zu W2 words covered exactly once\n",
              w13_covered.size(), w2_covered.size());

  std::printf("v41 expert pack geometry selftest: ok (%zu geometries, aligned and compact exact storage)\n",
              sizeof(kCases) / sizeof(kCases[0]));
  return 0;
}
