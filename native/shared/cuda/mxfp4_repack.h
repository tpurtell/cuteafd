#pragma once
#include "cuteafd_experts.h"
#include "expert_pack_layout.h"

#ifdef __CUDACC__
#define MX_HD __host__ __device__
#else
#define MX_HD
#endif

namespace mxfp4_repack {
using Shard = cuteafd_mxfp4_shard_t;
struct Plan {
  uint32_t hidden;
  Shard dst, src[8];

  // Coverage and order are proved before launch. Each lookup stays in a
  // single shard because TP boundaries cannot split a K32 scale group.
  MX_HD const Shard& owner(uint32_t column) const {
    unsigned i = 0;
    while (column >= src[i].first + src[i].width) ++i;
    return src[i];
  }
};

// Forward lane map for the source. In aligned W13 a tile can straddle the
// up/gate boundary. Compact halves restart the N tile sequence independently.
MX_HD inline uint32_t word_offset(uint32_t row, uint32_t col, uint32_t rows,
                                  uint32_t k, uint32_t half, bool compact) {
  const uint32_t columns = k / 8;
  uint32_t start = 0;
  if (compact && half) {
    start = row / half * half;
    row %= half;
    rows = half;
  }
  const uint32_t n = compact ? 128 : 256;
  const uint32_t first = row / n * n;
  const uint32_t height = rows - first < n ? rows - first : n;
  return (start + first) * columns + (col / 16) * height * 16 +
         (col % 16 / 4) * height * 4 + (row % n / 32) * 128 + row % 8 * 16 +
         col % 4 * 4 + row % 32 / 8;
}

template <bool UpGate>
MX_HD inline void weight(const Plan& p, uint32_t index) {
  constexpr int plane = UpGate ? 0 : 2;
  const auto& d = p.dst;
  uint32_t row, col;
  cuteafd_expert_pack_layout_coordinates(
      index, UpGate ? d.width * 2 : p.hidden, UpGate ? p.hidden : d.width,
      UpGate ? d.width : 0, false, d.width % 128 != 0, &row, &col);
  const uint32_t global = d.first + (UpGate ? row % d.width : col * 8);
  const auto& s = p.owner(global);
  if (UpGate)
    row = (row / d.width) * s.width + (global - s.first);
  else
    col = (global - s.first) / 8;
  const uint32_t source = word_offset(row, col, UpGate ? s.width * 2 : p.hidden,
                                      UpGate ? p.hidden : s.width,
                                      UpGate ? s.width : 0, s.width % 128 != 0);
  reinterpret_cast<uint32_t*>(d.planes[plane])[index] =
      reinterpret_cast<const uint32_t*>(s.planes[plane])[source];
}

MX_HD inline uint32_t code_offset(uint32_t row, uint32_t tile, uint32_t rows,
                                  uint32_t tiles) {
  const uint32_t first = row / 256 * 256;
  const uint32_t height = rows - first < 256 ? rows - first : 256;
  return first * tiles + tile * height + row % 256;
}

// S13 retains the same K axis. Copy its codes and row bases verbatim.
MX_HD inline void up_gate_scale(const Plan& p, uint32_t row, uint32_t tile) {
  const auto& d = p.dst;
  const uint32_t global = d.first + row % d.width;
  const auto& s = p.owner(global);
  const uint32_t r = row / d.width * s.width + (global - s.first);
  const uint32_t tiles = p.hidden / 128;
  reinterpret_cast<uint16_t*>(
      d.planes[1])[code_offset(row, tile, 2 * d.width, tiles)] =
      reinterpret_cast<const uint16_t*>(
          s.planes[1])[code_offset(r, tile, 2 * s.width, tiles)];
  if (!tile)
    d.planes[1][4 * d.width * tiles + row] =
        s.planes[1][4 * s.width * tiles + r];
}

// S2 minima are local to the source TP band. Recover only the integer
// exponent, then form a new canonical base and deltas over destination K.
MX_HD inline unsigned down_scale(const Plan& p, uint32_t row, uint32_t group) {
  const uint32_t global = p.dst.first + group * 32;
  const auto& s = p.owner(global);
  const uint32_t local = (global - s.first) / 32;
  const uint32_t tiles = (s.width + 127) / 128;
  const auto code = reinterpret_cast<const uint16_t*>(
      s.planes[3])[code_offset(row, local / 4, p.hidden, tiles)];
  return s.planes[3][2 * p.hidden * tiles + row] +
         ((code >> (4 * (local % 4))) & 15);
}

MX_HD inline void store_down(const Plan& p, uint32_t row, uint32_t tile,
                             unsigned low) {
  const uint32_t tiles = (p.dst.width + 127) / 128;
  uint16_t code = 0;
  for (unsigned i = 0; i < 4 && tile * 4 + i < p.dst.width / 32; ++i)
    code |= (down_scale(p, row, tile * 4 + i) - low) << (4 * i);
  auto out = p.dst.planes[3];
  reinterpret_cast<uint16_t*>(out)[code_offset(row, tile, p.hidden, tiles)] =
      code;
  if (!tile) out[2 * p.hidden * tiles + row] = low;
}
}  // namespace mxfp4_repack
#undef MX_HD
