// CPU stand-ins for load-only native kernels, linked into the fake native DSO:
// the same shared rule the CUDA kernels run, executed sequentially.
#include <stdint.h>

#include "../../../../../native/shared/cuda/fp8_load_quant.h"
#include "../../../../../native/families/deepseek_v41/include/cuteafd_v41_live_rows.h"
#include "../../../../../native/shared/include/cuteafd_rdma_gpu_landing_probe.h"
#include "../../../../../native/shared/include/memory_failure.h"
#include "../../../../../native/shared/src/rdma_pci_topology.h"

#include <cmath>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>

// Mirror fp8_gemv.cu's per-row scales and 16x32 A-fragment packing.
// Allocation-only and lifetime tests retain the C fixture's no-math mode.
extern "C" int fixture_fp8_w8a16_pack(const void* source, void* packed, void* scales,
                                       int n, int k, int rule) {
  using namespace cuteafd_load_quant;
  if (!source || !packed || !scales || n <= 0 || k <= 0 || n % 16 || k % 128 || rule < 0 || rule > 2) return 1;
  const auto* w = static_cast<const uint16_t*>(source);
  auto* q = static_cast<uint8_t*>(packed);
  auto* scale = static_cast<float*>(scales);
  for (int r = 0; r < n; ++r) for (int kb = 0; kb < k / 128; ++kb) {
    float maximum = 0.0f;
    for (int c = 0; c < 128; ++c) maximum = fmax32(maximum, fabs32(bf16(w[size_t(r) * k + kb * 128 + c])));
    const float sa = amax_scale(maximum);
    const uint32_t bits = f32_bits(maximum);
    const int exponent = std::clamp(int(bits >> 23) - 135 + int((bits & 0x7FFFFFu) > 0x600000u), -126, 127);
    const float sp = maximum > 0 ? bits_f32(uint32_t(exponent + 127) << 23) : 1.0f;
    float chosen = rule == 1 ? sp : sa;
    if (rule == 2) {
      float ea[32] = {}, ep[32] = {};
      for (int lane = 0; lane < 32; ++lane) for (int j = 0; j < 4; ++j) {
        const float x = bf16(w[size_t(r) * k + kb * 128 + lane * 4 + j]);
        const float da = fsub(fmul(e4m3_value(e4m3(fdiv(x, sa))), sa), x);
        const float dp = fsub(fmul(e4m3_value(e4m3(fdiv(x, sp))), sp), x);
        ea[lane] = fadd(ea[lane], fmul(da, da));
        ep[lane] = fadd(ep[lane], fmul(dp, dp));
      }
      for (int offset = 16; offset; offset >>= 1) {
        float next_a[32], next_p[32];
        for (int lane = 0; lane < 32; ++lane) {
          next_a[lane] = fadd(ea[lane], ea[lane ^ offset]);
          next_p[lane] = fadd(ep[lane], ep[lane ^ offset]);
        }
        memcpy(ea, next_a, sizeof(ea)); memcpy(ep, next_p, sizeof(ep));
      }
      chosen = ep[0] < ea[0] ? sp : sa;
    }
    scale[size_t(r) * (k / 128) + kb] = chosen;
  }
  for (int rt = 0; rt < n / 16; ++rt) for (int kb = 0; kb < k / 128; ++kb)
    for (int kt = 0; kt < 4; ++kt) for (int lane = 0; lane < 32; ++lane) {
      const int g = lane / 4, c = lane % 4 * 2;
      const size_t at = ((size_t(rt) * (k / 32) + kb * 4 + kt) * 32 + lane) * 16;
      for (int step = 0; step < 2; ++step) for (int j = 0; j < 8; ++j) {
        const int row = rt * 16 + g + ((j % 4 >= 2) ? 8 : 0);
        const int col = kb * 128 + kt * 32 + step * 16 + c + (j >= 4 ? 8 : 0) + j % 2;
        q[at + step * 8 + j] = e4m3(fdiv(bf16(w[size_t(row) * k + col]), scale[size_t(row) * (k / 128) + kb]));
      }
    }
  return 0;
}

// Preserve the warp's accumulation/reduction order for deferred-load tests.
static int32_t markov_norms(const void* source, void* output, int32_t rows, int32_t cols, bool slack) {
  if (!source || !output || rows < 1 || cols != (slack ? 512 : 256)) return 1;
  const auto* values = static_cast<const uint16_t*>(source);
  for (int32_t r = 0; r < rows; ++r) {
    float lanes[32] = {};
    for (int32_t lane = 0; lane < 32; ++lane)
      for (int32_t c = lane; c < cols; c += 32) {
        const uint32_t bits = uint32_t(values[int64_t(r) * cols + c]) << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        lanes[lane] = std::fma(value, value, lanes[lane]);
      }
    for (int32_t offset = 16; offset; offset >>= 1) {
      float next[32];
      for (int32_t lane = 0; lane < 32; ++lane) next[lane] = lanes[lane] + lanes[lane ^ offset];
      memcpy(lanes, next, sizeof(lanes));
    }
    const float norm = std::sqrt(lanes[0]);
    static_cast<float*>(output)[r] = slack ? std::fma(norm, 1.0001f, 1e-6f) : norm;
  }
  return 0;
}

extern "C" int32_t cuteafd_glmf_dspark_markov_norms(const void* source, void* output, int32_t rows,
                                                  int32_t cols, void* stream) {
  (void)stream;
  return markov_norms(source, output, rows, cols, false);
}

// Mirror ml4_dspark.cu's partials, argmax, state/embedding and joint buffers.
extern "C" uint64_t cuteafd_ml4_dspark_markov_workspace(int32_t sequences, int32_t block) {
  return uint64_t(sequences) * 296 * 8 + uint64_t(sequences) * block * 4 +
      uint64_t(sequences) * 512 * 4 + uint64_t(sequences) * 1536 * 4;
}

extern "C" int32_t cuteafd_ml4_dspark_markov_norms(const void* source, void* output, int32_t rows,
                                                 int32_t cols, void* stream) {
  (void)stream;
  return markov_norms(source, output, rows, cols, true);
}

// The block drafter's draft pass (Mistral Large 4) only has to run here, for the tests that pin what it launches:
// these three check their operands and compute nothing.
extern "C" int32_t cuteafd_glmf_dspark_add_rmsnorm(const void* residual, const void* delta, const void* w,
                                                 void* residual_out, void* normalized, int32_t rows,
                                                 int32_t width, float eps, void* stream) {
  (void)eps; (void)stream;
  return !residual || !delta || !w || !residual_out || !normalized || rows < 1 || width < 1;
}

extern "C" int32_t cuteafd_cuda_logits_softcap_f32_async(float* logits, size_t rows, size_t vocab, size_t stride,
                                                       float cap, void* stream) {
  (void)stream;
  return !logits || rows < 1 || vocab < 1 || stride < vocab || !(cap > 0.0f);
}

extern "C" int32_t cuteafd_ml4_dspark_markov(const void* logits, const void* hidden, const void* embedding,
                                           const void* joint_w, const void* joint_b, const void* output,
                                           const void* norms, const void* anchors, void* drafts, void* workspace,
                                           int32_t sequences, int32_t block, int32_t vocab, int32_t rank,
                                           int32_t hidden_width, void* stream) {
  (void)stream;
  return !logits || !hidden || !embedding || !joint_w || !joint_b || !output || !norms || !anchors || !drafts ||
      !workspace || sequences < 1 || block < 1 || vocab < 1 || rank < 1 || hidden_width < 1;
}

extern "C" int32_t cuteafd_fp8_load_quant(const void* jobs, int32_t count, void* stream) {
  (void)stream;
  if (count < 0) return 1;
  const auto* list = static_cast<const cuteafd_load_quant::Job*>(jobs);
  for (int32_t i = 0; i < count; ++i) cuteafd_load_quant::run_job(list[i]);
  return 0;
}

extern "C" int32_t cuteafd_fp8_load_quant_abi(uint64_t* job_bytes, uint64_t* segment_bytes, uint64_t* max_cols) {
  *job_bytes = sizeof(cuteafd_load_quant::Job);
  *segment_bytes = sizeof(cuteafd_load_quant::Segment);
  *max_cols = 512 * 128;
  return 0;
}

extern "C" int32_t cuteafd_load_widen_bf16_f32(const void* src, void* dst, int64_t n, void* stream) {
  (void)stream;
  for (int64_t i = 0; i < n; ++i)
    static_cast<uint32_t*>(dst)[i] = cuteafd_load_quant::widen_bf16(static_cast<const uint16_t*>(src)[i]);
  return 0;
}

extern "C" int32_t cuteafd_load_narrow_f32_bf16(const void* src, void* dst, int64_t n, int32_t sms, void* stream) {
  (void)stream;
  if (n < 1 || sms < 1) return 1;
  for (int64_t i = 0; i < n; ++i)
    static_cast<uint16_t*>(dst)[i] = cuteafd_load_quant::narrow_f32(static_cast<const uint32_t*>(src)[i]);
  return 0;
}

extern "C" int32_t cuteafd_cuda_f32_to_bf16_async(const float* src, uint16_t* dst, size_t count, void* stream) {
  (void)stream;
  if (!src || !dst || count == 0) return 1;
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits;
    memcpy(&bits, src + i, sizeof(bits));
    dst[i] = cuteafd_load_quant::narrow_f32(bits);
  }
  return 0;
}

extern "C" int32_t cuteafd_load_narrow_i64_i32(const void* src, void* dst, int64_t n,
                                               uint32_t* invalid, void* stream) {
  (void)stream;
  if (!src || !dst || !invalid || n < 1) return 1;
  for (int64_t i = 0; i < n; ++i)
    if (!cuteafd_load_quant::narrow_i64(static_cast<const int64_t*>(src)[i], static_cast<int32_t*>(dst) + i))
      *invalid = 1;
  return 0;
}

extern "C" int32_t cuteafd_bf16_f32_add_async(const uint16_t* rank0, const uint16_t* rank1,
                                              float* dst, size_t n, int32_t sms, void* stream) {
  (void)stream;
  if (n < 1 || sms < 1) return 1;
  for (size_t i = 0; i < n; ++i)
    dst[i] = cuteafd_load_quant::partial_add_bf16_f32(rank0[i], rank1[i]);
  return 0;
}

extern "C" int32_t cuteafd_load_kvb_absorb(const void* kv_b, void* uk, void* uv, int64_t h0, int64_t heads,
                                           int64_t nope, int64_t v, int64_t lat, void* stream) {
  (void)stream;
  const auto* source = static_cast<const uint16_t*>(kv_b);
  for (int64_t i = 0; i < heads * lat * nope; ++i)
    static_cast<uint16_t*>(uk)[i] = cuteafd_load_quant::absorb_uk(source, h0, nope, v, lat, i);
  for (int64_t i = 0; i < heads * v * lat; ++i)
    static_cast<uint16_t*>(uv)[i] = cuteafd_load_quant::absorb_uv(source, h0, nope, v, lat, i);
  return 0;
}

// The rule of `absorb_transposed_kernel` in fp8_load_quant.cu.
extern "C" int32_t cuteafd_load_kvb_absorb_transposed(const void* kv_b, void* uk, void* uv, int64_t heads,
                                                      int64_t nope, int64_t v, int64_t lat, void* stream) {
  (void)stream;
  const auto* source = static_cast<const uint16_t*>(kv_b);
  for (int64_t h = 0; h < heads; ++h) for (int64_t c = 0; c < lat; ++c) for (int64_t r = 0; r < nope + v; ++r) {
    const uint16_t value = source[c * heads * (nope + v) + h * (nope + v) + r];
    if (r < nope) static_cast<uint16_t*>(uk)[(h * lat + c) * nope + r] = value;
    else static_cast<uint16_t*>(uv)[(h * v + r - nope) * lat + c] = value;
  }
  return 0;
}

extern "C" int32_t cuteafd_load_kvb_split_fp8(const void* kv_b, const void* grid, void* uk, void* uk_scale, void* uv,
                                              void* uv_scale, int64_t row0, int64_t heads, int64_t nope, int64_t v,
                                              int64_t lat, void* stream) {
  (void)stream;
  namespace lq = cuteafd_load_quant;
  const auto* q = static_cast<const uint8_t*>(kv_b);
  const auto* g = static_cast<const float*>(grid);
  for (int64_t i = 0; i < heads * lat * nope; ++i) static_cast<uint8_t*>(uk)[i] = lq::absorb_uk_fp8(q, 0, nope, v, lat, i);
  for (int64_t i = 0; i < heads * v * lat; ++i) static_cast<uint8_t*>(uv)[i] = lq::absorb_uv_fp8(q, 0, nope, v, lat, i);
  for (int64_t i = 0; i < heads * lat * (nope / 64); ++i)
    static_cast<float*>(uk_scale)[i] = lq::absorb_uk_scale(g, row0, nope, v, lat, i);
  for (int64_t i = 0; i < heads * v * (lat / 64); ++i)
    static_cast<float*>(uv_scale)[i] = lq::absorb_uv_scale(g, row0, nope, v, lat, i);
  return 0;
}

extern "C" int32_t cuteafd_load_bf16_product_f32(const void* a, const void* b, void* dst, int64_t n, void* stream) {
  (void)stream;
  for (int64_t i = 0; i < n; ++i)
    static_cast<uint32_t*>(dst)[i] = cuteafd_load_quant::product_bf16_f32(static_cast<const uint16_t*>(a)[i],
                                                                          static_cast<const uint16_t*>(b)[i]);
  return 0;
}

extern "C" int32_t cuteafd_load_trellis_tiles(const void* src, void* dst, int64_t rows, int64_t k0, int64_t tiles,
                                              int64_t tile_bytes, int32_t side, int64_t k16, void* stream) {
  (void)stream;
  if (rows < 1 || k0 < 0 || tiles < 1 || tile_bytes < 16 || tile_bytes % 16 != 0 || (side != 0 && side != 1)
      || k0 + rows > k16 || tiles % 8 != 0) return 1;
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t c = 0; c < tiles; ++c)
      memcpy(static_cast<uint8_t*>(dst) + cuteafd_load_quant::trellis_tile(side, k0 + r, c, tiles, k16) * tile_bytes,
             static_cast<const uint8_t*>(src) + (r * tiles + c) * tile_bytes, size_t(tile_bytes));
  return 0;
}

#include "../../../../../native/shared/cuda/load_scale_gather.h"

extern "C" int32_t cuteafd_load_scale_gather(const void* grid, const void* index, void* row_major, void* k_major,
                                             int64_t rows, int64_t kb, int64_t grid_cols, int64_t col0, void* stream) {
  (void)stream;
  if (!grid || !index || rows < 1 || kb < 1 || col0 < 0 || col0 + kb > grid_cols || (!row_major && !k_major)) return 1;
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t b = 0; b < kb; ++b) {
      const float v = cuteafd_scale_gather::gathered(static_cast<const float*>(grid),
          static_cast<const uint32_t*>(index), grid_cols, col0, r, b);
      if (row_major) static_cast<float*>(row_major)[r * kb + b] = v;
      if (k_major) static_cast<float*>(k_major)[b * rows + r] = v;
    }
  return 0;
}

// Allocation-only workspace contracts (one synthetic SM); no draft math runs.
static uint64_t fixture_align256(uint64_t n) { return (n + 255) / 256 * 256; }
extern "C" size_t cuteafd_fp8_linear_workspace(int32_t rows, int32_t k, int32_t n, int32_t mode) {
  if (n < 16 || k < 128 || mode < 0 || mode > 2) return 0;
  const int tiles = n / 16, blocks = k / 128;
  const int wanted = std::min(std::max((16 + tiles - 1) / tiles, 1), blocks);
  const int per_split = (blocks + wanted - 1) / wanted;
  const int splits = (blocks + per_split - 1) / per_split;
  const int cap = mode == 0 ? 64 : 128;
  return fixture_align256(2 * cap * 4) + fixture_align256((k + 255) / 256 * cap * 4)
      + fixture_align256(uint64_t(k) * cap * 2)
      + (mode == 2 ? fixture_align256(k / 128 * cap * 4) : 0)
      + (splits > 1 ? fixture_align256(uint64_t(splits) * std::min(rows, cap) * n * 4) : 0);
}
extern "C" size_t cuteafd_fp8_w8a16_workspace(int32_t rows, int32_t k, int32_t n) {
  return cuteafd_fp8_linear_workspace(rows, k, n, 0);
}
extern "C" size_t cuteafd_packed_head_workspace(int32_t rows, int32_t k, int32_t n) {
  if (rows <= 0 || n < 16 || k < 128 || n % 16 != 0 || k % 128 != 0) return 0;
  const int tiles = n / 16, blocks = k / 128;
  const int wanted = std::min(std::max((16 + tiles - 1) / tiles, 1), blocks);
  const int per_split = (blocks + wanted - 1) / wanted;
  const int splits = (blocks + per_split - 1) / per_split;
  return fixture_align256(uint64_t(k) * 64 * 2)
      + (splits > 1 ? fixture_align256(uint64_t(splits) * std::min(rows, 64) * n * 4) : 0);
}
static uint64_t fixture_draft_attention(int sequences, int kv_heads, int max_keys, int dim) {
  const int partitions = std::min((max_keys + 31) / 32, (2 + kv_heads * 2 - 1) / (kv_heads * 2));
  const int scalar = (std::min(max_keys, 1040) + 127) / 128 * (dim == 64 ? 32 : 16);
  return uint64_t(sequences) * kv_heads * std::max(2 * partitions * 32, scalar) * (dim + 2) * 4;
}
extern "C" uint64_t cuteafd_glm_dflash_attention_workspace(int32_t sequences, int32_t kv_heads, int32_t max_keys) {
  return fixture_draft_attention(sequences, kv_heads, max_keys, 128);
}
extern "C" uint64_t cuteafd_glm_dflash_attention_workspace_d64(int32_t sequences, int32_t kv_heads, int32_t max_keys) {
  return fixture_draft_attention(sequences, kv_heads, max_keys, 64);
}
extern "C" uint64_t cuteafd_glm_dflash_topk_workspace(int32_t rows) { return uint64_t(rows) * 64 * 16 * 8; }

// Independent sequential implementation of the exact packed-head planes.
extern "C" int fixture_packed_head_pack(const void* source, void* const* planes,
                                         int64_t capacity, int n, int k, void* status) {
  if (!source || !planes || !status || n <= 0 || n % 16 || k <= 0 || k % 128 || capacity < 0) return 1;
  const auto* w = static_cast<const uint16_t*>(source);
  auto* coarse = static_cast<uint8_t*>(planes[0]);
  auto* fine = static_cast<uint32_t*>(planes[1]);
  auto* bases = static_cast<uint8_t*>(planes[2]);
  auto* row_ptr = static_cast<uint32_t*>(planes[3]);
  auto* columns = static_cast<uint32_t*>(planes[4]);
  auto* values = static_cast<uint16_t*>(planes[5]);
  auto* words = static_cast<uint64_t*>(status);
  memset(fine, 0, size_t(n) * k / 2);
  words[0] = words[1] = words[3] = 0; words[2] = UINT64_MAX;
  row_ptr[0] = 0;
  for (int r = 0; r < n; ++r) {
    int histogram[256] = {}, best = -1, base = 0;
    for (int c = 0; c < k; ++c) ++histogram[(w[size_t(r) * k + c] >> 7) & 255];
    for (int e = 0; e <= 240; ++e) {
      int count = 0;
      for (int i = 0; i < 16; ++i) count += histogram[e + i];
      if (count > best) { best = count; base = e; }
    }
    bases[r] = uint8_t(base);
    uint64_t row_exceptions = 0;
    for (int c = 0; c < k; ++c) {
      const uint16_t bits = w[size_t(r) * k + c];
      const int exponent = (bits >> 7) & 255;
      uint16_t coded = bits;
      if (exponent < base || exponent >= base + 16) {
        coded = uint16_t((bits & 0x8000) | (exponent < base ? base << 7 : ((base + 15) << 7) | 127));
        if (words[0] < uint64_t(capacity)) { columns[words[0]] = uint32_t(c); values[words[0]] = bits; }
        ++words[0]; ++row_exceptions;
      }
      const int within = c & 7, j = ((c >> 3) & 1) * 2 + ((r >> 3) & 1);
      const size_t lane = (r & 7) * 4 + (within >> 1);
      const size_t index = ((size_t(r >> 4) * (k / 32) + (c >> 5)) * 32 + lane);
      const int step = (c >> 4) & 1, h = within & 1;
      coarse[index * 16 + step * 8 + j * 2 + h] = uint8_t(((coded >> 8) & 128)
          | ((((coded >> 7) & 255) - base) << 3) | ((coded >> 4) & 7));
      fine[index * 2 + step] |= uint32_t(coded & 15) << (4 * j + 16 * h);
    }
    row_ptr[r + 1] = uint32_t(words[0]);
    words[3] = std::max(words[3], row_exceptions);
  }
  if (words[0] > uint64_t(capacity)) { words[1] = uint64_t(n); words[2] = 0; }
  return 0;
}

// The host check every V4.1 *_live wrapper runs, against one written range.
extern "C" int fixture_v41_live_ptr_ok(const uint32_t* live, const void* written, uint64_t bytes) {
  return cuteafd_v41_live_ptr_ok(live, {{written, bytes}}) ? 1 : 0;
}

extern "C" int cuteafd_cuda_get_device(int* device);

namespace {
struct FixtureGpuLandingEntry {
  bool configured = false;
  cuteafd_rdma_gpu_landing_probe_t probe = {};
  int return_status = 0;
};

std::mutex g_fixture_gpu_landing_mutex;
FixtureGpuLandingEntry g_fixture_gpu_landing[8];
size_t g_fixture_gpu_landing_calls = 0;

void fixture_copy_cstr(char* dst, size_t dst_len, const char* src) {
  if (dst == nullptr || dst_len == 0) return;
  if (src == nullptr) {
    dst[0] = '\0';
    return;
  }
  const size_t n = std::min(dst_len - 1, std::strlen(src));
  std::memcpy(dst, src, n);
  dst[n] = '\0';
}
}  // namespace

extern "C" void fixture_configure_gpu_landing_probe(
    int cuda_device, const cuteafd_rdma_gpu_landing_probe_t* probe, int return_status) {
  std::lock_guard<std::mutex> lock(g_fixture_gpu_landing_mutex);
  if (cuda_device < 0 || cuda_device >= 8) return;
  if (probe == nullptr) {
    g_fixture_gpu_landing[cuda_device] = {};
    return;
  }
  g_fixture_gpu_landing[cuda_device].configured = true;
  g_fixture_gpu_landing[cuda_device].probe = *probe;
  g_fixture_gpu_landing[cuda_device].return_status = return_status;
}

extern "C" size_t fixture_gpu_landing_probe_calls(void) {
  std::lock_guard<std::mutex> lock(g_fixture_gpu_landing_mutex);
  return g_fixture_gpu_landing_calls;
}

extern "C" int cuteafd_rdma_gpu_landing_probe(const char* device_name, uint32_t port_num,
                                              uint32_t gid_index, size_t bytes,
                                              uint32_t iterations,
                                              cuteafd_rdma_gpu_landing_probe_t* out) {
  (void)port_num;
  (void)gid_index;
  (void)bytes;
  (void)iterations;
  if (out == nullptr) return 1;
  std::memset(out, 0, sizeof(*out));
  out->cuda_device = -1;
  out->writes_ordering = -1;
  int cuda_device = 0;
  if (cuteafd_cuda_get_device(&cuda_device) != 0) {
    fixture_copy_cstr(out->status, sizeof(out->status), "fixture CUDA unavailable");
    return 3;
  }
  std::lock_guard<std::mutex> lock(g_fixture_gpu_landing_mutex);
  ++g_fixture_gpu_landing_calls;
  if (cuda_device >= 0 && cuda_device < 8 && g_fixture_gpu_landing[cuda_device].configured) {
    *out = g_fixture_gpu_landing[cuda_device].probe;
    if (out->cuda_device < 0) out->cuda_device = cuda_device;
    if (out->device_name[0] == '\0' && device_name != nullptr) {
      fixture_copy_cstr(out->device_name, sizeof(out->device_name), device_name);
    }
    return g_fixture_gpu_landing[cuda_device].return_status;
  }
  out->cuda_device = cuda_device;
  out->dma_buf_supported = 1;
  out->gpudirect_rdma_supported = 1;
  out->writes_ordering = 100;
  out->registered = 1;
  out->gpu_gbps = 19.6;
  out->host_gbps = 52.4;
  fixture_copy_cstr(out->device_name, sizeof(out->device_name),
                    device_name != nullptr ? device_name : "");
  fixture_copy_cstr(out->status, sizeof(out->status), "fixture dma-buf landing verified");
  out->can_flush_remote_writes = 0;
  out->flush_writes_options = 0;
  out->same_root_complex = 0;
  fixture_copy_cstr(out->rdma_root_bus, sizeof(out->rdma_root_bus), "pci0000:00");
  fixture_copy_cstr(out->gpu_root_bus, sizeof(out->gpu_root_bus), "pci0000:10");
  return 0;
}

extern "C" void fixture_gpu_landing_probe_layout(size_t* size_out, size_t offsets_out[14]) {
  if (size_out != nullptr) *size_out = sizeof(cuteafd_rdma_gpu_landing_probe_t);
  if (offsets_out == nullptr) return;
  offsets_out[0] = offsetof(cuteafd_rdma_gpu_landing_probe_t, cuda_device);
  offsets_out[1] = offsetof(cuteafd_rdma_gpu_landing_probe_t, dma_buf_supported);
  offsets_out[2] = offsetof(cuteafd_rdma_gpu_landing_probe_t, gpudirect_rdma_supported);
  offsets_out[3] = offsetof(cuteafd_rdma_gpu_landing_probe_t, writes_ordering);
  offsets_out[4] = offsetof(cuteafd_rdma_gpu_landing_probe_t, registered);
  offsets_out[5] = offsetof(cuteafd_rdma_gpu_landing_probe_t, gpu_gbps);
  offsets_out[6] = offsetof(cuteafd_rdma_gpu_landing_probe_t, host_gbps);
  offsets_out[7] = offsetof(cuteafd_rdma_gpu_landing_probe_t, device_name);
  offsets_out[8] = offsetof(cuteafd_rdma_gpu_landing_probe_t, status);
  offsets_out[9] = offsetof(cuteafd_rdma_gpu_landing_probe_t, can_flush_remote_writes);
  offsets_out[10] = offsetof(cuteafd_rdma_gpu_landing_probe_t, flush_writes_options);
  offsets_out[11] = offsetof(cuteafd_rdma_gpu_landing_probe_t, same_root_complex);
  offsets_out[12] = offsetof(cuteafd_rdma_gpu_landing_probe_t, rdma_root_bus);
  offsets_out[13] = offsetof(cuteafd_rdma_gpu_landing_probe_t, gpu_root_bus);
}

extern "C" void fixture_extract_pci_root_bus(const char* sysfs_realpath, char* out,
                                             size_t out_len) {
  const std::string bus =
      cuteafd::extract_pci_root_bus(sysfs_realpath != nullptr ? sysfs_realpath : "");
  fixture_copy_cstr(out, out_len, bus.c_str());
}

extern "C" void fixture_normalize_pci_bus_id(const char* raw_bdf, char* out, size_t out_len) {
  const std::string bdf = cuteafd::normalize_pci_bus_id(raw_bdf != nullptr ? raw_bdf : "");
  fixture_copy_cstr(out, out_len, bdf.c_str());
}

extern "C" int fixture_resolve_rdma_gpu_root_topology(const char* sysfs_root,
                                                      const char* rdma_device,
                                                      const char* gpu_pci_bus_id,
                                                      char* rdma_root_bus_out,
                                                      size_t rdma_root_bus_len,
                                                      char* gpu_root_bus_out,
                                                      size_t gpu_root_bus_len) {
  const cuteafd::PciRootTopology topology = cuteafd::resolve_rdma_gpu_root_topology(
      rdma_device != nullptr ? rdma_device : "",
      gpu_pci_bus_id != nullptr ? gpu_pci_bus_id : "",
      sysfs_root != nullptr ? sysfs_root : "");
  fixture_copy_cstr(rdma_root_bus_out, rdma_root_bus_len, topology.rdma_root_bus.c_str());
  fixture_copy_cstr(gpu_root_bus_out, gpu_root_bus_len, topology.gpu_root_bus.c_str());
  return topology.same_root_complex ? 1 : 0;
}

extern "C" int fixture_tracked_alloc_ptr(size_t bytes, int space, void** out_ptr) {
  if (!out_ptr || bytes == 0) return 1;
  *out_ptr = nullptr;
  auto raw_alloc = [&]() -> int {
    void* p = ::malloc(bytes);
    if (!p) return 2;
    *out_ptr = p;
    return 0;
  };
  return CUTEAFD_TRACK_ALLOC("fixtureMalloc", out_ptr, bytes, space,
      CUTEAFD_MEMORY_KIND_WORKSPACE, "fixture/native-tracked", raw_alloc());
}

extern "C" int fixture_tracked_free_ptr(void* ptr, int fail_free,
                                        void (*during_free)(uintptr_t, void*), void* ctx) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  auto raw_free = [&]() -> int {
    if (fail_free != 0) return fail_free;
    ::free(ptr);
    if (during_free && addr != 0) during_free(addr, ctx);
    return 0;
  };
  return CUTEAFD_TRACK_FREE(ptr, raw_free());
}

extern "C" void* fixture_tracked_malloc_ptr(size_t bytes) {
  return CUTEAFD_TRACK_MALLOC(bytes, CUTEAFD_MEMORY_KIND_TRANSPORT, "fixture/native-host");
}

extern "C" void fixture_tracked_host_free_ptr(void* ptr) {
  CUTEAFD_HOST_FREE(ptr);
}

extern "C" void fixture_tracked_host_free_with_hook(
    void* ptr, void (*during_free)(uintptr_t, void*), void* ctx) {
  cuteafd_tracked_host_free_with(ptr, [&](void* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    ::free(p);
    if (during_free && addr != 0) during_free(addr, ctx);
  });
}

// CPU stand-ins for DFlash2 / peer BF16 kernels used by end-to-end TP1/TP2 CPU tests.
namespace {

inline float dflash_f(uint16_t h) { return cuteafd_load_quant::bf16(h); }

inline uint16_t dflash_bf16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return cuteafd_load_quant::narrow_f32(bits);
}

inline float dflash_r(float v) { return dflash_f(dflash_bf16(v)); }

inline float dflash_conv_value(const uint16_t* source, const uint16_t* dynamic, const uint16_t* base,
                               uint64_t row, int column, int block_rows, int hidden, int group, int side) {
  const int groups = hidden / group;
  const int g = column / group;
  const uint16_t* dyn = dynamic + row * 4 * groups + side * 2 * groups + g;
  const float current = dflash_f(source[row * hidden + column]);
  float v = dflash_r(current * dflash_f(base[(2 * side) * hidden + column]));
  v = dflash_r(v + current * dflash_f(dyn[0]));
  if (int(row % uint64_t(block_rows)) > 0) {
    const float previous = dflash_f(source[(row - 1) * hidden + column]);
    v = dflash_r(v + dflash_r(previous * dflash_f(base[(2 * side + 1) * hidden + column])));
    v = dflash_r(v + previous * dflash_f(dyn[groups]));
  }
  return v;
}

inline bool dflash_better(float v, int idx, float bv, int bi) {
  return v > bv || (v == bv && idx < bi);
}

void dflash_topk_row_cpu(const float* row, int vocab, int top_k, float* out_unary, int* out_candidates) {
  float bv[32];
  int bi[32];
  for (int k = 0; k < top_k; ++k) {
    bv[k] = -INFINITY;
    bi[k] = INT32_MAX;
  }
  for (int i = 0; i < vocab; ++i) {
    const float v = dflash_r(row[i]);
    if (!dflash_better(v, i, bv[top_k - 1], bi[top_k - 1])) continue;
    int pos = top_k - 1;
    while (pos > 0 && dflash_better(v, i, bv[pos - 1], bi[pos - 1])) {
      bv[pos] = bv[pos - 1];
      bi[pos] = bi[pos - 1];
      --pos;
    }
    bv[pos] = v;
    bi[pos] = i;
  }
  for (int k = 0; k < top_k; ++k) {
    out_unary[k] = bv[k];
    out_candidates[k] = bi[k];
  }
}

void dflash_select_step_cpu(const uint16_t* pred_cb, const uint16_t* succ_cb, const uint16_t* proj,
                            const int* candidates, const float* unary, uint32_t* tokens, float* features,
                            int n, int rank, int top_k, float post_softcap, uint32_t& previous) {
  float conditioned[256];
  for (int r = 0; r < rank; ++r) {
    conditioned[r] = dflash_r(dflash_f(pred_cb[uint64_t(previous) * rank + r]) * dflash_f(proj[r]));
  }
  float edges[32];
  for (int k = 0; k < top_k; ++k) {
    const uint16_t* succ = succ_cb + uint64_t(candidates[uint64_t(n) * top_k + k]) * rank;
    float dot = 0.0f;
    for (int j = 0; j < rank; ++j) dot = std::fma(conditioned[j], dflash_f(succ[j]), dot);
    const float score = dflash_r(unary[uint64_t(n) * top_k + k] + dflash_r(dot));
    if (post_softcap > 0.0f) {
      edges[k] = dflash_r(post_softcap * dflash_r(std::tanh(dflash_r(score / post_softcap))));
    } else {
      edges[k] = score;
    }
  }
  int best = 0;
  for (int k = 1; k < top_k; ++k) {
    if (edges[k] > edges[best]) best = k;
  }
  float runner = -INFINITY, total = 0.0f, weighted = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    if (k != best) runner = std::max(runner, edges[k]);
    const float shifted = edges[k] - edges[best];
    const float mass = std::exp(shifted);
    total += mass;
    weighted += mass * shifted;
  }
  float* feature = features + uint64_t(n) * 4;
  feature[0] = edges[best] - runner;
  feature[1] = 1.0f / total;
  feature[2] = std::log(total) - weighted / total;
  feature[3] = float(best);
  previous = uint32_t(candidates[uint64_t(n) * top_k + best]);
  tokens[n] = previous;
}

}  // namespace

extern "C" int32_t cuteafd_peer_add_bf16_async(const void* a, const void* b, void* out, uint64_t count,
                                               void* stream) {
  (void)stream;
  if (!a || !b || !out || count == 0) return 1;
  const auto* x = static_cast<const uint16_t*>(a);
  const auto* y = static_cast<const uint16_t*>(b);
  auto* z = static_cast<uint16_t*>(out);
  for (uint64_t i = 0; i < count; ++i) z[i] = dflash_bf16(dflash_f(x[i]) + dflash_f(y[i]));
  return 0;
}

extern "C" int32_t cuteafd_glm_dflash_rmsnorm(const void* x, const void* w, void* out, int32_t rows,
                                              int32_t width, float eps, void* stream) {
  (void)stream;
  if (!x || !w || !out || rows < 1 || width < 1) return 1;
  const auto* xs = static_cast<const uint16_t*>(x);
  const auto* ws = static_cast<const uint16_t*>(w);
  auto* dst = static_cast<uint16_t*>(out);
  for (int32_t row = 0; row < rows; ++row) {
    float sum = 0.0f;
    for (int32_t i = 0; i < width; ++i) {
      const float v = dflash_f(xs[uint64_t(row) * width + i]);
      sum += v * v;
    }
    const float inv = 1.0f / std::sqrt(sum / float(width) + eps);
    for (int32_t i = 0; i < width; ++i) {
      dst[uint64_t(row) * width + i] = dflash_bf16(dflash_r(dflash_f(xs[uint64_t(row) * width + i]) * inv) * dflash_f(ws[i]));
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_glm_dflash_conv(const void* source, const void* dynamic, const void* base,
                                           void* out, int32_t rows, int32_t block_rows, int32_t hidden,
                                           int32_t group, void* stream) {
  (void)stream;
  if (!source || !dynamic || !base || !out || rows < 1 || block_rows < 1 || hidden % group != 0) return 1;
  const auto* src = static_cast<const uint16_t*>(source);
  const auto* dyn = static_cast<const uint16_t*>(dynamic);
  const auto* b = static_cast<const uint16_t*>(base);
  auto* dst = static_cast<uint16_t*>(out);
  for (int32_t row = 0; row < rows; ++row) {
    for (int32_t col = 0; col < hidden; ++col) {
      dst[uint64_t(row) * hidden + col] =
          dflash_bf16(dflash_conv_value(src, dyn, b, uint64_t(row), col, block_rows, hidden, group, 0));
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_glm_dflash_conv_residual_norm(const void* source, const void* dynamic,
                                                         const void* base, const void* residual,
                                                         const void* w, void* residual_out,
                                                         void* normalized, int32_t rows, int32_t block_rows,
                                                         int32_t hidden, int32_t group, float eps,
                                                         void* stream) {
  (void)stream;
  if (!source || !dynamic || !base || !residual || !w || !residual_out || !normalized || rows < 1 ||
      block_rows < 1 || hidden % group != 0 || hidden > 8192)
    return 1;
  const auto* src = static_cast<const uint16_t*>(source);
  const auto* dyn = static_cast<const uint16_t*>(dynamic);
  const auto* b = static_cast<const uint16_t*>(base);
  const auto* res = static_cast<const uint16_t*>(residual);
  const auto* ws = static_cast<const uint16_t*>(w);
  auto* res_out = static_cast<uint16_t*>(residual_out);
  auto* norm_out = static_cast<uint16_t*>(normalized);
  float vals[8192];
  for (int32_t row = 0; row < rows; ++row) {
    float sum = 0.0f;
    for (int32_t col = 0; col < hidden; ++col) {
      const float conv = dflash_conv_value(src, dyn, b, uint64_t(row), col, block_rows, hidden, group, 1);
      const float v = dflash_r(dflash_f(res[uint64_t(row) * hidden + col]) + conv);
      vals[col] = v;
      sum += v * v;
    }
    const float inv = 1.0f / std::sqrt(sum / float(hidden) + eps);
    for (int32_t col = 0; col < hidden; ++col) {
      res_out[uint64_t(row) * hidden + col] = dflash_bf16(vals[col]);
      norm_out[uint64_t(row) * hidden + col] = dflash_bf16(dflash_r(vals[col] * inv) * dflash_f(ws[col]));
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_glm_dflash_qk_rope(const void* qkv, const void* q_norm, const void* k_norm,
                                              const void* positions, const void* slots, void* q_out,
                                              void* k_out, void* v_out, int32_t rows, int32_t heads,
                                              int32_t kv_heads, float theta, float eps, void* stream) {
  (void)stream;
  if (!qkv || !q_norm || !k_norm || !positions || !k_out || !v_out || rows < 1 || kv_heads < 1 || heads < 0)
    return 1;
  constexpr int kDim = 128;
  const auto* src = static_cast<const uint16_t*>(qkv);
  const auto* qn = static_cast<const uint16_t*>(q_norm);
  const auto* kn = static_cast<const uint16_t*>(k_norm);
  const auto* pos = static_cast<const int64_t*>(positions);
  const auto* sl = static_cast<const int32_t*>(slots);
  auto* qo = static_cast<uint16_t*>(q_out);
  auto* ko = static_cast<uint16_t*>(k_out);
  auto* vo = static_cast<uint16_t*>(v_out);
  const uint64_t width = uint64_t(heads + 2 * kv_heads) * kDim;
  for (int32_t row = 0; row < rows; ++row) {
    const int slot = sl != nullptr ? sl[row] : row;
    for (int32_t head = 0; head < heads + kv_heads; ++head) {
      const bool is_q = head < heads;
      if (!is_q && slot < 0) continue;
      const uint16_t* in = src + uint64_t(row) * width + uint64_t(head) * kDim;
      const uint16_t* norm = is_q ? qn : kn;
      float x[kDim], sum = 0.0f;
      for (int e = 0; e < kDim; ++e) {
        x[e] = dflash_f(in[e]);
        sum += x[e] * x[e];
      }
      const float inv = 1.0f / std::sqrt(sum / float(kDim) + eps);
      for (int e = 0; e < kDim; ++e) x[e] = dflash_r(dflash_r(x[e] * inv) * dflash_f(norm[e]));
      float y[kDim];
      const float position = float(pos[row]);
      for (int e = 0; e < kDim; ++e) {
        const int half = kDim / 2;
        const int i = e % half;
        const float angle = position / std::pow(theta, float(2 * i) / float(kDim));
        const float c = dflash_r(std::cos(angle)), s = dflash_r(std::sin(angle));
        const float pair = x[(e + half) % kDim];
        y[e] = e < half ? dflash_r(dflash_r(x[e] * c) - dflash_r(pair * s))
                        : dflash_r(dflash_r(x[e] * c) + dflash_r(pair * s));
      }
      if (is_q) {
        if (!qo) return 1;
        uint16_t* out = qo + (uint64_t(row) * heads + head) * kDim;
        for (int e = 0; e < kDim; ++e) out[e] = dflash_bf16(y[e]);
      } else {
        const int kv = head - heads;
        const uint16_t* vin = src + uint64_t(row) * width + uint64_t(heads + kv_heads + kv) * kDim;
        uint16_t* kdst = ko + (uint64_t(slot) * kv_heads + kv) * kDim;
        uint16_t* vdst = vo + (uint64_t(slot) * kv_heads + kv) * kDim;
        for (int e = 0; e < kDim; ++e) {
          kdst[e] = dflash_bf16(y[e]);
          vdst[e] = vin[e];
        }
      }
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_glm_dflash_attention(const void* q, const void* k_block, const void* v_block,
                                                const void* k_ring, const void* v_ring, const void* seq_slots,
                                                const void* ctx_lengths, const void* ctx_ends, void* out,
                                                void* workspace, int32_t sequences, int32_t block_rows,
                                                int32_t heads, int32_t kv_heads, int32_t ring, int32_t max_keys,
                                                int32_t window, int32_t causal, float scale, void* stream) {
  (void)workspace; (void)max_keys; (void)stream;
  if (!q || !k_block || !v_block || !k_ring || !v_ring || !seq_slots || !ctx_lengths || !ctx_ends || !out)
    return 1;
  constexpr int kDim = 128;
  const auto* qp = static_cast<const uint16_t*>(q);
  const auto* kb = static_cast<const uint16_t*>(k_block);
  const auto* vb = static_cast<const uint16_t*>(v_block);
  const auto* kr = static_cast<const uint16_t*>(k_ring);
  const auto* vr = static_cast<const uint16_t*>(v_ring);
  const auto* s_slots = static_cast<const int32_t*>(seq_slots);
  const auto* c_lens = static_cast<const int32_t*>(ctx_lengths);
  const auto* c_ends = static_cast<const int32_t*>(ctx_ends);
  auto* dst = static_cast<uint16_t*>(out);
  const int gqa = heads / kv_heads;
  for (int32_t s = 0; s < sequences; ++s) {
    const int slot = s_slots[s];
    const int ctx_len = c_lens[s];
    const int ctx_end = c_ends[s];
    const int ctx_start = ctx_end - ctx_len;
    for (int32_t b = 0; b < block_rows; ++b) {
      const int qrow = s * block_rows + b;
      const int qpos = ctx_end + b;
      for (int32_t h = 0; h < heads; ++h) {
        const int kv = h / gqa;
        const uint16_t* qv = qp + (uint64_t(qrow) * heads + h) * kDim;
        float m = -INFINITY;
        float denom = 0.0f;
        float acc[kDim] = {};
        auto attend = [&](const uint16_t* kptr, const uint16_t* vptr) {
          float dot = 0.0f;
          for (int e = 0; e < kDim; ++e) dot += dflash_f(qv[e]) * dflash_f(kptr[e]);
          const float sc = dot * scale;
          const float new_m = std::max(m, sc);
          const float alpha = m == -INFINITY ? 0.0f : std::exp(m - new_m);
          const float beta = std::exp(sc - new_m);
          denom = denom * alpha + beta;
          for (int e = 0; e < kDim; ++e) acc[e] = acc[e] * alpha + beta * dflash_f(vptr[e]);
          m = new_m;
        };
        for (int pos = ctx_start; pos < ctx_end; ++pos) {
          if (window > 0 && qpos - pos >= window) continue;
          const uint64_t rslot = uint64_t(slot) * ring + uint64_t(pos % ring);
          attend(kr + (rslot * kv_heads + kv) * kDim, vr + (rslot * kv_heads + kv) * kDim);
        }
        const int blim = causal != 0 ? (b + 1) : block_rows;
        for (int k = 0; k < blim; ++k) {
          const uint64_t brow = uint64_t(s) * block_rows + k;
          attend(kb + (brow * kv_heads + kv) * kDim, vb + (brow * kv_heads + kv) * kDim);
        }
        uint16_t* out_h = dst + (uint64_t(qrow) * heads + h) * kDim;
        const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
        for (int e = 0; e < kDim; ++e) out_h[e] = dflash_bf16(acc[e] * inv);
      }
    }
  }
  return 0;
}

// 64-wide heads with the cache in FP8 take their operands and compute nothing. The block's own rows are in BF16.
extern "C" int32_t cuteafd_glm_dflash_qk_rope_d64(const void* qkv, const void* q_norm, const void* k_norm,
    const void* positions, const void*, void*, void* k_out, void* v_out, int32_t rows, int32_t heads,
    int32_t kv_heads, float, float, void*) {
  return !qkv || !q_norm || !k_norm || !positions || !k_out || !v_out || rows < 1 || kv_heads < 1 || heads < 0;
}
extern "C" int32_t cuteafd_glm_dflash_qk_rope_d64_fp8(const void* qkv, const void* q_norm, const void* k_norm,
    const void* positions, const void* slots, void* q_out, void* k_out, void* v_out, int32_t rows, int32_t heads,
    int32_t kv_heads, float theta, float eps, void* stream) {
  return cuteafd_glm_dflash_qk_rope_d64(qkv, q_norm, k_norm, positions, slots, q_out, k_out, v_out, rows, heads, kv_heads,
      theta, eps, stream);
}
extern "C" int32_t cuteafd_glm_dflash_attention_d64_fp8(const void* q, const void* k_block, const void* v_block,
    const void* k_ring, const void* v_ring, const void* seq_slots, const void* ctx_lengths, const void* ctx_ends, void* out,
    void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, void*) {
  return !q || !k_block || !v_block || !k_ring || !v_ring || !seq_slots || !ctx_lengths || !ctx_ends || !out;
}

extern "C" int32_t cuteafd_glm_dflash_silu_mul(const void* gate_up, void* out, int32_t rows, int32_t inter,
                                               void* stream) {
  (void)stream;
  if (!gate_up || !out || rows < 1 || inter < 1) return 1;
  const auto* src = static_cast<const uint16_t*>(gate_up);
  auto* dst = static_cast<uint16_t*>(out);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t c = 0; c < inter; ++c) {
      const float g = dflash_f(src[uint64_t(r) * 2 * inter + c]);
      const float u = dflash_f(src[uint64_t(r) * 2 * inter + inter + c]);
      dst[uint64_t(r) * inter + c] = dflash_bf16(dflash_r(g / (1.0f + std::exp(-g))) * u);
    }
  }
  return 0;
}

extern "C" uint64_t cuteafd_dflash_topk_workspace_width(int32_t rows, int32_t top_k) {
  if (rows < 1 || (top_k != 16 && top_k != 32)) return 0;
  return uint64_t(rows) * 64 * uint64_t(top_k) * 8;
}

extern "C" int32_t cuteafd_dflash_topk_valid(const void* logits, void* unary, void* candidates, void* workspace,
                                             int32_t sequences, int32_t block_rows, int32_t drafts,
                                             int32_t vocab, int32_t stride, int32_t top_k, void* stream) {
  (void)workspace; (void)stream;
  if (!logits || !unary || !candidates || sequences < 1 || drafts < 1 || drafts >= block_rows ||
      (top_k != 16 && top_k != 32) || vocab < top_k || stride < vocab)
    return 1;
  const auto* lg = static_cast<const float*>(logits);
  auto* u = static_cast<float*>(unary);
  auto* c = static_cast<int*>(candidates);
  for (int32_t s = 0; s < sequences; ++s) {
    for (int32_t d = 0; d < drafts; ++d) {
      const int n = s * drafts + d;
      const uint64_t row = uint64_t(s) * block_rows + 1 + d;
      dflash_topk_row_cpu(lg + row * stride, vocab, top_k, u + uint64_t(n) * top_k, c + uint64_t(n) * top_k);
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_dflash_topk_width(const void* logits, void* unary, void* candidates, void* workspace,
                                             int32_t sequences, int32_t block_rows, int32_t drafts,
                                             int32_t vocab, int32_t top_k, void* stream) {
  return cuteafd_dflash_topk_valid(logits, unary, candidates, workspace, sequences, block_rows, drafts,
                                   vocab, vocab, top_k, stream);
}

extern "C" int32_t cuteafd_glm_dflash_topk(const void* logits, void* unary, void* candidates, void* workspace,
                                           int32_t sequences, int32_t block_rows, int32_t drafts,
                                           int32_t vocab, void* stream) {
  return cuteafd_dflash_topk_valid(logits, unary, candidates, workspace, sequences, block_rows, drafts,
                                   vocab, vocab, 16, stream);
}

extern "C" int32_t cuteafd_dflash_topk_packed(const void* logits, void* unary, void* candidates, void* workspace,
                                              int32_t rows, int32_t vocab, int32_t stride, int32_t top_k,
                                              void* stream) {
  (void)workspace; (void)stream;
  if (!logits || !unary || !candidates || rows < 1 || (top_k != 16 && top_k != 32) ||
      vocab < top_k || stride < vocab)
    return 1;
  const auto* lg = static_cast<const float*>(logits);
  auto* u = static_cast<float*>(unary);
  auto* c = static_cast<int*>(candidates);
  for (int32_t n = 0; n < rows; ++n) {
    dflash_topk_row_cpu(lg + uint64_t(n) * stride, vocab, top_k, u + uint64_t(n) * top_k, c + uint64_t(n) * top_k);
  }
  return 0;
}

extern "C" int32_t cuteafd_dflash_select_post_softcap(const void* pred_cb, const void* succ_cb,
                                                      const void* projected, const void* candidates,
                                                      const void* unary, const void* anchors, void* tokens,
                                                      void* features, int32_t sequences, int32_t block_rows,
                                                      int32_t drafts, int32_t rank, int32_t top_k,
                                                      float post_softcap, void* stream) {
  (void)stream;
  if (!pred_cb || !succ_cb || !projected || !candidates || !unary || !anchors || !tokens || !features ||
      sequences < 1 || drafts < 1 || drafts >= block_rows || rank != 256 || (top_k != 16 && top_k != 32) ||
      !(post_softcap >= 0.0f))
    return 1;
  const auto* pred = static_cast<const uint16_t*>(pred_cb);
  const auto* succ = static_cast<const uint16_t*>(succ_cb);
  const auto* proj = static_cast<const uint16_t*>(projected);
  const auto* cand = static_cast<const int*>(candidates);
  const auto* un = static_cast<const float*>(unary);
  const auto* anc = static_cast<const uint32_t*>(anchors);
  auto* tok = static_cast<uint32_t*>(tokens);
  auto* feat = static_cast<float*>(features);
  for (int32_t s = 0; s < sequences; ++s) {
    uint32_t prev = anc[s];
    for (int32_t d = 0; d < drafts; ++d) {
      const int n = s * drafts + d;
      const uint16_t* p = proj + (uint64_t(s) * block_rows + 1 + d) * rank;
      dflash_select_step_cpu(pred, succ, p, cand, un, tok, feat, n, rank, top_k, post_softcap, prev);
    }
  }
  return 0;
}

extern "C" int32_t cuteafd_dflash_select_width(const void* pred_cb, const void* succ_cb, const void* projected,
                                               const void* candidates, const void* unary, const void* anchors,
                                               void* tokens, void* features, int32_t sequences,
                                               int32_t block_rows, int32_t drafts, int32_t rank, int32_t top_k,
                                               void* stream) {
  return cuteafd_dflash_select_post_softcap(pred_cb, succ_cb, projected, candidates, unary, anchors, tokens,
                                            features, sequences, block_rows, drafts, rank, top_k, 0.0f, stream);
}

extern "C" int32_t cuteafd_glm_dflash_select(const void* pred_cb, const void* succ_cb, const void* projected,
                                             const void* candidates, const void* unary, const void* anchors,
                                             void* tokens, void* features, int32_t sequences,
                                             int32_t block_rows, int32_t drafts, int32_t rank, void* stream) {
  return cuteafd_dflash_select_post_softcap(pred_cb, succ_cb, projected, candidates, unary, anchors, tokens,
                                            features, sequences, block_rows, drafts, rank, 16, 0.0f, stream);
}

extern "C" int32_t cuteafd_dflash_select_packed(const void* pred_cb, const void* succ_cb, const void* projected,
                                                const void* candidates, const void* unary, const void* anchors,
                                                const void* seq_offsets, void* tokens, void* features,
                                                int32_t sequences, int32_t rank, int32_t top_k,
                                                float post_softcap, void* stream) {
  (void)stream;
  if (!pred_cb || !succ_cb || !projected || !candidates || !unary || !anchors || !seq_offsets || !tokens ||
      !features || sequences < 1 || rank != 256 || (top_k != 16 && top_k != 32) || !(post_softcap >= 0.0f))
    return 1;
  const auto* pred = static_cast<const uint16_t*>(pred_cb);
  const auto* succ = static_cast<const uint16_t*>(succ_cb);
  const auto* proj = static_cast<const uint16_t*>(projected);
  const auto* cand = static_cast<const int*>(candidates);
  const auto* un = static_cast<const float*>(unary);
  const auto* anc = static_cast<const uint32_t*>(anchors);
  const auto* offsets = static_cast<const uint32_t*>(seq_offsets);
  auto* tok = static_cast<uint32_t*>(tokens);
  auto* feat = static_cast<float*>(features);
  for (int32_t s = 0; s < sequences; ++s) {
    uint32_t prev = anc[s];
    const uint32_t first = offsets[s];
    const uint32_t end = offsets[s + 1];
    for (uint32_t n = first; n < end; ++n) {
      const uint16_t* p = proj + uint64_t(n) * rank;
      dflash_select_step_cpu(pred, succ, p, cand, un, tok, feat, int(n), rank, top_k, post_softcap, prev);
    }
  }
  return 0;
}
