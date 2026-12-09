// Standalone and CTest oracle harness for native/shared/cuda/expert_router_grouped.cu.
//
// Validates:
//   1. Exact F32 CPU reference + deterministic golden digest (shared with Rust/Python).
//   2. Ling-3.2-flash production shape (512/8/4/8, scale=2.5, sigmoid+bias) across
//      M in {1, 2, 7, 64, 128, 1024, 4096} against CPU reference AND strict 0-bit
//      batch-size invariance (every sampled row bit-identical to M=1).
//   3. Zero-waste *_live variant (padded rows get ids=UINT32_MAX, routing=0.0f without
//      touching poisoned logits; live rows are bit-identical to exact launch; null
//      live_rows_ptr dispatches to exact launch).
//   4. General/edge shapes (256/8/4/8, 128/4/2/4, 64/4/2/2, 160/8/3/6, 12/4/2/3,
//      6/3/2/2, 512/64/16/8, 512/256/8/8, 1024/16/4/16, 1024/8/4/8, 1024/512/16/16,
//      768/12/4/12, 750/15/5/10, topk_group==n_group, n_group==1 parity with
//      cuteafd_router_select, M=4097 > 4096, and sqrtsoftplus sigmoid=0).
//   5. Adversarial cases: all ties, group-boundary exact ties, expert-boundary exact
//      ties, top-2 vs top-1 discriminator, duplicate in-group maxima, all-negative
//      corrected scores, zero-sum underflow (-1000 logits), 1-ULP near-ties, and
//      poisoned output guard bands.
//   6. Fail-closed invalid parameter / alignment / overlap / non-finite scale checks.
//
// Exit 0 PASS, 1 FAIL, 77 when no CUDA device is available (unless --host-only).
// Standalone build example:
//   nvcc -std=c++17 -O3 -arch=sm_121 -Inative/shared/include \
//     -o expert_router_grouped_selftest \
//     native/tests/expert_router_grouped_selftest.cu \
//     native/shared/cuda/expert_router_grouped.cu \
//     native/shared/cuda/expert_router.cu

#include <cuda_runtime.h>
#include "cuteafd_router.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr float kNormEps = 1e-20f;
constexpr uint32_t kGuardId = 0xdeadbeefu;
constexpr float kGuardWeight = -123.25f;
// Cross-language golden digest shared with cuteafd_core::router and scripts/tests/test_expert_router.py.
constexpr uint64_t kExpectedGoldenDigest = 0x07c9a224040682e3ull;

int g_failures = 0;

void fail_msg(const char* what, long long a = 0, long long b = 0) {
  ++g_failures;
  if (g_failures <= 40) {
    std::fprintf(stderr, "FAIL: %s (%lld, %lld)\n", what, a, b);
  }
}

void check(bool ok, const char* what, long long a = 0, long long b = 0) {
  if (!ok) fail_msg(what, a, b);
}

#define CUDA_MUST(expr)                                                                        \
  do {                                                                                         \
    const cudaError_t err_ = (expr);                                                           \
    if (err_ != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(err_)); \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

uint32_t f32_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float bits_to_f32(uint32_t bits) {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform float in [-scale, +scale].
  float next_sym(float scale) {
    const uint32_t u = static_cast<uint32_t>(next_u64() >> 40);  // 24 bits
    const float f = static_cast<float>(u) * (1.0f / 16777216.0f);
    return (f * 2.0f - 1.0f) * scale;
  }
};

uint64_t fnv1a_update(uint64_t h, uint32_t word) {
  for (int b = 0; b < 4; ++b) {
    h ^= static_cast<uint64_t>((word >> (b * 8)) & 0xffu);
    h *= 0x100000001b3ull;
  }
  return h;
}

bool top2_val_better(float va, bool ok_a, float vb, bool ok_b) {
  if (!ok_a) return false;
  if (!ok_b) return true;
  const bool a_nan = std::isnan(va);
  const bool b_nan = std::isnan(vb);
  if (a_nan != b_nan) return !a_nan;
  if (a_nan) return false;
  return va > vb;
}

bool better_candidate(float score_a, uint32_t idx_a, float score_b, uint32_t idx_b) {
  if (idx_a == UINT32_MAX) return false;
  if (idx_b == UINT32_MAX) return true;
  const bool a_nan = std::isnan(score_a);
  const bool b_nan = std::isnan(score_b);
  if (a_nan != b_nan) return !a_nan;
  if (a_nan) return idx_a < idx_b;
  return score_a > score_b || (score_a == score_b && idx_a < idx_b);
}

// Exact FP32 CPU reference matching cuteafd_router_select_grouped contract.
void cpu_router_select_grouped(
    const float* logits, const float* bias,
    int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group,
    float route_scale, bool sigmoid,
    std::vector<float>& scores_out,
    std::vector<uint32_t>& ids_out,
    std::vector<float>& weights_out) {
  scores_out.resize(static_cast<size_t>(rows) * static_cast<size_t>(experts));
  ids_out.resize(static_cast<size_t>(rows) * static_cast<size_t>(topk));
  weights_out.resize(static_cast<size_t>(rows) * static_cast<size_t>(topk));

  const int32_t group_size = experts / n_group;
  std::vector<float> choice(static_cast<size_t>(experts));
  std::vector<float> group_scores(static_cast<size_t>(n_group));
  std::vector<uint8_t> group_active(static_cast<size_t>(n_group));
  std::vector<uint8_t> expert_used(static_cast<size_t>(experts));
  std::vector<float> selected(static_cast<size_t>(topk));

  for (int32_t r = 0; r < rows; ++r) {
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(experts);
    for (int32_t e = 0; e < experts; ++e) {
      const float logit = logits[row_off + e];
      const float score = sigmoid
          ? 1.0f / (1.0f + std::exp(-logit))
          : std::sqrt(logit > 20.0f ? logit : std::log1p(std::exp(logit)));
      scores_out[row_off + e] = score;
      choice[e] = score + bias[e];
    }

    std::fill(group_active.begin(), group_active.end(), 1);
    if (n_group > 1 && topk_group < n_group) {
      for (int32_t g = 0; g < n_group; ++g) {
        float first = -std::numeric_limits<float>::infinity();
        float second = -std::numeric_limits<float>::infinity();
        int count = 0;
        for (int32_t j = 0; j < group_size; ++j) {
          const float v = choice[g * group_size + j];
          if (top2_val_better(v, true, first, count >= 1)) {
            second = first;
            first = v;
            count = count == 0 ? 1 : 2;
          } else if (top2_val_better(v, true, second, count >= 2)) {
            second = v;
            count = 2;
          }
        }
        group_scores[g] = first + second;
      }
      std::fill(group_active.begin(), group_active.end(), 0);
      for (int32_t rank = 0; rank < topk_group; ++rank) {
        float best_v = -std::numeric_limits<float>::infinity();
        uint32_t best_g = UINT32_MAX;
        for (int32_t g = 0; g < n_group; ++g) {
          if (group_active[g]) continue;
          const float v = group_scores[g];
          const uint32_t gi = static_cast<uint32_t>(g);
          if (better_candidate(v, gi, best_v, best_g)) {
            best_v = v;
            best_g = gi;
          }
        }
        if (best_g < static_cast<uint32_t>(n_group)) {
          group_active[best_g] = 1;
        }
      }
    }

    std::fill(expert_used.begin(), expert_used.end(), 0);
    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(topk);
    for (int32_t rank = 0; rank < topk; ++rank) {
      float best_v = -std::numeric_limits<float>::infinity();
      uint32_t best_e = UINT32_MAX;
      for (int32_t e = 0; e < experts; ++e) {
        if (expert_used[e] || !group_active[e / group_size]) continue;
        const float v = choice[e];
        const uint32_t ei = static_cast<uint32_t>(e);
        if (better_candidate(v, ei, best_v, best_e)) {
          best_v = v;
          best_e = ei;
        }
      }
      ids_out[out_off + rank] = best_e;
      if (best_e < static_cast<uint32_t>(experts)) {
        expert_used[best_e] = 1;
        selected[rank] = scores_out[row_off + best_e];
      } else {
        selected[rank] = 0.0f;
      }
    }

    float total = 0.0f;
    for (int32_t j = 0; j < topk; ++j) total += selected[j];
    for (int32_t j = 0; j < topk; ++j) {
      weights_out[out_off + j] = (selected[j] / (total + kNormEps)) * route_scale;
    }
  }
}

// Deterministic cross-language golden fixture (Ling 512/8/4/8, scale=2.5).
// Uses exact-sigmoid logits {0.0f, -1000.0f, +1000.0f} (scores exact 0.5, 0.0, 1.0)
// plus crafted biases with exact ties, negative values, and top-2 vs top-1 traps,
// so CPU (C++, Rust, Python) and GPU agree to 0 bits!
struct GoldenFixture {
  int32_t rows = 4;
  int32_t experts = 512;
  int32_t topk = 8;
  int32_t n_group = 8;
  int32_t topk_group = 4;
  float scale = 2.5f;
  std::vector<float> logits;
  std::vector<float> bias;
};

GoldenFixture make_golden_fixture() {
  GoldenFixture f;
  f.logits.assign(static_cast<size_t>(f.rows) * f.experts, 0.0f);
  f.bias.assign(static_cast<size_t>(f.experts), 0.0f);
  for (int32_t e = 0; e < f.experts; ++e) {
    const int32_t g = e / 64;
    const int32_t j = e % 64;
    // Exact dyadic biases (multiples of 1/16) -> 0-ULP exact across every platform.
    f.bias[e] = static_cast<float>((g * 3 + (j % 7)) - 12) * 0.0625f;
  }
  // Row 0: all logits 0.0f (score=0.5 exact); groups have ties and varying biases.
  // Row 1: group 0 gets a single huge logit (+1000, score=1.0) + low others (-1000),
  // while groups 2,3,5,7 get two +1000 logits each (top-2 vs top-1 test).
  for (int32_t e = 0; e < f.experts; ++e) f.logits[1 * f.experts + e] = -1000.0f;
  f.logits[1 * f.experts + 0] = 1000.0f;  // Group 0: only 1 hot expert
  for (int32_t g : {2, 3, 5, 7}) {
    f.logits[1 * f.experts + g * 64 + 5] = 1000.0f;
    f.logits[1 * f.experts + g * 64 + 37] = 1000.0f;
  }
  // Row 2: all logits -1000.0f (zero-sum unbiased scores, pure bias selection).
  for (int32_t e = 0; e < f.experts; ++e) f.logits[2 * f.experts + e] = -1000.0f;
  // Row 3: alternating 0.0f and +1000.0f with exact group ties across even/odd groups.
  for (int32_t e = 0; e < f.experts; ++e) {
    f.logits[3 * f.experts + e] = ((e % 16) == 0) ? 1000.0f : 0.0f;
  }
  return f;
}

uint64_t compute_fixture_digest(const std::vector<float>& scores,
                                const std::vector<uint32_t>& ids,
                                const std::vector<float>& weights) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (float s : scores) h = fnv1a_update(h, f32_bits(s));
  for (uint32_t id : ids) h = fnv1a_update(h, id);
  for (float w : weights) h = fnv1a_update(h, f32_bits(w));
  return h;
}

struct GpuRunResult {
  std::vector<float> scores;
  std::vector<uint32_t> ids;
  std::vector<float> weights;
};

GpuRunResult run_gpu_grouped(
    const std::vector<float>& logits_h,
    const std::vector<float>& bias_h,
    int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group,
    float route_scale, bool sigmoid,
    int32_t live_rows = -1,  // -1 => call exact cuteafd_router_select_grouped; >=0 => call _live
    bool live_null_ptr = false) {
  const size_t n_logits = static_cast<size_t>(rows) * experts;
  const size_t n_out = static_cast<size_t>(rows) * topk;
  const size_t guard = 16;

  float* d_logits = nullptr;
  float* d_bias = nullptr;
  uint32_t* d_ids_buf = nullptr;
  float* d_weights_buf = nullptr;
  uint32_t* d_live = nullptr;

  CUDA_MUST(cudaMalloc(&d_logits, n_logits * sizeof(float)));
  CUDA_MUST(cudaMalloc(&d_bias, static_cast<size_t>(experts) * sizeof(float)));
  CUDA_MUST(cudaMalloc(&d_ids_buf, (n_out + 2 * guard) * sizeof(uint32_t)));
  CUDA_MUST(cudaMalloc(&d_weights_buf, (n_out + 2 * guard) * sizeof(float)));

  std::vector<uint32_t> init_ids(n_out + 2 * guard, kGuardId);
  std::vector<float> init_weights(n_out + 2 * guard, kGuardWeight);

  CUDA_MUST(cudaMemcpy(d_logits, logits_h.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_MUST(cudaMemcpy(d_bias, bias_h.data(), static_cast<size_t>(experts) * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_MUST(cudaMemcpy(d_ids_buf, init_ids.data(), init_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_MUST(cudaMemcpy(d_weights_buf, init_weights.data(), init_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

  uint32_t* d_ids = d_ids_buf + guard;
  float* d_weights = d_weights_buf + guard;

  int32_t status = 0;
  if (live_rows >= 0) {
    if (!live_null_ptr) {
      CUDA_MUST(cudaMalloc(&d_live, sizeof(uint32_t)));
      uint32_t lr = static_cast<uint32_t>(live_rows);
      CUDA_MUST(cudaMemcpy(d_live, &lr, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    status = cuteafd_router_select_grouped_live(
        d_logits, d_bias, d_ids, d_weights,
        rows, experts, topk, n_group, topk_group, route_scale, sigmoid ? 1 : 0,
        d_live, nullptr);
  } else {
    status = cuteafd_router_select_grouped(
        d_logits, d_bias, d_ids, d_weights,
        rows, experts, topk, n_group, topk_group, route_scale, sigmoid ? 1 : 0,
        nullptr);
  }
  check(status == 0, "cuteafd_router_select_grouped status", status, rows);
  CUDA_MUST(cudaDeviceSynchronize());

  GpuRunResult out;
  out.scores.resize(n_logits);
  std::vector<uint32_t> got_ids(n_out + 2 * guard);
  std::vector<float> got_weights(n_out + 2 * guard);

  CUDA_MUST(cudaMemcpy(out.scores.data(), d_logits, n_logits * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_MUST(cudaMemcpy(got_ids.data(), d_ids_buf, got_ids.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_MUST(cudaMemcpy(got_weights.data(), d_weights_buf, got_weights.size() * sizeof(float), cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < guard; ++i) {
    check(got_ids[i] == kGuardId, "ids leading guard clobbered", static_cast<long long>(i));
    check(got_ids[guard + n_out + i] == kGuardId, "ids trailing guard clobbered", static_cast<long long>(i));
    check(f32_bits(got_weights[i]) == f32_bits(kGuardWeight), "weights leading guard clobbered", static_cast<long long>(i));
    check(f32_bits(got_weights[guard + n_out + i]) == f32_bits(kGuardWeight), "weights trailing guard clobbered", static_cast<long long>(i));
  }

  out.ids.assign(got_ids.begin() + guard, got_ids.begin() + guard + n_out);
  out.weights.assign(got_weights.begin() + guard, got_weights.begin() + guard + n_out);

  if (d_live) CUDA_MUST(cudaFree(d_live));
  CUDA_MUST(cudaFree(d_weights_buf));
  CUDA_MUST(cudaFree(d_ids_buf));
  CUDA_MUST(cudaFree(d_bias));
  CUDA_MUST(cudaFree(d_logits));
  return out;
}

GpuRunResult run_gpu_ungrouped_control(
    const std::vector<float>& logits_h,
    const std::vector<float>& bias_h,
    int32_t rows, int32_t experts, int32_t topk,
    float route_scale, bool sigmoid,
    int32_t live_rows = -1) {
  const size_t n_logits = static_cast<size_t>(rows) * experts;
  const size_t n_out = static_cast<size_t>(rows) * topk;
  float* d_logits = nullptr;
  float* d_bias = nullptr;
  uint32_t* d_ids = nullptr;
  float* d_weights = nullptr;
  uint32_t* d_live = nullptr;

  CUDA_MUST(cudaMalloc(&d_logits, n_logits * sizeof(float)));
  CUDA_MUST(cudaMalloc(&d_bias, static_cast<size_t>(experts) * sizeof(float)));
  CUDA_MUST(cudaMalloc(&d_ids, n_out * sizeof(uint32_t)));
  CUDA_MUST(cudaMalloc(&d_weights, n_out * sizeof(float)));
  CUDA_MUST(cudaMemcpy(d_logits, logits_h.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_MUST(cudaMemcpy(d_bias, bias_h.data(), static_cast<size_t>(experts) * sizeof(float), cudaMemcpyHostToDevice));

  int32_t status = 0;
  if (live_rows >= 0) {
    CUDA_MUST(cudaMalloc(&d_live, sizeof(uint32_t)));
    uint32_t lr = static_cast<uint32_t>(live_rows);
    CUDA_MUST(cudaMemcpy(d_live, &lr, sizeof(uint32_t), cudaMemcpyHostToDevice));
    status = cuteafd_router_select_live(
        d_logits, d_bias, nullptr, nullptr, d_ids, d_weights,
        rows, experts, topk, route_scale, sigmoid ? 1 : 0, d_live, nullptr);
  } else {
    status = cuteafd_router_select(
        d_logits, d_bias, nullptr, nullptr, d_ids, d_weights,
        rows, experts, topk, route_scale, sigmoid ? 1 : 0, nullptr);
  }
  check(status == 0, "cuteafd_router_select control status", status, rows);
  CUDA_MUST(cudaDeviceSynchronize());

  GpuRunResult out;
  out.scores.resize(n_logits);
  out.ids.resize(n_out);
  out.weights.resize(n_out);
  CUDA_MUST(cudaMemcpy(out.scores.data(), d_logits, n_logits * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_MUST(cudaMemcpy(out.ids.data(), d_ids, n_out * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_MUST(cudaMemcpy(out.weights.data(), d_weights, n_out * sizeof(float), cudaMemcpyDeviceToHost));

  if (d_live) CUDA_MUST(cudaFree(d_live));
  CUDA_MUST(cudaFree(d_weights));
  CUDA_MUST(cudaFree(d_ids));
  CUDA_MUST(cudaFree(d_bias));
  CUDA_MUST(cudaFree(d_logits));
  return out;
}

void verify_against_cpu(
    const char* label,
    const std::vector<float>& logits,
    const std::vector<float>& bias,
    int32_t rows, int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group,
    float scale, bool sigmoid,
    bool expect_bitwise = false) {
  std::vector<float> ref_scores, ref_weights;
  std::vector<uint32_t> ref_ids;
  cpu_router_select_grouped(logits.data(), bias.data(), rows, experts, topk,
                            n_group, topk_group, scale, sigmoid,
                            ref_scores, ref_ids, ref_weights);
  GpuRunResult gpu = run_gpu_grouped(logits, bias, rows, experts, topk,
                                     n_group, topk_group, scale, sigmoid);

  int id_mismatches = 0;
  int nonfinite_mismatches = 0;
  float max_score_err = 0.0f;
  float max_weight_err = 0.0f;
  int bit_mismatches = 0;

  for (size_t i = 0; i < ref_scores.size(); ++i) {
    const float g = gpu.scores[i];
    const float r = ref_scores[i];
    if (std::isnan(g) || std::isnan(r)) {
      if (!(std::isnan(g) && std::isnan(r))) ++nonfinite_mismatches;
    } else if (std::isinf(g) || std::isinf(r)) {
      if (g != r) ++nonfinite_mismatches;
    } else {
      const float err = std::fabs(g - r);
      if (err > max_score_err) max_score_err = err;
      if (expect_bitwise && f32_bits(g) != f32_bits(r)) ++bit_mismatches;
    }
  }
  for (size_t i = 0; i < ref_ids.size(); ++i) {
    if (gpu.ids[i] != ref_ids[i]) ++id_mismatches;
    const float g = gpu.weights[i];
    const float r = ref_weights[i];
    if (std::isnan(g) || std::isnan(r)) {
      if (!(std::isnan(g) && std::isnan(r))) ++nonfinite_mismatches;
    } else if (std::isinf(g) || std::isinf(r)) {
      if (g != r) ++nonfinite_mismatches;
    } else {
      const float err = std::fabs(g - r);
      if (err > max_weight_err) max_weight_err = err;
      if (expect_bitwise && f32_bits(g) != f32_bits(r)) ++bit_mismatches;
    }
  }

  check(id_mismatches == 0, label, id_mismatches, rows);
  check(nonfinite_mismatches == 0, label, nonfinite_mismatches, rows);
  const float score_tol = sigmoid ? 2e-7f : 2e-6f;
  const float weight_tol = std::max(2e-7f, 3e-6f * std::fabs(scale));
  check(max_score_err <= score_tol, label, static_cast<long long>(max_score_err * 1e9f), rows);
  check(max_weight_err <= weight_tol, label, static_cast<long long>(max_weight_err * 1e9f), rows);
  if (expect_bitwise) {
    check(bit_mismatches == 0, label, bit_mismatches, rows);
  }
  std::printf("  %-36s M=%-4d E=%-4d G=%-3d TG=%-2d K=%-2d sig=%d | id_err=%d nf_err=%d max_s=%.2e max_w=%.2e%s\n",
              label, rows, experts, n_group, topk_group, topk, sigmoid ? 1 : 0,
              id_mismatches, nonfinite_mismatches, max_score_err, max_weight_err,
              expect_bitwise ? (bit_mismatches == 0 ? " [0-bit exact]" : " [BIT MISMATCH]") : "");
}

void verify_batch_invariance(
    const char* label,
    int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group,
    float scale, bool sigmoid,
    const std::vector<int32_t>& batch_sizes) {
  const int32_t max_m = *std::max_element(batch_sizes.begin(), batch_sizes.end());
  SplitMix64 rng(0x50400001ull ^ (static_cast<uint64_t>(experts) << 16) ^ static_cast<uint64_t>(n_group));
  std::vector<float> all_logits(static_cast<size_t>(max_m) * experts);
  std::vector<float> bias(static_cast<size_t>(experts));
  for (float& v : all_logits) v = rng.next_sym(4.0f);
  for (float& v : bias) v = rng.next_sym(0.25f);

  // Sample rows to check M=1 bitwise equality against every batch size containing that row.
  std::vector<int32_t> probe_rows;
  for (int32_t r = 0; r < std::min(max_m, 16); ++r) probe_rows.push_back(r);
  for (int32_t m : batch_sizes) {
    if (m > 16) {
      probe_rows.push_back(m / 2);
      probe_rows.push_back(m - 1);
    }
  }
  std::sort(probe_rows.begin(), probe_rows.end());
  probe_rows.erase(std::unique(probe_rows.begin(), probe_rows.end()), probe_rows.end());

  std::vector<GpuRunResult> single_row_refs;
  single_row_refs.reserve(probe_rows.size());
  for (int32_t r : probe_rows) {
    std::vector<float> row_logits(
        all_logits.begin() + static_cast<size_t>(r) * experts,
        all_logits.begin() + static_cast<size_t>(r + 1) * experts);
    single_row_refs.push_back(run_gpu_grouped(row_logits, bias, 1, experts, topk,
                                              n_group, topk_group, scale, sigmoid));
  }

  for (int32_t m : batch_sizes) {
    std::vector<float> sub_logits(all_logits.begin(), all_logits.begin() + static_cast<size_t>(m) * experts);
    // Also verify every batch size against CPU oracle!
    verify_against_cpu(label, sub_logits, bias, m, experts, topk, n_group, topk_group, scale, sigmoid, false);

    GpuRunResult batch = run_gpu_grouped(sub_logits, bias, m, experts, topk,
                                         n_group, topk_group, scale, sigmoid);
    int bit_diffs = 0;
    for (size_t pi = 0; pi < probe_rows.size(); ++pi) {
      const int32_t r = probe_rows[pi];
      if (r >= m) continue;
      const GpuRunResult& ref = single_row_refs[pi];
      for (int32_t e = 0; e < experts; ++e) {
        if (f32_bits(batch.scores[static_cast<size_t>(r) * experts + e]) != f32_bits(ref.scores[e])) {
          ++bit_diffs;
        }
      }
      for (int32_t k = 0; k < topk; ++k) {
        if (batch.ids[static_cast<size_t>(r) * topk + k] != ref.ids[k]) ++bit_diffs;
        if (f32_bits(batch.weights[static_cast<size_t>(r) * topk + k]) != f32_bits(ref.weights[k])) {
          ++bit_diffs;
        }
      }
    }
    check(bit_diffs == 0, "batch vs M=1 bitwise invariance", bit_diffs, m);
  }
}

void verify_live_rows_contract(
    const char* label,
    int32_t bucket_rows, int32_t live_rows,
    int32_t experts, int32_t topk,
    int32_t n_group, int32_t topk_group,
    float scale, bool sigmoid) {
  SplitMix64 rng(0x77770001ull ^ static_cast<uint64_t>(bucket_rows * 131 + live_rows));
  std::vector<float> logits(static_cast<size_t>(bucket_rows) * experts);
  std::vector<float> bias(static_cast<size_t>(experts));
  for (float& v : logits) v = rng.next_sym(4.0f);
  for (float& v : bias) v = rng.next_sym(0.25f);

  // Poison padded rows with signaling-like NaN bit pattern to prove padded rows
  // never touch logits (neither read nor rewrite in place).
  const uint32_t poison_bits = 0x7fc01234u;
  const float poison_val = bits_to_f32(poison_bits);
  std::vector<float> padded_logits = logits;
  for (int32_t r = live_rows; r < bucket_rows; ++r) {
    for (int32_t e = 0; e < experts; ++e) {
      padded_logits[static_cast<size_t>(r) * experts + e] = poison_val;
    }
  }

  GpuRunResult exact = run_gpu_grouped(
      std::vector<float>(logits.begin(), logits.begin() + static_cast<size_t>(live_rows) * experts),
      bias, live_rows, experts, topk, n_group, topk_group, scale, sigmoid);
  GpuRunResult live = run_gpu_grouped(
      padded_logits, bias, bucket_rows, experts, topk, n_group, topk_group, scale, sigmoid,
      live_rows, false);

  int live_diffs = 0;
  for (int32_t r = 0; r < live_rows; ++r) {
    for (int32_t e = 0; e < experts; ++e) {
      if (f32_bits(live.scores[static_cast<size_t>(r) * experts + e]) !=
          f32_bits(exact.scores[static_cast<size_t>(r) * experts + e])) {
        ++live_diffs;
      }
    }
    for (int32_t k = 0; k < topk; ++k) {
      if (live.ids[static_cast<size_t>(r) * topk + k] != exact.ids[static_cast<size_t>(r) * topk + k]) {
        ++live_diffs;
      }
      if (f32_bits(live.weights[static_cast<size_t>(r) * topk + k]) !=
          f32_bits(exact.weights[static_cast<size_t>(r) * topk + k])) {
        ++live_diffs;
      }
    }
  }
  int pad_diffs = 0;
  for (int32_t r = live_rows; r < bucket_rows; ++r) {
    for (int32_t e = 0; e < experts; ++e) {
      if (f32_bits(live.scores[static_cast<size_t>(r) * experts + e]) != poison_bits) {
        ++pad_diffs;
      }
    }
    for (int32_t k = 0; k < topk; ++k) {
      if (live.ids[static_cast<size_t>(r) * topk + k] != UINT32_MAX) ++pad_diffs;
      if (f32_bits(live.weights[static_cast<size_t>(r) * topk + k]) != 0u) ++pad_diffs;
    }
  }
  check(live_diffs == 0, label, live_diffs, live_rows);
  check(pad_diffs == 0, label, pad_diffs, bucket_rows - live_rows);

  // Also verify null live_rows_ptr matches exact launch on full bucket.
  GpuRunResult full_exact = run_gpu_grouped(
      logits, bias, bucket_rows, experts, topk, n_group, topk_group, scale, sigmoid);
  GpuRunResult null_live = run_gpu_grouped(
      logits, bias, bucket_rows, experts, topk, n_group, topk_group, scale, sigmoid,
      0, true);
  int null_diffs = 0;
  for (size_t i = 0; i < full_exact.scores.size(); ++i) {
    if (f32_bits(full_exact.scores[i]) != f32_bits(null_live.scores[i])) ++null_diffs;
  }
  for (size_t i = 0; i < full_exact.ids.size(); ++i) {
    if (full_exact.ids[i] != null_live.ids[i]) ++null_diffs;
    if (f32_bits(full_exact.weights[i]) != f32_bits(null_live.weights[i])) ++null_diffs;
  }
  check(null_diffs == 0, "null live_rows_ptr exact parity", null_diffs, bucket_rows);
  std::printf("  %-36s B=%-3d live=%-3d E=%-4d G=%-2d TG=%-2d K=%-2d | live_diff=%d pad_diff=%d null_diff=%d\n",
              label, bucket_rows, live_rows, experts, n_group, topk_group, topk,
              live_diffs, pad_diffs, null_diffs);
}

void verify_ungrouped_parity(int32_t rows, int32_t experts, int32_t topk,
                             int32_t n_group, int32_t topk_group,
                             float scale, bool sigmoid) {
  SplitMix64 rng(0x99990001ull ^ static_cast<uint64_t>(experts * 31 + n_group));
  std::vector<float> logits(static_cast<size_t>(rows) * experts);
  std::vector<float> bias(static_cast<size_t>(experts));
  for (float& v : logits) v = rng.next_sym(4.0f);
  for (float& v : bias) v = rng.next_sym(0.3f);

  GpuRunResult ctrl = run_gpu_ungrouped_control(logits, bias, rows, experts, topk, scale, sigmoid);
  GpuRunResult grp = run_gpu_grouped(logits, bias, rows, experts, topk, n_group, topk_group, scale, sigmoid);
  int diffs = 0;
  for (size_t i = 0; i < ctrl.scores.size(); ++i) {
    if (f32_bits(ctrl.scores[i]) != f32_bits(grp.scores[i])) ++diffs;
  }
  for (size_t i = 0; i < ctrl.ids.size(); ++i) {
    if (ctrl.ids[i] != grp.ids[i]) ++diffs;
    if (f32_bits(ctrl.weights[i]) != f32_bits(grp.weights[i])) ++diffs;
  }
  check(diffs == 0, "ungrouped parity vs cuteafd_router_select", diffs, experts);
  std::printf("  %-36s M=%-4d E=%-4d G=%-3d TG=%-2d K=%-2d sig=%d | bit_diffs_vs_control=%d\n",
              "ungrouped_control_parity", rows, experts, n_group, topk_group, topk,
              sigmoid ? 1 : 0, diffs);
}

void verify_adversarial_cases() {
  // 1. All-ties across Ling 512/8/4/8, non-warp 64/4/2/2, and n_group>32 512/64/16/8.
  for (auto cfg : std::vector<std::tuple<int32_t, int32_t, int32_t, int32_t>>{
           {512, 8, 4, 8}, {64, 4, 2, 2}, {512, 64, 16, 8}, {1024, 16, 4, 16}}) {
    const auto [e, ng, tg, k] = cfg;
    std::vector<float> logits(2 * static_cast<size_t>(e), 0.0f);
    std::vector<float> bias(static_cast<size_t>(e), 0.0f);
    verify_against_cpu("adversarial_all_ties", logits, bias, 2, e, k, ng, tg, 2.5f, true, true);
  }

  // 2. Group-score exact tie at topk_group boundary + top-2 vs top-1 discriminator + negative biases!
  {
    const int32_t e = 16, ng = 4, tg = 1, k = 4;
    std::vector<float> logits(16, 0.0f);  // all scores == 0.5f exact
    // Group 0: [-5, -5, -5, -5] -> choice [-4.5]*4 -> top2 = -9.0
    // Group 1: [-2, -2, -10, -10] -> choice [-1.5, -1.5, -9.5, -9.5] -> top2 = -3.0
    // Group 2: [-2, -2, -3, -3] -> choice [-1.5, -1.5, -2.5, -2.5] -> top2 = -3.0 (TIES Group 1!)
    // Group 3: [-0.25, -10, -10, -10] -> choice [0.25, -9.5, -9.5, -9.5] -> top2 = -9.25 (has global max 0.25!)
    std::vector<float> bias = {
      -5.0f, -5.0f, -5.0f, -5.0f,
      -2.0f, -2.0f, -10.0f, -10.0f,
      -2.0f, -2.0f, -3.0f, -3.0f,
      -0.25f, -10.0f, -10.0f, -10.0f,
    };
    verify_against_cpu("adversarial_group_tie_neg_bias", logits, bias, 1, e, k, ng, tg, 2.5f, true, true);
    GpuRunResult res = run_gpu_grouped(logits, bias, 1, e, k, ng, tg, 2.5f, true);
    // Group 1 must win over Group 2 (lower group index), and Group 3's expert 12 must be excluded!
    check(res.ids[0] == 4 && res.ids[1] == 5 && res.ids[2] == 6 && res.ids[3] == 7,
          "group 1 exact tie winner", res.ids[0], res.ids[3]);
  }

  // 3. Same top-2 vs top-1 discriminator on Ling 512/8/4/8 (warp-aligned path!).
  {
    const int32_t e = 512, ng = 8, tg = 4, k = 8;
    std::vector<float> logits(512, 0.0f);  // all scores == 0.5f exact
    std::vector<float> bias(512, -10.0f);
    // Group 0: single massive expert (+50) -> top2 = 50.5 + (-9.5) = 41.0
    bias[0] = 50.0f;
    // Groups 1, 3, 5, 7: two experts each at +25 -> top2 = 25.5 + 25.5 = 51.0 (beats Group 0!)
    // Group 6 also ties at 51.0 -> lower group indices {1, 3, 5, 6} win over {7}!
    for (int32_t g : {1, 3, 5, 6, 7}) {
      bias[g * 64 + 10] = 25.0f;
      bias[g * 64 + 45] = 25.0f;
    }
    verify_against_cpu("adversarial_ling_top2_vs_top1_tie", logits, bias, 1, e, k, ng, tg, 2.5f, true, true);
    GpuRunResult res = run_gpu_grouped(logits, bias, 1, e, k, ng, tg, 2.5f, true);
    const uint32_t expected[8] = {
      1 * 64 + 10, 1 * 64 + 45, 3 * 64 + 10, 3 * 64 + 45,
      5 * 64 + 10, 5 * 64 + 45, 6 * 64 + 10, 6 * 64 + 45,
    };
    for (int i = 0; i < 8; ++i) {
      check(res.ids[i] == expected[i], "ling top2 discriminator + group tie", res.ids[i], expected[i]);
    }
  }

  // 4. Zero-sum edge case (-1000 logits -> sigmoid underflows to 0.0f -> 0/(0+1e-20)*scale == 0.0f).
  {
    const int32_t e = 512, ng = 8, tg = 4, k = 8;
    std::vector<float> logits(2 * 512, -1000.0f);
    std::vector<float> bias(512, 0.0f);
    bias[4 * 64 + 3] = 1.0f;
    bias[4 * 64 + 40] = 1.0f;
    verify_against_cpu("adversarial_zero_sum_underflow", logits, bias, 2, e, k, ng, tg, 2.5f, true, true);
  }

  // 5. 1-ULP near-ties on group scores and expert scores (exact score=0.5f, biases 1 ULP apart).
  {
    const int32_t e = 512, ng = 8, tg = 4, k = 8;
    std::vector<float> logits(512, 0.0f);  // exact 0.5f
    std::vector<float> bias(512, 0.0f);
    float b = 1.0f;
    for (int32_t g = 0; g < ng; ++g) {
      bias[g * 64 + 0] = b;
      bias[g * 64 + 33] = std::nextafterf(b, 2.0f);
      b = std::nextafterf(b, 2.0f);
    }
    verify_against_cpu("adversarial_1ulp_near_ties", logits, bias, 1, e, k, ng, tg, 2.5f, true, true);
  }

  // 6. Case A (Review #1449 I4): 64 experts, 2 surviving groups, top_k=1, zero logits,
  // NaN bias at expert 0, positive bias at expert 32 -> must select expert 32 on both GPU & CPU.
  {
    std::vector<float> logits(64, 0.0f);
    std::vector<float> bias(64, 0.0f);
    bias[0] = std::numeric_limits<float>::quiet_NaN();
    bias[32] = 1.0f;
    for (auto [ng, tg] : std::vector<std::pair<int32_t, int32_t>>{{2, 2}, {4, 2}}) {
      verify_against_cpu("adversarial_case_a_nan_bias_e0", logits, bias, 1, 64, 1, ng, tg, 2.5f, true, true);
      GpuRunResult res = run_gpu_grouped(logits, bias, 1, 64, 1, ng, tg, 2.5f, true);
      check(res.ids[0] == 32u, "case A selects expert 32", res.ids[0], ng);
    }
  }

  // 7. Case B (Review #1449 I7): active rows with all-NaN logits across n_group<=32,
  // many-group (32 < n_group <= 512), non-warp-aligned, and wide (E > 512) shapes.
  // Must produce 0 OOB accesses under compute-sanitizer memcheck and pick [0..topk-1].
  for (auto cfg : std::vector<std::tuple<const char*, int32_t, int32_t, int32_t, int32_t>>{
           {"adversarial_case_b_allnan_512_8", 512, 8, 4, 8},
           {"adversarial_case_b_allnan_512_64", 512, 64, 16, 8},
           {"adversarial_case_b_allnan_64_4", 64, 4, 2, 2},
           {"adversarial_case_b_allnan_1024_512", 1024, 512, 16, 16},
       }) {
    const auto [name, e, ng, tg, k] = cfg;
    std::vector<float> logits(2 * static_cast<size_t>(e), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> bias(static_cast<size_t>(e), 0.0f);
    verify_against_cpu(name, logits, bias, 2, e, k, ng, tg, 2.5f, true, false);
    GpuRunResult res = run_gpu_grouped(logits, bias, 2, e, k, ng, tg, 2.5f, true);
    for (int r = 0; r < 2; ++r) {
      for (int rank = 0; rank < k; ++rank) {
        check(res.ids[static_cast<size_t>(r) * k + rank] == static_cast<uint32_t>(rank),
              name, res.ids[static_cast<size_t>(r) * k + rank], rank);
        check(std::isnan(res.weights[static_cast<size_t>(r) * k + rank]), name, r, rank);
      }
    }
  }

  // Case B live-rows check: active rows all-NaN + padded rows poisoned -> padded rows stay untouched.
  {
    const int32_t bucket = 8, live = 3, e = 512, ng = 64, tg = 16, k = 8;
    const uint32_t poison_bits = 0x7fc01234u;
    std::vector<float> logits(static_cast<size_t>(bucket) * e, std::numeric_limits<float>::quiet_NaN());
    for (int32_t r = live; r < bucket; ++r) {
      for (int32_t j = 0; j < e; ++j) {
        logits[static_cast<size_t>(r) * e + j] = bits_to_f32(poison_bits);
      }
    }
    std::vector<float> bias(static_cast<size_t>(e), 0.0f);
    GpuRunResult res = run_gpu_grouped(logits, bias, bucket, e, k, ng, tg, 2.5f, true, live, false);
    for (int32_t r = 0; r < live; ++r) {
      for (int32_t rank = 0; rank < k; ++rank) {
        check(res.ids[static_cast<size_t>(r) * k + rank] == static_cast<uint32_t>(rank),
              "case B live active row ids", res.ids[static_cast<size_t>(r) * k + rank], rank);
      }
    }
    for (int32_t r = live; r < bucket; ++r) {
      for (int32_t j = 0; j < e; ++j) {
        check(f32_bits(res.scores[static_cast<size_t>(r) * e + j]) == poison_bits,
              "case B live padded logits untouched", r, j);
      }
      for (int32_t rank = 0; rank < k; ++rank) {
        check(res.ids[static_cast<size_t>(r) * k + rank] == UINT32_MAX, "case B live padded id", r, rank);
        check(f32_bits(res.weights[static_cast<size_t>(r) * k + rank]) == 0u, "case B live padded weight", r, rank);
      }
    }
  }

  // 8. Case C (Review #1449 I6): eligible Group 2 has -inf (and -inf + NaN) scores while excluded
  // lower-index Groups 0 and 1 have -inf (or +100 with -inf peers) -> only Group 2 experts selected.
  {
    const int32_t e = 16, ng = 4, tg = 1, k = 4;
    std::vector<float> logits(16, 0.0f);
    std::vector<float> bias(16, -std::numeric_limits<float>::infinity());
    bias[8] = 1.0f;
    bias[9] = 2.0f;
    verify_against_cpu("adversarial_case_c_neginf_elig", logits, bias, 1, e, k, ng, tg, 2.5f, true, true);
    GpuRunResult res = run_gpu_grouped(logits, bias, 1, e, k, ng, tg, 2.5f, true);
    check(res.ids[0] == 9u && res.ids[1] == 8u && res.ids[2] == 10u && res.ids[3] == 11u,
          "case C neginf eligible group isolation", res.ids[2], res.ids[3]);

    bias[0] = 100.0f;
    bias[10] = std::numeric_limits<float>::quiet_NaN();
    verify_against_cpu("adversarial_case_c_neginf_vs_nan", logits, bias, 1, e, k, ng, tg, 2.5f, true, true);
    GpuRunResult res2 = run_gpu_grouped(logits, bias, 1, e, k, ng, tg, 2.5f, true);
    check(res2.ids[0] == 9u && res2.ids[1] == 8u && res2.ids[2] == 11u && res2.ids[3] == 10u,
          "case C neginf beats nan in eligible group", res2.ids[2], res2.ids[3]);
  }
}

void verify_host_nonfinite_cases() {
  std::vector<float> scores, weights;
  std::vector<uint32_t> ids;

  // Case A (I4): 64 experts, 2 surviving groups, top_k=1, NaN bias at expert 0, +1 bias at expert 32.
  {
    std::vector<float> logits(64, 0.0f);
    std::vector<float> bias(64, 0.0f);
    bias[0] = std::numeric_limits<float>::quiet_NaN();
    bias[32] = 1.0f;
    for (auto [ng, tg] : std::vector<std::pair<int32_t, int32_t>>{{2, 2}, {4, 2}}) {
      cpu_router_select_grouped(logits.data(), bias.data(), 1, 64, 1, ng, tg, 2.5f, true,
                                scores, ids, weights);
      check(ids.size() == 1 && ids[0] == 32u, "host case A selects expert 32", ids[0], ng);
    }
  }

  // Case B (I7): all-NaN active row -> deterministic lowest eligible indices [0..topk-1].
  for (auto cfg : std::vector<std::tuple<int32_t, int32_t, int32_t, int32_t>>{
           {512, 8, 4, 8}, {512, 64, 16, 8}}) {
    const auto [e, ng, tg, k] = cfg;
    std::vector<float> logits(static_cast<size_t>(e), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> bias(static_cast<size_t>(e), 0.0f);
    cpu_router_select_grouped(logits.data(), bias.data(), 1, e, k, ng, tg, 2.5f, true,
                              scores, ids, weights);
    for (int32_t rank = 0; rank < k; ++rank) {
      check(ids[rank] == static_cast<uint32_t>(rank), "host case B all-NaN id", ids[rank], rank);
    }
  }

  // Case C (I6): eligible Group 2 with -inf / NaN vs excluded lower-index Groups 0 & 1 with -inf.
  {
    std::vector<float> logits(16, 0.0f);
    std::vector<float> bias(16, -std::numeric_limits<float>::infinity());
    bias[8] = 1.0f;
    bias[9] = 2.0f;
    cpu_router_select_grouped(logits.data(), bias.data(), 1, 16, 4, 4, 1, 2.5f, true,
                              scores, ids, weights);
    check(ids[0] == 9u && ids[1] == 8u && ids[2] == 10u && ids[3] == 11u,
          "host case C neginf eligible group isolation", ids[2], ids[3]);
    bias[0] = 100.0f;
    bias[10] = std::numeric_limits<float>::quiet_NaN();
    cpu_router_select_grouped(logits.data(), bias.data(), 1, 16, 4, 4, 1, 2.5f, true,
                              scores, ids, weights);
    check(ids[0] == 9u && ids[1] == 8u && ids[2] == 11u && ids[3] == 10u,
          "host case C neginf beats nan in eligible group", ids[2], ids[3]);
  }
}

void verify_invalid_args() {
  float* d_logits = reinterpret_cast<float*>(static_cast<uintptr_t>(0x10000));
  const float* d_bias = reinterpret_cast<const float*>(static_cast<uintptr_t>(0x200000));
  uint32_t* d_ids = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(0x300000));
  float* d_routing = reinterpret_cast<float*>(static_cast<uintptr_t>(0x400000));
  const uint32_t* d_live = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(0x500000));

  auto expect_invalid = [&](int32_t status, const char* what) {
    check(status == cudaErrorInvalidValue, what, status, cudaErrorInvalidValue);
  };

  // Parameter bounds
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 0, 512, 8, 8, 4, 2.5f, 1, nullptr), "rows=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 65537, 512, 8, 8, 4, 2.5f, 1, nullptr), "rows>65536");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 0, 1, 1, 1, 1.0f, 1, nullptr), "experts=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 1025, 8, 1, 1, 1.0f, 1, nullptr), "experts>1024");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 0, 8, 4, 2.5f, 1, nullptr), "topk=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 17, 8, 4, 2.5f, 1, nullptr), "topk>16");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 4, 5, 1, 1, 1.0f, 1, nullptr), "topk>experts");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 0, 1, 2.5f, 1, nullptr), "n_group=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 6, 4, 2.5f, 1, nullptr), "experts%n_group!=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 0, 2.5f, 1, nullptr), "topk_group=0");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 9, 2.5f, 1, nullptr), "topk_group>n_group");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 8, 2, 8, 4, 1.0f, 1, nullptr), "group_size<2");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 16, 5, 8, 2, 1.0f, 1, nullptr), "topk>surviving");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, std::numeric_limits<float>::quiet_NaN(), 1, nullptr), "nan_scale");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, std::numeric_limits<float>::infinity(), 1, nullptr), "inf_scale");

  // Null, misaligned, overlapping buffers
  expect_invalid(cuteafd_router_select_grouped(nullptr, d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "null_logits");
  expect_invalid(cuteafd_router_select_grouped(d_logits, nullptr, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "null_bias");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, nullptr, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "null_ids");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, nullptr, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "null_routing");
  expect_invalid(cuteafd_router_select_grouped(reinterpret_cast<float*>(static_cast<uintptr_t>(0x10002)), d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "misaligned_logits");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_bias, d_ids, reinterpret_cast<float*>(d_ids), 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "overlap_ids_routing");
  expect_invalid(cuteafd_router_select_grouped(d_logits, d_logits, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, nullptr), "overlap_logits_bias");

  // Live variant checks
  expect_invalid(cuteafd_router_select_grouped_live(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 6, 4, 2.5f, 1, d_live, nullptr), "live_bad_n_group");
  expect_invalid(cuteafd_router_select_grouped_live(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(0x500002)), nullptr), "live_misaligned");
  expect_invalid(cuteafd_router_select_grouped_live(d_logits, d_bias, d_ids, d_routing, 1, 512, 8, 8, 4, 2.5f, 1, d_ids, nullptr), "live_overlap_ids");
  std::printf("  %-36s checked 25 fail-closed cases\n", "invalid_args_rejection");
}

}  // namespace

int main(int argc, char** argv) {
  bool host_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--host-only") host_only = true;
  }

  // Step 1: Host golden fixture digest (always runs, even without GPU).
  GoldenFixture golden = make_golden_fixture();
  std::vector<float> g_scores, g_weights;
  std::vector<uint32_t> g_ids;
  cpu_router_select_grouped(golden.logits.data(), golden.bias.data(),
                            golden.rows, golden.experts, golden.topk,
                            golden.n_group, golden.topk_group, golden.scale, true,
                            g_scores, g_ids, g_weights);
  const uint64_t cpu_digest = compute_fixture_digest(g_scores, g_ids, g_weights);
  check(cpu_digest == kExpectedGoldenDigest, "host golden digest mismatch",
        static_cast<long long>(cpu_digest), static_cast<long long>(kExpectedGoldenDigest));
  // Sanity assertions on Row 1 (group 0 has 1 hot expert, groups 2,3,5,7 have 2 hot experts each).
  for (int k = 0; k < 8; ++k) {
    const uint32_t eid = g_ids[1 * 8 + k];
    const uint32_t grp = eid / 64;
    check(grp == 2 || grp == 3 || grp == 5 || grp == 7, "golden row1 surviving groups", grp, eid);
  }
  // Sanity assertion on Row 2 (all logits -1000 -> weights exact 0.0f).
  for (int k = 0; k < 8; ++k) {
    check(f32_bits(g_weights[2 * 8 + k]) == 0u, "golden row2 zero weights", k);
  }
  std::printf("host golden_digest=0x%016llx\n", static_cast<unsigned long long>(cpu_digest));
  verify_host_nonfinite_cases();

  if (host_only) {
    std::printf("%s (host-only, failures=%d)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
  }
  if (g_failures != 0) {
    std::printf("FAIL (host checks failed before CUDA check, failures=%d)\n", g_failures);
    return 1;
  }

  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    std::printf("SKIP: no CUDA device (host checks passed)\n");
    return 77;
  }
  cudaDeviceProp prop{};
  CUDA_MUST(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  // Golden fixture GPU 0-bit exact match + digest parity.
  verify_against_cpu("golden_ling_512_8_4_8", golden.logits, golden.bias,
                     golden.rows, golden.experts, golden.topk,
                     golden.n_group, golden.topk_group, golden.scale, true, true);
  GpuRunResult golden_gpu = run_gpu_grouped(
      golden.logits, golden.bias, golden.rows, golden.experts, golden.topk,
      golden.n_group, golden.topk_group, golden.scale, true);
  const uint64_t gpu_digest = compute_fixture_digest(golden_gpu.scores, golden_gpu.ids, golden_gpu.weights);
  check(gpu_digest == cpu_digest, "golden GPU vs CPU digest",
        static_cast<long long>(gpu_digest), static_cast<long long>(cpu_digest));
  std::printf("gpu  golden_digest=0x%016llx (match=%s)\n",
              static_cast<unsigned long long>(gpu_digest), gpu_digest == cpu_digest ? "YES" : "NO");

  // Production Ling-3.2-flash shape + full batch invariance sweep.
  verify_batch_invariance("ling_512_8_4_8_batch_inv", 512, 8, 8, 4, 2.5f, true,
                          {1, 2, 7, 64, 128, 1024, 4096});

  // General and edge shapes (warp-aligned, non-warp-aligned, n_group>32, wide E>512, sqrtsoftplus).
  struct ShapeCase {
    const char* name;
    int32_t rows, experts, n_group, topk_group, topk;
    float scale;
    bool sigmoid;
  };
  const ShapeCase shapes[] = {
    {"dsv3_256_8_4_8",         64,  256,   8,  4,  8, 2.5f, true},
    {"gen_128_4_2_4",          64,  128,   4,  2,  4, 1.5f, true},
    {"gen_64_4_2_2_nonwarp",   64,   64,   4,  2,  2, 2.0f, true},
    {"dsv2_160_8_3_6_nonwarp", 64,  160,   8,  3,  6, 1.0f, true},
    {"tiny_12_4_2_3_odd",      32,   12,   4,  2,  3, 1.25f, true},
    {"min_6_3_2_2_gs2",        32,    6,   3,  2,  2, 1.0f, true},
    {"many_groups_512_64_16",  32,  512,  64, 16,  8, 2.5f, true},
    {"many_groups_512_256_8",  16,  512, 256,  8,  8, 2.5f, true},
    {"wide_1024_16_4_16",      32, 1024,  16,  4, 16, 1.0f, true},
    {"wide_1024_8_4_8",        32, 1024,   8,  4,  8, 2.5f, true},
    {"wide_1024_512_16_16",    16, 1024, 512, 16, 16, 1.0f, true},
    {"wide_768_12_4_12",       32,  768,  12,  4, 12, 1.5f, true},
    {"wide_750_15_5_10_nw",    32,  750,  15,  5, 10, 1.5f, true},
    {"sqrtsoftplus_256_8_4_6", 32,  256,   8,  4,  6, 1.5f, false},
  };
  for (const auto& sc : shapes) {
    SplitMix64 rng(0x12345678ull ^ static_cast<uint64_t>(sc.experts * 97 + sc.n_group * 17 + sc.topk));
    std::vector<float> logits(static_cast<size_t>(sc.rows) * sc.experts);
    std::vector<float> bias(static_cast<size_t>(sc.experts));
    for (float& v : logits) v = rng.next_sym(4.0f);
    for (float& v : bias) v = rng.next_sym(0.3f);
    verify_against_cpu(sc.name, logits, bias, sc.rows, sc.experts, sc.topk,
                       sc.n_group, sc.topk_group, sc.scale, sc.sigmoid, false);
  }

  // Batch invariance on non-warp-aligned and wide shapes too!
  verify_batch_invariance("nonwarp_64_4_2_2_batch_inv", 64, 2, 4, 2, 2.0f, true, {1, 7, 64, 256});
  verify_batch_invariance("wide_1024_16_4_16_batch_inv", 1024, 16, 16, 4, 1.0f, true, {1, 7, 64, 256});

  // Live-row bucketed graph checks.
  for (int32_t lr : {1, 7, 31, 64}) {
    verify_live_rows_contract("live_ling_512_8_4_8", 64, lr, 512, 8, 8, 4, 2.5f, true);
  }
  verify_live_rows_contract("live_wide_1024_16_4_16", 16, 5, 1024, 16, 16, 4, 1.0f, true);
  verify_live_rows_contract("live_many_512_64_16_8", 16, 5, 512, 8, 64, 16, 2.5f, true);
  verify_live_rows_contract("live_ungrouped_512_1_1_8", 16, 7, 512, 8, 1, 1, 2.5f, true);

  // Bit-exact parity with existing cuteafd_router_select for n_group=1 and topk_group==n_group!
  verify_ungrouped_parity(32, 512, 8, 1, 1, 2.5f, true);
  verify_ungrouped_parity(32, 512, 8, 8, 8, 2.5f, true);
  verify_ungrouped_parity(32, 896, 16, 1, 1, 1.0f, true);
  verify_ungrouped_parity(16, 256, 6, 1, 1, 1.5f, false);
  verify_ungrouped_parity(8, 1, 1, 1, 1, 1.0f, true);
  // Also verify rows > 4096 with n_group=1 matches M=1 bitwise!
  verify_batch_invariance("ungrouped_512_rows_gt_4096", 512, 8, 1, 1, 2.5f, true, {1, 64, 4097});

  // Adversarial cases.
  verify_adversarial_cases();

  // Invalid argument rejection.
  verify_invalid_args();

  std::printf("%s (failures=%d)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}
