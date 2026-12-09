// CTest harness: cuteafd_router_select_softmax_warp (one warp per row) against
// cuteafd_router_select_softmax (one 512-thread block per row). Both must give
// bit-identical ids and weights for every non-NaN input: random logits, heavy
// ties, -inf entries (fewer finite experts than topk), all-equal rows, wide
// magnitudes, every rows-per-block remainder, with and without BF16 rounding.
// Also cuteafd_router_fold_select_softmax_warp (#552 stage 3): four FP32 split-K parts folded in
// increasing order and rounded once to BF16 (FoldScores), then selected, against the host fold fed
// to the block kernel. Prints the C1 Qwen4 MoE (256 experts, top-8) latency of all three.
//
// Exit 0 PASS, 1 FAIL, 77 when no CUDA device is available.
#include <cuda_runtime.h>
#include "cuteafd_router.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

enum class Fill { Normal, Ties, NegInf, AllEqual, Wide };

std::vector<float> make(int rows, int experts, Fill fill, std::mt19937& gen) {
  std::vector<float> v(size_t(rows) * experts);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::uniform_int_distribution<int> small(0, 5), coin(0, 3);
  for (size_t i = 0; i < v.size(); ++i) {
    switch (fill) {
      case Fill::Normal: v[i] = normal(gen); break;
      case Fill::Ties: v[i] = 0.25f * float(small(gen)); break;
      case Fill::NegInf: v[i] = coin(gen) ? -std::numeric_limits<float>::infinity() : normal(gen); break;
      case Fill::AllEqual: v[i] = 1.5f; break;
      case Fill::Wide: v[i] = normal(gen) * (coin(gen) ? 1.0f : 300.0f); break;
    }
  }
  return v;
}

void compare(int rows, int experts, int topk, int round_bf16, Fill fill, std::mt19937& gen) {
  const std::vector<float> host = make(rows, experts, fill, gen);
  float *logits, *wa, *wb; uint32_t *ia, *ib;
  const size_t routes = size_t(rows) * topk;
  CHECK_CUDA(cudaMalloc(&logits, host.size() * 4));
  CHECK_CUDA(cudaMalloc(&wa, routes * 4)); CHECK_CUDA(cudaMalloc(&wb, routes * 4));
  CHECK_CUDA(cudaMalloc(&ia, routes * 4)); CHECK_CUDA(cudaMalloc(&ib, routes * 4));
  CHECK_CUDA(cudaMemcpy(logits, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(wa, 0xcd, routes * 4)); CHECK_CUDA(cudaMemset(wb, 0xab, routes * 4));
  CHECK_CUDA(cudaMemset(ia, 0xcd, routes * 4)); CHECK_CUDA(cudaMemset(ib, 0xab, routes * 4));
  if (cuteafd_router_select_softmax(logits, ia, wa, rows, experts, topk, 1.0f, round_bf16, nullptr) ||
      cuteafd_router_select_softmax_warp(logits, ib, wb, rows, experts, topk, 1.0f, round_bf16, nullptr)) {
    std::fprintf(stderr, "FAIL: launch rows=%d experts=%d topk=%d\n", rows, experts, topk); ++g_failures; return;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint32_t> a(routes * 2), b(routes * 2);
  CHECK_CUDA(cudaMemcpy(a.data(), ia, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(a.data() + routes, wa, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(b.data(), ib, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(b.data() + routes, wb, routes * 4, cudaMemcpyDeviceToHost));
  if (std::memcmp(a.data(), b.data(), a.size() * 4)) {
    ++g_failures;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) {
      std::fprintf(stderr, "FAIL: rows=%d experts=%d topk=%d bf16=%d fill=%d %s[%zu] %08x vs %08x\n", rows, experts,
                   topk, round_bf16, int(fill), i < routes ? "id" : "weight", i % routes, a[i], b[i]);
      break;
    }
  }
  cudaFree(logits); cudaFree(wa); cudaFree(wb); cudaFree(ia); cudaFree(ib);
}

float time_us(bool warp, int rows) {
  const int experts = 256, topk = 8, reps = 2000;
  float *logits, *w; uint32_t* ids;
  CHECK_CUDA(cudaMalloc(&logits, size_t(rows) * experts * 4));
  CHECK_CUDA(cudaMalloc(&w, size_t(rows) * topk * 4)); CHECK_CUDA(cudaMalloc(&ids, size_t(rows) * topk * 4));
  CHECK_CUDA(cudaMemset(logits, 0, size_t(rows) * experts * 4));
  cudaEvent_t start, stop; CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop));
  auto launch = [&] { return warp ? cuteafd_router_select_softmax_warp(logits, ids, w, rows, experts, topk, 1.0f, 1, nullptr)
                                  : cuteafd_router_select_softmax(logits, ids, w, rows, experts, topk, 1.0f, 1, nullptr); };
  for (int i = 0; i < 50; ++i) launch();
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < reps; ++i) launch();
  CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop));
  float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  cudaFree(logits); cudaFree(w); cudaFree(ids);
  return 1000.0f * ms / reps;
}

}  // namespace

uint16_t bf16_rne(float value) {
  uint32_t bits; std::memcpy(&bits, &value, 4);
  if ((bits & 0x7f800000u) == 0x7f800000u) return uint16_t((bits >> 16) | ((bits & 0xffffu) ? 0x40u : 0u));
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float bf16_value(uint16_t half) { uint32_t bits = uint32_t(half) << 16; float value; std::memcpy(&value, &bits, 4); return value; }

void compare_fold(int rows, int part_rows, int experts, int topk, std::mt19937& gen) {
  constexpr int splits = 4;
  std::normal_distribution<float> normal(0.0f, 1.5f);
  const size_t plane = size_t(part_rows) * experts;
  std::vector<float> parts(splits * plane);
  for (float& v : parts) v = normal(gen);
  std::vector<float> folded(size_t(rows) * experts);
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < experts; ++e) {
      float acc = parts[size_t(r) * experts + e];
      for (int p = 1; p < splits; ++p) acc = acc + parts[p * plane + size_t(r) * experts + e];
      folded[size_t(r) * experts + e] = bf16_value(bf16_rne(acc));
    }
  float *d_parts, *d_logits, *wa, *wb; uint32_t *ia, *ib;
  const size_t routes = size_t(rows) * topk;
  CHECK_CUDA(cudaMalloc(&d_parts, parts.size() * 4)); CHECK_CUDA(cudaMalloc(&d_logits, folded.size() * 4));
  CHECK_CUDA(cudaMalloc(&wa, routes * 4)); CHECK_CUDA(cudaMalloc(&wb, routes * 4));
  CHECK_CUDA(cudaMalloc(&ia, routes * 4)); CHECK_CUDA(cudaMalloc(&ib, routes * 4));
  CHECK_CUDA(cudaMemcpy(d_parts, parts.data(), parts.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_logits, folded.data(), folded.size() * 4, cudaMemcpyHostToDevice));
  if (cuteafd_router_select_softmax(d_logits, ia, wa, rows, experts, topk, 1.0f, 1, nullptr) ||
      cuteafd_router_fold_select_softmax_warp(d_parts, splits, part_rows, ib, wb, rows, experts, topk, 1.0f, nullptr)) {
    std::fprintf(stderr, "FAIL: fold launch rows=%d part_rows=%d\n", rows, part_rows); ++g_failures; return;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint32_t> a(routes * 2), b(routes * 2);
  CHECK_CUDA(cudaMemcpy(a.data(), ia, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(a.data() + routes, wa, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(b.data(), ib, routes * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(b.data() + routes, wb, routes * 4, cudaMemcpyDeviceToHost));
  if (std::memcmp(a.data(), b.data(), a.size() * 4)) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: fold rows=%d part_rows=%d experts=%d topk=%d\n", rows, part_rows, experts, topk);
  }
  cudaFree(d_parts); cudaFree(d_logits); cudaFree(wa); cudaFree(wb); cudaFree(ia); cudaFree(ib);
}

float time_fold_us(int rows) {
  constexpr int experts = 256, topk = 8, splits = 4;
  float *parts, *w; uint32_t* ids;
  CHECK_CUDA(cudaMalloc(&parts, size_t(splits) * rows * experts * 4));
  CHECK_CUDA(cudaMalloc(&w, size_t(rows) * topk * 4)); CHECK_CUDA(cudaMalloc(&ids, size_t(rows) * topk * 4));
  CHECK_CUDA(cudaMemset(parts, 0, size_t(splits) * rows * experts * 4));
  cudaEvent_t a, b; CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b));
  for (int i = 0; i < 20; ++i) cuteafd_router_fold_select_softmax_warp(parts, splits, rows, ids, w, rows, experts, topk, 1.0f, nullptr);
  CHECK_CUDA(cudaEventRecord(a));
  for (int i = 0; i < 1000; ++i) cuteafd_router_fold_select_softmax_warp(parts, splits, rows, ids, w, rows, experts, topk, 1.0f, nullptr);
  CHECK_CUDA(cudaEventRecord(b)); CHECK_CUDA(cudaEventSynchronize(b));
  float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
  cudaFree(parts); cudaFree(w); cudaFree(ids);
  return ms;
}

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no CUDA device"); return 77; }
  std::mt19937 gen(552);
  for (int experts : {256, 512, 128, 100, 33, 8})
    for (int topk : {8, 1, 4, 16})
      if (topk <= experts)
        for (int rows : {1, 2, 3, 4, 5, 7, 64, 128, 129})
          for (int round_bf16 : {1, 0})
            for (Fill fill : {Fill::Normal, Fill::Ties, Fill::NegInf, Fill::AllEqual, Fill::Wide})
              compare(rows, experts, topk, round_bf16, fill, gen);
  for (int i = 0; i < 200; ++i) compare(1 + i % 16, 256, 8, 1, i % 2 ? Fill::Ties : Fill::Normal, gen);
  for (int rows : {1, 3, 7, 64, 128})
    for (int pad : {0, 5})
      for (int topk : {8, 1, 16})
        compare_fold(rows, rows + pad, 256, topk, gen);
  if (!cuteafd_router_fold_select_softmax_warp(nullptr, 4, 1, nullptr, nullptr, 1, 256, 8, 1.0f, nullptr)) {
    std::fputs("FAIL: fold null pointers accepted\n", stderr); ++g_failures;
  }
  // Fail closed like the block entry point.
  if (!cuteafd_router_select_softmax_warp(nullptr, nullptr, nullptr, 1, 256, 8, 1.0f, 1, nullptr)) {
    std::fputs("FAIL: null pointers accepted\n", stderr); ++g_failures;
  }
  for (int rows : {1, 8, 64, 128})
    std::printf("256 experts top-8 rows=%d: block %.2f us, warp %.2f us, fold+warp %.2f us per launch\n", rows,
                time_us(false, rows), time_us(true, rows), time_fold_us(rows));
  if (g_failures) { std::fprintf(stderr, "router_softmax_warp_selftest: %d failure(s)\n", g_failures); return 1; }
  std::puts("router_softmax_warp_selftest: PASS");
  return 0;
}
