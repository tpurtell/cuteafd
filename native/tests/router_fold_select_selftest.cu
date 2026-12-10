// CTest harness: cuteafd_router_fold_select_softmax (#552 stage 3, Qwen4 MoE decode) against
// FoldScores followed by cuteafd_router_select_softmax. Four FP32 split-K router parts are summed
// in increasing order and rounded once to BF16 on the host (FoldScores), then selected by the block
// kernel; the fused launch must give bit-identical ids and weights: random parts, sums that tie,
// padded part strides, 1..128 rows, several expert counts and top-k. Prints the Qwen4 MoE (256
// experts, top-8) latency per layer inside a CUDA graph of 40 layers (the decode step's shape) for
// the block select alone, a fold launch plus the block select, and the fused launch.
//
// Exit 0 PASS, 1 FAIL, 77 when no CUDA device is available.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "cuteafd_router.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int kSplits = 4;

uint16_t bf16_rne(float value) {
  uint32_t bits; std::memcpy(&bits, &value, 4);
  if ((bits & 0x7f800000u) == 0x7f800000u) return uint16_t((bits >> 16) | ((bits & 0xffffu) ? 0x40u : 0u));
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float bf16_value(uint16_t half) { uint32_t bits = uint32_t(half) << 16; float value; std::memcpy(&value, &bits, 4); return value; }

void compare(int rows, int part_rows, int experts, int topk, bool ties, std::mt19937& gen) {
  std::normal_distribution<float> normal(0.0f, 1.5f);
  std::uniform_int_distribution<int> small(-2, 2);
  const size_t plane = size_t(part_rows) * experts;
  std::vector<float> parts(kSplits * plane);
  for (float& v : parts) v = ties ? 0.125f * float(small(gen)) : normal(gen);
  std::vector<float> folded(size_t(rows) * experts);
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < experts; ++e) {
      float acc = parts[size_t(r) * experts + e];
      for (int p = 1; p < kSplits; ++p) acc = acc + parts[p * plane + size_t(r) * experts + e];
      folded[size_t(r) * experts + e] = bf16_value(bf16_rne(acc));
    }
  float *d_parts, *d_logits, *wa, *wb; uint32_t *ia, *ib;
  const size_t routes = size_t(rows) * topk;
  CHECK_CUDA(cudaMalloc(&d_parts, parts.size() * 4)); CHECK_CUDA(cudaMalloc(&d_logits, folded.size() * 4));
  CHECK_CUDA(cudaMalloc(&wa, routes * 4)); CHECK_CUDA(cudaMalloc(&wb, routes * 4));
  CHECK_CUDA(cudaMalloc(&ia, routes * 4)); CHECK_CUDA(cudaMalloc(&ib, routes * 4));
  CHECK_CUDA(cudaMemcpy(d_parts, parts.data(), parts.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_logits, folded.data(), folded.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(wa, 0xcd, routes * 4)); CHECK_CUDA(cudaMemset(wb, 0xab, routes * 4));
  CHECK_CUDA(cudaMemset(ia, 0xcd, routes * 4)); CHECK_CUDA(cudaMemset(ib, 0xab, routes * 4));
  if (cuteafd_router_select_softmax(d_logits, ia, wa, rows, experts, topk, 1.0f, 1, nullptr) ||
      cuteafd_router_fold_select_softmax(d_parts, kSplits, part_rows, ib, wb, rows, experts, topk, 1.0f, nullptr)) {
    std::fprintf(stderr, "FAIL: launch rows=%d part_rows=%d experts=%d topk=%d\n", rows, part_rows, experts, topk);
    ++g_failures; return;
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
      std::fprintf(stderr, "FAIL: rows=%d part_rows=%d experts=%d topk=%d ties=%d %s[%zu] %08x vs %08x\n", rows,
                   part_rows, experts, topk, int(ties), i < routes ? "id" : "weight", i % routes, a[i], b[i]);
      break;
    }
  }
  cudaFree(d_parts); cudaFree(d_logits); cudaFree(wa); cudaFree(wb); cudaFree(ia); cudaFree(ib);
}

// The unfused FoldScores launch's stand-in for the graph timing: the same fold, one thread per logit.
__global__ void fold_scores_reference(const float* parts, int64_t part_stride, float* logits, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = parts[i];
  for (int p = 1; p < kSplits; ++p) acc = __fadd_rn(acc, parts[p * part_stride + i]);
  logits[i] = __bfloat162float(__float2bfloat16_rn(acc));
}

enum class Variant { Select, FoldThenSelect, Fused };

// Per-layer time of one variant inside a CUDA graph of 40 layers, as the decode step replays it.
float graph_layer_us(Variant variant, int rows) {
  constexpr int experts = 256, topk = 8, layers = 40, reps = 200;
  float *parts, *logits, *w; uint32_t* ids;
  const int64_t n = int64_t(rows) * experts;
  CHECK_CUDA(cudaMalloc(&parts, size_t(kSplits) * n * 4)); CHECK_CUDA(cudaMalloc(&logits, size_t(n) * 4));
  CHECK_CUDA(cudaMalloc(&w, size_t(rows) * topk * 4)); CHECK_CUDA(cudaMalloc(&ids, size_t(rows) * topk * 4));
  CHECK_CUDA(cudaMemset(parts, 0, size_t(kSplits) * n * 4)); CHECK_CUDA(cudaMemset(logits, 0, size_t(n) * 4));
  cudaStream_t s; CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaGraph_t graph; cudaGraphExec_t exec;
  CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int layer = 0; layer < layers; ++layer) {
    int32_t rc = 0;
    switch (variant) {
      case Variant::Select: rc = cuteafd_router_select_softmax(logits, ids, w, rows, experts, topk, 1.0f, 1, s); break;
      case Variant::FoldThenSelect:
        fold_scores_reference<<<unsigned((n + 255) / 256), 256, 0, s>>>(parts, n, logits, n);
        rc = cuteafd_router_select_softmax(logits, ids, w, rows, experts, topk, 1.0f, 1, s);
        break;
      case Variant::Fused:
        rc = cuteafd_router_fold_select_softmax(parts, kSplits, rows, ids, w, rows, experts, topk, 1.0f, s); break;
    }
    if (rc) { std::fprintf(stderr, "FAIL: graph launch variant=%d rows=%d\n", int(variant), rows); std::exit(1); }
  }
  CHECK_CUDA(cudaStreamEndCapture(s, &graph));
  CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(exec, s));
  cudaEvent_t a, b; CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b));
  CHECK_CUDA(cudaEventRecord(a, s));
  for (int i = 0; i < reps; ++i) CHECK_CUDA(cudaGraphLaunch(exec, s));
  CHECK_CUDA(cudaEventRecord(b, s)); CHECK_CUDA(cudaEventSynchronize(b));
  float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a); cudaEventDestroy(b);
  cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(s);
  cudaFree(parts); cudaFree(logits); cudaFree(w); cudaFree(ids);
  return 1000.0f * ms / (reps * layers);
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no CUDA device"); return 77; }
  std::mt19937 gen(552);
  for (int experts : {256, 512, 128, 100, 33, 8})
    for (int topk : {8, 1, 4, 16})
      if (topk <= experts)
        for (int rows : {1, 3, 7, 64, 128})
          for (int pad : {0, 5})
            for (bool ties : {false, true})
              compare(rows, rows + pad, experts, topk, ties, gen);
  // Fail closed: null pointers, a split count other than 4, part strides shorter than rows.
  float* parts; uint32_t* ids; float* w;
  CHECK_CUDA(cudaMalloc(&parts, size_t(kSplits) * 2 * 256 * 4));
  CHECK_CUDA(cudaMalloc(&ids, 2 * 8 * 4)); CHECK_CUDA(cudaMalloc(&w, 2 * 8 * 4));
  if (!cuteafd_router_fold_select_softmax(nullptr, kSplits, 1, nullptr, nullptr, 1, 256, 8, 1.0f, nullptr) ||
      !cuteafd_router_fold_select_softmax(parts, 3, 2, ids, w, 2, 256, 8, 1.0f, nullptr) ||
      !cuteafd_router_fold_select_softmax(parts, kSplits, 1, ids, w, 2, 256, 8, 1.0f, nullptr)) {
    std::fputs("FAIL: invalid arguments accepted\n", stderr); ++g_failures;
  }
  cudaFree(parts); cudaFree(ids); cudaFree(w);
  for (int rows : {1, 8, 16, 64, 128})
    std::printf("256 experts top-8 rows=%d, graph of 40 layers, per layer: select %.2f us, fold;select %.2f us, "
                "fold+select %.2f us\n", rows, graph_layer_us(Variant::Select, rows),
                graph_layer_us(Variant::FoldThenSelect, rows), graph_layer_us(Variant::Fused, rows));
  if (g_failures) { std::fprintf(stderr, "router_fold_select_selftest: %d failure(s)\n", g_failures); return 1; }
  std::puts("router_fold_select_selftest: PASS");
  return 0;
}
