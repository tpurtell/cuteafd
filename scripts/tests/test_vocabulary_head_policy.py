"""CPU proof of shared vocabulary-head role/route dispatch in v41_dspark.cu."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
DSPARK_CU = ROOT / "native/families/deepseek_v41/cuda/v41_dspark.cu"
SELFTEST_PY = ROOT / "native/tests/target_head_selftest.py"


def test_v41_dspark_real_entry_points_dispatch_pedantic_at_width_2048_and_preserve_drafter_routes(tmp_path):
    """Compile and run the real host head code from v41_dspark.cu against mock cuBLAS/cuBLASLt."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")

    text = DSPARK_CU.read_text()
    start = text.index('#include "blas_owner.h"')
    end = text.index("extern \"C\" int32_t cuteafd_v41_vocabulary_head_launch(")
    end = text.index("\n}\n", end) + 3
    head_section = text[start:end]

    # Provide minimal mock CUDA / cuBLAS / cuBLASLt / blas_owner headers in tmp_path
    # so the real v41_dspark.cu functions compile and execute verbatim on CPU.
    (tmp_path / "blas_owner.h").write_text(r'''
#pragma once
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorMemoryAllocation = 2;
constexpr int cudaErrorInvalidValue = 11;
constexpr int cudaErrorInvalidDevice = 101;

using cublasStatus_t = int;
constexpr int CUBLAS_STATUS_SUCCESS = 0;
constexpr int CUBLAS_STATUS_NOT_SUPPORTED = 15;

using cublasOperation_t = int;
constexpr int CUBLAS_OP_N = 0;
constexpr int CUBLAS_OP_T = 1;

using cudaDataType_t = int;
constexpr int CUDA_R_32F = 0;
constexpr int CUDA_R_16BF = 14;

using cublasComputeType_t = int;
constexpr int CUBLAS_COMPUTE_32F = 68;
constexpr int CUBLAS_COMPUTE_32F_PEDANTIC = 69;

using cublasGemmAlgo_t = int;
constexpr int CUBLAS_GEMM_DEFAULT = -1;
constexpr int CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;

using cublasHandle_t = void*;
using cublasLtHandle_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;

constexpr int CUBLASLT_MATMUL_DESC_TRANSA = 3;
constexpr int CUBLASLT_MATRIX_LAYOUT_COLS = 3;
constexpr int CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1;
constexpr int CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 3;
constexpr int CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 4;
constexpr int CUBLASLT_REDUCTION_SCHEME_NONE = 0;

struct cublasLtMatmulAlgo_t { uint64_t data[8] = {}; };
struct cublasLtMatmulHeuristicResult_t {
  cublasLtMatmulAlgo_t algo{};
  size_t workspaceSize = 0;
  cublasStatus_t state = CUBLAS_STATUS_SUCCESS;
};

struct GemmCall {
  int m = 0, n = 0, k = 0;
  cublasComputeType_t compute = 0;
  cublasGemmAlgo_t algorithm = 0;
};
struct LtCall {
  uint64_t rows = 0;
};

inline int g_device = 0;
inline std::vector<std::string> g_blas_owners;
inline std::vector<GemmCall> g_gemm_calls;
inline std::vector<LtCall> g_lt_calls;

inline cudaError_t cudaGetDevice(int* dev) { *dev = g_device; return cudaSuccess; }

struct FakeLayout { uint64_t cols = 0; };

inline cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t, cudaDataType_t) {
  *d = new int(1); return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
  delete static_cast<int*>(d); return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, int, const void*, size_t) {
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType_t, uint64_t, uint64_t cols, int64_t) {
  *l = new FakeLayout{cols}; return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
  delete static_cast<FakeLayout*>(l); return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, int attr, const void* buf, size_t sz) {
  if (attr == CUBLASLT_MATRIX_LAYOUT_COLS && sz == sizeof(uint64_t)) {
    static_cast<FakeLayout*>(l)->cols = *static_cast<const uint64_t*>(buf);
  }
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) {
  *p = new int(2); return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
  delete static_cast<int*>(p); return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, int, const void*, size_t) {
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int,
    cublasLtMatmulHeuristicResult_t* results, int* count) {
  results[0].state = CUBLAS_STATUS_SUCCESS;
  results[0].workspaceSize = 1024;
  *count = 1;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t*, int, const void*, size_t) {
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulAlgoCheck(
    cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
    cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*,
    cublasLtMatmulHeuristicResult_t* out) {
  out->state = CUBLAS_STATUS_SUCCESS;
  out->workspaceSize = 1024;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t,
    const void*, cublasLtMatrixLayout_t input, const void*, const void*, cublasLtMatrixLayout_t,
    void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) {
  g_lt_calls.push_back(LtCall{static_cast<FakeLayout*>(input)->cols});
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int m, int n, int k,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
  g_gemm_calls.push_back(GemmCall{m, n, k, compute, algo});
  return CUBLAS_STATUS_SUCCESS;
}

namespace cuteafd {
struct BlasOwner {
  cublasHandle_t gemm = reinterpret_cast<cublasHandle_t>(0x1111);
  cublasLtHandle_t lt = reinterpret_cast<cublasLtHandle_t>(0x2222);
};
inline cublasStatus_t borrow_blas(bool, std::shared_ptr<BlasOwner>& out, const char* owner) {
  g_blas_owners.emplace_back(owner);
  out = std::make_shared<BlasOwner>();
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t check_blas_owner(const std::shared_ptr<BlasOwner>& owner) {
  return owner ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}
inline cublasStatus_t bind_blas(const std::shared_ptr<BlasOwner>& owner, cudaStream_t, void*, size_t) {
  return owner ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}
}  // namespace cuteafd
''')
    (tmp_path / "cublas_v2.h").write_text("#pragma once\n")
    (tmp_path / "cublasLt.h").write_text("#pragma once\n")

    harness = tmp_path / "head_dispatch_test.cc"
    harness.write_text(
        r'''
#include <cassert>
#include <cstdint>
#include <cstring>

#define CUTEAFD_V41_MAX_DRAFT_MEMBERS 32
#define CUTEAFD_V41_VOCAB_ROWS 256

namespace {
bool span(const void* p, uint64_t bytes, uint64_t alignment) {
  const auto address = reinterpret_cast<uintptr_t>(p);
  return address && address % alignment == 0 && address <= UINTPTR_MAX - bytes;
}
bool disjoint(const void* a, uint64_t na, const void* b, uint64_t nb) {
  const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x + na <= y || y + nb <= x;
}
}
'''
        + head_section
        + r'''
int main() {
  // Synthetic non-overlapping aligned device addresses (no dereference under mock cuBLAS).
  void* const ws = reinterpret_cast<void*>(0x10000000ULL);
  const auto* const emb = reinterpret_cast<const uint16_t*>(0x20000000ULL);
  const auto* const wt  = reinterpret_cast<const uint16_t*>(0x40000000ULL);
  auto* const out       = reinterpret_cast<float*>(0x800000000ULL);
  void* const stream    = reinterpret_cast<void*>(0x9000ULL);
  constexpr uint64_t kWs = 4ULL * 1024ULL * 1024ULL;

  // 1. Exact mode at width=2048 (LFM3 TP1/TP2, Qwen4) and all other admitted widths
  //    MUST select CUBLAS_COMPUTE_32F_PEDANTIC + CUBLAS_GEMM_DEFAULT.
  struct Shape { int32_t width; int32_t vocab; };
  const Shape shapes[] = {
      {1024, 64000},
      {2048, 128000},  // LFM3 TP1
      {2048, 64000},   // LFM3 TP2
      {2048, 248320},  // Qwen4 hidden=2048
      {2560, 151936},
      {3072, 248320},  // Qwen3.5 / Qwen4
      {4096, 154880},  // GLM Flash / DeepSeek V4
      {5120, 129280},  // DeepSeek V4.1
      {16384, 32000},  // Max admitted width
  };
  for (const auto& s : shapes) {
    g_blas_owners.clear();
    g_gemm_calls.clear();
    g_lt_calls.clear();

    void* gemm_handle = nullptr;
    assert(cuteafd_vocabulary_head_create_vocab(ws, kWs, s.width, 64, s.vocab, 0, &gemm_handle) == 0);
    assert(gemm_handle != nullptr);
    assert(g_blas_owners.size() == 1 && g_blas_owners[0] == "shared/blas/vocabulary");

    // Exact target launch -> ALWAYS pedantic FP32, including width=2048!
    assert(cuteafd_vocabulary_head_launch_width(gemm_handle, emb, wt, out, 16, stream) == 0);
    assert(g_gemm_calls.size() == 1);
    assert(g_gemm_calls[0].m == s.vocab && g_gemm_calls[0].n == 16 && g_gemm_calls[0].k == s.width);
    assert(g_gemm_calls[0].compute == CUBLAS_COMPUTE_32F_PEDANTIC);
    assert(g_gemm_calls[0].algorithm == CUBLAS_GEMM_DEFAULT);

    // Drafter heuristic tensor-op launch on the same mode=0 handle -> non-pedantic tensor op.
    assert(cuteafd_vocabulary_head_launch_tensor_op(gemm_handle, emb, wt, out, 8, stream) == 0);
    assert(g_gemm_calls.size() == 2);
    assert(g_gemm_calls[1].compute == CUBLAS_COMPUTE_32F);
    assert(g_gemm_calls[1].algorithm == CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // Mode mismatch & cross-role calls MUST fail closed without launching any GEMM.
    assert(cuteafd_vocabulary_head_launch_tensor_invariant(gemm_handle, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
    assert(cuteafd_v41_markov_launch(gemm_handle, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
    assert(g_gemm_calls.size() == 2 && g_lt_calls.empty());
    assert(cuteafd_v41_markov_destroy(gemm_handle) == 0);

    // Default target mode=1 (TensorLt) -> fixed cuBLASLt plan; refuses mode=0 entry points.
    void* lt_handle = nullptr;
    assert(cuteafd_vocabulary_head_create_vocab(ws, kWs, s.width, 64, s.vocab, 1, &lt_handle) == 0);
    assert(lt_handle != nullptr);
    assert(cuteafd_vocabulary_head_launch_tensor_invariant(lt_handle, emb, wt, out, 17, stream) == 0);
    assert(g_lt_calls.size() == 1 && g_lt_calls[0].rows == 17);
    assert(cuteafd_vocabulary_head_launch_width(lt_handle, emb, wt, out, 17, stream) == cudaErrorInvalidValue);
    assert(cuteafd_vocabulary_head_launch_tensor_op(lt_handle, emb, wt, out, 17, stream) == cudaErrorInvalidValue);
    assert(cuteafd_v41_markov_launch(lt_handle, emb, wt, out, 17, stream) == cudaErrorInvalidValue);
    assert(g_gemm_calls.size() == 2);
    assert(cuteafd_v41_markov_destroy(lt_handle) == 0);
  }

  // 2. DeepSeek V4.1 fixed-width vocabulary head and shard entry points stay pedantic on mode=0.
  g_gemm_calls.clear();
  void* v41_head = nullptr;
  assert(cuteafd_v41_vocabulary_head_create(ws, kWs, 0, &v41_head) == 0);
  assert(cuteafd_v41_vocabulary_head_launch(v41_head, emb, wt, out, 4, stream) == 0);
  assert(g_gemm_calls.size() == 1 && g_gemm_calls[0].compute == CUBLAS_COMPUTE_32F_PEDANTIC &&
         g_gemm_calls[0].algorithm == CUBLAS_GEMM_DEFAULT && g_gemm_calls[0].k == 5120);
  assert(cuteafd_v41_markov_launch(v41_head, emb, wt, out, 4, stream) == cudaErrorInvalidValue);
  assert(cuteafd_v41_markov_destroy(v41_head) == 0);

  g_gemm_calls.clear();
  void* v41_shard = nullptr;
  assert(cuteafd_v41_vocabulary_shard_create(ws, kWs, 64640, 0, &v41_shard) == 0);
  assert(cuteafd_v41_vocabulary_head_launch(v41_shard, emb, wt, out, 4, stream) == 0);
  assert(g_gemm_calls.size() == 1 && g_gemm_calls[0].m == 64640 &&
         g_gemm_calls[0].compute == CUBLAS_COMPUTE_32F_PEDANTIC &&
         g_gemm_calls[0].algorithm == CUBLAS_GEMM_DEFAULT);
  assert(cuteafd_v41_markov_destroy(v41_shard) == 0);

  // 3. Markov drafter (width=256) borrows v41/blas/markov, runs non-pedantic tensor GEMM,
  //    and fails closed if passed to any vocabulary-head launch entry point.
  g_blas_owners.clear();
  g_gemm_calls.clear();
  g_lt_calls.clear();
  void* markov = nullptr;
  assert(cuteafd_v41_markov_create(ws, kWs, &markov) == 0);
  assert(markov != nullptr);
  assert(g_blas_owners.size() == 1 && g_blas_owners[0] == "v41/blas/markov");
  assert(cuteafd_v41_markov_launch(markov, emb, wt, out, 8, stream) == 0);
  assert(g_gemm_calls.size() == 1);
  assert(g_gemm_calls[0].k == 256 && g_gemm_calls[0].n == 8);
  assert(g_gemm_calls[0].compute == CUBLAS_COMPUTE_32F);
  assert(g_gemm_calls[0].algorithm == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  assert(cuteafd_vocabulary_head_launch_width(markov, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
  assert(cuteafd_vocabulary_head_launch_tensor_op(markov, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
  assert(cuteafd_vocabulary_head_launch_tensor_invariant(markov, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
  assert(cuteafd_v41_vocabulary_head_launch(markov, emb, wt, out, 8, stream) == cudaErrorInvalidValue);
  assert(g_gemm_calls.size() == 1 && g_lt_calls.empty());
  assert(cuteafd_v41_markov_destroy(markov) == 0);

  // 4. Invalid creation parameters always fail closed and null the output pointer.
  void* invalid = reinterpret_cast<void*>(0xdeadbeefULL);
  assert(cuteafd_vocabulary_head_create(ws, kWs, 256, 64, 0, &invalid) == cudaErrorInvalidValue && invalid == nullptr);
  invalid = reinterpret_cast<void*>(0xdeadbeefULL);
  assert(cuteafd_vocabulary_head_create_vocab(ws, kWs, 2048, 64, 128000, 2, &invalid) == cudaErrorInvalidValue && invalid == nullptr);
  invalid = reinterpret_cast<void*>(0xdeadbeefULL);
  assert(cuteafd_vocabulary_head_create_vocab(ws, kWs, 2049, 64, 128000, 0, &invalid) == cudaErrorInvalidValue && invalid == nullptr);
  return 0;
}
'''
    )

    binary = tmp_path / "head_dispatch_test"
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT / "native/shared/src"),
            str(harness),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(binary)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr


def test_no_width_threshold_heuristic_in_v41_dspark_or_selftest():
    source = DSPARK_CU.read_text()
    assert '#include "vocabulary_head_policy.h"' in source
    assert "width >= 4096" not in source
    assert "width == 256" not in source
    assert "when the width is 4096 or more" not in SELFTEST_PY.read_text()
