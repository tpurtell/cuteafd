#pragma once

#include <cstdint>

namespace cuteafd {

// Explicit role of a shared cuBLAS / cuBLASLt head handle.
// Never infer target-exact vs drafter math from matrix width: model hidden
// widths below 4096 (such as 2048 for LFM3 and Qwen4) are valid vocabulary
// heads and must receive pedantic FP32 CUDA-core math on the exact route.
enum class VocabularyHeadRole : uint8_t {
  MarkovDrafter = 0,
  Vocabulary = 1,
};

// Explicit launch contract selected by the caller's entry point.
enum class VocabularyHeadLaunch : uint8_t {
  // Diagnostic exact vocabulary head: FP32 CUDA-core pedantic GEMM (mode 0).
  ExactPedantic = 0,
  // Drafter / Markov heuristic BF16 tensor-core GEMM (mode 0).
  HeuristicTensor = 1,
  // Default target vocabulary head: fixed cuBLASLt tile, split-K off (mode 1).
  InvariantTensorLt = 2,
  // V4.1's separate entry point also serves its dSpark drafter.
  BatchedPedantic = 3,
};

enum class VocabularyHeadGemmMath : uint8_t {
  PedanticFp32 = 0,
  HeuristicTensor = 1,
};

inline constexpr const char* vocabulary_head_blas_owner(VocabularyHeadRole role) {
  return role == VocabularyHeadRole::MarkovDrafter
             ? "v41/blas/markov"
             : "shared/blas/vocabulary";
}

inline constexpr bool vocabulary_head_create_valid(
    VocabularyHeadRole role, int32_t width, int32_t max_rows, int32_t vocab_rows, int32_t mode) {
  if (vocab_rows < 1 || vocab_rows > 262144) return false;
  if (max_rows < 1 || max_rows > 65536) return false;
  if (role == VocabularyHeadRole::MarkovDrafter) {
    return width == 256 && mode == 0;
  }
  if (mode != 0 && mode != 1) return false;
  return width >= 1024 && width <= 16384 && (width % 64) == 0;
}

inline constexpr bool vocabulary_head_launch_valid(
    VocabularyHeadRole handle_role, int32_t handle_mode, int32_t handle_width,
    int32_t handle_max_rows, VocabularyHeadRole expected_role, int32_t expected_width,
    int32_t rows, VocabularyHeadLaunch launch) {
  if (handle_role != expected_role || handle_width != expected_width) return false;
  if (rows < 1 || rows > handle_max_rows) return false;
  if (launch == VocabularyHeadLaunch::InvariantTensorLt) {
    return handle_role == VocabularyHeadRole::Vocabulary && handle_mode == 1;
  }
  if (handle_mode != 0) return false;
  if (handle_role == VocabularyHeadRole::MarkovDrafter) {
    return launch == VocabularyHeadLaunch::HeuristicTensor;
  }
  return launch == VocabularyHeadLaunch::ExactPedantic ||
         launch == VocabularyHeadLaunch::BatchedPedantic ||
         launch == VocabularyHeadLaunch::HeuristicTensor;
}

inline constexpr VocabularyHeadGemmMath vocabulary_head_gemm_math(
    VocabularyHeadRole role, VocabularyHeadLaunch launch) {
  if (role == VocabularyHeadRole::Vocabulary &&
      (launch == VocabularyHeadLaunch::ExactPedantic ||
       launch == VocabularyHeadLaunch::BatchedPedantic)) {
    return VocabularyHeadGemmMath::PedanticFp32;
  }
  return VocabularyHeadGemmMath::HeuristicTensor;
}

}  // namespace cuteafd
