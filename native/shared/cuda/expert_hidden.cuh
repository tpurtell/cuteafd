#pragma once
// Runs the statement once per compiled routed-expert hidden size, with
// `kHidden` bound as a constant so row/column indexing keeps constant-divisor
// code generation. Unsupported sizes return cudaErrorInvalidValue; helpers
// call cuteafd_require_expert_hidden first so an unset width returns
// CUTEAFD_EXPERT_HIDDEN_NOT_SET.
// Keep in sync with cuteafd_core::NATIVE_EXPERT_HIDDEN_SIZES (checked by its tests).
#include "cuteafd_experts.h"
#include <cstdint>
#include <cuda_runtime.h>

extern "C" void cuteafd_set_last_error_message(const char* message);

static inline int32_t cuteafd_expert_hidden_not_set(void) {
  cuteafd_set_last_error_message(
      "native expert width is not set; call cuteafd_set_expert_hidden first");
  return CUTEAFD_EXPERT_HIDDEN_NOT_SET;
}

static inline int32_t cuteafd_require_expert_hidden(uint32_t* out_hidden) {
  const uint32_t hidden = cuteafd_expert_hidden();
  if (hidden == 0) return cuteafd_expert_hidden_not_set();
  *out_hidden = hidden;
  return cudaSuccess;
}

#define CUTEAFD_HIDDEN_CASE(value, ...) \
  case value: { constexpr uint64_t kHidden = value; (void)kHidden; __VA_ARGS__; } break;
#define CUTEAFD_WITH_HIDDEN(hidden, ...) do { switch (hidden) { \
  CUTEAFD_HIDDEN_CASE(768, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(1536, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(2048, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(2304, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(2560, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(3072, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(3584, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(4096, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(4608, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(5120, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(6144, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(7168, __VA_ARGS__) \
  CUTEAFD_HIDDEN_CASE(8192, __VA_ARGS__) \
  default: return cudaErrorInvalidValue; } } while (0)
