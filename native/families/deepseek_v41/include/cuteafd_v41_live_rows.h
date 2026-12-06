#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* V4.1 zero-waste `*d_live_rows` decode graphs.
 *
 * SEAM: V4.1-local copy of the shared 16-byte decode step header
 * (`cuteafd_decode_step_header_t`, native/shared/include/cuteafd_decode_step.h
 * in the GLM 5.3 Flash pilot). Replace with the shared header once it is on
 * dev; the layout is identical so `&header->live_rows` stays the
 * `const uint32_t* live_rows_ptr` every `*_live` entry point takes.
 *
 * Contract for every `cuteafd_v41_*_live` entry point:
 *  - `rows` is the captured bucket and selects the launch shape and arithmetic
 *    route exactly as the exact-row entry point does for `rows`.
 *  - `live_rows_ptr` is read on device at replay. Rows at or above it are
 *    skipped as whole rows (no loads, no stores); rows below it compute the
 *    exact-row arithmetic bit for bit.
 *  - A null `live_rows_ptr` is the exact-row entry point. */
typedef struct __attribute__((aligned(16))) cuteafd_v41_decode_step_header {
  uint32_t live_rows;
  uint32_t bucket_rows;
  uint32_t flags;
  uint32_t reserved;
} cuteafd_v41_decode_step_header_t;
#define CUTEAFD_V41_DECODE_STEP_FLAG_SPEC 1u

/* mHC (cuteafd_v41_hc.h). */
int32_t cuteafd_v41_hc_pre_live(const uint16_t* residual, const float* pre,
    uint16_t* collapsed, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_hc_post_live(const uint16_t* sublayer, const uint16_t* residual,
    const float* post, const float* comb, uint16_t* output, int32_t rows,
    const uint32_t* live_rows_ptr, void* stream);
/* Attention pointwise ops (cuteafd_v41_attention_ops.h). */
int32_t cuteafd_v41_attention_norm_live(const uint16_t* input, const uint16_t* weight,
    const float* frequencies, uint16_t* output, int32_t rows, int32_t dim,
    const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_attention_rope_live(const uint16_t* input, const float* frequencies,
    uint16_t* output, int32_t rows, int32_t heads, int32_t inverse,
    const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_attention_kv_live(const uint16_t* input, const uint16_t* weight,
    const float* frequencies, uint16_t* output, int32_t rows,
    const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_backbone_frequencies_live(const uint64_t* positions,
    float* output, int32_t rows, int32_t layer, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_target_embed_live(const uint16_t* table, const int32_t* tokens,
    uint16_t* residual, float* pre, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
/* KV pack/store (cuteafd_v41_kv.h). Stores also keep skipping destinations
 * >= capacity, so a padded row is a no-op either way. */
int32_t cuteafd_v41_kv_pack_live(const uint16_t* input, const float* frequencies,
    uint8_t* values, uint8_t* scales, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_kv_store_live(const uint8_t* values, const uint8_t* scales,
    const uint64_t* destinations, uint8_t* cache, uint8_t* cache_scales,
    int32_t rows, uint64_t capacity, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_compressed_kv_pack_live(const uint16_t* input, const float* frequencies,
    uint8_t* values, uint8_t* scales, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_compressed_kv_store_live(const uint8_t* values, const uint8_t* scales,
    const uint64_t* destinations, uint8_t* cache, uint8_t* cache_scales,
    int32_t rows, uint64_t capacity, const uint32_t* live_rows_ptr, void* stream);
/* Shared-expert SwiGLU (cuteafd_v41_fp8.h). */
int32_t cuteafd_v41_shared_swiglu_live(const uint16_t* gate, const uint16_t* up,
    uint16_t* output, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_v41_shared_tp2_swiglu_live(const uint16_t* gate, const uint16_t* up,
    uint16_t* output, int32_t rows, const uint32_t* live_rows_ptr, void* stream);
#ifdef __cplusplus
}
#endif
#ifdef __cplusplus
#include <initializer_list>
/* Host check every `cuteafd_v41_*_live` entry point runs on a non-null
 * `live_rows_ptr` before launch: non-null, 4-byte aligned, the 4 bytes do not
 * wrap the address space, and they overlap none of the ranges the kernel
 * writes (a write into `*live` mid-kernel would change the live bound other
 * blocks read, and break the kernels' `__restrict__` contracts). */
struct cuteafd_v41_written_range { const void* pointer; uint64_t bytes; };
static inline bool cuteafd_v41_live_ptr_ok(const uint32_t* live,
    std::initializer_list<cuteafd_v41_written_range> written) {
  const uintptr_t l = reinterpret_cast<uintptr_t>(live);
  if (!l || l % 4 || l > UINTPTR_MAX - 4) return false;
  for (const cuteafd_v41_written_range& range : written) {
    if (range.bytes == 0) continue; /* an empty range overlaps nothing */
    const uintptr_t w = reinterpret_cast<uintptr_t>(range.pointer);
    if (range.bytes > UINTPTR_MAX - w) return false; /* a wrapping range is invalid */
    if (l < w + range.bytes && w < l + 4) return false;
  }
  return true;
}
#endif
#ifdef __CUDACC__
/* Device helper: the live bound for a kernel launched over `rows` rows. */
__device__ __forceinline__ uint64_t cuteafd_v41_live_bound(const uint32_t* live_rows_ptr, uint64_t rows) {
  if (!live_rows_ptr) return rows;
  const uint64_t live = *live_rows_ptr;
  return live < rows ? live : rows;
}
#endif
