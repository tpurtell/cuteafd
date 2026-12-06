#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Shared 16-byte device step header uploaded once per bucketed decode/verify
 * step on the active stream before CUDA graph replay.
 *
 * `live_rows` is fixed at byte offset 0 so `&header->live_rows` aliases the
 * `const uint32_t* live_rows_ptr` device pointer accepted by zero-waste CUDA
 * and b12x AOT kernels across GLM 5.3 Flash and future families.
 *
 * Ordering contract for every `*_live` kernel: the header is written and
 * ordered before the launch that reads it (a stream-ordered upload on the same
 * stream, or one ordered by an event) and stays unchanged until every op that
 * reads it completes. Kernels read `*live_rows_ptr` independently per CTA and
 * rely on this; they never synchronize readers among themselves. */
#define CUTEAFD_DECODE_STEP_FLAG_SPEC 1u

typedef struct __attribute__((aligned(16))) cuteafd_decode_step_header {
  uint32_t live_rows;
  uint32_t bucket_rows;
  uint32_t flags;
  uint32_t reserved;
} cuteafd_decode_step_header_t;

#ifdef __cplusplus
}
#endif
