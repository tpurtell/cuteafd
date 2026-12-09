#pragma once
#include <stddef.h>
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
 * `stripe2_live_rows` is fixed at byte offset 12 (`live_rows > 64 ? live_rows - 64 : 0`)
 * so two-stripe (64+64) non-fused `dense_trellis` `*_live` launches can pass
 * `&header->stripe2_live_rows` as Stripe 2's `live_rows_ptr` with zero extra
 * H2D copies and zero device helper kernels.
 *
 * Ordering contract for every `*_live` kernel: the header is written and
 * ordered before the launch that reads it (a stream-ordered upload on the same
 * stream, or one ordered by an event) and stays unchanged until every op that
 * reads it completes. Kernels read `*live_rows_ptr` independently per CTA and
 * rely on this; they never synchronize readers among themselves. */
#define CUTEAFD_DECODE_STEP_FLAG_SPEC 1u
#define CUTEAFD_DECODE_STEP_HEADER_STRIPE2_OFFSET 12u

typedef struct __attribute__((aligned(16))) cuteafd_decode_step_header {
  uint32_t live_rows;
  uint32_t bucket_rows;
  uint32_t flags;
  uint32_t stripe2_live_rows;
} cuteafd_decode_step_header_t;

#ifdef __cplusplus
static_assert(sizeof(cuteafd_decode_step_header_t) == 16,
              "cuteafd_decode_step_header_t must be 16 bytes");
static_assert(alignof(cuteafd_decode_step_header_t) == 16,
              "cuteafd_decode_step_header_t must be 16-byte aligned");
static_assert(offsetof(cuteafd_decode_step_header_t, live_rows) == 0,
              "live_rows must be at offset 0");
static_assert(offsetof(cuteafd_decode_step_header_t, stripe2_live_rows) ==
                  CUTEAFD_DECODE_STEP_HEADER_STRIPE2_OFFSET,
              "stripe2_live_rows must be at offset 12");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cuteafd_decode_step_header_t) == 16,
               "cuteafd_decode_step_header_t must be 16 bytes");
_Static_assert(_Alignof(cuteafd_decode_step_header_t) == 16,
               "cuteafd_decode_step_header_t must be 16-byte aligned");
_Static_assert(offsetof(cuteafd_decode_step_header_t, live_rows) == 0,
               "live_rows must be at offset 0");
_Static_assert(offsetof(cuteafd_decode_step_header_t, stripe2_live_rows) ==
                   CUTEAFD_DECODE_STEP_HEADER_STRIPE2_OFFSET,
               "stripe2_live_rows must be at offset 12");
#endif

#ifdef __cplusplus
}
#endif
