#pragma once
#include <stdint.h>
#include "cuteafd_native.h"

#ifdef __cplusplus
extern "C" {
#endif

// Private prefill ABI for a single contiguous ScoreGroup. The caller supplies
// device-local, lifetime-pinned views and a non-default stream on that device.
// Use the source wave's scratch guard and stream through publication. Keep
// metadata and proposals at stable addresses. Contents may change on replay.
// Prewarm once per device outside capture, before measuring module residency.
enum {
  CUTEAFD_V41_SELECT_TOKENS = 0,
  CUTEAFD_V41_SELECT_SOURCE = 1,
  CUTEAFD_V41_SELECT_FOLLOWER = 2,
};

typedef struct {
  int32_t mode, rows, width, slots, stride;
  uint64_t capacity, proposal_capacity;
  // Same shapes and lease requirements as cuteafd_v41_index_scores_overlay.
  // Metadata [rows,6] must describe a valid causal prefix covered by width
  // except for followers, which use the source's sorted, padded block IDs.
  cuteafd_device_buffer_t q, qs, weights, keys, ks, pages, lengths, metadata;
  cuteafd_device_buffer_t proposals, ps;
  // IndexSelectionWave buffers. Slice retained planes to the current row
  // window. Scratch is hook-local and may start at zero for every group.
  cuteafd_device_buffer_t tokens;  // 9, [rows,512] i32 output
  cuteafd_device_buffer_t blocks;  // 12, [rows,2048] i32 source out/follower in
  cuteafd_device_buffer_t bases;   // 2, [rows] u64 scratch except for followers
  cuteafd_device_buffer_t packed;  // 4, [rows,2560] i32 scratch for source only
} cuteafd_v41_selection_t;

// Returns CUDA runtime status. Validation only checks host descriptors.
// After a launch error drain prior queued work before reusing any views.
int32_t cuteafd_v41_selection_validate(const cuteafd_v41_selection_t* plan);
int32_t cuteafd_v41_selection_initialize(void);
// Device readiness is published by initialize and checked at bind. It lasts
// until process exit. No context reset or module unload is permitted while
// a binding or graph can run. Capture must use the bound stream.
// Bind a borrowed stream once outside capture. Keep the stream alive through
// all uses of its immutable handle. Release the handle after the last launch
// and retire the actual stream only after queued work has drained.
typedef struct cuteafd_v41_selection_stream cuteafd_v41_selection_stream_t;
int32_t cuteafd_v41_selection_bind(void* stream,
                                   cuteafd_v41_selection_stream_t** out);
void cuteafd_v41_selection_unbind(cuteafd_v41_selection_stream_t* bound);
int32_t cuteafd_v41_selection_launch_bound(
    const cuteafd_v41_selection_t* plan,
    const cuteafd_v41_selection_stream_t* bound);

#ifdef __cplusplus
}
#endif
