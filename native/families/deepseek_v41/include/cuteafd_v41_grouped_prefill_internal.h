#pragma once
#include "cuteafd_v41_sparse_attention.h"
#include <cuda_runtime_api.h>

// Private, synchronous host descriptor mirrored by cuteafd-ffi's SparsePrefill.
// Both BF16 destinations hold the pre-RoPE attention result [rows,64,512].
struct SparsePrefill {
  const float* sink;
  const uint64_t* metadata;
  const int32_t* selected;
  const cuteafd_v41_sparse_kv_t* view;
  const uint64_t* begins;
  uint16_t* attention;
  uint16_t* projection_input;
};
static_assert(sizeof(SparsePrefill)==7*sizeof(void*));

// The caller owns disjoint WO-A scratch planes through completion and replay.
int32_t v41_grouped_output(const SparsePrefill& sparse,const uint16_t* query,int rows,
    const float* frequencies,uint8_t* values,uint8_t* scales,uint8_t* mma,cudaStream_t stream);
