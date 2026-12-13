// Device loads for the zero-waste `*_live` kernels of bucketed decode graphs.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace cuteafd {

// A global load performed where it is written. A `*_live` kernel issues the
// header word and its first element this way, then compares the index with the
// live count: the two round trips overlap. With plain loads ptxas sinks the
// element load below the dead-row exit, behind the header's round trip, which
// costs every launch 0.1 to 0.2 us on SM120 (#728). The caller bounds the
// index by the captured rows, so a dead row reads its bucket row and drops it.
template <class T>
__device__ __forceinline__ T held_load(const T* at) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 16, "held_load width");
  if constexpr (sizeof(T) == 16) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at));
    return T{v.x, v.y, v.z, v.w};
  } else {
    return *const_cast<const volatile T*>(at);
  }
}

}  // namespace cuteafd
