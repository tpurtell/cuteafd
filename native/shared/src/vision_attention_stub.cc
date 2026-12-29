#include "cuteafd_vision_attention_internal.h"

// Compiled into libcuteafd_native.so whenever CUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF
// so runtime capability probing (NativeVision::has_attention_entry) returns false (0)
// instead of failing dynamic symbol lookup and dropping actionable rebuild guidance.
extern "C" int32_t cuteafd_vision_attention_has_entry(
    int32_t /*head_dim*/, int32_t /*windowed*/, const char* /*pointwise_group*/) {
  return 0;
}
