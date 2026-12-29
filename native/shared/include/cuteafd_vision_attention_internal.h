#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// An entry owns its attention and pointwise modules on the creating device.
int32_t cuteafd_vision_attention_has_entry(int32_t head_dim, int32_t windowed,
    const char* pointwise_group);
int32_t cuteafd_vision_attention_create_entry(int32_t head_dim, int32_t windowed,
    const char* pointwise_group, void** owner);
// Scalars are encoded as their low 32/64 bits, matching the exported ABI.
int32_t cuteafd_vision_pointwise_launch(void* owner, const char* name,
    void* const* pointers, const uint64_t* scalars, void* stream);
int32_t cuteafd_vision_attention_destroy(void* owner);
int32_t cuteafd_vision_attention_launch(void* owner, void* q, void* k, void* v,
    void* out, void* lse, void* cu_seqlens, float scale, void* stream);
// Generic tower attention is entry zero, with runtime rows before scale/L2.
int32_t cuteafd_vision_dynamic_attention_launch(void* owner, void* q, void* k, void* v,
    void* out, void* lse, void* cu_seqlens, int32_t rows, float scale, void* stream);
/* Pixtral (head 128) pointwise programs, loaded with a head-128 owner. */
int32_t cuteafd_vision_axial_rotary_d128(void* owner, void* q, void* k, void* cos, void* sin,
    void* out_q, void* out_k, int32_t rows, void* stream);
int32_t cuteafd_vision_rms_h2048(void* owner, void* x, void* weight, void* out, int32_t rows, void* stream);
/* Native #1405 packed fq6 vision linear (rot_in=16|128, rot_out=1, F32 output, no bias). */
int32_t cuteafd_vision_fitq2_fq6_launch(void* owner, const char* name,
    void* x, void* suh, void* payload, void* scratch, void* output,
    int32_t rows, void* stream);
/* Native #1619 packed fq6 vision linear with fused BF16 bias (rot_in=16|128, rot_out=1, BF16 output). */
int32_t cuteafd_vision_fitq2_fq6_bias_launch(void* owner, const char* name,
    void* x, void* suh, void* payload, void* bias, void* scratch, void* output,
    int32_t rows, void* stream);
#ifdef __cplusplus
}
#endif
