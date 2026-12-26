#pragma once
#include <stdint.h>
#include "cuteafd_media_backings.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Native BF16 Qwen3-ASR AuT Audio Encoder runtime.
 * Fixed-workspace owner, cufftSetAutoAllocation(0), exact 256 B-aligned
 * admission arithmetic (incl. measured cufftEstimateMany), zero runtime
 * allocations or graph captures. Every weight offset is 256-byte aligned. */
#define CUTEAFD_QWEN3_ASR_AUDIO_ABI 1
#define CUTEAFD_QWEN3_ASR_AUT_LAYERS 18
#define CUTEAFD_QWEN3_ASR_MAX_SAMPLES 4800000u /* 300 s @ 16 kHz */
#define CUTEAFD_QWEN3_ASR_MIN_SAMPLES 160u     /* 10 ms = 1 Whisper mel frame */

typedef struct {
  uint64_t self_attn_ln_w, self_attn_ln_b;
  uint64_t q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
  uint64_t final_ln_w, final_ln_b;
  uint64_t fc1_w, fc1_b, fc2_w, fc2_b;
} cuteafd_qwen3_asr_aut_layer;

typedef struct {
  uint32_t abi_version;
  uint32_t max_samples;
  uint64_t weight_bytes;
  uint64_t conv2d1_w, conv2d1_b;
  uint64_t conv2d2_w, conv2d2_b;
  uint64_t conv2d3_w, conv2d3_b;
  uint64_t conv_out_w;
  cuteafd_qwen3_asr_aut_layer layers[CUTEAFD_QWEN3_ASR_AUT_LAYERS];
  uint64_t ln_post_w, ln_post_b;
  uint64_t proj1_w, proj1_b;
  uint64_t proj2_w, proj2_b;
} cuteafd_qwen3_asr_audio_spec;

typedef struct {
  uint64_t weights;
  uint64_t persistent_scratch;
  uint64_t stage_a_bytes;
  uint64_t stage_b_bytes;
  uint64_t stage_c_bytes;
  uint64_t aliased_slab_bytes;
  uint64_t blas_workspace;
  uint64_t fft_workspace;
  uint64_t workspace_total;
  uint64_t device_allocations;
  uint64_t encodes;
} cuteafd_qwen3_asr_audio_ledger;

/* Optional stage observer (qualification/oracle only):
 * stage 0: mel_f32 [mel_frames, 128] FP32
 * stage 1: post conv_out + SinPos [T_out, 896] BF16
 * stage 2..19: post encoder layer (stage-2) [T_out, 896] BF16
 * stage 20: final proj2 output [T_out, 1024] BF16 */
typedef int32_t (*cuteafd_qwen3_asr_audio_observer)(
    void* ctx, int32_t stage, const void* device_data, int32_t rows, int32_t width, int32_t is_bf16);

int32_t cuteafd_qwen3_asr_audio_required(
    const cuteafd_qwen3_asr_audio_spec* spec,
    cuteafd_qwen3_asr_audio_ledger* out);

int32_t cuteafd_qwen3_asr_audio_create(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    uint64_t admitted_bytes,
    const cuteafd_media_tags* tags,
    void** out_owner);

/* Track 5 Elastic VMM two-phase boot:
 * 1. `create_external_cold` precomputes CPU constants, creates the worker stream, and
 *    pre-warms the thread-local cuBLAS handle + `cufftSetAutoAllocation(0)` cuFFT plan
 *    BEFORE primary baseline sampling (0 B sidecar weight/workspace arenas).
 * 2. `bind_external_va` attaches invariant `weights_va`/`workspace_va` slices after
 *    `NativeElasticVmmPool` is created (pure pointer arithmetic, 0 B GPU allocations).
 * `create_external` combines both phases in one call. */
int32_t cuteafd_qwen3_asr_audio_create_external_cold(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    void** out_owner);

int32_t cuteafd_qwen3_asr_audio_bind_external_va(
    void* owner,
    void* weights_va,
    uint64_t weights_bytes,
    void* workspace_va,
    uint64_t workspace_bytes);

int32_t cuteafd_qwen3_asr_audio_create_external(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    void* weights_va,
    uint64_t weights_bytes,
    void* workspace_va,
    uint64_t workspace_bytes,
    void** out_owner);

int32_t cuteafd_qwen3_asr_audio_stream(void* owner, void** out_stream);
int32_t cuteafd_qwen3_asr_audio_invalidate_external(void* owner);
int32_t cuteafd_qwen3_asr_audio_reinit_external(void* owner);

int32_t cuteafd_qwen3_asr_audio_weight_arena(void* owner, void** out_arena);
int32_t cuteafd_qwen3_asr_audio_upload_weights(void* owner, const void* host_weights, uint64_t bytes);
int32_t cuteafd_qwen3_asr_audio_commit_weights(void* owner);

/* Encode host 16 kHz mono finite f32 PCM (160..=max_samples).
 * Always populates the owner's persistent device BF16 output buffer [T_out, 1024]
 * (queryable via cuteafd_qwen3_asr_audio_output_ptr) for zero-copy decoder injection.
 * If host_out_bf16 is non-NULL, also performs a stream-ordered D2H copy of output_bytes. */
int32_t cuteafd_qwen3_asr_audio_encode(
    void* owner,
    const float* host_pcm,
    uint32_t samples,
    uint16_t* host_out_bf16,
    uint64_t output_bytes,
    cuteafd_qwen3_asr_audio_observer observer,
    void* observer_ctx);

/* Passive device pointer to persistent [max_tokens, 1024] BF16 output buffer and its stream. */
int32_t cuteafd_qwen3_asr_audio_output_ptr(void* owner, const uint16_t** out_ptr, void** out_stream);
int32_t cuteafd_qwen3_asr_audio_get_ledger(void* owner, cuteafd_qwen3_asr_audio_ledger* out);
int32_t cuteafd_qwen3_asr_audio_get_backings(void* owner, cuteafd_media_backings* out);
int32_t cuteafd_qwen3_asr_audio_destroy_backings(void* owner, uint32_t* released);
int32_t cuteafd_qwen3_asr_audio_destroy(void* owner);

#ifdef __cplusplus
}
#endif
