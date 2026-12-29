/*
 * Frozen C-ABI definitions for `#1605` MAGI-2 482B NVFP4 AFD Engine.
 *
 * Math contracts derived from SandAI-org/MAGI-2 (see `exp/magi2/NOTICE`) and
 * vllm-project/vllm-omni StreamEdit. Strictly isolated under `exp/magi2/native/`.
 */
#ifndef MAGI2_OPS_H
#define MAGI2_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAGI_MOE_V1_ABI_VERSION 1u
#define MAGI_MOE_V1_DTYPE_BF16 1u
#define MAGI_MOE_WEIGHT_ALIGN 256u
#define MAGI_MOE_VEC_ALIGN 16u
#define MAGI_MOE_MAX_SPANS 2u
#define MAGI_MOE_MAX_HEADS 16u

#define MAGI_MOE_STATUS_OK 0u
#define MAGI_MOE_STATUS_NONFINITE_INPUT 1u
#define MAGI_MOE_STATUS_NONFINITE_ROUTE 2u
#define MAGI_MOE_STATUS_NONFINITE_OUTPUT 3u
#define MAGI_MOE_STATUS_INVALID_DESCRIPTOR 4u
#define MAGI_MOE_STATUS_SCRATCH_OVERFLOW 5u
#define MAGI_MOE_STATUS_POISONED_OUTPUT 6u

typedef struct MagiMoeV1RowSpan {
    uint64_t input_ptr;
    uint64_t output_ptr;
    uint32_t live_rows;
    uint32_t row_start;
    uint8_t origin_rank;
    uint8_t _pad[7];
} MagiMoeV1RowSpan;

typedef struct MagiMoeV1HeadRecord {
    uint64_t w_gate_up_qweight_ptr;
    uint64_t w_gate_up_scales_ptr;
    uint64_t w_down_qweight_ptr;
    uint64_t w_down_scales_ptr;
    uint64_t router_weight_ptr;
    uint64_t router_bias_ptr;
    uint64_t gate_up_qweight_stride;
    uint64_t gate_up_scales_stride;
    uint64_t down_qweight_stride;
    uint64_t down_scales_stride;
    uint16_t global_head_id;
    uint16_t _pad[3];
} MagiMoeV1HeadRecord;

typedef struct MagiMoeV1DeviceStatus {
    uint32_t status_code;
    uint16_t fault_head;
    uint16_t fault_expert;
    uint32_t fault_row;
    uint32_t tiny_zero_blocks;
    uint64_t completed_seq;
    uint64_t _reserved;
} MagiMoeV1DeviceStatus;

typedef struct MagiMoeV1Descriptor {
    uint32_t abi_version;
    uint16_t layer_idx;
    uint8_t active_head_count;
    uint8_t span_count;
    uint16_t head_mask;
    uint8_t dtype_code;
    uint8_t flags;
    uint32_t admitted_row_capacity;
    float route_scale;
    float fc2_act_scale_d2;
    float weight_global_gain;
    uint32_t _reserved0;
    uint64_t scratch_ptr;
    uint64_t scratch_bytes;
    uint64_t status_ptr;
    MagiMoeV1RowSpan spans[MAGI_MOE_MAX_SPANS];
    MagiMoeV1HeadRecord heads[MAGI_MOE_MAX_HEADS];
} MagiMoeV1Descriptor;

#ifdef __cplusplus
static_assert(sizeof(MagiMoeV1RowSpan) == 32, "MagiMoeV1RowSpan size mismatch");
static_assert(sizeof(MagiMoeV1HeadRecord) == 88, "MagiMoeV1HeadRecord size mismatch");
static_assert(sizeof(MagiMoeV1DeviceStatus) == 32, "MagiMoeV1DeviceStatus size mismatch");
static_assert(sizeof(MagiMoeV1Descriptor) == 1528, "MagiMoeV1Descriptor size mismatch");
static_assert(offsetof(MagiMoeV1Descriptor, spans) == 56, "spans offset mismatch");
static_assert(offsetof(MagiMoeV1Descriptor, heads) == 120, "heads offset mismatch");
#endif

/* Non-LLM DiT CUDA ops (all 64-bit indexed; stream is cudaStream_t cast to void*). */

int magi2_mhc_rms_inv_bf16(
    const uint16_t* streams_bf16,
    float* rms_inv_out,
    int64_t rows,
    int32_t wide_dim,
    float eps,
    void* stream);

int magi2_mhc_sinkhorn_and_pre_bf16(
    const uint16_t* streams_bf16,
    const float* raw_logits_f32,
    const float* rms_inv_f32,
    const float* bias_f32,
    uint16_t* inp_bf16,
    uint16_t* h_post_bf16,
    uint16_t* h_res_bf16,
    int64_t rows,
    int32_t hidden_dim,
    void* stream);

int magi2_mhc_post_bf16(
    const uint16_t* streams_bf16,
    const uint16_t* out_bf16,
    const uint16_t* h_post_bf16,
    const uint16_t* h_res_bf16,
    uint16_t* next_streams_bf16,
    int64_t rows,
    int32_t hidden_dim,
    void* stream);

int magi2_grouped_rms_norm_bf16(
    const uint16_t* x_bf16,
    const float* weight_f32,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream);

int magi2_grouped_rms_norm_f32(
    const uint16_t* x_bf16,
    const float* weight_f32,
    float* out_f32,
    int64_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream);

int magi2_partial_rope_96_128_bf16(
    const float* qk_f32,
    const float* rope_96_f32,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t num_heads,
    void* stream);

int magi2_swiglu7_bf16(
    const uint16_t* gate_up_bf16,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t inter_dim,
    void* stream);

int magi2_attn_sink_rescale_and_gate_bf16(
    const uint16_t* attn_seq_bf16,
    const float* lse_seq_f32,
    const float* sinks_f32,
    const float* gate_mod_f32,
    const int32_t* perm_mod_to_seq,
    uint16_t* out_mod_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t apply_sink_rescale,
    void* stream);

int magi2_preadapter_time_overwrite_bf16(
    uint16_t* hidden_bf16,
    const float* raw_t_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t wide_dim,
    void* stream);

int magi2_stream_edit_prepare_f32(
    const float* x_clean,
    const float* x_state,
    const float* r_mask,
    float sigma_i,
    float* x_tilde_out,
    float* t_tok_out,
    int64_t num_tokens,
    int32_t channels,
    void* stream);

int magi2_stream_edit_advance_f32(
    const float* x_clean,
    const float* x_state,
    const float* x_tilde,
    const float* velocity,
    const float* r_mask,
    float sigma_i,
    float delta_sigma,
    float* x_next_out,
    int64_t num_tokens,
    int32_t channels,
    void* stream);

void magi2_ops_abi_sizes(
    uint32_t* out_abi_version,
    uint32_t* out_span_size,
    uint32_t* out_head_size,
    uint32_t* out_status_size,
    uint32_t* out_desc_size);

#ifdef __cplusplus
}
#endif

#endif /* MAGI2_OPS_H */
