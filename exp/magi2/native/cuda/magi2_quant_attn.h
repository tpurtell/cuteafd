/*
 * Blackwell SM120 / SM121 Quantized Q/K/V Transport & Attention C-ABI (`exp/magi2/`).
 *
 * Supports runtime-selectable `AttentionPrecision`:
 *   - 0 = BF16 (baseline)
 *   - 1 = FP8 E4M3FN per-block (default K128) + Smooth-K channel mean (2x smaller P2P/RDMA wire)
 *   - 2 = Blackwell NVFP4 (IEEE E2M1 + UE4M3 block-16 scale + per-head FP32 outer d; 3.37x smaller)
 *
 * All tensor indexing uses 64-bit int64_t offsets for seq * heads * head_dim > 2^31 safety.
 * Strictly isolated under `exp/magi2/native/cuda/`.
 */
#ifndef MAGI2_QUANT_ATTN_H
#define MAGI2_QUANT_ATTN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAGI2_QUANT_ATTN_ABI_VERSION 1u
#define MAGI2_QUANT_ATTN_PREC_BF16 0u
#define MAGI2_QUANT_ATTN_PREC_FP8_E4M3 1u
#define MAGI2_QUANT_ATTN_PREC_NVFP4 2u
#define MAGI2_QUANT_ATTN_FP8_DEFAULT_BLOCK 128u
#define MAGI2_QUANT_ATTN_NVFP4_GROUP_SIZE 16u

/* Computes Smooth-K per-head channel mean `k_mean_f32[num_heads, head_dim]` over `0..valid_rows`. */
int magi2_smooth_k_mean_bf16(
    const uint16_t* k_bf16,
    float* k_mean_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream);

/* Packs `[rows, num_heads, head_dim]` BF16 -> FP8 E4M3FN (`uint8_t`) + per-block FP32 scales.
 * Optional `channel_mean_f32` (`[num_heads, head_dim]`) is subtracted prior to quantization (Smooth-K).
 * Padding rows `>= valid_rows` are zeroed deterministically. */
int magi2_quant_qkv_fp8_e4m3_bf16(
    const uint16_t* src_bf16,
    const float* channel_mean_f32,
    uint8_t* dst_fp8,
    float* scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size,
    void* stream);

/* Unpacks FP8 E4M3FN (`uint8_t`) + per-block FP32 scales -> `[rows, num_heads, head_dim]` BF16.
 * Optional `channel_mean_f32` (`[num_heads, head_dim]`) is added back after dequantization. */
int magi2_dequant_qkv_fp8_e4m3_bf16(
    const uint8_t* src_fp8,
    const float* scales_f32,
    const float* channel_mean_f32,
    uint16_t* dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size,
    void* stream);

/* Packs `[rows, num_heads, head_dim]` BF16 -> Blackwell NVFP4:
 *   - `dst_nvfp4`: `[rows, num_heads, head_dim / 2]` uint8 (low nibble = even d, high = odd d)
 *   - `block_scales_ue4m3`: `[rows, num_heads, head_dim / 16]` uint8 (UE4M3FN, sign bit clear, < 0x7F)
 *   - `outer_scales_f32`: `[rows, num_heads]` FP32 outer multiplier `d = max(row_head_max / 2688, 2^-126)`
 * Optional `channel_mean_f32` (`[num_heads, head_dim]`) is subtracted prior to quantization (Smooth-K). */
int magi2_quant_qkv_nvfp4_bf16(
    const uint16_t* src_bf16,
    const float* channel_mean_f32,
    uint8_t* dst_nvfp4,
    uint8_t* block_scales_ue4m3,
    float* outer_scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream);

/* Unpacks Blackwell NVFP4 (`dst_nvfp4`, `block_scales_ue4m3`, `outer_scales_f32`) -> BF16.
 * Optional `channel_mean_f32` (`[num_heads, head_dim]`) is added back after dequantization. */
int magi2_dequant_qkv_nvfp4_bf16(
    const uint8_t* src_nvfp4,
    const uint8_t* block_scales_ue4m3,
    const float* outer_scales_f32,
    const float* channel_mean_f32,
    uint16_t* dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream);

/* Computes exact Smooth-K shifted per-token attention sinks for SageAttention2++ with MAGI-2 sinks:
 *   `sinks_eff_f32[t, h_q] = sinks_f32[h_q] - (Q[t, h_q] . k_mean[h_q / group_size]) / sqrt(head_dim)`
 * so `softmax([q . (k - k_mean) / sqrt(d), sink_eff]) == softmax([q . k / sqrt(d), sink])` identically! */
int magi2_quant_attn_sink_shift_f32(
    const uint16_t* q_bf16,
    const float* k_mean_f32,
    const float* sinks_f32,
    float* sinks_eff_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream);

/* Queries compiled ABI constants for link-time Rust/C verification without touching a GPU. */
void magi2_quant_attn_abi_info(
    uint32_t* out_abi_version,
    uint32_t* out_fp8_default_block,
    uint32_t* out_nvfp4_group_size);

#ifdef __cplusplus
}
#endif

#endif /* MAGI2_QUANT_ATTN_H */
