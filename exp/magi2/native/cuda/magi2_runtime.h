/*
 * Production SM120 / SM121 CUDA Runtime Executor C-ABI (`exp/magi2/native/cuda/`).
 *
 * Wires together:
 *   1. All 11 DiT non-LLM CUDA ops (`magi2_ops.h`) + 6 quantized attention ops (`magi2_quant_attn.h`)
 *   2. cuBLASLt BF16 & FP32 dense/grouped GEMM wrappers using a preallocated fixed workspace
 *   3. FlashAttention-style tiled BF16 + Smooth-K FP8 E4M3 bidirectional GQA+sinks kernels
 *      (64-bit indexed, bounded static SMEM, zero local-memory spills)
 *   4. CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`) loader for SM120a/SM121a
 *      `MAGI2_PROGRAMS.json` NVFP4 W4A4 `MagiMoeV1` cubins (live runtime scalar row counts)
 *   5. Preallocated fixed-capacity workspace arena (zero steady-state allocations)
 *   6. Real `cudaMemcpyPeerAsync` P2P helpers for 2x RTX Ulysses SP2 & local MoE exchange
 *
 * Strictly isolated under `exp/magi2/native/cuda/`.
 */
#ifndef MAGI2_RUNTIME_H
#define MAGI2_RUNTIME_H

#include "magi2_ops.h"
#include "magi2_quant_attn.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAGI2_RUNTIME_ABI_VERSION 1u
#define MAGI2_RUNTIME_WORKSPACE_ALIGN 256u
#define MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES (32ull * 1024ull * 1024ull)

/* Input geometry for preplanning a single fixed-capacity runtime workspace arena.
 * Contains ONLY static model geometry and admitted capacity bounds — NEVER live request counts. */
typedef struct Magi2WorkspaceSpec {
    uint64_t max_local_rows;
    uint64_t max_total_rows;
    uint64_t max_kv_rows;
    uint32_t hidden_dim;
    uint32_t num_heads_q;
    uint32_t num_heads_kv;
    uint32_t head_dim;
    uint32_t inter_dim;
    uint32_t mm_chunk_rows;
    uint32_t moe_wave_cap;
    uint32_t local_moe_heads;
    uint32_t rtx_count;
    uint64_t cublas_workspace_bytes;
} Magi2WorkspaceSpec;

/* Exact deterministic 256B-aligned 64-bit byte offsets inside the single runtime workspace arena. */
typedef struct Magi2WorkspacePlan {
    uint64_t total_bytes;
    uint64_t cublas_ws_offset;
    uint64_t cublas_ws_bytes;
    uint64_t residual_a_offset;
    uint64_t residual_b_offset;
    uint64_t branch_inp_offset;
    uint64_t branch_out_offset;
    uint64_t branch_norm_offset;
    uint64_t qkv_bf16_offset;
    uint64_t q_norm_f32_offset;
    uint64_t k_norm_f32_offset;
    uint64_t q_rope_bf16_offset;
    uint64_t k_rope_bf16_offset;
    uint64_t v_seq_bf16_offset;
    uint64_t attn_out_bf16_offset;
    uint64_t lse_f32_offset;
    uint64_t gate_f32_offset;
    uint64_t smooth_k_mean_f32_offset;
    uint64_t sinks_eff_f32_offset;
    uint64_t fp8_q_offset;
    uint64_t fp8_k_offset;
    uint64_t fp8_v_offset;
    uint64_t fp8_q_scales_offset;
    uint64_t fp8_k_scales_offset;
    uint64_t fp8_v_scales_offset;
    uint64_t mhc_rms_inv_f32_offset;
    uint64_t mhc_logits_f32_offset;
    uint64_t mhc_h_post_bf16_offset;
    uint64_t mhc_h_res_bf16_offset;
    uint64_t mm_gate_up_bf16_offset;
    uint64_t mm_act_bf16_offset;
    uint64_t f32_gemm_cast_offset;
    uint64_t moe_split_bf16_offset;
    uint64_t moe_merged_bf16_offset;
    uint64_t moe_scratch_offset;
    uint64_t moe_scratch_bytes;
    uint64_t moe_local_in_offset;
    uint64_t moe_local_out_offset;
    uint64_t moe_local_io_bytes;
    uint64_t moe_status_offset;
    uint64_t p2p_staging_tx_offset;
    uint64_t p2p_staging_rx_offset;
    uint64_t p2p_staging_bytes;
    uint64_t perm_i32_offset;
    uint64_t inv_perm_i32_offset;
    uint64_t rope_96_f32_offset;
    uint64_t raw_t_f32_offset;
    uint64_t moe_shared_out_offset;
    uint64_t moe_specific_out_offset;
} Magi2WorkspacePlan;

typedef struct Magi2RuntimeContext Magi2RuntimeContext;
typedef struct Magi2MoeCubinHandle Magi2MoeCubinHandle;

/* Pure-CPU ABI verification & workspace layout planning (ZERO CUDA calls!). */
void magi2_runtime_abi_info(
    uint32_t* out_abi_version,
    uint32_t* out_spec_size,
    uint32_t* out_plan_size,
    uint32_t* out_moe_args_size);

int magi2_runtime_plan_workspace(
    const Magi2WorkspaceSpec* spec,
    Magi2WorkspacePlan* out_plan);

uint64_t magi2_moe_cubin_scratch_bytes(
    uint32_t heads,
    uint32_t admitted_rows);

/* Authoritative frozen MagiMoeV1 minimum scratch bytes matching
 * `magi2_core::abi::required_scratch_bytes(admitted_rows, active_heads)` byte-for-byte. */
uint64_t magi2_moe_required_scratch_bytes(
    uint32_t admitted_rows,
    uint32_t active_heads);

/* Non-blocking CUDA stream, event, and pinned host memory helpers. */
int magi2_runtime_stream_create(int32_t device_id, void** out_stream);
int magi2_runtime_stream_destroy(int32_t device_id, void* stream);
int magi2_runtime_stream_synchronize(int32_t device_id, void* stream);
int magi2_runtime_set_device(int32_t device_id);
int magi2_runtime_memset_zero(
    int32_t device_id,
    uint64_t device_ptr,
    uint64_t byte_len,
    void* stream);

int magi2_runtime_event_create(int32_t device_id, int32_t enable_timing, void** out_event);
int magi2_runtime_event_destroy(int32_t device_id, void* event);
int magi2_runtime_event_record(int32_t device_id, void* event, void* stream);
int magi2_runtime_stream_wait_event(int32_t device_id, void* stream, void* event);
int magi2_runtime_event_synchronize(int32_t device_id, void* event);
int magi2_runtime_event_elapsed_ms(void* start_event, void* stop_event, float* out_ms);

int magi2_runtime_host_alloc_pinned(uint64_t byte_len, void** out_host_ptr);
int magi2_runtime_host_free_pinned(void* host_ptr);

/* Runtime context & single preplanned static weight arena lifecycle. */
int magi2_runtime_create(
    int32_t device_id,
    const Magi2WorkspaceSpec* spec,
    Magi2RuntimeContext** out_ctx);

int magi2_runtime_destroy(Magi2RuntimeContext* ctx);

void* magi2_runtime_stream(Magi2RuntimeContext* ctx);
void* magi2_runtime_aux_stream(Magi2RuntimeContext* ctx);
uint64_t magi2_runtime_workspace_ptr(Magi2RuntimeContext* ctx);
int magi2_runtime_get_workspace_plan(
    const Magi2RuntimeContext* ctx,
    Magi2WorkspacePlan* out_plan);
int magi2_runtime_stream_sync(Magi2RuntimeContext* ctx);

/* Bounded LRU cuBLASLt heuristic/descriptor cache telemetry + pure-CPU self-test (zero GPU). */
int magi2_runtime_cublas_cache_stats(
    const Magi2RuntimeContext* ctx,
    uint64_t* out_hits,
    uint64_t* out_misses,
    uint64_t* out_evictions,
    uint32_t* out_entries);
int magi2_runtime_test_cublas_lru_cpu(void);

int magi2_runtime_alloc_arena(
    int32_t device_id,
    uint64_t byte_len,
    uint64_t* out_device_ptr);

int magi2_runtime_free_arena(
    int32_t device_id,
    uint64_t device_ptr);

int magi2_runtime_upload_arena_slice(
    int32_t device_id,
    uint64_t dst_device_ptr,
    uint64_t arena_offset,
    const void* host_src,
    uint64_t byte_len,
    void* stream);

int magi2_runtime_download_slice(
    int32_t device_id,
    void* host_dst,
    uint64_t src_device_ptr,
    uint64_t byte_len,
    void* stream);

/* cuBLASLt BF16 & FP32 dense/grouped GEMM wrappers (using preallocated fixed workspace). */

/* Computes row-major C[m, n] = alpha * A[m, k] @ B[n, k]^T + beta * C[m, n] (BF16 I/O, FP32 acc). */
int magi2_gemm_bf16_tn(
    Magi2RuntimeContext* ctx,
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    float beta,
    void* stream);

/* Computes row-major C[m, n] = A[m, k] @ B[n, k]^T (+ optional bias[n]) in FP32. */
int magi2_gemm_f32_tn(
    Magi2RuntimeContext* ctx,
    const float* a_f32,
    const float* b_f32,
    const float* bias_f32,
    float* c_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream);

/* Computes row-major C_f32[m, n] = BF16_to_F32(A_bf16[m, k]) @ B_f32[n, k]^T using preallocated cast workspace. */
int magi2_gemm_bf16_x_f32_tn(
    Magi2RuntimeContext* ctx,
    const uint16_t* a_bf16,
    const float* b_f32,
    float* c_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream);

/* Dispatches 1-modality or 3-modality GroupedLinear BF16 over [0..mod0_end), [mod0_end..mod1_end), [mod1_end..rows). */
int magi2_grouped_gemm_bf16(
    Magi2RuntimeContext* ctx,
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    void* stream);

/* Supporting elementwise/permute/pack helpers (zero spills, 64-bit indexed). */
int magi2_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int64_t count,
    void* stream);

int magi2_f32_to_bf16(
    const float* src_f32,
    uint16_t* dst_bf16,
    int64_t count,
    void* stream);

int magi2_f32_add_bias_inplace(
    float* data_f32,
    const float* bias_f32,
    int64_t rows,
    int32_t cols,
    void* stream);

int magi2_permute_rows_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    const int32_t* index_map,
    int64_t rows,
    int32_t cols,
    void* stream);

int magi2_permute_rows_f32(
    const float* src_f32,
    float* dst_f32,
    const int32_t* index_map,
    int64_t rows,
    int32_t cols,
    void* stream);

int magi2_split_qkv_bf16(
    const uint16_t* qkv_bf16,
    uint16_t* q_bf16,
    uint16_t* k_bf16,
    uint16_t* v_bf16,
    int64_t rows,
    int32_t q_dim,
    int32_t kv_dim,
    void* stream);

int magi2_unscaled_rmsnorm_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int64_t rows,
    int32_t dim,
    float eps,
    void* stream);

int magi2_pack_moe_heads_bf16(
    const uint16_t* full_bf16,
    uint16_t* packed_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t head_dim,
    void* stream);

int magi2_unpack_moe_heads_bf16(
    const uint16_t* packed_bf16,
    uint16_t* full_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t head_dim,
    void* stream);

int magi2_slice_heads_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream);

int magi2_scatter_heads_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream);

int magi2_slice_heads_u8(
    const uint8_t* src_u8,
    uint8_t* dst_u8,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream);

int magi2_slice_f32_cols(
    const float* src_f32,
    float* dst_f32,
    int64_t rows,
    int32_t total_cols,
    int32_t col_start,
    int32_t slice_cols,
    void* stream);

/* Exact MAGI-2 MoE residual parenthesization: out[i] = bf16(routed[i] + bf16(shared[i] + specific[i])). */
int magi2_moe_combine_3way_bf16(
    const uint16_t* routed_bf16,
    const uint16_t* shared_bf16,
    const uint16_t* specific_bf16,
    uint16_t* out_bf16,
    int64_t count,
    void* stream);

/* FlashAttention-style tiled bidirectional GQA + online-fused sinks (BF16 & Smooth-K FP8 E4M3). */
int magi2_flash_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream);

int magi2_flash_attn_bf16_on_device(
    int32_t device_id,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream);

int magi2_flash_attn_fp8_e4m3(
    const uint8_t* q_fp8,
    const float* q_scales_f32,
    const uint8_t* k_fp8,
    const float* k_scales_f32,
    const uint8_t* v_fp8,
    const float* v_scales_f32,
    const float* sinks_eff_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    int32_t block_size,
    void* stream);

int magi2_flash_attn_fp8_e4m3_on_device(
    int32_t device_id,
    const uint8_t* q_fp8,
    const float* q_scales_f32,
    const uint8_t* k_fp8,
    const float* k_scales_f32,
    const uint8_t* v_fp8,
    const float* v_scales_f32,
    const float* sinks_eff_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    int32_t block_size,
    void* stream);

/* Runs Smooth-K mean + FP8 E4M3 quantization of Q/K/V + shifted sinks into `ctx`'s preallocated
 * workspace FP8 buffers (used by single-RTX and 2xRTX head-parallel FP8 attention!). */
int magi2_runtime_prepare_fp8_qkv(
    Magi2RuntimeContext* ctx,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float* sinks_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream);

/* Unified attention dispatcher routing BF16 or Smooth-K FP8 E4M3 using preallocated ctx workspace. */
int magi2_runtime_dispatch_attention(
    Magi2RuntimeContext* ctx,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    uint32_t precision,
    void* stream);

/* CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`) loader for MAGI2_PROGRAMS.json cubins. */
int magi2_moe_cubin_load_data(
    const void* cubin_bytes,
    size_t cubin_len,
    int32_t expected_sm,
    Magi2MoeCubinHandle** out_handle);

int magi2_moe_cubin_unload(Magi2MoeCubinHandle* handle);

int magi2_moe_cubin_launch(
    Magi2MoeCubinHandle* handle,
    void* stream,
    const MagiMoeV1Descriptor* desc,
    uint64_t seq);

int magi2_moe_cubin_mark_trailer(
    Magi2MoeCubinHandle* handle,
    void* stream,
    uint64_t trailer_ptr,
    uint64_t seq,
    uint32_t mode,
    uint64_t status_ptr);

/* Real `cudaMemcpyPeerAsync` P2P helpers for 2x RTX Ulysses SP2 & local MoE exchange. */
int magi2_p2p_enable_access(int32_t src_device, int32_t dst_device);

int magi2_p2p_copy_async(
    void* dst_ptr,
    int32_t dst_device,
    const void* src_ptr,
    int32_t src_device,
    uint64_t byte_len,
    void* stream);

#ifdef __cplusplus
}
#endif

#endif /* MAGI2_RUNTIME_H */
