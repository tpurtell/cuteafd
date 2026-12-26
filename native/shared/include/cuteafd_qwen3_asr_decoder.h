#pragma once
#include <stdint.h>
#include "cuteafd_status.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared NeoX-RoPE + QK-Norm + Paged GQA primitives (reusable by #1293 Qwen3-TTS)
 * and fixed-workspace Qwen3-ASR-0.6B BF16 text decoder runtime.
 * All pool-scaled KV offsets use 64-bit int64_t addressing.
 * Decode batching (rows <= 4) is bitwise invariant across batch width. */

#define CUTEAFD_QWEN3_ASR_DECODER_ABI 1
#define CUTEAFD_QWEN3_ASR_DEC_LAYERS 28
#define CUTEAFD_QWEN3_ASR_DEC_HIDDEN 1024
#define CUTEAFD_QWEN3_ASR_DEC_INTERMEDIATE 3072
#define CUTEAFD_QWEN3_ASR_DEC_Q_HEADS 16
#define CUTEAFD_QWEN3_ASR_DEC_KV_HEADS 8
#define CUTEAFD_QWEN3_ASR_DEC_HEAD_DIM 128
#define CUTEAFD_QWEN3_ASR_DEC_VOCAB 151936
#define CUTEAFD_QWEN3_ASR_DEC_PAGE_SIZE 64
#define CUTEAFD_QWEN3_ASR_DEC_MAX_PREFILL_ROWS 512
#define CUTEAFD_QWEN3_ASR_DEC_MAX_DECODE_ROWS 4

/* Standalone reusable kernel 1:
 * Per-head RMSNorm on Q [rows, num_q_heads * head_dim] (in-place) and
 * K [rows, num_kv_heads * head_dim], followed by 1D NeoX half-split RoPE
 * (d paired with d + head_dim/2), and paged BF16 KV store into
 * [num_pages, num_kv_heads, page_size, head_dim] using 64-bit addressing.
 * If page_table_stride == 0, all rows share page_table[0..max_pages];
 * otherwise row r reads page_table[r * page_table_stride + logical_page]. */
cuteafd_status_t cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async(
    uint16_t* q,
    const uint16_t* k_in,
    const uint16_t* v_in,
    const uint16_t* q_norm_w,
    const uint16_t* k_norm_w,
    const int32_t* positions,
    const int32_t* page_table,
    uint16_t* k_cache,
    uint16_t* v_cache,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float rms_eps,
    float rope_theta,
    void* cuda_stream);

/* Standalone reusable kernel 2:
 * Causal paged BF16 GQA over [num_pages, num_kv_heads, page_size, head_dim] KV cache.
 * Each (row, q_head) runs in an independent CTA whose arithmetic depends ONLY on
 * that row's kv_lens[row] and page_table, guaranteeing bitwise batch invariance. */
cuteafd_status_t cuteafd_cuda_gqa_bf16_paged_async(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const int32_t* page_table,
    const int32_t* kv_lens,
    uint16_t* out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t max_pages,
    int32_t page_table_stride,
    float scale,
    void* cuda_stream);

/* Qwen3-ASR decode GQA, fixed dimensions above. Returns cudaError_t as int32_t.
 * Device buffers use the paged GQA layout above, with one table per row.
 * The caller validates lengths (1..stride * PAGE_SIZE) and physical page IDs
 * before dispatch. Eager host_lengths must match device lengths. Replay uses
 * device lengths only and may cross the score staging thresholds.
 * scores is non-overlapping FP32 scratch of at least MAX_PREFILL_ROWS *
 * INTERMEDIATE * sizeof(uint16_t) bytes, live until stream completion. */
int32_t cuteafd_qwen3_asr_decode_gqa_bf16_async(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* page_table, const int32_t* kv_lens, uint16_t* out,
    float* scores, uint64_t score_bytes, const int32_t* host_lengths,
    int32_t rows, int32_t page_table_stride, float scale, void* cuda_stream);

/* Standalone helper: SwiGLU elementwise silu(gate) * up -> out for split BF16 buffers. */
cuteafd_status_t cuteafd_cuda_qwen3_silu_mul_split_bf16_async(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* out,
    int32_t rows,
    int32_t intermediate,
    void* cuda_stream);

/* Standalone helper: deterministic FP32 argmax (tie-break: lowest token ID). */
cuteafd_status_t cuteafd_cuda_qwen3_argmax_f32_async(
    const float* logits,
    uint32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    void* cuda_stream);

typedef struct {
  uint64_t input_ln_w;
  uint64_t post_ln_w;
  uint64_t q_norm_w;
  uint64_t k_norm_w;
  uint64_t q_w;
  uint64_t k_w;
  uint64_t v_w;
  uint64_t o_w;
  uint64_t gate_w;
  uint64_t up_w;
  uint64_t down_w;
} cuteafd_qwen3_asr_dec_layer;

typedef struct {
  uint32_t abi_version;
  uint32_t pool_tokens; /* positive multiple of 64, default 8192 */
  uint32_t tied_lm_head; /* 1 if lm_head shares embed_tokens bytes, 0 if separate */
  uint32_t reserved;
  float rms_eps;    /* 1e-6 */
  float rope_theta; /* 1e6 */
  uint64_t weight_bytes;
  uint64_t embed_tokens_w;
  uint64_t lm_head_w; /* equals embed_tokens_w when tied_lm_head == 1 */
  uint64_t final_norm_w;
  cuteafd_qwen3_asr_dec_layer layers[CUTEAFD_QWEN3_ASR_DEC_LAYERS];
} cuteafd_qwen3_asr_decoder_spec;

typedef struct {
  uint64_t weights;
  uint64_t kv;
  uint64_t scratch;
  uint64_t blas_workspace;
  uint64_t workspace_total;
  uint64_t device_allocations;
} cuteafd_qwen3_asr_decoder_ledger;

typedef struct {
  uint32_t weight_kind;
  const char* weight_owner;
  uint32_t kv_kind;
  const char* kv_owner;
  uint32_t workspace_kind;
  const char* workspace_owner;
} cuteafd_qwen3_asr_decoder_tags;

typedef struct {
  void* weights;
  uint64_t weight_bytes;
  void* kv;
  uint64_t kv_bytes;
  void* workspace;
  uint64_t workspace_bytes;
} cuteafd_qwen3_asr_decoder_backings;

enum {
  CUTEAFD_QWEN3_ASR_DEC_RELEASED_WEIGHTS = 1u,
  CUTEAFD_QWEN3_ASR_DEC_RELEASED_KV = 2u,
  CUTEAFD_QWEN3_ASR_DEC_RELEASED_WORKSPACE = 4u,
};

int32_t cuteafd_qwen3_asr_decoder_required(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    cuteafd_qwen3_asr_decoder_ledger* out);

int32_t cuteafd_qwen3_asr_decoder_create(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    uint64_t admitted_bytes,
    const cuteafd_qwen3_asr_decoder_tags* tags,
    void** out_owner);

/* Track 5 Elastic VMM two-phase boot:
 * 1. `create_external_cold` creates the worker stream/event and pre-warms the thread-local
 *    cuBLAS handle BEFORE primary baseline sampling (0 B sidecar weights/KV/workspace arenas).
 * 2. `bind_external_va` attaches invariant `weights_va`/`kv_va`/`workspace_va` slices after
 *    `NativeElasticVmmPool` is created (pure pointer arithmetic, 0 B GPU allocations).
 * `create_external` combines both phases in one call. */
int32_t cuteafd_qwen3_asr_decoder_create_external_cold(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    void** out_owner);

int32_t cuteafd_qwen3_asr_decoder_bind_external_va(
    void* owner,
    void* weights_va,
    uint64_t weights_bytes,
    void* kv_va,
    uint64_t kv_bytes,
    void* workspace_va,
    uint64_t workspace_bytes);

int32_t cuteafd_qwen3_asr_decoder_create_external(
    const cuteafd_qwen3_asr_decoder_spec* spec,
    int32_t device,
    void* weights_va,
    uint64_t weights_bytes,
    void* kv_va,
    uint64_t kv_bytes,
    void* workspace_va,
    uint64_t workspace_bytes,
    void** out_owner);

int32_t cuteafd_qwen3_asr_decoder_stream(void* owner, void** out_stream);
int32_t cuteafd_qwen3_asr_decoder_invalidate_external(void* owner);
int32_t cuteafd_qwen3_asr_decoder_reinit_external(void* owner);

int32_t cuteafd_qwen3_asr_decoder_weight_arena(void* owner, void** out_arena);
int32_t cuteafd_qwen3_asr_decoder_upload_weights(void* owner, const void* host_weights, uint64_t bytes);
int32_t cuteafd_qwen3_asr_decoder_commit_weights(void* owner);

/* Run full chunked (<=512 rows) prefill for one sequence of `seq_len` tokens
 * (1..=pool_tokens), replacing every token equal to `audio_pad_token_id` in order
 * with rows from device BF16 `audio_embeds` ([audio_token_count, 1024]).
 * If `audio_stream` is non-NULL, waits for it via CUDA event before reading `audio_embeds`.
 * Writes the last prompt token's greedy argmax ID into `*out_next_token` and optionally
 * copies the last token's FP32 logits [151936] into `host_logits_opt`. */
int32_t cuteafd_qwen3_asr_decoder_prefill(
    void* owner,
    const uint32_t* host_token_ids,
    uint32_t seq_len,
    uint32_t audio_pad_token_id,
    const uint16_t* device_audio_embeds,
    uint32_t audio_token_count,
    void* audio_stream,
    const int32_t* host_page_table,
    uint32_t page_count,
    uint32_t* out_next_token,
    float* host_logits_opt);

/* Run one bounded prefill chunk (`1 <= chunk_len <= 512`) starting at `start_pos`
 * into the paged KV cache, allowing callers on 2-GPU TP2 to release/re-acquire
 * `GpuTurn` and check cancellation cleanly between chunks on long (60-300 s)
 * audio clips. When `finalize != 0`, runs final RMSNorm + LM head + argmax on
 * the final chunk row and writes `*out_next_token_opt` (and optional `host_logits_opt`).
 * Always drains `o->stream` before returning. */
int32_t cuteafd_qwen3_asr_decoder_prefill_chunk(
    void* owner,
    const uint32_t* host_token_ids,
    uint32_t start_pos,
    uint32_t chunk_len,
    uint32_t audio_pad_token_id,
    const uint16_t* device_audio_embeds,
    uint32_t audio_offset,
    uint32_t audio_total_tokens,
    void* audio_stream,
    const int32_t* host_page_table,
    uint32_t page_count,
    uint32_t finalize,
    uint32_t* out_next_token_opt,
    float* host_logits_opt);

/* Run one single- or multi-row decode step (1 <= batch_rows <= 4).
 * Each row r uses host_token_ids[r], host_positions[r], and
 * host_page_tables[r * page_table_stride ..].
 * Uses row-independent GEMV and CTA-per-(row,head) attention so batch_rows=1
 * and batch_rows=N produce bitwise-identical logits and argmax tokens. */
int32_t cuteafd_qwen3_asr_decoder_decode_batch(
    void* owner,
    const uint32_t* host_token_ids,
    const int32_t* host_positions,
    const int32_t* host_page_tables,
    uint32_t batch_rows,
    uint32_t page_table_stride,
    uint32_t* out_next_tokens,
    float* host_logits_opt);

int32_t cuteafd_qwen3_asr_decoder_get_ledger(void* owner, cuteafd_qwen3_asr_decoder_ledger* out);
int32_t cuteafd_qwen3_asr_decoder_get_backings(void* owner, cuteafd_qwen3_asr_decoder_backings* out);
int32_t cuteafd_qwen3_asr_decoder_destroy_backings(void* owner, uint32_t* released);
int32_t cuteafd_qwen3_asr_decoder_destroy(void* owner);

#ifdef __cplusplus
}
#endif
