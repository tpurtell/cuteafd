#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUTEAFD_TTS_ABI 1
#define CUTEAFD_TTS_TALKER_LAYERS 28
#define CUTEAFD_TTS_CP_LAYERS 5
#define CUTEAFD_TTS_NUM_CODE_GROUPS 16
#define CUTEAFD_TTS_PRE_LAYERS 8
#define CUTEAFD_TTS_UPSAMPLE_BLOCKS 2
#define CUTEAFD_TTS_DECODER_BLOCKS 4
#define CUTEAFD_TTS_RESUNITS_PER_BLOCK 3
#define CUTEAFD_TTS_SAMPLES_PER_FRAME 1920

/* All weight offsets are 256-byte aligned byte offsets into the single static
 * resident weight arena (`weight_bytes`). Native BF16 (Talker + Code Predictor)
 * and native F32 (12Hz speech tokenizer decoder) weights only; zero expanded
 * or dequantized weight caches. */

typedef struct cuteafd_tts_talker_layer_offsets {
  uint64_t input_layernorm;
  uint64_t post_attention_layernorm;
  uint64_t q_proj;
  uint64_t k_proj;
  uint64_t v_proj;
  uint64_t o_proj;
  uint64_t q_norm;
  uint64_t k_norm;
  uint64_t gate_proj;
  uint64_t up_proj;
  uint64_t down_proj;
} cuteafd_tts_talker_layer_offsets;

typedef struct cuteafd_tts_pre_layer_offsets {
  uint64_t input_layernorm;
  uint64_t post_attention_layernorm;
  uint64_t q_proj;
  uint64_t k_proj;
  uint64_t v_proj;
  uint64_t o_proj;
  uint64_t self_attn_layer_scale;
  uint64_t mlp_layer_scale;
  uint64_t gate_proj;
  uint64_t up_proj;
  uint64_t down_proj;
} cuteafd_tts_pre_layer_offsets;

typedef struct cuteafd_tts_upsample_block_offsets {
  uint64_t transconv_w;
  uint64_t transconv_b;
  uint64_t dwconv_w;
  uint64_t dwconv_b;
  uint64_t norm_w;
  uint64_t norm_b;
  uint64_t pwconv1_w;
  uint64_t pwconv1_b;
  uint64_t pwconv2_w;
  uint64_t pwconv2_b;
  uint64_t gamma;
} cuteafd_tts_upsample_block_offsets;

typedef struct cuteafd_tts_resunit_offsets {
  uint64_t act1_alpha;
  uint64_t act1_beta;
  uint64_t conv1_w;
  uint64_t conv1_b;
  uint64_t act2_alpha;
  uint64_t act2_beta;
  uint64_t conv2_w;
  uint64_t conv2_b;
} cuteafd_tts_resunit_offsets;

typedef struct cuteafd_tts_decoder_block_offsets {
  uint64_t snake_alpha;
  uint64_t snake_beta;
  uint64_t transconv_w;
  uint64_t transconv_b;
  cuteafd_tts_resunit_offsets res_units[CUTEAFD_TTS_RESUNITS_PER_BLOCK];
} cuteafd_tts_decoder_block_offsets;

typedef struct cuteafd_tts_spec {
  uint32_t abi_version;
  uint32_t max_talker_positions; /* default 4096 */
  uint32_t max_prefill_tokens;   /* default 512 */
  uint32_t max_decode_frames;    /* default 512 (covers >=300-frame oracle & 400-frame piece cap) */
  uint64_t weight_bytes;         /* exact 256B-aligned static arena size */

  /* Talker (BF16) */
  uint64_t talker_text_embedding;
  uint64_t talker_text_proj_fc1_w;
  uint64_t talker_text_proj_fc1_b;
  uint64_t talker_text_proj_fc2_w;
  uint64_t talker_text_proj_fc2_b;
  uint64_t talker_codec_embedding;
  uint64_t talker_codec_head;
  uint64_t talker_norm;
  cuteafd_tts_talker_layer_offsets talker_layers[CUTEAFD_TTS_TALKER_LAYERS];

  /* Code Predictor (BF16) */
  cuteafd_tts_talker_layer_offsets cp_layers[CUTEAFD_TTS_CP_LAYERS];
  uint64_t cp_norm;
  uint64_t cp_codec_embedding[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];
  uint64_t cp_lm_head[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];

  /* 12Hz Speech Tokenizer Decoder (F32) */
  uint64_t rvq_first_input_proj;
  uint64_t rvq_first_output_proj;
  uint64_t rvq_first_cluster_usage;
  uint64_t rvq_first_embedding_sum;
  uint64_t rvq_rest_input_proj;
  uint64_t rvq_rest_output_proj;
  uint64_t rvq_rest_cluster_usage[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];
  uint64_t rvq_rest_embedding_sum[CUTEAFD_TTS_NUM_CODE_GROUPS - 1];

  uint64_t pre_conv_w;
  uint64_t pre_conv_b;

  uint64_t pre_input_proj_w;
  uint64_t pre_input_proj_b;
  cuteafd_tts_pre_layer_offsets pre_layers[CUTEAFD_TTS_PRE_LAYERS];
  uint64_t pre_norm;
  uint64_t pre_output_proj_w;
  uint64_t pre_output_proj_b;

  cuteafd_tts_upsample_block_offsets upsample[CUTEAFD_TTS_UPSAMPLE_BLOCKS];

  uint64_t dec_in_conv_w;
  uint64_t dec_in_conv_b;
  cuteafd_tts_decoder_block_offsets dec_blocks[CUTEAFD_TTS_DECODER_BLOCKS];
  uint64_t dec_out_snake_alpha;
  uint64_t dec_out_snake_beta;
  uint64_t dec_out_conv_w;
  uint64_t dec_out_conv_b;
} cuteafd_tts_spec;

typedef struct cuteafd_tts_ledger {
  uint64_t weights_bytes;
  uint64_t kv_bytes;
  uint64_t workspace_bytes;      /* includes blas_workspace_bytes */
  uint64_t blas_workspace_bytes;
  uint64_t graphs_bytes;         /* 0 in PR 1 (eager) */
  uint64_t other_bytes;          /* hard invariant: always 0 */
  uint64_t device_allocations;
  uint64_t utterances;
  uint64_t frames_generated;
} cuteafd_tts_ledger;

typedef struct cuteafd_tts_sampling_params {
  uint32_t do_sample;
  float temperature;
  uint32_t top_k;
  float top_p;
  float repetition_penalty;
  uint32_t subtalker_do_sample;
  float subtalker_temperature;
  uint32_t subtalker_top_k;
  float subtalker_top_p;
  uint32_t min_new_tokens;
  uint32_t max_frames;
  uint64_t utterance_seed;
} cuteafd_tts_sampling_params;

typedef struct cuteafd_tts_piece_input {
  int32_t role_ids[3];           /* <|im_start|>, assistant, \n */
  int32_t meta_codec_ids[8];     /* [think/nothink, think_bos, (lang), think_eos, spk_id] */
  uint32_t meta_codec_len;       /* 4 (auto) or 5 (explicit lang/dialect) */
  const int32_t* text_ids;       /* tokenized piece text (excluding role prefix and 5-tok suffix) */
  uint32_t text_len;
  int32_t tts_bos_id;
  int32_t tts_eos_id;
  int32_t tts_pad_id;
  int32_t codec_pad_id;
  int32_t codec_bos_id;
  int32_t codec_eos_id;
} cuteafd_tts_piece_input;

typedef struct cuteafd_tts_piece_output {
  int16_t* out_pcm_i16;          /* >= max_frames * 1920 samples, required with checkpoint */
  float* out_pcm_f32;            /* optional host buffer of >= max_frames * 1920 samples */
  uint64_t max_samples;
  int32_t* out_codes;            /* optional host buffer of >= max_frames * 16 int32s */
  uint32_t out_num_frames;
  uint32_t out_hit_max_frames;
} cuteafd_tts_piece_output;

/* CPU-only query: validates spec and computes exact 256B-aligned owner sizes
 * without creating any CUDA context or allocation. */
int32_t cuteafd_tts_required(const cuteafd_tts_spec* spec, cuteafd_tts_ledger* out);

/* Allocate static weights, KV, and workspace arenas on `device` under explicit
 * sidecar/qwen3-tts/* ledger tags. Fails closed if admitted_bytes is smaller
 * than required total. */
int32_t cuteafd_tts_create(const cuteafd_tts_spec* spec, int32_t device,
                           uint64_t admitted_bytes, void** out_owner);

/* Track 5 Elastic VMM two-phase boot:
 * 1. `create_external_cold` initializes the worker thread's stream and thread-local
 *    cuBLAS handle BEFORE primary baseline sampling (0 B sidecar weights/KV/workspace
 *    arenas), eliminating ~600-900 ms first-wake lazy cuBLAS module/handle init and
 *    keeping `memory_reconciliation` exact.
 * 2. `bind_external_va` attaches the invariant `sidecar_va` arena slices after
 *    `NativeElasticVmmPool` is created (pure pointer arithmetic, 0 B GPU allocations).
 * `create_external` combines both phases in one call. */
int32_t cuteafd_tts_create_external_cold(const cuteafd_tts_spec* spec, int32_t device,
                                         void** out_owner);
int32_t cuteafd_tts_bind_external_va(void* owner,
                                     void* weights_va, uint64_t weights_bytes,
                                     void* kv_va, uint64_t kv_bytes,
                                     void* workspace_va, uint64_t workspace_bytes);
int32_t cuteafd_tts_create_external(const cuteafd_tts_spec* spec, int32_t device,
                                    void* weights_va, uint64_t weights_bytes,
                                    void* kv_va, uint64_t kv_bytes,
                                    void* workspace_va, uint64_t workspace_bytes,
                                    void** out_owner);

int32_t cuteafd_tts_stream(void* owner, void** out_stream);
int32_t cuteafd_tts_invalidate_external(void* owner);
int32_t cuteafd_tts_reinit_external(void* owner);

/* Upload a contiguous chunk into the static weight arena (sequential or
 * random 256B-aligned offset within [0, weight_bytes]). */
int32_t cuteafd_tts_upload(void* owner, uint64_t offset, const void* data, uint64_t bytes);

/* Drain stream and mark weights ready for inference. */
int32_t cuteafd_tts_commit_weights(void* owner);

/* Read current ledger (exact admitted bytes + counters). */
int32_t cuteafd_tts_get_ledger(void* owner, cuteafd_tts_ledger* out);

/* Destroy owner and free arenas. If stream drain fails (device fault), arenas
 * are quarantined rather than freed unsafely (`FatalDrainPolicy::FaultEngine`). */
int32_t cuteafd_tts_destroy(void* owner);

/* Full piecewise synthesis (non_streaming_mode=True): Talker prefill +
 * autoregressive Talker/Code-Predictor loop + explicit-F32 12Hz causal decoder. */
int32_t cuteafd_tts_synthesize_piece(void* owner,
                                     const cuteafd_tts_piece_input* input,
                                     const cuteafd_tts_sampling_params* sampling,
                                     cuteafd_tts_piece_output* output);

/* Synchronous checkpoints after stream drain. During generation pcm is null
 * at a frame-group boundary or points to a completed non-final waveform
 * tile before the next group starts. A non-null checkpoint requires
 * out_pcm_i16. Keep buffers valid through return and do not reenter the owner.
 * Return zero to stop immediately without further CUDA calls (success with
 * zero output frames). The final tile remains in the full piece output. */
typedef int32_t (*cuteafd_tts_checkpoint)(void* ctx, const int16_t* pcm, uint32_t frames);
int32_t cuteafd_tts_synthesize_grouped(void* owner,
                                       const cuteafd_tts_piece_input* input,
                                       const cuteafd_tts_sampling_params* sampling,
                                       cuteafd_tts_piece_output* output,
                                       cuteafd_tts_checkpoint checkpoint, void* ctx);

/* Standalone explicit-F32 12Hz speech tokenizer decoder: takes host codes
 * [num_frames, 16] int32 and outputs F32 waveform and/or PCM16 samples. */
int32_t cuteafd_tts_decode_codes(void* owner,
                                 const int32_t* codes,
                                 uint32_t num_frames,
                                 float* out_pcm_f32,
                                 int16_t* out_pcm_i16,
                                 uint64_t max_samples);

/* Teacher-forced oracle entrypoints executing the exact production Talker and
 * Code Predictor forward paths and copying F32 logits + past_hidden to host.
 *
 * Strict sequencing contract:
 * - `cuteafd_tts_talker_prefill_oracle` initializes Talker KV positions
 *   `0 .. (*out_prefill_len - 1)` and sets the owner's `next_valid_talker_pos`
 *   to `*out_prefill_len`.
 * - `cuteafd_tts_talker_step_oracle` MUST only be called after a successful
 *   `cuteafd_tts_talker_prefill_oracle` on the same `owner` (with no
 *   intervening `cuteafd_tts_synthesize_piece` or post-mutation failure), and
 *   `position` MUST advance consecutively (`*out_prefill_len`,
 *   `*out_prefill_len + 1`, ...).
 * - Pre-mutation validation rejections (such as null pointers, malformed
 *   prefill inputs, calls before prefill, skipped/reused/out-of-sequence
 *   `position`, out-of-range `position` or `frame_codes`, or device-selection
 *   errors prior to entering the mutation phase) fail closed with
 *   `cudaErrorInvalidValue` (or the device error) WITHOUT modifying the Talker
 *   KV cache or clearing `next_valid_talker_pos`; the Talker sequence is
 *   preserved and callers may retry at the expected `position` with valid
 *   inputs.
 * - By contrast, `cuteafd_tts_synthesize_piece` and entry into the mutation
 *   phase (after validation and device selection, before copying frame codes
 *   to the device or launching device work) clear `next_valid_talker_pos`
 *   immediately; any failure from that point onward leaves
 *   `next_valid_talker_pos` invalidated until a subsequent successful
 *   `cuteafd_tts_talker_prefill_oracle`. */
int32_t cuteafd_tts_talker_prefill_oracle(void* owner,
                                          const cuteafd_tts_piece_input* input,
                                          float* out_logits_f32,     /* [3072] */
                                          float* out_past_hidden_f32,/* [1024] */
                                          uint32_t* out_prefill_len);

int32_t cuteafd_tts_talker_step_oracle(void* owner,
                                       const int32_t* frame_codes,   /* [16] */
                                       uint32_t position,
                                       float* out_logits_f32,        /* [3072] */
                                       float* out_past_hidden_f32);  /* [1024] */

int32_t cuteafd_tts_code_predictor_oracle(void* owner,
                                          const float* past_hidden_f32, /* [1024] */
                                          const int32_t* frame_codes,   /* [16] teacher-forced */
                                          float* out_logits_f32);       /* [15 * 2048] */

/* -------------------------------------------------------------------------
 * Standalone low-level CUDA kernel C ABI (`cuteafd_cuda_tts_*`) for direct
 * oracle/memcheck verification and zero symbol collisions with #1292.
 * ------------------------------------------------------------------------- */

int32_t cuteafd_cuda_tts_rope_neox_bf16(uint16_t* x, int32_t seq_len, int32_t num_heads,
                                        int32_t head_dim, int32_t pos_offset,
                                        double theta, void* stream);

int32_t cuteafd_cuda_tts_rope_neox_f32(float* x, int32_t seq_len, int32_t num_heads,
                                       int32_t head_dim, int32_t pos_offset,
                                       double theta, void* stream);

int32_t cuteafd_cuda_tts_qk_rmsnorm_rope_kv_bf16(
    uint16_t* q, uint16_t* k, const uint16_t* v,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    uint16_t* k_cache, uint16_t* v_cache,
    int32_t seq_len, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float rms_eps, double rope_theta, void* stream);

int32_t cuteafd_cuda_tts_gqa_bf16(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    uint16_t* out, int32_t q_len, int32_t pos_offset,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, void* stream);

int32_t cuteafd_cuda_tts_swa_mha_f32(
    const float* q, const float* k, const float* v, float* out,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t sliding_window, void* stream);

int32_t cuteafd_cuda_tts_sample_codebook0(
    const float* logits_f32, uint8_t* seen_mask, int32_t* out_token,
    int32_t vocab_size, int32_t codec_eos_id, uint32_t frame_idx,
    uint32_t min_new_tokens, float repetition_penalty,
    uint32_t do_sample, float temperature, uint32_t top_k, float top_p,
    uint64_t utterance_seed, void* stream);

int32_t cuteafd_cuda_tts_sample_subcode(
    const float* logits_f32, int32_t* out_token,
    int32_t vocab_size, uint32_t frame_idx, uint32_t codebook_idx,
    uint32_t do_sample, float temperature, uint32_t top_k, float top_p,
    uint64_t utterance_seed, void* stream);

int32_t cuteafd_cuda_tts_snake_beta_f32(
    const float* x, const float* alpha, const float* beta, float* out,
    int32_t seq_len, int32_t channels, void* stream);

int32_t cuteafd_cuda_tts_clamp_pcm16_f32(
    const float* x, float* out_f32, int16_t* out_i16, int64_t count, void* stream);

#ifdef __cplusplus
}
#endif
