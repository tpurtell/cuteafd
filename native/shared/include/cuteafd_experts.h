#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define CUTEAFD_V41_EXPERT_POINTERS 44
/* Dedicated non-CUDA error returned by native expert helpers when called before
 * `cuteafd_set_expert_hidden` has configured the process expert width. Negative
 * so it never collides with any `cudaError_t` value (>= 0). */
#define CUTEAFD_EXPERT_HIDDEN_NOT_SET (-1001)
/* Process-wide routed-expert hidden size for the pack, wire and route-reduce
 * helpers. Starts unset (0); helpers that depend on it refuse with
 * CUTEAFD_EXPERT_HIDDEN_NOT_SET until set. Set it once before any launch;
 * zero or sizes without a compiled instantiation return cudaErrorInvalidValue. */
int32_t cuteafd_set_expert_hidden(uint32_t hidden);
uint32_t cuteafd_expert_hidden(void);
/* Per-expert prepared sizes in bytes: W13, W13 scales, W2, W2 scales.
 * Logical intermediate must be 2304 (full RTX / coordinator), 1152 (RTX TP2 or
 * Spark TP2), 768 (Spark TP3), 576 (backbone TP4), or 384 (pure Spark TP6).
 * Every accepted extent is a multiple of 32 so the K/32 UE8M0 scale axis is
 * exact; storage is padded up to 128 along the packed axis (TP4 576 -> 640; the
 * others, including TP6 384, are already aligned).
 * Sources are contiguous official bytes: W1, W3, W2, S1, S3, S2.
 * Destinations are distinct, 16-byte aligned device allocations with the sizes
 * returned below; source and destination storage must not overlap.
 * Representation-only transform preserves FP4/E8M0 bytes and zero-pads tails;
 * caller owns all buffers and stream ordering through completion. */
int32_t cuteafd_expert_packed_sizes(uint32_t intermediate, uint64_t bytes[4]);
int32_t cuteafd_pack_expert_async(const uint8_t* const sources[6],
    uint8_t* const destinations[4], uint32_t intermediate, void* stream);
/* Payload-only form for packages that generate coded scales independently.
 * Sources W1/W3/W2 and destinations W13/W2 use the same layouts and lifetimes. */
int32_t cuteafd_pack_expert_weights_async(const uint8_t* const sources[3],
    uint8_t* const destinations[2], uint32_t intermediate, void* stream);
/* Zero disjoint row tails on the current device. pitch >= width; the full
 * pitched extent must fit destination_bytes and stay live through completion. */
int32_t cuteafd_zero_pitched_async(void* destination, uint64_t destination_bytes,
    uint64_t pitch, uint64_t width, uint64_t rows, void* stream);

/* Per-plane form of the same pack. W13/S13 sources are [up;gate] with
 * independently zero-padded halves; W2/S2 sources retain logical K pitch.
 * Plane is 0..3; byte extents and non-overlap are checked before launch. */
int32_t cuteafd_pack_expert_plane_async(const uint8_t* source, uint64_t source_bytes,
    uint8_t* destination, uint64_t destination_bytes, uint32_t intermediate,
    uint32_t plane, void* stream);
/* Tile-aligned rows of one weight projection, using the same pack kernel.
 * Projection 0 gate, 1 up, 2 down; source contains only [first, first+rows).
 * Destination is the full native W13/W2 plane. Each launch writes only its
 * rows' uint32 lanes, including final padding, even for shared FC1 tiles. */
int32_t cuteafd_pack_expert_window_async(const uint8_t* source, uint64_t source_bytes,
    uint8_t* destination, uint64_t destination_bytes, uint32_t intermediate,
    uint32_t projection, uint32_t first, uint32_t rows, void* stream);
/* Load-time V4.1 scales: uint16 K128 offsets in N256 lane-major order,
 * followed by stored_rows uint8 row bases. The caller zeros omitted rows.
 * Sources are device-visible (device or mapped pinned memory); the jobs table
 * is mapped pinned host memory. Output planes are device allocations; the
 * uint64 error word is device-visible and read by the host only after draining.
 * Initialize error to UINT64_MAX; on span >15 it receives the first
 * (job_index << 32 | source_row). A failed load must never publish its output.
 * No allocation or synchronization; all storage lives through completion. */
typedef struct cuteafd_scale_code_job_t {
  const uint8_t* source;
  uint8_t* destination;
  uint64_t source_bytes, destination_bytes, pitch;
  uint32_t rows, columns, stored_rows, start_row;
} cuteafd_scale_code_job_t;
int32_t cuteafd_v41_pack_scale_codes_async(const cuteafd_scale_code_job_t* jobs,
    uint32_t count, uint64_t* error, void* stream);
/* One resident V4.1 MXFP4 expert, in W13, coded S13, W2, coded S2 order.
 * first and width are global intermediate coordinates in units of one column.
 * Planes are 16-byte aligned device pointers at the physical slot. bytes gives
 * the available extents. Sources must contain canonical native row codes.
 * Pass 1..8 consecutive source shards intersecting and covering destination.
 * Reverse the roles for the inverse. Host descriptors are consumed at launch.
 * Keep planes and the disjoint device error word on the current device
 * and alive through stream completion.
 * Initialize error to UINT32_MAX and reject publication on any other value
 * (first FC2 row with unrepresentable joined scale span). */
typedef struct cuteafd_mxfp4_shard_t {
  uint32_t first, width;
  uint8_t* planes[4];
  uint64_t bytes[4];
} cuteafd_mxfp4_shard_t;
int32_t cuteafd_v41_repack_mxfp4_async(const cuteafd_mxfp4_shard_t* sources,
    uint32_t count, const cuteafd_mxfp4_shard_t* destination, uint32_t* error,
    void* stream);
/* Pointer slots follow the exported dynamic W4A8 C ABI; see the manifest. */
typedef struct cuteafd_expert_launch_t {
  void* tensors[CUTEAFD_V41_EXPERT_POINTERS];
  int32_t num_tokens;
  int32_t max_rows;
  int32_t scatter_rows;
  int32_t rows_padded;
  int32_t max_tasks;
  int32_t max_phys_tiles;
  int32_t max_active_clusters;
  void* stream;
} cuteafd_expert_launch_t;

typedef struct cuteafd_expert_info_t {
  uint32_t abi_version;
  uint32_t role; /* 0: coordinator dSpark; 1: Spark TP4 shard; 2: full RTX backbone; 3: backbone TP2;
                    4: dSpark TP2; 5: Spark TP2 shard (intermediate 1152); 6: Spark TP3 shard (intermediate 768);
                    7: Spark TP6 shard (intermediate 384, no padding)
// 8: Spark TP8 shard (intermediate 288, stored 384) */
  uint32_t experts;
  uint32_t hidden_size;
  uint32_t logical_intermediate;
  uint32_t kernel_intermediate;
  uint32_t topk;
  uint32_t capacity_rows;
  uint64_t scratch_bytes;
  int32_t max_rows;
  int32_t rows_padded;
  int32_t max_tasks;
  int32_t max_phys_tiles;
  int32_t max_active_clusters;
  uint32_t input_dtype; /* ABI 2: 1 BF16; 7 row E4M3 + UE8M0 K32 scales */
} cuteafd_expert_info_t;

/* Additive numerical attestation; the existing 64-byte expert info ABI is unchanged.
 * Fold: 1 ascending FP32 slice planes, 2 atomic tokens, 3 live-row hybrid,
 * 4 STREAM original routes, 5 ascending BF16 route updates.
 * Implementation: 1 slices, 2 hybrid, 3 STREAM, 4 dynamic NVFP4.
 * Generated from the same recipe as the compiled AOT variant. */
typedef struct cuteafd_expert_reduction_t {
  uint32_t version, slice_width, fc2_k_steps, plane_count, plane_fold;
  uint32_t implementation, mma_k, block_threads, fc1_k_stage;
} cuteafd_expert_reduction_t;
int32_t cuteafd_v41_nvfp4_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_nvfp4_spark_tp3_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_nvfp4_spark_tp6_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_local_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_tp2_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_spark_tp2_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_spark_tp3_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_spark_tp6_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);
int32_t cuteafd_v41_spark_tp8_expert_info_reduction(int32_t capacity, cuteafd_expert_reduction_t* out);

/* Prewarm before graph capture. Quantize BF16 [rows,5120] into contiguous
 * 5280-byte rows: 5120 E4M3 bytes then 160 UE8M0 K32 scales, amax floor 1e-4.
 * Caller owns nonoverlapping 16-byte-aligned input/output on the initialized
 * device, valid through stream completion; 1 <= rows <= 4096. No allocation
 * or synchronization occurs in quantize. Input BF16 rounding is preserved. */
int32_t cuteafd_v41_expert_input_quant_initialize(void** out_kernel);
int32_t cuteafd_v41_expert_input_quantize_async(void* kernel,
    const uint16_t* input, uint8_t* output, uint32_t rows, void* stream);

/* These functions return CUDA runtime error codes (zero is success).
 * Initialize before graph capture; each variant binds to its first CUDA device.
 * Kernel handles borrow the library and must outlive every launch/graph replay.
 * Callers own CUDA buffers, capacity, initialization and stream ordering. */
/* Additive metadata query: rows=0 gives the compiled grouped tile; positive
 * rows select the actual compact/hybrid path. No GPU initialization is needed. */
int32_t cuteafd_v41_expert_group_rows(int32_t capacity, int32_t rows, uint32_t* out);
int32_t cuteafd_v41_expert_info(int32_t capacity, cuteafd_expert_info_t* out);
int32_t cuteafd_v41_expert_initialize(int32_t capacity, void** out_kernel);
int32_t cuteafd_v41_expert_launch(void* kernel, const cuteafd_expert_launch_t* args);
/* Caller-owned scratch must be 16-byte aligned and at least info.scratch_bytes.
 * Bind writes only scratch pointer slots, preserving caller weight/input slots.
 * Initialize once before use/capture, with exclusive ownership on this stream;
 * it zeros storage and sets the native E8M0 recipe's global scales to one. */
int32_t cuteafd_v41_expert_bind_scratch(void* kernel, void* storage,
    uint64_t bytes, void* tensors[CUTEAFD_V41_EXPERT_POINTERS]);
int32_t cuteafd_v41_expert_initialize_scratch_async(void* kernel, void* storage,
    uint64_t bytes, void* stream);

/* Spark TP2/TP3/TP6 shard families (native FP8 K32, SM121 only).
 * Same per-call contract as cuteafd_v41_expert_*, but a distinct symbol family
 * and role id per TP degree (5: TP2 logical intermediate 1152; 6: TP3 768;
 * 7: TP6 384). All are unpadded (kernel_intermediate == logical_intermediate).
 * Artifacts are pre-compiled per capacity; there is no runtime compilation path. */
int32_t cuteafd_v41_spark_tp2_expert_info(int32_t capacity, cuteafd_expert_info_t* out);
int32_t cuteafd_v41_spark_tp2_expert_group_rows(int32_t capacity, int32_t rows, uint32_t* out);
int32_t cuteafd_v41_spark_tp2_expert_initialize(int32_t capacity, void** out_kernel);
int32_t cuteafd_v41_spark_tp2_expert_launch(void* kernel, const cuteafd_expert_launch_t* args);
int32_t cuteafd_v41_spark_tp2_expert_bind_scratch(void* kernel, void* storage,
    uint64_t bytes, void* tensors[CUTEAFD_V41_EXPERT_POINTERS]);
int32_t cuteafd_v41_spark_tp2_expert_initialize_scratch_async(void* kernel, void* storage,
    uint64_t bytes, void* stream);
int32_t cuteafd_v41_spark_tp2_expert_output_kind(int32_t capacity, uint32_t* out);
int32_t cuteafd_v41_spark_tp3_expert_info(int32_t capacity, cuteafd_expert_info_t* out);
int32_t cuteafd_v41_spark_tp3_expert_group_rows(int32_t capacity, int32_t rows, uint32_t* out);
int32_t cuteafd_v41_spark_tp3_expert_initialize(int32_t capacity, void** out_kernel);
int32_t cuteafd_v41_spark_tp3_expert_launch(void* kernel, const cuteafd_expert_launch_t* args);
int32_t cuteafd_v41_spark_tp3_expert_bind_scratch(void* kernel, void* storage,
    uint64_t bytes, void* tensors[CUTEAFD_V41_EXPERT_POINTERS]);
int32_t cuteafd_v41_spark_tp3_expert_initialize_scratch_async(void* kernel, void* storage,
    uint64_t bytes, void* stream);
int32_t cuteafd_v41_spark_tp3_expert_output_kind(int32_t capacity, uint32_t* out);
int32_t cuteafd_v41_spark_tp6_expert_info(int32_t capacity, cuteafd_expert_info_t* out);
int32_t cuteafd_v41_spark_tp6_expert_group_rows(int32_t capacity, int32_t rows, uint32_t* out);
int32_t cuteafd_v41_spark_tp6_expert_initialize(int32_t capacity, void** out_kernel);
int32_t cuteafd_v41_spark_tp6_expert_launch(void* kernel, const cuteafd_expert_launch_t* args);
int32_t cuteafd_v41_spark_tp6_expert_bind_scratch(void* kernel, void* storage,
    uint64_t bytes, void* tensors[CUTEAFD_V41_EXPERT_POINTERS]);
int32_t cuteafd_v41_spark_tp6_expert_initialize_scratch_async(void* kernel, void* storage,
    uint64_t bytes, void* stream);
int32_t cuteafd_v41_spark_tp6_expert_output_kind(int32_t capacity, uint32_t* out);
int32_t cuteafd_v41_spark_tp8_expert_info(int32_t capacity, cuteafd_expert_info_t* out);
int32_t cuteafd_v41_spark_tp8_expert_group_rows(int32_t capacity, int32_t rows, uint32_t* out);
int32_t cuteafd_v41_spark_tp8_expert_initialize(int32_t capacity, void** out_kernel);
int32_t cuteafd_v41_spark_tp8_expert_launch(void* kernel, const cuteafd_expert_launch_t* args);
int32_t cuteafd_v41_spark_tp8_expert_bind_scratch(void* kernel, void* storage,
    uint64_t bytes, void* tensors[CUTEAFD_V41_EXPERT_POINTERS]);
int32_t cuteafd_v41_spark_tp8_expert_initialize_scratch_async(void* kernel, void* storage,
    uint64_t bytes, void* stream);
int32_t cuteafd_v41_spark_tp8_expert_output_kind(int32_t capacity, uint32_t* out);

/* Reduce contiguous FP32 [rows,topk,5120] route planes into BF16 [rows,5120].
 * Supported geometries: ranks=1 or 2/topk=3 (RTX dSpark), ranks=4/topk=6 (backbone).
 * planes is a host array of device pointers; unused slots must be null.
 * Sum TP ranks before rounding each route to BF16, then sum routes in FP32,
 * add optional BF16 shared output and round once to BF16.
 * Output may equal shared exactly, but must not overlap any route plane or
 * partially overlap shared; all device storage must outlive stream completion.
 * No allocation or synchronization; returns a CUDA runtime error code. */
int32_t cuteafd_reduce_routes_async(const float* const planes[4],
    const uint16_t* shared, uint16_t* output, uint32_t rows,
    uint32_t ranks, uint32_t topk, void* stream);
/* ABI 3 variants expose FP32 token accumulations instead of per-route planes.
 * Kind 0: [rows,topk,5120] FP32 routes; kind 1: [rows,5120] FP32 token sums;
 * kind 2: [rows,topk,5120] BF16 deterministic routes (NVFP4 ABI 2). */
int32_t cuteafd_v41_expert_output_kind(int32_t capacity, uint32_t* out);
/* Round FP32 [rows,5120] token sums to BF16 without allocation or synchronization.
 * Nonoverlapping storage must remain alive through stream completion. */
int32_t cuteafd_compact_tokens_bf16_async(const float* tokens,
    uint16_t* output, uint32_t rows, void* stream);

/* Compact backbone serving arithmetic: sum six local FP32 route vectors in
 * slot order, then round once to a BF16 hidden-width partial. This differs
 * from per-route TP reduction above. Input [rows,6,5120], output [rows,5120].
 * Storage must not overlap and must remain alive through stream completion. */
int32_t cuteafd_compact_routes_bf16_async(const float* routes,
    uint16_t* output, uint32_t rows, void* stream);
/* Sum four compact BF16 partials in rank order in FP32, add optional BF16
 * shared expert and round once to BF16. All planes are [rows,5120].
 * Output must not overlap planes; exact output==shared is permitted, partial
 * overlap is not. Both compact functions allocate nothing and do not sync. */
int32_t cuteafd_reduce_compact_bf16_async(const uint16_t* const planes[4],
    const uint16_t* shared, uint16_t* output, uint32_t rows, void* stream);
/* TP2 compact equivalent: exactly two BF16 [rows,5120] rank planes, summed
 * in FP32 before optional BF16 shared addition and a single final BF16 rounding.
 * planes is a host array of exactly two device pointers; 1 <= rows <= 4096.
 * Same alias/lifetime rules as TP4 above; no allocation or synchronization. */
int32_t cuteafd_reduce_tp2_compact_bf16_async(const uint16_t* const planes[2],
    const uint16_t* shared, uint16_t* output, uint32_t rows, void* stream);
/* Spark compact reduction: sum ranks BF16 [rows,hidden] planes
 * in physical-rank order in FP32, add optional shared once and round once to
 * BF16. planes is a host array of eight device pointers; ranks is in 1..8.
 * Active pointers must be aligned and non-null; inactive slots must be null.
 * Output cannot overlap any plane; exact output==shared is permitted, partial
 * overlap is not. 1 <= rows <= 4096. Pointers are passed by value; no allocation
 * or synchronization. Storage must remain valid through stream completion. */
int32_t cuteafd_reduce_compact_bf16_eight_planes_async(const uint16_t* const planes[8],
    const uint16_t* shared, uint16_t* output, uint32_t rows, uint32_t ranks,
    void* stream);
/* Full local routed output: sum six FP32 routes (token_sums=0) or consume
 * FP32 token sums (token_sums=1), round to BF16, add optional BF16 shared and
 * round to BF16. Output may equal shared exactly; no routed/output overlap.
 * All storage must remain valid through stream completion. */
int32_t cuteafd_finish_local_experts_async(const float* routed,
    const uint16_t* shared, uint16_t* output, uint32_t rows,
    uint32_t token_sums, void* stream);

/* NVFP4 local equivalent: BF16 [rows,6,5120] routes accumulated in FP32,
 * rounded to BF16 before optional shared addition. Same alias/lifetime rules. */
int32_t cuteafd_finish_local_bf16_routes_async(const uint16_t* routed,
    const uint16_t* shared, uint16_t* output, uint32_t rows, void* stream);

/* NVFP4 deterministic route reduction. Inputs are BF16 [rows,6,5120];
 * accumulate six routes (and corresponding TP2 rank pairs) in FP32, with
 * a single final BF16 rounding. 1 <= rows <= 4096; disjoint input/output
 * storage on the current device must remain live through stream completion. */
int32_t cuteafd_compact_bf16_routes_async(const uint16_t* routes,
    uint16_t* output, uint32_t rows, void* stream);
int32_t cuteafd_reduce_tp2_bf16_routes_async(const uint16_t* rank0,
    const uint16_t* rank1, uint16_t* output, uint32_t rows, void* stream);

// Both FP32 rank contributions must be resident on the current device and ready
// on this stream. Sum without intermediate rank rounding; emit BF16 once.
int32_t cuteafd_reduce_tp2_experts_async(const float* rank0, const float* rank1,
    uint16_t* output, uint32_t rows, uint32_t token_sums, void* stream);

// FP32 per-token sum of one rank's FP32 [rows,6,5120] route planes into
// [rows,5120], adding routes in order 0..5 on this stream.
int32_t cuteafd_sum_tp2_routes_async(const float* routes, float* sums, uint32_t rows,
    void* stream);

// Geometry-aware FP32 route sum: [rows,topk,hidden] -> [rows,hidden]. Starts
// with route 0, then adds routes 1..topk in FP32 round-to-nearest order, exactly
// as the legacy V4.1 sum above. Disjoint storage; no allocation or sync.
int32_t cuteafd_sum_rtx_tp2_routes_async(const float* routes, float* sums,
    uint32_t rows, uint32_t hidden, uint32_t topk, void* stream);

// TP2 RTX fused combine. partial: out = dtype(FP32(routed) + FP32(shared)) over
// count elements (dtype 0 BF16, 1 FP32; routed FP32 and shared BF16 may each be
// null). sum: out = BF16(FP32(rank0) + FP32(rank1)), inputs of dtype, rank order
// fixed so both GPUs produce the same bits. No output/input overlap.
int32_t cuteafd_rtx_tp2_partial_async(const float* routed, const uint16_t* shared,
    void* out, uint64_t count, uint32_t dtype, void* stream);
int32_t cuteafd_rtx_tp2_sum_async(const void* rank0, const void* rank1, uint16_t* out,
    uint64_t count, uint32_t dtype, void* stream);
// Zero-waste `*live_rows_ptr` variants for bucketed decode CUDA graphs: skip
// elements past `min(rows, *live_rows_ptr) * hidden` when `live_rows_ptr` is non-null.
int32_t cuteafd_add_tp2_shared_live_async(const uint16_t* a, const uint16_t* b,
    uint16_t* output, uint32_t rows, uint32_t hidden, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_rtx_tp2_partial_live_async(const float* routed, const uint16_t* shared,
    void* out, uint32_t rows, uint32_t hidden, uint32_t dtype, const uint32_t* live_rows_ptr, void* stream);
int32_t cuteafd_rtx_tp2_sum_live_async(const void* rank0, const void* rank1, uint16_t* out,
    uint32_t rows, uint32_t hidden, uint32_t dtype, const uint32_t* live_rows_ptr, void* stream);
#ifdef __cplusplus
}
#endif
