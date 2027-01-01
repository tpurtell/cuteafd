#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Official sqrtsoftplus routing: BF16 hidden [rows,5120], weight [experts,5120],
// FP32 biases [experts]; optional byte image mask [rows] selects bias_vl.
// FP32 scores workspace [rows,experts], u32 IDs and FP32 weights [rows,topk].
// experts=128/topk=3 or experts=384/topk=6; outputs disjoint from all inputs.
// hidden, weight and scores must be 16-byte aligned. Initialize AOT modules
// outside graph capture on the serving device first; no native GEMV fallback.
int32_t cuteafd_v41_router_initialize();
int32_t cuteafd_v41_router(const uint16_t* hidden,const uint16_t* weight,
    const float* bias,const float* bias_vl,const uint8_t* image_mask,float* scores,
    uint32_t* ids,float* routing,int32_t rows,int32_t experts,void* stream);
// Convert caller-projected FP32 logits in place to sqrtsoftplus scores and
// select/normalize with the same contract as cuteafd_v41_router.
int32_t cuteafd_v41_router_select_logits(float* scores,const float* bias,
    const float* bias_vl,const uint8_t* image_mask,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,void* stream);
// DeepSeek V4 routing from caller-projected FP32 logits [rows,experts]
// (rewritten in place for score layers): either bias top-k (`bias`) or hash
// layers (`tid2eid` I32 [vocab,topk] indexed by `tokens`), exactly one of
// them; weights are normalized sqrtsoftplus scores times `route_scale`.
int32_t cuteafd_dsv4_router_select(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,void* stream);
// Same, with `sigmoid` != 0 selecting sigmoid scores (GLM/Kimi, bias only
// for the choice). Bias routing supports experts <= 1024, topk <= 16; hash
// tables need sqrtsoftplus and retain experts <= 512, topk <= 8. Kimi uses
// experts=896, topk=16, route_scale=1 with no group filtering. Caller projects
// FP32 logits; IDs/weights are row-major [rows,topk], descending corrected
// score with lower expert ID on ties. Weights normalize uncorrected scores.
int32_t cuteafd_router_select(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,int32_t sigmoid,void* stream);
// Ergo: sigmoid logits [rows,256] in place. Choose eight by corrected score,
// return U32 ids and F32 weights rounded to BF16 after the routing gain.
int32_t cuteafd_ergo_router_select(float* logits,const float* bias,uint32_t* ids,
    float* weights,int32_t rows,void* stream);
// Zero-waste bucketed-graph variant of `cuteafd_ergo_router_select`: rows at or
// above `*live_rows_ptr` get ids = UINT32_MAX and weights = 0; a null pointer is
// the exact-row entry point.
int32_t cuteafd_ergo_router_select_live(float* logits,const float* bias,uint32_t* ids,
    float* weights,int32_t rows,const uint32_t* live_rows_ptr,void* stream);
// Zero-waste bucketed-graph variant of `cuteafd_router_select`: reads `*live_rows_ptr`
// on device (when non-null) and masks padded rows `row >= *live_rows_ptr` to
// `ids = UINT32_MAX`, `routing = 0.0f` before touching logits or bias.
int32_t cuteafd_router_select_live(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,int32_t sigmoid,const uint32_t* live_rows_ptr,void* stream);
// Softmax top-k (Qwen): `logits` FP32 [rows,experts] (read only; rounded to
// BF16 first when `round_bf16`), top-k by logit, weights the top-k softmax
// probabilities renormalized (rounded to BF16 when `round_bf16`) times
// `route_scale`. experts <= 512, topk <= 16.
int32_t cuteafd_router_select_softmax(const float* logits,uint32_t* ids,float* routing,int32_t rows,
    int32_t experts,int32_t topk,float route_scale,int32_t round_bf16,void* stream);
// Qwen4 MoE decode: FoldScores of [splits = 4, part_rows, experts] FP32 split-K router partials
// (summed in increasing order, rounded once to BF16) fused into cuteafd_router_select_softmax
// (round_bf16 = 1); bit-identical to the two launches.
int32_t cuteafd_router_fold_select_softmax(const float* partials,int32_t splits,int32_t part_rows,
    uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,float route_scale,void* stream);
int32_t cuteafd_router_select_softmax_live(const float* logits,uint32_t* ids,float* routing,int32_t rows,
    int32_t experts,int32_t topk,float route_scale,int32_t round_bf16,const uint32_t* live_rows_ptr,void* stream);
// Group-limited sigmoid/sqrtsoftplus bias routing (DeepSeek-V3 noaux_tc / Ling):
// `logits` FP32 [rows,experts] (rewritten in place to activated scores),
// `bias` FP32 [experts] (used for group scoring and selection only),
// `ids` U32 [rows,topk], `routing` FP32 [rows,topk].
// Partitions `experts` into `n_group` contiguous groups of `group_size = experts / n_group`
// (`1 <= rows <= 65536`, `1 <= experts <= 1024`, `1 <= topk <= 16`, `topk <= experts`,
// `1 <= n_group <= experts`, `experts % n_group == 0`, `1 <= topk_group <= n_group`,
// `n_group == 1 || group_size >= 2`, `topk <= topk_group * group_size`, finite `route_scale`).
// When `n_group > 1`, each group's score is the sum of the top-2 corrected scores
// (`score + bias`) in that group; the `topk_group` highest-scoring groups survive
// (lower group index wins exact ties), and global `topk` experts are chosen from
// surviving groups in descending corrected-score order (lower expert ID wins exact ties).
// Weights normalize uncorrected activated scores with `+ 1e-20f` times `route_scale`.
// Non-finite ordering in the grouped kernel: any non-NaN score beats NaN (including
// `-inf` > `NaN`), ties among non-NaN scores and ties among NaN scores break by lower
// index, and excluded/sentinel slots never win.
// Within the grouped kernel (`n_group > 1` or `rows > 4096`), kernel dispatch depends
// only on static geometry (`experts`, `sigmoid`), never on `rows` (strict decode/spec
// invariance). When `n_group == 1` (`topk_group == 1`) and `rows <= 4096`, both entry
// points delegate to `cuteafd_router_select{,_live}`; for finite inputs, outputs stay
// bitwise-invariant across the `4096`/`4097` boundary (matching `M=1` bit-for-bit).
int32_t cuteafd_router_select_grouped(float* logits,const float* bias,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,int32_t topk,int32_t n_group,int32_t topk_group,
    float route_scale,int32_t sigmoid,void* stream);
// Zero-waste bucketed-graph variant of `cuteafd_router_select_grouped`: reads
// `*live_rows_ptr` on device (when non-null) and masks padded rows `row >= *live_rows_ptr`
// to `ids = UINT32_MAX`, `routing = 0.0f` before touching `logits` or `bias`.
// A null `live_rows_ptr` dispatches to `cuteafd_router_select_grouped`.
int32_t cuteafd_router_select_grouped_live(float* logits,const float* bias,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,int32_t topk,int32_t n_group,int32_t topk_group,
    float route_scale,int32_t sigmoid,const uint32_t* live_rows_ptr,void* stream);
// Resolve already partitioned logical[rows,topk] through a pinned epoch map[experts].
// On the current device, preserves -1 masks and writes physical IDs in original
// route order. Any unmasked invalid/nonresident ID produces -1 and atomically
// sets bit 0 of *error. Zero before the first launch, reject results if set.
// Both outputs must be disjoint from all other operands.
int32_t cuteafd_expert_slots(const int32_t* logical, const int32_t* map,
    int32_t* physical, uint32_t* error, int32_t rows, int32_t topk,
    int32_t experts, int32_t slots, void* stream);
#ifdef __cplusplus
}
#endif
