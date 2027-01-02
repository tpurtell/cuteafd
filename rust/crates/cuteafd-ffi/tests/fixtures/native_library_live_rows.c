/* The native calls that read from the card how many rows of a bucket count. Only fixtures that ask for them have them: many
 * tests need a library without. Each runs the plain call over the rows that count. */
#include <stddef.h>
#include <stdint.h>

int cuteafd_router_select(void *logits, const void *bias, const void *tid2eid, const void *tokens, void *ids, void *routing,
    int32_t rows, int32_t experts, int32_t topk, float route_scale, int32_t sigmoid, void *stream);
int32_t cuteafd_router_select_grouped(float *logits, const float *bias, uint32_t *ids, float *routing, int32_t rows, int32_t experts,
    int32_t topk, int32_t n_group, int32_t topk_group, float route_scale, int32_t sigmoid, void *stream);
int32_t cuteafd_load_narrow_f32_bf16(const void *src, void *dst, int64_t n, int32_t sms, void *stream);
int cuteafd_cuda_embed_gather_bf16_async(const uint16_t *table, size_t vocab, size_t hidden, const uint32_t *ids, const uint32_t *index,
    size_t rows, size_t copies, const uint16_t *fallback, uint16_t *out, void *stream);

static int counted(const uint32_t *live, uint64_t rows) { return live && (uintptr_t)live % 4 == 0 && *live <= rows; }

int cuteafd_router_select_live(void *logits, const void *bias, const void *tid2eid, const void *tokens, void *ids, void *routing,
    int32_t rows, int32_t experts, int32_t topk, float route_scale, int32_t sigmoid, const uint32_t *live, void *stream) {
    if (rows <= 0 || !counted(live, (uint64_t)rows)) return 1;
    return *live ? cuteafd_router_select(logits, bias, tid2eid, tokens, ids, routing, (int32_t)*live, experts, topk, route_scale,
        sigmoid, stream) : 0;
}
int32_t cuteafd_router_select_grouped_live(float *logits, const float *bias, uint32_t *ids, float *routing, int32_t rows, int32_t experts,
    int32_t topk, int32_t n_group, int32_t topk_group, float route_scale, int32_t sigmoid, const uint32_t *live, void *stream) {
    if (rows <= 0 || !counted(live, (uint64_t)rows)) return 1;
    return *live ? cuteafd_router_select_grouped(logits, bias, ids, routing, (int32_t)*live, experts, topk, n_group, topk_group, route_scale,
        sigmoid, stream) : 0;
}
int32_t cuteafd_load_narrow_f32_bf16_live(const void *src, void *dst, uint32_t rows, uint32_t width, int32_t sms, const uint32_t *live,
    void *stream) {
    if (!counted(live, rows)) return 1;
    return *live ? cuteafd_load_narrow_f32_bf16(src, dst, (int64_t)*live * width, sms, stream) : 0;
}
int cuteafd_cuda_embed_gather_bf16_live_async(const uint16_t *table, size_t vocab, size_t hidden, const uint32_t *ids, const uint32_t *index,
    size_t rows, size_t copies, const uint16_t *fallback, uint16_t *out, const uint32_t *live, void *stream) {
    if (!counted(live, rows)) return 1;
    return *live ? cuteafd_cuda_embed_gather_bf16_async(table, vocab, hidden, ids, index, *live, copies, fallback, out, stream) : 0;
}
