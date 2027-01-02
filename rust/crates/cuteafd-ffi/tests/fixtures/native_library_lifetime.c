// CPU-only fake native DSO. Its observable destructor proves actual dlclose;
// no CUDA, device, or transport implementation is linked into this fixture.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <sys/mman.h>
#include "../../../../../native/shared/cuda/expert_pack_layout.h"
#include "cuteafd_mxfp4_layouts.h"
#include "../../../../../native/shared/include/memory_failure.h"

struct host_buffer { void *ptr; size_t bytes; uint64_t flags; };

/* Fake device memory is host memory, and a dry run "uploads", zeroes and copies
 * whole device footprints (tens of GiB per process). Writing a page only when
 * its bytes change keeps a never-written page unbacked: reading one maps the
 * kernel's shared zero page, so zeroes over zeroes and copies of zeroes cost no
 * host RAM. Results are byte-identical to memset/memmove. */
enum { FIXTURE_PAGE = 4096 };
static const uint8_t fixture_zero_page[FIXTURE_PAGE];
static size_t fixture_page_span(const void *at, size_t bytes) {
    size_t room = FIXTURE_PAGE - (size_t)((uintptr_t)at % FIXTURE_PAGE);
    return bytes < room ? bytes : room;
}
static void fixture_zero(void *dst, size_t bytes) {
    for (uint8_t *at = dst; bytes;) {
        size_t span = fixture_page_span(at, bytes);
        if (memcmp(at, fixture_zero_page, span)) memset(at, 0, span);
        at += span; bytes -= span;
    }
}
static void fixture_copy(void *dst, const void *src, size_t bytes) {
    uint8_t *to = dst;
    const uint8_t *from = src;
    if (to == from || !bytes) return;
    if (to < from + bytes && from < to + bytes) { memmove(to, from, bytes); return; }
    while (bytes) {
        size_t span = fixture_page_span(to, bytes);
        if (memcmp(to, from, span)) memcpy(to, from, span);
        to += span; from += span; bytes -= span;
    }
}
/* Device allocations from this size up are lazy anonymous mappings (zero-filled
 * by the kernel, backed only once written); smaller ones stay on the heap. */
enum { FIXTURE_LAZY_DEVICE_BYTES = 64 << 10 };
static char *event_path;
static int quiet_events;
void fixture_quiet_events(int quiet) { quiet_events = quiet; }
static int pack_status, drain_status, drain_calls, drain_after;
/* Per thread, as CUDA's current device: two GPU loader threads bind their own. */
static _Thread_local int current_device;
static int strict_device_free, free_owner = -1, free_current = -1;
static size_t device_free_mismatches;
void fixture_strict_device_free(int enabled) {
    strict_device_free = enabled;
    device_free_mismatches = 0;
    free_owner = free_current = -1;
}
size_t fixture_device_free_mismatch(int *owner, int *current) {
    *owner = free_owner;
    *current = free_current;
    return device_free_mismatches;
}
static int bind_after = -1, bind_calls, bind_status = 1;
void fixture_configure_bind_after(int after) { bind_after = after; bind_calls = 0; }
void fixture_configure_bind_status(int status) { bind_status = status; }
int fixture_bind_calls(void) { return bind_calls; }
static size_t memory_total[8], memory_used[8], graph_bytes;
static size_t memory_queries;
size_t fixture_memory_queries(void) { return memory_queries; }
static int immediate_copies;
/* Untouched, per-owner virtual extents: allocation tests never launch math. */
static int extent_only;
static int peer_abort_initialization;
void fixture_peer_abort_initialization(void) { peer_abort_initialization = 1; }
/* Opt-in CPU ordering/fault model, not a CUDA numerical implementation. */
static int peer_model, peer_immediate, peer_model_cancelled;
static void *peer_model_fault_stream;
struct peer_model_op {
    void *stream, *dst;
    const void *src;
    size_t bytes;
    uint32_t *flag, *state;
    const uint32_t *aborted;
    int kind, done;
    /* Split head model: the winners to join (kind 5), and row shapes (kinds 3 and 4). */
    const void *more[3];
    size_t rows, dst_pitch, src_pitch;
};
/* Opt-in CPU values for the kernels of a split vocabulary head, queued like the peer operations. */
static int split_head_model;
void fixture_split_head_model(void) { split_head_model = 1; }
#define PEER_MODEL_OPS 65536
static struct peer_model_op peer_model_ops[PEER_MODEL_OPS];
static size_t peer_model_count;
struct stream_event_op {
    void *stream;
    void *handle;
    int is_wait;
};
#define STREAM_EVENT_OPS 65536
static struct stream_event_op stream_event_ops[STREAM_EVENT_OPS];
static size_t stream_event_count;
int fixture_stream_event(size_t at, void **stream, void **handle, int *is_wait) {
    if (at >= stream_event_count) return 1;
    const struct stream_event_op *op = &stream_event_ops[at];
    *stream = op->stream; *handle = op->handle; *is_wait = op->is_wait;
    return 0;
}
#define PEER_MODEL_SYNCS 65536
static void *peer_model_syncs[PEER_MODEL_SYNCS];
static size_t peer_model_sync_count;
int fixture_peer_sync(size_t at, void **stream) {
    if (at >= peer_model_sync_count) return 1;
    *stream = peer_model_syncs[at];
    return 0;
}
#define DEVICE_FREE_OPS 65536
static const void *device_frees[DEVICE_FREE_OPS];
static size_t device_free_count;
int fixture_device_free(size_t at, const void **ptr) {
    if (at >= device_free_count) return 1;
    *ptr = device_frees[at];
    return 0;
}
struct router_select_op {
    int32_t device;
    void *stream;
    const void *logits;
    void *ids;
    void *routing;
    int32_t rows;
    int32_t experts;
    int32_t topk;
};
#define ROUTER_SELECT_OPS 65536
static struct router_select_op router_select_ops[ROUTER_SELECT_OPS];
static size_t router_select_count;
int fixture_router_select_op(size_t at, int32_t *device, void **stream,
    const void **logits, void **ids, void **routing,
    int32_t *rows, int32_t *experts, int32_t *topk) {
    if (at >= router_select_count) return 1;
    const struct router_select_op *op = &router_select_ops[at];
    *device = op->device; *stream = op->stream; *logits = op->logits;
    *ids = op->ids; *routing = op->routing;
    *rows = op->rows; *experts = op->experts; *topk = op->topk;
    return 0;
}
void fixture_peer_model(void) { peer_model = 1; immediate_copies = 1; }
void fixture_peer_immediate(void) { peer_model = 1; peer_immediate = 1; immediate_copies = 1; }
void fixture_peer_model_fault(void *stream) {
    peer_model_fault_stream = stream;
    peer_model_cancelled = 0;
}
static int peer_model_enqueue(struct peer_model_op op) {
    if (!peer_model || peer_model_count == PEER_MODEL_OPS) return 1;
    peer_model_ops[peer_model_count++] = op;
    return 0;
}
static int peer_model_drain(void *stream);
/* Makes room in the list for a long test. Fails if an operation has not run yet. */
int fixture_peer_model_forget(void) {
    for (size_t at = 0; at < peer_model_count; ++at) if (!peer_model_ops[at].done) return 1;
    peer_model_count = 0;
    return 0;
}
/* Opt-in schedule: this stream runs as far as it can before any other stream takes one step, so work that
 * lacks a wait really overtakes. Without it, operations run in queue order as soon as they can. */
static void *peer_model_first;
void fixture_peer_model_first(void *stream) { peer_model_first = stream; }
/* Operation `at` in queue order; each one is also one event: a push 'p', a wait 'w', a bare copy 'c'. */
int fixture_peer_operation(size_t at, void **stream, const void **dst, const void **src, size_t *bytes, const void **flag) {
    if (at >= peer_model_count) return 1;
    const struct peer_model_op *op = &peer_model_ops[at];
    *stream = op->stream; *dst = op->dst; *src = op->src; *bytes = op->bytes; *flag = op->flag;
    return 0;
}
/* Opt-in model of the device's abortable-wait timeout record (per DSO, never
 * the process's real one): an armed blocked abortable wait at a drain records
 * it, publishes its abort word and exits without advancing its receive state;
 * every later abortable wait then exits as the device's do. */
static int peer_model_timeouts;
static uint32_t peer_model_timeout_count, peer_model_timeout_expected, peer_model_timeout_observed;
static uint64_t peer_model_timeout_flag;
void fixture_peer_model_timeouts(void) { peer_model_timeouts = 1; }
int cuteafd_peer_wait_timeout(uint32_t *expected, uint32_t *observed, uint64_t *flag) {
    if (!peer_model_timeout_count) return 0;
    if (expected) *expected = peer_model_timeout_expected;
    if (observed) *observed = peer_model_timeout_observed;
    if (flag) *flag = peer_model_timeout_flag;
    return (int)peer_model_timeout_count;
}
static size_t mapped_bytes;
size_t fixture_mapped_bytes(void) { return mapped_bytes; }
void fixture_extent_only(void) { extent_only = 1; immediate_copies = 1; }
int fixture_is_extent_only(void) { return extent_only; }
static void event(char value);
void fixture_emit_event(char value) { event(value); }
static void exl3_launched(char kind, uint32_t rows, uint32_t nptrs, void *const *ptrs, void *stream);
/* Extent-only mode takes these launches and computes nothing, like its copies. Beside immediate copies the partial sum is
 * the event `p` and recorded with the EXL3 launches; its rows are the count of values. */
int cuteafd_rtx_tp2_partial_async(const float *routed, const uint16_t *shared,
    void *out, uint64_t count, uint32_t dtype, void *stream) {
    (void)dtype; (void)stream;
    if (extent_only) return 0;
    if (!immediate_copies) return 1;
    exl3_launched('p', (uint32_t)count, 3, (void *const[]){(void *)routed, (void *)shared, out}, stream);
    event('p');
    return 0;
}
int cuteafd_rtx_tp2_sum_async(const void *left, const void *right, uint16_t *out,
    uint64_t count, uint32_t dtype, void *stream) {
    (void)left; (void)right; (void)out; (void)count; (void)dtype; (void)stream; return extent_only || peer_model ? 0 : 1;
}
/* Allocation-only expert construction resolves these ABIs but never launches. */
int64_t cuteafd_l2_cache_bytes(void) { return 96 * 1024 * 1024; }
int cuteafd_peer_copy_initialize(void) { return extent_only || split_head_model ? 0 : 1; }
int cuteafd_peer_copy_async(void *dst, const void *src, uint64_t bytes, void *stream) {
    if (!split_head_model) return 1;
    return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = dst, .src = src, .bytes = bytes, .kind = 0 });
}
int cuteafd_peer_copy_rows_async(void *dst, const void *src, uint64_t bytes,
    uint64_t rows, uint64_t dst_pitch, uint64_t src_pitch, void *stream) {
    if (!split_head_model) return 1;
    return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = dst, .src = src, .bytes = bytes,
        .kind = 3, .rows = rows, .dst_pitch = dst_pitch, .src_pitch = src_pitch });
}
int cuteafd_peer_abort_initialize(void) { return extent_only || peer_abort_initialization || peer_model ? 0 : 1; }
int cuteafd_peer_push_signal(void *dst, const void *src, uint64_t bytes,
    uint32_t *flag, uint32_t *state, uint32_t blocks, void *stream) {
    (void)blocks;
    if (!peer_model) return 1;
    event('p');
    if (peer_immediate) {
        if (bytes) fixture_copy(dst, src, (size_t)bytes);
        if (!flag || !state) return 1;
        *flag = ++*state;
        return 0;
    }
    return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = dst,
        .src = src, .bytes = bytes, .flag = flag, .state = state, .kind = 1 });
}
struct peer_plane { void *dst; const void *src; uint64_t rows, row_bytes, dst_pitch, src_pitch; };
/* Every row is a queued copy of its own, and the flag follows the last one. */
int cuteafd_peer_push_planes(const struct peer_plane *planes, uint32_t count,
    uint32_t *flag, uint32_t *state, uint32_t blocks, void *stream) {
    if (!peer_model || peer_immediate) return 1;
    for (uint32_t n = 0; n < count; ++n)
        for (uint64_t row = 0; row < planes[n].rows; ++row) {
            int status = peer_model_enqueue((struct peer_model_op){ .stream = stream,
                .dst = (char *)planes[n].dst + row * planes[n].dst_pitch,
                .src = (const char *)planes[n].src + row * planes[n].src_pitch, .bytes = planes[n].row_bytes, .kind = 0 });
            if (status) return status;
        }
    return flag ? cuteafd_peer_push_signal(NULL, NULL, 0, flag, state, blocks, stream) : 0;
}
int cuteafd_peer_wait_abortable(const uint32_t *flag, uint32_t *state,
    const uint32_t *aborted, void *stream) {
    if (!peer_model) return 1;
    event('w');
    if (peer_immediate) {
        if (aborted && *aborted) return 0;
        if (!flag || !state || *flag <= *state) return 1;
        ++*state;
        return 0;
    }
    return peer_model_enqueue((struct peer_model_op){ .stream = stream,
        .flag = (uint32_t *)flag, .state = state, .aborted = aborted, .kind = 2 });
}
int cuteafd_peer_wait(const uint32_t *flag, uint32_t *state, void *stream) {
    return cuteafd_peer_wait_abortable(flag, state, NULL, stream);
}
int cuteafd_peer_abort_publish(uint32_t *aborted, void *stream) {
    if (!peer_model || stream == peer_model_fault_stream || !aborted) return 1;
    event('a');
    *aborted = 1;
    peer_model_cancelled = 1;
    return 0;
}
static int trace_stream_queries;
void fixture_trace_stream_queries(void) { trace_stream_queries = 1; }
static int queued_experts;
static int queue_expert(void **ptrs, int rows, void *stream);
static int queue_segment_expert(void **ptrs, int rows, void *stream);
void fixture_configure_queued_experts(void) { queued_experts = 1; }

void fixture_configure_immediate_copies(void) { immediate_copies = 1; }

void fixture_configure_memory(int device, size_t total, size_t used, size_t graph) {
    memory_total[device] = total;
    memory_used[device] = used;
    graph_bytes = graph;
}

struct device_info {
    int device_id, cuda_available, compute_capability_major, compute_capability_minor;
    int integrated, can_map_host_memory, unified_addressing;
    uint64_t total_memory_bytes;
    char name[128], driver_version[64], runtime_version[64];
};
/* Opt-in measured identity (SM count, architecture, driver text); defaults keep one
   synthetic SM, SM120 and no driver text, as before. */
static int identity_sms = 1, identity_major = 12, identity_minor;
static char identity_driver[64];
void fixture_configure_device_identity(int sms, int major, int minor, const char *driver) {
    identity_sms = sms; identity_major = major; identity_minor = minor;
    snprintf(identity_driver, sizeof(identity_driver), "%s", driver ? driver : "");
}
/* A synthetic device count keeps owner construction CPU-only. */
int cuteafd_sm_count(void) { return identity_sms; }
int cuteafd_cuda_device_info(int device, struct device_info *info) {
    memset(info, 0, sizeof(*info));
    info->device_id = device;
    info->cuda_available = 1;
    info->compute_capability_major = identity_major;
    info->compute_capability_minor = identity_minor;
    info->total_memory_bytes = memory_total[device];
    snprintf(info->driver_version, sizeof(info->driver_version), "%s", identity_driver);
    return 0;
}

/* Diagnostic-only CPU fixture failures: exercise the ABI status path, not GPU data. */
static int raw_device_status, raw_memory_status;
void fixture_configure_raw_query_status(int device, int memory) {
    raw_device_status = device; raw_memory_status = memory;
}
int cuteafd_cuda_get_device(int *device) {
    if (raw_device_status) return raw_device_status;
    *device = current_device;
    return 0;
}
int cuteafd_cuda_memory_info(size_t *free_bytes, size_t *total) {
    ++memory_queries;
    if (raw_memory_status) return raw_memory_status;
    *total = memory_total[current_device];
    *free_bytes = *total - memory_used[current_device];
    return 0;
}

static void event(char value) {
    if (quiet_events) return;
    FILE *file = fopen(event_path, "a");
    if (!file || fputc(value, file) == EOF || fclose(file)) abort();
}

void fixture_set_event_path(const char *path) {
    event_path = strdup(path);
    if (!event_path) abort();
}

__attribute__((destructor)) static void fixture_unloaded(void) {
    if (event_path) {
        event('U');
        free(event_path);
    }
}

int cuteafd_rdma_rc_endpoint_try_poll(void *handle, uint32_t sends,
                                    uint32_t recvs, void *out) {
    (void)handle; (void)sends; (void)recvs; (void)out;
    return 0;
}

static uint32_t expert_hidden = 0;
int cuteafd_set_expert_hidden(uint32_t hidden) { expert_hidden = hidden; return 0; }
uint32_t cuteafd_expert_hidden(void) { return expert_hidden; }
int cuteafd_cuda_enable_peer(int peer) { (void)peer; return 0; }
static int native_initializations;
int fixture_native_initializations(void) { return native_initializations; }
int cuteafd_tp2_native_initialize(void) { ++native_initializations; return 0; }
int cuteafd_peer_exchange_initialize(void) { return 0; }
/* A whole V4.1 target pass, for tests of what surrounds its kernels: the entry points of the pass that otherwise fail
 * are taken, and compute nothing. */
static int accept_v41_target;
/* Binding-only: CPU ownership fixtures never implement BF16 arithmetic. */
/* Expert reductions and the wire quantizer: bound so their owners construct; launches fail. The local reduction is
 * recorded with the EXL3 launches, and accepted beside immediate copies. */
int cuteafd_finish_local_experts_async(const float *routed, const uint16_t *shared, uint16_t *out, uint32_t rows,
    uint32_t token_sums, void *stream) {
    (void)token_sums; (void)stream;
    exl3_launched('f', rows, 3, (void *const[]){(void *)routed, (void *)shared, out}, stream);
    return immediate_copies ? 0 : 1;
}
int cuteafd_reduce_tp2_experts_async(const float *a, const float *b, uint16_t *out, uint32_t rows,
    uint32_t token_sums, void *stream) {
    (void)token_sums; (void)stream;
    exl3_launched('r', rows, 3, (void *const[]){(void *)a, (void *)b, out}, stream);
    return immediate_copies && peer_model ? 0 : 1;
}
int cuteafd_v41_expert_input_quant_initialize(void **out) { static int context; *out = &context; return 0; }
int cuteafd_v41_expert_input_quantize_async(void *context, const uint16_t *in, uint8_t *out, uint32_t rows, void *stream) {
    (void)context; (void)in; (void)out; (void)rows; (void)stream; return accept_v41_target ? 0 : 1;
}
/* Recorded with the EXL3 launches as an `a`; its rows are the count of values. */
int32_t cuteafd_add_tp2_shared_async(const uint16_t *a, const uint16_t *b, uint16_t *out, size_t count, void *stream) {
    (void)stream;
    exl3_launched('a', (uint32_t)count, 3, (void *const[]){(void *)a, (void *)b, out}, stream);
    return extent_only || peer_model ? 0 : 1;
}

/* Compact-reply reductions: bound so link construction resolves them. Extent-only
   mode accepts launches without computing anything (like its copies); otherwise
   they fail rather than simulate math. */
int32_t cuteafd_compact_routes_bf16_async(const float *routes, uint16_t *out, uint32_t rows, void *stream) {
    (void)routes; (void)out; (void)rows; (void)stream; return extent_only ? 0 : 1;
}
int32_t cuteafd_reduce_compact_bf16_async(const uint16_t *const *planes, const uint16_t *shared, uint16_t *out,
        uint32_t rows, void *stream) {
    (void)planes; (void)shared; (void)out; (void)rows; (void)stream; return extent_only ? 0 : 1;
}
int32_t cuteafd_reduce_compact_bf16_eight_planes_async(const uint16_t *const *planes, const uint16_t *shared,
        uint16_t *out, uint32_t rows, uint32_t ranks, void *stream) {
    (void)planes; (void)shared; (void)out; (void)rows; (void)stream;
    return extent_only && ranks >= 1 && ranks <= 8 ? 0 : 1;
}
/* The drafter's copy of a target state, on the same terms, with the checks of the real kernel. */
int32_t cuteafd_glm_dflash_tap(const void *src, void *dst, int32_t rows, int32_t width, int32_t stride, int32_t offset,
        void *stream) {
    (void)src; (void)dst; (void)stream;
    return extent_only && rows >= 1 && width % 8 == 0 && stride % 8 == 0 && offset % 8 == 0 && offset + width <= stride ? 0 : 1;
}

/* Binding-only fold stubs must fail rather than simulate successful math unless
   a dispatch-ordering test opts into recording the F32 addition event. */
static int f32_add_event;
void fixture_enable_f32_add_event(void) { f32_add_event = 1; }
int32_t cuteafd_cuda_residual_add_f32_async(const float *a, const float *b, float *out, size_t count, void *stream) {
    (void)stream;
    if (!f32_add_event) return 1;
    if (!a || !b || !out || count == 0) return 1;
    event('+');
    return 0;
}

/* Metadata-only scratch sizing for drafter ownership tests; no attention math. */
uint64_t cuteafd_block_dspark_attention_workspace(int32_t sequences, int32_t heads,
        int32_t kv_heads, int32_t block, int32_t max_keys, int32_t dim) {
    if (sequences < 1 || kv_heads < 1 || heads < kv_heads || heads % kv_heads ||
        block < 1 || max_keys < block || (dim != 64 && dim != 128)) return 0;
    uint64_t slices = ((uint64_t)(heads / kv_heads) * block + 31) / 32;
    uint64_t base = kv_heads * slices;
    uint64_t partitions = (max_keys + 31) / 32;
    uint64_t limit = (2 + base - 1) / base; /* fixture SM count is one */
    if (partitions > limit) partitions = limit;
    uint64_t rows = slices * partitions * 32;
    uint64_t keys = max_keys < 1040 ? max_keys : 1040;
    uint64_t scalar_rows = ((keys + 127) / 128) * (dim == 64 ? 32 : 16);
    if (rows < scalar_rows) rows = scalar_rows;
    return (uint64_t)sequences * kv_heads * rows * (dim + 2) * 4;
}
uint64_t cuteafd_glmf_dspark_markov_workspace(int32_t sequences, int32_t block) {
    return sequences > 0 && block > 0 ? (uint64_t)sequences * 296 * 8 + (uint64_t)sequences * block * 4 : 0;
}

/* Head fixture records the scratch selected by the real Rust handle binding. */
/* Optional raw failure for diagnostic wrapper tests; default fixture unchanged. */
static int vocabulary_create_calls, vocabulary_create_status;
int fixture_vocabulary_create_calls(void) { return vocabulary_create_calls; }
void fixture_configure_vocabulary_create_status(int status) { vocabulary_create_status = status; }
struct fixture_head { void *workspace; int width, rows, vocab; };
int cuteafd_vocabulary_head_create_vocab(void *workspace, uint64_t bytes,
        int width, int rows, int vocab, int mode, void **out) {
    (void)mode;
    ++vocabulary_create_calls;
    if (vocabulary_create_status) { *out = NULL; return vocabulary_create_status; }
    if (!workspace || bytes < (4u << 20) || width <= 0 || rows <= 0 || vocab <= 0) return 1;
    struct fixture_head *head = malloc(sizeof(*head));
    if (!head) return 1;
    *head = (struct fixture_head){workspace, width, rows, vocab};
    *out = head;
    return 0;
}
int cuteafd_vocabulary_head_create(void *workspace, uint64_t bytes,
        int width, int rows, int mode, void **out) {
    return cuteafd_vocabulary_head_create_vocab(workspace, bytes, width, rows, 4096, mode, out);
}
int cuteafd_vocabulary_head_launch_width(void *opaque, const uint16_t *input,
        const uint16_t *weight, float *output, int rows, void *stream) {
    (void)weight; (void)stream;
    struct fixture_head *head = opaque;
    if (!head || rows <= 0 || rows > head->rows) return 1;
    /* Identity marker proves both the input and per-handle scratch window. */
    ((uint16_t *)head->workspace)[0] = input[0];
    output[0] = (float)input[0];
    return 0;
}
/* The tensor-core head of a BF16 weight: the same operands and the same marker. */
int cuteafd_vocabulary_head_launch_tensor_op(void *head, const uint16_t *input,
        const uint16_t *weight, float *output, int rows, void *stream) {
    return cuteafd_vocabulary_head_launch_width(head, input, weight, output, rows, stream);
}
int cuteafd_v41_vocabulary_head_create(void *workspace, uint64_t bytes, int mode, void **out) {
    return cuteafd_vocabulary_head_create_vocab(workspace, bytes, 5120, 128, 129280, mode, out);
}
int cuteafd_v41_vocabulary_shard_create(void *workspace, uint64_t bytes, int vocab, int mode, void **out) {
    return cuteafd_vocabulary_head_create_vocab(workspace, bytes, 5120, 128, vocab, mode, out);
}
int cuteafd_v41_vocabulary_head_launch(void *head, const uint16_t *input,
        const uint16_t *weight, float *output, int rows, void *stream) {
    return cuteafd_vocabulary_head_launch_width(head, input, weight, output, rows, stream);
}
int cuteafd_v41_markov_create(void *workspace, uint64_t bytes, void **out) {
    return cuteafd_vocabulary_head_create_vocab(workspace, bytes, 256, 64, 129280, 0, out);
}
int cuteafd_v41_markov_launch(void *head, const uint16_t *input,
        const uint16_t *weight, float *output, int rows, void *stream) {
    return cuteafd_vocabulary_head_launch_width(head, input, weight, output, rows, stream);
}
int cuteafd_v41_markov_destroy(void *head) { free(head); return 0; }


/* Static native expert ABI: CPU slot-ownership tests allocate real fake-device
 * buffers but never launch expert math. Each loaded module caches these words. */
static uint32_t fp8_words[20];
static uint64_t fp8_scratch[8];
static int fp8_segments, fp8_segment_replies = 1;
static uint32_t last_fp8_launch_capacity;
static int32_t last_fp8_launch_rows;
static uintptr_t last_fp8_launch_pointers[11];
void fixture_configure_fp8_segments(void) { fp8_segments = 1; }
/* MXFP8 packages: row-addressed programs without a segmented reply producer. */
void fixture_configure_fp8_segment_replies(int enabled) { fp8_segment_replies = enabled; }
void fixture_configure_fp8(const uint32_t *words, const uint64_t *scratch) {
    memcpy(fp8_words, words, sizeof(fp8_words));
    memcpy(fp8_scratch, scratch, sizeof(fp8_scratch));
}
void fixture_last_fp8_launch(uint32_t *capacity, int32_t *rows) {
    if (capacity) *capacity = last_fp8_launch_capacity;
    if (rows) *rows = last_fp8_launch_rows;
}
void fixture_last_fp8_launch_pointers(uintptr_t *pointers) {
    if (pointers) memcpy(pointers, last_fp8_launch_pointers, sizeof(last_fp8_launch_pointers));
}
int cuteafd_fp8moe_info(uint32_t *words, uint32_t count) {
    if (count != 20) return 1;
    memcpy(words, fp8_words, sizeof(fp8_words)); return 0;
}
int cuteafd_fp8moe_scratch_bytes(uint32_t capacity, uint64_t *bytes) {
    for (uint32_t i = 0; i < fp8_words[9]; ++i) {
        if (fp8_words[10 + i] == capacity) { *bytes = fp8_scratch[i]; return 0; }
    }
    return 1;
}
/* Which capacity computes differently (0: none); every other one states the same recipe. */
static uint32_t fp8_odd_recipe = 0;
void fixture_configure_fp8_odd_recipe(uint32_t capacity) { fp8_odd_recipe = capacity; }
int cuteafd_fp8moe_decode_recipe(uint32_t capacity, const char **recipe) {
    uint64_t ignored;
    if (capacity > 128 || cuteafd_fp8moe_scratch_bytes(capacity, &ignored)) return 1;
    *recipe = capacity == fp8_odd_recipe ? "{\"down\":2}" : "{\"down\":1}";
    return 0;
}
int cuteafd_fp8moe_create(void **out) { *out = malloc(1); return *out ? 0 : 1; }
int cuteafd_fp8moe_launch(void *ctx, uint32_t capacity, void **ptrs, int rows, void *stream) {
    (void)ctx;
    last_fp8_launch_capacity = capacity;
    last_fp8_launch_rows = (int32_t)rows;
    for (size_t i = 0; i < 11; ++i) last_fp8_launch_pointers[i] = ptrs ? (uintptr_t)ptrs[i] : 0;
    if (queued_experts) return queue_expert(ptrs, rows, stream);
    return 1; /* Ordinary lifetime tests never launch expert math. */
}
int cuteafd_fp8moe_segment_info(uint32_t form, uint32_t *maximum, uint32_t *minimum, uint32_t *act) {
    if (form > 2) return 1;
    *maximum = fp8_segments ? 8192 : 0;
    *minimum = fp8_segments ? 769 : 0;
    *act = fp8_segments ? 2 * fp8_words[2] : 0; return 0;
}
int cuteafd_fp8moe_segment_scratch_bytes(uint32_t rows, uint64_t *bytes) {
    if (!fp8_segments || !rows || rows > 8192) return 1;
    uint64_t pairs = (uint64_t)rows * fp8_words[4], bound = 8192ull * fp8_words[4];
    uint64_t experts = fp8_words[3];
    uint64_t tiles = (pairs + 127) / 128 + (pairs < experts ? pairs : experts);
    uint64_t max_tiles = (bound + 127) / 128 + (bound < experts ? bound : experts);
    uint64_t regions[] = {4 * (4 + 3 * experts + max_tiles), 4 * pairs, 4 * pairs,
        tiles * 128 * 2 * fp8_words[2], pairs * fp8_words[1] * 2};
    *bytes = 0;
    for (size_t i = 0; i < 5; ++i) *bytes += (regions[i] + 1023) / 1024 * 1024;
    return 0;
}
int cuteafd_fp8moe_launch_segments(void *ctx, void **ptrs, int rows, void *stream) {
    (void)ctx;
    last_fp8_launch_capacity = 8192;
    last_fp8_launch_rows = (int32_t)rows;
    for (size_t i = 0; i < 11; ++i) last_fp8_launch_pointers[i] = ptrs ? (uintptr_t)ptrs[i] : 0;
    return queued_experts && fp8_segments ? queue_segment_expert(ptrs, rows, stream) : 1;
}
void cuteafd_fp8moe_destroy(void *ctx) { free(ctx); }

/* Dispatch-only fused-reply stand-ins: verify core/epilogue ordering and the
 * shared scratch views, not CUDA numerics (those have separate device gates). */
int cuteafd_fp8moe_reply_layout(uint32_t capacity, uint32_t form, uint32_t rows,
        uint32_t segmented, uint64_t *out, uint32_t count) {
    (void)form;
    if (!rows || rows > capacity || count != 4 || (segmented && !fp8_segment_replies)) return 1;
    out[0] = 1; out[1] = 0;
    out[2] = ((uint64_t)rows * fp8_words[4] * 4 + 1023) / 1024 * 1024;
    out[3] = (uint64_t)rows * fp8_words[4] * fp8_words[1] * 2;
    return 0;
}
static int reply_core(void **ptrs, int rows, int segmented) {
    uint64_t layout[4];
    if (rows < 1 || cuteafd_fp8moe_reply_layout((uint32_t)rows, 0,
            (uint32_t)rows, (uint32_t)segmented, layout, 4)) return 1;
    *(uint32_t *)((char *)ptrs[10] + layout[2]) = 0x1166;
    event(segmented ? 's' : 'c');
    return 0;
}
int cuteafd_fp8moe_launch_core(void *ctx, uint32_t capacity, void **ptrs, int rows, void *stream) {
    (void)ctx; (void)capacity; (void)stream;
    return reply_core(ptrs, rows, 0);
}
int cuteafd_fp8moe_launch_segments_core(void *ctx, void **ptrs, int rows, void *stream) {
    (void)ctx; (void)stream;
    return reply_core(ptrs, rows, 1);
}

/* Mirrors the native ABI: every allocation names a kind (1..12) and an owner,
 * and the attempted tag is retained (owner copied) for failure reports. */
static __thread uint32_t attempted_kind;
static __thread char *attempted_owner;
static int valid_tag(uint32_t kind, const char *owner) {
    if (!(kind >= 1 && kind <= 12 && owner && owner[0])) return 0;
    attempted_kind = kind;
    free(attempted_owner);
    attempted_owner = strdup(owner);
    return attempted_owner != NULL;
}
int fixture_attempt_tag(uint32_t kind, const char *owner) { return valid_tag(kind, owner); }
int32_t cuteafd_tag_check(uint32_t kind, const char *owner) { return valid_tag(kind, owner); }
static cuteafd_memory_failure_callback_t memory_failure_callback;
void cuteafd_set_memory_failure_callback(cuteafd_memory_failure_callback_t callback) {
    memory_failure_callback = callback;
}
void cuteafd_memory_failure(const cuteafd_memory_failure_t *failure) {
    if (memory_failure_callback) memory_failure_callback(failure);
}
static cuteafd_memory_event_callback_t memory_event_callback;
void cuteafd_set_memory_event_callback_v4(cuteafd_memory_event_callback_t callback) {
    memory_event_callback = callback;
}
void cuteafd_memory_event(int32_t space, uintptr_t ptr, size_t bytes, int32_t released,
        const char *file, int32_t line, uint32_t kind, const char *owner) {
    if (memory_event_callback)
        memory_event_callback(space, ptr, bytes, released, file, line, kind, owner);
}
static void (*on_free_hook)(uintptr_t addr, void *ctx);
static void *on_free_hook_ctx;
static int device_free_fail_once, host_free_fail_once;
void fixture_configure_free_hooks(int fail_device_once, int fail_host_once,
        void (*hook)(uintptr_t, void *), void *ctx) {
    device_free_fail_once = fail_device_once;
    host_free_fail_once = fail_host_once;
    on_free_hook = hook;
    on_free_hook_ctx = ctx;
}
const char *fixture_failure_file(void) { return __FILE__; }
void fixture_emit_memory_failure(void) {
    const cuteafd_memory_failure_t failure = {
        "fixture-allocator", "cuda", __FILE__, __LINE__, 2, 4096, 1, 0};
    if (memory_failure_callback) memory_failure_callback(&failure);
}
static _Atomic int *tag_call_entered, *tag_call_release;
void fixture_tag_call_gate(_Atomic int *entered, _Atomic int *release) {
    tag_call_entered = entered;
    tag_call_release = release;
}
/* Native returns 2 (CUTEAFD_STATUS_BUFFER_TOO_SMALL) with the required size. */
int cuteafd_last_allocation_tag(uint32_t *kind, char *owner, size_t owner_bytes, size_t *required) {
    if (tag_call_entered) {
        atomic_store_explicit(tag_call_entered, 1, memory_order_release);
        while (!atomic_load_explicit(tag_call_release, memory_order_acquire)) {
            const struct timespec pause = {0, 1000000};
            nanosleep(&pause, NULL);
        }
    }
    if (!kind || !required || (!owner && owner_bytes)) return 1;
    const char *value = attempted_owner ? attempted_owner : "";
    *kind = attempted_kind;
    *required = strlen(value) + 1;
    if (*required > owner_bytes) return 2;
    memcpy(owner, value, *required);
    return 0;
}

int cuteafd_alloc_host_buffer(size_t bytes, struct host_buffer *out, uint32_t kind, const char *owner) {
    if (!valid_tag(kind, owner)) return 1;
    out->ptr = malloc(bytes);
    if (!out->ptr) return 1;
    out->bytes = bytes;
    out->flags = 1 | 4;
    event('A');
    return 0;
}

int cuteafd_free_host_buffer(struct host_buffer *buffer) {
    event('F');
    if (host_free_fail_once > 0) {
        --host_free_fail_once;
        return 6;
    }
    uintptr_t freed = (uintptr_t)buffer->ptr;
    free(buffer->ptr);
    memset(buffer, 0, sizeof(*buffer));
    if (on_free_hook && freed != 0) on_free_hook(freed, on_free_hook_ctx);
    return 0;
}

struct device_buffer { void *ptr; size_t bytes; int device_id; uint64_t flags; };

int cuteafd_cuda_host_buffer_device_alias(struct host_buffer host, struct device_buffer *out) {
    if (!host.ptr || !host.bytes || !out) return 1;
    *out = (struct device_buffer){ .ptr = host.ptr, .bytes = host.bytes,
        .device_id = current_device, .flags = 4 /* CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST */ };
    return 0;
}

void fixture_configure_pack(int pack, int drain) {
    pack_status = pack;
    drain_status = drain;
    drain_calls = 0;
    drain_after = 0;
}

void fixture_configure_drain_after(int after) { drain_after = after; }

int cuteafd_cuda_dmabuf_allocation_granularity(size_t *out) {
    *out = 2 * 1024 * 1024;
    return 0;
}

static _Alignas(256) unsigned char reused_device_storage[256];
static int reuse_device_storage, reused_device_live;
void fixture_reuse_device_storage(void) { reuse_device_storage = 1; }
static uint64_t device_flags = 1;
void fixture_configure_device_flags(uint64_t flags) { device_flags = flags; }
static int force_unaligned_2m;
void fixture_force_unaligned_2m(int enabled) { force_unaligned_2m = enabled; }
static void *fixture_mmap_aligned_2m(size_t bytes) {
    const size_t align = (size_t)2 << 20;
    if (bytes > SIZE_MAX - align) return MAP_FAILED;
    void *raw = mmap(NULL, bytes + align, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return MAP_FAILED;
    uintptr_t base = (uintptr_t)raw;
    uintptr_t aligned = (base + align - 1) & ~(align - 1);
    size_t prefix = (size_t)(aligned - base);
    size_t suffix = align - prefix;
    if (prefix > 0) munmap(raw, prefix);
    if (suffix > 0) munmap((void *)(aligned + bytes), suffix);
    return (void *)aligned;
}
struct device_allocation {
    void *ptr;
    void *backing_ptr;
    size_t bytes;
    int kind; /* 0: heap, 1: mapped extent, 2: reusable static storage, 3: lazy mapping, 4: forced-unaligned mmap */
    int device;
    struct device_allocation *next;
};
static struct device_allocation *device_allocations;
/* The bytes of all live allocations on `device`. */
size_t fixture_device_bytes(int device) {
    size_t bytes = 0;
    for (struct device_allocation *record = device_allocations; record; record = record->next)
        if (record->device == device) bytes += record->bytes;
    return bytes;
}

/* The device whose live allocation holds `ptr`, and the bytes from `ptr` to its end; -1 outside every allocation. */
int fixture_device_extent(const void *ptr, size_t *bytes) {
    for (struct device_allocation *record = device_allocations; record; record = record->next) {
        uintptr_t at = (uintptr_t)ptr, base = (uintptr_t)record->ptr;
        if (at < base || at - base >= record->bytes) continue;
        *bytes = record->bytes - (at - base);
        return record->device;
    }
    return -1;
}

int cuteafd_alloc_device_buffer(size_t bytes, struct device_buffer *out, uint32_t kind, const char *owner) {
    if (!valid_tag(kind, owner)) return 1;
    int lazy = bytes >= FIXTURE_LAZY_DEVICE_BYTES;
    int exact_2m = bytes > 0 && (bytes % ((size_t)2 << 20)) == 0;
    void *backing_ptr = NULL;
    size_t record_bytes = bytes;
    int backing = 0;
    if (reuse_device_storage) {
        if (reused_device_live || bytes > sizeof(reused_device_storage)) return 1;
        out->ptr = reused_device_storage;
        reused_device_live = 1;
        memset(out->ptr, 0, bytes);
        backing = 2;
    } else if (exact_2m && force_unaligned_2m) {
        size_t span = bytes + 65536;
        void *raw = mmap(NULL, span, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) return 1;
        /* Shift by 256 B so ptr % 65_536 != 0 on both 4 KiB and 64 KiB page hosts. */
        out->ptr = (unsigned char *)raw + 256;
        backing_ptr = raw;
        record_bytes = span;
        backing = 4;
    } else if (extent_only) {
        out->ptr = exact_2m ? fixture_mmap_aligned_2m(bytes)
            : mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (out->ptr == MAP_FAILED) return 1;
        mapped_bytes += bytes;
        backing = 1;
    } else if (lazy) {
        /* Already zero (operand digests must not read unspecified padding). */
        out->ptr = exact_2m ? fixture_mmap_aligned_2m(bytes)
            : mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (out->ptr == MAP_FAILED) return 1;
        backing = 3;
    } else {
        if (posix_memalign(&out->ptr, 256, bytes)) return 1;
        /* Operand digests must not read unspecified padding. */
        memset(out->ptr, 0, bytes);
        backing = 0;
    }
    out->bytes = bytes;
    out->device_id = current_device;
    struct device_allocation *record = malloc(sizeof(*record));
    if (!record) {
        if (backing == 2) reused_device_live = 0;
        else if (backing == 1) { munmap(out->ptr, bytes); mapped_bytes -= bytes; }
        else if (backing == 3) munmap(out->ptr, bytes);
        else if (backing == 4) munmap(backing_ptr, record_bytes);
        else free(out->ptr);
        return 1;
    }
    *record = (struct device_allocation){out->ptr, backing_ptr, record_bytes, backing, current_device, device_allocations};
    device_allocations = record;
    out->flags = device_flags;
    memory_used[current_device] += bytes;
    event('D');
    return 0;
}

enum { FIXTURE_CARVEOUT_FLAG = 8 };
struct carveout_allocation {
    void *ptr;
    size_t range_bytes;
    size_t carveout_bytes;
    size_t tail_bytes;
    int device_id;
    struct carveout_allocation *next;
};
static struct carveout_allocation *carveout_allocations;
static int carveout_alloc_status, carveout_free_fail_once, carveout_bad_tail;
static size_t carveout_last_range, carveout_last_carveout, carveout_last_tail,
    carveout_last_freed, carveout_live_count;

void fixture_configure_carveout(int alloc_status, int free_fail_once, int bad_tail) {
    carveout_alloc_status = alloc_status;
    carveout_free_fail_once = free_fail_once;
    carveout_bad_tail = bad_tail;
}

void fixture_carveout_stats(size_t *last_range, size_t *last_carveout, size_t *last_tail,
    size_t *last_freed, size_t *live_count) {
    if (last_range) *last_range = carveout_last_range;
    if (last_carveout) *last_carveout = carveout_last_carveout;
    if (last_tail) *last_tail = carveout_last_tail;
    if (last_freed) *last_freed = carveout_last_freed;
    if (live_count) *live_count = carveout_live_count;
}

int cuteafd_alloc_carveout_device_buffer(size_t bytes, const int *fds, const size_t *fd_bytes,
    size_t fd_count, struct device_buffer *out, size_t *out_tail_bytes, uint32_t kind, const char *owner) {
    if (!valid_tag(kind, owner)) return 1;
    const size_t slice = (size_t)2 << 20;
    if (!out || !out_tail_bytes || (fd_count > 0 && (!fds || !fd_bytes))) return 1;
    if (bytes == 0 || bytes % slice != 0 || fd_count == 0) return 1;
    if (carveout_alloc_status) return carveout_alloc_status;
    size_t carveout = 0;
    for (size_t i = 0; i < fd_count; ++i) {
        if (fds[i] < 0 || fd_bytes[i] == 0 || fd_bytes[i] % slice != 0 || fd_bytes[i] > bytes - carveout) {
            return 1;
        }
        carveout += fd_bytes[i];
    }
    const size_t tail = bytes - carveout;
    void *ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED) return 3;
    struct carveout_allocation *record = malloc(sizeof(*record));
    if (!record) {
        munmap(ptr, bytes);
        return 3;
    }
    *record = (struct carveout_allocation){ptr, bytes, carveout, tail, current_device, carveout_allocations};
    carveout_allocations = record;
    ++carveout_live_count;
    out->ptr = ptr;
    out->bytes = bytes;
    out->device_id = current_device;
    out->flags = FIXTURE_CARVEOUT_FLAG;
    *out_tail_bytes = carveout_bad_tail ? tail + slice : tail;
    carveout_last_range = bytes;
    carveout_last_carveout = carveout;
    carveout_last_tail = tail;
    memory_used[current_device] += tail;
    event('C');
    return 0;
}

int cuteafd_free_device_buffer(struct device_buffer *buffer) {
    if (!buffer) return 1;
    if (strict_device_free && buffer->ptr && buffer->device_id != current_device) {
        ++device_free_mismatches;
        free_owner = buffer->device_id;
        free_current = current_device;
        return 1;
    }
    if (buffer->ptr && (buffer->flags & FIXTURE_CARVEOUT_FLAG)) {
        if (carveout_free_fail_once > 0) {
            --carveout_free_fail_once;
            return 6;
        }
        struct carveout_allocation **slot = &carveout_allocations;
        while (*slot && (*slot)->ptr != buffer->ptr) slot = &(*slot)->next;
        if (!*slot) return 1;
        struct carveout_allocation *record = *slot;
        uintptr_t freed = (uintptr_t)record->ptr;
        if (munmap(record->ptr, record->range_bytes)) return 6;
        carveout_last_freed = record->range_bytes;
        memory_used[record->device_id] -= record->tail_bytes;
        *slot = record->next;
        --carveout_live_count;
        free(record);
        event('c');
        memset(buffer, 0, sizeof(*buffer));
        if (on_free_hook && freed != 0) on_free_hook(freed, on_free_hook_ctx);
        return 0;
    }
    if (device_free_fail_once > 0) {
        --device_free_fail_once;
        return 6;
    }
    if (device_free_count < DEVICE_FREE_OPS) {
        device_frees[device_free_count++] = buffer->ptr;
    }
    event('d');
    uintptr_t freed = (uintptr_t)buffer->ptr;
    struct device_allocation **slot = &device_allocations;
    while (*slot && (*slot)->ptr != buffer->ptr) slot = &(*slot)->next;
    if (*slot) {
        struct device_allocation *record = *slot;
        if (record->kind == 2) reused_device_live = 0;
        else if (record->kind == 1) {
            if (munmap(buffer->ptr, buffer->bytes)) return 1;
            mapped_bytes -= buffer->bytes;
        } else if (record->kind == 3) {
            if (munmap(record->ptr, record->bytes)) return 1;
        } else if (record->kind == 4) {
            if (munmap(record->backing_ptr, record->bytes)) return 1;
        } else free(buffer->ptr);
        memory_used[buffer->device_id] -= buffer->bytes;
        *slot = record->next;
        free(record);
    } else { free(buffer->ptr); } /* Managed fixture allocations are not device charged. */
    memset(buffer, 0, sizeof(*buffer));
    if (on_free_hook && freed != 0) on_free_hook(freed, on_free_hook_ctx);
    return 0;
}

int cuteafd_alloc_managed_device_buffer(size_t bytes, struct device_buffer *out, uint32_t kind, const char *owner) {
    if (!valid_tag(kind, owner)) return 1;
    // Host-resident managed pages deliberately do not reduce physical free.
    out->ptr = malloc(bytes);
    if (!out->ptr) return 1;
    out->bytes = bytes;
    out->device_id = current_device;
    out->flags = 2;
    event('D');
    return 0;
}

/* Opt-in through HC or V4.1 compressor initialization. Only those regressions
 * model capture: recorded operations/copies do not execute, including rejected
 * records. */
static int hc_fixture, compressor_fixture, hc_recording;
static void *hc_capture_stream;
static int hc_is_recording(void *stream) {
    return (hc_fixture || compressor_fixture) && hc_recording && hc_capture_stream == stream;
}
/* 10 too small, 11 unknown topology, 12 an ordinary begin and upload failure. Out of memory:
 * 13 at begin, 14 in the first recorded operation (a raw CUDA code), 15 when the source is
 * instantiated or uploaded, 16 at the end with the stream still recording. Any other nonzero
 * value is the status of the end. */
static int capture_status;
/* From here on a capture is also the events '[' and ']' around what it records, and a graph launch is '!'. */
static int trace_graphs;
void fixture_trace_graphs(void) { trace_graphs = 1; }
/* Which graph, counted in capture order from 1, each '!' launched. */
static int graphs_captured, graph_launches[8192];
static size_t graph_launch_count;
int fixture_graph_launch(size_t at) { return at < graph_launch_count ? graph_launches[at] : 0; }
void fixture_configure_capture(int status) { capture_status = status; }
/* Operations that ran, so that a test can tell running once from twice. */
static int ran_operations;
int fixture_ran_operations(void) { return ran_operations; }
#define RECORD_OR_RUN(stream) do { \
    if (hc_is_recording(stream)) return capture_status == 14 ? 2 : 0; \
    ++ran_operations; \
} while (0)
/* Node count a successful topology capture reports (owners that keep only
 * graphs of two or more nodes need 2 to replay). */
static size_t capture_nodes = 1;
void fixture_configure_capture_nodes(size_t nodes) { capture_nodes = nodes; }
struct graph_exec { int id; int device; size_t bytes; int invalid; int uploaded; void *uploaded_stream; };
int cuteafd_cuda_graph_end_capture(void *stream, void **out) {
    if (hc_is_recording(stream)) hc_recording = 0;
    if (capture_status == 15) return 4;
    if (capture_status) return capture_status;
    struct graph_exec *graph = malloc(sizeof(*graph));
    if (!graph) return 1;
    graph->id = ++graphs_captured;
    graph->device = current_device;
    graph->invalid = 0;
    graph->uploaded = 0;
    graph->uploaded_stream = NULL;
    graph->bytes = graph_bytes;
    memory_used[current_device] += graph_bytes;
    *out = graph;
    event('G');
    return 0;
}
int cuteafd_cuda_graph_end_capture_for_test(void *stream, void **out) {
    return cuteafd_cuda_graph_end_capture(stream, out);
}
int cuteafd_cuda_graph_end_capture_topology(void *stream, void **out,
                                           size_t *nodes, size_t *width, int *spans_devices) {
    *out = NULL;
    *nodes = *width = 0;
    *spans_devices = 0;
    if (capture_status == 10) { *nodes = 2; return capture_status; }
    int status = cuteafd_cuda_graph_end_capture(stream, out);
    if (status) return status;
    *nodes = capture_nodes;
    *width = 1;
    return 0;
}
struct fixture_graph_source { int device; };
int cuteafd_cuda_graph_capture_source(void *stream, void **out, size_t *nodes,
    size_t *width, int *spans, const uint64_t **signature, size_t *words) {
    *out = NULL; *nodes = *width = *words = 0; *spans = 0; *signature = NULL;
    if (capture_status == 16) return 4;
    if (hc_is_recording(stream)) hc_recording = 0;
    if (capture_status == 10) { *nodes = 2; return capture_status; }
    if (capture_status && (capture_status < 11 || capture_status == 12 || capture_status > 15)) return capture_status;
    if (trace_graphs) event(']');
    struct fixture_graph_source *source = malloc(sizeof(*source));
    if (!source) return 1;
    source->device = current_device;
    static const uint64_t shape[] = {3, 0, 1, 0, 1, 0, 1, 0};
    *signature = shape; *words = sizeof(shape) / sizeof(shape[0]);
    *nodes = capture_nodes; *width = capture_status == 11 ? 0 : 1; *out = source;
    return 0;
}
int cuteafd_cuda_graph_source_instantiate(void *source, void *stream, void **exec) {
    if (!source) return 1;
    int status = cuteafd_cuda_graph_end_capture(stream, exec);
    if (!status) {
        struct graph_exec *graph = *exec;
        graph->uploaded = 1;
        graph->uploaded_stream = stream;
        event('u');
    }
    return status;
}
int cuteafd_cuda_graph_source_update(void *source, void *exec, int *status, int *result) {
    if (!source || !exec) return 1;
    struct graph_exec *graph = exec;
    graph->uploaded = 0;
    graph->uploaded_stream = NULL;
    *status = 0; *result = 0; event('U'); return 0;
}
int cuteafd_cuda_graph_source_transfer(void *source, void *donor, void **out) {
    if (!source || !donor) return 1;
    struct graph_exec *old = donor;
    if (old->invalid) return 1;
    struct graph_exec *next = malloc(sizeof(*next));
    if (!next) return 1;
    *next = *old;
    next->uploaded = 0;
    next->uploaded_stream = NULL;
    old->invalid = 1;
    *out = next;
    return 0;
}
int cuteafd_cuda_graph_upload(void *handle, void *stream) {
    struct graph_exec *graph = handle;
    if (!graph || graph->invalid || graph->device != current_device) return 1;
    if (capture_status == 12) return 1;
    if (capture_status == 15) return 4;
    if (graph->uploaded && graph->uploaded_stream == stream) return 0;
    graph->uploaded = 1;
    graph->uploaded_stream = stream;
    event('u');
    return 0;
}
int cuteafd_cuda_graph_exec_invalidate(void *donor) {
    struct graph_exec *graph = donor;
    if (!graph || graph->invalid) return 0;
    memory_used[graph->device] -= graph->bytes;
    graph->invalid = 1;
    return 0;
}
int cuteafd_cuda_graph_source_destroy(void *source) { free(source); return 0; }
int cuteafd_cuda_graph_launch(void *handle, void *stream) {
    (void)stream;
    struct graph_exec *graph = handle;
    if (!graph || graph->invalid || graph->device != current_device) return 1;
    event('L');
    if (trace_graphs) {
        if (graph_launch_count == sizeof(graph_launches) / sizeof(*graph_launches)) return 1;
        graph_launches[graph_launch_count++] = graph->id;
        event('!');
    }
    return 0;
}
int cuteafd_cuda_graph_exec_destroy(void *handle) {
    struct graph_exec *graph = handle;
    if (!graph->invalid) memory_used[graph->device] -= graph->bytes;
    free(graph);
    event('g');
    return 0;
}

int fixture_fp8_w8a16_pack(const void *source, void *packed, void *scale,
                           int n, int k, int rule);
int cuteafd_fp8_w8a16_pack(const void *source, void *packed, void *scale,
                         int n, int k, int rule, void *stream) {
    (void)stream;
    event('P');
    if (pack_status || !immediate_copies || extent_only) return pack_status;
    return fixture_fp8_w8a16_pack(source, packed, scale, n, k, rule);
}

int fixture_packed_head_pack(const void *source, void *const *planes,
                             int64_t capacity, int n, int k, void *status);
int cuteafd_packed_head_pack(const void *source, void *const *planes,
                             int64_t capacity, int n, int k, void *status, void *stream) {
    (void)stream;
    event('P');
    if (pack_status || !immediate_copies || extent_only) return pack_status;
    return fixture_packed_head_pack(source, planes, capacity, n, k, status);
}

struct upload { void *dst; const void *src; size_t bytes; void *stream; };
struct upload_event { struct upload *copies; size_t count, fence; void *stream; int held_device; };
static pthread_mutex_t upload_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t upload_ready = PTHREAD_COND_INITIALIZER;
static _Atomic size_t next_stream;
static void *blocked_stream;
static int block_first_stream;
static int held_device_events[8];
static size_t held_event_sync_waiting[8];
static size_t held_event_sync_total[8];
void fixture_block_first_stream(int block) {
    pthread_mutex_lock(&upload_mutex);
    block_first_stream = block;
    pthread_cond_broadcast(&upload_ready);
    pthread_mutex_unlock(&upload_mutex);
}
void fixture_held_event_sync_stats(int device, size_t *waiting, size_t *total) {
    pthread_mutex_lock(&upload_mutex);
    if (device >= 0 && device < 8) {
        if (waiting) *waiting = held_event_sync_waiting[device];
        if (total) *total = held_event_sync_total[device];
    } else {
        if (waiting) *waiting = 0;
        if (total) *total = 0;
    }
    pthread_mutex_unlock(&upload_mutex);
}

/* Opt-in stream interpreter: copies and fake expert reads execute only when
 * explicitly advanced, so tests can submit N+1 while N is still outstanding. */
struct queued_op {
    int kind;
    void *stream, *dst;
    const void *src;
    size_t bytes, dst_pitch, src_pitch, rows, hidden, topk;
    void *ptrs[11];
};
static struct queued_op queued_ops[65536];
static size_t queued_count, queued_done;
static int enqueue(struct queued_op op) {
    if (queued_count == 65536) return 1;
    queued_ops[queued_count++] = op;
    return 0;
}
static int queue_expert(void **ptrs, int rows, void *stream) {
    struct queued_op op = { .kind = 1, .stream = stream, .rows = (size_t)rows,
        .hidden = fp8_words[1], .topk = fp8_words[4] };
    memcpy(op.ptrs, ptrs, sizeof(op.ptrs));
    return enqueue(op);
}
static int queue_segment_expert(void **ptrs, int rows, void *stream) {
    struct queued_op op = { .kind = 2, .stream = stream, .rows = (size_t)rows,
        .hidden = fp8_words[1], .topk = fp8_words[4] };
    memcpy(op.ptrs, ptrs, sizeof(op.ptrs));
    return enqueue(op);
}
static int scatter_rows(const uint16_t *features, const uint32_t *indices, uint16_t *out,
    int count, int rows, int width) {
    for (int i = 0; i < count; ++i) {
        if (indices[i] >= (uint32_t)rows || (i && indices[i - 1] >= indices[i])) return 1;
        memcpy(out + (size_t)indices[i] * width, features + (size_t)i * width, (size_t)width * 2);
    }
    event('I');
    return 0;
}

static void advance_queue(size_t until) {
    while (queued_done < until) {
        struct queued_op *op = &queued_ops[queued_done++];
        if (op->kind == 0) {
            for (size_t row = 0; row < op->rows; ++row)
                fixture_copy((char *)op->dst + row * op->dst_pitch,
                    (const char *)op->src + row * op->src_pitch, op->bytes);
        } else if (op->kind == 3) {
            if (scatter_rows(op->src, op->ptrs[0], op->dst, (int)op->bytes, (int)op->rows, (int)op->hidden))
                event('!');
        } else if (op->kind == 4) {
            __atomic_store_n((uint32_t *)op->dst, (uint32_t)op->bytes, __ATOMIC_RELEASE);
        } else {
            const int32_t *ids = op->ptrs[1];
            const float *gates = op->ptrs[2];
            uint16_t *out = op->ptrs[9];
            const uint8_t *input = op->ptrs[0];
            size_t stride = op->hidden + op->hidden / 32;
            for (size_t row = 0; row < op->rows; ++row) {
                const uint8_t *row_input = op->kind == 2
                    ? (const uint8_t *)(uintptr_t)((const uint64_t *)input)[row] : input + row * stride;
                uint16_t *row_out = op->kind == 2
                    ? (uint16_t *)(uintptr_t)((const uint64_t *)out)[row] : out + row * op->hidden;
                uint16_t value = row_input[0];
                for (size_t route = 0; route < op->topk; ++route) {
                    size_t at = row * op->topk + route;
                    value += (uint16_t)((ids[at] + 1) * (int)gates[at]);
                }
                for (size_t col = 0; col < op->hidden; ++col)
                    row_out[col] = value;
            }
        }
    }
}
void fixture_advance_queued_experts(size_t operations) {
    size_t until = queued_done + operations;
    advance_queue(until < queued_count ? until : queued_count);
}
static struct upload pending_uploads[65536];
static size_t pending_count;
static void finish_uploads(struct upload_event *upload) {
    for (size_t i = 0; i < upload->count; ++i) {
        struct upload *copy = &upload->copies[i];
        fixture_copy(copy->dst, copy->src, copy->bytes);
    }
    free(upload->copies);
    upload->copies = NULL;
    upload->count = 0;
}
int cuteafd_register_host_mapping(void *ptr, size_t bytes, uint32_t kind, const char *owner) {
    if (!ptr || !bytes || !valid_tag(kind, owner)) return 1;
    event('G'); return 0;
}
int cuteafd_unregister_host_mapping(void *ptr) {
    if (!ptr) return 1;
    event('g'); return 0;
}
#define STREAM_DEVICE_CAPACITY 4096
static int stream_devices[STREAM_DEVICE_CAPACITY];
int cuteafd_cuda_stream_device(void *stream, int *device) {
    uintptr_t id = (uintptr_t)stream;
    if (!device || !id || id >= STREAM_DEVICE_CAPACITY || id > atomic_load(&next_stream)) return 1;
    *device = stream_devices[id];
    return 0;
}
int cuteafd_cuda_stream_create(void **out) {
    *out = (void *)(uintptr_t)(atomic_fetch_add(&next_stream, 1) + 1);
    if ((uintptr_t)*out < STREAM_DEVICE_CAPACITY) stream_devices[(uintptr_t)*out] = current_device;
    pthread_mutex_lock(&upload_mutex);
    if (!blocked_stream) blocked_stream = *out;
    pthread_mutex_unlock(&upload_mutex);
    event('V'); return 0;
}
/* Immediate CPU counterparts of expert_usage.cu, never allocation-only success. */
int cuteafd_expert_usage_tally(const uint32_t *ids, uint64_t *counts,
    uint32_t rows, uint32_t topk, uint32_t experts, uint32_t mask,
    const int32_t *valid_rows, void *stream) {
    if (!immediate_copies || extent_only || !ids || !counts || !topk || !experts
            || rows > UINT32_MAX / topk || !stream
            || (uintptr_t)stream > atomic_load(&next_stream)) return 1;
    uint32_t real = rows;
    if (valid_rows) {
        real = *valid_rows < 0 ? 0 : (uint32_t)*valid_rows;
        if (real > rows) real = rows;
    }
    for (uint32_t i = 0; i < real * topk; ++i) {
        uint32_t expert = ids[i] & mask;
        if (expert < experts) __atomic_fetch_add(counts + expert, 1, __ATOMIC_RELAXED);
    }
    return 0;
}
int cuteafd_expert_usage_snapshot(uint64_t *source, uint64_t *target,
    uint32_t cells, void *stream) {
    /* Extent-only construction tests still start the usage snapshot worker.
     * The counter planes are real, initially zero-filled anonymous mappings.
     * Copy their actual values (not a success stub), even in extent-only mode;
     * route tally/kernel execution remains disabled there. A false failure
     * would cause production's defensive retirement policy to retain them. */
    if (!immediate_copies || !source || !target || !cells || !stream
            || (uintptr_t)stream > atomic_load(&next_stream)) return 1;
    for (uint32_t i = 0; i < cells; ++i)
        target[i] = __atomic_load_n(source + i, __ATOMIC_RELAXED);
    return 0;
}

#define UPLOAD_EVENT_CAPACITY 16384
static void *upload_events[UPLOAD_EVENT_CAPACITY];
static size_t upload_event_count;

int cuteafd_cuda_event_create_ordering(void **out) {
    pthread_mutex_lock(&upload_mutex);
    size_t slot = 0;
    while (slot < upload_event_count && slot < UPLOAD_EVENT_CAPACITY && upload_events[slot]) ++slot;
    if (slot == UPLOAD_EVENT_CAPACITY) { pthread_mutex_unlock(&upload_mutex); return 1; }
    struct upload_event *ev = calloc(1, sizeof(struct upload_event));
    if (!ev) { pthread_mutex_unlock(&upload_mutex); return 1; }
    ev->held_device = -1;
    *out = ev;
    upload_events[slot] = *out;
    if (slot == upload_event_count) ++upload_event_count;
    pthread_mutex_unlock(&upload_mutex);
    event('C');
    return 0;
}
void fixture_hold_device_events(int device, int hold) {
    if (device < 0 || device >= 8) return;
    pthread_mutex_lock(&upload_mutex);
    held_device_events[device] = hold ? 1 : 0;
    if (!hold) {
        for (size_t i = 0; i < upload_event_count && i < UPLOAD_EVENT_CAPACITY; ++i) {
            struct upload_event *ev = upload_events[i];
            if (ev && ev->held_device == device) ev->held_device = -1;
        }
        pthread_cond_broadcast(&upload_ready);
    }
    pthread_mutex_unlock(&upload_mutex);
}
int cuteafd_cuda_event_create_blocking(void **out) {
    return cuteafd_cuda_event_create_ordering(out);
}
int cuteafd_cuda_event_create(void **out) {
    return cuteafd_cuda_event_create_ordering(out);
}

int cuteafd_cuda_stream_wait_event(void *stream, void *handle) {
    pthread_mutex_lock(&upload_mutex);
    if (stream_event_count < STREAM_EVENT_OPS) {
        stream_event_ops[stream_event_count++] = (struct stream_event_op){ stream, handle, 1 };
    }
    pthread_mutex_unlock(&upload_mutex);
    event('W');
    return 0;
}

int cuteafd_cuda_zero_bytes_async(void *dst, size_t bytes, void *stream) {
    (void)stream;
    if (!extent_only) fixture_zero(dst, bytes);
    return 0;
}

int cuteafd_copy_h2d_async(struct device_buffer dst, const void *source,
                         size_t bytes, void *stream);

int cuteafd_copy_d2d_async(struct device_buffer dst, struct device_buffer src,
                           size_t bytes, void *stream) {
    if (bytes > dst.bytes || bytes > src.bytes) return 1;
    if (hc_is_recording(stream)) return pack_status;
    if (peer_immediate) {
        fixture_copy(dst.ptr, src.ptr, bytes);
        event('C');
        return pack_status;
    }
    /* CUDA copies between peers from whichever card is current. A whole target pass does so for prefix marks; other tests
     * demand that the source's card is current. */
    if (peer_model && dst.device_id != src.device_id) {
        if (src.device_id != current_device && !accept_v41_target) return 1;
        event('c');
        return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = dst.ptr,
            .src = src.ptr, .bytes = bytes, .kind = 0 });
    }
    if (!immediate_copies) return cuteafd_copy_h2d_async(dst, src.ptr, bytes, stream);
    if (dst.device_id != current_device && !accept_v41_target) return 1;
    fixture_copy(dst.ptr, src.ptr, bytes);
    event('C');
    return pack_status;
}

/* CPU execution of the single-copy BF16 embedding injection ABI. */
int cuteafd_embed_inject(const uint16_t *features, const uint32_t *indices, uint16_t *out,
    int count, int rows, int width, int copies, void *stream) {
    if (!immediate_copies || extent_only || !features || !indices || !out || !stream ||
        count <= 0 || count > rows || width <= 0 || copies != 1) return 1;
    if (queued_experts) return enqueue((struct queued_op){ .kind = 3, .stream = stream,
        .dst = out, .src = features, .bytes = (size_t)count, .rows = (size_t)rows,
        .hidden = (size_t)width, .ptrs = { (void *)indices } });
    return scatter_rows(features, indices, out, count, rows, width);
}

int cuteafd_sm_copy_regions(void *const *destinations, const void *const *sources,
    const uint64_t *bytes, uint32_t count, void *stream) {
    if (!immediate_copies || !destinations || !sources || !bytes || !stream || count < 1 || count > 64) return 1;
    for (uint32_t i = 0; i < count; ++i) {
        if (!destinations[i] || !sources[i]) return 1;
        if (extent_only) continue;
        if (queued_experts) {
            if (enqueue((struct queued_op){ .stream = stream, .dst = destinations[i],
                .src = sources[i], .bytes = (size_t)bytes[i], .rows = 1 })) return 1;
        } else fixture_copy(destinations[i], sources[i], (size_t)bytes[i]);
    }
    event('C');
    return pack_status;
}

int cuteafd_cuda_stream_wait_value32(void *stream, const uint32_t *word, uint32_t value) {
    if (!immediate_copies || extent_only || !stream || !word) return 1;
    (void)value;
    return pack_status;
}

int cuteafd_cuda_stream_write_value32(void *stream, uint32_t *word, uint32_t value) {
    if (!immediate_copies || extent_only || !stream || !word) return 1;
    /* Mirror CU_STREAM_WRITE_VALUE_DEFAULT: fence behind earlier queued stream ops
     * (such as sm_copy_regions) instead of publishing ahead of them. */
    if (queued_experts) {
        if (enqueue((struct queued_op){ .kind = 4, .stream = stream,
            .dst = word, .bytes = (size_t)value })) return 1;
        return pack_status;
    }
    __atomic_store_n(word, value, __ATOMIC_RELEASE);
    return pack_status;
}

/* Zero-waste live rows on host memory: only the first min(rows, *live_rows_ptr)
   rows are copied (or zeroed without a source); the rest stay untouched. */
static int fixture_rows_live(void *dst, const void *src, uint64_t width, uint64_t rows,
    uint64_t dst_pitch, uint64_t src_pitch, const uint32_t *live_rows_ptr, void *stream) {
    if (!immediate_copies || extent_only || !dst || !live_rows_ptr || !stream || !width || !rows) return 1;
    const uint64_t live = *live_rows_ptr < rows ? *live_rows_ptr : rows;
    for (uint64_t row = 0; row < live; ++row) {
        if (src) memcpy((char *)dst + row * dst_pitch, (const char *)src + row * src_pitch, (size_t)width);
        else memset((char *)dst + row * dst_pitch, 0, (size_t)width);
    }
    return pack_status;
}

int cuteafd_peer_copy_rows_live_async(void *dst, const void *src, uint64_t width, uint64_t rows,
    uint64_t dst_pitch, uint64_t src_pitch, const uint32_t *live_rows_ptr, void *stream) {
    if (!src) return 1;
    return fixture_rows_live(dst, src, width, rows, dst_pitch, src_pitch, live_rows_ptr, stream);
}

int cuteafd_copy_rows_live_async(void *dst, const void *src, uint64_t width, uint64_t rows,
    uint64_t dst_pitch, uint64_t src_pitch, const uint32_t *live_rows_ptr, void *stream) {
    return cuteafd_peer_copy_rows_live_async(dst, src, width, rows, dst_pitch, src_pitch, live_rows_ptr, stream);
}

int cuteafd_zero_rows_live_async(void *dst, uint64_t width, uint64_t rows, uint64_t pitch,
    const uint32_t *live_rows_ptr, void *stream) {
    return fixture_rows_live(dst, NULL, width, rows, pitch, 0, live_rows_ptr, stream);
}

int cuteafd_copy_peer_async(struct device_buffer dst, struct device_buffer src,
    size_t bytes, void *stream) {
    if (!peer_model || bytes > dst.bytes || bytes > src.bytes || dst.device_id != current_device) return 1;
    event('c');
    return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = dst.ptr,
        .src = src.ptr, .bytes = bytes, .kind = 0 });
}

static int split_head_run(const struct peer_model_op *op) {
    if (op->kind == 3) {
        for (size_t row = 0; row < op->rows; ++row)
            memcpy((char *)op->dst + row * op->dst_pitch, (const char *)op->src + row * op->src_pitch, op->bytes);
    } else if (op->kind == 4) {
        for (size_t row = 0; row < op->rows; ++row) {
            const float *logits = (const float *)op->src + row * op->bytes;
            size_t best = 0;
            int invalid = 0;
            for (size_t i = 0; i < op->bytes; ++i) {
                if (!(logits[i] - logits[i] == 0.0f)) invalid = 1;
                if (logits[i] > logits[best] || logits[best] != logits[best]) best = i;
            }
            ((uint32_t *)op->dst)[row] = (uint32_t)best;
            ((float *)op->more[0])[row] = invalid ? __builtin_nanf("") : logits[best];
        }
    } else {
        const float *a = op->more[0], *b = op->more[2];
        for (size_t row = 0; row < op->rows; ++row) {
            ((uint32_t *)op->dst)[row] = b[row] > a[row] ? (uint32_t)op->bytes + ((const uint32_t *)op->more[1])[row]
                                                         : ((const uint32_t *)op->src)[row];
            op->state[row] = a[row] != a[row] || b[row] != b[row];
        }
    }
    return 0;
}

static int peer_model_drain(void *stream) {
    if (peer_model_fault_stream == stream && !peer_model_cancelled) { event('f'); return 1; }
    for (size_t pass = 0; pass <= peer_model_count; ++pass) {
        int progress = 0;
        for (int others = 0; others < 2 && !progress; ++others)
        for (size_t i = 0; i < peer_model_count; ++i) {
            struct peer_model_op *op = &peer_model_ops[i];
            if (op->done || (peer_model_first && (op->stream != peer_model_first) != others)) continue;
            int earlier = 0;
            for (size_t j = 0; j < i; ++j) {
                if (!peer_model_ops[j].done && peer_model_ops[j].stream == op->stream) { earlier = 1; break; }
            }
            if (earlier) continue;
            if (op->stream == peer_model_fault_stream) {
                if (!peer_model_cancelled) continue;
                op->done = 1; progress = 1; continue;
            }
            if (op->kind == 2) {
                if (op->aborted && (*op->aborted || peer_model_timeout_count)) { op->done = 1; progress = 1; continue; }
                if (!op->flag || !op->state || *op->flag <= *op->state) continue;
                ++*op->state;
            } else if (op->kind >= 3) {
                split_head_run(op);
            } else {
                if (op->bytes) fixture_copy(op->dst, op->src, op->bytes);
                if (op->kind == 1) {
                    if (!op->flag || !op->state) return 1;
                    *op->flag = ++*op->state;
                }
            }
            op->done = 1; progress = 1;
            if (peer_model_first && others) break;
        }
        if (!progress) {
            /* The first blocked abortable wait at the head of its stream times out. */
            if (peer_model_timeouts && !peer_model_timeout_count) {
                for (size_t i = 0; i < peer_model_count; ++i) {
                    struct peer_model_op *op = &peer_model_ops[i];
                    if (op->done || op->kind != 2 || !op->aborted) continue;
                    int earlier = 0;
                    for (size_t j = 0; j < i; ++j)
                        if (!peer_model_ops[j].done && peer_model_ops[j].stream == op->stream) { earlier = 1; break; }
                    if (earlier) continue;
                    peer_model_timeout_expected = *op->state + 1;
                    peer_model_timeout_observed = *op->flag;
                    peer_model_timeout_flag = (uint64_t)(uintptr_t)op->flag;
                    peer_model_timeout_count = 1;
                    *(uint32_t *)op->aborted = 1;
                    event('t');
                    op->done = 1; progress = 1;
                    break;
                }
            }
            if (!progress) break;
        }
    }
    for (size_t i = 0; i < peer_model_count; ++i)
        if (!peer_model_ops[i].done && peer_model_ops[i].stream == stream) return 1;
    if (peer_model_sync_count < PEER_MODEL_SYNCS) {
        peer_model_syncs[peer_model_sync_count++] = stream;
    }
    event('s');
    return 0;
}

int cuteafd_copy_d2h(void *dst, struct device_buffer src, size_t bytes, void *stream) {
    if (!stream || bytes > src.bytes) return 1;
    fixture_copy(dst, src.ptr, bytes);
    return 0;
}

int cuteafd_copy_d2h_quiescent(void *dst, struct device_buffer src, size_t bytes) {
    if (bytes > src.bytes) return 1;
    fixture_copy(dst, src.ptr, bytes);
    return 0;
}

int cuteafd_copy_d2h_async(void *dst, struct device_buffer src, size_t bytes, void *stream) {
    (void)stream;
    if (!immediate_copies || bytes > src.bytes || src.device_id != current_device) return 1;
    /* The queued kernels of a split head write what this copy reads. */
    if (split_head_model && peer_model_drain(stream)) return 1;
    fixture_copy(dst, src.ptr, bytes);
    event('J');
    return 0;
}

int cuteafd_copy_h2d_async(struct device_buffer dst, const void *source,
                         size_t bytes, void *stream) {
    (void)stream;
    if (bytes > dst.bytes) return 1;
    if (extent_only) return 0;
    if (queued_experts) return enqueue((struct queued_op){ .stream = stream,
        .dst = dst.ptr, .src = source, .bytes = bytes, .rows = 1 });
    if (immediate_copies) {
        if (dst.device_id != current_device) return 1;
        fixture_copy(dst.ptr, source, bytes);
    } else {
        pthread_mutex_lock(&upload_mutex);
        if (pending_count == 65536) { pthread_mutex_unlock(&upload_mutex); return 1; }
        pending_uploads[pending_count++] = (struct upload){dst.ptr, source, bytes, stream};
        pthread_mutex_unlock(&upload_mutex);
    }
    event('Q');
    return 0;
}
int cuteafd_copy_h2d_2d_async(struct device_buffer dst, size_t dst_pitch,
                            const void *source, size_t src_pitch,
                            size_t width, size_t rows, void *stream) {
    if (width > dst_pitch || width > src_pitch) return 1;
    if (!width || !rows) return 0;
    if ((rows - 1) > (SIZE_MAX - width) / dst_pitch
            || (rows - 1) > (SIZE_MAX - width) / src_pitch
            || (rows - 1) * dst_pitch + width > dst.bytes) return 1;
    /* Reuse the ordinary upload's immediate, queued and deferred semantics. */
    for (size_t row = 0; row < rows; ++row) {
        struct device_buffer target = dst;
        target.ptr = (char *)dst.ptr + row * dst_pitch;
        target.bytes = width;
        if (cuteafd_copy_h2d_async(target,
                (const char *)source + row * src_pitch, width, stream)) return 1;
    }
    return 0;
}
int cuteafd_copy_h2d_batch_async(const struct device_buffer *dsts, const void *const *sources,
                                 const size_t *bytes, size_t count, void *stream) {
    for (size_t index = 0; index < count; ++index) {
        if (cuteafd_copy_h2d_async(dsts[index], sources[index], bytes[index], stream)) return 1;
    }
    return 0;
}
int cuteafd_cuda_event_record(void *handle, void *stream) {
    struct upload_event *upload = handle;
    if (queued_experts) { upload->fence = queued_count; return 0; }
    pthread_mutex_lock(&upload_mutex);
    if (upload->count) { pthread_mutex_unlock(&upload_mutex); return 1; }
    upload->stream = stream;
    uintptr_t sid = (uintptr_t)stream;
    int sdev = (sid > 0 && sid < STREAM_DEVICE_CAPACITY && sid <= atomic_load(&next_stream))
        ? stream_devices[sid] : current_device;
    upload->held_device = (sdev >= 0 && sdev < 8 && held_device_events[sdev]) ? sdev : -1;
    upload->copies = malloc(pending_count * sizeof(struct upload));
    if (pending_count && !upload->copies) { pthread_mutex_unlock(&upload_mutex); return 1; }
    size_t retained = 0;
    upload->count = 0;
    for (size_t i = 0; i < pending_count; ++i) {
        if (pending_uploads[i].stream == stream) upload->copies[upload->count++] = pending_uploads[i];
        else pending_uploads[retained++] = pending_uploads[i];
    }
    pending_count = retained;
    if (stream_event_count < STREAM_EVENT_OPS) {
        stream_event_ops[stream_event_count++] = (struct stream_event_op){ stream, handle, 0 };
    }
    pthread_mutex_unlock(&upload_mutex);
    event('R');
    return 0;
}
int cuteafd_cuda_event_record_external(void *handle, void *stream) {
    return cuteafd_cuda_event_record(handle, stream);
}
int cuteafd_cuda_event_query(void *handle, int *ready) {
    struct upload_event *upload = handle;
    pthread_mutex_lock(&upload_mutex);
    if (upload->held_device >= 0) {
        *ready = 0;
    } else {
        *ready = queued_experts ? queued_done >= upload->fence : upload->count == 0;
    }
    pthread_mutex_unlock(&upload_mutex);
    return 0;
}
int cuteafd_cuda_event_elapsed_ms(void *start, void *end, float *ms) {
    struct upload_event *first = start, *last = end;
    *ms = (float)(last->fence - first->fence) * 0.001f;
    return 0;
}
int cuteafd_cuda_event_synchronize(void *handle) {
    if (queued_experts) { advance_queue(((struct upload_event *)handle)->fence); return 0; }
    event('S');
    pthread_mutex_lock(&upload_mutex);
    struct upload_event *upload = handle;
    // Bound an injected stall even when a regression prevents the producer
    // from returning its credit. The test still fails its release-order check.
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;
    if (upload->held_device >= 0) {
        int hdev = upload->held_device;
        ++held_event_sync_waiting[hdev];
        ++held_event_sync_total[hdev];
        while (upload->held_device >= 0) {
            if (pthread_cond_timedwait(&upload_ready, &upload_mutex, &deadline)) {
                upload->held_device = -1;
                break;
            }
        }
        --held_event_sync_waiting[hdev];
    }
    while (block_first_stream && upload->stream == blocked_stream) {
        if (pthread_cond_timedwait(&upload_ready, &upload_mutex, &deadline)) {
            block_first_stream = 0;
            break;
        }
    }
    int status = ++drain_calls > drain_after ? drain_status : 0;
    if (!status) {
        finish_uploads(upload);
        event('L'); /* Successful event completion, after every retained copy. */
    }
    pthread_mutex_unlock(&upload_mutex);
    if (status) return status;
    return 0;
}

int cuteafd_cuda_event_destroy(void *handle) {
    pthread_mutex_lock(&upload_mutex);
    for (size_t i = 0; i < upload_event_count && i < UPLOAD_EVENT_CAPACITY; ++i) {
        if (upload_events[i] == handle) { free(handle); upload_events[i] = NULL; }
    }
    pthread_mutex_unlock(&upload_mutex);
    event('E');
    return 0;
}

int cuteafd_cuda_stream_query(void *stream, int *ready) {
    (void)stream;
    if (trace_stream_queries) event('q');
    *ready = queued_experts ? queued_done == queued_count : immediate_copies;
    return 0;
}

int cuteafd_cuda_stream_synchronize(void *stream) {
    if (queued_experts) advance_queue(queued_count);
    if (peer_model) return peer_model_drain(stream);
    (void)stream;
    if (queued_experts) return 0;
    event('S');
    pthread_mutex_lock(&upload_mutex);
    int status = ++drain_calls > drain_after ? drain_status : 0;
    if (status) { pthread_mutex_unlock(&upload_mutex); return status; }
    for (size_t i = 0; i < upload_event_count && i < UPLOAD_EVENT_CAPACITY; ++i) {
        if (upload_events[i] && ((struct upload_event *)upload_events[i])->stream == stream)
            finish_uploads(upload_events[i]);
    }
    size_t retained = 0;
    for (size_t i = 0; i < pending_count; ++i) {
        struct upload *copy = &pending_uploads[i];
        if (copy->stream == stream) fixture_copy(copy->dst, copy->src, copy->bytes);
        else pending_uploads[retained++] = *copy;
    }
    pending_count = retained;
    pthread_mutex_unlock(&upload_mutex);
    return 0;
}

int cuteafd_cuda_stream_destroy(void *stream) {
    (void)stream;
    event('T');
    return 0;
}

int cuteafd_cuda_set_device(int device) {
    if (bind_after >= 0 && bind_calls++ >= bind_after) return bind_status;
    current_device = device;
    return 0;
}
/* Every queued expert operation has completed when it returns. Deferred uploads wait for their own stream. */
int cuteafd_cuda_device_synchronize(void) {
    if (queued_experts) advance_queue(queued_count);
    return 0;
}

static int fail_h2d_after = -1;
void fixture_fail_h2d_after(int successful) { fail_h2d_after = successful; }

int cuteafd_copy_h2d(struct device_buffer dst, const void *source, size_t bytes) {
    if (fail_h2d_after >= 0 && fail_h2d_after-- == 0) return 1;
    if (bytes > dst.bytes) return 1;
    if (extent_only) return 0;
    fixture_copy(dst.ptr, source, bytes);
    event('H');
    return 0;
}

int cuteafd_copy_d2d(struct device_buffer dst, struct device_buffer src, size_t bytes) {
    if (bytes > dst.bytes || bytes > src.bytes) return 1;
    fixture_copy(dst.ptr, src.ptr, bytes); return 0;
}
int cuteafd_cuda_zero_bytes(void *dst, size_t bytes) { if (!extent_only) fixture_zero(dst, bytes); return 0; }
int cuteafd_zero_pitched_async(void *dst, uint64_t bytes, uint64_t pitch,
    uint64_t width, uint64_t rows, void *stream) {
    (void)stream;
    if (!dst || !width || !rows || pitch < width || width > bytes ||
        rows - 1 > (bytes - width) / pitch) return 1;
    for (uint64_t row = 0; row < rows; ++row)
        fixture_zero((uint8_t *)dst + row * pitch, width);
    event('Z');
    return pack_status;
}
int cuteafd_pack_expert_plane_async(const uint8_t *source, uint64_t source_bytes,
    uint8_t *destination, uint64_t destination_bytes, uint32_t intermediate,
    uint32_t plane, void *stream) {
    int status = cuteafd_cuda_stream_synchronize(stream);
    if (status) return status;
    if (pack_status) return pack_status;
    uint32_t padded = cuteafd_mxfp4_stored_width(5120, intermediate);
    if (!padded) return 1;
    int compact = padded == intermediate && intermediate % 128;
    uint32_t n = plane < 2 ? 2 * padded : 5120;
    uint32_t k = plane < 2 ? 5120 : intermediate;
    int scales = plane % 2;
    uint32_t element = scales ? 1 : 4, divisor = scales ? 32 : 8;
    for (uint64_t index = 0; index < destination_bytes / element; ++index) {
        uint32_t row, col;
        cuteafd_expert_pack_layout_coordinates(index, n, k,
            compact && plane < 2 ? padded : 0, scales, compact, &row, &col);
        uint64_t at = ((uint64_t)row * (k / divisor) + col) * element;
        if (row < n && col < k / divisor && at + element <= source_bytes)
            memcpy(destination + index * element, source + at, element);
        else memset(destination + index * element, 0, element);
    }
    event('P'); return 0;
}
int cuteafd_pack_expert_window_async(const uint8_t *source, uint64_t source_bytes,
    uint8_t *destination, uint64_t destination_bytes, uint32_t intermediate,
    uint32_t projection, uint32_t first, uint32_t rows, void *stream) {
    int status = cuteafd_cuda_stream_synchronize(stream);
    if (status) return status;
    if (pack_status) return pack_status;
    uint32_t stored = cuteafd_mxfp4_stored_width(5120, intermediate);
    struct cuteafd_expert_pack_window window;
    if (!source || !destination || !cuteafd_expert_pack_window_geometry(5120,
        intermediate, stored, projection, first, rows, &window) ||
        source_bytes < (uint64_t)rows * window.k / 2 ||
        destination_bytes < (uint64_t)window.n * window.k / 2) return 1;
    for (uint64_t index = window.begin; index < window.begin + window.count; ++index) {
        uint32_t row, col;
        cuteafd_expert_pack_layout_coordinates(index, window.n, window.k,
            window.half, 0, window.compact, &row, &col);
        if (row < window.row_first || row >= window.row_end) continue;
        uint64_t at = ((uint64_t)(row - window.row_first) * (window.k / 8) + col) * 4;
        if (row - window.row_first < rows && col < window.k / 8)
            memcpy(destination + index * 4, source + at, 4);
        else memset(destination + index * 4, 0, 4);
    }
    event('P'); return 0;
}
int cuteafd_cuda_nvfp4_swizzle_scale_async(struct device_buffer src, struct device_buffer dst,
    size_t rows, size_t cols, void *stream) {
    int status = cuteafd_cuda_stream_synchronize(stream);
    if (status) return status;
    if (pack_status) return pack_status;
    size_t rp = (rows + 127) / 128 * 128, cp = (cols + 3) / 4 * 4;
    if (src.bytes < rows * cols || dst.bytes < rp * cp) return 1;
    for (size_t row = 0; row < rp; ++row) for (size_t col = 0; col < cp; ++col)
        ((uint8_t *)dst.ptr)[cuteafd_nvfp4_scale_offset(row, col, cp)] =
            row < rows && col < cols ? ((uint8_t *)src.ptr)[row * cols + col] : 0;
    event('P'); return 0;
}

int cuteafd_copy_d2d_2d_async(struct device_buffer dst, size_t dst_pitch,
                            struct device_buffer src, size_t src_pitch,
                            size_t width, size_t rows, void *stream) {
    if (!width || !rows) return 0;
    // Match native validation before touching or queuing either operand.
    if (!dst.ptr || !src.ptr || dst_pitch < width || src_pitch < width ||
        dst.bytes < width || src.bytes < width ||
        rows - 1 > (dst.bytes - width) / dst_pitch ||
        rows - 1 > (src.bytes - width) / src_pitch) return 1;
    if (queued_experts) return enqueue((struct queued_op){ .stream = stream,
        .dst = dst.ptr, .src = src.ptr, .bytes = width,
        .dst_pitch = dst_pitch, .src_pitch = src_pitch, .rows = rows });
    for (size_t r = 0; r < rows; ++r)
        fixture_copy((char *)dst.ptr + r * dst_pitch,
               (const char *)src.ptr + r * src_pitch, width);
    event('C');
    return pack_status;
}

int cuteafd_copy_device_rows_async(struct device_buffer dst, struct device_buffer src, size_t width, size_t rows,
                                   size_t dst_pitch, size_t src_pitch, void *stream) {
    if (!width || !rows || dst_pitch < width || src_pitch < width || dst.device_id != src.device_id
        || (rows - 1) * dst_pitch + width > dst.bytes || (rows - 1) * src_pitch + width > src.bytes) return 1;
    return cuteafd_copy_d2d_2d_async(dst, dst_pitch, src, src_pitch, width, rows, stream);
}

int cuteafd_cuda_kv_cache_write_blocks_async(const uint8_t *src, uint8_t *cache, const uint64_t *src_offsets,
                                             const uint64_t *cache_offsets, const uint64_t *block_bytes, size_t count, void *stream) {
    if (!src || !cache || !src_offsets || !cache_offsets || !block_bytes || !count || !stream) return 1;
    for (size_t n = 0; n < count; ++n) fixture_copy(cache + cache_offsets[n], src + src_offsets[n], block_bytes[n]);
    event('C');
    return 0;
}

int cuteafd_fp8_grid_kmajor(const void *grid, void *kmajor, int64_t rows, int64_t kb, void *stream) {
    (void)stream;
    for (int64_t b = 0; b < kb; ++b)
        for (int64_t r = 0; r < rows; ++r)
            ((float *)kmajor)[b * rows + r] = ((const float *)grid)[(r / 128) * kb + b];
    event('K');
    return pack_status;
}

int cuteafd_fp8_block_dequant(const void *weight, const void *scale, void *out,
                            int rows, int cols, void *stream) {
    (void)weight; (void)scale; (void)out; (void)rows; (void)cols; (void)stream;
    event('B');
    return pack_status;
}

int cuteafd_fp8_row_quant_rule(const void *weight, void *out, void *scale,
                             int rows, int cols, int rule, void *stream) {
    (void)weight; (void)out; (void)scale; (void)rows; (void)cols;
    (void)rule; (void)stream;
    event('Q');
    return pack_status;
}

int cuteafd_fp8_row_quant_repeat(const void *weight, void *out, void *scale,
                                 int rows, int cols, int rule, int scale_repeat, void *stream) {
    (void)weight; (void)out; (void)scale; (void)rows; (void)cols;
    (void)rule; (void)scale_repeat; (void)stream;
    event('Q');
    return pack_status;
}

int cuteafd_last_error(char *out, size_t bytes) {
    snprintf(out, bytes, "injected CPU fixture failure");
    return 0;
}

/* EXL3 contexts model untracked driver residency and device-bound destruction. */
struct exl3_context { int device; size_t bytes; };
static int exl3_create(void **out, size_t bytes, char marker) {
    struct exl3_context *context = malloc(sizeof(*context));
    if (!context) return 1;
    context->device = current_device;
    context->bytes = bytes;
    memory_used[current_device] += bytes;
    *out = context;
    event(marker);
    return 0;
}
static void exl3_destroy(void *handle, char marker) {
    struct exl3_context *context = handle;
    if (context->device != current_device) abort();
    memory_used[current_device] -= context->bytes;
    event(marker);
    free(context);
}
static uint32_t exl3_words[16] = {2,5120,1152,6,1,6,2,1,1,1,1,3,4,0,0,4};
void fixture_configure_exl3(const uint32_t *words) { memcpy(exl3_words, words, sizeof(exl3_words)); }
int cuteafd_exl3_info(uint32_t *out, uint32_t count) {
    const uint32_t *words = exl3_words;
    if (count != 16) return 1;
    memcpy(out, words, sizeof(exl3_words));
    return 0;
}
/* What this module was asked to launch: the w(ire decode), the r(outes), the c(ore), the s(um) or the local f(inish), with its pointers. The
 * core and the sum name no rows here. Past the last record nothing is kept, and reading the records fails. */
struct exl3_launch { uint32_t kind, rows, nptrs; uint64_t stream, ptrs[64]; };
static struct exl3_launch exl3_launches[512];
static uint32_t exl3_launch_count;
static int exl3_launch_lost;
static void exl3_launched(char kind, uint32_t rows, uint32_t nptrs, void *const *ptrs, void *stream) {
    if (exl3_launch_count == 512 || nptrs > 64) { exl3_launch_lost = 1; return; }
    struct exl3_launch *launch = &exl3_launches[exl3_launch_count++];
    launch->kind = (uint32_t)kind; launch->rows = rows; launch->nptrs = nptrs; launch->stream = (uint64_t)(uintptr_t)stream;
    for (uint32_t i = 0; i < nptrs; ++i) launch->ptrs[i] = (uint64_t)(uintptr_t)ptrs[i];
}
/* 1 behind the last record, and 2 if launches came that have none. */
int fixture_exl3_launch(uint32_t at, struct exl3_launch *out) {
    if (at >= exl3_launch_count) return exl3_launch_lost ? 2 : 1;
    *out = exl3_launches[at];
    return 0;
}
void fixture_forget_exl3_launches(void) { exl3_launch_count = 0; exl3_launch_lost = 0; }
int cuteafd_exl3_create(void **out) { return exl3_create(out, 4096, 'K'); }
void cuteafd_exl3_destroy(void *handle) { exl3_destroy(handle, 'k'); }
int cuteafd_exl3_core(void *handle, void *const *ptrs, const int *scalars, void *stream) {
    (void)handle; (void)scalars; (void)stream;
    exl3_launched('c', 0, exl3_words[7], ptrs, stream);
    return 0;
}
int cuteafd_exl3_sum(void *handle, void *const *ptrs, const int *scalars, void *stream) {
    (void)handle; (void)scalars; (void)stream;
    exl3_launched('s', 0, exl3_words[9], ptrs, stream);
    return 0;
}
int cuteafd_exl3_routes_create(void **out) { return exl3_create(out, 1024, 'R'); }
int cuteafd_exl3_routes_destroy(void *handle) { exl3_destroy(handle, 'r'); return 0; }
int cuteafd_exl3_routes_launch(void *handle, void *const *ptrs,
                             const uint64_t *bytes, int rows, void *stream) {
    (void)handle; (void)bytes; (void)stream;
    exl3_launched('r', (uint32_t)rows, 1, ptrs, stream);
    return 0;
}
int cuteafd_exl3_wire_initialize(void **out) { return exl3_create(out, 512, 'W'); }
/* Ergo K4 resident unit packing: allocation-only mounts reorder nothing. */
int32_t cuteafd_ergo_exl3_pack_units(const uint8_t *input, uint64_t input_bytes, uint8_t *output,
    uint64_t output_bytes, uint32_t width, uint32_t down, void *stream) {
    (void)input; (void)input_bytes; (void)output; (void)output_bytes; (void)width; (void)down; (void)stream;
    return extent_only ? 0 : 1;
}
void cuteafd_exl3_wire_destroy(void *handle) { exl3_destroy(handle, 'w'); }
int cuteafd_exl3_wire_decode(void *handle, const uint8_t *input, uint64_t in_bytes,
                           uint16_t *output, uint64_t out_bytes, uint32_t rows, void *stream) {
    (void)handle; (void)in_bytes; (void)out_bytes; (void)stream;
    exl3_launched('w', rows, 2, (void *const[]){(void *)input, output}, stream);
    return 0;
}

/* Device SEND registration fails deliberately; the real ring must select and
 * register its existing pinned payload slots, not retry device allocation. */
int cuteafd_rdma_rc_endpoint_register_device_region(void *handle, void *ptr,
        size_t bytes, uint32_t *region) {
    (void)handle; (void)region;
    if (!ptr || bytes != 2 * 1024 * 1024) return 1;
    event('G');
    return 7;
}
int cuteafd_rdma_rc_endpoint_register_region(void *handle, void *ptr,
        size_t bytes, uint32_t *region) {
    (void)handle;
    if (!ptr || !bytes || !region) return 1;
    event('H');
    *region = 7;
    return 0;
}
struct fixture_endpoint_info {
    int rdma_enabled;
    void *handle;
    uint32_t port_num, qp_num, psn, lid, active_mtu;
    size_t send_frame_bytes, recv_frame_bytes, send_registered_span_bytes, recv_registered_span_bytes;
    uint32_t max_send_wr, max_recv_wr, max_sge;
    char gid_hex[33], device_name[128], status[128];
};
struct fixture_endpoint_view {
    void *host_ptr, *device_ptr;
    size_t bytes;
    int device_id;
    uint64_t host_flags;
};
struct fixture_endpoint {
    void *send, *recv;
    size_t send_bytes, recv_bytes;
    uint64_t flags;
    int stopped;
    struct fixture_endpoint *next;
};
static struct fixture_endpoint *fixture_endpoints;
static int endpoint_view_failure, endpoint_destroy_failure;
void fixture_configure_endpoint_failures(int view, int destroy) {
    endpoint_view_failure = view;
    endpoint_destroy_failure = destroy;
}
int cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags(const char *name,
        uint32_t port, uint32_t gid, uint32_t psn, size_t send_frame, size_t recv_frame,
        size_t send_span, size_t recv_span, uint32_t send_wr, uint32_t recv_wr,
        uint32_t sge, uint64_t flags, struct fixture_endpoint_info *out) {
    (void)gid;
    struct fixture_endpoint *endpoint = calloc(1, sizeof(*endpoint));
    if (!endpoint) return 1;
    endpoint->send = malloc(send_span);
    endpoint->recv = malloc(recv_span);
    if (!endpoint->send || !endpoint->recv) {
        free(endpoint->send); free(endpoint->recv); free(endpoint); return 1;
    }
    endpoint->send_bytes = send_span;
    endpoint->recv_bytes = recv_span;
    endpoint->flags = flags;
    endpoint->next = fixture_endpoints;
    fixture_endpoints = endpoint;
    memset(out, 0, sizeof(*out));
    out->rdma_enabled = 1; out->handle = endpoint; out->port_num = port;
    out->psn = psn; out->send_frame_bytes = send_frame; out->recv_frame_bytes = recv_frame;
    out->send_registered_span_bytes = send_span; out->recv_registered_span_bytes = recv_span;
    out->max_send_wr = send_wr; out->max_recv_wr = recv_wr; out->max_sge = sge;
    /* A describable RC endpoint: nonzero QP, the loopback RoCE v2 GID, its device. */
    static atomic_uint next_qp = 0x100;
    out->qp_num = atomic_fetch_add(&next_qp, 1); out->active_mtu = 4096;
    snprintf(out->gid_hex, sizeof(out->gid_hex), "00000000000000000000ffff7f000001");
    snprintf(out->device_name, sizeof(out->device_name), "%s", name ? name : "");
    snprintf(out->status, sizeof(out->status), "fixture RC endpoint (control plane only)");
    return 0;
}
int cuteafd_rdma_rc_endpoint_buffer_view(void *handle, int receive,
        struct fixture_endpoint_view *out) {
    if (endpoint_view_failure || (receive != 0 && receive != 1)) return 1;
    struct fixture_endpoint *endpoint = fixture_endpoints;
    while (endpoint && endpoint != handle) endpoint = endpoint->next;
    if (!endpoint) return 1;
    memset(out, 0, sizeof(*out));
    out->host_ptr = receive ? endpoint->recv : endpoint->send;
    out->bytes = receive ? endpoint->recv_bytes : endpoint->send_bytes;
    out->host_flags = endpoint->flags; out->device_id = current_device;
    /* CUTEAFD_HOST_BUFFER_FLAG_MAPPED (4): mapped pinned host memory has a device alias. */
    if (endpoint->flags & 4) out->device_ptr = out->host_ptr;
    return 0;
}
int cuteafd_rdma_rc_endpoint_destroy(void *handle) {
    event('X');
    if (endpoint_destroy_failure) return 1;
    struct fixture_endpoint **link = &fixture_endpoints;
    while (*link && *link != handle) link = &(*link)->next;
    if (*link) {
        struct fixture_endpoint *endpoint = *link;
        *link = endpoint->next;
        uintptr_t send_addr = (uintptr_t)endpoint->send;
        free(endpoint->send); free(endpoint->recv); free(endpoint);
        if (on_free_hook && send_addr != 0) on_free_hook(send_addr, on_free_hook_ctx);
    }
    return 0;
}

/* CPU-only draft liveness probes; none dereference their launch pointers. */
int cuteafd_v41_dspark_cache_write_fp8(const uint16_t *src, const void *writes,
        uint8_t *ring, int rows, int slots, void *stream) {
    (void)src; (void)writes; (void)ring; (void)rows; (void)slots; (void)stream;
    return 0;
}
int cuteafd_ernie55_dspark_cache_write_fp8(const uint16_t *src, const void *writes,
        uint8_t *ring, int rows, int slots, void *stream) {
    return cuteafd_v41_dspark_cache_write_fp8(src, writes, ring, rows, slots, stream);
}
/* BF16 symbol for CPU extent/copy/ownership tests, not a numerical oracle. */
int cuteafd_ernie55_dspark_cache_write_bf16_v1(const uint16_t *src, const void *writes,
        uint8_t *ring, int rows, int slots, void *stream) {
    (void)src; (void)writes; (void)ring; (void)rows; (void)slots; (void)stream;
    return 0;
}
int cuteafd_cuda_graph_begin_capture(void *stream) {
    if ((hc_fixture || compressor_fixture) && capture_status == 12) return 1;
    if (capture_status == 13) return 4;
    if (hc_fixture || compressor_fixture) { hc_recording = 1; hc_capture_stream = stream; }
    if (trace_graphs) event('[');
    return 0;
}
int cuteafd_cuda_graph_capture_stopped(void *stream, int *stopped) {
    *stopped = capture_status != 16 && !hc_is_recording(stream);
    return 0;
}
void fixture_accept_v41_target(void) { accept_v41_target = 1; }
int cuteafd_cuda_engram_dequant_bf16_async(const uint8_t *w, const uint8_t *sc, uint16_t *o, int r, void *s) { (void)w; (void)sc; (void)o; (void)r; (void)s; return accept_v41_target ? 0 : 1; }
int cuteafd_cuda_engram_gate_bf16_async(const uint16_t *x, const uint16_t *kv, const uint16_t *q, const uint16_t *k, const uint8_t *m, uint16_t *o, int r, void *s) { (void)x; (void)kv; (void)q; (void)k; (void)m; (void)o; (void)r; (void)s; return accept_v41_target ? 0 : 1; }
/* V4.1 entry points a decode lane looks up when it is built. No test runs what they compute. */
int cuteafd_v41_sparse_attention_initialize(void) { return 0; }
int cuteafd_v41_sparse_attention(void) { return 0; }
int cuteafd_v41_sparse_attention_split(void) { return 0; }
int cuteafd_v41_index_scores_initialize(void) { return 0; }
int cuteafd_v41_index_scores(void) { return 0; }
int cuteafd_v41_index_scores_overlay(void) { return 0; }
int cuteafd_v41_selection_initialize(void) { return 0; }
int cuteafd_v41_selection_validate(const void *plan) { return plan ? 0 : 1; }
static int fixture_v41_selection_handle;
int cuteafd_v41_selection_bind(void *stream, void **out) {
    int dev = -1;
    if (!stream || !out || cuteafd_cuda_stream_device(stream, &dev) != 0 || dev != current_device)
        return 1;
    *out = &fixture_v41_selection_handle;
    return 0;
}
void cuteafd_v41_selection_unbind(void *bound) { (void)bound; }
int cuteafd_v41_selection_launch_bound(const void *plan, const void *bound) {
    return (plan && bound == &fixture_v41_selection_handle) ? 0 : 1;
}
int cuteafd_v41_index_causal512(void) { return 0; }
int cuteafd_v41_index_top512(void) { return 0; }
int cuteafd_v41_index_top2048_blocks(void) { return 0; }
int cuteafd_v41_kv_pack(void) { return 0; }
int cuteafd_v41_kv_store(void) { return 0; }
int cuteafd_v41_kv_store_layers(void) { return 0; }
int cuteafd_v41_candidate_expand(void) { return 0; }
int cuteafd_v41_candidate_block_max(void) { return 0; }
int cuteafd_v41_candidate_tile(void) { return 0; }
int cuteafd_v41_router_initialize(void) { return 0; }
/* The peer ordering model launches no math: these outputs keep whatever the test left there. */
int cuteafd_router_select_softmax(const void *logits, void *ids, void *routing, int32_t rows, int32_t experts,
    int32_t topk, float route_scale, int32_t round_bf16, void *stream) {
    (void)route_scale; (void)round_bf16;
    if (!peer_model || !logits || !ids || !routing || rows <= 0) return 1;
    if (router_select_count < ROUTER_SELECT_OPS) {
        router_select_ops[router_select_count++] = (struct router_select_op){
            .device = current_device, .stream = stream, .logits = logits,
            .ids = ids, .routing = routing, .rows = rows, .experts = experts, .topk = topk
        };
    }
    return 0;
}
int cuteafd_router_fold_select_softmax(const void *partials, int32_t splits, int32_t part_rows,
    void *ids, void *routing, int32_t rows, int32_t experts, int32_t topk, float route_scale, void *stream) {
    if (splits <= 0 || part_rows < rows) return 1;
    return cuteafd_router_select_softmax(partials, ids, routing, rows, experts, topk, route_scale, 1, stream);
}
int cuteafd_vocab_head_rows(const void *x, const void *weight, float *logits, int32_t rows, int32_t width, int32_t vocab, void *stream) {
    return peer_model && x && weight && logits && rows > 0 && width > 0 && vocab > 0 && stream ? 0 : 1;
}
int cuteafd_router_select(void *logits, const void *bias, const void *tid2eid, const void *tokens, void *ids, void *routing,
    int32_t rows, int32_t experts, int32_t topk, float route_scale, int32_t sigmoid, void *stream) {
    (void)tid2eid; (void)tokens; (void)sigmoid;
    return bias ? cuteafd_router_select_softmax(logits, ids, routing, rows, experts, topk, route_scale, 0, stream) : 1;
}
/* The router that keeps a few groups of experts: recorded like the plain one. */
int32_t cuteafd_router_select_grouped(float *logits, const float *bias, uint32_t *ids, float *routing, int32_t rows, int32_t experts,
    int32_t topk, int32_t n_group, int32_t topk_group, float route_scale, int32_t sigmoid, void *stream) {
    (void)sigmoid;
    if (!bias || n_group <= 0 || topk_group <= 0 || topk_group > n_group || experts % n_group != 0) return 1;
    return cuteafd_router_select_softmax(logits, ids, routing, rows, experts, topk, route_scale, 0, stream);
}
int cuteafd_split_routes_by_bitset(
    const void *route_ids,
    const void *resident_bitset,
    void *rtx_ids,
    void *cold_masks,
    int32_t rows,
    int32_t topk,
    int32_t experts,
    void *stream) {
    (void)stream;
    if (!route_ids || !resident_bitset || !rtx_ids || !cold_masks || rows <= 0 || topk <= 0 || topk > 32 || experts <= 0) {
        return 1;
    }
    if (extent_only) return 0;
    const uint32_t *ids = (const uint32_t *)route_ids;
    const uint64_t *bits = (const uint64_t *)resident_bitset;
    int32_t *out_rtx = (int32_t *)rtx_ids;
    uint32_t *out_masks = (uint32_t *)cold_masks;
    for (int32_t r = 0; r < rows; ++r) {
        uint32_t mask = 0;
        for (int32_t k = 0; k < topk; ++k) {
            uint32_t eid = ids[(size_t)r * (size_t)topk + (size_t)k];
            int resident = (eid < (uint32_t)experts) && (((bits[eid / 64] >> (eid % 64)) & 1ULL) != 0);
            out_rtx[(size_t)r * (size_t)topk + (size_t)k] = resident ? (int32_t)eid : -1;
            if (!resident) mask |= (1u << (uint32_t)k);
        }
        out_masks[r] = mask;
    }
    return 0;
}
int cuteafd_cuda_logits_argmax_checked_f32_async(const float *logits, uint32_t *indices, float *scores, size_t rows, size_t vocab, void *stream) {
    if (extent_only) return 0;
    if (split_head_model) return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = indices,
        .src = logits, .bytes = vocab, .kind = 4, .more = { scores }, .rows = rows });
    fixture_zero(indices, rows * sizeof(*indices));
    fixture_zero(scores, rows * sizeof(*scores));
    return 0;
}
int cuteafd_cuda_embed_gather_bf16_async(const uint16_t *table, size_t vocab, size_t hidden, const uint32_t *ids,
    const uint32_t *index, size_t rows, size_t copies, const uint16_t *fallback, uint16_t *out, void *stream) {
    (void)stream;
    if (!table || !ids || !out || rows == 0) return 1;
    if (peer_model) return 0;
    /* On memory that exists: plain ids of the table, one copy of each row. */
    if (!immediate_copies || extent_only || index || fallback || copies != 1) return 1;
    for (size_t r = 0; r < rows; ++r) {
        if ((size_t)ids[r] >= vocab) return 1;
        fixture_copy(out + r * hidden, table + (size_t)ids[r] * hidden, hidden * sizeof(uint16_t));
    }
    return 0;
}
/* Queue-only stand-in for the peer model: it checks its operands, and the order tests read the stream log. */
int cuteafd_glm_mla_prefill(const void *query, const void *cache, const void *indices, const void *lengths,
    void *out) {
    return peer_model && query && cache && indices && lengths && out ? 0 : 1;
}
int cuteafd_cuda_embedding_lookup_bf16_async(const uint16_t *table, const uint32_t *ids, uint16_t *out,
    size_t rows, size_t vocab, size_t hidden, void *stream) {
    (void)stream;
    if (!table || !ids || !out || rows == 0 || vocab == 0 || hidden == 0) return 1;
    if (extent_only) return 0;
    if (!immediate_copies) return 1;
    for (size_t r = 0; r < rows; ++r) {
        uint32_t id = ids[r];
        if ((size_t)id >= vocab) return 1;
        fixture_copy(out + r * hidden, table + (size_t)id * hidden, hidden * sizeof(uint16_t));
    }
    event('G');
    return 0;
}
int cuteafd_cuda_logits_greedy_f32_async(const float *logits, size_t rows, size_t vocab, size_t stride,
    uint32_t *ids, float *logprob, uint32_t *status, void *stream) {
    (void)logprob; (void)stream;
    return peer_model && logits && ids && status && rows > 0 && stride >= vocab ? 0 : 1;
}
int cuteafd_cuda_greedy_join_f32_async(const uint32_t *ids0, const float *scores0, const uint32_t *ids1,
    const float *scores1, size_t rows, size_t split, uint32_t *ids, uint32_t *status, void *stream) {
    if (!split_head_model) return 1;
    return peer_model_enqueue((struct peer_model_op){ .stream = stream, .dst = ids, .src = ids0, .bytes = split,
        .state = status, .kind = 5, .more = { scores0, ids1, scores1 }, .rows = rows });
}
int cuteafd_v41_router(const uint16_t *hidden, const uint16_t *weight, const float *bias, const float *bias_vl, const uint8_t *image_mask,
    float *scores, uint32_t *ids, float *routing, int32_t rows, int32_t experts, void *stream) {
    (void)hidden; (void)weight; (void)bias; (void)bias_vl; (void)image_mask; (void)scores; (void)experts; (void)stream;
    /* A whole pass needs routes: the same ones for every row of every layer. */
    static const uint32_t routes[] = {0, 1, 10, 11, 300, 301};
    for (int32_t at = 0; accept_v41_target && experts == 384 && at < rows * 6; ++at) { ids[at] = routes[at % 6]; routing[at] = 1.f; }
    return 0;
}
/* V4.1 dSpark entry points looked up when chain/terminal owners construct; compute stubs fail closed. */
int cuteafd_v41_dspark_attention_initialize(void) { return 0; }
int cuteafd_v41_dspark_attention_initialize_width(int width) { (void)width; return 0; }
int cuteafd_v41_dspark_attention_fp8(void) { return 1; }
int cuteafd_v41_dspark_attention_fp8_width(void) { return 1; }
int cuteafd_v41_dspark_embed_width(void) { return 1; }
int cuteafd_v41_dspark_terminal_layout_width(void) { return 1; }
int cuteafd_v41_dspark_confidence(void) { return 1; }
int cuteafd_v41_draft_step_rng(void) { return 1; }
/* Deterministic CPU stand-ins for V4.1 compressor eager/capture tests. */
int cuteafd_v41_compressor_create(void *w, uint64_t b, void **o) { (void)w; (void)b; compressor_fixture = 1; *o = (void *)(uintptr_t)0xC047; return 0; }
int cuteafd_v41_compressor_destroy(void *h) { (void)h; return 0; }
int cuteafd_v41_backbone_frequencies(const uint64_t *p, float *o, int r, int l, void *s) {
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) for (int j = 0; j < 64; ++j) o[i * 64 + j] = (float)((p[i] * 131 + (uint64_t)l * 17 + (uint64_t)j) & 0xff);
    return 0;
}
int cuteafd_v41_compressor_project(void *h, const uint16_t *x, const uint16_t *w, void *o, int r, int ratio, void *s) {
    (void)h; (void)w;
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) for (int j = 0; j < 512; ++j) {
        if (ratio == 2) ((float *)o)[i * 512 + j] = (float)(x[i * 5120] + j);
        else ((uint16_t *)o)[i * 512 + j] = (uint16_t)(x[i * 5120] + j);
    }
    return 0;
}
int cuteafd_v41_compressor_pool(const float *kv, const float *sc, const float *pk, const float *ps,
        const uint64_t *pred, const uint16_t *nw, uint16_t *o, int r, int sl, void *s) {
    (void)sc; (void)pk; (void)ps; (void)nw; (void)sl;
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) {
        uint16_t b = (uint16_t)((uint32_t)kv[i * 512] ^ (uint32_t)(pred[i] & 0xff));
        for (int j = 0; j < 512; ++j) o[i * 512 + j] = (uint16_t)(b + j * 3);
    }
    return 0;
}
int cuteafd_v41_index_key_project(void *h, const uint16_t *x, const uint16_t *w, uint16_t *o, int r, void *s) {
    (void)h; (void)w;
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) for (int j = 0; j < 128; ++j) o[i * 128 + j] = (uint16_t)(x[i * 512] + j);
    return 0;
}
int cuteafd_v41_attention_norm(const uint16_t *x, const uint16_t *w, const float *f, uint16_t *o, int r, int c, void *s) {
    (void)w;
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) {
        uint32_t fq = f ? (uint32_t)f[i * 64] : 0;
        for (int j = 0; j < c; ++j) o[i * c + j] = (uint16_t)(x[i * c] ^ fq ^ (uint32_t)(j * 7));
    }
    return 0;
}
int cuteafd_v41_index_pack(const uint16_t *x, uint8_t *p, uint8_t *sc, int r, void *s) {
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) {
        uint32_t b = x[i * 128];
        for (int j = 0; j < 64; ++j) p[i * 64 + j] = (uint8_t)((b + (uint32_t)j * 5) & 0xff);
        for (int j = 0; j < 4; ++j) sc[i * 4 + j] = (uint8_t)((b + (uint32_t)j * 11) & 0xff);
    }
    return 0;
}
int cuteafd_v41_compressed_kv_pack(const uint16_t *x, const float *f, uint8_t *v, uint8_t *sc, int r, void *s) {
    RECORD_OR_RUN(s);
    for (int i = 0; i < r; ++i) {
        uint32_t b = (uint32_t)x[i * 512] ^ (f ? (uint32_t)f[i * 64] : 0);
        for (int j = 0; j < 256; ++j) v[i * 256 + j] = (uint8_t)((b + (uint32_t)j * 13) & 0xff);
        for (int j = 0; j < 32; ++j) sc[i * 32 + j] = (uint8_t)((b + (uint32_t)j * 19) & 0xff);
    }
    return 0;
}
int cuteafd_v41_index_store(const uint8_t *p, const uint8_t *sc, const uint64_t *d, uint8_t *c, uint8_t *cs, int r, uint64_t cap, void *s) { (void)p; (void)sc; (void)d; (void)c; (void)cs; (void)r; (void)cap; (void)s; return 0; }
int cuteafd_v41_compressed_kv_store(const uint8_t *v, const uint8_t *sc, const uint64_t *d, uint8_t *c, uint8_t *cs, int r, uint64_t cap, void *s) { (void)v; (void)sc; (void)d; (void)c; (void)cs; (void)r; (void)cap; (void)s; return 0; }
int cuteafd_v41_index_weights_project(void *h, const uint16_t *x, const uint16_t *w, uint16_t *o, int r, void *s) { (void)h; (void)x; (void)w; (void)o; (void)r; (void)s; return 0; }
int cuteafd_v41_index_query_prepare(const uint16_t *x, const float *f, const uint16_t *w, uint8_t *p, uint8_t *sc, uint16_t *sw, int r, void *s) { (void)x; (void)f; (void)w; (void)p; (void)sc; (void)sw; (void)r; (void)s; return 0; }
int cuteafd_v41_dspark_terminal_layout(const uint16_t *r, const float *p, uint16_t *o, float *op, int req, void *s) { (void)r; (void)p; (void)o; (void)op; (void)req; (void)s; return 1; }
int cuteafd_v41_dspark_embed(const uint16_t *t, const int32_t *tok, uint16_t *r, float *p, int req, void *s) { (void)t; (void)tok; (void)r; (void)p; (void)req; (void)s; return 1; }
/* Writes every row's residual and `pre`, as the kernel does: the hyper-connection stand-ins add to them, and without this a state
 * would depend on how many passes came before. */
int cuteafd_v41_target_embed(const uint16_t *t, const int32_t *tok, uint16_t *r, float *p, int req, void *s) {
    (void)t;
    if (!accept_v41_target) return 1;
    RECORD_OR_RUN(s);
    for (int row = 0; row < req; ++row) {
        for (int col = 0; col < 20480; ++col) r[row * 20480 + col] = (uint16_t)tok[row];
        for (int copy = 0; copy < 4; ++copy) p[row * 4 + copy] = 0.f;
    }
    return 0;
}
int cuteafd_v41_vocabulary_merge_greedy(const uint32_t *ti, const float *tv, const uint32_t *pi, const float *pv, uint32_t *oi, float *ov, int r, int split, void *s) { (void)ti; (void)tv; (void)pi; (void)pv; (void)split; (void)s; if (!accept_v41_target) return 1; memset(oi, 0, (size_t)r * 4); memset(ov, 0, (size_t)r * 4); return 0; }
int cuteafd_v41_dspark_tap(const uint16_t *i, uint16_t *o, int r, int d, void *s) { (void)i; (void)o; (void)r; (void)d; (void)s; return accept_v41_target ? 0 : 1; }
int cuteafd_v41_dspark_frequencies(const uint64_t *p, float *o, int r, void *s) { (void)p; (void)o; (void)r; (void)s; return 0; }
int cuteafd_v41_attention_kv(const uint16_t *i, const uint16_t *w, const float *f, uint16_t *o, int r, void *s) { (void)i; (void)w; (void)f; (void)o; (void)r; (void)s; return accept_v41_target ? 0 : 1; }
int cuteafd_v41_attention_rope(const uint16_t *i, const float *f, uint16_t *o, int r, int h, int d, void *s) { (void)i; (void)f; (void)o; (void)r; (void)h; (void)d; (void)s; return 0; }
int cuteafd_v41_shared_swiglu(const uint16_t *g, const uint16_t *u, uint16_t *o, int r, void *s) { (void)g; (void)u; (void)o; (void)r; (void)s; return 0; }
int cuteafd_v41_shared_tp2_swiglu(const uint16_t *g, const uint16_t *u, uint16_t *o, int r, void *s) { (void)g; (void)u; (void)o; (void)r; (void)s; return 0; }
/* Deterministic dependency markers, not BF16/CUDA numerical emulation. */
int cuteafd_v41_hc_project_initialize(void) { hc_fixture = 1; return 0; }
int cuteafd_v41_hc_begin(void *residual, void *projection, void *scale, void *base,
    void *incoming, void *norm, void *predicted, void *post, void *comb,
    void *normalized, void *scratch, uint64_t bytes, int rows, void *stream) {
    (void)projection; (void)scale; (void)base; (void)norm; (void)post;
    (void)comb; (void)scratch; (void)bytes;
    RECORD_OR_RUN(stream);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < 5120; ++col)
            ((uint16_t *)normalized)[row * 5120 + col] =
                ((uint16_t *)residual)[row * 20480 + col] + (uint16_t)((float *)incoming)[row * 4];
        for (int col = 0; col < 4; ++col)
            ((float *)predicted)[row * 4 + col] = ((float *)incoming)[row * 4 + col] + 1;
    }
    return 0;
}
int cuteafd_v41_hc_post(const uint16_t *result, const uint16_t *residual,
    const float *post, const float *comb, uint16_t *out, int rows, void *stream) {
    (void)post; (void)comb;
    RECORD_OR_RUN(stream);
    for (int row = 0; row < rows; ++row) for (int col = 0; col < 20480; ++col)
        out[row * 20480 + col] = residual[row * 20480 + col] + result[row * 5120 + col % 5120];
    return 0;
}
int cuteafd_v41_hc_pre(const uint16_t *residual, const float *pre, uint16_t *out,
    int rows, void *stream) {
    RECORD_OR_RUN(stream);
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < 5120; ++col)
            out[row * 5120 + col] = residual[row * 20480 + col] + (uint16_t)pre[row * 4];
    return 0;
}
int cuteafd_v41_hc_post_pre(const uint16_t *result, const uint16_t *residual,
    const float *post, const float *comb, const float *pre, uint16_t *out,
    uint16_t *collapsed, int rows, void *stream) {
    event('~');
    int rc = cuteafd_v41_hc_post(result, residual, post, comb, out, rows, stream);
    return rc ? rc : cuteafd_v41_hc_pre(out, pre, collapsed, rows, stream);
}
int cuteafd_cuda_ds4_rmsnorm_bf16_rne_async(const uint16_t *x, const uint16_t *weight,
    uint16_t *out, int rows, int hidden, float eps, void *stream) {
    (void)weight; (void)eps;
    if (accept_v41_target) return 0;
    if (rows <= 256 || hidden != 5120) return 98;
    RECORD_OR_RUN(stream);
    memcpy(out, x, rows * hidden * sizeof(*x));
    return 0;
}
int cuteafd_v41_hc_mixes(const uint16_t *residual, const float *projection,
    const float *scale, const float *base, float *pre, float *post, float *comb,
    int rows, void *stream) {
    (void)residual; (void)projection; (void)scale; (void)base; (void)pre;
    (void)post; (void)comb;
    if (accept_v41_target) return 0;
    if (rows <= 256) return 98;
    RECORD_OR_RUN(stream);
    for (int i = 0; i < rows * 4; ++i) pre[i] = 1;
    return 0;
}
int cuteafd_v41_hc_mixes_workspace(const uint16_t *residual, const float *projection,
    const float *scale, const float *base, float *pre, float *post, float *comb,
    void *scratch, uint64_t bytes, int rows, void *stream) {
    // Poison any live collapse if the fused path lends it as workspace.
    if (rows > 256) memset(scratch, 0xa5, bytes);
    return cuteafd_v41_hc_mixes(residual, projection, scale, base, pre, post, comb, rows, stream);
}
static int accept_fp8_linear;
void fixture_accept_fp8_linear(void) { accept_fp8_linear = 1; }
int cuteafd_fp8_w8a16_linear(const void *x, const void *w, const void *s, void *out,
        int f32, int rows, int k, int n, void *scratch, size_t bytes, void *stream) {
    (void)x; (void)w; (void)s; (void)out; (void)f32; (void)rows;
    (void)k; (void)n; (void)scratch; (void)bytes; (void)stream; return accept_fp8_linear ? 0 : 98;
}
int cuteafd_fp8_linear(const void *x, const void *w, const void *s, void *out,
        int f32, int rows, int k, int n, int mode, void *scratch, size_t bytes, void *stream) {
    (void)mode;
    return cuteafd_fp8_w8a16_linear(x, w, s, out, f32, rows, k, n, scratch, bytes, stream);
}
int cuteafd_packed_head_linear(const void *x, void *const *planes, void *out,
        int f32, int rows, int k, int n, int coarse, void *scratch, size_t bytes, void *stream) {
    (void)planes; (void)coarse;
    return cuteafd_fp8_w8a16_linear(x, NULL, NULL, out, f32, rows, k, n, scratch, bytes, stream);
}

/* A fake media tower honouring the native create contract: its two backings
 * go through the tagged allocator; a failed create keeps the owner only when a
 * backing could not be freed. fixture_media_free_fails makes every free fail. */
struct media_backings { void *weights; uint64_t weight_bytes; void *workspace; uint64_t workspace_bytes; };
struct media_tags { uint32_t weight_kind; const char *weight_owner; uint32_t workspace_kind; const char *workspace_owner; };
struct fixture_media { void *weights, *workspace; uint64_t weight_bytes, workspace_bytes; };
static int media_free_fails, media_fail_after_weights;
void fixture_media_configure(int free_fails, int fail_after_weights) {
    media_free_fails = free_fails; media_fail_after_weights = fail_after_weights;
}
static uint32_t media_release(struct fixture_media *o) {
    uint32_t released = 0;
    if (o->weights && !media_free_fails) { free(o->weights); o->weights = NULL; released |= 1; }
    if (o->workspace && !media_free_fails) { free(o->workspace); o->workspace = NULL; released |= 2; }
    return released;
}
int cuteafd_fixture_media_create(uint64_t weight_bytes, uint64_t workspace_bytes,
        const struct media_tags *tags, void **out) {
    *out = NULL;
    struct fixture_media *o = calloc(1, sizeof *o);
    if (!o) return 2;
    if (!valid_tag(tags->weight_kind, tags->weight_owner) || !(o->weights = malloc(weight_bytes))) { free(o); return 2; }
    o->weight_bytes = weight_bytes;
    /* As native: the tag is checked and retained before the allocation that fails. */
    if (!valid_tag(tags->workspace_kind, tags->workspace_owner) || media_fail_after_weights
            || !(o->workspace = malloc(workspace_bytes))) {
        media_release(o);
        if (o->weights || o->workspace) *out = o; else free(o);
        return 2;
    }
    o->workspace_bytes = workspace_bytes;
    *out = o;
    return 0;
}
int cuteafd_fixture_media_get_backings(void *p, struct media_backings *out) {
    struct fixture_media *o = p;
    *out = (struct media_backings){ o->weights, o->weights ? o->weight_bytes : 0,
        o->workspace, o->workspace ? o->workspace_bytes : 0 };
    return 0;
}
int cuteafd_fixture_media_destroy_backings(void *p, uint32_t *released) {
    struct fixture_media *o = p;
    uintptr_t weights_addr = (uintptr_t)o->weights;
    uintptr_t workspace_addr = (uintptr_t)o->workspace;
    *released = media_release(o);
    if (!o->weights && !o->workspace) free(o);
    if (on_free_hook) {
        if ((*released & 1) && weights_addr != 0) on_free_hook(weights_addr, on_free_hook_ctx);
        if ((*released & 2) && workspace_addr != 0) on_free_hook(workspace_addr, on_free_hook_ctx);
    }
    return media_free_fails ? 1 : 0;
}

/* RDMA RC endpoint control plane beyond the create/view/register/destroy fixtures
   above: a session handshake can also connect its QP, post receives, set a receive
   landing and quiesce. Tests can opt into SEND posting without completions.
   Nothing moves on the wire. */
static int fixture_endpoint_live(void *handle) {
    struct fixture_endpoint *endpoint = fixture_endpoints;
    while (endpoint && endpoint != handle) endpoint = endpoint->next;
    return endpoint != NULL;
}
int cuteafd_rdma_rc_endpoint_connect(void *handle, uint32_t qp, uint32_t psn, uint32_t lid, const char *gid) {
    (void)qp; (void)psn; (void)lid;
    return !fixture_endpoint_live(handle) || !gid;
}
int cuteafd_rdma_rc_endpoint_connect_flow_label(void *handle, uint32_t qp, uint32_t psn, uint32_t lid,
        const char *gid, uint32_t flow_label) {
    return flow_label > 0xfffff || cuteafd_rdma_rc_endpoint_connect(handle, qp, psn, lid, gid);
}
int cuteafd_rdma_rc_endpoint_post_recv_at(void *handle, size_t offset, size_t bytes, uint64_t wr_id) {
    (void)wr_id;
    struct fixture_endpoint *endpoint = fixture_endpoints;
    while (endpoint && endpoint != handle) endpoint = endpoint->next;
    return !endpoint || offset > endpoint->recv_bytes || bytes > endpoint->recv_bytes - offset;
}
int cuteafd_rdma_rc_endpoint_post_recv(void *handle, size_t bytes, uint64_t wr_id) {
    return cuteafd_rdma_rc_endpoint_post_recv_at(handle, 0, bytes, wr_id);
}
int cuteafd_rdma_rc_endpoint_set_recv_landing(void *handle, void *device_ptr, size_t bytes,
        size_t header_bytes, size_t slot_bytes) {
    (void)header_bytes; (void)slot_bytes;
    return !fixture_endpoint_live(handle) || !device_ptr || !bytes;
}
int cuteafd_rdma_rc_endpoint_post_recv_landing_at(void *handle, size_t offset, size_t bytes, uint64_t wr_id,
        size_t landing_offset, size_t landing_bytes) {
    (void)landing_offset; (void)landing_bytes;
    return cuteafd_rdma_rc_endpoint_post_recv_at(handle, offset, bytes, wr_id);
}
/* Private to a single-threaded fault test's DSO. Failures are one-based. */
static int qp_faults_enabled;
static uint32_t fail_send, fail_stop, sends, stops;
void fixture_configure_qp_faults(uint32_t send, uint32_t stop) {
    qp_faults_enabled = 1;
    fail_send = send;
    fail_stop = stop;
    sends = stops = 0;
}
int cuteafd_rdma_rc_endpoint_post_send_at(void *handle, size_t offset, size_t bytes, uint64_t wr_id) {
    (void)wr_id;
    if (!qp_faults_enabled || !fixture_endpoint_live(handle)) return 1;
    struct fixture_endpoint *endpoint = handle;
    if (endpoint->stopped || offset > endpoint->send_bytes || bytes > endpoint->send_bytes - offset) return 1;
    event('S');
    return ++sends == fail_send;
}
int cuteafd_rdma_rc_endpoint_quiesce(void *handle) {
    if (!fixture_endpoint_live(handle)) return 1;
    struct fixture_endpoint *endpoint = handle;
    if (!qp_faults_enabled || endpoint->stopped) return 0;
    event('Q');
    if (++stops == fail_stop) return 1;
    endpoint->stopped = 1;
    return 0;
}

/* Minimal V4.1 FP8 plan stubs for CPU-only TargetPass construction tests
 * (intentionally no *_live symbols so bucketed-decode probes remain non-vacuous). */
struct fixture_v41_fp8_info {
    uint32_t abi_version, capacity_rows, input_dim, output_dim;
    uint64_t scratch_bytes, values_offset, row_scales_offset, mma_scales_offset, packed_weight_scale_bytes;
};
struct fixture_v41_reduction_info {
    uint32_t abi_version, capacity_rows, expected_rows, split_slices, all_rows;
};
static int fixture_v41_fp8_handle;
int cuteafd_v41_fp8_matrix_info(int capacity, int k, int n, struct fixture_v41_fp8_info *out) {
    if (!out || capacity <= 0 || k <= 0 || n <= 0) return 1;
    uint64_t groups = (k == 32768 && n == 8192) ? 8ull : 1ull;
    out->abi_version = 1;
    out->capacity_rows = (uint32_t)capacity;
    out->input_dim = (uint32_t)k;
    out->output_dim = (uint32_t)n;
    out->scratch_bytes = 256;
    out->values_offset = 0;
    out->row_scales_offset = 64;
    out->mma_scales_offset = 128;
    out->packed_weight_scale_bytes = (uint64_t)k * (uint64_t)n / groups / 32ull;
    return 0;
}
int cuteafd_v41_fp8_decode_matrix_info(int capacity, int k, int n, struct fixture_v41_fp8_info *out) {
    return cuteafd_v41_fp8_matrix_info(capacity, k, n, out);
}
int cuteafd_v41_fp8_matrix_reduction_info(int capacity, int k, int n, struct fixture_v41_reduction_info *out) {
    (void)k; (void)n;
    if (!out || capacity <= 0) return 1;
    out->abi_version = 1;
    out->capacity_rows = (uint32_t)capacity;
    out->expected_rows = (capacity <= 80) ? 16u : (uint32_t)capacity;
    out->split_slices = 1;
    out->all_rows = (capacity <= 80) ? 1u : 0u;
    return 0;
}
int cuteafd_v41_fp8_decode_matrix_reduction_info(int capacity, int k, int n, struct fixture_v41_reduction_info *out) {
    return cuteafd_v41_fp8_matrix_reduction_info(capacity, k, n, out);
}
int cuteafd_v41_fp8_matrix_initialize(int capacity, int k, int n, void **out) {
    (void)capacity; (void)k; (void)n;
    if (!out) return 1;
    *out = &fixture_v41_fp8_handle;
    return 0;
}
int cuteafd_v41_fp8_decode_matrix_initialize(int capacity, int k, int n, void **out) {
    return cuteafd_v41_fp8_matrix_initialize(capacity, k, n, out);
}
int cuteafd_v41_fp8_initialize_scratch(void *handle, void *scratch, uint64_t bytes, float *alpha, void *stream) {
    (void)handle; (void)scratch; (void)bytes; (void)alpha; (void)stream;
    return 0;
}
int cuteafd_v41_fp8_matrix_pack_scales(const uint8_t *src, uint8_t *dst, int k, int n, void *stream) {
    (void)src; (void)dst; (void)k; (void)n; (void)stream;
    return 0;
}
int cuteafd_v41_fp8_launch_rope(void *handle, const uint16_t *src, const float *freq, const uint8_t *w,
        const uint8_t *scales, void *scratch, uint64_t bytes, const float *alpha, uint16_t *out, int rows, void *stream) {
    (void)handle; (void)src; (void)freq; (void)w; (void)scales;
    (void)scratch; (void)bytes; (void)alpha; (void)out; (void)rows; (void)stream;
    return accept_v41_target ? 0 : 98;
}

/* Full/windowed Muse programs are shared until their final owner retires. */
static unsigned vision_refs[2];
static int fail_window;
void fixture_fail_window(int fail) { fail_window = fail; }
int cuteafd_vision_attention_create_entry(int dim, int window, const char *group, void **out) {
    *out = NULL;
    if (dim != 96 || (unsigned)window > 1 || strcmp(group, "muse") || (window && fail_window))
        return 1;
    if (!vision_refs[window]++) event(window ? 'W' : 'F');
    *out = &vision_refs[window];
    return 0;
}
int cuteafd_vision_attention_destroy(void *owner) {
    unsigned *refs = owner;
    if (!*refs) return 1;
    if (!--*refs) event(refs == vision_refs ? 'f' : 'w');
    return 0;
}
