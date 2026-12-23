// CPU-only companion kernel DSO fixture (`libcuteafd_kernels.so`) paired with
// `liblifetime_fixture.so`. Exports only the standalone `cuteafd_kernels_program_*`
// entry points plus test-fixture registration hooks, and never duplicates
// `memory_failure.h` callback ownership.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int (*fixture_get_device_fn)(int *device);
typedef void (*fixture_emit_event_fn)(char value);
typedef int (*fixture_is_extent_only_fn)(void);
typedef int (*fixture_device_extent_fn)(const void *ptr, size_t *bytes);

static fixture_get_device_fn host_get_device;
static fixture_emit_event_fn host_emit_event;
static fixture_is_extent_only_fn host_is_extent_only;
static fixture_device_extent_fn host_device_extent;

void fixture_kernels_bind(fixture_get_device_fn get_device,
                          fixture_emit_event_fn emit_event,
                          fixture_is_extent_only_fn is_extent_only,
                          fixture_device_extent_fn device_extent) {
    host_get_device = get_device;
    host_emit_event = emit_event;
    host_is_extent_only = is_extent_only;
    host_device_extent = device_extent;
}

/* Whether `out` is in a live device allocation with room for `bytes`. */
static int fits_device(const void *out, size_t bytes) {
    size_t room = 0;
    return out && host_device_extent && host_device_extent(out, &room) >= 0 && bytes <= room;
}

struct fixture_program_info {
    char name[128];
    uint32_t pointers, scalars;
    char scalar_kinds[16];
};

enum { FIXTURE_PROGRAM_CAPACITY = 16384 };
static struct fixture_program_info draft_programs[FIXTURE_PROGRAM_CAPACITY];
static struct { uint32_t ready; char event; } program_replies[FIXTURE_PROGRAM_CAPACITY];
static uint32_t draft_program_count;
/* A launch of this program only writes `floats` ones through pointer `pointer`. */
static struct { uint32_t pointer, floats; } program_fills[FIXTURE_PROGRAM_CAPACITY];
/* The next launch of this program also writes `bytes` of `data` through pointer `pointer`. `data` outlives it. */
static struct { uint32_t pointer; const void *data; size_t bytes; } program_writes[FIXTURE_PROGRAM_CAPACITY];
/* Off unless a test records loads: then each loaded index is kept. Nothing else changes. */
static int record_program_loads;
static uint8_t program_loaded[FIXTURE_PROGRAM_CAPACITY];
static int program_load_fail_status[FIXTURE_PROGRAM_CAPACITY];
static int program_load_fail_device[FIXTURE_PROGRAM_CAPACITY];

enum { FIXTURE_LAUNCH_CAPACITY = 2048, FIXTURE_LAUNCH_MAX_PTRS = 24, FIXTURE_LAUNCH_MAX_SCALARS = 8 };
struct fixture_launch_record {
    uint32_t index;
    uint32_t nptrs;
    uint32_t nscalars;
    int32_t device;
    uint64_t ptrs[FIXTURE_LAUNCH_MAX_PTRS];
    uint64_t scalars[FIXTURE_LAUNCH_MAX_SCALARS];
};
static int record_program_launches;
static uint32_t recorded_launch_count;
static struct fixture_launch_record recorded_launches[FIXTURE_LAUNCH_CAPACITY];

void fixture_record_program_launches(void) {
    record_program_launches = 1;
    recorded_launch_count = 0;
}

/* From here on every recorded launch is also the event 'k', in order with the peer operations. */
static int trace_program_launches;
void fixture_trace_program_launches(void) { trace_program_launches = 1; }

uint32_t fixture_program_launch_count(void) { return recorded_launch_count; }

int fixture_program_launch_record(uint32_t at, struct fixture_launch_record *out) {
    if (at >= recorded_launch_count || !out) return 1;
    memcpy(out, &recorded_launches[at], sizeof(*out));
    return 0;
}

void fixture_record_program_loads(void) {
    record_program_loads = 1;
    memset(program_loaded, 0, sizeof(program_loaded));
}

int fixture_program_loaded(uint32_t index) {
    return index < draft_program_count && program_loaded[index];
}

int fixture_fail_program_load(uint32_t index, int device, int status) {
    if (index >= FIXTURE_PROGRAM_CAPACITY) return 1;
    program_load_fail_device[index] = device;
    program_load_fail_status[index] = status;
    return 0;
}

int fixture_register_program(uint32_t index, const char *name, uint32_t pointers,
                             const char *scalar_kinds, uint32_t scalars) {
    if (index >= FIXTURE_PROGRAM_CAPACITY || strlen(name) >= sizeof(draft_programs[0].name) || scalars > 16) return 1;
    struct fixture_program_info *info = &draft_programs[index];
    memset(info, 0, sizeof(*info));
    memset(&program_replies[index], 0, sizeof(program_replies[index]));
    program_fills[index].floats = 0;
    program_writes[index].data = NULL;
    program_load_fail_status[index] = 0;
    program_load_fail_device[index] = -1;
    memcpy(info->name, name, strlen(name));
    info->pointers = pointers;
    info->scalars = scalars;
    memcpy(info->scalar_kinds, scalar_kinds, scalars);
    draft_program_count = index + 1;
    return 0;
}

int fixture_draft_projection(uint32_t index, uint32_t k, uint32_t n) {
    int extent_only = host_is_extent_only ? host_is_extent_only() : 0;
    if (!extent_only || index >= 32) return 1;
    struct fixture_program_info *info = &draft_programs[index];
    memset(info, 0, sizeof(*info));
    snprintf(info->name, sizeof(info->name), "draft_bf16_k%u_n%u", k, n);
    info->pointers = 3;
    info->scalars = 1;
    info->scalar_kinds[0] = 'i';
    draft_program_count = index + 1;
    return 0;
}

int fixture_register_reply(uint32_t index, uint32_t ready, char dispatch_event) {
    if (index >= draft_program_count || !ready || !dispatch_event) return 1;
    program_replies[index].ready = ready;
    program_replies[index].event = dispatch_event;
    return 0;
}

int fixture_fill_on_launch(uint32_t index, uint32_t pointer, uint32_t floats) {
    if (index >= draft_program_count || pointer >= draft_programs[index].pointers || !floats) return 1;
    program_fills[index].pointer = pointer;
    program_fills[index].floats = floats;
    return 0;
}

int fixture_write_on_launch(uint32_t index, uint32_t pointer, const void *data, size_t bytes) {
    if (index >= draft_program_count || pointer >= draft_programs[index].pointers || !data || !bytes) return 1;
    program_writes[index].pointer = pointer;
    program_writes[index].data = data;
    program_writes[index].bytes = bytes;
    return 0;
}

/* From here on every registered program launches, whatever its input and scalars hold. */
static int accept_program_launches;
static int execute_bf16_linear;
void fixture_accept_program_launches(void) { accept_program_launches = 1; }
void fixture_execute_bf16_linear(void) { execute_bf16_linear = 1; accept_program_launches = 1; }

static float fixture_bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static uint16_t fixture_f32_to_bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((bits >> 16) | 0x0040u);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

uint32_t cuteafd_kernels_program_count(void) { return draft_program_count; }

int32_t cuteafd_kernels_program_info(uint32_t index, void *out) {
    if (index >= draft_program_count || !out) return 1;
    memcpy(out, &draft_programs[index], sizeof(draft_programs[index]));
    return 0;
}

int32_t cuteafd_kernels_program_load(uint32_t index) {
    if (index >= draft_program_count) return 1;
    int current_device = 0;
    if (host_get_device) (void)host_get_device(&current_device);
    if (program_load_fail_status[index] != 0
            && (program_load_fail_device[index] < 0 || program_load_fail_device[index] == current_device)) {
        return program_load_fail_status[index];
    }
    if (record_program_loads) program_loaded[index] = 1;
    return 0;
}

int32_t cuteafd_kernels_program_launch(uint32_t index, void *const *ptrs,
                                       const uint64_t *scalars, void *stream) {
    (void)stream;
    uint32_t fill = index < draft_program_count ? program_fills[index].floats : 0;
    if (fill) {
        if (!ptrs || !fits_device(ptrs[program_fills[index].pointer], (size_t)fill * sizeof(float))) return 1;
        float *out = ptrs[program_fills[index].pointer];
        for (uint32_t i = 0; i < fill; ++i) out[i] = 1.0f;
        if (!record_program_launches) return 0;
    }
    if (index >= draft_program_count || !ptrs || !ptrs[0] || !scalars) return 1;
    if (!fill && !accept_program_launches && (!scalars[0] || !program_replies[index].ready
            || *(uint32_t *)ptrs[0] != program_replies[index].ready)) return 1;
    if (record_program_launches && recorded_launch_count < FIXTURE_LAUNCH_CAPACITY) {
        struct fixture_launch_record *rec = &recorded_launches[recorded_launch_count++];
        memset(rec, 0, sizeof(*rec));
        rec->index = index;
        if (host_get_device) (void)host_get_device(&rec->device);
        uint32_t np = draft_programs[index].pointers;
        if (np > FIXTURE_LAUNCH_MAX_PTRS) np = FIXTURE_LAUNCH_MAX_PTRS;
        uint32_t ns = draft_programs[index].scalars;
        if (ns > FIXTURE_LAUNCH_MAX_SCALARS) ns = FIXTURE_LAUNCH_MAX_SCALARS;
        rec->nptrs = np;
        rec->nscalars = ns;
        for (uint32_t i = 0; i < np; ++i) rec->ptrs[i] = (uint64_t)(uintptr_t)ptrs[i];
        for (uint32_t i = 0; i < ns; ++i) rec->scalars[i] = scalars[i];
        if (trace_program_launches && host_emit_event) host_emit_event('k');
    }
    if (program_writes[index].data) {
        void *out = ptrs[program_writes[index].pointer];
        if (!fits_device(out, program_writes[index].bytes)) return 1;
        memcpy(out, program_writes[index].data, program_writes[index].bytes);
        program_writes[index].data = NULL;
    }
    if (execute_bf16_linear && draft_programs[index].pointers >= 3 && draft_programs[index].scalars >= 1) {
        unsigned int k = 0, n = 0;
        if (sscanf(draft_programs[index].name, "draft_bf16_k%u_n%u", &k, &n) == 2 && k > 0 && n > 0) {
            const uint32_t rows = (uint32_t)scalars[0];
            const uint16_t *x = (const uint16_t *)ptrs[0];
            const uint16_t *w = (const uint16_t *)ptrs[1];
            uint16_t *out = (uint16_t *)ptrs[2];
            if (!x || !w || !out) return 1;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint16_t *xr = x + (size_t)r * k;
                for (uint32_t col = 0; col < n; ++col) {
                    const uint16_t *wc = w + (size_t)col * k;
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < k; ++j) {
                        acc += fixture_bf16_to_f32(xr[j]) * fixture_bf16_to_f32(wc[j]);
                    }
                    out[(size_t)r * n + col] = fixture_f32_to_bf16(acc);
                }
            }
        }
    }
    if (host_emit_event && program_replies[index].event) host_emit_event(program_replies[index].event);
    return 0;
}
