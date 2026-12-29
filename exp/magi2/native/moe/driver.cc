#include "launch.h"
#include <algorithm>
#include <cuda.h>
#include <new>
#include <type_traits>

namespace {
struct Module {
    CUmodule module;
    CUfunction route, scan, scatter, fc1, fc2, combine, trailer, finish;
};
#define CHECK(call)                                                                                \
    do {                                                                                           \
        CUresult rc = (call);                                                                      \
        if (rc != CUDA_SUCCESS)                                                                    \
            return int(rc);                                                                        \
    } while (0)

// Bounds keep byte offsets representable as signed int inside all kernels.
// Per-head row count <= 16384, pair index <= 16*16384*8-1.
size_t layout(uint32_t h, uint32_t rows, uintptr_t ptr, Scratch &s) {
    if (!h || !rows || h > 16 || rows > 16384)
        return 0;
    size_t n = 0, r = h * rows, p = r * 8;
    s.groups = (rows + 31) / 32;
    s.limit = (rows * 8 + 63) / 64 + 255;
    auto alloc = [&](auto *&dst, size_t count) {
        dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(ptr + n);
        n += (count * sizeof(*dst) + 255) & ~size_t(255);
    };
    alloc(s.status, 1);
    alloc(s.bits, 256 * h * s.groups);
    alloc(s.offset, 256 * h * s.groups);
    alloc(s.base, 256 * h);
    alloc(s.indices, p);
    alloc(s.source, p);
    alloc(s.inverse, p);
    alloc(s.tasks, h * s.limit);
    alloc(s.prob, p);
    alloc(s.outer, r);
    alloc(s.aq, r * 256);
    alloc(s.as, r * 32);
    alloc(s.zq, p * 1024);
    alloc(s.zs, p * 128);
    alloc(s.pair, p * 512);
    return n;
}
} // namespace

extern "C" size_t m2_bytes(uint32_t heads, uint32_t rows) {
    Scratch s{};
    return layout(heads, rows, 0, s);
}

extern "C" int m2_open(const char *path, int sm, Module **out) {
    if (!path || !out || (sm != 120 && sm != 121))
        return -1;
    CUdevice dev;
    int major, minor, sms, l2;
    CHECK(cuCtxGetDevice(&dev));
    CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CHECK(cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev));
    if (major * 10 + minor != sm || sms <= 0 || l2 <= 0)
        return -2;
    Module m{};
    CHECK(cuModuleLoad(&m.module, path));
    auto resolve = [&]() -> int {
#define RESOLVE(fn) CHECK(cuModuleGetFunction(&m.fn, m.module, #fn))
        RESOLVE(route);
        RESOLVE(scan);
        RESOLVE(scatter);
        RESOLVE(fc1);
        RESOLVE(fc2);
        RESOLVE(combine);
        RESOLVE(trailer);
        RESOLVE(finish);
        return 0;
    };
    int rc = resolve();
    if (!rc && (*out = new (std::nothrow) Module(m)))
        return 0;
    cuModuleUnload(m.module);
    return rc ? rc : -3;
}

extern "C" int m2_close(Module *m) {
    if (!m)
        return -1;
    int rc = cuModuleUnload(m->module);
    delete m;
    return rc;
}

extern "C" int m2_launch(Module *m, CUstream stream, const Wave *w, uintptr_t scratch, size_t bytes,
                         uint32_t *debug_ids, uintptr_t status, uint64_t seq) {
    if (!m || !stream || !w || !scratch || scratch % 256)
        return -1;
    Args a{*w, {}};
    const auto h = w->heads, r = w->rows;
    size_t n = layout(h, r, scratch, a.tmp);
    if (!n || bytes < n || scratch > UINTPTR_MAX - n ||
        uint64_t(w->spans[0].rows) + w->spans[1].rows != r)
        return -2;
    struct Range {
        uintptr_t start, end;
    };
    Range ranges[103]{};
    int count = 0;
    auto add = [&](const void *p, size_t len, size_t align) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        if (!v || v % align || v > UINTPTR_MAX - len)
            return false;
        for (int i = 0; i < count; ++i)
            if (v < ranges[i].end && ranges[i].start < v + len)
                return false;
        ranges[count++] = {v, v + len};
        return true;
    };
    if (!add((void *)scratch, n, 256))
        return -3;
    for (auto &s : w->spans) {
        size_t span = size_t(s.rows) * h * 1024;
        if (s.reserved || (span && (!add(s.input, span, 16) || !add(s.output, span, 16))))
            return -3;
    }
    for (unsigned i = 0; i < h; ++i) {
        auto &p = w->weights[i];
        if (!add(p.gate_q, 256u << 20, 256) || !add(p.gate_s, 32u << 20, 256) ||
            !add(p.down_q, 128u << 20, 256) || !add(p.down_s, 16u << 20, 256) ||
            !add(p.router, 512u << 10, 16) || !add(p.bias, 1024, 16))
            return -3;
    }
    if (!add((void *)status, 32, 16))
        return -3;
    if (debug_ids && !add(debug_ids, size_t(h) * r * 32, 4))
        return -3;
    CHECK(cuMemsetD8Async(scratch, 0, uintptr_t(a.tmp.offset) - scratch, stream));
    void *params[] = {&a};
    auto run = [&](CUfunction fn, unsigned x, unsigned y, unsigned z, unsigned threads) {
        return cuLaunchKernel(fn, x, y, z, threads, 1, 1, 0, stream, params, nullptr);
    };
    CHECK(run(m->route, r, h, 1, 256));
    CHECK(run(m->scan, h, 1, 1, 256));
    CHECK(run(m->scatter, (r * 8 + 255) / 256, h, 1, 256));
    CHECK(run(m->fc1, 16, a.tmp.limit, h, 128));
    CHECK(run(m->fc2, 4, a.tmp.limit, h, 128));
    CHECK(run(m->combine, r, h, 1, 256));
    void *publish[] = {&a.tmp.status, &status, &seq};
    CHECK(cuLaunchKernel(m->finish, 1, 1, 1, 1, 1, 1, 0, stream, publish, nullptr));
    if (debug_ids) {
        CHECK(cuMemcpyDtoDAsync(CUdeviceptr(debug_ids), CUdeviceptr(a.tmp.indices),
                                size_t(h) * r * 32, stream));
    }
    return 0;
}

extern "C" int m2_trailer(Module *m, CUstream stream, uintptr_t p, uint64_t seq, uint32_t mode,
                          uintptr_t bad) {
    if (!m || !stream || !p || p % 8 || mode > 2 || !bad || bad % 4)
        return -1;
    void *params[] = {&p, &seq, &mode, &bad};
    CHECK(cuLaunchKernel(m->trailer, 1, 1, 1, 1, 1, 1, 0, stream, params, nullptr));
    return 0;
}
