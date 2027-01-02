// Qualification only. The single command slot occupies the first 256 KiB,
// its output ends below 8 MiB. Sealed native pages live at the opposite end.
#include <cuda_runtime.h>
#include <stdint.h>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <new>
#include <chrono>

namespace {
using u32 = uint32_t;
constexpr u32 cap = 8192, slot = 256 << 10, reserve = 8 << 20, grant = 48 << 20;
struct Copy { u32 from, to, bytes; };
struct Command {
    u32 ready;
    alignas(128) u32 done;
    alignas(128) u32 count;
    Copy rows[cap];
};
static_assert(offsetof(Command, rows) == 260 && sizeof(Command) < slot);

// One CTA per validated record or header. Validate on device too so even a
// malformed command cannot address outside the dedicated mapped arena.
__global__ void gather(const unsigned char *arena, unsigned char *out, const Copy *rows) {
    auto r = rows[blockIdx.x];
    if (r.from < reserve || r.from >= grant || r.bytes > grant - r.from ||
        r.to >= reserve - slot || r.bytes > reserve - slot - r.to ||
        ((r.from | r.to | r.bytes) & 15)) return;
    for (u32 i = threadIdx.x; i < r.bytes / 16; i += blockDim.x)
        reinterpret_cast<uint4 *>(out + r.to)[i] = reinterpret_cast<const uint4 *>(arena + r.from)[i];
}

struct Responder {
    std::atomic<int> mapped{0};
    std::atomic<bool> stop{false};
    std::thread worker;
};
}

// Started before Commit is acknowledged. The worker owns the mapping until
// join. A CUDA error after launch must never allow an unproven unmap.
using Register = int (*)(void *, size_t, u32, const char *);
using Unregister = int (*)(void *);
extern "C" void* gather1519_start(unsigned char *arena, Register pin, Unregister unpin,
                                   u32 kind, const char *owner) {
    auto *r = new (std::nothrow) Responder;
    if (!r) return nullptr;
    try {
      r->worker = std::thread([=] {
        if (cudaSetDevice(0) != cudaSuccess ||
            pin(arena, grant, kind, owner) != 0) {
            r->mapped.store(-1, std::memory_order_release);
            return;
        }
        // The native registration is portable. Require a valid device alias
        // on this Spark before acknowledging the grant, including on UVA.
        unsigned char *device = nullptr;
        cudaStream_t stream = nullptr;
        if (cudaHostGetDevicePointer(&device, arena, 0) == cudaSuccess &&
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
            auto *cmd = reinterpret_cast<Command *>(arena);
            auto *mapped = reinterpret_cast<const Command *>(device);
            r->mapped.store(1, std::memory_order_release);
            u32 seq = 0;
            auto idle = std::chrono::steady_clock::now();
            while (!r->stop.load(std::memory_order_acquire)) {
                const u32 ready = __atomic_load_n(&cmd->ready, __ATOMIC_ACQUIRE);
                if (ready == seq) {
                    if (std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(1))
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                    continue;
                }
                if (ready != seq + 1 || ready == 0) break;
                seq = ready;
                const u32 count = cmd->count;
                if (!count || count > cap) break;
                // Packed offsets are a dense partition. Reject invalid commands
                // without setting done, so old output can never be published.
                u32 cursor = 0;
                bool valid = true;
                for (u32 i = 0; i < count; ++i) {
                    const Copy c = cmd->rows[i];
                    if (!c.bytes || ((c.from | c.bytes) & 15) || c.from < reserve ||
                        c.from >= grant || c.bytes > grant - c.from ||
                        c.to != cursor || c.bytes > reserve - slot - cursor) {
                        valid = false;
                        break;
                    }
                    cursor += c.bytes;
                }
                if (!valid) break;
                gather<<<count,64,0,stream>>>(device, device + slot, mapped->rows);
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
                    std::abort();
                __atomic_store_n(&cmd->done, seq, __ATOMIC_RELEASE);
                idle = std::chrono::steady_clock::now();
            }
            if (cudaStreamDestroy(stream) != cudaSuccess) std::abort();
        } else {
            r->mapped.store(-1, std::memory_order_release);
        }
        if (unpin(arena) != 0) std::abort();
      });
    } catch (...) {
        delete r;
        return nullptr;
    }
    while (!r->mapped.load(std::memory_order_acquire))
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    if (r->mapped.load(std::memory_order_acquire) < 0) {
        r->worker.join();
        delete r;
        return nullptr;
    }
    return r;
}
extern "C" void gather1519_stop(Responder *r) {
    r->stop.store(true, std::memory_order_release);
    r->worker.join();
    delete r;
}
