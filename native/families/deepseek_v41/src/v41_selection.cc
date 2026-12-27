// Four V4.1 prefill variants from export_b12x_v41_selection_aot.
#include <atomic>
#include <cstdio>
#include <mutex>
#include <new>

#include "cuteafd_v41_selection.h"
#include "v41_capacity.h"
#include "v41_select_carry.h"
#include "v41_select_follower.h"
#include "v41_select_source.h"
#include "v41_select_tile.h"

namespace {
using Plan = cuteafd_v41_selection_t;
struct View {
  cuteafd_device_buffer_t buffer;
  uint64_t bytes;
  unsigned alignment;
  bool write = false;
};

bool valid(const Plan& p) {
  if (p.mode < CUTEAFD_V41_SELECT_TOKENS ||
      p.mode > CUTEAFD_V41_SELECT_FOLLOWER || p.rows < 1 || p.rows > 4096 ||
      p.width < 1 || p.width > 1048576 || p.slots < 1 ||
      p.slots > CUTEAFD_V41_MAX_REQUESTS || p.stride < 1 || p.stride > 4096 ||
      p.capacity < 1 || p.capacity > 67108864 || p.proposal_capacity < 1 ||
      p.proposal_capacity > 4096 || p.q.device_id < 0)
    return false;
  const bool source = p.mode == CUTEAFD_V41_SELECT_SOURCE;
  const bool follower = p.mode == CUTEAFD_V41_SELECT_FOLLOWER;
  if (follower && p.width != 16384) return false;
  const uint64_t r = p.rows, slots = p.slots;
  const View views[] = {
      {p.q, r * 2048, 4},
      {p.qs, r * 128, 1},
      {p.weights, r * 64, 2},
      {p.keys, p.capacity * 64, 4},
      {p.ks, p.capacity * 4, 1},
      {p.pages, slots * p.stride * 4, 4},
      {p.lengths, slots * 8, 8},
      {p.metadata, r * 48, 8},
      {p.proposals, p.proposal_capacity * 64, 4},
      {p.ps, p.proposal_capacity * 4, 1},
      {p.tokens, r * 2048, 4, true},
      {p.blocks, (source || follower) ? r * 8192 : 0, 4, source},
      {p.bases, follower ? 0 : r * 8, 8, true},
      {p.packed, source ? r * 10240 : 0, 4, true},
  };
  for (const auto& v : views) {
    if (!v.bytes) continue;
    const auto a = reinterpret_cast<uintptr_t>(v.buffer.ptr);
    if (!a || a % v.alignment || a > UINTPTR_MAX - v.bytes ||
        v.buffer.bytes < v.bytes || v.buffer.device_id != p.q.device_id ||
        (v.buffer.flags & (CUTEAFD_DEVICE_BUFFER_FLAG_HOST_FALLBACK |
                           CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST)))
      return false;
    for (auto prior = views; prior != &v; ++prior) {
      if (!prior->bytes || (!v.write && !prior->write)) continue;
      const auto b = reinterpret_cast<uintptr_t>(prior->buffer.ptr);
      if (a < b + prior->bytes && b < a + v.bytes) return false;
    }
  }
  return true;
}

// Generated symbols are process-global. Initialize each library once and
// configure it on both RTX devices. Keep successful loads across retries.
template <class Module, auto Init, auto Load, auto Launch>
struct Kernel {
  Module module{};
  // Protected by initialization. A failed group does not reserve the slot,
  // so compare the device ID even on retries.
  int prepared[2]{-1, -1};
  int prepare(int slot, int device, const char* name) {
    if (prepared[slot] == device) return cudaSuccess;
    auto failure = [&](const char* step, cudaError_t error) {
      std::fprintf(stderr, "V4.1 selector %s %s failed on device %d (CUDA %d)\n",
                   name, step, device, int(error));
      return error;
    };
    cudaError_t status = cudaSuccess;
    auto* ptr = &module.module;
    if (!module.module) {
      void* init[] = {&ptr, &status};
      Init(init);
      if (status) {
        if (module.module) cudaLibraryUnload(module.module);
        module.module = nullptr;
        return failure("init", status);
      }
    }
    void* load[] = {&ptr, &device, &status};
    Load(load);
    if (status) return failure("load", status);
    prepared[slot] = device;
    return cudaSuccess;
  }
  int run(const Plan& p, cudaStream_t stream) {
    return Launch(
        &module, p.q.ptr, p.qs.ptr, p.weights.ptr, p.keys.ptr, p.ks.ptr,
        p.pages.ptr, p.lengths.ptr, p.metadata.ptr,
        p.mode == CUTEAFD_V41_SELECT_FOLLOWER ? p.blocks.ptr : p.bases.ptr,
        p.mode == CUTEAFD_V41_SELECT_SOURCE ? p.packed.ptr : p.tokens.ptr,
        p.proposals.ptr, p.ps.ptr, p.rows, p.width, p.slots, p.stride,
        int64_t(p.capacity), int64_t(p.proposal_capacity), stream);
  }
};

#define SELECT_KERNEL(name)                                     \
  Kernel<cuteafd_v41_select_##name##_Kernel_Module_t,           \
         _mlir_cuteafd_v41_select_##name##_cuda_init,           \
         _mlir_cuteafd_v41_select_##name##_cuda_load_to_device, \
         cute_dsl_cuteafd_v41_select_##name##_wrapper>          \
      name
SELECT_KERNEL(tile);
SELECT_KERNEL(carry);
SELECT_KERNEL(source);
SELECT_KERNEL(follower);
#undef SELECT_KERNEL

std::mutex initialization;
std::atomic<int> devices[2]{{-1}, {-1}};
bool ready(int device) {
  for (auto& d : devices)
    if (d.load(std::memory_order_acquire) == device) return true;
  return false;
}
}  // namespace

extern "C" int32_t cuteafd_v41_selection_validate(const Plan* plan) {
  return plan && valid(*plan) ? cudaSuccess : cudaErrorInvalidValue;
}

extern "C" int32_t cuteafd_v41_selection_initialize() {
  int device = -1;
  if (auto e = cudaGetDevice(&device)) return e;
  std::lock_guard<std::mutex> lock(initialization);
  if (ready(device)) return cudaSuccess;
  for (int slot = 0; slot < 2; ++slot) {
    auto& d = devices[slot];
    if (d.load() >= 0) continue;
    if (auto e = tile.prepare(slot, device, "tile")) return e;
    if (auto e = carry.prepare(slot, device, "carry")) return e;
    if (auto e = source.prepare(slot, device, "source")) return e;
    if (auto e = follower.prepare(slot, device, "follower")) return e;
    d.store(device, std::memory_order_release);
    return cudaSuccess;
  }
  return cudaErrorInvalidDevice;
}

// cudaStreamGetDevice invalidates CUDA graph capture. Resolve ownership
// before recording and launch only on the exact stream checked here.
struct cuteafd_v41_selection_stream {
  cudaStream_t stream;
  int device;
};

extern "C" int32_t cuteafd_v41_selection_bind(
    void* raw, cuteafd_v41_selection_stream_t** out) {
  if (!out) return cudaErrorInvalidValue;
  *out = nullptr;
  auto stream = static_cast<cudaStream_t>(raw);
  if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
    return cudaErrorInvalidValue;
  int device = -1, owner = -1;
  if (auto e = cudaGetDevice(&device)) return e;
  if (!ready(device)) return cudaErrorNotReady;
  cudaStreamCaptureStatus capture;
  if (auto e = cudaStreamIsCapturing(stream, &capture)) return e;
  if (capture != cudaStreamCaptureStatusNone)
    return cudaErrorStreamCaptureUnsupported;
  if (auto e = cudaStreamGetDevice(stream, &owner)) return e;
  if (owner != device) return cudaErrorInvalidDevice;
  *out = new (std::nothrow) cuteafd_v41_selection_stream_t{stream, owner};
  return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" void cuteafd_v41_selection_unbind(
    cuteafd_v41_selection_stream_t* bound) {
  delete bound;
}

extern "C" int32_t cuteafd_v41_selection_launch_bound(
    const Plan* plan, const cuteafd_v41_selection_stream_t* bound) {
  if (!bound || !plan || !valid(*plan)) return cudaErrorInvalidValue;
  const auto& p = *plan;
  int device = -1;
  if (auto e = cudaGetDevice(&device)) return e;
  if (device != p.q.device_id || device != bound->device)
    return cudaErrorInvalidDevice;
  auto stream = bound->stream;
  if (p.mode == CUTEAFD_V41_SELECT_FOLLOWER) return follower.run(p, stream);
  // A single CTA spans the entire bucket, always starting at logical ID 0.
  if (auto e = cudaMemsetAsync(p.bases.ptr, 0, p.rows * 8, stream)) return e;
  if (p.mode == CUTEAFD_V41_SELECT_TOKENS)
    return p.width <= 16384 ? tile.run(p, stream) : carry.run(p, stream);
  if (auto e = source.run(p, stream)) return e;
  // The shared transient score plane is released only after these stream-
  // ordered copies. Readers retain separate token and block row windows.
  if (auto e = cudaMemcpy2DAsync(p.tokens.ptr, 2048, p.packed.ptr, 10240, 2048,
                                 p.rows, cudaMemcpyDeviceToDevice, stream))
    return e;
  return cudaMemcpy2DAsync(p.blocks.ptr, 8192,
                           static_cast<char*>(p.packed.ptr) + 2048, 10240, 8192,
                           p.rows, cudaMemcpyDeviceToDevice, stream);
}
