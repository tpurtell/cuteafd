// Exercise the production host ABI with the test exporter's CuTe headers.
// No allocation or GPU runtime is needed. The stream carries its owner ID.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

using cudaStream_t = int*;
const auto cudaStreamLegacy = reinterpret_cast<cudaStream_t>(1);
const auto cudaStreamPerThread = reinterpret_cast<cudaStream_t>(2);
enum cudaError_t {
  cudaSuccess, cudaErrorInvalidValue, cudaErrorInvalidDevice, cudaErrorNotReady,
  cudaErrorStreamCaptureUnsupported, cudaErrorMemoryAllocation
};
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive };
constexpr int cudaMemcpyDeviceToDevice = 3;
int current_device;
cudaStreamCaptureStatus capture_status;
cudaStream_t launched;
cudaError_t cudaGetDevice(int* out) {
  *out = current_device;
  return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* out) {
  *out = capture_status;
  return cudaSuccess;
}
cudaError_t cudaStreamGetDevice(cudaStream_t stream, int* out) {
  assert(capture_status == cudaStreamCaptureStatusNone);
  *out = *stream;
  return cudaSuccess;
}
void cudaLibraryUnload(void*) { std::abort(); }
int cudaMemsetAsync(...) { std::abort(); }
int cudaMemcpy2DAsync(...) { std::abort(); }

#include "v41_selection.cc"

int main() {
  using Plan = cuteafd_v41_selection_t;
  // Independent windows with enough spare address space to vary alignment.
  uintptr_t next = 0;
  auto view = [&](uint64_t bytes) {
    next += 1ull << 33;
    return cuteafd_device_buffer_t{reinterpret_cast<void*>(next), bytes, 0, 0};
  };
  constexpr uint64_t rows = 4096, slots = CUTEAFD_V41_MAX_REQUESTS,
                     capacity = 67108864, proposals = 4096;
  const Plan source{CUTEAFD_V41_SELECT_SOURCE, rows, 1048576, slots, 4096,
                    capacity, proposals, view(rows * 2048), view(rows * 128),
                    view(rows * 64), view(capacity * 64), view(capacity * 4),
                    view(slots * 4096 * 4), view(slots * 8), view(rows * 48),
                    view(proposals * 64), view(proposals * 4), view(rows * 2048),
                    view(rows * 8192), view(rows * 8), view(rows * 10240)};
  auto reject = [](const Plan& p) {
    assert(cuteafd_v41_selection_validate(&p) == cudaErrorInvalidValue);
  };
  assert(cuteafd_v41_selection_validate(nullptr) == cudaErrorInvalidValue);
  assert(cuteafd_v41_selection_validate(&source) == cudaSuccess);
  auto roomy = source;
  for (auto member :
       {&Plan::q, &Plan::qs, &Plan::weights, &Plan::keys, &Plan::ks,
        &Plan::pages, &Plan::lengths, &Plan::metadata, &Plan::proposals,
        &Plan::ps, &Plan::tokens, &Plan::blocks, &Plan::bases, &Plan::packed}) {
    // Keep all dimensions independently testable beyond their maxima.
    (roomy.*member).bytes += 65536;
    auto p = source;
    auto& v = p.*member;
    --v.bytes;
    reject(p);
    ++v.bytes;
    v.device_id = 1;
    reject(p);
    v.device_id = 0;
    v.flags = CUTEAFD_DEVICE_BUFFER_FLAG_HOST_FALLBACK;
    reject(p);
    v.flags = CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST;
    reject(p);
    v.flags = 0;
    v.ptr = nullptr;
    reject(p);
    v.ptr = reinterpret_cast<void*>(UINTPTR_MAX - 7);
    reject(p);
    if (member != &Plan::tokens) {
      v.ptr = p.tokens.ptr;
      reject(p);
    }
  }
  assert(cuteafd_v41_selection_validate(&roomy) == cudaSuccess);
  auto bounds = [&](auto member) {
    auto p = roomy;
    ++(p.*member);
    reject(p);
    p.*member = 0;
    reject(p);
    p.*member = 1;
    assert(cuteafd_v41_selection_validate(&p) == cudaSuccess);
  };
  bounds(&Plan::rows);
  bounds(&Plan::width);
  bounds(&Plan::slots);
  bounds(&Plan::stride);
  bounds(&Plan::capacity);
  bounds(&Plan::proposal_capacity);

  auto p = source;
  p.mode = -1;
  reject(p);
  p = source;
  p.keys.ptr = reinterpret_cast<void*>(uintptr_t(p.keys.ptr) + 2);
  reject(p);
  p = source;
  p.metadata.ptr = reinterpret_cast<void*>(uintptr_t(p.metadata.ptr) + 4);
  reject(p);
  p = source;
  p.weights.ptr = reinterpret_cast<void*>(uintptr_t(p.weights.ptr) + 1);
  reject(p);
  p = source;
  const auto end = uintptr_t(p.tokens.ptr) + p.tokens.bytes;
  p.blocks.ptr = reinterpret_cast<void*>(end - 4);
  reject(p);
  p.blocks.ptr = reinterpret_cast<void*>(end);
  assert(cuteafd_v41_selection_validate(&p) == cudaSuccess);

  p = source;
  p.mode = CUTEAFD_V41_SELECT_TOKENS;
  p.width = 16385;
  p.packed = p.blocks = {};
  assert(cuteafd_v41_selection_validate(&p) == cudaSuccess);
  p.mode = CUTEAFD_V41_SELECT_FOLLOWER;
  p.blocks = source.blocks;
  p.bases = {};
  reject(p);
  p.width = 16384;
  assert(cuteafd_v41_selection_validate(&p) == cudaSuccess);

  cuteafd_v41_selection_stream_t* bound = nullptr;
  for (auto stream : {cudaStream_t{}, cudaStreamLegacy, cudaStreamPerThread}) {
    assert(cuteafd_v41_selection_bind(stream, &bound) == cudaErrorInvalidValue);
    assert(!bound);
  }
  int owner = 1;
  assert(cuteafd_v41_selection_bind(&owner, &bound) == cudaErrorNotReady);
  assert(cuteafd_v41_selection_initialize() == cudaSuccess);
  assert(cuteafd_v41_selection_bind(&owner, &bound) == cudaErrorInvalidDevice);
  owner = 0;
  capture_status = cudaStreamCaptureStatusActive;
  assert(cuteafd_v41_selection_bind(&owner, &bound) == cudaErrorStreamCaptureUnsupported);
  capture_status = cudaStreamCaptureStatusNone;
  assert(cuteafd_v41_selection_bind(&owner, &bound) == cudaSuccess);
  current_device = 1;
  assert(cuteafd_v41_selection_launch_bound(&p, bound) == cudaErrorInvalidDevice);
  assert(!launched);
  current_device = 0;
  capture_status = cudaStreamCaptureStatusActive;
  assert(cuteafd_v41_selection_launch_bound(&p, bound) == cudaSuccess);
  assert(launched == &owner);
  cuteafd_v41_selection_unbind(bound);
}
