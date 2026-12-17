#pragma once
#include "cuteafd_memory_kind.h"
#include <stddef.h>
#include <stdint.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct cuteafd_memory_failure_t {
  const char* api;
  const char* domain;
  const char* file;
  int32_t line;
  int32_t code;
  size_t bytes;
  int32_t bytes_known;
  uintptr_t handle;
} cuteafd_memory_failure_t;
typedef void (*cuteafd_memory_failure_callback_t)(const cuteafd_memory_failure_t*);
void cuteafd_set_memory_failure_callback(cuteafd_memory_failure_callback_t callback);
void cuteafd_memory_failure(const cuteafd_memory_failure_t* failure);
// Event opcodes for the `released` parameter of `cuteafd_memory_event`:
// - ALLOC (0): a new allocation succeeded (carries space, bytes, file/line, tag).
// - RELEASED (1): immediate release emitted before an infallible free (e.g. ::free).
// - BEGIN_FREE (2): detach the ledger entry before a fallible free (cudaFree /
//   cudaFreeHost) so a parallel allocation reusing the address keeps its entry.
// - COMMIT_FREE (3): finalize the matching BEGIN_FREE after the free succeeded.
// - RESTORE_FREE (4): restore the matching BEGIN_FREE after the free failed.
enum {
  CUTEAFD_MEMORY_EVENT_ALLOC = 0,
  CUTEAFD_MEMORY_EVENT_RELEASED = 1,
  CUTEAFD_MEMORY_EVENT_BEGIN_FREE = 2,
  CUTEAFD_MEMORY_EVENT_COMMIT_FREE = 3,
  CUTEAFD_MEMORY_EVENT_RESTORE_FREE = 4,
};
// An allocation event names the tag it was made under: kind is a
// CUTEAFD_MEMORY_KIND_* value and owner a NUL-terminated name the callback
// copies synchronously (never retained). Release events pass kind 0 and no owner.
typedef void (*cuteafd_memory_event_callback_t)(int32_t space, uintptr_t ptr, size_t bytes, int32_t released,
    const char* file, int32_t line, uint32_t kind, const char* owner);
void cuteafd_set_memory_event_callback_v4(cuteafd_memory_event_callback_t callback);
void cuteafd_memory_event(int32_t space, uintptr_t ptr, size_t bytes, int32_t released, const char* file, int32_t line,
    uint32_t kind, const char* owner);
// Validates a tag (kind 1..CUTEAFD_MEMORY_KIND_COUNT, nonempty owner) and
// retains it as this thread's attempted tag; 0 refuses an untagged request.
int32_t cuteafd_tag_check(uint32_t kind, const char* owner);
// The tag this thread last attempted. *required is the owner's size with its
// NUL; status 2 (BUFFER_TOO_SMALL) asks the caller to retry larger.
int32_t cuteafd_last_allocation_tag(uint32_t* kind, char* owner, size_t owner_bytes, size_t* required);
#ifdef __cplusplus
}

#include <string>

struct cuteafd_allocation_diagnostics {
  int device = -1;
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  std::string device_error;
  std::string memory_error;
};

// Pure formatting: CUDA queries stay at the failing allocation boundary.
std::string cuteafd_format_allocation_failure(const char* action, size_t bytes,
    const char* owner, const std::string& error, const cuteafd_allocation_diagnostics& diagnostics);

// Evaluate the raw call once and retain its API-domain status before cleanup.
template <typename Status>
inline Status cuteafd_checked_memory_call(const char* api, const char* domain,
    Status status, size_t bytes, int known, uintptr_t handle,
    const char* file, int line) {
  const int code = static_cast<int>(status);
  const bool memory_failure = (strcmp(domain, "cuda") == 0 && code == 2)
      || (strcmp(domain, "cublas") == 0 && code == 3)
      || (strcmp(domain, "libc") == 0 && code == ENOMEM);
  if (memory_failure) {
    const cuteafd_memory_failure_t failure = {
        api, domain, file, line, static_cast<int32_t>(status), bytes, known, handle};
    cuteafd_memory_failure(&failure);
  }
  return status;
}
template <typename Pointer, typename Call>
inline auto cuteafd_tracked_alloc(Pointer ptr, size_t bytes, int space, uint32_t kind, const char* owner,
    Call call, const char* api, const char* file, int line) {
  // Validate and retain the attempted tag before the allocation can fail.
  if (!cuteafd_tag_check(kind, owner)) return static_cast<decltype(call())>(1);
  const auto status = cuteafd_checked_memory_call(api, "cuda", call(), bytes, 1, 0, file, line);
  if (static_cast<int>(status) == 0)
    cuteafd_memory_event(space, reinterpret_cast<uintptr_t>(*ptr), bytes, CUTEAFD_MEMORY_EVENT_ALLOC,
        file, line, kind, owner);
  return status;
}
template <typename Pointer, typename Call>
inline auto cuteafd_tracked_free(Pointer ptr, Call call) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  struct PendingFreeGuard {
    uintptr_t address;
    bool committed;
    ~PendingFreeGuard() {
      if (address != 0 && !committed) {
        cuteafd_memory_event(0, address, 0, CUTEAFD_MEMORY_EVENT_RESTORE_FREE,
            nullptr, 0, 0, nullptr);
      }
    }
  };
  if (address != 0)
    cuteafd_memory_event(0, address, 0, CUTEAFD_MEMORY_EVENT_BEGIN_FREE, nullptr, 0, 0, nullptr);
  PendingFreeGuard guard{address, false};
  const auto status = call();
  if (address != 0 && static_cast<int>(status) == 0) {
    guard.committed = true;
    cuteafd_memory_event(0, address, 0, CUTEAFD_MEMORY_EVENT_COMMIT_FREE, nullptr, 0, 0, nullptr);
  }
  return status;
}
// Every tracked allocation states its tag (kind, owner) like the public allocators.
#define CUTEAFD_TRACK_ALLOC(api, ptr, bytes, space, kind, owner, call) \
  cuteafd_tracked_alloc(ptr, bytes, space, kind, owner, [&]() { return (call); }, api, __FILE__, __LINE__)
#define CUTEAFD_TRACK_FREE(ptr, call) \
  cuteafd_tracked_free(ptr, [&]() { return (call); })
#define CUTEAFD_CHECK_MEMORY(api, domain, call, bytes, known, handle) \
  cuteafd_checked_memory_call(api, domain, (call), bytes, known, \
      reinterpret_cast<uintptr_t>(handle), __FILE__, __LINE__)
#endif

#ifdef __cplusplus
inline void* cuteafd_checked_malloc(size_t bytes, const char* file, int line) {
  void* ptr = ::malloc(bytes);
  if (!ptr) cuteafd_checked_memory_call("malloc", "libc", ENOMEM, bytes, 1, 0, file, line);
  return ptr;
}
inline void* cuteafd_tracked_malloc(size_t bytes, uint32_t kind, const char* owner, const char* file, int line) {
  if (!cuteafd_tag_check(kind, owner)) return nullptr;
  void* ptr = cuteafd_checked_malloc(bytes, file, line);
  if (ptr) cuteafd_memory_event(3, reinterpret_cast<uintptr_t>(ptr), bytes, CUTEAFD_MEMORY_EVENT_ALLOC,
      file, line, kind, owner);
  return ptr;
}
template <typename FreeFn>
inline void cuteafd_tracked_host_free_with(void* ptr, FreeFn free_fn) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  if (address != 0)
    cuteafd_memory_event(3, address, 0, CUTEAFD_MEMORY_EVENT_RELEASED, nullptr, 0, 0, nullptr);
  free_fn(ptr);
}
inline void cuteafd_tracked_host_free(void* ptr) {
  cuteafd_tracked_host_free_with(ptr, [](void* p) { ::free(p); });
}
#define CUTEAFD_TRACK_MALLOC(bytes, kind, owner) cuteafd_tracked_malloc(bytes, kind, owner, __FILE__, __LINE__)
#define CUTEAFD_HOST_FREE(ptr) cuteafd_tracked_host_free(ptr)
#define CUTEAFD_MALLOC(bytes) cuteafd_checked_malloc(bytes, __FILE__, __LINE__)
#endif
