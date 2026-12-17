// CPU-only ABI & isolation selftest for the standalone libcuteafd_kernels.so DSO.
// Verifies RTLD_NOW | RTLD_LOCAL loading, direct cuteafd_kernels_program_* exports,
// hidden stubs / non-empty unique program table, single memory_failure callback
// ownership in libcuteafd_native.so, and reversed load order (kernels before native).
#include "cuteafd_dsv4_programs.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <set>
#include <string>

namespace {
// Mirrors cuteafd_memory_failure_t from the shared memory-failure header without
// linking cuteafd_memory_callbacks into this dlopen-isolation test binary.
struct TestMemoryFailure {
  const char* api;
  const char* domain;
  const char* file;
  int32_t line;
  int32_t code;
  size_t bytes;
  int32_t bytes_known;
  uintptr_t handle;
};
using TestMemoryFailureCallback = void (*)(const TestMemoryFailure*);

int g_callback_fired = 0;

void test_memory_failure_callback(const TestMemoryFailure* failure) {
  if (failure && failure->api && std::strcmp(failure->api, "kernels-dso-selftest") == 0) {
    ++g_callback_fired;
  }
}

void* require_dlopen_local(const char* path) {
  dlerror();
  void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen(%s, RTLD_NOW | RTLD_LOCAL) failed: %s\n", path, dlerror());
    std::abort();
  }
  return handle;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <libcuteafd_kernels.so> <libcuteafd_native.so>\n", argv[0]);
    return 2;
  }
  const char* kernels_path = argv[1];
  const char* native_path = argv[2];

  // Reversed load order: open libcuteafd_kernels.so BEFORE libcuteafd_native.so.
  // Its declared CUDA/CuTe DT_NEEDED + DT_RUNPATH must resolve cleanly on its own.
  void* kernels = require_dlopen_local(kernels_path);
  void* native = require_dlopen_local(native_path);

  // Explicit per-handle entry points (single ABI surface, no version handshake).
  auto program_count = reinterpret_cast<cuteafd_kernels_program_count_fn>(
      dlsym(kernels, "cuteafd_kernels_program_count"));
  auto program_info = reinterpret_cast<cuteafd_kernels_program_info_fn>(
      dlsym(kernels, "cuteafd_kernels_program_info"));
  auto program_load = reinterpret_cast<cuteafd_kernels_program_load_fn>(
      dlsym(kernels, "cuteafd_kernels_program_load"));
  auto program_launch = reinterpret_cast<cuteafd_kernels_program_launch_fn>(
      dlsym(kernels, "cuteafd_kernels_program_launch"));
  assert(program_count != nullptr);
  assert(program_info != nullptr);
  assert(program_load != nullptr);
  assert(program_launch != nullptr);
  assert(dlsym(kernels, "cuteafd_kernels_api") == nullptr);
  assert(dlsym(kernels, "cuteafd_dsv4_program_count") == nullptr);

  const uint32_t count = program_count();
  assert(count > 0);

  // Every entry has a unique, NUL-terminated name and valid scalar kinds.
  std::set<std::string> names;
  for (uint32_t i = 0; i < count; ++i) {
    cuteafd_dsv4_program_info_t info{};
    assert(program_info(i, &info) == 0);
    assert(info.name[sizeof(info.name) - 1] == '\0');
    const std::string name(info.name);
    assert(!name.empty());
    assert(names.insert(name).second);
    assert(info.scalars <= sizeof(info.scalar_kinds));
    for (uint32_t s = 0; s < info.scalars; ++s) {
      const char k = info.scalar_kinds[s];
      assert(k == 'i' || k == 'l' || k == 'f');
    }
  }

  // Out-of-bounds index and null args fail closed.
  cuteafd_dsv4_program_info_t oob{};
  assert(program_info(count, &oob) != 0);
  assert(program_info(0, nullptr) != 0);
  assert(program_load(count) != 0);
  assert(program_launch(count, nullptr, nullptr, nullptr) != 0);

  // Single memory-failure callback owner stays in libcuteafd_native.so;
  // libcuteafd_kernels.so must NEVER duplicate it.
  assert(dlsym(kernels, "cuteafd_set_memory_failure_callback") == nullptr);
  assert(dlsym(kernels, "cuteafd_memory_failure") == nullptr);
  assert(dlsym(kernels, "cuteafd_set_memory_event_callback_v4") == nullptr);
  assert(dlsym(kernels, "cuteafd_last_allocation_tag") == nullptr);

  // libcuteafd_native.so must NOT embed the program table anymore.
  assert(dlsym(native, "cuteafd_dsv4_program_count") == nullptr);
  assert(dlsym(native, "cuteafd_kernels_program_count") == nullptr);
  assert(dlsym(native, "cuteafd_kernels_api") == nullptr);

  // Verify the single callback owner in libcuteafd_native.so fires cleanly
  // while libcuteafd_kernels.so is resident in the same process.
  using SetCbFn = void (*)(TestMemoryFailureCallback);
  using EmitCbFn = void (*)(const TestMemoryFailure*);
  auto set_cb = reinterpret_cast<SetCbFn>(dlsym(native, "cuteafd_set_memory_failure_callback"));
  auto emit_cb = reinterpret_cast<EmitCbFn>(dlsym(native, "cuteafd_memory_failure"));
  assert(set_cb != nullptr);
  assert(emit_cb != nullptr);
  set_cb(&test_memory_failure_callback);
  const TestMemoryFailure failure = {
      "kernels-dso-selftest", "cuda", __FILE__, __LINE__, 2, 4096, 1, 0};
  emit_cb(&failure);
  assert(g_callback_fired == 1);
  set_cb(nullptr);

  // Close in reverse order (native, then kernels) cleanly.
  assert(dlclose(native) == 0);
  assert(dlclose(kernels) == 0);
  std::printf("kernels_dso_selftest: PASS (%u programs, RTLD_NOW|RTLD_LOCAL, single callback owner)\n",
      count);
  return 0;
}
