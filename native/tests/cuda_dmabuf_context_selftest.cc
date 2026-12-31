#include "cuteafd_native.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string last_native_error() {
  char buf[512] = {};
  if (cuteafd_last_error(buf, sizeof(buf)) == CUTEAFD_STATUS_OK) {
    return std::string(buf);
  }
  return "<unavailable>";
}

[[noreturn]] void fail_test(const std::string& message) {
  std::cerr << "FAIL: " << message << "\n";
  std::exit(1);
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    fail_test(message);
  }
}

void require_cuda(cudaError_t err, const char* action) {
  if (err != cudaSuccess) {
    fail_test(std::string(action) + " failed: " + cudaGetErrorString(err));
  }
}

void require_driver(CUresult res, const char* action) {
  if (res != CUDA_SUCCESS) {
    const char* name = nullptr;
    (void)cuGetErrorName(res, &name);
    fail_test(std::string(action) + " failed: CUDA " + std::to_string(static_cast<int>(res)) +
              " (" + (name ? name : "unknown") + ")");
  }
}

void require_status(cuteafd_status_t status, const char* action) {
  if (status != CUTEAFD_STATUS_OK) {
    fail_test(std::string(action) + " returned status " +
              std::to_string(static_cast<int>(status)) + ": " + last_native_error());
  }
}

size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

struct EndpointGuard {
  void* handle = nullptr;

  EndpointGuard(const char* dev_name, uint32_t port, uint32_t gid_index) {
    cuteafd_rdma_rc_endpoint_info_t info = {};
    const cuteafd_status_t status = cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags(
        dev_name, port, gid_index, 1, 4096, 4096, 4096, 4096, 8, 8, 2,
        CUTEAFD_HOST_BUFFER_FLAG_NONE, &info);
    require_status(status, "cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags");
    require(info.handle != nullptr, "RDMA RC endpoint handle is null");
    handle = info.handle;
  }

  EndpointGuard(const EndpointGuard&) = delete;
  EndpointGuard& operator=(const EndpointGuard&) = delete;

  ~EndpointGuard() {
    if (handle != nullptr) {
      const cuteafd_status_t status = cuteafd_rdma_rc_endpoint_destroy(handle);
      if (status != CUTEAFD_STATUS_OK) {
        std::cerr << "warning: cuteafd_rdma_rc_endpoint_destroy failed: "
                  << last_native_error() << "\n";
      }
    }
  }
};

struct DeviceBufferGuard {
  cuteafd_device_buffer_t raw = {};
  void* aligned_ptr = nullptr;
  size_t aligned_bytes = 0;

  DeviceBufferGuard(int device_id, size_t bytes, size_t host_page) {
    int previous = -1;
    (void)cudaGetDevice(&previous);
    require_cuda(cudaSetDevice(device_id), "cudaSetDevice(alloc)");
    require_cuda(cudaFree(nullptr), "cudaFree(0)");
    aligned_bytes = align_up(bytes, host_page);
    const size_t raw_bytes = aligned_bytes + host_page;
    require_status(
        cuteafd_alloc_device_buffer(raw_bytes, &raw, CUTEAFD_MEMORY_KIND_WORKSPACE,
                                    "dmabuf-ctx-selftest"),
        "cuteafd_alloc_device_buffer");
    aligned_ptr = reinterpret_cast<void*>(
        align_up(reinterpret_cast<uintptr_t>(raw.ptr), host_page));
    if (previous >= 0 && previous != device_id) {
      require_cuda(cudaSetDevice(previous), "cudaSetDevice(restore)");
    }
  }

  DeviceBufferGuard(const DeviceBufferGuard&) = delete;
  DeviceBufferGuard& operator=(const DeviceBufferGuard&) = delete;

  ~DeviceBufferGuard() {
    if (raw.ptr != nullptr) {
      (void)cuteafd_free_device_buffer(&raw);
    }
  }
};

struct RdmaTarget {
  std::string device_name;
  uint32_t port = 1;
  uint32_t gid_index = 0;
  void* arena_ctx = nullptr;
  bool found = false;

  ~RdmaTarget() {
    if (arena_ctx != nullptr) {
      (void)cuteafd_remote_arena_close(arena_ctx);
    }
  }
};

RdmaTarget discover_rdma_target() {
  RdmaTarget target;
  cuteafd_rdma_device_info_t rdma_info = {};
  if (cuteafd_rdma_device_info(&rdma_info) != CUTEAFD_STATUS_OK ||
      rdma_info.rdma_enabled == 0 || rdma_info.device_count <= 0) {
    return target;
  }
  target.device_name = rdma_info.first_device_name;
  for (uint32_t gid = 0; gid < 16; ++gid) {
    cuteafd_remote_arena_caps_t caps = {};
    void* ctx = nullptr;
    if (cuteafd_remote_arena_open(target.device_name.c_str(), target.port, gid, &caps, &ctx) ==
        CUTEAFD_STATUS_OK) {
      target.gid_index = gid;
      target.arena_ctx = ctx;
      target.found = true;
      return target;
    }
  }
  // Fall back to any queryable GID for RC endpoint testing even if RoCEv2 link is down.
  for (uint32_t gid = 0; gid < 16; ++gid) {
    cuteafd_rdma_rc_endpoint_info_t info = {};
    if (cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags(
            target.device_name.c_str(), target.port, gid, 1, 4096, 4096, 4096, 4096, 8, 8, 2,
            CUTEAFD_HOST_BUFFER_FLAG_NONE, &info) == CUTEAFD_STATUS_OK) {
      (void)cuteafd_rdma_rc_endpoint_destroy(info.handle);
      target.gid_index = gid;
      target.found = true;
      return target;
    }
  }
  return target;
}

void test_fresh_thread_device0_registration(const RdmaTarget& rdma,
                                            const DeviceBufferGuard& dev0,
                                            size_t host_page) {
  EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
  void* const interior_ptr = static_cast<unsigned char*>(dev0.aligned_ptr) + 256;
  const size_t interior_bytes = std::min<size_t>(64 * 1024, dev0.aligned_bytes - host_page);

  std::thread worker([&]() {
    CUcontext cur = reinterpret_cast<CUcontext>(0x1);
    require_driver(cuCtxGetCurrent(&cur), "fresh thread initial cuCtxGetCurrent");
    require(cur == nullptr, "fresh OS thread unexpectedly had a bound CUcontext");

    // 1. Exact #878 path: register_device_region on device 0 from fresh thread.
    uint32_t region0 = UINT32_MAX;
    require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                       ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, &region0),
                   "fresh-thread register_device_region(dev0 aligned)");
    require(region0 == 0, "expected first region index 0");
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after register_device_region(aligned)");
    require(cur == nullptr, "register_device_region leaked a bound CUcontext on fresh thread");

    // 2. Interior sub-page slice (RequestPlane / local_client pattern).
    uint32_t region1 = UINT32_MAX;
    require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                       ep.handle, interior_ptr, interior_bytes, &region1),
                   "fresh-thread register_device_region(dev0 interior)");
    require(region1 == 1, "expected second region index 1");
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after register_device_region(interior)");
    require(cur == nullptr, "register_device_region(interior) leaked a bound CUcontext");

    // 3. set_recv_landing on device 0 from fresh thread.
    require_status(cuteafd_rdma_rc_endpoint_set_recv_landing(
                       ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, 64, dev0.aligned_bytes),
                   "fresh-thread set_recv_landing(dev0)");
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after set_recv_landing");
    require(cur == nullptr, "set_recv_landing leaked a bound CUcontext on fresh thread");
    require_status(cuteafd_rdma_rc_endpoint_set_recv_landing(ep.handle, nullptr, 0, 0, 0),
                   "clear recv_landing");

    // 4. RemoteArena device registration on device 0 from fresh thread.
    if (rdma.arena_ctx != nullptr) {
      uint32_t arena_region = UINT32_MAX;
      uint32_t lkey = 0;
      require_status(cuteafd_remote_arena_register_device(
                         rdma.arena_ctx, dev0.aligned_ptr, dev0.aligned_bytes, 0,
                         &arena_region, &lkey),
                     "fresh-thread remote_arena_register_device(dev0)");
      require(lkey != 0, "remote_arena_register_device returned zero lkey");
      require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after remote_arena_register_device");
      require(cur == nullptr, "remote_arena_register_device leaked a bound CUcontext");
      require_status(cuteafd_remote_arena_deregister(rdma.arena_ctx, arena_region),
                     "remote_arena_deregister(dev0)");
    }
  });
  worker.join();
  std::cout << "PASS: fresh-thread device-0 registration (region, interior, landing, remote_arena)\n";
}

void test_lazy_runtime_device_selection(const RdmaTarget& rdma,
                                        const DeviceBufferGuard& dev0) {
  EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
  std::thread worker([&]() {
    require_cuda(cudaSetDevice(0), "lazy cudaSetDevice(0)");
    CUcontext before = nullptr;
    require_driver(cuCtxGetCurrent(&before), "cuCtxGetCurrent after lazy cudaSetDevice(0)");

    uint32_t region = UINT32_MAX;
    require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                       ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, &region),
                   "lazy cudaSetDevice(0) register_device_region");

    CUcontext after = reinterpret_cast<CUcontext>(0x1);
    require_driver(cuCtxGetCurrent(&after), "cuCtxGetCurrent after lazy-device registration");
    require(after == before, "lazy cudaSetDevice(0) thread context changed unexpectedly");
    int dev_after = -1;
    require_cuda(cudaGetDevice(&dev_after), "cudaGetDevice after lazy-device registration");
    require(dev_after == 0, "cudaGetDevice changed after lazy-device registration");
  });
  worker.join();
  std::cout << "PASS: lazy cudaSetDevice(0) registration preserves driver/runtime state\n";
}

void test_non_primary_context_preservation_and_ownership(const RdmaTarget& rdma,
                                                         const DeviceBufferGuard& dev0,
                                                         size_t host_page) {
  std::thread worker([&]() {
    CUdevice driver_dev = 0;
    require_driver(cuDeviceGet(&driver_dev, 0), "cuDeviceGet(0)");
    CUcontext foreign = nullptr;
#if CUDA_VERSION >= 13000
    const CUresult created = cuCtxCreate(&foreign, nullptr, 0, driver_dev);
#else
    const CUresult created = cuCtxCreate(&foreign, 0, driver_dev);
#endif
    if (created == CUDA_ERROR_NOT_SUPPORTED) {
      std::cout << "SKIP-SUBTEST: device 0 does not support a second CUDA context\n";
      return;
    }
    require_driver(created, "cuCtxCreate(foreign)");

    CUcontext cur = nullptr;
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent(foreign)");
    require(cur == foreign, "expected foreign CUcontext to be current");

    // 1. Register primary-context dev0 buffer while foreign context is current.
    {
      EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
      uint32_t region = UINT32_MAX;
      require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                         ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, &region),
                     "foreign-ctx thread register_device_region(primary dev0)");
      require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after foreign-ctx registration");
      require(cur == foreign, "foreign CUcontext was not restored after registration");

      // Error path while foreign context is current must also restore foreign context.
      void* const misaligned = static_cast<unsigned char*>(dev0.aligned_ptr) + 16;
      const cuteafd_status_t err_status = cuteafd_rdma_rc_endpoint_set_recv_landing(
          ep.handle, misaligned, host_page, 64, host_page);
      require(err_status == CUTEAFD_STATUS_INVALID_ARGUMENT,
              "expected INVALID_ARGUMENT for misaligned recv_landing");
      require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after foreign-ctx error path");
      require(cur == foreign, "foreign CUcontext was not restored after error path");
    }

    // 2. Allocate inside foreign context, register from a brand-new OS thread.
    const size_t bytes = 256 * 1024;
    CUdeviceptr foreign_raw = 0;
    require_driver(cuMemAlloc(&foreign_raw, bytes + host_page), "cuMemAlloc(foreign)");
    void* const foreign_aligned = reinterpret_cast<void*>(
        align_up(static_cast<uintptr_t>(foreign_raw), host_page));
    {
      EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
      std::thread fresh([&]() {
        CUcontext fresh_ctx = reinterpret_cast<CUcontext>(0x1);
        require_driver(cuCtxGetCurrent(&fresh_ctx), "fresh thread for foreign alloc initial ctx");
        require(fresh_ctx == nullptr, "fresh thread for foreign alloc had non-null ctx");
        uint32_t region = UINT32_MAX;
        require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                           ep.handle, foreign_aligned, bytes, &region),
                       "fresh-thread register_device_region(foreign alloc)");
        require_driver(cuCtxGetCurrent(&fresh_ctx), "fresh thread for foreign alloc post ctx");
        require(fresh_ctx == nullptr, "fresh thread leaked foreign CUcontext");
      });
      fresh.join();
    }
    require_driver(cuMemFree(foreign_raw), "cuMemFree(foreign)");

    CUcontext popped = nullptr;
    require_driver(cuCtxPopCurrent(&popped), "cuCtxPopCurrent(foreign)");
    require(popped == foreign, "unexpected popped foreign context");
    require_driver(cuCtxDestroy(foreign), "cuCtxDestroy(foreign)");
    std::cout << "PASS: non-primary CUcontext preservation and fresh-thread registration\n";
  });
  worker.join();
}

void test_vmm_allocation_fresh_thread(const RdmaTarget& rdma, size_t host_page) {
  CUdevice dev = 0;
  require_driver(cuDeviceGet(&dev, 0), "cuDeviceGet(0) for VMM");
  int vmm_supported = 0;
  require_driver(cuDeviceGetAttribute(
                     &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev),
                 "cuDeviceGetAttribute(VMM)");
  if (!vmm_supported) {
    std::cout << "SKIP-SUBTEST: device 0 does not support CUDA VMM\n";
    return;
  }

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  size_t gran = 0;
  require_driver(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity(VMM)");
  const size_t map_bytes = align_up(std::max<size_t>(gran, 2 * 1024 * 1024),
                                    std::max(gran, host_page));
  CUmemGenericAllocationHandle handle = 0;
  const CUresult create_res = cuMemCreate(&handle, map_bytes, &prop, 0);
  if (create_res == CUDA_ERROR_NOT_SUPPORTED) {
    std::cout << "SKIP-SUBTEST: VMM gpuDirectRDMACapable allocation not supported\n";
    return;
  }
  require_driver(create_res, "cuMemCreate(VMM)");
  CUdeviceptr va = 0;
  require_driver(cuMemAddressReserve(&va, map_bytes, gran, 0, 0), "cuMemAddressReserve(VMM)");
  require_driver(cuMemMap(va, map_bytes, 0, handle, 0), "cuMemMap(VMM)");
  CUmemAccessDesc access = {};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = 0;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(va, map_bytes, &access, 1), "cuMemSetAccess(VMM)");

  // Destroy endpoint MR strictly before unmapping/releasing VMM storage.
  {
    EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
    std::thread fresh([&]() {
      CUcontext cur = reinterpret_cast<CUcontext>(0x1);
      require_driver(cuCtxGetCurrent(&cur), "fresh thread VMM initial ctx");
      require(cur == nullptr, "fresh thread VMM had non-null initial ctx");

      // VMM ranges have no owning CUcontext; register_device_dmabuf must fall
      // back to cuDevicePrimaryCtxRetain, push, export, pop, and release.
      uint32_t region = UINT32_MAX;
      require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                         ep.handle, reinterpret_cast<void*>(va), map_bytes, &region),
                     "fresh-thread register_device_region(VMM)");
      require_driver(cuCtxGetCurrent(&cur), "fresh thread VMM post ctx");
      require(cur == nullptr, "fresh thread VMM leaked a bound CUcontext");
    });
    fresh.join();
  }

  require_driver(cuMemUnmap(va, map_bytes), "cuMemUnmap(VMM)");
  require_driver(cuMemAddressFree(va, map_bytes), "cuMemAddressFree(VMM)");
  require_driver(cuMemRelease(handle), "cuMemRelease(VMM)");
  std::cout << "PASS: VMM allocation fresh-thread registration (primary-ctx retain/release)\n";
}

void test_error_paths_preserve_fresh_thread_context(const RdmaTarget& rdma,
                                                    const DeviceBufferGuard& dev0,
                                                    size_t host_page) {
  EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);
  std::vector<unsigned char> pageable_host(host_page * 2, 0x5a);
  void* pinned_host = nullptr;
  require_cuda(cudaHostAlloc(&pinned_host, host_page * 2, cudaHostAllocPortable),
               "cudaHostAlloc(negative test)");

  std::thread fresh([&]() {
    CUcontext cur = reinterpret_cast<CUcontext>(0x1);
    require_driver(cuCtxGetCurrent(&cur), "error-path fresh thread initial ctx");
    require(cur == nullptr, "error-path fresh thread had non-null initial ctx");

    // 1. Misaligned device pointer fails in register_device_dmabuf_current while context is pushed.
    void* const misaligned = static_cast<unsigned char*>(dev0.aligned_ptr) + 16;
    cuteafd_status_t st = cuteafd_rdma_rc_endpoint_set_recv_landing(
        ep.handle, misaligned, host_page, 64, host_page);
    require(st == CUTEAFD_STATUS_INVALID_ARGUMENT,
            "expected INVALID_ARGUMENT for misaligned device pointer");
    require(last_native_error().find("not host-page aligned") != std::string::npos,
            "unexpected misaligned error message: " + last_native_error());
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after misaligned failure");
    require(cur == nullptr, "misaligned failure leaked CUcontext on fresh thread");

    // 2. Pageable host pointer rejected as non-device memory.
    uint32_t region = UINT32_MAX;
    st = cuteafd_rdma_rc_endpoint_register_device_region(
        ep.handle, pageable_host.data(), host_page, &region);
    require(st == CUTEAFD_STATUS_INVALID_ARGUMENT,
            "expected INVALID_ARGUMENT for pageable host pointer");
    require(last_native_error().find("not device memory") != std::string::npos,
            "unexpected pageable host error message: " + last_native_error());
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after pageable host failure");
    require(cur == nullptr, "pageable host failure leaked CUcontext on fresh thread");

    // 3. Pinned host pointer (cudaHostAlloc) rejected as non-device memory.
    st = cuteafd_rdma_rc_endpoint_register_device_region(
        ep.handle, pinned_host, host_page, &region);
    require(st == CUTEAFD_STATUS_INVALID_ARGUMENT,
            "expected INVALID_ARGUMENT for pinned host pointer");
    require(last_native_error().find("not device memory") != std::string::npos,
            "unexpected pinned host error message: " + last_native_error());
    require_driver(cuCtxGetCurrent(&cur), "cuCtxGetCurrent after pinned host failure");
    require(cur == nullptr, "pinned host failure leaked CUcontext on fresh thread");
  });
  fresh.join();
  require_cuda(cudaFreeHost(pinned_host), "cudaFreeHost(negative test)");
  std::cout << "PASS: error paths preserve fresh-thread null context and error text\n";
}

void test_cross_device_context_preservation(const RdmaTarget& rdma,
                                            const DeviceBufferGuard& dev0,
                                            size_t host_page) {
  DeviceBufferGuard dev1(1, 2 * 1024 * 1024, host_page);
  EndpointGuard ep(rdma.device_name.c_str(), rdma.port, rdma.gid_index);

  // 1. Fresh thread registers device-1 buffer and stays context-free.
  {
    std::thread fresh([&]() {
      CUcontext cur = reinterpret_cast<CUcontext>(0x1);
      require_driver(cuCtxGetCurrent(&cur), "fresh dev1 initial ctx");
      require(cur == nullptr, "fresh dev1 thread had non-null initial ctx");
      uint32_t region = UINT32_MAX;
      require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                         ep.handle, dev1.aligned_ptr, dev1.aligned_bytes, &region),
                     "fresh-thread register_device_region(dev1)");
      require_driver(cuCtxGetCurrent(&cur), "fresh dev1 post ctx");
      require(cur == nullptr, "fresh dev1 registration leaked CUcontext");
    });
    fresh.join();
  }

  // 2. Fresh thread with lazy cudaSetDevice(1) registers dev0 buffer without perturbing device 1.
  {
    std::thread lazy([&]() {
      require_cuda(cudaSetDevice(1), "lazy cudaSetDevice(1)");
      CUcontext before = nullptr;
      require_driver(cuCtxGetCurrent(&before), "lazy dev1 initial ctx");
      uint32_t region = UINT32_MAX;
      require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                         ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, &region),
                     "lazy-dev1 register_device_region(dev0)");
      CUcontext after = reinterpret_cast<CUcontext>(0x1);
      require_driver(cuCtxGetCurrent(&after), "lazy dev1 post ctx");
      require(after == before, "lazy dev1 driver context changed");
      int dev_after = -1;
      require_cuda(cudaGetDevice(&dev_after), "lazy dev1 cudaGetDevice");
      require(dev_after == 1, "lazy dev1 runtime device changed");
    });
    lazy.join();
  }

  // 3. Thread with active device-1 context registers dev0 buffer and restores device-1 context.
  {
    std::thread active([&]() {
      require_cuda(cudaSetDevice(1), "active cudaSetDevice(1)");
      require_cuda(cudaFree(nullptr), "active dev1 cudaFree(0)");
      CUcontext ctx1 = nullptr;
      require_driver(cuCtxGetCurrent(&ctx1), "active dev1 cuCtxGetCurrent");
      require(ctx1 != nullptr, "expected non-null dev1 primary context");

      uint32_t region = UINT32_MAX;
      require_status(cuteafd_rdma_rc_endpoint_register_device_region(
                         ep.handle, dev0.aligned_ptr, dev0.aligned_bytes, &region),
                     "active-dev1 register_device_region(dev0)");
      CUcontext after = nullptr;
      require_driver(cuCtxGetCurrent(&after), "active dev1 post ctx");
      require(after == ctx1, "active dev1 CUcontext was not restored");
      int dev_after = -1;
      require_cuda(cudaGetDevice(&dev_after), "active dev1 cudaGetDevice");
      require(dev_after == 1, "active dev1 runtime device changed");

      // Error path must also restore ctx1.
      void* const misaligned = static_cast<unsigned char*>(dev0.aligned_ptr) + 16;
      const cuteafd_status_t st = cuteafd_rdma_rc_endpoint_set_recv_landing(
          ep.handle, misaligned, host_page, 64, host_page);
      require(st == CUTEAFD_STATUS_INVALID_ARGUMENT,
              "expected INVALID_ARGUMENT for cross-device misaligned landing");
      require_driver(cuCtxGetCurrent(&after), "active dev1 post-error ctx");
      require(after == ctx1, "active dev1 CUcontext was not restored after error");
    });
    active.join();
  }
  std::cout << "PASS: multi-GPU cross-device registration and context restoration\n";
}

// A cudaMalloc under 2 MiB may start inside a host page of a shared block. The
// probe must land there anyway, whatever was allocated before it (#1715).
void test_landing_probe_with_unaligned_allocator(const RdmaTarget& rdma, size_t host_page) {
  if (rdma.arena_ctx == nullptr) {
    std::cout << "SKIP-SUBTEST: no RDMA link for the landing probe's loopback\n";
    return;
  }
  require_cuda(cudaSetDevice(0), "cudaSetDevice(landing probe)");
  std::string failures;
  // The last size is not whole pages: the probe registers the pages that hold it.
  for (const size_t bytes : {size_t{1} << 20, size_t{64} << 10, (size_t{64} << 10) + 100}) {
    const auto page_offset = [&]() {
      void* plain = nullptr;
      require_cuda(cudaMalloc(&plain, bytes), "cudaMalloc(plain)");
      const size_t offset = reinterpret_cast<uintptr_t>(plain) % host_page;
      require_cuda(cudaFree(plain), "cudaFree(plain)");
      return offset;
    };
    // Shift the allocator with small live allocations until a plain request is unaligned.
    std::vector<void*> spacers;
    while (page_offset() == 0 && spacers.size() < 4096) {
      void* spacer = nullptr;
      require_cuda(cudaMalloc(&spacer, 512), "cudaMalloc(spacer)");
      spacers.push_back(spacer);
    }
    const size_t offset = page_offset();
    require(offset != 0, "a plain " + std::to_string(bytes) +
                             "-byte cudaMalloc stayed page aligned; this test proves nothing");
    cuteafd_rdma_gpu_landing_probe_t probe = {};
    const cuteafd_status_t status = cuteafd_rdma_gpu_landing_probe(
        rdma.device_name.c_str(), rdma.port, rdma.gid_index, bytes, 1, &probe);
    const bool usable = status == CUTEAFD_STATUS_OK && probe.registered == 1;
    std::cout << "landing probe: bytes=" << bytes << " spacers=" << spacers.size()
              << " plain cudaMalloc page offset=" << offset << " usable=" << usable << " ("
              << probe.status << ")\n";
    if (!usable) failures += " " + std::to_string(bytes);
    for (void* spacer : spacers) require_cuda(cudaFree(spacer), "cudaFree(spacer)");
  }
  require(failures.empty(), "landing probe unusable at bytes:" + failures);
  std::cout << "PASS: landing probe lands with an unaligned allocator\n";
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t count_err = cudaGetDeviceCount(&device_count);
  if (count_err == cudaErrorNoDevice || count_err == cudaErrorInsufficientDriver ||
      device_count <= 0) {
    std::cout << "SKIP: no CUDA device available\n";
    return 77;
  }
  require_cuda(count_err, "cudaGetDeviceCount");

  require_driver(cuInit(0), "cuInit(0)");
  CUdevice dev0_handle = 0;
  require_driver(cuDeviceGet(&dev0_handle, 0), "cuDeviceGet(0)");
  int dma_buf_supported = 0;
  require_driver(cuDeviceGetAttribute(
                     &dma_buf_supported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev0_handle),
                 "cuDeviceGetAttribute(DMA_BUF_SUPPORTED)");
  if (!dma_buf_supported) {
    std::cout << "SKIP: CUDA device 0 does not support dma-buf\n";
    return 77;
  }

  const RdmaTarget rdma = discover_rdma_target();
  if (!rdma.found) {
    std::cout << "SKIP: no usable RDMA device available\n";
    return 77;
  }

  const long page_long = sysconf(_SC_PAGESIZE);
  require(page_long > 0, "sysconf(_SC_PAGESIZE) failed");
  const size_t host_page = static_cast<size_t>(page_long);

  std::cout << "Running cuda_dmabuf_context_selftest on " << rdma.device_name
            << " port=" << rdma.port << " gid=" << rdma.gid_index
            << " cuda_devices=" << device_count
            << " remote_arena=" << (rdma.arena_ctx != nullptr ? "yes" : "no") << "\n";

  DeviceBufferGuard dev0(0, 2 * 1024 * 1024, host_page);
  test_fresh_thread_device0_registration(rdma, dev0, host_page);
  test_lazy_runtime_device_selection(rdma, dev0);
  test_non_primary_context_preservation_and_ownership(rdma, dev0, host_page);
  test_vmm_allocation_fresh_thread(rdma, host_page);
  test_error_paths_preserve_fresh_thread_context(rdma, dev0, host_page);
  test_landing_probe_with_unaligned_allocator(rdma, host_page);
  if (device_count >= 2) {
    test_cross_device_context_preservation(rdma, dev0, host_page);
  } else {
    std::cout << "NOTE: single visible GPU; multi-GPU cross-device subtest skipped\n";
  }

  std::cout << "cuteafd_cuda_dmabuf_context_selftest passed\n";
  return 0;
}
