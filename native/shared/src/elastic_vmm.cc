#include "cuteafd_elastic_vmm.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if CUTEAFD_NATIVE_ENABLE_CUDA
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

namespace {

thread_local std::string g_elastic_vmm_last_error;

cuteafd_status_t ok() {
  g_elastic_vmm_last_error.clear();
  return CUTEAFD_STATUS_OK;
}

cuteafd_status_t fail(cuteafd_status_t status, const std::string& msg) {
  g_elastic_vmm_last_error = msg;
  return status;
}

#if CUTEAFD_NATIVE_ENABLE_CUDA
const char* cu_err_name(CUresult r) {
  const char* name = nullptr;
  if (cuGetErrorName(r, &name) == CUDA_SUCCESS && name != nullptr) {
    return name;
  }
  return "UNKNOWN_CU_RESULT";
}

cuteafd_status_t fail_cu(const char* action, CUresult r) {
  return fail(CUTEAFD_STATUS_INTERNAL_ERROR,
              std::string(action) + " failed (" + cu_err_name(r) +
                  ", code=" + std::to_string(static_cast<int>(r)) + ")");
}

cuteafd_status_t fail_cuda(const char* action, cudaError_t err) {
  return fail(CUTEAFD_STATUS_INTERNAL_ERROR,
              std::string(action) + " failed (" + cudaGetErrorString(err) + ")");
}

struct SlabRecord {
  CUmemGenericAllocationHandle phys_handle = 0;
  cuteafd_elastic_vmm_slab_state_t state = CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED;
  bool kv_mapped = false;
  bool kv_dummy_ro_confirmed = false;
  bool test_unmapped_trap = false;
  int64_t owner_slot = -1;  // -1 = primary/none, >=0 = sidecar slot_id
};

struct PlaneRecord {
  size_t bytes = 0;
  size_t num_slabs = 0;
  CUdeviceptr kv_va = 0;
  std::vector<SlabRecord> slabs;
};

struct SidecarSlot {
  uint32_t slot_id = 0;
  size_t bytes = 0;
  CUdeviceptr sidecar_va = 0;
  bool faulted = false;
  std::vector<uint8_t> sidecar_slot_mapped;
  std::vector<cuteafd_elastic_vmm_slab_id_t> lent_slabs;
};

struct FaultInjectionConfig {
  int32_t primary_step = CUTEAFD_ELASTIC_STEP_NONE;
  uint32_t primary_nth_call = 0;
  int32_t rollback_step = CUTEAFD_ELASTIC_STEP_NONE;
  uint32_t rollback_nth_call = 0;
  uint32_t primary_seen = 0;
  uint32_t rollback_seen = 0;
};

#endif

}  // namespace

struct cuteafd_elastic_vmm_pool {
#if CUTEAFD_NATIVE_ENABLE_CUDA
  mutable std::mutex mu;
  int32_t device_id = -1;
  size_t slab_bytes = 0;
  CUmemGenericAllocationHandle dummy_handle = 0;
  CUdeviceptr dummy_probe_va = 0;
  int32_t single_range_unmap_supported = 0;
  std::vector<PlaneRecord> planes;
  std::unordered_map<uint32_t, SidecarSlot> sidecars;
  FaultInjectionConfig fault_cfg;
#else
  int placeholder = 0;
#endif
};

#if CUTEAFD_NATIVE_ENABLE_CUDA
namespace {

bool should_inject_fault(
    cuteafd_elastic_vmm_pool_t* pool,
    uint64_t flags,
    int32_t step,
    bool in_rollback) {
  if ((flags & CUTEAFD_ELASTIC_VMM_FLAG_TEST_FAULT_INJECT) == 0) {
    return false;
  }
  if (!in_rollback) {
    if (pool->fault_cfg.primary_step == step && pool->fault_cfg.primary_nth_call > 0) {
      ++pool->fault_cfg.primary_seen;
      return pool->fault_cfg.primary_seen == pool->fault_cfg.primary_nth_call;
    }
    return false;
  }
  if (pool->fault_cfg.rollback_step == step && pool->fault_cfg.rollback_nth_call > 0) {
    ++pool->fault_cfg.rollback_seen;
    return pool->fault_cfg.rollback_seen == pool->fault_cfg.rollback_nth_call;
  }
  return false;
}

CUdeviceptr slab_kv_va(const cuteafd_elastic_vmm_pool_t* pool, cuteafd_elastic_vmm_slab_id_t id) {
  return pool->planes[id.plane].kv_va + static_cast<size_t>(id.slab) * pool->slab_bytes;
}

SlabRecord& slab_rec(cuteafd_elastic_vmm_pool_t* pool, cuteafd_elastic_vmm_slab_id_t id) {
  return pool->planes[id.plane].slabs[id.slab];
}

const SlabRecord& slab_rec_const(const cuteafd_elastic_vmm_pool_t* pool,
                                 cuteafd_elastic_vmm_slab_id_t id) {
  return pool->planes[id.plane].slabs[id.slab];
}

CUmemAccessDesc make_access(int32_t device_id, CUmemAccess_flags access_flags) {
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device_id;
  desc.flags = access_flags;
  return desc;
}

// Attempt to place a slab's primary KV VA onto confirmed dummy_zero_handle (PROT_READ) and
// mark it QuarantinedDummyRo. If ANY step fails, marks the slab UnbackedHole so
// verify_no_kv_va_holes_locked triggers fail-stop immediately.
void quarantine_slab_to_dummy_ro_locked(
    cuteafd_elastic_vmm_pool_t* pool,
    cuteafd_elastic_vmm_slab_id_t id,
    uint64_t flags) {
  SlabRecord& rec = slab_rec(pool, id);
  const CUdeviceptr va = slab_kv_va(pool, id);

  // Already confirmed DummyRo (with KV VA mapped to dummy_zero_handle)?
  if (rec.kv_mapped && rec.kv_dummy_ro_confirmed) {
    rec.state = CUTEAFD_ELASTIC_SLAB_QUARANTINED_DUMMY_RO;
    rec.test_unmapped_trap = false;
    rec.owner_slot = -1;
    return;
  }

  // If KV VA currently holds some other mapping (e.g. dirty RW or unconfirmed dummy), unmap it first.
  if (rec.kv_mapped) {
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_KV, true) ||
        cuMemUnmap(va, pool->slab_bytes) != CUDA_SUCCESS) {
      rec.state = CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE;
      rec.kv_dummy_ro_confirmed = false;
      rec.owner_slot = -1;
      return;
    }
    rec.kv_mapped = false;
    rec.kv_dummy_ro_confirmed = false;
    rec.state = CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED;
  }

  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_MAP_DUMMY, true) ||
      cuMemMap(va, pool->slab_bytes, 0, pool->dummy_handle, 0) != CUDA_SUCCESS) {
    rec.state = CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE;
    rec.kv_dummy_ro_confirmed = false;
    rec.owner_slot = -1;
    return;
  }
  rec.kv_mapped = true;

  const CUmemAccessDesc ro = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READ);
  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ACCESS_DUMMY, true) ||
      cuMemSetAccess(va, pool->slab_bytes, &ro, 1) != CUDA_SUCCESS) {
    rec.state = CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE;
    rec.kv_dummy_ro_confirmed = false;
    rec.owner_slot = -1;
    return;
  }

  rec.kv_dummy_ro_confirmed = true;
  rec.state = CUTEAFD_ELASTIC_SLAB_QUARANTINED_DUMMY_RO;
  rec.test_unmapped_trap = false;
  rec.owner_slot = -1;
}

cuteafd_status_t verify_no_kv_va_holes_locked(
    const cuteafd_elastic_vmm_pool_t* pool,
    uint64_t flags) {
  const bool allow_unmapped_trap =
      (flags & CUTEAFD_ELASTIC_VMM_FLAG_TEST_UNMAPPED_LENT_TRAP) != 0;
  for (size_t r = 0; r < pool->planes.size(); ++r) {
    const PlaneRecord& plane = pool->planes[r];
    for (size_t s = 0; s < plane.slabs.size(); ++s) {
      const SlabRecord& rec = plane.slabs[s];
      bool safe = false;
      switch (rec.state) {
        case CUTEAFD_ELASTIC_SLAB_KV_RW:
          safe = rec.kv_mapped && !rec.test_unmapped_trap;
          break;
        case CUTEAFD_ELASTIC_SLAB_DUMMY_RO:
        case CUTEAFD_ELASTIC_SLAB_QUARANTINED_DUMMY_RO:
          safe = rec.kv_mapped && rec.kv_dummy_ro_confirmed && !rec.test_unmapped_trap;
          break;
        case CUTEAFD_ELASTIC_SLAB_SIDECAR_RW:
          if (rec.test_unmapped_trap) {
            safe = allow_unmapped_trap && !rec.kv_mapped;
          } else {
            safe = rec.kv_mapped && rec.kv_dummy_ro_confirmed;
          }
          break;
        case CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED:
        case CUTEAFD_ELASTIC_SLAB_SIDECAR_UNMAPPED:
        case CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW:
        case CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE:
        default:
          safe = false;
          break;
      }
      if (!safe) {
        return fail(CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP,
                    "primary KV VA hole or un-scrubbed slab detected at plane=" +
                        std::to_string(r) + " slab=" + std::to_string(s) +
                        " state=" + std::to_string(static_cast<int>(rec.state)));
      }
    }
  }
  return CUTEAFD_STATUS_OK;
}

cuteafd_status_t fence_streams_locked(
    cuteafd_elastic_vmm_pool_t* pool,
    void* const* fence_streams,
    size_t n_streams,
    uint64_t flags) {
  if (fence_streams == nullptr && n_streams > 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic VMM fence_streams is null with n_streams > 0");
  }
  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_FENCE, false)) {
    return fail(CUTEAFD_STATUS_INTERNAL_ERROR, "injected fault at VMM fence step");
  }
  for (size_t i = 0; i < n_streams; ++i) {
    // Note: nullptr is the CUDA default stream and MUST be synchronized, never skipped.
    const cudaError_t err =
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(fence_streams[i]));
    if (err != cudaSuccess) {
      return fail_cuda("cudaStreamSynchronize(elastic VMM fence)", err);
    }
  }
  return CUTEAFD_STATUS_OK;
}

std::vector<std::pair<cuteafd_elastic_vmm_slab_id_t, uint32_t>> build_plane_slab_runs(
    const std::vector<cuteafd_elastic_vmm_slab_id_t>& slabs,
    bool coalesce) {
  std::vector<std::pair<cuteafd_elastic_vmm_slab_id_t, uint32_t>> runs;
  if (slabs.empty()) {
    return runs;
  }
  if (!coalesce) {
    runs.reserve(slabs.size());
    for (const auto& id : slabs) {
      runs.emplace_back(id, 1u);
    }
    return runs;
  }
  std::vector<cuteafd_elastic_vmm_slab_id_t> sorted = slabs;
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
    return (a.plane != b.plane) ? (a.plane < b.plane) : (a.slab < b.slab);
  });
  cuteafd_elastic_vmm_slab_id_t run_start = sorted[0];
  uint32_t run_len = 1;
  for (size_t i = 1; i < sorted.size(); ++i) {
    if (sorted[i].plane == run_start.plane && sorted[i].slab == run_start.slab + run_len) {
      ++run_len;
    } else {
      runs.emplace_back(run_start, run_len);
      run_start = sorted[i];
      run_len = 1;
    }
  }
  runs.emplace_back(run_start, run_len);
  return runs;
}

// Reverse-order unwind for a failed lend operation.
// Every slab restored to KvRw undergoes cudaMemsetAsync(0) + cudaStreamSynchronize(zero_scrub_stream)
// BEFORE being marked KvRw; if restore or scrub fails, the slab is remapped to confirmed DummyRo
// and marked QuarantinedDummyRo. Finally verifies zero primary KV VA holes.
cuteafd_status_t rollback_failed_lend_locked(
    cuteafd_elastic_vmm_pool_t* pool,
    SidecarSlot& slot,
    const std::vector<cuteafd_elastic_vmm_slab_id_t>& slabs,
    const std::vector<uint8_t>& sidecar_mapped,
    void* zero_scrub_stream,
    uint64_t flags,
    cuteafd_status_t original_status,
    const std::string& original_msg) {
  std::vector<uint8_t> sidecar_still_aliased(slabs.size(), 0);
  // 1. Reverse-order unmap any partial sidecar VA mappings first so physical handles are not aliased.
  for (size_t idx = slabs.size(); idx-- > 0;) {
    if (!sidecar_mapped[idx]) {
      continue;
    }
    const CUdeviceptr sva = slot.sidecar_va + idx * pool->slab_bytes;
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_SIDECAR, true) ||
        cuMemUnmap(sva, pool->slab_bytes) != CUDA_SUCCESS) {
      sidecar_still_aliased[idx] = 1;
      slot.sidecar_slot_mapped[idx] = 1;
      slot.faulted = true;
    } else {
      slot.sidecar_slot_mapped[idx] = 0;
    }
  }

  // 2. Reverse-order restore primary KV VA for every touched slab.
  const CUmemAccessDesc rw = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  std::vector<cuteafd_elastic_vmm_slab_id_t> restored_to_scrub;
  for (size_t idx = slabs.size(); idx-- > 0;) {
    const cuteafd_elastic_vmm_slab_id_t id = slabs[idx];
    SlabRecord& rec = slab_rec(pool, id);
    if (rec.state == CUTEAFD_ELASTIC_SLAB_KV_RW && rec.kv_mapped) {
      continue;  // Never touched.
    }
    if (sidecar_still_aliased[idx]) {
      // Physical handle could not be detached from sidecar_va; NEVER alias it back to KV VA.
      quarantine_slab_to_dummy_ro_locked(pool, id, flags);
      continue;
    }
    const CUdeviceptr va = slab_kv_va(pool, id);
    if (rec.kv_mapped) {
      if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_DUMMY, true) ||
          cuMemUnmap(va, pool->slab_bytes) != CUDA_SUCCESS) {
        // If it was already confirmed DummyRo, preserve that as QuarantinedDummyRo;
        // otherwise it's an unconfirmed mapping -> mark UnbackedHole.
        if (rec.kv_dummy_ro_confirmed) {
          rec.state = CUTEAFD_ELASTIC_SLAB_QUARANTINED_DUMMY_RO;
          rec.owner_slot = -1;
        } else {
          rec.state = CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE;
          rec.owner_slot = -1;
        }
        continue;
      }
      rec.kv_mapped = false;
      rec.kv_dummy_ro_confirmed = false;
      rec.state = CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED;
    }
    rec.test_unmapped_trap = false;

    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_MAP_KV, true) ||
        cuMemMap(va, pool->slab_bytes, 0, rec.phys_handle, 0) != CUDA_SUCCESS) {
      quarantine_slab_to_dummy_ro_locked(pool, id, flags);
      continue;
    }
    rec.kv_mapped = true;

    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ACCESS_KV, true) ||
        cuMemSetAccess(va, pool->slab_bytes, &rw, 1) != CUDA_SUCCESS) {
      rec.state = CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW;
      quarantine_slab_to_dummy_ro_locked(pool, id, flags);
      continue;
    }

    rec.state = CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW;
    rec.owner_slot = -1;
    restored_to_scrub.push_back(id);
  }

  // 3. Synchronized zero-scrub on EVERY slab restored to KvRw during rollback (codex #4680).
  if (!restored_to_scrub.empty()) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(zero_scrub_stream);
    bool scrub_ok = true;
    bool enqueued_any = false;
    for (const auto& id : restored_to_scrub) {
      if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_ENQUEUE, true)) {
        scrub_ok = false;
        break;
      }
      const cudaError_t err = cudaMemsetAsync(
          reinterpret_cast<void*>(slab_kv_va(pool, id)), 0, pool->slab_bytes, stream);
      if (err != cudaSuccess) {
        scrub_ok = false;
        break;
      }
      enqueued_any = true;
    }
    if (scrub_ok) {
      if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_SYNC, true)) {
        // Drain queued memsets before unmapping/remapping to PROT_READ dummy backing.
        if (enqueued_any) {
          (void)cudaStreamSynchronize(stream);
        }
        scrub_ok = false;
      } else if (cudaStreamSynchronize(stream) != cudaSuccess) {
        scrub_ok = false;
      }
    } else if (enqueued_any) {
      // Drain already-queued memsets from earlier slabs before unmapping/remapping to DummyRo.
      (void)cudaStreamSynchronize(stream);
    }
    if (scrub_ok) {
      for (const auto& id : restored_to_scrub) {
        slab_rec(pool, id).state = CUTEAFD_ELASTIC_SLAB_KV_RW;
      }
    } else {
      // NEVER leave dirty RW slabs exposed: remap every un-scrubbed restored slab to DummyRo.
      for (const auto& id : restored_to_scrub) {
        quarantine_slab_to_dummy_ro_locked(pool, id, flags);
      }
    }
  }

  slot.lent_slabs.clear();

  // 4. Mandatory verified zero-VA-hole check (codex B2).
  const cuteafd_status_t hole_st = verify_no_kv_va_holes_locked(pool, flags);
  if (hole_st != CUTEAFD_STATUS_OK) {
    return hole_st;
  }
  return fail(original_status, original_msg);
}

// Quarantine all non-clean slabs of a failed reclaim so ZERO dirty RW slabs or unbacked holes remain.
cuteafd_status_t quarantine_failed_reclaim_locked(
    cuteafd_elastic_vmm_pool_t* pool,
    SidecarSlot& slot,
    const std::vector<cuteafd_elastic_vmm_slab_id_t>& slabs,
    uint64_t flags,
    cuteafd_status_t original_status,
    const std::string& original_msg) {
  for (const auto& id : slabs) {
    SlabRecord& rec = slab_rec(pool, id);
    if (rec.state != CUTEAFD_ELASTIC_SLAB_KV_RW) {
      quarantine_slab_to_dummy_ro_locked(pool, id, flags);
    }
  }
  slot.lent_slabs.clear();

  const cuteafd_status_t hole_st = verify_no_kv_va_holes_locked(pool, flags);
  if (hole_st != CUTEAFD_STATUS_OK) {
    return hole_st;
  }
  return fail(original_status, original_msg);
}

}  // namespace
#endif  // CUTEAFD_NATIVE_ENABLE_CUDA

extern "C" cuteafd_status_t cuteafd_elastic_vmm_last_error(char* out, size_t out_len) {
  if (out == nullptr || out_len == 0) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  const size_t n = std::min(out_len - 1, g_elastic_vmm_last_error.size());
  if (n > 0) {
    std::memcpy(out, g_elastic_vmm_last_error.data(), n);
  }
  out[n] = '\0';
  return CUTEAFD_STATUS_OK;
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_probe(
    int32_t device,
    size_t slab_bytes,
    cuteafd_elastic_vmm_probe_t* out_probe) {
  if (out_probe == nullptr || device < 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_probe invalid arguments");
  }
  std::memset(out_probe, 0, sizeof(*out_probe));
  out_probe->device_id = device;

#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)slab_bytes;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  cudaError_t cerr = cudaSetDevice(device);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }
  cerr = cudaFree(nullptr);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaFree(0)", cerr);
  }

  CUdevice cu_dev = 0;
  CUresult r = cuDeviceGet(&cu_dev, device);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuDeviceGet", r);
  }
  int vmm_supported = 0;
  r = cuDeviceGetAttribute(
      &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuDeviceGetAttribute(VMM_SUPPORTED)", r);
  }
  out_probe->vmm_supported = (vmm_supported == 1) ? 1 : 0;
  if (out_probe->vmm_supported == 0) {
    return ok();
  }

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;

  size_t gran_min = 0;
  size_t gran_rec = 0;
  r = cuMemGetAllocationGranularity(&gran_min, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuMemGetAllocationGranularity(MINIMUM)", r);
  }
  r = cuMemGetAllocationGranularity(&gran_rec, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuMemGetAllocationGranularity(RECOMMENDED)", r);
  }
  out_probe->granularity_min = gran_min;
  out_probe->granularity_recommended = gran_rec;
  out_probe->slab_aligned =
      (gran_min > 0 && slab_bytes >= CUTEAFD_ELASTIC_VMM_MIN_SLAB_BYTES &&
       slab_bytes % gran_min == 0)
          ? 1
          : 0;
  if (out_probe->slab_aligned == 0) {
    return ok();
  }

  // Empirical PROT_READ and single-range cuMemUnmap probes using minimal granularity handles.
  const size_t probe_bytes = gran_min;
  CUmemGenericAllocationHandle h0 = 0;
  CUmemGenericAllocationHandle h1 = 0;
  CUdeviceptr va = 0;

  auto cleanup_probe = [&]() {
    if (va != 0) {
      (void)cuMemAddressFree(va, 2 * probe_bytes);
    }
    if (h0 != 0) {
      (void)cuMemRelease(h0);
    }
    if (h1 != 0) {
      (void)cuMemRelease(h1);
    }
  };

  r = cuMemCreate(&h0, probe_bytes, &prop, 0);
  if (r != CUDA_SUCCESS) {
    cleanup_probe();
    return fail_cu("cuMemCreate(probe h0)", r);
  }
  r = cuMemCreate(&h1, probe_bytes, &prop, 0);
  if (r != CUDA_SUCCESS) {
    cleanup_probe();
    return fail_cu("cuMemCreate(probe h1)", r);
  }
  r = cuMemAddressReserve(&va, 2 * probe_bytes, probe_bytes, 0, 0);
  if (r != CUDA_SUCCESS) {
    cleanup_probe();
    return fail_cu("cuMemAddressReserve(probe)", r);
  }

  const CUresult m0 = cuMemMap(va, probe_bytes, 0, h0, 0);
  const CUresult m1 = (m0 == CUDA_SUCCESS) ? cuMemMap(va + probe_bytes, probe_bytes, 0, h1, 0)
                                           : CUDA_ERROR_UNKNOWN;
  if (m0 != CUDA_SUCCESS || m1 != CUDA_SUCCESS) {
    if (m0 == CUDA_SUCCESS) (void)cuMemUnmap(va, probe_bytes);
    if (m1 == CUDA_SUCCESS) (void)cuMemUnmap(va + probe_bytes, probe_bytes);
    cleanup_probe();
    return fail_cu("cuMemMap(probe)", m0 != CUDA_SUCCESS ? m0 : m1);
  }

  const CUmemAccessDesc ro = make_access(device, CU_MEM_ACCESS_FLAGS_PROT_READ);
  const CUresult prot_read_res = cuMemSetAccess(va, probe_bytes, &ro, 1);
  out_probe->prot_read_cu_result = static_cast<int32_t>(prot_read_res);
  std::snprintf(out_probe->prot_read_cu_name, sizeof(out_probe->prot_read_cu_name), "%s",
                cu_err_name(prot_read_res));
  out_probe->prot_read_supported = (prot_read_res == CUDA_SUCCESS) ? 1 : 0;

  const CUresult u_all = cuMemUnmap(va, 2 * probe_bytes);
  if (u_all == CUDA_SUCCESS) {
    out_probe->single_range_unmap_supported = 1;
  } else {
    out_probe->single_range_unmap_supported = 0;
    (void)cuMemUnmap(va, probe_bytes);
    (void)cuMemUnmap(va + probe_bytes, probe_bytes);
  }

  cleanup_probe();
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_create(
    int32_t device,
    const size_t* plane_bytes,
    size_t n_planes,
    size_t slab_bytes,
    void* zero_init_stream,
    cuteafd_elastic_vmm_pool_t** out_pool,
    cuteafd_device_buffer_t* out_kv_bufs) {
  if (!out_pool || !out_kv_bufs || !plane_bytes || n_planes == 0 || device < 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_create invalid arguments");
  }
  *out_pool = nullptr;
  for (size_t r = 0; r < n_planes; ++r) {
    std::memset(&out_kv_bufs[r], 0, sizeof(out_kv_bufs[r]));
  }
  if (slab_bytes < CUTEAFD_ELASTIC_VMM_MIN_SLAB_BYTES ||
      (slab_bytes % CUTEAFD_ELASTIC_VMM_MIN_SLAB_BYTES) != 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_create requires slab_bytes >= 16 MiB and a multiple of 16 MiB");
  }
  for (size_t r = 0; r < n_planes; ++r) {
    if (plane_bytes[r] == 0 || (plane_bytes[r] % slab_bytes) != 0) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "elastic_vmm_create requires each plane_bytes[r] to be a positive multiple of slab_bytes");
    }
  }

#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)zero_init_stream;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  cudaError_t cerr = cudaSetDevice(device);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }
  cerr = cudaFree(nullptr);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaFree(0)", cerr);
  }

  CUdevice cu_dev = 0;
  CUresult r = cuDeviceGet(&cu_dev, device);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuDeviceGet", r);
  }
  int vmm_supported = 0;
  r = cuDeviceGetAttribute(
      &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuDeviceGetAttribute(VMM_SUPPORTED)", r);
  }
  if (vmm_supported != 1) {
    return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE,
                "CUDA Virtual Memory Management is not supported on this device");
  }

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;

  size_t gran_min = 0;
  r = cuMemGetAllocationGranularity(&gran_min, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuMemGetAllocationGranularity(MINIMUM)", r);
  }
  if (gran_min == 0 || (slab_bytes % gran_min) != 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "slab_bytes is not a multiple of CUDA VMM minimum allocation granularity");
  }

  auto pool = std::make_unique<cuteafd_elastic_vmm_pool_t>();
  pool->device_id = device;
  pool->slab_bytes = slab_bytes;
  pool->planes.resize(n_planes);

  cudaStream_t init_stream = reinterpret_cast<cudaStream_t>(zero_init_stream);
  bool init_memsets_pending = false;

  auto cleanup = [&]() {
    if (init_memsets_pending) {
      // Drain any queued initial zero-scrubs before unmapping KV/dummy VAs.
      (void)cudaStreamSynchronize(init_stream);
      init_memsets_pending = false;
    }
    for (auto& plane : pool->planes) {
      if (plane.kv_va != 0) {
        for (size_t s = 0; s < plane.slabs.size(); ++s) {
          if (plane.slabs[s].kv_mapped) {
            (void)cuMemUnmap(plane.kv_va + s * pool->slab_bytes, pool->slab_bytes);
          }
        }
        (void)cuMemAddressFree(plane.kv_va, plane.bytes);
      }
      for (auto& slab : plane.slabs) {
        if (slab.phys_handle != 0) {
          (void)cuMemRelease(slab.phys_handle);
        }
      }
    }
    if (pool->dummy_probe_va != 0) {
      (void)cuMemUnmap(pool->dummy_probe_va, pool->slab_bytes);
      (void)cuMemAddressFree(pool->dummy_probe_va, pool->slab_bytes);
    }
    if (pool->dummy_handle != 0) {
      (void)cuMemRelease(pool->dummy_handle);
    }
  };

  const CUmemAccessDesc rw = make_access(device, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  const CUmemAccessDesc ro = make_access(device, CU_MEM_ACCESS_FLAGS_PROT_READ);

  // 1. Allocate, zero, and lock dummy_zero_handle as PROT_READ (fail closed if PROT_READ unsupported).
  r = cuMemCreate(&pool->dummy_handle, slab_bytes, &prop, 0);
  if (r != CUDA_SUCCESS) {
    cleanup();
    return fail_cu("cuMemCreate(dummy_zero_handle)", r);
  }
  r = cuMemAddressReserve(&pool->dummy_probe_va, slab_bytes, slab_bytes, 0, 0);
  if (r != CUDA_SUCCESS) {
    cleanup();
    return fail_cu("cuMemAddressReserve(dummy_probe_va)", r);
  }
  r = cuMemMap(pool->dummy_probe_va, slab_bytes, 0, pool->dummy_handle, 0);
  if (r != CUDA_SUCCESS) {
    cleanup();
    return fail_cu("cuMemMap(dummy_probe_va)", r);
  }
  r = cuMemSetAccess(pool->dummy_probe_va, slab_bytes, &rw, 1);
  if (r != CUDA_SUCCESS) {
    cleanup();
    return fail_cu("cuMemSetAccess(dummy_probe_va RW)", r);
  }
  cerr = cudaMemsetAsync(reinterpret_cast<void*>(pool->dummy_probe_va), 0, slab_bytes, init_stream);
  if (cerr != cudaSuccess) {
    cleanup();
    return fail_cuda("cudaMemsetAsync(dummy_zero_handle)", cerr);
  }
  init_memsets_pending = true;
  cerr = cudaStreamSynchronize(init_stream);
  init_memsets_pending = false;
  if (cerr != cudaSuccess) {
    cleanup();
    return fail_cuda("cudaStreamSynchronize(dummy_zero_handle)", cerr);
  }
  r = cuMemSetAccess(pool->dummy_probe_va, slab_bytes, &ro, 1);
  if (r != CUDA_SUCCESS) {
    cleanup();
    return fail_cu("cuMemSetAccess(dummy_probe_va PROT_READ)", r);
  }

  // 2. Allocate physical slabs and reserve/map contiguous KV VA planes.
  for (size_t p = 0; p < n_planes; ++p) {
    PlaneRecord& plane = pool->planes[p];
    plane.bytes = plane_bytes[p];
    plane.num_slabs = plane.bytes / slab_bytes;
    plane.slabs.resize(plane.num_slabs);

    for (size_t s = 0; s < plane.num_slabs; ++s) {
      r = cuMemCreate(&plane.slabs[s].phys_handle, slab_bytes, &prop, 0);
      if (r != CUDA_SUCCESS) {
        cleanup();
        return fail_cu("cuMemCreate(kv slab)", r);
      }
    }

    r = cuMemAddressReserve(&plane.kv_va, plane.bytes, slab_bytes, 0, 0);
    if (r != CUDA_SUCCESS) {
      cleanup();
      return fail_cu("cuMemAddressReserve(kv_va)", r);
    }

    for (size_t s = 0; s < plane.num_slabs; ++s) {
      r = cuMemMap(plane.kv_va + s * slab_bytes, slab_bytes, 0, plane.slabs[s].phys_handle, 0);
      if (r != CUDA_SUCCESS) {
        cleanup();
        return fail_cu("cuMemMap(kv_va init)", r);
      }
      plane.slabs[s].kv_mapped = true;
      plane.slabs[s].state = CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW;
    }

    r = cuMemSetAccess(plane.kv_va, plane.bytes, &rw, 1);
    if (r != CUDA_SUCCESS) {
      cleanup();
      return fail_cu("cuMemSetAccess(kv_va init RW)", r);
    }

    // Zero all initial primary KV slabs at creation (claude #4679).
    cerr = cudaMemsetAsync(reinterpret_cast<void*>(plane.kv_va), 0, plane.bytes, init_stream);
    if (cerr != cudaSuccess) {
      cleanup();
      return fail_cuda("cudaMemsetAsync(kv_va init)", cerr);
    }
    init_memsets_pending = true;
  }

  cerr = cudaStreamSynchronize(init_stream);
  init_memsets_pending = false;
  if (cerr != cudaSuccess) {
    cleanup();
    return fail_cuda("cudaStreamSynchronize(kv_va zero init)", cerr);
  }

  for (auto& plane : pool->planes) {
    for (auto& slab : plane.slabs) {
      slab.state = CUTEAFD_ELASTIC_SLAB_KV_RW;
    }
  }

  // 3. Probe single-range cuMemUnmap capability using two existing physical handles if available.
  pool->single_range_unmap_supported = 0;
  CUmemGenericAllocationHandle test_h0 = 0;
  CUmemGenericAllocationHandle test_h1 = 0;
  for (const auto& plane : pool->planes) {
    for (const auto& slab : plane.slabs) {
      if (test_h0 == 0) {
        test_h0 = slab.phys_handle;
      } else if (test_h1 == 0) {
        test_h1 = slab.phys_handle;
        break;
      }
    }
    if (test_h1 != 0) break;
  }
  if (test_h0 != 0 && test_h1 != 0) {
    CUdeviceptr test_va = 0;
    if (cuMemAddressReserve(&test_va, 2 * slab_bytes, slab_bytes, 0, 0) == CUDA_SUCCESS) {
      const CUresult m0 = cuMemMap(test_va, slab_bytes, 0, test_h0, 0);
      const CUresult m1 = (m0 == CUDA_SUCCESS)
                              ? cuMemMap(test_va + slab_bytes, slab_bytes, 0, test_h1, 0)
                              : CUDA_ERROR_UNKNOWN;
      if (m0 == CUDA_SUCCESS && m1 == CUDA_SUCCESS) {
        if (cuMemUnmap(test_va, 2 * slab_bytes) == CUDA_SUCCESS) {
          pool->single_range_unmap_supported = 1;
        } else {
          (void)cuMemUnmap(test_va, slab_bytes);
          (void)cuMemUnmap(test_va + slab_bytes, slab_bytes);
        }
      } else {
        if (m0 == CUDA_SUCCESS) (void)cuMemUnmap(test_va, slab_bytes);
        if (m1 == CUDA_SUCCESS) (void)cuMemUnmap(test_va + slab_bytes, slab_bytes);
      }
      (void)cuMemAddressFree(test_va, 2 * slab_bytes);
    }
  }

  for (size_t p = 0; p < n_planes; ++p) {
    out_kv_bufs[p].ptr = reinterpret_cast<void*>(pool->planes[p].kv_va);
    out_kv_bufs[p].bytes = pool->planes[p].bytes;
    out_kv_bufs[p].device_id = device;
    out_kv_bufs[p].flags = CUTEAFD_DEVICE_BUFFER_FLAG_VMM_ELASTIC;
  }

  *out_pool = pool.release();
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_reserve_sidecar(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    size_t slot_bytes,
    cuteafd_device_buffer_t* out_sidecar_buf) {
  if (!pool || !out_sidecar_buf) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "reserve_sidecar invalid arguments");
  }
  std::memset(out_sidecar_buf, 0, sizeof(*out_sidecar_buf));

#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)slot_id;
  (void)slot_bytes;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  if (slot_bytes == 0 || (slot_bytes % pool->slab_bytes) != 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "reserve_sidecar slot_bytes must be a positive multiple of slab_bytes");
  }
  if (pool->sidecars.find(slot_id) != pool->sidecars.end()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "reserve_sidecar duplicate slot_id=" + std::to_string(slot_id));
  }

  cudaError_t cerr = cudaSetDevice(pool->device_id);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }

  CUdeviceptr sidecar_va = 0;
  const CUresult r = cuMemAddressReserve(&sidecar_va, slot_bytes, pool->slab_bytes, 0, 0);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuMemAddressReserve(sidecar_va)", r);
  }

  SidecarSlot slot;
  slot.slot_id = slot_id;
  slot.bytes = slot_bytes;
  slot.sidecar_va = sidecar_va;
  slot.sidecar_slot_mapped.assign(slot_bytes / pool->slab_bytes, 0);
  pool->sidecars.emplace(slot_id, std::move(slot));

  out_sidecar_buf->ptr = reinterpret_cast<void*>(sidecar_va);
  out_sidecar_buf->bytes = slot_bytes;
  out_sidecar_buf->device_id = pool->device_id;
  out_sidecar_buf->flags = CUTEAFD_DEVICE_BUFFER_FLAG_VMM_ELASTIC;
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_lend(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    const cuteafd_elastic_vmm_slab_id_t* slabs_in,
    size_t count,
    void* const* fence_streams,
    size_t n_streams,
    void* zero_scrub_stream,
    uint64_t flags) {
  if (!pool || !slabs_in || count == 0 || (fence_streams == nullptr && n_streams > 0)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_lend invalid arguments");
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)slot_id;
  (void)fence_streams;
  (void)n_streams;
  (void)zero_scrub_stream;
  (void)flags;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  auto slot_it = pool->sidecars.find(slot_id);
  if (slot_it == pool->sidecars.end()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_lend unknown slot_id=" + std::to_string(slot_id));
  }
  SidecarSlot& slot = slot_it->second;
  if (slot.faulted) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_lend refused: sidecar slot is permanently faulted");
  }
  if (!slot.lent_slabs.empty()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_lend slot already holds lent slabs");
  }
  if (count * pool->slab_bytes != slot.bytes) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_lend count * slab_bytes does not match reserved sidecar slot bytes");
  }

  std::vector<cuteafd_elastic_vmm_slab_id_t> slabs(slabs_in, slabs_in + count);
  std::vector<std::vector<uint8_t>> seen(pool->planes.size());
  for (size_t p = 0; p < pool->planes.size(); ++p) {
    seen[p].assign(pool->planes[p].num_slabs, 0);
  }
  for (const auto& id : slabs) {
    if (id.plane >= pool->planes.size() || id.slab >= pool->planes[id.plane].num_slabs) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_lend slab id out of range");
    }
    if (id.slab == 0) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "elastic_vmm_lend slab 0 is permanently PinnedNonLendable");
    }
    if (seen[id.plane][id.slab] != 0) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_lend duplicate slab id");
    }
    seen[id.plane][id.slab] = 1;
    const SlabRecord& rec = slab_rec_const(pool, id);
    if (rec.state != CUTEAFD_ELASTIC_SLAB_KV_RW || !rec.kv_mapped) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "elastic_vmm_lend slab is not in confirmed KvRw state");
    }
  }

  cudaError_t cerr = cudaSetDevice(pool->device_id);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }

  // Step 1: Fence all primary compute/copy streams. Fail closed with 0 VMM ops touched.
  if (const cuteafd_status_t fst = fence_streams_locked(pool, fence_streams, n_streams, flags);
      fst != CUTEAFD_STATUS_OK) {
    return fst;
  }

  std::vector<uint8_t> sidecar_mapped(count, 0);
  const bool unmapped_trap = (flags & CUTEAFD_ELASTIC_VMM_FLAG_TEST_UNMAPPED_LENT_TRAP) != 0;
  const bool coalesce = (flags & CUTEAFD_ELASTIC_VMM_FLAG_NO_COALESCE_ACCESS) == 0;

  // Step 2: Unmap selected physical slabs from primary KV VA.
  for (size_t i = 0; i < count; ++i) {
    const auto id = slabs[i];
    SlabRecord& rec = slab_rec(pool, id);
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_KV, false)) {
      return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
                                         CUTEAFD_STATUS_INTERNAL_ERROR,
                                         "injected fault at cuMemUnmap(kv_va)");
    }
    const CUresult r = cuMemUnmap(slab_kv_va(pool, id), pool->slab_bytes);
    if (r != CUDA_SUCCESS) {
      return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
                                         CUTEAFD_STATUS_INTERNAL_ERROR,
                                         std::string("cuMemUnmap(kv_va) failed: ") + cu_err_name(r));
    }
    rec.kv_mapped = false;
    rec.state = CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED;
  }

  // Step 3: Map dummy_zero_handle (PROT_READ) behind lent KV VA slabs unless unmapped-trap test mode.
  if (!unmapped_trap) {
    for (size_t i = 0; i < count; ++i) {
      const auto id = slabs[i];
      SlabRecord& rec = slab_rec(pool, id);
      if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_MAP_DUMMY, false)) {
        return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream,
                                           flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                           "injected fault at cuMemMap(dummy_zero_handle)");
      }
      const CUresult r = cuMemMap(slab_kv_va(pool, id), pool->slab_bytes, 0, pool->dummy_handle, 0);
      if (r != CUDA_SUCCESS) {
        return rollback_failed_lend_locked(
            pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
            CUTEAFD_STATUS_INTERNAL_ERROR,
            std::string("cuMemMap(dummy_zero_handle) failed: ") + cu_err_name(r));
      }
      rec.kv_mapped = true;
    }

    const CUmemAccessDesc ro = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READ);
    const auto runs = build_plane_slab_runs(slabs, coalesce);
    for (const auto& run : runs) {
      if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ACCESS_DUMMY, false)) {
        return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream,
                                           flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                           "injected fault at cuMemSetAccess(dummy PROT_READ)");
      }
      const CUresult r = cuMemSetAccess(
          slab_kv_va(pool, run.first), static_cast<size_t>(run.second) * pool->slab_bytes, &ro, 1);
      if (r != CUDA_SUCCESS) {
        return rollback_failed_lend_locked(
            pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
            CUTEAFD_STATUS_INTERNAL_ERROR,
            std::string("cuMemSetAccess(dummy PROT_READ) failed: ") + cu_err_name(r));
      }
      for (uint32_t k = 0; k < run.second; ++k) {
        cuteafd_elastic_vmm_slab_id_t sid{run.first.plane, run.first.slab + k};
        SlabRecord& srec = slab_rec(pool, sid);
        srec.kv_dummy_ro_confirmed = true;
        srec.state = CUTEAFD_ELASTIC_SLAB_DUMMY_RO;
      }
    }
  } else {
    for (const auto& id : slabs) {
      slab_rec(pool, id).test_unmapped_trap = true;
    }
  }

  // Step 4: Map physical handles contiguously into permanent sidecar_va (RW).
  for (size_t i = 0; i < count; ++i) {
    const auto id = slabs[i];
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_MAP_SIDECAR, false)) {
      return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
                                         CUTEAFD_STATUS_INTERNAL_ERROR,
                                         "injected fault at cuMemMap(sidecar_va)");
    }
    const CUresult r = cuMemMap(
        slot.sidecar_va + i * pool->slab_bytes, pool->slab_bytes, 0,
        slab_rec(pool, id).phys_handle, 0);
    if (r != CUDA_SUCCESS) {
      return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
                                         CUTEAFD_STATUS_INTERNAL_ERROR,
                                         std::string("cuMemMap(sidecar_va) failed: ") + cu_err_name(r));
    }
    sidecar_mapped[i] = 1;
    slot.sidecar_slot_mapped[i] = 1;
  }

  const CUmemAccessDesc rw = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ACCESS_SIDECAR, false)) {
    return rollback_failed_lend_locked(pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
                                       CUTEAFD_STATUS_INTERNAL_ERROR,
                                       "injected fault at cuMemSetAccess(sidecar_va RW)");
  }
  const CUresult r = cuMemSetAccess(slot.sidecar_va, slot.bytes, &rw, 1);
  if (r != CUDA_SUCCESS) {
    return rollback_failed_lend_locked(
        pool, slot, slabs, sidecar_mapped, zero_scrub_stream, flags,
        CUTEAFD_STATUS_INTERNAL_ERROR,
        std::string("cuMemSetAccess(sidecar_va RW) failed: ") + cu_err_name(r));
  }

  for (const auto& id : slabs) {
    SlabRecord& rec = slab_rec(pool, id);
    rec.state = CUTEAFD_ELASTIC_SLAB_SIDECAR_RW;
    rec.owner_slot = static_cast<int64_t>(slot_id);
  }
  slot.lent_slabs = std::move(slabs);
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_reclaim(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    void* const* fence_streams,
    size_t n_streams,
    void* zero_scrub_stream,
    uint64_t flags) {
  if (!pool || (fence_streams == nullptr && n_streams > 0)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_reclaim invalid arguments");
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)slot_id;
  (void)fence_streams;
  (void)n_streams;
  (void)zero_scrub_stream;
  (void)flags;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  auto slot_it = pool->sidecars.find(slot_id);
  if (slot_it == pool->sidecars.end()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_reclaim unknown slot_id=" + std::to_string(slot_id));
  }
  SidecarSlot& slot = slot_it->second;
  if (slot.lent_slabs.empty()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "elastic_vmm_reclaim slot has no lent slabs");
  }

  cudaError_t cerr = cudaSetDevice(pool->device_id);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }

  // Step 1: Fence all sidecar compute + H2D + primary streams. Fail closed with 0 VMM ops touched.
  if (const cuteafd_status_t fst = fence_streams_locked(pool, fence_streams, n_streams, flags);
      fst != CUTEAFD_STATUS_OK) {
    return fst;
  }

  const std::vector<cuteafd_elastic_vmm_slab_id_t> slabs = slot.lent_slabs;
  const bool use_single_unmap =
      pool->single_range_unmap_supported != 0 &&
      (flags & CUTEAFD_ELASTIC_VMM_FLAG_NO_SINGLE_RANGE_UNMAP) == 0;
  const bool coalesce = (flags & CUTEAFD_ELASTIC_VMM_FLAG_NO_COALESCE_ACCESS) == 0;

  // Step 2: Unmap sidecar_va (single-range fast path when supported).
  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_SIDECAR, false)) {
    slot.faulted = true;
    return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                            "injected fault at cuMemUnmap(sidecar_va)");
  }
  if (use_single_unmap) {
    const CUresult r = cuMemUnmap(slot.sidecar_va, slot.bytes);
    if (r != CUDA_SUCCESS) {
      slot.faulted = true;
      return quarantine_failed_reclaim_locked(
          pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
          std::string("cuMemUnmap(sidecar_va single-range) failed: ") + cu_err_name(r));
    }
    std::fill(slot.sidecar_slot_mapped.begin(), slot.sidecar_slot_mapped.end(), 0);
  } else {
    for (size_t i = 0; i < slabs.size(); ++i) {
      const CUresult r = cuMemUnmap(slot.sidecar_va + i * pool->slab_bytes, pool->slab_bytes);
      if (r != CUDA_SUCCESS) {
        slot.faulted = true;
        return quarantine_failed_reclaim_locked(
            pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
            std::string("cuMemUnmap(sidecar_va per-slab) failed: ") + cu_err_name(r));
      }
      slot.sidecar_slot_mapped[i] = 0;
    }
  }
  for (const auto& id : slabs) {
    slab_rec(pool, id).state = CUTEAFD_ELASTIC_SLAB_SIDECAR_UNMAPPED;
  }

  // Step 3: Unmap dummy_zero_handle from primary KV VA.
  for (const auto& id : slabs) {
    SlabRecord& rec = slab_rec(pool, id);
    if (rec.test_unmapped_trap && !rec.kv_mapped) {
      rec.test_unmapped_trap = false;
      continue;
    }
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_UNMAP_DUMMY, false)) {
      return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                              "injected fault at cuMemUnmap(dummy KV)");
    }
    const CUresult r = cuMemUnmap(slab_kv_va(pool, id), pool->slab_bytes);
    if (r != CUDA_SUCCESS) {
      return quarantine_failed_reclaim_locked(
          pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
          std::string("cuMemUnmap(dummy KV) failed: ") + cu_err_name(r));
    }
    rec.kv_mapped = false;
    rec.kv_dummy_ro_confirmed = false;
    rec.state = CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED;
  }

  // Step 4: Remap physical slab handles back to primary KV VA and restore RW access.
  for (const auto& id : slabs) {
    SlabRecord& rec = slab_rec(pool, id);
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_MAP_KV, false)) {
      return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                              "injected fault at cuMemMap(kv_va reclaim)");
    }
    const CUresult r = cuMemMap(slab_kv_va(pool, id), pool->slab_bytes, 0, rec.phys_handle, 0);
    if (r != CUDA_SUCCESS) {
      return quarantine_failed_reclaim_locked(
          pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
          std::string("cuMemMap(kv_va reclaim) failed: ") + cu_err_name(r));
    }
    rec.kv_mapped = true;
    rec.state = CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW;
  }

  const CUmemAccessDesc rw = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  const auto runs = build_plane_slab_runs(slabs, coalesce);
  for (const auto& run : runs) {
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ACCESS_KV, false)) {
      return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                              "injected fault at cuMemSetAccess(kv_va reclaim RW)");
    }
    const CUresult r = cuMemSetAccess(
        slab_kv_va(pool, run.first), static_cast<size_t>(run.second) * pool->slab_bytes, &rw, 1);
    if (r != CUDA_SUCCESS) {
      return quarantine_failed_reclaim_locked(
          pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
          std::string("cuMemSetAccess(kv_va reclaim RW) failed: ") + cu_err_name(r));
    }
  }

  // Step 5: Mandatory synchronized zero-scrub on every returning slab BEFORE returning OK
  // (claude #4679 B1, codex #4680 I1). If enqueue or sync fails, drain any already-queued
  // memsets BEFORE unmapping/remapping to confirmed DummyRo + Quarantined (or returning
  // VMM_VA_HOLE_FAIL_STOP if DummyRo fails) so dirty RW is NEVER exposed and in-flight
  // memsets NEVER write into unmapped or PROT_READ VAs!
  cudaStream_t scrub_stream = reinterpret_cast<cudaStream_t>(zero_scrub_stream);
  bool enqueued_any = false;
  for (const auto& id : slabs) {
    if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_ENQUEUE, false)) {
      if (enqueued_any) {
        (void)cudaStreamSynchronize(scrub_stream);
      }
      return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                              "injected fault at cudaMemsetAsync(zero_scrub)");
    }
    const cudaError_t err = cudaMemsetAsync(
        reinterpret_cast<void*>(slab_kv_va(pool, id)), 0, pool->slab_bytes, scrub_stream);
    if (err != cudaSuccess) {
      if (enqueued_any) {
        (void)cudaStreamSynchronize(scrub_stream);
      }
      return quarantine_failed_reclaim_locked(
          pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
          std::string("cudaMemsetAsync(zero_scrub) failed: ") + cudaGetErrorString(err));
    }
    enqueued_any = true;
  }
  if (should_inject_fault(pool, flags, CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_SYNC, false)) {
    if (enqueued_any) {
      (void)cudaStreamSynchronize(scrub_stream);
    }
    return quarantine_failed_reclaim_locked(pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
                                            "injected fault at cudaStreamSynchronize(zero_scrub)");
  }
  cerr = cudaStreamSynchronize(scrub_stream);
  if (cerr != cudaSuccess) {
    return quarantine_failed_reclaim_locked(
        pool, slot, slabs, flags, CUTEAFD_STATUS_INTERNAL_ERROR,
        std::string("cudaStreamSynchronize(zero_scrub) failed: ") + cudaGetErrorString(cerr));
  }

  for (const auto& id : slabs) {
    SlabRecord& rec = slab_rec(pool, id);
    rec.state = CUTEAFD_ELASTIC_SLAB_KV_RW;
    rec.owner_slot = -1;
  }
  slot.lent_slabs.clear();
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_verify_no_kv_va_holes(
    cuteafd_elastic_vmm_pool_t* pool,
    uint64_t flags) {
  if (!pool) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "verify_no_kv_va_holes pool is null");
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)flags;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  return verify_no_kv_va_holes_locked(pool, flags);
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_destroy(cuteafd_elastic_vmm_pool_t* pool) {
  if (pool == nullptr) {
    return ok();
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  delete pool;
  return ok();
#else
  std::unique_ptr<cuteafd_elastic_vmm_pool_t> owned(pool);
  std::lock_guard<std::mutex> lock(owned->mu);
  (void)cudaSetDevice(owned->device_id);
  (void)cudaDeviceSynchronize();

  CUresult first = CUDA_SUCCESS;
  auto record = [&](CUresult r) {
    if (first == CUDA_SUCCESS && r != CUDA_SUCCESS) {
      first = r;
    }
  };

  for (auto& kv : owned->sidecars) {
    SidecarSlot& slot = kv.second;
    if (slot.sidecar_va != 0) {
      for (size_t i = 0; i < slot.sidecar_slot_mapped.size(); ++i) {
        if (slot.sidecar_slot_mapped[i] != 0) {
          record(cuMemUnmap(slot.sidecar_va + i * owned->slab_bytes, owned->slab_bytes));
        }
      }
      record(cuMemAddressFree(slot.sidecar_va, slot.bytes));
    }
  }
  owned->sidecars.clear();

  for (auto& plane : owned->planes) {
    if (plane.kv_va != 0) {
      for (size_t s = 0; s < plane.slabs.size(); ++s) {
        if (plane.slabs[s].kv_mapped) {
          record(cuMemUnmap(plane.kv_va + s * owned->slab_bytes, owned->slab_bytes));
        }
      }
      record(cuMemAddressFree(plane.kv_va, plane.bytes));
    }
    for (auto& slab : plane.slabs) {
      if (slab.phys_handle != 0) {
        record(cuMemRelease(slab.phys_handle));
      }
    }
  }
  owned->planes.clear();

  if (owned->dummy_probe_va != 0) {
    record(cuMemUnmap(owned->dummy_probe_va, owned->slab_bytes));
    record(cuMemAddressFree(owned->dummy_probe_va, owned->slab_bytes));
  }
  if (owned->dummy_handle != 0) {
    record(cuMemRelease(owned->dummy_handle));
  }

  if (first != CUDA_SUCCESS) {
    return fail_cu("elastic_vmm_destroy", first);
  }
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_dummy_va(
    const cuteafd_elastic_vmm_pool_t* pool,
    uint64_t* out_va) {
  if (!pool || !out_va) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_dummy_va invalid arguments");
  }
  *out_va = 0;
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  *out_va = static_cast<uint64_t>(pool->dummy_probe_va);
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_slab_state(
    const cuteafd_elastic_vmm_pool_t* pool,
    uint32_t plane,
    uint32_t slab,
    int32_t* out_state) {
  if (!pool || !out_state) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_slab_state invalid arguments");
  }
  *out_state = CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE;
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)plane;
  (void)slab;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  if (plane >= pool->planes.size() || slab >= pool->planes[plane].num_slabs) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "elastic_vmm_slab_state out of range");
  }
  *out_state = static_cast<int32_t>(pool->planes[plane].slabs[slab].state);
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_set_dummy_fill_for_test(
    cuteafd_elastic_vmm_pool_t* pool,
    uint8_t byte_value,
    void* stream) {
  if (!pool) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "set_dummy_fill_for_test pool is null");
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)byte_value;
  (void)stream;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  cudaError_t cerr = cudaSetDevice(pool->device_id);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaSetDevice", cerr);
  }
  const CUmemAccessDesc rw = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  const CUmemAccessDesc ro = make_access(pool->device_id, CU_MEM_ACCESS_FLAGS_PROT_READ);
  CUresult r = cuMemSetAccess(pool->dummy_probe_va, pool->slab_bytes, &rw, 1);
  if (r != CUDA_SUCCESS) {
    return fail_cu("cuMemSetAccess(dummy fill RW)", r);
  }
  cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  cerr = cudaMemsetAsync(reinterpret_cast<void*>(pool->dummy_probe_va), byte_value,
                         pool->slab_bytes, cu_stream);
  if (cerr != cudaSuccess) {
    (void)cuMemSetAccess(pool->dummy_probe_va, pool->slab_bytes, &ro, 1);
    return fail_cuda("cudaMemsetAsync(dummy fill)", cerr);
  }
  cerr = cudaStreamSynchronize(cu_stream);
  const CUresult ro_res = cuMemSetAccess(pool->dummy_probe_va, pool->slab_bytes, &ro, 1);
  if (cerr != cudaSuccess) {
    return fail_cuda("cudaStreamSynchronize(dummy fill)", cerr);
  }
  if (ro_res != CUDA_SUCCESS) {
    return fail_cu("cuMemSetAccess(dummy fill PROT_READ)", ro_res);
  }
  return ok();
#endif
}

extern "C" cuteafd_status_t cuteafd_elastic_vmm_set_fault_inject_for_test(
    cuteafd_elastic_vmm_pool_t* pool,
    int32_t primary_step,
    uint32_t primary_nth_call,
    int32_t rollback_step,
    uint32_t rollback_nth_call) {
  if (!pool) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "set_fault_inject_for_test pool is null");
  }
#if !CUTEAFD_NATIVE_ENABLE_CUDA
  (void)primary_step;
  (void)primary_nth_call;
  (void)rollback_step;
  (void)rollback_nth_call;
  return fail(CUTEAFD_STATUS_CUDA_UNAVAILABLE, "CUDA is disabled in this build");
#else
  std::lock_guard<std::mutex> lock(pool->mu);
  pool->fault_cfg.primary_step = primary_step;
  pool->fault_cfg.primary_nth_call = primary_nth_call;
  pool->fault_cfg.rollback_step = rollback_step;
  pool->fault_cfg.rollback_nth_call = rollback_nth_call;
  pool->fault_cfg.primary_seen = 0;
  pool->fault_cfg.rollback_seen = 0;
  return ok();
#endif
}
