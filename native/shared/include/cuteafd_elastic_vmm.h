#ifndef CUTEAFD_ELASTIC_VMM_H_
#define CUTEAFD_ELASTIC_VMM_H_

#include "cuteafd_native.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Minimum supported elastic VMM slab size (16 MiB; Track 2 proved 2 MiB is 6-8x slower). */
#define CUTEAFD_ELASTIC_VMM_MIN_SLAB_BYTES (16ULL << 20)

/* Bitmask flags accepted by lend / reclaim / verify_no_kv_va_holes. */
typedef enum cuteafd_elastic_vmm_flags_t {
  CUTEAFD_ELASTIC_VMM_FLAG_NONE = 0,
  /* Test-only: leave lent primary KV VA slabs intentionally unmapped instead of mapping
     dummy_zero_handle, so any stray primary read faults immediately. Exempted in
     verify_no_kv_va_holes only when this flag is passed. */
  CUTEAFD_ELASTIC_VMM_FLAG_TEST_UNMAPPED_LENT_TRAP = (1ULL << 0),
  /* Disable contiguous cuMemSetAccess run coalescing. */
  CUTEAFD_ELASTIC_VMM_FLAG_NO_COALESCE_ACCESS = (1ULL << 1),
  /* Disable single-range cuMemUnmap(sidecar_va, slot_bytes) optimization. */
  CUTEAFD_ELASTIC_VMM_FLAG_NO_SINGLE_RANGE_UNMAP = (1ULL << 2),
  /* Test-only: enable configured step-level fault injection in C++. */
  CUTEAFD_ELASTIC_VMM_FLAG_TEST_FAULT_INJECT = (1ULL << 3),
} cuteafd_elastic_vmm_flags_t;

/* Explicit per-slab mapping state tracked for exact reverse-order rollback and
   verified zero-VA-hole checks. */
typedef enum cuteafd_elastic_vmm_slab_state_t {
  /* Mapped to primary KV VA with RW access AND confirmed zero-scrubbed. */
  CUTEAFD_ELASTIC_SLAB_KV_RW = 0,
  /* Unmapped from primary KV VA (transient during lend/rollback). */
  CUTEAFD_ELASTIC_SLAB_KV_UNMAPPED = 1,
  /* Primary KV VA backed by confirmed dummy_zero_handle (PROT_READ). */
  CUTEAFD_ELASTIC_SLAB_DUMMY_RO = 2,
  /* Physical handle mapped to sidecar_va (RW); primary KV VA has confirmed DummyRo
     (or test-only unmapped trap). */
  CUTEAFD_ELASTIC_SLAB_SIDECAR_RW = 3,
  /* Unmapped from sidecar_va during reclaim (transient). */
  CUTEAFD_ELASTIC_SLAB_SIDECAR_UNMAPPED = 4,
  /* Remapped to primary KV VA (RW) awaiting confirmed zero-scrub sync; NEVER safe to expose. */
  CUTEAFD_ELASTIC_SLAB_KV_DIRTY_RW = 5,
  /* Permanently quarantined; primary KV VA backed by confirmed dummy_zero_handle (PROT_READ). */
  CUTEAFD_ELASTIC_SLAB_QUARANTINED_DUMMY_RO = 6,
  /* FATAL: primary KV VA lacks confirmed zero-scrubbed KvRw and lacks confirmed DummyRo. */
  CUTEAFD_ELASTIC_SLAB_UNBACKED_HOLE = 7,
} cuteafd_elastic_vmm_slab_state_t;

/* Step identifiers for C++ test fault injection. */
typedef enum cuteafd_elastic_vmm_step_t {
  CUTEAFD_ELASTIC_STEP_NONE = 0,
  CUTEAFD_ELASTIC_STEP_FENCE = 1,
  CUTEAFD_ELASTIC_STEP_UNMAP_KV = 2,
  CUTEAFD_ELASTIC_STEP_MAP_DUMMY = 3,
  CUTEAFD_ELASTIC_STEP_ACCESS_DUMMY = 4,
  CUTEAFD_ELASTIC_STEP_MAP_SIDECAR = 5,
  CUTEAFD_ELASTIC_STEP_ACCESS_SIDECAR = 6,
  CUTEAFD_ELASTIC_STEP_UNMAP_SIDECAR = 7,
  CUTEAFD_ELASTIC_STEP_UNMAP_DUMMY = 8,
  CUTEAFD_ELASTIC_STEP_MAP_KV = 9,
  CUTEAFD_ELASTIC_STEP_ACCESS_KV = 10,
  CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_ENQUEUE = 11,
  CUTEAFD_ELASTIC_STEP_ZERO_SCRUB_SYNC = 12,
} cuteafd_elastic_vmm_step_t;

typedef struct cuteafd_elastic_vmm_pool cuteafd_elastic_vmm_pool_t;

typedef struct cuteafd_elastic_vmm_slab_id {
  uint32_t plane;
  uint32_t slab;
} cuteafd_elastic_vmm_slab_id_t;

typedef struct cuteafd_elastic_vmm_probe {
  int32_t device_id;
  int32_t vmm_supported;
  size_t granularity_min;
  size_t granularity_recommended;
  int32_t slab_aligned;
  int32_t prot_read_cu_result;
  char prot_read_cu_name[64];
  int32_t prot_read_supported;
  int32_t single_range_unmap_supported;
} cuteafd_elastic_vmm_probe_t;

/* Probe CUDA Driver VMM support, minimum granularity alignment for `slab_bytes` (>= 16 MiB),
   empirical CU_MEM_ACCESS_FLAGS_PROT_READ support, and single-range cuMemUnmap capability. */
cuteafd_status_t cuteafd_elastic_vmm_probe(
    int32_t device,
    size_t slab_bytes,
    cuteafd_elastic_vmm_probe_t* out_probe);

/* Create an elastic VMM pool on `device` with `n_planes` contiguous primary KV VA planes
   backed by `slab_bytes` (>= 16 MiB) physical CUmemGenericAllocationHandle slabs plus one
   zeroed `slab_bytes` dummy_zero_handle (PROT_READ). Zeroes ALL initial primary KV slabs on
   `zero_init_stream` and synchronizes `zero_init_stream` before returning.
   Every returned buffer in `out_kv_bufs[0..n_planes]` is tagged with
   CUTEAFD_DEVICE_BUFFER_FLAG_VMM_ELASTIC (16). */
cuteafd_status_t cuteafd_elastic_vmm_create(
    int32_t device,
    const size_t* plane_bytes,
    size_t n_planes,
    size_t slab_bytes,
    void* zero_init_stream,
    cuteafd_elastic_vmm_pool_t** out_pool,
    cuteafd_device_buffer_t* out_kv_bufs);

/* Reserve a permanently VA-invariant sidecar slot (`0 B` physical VRAM while Cold).
   `out_sidecar_buf` is tagged with CUTEAFD_DEVICE_BUFFER_FLAG_VMM_ELASTIC (16). */
cuteafd_status_t cuteafd_elastic_vmm_reserve_sidecar(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    size_t slot_bytes,
    cuteafd_device_buffer_t* out_sidecar_buf);

/* Fence `fence_streams[0..n_streams]`, unmap `slabs[0..count]` from primary KV VA, back them
   with dummy_zero_handle (PROT_READ, unless TEST_UNMAPPED_LENT_TRAP is set), and map them
   contiguously into `sidecar_va[slot_id]` (RW).
   Slab 0 of every plane is permanently non-lendable and refused with INVALID_ARGUMENT.
   On ANY mid-loop failure: reverse-order unwind; every slab restored to KvRw is zero-scrubbed
   on `zero_scrub_stream` AND synchronized before return; any slab failing restore/scrub is
   remapped to confirmed DummyRo and marked Quarantined; calls verify_no_kv_va_holes and
   returns CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP if any primary KV VA hole remains. */
cuteafd_status_t cuteafd_elastic_vmm_lend(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    const cuteafd_elastic_vmm_slab_id_t* slabs,
    size_t count,
    void* const* fence_streams,
    size_t n_streams,
    void* zero_scrub_stream,
    uint64_t flags);

/* Fence `fence_streams[0..n_streams]`, single-range unmap `sidecar_va[slot_id]`, unmap dummy
   backing, remap physical slabs back to primary KV VA (RW), enqueue cudaMemsetAsync(0) on
   every returning slab on `zero_scrub_stream`, AND synchronize `zero_scrub_stream` BEFORE
   returning CUTEAFD_STATUS_OK.
   If any VMM or zero-scrub step fails: never leave dirty RW slabs exposed — remap affected
   slabs to confirmed DummyRo + Quarantined, run verify_no_kv_va_holes, and return
   CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP if any primary KV VA hole remains. */
cuteafd_status_t cuteafd_elastic_vmm_reclaim(
    cuteafd_elastic_vmm_pool_t* pool,
    uint32_t slot_id,
    void* const* fence_streams,
    size_t n_streams,
    void* zero_scrub_stream,
    uint64_t flags);

/* Verify every primary KV VA slab across every plane has confirmed zero-scrubbed KvRw OR
   confirmed DummyRo backing (exempting test-only TEST_UNMAPPED_LENT_TRAP slabs only when
   CUTEAFD_ELASTIC_VMM_FLAG_TEST_UNMAPPED_LENT_TRAP is passed in `flags`).
   Returns CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP if even one primary slab fails the check. */
cuteafd_status_t cuteafd_elastic_vmm_verify_no_kv_va_holes(
    cuteafd_elastic_vmm_pool_t* pool,
    uint64_t flags);

/* Release all sidecar VAs, KV plane VAs, dummy handle, and physical slab handles. */
cuteafd_status_t cuteafd_elastic_vmm_destroy(cuteafd_elastic_vmm_pool_t* pool);

/* Return the VA of the single slab-sized dummy_zero_handle probe mapping for memory_ledger. */
cuteafd_status_t cuteafd_elastic_vmm_dummy_va(
    const cuteafd_elastic_vmm_pool_t* pool,
    uint64_t* out_va);

/* Query the tracked mapping state of `(plane, slab)`. */
cuteafd_status_t cuteafd_elastic_vmm_slab_state(
    const cuteafd_elastic_vmm_pool_t* pool,
    uint32_t plane,
    uint32_t slab,
    int32_t* out_state);

/* Test-only: overwrite dummy_zero_handle bytes (e.g. 0xFF for claude B4 silent-damage tests)
   and restore PROT_READ access after synchronizing `stream`. */
cuteafd_status_t cuteafd_elastic_vmm_set_dummy_fill_for_test(
    cuteafd_elastic_vmm_pool_t* pool,
    uint8_t byte_value,
    void* stream);

/* Test-only: configure step-level fault injection for primary and rollback paths. */
cuteafd_status_t cuteafd_elastic_vmm_set_fault_inject_for_test(
    cuteafd_elastic_vmm_pool_t* pool,
    int32_t primary_step,
    uint32_t primary_nth_call,
    int32_t rollback_step,
    uint32_t rollback_nth_call);

/* Retrieve thread-local last error string from any cuteafd_elastic_vmm_* call. */
cuteafd_status_t cuteafd_elastic_vmm_last_error(char* out, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif  // CUTEAFD_ELASTIC_VMM_H_
