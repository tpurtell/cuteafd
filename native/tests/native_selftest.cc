#include "cuteafd_native.h"
#include "cuteafd_vision_attention_internal.h"
#include "../shared/src/rdma_endpoint_destroy.h"
#include "../shared/src/rdma_landing_slots.h"
#include "../shared/src/rdma_pci_topology.h"
#include "../shared/src/remote_arena_logic.h"
#include "../shared/src/vocabulary_head_policy.h"

#include <cassert>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

void test_version() {
  char version[128] = {};
  assert(cuteafd_native_version(version, sizeof(version)) == CUTEAFD_STATUS_OK);
  assert(std::strstr(version, "cuteafd_native") != nullptr);
}

void test_cuda_device_info() {
  cuteafd_cuda_device_info_t info = {};
  assert(cuteafd_cuda_device_info(0, &info) == CUTEAFD_STATUS_OK);
  assert(info.device_id == 0);
  assert(info.name[0] != '\0');
}

void test_allocate_copy_free_roundtrip() {
  std::vector<unsigned char> input = {0, 1, 2, 3, 4, 5, 6, 7, 250, 251, 252, 253};
  std::vector<unsigned char> output(input.size(), 0);

  cuteafd_device_buffer_t buffer = {};
  assert(cuteafd_alloc_device_buffer(input.size(), &buffer, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  assert(buffer.ptr != nullptr);
  assert(buffer.bytes == input.size());

  assert(cuteafd_copy_h2d(buffer, input.data(), input.size()) == CUTEAFD_STATUS_OK);
  assert(cuteafd_copy_d2h_quiescent(output.data(), buffer, output.size()) == CUTEAFD_STATUS_OK);
  assert(output == input);

  assert(cuteafd_free_device_buffer(&buffer) == CUTEAFD_STATUS_OK);
  assert(buffer.ptr == nullptr);
  assert(buffer.bytes == 0);
}

void test_device_to_device_copy_roundtrip() {
  std::vector<unsigned char> input = {5, 8, 13, 21, 34, 55, 89, 144};
  std::vector<unsigned char> output(input.size(), 0);

  cuteafd_device_buffer_t src = {};
  cuteafd_device_buffer_t dst = {};
  assert(cuteafd_alloc_device_buffer(input.size(), &src, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  assert(cuteafd_alloc_device_buffer(input.size(), &dst, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);

  assert(cuteafd_copy_h2d(src, input.data(), input.size()) == CUTEAFD_STATUS_OK);
  assert(cuteafd_copy_d2d(dst, src, input.size()) == CUTEAFD_STATUS_OK);
  assert(cuteafd_copy_d2h_quiescent(output.data(), dst, output.size()) == CUTEAFD_STATUS_OK);
  assert(output == input);

  assert(cuteafd_free_device_buffer(&src) == CUTEAFD_STATUS_OK);
  assert(cuteafd_free_device_buffer(&dst) == CUTEAFD_STATUS_OK);
}

void test_host_buffer_copy_roundtrip() {
  std::vector<unsigned char> input = {13, 21, 34, 55, 89, 144, 233, 255};
  std::vector<unsigned char> output(input.size(), 0);

  cuteafd_host_buffer_t host = {};
  assert(cuteafd_alloc_host_buffer(input.size(), &host, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  assert(host.ptr != nullptr);
  assert(host.bytes == input.size());
  assert(host.flags != CUTEAFD_HOST_BUFFER_FLAG_NONE);
  std::memcpy(host.ptr, input.data(), input.size());

  cuteafd_device_buffer_t device = {};
  assert(cuteafd_alloc_device_buffer(input.size(), &device, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  assert(cuteafd_copy_h2d(device, host.ptr, input.size()) == CUTEAFD_STATUS_OK);
  assert(cuteafd_copy_d2h_quiescent(output.data(), device, output.size()) == CUTEAFD_STATUS_OK);
  assert(output == input);

  assert(cuteafd_free_device_buffer(&device) == CUTEAFD_STATUS_OK);
  assert(cuteafd_free_host_buffer(&host) == CUTEAFD_STATUS_OK);
  assert(host.ptr == nullptr);
  assert(host.bytes == 0);
  assert(host.flags == CUTEAFD_HOST_BUFFER_FLAG_NONE);
}

void test_small_and_large_h2d_batches() {
  void* stream = nullptr;
  const auto status = cuteafd_cuda_stream_create(&stream);
  if (status == CUTEAFD_STATUS_CUDA_UNAVAILABLE) return;
  assert(status == CUTEAFD_STATUS_OK);

  // 13 is past the stack arrays; 17 and 40 are past CUTEAFD_H2D_BATCH_MAX_COPIES (single copies).
  constexpr size_t kMax = 40;
  cuteafd_host_buffer_t src{};
  cuteafd_device_buffer_t dst{};
  assert(cuteafd_alloc_host_buffer(kMax, &src, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  assert(cuteafd_alloc_device_buffer(kMax, &dst, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_OK);
  auto* input = static_cast<unsigned char*>(src.ptr);
  for (size_t i = 0; i < kMax; ++i) input[i] = static_cast<unsigned char>(i + 1);
  for (size_t count : {size_t{1}, size_t{12}, size_t{13}, size_t{CUTEAFD_H2D_BATCH_MAX_COPIES},
                       size_t{CUTEAFD_H2D_BATCH_MAX_COPIES + 1}, kMax}) {
    cuteafd_device_buffer_t destinations[kMax];
    const void* sources[kMax];
    size_t sizes[kMax];
    for (size_t i = 0; i < count; ++i) {
      destinations[i] = dst;
      destinations[i].ptr = static_cast<unsigned char*>(dst.ptr) + i;
      destinations[i].bytes = 1;
      sources[i] = input + count - i - 1;
      sizes[i] = 1;
    }
    assert(cuteafd_copy_h2d_batch_async(destinations, sources, sizes, count, stream) == CUTEAFD_STATUS_OK);
    assert(cuteafd_cuda_stream_synchronize(stream) == CUTEAFD_STATUS_OK);
    unsigned char result[kMax]{};
    assert(cuteafd_copy_d2h(result, dst, count, stream) == CUTEAFD_STATUS_OK);
    for (size_t i = 0; i < count; ++i) assert(result[i] == input[count - i - 1]);
  }
  assert(cuteafd_free_device_buffer(&dst) == CUTEAFD_STATUS_OK);
  assert(cuteafd_free_host_buffer(&src) == CUTEAFD_STATUS_OK);
  assert(cuteafd_cuda_stream_destroy(stream) == CUTEAFD_STATUS_OK);
}

void test_error_propagation() {
  char tiny[4] = {};
  assert(cuteafd_native_version(tiny, sizeof(tiny)) == CUTEAFD_STATUS_BUFFER_TOO_SMALL);

  char error[128] = {};
  assert(cuteafd_last_error(error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(std::strstr(error, "too small") != nullptr);

  assert(cuteafd_alloc_device_buffer(0, nullptr, CUTEAFD_MEMORY_KIND_WORKSPACE, "selftest") == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_last_error(error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(std::strstr(error, "null") != nullptr);

  cuteafd_device_buffer_t untagged{};
  assert(cuteafd_alloc_device_buffer(64, &untagged, 0, "selftest") == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_last_error(error, sizeof(error)) == CUTEAFD_STATUS_OK);
  assert(std::strstr(error, "kind") != nullptr);
  assert(cuteafd_alloc_device_buffer(64, &untagged, CUTEAFD_MEMORY_KIND_COUNT + 1, "selftest") == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_alloc_device_buffer(64, &untagged, CUTEAFD_MEMORY_KIND_WORKSPACE, "") == CUTEAFD_STATUS_INVALID_ARGUMENT);
  cuteafd_host_buffer_t host{};
  assert(cuteafd_alloc_host_buffer(64, &host, CUTEAFD_MEMORY_KIND_STAGING, nullptr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(untagged.ptr == nullptr && host.ptr == nullptr);
}

void test_nccl_abi() {
  size_t unique_id_bytes = 0;
  const cuteafd_status_t size_status = cuteafd_nccl_unique_id_bytes(&unique_id_bytes);
  assert(size_status == CUTEAFD_STATUS_OK || size_status == CUTEAFD_STATUS_NCCL_UNAVAILABLE);
  if (size_status == CUTEAFD_STATUS_NCCL_UNAVAILABLE) {
    assert(unique_id_bytes == 0);
    return;
  }
  assert(unique_id_bytes > 0);
  std::vector<unsigned char> unique_id(unique_id_bytes, 0);
  assert(cuteafd_nccl_get_unique_id(unique_id.data(), unique_id.size()) == CUTEAFD_STATUS_OK);
}

void write_le16(std::vector<unsigned char>& bytes, size_t offset, uint16_t value) {
  bytes[offset] = static_cast<unsigned char>(value & 0xff);
  bytes[offset + 1] = static_cast<unsigned char>((value >> 8) & 0xff);
}

void write_le32(std::vector<unsigned char>& bytes, size_t offset, uint32_t value) {
  for (size_t idx = 0; idx < 4; ++idx) {
    bytes[offset + idx] = static_cast<unsigned char>((value >> (idx * 8)) & 0xff);
  }
}

void write_le64(std::vector<unsigned char>& bytes, size_t offset, uint64_t value) {
  for (size_t idx = 0; idx < 8; ++idx) {
    bytes[offset + idx] = static_cast<unsigned char>((value >> (idx * 8)) & 0xff);
  }
}

std::vector<unsigned char> protocol_v2_frame(uint16_t kind, size_t payload_bytes) {
  constexpr size_t kHeaderBytes = 96;
  std::vector<unsigned char> frame(kHeaderBytes + payload_bytes, 0);
  const unsigned char magic[8] = {'D', 'S', '4', '1', 'R', 'T', 'E', '3'};
  std::memcpy(frame.data(), magic, sizeof(magic));
  write_le16(frame, 8, 3);
  write_le16(frame, 10, kind);
  write_le32(frame, 12, static_cast<uint32_t>(kHeaderBytes));
  write_le64(frame, kind == 1 ? 76 : 60, static_cast<uint64_t>(frame.size()));
  for (size_t idx = kHeaderBytes; idx < frame.size(); ++idx) {
    frame[idx] = static_cast<unsigned char>((idx * 17 + kind) & 0xff);
  }
  return frame;
}

void test_rdma_destroy_failure_retains_registrations() {
  struct Endpoint {
    int* qp;
    bool landing_registered = true;
    bool rings_registered = true;
    bool released = false;
  };
  int qp = 1;
  Endpoint endpoint{&qp};
  unsigned attempts = 0;
  const auto release = [&](Endpoint* owner) {
    assert(owner->qp == nullptr);
    owner->landing_registered = false;
    owner->rings_registered = false;
    owner->released = true;
  };
  assert(!cuteafd::destroy_rdma_endpoint(&endpoint, [&](int* live) {
    ++attempts;
    assert(live == &qp);
    return 1;
  }, release));
  assert(attempts == 1 && endpoint.qp == &qp);
  assert(endpoint.landing_registered && endpoint.rings_registered && !endpoint.released);
  assert(cuteafd::destroy_rdma_endpoint(&endpoint, [&](int*) { ++attempts; return 0; }, release));
  assert(attempts == 2 && endpoint.released && !endpoint.landing_registered);
  // Explicit checked quiesce may have destroyed the QP already.
  Endpoint quiesced{nullptr};
  assert(cuteafd::destroy_rdma_endpoint(&quiesced, [](int*) { assert(false); return 1; }, release));
  assert(quiesced.released);
}

void test_rdma_landing_slots_rotate_independently_of_header_ring() {
  for (size_t depth : {2, 3}) {
    cuteafd::RdmaLandingSlots slots{12288, depth, 0};
    // Initial eight receives and every subsequent repost use the same phase.
    for (size_t sequence = 0; sequence < 4096; ++sequence) {
      const size_t expected = (sequence % depth) * slots.bytes;
      assert(slots.offset() == expected);
      assert(slots.offset() == expected);  // A failed post changes no phase.
      slots.posted();
    }
    slots = {12288, depth, 0};
    assert(slots.offset() == 0);  // A drained reconnect starts at slot zero.
  }
}

void test_rdma_pci_topology() {
  assert(cuteafd::extract_pci_root_bus("/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0") ==
         "pci0000:00");
  assert(cuteafd::extract_pci_root_bus("/sys/devices/pci0000:10/0000:10:01.1/0000:11:00.0") ==
         "pci0000:10");
  assert(cuteafd::extract_pci_root_bus("/sys/devices/platform/soc/pci0009:00/0009:01:00.0") ==
         "pci0009:00");
  assert(cuteafd::extract_pci_root_bus("/sys/devices/pci00000000:E0/0000:e1:00.0") == "pci0000:e0");
  assert(cuteafd::extract_pci_root_bus("/sys/devices/virtual/infiniband/rxe0").empty());
  assert(cuteafd::extract_pci_root_bus("/sys/devices/pci_bad/0000:00:01.0").empty());
  assert(cuteafd::extract_pci_root_bus("").empty());

  assert(cuteafd::normalize_pci_bus_id("0000:E1:00.0") == "0000:e1:00.0");
  assert(cuteafd::normalize_pci_bus_id("00000000:11:00.0") == "0000:11:00.0");
  assert(cuteafd::normalize_pci_bus_id("0009:01:00.7") == "0009:01:00.7");
  assert(cuteafd::normalize_pci_bus_id("11:00.0").empty());
  assert(cuteafd::normalize_pci_bus_id("../0000:11:00.0").empty());
  assert(cuteafd::normalize_pci_bus_id("0000:11:00.8").empty());

  assert(cuteafd::same_pci_root_complex("pci0000:00", "pci0000:00"));
  assert(!cuteafd::same_pci_root_complex("pci0000:00", "pci0000:10"));
  assert(!cuteafd::same_pci_root_complex("", "pci0000:10"));
  assert(!cuteafd::same_pci_root_complex("pci0000:00", ""));
  assert(!cuteafd::same_pci_root_complex("", ""));

  assert(cuteafd_rdma_gpu_landing_probe("mlx5_0", 1, 0, 4096, 1, nullptr) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
}

void test_rdma_abi() {
  unsigned char endpoint_byte = 0;
  assert(cuteafd_rdma_rc_endpoint_post_recv_at(nullptr, 0, 1, 1) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_endpoint_post_recv_landing_at(nullptr, 0, 1, 1, 0, 1) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_endpoint_send_at(nullptr, &endpoint_byte, 0, 1, 1) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_endpoint_send_parts_at(nullptr, &endpoint_byte, 1,
                                               &endpoint_byte, 1, 0, 1) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_endpoint_copy_recv_at(nullptr, &endpoint_byte, 1, 0, 1) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);

  cuteafd_rdma_device_info_t info = {};
  assert(cuteafd_rdma_device_info(&info) == CUTEAFD_STATUS_OK);
  assert(info.first_device_name[0] != '\0');
  assert(info.status[0] != '\0');

  std::vector<unsigned char> buffer(12288, 0);
  cuteafd_rdma_host_buffer_plan_t plan = {};
  assert(cuteafd_rdma_plan_host_buffer_registration(buffer.data(), buffer.size(), 4096, &plan) ==
         CUTEAFD_STATUS_OK);
  assert(plan.original_bytes == buffer.size());
  assert(plan.alignment == 4096);
  assert(plan.registered_span_bytes >= buffer.size());
  assert(plan.registered_span_bytes % 4096 == 0);
  assert(plan.span_aligned == 1);

  cuteafd_rdma_register_probe_t probe = {};
  const cuteafd_status_t status =
      cuteafd_rdma_register_host_buffer_probe(buffer.data(), buffer.size(), &probe);
  assert(status == CUTEAFD_STATUS_OK || status == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  if (status == CUTEAFD_STATUS_OK) {
    assert(probe.registered == 1);
    assert(probe.bytes == buffer.size());
    assert(probe.device_name[0] != '\0');
  }

  cuteafd_rdma_rc_qp_probe_t qp = {};
  const cuteafd_status_t qp_status = cuteafd_rdma_create_rc_qp_probe(1, 16, 16, 1, &qp);
  assert(qp_status == CUTEAFD_STATUS_OK || qp_status == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  assert(qp.port_num == 1);
  assert(qp.requested_send_wr == 16);
  assert(qp.requested_recv_wr == 16);
  assert(qp.requested_max_sge == 1);
  if (qp_status == CUTEAFD_STATUS_OK) {
    assert(qp.created == 1);
    assert(qp.qp_num != 0);
    assert(qp.actual_max_send_wr >= qp.requested_send_wr);
    assert(qp.actual_max_recv_wr >= qp.requested_recv_wr);
    assert(qp.actual_max_send_sge >= qp.requested_max_sge);
    assert(qp.actual_max_recv_sge >= qp.requested_max_sge);
    assert(qp.device_name[0] != '\0');
    assert(qp.status[0] != '\0');
  }

  cuteafd_rdma_rc_endpoint_info_t selected = {};
  assert(cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags(
      nullptr, 1, 3, 1, 4096, 4096, 4096, 4096, 8, 8, 1, 0, &selected) ==
      CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags(
      "missing-device", 1, 256, 1, 4096, 4096, 4096, 4096, 8, 8, 1, 0, &selected) ==
      CUTEAFD_STATUS_INVALID_ARGUMENT);

  // Loopback probes bind the GID their caller selected by address; without
  // a device and GID they refuse rather than guess from table order.
  cuteafd_rdma_rc_send_recv_probe_t loopback = {};
  assert(cuteafd_rdma_rc_send_recv_loopback_probe(nullptr, 1, 0, 12288, &loopback) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_rdma_rc_send_recv_loopback_probe("missing-device", 1, 256, 12288, &loopback) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  const cuteafd_status_t loopback_status =
      cuteafd_rdma_rc_send_recv_loopback_probe("missing-device", 1, 0, 12288, &loopback);
  assert(loopback_status == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  assert(loopback.port_num == 1);
  assert(loopback.bytes == 12288);

  const std::vector<unsigned char> request_frame = protocol_v2_frame(1, 12288);
  const std::vector<unsigned char> response_frame = protocol_v2_frame(2, 12288);
  cuteafd_rdma_rc_protocol_v2_loopback_probe_t protocol_loopback = {};
  assert(cuteafd_rdma_rc_protocol_v2_loopback_probe(
             nullptr, 1, 0, request_frame.data(), request_frame.size(), response_frame.data(),
             response_frame.size(), &protocol_loopback) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  const cuteafd_status_t protocol_loopback_status = cuteafd_rdma_rc_protocol_v2_loopback_probe(
      "missing-device", 1, 0, request_frame.data(), request_frame.size(), response_frame.data(),
      response_frame.size(), &protocol_loopback);
  assert(protocol_loopback_status == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  assert(protocol_loopback.port_num == 1);
  assert(protocol_loopback.request_bytes == request_frame.size());
  assert(protocol_loopback.response_bytes == response_frame.size());
}

void test_vocabulary_head_policy() {
  using cuteafd::VocabularyHeadGemmMath;
  using cuteafd::VocabularyHeadLaunch;
  using cuteafd::VocabularyHeadRole;

  assert(std::strcmp(cuteafd::vocabulary_head_blas_owner(VocabularyHeadRole::MarkovDrafter),
                     "v41/blas/markov") == 0);
  assert(std::strcmp(cuteafd::vocabulary_head_blas_owner(VocabularyHeadRole::Vocabulary),
                     "shared/blas/vocabulary") == 0);

  assert(cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::Vocabulary, 0, 5120, 128,
      VocabularyHeadRole::Vocabulary, 5120, 128, VocabularyHeadLaunch::BatchedPedantic));
  assert(cuteafd::vocabulary_head_gemm_math(
             VocabularyHeadRole::Vocabulary, VocabularyHeadLaunch::BatchedPedantic) ==
         VocabularyHeadGemmMath::PedanticFp32);

  // Every admitted vocabulary width (including LFM3/Qwen4 2048 and Qwen3.5 3072)
  // is valid in both mode 0 (Gemm) and mode 1 (TensorLt) and receives pedantic
  // FP32 math on ExactPedantic.
  for (int32_t width : {1024, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 16384}) {
    for (int32_t vocab : {64000, 128000, 129280, 154880, 248320}) {
      assert(cuteafd::vocabulary_head_create_valid(
          VocabularyHeadRole::Vocabulary, width, 64, vocab, 0));
      assert(cuteafd::vocabulary_head_create_valid(
          VocabularyHeadRole::Vocabulary, width, 64, vocab, 1));
    }
    assert(!cuteafd::vocabulary_head_create_valid(
        VocabularyHeadRole::Vocabulary, width, 64, 128000, 2));
    assert(cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 0, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::ExactPedantic));
    assert(cuteafd::vocabulary_head_gemm_math(
               VocabularyHeadRole::Vocabulary, VocabularyHeadLaunch::ExactPedantic) ==
           VocabularyHeadGemmMath::PedanticFp32);
    assert(cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 0, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::HeuristicTensor));
    assert(cuteafd::vocabulary_head_gemm_math(
               VocabularyHeadRole::Vocabulary, VocabularyHeadLaunch::HeuristicTensor) ==
           VocabularyHeadGemmMath::HeuristicTensor);
    assert(cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 1, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::InvariantTensorLt));
    // Mode mismatches fail closed.
    assert(!cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 1, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::ExactPedantic));
    assert(!cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 1, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::HeuristicTensor));
    assert(!cuteafd::vocabulary_head_launch_valid(
        VocabularyHeadRole::Vocabulary, 0, width, 64,
        VocabularyHeadRole::Vocabulary, width, 16, VocabularyHeadLaunch::InvariantTensorLt));
  }

  // Invalid widths, row bounds, and vocab bounds fail closed.
  for (int32_t bad_width : {0, 256, 960, 2049, 16448}) {
    assert(!cuteafd::vocabulary_head_create_valid(
        VocabularyHeadRole::Vocabulary, bad_width, 64, 128000, 0));
  }
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::Vocabulary, 2048, 0, 128000, 0));
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::Vocabulary, 2048, 65537, 128000, 0));
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::Vocabulary, 2048, 64, 0, 0));
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::Vocabulary, 2048, 64, 262145, 0));

  // Markov drafter keeps width=256, mode=0, heuristic tensor GEMM, and refuses
  // cross-role or pedantic/Lt routes.
  assert(cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::MarkovDrafter, 256, 32, 129280, 0));
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::MarkovDrafter, 256, 32, 129280, 1));
  assert(!cuteafd::vocabulary_head_create_valid(
      VocabularyHeadRole::MarkovDrafter, 2048, 32, 129280, 0));
  assert(cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::MarkovDrafter, 0, 256, 32,
      VocabularyHeadRole::MarkovDrafter, 256, 8, VocabularyHeadLaunch::HeuristicTensor));
  assert(cuteafd::vocabulary_head_gemm_math(
             VocabularyHeadRole::MarkovDrafter, VocabularyHeadLaunch::HeuristicTensor) ==
         VocabularyHeadGemmMath::HeuristicTensor);
  assert(!cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::MarkovDrafter, 0, 256, 32,
      VocabularyHeadRole::MarkovDrafter, 256, 8, VocabularyHeadLaunch::ExactPedantic));
  assert(!cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::MarkovDrafter, 0, 256, 32,
      VocabularyHeadRole::Vocabulary, 256, 8, VocabularyHeadLaunch::ExactPedantic));
  assert(!cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::Vocabulary, 0, 2048, 64,
      VocabularyHeadRole::MarkovDrafter, 256, 8, VocabularyHeadLaunch::HeuristicTensor));
  assert(!cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::Vocabulary, 0, 2048, 64,
      VocabularyHeadRole::Vocabulary, 2048, 0, VocabularyHeadLaunch::ExactPedantic));
  assert(!cuteafd::vocabulary_head_launch_valid(
      VocabularyHeadRole::Vocabulary, 0, 2048, 64,
      VocabularyHeadRole::Vocabulary, 2048, 65, VocabularyHeadLaunch::ExactPedantic));
}

void test_remote_arena_abi_and_logic() {
  // MTU & depth negotiation contracts (RFC §1, I3).
  assert(!cuteafd::remote_arena_valid_mtu(0));
  assert(cuteafd::remote_arena_valid_mtu(CUTEAFD_REMOTE_ARENA_MTU_256));
  assert(cuteafd::remote_arena_valid_mtu(CUTEAFD_REMOTE_ARENA_MTU_4096));
  assert(!cuteafd::remote_arena_valid_mtu(6));
  assert(cuteafd::remote_arena_path_mtu(CUTEAFD_REMOTE_ARENA_MTU_4096, CUTEAFD_REMOTE_ARENA_MTU_1024) ==
         CUTEAFD_REMOTE_ARENA_MTU_1024);

  assert(cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR, 32, 16, 16, 256));
  assert(!cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR, 32, 16, 17, 256));
  assert(!cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR, 32, 16, 0, 256));
  assert(!cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR, 32, 16, 16, 8));
  assert(cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER, 16, 32, 16, 0));
  assert(!cuteafd::remote_arena_valid_depth(CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER, 512, 512, 256, 0));

  // Host MR access flag contract (RFC B3): REMOTE_WRITE requires LOCAL_WRITE; REMOTE_READ alone is valid.
  assert(!cuteafd::remote_arena_valid_host_access(0));
  assert(cuteafd::remote_arena_valid_host_access(CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE));
  assert(cuteafd::remote_arena_valid_host_access(CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ));
  assert(!cuteafd::remote_arena_valid_host_access(CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE));
  assert(!cuteafd::remote_arena_valid_host_access(
      CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE));
  assert(cuteafd::remote_arena_valid_host_access(
      CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE));
  assert(cuteafd::remote_arena_valid_host_access(
      CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ |
      CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE));
  assert(!cuteafd::remote_arena_valid_host_access(1u << 16));

  // Partial-post bad_wr prefix counting (RFC B3).
  cuteafd_remote_arena_op_t fake_wrs[16] = {};
  assert(cuteafd::remote_arena_partial_post_count(fake_wrs, 16, &fake_wrs[0]) == 0);
  assert(cuteafd::remote_arena_partial_post_count(fake_wrs, 16, &fake_wrs[5]) == 5);
  assert(cuteafd::remote_arena_partial_post_count(fake_wrs, 16, &fake_wrs[15]) == 15);
  assert(cuteafd::remote_arena_partial_post_count(fake_wrs, 16, static_cast<cuteafd_remote_arena_op_t*>(nullptr)) == 0);
  assert(cuteafd::remote_arena_partial_post_count(fake_wrs, 16, &fake_wrs[16]) == 0);

  // RFC B2 dma-buf 4 KiB-aligned interior helper (V4.1 BackboneMark, DraftMark, 256 B scratch).
  uintptr_t out_ptr = 0;
  size_t out_bytes = 0;
  // Sub-page base 0x100100 (256 B aligned) with 256 B scratch over-allocated by 4 KiB -> 8192 B raw.
  assert(cuteafd_remote_arena_dmabuf_interior(0x100100, 8192, 256, 4096, &out_ptr, &out_bytes) == CUTEAFD_STATUS_OK);
  assert(out_ptr == 0x101000 && out_bytes == 4096);
  // V4.1 BackboneMark 2,720,064 B (% 4096 == 320) -> aligned 2,723,840 B, raw +4096 = 2,727,936 B.
  assert(cuteafd_remote_arena_dmabuf_interior(0x200100, 2727936, 2720064, 4096, &out_ptr, &out_bytes) ==
         CUTEAFD_STATUS_OK);
  assert(out_ptr == 0x201000 && out_bytes == 2723840);
  // Without over-allocation slack, sub-page base must fail closed.
  assert(cuteafd_remote_arena_dmabuf_interior(0x100100, 4096, 256, 4096, &out_ptr, &out_bytes) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_remote_arena_dmabuf_interior(0, 8192, 256, 4096, &out_ptr, &out_bytes) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);

  // QP descriptor C ABI layout (includes LID for native InfiniBand alongside RoCEv2 GID).
  static_assert(sizeof(cuteafd_remote_arena_qp_t) == 36, "cuteafd_remote_arena_qp_t size");
  static_assert(alignof(cuteafd_remote_arena_qp_t) == 4, "cuteafd_remote_arena_qp_t align");
  static_assert(offsetof(cuteafd_remote_arena_qp_t, gid) == 16, "gid offset");
  static_assert(offsetof(cuteafd_remote_arena_qp_t, lid) == 32, "lid offset");
  static_assert(offsetof(cuteafd_remote_arena_qp_t, reserved) == 34, "reserved offset");

  // DLID resolution for RoCEv2 vs native InfiniBand (Review #1217 Finding #6).
  uint16_t dlid = 0x1234;
  assert(cuteafd::remote_arena_resolve_dlid(true, 0, 0, &dlid) && dlid == 0);
  assert(cuteafd::remote_arena_resolve_dlid(true, 42, 7, &dlid) && dlid == 0);
  assert(cuteafd::remote_arena_resolve_dlid(false, 42, 7, &dlid) && dlid == 42);
  assert(cuteafd::remote_arena_resolve_dlid(false, 0, 7, &dlid) && dlid == 7);
  assert(!cuteafd::remote_arena_resolve_dlid(false, 0, 0, &dlid) && dlid == 0);

  // Partial connect state transitions (Review #1217 Finding #4):
  // 1) RTR failure leaves slot non-errored (still INIT).
  {
    bool connected = false, errored = false;
    int err_calls = 0;
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               []() { return CUTEAFD_STATUS_RDMA_UNAVAILABLE; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
    assert(!connected && !errored && err_calls == 0);
  }
  // 2) RTS failure after RTR marks slot errored, transitions QP to ERR, and rejects retry.
  {
    bool connected = false, errored = false;
    int rtr_calls = 0, err_calls = 0;
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               [&]() { ++rtr_calls; return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_RDMA_UNAVAILABLE; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
    assert(!connected && errored && rtr_calls == 1 && err_calls == 1);
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               [&]() { ++rtr_calls; return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_INVALID_ARGUMENT);
    assert(rtr_calls == 1 && err_calls == 1);
  }
  // 3) Post-RTS verify failure marks slot errored, transitions QP to ERR, and rejects retry.
  {
    bool connected = false, errored = false;
    int rtr_calls = 0, err_calls = 0;
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               [&]() { ++rtr_calls; return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_RDMA_UNAVAILABLE; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
    assert(!connected && errored && rtr_calls == 1 && err_calls == 1);
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               [&]() { ++rtr_calls; return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_INVALID_ARGUMENT);
    assert(rtr_calls == 1 && err_calls == 1);
  }
  // 4) Full success marks connected and rejects duplicate connect.
  {
    bool connected = false, errored = false;
    int err_calls = 0;
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_OK);
    assert(connected && !errored && err_calls == 0);
    assert(cuteafd::remote_arena_connect_qp_sequence(
               connected, errored,
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               []() { return CUTEAFD_STATUS_OK; },
               [&]() { ++err_calls; }) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  }

  // Teardown retains CQ and remaining QPs if any ibv_destroy_qp fails, and retry on a
  // half-destroyed set never double-frees already-destroyed QPs or CQ (Review #1217 Finding #5).
  {
    int qp0 = 1, qp1 = 2, cq_obj = 3;
    std::vector<int*> qps = {&qp0, &qp1};
    void* cq = &cq_obj;
    int qp0_calls = 0, qp1_calls = 0, cq_calls = 0;
    assert(!cuteafd::remote_arena_destroy_qps_then_cq(
        qps, cq,
        [&](int* qp) {
          if (qp == &qp0) { ++qp0_calls; return 0; }
          ++qp1_calls;
          return -1;
        },
        [&](void*) { ++cq_calls; return 0; }));
    assert(qps[0] == nullptr && qps[1] == &qp1 && cq == &cq_obj);
    assert(qp0_calls == 1 && qp1_calls == 1 && cq_calls == 0);
    // Retry: qp0 MUST NOT be destroyed again; qp1 succeeds and then CQ destroys once.
    assert(cuteafd::remote_arena_destroy_qps_then_cq(
        qps, cq,
        [&](int* qp) {
          if (qp == &qp0) { ++qp0_calls; return 0; }
          ++qp1_calls;
          return 0;
        },
        [&](void*) { ++cq_calls; return 0; }));
    assert(qps[0] == nullptr && qps[1] == nullptr && cq == nullptr);
    assert(qp0_calls == 1 && qp1_calls == 2 && cq_calls == 1);
  }
  // Retry after all QPs destroyed and CQ destroy fails: zero QPs touched on retry.
  {
    int qp0 = 1, qp1 = 2, cq_obj = 3;
    std::vector<int*> qps = {&qp0, &qp1};
    void* cq = &cq_obj;
    int qp_calls = 0, cq_calls = 0;
    assert(!cuteafd::remote_arena_destroy_qps_then_cq(
        qps, cq,
        [&](int*) { ++qp_calls; return 0; },
        [&](void*) { ++cq_calls; return -1; }));
    assert(qps[0] == nullptr && qps[1] == nullptr && cq == &cq_obj);
    assert(qp_calls == 2 && cq_calls == 1);
    assert(cuteafd::remote_arena_destroy_qps_then_cq(
        qps, cq,
        [&](int*) { ++qp_calls; return 0; },
        [&](void*) { ++cq_calls; return 0; }));
    assert(cq == nullptr && qp_calls == 2 && cq_calls == 2);
  }

  // Public C ABI argument validation and null safety (CPU-only, no HCA required).
  cuteafd_remote_arena_caps_t caps = {};
  void* ctx = nullptr;
  assert(cuteafd_remote_arena_open(nullptr, 1, 0, &caps, &ctx) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_remote_arena_open("", 1, 0, &caps, &ctx) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_remote_arena_open("mlx5_nonexistent_test_dev", 0, 0, &caps, &ctx) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_remote_arena_open("mlx5_nonexistent_test_dev", 1, 0, &caps, &ctx) ==
         CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  uint32_t posted = 99;
  cuteafd_remote_arena_op_t op = {};
  assert(cuteafd_remote_arena_post(nullptr, 0, CUTEAFD_REMOTE_ARENA_OP_READ, &op, 1, &posted) ==
         CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(posted == 0);
  uint32_t polled = 99;
  cuteafd_remote_arena_wc_t wc = {};
  assert(cuteafd_remote_arena_poll(nullptr, &wc, 1, &polled) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(polled == 0);
  assert(cuteafd_remote_arena_drain_qp(nullptr, 0, 1) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_remote_arena_destroy_set(nullptr) == CUTEAFD_STATUS_OK);
  assert(cuteafd_remote_arena_close(nullptr) == CUTEAFD_STATUS_OK);
}

void test_vision_attention_has_entry() {
  // Invalid inputs must always return 0 regardless of AOT build flags.
  assert(cuteafd_vision_attention_has_entry(72, 0, nullptr) == 0);
  assert(cuteafd_vision_attention_has_entry(72, 2, "fitq2_hy4f") == 0);
  assert(cuteafd_vision_attention_has_entry(72, -1, "fitq2_hy4f") == 0);
  assert(cuteafd_vision_attention_has_entry(72, 0, "__nonexistent_vision_group__") == 0);
#ifdef CUTEAFD_SELFTEST_HAVE_VISION_ATTENTION_AOT
  assert(cuteafd_vision_attention_has_entry(72, 0, "tower_hy4f") == 1);
#ifdef CUTEAFD_SELFTEST_HAVE_FITQ2_VISION_AOT
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_hy4f") == 1);
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_ling33") == 1);
  assert(cuteafd_vision_attention_has_entry(64, 0, "fitq2_glm54") == 1);
  assert(cuteafd_vision_attention_has_entry(128, 0, "fitq2_nemochonk") == 1);
#else
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_hy4f") == 0);
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_ling33") == 0);
  assert(cuteafd_vision_attention_has_entry(64, 0, "fitq2_glm54") == 0);
  assert(cuteafd_vision_attention_has_entry(128, 0, "fitq2_nemochonk") == 0);
#endif
#else
  assert(cuteafd_vision_attention_has_entry(72, 0, "tower_hy4f") == 0);
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_hy4f") == 0);
  assert(cuteafd_vision_attention_has_entry(72, 0, "fitq2_ling33") == 0);
  assert(cuteafd_vision_attention_has_entry(64, 0, "fitq2_glm54") == 0);
  assert(cuteafd_vision_attention_has_entry(128, 0, "fitq2_nemochonk") == 0);
#endif
}

}  // namespace

int main() {
  test_version();
  test_vision_attention_has_entry();
  test_cuda_device_info();
  test_allocate_copy_free_roundtrip();
  test_device_to_device_copy_roundtrip();
  test_host_buffer_copy_roundtrip();
  test_small_and_large_h2d_batches();
  test_error_propagation();
  test_nccl_abi();
  test_rdma_destroy_failure_retains_registrations();
  test_rdma_landing_slots_rotate_independently_of_header_ring();
  test_rdma_pci_topology();
  test_rdma_abi();
  test_vocabulary_head_policy();
  test_remote_arena_abi_and_logic();
  std::cout << "cuteafd_native_selftest passed\n";
  return 0;
}
