// Real, non-mocked no-card selftest for native expert width refusal (#1243):
//   1. `libcuteafd_native.so` starts with expert hidden width unset (`0`).
//   2. Setting `0` or an unsupported width fails with `cudaErrorInvalidValue`
//      and leaves the width unset.
//   3. All 21 width-dependent helpers in route_reduce.cu, expert_pack.cu, and
//      exl3_wire.cu refuse with `CUTEAFD_EXPERT_HIDDEN_NOT_SET` (-1001) and a
//      descriptive `cuteafd_last_error` before width is set (both for valid
//      and invalid arguments).
//   4. After `cuteafd_set_expert_hidden(hidden)` succeeds, the unset-width
//      refusal clears: host-only `cuteafd_expert_packed_sizes` returns exact
//      extents for multiple widths, invalid args return `cudaErrorInvalidValue`,
//      and valid disjoint aligned buffers pass all host-side checks (reaching
//      CUDA runtime on a cardless host, or succeeding on a GPU host).
#include "cuteafd_experts.h"
#include "cuteafd_exl3_wire.h"
#include "cuteafd_native.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "expert_width_unset_selftest FAILED: %s\n",
                 message.c_str());
    std::exit(1);
  }
}

std::string last_error_string() {
  char buf[512] = {};
  const cuteafd_status_t st = cuteafd_last_error(buf, sizeof(buf));
  require(st == CUTEAFD_STATUS_OK, "cuteafd_last_error failed");
  return std::string(buf);
}

void require_unset_refusal(int32_t status, const char* helper) {
  require(status == CUTEAFD_EXPERT_HIDDEN_NOT_SET,
          std::string(helper) + ": expected CUTEAFD_EXPERT_HIDDEN_NOT_SET (" +
              std::to_string(CUTEAFD_EXPERT_HIDDEN_NOT_SET) + "), got " +
              std::to_string(status));
  const std::string err = last_error_string();
  require(err.find("expert width is not set") != std::string::npos,
          std::string(helper) + ": unexpected cuteafd_last_error: '" + err + "'");
}

void require_not_unset_and_not_invalid_arg(int32_t status, const char* helper,
                                           bool has_gpu) {
  require(status != CUTEAFD_EXPERT_HIDDEN_NOT_SET,
          std::string(helper) + ": still refused as unset after setting width");
  if (has_gpu) {
    require(status == cudaSuccess,
            std::string(helper) + ": expected cudaSuccess on GPU host, got " +
                std::to_string(status));
  } else {
    require(status != cudaErrorInvalidValue,
            std::string(helper) +
                ": host-side validation failed with cudaErrorInvalidValue after setting width");
    require(status != cudaSuccess,
            std::string(helper) +
                ": expected CUDA no-device status on cardless host, got cudaSuccess");
  }
}

struct AlignedArena {
  std::vector<uint8_t> storage;
  uintptr_t base = 0;

  explicit AlignedArena(size_t bytes) : storage(bytes + 256, 0) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(storage.data());
    base = (raw + 255u) & ~uintptr_t(255u);
  }

  void* at(size_t offset) const {
    return reinterpret_cast<void*>(base + offset);
  }
};

}  // namespace

int main() {
  // 1. Starts unset (0) and rejects 0 / unsupported widths.
  require(cuteafd_expert_hidden() == 0,
          "native expert width must start unset (0), got " +
              std::to_string(cuteafd_expert_hidden()));
  require(cuteafd_set_expert_hidden(0) == cudaErrorInvalidValue,
          "cuteafd_set_expert_hidden(0) must return cudaErrorInvalidValue");
  require(cuteafd_expert_hidden() == 0,
          "expert width changed after rejected 0");
  require(cuteafd_set_expert_hidden(1234) == cudaErrorInvalidValue,
          "cuteafd_set_expert_hidden(1234) must return cudaErrorInvalidValue");
  require(cuteafd_expert_hidden() == 0,
          "expert width changed after rejected 1234");

  // Disjoint 256-byte-aligned buffers for host/no-card argument checks.
  // Each slot is 2 MiB: exceeds 1-row route/plane/wire sizes and 384-wide
  // packed expert buffers at hidden=5120 (max plane W13 = 384*5120 = 1,966,080 B).
  constexpr size_t kSlotBytes = 2u << 20;
  constexpr size_t kSlots = 12;
  AlignedArena host_arena(kSlotBytes * kSlots);

  auto slot_u8 = [&](size_t i) -> uint8_t* {
    return static_cast<uint8_t*>(host_arena.at(i * kSlotBytes));
  };
  auto slot_u16 = [&](size_t i) -> uint16_t* {
    return static_cast<uint16_t*>(host_arena.at(i * kSlotBytes));
  };
  auto slot_f32 = [&](size_t i) -> float* {
    return static_cast<float*>(host_arena.at(i * kSlotBytes));
  };
  auto slot_u32 = [&](size_t i) -> uint32_t* {
    return static_cast<uint32_t*>(host_arena.at(i * kSlotBytes));
  };

  auto shard = [&](auto slot, size_t first) {
    return cuteafd_mxfp4_shard_t{0, 384,
        {slot(first), slot(first + 1), slot(first + 2), slot(first + 3)},
        {kSlotBytes, kSlotBytes, kSlotBytes, kSlotBytes}};
  };

  // 2. All 21 width-dependent helpers refuse with CUTEAFD_EXPERT_HIDDEN_NOT_SET
  //    before width is set, for BOTH valid-looking and invalid arguments.
  {
    const uint16_t* planes2[2] = {slot_u16(0), slot_u16(1)};
    const uint16_t* planes4[4] = {slot_u16(0), slot_u16(1), slot_u16(2), slot_u16(3)};
    const uint16_t* planes8[8] = {slot_u16(0), slot_u16(1), nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr};
    const float* fplanes4[4] = {slot_f32(0), slot_f32(1), slot_f32(2), slot_f32(3)};
    const uint8_t* pack_src6[6] = {slot_u8(0), slot_u8(1), slot_u8(2),
                                   slot_u8(3), slot_u8(4), slot_u8(5)};
    uint8_t* pack_dst4[4] = {slot_u8(6), slot_u8(7), slot_u8(8), slot_u8(9)};
    const uint8_t* pack_src3[3] = {slot_u8(0), slot_u8(1), slot_u8(2)};
    uint8_t* pack_dst2[2] = {slot_u8(6), slot_u8(7)};
    uint64_t sizes[4] = {};
    void* wire_handle = nullptr;
    int fake_context = 0;

    // --- route_reduce.cu (12 helpers) ---
    require_unset_refusal(
        cuteafd_compact_bf16_routes_async(slot_u16(0), slot_u16(1), 1, nullptr),
        "cuteafd_compact_bf16_routes_async(valid)");
    require_unset_refusal(
        cuteafd_compact_bf16_routes_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_compact_bf16_routes_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_tp2_bf16_routes_async(slot_u16(0), slot_u16(1), slot_u16(2), 1, nullptr),
        "cuteafd_reduce_tp2_bf16_routes_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_tp2_bf16_routes_async(nullptr, nullptr, nullptr, 0, nullptr),
        "cuteafd_reduce_tp2_bf16_routes_async(invalid)");

    require_unset_refusal(
        cuteafd_compact_routes_bf16_async(slot_f32(0), slot_u16(1), 1, nullptr),
        "cuteafd_compact_routes_bf16_async(valid)");
    require_unset_refusal(
        cuteafd_compact_routes_bf16_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_compact_routes_bf16_async(invalid)");

    require_unset_refusal(
        cuteafd_compact_tokens_bf16_async(slot_f32(0), slot_u16(1), 1, nullptr),
        "cuteafd_compact_tokens_bf16_async(valid)");
    require_unset_refusal(
        cuteafd_compact_tokens_bf16_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_compact_tokens_bf16_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_compact_bf16_async(planes4, nullptr, slot_u16(4), 1, nullptr),
        "cuteafd_reduce_compact_bf16_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_compact_bf16_async(nullptr, nullptr, nullptr, 0, nullptr),
        "cuteafd_reduce_compact_bf16_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_tp2_compact_bf16_async(planes2, nullptr, slot_u16(4), 1, nullptr),
        "cuteafd_reduce_tp2_compact_bf16_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_tp2_compact_bf16_async(nullptr, nullptr, nullptr, 0, nullptr),
        "cuteafd_reduce_tp2_compact_bf16_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_compact_bf16_eight_planes_async(planes8, nullptr, slot_u16(4), 1, 2, nullptr),
        "cuteafd_reduce_compact_bf16_eight_planes_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_compact_bf16_eight_planes_async(nullptr, nullptr, nullptr, 0, 0, nullptr),
        "cuteafd_reduce_compact_bf16_eight_planes_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_routes_async(fplanes4, nullptr, slot_u16(4), 1, 4, 6, nullptr),
        "cuteafd_reduce_routes_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_routes_async(nullptr, nullptr, nullptr, 0, 0, 0, nullptr),
        "cuteafd_reduce_routes_async(invalid)");

    require_unset_refusal(
        cuteafd_reduce_tp2_experts_async(slot_f32(0), slot_f32(1), slot_u16(2), 1, 0, nullptr),
        "cuteafd_reduce_tp2_experts_async(valid)");
    require_unset_refusal(
        cuteafd_reduce_tp2_experts_async(nullptr, nullptr, nullptr, 0, 99, nullptr),
        "cuteafd_reduce_tp2_experts_async(invalid)");

    require_unset_refusal(
        cuteafd_sum_tp2_routes_async(slot_f32(0), slot_f32(1), 1, nullptr),
        "cuteafd_sum_tp2_routes_async(valid)");
    require_unset_refusal(
        cuteafd_sum_tp2_routes_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_sum_tp2_routes_async(invalid)");

    require_unset_refusal(
        cuteafd_finish_local_bf16_routes_async(slot_u16(0), nullptr, slot_u16(1), 1, nullptr),
        "cuteafd_finish_local_bf16_routes_async(valid)");
    require_unset_refusal(
        cuteafd_finish_local_bf16_routes_async(nullptr, nullptr, nullptr, 0, nullptr),
        "cuteafd_finish_local_bf16_routes_async(invalid)");

    require_unset_refusal(
        cuteafd_finish_local_experts_async(slot_f32(0), nullptr, slot_u16(1), 1, 0, nullptr),
        "cuteafd_finish_local_experts_async(valid)");
    require_unset_refusal(
        cuteafd_finish_local_experts_async(nullptr, nullptr, nullptr, 0, 99, nullptr),
        "cuteafd_finish_local_experts_async(invalid)");

    // --- expert_pack.cu ---
    const auto src = shard(slot_u8, 0), dst = shard(slot_u8, 4);
    require_unset_refusal(
        cuteafd_v41_repack_mxfp4_async(&src, 1, &dst, slot_u32(8), nullptr),
        "cuteafd_v41_repack_mxfp4_async(valid)");
    require_unset_refusal(
        cuteafd_v41_repack_mxfp4_async(nullptr, 0, nullptr, nullptr, nullptr),
        "cuteafd_v41_repack_mxfp4_async(invalid)");
    require_unset_refusal(
        cuteafd_expert_packed_sizes(384, sizes),
        "cuteafd_expert_packed_sizes(valid)");
    require_unset_refusal(
        cuteafd_expert_packed_sizes(0, nullptr),
        "cuteafd_expert_packed_sizes(invalid)");

    require_unset_refusal(
        cuteafd_pack_expert_plane_async(slot_u8(0), kSlotBytes, slot_u8(1), kSlotBytes, 384, 0, nullptr),
        "cuteafd_pack_expert_plane_async(valid)");
    require_unset_refusal(
        cuteafd_pack_expert_plane_async(nullptr, 0, nullptr, 0, 0, 99, nullptr),
        "cuteafd_pack_expert_plane_async(invalid)");

    require_unset_refusal(
        cuteafd_pack_expert_window_async(slot_u8(0), kSlotBytes, slot_u8(1), kSlotBytes, 384, 0, 0, 384, nullptr),
        "cuteafd_pack_expert_window_async(valid)");
    require_unset_refusal(
        cuteafd_pack_expert_window_async(nullptr, 0, nullptr, 0, 0, 99, 0, 0, nullptr),
        "cuteafd_pack_expert_window_async(invalid)");

    require_unset_refusal(
        cuteafd_pack_expert_weights_async(pack_src3, pack_dst2, 384, nullptr),
        "cuteafd_pack_expert_weights_async(valid)");
    require_unset_refusal(
        cuteafd_pack_expert_weights_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_pack_expert_weights_async(invalid)");

    require_unset_refusal(
        cuteafd_pack_expert_async(pack_src6, pack_dst4, 384, nullptr),
        "cuteafd_pack_expert_async(valid)");
    require_unset_refusal(
        cuteafd_pack_expert_async(nullptr, nullptr, 0, nullptr),
        "cuteafd_pack_expert_async(invalid)");

    // --- exl3_wire.cu (3 helpers) ---
    require_unset_refusal(
        cuteafd_exl3_wire_initialize(&wire_handle),
        "cuteafd_exl3_wire_initialize(valid)");
    require_unset_refusal(
        cuteafd_exl3_wire_initialize(nullptr),
        "cuteafd_exl3_wire_initialize(invalid)");

    require_unset_refusal(
        cuteafd_exl3_wire_decode(&fake_context, slot_u8(0), kSlotBytes, slot_u16(1), kSlotBytes, 1, nullptr),
        "cuteafd_exl3_wire_decode(valid)");
    require_unset_refusal(
        cuteafd_exl3_wire_decode(nullptr, nullptr, 0, nullptr, 0, 0, nullptr),
        "cuteafd_exl3_wire_decode(invalid)");

    require_unset_refusal(
        cuteafd_exl3_wire_decode_live(&fake_context, slot_u8(0), kSlotBytes, slot_u16(1), kSlotBytes, 2, slot_u32(2), nullptr),
        "cuteafd_exl3_wire_decode_live(valid)");
    require_unset_refusal(
        cuteafd_exl3_wire_decode_live(nullptr, nullptr, 0, nullptr, 0, 0, nullptr, nullptr),
        "cuteafd_exl3_wire_decode_live(invalid)");
  }

  // 3. After setting expert width, host-only packed sizes work cleanly for
  //    multiple widths, and setting 0/invalid still fails without clobbering.
  require(cuteafd_set_expert_hidden(5120) == cudaSuccess,
          "cuteafd_set_expert_hidden(5120) failed");
  require(cuteafd_expert_hidden() == 5120, "expert width != 5120");
  require(cuteafd_set_expert_hidden(0) == cudaErrorInvalidValue,
          "setting 0 after valid width must fail");
  require(cuteafd_expert_hidden() == 5120,
          "rejected 0 clobbered existing width");

  uint64_t sizes[4] = {};
  require(cuteafd_expert_packed_sizes(384, sizes) == cudaSuccess,
          "cuteafd_expert_packed_sizes(384) failed at hidden=5120");
  require(sizes[0] == 384ull * 5120 && sizes[1] == 384ull * 5120 / 16 &&
              sizes[2] == 5120ull * 384 / 2 && sizes[3] == 5120ull * 384 / 32,
          "unexpected packed sizes at hidden=5120");
  require(cuteafd_expert_packed_sizes(0, sizes) == cudaErrorInvalidValue,
          "invalid intermediate must return cudaErrorInvalidValue once width is set");

  require(cuteafd_set_expert_hidden(6144) == cudaSuccess &&
              cuteafd_expert_hidden() == 6144,
          "cuteafd_set_expert_hidden(6144) failed");
  require(cuteafd_expert_packed_sizes(512, sizes) == cudaSuccess,
          "cuteafd_expert_packed_sizes(512) failed at hidden=6144");
  require(sizes[0] == 512ull * 6144 && sizes[1] == 512ull * 6144 / 16 &&
              sizes[2] == 6144ull * 512 / 2 && sizes[3] == 6144ull * 512 / 32,
          "unexpected packed sizes at hidden=6144");

  // Restore 5120 for the 20 launch/init helpers.
  require(cuteafd_set_expert_hidden(5120) == cudaSuccess,
          "restore hidden=5120 failed");

  // 4. Verify invalid-arg paths return cudaErrorInvalidValue (NOT unset-width)
  //    for all 20 launch/init helpers now that width is set.
  {
    require(cuteafd_compact_bf16_routes_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "compact_bf16_routes invalid");
    require(cuteafd_reduce_tp2_bf16_routes_async(nullptr, nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "reduce_tp2_bf16_routes invalid");
    require(cuteafd_compact_routes_bf16_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "compact_routes_bf16 invalid");
    require(cuteafd_compact_tokens_bf16_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "compact_tokens_bf16 invalid");
    require(cuteafd_reduce_compact_bf16_async(nullptr, nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "reduce_compact_bf16 invalid");
    require(cuteafd_reduce_tp2_compact_bf16_async(nullptr, nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "reduce_tp2_compact_bf16 invalid");
    require(cuteafd_reduce_compact_bf16_eight_planes_async(nullptr, nullptr, nullptr, 0, 0, nullptr) == cudaErrorInvalidValue, "reduce_compact_bf16_eight_planes invalid");
    require(cuteafd_reduce_routes_async(nullptr, nullptr, nullptr, 0, 0, 0, nullptr) == cudaErrorInvalidValue, "reduce_routes invalid");
    require(cuteafd_reduce_tp2_experts_async(nullptr, nullptr, nullptr, 0, 99, nullptr) == cudaErrorInvalidValue, "reduce_tp2_experts invalid");
    require(cuteafd_sum_tp2_routes_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "sum_tp2_routes invalid");
    require(cuteafd_finish_local_bf16_routes_async(nullptr, nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "finish_local_bf16_routes invalid");
    require(cuteafd_finish_local_experts_async(nullptr, nullptr, nullptr, 0, 99, nullptr) == cudaErrorInvalidValue, "finish_local_experts invalid");
    require(cuteafd_v41_repack_mxfp4_async(nullptr, 0, nullptr, nullptr, nullptr) == cudaErrorInvalidValue, "repack invalid");
    require(cuteafd_pack_expert_plane_async(nullptr, 0, nullptr, 0, 0, 99, nullptr) == cudaErrorInvalidValue, "pack_expert_plane invalid");
    require(cuteafd_pack_expert_window_async(nullptr, 0, nullptr, 0, 0, 99, 0, 0, nullptr) == cudaErrorInvalidValue, "pack_expert_window invalid");
    require(cuteafd_pack_expert_weights_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "pack_expert_weights invalid");
    require(cuteafd_pack_expert_async(nullptr, nullptr, 0, nullptr) == cudaErrorInvalidValue, "pack_expert invalid");
    require(cuteafd_exl3_wire_initialize(nullptr) == cudaErrorInvalidValue, "exl3_wire_initialize invalid");
    require(cuteafd_exl3_wire_decode(nullptr, nullptr, 0, nullptr, 0, 0, nullptr) == cudaErrorInvalidValue, "exl3_wire_decode invalid");
    require(cuteafd_exl3_wire_decode_live(nullptr, nullptr, 0, nullptr, 0, 0, nullptr, nullptr) == cudaErrorInvalidValue, "exl3_wire_decode_live invalid");
  }

  // 5. Exercise valid disjoint aligned buffers through all 20 launch/init
  //    helpers. On a cardless host (CUDA_VISIBLE_DEVICES=""), every helper
  //    clears both the unset-width guard AND all host-side validation, reaching
  //    CUDA runtime (cudaErrorNoDevice / driver status). If a GPU happens to be
  //    visible, allocate real device slots so launches execute cleanly.
  int devices = 0;
  const bool has_gpu = (cudaGetDeviceCount(&devices) == cudaSuccess && devices >= 1);
  // Clear any cudaErrorNoDevice recorded by cudaGetDeviceCount above.
  (void)cudaGetLastError();

  void* slots[kSlots] = {};
  if (has_gpu) {
    require(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) failed");
    for (size_t i = 0; i < kSlots; ++i) {
      require(cudaMalloc(&slots[i], kSlotBytes) == cudaSuccess, "cudaMalloc slot failed");
      require(cudaMemset(slots[i], 0, kSlotBytes) == cudaSuccess, "cudaMemset slot failed");
    }
  } else {
    for (size_t i = 0; i < kSlots; ++i) slots[i] = host_arena.at(i * kSlotBytes);
  }

  auto buf_u8 = [&](size_t i) -> uint8_t* { return static_cast<uint8_t*>(slots[i]); };
  auto buf_u16 = [&](size_t i) -> uint16_t* { return static_cast<uint16_t*>(slots[i]); };
  auto buf_f32 = [&](size_t i) -> float* { return static_cast<float*>(slots[i]); };
  auto buf_u32 = [&](size_t i) -> uint32_t* { return static_cast<uint32_t*>(slots[i]); };

  const uint16_t* planes2[2] = {buf_u16(0), buf_u16(1)};
  const uint16_t* planes4[4] = {buf_u16(0), buf_u16(1), buf_u16(2), buf_u16(3)};
  const uint16_t* planes8[8] = {buf_u16(0), buf_u16(1), nullptr, nullptr,
                                nullptr, nullptr, nullptr, nullptr};
  const float* fplanes4[4] = {buf_f32(0), buf_f32(1), buf_f32(2), buf_f32(3)};
  const uint8_t* pack_src6[6] = {buf_u8(0), buf_u8(1), buf_u8(2),
                                 buf_u8(3), buf_u8(4), buf_u8(5)};
  uint8_t* pack_dst4[4] = {buf_u8(6), buf_u8(7), buf_u8(8), buf_u8(9)};
  const uint8_t* pack_src3[3] = {buf_u8(0), buf_u8(1), buf_u8(2)};
  uint8_t* pack_dst2[2] = {buf_u8(6), buf_u8(7)};

  const auto src = shard(buf_u8, 0), dst = shard(buf_u8, 4);
  if (has_gpu) require(cudaMemset(buf_u32(8), 255, 4) == cudaSuccess, "clear error");
  require_not_unset_and_not_invalid_arg(
      cuteafd_v41_repack_mxfp4_async(&src, 1, &dst, buf_u32(8), nullptr),
      "cuteafd_v41_repack_mxfp4_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_compact_bf16_routes_async(buf_u16(0), buf_u16(1), 1, nullptr),
      "cuteafd_compact_bf16_routes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_tp2_bf16_routes_async(buf_u16(0), buf_u16(1), buf_u16(2), 1, nullptr),
      "cuteafd_reduce_tp2_bf16_routes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_compact_routes_bf16_async(buf_f32(0), buf_u16(1), 1, nullptr),
      "cuteafd_compact_routes_bf16_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_compact_tokens_bf16_async(buf_f32(0), buf_u16(1), 1, nullptr),
      "cuteafd_compact_tokens_bf16_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_compact_bf16_async(planes4, nullptr, buf_u16(4), 1, nullptr),
      "cuteafd_reduce_compact_bf16_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_tp2_compact_bf16_async(planes2, nullptr, buf_u16(4), 1, nullptr),
      "cuteafd_reduce_tp2_compact_bf16_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_compact_bf16_eight_planes_async(planes8, nullptr, buf_u16(4), 1, 2, nullptr),
      "cuteafd_reduce_compact_bf16_eight_planes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_routes_async(fplanes4, nullptr, buf_u16(4), 1, 4, 6, nullptr),
      "cuteafd_reduce_routes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_reduce_tp2_experts_async(buf_f32(0), buf_f32(1), buf_u16(2), 1, 0, nullptr),
      "cuteafd_reduce_tp2_experts_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_sum_tp2_routes_async(buf_f32(0), buf_f32(1), 1, nullptr),
      "cuteafd_sum_tp2_routes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_finish_local_bf16_routes_async(buf_u16(0), nullptr, buf_u16(1), 1, nullptr),
      "cuteafd_finish_local_bf16_routes_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_finish_local_experts_async(buf_f32(0), nullptr, buf_u16(1), 1, 0, nullptr),
      "cuteafd_finish_local_experts_async", has_gpu);

  require_not_unset_and_not_invalid_arg(
      cuteafd_pack_expert_plane_async(buf_u8(0), kSlotBytes, buf_u8(1), kSlotBytes, 384, 0, nullptr),
      "cuteafd_pack_expert_plane_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_pack_expert_window_async(buf_u8(0), kSlotBytes, buf_u8(1), kSlotBytes, 384, 0, 0, 384, nullptr),
      "cuteafd_pack_expert_window_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_pack_expert_weights_async(pack_src3, pack_dst2, 384, nullptr),
      "cuteafd_pack_expert_weights_async", has_gpu);
  require_not_unset_and_not_invalid_arg(
      cuteafd_pack_expert_async(pack_src6, pack_dst4, 384, nullptr),
      "cuteafd_pack_expert_async", has_gpu);

  void* wire_handle = nullptr;
  int fake_context = 0;
  require_not_unset_and_not_invalid_arg(
      cuteafd_exl3_wire_initialize(&wire_handle),
      "cuteafd_exl3_wire_initialize", has_gpu);
  void* decode_handle = has_gpu ? wire_handle : &fake_context;
  require_not_unset_and_not_invalid_arg(
      cuteafd_exl3_wire_decode(decode_handle, buf_u8(0), kSlotBytes, buf_u16(1), kSlotBytes, 1, nullptr),
      "cuteafd_exl3_wire_decode", has_gpu);

  // Hy4-Flash live wire decoder requires hidden == 1536 and bucket in 2..80.
  require(cuteafd_set_expert_hidden(1536) == cudaSuccess,
          "cuteafd_set_expert_hidden(1536) failed");
  require_not_unset_and_not_invalid_arg(
      cuteafd_exl3_wire_decode_live(decode_handle, buf_u8(0), kSlotBytes, buf_u16(1), kSlotBytes, 2, buf_u32(2), nullptr),
      "cuteafd_exl3_wire_decode_live", has_gpu);

  if (has_gpu) {
    require(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
    cuteafd_exl3_wire_destroy(wire_handle);
    for (size_t i = 0; i < kSlots; ++i) (void)cudaFree(slots[i]);
  }

  std::printf(
      "expert_width_unset_selftest: ok (all 21 helpers refused unset width with %d, cleared after set; has_gpu=%d)\n",
      CUTEAFD_EXPERT_HIDDEN_NOT_SET, has_gpu ? 1 : 0);
  return 0;
}
