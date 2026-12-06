// Standalone Phase 1 cross-Root-Complex GPUDirect RDMA dma-buf visibility,
// latency, and bandwidth probe (Item #390, RFC R2.1).
//
// Replicates the legacy DECODE_GRAPH_BUCKETS=off decode boundary:
//   - N independent loopback RC QP pairs (default 8) on mlx5_0 (each RX rank
//     owns its own ibv_pd, ibv_cq, ibv_qp, and aligned GPU BAR1 dma-buf MR)
//   - 2-SGE scatter receive per rank:
//       sge[0] = 96 B header -> Host DRAM (RO=0, validated on arrival)
//       sge[1] = 12 KiB payload -> GPU BAR1 dma-buf (RO=1 or RO=0 per arm)
//   - Prequeued cuStreamWaitValue32(stream, dev_landed, seq, flags) immediately
//     followed by a captured CUDA Graph consumer (node 0 loads tail & head
//     cache lines of every rank first, then verifies all words in the 12 KiB
//     payload) and cuStreamWriteValue32(stream, dev_consumed[slot], seq).
//   - Mandatory controls run BEFORE any measurement arm (exit 2 on failure):
//       1) 16-wave data-injection positive control (strict RO=0 data MRs so an
//          RO=1 ordering race on a clean wave cannot be misclassified as a
//          harness bug) asserting exact per-wave outcomes: 0 errors on all 14
//          clean waves (1..8, 11..16), exact payload_words mismatches covering
//          word 0..tail on wave 9 (skipped BAR1 write), and exact 1 mismatch at
//          tail word (payload_words-1) with stale (seq-1) data on wave 10.
//       2) Early-publish timing control (default 64 initial waves, bounded
//          auto-retry up to 3 attempts with 4x wave escalation if 0 stale reads
//          occur) publishing Counter::Landed immediately after posting TX sends
//          (BEFORE polling RX CQs) under the same 8-QP traffic + active
//          --bg-h2d/--bg-nic load, asserting early_publish_mismatches > 0
//          (or reporting without aborting when --early-publish-advisory is set)
//          to prove the GPU consumer races fast enough to observe real
//          in-flight DMA stale reads.
//   - 4 arms (default --flush-mode per-rank matching endpoint-local Phase 2
//     design; --flush-mode single available as an exploratory option):
//       1) ro_noflush   : RO=1 data MRs, no flush (production baseline)
//       2) noro_noflush : RO=0 data MRs, no flush
//       3) ro_flush     : RO=1 data MRs + strict RO=0 4B loopback BAR READ
//       4) noro_flush   : RO=0 data MRs + strict RO=0 4B loopback BAR READ
//   - Optional --bg-h2d concurrent pinned H2D flood and --bg-nic concurrent
//     mlx5_0 loopback RDMA_WRITE P2P BAR1 flood, plus 64 MiB RO=1 vs RO=0 vs
//     pinned bandwidth probe.
//
// Standalone compile (CPU-only, zero GPU locks, zero production build edits):
//   /usr/local/cuda/bin/nvcc -std=c++17 -O2 -arch=sm_120 -Xcompiler -Wall,-Wextra,-Werror -o rdma_dmabuf_ordering_probe native/tests/rdma_dmabuf_ordering_probe.cu -libverbs -lcuda -lcudart -lpthread
//
// Example runs (run gpu0 and gpu1 separately, idle / --bg-h2d / --bg-h2d --bg-nic):
//   ./rdma_dmabuf_ordering_probe --device 0 --iterations 1000000
//   ./rdma_dmabuf_ordering_probe --device 0 --iterations 1000000 --bg-h2d --bg-nic
//   ./rdma_dmabuf_ordering_probe --device 1 --iterations 1000000
//   ./rdma_dmabuf_ordering_probe --device 1 --iterations 1000000 --bg-h2d --bg-nic

#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint8_t kRdmaTrafficClass = (26u << 2) | 0b10u;  // DSCP 26 + ECT(0)
constexpr uint32_t kMaxRanks = 32;
constexpr uint32_t kMaxSlots = 16;
constexpr uint32_t kFrameMagic = 0x390D8ABFu;
constexpr size_t kLatencySampleCap = 100000;
constexpr size_t kSyncWordStrideU32 = 16;  // 64B cache-line spacing per sync word
constexpr size_t kMaxPayloadBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kMaxBgH2dBytes = 1024ull * 1024ull * 1024ull;
constexpr size_t kMaxBgNicBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kMaxBwBytes = 1024ull * 1024ull * 1024ull;

struct Config {
  int device = 0;
  std::string ib_dev = "mlx5_0";
  uint32_t port = 1;
  int gid_index = -1;  // -1 = auto-detect RoCE v2
  uint32_t ranks = 8;
  uint32_t slots = 4;
  size_t header_bytes = 96;
  size_t payload_bytes = 12288;
  uint64_t iterations = 1000000;
  uint64_t early_publish_iters = 64;
  bool early_publish_advisory = false;
  std::string arms_csv = "ro_noflush,noro_noflush,ro_flush,noro_flush";
  std::string flush_mode = "per-rank";  // "per-rank" (endpoint-local default) or "single" (exploratory)
  std::string alloc_mode = "cudamalloc";  // "cudamalloc" or "vmm"
  bool run_positive_control = true;
  bool only_positive_control = false;
  bool bg_h2d = false;
  size_t bg_h2d_bytes = 32ull * 1024ull * 1024ull;
  bool bg_nic = false;
  size_t bg_nic_bytes = 1024ull * 1024ull;
  size_t bw_bytes = 64ull * 1024ull * 1024ull;
  uint32_t bw_iters = 8;
  uint32_t delay_last_rank_us = 0;
  uint32_t delay_every = 64;
  bool stop_on_mismatch = false;
  bool fail_on_mismatch = false;
  bool json_stdout = false;
  std::string json_out_path;
};

struct ArmSpec {
  std::string name;
  bool relaxed_ordering = false;
  bool do_flush = false;
};

struct FrameHeader {
  uint32_t magic;
  uint32_t seq;
  uint32_t rank;
  uint32_t slot;
  uint64_t payload_bytes;
  uint64_t tag;
};
static_assert(sizeof(FrameHeader) == 32, "FrameHeader size must remain 32 bytes");

struct RankSlotPtrs {
  const uint64_t* ptrs[kMaxRanks];
};

struct MismatchInfo {
  uint32_t recorded;
  uint32_t seq;
  uint32_t rank;
  uint32_t slot;
  uint32_t word_idx;
  uint32_t min_word_idx;
  uint32_t max_word_idx;
  uint32_t pad;
  uint64_t expected;
  uint64_t observed;
};

struct WaveCheckResult {
  uint32_t seq = 0;
  uint32_t error_count = 0;
  uint64_t error_words = 0;
  MismatchInfo first_mismatch = {};
};

struct PositiveControlSummary {
  bool ran = false;
  bool pass = false;
  bool clean_waves_ok = false;
  bool skipped_write_ok = false;
  bool stale_tail_ok = false;
  bool early_publish_ok = false;
  bool early_publish_passed = false;
  bool early_publish_advisory = false;
  uint32_t early_publish_attempts = 0;
  uint64_t mismatches = 0;
  uint64_t mismatched_words = 0;
  uint64_t early_publish_iters = 0;
  uint64_t early_publish_mismatches = 0;
  uint64_t early_publish_mismatched_words = 0;
  bool early_publish_has_first_mismatch = false;
  MismatchInfo early_publish_first_mismatch = {};
  WaveCheckResult wave9 = {};
  WaveCheckResult wave10 = {};
  uint32_t first_bad_clean_seq = 0;
};

struct PciRoStatus {
  std::string bdf;
  std::string root_bus;
  bool readable = false;
  int ro_enable = -1;  // 0, 1, or -1 if unreadable
  uint16_t devctl = 0;
  std::string status = "unknown";
};

struct DeviceAttrs {
  int ordinal = -1;
  std::string name;
  std::string pci_bus_id;
  int dma_buf_supported = 0;
  int gpudirect_rdma_supported = 0;
  int writes_ordering = -1;
  int can_flush_remote_writes = 0;
  int flush_writes_options = 0;
  unsigned wait_flags_used = 0;
};

struct BandwidthResult {
  bool ran = false;
  size_t bytes = 0;
  uint32_t iters = 0;
  double h2d_gbps = 0.0;
  double host_gbps = 0.0;
  double pinned_path_gbps = 0.0;
  double gpu_ro1_gbps = 0.0;
  double gpu_ro0_gbps = 0.0;
};

struct ArmResult {
  std::string name;
  std::string verdict;
  bool relaxed_ordering = false;
  bool do_flush = false;
  uint64_t iters_requested = 0;
  uint64_t iters_completed = 0;
  uint64_t mismatches = 0;
  uint64_t mismatched_words = 0;
  bool has_first_mismatch = false;
  MismatchInfo first_mismatch = {};
  double flush_us_p50 = 0.0;
  double flush_us_p99 = 0.0;
  double flush_us_max = 0.0;
  double publish_delay_us_p50 = 0.0;
  double publish_delay_us_p99 = 0.0;
  double iter_us_p50 = 0.0;
  double iter_us_p99 = 0.0;
  double elapsed_s = 0.0;
  double bg_h2d_gbps = 0.0;
  double bg_nic_gbps = 0.0;
  std::vector<uint64_t> last_observed_rank_counts;
  std::vector<WaveCheckResult> per_wave_checks;
};

__host__ __device__ static inline uint64_t expected_word(uint32_t seq, uint32_t rank,
                                                         uint32_t word_idx) {
  const uint64_t base = (static_cast<uint64_t>(seq) << 32) |
                        (static_cast<uint64_t>(rank) << 24) |
                        static_cast<uint64_t>(word_idx);
  return base ^ 0xA5A55A5AF0F00F0FULL ^
         (static_cast<uint64_t>(seq) * 0x9E3779B97F4A7C15ULL);
}

__global__ void verify_landing_kernel(RankSlotPtrs ptrs, uint32_t payload_words,
                                      const uint32_t* d_seq, uint32_t slot,
                                      uint32_t* d_error_count,
                                      unsigned long long* d_error_words,
                                      MismatchInfo* d_first_mismatch,
                                      volatile uint32_t* mapped_mismatch_flag) {
  const uint32_t rank = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t seq = *d_seq;
  const uint64_t* base = ptrs.ptrs[rank];

  uint32_t local_bad_word = UINT32_MAX;
  uint32_t local_min_word = UINT32_MAX;
  uint32_t local_max_word = 0u;
  uint64_t local_bad_exp = 0;
  uint64_t local_bad_obs = 0;
  uint32_t local_bad_count = 0;

  const uint32_t tail_probe_count = (payload_words < 16u) ? payload_words : 16u;
  const uint32_t remaining_after_tail = payload_words - tail_probe_count;
  const uint32_t head_probe_count = (remaining_after_tail < 16u) ? remaining_after_tail : 16u;
  const uint32_t mid_words = remaining_after_tail - head_probe_count;
  const uint32_t mid_end = remaining_after_tail;

  // Immediate first-cycle probe of tail cache line (tid 0..15, reversed so
  // tid==0 loads payload_words-1 first) and head cache line (tid 16..31).
  // The middle sweep below covers only [head_probe_count, mid_end), so every
  // word in [0, payload_words) is checked and counted by exactly one thread
  // with zero double-counting in d_error_words or min/max bounds.
  if (tid < tail_probe_count) {
    const uint32_t w = payload_words - 1u - tid;
    const uint64_t obs = base[w];
    const uint64_t exp = expected_word(seq, rank, w);
    if (obs != exp) {
      local_bad_count = 1u;
      local_bad_word = w;
      local_min_word = w;
      local_max_word = w;
      local_bad_exp = exp;
      local_bad_obs = obs;
    }
  } else if (tid >= 16u && (tid - 16u) < head_probe_count) {
    const uint32_t w = tid - 16u;
    const uint64_t obs = base[w];
    const uint64_t exp = expected_word(seq, rank, w);
    if (obs != exp) {
      local_bad_count = 1u;
      local_bad_word = w;
      local_min_word = w;
      local_max_word = w;
      local_bad_exp = exp;
      local_bad_obs = obs;
    }
  }

  // Partitioned verification of remaining interior words backward from tail to head.
  for (uint32_t idx = tid; idx < mid_words; idx += blockDim.x) {
    const uint32_t w = mid_end - 1u - idx;
    const uint64_t obs = base[w];
    const uint64_t exp = expected_word(seq, rank, w);
    if (obs != exp) {
      local_bad_count += 1u;
      if (w < local_min_word) local_min_word = w;
      if (w > local_max_word) local_max_word = w;
      if (local_bad_word == UINT32_MAX) {
        local_bad_word = w;
        local_bad_exp = exp;
        local_bad_obs = obs;
      }
    }
  }

  __shared__ uint32_t s_min_bad_tid;
  __shared__ uint32_t s_block_bad_words;
  __shared__ uint32_t s_min_bad_word;
  __shared__ uint32_t s_max_bad_word;
  if (tid == 0) {
    s_min_bad_tid = UINT32_MAX;
    s_block_bad_words = 0u;
    s_min_bad_word = UINT32_MAX;
    s_max_bad_word = 0u;
  }
  __syncthreads();

  if (local_bad_count != 0u) {
    atomicMin(&s_min_bad_tid, tid);
    atomicMin(&s_min_bad_word, local_min_word);
    atomicMax(&s_max_bad_word, local_max_word);
    atomicAdd(&s_block_bad_words, local_bad_count);
  }
  __syncthreads();

  if (tid == s_min_bad_tid) {
    if (atomicCAS(&d_first_mismatch->recorded, 0u, 1u) == 0u) {
      d_first_mismatch->seq = seq;
      d_first_mismatch->rank = rank;
      d_first_mismatch->slot = slot;
      d_first_mismatch->word_idx = local_bad_word;
      d_first_mismatch->min_word_idx = s_min_bad_word;
      d_first_mismatch->max_word_idx = s_max_bad_word;
      d_first_mismatch->pad = 0u;
      d_first_mismatch->expected = local_bad_exp;
      d_first_mismatch->observed = local_bad_obs;
      __threadfence_system();
      *mapped_mismatch_flag = 1u;
    }
    atomicAdd(d_error_count, 1u);
    atomicAdd(d_error_words, static_cast<unsigned long long>(s_block_bad_words));
  }
}

__global__ void advance_seq_kernel(uint32_t* d_seq) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    (*d_seq) += 1u;
  }
}

[[noreturn]] void die(const std::string& msg) {
  std::fprintf(stderr, "FATAL: %s\n", msg.c_str());
  std::exit(1);
}

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    die(std::string(what) + ": CUDA runtime error " + cudaGetErrorName(err) + " (" +
        cudaGetErrorString(err) + ")");
  }
}

void check_cu(CUresult res, const char* what) {
  if (res != CUDA_SUCCESS) {
    const char* name = "unknown";
    const char* desc = "unknown";
    cuGetErrorName(res, &name);
    cuGetErrorString(res, &desc);
    die(std::string(what) + ": CUDA driver error " + (name ? name : "unknown") + " (" +
        (desc ? desc : "unknown") + ")");
  }
}

size_t align_up(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

uint32_t checked_u32_sge_length(size_t bytes, const char* what) {
  if (bytes == 0 || bytes > static_cast<size_t>(UINT32_MAX)) {
    die(std::string(what) + " (" + std::to_string(bytes) +
        " bytes) exceeds 32-bit ibv_sge.length bound (" + std::to_string(UINT32_MAX) + " bytes)");
  }
  return static_cast<uint32_t>(bytes);
}

void check_rdma_msg_size(size_t bytes, const ibv_port_attr& port_attr, const char* what) {
  (void)checked_u32_sge_length(bytes, what);
  if (port_attr.max_msg_sz > 0u && bytes > static_cast<size_t>(port_attr.max_msg_sz)) {
    die(std::string(what) + " (" + std::to_string(bytes) +
        " bytes) exceeds HCA port max_msg_sz (" + std::to_string(port_attr.max_msg_sz) +
        " bytes)");
  }
}

std::string trim_copy(const std::string& s) {
  const size_t start = s.find_first_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  const size_t end = s.find_last_not_of(" \t\r\n");
  return s.substr(start, end - start + 1);
}

std::string read_small_file(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) return "";
  std::ostringstream ss;
  ss << in.rdbuf();
  return trim_copy(ss.str());
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string resolve_realpath_str(const std::string& path) {
  char resolved[PATH_MAX];
  if (realpath(path.c_str(), resolved) == nullptr) return "";
  return std::string(resolved);
}

std::string extract_pci_root_bus(const std::string& sysfs_realpath) {
  const std::string needle = "/pci";
  const size_t pos = sysfs_realpath.find(needle);
  if (pos == std::string::npos) return "";
  const size_t start = pos + 1;
  const size_t end = sysfs_realpath.find('/', start);
  return sysfs_realpath.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

std::string extract_basename(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) return path;
  return path.substr(pos + 1);
}

PciRoStatus inspect_pci_ro(const std::string& pci_bdf) {
  PciRoStatus info;
  info.bdf = to_lower_ascii(pci_bdf);
  if (info.bdf.empty()) {
    info.status = "unknown_bdf";
    return info;
  }
  const std::string dev_path = "/sys/bus/pci/devices/" + info.bdf;
  info.root_bus = extract_pci_root_bus(resolve_realpath_str(dev_path));
  const std::string cfg_path = dev_path + "/config";
  const int fd = open(cfg_path.c_str(), O_RDONLY);
  if (fd < 0) {
    info.status = std::string("open_failed:") + std::strerror(errno);
    return info;
  }
  uint8_t cfg[256] = {};
  const ssize_t n = read(fd, cfg, sizeof(cfg));
  close(fd);
  if (n < 64) {
    info.status = "short_config_read";
    return info;
  }
  if (n < 256) {
    info.readable = false;
    info.ro_enable = -1;
    info.status = "unreadable_non_root";
    return info;
  }
  info.readable = true;
  const uint16_t status_reg =
      static_cast<uint16_t>(cfg[0x06]) | (static_cast<uint16_t>(cfg[0x07]) << 8);
  if ((status_reg & 0x0010u) == 0u) {
    info.status = "no_cap_list";
    return info;
  }
  uint8_t cap = static_cast<uint8_t>(cfg[0x34] & 0xFCu);
  for (int hops = 0; hops < 48 && cap >= 0x40u && static_cast<size_t>(cap) + 10u <= sizeof(cfg);
       ++hops) {
    const uint8_t cap_id = cfg[cap];
    const uint8_t next_cap = static_cast<uint8_t>(cfg[cap + 1] & 0xFCu);
    if (cap_id == 0x10u) {
      // PCI Express Capability: Device Control register at cap + 0x08, bit 4 = Enable RO.
      const uint16_t devctl = static_cast<uint16_t>(cfg[cap + 8]) |
                              (static_cast<uint16_t>(cfg[cap + 9]) << 8);
      info.devctl = devctl;
      info.ro_enable = static_cast<int>((devctl >> 4) & 1u);
      info.status = info.ro_enable ? "enabled" : "disabled";
      return info;
    }
    if (next_cap == 0u || next_cap == cap) break;
    cap = next_cap;
  }
  info.status = "pcie_cap_not_found";
  return info;
}

int autodetect_roce_gid_index(const std::string& ib_dev, uint32_t port, ibv_port_attr port_attr) {
  if (port_attr.link_layer != IBV_LINK_LAYER_ETHERNET) {
    return 0;
  }
  const std::string base =
      "/sys/class/infiniband/" + ib_dev + "/ports/" + std::to_string(port);
  const std::string types_dir = base + "/gid_attrs/types";
  DIR* dir = opendir(types_dir.c_str());
  if (dir == nullptr) {
    return 1;
  }
  std::vector<int> indices;
  while (dirent* ent = readdir(dir)) {
    if (ent->d_name[0] == '.') continue;
    char* endptr = nullptr;
    const long idx = std::strtol(ent->d_name, &endptr, 10);
    if (endptr != ent->d_name && *endptr == '\0' && idx >= 0 && idx < 4096) {
      indices.push_back(static_cast<int>(idx));
    }
  }
  closedir(dir);
  std::sort(indices.begin(), indices.end());

  int fallback_roce_v2 = -1;
  for (int idx : indices) {
    const std::string kind = read_small_file(types_dir + "/" + std::to_string(idx));
    if (kind != "RoCE v2") continue;
    const std::string gid_str = read_small_file(base + "/gids/" + std::to_string(idx));
    if (gid_str.empty() || gid_str == "0000:0000:0000:0000:0000:0000:0000:0000") continue;
    if (fallback_roce_v2 < 0) fallback_roce_v2 = idx;
    // Prefer IPv4-mapped RoCE v2 GID (0000:0000:0000:0000:0000:ffff:xxxx:xxxx),
    // matching cuteafd-transport/src/fabric.rs.
    if (gid_str.rfind("0000:0000:0000:0000:0000:ffff:", 0) == 0) {
      return idx;
    }
  }
  return fallback_roce_v2 >= 0 ? fallback_roce_v2 : 1;
}

std::string format_gid(const ibv_gid& gid) {
  char buf[64];
  std::snprintf(buf, sizeof(buf),
                "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
                gid.raw[0], gid.raw[1], gid.raw[2], gid.raw[3], gid.raw[4], gid.raw[5],
                gid.raw[6], gid.raw[7], gid.raw[8], gid.raw[9], gid.raw[10], gid.raw[11],
                gid.raw[12], gid.raw[13], gid.raw[14], gid.raw[15]);
  return std::string(buf);
}

void modify_rc_qp_loopback(ibv_qp* qp, const ibv_port_attr& port_attr, uint32_t port_num,
                           uint32_t remote_qp_num, const ibv_gid& local_gid,
                           uint32_t gid_index) {
  ibv_qp_attr init_attr = {};
  init_attr.qp_state = IBV_QPS_INIT;
  init_attr.pkey_index = 0;
  init_attr.port_num = static_cast<uint8_t>(port_num);
  init_attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(qp, &init_attr,
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    die(std::string("ibv_modify_qp(INIT) failed: ") + std::strerror(errno));
  }

  ibv_qp_attr rtr_attr = {};
  rtr_attr.qp_state = IBV_QPS_RTR;
  rtr_attr.path_mtu = port_attr.active_mtu;
  rtr_attr.dest_qp_num = remote_qp_num;
  rtr_attr.rq_psn = 0;
  rtr_attr.max_dest_rd_atomic = 1;
  rtr_attr.min_rnr_timer = 12;
  rtr_attr.ah_attr.dlid = port_attr.lid;
  rtr_attr.ah_attr.port_num = static_cast<uint8_t>(port_num);
  if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    rtr_attr.ah_attr.is_global = 1;
    rtr_attr.ah_attr.grh.dgid = local_gid;
    rtr_attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
    rtr_attr.ah_attr.grh.hop_limit = 1;
    rtr_attr.ah_attr.grh.traffic_class = kRdmaTrafficClass;
    rtr_attr.ah_attr.sl = kRdmaTrafficClass >> 5;
  }
  if (ibv_modify_qp(qp, &rtr_attr,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    die(std::string("ibv_modify_qp(RTR) failed: ") + std::strerror(errno));
  }

  ibv_qp_attr rts_attr = {};
  rts_attr.qp_state = IBV_QPS_RTS;
  rts_attr.timeout = 14;
  rts_attr.retry_cnt = 7;
  rts_attr.rnr_retry = 7;
  rts_attr.sq_psn = 0;
  rts_attr.max_rd_atomic = 1;
  if (ibv_modify_qp(qp, &rts_attr,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
    die(std::string("ibv_modify_qp(RTS) failed: ") + std::strerror(errno));
  }
}

struct GpuBuffer {
  bool is_vmm = false;
  void* raw_ptr = nullptr;
  CUdeviceptr aligned_ptr = 0;
  size_t usable_bytes = 0;
  size_t vmm_mapped_bytes = 0;
  CUmemGenericAllocationHandle vmm_handle = 0;
};

GpuBuffer alloc_gpu_dmabuf_backing(int device, size_t min_bytes, const std::string& alloc_mode) {
  const long page_sz_long = sysconf(_SC_PAGESIZE);
  if (page_sz_long <= 0) die("sysconf(_SC_PAGESIZE) failed");
  const size_t host_page = static_cast<size_t>(page_sz_long);
  const size_t aligned_bytes = align_up(min_bytes, host_page);

  GpuBuffer buf;
  buf.usable_bytes = aligned_bytes;

  if (alloc_mode == "vmm") {
    buf.is_vmm = true;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.allocFlags.gpuDirectRDMACapable = 1;
    size_t gran = 0;
    check_cu(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
             "cuMemGetAllocationGranularity");
    const size_t map_bytes = align_up(aligned_bytes, std::max(gran, host_page));
    buf.vmm_mapped_bytes = map_bytes;
    check_cu(cuMemCreate(&buf.vmm_handle, map_bytes, &prop, 0), "cuMemCreate");
    check_cu(cuMemAddressReserve(&buf.aligned_ptr, map_bytes, gran, 0, 0), "cuMemAddressReserve");
    check_cu(cuMemMap(buf.aligned_ptr, map_bytes, 0, buf.vmm_handle, 0), "cuMemMap");
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check_cu(cuMemSetAccess(buf.aligned_ptr, map_bytes, &access, 1), "cuMemSetAccess");
    return buf;
  }

  // Default: cudaMalloc with guaranteed host-page-aligned interior range,
  // matching native/shared/src/cuteafd_native.cc:1077,4698-4708.
  const size_t alloc_bytes = aligned_bytes + host_page;
  check_cuda(cudaMalloc(&buf.raw_ptr, alloc_bytes), "cudaMalloc(gpu_dmabuf_backing)");
  const uintptr_t raw = reinterpret_cast<uintptr_t>(buf.raw_ptr);
  buf.aligned_ptr = static_cast<CUdeviceptr>(align_up(raw, host_page));
  return buf;
}

void free_gpu_dmabuf_backing(GpuBuffer& buf) {
  if (buf.is_vmm) {
    if (buf.aligned_ptr != 0) {
      cuMemUnmap(buf.aligned_ptr, buf.vmm_mapped_bytes);
      cuMemAddressFree(buf.aligned_ptr, buf.vmm_mapped_bytes);
    }
    if (buf.vmm_handle != 0) {
      cuMemRelease(buf.vmm_handle);
    }
  } else if (buf.raw_ptr != nullptr) {
    cudaFree(buf.raw_ptr);
  }
  buf = {};
}

ibv_mr* register_gpu_dmabuf_mr(ibv_pd* pd, CUdeviceptr dptr, size_t bytes, int access_flags) {
  int fd = -1;
  check_cu(cuMemGetHandleForAddressRange(&fd, dptr, bytes,
                                         CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0),
           "cuMemGetHandleForAddressRange(DMA_BUF_FD)");
  if (fd < 0) die("cuMemGetHandleForAddressRange returned negative fd");
  ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, bytes, static_cast<uint64_t>(dptr), fd, access_flags);
  const int saved_errno = errno;
  close(fd);
  if (mr == nullptr) {
    die(std::string("ibv_reg_dmabuf_mr failed: ") + std::strerror(saved_errno) +
        " (bytes=" + std::to_string(bytes) + ", access=0x" +
        ([&]() {
          char b[16];
          std::snprintf(b, sizeof(b), "%x", access_flags);
          return std::string(b);
        })() +
        ")");
  }
  return mr;
}

double percentile_sorted(const std::vector<double>& sorted, double pct) {
  if (sorted.empty()) return 0.0;
  const double idx_f = (pct / 100.0) * static_cast<double>(sorted.size() - 1);
  const size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(idx_f));
  return sorted[idx];
}

// Concurrent pinned H2D flood saturating the GPU's PCIe / Data Fabric link.
class BackgroundH2DFlood {
 public:
  BackgroundH2DFlood() = default;
  ~BackgroundH2DFlood() { stop(); }

  void start(int device, size_t bytes) {
    if (running_) return;
    device_ = device;
    bytes_ = bytes;
    check_cuda(cudaHostAlloc(&host_buf_, bytes_, cudaHostAllocDefault), "bg_h2d cudaHostAlloc");
    std::memset(host_buf_, 0x5A, bytes_);
    check_cuda(cudaMalloc(&dev_buf_, bytes_), "bg_h2d cudaMalloc");
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "bg_h2d stream");
    check_cuda(cudaEventCreateWithFlags(&events_[0], cudaEventDisableTiming), "bg_h2d event0");
    check_cuda(cudaEventCreateWithFlags(&events_[1], cudaEventDisableTiming), "bg_h2d event1");
    stop_flag_.store(false, std::memory_order_relaxed);
    bytes_copied_.store(0, std::memory_order_relaxed);
    running_ = true;
    worker_ = std::thread([this]() { run_loop(); });
  }

  void reset_counter() { bytes_copied_.store(0, std::memory_order_relaxed); }

  uint64_t bytes_copied() const { return bytes_copied_.load(std::memory_order_relaxed); }

  void stop() {
    if (!running_) return;
    stop_flag_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
    cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    cudaEventDestroy(events_[0]);
    cudaEventDestroy(events_[1]);
    cudaStreamDestroy(stream_);
    cudaFree(dev_buf_);
    cudaFreeHost(host_buf_);
    stream_ = nullptr;
    dev_buf_ = nullptr;
    host_buf_ = nullptr;
    running_ = false;
  }

 private:
  void run_loop() {
    check_cuda(cudaSetDevice(device_), "bg_h2d cudaSetDevice");
    int idx = 0;
    bool primed[2] = {false, false};
    while (!stop_flag_.load(std::memory_order_relaxed)) {
      if (primed[idx]) {
        check_cuda(cudaEventSynchronize(events_[idx]), "bg_h2d cudaEventSynchronize");
        bytes_copied_.fetch_add(bytes_, std::memory_order_relaxed);
      }
      check_cuda(cudaMemcpyAsync(dev_buf_, host_buf_, bytes_, cudaMemcpyHostToDevice, stream_),
                 "bg_h2d cudaMemcpyAsync");
      check_cuda(cudaEventRecord(events_[idx], stream_), "bg_h2d cudaEventRecord");
      primed[idx] = true;
      idx ^= 1;
    }
    check_cuda(cudaStreamSynchronize(stream_), "bg_h2d final sync");
  }

  int device_ = 0;
  size_t bytes_ = 0;
  void* host_buf_ = nullptr;
  void* dev_buf_ = nullptr;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t events_[2] = {nullptr, nullptr};
  std::atomic<bool> stop_flag_{false};
  std::atomic<uint64_t> bytes_copied_{0};
  std::thread worker_;
  bool running_ = false;
};

// Concurrent mlx5 loopback RDMA_WRITE P2P flood streaming 1 MiB frames into a
// dedicated GPU BAR1 scratch buffer on the same GPU to stress NIC->DF->GPU P2P
// write paths alongside decode-size traffic.
class BackgroundNicWriteFlood {
 public:
  BackgroundNicWriteFlood() = default;
  ~BackgroundNicWriteFlood() { stop(); }

  void start(ibv_context* ib_ctx, const ibv_port_attr& port_attr, const ibv_gid& local_gid,
             const Config& cfg) {
    if (running_) return;
    check_rdma_msg_size(cfg.bg_nic_bytes, port_attr, "bg_nic frame");
    device_ = cfg.device;
    frame_bytes_ = cfg.bg_nic_bytes;
    frame_bytes_u32_ = checked_u32_sge_length(frame_bytes_, "bg_nic frame");
    const size_t total_gpu_bytes = frame_bytes_ * kDepth;
    gpu_ = alloc_gpu_dmabuf_backing(device_, total_gpu_bytes, cfg.alloc_mode);
    check_cuda(cudaHostAlloc(&host_buf_, frame_bytes_, cudaHostAllocPortable),
               "bg_nic cudaHostAlloc");
    std::memset(host_buf_, 0xA5, frame_bytes_);

    pd_ = ibv_alloc_pd(ib_ctx);
    cq_ = ibv_create_cq(ib_ctx, 32, nullptr, nullptr, 0);
    if (pd_ == nullptr || cq_ == nullptr) die("bg_nic pd/cq setup failed");

    host_mr_ = ibv_reg_mr(pd_, host_buf_, frame_bytes_, IBV_ACCESS_LOCAL_WRITE);
    if (host_mr_ == nullptr) die("bg_nic host MR reg failed");
    gpu_mr_ = register_gpu_dmabuf_mr(
        pd_, gpu_.aligned_ptr, gpu_.usable_bytes,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_RELAXED_ORDERING);

    ibv_qp_init_attr qp_attr = {};
    qp_attr.send_cq = cq_;
    qp_attr.recv_cq = cq_;
    qp_attr.qp_type = IBV_QPT_RC;
    qp_attr.cap.max_send_wr = 16;
    qp_attr.cap.max_recv_wr = 4;
    qp_attr.cap.max_send_sge = 1;
    qp_attr.cap.max_recv_sge = 1;
    req_qp_ = ibv_create_qp(pd_, &qp_attr);
    rsp_qp_ = ibv_create_qp(pd_, &qp_attr);
    if (req_qp_ == nullptr || rsp_qp_ == nullptr) die("bg_nic QP create failed");
    modify_rc_qp_loopback(req_qp_, port_attr, cfg.port, rsp_qp_->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));
    modify_rc_qp_loopback(rsp_qp_, port_attr, cfg.port, req_qp_->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));

    stop_flag_.store(false, std::memory_order_relaxed);
    bytes_written_.store(0, std::memory_order_relaxed);
    running_ = true;
    worker_ = std::thread([this]() { run_loop(); });
  }

  void reset_counter() { bytes_written_.store(0, std::memory_order_relaxed); }

  uint64_t bytes_written() const { return bytes_written_.load(std::memory_order_relaxed); }

  void stop() {
    if (!running_) return;
    stop_flag_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
    if (req_qp_ != nullptr) ibv_destroy_qp(req_qp_);
    if (rsp_qp_ != nullptr) ibv_destroy_qp(rsp_qp_);
    if (gpu_mr_ != nullptr) ibv_dereg_mr(gpu_mr_);
    if (host_mr_ != nullptr) ibv_dereg_mr(host_mr_);
    if (cq_ != nullptr) ibv_destroy_cq(cq_);
    if (pd_ != nullptr) ibv_dealloc_pd(pd_);
    cudaSetDevice(device_);
    free_gpu_dmabuf_backing(gpu_);
    if (host_buf_ != nullptr) cudaFreeHost(host_buf_);
    req_qp_ = nullptr;
    rsp_qp_ = nullptr;
    gpu_mr_ = nullptr;
    host_mr_ = nullptr;
    cq_ = nullptr;
    pd_ = nullptr;
    host_buf_ = nullptr;
    running_ = false;
  }

 private:
  static constexpr uint32_t kDepth = 4;

  void post_write(uint32_t slot) {
    ibv_sge sge = {};
    sge.addr = reinterpret_cast<uint64_t>(host_buf_);
    sge.length = frame_bytes_u32_;
    sge.lkey = host_mr_->lkey;
    ibv_send_wr wr = {};
    wr.wr_id = slot;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr =
        static_cast<uint64_t>(gpu_.aligned_ptr) + static_cast<uint64_t>(slot) * frame_bytes_;
    wr.wr.rdma.rkey = gpu_mr_->rkey;
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(req_qp_, &wr, &bad) != 0) {
      die(std::string("bg_nic ibv_post_send(RDMA_WRITE) failed: ") + std::strerror(errno));
    }
  }

  void run_loop() {
    uint32_t inflight = 0;
    for (uint32_t s = 0; s < kDepth; ++s) {
      post_write(s);
      inflight += 1u;
    }
    auto last_progress = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    while (inflight > 0u) {
      ibv_wc wcs[kDepth];
      const int n = ibv_poll_cq(cq_, static_cast<int>(kDepth), wcs);
      if (n < 0) die("bg_nic ibv_poll_cq failed");
      if (n > 0) {
        last_progress = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
          if (wcs[i].status != IBV_WC_SUCCESS) {
            die(std::string("bg_nic WC error: ") + ibv_wc_status_str(wcs[i].status));
          }
          inflight -= 1u;
          bytes_written_.fetch_add(frame_bytes_, std::memory_order_relaxed);
          if (!stop_flag_.load(std::memory_order_relaxed)) {
            const uint32_t slot = static_cast<uint32_t>(wcs[i].wr_id % kDepth);
            post_write(slot);
            inflight += 1u;
          }
        }
      } else if ((++spins & 0xFFFu) == 0u) {
        if (std::chrono::steady_clock::now() - last_progress > std::chrono::seconds(10)) {
          die("bg_nic timed out waiting for RDMA_WRITE completions");
        }
      }
    }
  }

  int device_ = 0;
  size_t frame_bytes_ = 0;
  uint32_t frame_bytes_u32_ = 0;
  GpuBuffer gpu_;
  void* host_buf_ = nullptr;
  ibv_pd* pd_ = nullptr;
  ibv_cq* cq_ = nullptr;
  ibv_mr* host_mr_ = nullptr;
  ibv_mr* gpu_mr_ = nullptr;
  ibv_qp* req_qp_ = nullptr;
  ibv_qp* rsp_qp_ = nullptr;
  std::atomic<bool> stop_flag_{false};
  std::atomic<uint64_t> bytes_written_{0};
  std::thread worker_;
  bool running_ = false;
};

BandwidthResult run_bandwidth_probe(ibv_context* ib_ctx, const ibv_port_attr& port_attr,
                                    const ibv_gid& local_gid, const Config& cfg) {
  BandwidthResult res;
  if (cfg.bw_bytes == 0 || cfg.bw_iters == 0) return res;
  if (cfg.bw_bytes > static_cast<size_t>(UINT32_MAX) - cfg.header_bytes) {
    die("bw probe frame (--header-bytes + --bw-bytes) exceeds 32-bit ibv_sge.length bound");
  }
  const size_t frame_bytes = cfg.header_bytes + cfg.bw_bytes;
  check_rdma_msg_size(frame_bytes, port_attr, "bw probe frame (--header-bytes + --bw-bytes)");
  const uint32_t header_bytes_u32 = checked_u32_sge_length(cfg.header_bytes, "bw probe header");
  const uint32_t bw_bytes_u32 = checked_u32_sge_length(cfg.bw_bytes, "bw probe payload");
  const uint32_t frame_bytes_u32 = checked_u32_sge_length(frame_bytes, "bw probe frame");
  res.ran = true;
  res.bytes = cfg.bw_bytes;
  res.iters = cfg.bw_iters;

  unsigned char* send_buf = nullptr;
  unsigned char* recv_buf = nullptr;
  check_cuda(cudaHostAlloc(&send_buf, frame_bytes, cudaHostAllocPortable), "bw send host alloc");
  check_cuda(cudaHostAlloc(&recv_buf, frame_bytes, cudaHostAllocPortable), "bw recv host alloc");
  for (size_t i = 0; i < frame_bytes; ++i) {
    send_buf[i] = static_cast<unsigned char>((i * 131u + 7u) & 0xFFu);
  }
  GpuBuffer gpu = alloc_gpu_dmabuf_backing(cfg.device, cfg.bw_bytes, cfg.alloc_mode);

  // 1) Pinned H2D rate (also warms up PCIe Gen5 link and copy engine).
  cudaStream_t copy_stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "bw copy stream");
  std::chrono::steady_clock::time_point h2d_start;
  for (uint32_t i = 0; i <= cfg.bw_iters; ++i) {
    check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(gpu.aligned_ptr), send_buf + cfg.header_bytes,
                               cfg.bw_bytes, cudaMemcpyHostToDevice, copy_stream),
               "bw h2d");
    if (i == 0) {
      check_cuda(cudaStreamSynchronize(copy_stream), "bw h2d warmup sync");
      h2d_start = std::chrono::steady_clock::now();
    }
  }
  check_cuda(cudaStreamSynchronize(copy_stream), "bw h2d final sync");
  const double h2d_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - h2d_start).count();
  res.h2d_gbps = (static_cast<double>(cfg.bw_iters) * static_cast<double>(cfg.bw_bytes)) / h2d_s /
                 1e9;
  check_cuda(cudaStreamDestroy(copy_stream), "bw destroy copy stream");

  // 2) Loopback RDMA SEND: host, GPU RO=1, GPU RO=0.
  ibv_pd* pd = ibv_alloc_pd(ib_ctx);
  ibv_cq* cq = ibv_create_cq(ib_ctx, 16, nullptr, nullptr, 0);
  if (pd == nullptr || cq == nullptr) die("bw probe pd/cq setup failed");
  ibv_mr* send_mr = ibv_reg_mr(pd, send_buf, frame_bytes, IBV_ACCESS_LOCAL_WRITE);
  ibv_mr* recv_mr = ibv_reg_mr(pd, recv_buf, frame_bytes, IBV_ACCESS_LOCAL_WRITE);
  if (send_mr == nullptr || recv_mr == nullptr) die("bw probe host MR reg failed");
  ibv_mr* gpu_mr_ro1 = register_gpu_dmabuf_mr(
      pd, gpu.aligned_ptr, gpu.usable_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_RELAXED_ORDERING);
  ibv_mr* gpu_mr_ro0 =
      register_gpu_dmabuf_mr(pd, gpu.aligned_ptr, gpu.usable_bytes, IBV_ACCESS_LOCAL_WRITE);

  ibv_qp_init_attr qp_attr = {};
  qp_attr.send_cq = cq;
  qp_attr.recv_cq = cq;
  qp_attr.qp_type = IBV_QPT_RC;
  qp_attr.cap.max_send_wr = 4;
  qp_attr.cap.max_recv_wr = 4;
  qp_attr.cap.max_send_sge = 2;
  qp_attr.cap.max_recv_sge = 2;
  ibv_qp* qp_tx = ibv_create_qp(pd, &qp_attr);
  ibv_qp* qp_rx = ibv_create_qp(pd, &qp_attr);
  if (qp_tx == nullptr || qp_rx == nullptr) die("bw probe QP create failed");
  modify_rc_qp_loopback(qp_tx, port_attr, cfg.port, qp_rx->qp_num, local_gid,
                        static_cast<uint32_t>(cfg.gid_index));
  modify_rc_qp_loopback(qp_rx, port_attr, cfg.port, qp_tx->qp_num, local_gid,
                        static_cast<uint32_t>(cfg.gid_index));

  auto measure_mode = [&](int mode) -> double {
    // mode: 0=host, 1=gpu_ro1, 2=gpu_ro0
    if (mode != 0) {
      check_cuda(cudaMemset(reinterpret_cast<void*>(gpu.aligned_ptr), 0, cfg.bw_bytes),
                 "bw clear gpu");
      check_cuda(cudaDeviceSynchronize(), "bw clear gpu sync");
    }
    std::vector<double> samples;
    samples.reserve(cfg.bw_iters);
    for (uint32_t r = 0; r <= cfg.bw_iters; ++r) {
      ibv_sge recv_sge[2] = {};
      recv_sge[0] = {reinterpret_cast<uint64_t>(recv_buf), header_bytes_u32, recv_mr->lkey};
      if (mode == 0) {
        recv_sge[1] = {reinterpret_cast<uint64_t>(recv_buf + cfg.header_bytes), bw_bytes_u32,
                       recv_mr->lkey};
      } else {
        ibv_mr* target_mr = (mode == 1) ? gpu_mr_ro1 : gpu_mr_ro0;
        recv_sge[1] = {static_cast<uint64_t>(gpu.aligned_ptr), bw_bytes_u32, target_mr->lkey};
      }
      ibv_recv_wr rwr = {};
      rwr.wr_id = 1;
      rwr.sg_list = recv_sge;
      rwr.num_sge = 2;
      ibv_recv_wr* bad_r = nullptr;
      if (ibv_post_recv(qp_rx, &rwr, &bad_r) != 0) die("bw probe ibv_post_recv failed");

      ibv_sge send_sge = {reinterpret_cast<uint64_t>(send_buf), frame_bytes_u32, send_mr->lkey};
      ibv_send_wr swr = {};
      swr.wr_id = 2;
      swr.sg_list = &send_sge;
      swr.num_sge = 1;
      swr.opcode = IBV_WR_SEND;
      swr.send_flags = IBV_SEND_SIGNALED;
      ibv_send_wr* bad_s = nullptr;

      const auto t0 = std::chrono::steady_clock::now();
      if (ibv_post_send(qp_tx, &swr, &bad_s) != 0) die("bw probe ibv_post_send failed");
      int done = 0;
      while (done < 2) {
        ibv_wc wc = {};
        const int n = ibv_poll_cq(cq, 1, &wc);
        if (n < 0) die("bw probe ibv_poll_cq failed");
        if (n == 1) {
          if (wc.status != IBV_WC_SUCCESS) {
            die(std::string("bw probe WC error: ") + ibv_wc_status_str(wc.status));
          }
          done += 1;
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
          die("bw probe timed out waiting for completions");
        }
      }
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (r > 0) samples.push_back(sec);
    }
    if (mode != 0) {
      std::vector<unsigned char> verify(cfg.bw_bytes);
      check_cuda(cudaMemcpy(verify.data(), reinterpret_cast<void*>(gpu.aligned_ptr), cfg.bw_bytes,
                            cudaMemcpyDeviceToHost),
                 "bw verify D2H");
      if (std::memcmp(verify.data(), send_buf + cfg.header_bytes, cfg.bw_bytes) != 0) {
        die("bw probe GPU payload verification mismatch");
      }
    }
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(cfg.bw_bytes) / samples[samples.size() / 2] / 1e9;
  };

  res.host_gbps = measure_mode(0);
  res.gpu_ro1_gbps = measure_mode(1);
  res.gpu_ro0_gbps = measure_mode(2);
  if (res.host_gbps > 0.0 && res.h2d_gbps > 0.0) {
    res.pinned_path_gbps = 1.0 / (1.0 / res.host_gbps + 1.0 / res.h2d_gbps);
  }

  ibv_destroy_qp(qp_tx);
  ibv_destroy_qp(qp_rx);
  ibv_dereg_mr(gpu_mr_ro0);
  ibv_dereg_mr(gpu_mr_ro1);
  ibv_dereg_mr(recv_mr);
  ibv_dereg_mr(send_mr);
  ibv_destroy_cq(cq);
  ibv_dealloc_pd(pd);
  free_gpu_dmabuf_backing(gpu);
  cudaFreeHost(recv_buf);
  cudaFreeHost(send_buf);
  return res;
}

struct ArmResources {
  // Per-rank RX resources (each rank has its own PD, CQ, QP, header MR, and GPU dma-buf MR,
  // mirroring CuteafdRdmaRcEndpointHandle).
  std::vector<ibv_pd*> rx_pd;
  std::vector<ibv_cq*> rx_cq;
  std::vector<ibv_qp*> rx_qp;
  std::vector<ibv_mr*> rx_header_mr;
  std::vector<ibv_mr*> rx_landing_mr;
  std::vector<ibv_mr*> rx_dummy_payload_mr;  // Used only in positive control Case A.

  // Per-rank flush resources (allocated only when flush_mode == "per-rank" && do_flush).
  std::vector<ibv_cq*> rx_flush_cq;
  std::vector<ibv_qp*> rx_flush_req_qp;
  std::vector<ibv_qp*> rx_flush_rsp_qp;
  std::vector<ibv_mr*> rx_flush_gpu_mr;     // Strict RO=0 MR if landing MR has RO=1.
  std::vector<ibv_mr*> rx_flush_scratch_mr;

  // Shared TX generator resources simulating N independent Spark peers.
  ibv_pd* tx_pd = nullptr;
  ibv_cq* tx_cq = nullptr;
  std::vector<ibv_qp*> tx_qp;
  ibv_mr* tx_mr = nullptr;

  // Single-flush resources (allocated when flush_mode == "single" && do_flush).
  ibv_pd* flush_pd = nullptr;
  ibv_cq* flush_cq = nullptr;
  ibv_qp* flush_req_qp = nullptr;
  ibv_qp* flush_rsp_qp = nullptr;
  ibv_mr* flush_gpu_mr = nullptr;
  ibv_mr* flush_scratch_mr = nullptr;

  // Host buffers (pinned).
  unsigned char* tx_buf = nullptr;             // [2][ranks][frame_bytes]
  unsigned char* rx_header_buf = nullptr;      // [ranks][slots][header_bytes]
  unsigned char* dummy_payload_buf = nullptr;  // [payload_bytes] for positive control
  uint32_t* flush_scratch = nullptr;           // [ranks * 16] (64B stride per rank)

  // GPU BAR1 landing backing.
  GpuBuffer gpu;
  size_t rank_region_bytes = 0;
  std::vector<CUdeviceptr> rank_gpu_base;

  // CUDA stream, captured graphs, sync words, error counters.
  cudaStream_t verify_stream = nullptr;
  std::vector<cudaGraphExec_t> graph_exec;
  uint32_t* sync_words_host = nullptr;  // [0]=landed, [1..slots]=consumed, [slots+1]=mismatch_flag
  CUdeviceptr sync_words_dev = 0;
  uint32_t* d_seq = nullptr;
  uint32_t* d_error_count = nullptr;
  unsigned long long* d_error_words = nullptr;
  MismatchInfo* d_first_mismatch = nullptr;

  void destroy() {
    // Quiesce all QPs BEFORE deregistering MRs or freeing backing buffers!
    for (ibv_qp* qp : rx_flush_req_qp) {
      if (qp != nullptr) ibv_destroy_qp(qp);
    }
    for (ibv_qp* qp : rx_flush_rsp_qp) {
      if (qp != nullptr) ibv_destroy_qp(qp);
    }
    if (flush_req_qp != nullptr) ibv_destroy_qp(flush_req_qp);
    if (flush_rsp_qp != nullptr) ibv_destroy_qp(flush_rsp_qp);
    for (ibv_qp* qp : tx_qp) {
      if (qp != nullptr) ibv_destroy_qp(qp);
    }
    for (ibv_qp* qp : rx_qp) {
      if (qp != nullptr) ibv_destroy_qp(qp);
    }

    for (ibv_mr* mr : rx_flush_scratch_mr) {
      if (mr != nullptr) ibv_dereg_mr(mr);
    }
    for (ibv_mr* mr : rx_flush_gpu_mr) {
      if (mr != nullptr) ibv_dereg_mr(mr);
    }
    for (ibv_mr* mr : rx_dummy_payload_mr) {
      if (mr != nullptr) ibv_dereg_mr(mr);
    }
    for (ibv_mr* mr : rx_landing_mr) {
      if (mr != nullptr) ibv_dereg_mr(mr);
    }
    for (ibv_mr* mr : rx_header_mr) {
      if (mr != nullptr) ibv_dereg_mr(mr);
    }
    if (flush_scratch_mr != nullptr) ibv_dereg_mr(flush_scratch_mr);
    if (flush_gpu_mr != nullptr) ibv_dereg_mr(flush_gpu_mr);
    if (tx_mr != nullptr) ibv_dereg_mr(tx_mr);

    for (ibv_cq* cq : rx_flush_cq) {
      if (cq != nullptr) ibv_destroy_cq(cq);
    }
    for (ibv_cq* cq : rx_cq) {
      if (cq != nullptr) ibv_destroy_cq(cq);
    }
    if (flush_cq != nullptr) ibv_destroy_cq(flush_cq);
    if (tx_cq != nullptr) ibv_destroy_cq(tx_cq);

    for (ibv_pd* pd : rx_pd) {
      if (pd != nullptr) ibv_dealloc_pd(pd);
    }
    if (flush_pd != nullptr) ibv_dealloc_pd(flush_pd);
    if (tx_pd != nullptr) ibv_dealloc_pd(tx_pd);

    for (cudaGraphExec_t exec : graph_exec) {
      if (exec != nullptr) cudaGraphExecDestroy(exec);
    }
    if (verify_stream != nullptr) cudaStreamDestroy(verify_stream);
    if (d_first_mismatch != nullptr) cudaFree(d_first_mismatch);
    if (d_error_words != nullptr) cudaFree(d_error_words);
    if (d_error_count != nullptr) cudaFree(d_error_count);
    if (d_seq != nullptr) cudaFree(d_seq);
    free_gpu_dmabuf_backing(gpu);

    if (sync_words_host != nullptr) cudaFreeHost(sync_words_host);
    if (flush_scratch != nullptr) cudaFreeHost(flush_scratch);
    if (dummy_payload_buf != nullptr) cudaFreeHost(dummy_payload_buf);
    if (rx_header_buf != nullptr) cudaFreeHost(rx_header_buf);
    if (tx_buf != nullptr) cudaFreeHost(tx_buf);

    *this = ArmResources{};
  }
};

ArmResources build_arm_resources(ibv_context* ib_ctx, const ibv_port_attr& port_attr,
                                 const ibv_gid& local_gid, const Config& cfg,
                                 const ArmSpec& arm) {
  ArmResources r;
  const long page_sz_long = sysconf(_SC_PAGESIZE);
  if (page_sz_long <= 0) die("sysconf(_SC_PAGESIZE) failed");
  const size_t host_page = static_cast<size_t>(page_sz_long);

  const uint32_t ranks = cfg.ranks;
  const uint32_t slots = cfg.slots;
  const size_t frame_bytes = cfg.header_bytes + cfg.payload_bytes;
  check_rdma_msg_size(frame_bytes, port_attr, "arm frame (--header-bytes + --payload-bytes)");
  const uint32_t payload_words = static_cast<uint32_t>(cfg.payload_bytes / sizeof(uint64_t));

  // Page-aligned GPU landing region per rank so each rank exports its own interior dma-buf range.
  r.rank_region_bytes = align_up(slots * cfg.payload_bytes, host_page);
  const size_t total_gpu_bytes = align_up(ranks * r.rank_region_bytes, host_page);
  r.gpu = alloc_gpu_dmabuf_backing(cfg.device, total_gpu_bytes, cfg.alloc_mode);
  check_cuda(cudaMemset(reinterpret_cast<void*>(r.gpu.aligned_ptr), 0, total_gpu_bytes),
             "clear arm gpu landing");
  check_cuda(cudaStreamSynchronize(nullptr), "clear arm gpu landing sync");
  r.rank_gpu_base.resize(ranks);
  for (uint32_t rank = 0; rank < ranks; ++rank) {
    r.rank_gpu_base[rank] = r.gpu.aligned_ptr + static_cast<CUdeviceptr>(rank * r.rank_region_bytes);
  }

  // Pinned host buffers.
  const size_t tx_total = 2ull * ranks * frame_bytes;
  const size_t rx_hdr_total = static_cast<size_t>(ranks) * slots * cfg.header_bytes;
  const size_t scratch_bytes = static_cast<size_t>(ranks) * 64u;
  check_cuda(cudaHostAlloc(&r.tx_buf, tx_total, cudaHostAllocPortable), "alloc tx_buf");
  check_cuda(cudaHostAlloc(&r.rx_header_buf, rx_hdr_total, cudaHostAllocPortable),
             "alloc rx_header_buf");
  check_cuda(cudaHostAlloc(&r.dummy_payload_buf, cfg.payload_bytes, cudaHostAllocPortable),
             "alloc dummy_payload_buf");
  check_cuda(cudaHostAlloc(&r.flush_scratch, scratch_bytes, cudaHostAllocPortable),
             "alloc flush_scratch");
  std::memset(r.tx_buf, 0, tx_total);
  std::memset(r.rx_header_buf, 0, rx_hdr_total);
  std::memset(r.dummy_payload_buf, 0, cfg.payload_bytes);
  std::memset(r.flush_scratch, 0, scratch_bytes);

  // Mapped pinned host sync words for cuStreamWaitValue32 / cuStreamWriteValue32,
  // each placed on its own 64-byte cache line to avoid PCIe/L3 false sharing.
  const size_t sync_bytes = align_up((slots + 2u) * kSyncWordStrideU32 * sizeof(uint32_t), 4096u);
  check_cuda(cudaHostAlloc(&r.sync_words_host, sync_bytes,
                           cudaHostAllocMapped | cudaHostAllocPortable),
             "alloc sync_words_host");
  std::memset(r.sync_words_host, 0, sync_bytes);
  void* sync_dev_ptr = nullptr;
  check_cuda(cudaHostGetDevicePointer(&sync_dev_ptr, r.sync_words_host, 0),
             "cudaHostGetDevicePointer(sync_words)");
  r.sync_words_dev = reinterpret_cast<CUdeviceptr>(sync_dev_ptr);

  // Device verifier state.
  check_cuda(cudaMalloc(&r.d_seq, sizeof(uint32_t)), "alloc d_seq");
  check_cuda(cudaMalloc(&r.d_error_count, sizeof(uint32_t)), "alloc d_error_count");
  check_cuda(cudaMalloc(&r.d_error_words, sizeof(unsigned long long)), "alloc d_error_words");
  check_cuda(cudaMalloc(&r.d_first_mismatch, sizeof(MismatchInfo)), "alloc d_first_mismatch");

  // CUDA stream + captured verification CUDA Graphs (1 per slot).
  check_cuda(cudaStreamCreateWithFlags(&r.verify_stream, cudaStreamNonBlocking),
             "create verify_stream");
  r.graph_exec.resize(slots, nullptr);
  volatile uint32_t* mapped_mismatch_flag = reinterpret_cast<volatile uint32_t*>(
      r.sync_words_dev + static_cast<CUdeviceptr>((slots + 1u) * kSyncWordStrideU32 * sizeof(uint32_t)));
  for (uint32_t slot = 0; slot < slots; ++slot) {
    RankSlotPtrs ptrs = {};
    for (uint32_t rank = 0; rank < ranks; ++rank) {
      ptrs.ptrs[rank] =
          reinterpret_cast<const uint64_t*>(r.rank_gpu_base[rank] + slot * cfg.payload_bytes);
    }
    cudaGraph_t graph = nullptr;
    check_cuda(cudaStreamBeginCapture(r.verify_stream, cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCapture");
    verify_landing_kernel<<<ranks, 128, 0, r.verify_stream>>>(
        ptrs, payload_words, r.d_seq, slot, r.d_error_count, r.d_error_words, r.d_first_mismatch,
        mapped_mismatch_flag);
    advance_seq_kernel<<<1, 1, 0, r.verify_stream>>>(r.d_seq);
    check_cuda(cudaStreamEndCapture(r.verify_stream, &graph), "cudaStreamEndCapture");
    check_cuda(cudaGraphInstantiate(&r.graph_exec[slot], graph, 0), "cudaGraphInstantiate");
    check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy");
  }

  // TX generator PD / CQ / MR / QPs.
  r.tx_pd = ibv_alloc_pd(ib_ctx);
  r.tx_cq = ibv_create_cq(ib_ctx, static_cast<int>(std::max<uint32_t>(64u, ranks * 8u)), nullptr,
                          nullptr, 0);
  if (r.tx_pd == nullptr || r.tx_cq == nullptr) die("TX pd/cq setup failed");
  r.tx_mr = ibv_reg_mr(r.tx_pd, r.tx_buf, tx_total, IBV_ACCESS_LOCAL_WRITE);
  if (r.tx_mr == nullptr) die("TX MR reg failed");
  r.tx_qp.resize(ranks, nullptr);

  // Per-rank RX PDs, CQs, QPs, MRs.
  r.rx_pd.resize(ranks, nullptr);
  r.rx_cq.resize(ranks, nullptr);
  r.rx_qp.resize(ranks, nullptr);
  r.rx_header_mr.resize(ranks, nullptr);
  r.rx_landing_mr.resize(ranks, nullptr);
  r.rx_dummy_payload_mr.resize(ranks, nullptr);

  const bool per_rank_flush = arm.do_flush && (cfg.flush_mode == "per-rank");
  if (per_rank_flush) {
    r.rx_flush_cq.resize(ranks, nullptr);
    r.rx_flush_req_qp.resize(ranks, nullptr);
    r.rx_flush_rsp_qp.resize(ranks, nullptr);
    r.rx_flush_gpu_mr.resize(ranks, nullptr);
    r.rx_flush_scratch_mr.resize(ranks, nullptr);
  }

  int landing_access = IBV_ACCESS_LOCAL_WRITE;
  if (arm.relaxed_ordering) {
    landing_access |= IBV_ACCESS_RELAXED_ORDERING;
  } else if (per_rank_flush) {
    // Option A endpoint-local strict MR: rkey stays strictly local.
    landing_access |= IBV_ACCESS_REMOTE_READ;
  }

  for (uint32_t rank = 0; rank < ranks; ++rank) {
    r.rx_pd[rank] = ibv_alloc_pd(ib_ctx);
    r.rx_cq[rank] = ibv_create_cq(ib_ctx, 32, nullptr, nullptr, 0);
    if (r.rx_pd[rank] == nullptr || r.rx_cq[rank] == nullptr) die("RX pd/cq setup failed");

    unsigned char* rank_hdr_ptr = r.rx_header_buf + static_cast<size_t>(rank) * slots * cfg.header_bytes;
    r.rx_header_mr[rank] =
        ibv_reg_mr(r.rx_pd[rank], rank_hdr_ptr, slots * cfg.header_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (r.rx_header_mr[rank] == nullptr) die("RX header MR reg failed");

    r.rx_landing_mr[rank] =
        register_gpu_dmabuf_mr(r.rx_pd[rank], r.rank_gpu_base[rank], r.rank_region_bytes, landing_access);
    r.rx_dummy_payload_mr[rank] =
        ibv_reg_mr(r.rx_pd[rank], r.dummy_payload_buf, cfg.payload_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (r.rx_dummy_payload_mr[rank] == nullptr) die("RX dummy MR reg failed");

    ibv_qp_init_attr rx_qp_attr = {};
    rx_qp_attr.send_cq = r.rx_cq[rank];
    rx_qp_attr.recv_cq = r.rx_cq[rank];
    rx_qp_attr.qp_type = IBV_QPT_RC;
    rx_qp_attr.cap.max_send_wr = 4;
    rx_qp_attr.cap.max_recv_wr = static_cast<uint32_t>(std::max<uint32_t>(8u, slots * 2u));
    rx_qp_attr.cap.max_send_sge = 2;
    rx_qp_attr.cap.max_recv_sge = 2;
    r.rx_qp[rank] = ibv_create_qp(r.rx_pd[rank], &rx_qp_attr);
    if (r.rx_qp[rank] == nullptr) die("RX QP create failed");

    ibv_qp_init_attr tx_qp_attr = {};
    tx_qp_attr.send_cq = r.tx_cq;
    tx_qp_attr.recv_cq = r.tx_cq;
    tx_qp_attr.qp_type = IBV_QPT_RC;
    tx_qp_attr.cap.max_send_wr = 8;
    tx_qp_attr.cap.max_recv_wr = 4;
    tx_qp_attr.cap.max_send_sge = 2;
    tx_qp_attr.cap.max_recv_sge = 2;
    r.tx_qp[rank] = ibv_create_qp(r.tx_pd, &tx_qp_attr);
    if (r.tx_qp[rank] == nullptr) die("TX QP create failed");

    modify_rc_qp_loopback(r.tx_qp[rank], port_attr, cfg.port, r.rx_qp[rank]->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));
    modify_rc_qp_loopback(r.rx_qp[rank], port_attr, cfg.port, r.tx_qp[rank]->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));

    if (per_rank_flush) {
      r.rx_flush_cq[rank] = ibv_create_cq(ib_ctx, 16, nullptr, nullptr, 0);
      if (r.rx_flush_cq[rank] == nullptr) die("per-rank flush CQ create failed");
      if (arm.relaxed_ordering) {
        // Strict RO=0 remote-read MR on the same endpoint PD/GPU range.
        r.rx_flush_gpu_mr[rank] = register_gpu_dmabuf_mr(
            r.rx_pd[rank], r.rank_gpu_base[rank], r.rank_region_bytes,
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
      }
      r.rx_flush_scratch_mr[rank] = ibv_reg_mr(
          r.rx_pd[rank], r.flush_scratch + static_cast<size_t>(rank) * 16u, 64u,
          IBV_ACCESS_LOCAL_WRITE);
      if (r.rx_flush_scratch_mr[rank] == nullptr) die("per-rank flush scratch MR failed");

      ibv_qp_init_attr f_attr = {};
      f_attr.send_cq = r.rx_flush_cq[rank];
      f_attr.recv_cq = r.rx_flush_cq[rank];
      f_attr.qp_type = IBV_QPT_RC;
      f_attr.cap.max_send_wr = 8;
      f_attr.cap.max_recv_wr = 4;
      f_attr.cap.max_send_sge = 1;
      f_attr.cap.max_recv_sge = 1;
      r.rx_flush_req_qp[rank] = ibv_create_qp(r.rx_pd[rank], &f_attr);
      r.rx_flush_rsp_qp[rank] = ibv_create_qp(r.rx_pd[rank], &f_attr);
      if (r.rx_flush_req_qp[rank] == nullptr || r.rx_flush_rsp_qp[rank] == nullptr) {
        die("per-rank flush QP create failed");
      }
      modify_rc_qp_loopback(r.rx_flush_req_qp[rank], port_attr, cfg.port,
                            r.rx_flush_rsp_qp[rank]->qp_num, local_gid,
                            static_cast<uint32_t>(cfg.gid_index));
      modify_rc_qp_loopback(r.rx_flush_rsp_qp[rank], port_attr, cfg.port,
                            r.rx_flush_req_qp[rank]->qp_num, local_gid,
                            static_cast<uint32_t>(cfg.gid_index));
    }
  }

  if (arm.do_flush && cfg.flush_mode == "single") {
    r.flush_pd = ibv_alloc_pd(ib_ctx);
    r.flush_cq = ibv_create_cq(ib_ctx, 16, nullptr, nullptr, 0);
    if (r.flush_pd == nullptr || r.flush_cq == nullptr) die("single flush pd/cq failed");
    r.flush_gpu_mr = register_gpu_dmabuf_mr(r.flush_pd, r.gpu.aligned_ptr, total_gpu_bytes,
                                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
    r.flush_scratch_mr = ibv_reg_mr(r.flush_pd, r.flush_scratch, 64u, IBV_ACCESS_LOCAL_WRITE);
    if (r.flush_scratch_mr == nullptr) die("single flush scratch MR failed");

    ibv_qp_init_attr f_attr = {};
    f_attr.send_cq = r.flush_cq;
    f_attr.recv_cq = r.flush_cq;
    f_attr.qp_type = IBV_QPT_RC;
    f_attr.cap.max_send_wr = 8;
    f_attr.cap.max_recv_wr = 4;
    f_attr.cap.max_send_sge = 1;
    f_attr.cap.max_recv_sge = 1;
    r.flush_req_qp = ibv_create_qp(r.flush_pd, &f_attr);
    r.flush_rsp_qp = ibv_create_qp(r.flush_pd, &f_attr);
    if (r.flush_req_qp == nullptr || r.flush_rsp_qp == nullptr) die("single flush QP create failed");
    modify_rc_qp_loopback(r.flush_req_qp, port_attr, cfg.port, r.flush_rsp_qp->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));
    modify_rc_qp_loopback(r.flush_rsp_qp, port_attr, cfg.port, r.flush_req_qp->qp_num, local_gid,
                          static_cast<uint32_t>(cfg.gid_index));
  }

  return r;
}

void reset_arm_device_state(ArmResources& r, const Config& cfg) {
  const uint32_t init_seq = 1u;
  const uint32_t zero_u32 = 0u;
  const unsigned long long zero_ull = 0ull;
  MismatchInfo zero_mm = {};
  check_cuda(cudaMemcpy(r.d_seq, &init_seq, sizeof(init_seq), cudaMemcpyHostToDevice), "init d_seq");
  check_cuda(cudaMemcpy(r.d_error_count, &zero_u32, sizeof(zero_u32), cudaMemcpyHostToDevice),
             "init d_error_count");
  check_cuda(cudaMemcpy(r.d_error_words, &zero_ull, sizeof(zero_ull), cudaMemcpyHostToDevice),
             "init d_error_words");
  check_cuda(cudaMemcpy(r.d_first_mismatch, &zero_mm, sizeof(zero_mm), cudaMemcpyHostToDevice),
             "init d_first_mismatch");
  check_cuda(cudaStreamSynchronize(nullptr), "reset arm device state sync");
  for (uint32_t i = 0; i < cfg.slots + 2u; ++i) {
    reinterpret_cast<std::atomic<uint32_t>*>(r.sync_words_host + i * kSyncWordStrideU32)
        ->store(0u, std::memory_order_release);
  }
}

void drain_tx_cq(ibv_cq* tx_cq, int expected_count, const char* context_label) {
  int drained = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  uint32_t spins = 0;
  while (drained < expected_count) {
    ibv_wc wcs[16];
    const int n = ibv_poll_cq(tx_cq, std::min(16, expected_count - drained), wcs);
    if (n < 0) die(std::string(context_label) + ": tx ibv_poll_cq failed");
    for (int i = 0; i < n; ++i) {
      if (wcs[i].status != IBV_WC_SUCCESS) {
        die(std::string(context_label) + ": tx WC failed: " + ibv_wc_status_str(wcs[i].status));
      }
    }
    drained += n;
    if (n == 0 && (++spins & 0xFFFu) == 0u) {
      if (std::chrono::steady_clock::now() > deadline) {
        die(std::string(context_label) + ": timed out draining TX CQ");
      }
    }
  }
}

enum class LoopMode {
  Normal,
  PositiveControl,
  EarlyPublish,
};

ArmResult execute_arm_loop(ArmResources& r, const Config& cfg, const ArmSpec& arm,
                           const DeviceAttrs& attrs, uint64_t total_iters, LoopMode mode,
                           BackgroundH2DFlood* bg_flood, BackgroundNicWriteFlood* bg_nic) {
  reset_arm_device_state(r, cfg);

  const bool positive_control_mode = (mode == LoopMode::PositiveControl);
  const bool early_publish_mode = (mode == LoopMode::EarlyPublish);

  ArmResult out;
  if (positive_control_mode) {
    out.name = "positive_control";
  } else if (early_publish_mode) {
    out.name = "early_publish_control";
  } else {
    out.name = arm.name;
  }
  out.relaxed_ordering = arm.relaxed_ordering;
  out.do_flush = arm.do_flush;
  out.iters_requested = total_iters;
  out.last_observed_rank_counts.assign(cfg.ranks, 0ull);
  if (positive_control_mode) {
    out.per_wave_checks.reserve(static_cast<size_t>(total_iters));
  }

  const uint32_t ranks = cfg.ranks;
  const uint32_t slots = cfg.slots;
  const size_t frame_bytes = cfg.header_bytes + cfg.payload_bytes;
  const uint32_t header_bytes_u32 = checked_u32_sge_length(cfg.header_bytes, "arm header");
  const uint32_t payload_bytes_u32 = checked_u32_sge_length(cfg.payload_bytes, "arm payload");
  const uint32_t frame_bytes_u32 = checked_u32_sge_length(frame_bytes, "arm frame");
  const uint32_t payload_words = static_cast<uint32_t>(cfg.payload_bytes / sizeof(uint64_t));
  const uint64_t sample_stride = std::max<uint64_t>(1ull, total_iters / kLatencySampleCap);

  std::vector<double> flush_us_samples;
  std::vector<double> publish_us_samples;
  std::vector<double> iter_us_samples;
  const size_t reserve_n = static_cast<size_t>(std::min<uint64_t>(total_iters, kLatencySampleCap + 16));
  if (arm.do_flush && mode == LoopMode::Normal) flush_us_samples.reserve(reserve_n);
  publish_us_samples.reserve(reserve_n);
  iter_us_samples.reserve(reserve_n);

  auto* host_landed = reinterpret_cast<std::atomic<uint32_t>*>(r.sync_words_host + 0);
  auto* host_mismatch_flag = reinterpret_cast<std::atomic<uint32_t>*>(
      r.sync_words_host + (slots + 1u) * kSyncWordStrideU32);
  const CUdeviceptr dev_landed = r.sync_words_dev;

  int tx_outstanding[2] = {0, 0};
  std::vector<uint8_t> rx_done(ranks, 0);

  if (bg_flood != nullptr) bg_flood->reset_counter();
  if (bg_nic != nullptr) bg_nic->reset_counter();
  const auto arm_start = std::chrono::steady_clock::now();

  uint64_t iter = 0;
  for (; iter < total_iters; ++iter) {
    const auto iter_t0 = std::chrono::steady_clock::now();
    const uint32_t seq = static_cast<uint32_t>(iter + 1ull);
    const uint32_t slot = static_cast<uint32_t>(iter % slots);
    const uint32_t parity = static_cast<uint32_t>(iter & 1ull);
    const bool sample_this = (iter % sample_stride) == 0ull;

    // 1) Ensure previous wave (seq - 1) completed on GPU BEFORE queueing seq so:
    //    (a) `slot` is 100% idle before RDMA writes target it,
    //    (b) --stop-on-mismatch exits cleanly without queueing a spurious wave, and
    //    (c) after step 2, the GPU Command Processor immediately steps onto and
    //        actively spins on cuStreamWaitValue32(landed >= seq) during RDMA TX/RX!
    if (iter > 0) {
      const uint32_t prev_slot = static_cast<uint32_t>((iter - 1ull) % slots);
      auto* prev_consumed = reinterpret_cast<std::atomic<uint32_t>*>(
          r.sync_words_host + (1u + prev_slot) * kSyncWordStrideU32);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      uint32_t spins = 0;
      while (prev_consumed->load(std::memory_order_acquire) < seq - 1u) {
        if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() > deadline) {
          die(out.name + ": timed out waiting for GPU consumed word at seq=" + std::to_string(seq));
        }
      }
      if (mode == LoopMode::Normal && cfg.stop_on_mismatch &&
          host_mismatch_flag->load(std::memory_order_acquire) != 0u) {
        break;
      }
    }

    // 2) Pre-queue cuStreamWaitValue32 + captured CUDA Graph + consumed marker
    //    BEFORE filling/posting this wave's RDMA traffic (matches DECODE_GRAPH_BUCKETS=off).
    const CUdeviceptr dev_consumed =
        r.sync_words_dev +
        static_cast<CUdeviceptr>((slot + 1u) * kSyncWordStrideU32 * sizeof(uint32_t));
    check_cu(cuStreamWaitValue32(reinterpret_cast<CUstream>(r.verify_stream), dev_landed, seq,
                                 attrs.wait_flags_used),
             "cuStreamWaitValue32");
    check_cuda(cudaGraphLaunch(r.graph_exec[slot], r.verify_stream), "cudaGraphLaunch");
    check_cu(cuStreamWriteValue32(reinterpret_cast<CUstream>(r.verify_stream), dev_consumed, seq,
                                  CU_STREAM_WRITE_VALUE_DEFAULT),
             "cuStreamWriteValue32");
    const cudaError_t qerr = cudaStreamQuery(r.verify_stream);
    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
      check_cuda(qerr, "cudaStreamQuery(verify_stream)");
    }

    // 3) Drain TX completions for `parity` before refilling tx_buf[parity].
    if (tx_outstanding[parity] > 0) {
      drain_tx_cq(r.tx_cq, tx_outstanding[parity], out.name.c_str());
      tx_outstanding[parity] = 0;
    }

    // 4) Stamp per-rank headers and unique per-(seq, rank, word) payloads into tx_buf[parity].
    unsigned char* tx_base = r.tx_buf + static_cast<size_t>(parity) * ranks * frame_bytes;
    for (uint32_t rank = 0; rank < ranks; ++rank) {
      unsigned char* frame = tx_base + static_cast<size_t>(rank) * frame_bytes;
      FrameHeader hdr = {};
      hdr.magic = kFrameMagic;
      hdr.seq = seq;
      hdr.rank = rank;
      hdr.slot = slot;
      hdr.payload_bytes = cfg.payload_bytes;
      hdr.tag = expected_word(seq, rank, 0u);
      std::memcpy(frame, &hdr, sizeof(hdr));
      auto* words = reinterpret_cast<uint64_t*>(frame + cfg.header_bytes);
      for (uint32_t w = 0; w < payload_words; ++w) {
        words[w] = expected_word(seq, rank, w);
      }
      // Positive control Case B (seq == 10): intentionally leave ONLY the final 8 bytes
      // of rank (ranks - 1) carrying stale (seq - 1) data.
      if (positive_control_mode && seq == 10u && rank == ranks - 1u) {
        words[payload_words - 1u] = expected_word(seq - 1u, rank, payload_words - 1u);
      }
    }

    // 5) Post 2-SGE scatter receives on all N independent RX QPs BEFORE TX sends.
    for (uint32_t rank = 0; rank < ranks; ++rank) {
      unsigned char* hdr_dst =
          r.rx_header_buf + (static_cast<size_t>(rank) * slots + slot) * cfg.header_bytes;
      ibv_sge recv_sge[2] = {};
      recv_sge[0].addr = reinterpret_cast<uint64_t>(hdr_dst);
      recv_sge[0].length = header_bytes_u32;
      recv_sge[0].lkey = r.rx_header_mr[rank]->lkey;

      // Positive control Case A (seq == 9): redirect rank (ranks - 1)'s payload SGE
      // to dummy host scratch so GPU BAR1 retains truly stale VRAM bytes while header+CQE succeed.
      if (positive_control_mode && seq == 9u && rank == ranks - 1u) {
        recv_sge[1].addr = reinterpret_cast<uint64_t>(r.dummy_payload_buf);
        recv_sge[1].length = payload_bytes_u32;
        recv_sge[1].lkey = r.rx_dummy_payload_mr[rank]->lkey;
      } else {
        recv_sge[1].addr =
            static_cast<uint64_t>(r.rank_gpu_base[rank] + static_cast<CUdeviceptr>(slot) * cfg.payload_bytes);
        recv_sge[1].length = payload_bytes_u32;
        recv_sge[1].lkey = r.rx_landing_mr[rank]->lkey;
      }
      ibv_recv_wr rwr = {};
      rwr.wr_id = (static_cast<uint64_t>(seq) << 8) | rank;
      rwr.sg_list = recv_sge;
      rwr.num_sge = 2;
      ibv_recv_wr* bad_r = nullptr;
      if (ibv_post_recv(r.rx_qp[rank], &rwr, &bad_r) != 0) {
        die(out.name + ": ibv_post_recv failed at seq=" + std::to_string(seq));
      }
    }

    // 6) Post TX SENDs in rotated rank order; when --delay-last-rank-us > 0, vary the
    //    delayed rank across all 0..ranks via (iter / delay_every) % ranks.
    const bool apply_delay =
        (mode == LoopMode::Normal && cfg.delay_last_rank_us > 0 && cfg.delay_every > 0 &&
         (iter % cfg.delay_every) == 0ull);
    uint32_t start_rank = static_cast<uint32_t>(iter % ranks);
    if (apply_delay) {
      const uint32_t delayed_rank = static_cast<uint32_t>((iter / cfg.delay_every) % ranks);
      start_rank = (delayed_rank + 1u) % ranks;
    }
    for (uint32_t k = 0; k < ranks; ++k) {
      if (apply_delay && k == ranks - 1u) {
        const auto until =
            std::chrono::steady_clock::now() + std::chrono::microseconds(cfg.delay_last_rank_us);
        while (std::chrono::steady_clock::now() < until) {
          // Busy-spin stagger to model delayed last-arriving Spark rank.
        }
      }
      const uint32_t rank = (start_rank + k) % ranks;
      unsigned char* frame = tx_base + static_cast<size_t>(rank) * frame_bytes;
      ibv_sge send_sge = {};
      send_sge.addr = reinterpret_cast<uint64_t>(frame);
      send_sge.length = frame_bytes_u32;
      send_sge.lkey = r.tx_mr->lkey;
      ibv_send_wr swr = {};
      swr.wr_id = (static_cast<uint64_t>(seq) << 8) | rank;
      swr.sg_list = &send_sge;
      swr.num_sge = 1;
      swr.opcode = IBV_WR_SEND;
      swr.send_flags = IBV_SEND_SIGNALED;
      ibv_send_wr* bad_s = nullptr;
      if (ibv_post_send(r.tx_qp[rank], &swr, &bad_s) != 0) {
        die(out.name + ": ibv_post_send failed at seq=" + std::to_string(seq));
      }
    }
    tx_outstanding[parity] = static_cast<int>(ranks);

    // Early-publish timing control: release Counter::Landed IMMEDIATELY after posting
    // TX sends, BEFORE polling RX CQs, to prove the GPU consumer behind cuStreamWaitValue32
    // races fast enough to observe real in-flight DMA stale reads.
    if (early_publish_mode) {
      host_landed->store(seq, std::memory_order_release);
    }

    // 7) Poll ONLY the N independent RX CQs (never wait for TX CQEs before publishing Landed).
    //    Rotate CQ scan starting index by (iter % ranks) so ready CQs do not always bias
    //    last_observed_rank toward ranks - 1.
    std::fill(rx_done.begin(), rx_done.end(), static_cast<uint8_t>(0));
    uint32_t rx_completed = 0;
    const uint32_t poll_start = static_cast<uint32_t>(iter % ranks);
    uint32_t last_observed_rank = poll_start;
    const auto rx_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    uint32_t rx_spins = 0;
    while (rx_completed < ranks) {
      bool progressed = false;
      for (uint32_t k = 0; k < ranks; ++k) {
        const uint32_t rank = (poll_start + k) % ranks;
        if (rx_done[rank]) continue;
        ibv_wc wc = {};
        const int n = ibv_poll_cq(r.rx_cq[rank], 1, &wc);
        if (n < 0) die(out.name + ": rx ibv_poll_cq failed");
        if (n == 1) {
          if (wc.status != IBV_WC_SUCCESS) {
            die(out.name + ": rx WC error on rank " + std::to_string(rank) + ": " +
                ibv_wc_status_str(wc.status));
          }
          // Validate the 96 B Host DRAM header (mirrors verbs/landing.rs:127-143).
          const unsigned char* hdr_ptr =
              r.rx_header_buf + (static_cast<size_t>(rank) * slots + slot) * cfg.header_bytes;
          FrameHeader hdr = {};
          std::memcpy(&hdr, hdr_ptr, sizeof(hdr));
          if (hdr.magic != kFrameMagic || hdr.seq != seq || hdr.rank != rank || hdr.slot != slot ||
              hdr.payload_bytes != cfg.payload_bytes) {
            die(out.name + ": host header validation mismatch at seq=" + std::to_string(seq) +
                " rank=" + std::to_string(rank));
          }
          rx_done[rank] = 1;
          rx_completed += 1;
          last_observed_rank = rank;
          progressed = true;
        }
      }
      if (!progressed && (++rx_spins & 0xFFFu) == 0u) {
        if (std::chrono::steady_clock::now() > rx_deadline) {
          die(out.name + ": timed out polling RX CQs at seq=" + std::to_string(seq));
        }
      }
    }
    out.last_observed_rank_counts[last_observed_rank] += 1ull;

    const auto rx_done_t = std::chrono::steady_clock::now();

    // 8) Optional 4-byte strict RO=0 loopback BAR1 RDMA_READ flush.
    if (arm.do_flush && mode == LoopMode::Normal) {
      const auto flush_t0 = rx_done_t;
      if (cfg.flush_mode == "single") {
        // Exploratory single-flush mode: target the tail 4 bytes of last_observed_rank's slice.
        const uint64_t target_addr =
            static_cast<uint64_t>(r.rank_gpu_base[last_observed_rank]) +
            static_cast<uint64_t>(slot) * cfg.payload_bytes +
            static_cast<uint64_t>(cfg.payload_bytes - 4u);
        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uint64_t>(r.flush_scratch);
        sge.length = 4u;
        sge.lkey = r.flush_scratch_mr->lkey;
        ibv_send_wr fwr = {};
        fwr.wr_id = seq;
        fwr.sg_list = &sge;
        fwr.num_sge = 1;
        fwr.opcode = IBV_WR_RDMA_READ;
        fwr.send_flags = IBV_SEND_SIGNALED;
        fwr.wr.rdma.remote_addr = target_addr;
        fwr.wr.rdma.rkey = r.flush_gpu_mr->rkey;
        ibv_send_wr* bad_f = nullptr;
        if (ibv_post_send(r.flush_req_qp, &fwr, &bad_f) != 0) {
          die(out.name + ": single flush ibv_post_send(RDMA_READ) failed");
        }
        const auto f_deadline = flush_t0 + std::chrono::seconds(10);
        uint32_t f_spins = 0;
        while (true) {
          ibv_wc wc = {};
          const int n = ibv_poll_cq(r.flush_cq, 1, &wc);
          if (n < 0) die(out.name + ": single flush ibv_poll_cq failed");
          if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) {
              die(out.name + ": single flush WC error: " + ibv_wc_status_str(wc.status));
            }
            break;
          }
          if ((++f_spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() > f_deadline) {
            die(out.name + ": single flush timed out");
          }
        }
      } else {
        // Endpoint-local flush (default): post 1 4B RDMA_READ per rank on its own PD/MR/QP, then poll all.
        for (uint32_t rank = 0; rank < ranks; ++rank) {
          const uint64_t target_addr =
              static_cast<uint64_t>(r.rank_gpu_base[rank]) +
              static_cast<uint64_t>(slot) * cfg.payload_bytes +
              static_cast<uint64_t>(cfg.payload_bytes - 4u);
          ibv_mr* target_mr =
              arm.relaxed_ordering ? r.rx_flush_gpu_mr[rank] : r.rx_landing_mr[rank];
          ibv_sge sge = {};
          sge.addr = reinterpret_cast<uint64_t>(r.flush_scratch + static_cast<size_t>(rank) * 16u);
          sge.length = 4u;
          sge.lkey = r.rx_flush_scratch_mr[rank]->lkey;
          ibv_send_wr fwr = {};
          fwr.wr_id = (static_cast<uint64_t>(seq) << 8) | rank;
          fwr.sg_list = &sge;
          fwr.num_sge = 1;
          fwr.opcode = IBV_WR_RDMA_READ;
          fwr.send_flags = IBV_SEND_SIGNALED;
          fwr.wr.rdma.remote_addr = target_addr;
          fwr.wr.rdma.rkey = target_mr->rkey;
          ibv_send_wr* bad_f = nullptr;
          if (ibv_post_send(r.rx_flush_req_qp[rank], &fwr, &bad_f) != 0) {
            die(out.name + ": per-rank flush ibv_post_send(RDMA_READ) failed");
          }
        }
        std::vector<uint8_t> f_done(ranks, 0);
        uint32_t f_completed = 0;
        const auto f_deadline = flush_t0 + std::chrono::seconds(10);
        uint32_t f_spins = 0;
        while (f_completed < ranks) {
          bool prog = false;
          for (uint32_t k = 0; k < ranks; ++k) {
            const uint32_t rank = (poll_start + k) % ranks;
            if (f_done[rank]) continue;
            ibv_wc wc = {};
            const int n = ibv_poll_cq(r.rx_flush_cq[rank], 1, &wc);
            if (n < 0) die(out.name + ": per-rank flush ibv_poll_cq failed");
            if (n == 1) {
              if (wc.status != IBV_WC_SUCCESS) {
                die(out.name + ": per-rank flush WC error: " + ibv_wc_status_str(wc.status));
              }
              f_done[rank] = 1;
              f_completed += 1;
              prog = true;
            }
          }
          if (!prog && (++f_spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() > f_deadline) {
            die(out.name + ": per-rank flush timed out");
          }
        }
      }
      if (sample_this) {
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - flush_t0)
                .count();
        flush_us_samples.push_back(us);
      }
    }

    // 9) Immediately publish Counter::Landed = seq (releasing prequeued cuStreamWaitValue32!).
    if (!early_publish_mode) {
      host_landed->store(seq, std::memory_order_release);
    }
    if (sample_this) {
      const auto pub_t = std::chrono::steady_clock::now();
      publish_us_samples.push_back(
          std::chrono::duration<double, std::micro>(pub_t - rx_done_t).count());
      iter_us_samples.push_back(
          std::chrono::duration<double, std::micro>(pub_t - iter_t0).count());
    }

    // Per-wave exact readout during the 16-wave data-injection positive control.
    if (positive_control_mode) {
      check_cuda(cudaStreamSynchronize(r.verify_stream), "positive control wave sync");
      WaveCheckResult wres;
      wres.seq = seq;
      unsigned long long w_words = 0ull;
      check_cuda(cudaMemcpy(&wres.error_count, r.d_error_count, sizeof(wres.error_count),
                            cudaMemcpyDeviceToHost),
                 "positive control read d_error_count");
      check_cuda(cudaMemcpy(&w_words, r.d_error_words, sizeof(w_words), cudaMemcpyDeviceToHost),
                 "positive control read d_error_words");
      check_cuda(cudaMemcpy(&wres.first_mismatch, r.d_first_mismatch, sizeof(wres.first_mismatch),
                            cudaMemcpyDeviceToHost),
                 "positive control read d_first_mismatch");
      wres.error_words = static_cast<uint64_t>(w_words);
      out.per_wave_checks.push_back(wres);

      // Reset per-wave error state while leaving d_seq intact for the next wave.
      const uint32_t zero_u32 = 0u;
      const unsigned long long zero_ull = 0ull;
      MismatchInfo zero_mm = {};
      check_cuda(cudaMemcpy(r.d_error_count, &zero_u32, sizeof(zero_u32), cudaMemcpyHostToDevice),
                 "positive control reset d_error_count");
      check_cuda(cudaMemcpy(r.d_error_words, &zero_ull, sizeof(zero_ull), cudaMemcpyHostToDevice),
                 "positive control reset d_error_words");
      check_cuda(cudaMemcpy(r.d_first_mismatch, &zero_mm, sizeof(zero_mm), cudaMemcpyHostToDevice),
                 "positive control reset d_first_mismatch");
      check_cuda(cudaStreamSynchronize(nullptr), "positive control reset sync");
      host_mismatch_flag->store(0u, std::memory_order_release);
    }
  }

  // Drain any remaining TX completions and synchronize GPU verification stream.
  for (int p = 0; p < 2; ++p) {
    if (tx_outstanding[p] > 0) {
      drain_tx_cq(r.tx_cq, tx_outstanding[p], out.name.c_str());
      tx_outstanding[p] = 0;
    }
  }
  check_cuda(cudaStreamSynchronize(r.verify_stream), "final verify_stream sync");
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - arm_start).count();

  out.iters_completed = iter;
  out.elapsed_s = elapsed_s;
  if (positive_control_mode) {
    uint64_t total_err = 0;
    uint64_t total_words = 0;
    for (const WaveCheckResult& w : out.per_wave_checks) {
      total_err += w.error_count;
      total_words += w.error_words;
      if (!out.has_first_mismatch && w.first_mismatch.recorded != 0u) {
        out.has_first_mismatch = true;
        out.first_mismatch = w.first_mismatch;
      }
    }
    out.mismatches = total_err;
    out.mismatched_words = total_words;
  } else {
    uint32_t error_count = 0;
    unsigned long long error_words = 0;
    MismatchInfo first_mm = {};
    check_cuda(cudaMemcpy(&error_count, r.d_error_count, sizeof(error_count), cudaMemcpyDeviceToHost),
               "read d_error_count");
    check_cuda(cudaMemcpy(&error_words, r.d_error_words, sizeof(error_words), cudaMemcpyDeviceToHost),
               "read d_error_words");
    check_cuda(cudaMemcpy(&first_mm, r.d_first_mismatch, sizeof(first_mm), cudaMemcpyDeviceToHost),
               "read d_first_mismatch");
    out.mismatches = error_count;
    out.mismatched_words = error_words;
    out.has_first_mismatch = (first_mm.recorded != 0u);
    out.first_mismatch = first_mm;
  }

  if (out.mismatches > 0ull) {
    out.verdict = "mismatch_reproduced";
  } else if (out.iters_completed < out.iters_requested) {
    out.verdict = "incomplete";
  } else {
    out.verdict = "clean";
  }

  if (bg_flood != nullptr && elapsed_s > 0.0) {
    out.bg_h2d_gbps = static_cast<double>(bg_flood->bytes_copied()) / elapsed_s / 1e9;
  }
  if (bg_nic != nullptr && elapsed_s > 0.0) {
    out.bg_nic_gbps = static_cast<double>(bg_nic->bytes_written()) / elapsed_s / 1e9;
  }

  if (!flush_us_samples.empty()) {
    std::sort(flush_us_samples.begin(), flush_us_samples.end());
    out.flush_us_p50 = percentile_sorted(flush_us_samples, 50.0);
    out.flush_us_p99 = percentile_sorted(flush_us_samples, 99.0);
    out.flush_us_max = flush_us_samples.back();
  }
  if (!publish_us_samples.empty()) {
    std::sort(publish_us_samples.begin(), publish_us_samples.end());
    out.publish_delay_us_p50 = percentile_sorted(publish_us_samples, 50.0);
    out.publish_delay_us_p99 = percentile_sorted(publish_us_samples, 99.0);
  }
  if (!iter_us_samples.empty()) {
    std::sort(iter_us_samples.begin(), iter_us_samples.end());
    out.iter_us_p50 = percentile_sorted(iter_us_samples, 50.0);
    out.iter_us_p99 = percentile_sorted(iter_us_samples, 99.0);
  }
  return out;
}

std::vector<ArmSpec> parse_arms(const std::string& csv) {
  std::vector<ArmSpec> out;
  if (csv == "all") {
    return {
        {"ro_noflush", true, false},
        {"noro_noflush", false, false},
        {"ro_flush", true, true},
        {"noro_flush", false, true},
    };
  }
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item = trim_copy(item);
    if (item.empty()) continue;
    if (item == "ro_noflush") {
      out.push_back({"ro_noflush", true, false});
    } else if (item == "noro_noflush") {
      out.push_back({"noro_noflush", false, false});
    } else if (item == "ro_flush") {
      out.push_back({"ro_flush", true, true});
    } else if (item == "noro_flush") {
      out.push_back({"noro_flush", false, true});
    } else {
      die("Unknown arm '" + item +
          "' (expected ro_noflush, noro_noflush, ro_flush, noro_flush, or all)");
    }
  }
  return out;
}

void print_usage(const char* argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "\n"
      "Phase 1 cross-Root-Complex GPUDirect RDMA dma-buf visibility & latency probe (Item #390).\n"
      "\n"
      "Options:\n"
      "  --device <int>              CUDA device ordinal (default: 0)\n"
      "  --ib-dev <name>             Infiniband/RoCE device name (default: mlx5_0)\n"
      "  --port <int>                RDMA port number (default: 1)\n"
      "  --gid-index <int>           RoCE GID index, or -1 to auto-detect RoCE v2 (default: -1)\n"
      "  --ranks <int>               Independent loopback RC QP pairs (1..32, default: 8)\n"
      "  --slots <int>               Rotating GPU BAR1 landing slots (1..16, default: 4)\n"
      "  --header-bytes <bytes>      Host DRAM header SGE size (32..4096, default: 96)\n"
      "  --payload-bytes <bytes>     GPU BAR1 payload SGE size (mult of 128, 256..67108864, default: 12288)\n"
      "  --iterations <N>            Iterations per arm (default: 1000000)\n"
      "  --early-publish-iters <N>   Initial waves for early-publish timing control (default: 64)\n"
      "  --early-publish-advisory    Report early-publish control without exiting 2 on 0 mismatches\n"
      "                              (keeps deterministic data-injection control mandatory)\n"
      "  --early-publish-strict      Require early-publish control to observe >= 1 mismatch (default)\n"
      "  --arms <csv>                Comma list of ro_noflush,noro_noflush,ro_flush,noro_flush|all\n"
      "  --flush-mode <mode>         per-rank (1/endpoint, default) or single (1/wave, exploratory)\n"
      "  --alloc-mode <mode>         cudamalloc (matches production) or vmm (cuMemCreate)\n"
      "  --positive-control          Run mandatory data-injection + early-publish controls (default)\n"
      "  --no-positive-control       Skip both positive controls (not recommended)\n"
      "  --only-positive-control     Run data-injection + early-publish controls only and exit\n"
      "  --bg-h2d                    Enable concurrent pinned H2D PCIe/DF saturation thread\n"
      "  --no-bg-h2d                 Disable concurrent H2D saturation (default)\n"
      "  --bg-h2d-bytes <bytes>      Background H2D transfer size (default: 33554432 = 32 MiB)\n"
      "  --bg-nic                    Enable concurrent mlx5 loopback RDMA_WRITE P2P BAR1 flood\n"
      "  --no-bg-nic                 Disable concurrent NIC P2P write flood (default)\n"
      "  --bg-nic-bytes <bytes>      Background NIC RDMA_WRITE frame size (4096..67108864, default: 1048576)\n"
      "  --bw-bytes <bytes>          Bandwidth probe payload size (0 to skip, or 1..1073741824, default: 67108864)\n"
      "  --bw-iters <N>              Timed rounds for RO=1 vs RO=0 BW probe (default: 8)\n"
      "  --delay-last-rank-us <N>    Busy-spin stagger before rotating delayed rank (default: 0)\n"
      "  --delay-every <N>           Period in iterations for --delay-last-rank-us (default: 64)\n"
      "  --stop-on-mismatch          Stop an arm promptly after first detected mismatch\n"
      "  --fail-on-mismatch          Exit with code 3 if any arm reproduces a mismatch (default: off)\n"
      "  --no-fail-on-mismatch       Keep exit code 0 for diagnostic capture on arm mismatch (default)\n"
      "  --json                      Emit structured JSON only to stdout\n"
      "  --json-out <path>           Also write structured JSON report to <path>\n"
      "  --help, -h                  Show this help and exit (does not touch CUDA or RDMA)\n"
      "\n"
      "Exit codes:\n"
      "  0  Completed cleanly (controls passed; and if --fail-on-mismatch, all arms clean)\n"
      "  1  CLI, CUDA, RDMA, or timeout error\n"
      "  2  Mandatory data-injection control failed (or strict early-publish control saw 0 mismatches)\n"
      "  3  --fail-on-mismatch set and >= 1 measurement arm reproduced a mismatch\n",
      argv0);
}

Config parse_args(int argc, char** argv) {
  Config cfg;
  auto require_val = [&](int& i, const char* opt) -> const char* {
    if (i + 1 >= argc) die(std::string("Missing argument for ") + opt);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (arg == "--device") {
      cfg.device = std::stoi(require_val(i, "--device"));
    } else if (arg == "--ib-dev") {
      cfg.ib_dev = require_val(i, "--ib-dev");
    } else if (arg == "--port") {
      cfg.port = static_cast<uint32_t>(std::stoul(require_val(i, "--port")));
    } else if (arg == "--gid-index") {
      cfg.gid_index = std::stoi(require_val(i, "--gid-index"));
    } else if (arg == "--ranks") {
      cfg.ranks = static_cast<uint32_t>(std::stoul(require_val(i, "--ranks")));
    } else if (arg == "--slots") {
      cfg.slots = static_cast<uint32_t>(std::stoul(require_val(i, "--slots")));
    } else if (arg == "--header-bytes") {
      cfg.header_bytes = std::stoull(require_val(i, "--header-bytes"));
    } else if (arg == "--payload-bytes") {
      cfg.payload_bytes = std::stoull(require_val(i, "--payload-bytes"));
    } else if (arg == "--iterations") {
      cfg.iterations = std::stoull(require_val(i, "--iterations"));
    } else if (arg == "--early-publish-iters") {
      cfg.early_publish_iters = std::stoull(require_val(i, "--early-publish-iters"));
    } else if (arg == "--early-publish-advisory") {
      cfg.early_publish_advisory = true;
    } else if (arg == "--early-publish-strict") {
      cfg.early_publish_advisory = false;
    } else if (arg == "--arms") {
      cfg.arms_csv = require_val(i, "--arms");
    } else if (arg == "--flush-mode") {
      cfg.flush_mode = require_val(i, "--flush-mode");
    } else if (arg == "--alloc-mode") {
      cfg.alloc_mode = require_val(i, "--alloc-mode");
    } else if (arg == "--positive-control") {
      cfg.run_positive_control = true;
    } else if (arg == "--no-positive-control") {
      cfg.run_positive_control = false;
    } else if (arg == "--only-positive-control") {
      cfg.run_positive_control = true;
      cfg.only_positive_control = true;
    } else if (arg == "--bg-h2d") {
      cfg.bg_h2d = true;
    } else if (arg == "--no-bg-h2d") {
      cfg.bg_h2d = false;
    } else if (arg == "--bg-h2d-bytes") {
      cfg.bg_h2d_bytes = std::stoull(require_val(i, "--bg-h2d-bytes"));
    } else if (arg == "--bg-nic") {
      cfg.bg_nic = true;
    } else if (arg == "--no-bg-nic") {
      cfg.bg_nic = false;
    } else if (arg == "--bg-nic-bytes") {
      cfg.bg_nic_bytes = std::stoull(require_val(i, "--bg-nic-bytes"));
    } else if (arg == "--bw-bytes") {
      cfg.bw_bytes = std::stoull(require_val(i, "--bw-bytes"));
    } else if (arg == "--bw-iters") {
      cfg.bw_iters = static_cast<uint32_t>(std::stoul(require_val(i, "--bw-iters")));
    } else if (arg == "--delay-last-rank-us") {
      cfg.delay_last_rank_us = static_cast<uint32_t>(std::stoul(require_val(i, "--delay-last-rank-us")));
    } else if (arg == "--delay-every") {
      cfg.delay_every = static_cast<uint32_t>(std::stoul(require_val(i, "--delay-every")));
    } else if (arg == "--stop-on-mismatch") {
      cfg.stop_on_mismatch = true;
    } else if (arg == "--fail-on-mismatch") {
      cfg.fail_on_mismatch = true;
    } else if (arg == "--no-fail-on-mismatch") {
      cfg.fail_on_mismatch = false;
    } else if (arg == "--json") {
      cfg.json_stdout = true;
    } else if (arg == "--json-out") {
      cfg.json_out_path = require_val(i, "--json-out");
    } else {
      die("Unknown option: " + arg + " (use --help)");
    }
  }

  if (cfg.device < 0) die("--device must be >= 0");
  if (cfg.port == 0 || cfg.port > 255) die("--port must be 1..255");
  if (cfg.ranks == 0 || cfg.ranks > kMaxRanks) die("--ranks must be 1..32");
  if (cfg.slots == 0 || cfg.slots > kMaxSlots) die("--slots must be 1..16");
  if (cfg.header_bytes < sizeof(FrameHeader) || cfg.header_bytes > 4096) {
    die("--header-bytes must be 32..4096");
  }
  if (cfg.payload_bytes < 256 || cfg.payload_bytes > kMaxPayloadBytes ||
      (cfg.payload_bytes % 128u) != 0u) {
    die("--payload-bytes must be 256.." + std::to_string(kMaxPayloadBytes) +
        " and a multiple of 128");
  }
  if (cfg.payload_bytes > static_cast<size_t>(UINT32_MAX) - cfg.header_bytes) {
    die("--header-bytes + --payload-bytes must be <= UINT32_MAX");
  }
  if (cfg.iterations == 0 || cfg.iterations >= (1ull << 30)) {
    die("--iterations must be 1..1073741823 (32-bit cyclic stream wait bound)");
  }
  if (cfg.early_publish_iters == 0 || cfg.early_publish_iters > 100000ull) {
    die("--early-publish-iters must be 1..100000");
  }
  if (cfg.bg_h2d_bytes < 4096 || cfg.bg_h2d_bytes > kMaxBgH2dBytes) {
    die("--bg-h2d-bytes must be 4096.." + std::to_string(kMaxBgH2dBytes));
  }
  if (cfg.bg_nic_bytes < 4096 || cfg.bg_nic_bytes > kMaxBgNicBytes) {
    die("--bg-nic-bytes must be 4096.." + std::to_string(kMaxBgNicBytes));
  }
  if (cfg.bw_bytes > kMaxBwBytes) {
    die("--bw-bytes must be 0 (skip) or 1.." + std::to_string(kMaxBwBytes));
  }
  if (cfg.bw_bytes > 0 && cfg.bw_bytes > static_cast<size_t>(UINT32_MAX) - cfg.header_bytes) {
    die("--header-bytes + --bw-bytes must be <= UINT32_MAX");
  }
  if (cfg.flush_mode != "single" && cfg.flush_mode != "per-rank") {
    die("--flush-mode must be 'per-rank' or 'single'");
  }
  if (cfg.alloc_mode != "cudamalloc" && cfg.alloc_mode != "vmm") {
    die("--alloc-mode must be 'cudamalloc' or 'vmm'");
  }
  return cfg;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out += c;
  }
  return out;
}

std::string hex_u64(uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

std::string hex_u16(uint16_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%04x", static_cast<unsigned>(v));
  return std::string(buf);
}

std::string build_json_report(const Config& cfg, const DeviceAttrs& attrs,
                              const PciRoStatus& nic_pci, const PciRoStatus& gpu_pci,
                              const std::string& hca_type, const std::string& fw_ver,
                              const std::string& gid_str, bool same_rc,
                              const BandwidthResult& bw, const PositiveControlSummary& pos,
                              const std::vector<ArmResult>& arms) {
  uint64_t total_completed_iterations = 0;
  bool all_arms_completed = true;
  bool any_arm_mismatch = false;
  for (const ArmResult& a : arms) {
    total_completed_iterations += a.iters_completed;
    if (a.iters_completed < a.iters_requested) all_arms_completed = false;
    if (a.mismatches > 0ull) any_arm_mismatch = true;
  }
  std::string overall_verdict;
  if (pos.ran && !pos.pass) {
    overall_verdict = "control_failed";
  } else if (arms.empty()) {
    overall_verdict = "controls_only_pass";
  } else if (any_arm_mismatch) {
    overall_verdict = "mismatch_reproduced";
  } else if (!all_arms_completed) {
    overall_verdict = "incomplete";
  } else {
    overall_verdict = "all_arms_clean";
  }

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n";
  os << "  \"config\": {\n"
     << "    \"device\": " << cfg.device << ",\n"
     << "    \"ib_dev\": \"" << json_escape(cfg.ib_dev) << "\",\n"
     << "    \"port\": " << cfg.port << ",\n"
     << "    \"gid_index\": " << cfg.gid_index << ",\n"
     << "    \"gid\": \"" << json_escape(gid_str) << "\",\n"
     << "    \"ranks\": " << cfg.ranks << ",\n"
     << "    \"slots\": " << cfg.slots << ",\n"
     << "    \"header_bytes\": " << cfg.header_bytes << ",\n"
     << "    \"payload_bytes\": " << cfg.payload_bytes << ",\n"
     << "    \"iterations\": " << cfg.iterations << ",\n"
     << "    \"early_publish_iters\": " << cfg.early_publish_iters << ",\n"
     << "    \"early_publish_advisory\": " << (cfg.early_publish_advisory ? "true" : "false") << ",\n"
     << "    \"flush_mode\": \"" << json_escape(cfg.flush_mode) << "\",\n"
     << "    \"alloc_mode\": \"" << json_escape(cfg.alloc_mode) << "\",\n"
     << "    \"bg_h2d\": " << (cfg.bg_h2d ? "true" : "false") << ",\n"
     << "    \"bg_h2d_bytes\": " << cfg.bg_h2d_bytes << ",\n"
     << "    \"bg_nic\": " << (cfg.bg_nic ? "true" : "false") << ",\n"
     << "    \"bg_nic_bytes\": " << cfg.bg_nic_bytes << ",\n"
     << "    \"delay_last_rank_us\": " << cfg.delay_last_rank_us << ",\n"
     << "    \"delay_every\": " << cfg.delay_every << ",\n"
     << "    \"stop_on_mismatch\": " << (cfg.stop_on_mismatch ? "true" : "false") << ",\n"
     << "    \"fail_on_mismatch\": " << (cfg.fail_on_mismatch ? "true" : "false") << "\n"
     << "  },\n";

  os << "  \"topology_and_attrs\": {\n"
     << "    \"gpu_name\": \"" << json_escape(attrs.name) << "\",\n"
     << "    \"gpu_pci_bdf\": \"" << json_escape(gpu_pci.bdf) << "\",\n"
     << "    \"gpu_root_bus\": \"" << json_escape(gpu_pci.root_bus) << "\",\n"
     << "    \"gpu_pcie_ro_status\": \"" << json_escape(gpu_pci.status) << "\",\n"
     << "    \"gpu_pcie_ro_enable\": " << gpu_pci.ro_enable << ",\n"
     << "    \"ib_hca_type\": \"" << json_escape(hca_type) << "\",\n"
     << "    \"ib_fw_ver\": \"" << json_escape(fw_ver) << "\",\n"
     << "    \"ib_pci_bdf\": \"" << json_escape(nic_pci.bdf) << "\",\n"
     << "    \"ib_root_bus\": \"" << json_escape(nic_pci.root_bus) << "\",\n"
     << "    \"nic_pcie_ro_status\": \"" << json_escape(nic_pci.status) << "\",\n"
     << "    \"nic_pcie_ro_enable\": " << nic_pci.ro_enable << ",\n"
     << "    \"nic_pcie_devctl\": \"" << (nic_pci.readable ? hex_u16(nic_pci.devctl) : "unreadable")
     << "\",\n"
     << "    \"same_root_complex\": " << (same_rc ? "true" : "false") << ",\n"
     << "    \"dma_buf_supported\": " << attrs.dma_buf_supported << ",\n"
     << "    \"gpudirect_rdma_supported\": " << attrs.gpudirect_rdma_supported << ",\n"
     << "    \"gpu_direct_rdma_writes_ordering\": " << attrs.writes_ordering << ",\n"
     << "    \"can_flush_remote_writes\": " << attrs.can_flush_remote_writes << ",\n"
     << "    \"gpu_direct_rdma_flush_writes_options\": " << attrs.flush_writes_options << ",\n"
     << "    \"cu_stream_wait_value_flags\": " << attrs.wait_flags_used << "\n"
     << "  },\n";

  os << "  \"bandwidth\": {\n"
     << "    \"ran\": " << (bw.ran ? "true" : "false") << ",\n"
     << "    \"bytes\": " << bw.bytes << ",\n"
     << "    \"iters\": " << bw.iters << ",\n"
     << "    \"h2d_gbps\": " << bw.h2d_gbps << ",\n"
     << "    \"host_gbps\": " << bw.host_gbps << ",\n"
     << "    \"pinned_path_gbps\": " << bw.pinned_path_gbps << ",\n"
     << "    \"gpu_ro1_gbps\": " << bw.gpu_ro1_gbps << ",\n"
     << "    \"gpu_ro0_gbps\": " << bw.gpu_ro0_gbps << "\n"
     << "  },\n";

  os << "  \"positive_control\": {\n"
     << "    \"ran\": " << (pos.ran ? "true" : "false") << ",\n"
     << "    \"pass\": " << (pos.pass ? "true" : "false") << ",\n"
     << "    \"clean_waves_ok\": " << (pos.clean_waves_ok ? "true" : "false") << ",\n"
     << "    \"skipped_write_ok\": " << (pos.skipped_write_ok ? "true" : "false") << ",\n"
     << "    \"stale_tail_ok\": " << (pos.stale_tail_ok ? "true" : "false") << ",\n"
     << "    \"early_publish_ok\": " << (pos.early_publish_ok ? "true" : "false") << ",\n"
     << "    \"early_publish_passed\": " << (pos.early_publish_passed ? "true" : "false") << ",\n"
     << "    \"early_publish_advisory\": " << (pos.early_publish_advisory ? "true" : "false") << ",\n"
     << "    \"early_publish_attempts\": " << pos.early_publish_attempts << ",\n"
     << "    \"mismatches\": " << pos.mismatches << ",\n"
     << "    \"mismatched_words\": " << pos.mismatched_words << ",\n"
     << "    \"early_publish_iters\": " << pos.early_publish_iters << ",\n"
     << "    \"early_publish_mismatches\": " << pos.early_publish_mismatches << ",\n"
     << "    \"early_publish_mismatched_words\": " << pos.early_publish_mismatched_words << ",\n"
     << "    \"wave9\": {\n"
     << "      \"error_count\": " << pos.wave9.error_count << ",\n"
     << "      \"error_words\": " << pos.wave9.error_words << ",\n"
     << "      \"rank\": " << pos.wave9.first_mismatch.rank << ",\n"
     << "      \"slot\": " << pos.wave9.first_mismatch.slot << ",\n"
     << "      \"min_word_idx\": " << pos.wave9.first_mismatch.min_word_idx << ",\n"
     << "      \"max_word_idx\": " << pos.wave9.first_mismatch.max_word_idx << "\n"
     << "    },\n"
     << "    \"wave10\": {\n"
     << "      \"error_count\": " << pos.wave10.error_count << ",\n"
     << "      \"error_words\": " << pos.wave10.error_words << ",\n"
     << "      \"rank\": " << pos.wave10.first_mismatch.rank << ",\n"
     << "      \"slot\": " << pos.wave10.first_mismatch.slot << ",\n"
     << "      \"word_idx\": " << pos.wave10.first_mismatch.word_idx << "\n"
     << "    }";
  if (pos.early_publish_has_first_mismatch) {
    os << ",\n"
       << "    \"early_publish_first_mismatch\": {\n"
       << "      \"seq\": " << pos.early_publish_first_mismatch.seq << ",\n"
       << "      \"rank\": " << pos.early_publish_first_mismatch.rank << ",\n"
       << "      \"slot\": " << pos.early_publish_first_mismatch.slot << ",\n"
       << "      \"word_idx\": " << pos.early_publish_first_mismatch.word_idx << ",\n"
       << "      \"min_word_idx\": " << pos.early_publish_first_mismatch.min_word_idx << ",\n"
       << "      \"max_word_idx\": " << pos.early_publish_first_mismatch.max_word_idx << ",\n"
       << "      \"expected\": \"" << hex_u64(pos.early_publish_first_mismatch.expected) << "\",\n"
       << "      \"observed\": \"" << hex_u64(pos.early_publish_first_mismatch.observed) << "\"\n"
       << "    }\n";
  } else {
    os << "\n";
  }
  os << "  },\n";

  os << "  \"completed_iterations\": " << total_completed_iterations << ",\n"
     << "  \"all_arms_completed\": " << (all_arms_completed ? "true" : "false") << ",\n"
     << "  \"any_arm_mismatch\": " << (any_arm_mismatch ? "true" : "false") << ",\n"
     << "  \"overall_verdict\": \"" << json_escape(overall_verdict) << "\",\n";

  os << "  \"arms\": [\n";
  for (size_t i = 0; i < arms.size(); ++i) {
    const ArmResult& a = arms[i];
    os << "    {\n"
       << "      \"name\": \"" << json_escape(a.name) << "\",\n"
       << "      \"verdict\": \"" << json_escape(a.verdict) << "\",\n"
       << "      \"relaxed_ordering\": " << (a.relaxed_ordering ? "true" : "false") << ",\n"
       << "      \"do_flush\": " << (a.do_flush ? "true" : "false") << ",\n"
       << "      \"iters_requested\": " << a.iters_requested << ",\n"
       << "      \"iters_completed\": " << a.iters_completed << ",\n"
       << "      \"mismatches\": " << a.mismatches << ",\n"
       << "      \"mismatched_words\": " << a.mismatched_words << ",\n"
       << "      \"flush_us_p50\": " << a.flush_us_p50 << ",\n"
       << "      \"flush_us_p99\": " << a.flush_us_p99 << ",\n"
       << "      \"flush_us_max\": " << a.flush_us_max << ",\n"
       << "      \"publish_delay_us_p50\": " << a.publish_delay_us_p50 << ",\n"
       << "      \"publish_delay_us_p99\": " << a.publish_delay_us_p99 << ",\n"
       << "      \"iter_us_p50\": " << a.iter_us_p50 << ",\n"
       << "      \"iter_us_p99\": " << a.iter_us_p99 << ",\n"
       << "      \"elapsed_s\": " << a.elapsed_s << ",\n"
       << "      \"bg_h2d_gbps\": " << a.bg_h2d_gbps << ",\n"
       << "      \"bg_nic_gbps\": " << a.bg_nic_gbps << ",\n"
       << "      \"last_observed_rank_counts\": [";
    for (size_t r = 0; r < a.last_observed_rank_counts.size(); ++r) {
      if (r > 0) os << ", ";
      os << a.last_observed_rank_counts[r];
    }
    os << "]";
    if (a.has_first_mismatch) {
      os << ",\n      \"first_mismatch\": {\n"
         << "        \"seq\": " << a.first_mismatch.seq << ",\n"
         << "        \"rank\": " << a.first_mismatch.rank << ",\n"
         << "        \"slot\": " << a.first_mismatch.slot << ",\n"
         << "        \"word_idx\": " << a.first_mismatch.word_idx << ",\n"
         << "        \"min_word_idx\": " << a.first_mismatch.min_word_idx << ",\n"
         << "        \"max_word_idx\": " << a.first_mismatch.max_word_idx << ",\n"
         << "        \"expected\": \"" << hex_u64(a.first_mismatch.expected) << "\",\n"
         << "        \"observed\": \"" << hex_u64(a.first_mismatch.observed) << "\"\n"
         << "      }\n";
    } else {
      os << "\n";
    }
    os << "    }" << (i + 1 < arms.size() ? "," : "") << "\n";
  }
  os << "  ]\n";
  os << "}\n";
  return os.str();
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg = parse_args(argc, argv);
  const std::vector<ArmSpec> arm_specs = parse_arms(cfg.arms_csv);
  if (!cfg.only_positive_control && arm_specs.empty()) {
    die("--arms produced an empty arm list");
  }

  // Initialize CUDA driver + runtime context on requested device.
  check_cu(cuInit(0), "cuInit");
  int dev_count = 0;
  check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
  if (cfg.device >= dev_count) {
    die("Requested CUDA device " + std::to_string(cfg.device) + " out of range (count=" +
        std::to_string(dev_count) + ")");
  }
  check_cuda(cudaSetDevice(cfg.device), "cudaSetDevice");
  check_cuda(cudaFree(nullptr), "cudaFree(nullptr) context init");

  DeviceAttrs attrs;
  attrs.ordinal = cfg.device;
  cudaDeviceProp prop = {};
  check_cuda(cudaGetDeviceProperties(&prop, cfg.device), "cudaGetDeviceProperties");
  attrs.name = prop.name;
  char pci_buf[32] = {};
  check_cuda(cudaDeviceGetPCIBusId(pci_buf, sizeof(pci_buf), cfg.device), "cudaDeviceGetPCIBusId");
  attrs.pci_bus_id = to_lower_ascii(pci_buf);

  CUdevice cu_dev = 0;
  check_cu(cuDeviceGet(&cu_dev, cfg.device), "cuDeviceGet");
  check_cu(cuDeviceGetAttribute(&attrs.dma_buf_supported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED,
                                cu_dev),
           "attr DMA_BUF_SUPPORTED");
  check_cu(cuDeviceGetAttribute(&attrs.gpudirect_rdma_supported,
                                CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, cu_dev),
           "attr GPU_DIRECT_RDMA_SUPPORTED");
  check_cu(cuDeviceGetAttribute(&attrs.writes_ordering,
                                CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, cu_dev),
           "attr GPU_DIRECT_RDMA_WRITES_ORDERING");
  check_cu(cuDeviceGetAttribute(&attrs.can_flush_remote_writes,
                                CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, cu_dev),
           "attr CAN_FLUSH_REMOTE_WRITES");
  check_cu(cuDeviceGetAttribute(&attrs.flush_writes_options,
                                CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, cu_dev),
           "attr GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS");
  attrs.wait_flags_used =
      static_cast<unsigned>(CU_STREAM_WAIT_VALUE_GEQ) |
      (attrs.can_flush_remote_writes ? static_cast<unsigned>(CU_STREAM_WAIT_VALUE_FLUSH) : 0u);

  if (!attrs.dma_buf_supported) {
    die("Selected CUDA device does not report CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED");
  }

  // Open IB/RoCE device and query port + GID + sysfs PCIe metadata.
  int num_ib = 0;
  ibv_device** ib_list = ibv_get_device_list(&num_ib);
  if (ib_list == nullptr || num_ib <= 0) die("No libibverbs devices found");
  ibv_device* target_ib = nullptr;
  for (int i = 0; i < num_ib; ++i) {
    const char* name = ibv_get_device_name(ib_list[i]);
    if (name != nullptr && cfg.ib_dev == name) {
      target_ib = ib_list[i];
      break;
    }
  }
  if (target_ib == nullptr) {
    ibv_free_device_list(ib_list);
    die("RDMA device '" + cfg.ib_dev + "' not found");
  }
  ibv_context* ib_ctx = ibv_open_device(target_ib);
  ibv_free_device_list(ib_list);
  if (ib_ctx == nullptr) die("ibv_open_device failed for " + cfg.ib_dev);

  ibv_port_attr port_attr = {};
  if (ibv_query_port(ib_ctx, static_cast<uint8_t>(cfg.port), &port_attr) != 0) {
    die("ibv_query_port failed for " + cfg.ib_dev);
  }
  check_rdma_msg_size(cfg.header_bytes + cfg.payload_bytes, port_attr,
                      "arm frame (--header-bytes + --payload-bytes)");
  if (!cfg.only_positive_control && cfg.bw_bytes > 0 && cfg.bw_iters > 0) {
    check_rdma_msg_size(cfg.header_bytes + cfg.bw_bytes, port_attr,
                        "bw probe frame (--header-bytes + --bw-bytes)");
  }
  if (cfg.bg_nic) {
    check_rdma_msg_size(cfg.bg_nic_bytes, port_attr, "bg_nic frame (--bg-nic-bytes)");
  }
  if (cfg.gid_index < 0) {
    cfg.gid_index = autodetect_roce_gid_index(cfg.ib_dev, cfg.port, port_attr);
  }
  ibv_gid local_gid = {};
  if (ibv_query_gid(ib_ctx, static_cast<uint8_t>(cfg.port), cfg.gid_index, &local_gid) != 0) {
    die("ibv_query_gid failed for index " + std::to_string(cfg.gid_index));
  }
  const std::string gid_str = format_gid(local_gid);

  const std::string ib_sys = "/sys/class/infiniband/" + cfg.ib_dev;
  const std::string ib_dev_real = resolve_realpath_str(ib_sys + "/device");
  const std::string ib_bdf = extract_basename(ib_dev_real);
  const std::string hca_type = read_small_file(ib_sys + "/hca_type");
  const std::string fw_ver = read_small_file(ib_sys + "/fw_ver");
  const PciRoStatus nic_pci = inspect_pci_ro(ib_bdf);
  const PciRoStatus gpu_pci = inspect_pci_ro(attrs.pci_bus_id);
  const bool same_rc = (!nic_pci.root_bus.empty() && nic_pci.root_bus == gpu_pci.root_bus);

  // 1) Bandwidth probe (RO=1 vs RO=0 vs host vs H2D; also warms PCIe link).
  BandwidthResult bw;
  if (!cfg.only_positive_control && cfg.bw_bytes > 0) {
    bw = run_bandwidth_probe(ib_ctx, port_attr, local_gid, cfg);
  }

  // 2) Mandatory controls (run BEFORE any measurement arm; exit 2 on failure).
  PositiveControlSummary pos_summary;
  std::vector<ArmResult> arm_results;
  auto write_json_if_requested = [&](const std::string& json_report) {
    if (!cfg.json_out_path.empty()) {
      std::ofstream out_f(cfg.json_out_path);
      if (!out_f.is_open()) die("Failed to open --json-out path: " + cfg.json_out_path);
      out_f << json_report;
    }
  };

  BackgroundH2DFlood bg_flood;
  BackgroundNicWriteFlood bg_nic;

  if (cfg.run_positive_control) {
    pos_summary.ran = true;
    pos_summary.early_publish_advisory = cfg.early_publish_advisory;

    // 2a) 16-wave data-injection positive control with exact per-wave assertions.
    // Run on strict RO=0 data MRs so a real RO=1 cross-RC ordering race on a clean
    // wave is never misclassified as a harness failure.
    ArmSpec pos_spec = {"positive_control", false, false};
    ArmResources pos_r = build_arm_resources(ib_ctx, port_attr, local_gid, cfg, pos_spec);
    ArmResult pos_res = execute_arm_loop(pos_r, cfg, pos_spec, attrs, 16ull,
                                         LoopMode::PositiveControl, nullptr, nullptr);
    pos_r.destroy();

    const uint32_t payload_words = static_cast<uint32_t>(cfg.payload_bytes / sizeof(uint64_t));
    const uint32_t last_word = payload_words - 1u;
    const uint32_t injected_rank = cfg.ranks - 1u;

    pos_summary.mismatches = pos_res.mismatches;
    pos_summary.mismatched_words = pos_res.mismatched_words;

    bool clean_ok = (pos_res.per_wave_checks.size() == 16u);
    for (uint32_t w = 0; w < pos_res.per_wave_checks.size() && clean_ok; ++w) {
      const WaveCheckResult& wr = pos_res.per_wave_checks[w];
      if (wr.seq == 9u || wr.seq == 10u) continue;
      if (wr.error_count != 0u || wr.error_words != 0ull || wr.first_mismatch.recorded != 0u) {
        clean_ok = false;
        pos_summary.first_bad_clean_seq = wr.seq;
      }
    }
    pos_summary.clean_waves_ok = clean_ok;

    if (pos_res.per_wave_checks.size() >= 10u) {
      pos_summary.wave9 = pos_res.per_wave_checks[8];
      pos_summary.wave10 = pos_res.per_wave_checks[9];
    }

    const WaveCheckResult& w9 = pos_summary.wave9;
    pos_summary.skipped_write_ok =
        (w9.seq == 9u && w9.error_count == 1u &&
         w9.error_words == static_cast<uint64_t>(payload_words) &&
         w9.first_mismatch.recorded != 0u && w9.first_mismatch.seq == 9u &&
         w9.first_mismatch.rank == injected_rank &&
         w9.first_mismatch.slot == (8u % cfg.slots) &&
         w9.first_mismatch.min_word_idx == 0u &&
         w9.first_mismatch.max_word_idx == last_word);

    const WaveCheckResult& w10 = pos_summary.wave10;
    pos_summary.stale_tail_ok =
        (w10.seq == 10u && w10.error_count == 1u && w10.error_words == 1ull &&
         w10.first_mismatch.recorded != 0u && w10.first_mismatch.seq == 10u &&
         w10.first_mismatch.rank == injected_rank &&
         w10.first_mismatch.slot == (9u % cfg.slots) &&
         w10.first_mismatch.word_idx == last_word &&
         w10.first_mismatch.min_word_idx == last_word &&
         w10.first_mismatch.max_word_idx == last_word &&
         w10.first_mismatch.expected == expected_word(10u, injected_rank, last_word) &&
         w10.first_mismatch.observed == expected_word(9u, injected_rank, last_word));

    if (!(pos_summary.clean_waves_ok && pos_summary.skipped_write_ok && pos_summary.stale_tail_ok)) {
      pos_summary.pass = false;
      const std::string json_report = build_json_report(
          cfg, attrs, nic_pci, gpu_pci, hca_type, fw_ver, gid_str, same_rc, bw, pos_summary,
          arm_results);
      write_json_if_requested(json_report);
      if (cfg.json_stdout) std::cout << json_report;
      std::fprintf(stderr,
                   "FATAL: data-injection positive control FAILED "
                   "(clean_waves_ok=%d[first_bad=%u] skipped_write_ok=%d[err=%u words=%llu "
                   "rank=%u min_w=%u max_w=%u] stale_tail_ok=%d[err=%u words=%llu rank=%u w=%u])\n",
                   pos_summary.clean_waves_ok ? 1 : 0, pos_summary.first_bad_clean_seq,
                   pos_summary.skipped_write_ok ? 1 : 0, w9.error_count,
                   static_cast<unsigned long long>(w9.error_words), w9.first_mismatch.rank,
                   w9.first_mismatch.min_word_idx, w9.first_mismatch.max_word_idx,
                   pos_summary.stale_tail_ok ? 1 : 0, w10.error_count,
                   static_cast<unsigned long long>(w10.error_words), w10.first_mismatch.rank,
                   w10.first_mismatch.word_idx);
      ibv_close_device(ib_ctx);
      return 2;
    }
  }

  // Start optional background PCIe/Data-Fabric stressors BEFORE early-publish timing control
  // and keep them active throughout all measurement arms.
  if (cfg.bg_h2d) {
    bg_flood.start(cfg.device, cfg.bg_h2d_bytes);
  }
  if (cfg.bg_nic) {
    bg_nic.start(ib_ctx, port_attr, local_gid, cfg);
  }

  // 2b) Early-publish timing control (publishes Counter::Landed immediately after
  //     posting TX sends, BEFORE polling RX CQs, under identical traffic + bg load).
  //     Retries up to 3 total attempts with 4x wave escalation (capped at 100000)
  //     if timing variance yields 0 stale reads on the initial attempt.
  if (cfg.run_positive_control) {
    constexpr uint32_t kMaxEarlyPublishAttempts = 3u;
    constexpr uint64_t kMaxEarlyPublishIters = 100000ull;

    ArmSpec ep_spec = {"early_publish_control", true, false};
    ArmResources ep_r = build_arm_resources(ib_ctx, port_attr, local_gid, cfg, ep_spec);

    uint64_t attempt_iters = cfg.early_publish_iters;
    for (uint32_t attempt = 0; attempt < kMaxEarlyPublishAttempts; ++attempt) {
      if (attempt > 0u) {
        check_cuda(
            cudaMemset(reinterpret_cast<void*>(ep_r.gpu.aligned_ptr), 0, ep_r.gpu.usable_bytes),
            "clear early_publish retry gpu landing");
        check_cuda(cudaStreamSynchronize(nullptr), "clear early_publish retry sync");
      }
      ArmResult ep_res = execute_arm_loop(ep_r, cfg, ep_spec, attrs, attempt_iters,
                                          LoopMode::EarlyPublish,
                                          cfg.bg_h2d ? &bg_flood : nullptr,
                                          cfg.bg_nic ? &bg_nic : nullptr);
      pos_summary.early_publish_attempts = attempt + 1u;
      pos_summary.early_publish_iters += ep_res.iters_completed;
      pos_summary.early_publish_mismatches += ep_res.mismatches;
      pos_summary.early_publish_mismatched_words += ep_res.mismatched_words;
      if (!pos_summary.early_publish_has_first_mismatch && ep_res.has_first_mismatch) {
        pos_summary.early_publish_has_first_mismatch = true;
        pos_summary.early_publish_first_mismatch = ep_res.first_mismatch;
      }
      if (pos_summary.early_publish_mismatches > 0ull) {
        break;
      }
      attempt_iters = (attempt_iters >= kMaxEarlyPublishIters / 4ull)
                          ? kMaxEarlyPublishIters
                          : (attempt_iters * 4ull);
    }
    ep_r.destroy();

    pos_summary.early_publish_passed = (pos_summary.early_publish_mismatches > 0ull);
    pos_summary.early_publish_ok = pos_summary.early_publish_passed;
    pos_summary.pass = (pos_summary.clean_waves_ok && pos_summary.skipped_write_ok &&
                        pos_summary.stale_tail_ok &&
                        (cfg.early_publish_advisory || pos_summary.early_publish_passed));

    if (!pos_summary.early_publish_passed) {
      if (cfg.early_publish_advisory) {
        std::fprintf(stderr,
                     "WARNING: early-publish timing control observed 0 mismatches across %llu "
                     "waves (%u attempts); continuing because --early-publish-advisory is set\n",
                     static_cast<unsigned long long>(pos_summary.early_publish_iters),
                     pos_summary.early_publish_attempts);
      } else {
        if (cfg.bg_nic) bg_nic.stop();
        if (cfg.bg_h2d) bg_flood.stop();
        const std::string json_report = build_json_report(
            cfg, attrs, nic_pci, gpu_pci, hca_type, fw_ver, gid_str, same_rc, bw, pos_summary,
            arm_results);
        write_json_if_requested(json_report);
        if (cfg.json_stdout) std::cout << json_report;
        std::fprintf(stderr,
                     "FATAL: early-publish timing control FAILED (0 mismatches across %llu waves "
                     "over %u attempts; GPU graph consumer behind cuStreamWaitValue32 did not "
                     "race fast enough to observe in-flight DMA stale reads; pass "
                     "--early-publish-advisory to run measurement arms while keeping "
                     "deterministic data-injection controls mandatory)\n",
                     static_cast<unsigned long long>(pos_summary.early_publish_iters),
                     pos_summary.early_publish_attempts);
        ibv_close_device(ib_ctx);
        return 2;
      }
    }
  }

  // 3) Run requested measurement arms (with active background stressors if enabled).
  if (!cfg.only_positive_control) {
    for (const ArmSpec& spec : arm_specs) {
      ArmResources r = build_arm_resources(ib_ctx, port_attr, local_gid, cfg, spec);
      ArmResult ar = execute_arm_loop(r, cfg, spec, attrs, cfg.iterations, LoopMode::Normal,
                                      cfg.bg_h2d ? &bg_flood : nullptr,
                                      cfg.bg_nic ? &bg_nic : nullptr);
      r.destroy();
      arm_results.push_back(ar);
    }
  }

  if (cfg.bg_nic) bg_nic.stop();
  if (cfg.bg_h2d) bg_flood.stop();
  ibv_close_device(ib_ctx);

  bool any_arm_mismatch = false;
  for (const ArmResult& a : arm_results) {
    if (a.mismatches > 0ull) any_arm_mismatch = true;
  }

  // 4) Emit JSON and/or human-readable report.
  const std::string json_report = build_json_report(
      cfg, attrs, nic_pci, gpu_pci, hca_type, fw_ver, gid_str, same_rc, bw, pos_summary,
      arm_results);
  write_json_if_requested(json_report);

  if (cfg.json_stdout) {
    std::cout << json_report;
  } else {
    std::printf("=== RDMA dma-buf Cross-RC Ordering Probe (Item #390) ===\n");
    std::printf("GPU[%d]: %s | BDF=%s | RC=%s | PCIe_RO=%s\n", attrs.ordinal, attrs.name.c_str(),
                gpu_pci.bdf.c_str(), gpu_pci.root_bus.c_str(), gpu_pci.status.c_str());
    std::printf("NIC: %s (%s fw %s) | BDF=%s | RC=%s | same_rc=%s | PCIe_RO=%s",
                cfg.ib_dev.c_str(), hca_type.c_str(), fw_ver.c_str(), nic_pci.bdf.c_str(),
                nic_pci.root_bus.c_str(), same_rc ? "true" : "false", nic_pci.status.c_str());
    if (nic_pci.readable) {
      std::printf(" (DevCtl=%s)", hex_u16(nic_pci.devctl).c_str());
    }
    std::printf("\n");
    std::printf("RoCE: port=%u gid_index=%d gid=%s | ranks=%u slots=%u hdr=%zuB payload=%zuB "
                "flush_mode=%s alloc=%s bg_h2d=%s bg_nic=%s\n",
                cfg.port, cfg.gid_index, gid_str.c_str(), cfg.ranks, cfg.slots, cfg.header_bytes,
                cfg.payload_bytes, cfg.flush_mode.c_str(), cfg.alloc_mode.c_str(),
                cfg.bg_h2d ? "ON" : "OFF", cfg.bg_nic ? "ON" : "OFF");
    std::printf("CUDA attrs: DMA_BUF=%d GDR=%d WRITES_ORDERING=%d CAN_FLUSH_REMOTE=%d "
                "FLUSH_OPTS=0x%x wait_flags=0x%x\n",
                attrs.dma_buf_supported, attrs.gpudirect_rdma_supported, attrs.writes_ordering,
                attrs.can_flush_remote_writes, attrs.flush_writes_options, attrs.wait_flags_used);
    if (bw.ran) {
      std::printf("Bandwidth (%zu MiB x %u): host=%.2f GB/s | H2D=%.2f GB/s | "
                  "pinned_path=%.2f GB/s | gpu_RO1=%.2f GB/s | gpu_RO0=%.2f GB/s\n",
                  bw.bytes / (1024u * 1024u), bw.iters, bw.host_gbps, bw.h2d_gbps,
                  bw.pinned_path_gbps, bw.gpu_ro1_gbps, bw.gpu_ro0_gbps);
    }
    if (pos_summary.ran) {
      const char* ep_status = pos_summary.early_publish_passed
                                  ? "ok"
                                  : (pos_summary.early_publish_advisory ? "advisory_0_mismatch"
                                                                        : "FAIL");
      std::printf("Controls: %s | clean_waves=%s skipped_write=%s stale_tail=%s "
                  "early_publish=%s (%llu mismatches / %llu words across %llu waves, %u attempt%s%s)\n",
                  pos_summary.pass ? "PASS" : "FAIL",
                  pos_summary.clean_waves_ok ? "ok" : "FAIL",
                  pos_summary.skipped_write_ok ? "ok" : "FAIL",
                  pos_summary.stale_tail_ok ? "ok" : "FAIL",
                  ep_status,
                  static_cast<unsigned long long>(pos_summary.early_publish_mismatches),
                  static_cast<unsigned long long>(pos_summary.early_publish_mismatched_words),
                  static_cast<unsigned long long>(pos_summary.early_publish_iters),
                  pos_summary.early_publish_attempts,
                  pos_summary.early_publish_attempts == 1u ? "" : "s",
                  pos_summary.early_publish_advisory ? ", advisory" : "");
      if (pos_summary.early_publish_has_first_mismatch) {
        const MismatchInfo& mm = pos_summary.early_publish_first_mismatch;
        std::printf("  early_publish_first_mismatch: seq=%u rank=%u slot=%u word_idx=%u "
                    "(min=%u max=%u) expected=%s observed=%s\n",
                    mm.seq, mm.rank, mm.slot, mm.word_idx, mm.min_word_idx, mm.max_word_idx,
                    hex_u64(mm.expected).c_str(), hex_u64(mm.observed).c_str());
      }
    }
    if (!arm_results.empty()) {
      std::printf("\n%-14s %-19s %10s %10s %9s %9s %9s %9s %8s %8s %8s\n",
                  "arm", "verdict", "iters", "mismatch", "flush_p50", "flush_p99", "pub_p50",
                  "iter_p50", "bg_h2d", "bg_nic", "wall_s");
      std::printf("%-14s %-19s %10s %10s %9s %9s %9s %9s %8s %8s %8s\n",
                  "--------------", "-------------------", "----------", "----------", "---------",
                  "---------", "---------", "---------", "--------", "--------", "--------");
      for (const ArmResult& a : arm_results) {
        std::printf("%-14s %-19s %10llu %10llu %7.2fus %7.2fus %7.2fus %7.2fus %8.2f %8.2f %7.2fs\n",
                    a.name.c_str(), a.verdict.c_str(),
                    static_cast<unsigned long long>(a.iters_completed),
                    static_cast<unsigned long long>(a.mismatches), a.flush_us_p50, a.flush_us_p99,
                    a.publish_delay_us_p50, a.iter_us_p50, a.bg_h2d_gbps, a.bg_nic_gbps,
                    a.elapsed_s);
        std::printf("  last_observed_rank_counts: [");
        for (size_t r = 0; r < a.last_observed_rank_counts.size(); ++r) {
          if (r > 0) std::printf(", ");
          std::printf("%llu", static_cast<unsigned long long>(a.last_observed_rank_counts[r]));
        }
        std::printf("]\n");
        if (a.has_first_mismatch) {
          std::printf("  first_mismatch: seq=%u rank=%u slot=%u word_idx=%u (min=%u max=%u) "
                      "expected=%s observed=%s\n",
                      a.first_mismatch.seq, a.first_mismatch.rank, a.first_mismatch.slot,
                      a.first_mismatch.word_idx, a.first_mismatch.min_word_idx,
                      a.first_mismatch.max_word_idx, hex_u64(a.first_mismatch.expected).c_str(),
                      hex_u64(a.first_mismatch.observed).c_str());
        }
      }
    }
  }

  if (cfg.fail_on_mismatch && any_arm_mismatch) {
    return 3;
  }
  return 0;
}
