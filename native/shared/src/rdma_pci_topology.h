#pragma once

#include <climits>
#include <cstdlib>
#include <string>

namespace cuteafd {

inline bool is_ascii_hex_digit(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline char to_lower_ascii_char(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline std::string normalize_pci_domain(const std::string& raw) {
  if (raw.size() < 4 || raw.size() > 8) {
    return "";
  }
  std::string lower;
  lower.reserve(raw.size());
  for (char c : raw) {
    if (!is_ascii_hex_digit(c)) {
      return "";
    }
    lower.push_back(to_lower_ascii_char(c));
  }
  size_t trim = 0;
  while (lower.size() - trim > 4 && lower[trim] == '0') {
    ++trim;
  }
  return lower.substr(trim);
}

inline std::string normalize_pci_hex_pair(const std::string& raw) {
  if (raw.size() != 2 || !is_ascii_hex_digit(raw[0]) || !is_ascii_hex_digit(raw[1])) {
    return "";
  }
  std::string out(2, '0');
  out[0] = to_lower_ascii_char(raw[0]);
  out[1] = to_lower_ascii_char(raw[1]);
  return out;
}

// Extract the PCIe root-complex bus prefix (`pciDDDD:BB`) from a canonical
// sysfs path such as `/sys/devices/pci0000:10/0000:10:01.1/0000:11:00.0`.
// Returns an empty string when indeterminate (e.g., virtual or malformed paths).
inline std::string extract_pci_root_bus(const std::string& sysfs_realpath) {
  size_t pos = 0;
  while (pos < sysfs_realpath.size()) {
    while (pos < sysfs_realpath.size() && sysfs_realpath[pos] == '/') {
      ++pos;
    }
    if (pos >= sysfs_realpath.size()) {
      break;
    }
    size_t end = sysfs_realpath.find('/', pos);
    if (end == std::string::npos) {
      end = sysfs_realpath.size();
    }
    const std::string segment = sysfs_realpath.substr(pos, end - pos);
    if (segment.size() >= 10 && segment[0] == 'p' && segment[1] == 'c' && segment[2] == 'i') {
      const size_t colon = segment.find(':', 3);
      if (colon != std::string::npos && segment.find(':', colon + 1) == std::string::npos) {
        const std::string domain = normalize_pci_domain(segment.substr(3, colon - 3));
        const std::string bus = normalize_pci_hex_pair(segment.substr(colon + 1));
        if (!domain.empty() && !bus.empty()) {
          return "pci" + domain + ":" + bus;
        }
      }
    }
    pos = end;
  }
  return "";
}

// Normalize a CUDA/NVML PCI bus ID (`DDDD:BB:DD.F` or `0000DDDD:BB:DD.F`, any
// ASCII case) into the canonical lowercase sysfs directory name (`dddd:bb:dd.f`).
// Returns an empty string if the input is malformed or contains path characters.
inline std::string normalize_pci_bus_id(const std::string& raw) {
  size_t start = 0;
  while (start < raw.size() &&
         (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) {
    ++start;
  }
  size_t end = raw.size();
  while (end > start &&
         (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' ||
          raw[end - 1] == '\n')) {
    --end;
  }
  if (start >= end) {
    return "";
  }
  const std::string trimmed = raw.substr(start, end - start);
  const size_t c1 = trimmed.find(':');
  if (c1 == std::string::npos) {
    return "";
  }
  const size_t c2 = trimmed.find(':', c1 + 1);
  if (c2 == std::string::npos || trimmed.find(':', c2 + 1) != std::string::npos) {
    return "";
  }
  const size_t dot = trimmed.find('.', c2 + 1);
  if (dot == std::string::npos || trimmed.find('.', dot + 1) != std::string::npos) {
    return "";
  }
  const std::string domain = normalize_pci_domain(trimmed.substr(0, c1));
  const std::string bus = normalize_pci_hex_pair(trimmed.substr(c1 + 1, c2 - c1 - 1));
  const std::string dev = normalize_pci_hex_pair(trimmed.substr(c2 + 1, dot - c2 - 1));
  const std::string func = trimmed.substr(dot + 1);
  if (domain.empty() || bus.empty() || dev.empty() || func.size() != 1 || func[0] < '0' ||
      func[0] > '7') {
    return "";
  }
  return domain + ":" + bus + ":" + dev + "." + func;
}

inline bool is_safe_sysfs_device_name(const std::string& name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (char c : name) {
    if (c == '/' || c == '\0') {
      return false;
    }
  }
  return true;
}

inline std::string resolve_sysfs_realpath_readonly(const std::string& path) {
  if (path.empty()) {
    return "";
  }
  char resolved[PATH_MAX];
  if (::realpath(path.c_str(), resolved) == nullptr) {
    return "";
  }
  return std::string(resolved);
}

// Fail-closed: returns true only when both root-complex prefixes resolved and match.
inline bool same_pci_root_complex(const std::string& rdma_root_bus,
                                  const std::string& gpu_root_bus) {
  return !rdma_root_bus.empty() && !gpu_root_bus.empty() && rdma_root_bus == gpu_root_bus;
}

inline std::string resolve_rdma_root_bus(const std::string& rdma_device,
                                         const std::string& sysfs_root = "/sys") {
  if (!is_safe_sysfs_device_name(rdma_device) || sysfs_root.empty()) {
    return "";
  }
  return extract_pci_root_bus(
      resolve_sysfs_realpath_readonly(sysfs_root + "/class/infiniband/" + rdma_device + "/device"));
}

inline std::string resolve_pci_device_root_bus(const std::string& pci_bus_id,
                                               const std::string& sysfs_root = "/sys") {
  const std::string bdf = normalize_pci_bus_id(pci_bus_id);
  if (bdf.empty() || sysfs_root.empty()) {
    return "";
  }
  return extract_pci_root_bus(
      resolve_sysfs_realpath_readonly(sysfs_root + "/bus/pci/devices/" + bdf));
}

struct PciRootTopology {
  std::string rdma_root_bus;
  std::string gpu_root_bus;
  bool same_root_complex = false;
};

inline PciRootTopology resolve_rdma_gpu_root_topology(const std::string& rdma_device,
                                                      const std::string& gpu_pci_bus_id,
                                                      const std::string& sysfs_root = "/sys") {
  PciRootTopology topology;
  topology.rdma_root_bus = resolve_rdma_root_bus(rdma_device, sysfs_root);
  topology.gpu_root_bus = resolve_pci_device_root_bus(gpu_pci_bus_id, sysfs_root);
  topology.same_root_complex =
      same_pci_root_complex(topology.rdma_root_bus, topology.gpu_root_bus);
  return topology;
}

}  // namespace cuteafd
