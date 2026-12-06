#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Whether routed results can land in device memory over dma-buf, and a
// loopback SEND measurement of landing in device vs pinned host memory.
typedef struct cuteafd_rdma_gpu_landing_probe_t {
  int cuda_device;
  int dma_buf_supported;
  int gpudirect_rdma_supported;
  int writes_ordering;
  int registered;
  double gpu_gbps;
  double host_gbps;
  char device_name[64];
  char status[256];
  int can_flush_remote_writes;
  int flush_writes_options;
  int same_root_complex;
  char rdma_root_bus[32];
  char gpu_root_bus[32];
} cuteafd_rdma_gpu_landing_probe_t;

#ifdef __cplusplus
}
#endif
