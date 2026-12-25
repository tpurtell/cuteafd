//! This checkout's native library without CUDA or RDMA, for tests that need
//! its grammars and no device.

/// The bytes of `libcuteafd_native.so`.
pub static LIBRARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/build/libcuteafd_native.so"));
