//! Shared coordinator/worker runtime foundation extracted from `cuteafd-daemon`.
#![allow(dead_code)]

pub const BUILD_TOOLCHAIN: &str = env!("CUTEAFD_BUILD_TOOLCHAIN");

pub mod shared;
pub use shared::cli;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
