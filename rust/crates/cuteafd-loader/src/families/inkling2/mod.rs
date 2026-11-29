//! Inkling 2 Small checkpoint facts. Execution uses the shared engine contracts.
pub mod admission;
pub mod config;
pub mod experts;
pub mod execution;
pub mod weight_layout;
pub mod verify;
pub mod conv;
pub mod draft;
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2VisionConfig};

/// Global KV records when a launch names none.
pub const DEFAULT_KV: cuteafd_core::GqaRowKvLayout = cuteafd_core::GqaRowKvLayout::Fp8;
