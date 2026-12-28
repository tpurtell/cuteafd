//! GLM 5.3 Flash (glm5_next) family: configuration for the generic engine.

pub mod config;
pub mod core;
pub mod core_admission;
pub mod fp8_prefill;
pub mod resident;
pub mod weight_layout;
pub use config::{GlmNextAttention, GlmNextConfig};
