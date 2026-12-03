//! Ergo (`ErgoForCausalLM`, `model_type=ergo`) checkpoint and architecture contracts.
//!
//! Covers both the official MXFP4 checkpoint (2-projection ungated `ReLU^2` MoE in
//! stacked 3D tensors) and quantized EXL3-K4-MC views (`original`, `k8-compact`,
//! `k6-compact`, `fp8-compact`) under one shared core inventory.
pub mod cache;
pub mod config;
pub mod core;
pub mod lane;
pub mod replies;
pub mod tp2;
pub mod weight_layout;

pub use config::{residual_gate_factors, ErgoAttention, ErgoConfig};

/// The checkpoint's compiled context length (`max_position_embeddings`).
pub const COMPILED_CONTEXT: usize = 1 << 20;
