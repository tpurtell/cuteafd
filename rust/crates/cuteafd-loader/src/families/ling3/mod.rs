//! Ling-3.2-flash (`inclusionAI/Ling-3.2-flash`, `bailing_moe_v3_vl`): 72
//! hybrid layers (63 Kimi Delta Attention, 9 gated MLA at every eighth
//! layer), 4 dense SwiGLU layers then 68 MoE layers of 512 group-routed
//! experts (top-8 of 8 groups x top-4) with one shared expert, per-layer
//! SwiGLU limits on the last eight layers, one native NextN MTP layer and a
//! bundled Qwen3-VL-style vision tower. Readers shared by `cuteafd plan` and
//! placement; the engine is L8 (#506).
pub mod cache;
pub mod config;
pub mod routed;
pub mod package_attestation;
pub mod weights;
pub mod vision;
pub mod workspace;

pub use config::{Ling3Attention, Ling3Config};
