//! Ling-3.3-flash (`inclusionAI/Ling-3.3-flash`, `bailing_moe_v3_vl` with a sparse index): 72 layers, 63 with Kimi
//! Delta Attention and 9 with gated sparse MLA, 4 dense ones and then 68 with 512 routed experts, and the vision tower
//! of Ling-3.2-flash. Its drafter is a checkpoint of its own. Only the configuration is read so far.
pub mod admission;
pub mod cache;
pub mod catalog;
pub mod config;
pub mod dense;
pub mod draft;
pub mod launch;
pub mod placement;
pub mod programs;
pub mod routed;
pub mod step;
pub use config::{Ling33Attention, Ling33Config};

#[cfg(any(test, feature = "test-support"))]
pub mod testing;
