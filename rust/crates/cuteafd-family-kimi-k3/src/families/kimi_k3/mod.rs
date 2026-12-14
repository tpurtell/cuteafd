//! Kimi K3 (`kimi_k3`, text `kimi_linear`): the layer chain, its CPU oracle and
//! the coordinator backend's operation table. Serving binds the W4-W8 exports
//! into `device`; see #273 for the work items.
#![allow(dead_code)]
pub mod draft;
mod draft_common;
pub mod admission;
pub mod bms;
pub mod block;
pub mod context;
pub mod device;
pub mod dsa_dump;
pub mod key_dump;
pub mod score_dump;
pub mod engine;
pub mod golden;
pub mod serve;
pub mod startup;
mod kv_programs;
pub mod graphs;
mod graph_spanning;
pub mod backend;
pub mod layers;
pub mod prefix;
pub mod spark;
pub mod mla;
pub mod state;
pub mod weights;
pub use crate::shared::vision::kimi as vision;
pub mod core_runtime;
#[cfg(test)]
pub mod reference;
#[cfg(test)]
mod core_native_tests;
#[cfg(test)]
mod core_layer_tests;
#[cfg(test)]
mod record_load_tests;
#[cfg(test)]
mod scoring_qualification;
