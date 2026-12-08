//! Kimi K3 (`kimi_k3`, text `kimi_linear`): the layer chain, its CPU oracle and
//! the coordinator backend's operation table. Serving binds the W4-W8 exports
//! into `device`; see #273 for the work items.
#![allow(dead_code)]
pub(crate) mod draft;
mod draft_common;
pub(crate) mod admission;
pub(crate) mod bms;
pub(crate) mod block;
pub(crate) mod context;
pub(crate) mod device;
pub(crate) mod dsa_dump;
pub(crate) mod key_dump;
pub(crate) mod score_dump;
pub(crate) mod engine;
pub(crate) mod golden;
pub(crate) mod serve;
pub(crate) mod startup;
mod kv_programs;
pub(crate) mod graphs;
mod graph_spanning;
pub(crate) mod backend;
pub(crate) mod layers;
pub(crate) mod prefix;
pub(crate) mod spark;
pub(crate) mod mla;
pub(crate) mod state;
pub(crate) mod weights;
pub(crate) mod vision;
pub(crate) mod core_runtime;
#[cfg(test)]
pub(crate) mod reference;
#[cfg(test)]
mod core_native_tests;
#[cfg(test)]
mod core_layer_tests;
#[cfg(test)]
mod record_load_tests;
#[cfg(test)]
mod scoring_qualification;
