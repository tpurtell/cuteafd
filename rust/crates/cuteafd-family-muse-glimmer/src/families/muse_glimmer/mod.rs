//! Muse-Glimmer dense coordinator.
pub mod backend;
pub mod draft;
pub mod engine;
pub mod golden;
mod graphs;
pub mod live_rows;
pub mod prefix;
pub(crate) mod programs;
pub mod weights;
pub mod vision;
pub mod serve;
mod startup;
pub mod swa_window_edge;

#[cfg(test)]
mod serving_tests;
