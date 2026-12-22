//! Muse-Glimmer dense coordinator.
pub mod backend;
pub mod draft;
pub mod engine;
pub mod golden;
mod graphs;
pub mod prefix;
pub mod weights;
pub mod vision;
pub mod serve;
mod startup;

#[cfg(test)]
mod serving_tests;
