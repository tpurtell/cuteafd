//! Muse-Glimmer dense coordinator.
pub mod backend;
pub mod engine;
mod graphs;
pub mod prefix;
pub mod weights;
pub mod vision;
pub mod serve;
mod startup;

#[cfg(test)]
mod serving_tests;
