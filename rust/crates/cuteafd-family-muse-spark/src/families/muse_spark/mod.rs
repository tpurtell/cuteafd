//! Muse Spark (`muse_spark`, text `muse_spark_text`): the layer chain, its CPU
//! oracle (checked against the official transformers modules) and, next, the
//! coordinator backend on the shared lane/prefill/decode design.
mod graph_sites;
pub mod admission;
pub mod audio;
pub mod backend;
#[cfg(test)]
pub mod block;
pub mod core;
pub mod device;
pub mod engine;
pub mod experts;
pub mod forward;
pub mod graphs;
pub mod lane;
pub mod live_rows;
pub mod media;
pub mod onboard;
pub mod packed_check;
pub mod draft;
pub mod peer;
pub mod prefill;
pub mod prefix;
pub mod programs;
pub mod serve;
pub mod spark;
pub mod startup;
pub mod storage;
pub mod step;
pub mod weights;
#[cfg(test)]
pub mod reference;
#[cfg(test)]
#[path = "coordinator_golden_tests.rs"]
mod coordinator_golden_tests;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod drafter_tests;
