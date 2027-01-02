//! GLM-5.4 (`glm_loop`): 78 physical layers run as 106 logical ones. The configuration, the layer plan and the
//! tensor catalog come from `cuteafd-loader-glm54`.
pub mod backend;
pub mod bms;
pub mod draft;
pub mod engine;
pub mod experts;
pub mod golden;
pub mod graphs;
mod prewarm;
pub mod host;
pub mod media;
pub mod memory;
pub mod options;
pub mod owners;
pub mod prefill;
pub mod prefix;
mod record_scratch;
pub mod programs;
pub mod projections;
pub mod schedule;
pub mod selection;
pub mod serve;
pub mod startup;
pub mod tables;
pub mod weights;
pub mod window;

#[cfg(test)]
mod complete_layer_tests;
#[cfg(test)]
mod fixture_tests;
#[cfg(test)]
mod host_cache_tests;
#[cfg(test)]
mod library_tests;
#[cfg(test)]
mod media_tests;
#[cfg(test)]
mod prefix_points_tests;
#[cfg(test)]
mod record_tests;
#[cfg(test)]
mod small_tests;
#[cfg(test)]
mod split_prefill_tests;
