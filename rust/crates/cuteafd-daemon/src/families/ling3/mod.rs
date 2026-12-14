//! Ling-3.2-flash (`bailing_moe_v3_vl`) daemon engine: 72 layers of Kimi Delta
//! Attention with gated MLA at every eighth layer, 4 dense then 68 group-routed
//! MoE layers with a shared expert (item L8).
//!
//! Shared pieces it drives, never copies: the request scheduler and lanes
//! (`qwen::scheduler`), the multi-wave prefill pipeline (`prefill_pipeline`),
//! the prefix cache (`PrefixFamily`), device memory owners, the shared expert
//! owners and Spark exchange, and the loader's config, cache geometry,
//! placement owners, target arena and step planes (`cuteafd_loader::families::ling3`).
//! Stages: launch options, RoPE operands, program naming, the scheduler seam
//! and KDA/MLA state and prefix owners; then the device execution (weights,
//! workspaces, layers, routed experts, head); then the static step plan with
//! its decode graph sections and the TP2 pair exchange (`plan`, `graphs`,
//! `live_rows`); the native NextN drafter over the shared NextN cache protocol
//! (`mtp`, `shared::speculation::nextn`). `startup` binds one RTX with every routed layer on Sparks, speculator
//! off; the pair, RTX expert, BMS and drafter owners have no non-test caller until their layouts serve.
#![allow(dead_code)]
pub(crate) mod execution;
pub(crate) mod experts;
pub(crate) mod golden;
pub(crate) mod graphs;
pub(crate) mod layers;
pub(crate) mod live_rows;
pub(crate) mod mtp;
pub(crate) mod options;
pub(crate) mod plan;
pub(crate) mod prefix;
pub(crate) mod programs;
mod ready;
pub(crate) mod rope;
pub(crate) mod scheduler;
pub(crate) mod serve;
pub(crate) mod startup;
pub(crate) mod state;
pub(crate) mod weights;
pub(crate) mod workspace;
