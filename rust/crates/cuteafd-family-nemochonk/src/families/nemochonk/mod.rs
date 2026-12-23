//! Mistral 5 NemoChonk native coordinator serving runtime:
//! 3-stream Wide Residual + Rank-3 Householder GDP + NoPE DSA Sparse MQA (528 B FP8 / 1024 B BF16 KV
//! + 132 B FP8 indexer) + ungated `clamped_relu2` Latent MXFP4 MoE (`shared::latent_moe`), Ask #301
//! Core View (`original` BF16 default / opt-in `fp8-compact` MXFP8 W8A8 on Nano), native 1-layer
//! MoE MTP drafter (`depth=1..=3`), exact `shared::qwen` Rank-3 GDP verify-by-replay commit, and
//! exact prefix-cache restore (`ReuseRule::EXACT`) with Native Tekken v15 tokenization.
pub mod bms;
pub mod execution;
pub mod experts;
pub mod golden;
pub mod graphs;
pub mod layers;
pub mod mtp;
pub mod options;
pub mod plan;
pub mod prefix;
pub mod programs;
pub mod ready;
pub mod scheduler;
pub mod serve;
pub mod split_head;
pub mod startup;
pub mod state;
pub mod weights;
pub mod workspace;
