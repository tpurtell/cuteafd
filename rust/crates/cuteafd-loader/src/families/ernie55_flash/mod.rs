//! ERNIE 5.5 Flash (`ernie5_5_moe`): 43 layers of 4-stream mHC with 37 HCA
//! (C128 compressed MQA + SWA-128) and 6 MLA-DSA attention layers, latent MoE
//! (512 EXL3 K4 MUL1 experts over a 2048 latent, top-10, SiTU), and a bundled
//! 3-stage dSpark drafter. Planned in this build: configuration, tensor
//! contract, KV admission and CPU placement; no serving runtime yet.
pub mod config;
pub mod execution;
pub mod fit;
pub mod kv;
pub mod projections;
pub mod spark;
pub mod weights;

pub use config::{Ernie55FlashConfig, LayerAttention};
pub use kv::{KvAdmission, KvFormats};

#[cfg(test)]
pub(crate) mod tests;
