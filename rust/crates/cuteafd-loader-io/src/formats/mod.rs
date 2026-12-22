//! Tensor-format readers and validators shared across families (Layer 1A: I/O).

pub mod attention_format;
pub mod dense_trellis;
pub mod dspark_format;
pub mod exl3_contract;
pub mod exl3_format;
pub mod exl3_storage;
pub mod expert_format;
pub mod fitq2;
pub mod mapped_lock;
pub mod mapped_preload;
pub mod mapped_table;
pub mod mapped_warm;
pub mod mla;
pub mod scale_codes;
