//! NemoChonk family configuration, cache geometry, native FITQ 2.0 catalog,
//! resident weight ownership, and coordinator/Spark workspace sizing.
pub mod cache;
pub mod config;
pub mod core;
pub mod fitq2;
pub mod reply_ref;
pub mod weights;
pub mod workspace;

pub use config::{
    is_nemochonk_config, is_nemochonk_exl3_config, is_nemochonk_fitq2_config,
    is_nemochonk_mxfp8_core_config, BlockFfn, BlockMixer, BlockSpec, CoreNumericsMode,
    CoreQuantizationConfig, DsaConfig, GdpConfig, MoeConfig, MtpConfig, NemoChonkConfig,
    RouterBiasSpace, VisionConfig, WideResidualConfig,
};
