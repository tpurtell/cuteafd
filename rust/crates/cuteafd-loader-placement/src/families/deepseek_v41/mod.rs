//! Generic V4.1/Engram/EXL3/NVFP4 catalog, staging, and residency primitives.
pub mod engram_gather;
pub mod engram_lookahead;
pub mod engram_pipeline;
pub mod engram_prefetch;
pub mod engram_staging;
pub mod v41_catalog;
pub mod v41_config;
pub mod v41_exl3;
pub mod v41_exl3_residency;
pub mod v41_exl3_staging;
pub mod v41_expert_staging;
pub mod v41_nvfp4;
pub mod v41_nvfp4_staging;

/// The dual RTX worker binds shared and routed FFNs to the same owner pair.
/// Check explicit launch counts before admission. Auto and all resolve later.
pub fn validate_dual_rtx_expert_layers(count: usize) -> anyhow::Result<()> {
    anyhow::ensure!((1..=40).contains(&count), "dual RTX expert layers must be 1..=40");
    Ok(())
}

/// What a V4.1 owner or gather runs for: a decode or verify step, or a prefill unit.
/// No row count tells them apart: a short prompt is a prefill unit too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Step { Decode, Prefill }
