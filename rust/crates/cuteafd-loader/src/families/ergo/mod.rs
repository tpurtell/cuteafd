//! Ergo (`ErgoForCausalLM`, `model_type=ergo`) checkpoint and architecture contracts.
//!
//! Covers both the official MXFP4 checkpoint (2-projection ungated `ReLU^2` MoE in
//! stacked 3D tensors) and quantized EXL3-K4-MC views (`original`, `k8-compact`,
//! `k6-compact`, `fp8-compact`) under one shared core inventory.
pub mod cache;
pub mod config;
pub mod core;
pub mod lane;
pub mod replies;
pub mod rope;
pub mod tp2;
pub mod weight_layout;

pub use config::{residual_gate_factors, ErgoAttention, ErgoConfig};

/// The checkpoint's compiled context length (`max_position_embeddings`).
pub const COMPILED_CONTEXT: usize = 1 << 20;

/// The default external dSpark drafter (#530) and the revision the Ergo cards run.
pub const DSPARK_MODEL: &str = "Amazon-FMR/Ergo-dspark";
pub const DSPARK_REVISION: &str = "dd6ea892381880c614a3b6167efb37ebd6dc781f";


/// Remote execution worlds backed by the exact private native AOT registry.
/// Provisional storage slicing is not evidence of an executable rank program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeSparkFormat {
    Mxfp4,
    Exl3,
}
impl NativeSparkFormat {
    pub fn from_exl3(exl3: bool) -> Self {
        if exl3 { Self::Exl3 } else { Self::Mxfp4 }
    }
    pub fn worlds(self) -> &'static [usize] {
        match self {
            Self::Mxfp4 => &[4, 6],
            Self::Exl3 => &[1, 2, 4, 6, 7, 8],
        }
    }
    pub fn supports(self, ranks: usize) -> bool { self.worlds().contains(&ranks) }
    pub fn refusal(self, ranks: usize) -> String {
        format!("Ergo Spark TP{ranks} refused: native {self:?} registry supports {:?}", self.worlds())
    }
}
