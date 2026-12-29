//! MAGI-2 482B DiT coordinator engine, non-LLM CUDA ops wrappers, 4-axis partial `96/128` RoPE,
//! algebraic 4-stream FP32 `mHC` Sinkhorn, 3-modality `GroupedLinear`, row-chunked `mm_layer` MLP,
//! extensible bidirectional GQA+sinks attention, plug-in `MoEExecutor` boundary, Shard-1 arena
//! loader, and 16-step flow-matching Euler + `StreamEdit` ODE.
//!
//! Architecture math contracts derived from `SandAI-org/MAGI-2` and `vllm-project/vllm-omni`
//! (see `exp/magi2/NOTICE`).

pub mod attention;
pub mod chunk_cache;
pub mod cuda_dit;
pub mod cuda_ops;
pub mod cuda_runtime;
pub mod engine;
pub mod grouped;
pub mod mhc;
pub mod moe;
pub mod ode;
pub mod sequence;
pub mod shard1_arena;
pub mod transport_moe;
pub mod weight_arena;

pub use weight_arena as loader;

use magi2_core::config::{
    AUDIO_IN_CHANNELS, EXPERTS_PER_HEAD, EXPERT_INTERMEDIATE_SIZE, HEAD_DIM, HIDDEN_SIZE,
    INTERMEDIATE_SIZE, MM_LAYERS, MODALITY_EXPERT_INTERMEDIATE_SIZE, MOE_HEAD_DIM, NUM_HEADS_KV,
    NUM_HEADS_Q, NUM_LAYERS, NUM_MODALITIES, NUM_MOE_HEADS, NUM_STREAM, ROPE_DIM, ROUTE_SCALE,
    SHARED_EXPERT_INTERMEDIATE_SIZE, SPLIT_MERGE_INTERMEDIATE_SIZE, TEXT_IN_CHANNELS, TOP_K,
    VIDEO_IN_CHANNELS,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DitError {
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("non-finite tensor value detected in {0}")]
    NonFinite(&'static str),
    #[error("CUDA op {op} failed with error code {code}")]
    CudaOpFailed { op: &'static str, code: i32 },
    #[error("job cancelled at step {step}")]
    Cancelled { step: usize },
    #[error("core error: {0}")]
    Core(#[from] magi2_core::CoreError),
    #[error("ABI error: {0}")]
    Abi(#[from] magi2_core::AbiError),
    #[error("M2AF error: {0}")]
    M2af(#[from] magi2_core::M2afError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Runtime geometry for `Magi2DitEngine`. Defaults to full 482B `RBA-MAGI-2-NVFP4` geometry,
/// and supports scaled-down widths for fast end-to-end 40-layer CPU pipeline tests while
/// preserving every structural invariant (`mm_layers=[0,1,38,39]`, `4` mHC streams, `3/4` partial
/// 4-axis RoPE, `3` modalities, `16` MoE heads or configurable heads).
#[derive(Debug, Clone, PartialEq)]
pub struct DitGeometry {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_stream: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub intermediate_size: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub num_modalities: usize,
    pub mm_layers: Vec<usize>,
    pub num_moe_heads: usize,
    pub moe_head_dim: usize,
    pub experts_per_head: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub expert_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub modality_intermediate_size: usize,
    pub mm_mlp_chunk_rows: usize,
    pub moe_wave_cap: usize,
}

impl DitGeometry {
    /// Exact full-scale `DAGroup-PKU/RBA-MAGI-2-NVFP4` 482B DiT geometry.
    pub fn full_magi2() -> Self {
        Self {
            num_layers: NUM_LAYERS,
            hidden_size: HIDDEN_SIZE,
            num_stream: NUM_STREAM,
            num_heads_q: NUM_HEADS_Q,
            num_heads_kv: NUM_HEADS_KV,
            head_dim: HEAD_DIM,
            rope_dim: ROPE_DIM,
            intermediate_size: INTERMEDIATE_SIZE,
            video_in_channels: VIDEO_IN_CHANNELS,
            audio_in_channels: AUDIO_IN_CHANNELS,
            text_in_channels: TEXT_IN_CHANNELS,
            num_modalities: NUM_MODALITIES,
            mm_layers: MM_LAYERS.to_vec(),
            num_moe_heads: NUM_MOE_HEADS,
            moe_head_dim: MOE_HEAD_DIM,
            experts_per_head: EXPERTS_PER_HEAD,
            top_k: TOP_K,
            route_scale: ROUTE_SCALE,
            expert_intermediate_size: EXPERT_INTERMEDIATE_SIZE,
            shared_intermediate_size: SHARED_EXPERT_INTERMEDIATE_SIZE,
            modality_intermediate_size: MODALITY_EXPERT_INTERMEDIATE_SIZE,
            mm_mlp_chunk_rows: 8192,
            moe_wave_cap: 8192,
        }
    }

    /// Compact 40-layer geometry for fast deterministic CPU end-to-end tests:
    /// preserves all 40 layers, `mm_layers=[0,1,38,39]`, 36 MoE layers `2..=37`, 4 mHC streams,
    /// 3 modalities, partial 3/4 4-axis RoPE (`24/32`), GQA `4Q/2KV`, and 4 MoE heads!
    pub fn compact_40l_test() -> Self {
        Self {
            num_layers: 40,
            hidden_size: 32,
            num_stream: 4,
            num_heads_q: 4,
            num_heads_kv: 2,
            head_dim: 16,
            rope_dim: 8, // 4 axes * 1 band * [sin, cos] = 8 rotated, 8 unrotated!
            intermediate_size: 32,
            video_in_channels: 8,
            audio_in_channels: 12,
            text_in_channels: 16,
            num_modalities: 3,
            mm_layers: vec![0, 1, 38, 39],
            num_moe_heads: 4,
            moe_head_dim: 8,
            experts_per_head: 6,
            top_k: 2,
            route_scale: ROUTE_SCALE,
            expert_intermediate_size: 12,
            shared_intermediate_size: 12,
            modality_intermediate_size: 12,
            mm_mlp_chunk_rows: 4,
            moe_wave_cap: 4,
        }
    }

    pub fn wide_hidden_size(&self) -> usize {
        self.num_stream * self.hidden_size
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads_q * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_heads_kv * self.head_dim
    }

    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }

    pub fn split_merge_dim(&self) -> usize {
        let d = self.num_moe_heads * self.moe_head_dim;
        if self.hidden_size == HIDDEN_SIZE {
            debug_assert_eq!(d, SPLIT_MERGE_INTERMEDIATE_SIZE);
        }
        d
    }

    pub fn is_mm_layer(&self, layer: usize) -> bool {
        self.mm_layers.contains(&layer)
    }

    pub fn validate(&self) -> Result<(), DitError> {
        if self.num_stream != 4 {
            return Err(DitError::InvalidArgument("num_stream must be 4".into()));
        }
        if self.wide_hidden_size() < 64 {
            return Err(DitError::InvalidArgument(
                "wide_hidden_size must be >= 64 for PreAdapter time overwrite".into(),
            ));
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || self.rope_dim % 8 != 0 {
            return Err(DitError::InvalidArgument(format!(
                "invalid rope_dim={} for head_dim={} (must be multiple of 8 and <= head_dim)",
                self.rope_dim, self.head_dim
            )));
        }
        if self.num_heads_kv == 0 || self.num_heads_q % self.num_heads_kv != 0 {
            return Err(DitError::InvalidArgument(format!(
                "num_heads_q={} must be divisible by num_heads_kv={}",
                self.num_heads_q, self.num_heads_kv
            )));
        }
        if self.top_k == 0 || self.top_k > self.experts_per_head {
            return Err(DitError::InvalidArgument(format!(
                "invalid top_k={} for experts_per_head={}",
                self.top_k, self.experts_per_head
            )));
        }
        Ok(())
    }
}
