//! End-to-End 482B GPU DiT 40-Layer Forward & Multi-Chunk ODE Denoising Runner (`cuda_dit.rs`).
//!
//! Bridges:
//! - Single preplanned static weight arena (`DeviceWeightArenaPlan` -> `ResolvedArenaWeights`)
//!   holding all 784 Shard-1 BF16/FP32 tensors + strictly packed NVFP4 `U8` Shards 2..=37 heads
//! - Single preallocated fixed-capacity workspace arena (`Magi2WorkspacePlan`, zero steady-state
//!   `cudaMalloc` during denoising!)
//! - Full 40-layer GPU forward (`4 mm_layers [0,1,38,39] + 36 MoE layers [2..=37]`):
//!   PreAdapter -> permute -> 40× (mHC + GQA+sinks + Ulysses SP2 / optional Spark `M2AT` + mHC +
//!   row-chunked dense MLP OR 3-way MoE [local SM120 NVFP4 cubin + remote 6×Spark `M2AF` +
//!   shared + modality-specific]) -> inv_perm -> PostAdapter
//! - Multi-chunk Flow-Matching Euler / UniPC-2M ODE loop with CFG, audio-video shift alignment
//!   (`video_shift=7.0`, `audio_shift=3.0`), I2V first-frame clamping, and native `StreamEdit`
//!   bitwise unmasked token preservation (`r == 0.0`).
//! - Live SM121a Spark worker GPU MoE wave executor (`CudaSparkWorkerSession`) for `magi2-sparkd`.

use crate::cuda_runtime::{
    required_moe_scratch_bytes, CublasCacheStats, Magi2WorkspacePlan,
};
use crate::weight_arena::DeviceWeightArenaPlan;
use crate::DitError;
use magi2_core::abi::{
    MagiMoeV1Descriptor, MagiMoeV1DeviceStatus, MagiMoeV1HeadRecord, MagiMoeV1RowSpan,
    MAGI_MOE_WEIGHT_ALIGN,
};
use magi2_core::config::{is_mm_layer, MOE_HEAD_DIM, NUM_LAYERS, NUM_MODALITIES, WIDE_HIDDEN_SIZE};
use magi2_core::extent_plan::align_up_u64;
use magi2_core::quant_attn::AttentionPrecision;
use std::collections::BTreeMap;

/// Environment toggle enabling per-stage CUDA-event step profiling (`MAGI2_PROFILE_STEP=1`).
pub const MAGI2_PROFILE_STEP_ENV: &str = "MAGI2_PROFILE_STEP";

/// Returns `true` when `MAGI2_PROFILE_STEP` is set to a truthy value (`1`, `true`, `yes`, `on`).
pub fn profile_step_enabled_from_env() -> bool {
    match std::env::var(MAGI2_PROFILE_STEP_ENV) {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Six canonical per-step profiling stages logged by `--profile-step` / `MAGI2_PROFILE_STEP=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepProfileStage {
    Attention,
    DenseGemm,
    RtxMoe,
    SparkRoceDispatchWait,
    MhcRopeElementwise,
    Sp2All2All,
}

/// Per-step accumulated GPU-event / wall-clock stage timings (zero overhead when profiling is off).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepStageTotals {
    pub attention_ms: f64,
    pub dense_gemm_ms: f64,
    pub rtx_moe_ms: f64,
    pub spark_roce_dispatch_wait_ms: f64,
    pub mhc_rope_elementwise_ms: f64,
    pub sp2_all2all_ms: f64,
    pub wall_ms: f64,
    pub layers: usize,
    pub moe_layers: usize,
}

impl StepStageTotals {
    pub fn new_canonical(wall_ms: f64) -> Self {
        Self {
            wall_ms,
            layers: NUM_LAYERS,
            moe_layers: NUM_LAYERS - 4,
            ..Self::default()
        }
    }

    pub fn add_ms(&mut self, stage: StepProfileStage, ms: f64) {
        match stage {
            StepProfileStage::Attention => self.attention_ms += ms,
            StepProfileStage::DenseGemm => self.dense_gemm_ms += ms,
            StepProfileStage::RtxMoe => self.rtx_moe_ms += ms,
            StepProfileStage::SparkRoceDispatchWait => self.spark_roce_dispatch_wait_ms += ms,
            StepProfileStage::MhcRopeElementwise => self.mhc_rope_elementwise_ms += ms,
            StepProfileStage::Sp2All2All => self.sp2_all2all_ms += ms,
        }
    }

    pub fn merge_from(&mut self, other: &StepStageTotals) {
        self.attention_ms += other.attention_ms;
        self.dense_gemm_ms += other.dense_gemm_ms;
        self.rtx_moe_ms += other.rtx_moe_ms;
        self.spark_roce_dispatch_wait_ms += other.spark_roce_dispatch_wait_ms;
        self.mhc_rope_elementwise_ms += other.mhc_rope_elementwise_ms;
        self.sp2_all2all_ms += other.sp2_all2all_ms;
        self.wall_ms += other.wall_ms;
    }

    pub fn sum_stages_ms(&self) -> f64 {
        self.attention_ms
            + self.dense_gemm_ms
            + self.rtx_moe_ms
            + self.spark_roce_dispatch_wait_ms
            + self.mhc_rope_elementwise_ms
            + self.sp2_all2all_ms
    }

    /// Positive when RTX local MoE / shared / specific overlap hides Spark RoCE latency.
    pub fn overlap_saved_ms(&self) -> f64 {
        (self.sum_stages_ms() - self.wall_ms).max(0.0)
    }

    pub fn format_step_report(
        &self,
        step_one_based: usize,
        total_steps: usize,
        attention_precision: AttentionPrecision,
        cublas_stats: Option<CublasCacheStats>,
    ) -> String {
        let denom_l = self.layers.max(1) as f64;
        let denom_moe = self.moe_layers.max(1) as f64;
        let wall = self.wall_ms.max(1e-6);
        let pct = |ms: f64| 100.0 * ms / wall;
        let cublas_str = match cublas_stats {
            Some(c) => format!(
                " | cublasLt_cache(hits={} misses={} evictions={} entries={})",
                c.hits, c.misses, c.evictions, c.entries
            ),
            None => String::new(),
        };
        format!(
            "[magi2-profile] step {step_one_based}/{total_steps} wall={:.1}ms ({:.2}ms/L, prec={:?}, overlap_saved={:.1}ms){cublas_str}\n\
             [magi2-profile]   attention               : {:8.1} ms ({:6.2} ms/40L, {:5.1}%)\n\
             [magi2-profile]   dense_gemm              : {:8.1} ms ({:6.2} ms/40L, {:5.1}%)\n\
             [magi2-profile]   rtx_moe                 : {:8.1} ms ({:6.2} ms/36M, {:5.1}%)\n\
             [magi2-profile]   spark_roce_dispatch_wait: {:8.1} ms ({:6.2} ms/36M, {:5.1}%)\n\
             [magi2-profile]   mhc_rope_elementwise    : {:8.1} ms ({:6.2} ms/40L, {:5.1}%)\n\
             [magi2-profile]   sp2_all2all             : {:8.1} ms ({:6.2} ms/40L, {:5.1}%)",
            self.wall_ms,
            self.wall_ms / denom_l,
            attention_precision,
            self.overlap_saved_ms(),
            self.attention_ms,
            self.attention_ms / denom_l,
            pct(self.attention_ms),
            self.dense_gemm_ms,
            self.dense_gemm_ms / denom_l,
            pct(self.dense_gemm_ms),
            self.rtx_moe_ms,
            self.rtx_moe_ms / denom_moe,
            pct(self.rtx_moe_ms),
            self.spark_roce_dispatch_wait_ms,
            self.spark_roce_dispatch_wait_ms / denom_moe,
            pct(self.spark_roce_dispatch_wait_ms),
            self.mhc_rope_elementwise_ms,
            self.mhc_rope_elementwise_ms / denom_l,
            pct(self.mhc_rope_elementwise_ms),
            self.sp2_all2all_ms,
            self.sp2_all2all_ms / denom_l,
            pct(self.sp2_all2all_ms),
        )
    }
}

/// Decodes `(status_code, completed_seq)` from a pinned `u16` buffer holding a raw
/// `MagiMoeV1DeviceStatus` (32 bytes = 16 `u16` words in little-endian layout:
/// `status_code` at bytes `0..4`, `completed_seq` at bytes `16..24`).
pub fn decode_status_from_u16_words(words: &[u16]) -> (u32, u64) {
    if words.len() < 12 {
        return (u32::MAX, 0);
    }
    let w0 = words[0].to_le_bytes();
    let w1 = words[1].to_le_bytes();
    let status_code = u32::from_le_bytes([w0[0], w0[1], w1[0], w1[1]]);

    let s0 = words[8].to_le_bytes();
    let s1 = words[9].to_le_bytes();
    let s2 = words[10].to_le_bytes();
    let s3 = words[11].to_le_bytes();
    let completed_seq = u64::from_le_bytes([s0[0], s0[1], s1[0], s1[1], s2[0], s2[1], s3[0], s3[1]]);
    (status_code, completed_seq)
}

#[cfg(feature = "cuda-ops")]
use crate::engine::{
    ChunkRunSummary, DenoiseRequest, DenoiseResult, MultiChunkDenoiseRequest,
    MultiChunkDenoiseResult,
};
#[cfg(feature = "cuda-ops")]
use magi2_core::abi::MAGI_MOE_STATUS_OK;
#[cfg(feature = "cuda-ops")]
use magi2_core::config::{
    AUDIO_IN_CHANNELS, HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE,
    MODALITY_EXPERT_INTERMEDIATE_SIZE, NUM_HEADS_KV, NUM_HEADS_Q, NUM_MOE_HEADS,
    SHARED_EXPERT_INTERMEDIATE_SIZE, SPLIT_MERGE_INTERMEDIATE_SIZE, TEXT_IN_CHANNELS,
    VIDEO_IN_CHANNELS,
};

#[cfg(feature = "cuda-ops")]
use crate::cuda_ops::{
    magi2_attn_sink_rescale_and_gate_bf16, magi2_grouped_rms_norm_bf16, magi2_grouped_rms_norm_f32,
    magi2_mhc_post_bf16, magi2_mhc_rms_inv_bf16, magi2_mhc_sinkhorn_and_pre_bf16,
    magi2_partial_rope_96_128_bf16, magi2_preadapter_time_overwrite_bf16, magi2_swiglu7_bf16,
};
#[cfg(feature = "cuda-ops")]
use crate::cuda_runtime::{
    cuda_p2p_copy_async, magi2_f32_to_bf16, magi2_flash_attn_bf16,
    magi2_flash_attn_bf16_on_device, magi2_flash_attn_fp8_e4m3,
    magi2_flash_attn_fp8_e4m3_on_device, magi2_gemm_bf16_tn, magi2_gemm_bf16_x_f32_tn,
    magi2_gemm_f32_tn, magi2_grouped_gemm_bf16, magi2_moe_combine_3way_bf16,
    magi2_pack_moe_heads_bf16, magi2_permute_rows_bf16, magi2_permute_rows_f32,
    magi2_runtime_alloc_arena, magi2_runtime_dispatch_attention, magi2_runtime_download_slice,
    magi2_runtime_free_arena, magi2_runtime_prepare_fp8_qkv, magi2_runtime_set_device,
    magi2_runtime_upload_arena_slice, magi2_scatter_heads_bf16, magi2_slice_f32_cols,
    magi2_slice_heads_bf16, magi2_slice_heads_u8, magi2_split_qkv_bf16,
    magi2_unpack_moe_heads_bf16, magi2_unscaled_rmsnorm_bf16_to_f32, validate_non_null_stream,
    CudaEventHandle, CudaMagi2Backend, CudaMoeCubin, CudaPinnedU16Buffer, CudaRuntimeHandle,
    CudaStreamHandle, CudaWeightArena,
};
#[cfg(feature = "cuda-ops")]
use crate::grouped::RMS_NORM_EPS;
#[cfg(feature = "cuda-ops")]
use crate::ode::{
    apply_cfg_velocity, compute_effective_velocity, sample_noise_f32, shifted_schedule,
    DEFAULT_AUDIO_SHIFT, DEFAULT_NUM_STEPS, DEFAULT_VIDEO_SHIFT,
};
#[cfg(feature = "cuda-ops")]
use crate::sequence::{
    build_sequence_with_chunk_offset, compute_rope_table, video_seconds, BuiltSequence,
    AUDIO_LATENT_FPS,
};
#[cfg(feature = "cuda-ops")]
use libc::c_void;
#[cfg(feature = "cuda-ops")]
use magi2_core::memory_ledger::{plan_waves, WorkloadSpec};
#[cfg(feature = "cuda-ops")]
const MAGI2_QUANT_ATTN_PREC_BF16: u32 = 0;
#[cfg(feature = "cuda-ops")]
const MAGI2_QUANT_ATTN_PREC_FP8_E4M3: u32 = 1;

/// Resolved 64-bit GPU pointers for one DiT layer's Shard-1 weights + optional local NVFP4 heads.
#[derive(Debug, Clone)]
pub struct ResolvedLayerPointers {
    pub layer_idx: usize,
    pub is_mm: bool,
    pub attn_modalities: i32,
    pub mhc_attn_proj_w: u64,
    pub mhc_attn_bias: u64,
    pub attn_pre_norm_w: u64,
    pub attn_linear_g_w: u64,
    pub attn_linear_qkv_w: u64,
    pub attn_linear_proj_w: u64,
    pub attn_q_norm_w: u64,
    pub attn_k_norm_w: u64,
    pub attn_sinks: u64,
    pub mhc_mlp_proj_w: u64,
    pub mhc_mlp_bias: u64,
    pub mlp_pre_norm_w: u64,
    pub mlp_branch: ResolvedMlpPointers,
}

#[derive(Debug, Clone)]
pub enum ResolvedMlpPointers {
    DenseMm {
        gate_up_w: u64,
        down_w: u64,
    },
    RoutedMoE {
        split_linear_w: u64,
        merge_linear_w: u64,
        shared_gate_up_w: u64,
        shared_down_w: u64,
        modality_gate_up_w: u64,
        modality_down_w: u64,
        local_head_records: Vec<MagiMoeV1HeadRecord>,
    },
}

/// Complete 64-bit GPU pointer table resolved from ONE preplanned static RTX weight arena
/// (`DeviceWeightArenaPlan` + `arena_base_ptr`), covering PreAdapter, all 40 layers, and PostAdapter.
#[derive(Debug, Clone)]
pub struct ResolvedArenaWeights {
    pub arena_base_ptr: u64,
    pub total_arena_bytes: u64,
    pub pre_video_w: u64,
    pub pre_video_b: u64,
    pub pre_audio_w: u64,
    pub pre_audio_b: u64,
    pub pre_text_w: u64,
    pub pre_text_b: u64,
    pub post_video_w: u64,
    pub post_audio_w: u64,
    pub layers: Vec<ResolvedLayerPointers>,
    pub local_moe_head_mask: u16,
    pub local_moe_head_count: u8,
}

impl ResolvedArenaWeights {
    /// Resolves every single PreAdapter, 40-layer, and PostAdapter 64-bit GPU pointer from
    /// `plan` anchored at `arena_base_ptr` (pure host arithmetic — zero GPU calls!).
    pub fn resolve(plan: &DeviceWeightArenaPlan, arena_base_ptr: u64) -> Result<Self, DitError> {
        if arena_base_ptr == 0 || (arena_base_ptr % MAGI_MOE_WEIGHT_ALIGN) != 0 {
            return Err(DitError::InvalidArgument(format!(
                "arena_base_ptr 0x{arena_base_ptr:x} must be non-null and 256B aligned"
            )));
        }
        plan.verify_disjoint_and_aligned()?;

        let index: BTreeMap<&str, u64> = plan
            .entries
            .iter()
            .map(|e| (e.key.as_str(), e.arena_offset))
            .collect();
        let ptr_of = |key: &str| -> Result<u64, DitError> {
            let off = index.get(key).copied().ok_or_else(|| {
                DitError::InvalidArgument(format!(
                    "missing required Shard-1 weight {key} in {} arena",
                    plan.rank
                ))
            })?;
            arena_base_ptr
                .checked_add(off)
                .ok_or_else(|| DitError::InvalidArgument("64-bit arena ptr overflow".into()))
        };

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let p = format!("block.layers.{l}");
            let mm = is_mm_layer(l);
            let attn_modalities = if mm { NUM_MODALITIES as i32 } else { 1 };
            let mlp_branch = if mm {
                ResolvedMlpPointers::DenseMm {
                    gate_up_w: ptr_of(&format!("{p}.mlp.gate_up_proj.weight"))?,
                    down_w: ptr_of(&format!("{p}.mlp.down_proj.weight"))?,
                }
            } else {
                let local_head_records = if !plan.owned_moe_heads.is_empty() {
                    plan.build_head_records(arena_base_ptr, l as u16)?
                } else {
                    Vec::new()
                };
                ResolvedMlpPointers::RoutedMoE {
                    split_linear_w: ptr_of(&format!("{p}.mlp.split_linear.weight"))?,
                    merge_linear_w: ptr_of(&format!("{p}.mlp.merge_linear.weight"))?,
                    shared_gate_up_w: ptr_of(&format!("{p}.mlp.shared_gate_up_proj.weight"))?,
                    shared_down_w: ptr_of(&format!("{p}.mlp.shared_down_proj.weight"))?,
                    modality_gate_up_w: ptr_of(&format!("{p}.mlp.modality_gate_up_proj.weight"))?,
                    modality_down_w: ptr_of(&format!("{p}.mlp.modality_down_proj.weight"))?,
                    local_head_records,
                }
            };

            layers.push(ResolvedLayerPointers {
                layer_idx: l,
                is_mm: mm,
                attn_modalities,
                mhc_attn_proj_w: ptr_of(&format!("{p}.mhc_attn.proj.weight"))?,
                mhc_attn_bias: ptr_of(&format!("{p}.mhc_attn.bias"))?,
                attn_pre_norm_w: ptr_of(&format!("{p}.attention.pre_norm.weight"))?,
                attn_linear_g_w: ptr_of(&format!("{p}.attention.linear_g.weight"))?,
                attn_linear_qkv_w: ptr_of(&format!("{p}.attention.linear_qkv.weight"))?,
                attn_linear_proj_w: ptr_of(&format!("{p}.attention.linear_proj.weight"))?,
                attn_q_norm_w: ptr_of(&format!("{p}.attention.q_norm.weight"))?,
                attn_k_norm_w: ptr_of(&format!("{p}.attention.k_norm.weight"))?,
                attn_sinks: ptr_of(&format!("{p}.attention.sinks"))?,
                mhc_mlp_proj_w: ptr_of(&format!("{p}.mhc_mlp.proj.weight"))?,
                mhc_mlp_bias: ptr_of(&format!("{p}.mhc_mlp.bias"))?,
                mlp_pre_norm_w: ptr_of(&format!("{p}.mlp.pre_norm.weight"))?,
                mlp_branch,
            });
        }

        Ok(Self {
            arena_base_ptr,
            total_arena_bytes: plan.total_arena_bytes,
            pre_video_w: ptr_of("pre_adapter.video_embedder.weight")?,
            pre_video_b: ptr_of("pre_adapter.video_embedder.bias")?,
            pre_audio_w: ptr_of("pre_adapter.audio_embedder.weight")?,
            pre_audio_b: ptr_of("pre_adapter.audio_embedder.bias")?,
            pre_text_w: ptr_of("pre_adapter.text_embedder.weight")?,
            pre_text_b: ptr_of("pre_adapter.text_embedder.bias")?,
            post_video_w: ptr_of("post_adapter.final_linear_video.weight")?,
            post_audio_w: ptr_of("post_adapter.final_linear_audio.weight")?,
            layers,
            local_moe_head_mask: plan.head_mask,
            local_moe_head_count: plan.owned_moe_heads.len() as u8,
        })
    }
}

/// Pluggable cluster fabric dispatch callbacks injected into `CudaDitSession` by `magi2-serve` /
/// `magi2-fabric` (avoiding cyclic dependencies while wiring real `M2AF` RoCE/TCP + `M2AT` Spark
/// attention offload + `2× RTX` Ulysses SP2 P2P!).
pub trait CudaClusterFabricCallbacks: Send + Sync {
    /// Dispatches remote Spark-owned MoE heads (`12` in `4+12`, `16` in `0+16`) for one balanced
    /// wave across live `M2AF` RoCE/TCP links. Receives full `[wave_rows, 16, 512]` split BF16 and
    /// writes every remote Spark owner's heads into `merged_bf16`.
    fn dispatch_remote_moe_wave(
        &self,
        step: u16,
        layer_idx: u16,
        row_start: u32,
        live_rows: u32,
        split_wave_bf16: &[u16],
        merged_wave_bf16: &mut [u16],
    ) -> Result<(), DitError>;

    /// Packed remote-head fast path receiving ONLY the remote Spark-owned heads packed in
    /// ascending global head bit order of `remote_head_mask` (e.g. `0xFFF0` = 12 heads `[4..15]`,
    /// cutting PCIe D2H/H2D traffic by 25% vs transferring all 16 heads!).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_remote_moe_wave_packed(
        &self,
        step: u16,
        layer_idx: u16,
        row_start: u32,
        live_rows: u32,
        remote_head_mask: u16,
        packed_remote_in: &[u16],
        packed_remote_out: &mut [u16],
    ) -> Result<(), DitError> {
        let rows = live_rows as usize;
        let remote_heads = remote_head_mask.count_ones() as usize;
        if remote_heads == 0 || rows == 0 {
            return Ok(());
        }
        let expected = rows * remote_heads * MOE_HEAD_DIM;
        if packed_remote_in.len() != expected || packed_remote_out.len() != expected {
            return Err(DitError::ShapeMismatch(format!(
                "packed remote MoE wave len {} / {} != expected {expected}",
                packed_remote_in.len(),
                packed_remote_out.len()
            )));
        }
        let mut full_in = vec![0u16; rows * 16 * MOE_HEAD_DIM];
        let mut full_out = vec![0u16; rows * 16 * MOE_HEAD_DIM];
        let mut remote_list = Vec::with_capacity(remote_heads);
        for h in 0..16usize {
            if ((remote_head_mask >> h) & 1) != 0 {
                remote_list.push(h);
            }
        }
        for r in 0..rows {
            for (lh, &gh) in remote_list.iter().enumerate() {
                let s = (r * remote_heads + lh) * MOE_HEAD_DIM;
                let d = (r * 16 + gh) * MOE_HEAD_DIM;
                full_in[d..d + MOE_HEAD_DIM].copy_from_slice(&packed_remote_in[s..s + MOE_HEAD_DIM]);
            }
        }
        self.dispatch_remote_moe_wave(
            step,
            layer_idx,
            row_start,
            live_rows,
            &full_in,
            &mut full_out,
        )?;
        for r in 0..rows {
            for (lh, &gh) in remote_list.iter().enumerate() {
                let s = (r * 16 + gh) * MOE_HEAD_DIM;
                let d = (r * remote_heads + lh) * MOE_HEAD_DIM;
                packed_remote_out[d..d + MOE_HEAD_DIM]
                    .copy_from_slice(&full_out[s..s + MOE_HEAD_DIM]);
            }
        }
        Ok(())
    }

    /// Optional Spark-distributed attention offload (`spark_attn_heads > 0` via `M2AT`) or
    /// `2× RTX` Ulysses SP2 attention exchange. Returning `Ok(false)` instructs `CudaDitSession`
    /// to execute all local heads on the RTX GPU directly via `magi2_runtime_dispatch_attention`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_distributed_attention(
        &self,
        _step: u16,
        _layer_idx: u16,
        _q_bf16: &[u16],
        _k_bf16: &[u16],
        _v_bf16: &[u16],
        _sinks_f32: &[f32],
        _total_rows: usize,
        _valid_rows: usize,
        _precision: AttentionPrecision,
        _out_bf16: &mut [u16],
    ) -> Result<bool, DitError> {
        Ok(false)
    }

    /// Broadcasts `M2AC CancelSession` when a job is cancelled mid-step.
    fn cancel_session(&self, _reason: &str) {}
}

/// Exact preplanned single-arena IO + authoritative ABI MoE scratch + device status layout
/// for `CudaSparkWorkerSession`. Pure-CPU deterministic 64-bit math (zero GPU calls!) shared
/// directly by `CudaSparkWorkerSession::open`, `execute_wave`, and ledger parity tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkWorkerWorkspacePlan {
    pub admitted_rows: u32,
    pub owned_heads_count: u8,
    pub io_in_offset: u64,
    pub io_out_offset: u64,
    pub io_buf_bytes: u64,
    pub scratch_offset: u64,
    pub scratch_bytes: u64,
    pub status_offset: u64,
    pub status_bytes: u64,
    pub total_bytes: u64,
}

impl SparkWorkerWorkspacePlan {
    /// Plans a single 256B-aligned Spark wave IO + MoE scratch + status buffer whose scratch
    /// derives directly from `magi2_core::abi::required_scratch_bytes(admitted_rows, owned_heads_count)`.
    pub fn plan(admitted_rows: u32, owned_heads_count: u8) -> Result<Self, DitError> {
        let scratch_bytes = required_moe_scratch_bytes(admitted_rows, owned_heads_count)?;
        let io_raw = u64::from(admitted_rows)
            .checked_mul(u64::from(owned_heads_count))
            .and_then(|v| v.checked_mul(MOE_HEAD_DIM as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| DitError::InvalidArgument("Spark io_buf_bytes overflow".into()))?;
        let io_buf_bytes = align_up_u64(io_raw, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let io_in_offset = 0u64;
        let io_out_offset = io_buf_bytes;
        let scratch_offset = io_out_offset
            .checked_add(io_buf_bytes)
            .ok_or_else(|| DitError::InvalidArgument("Spark scratch_offset overflow".into()))?;
        let status_offset = scratch_offset
            .checked_add(scratch_bytes)
            .ok_or_else(|| DitError::InvalidArgument("Spark status_offset overflow".into()))?;
        let status_bytes = align_up_u64(
            std::mem::size_of::<MagiMoeV1DeviceStatus>() as u64,
            MAGI_MOE_WEIGHT_ALIGN,
        )
        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let total_bytes = status_offset
            .checked_add(status_bytes)
            .ok_or_else(|| DitError::InvalidArgument("Spark total_bytes overflow".into()))?;
        Ok(Self {
            admitted_rows,
            owned_heads_count,
            io_in_offset,
            io_out_offset,
            io_buf_bytes,
            scratch_offset,
            scratch_bytes,
            status_offset,
            status_bytes,
            total_bytes,
        })
    }

    /// Builds and strictly validates a `MagiMoeV1Descriptor` anchored to `io_scratch_ptr` using
    /// checked 64-bit address arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub fn build_descriptor(
        &self,
        io_scratch_ptr: u64,
        layer_idx: u16,
        head_mask: u16,
        live_rows: u32,
        row_start: u32,
        origin_rank: u8,
        head_records: &[MagiMoeV1HeadRecord],
    ) -> Result<MagiMoeV1Descriptor, DitError> {
        if io_scratch_ptr == 0 || (io_scratch_ptr % MAGI_MOE_WEIGHT_ALIGN) != 0 {
            return Err(DitError::InvalidArgument(format!(
                "Spark io_scratch_ptr 0x{io_scratch_ptr:x} must be non-null and 256B aligned"
            )));
        }
        if head_records.len() != usize::from(self.owned_heads_count) {
            return Err(DitError::InvalidArgument(format!(
                "Spark head_records len {} != owned_heads_count {}",
                head_records.len(),
                self.owned_heads_count
            )));
        }
        let in_ptr = io_scratch_ptr
            .checked_add(self.io_in_offset)
            .ok_or_else(|| DitError::InvalidArgument("Spark in_ptr overflow".into()))?;
        let out_ptr = io_scratch_ptr
            .checked_add(self.io_out_offset)
            .ok_or_else(|| DitError::InvalidArgument("Spark out_ptr overflow".into()))?;
        let scratch_ptr = io_scratch_ptr
            .checked_add(self.scratch_offset)
            .ok_or_else(|| DitError::InvalidArgument("Spark scratch_ptr overflow".into()))?;
        let status_ptr = io_scratch_ptr
            .checked_add(self.status_offset)
            .ok_or_else(|| DitError::InvalidArgument("Spark status_ptr overflow".into()))?;

        let mut desc = MagiMoeV1Descriptor::default();
        desc.layer_idx = layer_idx;
        desc.active_head_count = self.owned_heads_count;
        desc.span_count = 1;
        desc.head_mask = head_mask;
        desc.admitted_row_capacity = self.admitted_rows;
        desc.scratch_ptr = scratch_ptr;
        desc.scratch_bytes = self.scratch_bytes;
        desc.status_ptr = status_ptr;
        desc.spans[0] = MagiMoeV1RowSpan {
            input_ptr: in_ptr,
            output_ptr: out_ptr,
            live_rows,
            row_start,
            origin_rank,
            _pad: [0; 7],
        };
        for (i, rec) in head_records.iter().enumerate() {
            desc.heads[i] = *rec;
        }
        desc.validate(Some(head_mask))?;
        Ok(desc)
    }
}

/// Builds and strictly validates a local RTX `MagiMoeV1Descriptor` anchored to `workspace_ptr`
/// using `Magi2WorkspacePlan`'s dedicated `moe_local_in_offset`, `moe_local_out_offset`,
/// authoritative `moe_scratch_bytes`, and `moe_status_offset` with checked 64-bit arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn build_local_moe_descriptor(
    plan: &Magi2WorkspacePlan,
    workspace_ptr: u64,
    layer_idx: u16,
    head_mask: u16,
    admitted_rows: u32,
    live_rows: u32,
    row_start: u32,
    origin_rank: u8,
    local_head_records: &[MagiMoeV1HeadRecord],
) -> Result<MagiMoeV1Descriptor, DitError> {
    if workspace_ptr == 0 || (workspace_ptr % MAGI_MOE_WEIGHT_ALIGN) != 0 {
        return Err(DitError::InvalidArgument(format!(
            "workspace_ptr 0x{workspace_ptr:x} must be non-null and 256B aligned"
        )));
    }
    if local_head_records.is_empty() || local_head_records.len() > 16 {
        return Err(DitError::InvalidArgument(format!(
            "invalid local_head_records count {}",
            local_head_records.len()
        )));
    }
    let need_io = u64::from(live_rows)
        .checked_mul(local_head_records.len() as u64)
        .and_then(|v| v.checked_mul(MOE_HEAD_DIM as u64))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| DitError::InvalidArgument("local MoE IO byte length overflow".into()))?;
    if need_io > plan.moe_local_io_bytes {
        return Err(DitError::InvalidArgument(format!(
            "local MoE IO {need_io} B exceeds preplanned moe_local_io_bytes {}",
            plan.moe_local_io_bytes
        )));
    }
    let in_ptr = workspace_ptr
        .checked_add(plan.moe_local_in_offset)
        .ok_or_else(|| DitError::InvalidArgument("local MoE in_ptr overflow".into()))?;
    let out_ptr = workspace_ptr
        .checked_add(plan.moe_local_out_offset)
        .ok_or_else(|| DitError::InvalidArgument("local MoE out_ptr overflow".into()))?;
    let scratch_ptr = workspace_ptr
        .checked_add(plan.moe_scratch_offset)
        .ok_or_else(|| DitError::InvalidArgument("local MoE scratch_ptr overflow".into()))?;
    let status_ptr = workspace_ptr
        .checked_add(plan.moe_status_offset)
        .ok_or_else(|| DitError::InvalidArgument("local MoE status_ptr overflow".into()))?;

    let mut desc = MagiMoeV1Descriptor::default();
    desc.layer_idx = layer_idx;
    desc.active_head_count = local_head_records.len() as u8;
    desc.span_count = 1;
    desc.head_mask = head_mask;
    desc.admitted_row_capacity = admitted_rows;
    desc.scratch_ptr = scratch_ptr;
    desc.scratch_bytes = plan.moe_scratch_bytes;
    desc.status_ptr = status_ptr;
    desc.spans[0] = MagiMoeV1RowSpan {
        input_ptr: in_ptr,
        output_ptr: out_ptr,
        live_rows,
        row_start,
        origin_rank,
        _pad: [0; 7],
    };
    for (idx, rec) in local_head_records.iter().enumerate() {
        desc.heads[idx] = *rec;
    }
    desc.validate(Some(head_mask))?;
    Ok(desc)
}

/// Pure-CPU geometry validator proving a `DenoiseRequest` fits inside a preplanned `Magi2WorkspacePlan`
/// with zero steady-state allocations (never bakes live request counts into compile/cache keys!).
pub fn validate_denoise_fits_workspace(
    plan: &Magi2WorkspacePlan,
    local_rows: usize,
    total_rows: usize,
) -> Result<(), DitError> {
    if local_rows == 0 || total_rows == 0 || local_rows > total_rows {
        return Err(DitError::InvalidArgument(format!(
            "invalid denoise rows local={local_rows} total={total_rows}"
        )));
    }
    let need_res_bytes = (local_rows as u64)
        .checked_mul(WIDE_HIDDEN_SIZE as u64)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| DitError::InvalidArgument("residual size overflow".into()))?;
    let avail_res = plan.residual_b_offset.saturating_sub(plan.residual_a_offset);
    if need_res_bytes > avail_res {
        return Err(DitError::InvalidArgument(format!(
            "request local_rows={local_rows} requires {need_res_bytes} B residual, exceeds preplanned {avail_res} B"
        )));
    }
    let need_perm = (total_rows as u64) * 4;
    let avail_perm = plan.inv_perm_i32_offset.saturating_sub(plan.perm_i32_offset);
    if need_perm > avail_perm {
        return Err(DitError::InvalidArgument(format!(
            "request total_rows={total_rows} exceeds preplanned workspace perm capacity"
        )));
    }
    Ok(())
}

// ============================================================================
// Live GPU 40-Layer DiT Session & Multi-Chunk ODE Runner (`--features cuda-ops`)
// ============================================================================

#[cfg(feature = "cuda-ops")]
fn check_rc(op: &'static str, rc: i32) -> Result<(), DitError> {
    if rc != 0 {
        return Err(DitError::CudaOpFailed { op, code: rc });
    }
    Ok(())
}

/// Preplanned single-allocation workspace layout for the secondary peer RTX GPU (`rtx1`) in
/// `2× RTX + 6× Sparks` serving, holding:
/// - Packed MoE IO + authoritative ABI scratch + device status for `rtx1`'s owned heads (`[2, 3]`)
/// - Half-head Attention Q (`32`), K (`4`), V (`4`), O (`32`), LSE (`32`) buffers for concurrent
///   `2× RTX` head-parallel BF16 Tensor Core FlashAttention over `cudaMemcpyPeerAsync` P2P!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerRtxWorkspacePlan {
    pub max_rows: u64,
    pub wave_cap: u32,
    pub owned_moe_heads: u8,
    pub peer_q_heads: u32,
    pub peer_kv_heads: u32,
    pub moe_in_offset: u64,
    pub moe_out_offset: u64,
    pub moe_io_bytes: u64,
    pub moe_scratch_offset: u64,
    pub moe_scratch_bytes: u64,
    pub moe_status_offset: u64,
    pub attn_q_offset: u64,
    pub attn_k_offset: u64,
    pub attn_v_offset: u64,
    pub attn_out_offset: u64,
    pub attn_lse_offset: u64,
    pub attn_sinks_eff_offset: u64,
    pub attn_q_scales_offset: u64,
    pub attn_k_scales_offset: u64,
    pub attn_v_scales_offset: u64,
    pub total_bytes: u64,
}

impl PeerRtxWorkspacePlan {
    pub fn plan(max_rows: u64, wave_cap: u32, owned_moe_heads: u8) -> Result<Self, DitError> {
        if max_rows == 0 || wave_cap == 0 {
            return Err(DitError::InvalidArgument(
                "PeerRtxWorkspacePlan requires positive max_rows and wave_cap".into(),
            ));
        }
        let mut cursor = 0u64;
        let mut push = |raw_bytes: u64| -> Result<(u64, u64), DitError> {
            let aligned = align_up_u64(raw_bytes, MAGI_MOE_WEIGHT_ALIGN)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let off = cursor;
            cursor = cursor
                .checked_add(aligned)
                .ok_or_else(|| DitError::InvalidArgument("PeerRtx workspace overflow".into()))?;
            Ok((off, aligned))
        };

        let (moe_in_offset, moe_out_offset, moe_io_bytes, moe_scratch_offset, moe_scratch_bytes) =
            if owned_moe_heads > 0 {
                let io_raw = u64::from(wave_cap)
                    .checked_mul(u64::from(owned_moe_heads))
                    .and_then(|v| v.checked_mul(MOE_HEAD_DIM as u64))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| DitError::InvalidArgument("peer moe_io overflow".into()))?;
                let (in_off, io_b) = push(io_raw)?;
                let (out_off, _) = push(io_raw)?;
                let sc_b = required_moe_scratch_bytes(wave_cap, owned_moe_heads)?;
                let (sc_off, _) = push(sc_b)?;
                (in_off, out_off, io_b, sc_off, sc_b)
            } else {
                (0, 0, 0, 0, 0)
            };
        let (moe_status_offset, _) = push(std::mem::size_of::<MagiMoeV1DeviceStatus>() as u64)?;

        let peer_q_heads = 32u32;
        let peer_kv_heads = 4u32;
        let q_bytes = max_rows
            .checked_mul(u64::from(peer_q_heads) * 128 * 2)
            .ok_or_else(|| DitError::InvalidArgument("peer attn_q overflow".into()))?;
        let kv_bytes = max_rows
            .checked_mul(u64::from(peer_kv_heads) * 128 * 2)
            .ok_or_else(|| DitError::InvalidArgument("peer attn_kv overflow".into()))?;
        let lse_bytes = max_rows
            .checked_mul(u64::from(peer_q_heads) * 4)
            .ok_or_else(|| DitError::InvalidArgument("peer attn_lse overflow".into()))?;
        let kv_scales_bytes = max_rows
            .checked_mul(u64::from(peer_kv_heads) * 4)
            .ok_or_else(|| DitError::InvalidArgument("peer attn_kv_scales overflow".into()))?;

        let (attn_q_offset, _) = push(q_bytes)?;
        let (attn_k_offset, _) = push(kv_bytes)?;
        let (attn_v_offset, _) = push(kv_bytes)?;
        let (attn_out_offset, _) = push(q_bytes)?;
        let (attn_lse_offset, _) = push(lse_bytes)?;
        let (attn_sinks_eff_offset, _) = push(lse_bytes)?;
        let (attn_q_scales_offset, _) = push(lse_bytes)?;
        let (attn_k_scales_offset, _) = push(kv_scales_bytes)?;
        let (attn_v_scales_offset, _) = push(kv_scales_bytes)?;

        Ok(Self {
            max_rows,
            wave_cap,
            owned_moe_heads,
            peer_q_heads,
            peer_kv_heads,
            moe_in_offset,
            moe_out_offset,
            moe_io_bytes,
            moe_scratch_offset,
            moe_scratch_bytes,
            moe_status_offset,
            attn_q_offset,
            attn_k_offset,
            attn_v_offset,
            attn_out_offset,
            attn_lse_offset,
            attn_sinks_eff_offset,
            attn_q_scales_offset,
            attn_k_scales_offset,
            attn_v_scales_offset,
            total_bytes: cursor,
        })
    }
}

/// Reusable pool of timing-enabled CUDA events for `--profile-step` / `MAGI2_PROFILE_STEP=1`.
/// Allocated ONLY when profiling is enabled (zero overhead when off).
#[cfg(feature = "cuda-ops")]
struct CudaStepProfiler {
    device_id: i32,
    pairs: Vec<(CudaEventHandle, CudaEventHandle)>,
    recorded: Vec<(StepProfileStage, usize)>,
    host_totals: StepStageTotals,
}

#[cfg(feature = "cuda-ops")]
impl CudaStepProfiler {
    fn new(device_id: i32) -> Self {
        Self {
            device_id,
            pairs: Vec::with_capacity(512),
            recorded: Vec::with_capacity(512),
            host_totals: StepStageTotals::default(),
        }
    }

    fn reset_pass(&mut self) {
        self.recorded.clear();
        self.host_totals = StepStageTotals::default();
    }

    fn begin(&mut self, stage: StepProfileStage, stream: *mut c_void) -> Result<usize, DitError> {
        let idx = self.recorded.len();
        if idx >= self.pairs.len() {
            let start = CudaEventHandle::create(self.device_id, true)?;
            let stop = CudaEventHandle::create(self.device_id, true)?;
            self.pairs.push((start, stop));
        }
        self.pairs[idx].0.record(stream)?;
        self.recorded.push((stage, idx));
        Ok(idx)
    }

    fn end(&mut self, idx: usize, stream: *mut c_void) -> Result<(), DitError> {
        self.pairs[idx].1.record(stream)
    }

    fn add_host_ms(&mut self, stage: StepProfileStage, ms: f64) {
        self.host_totals.add_ms(stage, ms);
    }

    fn collect_pass(&mut self, wall_ms: f64) -> Result<StepStageTotals, DitError> {
        let mut totals = StepStageTotals::new_canonical(wall_ms);
        totals.merge_from(&self.host_totals);
        totals.wall_ms = wall_ms;
        for &(stage, idx) in &self.recorded {
            let ms = self.pairs[idx].0.elapsed_ms(&self.pairs[idx].1)?;
            totals.add_ms(stage, f64::from(ms));
        }
        self.reset_pass();
        Ok(totals)
    }
}

/// Live secondary peer RTX GPU worker (`rtx1`) executing MoE heads `[2, 3]` and Attention Q heads
/// `[32..64]` (KV `[4..8]`) concurrently with `rtx0` and all 6 Sparks!
#[cfg(feature = "cuda-ops")]
pub struct CudaPeerRtxWorker {
    pub rtx_rank: u8,
    pub device_id: i32,
    pub stream: CudaStreamHandle,
    pub arena: CudaWeightArena,
    pub cubin: Option<CudaMoeCubin>,
    pub weights: ResolvedArenaWeights,
    pub ws_ptr: u64,
    pub ws_plan: PeerRtxWorkspacePlan,
    pub moe_seq: u64,
}

#[cfg(feature = "cuda-ops")]
impl CudaPeerRtxWorker {
    pub fn open(
        backend: &CudaMagi2Backend,
        peer_rank: u8,
        workload: WorkloadSpec,
        max_rows: u64,
    ) -> Result<Self, DitError> {
        let (device_id, stream, arena, cubin) =
            backend.initialize_peer_rtx_runtime(peer_rank, workload)?;
        let weights = ResolvedArenaWeights::resolve(&arena.plan, arena.device_ptr)?;
        let ws_plan = PeerRtxWorkspacePlan::plan(
            max_rows,
            backend.config.wave_cap.max(1),
            weights.local_moe_head_count,
        )?;
        let mut ws_ptr = 0u64;
        // SAFETY: allocates single preplanned peer workspace on `device_id`, then restores rtx0.
        unsafe {
            check_rc(
                "peer_rtx_alloc_ws",
                magi2_runtime_alloc_arena(device_id, ws_plan.total_bytes, &mut ws_ptr),
            )?;
            let _ = magi2_runtime_set_device(backend.config.rtx_devices[0]);
        }
        Ok(Self {
            rtx_rank: peer_rank,
            device_id,
            stream,
            arena,
            cubin,
            weights,
            ws_ptr,
            ws_plan,
            moe_seq: 0,
        })
    }

    fn ptr(&self, offset: u64) -> Result<u64, DitError> {
        self.ws_ptr
            .checked_add(offset)
            .ok_or_else(|| DitError::InvalidArgument("peer rtx ws ptr overflow".into()))
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaPeerRtxWorker {
    fn drop(&mut self) {
        let _ = self.stream.sync();
        if self.ws_ptr != 0 {
            // SAFETY: stream drained; frees single preplanned peer RTX workspace.
            unsafe {
                let _ = magi2_runtime_free_arena(self.device_id, self.ws_ptr);
            }
            self.ws_ptr = 0;
        }
    }
}

/// Live GPU 482B MAGI-2 coordinator session owning:
/// - `CudaRuntimeHandle` (single fixed-capacity workspace + cuBLASLt + stream on RTX 0)
/// - `CudaWeightArena` (single preplanned static weight arena: Shard 1 + local NVFP4 heads)
/// - `Option<CudaMoeCubin>` (SM120a NVFP4 W4A4 cubin loaded via `cuModuleLoadData`)
/// - `ResolvedArenaWeights` (all 784 Shard-1 + 36-layer local NVFP4 head GPU pointers)
/// - `Option<CudaPeerRtxWorker>` (RTX 1 peer worker for concurrent 2×RTX Attention + MoE heads `[2,3]`)
#[cfg(feature = "cuda-ops")]
pub struct CudaDitSession {
    pub rtx_rank: u8,
    pub runtime: CudaRuntimeHandle,
    pub arena: CudaWeightArena,
    pub cubin: Option<CudaMoeCubin>,
    pub weights: ResolvedArenaWeights,
    pub peer_rtx1: Option<CudaPeerRtxWorker>,
    pub wave_cap: u32,
    pub mm_chunk_rows: usize,
    pub rtx_count: u8,
    pub spark_attn_heads: u8,
    pub default_precision: AttentionPrecision,
    moe_seq: u64,
    ev_split_done: CudaEventHandle,
    ev_packs_done: CudaEventHandle,
    ev_rtx0_moe_done: CudaEventHandle,
    ev_spark_h2d_done: CudaEventHandle,
    ev_p2p_to_peer_done: CudaEventHandle,
    ev_peer_done: Option<CudaEventHandle>,
    pinned_moe_tx: CudaPinnedU16Buffer,
    pinned_moe_rx: CudaPinnedU16Buffer,
    pinned_status: CudaPinnedU16Buffer,
    profiler: Option<CudaStepProfiler>,
    pub last_pass_profile: Option<StepStageTotals>,
}

#[cfg(feature = "cuda-ops")]
impl CudaDitSession {
    fn init_session_sync_resources(
        dev: i32,
        peer_dev: Option<i32>,
        wave_cap: u32,
    ) -> Result<
        (
            CudaEventHandle,
            CudaEventHandle,
            CudaEventHandle,
            CudaEventHandle,
            CudaEventHandle,
            Option<CudaEventHandle>,
            CudaPinnedU16Buffer,
            CudaPinnedU16Buffer,
            CudaPinnedU16Buffer,
            Option<CudaStepProfiler>,
        ),
        DitError,
    > {
        let ev_split_done = CudaEventHandle::create(dev, false)?;
        let ev_packs_done = CudaEventHandle::create(dev, false)?;
        let ev_rtx0_moe_done = CudaEventHandle::create(dev, false)?;
        let ev_spark_h2d_done = CudaEventHandle::create(dev, false)?;
        let ev_p2p_to_peer_done = CudaEventHandle::create(dev, false)?;
        let ev_peer_done = match peer_dev {
            Some(pd) => {
                let ev = CudaEventHandle::create(pd, false)?;
                // SAFETY: restore active CUDA device back to primary coordinator GPU `dev`.
                unsafe {
                    check_rc("restore_dev0_after_ev", magi2_runtime_set_device(dev))?;
                }
                Some(ev)
            }
            None => None,
        };
        let wave_elems = (wave_cap.max(1) as usize) * NUM_MOE_HEADS * MOE_HEAD_DIM;
        let pinned_moe_tx = CudaPinnedU16Buffer::allocate(wave_elems)?;
        let pinned_moe_rx = CudaPinnedU16Buffer::allocate(wave_elems)?;
        // 32 u16 = 64 bytes: bytes 0..32 for RTX 0 status, bytes 32..64 for RTX 1 status
        let pinned_status = CudaPinnedU16Buffer::allocate(32)?;
        let profiler = if profile_step_enabled_from_env() {
            Some(CudaStepProfiler::new(dev))
        } else {
            None
        };
        Ok((
            ev_split_done,
            ev_packs_done,
            ev_rtx0_moe_done,
            ev_spark_h2d_done,
            ev_p2p_to_peer_done,
            ev_peer_done,
            pinned_moe_tx,
            pinned_moe_rx,
            pinned_status,
            profiler,
        ))
    }

    /// Enables or disables per-stage CUDA-event step profiling (zero overhead when `false`).
    pub fn set_profile_step(&mut self, enabled: bool) {
        if enabled {
            if self.profiler.is_none() {
                self.profiler = Some(CudaStepProfiler::new(self.runtime.device_id));
            }
        } else {
            self.profiler = None;
            self.last_pass_profile = None;
        }
    }

    pub fn is_profile_step_enabled(&self) -> bool {
        self.profiler.is_some()
    }

    /// Initializes a live GPU 482B coordinator session for `rtx_rank` from `CudaMagi2Backend`.
    pub fn open(
        backend: &CudaMagi2Backend,
        rtx_rank: u8,
        workload: WorkloadSpec,
    ) -> Result<Self, DitError> {
        let (runtime, arena, cubin) = backend.initialize_rank_runtime(rtx_rank, workload)?;
        let weights = ResolvedArenaWeights::resolve(&arena.plan, arena.device_ptr)?;
        let plan = runtime.workspace_plan;
        let cast_bytes = plan
            .moe_split_bf16_offset
            .saturating_sub(plan.f32_gemm_cast_offset);
        let mm_chunk_rows = (cast_bytes / ((WIDE_HIDDEN_SIZE as u64) * 4)).max(1) as usize;
        let wave_cap = backend.config.wave_cap.max(1);
        let (
            ev_split_done,
            ev_packs_done,
            ev_rtx0_moe_done,
            ev_spark_h2d_done,
            ev_p2p_to_peer_done,
            ev_peer_done,
            pinned_moe_tx,
            pinned_moe_rx,
            pinned_status,
            profiler,
        ) = Self::init_session_sync_resources(runtime.device_id, None, wave_cap)?;
        Ok(Self {
            rtx_rank,
            runtime,
            arena,
            cubin,
            weights,
            peer_rtx1: None,
            wave_cap,
            mm_chunk_rows,
            rtx_count: backend.config.rtx_count,
            spark_attn_heads: backend.config.spark_attn_heads,
            default_precision: backend.config.attention_precision,
            moe_seq: 0,
            ev_split_done,
            ev_packs_done,
            ev_rtx0_moe_done,
            ev_spark_h2d_done,
            ev_p2p_to_peer_done,
            ev_peer_done,
            pinned_moe_tx,
            pinned_moe_rx,
            pinned_status,
            profiler,
            last_pass_profile: None,
        })
    }

    /// Initializes the full live `1× RTX` or `2× RTX` coordinator cluster session:
    /// - RTX 0 owns Shard 1 + local NVFP4 heads (`[0, 1]` in `4+12`) + full-sequence workspace
    /// - RTX 1 (when `rtx_count == 2`) owns Shard 1 + local NVFP4 heads (`[2, 3]` in `4+12`) +
    ///   dedicated P2P peer workspace for concurrent 2×RTX Attention (`Q[32..64]`, `KV[4..8]`)
    ///   and concurrent 8-GPU MoE waves (`RTX0 [0,1]` + `RTX1 [2,3]` + `6× Sparks [4..15]`)!
    pub fn open_cluster(
        backend: &CudaMagi2Backend,
        workload: WorkloadSpec,
    ) -> Result<Self, DitError> {
        let (runtime, arena, cubin, padded_tokens) =
            backend.initialize_coordinator_runtime(workload)?;
        let weights = ResolvedArenaWeights::resolve(&arena.plan, arena.device_ptr)?;
        let peer_rtx1 = if backend.config.rtx_count >= 2 {
            Some(CudaPeerRtxWorker::open(backend, 1, workload, padded_tokens)?)
        } else {
            None
        };
        let plan = runtime.workspace_plan;
        let cast_bytes = plan
            .moe_split_bf16_offset
            .saturating_sub(plan.f32_gemm_cast_offset);
        let mm_chunk_rows = (cast_bytes / ((WIDE_HIDDEN_SIZE as u64) * 4)).max(1) as usize;
        let wave_cap = backend.config.wave_cap.max(1);
        let peer_dev = peer_rtx1.as_ref().map(|p| p.device_id);
        let (
            ev_split_done,
            ev_packs_done,
            ev_rtx0_moe_done,
            ev_spark_h2d_done,
            ev_p2p_to_peer_done,
            ev_peer_done,
            pinned_moe_tx,
            pinned_moe_rx,
            pinned_status,
            profiler,
        ) = Self::init_session_sync_resources(runtime.device_id, peer_dev, wave_cap)?;
        Ok(Self {
            rtx_rank: 0,
            runtime,
            arena,
            cubin,
            weights,
            peer_rtx1,
            wave_cap,
            mm_chunk_rows,
            rtx_count: backend.config.rtx_count,
            spark_attn_heads: backend.config.spark_attn_heads,
            default_precision: backend.config.attention_precision,
            moe_seq: 0,
            ev_split_done,
            ev_packs_done,
            ev_rtx0_moe_done,
            ev_spark_h2d_done,
            ev_p2p_to_peer_done,
            ev_peer_done,
            pinned_moe_tx,
            pinned_moe_rx,
            pinned_status,
            profiler,
            last_pass_profile: None,
        })
    }

    fn prof_begin(
        &mut self,
        stage: StepProfileStage,
        stream: *mut c_void,
    ) -> Result<Option<usize>, DitError> {
        match self.profiler.as_mut() {
            Some(p) => Ok(Some(p.begin(stage, stream)?)),
            None => Ok(None),
        }
    }

    fn prof_end(&mut self, token: Option<usize>, stream: *mut c_void) -> Result<(), DitError> {
        if let (Some(p), Some(idx)) = (self.profiler.as_mut(), token) {
            p.end(idx, stream)?;
        }
        Ok(())
    }

    fn prof_add_host_ms(&mut self, stage: StepProfileStage, ms: f64) {
        if let Some(p) = self.profiler.as_mut() {
            p.add_host_ms(stage, ms);
        }
    }

    fn ws_ptr(&self, offset: u64) -> Result<u64, DitError> {
        self.runtime
            .workspace_ptr()
            .checked_add(offset)
            .ok_or_else(|| DitError::InvalidArgument("64-bit workspace pointer overflow".into()))
    }

    /// Executes one complete 40-layer (`4 mm_layers + 36 MoE layers`) 482B DiT velocity pass on GPU
    /// using ONLY the single preplanned static weight arena and fixed-capacity workspace arena!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity_gpu(
        &mut self,
        step_idx: u16,
        seq: &BuiltSequence,
        rope_seq_f32: &[f32],
        video_latents_f32: &[f32],
        audio_latents_f32: &[f32],
        text_embeds_f32: &[f32],
        raw_t_per_row: &[f32],
        attention_precision: AttentionPrecision,
        fabric: &dyn CudaClusterFabricCallbacks,
    ) -> Result<(Vec<f32>, Vec<f32>), DitError> {
        let plan = self.runtime.workspace_plan;
        let rows = seq.total_rows;
        let valid_rows = seq.valid_rows;
        validate_denoise_fits_workspace(&plan, rows, rows)?;

        let dev = self.runtime.device_id;
        let stream = self.runtime.stream();
        let aux_stream = self.runtime.aux_stream();
        validate_non_null_stream("CudaDitSession::forward_velocity_gpu", stream)?;
        validate_non_null_stream("CudaDitSession::forward_velocity_gpu(aux)", aux_stream)?;
        let ctx = self.runtime.raw_ctx();
        let pass_t0 = std::time::Instant::now();
        if let Some(p) = self.profiler.as_mut() {
            p.reset_pass();
        }

        // 1. Upload compact per-step sequence metadata (perm, inv_perm, rope_96, raw_t)
        let perm_i32: Vec<i32> = seq.ctx.perm.iter().map(|&x| x as i32).collect();
        let inv_perm_i32: Vec<i32> = seq.ctx.inv_perm.iter().map(|&x| x as i32).collect();
        let ws_base = self.runtime.workspace_ptr();
        // SAFETY: all destination slices live inside preallocated `self.runtime` workspace.
        unsafe {
            check_rc(
                "upload_perm",
                magi2_runtime_upload_arena_slice(
                    dev,
                    ws_base,
                    plan.perm_i32_offset,
                    perm_i32.as_ptr().cast::<c_void>(),
                    (perm_i32.len() * 4) as u64,
                    stream,
                ),
            )?;
            check_rc(
                "upload_inv_perm",
                magi2_runtime_upload_arena_slice(
                    dev,
                    ws_base,
                    plan.inv_perm_i32_offset,
                    inv_perm_i32.as_ptr().cast::<c_void>(),
                    (inv_perm_i32.len() * 4) as u64,
                    stream,
                ),
            )?;
            check_rc(
                "upload_rope",
                magi2_runtime_upload_arena_slice(
                    dev,
                    ws_base,
                    plan.rope_96_f32_offset,
                    rope_seq_f32.as_ptr().cast::<c_void>(),
                    (rope_seq_f32.len() * 4) as u64,
                    stream,
                ),
            )?;
            check_rc(
                "upload_raw_t",
                magi2_runtime_upload_arena_slice(
                    dev,
                    ws_base,
                    plan.raw_t_f32_offset,
                    raw_t_per_row.as_ptr().cast::<c_void>(),
                    (raw_t_per_row.len() * 4) as u64,
                    stream,
                ),
            )?;
        }

        // 2. PreAdapter: project video / audio / text into `residual_b` (sequence order), overwrite
        //    channels 0..64 with sinusoidal time features, then permute into `residual_a` (modality order)!
        let res_seq_ptr = self.ws_ptr(plan.residual_b_offset)? as *mut u16;
        let res_mod_a = self.ws_ptr(plan.residual_a_offset)? as *mut u16;
        let f32_in_ptr = self.ws_ptr(plan.q_norm_f32_offset)?;
        let f32_out_ptr = self.ws_ptr(plan.f32_gemm_cast_offset)? as *mut f32;
        let wide = WIDE_HIDDEN_SIZE as i64;
        let pre_tile = self.mm_chunk_rows.max(1);

        let project_modality = |host_f32: &[f32],
                                row_count: usize,
                                in_ch: usize,
                                dst_row_start: usize,
                                w_ptr: u64,
                                b_ptr: u64|
         -> Result<(), DitError> {
            for r0 in (0..row_count).step_by(pre_tile) {
                let m = (row_count - r0).min(pre_tile);
                let src_slice = &host_f32[r0 * in_ch..(r0 + m) * in_ch];
                // SAFETY: bounded inside preallocated workspace buffers.
                unsafe {
                    check_rc(
                        "upload_pre_in",
                        magi2_runtime_upload_arena_slice(
                            dev,
                            f32_in_ptr,
                            0,
                            src_slice.as_ptr().cast::<c_void>(),
                            (src_slice.len() * 4) as u64,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "pre_gemm_f32",
                        magi2_gemm_f32_tn(
                            ctx,
                            f32_in_ptr as *const f32,
                            w_ptr as *const f32,
                            b_ptr as *const f32,
                            f32_out_ptr,
                            m as i64,
                            wide,
                            in_ch as i64,
                            stream,
                        ),
                    )?;
                    let dst = res_seq_ptr.add((dst_row_start + r0) * WIDE_HIDDEN_SIZE);
                    check_rc(
                        "pre_f32_to_bf16",
                        magi2_f32_to_bf16(f32_out_ptr, dst, (m as i64) * wide, stream),
                    )?;
                }
            }
            Ok(())
        };

        project_modality(
            video_latents_f32,
            seq.video_rows,
            VIDEO_IN_CHANNELS,
            0,
            self.weights.pre_video_w,
            self.weights.pre_video_b,
        )?;
        project_modality(
            audio_latents_f32,
            seq.audio_rows,
            AUDIO_IN_CHANNELS,
            seq.video_rows,
            self.weights.pre_audio_w,
            self.weights.pre_audio_b,
        )?;
        project_modality(
            text_embeds_f32,
            seq.text_rows,
            TEXT_IN_CHANNELS,
            seq.video_rows + seq.audio_rows,
            self.weights.pre_text_w,
            self.weights.pre_text_b,
        )?;
        // Embed any trailing SP-alignment padding rows (`valid_rows..rows`) with zero text vectors
        // (`text_embedder(0) = bias`) matching upstream `magi2.py:409` & `data_proxy.py:189` so
        // channels `64..24576` are never uninitialized!
        let text_end = seq.video_rows + seq.audio_rows + seq.text_rows;
        if rows > text_end {
            let pad_rows = rows - text_end;
            let pad_zeros = vec![0.0f32; pad_rows * TEXT_IN_CHANNELS];
            project_modality(
                &pad_zeros,
                pad_rows,
                TEXT_IN_CHANNELS,
                text_end,
                self.weights.pre_text_w,
                self.weights.pre_text_b,
            )?;
        }

        // SAFETY: `res_seq_ptr`, `raw_t`, `perm`, `res_mod_a` are valid preallocated workspace buffers.
        let raw_t_ptr = self.ws_ptr(plan.raw_t_f32_offset)? as *const f32;
        let perm_ptr = self.ws_ptr(plan.perm_i32_offset)? as *const i32;
        unsafe {
            check_rc(
                "preadapter_time_overwrite",
                magi2_preadapter_time_overwrite_bf16(
                    res_seq_ptr,
                    raw_t_ptr,
                    rows as i64,
                    valid_rows as i64,
                    WIDE_HIDDEN_SIZE as i32,
                    stream,
                ),
            )?;
            check_rc(
                "permute_seq_to_mod",
                magi2_permute_rows_bf16(
                    res_seq_ptr,
                    res_mod_a,
                    perm_ptr,
                    rows as i64,
                    WIDE_HIDDEN_SIZE as i32,
                    stream,
                ),
            )?;
        }

        // 3. Full 40-Layer DiT Execution (`4 mm_layers [0,1,38,39] + 36 MoE layers [2..=37]`)
        let mod0_end = seq.ctx.sizes[0] as i64;
        let mod1_end = (seq.ctx.sizes[0] + seq.ctx.sizes[1]) as i64;
        let q_dim = (NUM_HEADS_Q * HEAD_DIM) as i32;
        let kv_dim = (NUM_HEADS_KV * HEAD_DIM) as i32;
        let qkv_dim = q_dim + 2 * kv_dim;
        let hdim = HIDDEN_SIZE as i32;
        let inv_perm_ptr = self.ws_ptr(plan.inv_perm_i32_offset)? as *const i32;
        let rope_ptr = self.ws_ptr(plan.rope_96_f32_offset)? as *const f32;

        let mut streams_cur = res_mod_a;
        let mut streams_nxt = res_seq_ptr;

        let prec_code = match attention_precision {
            AttentionPrecision::Bf16 => MAGI2_QUANT_ATTN_PREC_BF16,
            AttentionPrecision::Fp8E4m3 | AttentionPrecision::Nvfp4 => {
                MAGI2_QUANT_ATTN_PREC_FP8_E4M3
            }
        };

        let layers_snapshot = self.weights.layers.clone();
        for layer in &layers_snapshot {
            // --- 3a. mHC Attention Pre ---
            let branch_inp = self.ws_ptr(plan.branch_inp_offset)? as *mut u16;
            let branch_norm = self.ws_ptr(plan.branch_norm_offset)? as *mut u16;
            let branch_out = self.ws_ptr(plan.branch_out_offset)? as *mut u16;
            let rms_inv = self.ws_ptr(plan.mhc_rms_inv_f32_offset)? as *mut f32;
            let logits = self.ws_ptr(plan.mhc_logits_f32_offset)? as *mut f32;
            let h_post = self.ws_ptr(plan.mhc_h_post_bf16_offset)? as *mut u16;
            let h_res = self.ws_ptr(plan.mhc_h_res_bf16_offset)? as *mut u16;
            let qkv_ptr = self.ws_ptr(plan.qkv_bf16_offset)? as *mut u16;
            let q_mod_bf16 = self.ws_ptr(plan.attn_out_bf16_offset)? as *mut u16;
            let k_mod_bf16 = self.ws_ptr(plan.k_rope_bf16_offset)? as *mut u16;
            // Reuse `q_rope_bf16` (`s_tot * q_dim * 2`, >= `rows * kv_dim * 2`) as temporary V_mod
            // BEFORE `partial_rope_q` writes `q_rope_bf16` (strictly disjoint lifetimes, zero overflow!).
            let v_mod_bf16 = self.ws_ptr(plan.q_rope_bf16_offset)? as *mut u16;
            let q_norm_mod = self.ws_ptr(plan.q_norm_f32_offset)? as *mut f32;
            let k_norm_mod = self.ws_ptr(plan.k_norm_f32_offset)? as *mut f32;
            let qk_seq_tile_f32 = self.ws_ptr(plan.f32_gemm_cast_offset)? as *mut f32;
            let v_seq_bf16 = self.ws_ptr(plan.v_seq_bf16_offset)? as *mut u16;
            let q_rope_bf16 = self.ws_ptr(plan.q_rope_bf16_offset)? as *mut u16;
            let k_rope_bf16 = self.ws_ptr(plan.k_rope_bf16_offset)? as *mut u16;
            let attn_out_seq = self.ws_ptr(plan.attn_out_bf16_offset)? as *mut u16;
            let lse_seq = self.ws_ptr(plan.lse_f32_offset)? as *mut f32;
            let gate_f32 = self.ws_ptr(plan.gate_f32_offset)? as *mut f32;
            let attn_mod_bf16 = self.ws_ptr(plan.q_rope_bf16_offset)? as *mut u16;

            // SAFETY: all pointers reside inside single static weight arena & workspace arena.
            let t_mhc_a = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "mhc_attn_rms_inv",
                    magi2_mhc_rms_inv_bf16(
                        streams_cur,
                        rms_inv,
                        rows as i64,
                        WIDE_HIDDEN_SIZE as i32,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_mhc_a, stream)?;
            let t_gemm_mhc_a = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
            unsafe {
                self.launch_grouped_bf16_x_f32(
                    streams_cur,
                    layer.mhc_attn_proj_w as *const f32,
                    logits,
                    rows as i64,
                    24,
                    WIDE_HIDDEN_SIZE as i64,
                    layer.attn_modalities,
                    mod0_end,
                    mod1_end,
                )?;
            }
            self.prof_end(t_gemm_mhc_a, stream)?;
            let t_pre_a = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "mhc_attn_sinkhorn_pre",
                    magi2_mhc_sinkhorn_and_pre_bf16(
                        streams_cur,
                        logits,
                        rms_inv,
                        layer.mhc_attn_bias as *const f32,
                        branch_inp,
                        h_post,
                        h_res,
                        rows as i64,
                        hdim,
                        stream,
                    ),
                )?;

                // --- 3b. Attention: PreNorm -> QKV -> QK-Norm -> Permute -> Partial RoPE -> FlashAttn -> Gate -> Proj ---
                check_rc(
                    "attn_pre_norm",
                    magi2_grouped_rms_norm_bf16(
                        branch_inp,
                        layer.attn_pre_norm_w as *const f32,
                        branch_norm,
                        rows as i64,
                        hdim,
                        layer.attn_modalities,
                        mod0_end,
                        mod1_end,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_pre_a, stream)?;
            let t_qkv_gemm = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
            unsafe {
                check_rc(
                    "attn_linear_qkv",
                    magi2_grouped_gemm_bf16(
                        ctx,
                        branch_norm,
                        layer.attn_linear_qkv_w as *const u16,
                        qkv_ptr,
                        rows as i64,
                        qkv_dim,
                        hdim,
                        layer.attn_modalities,
                        mod0_end,
                        mod1_end,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_qkv_gemm, stream)?;

            let t_rope = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                // Split Q, K, V into preallocated full-sequence-sized staging views
                check_rc(
                    "split_qkv",
                    magi2_split_qkv_bf16(
                        qkv_ptr,
                        q_mod_bf16,
                        k_mod_bf16,
                        v_mod_bf16,
                        rows as i64,
                        q_dim,
                        kv_dim,
                        stream,
                    ),
                )?;

                check_rc(
                    "q_rms_norm",
                    magi2_grouped_rms_norm_f32(
                        q_mod_bf16,
                        layer.attn_q_norm_w as *const f32,
                        q_norm_mod,
                        rows as i64,
                        NUM_HEADS_Q as i32,
                        HEAD_DIM as i32,
                        layer.attn_modalities,
                        mod0_end,
                        mod1_end,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;
                check_rc(
                    "k_rms_norm",
                    magi2_grouped_rms_norm_f32(
                        k_mod_bf16,
                        layer.attn_k_norm_w as *const f32,
                        k_norm_mod,
                        rows as i64,
                        NUM_HEADS_KV as i32,
                        HEAD_DIM as i32,
                        layer.attn_modalities,
                        mod0_end,
                        mod1_end,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;

                // Permute V_mod (`q_rope_bf16`) -> `v_seq_bf16` FIRST before writing `q_rope_bf16`!
                check_rc(
                    "permute_v_to_seq",
                    magi2_permute_rows_bf16(
                        v_mod_bf16,
                        v_seq_bf16,
                        inv_perm_ptr,
                        rows as i64,
                        kv_dim,
                        stream,
                    ),
                )?;

                // Row-tiled gather permute (`inv_perm`) + Partial 96/128 4-axis Fourier RoPE for Q & K
                // using bounded `f32_gemm_cast` tile (`mm_chunk_rows * 24576 * 4 B`), eliminating any
                // overflow at full 720p 25fps 10s sequence lengths (113K..227K rows)!
                for r0 in (0..rows).step_by(pre_tile) {
                    let m = (rows - r0).min(pre_tile);
                    let inv_sub = inv_perm_ptr.add(r0);
                    let rope_sub = rope_ptr.add(r0 * 96);
                    check_rc(
                        "permute_q_to_seq",
                        magi2_permute_rows_f32(
                            q_norm_mod,
                            qk_seq_tile_f32,
                            inv_sub,
                            m as i64,
                            q_dim,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "partial_rope_q",
                        magi2_partial_rope_96_128_bf16(
                            qk_seq_tile_f32,
                            rope_sub,
                            q_rope_bf16.add(r0 * (q_dim as usize)),
                            m as i64,
                            NUM_HEADS_Q as i32,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "permute_k_to_seq",
                        magi2_permute_rows_f32(
                            k_norm_mod,
                            qk_seq_tile_f32,
                            inv_sub,
                            m as i64,
                            kv_dim,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "partial_rope_k",
                        magi2_partial_rope_96_128_bf16(
                            qk_seq_tile_f32,
                            rope_sub,
                            k_rope_bf16.add(r0 * (kv_dim as usize)),
                            m as i64,
                            NUM_HEADS_KV as i32,
                            stream,
                        ),
                    )?;
                }
            }
            self.prof_end(t_rope, stream)?;

            // Dispatch Attention: distributed Spark `M2AT`, zero-host-sync dual-RTX BF16/FP8 TC,
            // or single-RTX BF16/FP8 TC!
            let mut handled_by_fabric = false;
            if self.spark_attn_heads > 0 {
                let sp2_t0 = std::time::Instant::now();
                let mut q_h = vec![0u16; rows * NUM_HEADS_Q * HEAD_DIM];
                let mut k_h = vec![0u16; rows * NUM_HEADS_KV * HEAD_DIM];
                let mut v_h = vec![0u16; rows * NUM_HEADS_KV * HEAD_DIM];
                let mut s_h = vec![0.0f32; NUM_HEADS_Q];
                unsafe {
                    check_rc(
                        "dl_q_m2at",
                        magi2_runtime_download_slice(
                            dev,
                            q_h.as_mut_ptr().cast::<c_void>(),
                            q_rope_bf16 as u64,
                            (q_h.len() * 2) as u64,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "dl_k_m2at",
                        magi2_runtime_download_slice(
                            dev,
                            k_h.as_mut_ptr().cast::<c_void>(),
                            k_rope_bf16 as u64,
                            (k_h.len() * 2) as u64,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "dl_v_m2at",
                        magi2_runtime_download_slice(
                            dev,
                            v_h.as_mut_ptr().cast::<c_void>(),
                            v_seq_bf16 as u64,
                            (v_h.len() * 2) as u64,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "dl_sinks_m2at",
                        magi2_runtime_download_slice(
                            dev,
                            s_h.as_mut_ptr().cast::<c_void>(),
                            layer.attn_sinks,
                            (s_h.len() * 4) as u64,
                            stream,
                        ),
                    )?;
                }
                self.runtime.sync()?;
                let mut out_h = vec![0u16; q_h.len()];
                if fabric.dispatch_distributed_attention(
                    step_idx,
                    layer.layer_idx as u16,
                    &q_h,
                    &k_h,
                    &v_h,
                    &s_h,
                    rows,
                    valid_rows,
                    attention_precision,
                    &mut out_h,
                )? {
                    unsafe {
                        check_rc(
                            "ul_attn_out",
                            magi2_runtime_upload_arena_slice(
                                dev,
                                attn_out_seq as u64,
                                0,
                                out_h.as_ptr().cast::<c_void>(),
                                (out_h.len() * 2) as u64,
                                stream,
                            ),
                        )?;
                    }
                    handled_by_fabric = true;
                }
                self.prof_add_host_ms(
                    StepProfileStage::Sp2All2All,
                    sp2_t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
            if !handled_by_fabric {
                let half_q_heads = (NUM_HEADS_Q / 2) as i32;
                let half_kv_heads = (NUM_HEADS_KV / 2) as i32;
                let half_q_bytes = align_up_u64(
                    (rows as u64) * (half_q_heads as u64) * (HEAD_DIM as u64) * 2,
                    MAGI_MOE_WEIGHT_ALIGN,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let half_kv_bytes = align_up_u64(
                    (rows as u64) * (half_kv_heads as u64) * (HEAD_DIM as u64) * 2,
                    MAGI_MOE_WEIGHT_ALIGN,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let tx_needed = (half_q_bytes + 2 * half_kv_bytes) * 2;
                let rx_needed = half_q_bytes * 2;
                let peer_attn_ptrs = self.peer_rtx1.as_ref().and_then(|peer| {
                    if (rows as u64) <= peer.ws_plan.max_rows {
                        Some((
                            peer.device_id,
                            peer.stream.raw(),
                            peer.weights.layers[layer.layer_idx].attn_sinks,
                            peer.ptr(peer.ws_plan.attn_q_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_k_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_v_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_out_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_lse_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_sinks_eff_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_q_scales_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_k_scales_offset).ok()?,
                            peer.ptr(peer.ws_plan.attn_v_scales_offset).ok()?,
                        ))
                    } else {
                        None
                    }
                });
                let use_dual_rtx_attn = peer_attn_ptrs.is_some()
                    && self.ev_peer_done.is_some()
                    && (prec_code == MAGI2_QUANT_ATTN_PREC_BF16
                        || prec_code == MAGI2_QUANT_ATTN_PREC_FP8_E4M3)
                    && plan.p2p_staging_bytes >= tx_needed
                    && plan.p2p_staging_bytes >= rx_needed;

                if use_dual_rtx_attn {
                    let (
                        peer_dev,
                        peer_stream,
                        peer_sinks_base,
                        peer_q,
                        peer_k,
                        peer_v,
                        peer_o,
                        peer_lse,
                        peer_sinks_eff,
                        peer_q_sc,
                        peer_k_sc,
                        peer_v_sc,
                    ) = peer_attn_ptrs.unwrap();
                    let p2p_tx = self.ws_ptr(plan.p2p_staging_tx_offset)?;
                    let p2p_rx = self.ws_ptr(plan.p2p_staging_rx_offset)?;
                    let o0_rx = p2p_rx;
                    let o1_rx = o0_rx + half_q_bytes;
                    let raw_o_bytes =
                        (rows as u64) * (half_q_heads as u64) * (HEAD_DIM as u64) * 2;

                    if prec_code == MAGI2_QUANT_ATTN_PREC_FP8_E4M3 {
                        // Smooth-K FP8 E4M3 quantization ONCE on RTX 0 -> 2x smaller P2P Q/K/V ->
                        // concurrent Blackwell FP8 TC (`m16n8k32.e4m3.e4m3`) on RTX 0 & RTX 1 with
                        // ZERO host syncs (GPU-side CUDA event ordering only)!
                        let t_fp8_prep = self.prof_begin(StepProfileStage::Attention, stream)?;
                        unsafe {
                            check_rc(
                                "prepare_fp8_qkv",
                                magi2_runtime_prepare_fp8_qkv(
                                    ctx,
                                    q_rope_bf16,
                                    k_rope_bf16,
                                    v_seq_bf16,
                                    layer.attn_sinks as *const f32,
                                    rows as i64,
                                    valid_rows as i64,
                                    NUM_HEADS_Q as i32,
                                    NUM_HEADS_KV as i32,
                                    HEAD_DIM as i32,
                                    stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_fp8_prep, stream)?;

                        let full_q_fp8 = self.ws_ptr(plan.fp8_q_offset)? as *const u8;
                        let full_k_fp8 = self.ws_ptr(plan.fp8_k_offset)? as *const u8;
                        let full_v_fp8 = self.ws_ptr(plan.fp8_v_offset)? as *const u8;
                        let full_q_sc = self.ws_ptr(plan.fp8_q_scales_offset)? as *const f32;
                        let full_k_sc = self.ws_ptr(plan.fp8_k_scales_offset)? as *const f32;
                        let full_v_sc = self.ws_ptr(plan.fp8_v_scales_offset)? as *const f32;
                        let full_sinks_eff = self.ws_ptr(plan.sinks_eff_f32_offset)? as *const f32;

                        let fp8_q_b = align_up_u64(
                            (rows as u64) * (half_q_heads as u64) * (HEAD_DIM as u64),
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        let fp8_kv_b = align_up_u64(
                            (rows as u64) * (half_kv_heads as u64) * (HEAD_DIM as u64),
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        let sc_q_b = align_up_u64(
                            (rows as u64) * (half_q_heads as u64) * 4,
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                        let sc_kv_b = align_up_u64(
                            (rows as u64) * (half_kv_heads as u64) * 4,
                            MAGI_MOE_WEIGHT_ALIGN,
                        )
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                        let q1_fp8 = p2p_tx;
                        let k1_fp8 = q1_fp8 + fp8_q_b;
                        let v1_fp8 = k1_fp8 + fp8_kv_b;
                        let q1_sc = v1_fp8 + fp8_kv_b;
                        let k1_sc = q1_sc + sc_q_b;
                        let v1_sc = k1_sc + sc_kv_b;
                        let s1_eff = v1_sc + sc_kv_b;
                        let q0_fp8 = s1_eff + sc_q_b;
                        let k0_fp8 = q0_fp8 + fp8_q_b;
                        let v0_fp8 = k0_fp8 + fp8_kv_b;
                        let q0_sc = v0_fp8 + fp8_kv_b;
                        let k0_sc = q0_sc + sc_q_b;
                        let v0_sc = k0_sc + sc_kv_b;
                        let s0_eff = v0_sc + sc_kv_b;

                        let raw_q_fp8 = (rows as u64) * (half_q_heads as u64) * (HEAD_DIM as u64);
                        let raw_kv_fp8 = (rows as u64) * (half_kv_heads as u64) * (HEAD_DIM as u64);
                        let raw_sc_q = (rows as u64) * (half_q_heads as u64) * 4;
                        let raw_sc_kv = (rows as u64) * (half_kv_heads as u64) * 4;

                        let t_sp2_tx = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc(
                                "slice_q1_fp8",
                                magi2_slice_heads_u8(
                                    full_q_fp8, q1_fp8 as *mut u8, rows as i64,
                                    NUM_HEADS_Q as i32, half_q_heads, half_q_heads, HEAD_DIM as i32, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_k1_fp8",
                                magi2_slice_heads_u8(
                                    full_k_fp8, k1_fp8 as *mut u8, rows as i64,
                                    NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, HEAD_DIM as i32, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_v1_fp8",
                                magi2_slice_heads_u8(
                                    full_v_fp8, v1_fp8 as *mut u8, rows as i64,
                                    NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, HEAD_DIM as i32, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_q1_sc",
                                magi2_slice_f32_cols(
                                    full_q_sc, q1_sc as *mut f32, rows as i64,
                                    NUM_HEADS_Q as i32, half_q_heads, half_q_heads, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_k1_sc",
                                magi2_slice_f32_cols(
                                    full_k_sc, k1_sc as *mut f32, rows as i64,
                                    NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_v1_sc",
                                magi2_slice_f32_cols(
                                    full_v_sc, v1_sc as *mut f32, rows as i64,
                                    NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, stream,
                                ),
                            )?;
                            check_rc(
                                "slice_s1_eff",
                                magi2_slice_f32_cols(
                                    full_sinks_eff, s1_eff as *mut f32, rows as i64,
                                    NUM_HEADS_Q as i32, half_q_heads, half_q_heads, stream,
                                ),
                            )?;
                            cuda_p2p_copy_async(peer_q as *mut c_void, peer_dev, q1_fp8 as *const c_void, dev, raw_q_fp8, stream)?;
                            cuda_p2p_copy_async(peer_k as *mut c_void, peer_dev, k1_fp8 as *const c_void, dev, raw_kv_fp8, stream)?;
                            cuda_p2p_copy_async(peer_v as *mut c_void, peer_dev, v1_fp8 as *const c_void, dev, raw_kv_fp8, stream)?;
                            cuda_p2p_copy_async(peer_q_sc as *mut c_void, peer_dev, q1_sc as *const c_void, dev, raw_sc_q, stream)?;
                            cuda_p2p_copy_async(peer_k_sc as *mut c_void, peer_dev, k1_sc as *const c_void, dev, raw_sc_kv, stream)?;
                            cuda_p2p_copy_async(peer_v_sc as *mut c_void, peer_dev, v1_sc as *const c_void, dev, raw_sc_kv, stream)?;
                            cuda_p2p_copy_async(peer_sinks_eff as *mut c_void, peer_dev, s1_eff as *const c_void, dev, raw_sc_q, stream)?;
                        }
                        self.ev_p2p_to_peer_done.record(stream)?;
                        self.prof_end(t_sp2_tx, stream)?;

                        // Launch RTX 1 Smooth-K FP8 TC FlashAttention async via GPU event (ZERO host sync!)
                        self.ev_p2p_to_peer_done.wait_on_stream(peer_dev, peer_stream)?;
                        unsafe {
                            check_rc(
                                "flash_attn_fp8_rtx1",
                                magi2_flash_attn_fp8_e4m3_on_device(
                                    peer_dev,
                                    peer_q as *const u8,
                                    peer_q_sc as *const f32,
                                    peer_k as *const u8,
                                    peer_k_sc as *const f32,
                                    peer_v as *const u8,
                                    peer_v_sc as *const f32,
                                    peer_sinks_eff as *const f32,
                                    peer_o as *mut u16,
                                    peer_lse as *mut f32,
                                    rows as i64,
                                    valid_rows as i64,
                                    valid_rows as i64,
                                    half_q_heads,
                                    half_kv_heads,
                                    HEAD_DIM as i32,
                                    128,
                                    peer_stream,
                                ),
                            )?;
                        }
                        self.ev_peer_done.as_ref().unwrap().record(peer_stream)?;
                        unsafe {
                            check_rc("restore_dev0_after_fp8_attn1", magi2_runtime_set_device(dev))?;
                        }

                        // Concurrently on RTX 0: slice heads [0..32] & launch Smooth-K FP8 TC FlashAttention!
                        let t_sp2_loc = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc("slice_q0_fp8", magi2_slice_heads_u8(full_q_fp8, q0_fp8 as *mut u8, rows as i64, NUM_HEADS_Q as i32, 0, half_q_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_k0_fp8", magi2_slice_heads_u8(full_k_fp8, k0_fp8 as *mut u8, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_v0_fp8", magi2_slice_heads_u8(full_v_fp8, v0_fp8 as *mut u8, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_q0_sc", magi2_slice_f32_cols(full_q_sc, q0_sc as *mut f32, rows as i64, NUM_HEADS_Q as i32, 0, half_q_heads, stream))?;
                            check_rc("slice_k0_sc", magi2_slice_f32_cols(full_k_sc, k0_sc as *mut f32, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, stream))?;
                            check_rc("slice_v0_sc", magi2_slice_f32_cols(full_v_sc, v0_sc as *mut f32, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, stream))?;
                            check_rc("slice_s0_eff", magi2_slice_f32_cols(full_sinks_eff, s0_eff as *mut f32, rows as i64, NUM_HEADS_Q as i32, 0, half_q_heads, stream))?;
                        }
                        self.prof_end(t_sp2_loc, stream)?;

                        let t_attn0 = self.prof_begin(StepProfileStage::Attention, stream)?;
                        unsafe {
                            check_rc(
                                "flash_attn_fp8_rtx0",
                                magi2_flash_attn_fp8_e4m3(
                                    q0_fp8 as *const u8,
                                    q0_sc as *const f32,
                                    k0_fp8 as *const u8,
                                    k0_sc as *const f32,
                                    v0_fp8 as *const u8,
                                    v0_sc as *const f32,
                                    s0_eff as *const f32,
                                    o0_rx as *mut u16,
                                    lse_seq,
                                    rows as i64,
                                    valid_rows as i64,
                                    valid_rows as i64,
                                    half_q_heads,
                                    half_kv_heads,
                                    HEAD_DIM as i32,
                                    128,
                                    stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_attn0, stream)?;

                        // GPU-side event wait for RTX 1 -> P2P copy O1 back -> scatter O0 & O1 (ZERO host sync!)
                        let t_sp2_rx = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc(
                                "scatter_o0",
                                magi2_scatter_heads_bf16(
                                    o0_rx as *const u16, attn_out_seq, rows as i64,
                                    NUM_HEADS_Q as i32, 0, half_q_heads, HEAD_DIM as i32, stream,
                                ),
                            )?;
                        }
                        self.ev_peer_done.as_ref().unwrap().wait_on_stream(dev, stream)?;
                        unsafe {
                            cuda_p2p_copy_async(o1_rx as *mut c_void, dev, peer_o as *const c_void, peer_dev, raw_o_bytes, stream)?;
                            check_rc(
                                "scatter_o1",
                                magi2_scatter_heads_bf16(
                                    o1_rx as *const u16, attn_out_seq, rows as i64,
                                    NUM_HEADS_Q as i32, half_q_heads, half_q_heads, HEAD_DIM as i32, stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_sp2_rx, stream)?;
                    } else {
                        // Zero-host-sync dual-RTX BF16 Tensor Core FlashAttention!
                        let peer_sinks = (peer_sinks_base + (half_q_heads as u64) * 4) as *const f32;
                        let q1_tx = p2p_tx;
                        let k1_tx = q1_tx + half_q_bytes;
                        let v1_tx = k1_tx + half_kv_bytes;
                        let q0_tx = v1_tx + half_kv_bytes;
                        let k0_tx = q0_tx + half_q_bytes;
                        let v0_tx = k0_tx + half_kv_bytes;
                        let raw_q_bytes = raw_o_bytes;
                        let raw_kv_bytes =
                            (rows as u64) * (half_kv_heads as u64) * (HEAD_DIM as u64) * 2;

                        // 1. Slice heads [32..64] (Q) & [4..8] (K,V) on GPU 0 and P2P-copy to GPU 1!
                        let t_sp2_tx = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc("slice_q1", magi2_slice_heads_bf16(q_rope_bf16, q1_tx as *mut u16, rows as i64, NUM_HEADS_Q as i32, half_q_heads, half_q_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_k1", magi2_slice_heads_bf16(k_rope_bf16, k1_tx as *mut u16, rows as i64, NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_v1", magi2_slice_heads_bf16(v_seq_bf16, v1_tx as *mut u16, rows as i64, NUM_HEADS_KV as i32, half_kv_heads, half_kv_heads, HEAD_DIM as i32, stream))?;
                            cuda_p2p_copy_async(peer_q as *mut c_void, peer_dev, q1_tx as *const c_void, dev, raw_q_bytes, stream)?;
                            cuda_p2p_copy_async(peer_k as *mut c_void, peer_dev, k1_tx as *const c_void, dev, raw_kv_bytes, stream)?;
                            cuda_p2p_copy_async(peer_v as *mut c_void, peer_dev, v1_tx as *const c_void, dev, raw_kv_bytes, stream)?;
                        }
                        self.ev_p2p_to_peer_done.record(stream)?;
                        self.prof_end(t_sp2_tx, stream)?;

                        // 2. Launch GPU 1 BF16 TC FlashAttention via GPU-side CUDA event (ZERO host sync!)
                        self.ev_p2p_to_peer_done.wait_on_stream(peer_dev, peer_stream)?;
                        unsafe {
                            check_rc(
                                "flash_attn_rtx1",
                                magi2_flash_attn_bf16_on_device(
                                    peer_dev,
                                    peer_q as *const u16,
                                    peer_k as *const u16,
                                    peer_v as *const u16,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    peer_sinks,
                                    peer_o as *mut u16,
                                    peer_lse as *mut f32,
                                    rows as i64,
                                    valid_rows as i64,
                                    0,
                                    half_q_heads,
                                    half_kv_heads,
                                    HEAD_DIM as i32,
                                    peer_stream,
                                ),
                            )?;
                        }
                        self.ev_peer_done.as_ref().unwrap().record(peer_stream)?;
                        unsafe {
                            check_rc("restore_dev0_after_attn1", magi2_runtime_set_device(dev))?;
                        }

                        // 3. Concurrently on GPU 0: slice heads [0..32] & run BF16 TC FlashAttention!
                        let t_sp2_loc = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc("slice_q0", magi2_slice_heads_bf16(q_rope_bf16, q0_tx as *mut u16, rows as i64, NUM_HEADS_Q as i32, 0, half_q_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_k0", magi2_slice_heads_bf16(k_rope_bf16, k0_tx as *mut u16, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, HEAD_DIM as i32, stream))?;
                            check_rc("slice_v0", magi2_slice_heads_bf16(v_seq_bf16, v0_tx as *mut u16, rows as i64, NUM_HEADS_KV as i32, 0, half_kv_heads, HEAD_DIM as i32, stream))?;
                        }
                        self.prof_end(t_sp2_loc, stream)?;

                        let t_attn0 = self.prof_begin(StepProfileStage::Attention, stream)?;
                        unsafe {
                            check_rc(
                                "flash_attn_rtx0",
                                magi2_flash_attn_bf16(
                                    q0_tx as *const u16,
                                    k0_tx as *const u16,
                                    v0_tx as *const u16,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    layer.attn_sinks as *const f32,
                                    o0_rx as *mut u16,
                                    lse_seq,
                                    rows as i64,
                                    valid_rows as i64,
                                    0,
                                    half_q_heads,
                                    half_kv_heads,
                                    HEAD_DIM as i32,
                                    stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_attn0, stream)?;

                        // 4. GPU-side event wait for RTX 1 -> P2P copy O[32..64] back -> scatter (ZERO host sync!)
                        let t_sp2_rx = self.prof_begin(StepProfileStage::Sp2All2All, stream)?;
                        unsafe {
                            check_rc("scatter_o0", magi2_scatter_heads_bf16(o0_rx as *const u16, attn_out_seq, rows as i64, NUM_HEADS_Q as i32, 0, half_q_heads, HEAD_DIM as i32, stream))?;
                        }
                        self.ev_peer_done.as_ref().unwrap().wait_on_stream(dev, stream)?;
                        unsafe {
                            cuda_p2p_copy_async(o1_rx as *mut c_void, dev, peer_o as *const c_void, peer_dev, raw_q_bytes, stream)?;
                            check_rc("scatter_o1", magi2_scatter_heads_bf16(o1_rx as *const u16, attn_out_seq, rows as i64, NUM_HEADS_Q as i32, half_q_heads, half_q_heads, HEAD_DIM as i32, stream))?;
                        }
                        self.prof_end(t_sp2_rx, stream)?;
                    }
                } else {
                    let t_attn = self.prof_begin(StepProfileStage::Attention, stream)?;
                    unsafe {
                        check_rc(
                            "flash_attn_dispatch",
                            magi2_runtime_dispatch_attention(
                                ctx,
                                q_rope_bf16,
                                k_rope_bf16,
                                v_seq_bf16,
                                std::ptr::null(),
                                std::ptr::null(),
                                layer.attn_sinks as *const f32,
                                attn_out_seq,
                                lse_seq,
                                rows as i64,
                                valid_rows as i64,
                                0,
                                NUM_HEADS_Q as i32,
                                NUM_HEADS_KV as i32,
                                HEAD_DIM as i32,
                                prec_code,
                                stream,
                            ),
                        )?;
                    }
                    self.prof_end(t_attn, stream)?;
                }
            }

            // Output gate `linear_g`, permute seq->mod + gate apply, `linear_proj`, mHC post!
            let t_gate_gemm = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
            unsafe {
                self.launch_grouped_bf16_x_f32(
                    branch_norm,
                    layer.attn_linear_g_w as *const f32,
                    gate_f32,
                    rows as i64,
                    NUM_HEADS_Q as i64,
                    HIDDEN_SIZE as i64,
                    layer.attn_modalities,
                    mod0_end,
                    mod1_end,
                )?;
            }
            self.prof_end(t_gate_gemm, stream)?;
            let t_gate_el = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "attn_gate_and_perm",
                    magi2_attn_sink_rescale_and_gate_bf16(
                        attn_out_seq,
                        lse_seq,
                        layer.attn_sinks as *const f32,
                        gate_f32,
                        perm_ptr,
                        attn_mod_bf16,
                        rows as i64,
                        valid_rows as i64,
                        NUM_HEADS_Q as i32,
                        HEAD_DIM as i32,
                        0, // online-fused sinks already included in FlashAttn softmax!
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_gate_el, stream)?;
            let t_proj_gemm = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
            unsafe {
                check_rc(
                    "attn_linear_proj",
                    magi2_grouped_gemm_bf16(
                        ctx,
                        attn_mod_bf16,
                        layer.attn_linear_proj_w as *const u16,
                        branch_out,
                        rows as i64,
                        hdim,
                        q_dim,
                        layer.attn_modalities,
                        mod0_end,
                        mod1_end,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_proj_gemm, stream)?;
            let t_mhc_post_a = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "mhc_attn_post",
                    magi2_mhc_post_bf16(
                        streams_cur,
                        branch_out,
                        h_post,
                        h_res,
                        streams_nxt,
                        rows as i64,
                        hdim,
                        stream,
                    ),
                )?;
                std::mem::swap(&mut streams_cur, &mut streams_nxt);

                // --- 3c. mHC MLP Pre ---
                check_rc(
                    "mhc_mlp_rms_inv",
                    magi2_mhc_rms_inv_bf16(
                        streams_cur,
                        rms_inv,
                        rows as i64,
                        WIDE_HIDDEN_SIZE as i32,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_mhc_post_a, stream)?;
            let t_mhc_mlp_gemm = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
            unsafe {
                self.launch_grouped_bf16_x_f32(
                    streams_cur,
                    layer.mhc_mlp_proj_w as *const f32,
                    logits,
                    rows as i64,
                    24,
                    WIDE_HIDDEN_SIZE as i64,
                    layer.attn_modalities,
                    mod0_end,
                    mod1_end,
                )?;
            }
            self.prof_end(t_mhc_mlp_gemm, stream)?;
            let t_mhc_mlp_el = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "mhc_mlp_sinkhorn_pre",
                    magi2_mhc_sinkhorn_and_pre_bf16(
                        streams_cur,
                        logits,
                        rms_inv,
                        layer.mhc_mlp_bias as *const f32,
                        branch_inp,
                        h_post,
                        h_res,
                        rows as i64,
                        hdim,
                        stream,
                    ),
                )?;
                // Note: MLP pre_norm ALWAYS uses 3 modalities across all 40 layers!
                check_rc(
                    "mlp_pre_norm",
                    magi2_grouped_rms_norm_bf16(
                        branch_inp,
                        layer.mlp_pre_norm_w as *const f32,
                        branch_norm,
                        rows as i64,
                        hdim,
                        NUM_MODALITIES as i32,
                        mod0_end,
                        mod1_end,
                        RMS_NORM_EPS,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_mhc_mlp_el, stream)?;

            // --- 3d. Dense mm_layer MLP (row-chunked) OR Overlapped 3-Way MoE ---
            match &layer.mlp_branch {
                ResolvedMlpPointers::DenseMm { gate_up_w, down_w } => {
                    let gu_buf = self.ws_ptr(plan.mm_gate_up_bf16_offset)? as *mut u16;
                    let act_buf = self.ws_ptr(plan.mm_act_bf16_offset)? as *mut u16;
                    let inter = INTERMEDIATE_SIZE as i64;
                    let starts = [0i64, mod0_end, mod1_end];
                    let ends = [mod0_end, mod1_end, rows as i64];
                    for m_idx in 0..3usize {
                        let seg_start = starts[m_idx];
                        let seg_end = ends[m_idx];
                        let mut cur = seg_start;
                        while cur < seg_end {
                            let chunk = (seg_end - cur).min(self.mm_chunk_rows as i64);
                            let t_gu = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                            // SAFETY: weight and workspace slices strictly bounded in 64-bit offsets.
                            unsafe {
                                let x_sub = branch_norm.add((cur * (HIDDEN_SIZE as i64)) as usize);
                                let gu_w = (*gate_up_w as *const u16)
                                    .add(m_idx * 2 * INTERMEDIATE_SIZE * HIDDEN_SIZE);
                                check_rc(
                                    "mm_gate_up",
                                    magi2_gemm_bf16_tn(
                                        ctx,
                                        x_sub,
                                        gu_w,
                                        gu_buf,
                                        chunk,
                                        2 * inter,
                                        HIDDEN_SIZE as i64,
                                        1.0,
                                        0.0,
                                        stream,
                                    ),
                                )?;
                            }
                            self.prof_end(t_gu, stream)?;
                            let t_act = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
                            unsafe {
                                check_rc(
                                    "mm_swiglu7",
                                    magi2_swiglu7_bf16(
                                        gu_buf,
                                        act_buf,
                                        chunk,
                                        INTERMEDIATE_SIZE as i32,
                                        stream,
                                    ),
                                )?;
                            }
                            self.prof_end(t_act, stream)?;
                            let t_dn = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                            unsafe {
                                let y_sub = branch_out.add((cur * (HIDDEN_SIZE as i64)) as usize);
                                let dn_w = (*down_w as *const u16)
                                    .add(m_idx * HIDDEN_SIZE * INTERMEDIATE_SIZE);
                                check_rc(
                                    "mm_down",
                                    magi2_gemm_bf16_tn(
                                        ctx,
                                        act_buf,
                                        dn_w,
                                        y_sub,
                                        chunk,
                                        HIDDEN_SIZE as i64,
                                        inter,
                                        1.0,
                                        0.0,
                                        stream,
                                    ),
                                )?;
                            }
                            self.prof_end(t_dn, stream)?;
                            cur += chunk;
                        }
                    }
                }
                ResolvedMlpPointers::RoutedMoE {
                    split_linear_w,
                    merge_linear_w,
                    shared_gate_up_w,
                    shared_down_w,
                    modality_gate_up_w,
                    modality_down_w,
                    local_head_records,
                } => {
                    let split_buf = self.ws_ptr(plan.moe_split_bf16_offset)? as *mut u16;
                    let merged_buf = self.ws_ptr(plan.moe_merged_bf16_offset)? as *mut u16;
                    let gu_buf = self.ws_ptr(plan.mm_gate_up_bf16_offset)? as *mut u16;
                    let act_buf = self.ws_ptr(plan.mm_act_bf16_offset)? as *mut u16;
                    let shared_out = self.ws_ptr(plan.moe_shared_out_offset)? as *mut u16;
                    let specific_out = self.ws_ptr(plan.moe_specific_out_offset)? as *mut u16;
                    let pack_in = self.ws_ptr(plan.moe_local_in_offset)? as *mut u16;
                    let pack_out = self.ws_ptr(plan.moe_local_out_offset)? as *mut u16;
                    let p2p_tx_ptr = self.ws_ptr(plan.p2p_staging_tx_offset)?;

                    // Precompute exact chunk schedules for `shared_expert` and `specific_expert`
                    // so we can interleave them onto RTX 0 `stream` DURING the 6xSpark RoCE wait
                    // (100% bitwise-identical outputs, hiding dense expert latency for free!).
                    let mut shared_chunks: Vec<(usize, i64)> = Vec::new();
                    for r0 in (0..rows).step_by(self.mm_chunk_rows) {
                        shared_chunks.push((r0, (rows - r0).min(self.mm_chunk_rows) as i64));
                    }
                    let mut specific_chunks: Vec<(usize, i64, i64)> = Vec::new();
                    let mod_starts = [0i64, mod0_end, mod1_end];
                    let mod_ends = [mod0_end, mod1_end, rows as i64];
                    for m_idx in 0..3usize {
                        let mut cur = mod_starts[m_idx];
                        while cur < mod_ends[m_idx] {
                            let chunk = (mod_ends[m_idx] - cur).min(self.mm_chunk_rows as i64);
                            specific_chunks.push((m_idx, cur, chunk));
                            cur += chunk;
                        }
                    }
                    let mut shared_cursor = 0usize;
                    let mut specific_cursor = 0usize;

                    let has_rtx0_moe = self.cubin.is_some() && !local_head_records.is_empty();
                    let rtx0_mask = if has_rtx0_moe {
                        self.weights.local_moe_head_mask
                    } else {
                        0u16
                    };
                    let peer_moe_info: Option<(
                        i32,
                        u16,
                        u8,
                        u64,
                        u64,
                        u64,
                        u64,
                        Vec<MagiMoeV1HeadRecord>,
                    )> = if let Some(peer) = &self.peer_rtx1 {
                        if peer.cubin.is_some() && peer.weights.local_moe_head_count > 0 {
                            if let ResolvedMlpPointers::RoutedMoE {
                                local_head_records: ref peer_recs,
                                ..
                            } = peer.weights.layers[layer.layer_idx].mlp_branch
                            {
                                if !peer_recs.is_empty() {
                                    Some((
                                        peer.device_id,
                                        peer.weights.local_moe_head_mask,
                                        peer.weights.local_moe_head_count,
                                        peer.ptr(peer.ws_plan.moe_in_offset)?,
                                        peer.ptr(peer.ws_plan.moe_out_offset)?,
                                        peer.ptr(peer.ws_plan.moe_scratch_offset)?,
                                        peer.ptr(peer.ws_plan.moe_status_offset)?,
                                        peer_recs.clone(),
                                    ))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let peer_mask_all = peer_moe_info.as_ref().map(|x| x.1).unwrap_or(0u16);
                    let remote_mask: u16 = 0xFFFFu16 & !(rtx0_mask | peer_mask_all);
                    let remote_head_count = remote_mask.count_ones() as usize;

                    // Balanced waves (`B = self.wave_cap`):
                    //   1. `split_linear` on `stream` -> `ev_split_done`
                    //   2. `aux_stream` packs ONLY remote Spark heads (`remote_mask`, e.g. 12 heads =
                    //      25% less PCIe bandwidth) + true async pinned D2H into `pinned_moe_tx`
                    //   3. CONCURRENTLY on `stream` (RTX 0) & `peer.stream` (RTX 1): enqueue local
                    //      RTX 0 cubin + RTX 1 P2P+cubin + 1 chunk of shared/specific experts
                    //   4. Sync ONLY `aux_stream` & immediately dispatch 6xSpark RoCE v2 M2AF wave
                    //      WHILE both RTX GPUs execute local MoE + shared/specific experts!
                    //   5. Event-sync status check -> pinned H2D on `aux_stream` -> GPU-event unpack
                    //      + `merge_linear` (ZERO full-stream stalls!)
                    let waves = plan_waves(rows as u64, 1, self.wave_cap)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    for w in &waves.slices {
                        let w_start = w.per_rtx_starts[0] as usize;
                        let w_rows = w.per_rtx_rows[0] as usize;
                        if w_rows == 0 {
                            continue;
                        }
                        let remote_elems = w_rows * remote_head_count * MOE_HEAD_DIM;
                        let remote_bytes = (remote_elems * 2) as u64;

                        // Step 1: `moe_split_linear` on `stream` -> `ev_split_done`
                        let t_split = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                        unsafe {
                            let x_wave = branch_norm.add(w_start * HIDDEN_SIZE);
                            check_rc(
                                "moe_split_linear",
                                magi2_gemm_bf16_tn(
                                    ctx,
                                    x_wave,
                                    *split_linear_w as *const u16,
                                    split_buf,
                                    w_rows as i64,
                                    SPLIT_MERGE_INTERMEDIATE_SIZE as i64,
                                    HIDDEN_SIZE as i64,
                                    1.0,
                                    0.0,
                                    stream,
                                ),
                            )?;
                        }
                        self.ev_split_done.record(stream)?;
                        self.prof_end(t_split, stream)?;

                        // Step 2: FIRST kick off remote Spark head pack + pinned D2H on `aux_stream`!
                        // `merged_buf` is unused until Spark replies arrive and holds >= 16 heads.
                        if remote_head_count > 0 {
                            self.ev_split_done.wait_on_stream(dev, aux_stream)?;
                            let tx_ptr = self.pinned_moe_tx.as_mut_ptr();
                            unsafe {
                                check_rc(
                                    "pack_remote_spark_heads",
                                    magi2_pack_moe_heads_bf16(
                                        split_buf,
                                        merged_buf,
                                        w_rows as i64,
                                        0,
                                        remote_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        aux_stream,
                                    ),
                                )?;
                                check_rc(
                                    "dl_moe_remote_pinned",
                                    magi2_runtime_download_slice(
                                        dev,
                                        tx_ptr.cast::<c_void>(),
                                        merged_buf as u64,
                                        remote_bytes,
                                        aux_stream,
                                    ),
                                )?;
                            }
                        }

                        // Step 3: CONCURRENTLY enqueue RTX 1 (`[2,3]`) + RTX 0 (`[0,1]`) local MoE
                        // without waiting for Spark D2H or Spark RoCE!
                        let t_rtx_moe = self.prof_begin(StepProfileStage::RtxMoe, stream)?;
                        unsafe {
                            if let Some((peer_dev, peer_mask, peer_hcount, peer_in, _, _, _, _)) =
                                &peer_moe_info
                            {
                                let peer_io_bytes = (w_rows as u64)
                                    * u64::from(*peer_hcount)
                                    * (MOE_HEAD_DIM as u64)
                                    * 2;
                                check_rc(
                                    "pack_peer_rtx1_moe_heads",
                                    magi2_pack_moe_heads_bf16(
                                        split_buf,
                                        p2p_tx_ptr as *mut u16,
                                        w_rows as i64,
                                        0,
                                        *peer_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        stream,
                                    ),
                                )?;
                                cuda_p2p_copy_async(
                                    *peer_in as *mut c_void,
                                    *peer_dev,
                                    p2p_tx_ptr as *const c_void,
                                    dev,
                                    peer_io_bytes,
                                    stream,
                                )?;
                                self.ev_p2p_to_peer_done.record(stream)?;
                            }
                            if has_rtx0_moe {
                                check_rc(
                                    "pack_local_moe_heads",
                                    magi2_pack_moe_heads_bf16(
                                        split_buf,
                                        pack_in,
                                        w_rows as i64,
                                        0,
                                        rtx0_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        stream,
                                    ),
                                )?;
                            }
                        }
                        self.ev_packs_done.record(stream)?;

                        // Launch RTX 1 SM120a cubin async via GPU event (ZERO host sync!)
                        let mut peer_seq_launched: Option<u64> = None;
                        if let (
                            Some(peer),
                            Some((
                                peer_dev,
                                peer_mask,
                                peer_hcount,
                                peer_in,
                                peer_out,
                                peer_scratch,
                                peer_status,
                                peer_recs,
                            )),
                        ) = (self.peer_rtx1.as_mut(), &peer_moe_info)
                        {
                            self.ev_p2p_to_peer_done
                                .wait_on_stream(*peer_dev, peer.stream.raw())?;
                            let peer_cubin = peer.cubin.as_ref().unwrap();
                            let mut pdesc = MagiMoeV1Descriptor::default();
                            pdesc.layer_idx = layer.layer_idx as u16;
                            pdesc.active_head_count = *peer_hcount;
                            pdesc.span_count = 1;
                            pdesc.head_mask = *peer_mask;
                            pdesc.admitted_row_capacity = self.wave_cap;
                            pdesc.scratch_ptr = *peer_scratch;
                            pdesc.scratch_bytes = peer.ws_plan.moe_scratch_bytes;
                            pdesc.status_ptr = *peer_status;
                            pdesc.spans[0] = MagiMoeV1RowSpan {
                                input_ptr: *peer_in,
                                output_ptr: *peer_out,
                                live_rows: w_rows as u32,
                                row_start: w_start as u32,
                                origin_rank: peer.rtx_rank,
                                _pad: [0; 7],
                            };
                            for (idx, rec) in peer_recs.iter().enumerate() {
                                pdesc.heads[idx] = *rec;
                            }
                            let pseq = peer.moe_seq;
                            peer.moe_seq += 1;
                            let peer_status_host = unsafe { self.pinned_status.as_mut_ptr().add(16) };
                            unsafe {
                                peer_cubin.launch(peer.stream.raw(), &pdesc, *peer_mask, pseq)?;
                                check_rc(
                                    "dl_peer_rtx1_moe_status",
                                    magi2_runtime_download_slice(
                                        *peer_dev,
                                        peer_status_host.cast::<c_void>(),
                                        *peer_status,
                                        std::mem::size_of::<MagiMoeV1DeviceStatus>() as u64,
                                        peer.stream.raw(),
                                    ),
                                )?;
                            }
                            self.ev_peer_done.as_ref().unwrap().record(peer.stream.raw())?;
                            peer_seq_launched = Some(pseq);
                            unsafe {
                                check_rc("restore_dev0_after_moe1", magi2_runtime_set_device(dev))?;
                            }
                        }

                        // Launch RTX 0 SM120a cubin async on `stream`!
                        let mut rtx0_seq_launched: Option<u64> = None;
                        if has_rtx0_moe {
                            let cubin = self.cubin.as_ref().unwrap();
                            let desc = build_local_moe_descriptor(
                                &plan,
                                ws_base,
                                layer.layer_idx as u16,
                                rtx0_mask,
                                self.wave_cap,
                                w_rows as u32,
                                w_start as u32,
                                self.rtx_rank,
                                local_head_records,
                            )?;
                            let seq_id = self.moe_seq;
                            self.moe_seq += 1;
                            let rtx0_status_host = self.pinned_status.as_mut_ptr();
                            unsafe {
                                cubin.launch(stream, &desc, rtx0_mask, seq_id)?;
                                check_rc(
                                    "dl_rtx0_moe_status",
                                    magi2_runtime_download_slice(
                                        dev,
                                        rtx0_status_host.cast::<c_void>(),
                                        desc.status_ptr,
                                        std::mem::size_of::<MagiMoeV1DeviceStatus>() as u64,
                                        stream,
                                    ),
                                )?;
                            }
                            self.ev_rtx0_moe_done.record(stream)?;
                            rtx0_seq_launched = Some(seq_id);
                        }
                        self.prof_end(t_rtx_moe, stream)?;

                        // Overlap 1 chunk of `shared_expert` + 1 chunk of `specific_expert` onto
                        // RTX 0 `stream` WHILE the 6 Sparks compute heads `[4..15]` over RoCE v2!
                        if shared_cursor < shared_chunks.len() {
                            let (r0, chunk) = shared_chunks[shared_cursor];
                            shared_cursor += 1;
                            let t_sh = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                            unsafe {
                                let x_sub = branch_norm.add(r0 * HIDDEN_SIZE);
                                let sh_sub = shared_out.add(r0 * HIDDEN_SIZE);
                                check_rc(
                                    "shared_gate_up",
                                    magi2_gemm_bf16_tn(
                                        ctx, x_sub, *shared_gate_up_w as *const u16, gu_buf,
                                        chunk, (2 * SHARED_EXPERT_INTERMEDIATE_SIZE) as i64,
                                        HIDDEN_SIZE as i64, 1.0, 0.0, stream,
                                    ),
                                )?;
                                check_rc(
                                    "shared_swiglu7",
                                    magi2_swiglu7_bf16(
                                        gu_buf, act_buf, chunk,
                                        SHARED_EXPERT_INTERMEDIATE_SIZE as i32, stream,
                                    ),
                                )?;
                                check_rc(
                                    "shared_down",
                                    magi2_gemm_bf16_tn(
                                        ctx, act_buf, *shared_down_w as *const u16, sh_sub,
                                        chunk, HIDDEN_SIZE as i64,
                                        SHARED_EXPERT_INTERMEDIATE_SIZE as i64, 1.0, 0.0, stream,
                                    ),
                                )?;
                            }
                            self.prof_end(t_sh, stream)?;
                        }
                        if specific_cursor < specific_chunks.len() {
                            let (m_idx, cur, chunk) = specific_chunks[specific_cursor];
                            specific_cursor += 1;
                            let t_sp = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                            unsafe {
                                let x_sub = branch_norm.add((cur as usize) * HIDDEN_SIZE);
                                let sp_sub = specific_out.add((cur as usize) * HIDDEN_SIZE);
                                let gu_w = (*modality_gate_up_w as *const u16)
                                    .add(m_idx * 2 * MODALITY_EXPERT_INTERMEDIATE_SIZE * HIDDEN_SIZE);
                                let dn_w = (*modality_down_w as *const u16)
                                    .add(m_idx * HIDDEN_SIZE * MODALITY_EXPERT_INTERMEDIATE_SIZE);
                                check_rc(
                                    "specific_gate_up",
                                    magi2_gemm_bf16_tn(
                                        ctx, x_sub, gu_w, gu_buf, chunk,
                                        (2 * MODALITY_EXPERT_INTERMEDIATE_SIZE) as i64,
                                        HIDDEN_SIZE as i64, 1.0, 0.0, stream,
                                    ),
                                )?;
                                check_rc(
                                    "specific_swiglu7",
                                    magi2_swiglu7_bf16(
                                        gu_buf, act_buf, chunk,
                                        MODALITY_EXPERT_INTERMEDIATE_SIZE as i32, stream,
                                    ),
                                )?;
                                check_rc(
                                    "specific_down",
                                    magi2_gemm_bf16_tn(
                                        ctx, act_buf, dn_w, sp_sub, chunk,
                                        HIDDEN_SIZE as i64,
                                        MODALITY_EXPERT_INTERMEDIATE_SIZE as i64, 1.0, 0.0, stream,
                                    ),
                                )?;
                            }
                            self.prof_end(t_sp, stream)?;
                        }

                        // Step 4: Sync ONLY `aux_stream` (pinned 12-head D2H) and dispatch all 6 Sparks
                        // over RoCE v2 CONCURRENTLY while RTX 0 & RTX 1 execute local heads + dense experts!
                        let roce_t0 = std::time::Instant::now();
                        if remote_head_count > 0 {
                            self.runtime.sync_aux()?;
                            let tx_slice = self.pinned_moe_tx.as_slice(remote_elems)?;
                            let rx_slice = self.pinned_moe_rx.as_mut_slice(remote_elems)?;
                            fabric.dispatch_remote_moe_wave_packed(
                                step_idx,
                                layer.layer_idx as u16,
                                w_start as u32,
                                w_rows as u32,
                                remote_mask,
                                tx_slice,
                                rx_slice,
                            )?;
                        }
                        self.prof_add_host_ms(
                            StepProfileStage::SparkRoceDispatchWait,
                            roce_t0.elapsed().as_secs_f64() * 1000.0,
                        );

                        // Step 5: Lightweight event syncs for RTX 1 & RTX 0 cubin status checks
                        // (never stalls on queued shared/specific dense expert chunks!)
                        if let Some(pseq) = peer_seq_launched {
                            self.ev_peer_done.as_ref().unwrap().sync()?;
                            unsafe {
                                check_rc(
                                    "restore_dev0_after_moe1_sync",
                                    magi2_runtime_set_device(dev),
                                )?;
                            }
                            let status_words = self.pinned_status.as_slice(32)?;
                            let (sc, cseq) = decode_status_from_u16_words(&status_words[16..32]);
                            if sc != MAGI_MOE_STATUS_OK || cseq != pseq {
                                return Err(DitError::InvalidArgument(format!(
                                    "RTX1 MagiMoeV1 device fault layer {}: status_code={sc}, completed_seq={cseq}, expected_seq={pseq}",
                                    layer.layer_idx
                                )));
                            }
                        }
                        if let Some(seq0) = rtx0_seq_launched {
                            self.ev_rtx0_moe_done.sync()?;
                            let status_words = self.pinned_status.as_slice(32)?;
                            let (sc, cseq) = decode_status_from_u16_words(&status_words[0..16]);
                            if sc != MAGI_MOE_STATUS_OK || cseq != seq0 {
                                return Err(DitError::InvalidArgument(format!(
                                    "RTX0 MagiMoeV1 device fault layer {}: status_code={sc}, completed_seq={cseq}, expected_seq={seq0}",
                                    layer.layer_idx
                                )));
                            }
                        }

                        // Step 6: True async pinned H2D on `aux_stream` -> GPU-event unpack of all 16
                        // heads into `merged_buf` -> `moe_merge_linear` (ZERO host sync at wave end!)
                        if remote_head_count > 0 {
                            self.ev_packs_done.wait_on_stream(dev, aux_stream)?;
                            let rx_ptr = self.pinned_moe_rx.as_ptr();
                            unsafe {
                                check_rc(
                                    "ul_moe_remote_pinned",
                                    magi2_runtime_upload_arena_slice(
                                        dev,
                                        split_buf as u64,
                                        0,
                                        rx_ptr.cast::<c_void>(),
                                        remote_bytes,
                                        aux_stream,
                                    ),
                                )?;
                            }
                            self.ev_spark_h2d_done.record(aux_stream)?;
                            self.ev_spark_h2d_done.wait_on_stream(dev, stream)?;
                        }
                        let t_unpack = self.prof_begin(StepProfileStage::RtxMoe, stream)?;
                        unsafe {
                            if remote_head_count > 0 {
                                check_rc(
                                    "unpack_remote_spark_heads",
                                    magi2_unpack_moe_heads_bf16(
                                        split_buf,
                                        merged_buf,
                                        w_rows as i64,
                                        0,
                                        remote_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        stream,
                                    ),
                                )?;
                            }
                            if let Some((peer_dev, peer_mask, peer_hcount, _, peer_out, _, _, _)) =
                                &peer_moe_info
                            {
                                let peer_io_bytes = (w_rows as u64)
                                    * u64::from(*peer_hcount)
                                    * (MOE_HEAD_DIM as u64)
                                    * 2;
                                self.ev_peer_done.as_ref().unwrap().wait_on_stream(dev, stream)?;
                                cuda_p2p_copy_async(
                                    p2p_tx_ptr as *mut c_void,
                                    dev,
                                    *peer_out as *const c_void,
                                    *peer_dev,
                                    peer_io_bytes,
                                    stream,
                                )?;
                                check_rc(
                                    "unpack_peer_rtx1_moe_heads",
                                    magi2_unpack_moe_heads_bf16(
                                        p2p_tx_ptr as *const u16,
                                        merged_buf,
                                        w_rows as i64,
                                        0,
                                        *peer_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        stream,
                                    ),
                                )?;
                            }
                            if has_rtx0_moe {
                                check_rc(
                                    "unpack_local_moe_heads",
                                    magi2_unpack_moe_heads_bf16(
                                        pack_out,
                                        merged_buf,
                                        w_rows as i64,
                                        0,
                                        rtx0_mask,
                                        NUM_MOE_HEADS as i32,
                                        MOE_HEAD_DIM as i32,
                                        stream,
                                    ),
                                )?;
                            }
                        }
                        self.prof_end(t_unpack, stream)?;

                        let t_merge = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                        unsafe {
                            let y_wave = branch_out.add(w_start * HIDDEN_SIZE);
                            check_rc(
                                "moe_merge_linear",
                                magi2_gemm_bf16_tn(
                                    ctx,
                                    merged_buf,
                                    *merge_linear_w as *const u16,
                                    y_wave,
                                    w_rows as i64,
                                    HIDDEN_SIZE as i64,
                                    SPLIT_MERGE_INTERMEDIATE_SIZE as i64,
                                    1.0,
                                    0.0,
                                    stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_merge, stream)?;
                    }

                    // Drain any remaining `shared_expert` chunks not already overlapped with waves!
                    while shared_cursor < shared_chunks.len() {
                        let (r0, chunk) = shared_chunks[shared_cursor];
                        shared_cursor += 1;
                        let t_sh = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                        unsafe {
                            let x_sub = branch_norm.add(r0 * HIDDEN_SIZE);
                            let sh_sub = shared_out.add(r0 * HIDDEN_SIZE);
                            check_rc(
                                "shared_gate_up",
                                magi2_gemm_bf16_tn(
                                    ctx, x_sub, *shared_gate_up_w as *const u16, gu_buf,
                                    chunk, (2 * SHARED_EXPERT_INTERMEDIATE_SIZE) as i64,
                                    HIDDEN_SIZE as i64, 1.0, 0.0, stream,
                                ),
                            )?;
                            check_rc(
                                "shared_swiglu7",
                                magi2_swiglu7_bf16(
                                    gu_buf, act_buf, chunk,
                                    SHARED_EXPERT_INTERMEDIATE_SIZE as i32, stream,
                                ),
                            )?;
                            check_rc(
                                "shared_down",
                                magi2_gemm_bf16_tn(
                                    ctx, act_buf, *shared_down_w as *const u16, sh_sub,
                                    chunk, HIDDEN_SIZE as i64,
                                    SHARED_EXPERT_INTERMEDIATE_SIZE as i64, 1.0, 0.0, stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_sh, stream)?;
                    }

                    // Drain any remaining `specific_expert` chunks not already overlapped with waves!
                    while specific_cursor < specific_chunks.len() {
                        let (m_idx, cur, chunk) = specific_chunks[specific_cursor];
                        specific_cursor += 1;
                        let t_sp = self.prof_begin(StepProfileStage::DenseGemm, stream)?;
                        unsafe {
                            let x_sub = branch_norm.add((cur as usize) * HIDDEN_SIZE);
                            let sp_sub = specific_out.add((cur as usize) * HIDDEN_SIZE);
                            let gu_w = (*modality_gate_up_w as *const u16)
                                .add(m_idx * 2 * MODALITY_EXPERT_INTERMEDIATE_SIZE * HIDDEN_SIZE);
                            let dn_w = (*modality_down_w as *const u16)
                                .add(m_idx * HIDDEN_SIZE * MODALITY_EXPERT_INTERMEDIATE_SIZE);
                            check_rc(
                                "specific_gate_up",
                                magi2_gemm_bf16_tn(
                                    ctx, x_sub, gu_w, gu_buf, chunk,
                                    (2 * MODALITY_EXPERT_INTERMEDIATE_SIZE) as i64,
                                    HIDDEN_SIZE as i64, 1.0, 0.0, stream,
                                ),
                            )?;
                            check_rc(
                                "specific_swiglu7",
                                magi2_swiglu7_bf16(
                                    gu_buf, act_buf, chunk,
                                    MODALITY_EXPERT_INTERMEDIATE_SIZE as i32, stream,
                                ),
                            )?;
                            check_rc(
                                "specific_down",
                                magi2_gemm_bf16_tn(
                                    ctx, act_buf, dn_w, sp_sub, chunk,
                                    HIDDEN_SIZE as i64,
                                    MODALITY_EXPERT_INTERMEDIATE_SIZE as i64, 1.0, 0.0, stream,
                                ),
                            )?;
                        }
                        self.prof_end(t_sp, stream)?;
                    }

                    // Exact MAGI-2 parenthesization: `bf16(routed + bf16(shared + specific))`
                    let t_comb = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
                    unsafe {
                        check_rc(
                            "moe_combine_3way",
                            magi2_moe_combine_3way_bf16(
                                branch_out,
                                shared_out,
                                specific_out,
                                branch_out,
                                (rows * HIDDEN_SIZE) as i64,
                                stream,
                            ),
                        )?;
                    }
                    self.prof_end(t_comb, stream)?;
                }
            }

            // mHC MLP Post
            let t_mhc_post_m = self.prof_begin(StepProfileStage::MhcRopeElementwise, stream)?;
            unsafe {
                check_rc(
                    "mhc_mlp_post",
                    magi2_mhc_post_bf16(
                        streams_cur,
                        branch_out,
                        h_post,
                        h_res,
                        streams_nxt,
                        rows as i64,
                        hdim,
                        stream,
                    ),
                )?;
            }
            self.prof_end(t_mhc_post_m, stream)?;
            std::mem::swap(&mut streams_cur, &mut streams_nxt);
        }

        // 4. Restore sequence order (`inv_perm`) + PostAdapter unscaled FP32 RMSNorm + projections!
        // SAFETY: valid workspace buffers.
        unsafe {
            check_rc(
                "permute_mod_to_seq",
                magi2_permute_rows_bf16(
                    streams_cur,
                    streams_nxt,
                    inv_perm_ptr,
                    rows as i64,
                    WIDE_HIDDEN_SIZE as i32,
                    stream,
                ),
            )?;
        }

        let mut video_vel = vec![0.0f32; seq.video_rows * VIDEO_IN_CHANNELS];
        let mut audio_vel = vec![0.0f32; seq.audio_rows * AUDIO_IN_CHANNELS];

        let run_post_head = |src_row_start: usize,
                             row_count: usize,
                             out_ch: usize,
                             w_ptr: u64,
                             dst_host: &mut [f32]|
         -> Result<(), DitError> {
            for r0 in (0..row_count).step_by(pre_tile) {
                let m = (row_count - r0).min(pre_tile);
                // SAFETY: bounded inside workspace (`f32_gemm_cast` + `q_norm_f32`).
                unsafe {
                    let src_sub = streams_nxt.add((src_row_start + r0) * WIDE_HIDDEN_SIZE);
                    check_rc(
                        "post_rmsnorm",
                        magi2_unscaled_rmsnorm_bf16_to_f32(
                            src_sub,
                            f32_out_ptr,
                            m as i64,
                            WIDE_HIDDEN_SIZE as i32,
                            RMS_NORM_EPS,
                            stream,
                        ),
                    )?;
                    check_rc(
                        "post_gemm_f32",
                        magi2_gemm_f32_tn(
                            ctx,
                            f32_out_ptr,
                            w_ptr as *const f32,
                            std::ptr::null(),
                            f32_in_ptr as *mut f32,
                            m as i64,
                            out_ch as i64,
                            WIDE_HIDDEN_SIZE as i64,
                            stream,
                        ),
                    )?;
                    let dst_slice = &mut dst_host[r0 * out_ch..(r0 + m) * out_ch];
                    check_rc(
                        "dl_post_vel",
                        magi2_runtime_download_slice(
                            dev,
                            dst_slice.as_mut_ptr().cast::<c_void>(),
                            f32_in_ptr,
                            (dst_slice.len() * 4) as u64,
                            stream,
                        ),
                    )?;
                }
            }
            Ok(())
        };

        run_post_head(
            0,
            seq.video_rows,
            VIDEO_IN_CHANNELS,
            self.weights.post_video_w,
            &mut video_vel,
        )?;
        run_post_head(
            seq.video_rows,
            seq.audio_rows,
            AUDIO_IN_CHANNELS,
            self.weights.post_audio_w,
            &mut audio_vel,
        )?;
        self.runtime.sync()?;

        let wall_ms = pass_t0.elapsed().as_secs_f64() * 1000.0;
        self.last_pass_profile = match self.profiler.as_mut() {
            Some(p) => Some(p.collect_pass(wall_ms)?),
            None => None,
        };

        Ok((video_vel, audio_vel))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_grouped_bf16_x_f32(
        &self,
        a_bf16: *const u16,
        b_f32: *const f32,
        c_f32: *mut f32,
        rows: i64,
        n: i64,
        k: i64,
        modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
    ) -> Result<(), DitError> {
        let ctx = self.runtime.raw_ctx();
        let stream = self.runtime.stream();
        if modalities == 1 {
            return check_rc(
                "gemm_bf16_x_f32",
                magi2_gemm_bf16_x_f32_tn(ctx, a_bf16, b_f32, c_f32, rows, n, k, stream),
            );
        }
        let starts = [0i64, mod0_end, mod1_end];
        let ends = [mod0_end, mod1_end, rows];
        for m in 0..3usize {
            let seg = ends[m] - starts[m];
            if seg <= 0 {
                continue;
            }
            check_rc(
                "grouped_bf16_x_f32",
                magi2_gemm_bf16_x_f32_tn(
                    ctx,
                    a_bf16.add((starts[m] * k) as usize),
                    b_f32.add((m as i64 * n * k) as usize),
                    c_f32.add((starts[m] * n) as usize),
                    seg,
                    n,
                    k,
                    stream,
                ),
            )?;
        }
        Ok(())
    }

    /// Full multi-chunk 482B GPU Flow-Matching Euler / UniPC-2M ODE loop with CFG, I2V
    /// first-frame clamping, audio-video latent shift alignment, `StreamEdit` unmasked token
    /// preservation, and step-boundary cancellation!
    pub fn denoise_multi_chunk_gpu<F>(
        &mut self,
        req: &MultiChunkDenoiseRequest,
        fabric: &dyn CudaClusterFabricCallbacks,
        mut on_progress: F,
    ) -> Result<MultiChunkDenoiseResult, DitError>
    where
        F: FnMut(usize, usize, usize, usize) -> bool,
    {
        if req.num_chunks == 0 {
            return Err(DitError::InvalidArgument("num_chunks must be >= 1".into()));
        }
        let base = &req.base_request;
        let chunk_vid_sec = video_seconds(base.seq_spec.video_t, base.seq_spec.fps);
        let chunk_aud_sec = (base.seq_spec.audio_len as f64) / AUDIO_LATENT_FPS;
        let chunk_dur_sec = chunk_vid_sec.max(chunk_aud_sec);

        let mut all_video = Vec::new();
        let mut all_audio = Vec::new();
        let mut summaries = Vec::with_capacity(req.num_chunks);

        for chunk_idx in 0..req.num_chunks {
            let start_time_sec = (chunk_idx as f64) * chunk_dur_sec;
            let seq = build_sequence_with_chunk_offset(&base.seq_spec, start_time_sec, chunk_idx * 2)?;
            let mut chunk_req = base.clone();
            chunk_req.seed = base.seed.wrapping_add(chunk_idx as u64);
            if chunk_idx > 0 {
                chunk_req.first_frame_f32 = None;
                chunk_req.video_edit = None;
                chunk_req.audio_edit = None;
                chunk_req.initial_noise_override = None;
            }
            let res = self.denoise_single_chunk_gpu(&chunk_req, &seq, fabric, |step, steps| {
                on_progress(chunk_idx, req.num_chunks, step, steps)
            })?;
            all_video.extend_from_slice(&res.video_latents_f32);
            all_audio.extend_from_slice(&res.audio_latents_f32);
            summaries.push(ChunkRunSummary {
                chunk_idx,
                start_time_sec,
                prior_kv_rows: 0,
                captured_kv_rows: seq.video_rows + seq.audio_rows,
                steps_completed: res.steps_completed,
            });
        }

        Ok(MultiChunkDenoiseResult {
            video_latents_f32: all_video,
            audio_latents_f32: all_audio,
            chunks: summaries,
            total_cached_kv_rows_per_layer: 0,
            kv_cache_resident_bytes: 0,
        })
    }

    pub fn denoise_single_chunk_gpu<F>(
        &mut self,
        req: &DenoiseRequest,
        seq: &BuiltSequence,
        fabric: &dyn CudaClusterFabricCallbacks,
        mut on_step: F,
    ) -> Result<DenoiseResult, DitError>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if req.first_frame_f32.is_some() && req.video_edit.is_some() {
            return Err(DitError::InvalidArgument(
                "cannot combine locked first_frame (I2V) with video_edit StreamEdit mask".into(),
            ));
        }
        let use_cfg = (req.guidance_scale - 1.0).abs() > 1e-6;
        if use_cfg && req.uncond_text_embeds_f32.is_none() {
            return Err(DitError::InvalidArgument(
                "guidance_scale != 1.0 requires uncond_text_embeds_f32".into(),
            ));
        }
        let rope_seq = compute_rope_table(&seq.coords, 96)?;
        let steps = if req.steps == 0 {
            DEFAULT_NUM_STEPS
        } else {
            req.steps
        };
        let sigmas_v = shifted_schedule(
            steps,
            if req.video_shift <= 0.0 {
                DEFAULT_VIDEO_SHIFT
            } else {
                req.video_shift
            },
        )?;
        let sigmas_a = shifted_schedule(
            steps,
            if req.audio_shift <= 0.0 {
                DEFAULT_AUDIO_SHIFT
            } else {
                req.audio_shift
            },
        )?;

        let v_len = seq.video_rows * VIDEO_IN_CHANNELS;
        let a_len = seq.audio_rows * AUDIO_IN_CHANNELS;
        let frame0_tokens = req.seq_spec.video_h * req.seq_spec.video_w;
        let frame0_len = frame0_tokens * VIDEO_IN_CHANNELS;

        let (mut video_state, mut audio_state) = match &req.initial_noise_override {
            Some((v, a)) => (v.clone(), a.clone()),
            None => (
                sample_noise_f32(req.seed, "base_video", v_len),
                sample_noise_f32(req.seed, "base_audio", a_len),
            ),
        };
        if let Some(ff) = &req.first_frame_f32 {
            video_state[0..frame0_len].copy_from_slice(ff);
        }

        let mut raw_t = vec![0.0f32; seq.total_rows];
        let mut prev_vel_v: Option<(Vec<f32>, f32)> = None;
        let mut prev_vel_a: Option<(Vec<f32>, f32)> = None;

        for step in 0..steps {
            if !on_step(step, steps) {
                fabric.cancel_session("cancelled at GPU ODE step boundary");
                return Err(DitError::Cancelled { step });
            }
            let step_t0 = std::time::Instant::now();
            let sv_i = sigmas_v[step];
            let dv = sv_i - sigmas_v[step + 1];
            let sa_i = sigmas_a[step];
            let da = sa_i - sigmas_a[step + 1];

            raw_t.fill(0.0);
            let (vid_in, vid_prep_opt) = if let Some(ve) = &req.video_edit {
                let prep = ve.prepare(&video_state, sv_i)?;
                raw_t[0..seq.video_rows].copy_from_slice(&prep.t_tok);
                (prep.x_tilde.clone(), Some(prep))
            } else {
                for tok in 0..seq.video_rows {
                    raw_t[tok] = if req.first_frame_f32.is_some() && tok < frame0_tokens {
                        0.0
                    } else {
                        sv_i
                    };
                }
                (video_state.clone(), None)
            };

            let a_start = seq.video_rows;
            let (aud_in, aud_prep_opt) = if let Some(ae) = &req.audio_edit {
                let prep = ae.prepare(&audio_state, sa_i)?;
                raw_t[a_start..a_start + seq.audio_rows].copy_from_slice(&prep.t_tok);
                (prep.x_tilde.clone(), Some(prep))
            } else {
                for tok in 0..seq.audio_rows {
                    raw_t[a_start + tok] = sa_i;
                }
                (audio_state.clone(), None)
            };

            let (mut vel_v, mut vel_a) = self.forward_velocity_gpu(
                step as u16,
                seq,
                &rope_seq,
                &vid_in,
                &aud_in,
                &req.text_embeds_f32,
                &raw_t,
                req.attention_precision,
                fabric,
            )?;
            let mut step_profile = self.last_pass_profile;

            if use_cfg {
                let uncond = req.uncond_text_embeds_f32.as_deref().unwrap();
                let (u_v, u_a) = self.forward_velocity_gpu(
                    step as u16,
                    seq,
                    &rope_seq,
                    &vid_in,
                    &aud_in,
                    uncond,
                    &raw_t,
                    req.attention_precision,
                    fabric,
                )?;
                if let (Some(ref mut acc), Some(ref u_prof)) =
                    (&mut step_profile, self.last_pass_profile)
                {
                    acc.merge_from(u_prof);
                }
                vel_v = apply_cfg_velocity(&vel_v, &u_v, req.guidance_scale)?;
                vel_a = apply_cfg_velocity(&vel_a, &u_a, req.guidance_scale)?;
            }

            if vel_v.iter().any(|x| !x.is_finite()) {
                return Err(DitError::NonFinite("gpu_video_velocity"));
            }
            if vel_a.iter().any(|x| !x.is_finite()) {
                return Err(DitError::NonFinite("gpu_audio_velocity"));
            }

            let eff_v = compute_effective_velocity(
                req.schedule,
                &vel_v,
                prev_vel_v.as_ref().map(|(v, h)| (v.as_slice(), *h)),
                dv,
            );
            let eff_a = compute_effective_velocity(
                req.schedule,
                &vel_a,
                prev_vel_a.as_ref().map(|(v, h)| (v.as_slice(), *h)),
                da,
            );

            if let (Some(ve), Some(prep)) = (&req.video_edit, &vid_prep_opt) {
                video_state = ve.advance(&video_state, &prep.x_tilde, &eff_v, sv_i, dv)?;
            } else {
                for i in 0..v_len {
                    video_state[i] -= eff_v[i] * dv;
                }
                if let Some(ff) = &req.first_frame_f32 {
                    video_state[0..frame0_len].copy_from_slice(ff);
                }
            }

            if let (Some(ae), Some(prep)) = (&req.audio_edit, &aud_prep_opt) {
                audio_state = ae.advance(&audio_state, &prep.x_tilde, &eff_a, sa_i, da)?;
            } else {
                for i in 0..a_len {
                    audio_state[i] -= eff_a[i] * da;
                }
            }

            prev_vel_v = Some((vel_v, dv));
            prev_vel_a = Some((vel_a, da));

            let step_s = step_t0.elapsed().as_secs_f64();
            let v_rms = (video_state.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
                / (v_len.max(1) as f64))
                .sqrt();
            let a_rms = (audio_state.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
                / (a_len.max(1) as f64))
                .sqrt();
            eprintln!(
                "[magi2-dit] step {}/{steps} done in {:.2}s (sigma_v={:.4}->{:.4}, sigma_a={:.4}->{:.4}, v_rms={:.4}, a_rms={:.4}, dual_rtx={})",
                step + 1,
                step_s,
                sv_i,
                sigmas_v[step + 1],
                sa_i,
                sigmas_a[step + 1],
                v_rms,
                a_rms,
                self.peer_rtx1.is_some()
            );
            if let Some(mut prof) = step_profile {
                prof.wall_ms = step_s * 1000.0;
                let cublas_stats = self.runtime.cublas_cache_stats();
                eprintln!(
                    "{}",
                    prof.format_step_report(
                        step + 1,
                        steps,
                        req.attention_precision,
                        Some(cublas_stats),
                    )
                );
            }
        }

        Ok(DenoiseResult {
            video_latents_f32: video_state,
            audio_latents_f32: audio_state,
            steps_completed: steps,
            valid_rows: seq.valid_rows,
            total_rows: seq.total_rows,
        })
    }
}

/// Live SM121a GB10 Spark worker GPU MoE wave session (`magi2-sparkd --live-gpu`).
/// Holds ONE single preplanned packed NVFP4 `CudaWeightArena` + ONE fixed wave IO/scratch arena
/// (sized directly from authoritative `magi2_core::abi::required_scratch_bytes`) + ONE owned
/// non-blocking `CudaStreamHandle` + verified SM121a `CudaMoeCubin` — zero dequantized weight
/// caches, zero null streams, zero steady-state allocs!
#[cfg(feature = "cuda-ops")]
pub struct CudaSparkWorkerSession {
    pub device_id: i32,
    pub stream: CudaStreamHandle,
    pub arena: CudaWeightArena,
    pub cubin: CudaMoeCubin,
    pub io_scratch_ptr: u64,
    pub workspace_plan: SparkWorkerWorkspacePlan,
    pub head_mask: u16,
    pub layer_records: BTreeMap<u16, Vec<MagiMoeV1HeadRecord>>,
}

#[cfg(feature = "cuda-ops")]
impl CudaSparkWorkerSession {
    pub fn open(
        device_id: i32,
        dev_plan: DeviceWeightArenaPlan,
        checkpoint_dir: &std::path::Path,
        programs_dir: &std::path::Path,
        admitted_rows: u32,
        target_sm: i32,
    ) -> Result<Self, DitError> {
        let owned_heads_count = dev_plan.owned_moe_heads.len() as u8;
        let head_mask = dev_plan.head_mask;
        let workspace_plan = SparkWorkerWorkspacePlan::plan(admitted_rows, owned_heads_count)?;
        let manifest =
            crate::cuda_runtime::Magi2ProgramsManifest::load_and_verify(programs_dir, &[target_sm])?;

        // Create real non-blocking CUDA compute stream FIRST (also sets active CUDA device context!).
        let stream = CudaStreamHandle::create(device_id)?;
        let arena = CudaWeightArena::allocate_and_load(
            device_id,
            dev_plan,
            checkpoint_dir,
            stream.raw(),
        )?;
        stream.sync()?;
        let cubin = CudaMoeCubin::load_from_manifest(&manifest, target_sm)?;

        let mut layer_records = BTreeMap::new();
        for layer in magi2_core::config::MOE_LAYER_START..=magi2_core::config::MOE_LAYER_END {
            layer_records.insert(
                layer as u16,
                arena.plan.build_head_records(arena.device_ptr, layer as u16)?,
            );
        }

        let mut io_scratch_ptr = 0u64;
        // SAFETY: allocates single preplanned IO + ABI-sized scratch + status buffer on Spark GPU.
        unsafe {
            check_rc(
                "spark_alloc_io_scratch",
                crate::cuda_runtime::magi2_runtime_alloc_arena(
                    device_id,
                    workspace_plan.total_bytes,
                    &mut io_scratch_ptr,
                ),
            )?;
        }

        Ok(Self {
            device_id,
            stream,
            arena,
            cubin,
            io_scratch_ptr,
            workspace_plan,
            head_mask,
            layer_records,
        })
    }

    pub fn execute_wave(
        &self,
        layer_idx: u16,
        live_rows: u32,
        row_start: u32,
        origin_rank: u8,
        seq: u64,
        input_bf16: &[u16],
    ) -> Result<Vec<u16>, DitError> {
        if live_rows == 0 || live_rows > self.workspace_plan.admitted_rows {
            return Err(DitError::InvalidArgument(format!(
                "Spark live_rows={live_rows} outside 1..={}",
                self.workspace_plan.admitted_rows
            )));
        }
        let expected_elems_u64 = u64::from(live_rows)
            .checked_mul(u64::from(self.workspace_plan.owned_heads_count))
            .and_then(|v| v.checked_mul(MOE_HEAD_DIM as u64))
            .ok_or_else(|| DitError::InvalidArgument("Spark wave element count overflow".into()))?;
        let expected_elems = usize::try_from(expected_elems_u64)
            .map_err(|_| DitError::InvalidArgument("Spark wave element count exceeds usize".into()))?;
        if input_bf16.len() != expected_elems {
            return Err(DitError::ShapeMismatch(format!(
                "Spark wave input len {} != {expected_elems}",
                input_bf16.len()
            )));
        }
        let byte_len = expected_elems_u64
            .checked_mul(2)
            .ok_or_else(|| DitError::InvalidArgument("Spark wave byte length overflow".into()))?;
        let recs = self.layer_records.get(&layer_idx).ok_or_else(|| {
            DitError::InvalidArgument(format!("missing Spark layer {layer_idx} records"))
        })?;

        let stream = self.stream.raw();
        validate_non_null_stream("CudaSparkWorkerSession::execute_wave", stream)?;
        let desc = self.workspace_plan.build_descriptor(
            self.io_scratch_ptr,
            layer_idx,
            self.head_mask,
            live_rows,
            row_start,
            origin_rank,
            recs,
        )?;
        let in_ptr = desc.spans[0].input_ptr;
        let out_ptr = desc.spans[0].output_ptr;
        let status_ptr = desc.status_ptr;
        let mut output_bf16 = vec![0u16; expected_elems];
        let mut status_raw = [0u8; std::mem::size_of::<MagiMoeV1DeviceStatus>()];

        // SAFETY: all device pointers are validated and strictly bounded inside `io_scratch_ptr` & `arena`,
        // and all transfers + cubin launches are serialized on `self.stream` followed by `self.stream.sync()`.
        unsafe {
            check_rc(
                "spark_upload_wave",
                magi2_runtime_upload_arena_slice(
                    self.device_id,
                    in_ptr,
                    0,
                    input_bf16.as_ptr().cast::<c_void>(),
                    byte_len,
                    stream,
                ),
            )?;
            if let Err(err) = self.cubin.launch(stream, &desc, self.head_mask, seq) {
                let _ = self.stream.sync();
                return Err(err);
            }
            check_rc(
                "spark_download_wave",
                magi2_runtime_download_slice(
                    self.device_id,
                    output_bf16.as_mut_ptr().cast::<c_void>(),
                    out_ptr,
                    byte_len,
                    stream,
                ),
            )?;
            check_rc(
                "spark_download_status",
                magi2_runtime_download_slice(
                    self.device_id,
                    status_raw.as_mut_ptr().cast::<c_void>(),
                    status_ptr,
                    status_raw.len() as u64,
                    stream,
                ),
            )?;
        }
        self.stream.sync()?;

        let status_code = u32::from_le_bytes(status_raw[0..4].try_into().unwrap());
        let completed_seq = u64::from_le_bytes(status_raw[16..24].try_into().unwrap());
        if status_code != MAGI_MOE_STATUS_OK || completed_seq != seq {
            return Err(DitError::InvalidArgument(format!(
                "Spark MagiMoeV1 device fault: status_code={status_code}, completed_seq={completed_seq}, expected_seq={seq}"
            )));
        }
        Ok(output_bf16)
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaSparkWorkerSession {
    fn drop(&mut self) {
        // Always drain stream BEFORE freeing IO/scratch memory!
        let _ = self.stream.sync();
        if self.io_scratch_ptr != 0 {
            // SAFETY: stream drained; frees single preplanned Spark IO/scratch buffer.
            unsafe {
                let _ = crate::cuda_runtime::magi2_runtime_free_arena(
                    self.device_id,
                    self.io_scratch_ptr,
                );
            }
            self.io_scratch_ptr = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_runtime::{
        compute_moe_cubin_scratch_bytes, plan_runtime_workspace, validate_non_null_stream,
        Magi2WorkspaceSpec,
    };
    use crate::weight_arena::{
        CheckpointHeaderBundle, ClusterArenaRequest, ClusterWeightArenaPlan,
    };
    use magi2_core::extent_plan::DeviceRank;
    use magi2_core::memory_ledger::{
        plan_static_placement, AspectRatio, PlacementRequest, ResolutionPreset, WorkloadSpec,
    };

    #[test]
    fn resolved_arena_weights_covers_all_40_layers_and_local_nvfp4_heads_with_zero_gpu_calls() {
        let bundle = CheckpointHeaderBundle::from_synthetic_canonical().unwrap();
        let req = ClusterArenaRequest::default(); // 2x RTX + 6x Sparks (4+12)
        let cluster = ClusterWeightArenaPlan::plan(&bundle, &req).unwrap();
        let rtx0 = &cluster.devices[&DeviceRank::Rtx(0)];
        let base_ptr = 0x0000_7F00_0000_0000u64; // synthetic 64-bit GPU base pointer

        let resolved = ResolvedArenaWeights::resolve(rtx0, base_ptr).unwrap();
        assert_eq!(resolved.layers.len(), 40);
        assert_eq!(resolved.local_moe_head_count, 2);
        assert_eq!(resolved.local_moe_head_mask, 0b0011);
        assert_eq!(resolved.pre_video_w % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(resolved.post_audio_w % MAGI_MOE_WEIGHT_ALIGN, 0);

        let mm_count = resolved.layers.iter().filter(|l| l.is_mm).count();
        let moe_count = resolved.layers.iter().filter(|l| !l.is_mm).count();
        assert_eq!(mm_count, 4);
        assert_eq!(moe_count, 36);

        for l in &resolved.layers {
            assert_eq!(l.attn_linear_qkv_w % MAGI_MOE_WEIGHT_ALIGN, 0);
            match &l.mlp_branch {
                ResolvedMlpPointers::DenseMm { gate_up_w, down_w } => {
                    assert!(l.is_mm);
                    assert_eq!(gate_up_w % MAGI_MOE_WEIGHT_ALIGN, 0);
                    assert_eq!(down_w % MAGI_MOE_WEIGHT_ALIGN, 0);
                }
                ResolvedMlpPointers::RoutedMoE {
                    split_linear_w,
                    local_head_records,
                    ..
                } => {
                    assert!(!l.is_mm);
                    assert_eq!(split_linear_w % MAGI_MOE_WEIGHT_ALIGN, 0);
                    assert_eq!(local_head_records.len(), 2);
                    assert_eq!(local_head_records[0].global_head_id, 0);
                    assert_eq!(local_head_records[1].global_head_id, 1);
                    assert_eq!(local_head_records[0].w_gate_up_qweight_ptr % 256, 0);
                }
            }
        }

        // Verify workspace fit validation works cleanly for 540p/12.5fps/4s & 720p/25fps/10s!
        let ws = plan_runtime_workspace(&Magi2WorkspaceSpec::canonical_magi2(
            113_872, 227_744, 227_744, 8192, 2, 2,
        ))
        .unwrap();
        assert!(validate_denoise_fits_workspace(&ws, 29_144, 58_288).is_ok());
        assert!(validate_denoise_fits_workspace(&ws, 113_872, 227_744).is_ok());
        assert!(validate_denoise_fits_workspace(&ws, 200_000, 227_744).is_err());
    }

    #[test]
    fn spark_worker_and_dit_session_moe_scratch_satisfies_abi_across_b_and_h() {
        let make_head_records = |h_count: u8| -> (u16, Vec<MagiMoeV1HeadRecord>) {
            let mut addr = 0x0000_2000_0000_0000u64; // strictly disjoint from workspace at 0x0000_1000_0000_0000
            let mut mask = 0u16;
            let mut recs = Vec::with_capacity(usize::from(h_count));
            for h in 0..u16::from(h_count) {
                mask |= 1u16 << h;
                let gu_q = addr;
                addr += magi2_core::config::GATE_UP_QWEIGHT_HEAD_BYTES;
                let gu_s = addr;
                addr += magi2_core::config::GATE_UP_SCALES_HEAD_BYTES;
                let dn_q = addr;
                addr += magi2_core::config::DOWN_QWEIGHT_HEAD_BYTES;
                let dn_s = addr;
                addr += magi2_core::config::DOWN_SCALES_HEAD_BYTES;
                let rw = addr;
                addr += magi2_core::config::ROUTER_WEIGHT_HEAD_LAYER_BYTES;
                let rb = addr;
                addr += magi2_core::config::ROUTER_BIAS_HEAD_LAYER_BYTES;
                recs.push(MagiMoeV1HeadRecord::with_fixed_strides(
                    h, gu_q, gu_s, dn_q, dn_s, rw, rb,
                ));
            }
            (mask, recs)
        };

        let ws_base = 0x0000_1000_0000_0000u64;

        for b in [1u32, 2, 4, 17, 64, 512, 4096, 8192] {
            for h in [2u8, 4, 12, 16] {
                let abi_min = magi2_core::required_scratch_bytes(b, h).unwrap();
                let cubin_min = compute_moe_cubin_scratch_bytes(u32::from(h), b);
                assert!(cubin_min > 0 && cubin_min <= abi_min);

                let (mask, recs) = make_head_records(h);

                // 1. CudaSparkWorkerSession workspace plan & validated MagiMoeV1Descriptor
                let spark_ws = SparkWorkerWorkspacePlan::plan(b, h).unwrap();
                assert_eq!(spark_ws.scratch_bytes, abi_min);
                assert!(spark_ws.scratch_bytes >= abi_min);
                assert_eq!(spark_ws.io_in_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
                assert_eq!(spark_ws.io_out_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
                assert_eq!(spark_ws.scratch_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
                assert_eq!(spark_ws.status_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
                assert_eq!(spark_ws.total_bytes % MAGI_MOE_WEIGHT_ALIGN, 0);

                let live = b.min(4).max(1);
                let spark_desc = spark_ws
                    .build_descriptor(ws_base, 2, mask, live, 0, 0, &recs)
                    .expect("Spark MagiMoeV1Descriptor must pass abi.rs validation");
                assert_eq!(spark_desc.scratch_bytes, abi_min);
                if b == 8192 && h == 2 {
                    assert_eq!(spark_desc.scratch_bytes, 371_924_736);
                }

                // 2. CudaDitSession workspace plan & validated local MagiMoeV1Descriptor (both 1xRTX and 2xRTX!)
                for rtx_count in [1u32, 2u32] {
                    let dit_spec = Magi2WorkspaceSpec::canonical_magi2(
                        u64::from(b),
                        u64::from(b) * u64::from(rtx_count),
                        u64::from(b) * u64::from(rtx_count),
                        b,
                        u32::from(h),
                        rtx_count,
                    );
                    let dit_ws = plan_runtime_workspace(&dit_spec).unwrap();
                    assert_eq!(dit_ws.moe_scratch_bytes, abi_min);
                    assert!(dit_ws.moe_scratch_bytes >= abi_min);
                    let dit_desc = build_local_moe_descriptor(
                        &dit_ws, ws_base, 2, mask, b, live, 0, 0, &recs,
                    )
                    .expect("DiT local MagiMoeV1Descriptor must pass abi.rs validation");
                    assert_eq!(dit_desc.scratch_bytes, abi_min);
                }
            }
        }
    }

    #[test]
    fn exact_other_bytes_zero_ledger_parity_across_all_8_nodes() {
        let bundle = CheckpointHeaderBundle::from_synthetic_canonical().unwrap();
        let workloads = [
            WorkloadSpec {
                resolution: ResolutionPreset::P540,
                aspect_ratio: AspectRatio::R16x9,
                fps: 12.5,
                seconds: 4.0,
                text_tokens: 512,
                ref_tokens: 0,
                steps: 16,
            },
            WorkloadSpec {
                resolution: ResolutionPreset::P720,
                aspect_ratio: AspectRatio::R16x9,
                fps: 25.0,
                seconds: 10.0,
                text_tokens: 512,
                ref_tokens: 0,
                steps: 16,
            },
        ];

        for workload in workloads {
            let mut arena_req = ClusterArenaRequest::default();
            arena_req.workload = workload;
            let cluster = ClusterWeightArenaPlan::plan(&bundle, &arena_req).unwrap();
            assert!(cluster.audit.all_ledgers_zero_other_bytes);

            let mut place_req = PlacementRequest::default();
            place_req.workload = workload;
            let placement = plan_static_placement(&place_req).unwrap();

            let expected_h2_scratch = magi2_core::required_scratch_bytes(arena_req.wave_cap, 2).unwrap();
            assert_eq!(expected_h2_scratch, 371_924_736);

            let geom = workload.compute_geometry(arena_req.rtx_count).unwrap();
            let dit_ws = plan_runtime_workspace(&Magi2WorkspaceSpec::canonical_magi2(
                geom.local_tokens_per_rtx,
                geom.padded_tokens,
                geom.padded_tokens,
                arena_req.wave_cap,
                2,
                2,
            ))
            .unwrap();
            let spark_ws = SparkWorkerWorkspacePlan::plan(arena_req.wave_cap, 2).unwrap();

            // Check both RTX nodes (`rtx0..1`)
            for r in 0..2u8 {
                let rank = DeviceRank::Rtx(r);
                let l_arena = &cluster.ledgers[&rank];
                let l_place = &placement.rtx_ledgers[usize::from(r)];
                for ledger in [l_arena, l_place] {
                    let used = ledger.total_bytes().unwrap();
                    let rec = ledger.reconcile(used).unwrap();
                    assert_eq!(rec.other_bytes, 0, "non-zero other_bytes on {rank}");
                    assert!(rec.ok);
                    let scratch_owner = ledger
                        .owners
                        .iter()
                        .find(|o| o.name == "magi2/moe/rtx_local_scratch")
                        .expect("rtx ledger missing magi2/moe/rtx_local_scratch");
                    assert_eq!(scratch_owner.bytes, expected_h2_scratch);
                    assert_eq!(scratch_owner.bytes, dit_ws.moe_scratch_bytes);
                    let status_owner = ledger
                        .owners
                        .iter()
                        .find(|o| o.name == "magi2/moe/device_status")
                        .expect("rtx ledger missing magi2/moe/device_status");
                    assert_eq!(status_owner.bytes, MAGI_MOE_WEIGHT_ALIGN);
                }
            }

            // Check all 6 Spark nodes (`spark0..5`)
            for s in 0..6u8 {
                let rank = DeviceRank::Spark(s);
                let l_arena = &cluster.ledgers[&rank];
                let l_place = &placement.spark_ledgers[usize::from(s)];
                for ledger in [l_arena, l_place] {
                    let used = ledger.total_bytes().unwrap();
                    let rec = ledger.reconcile(used).unwrap();
                    assert_eq!(rec.other_bytes, 0, "non-zero other_bytes on {rank}");
                    assert!(rec.ok);
                    let scratch_owner = ledger
                        .owners
                        .iter()
                        .find(|o| o.name == "magi2/moe/wave_scratch")
                        .expect("spark ledger missing magi2/moe/wave_scratch");
                    assert_eq!(scratch_owner.bytes, expected_h2_scratch);
                    assert_eq!(scratch_owner.bytes, spark_ws.scratch_bytes);
                    let status_owner = ledger
                        .owners
                        .iter()
                        .find(|o| o.name == "magi2/moe/device_status")
                        .expect("spark ledger missing magi2/moe/device_status");
                    assert_eq!(status_owner.bytes, spark_ws.status_bytes);
                    let io_owner = ledger
                        .owners
                        .iter()
                        .find(|o| o.name == "magi2/rdma/io_slots")
                        .expect("spark ledger missing magi2/rdma/io_slots");
                    assert!(
                        io_owner.bytes >= spark_ws.io_buf_bytes * 2,
                        "spark io_slots {} < runtime IO {}",
                        io_owner.bytes,
                        spark_ws.io_buf_bytes * 2
                    );
                }
            }
        }
    }

    #[test]
    fn non_null_stream_contract_rejects_null_stream() {
        let err = validate_non_null_stream("CudaSparkWorkerSession::execute_wave", std::ptr::null_mut())
            .unwrap_err();
        assert!(err.to_string().contains("null CUDA stream"));
        assert!(validate_non_null_stream(
            "CudaSparkWorkerSession::execute_wave",
            0x2000usize as *mut libc::c_void
        )
        .is_ok());
    }

    #[test]
    fn peer_rtx_workspace_plan_is_aligned_and_fits_vram() {
        let p = PeerRtxWorkspacePlan::plan(57_896, 8192, 2).unwrap();
        assert_eq!(p.moe_in_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.moe_out_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.moe_scratch_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_q_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_out_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_sinks_eff_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_q_scales_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_k_scales_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.attn_v_scales_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.total_bytes % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(p.moe_scratch_bytes, magi2_core::required_scratch_bytes(8192, 2).unwrap());
        assert!(p.total_bytes < 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn step_profiler_totals_and_status_word_decoding_work_on_cpu() {
        let mut prof = StepStageTotals::new_canonical(10_000.0);
        prof.add_ms(StepProfileStage::Attention, 2_000.0);
        prof.add_ms(StepProfileStage::DenseGemm, 3_000.0);
        prof.add_ms(StepProfileStage::RtxMoe, 2_500.0);
        prof.add_ms(StepProfileStage::SparkRoceDispatchWait, 4_000.0);
        prof.add_ms(StepProfileStage::MhcRopeElementwise, 800.0);
        prof.add_ms(StepProfileStage::Sp2All2All, 500.0);

        assert!((prof.sum_stages_ms() - 12_800.0).abs() < 1e-6);
        assert!((prof.overlap_saved_ms() - 2_800.0).abs() < 1e-6);
        let report = prof.format_step_report(
            1,
            16,
            AttentionPrecision::Bf16,
            Some(CublasCacheStats {
                hits: 2940,
                misses: 60,
                evictions: 0,
                entries: 60,
            }),
        );
        for stage in [
            "attention",
            "dense_gemm",
            "rtx_moe",
            "spark_roce_dispatch_wait",
            "mhc_rope_elementwise",
            "sp2_all2all",
            "cublasLt_cache(hits=2940 misses=60 evictions=0 entries=60)",
        ] {
            assert!(report.contains(stage), "report missing {stage}:\n{report}");
        }

        // Verify pinned status word decoding matches MagiMoeV1DeviceStatus layout byte-for-byte
        let mut raw_bytes = [0u8; std::mem::size_of::<MagiMoeV1DeviceStatus>()];
        raw_bytes[0..4].copy_from_slice(&0x0000_0005u32.to_le_bytes());
        raw_bytes[16..24].copy_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
        let mut words = [0u16; 16];
        for (i, chunk) in raw_bytes.chunks_exact(2).enumerate() {
            words[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
        let (sc, seq) = decode_status_from_u16_words(&words);
        assert_eq!(sc, 5);
        assert_eq!(seq, 0x1234_5678_9ABC_DEF0u64);
    }
}
