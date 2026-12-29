//! Exact `other_bytes == 0` memory ledger and static placement planner for `1×/2× RTX` × `4/6/8 Sparks`
//! across `0+16`, `4+12`, `6+10` head splits, balanced wave scheduling (`B = 8192` default),
//! Spark 0/1 companion residency, fail-closed capacity refusal, and `[UNQUALIFIED_WORK]` warnings.

use crate::abi::{required_scratch_bytes, MAGI_MOE_WEIGHT_ALIGN};
use crate::config::{
    NUM_LAYERS, NUM_MOE_HEADS, NUM_MOE_LAYERS, ROUTED_HEAD_ALL_LAYERS_BYTES,
    ROUTER_ALL_HEADS_ALL_LAYERS_BYTES, ROUTER_HEAD_ALL_LAYERS_BYTES, SHARD1_BF16_BYTES,
    SHARD1_F32_BYTES, SHARD1_PAYLOAD_BYTES,
};
use crate::extent_plan::{DeviceRank, ExtentPlanError, HeadAssignment};
use crate::m2af::{M2AF_BF16_HEAD_ROW_BYTES, M2AF_FRAMING_BYTES, M2AF_RING_DEPTH};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const GIB: u64 = 1u64 << 30;
pub const MIB: u64 = 1u64 << 20;

/// Default usable VRAM per RTX PRO 6000 (95.50 GiB usable out of 96 GiB physical).
pub const DEFAULT_RTX_USABLE_BYTES: u64 = 102_542_344_192; // 95.50 GiB
/// Default usable unified memory per GB10 Spark (`115.5 GiB` MemAvailable + `2.0 GiB` spark-attic = `117.5 GiB`).
pub const DEFAULT_SPARK_USABLE_BYTES: u64 = 126_164_664_320; // 117.50 GiB
/// Default idle available host RAM on `raptor` (~113 GiB realistic available out of 183 GiB physical).
pub const DEFAULT_HOST_AVAILABLE_BYTES: u64 = 113 * GIB; // 113.00 GiB

pub const DEFAULT_WAVE_CAP: u32 = 8192;
pub const DEFAULT_MM_MLP_CHUNK: u64 = 8192;

// Verified companion sizes from RFC System §2 & Target Checkpoints table:
/// Pruned `Qwen/Qwen3.5-27B-FP8` (`embed_tokens + visual + layers[0..61]`): `25.23 GiB`.
pub const COMPANION_QWEN35_WEIGHT_BYTES: u64 = 27_090_506_547; // ~25.23 GiB
pub const COMPANION_QWEN35_SCRATCH_BYTES: u64 = 4 * GIB;
/// `Wan2.2_VAE` (`2.6253 GiB`) + `TurboVAED` (`0.4086 GiB` disk/FP32) + `EAR_VAE` (`0.5508 GiB`) = `3.5847 GiB` (~3.59 GiB).
pub const COMPANION_VAES_WEIGHT_BYTES: u64 = 2_818_839_170 + 428_491_568 + 591_453_838; // 3,838,784,576 B (3.575 GiB)
pub const COMPANION_VAES_SCRATCH_BYTES: u64 = 5 * GIB;

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("invalid placement request: {0}")]
    InvalidRequest(String),
    #[error("extent/head assignment error: {0}")]
    Extent(#[from] ExtentPlanError),
    #[error("insufficient memory on {device}: required {required_bytes} B ({req_gib:.2} GiB) exceeds capacity {capacity_bytes} B ({cap_gib:.2} GiB) by {deficit_bytes} B")]
    InsufficientMemory {
        device: String,
        required_bytes: u64,
        capacity_bytes: u64,
        deficit_bytes: u64,
        req_gib: f64,
        cap_gib: f64,
    },
    #[error("checked u64 arithmetic overflow in {0}")]
    Overflow(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryCategory {
    Weights,
    Experts,
    Router,
    Activations,
    Workspace,
    Transport,
    Companion,
    Runtime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedOwner {
    pub name: String,
    pub category: MemoryCategory,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub device: String,
    pub accounted_bytes: u64,
    pub measured_bytes: u64,
    pub other_bytes: i64,
    pub ok: bool,
}

/// Strict per-device memory ledger: every allocation has one named owner charged once.
/// `other_bytes` MUST be `0` upon reconciliation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemoryLedger {
    pub device: String,
    pub capacity_bytes: u64,
    pub owners: Vec<NamedOwner>,
}

impl DeviceMemoryLedger {
    pub fn new(device: impl Into<String>, capacity_bytes: u64) -> Self {
        Self {
            device: device.into(),
            capacity_bytes,
            owners: Vec::new(),
        }
    }

    pub fn charge(
        &mut self,
        name: impl Into<String>,
        category: MemoryCategory,
        bytes: u64,
    ) -> Result<(), PlanError> {
        let name = name.into();
        if self.owners.iter().any(|o| o.name == name) {
            return Err(PlanError::InvalidRequest(format!(
                "duplicate memory owner {name:?} on {}",
                self.device
            )));
        }
        self.owners.push(NamedOwner {
            name,
            category,
            bytes,
        });
        Ok(())
    }

    pub fn total_bytes(&self) -> Result<u64, PlanError> {
        let mut sum = 0u64;
        for o in &self.owners {
            sum = sum
                .checked_add(o.bytes)
                .ok_or(PlanError::Overflow("ledger total_bytes"))?;
        }
        Ok(sum)
    }

    pub fn free_bytes(&self) -> Result<i64, PlanError> {
        let used = self.total_bytes()?;
        Ok(self.capacity_bytes as i64 - used as i64)
    }

    pub fn validate_fits(&self) -> Result<(), PlanError> {
        let required_bytes = self.total_bytes()?;
        if required_bytes > self.capacity_bytes {
            let deficit_bytes = required_bytes - self.capacity_bytes;
            return Err(PlanError::InsufficientMemory {
                device: self.device.clone(),
                required_bytes,
                capacity_bytes: self.capacity_bytes,
                deficit_bytes,
                req_gib: required_bytes as f64 / GIB as f64,
                cap_gib: self.capacity_bytes as f64 / GIB as f64,
            });
        }
        Ok(())
    }

    /// Reconciles named accounted bytes against a measured device used-bytes reading.
    /// `ok` is true iff `other_bytes == 0`.
    pub fn reconcile(&self, measured_bytes: u64) -> Result<ReconciliationReport, PlanError> {
        let accounted_bytes = self.total_bytes()?;
        let other_bytes = measured_bytes as i64 - accounted_bytes as i64;
        Ok(ReconciliationReport {
            device: self.device.clone(),
            accounted_bytes,
            measured_bytes,
            other_bytes,
            ok: other_bytes == 0,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolutionPreset {
    P540,
    P720,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AspectRatio {
    R16x9,
    R9x16,
    R4x3,
    R3x4,
    R1x1,
    R21x9,
}

impl ResolutionPreset {
    pub fn dimensions(self, aspect: AspectRatio) -> (u32, u32) {
        match (self, aspect) {
            (Self::P540, AspectRatio::R16x9) => (896, 512),
            (Self::P540, AspectRatio::R9x16) => (512, 896),
            (Self::P540, AspectRatio::R4x3) => (832, 624),
            (Self::P540, AspectRatio::R3x4) => (624, 832),
            (Self::P540, AspectRatio::R1x1) => (720, 720),
            (Self::P540, AspectRatio::R21x9) => (1120, 480),
            (Self::P720, AspectRatio::R16x9) => (1280, 720),
            (Self::P720, AspectRatio::R9x16) => (720, 1280),
            (Self::P720, AspectRatio::R4x3) => (1120, 832),
            (Self::P720, AspectRatio::R3x4) => (832, 1120),
            (Self::P720, AspectRatio::R1x1) => (960, 960),
            (Self::P720, AspectRatio::R21x9) => (1472, 640),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorkloadSpec {
    pub resolution: ResolutionPreset,
    pub aspect_ratio: AspectRatio,
    pub fps: f64,
    pub seconds: f64,
    pub text_tokens: u32,
    pub ref_tokens: u32,
    pub steps: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorkloadGeometry {
    pub width: u32,
    pub height: u32,
    pub latent_t: u32,
    pub latent_h: u32,
    pub latent_w: u32,
    pub decoded_frames: u32,
    pub output_frames: u32,
    pub video_tokens: u64,
    pub audio_tokens: u64,
    pub text_tokens: u64,
    pub ref_tokens: u64,
    pub valid_tokens: u64,
    pub padded_tokens: u64,
    pub local_tokens_per_rtx: u64,
}

impl WorkloadSpec {
    pub fn compute_geometry(&self, rtx_count: u8) -> Result<WorkloadGeometry, PlanError> {
        if self.seconds <= 0.0 || !self.seconds.is_finite() {
            return Err(PlanError::InvalidRequest("seconds must be positive finite".into()));
        }
        if self.fps <= 0.0 || !self.fps.is_finite() {
            return Err(PlanError::InvalidRequest("fps must be positive finite".into()));
        }
        if rtx_count == 0 {
            return Err(PlanError::InvalidRequest("rtx_count must be >= 1".into()));
        }
        let (width, height) = self.resolution.dimensions(self.aspect_ratio);
        let latent_h = height / 16;
        let latent_w = width / 16;

        let tail: i64 = if (self.fps - 25.0).abs() < 1e-6 { 1 } else { 0 };
        let snapped = (self.seconds * self.fps).round() as i64;
        let latent_t = if snapped <= 1 + tail {
            1u32
        } else {
            (((snapped - 1 - tail) + 3) / 4 + 1) as u32
        };
        let decoded_frames = 1 + 4 * (latent_t - 1);
        let output_frames = decoded_frames + tail as u32;
        let clip_sec = output_frames as f64 / self.fps;
        let audio_tokens = ((clip_sec * 44_100.0 / 1024.0).ceil() as u64).max(1);
        let video_tokens = (latent_t as u64) * (latent_h as u64) * (latent_w as u64);
        let text_tokens = self.text_tokens as u64;
        let ref_tokens = self.ref_tokens as u64;
        let valid_tokens = video_tokens
            .checked_add(audio_tokens)
            .and_then(|v| v.checked_add(text_tokens))
            .and_then(|v| v.checked_add(ref_tokens))
            .ok_or(PlanError::Overflow("valid_tokens"))?;
        let r = rtx_count as u64;
        let padded_tokens = ((valid_tokens + r - 1) / r) * r;
        let local_tokens_per_rtx = padded_tokens / r;

        Ok(WorkloadGeometry {
            width,
            height,
            latent_t,
            latent_h,
            latent_w,
            decoded_frames,
            output_frames,
            video_tokens,
            audio_tokens,
            text_tokens,
            ref_tokens,
            valid_tokens,
            padded_tokens,
            local_tokens_per_rtx,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveSlice {
    pub wave_idx: u32,
    pub aggregate_rows: u32,
    /// `(row_start, live_rows)` per RTX rank `0..rtx_count`.
    pub per_rtx_rows: [u32; 2],
    pub per_rtx_starts: [u32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveSchedule {
    pub wave_cap: u32,
    pub wave_count: u32,
    pub max_rows_per_wave: u32,
    pub max_rows_per_rtx_wave: u32,
    pub slices: Vec<WaveSlice>,
}

/// Computes `W = ceil(T_valid / B)` waves balanced within 1 row per rank so there is never a
/// tiny tail wave (Astra RFC §5).
pub fn plan_waves(
    valid_tokens: u64,
    rtx_count: u8,
    wave_cap: u32,
) -> Result<WaveSchedule, PlanError> {
    if valid_tokens == 0 || wave_cap == 0 || !(1..=2).contains(&rtx_count) {
        return Err(PlanError::InvalidRequest(format!(
            "invalid plan_waves args: valid={valid_tokens}, rtx={rtx_count}, wave_cap={wave_cap}"
        )));
    }
    let w_u64 = (valid_tokens + wave_cap as u64 - 1) / wave_cap as u64;
    let wave_count = u32::try_from(w_u64).map_err(|_| PlanError::Overflow("wave_count"))?;

    // Partition valid_tokens across rtx_count contiguous ranks (skipping padding rows on rank 1).
    let r = rtx_count as u64;
    let padded_per_rank = (valid_tokens + r - 1) / r;
    let rank_valid: [u64; 2] = if rtx_count == 1 {
        [valid_tokens, 0]
    } else {
        let r0 = valid_tokens.min(padded_per_rank);
        let r1 = valid_tokens.saturating_sub(r0);
        [r0, r1]
    };

    let mut slices = Vec::with_capacity(wave_count as usize);
    let mut starts = [0u32; 2];
    let mut max_rows_per_wave = 0u32;
    let mut max_rows_per_rtx_wave = 0u32;

    for wi in 0..wave_count {
        let mut per_rtx_rows = [0u32; 2];
        let mut per_rtx_starts = [0u32; 2];
        let mut agg = 0u32;
        for rank in 0..(rtx_count as usize) {
            let total_r = rank_valid[rank];
            let base = total_r / (wave_count as u64);
            let rem = total_r % (wave_count as u64);
            let rows = (base + u64::from((wi as u64) < rem)) as u32;
            per_rtx_rows[rank] = rows;
            per_rtx_starts[rank] = starts[rank];
            starts[rank] += rows;
            agg += rows;
            max_rows_per_rtx_wave = max_rows_per_rtx_wave.max(rows);
        }
        max_rows_per_wave = max_rows_per_wave.max(agg);
        slices.push(WaveSlice {
            wave_idx: wi,
            aggregate_rows: agg,
            per_rtx_rows,
            per_rtx_starts,
        });
    }
    debug_assert_eq!(
        slices.iter().map(|s| s.aggregate_rows as u64).sum::<u64>(),
        valid_tokens
    );

    Ok(WaveSchedule {
        wave_cap,
        wave_count,
        max_rows_per_wave,
        max_rows_per_rtx_wave,
        slices,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shard1Mode {
    /// Full Shard 1 (`34.81 GiB`) replicated per RTX (default SP2 baseline, avoids TP2 dense collectives).
    ReplicatedSp2,
    /// Shard-1 BF16 matrices (`33.75 GiB`) TP2-sharded (`16.875 GiB`) + FP32 replicated (`1.056 GiB`) = `17.93 GiB`/RTX.
    Tp2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompanionMode {
    /// Permanent zero-RTX-VRAM residency: pruned `Qwen3.5-27B-FP8` on Spark 0 (`25.23 GiB`), VAEs on Spark 1 (`3.59 GiB`).
    Spark0And1,
    /// VAEs resident on RTX 0 (`3.58 GiB`), pruned `Qwen3.5-27B-FP8` pinned in `raptor` host RAM (`25.23 GiB`).
    Rtx0Staged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadsRtxPolicy {
    /// Automatically selects `4+12` on `2× RTX + 4/6 Sparks` when admitted, else `0+16` (Astra RFC §6).
    Auto,
    /// Explicit total RTX head count (`0`, `4`, `6`, etc.).
    Fixed(u8),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementRequest {
    pub rtx_count: u8,
    pub spark_count: u8,
    pub heads_rtx: HeadsRtxPolicy,
    pub shard1_mode: Shard1Mode,
    pub companion_mode: CompanionMode,
    pub workload: WorkloadSpec,
    pub wave_cap: u32,
    pub rtx_usable_bytes: u64,
    pub spark_usable_bytes: u64,
    pub host_available_bytes: u64,
    /// Omit unused Shard-1 F32 router slices (`0.28180 GiB`) on all-remote (`H_rtx == 0`) RTX ranks.
    pub omit_unused_rtx_routers: bool,
}

impl Default for PlacementRequest {
    fn default() -> Self {
        Self {
            rtx_count: 2,
            spark_count: 6,
            heads_rtx: HeadsRtxPolicy::Auto,
            shard1_mode: Shard1Mode::ReplicatedSp2,
            companion_mode: CompanionMode::Spark0And1,
            workload: WorkloadSpec {
                resolution: ResolutionPreset::P720,
                aspect_ratio: AspectRatio::R16x9,
                fps: 25.0,
                seconds: 10.0,
                text_tokens: 512,
                ref_tokens: 0,
                steps: 16,
            },
            wave_cap: DEFAULT_WAVE_CAP,
            rtx_usable_bytes: DEFAULT_RTX_USABLE_BYTES,
            spark_usable_bytes: DEFAULT_SPARK_USABLE_BYTES,
            host_available_bytes: DEFAULT_HOST_AVAILABLE_BYTES,
            omit_unused_rtx_routers: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrafficEstimate {
    pub roce_bytes_per_dir_per_layer: u64,
    pub roce_bytes_per_dir_per_step: u64,
    pub roce_round_trip_all_steps: u64,
    pub attention_p2p_bytes_per_dir_per_step: u64,
    pub local_moe_p2p_bytes_per_dir_per_step: u64,
    pub roce_cut_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticPlacementPlan {
    pub geometry: WorkloadGeometry,
    pub assignment: HeadAssignment,
    pub waves: WaveSchedule,
    pub shard1_mode: Shard1Mode,
    pub companion_mode: CompanionMode,
    pub rtx_ledgers: Vec<DeviceMemoryLedger>,
    pub spark_ledgers: Vec<DeviceMemoryLedger>,
    pub host_ledger: DeviceMemoryLedger,
    pub traffic: TrafficEstimate,
    /// Structured `[UNQUALIFIED_WORK]` warning strings (also emitted via `cuteafd_core::unqualified_work`).
    pub unqualified_warnings: Vec<String>,
}

fn build_plan_for_heads(
    req: &PlacementRequest,
    geometry: WorkloadGeometry,
    waves: &WaveSchedule,
    heads_rtx: u8,
) -> Result<(HeadAssignment, Vec<DeviceMemoryLedger>, Vec<DeviceMemoryLedger>, DeviceMemoryLedger), PlanError> {
    let assignment = HeadAssignment::heterogeneous(req.rtx_count, heads_rtx, req.spark_count)?;
    let s_loc = geometry.local_tokens_per_rtx;
    let t_valid = geometry.valid_tokens;
    let h_spark = assignment.heads_spark as u64;

    // 1. Build RTX ledgers (exact named owners matching System RFC §4.2, zero "other" bucket).
    let mut rtx_ledgers = Vec::with_capacity(req.rtx_count as usize);
    let shard1_bytes = match req.shard1_mode {
        Shard1Mode::ReplicatedSp2 => {
            if req.omit_unused_rtx_routers && heads_rtx == 0 {
                SHARD1_PAYLOAD_BYTES - ROUTER_ALL_HEADS_ALL_LAYERS_BYTES
            } else {
                SHARD1_PAYLOAD_BYTES
            }
        }
        Shard1Mode::Tp2 => {
            if req.rtx_count < 2 {
                return Err(PlanError::InvalidRequest(
                    "Shard1Mode::Tp2 requires rtx_count == 2".into(),
                ));
            }
            let base = (SHARD1_BF16_BYTES / 2) + SHARD1_F32_BYTES;
            if req.omit_unused_rtx_routers && heads_rtx == 0 {
                base - ROUTER_ALL_HEADS_ALL_LAYERS_BYTES
            } else {
                base
            }
        }
    };

    for r in 0..req.rtx_count {
        let rank = DeviceRank::Rtx(r);
        let local_heads = assignment.rank_heads[&rank].len() as u8;
        let mut ledger = DeviceMemoryLedger::new(format!("rtx{r}"), req.rtx_usable_bytes);
        ledger.charge("cuda_context_and_modules", MemoryCategory::Runtime, (1536) * MIB)?;
        ledger.charge("magi2/weights/shard1", MemoryCategory::Weights, shard1_bytes)?;

        // Activations (with mandatory RMS-factored mHC, M_chunk=8192 mm_layer MLP, and explicit
        // 2-copy residual ping-pong state per Review #5519 / Astra RFC §5):
        // residual_4stream_x2: 2 * [S_loc, 4, 6144] BF16 = 98,304 B/row
        ledger.charge(
            "magi2/act/residual_4stream_x2",
            MemoryCategory::Activations,
            s_loc * 2 * 4 * 6144 * 2,
        )?;
        // branch_io: inp + out + norm = 3 * [S_loc, 6144] BF16 = 36,864 B/row
        ledger.charge(
            "magi2/act/branch_io",
            MemoryCategory::Activations,
            s_loc * 3 * 6144 * 2,
        )?;
        // attn_qkv_and_out: qkv [S_loc, 10240] + attn_out [S_loc, 8192] BF16 = 36,864 B/row
        ledger.charge(
            "magi2/act/attn_qkv_and_out",
            MemoryCategory::Activations,
            s_loc * (10240 + 8192) * 2,
        )?;
        // ulysses_p2p_staging (2x RTX only): [S_loc, 18432] BF16
        if req.rtx_count == 2 {
            ledger.charge(
                "magi2/act/ulysses_p2p_staging",
                MemoryCategory::Transport,
                s_loc * (10240 + 8192) * 2,
            )?;
        }
        // attn_aux: rope [S_loc, 96] F32 + gate [S_loc, 64] F32 + lse [T, H_loc] F32 + mhc_coeff [S_loc, 20] BF16
        let h_q_loc = 64u64 / (req.rtx_count as u64);
        let aux_bytes = s_loc * (96 * 4 + 64 * 4 + 20 * 2) + t_valid * h_q_loc * 4;
        ledger.charge("magi2/act/attn_aux", MemoryCategory::Activations, aux_bytes)?;

        // mlp_moe_union: max(mm_layer chunked gate_up [M_chunk, 32768] BF16 = 512 MiB, wave split/merge/shared/modality)
        let mm_chunk_bytes = DEFAULT_MM_MLP_CHUNK * 32_768 * 2; // 512 MiB
        let wave_buf_bytes =
            (waves.max_rows_per_rtx_wave as u64) * (8192 * 2 + 8192 * 2 + 4096 * 2 + 4096 * 2);
        let union_bytes = mm_chunk_bytes.max(wave_buf_bytes).max(2 * GIB);
        ledger.charge(
            "magi2/act/mlp_moe_union",
            MemoryCategory::Workspace,
            union_bytes,
        )?;

        // Depth-3 RDMA send + receive rings for Spark-owned heads (0 when h_spark == 0):
        let rdma_ring_bytes = if h_spark > 0 {
            let per_slot_one_dir = (waves.max_rows_per_rtx_wave as u64)
                * h_spark
                * M2AF_BF16_HEAD_ROW_BYTES
                + (req.spark_count as u64) * M2AF_FRAMING_BYTES;
            2 * (M2AF_RING_DEPTH as u64) * per_slot_one_dir
        } else {
            0
        };
        ledger.charge(
            "magi2/rdma/wave_rings",
            MemoryCategory::Transport,
            rdma_ring_bytes,
        )?;

        // seq_and_edit_state: video/audio FP32 ODE states + optional StreamEdit clean/mask buffers
        let edit_state_bytes = (geometry.video_tokens * 48 * 4 + geometry.audio_tokens * 64 * 4) * 3;
        ledger.charge(
            "magi2/seq_and_edit_state",
            MemoryCategory::Activations,
            edit_state_bytes,
        )?;

        // Local RTX NVFP4 MoE heads + local scratch & status when local_heads > 0
        // (sized directly from authoritative `abi::required_scratch_bytes(wave_cap, local_heads)`!)
        if local_heads > 0 {
            let local_expert_bytes = (local_heads as u64) * ROUTED_HEAD_ALL_LAYERS_BYTES;
            ledger.charge(
                "magi2/moe/rtx_local_nvfp4_arena",
                MemoryCategory::Experts,
                local_expert_bytes,
            )?;
            let local_scratch = required_scratch_bytes(req.wave_cap, local_heads)
                .map_err(|e| PlanError::InvalidRequest(e.to_string()))?;
            ledger.charge(
                "magi2/moe/rtx_local_scratch",
                MemoryCategory::Workspace,
                local_scratch,
            )?;
            ledger.charge(
                "magi2/moe/device_status",
                MemoryCategory::Workspace,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
        }

        // Optional RTX0-staged companion VAEs
        if r == 0 && req.companion_mode == CompanionMode::Rtx0Staged {
            ledger.charge(
                "magi2/companion/rtx0_vaes",
                MemoryCategory::Companion,
                COMPANION_VAES_WEIGHT_BYTES,
            )?;
        }

        ledger.validate_fits()?;
        rtx_ledgers.push(ledger);
    }

    // 2. Build Spark ledgers
    let mut spark_ledgers = Vec::with_capacity(req.spark_count as usize);
    for s in 0..req.spark_count {
        let rank = DeviceRank::Spark(s);
        let h_owned = assignment.rank_heads[&rank].len() as u8;
        let mut ledger = DeviceMemoryLedger::new(format!("spark{s}"), req.spark_usable_bytes);
        ledger.charge("cuda_context_and_os_floor", MemoryCategory::Runtime, 2 * GIB)?;

        let expert_bytes = (h_owned as u64) * ROUTED_HEAD_ALL_LAYERS_BYTES;
        let router_bytes = (h_owned as u64) * ROUTER_HEAD_ALL_LAYERS_BYTES;
        ledger.charge(
            "magi2/moe/nvfp4_arena",
            MemoryCategory::Experts,
            expert_bytes,
        )?;
        ledger.charge(
            "magi2/moe/router_shard",
            MemoryCategory::Router,
            router_bytes,
        )?;

        if h_owned > 0 {
            let scratch = required_scratch_bytes(req.wave_cap, h_owned)
                .map_err(|e| PlanError::InvalidRequest(e.to_string()))?;
            let per_slot = (u64::from(req.wave_cap))
                .checked_mul(u64::from(h_owned))
                .and_then(|v| v.checked_mul(M2AF_BF16_HEAD_ROW_BYTES))
                .and_then(|v| v.checked_add(u64::from(req.rtx_count) * M2AF_FRAMING_BYTES))
                .ok_or(PlanError::Overflow("spark io_slots"))?;
            let io_slots = 2u64
                .checked_mul(u64::from(M2AF_RING_DEPTH))
                .and_then(|v| v.checked_mul(per_slot))
                .ok_or(PlanError::Overflow("spark io_slots total"))?;
            ledger.charge(
                "magi2/moe/wave_scratch",
                MemoryCategory::Workspace,
                scratch,
            )?;
            ledger.charge(
                "magi2/moe/device_status",
                MemoryCategory::Workspace,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
            ledger.charge(
                "magi2/rdma/io_slots",
                MemoryCategory::Transport,
                io_slots,
            )?;
        }

        // Permanent Spark 0/1 companion residency
        if req.companion_mode == CompanionMode::Spark0And1 {
            if s == 0 {
                ledger.charge(
                    "magi2/companion/qwen35_fp8_l0_61",
                    MemoryCategory::Companion,
                    COMPANION_QWEN35_WEIGHT_BYTES,
                )?;
                ledger.charge(
                    "magi2/companion/qwen35_scratch",
                    MemoryCategory::Workspace,
                    COMPANION_QWEN35_SCRATCH_BYTES,
                )?;
            } else if s == 1 {
                ledger.charge(
                    "magi2/companion/vaes_weights",
                    MemoryCategory::Companion,
                    COMPANION_VAES_WEIGHT_BYTES,
                )?;
                ledger.charge(
                    "magi2/companion/vaes_scratch",
                    MemoryCategory::Workspace,
                    COMPANION_VAES_SCRATCH_BYTES,
                )?;
            }
        }

        ledger.validate_fits()?;
        spark_ledgers.push(ledger);
    }

    // 3. Build host RAM ledger on coordinator (`raptor`)
    let mut host_ledger = DeviceMemoryLedger::new("raptor_host_ram", req.host_available_bytes);
    let rgb_frames_bytes =
        (geometry.output_frames as u64) * (geometry.width as u64) * (geometry.height as u64) * 3;
    host_ledger.charge("magi2/host/process_and_ffmpeg", MemoryCategory::Runtime, 2 * GIB)?;
    host_ledger.charge(
        "magi2/host/decoded_rgb_frames",
        MemoryCategory::Activations,
        rgb_frames_bytes,
    )?;
    if req.companion_mode == CompanionMode::Rtx0Staged {
        host_ledger.charge(
            "magi2/host/qwen35_pinned_staging",
            MemoryCategory::Companion,
            COMPANION_QWEN35_WEIGHT_BYTES,
        )?;
    }
    host_ledger.validate_fits()?;

    Ok((assignment, rtx_ledgers, spark_ledgers, host_ledger))
}

/// Computes a complete static placement plan, fail-closed on insufficient device memory, and
/// emits structured `[UNQUALIFIED_WORK]` warnings via `cuteafd_core::unqualified_work` for any
/// feasible but not-yet-hardware-qualified cell.
pub fn plan_static_placement(req: &PlacementRequest) -> Result<StaticPlacementPlan, PlanError> {
    if !(1..=2).contains(&req.rtx_count) {
        return Err(PlanError::InvalidRequest(format!(
            "rtx_count={} unsupported (expected 1 or 2)",
            req.rtx_count
        )));
    }
    if req.spark_count == 0 && !matches!(req.heads_rtx, HeadsRtxPolicy::Fixed(16)) {
        return Err(PlanError::InvalidRequest(
            "spark_count must be >= 1 unless all 16 heads are placed on RTX".into(),
        ));
    }

    let geometry = req.workload.compute_geometry(req.rtx_count)?;
    let waves = plan_waves(geometry.valid_tokens, req.rtx_count, req.wave_cap)?;

    let (assignment, rtx_ledgers, spark_ledgers, host_ledger) = match req.heads_rtx {
        HeadsRtxPolicy::Fixed(h) => build_plan_for_heads(req, geometry, &waves, h)?,
        HeadsRtxPolicy::Auto => {
            // Per Astra RFC §6: start at h=4 on 2x4 and 2x6 when admitted, h=0 on 1x RTX or 2x8.
            let preferred = if req.rtx_count == 2 && (req.spark_count == 4 || req.spark_count == 6)
            {
                4u8
            } else {
                0u8
            };
            if preferred > 0 {
                match build_plan_for_heads(req, geometry, &waves, preferred) {
                    Ok(res) => res,
                    Err(PlanError::InsufficientMemory { .. }) => {
                        // Graceful degradation to pure AFD 0+16 when 4+12 doesn't fit (e.g. huge R2V).
                        build_plan_for_heads(req, geometry, &waves, 0)?
                    }
                    Err(e) => return Err(e),
                }
            } else {
                build_plan_for_heads(req, geometry, &waves, 0)?
            }
        }
    };

    // Traffic estimates per Astra RFC §5 & §6:
    let t = geometry.valid_tokens;
    let g = assignment.heads_spark as u64;
    let h = assignment.heads_rtx as u64;
    let w = waves.wave_count as u64;
    let r = req.rtx_count as u64;
    let s = req.spark_count as u64;
    let roce_bytes_per_dir_per_layer =
        M2AF_BF16_HEAD_ROW_BYTES * t * g + M2AF_FRAMING_BYTES * w * r * s;
    let roce_bytes_per_dir_per_step = roce_bytes_per_dir_per_layer * NUM_MOE_LAYERS as u64;
    let roce_round_trip_all_steps =
        roce_bytes_per_dir_per_step * 2 * (req.workload.steps as u64);
    let attention_p2p_bytes_per_dir_per_step = if req.rtx_count == 2 {
        9216 * t * (NUM_LAYERS as u64)
    } else {
        0
    };
    let local_moe_p2p_bytes_per_dir_per_step = if req.rtx_count == 2 {
        512 * t * h * (NUM_MOE_LAYERS as u64)
    } else {
        0
    };
    let roce_cut_pct = (h as f64 / NUM_MOE_HEADS as f64) * 100.0;

    let traffic = TrafficEstimate {
        roce_bytes_per_dir_per_layer,
        roce_bytes_per_dir_per_step,
        roce_round_trip_all_steps,
        attention_p2p_bytes_per_dir_per_step,
        local_moe_p2p_bytes_per_dir_per_step,
        roce_cut_pct,
    };

    // Emit structured `[UNQUALIFIED_WORK]` warnings via `cuteafd_core::unqualified_work` for
    // feasible cells that are not yet hardware-qualified (never hard-blocking feasible cells!).
    let mut warnings = Vec::new();
    let cell = format!(
        "{}xRTX+{}xSpark/{}+{}/{:?}/{:?}@{:?}fps/B={}",
        req.rtx_count,
        req.spark_count,
        assignment.heads_rtx,
        assignment.heads_spark,
        req.shard1_mode,
        req.workload.resolution,
        req.workload.fps,
        req.wave_cap
    );
    // All MAGI-2 exp topologies are currently pre-hardware-qualification until Chunk 1/2 GPU runs land;
    // flag non-primary cells explicitly as well.
    let mut push_warn = |area: &'static str, detail: &'static str| {
        let w = UnqualifiedWorkWarning::new(area, "magi2", cell.clone(), detail);
        w.emit();
        warnings.push(w.format());
    };
    push_warn(
        "magi2_hardware_qualification",
        "MAGI-2 exp topology has not yet completed full live-GPU fidelity and memory reconciliation",
    );
    if !matches!(req.spark_count, 4 | 6) {
        push_warn(
            "magi2_spark_topology",
            "Spark worker count outside the 4/6 RoCE cluster target (e.g., 8-Spark plan or custom count)",
        );
    }
    if req.shard1_mode == Shard1Mode::Tp2 {
        push_warn(
            "magi2_shard1_tp2",
            "TP2 Shard-1 dense collectives are unmeasured relative to the default replicated SP2 schedule",
        );
    }
    if req.wave_cap != DEFAULT_WAVE_CAP {
        push_warn(
            "magi2_wave_cap",
            "non-default aggregate wave cap requires hardware roofline verification",
        );
    }

    Ok(StaticPlacementPlan {
        geometry,
        assignment,
        waves,
        shard1_mode: req.shard1_mode,
        companion_mode: req.companion_mode,
        rtx_ledgers,
        spark_ledgers,
        host_ledger,
        traffic,
        unqualified_warnings: warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_geometry_matches_rfc_anchors_verbatim() {
        let w540 = WorkloadSpec {
            resolution: ResolutionPreset::P540,
            aspect_ratio: AspectRatio::R16x9,
            fps: 12.5,
            seconds: 10.0,
            text_tokens: 512,
            ref_tokens: 0,
            steps: 16,
        };
        let g540 = w540.compute_geometry(1).unwrap();
        assert_eq!((g540.width, g540.height), (896, 512));
        assert_eq!((g540.latent_t, g540.latent_h, g540.latent_w), (32, 32, 56));
        assert_eq!((g540.decoded_frames, g540.output_frames), (125, 125));
        assert_eq!(g540.video_tokens, 57_344);
        assert_eq!(g540.audio_tokens, 431);
        assert_eq!(g540.valid_tokens, 58_287);

        let w720_4s = WorkloadSpec {
            resolution: ResolutionPreset::P720,
            aspect_ratio: AspectRatio::R16x9,
            fps: 25.0,
            seconds: 4.0,
            text_tokens: 512,
            ref_tokens: 0,
            steps: 16,
        };
        let g4 = w720_4s.compute_geometry(2).unwrap();
        assert_eq!((g4.latent_t, g4.latent_h, g4.latent_w), (26, 45, 80));
        assert_eq!((g4.decoded_frames, g4.output_frames), (101, 102));
        assert_eq!(g4.video_tokens, 93_600);
        assert_eq!(g4.audio_tokens, 176);
        assert_eq!(g4.valid_tokens, 94_288);

        let w720_10s = WorkloadSpec {
            resolution: ResolutionPreset::P720,
            aspect_ratio: AspectRatio::R16x9,
            fps: 25.0,
            seconds: 10.0,
            text_tokens: 512,
            ref_tokens: 0,
            steps: 16,
        };
        let g10 = w720_10s.compute_geometry(2).unwrap();
        assert_eq!((g10.latent_t, g10.latent_h, g10.latent_w), (63, 45, 80));
        assert_eq!((g10.decoded_frames, g10.output_frames), (249, 250));
        assert_eq!(g10.video_tokens, 226_800);
        assert_eq!(g10.audio_tokens, 431);
        assert_eq!(g10.valid_tokens, 227_743);
    }

    #[test]
    fn waves_balance_within_one_row_per_rank() {
        let sched = plan_waves(227_743, 2, 8192).unwrap();
        assert_eq!(sched.wave_count, 28);
        assert!(sched.max_rows_per_wave <= 8192);
        let min_r0 = sched.slices.iter().map(|s| s.per_rtx_rows[0]).min().unwrap();
        let max_r0 = sched.slices.iter().map(|s| s.per_rtx_rows[0]).max().unwrap();
        assert!(max_r0 - min_r0 <= 1);
        let min_r1 = sched.slices.iter().map(|s| s.per_rtx_rows[1]).min().unwrap();
        let max_r1 = sched.slices.iter().map(|s| s.per_rtx_rows[1]).max().unwrap();
        assert!(max_r1 - min_r1 <= 1);
    }

    #[test]
    fn matrix_1x_2x_rtx_across_4_6_8_sparks_and_0_16_4_12_6_10_and_fail_closed() {
        // 1x RTX + 4/6/8 Sparks (0+16) @ 720p 25fps 10s all fit cleanly
        for sparks in [4u8, 6, 8] {
            let mut req = PlacementRequest::default();
            req.rtx_count = 1;
            req.spark_count = sparks;
            req.heads_rtx = HeadsRtxPolicy::Auto;
            let plan = plan_static_placement(&req).expect("1x RTX 0+16 must fit");
            assert_eq!(plan.assignment.heads_rtx, 0);
            assert_eq!(plan.assignment.heads_spark, 16);
            let used = plan.rtx_ledgers[0].total_bytes().unwrap();
            let rec = plan.rtx_ledgers[0].reconcile(used).unwrap();
            assert_eq!(rec.other_bytes, 0);
            assert!(rec.ok);
        }

        // 2x RTX + 6 Sparks Auto -> selects 4+12 for pure 720p 25fps 10s (even with 2 residual copies
        // + depth-3 wave slots!), and auto-drops to 0+16 when ref_tokens push VRAM past 95.5 GiB!
        let req_2x6 = PlacementRequest::default();
        let plan_2x6 = plan_static_placement(&req_2x6).expect("2x6 4+12 must fit");
        assert_eq!(plan_2x6.assignment.heads_rtx, 4);
        assert_eq!(plan_2x6.assignment.heads_spark, 12);
        assert!(plan_2x6.assignment.is_whole_part_aligned());
        assert!((plan_2x6.traffic.roce_cut_pct - 25.0).abs() < 1e-9);
        assert!(!plan_2x6.unqualified_warnings.is_empty());
        assert!(plan_2x6.unqualified_warnings[0].starts_with("[UNQUALIFIED_WORK] "));
        assert!(plan_2x6.rtx_ledgers[0]
            .owners
            .iter()
            .any(|o| o.name == "magi2/act/residual_4stream_x2"));

        // With 50K ref tokens (R2V peak ~278K tok), 2-residual overhead exceeds 4+12 VRAM -> Auto drops to 0+16!
        let mut req_r2v = PlacementRequest::default();
        req_r2v.workload.ref_tokens = 50_000;
        let plan_r2v = plan_static_placement(&req_r2v).expect("2x6 R2V Auto must degrade to 0+16");
        assert_eq!(plan_r2v.assignment.heads_rtx, 0);
        assert_eq!(plan_r2v.assignment.heads_spark, 16);

        // Host RAM realistic ceiling (113 GiB)
        assert_eq!(plan_2x6.host_ledger.capacity_bytes, 113 * GIB);

        // 2x RTX + 6 Sparks Fixed(6) under ReplicatedSp2 @ 720p 25fps 10s MUST fail closed!
        let mut req_infeasible = PlacementRequest::default();
        req_infeasible.heads_rtx = HeadsRtxPolicy::Fixed(6);
        assert!(matches!(
            plan_static_placement(&req_infeasible),
            Err(PlanError::InsufficientMemory { .. })
        ));

        // 2x RTX + 6 Sparks Fixed(6) under Tp2 @ 720p 25fps 10s fits cleanly!
        let mut req_tp2 = req_infeasible;
        req_tp2.shard1_mode = Shard1Mode::Tp2;
        let plan_tp2 = plan_static_placement(&req_tp2).expect("2x6 6+10 TP2 must fit");
        assert_eq!(plan_tp2.assignment.heads_rtx, 6);
        assert_eq!(plan_tp2.assignment.heads_spark, 10);
        assert!((plan_tp2.traffic.roce_cut_pct - 37.5).abs() < 1e-9);
        assert!(plan_tp2
            .unqualified_warnings
            .iter()
            .any(|w| w.contains("magi2_shard1_tp2")));
    }
}
