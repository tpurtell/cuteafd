//! Spark-first deterministic sidecar placement & exact SM121 physical pricing (`#1290` Track 2).
//!
//! Contracts (locked Tier 2 Design RFC `rfc-1290-track2-spark-sidecar-r2-final.md`):
//! - Exact SM121 physical pricing with ZERO arbitrary margins:
//!   `native_ledger + Sm121Arena(native_ledger) + blas_thread (64.38 MiB) + blas_init (151.32 MiB if rank lacks BLAS) + runtime (including first Lt plan) + exact RPC/queue cap`
//!   plus `SPARK_WORKER_PROCESS_RESIDENT_BYTES` when spawning a new `--sidecar-only` worker.
//! - Deterministic two-step greedy placement (no backtracking):
//!   1. Explicit `spark:<rank>` / `rtx:<idx>` pins first.
//!   2. Remaining sidecars largest-first (`TTS -> LFM3 -> ASR`), where measured
//!      `remaining_free[r] >= need(k, r)` is strictly a yes/no fit predicate (never a sort key),
//!      picking the first eligible rank in fixed deterministic order:
//!      `(!is_idle_spark[r], sidecar_count[r], has_media_encoder[r], r)`.
//! - Policy semantics:
//!   - `SIDECAR_DEVICE=auto`: idle/non-expert Sparks first -> RTX fallback (`VISION=auto`'s exact
//!     RTX rule preserving the full primary KV target, or Track 5 `ElasticVmmPool`).
//!   - `SIDECAR_DEVICE=spark-idle`: require idle/non-expert Spark only (fail closed if none fit).
//!   - `SIDECAR_DEVICE=spark`: require Spark (idle Sparks first, then shared expert Sparks; fail
//!     closed if any enabled sidecar lacks SM121 support or Spark headroom).
//!   - `SIDECAR_DEVICE=rtx`: coordinator RTX only.
//!   - Per-sidecar overrides (`SIDECAR_{ASR,TTS,LFM3}_GPU`): `auto|rtx|rtx:0|rtx:1|spark|spark:<0..7>`.
//!   - Phase A fails closed on explicit `spark*` for `LFM3` (naming Phase B / PR 2c).

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{DriverPageTableModel, SPARK_WORKER_PROCESS_RESIDENT_BYTES};
use cuteafd_ffi::qwen3_asr::{
    build_audio_spec, build_decoder_spec, expected_audio_ledger, expected_decoder_ledger,
    QWEN3_ASR_MAX_SAMPLES,
};
use cuteafd_ffi::tts::{
    required_cpu as required_tts_cpu, TtsLedger, TtsSpec, QWEN3_TTS_WEIGHT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::str::FromStr;

/// Maximum supported physical Spark rank count (`0..=7`).
pub const MAX_SPARK_RANKS: usize = 8;

/// Measured SM121 driver 13020 first-use cuBLAS initialization (1x per `expertd-native` process).
/// Matches `cuteafd-loader-placement/src/placement/planner/serving.rs:178`.
pub const SM121_CUBLAS_INIT_BYTES: u64 = 158_674_944;

/// Measured SM121 driver 13020 first `cuBLASLt` plan initialization (`192.13 MiB`, triggered on
/// first `cublasGemmEx` / Lt heuristic query in `CUDA_MODULE_LOADING=LAZY` mode).
/// Matches `cuteafd-loader-placement/src/placement/planner/serving.rs:178`.
pub const SM121_CUBLASLT_INIT_BYTES: u64 = 201_461_760;

/// Measured SM121 driver 13020 per-thread cuBLAS handle pool (`64.38 MiB`).
/// Matches `cuteafd-loader-placement/src/placement/planner/serving.rs:114`.
pub const SM121_CUBLAS_THREAD_BYTES: u64 = 67_508_224;

/// Measured GB10 SM121 `libcufft` first-use plan initialization (`88.00 MiB`, triggered by
/// `cufftPlan1d` in Qwen3-ASR Slaney mel STFT; measured on `kakapo` CUDA 13.2 job `#36559`).
pub const SM121_CUFFT_INIT_BYTES: u64 = 92_274_688;

/// Measured GB10 SM121 Qwen3-ASR host/driver runtime residency loaded during Interval 1
/// (`194.31 MiB` = `135.00 MiB` 151k-vocab Qwen2 BPE tokenizer + `42.19 MiB` CUDA `/dev/zero`
/// Shmem + `17.12 MiB` kernel `SUnreclaim` slab; measured on `kakapo` jobs `#36553` & `#36559`).
pub const ASR_SPARK_RUNTIME_HOST_BYTES: u64 = 203_751_424;

/// Canonical 300 s 16 kHz mono f32le PCM clip size (`300 * 16_000 * 4 B = 19,200,000 B`).
pub const ASR_CANONICAL_CLIP_MAX_BYTES: u64 = 300 * 16_000 * 4;

/// Exact Spark UMA byte semaphore cap for `Qwen3-ASR`: `1` active + `2` queued clips
/// (`3 * 19,200,000 B = 57,600,000 B` = `54.93 MiB`).
pub const ASR_RPC_BUFFER_BYTES: u64 = 3 * ASR_CANONICAL_CLIP_MAX_BYTES;

/// Exact Spark UMA RPC/queue buffer cap for `Qwen3-TTS`:
/// `16 * 4 KiB` queued requests + `1 * 8 MiB` 24 kHz PCM staging = `8,454,144 B` (`8.06 MiB`).
pub const TTS_RPC_BUFFER_BYTES: u64 = 16 * 4_096 + 8_388_608;

/// Exact Spark UMA RPC/queue buffer cap for `LFM3` (PR 2c):
/// `64 * 64 KiB` queued prompts + `4 MiB` token stream staging = `8,388,608 B` (`8.00 MiB`).
pub const LFM3_RPC_BUFFER_BYTES: u64 = 64 * 65_536 + 4_194_304;

/// Measured GB10 SM121 Qwen3-TTS host/driver runtime residency loaded during Interval 1
/// (151k-vocab Qwen2 BPE tokenizer + CUDA `/dev/zero` Shmem + kernel `SUnreclaim` slab;
/// verified on live `cassowary` GB10 SM121 `--sidecar-only` `#36911`: observed Interval-1
/// UMA drop `3,507,339,264 B` vs `3,519,170,352 B` planned post-context / `3,510,716,208 B`
/// pre-RPC (`-3.22 MiB` residual, `other_bytes == 0`)).
pub const TTS_SPARK_RUNTIME_HOST_BYTES: u64 = 203_751_424;

/// Exact 256 B-aligned cuFFT workspace floor for offline Qwen3-ASR ledger sizing.
/// Measured `cufftEstimateMany` -> `align256(0.max(256)) == 256 B` identically on both
/// SM120 RTX (`asr1292-p2-r2-live-tp2`, `asr1292-p2-r3-live-glmf`) and SM121 GB10
/// (`kakapo` `#36601`, `emu` `#36753`), yielding exact `2,604,170,240 B` at `pool_tokens=8192`.
pub const ASR_OFFLINE_FFT_WORKSPACE_BYTES: u64 = 256;

/// Exact measured native CUDA ledger for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (PR 1 eager,
/// `2,268,872,960` weights + `474,284,032` KV + `102,811,648` workspace incl. 4 MiB cuBLAS = `2,845,968,640 B`).
pub const TTS_NATIVE_LEDGER_BYTES: u64 = 2_845_968_640;

/// Exact measured native CUDA ledger for `LFM3-1.7B-NVFP4` (`131K` FP8 KV, `2.792 GiB`).
pub const LFM3_NATIVE_LEDGER_BYTES: u64 = 2_997_886_976;

/// Sidecar port offset from `EXPERT_PORT` on generic families (`EXPERT_PORT + 3`).
pub const GENERIC_SIDECAR_PORT_OFFSET: u16 = 3;

/// Sidecar port offset from `EXPERT_PORT` on DeepSeek V4.1 (`EXPERT_PORT + 103`).
pub const V41_SIDECAR_PORT_OFFSET: u16 = 103;

/// Sidecar model family managed by the Spark-first placement solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    Tts,
    Lfm3,
    Asr,
}

impl SidecarKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Asr => "qwen3-asr",
            Self::Tts => "qwen3-tts",
            Self::Lfm3 => "lfm3",
        }
    }

    pub const fn env_gpu_key(self) -> &'static str {
        match self {
            Self::Asr => "SIDECAR_ASR_GPU",
            Self::Tts => "SIDECAR_TTS_GPU",
            Self::Lfm3 => "SIDECAR_LFM3_GPU",
        }
    }

    /// Fixed largest-first placement order (`TTS -> LFM3 -> ASR`, RFC §3.2).
    pub const fn greedy_order(self) -> u8 {
        match self {
            Self::Tts => 0,
            Self::Lfm3 => 1,
            Self::Asr => 2,
        }
    }

    /// Whether this sidecar has SM121 Spark execution support in Phase A (PR 2a/2b).
    /// `LFM3` SM121 AOT export lands in Phase B (PR 2c).
    pub const fn supports_sm121_spark(self) -> bool {
        match self {
            Self::Asr | Self::Tts => true,
            Self::Lfm3 => false,
        }
    }

    /// Whether this sidecar uses cuBLAS on SM121 (`ASR` and `TTS` do; `LFM3` uses pure CuTe/b12x).
    pub const fn uses_sm121_blas(self) -> bool {
        match self {
            Self::Asr | Self::Tts => true,
            Self::Lfm3 => false,
        }
    }

    /// Exact named UMA RPC/queue buffer cap (`sidecar/<kind>/rpc-buffers`, RFC §2.2).
    pub const fn rpc_buffer_bytes(self) -> u64 {
        match self {
            Self::Asr => ASR_RPC_BUFFER_BYTES,
            Self::Tts => TTS_RPC_BUFFER_BYTES,
            Self::Lfm3 => LFM3_RPC_BUFFER_BYTES,
        }
    }
}

/// Global `SIDECAR_DEVICE` policy (`auto|rtx|spark|spark-idle`, default `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SidecarDevicePolicy {
    #[default]
    Auto,
    Rtx,
    Spark,
    SparkIdle,
}

impl SidecarDevicePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rtx => "rtx",
            Self::Spark => "spark",
            Self::SparkIdle => "spark-idle",
        }
    }
}

impl FromStr for SidecarDevicePolicy {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim() {
            "" | "auto" => Ok(Self::Auto),
            "rtx" => Ok(Self::Rtx),
            "spark" => Ok(Self::Spark),
            "spark-idle" => Ok(Self::SparkIdle),
            other => bail!(
                "SIDECAR_DEVICE={other:?} is invalid; expected auto, rtx, spark, or spark-idle"
            ),
        }
    }
}

/// Per-sidecar `SIDECAR_{ASR,TTS,LFM3}_GPU` placement override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SidecarGpuOverride {
    #[default]
    Auto,
    Rtx(Option<usize>),
    Spark(Option<usize>),
}

impl SidecarGpuOverride {
    pub fn parse_for(kind: SidecarKind, value: &str) -> Result<Self> {
        let key = kind.env_gpu_key();
        let trimmed = value.trim();
        let parsed = match trimmed {
            "" | "auto" => Self::Auto,
            "rtx" => Self::Rtx(None),
            "spark" => Self::Spark(None),
            other => {
                let (prefix, suffix) = other.split_once(':').with_context(|| {
                    format!(
                        "{key}={other:?} is invalid; expected auto, rtx, rtx:0, rtx:1, spark, or spark:<0..7>"
                    )
                })?;
                let index: usize = suffix.parse().with_context(|| {
                    format!("{key}={other:?} has invalid device/rank index {suffix:?}")
                })?;
                match prefix {
                    "rtx" => {
                        ensure!(
                            index <= 1,
                            "{key}={other:?} is invalid; RTX device index must be 0 or 1"
                        );
                        Self::Rtx(Some(index))
                    }
                    "spark" => {
                        ensure!(
                            index < 8,
                            "{key}={other:?} is invalid; Spark rank must be in 0..=7"
                        );
                        Self::Spark(Some(index))
                    }
                    _ => bail!(
                        "{key}={other:?} is invalid; expected auto, rtx, rtx:0, rtx:1, spark, or spark:<0..7>"
                    ),
                }
            }
        };
        if matches!(parsed, Self::Spark(_)) && !kind.supports_sm121_spark() {
            bail!(
                "{key}={trimmed} is unsupported: {} has no SM121 Spark kernels yet (Phase B / PR 2c); use auto, rtx, rtx:0 or rtx:1",
                kind.label()
            );
        }
        Ok(parsed)
    }
}

/// Exact native CUDA ledger bytes for `Qwen/Qwen3-ASR-0.6B` with tied BF16 weights
/// (`pool_tokens` multiple of 64 in `4096..=65536`).
pub fn qwen3_asr_native_ledger_bytes(pool_tokens: u32) -> Result<u64> {
    ensure!(
        (4_096..=65_536).contains(&pool_tokens) && pool_tokens % 64 == 0,
        "SIDECAR_ASR_POOL_TOKENS must be a multiple of 64 in 4096..=65536 (got {pool_tokens})"
    );
    let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
    let dec_spec = build_decoder_spec(pool_tokens, true, 1e-6, 1e6);
    let audio_ledger = expected_audio_ledger(&audio_spec, ASR_OFFLINE_FFT_WORKSPACE_BYTES);
    let dec_ledger = expected_decoder_ledger(&dec_spec);
    let audio_total = audio_ledger
        .total_bytes()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let dec_total = dec_ledger
        .total_bytes()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    audio_total
        .checked_add(dec_total)
        .context("Qwen3-ASR native ledger byte overflow")
}

/// Exact native CUDA ledger for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` derived directly
/// from `cuteafd_ffi::tts::required_cpu` (single Rust source of truth for RTX and Spark).
pub fn qwen3_tts_native_ledger() -> Result<TtsLedger> {
    let spec = TtsSpec {
        weight_bytes: QWEN3_TTS_WEIGHT_BYTES,
        ..TtsSpec::default()
    };
    required_tts_cpu(&spec).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Exact native CUDA ledger total bytes for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`.
pub fn qwen3_tts_native_ledger_bytes() -> Result<u64> {
    qwen3_tts_native_ledger()?
        .total_bytes()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Exact SM121 physical memory breakdown for placing one sidecar on a Spark rank (RFC §2.2).
/// Every byte belongs to a named, measured owner; zero arbitrary safety margins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkSidecarPrice {
    pub native_ledger_bytes: u64,
    pub page_table_bytes: u64,
    pub blas_thread_bytes: u64,
    pub blas_init_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub rpc_buffer_bytes: u64,
    pub process_resident_bytes: u64,
    pub total_bytes: u64,
}

impl SparkSidecarPrice {
    pub fn total_blas_bytes(self) -> u64 {
        self.blas_thread_bytes.saturating_add(self.blas_init_bytes)
    }

    /// Total sidecar bytes excluding worker process resident overhead (used for
    /// `SidecarPreweightOwner.planned_total_bytes` on Interval 1 `pre_media -> post_media`,
    /// where the worker process is already resident before `pre_media` is sampled).
    pub fn post_context_bytes(self) -> u64 {
        self.total_bytes.saturating_sub(self.process_resident_bytes)
    }
}

/// Library initialization already charged to this worker process. Primary media
/// can reserve GEMM alone. Both audio sidecars also reserve the first Lt plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkBlas {
    Cold,
    Gemm,
    GemmAndLt,
}

/// Compute the incremental SM121 physical cost on this Spark worker.
pub fn price_spark_sidecar(
    kind: SidecarKind,
    native_ledger_bytes: u64,
    rank_has_existing_worker: bool,
    blas: SparkBlas,
) -> Result<SparkSidecarPrice> {
    ensure!(
        native_ledger_bytes > 0,
        "sidecar {} requires positive native_ledger_bytes",
        kind.label()
    );
    let page_table_bytes = DriverPageTableModel::Sm121Arena.bytes(native_ledger_bytes);
    let blas_thread_bytes = if kind.uses_sm121_blas() {
        SM121_CUBLAS_THREAD_BYTES
    } else {
        0
    };
    let blas_init_bytes = if kind.uses_sm121_blas() && blas == SparkBlas::Cold {
        SM121_CUBLAS_INIT_BYTES
    } else {
        0
    };
    let lt_init = if blas == SparkBlas::GemmAndLt { 0 } else { SM121_CUBLASLT_INIT_BYTES };
    let runtime_overhead_bytes = match kind {
        SidecarKind::Asr => lt_init
            .saturating_add(SM121_CUFFT_INIT_BYTES)
            .saturating_add(ASR_SPARK_RUNTIME_HOST_BYTES),
        SidecarKind::Tts => lt_init.saturating_add(TTS_SPARK_RUNTIME_HOST_BYTES),
        SidecarKind::Lfm3 => 0,
    };
    let rpc_buffer_bytes = kind.rpc_buffer_bytes();
    let process_resident_bytes = if rank_has_existing_worker {
        0
    } else {
        SPARK_WORKER_PROCESS_RESIDENT_BYTES
    };
    let total_bytes = native_ledger_bytes
        .checked_add(page_table_bytes)
        .and_then(|v| v.checked_add(blas_thread_bytes))
        .and_then(|v| v.checked_add(blas_init_bytes))
        .and_then(|v| v.checked_add(runtime_overhead_bytes))
        .and_then(|v| v.checked_add(rpc_buffer_bytes))
        .and_then(|v| v.checked_add(process_resident_bytes))
        .with_context(|| format!("SM121 physical price overflow for sidecar {}", kind.label()))?;
    Ok(SparkSidecarPrice {
        native_ledger_bytes,
        page_table_bytes,
        blas_thread_bytes,
        blas_init_bytes,
        runtime_overhead_bytes,
        rpc_buffer_bytes,
        process_resident_bytes,
        total_bytes,
    })
}

/// One enabled sidecar to be placed by [`solve_sidecar_placement`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarRequest {
    pub kind: SidecarKind,
    pub model_id: String,
    pub snapshot: String,
    pub gpu_override: SidecarGpuOverride,
    pub pool_tokens: u64,
    pub max_new_tokens: usize,
    pub native_ledger_bytes: u64,
}

impl SidecarRequest {
    pub fn asr(
        model_id: impl Into<String>,
        snapshot: impl Into<String>,
        gpu_override: SidecarGpuOverride,
        pool_tokens: u32,
        max_new_tokens: usize,
    ) -> Result<Self> {
        let native_ledger_bytes = qwen3_asr_native_ledger_bytes(pool_tokens)?;
        Ok(Self {
            kind: SidecarKind::Asr,
            model_id: model_id.into(),
            snapshot: snapshot.into(),
            gpu_override,
            pool_tokens: u64::from(pool_tokens),
            max_new_tokens,
            native_ledger_bytes,
        })
    }

    pub fn tts(
        model_id: impl Into<String>,
        snapshot: impl Into<String>,
        gpu_override: SidecarGpuOverride,
    ) -> Self {
        Self {
            kind: SidecarKind::Tts,
            model_id: model_id.into(),
            snapshot: snapshot.into(),
            gpu_override,
            pool_tokens: 0,
            max_new_tokens: 0,
            native_ledger_bytes: TTS_NATIVE_LEDGER_BYTES,
        }
    }

    pub fn lfm3(
        model_id: impl Into<String>,
        snapshot: impl Into<String>,
        gpu_override: SidecarGpuOverride,
        pool_tokens: u64,
        native_ledger_bytes: u64,
    ) -> Self {
        Self {
            kind: SidecarKind::Lfm3,
            model_id: model_id.into(),
            snapshot: snapshot.into(),
            gpu_override,
            pool_tokens,
            max_new_tokens: 0,
            native_ledger_bytes,
        }
    }
}

/// Per-Spark hardware budget after higher-priority owners (experts, attic, RDMA rings,
/// bundled `VISION=auto`/`AUDIO=auto`, and required `ENGRAM`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarSparkBudget {
    pub rank: usize,
    pub host: String,
    /// `true` when this Spark hosts neither routed experts nor Engram tables.
    pub is_idle_spark: bool,
    /// `true` when `expertd-native` is already booting on this rank (experts, engram,
    /// vision/audio encoder, or drafter), avoiding a second worker process RSS charge.
    pub has_existing_worker: bool,
    /// `true` when this rank already hosts a bundled vision or audio encoder.
    pub has_media_encoder: bool,
    /// `true` when this rank's existing `expertd-native` process already initializes cuBLAS.
    pub has_blas: bool,
    /// Measured remaining allocatable memory (strictly a yes/no fit predicate, NEVER a sort key).
    pub remaining_free_bytes: u64,
}

/// Per-RTX coordinator budget after fixed primary owners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarRtxBudget {
    pub device: usize,
    /// Measured free VRAM after fixed primary owners (weights, workspace, reserves).
    pub free_bytes: u64,
    /// Full primary KV target that must remain intact under `VISION=auto`'s exact RTX rule.
    pub kv_target_bytes: u64,
    /// Whether Track 5 `ElasticVmmPool` is active & eligible on this device.
    pub elastic_vmm_eligible: bool,
    /// Available headroom inside `ElasticVmmPool` when `elastic_vmm_eligible == true`.
    pub elastic_vmm_headroom_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SidecarPlacementHardware {
    pub sparks: Vec<SidecarSparkBudget>,
    pub rtx: Vec<SidecarRtxBudget>,
    /// Base `EXPERT_PORT` used to derive `sidecar_port = expert_port + offset`.
    pub sidecar_port: u16,
}

/// Planned SM121 Spark sidecar role attached to [`super::deployment::SparkRankRoles`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkSidecarRole {
    pub kind: SidecarKind,
    pub model_id: String,
    pub snapshot: String,
    pub rank: usize,
    pub port: u16,
    pub pool_tokens: u64,
    pub max_new_tokens: usize,
    pub native_ledger_bytes: u64,
    pub page_table_bytes: u64,
    pub blas_thread_bytes: u64,
    pub blas_init_bytes: u64,
    pub rpc_buffer_bytes: u64,
    pub process_resident_bytes: u64,
    pub total_admitted_bytes: u64,
    /// `true` when this rank has `experts == false && engram == false` and boots `--sidecar-only`.
    pub sidecar_only: bool,
    /// `true` when this rank is truly dedicated (`experts=0, engram=0, encoder=0, audio=0, drafter=0`).
    pub truly_dedicated: bool,
}

impl SparkSidecarRole {
    pub fn total_blas_bytes(&self) -> u64 {
        self.blas_thread_bytes.saturating_add(self.blas_init_bytes)
    }

    pub fn post_context_admitted_bytes(&self) -> u64 {
        self.total_admitted_bytes
            .saturating_sub(self.process_resident_bytes)
    }
}

/// Resolved placement home for one sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SidecarLocation {
    Rtx {
        device: usize,
        elastic_vmm: bool,
    },
    Spark {
        rank: usize,
        idle_spark: bool,
        sidecar_only: bool,
        truly_dedicated: bool,
    },
}

/// Structured placement record logged at startup and exposed under `/v1/stats["sidecars"]` (§3.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarPlacementEntry {
    pub sidecar: SidecarKind,
    pub model_id: String,
    pub placement: SidecarLocation,
    pub rank_or_device: String,
    pub reason: String,
    pub bytes: u64,
    pub native_ledger_bytes: u64,
    pub blas_bytes: u64,
    pub page_table_bytes: u64,
    pub rpc_buffer_bytes: u64,
    pub process_resident_bytes: u64,
    pub primary_kv_delta_bytes: u64,
}

/// Complete deterministic sidecar placement plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarPlan {
    pub policy: SidecarDevicePolicy,
    pub entries: Vec<SidecarPlacementEntry>,
    pub spark_roles: Vec<SparkSidecarRole>,
    /// Per-physical-rank Spark deduction bytes (indexed `0..=max_rank`, `0` for non-sidecar ranks)
    /// for centralized `spark_memory::install_sidecar_deductions`.
    pub per_rank_deduction_bytes: Vec<u64>,
    /// Deterministic 64-lowercase-hex SHA-256 binding `CAFDSC03` auth + `HEALTH`/`PROBE`.
    pub sidecar_plan_hash: String,
}

impl SidecarPlan {
    pub fn spark_ranks(&self) -> Vec<usize> {
        let mut ranks: Vec<usize> = self.spark_roles.iter().map(|r| r.rank).collect();
        ranks.sort_unstable();
        ranks.dedup();
        ranks
    }

    pub fn roles_for_rank(&self, rank: usize) -> Vec<SparkSidecarRole> {
        self.spark_roles
            .iter()
            .filter(|r| r.rank == rank)
            .cloned()
            .collect()
    }
}

/// Canonical 64-lowercase-hex SHA-256 over the sorted Spark sidecar roles.
/// Empty when no sidecars are placed on Spark ranks.
pub fn compute_sidecar_plan_hash(roles: &[SparkSidecarRole]) -> String {
    if roles.is_empty() {
        return String::new();
    }
    let mut sorted = roles.to_vec();
    sorted.sort_by_key(|r| (r.rank, r.kind.greedy_order(), r.port));
    let mut hasher = Sha256::new();
    hasher.update(b"cuteafd-sidecar-plan-v1\n");
    for r in &sorted {
        hasher.update(
            format!(
                "{}|{}|rank={}|port={}|pool={}|max_new={}|native={}|total={}\n",
                r.kind.label(),
                r.model_id,
                r.rank,
                r.port,
                r.pool_tokens,
                r.max_new_tokens,
                r.native_ledger_bytes,
                r.total_admitted_bytes,
            )
            .as_bytes(),
        );
    }
    format!("{:x}", hasher.finalize())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectiveTarget {
    /// `auto`: idle Sparks first (if SM121 supported), else RTX fallback.
    AutoIdleSparkOrRtx,
    /// `spark-idle`: require idle/non-expert Spark only; fail closed otherwise.
    RequireIdleSpark,
    /// `spark`: require Spark (idle Sparks first, then shared expert Sparks); fail closed otherwise.
    RequireAnySpark,
    /// `spark:<rank>`: explicitly pinned Spark rank; fail closed otherwise.
    PinSpark(usize),
    /// `rtx`: coordinator RTX only.
    RequireAnyRtx,
    /// `rtx:<idx>`: explicitly pinned RTX logical GPU; fail closed otherwise.
    PinRtx(usize),
}

fn resolve_effective_target(
    kind: SidecarKind,
    policy: SidecarDevicePolicy,
    gpu_override: SidecarGpuOverride,
) -> Result<EffectiveTarget> {
    let target = match gpu_override {
        SidecarGpuOverride::Spark(Some(rank)) => EffectiveTarget::PinSpark(rank),
        SidecarGpuOverride::Spark(None) => EffectiveTarget::RequireAnySpark,
        SidecarGpuOverride::Rtx(Some(dev)) => EffectiveTarget::PinRtx(dev),
        SidecarGpuOverride::Rtx(None) => EffectiveTarget::RequireAnyRtx,
        SidecarGpuOverride::Auto => match policy {
            SidecarDevicePolicy::Auto => EffectiveTarget::AutoIdleSparkOrRtx,
            SidecarDevicePolicy::SparkIdle => EffectiveTarget::RequireIdleSpark,
            SidecarDevicePolicy::Spark => EffectiveTarget::RequireAnySpark,
            SidecarDevicePolicy::Rtx => EffectiveTarget::RequireAnyRtx,
        },
    };
    if matches!(
        target,
        EffectiveTarget::PinSpark(_)
            | EffectiveTarget::RequireAnySpark
            | EffectiveTarget::RequireIdleSpark
    ) && !kind.supports_sm121_spark()
    {
        bail!(
            "{} cannot be placed on Spark under SIDECAR_DEVICE={} / {}={:?}: {} has no SM121 Spark kernels yet (Phase B / PR 2c); use rtx or auto",
            kind.label(),
            policy.as_str(),
            kind.env_gpu_key(),
            gpu_override,
            kind.label(),
        );
    }
    Ok(target)
}

#[derive(Debug, Clone)]
struct MutableSparkState {
    budget: SidecarSparkBudget,
    sidecar_count: usize,
    has_worker_now: bool,
    blas: SparkBlas,
    remaining_free: u64,
}

#[derive(Debug, Clone)]
struct MutableRtxState {
    budget: SidecarRtxBudget,
    remaining_free: u64,
}

/// Deterministic two-step greedy placement solver for enabled sidecars (RFC §3.2).
///
/// 1. Explicit `spark:<rank>` and `rtx:<idx>` pins first.
/// 2. Remaining sidecars largest-first (`TTS -> LFM3 -> ASR`).
///    On Spark, measured `remaining_free[r] >= need(k, r)` is strictly a yes/no fit test,
///    picking the first eligible rank in fixed deterministic order:
///    `(!is_idle_spark[r], sidecar_count[r], has_media_encoder[r], r)`.
///    On `auto` RTX fallback, preserves the full primary KV target (`VISION=auto` rule)
///    or uses Track 5 `ElasticVmmPool`, falling back only the individual sidecar `k`.
pub fn solve_sidecar_placement(
    policy: SidecarDevicePolicy,
    requests: &[SidecarRequest],
    hardware: &SidecarPlacementHardware,
) -> Result<SidecarPlan> {
    if requests.is_empty() {
        return Ok(SidecarPlan {
            policy,
            entries: Vec::new(),
            spark_roles: Vec::new(),
            per_rank_deduction_bytes: Vec::new(),
            sidecar_plan_hash: String::new(),
        });
    }

    // Reject duplicate sidecar kinds.
    let mut seen_kinds = std::collections::BTreeSet::new();
    for req in requests {
        ensure!(
            seen_kinds.insert(req.kind),
            "duplicate sidecar placement request for {}",
            req.kind.label()
        );
    }

    // Resolve and validate effective targets for every request before modifying state.
    let mut resolved: Vec<(&SidecarRequest, EffectiveTarget)> = requests
        .iter()
        .map(|req| Ok((req, resolve_effective_target(req.kind, policy, req.gpu_override)?)))
        .collect::<Result<Vec<_>>>()?;

    let mut sparks: Vec<MutableSparkState> = Vec::with_capacity(hardware.sparks.len());
    for b in &hardware.sparks {
        ensure!(
            b.rank < MAX_SPARK_RANKS,
            "Spark rank {} in sidecar hardware inventory is out of range (expected 0..={})",
            b.rank,
            MAX_SPARK_RANKS - 1
        );
        sparks.push(MutableSparkState {
            budget: b.clone(),
            sidecar_count: 0,
            has_worker_now: b.has_existing_worker,
            blas: if b.has_blas { SparkBlas::Gemm } else { SparkBlas::Cold },
            remaining_free: b.remaining_free_bytes,
        });
    }
    sparks.sort_by_key(|s| s.budget.rank);
    for pair in sparks.windows(2) {
        ensure!(
            pair[0].budget.rank != pair[1].budget.rank,
            "duplicate Spark rank {} in sidecar hardware inventory",
            pair[0].budget.rank
        );
    }

    let mut rtxs: Vec<MutableRtxState> = hardware
        .rtx
        .iter()
        .cloned()
        .map(|b| {
            let remaining_free = b.free_bytes;
            MutableRtxState {
                budget: b,
                remaining_free,
            }
        })
        .collect();
    rtxs.sort_by_key(|g| g.budget.device);

    // Step 1: explicit pins first (deterministic order TTS -> LFM3 -> ASR);
    // Step 2: remaining unpinned sidecars largest-first (TTS -> LFM3 -> ASR).
    resolved.sort_by_key(|(req, target)| {
        let is_unpinned = !matches!(
            target,
            EffectiveTarget::PinSpark(_) | EffectiveTarget::PinRtx(_)
        );
        (is_unpinned, req.kind.greedy_order())
    });

    let mut entries = Vec::with_capacity(resolved.len());
    let mut spark_roles = Vec::new();
    let port = if hardware.sidecar_port == 0 {
        9100 + GENERIC_SIDECAR_PORT_OFFSET
    } else {
        hardware.sidecar_port
    };

    let commit_spark = |req: &SidecarRequest,
                        state: &mut MutableSparkState,
                        price: SparkSidecarPrice,
                        reason: String,
                        entries: &mut Vec<SidecarPlacementEntry>,
                        spark_roles: &mut Vec<SparkSidecarRole>| {
        let rank = state.budget.rank;
        let idle_spark = state.budget.is_idle_spark;
        let sidecar_only = idle_spark;
        let truly_dedicated = idle_spark && !state.budget.has_media_encoder && !state.budget.has_existing_worker;
        state.remaining_free -= price.total_bytes;
        state.sidecar_count += 1;
        state.has_worker_now = true;
        if req.kind.uses_sm121_blas() {
            state.blas = SparkBlas::GemmAndLt;
        }
        spark_roles.push(SparkSidecarRole {
            kind: req.kind,
            model_id: req.model_id.clone(),
            snapshot: req.snapshot.clone(),
            rank,
            port,
            pool_tokens: req.pool_tokens,
            max_new_tokens: req.max_new_tokens,
            native_ledger_bytes: price.native_ledger_bytes,
            page_table_bytes: price.page_table_bytes,
            blas_thread_bytes: price.blas_thread_bytes,
            blas_init_bytes: price.blas_init_bytes,
            rpc_buffer_bytes: price.rpc_buffer_bytes,
            process_resident_bytes: price.process_resident_bytes,
            total_admitted_bytes: price.total_bytes,
            sidecar_only,
            truly_dedicated,
        });
        entries.push(SidecarPlacementEntry {
            sidecar: req.kind,
            model_id: req.model_id.clone(),
            placement: SidecarLocation::Spark {
                rank,
                idle_spark,
                sidecar_only,
                truly_dedicated,
            },
            rank_or_device: format!("spark{rank}"),
            reason,
            bytes: price.total_bytes,
            native_ledger_bytes: price.native_ledger_bytes,
            blas_bytes: price.total_blas_bytes(),
            page_table_bytes: price.page_table_bytes,
            rpc_buffer_bytes: price.rpc_buffer_bytes,
            process_resident_bytes: price.process_resident_bytes,
            primary_kv_delta_bytes: 0,
        });
    };

    let try_place_rtx = |req: &SidecarRequest,
                         pinned: Option<usize>,
                         rtxs: &mut [MutableRtxState],
                         reason_prefix: &str,
                         entries: &mut Vec<SidecarPlacementEntry>|
     -> Result<()> {
        let needed = req.native_ledger_bytes;
        if let Some(dev) = pinned {
            let rtx_count = rtxs.len();
            let gpu = rtxs
                .iter_mut()
                .find(|g| g.budget.device == dev)
                .with_context(|| {
                    format!(
                        "{} requested pinned rtx:{dev}, but only {rtx_count} coordinator RTX GPU(s) are available",
                        req.kind.label(),
                    )
                })?;
            // Multiple elastic sidecars (`LFM3` + `ASR` + `TTS`) share the same lendable
            // `ElasticVmmPool` headroom (0 B physical VRAM while `Cold`, LRU time-sharing
            // when total slots exceed headroom), so admission checks `headroom >= needed`
            // without deducting `needed` from `remaining_free` or blocking coexisting slots.
            if gpu.budget.elastic_vmm_eligible && gpu.budget.elastic_vmm_headroom_bytes >= needed {
                entries.push(SidecarPlacementEntry {
                    sidecar: req.kind,
                    model_id: req.model_id.clone(),
                    placement: SidecarLocation::Rtx {
                        device: dev,
                        elastic_vmm: true,
                    },
                    rank_or_device: format!("rtx:{dev}"),
                    reason: format!("{reason_prefix}: ElasticVmmPool on pinned rtx:{dev}"),
                    bytes: needed,
                    native_ledger_bytes: needed,
                    blas_bytes: 0,
                    page_table_bytes: 0,
                    rpc_buffer_bytes: 0,
                    process_resident_bytes: 0,
                    primary_kv_delta_bytes: 0,
                });
                return Ok(());
            }
            let min_required = needed
                .checked_add(gpu.budget.kv_target_bytes)
                .context("RTX KV target + sidecar byte overflow")?;
            if gpu.remaining_free < min_required {
                let shortfall = min_required - gpu.remaining_free;
                bail!(
                    "{} cannot fit on pinned rtx:{dev} while preserving primary KV target ({} B): need {} B, free {} B, shortfall {} B",
                    req.kind.label(),
                    gpu.budget.kv_target_bytes,
                    min_required,
                    gpu.remaining_free,
                    shortfall
                );
            }
            gpu.remaining_free -= needed;
            entries.push(SidecarPlacementEntry {
                sidecar: req.kind,
                model_id: req.model_id.clone(),
                placement: SidecarLocation::Rtx {
                    device: dev,
                    elastic_vmm: false,
                },
                rank_or_device: format!("rtx:{dev}"),
                reason: format!(
                    "{reason_prefix}: pinned rtx:{dev} with full primary KV target preserved"
                ),
                bytes: needed,
                native_ledger_bytes: needed,
                blas_bytes: 0,
                page_table_bytes: 0,
                rpc_buffer_bytes: 0,
                process_resident_bytes: 0,
                primary_kv_delta_bytes: 0,
            });
            return Ok(());
        }

        // Unpinned RTX selection: prefer Track 5 ElasticVmmPool if eligible (shared lendable
        // pool: requires `headroom >= needed` without deducting across time-shared slots), else
        // `VISION=auto`'s exact RTX rule (full primary KV target holds, picking the
        // device with largest remaining headroom above `kv_target_bytes`, device index tie-break).
        if let Some(idx) = rtxs
            .iter()
            .position(|g| g.budget.elastic_vmm_eligible && g.budget.elastic_vmm_headroom_bytes >= needed)
        {
            let dev = rtxs[idx].budget.device;
            entries.push(SidecarPlacementEntry {
                sidecar: req.kind,
                model_id: req.model_id.clone(),
                placement: SidecarLocation::Rtx {
                    device: dev,
                    elastic_vmm: true,
                },
                rank_or_device: format!("rtx:{dev}"),
                reason: format!("{reason_prefix}: ElasticVmmPool on rtx:{dev}"),
                bytes: needed,
                native_ledger_bytes: needed,
                blas_bytes: 0,
                page_table_bytes: 0,
                rpc_buffer_bytes: 0,
                process_resident_bytes: 0,
                primary_kv_delta_bytes: 0,
            });
            return Ok(());
        }

        let best = rtxs
            .iter()
            .enumerate()
            .filter_map(|(idx, g)| {
                let min_required = needed.checked_add(g.budget.kv_target_bytes)?;
                let slack = g.remaining_free.checked_sub(min_required)?;
                Some((idx, slack, g.budget.device))
            })
            .min_by_key(|&(_, slack, dev)| (std::cmp::Reverse(slack), dev));

        if let Some((idx, _, dev)) = best {
            rtxs[idx].remaining_free -= needed;
            entries.push(SidecarPlacementEntry {
                sidecar: req.kind,
                model_id: req.model_id.clone(),
                placement: SidecarLocation::Rtx {
                    device: dev,
                    elastic_vmm: false,
                },
                rank_or_device: format!("rtx:{dev}"),
                reason: format!(
                    "{reason_prefix}: rtx:{dev} with full primary KV target preserved"
                ),
                bytes: needed,
                native_ledger_bytes: needed,
                blas_bytes: 0,
                page_table_bytes: 0,
                rpc_buffer_bytes: 0,
                process_resident_bytes: 0,
                primary_kv_delta_bytes: 0,
            });
            return Ok(());
        }

        let diagnostics: Vec<String> = rtxs
            .iter()
            .map(|g| {
                let min_req = needed.saturating_add(g.budget.kv_target_bytes);
                let shortfall = min_req.saturating_sub(g.remaining_free);
                format!(
                    "rtx:{} (free={} B, kv_target={} B, need={} B, shortfall={} B)",
                    g.budget.device, g.remaining_free, g.budget.kv_target_bytes, needed, shortfall
                )
            })
            .collect();
        bail!(
            "{} cannot fit on any coordinator RTX GPU without reducing the primary KV target: {}",
            req.kind.label(),
            if diagnostics.is_empty() {
                "no coordinator RTX GPUs available".to_owned()
            } else {
                diagnostics.join("; ")
            }
        );
    };

    for (req, target) in resolved {
        match target {
            EffectiveTarget::PinSpark(rank) => {
                let state = sparks
                    .iter_mut()
                    .find(|s| s.budget.rank == rank)
                    .with_context(|| {
                        format!(
                            "{} requested pinned spark:{rank}, but rank {rank} is not in Spark inventory",
                            req.kind.label()
                        )
                    })?;
                let price = price_spark_sidecar(
                    req.kind,
                    req.native_ledger_bytes,
                    state.has_worker_now,
                    state.blas,
                )?;
                if state.remaining_free < price.total_bytes {
                    let shortfall = price.total_bytes - state.remaining_free;
                    bail!(
                        "{} cannot fit on pinned spark:{rank} ({}): need {} B, free {} B, shortfall {} B",
                        req.kind.label(),
                        state.budget.host,
                        price.total_bytes,
                        state.remaining_free,
                        shortfall
                    );
                }
                let reason = format!(
                    "explicit pin spark:{rank} ({}, {})",
                    state.budget.host,
                    if state.budget.is_idle_spark {
                        "idle --sidecar-only Spark"
                    } else {
                        "shared expert Spark"
                    }
                );
                commit_spark(req, state, price, reason, &mut entries, &mut spark_roles);
            }
            EffectiveTarget::PinRtx(dev) => {
                try_place_rtx(req, Some(dev), &mut rtxs, "explicit pin", &mut entries)?;
            }
            EffectiveTarget::RequireAnyRtx => {
                try_place_rtx(req, None, &mut rtxs, "SIDECAR_DEVICE=rtx", &mut entries)?;
            }
            EffectiveTarget::RequireIdleSpark
            | EffectiveTarget::RequireAnySpark
            | EffectiveTarget::AutoIdleSparkOrRtx => {
                let idle_only = matches!(
                    target,
                    EffectiveTarget::RequireIdleSpark | EffectiveTarget::AutoIdleSparkOrRtx
                );
                let allow_rtx_fallback = target == EffectiveTarget::AutoIdleSparkOrRtx;
                let can_use_spark = req.kind.supports_sm121_spark();

                let chosen_idx = if can_use_spark {
                    // Build deterministic candidate ordering strictly by RFC §3.2:
                    // `(!is_idle_spark[r], sidecar_count[r], has_media_encoder[r], r)`.
                    // Measured `remaining_free` is NEVER a sort key — strictly a yes/no fit test!
                    let mut order: Vec<usize> = sparks
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| !idle_only || s.budget.is_idle_spark)
                        .map(|(idx, _)| idx)
                        .collect();
                    order.sort_by_key(|&idx| {
                        let s = &sparks[idx];
                        (
                            !s.budget.is_idle_spark,
                            s.sidecar_count,
                            s.budget.has_media_encoder,
                            s.budget.rank,
                        )
                    });
                    let mut found = None;
                    for idx in order {
                        let s = &sparks[idx];
                        let price = price_spark_sidecar(
                            req.kind,
                            req.native_ledger_bytes,
                            s.has_worker_now,
                            s.blas,
                        )?;
                        if s.remaining_free >= price.total_bytes {
                            found = Some((idx, price));
                            break;
                        }
                    }
                    found
                } else {
                    None
                };

                if let Some((idx, price)) = chosen_idx {
                    let s = &mut sparks[idx];
                    let reason = if s.budget.is_idle_spark {
                        format!(
                            "idle Spark spark{} ({}, --sidecar-only, 0 primary expert interference)",
                            s.budget.rank, s.budget.host
                        )
                    } else {
                        format!(
                            "shared expert Spark spark{} ({}, explicit SIDECAR_DEVICE=spark / override)",
                            s.budget.rank, s.budget.host
                        )
                    };
                    commit_spark(req, s, price, reason, &mut entries, &mut spark_roles);
                } else if allow_rtx_fallback {
                    let fallback_reason = if !can_use_spark {
                        "auto RTX fallback (LFM3 SM121 Spark export lands in PR 2c)"
                    } else if sparks.iter().any(|s| s.budget.is_idle_spark) {
                        "auto RTX fallback (no idle Spark had sufficient headroom)"
                    } else {
                        "auto RTX fallback (no idle Spark configured; shared-expert auto awaits contention gate)"
                    };
                    try_place_rtx(req, None, &mut rtxs, fallback_reason, &mut entries)?;
                } else {
                    let mut diag = Vec::new();
                    for s in &sparks {
                        if idle_only && !s.budget.is_idle_spark {
                            continue;
                        }
                        let price = price_spark_sidecar(
                            req.kind,
                            req.native_ledger_bytes,
                            s.has_worker_now,
                            s.blas,
                        )?;
                        let shortfall = price.total_bytes.saturating_sub(s.remaining_free);
                        diag.push(format!(
                            "spark{} ({}, free={} B, need={} B, shortfall={} B)",
                            s.budget.rank, s.budget.host, s.remaining_free, price.total_bytes, shortfall
                        ));
                    }
                    let mode_desc = if idle_only {
                        "SIDECAR_DEVICE=spark-idle (idle/non-expert Sparks only)"
                    } else {
                        "Spark hosting"
                    };
                    bail!(
                        "{} cannot fit under {mode_desc}: {}",
                        req.kind.label(),
                        if diag.is_empty() {
                            "no eligible Spark ranks available".to_owned()
                        } else {
                            diag.join("; ")
                        }
                    );
                }
            }
        }
    }

    // Build per-physical-rank deduction vector (for centralized `spark_memory::install_sidecar_deductions`).
    let max_rank = spark_roles.iter().map(|r| r.rank).max();
    let mut per_rank_deduction_bytes = match max_rank {
        Some(max_r) => vec![0u64; max_r + 1],
        None => Vec::new(),
    };
    for role in &spark_roles {
        per_rank_deduction_bytes[role.rank] = per_rank_deduction_bytes[role.rank]
            .checked_add(role.total_admitted_bytes)
            .context("per-rank Spark sidecar deduction overflow")?;
    }

    let sidecar_plan_hash = compute_sidecar_plan_hash(&spark_roles);
    Ok(SidecarPlan {
        policy,
        entries,
        spark_roles,
        per_rank_deduction_bytes,
        sidecar_plan_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn expert_spark(rank: usize, host: &str, free_gib: u64, has_media: bool) -> SidecarSparkBudget {
        SidecarSparkBudget {
            rank,
            host: host.into(),
            is_idle_spark: false,
            has_existing_worker: true,
            has_media_encoder: has_media,
            has_blas: has_media,
            remaining_free_bytes: free_gib * GIB,
        }
    }

    fn idle_spark(rank: usize, host: &str, free_gib: u64) -> SidecarSparkBudget {
        SidecarSparkBudget {
            rank,
            host: host.into(),
            is_idle_spark: true,
            has_existing_worker: false,
            has_media_encoder: false,
            has_blas: false,
            remaining_free_bytes: free_gib * GIB,
        }
    }

    fn rtx_budget(device: usize, free_gib: u64, kv_target_gib: u64) -> SidecarRtxBudget {
        SidecarRtxBudget {
            device,
            free_bytes: free_gib * GIB,
            kv_target_bytes: kv_target_gib * GIB,
            elastic_vmm_eligible: false,
            elastic_vmm_headroom_bytes: 0,
        }
    }

    #[test]
    fn sm121_exact_pricing_matches_rfc_table_with_zero_margins() -> Result<()> {
        let asr_native = qwen3_asr_native_ledger_bytes(8_192)?;
        // Tied weights (1,564,852,480 B) + BF16 KV (939,524,096 B) + workspace (99,793,664 B) = 2,604,170,240 B exact.
        assert_eq!(asr_native, 2_604_170_240);

        let solo_existing = price_spark_sidecar(SidecarKind::Asr, asr_native, true, SparkBlas::Cold)?;
        assert_eq!(solo_existing.process_resident_bytes, 0);
        assert_eq!(solo_existing.blas_thread_bytes, SM121_CUBLAS_THREAD_BYTES);
        assert_eq!(solo_existing.blas_init_bytes, SM121_CUBLAS_INIT_BYTES);
        assert_eq!(solo_existing.rpc_buffer_bytes, 57_600_000);
        assert_eq!(
            solo_existing.page_table_bytes,
            DriverPageTableModel::Sm121Arena.bytes(asr_native)
        );
        assert_eq!(
            solo_existing.runtime_overhead_bytes,
            SM121_CUBLASLT_INIT_BYTES + SM121_CUFFT_INIT_BYTES + ASR_SPARK_RUNTIME_HOST_BYTES
        );
        // Solo on existing expert worker = 3,415,958,912 B (3.181 GiB) exact.
        assert_eq!(solo_existing.total_bytes, 3_415_958_912);

        let shared_blas = price_spark_sidecar(SidecarKind::Asr, asr_native, true, SparkBlas::GemmAndLt)?;
        assert_eq!(shared_blas.blas_init_bytes, 0);
        assert_eq!(shared_blas.total_bytes, 3_055_822_208);
        assert_eq!(shared_blas.runtime_overhead_bytes, SM121_CUFFT_INIT_BYTES + ASR_SPARK_RUNTIME_HOST_BYTES);
        assert_eq!(
            solo_existing.total_bytes - shared_blas.total_bytes,
            SM121_CUBLAS_INIT_BYTES + SM121_CUBLASLT_INIT_BYTES
        );

        let sidecar_only = price_spark_sidecar(SidecarKind::Asr, asr_native, false, SparkBlas::Cold)?;
        assert_eq!(
            sidecar_only.process_resident_bytes,
            SPARK_WORKER_PROCESS_RESIDENT_BYTES
        );
        assert_eq!(
            sidecar_only.total_bytes - solo_existing.total_bytes,
            SPARK_WORKER_PROCESS_RESIDENT_BYTES
        );
        assert_eq!(sidecar_only.post_context_bytes(), solo_existing.total_bytes);

        let tts_ledger = qwen3_tts_native_ledger()?;
        assert_eq!(tts_ledger.weights_bytes, 2_268_872_960);
        assert_eq!(tts_ledger.kv_bytes, 474_284_032);
        assert_eq!(tts_ledger.workspace_bytes, 102_811_648);
        assert_eq!(tts_ledger.graphs_bytes, 0);
        assert_eq!(tts_ledger.other_bytes, 0);
        assert_eq!(qwen3_tts_native_ledger_bytes()?, TTS_NATIVE_LEDGER_BYTES);
        assert_eq!(TTS_NATIVE_LEDGER_BYTES, 2_845_968_640);

        let tts_solo = price_spark_sidecar(SidecarKind::Tts, TTS_NATIVE_LEDGER_BYTES, true, SparkBlas::Cold)?;
        assert_eq!(tts_solo.rpc_buffer_bytes, 8_454_144);
        assert_eq!(tts_solo.blas_init_bytes, SM121_CUBLAS_INIT_BYTES);
        assert_eq!(
            tts_solo.runtime_overhead_bytes,
            SM121_CUBLASLT_INIT_BYTES + TTS_SPARK_RUNTIME_HOST_BYTES
        );
        let tts_shared = price_spark_sidecar(SidecarKind::Tts, TTS_NATIVE_LEDGER_BYTES, true, SparkBlas::GemmAndLt)?;
        assert_eq!(tts_shared.blas_init_bytes, 0);
        assert_eq!(tts_shared.runtime_overhead_bytes, TTS_SPARK_RUNTIME_HOST_BYTES);
        assert_eq!(
            tts_solo.total_bytes - tts_shared.total_bytes,
            SM121_CUBLAS_INIT_BYTES + SM121_CUBLASLT_INIT_BYTES
        );
        let tts_sidecar_only =
            price_spark_sidecar(SidecarKind::Tts, TTS_NATIVE_LEDGER_BYTES, false, SparkBlas::Cold)?;
        assert_eq!(
            tts_sidecar_only.process_resident_bytes,
            SPARK_WORKER_PROCESS_RESIDENT_BYTES
        );
        assert_eq!(tts_sidecar_only.post_context_bytes(), tts_solo.total_bytes);

        let lfm3_price = price_spark_sidecar(SidecarKind::Lfm3, LFM3_NATIVE_LEDGER_BYTES, true, SparkBlas::Cold)?;
        assert_eq!(lfm3_price.blas_thread_bytes, 0);
        assert_eq!(lfm3_price.blas_init_bytes, 0);
        assert_eq!(lfm3_price.rpc_buffer_bytes, 8_388_608);
        Ok(())
    }

    #[test]
    fn launch_key_parsers_enforce_valid_values_and_phase_a_lfm3_refusal() -> Result<()> {
        assert_eq!(SidecarDevicePolicy::from_str("auto")?, SidecarDevicePolicy::Auto);
        assert_eq!(SidecarDevicePolicy::from_str("rtx")?, SidecarDevicePolicy::Rtx);
        assert_eq!(SidecarDevicePolicy::from_str("spark")?, SidecarDevicePolicy::Spark);
        assert_eq!(
            SidecarDevicePolicy::from_str("spark-idle")?,
            SidecarDevicePolicy::SparkIdle
        );
        assert!(SidecarDevicePolicy::from_str("cpu").is_err());

        for valid in ["auto", "rtx", "rtx:0", "rtx:1", "spark", "spark:0", "spark:7"] {
            SidecarGpuOverride::parse_for(SidecarKind::Asr, valid)?;
            SidecarGpuOverride::parse_for(SidecarKind::Tts, valid)?;
        }
        assert!(SidecarGpuOverride::parse_for(SidecarKind::Asr, "spark:8").is_err());
        assert!(SidecarGpuOverride::parse_for(SidecarKind::Asr, "rtx:2").is_err());

        // Phase A: explicit spark* on LFM3 fails closed naming PR 2c.
        for bad in ["spark", "spark:0", "spark:3"] {
            let err = SidecarGpuOverride::parse_for(SidecarKind::Lfm3, bad).unwrap_err();
            assert!(err.to_string().contains("PR 2c"), "{err}");
        }
        SidecarGpuOverride::parse_for(SidecarKind::Lfm3, "auto")?;
        SidecarGpuOverride::parse_for(SidecarKind::Lfm3, "rtx:1")?;
        Ok(())
    }

    #[test]
    fn v41_exl3_max_plus_1_idle_spark_places_on_idle_spark_under_auto_and_spark_idle() -> Result<()> {
        // RFC §3.3: 2xRTX (0 expert Sparks) + 1 idle serving Spark (`ostrich`, 121 GiB free).
        let hw = SidecarPlacementHardware {
            sparks: vec![idle_spark(0, "ostrich", 121)],
            rtx: vec![rtx_budget(0, 2, 2), rtx_budget(1, 1, 1)],
            sidecar_port: 9203,
        };
        let asr = SidecarRequest::asr("Qwen/Qwen3-ASR-0.6B", "/snap/asr", SidecarGpuOverride::Auto, 8_192, 512)?;
        for policy in [SidecarDevicePolicy::Auto, SidecarDevicePolicy::SparkIdle] {
            let plan = solve_sidecar_placement(policy, std::slice::from_ref(&asr), &hw)?;
            assert_eq!(plan.spark_roles.len(), 1);
            assert_eq!(plan.spark_roles[0].rank, 0);
            assert!(plan.spark_roles[0].sidecar_only);
            assert!(plan.spark_roles[0].truly_dedicated);
            assert_eq!(
                plan.spark_roles[0].process_resident_bytes,
                SPARK_WORKER_PROCESS_RESIDENT_BYTES
            );
            assert_eq!(plan.entries[0].primary_kv_delta_bytes, 0);
            assert_eq!(plan.sidecar_plan_hash.len(), 64);
        }

        // If no idle Spark exists: `auto` falls back to RTX; `spark-idle` FAILS CLOSED!
        let expert_only_hw = SidecarPlacementHardware {
            sparks: vec![expert_spark(0, "ostrich", 60, false)],
            rtx: vec![rtx_budget(0, 20, 10)],
            sidecar_port: 9203,
        };
        let auto_plan = solve_sidecar_placement(
            SidecarDevicePolicy::Auto,
            std::slice::from_ref(&asr),
            &expert_only_hw,
        )?;
        assert!(auto_plan.spark_roles.is_empty());
        assert_eq!(
            auto_plan.entries[0].placement,
            SidecarLocation::Rtx {
                device: 0,
                elastic_vmm: false
            }
        );
        assert_eq!(auto_plan.entries[0].primary_kv_delta_bytes, 0);

        let idle_err = solve_sidecar_placement(
            SidecarDevicePolicy::SparkIdle,
            std::slice::from_ref(&asr),
            &expert_only_hw,
        )
        .unwrap_err();
        assert!(idle_err.to_string().contains("spark-idle"), "{idle_err}");
        Ok(())
    }

    #[test]
    fn v41_mxfp4_6_spark_explicit_spark_spreads_deterministically_avoiding_vision_rank() -> Result<()> {
        // RFC §3.3: 6 serving Sparks, Vision on S0.
        // Deliberately give S5 MORE free memory than S1/S2 to prove `remaining_free` is NEVER a sort key!
        let hw = SidecarPlacementHardware {
            sparks: vec![
                expert_spark(0, "ostrich", 58, true),
                expert_spark(1, "dodo", 50, false),
                expert_spark(2, "emu", 51, false),
                expert_spark(3, "kiwi", 55, false),
                expert_spark(4, "rhea", 60, false),
                expert_spark(5, "moa", 90, false),
            ],
            rtx: vec![rtx_budget(0, 10, 10), rtx_budget(1, 10, 10)],
            sidecar_port: 9203,
        };
        let asr = SidecarRequest::asr("Qwen/Qwen3-ASR-0.6B", "/snap/asr", SidecarGpuOverride::Auto, 8_192, 512)?;
        let tts = SidecarRequest::tts("Qwen/Qwen3-TTS-0.6B", "/snap/tts", SidecarGpuOverride::Auto);

        // Pass ASR before TTS to verify solver reorders largest-first (TTS -> ASR)!
        let plan = solve_sidecar_placement(SidecarDevicePolicy::Spark, &[asr, tts], &hw)?;
        assert_eq!(plan.spark_roles.len(), 2);
        // TTS goes first -> avoids S0 (has_media_encoder=true), picks S1 (rank 1, NOT S5!).
        assert_eq!(plan.spark_roles[0].kind, SidecarKind::Tts);
        assert_eq!(plan.spark_roles[0].rank, 1);
        // ASR goes second -> avoids S0 (has_media_encoder) & S1 (sidecar_count=1), picks S2!
        assert_eq!(plan.spark_roles[1].kind, SidecarKind::Asr);
        assert_eq!(plan.spark_roles[1].rank, 2);
        assert_eq!(plan.per_rank_deduction_bytes[0], 0);
        assert!(plan.per_rank_deduction_bytes[1] > 0);
        assert!(plan.per_rank_deduction_bytes[2] > 0);
        assert_eq!(plan.sidecar_plan_hash.len(), 64);
        Ok(())
    }

    #[test]
    fn audio_shares_one_lt_plan_in_either_order() -> Result<()> {
        let pin = SidecarGpuOverride::Spark(Some(0));
        let asr = SidecarRequest::asr("asr", "/snap/asr", pin, 8_192, 512)?;
        for media in [false, true] {
            let mut spark = expert_spark(0, "ostrich", 7, media);
            let expected = 6_574_992_560 - if media { SM121_CUBLAS_INIT_BYTES } else { 0 };
            spark.remaining_free_bytes = expected;
            let hw = SidecarPlacementHardware { sparks: vec![spark], rtx: vec![], sidecar_port: 9203 };
            for tts_pin in [pin, SidecarGpuOverride::Auto] {
                let tts = SidecarRequest::tts("tts", "/snap/tts", tts_pin);
                let plan = solve_sidecar_placement(SidecarDevicePolicy::Spark, &[asr.clone(), tts], &hw)?;
                let roles = &plan.spark_roles;
                assert_eq!(roles.len(), 2);
                assert_eq!(roles[0].kind == SidecarKind::Tts, tts_pin == pin);
                assert_eq!(roles[0].total_admitted_bytes + roles[1].total_admitted_bytes, expected);
                assert_eq!(roles[1].blas_init_bytes, 0);
                assert!(roles.iter().all(|r| r.blas_thread_bytes == SM121_CUBLAS_THREAD_BYTES));
            }
        }
        Ok(())
    }

    #[test]
    fn v41_exl3_min_2_spark_and_pins_first_and_shared_blas() -> Result<()> {
        // RFC §3.3: 2 serving Sparks, S0 free=21 GiB (no vision), S1 free=20 GiB (vision -> has_blas=true).
        let hw = SidecarPlacementHardware {
            sparks: vec![
                expert_spark(0, "ostrich", 21, false),
                expert_spark(1, "dodo", 20, true),
            ],
            rtx: vec![rtx_budget(0, 10, 10)],
            sidecar_port: 9203,
        };
        let asr = SidecarRequest::asr("Qwen/Qwen3-ASR-0.6B", "/snap/asr", SidecarGpuOverride::Auto, 8_192, 512)?;
        let tts = SidecarRequest::tts("Qwen/Qwen3-TTS-0.6B", "/snap/tts", SidecarGpuOverride::Auto);
        let plan = solve_sidecar_placement(SidecarDevicePolicy::Spark, &[asr.clone(), tts.clone()], &hw)?;
        // TTS -> S0 (no vision, solo BLAS); ASR -> S1 (vision rank already has BLAS -> blas_init=0!).
        assert_eq!(plan.spark_roles[0].kind, SidecarKind::Tts);
        assert_eq!(plan.spark_roles[0].rank, 0);
        assert_eq!(plan.spark_roles[0].blas_init_bytes, SM121_CUBLAS_INIT_BYTES);
        assert_eq!(plan.spark_roles[1].kind, SidecarKind::Asr);
        assert_eq!(plan.spark_roles[1].rank, 1);
        assert_eq!(plan.spark_roles[1].blas_init_bytes, 0);

        // Explicit pin first: pin ASR to S0 -> TTS moves to S1!
        let mut pinned_asr = asr;
        pinned_asr.gpu_override = SidecarGpuOverride::Spark(Some(0));
        let pinned_plan = solve_sidecar_placement(SidecarDevicePolicy::Spark, &[tts, pinned_asr], &hw)?;
        assert_eq!(pinned_plan.spark_roles[0].kind, SidecarKind::Asr);
        assert_eq!(pinned_plan.spark_roles[0].rank, 0);
        assert_eq!(pinned_plan.spark_roles[1].kind, SidecarKind::Tts);
        assert_eq!(pinned_plan.spark_roles[1].rank, 1);
        assert_ne!(plan.sidecar_plan_hash, pinned_plan.sidecar_plan_hash);
        Ok(())
    }

    #[test]
    fn phase_a_auto_falls_back_only_lfm3_to_rtx_while_asr_stays_on_idle_spark() -> Result<()> {
        let hw = SidecarPlacementHardware {
            sparks: vec![idle_spark(0, "ostrich", 121)],
            rtx: vec![rtx_budget(0, 20, 10)],
            sidecar_port: 9103,
        };
        let asr = SidecarRequest::asr("Qwen/Qwen3-ASR-0.6B", "/snap/asr", SidecarGpuOverride::Auto, 8_192, 512)?;
        let lfm3 = SidecarRequest::lfm3(
            "LiquidAI/LFM3-1.7B-NVFP4",
            "/snap/lfm3",
            SidecarGpuOverride::Auto,
            131_072,
            LFM3_NATIVE_LEDGER_BYTES,
        );
        let plan = solve_sidecar_placement(SidecarDevicePolicy::Auto, &[asr, lfm3], &hw)?;
        assert_eq!(plan.entries.len(), 2);
        let lfm3_entry = plan.entries.iter().find(|e| e.sidecar == SidecarKind::Lfm3).unwrap();
        let asr_entry = plan.entries.iter().find(|e| e.sidecar == SidecarKind::Asr).unwrap();
        assert_eq!(
            lfm3_entry.placement,
            SidecarLocation::Rtx {
                device: 0,
                elastic_vmm: false
            }
        );
        assert!(matches!(
            asr_entry.placement,
            SidecarLocation::Spark {
                rank: 0,
                idle_spark: true,
                sidecar_only: true,
                truly_dedicated: true
            }
        ));
        // Under SIDECAR_DEVICE=spark, LFM3 MUST fail closed naming PR 2c.
        let err = solve_sidecar_placement(
            SidecarDevicePolicy::Spark,
            &[SidecarRequest::lfm3(
                "LiquidAI/LFM3-1.7B-NVFP4",
                "/snap/lfm3",
                SidecarGpuOverride::Auto,
                131_072,
                LFM3_NATIVE_LEDGER_BYTES,
            )],
            &hw,
        )
        .unwrap_err();
        assert!(err.to_string().contains("PR 2c"), "{err}");
        Ok(())
    }

    #[test]
    fn fail_closed_on_spark_and_rtx_shortfalls() -> Result<()> {
        let asr = SidecarRequest::asr("Qwen/Qwen3-ASR-0.6B", "/snap/asr", SidecarGpuOverride::Auto, 8_192, 512)?;
        // Tight Spark (< 2 GiB free) + tight RTX (free == kv_target) -> fails closed under both spark and auto!
        let hw = SidecarPlacementHardware {
            sparks: vec![idle_spark(0, "ostrich", 2)],
            rtx: vec![rtx_budget(0, 10, 10)],
            sidecar_port: 9103,
        };
        assert!(solve_sidecar_placement(SidecarDevicePolicy::Spark, std::slice::from_ref(&asr), &hw).is_err());
        assert!(solve_sidecar_placement(SidecarDevicePolicy::Auto, std::slice::from_ref(&asr), &hw).is_err());
        assert!(solve_sidecar_placement(SidecarDevicePolicy::Rtx, std::slice::from_ref(&asr), &hw).is_err());
        Ok(())
    }

    #[test]
    fn rejects_out_of_range_spark_inventory_ranks_before_placement() -> Result<()> {
        let asr = SidecarRequest::asr(
            "Qwen/Qwen3-ASR-0.6B",
            "/snap/asr",
            SidecarGpuOverride::Auto,
            8_192,
            4_096,
        )?;
        for bad_rank in [MAX_SPARK_RANKS, 42, usize::MAX] {
            let hw = SidecarPlacementHardware {
                sparks: vec![idle_spark(bad_rank, "bad-spark", 120)],
                rtx: vec![rtx_budget(0, 90, 48)],
                sidecar_port: 9103,
            };
            let err = solve_sidecar_placement(
                SidecarDevicePolicy::Auto,
                std::slice::from_ref(&asr),
                &hw,
            )
            .expect_err(&format!("expected failure for out-of-range rank {bad_rank}"))
            .to_string();
            assert!(
                err.contains("out of range"),
                "unexpected error for rank {bad_rank}: {err}"
            );
        }
        Ok(())
    }

    #[test]
    fn elastic_vmm_admits_lfm3_asr_and_tts_sharing_headroom_above_largest_slot() -> Result<()> {
        let lfm3 = SidecarRequest::lfm3(
            "LiquidAI/LFM3-1.7B-NVFP4",
            "/snap/lfm3",
            SidecarGpuOverride::Auto,
            131_072,
            LFM3_NATIVE_LEDGER_BYTES,
        );
        let asr = SidecarRequest::asr(
            "Qwen/Qwen3-ASR-0.6B",
            "/snap/asr",
            SidecarGpuOverride::Auto,
            8_192,
            4_096,
        )?;
        let tts = SidecarRequest::tts(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "/snap/tts",
            SidecarGpuOverride::Auto,
        );
        // 4 GiB lendable headroom is > largest slot (~2.71 GiB TTS) and < sum (~7.2 GiB):
        // all 3 elastic sidecars must be admitted on rtx:0 with elastic_vmm=true and 0 B KV delta!
        let hw = SidecarPlacementHardware {
            sparks: vec![],
            rtx: vec![SidecarRtxBudget {
                device: 0,
                free_bytes: 10 * GIB,
                kv_target_bytes: 10 * GIB,
                elastic_vmm_eligible: true,
                elastic_vmm_headroom_bytes: 4 * GIB,
            }],
            sidecar_port: 9103,
        };
        let plan = solve_sidecar_placement(SidecarDevicePolicy::Rtx, &[lfm3, asr, tts], &hw)?;
        assert_eq!(plan.entries.len(), 3);
        for entry in &plan.entries {
            assert_eq!(
                entry.placement,
                SidecarLocation::Rtx {
                    device: 0,
                    elastic_vmm: true,
                },
                "{entry:?}"
            );
            assert_eq!(entry.primary_kv_delta_bytes, 0);
        }

        // If elastic headroom is below TTS (~2.65 GiB), TTS fails closed while free == kv_target.
        let tight_hw = SidecarPlacementHardware {
            sparks: vec![],
            rtx: vec![SidecarRtxBudget {
                device: 0,
                free_bytes: 10 * GIB,
                kv_target_bytes: 10 * GIB,
                elastic_vmm_eligible: true,
                elastic_vmm_headroom_bytes: 2 * GIB,
            }],
            sidecar_port: 9103,
        };
        let tts_only = SidecarRequest::tts(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "/snap/tts",
            SidecarGpuOverride::Auto,
        );
        assert!(solve_sidecar_placement(SidecarDevicePolicy::Rtx, &[tts_only], &tight_hw).is_err());
        Ok(())
    }
}
