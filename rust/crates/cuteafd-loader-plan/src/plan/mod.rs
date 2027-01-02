//! `cuteafd plan`: what a checkpoint is, where each part would live, and what
//! this build can or cannot run - with hints a code agent can act on.
pub mod attention_precision;
pub mod card_memory;
pub mod decode_lanes;
pub mod decode_rows;
pub mod deployment;
pub mod expert_catalog;
pub mod encoder;
pub mod families;
pub mod family;
pub mod family_policy;
pub mod files;
pub mod fitq2;
pub mod fitq_bank;
pub mod fp8_prefill;
pub mod layout;
pub mod prefix_marks;
pub mod rope;
pub mod sidecar;
pub mod spec;
pub mod spark_range;
pub mod spark_executions;
#[doc(hidden)]
pub mod testing;

use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, atomic::{AtomicBool, AtomicU64, Ordering}};
use std::time::{Duration, Instant};

pub use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
pub use family::{ConfigError, ExpertContract, Family, FamilyModel, Hint, RuntimeStatus};
pub use cuteafd_loader_placement::plan::format::{Encoding, Malformed, QuantOperand, RowTiling, ScaleEncoding};
pub use spec::{AttentionKind, Component, FfnKind, ModelSpec, TensorRole};

/// Requested policy; never implies that an encoder has actually been loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaMode { Auto, Off, Rtx(Option<usize>), Spark(Option<usize>) }
impl std::str::FromStr for MediaMode {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto), "off" => Ok(Self::Off),
            "rtx" => Ok(Self::Rtx(None)), "spark" => Ok(Self::Spark(None)),
            _ => {
                let (kind, rank) = value.split_once(':').ok_or("media mode must be auto, off, rtx[:gpu] or spark[:rank]")?;
                let rank = rank.parse::<usize>().map_err(|_| "encoder device must be an unsigned integer")?;
                match kind { "rtx" => Ok(Self::Rtx(Some(rank))), "spark" => Ok(Self::Spark(Some(rank))),
                    _ => Err("media mode must be auto, off, rtx[:gpu] or spark[:rank]".into()) }
            }
        }
    }
}
impl std::fmt::Display for MediaMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Off => write!(f, "off"),
            Self::Rtx(None) => write!(f, "rtx"),
            Self::Rtx(Some(gpu)) => write!(f, "rtx:{gpu}"),
            Self::Spark(None) => write!(f, "spark"),
            Self::Spark(Some(rank)) => write!(f, "spark:{rank}"),
        }
    }
}

/// DeepSeek V4.1 has no audio encoder. An omitted request defaults to off.
pub fn v41_audio(requested: Option<MediaMode>) -> Result<MediaMode, PlanError> {
    match requested {
        None | Some(MediaMode::Off) => Ok(MediaMode::Off),
        Some(_) => Err(PlanError::InvalidOption { option: "AUDIO (--audio)",
            reason: "DeepSeek V4.1 has no audio encoder; use off".into() }),
    }
}

/// Resolve a checkpoint's bundled native audio tower before placement.
/// Explicit placement still reports missing or unsupported checkpoint tensors.
pub fn resolve_audio(mode: MediaMode, snapshot: &Path) -> Result<MediaMode, PlanError> {
    if mode == MediaMode::Off { return Ok(mode); }
    let config = cuteafd_loader_placement::plan::checkpoint::read_plain_config(snapshot)
        .map_err(|error| PlanError::InvalidOption { option: "audio placement", reason: error.to_string() })?;
    resolve_audio_config(mode, snapshot, &config)
}

pub fn resolve_audio_config(mode: MediaMode, snapshot: &Path, config: &serde_json::Value)
    -> Result<MediaMode, PlanError> {
    if mode == MediaMode::Off { return Ok(mode); }
    let kind = cuteafd_loader_io::media::AudioTowerKind::from_config(config)
        .map_err(|reason| PlanError::InvalidOption { option: "audio placement", reason })?;
    if let Some(kind) = kind {
        let validation = match kind {
            cuteafd_loader_io::media::AudioTowerKind::MusePcm => cuteafd_loader_io::media::pcm_audio::PcmAudioPlan::from_snapshot(snapshot).map(|_| ()),
            cuteafd_loader_io::media::AudioTowerKind::MimoRvq => cuteafd_loader_io::media::audio_tower::AudioTowerPlan::from_snapshot(snapshot,
                cuteafd_loader_io::media::audio_tower::AudioStorage::Fp32).map(|_| ()),
        };
        return validation.map(|_| mode).map_err(|error| PlanError::InvalidOption {
            option: "audio placement", reason: format!("{kind:?}: {error}") });
    }
    match mode {
        MediaMode::Auto => Ok(MediaMode::Off),
        _ => Err(PlanError::InvalidOption { option: "audio placement",
            reason: "checkpoint has no declared bundled audio tower".into() }),
    }
}

const GIB: f64 = (1u64 << 30) as f64;
/// Rejected tensors kept per component (the count covers the rest).
const REJECTIONS_KEPT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Owner {
    Rtx,
    SparkSliced,
    HostMapped,
}

impl Owner {
    pub fn label(self, placement: ExpertPlacement) -> String {
        match (self, placement) {
            (Owner::Rtx, _) => "rtx".into(),
            (Owner::SparkSliced, ExpertPlacement::Sparks { ranks }) => format!("spark x{ranks}"),
            (Owner::SparkSliced, ExpertPlacement::Local) => "rtx (local)".into(),
            (Owner::HostMapped, _) => "host-mapped".into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Executes in this build.
    Ready,
    /// The family runs, but this format for this component does not.
    MissingKernel,
    /// The family's execution path is not written yet.
    Planned,
    /// Optional for serving and not executed by this build (e.g. a speculator).
    Unused,
    /// Explicitly disabled by the deployment.
    Disabled,
}

/// A tensor (group) the family's loaders would not take, and why.
#[derive(Debug, Clone, Serialize)]
pub struct Rejection {
    pub tensor: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComponentPlan {
    pub component: Component,
    pub owner: Owner,
    pub tensors: usize,
    pub bytes: u64,
    /// Detected storage formats with the number of logical weights in each.
    pub formats: BTreeMap<String, usize>,
    pub status: Status,
    /// Logical weights the contract rejects (malformed or not executed).
    pub rejected: usize,
    /// The first of them, with reasons.
    pub rejections: Vec<Rejection>,
}

/// Where the routed experts live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ExpertPlacement {
    /// Every routed-expert layer resident on the coordinator GPU.
    Local,
    /// Tensor-parallel slices over `ranks` Spark ranks.
    Sparks { ranks: usize },
}

impl ExpertPlacement {
    /// The `--spark-ranks` spelling: 0 is the local-only placement.
    pub fn from_spark_ranks(ranks: usize) -> Self {
        if ranks == 0 { Self::Local } else { Self::Sparks { ranks } }
    }

    pub fn spark_ranks(self) -> usize {
        match self {
            Self::Local => 0,
            Self::Sparks { ranks } => ranks,
        }
    }
}

/// Planning options that cannot describe a deployment.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error(transparent)]
    SparkRange(#[from] spark_range::RangeRefusal),
    #[error("invalid {option}: {reason}")]
    InvalidOption { option: &'static str, reason: String },
    #[error("unsupported {option}={value} for {family}: {reason}")]
    UnsupportedOption { option: &'static str, value: u8, family: String, reason: &'static str },
    #[error("unsupported {option}={value} for {family}: {reason}")]
    UnsupportedValue { option: &'static str, value: String, family: String, reason: String },
    #[error("unsupported --decode-rows={value} for {family} (supported up to {capacity}): {reason}")]
    UnsupportedDecodeRows { value: u32, capacity: u32, family: String, reason: &'static str },
    #[error(transparent)]
    Checkpoint(#[from] anyhow::Error),
}

/// Resolve the decode-lane count before layout or CUDA allocation
/// ([`decode_lanes::resolve`]).
pub fn resolve_decode_lanes(family: &str, requested: Option<u8>, concurrency: u64, rtx_gpus: usize) -> Result<u8, PlanError> {
    resolve_decode_lanes_for_boundary(
        family,
        requested,
        concurrency,
        rtx_gpus,
        cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
    )
}

/// Resolve the decode-lane count before layout or CUDA allocation, honoring
/// `EXPERT_SWAP_BOUNDARY` single-lane constraints: when `EXPERT_SWAP_BOUNDARY != off` on
/// `deepseek_v41`, an unset `DECODE_LANES` automatically selects `1` even on 2× RTX, while an
/// explicit `DECODE_LANES=2` fails closed with an actionable refusal.
///
/// Nested online steps are unreachable for V4.1 because `DECODE_LANES` is fixed to `1` whenever
/// `EXPERT_SWAP_BOUNDARY` is enabled (the nested-step guard in `driver.rs` requires a prefill
/// share, which V4.1 does not enable).
pub fn resolve_decode_lanes_for_boundary(
    family: &str,
    requested: Option<u8>,
    concurrency: u64,
    rtx_gpus: usize,
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
) -> Result<u8, PlanError> {
    if family == "deepseek_v41" && boundary.is_enabled() {
        return match requested {
            None | Some(1) => Ok(1),
            Some(2) => Err(PlanError::UnsupportedValue {
                option: "--decode-lanes",
                value: "2".into(),
                family: family.into(),
                reason: format!(
                    "EXPERT_SWAP_BOUNDARY={boundary} requires 1 decode lane; set DECODE_LANES=1 or leave DECODE_LANES unset/auto"
                ),
            }),
            Some(_) => Err(PlanError::InvalidOption {
                option: "--decode-lanes",
                reason: "must be 1 or 2".into(),
            }),
        };
    }
    let policy = spark_executions::policy(family).map_err(PlanError::Checkpoint)?;
    decode_lanes::resolve_support(policy.id, policy.decode_lanes, requested, concurrency, rtx_gpus)
}

/// Resolve the per-lane verify-row budget once at boot before layout or CUDA
/// allocation ([`decode_rows::resolve`]).
pub fn resolve_decode_rows(family: &str, request: decode_rows::DecodeRowsRequest) -> Result<u32, PlanError> {
    let policy = spark_executions::policy(family).map_err(PlanError::Checkpoint)?;
    decode_rows::resolve_support(policy.id, policy.decode_rows, request)
}

#[derive(Debug, Clone, Serialize)]
pub struct RoleReadiness {
    pub role: String,
    pub required_shards: Vec<String>,
    pub unavailable: Vec<Rejection>,
}

/// The admitted phase totals, separate from Ready-resident layout items.
#[derive(Debug, Clone, Serialize)]
pub struct SolvedPhaseLedger {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_policy: Option<cuteafd_loader_placement::placement::PoolPolicy>,
    pub served_context_tokens: u64,
    pub draft_home: Option<u8>,
    pub draft_traffic_bytes_per_cycle: u64,
    pub budgets: Vec<cuteafd_loader_placement::placement::planner::Budget>,
    pub phases: Vec<cuteafd_loader_placement::placement::planner::PhaseBudget>,
}

impl From<&cuteafd_loader_placement::placement::planner::ResolvedPlan> for SolvedPhaseLedger {
    fn from(plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Self {
        Self { pool_policy: plan.pool_policy, served_context_tokens: plan.served_context(),
            draft_home: plan.decisions.draft_home,
            draft_traffic_bytes_per_cycle: plan.decisions.draft_traffic_bytes_per_cycle,
            budgets: plan.budgets.clone(), phases: plan.phases.clone() }
    }
}

impl SolvedPhaseLedger {
    fn render(&self, out: &mut String) {
        use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Device, placement::planner::Domain};
        use std::fmt::Write;
        let _ = writeln!(out, "served context: {} tokens", self.served_context_tokens);
        if let Some(home) = self.draft_home {
            let _ = writeln!(out,"drafter home: coordinator GPU {home}; cross-GPU traffic: {} bytes/cycle",
                self.draft_traffic_bytes_per_cycle);
        }
        for budget in &self.budgets {
            let Some(peak) = self.phases.iter().filter(|row| row.budget == budget.id)
                .reduce(|peak, row| if u128::from(row.owned) + u128::from(row.opaque)
                    > u128::from(peak.owned) + u128::from(peak.opaque) { row } else { peak })
            else { continue };
            let locations = budget.locations.iter().map(|location| {
                let device = match location.device {
                    Device::Coordinator(rank) => format!("coordinator GPU {rank}"),
                    Device::Spark(rank) => format!("Spark rank {rank}"),
                    Device::Host => "host RAM".into(),
                };
                let domain = match location.domain {
                    Domain::Device => "device", Domain::Host => "ordinary",
                    Domain::Pinned => "pinned", Domain::Managed => "managed",
                };
                format!("{device} {domain}")
            }).collect::<Vec<_>>().join(" + ");
            let total = u128::from(peak.owned) + u128::from(peak.opaque);
            let _ = writeln!(out,
                "memory peak {} [{locations}]: {}; {total} bytes (owned {}, opaque {}); available {} bytes",
                budget.id, peak.phase, peak.owned, peak.opaque, peak.available);
            let (occupied, source, attribution) = match &budget.baseline {
                Baseline::Forecast { occupied, source, assumed } =>
                    (*occupied, source, if *assumed { "estimated" } else { "calibrated" }),
                Baseline::Sampled { free, source, .. } =>
                    (budget.physical_bytes - free, source, "sampled"),
            };
            let _ = writeln!(out,
                "memory limit {}: physical {} bytes; logical {} bytes; baseline {occupied} bytes ({attribution}: {source}); headroom {} bytes",
                budget.id, budget.physical_bytes, budget.logical_bytes, budget.headroom);
        }
    }
}

/// Observed admission work, separate from deterministic placement output.
#[derive(Debug, Clone, Serialize)]
pub struct AdmissionTiming {
    /// Prepare plus solve/execution work, excluding checkpoint inventory.
    pub solve_us: u64,
    pub admissions: u32,
}

/// Offline planner decision for V4.1 `HOST_CACHE_PLACEMENT`: explicitly marks Spark selections as
/// pending live commit (`status = "spark (pending live commit)"`) so offline `cuteafd plan` and
/// live serving startup cannot silently disagree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlannedHostCachePlacement {
    pub requested: cuteafd_core::remote_arena::HostCachePlacementMode,
    pub resolved: cuteafd_core::remote_arena::ResolvedHostCachePlacement,
    pub pending_live_commit: bool,
    pub status: String,
    pub reason: String,
}

impl PlannedHostCachePlacement {
    pub fn from_decision(
        decision: &cuteafd_core::remote_arena::HostCachePlacementDecision,
    ) -> Self {
        let pending_live_commit =
            decision.resolved == cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark;
        let status = if pending_live_commit {
            "spark (pending live commit)".to_owned()
        } else {
            decision.resolved.as_str().to_owned()
        };
        Self {
            requested: decision.requested,
            resolved: decision.resolved,
            pending_live_commit,
            status,
            reason: decision.reason.clone(),
        }
    }
}

/// Offline planner decision for V4.1 `ENGRAM_PLACEMENT`: explicitly marks Spark selections as
/// pending live commit (`status = "spark (pending live commit)"`) so offline `cuteafd plan` and
/// live serving startup cannot silently disagree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlannedEngramPlacement {
    pub requested: cuteafd_core::remote_arena::EngramPlacementMode,
    pub resolved: cuteafd_core::remote_arena::ResolvedEngramPlacement,
    pub pending_live_commit: bool,
    pub status: String,
    pub reason: String,
}

impl PlannedEngramPlacement {
    pub fn from_decision(decision: &cuteafd_core::remote_arena::EngramPlacementDecision) -> Self {
        let pending_live_commit =
            decision.resolved == cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark;
        let status = if pending_live_commit {
            "spark (pending live commit)".to_owned()
        } else {
            decision.resolved.as_str().to_owned()
        };
        Self {
            requested: decision.requested,
            resolved: decision.resolved,
            pending_live_commit,
            status,
            reason: decision.reason.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PlanReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fitq2: Option<fitq2::Inventory>,
    /// The checkpoint that supplies tensors the planned one does not store (V4.1 Engram tables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion: Option<cuteafd_loader_placement::plan::checkpoint::CompanionSource>,
    pub fp8_prefill: Vec<fp8_prefill::Resolution>,
    /// `EXL3_DECODE` as this plan resolved it, for a family that can decode in int8.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exl3_decode: Option<cuteafd_loader_placement::plan::fitq_decode::Decision>,
    pub mapped_placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    /// Offline V4.1 HostCache placement decision (`None` for non-V4.1 or unlaid-out reports).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_cache_placement: Option<PlannedHostCachePlacement>,
    /// Offline V4.1 Engram placement decision (`None` for non-V4.1 or unlaid-out reports).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engram_placement: Option<PlannedEngramPlacement>,
    /// Structured `[UNQUALIFIED_WORK]` warnings for the resolved plan, emitted once by the CLI
    /// caller after candidate selection completes (never inside speculative multi-world loops).
    #[serde(skip)]
    pub unqualified_work_warnings: Vec<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    /// Offline V4.1 Spark RemoteArena admission plan derived from shared `v41_spark_leftover_bytes`.
    #[serde(skip)]
    pub spark_remote_arena_plan: Option<cuteafd_core::remote_arena::SparkRemoteArenaPlan>,
    /// Per-rank Spark leftover bytes fed into V4.1 RemoteArena planning.
    #[serde(skip)]
    pub spark_leftover_bytes: Option<Vec<u64>>,
    /// Coordinator-host admission including estimated owner bounds, separate from mapped-scale preload.
    pub host_budget_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_ledger: Option<cuteafd_core::memory_layout::HostLayout>,
    /// Already solved startup and resident totals; never a second admission.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase_ledger: Option<SolvedPhaseLedger>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission_timing: Option<AdmissionTiming>,
    pub attention_placement: cuteafd_loader_placement::placement::AttentionPlacement,
    /// The routed-expert weight budget per Spark rank this plan used
    /// (explicit, or the family's default).
    pub spark_budget_bytes: u64,
    /// What the caller asked for (None: auto); families whose solver resolves
    /// auto itself (GLM 5.3) take this rather than the resolved default.
    #[serde(skip)]
    pub requested_attention: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
    pub vision: MediaMode,
    pub audio: MediaMode,
    pub disabled_media_bytes: u64,
    pub encoder: Option<encoder::EncoderPlacement>,
    #[serde(skip)]
    pub vision_attention_label: Option<&'static str>,
    pub audio_encoder: Option<encoder::EncoderPlacement>,
    pub encoder_plan_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_plan: Option<sidecar::SidecarPlan>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sidecar_plan_hash: String,
    /// Qualified family ceiling in merged image rows, even when vision is off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_image_tokens: Option<usize>,
    pub snapshot: String,
    pub family: Option<String>,
    pub architectures: Vec<String>,
    /// The checkpoint's ModelOpt quantization metadata (hf_quant_config.json /
    /// config.json), summarized; every weight was checked against it.
    pub quantization: Option<String>,
    /// Checkpoint declarations, before optional measured precision optimizations.
    pub module_numerics: BTreeMap<String, cuteafd_loader_placement::plan::checkpoint::ModuleNumerics>,
    /// Effective launcher defaults, not claims about overrides on a running server.
    pub precision_optimizations: Vec<String>,
    /// Named deviations that still need a native arithmetic kernel.
    pub numerics_deviations: Vec<String>,
    pub runtime: Option<RuntimeStatus>,
    /// Successful native runtime-owner admission, never inferred from inventory layouts.
    #[serde(skip)]
    pub native_serving_admitted: bool,
    /// Sizing-only placement succeeded without enabling serving launch.
    #[serde(skip)]
    pub sizing_admitted: bool,
    /// Why the family's runtime refuses this configuration, when it does.
    pub config_error: Option<String>,
    pub spec: Option<ModelSpec>,
    /// Canonical target cache storage, separate from the weight-only verdict.
    /// Complete serving admission also needs actual loaded representations,
    /// modules/workspaces, prefix marks and optional drafter reservations.
    pub cache_requirements: Option<crate::serving_capacity::CacheRequirements>,
    pub components: Vec<ComponentPlan>,
    pub unclassified: Vec<String>,
    pub missing_shards: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub role_readiness: Vec<RoleReadiness>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unneeded_missing_shards: Vec<String>,
    pub bytes_by_owner: BTreeMap<String, u64>,
    pub placement: ExpertPlacement,
    /// Spark ranks of the placement (0: local-only).
    pub spark_ranks: usize,
    /// A single diagnostic when an unspecified Spark count falls back.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spark_count_warning: Option<String>,
    /// Policy refusal, distinct from absent executable packages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spark_range_refusal: Option<spark_range::RangeRefusal>,
    /// Resolved retained prefill span, not the row count of an individual unit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_span_rows: Option<u64>,
    /// Family-resolved rows per unit; never inferred from the retained span.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_unit_rows: Option<u64>,
    /// Family-resolved units in flight on each transport.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_waves: Option<u64>,
    /// The admitted pool's RTX expert layers and the pool the same solve
    /// admits with none onboarded (bench cards read both beside the pool).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onboard_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_pool_tokens_no_onboard: Option<u64>,
    /// Resolved decode views, independent of prefill units in flight.
    pub decode_lanes: u8,
    /// Resolved per-lane verify-row budget (`DECODE_ROWS`, default 64).
    pub decode_rows: u32,
    /// Resolved attention QK/PV precision (`ATTENTION_PRECISION`); absent without a family.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_precision: Option<attention_precision::Resolved>,
    /// This layout captures CUDA graphs whose kernel nodes run on more than
    /// one coordinator GPU (a fork onto the peer's stream inside one capture).
    /// Declared by the family layout that builds such graphs. Launch tooling
    /// reads it: nsys node-level graph tracing faults on these graphs (#2094).
    pub cross_device_graph_kernels: bool,
    /// Solver-selected transport count, independent of units in flight.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_transports: Option<u64>,
    /// The shared prefill reserve the units split (8192, or the largest
    /// standard reserve that fits the card); `None` when pinned explicitly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_reserve_rows: Option<u64>,
    /// The package and layouts that serve this checkpoint's routed experts.
    pub experts: Option<ExpertContract>,
    /// Whether this build has a layout for the requested placement.
    pub placement_supported: bool,
    /// Fewest Spark ranks with a package layout whose budget holds every
    /// routed expert, if any does.
    pub min_spark_ranks: Option<usize>,
    /// Share of the routed-expert bytes the widest Spark rank holds: ranks
    /// own whole blocks of the intermediate (TP6 of 2048: 3 of 16).
    pub spark_rank_share: f64,
    pub fits: bool,
    /// Family and routed-expert layers for the launch scripts.
    pub launch: Option<spec::LaunchDescription>,
    /// Where the expert service read the routed EXL3 storage layout from.
    pub expert_storage: Option<cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource>,
    pub hints: Vec<Hint>,
    /// GLM Flash KDA replay-record storage (`own` or `shared`) resolved by the planner.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_records: Option<&'static str>,
    /// Qwen's automatic native MTP choice, charged by the same plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculator: Option<&'static str>,
    /// Per-device memory layout, when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_layout: Option<cuteafd_core::memory_layout::MemoryLayout>,
    /// Earlier-start card memory summary, populated only when `--card-memory-sample` is supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_memory_sample: Option<String>,
    /// `placement::reserve::untabled_baseline` this plan counted per card.
    #[serde(skip)]
    pub untabled_baseline_bytes: u64,
    /// One line per device from the memory policy (`placement::reserve::layout_lines`):
    /// the cap, weights, workspaces, named reserve components and KV target/min/max.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub memory_policy_lines: Vec<String>,
    /// Offline solver result; runtime admission still samples live resources.
    #[serde(skip)]
    pub solver_placement: Option<cuteafd_loader_placement::placement::Placement>,
    /// Exact remote layers from a family-specific solver without a generic Placement.
    /// None means no such solved ownership, not an empty expert set.
    #[serde(skip)]
    pub solved_spark_expert_layers: Option<Vec<u32>>,
    /// Resolved GLM Flash drafter placement, including automatic comparisons.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tp2_dflash: Option<bool>,
}

impl PlanReport {
    pub fn spark_expert_layers(&self) -> Vec<u32> {
        if let Some(layers) = &self.solved_spark_expert_layers {
            layers.clone()
        } else if let Some(placement) = &self.solver_placement {
            placement.layers.iter().enumerate().filter_map(|(layer, home)|
                (home.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer as u32)).collect()
        } else if self.placement == ExpertPlacement::Local || self.spark_ranks == 0
            || self.spec.as_ref().is_some_and(|spec| spec.moe.is_none()) {
            // A dense model has no experts to place, even beside media-only Spark ranks.
            Vec::new()
        } else {
            // Failed or shape-only reports have no solved ownership to narrow.
            let first = self.launch.as_ref().map_or(0, |launch| launch.first_expert_layer);
            let end = self.launch.as_ref().and_then(|launch| launch.last_expert_layer.map(|l| l + 1))
                .or_else(|| self.spec.as_ref().map(|spec| spec.layers.len())).unwrap_or(first);
            (first..end).map(|layer| layer as u32).collect()
        }
    }

    pub fn spark_expert_world(&self) -> usize {
        if self.spark_expert_layers().is_empty() { 0 } else { self.spark_ranks }
    }

    pub fn refuse_placement(&mut self, what: String, how: impl Into<String>) {
        self.fits = false;
        self.placement_supported = false;
        self.hints.push(Hint { what, how: how.into() });
    }

    /// Say which towers `auto` turned off for lack of memory. An explicit placement without room is a refusal instead.
    /// The requested mode is no guide: some layouts set it to off along with the tower.
    fn hint_declined_towers(&mut self) {
        if !self.fits || !self.placement_supported { return; }
        for (option, tower) in [("VISION", &self.encoder), ("AUDIO", &self.audio_encoder)] {
            if let Some(tower) = tower.as_ref().filter(|tower| tower.turned_off()) {
                self.hints.push(tower.auto_off_hint(option));
            }
        }
    }

    pub fn executable(&self) -> bool { self.launchable(false) }

    pub fn wip_launchable(&self) -> bool { self.launchable(true) }

    /// Emits any structured `[UNQUALIFIED_WORK]` warnings attached to a placement-admitted report.
    ///
    /// Invoke once on the final selected report (never inside speculative candidate loops such as
    /// `spark_ranges` or `plan_spark_count`).
    pub fn emit_unqualified_work_warnings(&self) {
        if !self.placement_supported {
            return;
        }
        for warning in &self.unqualified_work_warnings {
            warning.emit();
        }
    }

    fn launchable(&self, wip: bool) -> bool {
        let planned = wip && self.runtime == Some(RuntimeStatus::Planned) && self.native_serving_admitted;
        // A layout sized without a serving path (Ergo without Sparks) never launches.
        let sizing_only = self.sizing_admitted && !self.native_serving_admitted;
        (self.runtime != Some(RuntimeStatus::Planned) || planned)
            && !sizing_only
            && self.family.is_some()
            && self.config_error.is_none()
            && self.missing_shards.is_empty()
            && self.role_readiness.iter().all(|role| role.unavailable.is_empty())
            && self.unclassified.is_empty()
            && self.components.iter().all(|c| matches!(c.status, Status::Ready | Status::Unused | Status::Disabled)
                || (planned && c.status == Status::Planned && c.rejected == 0))
            && self.placement_supported
            && self.fits
    }
}

#[derive(Debug, Clone)]
pub struct PlanOptions {
    pub lfm3_kv: cuteafd_loader_placement::family_options::Lfm3KvFormats,
    /// Test-support fact for inventory-only plans; never a CLI/config key.
    #[cfg(any(test, feature = "test-support"))]
    pub inventory_host_memory: Option<(u64, u64)>,
    #[cfg(any(test, feature = "test-support"))]
    pub inventory_workspace_manifest: Option<std::path::PathBuf>,
    pub fp8_prefill: fp8_prefill::Policy,
    /// `EXL3_PREFILL` of a plan without a `layout`, whose own `fitq_prefill` applies otherwise.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// `EXL3_DECODE`, likewise.
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    /// None preserves each family's qualified decode-view default.
    pub decode_lanes: Option<u8>,
    /// None (`auto`) resolves to 64 verify rows per lane.
    pub decode_rows: Option<u32>,
    /// Explicit `DRAFT_LENGTH` bound for `DECODE_ROWS` validation; None uses the family's native draft block.
    pub draft_length: Option<u32>,
    pub attention_precision: attention_precision::AttentionPrecision,
    /// Host RAM preload policy for mapped tables: `Auto` (default: 8 GiB cap for
    /// separate split per-row scales when local, host has >= 64 GB RAM installed
    /// (`MemTotal >= 60 GiB`), and scales fit after fixed host owners and local
    /// host cache) or an explicit byte cap (`CapBytes(0)` keeps all mapped;
    /// positive cap takes every table when all fit, else separate per-row scales).
    pub mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
    /// Available host budget override for offline planning; live cgroup-aware sample otherwise.
    pub mapped_scale_host_budget_bytes: Option<u64>,
    /// Resolved target-checkpoint draft ownership; absent keeps family defaults.
    pub draft_ownership: Option<spec::DraftOwnership>,
    /// Resolve qualified Qwen MTP from each candidate's admitted expert world.
    pub qwen_auto_mtp: bool,
    pub attention_placement: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
    pub vision: MediaMode,
    pub audio: MediaMode,
    pub placement: ExpertPlacement,
    /// Routed-expert bytes one Spark rank may hold (weights only); `None`
    /// takes the family's default (`FamilyModel::spark_budget_bytes`).
    pub spark_budget_bytes: Option<u64>,
    /// Weight bytes the coordinator GPU may hold (its own tensors, plus every
    /// routed expert in the local-only placement).
    pub coordinator_budget_bytes: u64,
    /// Per-GPU storage ceiling for admission without a complete memory layout;
    /// independent of the resident-weight cap above.
    pub coordinator_gpu_budget_bytes: u64,
    /// Also lay out every device's memory (`plan --layout`).
    pub layout: Option<layout::LayoutOptions>,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            lfm3_kv: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            inventory_host_memory: None,
            #[cfg(any(test, feature = "test-support"))]
            inventory_workspace_manifest: None,
            fp8_prefill: Default::default(),
            fitq_prefill: Default::default(),
            fitq_decode: Default::default(),
            decode_lanes: None,
            decode_rows: None,
            draft_length: None,
            attention_precision: Default::default(),
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto,
            mapped_scale_host_budget_bytes: None,
            draft_ownership: None,
            qwen_auto_mtp: false,
            attention_placement: None,
            vision: MediaMode::Auto,
            audio: MediaMode::Auto,
            placement: ExpertPlacement::Sparks { ranks: 6 },
            spark_budget_bytes: None,
            coordinator_budget_bytes: cuteafd_loader_placement::placement::ResidentWeights::DEFAULT_LIMIT.0,
            coordinator_gpu_budget_bytes: cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            layout: None,
        }
    }
}

impl PlanOptions {
    fn inventory_layout(&self) -> layout::LayoutOptions {
        #[allow(unused_mut)]
        let mut layout = layout::LayoutOptions { fitq_prefill: self.fitq_prefill, fitq_decode: self.fitq_decode,
            ..Default::default() };
        #[cfg(any(test, feature = "test-support"))]
        if let Some(memory) = self.inventory_host_memory { layout.host_memory = Some(memory); }
        #[cfg(any(test, feature = "test-support"))]
        { layout.workspace_manifest = self.inventory_workspace_manifest.clone(); }
        layout
    }

    /// An explicit Spark ceiling applies to the complete layout as well as
    /// weights. Unset uses the per-host idle MemAvailable inventory.
    pub fn apply_spark_budget(&mut self) {
        if let (Some(bytes), Some(layout)) = (self.spark_budget_bytes, &mut self.layout) {
            layout.spark_bytes = bytes;
            layout.spark_allocation_budget_bytes = Some(bytes);
        }
    }

    /// Rejects counts outside the shared world ceiling and empty budgets.
    /// Zero is the local-only placement.
    pub fn validate(&self) -> Result<(), PlanError> {
        if self.decode_lanes.is_some_and(|lanes| !(1..=2).contains(&lanes)) {
            return Err(PlanError::InvalidOption { option: "--decode-lanes", reason: "must be 1 or 2".into() });
        }
        if let ExpertPlacement::Sparks { ranks } = self.placement {
            if !(1..=cuteafd_core::MAX_SPARK_WORLD).contains(&ranks) {
                return Err(PlanError::InvalidOption {
                    option: "spark ranks",
                    reason: format!("{ranks}: the expert transport runs 1 through 8 Spark ranks \
                        (0 places every routed expert on the coordinator)"),
                });
            }
        }
        if self.spark_budget_bytes == Some(0) {
            return Err(PlanError::InvalidOption { option: "Spark budget", reason: "must be positive".into() });
        }
        for (option, bytes) in [
            ("coordinator weight budget", self.coordinator_budget_bytes),
            ("coordinator GPU budget", self.coordinator_gpu_budget_bytes),
        ] {
            if bytes == 0 {
                return Err(PlanError::InvalidOption { option, reason: "must be positive".into() });
            }
        }
        Ok(())
    }
}

/// CLI/config setting for `MAPPED_SCALE_PRELOAD_GIB` / `--mapped-scale-preload-gib`:
/// `auto` (default) or an explicit non-negative finite GiB cap (`0` disables preload).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ScalePreloadSetting {
    #[default]
    Auto,
    Gib(f64),
}

impl ScalePreloadSetting {
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn is_explicit_nonzero(self) -> bool {
        matches!(self, Self::Gib(gib) if gib > 0.0)
    }

    pub fn to_policy(
        self,
    ) -> Result<cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy, PlanError> {
        match self {
            Self::Auto => Ok(cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto),
            Self::Gib(gib) => mapped_scale_preload_bytes(gib)
                .map(cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes),
        }
    }
}

impl std::str::FromStr for ScalePreloadSetting {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let gib: f64 = trimmed.parse::<f64>().map_err(|error| {
            format!("must be 'auto' or a non-negative finite GiB value ({error})")
        })?;
        mapped_scale_preload_bytes(gib).map_err(|error| error.to_string())?;
        Ok(Self::Gib(gib))
    }
}

impl std::fmt::Display for ScalePreloadSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Gib(gib) => write!(f, "{gib}"),
        }
    }
}

/// A scale preload cap accepts zero to disable it, unlike device budgets.
pub fn mapped_scale_preload_bytes(gib: f64) -> Result<u64, PlanError> {
    if gib == 0.0 && !gib.is_sign_negative() {
        Ok(0)
    } else {
        budget_bytes("--mapped-scale-preload-gib", gib)
    }
}


impl PlanOptions {
    pub fn spark_capacities(&self, ranks: usize) -> Vec<u64> {
        if let Some(bytes) = self.spark_budget_bytes { return vec![bytes; ranks]; }
        self.layout.as_ref().cloned().unwrap_or_default().spark_capacities(ranks)
    }

    /// Display/header upper bound only; the complete layout admits each rank.
    pub fn maximum_spark_capacity(&self) -> u64 {
        self.spark_capacities(self.placement.spark_ranks()).into_iter().max().unwrap_or(0)
    }
}

/// `gib` as bytes: a finite, positive number of GiB that fits in u64.
pub fn budget_bytes(option: &'static str, gib: f64) -> Result<u64, PlanError> {
    let bytes = gib * GIB;
    if !gib.is_finite() || gib <= 0.0 || bytes < 1.0 || bytes >= u64::MAX as f64 {
        return Err(PlanError::InvalidOption { option, reason: format!("{gib} GiB is not a finite positive size") });
    }
    Ok(bytes as u64)
}

fn owner_for(component: Component) -> Owner {
    match component {
        Component::RoutedExpert => Owner::SparkSliced,
        Component::MappedTable => Owner::HostMapped,
        _ => Owner::Rtx,
    }
}

pub fn precision_optimizations(family: &str, options: &PlanOptions) -> Vec<String> {
    let mut active = Vec::new();
    match family {
        "glm5" => {
            if !options.layout.as_ref().is_some_and(|layout| layout.glm5_drafter_disabled || layout.glm5_draft_bf16) {
                active.push("external drafter: FP8 weights (existing launcher default)".into());
            }
        }
        "glm5_flash" => {
            let repr = options.layout.as_ref().map(|layout| layout.glmf_representation).unwrap_or_default();

            if repr.kda_fp8 { active.push("KDA projections: explicit row-K128 FP8 weights".into()); }
            match repr.head {
                cuteafd_loader_placement::family_options::GlmfHeadFormat::Auto =>
                    active.push("head: auto (checkpoint BF16; native head unchanged)".into()),
                cuteafd_loader_placement::family_options::GlmfHeadFormat::Fp8 =>
                    active.push("head: row-K128 FP8 weights".into()),
                cuteafd_loader_placement::family_options::GlmfHeadFormat::Packed =>
                    active.push("head: exact 12-bit copy of the BF16 weights (target logits exact; drafter reads its coarse plane)".into()),
                cuteafd_loader_placement::family_options::GlmfHeadFormat::Bf16 => {}
            }
            if !options.layout.as_ref().is_some_and(|layout| layout.glmf_drafter_disabled) {
                active.push("external drafter: FP8 weights and W8A8 draft linear (existing launcher default)".into());
            }
        }
        "qwen4" => {
            if options.layout.as_ref().is_some_and(|layout| layout.qwen_representation.fp8_head) {
                active.push("target/MTP shared head: explicit FP8 weights".into());
            }
        }
        _ => {}
    }
    active
}

pub fn numerics_deviations(family: &str, modules: &BTreeMap<String, cuteafd_loader_placement::plan::checkpoint::ModuleNumerics>) -> Vec<String> {
    if family == "qwen4" && modules.iter().any(|(name, numerics)|
        name.starts_with("mtp.layers.") && name.contains(".mlp.experts.")
            && *numerics == cuteafd_loader_placement::plan::checkpoint::ModuleNumerics::W8A8) {
        vec!["Qwen MTP experts: deviation from declared W8A8, kernel pending; existing FP8 expert path retained (both-projection dynamic K128 W8A8 is a named follow-up)".into()]
    } else { Vec::new() }
}

/// Exclusive elapsed phases for one plan, including first-use metadata work.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlanTimings {
    pub open: Duration,
    pub catalog: Duration,
    pub report: Duration,
    pub layout: Duration,
    pub admission: Duration,
}

impl PlanTimings {
    pub fn total(self) -> Duration { self.open + self.catalog + self.report + self.layout + self.admission }
}

#[derive(Default)]
pub struct PhaseCounters { pub catalog: AtomicU64, pub layout: AtomicU64, pub admission: AtomicU64 }
impl PhaseCounters {
    fn snapshot(&self) -> [u64; 3] {
        [&self.catalog, &self.layout, &self.admission].map(|counter| counter.load(Ordering::Relaxed))
    }
}

pub struct PhaseTimer<'a> { start: Instant, counter: &'a AtomicU64, nested: Vec<(&'a AtomicU64, u64)> }
impl<'a> PhaseTimer<'a> {
    pub fn new(counter: &'a AtomicU64, nested: &[&'a AtomicU64]) -> Self {
        Self { start: Instant::now(), counter,
            nested: nested.iter().map(|counter| (*counter, counter.load(Ordering::Relaxed))).collect() }
    }
}
impl Drop for PhaseTimer<'_> {
    fn drop(&mut self) {
        let nested = self.nested.iter().map(|(counter, before)| counter.load(Ordering::Relaxed).saturating_sub(*before)).sum::<u64>();
        self.counter.fetch_add((self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64).saturating_sub(nested), Ordering::Relaxed);
    }
}

/// A checkpoint opened once, with its routed-expert catalog initialized on first use.
/// Reuse an input when evaluating multiple layouts over the same snapshot and
/// installed artifact set. Manifest paths are snapshotted on first read; create a
/// new input after replacing artifacts, including after a WIP slot rebuild.
pub struct PlanInput {
    checkpoint: Checkpoint,
    families: &'static [&'static dyn Family],
    header_validation: Option<Result<(), String>>,
    open_time: Duration,
    open_reported: AtomicBool,
    pub phases: PhaseCounters,
    /// The routed-expert catalog, read on first use.
    catalog: OnceLock<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>>,
    pub manifests: ManifestCache,
    /// Source headers do not change when placement searches worlds or prefill shapes.
    pub native_spark_headers: OnceLock<Vec<OnceLock<Result<(), String>>>>,
    pub module_numerics: OnceLock<anyhow::Result<BTreeMap<String, cuteafd_loader_placement::plan::checkpoint::ModuleNumerics>>>,
    pub modelopt: OnceLock<Result<Option<cuteafd_loader_placement::formats::modelopt::ModelOpt>, cuteafd_loader_placement::formats::modelopt::ModelOptError>>,
    pub model: OnceLock<Result<Box<dyn FamilyModel>, ConfigError>>,
    pub census: OnceLock<ReportCensus>,
}

type GlobalManifestSlots<T> =
    OnceLock<Mutex<std::collections::HashMap<std::path::PathBuf, Arc<Mutex<Option<Arc<T>>>>>>>;

fn global_manifest_slot<T>(map: &GlobalManifestSlots<T>, path: &Path) -> Arc<Mutex<Option<Arc<T>>>> {
    let mut guard = map.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(guard.entry(path.to_path_buf()).or_insert_with(|| Arc::new(Mutex::new(None))))
}

/// Immutable installed artifacts are shared across every candidate of one input.
#[derive(Default)]
pub struct ManifestCache {
    values: Mutex<BTreeMap<std::path::PathBuf, Result<Arc<serde_json::Value>, String>>>,
    programs: Mutex<BTreeMap<std::path::PathBuf, Result<Arc<cuteafd_loader_placement::placement::inventory::ProgramsManifest>, String>>>,
    #[cfg(any(test, feature = "test-support"))]
    pub program_parses: Mutex<BTreeMap<std::path::PathBuf, usize>>,
    #[cfg(any(test, feature = "test-support"))]
    pub parses: Mutex<BTreeMap<std::path::PathBuf, usize>>,
}

impl ManifestCache {
    /// Immutable installed `CUTEAFD_DEPLOYMENT_TEST_PROGRAMS` manifest can be shared
    /// read-only across `PlanInput` instances inside a test process. Temp files and
    /// arbitrary paths stay strictly per-`PlanInput` so mutation tests observe every change.
    fn immutable_installed_programs(path: &Path) -> bool {
        cfg!(any(test, feature = "test-support"))
            && std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
                .is_some_and(|env_path| Path::new(&env_path) == path)
    }

    fn programs(&self, path: &Path) -> anyhow::Result<Arc<cuteafd_loader_placement::placement::inventory::ProgramsManifest>> {
        self.programs_with_global(path, Self::immutable_installed_programs(path))
    }

    pub fn programs_with_global(&self, path: &Path, use_global: bool) -> anyhow::Result<Arc<cuteafd_loader_placement::placement::inventory::ProgramsManifest>> {
        let mut programs = self.programs.lock().expect("plan typed manifest cache poisoned");
        match programs.entry(path.to_path_buf()).or_insert_with(|| {
            if use_global {
                static GLOBAL_PROGRAMS: GlobalManifestSlots<cuteafd_loader_placement::placement::inventory::ProgramsManifest> = OnceLock::new();
                let slot = global_manifest_slot(&GLOBAL_PROGRAMS, path);
                let mut entry = slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(cached) = entry.as_ref() {
                    return Ok(Arc::clone(cached));
                }
                #[cfg(any(test, feature = "test-support"))]
                { *self.program_parses.lock().unwrap().entry(path.to_path_buf()).or_default() += 1; }
                let built = self.read_with_global(path, true)
                    .and_then(|value| cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(&value))
                    .map(Arc::new)
                    .map_err(|error| format!("{}: {error:#}", path.display()));
                if let Ok(ref parsed) = built {
                    *entry = Some(Arc::clone(parsed));
                }
                return built;
            }
            #[cfg(any(test, feature = "test-support"))]
            { *self.program_parses.lock().unwrap().entry(path.to_path_buf()).or_default() += 1; }
            self.read_with_global(path, false)
                .and_then(|value| cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(&value))
                .map(Arc::new)
                .map_err(|error| format!("{}: {error:#}", path.display()))
        }) {
            Ok(value) => Ok(Arc::clone(value)),
            Err(error) => Err(anyhow::anyhow!("{error}")),
        }
    }

    fn read(&self, path: &Path) -> anyhow::Result<Arc<serde_json::Value>> {
        self.read_with_global(path, Self::immutable_installed_programs(path))
    }

    pub fn read_with_global(&self, path: &Path, use_global: bool) -> anyhow::Result<Arc<serde_json::Value>> {
        use anyhow::Context;
        let mut values = self.values.lock().expect("plan manifest cache poisoned");
        match values.entry(path.to_path_buf()).or_insert_with(|| {
            if use_global {
                static GLOBAL_VALUES: GlobalManifestSlots<serde_json::Value> = OnceLock::new();
                let slot = global_manifest_slot(&GLOBAL_VALUES, path);
                let mut entry = slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(cached) = entry.as_ref() {
                    return Ok(Arc::clone(cached));
                }
                #[cfg(any(test, feature = "test-support"))]
                { *self.parses.lock().unwrap().entry(path.to_path_buf()).or_default() += 1; }
                let built = (|| -> anyhow::Result<_> {
                    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
                    Ok(Arc::new(serde_json::from_slice(&bytes)
                        .with_context(|| format!("parse {}", path.display()))?))
                })().map_err(|error| format!("{error:#}"));
                if let Ok(ref parsed) = built {
                    *entry = Some(Arc::clone(parsed));
                }
                return built;
            }
            #[cfg(any(test, feature = "test-support"))]
            { *self.parses.lock().unwrap().entry(path.to_path_buf()).or_default() += 1; }
            (|| -> anyhow::Result<_> {
                let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
                Ok(Arc::new(serde_json::from_slice(&bytes)
                    .with_context(|| format!("parse {}", path.display()))?))
            })().map_err(|error| format!("{error:#}"))
        }) {
            Ok(value) => Ok(Arc::clone(value)),
            Err(error) => Err(anyhow::anyhow!("{error}")),
        }
    }
}

// Only checkpoint facts live here. Ownership, media policy and all admission
// decisions are resolved again for each candidate over this input.
#[derive(Default)]
pub struct ReportCensus {
    components: BTreeMap<Component, ComponentCensus>,
    unclassified: Vec<String>,
    mapped_names: usize,
    mapped_only: Option<cuteafd_loader_io::formats::mapped_preload::MappedPlacement>,
    scales: usize,
    scale_bytes: u64,
    table_bytes: u64,
    routed_operands: BTreeMap<String, QuantOperand>,
}

#[derive(Default)]
struct ComponentCensus {
    tensors: usize,
    groups: usize,
    source_bytes: u64,
    formats: BTreeMap<String, usize>,
    rejected: usize,
    rejections: Vec<Rejection>,
}

impl PlanInput {
    pub fn open_with_families(snapshot: &Path, families: &'static [&'static dyn Family]) -> anyhow::Result<Self> {
        Self::open_view_with_families(
            &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?,
            families,
        )
    }

    pub fn open_view_with_families(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        families: &'static [&'static dyn Family],
    ) -> anyhow::Result<Self> {
        let start = Instant::now();
        // A V4.1 EXL3 checkpoint plans with its Engram source; a caller that resolved one attached it.
        let view = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::with_engram_source(view.clone(), None)?;
        let (checkpoint, validation) = Checkpoint::open_view_with_header_validation(&view)?;
        Ok(Self { checkpoint, families, header_validation: Some(validation), catalog: OnceLock::new(), manifests: ManifestCache::default(),
            open_time: start.elapsed(), open_reported: AtomicBool::new(false), phases: PhaseCounters::default(),
            native_spark_headers: OnceLock::new(), module_numerics: OnceLock::new(),
            modelopt: OnceLock::new(), model: OnceLock::new(), census: OnceLock::new() })
    }

    pub fn from_checkpoint_with_families(
        checkpoint: Checkpoint,
        families: &'static [&'static dyn Family],
    ) -> Self {
        Self { checkpoint, families, header_validation: None, catalog: OnceLock::new(), manifests: ManifestCache::default(),
            open_time: Duration::ZERO, open_reported: AtomicBool::new(false), phases: PhaseCounters::default(),
            native_spark_headers: OnceLock::new(), module_numerics: OnceLock::new(),
            modelopt: OnceLock::new(), model: OnceLock::new(), census: OnceLock::new() }
    }

    pub fn family(&self) -> Option<&'static dyn Family> {
        self.families.iter().copied().find(|family| family.detect(&self.checkpoint))
    }

    pub fn families(&self) -> &'static [&'static dyn Family] {
        self.families
    }

    pub fn manifest(&self, path: &Path) -> anyhow::Result<Arc<serde_json::Value>> {
        self.manifests.read(path)
    }

    /// Native projection metadata is parsed once per immutable artifact path,
    /// including failures, alongside the raw manifest cache used by other exports.
    pub fn programs_manifest(&self, path: &Path) -> anyhow::Result<Arc<cuteafd_loader_placement::placement::inventory::ProgramsManifest>> {
        self.manifests.programs(path)
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// The routed-expert catalog of this checkpoint, read on first call and
    /// kept for the lifetime of the input. Families that stage no routed
    /// experts never ask for it, so no read happens for them.
    pub fn expert_catalog(&self) -> anyhow::Result<&cuteafd_loader_placement::OfficialV41Catalog> {
        match self.catalog.get_or_init(|| {
            let _timer = PhaseTimer::new(&self.phases.catalog, &[]);
            if let Some(validation) = &self.header_validation {
                expert_catalog::expert_catalog_from_checkpoint_with_families(
                    &self.checkpoint,
                    validation,
                    self.families,
                )
            } else {
                match &self.checkpoint.view {
                    Some(view) => expert_catalog::read_expert_catalog_view_with_families(
                        view,
                        self.families,
                    ),
                    None => expert_catalog::read_expert_catalog_with_families_snapshot(
                        &self.checkpoint.snapshot,
                        self.families,
                    ),
                }
            }
        }) {
            Ok(catalog) => Ok(catalog),
            Err(error) => Err(anyhow::anyhow!("{error:#}")),
        }
    }

    pub fn native_spark_resident(&self, working: &cuteafd_loader_placement::placement::SparkWorkingSet, rank: usize)
        -> anyhow::Result<Option<u64>> {
        use anyhow::Context;
        let catalog = self.expert_catalog()?;
        if catalog.fitq2().is_some() {
            return Ok(Some(catalog.fitq2_spark_arena_bytes(&working.spark_layers, working.spark_ranks, rank)?));
        }
        if !spark_executions::SparkBackend::for_catalog(catalog)?.is_native_census()
            || catalog.nvfp4().is_some() { return Ok(None); }
        if !working.selected_ranks().contains(&rank) { return Ok(Some(0)); }
        anyhow::ensure!(working.spark_layers.windows(2).all(|pair| pair[0] < pair[1]),
            "Spark layers must be sorted and unique");
        let shape = catalog.routed_experts();
        let headers = self.native_spark_headers.get_or_init(||
            (0..shape.layers).map(|_| OnceLock::new()).collect());
        let mut total = 0u64;
        for &layer in &working.spark_layers {
            let checked = headers.get(layer).context("Spark layer is outside routed checkpoint headers")?;
            if let Err(error) = checked.get_or_init(||
                catalog.validate_native_spark_layer(layer).map_err(|error| format!("{error:#}"))) {
                anyhow::bail!("{error}");
            }
            let shard = cuteafd_loader_placement::families::deepseek_v41::v41_expert_staging::V41BackboneTpGeometry::new(
                shape.intermediate, shape.hidden, layer, working.spark_ranks, rank)?;
            let logical = shard.intermediate_size();
            let stored = cuteafd_core::mxfp4_layouts::stored_width(shape.hidden, logical)
                .context("invalid native MXFP4 resident geometry")?;
            let bytes = if catalog.mxfp4_scale_codes() {
                cuteafd_loader_io::formats::scale_codes::expert_bytes(shape.experts as u64,
                    shape.hidden as u64, logical as u64).context("coded Spark residency overflow")?
            } else {
                cuteafd_loader_placement::placement::shared_helpers::v41_resident_bytes(shape.hidden as u64,
                    stored as u64, shape.experts as u64, false)?
            };
            total = total.checked_add(bytes).context("Spark resident sum overflow")?;
        }
        Ok(Some(total))
    }

    pub fn family_model(&self) -> Result<&dyn FamilyModel, ConfigError> {
        let family = self.family().ok_or_else(|| ConfigError("missing model family".into()))?;
        match self.model.get_or_init(|| family.open(&self.checkpoint).and_then(|mut model| {
            model.configure()?;
            Ok(model)
        })) {
            Ok(model) => Ok(model.as_ref()),
            Err(error) => Err(error.clone()),
        }
    }

    /// The plan for `options` over this checkpoint.
    pub fn plan(&self, options: &PlanOptions) -> Result<PlanReport, PlanError> {
        self.plan_with_timings(options).0
    }

    /// Resolve Spark-count candidates without reopening the CLI's preflight checkpoint.
    pub fn plan_spark_count(&self, options: &PlanOptions, available: usize,
        explicit: Option<usize>) -> Result<PlanReport, PlanError> {
        plan_spark_count_of(self, options, available, explicit)
    }

    /// Exclusive wall times; first-use checkpoint/catalog work is charged once.
    pub fn plan_with_timings(&self, options: &PlanOptions) -> (Result<PlanReport, PlanError>, PlanTimings) {
        self.with_timings(options, || plan_of(self, options))
    }

    pub fn with_timings<T>(&self, options: &PlanOptions, operation: impl FnOnce() -> T) -> (T, PlanTimings) {
        let before = self.phases.snapshot();
        let start = Instant::now();
        let result = operation();
        let elapsed = start.elapsed();
        let after = self.phases.snapshot();
        let [catalog, layout, admission] = std::array::from_fn(|i| Duration::from_nanos(after[i].saturating_sub(before[i])));
        let timings = PlanTimings {
            open: if self.open_reported.swap(true, Ordering::Relaxed) { Duration::ZERO } else { self.open_time },
            catalog, layout, admission, report: elapsed.saturating_sub(catalog + layout + admission),
        };
        tracing::info!(snapshot = %self.checkpoint.snapshot.display(), ranks = options.placement.spark_ranks(),
            open_s = timings.open.as_secs_f64(), catalog_s = timings.catalog.as_secs_f64(),
            report_s = timings.report.as_secs_f64(), layout_s = timings.layout.as_secs_f64(),
            admission_s = timings.admission.as_secs_f64(), "planner phase durations");
        (result, timings)
    }
}

/// Families with a planner adapter for expert swapping.
pub const EXPERT_SWAP_BOUNDARY_FAMILIES: [&str; 7] = ["glm5_flash", "glm54", "hy4_flash", "nemochonk", "ling33", "qwen4_moe", "deepseek_v41"];

/// Families whose card can compute experts of partially cached layers in prefill.
pub const EXPERT_PREFILL_ON_CARD_FAMILIES: [&str; 3] = ["nemochonk", "ling33", "glm54"];

fn check_expert_swap_boundary_family(
    family: &str,
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard,
    is_native_fitq2: bool,
) -> Option<(String, &'static str)> {
    if prefill_on_card != cuteafd_core::expert_cache::ExpertPrefillOnCard::None
        && !(EXPERT_PREFILL_ON_CARD_FAMILIES.contains(&family) && boundary.is_enabled())
    {
        return Some((
            format!("{family}: EXPERT_PREFILL_ON_CARD={prefill_on_card} needs NemoChonk, Ling-3.3-flash or GLM-5.4 with EXPERT_SWAP_BOUNDARY=static or on"),
            "Leave EXPERT_PREFILL_ON_CARD at none.",
        ));
    }
    if !boundary.is_enabled() {
        return None;
    }
    if !EXPERT_SWAP_BOUNDARY_FAMILIES.contains(&family) {
        return Some((
            format!(
                "{family}: EXPERT_SWAP_BOUNDARY={boundary} is currently supported only for GLM-5.3-Flash, GLM-5.4, Hy4-flash, NemoChonk, Ling-3.3-flash, Qwen4 MoE, and DeepSeek-V4.1-Flash FITQ 2.0 + Spark launches"
            ),
            "Set EXPERT_SWAP_BOUNDARY=off for this model family.",
        ));
    }
    if family == "deepseek_v41" && !is_native_fitq2 {
        return Some((
            format!(
                "deepseek_v41: EXPERT_SWAP_BOUNDARY={boundary} requires a native FITQ 2.0 slot-ABI checkpoint (FP8, NVFP4, and MC EXL3 checkpoints are not supported)"
            ),
            "Use a native FITQ 2.0 DeepSeek-V4.1-Flash checkpoint or set EXPERT_SWAP_BOUNDARY=off.",
        ));
    }
    if family == "qwen4_moe" && !is_native_fitq2 {
        return Some((
            format!(
                "qwen4_moe: EXPERT_SWAP_BOUNDARY={boundary} requires a native FITQ 2.0 slot-ABI checkpoint (FP8 and MC EXL3 checkpoints are not supported)"
            ),
            "Use a native FITQ 2.0 Qwen4 MoE checkpoint or set EXPERT_SWAP_BOUNDARY=off.",
        ));
    }
    if family == "nemochonk" && !is_native_fitq2 {
        return Some((
            format!(
                "nemochonk: EXPERT_SWAP_BOUNDARY={boundary} requires a native FITQ 2.0 checkpoint (non-FITQ 2.0 NemoChonk checkpoints are not supported)"
            ),
            "Use a native FITQ 2.0 NemoChonk checkpoint or set EXPERT_SWAP_BOUNDARY=off.",
        ));
    }
    None
}

pub fn family_layout(model: &dyn FamilyModel, input: &PlanInput, report: &mut PlanReport,
    options: &mut layout::LayoutOptions, requested: ExpertPlacement)
    -> anyhow::Result<cuteafd_core::memory_layout::MemoryLayout> {
    let _timer = PhaseTimer::new(&input.phases.layout, &[&input.phases.catalog]);
    for rank in 0..requested.spark_ranks() {
        if options.spark_capacity(rank) == 0 {
            report.refuse_placement(format!("missing idle MemAvailable measurement for Spark rank {rank}"),
                "Supply --spark-memory-cap or measured host inventory.");
            return Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0,
                waste: vec![], notes: vec![] });
        }
    }
    let family = report.family.as_deref().unwrap_or("unknown");
    let concurrency = options.resolved_concurrency(family);
    if let Err(error) = cuteafd_core::concurrency::validate(family, concurrency) {
        let reason = error.to_string();
        report.refuse_placement(reason.clone(), "Use a supported boot-time concurrency or add the named program capacity.");
        return Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![reason] });
    }
    let checkpoint = input.checkpoint();
    let codebook = cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&checkpoint.config);
    if let Err(error) = options.fitq_prefill.check_selected(&checkpoint.snapshot, family, codebook,
        checkpoint.view.as_ref().and_then(|view| view.declared_view())) {
        let reason = error.to_string();
        report.refuse_placement(reason.clone(), "Leave EXL3_PREFILL at auto or set it to exact.");
        return Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![reason] });
    }
    if let Err(error) = options.fitq_decode.check_checkpoint(&checkpoint.snapshot, family, codebook) {
        let reason = error.to_string();
        report.refuse_placement(reason.clone(), "Leave EXL3_DECODE at auto or set it to exact.");
        return Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![reason] });
    }
    let is_native_fitq2 = input
        .checkpoint()
        .view
        .as_ref()
        .is_some_and(|v| v.fitq2().is_some());
    if let Some((reason, how)) =
        check_expert_swap_boundary_family(family, options.expert_swap_boundary, options.expert_prefill_on_card, is_native_fitq2)
    {
        report.refuse_placement(reason.clone(), how);
        return Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![reason] });
    }
    if options.mimo_prefix_entries == u64::MAX {
        options.mimo_prefix_entries = cuteafd_core::concurrency::prefix_entries(concurrency);
    }
    if let Some(cache) = report.cache_requirements.as_mut() {
        cache.concurrency = u32::try_from(concurrency)?;
        cache.state_slots = u32::try_from(options.state_slots.unwrap_or(cuteafd_core::concurrency::state_slots(concurrency)))?;
    }
    let prior_admission = std::mem::take(&mut report.native_serving_admitted);
    let prior_sizing = std::mem::take(&mut report.sizing_admitted);
    match model.placement(input, report, options, requested) {
        Some(Ok(mut memory)) => {
            for device in &mut memory.devices {
                cuteafd_core::memory_layout::charge_spark_runtime(device)
                    .ok_or_else(|| anyhow::anyhow!("Spark arena reserve overflow"))?;
            }
            // Only this placement call may provide shape-specific admission;
            // prior deployment flags must not qualify an unsupported descriptor.
            report.native_serving_admitted |= model.native_serving_admission();
            Ok(memory)
        },
        Some(Err(error)) => {
            report.native_serving_admitted = prior_admission;
            report.sizing_admitted = prior_sizing;
            report.refuse_placement(format!("native placement refused: {error:#}"),
                "Supply the native exports and a shape supported by the family's executor.");
            Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0,
                waste: vec![], notes: vec![format!("native placement refused: {error:#}")] })
        }
        None => {
            report.native_serving_admitted = prior_admission;
            report.sizing_admitted = prior_sizing;
            let family = report.family.as_deref().unwrap_or("unknown");
            let drafter = matches!(family, "dflash2" | "dspark");
            let what = if drafter { format!("{family}: a drafter checkpoint has no memory layout of its own") }
                else { format!("{family}: no placement adapter in this build") };
            let how = if drafter {
                "Plan the target model with this snapshot as its drafter (--drafter-snapshot): the target's \
                    placement charges the drafter beside its own weights and KV pool.".to_string()
            } else {
                format!("Implement FamilyModel::placement for {family} (plan/families/), solving the same \
                    PlacementRequest its runtime admits, before claiming a memory layout.")
            };
            report.refuse_placement(what.clone(), how);
            Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![what] })
        }
    }
}

/// Native MTP presence comes from the checkpoint, independent of expert storage.
pub fn qwen_mtp_layers(config: &serde_json::Value) -> usize {
    config.get("text_config").unwrap_or(config)["mtp_num_hidden_layers"].as_u64()
        .and_then(|layers| usize::try_from(layers).ok()).unwrap_or(0)
}

fn plan_of(input: &PlanInput, options: &PlanOptions) -> Result<PlanReport, PlanError> {
    let mut resolved = options.clone();
    let selected = if options.layout.as_ref().is_none_or(|layout| layout.native_mtp_layers > 0)
        && qwen_mtp_layers(&input.checkpoint().config) > 0 { "mtp" } else { "off" };
    if options.qwen_auto_mtp {
        resolved.draft_ownership = Some(spec::DraftOwnership::selected("qwen4", selected));
    }
    let mut report = plan_unrestricted(input, &resolved)?;
    if report.fitq2.is_some() { return Ok(report); }
    if options.qwen_auto_mtp { report.speculator = Some(selected); }
    let _timer = PhaseTimer::new(&input.phases.admission, &[&input.phases.catalog, &input.phases.layout]);
    match spark_range::admit(input, options, &report) {
        Ok(()) => {},
        Err(PlanError::SparkRange(refusal)) => {
            report.placement_supported = false;
            report.hints.push(Hint { what: refusal.to_string(),
                how: "Choose a Spark count within the checkpoint's supported range.".into() });
            report.spark_range_refusal = Some(refusal);
        },
        Err(error) => return Err(error),
    }
    Ok(report)
}

pub fn empty_report(input: &PlanInput, options: &PlanOptions) -> anyhow::Result<PlanReport> {
    let checkpoint = input.checkpoint();
    Ok(PlanReport {
        fitq2: None,
        companion: checkpoint.view.as_ref().and_then(|view| view.companion()).map(|companion| companion.report()),
        fp8_prefill: Vec::new(),
        exl3_decode: None,
        mapped_placement: Default::default(),
        host_cache_placement: None,
        engram_placement: None,
        unqualified_work_warnings: Vec::new(),
        spark_remote_arena_plan: None,
        spark_leftover_bytes: None,
        host_budget_bytes: 0,
        host_ledger: None,
        phase_ledger: None,
        admission_timing: None,
        attention_placement: options.attention_placement.unwrap_or_default(),
        spark_budget_bytes: options.maximum_spark_capacity(),
        requested_attention: options.attention_placement,
        vision: options.vision,
        audio: resolve_audio_config(options.audio, &checkpoint.snapshot, &checkpoint.config)?,
        disabled_media_bytes: 0,
        encoder: None,
        vision_attention_label: None,
        audio_encoder: None,
        encoder_plan_hash: String::new(),
        sidecar_plan: None,
        sidecar_plan_hash: String::new(),
        max_image_tokens: None,
        snapshot: checkpoint.snapshot.display().to_string(),
        family: None,
        architectures: checkpoint.architectures(),
        quantization: None,
        // Native FITQ part names are arbitrary and can even end in ".weight".
        module_numerics: match input.module_numerics.get_or_init(|| {
            if checkpoint.view.as_ref().is_some_and(|v| v.fitq2().is_some()) {
                return Ok(BTreeMap::new());
            }
            checkpoint.declared_module_numerics()
        }) {
            Ok(numerics) => numerics.clone(),
            Err(error) => return Err(anyhow::anyhow!("{error:#}")),
        },
        precision_optimizations: Vec::new(),
        numerics_deviations: Vec::new(),
        runtime: None,
        native_serving_admitted: false,
        sizing_admitted: false,
        config_error: None,
        spec: None,
        cache_requirements: None,
        components: Vec::new(),
        unclassified: Vec::new(),
        missing_shards: checkpoint.missing_shards.clone(),
        role_readiness: Vec::new(),
        unneeded_missing_shards: Vec::new(),
        bytes_by_owner: BTreeMap::new(),
        placement: options.placement,
        spark_ranks: options.placement.spark_ranks(),
        spark_count_warning: None,
        spark_range_refusal: None,
        prefill_span_rows: None,
        prefill_unit_rows: None,
        prefill_waves: None,
        onboard_layers: None,
        max_pool_tokens_no_onboard: None,
        decode_lanes: 1,
        decode_rows: decode_rows::DEFAULT_DECODE_ROWS,
        attention_precision: None,
        cross_device_graph_kernels: false,
        prefill_transports: None,
        prefill_reserve_rows: None,
        experts: None,
        placement_supported: true,
        min_spark_ranks: None,
        spark_rank_share: 0.0,
        fits: true,
        launch: input.families().iter().find_map(|f| f.launch_description(&checkpoint.config).ok()),
        expert_storage: None,
        hints: Vec::new(),
        replay_records: None,
        speculator: None,
        memory_layout: None,
        card_memory_sample: None,
        untabled_baseline_bytes: 0,
        memory_policy_lines: Vec::new(),
        solver_placement: None,
        solved_spark_expert_layers: None,
        tp2_dflash: None,
    })
}

fn report_census(checkpoint: &Checkpoint, family: &dyn Family, model: &dyn FamilyModel,
    modelopt: Option<&cuteafd_loader_placement::formats::modelopt::ModelOpt>) -> ReportCensus {
    let spec = model.spec();
    if let Some(manifest) = checkpoint.view.as_ref().and_then(|v| v.fitq2()) {
        // Only validated dense-only families reach this census. Physical
        // part names are opaque, and an input sign bitset can be shared.
        use cuteafd_loader_io::formats::fitq2::Kind;
        let mut census = ReportCensus::default();
        let mut signs = BTreeSet::new();
        for (name, record) in &manifest.records {
            if record.kind == Kind::Signs { continue; }
            let Some(role) = family.classify(spec, name) else {
                census.unclassified.push(name.clone());
                continue;
            };
            let facts = census.components.entry(role.component).or_default();
            facts.groups += 1;
            facts.tensors += record.parts.len();
            facts.source_bytes += record.parts.values().map(|part| part.byte_length).sum::<u64>();
            let format = if let Kind::Linear { marker, sign_in } = &record.kind {
                if signs.insert(sign_in) {
                    let input = &manifest.records[sign_in];
                    facts.tensors += input.parts.len();
                    facts.source_bytes += input.parts.values().map(|part| part.byte_length).sum::<u64>();
                }
                format!("FITQ 2.0 ({marker})")
            } else { "BF16".into() };
            *facts.formats.entry(format).or_default() += 1;
        }
        return census;
    }
    let mut unclassified = Vec::new();
    // Classify every tensor, then group each component's tensors by stem: one
    // operand per logical weight, checked against the family's contract.
    let mut by_component: BTreeMap<Component, Vec<&cuteafd_loader_placement::plan::checkpoint::CheckpointTensor>> = BTreeMap::new();
    let mut roles: std::collections::HashMap<&str, TensorRole> = std::collections::HashMap::new();
    for tensor in &checkpoint.tensors {
        match family.classify(spec, &tensor.meta.name) {
            Some(role) => {
                roles.insert(cuteafd_loader_placement::plan::format::split_stem(&tensor.meta.name).0, role.clone());
                by_component.entry(role.component).or_default().push(tensor);
            }
            None => unclassified.push(tensor.meta.name.clone()),
        }
    }
    // Count logical random-read tensors, not storage shards or global scalars.
    let mapped_only = model.mapped_only_table_placement(checkpoint);
    let mapped = if mapped_only.is_some() { &[] } else {
        by_component.get(&Component::MappedTable).map(Vec::as_slice).unwrap_or(&[])
    };
    let mut names = BTreeSet::new();
    let mut scales = 0;
    let mut scale_bytes = 0;
    let mut table_bytes = 0;
    for tensor in mapped {
        let meta = &tensor.meta;
        if meta.shape.len() != 2 || meta.shape[0] <= 1 { continue }
        let (stem, suffix) = cuteafd_loader_placement::plan::format::split_stem(&meta.name);
        let suffix = if suffix.starts_with("strided_") { "strided" } else { suffix };
        if !matches!(suffix, "weight" | "scale" | "weight_scale" | "weight_scale_inv" | "strided") { continue }
        // Qwen splits one row space into shard_N tensors.
        let logical = stem.rsplit_once(".shard_").map_or(stem, |(prefix, _)| prefix);
        if names.insert((logical.to_owned(), suffix.to_owned())) && matches!(suffix, "scale" | "weight_scale" | "weight_scale_inv") {
            scales += 1;
        }
        if matches!(suffix, "scale" | "weight_scale" | "weight_scale_inv") { scale_bytes += meta.byte_length; }
        table_bytes += meta.byte_length;
    }
    // Rows join the scales only where the runtime preloads every table.
    let table_bytes = if model.mapped_table_preload() { table_bytes } else { 0 };
    let mut components = BTreeMap::new();
    // Routed-expert operands by label, for the placement contract.
    let mut routed_operands: BTreeMap<String, QuantOperand> = BTreeMap::new();
    for (component, tensors) in &by_component {
        let groups = cuteafd_loader_placement::plan::format::group_tensor_refs(tensors.iter().copied());
        let mut formats: BTreeMap<String, usize> = BTreeMap::new();
        let mut rejected = 0usize;
        let mut rejections = Vec::new();
        for (stem, members) in &groups {
            let role = roles.get(stem.as_str()).cloned().unwrap_or_else(|| TensorRole::new(*component));
            let verdict = match cuteafd_loader_placement::plan::format::detect(members) {
                Ok(mut operand) => {
                    let declared = modelopt.as_ref().map_or(Ok(()), |m| m.check(stem, &operand));
                    let accepted = declared.and_then(|()| model.accepts(&role, stem, &mut operand));
                    *formats.entry(operand.label()).or_default() += 1;
                    if accepted.is_ok() && *component == Component::RoutedExpert {
                        routed_operands.entry(operand.label()).or_insert(operand);
                    }
                    accepted.map_err(|reason| Rejection { tensor: stem.clone(), reason })
                }
                Err(malformed) => {
                    *formats.entry("malformed".into()).or_default() += 1;
                    Err(Rejection { tensor: malformed.tensor, reason: malformed.reason })
                }
            };
            if let Err(rejection) = verdict {
                rejected += 1;
                if rejections.len() < REJECTIONS_KEPT {
                    rejections.push(rejection);
                }
            }
        }
        components.insert(*component, ComponentCensus {
            tensors: tensors.len(), groups: groups.len(),
            source_bytes: tensors.iter().map(|tensor| tensor.meta.byte_length).sum(),
            formats, rejected, rejections,
        });
    }
    ReportCensus { components, unclassified, mapped_names: names.len(), mapped_only, scales,
        scale_bytes, table_bytes, routed_operands }
}

fn v41_fitq_sizing_only(family: &str, fitq2_layout: bool, options: &PlanOptions) -> bool {
    fitq2_layout && family == "deepseek_v41" && options.layout.is_none()
}

#[test]
fn v41_fitq_requires_layout_for_serving() {
    let mut options = PlanOptions::default();
    assert!(v41_fitq_sizing_only("deepseek_v41", true, &options));
    assert!(!v41_fitq_sizing_only("deepseek_v41", false, &options));
    options.layout = Some(layout::LayoutOptions::default());
    assert!(!v41_fitq_sizing_only("deepseek_v41", true, &options));
}

fn plan_unrestricted(input: &PlanInput, options: &PlanOptions) -> Result<PlanReport, PlanError> {
    options.validate()?;
    let checkpoint = input.checkpoint();
    let mut report = empty_report(input, options)?;
    // ModelOpt exports describe what they quantized; each weight's tensors
    // must agree with that description.
    let native_fitq = checkpoint.view.as_ref().filter(|view| view.fitq2().is_some());
    let modelopt = match input.modelopt.get_or_init(|| {
        if native_fitq.is_some() { return Ok(None); }
        cuteafd_loader_placement::formats::modelopt::ModelOpt::read(&checkpoint.snapshot, &checkpoint.config)
    }) {
        Ok(modelopt) => modelopt.as_ref(),
        Err(error) => {
            report.hints.push(Hint {
                what: format!("unreadable quantization metadata: {error}"),
                how: "ModelOpt checkpoints are read from their own hf_quant_config.json and config.json \
                      quantization_config (cuteafd-loader/src/formats/modelopt.rs); extend the reader for a new \
                      algorithm or spelling.".into(),
            });
            report.config_error = Some(error.to_string());
            report.fits = false;
            return Ok(report);
        }
    };
    let family = input.family();
    if let Some(view) = native_fitq {
        report.components = family.map_or(Ok(Vec::new()), |family| family.fitq2_components(view))?;
        fitq2::inspect(&mut report, view, options, family)?;
    } else {
        report.quantization = modelopt.as_ref().map(|m| m.summary());
    }
    let Some(family) = family else {
        // No tensor contract or residency model was evaluated. An empty
        // inventory is not evidence that an unknown architecture fits.
        report.fits = false;
        report.placement_supported = false;
        report.hints.push(Hint {
            what: format!(
                "no family recognizes architectures {:?} (model_type {:?})",
                report.architectures,
                checkpoint.model_type()
            ),
            how: "Add a family under rust/crates/cuteafd-loader/src/plan/families/ implementing \
                  Family (detect, open, classify, component_hint) and register it in \
                  plan/family.rs::registry. Start from the closest existing family."
                .into(),
        });
        return Ok(report);
    };
    report.family = Some(family.id().into());
    report.untabled_baseline_bytes = cuteafd_loader_placement::placement::reserve::untabled_baseline(family.id());
    report.vision_attention_label = family.vision_attention_label();
    if matches!(family.id(), "glm5" | "mistral_large4") {
        fp8_prefill::validate_glm_groups(&options.fp8_prefill, family.id() == "mistral_large4")
            .map_err(|reason| PlanError::InvalidOption { option: "FP8_PREFILL", reason })?;
    }
    // The served concurrency (0 is the launcher's derived default), as serve resolves it.
    let resolved_concurrency = options.layout.as_ref().map_or(16, |layout| layout.resolved_concurrency(family.id()));
    let rtx_gpus = options.layout.as_ref().map_or(1, |layout| layout.rtx_bytes.len());
    let boundary = options.layout.as_ref().map_or(
        cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
        |layout| layout.expert_swap_boundary,
    );
    report.decode_lanes = resolve_decode_lanes_for_boundary(
        family.id(),
        options.decode_lanes,
        resolved_concurrency,
        rtx_gpus,
        boundary,
    )?;
    let requested_decode_rows = options.decode_rows.or_else(|| {
        options.layout.as_ref()
            .map(|layout| layout.decode_rows)
            .filter(|&rows| rows != decode_rows::DEFAULT_DECODE_ROWS)
    });
    report.decode_rows = resolve_decode_rows(family.id(), decode_rows::DecodeRowsRequest {
        requested: requested_decode_rows,
        concurrency: resolved_concurrency,
        decode_lanes: report.decode_lanes,
        rtx_gpus,
        draft_length: if family.id() == "deepseek_v41"
            && options.layout.as_ref().is_none_or(|layout| layout.v41_drafter_snapshot.is_none())
            && (options.draft_ownership == Some(spec::DraftOwnership::None)
            || (options.draft_ownership.is_none() && options.layout.as_ref().is_some_and(|layout| layout.native_mtp_layers == 0)))
            || (family.id() == "lfm3" && options.layout.as_ref().is_some_and(|layout| layout.lfm3_drafter_snapshot.is_none()))
            || (family.id() == "muse_glimmer"
                && (options.draft_ownership == Some(spec::DraftOwnership::None)
                    || options.layout.as_ref().is_some_and(|layout| layout.glimmer_drafter_snapshot.is_none())))
        {
            Some(0)
        } else if family.id() == "muse_glimmer" {
            match options.layout.as_ref().and_then(|layout| layout.draft_block) {
                Some(block) => {
                    let block_drafts = block.saturating_sub(1) as u32;
                    Some(options.draft_length.map_or(block_drafts, |n| n.min(block_drafts)))
                }
                None => options.draft_length,
            }
        } else { options.draft_length },
    })?;
    report.attention_precision = Some(attention_precision::resolve(family, options.attention_precision)?);
    report.precision_optimizations = precision_optimizations(family.id(), options);
    report.numerics_deviations = numerics_deviations(family.id(), &report.module_numerics);
    // Dense native admission owns geometry-specific missing-export hints and
    // chooses its contiguous cut with the phase solver, not this legacy gate.
    let gpus = options.layout.as_ref().map_or(1, |layout| layout.rtx_bytes.len());
    let peer = options.layout.as_ref().is_some_and(|layout| layout.head_split);
    if let Some(resolved) = family.resolve_attention_placement(options.attention_placement, gpus, peer) {
        match resolved {
            Ok(mode) => report.attention_placement = mode,
            Err((error, how)) => {
                report.config_error = Some(error.clone());
                report.refuse_placement(error, how);
                return Ok(report);
            }
        }
    } else if let Some(executor) = cuteafd_loader_placement::placement::executor_modes::executor(family.id()).filter(|_| family.id() != "qwen3_5") {
        match executor.check_attention(options.attention_placement, gpus, peer) {
            Ok(mode) => report.attention_placement = mode,
            Err(error) => {
                report.fits = false;
                report.placement_supported = false;
                report.config_error = Some(error.to_string());
                report.hints.push(Hint { what: error.to_string(),
                    how: "Use --attention-placement auto to select the family default.".into() });
                return Ok(report);
            }
        }
    }
    if matches!(family.id(), "qwen4" | "qwen4_moe") && checkpoint.config.get("vision_config").is_some() {
        report.max_image_tokens = Some(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS);
    }
    if family.id() == "glm54" {
        report.max_image_tokens = Some(cuteafd_loader_io::media::GLM54_MAX_IMAGE_TOKENS);
    }
    // Mistral Large 4 & NemoChonk: their processor's span cap (merged rows plus one marker row
    // each), which the coordinator's preparer and every Spark replica's tower are built to.
    if (family.id() == "mistral_large4" && checkpoint.config.get("vision_config").is_some())
        || (family.id() == "nemochonk" && checkpoint.config.get("vision_encoder").is_some())
    {
        report.max_image_tokens = cuteafd_loader_io::media::ProcessorConfig::from_snapshot(&checkpoint.snapshot,
            cuteafd_loader_io::media::ImageFamily::Mistral).ok().map(|config| config.max_image_tokens);
    }
    if let Some(samples) = options.layout.as_ref().and_then(|l| l.card_memory_samples.as_ref()) {
        let caps = &options.layout.as_ref().unwrap().rtx_bytes;
        let cards = card_memory::resolve_for_family(samples, family.id(), caps)
            .map_err(|error| PlanError::InvalidOption { option: "--card-memory-sample", reason: error.to_string() })?;
        report.card_memory_sample = Some(samples.summary_line(&cards));
    }
    let mut fitq2_layout = native_fitq.is_some() && family.fitq2_family_layout();
    if let (Some(inventory), Some(view)) = (&mut report.fitq2, native_fitq) {
        inventory.dense_slices = family.fitq2_dense_slices(view, rtx_gpus, report.attention_placement)?;
        // Family detection and option checks apply to native FITQ too. Its
        // records must never enter the family HF/EXL3 runtime loaders.
        let request = options.layout.as_ref().map_or(options.fitq_prefill, |l| l.fitq_prefill);
        request.check_checkpoint(&checkpoint.snapshot, family.id(),
            cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&checkpoint.config))?;
        options.layout.as_ref().map_or(options.fitq_decode, |l| l.fitq_decode).check_checkpoint(&checkpoint.snapshot,
            family.id(), cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&checkpoint.config))?;
        let mut resolved = options.clone();
        if let Some(layout) = &mut resolved.layout {
            layout.decode_lanes = report.decode_lanes;
            layout.decode_rows = report.decode_rows;
        }
        resolved.apply_spark_budget();
        report.spark_budget_bytes = resolved.maximum_spark_capacity();
        if let Some((boundary, prefill_on_card)) =
            resolved.layout.as_ref().map(|l| (l.expert_swap_boundary, l.expert_prefill_on_card))
        {
            if let Some((reason, how)) =
                check_expert_swap_boundary_family(family.id(), boundary, prefill_on_card, true)
            {
                report.refuse_placement(reason, how);
                return Ok(report);
            }
        }
        let ctx = fitq2::Fitq2PlanContext {
            input,
            view,
            options: &resolved,
            inventory,
            rtx_gpus,
            attention_placement: report.attention_placement,
        };
        if fitq2_layout || family.fitq2_staged_layout(&ctx) {
            // No layout can admit a tensor without a program.
            if report.components.iter().any(|component| component.status == Status::MissingKernel) { return Ok(report); }
            if !fitq2_layout {
                let Some(staged) = family.fitq2_executable_plan(&ctx)? else { return Ok(report); };
                staged.accounting.validate()?;
                inventory.resident_accounting = Some(staged.accounting);
                inventory.expert_tile_order = Some(staged.expert_tile_order);
                fitq2_layout = true;
            }
            report.hints.retain(|h| h.what != fitq2::UNAVAILABLE_HINT);
            report.placement_supported = true;
            report.fits = true;
        } else if let Some(accounting) = family.fitq2_dense_accounting(&ctx)? {
            if inventory.routed_bytes != 0 || inventory.dense_slices.is_none() {
                return Err(anyhow::anyhow!("dense FITQ admission requires native dense slices and zero experts").into());
            }
            accounting.validate()?;
            inventory.resident_accounting = Some(accounting);
            report.hints.retain(|h| h.what != fitq2::UNAVAILABLE_HINT);
            report.placement_supported = true;
            report.fits = true;
        } else {
            if let Some(executable) = family.fitq2_executable_plan(&ctx)? {
                fitq2::apply_executable(&mut report, executable)?;
            }
            if let Some(spec) = report.spec.clone() {
                finalize_media_report(&mut report, checkpoint, family, &spec)?;
            }
            attach_fitq2_unqualified_spark_world_warning(&mut report, family.id(), native_fitq);
            return Ok(report);
        }
    }
    // V4.1 validates installed dense and routed programs in its family layout.
    let sizing_only = v41_fitq_sizing_only(family.id(), fitq2_layout, options);
    if sizing_only {
        report.runtime = Some(RuntimeStatus::Planned);
        report.hints.push(Hint {
            what: "DeepSeek V4.1 FITQ 2.0 routed expert placement is sizing only".into(),
            how: "Use --layout to check V4.1 FITQ programs and memory before serving.".into(),
        });
    } else {
        report.runtime = Some(family.runtime());
    }
    let model = match input.family_model() {
        Ok(model) => model,
        Err(error) => {
            let hint = if checkpoint.missing_shards.iter().any(|shard| error.0.contains(shard)) {
                Hint {
                    what: error.to_string(),
                    how: "Check the unavailable checkpoint shards and retry with a readable snapshot.".into(),
                }
            } else {
                Hint {
                    what: format!("{} configuration is not servable: {error}", family.id()),
                    how: format!("The {} runtime parses config.json with the same reader \
                        (cuteafd-loader/src/families/{}/config.rs); extend it and the engine together.",
                        family.id(), family.id()),
                }
            };
            report.hints.push(hint);
            report.fits = false;
            report.config_error.get_or_insert_with(|| error.0.clone());
            return Ok(report);
        }
    };
    report.vision = model.vision_mode(options.vision);
    // Header screening uses the measured inventory too; exact per-rank admission
    // below decides fit. An explicit --spark-memory-cap always wins.
    let mut resolved = options.clone();
    if let Some(layout) = &mut resolved.layout {
        layout.decode_lanes = report.decode_lanes;
        layout.decode_rows = report.decode_rows;
    }
    resolved.apply_spark_budget();
    let options = &resolved;
    report.spark_budget_bytes = options.maximum_spark_capacity();
    let spec = model.spec();
    report.spec = Some(spec.clone());
    let ownership = options.draft_ownership.unwrap_or_else(|| {
        let native = options.layout.as_ref().is_none_or(|layout| layout.native_mtp_layers > 0);
        spec::DraftOwnership::selected(family.id(), if !native { "off" }
            else if family.id() == "mimo_v2" && checkpoint.snapshot.join("dflash").is_dir() { "dflash2" }
            else if matches!(family.id(), "deepseek_v4" | "deepseek_v41" | "ernie55_flash") { "dspark" }
            else { "mtp" })
    });
    if !checkpoint.missing_shards.is_empty() {
        let mut requirements: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let ranks = options.placement.spark_ranks();
        let mut read_roles = vec![files::ReadRole::Coordinator {
            local_experts: ranks == 0, speculator: ownership.uses_checkpoint() }];
        read_roles.extend((0..ranks).map(|rank| files::ReadRole::Spark { rank, world: ranks }));
        if report.vision != MediaMode::Off { read_roles.push(files::ReadRole::Vision); }
        if report.audio != MediaMode::Off { read_roles.push(files::ReadRole::Audio); }
        for role in read_roles {
            let names = files::required_tensors_for_family(family, &checkpoint, role)?;
            requirements.insert(role.label(), names.into_iter().filter_map(|name| {
                checkpoint.weight_map.get(&name).cloned().map(|shard| (name, shard))
            }).collect());
        }
        let mut needed = BTreeSet::new();
        for (role, tensors) in requirements {
            let shards: BTreeSet<_> = tensors.values().cloned().collect();
            needed.extend(shards.iter().cloned());
            let unavailable = tensors.iter().filter(|(name, _)|
                checkpoint.tensors.binary_search_by(|tensor| tensor.meta.name.as_str().cmp(name.as_str())).is_err())
                .map(|(tensor, shard)| Rejection { tensor: tensor.clone(), reason: checkpoint.unavailable_tensor(tensor)
                    .unwrap_or_else(|| format!("role {role} lacks header for shard {shard} at snapshot {}", checkpoint.snapshot.display())) }).collect();
            report.role_readiness.push(RoleReadiness { role, required_shards: shards.into_iter().collect(), unavailable });
        }
        report.unneeded_missing_shards = checkpoint.missing_shards.iter()
            .filter(|shard| !needed.contains(*shard)).cloned().collect();
        report.missing_shards.retain(|shard| needed.contains(shard));
    }
    let mut cache_options = cuteafd_loader_placement::serving_capacity::CacheOptions {
        lfm3_kv: options.lfm3_kv,
        nemochonk_kv: options.layout.as_ref().map_or_default(|layout| layout.nemochonk_kv),
        ..Default::default()
    };
    if family.id() == "muse_glimmer" {
        cache_options.decode_rows = u64::from(report.decode_rows);
        cache_options.coordinator_ranks = rtx_gpus;
        if let Some(layout) = &options.layout { cache_options.glimmer_kv = layout.glimmer_kv; }
    }
    if family.id() == "kimi_k3" {
        cache_options.attention_placement = report.requested_attention;
        cache_options.decode_rows = u64::from(report.decode_rows);
        if let Some(layout) = &options.layout {
            cache_options.mla_kv = layout.mla_kv;
        }
    }
    if cuteafd_loader_placement::plan::checkpoint::header_policy::is_ling_family(family.id()) {
        // Match placement's MLA pages, KDA state slots and verify replay width.
        cache_options.decode_rows = u64::from(report.decode_rows);
        if let Some(layout) = &options.layout {
            cache_options.mla_kv = layout.mla_kv;
            cache_options.kda_state = layout.kda_state;
        }
    }
    match crate::serving_capacity::cache_requirements_with(model, &checkpoint.config, cache_options) {
        Ok(requirements) => report.cache_requirements = requirements,
        Err(error) => report.hints.push(Hint {
            what: format!("cache capacity cannot be described: {error}"),
            how: "Use a positive checkpoint max_position_embeddings and an implemented family cache geometry; \
                serving admission must resolve actual GPU and workspace reservations before allocating.".into(),
        }),
    }

    // The family's own catalog has listed the components of such a package.
    let census = input.census.get_or_init(|| if fitq2_layout {
        ReportCensus { mapped_only: model.mapped_only_table_placement(checkpoint), ..Default::default() }
    } else { report_census(checkpoint, family, model, modelopt) });
    report.unclassified = census.unclassified.clone();
    let ReportCensus { mapped_names, ref mapped_only, scales, scale_bytes, table_bytes, .. } = *census;
    report.mapped_placement = if let Some(mapped) = mapped_only {
        mapped.clone()
    } else {
        let (host_total, host_budget) = if scales == 0 && table_bytes == 0 {
            (0, 0)
        } else {
            let need_host_sample = options.mapped_scale_host_budget_bytes.is_none()
                || (options.mapped_scale_preload.is_auto() && scales > 0);
            let sampled_host = if need_host_sample {
                let defaults = options.inventory_layout();
                layout::planner_host_memory(
                    options.layout.as_ref().unwrap_or(&defaults).host_memory,
                    layout::HostMemorySample::Raw,
                )
                .ok()
            } else {
                None
            };
            let total = sampled_host.map_or(0, |(total, _)| total);
            let budget = options.mapped_scale_host_budget_bytes.unwrap_or_else(|| {
                sampled_host.map_or(0, |(total, available)| available.saturating_sub(total / 10))
            });
            (total, budget)
        };
        cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve_with_policy(
            mapped_names,
            scales,
            scale_bytes,
            options.mapped_scale_preload,
            host_budget,
            host_total,
        )
        .admit_tables(table_bytes)
    };
    if report.mapped_placement.preloaded_bytes > 0 {
        report.bytes_by_owner.insert("host-preloaded".into(), report.mapped_placement.preloaded_bytes);
    }
    // The expert staging's own verdict on the routed experts.
    let catalog = (family.expert_catalog() && census.components.contains_key(&Component::RoutedExpert))
        .then(|| input.expert_catalog());
    report.expert_storage = catalog.as_ref().and_then(|catalog| catalog.as_ref().ok()?.exl3().map(|m| m.storage));
    let native_menu = catalog.as_ref().and_then(|catalog| catalog.as_ref().ok()?.exl3())
        .filter(|m| m.fitq2_abi == cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::NativeSlots)
        .and_then(|m| m.codebook().native_slot_format());
    let catalog_error = catalog.and_then(Result::err).map(|error| format!("{error:#}"));
    let mut hinted = BTreeSet::new();
    for (component, facts) in &census.components {
        let mut rejected = facts.rejected;
        let mut rejections = facts.rejections.clone();
        let formats = &facts.formats;
        if let (Component::RoutedExpert, Some(error)) = (component, &catalog_error) {
            rejected += 1;
            rejections.insert(0, Rejection { tensor: "routed experts (read_expert_catalog)".into(), reason: error.clone() });
            rejections.truncate(REJECTIONS_KEPT);
        }
        let disabled = (*component == Component::Vision && report.vision == MediaMode::Off)
            || (*component == Component::Audio && report.audio == MediaMode::Off)
            || !ownership.includes(*component);
        let status = if disabled { Status::Disabled } else { match family.runtime() {
            RuntimeStatus::Planned => Status::Planned,
            RuntimeStatus::Serving if rejected == 0 => Status::Ready,
            RuntimeStatus::Serving if family.optional(*component) => Status::Unused,
            RuntimeStatus::Serving => Status::MissingKernel,
        }};
        if !matches!(status, Status::Ready | Status::Unused | Status::Disabled) && hinted.insert(*component) {
            if let Some(first) = rejections.first() {
                report.hints.push(Hint {
                    what: format!("{}: {rejected} of {} weights not executable, e.g. {}: {}", component.label(),
                        facts.groups, first.tensor, first.reason),
                    how: "The family's tensor contract (plan/families/) mirrors its loaders; a new format needs \
                        the loader staging and kernels first, then the contract."
                        .into(),
                });
            }
            let labels: Vec<String> = formats.keys().cloned().collect();
            if let Some(hint) = family.component_hint_for(spec, *component, &labels) {
                if !report.hints.iter().any(|h| h.what == hint.what) {
                    report.hints.push(hint);
                }
            }
        }
        let source_bytes = facts.source_bytes;
        if disabled && matches!(component, Component::Vision | Component::Audio) {
            report.disabled_media_bytes += source_bytes;
        }
        let bytes = if disabled { 0 } else { source_bytes };
        let owner = owner_for(*component);
        report.components.push(ComponentPlan {
            component: *component,
            owner,
            tensors: facts.tensors,
            bytes,
            formats: formats.clone(),
            status,
            rejected,
            rejections,
        });
    }
    if fitq2_layout {
        for part in &mut report.components {
            if (part.component == Component::Vision && report.vision == MediaMode::Off) || !ownership.includes(part.component) {
                if part.component == Component::Vision { report.disabled_media_bytes += part.bytes; }
                (part.status, part.bytes) = (Status::Disabled, 0);
            } else if part.status == Status::Planned && !sizing_only {
                part.status = Status::Ready;
            }
        }
    }
    place(&mut report, options, spec, model, &census.routed_operands, native_menu.as_deref());
    if let Some(layout_options) = &options.layout {
        let mut layout_options = layout_options.clone();
        layout_options.lfm3_kv = options.lfm3_kv;
        layout_options.mapped_scale_preload = options.mapped_scale_preload;
        layout_options.mapped_scale_host_budget_bytes = options.mapped_scale_host_budget_bytes;
        if !ownership.uses_checkpoint() && layout_options.v41_drafter_snapshot.is_none() { layout_options.native_mtp_layers = 0; }
        if matches!(family.id(), "hy4" | "hy4_flash") {
            layout_options.hy4_dfly2 = ownership == spec::DraftOwnership::BundledDfly2;
        }
        layout_options.weight_budget_bytes = options.coordinator_budget_bytes;
        let mut memory = family_layout(model, input, &mut report, &mut layout_options, options.placement)?;
        // Some families (including V4.1) open the catalog only during layout.
        // Inspect exactly the catalog that sized the selected expert packages.
        if let Some(exl3) = input.catalog.get().and_then(|catalog| catalog.as_ref().ok()?.exl3()) {
            for warning in exl3.native_slot_warnings(family.id(), layout_options.native_mtp_layers > 0) {
                memory.notes.push(warning.format());
                report.unqualified_work_warnings.push(warning);
            }
        }
        report.prefill_unit_rows = layout_options.prefill_unit_rows;
        report.prefill_waves = Some(layout_options.prefill_waves);
        if let Some(placement) = &report.solver_placement {
            report.onboard_layers = Some(placement.onboard_layers);
            report.max_pool_tokens_no_onboard = placement.max_pool_tokens_no_onboard;
        }
        if layout_options.host_embedding {
            for note in memory.notes.iter().filter(|n| n.starts_with("host embedding ineligible:")) {
                report.fits = false;
                report.hints.push(Hint { what: note.clone(), how: "Use --embedding-placement gpu; host placement requires a distinct untied LM head.".into() });
            }
        }
        for device in &memory.devices {
            let required = device.used_bytes();
            if required > device.capacity_bytes {
                report.fits = false;
                report.hints.push(Hint {
                    what: format!("{} full memory layout needs {required} bytes, budget {} bytes, shortfall {} bytes",
                        device.name(), device.capacity_bytes, required - device.capacity_bytes),
                    how: "Weights, KV, workspaces, graphs and drafts must fit together; reduce the pool/placement \
                        or raise the device budget.".into(),
                });
            }
        }
        let refused = !report.placement_supported && memory.devices.is_empty();
        if !memory.devices.is_empty() {
            let maximum = report.cache_requirements.as_ref().and_then(|cache|
                cache.checkpoint_max_context_tokens).unwrap_or(layout_options.context_tokens);
            let context = cuteafd_loader_placement::placement::planner::Context::resolve(maximum,
                (layout_options.context_tokens > 0).then_some(layout_options.context_tokens));
            report.memory_policy_lines = cuteafd_loader_placement::placement::reserve::report_layout_lines(&memory,
                report.family.as_deref().unwrap_or(""), &layout_options.rtx_bytes,
                report.phase_ledger.as_ref().and_then(|ledger| ledger.pool_policy), context,
                layout_options.pool_tokens, layout_options.target_pool_tokens).unwrap_or_default();
        }
        report.memory_layout = Some(memory);
        if !refused && !model.contract_admission() {
            layout::charge_host(&mut report, &layout_options, input, false)?;
        }
    }
    if !report.unclassified.is_empty() {
        report.hints.push(Hint {
            what: format!("{} tensors match no {} rule", report.unclassified.len(), family.id()),
            how: format!(
                "Extend {}::classify in cuteafd-loader/src/plan/families/ (first: {}).",
                family.id(),
                report.unclassified[0]
            ),
        });
    }
    if !report.missing_shards.is_empty() {
        report.hints.push(Hint {
            what: format!("{} roles lack required checkpoint headers", report.role_readiness.iter().filter(|role| !role.unavailable.is_empty()).count()),
            how: report.role_readiness.iter().filter_map(|role| role.unavailable.first())
                .map(|missing| format!("{}: {}", missing.tensor, missing.reason)).collect::<Vec<_>>().join("; "),
        });
    }
    if options.layout.is_none() {
        // A tensor-only inventory does not request an external speculation checkpoint.
        let mut inventory = layout::LayoutOptions { rtx_bytes: vec![options.coordinator_gpu_budget_bytes], spark_bytes: options.spark_budget_bytes.unwrap_or(0),
            spark_allocation_budget_bytes: options.spark_budget_bytes, glm5_drafter_disabled: true,
            glmf_drafter_disabled: true, native_mtp_layers: if ownership.uses_checkpoint() { 3 } else { 0 },
            weight_budget_bytes: options.coordinator_budget_bytes, inventory: true, ..options.inventory_layout() };
        let _ = family_layout(model, input, &mut report, &mut inventory, options.placement)?;
        report.prefill_unit_rows = inventory.prefill_unit_rows;
        report.prefill_waves = Some(inventory.prefill_waves);
    }
    let fp8_manifest = options.layout.as_ref().and_then(|layout| layout.workspace_manifest.as_deref())
        .or_else(|| Path::new("/opt/cuteafd/share/PROGRAMS.json").is_file()
            .then_some(Path::new("/opt/cuteafd/share/PROGRAMS.json")))
        .and_then(|path| input.manifest(path).ok());
    let fp8_ranks = options.layout.as_ref().map_or(1, |layout| if layout.head_split { layout.rtx_bytes.len().min(2) } else { 1 });
    let fp8_layout = options.layout.clone().unwrap_or_default();
    if let Some(res) = family.fp8_prefill_report(
        checkpoint,
        &options.fp8_prefill,
        fp8_manifest.as_deref(),
        fp8_ranks,
        &fp8_layout,
    ) {
        match res {
            Ok(resolved) => report.fp8_prefill = resolved,
            Err(error) => report.hints.push(Hint { what: format!("FP8 prefill resolution unavailable: {error:#}"),
                how: "Resolve the checkpoint tensor diagnostics before selecting an FP8 prefill route.".into() }),
        }
        for resolution in &report.fp8_prefill {
            if let Some(hint) = &resolution.hint {
                report.hints.push(Hint { what: hint.clone(), how: "Keep W8A16 or install a W8A8 prefill program for this geometry.".into() });
            }
        }
    }
    finalize_media_report(&mut report, checkpoint, family, spec)?;
    if family.requires_serving_layout() && options.layout.as_ref().is_none_or(|layout| layout.inventory) {
        report.runtime = Some(RuntimeStatus::Planned);
        report.refuse_placement(
            format!("{} checkpoint inventory has no serving layout", family.id()),
            "Use --layout to validate serving capabilities and expert packages.",
        );
    }
    if family.runtime() == RuntimeStatus::Planned
        && !report.native_serving_admitted
        && !report.sizing_admitted
    {
        report.fits = false;
        report.placement_supported = false;
        report.hints.push(Hint {
            what: "planned family has no executable serving admission in this build".into(),
            how: "The component bytes are a checkpoint inventory, not a serving-fit result; implement and gate the runtime first.".into(),
        });
    }
    attach_fitq2_unqualified_spark_world_warning(&mut report, family.id(), native_fitq);
    Ok(report)
}

/// Attach a structured `[UNQUALIFIED_WORK]` warning whenever an admitted FITQ 2.0 plan places
/// routed experts on a Spark count outside [`cuteafd_core::tp_units::fitq_auto_spark_worlds`].
fn attach_fitq2_unqualified_spark_world_warning(
    report: &mut PlanReport,
    family_id: &'static str,
    native_fitq: Option<&cuteafd_loader_placement::plan::checkpoint::CheckpointView>,
) {
    let (Some(view), Some(inv)) = (native_fitq, report.fitq2.as_ref()) else {
        return;
    };
    if !report.placement_supported || inv.routed_bytes == 0 {
        return;
    }
    let sparks = if report.memory_layout.is_some()
        || report.solved_spark_expert_layers.is_some()
        || report.solver_placement.is_some()
    {
        report.spark_expert_world()
    } else {
        report.spark_ranks
    };
    if sparks == 0 {
        return;
    }
    let Some(intermediate) = fitq2::routed_intermediate(view) else {
        return;
    };
    if let Some(warning) =
        cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(family_id, intermediate, sparks)
    {
        if !report.unqualified_work_warnings.contains(&warning) {
            report.unqualified_work_warnings.push(warning);
        }
    }
}

/// Publish media ownership and the shared encoder handshake for every storage format.
pub fn finalize_media_report(report: &mut PlanReport, checkpoint: &Checkpoint,
    family: &dyn Family, spec: &ModelSpec) -> Result<(), PlanError> {
    if let Some(encoder) = &report.encoder {
        let owner = match &encoder.kind {
            encoder::EncoderKind::Rtx { gpu } => Some(format!("rtx{gpu} vision")),
            encoder::EncoderKind::Spark { rank } => Some(format!("spark{rank} vision")),
            encoder::EncoderKind::SparkIdle { host } => Some(format!("{host} vision")),
            encoder::EncoderKind::Off => None,
        };
        if let Some(owner) = owner { report.bytes_by_owner.insert(owner, encoder.admitted_bytes()); }
    }
    report.hint_declined_towers();
    if let Some(encoder) = &report.audio_encoder {
        let owner = match &encoder.kind {
            encoder::EncoderKind::Rtx { gpu } => Some(format!("rtx{gpu} audio")),
            encoder::EncoderKind::Spark { rank } => Some(format!("spark{rank} audio")),
            encoder::EncoderKind::SparkIdle { host } => Some(format!("{host} audio")),
            encoder::EncoderKind::Off => None,
        };
        if let Some(owner) = owner { report.bytes_by_owner.insert(owner, encoder.admitted_bytes()); }
    }
    use sha2::{Digest, Sha256};
    let selected_tower = |name: &str| family.classify(spec, name).is_some_and(|r|
        matches!(r.component, Component::Vision | Component::Audio));
    // A coordinator's role view omits remote towers. Hash the selected headers
    // from their own shards too, independently of which rank owns the encoder.
    let present: std::collections::BTreeSet<_> = checkpoint.tensors.iter().map(|t| &t.meta.name).collect();
    let mut additional = Vec::new();
    let shards: BTreeSet<_> = checkpoint.weight_map.iter()
        .filter(|(name, shard)| selected_tower(name) && !present.contains(name)
            && !checkpoint.missing_shards.contains(shard))
        .map(|(_, shard)| shard).collect();
    // Reuse the opened inventory: re-reading config/index breaks preflight
    // reuse and loses synthetic or partial-checkpoint facts.
    for shard in shards {
        for meta in cuteafd_loader_io::read_safetensors_metadata(&checkpoint.snapshot.join(shard))? {
            if selected_tower(&meta.name) && !present.contains(&meta.name) {
                if checkpoint.weight_map.get(&meta.name) != Some(shard) {
                    return Err(anyhow::anyhow!("media tensor {} appears in unexpected shard {shard}", meta.name).into());
                }
                additional.push(cuteafd_loader_placement::plan::checkpoint::CheckpointTensor { shard: shard.clone(), meta });
            }
        }
    }
    let mut tower_headers: BTreeMap<_, _> = checkpoint.tensors.iter()
        .chain(&additional)
        .filter(|t| selected_tower(&t.meta.name))
        .map(|t| (&t.meta.name, format!("{:?}:{:?}:{}:{}", t.meta.dtype, t.meta.shape, t.meta.byte_offset, t.meta.byte_length))).collect();
    if let Some(manifest) = checkpoint.view.as_ref().and_then(|v| v.fitq2()) {
        for (name, record) in &manifest.records {
            if selected_tower(name) {
                if let Some(t) = record.parts.get("data") {
                    tower_headers.insert(name, format!("{:?}:{:?}:{}:{}", t.dtype, t.shape, t.byte_offset, t.byte_length));
                }
            }
        }
    }
    // Preserve the vision-only peer contract exactly while audio is disabled.
    let contract = if report.audio == MediaMode::Off {
        serde_json::to_vec(&(&checkpoint.config, tower_headers, &report.family, report.placement,
            report.vision, report.audio, &report.encoder))
    } else {
        serde_json::to_vec(&(&checkpoint.config, tower_headers, &report.family, report.placement,
            report.vision, report.audio, &report.encoder, &report.audio_encoder))
    }.expect("plan serializes");
    let mut hash = Sha256::new();
    hash.update(contract);
    if let Some(cap) = report.max_image_tokens { hash.update((cap as u64).to_le_bytes()); }
    if report.audio != MediaMode::Off {
        if let Ok(plan) = cuteafd_loader_io::media::audio_tower::AudioTowerPlan::from_snapshot(&checkpoint.snapshot,
            cuteafd_loader_io::media::audio_tower::AudioStorage::Fp32) {
            for (name, read) in plan.reads() {
                hash.update(name.as_bytes());
                hash.update(format!("{:?}:{:?}:{}:{}", read.metadata.dtype, read.metadata.shape,
                    read.metadata.byte_offset, read.metadata.byte_length).as_bytes());
            }
        }
    }
    report.encoder_plan_hash = format!("{:x}", hash.finalize());
    Ok(())
}

/// Inventory display and routed-package compatibility. Native family owners
/// enforce coordinator resident-weight admission independently of source bytes.
fn place(report: &mut PlanReport, options: &PlanOptions, spec: &ModelSpec, model: &dyn FamilyModel,
    routed_operands: &BTreeMap<String, QuantOperand>, native_menu: Option<&str>) {
    if spec.moe.is_none() {
        if !matches!(report.vision, MediaMode::Spark(_)) && !matches!(report.audio, MediaMode::Spark(_)) {
            report.placement = ExpertPlacement::Local;
            report.spark_ranks = 0;
        }
        report.min_spark_ranks = Some(0);
    }
    let bytes_of = |owner: Owner| -> u64 {
        report.components.iter().filter(|c| c.owner == owner && !matches!(c.component, Component::Vision | Component::Audio)).map(|c| c.bytes).sum()
    };
    let (routed, rtx, mapped) = (bytes_of(Owner::SparkSliced), bytes_of(Owner::Rtx),
        bytes_of(Owner::HostMapped).saturating_sub(report.mapped_placement.preloaded_bytes));
    for (owner, bytes) in [(Owner::Rtx, rtx), (Owner::SparkSliced, routed), (Owner::HostMapped, mapped)] {
        if bytes > 0 {
            *report.bytes_by_owner.entry(owner.label(options.placement)).or_default() += bytes;
        }
    }
    // One contract for every routed format present (EXL3 K3 and K4 tiers
    // share theirs); mixed packages keep the layouts they all have.
    let contracts: Vec<ExpertContract> = routed_operands.values().filter_map(|op| {
        let mut contract = model.experts(op)?;
        // A single operand only knows its own width. The catalog selects one
        // menu for the entire rank, including layers with only one active slot.
        if let (Some(menu), Some(moe), Some((family, _))) =
            (native_menu, spec.moe.as_ref(), contract.package.split_once(":exl3-")) {
            contract.package = format!("{family}:{menu}");
            contract.spark_worlds = cuteafd_loader_placement::plan::experts_core::spark_worlds(&contract.package, moe.intermediate);
        }
        Some(contract)
    }).collect();
    let contract = contracts.first().cloned().map(|mut first| {
        for other in &contracts[1..] {
            first.spark_worlds.retain(|w| other.spark_worlds.contains(w));
            if other.local.is_err() {
                first.local = other.local.clone();
            }
            if !first.package.split(" + ").any(|p| p == other.package) {
                first.package = format!("{} + {}", first.package, other.package);
            }
        }
        if let Some(intermediate) = spec.moe.as_ref().map(|moe| moe.intermediate) {
            first.spark_worlds.retain(|&world| cuteafd_loader_placement::plan::experts_core::spark_package_recipe(&first.package, intermediate, world).is_ok());
        }
        first
    });
    let intermediate = spec.moe.as_ref().map(|moe| moe.intermediate);
    let gib = |bytes: f64| bytes / GIB;
    if routed > 0 {
        let share = |ranks: usize| -> Option<f64> {
            let contract = contract.as_ref()?;
            let i = intermediate?;
            let recipe = match cuteafd_loader_placement::plan::experts_core::spark_package_recipe(&contract.package, i, ranks) {
                Ok(cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::FixedWidth(recipe)) => recipe,
                Ok(cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::UnitLookup(recipe)) => return Some(recipe.widest_share()),
                Err(_) => return cuteafd_loader_placement::plan::experts_core::stored_slice(i, contract.block, ranks)
                    .map(|slice| slice as f64 / i as f64),
            };
            if !recipe.native_artifacts.is_empty() {
                let hidden = spec.hidden as u64;
                let source = hidden * i as u64 * 51 / 32;
                let widest = recipe.native_artifacts.iter().filter_map(|artifact| {
                    if contract.package.starts_with("v41:") {
                        cuteafd_loader_io::formats::scale_codes::expert_bytes(1, hidden, artifact.logical as u64)
                    } else {
                        cuteafd_loader_placement::placement::shared_helpers::v41_resident_bytes(hidden,
                            artifact.stored as u64, 1, false).ok()
                    }
                }).max()?;
                Some(widest as f64 / source as f64)
            } else {
                recipe.stored_widths.iter().max().map(|&slice| slice as f64 / i as f64)
            }
        };
        let fits_on = |ranks: usize| share(ranks).is_some_and(|s| routed as f64 * s <= options.maximum_spark_capacity() as f64);
        report.min_spark_ranks = contract.as_ref().and_then(|c| c.spark_worlds.iter().copied().find(|&r| fits_on(r)));
        let advice = match report.min_spark_ranks {
            Some(ranks) => format!("Use {ranks} Spark ranks (--spark-ranks {ranks})"),
            None => "No Spark layout of this package holds them at this budget".into(),
        };
        match (options.placement, &contract) {
            (_, None) => {} // the routed-expert component already reports its missing kernel
            (ExpertPlacement::Sparks { ranks }, Some(contract)) => {
                report.spark_rank_share = share(ranks).unwrap_or(0.0);
                let all_onboarded = options.layout.as_ref()
                    .and_then(|layout| layout.resolve_onboard(spec.moe_layers()))
                    == Some(cuteafd_loader_placement::placement::Onboard::Layers(spec.moe_layers()));
                // Joint admission, not the available host count, chooses expert ownership.
                if options.layout.is_some() && (model.admits_expert_packages() || all_onboarded) {
                    report.experts = Some(contract.clone());
                    return;
                }
                if share(ranks).is_none() {
                    report.placement_supported = false;
                    report.fits = false;
                    report.hints.push(Hint {
                        what: format!("geometry-invalid: {} intermediate {} cannot give each of {ranks} Spark ranks a nonempty whole-{} row slice",
                            contract.package, intermediate.unwrap_or(0), contract.block),
                        how: format!("{advice}; adding a package cannot repair empty or unaligned expert slices."),
                    });
                } else if !fits_on(ranks) && options.layout.is_none() {
                    report.fits = false;
                    report.placement_supported &= contract.spark_worlds.contains(&ranks);
                    report.hints.push(Hint {
                        what: format!("routed experts need {:.1} GiB on the widest of {ranks} Spark ranks, over the \
                            {:.0} GiB budget", gib(routed as f64 * report.spark_rank_share),
                            gib(options.maximum_spark_capacity() as f64)),
                        how: format!("{advice}, keep bottom layers' experts resident on the RTX cards, or quantize \
                            the experts further (EXL3 K2-K3)."),
                    });
                } else if !contract.spark_worlds.contains(&ranks) {
                    report.placement_supported = false;
                    let refusal = intermediate.and_then(|i| cuteafd_loader_placement::plan::experts_core::spark_package_recipe(&contract.package, i, ranks).err());
                    report.hints.push(Hint {
                        what: refusal.as_ref().map(ToString::to_string).unwrap_or_else(||
                            format!("no {} layout for {ranks} Spark ranks (this build packages {:?})",
                                contract.package, contract.spark_worlds)),
                        how: format!("{advice}; add the native geometry or width-class export named by the refusal."),
                    });
                }
            }
            (ExpertPlacement::Local, Some(contract)) => match &contract.local {
                Err(why) => {
                    report.placement_supported = false;
                    report.hints.push(Hint {
                        what: format!("unsupported: no local expert package for {}: {why}", spec.family),
                        how: format!("{advice}."),
                    });
                }
                Ok(_) => {}
            },
        }
    }
    report.experts = contract;
}

/// Descending reserve candidates; a failed smallest candidate ends admission.
pub fn largest_fitting_prefill<T>(candidates: &[u64], mut admit: impl FnMut(u64)
    -> Result<Option<T>, PlanError>) -> Result<Option<T>, PlanError> {
    let Some(&full) = candidates.first() else { return Ok(None); };
    if let Some(result) = admit(full)? { return Ok(Some(result)); }
    let Some(mut best) = admit(*candidates.last().unwrap())? else { return Ok(None); };
    let (mut lo, mut hi) = (candidates.len() - 1, 0);
    while lo - hi > 1 {
        let mid = (lo + hi) / 2;
        if let Some(result) = admit(candidates[mid])? { lo = mid; best = result; } else { hi = mid; }
    }
    Ok(Some(best))
}

/// Count candidates differ only in placement, so every one shares the
/// checkpoint and catalog `input` already read.
pub fn plan_spark_count_of(input: &PlanInput, options: &PlanOptions, available: usize,
    explicit: Option<usize>) -> Result<PlanReport, PlanError> {
    plan_spark_count_with(input, options, available, explicit, |candidate| input.plan(candidate))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn plan_spark_count_with(input: &PlanInput, options: &PlanOptions, available: usize,
    explicit: Option<usize>,
    mut plan_one: impl FnMut(&PlanOptions) -> Result<PlanReport, PlanError>) -> Result<PlanReport, PlanError> {
    if available > 8 {
        return Err(PlanError::InvalidOption { option: "available Sparks", reason: "inventory exceeds transport limit 8".into() });
    }
    let count = explicit.unwrap_or(available);
    let mut candidate = |ranks| -> Result<PlanReport, PlanError> {
        let mut candidate = PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(ranks), ..options.clone()
        };
        let mut report = plan_one(&candidate)?;
        if report.fitq2.is_some() { return Ok(report); }
        // Shared Recipe families admit one fixed prefill shape. Preserve their
        // typed refusal instead of retrying smaller reserves in a second solve.
        if ranks == 0 || candidate.layout.is_none()
            || input.family_model().is_ok_and(|model| model.contract_admission()) {
            return Ok(report);
        }
        // The prefill reserve is sized first (TJ 2026-10-27): the largest
        // standard reserve that fits the card, split into k units; the KV
        // pool takes what remains and never shrinks the reserve. Explicit
        // PREFILL_ROWS / PREFILL_WAVES pin the shape.
        let layout = candidate.layout.as_ref().unwrap();
        // An explicit reserve (a resolved deployment's, or a pin) plans at it.
        if let Some(reserve) = layout.prefill_reserve_rows {
            report.prefill_reserve_rows = Some(reserve);
            return Ok(report);
        }
        // An explicit shape (PREFILL_ROWS, or a depth: PREFILL_WAVES pins even
        // without rows) plans exactly as given, ahead of every automatic rule.
        if layout.prefill_rows != 0 || layout.prefill_unit_rows.is_some()
            || layout.prefill_waves > 1 || layout.prefill_lanes > 0 {
            if !report.wip_launchable() {
                let (rows, waves) = (report.prefill_unit_rows.unwrap_or(0), report.prefill_waves.unwrap_or(0));
                report.hints.push(Hint {
                    what: format!("explicit prefill shape {waves} x {rows} rows refused by checkpoint or memory admission"),
                    how: "Keep the requested shape with more memory, or omit PREFILL_ROWS for the automatic reserve.".into(),
                });
            }
            return Ok(report);
        }
        // The reserve rule: the standard 8192 rows, capped only when the card
        // cannot fit it beside its fixed owners (the largest page-multiple
        // reserve that fits; fit is monotone in the reserve, so a bisection
        // finds it). It is never shrunk to buy onboarded layers or KV (TJ
        // 2026-10-28). The fixed depth cuts it: 3 x roundup64(reserve / 3).
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::unit_rows_in, serving_capacity::prefill_waves::RESERVE_ROWS, serving_capacity::prefill_waves::ROW_PAGE};
        let mut at = |reserve: u64| -> Result<PlanReport, PlanError> {
            let mut report = if reserve == RESERVE_ROWS { report.clone() } else {
                candidate.layout.as_mut().unwrap().prefill_reserve_rows = Some(reserve);
                plan_one(&candidate)?
            };
            report.prefill_reserve_rows = Some(reserve);
            Ok(report)
        };
        let limits = input.family().map(|family| family.prefill_limits()).unwrap_or_default();
        let waves = report.prefill_waves.unwrap_or(cuteafd_loader_placement::serving_capacity::prefill_waves::DEPTH);
        let candidates: Vec<u64> = (1..=RESERVE_ROWS / ROW_PAGE).rev().map(|n| n * ROW_PAGE)
            .filter(|&reserve| unit_rows_in(waves, reserve) >= limits.min_unit_rows)
            .collect();
        if let Some(best) = largest_fitting_prefill(&candidates, |reserve| {
            let report = at(reserve)?;
            // Reserve admission must accept native WIP runtimes just like
            // the Spark-count selector; release readiness is a separate gate.
            Ok(report.wip_launchable().then_some(report))
        })? { return Ok(best); }
        let mut refused = at(RESERVE_ROWS)?;
        refused.hints.push(Hint {
            what: format!("prefill reserve does not fit beside its fixed owners at any reserve down to {} rows (from {waves} x {})",
                candidates.last().unwrap(), unit_rows_in(waves, *candidates.last().unwrap())),
            how: "Add coordinator memory, or pin a smaller shape explicitly with PREFILL_ROWS / PREFILL_WAVES.".into(),
        });
        Ok(refused)
    };
    let is_infeasible_fitq2_spark_world = |error: &PlanError| -> bool {
        matches!(
            error,
            PlanError::Checkpoint(inner)
                if inner
                    .chain()
                    .any(|cause| cause.is::<fitq2::InfeasibleFitq2SparkWorld>())
        )
    };
    // Without explicit SPARK_COUNT, keep automatic FITQ 2.0 selection within the family's
    // default auto-selected Spark counts so launches do not silently pick newly added uneven/EP
    // layouts. An explicit SPARK_COUNT=1..=8 always proceeds (emitting [UNQUALIFIED_WORK] outside
    // the auto table).
    let fitq2_auto_worlds: Option<&'static [usize]> = if explicit.is_none() {
        let native_fitq = input
            .checkpoint()
            .view
            .as_ref()
            .filter(|view| view.fitq2().is_some());
        match (native_fitq, input.family()) {
            (Some(view), Some(family)) => {
                let intermediate = fitq2::routed_intermediate(view);
                cuteafd_core::tp_units::fitq_auto_spark_worlds(family.id(), intermediate)
            }
            _ => None,
        }
    } else {
        None
    };
    let auto_allowed = |ranks: usize| -> bool {
        ranks == 0 || fitq2_auto_worlds.is_none_or(|allowed| allowed.contains(&ranks))
    };
    let mut skipped_auto_reason: Option<String> = None;
    let requested = if explicit.is_none() && !auto_allowed(count) {
        let allowed = fitq2_auto_worlds.unwrap_or(&[]);
        skipped_auto_reason = Some(format!(
            "{count} Sparks is outside the default auto-selected FITQ 2.0 Spark counts {allowed:?} (set SPARK_COUNT={count} explicitly to use it)"
        ));
        None
    } else {
        match candidate(count) {
            Ok(mut requested) => {
                if count > available {
                    requested.placement_supported = false;
                    requested.hints.push(Hint {
                        what: format!("requested {count} Sparks but only {available} are available"),
                        how: "Choose a count within the available inventory.".into(),
                    });
                }
                // An inventory-only FITQ plan cannot become executable by retrying other Spark counts.
                let inventory_only = requested.fitq2.as_ref().is_some_and(|f| f.resident_accounting.is_none())
                    && !input.family().is_some_and(|family| family.fitq2_family_layout());
                if inventory_only || requested.wip_launchable() {
                    return Ok(requested);
                }
                Some(Ok(requested))
            }
            Err(error) if explicit.is_none() && is_infeasible_fitq2_spark_world(&error) => Some(Err(error)),
            Err(error) => return Err(error),
        }
    };
    let reason = if let Some(ref skipped) = skipped_auto_reason {
        skipped.clone()
    } else {
        match requested.as_ref().unwrap() {
            Ok(report) => {
                let joined = report.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; ");
                if joined.is_empty() {
                    report.config_error.clone().unwrap_or_else(||
                        "checkpoint tensors or required package artifacts unavailable".into())
                } else {
                    joined
                }
            }
            Err(error) => error.to_string(),
        }
    };
    let mut working = Vec::new();
    let mut best = None;
    let mut first_valid = None;
    for ranks in (0..=available).rev().filter(|&ranks| ranks != count && auto_allowed(ranks)) {
        let report = match candidate(ranks) {
            Ok(report) => report,
            Err(error) if is_infeasible_fitq2_spark_world(&error) => continue,
            // A named count keeps its own refusal: the others only fill the list of counts that work.
            Err(_) if explicit.is_some() => continue,
            Err(error) => return Err(error),
        };
        if first_valid.is_none() {
            first_valid = Some(report.clone());
        }
        if report.wip_launchable() {
            working.push(ranks);
            if best.is_none() {
                best = Some(report);
                if explicit.is_none() {
                    break;
                }
            }
        }
    }
    if explicit.is_none() {
        if let Some(mut report) = best {
            report.spark_count_warning = Some(format!(
                "requested all {available} available Sparks: {reason}; using {} Sparks", report.spark_ranks));
            return Ok(report);
        }
        if skipped_auto_reason.is_some() || requested.as_ref().is_some_and(Result::is_err) {
            if let Some(mut report) = first_valid {
                report.spark_count_warning = Some(format!(
                    "requested all {available} available Sparks: {reason}; no Spark count is launchable (reporting {} Sparks candidate for diagnostics)",
                    report.spark_ranks
                ));
                return Ok(report);
            }
        }
    }
    let mut requested = match requested {
        Some(result) => result?,
        None => {
            let mut report = candidate(count)?;
            if let Some(ref skipped) = skipped_auto_reason {
                report.refuse_placement(
                    skipped.clone(),
                    "Set SPARK_COUNT explicitly to run a FITQ 2.0 Spark count outside the default auto-selected set.",
                );
            }
            report
        }
    };
    working.sort_unstable();
    requested.hints.push(Hint {
        what: format!("Spark count {count} refused: {reason}; counts that work: {working:?}"),
        how: "Choose a working SPARK_COUNT/SPARK_HOSTS or change the reported admission constraint.".into(),
    });
    Ok(requested)
}

/// The tensors a second checkpoint supplies; a long list is counted by first name part.
fn companion_tensors(names: &[String]) -> String {
    if names.len() <= 16 { return names.join(", "); }
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for name in names { *counts.entry(name.split('.').next().unwrap_or(name)).or_default() += 1; }
    counts.into_iter().map(|(part, count)| format!("{part}.* ({count} tensors)")).collect::<Vec<_>>().join(", ")
}

/// Human-readable report.
pub fn render(report: &PlanReport) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(out, "decode     {} lane(s), {} verify rows", report.decode_lanes, report.decode_rows);
    if let Some(precision) = &report.attention_precision {
        let _ = writeln!(out, "attention  prefill + decode {} ({})", precision.mode.name(), precision.reason);
    }
    match report.family.as_deref() {
        Some("deepseek_v41") => if let (Some(unit), Some(waves)) = (report.prefill_unit_rows, report.prefill_waves) {
            let reserve = report.prefill_reserve_rows.map_or("pinned".into(), |rows| format!("{rows}-row"));
            let _ = writeln!(out, "prefill shape: {reserve} reserve, {waves} waves x {unit} unit rows; {} Spark transport(s)",
                report.prefill_transports.unwrap_or(0));
        },
        Some("mimo_v2") => {
            let _ = writeln!(out, "prefill shape: family executor (shared units pending #671 / #709)");
        }
        _ => if let (Some(unit), Some(waves)) = (report.prefill_unit_rows, report.prefill_waves) {
            let _ = writeln!(out, "prefill shape: {waves} waves x {unit} unit rows; intake {} rows; {} Spark transport(s)",
                report.prefill_span_rows.unwrap_or(unit * waves),
                report.prefill_transports.unwrap_or(0));
        },
    }
    if report.mapped_placement.mapped + report.mapped_placement.preloaded > 0 {
        let p = &report.mapped_placement;
        let cap = if p.auto_scale_preload {
            format!("auto ({} bytes)", p.cap_bytes)
        } else {
            format!("{} bytes", p.cap_bytes)
        };
        let _ = writeln!(out, "{}; scales {} bytes / cap {}; host preload {} bytes / budget {} bytes ({})",
            p.label(), p.scale_bytes, cap, p.preloaded_bytes, p.host_budget_bytes, p.reason);
    }
    if let Some(host_cache) = &report.host_cache_placement {
        let _ = writeln!(
            out,
            "host cache {} (requested {}; {})",
            host_cache.status, host_cache.requested, host_cache.reason
        );
    }
    if let Some(engram) = &report.engram_placement {
        let _ = writeln!(
            out,
            "engram     {} (requested {}; {})",
            engram.status, engram.requested, engram.reason
        );
    }
    if let Some(host) = &report.host_ledger {
        let _ = writeln!(out, "host       cache {} bytes; consumers {} bytes; reserve {} bytes; headroom {} bytes; shortfall {} bytes",
            host.host_budget_bytes, host.deferred_bytes, host.reserve_bytes, host.headroom_bytes, host.shortfall_bytes);
        for item in &host.items {
            let _ = writeln!(out, "host item  {}: {} bytes ({:?})", item.group, item.bytes, item.basis);
        }
    }
    if let Some(ledger) = &report.phase_ledger { ledger.render(&mut out); }
    if let Some(layers) = report.onboard_layers {
        let pool = report.memory_layout.as_ref().map_or(0, |memory| memory.pool_tokens);
        let maximum = report.max_pool_tokens_no_onboard
            .map(|maximum| format!("; max_pool_tokens_no_onboard {maximum}")).unwrap_or_default();
        let _ = writeln!(out, "pool       {pool} tokens admitted with {layers} RTX expert layers{maximum}");
    }
    if let Some(sample) = &report.card_memory_sample {
        let _ = writeln!(out, "card memory: {sample}");
    } else if report.memory_layout.is_some() {
        let _ = write!(out, "card memory: planning tables");
        let untabled = report.untabled_baseline_bytes;
        if untabled > 0 {
            let _ = write!(out, " with {} MiB of CUDA context, and {} MiB that a typical card holds beyond the tables; \
                a server measures both", cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES >> 20, untabled >> 20);
        }
        out.push('\n');
    }
    for line in &report.memory_policy_lines { let _ = writeln!(out, "memory     {line}"); }
    if let Some(warning) = &report.spark_count_warning { let _ = writeln!(out, "warning: {warning}"); }
    if report.disabled_media_bytes > 0 { out.push_str(&format!("media disabled: {} bytes saved\n", report.disabled_media_bytes)); }
    if let Some(cap) = report.max_image_tokens {
        let _ = writeln!(out, "image cap  {cap} merged tokens per image (detail=low 256); BF16 residual");
    }
    if let Some(encoder) = &report.encoder {
        let arch = if matches!(encoder.kind, encoder::EncoderKind::Rtx { .. }) { "vision.sm120" } else { "vision.sm121" };
        let attention = report.vision_attention_label.unwrap_or_else(|| match report.family.as_deref() {
            Some("qwen4") => "Qwen full-image head72 attention",
            Some("glm5_flash") => "GLM Flash full-image head64 attention",
            Some("muse_spark") => "Muse axial/window attention",
            Some("mistral_large4") => "Pixtral full-image head128 attention",
            _ => "MiMo key-0 attention",
        });
        let _ = writeln!(out, "vision     {:?}: {}; weights {} scratch {} bytes; {} ({attention}); shortfall {} bytes", encoder.kind, encoder.reason, encoder.weights, encoder.scratch, arch, encoder.shortfall);
        let _ = writeln!(out, "media hash {}", report.encoder_plan_hash);
    }
    if let Some(encoder) = &report.audio_encoder {
        let arch = if matches!(encoder.kind, encoder::EncoderKind::Rtx { .. }) { "audio.sm120" } else { "audio.sm121" };
        let _ = writeln!(out, "audio      {:?}: {}; weights {} scratch {} bytes; {}; shortfall {} bytes", encoder.kind,
            encoder.reason, encoder.weights, encoder.scratch, arch, encoder.shortfall);
    }
    let _ = writeln!(out, "snapshot   {}", report.snapshot);
    if let Some(companion) = &report.companion {
        let _ = writeln!(out, "companion  {}: {}", companion.source, companion_tensors(&companion.tensors));
    }
    let _ = writeln!(out, "arch       {}", report.architectures.join(", "));
    if let Some(quantization) = &report.quantization {
        let _ = writeln!(out, "quant      {quantization}");
    }
    for (module, numerics) in &report.module_numerics {
        let _ = writeln!(out, "numerics   {module}: {numerics:?} (checkpoint declaration)");
    }
    for resolution in &report.fp8_prefill {
        let _ = writeln!(out, "fp8-prefill {}: {:?}{}", resolution.group, resolution.mode,
            resolution.scratch_owner.as_ref().map_or(String::new(), |owner| format!(" (scratch: {owner}, already charged)")));
    }
    for optimization in &report.precision_optimizations {
        let _ = writeln!(out, "precision  {optimization}");
    }
    for deviation in &report.numerics_deviations {
        let _ = writeln!(out, "deviation  {deviation}");
    }
    match (&report.family, &report.spec) {
        (Some(family), Some(spec)) => {
            let runtime = if let Some(fitq2) = &report.fitq2 {
                // Family layouts can carry the resident owners in the solver placement.
                if fitq2.resident_accounting.is_some() || (family == "deepseek_v41" && report.executable()) {
                    if report.runtime == Some(RuntimeStatus::Serving) {
                        "native FITQ executable"
                    } else {
                        "native FITQ staging only"
                    }
                } else {
                    "native FITQ inventory only"
                }
            } else {
                match report.runtime {
                    Some(RuntimeStatus::Serving) => "serving",
                    _ => "planned (execution path not written yet)",
                }
            };
            let _ = writeln!(out, "family     {family}: {runtime}");
            let moe_layers = spec.moe_layers();
            let _ = write!(
                out,
                "spec       hidden {}, vocab {}, {} layers ({} MoE)",
                spec.hidden,
                spec.vocab,
                spec.layers.len(),
                moe_layers
            );
            if let Some(moe) = &spec.moe {
                let _ = write!(
                    out,
                    ", {} experts top-{} (intermediate {}, {} shared, {})",
                    moe.experts, moe.top_k, moe.intermediate, moe.shared_experts, moe.scoring
                );
            }
            let _ = writeln!(out);
            let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
            for layer in &spec.layers {
                let label = match &layer.attention {
                    AttentionKind::CompressedMla { ratio, indexer } => {
                        format!("compressed-mla r{ratio}{}", if *indexer { "+idx" } else { "" })
                    }
                    AttentionKind::MlaDsa { indexer } => format!("mla-dsa{}", if *indexer { "+idx" } else { "(shared idx)" }),
                    AttentionKind::Gqa { heads, kv_heads, head_dim } => format!("gqa {heads}/{kv_heads}x{head_dim}"),
                    AttentionKind::BlockSparseGqa { heads, kv_heads, head_dim, block, topk_blocks, .. } =>
                        format!("block-sparse-gqa {heads}/{kv_heads}x{head_dim} top{topk_blocks}x{block}"),
                    AttentionKind::SlidingGqa { window, sinks, .. } => {
                        format!("swa-gqa w{window}{}", if *sinks { "+sink" } else { "" })
                    }
                    AttentionKind::Kda => "kda".into(),
                    AttentionKind::Mla { rope, output_gate } => format!("mla{}{}",
                        if *rope { "" } else { " nope" }, if *output_gate { "+gate" } else { "" }),
                    AttentionKind::ShortConv { width } => format!("short-conv-{width}"),
                    AttentionKind::GatedDeltaNet => "gated-deltanet".into(),
                    AttentionKind::Gdp { qk_heads, qk_dim, v_dim, householder, conv_kernel, .. } =>
                        format!("gdp-r{householder} {qk_heads}x({qk_dim}/{v_dim}) conv{conv_kernel}"),
                    AttentionKind::SparseMqa { heads, kv_heads, head_dim, topk, indexer } =>
                        format!("dsa-mqa {heads}/{kv_heads}x{head_dim} top{topk}{}", if *indexer { "+idx" } else { "(shared idx)" }),
                };
                *kinds.entry(label).or_default() += 1;
            }
            let _ = writeln!(
                out,
                "attention  {}",
                kinds.iter().map(|(k, n)| format!("{k} x{n}")).collect::<Vec<_>>().join(", ")
            );
            if let Some(speculator) = &spec.speculator {
                let _ = writeln!(out, "speculator {}", serde_json::to_string(speculator).unwrap_or_default());
            }
            for table in &spec.tables {
                let _ = writeln!(out, "table      {} on layers {:?}", table.name, table.layers);
            }
            for note in &spec.notes {
                let _ = writeln!(out, "note       {note}");
            }
        }
        (Some(family), None) if report.fitq2.is_some() => {
            if report.fitq2.as_ref().is_some_and(|f| f.resident_accounting.is_some()) {
                let status = if report.runtime == Some(RuntimeStatus::Serving) { "executable" } else { "staging only" };
                let _ = writeln!(out, "family     {family}: native FITQ {status}");
            } else {
                let _ = writeln!(out, "family     {family}: native FITQ inventory only");
            }
        }
        (Some(family), None) => {
            let _ = writeln!(out, "family     {family}: configuration refused ({})",
                report.config_error.as_deref().unwrap_or("no spec"));
        }
        _ => {
            let _ = writeln!(out, "family     not recognized");
        }
    }
    if let Some(fitq) = &report.fitq2 {
        let _ = writeln!(out, "FITQ bytes {} stored ({} exact, {} dense, {} routed, {} input signs, {} inactive)",
            fitq.stored_bytes, fitq.exact_bytes, fitq.dense_bytes, fitq.routed_bytes,
            fitq.input_sign_bytes, fitq.inactive_bytes);
        if fitq.routed_tp > 0 && fitq.routed_ep > 0 && !fitq.routed_per_rank.is_empty() {
            if let Ok(per_rank) = fitq.per_rank_routed_bytes() {
                let _ = writeln!(
                    out,
                    "FITQ routed EP{}xTP{} ({} bytes/rank matrix slices)",
                    fitq.routed_ep, fitq.routed_tp, per_rank
                );
            }
        }
        if let Some(acc) = &fitq.resident_accounting {
            let _ = writeln!(out, "FITQ stage {} resident ({} other, {} transient peak; routed {:?})",
                acc.total_resident_bytes, acc.other_bytes, acc.peak_transient_staging_bytes,
                fitq.expert_tile_order.unwrap_or_default());
        }
    }
    if !report.components.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "{:<18} {:>8} {:>9}  {:<13} {:<9} formats", "component", "tensors", "GiB", "placement", "status");
        for c in &report.components {
            let formats = c.formats.iter().map(|(f, n)| format!("{f} x{n}")).collect::<Vec<_>>().join(", ");
            let status = match c.status {
                Status::Ready => "ready",
                Status::MissingKernel => "MISSING",
                Status::Planned => "planned",
                Status::Unused => "unused",
                Status::Disabled => "disabled",
            };
            let _ = writeln!(
                out,
                "{:<18} {:>8} {:>9.2}  {:<13} {:<9} {}",
                c.component.label(),
                c.tensors,
                c.bytes as f64 / GIB,
                c.owner.label(report.placement),
                status,
                formats
            );
        }
        if let Some(storage) = report.expert_storage {
            let _ = writeln!(out, "exl3 map   {}", storage.describe());
        }
        let rejected: Vec<&ComponentPlan> =
            report.components.iter().filter(|c| c.status == Status::MissingKernel && c.rejected > 0).collect();
        if !rejected.is_empty() {
            let _ = writeln!(out, "\nrejected weights:");
            for c in rejected {
                for r in c.rejections.iter().take(3) {
                    let _ = writeln!(out, "  {:<16} {}: {}", c.component.label(), r.tensor, r.reason);
                }
                if c.rejected > 3 {
                    let _ = writeln!(out, "  {:<16} ... {} more", c.component.label(), c.rejected - 3);
                }
            }
        }
        let _ = writeln!(out);
        for (owner, bytes) in &report.bytes_by_owner {
            let per = if owner.starts_with("spark") {
                format!(" ({:.1} GiB on the widest rank)", *bytes as f64 * report.spark_rank_share / GIB)
            } else {
                String::new()
            };
            let _ = writeln!(out, "total {:<12} {:>9.2} GiB{per}", owner, *bytes as f64 / GIB);
        }
    }
    if let Some(cache) = &report.cache_requirements {
        let context = cache.checkpoint_max_context_tokens.map_or("missing".to_string(), |v| v.to_string());
        let capability = if cache.compiled_index_extent_required {
            "serving manifest must provide the compiled index extent"
        } else { "dynamic context extent" };
        let _ = writeln!(out, "context    checkpoint maximum {context}; {capability}");
        let floor = cache.requested_kv_floor_tokens.map_or("unresolved".to_string(), |v| v.to_string());
        let _ = writeln!(out, "KV target  {floor} tokens (common default pool); C{} with {} state/ring slots",
            cache.concurrency, cache.state_slots);
        for layout in &cache.target_only_layouts {
            let placement = match layout.placement {
                cuteafd_loader_placement::serving_capacity::KvPlacement::SingleDevice => "one owner",
                cuteafd_loader_placement::serving_capacity::KvPlacement::Replicated => "replicated KV",
                cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedHeads => "partitioned KV heads",
                cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedLayers => "partitioned KV layers/sources",
                cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedContext => "partitioned KV context",
            };
            for (rank, cost) in layout.ranks.iter().enumerate() {
                let bytes_per_token = cost.persistent_unit_bytes as f64 / layout.logical_unit_rows as f64;
                let state_gib = cost.active_state_per_sequence_bytes as f64 * f64::from(cache.state_slots) / GIB;
                let pool = cache.requested_kv_floor_tokens.map_or("unresolved".to_string(), |tokens| {
                    let units = tokens.div_ceil(layout.logical_unit_rows);
                    format!("{:.2} GiB", units as f64 * cost.persistent_unit_bytes as f64 / GIB)
                });
                let _ = writeln!(out, "  {} RTX rank {rank}: {placement}, {bytes_per_token:.0} KV B/token, \
                    target {pool}, active state {state_gib:.2} GiB, mark {:.2} MiB/slot",
                    layout.ranks.len(), cost.retained_mark_bytes as f64 / (1u64 << 20) as f64);
            }
        }
        for unavailable in &cache.unavailable_layouts {
            let _ = writeln!(out, "  {} RTX cache layout: {}", unavailable.coordinator_ranks, unavailable.reason);
        }
        let _ = writeln!(out, "  storage costs only: runtime admission must also reserve actual weights, modules, \
            all workspace shapes, prefix marks, transport and optional drafters against each GPU's live budget");
    }
    if !report.unclassified.is_empty() {
        let _ = writeln!(out, "\nunclassified tensors: {}", report.unclassified.len());
        for name in report.unclassified.iter().take(10) {
            let _ = writeln!(out, "  {name}");
        }
    }
    for role in &report.role_readiness {
        let _ = writeln!(out, "role {}: {} required shards, {} unavailable tensor headers", role.role,
            role.required_shards.len(), role.unavailable.len());
        for missing in role.unavailable.iter().take(3) {
            let _ = writeln!(out, "  {}: {}", missing.tensor, missing.reason);
        }
    }
    if !report.unneeded_missing_shards.is_empty() {
        let _ = writeln!(out, "absent unneeded shards (info): {:?}", report.unneeded_missing_shards);
    }
    if !report.missing_shards.is_empty() {
        let _ = writeln!(out, "\nmissing shards: {}", report.missing_shards.len());
    }
    if let Some(experts) = &report.experts {
        let local = match &experts.local {
            Ok(package) => package.clone(),
            Err(_) => "none".into(),
        };
        let _ = writeln!(out, "experts    {}: Spark worlds {:?}; local {local}", experts.package, experts.spark_worlds);
    }
    if report.spec.is_some() && report.bytes_by_owner.keys().any(|o| o != "rtx") {
        let min = report.min_spark_ranks.map_or("no Spark layout fits".into(), |r| format!(">= {r} Spark ranks"));
        let at = match report.placement {
            ExpertPlacement::Local => "local-only".into(),
            ExpertPlacement::Sparks { ranks } => format!("{ranks} ranks"),
        };
        let verdict = match (report.placement_supported, report.fits) {
            (false, _) => "UNSUPPORTED",
            (true, true) => "fits",
            (true, false) => "DOES NOT FIT",
        };
        let _ = writeln!(out, "capacity   routed experts need {min}; at {at}: {verdict} (Spark budget {:.1} GiB/rank)",
            report.spark_budget_bytes as f64 / GIB);
    }
    let verdict = if report.executable() { "READY to serve" } else { "NOT servable by this build" };
    let _ = writeln!(out, "\nverdict    {verdict}");
    if !report.hints.is_empty() {
        let _ = writeln!(out, "\n--- hints for a code agent ---");
        for hint in &report.hints {
            let _ = writeln!(out, "* {}\n  {}", hint.what, hint.how);
        }
    }
    out
}

