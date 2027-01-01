//! NemoChonk physical owners for the shared contract planner (`solve_prepared`, #962 / #967).
//!
//! One recipe charges every owner rankwise and separately, by name (`other_bytes == 0`):
//!
//! | Owner | Where | Sized by |
//! |---|---|---|
//! | `nemochonk.r{g}.weights` | each GPU | header-exact trunk core arena (Ask #301 BF16 default or opt-in MXFP8 E4M3+UE8M0) |
//! | `nemochonk.r{g}.gdp.state` / `.gdp.conv` | each GPU | `CONCURRENCY` (1..=64) Rank-3 GDP state slots |
//! | `nemochonk.r{g}.gdp.marks` | each GPU | retained prefix GDP marks (shared mark policy or `PREFIX_SLOTS`) |
//! | `nemochonk.r{g}.gdp.replay` | each GPU | `DECODE_ROWS` (64/128) Rank-3 GDP verify replay scratch, with MTP on |
//! | `nemochonk.r{g}.gdp.scratch`, `.decode`, `.unit.{w}` | each GPU | step planes (`workspace::RankStep::planes`) |
//! | `nemochonk.r{g}.dsa.pages` | each GPU owning DSA blocks | pool pages (`4/4` Nano, `6/6` Flash on TP2): KV + 132 B FP8 indexer |
//! | `nemochonk.r{g}.peer.*` | each GPU of a pair | TP2 reduce exchange |
//! | `nemochonk.head.logits`, `selector.*` | head GPU | vocabulary at `DECODE_ROWS` |
//! | `nemochonk.head.blas` | head GPU, whole head | cuBLAS workspace |
//! | `nemochonk.head.half`, `nemochonk.r0.head.half` | both GPUs, split head | half the vocabulary at `DECODE_ROWS` |
//! | `nemochonk.mtp.*` | head GPU | MTP core arena, MTP MXFP4 experts arena, MTP DSA+indexer pages, scratch, expert workspace |
//! | `nemochonk.mtp.uploads.{plane}`, `nemochonk.mtp.draft.staging` | pinned host | MTP ordered uploads and per-step depth-3 draft staging |
//! | `nemochonk.r{g}.experts.{n}`, `.workspace` | onboarding GPUs | header-exact MXFP4 routed layers `[..n]` (whole on 1 RTX, TP2 halves on 2 RTX) |
//! | `nemochonk.spark{r}.experts.{n}`, `.execution`, `.io.*`, `.runtime` | Spark ranks | header-exact `LayerShard` MXFP4 slices of layers `[n..]` + attic-aligned backing |
//! | `nemochonk.vision.weights`, `.scratch` | Spark rank 0 (`VISION=auto` with Sparks) else GPU 0 | header-exact Pixtral 30L tower + projector + scratch |
//! | graph envelope | each GPU | provisional pre-census decode-graph envelope |
use cuteafd_core::memory_layout::{Category, DriverPageTableModel, MemoryKind};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use cuteafd_loader_io::shared::vocabulary::HalfHeadLayout;
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
use cuteafd_loader_placement::placement::{
    self,
    planner::{
        self as p, Activation, Allocation, ByteCurve, Component, ComponentKind, Device, Domain,
        Lifetime, Location, Phase, Refusal, Variable,
    },
    FfnMode, LayerMode,
};
use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_loader_plan::{
    plan::{
        encoder::{self, EncoderGpuBudget, EncoderHardware, EncoderPlacement, EncoderSparkBudget},
        MediaMode,
    },
    placement::still_encoder::StillEncoder,
};
use std::collections::BTreeMap;

use crate::families::nemochonk::{
    cache::{self, DsaPages, GdpLayout, MtpPages},
    config::{CoreNumericsMode, NemoChonkConfig},
    weights::{head_owner, head_rank, splits_head_with, MtpExpertBackend, Packed, RoutedBackend, RoutedLayer},
    workspace::{self, RankStep},
};

pub mod spark_pool;

fn spark_weights(layers: &[RoutedLayer], rank: usize) -> Packed {
    let mut packed = Packed::default();
    for layer in layers {
        packed.extend(layer.spark[rank]);
    }
    packed
}

pub const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

/// 1 RTX keeps every block whole on GPU 0; 2 RTX splits GDP heads and dense/shared FFNs
/// while assigning each DSA block whole to an alternating GPU owner.
pub use cuteafd_loader_placement::placement::executor_modes::NEMOCHONK as EXECUTOR;

/// Number of prefill slots supported by the NemoChonk executor.
pub const MAX_WAVES: u64 = 3;

/// Capability surface validated identically by the planner (`cuteafd plan`) and runtime
/// launch (`options::resolve` + `startup::check`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServingRequest {
    pub gpus: usize,
    pub sparks: usize,
    pub has_vision: bool,
    pub kv: NemoChonkKvFormats,
    pub decode_rows: u64,
    pub decode_graphs: bool,
    pub spark_replies: cuteafd_core::spark_reply::SparkReplyFormats,
    pub prefill_waves: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServingRefusal {
    #[error("NemoChonk serves on 1 or 2 RTX coordinator GPUs; requested {gpus}")]
    SplitDevice { gpus: usize },
    #[error("NemoChonk supports at most 8 Spark ranks (requested {sparks})")]
    TooManySparks { sparks: usize },
    #[error("NemoChonk --gqa-kv-cache supports fp8 (528 B), bf16 (1024 B), i8 (544 B) or i8:i4 (416 B), not {}", .0.label())]
    UnsupportedDsaKv(cuteafd_core::GqaRowServingLayout),
    #[error("NemoChonk decode programs are exported at DECODE_ROWS 64 and 128, not {decode_rows}")]
    UnsupportedDecodeRows { decode_rows: u64 },
    #[error("NemoChonk Spark replies do not support Ergo per-expert i8 or i6 formats")]
    CompressedSparkReplies,
    #[error("NemoChonk EXL3/FITQ Spark experts require BF16 prefill and decode replies")]
    Exl3SparkReplies,
    #[error("NemoChonk compressed Spark replies require a Nano MXFP4 package with release reply producers")]
    UnpackagedSparkReplies,
    #[error("NemoChonk admits 1..=3 prefill waves, not {waves}")]
    PrefillWaves { waves: u64 },
}

/// Single shared serving capability admission check consumed verbatim by both
/// `plan::families::nemochonk::placement` and `cuteafd-family-nemochonk` (`options` + `startup`).
pub fn check_serving_capabilities(req: &ServingRequest) -> Result<(), ServingRefusal> {
    if !matches!(req.gpus, 1 | 2) {
        return Err(ServingRefusal::SplitDevice { gpus: req.gpus });
    }
    if req.sparks > 8 {
        return Err(ServingRefusal::TooManySparks { sparks: req.sparks });
    }
    let _ = req.has_vision;
    if !matches!(
        req.kv.dsa,
        cuteafd_core::GqaRowServingLayout::Fp8 | cuteafd_core::GqaRowServingLayout::Bf16
        | cuteafd_core::GqaRowServingLayout::I8 | cuteafd_core::GqaRowServingLayout::I8I4
    ) {
        return Err(ServingRefusal::UnsupportedDsaKv(req.kv.dsa));
    }
    if !matches!(req.decode_rows, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS) {
        return Err(ServingRefusal::UnsupportedDecodeRows {
            decode_rows: req.decode_rows,
        });
    }
    if req.sparks > 0 && req.spark_replies.selects_ergo_format() {
        return Err(ServingRefusal::CompressedSparkReplies);
    }
    if !(1..=MAX_WAVES).contains(&req.prefill_waves) {
        return Err(ServingRefusal::PrefillWaves {
            waves: req.prefill_waves,
        });
    }
    Ok(())
}

/// Only Nano has an MXFP4 Spark package target. The worker also checks
/// that the selected release producers are installed before loading weights.
pub fn check_spark_reply_backend(
    cfg: &NemoChonkConfig,
    routed: &RoutedBackend,
    replies: cuteafd_core::spark_reply::SparkReplyFormats,
) -> Result<(), ServingRefusal> {
    if !replies.can_compress() {
        return Ok(());
    }
    if routed.is_exl3() {
        return Err(ServingRefusal::Exl3SparkReplies);
    }
    if geometry(cfg) != cuteafd_core::ExpertGeometry::NEMOCHONK_NANO {
        return Err(ServingRefusal::UnpackagedSparkReplies);
    }
    Ok(())
}

/// Resolve and validate `EXL3_PREFILL` for NemoChonk checkpoints without a FITQ 2.0 `a8_block_size` (#31367):
/// - `auto` selects A16 (`Policy::Exact`).
/// - `int8` / `rtx:int8` / `sparks:int8` is refused for MXFP4, MCG and MUL1 experts, which have no INT8 programs.
/// - `core:int8` requires a native FITQ 2.0 checkpoint.
/// - `exact` is always `Policy::Exact`.
pub fn check_exl3_prefill(
    request: fitq_prefill::Request,
    routed: &RoutedBackend,
) -> anyhow::Result<fitq_prefill::Policy> {
    check_fitq2_prefill(request, routed, None)
}

/// Validate `EXL3_PREFILL` for native FITQ 2.0 NemoChonk checkpoints (#31367, #1477) and name what the routed
/// experts run, on the cards and on Sparks alike. The checks, in this order:
/// 1. Three-state FITQ 2.0 `a8_block_size` contract (`A8Block::require_a8`): whenever any
///    part (`core` or `routed`) asks for `Int8`, `Default` (omitted) and `Block(128)` pass
///    the block-size check while `WholeToken` (`null`) and `Block(n != 128)` fail closed
///    immediately with `"A8 requires a8_block_size=128"`.
/// 2. Routed experts: a FITQ 2.0 slot package runs INT8 prefill where the request names it. An automatic part
///    stays at 16 bits until `Fitq2Catalog::resolve_prefill` has found the installed programs and names INT8, as
///    `check_fitq2_decode` does for decode. MCG and MUL1 experts (`routed_for_spark_tiers(..., is_gated = false,
///    ...)`) run A16 only and refuse `int8`.
/// 3. Explicit dense INT8 requires a native FITQ 2.0 checkpoint. See [`dense_a8_prefill`].
pub fn check_fitq2_prefill(
    request: fitq_prefill::Request,
    routed: &RoutedBackend,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
) -> anyhow::Result<fitq_prefill::Policy> {
    let asks_a8 = request.core() == fitq_prefill::Request::Int8
        || request.routed() == fitq_prefill::Request::Int8;
    if asks_a8 {
        if let Some(a8) = a8_block {
            a8.require_a8()?;
        }
    }
    let policy = match routed {
        RoutedBackend::Mxfp4 => request.routed_for(None, false)?,
        RoutedBackend::Exl3 { codebook, .. } if codebook.is_fitq() => {
            if request.routed() == fitq_prefill::Request::Int8 {
                fitq_prefill::Policy::Int8
            } else {
                fitq_prefill::Policy::Exact
            }
        }
        RoutedBackend::Exl3 { codebook, tiers, .. } => {
            request.routed_for_spark_tiers(Some(*codebook), tiers, false, false)?
        }
    };
    if a8_block.is_none() && matches!(
        request,
        fitq_prefill::Request::Parts {
            core: fitq_prefill::Mode::Int8,
            ..
        }
    ) {
        anyhow::bail!(
            "{}={request} needs an int8 dense core, which requires native FITQ 2.0 on nemochonk; \
             leave the core part at auto or set it to exact",
            fitq_prefill::KEY
        );
    }
    Ok(policy)
}

/// Native FITQ 2.0 declares the activation contract even when the block key is omitted.
pub fn dense_a8_prefill(
    request: fitq_prefill::Request,
    block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
) -> bool {
    request.fitq_core() == fitq_prefill::Policy::Int8
        && block.is_some_and(|b| b.require_a8().is_ok())
}

/// Validate explicit decode choices. Automatic parts stay unset (16 bits) until
/// `Fitq2Catalog::resolve_decode` checks active MTP tiers and installed programs.
/// - `core:int8` (`core:int8,rtx:exact`) is accepted for native FITQ 2.0 checkpoints on 1 or 2
///   RTX GPUs with or without Sparks, any routed codes,
///   `decode_rows` in `1..=128` (striped in 64-row chunks above 64), and `a8_block_size` compatible
///   with 128 (`Default` or `Block(128)`).
/// - `rtx:int8` (`core:exact,rtx:int8`) is accepted for native FITQ 2.0 routed packages
///   on 1 or 2 RTX GPUs with or without Sparks (`decode_rows <= 128`, `a8_block_size` compatible with 128),
///   for the trunk and the active MTP drafter.
/// - `int8` (`core:int8,rtx:int8`) runs both stacked dense-core INT8 and routed INT8
///   under all routed INT8 preconditions.
/// - Non-FITQ 2.0 checkpoints fail closed for any explicit INT8 selection.
pub fn check_fitq2_decode(
    request: fitq_decode::Request,
    snapshot: &std::path::Path,
    routed: &RoutedBackend,
    is_native_fitq2: bool,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    decode_rows: usize,
    sparks: usize,
) -> anyhow::Result<fitq_decode::Decode> {
    if !request.int8() {
        return Ok(fitq_decode::Decode::EXACT);
    }
    request.check_checkpoint(snapshot, "nemochonk", routed.codebook())?;
    anyhow::ensure!(
        is_native_fitq2,
        "NemoChonk {}={request} requires a native FITQ 2.0 checkpoint; set {}=exact",
        fitq_decode::KEY,
        fitq_decode::KEY
    );
    let decode = request.opt_in();
    if let Some(a8) = a8_block {
        a8.require_a8().map_err(|err| {
            anyhow::anyhow!(
                "NemoChonk FITQ 2.0 {}={request} refused: {err}; set {}=exact",
                fitq_decode::KEY,
                fitq_decode::KEY
            )
        })?;
    }
    if decode.core == fitq_decode::Policy::Int8 {
        decode.check_dense_rows(decode_rows)?;
    }
    if decode.routed == fitq_decode::Policy::Int8 {
        decode.check_routed_rows(decode_rows)?;
        anyhow::ensure!(
            sparks == 0 || a8_block.is_some(),
            fitq_decode::NoInt8("Spark decode needs the native FITQ 2.0 activation block contract".into())
        );
    }
    Ok(decode)
}

/// Admitted SM121 Spark executions for NemoChonk (`decode_rows`, `unit_rows`, `waves`, backend).
pub fn spark_executions_for(
    cfg: &NemoChonkConfig,
    routed: &RoutedBackend,
    decode_rows: u64,
    unit_rows: u64,
    waves: u64,
    routed_decode: fitq_decode::Policy,
) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let decode = u32::try_from(decode_rows)?;
    let programs = fitq_decode::RoutedPrograms {
        decode: routed_decode,
        ..fitq_decode::Policy::Exact.into()
    };
    if routed_decode == fitq_decode::Policy::Int8 {
        anyhow::ensure!(routed.codebook() == Some(cuteafd_loader_io::Exl3Codebook::FitqF32),
            "Spark INT8 decode requires native FITQ 2.0");
    }
    let exports = if routed.is_exl3() {
        programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry(cfg)), 4096)?
    } else {
        cuteafd_loader_plan::plan::spark_executions::SparkBackend::Fp8.exports()
    };
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
        "nemochonk", &exports, Some(decode), unit_rows, waves,
    )?;
    programs.check_spark_executions(&executions)?;
    Ok(executions)
}

/// Admitted SM121 FP8-family Spark executions for NemoChonk (`decode_rows`, `unit_rows`, `waves`).
pub fn spark_executions(
    decode_rows: u64,
    unit_rows: u64,
    waves: u64,
) -> anyhow::Result<cuteafd_core::SparkExecutions> {
    let decode = u32::try_from(decode_rows)?;
    cuteafd_loader_plan::plan::spark_executions::admit_family(
        "nemochonk",
        &cuteafd_loader_plan::plan::spark_executions::SparkBackend::Fp8.exports(),
        Some(decode),
        unit_rows,
        waves,
    )
}

/// Distinct stored MXFP4 intermediate slice widths held by Spark `rank` across `sublayers`
/// (in first-occurrence order, matching `Fp8Worker::package_workspace`). Refuses unknown shapes.
pub fn spark_rank_widths(
    cfg: &NemoChonkConfig,
    sublayers: &[usize],
    sparks: usize,
    rank: usize,
) -> Result<Vec<u32>, Refusal> {
    if crate::plan::families::nemochonk::spark_package_key(cfg).is_none() {
        return Err(invalid(format!(
            "nemochonk unknown Spark expert geometry {:?} (expected NEMOCHONK_NANO or NEMOCHONK_FLASH)",
            geometry(cfg)
        )));
    }
    if sparks == 0 || rank >= sparks {
        return Err(invalid(format!("nemochonk invalid Spark rank {rank} of {sparks}")));
    }
    if sublayers.is_empty() {
        return Err(invalid("nemochonk Spark rank has no assigned remote sublayers"));
    }
    let mut widths = Vec::new();
    for &sublayer in sublayers {
        let shard = cuteafd_core::tp_units::LayerShard::new(
            cfg.moe.expert_hidden_dim,
            32,
            sublayer,
            sparks,
            rank,
        )
        .map_err(|e| invalid(format!("nemochonk Spark MXFP4 slice: {e:?}")))?;
        let stored = cuteafd_core::mxfp4_layouts::generic_stored_width(
            cfg.moe.expert_latent_dim,
            shard.width,
        );
        let stored_u32 = u32::try_from(stored)
            .map_err(|_| Refusal::Overflow("nemochonk Spark stored width"))?;
        if !widths.contains(&stored_u32) {
            widths.push(stored_u32);
        }
    }
    Ok(widths)
}

/// Header-exact weight arena inventories placed by the shared contract planner.
#[derive(Debug, Clone)]
pub struct Inventory {
    pub gpus: usize,
    pub sparks: usize,
    pub core_mode: CoreNumericsMode,
    /// Trunk routed-expert format (MXFP4 vs EXL3/FITQ).
    pub routed_backend: RoutedBackend,
    /// MTP routed-expert format (MXFP4 on plain & hybrid MC `original`/`fp8-compact`, EXL3 on compact views).
    pub mtp_expert_backend: MtpExpertBackend,
    /// Compact trellis core projections (non-empty when `core_mode.is_trellis()`).
    pub compact_core: BTreeMap<String, CoreProjection>,
    /// Block-128 FP8 core projections (non-empty when `core_mode.is_block_fp8()`).
    pub fp8_core: BTreeMap<String, [usize; 2]>,
    /// Trunk core arena per coordinator GPU.
    pub targets: Vec<WeightArenaLayout>,
    /// [`Self::targets`] with 1, 2, ... attention layers moved to card 0; empty where none may move (#1634).
    pub moved_targets: Vec<Vec<WeightArenaLayout>>,
    /// Routed MoE blocks in onboarding order (`routed[..n]` onboard onto RTX).
    pub routed: Vec<RoutedLayer>,
    /// Native 1-layer MTP core arena and its routed-experts arena (both on head GPU).
    pub mtp: Option<(WeightArenaLayout, WeightArenaLayout)>,
    /// Pixtral 30L vision encoder + patch merger + adapter header-exact still tower inventory.
    pub vision: Option<StillTowerInventory>,
    /// Three-state FITQ 2.0 `a8_block_size` declaration (`Some(...)` on native FITQ 2.0).
    pub a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
}

impl Inventory {
    pub fn spark_ingress(&self) -> cuteafd_core::SparkIngress {
        if self.routed_backend.is_exl3() {
            cuteafd_core::SparkIngress::Bf16
        } else {
            cuteafd_core::SparkIngress::Fp8K32
        }
    }
}

/// Unified `#1574` / `#1657` partial/online expert cache contract override for
/// `EXPERT_SWAP_BOUNDARY=static|on` on `1..=2`×RTX + Sparks FITQ 2.0 ungated (`ClampedRelu2`)
/// checkpoints (`None` in default `off` mode).
#[derive(Debug, Clone)]
pub struct PartialCacheContract {
    pub pinned_layers: usize,
    /// Per-card unified weight arena (`len == gpus`) covering whole-pinned `0..pinned_layers`
    /// plus partial-cached remote layers (`None` during `P == 0` zero-partial dry-run).
    pub arena_layouts: Vec<Option<WeightArenaLayout>>,
    /// Exact row capacity bound on RTX expert workspace: `decode_rows` when only decode runs experts on the
    /// card(s), `most_rows` when whole layers are pinned (`P > 0`) or prefill of partial layers splits (#1645).
    pub workspace_rows: usize,
    pub rtx_workspace: workspace::RtxExpertWorkspace,
    pub split: cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing,
    pub online: Option<cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing>,
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialCacheFallback {
    /// All routed layers already live on cards (`ref_off_onboard_layers >= routed.len()`).
    AllLayersOnCards,
    /// Every layer the Sparks hold is stored compactly, and those are never cached expert by expert (#1646).
    OnlyCompactLayers,
    /// GPU 0 had insufficient VRAM above the locked KV pool for split/pull buffers or partial experts.
    CardVramShortfall { detail: String },
    /// One or more Sparks lacked capacity for the remote expert layers plus online export buffers.
    SparkCapacityShortfall { detail: String },
    /// Another non-GPU / non-Spark budget (e.g. pinned host memory) lacked headroom.
    HostOrOtherShortfall { detail: String },
}

/// Opt-in `#1574` `EXPERT_SWAP_BOUNDARY=static|on` configuration passed into [`admit_with_boundary`].
#[derive(Debug, Clone, Default)]
pub struct ExpertSwapOptions {
    pub boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Whether the card computes its experts of partial layers in prefill too (#1645).
    pub prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard,
    /// Optional diagnostic byte cap on the partial expert cache arena.
    pub budget_bytes: Option<u64>,
    /// Optional diagnostic per-layer expert preference permutation (keyed by consolidated sublayer ID).
    pub ranking: Option<BTreeMap<usize, Vec<usize>>>,
    /// Where a server saves its decode use; its file ranks the experts unless `ranking` does.
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
}

/// Solved NemoChonk admission honoring `EXPERT_SWAP_BOUNDARY=off|static|on`.
#[derive(Debug, Clone)]
pub struct AdmittedFitq2Boundary {
    pub settings: Settings,
    pub solved: p::ResolvedPlan,
    pub no_onboard: Option<u64>,
    pub encoder: Option<EncoderPlacement>,
    pub placement: placement::Placement,
    /// Admitted `#1574` unified partial/online expert cache (`None` in `EXPERT_SWAP_BOUNDARY=off`
    /// or when fallback to whole-layer `off` occurs).
    pub partial_expert_cache:
        Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    /// Complete Spark ownership and the available overlap for finite-pool planning.
    pub spark_pool: Option<spark_pool::SparkPool>,
    /// Exact cause when an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off`.
    pub partial_cache_fallback: Option<PartialCacheFallback>,
}

/// Admission request settings for one NemoChonk solve.
#[derive(Debug, Clone)]
pub struct Settings {
    pub context: p::Context,
    pub pool: Option<u64>,
    pub target: Option<u64>,
    /// Active Rank-3 GDP state slots (`CONCURRENCY`, 1..=64, default 16).
    pub slots: u64,
    /// Device-resident retained GDP prefix marks.
    pub marks: u64,
    /// Per-lane verify/decode rows (`DECODE_ROWS`, 1..=128, default 64).
    pub decode_rows: u64,
    pub device_sampling: bool,
    pub prefill: p::PrefillShape,
    pub kv: NemoChonkKvFormats,
    pub onboard: p::Pin<u64>,
    /// Native 1-layer MTP drafting (enables MTP arenas, MTP KV pages, and Rank-3 GDP replay scratch).
    pub mtp: bool,
    /// Vision placement policy (`VISION=auto`: Spark-first via shared `StillEncoder` with RTX fallback).
    pub vision: MediaMode,
    /// Number of Spark vision replicas (`VISION_REPLICAS`, default 1).
    pub vision_replicas: usize,
    /// Optional planner-resolved physical Spark vision peer ranks (`--vision-peer-ranks`),
    /// constraining the live solve to the exact Spark workers launched with `--encoder`.
    pub vision_peer_ranks: Option<Vec<usize>>,
    /// Host media embedding cache bytes (`MEDIA_CACHE_BYTES`).
    pub media_cache_bytes: u64,
    pub graphs: bool,
    /// Host-tier prefix quota and chunk bytes.
    pub host_prefix: Option<(u64, u64)>,
    pub replies: cuteafd_core::spark_reply::SparkReplyFormats,
    pub weight_limit: Option<placement::ResidentWeights>,
    pub peer_diagnostics: bool,
    /// Exact manifest-measured trunk RTX expert workspace (`scratch`, `output`; `output == 0` for single-buffer EXL3).
    pub rtx_expert_workspace: Option<workspace::RtxExpertWorkspace>,
    /// Exact manifest-measured MTP expert workspace (`scratch`, `output`; `output == 0` for single-buffer EXL3).
    pub mtp_expert_workspace: Option<workspace::RtxExpertWorkspace>,
    /// `EXL3_PREFILL` request: for a FITQ 2.0 checkpoint the resolved one (`Fitq2Catalog::resolve_prefill`), whose
    /// routed part names INT8 or 16 bits. An automatic part prefills at 16 bits.
    pub fitq_prefill: fitq_prefill::Request,
    /// `EXL3_DECODE` selection (resolved before sizing RTX and Spark workspaces).
    pub fitq_decode: fitq_decode::Decode,
    /// Optional per-GPU exact dense trellis body scratch overrides (`nemochonk.r{g}.trellis.scratch`).
    pub trellis_scratch: Option<Vec<u64>>,
    /// Optional exact target vocabulary head dense trellis scratch override (`nemochonk.head.trellis.scratch`; a split
    /// head's halves have the same size on both GPUs).
    pub head_trellis_scratch: Option<u64>,
    /// Optional exact MTP dense trellis scratch override (`nemochonk.mtp.trellis.scratch`).
    pub mtp_trellis_scratch: Option<u64>,
    /// Exact package-derived SM121 Spark EXL3 execution workspaces per rank (`spark_slots::catalog_owner_bytes_with`).
    pub spark_exl3_workspaces: Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>,
    /// Opt-in `#1574` unified partial/online expert cache contract (`None` by default when `EXPERT_SWAP_BOUNDARY=off`).
    pub partial_expert_cache: Option<PartialCacheContract>,
    /// True when `KV_TIER=spark|spark-ddr5` requires 4 KiB dma-buf exportable DSA KV/indexer
    /// backings (`DMABUF_AFFINE_OVERALLOC_BYTES` per backing, `other_bytes == 0`; `false` when `off|host-ddr5`).
    pub dmabuf_kv: bool,
    /// Exact planned `#1623` `KV_TIER` host-vault sizing when `KV_TIER != off`.
    /// When `Some`, replaces coarse `HostPrefixOwners` so `cuteafd plan` and runtime startup
    /// charge the exact pinned bytes and chunk layout allocated by `KvTierRuntime`.
    pub kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
}

fn invalid(what: impl Into<String>) -> Refusal {
    Refusal::InvalidFact(what.into())
}

fn refusal(error: anyhow::Error) -> Refusal {
    invalid(format!("nemochonk: {error:#}"))
}

fn fixed(
    id: impl Into<String>,
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    category: Category,
    group: &str,
    maximum: u64,
) -> Option<Component> {
    (bytes > 0).then(|| {
        Component::allocation(
            Allocation::buffer(id, location, bytes, lifetime, category, group),
            ByteCurve::fixed(bytes, maximum),
            false,
            maximum,
        )
    })
}

fn when(mut components: Vec<Component>, activation: &Activation) -> Vec<Component> {
    for component in &mut components {
        component.activation = activation.clone();
    }
    components
}

pub fn counts(inv: &Inventory) -> Vec<usize> {
    (0..=inv.routed.len()).collect()
}

/// Page curve for one GPU's DSA KV + FP8 indexer pages across `backings` separate device buffers.
pub fn dsa_curve(page_bytes: u64, backings: u64, maximum: u64) -> ByteCurve {
    dsa_curve_with_dmabuf(page_bytes, backings, maximum, false)
}

/// Page curve for one GPU's DSA KV + FP8 indexer pages with optional per-backing
/// `DMABUF_AFFINE_OVERALLOC_BYTES` dma-buf export headroom (`KV_TIER=spark|spark-ddr5`).
pub fn dsa_curve_with_dmabuf(
    page_bytes: u64,
    backings: u64,
    maximum: u64,
    dmabuf: bool,
) -> ByteCurve {
    let first = if dmabuf {
        page_bytes.saturating_add(
            backings.saturating_mul(cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64),
        )
    } else {
        page_bytes
    };
    ByteCurve::paged(
        first,
        page_bytes,
        p::SM120_ALLOCATION_GRANULARITY_BYTES,
        backings,
        maximum,
    )
}

/// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`)
/// matching `PrefixFamilyPageMapper::from_family_with_devices` 1:1 on both 1-GPU (`Whole`) and
/// 2-GPU (`Layers` alternating whole DSA blocks, per-GPU single-device groups!).
pub fn spark_kv_components(
    cfg: &NemoChonkConfig,
    gpus: usize,
    kv_dsa: cuteafd_core::GqaRowServingLayout,
) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
    anyhow::ensure!(
        matches!(gpus, 1 | 2),
        "NemoChonk Spark KV tiering supports 1 or 2 coordinator GPUs (got {gpus})"
    );
    let rows = cache::PAGE_ROWS;
    let mut out = Vec::new();
    for rank in 0..gpus {
        let dsa = DsaPages::new(cfg, rank, gpus, kv_dsa)?;
        let kv_page = if dsa.layers > 0 {
            anyhow::ensure!(
                dsa.kv_page_stride > 0 && dsa.kv_page_stride % rows == 0,
                "invalid NemoChonk DSA KV page bytes ({}) for {rows} rows",
                dsa.kv_page_stride
            );
            Some(cuteafd_core::remote_arena::KvBankPage {
                page_bytes: dsa.kv_page_stride,
                records_per_page: rows,
                record_bytes: dsa.kv_page_stride / rows,
                format_version: 1,
                bms: None,
            })
        } else {
            None
        };
        let idx_page_bytes = dsa.indexer_record_bytes * rows;
        let idx_page = if dsa.indexer_layers > 0 {
            anyhow::ensure!(
                idx_page_bytes > 0 && idx_page_bytes % rows == 0,
                "invalid NemoChonk DSA indexer page bytes ({idx_page_bytes}) for {rows} rows"
            );
            Some(cuteafd_core::remote_arena::KvBankPage {
                page_bytes: idx_page_bytes,
                records_per_page: rows,
                record_bytes: dsa.indexer_record_bytes,
                format_version: 1,
                bms: None,
            })
        } else {
            None
        };
        match (kv_page, idx_page) {
            (Some(kv), Some(idx)) if kv == idx => {
                let banks = u32::try_from(dsa.layers + dsa.indexer_layers)?;
                out.push((banks, kv));
            }
            (kv, idx) => {
                if let Some(kv) = kv {
                    out.push((u32::try_from(dsa.layers)?, kv));
                }
                if let Some(idx) = idx {
                    out.push((u32::try_from(dsa.indexer_layers)?, idx));
                }
            }
        }
    }
    anyhow::ensure!(
        !out.is_empty(),
        "NemoChonk Spark KV tiering found zero owned DSA KV/indexer banks"
    );
    Ok(out)
}

/// Converge NemoChonk `#1519`/`#1623` Spark KV-tier vault capacity with exact host mark-vault
/// sizing, re-solving at most 3 times and always validating the state produced by the final
/// (3rd) refinement update before failing closed (never executing an unvalidated 4th re-solve).
#[allow(clippy::too_many_arguments)]
pub fn finalize_kv_tier_host_with_readmit<State>(
    cfg: &NemoChonkConfig,
    gpus: usize,
    sparks: usize,
    kv_dsa: cuteafd_core::GqaRowServingLayout,
    kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    raw_host_quota: u64,
    explicit_host_budget: bool,
    target_pool_tokens: Option<u64>,
    host_geom: cuteafd_core::prefix::HostCacheGeometry,
    entries: u64,
    prefix_min_tokens: Option<u64>,
    label: &str,
    mut kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    mut state: State,
    solved_of: impl Fn(&State) -> &p::ResolvedPlan,
    mut readmit: impl FnMut(Option<cuteafd_core::prefix::KvTierHostVaultPlan>) -> anyhow::Result<State>,
) -> anyhow::Result<(
    Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    State,
    Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
)> {
    use anyhow::Context as _;
    if !kv_tier.uses_spark() {
        return Ok((kv_tier_host, state, None));
    }
    let components = spark_kv_components(cfg, gpus, kv_dsa)?;
    for pass in 0..=3 {
        let spark_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            solved_of(&state),
            sparks,
            cache::PAGE_ROWS as u16,
            &components,
            target_pool_tokens,
        )
        .with_context(|| {
            format!(
                "{label} KV_TIER={} Spark vault admission refused",
                kv_tier.label()
            )
        })?;
        let exact = Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                kv_tier,
                raw_host_quota,
                explicit_host_budget,
                spark_plan.runtime_capacity_units()?,
                host_geom,
                entries,
                prefix_min_tokens,
            )
            .with_context(|| format!("{label} KV_TIER exact host vault sizing"))?,
        );
        if exact == kv_tier_host {
            return Ok((kv_tier_host, state, Some(spark_plan)));
        }
        if pass == 3 {
            break;
        }
        kv_tier_host = exact;
        state = readmit(kv_tier_host)?;
    }
    anyhow::bail!(
        "{label} KV_TIER={} host vault admission failed to converge within 3 refinement passes",
        kv_tier.label()
    )
}

/// Pool bytes per page on `gpu`: owned trunk DSA layers (KV + FP8 indexer) plus MTP on head GPU.
pub fn page_bytes(cfg: &NemoChonkConfig, s: &Settings, gpu: usize, gpus: usize) -> Result<u64, Refusal> {
    let dsa = DsaPages::new(cfg, gpu, gpus, s.kv.dsa).map_err(refusal)?;
    let mtp = if s.mtp && gpu == head_rank(gpus) {
        MtpPages::new(cfg, s.kv.draft).map_err(refusal)?.map_or(0, |p| p.page_bytes())
    } else {
        0
    };
    dsa.page_bytes()
        .checked_add(mtp)
        .ok_or(Refusal::Overflow("nemochonk page bytes"))
}

/// Peak live CUDA streams per coordinator GPU.
pub fn live_streams(gpus: usize, gpu: usize, sparks: usize, host_prefix: bool) -> u64 {
    3 + u64::from(gpus == 2) + u64::from(gpu == 0 && sparks > 0) + 2 * u64::from(host_prefix)
}

/// Construct the shared `StillEncoder` candidate set from `Inventory::vision` and solved budgets.
fn build_still_encoder(
    inv: &Inventory,
    settings: &Settings,
    budgets: &[p::Budget],
) -> Result<Option<StillEncoder>, Refusal> {
    let inventory = inv.vision.as_ref();
    let mode = settings.vision;
    let replicas = settings.vision_replicas;
    let pinned_spark_ranks = settings.vision_peer_ranks.as_deref();
    let media_cache_bytes = settings.media_cache_bytes;
    if mode == MediaMode::Off {
        if pinned_spark_ranks.is_some() {
            return Err(invalid("VISION=off cannot constrain Spark vision peer ranks"));
        }
        return Ok(None);
    }
    let Some(inventory) = inventory else {
        if pinned_spark_ranks.is_some() {
            return Err(invalid(
                "pinned Spark vision peer ranks require a bundled Pixtral vision tower",
            ));
        }
        return if mode == MediaMode::Auto {
            Ok(None)
        } else {
            Err(invalid("explicit VISION placement requires a bundled Pixtral vision tower"))
        };
    };
    if !(1..=8).contains(&replicas) {
        return Err(invalid(format!(
            "NemoChonk VISION_REPLICAS {replicas} must be in 1..=8"
        )));
    }
    if matches!(mode, MediaMode::Rtx(_)) {
        if pinned_spark_ranks.is_some() {
            return Err(invalid("VISION=rtx cannot constrain Spark vision peer ranks"));
        }
        if replicas > 1 {
            return Err(invalid(
                "NemoChonk VISION=rtx supports a single coordinator replica",
            ));
        }
    }
    let mut hardware = EncoderHardware {
        v41: false,
        gpus: Vec::new(),
        sparks: Vec::new(),
    };
    for budget in budgets {
        for location in &budget.locations {
            match *location {
                Location {
                    device: Device::Coordinator(rank),
                    domain: Domain::Device,
                } => {
                    if usize::from(rank) != hardware.gpus.len() {
                        return Err(invalid("still encoder coordinator budgets are not rank ordered"));
                    }
                    hardware.gpus.push(EncoderGpuBudget {
                        free_bytes: budget.available()?,
                        kv_target_bytes: 0,
                    });
                }
                Location {
                    device: Device::Spark(rank),
                    domain: Domain::Managed,
                } => {
                    hardware.sparks.push(EncoderSparkBudget {
                        rank: usize::from(rank),
                        host: format!("spark{rank}"),
                        idle: false,
                        expert_bytes: 0,
                        free_bytes: budget.available()?,
                    });
                }
                _ => {}
            }
        }
    }
    let _ = encoder::V41_SPARK_CUDA_OVERHEAD_BYTES;
    if let Some(pinned) = pinned_spark_ranks {
        if !matches!(mode, MediaMode::Auto | MediaMode::Spark(_)) {
            return Err(invalid(
                "pinned Spark vision peer ranks require Spark or auto vision placement",
            ));
        }
        if pinned.is_empty() || pinned.len() != replicas {
            return Err(invalid(format!(
                "pinned Spark vision peer ranks count {} differs from vision_replicas {replicas}",
                pinned.len()
            )));
        }
        let mut unique = std::collections::BTreeSet::new();
        for &rank in pinned {
            if !unique.insert(rank) {
                return Err(invalid(format!(
                    "duplicate pinned Spark vision peer rank {rank}"
                )));
            }
            if !hardware.sparks.iter().any(|s| s.rank == rank) {
                return Err(invalid(format!(
                    "pinned Spark vision peer rank {rank} outside {} Spark budget(s)",
                    hardware.sparks.len()
                )));
            }
        }
        if let MediaMode::Spark(Some(primary)) = mode {
            if pinned[0] != primary {
                return Err(invalid(format!(
                    "VISION=spark:{primary} differs from first pinned Spark vision peer rank {}",
                    pinned[0]
                )));
            }
        }
        return Ok(Some(StillEncoder {
            inventory: inventory.clone(),
            candidates: vec![EncoderPlacement {
                kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { rank: pinned[0] },
                weights: inventory.arena.bytes() as u64,
                scratch: inventory.scratch,
                replicas: pinned[1..].to_vec(),
                reason: "pinned launcher Spark vision peer ranks".into(),
                shortfall: 0,
            }],
            media_cache: media_cache_bytes,
            load_host: 0,
            rtx_mount_decode: true,
        }));
    }
    Ok(Some(StillEncoder::new(
        inventory.clone(),
        mode,
        replicas,
        &hardware,
        media_cache_bytes,
    )?))
}

/// Build the full NemoChonk contract over coordinator GPUs, Spark ranks, and host memory.
pub fn contract(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    vision: Option<&StillEncoder>,
    maximum: u64,
) -> Result<p::Contract, Refusal> {
    let gpus = inv.gpus;
    if !matches!(gpus, 1 | 2) || inv.targets.len() != gpus || s.slots == 0 || maximum == 0 {
        return Err(invalid(
            "nemochonk runs on 1 or 2 coordinator GPUs with positive state slots and pool",
        ));
    }
    cache::check_decode_rows(s.decode_rows).map_err(refusal)?;
    let head = head_rank(gpus);
    let page_rows = cache::PAGE_ROWS;
    let rows = s.prefill.rows;
    if let Some(pc) = &s.partial_expert_cache {
        if !matches!(gpus, 1 | 2) {
            return Err(invalid(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY partial expert cache requires 1 or 2 coordinator GPUs, not {gpus}"
            )));
        }
        if pc.arena_layouts.len() != gpus {
            return Err(invalid(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY partial cache arena_layouts len {} != {gpus} GPUs",
                pc.arena_layouts.len()
            )));
        }
        if inv.sparks == 0 {
            return Err(invalid(
                "NemoChonk EXPERT_SWAP_BOUNDARY partial expert cache requires active Sparks",
            ));
        }
        if !inv.routed_backend.is_exl3() {
            return Err(invalid(
                "NemoChonk EXPERT_SWAP_BOUNDARY partial expert cache requires a FITQ 2.0 checkpoint",
            ));
        }
        if pc.pinned_layers >= inv.routed.len() {
            return Err(invalid(format!(
                "NemoChonk partial expert cache pins {} layers, leaving no Spark-backed remote layers out of {}",
                pc.pinned_layers,
                inv.routed.len()
            )));
        }
        let max_step_rows = usize::try_from(rows.max(s.decode_rows))
            .map_err(|_| Refusal::Overflow("nemochonk partial workspace rows"))?;
        if pc.split.prefill.is_some_and(|prefill| prefill.rows > pc.workspace_rows) {
            return Err(invalid(format!(
                "NemoChonk splits prefill waves of {} rows over an RTX expert workspace of {} rows",
                pc.split.prefill.map_or(0, |prefill| prefill.rows),
                pc.workspace_rows
            )));
        }
        if pc.workspace_rows == 0 || pc.workspace_rows > max_step_rows {
            return Err(invalid(format!(
                "NemoChonk partial expert cache workspace_rows {} outside 1..={max_step_rows}",
                pc.workspace_rows
            )));
        }
    }
    let mut components = Vec::new();
    let mut allowances = Vec::new();
    let live = Lifetime::TARGET;

    for gpu in 0..gpus {
        let location = Location::coordinator(gpu as u8);
        let at = |name: &str| format!("nemochonk.r{gpu}.{name}");
        components.extend(p::weight_arena_components(
            &inv.targets[gpu],
            location,
            Lifetime::RESIDENT,
            maximum,
            MemoryKind::Weights,
        )?);
        let gdp = GdpLayout::new(cfg, gpus).map_err(refusal)?;
        let dsa = DsaPages::new(cfg, gpu, gpus, s.kv.dsa).map_err(refusal)?;
        let step = RankStep {
            cfg,
            gdp,
            ranks: gpus as u64,
            has_dsa: dsa.layers > 0,
            context: s.context.maximum,
            drafter: s.mtp,
        };
        let slot = gdp.slot_bytes().map_err(refusal)?;
        let mul = |a: u64, b: u64, what| a.checked_mul(b).ok_or(Refusal::Overflow(what));
        let mut owners = vec![
            (
                at("gdp.state"),
                mul(s.slots, gdp.recurrent_slot_bytes().map_err(refusal)?, "GDP recurrent state")?,
                Category::Kv,
                "GDP recurrent state S (CONCURRENCY slots)",
            ),
            (
                at("gdp.conv"),
                mul(s.slots, gdp.conv_slot_bytes().map_err(refusal)?, "GDP conv state")?,
                Category::Kv,
                "GDP short-conv state (CONCURRENCY slots)",
            ),
            (
                at("gdp.marks"),
                mul(s.marks, slot, "GDP prefix marks")?,
                Category::Prefix,
                "GDP retained prefix marks",
            ),
            (
                at("gdp.scratch"),
                gdp.decode_scratch_bytes(s.decode_rows).map_err(refusal)?,
                Category::Workspace,
                "GDP decode core scratch",
            ),
            (
                at("decode"),
                step.decode_bytes(s.decode_rows).map_err(refusal)?,
                Category::Workspace,
                "decode/verify step planes and program scratch",
            ),
        ];
        if let Some(stage) = dsa.staging(s.slots, s.decode_rows).map_err(refusal)? {
            let live = stage.bytes().map_err(|e| refusal(e.into()))?;
            let mark = stage.slot_bytes().map_err(|e| refusal(e.into()))? as u64;
            owners.push((at("dsa.bms.open_pages"), live, Category::Kv, cuteafd_core::KV_BMS_STAGING_OWNER));
            owners.push((
                at("dsa.open-page-marks"),
                mul(s.marks, mark, "DSA open-page marks")?,
                Category::Prefix,
                "DSA retained open-page marks",
            ));
        }
        if s.mtp {
            owners.push((
                at("gdp.replay"),
                gdp.replay_bytes(s.decode_rows).map_err(refusal)?,
                Category::Kv,
                "Rank-3 GDP verify replay scratch (DECODE_ROWS)",
            ));
        }
        for wave in 0..s.prefill.waves {
            owners.push((
                at(&format!("unit.{wave}")),
                step.unit_bytes(rows).map_err(refusal)?,
                Category::Workspace,
                "prefill unit planes and program scratch",
            ));
        }
        if inv.core_mode.is_trellis() {
            let dense_a8_decode =
                inv.core_mode.is_fitq2_native() && s.fitq_decode.core == fitq_decode::Policy::Int8;
            let computed = workspace::trellis_scratch_bytes(
                cfg,
                &inv.compact_core,
                gpu,
                gpus,
                usize::try_from(rows.max(s.decode_rows))
                    .map_err(|_| Refusal::Overflow("nemochonk trellis rows"))?,
                usize::try_from(s.decode_rows)
                    .map_err(|_| Refusal::Overflow("nemochonk trellis decode rows"))?,
                dense_a8_decode,
                dense_a8_prefill(s.fitq_prefill, inv.a8_block),
            )
            .map_err(refusal)?;
            let body_bytes = s
                .trellis_scratch
                .as_ref()
                .and_then(|v| v.get(gpu).copied())
                .unwrap_or(computed.body);
            if body_bytes > 0 {
                owners.push((
                    at("trellis.scratch"),
                    body_bytes,
                    Category::Workspace,
                    "dense EXL3/FITQ core projection scratch",
                ));
            }
            if computed.head > 0 {
                owners.push((
                    head_owner(gpu, gpus, "trellis.scratch"),
                    s.head_trellis_scratch.unwrap_or(computed.head),
                    Category::Workspace,
                    "dense EXL3/FITQ vocabulary head projection scratch",
                ));
            }
        }
        if gpus == 2 {
            let receive = usize::try_from(rows.max(s.decode_rows) * cfg.dim as u64 * 4)
                .map_err(|_| Refusal::Overflow("nemochonk peer exchange"))?;
            let slots = usize::try_from(workspace::peer_slots(s.prefill.waves))
                .map_err(|_| Refusal::Overflow("nemochonk peer exchange"))?;
            let peer = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                slots,
                receive,
                s.peer_diagnostics,
            )
            .map_err(refusal)?;
            for slot in 0..slots {
                owners.push((
                    at(&format!("peer.recv.{slot}")),
                    peer.receive_bytes as u64,
                    Category::Transport,
                    "TP2 peer exchange",
                ));
            }
            for (name, bytes) in [
                ("peer.control", peer.control_bytes),
                ("peer.progress", peer.progress_bytes),
                ("peer.abort", 256),
            ] {
                owners.push((at(name), bytes as u64, Category::Transport, "TP2 peer exchange"));
            }
        }
        let split_head = splits_head_with(
            cfg,
            gpus,
            inv.core_mode,
            inv.compact_core.contains_key("output"),
        );
        if split_head {
            let rows = usize::try_from(s.decode_rows).map_err(|_| Refusal::Overflow("nemochonk head rows"))?;
            let half = HalfHeadLayout::new(rows, cfg.vocab_size, gpu == head).map_err(refusal)?;
            owners.push((
                head_owner(gpu, gpus, "half"),
                half.bytes() as u64,
                Category::Workspace,
                "half of the target vocabulary logits and their winners",
            ));
        }
        if gpu == head {
            if !split_head {
                owners.push((
                    "nemochonk.head.blas".into(),
                    cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64,
                    Category::Workspace,
                    "target vocabulary head cuBLAS workspace",
                ));
            }
            owners.push((
                "nemochonk.head.logits".into(),
                s.decode_rows * cfg.vocab_size as u64 * 4,
                Category::Workspace,
                "target vocabulary logits",
            ));
        }
        for (id, bytes, category, group) in owners {
            components.extend(fixed(id, location, bytes, live, category, group, maximum));
        }
        if dsa.layers > 0 {
            let kv_id = at("dsa.kv");
            let kv_bytes = dsa.kv_page_bytes();
            let first = if s.dmabuf_kv {
                kv_bytes.saturating_add(
                    dsa.layers.saturating_mul(
                        cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64,
                    ),
                )
            } else {
                kv_bytes
            };
            components.push(Component::allocation(
                Allocation::buffer(&kv_id, location, first, live, Category::Kv, "DSA KV records"),
                dsa_curve_with_dmabuf(kv_bytes, dsa.layers, maximum, s.dmabuf_kv),
                false,
                maximum,
            ));
        }
        if dsa.indexer_layers > 0 {
            let idx_id = at("dsa.indexer");
            let idx_bytes = dsa.indexer_page_bytes();
            let first = if s.dmabuf_kv {
                idx_bytes.saturating_add(
                    dsa.indexer_layers.saturating_mul(
                        cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64,
                    ),
                )
            } else {
                idx_bytes
            };
            components.push(Component::allocation(
                Allocation::buffer(&idx_id, location, first, live, Category::Kv, "DSA FP8 indexer records"),
                dsa_curve_with_dmabuf(idx_bytes, dsa.indexer_layers, maximum, s.dmabuf_kv),
                false,
                maximum,
            ));
        }
        let streams = live_streams(gpus, gpu, inv.sparks, s.host_prefix.is_some())
            + u64::from(
                s.partial_expert_cache
                    .as_ref()
                    .is_some_and(|pc| pc.online.is_some()),
            );
        let slabs = p::cuda_stream_slab_bytes(streams)?;
        components.push(Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(slabs, maximum),
            kind: ComponentKind::PhysicalAllowance(p::Allowance {
                location,
                bytes: slabs,
                lifetime: Lifetime::RESIDENT,
                assumed: false,
                source: format!("nemochonk/driver-stream-slabs/gpu{gpu} ({streams} live streams)"),
            }),
        });
        if s.graphs {
            let decode_rows = usize::try_from(s.decode_rows)
                .map_err(|_| Refusal::Overflow("nemochonk graph decode rows"))?;
            let graph = crate::serving_capacity::nemochonk_graphs::reserve_policy_for_rows(
                gpus,
                inv.sparks > 0,
                gpu,
                true,
                decode_rows,
            )
            .map_err(|error| invalid(format!("nemochonk graph reserve: {error}")))?;
            let assumed = graph.base_source != "user override"
                && graph.source != "working-set reserve";
            allowances.push(p::Allowance {
                location,
                bytes: graph.bytes,
                lifetime: Lifetime {
                    first: Phase::Warmup,
                    last: Phase::Growth,
                },
                source: placement::graph_reserve::source(&format!(
                    "nemochonk.graphs.{gpu}; {}",
                    graph.source
                )),
                assumed,
            });
        }
    }

    components.extend(
        p::serving::SelectorOwners {
            location: Location::coordinator(head as u8),
            capacity: usize::try_from(s.decode_rows)
                .map_err(|_| Refusal::Overflow("nemochonk selector"))?,
            vocab: cfg.vocab_size,
            device_sampling: s.device_sampling,
        }
        .allocations("selector", p::serving::ServingOwners::LIFETIME)?
        .into_iter()
        .map(|owner| {
            let bytes = owner.bytes;
            Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum)
        }),
    );

    if let Some(plan) = s.kv_tier_host {
        components.extend(
            p::serving::kv_tier_host_allocations(
                &plan,
                "nemochonk.host-prefix",
                p::serving::ServingOwners::LIFETIME,
            )?
            .into_iter()
            .map(|owner| {
                let bytes = owner.bytes;
                Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum)
            }),
        );
    } else if let Some((quota, chunk)) = s.host_prefix {
        components.extend(
            p::serving::HostPrefixOwners {
                quota_bytes: quota,
                chunk_bytes: chunk,
            }
            .allocations("nemochonk.host-prefix", p::serving::ServingOwners::LIFETIME)?
            .into_iter()
            .map(|owner| {
                let bytes = owner.bytes;
                Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum)
            }),
        );
    }

    for allowance in allowances {
        let bytes = allowance.bytes;
        components.push(Component {
            activation: Activation::always(),
            bytes: ByteCurve::fixed(bytes, maximum),
            kind: ComponentKind::Allowance(allowance),
        });
    }

    let mut variables = vec![
        Variable::AttentionProfiles {
            layers: (0..cfg.blocks.len()).collect(),
            values: vec![modes(cfg, gpus)],
        },
        Variable::Prefill(vec![s.prefill]),
        Variable::Lanes(vec![1]),
    ];

    let spark = |rank: usize| Location {
        device: Device::Spark(rank as u8),
        domain: Domain::Managed,
    };

    // Native 1-layer MTP drafter: core arena, MXFP4 experts arena, DSA KV+indexer pages,
    // step scratch, expert workspace, and pinned uploads on head GPU.
    if let Some((arena, experts)) = inv.mtp.as_ref().filter(|_| s.mtp) {
        if cfg.mtp.is_none() {
            return Err(invalid(
                "nemochonk MTP drafter requested, but params.json lacks mtp config",
            ));
        }
        variables.push(Variable::DraftHome(vec![head as u8]));
        let location = Location::coordinator(head as u8);
        let draft = Lifetime {
            first: Phase::DraftLoad,
            last: Phase::Growth,
        };
        components.extend(p::weight_arena_components(
            arena,
            location,
            draft,
            maximum,
            MemoryKind::DrafterWeights,
        )?);
        if let Some(mtp_pages) = MtpPages::new(cfg, s.kv.draft).map_err(refusal)? {
            let draft_page = mtp_pages.page_bytes();
            components.push(Component::allocation(
                Allocation::buffer(
                    "nemochonk.mtp.pages",
                    location,
                    draft_page,
                    draft,
                    Category::Drafter,
                    "MTP DSA KV and FP8 indexer records",
                ),
                dsa_curve(draft_page, mtp_pages.backings(), maximum),
                false,
                maximum,
            ));
        }
        let prefill_span = rows
            .checked_mul(s.prefill.waves)
            .ok_or(Refusal::Overflow("nemochonk MTP prefill span"))?;
        components.extend(fixed(
            "nemochonk.mtp.scratch",
            location,
            workspace::mtp_bytes(cfg, s.decode_rows, prefill_span, s.context.maximum)
                .map_err(refusal)?,
            draft,
            Category::Drafter,
            "MTP step workspace and prefill hidden capture",
            maximum,
        ));
        for (plane, bytes) in
            workspace::mtp_uploads(cfg, s.decode_rows, s.context.maximum).map_err(refusal)?
        {
            components.extend(fixed(
                format!("nemochonk.mtp.uploads.{plane}"),
                Location::PINNED,
                bytes,
                draft,
                Category::Staging,
                "MTP ordered uploads",
                maximum,
            ));
        }
        components.extend(fixed(
            "nemochonk.mtp.draft.staging",
            Location::PINNED,
            workspace::mtp_draft_staging_bytes(cfg, s.decode_rows, s.context.maximum)
                .map_err(refusal)?,
            draft,
            Category::Staging,
            "MTP per-step draft staging",
            maximum,
        ));
        components.extend(p::weight_arena_extent_components(
            "nemochonk.mtp.experts",
            experts.bytes() as u64,
            location,
            draft,
            maximum,
            MemoryKind::DrafterWeights,
        )?);
        let mtp_ws = match (s.mtp_expert_workspace, &inv.mtp_expert_backend) {
            (Some(ws), _) => ws,
            (None, MtpExpertBackend::Exl3 { tiers, .. }) => {
                workspace::mtp_exl3_workspace_parts(cfg, tiers, s.decode_rows, s.fitq_decode.routed)
                    .map_err(refusal)?
            }
            (None, MtpExpertBackend::Mxfp4) => {
                workspace::mtp_mxfp4_workspace_parts(cfg, s.decode_rows).map_err(refusal)?
            }
        };
        if mtp_ws.output == 0 {
            components.extend(fixed(
                "nemochonk.mtp.experts.workspace",
                location,
                mtp_ws.total().map_err(refusal)?,
                draft,
                Category::Drafter,
                "MTP EXL3/FITQ routed expert workspace",
                maximum,
            ));
        } else {
            for (suffix, bytes, group) in [
                ("scratch", mtp_ws.scratch, "MTP routed expert scratch"),
                ("output", mtp_ws.output, "MTP routed expert output"),
            ] {
                components.extend(fixed(
                    format!("nemochonk.mtp.experts.{suffix}"),
                    location,
                    bytes,
                    draft,
                    Category::Drafter,
                    group,
                    maximum,
                ));
            }
        }
        if inv.core_mode.is_trellis() {
            let dense_a8_decode =
                inv.core_mode.is_fitq2_native() && s.fitq_decode.core == fitq_decode::Policy::Int8;
            let mtp_trellis = match s.mtp_trellis_scratch {
                Some(bytes) => bytes,
                None => workspace::trellis_scratch_bytes(
                    cfg,
                    &inv.compact_core,
                    head,
                    gpus,
                    usize::try_from(rows.max(s.decode_rows))
                        .map_err(|_| Refusal::Overflow("nemochonk MTP trellis rows"))?,
                    usize::try_from(s.decode_rows)
                        .map_err(|_| Refusal::Overflow("nemochonk MTP trellis decode rows"))?,
                    dense_a8_decode,
                    dense_a8_prefill(s.fitq_prefill, inv.a8_block),
                )
                .map_err(refusal)?
                .mtp,
            };
            components.extend(fixed(
                "nemochonk.mtp.trellis.scratch",
                location,
                mtp_trellis,
                draft,
                Category::Drafter,
                "MTP dense EXL3/FITQ core projection scratch",
                maximum,
            ));
        }
    }

    // Routed MXFP4 experts: ordered prefix onboards onto RTX (whole on 1 RTX, TP2 halves
    // on 2 RTX); remaining routed layers stay on Sparks via balanced LayerShard slices.
    let counts = counts(inv);
    let onboard = variables.len();
    variables.push(Variable::Onboard {
        layers: inv.routed.iter().map(|l| l.block).collect(),
        destination: (0..gpus as u8).collect(),
        counts: counts.clone(),
    });
    if inv.sparks > 0 {
        variables.push(Variable::ExpertHome {
            layers: inv.routed.iter().map(|l| l.block).collect(),
            rank_sets: vec![(0..inv.sparks as u8).collect()],
        });
    }

    // Validate EXL3_PREFILL + FITQ 2.0 a8_block_size contract (#31367) before pricing Spark or RTX experts.
    let routed_prefill = check_fitq2_prefill(s.fitq_prefill, &inv.routed_backend, inv.a8_block).map_err(refusal)?;
    let routed_programs = fitq_decode::RoutedPrograms {
        prefill: routed_prefill,
        decode: s.fitq_decode.routed,
        c6_decode: false,
    };
    if inv.sparks > 0 {
        check_spark_reply_backend(cfg, &inv.routed_backend, s.replies)
            .map_err(|error| invalid(error.to_string()))?;
        fitq_prefill::check_spark_replies(
            s.fitq_prefill,
            inv.routed_backend.codebook(),
            true,
            s.replies.prefill(false),
        )
        .map_err(refusal)?;
    }

    let mut requires = Vec::new();
    let spark_exl3_widths: Option<(Vec<usize>, usize)> = if inv.sparks > 0 {
        match &inv.routed_backend {
            RoutedBackend::Mxfp4 => {
                if crate::plan::families::nemochonk::spark_package_key(cfg).is_none() {
                    return Err(invalid(format!(
                        "nemochonk unknown Spark expert geometry {:?} (expected NEMOCHONK_NANO or NEMOCHONK_FLASH)",
                        geometry(cfg)
                    )));
                }
                None
            }
            RoutedBackend::Exl3 { codebook, tiers, .. } => {
                let package = crate::plan::families::nemochonk::spark_exl3_package_key(
                    cfg,
                    *codebook,
                    tiers,
                )
                .ok_or_else(|| {
                    invalid(format!(
                        "nemochonk unknown Spark EXL3 geometry {:?} (expected NEMOCHONK_NANO or NEMOCHONK_FLASH)",
                        geometry(cfg)
                    ))
                })?;
                if *codebook == cuteafd_loader_io::Exl3Codebook::FitqF32 {
                    let split = cuteafd_core::tp_units::fitq_spark_split(
                        inv.sparks,
                        cfg.moe.expert_hidden_dim,
                    )
                    .map_err(|_| invalid(format!("nemochonk Spark FITQ 2.0 unsupported world {}", inv.sparks)))?;
                    let compiled = cuteafd_core::tp_units::fitq_ep_compiled_experts(
                        cfg.moe.num_experts,
                        split.ep,
                    )
                    .map_err(|_| invalid(format!("nemochonk Spark FITQ 2.0 invalid EP world {}", split.ep)))?;
                    Some((vec![split.width; inv.sparks], compiled))
                } else {
                    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
                        &package,
                        cfg.moe.expert_hidden_dim,
                        inv.sparks,
                    )
                    .map_err(|err| invalid(format!("nemochonk Spark EXL3 recipe: {err}")))?;
                    Some((recipe.stored_widths, cfg.moe.num_experts))
                }
            }
        }
    } else {
        None
    };
    let spark_exec = if inv.sparks > 0 {
        Some(
            spark_executions_for(cfg, &inv.routed_backend, s.decode_rows, rows, s.prefill.waves, s.fitq_decode.routed)
                .map_err(refusal)?,
        )
    } else {
        None
    };

    let active_partial_cache = s.partial_expert_cache.as_ref();
    for (option, &count) in counts.iter().enumerate() {
        let activation = Activation::choice(onboard, option);
        let remote = count < inv.routed.len();
        // Without Sparks every routed layer must live on RTX; with Sparks at least one stays remote.
        // When a partial expert cache is active, lock `onboard` to `pinned_layers` so `Pin::Auto`
        // cannot silently choose a different `count` that omits the staged partial arena.
        if remote != (inv.sparks > 0)
            || active_partial_cache.is_some_and(|pc| pc.pinned_layers != count)
        {
            requires.push(p::Requires {
                when: p::Choice { variable: onboard, option },
                any_of: vec![],
            });
            continue;
        }
        if let Some(pc) = active_partial_cache.filter(|pc| pc.pinned_layers == count) {
            if let Some(online) = pc.online.as_ref() {
                if online.rtx_world() != gpus {
                    return Err(invalid(format!(
                        "NemoChonk online pull sizing rtx_world ({}) != coordinator GPUs ({gpus})",
                        online.rtx_world()
                    )));
                }
                if online.spark_world != inv.sparks {
                    return Err(invalid(format!(
                        "NemoChonk online pull sizing spark_world ({}) != Spark ranks ({})",
                        online.spark_world, inv.sparks
                    )));
                }
            }
            let rtx_ws = pc.rtx_workspace;
            for gpu in 0..gpus {
                let location = Location::coordinator(gpu as u8);
                if let Some(arena) = &pc.arena_layouts[gpu] {
                    components.extend(when(
                        p::weight_arena_components(
                            arena,
                            location,
                            Lifetime::RESIDENT,
                            maximum,
                            MemoryKind::Experts,
                        )?,
                        &activation,
                    ));
                }
                if rtx_ws.output == 0 {
                    components.extend(when(
                        fixed(
                            format!("nemochonk.r{gpu}.experts.{count}.workspace"),
                            location,
                            rtx_ws.total().map_err(refusal)?,
                            live,
                            Category::Workspace,
                            "onboarded RTX EXL3/FITQ routed-expert workspace",
                            maximum,
                        )
                        .into_iter()
                        .collect(),
                        &activation,
                    ));
                } else {
                    for (suffix, bytes, group) in [
                        ("scratch", rtx_ws.scratch, "onboarded RTX routed-expert scratch"),
                        ("output", rtx_ws.output, "onboarded RTX routed-expert output"),
                    ] {
                        components.extend(when(
                            fixed(
                                format!("nemochonk.r{gpu}.experts.{count}.{suffix}"),
                                location,
                                bytes,
                                live,
                                Category::Workspace,
                                group,
                                maximum,
                            )
                            .into_iter()
                            .collect(),
                            &activation,
                        ));
                    }
                }
                components.extend(when(
                    cuteafd_loader_placement::placement::expert_cache::fitq2_partial_cache_components(
                        "nemochonk",
                        u8::try_from(gpu).expect("gpu index fits in u8"),
                        &pc.split,
                        pc.online.as_ref(),
                        maximum,
                    )?,
                    &activation,
                ));
            }
        } else if count > 0 {
            let expert_width = (cfg.moe.expert_hidden_dim / gpus) as u64;
            let has_uniform = inv.routed[..count].iter().any(|l| !l.is_ragged);
            let has_ragged = inv.routed[..count].iter().any(|l| l.is_ragged);
            let package_count = (usize::from(has_uniform) + usize::from(has_ragged)).max(1);
            let rtx_ws = match s.rtx_expert_workspace {
                Some(ws) => ws,
                None if inv.routed_backend.is_exl3() => {
                    workspace::rtx_exl3_workspace_parts_for_backend_packages(
                        cfg,
                        expert_width,
                        rows.max(s.decode_rows),
                        &inv.routed_backend,
                        routed_programs,
                        package_count,
                    )
                    .map_err(refusal)?
                }
                None => workspace::rtx_mxfp4_workspace_parts(
                    cfg,
                    expert_width,
                    rows.max(s.decode_rows),
                )
                .map_err(refusal)?,
            };
            for gpu in 0..gpus {
                let mut packed = Packed::default();
                for layer in &inv.routed[..count] {
                    packed.extend(if gpus == 1 { layer.whole } else { layer.rtx[gpu] });
                }
                let location = Location::coordinator(gpu as u8);
                components.extend(when(
                    p::weight_arena_extent_components(
                        &format!("nemochonk.r{gpu}.experts.{count}"),
                        packed.bytes(),
                        location,
                        Lifetime::RESIDENT,
                        maximum,
                        MemoryKind::Experts,
                    )?,
                    &activation,
                ));
                if rtx_ws.output == 0 {
                    components.extend(when(
                        fixed(
                            format!("nemochonk.r{gpu}.experts.{count}.workspace"),
                            location,
                            rtx_ws.total().map_err(refusal)?,
                            live,
                            Category::Workspace,
                            "onboarded RTX EXL3/FITQ routed-expert workspace",
                            maximum,
                        )
                        .into_iter()
                        .collect(),
                        &activation,
                    ));
                } else {
                    for (suffix, bytes, group) in [
                        ("scratch", rtx_ws.scratch, "onboarded RTX routed-expert scratch"),
                        ("output", rtx_ws.output, "onboarded RTX routed-expert output"),
                    ] {
                        components.extend(when(
                            fixed(
                                format!("nemochonk.r{gpu}.experts.{count}.{suffix}"),
                                location,
                                bytes,
                                live,
                                Category::Workspace,
                                group,
                                maximum,
                            )
                            .into_iter()
                            .collect(),
                            &activation,
                        ));
                    }
                }
            }
        }
        if remote {
            let executions = spark_exec
                .as_ref()
                .ok_or_else(|| invalid("missing NemoChonk Spark execution admission"))?;
            let remote_sublayers: Vec<usize> =
                inv.routed[count..].iter().map(|l| l.sublayer).collect();
            let package_count = usize::from(inv.routed[count..].iter().any(|l| !l.is_ragged))
                + usize::from(inv.routed[count..].iter().any(|l| l.is_ragged));
            for rank in 0..inv.sparks {
                let ws = if let Some((stored_widths, compiled_experts)) = &spark_exl3_widths {
                    let installed = if let Some(exact) = &s.spark_exl3_workspaces {
                        if exact.len() != inv.sparks {
                            return Err(invalid(format!(
                                "nemochonk exact Spark EXL3 workspaces count {} differs from {} Spark ranks",
                                exact.len(),
                                inv.sparks
                            )));
                        }
                        Some(exact[rank])
                    } else {
                        None
                    };
                    if let Some(exact) = installed.filter(|_| package_count == 1) {
                        exact
                    } else {
                        let width = u32::try_from(
                            *stored_widths
                                .get(rank)
                                .ok_or_else(|| invalid("nemochonk EXL3 Spark rank outside recipe"))?,
                        )
                        .map_err(|_| Refusal::Overflow("nemochonk EXL3 Spark width"))?;
                        workspace::spark_exl3_workspace_for_packages(
                            cfg,
                            width,
                            *compiled_experts,
                            executions,
                            &inv.routed_backend,
                            routed_programs,
                            package_count,
                            installed,
                        )
                        .map_err(refusal)?
                    }
                } else {
                    let widths = spark_rank_widths(cfg, &remote_sublayers, inv.sparks, rank)?;
                    workspace::spark_mxfp4_workspace(cfg, &widths, executions).map_err(refusal)?
                };
                for (name, bytes) in [("execution", ws.device_bytes), ("staging", ws.pinned_bytes)] {
                    components.extend(when(
                        fixed(
                            format!("nemochonk.spark{rank}.experts.{count}.{name}"),
                            spark(rank),
                            bytes,
                            live,
                            Category::Workspace,
                            if inv.routed_backend.is_exl3() {
                                "NemoChonk SM121 Spark EXL3/FITQ execution workspace and route staging"
                            } else {
                                "NemoChonk SM121 Spark MXFP4 execution workspace and route staging"
                            },
                            maximum,
                        )
                        .into_iter()
                        .collect(),
                        &activation,
                    ));
                }
                let packed = spark_weights(&inv.routed[count..], rank);
                let bytes = WeightArenaLayout::spark_backing_bytes(packed.bytes()).map_err(refusal)?;
                let id = format!("nemochonk.spark{rank}.experts.{count}");
                components.extend(when(
                    fixed(
                        &id,
                        spark(rank),
                        bytes,
                        Lifetime::RESIDENT,
                        Category::Experts,
                        if inv.routed_backend.is_exl3() {
                            "routed EXL3/FITQ experts (balanced H128 slices)"
                        } else {
                            "routed MXFP4 experts (LayerShard intermediate slices)"
                        },
                        maximum,
                    )
                    .into_iter()
                    .collect(),
                    &activation,
                ));
                components.push(Component {
                    activation: activation.clone(),
                    bytes: ByteCurve::fixed(bytes, maximum),
                    kind: ComponentKind::DriverPageTables {
                        model: DriverPageTableModel::Sm121Arena,
                        location: spark(rank),
                        lifetime: Lifetime::RESIDENT,
                        backing: id,
                    },
                });
                if let Some(online) = active_partial_cache
                    .filter(|pc| pc.pinned_layers == count)
                    .and_then(|pc| pc.online.as_ref())
                {
                    for (name, group, bytes, category) in [
                        (
                            "expert_export",
                            cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                            online.spark_export_arena_bytes,
                            Category::Experts,
                        ),
                        (
                            "expert_export_reg",
                            cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
                            online.spark_export_reg_bytes,
                            Category::Transport,
                        ),
                    ] {
                        components.extend(when(
                            fixed(
                                format!("nemochonk.spark{rank}.{name}.{count}"),
                                spark(rank),
                                bytes,
                                live,
                                category,
                                group,
                                maximum,
                            )
                            .into_iter()
                            .collect(),
                            &activation,
                        ));
                    }
                }
            }
        }
    }

    if inv.sparks > 0 {
        let ingress = inv.spark_ingress();
        let wire_bytes = workspace::spark_wire_request_bytes_for(cfg, rows, s.prefill.waves, ingress)
            .map_err(refusal)?;
        components.extend(fixed(
            "nemochonk.r0.spark.wire",
            Location::coordinator(0),
            wire_bytes,
            live,
            Category::Transport,
            "Spark in-place wire request region",
            maximum,
        ));

        let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
            .ok_or(Refusal::Overflow("Spark runtime residual"))?;
        for rank in 0..inv.sparks {
            components.extend(fixed(
                format!("nemochonk.spark{rank}.runtime"),
                spark(rank),
                runtime,
                Lifetime::RESIDENT,
                Category::Runtime,
                cuteafd_core::memory_layout::spark_runtime_reserve_group(),
                maximum,
            ));
        }

        let links = spark_link_for(cfg, inv.sparks, s, ingress)?;
        let endpoints: Vec<_> = links
            .iter()
            .map(|link| link.geometry().endpoints.endpoint)
            .collect();
        let working = placement::SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: inv.routed.iter().map(|l| l.sublayer).collect(),
            spark_ranks: inv.sparks,
            prefill_lanes: 1,
        };
        let rings = links
            .first()
            .ok_or_else(|| invalid("missing NemoChonk Spark endpoint"))?
            .geometry()
            .endpoints
            .rings;
        for rank in working.selected_ranks() {
            for (name, bytes) in worker_transport(&working, rank, geometry(cfg), &endpoints, rings)? {
                components.extend(fixed(
                    format!("nemochonk.spark{rank}.io.{name}"),
                    spark(rank),
                    bytes,
                    live,
                    Category::Transport,
                    name,
                    maximum,
                ));
            }
        }
        for link in links {
            components.extend(link.components(maximum)?);
        }
    }

    // Bundled Pixtral 30L still tower joins the shared contract solve (Spark-first with RTX fallback).
    // Pixtral borrows a cuBLAS GEMM handle on `shared/blas/media` (`vision_runtime.cu`) on BOTH local
    // SM120 RTX (64 MiB handle + 2 MiB shared BLAS init) and every candidate SM121 Spark replica
    // (67,508,224 B handle + 158,674,944 B first-use, deduplicated per worker); target vocabulary head
    // borrows cuBLASLt (`nemochonk/blas/serve`).
    let mut blas = vec![p::serving::BlasOwners {
        name: "NemoChonk target vocabulary".into(),
        process: "coordinator".into(),
        thread: "nemochonk/blas/serve".into(),
        location: Location::coordinator(head as u8),
        gemm: false,
        lt: true,
        lifetime: Lifetime::TARGET,
        activation: Activation::always(),
    }];
    if let Some(vision) = vision {
        let variable = variables.len();
        vision.extend(&mut variables, &mut components, maximum)?;
        vision.require_spark_worker(&variables, &mut requires);
        for (option, candidate) in vision.candidates.iter().enumerate() {
            match candidate.kind {
                cuteafd_loader_plan::plan::encoder::EncoderKind::Off => {}
                cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu } => {
                    blas.push(p::serving::BlasOwners {
                        name: format!("NemoChonk Pixtral vision {option}"),
                        process: "coordinator".into(),
                        thread: "shared/blas/media".into(),
                        location: Location::coordinator(
                            u8::try_from(gpu).map_err(|_| Refusal::Overflow("encoder GPU rank"))?,
                        ),
                        gemm: true,
                        lt: false,
                        lifetime: Lifetime::RESIDENT,
                        activation: Activation::choice(variable, option),
                    });
                }
                cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { .. }
                | cuteafd_loader_plan::plan::encoder::EncoderKind::SparkIdle { .. } => {
                    // `StillEncoder::extend` owns SM121 Spark cuBLAS (`shared/blas/media`) and
                    // `Sm121Arena` driver page tables for every `StillTowerKind::Pixtral` replica.
                }
            }
        }
    }
    components.extend(p::serving::blas_components(
        "sm_120",
        &blas,
        maximum,
        p::PhaseOrder::TARGET_THEN_DRAFT,
    )?);

    for component in &mut components {
        if let ComponentKind::Allowance(allowance) | ComponentKind::PhysicalAllowance(allowance) =
            &component.kind
        {
            component.bytes = ByteCurve::fixed(allowance.bytes, maximum);
        }
    }
    p::fixed_request_tails(
        &mut components,
        maximum,
        &[
            "weight arena",
            "DSA KV records",
            "DSA FP8 indexer records",
            "MTP DSA KV and FP8 indexer records",
        ],
    )?;
    components.extend(p::pooled_small_request_selections(
        &components,
        &variables,
        p::PhaseOrder::TARGET_THEN_DRAFT,
        maximum,
    )?);

    let mut contract = p::Contract {
        phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
        spark_reply_formats: (inv.sparks > 0).then(|| cuteafd_core::spark_reply::SparkReplyFormats {
            prefill: Some(s.replies.prefill(false)),
            decode: Some(s.replies.decode()),
        }),
        resident_weight_limit: s.weight_limit,
        page_rows,
        pool_page_multiple: 1,
        maximum_pages: maximum,
        gpus,
        variables,
        requires,
        components,
    };
    contract.add_driver_page_tables();
    Ok(contract)
}

/// Read the admitted per-rank SM121 Spark execution + pinned staging workspace owners
/// from the solved onboarding choice (verbatim Ling3 `spark_execution_owners`).
pub fn spark_execution_owners(
    plan: &p::ResolvedPlan,
    sparks: usize,
    onboard: usize,
) -> anyhow::Result<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>> {
    (0..sparks)
        .map(|rank| {
            let bytes = |name: &str| {
                let id = format!("nemochonk.spark{rank}.experts.{onboard}.{name}");
                plan.facts
                    .allocations
                    .iter()
                    .find(|a| a.id == id && a.location.device == Device::Spark(rank as u8))
                    .map(|a| a.bytes)
                    .ok_or_else(|| anyhow::anyhow!("missing admitted NemoChonk owner {id}"))
            };
            Ok(cuteafd_core::expert_geometry::SparkWorkspaceBytes {
                device_bytes: bytes("execution")?,
                pinned_bytes: bytes("staging")?,
            })
        })
        .collect()
}

/// Read the admitted `nemochonk.r0.spark.wire` raw backing byte charge on coordinator GPU 0.
pub fn spark_wire_request_owner(plan: &p::ResolvedPlan) -> anyhow::Result<u64> {
    plan.facts
        .allocations
        .iter()
        .find(|a| a.id == "nemochonk.r0.spark.wire" && a.location.device == Device::Coordinator(0))
        .map(|a| a.bytes)
        .ok_or_else(|| anyhow::anyhow!("missing admitted NemoChonk owner nemochonk.r0.spark.wire"))
}

/// Per-block execution modes: 1 RTX keeps every block on GPU 0; 2 RTX splits GDP heads
/// and assigns each DSA block whole to its alternating GPU owner with split FFN.
pub fn modes(cfg: &NemoChonkConfig, gpus: usize) -> Vec<LayerMode> {
    cfg.blocks
        .iter()
        .map(|block| {
            if gpus == 1 {
                WHOLE
            } else if block.is_gdp() {
                LayerMode::HeadSplit
            } else {
                LayerMode::Whole {
                    gpu: cache::dsa_owner(cfg, block.block_idx, gpus).unwrap_or(0) as u8,
                    ffn: FfnMode::Split,
                }
            }
        })
        .collect()
}

pub fn hop_spec(cfg: &NemoChonkConfig, s: &Settings, gpus: usize) -> placement::HopSpec {
    placement::HopSpec {
        storage: placement::HopStorage::ReceiveSlots,
        row_bytes: cfg.dim as u64 * 4,
        rows: s.prefill.rows.max(s.decode_rows),
        lanes: s.prefill.waves,
        entry_gpu: 0,
        head_gpu: head_rank(gpus) as u8,
        terminal: if gpus == 1 {
            placement::TerminalHome::AttentionOwner
        } else {
            placement::TerminalHome::Head
        },
    }
}

/// Materialize and validate `placement::Placement` against `executor_modes::NEMOCHONK`.
pub fn execution(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    solved: &p::ResolvedPlan,
    max_pool_tokens_no_onboard: Option<u64>,
) -> Result<placement::Placement, Refusal> {
    use placement::{AttentionClass, AttentionPlacement, ExpertHome, ExpertRange, LayerAssignment};
    let gpus = inv.gpus;
    let modes = modes(cfg, gpus);
    if solved.decisions.attention != modes
        || solved.decisions.prefill != s.prefill
        || solved.decisions.lanes != 1
    {
        return Err(invalid(
            "nemochonk resolved execution differs from the prepared contract",
        ));
    }
    let local: Vec<usize> = solved
        .decisions
        .onboard_layers
        .iter()
        .flatten()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let count = local.len();
    if local.iter().ne(inv.routed[..count].iter().map(|l| &l.block)) {
        return Err(invalid(
            "nemochonk resolved onboarding is not the declared ordered prefix",
        ));
    }
    let pair = gpus == 2;
    let mut packed_whole = Packed::default();
    let mut packed_ranks = [Packed::default(), Packed::default()];
    for layer in &inv.routed[..count] {
        if pair {
            packed_ranks[0].extend(layer.rtx[0]);
            packed_ranks[1].extend(layer.rtx[1]);
        } else {
            packed_whole.extend(layer.whole);
        }
    }
    let layers = modes
        .iter()
        .enumerate()
        .map(|(block_idx, &mode)| LayerAssignment {
            mode,
            experts: if !cfg.blocks[block_idx].is_moe() {
                ExpertHome::Dense
            } else if local.contains(&block_idx) {
                if pair {
                    ExpertHome::RtxTp2
                } else {
                    ExpertHome::RtxWhole { gpu: 0 }
                }
            } else {
                ExpertHome::Spark
            },
        })
        .collect();
    let spec = hop_spec(cfg, s, gpus);
    let attention = if pair {
        AttentionPlacement::Layers
    } else {
        AttentionPlacement::Heads
    };
    let placement = placement::Placement {
        pool_tokens: solved.pool_tokens,
        pool_limits: placement::PoolLimits(vec![]),
        attention_placement: attention,
        attention_by_kind: vec![
            (
                AttentionClass::Gdp,
                if pair { AttentionPlacement::Heads } else { attention },
            ),
            (AttentionClass::Dsa, attention),
        ],
        peer_row_bytes: 0,
        onboard_layers: count,
        max_pool_tokens_no_onboard,
        layers,
        movables: Vec::new(),
        expert_ranges: (0..gpus)
            .map(|gpu| {
                if pair {
                    ExpertRange {
                        first: 0,
                        layers: 0,
                        peak_bytes: 0,
                    }
                } else {
                    let peak_bytes = s
                        .partial_expert_cache
                        .as_ref()
                        .filter(|_| gpu == 0)
                        .and_then(|pc| pc.arena_layouts.first().and_then(Option::as_ref))
                        .map_or(
                            if count == 0 { 0 } else { packed_whole.bytes() },
                            |a| a.bytes() as u64,
                        );
                    ExpertRange {
                        first: local.first().copied().unwrap_or(0),
                        layers: count,
                        peak_bytes,
                    }
                }
            })
            .collect(),
        residual: placement::residual_homes(&modes, &spec)
            .map_err(|e| invalid(format!("nemochonk hops: {e}")))?,
        hops: placement::plan_hops(&modes, &spec)
            .map_err(|e| invalid(format!("nemochonk hops: {e}")))?,
        tp2: if pair {
            if let Some(pc) = s.partial_expert_cache.as_ref() {
                let bytes0 = pc
                    .arena_layouts
                    .first()
                    .and_then(Option::as_ref)
                    .map_or(0, |a| a.bytes() as u64);
                let bytes1 = pc
                    .arena_layouts
                    .get(1)
                    .and_then(Option::as_ref)
                    .map_or(0, |a| a.bytes() as u64);
                (count > 0 || bytes0 > 0 || bytes1 > 0).then(|| placement::Tp2Range {
                    first: local.first().copied().unwrap_or(0),
                    layers: count,
                    peak_bytes: [bytes0, bytes1],
                })
            } else {
                (count > 0).then(|| placement::Tp2Range {
                    first: local[0],
                    layers: count,
                    peak_bytes: [packed_ranks[0].bytes(), packed_ranks[1].bytes()],
                })
            }
        } else {
            None
        },
        draft_experts: inv.mtp.as_ref().filter(|_| s.mtp).map(|(_, experts)| {
            let gpu = head_rank(gpus) as u8;
            placement::DraftExpertPlacement {
                mode: LayerMode::Whole {
                    gpu,
                    ffn: if pair { FfnMode::Split } else { FfnMode::Owner },
                },
                experts: ExpertHome::RtxWhole { gpu },
                layers: vec![cfg.blocks.len()],
                arena_bytes: experts.bytes() as u64,
                unit_map_fingerprints: vec![experts.id().to_owned()],
            }
        }),
        items: (0..gpus)
            .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
            .collect::<Result<_, _>>()?,
    };
    EXECUTOR
        .check(&placement)
        .map_err(|error| invalid(format!("nemochonk executor: {error}")))?;
    Ok(placement)
}

/// Wire & Spark transport geometry for NemoChonk LatentMoE:
/// wire hidden dim is `expert_latent_dim` (768 Nano / 1536 Flash), ungated 2-matrix MXFP4
/// with `clamped_relu2` (`limit = 16.0`) over `cfg.n_layers` consolidated sublayers.
pub fn geometry(cfg: &NemoChonkConfig) -> cuteafd_core::ExpertGeometry {
    cuteafd_core::ExpertGeometry {
        hidden: cfg.moe.expert_latent_dim as u32,
        experts: cfg.moe.num_experts as u32,
        topk: cfg.moe.num_experts_per_tok as u32,
        intermediate: cfg.moe.expert_hidden_dim as u32,
        layers: cfg.n_layers as u32,
        activation: cuteafd_core::ExpertActivation::ClampedRelu2,
    }
}

pub(crate) fn worker_transport(
    working: &placement::SparkWorkingSet,
    rank: usize,
    geometry: cuteafd_core::ExpertGeometry,
    endpoints: &[cuteafd_core::SparkEndpoint],
    rings: cuteafd_core::SparkRings,
) -> Result<[(&'static str, u64); 4], Refusal> {
    let io = working
        .rank_endpoints_io(rank, geometry, endpoints, rings)
        .map_err(|error| invalid(format!("NemoChonk Spark worker transport: {error:?}")))?;
    Ok([
        ("rdma-rings", io.mapped_rings),
        ("host-expert-exchange", io.host_exchange),
        ("expert-row-indices", io.row_indices),
        ("endpoint-response-prefixes", io.endpoint_staging),
    ])
}

/// Header-exact Spark per-rank `(resident_bytes, SparkIoBytes)` for `SparkAdmission::verify_assignment_bytes`.
pub fn expected_spark_assignments(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    onboard: usize,
) -> Result<Vec<(u64, placement::SparkIoBytes)>, Refusal> {
    if inv.sparks == 0 {
        return Ok(Vec::new());
    }
    let links = spark_link_for(cfg, inv.sparks, s, inv.spark_ingress())?;
    let endpoints: Vec<_> = links
        .iter()
        .map(|link| link.geometry().endpoints.endpoint)
        .collect();
    let rings = links
        .first()
        .ok_or_else(|| invalid("missing NemoChonk Spark endpoint"))?
        .geometry()
        .endpoints
        .rings;
    let working = placement::SparkWorkingSet {
        rtx_layers: inv.routed[..onboard].iter().map(|l| l.sublayer).collect(),
        spark_layers: inv.routed[onboard..].iter().map(|l| l.sublayer).collect(),
        spark_ranks: inv.sparks,
        prefill_lanes: 1,
    };
    let geom = geometry(cfg);
    (0..inv.sparks)
        .map(|rank| {
            let packed = spark_weights(&inv.routed[onboard..], rank);
            let io = working
                .rank_endpoints_io(rank, geom, &endpoints, rings)
                .map_err(|error| invalid(format!("NemoChonk Spark assignment I/O: {error:?}")))?;
            Ok((packed.bytes(), io))
        })
        .collect()
}

/// Spark endpoint on GPU 0 (`Fp8K32` latent ingress for MXFP4, `Bf16` for EXL3/FITQ).
/// Opts into `#1520` §5.4 per-row `u32` cold-route mask staging when `s.partial_expert_cache.is_some()`.
pub fn spark_link_for(
    cfg: &NemoChonkConfig,
    ranks: usize,
    s: &Settings,
    ingress: cuteafd_core::SparkIngress,
) -> Result<Vec<placement::PreparedSparkLink>, Refusal> {
    use placement::{PreparedSparkLink, SparkEndpointOwners, SparkIntakeCandidates};
    let geometry = geometry(cfg);
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks)
        .map_err(|error| invalid(error.to_string()))?;
    let owners = SparkEndpointOwners {
        ranks,
        geometry,
        endpoint: cuteafd_core::SparkEndpoint {
            ring_depth: None,
            capacity: u32::try_from(s.prefill.rows.max(s.decode_rows))
                .map_err(|_| Refusal::Overflow("nemochonk transport rows"))?,
            ingress,
            partial_reply_bytes: None,
        },
        rings,
    };
    let waves = usize::try_from(s.prefill.waves)
        .map_err(|_| Refusal::Overflow("nemochonk transport waves"))?;
    let link = if s.partial_expert_cache.is_some() {
        PreparedSparkLink::endpoint_with_masks(
            "nemochonk.spark",
            0,
            owners,
            waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            s.replies.prefill(false),
            Lifetime::TARGET,
        )?
    } else {
        PreparedSparkLink::endpoint(
            "nemochonk.spark",
            0,
            owners,
            waves,
            true,
            true,
            SparkIntakeCandidates::Probed,
            s.replies.prefill(false),
            Lifetime::TARGET,
        )?
    };
    Ok(vec![link])
}

/// Spark endpoint on GPU 0 using MXFP8 (`Fp8K32`) latent ingress (W4A8 MXFP4×MXFP8).
pub fn spark_link(
    cfg: &NemoChonkConfig,
    ranks: usize,
    s: &Settings,
) -> Result<Vec<placement::PreparedSparkLink>, Refusal> {
    spark_link_for(cfg, ranks, s, cuteafd_core::SparkIngress::Fp8K32)
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, Refusal> {
        Ok(self.0.clone())
    }
}

/// Joint solve via the shared contract planner (`solve_prepared`):
/// 1. Maximizes KV pool up to target (2M default) first.
/// 2. Places the bundled Pixtral 30L vision tower via shared `StillEncoder` (Spark-first with RTX fallback).
/// 3. Under `Onboard::Auto`, automatically maximizes onboarded RTX expert layers
///    inside remaining RTX headroom so Sparks fit without hardcoded onboard counts.
/// 4. Grows automatic KV pool with any slack left after onboarding.
pub fn solve(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    budgets: Vec<p::Budget>,
) -> Result<(p::ResolvedPlan, Option<u64>, Option<EncoderPlacement>), Refusal> {
    let vision = build_still_encoder(inv, s, &budgets)?;
    solve_inner(cfg, inv, s, budgets, vision.as_ref(), None)
}

/// Returns `true` when `s.mtp` is enabled and the exact same launch fits once the MTP drafter is
/// disabled, so capacity refusals caused by the drafter can direct users to `--mtp 0` /
/// `SPECULATOR=off`.
pub fn fits_without_mtp(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    budgets: Vec<p::Budget>,
) -> bool {
    if !s.mtp {
        return false;
    }
    let mut inv_no_mtp = inv.clone();
    inv_no_mtp.mtp = None;
    let mut s_no_mtp = s.clone();
    s_no_mtp.mtp = false;
    s_no_mtp.mtp_expert_workspace = None;
    s_no_mtp.mtp_trellis_scratch = None;
    solve(cfg, &inv_no_mtp, &s_no_mtp, budgets).is_ok()
}

/// Choose how many attention layers sit on card 0 (#1634), for the planner and for server startup.
///
/// The drafter lies on card 1 and the KV pool has the same length on both cards, so card 0 has room to spare.
/// `solve` runs once per split of `inv` ([`cache::dsa_splits`]). The highest `rank` wins; a tie, such as a pinned
/// pool, keeps the fewest moves. Refused splits are skipped; if all are refused, the balanced split's error counts.
pub fn place_dsa<T, E, K: Ord>(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    mut solve: impl FnMut(&NemoChonkConfig, &Inventory) -> Result<T, E>,
    rank: impl Fn(&T) -> K,
) -> Result<(NemoChonkConfig, Inventory, T), E> {
    let mut best = solve(cfg, inv).map(|solved| (cfg.clone(), inv.clone(), solved));
    for (cfg, targets) in cache::dsa_splits(cfg, true).into_iter().skip(1).zip(&inv.moved_targets) {
        let inv = Inventory { targets: targets.clone(), ..inv.clone() };
        let Ok(solved) = solve(&cfg, &inv) else { continue };
        if best.as_ref().map_or(true, |(_, _, held)| rank(&solved) > rank(held)) {
            best = Ok((cfg, inv, solved));
        }
    }
    best
}

/// What [`place_dsa`] prefers: images on the cards first, then the larger KV pool.
pub fn dsa_rank(plan: &p::ResolvedPlan, encoder: Option<&EncoderPlacement>) -> (bool, u64) {
    (encoder.is_some_and(EncoderPlacement::vision_on), plan.pool_tokens)
}

/// The chosen split in one line, for the plan and the server log.
pub fn dsa_split_note(cfg: &NemoChonkConfig) -> String {
    let [card0, card1] = cache::dsa_layers_per_card(cfg);
    format!("DSA attention layers: {card0} on rtx0, {card1} on rtx1 ({} moved off the MTP drafter's card)", cfg.dsa_moved)
}

fn solve_inner(
    cfg: &NemoChonkConfig,
    inv: &Inventory,
    s: &Settings,
    mut budgets: Vec<p::Budget>,
    vision: Option<&StillEncoder>,
    pin_pool_tokens: Option<u64>,
) -> Result<(p::ResolvedPlan, Option<u64>, Option<EncoderPlacement>), Refusal> {
    let mut facts = placement::PoolFacts::new(s.context, s.pool.filter(|&n| n > 0), cache::PAGE_ROWS);
    facts.encoding_limit = Some(u32::MAX as u64);
    facts.target = s.target;
    for gpu in 0..inv.gpus {
        let budget = budgets
            .iter()
            .find(|b| b.locations == [Location::coordinator(gpu as u8)])
            .ok_or_else(|| invalid(format!("nemochonk has no rtx{gpu} budget")))?;
        facts.memory.push(placement::PoolMemory {
            available_bytes: budget.available()?,
            bytes_per_unit: page_bytes(cfg, s, gpu, inv.gpus)?,
        });
    }
    let mut pool = placement::prepare_pool(facts)
        .map_err(|error| invalid(format!("nemochonk pool: {error}")))?;
    if let Some(target_tokens) = pin_pool_tokens {
        pool.pin_selected(target_tokens);
    }
    let maximum = (pool.maximum_tokens() / cache::PAGE_ROWS).max(1);
    let mut contract = contract(cfg, inv, s, vision, maximum)?;
    placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "nemochonk")?;
    let request = p::Request {
        context: s.context,
        pool: s.pool.filter(|&n| n > 0).map_or(p::Pin::Auto, p::Pin::Exact),
        onboard: s.onboard,
        prefill: p::Pin::Exact(s.prefill),
        operation: p::Operation::Serving,
        resident_weight_limit: s.weight_limit,
        spark_reply_formats: if inv.sparks > 0 { s.replies } else { Default::default() },
    };
    let named = owner_names(&contract);
    let prepared = Prepared(contract);
    let plan = p::solve_prepared(request.clone(), budgets.clone(), &prepared, &pool)
        .map_err(|refusal| with_owners(refusal, &budgets, &named))?;
    let admitted_encoder = vision.and_then(|v| v.admitted(&plan));
    // When Sparks serve and onboarding was chosen automatically, also probe onboard=0
    // for the informational `max_pool_tokens_no_onboard` field if Sparks hold all layers.
    let no_onboard = if inv.sparks > 0 && s.onboard == p::Pin::Auto && pin_pool_tokens.is_none() {
        let mut zero = request;
        zero.onboard = p::Pin::Exact(0);
        p::solve_prepared(zero, budgets, &prepared, &pool)
            .ok()
            .map(|p| p.pool_tokens)
    } else {
        None
    };
    Ok((plan, no_onboard, admitted_encoder))
}

fn is_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<Refusal>()
            .is_some_and(placement::fitq2_admission::lacks_memory)
    })
}

fn refusal_is_spark_capacity(refusal: &Refusal) -> bool {
    match refusal {
        Refusal::Capacity { budget, .. } => budget.starts_with("spark"),
        Refusal::FullContextShortfall { limiting, .. } => refusal_is_spark_capacity(limiting),
        _ => false,
    }
}

fn is_spark_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<Refusal>().is_some_and(refusal_is_spark_capacity))
}

fn classify_refusal(refusal: &Refusal, detail: String) -> PartialCacheFallback {
    match refusal {
        Refusal::Capacity { budget, .. } if budget.starts_with("spark") => {
            PartialCacheFallback::SparkCapacityShortfall { detail }
        }
        Refusal::Capacity { budget, .. } if budget.starts_with("rtx") => {
            PartialCacheFallback::CardVramShortfall { detail }
        }
        Refusal::FullContextShortfall { limiting, .. } => classify_refusal(limiting, detail),
        Refusal::PoolExceedsMemoryBound { .. } | Refusal::ResidentWeightLimit { .. } => {
            PartialCacheFallback::CardVramShortfall { detail }
        }
        _ => PartialCacheFallback::HostOrOtherShortfall { detail },
    }
}

fn classify_shortfall(err: &anyhow::Error) -> PartialCacheFallback {
    let detail = format!("{err:#}");
    for cause in err.chain() {
        if let Some(refusal) = cause.downcast_ref::<Refusal>() {
            return classify_refusal(refusal, detail);
        }
    }
    PartialCacheFallback::CardVramShortfall { detail }
}

/// Solves NemoChonk FITQ 2.0 admission honoring `swap.boundary` (`#1574`):
/// - `Off`: 100% identical to [`solve`] + [`execution`] (`partial_expert_cache = None`).
/// - `Static` / `On`: runs exact 2-pass discovery -> `P_min` -> zero-partial dry-run -> balanced
///   ungated (`ClampedRelu2`) startup fill convergence (`other_bytes == 0`), failing closed on
///   unsupported topologies/formats/speculation and filtering complete layers out of online
///   swapping (`253152d6ee`). Compact layers of a ragged package stay whole: on the Sparks, or on the
///   card when they are among the first layers and the Sparks are too small for all (#1646).
///
/// `rtx_workspace_for(rows, compact)` sizes the card's expert workspace: the uniform programs, and with `compact` the
/// ragged ones as well.
#[allow(clippy::too_many_arguments)]
pub fn admit_with_boundary(
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    inv: &Inventory,
    settings: Settings,
    budgets: Vec<p::Budget>,
    tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    swap: &ExpertSwapOptions,
    rtx_workspace_for: impl Fn(usize, bool) -> anyhow::Result<workspace::RtxExpertWorkspace>,
) -> anyhow::Result<AdmittedFitq2Boundary> {
    let vision = build_still_encoder(inv, &settings, &budgets)?;
    admit_with_encoder(
        cfg, catalog, view, inv, settings, budgets, vision.as_ref(), tile_order, swap,
        crate::families::nemochonk::fitq2::PAGE_COMPACT, rtx_workspace_for,
    )
}

// All passes share the candidates selected from physical budgets, even when
// the pinned pool estimator temporarily credits remote arenas during discovery.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_with_encoder(
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    inv: &Inventory,
    settings: Settings,
    budgets: Vec<p::Budget>,
    vision: Option<&StillEncoder>,
    tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    swap: &ExpertSwapOptions,
    page_compact: bool,
    rtx_workspace_for: impl Fn(usize, bool) -> anyhow::Result<workspace::RtxExpertWorkspace>,
) -> anyhow::Result<AdmittedFitq2Boundary> {
    use anyhow::{ensure, Context as _};
    use cuteafd_core::expert_cache::{
        SparkPoolMode, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{rank_arena_layout, ExpertTileOrder, RoutedLayerStaging},
        placement::{
            expert_cache::{
                extract_online_expert_codes, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission,
                Fitq2PartialCacheCard, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
                OnlinePullTopology,
            },
            fitq2_admission::rising,
        },
    };
    use std::collections::BTreeSet;

    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        ensure!(
            swap.budget_bytes.is_none() && swap.ranking.is_none(),
            "expert static diagnostic overrides require EXPERT_SWAP_BOUNDARY=static or on"
        );
        let (solved, no_onboard, encoder) =
            solve_inner(cfg, inv, &settings, budgets, vision, None)?;
        let placement =
            execution(cfg, inv, &settings, &solved, no_onboard).map_err(anyhow::Error::new)?;
        return Ok(AdmittedFitq2Boundary {
            settings,
            solved,
            no_onboard,
            encoder,
            placement,
            partial_expert_cache: None,
            spark_pool: None,
            partial_cache_fallback: None,
        });
    }

    let online_mode = boundary.is_online();
    ensure!(
        matches!(inv.gpus, 1 | 2),
        "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} requires 1 or 2 coordinator GPUs, not {}",
        inv.gpus
    );
    ensure!(
        inv.sparks > 0,
        "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} requires active Sparks (1..=8)"
    );
    ensure!(
        inv.routed_backend.is_exl3(),
        "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} requires a native FITQ 2.0 checkpoint"
    );
    ensure!(
        inv.gpus == 1 || (!catalog.is_ragged && view.fitq2().is_none_or(|m| m.ragged.is_none())),
        "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} on {} coordinator GPUs does not yet support ragged FITQ 2.0 checkpoints; \
         use 1 coordinator GPU or EXPERT_SWAP_BOUNDARY=off",
        inv.gpus
    );
    // NemoChonk FITQ 2.0 `catalog.routed` is unconditionally `SlotPrograms` (slot-ABI).
    if online_mode {
        ensure!(
            tile_order == ExpertTileOrder::InputMajor,
            "NemoChonk EXPERT_SWAP_BOUNDARY=on requires InputMajor tile order, got {tile_order:?}"
        );
    }
    if let p::Pin::Exact(p) = settings.onboard {
        ensure!(
            (p as usize) < inv.routed.len(),
            "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer \
             (RTX_EXPERT_LAYERS={p} pins all {} routed layers)",
            inv.routed.len()
        );
    }

    // Pass 1: exact `Off` discovery to lock target KV pool (`pool_tokens*`) and audit baseline.
    let (pass1_solved, pass1_no_onboard, pass1_encoder) =
        solve_inner(cfg, inv, &settings, budgets.clone(), vision, None)?;
    let pass1_placement = execution(cfg, inv, &settings, &pass1_solved, pass1_no_onboard)
        .map_err(anyhow::Error::new)?;
    let target_pool_tokens = pass1_placement.pool_tokens;
    let ref_off_onboard_layers = pass1_placement.onboard_layers;
    let ref_off_arena_bytes: u64 = pass1_solved
        .facts
        .allocations
        .iter()
        .filter(|a| {
            (0..inv.gpus).any(|g| a.location == Location::coordinator(g as u8))
                && a.category == Category::Experts
                && a.view.is_none()
        })
        .map(|a| a.bytes)
        .sum();
    let fallback_off = |reason: PartialCacheFallback| AdmittedFitq2Boundary {
        settings: settings.clone(),
        solved: pass1_solved.clone(),
        no_onboard: pass1_no_onboard,
        encoder: pass1_encoder.clone(),
        placement: pass1_placement.clone(),
        partial_expert_cache: None,
        spark_pool: None,
        partial_cache_fallback: Some(reason),
    };
    if ref_off_onboard_layers >= inv.routed.len() {
        return Ok(fallback_off(PartialCacheFallback::AllLayersOnCards));
    }

    let online_spark_extra = if online_mode {
        let (arena, reg) =
            cuteafd_loader_placement::placement::expert_cache::spark_expert_export_bytes()?;
        arena.saturating_add(reg)
    } else {
        0
    };
    let spark_loc = |rank: usize| Location {
        device: Device::Spark(rank as u8),
        domain: Domain::Managed,
    };
    // Account for all fixed Spark allocations (execution/staging workspace, transport rings,
    // runtime reserve, optional Pixtral vision tower) when picking initial `P_min`.
    let spark_non_expert_bytes: Vec<u64> = (0..inv.sparks)
        .map(|rank| {
            let loc = spark_loc(rank);
            let expert_prefix = format!("nemochonk.spark{rank}.experts.");
            pass1_solved
                .facts
                .allocations
                .iter()
                .filter(|a| {
                    a.location == loc
                        && (!a.id.starts_with(&expert_prefix) || a.category != Category::Experts)
                })
                .map(|a| a.bytes)
                .sum::<u64>()
        })
        .collect();

    let initial_pinned_p = match settings.onboard {
        p::Pin::Exact(p) => p as usize,
        p::Pin::Auto => {
            let spark_fits = |p: usize| -> bool {
                (0..inv.sparks).all(|rank| {
                    let Some(budget) = budgets.iter().find(|b| b.id == format!("spark{rank}"))
                    else {
                        return false;
                    };
                    let Ok(avail) = budget.available() else {
                        return false;
                    };
                    let packed = spark_weights(&inv.routed[p..], rank);
                    let Ok(experts) = WeightArenaLayout::spark_backing_bytes(packed.bytes()) else {
                        return false;
                    };
                    let pt = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(experts);
                    let need = experts
                        .saturating_add(pt)
                        .saturating_add(spark_non_expert_bytes[rank])
                        .saturating_add(online_spark_extra);
                    need <= avail
                })
            };
            (0..inv.routed.len())
                .find(|&p| spark_fits(p))
                .unwrap_or(ref_off_onboard_layers)
        }
    };
    ensure!(
        initial_pinned_p < inv.routed.len(),
        "NemoChonk EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer"
    );

    let max_pinned_p = match settings.onboard {
        p::Pin::Exact(p) => p as usize,
        p::Pin::Auto => ref_off_onboard_layers
            .max(initial_pinned_p)
            .min(inv.routed.len() - 1),
    };
    let decode_rows = usize::try_from(settings.decode_rows)?;
    let most_rows = usize::try_from(settings.prefill.rows.max(settings.decode_rows))?;
    let splits_prefill = swap.prefill_on_card == cuteafd_core::expert_cache::ExpertPrefillOnCard::All;
    let all_trunk_staged_by_card: Vec<BTreeMap<usize, RoutedLayerStaging>> = (0..inv.gpus)
        .map(|rank| {
            crate::families::nemochonk::fitq2::plan_trunk_routed_staging(
                cfg, catalog, view, inv.gpus, rank, false, tile_order,
            )
        })
        .collect::<anyhow::Result<_>>()?;

    struct DryCandidate {
        pinned_p: usize,
        workspace_rows: usize,
        rtx_workspace: workspace::RtxExpertWorkspace,
        split: Fitq2SplitWorkSizing,
        online_sizing: Option<OnlinePullPlanSizing>,
        whole_staged_by_card: Vec<Vec<(usize, RoutedLayerStaging)>>,
        dry_solved: p::ResolvedPlan,
        dry_omitted_online: bool,
    }

    let run_dry_pass = |include_online: bool|
     -> anyhow::Result<(Option<DryCandidate>, Option<PartialCacheFallback>)> {
        let mut last_fallback: Option<PartialCacheFallback> = None;
        for pinned_p in initial_pinned_p..=max_pinned_p {
            let workspace_rows = if pinned_p == 0 && !splits_prefill {
                decode_rows
            } else {
                most_rows
            };
            let (pinned, remote) = inv.routed.split_at(pinned_p);
            let compact = pinned.iter().any(|l| l.is_ragged)
                || (page_compact && remote.iter().any(|l| l.is_ragged));
            let rtx_workspace = rtx_workspace_for(workspace_rows, compact)?;
            let paged_count = remote.iter().filter(|l| page_compact || !l.is_ragged).count();
            if paged_count == 0 {
                return Ok((None, Some(PartialCacheFallback::OnlyCompactLayers)));
            }
            // CRITICAL: NemoChonk routed experts run in latent space (`expert_latent_dim`),
            // and are UNGATED (`ClampedRelu2`: 2 projections `w1`/`w2`, NO `gate`, `gated = false`).
            let mut split = Fitq2SplitWorkSizing::compute(
                decode_rows,
                cfg.moe.expert_latent_dim,
                cfg.moe.num_experts_per_tok,
                cfg.moe.num_experts,
                paged_count,
            )?;
            if splits_prefill {
                split = split.with_prefill_for_cards(
                    inv.gpus,
                    usize::try_from(settings.prefill.rows)?,
                    usize::try_from(settings.prefill.waves)?,
                    cfg.moe.expert_latent_dim,
                    cfg.moe.num_experts_per_tok,
                    paged_count,
                )?;
            }
            let online_sizing = if include_online {
                let spark_split = cuteafd_core::tp_units::fitq_spark_split(
                    inv.sparks,
                    cfg.moe.expert_hidden_dim,
                )
                .map_err(|err| {
                    anyhow::anyhow!(
                        "NemoChonk EXPERT_SWAP_BOUNDARY=on invalid FITQ 2.0 Spark split \
                         (sparks={}, intermediate={}): {err}",
                        inv.sparks,
                        cfg.moe.expert_hidden_dim
                    )
                })?;
                let sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
                    view,
                    cfg.moe.expert_latent_dim,
                    cfg.moe.expert_hidden_dim,
                    cfg.moe.num_experts,
                    false,
                    OnlinePullTopology {
                        rtx_world: inv.gpus,
                        spark_world: inv.sparks,
                        routed_tp: spark_split.tp,
                    },
                    paged_count,
                )?;
                Some(if splits_prefill {
                    sizing.with_prefill_bitsets(cfg.moe.num_experts, paged_count)?
                } else {
                    sizing
                })
            } else {
                None
            };
            let mut whole_staged_by_card = Vec::with_capacity(inv.gpus);
            let mut dry_arenas = Vec::with_capacity(inv.gpus);
            for rank in 0..inv.gpus {
                let mut whole_staged: Vec<(usize, RoutedLayerStaging)> = inv.routed[..pinned_p]
                    .iter()
                    .map(|l| {
                        let st = all_trunk_staged_by_card[rank]
                            .get(&l.sublayer)
                            .with_context(|| {
                                format!(
                                    "missing staged trunk sublayer {} on card {rank}/{}",
                                    l.sublayer, inv.gpus
                                )
                            })?
                            .clone();
                        Ok((l.sublayer, st))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                whole_staged.sort_by_key(|(id, _)| *id);
                let dry_arena = if whole_staged.is_empty() {
                    None
                } else {
                    Some(rank_arena_layout(
                        i32::try_from(rank)?,
                        "fitq2",
                        &rising(&whole_staged),
                    )?)
                };
                whole_staged_by_card.push(whole_staged);
                dry_arenas.push(dry_arena);
            }

            let mut dry_settings = settings.clone();
            dry_settings.onboard = p::Pin::Exact(pinned_p as u64);
            dry_settings.partial_expert_cache = Some(PartialCacheContract {
                pinned_layers: pinned_p,
                arena_layouts: dry_arenas,
                workspace_rows,
                rtx_workspace,
                split,
                online: online_sizing,
            });
            match solve_inner(
                cfg,
                inv,
                &dry_settings,
                budgets.clone(),
                vision,
                Some(target_pool_tokens),
            ) {
                Ok((dry_solved, _, _)) => {
                    return Ok((
                        Some(DryCandidate {
                            pinned_p,
                            workspace_rows,
                            rtx_workspace,
                            split,
                            online_sizing,
                            whole_staged_by_card,
                            dry_solved,
                            dry_omitted_online: online_mode && !include_online,
                        }),
                        None,
                    ));
                }
                Err(refusal) => {
                    let err = anyhow::Error::new(refusal);
                    if settings.onboard == p::Pin::Auto
                        && pinned_p < max_pinned_p
                        && is_spark_capacity_shortfall(&err)
                    {
                        last_fallback = Some(classify_shortfall(&err));
                        continue;
                    }
                    if is_capacity_shortfall(&err) {
                        return Ok((None, Some(classify_shortfall(&err))));
                    }
                    return Err(err)
                        .context("NemoChonk EXPERT_SWAP_BOUNDARY dry-run admission failed");
                }
            }
        }
        Ok((None, last_fallback))
    };

    let (mut selected_dry, primary_fallback) = run_dry_pass(online_mode)?;
    if selected_dry.is_none() && online_mode {
        // Retry without online pull/export owners; Pass 2 accepts this candidate ONLY if every
        // cached remote layer fills completely (`swappable_layer_ids.is_empty()`).
        let (owner_free_dry, _) = run_dry_pass(false)?;
        selected_dry = owner_free_dry;
    }

    let Some(DryCandidate {
        pinned_p,
        workspace_rows,
        rtx_workspace,
        split,
        online_sizing,
        whole_staged_by_card,
        dry_solved,
        dry_omitted_online,
    }) = selected_dry
    else {
        let reason = primary_fallback.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
            detail: "no feasible P_min found for partial expert cache".into(),
        });
        return Ok(fallback_off(reason));
    };

    let target_pool_tokens = dry_solved.pool_tokens;
    // Bound the shared balanced fill by the TIGHTEST coordinator card (`min` over `rtx0..rtx{gpus}`)
    // so both cards fit cleanly under one identical `(descriptor_map, resident_bitset)` map
    // (crucial on 2×RTX where `head_rank = 1` carries LM head + MTP).
    let slack = (0..inv.gpus)
        .map(|gpu| {
            let budget_id = format!("rtx{gpu}");
            let mut card_slack = dry_solved
                .phases
                .iter()
                .filter(|pb| pb.budget == budget_id)
                .map(|pb| pb.available.saturating_sub(pb.owned.saturating_add(pb.opaque)))
                .min()
                .unwrap_or(0);
            if let Some(limit) = settings.weight_limit {
                let current_rw: u64 = dry_solved
                    .facts
                    .resident_weights
                    .iter()
                    .filter(|rw| rw.location == Location::coordinator(gpu as u8))
                    .map(|rw| rw.weights.0)
                    .sum();
                card_slack = card_slack.min(limit.0.saturating_sub(current_rw));
            }
            card_slack
        })
        .min()
        .unwrap_or(0);
    // Account for ~0.5% SM120 arena page-table + 2 MiB granule overhead on the unified arena.
    let mut cache_budget = slack.saturating_mul(995) / 1000;
    if let Some(cap_bytes) = swap.budget_bytes {
        cache_budget = cache_budget.min(cap_bytes);
    }

    let pinned_sublayers: BTreeSet<usize> =
        inv.routed[..pinned_p].iter().map(|l| l.sublayer).collect();

    // Prices and pinning are invariant across cache-budget retries.
    let layer_specs = if cache_budget == 0 {
        Vec::new()
    } else {
        crate::families::nemochonk::fitq2::startup_specs(
            cfg, view, &pinned_sublayers, inv.gpus, 0, page_compact,
        )?
    };

    let routed: Vec<usize> = inv.routed.iter().map(|l| l.sublayer).collect();
    let start = cuteafd_loader_placement::placement::saved_use::StartOrder::new(
        swap.ranking.as_ref(), swap.saved_use.as_ref(), view, &routed, cfg.moe.num_experts,
    );

    // Pass 2: converge balanced ungated partial startup fill + exact unified arena admission (`other_bytes == 0`).
    // Preserve any Pass-2 capacity shortfall as the fallback reason rather than returning Err and blocking
    // startup when shrinking `cache_budget` causes the next fill attempt to stage 0 experts (or exhaust retries).
    // Non-capacity errors still propagate fail-closed immediately.
    let mut last_capacity_fallback: Option<PartialCacheFallback> = None;
    for _attempt in 0..6 {
        if cache_budget == 0 {
            break;
        }
        let fill_budget = StartupFillBudget {
            boundary,
            cache_bytes: cache_budget,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let (plan, partial_staged_by_card) = crate::families::nemochonk::fitq2::stage_balanced_fill(
            cfg, view, &layer_specs, &fill_budget, start.fill(), inv.gpus, tile_order,
        )?;
        if partial_staged_by_card[0].is_empty() {
            break;
        }
        let partial_layer_ids: Vec<usize> =
            partial_staged_by_card[0].iter().map(|(id, _)| *id).collect();
        // Complete (`resident_experts.is_none()`) layers stay fixed on `skip_spark = true` and are
        // excluded from online swap tables (`253152d6ee`). All-complete starts strip online owners!
        let swappable_layer_ids: Vec<usize> = partial_staged_by_card[0]
            .iter()
            .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
            .collect();
        if dry_omitted_online && !swappable_layer_ids.is_empty() {
            let reason = primary_fallback.unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
                detail: "online pull/export allocations did not fit and cached layers did not fill completely".into(),
            });
            return Ok(fallback_off(reason));
        }
        let online = if online_mode && !swappable_layer_ids.is_empty() {
            let expert_codes = extract_online_expert_codes(&layer_specs, &swappable_layer_ids);
            // Both inputs come from this fill. A mismatched code set, invalid
            // geometry or overflow is an invariant failure even if a smaller
            // fill could hide the layer. Ragged TP2 was refused before the dry
            // pass. Retry only capacity shortfalls from the solver below.
            let sizing = online_sizing.context("missing dry online sizing")?
                .for_staged(&partial_staged_by_card[0], &expert_codes, splits_prefill)
                .context("NemoChonk online pull sizing after startup fill failed")?;
            Some(Fitq2OnlineCacheAdmission { sizing, expert_codes, start: start.clone() })
        } else {
            None
        };

        let mut all_rtx_layers_by_card = Vec::with_capacity(inv.gpus);
        let mut arena_layouts = Vec::with_capacity(inv.gpus);
        for (rank, partial_staged) in partial_staged_by_card.into_iter().enumerate() {
            let mut all_rtx_layers = whole_staged_by_card[rank].clone();
            all_rtx_layers.extend(partial_staged);
            // The one place where NemoChonk's start says whether its partial layers may run INT8 prefill programs.
            for facts in all_rtx_layers.iter_mut().filter_map(|(_, staging)| staging.layer_wide.as_mut()) {
                facts.split_prefill = split.prefill.is_some();
            }
            all_rtx_layers.sort_by_key(|(id, _)| *id);
            let arena_layout = rank_arena_layout(
                i32::try_from(rank)?,
                "fitq2",
                &rising(&all_rtx_layers),
            )?;
            all_rtx_layers_by_card.push(all_rtx_layers);
            arena_layouts.push(arena_layout);
        }

        let mut pass2_settings = settings.clone();
        pass2_settings.onboard = p::Pin::Exact(pinned_p as u64);
        pass2_settings.partial_expert_cache = Some(PartialCacheContract {
            pinned_layers: pinned_p,
            arena_layouts: arena_layouts.iter().cloned().map(Some).collect(),
            workspace_rows,
            rtx_workspace,
            split,
            online: online.as_ref().map(|cache| cache.sizing),
        });
        match solve_inner(
            cfg,
            inv,
            &pass2_settings,
            budgets.clone(),
            vision,
            Some(target_pool_tokens),
        ) {
            Ok((solved, no_onboard, encoder)) if solved.pool_tokens == target_pool_tokens => {
                let placement = execution(cfg, inv, &pass2_settings, &solved, no_onboard)
                    .map_err(anyhow::Error::new)?;
                let spark_pool = spark_pool::SparkPool::complete(
                    view, tile_order, cfg, inv, pinned_p, &plan, &layer_specs, start.fill(),
                )?;
                spark_pool::reconcile_complete(inv, pinned_p, &solved.facts, &spark_pool)?;
                let card_workspace = [rtx_workspace.scratch, rtx_workspace.output];
                let mut layers_iter = all_rtx_layers_by_card.into_iter();
                let mut arenas_iter = arena_layouts.into_iter();
                let rtx_layers = layers_iter.next().expect("card 0 layers");
                let arena_layout = arenas_iter.next().expect("card 0 arena");
                let card1 = layers_iter.next().zip(arenas_iter.next()).map(|(rtx_layers, arena_layout)| {
                    Fitq2PartialCacheCard {
                        rtx_layers,
                        arena_layout,
                    }
                });
                let cache = Fitq2PartialCacheAdmission {
                    plan,
                    rtx_layers,
                    partial_layer_ids,
                    arena_layout,
                    card1,
                    spark_pool_mode: SparkPoolMode::Complete,
                    workspace_rows,
                    card_workspace,
                    card_scratch: Vec::new(),
                    split,
                    online,
                    saved_use: start.saved().cloned(),
                    reference_off_onboard_layers: ref_off_onboard_layers,
                    reference_off_arena_bytes: ref_off_arena_bytes,
                };
                ensure!(
                    cache.rtx_world() == inv.gpus,
                    "NemoChonk partial expert cache rtx_world ({}) != admitted coordinator GPUs ({})",
                    cache.rtx_world(),
                    inv.gpus
                );
                if let Some(online_adm) = &cache.online {
                    let expected_split = cuteafd_core::tp_units::fitq_spark_split(
                        inv.sparks,
                        cfg.moe.expert_hidden_dim,
                    )
                    .map_err(|err| {
                        anyhow::anyhow!(
                            "NemoChonk EXPERT_SWAP_BOUNDARY=on invalid FITQ 2.0 Spark split \
                             (sparks={}, intermediate={}): {err}",
                            inv.sparks,
                            cfg.moe.expert_hidden_dim
                        )
                    })?;
                    ensure!(
                        cache.rtx_world() == online_adm.sizing.rtx_world(),
                        "NemoChonk partial expert cache rtx_world ({}) != online pull sizing rtx_world ({})",
                        cache.rtx_world(),
                        online_adm.sizing.rtx_world()
                    );
                    ensure!(
                        online_adm.sizing.spark_world == inv.sparks
                            && online_adm.sizing.routed_tp == expected_split.tp,
                        "NemoChonk online pull sizing (spark_world={}, routed_tp={}) != admitted Spark split (spark_world={}, routed_tp={})",
                        online_adm.sizing.spark_world,
                        online_adm.sizing.routed_tp,
                        inv.sparks,
                        expected_split.tp
                    );
                }
                return Ok(AdmittedFitq2Boundary {
                    settings: pass2_settings,
                    solved,
                    no_onboard,
                    encoder,
                    placement,
                    spark_pool: Some(spark_pool),
                    partial_expert_cache: Some(cache),
                    partial_cache_fallback: None,
                });
            }
            Ok((solved, _, _)) => {
                last_capacity_fallback = Some(PartialCacheFallback::CardVramShortfall {
                    detail: format!(
                        "NemoChonk partial expert cache pass2 pool_tokens {} < target {}",
                        solved.pool_tokens, target_pool_tokens
                    ),
                });
                cache_budget = cache_budget.saturating_mul(97) / 100;
            }
            Err(refusal) => {
                let err = anyhow::Error::new(refusal);
                if is_capacity_shortfall(&err) {
                    last_capacity_fallback = Some(classify_shortfall(&err));
                    cache_budget = cache_budget.saturating_mul(96) / 100;
                } else {
                    return Err(err)
                        .context("NemoChonk EXPERT_SWAP_BOUNDARY pass-2 admission failed");
                }
            }
        }
    }

    let reason = last_capacity_fallback
        .or_else(|| dry_omitted_online.then_some(primary_fallback).flatten())
        .unwrap_or_else(|| PartialCacheFallback::CardVramShortfall {
            detail: "no partial experts fit in leftover card VRAM".into(),
        });
    Ok(fallback_off(reason))
}

struct Owner {
    location: Location,
    name: String,
    lifetime: Lifetime,
    always: bool,
}

struct Owners {
    order: p::PhaseOrder,
    owners: Vec<Owner>,
}

fn owner_names(contract: &p::Contract) -> Owners {
    let generic = |id: &str| match id.split_once(".experts.") {
        Some((head, tail)) if tail.split('.').next().is_some_and(|n| n.parse::<usize>().is_ok()) => {
            format!(
                "{head}.experts.{{n}}{}",
                tail.split_once('.').map_or(String::new(), |(_, rest)| format!(".{rest}"))
            )
        }
        _ => id.to_owned(),
    };
    let owners = contract
        .components
        .iter()
        .filter_map(|component| {
            let (location, name, lifetime) = match &component.kind {
                ComponentKind::Allocation { template, .. } => {
                    (template.location, generic(&template.id), template.lifetime)
                }
                ComponentKind::Allowance(a) | ComponentKind::PhysicalAllowance(a) => {
                    (a.location, a.source.clone(), a.lifetime)
                }
                ComponentKind::DriverPageTables {
                    location,
                    backing,
                    lifetime,
                    ..
                } => (*location, format!("{} page tables", generic(backing)), *lifetime),
                _ => return None,
            };
            Some(Owner {
                location,
                name,
                lifetime,
                always: component.activation.clauses.iter().any(Vec::is_empty),
            })
        })
        .collect();
    Owners {
        order: contract.phase_order,
        owners,
    }
}

fn with_owners(refusal: Refusal, budgets: &[p::Budget], named: &Owners) -> Refusal {
    match refusal {
        Refusal::Capacity {
            budget,
            phase,
            required,
            available,
            owners,
        } if owners.is_empty() => {
            let locations = budgets
                .iter()
                .find(|b| b.id == budget)
                .map(|b| b.locations.clone())
                .unwrap_or_default();
            let live: Vec<&Owner> = named
                .owners
                .iter()
                .filter(|o| locations.contains(&o.location) && o.lifetime.contains(phase, named.order))
                .collect();
            let contributors: std::collections::BTreeSet<&str> =
                live.iter().filter(|o| o.always).map(|o| o.name.as_str()).collect();
            let possible: std::collections::BTreeSet<&str> = live
                .iter()
                .filter(|o| !o.always && !contributors.contains(o.name.as_str()))
                .map(|o| o.name.as_str())
                .collect();
            let owners = contributors
                .into_iter()
                .map(str::to_owned)
                .chain(possible.into_iter().map(|name| format!("{name} (if selected)")))
                .collect();
            Refusal::Capacity {
                budget,
                phase,
                required,
                available,
                owners,
            }
        }
        Refusal::FullContextShortfall {
            context,
            requirement,
            tokens,
            limiting,
        } => Refusal::FullContextShortfall {
            context,
            requirement,
            tokens,
            limiting: Box::new(with_owners(*limiting, budgets, named)),
        },
        other => other,
    }
}

pub fn planned_budget(gpu: u8, bytes: u64) -> p::Budget {
    let context = placement::ArchContext::coordinator(bytes, None).context_bytes;
    p::Budget {
        id: format!("rtx{gpu}"),
        locations: vec![Location::coordinator(gpu)],
        physical_bytes: bytes,
        logical_bytes: bytes,
        headroom: placement::reserve::gpu("nemochonk"),
        baseline: p::Baseline::Forecast {
            occupied: context,
            source: "SM120 CUDA context forecast; nemochonk native modules are not built yet (#962)".into(),
            assumed: true,
        },
    }
}

pub fn spark_budget(rank: u8, bytes: u64) -> p::Budget {
    p::Budget {
        id: format!("spark{rank}"),
        locations: vec![Location {
            device: Device::Spark(rank),
            domain: Domain::Managed,
        }],
        physical_bytes: bytes,
        logical_bytes: bytes,
        headroom: placement::reserve::spark(),
        baseline: p::Baseline::Forecast {
            occupied: 0,
            source: "Spark worker arena owned by the serving process".into(),
            assumed: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::{
        exl3_storage::Exl3Codebook,
        fitq2::{slots::SlotClass, A8Block},
    };

    /// Direct unit test of all three FITQ 2.0 `a8_block_size` states (`Default`/`Block(128)`,
    /// `WholeToken`, and `Block(n != 128)`) against both `A8Block::require_a8` and
    /// `check_fitq2_prefill`, proving exact diagnostic separation between the block-size gate
    /// and NemoChonk's downstream ungated-routed refusal.
    #[test]
    fn fitq2_prefill_and_require_a8_exercise_all_three_a8_block_size_states() {
        // 1. Direct `A8Block::require_a8()` contract across all three states.
        A8Block::Default
            .require_a8()
            .expect("omitted a8_block_size (Default=128) must pass require_a8");
        A8Block::Block(128)
            .require_a8()
            .expect("explicit a8_block_size=128 must pass require_a8");
        for bad in [A8Block::WholeToken, A8Block::Block(64), A8Block::Block(256)] {
            let err = bad
                .require_a8()
                .expect_err(&format!("{bad:?} must fail require_a8"));
            assert!(
                err.to_string().contains("A8 requires a8_block_size=128"),
                "{bad:?}: unexpected require_a8 error: {err:#}"
            );
        }

        let fitq2_routed = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::M.menu().to_vec(),
        };
        let req_routed_int8 = fitq_prefill::Request::Parts {
            core: fitq_prefill::Mode::Exact,
            routed: fitq_prefill::Mode::Int8,
        };
        let req_core_int8 = fitq_prefill::Request::Parts {
            core: fitq_prefill::Mode::Int8,
            routed: fitq_prefill::Mode::Exact,
        };
        let req_both_int8 = fitq_prefill::Request::Parts {
            core: fitq_prefill::Mode::Int8,
            routed: fitq_prefill::Mode::Int8,
        };

        // 2. Non-A8 requests (`auto` / `exact`) never trip `require_a8` and always select A16.
        for a8 in [
            A8Block::Default,
            A8Block::Block(128),
            A8Block::WholeToken,
            A8Block::Block(64),
        ] {
            for req in [fitq_decode::Request::AUTO, fitq_decode::Request::EXACT] {
                let decode = check_fitq2_decode(
                    req, std::path::Path::new("nemochonk"), &fitq2_routed, true, Some(a8), 64, 0,
                ).unwrap();
                assert_eq!(decode, fitq_decode::Decode::EXACT, "{a8:?} {req}");
            }
            for req in [fitq_prefill::Request::Auto, fitq_prefill::Request::Exact] {
                assert_eq!(
                    check_fitq2_prefill(req, &fitq2_routed, Some(a8)).unwrap(),
                    fitq_prefill::Policy::Exact,
                    "{a8:?} {req}: expected A16 Policy::Exact"
                );
            }
        }

        // 3. `WholeToken` (`null`) and `Block(n != 128)` fail closed AT `require_a8()` BEFORE
        //    checking routed and dense support.
        for bad_a8 in [A8Block::WholeToken, A8Block::Block(64), A8Block::Block(256)] {
            for req in [
                fitq_prefill::Request::Int8,
                req_routed_int8,
                req_core_int8,
                req_both_int8,
            ] {
                let err = check_fitq2_prefill(req, &fitq2_routed, Some(bad_a8))
                    .expect_err(&format!("{bad_a8:?} {req} must fail at require_a8"));
                assert!(
                    err.to_string().contains("A8 requires a8_block_size=128"),
                    "{bad_a8:?} {req}: expected require_a8 diagnostic, got: {err:#}"
                );
            }
        }

        // 4. `Default` and `Block(128)` PASS `require_a8()`: the routed experts of a slot package run INT8 where
        //    the request names it, independently of the dense core.
        for ok_a8 in [A8Block::Default, A8Block::Block(128)] {
            for req in [fitq_prefill::Request::Int8, req_routed_int8, req_both_int8] {
                assert_eq!(
                    check_fitq2_prefill(req, &fitq2_routed, Some(ok_a8)).unwrap(),
                    fitq_prefill::Policy::Int8,
                    "{ok_a8:?} {req}"
                );
            }
            // MCG and MUL1 experts have no INT8 prefill program.
            let mul1 = RoutedBackend::Exl3 { codebook: Exl3Codebook::Mul1, tiers: vec![4, 5] };
            let refused = check_fitq2_prefill(req_routed_int8, &mul1, Some(ok_a8)).unwrap_err().to_string();
            assert!(refused.contains("A16 only"), "{refused}");
            assert_eq!(
                check_fitq2_prefill(req_core_int8, &fitq2_routed, Some(ok_a8)).unwrap(),
                fitq_prefill::Policy::Exact,
            );
            assert!(dense_a8_prefill(req_core_int8, Some(ok_a8)));
            assert!(dense_a8_prefill(fitq_prefill::Request::Auto, Some(ok_a8)));
            assert!(!dense_a8_prefill(fitq_prefill::Request::Exact, Some(ok_a8)));
        }

        // 5. Explicit `core:int8` is refused on non-FITQ2 checkpoints (plain MXFP4 & MC).
        let mxfp4_core_err =
            check_exl3_prefill(req_core_int8, &RoutedBackend::Mxfp4).expect_err("core:int8");
        assert!(
            mxfp4_core_err.to_string().contains("needs an int8 dense core"),
            "unexpected non-FITQ2 core:int8 error: {mxfp4_core_err:#}"
        );
    }

    #[test]
    fn expert_swap_boundary_recursive_full_context_shortfall_classification() {
        let wrap = |inner: Refusal| Refusal::FullContextShortfall {
            context: 262_144,
            requirement: p::ContextRequirement::Pinned,
            tokens: 131_072,
            limiting: Box::new(inner),
        };
        let nested_spark = wrap(wrap(Refusal::Capacity {
            budget: "spark1".into(),
            phase: Phase::Ready,
            required: 100,
            available: 80,
            owners: Vec::new(),
        }));
        assert!(refusal_is_spark_capacity(&nested_spark));
        assert!(matches!(
            classify_refusal(&nested_spark, "spark1 shortfall".into()),
            PartialCacheFallback::SparkCapacityShortfall { .. }
        ));

        let nested_rtx = wrap(Refusal::Capacity {
            budget: "rtx0".into(),
            phase: Phase::Ready,
            required: 100,
            available: 80,
            owners: Vec::new(),
        });
        assert!(!refusal_is_spark_capacity(&nested_rtx));
        assert!(matches!(
            classify_refusal(&nested_rtx, "rtx0 shortfall".into()),
            PartialCacheFallback::CardVramShortfall { .. }
        ));

        let nested_host = wrap(Refusal::Capacity {
            budget: "host".into(),
            phase: Phase::Load,
            required: 100,
            available: 80,
            owners: Vec::new(),
        });
        assert!(!refusal_is_spark_capacity(&nested_host));
        assert!(matches!(
            classify_refusal(&nested_host, "host shortfall".into()),
            PartialCacheFallback::HostOrOtherShortfall { .. }
        ));
    }

    #[test]
    fn expert_swap_boundary_ungated_clamped_relu2_nano_and_flash_sizing_vs_gated() {
        use cuteafd_loader_placement::placement::expert_cache::{
            fitq2_spark_share_bytes_for_codes, Fitq2SplitWorkSizing,
        };

        // Nano: dim=3072, latent=768, inter=4096, E=512, topk=10 (2-projection ungated ClampedRelu2).
        // Flash: dim=5632, latent=1536, inter=7168, E=512, topk=10 (2-projection ungated ClampedRelu2).
        for (label, dim, latent, inter, world) in [
            ("Nano", 3072usize, 768usize, 4096usize, 2usize),
            ("Flash", 5632usize, 1536usize, 7168usize, 2usize),
            ("Flash-7S", 5632usize, 1536usize, 7168usize, 7usize),
        ] {
            let split_latent = Fitq2SplitWorkSizing::compute(64, latent, 10, 512, 20).unwrap();
            let split_full_dim = Fitq2SplitWorkSizing::compute(64, dim, 10, 512, 20).unwrap();
            assert_eq!(
                split_latent.split_hot_shared_bytes,
                (64 * latent * 2) as u64,
                "{label}: hot_latent must be sized for expert_latent_dim, not full hidden dim"
            );
            assert!(
                split_latent.split_hot_shared_bytes < split_full_dim.split_hot_shared_bytes,
                "{label}: latent split buffer must be strictly smaller than hidden-dim buffer"
            );

            // Compare ungated (`gated=false`, 2 matrices) vs gated (`gated=true`, 3 matrices) share bytes!
            for code in [
                cuteafd_loader_io::formats::exl3_storage::FITQ_FQ1P25 as u32,
                cuteafd_loader_io::formats::exl3_storage::FITQ_FQ1P75 as u32,
                cuteafd_loader_io::formats::exl3_storage::FITQ_FQ2 as u32,
                4u32,
            ] {
                let ungated = fitq2_spark_share_bytes_for_codes(
                    latent, inter, world, false, code, code,
                )
                .unwrap();
                let gated = fitq2_spark_share_bytes_for_codes(
                    latent, inter, world, true, code, code,
                )
                .unwrap();
                let ratio = ungated as f64 / gated as f64;
                assert!(
                    ratio > 0.60 && ratio < 0.72,
                    "{label} code={code}: ungated {ungated} B vs gated {gated} B (ratio {ratio:.3}) must reflect 2 vs 3 projections"
                );
            }
        }
    }
}
