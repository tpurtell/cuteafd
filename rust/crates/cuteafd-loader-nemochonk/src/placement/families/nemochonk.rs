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
    weights::{head_owner, head_rank, splits_head, MtpExpertBackend, Packed, RoutedBackend, RoutedLayer},
    workspace::{self, RankStep},
};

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
    #[error("NemoChonk --gqa-kv-cache supports fp8 (528 B) or bf16 (1024 B), not {}", .0.label())]
    UnsupportedDsaKv(cuteafd_core::GqaRowServingLayout),
    #[error("NemoChonk --draft-kv-cache supports bf16 (1024 B) or fp8 (528 B), not {}", .0.label())]
    UnsupportedDraftKv(cuteafd_core::GqaPlaneKvLayout),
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
    ) {
        return Err(ServingRefusal::UnsupportedDsaKv(req.kv.dsa));
    }
    if !matches!(
        req.kv.draft,
        cuteafd_core::GqaPlaneKvLayout::Bf16 | cuteafd_core::GqaPlaneKvLayout::Fp8
    ) {
        return Err(ServingRefusal::UnsupportedDraftKv(req.kv.draft));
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

/// Resolve and validate `EXL3_PREFILL` for NemoChonk (#31367):
/// - `auto` selects Spark A16 (`Policy::Exact`) for general FITQ pairs including `2.5+3.5`
///   and for ungated NemoChonk experts.
/// - `int8` / `rtx:int8` / `sparks:int8` is refused wherever routed A8 is unsupported
///   (including all ungated NemoChonk experts and general FITQ pairs like `2.5+3.5`).
/// - `core:int8` is refused because NemoChonk has no dense INT8 core path.
/// - `exact` is always `Policy::Exact`.
pub fn check_exl3_prefill(
    request: fitq_prefill::Request,
    routed: &RoutedBackend,
) -> anyhow::Result<fitq_prefill::Policy> {
    check_fitq2_prefill(request, routed, None)
}

/// Resolve and validate `EXL3_PREFILL` for native FITQ 2.0 NemoChonk checkpoints (#31367),
/// enforcing the checks in this exact order:
/// 1. Three-state FITQ 2.0 `a8_block_size` contract (`A8Block::require_a8`): whenever any
///    part (`core` or `routed`) asks for `Int8`, `Default` (omitted) and `Block(128)` pass
///    the block-size check while `WholeToken` (`null`) and `Block(n != 128)` fail closed
///    immediately with `"A8 requires a8_block_size=128"`.
/// 2. Routed A16-only / ungated check (`routed_for_spark_tiers(..., is_gated = false, ...)`):
///    `auto` / `exact` resolve to `Policy::Exact` (A16), whereas routed `int8` fails closed
///    because NemoChonk's ungated clamped-ReLU^2 routed experts run A16 only.
/// 3. Dense-core check: explicit `core:int8` fails closed on every NemoChonk checkpoint
///    (plain, MC, and native FITQ 2.0 alike) because NemoChonk has no INT8 dense core.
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
        RoutedBackend::Exl3 { codebook, tiers, .. } => {
            request.routed_for_spark_tiers(Some(*codebook), tiers, false, false)?
        }
    };
    if matches!(
        request,
        fitq_prefill::Request::Parts {
            core: fitq_prefill::Mode::Int8,
            ..
        }
    ) {
        anyhow::bail!(
            "{}={request} needs an int8 dense core, and CuteAFD has none for nemochonk; \
             leave the core part at auto or set it to exact",
            fitq_prefill::KEY
        );
    }
    Ok(policy)
}

/// Validate explicit decode choices. Automatic parts stay unset (16 bits) until
/// `Fitq2Catalog::resolve_decode` checks active MTP tiers and installed programs.
/// - `core:int8` (`core:int8,rtx:exact`) is accepted for native FITQ 2.0 checkpoints on 1 or 2
///   RTX GPUs with or without Sparks, paired or slot routed packages, any routed tiers,
///   `decode_rows` in `1..=128` (striped in 64-row chunks above 64), and `a8_block_size` compatible
///   with 128 (`Default` or `Block(128)`).
/// - `rtx:int8` (`core:exact,rtx:int8`) is accepted for native FITQ 2.0 paired routed packages
///   on 1 or 2 RTX GPUs with or without Sparks (`decode_rows <= 128`, `a8_block_size` compatible with 128,
///   non-`fq5` paired trunk and active MTP tiers).
/// - `int8` (`core:int8,rtx:int8`) runs both stacked dense-core INT8 and paired routed INT8
///   under all routed INT8 preconditions with or without Sparks (`decode_rows <= 128`, paired trunk +
///   active MTP, non-`fq5` tiers, `a8_block_size` compatible with 128).
/// - Non-FITQ 2.0 checkpoints fail closed for any explicit INT8 selection.
#[allow(clippy::too_many_arguments)]
pub fn check_fitq2_decode(
    request: fitq_decode::Request,
    snapshot: &std::path::Path,
    routed: &RoutedBackend,
    is_native_fitq2: bool,
    is_slot_package: bool,
    mtp_tiers: Option<&[usize]>,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    decode_rows: usize,
    sparks: usize,
) -> anyhow::Result<fitq_decode::Decode> {
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    let is_slot_tiers = |tiers: &[usize]| {
        tiers.len() > 2 || SlotClass::ALL.iter().any(|class| class.menu() == tiers)
    };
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
        let routed_slot = matches!(routed, RoutedBackend::Exl3 { tiers, .. } if is_slot_tiers(tiers));
        let mtp_slot = mtp_tiers.is_some_and(is_slot_tiers);
        anyhow::ensure!(
            !is_slot_package && !routed_slot && !mtp_slot,
            fitq_decode::NoInt8(
                "NemoChonk has no slot-package INT8 decode for the trunk or active MTP drafter".into()
            )
        );
        if let RoutedBackend::Exl3 { tiers, .. } = routed {
            decode.check_tiers(tiers)?;
        }
        if let Some(draft_tiers) = mtp_tiers {
            decode.check_tiers(draft_tiers)?;
        }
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
        if let RoutedBackend::Exl3 { tiers, .. } = routed {
            programs.check_decode_tiers(tiers)?;
        }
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
    /// `EXL3_PREFILL` request (`auto`, `int8`, `exact`); `auto` picks Spark A16 for NemoChonk.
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
    /// True when `KV_TIER=spark|spark-ddr5` requires 4 KiB dma-buf exportable DSA KV/indexer
    /// backings (`DMABUF_AFFINE_OVERALLOC_BYTES` per backing, `other_bytes == 0`; `false` when `off|host-ddr5`).
    pub dmabuf_kv: bool,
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
    inventory: Option<&StillTowerInventory>,
    mode: MediaMode,
    replicas: usize,
    pinned_spark_ranks: Option<&[usize]>,
    budgets: &[p::Budget],
    media_cache_bytes: u64,
) -> Result<Option<StillEncoder>, Refusal> {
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
            let computed = workspace::trellis_scratch_bytes_for_decode(
                cfg,
                &inv.compact_core,
                gpu,
                gpus,
                usize::try_from(rows.max(s.decode_rows))
                    .map_err(|_| Refusal::Overflow("nemochonk trellis rows"))?,
                usize::try_from(s.decode_rows)
                    .map_err(|_| Refusal::Overflow("nemochonk trellis decode rows"))?,
                dense_a8_decode,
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
        let split_head = splits_head(cfg, gpus, inv.core_mode);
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
        let streams = live_streams(gpus, gpu, inv.sparks, s.host_prefix.is_some());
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

    if let Some((quota, chunk)) = s.host_prefix {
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
                workspace::mtp_exl3_workspace_parts_for_decode(
                    cfg,
                    tiers,
                    s.decode_rows,
                    s.fitq_decode.routed,
                )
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
                None => workspace::trellis_scratch_bytes_for_decode(
                    cfg,
                    &inv.compact_core,
                    head,
                    gpus,
                    usize::try_from(rows.max(s.decode_rows))
                        .map_err(|_| Refusal::Overflow("nemochonk MTP trellis rows"))?,
                    usize::try_from(s.decode_rows)
                        .map_err(|_| Refusal::Overflow("nemochonk MTP trellis decode rows"))?,
                    dense_a8_decode,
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
    let _ = check_fitq2_prefill(s.fitq_prefill, &inv.routed_backend, inv.a8_block).map_err(refusal)?;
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
    let spark_exl3_recipe = if inv.sparks > 0 {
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
                let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
                    &package,
                    cfg.moe.expert_hidden_dim,
                    inv.sparks,
                )
                .map_err(|err| invalid(format!("nemochonk Spark EXL3 recipe: {err}")))?;
                Some(recipe)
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

    for (option, &count) in counts.iter().enumerate() {
        let activation = Activation::choice(onboard, option);
        let remote = count < inv.routed.len();
        // Without Sparks every routed layer must live on RTX; with Sparks at least one stays remote.
        if remote != (inv.sparks > 0) {
            requires.push(p::Requires {
                when: p::Choice { variable: onboard, option },
                any_of: vec![],
            });
            continue;
        }
        if count > 0 {
            let expert_width = (cfg.moe.expert_hidden_dim / gpus) as u64;
            let rtx_ws = match s.rtx_expert_workspace {
                Some(ws) => ws,
                None if inv.routed_backend.is_exl3() => {
                    workspace::rtx_exl3_workspace_parts_for_backend_with_decode(
                        cfg,
                        expert_width,
                        rows.max(s.decode_rows),
                        &inv.routed_backend,
                        s.fitq_decode.routed,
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
                    packed.extend(if gpus == 1 { layer.whole } else { layer.halves });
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
            for rank in 0..inv.sparks {
                let ws = if let Some(recipe) = &spark_exl3_recipe {
                    if let Some(exact) = &s.spark_exl3_workspaces {
                        if exact.len() != inv.sparks {
                            return Err(invalid(format!(
                                "nemochonk exact Spark EXL3 workspaces count {} differs from {} Spark ranks",
                                exact.len(),
                                inv.sparks
                            )));
                        }
                        exact[rank]
                    } else {
                        let width = u32::try_from(
                            *recipe
                                .stored_widths
                                .get(rank)
                                .ok_or_else(|| invalid("nemochonk EXL3 Spark rank outside recipe"))?,
                        )
                        .map_err(|_| Refusal::Overflow("nemochonk EXL3 Spark width"))?;
                        workspace::spark_exl3_workspace(cfg, width, executions, &inv.routed_backend, s.fitq_decode.routed).map_err(refusal)?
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
                let mut packed = Packed::default();
                for layer in &inv.routed[count..] {
                    packed.extend(layer.spark[rank]);
                }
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
                cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { .. } => {
                    for rank in candidate.spark_ranks() {
                        let rank_u8 = u8::try_from(rank)
                            .map_err(|_| Refusal::Overflow("encoder Spark rank"))?;
                        blas.push(p::serving::BlasOwners {
                            name: format!("NemoChonk Pixtral vision {option}/worker{rank}"),
                            process: format!("nemochonk-media-worker-{rank}"),
                            thread: "shared/blas/media".into(),
                            location: Location {
                                device: Device::Spark(rank_u8),
                                domain: Domain::Managed,
                            },
                            gemm: true,
                            lt: false,
                            lifetime: Lifetime::RESIDENT,
                            activation: Activation::choice(variable, option),
                        });
                    }
                }
                cuteafd_loader_plan::plan::encoder::EncoderKind::SparkIdle { .. } => {}
            }
        }
    }
    let (rtx_blas, spark_blas): (Vec<_>, Vec<_>) = blas
        .into_iter()
        .partition(|owner| matches!(owner.location.device, Device::Coordinator(_)));
    components.extend(p::serving::blas_components(
        "sm_120",
        &rtx_blas,
        maximum,
        p::PhaseOrder::TARGET_THEN_DRAFT,
    )?);
    components.extend(p::serving::blas_components(
        "sm_121",
        &spark_blas,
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
    let mut packed = Packed::default();
    for layer in &inv.routed[..count] {
        packed.extend(if pair { layer.halves } else { layer.whole });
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
            .map(|_| {
                if pair || count == 0 {
                    ExpertRange {
                        first: 0,
                        layers: 0,
                        peak_bytes: 0,
                    }
                } else {
                    ExpertRange {
                        first: local[0],
                        layers: count,
                        peak_bytes: packed.bytes(),
                    }
                }
            })
            .collect(),
        residual: placement::residual_homes(&modes, &spec)
            .map_err(|e| invalid(format!("nemochonk hops: {e}")))?,
        hops: placement::plan_hops(&modes, &spec)
            .map_err(|e| invalid(format!("nemochonk hops: {e}")))?,
        tp2: (pair && count > 0).then(|| placement::Tp2Range {
            first: local[0],
            layers: count,
            peak_bytes: [packed.bytes(); 2],
        }),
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
            let mut packed = Packed::default();
            for layer in &inv.routed[onboard..] {
                packed.extend(layer.spark[rank]);
            }
            let io = working
                .rank_endpoints_io(rank, geom, &endpoints, rings)
                .map_err(|error| invalid(format!("NemoChonk Spark assignment I/O: {error:?}")))?;
            Ok((packed.bytes(), io))
        })
        .collect()
}

/// Spark endpoint on GPU 0 (`Fp8K32` latent ingress for MXFP4, `Bf16` for EXL3/FITQ).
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
    Ok(vec![PreparedSparkLink::endpoint(
        "nemochonk.spark",
        0,
        SparkEndpointOwners {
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
        },
        usize::try_from(s.prefill.waves)
            .map_err(|_| Refusal::Overflow("nemochonk transport waves"))?,
        true,
        true,
        SparkIntakeCandidates::Probed,
        s.replies.prefill(false),
        Lifetime::TARGET,
    )?])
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
    mut budgets: Vec<p::Budget>,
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
    let pool = placement::prepare_pool(facts)
        .map_err(|error| invalid(format!("nemochonk pool: {error}")))?;
    let maximum = (pool.maximum_tokens() / cache::PAGE_ROWS).max(1);
    let vision = build_still_encoder(
        inv.vision.as_ref(),
        s.vision,
        s.vision_replicas,
        s.vision_peer_ranks.as_deref(),
        &budgets,
        s.media_cache_bytes,
    )?;
    let mut contract = contract(cfg, inv, s, vision.as_ref(), maximum)?;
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
    let admitted_encoder = vision.as_ref().and_then(|v| v.admitted(&plan));
    // When Sparks serve and onboarding was chosen automatically, also probe onboard=0
    // for the informational `max_pool_tokens_no_onboard` field if Sparks hold all layers.
    let no_onboard = if inv.sparks > 0 && s.onboard == p::Pin::Auto {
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
        exl3_storage::{Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5},
        fitq2::A8Block,
    };

    /// Direct unit test of all three FITQ 2.0 `a8_block_size` states (`Default`/`Block(128)`,
    /// `WholeToken`, and `Block(n != 128)`) against both `A8Block::require_a8` and
    /// `check_fitq2_prefill`, proving exact diagnostic separation between the block-size gate
    /// and NemoChonk's downstream ungated-routed / no-int8-core refusals.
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
            tiers: vec![FITQ_Q3K2P5, FITQ_Q2K3P5],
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
                    req, std::path::Path::new("nemochonk"), &fitq2_routed, true, false, None, Some(a8), 64, 0,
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
        //    reaching NemoChonk's ungated routed / dense-core refusals.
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

        // 4. `Default` and `Block(128)` PASS `require_a8()` and reach NemoChonk's downstream
        //    refusals (ungated routed A16-only for routed int8; no int8 dense core for core:int8).
        for ok_a8 in [A8Block::Default, A8Block::Block(128)] {
            for req in [fitq_prefill::Request::Int8, req_routed_int8, req_both_int8] {
                let err = check_fitq2_prefill(req, &fitq2_routed, Some(ok_a8))
                    .expect_err(&format!("{ok_a8:?} {req} must fail on ungated routed A8"));
                let msg = err.to_string();
                assert!(
                    !msg.contains("a8_block_size=128"),
                    "{ok_a8:?} {req}: should pass require_a8, got: {msg}"
                );
                assert!(
                    msg.contains("ungated FITQ") && msg.contains("A16 only"),
                    "{ok_a8:?} {req}: expected ungated A16-only diagnostic, got: {msg}"
                );
            }
            let core_err = check_fitq2_prefill(req_core_int8, &fitq2_routed, Some(ok_a8))
                .expect_err(&format!("{ok_a8:?} core:int8 must fail on dense core"));
            let core_msg = core_err.to_string();
            assert!(
                !core_msg.contains("a8_block_size=128"),
                "{ok_a8:?} core:int8: should pass require_a8, got: {core_msg}"
            );
            assert!(
                core_msg.contains("needs an int8 dense core") && core_msg.contains("nemochonk"),
                "{ok_a8:?} core:int8: expected dense-core refusal, got: {core_msg}"
            );
        }

        // 5. Explicit `core:int8` is also refused on non-FITQ2 checkpoints (plain MXFP4 & MC).
        let mxfp4_core_err =
            check_exl3_prefill(req_core_int8, &RoutedBackend::Mxfp4).expect_err("core:int8");
        assert!(
            mxfp4_core_err.to_string().contains("needs an int8 dense core"),
            "unexpected non-FITQ2 core:int8 error: {mxfp4_core_err:#}"
        );
    }
}
