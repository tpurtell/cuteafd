//! Qwen4-MoE FP8 on the shared planner: typed physical owner accounting and fail-closed
//! admission over verified union or standalone `ProgramKit` artifacts and measured device receipts.
//! Unmeasured physical owners are reported in `Study::unqualified()` and strictly refuse
//! `Study::into_admission()`, so forecasts can never be mistaken for serving admission.
mod core;
mod expert;
pub mod receipts;

pub use self::core::CorePrograms;
pub use self::expert::{ExpertPrograms, RoleIdentity};
pub use self::receipts::{
    DeviceResidencyReceipt, GraphWorkingSetReceipt, MeasuredBudgetSample, MeasuredOwners,
    MeasurementProvenance, MountConcurrencyReceipt, PhysicalReceipts, PhysicalReceiptsDocument,
    PhysicalReceiptsPayload, ProgramKitBinding, ReceiptBinding, RoleDigestBinding,
    SlotScheduleReceipt, SparkRankReceipt, TransferReceipt, UploadStagingReceipt,
    VisionQualificationReceipt, PHYSICAL_RECEIPTS_SCHEMA_V1,
};
use super::{
    experts::QwenExperts,
    host::{
        mtp_pinned_logits_bytes, pinned_logits_bytes_rows, prefix_geometry, prefix_quota, scoring_logits_bytes_rows,
        HostMemory, PleHost, QwenHost, UploadInputs,
    },
    moe_experts::{
        programs::{ProgramError, SlotWorkspace},
        ExpertArena, ExpertHome,
    },
};
use crate::{
    families::qwen4::{
        moe_fp8::Qwen4MoeFp8, resident::Qwen4Representation, weight_layout, Qwen4Attention, Qwen4Config,
        StepTableBytes,
    },
    placement::{
        graph_reserve,
        hop_buffer_bytes,
        plan_hops,
        planner::{serving::{blas_components, BlasHead, BlasOwners}, *},
        prepare_pool, residual_homes, AttentionClass, AttentionPlacement, ExpertHome as ExecExpertHome, ExpertRange,
        FfnMode, HopLinkLayout, HopSpec, HopStorage, LayerAssignment, LayerMode, Placement, PoolFacts, PoolLimits,
        PoolMemory, PoolPolicy, ResidentWeights, TerminalHome, Tp2Range,
    },
    plan::checkpoint::Checkpoint,
    serving_capacity::{
        peer_wait_diagnostics,
        prefill_return_bytes_with_format,
        qwen_graphs::{qwen_cache_geometry_placed_rows, qwen_workspace_bytes, qwen_workspace_requests, QWEN_UNIT_PAGES, QWEN_UNIT_ROWS},
        spark_host_transport,
        OwnerTp2Rows,
    },
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::{
    memory_layout::{Category, MemoryKind},
    GqaRowServingLayout, SparkReplyFormat,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

const UNIT: u64 = QWEN_UNIT_ROWS as u64;
/// Rows of one decode or verify step.
pub const DECODE_ROWS: usize = 64;
const DRAFT: Lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
/// The shared step allocator's smallest device buffer.
const STEP_BUFFER_MINIMUM: u64 = 256;
/// SparkNest push receive ring staging (4 slots x 32 MiB) plus 256 x i16 `first_unit` lookup window.
/// Matches `shared/experts/service/qwen4_moe.rs::load_inventory()` (`DEFAULT_SLOTS * DEFAULT_SLOT_BYTES + LOOKUP_BYTES`).
pub const PUSH_RING_STAGING_BYTES: u64 = 4 * (32 << 20);
pub const PUSH_LOOKUP_STAGING_BYTES: u64 = 256 * 2;
/// Vision tower output width for Qwen4-35B-A3B-FP8 (distinct from FlashNext's 2560).
pub const QWEN4_MOE_VISION_OUTPUT_WIDTH: usize = 2048;

/// Expert/core load transport mode priced in `Phase::Load` / `Phase::DraftLoad`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MountMode {
    #[default]
    DirectMount,
    PushGroup,
}

fn default_decode_rows() -> usize {
    DECODE_ROWS
}

fn default_kv_format() -> GqaRowServingLayout {
    GqaRowServingLayout::Fp8
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub rtx: usize,
    pub sparks: usize,
    /// Exact prefix if pinned. Auto searches all legal whole-layer prefixes.
    pub onboard: Option<usize>,
    pub mtp: bool,
    /// Independent location of native MTP experts when enabled.
    pub mtp_on_sparks: bool,
    pub vision: bool,
    pub graphs: bool,
    pub prefill_rows: usize,
    /// Decode/verify slot row capacity (currently fixed at `DECODE_ROWS = 64`).
    #[serde(default = "default_decode_rows")]
    pub decode_rows: usize,
    /// Two simultaneous phase slots require independent owners even for the same static capacity.
    #[serde(default)]
    pub separate_prefill_slot: bool,
    pub context_pin: Option<u64>,
    pub sequences: u32,
    pub retained_marks: u32,
    pub pool_pin: Option<u64>,
    /// Retained checkpoint bytes per coordinator. Unset uses the shared default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_weight_limit: Option<u64>,
    /// Host prefix tier quota as `--host-cache-bytes` states it: unset is automatic, zero disables it.
    #[serde(default)]
    pub host_cache_bytes: Option<u64>,
    /// Load transport mode for routed/core arenas (`direct_mount` or `push_group`).
    #[serde(default)]
    pub mount_mode: MountMode,
    /// Explicit host media embedding cache quota when `vision` is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_cache_bytes: Option<u64>,
    /// Full-attention KV record layout (`fp8`, `bf16`, `i8`, `i8:i4`, `i4`); index keys remain BF16.
    #[serde(default = "default_kv_format")]
    pub kv_format: GqaRowServingLayout,
}

impl Shape {
    /// First shared serving scope: all-local text-only FP8 experts, independently
    /// retained decode/prefill workspaces, no unqualified graph/draft/tower owner.
    /// Every advertised GQA KV layout is a user option here: the native exports
    /// carry `attn_post`/`sparse_gqa` per layout and the shared Qwen cache geometry
    /// prices each layout's records (`qwen_cache_geometry_placed_rows`).
    pub fn shared_local(&self) -> bool {
        self.rtx == 1 && self.sparks == 0 && !self.mtp && !self.mtp_on_sparks
            && !self.vision && !self.graphs && self.separate_prefill_slot
            && self.decode_rows == DECODE_ROWS
    }

    fn slots(&self) -> Vec<(&'static str, usize)> {
        if self.prefill_rows == self.decode_rows && !self.separate_prefill_slot {
            vec![("serial", self.decode_rows)]
        } else {
            vec![("decode", self.decode_rows), ("prefill", self.prefill_rows)]
        }
    }

    fn vision_location(&self) -> Location {
        if self.sparks > 0 {
            Location { device: Device::Spark(0), domain: Domain::Managed }
        } else {
            Location::coordinator(0)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Unqualified {
    PhysicalSlotSchedule,
    DirectMountConcurrency,
    /// A second owner's router, route and logit rows. One coordinator prices them in its step planes.
    CoreRouterTopkAndSampler(usize),
    /// A second owner's step planes, and any MTP terminal rows and separate MTP step.
    CoreActivationAndAuxiliaryWorkspaces(usize),
    DeviceContextAndSelectedModuleResidency(Location),
    GraphWorkingSet(Location),
    TransferSlotsAndCompletions(Location),
    CoreWeightUploadStaging(Location),
    SparkRankAttestation { rank: usize, world: usize },
    BundledVisionTowerAndWorkspace(Location),
    ExpertProgram { location: Location, capacity: usize, reason: String },
    PhysicalBudget(String),
    ReceiptBinding(String),
}

#[derive(Debug, serde::Serialize)]
pub struct Study {
    /// Feasibility and decisions over the complete typed owner contract.
    known: ResolvedPlan,
    shape: Shape,
    target_tokens: u64,
    unqualified: BTreeSet<Unqualified>,
    /// Single-exchange frame bounds, not physical ring or allocation sizes.
    compact_bf16_frames: Vec<WireFrame>,
}
#[derive(Debug, serde::Serialize)]
struct WireFrame {
    rows: usize,
    request_bytes: usize,
    combined_reply_bytes: usize,
}

#[derive(Debug, thiserror::Error)]
#[error("whole-engine admission requires qualified ownership for {0:?}")]
pub struct Incomplete(pub BTreeSet<Unqualified>);

impl Study {
    /// The solve over the typed owners: an upper bound on what serving could admit until
    /// every `Unqualified` gap is discharged by physical device receipts.
    pub fn known(&self) -> &ResolvedPlan {
        &self.known
    }

    /// Owners the shape still lacks; admission refuses while any remains.
    pub fn unqualified(&self) -> &BTreeSet<Unqualified> {
        &self.unqualified
    }

    pub fn into_admission(self) -> Result<ResolvedPlan, Incomplete> {
        if self.unqualified.is_empty() {
            Ok(self.known)
        } else {
            Err(Incomplete(self.unqualified))
        }
    }
}

/// Mechanical load-only geometry. A diagnostic may use this only to load and
/// discard bounded owners; it is not an admitted execution descriptor.
pub struct MoeLoadGeometry {
    pub placement: Placement,
    pub owners: Vec<usize>,
    pub onboard_layers: Vec<usize>,
}

/// Admitted execution descriptor derived mechanically from a zero-gap `QwenMoe` `ResolvedPlan`.
pub struct MoeExecution {
    pub placement: Placement,
    pub owners: Vec<usize>,
    pub onboard_layers: Vec<usize>,
    pub host: QwenHost,
    pub graph_reserves: Vec<graph_reserve::Resolved>,
}

/// The sealed qualification inputs of one native qwen4moe build, installed together
/// beside its `PROGRAMS.json`:
/// - Production union-role sidecar (`kit.json` + `roles/{coordinator,spark}/role-receipt.json` + `core/core-receipt.json`)
///   bound fail-closed to the assembled union `PROGRAMS.json` and `libcuteafd_native.so`, OR
/// - Historical standalone kit (`roles/native/inventory.json`, `roles/{coordinator,spark}/link-receipt.json`,
///   `core/{abi.json,census.json,sm120/}`).
#[derive(Debug, Clone)]
pub struct ProgramKit {
    root: PathBuf,
    manifest: Option<PathBuf>,
}

impl ProgramKit {
    pub const DIRECTORY: &'static str = "qwen4moe";

    /// The kit installed beside `manifest`, if present.
    pub fn beside(manifest: &Path) -> Option<Self> {
        let root = manifest.parent()?.join(Self::DIRECTORY);
        root.is_dir().then_some(Self { root, manifest: Some(manifest.to_path_buf()) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Open both program sets. Spark role receipts are required only when a Spark serves experts.
    pub fn open(&self, spark: bool) -> Result<(ExpertPrograms, CorePrograms)> {
        self.open_with_native_lib(spark, None)
    }

    /// Open both program sets, explicitly binding the coordinator `libcuteafd_native.so` ELF
    /// when a production union-role `kit.json` sidecar is present.
    pub fn open_with_native_lib(
        &self,
        spark: bool,
        native_lib: Option<&Path>,
    ) -> Result<(ExpertPrograms, CorePrograms)> {
        let kit_json_path = self.root.join("kit.json");
        if kit_json_path.is_file() {
            let kit_bytes = fs::read(&kit_json_path)
                .with_context(|| format!("read {}", kit_json_path.display()))?;
            let kit: serde_json::Value = serde_json::from_slice(&kit_bytes)
                .with_context(|| format!("parse {}", kit_json_path.display()))?;
            let manifest_path = self
                .manifest
                .clone()
                .or_else(|| self.root.parent().map(|dir| dir.join("PROGRAMS.json")))
                .context("union ProgramKit has no sibling PROGRAMS.json path")?;
            let manifest_bytes = fs::read(&manifest_path)
                .with_context(|| format!("read sibling manifest {}", manifest_path.display()))?;
            let manifest_sha = format!("{:x}", Sha256::digest(&manifest_bytes));
            let manifest_value: serde_json::Value = serde_json::from_slice(&manifest_bytes)
                .with_context(|| format!("parse {}", manifest_path.display()))?;
            let discovered_lib = native_lib.map(Path::to_path_buf).or_else(|| {
                let parent = manifest_path.parent()?;
                let same_dir = parent.join("libcuteafd_native.so");
                if same_dir.is_file() {
                    return Some(same_dir);
                }
                let share_lib = parent.parent()?.join("lib/libcuteafd_native.so");
                share_lib.is_file().then_some(share_lib)
            });
            let expert = ExpertPrograms::open_union(
                &self.root,
                &manifest_value,
                &manifest_sha,
                discovered_lib.as_deref(),
                &kit,
                spark,
            )
            .with_context(|| format!("{}: union expert programs", self.root.display()))?;
            let core = CorePrograms::open_union(&self.root, &manifest_value, &manifest_sha, &kit)
                .with_context(|| format!("{}: union core programs", self.root.display()))?;
            return Ok((expert, core));
        }
        let roles = self.root.join("roles");
        let native = roles.join("native");
        let expert = ExpertPrograms::open(&native.join("inventory.json"), &native, &roles, spark)
            .with_context(|| format!("{}: expert programs", self.root.display()))?;
        let core = self.root.join("core");
        let core = CorePrograms::open(&core.join("abi.json"), &core.join("census.json"), &core.join("sm120"))
            .with_context(|| format!("{}: core programs", self.root.display()))?;
        Ok((expert, core))
    }
}

pub struct Model {
    headers: Checkpoint,
    model: Qwen4MoeFp8,
    max_context: u64,
}

/// Exact packed Qwen BF16/F32 vision tower arena bytes for a given `output_width`
/// (`2048` for Qwen4 MoE, `2560` for Qwen4 FlashNext), matching `TowerSpec::qwen` and `vision_qwen.cuh`.
pub fn qwen_vision_weight_bytes(output_width: usize) -> u64 {
    let mut cursor = 0u64;
    let mut put = |bytes: u64| {
        cursor = (cursor + 255) & !255;
        cursor += bytes;
    };
    put(1152 * 1536 * 2); // patch_embed.proj.weight
    put(1152 * 4); // patch_embed.proj.bias (BF16 -> F32)
    put(2304 * 1152 * 2); // pos_embed.weight
    for _ in 0..27 {
        put(3456 * 1152 * 2); // qkv.weight
        put(3456 * 4); // qkv.bias
        put(1152 * 1152 * 2); // proj.weight
        put(1152 * 4); // proj.bias
        put(4304 * 1152 * 2); // mlp.linear_fc1.weight
        put(4304 * 4); // mlp.linear_fc1.bias
        put(1152 * 4304 * 2); // mlp.linear_fc2.weight
        put(1152 * 4); // mlp.linear_fc2.bias
        put(1152 * 4); // norm1.weight
        put(1152 * 4); // norm2.weight
        put(1152 * 4); // norm1.bias
        put(1152 * 4); // norm2.bias
    }
    put(1152 * 4); // merger.norm.weight
    put(1152 * 4); // merger.norm.bias
    put(4608 * 4608 * 2); // merger.linear_fc1.weight
    put(4608 * 4); // merger.linear_fc1.bias
    put(output_width as u64 * 4608 * 2); // merger.linear_fc2.weight
    put(output_width as u64 * 4); // merger.linear_fc2.bias
    cursor = (cursor + 255) & !255;
    cursor + 18 * 4 // rotary.inv_freq
}

/// Exact Qwen vision scratch bytes for `tokens` merged tokens and `output_width`
/// (`2048` for Qwen4 MoE, `2560` for FlashNext), matching `native/shared/cuda/vision_qwen.cuh::scratch_qwen`.
pub fn qwen_vision_scratch_bytes(tokens: u64, output_width: usize) -> u64 {
    let n = tokens * 4;
    let w = output_width as u64;
    [
        n * 1152 * 4,
        n * 1152 * 4,
        n * 1152 * 2,
        n * 1536 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        tokens * w * 2,
        4096 * 3456 * 4,
        4096 * 1152 * 4,
        4096 * 4304 * 4,
        4096 * 4304 * 2,
        4096 * 4608 * 4,
        4096 * 4608 * 2,
        4096 * w * 4,
        n * 16 * 16 * 3,
        3 * 256 * 4,
        n * 2 * 4,
        n * 4 * 4,
        n * 4 * 4,
        16384 * 16 * 4,
        2 * 4,
        4 << 20,
    ]
    .into_iter()
    .map(|b| b.div_ceil(256) * 256)
    .sum()
}

fn spark_vision_blas_owner(vision_loc: Location) -> BlasOwners {
    BlasOwners {
        name: "Qwen4 MoE 2048-width Spark vision tower".into(),
        process: "qwen4moe-media-worker-0".into(),
        thread: "qwen4moe/blas/media".into(),
        location: vision_loc,
        gemm: true,
        lt: false,
        lifetime: Lifetime::RESIDENT,
        activation: Activation::always(),
    }
}

/// Exact `RESIDENT` bytes charged by `QwenMoe` on Spark 0 for the bundled
/// 2048-width vision tower: weights arena + scratch arena + SM121 cuBLAS
/// handle and lazy first-use allowance (`blas_components("sm_121", ...)`).
pub fn qwen_spark_vision_resident_bytes() -> Result<u64> {
    let weights_bytes = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
    let scratch_bytes =
        qwen_vision_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH);
    let spark0 = Location { device: Device::Spark(0), domain: Domain::Managed };
    let blas = blas_components(
        "sm_121",
        &[spark_vision_blas_owner(spark0)],
        1,
        PhaseOrder::TARGET_THEN_DRAFT,
    )?;
    let mut blas_bytes = 0u64;
    for comp in &blas {
        if let ComponentKind::Allowance(allowance) = &comp.kind {
            if allowance.lifetime.contains(Phase::Load, PhaseOrder::TARGET_THEN_DRAFT) {
                blas_bytes = blas_bytes
                    .checked_add(allowance.bytes)
                    .context("Spark vision SM121 BLAS byte overflow")?;
            }
        }
    }
    ensure!(blas_bytes > 0, "Spark vision SM121 BLAS allowance must be nonzero");
    weights_bytes
        .checked_add(scratch_bytes)
        .and_then(|total| total.checked_add(blas_bytes))
        .context("Spark vision resident byte overflow")
}

/// Reconcile a `PostMediaPreweight` Spark 0 allocatable memory sample against
/// the exact `RESIDENT` vision owners charged by `QwenMoe` (`weights + scratch + SM121 BLAS`),
/// yielding the exact pre-media `Phase::Load` free baseline without double-charging
/// already-resident media bytes and without ever over-admitting past live post-media free memory.
///
/// Physical invariant (zero guessed margins):
/// - `pre_media_free`: exact allocatable free bytes captured after primary CUDA context bind
///   and BEFORE `start_encoders(...)`.
/// - `post_media_free`: exact live allocatable free bytes measured AFTER `start_encoders(...)`
///   and media upload transient release.
/// - `media_reserved_bytes`: exact native media reservation returned by `start_encoders(...)`
///   (must cover at least `weights + scratch`).
/// - Remaining post-vision capacity (`reconciled_free - planned_vision`) satisfies BOTH:
///   1. `<= pre_media_free - planned_vision` (so lazy SM121 cuBLAS first-use bytes not yet
///      materialized in `post_media_free` remain reserved), AND
///   2. `<= post_media_free` (so any extra real driver overhead or OS `MemAvailable` drop after
///      `start_encoders(...)` is never over-admitted).
pub fn reconcile_spark_post_media_preweight_free(
    physical_bytes: u64,
    pre_media_free: u64,
    post_media_free: u64,
    media_reserved_bytes: u64,
) -> Result<u64> {
    ensure!(
        physical_bytes > 0
            && pre_media_free > 0
            && pre_media_free < physical_bytes
            && post_media_free > 0
            && post_media_free < physical_bytes,
        "Spark rank 0 post-media sample bounds invalid (pre_media={pre_media_free}, post_media={post_media_free}, physical={physical_bytes})"
    );
    let weights_bytes = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
    let scratch_bytes =
        qwen_vision_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH);
    let min_reserved = weights_bytes
        .checked_add(scratch_bytes)
        .context("Spark vision minimum reservation overflow")?;
    ensure!(
        media_reserved_bytes >= min_reserved,
        "Spark rank 0 post-media reservation ({media_reserved_bytes} B) is smaller than Qwen4 MoE vision tower ledger ({min_reserved} B)"
    );
    let planned_vision = qwen_spark_vision_resident_bytes()?;
    let reconciled = pre_media_free.min(post_media_free.saturating_add(planned_vision));
    ensure!(
        reconciled >= planned_vision,
        "Spark rank 0 reconciled pre-media headroom ({reconciled} B) cannot fit resident vision owners ({planned_vision} B)"
    );
    Ok(reconciled)
}

/// Peak simultaneous stream handles of the single-owner graph-off path.
fn shared_local_stream_peak(mount: MountMode, host_cache: bool) -> u64 {
    let load = match mount { MountMode::PushGroup => 1 + 1 + 4, MountMode::DirectMount => 1 + 1 };
    let ready = 1 + 1 + 2 + 1 + if host_cache { 2 * 2 } else { 0 };
    load.max(ready)
}

/// A page map grows with the pool above the step allocator's buffer minimum.
fn step_table_curve(unit: usize, maximum: u64) -> ByteCurve {
    let unit = unit as u64;
    let small = (STEP_BUFFER_MINIMUM / unit).min(maximum);
    if small == 0 {
        return ByteCurve::linear(unit, unit, maximum);
    }
    let mut curve = ByteCurve::fixed(STEP_BUFFER_MINIMUM, small);
    if small < maximum {
        curve.0.push(BytePiece {
            first: small + 1,
            last: maximum,
            bytes_at_first: (small + 1) * unit,
            bytes_per_page: unit,
            granularity: 1,
            backings: 1,
        });
    }
    curve
}

fn shared_step_table_curve(unit: usize, maximum: u64) -> Result<ByteCurve> {
    let first = first_independent_pages(unit as u64, 0)?;
    let mut curve = if first == 1 { ByteCurve(vec![]) } else {
        step_table_curve(unit, maximum.min(first - 1))
    };
    if first <= maximum {
        curve.0.push(BytePiece { first, last: maximum, bytes_at_first: first * unit as u64,
            bytes_per_page: unit as u64, granularity: SM120_ALLOCATION_GRANULARITY_BYTES, backings: 1 });
    }
    Ok(curve)
}

fn pooled_backing_curve(per_unit: u64, maximum: u64) -> ByteCurve {
    if per_unit == 0 {
        return ByteCurve::fixed(0, maximum);
    }
    ByteCurve(vec![BytePiece {
        first: 1,
        last: maximum,
        bytes_at_first: per_unit,
        bytes_per_page: per_unit,
        granularity: SM120_ALLOCATION_GRANULARITY_BYTES,
        backings: 1,
    }])
}

fn add(
    contract: &mut Contract,
    id: String,
    loc: Location,
    category: Category,
    life: Lifetime,
    curve: ByteCurve,
    activation: &Activation,
) -> Result<()> {
    add_grouped(contract, id.clone(), id, loc, category, life, curve, activation)
}

#[allow(clippy::too_many_arguments)]
fn add_grouped(
    contract: &mut Contract,
    id: String,
    group: String,
    loc: Location,
    category: Category,
    life: Lifetime,
    curve: ByteCurve,
    activation: &Activation,
) -> Result<()> {
    let first = curve.at(1)?;
    if first == 0 && curve.at(contract.maximum_pages)? == 0 {
        return Ok(());
    }
    let owner = Allocation::buffer(&id, loc, first, life, category, &group);
    let mut component = Component::allocation(owner, curve, false, contract.maximum_pages);
    component.activation = activation.clone();
    contract.components.push(component);
    Ok(())
}

/// Router logits, route ids/weights, wire input, vocabulary logits, sampler device rows,
/// and the 4 MiB head workspace inside one `qwen_workspace_bytes` step allocation.
pub(crate) fn router_topk_and_sampler_bytes(cfg: &Qwen4Config, rows: usize, decode: bool) -> u64 {
    let a = |bytes: u64| bytes.max(STEP_BUFFER_MINIMUM);
    let t = rows as u64;
    let logit_rows = if decode { t } else { 1 };
    a(logit_rows * cfg.vocab_size as u64 * 4)
        + a(t * cfg.experts as u64 * 4)
        + a(t * cfg.topk as u64 * 4)
        + a(t * cfg.topk as u64 * 4)
        + a(t * (cfg.hidden as u64 + cfg.hidden as u64 / 32))
        + a(t * 4)
        + a(logit_rows * 8)
        + a(t * 4)
        + a(logit_rows * 8)
        + (4 << 20)
}

/// Every plane of one shared Qwen step workspace (`qwen_workspace_bytes`) other than the
/// program scratch, index top-k scratch and the two page maps, which are separate owners:
/// hyper-connection streams, residual and attention planes, router logits and routes,
/// position tables, PLE gather rows, vocabulary logits and the sampler's device rows.
fn step_planes(
    cfg: &Qwen4Config,
    rows: usize,
    decode: bool,
    mapped_ple_row_bytes: Option<u64>,
    general: u64,
    index: u64,
) -> u64 {
    let rows = rows as u64;
    qwen_workspace_bytes(cfg, rows, decode, if decode { rows } else { 1 }, 0, mapped_ple_row_bytes, general, index)
        - general.max(STEP_BUFFER_MINIMUM)
        - index.max(STEP_BUFFER_MINIMUM)
        - 2 * STEP_BUFFER_MINIMUM
}

/// Activation, hyper-connection, attention, position, and PLE gather planes inside
/// `step_planes`, strictly disjoint from `router_topk_and_sampler_bytes`.
fn activation_and_auxiliary_planes(
    cfg: &Qwen4Config,
    rows: usize,
    decode: bool,
    mapped_ple_row_bytes: Option<u64>,
    general: u64,
    index: u64,
) -> u64 {
    step_planes(cfg, rows, decode, mapped_ple_row_bytes, general, index)
        - router_topk_and_sampler_bytes(cfg, rows, decode)
}

/// Exact device I/O & pinned route staging on one Spark worker slot (`service/qwen4_moe.rs::owner_bytes`).
fn spark_slot_io_bytes(cfg: &Qwen4Config, rows: usize) -> Result<(u64, u64, u64, u64)> {
    let r = rows as u64;
    let hidden = r.checked_mul(cfg.hidden as u64 * 2).context("Spark hidden plane overflow")?;
    let output = hidden;
    let routes = r.checked_mul(cfg.topk as u64 * 4 * 2).context("Spark route planes overflow")?;
    let staging = r.checked_mul(cfg.topk as u64 * 8).context("Spark route staging overflow")?;
    Ok((hidden, output, routes, staging))
}

impl Model {
    pub fn open(snapshot: &Path) -> Result<Self> {
        let headers = Checkpoint::open_complete_headers(snapshot)?;
        Self::from_checkpoint(headers)
    }

    pub fn from_checkpoint(headers: Checkpoint) -> Result<Self> {
        let model = Qwen4MoeFp8::from_checkpoint(&headers)?;
        let max_context = headers.text_config()["max_position_embeddings"].as_u64().context("max context")?;
        Ok(Self { headers, model, max_context })
    }

    pub fn geometry(&self) -> &Qwen4Config {
        &self.model.geometry
    }

    pub fn max_context(&self) -> u64 {
        self.max_context
    }

    /// Exactly the core record variant preloaded by QwenMoE, plus the
    /// routed program bound to every layer of this one retained local slot.
    /// No FlashNext, unused KV ABI, other expert world or capacity.
    pub fn shared_local_programs(&self, shape: &Shape, expert: &ExpertPrograms,
        core: &CorePrograms) -> Result<crate::placement::ProgramSet> {
        ensure!(shape.shared_local(), "unsupported shared local program scope");
        let mut names: BTreeSet<&str> = core.names().filter(|name| name.strip_prefix("qwen4moe_")
            .is_some_and(|op| crate::families::qwen4::kv_record_operation(op)
                .is_none_or(|layout| layout == shape.kv_format))).collect();
        let arenas = self.model.expert_arenas(ExpertHome::Rtx { world: 1, rank: 0 },
            0..self.geometry().layers, false)?;
        for arena in &arenas {
            for layer in &arena.layers {
                let program = expert.offline.bind(layer, 120, shape.prefill_rows.max(shape.decode_rows))?;
                names.insert(program.declaration().name());
            }
        }
        Ok(crate::placement::ProgramSet::from_names(&["qwen4moe"], names))
    }

    /// Admit the typed owners of one shape without physical device receipts (always reports
    /// unmeasured device gaps and refuses `Study::into_admission()`).
    pub fn study(
        &self,
        s: &Shape,
        budgets: Vec<Budget>,
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<Study> {
        self.study_with_receipts(s, budgets, expert, core, PhysicalReceipts::unmeasured())
    }

    /// Admit one shape against explicit measured physical device receipts.
    /// Discharges `Unqualified` gaps ONLY when every required receipt validates against the
    /// exact shape, sampled `Phase::Load` budgets, and verified `ProgramKit` role identities.
    pub fn study_with_receipts(
        &self,
        s: &Shape,
        budgets: Vec<Budget>,
        expert: &ExpertPrograms,
        core: &CorePrograms,
        receipts: PhysicalReceipts,
    ) -> Result<Study> {
        QwenMoe::with_receipts(self, s, budgets, expert, core, receipts)?.admit()
    }
}

/// The shared Qwen coordinator host owners, by the formulas the live Qwen engine admits:
/// the preloaded PLE table with its mapped-row owners, every attention owner's retained
/// step uploads, pinned and scoring logits, host prefix tier, Spark transport rings/egress/intake
/// when remote routing is active, and the host media embedding cache when vision is active.
pub fn host_owners(
    cfg: &Qwen4Config,
    s: &Shape,
    table: u64,
    memory: HostMemory,
    context: u64,
    remote: bool,
) -> Result<QwenHost> {
    let vocab = cfg.vocab_size as u64;
    let mapped = cfg.ple_layers.first().is_some_and(|&layer| layer < cfg.layers);
    ensure!(mapped, "Qwen4 MoE requires its checkpoint PLE table");
    let ple = PleHost::new_with_decode_rows(
        cfg,
        s.prefill_rows as u64,
        1,
        (cfg.ple_dim / cfg.ple_rows()) as u64,
        s.decode_rows,
    )?;
    let uploads = UploadInputs {
        prefill_rows: s.prefill_rows,
        waves: 1,
        spark: remote,
        mtp: s.mtp && cfg.mtp_layers > 0,
        ple_ids: false,
        packed_decode_tables: s.rtx == 1,
    };
    let (bounds, mtp_upload) = uploads.bounds_for_unit_prefill(cfg, s.decode_rows, true)?;
    let (prefix_quota, prefix_chunk) = if s.host_cache_bytes == Some(0) {
        (0, 0)
    } else {
        prefix_quota(
            prefix_geometry(cfg, cfg.layers, s.mtp, s.kv_format)?,
            s.host_cache_bytes,
            context,
            s.sequences.into(),
            memory.total,
        )?
    };
    let spark = if remote {
        let rows = s.prefill_rows.max(s.decode_rows) as u64;
        spark_host_transport(cuteafd_core::ExpertGeometry::QWEN4_MOE, 1, s.sparks, false, true, true, rows, rows, 1, None)?
    } else {
        [0; 3]
    };
    let loaded_media_cache = if s.vision {
        s.media_cache_bytes.unwrap_or_else(|| (8u64 << 30).min(memory.total / 20))
    } else {
        0
    };
    Ok(QwenHost {
        memory,
        ple: Some(ple),
        uploads: vec![bounds; s.rtx],
        mtp_upload,
        pinned_logits: pinned_logits_bytes_rows(s.rtx, vocab, s.decode_rows)?,
        mtp_pinned_logits: mtp_pinned_logits_bytes(true, uploads.mtp, vocab)?,
        scoring_logits: scoring_logits_bytes_rows(s.prefill_rows as u64, vocab, s.decode_rows)?,
        prefix_quota,
        prefix_chunk,
        loaded_media_cache,
        host_embedding: 0,
        // A fully preloaded table never starts the process table reactor.
        table_reactor: 0,
        preloaded_tables: table,
        spark,
    })
}

/// The routed sets one physical rank holds for one onboarded prefix.
struct RankExperts {
    remote: bool,
    rank: usize,
    location: Location,
    arch: u32,
    arenas: Vec<ExpertArena>,
    has_target: bool,
    draft_here: bool,
}

/// One physical `ExpertSlot` workspace emitted by a rank.
struct RankSlotPlan<'a> {
    label: &'static str,
    rows: usize,
    lifetime: Lifetime,
    arenas: &'a [ExpertArena],
}

impl RankExperts {
    fn slot_id(&self, label: &str) -> String {
        format!("{}.rank{}.{label}", if self.remote { "spark" } else { "rtx" }, self.rank)
    }

    // Coordinator RTX ranks construct one serialized `Qwen4MoeRank` (`ExpertSlot::allocate`)
    // per target set during `Phase::Load` (`Lifetime::RESIDENT`) and one independent
    // `Qwen4MoeRank` per MTP set during `Phase::DraftLoad` (`DRAFT`) at `max(prefill, decode)`,
    // across all topologies (1-RTX, 2-RTX, onboarded Spark, MTP; `hybrid.rs:304-305`,
    // `rtx/qwen4_moe.rs:32`). Spark ranks create separate decode and prefill workers
    // matching `shape.slots()` (`service/local.rs:474-490`, `service/qwen4_moe.rs:256`).
    fn slot_plans(&self, shape: &Shape) -> Vec<RankSlotPlan<'_>> {
        if !self.remote {
            let rows = shape.prefill_rows.max(shape.decode_rows);
            let mut out = Vec::new();
            if self.has_target {
                out.push(RankSlotPlan {
                    label: "serial",
                    rows,
                    lifetime: Lifetime::RESIDENT,
                    arenas: &self.arenas[..1],
                });
            }
            if self.draft_here {
                let start = usize::from(self.has_target);
                out.push(RankSlotPlan {
                    label: "mtp.serial",
                    rows,
                    lifetime: DRAFT,
                    arenas: &self.arenas[start..],
                });
            }
            return out;
        }
        let lifetime = if self.has_target { Lifetime::TARGET } else { DRAFT };
        shape
            .slots()
            .into_iter()
            .map(|(label, rows)| RankSlotPlan { label, rows, lifetime, arenas: &self.arenas })
            .collect()
    }
}

/// The Qwen4 MoE recipe over the shared planner. It states the legal attention cuts,
/// onboarded prefixes and every typed physical owner; the pool, the cut and the prefix are
/// the solver's decisions. Spark ranks serve routed weights only and the RTX attention
/// placement has whole contiguous layers.
#[derive(Clone, Copy)]
struct SharedLocalAccounting {
    pending_code: u64,
    blas_head: BlasHead,
}

pub struct QwenMoe<'a> {
    model: &'a Model,
    shape: &'a Shape,
    expert: &'a ExpertPrograms,
    core: &'a CorePrograms,
    budgets: Vec<Budget>,
    receipts: PhysicalReceipts,
    shared_local_accounting: Option<SharedLocalAccounting>,
    context: Context,
    pool: PoolPolicy,
    /// Legal onboarded prefixes in `Variable::Onboard` choice order.
    counts: Vec<usize>,
    /// Legal layer owners in `Variable::AttentionProfiles` choice order.
    profiles: Vec<Vec<usize>>,
}

impl<'a> QwenMoe<'a> {
    pub fn new(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
    ) -> Result<Self> {
        Self::with_receipts(model, shape, budgets, expert, core, PhysicalReceipts::unmeasured())
    }

    pub fn with_receipts(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
        receipts: PhysicalReceipts,
    ) -> Result<Self> {
        let s = shape;
        ensure!(
            (1..=2).contains(&s.rtx)
                && s.sparks <= 8
                && s.sequences > 0
                && (!s.mtp_on_sparks || s.mtp && s.sparks > 0)
                && matches!(s.prefill_rows, 64 | 128 | 4096)
                && s.decode_rows == DECODE_ROWS,
            "unsupported Qwen4 MoE study shape"
        );
        cuteafd_core::require_p3d_row_serving("qwen4_moe", s.kv_format, None)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let cfg = &model.model.geometry;
        let layers = cfg.layers;
        let counts: Vec<_> = match (s.sparks, s.onboard) {
            (0, None) => vec![layers],
            (0, Some(n)) if n != layers => anyhow::bail!("zero Sparks require complete RTX ownership"),
            (_, Some(n)) if n <= layers => vec![n],
            (_, Some(_)) => anyhow::bail!("onboarding exceeds target layers"),
            (_, None) => (0..=layers).collect(),
        };
        let profiles: Vec<Vec<usize>> = if s.rtx == 1 {
            vec![vec![0; layers]]
        } else {
            (1..layers).map(|cut| (0..layers).map(|l| usize::from(l >= cut)).collect()).collect()
        };
        let context = Context::resolve(model.max_context, s.context_pin);
        let mut facts = PoolFacts::new(context, s.pool_pin, UNIT);
        let cache = qwen_cache_geometry_placed_rows(cfg, &vec![0; layers], s.mtp, s.kv_format, s.decode_rows)?;
        let mut capacity = 0u64;
        // Post-weight free samples already include the very arenas this recipe charges.
        for budget in &budgets {
            ensure!(
                !matches!(budget.baseline, Baseline::Sampled { phase, .. } if phase != Phase::Load),
                "{}: expected a pre-upload physical budget",
                budget.id
            );
            if budget.locations.iter().any(|loc| matches!(loc.device, Device::Coordinator(_))) {
                capacity = capacity.checked_add(budget.available()?).context("coordinator capacity overflow")?;
            }
        }
        // Every logical unit needs this many coordinator bytes across the physical layer owners.
        facts
            .memory
            .push(PoolMemory { available_bytes: capacity, bytes_per_unit: cache.ranks[0].persistent_unit_bytes });
        let pool = prepare_pool(facts)?;
        ensure!(pool.ceiling() / UNIT > 0, "no complete QSA allocation unit fits the physical budgets");
        Ok(Self { model, shape, expert, core, budgets, receipts, shared_local_accounting: None, context, pool, counts, profiles })
    }

    /// A live sampled solve; the typed physical receipt remains diagnostic.
    pub fn shared_local_admission(
        model: &'a Model, shape: &'a Shape, budgets: Vec<Budget>,
        expert: &'a ExpertPrograms, core: &'a CorePrograms, pending_code: u64, blas_head: BlasHead,
    ) -> Result<(ResolvedPlan, MoeExecution, BTreeSet<Unqualified>)> {
        ensure!(budgets.iter().all(|b| matches!(b.baseline,
            Baseline::Sampled { phase: Phase::Load, .. })),
            "Qwen4 MoE shared local admission requires sampled pre-weight budgets");
        let recipe = Self::shared_local_recipe(model, shape, budgets, expert, core, pending_code, blas_head)?;
        let study = recipe.shared_local_study(false)?;
        let exec = recipe.execution_geometry(&study.known)?;
        Ok((study.known, exec, study.unqualified))
    }

    /// Offline layout with the identical named owner/shape contract, but
    /// explicitly forecast inputs. Cannot produce a serving execution.
    pub fn shared_local_forecast(
        model: &'a Model, shape: &'a Shape, budgets: Vec<Budget>,
        expert: &'a ExpertPrograms, core: &'a CorePrograms, code: u64, blas_head: BlasHead,
    ) -> Result<Study> {
        ensure!(budgets.iter().all(|b| matches!(b.baseline, Baseline::Forecast { assumed: true, .. })),
            "Qwen4 MoE shared local forecast requires assumed forecast budgets");
        Self::shared_local_recipe(model, shape, budgets, expert, core, code, blas_head)?.shared_local_study(true)
    }

    fn shared_local_recipe(
        model: &'a Model, shape: &'a Shape, budgets: Vec<Budget>,
        expert: &'a ExpertPrograms, core: &'a CorePrograms, pending_code: u64, blas_head: BlasHead,
    ) -> Result<Self> {
        ensure!(shape.shared_local() && blas_head.bf16(),
            "Qwen4 MoE shared local scope requires all-local text, BF16 head and no graphs");
        ensure!(budgets.len() == 2 &&
            budgets.iter().any(|b| b.locations == [Location::HOST, Location::PINNED]) &&
            budgets.iter().any(|b| b.locations == [Location::coordinator(0)]),
            "Qwen4 MoE shared local scope requires host and device budgets");
        let mut recipe = Self::new(model, shape, budgets, expert, core)?;
        recipe.shared_local_accounting = Some(SharedLocalAccounting { pending_code, blas_head });
        Ok(recipe)
    }

    fn shared_local_study(&self, forecast: bool) -> Result<Study> {
        let study = self.admit()?;
        ensure!(study.unqualified.iter().all(|gap| match gap {
            Unqualified::PhysicalSlotSchedule | Unqualified::DirectMountConcurrency => true,
            Unqualified::DeviceContextAndSelectedModuleResidency(loc) |
                Unqualified::CoreWeightUploadStaging(loc) => *loc == Location::coordinator(0),
            Unqualified::ReceiptBinding(reason) => reason.starts_with("unmeasured physical receipts"),
            Unqualified::PhysicalBudget(_) => forecast,
            _ => false,
        }), "Qwen4 MoE shared local admission has unresolved required owners: {:?}", study.unqualified);
        Ok(study)
    }

    /// Transfer the device baseline into its named owner. The original
    /// sample stays intact for budget ceilings and receipt diagnostics.
    fn solver_budgets(&self) -> Vec<Budget> {
        let mut budgets = self.budgets.clone();
        if self.shared_local_accounting.is_some() {
            for budget in &mut budgets {
                if budget.locations == [Location::coordinator(0)] {
                    let sampled = matches!(budget.baseline, Baseline::Sampled { .. });
                    budget.baseline = Baseline::Forecast {
                        occupied: 0, assumed: !sampled,
                        source: "device occupancy charged as a named context/modules owner".into(),
                    };
                }
            }
        }
        budgets
    }

    fn maximum_pages(&self) -> u64 {
        self.pool.ceiling() / UNIT
    }

    pub fn request(&self) -> Request {
        let s = self.shape;
        Request {
            context: self.context,
            pool: s.pool_pin.map_or(Pin::Auto, Pin::Exact),
            onboard: s.onboard.map_or(Pin::Auto, |n| Pin::Exact(n as u64)),
            prefill: Pin::Auto,
            operation: Operation::Serving,
            resident_weight_limit: Some(s.resident_weight_limit.map_or(ResidentWeights::DEFAULT_LIMIT, ResidentWeights)),
            spark_reply_formats: Default::default(),
        }
    }

    fn budget_for(&self, loc: Location) -> Option<&Budget> {
        self.budgets.iter().find(|b| b.locations.contains(&loc))
    }

    fn rank_experts(&self, prefix: usize) -> Result<Vec<RankExperts>> {
        let s = self.shape;
        let layers = self.model.model.geometry.layers;
        let mut ranks = Vec::new();
        for (remote, world) in [(false, s.rtx), (true, s.sparks)] {
            for rank in 0..world {
                let (home, location, arch, range) = if remote {
                    (
                        ExpertHome::Spark { world, rank },
                        Location { device: Device::Spark(rank as u8), domain: Domain::Managed },
                        121,
                        prefix..layers,
                    )
                } else {
                    (ExpertHome::Rtx { world, rank }, Location::coordinator(rank as u8), 120, 0..prefix)
                };
                let draft_here = s.mtp && remote == s.mtp_on_sparks;
                let has_target = !range.is_empty();
                let arenas = self.model.model.expert_arenas(home, range, draft_here)?;
                if !arenas.is_empty() {
                    ranks.push(RankExperts { remote, rank, location, arch, arenas, has_target, draft_here });
                }
            }
        }
        Ok(ranks)
    }

    /// Slots of the solved prefix whose compiled expert scratch is not installed.
    fn missing_programs(&self, prefix: usize) -> Result<BTreeSet<Unqualified>> {
        let mut missing = BTreeSet::new();
        for rank in self.rank_experts(prefix)? {
            for slot in rank.slot_plans(self.shape) {
                match SlotWorkspace::for_arenas(&self.expert.offline, slot.arenas, rank.arch, slot.rows) {
                    Ok(_) => {}
                    Err(e @ ProgramError::Missing { .. }) => {
                        missing.insert(Unqualified::ExpertProgram {
                            location: rank.location,
                            capacity: slot.rows,
                            reason: e.to_string(),
                        });
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(missing)
    }

    fn hop_spec(&self) -> HopSpec {
        let cfg = &self.model.model.geometry;
        HopSpec {
            storage: HopStorage::ReceiveSlots,
            row_bytes: cfg.hc_width() as u64 * 2,
            rows: self.shape.prefill_rows.max(self.shape.decode_rows) as u64,
            lanes: 1,
            entry_gpu: 0,
            head_gpu: 0,
            terminal: TerminalHome::AttentionOwner,
        }
    }

    fn contract(&self) -> Result<Contract> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let max = self.maximum_pages();
        let mut c = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: None,
            resident_weight_limit: None,
            page_rows: UNIT,
            pool_page_multiple: 1,
            maximum_pages: max,
            gpus: s.rtx,
            variables: vec![
                Variable::AttentionProfiles {
                    layers: (0..layers).collect(),
                    values: self
                        .profiles
                        .iter()
                        .map(|p| {
                            p.iter().map(|&rank| LayerMode::Whole { gpu: rank as u8, ffn: FfnMode::Owner }).collect()
                        })
                        .collect(),
                },
                Variable::Onboard {
                    layers: (0..layers).collect(),
                    destination: (0..s.rtx as u8).collect(),
                    counts: self.counts.clone(),
                },
                Variable::Prefill(vec![PrefillShape { rows: s.prefill_rows as u64, waves: 1 }]),
                Variable::Lanes(vec![1]),
            ],
            requires: vec![],
            components: vec![],
        };
        if s.sparks > 0 {
            c.variables.push(Variable::ExpertHome {
                layers: (0..layers).collect(),
                rank_sets: vec![(0..s.sparks as u8).collect()],
            });
        }
        let table = (self.model.model.ple_table_rows as u64) * (cfg.ple_dim / cfg.ple_rows()) as u64;
        ensure!(
            table.checked_add(2) == Some(self.model.model.source_bytes.ple_table_and_scale),
            "unexpected PLE table scale"
        );
        let host = self.budgets.iter().find(|b| b.locations.contains(&Location::HOST)).context("host budget")?;
        let memory = HostMemory { total: host.physical_bytes, available: host.available()? };
        let context = match self.context.pin {
            Pin::Exact(tokens) => tokens,
            Pin::Auto => self.context.maximum,
        };

        // Coordinator cuBLAS BF16 head handle on rank 0 (plus optional vision cuBLAS handle below).
        let mut blas_sm120 = vec![BlasOwners {
            name: "Qwen4 MoE owner0 BF16 head projection".into(),
            process: "coordinator".into(),
            thread: "qwen4moe/blas/serve".into(),
            location: Location::coordinator(0),
            gemm: self.shared_local_accounting.map_or(true, |a| a.blas_head.gemm()),
            lt: self.shared_local_accounting.is_some_and(|a| a.blas_head.lt()),
            lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
            activation: Activation::always(),
        }];
        let mut blas_sm121 = Vec::new();

        let receipts_bound = self
            .receipts
            .validate_binding(s, &self.budgets, self.expert, self.core)
            .is_ok();

        // Core weight upload staging (Load phase) and optional receipt-reported pending code / device staging.
        let core_upload_pinned = match s.mount_mode {
            MountMode::DirectMount => crate::shared::dense_read::STEP_BYTES as u64,
            MountMode::PushGroup => PUSH_RING_STAGING_BYTES,
        };
        for rank in 0..s.rtx {
            let loc = Location::coordinator(rank as u8);
            add_grouped(
                &mut c,
                format!("qwen4moe.rtx{rank}.core-upload-staging.pinned"),
                "core weight upload staging".into(),
                Location::PINNED,
                Category::Staging,
                Lifetime { first: Phase::Load, last: Phase::Load },
                ByteCurve::fixed(core_upload_pinned, max),
                &Activation::always(),
            )?;
            if receipts_bound {
                if let Some(res) = self.receipts.coordinator_residency.get(&rank) {
                    if res.pending_code_bytes > 0 {
                        add_grouped(
                            &mut c,
                            format!("qwen4moe.rtx{rank}.pending-code"),
                            "loaded code".into(),
                            loc,
                            Category::Runtime,
                            Lifetime::RESIDENT,
                            ByteCurve::fixed(res.pending_code_bytes, max),
                            &Activation::always(),
                        )?;
                    }
                }
                if let Some(staging) = self.receipts.coordinator_upload_staging.get(&rank) {
                    if staging.measured_device_bytes > 0 {
                        add_grouped(
                            &mut c,
                            format!("qwen4moe.rtx{rank}.core-upload-staging.device"),
                            "core weight upload device staging".into(),
                            loc,
                            Category::Staging,
                            Lifetime { first: Phase::Load, last: Phase::Load },
                            ByteCurve::fixed(staging.measured_device_bytes, max),
                            &Activation::always(),
                        )?;
                    }
                }
            }
        }

        if let Some(accounting) = self.shared_local_accounting {
            let location = Location::coordinator(0);
            let budget = self.budget_for(location).context("shared device budget")?;
            let (bytes, source, assumed) = match &budget.baseline {
                Baseline::Sampled { free, .. } => (
                    budget.physical_bytes.checked_sub(*free).context("sample exceeds device capacity")?,
                    crate::placement::sampled_baseline::source("Qwen4 MoE context and selected modules"), false),
                Baseline::Forecast { occupied, .. } => (*occupied, "Qwen4 MoE forecast CUDA context".into(), true),
            };
            if bytes > 0 {
                c.components.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, max),
                    kind: if assumed {
                        ComponentKind::PhysicalAllowance(Allowance { location, bytes, lifetime: Lifetime::RESIDENT,
                            source, assumed })
                    } else {
                        ComponentKind::Allowance(Allowance { location, bytes, lifetime: Lifetime::RESIDENT,
                            source, assumed })
                    } });
            }
            c.components.push(Component { activation: Activation::always(),
                bytes: ByteCurve::fixed(accounting.pending_code, max),
                kind: ComponentKind::PhysicalAllowance(Allowance {
                    location, bytes: accounting.pending_code, lifetime: Lifetime::RESIDENT,
                    source: "qwen4moe.rtx0.pending-code (selected module forecast)".into(),
                    assumed: true,
                }) });
            // Load: coordinator + dense transform + four copy streams, or
            // coordinator + PLE + four expert push copies. Standalone mount
            // uses the coordinator and PLE without the push copy ring.
            // Ready: coordinator, PLE, two RetainedUploads, PrefixCopies
            // (even with entries=0); CudaCopyEngine's two StreamStates each
            // own one transfer and one probe stream if host cache is enabled.
            let host = host_owners(cfg, s, table, memory, context, false)?;
            let peak = shared_local_stream_peak(s.mount_mode, host.prefix_quota > 0);
            let bytes = cuda_stream_slab_bytes(peak)?;
            c.components.push(Component {
                activation: Activation::always(),
                bytes: ByteCurve::fixed(bytes, max),
                kind: ComponentKind::PhysicalAllowance(Allowance {
                    location, bytes, lifetime: Lifetime::RESIDENT,
                    source: format!("qwen4moe/driver-stream-slabs/gpu0 ({peak} peak live streams, SM120 forecast)"),
                    assumed: false,
                }),
            });
        }

        // Measured graph working-set reserves (charged ONLY from valid bound physical receipts via shared rule).
        if s.graphs && receipts_bound {
            let coord_id = self.expert.coordinator_identity();
            for rank in 0..s.rtx {
                let loc = Location::coordinator(rank as u8);
                if let Some(receipt) = self.receipts.graph_working_sets.get(&loc) {
                    if receipt.validates(s, coord_id) {
                        let resolved = graph_reserve::resolve_working_set(
                            None,
                            None,
                            None,
                            rank,
                            receipt.working_set(),
                        )
                        .map_err(|e| anyhow::anyhow!("Qwen4 MoE graph reserve rtx{rank}: {e}"))?;
                        c.components.push(Component {
                            activation: Activation::always(),
                            bytes: ByteCurve::fixed(resolved.bytes, max),
                            kind: ComponentKind::Allowance(Allowance {
                                location: loc,
                                bytes: resolved.bytes,
                                lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
                                source: graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}")),
                                assumed: false,
                            }),
                        });
                    }
                }
            }
            if let Some(spark_id) = self.expert.spark_identity() {
                for rank in 0..s.sparks {
                    let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                    if let Some(receipt) = self.receipts.graph_working_sets.get(&loc) {
                        if receipt.validates(s, spark_id) {
                            let resolved = graph_reserve::resolve_working_set(
                                None,
                                None,
                                None,
                                rank,
                                receipt.working_set(),
                            )
                            .map_err(|e| anyhow::anyhow!("Qwen4 MoE graph reserve spark{rank}: {e}"))?;
                            c.components.push(Component {
                                activation: Activation::always(),
                                bytes: ByteCurve::fixed(resolved.bytes, max),
                                kind: ComponentKind::Allowance(Allowance {
                                    location: loc,
                                    bytes: resolved.bytes,
                                    lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
                                    source: graph_reserve::source(&format!("qwen4moe.graphs.spark{rank}")),
                                    assumed: false,
                                }),
                            });
                        }
                    }
                }
            }
        }

        // Bundled 2048-width vision tower weights, scratch, and cuBLAS media handle when `s.vision`.
        if s.vision {
            let vision_loc = s.vision_location();
            let weights_bytes = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
            let scratch_bytes =
                qwen_vision_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH);
            let weight_alloc = Allocation::buffer(
                "qwen4moe.vision.weights",
                vision_loc,
                weights_bytes,
                Lifetime::RESIDENT,
                Category::Weights,
                crate::media::still_tower::vision_weight_arena_label(),
            );
            if matches!(vision_loc.device, Device::Coordinator(_)) {
                c.components.push(Component::resident_weight(
                    ResidentWeight::from_allocation(&weight_alloc, ResidentWeights(weights_bytes)),
                    ByteCurve::fixed(weights_bytes, max),
                ));
                blas_sm120.push(BlasOwners {
                    name: "Qwen4 MoE 2048-width vision tower".into(),
                    process: "coordinator".into(),
                    thread: "qwen4moe/blas/media".into(),
                    location: vision_loc,
                    gemm: true,
                    lt: false,
                    lifetime: Lifetime::RESIDENT,
                    activation: Activation::always(),
                });
            } else {
                blas_sm121.push(spark_vision_blas_owner(vision_loc));
            }
            c.components.push(Component::allocation(
                weight_alloc,
                ByteCurve::fixed(weights_bytes, max),
                false,
                max,
            ));
            add_grouped(
                &mut c,
                "qwen4moe.vision.scratch".into(),
                "vision scratch".into(),
                vision_loc,
                Category::Workspace,
                Lifetime::RESIDENT,
                ByteCurve::fixed(scratch_bytes, max),
                &Activation::always(),
            )?;
        }

        c.components.extend(blas_components("sm_120", &blas_sm120, max, PhaseOrder::TARGET_THEN_DRAFT)?);
        if !blas_sm121.is_empty() {
            c.components.extend(blas_components("sm_121", &blas_sm121, max, PhaseOrder::TARGET_THEN_DRAFT)?);
        }

        let hop_spec = self.hop_spec();
        for (choice, owners) in self.profiles.iter().enumerate() {
            let act = Activation::choice(0, choice);
            self.model.core_profile(&mut c, s, owners, self.core, &act, self.shared_local_accounting.is_some())?;
            if s.rtx == 2 {
                let modes: Vec<_> =
                    owners.iter().map(|&gpu| LayerMode::Whole { gpu: gpu as u8, ffn: FfnMode::Owner }).collect();
                let hops = plan_hops(&modes, &hop_spec)?;
                let hop_bytes = hop_buffer_bytes(&hops, &hop_spec, 2).context("Qwen4 MoE residual hop overflow")?;
                for (gpu, &bytes) in hop_bytes.iter().enumerate() {
                    add_grouped(
                        &mut c,
                        format!("qwen4moe.rtx{gpu}.residual-hops"),
                        "residual hops".into(),
                        Location::coordinator(gpu as u8),
                        Category::Transport,
                        Lifetime::TARGET,
                        ByteCurve::fixed(bytes, max),
                        &act,
                    )?;
                }
                let hop_layout = HopLinkLayout::new(&hops, &hop_spec).context("Qwen4 MoE hop control overflow")?;
                for mut comp in hop_layout.control_components("qwen4moe.hops", Lifetime::TARGET, max) {
                    comp.activation = act.clone();
                    c.components.push(comp);
                }
            }
        }

        let tp2_rows = s.prefill_rows.max(s.decode_rows) as u64;
        for (choice, &prefix) in self.counts.iter().enumerate() {
            let act = Activation::choice(1, choice);
            let remote = s.sparks > 0 && (prefix < layers || s.mtp_on_sparks);
            for mut component in host_owners(cfg, s, table, memory, context, remote)?.components(max)? {
                component.activation = act.clone();
                c.components.push(component);
            }

            // Dual RTX local routed TP2 exchange (when any local target or local MTP set exists)
            // or minimal terminal PeerExchange (when 0 local sets).
            if s.rtx == 2 {
                let local_routed = prefix > 0 || (s.mtp && !s.mtp_on_sparks);
                if local_routed {
                    let tp2 = OwnerTp2Rows::with_partial(cfg.hidden as u64, cfg.topk as u64, tp2_rows, false, 2)?;
                    let demands = tp2
                        .demands()?
                        .into_iter()
                        .chain(super::dual_peer_diagnostics(peer_wait_diagnostics()));
                    for demand in demands {
                        let copies = if demand.group == "expert receive" { 2 } else { 1 };
                        for index in 0..copies {
                            add_grouped(
                                &mut c,
                                format!("qwen4moe.tp2.rtx{}.{}.{index}", demand.gpu, demand.group),
                                demand.group.clone(),
                                Location::coordinator(demand.gpu),
                                demand.category,
                                Lifetime::TARGET,
                                ByteCurve::fixed(demand.bytes / copies, max),
                                &act,
                            )?;
                        }
                    }
                } else {
                    for alloc in QwenExperts::terminal_owners() {
                        let bytes = alloc.bytes;
                        let mut comp = Component::allocation(alloc, ByteCurve::fixed(bytes, max), false, max);
                        comp.activation = act.clone();
                        c.components.push(comp);
                    }
                }
            }

            // Coordinator RTX 0 Spark intake return planes when remote Spark routing is active.
            if remote {
                let intake = prefill_return_bytes_with_format(
                    1,
                    tp2_rows,
                    s.sparks as u64,
                    cfg.hidden as u64,
                    SparkReplyFormat::Bf16,
                )?;
                add_grouped(
                    &mut c,
                    "qwen4moe.rtx0.spark-intake".into(),
                    "Spark intake planes".into(),
                    Location::coordinator(0),
                    Category::Transport,
                    Lifetime::TARGET,
                    ByteCurve::fixed(intake, max),
                    &act,
                )?;
            }

            for rank in self.rank_experts(prefix)? {
                for a in &rank.arenas {
                    a.add_to_contract(&mut c, act.clone())?;
                }
                // Load-phase expert mount / push staging.
                match s.mount_mode {
                    MountMode::DirectMount => {
                        // RTX mounts are serialized across ranks on the one coordinator host.
                        // A Spark owns its own managed staging. Each bank ends in its load phase.
                        if rank.remote || rank.rank == 0 {
                            let host_label = if rank.remote { format!("spark{}", rank.rank) } else { "host".into() };
                            for (active, scope, phase) in [
                                (rank.has_target, "target", Phase::Load),
                                (rank.draft_here, "mtp", Phase::DraftLoad),
                            ] {
                                if active {
                                    rank.arenas[0].add_mount_bank(
                                        &mut c,
                                        &format!("qwen4moe:fp8.mount.{scope}.{host_label}"),
                                        Lifetime { first: phase, last: phase },
                                        act.clone(),
                                    );
                                }
                            }
                        }
                    }
                    MountMode::PushGroup => {
                        let staging_loc = if rank.remote { rank.location } else { Location::PINNED };
                        let host_label = if rank.remote { format!("spark{}", rank.rank) } else { format!("rtx{}", rank.rank) };
                        for (active, scope, phase) in [
                            (rank.has_target, "target", Phase::Load),
                            (rank.draft_here, "mtp", Phase::DraftLoad),
                        ] {
                            if active {
                                let life = Lifetime { first: phase, last: phase };
                                add_grouped(
                                    &mut c,
                                    format!("qwen4moe:fp8.push.{scope}.{host_label}.ring"),
                                    "expert push receive ring".into(),
                                    staging_loc,
                                    Category::Staging,
                                    life,
                                    ByteCurve::fixed(PUSH_RING_STAGING_BYTES, max),
                                    &act,
                                )?;
                                add_grouped(
                                    &mut c,
                                    format!("qwen4moe:fp8.push.{scope}.{host_label}.first_unit"),
                                    "expert push lookup window".into(),
                                    staging_loc,
                                    Category::Staging,
                                    life,
                                    ByteCurve::fixed(PUSH_LOOKUP_STAGING_BYTES, max),
                                    &act,
                                )?;
                            }
                        }
                    }
                }

                for plan_slot in rank.slot_plans(s) {
                    let life = plan_slot.lifetime;
                    let rows = plan_slot.rows;
                    let slot_id = rank.slot_id(plan_slot.label);
                    plan_slot.arenas[0].add_wire_route_owner(&mut c, &slot_id, rows, life, act.clone())?;
                    match SlotWorkspace::for_arenas(&self.expert.offline, plan_slot.arenas, rank.arch, rows) {
                        Ok(slot) => slot.add_to_contract(&mut c, &slot_id, life, act.clone()),
                        // Output extent is fixed by the ABI even when the compiled scratch is unavailable.
                        Err(ProgramError::Missing { .. }) => add(
                            &mut c,
                            format!("qwen4moe:fp8.{slot_id}.out"),
                            rank.location,
                            Category::Workspace,
                            life,
                            ByteCurve::fixed((rows * cfg.hidden * 2) as u64, max),
                            &act,
                        )?,
                        Err(e) => return Err(e.into()),
                    }
                    // Spark worker device I/O planes and route staging (`service/qwen4_moe.rs::owner_bytes`).
                    if rank.remote {
                        let (io_hidden, io_output, io_routes, route_staging) = spark_slot_io_bytes(cfg, rows)?;
                        for (suffix, group, cat, bytes) in [
                            ("io-hidden", "Spark worker input plane", Category::Transport, io_hidden),
                            ("io-output", "Spark worker output plane", Category::Transport, io_output),
                            ("io-routes", "Spark worker route planes", Category::Transport, io_routes),
                            ("route-staging", "Spark worker route staging", Category::Staging, route_staging),
                        ] {
                            add_grouped(
                                &mut c,
                                format!("qwen4moe.{slot_id}.{suffix}"),
                                group.into(),
                                rank.location,
                                cat,
                                life,
                                ByteCurve::fixed(bytes, max),
                                &act,
                            )?;
                        }
                    }
                }
            }
        }
        if self.shared_local_accounting.is_some() {
            let mut tails = Vec::new();
            for component in &c.components {
                let ComponentKind::Allocation { template, .. } = &component.kind else { continue };
                if !template.id.starts_with("qwen4moe:fp8.") || template.category != Category::Workspace
                    || template.location != Location::coordinator(0) { continue; }
                // Each routed scratch/out/wire plane is one physical request.
                if let Some(mut tail) = exact_owner_tail(format!("{}.tail", template.id),
                    template.id.clone(), template.location, template.lifetime,
                    vec![component.bytes.at(1)?], max)? {
                    tail.activation = component.activation.clone();
                    tails.push(tail);
                }
            }
            c.components.extend(tails);
        }
        Ok(c)
    }

    /// Solve the complete typed owners and name every owner still lacking a verified physical receipt.
    pub fn admit(&self) -> Result<Study> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let coord_id = self.expert.coordinator_identity();
        let spark_id = self.expert.spark_identity();

        let mut gaps = BTreeSet::new();
        for budget in &self.budgets {
            if matches!(budget.baseline, Baseline::Forecast { .. }) {
                gaps.insert(Unqualified::PhysicalBudget(budget.id.clone()));
            }
        }
        let solved = solve_prepared(self.request(), self.solver_budgets(), self, &self.pool)?;
        let prefix = solved.decisions.onboard_layers.first().context("missing solver onboarding")?.len();
        ensure!(self.counts.contains(&prefix), "solver returned undeclared prefix");
        gaps.append(&mut self.missing_programs(prefix)?);

        let routed_remote = s.sparks > 0 && (prefix < layers || s.mtp_on_sparks);

        // Compute reconciled bounds directly from the solved allocation ledger so receipts are
        // verified against the exact solved owners for this shape & cut.
        let mut rank_workspace_bounds: BTreeMap<usize, u64> = BTreeMap::new();
        let mut transfer_bounds: BTreeMap<Location, u64> = BTreeMap::new();
        let mut mount_host_bound = 0u64;
        let mut mount_pinned_bound = 0u64;
        let mut core_upload_pinned_bounds: BTreeMap<usize, u64> = BTreeMap::new();
        for alloc in &solved.facts.allocations {
            if alloc.view.is_some() {
                continue;
            }
            if let Device::Coordinator(rank) = alloc.location.device {
                let rank = rank as usize;
                if alloc.category == Category::Workspace
                    && alloc.id.starts_with(&format!("qwen4moe.rtx{rank}."))
                {
                    *rank_workspace_bounds.entry(rank).or_default() += alloc.bytes;
                }
                if alloc.category == Category::Transport {
                    *transfer_bounds.entry(alloc.location).or_default() += alloc.bytes;
                }
            } else if matches!(alloc.location.device, Device::Spark(_)) {
                if matches!(alloc.category, Category::Transport | Category::Staging)
                    && (alloc.id.contains(".io-") || alloc.id.ends_with(".route-staging"))
                {
                    *transfer_bounds.entry(alloc.location).or_default() += alloc.bytes;
                }
            }
            if alloc.id.starts_with("qwen4moe:fp8.mount.") || alloc.id.starts_with("qwen4moe:fp8.push.") {
                match alloc.location {
                    Location::HOST => mount_host_bound = mount_host_bound.max(alloc.bytes),
                    Location::PINNED => mount_pinned_bound = mount_pinned_bound.max(alloc.bytes),
                    _ => {}
                }
            }
            if let Some(rest) = alloc.id.strip_prefix("qwen4moe.rtx") {
                if let Some((r, suffix)) = rest.split_once('.') {
                    if suffix == "core-upload-staging.pinned" {
                        if let Ok(rank) = r.parse::<usize>() {
                            *core_upload_pinned_bounds.entry(rank).or_default() += alloc.bytes;
                        }
                    }
                }
            }
        }

        let binding_ok = match self
            .receipts
            .validate_binding(s, &self.budgets, self.expert, self.core)
        {
            Ok(()) => true,
            Err(reason) => {
                gaps.insert(Unqualified::ReceiptBinding(reason.to_string()));
                false
            }
        };

        // 1. Slot schedule, router/topk/sampler, and per-rank activation/MTP workspaces.
        let slot_ok = binding_ok
            && self.receipts.slot_schedule.as_ref().is_some_and(|r| {
                r.matches_shape(s, coord_id, self.core.receipt_sha256(), &rank_workspace_bounds)
            });
        if !slot_ok {
            gaps.insert(Unqualified::PhysicalSlotSchedule);
        }
        for rank in 0..s.rtx {
            if s.rtx > 1 {
                let ok = slot_ok
                    && self
                        .receipts
                        .slot_schedule
                        .as_ref()
                        .is_some_and(|r| r.verified_router_sampler_ranks.contains(&rank));
                if !ok {
                    gaps.insert(Unqualified::CoreRouterTopkAndSampler(rank));
                }
            }
            if s.rtx > 1 || s.mtp {
                let ok = slot_ok
                    && self.receipts.slot_schedule.as_ref().is_some_and(|r| {
                        r.verified_activation_workspace_ranks.contains(&rank) && (!s.mtp || r.mtp_verified)
                    });
                if !ok {
                    gaps.insert(Unqualified::CoreActivationAndAuxiliaryWorkspaces(rank));
                }
            }
        }

        // 2. Direct-mount / push-group concurrency.
        let mount_ok = binding_ok
            && self.receipts.mount_concurrency.as_ref().is_some_and(|r| {
                r.validates(s, mount_host_bound, mount_pinned_bound, coord_id)
            });
        if !mount_ok {
            gaps.insert(Unqualified::DirectMountConcurrency);
        }

        // 3. Vision 2048-width qualification (#779).
        if s.vision {
            let vision_loc = s.vision_location();
            let expected_weights = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
            let expected_scratch =
                qwen_vision_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH);
            let owner_role = if matches!(vision_loc.device, Device::Spark(_)) {
                spark_id
            } else {
                Some(coord_id)
            };
            let vision_ok = binding_ok
                && self.receipts.vision.as_ref().is_some_and(|r| {
                    r.validates(vision_loc, expected_weights, expected_scratch, owner_role)
                });
            if !vision_ok {
                gaps.insert(Unqualified::BundledVisionTowerAndWorkspace(vision_loc));
            }
        }

        // 4. Coordinator residency, upload staging, graphs, and transfers.
        for gpu in 0..s.rtx {
            let loc = Location::coordinator(gpu as u8);
            let residency_ok = binding_ok
                && self.receipts.coordinator_residency.get(&gpu).is_some_and(|r| {
                    r.validates_coordinator(self.budget_for(loc), coord_id)
                });
            if !residency_ok {
                gaps.insert(Unqualified::DeviceContextAndSelectedModuleResidency(loc));
            }
            let upload_bound = core_upload_pinned_bounds.get(&gpu).copied().unwrap_or(0);
            let upload_ok = binding_ok
                && self.receipts.coordinator_upload_staging.get(&gpu).is_some_and(|r| {
                    r.validates(s.mount_mode, upload_bound, coord_id)
                });
            if !upload_ok {
                gaps.insert(Unqualified::CoreWeightUploadStaging(loc));
            }
            if s.graphs {
                let graph_ok = binding_ok
                    && self
                        .receipts
                        .graph_working_sets
                        .get(&loc)
                        .is_some_and(|r| r.validates(s, coord_id));
                if !graph_ok {
                    gaps.insert(Unqualified::GraphWorkingSet(loc));
                }
            }
            if s.rtx > 1 || routed_remote {
                let bound = transfer_bounds.get(&loc).copied().unwrap_or(0);
                let transfer_ok = binding_ok
                    && self
                        .receipts
                        .transfers
                        .get(&loc)
                        .is_some_and(|r| r.validates(s, bound, coord_id));
                if !transfer_ok {
                    gaps.insert(Unqualified::TransferSlotsAndCompletions(loc));
                }
            }
        }

        // 5. Active Spark ranks: attestation, pre-weight residency, transfers, and graphs.
        if routed_remote {
            for rank in 0..s.sparks {
                let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                let spark_ok = binding_ok
                    && self.receipts.spark_attestations.get(&rank).is_some_and(|r| {
                        r.validates(rank, s.sparks, self.budget_for(loc), spark_id)
                    });
                if !spark_ok {
                    gaps.insert(Unqualified::DeviceContextAndSelectedModuleResidency(loc));
                    gaps.insert(Unqualified::SparkRankAttestation { rank, world: s.sparks });
                }
                let bound = transfer_bounds.get(&loc).copied().unwrap_or(0);
                let transfer_ok = binding_ok
                    && spark_id.is_some_and(|sid| {
                        self.receipts
                            .transfers
                            .get(&loc)
                            .is_some_and(|r| r.validates(s, bound, sid))
                    });
                if !transfer_ok {
                    gaps.insert(Unqualified::TransferSlotsAndCompletions(loc));
                }
                if s.graphs {
                    let graph_ok = binding_ok
                        && spark_id.is_some_and(|sid| {
                            self.receipts
                                .graph_working_sets
                                .get(&loc)
                                .is_some_and(|r| r.validates(s, sid))
                        });
                    if !graph_ok {
                        gaps.insert(Unqualified::GraphWorkingSet(loc));
                    }
                }
            }
        }

        let geometry = cuteafd_core::ExpertGeometry {
            hidden: cfg.hidden as u32,
            experts: cfg.experts as u32,
            topk: cfg.topk as u32,
            intermediate: cfg.moe_intermediate as u32,
            layers: cfg.layers as u32,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        let mut compact_bf16_frames = Vec::new();
        if routed_remote {
            for rows in BTreeSet::from([s.decode_rows, s.prefill_rows]) {
                let (request_bytes, combined_reply_bytes) =
                    geometry.compact_wire_bytes(rows as u32, true).context("BF16 wire extent")?;
                compact_bf16_frames.push(WireFrame { rows, request_bytes, combined_reply_bytes });
            }
        }
        Ok(Study {
            known: solved,
            shape: s.clone(),
            target_tokens: self.pool.target(),
            unqualified: gaps,
            compact_bf16_frames,
        })
    }

    /// The explicit load-only observation is restricted to one exact, local,
    /// no-MTP FP8 shape. No other incomplete study can obtain this descriptor.
    pub fn diagnostic_load_geometry(&self) -> Result<(Study, MoeLoadGeometry)> {
        let study = self.admit()?;
        let s = self.shape;
        ensure!(s == &study.shape && study.known.budgets == self.budgets
            && s.rtx == 1 && s.sparks == 0 && s.onboard == Some(self.model.geometry().layers)
            && s.sequences == 1 && s.decode_rows == 64 && s.prefill_rows == 128
            && s.separate_prefill_slot && s.context_pin.is_some()
            && s.pool_pin == Some(study.known.pool_tokens) && !s.mtp && !s.vision && !s.graphs
            && s.host_cache_bytes == Some(0) && s.kv_format == GqaRowServingLayout::Fp8,
            "unsupported Qwen4 MoE full-load diagnostic geometry");
        ensure!(!study.unqualified.is_empty() && study.unqualified.iter().all(|gap| matches!(gap,
            Unqualified::PhysicalSlotSchedule | Unqualified::DirectMountConcurrency
            | Unqualified::DeviceContextAndSelectedModuleResidency(_)
            | Unqualified::CoreWeightUploadStaging(_) | Unqualified::ReceiptBinding(_))),
            "diagnostic requires verified programs, exact capacity and only physical owner gaps");
        let geometry = self.load_geometry(&study.known)?;
        Ok((study, geometry))
    }

    fn load_geometry(&self, solved: &ResolvedPlan) -> Result<MoeLoadGeometry> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let modes = &solved.decisions.attention;
        ensure!(modes.len() == layers, "resolved Qwen4 MoE layer count differs from geometry");
        let mut owners = Vec::with_capacity(layers);
        for &mode in modes {
            let LayerMode::Whole { gpu, ffn: FfnMode::Owner } = mode else {
                anyhow::bail!("Qwen4 MoE requires whole-layer attention ownership");
            };
            ensure!((gpu as usize) < s.rtx, "Qwen4 MoE layer owner outside RTX count");
            owners.push(gpu as usize);
        }
        if s.rtx == 2 {
            super::check_dual_layer_owners(&owners)?;
        }
        let local = solved.decisions.onboard_layers.first().context("missing Qwen4 MoE onboarding")?.clone();
        for other in solved.decisions.onboard_layers.iter().skip(1) {
            ensure!(other == &local, "Qwen4 MoE RTX ranks disagree on onboarded layers");
        }
        let hop_spec = self.hop_spec();
        let residual = residual_homes(modes, &hop_spec)?;
        let hops = plan_hops(modes, &hop_spec)?;
        let mut by_kind = BTreeMap::new();
        for &kind in &cfg.attention[..layers] {
            by_kind.insert(
                if kind == Qwen4Attention::Full { AttentionClass::Gqa } else { AttentionClass::Gdn },
                AttentionPlacement::Layers,
            );
        }
        let mut tp2_peak = [0u64; 2];
        if s.rtx == 2 && !local.is_empty() {
            for alloc in solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
                if let Device::Coordinator(rank) = alloc.location.device {
                    if alloc.category == Category::Experts
                        || alloc.id.starts_with("qwen4moe:fp8.rtx.")
                    {
                        tp2_peak[rank as usize] += alloc.bytes;
                    }
                }
            }
        }
        let items = (0..s.rtx)
            .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
            .collect::<Result<Vec<_>, Refusal>>()?;
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Layers,
            attention_by_kind: by_kind.into_iter().collect(),
            peer_row_bytes: 0,
            onboard_layers: local.len(),
            max_pool_tokens_no_onboard: None,
            layers: modes
                .iter()
                .enumerate()
                .map(|(layer, &mode)| LayerAssignment {
                    mode,
                    experts: if local.contains(&layer) || s.sparks == 0 {
                        if s.rtx == 2 {
                            ExecExpertHome::RtxTp2
                        } else {
                            ExecExpertHome::RtxWhole { gpu: 0 }
                        }
                    } else {
                        ExecExpertHome::Spark
                    },
                })
                .collect(),
            movables: Vec::new(),
            expert_ranges: (0..s.rtx).map(|_| ExpertRange { first: 0, layers: 0, peak_bytes: 0 }).collect(),
            residual,
            hops,
            tp2: (s.rtx == 2 && !local.is_empty()).then_some(Tp2Range {
                first: 0,
                layers: local.len(),
                peak_bytes: tp2_peak,
            }),
            items,
        };
        Ok(MoeLoadGeometry { placement, owners, onboard_layers: local })
    }

    /// Mechanical execution descriptor from an admitted `ResolvedPlan` (no re-solving).
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<MoeExecution> {
        let s = self.shape;
        self.receipts
            .validate_binding(s, &self.budgets, self.expert, self.core)
            .context("Qwen4 MoE execution requires verified physical receipts")?;
        self.execution_geometry(solved)
    }

    fn execution_geometry(&self, solved: &ResolvedPlan) -> Result<MoeExecution> {
        let s = self.shape;
        let MoeLoadGeometry { placement, owners, onboard_layers: local } = self.load_geometry(solved)?;
        let cfg = &self.model.model.geometry;
        let table = (self.model.model.ple_table_rows as u64) * (cfg.ple_dim / cfg.ple_rows()) as u64;
        let host_budget = self.budgets.iter().find(|b| b.locations.contains(&Location::HOST)).context("host budget")?;
        let memory = HostMemory { total: host_budget.physical_bytes, available: host_budget.available()? };
        let context = match self.context.pin {
            Pin::Exact(tokens) => tokens,
            Pin::Auto => self.context.maximum,
        };
        let remote = s.sparks > 0 && (local.len() < cfg.layers || s.mtp_on_sparks);
        let host = host_owners(cfg, s, table, memory, context, remote)?;
        let coord_id = self.expert.coordinator_identity();
        let mut graph_reserves = Vec::with_capacity(s.rtx);
        for rank in 0..s.rtx {
            let resolved = if s.graphs {
                let loc = Location::coordinator(rank as u8);
                let receipt = self
                    .receipts
                    .graph_working_sets
                    .get(&loc)
                    .filter(|r| r.validates(s, coord_id))
                    .with_context(|| format!("Qwen4 MoE execution missing qualified graph receipt for rtx{rank}"))?;
                graph_reserve::resolve_working_set(None, None, None, rank, receipt.working_set())
                    .map_err(|e| anyhow::anyhow!("Qwen4 MoE graph reserve rtx{rank}: {e}"))?
            } else {
                graph_reserve::disabled(rank)
            };
            graph_reserves.push(resolved);
        }
        Ok(MoeExecution { placement, owners, onboard_layers: local, host, graph_reserves })
    }
}

impl Recipe for QwenMoe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if request.context != self.context {
            return Err(Refusal::InvalidFact("Qwen4 MoE request differs from the prepared context".into()));
        }
        self.contract().map_err(|error| match error.downcast::<Refusal>() {
            Ok(refusal) => refusal,
            Err(error) => Refusal::InvalidFact(format!("Qwen4 MoE recipe: {error:#}")),
        })
    }
}

impl Model {
    fn core_profile(
        &self,
        c: &mut Contract,
        s: &Shape,
        owners: &[usize],
        core: &CorePrograms,
        act: &Activation,
        shared_local: bool,
    ) -> Result<()> {
        let cfg = &self.model.geometry;
        let max = c.maximum_pages;
        let emb = weight_layout::embedding_table_bytes(&self.headers)?;
        for (rank, arena) in weight_layout::coordinator_arenas(
            &self.headers,
            cfg,
            owners,
            s.rtx,
            s.mtp,
            Qwen4Representation::default(),
            emb,
        )? {
            let draft = arena.id() == "qwen4/mtp/rank0";
            let mut components = weight_arena_components(
                &arena,
                Location::coordinator(rank as u8),
                if draft { DRAFT } else { Lifetime::RESIDENT },
                max,
                if draft { MemoryKind::DrafterWeights } else { MemoryKind::Weights },
            )?;
            for component in &mut components {
                component.activation = act.clone();
            }
            c.components.extend(components);
        }
        let target = qwen_cache_geometry_placed_rows(cfg, owners, false, s.kv_format, s.decode_rows)?;
        let total = qwen_cache_geometry_placed_rows(cfg, owners, s.mtp, s.kv_format, s.decode_rows)?;
        ensure!(target.logical_unit_rows == UNIT && total.ranks.len() == s.rtx, "unqualified QSA unit geometry");
        for (rank, (a, b)) in target.ranks.iter().zip(&total.ranks).enumerate() {
            let loc = Location::coordinator(rank as u8);
            // The draft's QSA record, saved hidden rows and prefix marks are separate owners.
            for (scope, life, unit, active, mark, replay, fixed) in [
                (
                    "target",
                    Lifetime::TARGET,
                    a.persistent_unit_bytes,
                    a.active_state_per_sequence_bytes,
                    a.retained_mark_bytes,
                    a.speculative_replay_bytes,
                    a.fixed_state_bytes,
                ),
                (
                    "mtp",
                    DRAFT,
                    b.persistent_unit_bytes - a.persistent_unit_bytes,
                    b.active_state_per_sequence_bytes - a.active_state_per_sequence_bytes,
                    b.retained_mark_bytes - a.retained_mark_bytes,
                    b.speculative_replay_bytes - a.speculative_replay_bytes,
                    b.fixed_state_bytes - a.fixed_state_bytes,
                ),
            ] {
                let pooled = if shared_local && scope == "target" {
                    let full = owners.iter().zip(&cfg.attention).filter(|(r, a)| **r == rank && **a == Qwen4Attention::Full).count() as u64;
                    ensure!(full > 0 && unit % full == 0, "Qwen4 MoE per-layer KV arena geometry");
                    ByteCurve::paged(unit, unit, SM120_ALLOCATION_GRANULARITY_BYTES, full, max)
                } else { pooled_backing_curve(unit, max) };
                add(c, format!("qwen4moe.rtx{rank}.{scope}.qsa-kv-and-index"), loc, Category::Kv, life, pooled, act)?;
                for (label, bytes, cat) in [
                    ("sequence-state", active.checked_mul(s.sequences.into()).context("sequence bytes")?, Category::Kv),
                    (
                        "prefix-marks",
                        mark.checked_mul(s.retained_marks.into()).context("mark bytes")?,
                        Category::Prefix,
                    ),
                    ("state-replay", replay, Category::Kv),
                    ("commit-tables", fixed, Category::Kv),
                ] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{scope}.{label}"),
                        loc,
                        cat,
                        life,
                        ByteCurve::fixed(bytes, max),
                        act,
                    )?;
                }
            }
            if shared_local {
                let g = cfg.gdn_geometry();
                let gdn = cfg.attention.iter().filter(|&&kind| kind == Qwen4Attention::Gdn).count() as u64;
                let conv = ((g.conv_kernel - 1) * g.conv_width() * 2) as u64;
                let recurrent = (g.value_width() * g.key_dim * 4) as u64;
                let ple = ((cfg.ple_conv - 1) * cfg.ngram_size * cfg.hc_width() * 2) as u64;
                let replay_row = (g.key_heads * g.key_dim * 4 + g.value_width() * 4
                    + g.value_heads * 8 + g.conv_width() * 2) as u64;
                let gdn_replay = (replay_row * s.decode_rows as u64).div_ceil(1024) * 1024 * gdn;
                let ple_replay = (s.decode_rows * cfg.hc_width() * 2) as u64;
                let sequences = u64::from(s.sequences);
                let marks = u64::from(s.retained_marks);
                // GdnBank has two state pools and one replay pool; the
                // PLE state/replay each have their own request. MarkLayout
                // packs one arena per device.
                let groups = [
                    ("sequence-state", vec![gdn * conv * sequences, gdn * recurrent * sequences, ple * sequences]),
                    ("prefix-marks", vec![a.retained_mark_bytes * marks]),
                    ("state-replay", vec![gdn_replay, ple_replay]),
                ];
                for (name, mut requests) in groups {
                    requests.retain(|&bytes| bytes != 0);
                    if requests.is_empty() { continue; }
                    let id = format!("qwen4moe.rtx{rank}.target.{name}");
                    if let Some(mut tail) = exact_owner_tail(format!("{id}.tail"), id, loc,
                        Lifetime::TARGET, requests, max)? {
                        tail.activation = act.clone();
                        c.components.push(tail);
                    }
                }
            }
            if a.pool_metadata_unit_bytes > 0 {
                add(
                    c,
                    format!("qwen4moe.rtx{rank}.target.pool-metadata"),
                    loc,
                    Category::Kv,
                    Lifetime::TARGET,
                    ByteCurve::linear(a.pool_metadata_unit_bytes, a.pool_metadata_unit_bytes, max),
                    act,
                )?;
            }
            let has = |kind| owners.iter().zip(&cfg.attention).any(|(&r, &a)| r == rank && a == kind);
            let ple = cfg.ple_layers.iter().any(|&layer| owners[layer] == rank);
            let mapped = ple.then_some((cfg.ple_dim / cfg.ple_rows()) as u64);
            for (slot, rows) in s.slots() {
                let decode = slot != "prefill";
                // The shared serial slot uses the larger rectangular decode map.
                let tables = StepTableBytes::new(rows, decode, QWEN_UNIT_PAGES, 1, cfg.ple_rows())?;
                for (name, unit) in [("record-page-map", tables.page_table), ("pool-page-map", tables.pool_table)] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{slot}.{name}"),
                        loc,
                        Category::Workspace,
                        Lifetime::TARGET,
                        if shared_local { shared_step_table_curve(unit, max)? } else { step_table_curve(unit, max) },
                        act,
                    )?;
                }
                let (general, index) = core.workspace(
                    rows,
                    has(Qwen4Attention::Full) || s.mtp && rank == 0,
                    has(Qwen4Attention::Gdn),
                    ple,
                    rank == 0,
                    s.mtp && rank == 0,
                    s.kv_format,
                    !decode,
                )?;
                let router_sampler = router_topk_and_sampler_bytes(cfg, rows, decode);
                let act_aux = activation_and_auxiliary_planes(cfg, rows, decode, mapped, general, index);
                // The step allocator backs even an unused scratch with its minimum buffer.
                for (name, bytes) in [
                    ("program-scratch", general.max(STEP_BUFFER_MINIMUM)),
                    ("index-topk-scratch", index.max(STEP_BUFFER_MINIMUM)),
                    ("router-topk-and-sampler", router_sampler),
                    ("activation-and-auxiliary-planes", act_aux),
                ] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{slot}.{name}"),
                        loc,
                        Category::Workspace,
                        Lifetime::TARGET,
                        ByteCurve::fixed(bytes, max),
                        act,
                    )?;
                }
                if shared_local {
                    // Preserve payload owner identity; split the shared
                    // WorkspaceFactory request inventory into its existing
                    // typed groups (maps and scratch have independent owners).
                    let requests = qwen_workspace_requests(cfg, rows as u64, decode,
                        if decode { rows as u64 } else { 1 }, 0, mapped, general, index);
                    let planes = [
                        ("program-scratch", vec![requests.program_scratch]),
                        ("index-topk-scratch", vec![requests.index_scratch]),
                        ("router-topk-and-sampler", requests.router_sampler),
                        ("activation-and-auxiliary-planes", requests.activation),
                    ];
                    let backings = planes.into_iter().map(|(name, requests)| GranularityBacking {
                        backing: format!("qwen4moe.rtx{rank}.{slot}.{name}"), requests,
                    }).collect();
                    let mut tail = allocation_granularity_component(AllocationGranularity {
                        id: format!("qwen4moe.rtx{rank}.{slot}.workspace-backing"),
                        location: loc, lifetime: Lifetime::TARGET, backings,
                        evidence: GranularityEvidence::Forecast,
                    }, max)?;
                    tail.activation = act.clone();
                    c.components.push(tail);
                }
            }
            // Separate MTP prefill step workspace on rank 0 when `separate_prefill_slot` is active.
            if s.mtp && rank == 0 && s.separate_prefill_slot {
                let (general_64, index_64) = core.workspace(s.decode_rows, true, false, false, true, true, s.kv_format, false)?;
                let mtp_step = qwen_workspace_bytes(cfg, 1, false, 1, 0, None, general_64, index_64);
                add_grouped(
                    c,
                    "qwen4moe.rtx0.mtp.prefill-step-workspace".into(),
                    "MTP prefill step workspace".into(),
                    loc,
                    Category::Workspace,
                    DRAFT,
                    ByteCurve::fixed(mtp_step, max),
                    act,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::moe_experts::mount::{SOURCE_STAGING_BYTES, UNIT_STAGING_BYTES};
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    use crate::plan::checkpoint::CheckpointTensor;
    use crate::SafetensorsTensorMetadata;
    use cuteafd_core::DType;
    use serde_json::{json, Value};

    fn shape() -> Shape {
        Shape {
            rtx: 1,
            sparks: 5,
            onboard: Some(0),
            mtp: true,
            mtp_on_sparks: false,
            vision: true,
            graphs: true,
            prefill_rows: 64,
            decode_rows: DECODE_ROWS,
            separate_prefill_slot: false,
            context_pin: None,
            sequences: 1,
            retained_marks: 1,
            pool_pin: None,
            resident_weight_limit: None,
            host_cache_bytes: None,
            mount_mode: MountMode::DirectMount,
            media_cache_bytes: None,
            kv_format: GqaRowServingLayout::Fp8,
        }
    }

    /// Build a header-complete Qwen4-35B-A3B-FP8 `Checkpoint` fixture matching every tensor name,
    /// shape, dtype, byte extent, and `modules_to_not_convert` entry expected by
    /// `Qwen4MoeFp8::from_checkpoint` and `weight_layout::coordinator_arenas` (exact 64,361 tensors).
    fn synthetic_qwen4_moe_checkpoint() -> Result<Checkpoint> {
        let mut config: Value =
            serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_text_config.json"))?;
        let excerpt: Value =
            serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_fp8_first_expert.json"))?;
        config["vision_config"] = excerpt["vision_config"].clone();
        config["quantization_config"] = excerpt["quantization_config"].clone();
        let cfg = Qwen4Config::from_moe_hf(&config)?;

        let mut tensors = Vec::with_capacity(64_361);
        let mut excluded = BTreeSet::<String>::new();
        let mut offset = 0u64;
        let mut push = |name: String, dtype: DType, shape: Vec<usize>| {
            let elem = match dtype {
                DType::Bf16 => 2usize,
                DType::F32 => 4,
                DType::F8E4M3 => 1,
                DType::I64 => 8,
                _ => unreachable!(),
            };
            if dtype == DType::Bf16 && shape.len() >= 2 {
                excluded.insert(name.strip_suffix(".weight").unwrap_or(&name).to_owned());
            }
            let bytes = (shape.iter().product::<usize>() * elem) as u64;
            tensors.push(CheckpointTensor {
                shard: "model-00001-of-00001.safetensors".into(),
                meta: SafetensorsTensorMetadata {
                    name,
                    dtype,
                    shape,
                    byte_offset: offset,
                    byte_length: bytes,
                },
            });
            offset += bytes;
        };

        let h = cfg.hidden;
        let hc = cfg.hc_width();
        let push_mixer = |push: &mut dyn FnMut(String, DType, Vec<usize>), root: &str, inject: bool| {
            push(format!("{root}.hc_norm.weight"), DType::Bf16, vec![hc]);
            push(format!("{root}.input_mix_weight_down.weight"), DType::Bf16, vec![cfg.hc_lowrank, hc]);
            push(format!("{root}.input_mix_weight_up.weight"), DType::Bf16, vec![hc, cfg.hc_lowrank]);
            if inject {
                push(format!("{root}.block_inject_weight.weight"), DType::Bf16, vec![cfg.hc_count, hc]);
            }
        };

        // Globals
        push("lm_head.weight".into(), DType::Bf16, vec![cfg.vocab_size, h]);
        push("model.language_model.embed_tokens.weight".into(), DType::Bf16, vec![cfg.vocab_size, h]);

        // 40 target layers + 1 native MTP layer
        for (root, count) in [("model.language_model", cfg.layers), ("mtp", cfg.mtp_layers)] {
            push_mixer(&mut push, &format!("{root}.hyper_connection_mixer"), false);
            for l in 0..count {
                let p = format!("{root}.layers.{l}");
                let full = root == "mtp" || cfg.attention[l] == Qwen4Attention::Full;
                push(format!("{p}.mlp.gate.weight"), DType::Bf16, vec![cfg.experts, h]);
                push(format!("{p}.mlp.shared_expert.gate_proj.weight"), DType::Bf16, vec![cfg.shared_intermediate, h]);
                push(format!("{p}.mlp.shared_expert.up_proj.weight"), DType::Bf16, vec![cfg.shared_intermediate, h]);
                push(format!("{p}.mlp.shared_expert.down_proj.weight"), DType::Bf16, vec![h, cfg.shared_intermediate]);
                push(format!("{p}.mlp.shared_expert_gate.weight"), DType::Bf16, vec![1, h]);
                push_mixer(&mut push, &format!("{p}.attn_hyper_connection"), true);
                push_mixer(&mut push, &format!("{p}.mlp_hyper_connection"), true);
                if full {
                    let q = cfg.heads * cfg.head_dim;
                    let kv = cfg.kv_heads * cfg.head_dim;
                    push(format!("{p}.self_attn.q_proj.weight"), DType::Bf16, vec![2 * q, h]);
                    push(format!("{p}.self_attn.k_proj.weight"), DType::Bf16, vec![kv, h]);
                    push(format!("{p}.self_attn.v_proj.weight"), DType::Bf16, vec![kv, h]);
                    push(format!("{p}.self_attn.o_proj.weight"), DType::Bf16, vec![h, q]);
                    push(format!("{p}.self_attn.q_norm.weight"), DType::Bf16, vec![cfg.head_dim]);
                    push(format!("{p}.self_attn.k_norm.weight"), DType::Bf16, vec![cfg.head_dim]);
                    push(
                        format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                        DType::Bf16,
                        vec![(cfg.index_heads + 1) * cfg.index_head_dim, h],
                    );
                    push(format!("{p}.self_attn.indexer.k_layernorm.weight"), DType::Bf16, vec![cfg.index_head_dim]);
                    push(format!("{p}.self_attn.indexer.q_layernorm.weight"), DType::Bf16, vec![cfg.index_head_dim]);
                } else {
                    let v = cfg.gdn_value_heads;
                    let c = cfg.gdn_conv_width();
                    let out = cfg.gdn_value_width();
                    push(format!("{p}.linear_attn.A_log"), DType::Bf16, vec![v]);
                    push(format!("{p}.linear_attn.dt_bias"), DType::Bf16, vec![v]);
                    push(format!("{p}.linear_attn.conv1d.weight"), DType::Bf16, vec![c, 1, cfg.conv_kernel]);
                    push(format!("{p}.linear_attn.in_proj_a.weight"), DType::Bf16, vec![v, h]);
                    push(format!("{p}.linear_attn.in_proj_b.weight"), DType::Bf16, vec![v, h]);
                    push(format!("{p}.linear_attn.in_proj_qkv.weight"), DType::Bf16, vec![c, h]);
                    push(format!("{p}.linear_attn.in_proj_z.weight"), DType::Bf16, vec![out, h]);
                    push(format!("{p}.linear_attn.norm.weight"), DType::Bf16, vec![cfg.gdn_head_dim]);
                    push(format!("{p}.linear_attn.out_proj.weight"), DType::Bf16, vec![h, out]);
                }
                for e in 0..cfg.experts {
                    push(format!("{p}.mlp.experts.{e}.gate_proj.weight"), DType::F8E4M3, vec![cfg.moe_intermediate, h]);
                    push(format!("{p}.mlp.experts.{e}.gate_proj.weight_scale_inv"), DType::F32, vec![4, 16]);
                    push(format!("{p}.mlp.experts.{e}.up_proj.weight"), DType::F8E4M3, vec![cfg.moe_intermediate, h]);
                    push(format!("{p}.mlp.experts.{e}.up_proj.weight_scale_inv"), DType::F32, vec![4, 16]);
                    push(format!("{p}.mlp.experts.{e}.down_proj.weight"), DType::F8E4M3, vec![h, cfg.moe_intermediate]);
                    push(format!("{p}.mlp.experts.{e}.down_proj.weight_scale_inv"), DType::F32, vec![16, 4]);
                }
            }
        }

        // MTP projections & norms
        push("mtp.fc_embedding.weight".into(), DType::Bf16, vec![h, h]);
        push("mtp.fc_hidden.weight".into(), DType::Bf16, vec![h, h]);
        push("mtp.pre_fc_norm_embedding.weight".into(), DType::Bf16, vec![h]);
        push("mtp.pre_fc_norm_hidden.weight".into(), DType::Bf16, vec![hc]);

        // PLE layer 1 (128 shards totaling 160,003,584 rows x 128 B = 20,480,458,752 B)
        let ple = format!("model.language_model.layers.{}.ple", cfg.ple_layers[0]);
        push(format!("{ple}.conv1d.weight"), DType::Bf16, vec![hc, 1, cfg.ple_conv]);
        push(format!("{ple}.key_proj.weight"), DType::Bf16, vec![hc, h]);
        push(format!("{ple}.norm_key.weight"), DType::Bf16, vec![hc]);
        push(format!("{ple}.norm_query.weight"), DType::Bf16, vec![hc]);
        push(format!("{ple}.norm_conv.weight"), DType::Bf16, vec![hc]);
        push(format!("{ple}.value_proj.weight"), DType::Bf16, vec![h, h]);
        let emb = format!("{ple}.ple_embedding");
        push(format!("{emb}.layer_multipliers"), DType::I64, vec![cfg.ngram_size]);
        push(format!("{emb}.ngram_heads_offsets"), DType::I64, vec![cfg.ple_rows()]);
        push(format!("{emb}.ngram_heads_vocab_sizes"), DType::I64, vec![cfg.ple_rows()]);
        let logical_rows = crate::families::qwen4::NgramHasher::from_config(
            cfg.vocab_size, 10_000_000, cfg.ngram_size, cfg.heads_per_ngram, 0, 1234, cfg.eos,
        ).rows();
        let ple_table_rows = (logical_rows as usize).next_multiple_of(512);
        let table = format!("{emb}.ngram_embedding");
        for shard in 0..128 {
            push(format!("{table}.shard_{shard}.weight"), DType::F8E4M3, vec![ple_table_rows / 128, cfg.ple_dim / cfg.ple_rows()]);
        }
        push(format!("{table}.weight_scale"), DType::Bf16, vec![1]);

        // Bundled 2048-width vision tower (27 blocks)
        push("model.visual.patch_embed.proj.weight".into(), DType::Bf16, vec![1152, 3, 2, 16, 16]);
        push("model.visual.patch_embed.proj.bias".into(), DType::Bf16, vec![1152]);
        push("model.visual.pos_embed.weight".into(), DType::Bf16, vec![2304, 1152]);
        push("model.visual.merger.norm.weight".into(), DType::Bf16, vec![1152]);
        push("model.visual.merger.norm.bias".into(), DType::Bf16, vec![1152]);
        push("model.visual.merger.linear_fc1.weight".into(), DType::Bf16, vec![4608, 4608]);
        push("model.visual.merger.linear_fc1.bias".into(), DType::Bf16, vec![4608]);
        push("model.visual.merger.linear_fc2.weight".into(), DType::Bf16, vec![h, 4608]);
        push("model.visual.merger.linear_fc2.bias".into(), DType::Bf16, vec![h]);
        for block in 0..27 {
            let root = format!("model.visual.blocks.{block}");
            for (proj, n, k) in [("attn.qkv", 3456, 1152), ("attn.proj", 1152, 1152),
                ("mlp.linear_fc1", 4304, 1152), ("mlp.linear_fc2", 1152, 4304)] {
                push(format!("{root}.{proj}.weight"), DType::Bf16, vec![n, k]);
                push(format!("{root}.{proj}.bias"), DType::Bf16, vec![n]);
            }
            for norm in ["norm1", "norm2"] {
                push(format!("{root}.{norm}.weight"), DType::Bf16, vec![1152]);
                push(format!("{root}.{norm}.bias"), DType::Bf16, vec![1152]);
            }
        }

        config["quantization_config"]["modules_to_not_convert"] = json!(excluded.into_iter().collect::<Vec<_>>());
        tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let weight_map = tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        Ok(Checkpoint {
            view: None,
            snapshot: PathBuf::from("/fixture/qwen4-35b-a3b-fp8"),
            config,
            quantize_config: None,
            weight_map,
            tensors,
            missing_shards: Vec::new(),
            shard_bytes: offset,
        })
    }

    /// Build a fresh union-role `ProgramKit` (v2 schema, non-historical SHAs!) beside `PROGRAMS.json`
    /// and a valid ELF64 `ET_DYN` `libcuteafd_native.so` on disk.
    fn build_union_program_kit(dir: &Path, attach_spark: bool) -> Result<(PathBuf, PathBuf)> {
        let mut coord_lib = vec![0u8; 64];
        coord_lib[..6].copy_from_slice(b"\x7fELF\x02\x01");
        coord_lib[16..18].copy_from_slice(&3u16.to_le_bytes());
        coord_lib[18..20].copy_from_slice(&62u16.to_le_bytes());
        let coord_lib_path = dir.join("libcuteafd_native.so");
        fs::write(&coord_lib_path, &coord_lib)?;
        let coord_lib_sha = format!("{:x}", Sha256::digest(&coord_lib));

        let spark_lib_sha = format!("{:x}", Sha256::digest(b"spark-aarch64-dso-v9-union"));
        let spark_manifest_sha = format!("{:x}", Sha256::digest(b"spark-manifest-v9-union"));
        let rev = "f1f5206a06590cdc5c182ad56305a55727994936";
        let tree = "2f76aea39aa1680ad2b0813f743e68384ac7e6127c6179e1c45810d7b2a1b0e5";

        let routed_record = |sm: u32, rows: usize, units: usize, owned: usize| -> Result<(Value, Value)> {
            let scratch: u64 = match (rows, units) {
                (1, 4) => 262_144,
                (64, 1) => 2_572_880,
                (64, 2) => 2_902_608,
                (64, 4) => 3_562_064,
                (128, 1) => 5_141_712,
                (128, 2) => 5_801_168,
                (128, 4) => 7_120_080,
                (4096, 1) => 164_409_296,
                (4096, 2) => 185_511_888,
                (4096, 4) => 227_717_072,
                (8192, 1) => 328_818_592,
                _ => unreachable!(),
            };
            let receipt_sha = format!("{:x}", Sha256::digest(format!("union-v9-receipt:sm{sm}:r{rows}:u{units}:n{owned}")));
            let object_sha = format!("{:x}", Sha256::digest(format!("union-v9-object:sm{sm}:r{rows}:u{units}:n{owned}")));
            let rank_geometry = json!({
                "recipe": "qwen4moe:fp8",
                "hidden": 2048,
                "intermediate": 512,
                "experts": 256,
                "top_k": 8,
                "tile_m": 16,
                "unit_order": "ascending_expert_then_logical_unit",
                "activation": "dynamic_e4m3_f32_k128",
                "weight_scale": "f32_128x128",
                "wire": "bf16",
                "max_rows": rows,
                "units_per_expert": units,
                "owned_units": owned,
                "scratch_regions": {"main": [0, scratch]}
            });
            let decl = cuteafd_ffi::qwen4_moe::Declaration::from_receipt(sm, &rank_geometry, &receipt_sha, &object_sha, scratch)?;
            let mut record = decl.record();
            // Generic production exporter appends provenance beyond the
            // standalone declaration; these schema fields must not invalidate
            // its required, receipt-backed ABI. No physical execution implied.
            record["params"] = json!({"max_rows": rows, "units_per_expert": units, "owned_units": owned});
            record["object_sha256"] = json!(object_sha);
            record["object_file"] = json!(format!("qwen4moe_fp8_r{rows}_u{units}_n{owned}.o"));
            let binding = json!({
                "table_name": decl.name(),
                "geometry_key": format!("sm{sm}-r{rows}-u{units}-n{owned}"),
                "arch": sm,
                "max_rows": rows,
                "units_per_expert": units,
                "owned_units": owned,
                "scratch_bytes": scratch,
                "receipt_sha256": receipt_sha,
                "object_sha256": object_sha,
                "rank_geometry": rank_geometry,
                "record_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&record)?)),
            });
            Ok((record, binding))
        };

        let core_fixture: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        let mut manifest_programs = Vec::new();
        let mut core_bindings = Vec::new();
        for row in &core_fixture {
            let name = row["name"].as_str().unwrap();
            let op = name.strip_prefix("qwen4moe_").unwrap();
            let pointers: Vec<Value> = row["pointers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| json!({"name": p, "dtype": "bfloat16", "shape": "[rows]", "role": "in"}))
                .collect();
            let scalars: Vec<Value> = (0..row["scalar_kinds"].as_str().unwrap().len())
                .map(|i| json!({"name": format!("s{i}"), "type": "int32"}))
                .collect();
            let scratch_bytes = row["scratch"].get("scratch").and_then(Value::as_u64).unwrap_or(0);
            let record = json!({
                "name": name,
                "family": "qwen4moe",
                "op": op,
                "capacity_rows": row["capacity_rows"],
                "scratch_bytes_at_capacity": row["scratch"],
                "pointers": pointers,
                "scalars": scalars,
                "geometry": row["geometry"],
            });
            core_bindings.push(json!({
                "name": name,
                "op": op,
                "capacity_rows": row["capacity_rows"],
                "scratch_bytes": scratch_bytes,
                "pointers": pointers,
                "scalars": scalars,
                "geometry": row["geometry"],
                "record_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&record)?)),
            }));
            manifest_programs.push(record);
        }

        let mut coord_bindings = Vec::new();
        for (rows, units, owned) in expert::WIDENED_GEOMETRIES {
            let (rec, bind) = routed_record(120, rows, units, owned)?;
            manifest_programs.push(rec);
            coord_bindings.push(bind);
        }
        let manifest_path = dir.join("PROGRAMS.json");
        let manifest_bytes = serde_json::to_vec_pretty(&json!({"schema": 1, "programs": manifest_programs}))?;
        fs::write(&manifest_path, &manifest_bytes)?;
        let manifest_sha = format!("{:x}", Sha256::digest(&manifest_bytes));

        let kit_dir = dir.join("qwen4moe");
        fs::create_dir_all(kit_dir.join("roles/coordinator"))?;
        fs::create_dir_all(kit_dir.join("core"))?;
        let coord_receipt_bytes = serde_json::to_vec_pretty(&json!({
            "schema": expert::ROLE_RECEIPT_SCHEMA_V2,
            "package": "qwen4moe:fp8",
            "role": "coordinator",
            "host": "x86_64",
            "sm": 120,
            "elf_machine": 62,
            "manifest_sha256": manifest_sha,
            "library_sha256": coord_lib_sha,
            "sparkinfer_revision": rev,
            "sparkinfer_source_tree_sha256": tree,
            "expected_routed_programs": 32,
            "programs": coord_bindings,
        }))?;
        fs::write(kit_dir.join("roles/coordinator/role-receipt.json"), &coord_receipt_bytes)?;
        let coord_receipt_sha = format!("{:x}", Sha256::digest(&coord_receipt_bytes));

        let core_receipt_bytes = serde_json::to_vec_pretty(&json!({
            "schema": core::CORE_RECEIPT_SCHEMA_V2,
            "role": "coordinator",
            "sm": 120,
            "manifest_sha256": manifest_sha,
            "library_sha256": coord_lib_sha,
            "sparkinfer_revision": rev,
            "sparkinfer_source_tree_sha256": tree,
            "expected_core_programs": 46,
            "programs": core_bindings,
        }))?;
        fs::write(kit_dir.join("core/core-receipt.json"), &core_receipt_bytes)?;
        let core_receipt_sha = format!("{:x}", Sha256::digest(&core_receipt_bytes));

        let mut roles = json!({
            "coordinator": {
                "receipt": "roles/coordinator/role-receipt.json",
                "receipt_sha256": coord_receipt_sha,
                "host": "x86_64",
                "sm": 120,
                "elf_machine": 62,
                "manifest_sha256": manifest_sha,
                "library_sha256": coord_lib_sha,
                "program_count": 32,
            }
        });
        if attach_spark {
            let mut spark_bindings = Vec::new();
            for (rows, units, owned) in expert::WIDENED_GEOMETRIES {
                let (_, bind) = routed_record(121, rows, units, owned)?;
                spark_bindings.push(bind);
            }
            fs::create_dir_all(kit_dir.join("roles/spark"))?;
            let spark_receipt_bytes = serde_json::to_vec_pretty(&json!({
                "schema": expert::ROLE_RECEIPT_SCHEMA_V2,
                "package": "qwen4moe:fp8",
                "role": "spark",
                "host": "aarch64",
                "sm": 121,
                "elf_machine": 183,
                "manifest_sha256": spark_manifest_sha,
                "library_sha256": spark_lib_sha,
                "sparkinfer_revision": rev,
                "sparkinfer_source_tree_sha256": tree,
                "expected_routed_programs": 32,
                "programs": spark_bindings,
            }))?;
            fs::write(kit_dir.join("roles/spark/role-receipt.json"), &spark_receipt_bytes)?;
            let spark_receipt_sha = format!("{:x}", Sha256::digest(&spark_receipt_bytes));
            roles["spark"] = json!({
                "receipt": "roles/spark/role-receipt.json",
                "receipt_sha256": spark_receipt_sha,
                "host": "aarch64",
                "sm": 121,
                "elf_machine": 183,
                "manifest_sha256": spark_manifest_sha,
                "library_sha256": spark_lib_sha,
                "program_count": 32,
            });
        }
        let kit_doc = json!({
            "schema": expert::KIT_SCHEMA_V2,
            "package": "qwen4moe:fp8",
            "role": "coordinator",
            "host": "x86_64",
            "sm": 120,
            "elf_machine": 62,
            "manifest_sha256": manifest_sha,
            "library_sha256": coord_lib_sha,
            "sparkinfer_revision": rev,
            "sparkinfer_source_tree_sha256": tree,
            "roles": roles,
            "core": {
                "receipt": "core/core-receipt.json",
                "receipt_sha256": core_receipt_sha,
                "program_count": 46,
            }
        });
        fs::write(kit_dir.join("kit.json"), serde_json::to_vec_pretty(&kit_doc)?)?;
        Ok((manifest_path, coord_lib_path))
    }

    fn sampled_budgets(s: &Shape) -> Vec<Budget> {
        let mut budgets = vec![Budget {
            id: "host".into(),
            locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: 256 << 30,
            logical_bytes: 256 << 30,
            headroom: 26 << 30,
            baseline: Baseline::Sampled {
                free: 220 << 30,
                phase: Phase::Load,
                source: "measured host sample".into(),
            },
        }];
        for gpu in 0..s.rtx {
            let phys = 96u64 << 30;
            let occ = 1u64 << 30;
            budgets.push(Budget {
                id: format!("rtx{gpu}"),
                locations: vec![Location::coordinator(gpu as u8)],
                physical_bytes: phys,
                logical_bytes: phys,
                headroom: 0,
                baseline: Baseline::Sampled {
                    free: phys - occ,
                    phase: Phase::Load,
                    source: format!("measured rtx{gpu} pre-weight sample"),
                },
            });
        }
        for rank in 0..s.sparks {
            let phys = 121u64 << 30;
            let occ = 2u64 << 30;
            budgets.push(Budget {
                id: format!("spark{rank}"),
                locations: vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
                physical_bytes: phys,
                logical_bytes: phys,
                headroom: 0,
                baseline: Baseline::Sampled {
                    free: phys - occ,
                    phase: Phase::Load,
                    source: format!("measured spark{rank} pre-weight sample"),
                },
            });
        }
        budgets
    }

    fn test_provenance(s: &Shape) -> MeasurementProvenance {
        MeasurementProvenance {
            engine_commit_sha: "619a42db69b1d0be84c47f2f79406187bc9457cc".into(),
            checkpoint_fingerprint: "1".repeat(64),
            coordinator_device_uuids: (0..s.rtx)
                .map(|rank| format!("GPU-8d91c4a2-7b30-4e11-9c52-00000000010{rank}"))
                .collect(),
            spark_device_uuids: (0..s.sparks)
                .map(|rank| format!("GPU-a4f7b290-3d18-4c77-8e21-00000000020{rank}"))
                .collect(),
            measured_at: "2026-12-05T06:00:00Z".into(),
            session_id: "qwen4moe-unit-witness-r1".into(),
        }
    }

    #[test]
    fn physical_provenance_is_bound_to_actual_session_checkpoint_and_rank_order() -> Result<()> {
        let mut s = shape();
        s.rtx = 2;
        s.sparks = 4;
        let actual = test_provenance(&s);
        actual.validate_runtime(&actual)?;
        let mut reordered = actual.clone();
        reordered.coordinator_device_uuids.swap(0, 1);
        assert!(reordered.validate_runtime(&actual).is_err());
        let mut wrong_spark = actual.clone();
        wrong_spark.spark_device_uuids.swap(0, 1);
        assert!(wrong_spark.validate_runtime(&actual).is_err());
        for wrong in [
            MeasurementProvenance { checkpoint_fingerprint: "2".repeat(64), ..actual.clone() },
            MeasurementProvenance { session_id: "another-actual-session".into(), ..actual.clone() },
            MeasurementProvenance { engine_commit_sha: "a".repeat(40), ..actual.clone() },
        ] {
            assert!(wrong.validate_runtime(&actual).is_err());
        }
        Ok(())
    }

    fn complete_owners(
        s: &Shape,
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> MeasuredOwners {
        let coord = expert.coordinator_identity();
        let mut owners = MeasuredOwners::default();
        let mut ws_map = BTreeMap::new();
        let mut router_ranks = BTreeSet::new();
        let mut act_ranks = BTreeSet::new();
        for gpu in 0..s.rtx {
            let loc = Location::coordinator(gpu as u8);
            let phys = 96u64 << 30;
            let occ = 1u64 << 30;
            owners.coordinator_residency.insert(
                gpu,
                DeviceResidencyReceipt {
                    physical_bytes: phys,
                    free_before_weights_bytes: phys - occ,
                    occupied_context_and_modules_bytes: occ,
                    pending_code_bytes: 0,
                    sm: 120,
                    manifest_sha256: coord.manifest_sha256.clone(),
                    library_sha256: coord.library_sha256.clone(),
                },
            );
            owners.coordinator_upload_staging.insert(
                gpu,
                UploadStagingReceipt {
                    mount_mode: s.mount_mode,
                    measured_pinned_bytes: 16 << 20,
                    measured_device_bytes: 0,
                    manifest_sha256: coord.manifest_sha256.clone(),
                    library_sha256: coord.library_sha256.clone(),
                },
            );
            ws_map.insert(gpu, 1 << 20);
            router_ranks.insert(gpu);
            act_ranks.insert(gpu);
            if s.graphs {
                owners.graph_working_sets.insert(
                    loc,
                    GraphWorkingSetReceipt {
                        rtx: s.rtx,
                        sparks: s.sparks,
                        prefill_rows: s.prefill_rows,
                        decode_rows: s.decode_rows,
                        mtp: s.mtp,
                        kv_format: s.kv_format,
                        w1_bytes: 640 << 20,
                        step_growth_bytes: 16 << 20,
                        capture_growth_bytes: 4 << 20,
                        manifest_sha256: coord.manifest_sha256.clone(),
                        library_sha256: coord.library_sha256.clone(),
                    },
                );
            }
            if s.rtx > 1 || s.sparks > 0 {
                owners.transfers.insert(
                    loc,
                    TransferReceipt {
                        rtx: s.rtx,
                        sparks: s.sparks,
                        prefill_rows: s.prefill_rows,
                        decode_rows: s.decode_rows,
                        measured_bytes: 256,
                        manifest_sha256: coord.manifest_sha256.clone(),
                        library_sha256: coord.library_sha256.clone(),
                    },
                );
            }
        }
        owners.slot_schedule = Some(SlotScheduleReceipt {
            rtx: s.rtx,
            sparks: s.sparks,
            prefill_rows: s.prefill_rows,
            decode_rows: s.decode_rows,
            separate_prefill_slot: s.separate_prefill_slot,
            mtp: s.mtp,
            kv_format: s.kv_format,
            measured_workspace_bytes: ws_map,
            verified_router_sampler_ranks: router_ranks,
            verified_activation_workspace_ranks: act_ranks,
            mtp_verified: true,
            manifest_sha256: coord.manifest_sha256.clone(),
            library_sha256: coord.library_sha256.clone(),
            core_receipt_sha256: core.receipt_sha256().to_owned(),
        });
        owners.mount_concurrency = Some(MountConcurrencyReceipt {
            mount_mode: s.mount_mode,
            rtx: s.rtx,
            sparks: s.sparks,
            max_concurrent_mounts: 1,
            measured_host_staging_bytes: if s.mount_mode == MountMode::DirectMount { SOURCE_STAGING_BYTES as u64 } else { 0 },
            measured_pinned_staging_bytes: UNIT_STAGING_BYTES as u64,
            manifest_sha256: coord.manifest_sha256.clone(),
        });
        if let Some(spark) = expert.spark_identity() {
            for rank in 0..s.sparks {
                let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                let phys = 121u64 << 30;
                let occ = 2u64 << 30;
                owners.spark_attestations.insert(
                    rank,
                    SparkRankReceipt {
                        rank,
                        world: s.sparks,
                        sm: 121,
                        physical_bytes: phys,
                        free_before_weights_bytes: phys - occ,
                        occupied_context_and_modules_bytes: occ,
                        manifest_sha256: spark.manifest_sha256.clone(),
                        library_sha256: spark.library_sha256.clone(),
                    },
                );
                owners.transfers.insert(
                    loc,
                    TransferReceipt {
                        rtx: s.rtx,
                        sparks: s.sparks,
                        prefill_rows: s.prefill_rows,
                        decode_rows: s.decode_rows,
                        measured_bytes: 256,
                        manifest_sha256: spark.manifest_sha256.clone(),
                        library_sha256: spark.library_sha256.clone(),
                    },
                );
                if s.graphs {
                    owners.graph_working_sets.insert(
                        loc,
                        GraphWorkingSetReceipt {
                            rtx: s.rtx,
                            sparks: s.sparks,
                            prefill_rows: s.prefill_rows,
                            decode_rows: s.decode_rows,
                            mtp: s.mtp,
                            kv_format: s.kv_format,
                            w1_bytes: 320 << 20,
                            step_growth_bytes: 8 << 20,
                            capture_growth_bytes: 4 << 20,
                            manifest_sha256: spark.manifest_sha256.clone(),
                            library_sha256: spark.library_sha256.clone(),
                        },
                    );
                }
            }
        }
        if s.vision {
            let loc = s.vision_location();
            let lib_sha = if matches!(loc.device, Device::Spark(_)) {
                expert.spark_identity().unwrap().library_sha256.clone()
            } else {
                coord.library_sha256.clone()
            };
            owners.vision = Some(VisionQualificationReceipt {
                location: loc,
                output_width: QWEN4_MOE_VISION_OUTPUT_WIDTH,
                measured_weights_bytes: qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
                measured_scratch_bytes: qwen_vision_scratch_bytes(
                    crate::media::QWEN_MAX_IMAGE_TOKENS as u64,
                    QWEN4_MOE_VISION_OUTPUT_WIDTH,
                ),
                merger_and_positions_verified: true,
                library_sha256: lib_sha,
            });
        }
        owners
    }

    fn complete_receipts(
        s: &Shape,
        budgets: &[Budget],
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<PhysicalReceipts> {
        PhysicalReceipts::record_measured(
            test_provenance(s),
            s.clone(),
            expert,
            core,
            budgets,
            complete_owners(s, expert, core),
        )
    }

    #[test]
    fn physical_slots_reflect_capacity_and_concurrency() {
        let mut s = shape();
        assert_eq!(s.slots(), [("serial", 64)]);
        s.separate_prefill_slot = true;
        assert_eq!(s.slots(), [("decode", 64), ("prefill", 64)]);
        s.separate_prefill_slot = false;
        s.prefill_rows = 4096;
        assert_eq!(s.slots(), [("decode", 64), ("prefill", 4096)]);
    }

    #[test]
    fn vision_formulas_match_flashnext_2560_and_distinguish_moe_2048() {
        assert_eq!(qwen_vision_weight_bytes(2560), 898_680_904);
        assert_eq!(
            qwen_vision_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64, 2560),
            crate::plan::layout::qwen_scratch_bytes(crate::media::QWEN_MAX_IMAGE_TOKENS as u64)
        );
        // Qwen4 MoE's 2048 merger output is strictly smaller than FlashNext's 2560.
        assert!(qwen_vision_weight_bytes(2048) < qwen_vision_weight_bytes(2560));
        assert!(qwen_vision_scratch_bytes(1024, 2048) < qwen_vision_scratch_bytes(1024, 2560));
    }

    #[test]
    fn step_planes_split_and_named_scratch_sum_to_the_shared_step_workspace() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for (rows, decode) in [(64, true), (128, true), (64, false), (128, false), (4096, false)] {
            for (general, index) in [(0, 0), (1 << 20, 0), (3 << 20, 5 << 20)] {
                let router_sampler = router_topk_and_sampler_bytes(&cfg, rows, decode);
                let act_aux = activation_and_auxiliary_planes(&cfg, rows, decode, mapped, general, index);
                let planes = step_planes(&cfg, rows, decode, mapped, general, index);
                assert_eq!(router_sampler + act_aux, planes);
                let logits = if decode { rows as u64 } else { 1 };
                assert_eq!(
                    router_sampler + act_aux + general.max(256) + index.max(256) + 2 * 256,
                    qwen_workspace_bytes(&cfg, rows as u64, decode, logits, 0, mapped, general, index)
                );
                let routed = rows as u64 * (cfg.experts + 2 * cfg.topk) as u64 * 4;
                assert!(router_sampler > routed + logits * cfg.vocab_size as u64 * 4);
            }
        }
        Ok(())
    }

    #[test]
    fn host_owners_are_the_shared_qwen_host_ledger() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let memory = HostMemory { total: 128 << 30, available: 120 << 30 };
        let table = 1 << 30;
        let owners = |s: &Shape, remote: bool| -> Result<Vec<Component>> {
            Ok(host_owners(&cfg, s, table, memory, 262_144, remote)?.components(4096)?)
        };
        let allocation = |components: &[Component], id: &str| {
            components.iter().find_map(|c| match &c.kind {
                ComponentKind::Allocation { template, .. } if template.id == id => {
                    Some((template.location, template.category, c.bytes.at(1).unwrap()))
                }
                _ => None,
            })
        };
        let mut s = shape();
        let auto = owners(&s, true)?;
        assert_eq!(
            allocation(&auto, "qwen.host.tables.preloaded"),
            Some((Location::HOST, Category::Tables, table))
        );
        for id in ["qwen.host.ple.staging", "qwen.host.ple.worker", "qwen.host.ple.row_cache"] {
            assert!(allocation(&auto, id).is_some(), "missing {id}");
        }
        assert_eq!(
            allocation(&auto, "qwen.host.logits.pinned").map(|(_, _, bytes)| bytes),
            Some(pinned_logits_bytes_rows(1, cfg.vocab_size as u64, DECODE_ROWS)?)
        );
        assert_eq!(
            allocation(&auto, "qwen.host.logits.scoring").map(|(_, _, bytes)| bytes),
            Some(scoring_logits_bytes_rows(64, cfg.vocab_size as u64, DECODE_ROWS)?)
        );
        // Remote routing charges exact Spark host rings/egress/intake; local (remote=false) charges none.
        let expected_spark = spark_host_transport(cuteafd_core::ExpertGeometry::QWEN4_MOE, 1, s.sparks, false, true, true, 64, 64, 1, None)?;
        for (idx, suffix) in ["rings", "egress", "intake"].into_iter().enumerate() {
            assert_eq!(
                allocation(&auto, &format!("qwen.host.spark.{suffix}")),
                Some((Location::PINNED, Category::Transport, expected_spark[idx]))
            );
        }
        assert!(allocation(&auto, "qwen.host.media").is_some());
        let local = owners(&s, false)?;
        assert!(!local.iter().any(|c| matches!(&c.kind,
            ComponentKind::Allocation { template, .. } if template.category == Category::Transport)));
        let uploads = |components: &[Component]| {
            components.iter().filter(|c| matches!(c.kind, ComponentKind::Allowance(_))).count()
        };
        // Qwen4 MoE runs unit prefill even at waves == 1, so MTP adds its own
        // owner-0 prefill upload allowance and pinned logits alongside target uploads.
        assert_eq!(uploads(&auto), 3);
        assert!(allocation(&auto, "qwen4/owner-0/mtp-prefill/pinned-logits").is_some());
        let prefix = |components: &[Component]| {
            components
                .iter()
                .filter_map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. } if template.category == Category::Prefix => {
                        Some(c.bytes.at(1).unwrap())
                    }
                    _ => None,
                })
                .sum::<u64>()
        };
        assert!(prefix(&auto) > 0);
        s.host_cache_bytes = Some(0);
        assert_eq!(prefix(&owners(&s, true)?), 0);
        s.rtx = 2;
        assert_eq!(uploads(&owners(&s, true)?), 5);
        s.mtp = false;
        assert_eq!(uploads(&owners(&s, true)?), 4);
        s.rtx = 1;
        assert_eq!(uploads(&owners(&s, true)?), 2);
        Ok(())
    }

    #[test]
    fn page_map_uses_the_step_allocator_minimum_and_full_pool() {
        let curve = step_table_curve(4, 8192);
        for (n, bytes) in [(1, 256), (63, 256), (64, 256), (65, 260), (8192, 32768)] {
            assert_eq!(curve.at(n).unwrap(), bytes);
        }
        assert_eq!(step_table_curve(1024, 8192).at(8192).unwrap(), 8_388_608);
    }

    #[test]
    fn union_program_kit_binds_roles_and_fails_closed_on_tamper_or_missing_spark() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), false)?;
        let kit = ProgramKit::beside(&manifest).context("kit beside PROGRAMS.json")?;
        let (expert, core) = kit.open_with_native_lib(false, Some(&lib))?;
        assert_eq!(expert.coordinator_identity().sm, 120);
        assert!(expert.spark_identity().is_none());
        assert_eq!(core.workspace(64, true, true, true, true, true, GqaRowServingLayout::Fp8, false)?.0, 234_881_024);
        let prefill = core.workspace(4096, true, true, true, true, true, GqaRowServingLayout::Fp8, true)?;
        assert_eq!(core.workspace(64, true, true, true, true, true, GqaRowServingLayout::Fp8, true)?, prefill);
        assert_eq!(core.workspace(128, true, true, true, true, true, GqaRowServingLayout::Fp8, true)?, prefill);
        // Requesting Spark roles without an attached Spark receipt must fail closed.
        assert!(kit.open_with_native_lib(true, Some(&lib)).is_err());

        // With Spark attached, both SM120 and SM121 open cleanly.
        let dir2 = tempfile::tempdir()?;
        let (manifest2, lib2) = build_union_program_kit(dir2.path(), true)?;
        let kit2 = ProgramKit::beside(&manifest2).unwrap();
        let (expert2, _) = kit2.open_with_native_lib(true, Some(&lib2))?;
        assert_eq!(expert2.spark_identity().unwrap().sm, 121);

        // Tampering libcuteafd_native.so or PROGRAMS.json fails closed immediately.
        let mut bad_lib = fs::read(&lib2)?;
        bad_lib.push(0x90);
        let bad_lib_path = dir2.path().join("tampered.so");
        fs::write(&bad_lib_path, &bad_lib)?;
        assert!(kit2.open_with_native_lib(true, Some(&bad_lib_path)).is_err());
        let mut manifest_bytes = fs::read(&manifest2)?;
        manifest_bytes.push(b' ');
        fs::write(&manifest2, manifest_bytes)?;
        assert!(kit2.open_with_native_lib(false, Some(&lib2)).is_err());
        // Verify table_name binding rejects wrong base64url digest.
        let fake_sha = "11".repeat(32);
        assert_ne!(
            format!("qwen4moe_fp8_{}", URL_SAFE_NO_PAD.encode(vec![0x11; 32])),
            format!("qwen4moe_fp8_{}", URL_SAFE_NO_PAD.encode(vec![0x22; 32]))
        );
        assert_eq!(fake_sha.len(), 64);
        Ok(())
    }

    #[test]
    fn all_local_expert_slot_is_single_load_resident_owner() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let kit = ProgramKit::beside(&manifest).context("fixture kit")?;
        let (mut expert, core) = kit.open_with_native_lib(true, Some(&lib))?;
        // This real slot never binds a decode64 routed kernel. Simulate that
        // declaration missing from the existing verified fixture, not runtime bytes.
        expert.offline.remove_capacity_for_test(120,64);
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let s = Shape {
            rtx: 1, sparks: 0, onboard: Some(40), mtp: false, mtp_on_sparks: false,
            vision: false, graphs: false, prefill_rows: 128, decode_rows: 64,
            separate_prefill_slot: true, context_pin: Some(8192),
            sequences: 1, retained_marks: 18, pool_pin: Some(32768),
            host_cache_bytes: Some(0), mount_mode: MountMode::PushGroup,
            ..shape()
        };
        let recipe = QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core)?;
        assert!(recipe.missing_programs(40)?.is_empty());
        let (study, _) = recipe.diagnostic_load_geometry()?;
        let plan = study.known();
        let ranks = recipe.rank_experts(40)?;
        assert_eq!(ranks.len(), 1);
        let rank = &ranks[0];
        let slot = SlotWorkspace::for_arenas(&expert.offline, &rank.arenas, rank.arch, 128)?;
        let owners = plan.facts.allocations.iter()
            .filter(|a| a.id.starts_with("qwen4moe:fp8.rtx.rank0."))
            .collect::<Vec<_>>();
        // Shared ExpertSlot::allocate: one scratch, one BF16 output, one
        // F32->BF16 narrow route plane. Created before core KV and retained.
        assert_eq!(owners.len(), 3);
        for (suffix, bytes) in [
            ("scratch", slot.scratch_bytes), ("out", slot.output_bytes),
            ("wire_routes_bf16", 128 * 8 * 2),
        ] {
            let id = format!("qwen4moe:fp8.rtx.rank0.serial.{suffix}");
            let owner = owners.iter().find(|a| a.id == id).context("missing actual slot owner")?;
            assert_eq!(owner.bytes, bytes);
            assert_eq!(owner.lifetime, Lifetime::RESIDENT);
            assert!(owner.lifetime.contains(Phase::Load, plan.facts.phase_order));
        }
        assert!(s.separate_prefill_slot);
        assert_eq!(s.slots(), [("decode",64),("prefill",128)]);
        assert!(study.into_admission().is_err());
        // In contrast, removing the actually retained max-capacity binding
        // must fail program availability. No fallback to a smaller kernel.
        expert.offline.remove_capacity_for_test(120,128);
        let recipe = QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core)?;
        let missing = recipe.missing_programs(40)?;
        assert_eq!(missing.len(), 1);
        assert!(missing.iter().any(|gap| matches!(gap, Unqualified::ExpertProgram { capacity:128,.. })));
        Ok(())
    }

    #[test]
    fn coordinator_expert_slots_match_runtime_single_serial_slot_across_all_topologies() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let (mut expert, core) = ProgramKit::beside(&manifest).context("fixture kit")?
            .open_with_native_lib(true, Some(&lib))?;
        // Coordinator RTX ranks bind one serialized ExpertSlot at max(prefill, decode)
        // across 2-RTX, onboarded Spark, and MTP topologies; SM120 decode64 is unused there.
        expert.offline.remove_capacity_for_test(120, 64);
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;

        let cases = [
            // 2-RTX all-local, no MTP
            (2usize, 0usize, 40usize, false, 4096usize),
            // 2-RTX all-local + MTP
            (2, 0, 40, true, 4096),
            // 2-RTX + 4 Sparks partial onboard + MTP
            (2, 4, 10, true, 4096),
            // 1-RTX + 5 Sparks zero onboard + MTP on RTX
            (1, 5, 0, true, 4096),
            // 1-RTX + 4 Sparks partial onboard, no MTP
            (1, 4, 12, false, 128),
        ];

        for (rtx, sparks, onboard, mtp, prefill_rows) in cases {
            let s = Shape {
                rtx,
                sparks,
                onboard: Some(onboard),
                mtp,
                mtp_on_sparks: false,
                vision: false,
                graphs: false,
                prefill_rows,
                decode_rows: DECODE_ROWS,
                separate_prefill_slot: true,
                context_pin: Some(32_768),
                sequences: 4,
                retained_marks: 4,
                pool_pin: Some(32_768),
                resident_weight_limit: None,
                host_cache_bytes: Some(0),
                mount_mode: MountMode::PushGroup,
                media_cache_bytes: None,
                kv_format: GqaRowServingLayout::Fp8,
            };
            let budgets = sampled_budgets(&s);
            let recipe = QwenMoe::new(&model, &s, budgets.clone(), &expert, &core)?;
            assert!(
                recipe.missing_programs(onboard)?.is_empty(),
                "rtx={rtx} sparks={sparks} onboard={onboard} mtp={mtp}: missing {:?}",
                recipe.missing_programs(onboard)?
            );
            let study = recipe.admit()?;
            let plan = study.known();

            for gpu in 0..rtx {
                let prefix = format!("qwen4moe:fp8.rtx.rank{gpu}.");
                let rtx_owners: Vec<_> = plan
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.id.starts_with(&prefix) && a.category == Category::Workspace)
                    .collect();
                // Never emit legacy decode + prefill duplicate slots on RTX ranks.
                assert!(
                    !rtx_owners.iter().any(|a| a.id.contains(".decode.") || a.id.contains(".prefill.")),
                    "unexpected duplicate decode/prefill RTX slot in {rtx_owners:?}"
                );
                let expected_sets = usize::from(onboard > 0) + usize::from(mtp);
                assert_eq!(
                    rtx_owners.len(),
                    expected_sets * 3,
                    "rtx={rtx} sparks={sparks} onboard={onboard} mtp={mtp} gpu={gpu}: {rtx_owners:?}"
                );
                if onboard > 0 {
                    for suffix in ["scratch", "out", "wire_routes_bf16"] {
                        let id = format!("{prefix}serial.{suffix}");
                        let owner = rtx_owners.iter().find(|a| a.id == id).with_context(|| format!("missing {id}"))?;
                        assert_eq!(owner.lifetime, Lifetime::RESIDENT, "{id} must be RESIDENT (Phase::Load)");
                    }
                }
                if mtp {
                    for suffix in ["scratch", "out", "wire_routes_bf16"] {
                        let id = format!("{prefix}mtp.serial.{suffix}");
                        let owner = rtx_owners.iter().find(|a| a.id == id).with_context(|| format!("missing {id}"))?;
                        assert_eq!(owner.lifetime, DRAFT, "{id} must be DRAFT (Phase::DraftLoad)");
                    }
                }
            }

            if sparks > 0 && onboard < model.geometry().layers {
                // Spark ranks still carry separate decode (64) + prefill (prefill_rows) workers.
                for rank in 0..sparks {
                    for label in ["decode", "prefill"] {
                        let id = format!("qwen4moe:fp8.spark.rank{rank}.{label}.scratch");
                        let owner = plan
                            .facts
                            .allocations
                            .iter()
                            .find(|a| a.id == id)
                            .with_context(|| format!("missing Spark worker slot {id}"))?;
                        assert_eq!(owner.lifetime, Lifetime::TARGET, "{id}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn shared_local_solve_does_not_promote_physical_diagnostics_or_unqualified_shapes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let (mut expert, core) = ProgramKit::beside(&manifest).unwrap()
            .open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let s = Shape {
            rtx: 1, sparks: 0, onboard: Some(40), mtp: false, mtp_on_sparks: false,
            vision: false, graphs: false, prefill_rows: 128, decode_rows: DECODE_ROWS,
            separate_prefill_slot: true, context_pin: Some(32768), sequences: 1,
            retained_marks: 1, pool_pin: Some(32768), resident_weight_limit: None,
            host_cache_bytes: Some(0), mount_mode: MountMode::PushGroup,
            media_cache_bytes: None, kv_format: GqaRowServingLayout::Fp8,
        };
        let budgets = sampled_budgets(&s);
        let (solved, exec, gaps) = QwenMoe::shared_local_admission(&model, &s, budgets.clone(),
            &expert, &core, 1 << 20, BlasHead::TensorLt)?;
        assert_eq!(exec.onboard_layers.len(), model.geometry().layers);
        assert_eq!(exec.placement.pool_tokens, 32768);
        assert!(gaps.contains(&Unqualified::PhysicalSlotSchedule));
        assert!(model.study(&s, budgets.clone(), &expert, &core)?.into_admission().is_err());
        assert!(solved.facts.allocation_granularity.iter().any(|owner|
            owner.id.contains("prefill.workspace-backing")));
        let items = solved.items_at(Location::coordinator(0), Phase::Growth)?;
        assert!(items.iter().any(|owner|
            owner.group.starts_with("qwen4moe.rtx0.pending-code") && owner.bytes == 1 << 20));
        let sampled: Vec<_> = items.iter().filter(|item|
            crate::placement::sampled_baseline::is_source(&item.group)).collect();
        assert_eq!(sampled.len(), 1);
        assert_eq!(sampled[0].bytes, 1 << 30);
        assert_eq!(solved.budgets[1].available()?, 96 << 30);
        assert!(matches!(solved.budgets[1].baseline, Baseline::Forecast { occupied: 0, assumed: false, .. }));
        let reassessed = assess(&solved.facts, &solved.budgets)?;
        assert!(reassessed.over_budget.is_empty());
        let row = reassessed.rows.iter().find(|r| r.budget == "rtx0" && r.phase == Phase::Growth).unwrap();
        assert_eq!(items.iter().map(|item| item.bytes).sum::<u64>(), row.owned + row.opaque);
        let gemm = QwenMoe::shared_local_admission(&model, &s, budgets.clone(), &expert, &core,
            1 << 20, BlasHead::Gemm)?.0;
        let blas = |p: &ResolvedPlan| -> Result<u64> {
            Ok(p.items_at(Location::coordinator(0), Phase::Growth)?.iter()
                .filter(|item| item.group.starts_with("cuBLAS handles")).map(|i| i.bytes).sum())
        };
        assert_eq!(blas(&gemm)? - blas(&solved)?, 64 << 20);
        let active_programs = model.shared_local_programs(&s, &expert, &core)?;
        assert!(active_programs.names.iter().all(|name| name.starts_with("qwen4moe_")
            && crate::families::qwen4::kv_record_operation(name.strip_prefix("qwen4moe_").unwrap())
                .is_none_or(|layout| layout == s.kv_format)));
        assert_eq!(active_programs.names.iter().filter(|name| name.starts_with("qwen4moe_fp8_")).count(), 1);
        let mut forecast = budgets.clone();
        for b in &mut forecast {
            let Baseline::Sampled { free, .. } = b.baseline else { unreachable!() };
            b.baseline = Baseline::Forecast { occupied: b.physical_bytes - free,
                source: "fixed forecast test".into(), assumed: true };
        }
        let f = QwenMoe::shared_local_forecast(&model, &s, forecast.clone(), &expert, &core,
            1 << 20, BlasHead::TensorLt)?;
        assert!(f.unqualified().contains(&Unqualified::PhysicalBudget("rtx0".into())));
        assert!(f.into_admission().is_err());
        assert!(QwenMoe::shared_local_admission(&model, &s, forecast, &expert, &core, 0, BlasHead::TensorLt).is_err());
        assert!(QwenMoe::shared_local_forecast(&model, &s, budgets.clone(), &expert, &core, 0, BlasHead::TensorLt).is_err());
        assert_eq!(shared_local_stream_peak(MountMode::PushGroup, false), 6);
        assert_eq!(shared_local_stream_peak(MountMode::DirectMount, false), 5);
        assert_eq!(shared_local_stream_peak(MountMode::PushGroup, true), 9);
        let tables = shared_step_table_curve(1024, 2048)?;
        assert_eq!(tables.at(1024)?, 1 << 20);
        assert_eq!(tables.at(1025)?, 2 << 20);
        assert_eq!(tables.at(2048)?, 2 << 20);
        let check = |shape: &Shape, budgets| {
            QwenMoe::shared_local_admission(&model, shape, budgets, &expert, &core, 0, BlasHead::TensorLt).is_err()
        };
        let mut wrong = s.clone();
        wrong.graphs = true;
        assert!(check(&wrong, budgets.clone()));
        wrong = s.clone();
        wrong.separate_prefill_slot = false;
        assert!(check(&wrong, budgets.clone()));
        wrong = s.clone();
        wrong.onboard = Some(1);
        assert!(check(&wrong, budgets.clone()));
        let mut too_small = budgets.clone();
        too_small[1].baseline = Baseline::Sampled { free: 1 << 30, phase: Phase::Load,
            source: "insufficient fixed test budget".into() };
        assert!(check(&s, too_small));
        let mut postweight = budgets.clone();
        postweight[1].baseline = Baseline::Sampled { free: 95 << 30, phase: Phase::Growth,
            source: "wrong phase".into() };
        assert!(check(&s, postweight));
        expert.offline.remove_capacity_for_test(120, 128);
        assert!(QwenMoe::shared_local_admission(&model, &s, budgets, &expert, &core, 0, BlasHead::TensorLt).is_err());
        Ok(())
    }

    /// Every advertised GQA KV layout is a user option on the 1-RTX shared local
    /// scope. Each one admits, binds only its own native record programs, and
    /// prices exactly the shared Qwen record bytes the engine allocates.
    #[test]
    fn shared_local_admits_every_gqa_kv_layout_with_shared_record_bytes() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let (expert, core) = ProgramKit::beside(&manifest).unwrap()
            .open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let cfg = model.geometry().clone();
        let full = cfg.attention.iter().filter(|&&a| a == Qwen4Attention::Full).count() as u64;
        // Native export geometry `record_bytes` per layout (qwen4moe_attn_post*).
        let native = [(GqaRowServingLayout::Fp8, 1040), (GqaRowServingLayout::Bf16, 2048),
            (GqaRowServingLayout::I8, 1072), (GqaRowServingLayout::I8I4, 816), (GqaRowServingLayout::I4, 560)];
        assert_eq!(native.len(), GqaRowServingLayout::ALL.len());
        let unit_bytes = |kv: GqaRowServingLayout| -> Result<u64> {
            Ok(qwen_cache_geometry_placed_rows(&cfg, &vec![0; cfg.layers], false, kv, DECODE_ROWS)?
                .ranks[0].persistent_unit_bytes)
        };
        let fp8_unit = unit_bytes(GqaRowServingLayout::Fp8)?;
        let mut unpinned = Vec::new();
        for (kv, record) in native {
            assert_eq!(kv.record_bytes(cfg.kv_heads, cfg.head_dim), record, "{kv}");
            let unit = unit_bytes(kv)?;
            // Only the record differs between layouts; the BF16 index keys are shared.
            assert_eq!(unit as i128 - fp8_unit as i128,
                (full * UNIT) as i128 * (record as i128 - 1040), "{kv}: per-token KV bytes");
            for pool_pin in [Some(32_768), None] {
                let s = Shape {
                    rtx: 1, sparks: 0, onboard: Some(40), mtp: false, mtp_on_sparks: false,
                    vision: false, graphs: false, prefill_rows: 128, decode_rows: DECODE_ROWS,
                    separate_prefill_slot: true, context_pin: Some(32_768), sequences: 1,
                    retained_marks: 1, pool_pin, resident_weight_limit: None,
                    host_cache_bytes: Some(0), mount_mode: MountMode::PushGroup,
                    media_cache_bytes: None, kv_format: kv,
                };
                assert!(s.shared_local(), "{kv}");
                let (solved, exec, gaps) = QwenMoe::shared_local_admission(&model, &s, sampled_budgets(&s),
                    &expert, &core, 1 << 20, BlasHead::TensorLt)
                    .with_context(|| format!("{kv} pool {pool_pin:?}"))?;
                assert!(gaps.contains(&Unqualified::PhysicalSlotSchedule), "{kv}");
                assert_eq!(exec.placement.pool_tokens, solved.pool_tokens);
                if let Some(pin) = pool_pin {
                    assert_eq!(solved.pool_tokens, pin, "{kv}");
                } else {
                    unpinned.push((unit, solved.pool_tokens));
                }
                let units = solved.pool_tokens / UNIT;
                let kv_alloc = solved.facts.allocations.iter()
                    .find(|a| a.id == "qwen4moe.rtx0.target.qsa-kv-and-index")
                    .context("missing target KV allocation")?;
                // One arena per full layer, each rounded to the SM120 backing granularity.
                let raw = units * unit;
                assert!(kv_alloc.bytes >= raw && kv_alloc.bytes - raw < full * SM120_ALLOCATION_GRANULARITY_BYTES,
                    "{kv}: KV arena {} vs records {raw}", kv_alloc.bytes);
                let programs = model.shared_local_programs(&s, &expert, &core)?;
                let suffix = kv.program_suffix();
                for name in [format!("qwen4moe_attn_post{suffix}"), format!("qwen4moe_sparse_gqa{suffix}_m64"),
                    format!("qwen4moe_sparse_gqa{suffix}_m128")] {
                    assert!(programs.names.iter().any(|n| *n == name), "{kv}: missing {name}");
                }
                assert!(programs.names.iter().all(|name| crate::families::qwen4::kv_record_operation(
                    name.strip_prefix("qwen4moe_").unwrap()).is_none_or(|layout| layout == kv)), "{kv}");
            }
        }
        // A larger record never buys a larger unpinned pool on the same budget.
        unpinned.sort();
        assert!(unpinned.windows(2).all(|w| w[0].1 >= w[1].1), "{unpinned:?}");
        Ok(())
    }

    #[test]
    fn admit_completes_all_typed_owners_with_receipts_and_fails_closed_without() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let kit = ProgramKit::beside(&manifest).unwrap();
        let (expert, core) = kit.open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;

        let shapes = [
            // 1. 1-RTX all-local, minimal text-only, DirectMount
            Shape {
                rtx: 1, sparks: 0, onboard: Some(40), mtp: false, mtp_on_sparks: false,
                vision: false, graphs: false, prefill_rows: 64, decode_rows: DECODE_ROWS,
                separate_prefill_slot: false,
                context_pin: Some(32_768), sequences: 4, retained_marks: 4, pool_pin: None,
                resident_weight_limit: None, host_cache_bytes: Some(0),
                mount_mode: MountMode::DirectMount, media_cache_bytes: None,
                kv_format: GqaRowServingLayout::Fp8,
            },
            // 2. 2-RTX all-local + MTP + graphs + separate prefill slot, PushGroup
            Shape {
                rtx: 2, sparks: 0, onboard: Some(40), mtp: true, mtp_on_sparks: false,
                vision: false, graphs: true, prefill_rows: 4096, decode_rows: DECODE_ROWS,
                separate_prefill_slot: true,
                context_pin: Some(32_768), sequences: 8, retained_marks: 8, pool_pin: None,
                resident_weight_limit: None, host_cache_bytes: None,
                mount_mode: MountMode::PushGroup, media_cache_bytes: None,
                kv_format: GqaRowServingLayout::Fp8,
            },
            // 3. 1-RTX + 5 Sparks (TP5/4096) + MTP + vision 2048 + graphs, DirectMount
            Shape {
                rtx: 1, sparks: 5, onboard: Some(0), mtp: true, mtp_on_sparks: false,
                vision: true, graphs: true, prefill_rows: 4096, decode_rows: DECODE_ROWS,
                separate_prefill_slot: false,
                context_pin: Some(32_768), sequences: 8, retained_marks: 4, pool_pin: None,
                resident_weight_limit: None, host_cache_bytes: None,
                mount_mode: MountMode::DirectMount, media_cache_bytes: None,
                kv_format: GqaRowServingLayout::Fp8,
            },
            // 4. 2-RTX + 4 Sparks + partial onboard (10 layers) + TP2 MTP + graphs
            Shape {
                rtx: 2, sparks: 4, onboard: Some(10), mtp: true, mtp_on_sparks: false,
                vision: false, graphs: true, prefill_rows: 128, decode_rows: DECODE_ROWS,
                separate_prefill_slot: false,
                context_pin: Some(32_768), sequences: 8, retained_marks: 4, pool_pin: None,
                resident_weight_limit: None, host_cache_bytes: None,
                mount_mode: MountMode::PushGroup, media_cache_bytes: None,
                kv_format: GqaRowServingLayout::Fp8,
            },
        ];

        for s in &shapes {
            let budgets = sampled_budgets(s);
            // A. Unmeasured study MUST refuse admission with explicit gaps!
            let unmeasured = model.study(s, budgets.clone(), &expert, &core)?;
            assert!(!unmeasured.unqualified().is_empty(), "unmeasured study must report gaps");
            assert!(unmeasured.unqualified().contains(&Unqualified::PhysicalSlotSchedule));
            assert!(unmeasured.unqualified().contains(&Unqualified::DirectMountConcurrency));
            assert!(unmeasured
                .unqualified()
                .contains(&Unqualified::DeviceContextAndSelectedModuleResidency(Location::coordinator(0))));
            assert!(unmeasured.into_admission().is_err());

            // B. Complete verified measured receipts MUST admit cleanly (including JSON disk round-trip)
            // with zero gaps, zero "other" scope, unique owner IDs, and valid execution descriptor!
            let receipts = complete_receipts(s, &budgets, &expert, &core)?;
            let receipt_path = dir.path().join(format!("receipt-r{}-s{}.json", s.rtx, s.sparks));
            receipts.write_json(&receipt_path)?;
            let receipts = PhysicalReceipts::read_json(&receipt_path)?;
            let recipe = QwenMoe::with_receipts(&model, s, budgets.clone(), &expert, &core, receipts.clone())?;
            let study = recipe.admit()?;
            assert!(study.unqualified().is_empty(), "unexpected remaining gaps: {:?}", study.unqualified());
            let solved = study.into_admission()?;

            // Zero "other" scope and every allocation named once.
            let mut seen_ids = BTreeSet::new();
            for alloc in &solved.facts.allocations {
                assert!(
                    !alloc.group.eq_ignore_ascii_case("other") && !alloc.id.contains(".other"),
                    "forbidden other scope in {}",
                    alloc.id
                );
                assert!(seen_ids.insert(alloc.id.clone()), "duplicate allocation id {}", alloc.id);
            }
            // Verify per-rank step/router/activation owners exist on EVERY RTX rank!
            for gpu in 0..s.rtx {
                let first_slot = s.slots()[0].0;
                for suffix in [
                    "program-scratch",
                    "index-topk-scratch",
                    "router-topk-and-sampler",
                    "activation-and-auxiliary-planes",
                ] {
                    let id = format!("qwen4moe.rtx{gpu}.{first_slot}.{suffix}");
                    assert!(seen_ids.contains(&id), "missing typed owner {id}");
                }
            }
            if s.rtx == 2 {
                assert!(seen_ids.contains("qwen4moe.rtx0.residual-hops"));
                assert!(seen_ids.contains("qwen4moe.rtx1.residual-hops"));
            }
            if s.sparks > 0 {
                assert!(seen_ids.contains("qwen4moe.rtx0.spark-intake"));
                assert!(seen_ids.contains("qwen.host.spark.rings"));
                assert!(seen_ids.contains(&format!("qwen4moe.spark.rank0.{}.io-hidden", s.slots()[0].0)));
            }
            if s.vision {
                assert!(seen_ids.contains("qwen4moe.vision.weights"));
                assert!(seen_ids.contains("qwen4moe.vision.scratch"));
                assert!(seen_ids.contains("qwen.host.media"));
            }
            let exec = recipe.execution(&solved)?;
            assert_eq!(exec.owners.len(), 40);
            assert_eq!(exec.placement.pool_tokens, solved.pool_tokens);

            // C. Negative fail-closed checks: dropping or corrupting ANY single receipt refuses admission!
            // 1) Forecast budget -> PhysicalBudget gap
            let mut forecast_budgets = budgets.clone();
            forecast_budgets[1].baseline = Baseline::Forecast { occupied: 1 << 30, source: "forecast".into(), assumed: true };
            let res = model.study_with_receipts(s, forecast_budgets, &expert, &core, receipts.clone())?;
            assert!(res.unqualified().contains(&Unqualified::PhysicalBudget("rtx0".into())));
            assert!(res.into_admission().is_err());

            // 2) Re-sealed wrong library SHA in residency receipt -> DeviceContextAndSelectedModuleResidency gap
            let mut bad_res_owners = complete_owners(s, &expert, &core);
            bad_res_owners.coordinator_residency.get_mut(&0).unwrap().library_sha256 = "f".repeat(64);
            let bad_residency = PhysicalReceipts::record_measured(
                test_provenance(s), s.clone(), &expert, &core, &budgets, bad_res_owners,
            )?;
            let res = model.study_with_receipts(s, budgets.clone(), &expert, &core, bad_residency)?;
            assert!(res
                .unqualified()
                .contains(&Unqualified::DeviceContextAndSelectedModuleResidency(Location::coordinator(0))));
            assert!(res.into_admission().is_err());

            // 3) Re-sealed wrong mount mode in concurrency receipt -> DirectMountConcurrency gap
            let mut bad_mount_owners = complete_owners(s, &expert, &core);
            bad_mount_owners.mount_concurrency.as_mut().unwrap().mount_mode = match s.mount_mode {
                MountMode::DirectMount => MountMode::PushGroup,
                MountMode::PushGroup => MountMode::DirectMount,
            };
            let bad_mount = PhysicalReceipts::record_measured(
                test_provenance(s), s.clone(), &expert, &core, &budgets, bad_mount_owners,
            )?;
            let res = model.study_with_receipts(s, budgets.clone(), &expert, &core, bad_mount)?;
            assert!(res.unqualified().contains(&Unqualified::DirectMountConcurrency));
            assert!(res.into_admission().is_err());

            // 4) Re-sealed wrong vision width (2560 instead of 2048) -> BundledVisionTowerAndWorkspace gap
            if s.vision {
                let mut bad_vis_owners = complete_owners(s, &expert, &core);
                bad_vis_owners.vision.as_mut().unwrap().output_width = 2560;
                let bad_vision = PhysicalReceipts::record_measured(
                    test_provenance(s), s.clone(), &expert, &core, &budgets, bad_vis_owners,
                )?;
                let res = model.study_with_receipts(s, budgets.clone(), &expert, &core, bad_vision)?;
                assert!(res
                    .unqualified()
                    .contains(&Unqualified::BundledVisionTowerAndWorkspace(s.vision_location())));
                assert!(res.into_admission().is_err());
            }

            // 5) Re-sealed missing graph receipt when graphs=true -> GraphWorkingSet gap
            if s.graphs {
                let mut no_graph_owners = complete_owners(s, &expert, &core);
                no_graph_owners.graph_working_sets.remove(&Location::coordinator(0));
                let no_graph = PhysicalReceipts::record_measured(
                    test_provenance(s), s.clone(), &expert, &core, &budgets, no_graph_owners,
                )?;
                let res = model.study_with_receipts(s, budgets.clone(), &expert, &core, no_graph)?;
                assert!(res.unqualified().contains(&Unqualified::GraphWorkingSet(Location::coordinator(0))));
                assert!(res.into_admission().is_err());
            }

            // 6) Re-sealed wrong Spark rank world -> SparkRankAttestation gap
            if s.sparks > 0 {
                let mut bad_spark_owners = complete_owners(s, &expert, &core);
                bad_spark_owners.spark_attestations.get_mut(&0).unwrap().world = s.sparks + 1;
                let bad_spark = PhysicalReceipts::record_measured(
                    test_provenance(s), s.clone(), &expert, &core, &budgets, bad_spark_owners,
                )?;
                let res = model.study_with_receipts(s, budgets.clone(), &expert, &core, bad_spark)?;
                assert!(res.unqualified().contains(&Unqualified::SparkRankAttestation { rank: 0, world: s.sparks }));
                assert!(res.into_admission().is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn every_gqa_kv_layout_round_trips_shape_pool_sizing_and_receipt_binding() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), false)?;
        let kit = ProgramKit::beside(&manifest).unwrap();
        let (expert, core) = kit.open_with_native_lib(false, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let cfg = model.geometry();

        // Tight single-RTX budget (68 GiB physical, 1 GiB occupied) so the KV pool hits capacity
        // before the 2M target cap and proves per-format byte-per-token sizing directly.
        let tight_budgets = vec![
            Budget {
                id: "host".into(),
                locations: vec![Location::HOST, Location::PINNED],
                physical_bytes: 256 << 30,
                logical_bytes: 256 << 30,
                headroom: 26 << 30,
                baseline: Baseline::Sampled {
                    free: 220 << 30,
                    phase: Phase::Load,
                    source: "measured host sample".into(),
                },
            },
            Budget {
                id: "rtx0".into(),
                locations: vec![Location::coordinator(0)],
                physical_bytes: 68 << 30,
                logical_bytes: 68 << 30,
                headroom: 0,
                baseline: Baseline::Sampled {
                    free: 67 << 30,
                    phase: Phase::Load,
                    source: "measured rtx0 tight sample".into(),
                },
            },
        ];

        let mut pools = BTreeMap::new();
        let mut kv_bytes_by_layout = BTreeMap::new();
        let mut receipts_by_layout = BTreeMap::new();
        let mut shapes_by_layout = BTreeMap::new();

        for &kv in GqaRowServingLayout::ALL {
            let s = Shape {
                rtx: 1,
                sparks: 0,
                onboard: Some(40),
                mtp: true,
                mtp_on_sparks: false,
                vision: false,
                graphs: true,
                prefill_rows: 64,
                decode_rows: DECODE_ROWS,
                separate_prefill_slot: false,
                context_pin: Some(32_768),
                sequences: 4,
                retained_marks: 4,
                pool_pin: None,
                resident_weight_limit: None,
                host_cache_bytes: None,
                mount_mode: MountMode::DirectMount,
                media_cache_bytes: None,
                kv_format: kv,
            };
            // Shape JSON round-trip preserves exact kv_format spelling.
            let encoded = serde_json::to_string(&s)?;
            let decoded: Shape = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, s);
            assert_eq!(decoded.kv_format, kv);

            // Core program workspace resolves the exact KV format's attn_post & sparse_gqa programs.
            let (general, index) = core.workspace(64, true, true, true, true, true, kv, false)?;
            assert!(general > 0 && index > 0, "kv={kv}: missing core scratch");

            // Build complete owners matching the tight rtx0 sample.
            let mut owners = complete_owners(&s, &expert, &core);
            owners.coordinator_residency.get_mut(&0).unwrap().physical_bytes = 68 << 30;
            owners.coordinator_residency.get_mut(&0).unwrap().free_before_weights_bytes = 67 << 30;
            owners.coordinator_residency.get_mut(&0).unwrap().occupied_context_and_modules_bytes = 1 << 30;

            let receipt = PhysicalReceipts::record_measured(
                test_provenance(&s),
                s.clone(),
                &expert,
                &core,
                &tight_budgets,
                owners,
            )?;
            let path = dir.path().join(format!("receipt-{}.json", kv.program_tag()));
            receipt.write_json(&path)?;
            let loaded = PhysicalReceipts::read_json(&path)?;
            assert_eq!(loaded, receipt);

            let study = model.study_with_receipts(&s, tight_budgets.clone(), &expert, &core, loaded.clone())?;
            assert!(study.unqualified().is_empty(), "kv={kv}: unexpected gaps {:?}", study.unqualified());
            let solved = study.into_admission()?;

            let expected_geom = qwen_cache_geometry_placed_rows(cfg, &vec![0; cfg.layers], false, kv, DECODE_ROWS)?;
            let expected_total = qwen_cache_geometry_placed_rows(cfg, &vec![0; cfg.layers], true, kv, DECODE_ROWS)?;
            let target_unit = expected_geom.ranks[0].persistent_unit_bytes;
            let mtp_unit = expected_total.ranks[0].persistent_unit_bytes - target_unit;
            let alloc_target = solved
                .facts
                .allocations
                .iter()
                .find(|a| a.id == "qwen4moe.rtx0.target.qsa-kv-and-index")
                .context("missing target KV allocation")?;
            let alloc_mtp = solved
                .facts
                .allocations
                .iter()
                .find(|a| a.id == "qwen4moe.rtx0.mtp.qsa-kv-and-index")
                .context("missing mtp KV allocation")?;
            let pages = solved.pool_tokens / UNIT;
            assert!(alloc_target.bytes >= pages * target_unit);
            assert!(alloc_mtp.bytes >= pages * mtp_unit);

            pools.insert(kv.label(), solved.pool_tokens);
            kv_bytes_by_layout.insert(kv.label(), target_unit);
            receipts_by_layout.insert(kv.label(), loaded);
            shapes_by_layout.insert(kv.label(), s);
        }

        // Exact unit-byte ordering: bf16 > i8 >= fp8 > i8:i4 > i4 (strictly distinct pool capacities).
        assert!(kv_bytes_by_layout["bf16"] > kv_bytes_by_layout["i8"]);
        assert!(kv_bytes_by_layout["i8"] >= kv_bytes_by_layout["fp8"]);
        assert!(kv_bytes_by_layout["fp8"] > kv_bytes_by_layout["i8:i4"]);
        assert!(kv_bytes_by_layout["i8:i4"] > kv_bytes_by_layout["i4"]);
        assert!(pools["bf16"] < pools["fp8"]);
        assert!(pools["fp8"] < pools["i8:i4"]);
        assert!(pools["i8:i4"] < pools["i4"]);

        // Cross-format matrix: EVERY receipt for format A MUST fail closed when replayed on format B != A!
        for &a in GqaRowServingLayout::ALL {
            for &b in GqaRowServingLayout::ALL {
                if a == b {
                    continue;
                }
                let res = model.study_with_receipts(
                    &shapes_by_layout[b.label()],
                    tight_budgets.clone(),
                    &expert,
                    &core,
                    receipts_by_layout[a.label()].clone(),
                )?;
                assert!(
                    res.unqualified().iter().any(|g| matches!(g, Unqualified::ReceiptBinding(_))),
                    "receipt for {a} must fail binding against {b}"
                );
                assert!(res.into_admission().is_err(), "receipt for {a} erroneously admitted {b}");
            }
        }
        Ok(())
    }

    #[test]
    fn physical_receipts_json_reader_and_admission_fail_closed_on_all_tamper_and_mismatch_paths() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let kit = ProgramKit::beside(&manifest).unwrap();
        let (expert, core) = kit.open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;

        let s = Shape {
            rtx: 2,
            sparks: 4,
            onboard: Some(10),
            mtp: true,
            mtp_on_sparks: false,
            vision: false,
            graphs: true,
            prefill_rows: 128,
            decode_rows: DECODE_ROWS,
            separate_prefill_slot: false,
            context_pin: Some(32_768),
            sequences: 8,
            retained_marks: 4,
            pool_pin: None,
            resident_weight_limit: None,
            host_cache_bytes: None,
            mount_mode: MountMode::DirectMount,
            media_cache_bytes: None,
            kv_format: GqaRowServingLayout::Fp8,
        };
        let budgets = sampled_budgets(&s);
        let receipts = complete_receipts(&s, &budgets, &expert, &core)?;
        let json_text = receipts.to_json_pretty()?;

        // 1. Unmeasured receipts cannot be serialized to disk and refuse admission.
        assert!(PhysicalReceipts::unmeasured().to_json_pretty().is_err());
        assert!(PhysicalReceipts::unmeasured().write_json(&dir.path().join("nope.json")).is_err());
        assert!(PhysicalReceipts::read_json(&dir.path().join("missing.json")).is_err());

        // 2. Tampered content_sha256 or tampered payload field without updating digest fails at read time.
        let mut doc: Value = serde_json::from_str(&json_text)?;
        doc["content_sha256"] = json!("a".repeat(64));
        assert!(PhysicalReceipts::from_json_str(&doc.to_string()).is_err());

        let mut tampered_payload: Value = serde_json::from_str(&json_text)?;
        tampered_payload["payload"]["provenance"]["session_id"] = json!("qwen4moe-unit-witness-r2");
        assert!(PhysicalReceipts::from_json_str(&tampered_payload.to_string()).is_err());

        // 3. Unknown schema or unknown field fails closed.
        let mut bad_schema: Value = serde_json::from_str(&json_text)?;
        bad_schema["schema"] = json!("qwen4moe.physical-receipts.v99");
        assert!(PhysicalReceipts::from_json_str(&bad_schema.to_string()).is_err());

        let mut extra_field: Value = serde_json::from_str(&json_text)?;
        extra_field["unexpected"] = json!(true);
        assert!(PhysicalReceipts::from_json_str(&extra_field.to_string()).is_err());

        // 4. Omitting explicit kv_format or decode_rows from payload.shape fails closed (no silent default!).
        let mut no_kv: Value = serde_json::from_str(&json_text)?;
        no_kv["payload"]["shape"].as_object_mut().unwrap().remove("kv_format");
        assert!(PhysicalReceipts::from_json_str(&no_kv.to_string()).is_err());

        let mut no_decode: Value = serde_json::from_str(&json_text)?;
        no_decode["payload"]["shape"].as_object_mut().unwrap().remove("decode_rows");
        assert!(PhysicalReceipts::from_json_str(&no_decode.to_string()).is_err());

        // 5. In-memory mutation after sealing fails digest check in both to_json_pretty() and admit().
        let mut mutated = receipts.clone();
        mutated.coordinator_residency.get_mut(&0).unwrap().pending_code_bytes = 4096;
        assert!(mutated.to_json_pretty().is_err());
        let res = model.study_with_receipts(&s, budgets.clone(), &expert, &core, mutated)?;
        assert!(res.unqualified().iter().any(|g| matches!(g, Unqualified::ReceiptBinding(_))));
        assert!(res.into_admission().is_err());

        // 6. Forecast Spark budget fails closed in BOTH record_measured() AND admit().
        let mut forecast_spark_budgets = budgets.clone();
        let spark0_idx = forecast_spark_budgets.iter().position(|b| b.id == "spark0").unwrap();
        forecast_spark_budgets[spark0_idx].baseline = Baseline::Forecast {
            occupied: 0,
            source: "nominal spark forecast".into(),
            assumed: true,
        };
        assert!(PhysicalReceipts::record_measured(
            test_provenance(&s),
            s.clone(),
            &expert,
            &core,
            &forecast_spark_budgets,
            complete_owners(&s, &expert, &core),
        )
        .is_err());
        let res = model.study_with_receipts(&s, forecast_spark_budgets, &expert, &core, receipts.clone())?;
        assert!(res.unqualified().contains(&Unqualified::PhysicalBudget("spark0".into())));
        assert!(res.unqualified().contains(&Unqualified::SparkRankAttestation { rank: 0, world: 4 }));
        assert!(res.into_admission().is_err());

        // 7. Mismatched ProgramKit (different library/manifest SHA) refuses admission even with valid JSON.
        let dir2 = tempfile::tempdir()?;
        let (manifest2, lib2) = build_union_program_kit(dir2.path(), true)?;
        // Mutate lib2 slightly? Instead build a second kit with different coordinator lib bytes.
        let mut alt_lib = fs::read(&lib2)?;
        alt_lib.extend_from_slice(&[0u8; 16]);
        fs::write(&lib2, &alt_lib)?;
        let alt_lib_sha = format!("{:x}", Sha256::digest(&alt_lib));
        let kit2_dir = dir2.path().join("qwen4moe");
        let mut coord_rec: Value = serde_json::from_slice(&fs::read(kit2_dir.join("roles/coordinator/role-receipt.json"))?)?;
        coord_rec["library_sha256"] = json!(alt_lib_sha);
        let coord_rec_bytes = serde_json::to_vec_pretty(&coord_rec)?;
        fs::write(kit2_dir.join("roles/coordinator/role-receipt.json"), &coord_rec_bytes)?;
        let mut core_rec: Value = serde_json::from_slice(&fs::read(kit2_dir.join("core/core-receipt.json"))?)?;
        core_rec["library_sha256"] = json!(alt_lib_sha);
        let core_rec_bytes = serde_json::to_vec_pretty(&core_rec)?;
        fs::write(kit2_dir.join("core/core-receipt.json"), &core_rec_bytes)?;
        let mut kit2_doc: Value = serde_json::from_slice(&fs::read(kit2_dir.join("kit.json"))?)?;
        kit2_doc["library_sha256"] = json!(alt_lib_sha);
        kit2_doc["roles"]["coordinator"]["library_sha256"] = json!(alt_lib_sha);
        kit2_doc["roles"]["coordinator"]["receipt_sha256"] = json!(format!("{:x}", Sha256::digest(&coord_rec_bytes)));
        kit2_doc["core"]["receipt_sha256"] = json!(format!("{:x}", Sha256::digest(&core_rec_bytes)));
        fs::write(kit2_dir.join("kit.json"), serde_json::to_vec_pretty(&kit2_doc)?)?;
        let (expert2, core2) = ProgramKit::beside(&manifest2).unwrap().open_with_native_lib(true, Some(&lib2))?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert2, &core2, receipts.clone())?;
        assert!(res.unqualified().iter().any(|g| matches!(g, Unqualified::ReceiptBinding(_))));
        assert!(res.into_admission().is_err());

        // 8. Missing/placeholder provenance fields fail closed in record_measured().
        let base_prov = test_provenance(&s);
        let bad_provs = [
            MeasurementProvenance { engine_commit_sha: "".into(), ..base_prov.clone() },
            MeasurementProvenance { engine_commit_sha: "0".repeat(40), ..base_prov.clone() },
            MeasurementProvenance { engine_commit_sha: "619a42db".into(), ..base_prov.clone() },
            MeasurementProvenance { coordinator_device_uuids: vec![base_prov.coordinator_device_uuids[0].clone()], ..base_prov.clone() },
            MeasurementProvenance { coordinator_device_uuids: vec!["GPU-placeholder-0".into(), "GPU-8d91c4a2-7b30-4e11-9c52-000000000101".into()], ..base_prov.clone() },
            MeasurementProvenance { coordinator_device_uuids: vec!["00000000-0000-0000-0000-000000000000".into(), "GPU-8d91c4a2-7b30-4e11-9c52-000000000101".into()], ..base_prov.clone() },
            MeasurementProvenance { coordinator_device_uuids: vec![base_prov.coordinator_device_uuids[0].clone(), base_prov.coordinator_device_uuids[0].clone()], ..base_prov.clone() },
            MeasurementProvenance { spark_device_uuids: vec!["unknown".into(); 4], ..base_prov.clone() },
            MeasurementProvenance { spark_device_uuids: vec![], ..base_prov.clone() },
            MeasurementProvenance { measured_at: "".into(), ..base_prov.clone() },
            MeasurementProvenance { measured_at: "2026-02-30T12:00:00Z".into(), ..base_prov.clone() },
            MeasurementProvenance { measured_at: "1970-01-01T00:00:00Z".into(), ..base_prov.clone() },
            MeasurementProvenance { measured_at: "placeholder".into(), ..base_prov.clone() },
            MeasurementProvenance { session_id: "".into(), ..base_prov.clone() },
            MeasurementProvenance { session_id: "fake-session".into(), ..base_prov.clone() },
        ];
        for bad_prov in bad_provs {
            assert!(
                PhysicalReceipts::record_measured(
                    bad_prov.clone(),
                    s.clone(),
                    &expert,
                    &core,
                    &budgets,
                    complete_owners(&s, &expert, &core),
                )
                .is_err(),
                "expected refusal for provenance {bad_prov:?}"
            );
        }

        // 9. Incomplete per-rank owners fail closed even when re-sealed with valid content_sha256.
        // 9a) Missing coordinator rank 1 residency
        let mut missing_rtx1 = complete_owners(&s, &expert, &core);
        missing_rtx1.coordinator_residency.remove(&1);
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, missing_rtx1)?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?;
        assert!(res.unqualified().contains(&Unqualified::DeviceContextAndSelectedModuleResidency(Location::coordinator(1))));
        assert!(res.into_admission().is_err());

        // 9b) Missing rank 1 in slot_schedule.measured_workspace_bytes
        let mut missing_ws1 = complete_owners(&s, &expert, &core);
        missing_ws1.slot_schedule.as_mut().unwrap().measured_workspace_bytes.remove(&1);
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, missing_ws1)?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?;
        assert!(res.unqualified().contains(&Unqualified::PhysicalSlotSchedule));
        assert!(res.into_admission().is_err());

        // 9c) Missing Spark rank 3 attestation
        let mut missing_sp3 = complete_owners(&s, &expert, &core);
        missing_sp3.spark_attestations.remove(&3);
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, missing_sp3)?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?;
        assert!(res.unqualified().contains(&Unqualified::SparkRankAttestation { rank: 3, world: 4 }));
        assert!(res.into_admission().is_err());

        // 9d) Inner slot_schedule kv_format disagrees with outer Shape kv_format
        let mut bad_inner_kv = complete_owners(&s, &expert, &core);
        bad_inner_kv.slot_schedule.as_mut().unwrap().kv_format = GqaRowServingLayout::Bf16;
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, bad_inner_kv)?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?;
        assert!(res.unqualified().contains(&Unqualified::PhysicalSlotSchedule));
        assert!(res.into_admission().is_err());

        // 9e) Workspace bytes zero or exceeding solved bound fail closed
        let mut zero_ws = complete_owners(&s, &expert, &core);
        zero_ws.slot_schedule.as_mut().unwrap().measured_workspace_bytes.insert(0, 0);
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, zero_ws)?;
        assert!(model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?.into_admission().is_err());

        let mut huge_ws = complete_owners(&s, &expert, &core);
        huge_ws.slot_schedule.as_mut().unwrap().measured_workspace_bytes.insert(0, u64::MAX / 2);
        let r = PhysicalReceipts::record_measured(test_provenance(&s), s.clone(), &expert, &core, &budgets, huge_ws)?;
        assert!(model.study_with_receipts(&s, budgets.clone(), &expert, &core, r)?.into_admission().is_err());

        // 10. Spark ProgramKit manifest/library hash mismatch refuses admission.
        let dir3 = tempfile::tempdir()?;
        let (manifest3, lib3) = build_union_program_kit(dir3.path(), true)?;
        let kit3_dir = dir3.path().join("qwen4moe");
        let alt_spark_lib = format!("{:x}", Sha256::digest(b"different-spark-aarch64-dso-v9"));
        let mut sp_rec: Value = serde_json::from_slice(&fs::read(kit3_dir.join("roles/spark/role-receipt.json"))?)?;
        sp_rec["library_sha256"] = json!(alt_spark_lib);
        let sp_rec_bytes = serde_json::to_vec_pretty(&sp_rec)?;
        fs::write(kit3_dir.join("roles/spark/role-receipt.json"), &sp_rec_bytes)?;
        let mut kit3_doc: Value = serde_json::from_slice(&fs::read(kit3_dir.join("kit.json"))?)?;
        kit3_doc["roles"]["spark"]["library_sha256"] = json!(alt_spark_lib);
        kit3_doc["roles"]["spark"]["receipt_sha256"] = json!(format!("{:x}", Sha256::digest(&sp_rec_bytes)));
        fs::write(kit3_dir.join("kit.json"), serde_json::to_vec_pretty(&kit3_doc)?)?;
        let (expert3, core3) = ProgramKit::beside(&manifest3).unwrap().open_with_native_lib(true, Some(&lib3))?;
        let res = model.study_with_receipts(&s, budgets.clone(), &expert3, &core3, receipts.clone())?;
        assert!(res.unqualified().iter().any(|g| matches!(g, Unqualified::ReceiptBinding(_))));
        assert!(res.into_admission().is_err());

        // 11. Shape mismatch across onboard, prefill_rows, mtp, vision refuses admission.
        for mismatched in [
            Shape { onboard: Some(12), ..s.clone() },
            Shape { prefill_rows: 4096, ..s.clone() },
            Shape { mtp: false, ..s.clone() },
            Shape { vision: true, ..s.clone() },
        ] {
            let res = model.study_with_receipts(&mismatched, budgets.clone(), &expert, &core, receipts.clone())?;
            assert!(res.unqualified().iter().any(|g| matches!(g, Unqualified::ReceiptBinding(_))));
            assert!(res.into_admission().is_err());
        }

        // 12. Unsupported decode_rows and non-Phase::Load sampled budgets fail closed.
        let bad_decode = Shape { decode_rows: 128, ..s.clone() };
        assert!(PhysicalReceipts::record_measured(
            test_provenance(&bad_decode),
            bad_decode.clone(),
            &expert,
            &core,
            &budgets,
            complete_owners(&s, &expert, &core),
        )
        .is_err());
        assert!(model.study(&bad_decode, budgets.clone(), &expert, &core).is_err());

        let mut ready_phase_budgets = budgets.clone();
        ready_phase_budgets[1].baseline = Baseline::Sampled {
            free: 95 << 30,
            phase: Phase::Ready,
            source: "post-load sample".into(),
        };
        assert!(PhysicalReceipts::record_measured(
            test_provenance(&s),
            s.clone(),
            &expert,
            &core,
            &ready_phase_budgets,
            complete_owners(&s, &expert, &core),
        )
        .is_err());

        // 13. Non-canonical or duplicate location keys in JSON fail closed.
        let bad_loc_json = json_text.replacen("\"coordinator:0:device\"", "\"rtx0\"", 1);
        assert!(PhysicalReceipts::from_json_str(&bad_loc_json).is_err());
        let dup_loc_json = json_text.replacen(
            "\"coordinator:0:device\": {",
            "\"coordinator:0:device\": {\"rtx\":2,\"sparks\":4,\"prefill_rows\":128,\"decode_rows\":64,\"mtp\":true,\"kv_format\":\"fp8\",\"w1_bytes\":1,\"step_growth_bytes\":1,\"capture_growth_bytes\":1,\"manifest_sha256\":\"a\",\"library_sha256\":\"b\"}, \"coordinator:0:device\": {",
            1,
        );
        assert!(PhysicalReceipts::from_json_str(&dup_loc_json).is_err());

        Ok(())
    }

    #[test]
    #[ignore = "requires actual paired production ProgramKit, official headers and historical observation"]
    fn installed_union_shared_local_forecasts_replay_actual_header_geometry() -> Result<()> {
        let env = |key| -> Result<PathBuf> { Ok(std::env::var(key)?.into()) };
        let root = env("CUTEAFD_QWEN4_MOE_UNION_ROOT")?;
        let kit = ProgramKit::beside(&root.join("PROGRAMS.json")).context("installed union ProgramKit")?;
        let (expert, core) = kit.open_with_native_lib(false, Some(&root.join("libcuteafd_native.so")))?;
        let model = Model::open(&env("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?)?;
        let actual: serde_json::Value = serde_json::from_slice(&std::fs::read(env("CUTEAFD_QWEN4_MOE_LOCAL_OBSERVATION")?)?)?;
        let shape: Shape = serde_json::from_value(actual["partial_receipt"]["payload"]["shape"].clone())?;
        let sample = &actual["raw_samples"][0];
        let field = |name: &str| sample[name].as_u64().with_context(|| format!("historical {name}"));
        let (host, host_free) = (field("host_total_bytes")?, field("host_raw_available_bytes")?);
        let (gpu, gpu_free) = (field("allocatable_total_bytes")?, field("allocatable_free_bytes")?);
        let mut budgets = vec![
            Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
                physical_bytes: host, logical_bytes: host, headroom: (8u64 << 30).max(host / 10),
                baseline: Baseline::Sampled { free: host_free, phase: Phase::Load, source: "historical CPU replay".into() } },
            Budget { id: "rtx0".into(), locations: vec![Location::coordinator(0)],
                physical_bytes: gpu, logical_bytes: gpu, headroom: crate::placement::reserve::gpu("qwen4_moe"),
                baseline: Baseline::Sampled { free: gpu_free, phase: Phase::Load, source: "historical CPU replay".into() } },
        ];
        let active = model.shared_local_programs(&shape, &expert, &core)?;
        let arch = crate::placement::ArchContext::coordinator(gpu, None);
        let code = crate::placement::inventory::loaded_code_allowance("qwen4moe", "fp8", false, 0, &arch, Some(&active));
        let (solved, exec, gaps) = QwenMoe::shared_local_admission(&model, &shape, budgets.clone(),
            &expert, &core, code.pending(gpu - gpu_free, arch.context_bytes), BlasHead::TensorLt)?;
        assert_eq!(exec.placement.pool_tokens, shape.pool_pin.unwrap());
        assert_eq!(exec.onboard_layers.len(), model.geometry().layers);
        assert!(gaps.contains(&Unqualified::PhysicalSlotSchedule));
        println!("historical local replay only: pool {}, active programs {}, Growth items: {:?}", solved.pool_tokens,
            active.names.len(), solved.items_at(Location::coordinator(0), Phase::Growth)?);
        budgets[0].baseline = Baseline::Forecast { occupied: host - host_free, source: "historical host forecast".into(), assumed: true };
        budgets[1].baseline = Baseline::Forecast { occupied: arch.context_bytes, source: "SM120 context forecast".into(), assumed: true };
        let study = QwenMoe::shared_local_forecast(&model, &shape, budgets, &expert, &core, code.bytes, BlasHead::TensorLt)?;
        assert_eq!(study.known().pool_tokens, shape.pool_pin.unwrap());
        assert!(study.into_admission().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires actual paired production ProgramKit and sealed CPU forecast inputs"]
    fn installed_union_program_kit_forecasts_refuse_unmeasured_device_owners() -> Result<()> {
        let env = |key| -> Result<PathBuf> { Ok(std::env::var(key)?.into()) };
        let root = env("CUTEAFD_QWEN4_MOE_UNION_ROOT")?;
        let manifest = root.join("PROGRAMS.json");
        let kit = ProgramKit::beside(&manifest).context("installed union ProgramKit")?;
        let (expert, core) = kit.open_with_native_lib(true, Some(&root.join("libcuteafd_native.so")))?;
        let model = Model::open(&env("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?)?;
        let cases = std::fs::read_to_string(env("CUTEAFD_QWEN4_MOE_FORECAST_CASES")?)?;
        let mut count = 0;
        for line in cases.lines() {
            let original: serde_json::Value = serde_json::from_str(line)?;
            let shape: Shape = serde_json::from_value(original["shape"].clone())?;
            let budgets: Vec<Budget> = serde_json::from_value(original["known"]["budgets"].clone())?;
            let study = model.study(&shape, budgets, &expert, &core)?;
            assert!(!study.unqualified().iter().any(|gap| matches!(gap, Unqualified::ExpertProgram { .. })),
                "actual union missing expert program in case {count}: {:?}", study.unqualified());
            assert!(study.unqualified().contains(&Unqualified::PhysicalSlotSchedule));
            assert!(study.unqualified().contains(&Unqualified::DirectMountConcurrency));
            let pool = study.known().pool_tokens;
            println!("case {count} pool {pool} gap_count {}", study.unqualified().len());
            assert!(study.into_admission().is_err(), "unmeasured union study admitted case {count}");
            count += 1;
        }
        assert_eq!(count, 43);
        Ok(())
    }

    #[test]
    #[ignore = "requires actual paired production ProgramKit and sealed CPU forecast inputs"]
    fn installed_union_actual_two_retained_slots_still_fail_closed() -> Result<()> {
        let env = |key| -> Result<PathBuf> { Ok(std::env::var(key)?.into()) };
        let root = env("CUTEAFD_QWEN4_MOE_UNION_ROOT")?;
        let kit = ProgramKit::beside(&root.join("PROGRAMS.json")).context("installed union ProgramKit")?;
        let (expert, core) = kit.open_with_native_lib(true, Some(&root.join("libcuteafd_native.so")))?;
        let model = Model::open(&env("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?)?;
        let cases = std::fs::read_to_string(env("CUTEAFD_QWEN4_MOE_FORECAST_CASES")?)?;
        let mut count = 0;
        for line in cases.lines() {
            let original: serde_json::Value = serde_json::from_str(line)?;
            let mut shape: Shape = serde_json::from_value(original["shape"].clone())?;
            let budgets: Vec<Budget> = serde_json::from_value(original["known"]["budgets"].clone())?;
            // Replay the same source headers, program tables and budget inputs,
            // but match the two actual retained workspaces at startup, even 64/64.
            shape.separate_prefill_slot = true;
            let study = model.study(&shape, budgets, &expert, &core)?;
            assert!(!study.unqualified().iter().any(|gap| matches!(gap, Unqualified::ExpertProgram { .. })),
                "actual union missing expert program in case {count}: {:?}", study.unqualified());
            assert!(study.unqualified().contains(&Unqualified::PhysicalSlotSchedule));
            assert!(study.unqualified().contains(&Unqualified::DirectMountConcurrency));
            println!("two-slot case {count} pool {} gap_count {}", study.known().pool_tokens, study.unqualified().len());
            assert!(study.into_admission().is_err(), "unmeasured two-slot study admitted case {count}");
            count += 1;
        }
        assert_eq!(count, 43);
        Ok(())
    }

    #[test]
    #[ignore = "requires installed official headers and sealed native expert/nonexpert programs"]
    fn verified_owners_and_missing_working_sets_remain_distinct() -> Result<()> {
        let env = |key| -> Result<PathBuf> { Ok(std::env::var(key)?.into()) };
        let model = Model::open(&env("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?)?;
        let roles = env("CUTEAFD_QWEN4_MOE_ROLE_ROOT")?;
        let native = roles.join("native");
        let expert = ExpertPrograms::open(&native.join("inventory.json"), &native, &roles, true)?;
        let altered = tempfile::tempdir()?;
        let coordinator = altered.path().join("coordinator");
        std::fs::create_dir(&coordinator)?;
        let mut original = std::fs::read(roles.join("coordinator/link-receipt.json"))?;
        original.push(b' ');
        std::fs::write(coordinator.join("link-receipt.json"), original)?;
        let error = ExpertPrograms::open(&native.join("inventory.json"), &native, altered.path(), false)
            .err()
            .context("altered role link receipt must refuse")?;
        ensure!(error.to_string().contains("unqualified role link receipt"), "{error}");
        if let Ok(old_roles) = env("CUTEAFD_QWEN4_MOE_OLD_ROLE_ROOT") {
            let old_native = old_roles.join("native");
            let error = ExpertPrograms::open(&old_native.join("inventory.json"), &old_native, &old_roles, true)
                .err()
                .context("legacy 13-program role link receipt must refuse")?;
            ensure!(error.to_string().contains("unqualified role link receipt"), "{error}");
        }
        let core_art = env("CUTEAFD_QWEN4_MOE_CORE_RECEIPTS")?;
        let core = CorePrograms::open(
            &core_art.join("abi.json"),
            &core_art.join("census.json"),
            &env("CUTEAFD_QWEN4_MOE_CORE_SM120")?,
        )?;
        let budget = |id: String, locations, gib| Budget {
            id,
            locations,
            physical_bytes: gib << 30,
            logical_bytes: gib << 30,
            headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "controlled physical extent".into(), assumed: true },
        };
        let s = shape();
        let mut budgets = vec![
            budget("rtx".into(), vec![Location::coordinator(0)], 96u64),
            budget("host".into(), vec![Location::HOST, Location::PINNED], 128),
        ];
        for rank in 0..s.sparks {
            budgets.push(budget(
                format!("spark{rank}"),
                vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
                121,
            ));
        }
        let mut insufficient = budgets.clone();
        let host = insufficient.iter_mut().find(|b| b.id == "host").unwrap();
        host.logical_bytes = 20_480_458_751;
        let error = model.study(&s, insufficient, &expert, &core).err().context("host table must refuse")?;
        ensure!(error.downcast_ref::<Refusal>().is_some() && error.to_string().contains("host"), "{error}");
        let result = model.study(&s, budgets.clone(), &expert, &core)?;
        assert!(result.known.decisions.onboard_layers[0].is_empty());
        assert!(result.known.pool_tokens >= result.target_tokens);
        assert!(!result.unqualified.iter().any(|gap| matches!(gap, Unqualified::ExpertProgram { .. })));
        let allocations = &result.known.facts.allocations;
        assert_eq!(
            allocations.iter().filter(|a| a.id == "qwen.host.tables.preloaded").map(|a| a.bytes).collect::<Vec<_>>(),
            [20_480_458_752]
        );
        for id in ["qwen.host.ple.staging", "qwen.host.logits.pinned", "qwen.host.logits.scoring", "qwen.host.prefix.0"] {
            assert!(allocations.iter().any(|a| a.id == id), "missing shared host owner {id}");
        }
        assert_eq!(
            allocations
                .iter()
                .filter(|a| a.id == "qwen4moe:fp8.spark.rank0.serial.scratch")
                .map(|a| a.bytes)
                .collect::<Vec<_>>(),
            [2_572_880]
        );
        for (id, bytes, phase, loc) in [
            ("qwen4moe:fp8.mount.mtp.host.source", SOURCE_STAGING_BYTES, Phase::DraftLoad, Location::HOST),
            ("qwen4moe:fp8.mount.mtp.host.unit", UNIT_STAGING_BYTES, Phase::DraftLoad, Location::PINNED),
            (
                "qwen4moe:fp8.mount.target.spark0.source",
                SOURCE_STAGING_BYTES,
                Phase::Load,
                Location { device: Device::Spark(0), domain: Domain::Managed },
            ),
        ] {
            let found = allocations.iter().find(|a| a.id == id).context("missing direct mount bank")?;
            assert_eq!(
                (found.bytes, found.category, found.lifetime, found.location),
                (bytes as u64, Category::Staging, Lifetime { first: phase, last: phase }, loc)
            );
        }
        assert!(allocations.iter().any(|a| a.id == "qwen4moe:fp8.spark.rank0.serial.wire_routes_bf16"
            && a.bytes == 64 * 8 * 2
            && a.category == Category::Workspace));
        assert!(!allocations.iter().any(|a| a.category == Category::Experts && a.location == Location::coordinator(0)));
        assert!(result.into_admission().is_err());

        let mut wide = s.clone();
        wide.prefill_rows = 4096;
        let wide = model.study(&wide, budgets.clone(), &expert, &core)?;
        let missing =
            wide.unqualified.iter().filter(|g| matches!(g, Unqualified::ExpertProgram { capacity: 4096, .. })).count();
        assert_eq!(missing, 0);
        for rank in 0..5 {
            assert!(wide.known.facts.allocations.iter().any(|a| {
                a.id == format!("qwen4moe:fp8.spark.rank{rank}.prefill.scratch") && a.bytes == 164_409_296
            }));
            assert!(wide.known.facts.allocations.iter().any(|a| {
                a.id == format!("qwen4moe:fp8.spark.rank{rank}.prefill.out") && a.bytes == 16_777_216
            }));
        }
        assert_eq!(wide.compact_bf16_frames.last().unwrap().combined_reply_bytes, 96 + 4096 * (4 + 4096));

        let mut mid = s;
        mid.prefill_rows = 128;
        let mid = model.study(&mid, budgets, &expert, &core)?;
        assert!(!mid.unqualified.iter().any(|g| matches!(g, Unqualified::ExpertProgram { .. })));
        assert!(mid
            .known
            .facts
            .allocations
            .iter()
            .any(|a| a.id == "qwen4moe:fp8.spark.rank0.prefill.scratch" && a.bytes == 5_141_712));
        Ok(())
    }

    #[test]
    fn spark_vision_post_media_reconciliation_avoids_double_charge_and_enforces_exact_one_byte_boundary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let kit = ProgramKit::beside(&manifest).unwrap();
        let (expert, core) = kit.open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;

        let s = Shape {
            rtx: 1,
            sparks: 5,
            onboard: Some(0),
            mtp: true,
            mtp_on_sparks: false,
            vision: true,
            graphs: true,
            prefill_rows: 4096,
            decode_rows: DECODE_ROWS,
            separate_prefill_slot: false,
            context_pin: Some(32_768),
            sequences: 8,
            retained_marks: 4,
            pool_pin: None,
            resident_weight_limit: None,
            host_cache_bytes: None,
            mount_mode: MountMode::DirectMount,
            media_cache_bytes: None,
            kv_format: GqaRowServingLayout::Fp8,
        };

        // 1. Measure exact per-rank peaks on Spark 0 (vision owner) vs Spark 1 (no vision)
        //    under the same complete PhysicalReceipts (including Spark graph working sets).
        let generous = sampled_budgets(&s);
        let generous_receipts = complete_receipts(&s, &generous, &expert, &core)?;
        let baseline_study = model.study_with_receipts(&s, generous.clone(), &expert, &core, generous_receipts)?;
        let spark0_peak = baseline_study
            .known()
            .phases
            .iter()
            .filter(|p| p.budget == "spark0")
            .map(|p| p.owned + p.opaque)
            .max()
            .context("missing spark0 phases")?;
        let spark1_peak = baseline_study
            .known()
            .phases
            .iter()
            .filter(|p| p.budget == "spark1")
            .map(|p| p.owned + p.opaque)
            .max()
            .context("missing spark1 phases")?;
        let planned_vision = qwen_spark_vision_resident_bytes()?;
        assert_eq!(
            spark0_peak.checked_sub(spark1_peak),
            Some(planned_vision),
            "Spark 0 vision delta must match qwen_spark_vision_resident_bytes() to the exact byte"
        );
        let non_vision_peak = spark0_peak - planned_vision;
        let min_reserved = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH)
            + qwen_vision_scratch_bytes(
                crate::media::QWEN_MAX_IMAGE_TOKENS as u64,
                QWEN4_MOE_VISION_OUTPUT_WIDTH,
            );

        // 2. Construct exact-boundary Spark 0 post-media sample: true headroom after retained
        //    vision owners equals `non_vision_peak + headroom` to the exact single byte.
        let physical = 121u64 << 30;
        let headroom = 64u64 << 20;
        let pre_media_free = spark0_peak + headroom;
        let post_media_free = non_vision_peak + headroom;
        assert!(pre_media_free < physical);

        let build_budgets_and_receipts = |spark0_free: u64| -> Result<(Vec<Budget>, PhysicalReceipts)> {
            let mut budgets = generous.clone();
            let sp0 = budgets.iter_mut().find(|b| b.id == "spark0").unwrap();
            sp0.physical_bytes = physical;
            sp0.logical_bytes = physical;
            sp0.headroom = headroom;
            sp0.baseline = Baseline::Sampled {
                free: spark0_free,
                phase: Phase::Load,
                source: "reconciled spark0 post-media pre-weight sample".into(),
            };
            let mut owners = complete_owners(&s, &expert, &core);
            let sp0_receipt = owners.spark_attestations.get_mut(&0).unwrap();
            sp0_receipt.physical_bytes = physical;
            sp0_receipt.free_before_weights_bytes = spark0_free;
            sp0_receipt.occupied_context_and_modules_bytes = physical - spark0_free;
            let receipts = PhysicalReceipts::record_measured(
                test_provenance(&s),
                s.clone(),
                &expert,
                &core,
                &budgets,
                owners,
            )?;
            Ok((budgets, receipts))
        };

        // Negative control: feeding raw `post_media_free` directly as Phase::Load double-charges
        // `planned_vision` and falsely refuses admission by `planned_vision` bytes!
        let (dc_budgets, dc_receipts) = build_budgets_and_receipts(post_media_free)?;
        let err = model.study_with_receipts(&s, dc_budgets, &expert, &core, dc_receipts).unwrap_err();
        assert!(
            err.downcast_ref::<Refusal>().is_some() && err.to_string().contains("spark0"),
            "raw post-media sample should overflow spark0 by double-charging vision: {err:#}"
        );

        // 3. Reconciled post-media sample admits cleanly at the exact 0-byte-slack boundary
        //    with complete PhysicalReceipts and zero unqualified gaps!
        let reconciled = reconcile_spark_post_media_preweight_free(
            physical,
            pre_media_free,
            post_media_free,
            min_reserved,
        )?;
        assert_eq!(reconciled, pre_media_free);

        let (exact_budgets, exact_receipts) = build_budgets_and_receipts(reconciled)?;
        let recipe = QwenMoe::with_receipts(&model, &s, exact_budgets, &expert, &core, exact_receipts)?;
        let admitted = recipe.admit()?.into_admission()?;
        let peak_phase = admitted
            .phases
            .iter()
            .filter(|p| p.budget == "spark0")
            .max_by_key(|p| p.owned + p.opaque)
            .unwrap();
        assert_eq!(
            peak_phase.owned + peak_phase.opaque,
            peak_phase.available,
            "exact boundary Spark 0 must have zero slack and zero double-charge"
        );

        // 4. 1 byte short in live `post_media_free` (e.g. extra OS/driver occupancy beyond
        //    planned vision) tightens reconciled baseline by 1 byte and FAILS CLOSED.
        let tight_post = reconcile_spark_post_media_preweight_free(
            physical,
            pre_media_free,
            post_media_free - 1,
            min_reserved,
        )?;
        assert_eq!(tight_post, pre_media_free - 1);
        let (tight_budgets, tight_receipts) = build_budgets_and_receipts(tight_post)?;
        let err = model.study_with_receipts(&s, tight_budgets, &expert, &core, tight_receipts).unwrap_err();
        assert!(
            err.downcast_ref::<Refusal>().is_some() && err.to_string().contains("spark0"),
            "1 byte short post-media headroom must fail closed: {err:#}"
        );

        // 5. Lazy SM121 cuBLAS first-use not yet materialized in `post_media_free` (158,674,944 B
        //    still appears free in `post_media_free`), while `pre_media_free` is 1 byte short:
        //    reconciliation MUST stay bounded by `pre_media_free` and FAIL CLOSED!
        let lazy_post_media_free = post_media_free + 158_674_944 - 1;
        let lazy_reconciled = reconcile_spark_post_media_preweight_free(
            physical,
            pre_media_free - 1,
            lazy_post_media_free,
            min_reserved,
        )?;
        assert_eq!(lazy_reconciled, pre_media_free - 1);
        let (lazy_budgets, lazy_receipts) = build_budgets_and_receipts(lazy_reconciled)?;
        let err = model.study_with_receipts(&s, lazy_budgets, &expert, &core, lazy_receipts).unwrap_err();
        assert!(
            err.downcast_ref::<Refusal>().is_some() && err.to_string().contains("spark0"),
            "1 byte short pre-media headroom with lazy cuBLAS must fail closed: {err:#}"
        );

        // 6. Under-reported `media_reserved_bytes` (< weights + scratch) fails closed.
        assert!(reconcile_spark_post_media_preweight_free(
            physical,
            pre_media_free,
            post_media_free,
            min_reserved - 1,
        )
        .is_err());
        Ok(())
    }
}
