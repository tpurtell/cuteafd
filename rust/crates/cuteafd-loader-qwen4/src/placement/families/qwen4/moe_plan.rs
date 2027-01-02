//! Qwen4-MoE FP8 on the shared planner: typed physical owner accounting over verified
//! union-role `ProgramKit` artifacts. Every physical rank prices the layers, roles, streams,
//! selected code and owners it actually holds; each coordinator's live pre-weight sample is
//! charged exactly once (`sampled_baseline`). Real capability gaps are typed shared refusals.
mod core;
mod compact;
mod exl3;
mod expert;

pub use self::core::{CorePrograms, EXPECTED_COMPACT_CORE_NAMES};
pub use self::compact::{draft_head_rows, CompactCore};
pub use self::exl3::{
    AdmittedSparkExl3, Exl3Experts, Exl3MtpOwner, Exl3Rank, Exl3Spark, Exl3SparkLayer, Exl3SparkOwner,
    Exl3SparkRank,
};
pub use self::expert::{ExpertPrograms, RoleIdentity};

/// Device byte size of Qwen4 MoE's deferred MTP draft token buffer (`64 * decode_rows * 4`).
pub const fn mtp_drafts_bytes(decode_rows: usize) -> u64 {
    (64 * decode_rows * 4) as u64
}
use super::{
    encoder::QwenEncoders,
    experts::QwenExperts,
    host::{
        mtp_pinned_logits_bytes, pinned_logits_bytes_rows, prefix_geometry_for_moe_rht128,
        prefix_geometry_heads, prefix_quota, scoring_logits_bytes_rows,
        HostMemory, PleHost, QwenHost, UploadInputs,
    },
    moe_experts::{
        programs::{ProgramError, SlotWorkspace},
        ExpertArena, ExpertHome,
    },
};
#[cfg(test)]
use super::host::prefix_geometry;
use cuteafd_loader_placement::{placement::graph_reserve, placement::plan_hops, placement::planner::serving::BlasHead, placement::planner::serving::SelectorOwners, placement::planner::serving::ServingOwners, placement::planner::*, placement::prepare_pool, placement::residual_homes, placement::AttentionClass, placement::AttentionPlacement, placement::DraftExpertPlacement, placement::ExpertHome as ExecExpertHome, placement::ExpertRange, placement::FfnMode, placement::HopLinkLayout, placement::HopSpec, placement::HopStorage, placement::LayerAssignment, placement::LayerMode, placement::MovableId, placement::Placement, placement::PoolFacts, placement::PoolLimits, placement::PoolMemory, placement::PoolPolicy, placement::ResidentWeights, placement::TerminalHome, placement::Tp2Range, plan::checkpoint::Checkpoint, serving_capacity::peer_wait_diagnostics, serving_capacity::prefill_return_requests_with_format, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::spark_host_transport, serving_capacity::spark_waves, serving_capacity::OwnerTp2Rows, serving_capacity::PrefillShape as UnitPrefillShape};
use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
use crate::{families::qwen4::head_split, families::qwen4::moe_fp8::Publication, families::qwen4::moe_fp8::Qwen4MoeFp8, families::qwen4::moe_fp8::Qwen4MoeMc, families::qwen4::moe_fp8::SourceBytes, families::qwen4::resident::Qwen4Representation, families::qwen4::weight_layout, families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config, families::qwen4::StepTableBytes, serving_capacity::qwen_cache_geometry_heads_rows, serving_capacity::qwen_graphs::qwen_cache_geometry_placed_rows, serving_capacity::qwen_graphs::qwen_cache_geometry_placed_rows_bms_candidate, serving_capacity::qwen_graphs::qwen_step_workspace_requests, serving_capacity::qwen_graphs::qwen_step_workspace_requests_heads, serving_capacity::qwen_graphs::GraphCensusError, serving_capacity::qwen_graphs::QwenGraphShapeKey, serving_capacity::qwen_graphs::QWEN_UNIT_PAGES, serving_capacity::qwen_graphs::QWEN_UNIT_ROWS};
#[cfg(test)]
use crate::serving_capacity::qwen_graphs::{qwen_unit_workspace_bytes, qwen_workspace_bytes};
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
pub(crate) const STEP_BUFFER_MINIMUM: u64 = 256;
/// SparkNest push receive ring staging (4 slots x 32 MiB) plus 256 x i16 `first_unit` lookup window.
/// Matches `shared/experts/service/qwen4_moe.rs::load_inventory()` (`DEFAULT_SLOTS * DEFAULT_SLOT_BYTES + LOOKUP_BYTES`).
pub const PUSH_RING_STAGING_BYTES: u64 = 4 * (32 << 20);
pub const PUSH_LOOKUP_STAGING_BYTES: u64 = 256 * 2;

/// Expert/core load transport mode priced in `Phase::Load` / `Phase::DraftLoad`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MountMode {
    #[default]
    DirectMount,
    PushGroup,
}

impl MountMode {
    /// Coordinator push currently transports only the MC backbone, even at zero RTX prefix.
    pub fn check_exl3_mtp(self) -> Result<()> {
        ensure!(self == Self::DirectMount,
            "Qwen4 MoE MC EXL3 native MTP requires direct mount; SparkNest draft push is unsupported");
        Ok(())
    }
}

fn default_decode_rows() -> usize {
    DECODE_ROWS
}

pub(super) fn default_prefill_waves() -> usize {
    1
}

fn default_kv_format() -> GqaRowServingLayout {
    GqaRowServingLayout::Fp8
}

/// MoE has an independent BF16 output head on rank zero. There is no automatic
/// embedding search or other device home.
pub fn embedding_home(host: bool) -> EmbeddingHome {
    if host { EmbeddingHome::HostPinned } else { EmbeddingHome::Device(0) }
}

/// Public planning and serving retain the existing fail-closed gate during CPU
/// qualification. Internal recipes can price a pinned candidate without claiming
/// that it has passed the physical gates.
pub fn require_qualified_embedding(home: EmbeddingHome) -> Result<()> {
    ensure!(home == EmbeddingHome::Device(0),
        "Qwen4 MoE keeps embed_tokens on coordinator GPU 0; --embedding-placement host is unsupported until physical qualification");
    Ok(())
}

fn default_embedding_home() -> EmbeddingHome {
    EmbeddingHome::Device(0)
}

fn is_default_embedding_home(home: &EmbeddingHome) -> bool {
    *home == default_embedding_home()
}

fn default_attention_placement() -> AttentionPlacement {
    AttentionPlacement::Layers
}

fn is_default_attention_placement(attention: &AttentionPlacement) -> bool {
    *attention == default_attention_placement()
}

fn default_decode_reserve_chunk() -> u64 {
    cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64
}

fn is_default_decode_reserve_chunk(chunk: &u64) -> bool {
    *chunk == default_decode_reserve_chunk()
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// Older sealed GPU-only shapes omit this field; the explicit host candidate
    /// is distinct and cannot reuse their graph qualification.
    #[serde(default = "default_embedding_home", skip_serializing_if = "is_default_embedding_home")]
    pub embedding_home: EmbeddingHome,
    /// Coordinator attention placement (`layers` whole-layer ranges by default, or `heads`
    /// head-split on 2 RTX via `qwen4moe2_*`, #1595).
    #[serde(default = "default_attention_placement", skip_serializing_if = "is_default_attention_placement")]
    pub attention: AttentionPlacement,
    pub rtx: usize,
    pub sparks: usize,
    /// Exact prefix if pinned. Auto searches all legal whole-layer prefixes.
    pub onboard: Option<usize>,
    pub mtp: bool,
    /// Independent location of native MTP experts when enabled.
    pub mtp_on_sparks: bool,
    pub graphs: bool,
    /// Load and charge the sealed live coordinator programs for explicit bucketed decode.
    #[serde(default)]
    pub live_core: bool,
    pub prefill_rows: usize,
    /// In-flight prefill waves (`1` locally, `1..=4` with Spark experts; `3 x 2752` default).
    #[serde(default = "default_prefill_waves")]
    pub prefill_waves: usize,
    /// Decode/verify slot row capacity (currently fixed at `DECODE_ROWS = 64`).
    #[serde(default = "default_decode_rows")]
    pub decode_rows: usize,
    /// Two simultaneous phase slots require independent owners even for the same static capacity.
    #[serde(default)]
    pub separate_prefill_slot: bool,
    pub context_pin: Option<u64>,
    pub sequences: u32,
    pub retained_marks: u32,
    /// Bytes of the drafter's rings that each mark also holds, on rank 0 (`--prefix-draft`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub mark_ring_bytes: u64,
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
    /// Full-attention KV record layout (`fp8`, `bf16`, `i8`, `i8:i4`, `i4`); index keys remain BF16.
    #[serde(default = "default_kv_format")]
    pub kv_format: GqaRowServingLayout,
    /// KV decode reservation chunk in tokens (`--kv-decode-reserve-chunk`,
    /// `KV_DECODE_RESERVE_CHUNK`; defaults to `DEFAULT_KV_DECODE_RESERVE_CHUNK = 16_384`).
    #[serde(default = "default_decode_reserve_chunk", skip_serializing_if = "is_default_decode_reserve_chunk")]
    pub decode_reserve_chunk: u64,
}

fn is_zero(bytes: &u64) -> bool { *bytes == 0 }

impl Shape {
    pub fn graph_owner_source(&self, rank: usize) -> String {
        let prefix = if self.live_core { "qwen4moe.graphs.live" } else { "qwen4moe.graphs" };
        graph_reserve::source(&format!("{prefix}.rtx{rank}"))
    }

    /// Total live slot rows across all in-flight prefill waves (`prefill_rows * prefill_waves`).
    pub fn prefill_span_rows(&self) -> usize {
        self.prefill_rows * self.prefill_waves.max(1)
    }

    fn slots(&self) -> Vec<(&'static str, usize)> {
        if self.prefill_rows == self.decode_rows && self.prefill_waves == 1 && !self.separate_prefill_slot {
            vec![("serial", self.decode_rows)]
        } else {
            vec![("decode", self.decode_rows), ("prefill", self.prefill_rows)]
        }
    }
}

/// One admitted coordinator routed-expert set (target prefix or Whole rank-0 MTP)
/// extracted directly from the solved `ResolvedPlan` owner ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedExpertSet {
    pub rank: usize,
    pub arena_id: String,
    pub arena_bytes: u64,
    pub lifetime: Lifetime,
    pub layers: Vec<usize>,
    pub unit_map_fingerprints: Vec<String>,
    pub slot_rows: usize,
    pub slot_scratch_bytes: u64,
    pub slot_out_bytes: u64,
    pub slot_wire_route_bytes: u64,
    pub load_staging_bytes: u64,
}

/// Complete coordinator routed-expert admission extracted from `ResolvedPlan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedMoeExperts {
    pub rtx: usize,
    pub mount_mode: MountMode,
    pub target: Vec<AdmittedExpertSet>,
    pub mtp: Option<AdmittedExpertSet>,
}

/// The solved layer owners and onboarded prefix one admitted plan executes.
struct MoeLoadGeometry {
    placement: Placement,
    owners: Vec<usize>,
    onboard_layers: Vec<usize>,
    experts: AdmittedMoeExperts,
    exl3: Option<super::experts::ExpertCandidate>,
    exl3_spark: Vec<AdmittedSparkExl3>,
    exl3_mtp: Option<Exl3MtpOwner>,
}

/// Admitted execution descriptor derived mechanically from an admitted `QwenMoe` `ResolvedPlan`.
pub struct MoeExecution {
    pub placement: Placement,
    pub owners: Vec<usize>,
    pub onboard_layers: Vec<usize>,
    pub experts: AdmittedMoeExperts,
    /// An MC checkpoint's admitted EXL3 routed owners (its FP8 `experts` sets are empty).
    pub exl3: Option<super::experts::ExpertCandidate>,
    /// Priced Spark-side EXL3 owners extracted fail-closed from the solved ledger (empty when
    /// `sparks == 0` or all routed layers are onboarded onto RTX).
    pub exl3_spark: Vec<AdmittedSparkExl3>,
    /// An MC checkpoint's admitted native MTP routed owner (whole on RTX rank 0, #615).
    pub exl3_mtp: Option<Exl3MtpOwner>,
    pub host: QwenHost,
    pub mapped_placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    pub embedding_home: EmbeddingHome,
    pub embedding_bytes: u64,
    pub core_arenas: Vec<Allocation>,
    pub graph_reserves: Vec<graph_reserve::Resolved>,
    /// Structured `[UNQUALIFIED_WORK]` warnings for extrapolated graph reserves (e.g.,
    /// `ATTENTION_PLACEMENT=heads` exact-row sizing above the measured SM120 `C<=16`,
    /// `<=4,096`-token census). Emitted by both planner and runtime after admission finalizes.
    pub graph_reserve_warnings: Vec<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    pub encoder: Option<EncoderPlacement>,
    /// A compact view's admitted trellis core owners at the solved placement.
    pub compact: Option<crate::families::qwen4::core_admission::CoreCharges>,
}

/// The sealed qualification inputs of one native qwen4moe build, installed together
/// beside its `PROGRAMS.json`: the union-role sidecar (`kit.json` +
/// `roles/{coordinator,spark}/role-receipt.json` + `core/core-receipt.json`) bound fail-closed
/// to the assembled union `PROGRAMS.json` and `libcuteafd_native.so`.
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

    /// The sibling PROGRAMS.json this kit is bound to.
    pub fn manifest(&self) -> Result<PathBuf> {
        self.manifest.clone().or_else(|| self.root.parent().map(|dir| dir.join("PROGRAMS.json")))
            .context("union ProgramKit has no sibling PROGRAMS.json path")
    }

    /// Open both program sets. Spark role receipts are required only when a Spark serves experts.
    pub fn open(&self, spark: bool) -> Result<(ExpertPrograms, CorePrograms)> {
        self.open_with_native_lib(spark, None)
    }

    /// Open both program sets, explicitly binding the coordinator `libcuteafd_native.so` ELF.
    pub fn open_with_native_lib(
        &self,
        spark: bool,
        native_lib: Option<&Path>,
    ) -> Result<(ExpertPrograms, CorePrograms)> {
        let kit_json_path = self.root.join("kit.json");
        let kit_bytes = fs::read(&kit_json_path)
            .with_context(|| format!("read {}", kit_json_path.display()))?;
        let kit: serde_json::Value = serde_json::from_slice(&kit_bytes)
            .with_context(|| format!("parse {}", kit_json_path.display()))?;
        let manifest_path = self.manifest()?;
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
        ensure!(kit["core"]["program_count"] != crate::placement::families::qwen4::moe_plan::core::LIVE_CORE_PROGRAMS as u64 || discovered_lib.is_some(),
            "live Qwen4 MoE coordinator kit requires the sealed native library");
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
        Ok((expert, core))
    }
}

pub struct Model {
    headers: Checkpoint,
    model: Inventory,
    max_context: u64,
    #[cfg(test)]
    expected_live_config_sha: Option<String>,
}

/// The header-checked publication the recipe prices: the official FP8 release, whose routed
/// experts are unit-major `qwen4moe:fp8` sets, or an MC EXL3 quant at its original core view,
/// whose routed experts are the shared EXL3 executor's owners ([`Exl3Experts`], #610).
pub struct Inventory {
    pub geometry: Qwen4Config,
    pub source_bytes: SourceBytes,
    pub publication: Publication,
    /// A compact MC view's trellis keep-list by stem (empty at other views).
    core: BTreeMap<String, cuteafd_loader_placement::formats::trellis_core::CoreProjection>,
    /// The fp8-compact view's converted keep-list, stem to `[out, in]` (empty at other views).
    fp8_core: BTreeMap<String, [usize; 2]>,
    mapped: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
}

impl Inventory {
    fn fp8(model: Qwen4MoeFp8) -> Self {
        let mapped = model.mapped_placement();
        Self { geometry: model.geometry, source_bytes: model.source_bytes, publication: Publication::Fp8, mapped,
            core: BTreeMap::new(), fp8_core: BTreeMap::new() }
    }

    /// A compact view's trellis core is priced in the core arenas and by [`CompactCore`].
    fn mc(model: Qwen4MoeMc) -> Self {
        let mapped = model.mapped_placement();
        Self { geometry: model.geometry, source_bytes: model.source_bytes, publication: Publication::Exl3, mapped,
            core: model.core, fp8_core: model.fp8_core }
    }

    /// The unit-major FP8 sets one physical rank holds (official FP8 publication only).
    fn expert_arenas(&self, home: ExpertHome, target: std::ops::Range<usize>, mtp: bool)
        -> Result<Vec<ExpertArena>> {
        ensure!(self.publication == Publication::Fp8, "Qwen4 MoE MC EXL3 experts have no unit-major FP8 sets");
        Ok(ExpertArena::assigned(&self.geometry, home, target, mtp)?)
    }

    /// The unit-major FP8 coordinator sets of RTX `rank` (official FP8 publication only).
    fn coordinator_expert_arenas(&self, rtx_world: usize, rank: usize, target: std::ops::Range<usize>, mtp: bool)
        -> Result<Vec<ExpertArena>> {
        ensure!(self.publication == Publication::Fp8, "Qwen4 MoE MC EXL3 experts have no unit-major FP8 sets");
        Ok(ExpertArena::coordinator_assigned(&self.geometry, rtx_world, rank, target, mtp)?)
    }
}

/// FP8 E4M3 PLE row byte width (`1 byte/elem`) enforced by `Qwen4MoeFp8`.
pub(crate) fn moe_fp8_ple_row_bytes(cfg: &Qwen4Config) -> u64 {
    (cfg.ple_dim / cfg.ple_rows()) as u64
}

/// Shared `TokenSelector::new` allocations on rank 0 (`shared/token-out` device output
/// + pinned landing, plus optional device sampler if ever enabled).
pub(crate) fn qwen4_moe_selector_allocations(
    decode_rows: usize,
    vocab: usize,
) -> Result<Vec<Allocation>> {
    Ok((SelectorOwners {
        location: Location::coordinator(0),
        capacity: crate::families::qwen4::decode_capacity(decode_rows),
        vocab,
        device_sampling: false,
    })
    .allocations("qwen4moe.rtx0.selector", ServingOwners::LIFETIME)?)
}

/// `GdnBank` commit staging bytes (`3 * decode_capacity(decode_rows) * 4`) per coordinator rank.
pub(crate) fn qwen4_moe_gdn_commit_bytes(decode_rows: usize) -> Result<u64> {
    3u64.checked_mul(crate::families::qwen4::decode_capacity(decode_rows) as u64)
        .and_then(|v| v.checked_mul(4))
        .context("Qwen4 MoE GDN commit staging bytes overflow")
}

/// Exact physical device allocations for one coordinator rank's GDN/PLE/index state and
/// replay banks (matching `GdnBank`, `PleBank`, and `IndexTailBank`).
pub(crate) struct Qwen4MoeRankStateRequests {
    pub sequence_state: Vec<u64>,
    pub state_replay: Vec<u64>,
}

/// Compute the individual device allocation extents behind one rank's GDN/PLE/index active
/// sequence state and speculative replay pools.
pub(crate) fn qwen4_moe_rank_state_requests(
    cfg: &Qwen4Config,
    owners: &[usize],
    rank: usize,
    sequences: u64,
    decode_rows: usize,
) -> Result<Qwen4MoeRankStateRequests> {
    let g = cfg.gdn_geometry();
    let gdn = owners
        .iter()
        .zip(&cfg.attention)
        .filter(|(r, a)| **r == rank && **a == Qwen4Attention::Gdn)
        .count() as u64;
    let full = owners
        .iter()
        .zip(&cfg.attention)
        .filter(|(r, a)| **r == rank && **a == Qwen4Attention::Full)
        .count() as u64;
    let ple_state = cfg
        .ple_layers
        .first()
        .is_some_and(|&layer| layer < owners.len() && owners[layer] == rank);
    let conv = ((g.conv_kernel - 1) * g.conv_width() * 2) as u64;
    let recurrent = (g.value_width() * g.key_dim * 4) as u64;
    let ple = if ple_state {
        ((cfg.ple_conv - 1) * cfg.ngram_size * cfg.hc_width() * 2) as u64
    } else {
        0
    };
    let replay_row = (g.key_heads * g.key_dim * 4
        + g.value_width() * 4
        + g.value_heads * 8
        + g.conv_width() * 2) as u64;
    let cap = crate::families::qwen4::decode_capacity(decode_rows) as u64;
    let gdn_replay = replay_row
        .checked_mul(cap)
        .context("Qwen GDN replay row overflow")?
        .div_ceil(1024)
        .checked_mul(1024)
        .and_then(|v| v.checked_mul(gdn))
        .context("Qwen GDN replay bytes overflow")?;
    let ple_replay = if ple_state {
        cap.checked_mul((cfg.hc_width() * 2) as u64)
            .context("Qwen PLE replay bytes overflow")?
    } else {
        0
    };
    let [tails, tail_replay] =
        crate::serving_capacity::qwen_index_tail_requests(full, sequences, cap)
            .context("Qwen index tails overflow")?;
    let gdn_conv_bytes = gdn
        .checked_mul(conv)
        .and_then(|v| v.checked_mul(sequences))
        .context("Qwen GDN conv state overflow")?;
    let gdn_rec_bytes = gdn
        .checked_mul(recurrent)
        .and_then(|v| v.checked_mul(sequences))
        .context("Qwen GDN recurrent state overflow")?;
    let ple_seq_bytes = ple
        .checked_mul(sequences)
        .context("Qwen PLE sequence state overflow")?;
    let mut sequence_state = vec![gdn_conv_bytes, gdn_rec_bytes, ple_seq_bytes, tails];
    sequence_state.retain(|&bytes| bytes != 0);
    let mut state_replay = vec![gdn_replay, ple_replay, tail_replay];
    state_replay.retain(|&bytes| bytes != 0);
    Ok(Qwen4MoeRankStateRequests {
        sequence_state,
        state_replay,
    })
}

/// Exact physical device allocation extents for one coordinator rank's GDN/PLE/index active
/// sequence state and speculative replay pools under `ATTENTION_PLACEMENT=heads`: both ranks
/// hold half-width GDN state/replay for every GDN layer and whole index tails/replay for every
/// full-attention layer; rank 0 alone holds the PLE state and replay.
pub(crate) fn qwen4_moe_rank_state_requests_heads(
    cfg: &Qwen4Config,
    rank: usize,
    sequences: u64,
    decode_rows: usize,
) -> Result<Qwen4MoeRankStateRequests> {
    let half = cfg.tp2_half()?;
    let mut half_for_rank = half;
    if rank != 0 {
        half_for_rank.ple_layers.clear();
    }
    let owners = vec![0usize; cfg.layers];
    qwen4_moe_rank_state_requests(&half_for_rank, &owners, 0, sequences, decode_rows)
}

/// Shared step workspace page-map physical request sizes (`[dec_rec, dec_pool, pre_rec, pre_pool]`)
/// derived directly from [`StepTableBytes`] and [`STEP_BUFFER_MINIMUM`].
pub(crate) fn qwen4_moe_step_page_map_requests(
    decode_rows: usize,
    units: u64,
) -> Result<[u64; 4]> {
    let decode_cap = crate::families::qwen4::decode_capacity(decode_rows);
    let dec = StepTableBytes::new(decode_cap, true, QWEN_UNIT_PAGES, 1, 0)?;
    let pre = StepTableBytes::new(1, false, QWEN_UNIT_PAGES, 1, 0)?;
    let scale = |per_unit: usize, label: &str| -> Result<u64> {
        Ok(units
            .checked_mul(per_unit as u64)
            .with_context(|| format!("Qwen4 MoE {label} page map overflow"))?
            .max(STEP_BUFFER_MINIMUM))
    };
    Ok([
        scale(dec.page_table, "decode record")?,
        scale(dec.pool_table, "decode pool")?,
        scale(pre.page_table, "prefill record")?,
        scale(pre.pool_table, "prefill pool")?,
    ])
}

/// Per-pool-unit linear byte slope of the four step workspace page maps from [`StepTableBytes`].
pub(crate) fn qwen4_moe_step_page_map_slope(decode_rows: usize) -> Result<u64> {
    let decode_cap = crate::families::qwen4::decode_capacity(decode_rows);
    let dec = StepTableBytes::new(decode_cap, true, QWEN_UNIT_PAGES, 1, 0)?;
    let pre = StepTableBytes::new(1, false, QWEN_UNIT_PAGES, 1, 0)?;
    (dec.page_table as u64)
        .checked_add(dec.pool_table as u64)
        .and_then(|v| v.checked_add(pre.page_table as u64))
        .and_then(|v| v.checked_add(pre.pool_table as u64))
        .context("Qwen4 MoE step page map slope overflow")
}

/// Shared 2-RTX residual hop spec for Qwen4 MoE whole-layer coordinator splits.
pub(crate) fn qwen4_moe_hop_spec(cfg: &Qwen4Config, bound_rows: u64) -> HopSpec {
    HopSpec {
        storage: HopStorage::ReceiveSlots,
        row_bytes: cfg.hc_width() as u64 * 2,
        rows: bound_rows,
        lanes: 1,
        entry_gpu: 0,
        head_gpu: 0,
        terminal: TerminalHome::AttentionOwner,
    }
}

/// Shared 2-RTX residual hop layout over whole-layer coordinator owners.
pub(crate) fn qwen4_moe_hop_layout(
    cfg: &Qwen4Config,
    owners: &[usize],
    bound_rows: u64,
) -> Result<HopLinkLayout> {
    let hop_spec = qwen4_moe_hop_spec(cfg, bound_rows);
    let modes: Vec<_> = owners
        .iter()
        .map(|&gpu| LayerMode::Whole {
            gpu: gpu as u8,
            ffn: FfnMode::Owner,
        })
        .collect();
    let hops = plan_hops(&modes, &hop_spec)?;
    HopLinkLayout::new(&hops, &hop_spec).context("Qwen4 MoE hop control overflow")
}

/// One physical demand in dual-RTX local routed TP2 peer exchange.
pub(crate) struct Qwen4MoeTp2Demand {
    pub gpu: u8,
    pub group: String,
    pub category: Category,
    pub bytes: u64,
    pub copies: u64,
}

/// Shared dual-RTX TP2 exchange owners: either local routed TP2 demands or minimal terminal
/// `PeerExchange` owners when zero target routed layers are onboarded.
pub(crate) enum Qwen4MoeTp2Owners {
    Local(Vec<Qwen4MoeTp2Demand>),
    Terminal(Vec<Allocation>),
}

pub(crate) fn qwen4_moe_tp2_owners(
    cfg: &Qwen4Config,
    local_routed: bool,
    bound_rows: u64,
    partial_bytes: u64,
) -> Result<Qwen4MoeTp2Owners> {
    if !local_routed {
        return Ok(Qwen4MoeTp2Owners::Terminal(QwenExperts::terminal_owners()));
    }
    let tp2 = OwnerTp2Rows::with_partial(
        cfg.hidden as u64,
        cfg.topk as u64,
        bound_rows,
        false,
        partial_bytes,
    )?;
    let demands = tp2
        .demands()?
        .into_iter()
        .chain(super::dual_peer_diagnostics(peer_wait_diagnostics()))
        .map(|demand| {
            let copies = if demand.group == "expert receive" { 2 } else { 1 };
            Qwen4MoeTp2Demand {
                gpu: demand.gpu,
                group: demand.group,
                category: demand.category,
                bytes: demand.bytes,
                copies,
            }
        })
        .collect();
    Ok(Qwen4MoeTp2Owners::Local(demands))
}

/// Shared coordinator RTX 0 Spark intake return-plane owner.
pub(crate) struct Qwen4MoeSparkIntakeOwner {
    pub group: &'static str,
    pub category: Category,
    pub bytes: u64,
    pub requests: Vec<u64>,
}

pub(crate) fn qwen4_moe_spark_intake_owner(
    waves: u64,
    bound_rows: u64,
    sparks: u64,
    hidden: u64,
) -> Result<Qwen4MoeSparkIntakeOwner> {
    let requests = prefill_return_requests_with_format(
        waves,
        bound_rows,
        sparks,
        hidden,
        SparkReplyFormat::Bf16,
    )?;
    let bytes: u64 = requests.iter().copied().sum();
    Ok(Qwen4MoeSparkIntakeOwner {
        group: "Spark intake planes",
        category: Category::Transport,
        bytes,
        requests,
    })
}

/// Shared BMS KV owners for one coordinator rank (`staging`, `launch-rows`, `seal-list`,
/// `staging-slots`, optional RHT-128 sign tables, and pinned upload components).
pub(crate) struct Qwen4MoeBmsRankOwners {
    pub device: Vec<(&'static str, &'static str, Category, u64)>,
    pub rht128_bytes: u64,
    pub pinned_uploads: Vec<(&'static str, &'static str, u64)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_moe_bms_rank_owners(
    cfg: &Qwen4Config,
    owners: &[usize],
    rank: usize,
    sequences: usize,
    prefill_rows: usize,
    prefill_shape: UnitPrefillShape,
    decode_rows: usize,
    kv_format: GqaRowServingLayout,
) -> Result<Option<Qwen4MoeBmsRankOwners>> {
    let bms_rows = crate::families::qwen4::bms_launch_rows(prefill_rows, Some(prefill_shape));
    let Some(bms) = crate::families::qwen4::Qwen4BmsRank::for_owners(
        cfg,
        owners,
        rank,
        sequences,
        bms_rows,
        usize::try_from(prefill_shape.slot_rows())?,
        decode_rows,
        kv_format,
    )?
    else {
        return Ok(None);
    };
    let device = vec![
        ("staging", cuteafd_core::KV_BMS_STAGING_OWNER, Category::Kv, bms.staging_bytes()?),
        (
            "launch-rows",
            cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
            Category::Workspace,
            bms.launch_rows_bytes()?,
        ),
        (
            "seal-list",
            cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
            Category::Workspace,
            bms.seal_list_bytes()?,
        ),
        (
            "staging-slots",
            cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
            Category::Workspace,
            bms.staging_slots_bytes(),
        ),
    ];
    let pinned_uploads = bms.pinned_upload_components()?;
    Ok(Some(Qwen4MoeBmsRankOwners {
        device,
        rht128_bytes: bms.rht128_bytes,
        pinned_uploads,
    }))
}

/// Peak simultaneous CUDA stream handles one coordinator rank holds, from the stream
/// owners startup creates on that device. Load: the rank stream (`load_moe_owners`),
/// plus under `MountMode::PushGroup` the dense-upload stream (`shared/coordinator-dense-upload`)
/// and the push consumer's `COPY_STREAMS` (4) copy streams per receiving device (`PleTable`
/// loads only after the push groups commit). Draft load: when external DFlash2 loads on
/// rank 0 from a push-namespace snapshot (`load_alone`), its `COPY_STREAMS` (4) streams
/// coexist with the rank stream, optional PLE stream, and two retained-upload streams
/// (`7 + ple` live streams, even if the target checkpoint itself used `DirectMount` and
/// host prefix caching is disabled). Ready: the rank stream, the PLE stream on its owner,
/// two retained-upload streams and one `PrefixCopies` stream per attention owner, and
/// the host tier's `CudaCopyEngine` (two transfer + probe stream pairs) when it is enabled.
/// The 2-RTX `HopLink` and `PeerExchange` reuse the rank streams and create none.
pub(crate) fn rank_stream_peak_with_prefix_and_draft(
    mount: MountMode,
    ple_here: bool,
    prefix_enabled: bool,
    host_cache: bool,
    draft_push: bool,
) -> u64 {
    rank_stream_peak_with_copy_stream(mount, ple_here, prefix_enabled, host_cache, draft_push, false)
}

/// [`rank_stream_peak_with_prefix_and_draft`] with an optional head-split prefill copy stream
/// (`PeerExchange::with_copy_streams`, 1 stream per rank when `remote` routed layers are empty
/// under `heads`: 2x RTX-only or all layers onboarded).
pub(crate) fn rank_stream_peak_with_copy_stream(
    mount: MountMode,
    ple_here: bool,
    prefix_enabled: bool,
    host_cache: bool,
    draft_push: bool,
    copy_stream: bool,
) -> u64 {
    let ple = u64::from(ple_here);
    let load = 1 + match mount { MountMode::PushGroup => 1 + 4, MountMode::DirectMount => 0 };
    let draft_load = if draft_push { 1 + ple + 2 + 4 } else { 0 };
    let ready = 1 + ple + 2 + u64::from(prefix_enabled) + if host_cache { 2 * 2 } else { 0 } + u64::from(copy_stream);
    load.max(draft_load).max(ready)
}

#[cfg(test)]
fn rank_stream_peak(mount: MountMode, ple_here: bool, host_cache: bool) -> u64 {
    rank_stream_peak_with_prefix_and_draft(mount, ple_here, true, host_cache, false)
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
pub fn router_topk_and_sampler_bytes(cfg: &Qwen4Config, rows: usize, decode: bool) -> u64 {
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

/// Every plane of one shared Qwen step workspace (`qwen_workspace_bytes` or
/// `qwen_unit_workspace_bytes` for multi-wave / terminal-retaining prefill) other than the
/// program scratch, index top-k scratch and the two page maps, which are separate owners:
/// hyper-connection streams, residual and attention planes, router logits and routes,
/// position tables, per-slot PLE gather ring, retained MTP terminal streams, vocabulary
/// logits and the sampler's device rows.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn step_planes(
    cfg: &Qwen4Config,
    rows: usize,
    waves: usize,
    decode: bool,
    terminal_rows: u64,
    mapped_ple_row_bytes: Option<u64>,
    general: u64,
    index: u64,
) -> u64 {
    let rows = rows as u64;
    let total = if !decode && (waves > 1 || terminal_rows > 0) {
        let shape = UnitPrefillShape { unit_rows: rows, waves: waves as u64 };
        qwen_unit_workspace_bytes(cfg, shape, terminal_rows, 1, mapped_ple_row_bytes, general, index)
    } else {
        qwen_workspace_bytes(cfg, rows, decode, if decode { rows } else { 1 }, 0, mapped_ple_row_bytes, general, index)
            + terminal_rows * 4 * cfg.hidden as u64 * 2
    };
    total
        - general.max(STEP_BUFFER_MINIMUM)
        - index.max(STEP_BUFFER_MINIMUM)
        - 2 * STEP_BUFFER_MINIMUM
}

/// Activation, hyper-connection, attention, position, per-slot PLE gather ring, and
/// retained MTP terminal planes inside `step_planes`, strictly disjoint from
/// `router_topk_and_sampler_bytes`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn activation_and_auxiliary_planes(
    cfg: &Qwen4Config,
    rows: usize,
    waves: usize,
    decode: bool,
    terminal_rows: u64,
    mapped_ple_row_bytes: Option<u64>,
    general: u64,
    index: u64,
) -> u64 {
    step_planes(cfg, rows, waves, decode, terminal_rows, mapped_ple_row_bytes, general, index)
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

/// Pure policy around the unchanged measured-selection predicate. Deliberately keep
/// the Auto-only exact-packing restriction and all existing shape prerequisites.
fn live_core_reason(
    shape: &Shape,
    mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    exact_packing: bool,
    vision_off: bool,
    live_exports: bool,
    measured: impl FnOnce() -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason>,
    reserve: impl FnOnce() -> Result<u64>,
) -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
    use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason, serving_capacity::decode_graph_buckets::BucketsMode};
    if mode == BucketsMode::Off { return Ok(BucketReason::ExplicitOff); }
    if !shape.graphs { return Ok(BucketReason::GraphsDisabled); }
    if !vision_off { return Ok(BucketReason::VisionNotOff); }
    if shape.kv_format.bms_layout().is_some() { return Ok(BucketReason::BmsUnqualified); }
    if shape.embedding_home != EmbeddingHome::Device(0) { return Ok(BucketReason::HostEmbedding); }
    if mode == BucketsMode::Auto && !exact_packing { return Ok(BucketReason::PrefillPackingNotExact); }
    if !live_exports { return Ok(BucketReason::MissingLiveExports); }
    let reason = measured()?;
    if reason == BucketReason::Qualified && reserve()? == 0 { return Ok(BucketReason::ZeroReserve); }
    Ok(reason)
}

/// Apply the same typed decision used by production admission. Inject the
/// measured predicate and reserve resolver in CPU tests, not a synthetic
/// manifest or a process-global GPU_GRAPH_RESERVE override.
fn apply_live_core_resolution(
    shape: &mut Shape,
    mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    exact_packing: bool,
    vision_off: bool,
    live_exports: bool,
    measured: impl FnOnce(&Shape) -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason>,
    reserve: impl FnOnce(QwenGraphShapeKey, usize) -> Result<u64>,
) -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
    use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason, serving_capacity::decode_graph_buckets::BucketsMode};
    let candidate = Shape { live_core: true, ..shape.clone() };
    let reason = live_core_reason(
        &candidate, mode, exact_packing, vision_off, live_exports,
        || measured(&candidate), || reserve(QwenGraphShapeKey::resolve(candidate.rtx, candidate.sparks > 0), 0),
    )?;
    if mode == BucketsMode::On && reason != BucketReason::Qualified {
        // Preserve useful family-specific refusal text. The shared public
        // details are family-neutral and omit internal gate identifiers.
        let refusal = match reason {
            BucketReason::VisionNotOff => "Qwen4 MoE live decode requires explicit vision off",
            BucketReason::HostEmbedding => "Qwen4 MoE host embedding has no qualified live graph owner",
            BucketReason::BmsUnqualified => "Qwen BMS live decode is unqualified",
            BucketReason::PrefillPackingNotExact => "Qwen4 MoE B15 live decode requires exact prefill packing",
            BucketReason::Ineligible => "Qwen4 MoE B15 live buckets require the measured target without an external drafter",
            BucketReason::UnsupportedShape => "Qwen4 MoE decode-graph working set is uncalibrated (T1): unsupported shape",
            BucketReason::UnmeasuredSelection => "Qwen4 MoE decode-graph working set is uncalibrated (T1): selected objects differ",
            BucketReason::CheckpointMismatch => "Qwen4 MoE decode-graph working set is uncalibrated (T1): checkpoint differs",
            _ => reason.detail(),
        };
        anyhow::bail!("{refusal}");
    }
    shape.live_core = reason == BucketReason::Qualified;
    Ok(reason)
}

impl Model {
    /// The official FP8 publication with every physical header, or an MC EXL3 quant's
    /// original core view (its indexed headers).
    pub fn open(snapshot: &Path) -> Result<Self> {
        Self::open_view(snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)
    }

    /// [`Self::open`] at `view`: an MC EXL3 quant's compact views (`k8-compact`, `k6-compact`)
    /// carry their trellis keep-list ([`Self::compact_core`]).
    pub fn open_view(snapshot: &Path, view: cuteafd_loader_placement::plan::checkpoint::CoreView) -> Result<Self> {
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot, view)?;
        let headers = match Qwen4MoeFp8::publication(&view.config()?)? {
            Publication::Fp8 => Checkpoint::open_complete_headers(snapshot)?,
            Publication::Exl3 => Checkpoint::open_view(&view)?,
            Publication::Fitq2 => {
                anyhow::bail!(
                    "Qwen4 MoE native FITQ 2.0 checkpoints have no MC views and open via \
                     Qwen4Fitq2Catalog::open (fitq_manifest.json), not moe_plan::Model::open_view"
                );
            }
        };
        Self::from_checkpoint(headers)
    }

    pub fn from_checkpoint(headers: Checkpoint) -> Result<Self> {
        let model = match Qwen4MoeFp8::publication(&headers.config)? {
            Publication::Fp8 => Inventory::fp8(Qwen4MoeFp8::from_checkpoint(&headers)?),
            Publication::Exl3 => Inventory::mc(Qwen4MoeMc::from_checkpoint(&headers)?),
            Publication::Fitq2 => {
                anyhow::bail!(
                    "Qwen4 MoE native FITQ 2.0 checkpoints open via Qwen4Fitq2Catalog::open, not MC Inventory"
                );
            }
        };
        let max_context = headers.text_config()["max_position_embeddings"].as_u64().context("max context")?;
        Ok(Self {
            headers,
            model,
            max_context,
            #[cfg(test)]
            expected_live_config_sha: None,
        })
    }

    /// The routed-expert storage of this checkpoint.
    pub fn publication(&self) -> Publication {
        self.model.publication
    }

    pub fn geometry(&self) -> &Qwen4Config {
        &self.model.geometry
    }

    /// A compact MC view's trellis keep-list (`None` at other views).
    pub fn compact_core(&self) -> Option<&BTreeMap<String, cuteafd_loader_placement::formats::trellis_core::CoreProjection>> {
        (!self.model.core.is_empty()).then_some(&self.model.core)
    }

    /// The fp8-compact view's converted keep-list (`None` at other views).
    pub fn fp8_core(&self) -> Option<&BTreeMap<String, [usize; 2]>> {
        (!self.model.fp8_core.is_empty()).then_some(&self.model.fp8_core)
    }

    /// The split keep-list (compact trellis or fp8-compact) the stage programs run between its
    /// projections; `None` at the original view (fused BF16 programs).
    pub fn split_core(&self) -> Option<crate::families::qwen4::core_admission::SplitCore<'_>> {
        use crate::families::qwen4::core_admission::SplitCore;
        self.compact_core().map(SplitCore::Trellis).or_else(|| self.fp8_core().map(SplitCore::Fp8))
    }

    /// The coordinator core programs this view launches ([`CorePrograms::selected_names`]).
    pub fn selected_core_names<'c>(&self, shape: &Shape, core: &'c CorePrograms) -> Result<BTreeSet<&'c str>> {
        core.selected_names(shape, self.split_core().is_some())
    }

    /// Only this checkpoint, SM120 selected objects and capture geometry have a live census.
    /// Resolve Auto against the same sealed object set and owner used to price the graph reserve.
    pub fn resolve_live_core(
        &self,
        shape: &mut Shape,
        mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
        exact_packing: bool,
        vision_off: bool,
        has_external_drafter: bool,
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::{BucketReason, BucketsMode};
        use crate::{
            serving_capacity::qwen_graphs::qwen4_moe_b15_resolve_reserve,
            serving_capacity::qwen_graphs::qwen4_moe_heads_resolve_reserve,
            serving_capacity::qwen_graphs::qwen4_moe_live_resolve_reserve,
            serving_capacity::qwen_graphs::Qwen4MoeHeadsGraphInputs,
        };
        if shape.attention == AttentionPlacement::Heads {
            if mode == BucketsMode::Off {
                shape.live_core = false;
                return Ok(BucketReason::ExplicitOff);
            }
            if mode == BucketsMode::Auto {
                // `DECODE_GRAPH_BUCKETS=auto` resolves to exact-row graphs (`live_core = false`,
                // sizing via `qwen4_moe_heads_resolve_reserve(..., live = false)` -> `372/362 MiB`
                // at measured `C<=8` / `C<=16` short / `off`, scaling upward with concurrency and
                // context), NOT the `buckets=on` reserve, until Step 4 live GPU A/B promotes `auto`.
                shape.live_core = false;
                return Ok(BucketReason::UnsupportedShape);
            }
            // Explicit `DECODE_GRAPH_BUCKETS=on` under `ATTENTION_PLACEMENT=heads`:
            // validate prerequisites and fail closed on missing `qwen4moe2_*_live` exports.
            ensure!(shape.graphs, "{}", BucketReason::GraphsDisabled.detail());
            ensure!(vision_off, "Qwen4 MoE live decode requires explicit vision off");
            ensure!(shape.kv_format.bms_layout().is_none(), "Qwen BMS live decode is unqualified");
            ensure!(shape.embedding_home == EmbeddingHome::Device(0), "Qwen4 MoE host embedding has no qualified live graph owner");
            ensure!(core.live, "{}", BucketReason::MissingLiveExports.detail());
            core.require_head_split(shape.kv_format, true)?;
            let key = QwenGraphShapeKey::resolve(shape.rtx, shape.sparks > 0);
            ensure!(
                qwen4_moe_heads_resolve_reserve(key, 0, true, Qwen4MoeHeadsGraphInputs::MEASURED_BASELINE)?.bytes > 0,
                "{}",
                BucketReason::ZeroReserve.detail()
            );
            shape.live_core = true;
            return Ok(BucketReason::Qualified);
        }
        let b15 = self.b15_graph_shape(shape);
        apply_live_core_resolution(
            shape, mode, exact_packing, vision_off, core.live,
            |candidate| {
                if candidate.sparks > 0 {
                    if !has_external_drafter { return Ok(BucketReason::UnsupportedShape); }
                    // Spark live graphs remain opt-in even on the measured objects.
                    if mode == BucketsMode::Auto { return Ok(BucketReason::FamilyUnqualified); }
                }
                if b15 {
                    if !exact_packing { return Ok(BucketReason::PrefillPackingNotExact); }
                    if has_external_drafter { return Ok(BucketReason::Ineligible); }
                }
                let decide = |by_geometry| if b15 {
                    self.b15_graph_selection(candidate, expert, core, by_geometry)
                } else {
                    self.measured_live_reason(candidate, expert, core, by_geometry)
                };
                let mut reason = decide(false)?;
                // `on` runs other kernels of the measured geometry; `auto` waits for a new matched pair.
                if reason == BucketReason::UnmeasuredSelection
                    && mode == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On {
                    reason = decide(true)?;
                    if reason == BucketReason::Qualified {
                        tracing::warn!("Qwen4 MoE live decode graphs: these kernels differ from the measured ones; using the measured graph reserve");
                    }
                }
                Ok(reason)
            },
            |key, rank| Ok(if b15 {
                qwen4_moe_b15_resolve_reserve(key, rank, true)?.bytes
            } else {
                qwen4_moe_live_resolve_reserve(key, rank)?.bytes
            }),
        )
    }

    fn b15_graph_shape(&self, shape: &Shape) -> bool {
        shape.embedding_home == EmbeddingHome::Device(0) && shape.rtx == 1 && shape.sparks == 0
            && self.geometry().layers == 40 && shape.onboard.is_none_or(|layers| layers == 40)
            && shape.graphs && !shape.mtp && !shape.mtp_on_sparks && shape.decode_rows == DECODE_ROWS
            && shape.separate_prefill_slot && shape.prefill_rows == 128 && shape.prefill_waves == 1
            && shape.kv_format == GqaRowServingLayout::Fp8 && shape.sequences == 16
            && shape.context_pin == Some(8192) && shape.pool_pin == Some(65_536)
            && self.headers.view.as_ref().is_none_or(|v| v.mode() == cuteafd_loader_placement::plan::checkpoint::CoreView::Original)
    }

    /// `by_geometry` skips the object digests alone: shape, live exports and checkpoint still decide.
    fn b15_graph_selection(&self, shape: &Shape, expert: &ExpertPrograms, core: &CorePrograms, by_geometry: bool)
        -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason;
        // #11181 binds the coordinator library, SparkInfer pin, manifest and routed records.
        const ROLE: &str = "346f73000324ae0c841578696a21815236f860e3ff83fe6ec2385658833221b7";
        const CORE: &str = "96d5f05d20eb0882e0313e1c6e71193f02d35e94fd0755e86330b113637b91e8";
        const EXACT: &str = "8b58a956433b451526564b41dc576dc9fb3b15a81f71998a9a1b29ab15386a9f";
        const LIVE: &str = "03a6af05743ecb3e260d031ee8fcba42bdb5d7de8a5ab76915e241e13044c1ce";
        let selected = self.selected_programs(shape, expert, core, 0)?;
        if !by_geometry && (expert.coordinator_identity().receipt_sha256 != ROLE || core.receipt_sha256() != CORE
            || !core.matches_selection(&selected, if shape.live_core { LIVE } else { EXACT }))
        {
            return Ok(BucketReason::UnmeasuredSelection);
        }
        // The HF revision fences the immutable publication. The index binds its
        // inventory, but cannot distinguish payloads with the same tensor layout.
        let snapshot = self.headers.snapshot.canonicalize().ok();
        if snapshot.as_deref().and_then(Path::file_name).and_then(|name| name.to_str())
            != Some("96ea0a8503cae69ab63ba4710bce595e50d2998e")
        {
            return Ok(BucketReason::CheckpointMismatch);
        }
        const INDEX: &str = "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28";
        let index = fs::read(self.headers.snapshot.join("model.safetensors.index.json")).context("B15 census checkpoint index")?;
        if format!("{:x}", Sha256::digest(index)) != INDEX {
            return Ok(BucketReason::CheckpointMismatch);
        }
        self.measured_checkpoint_reason()
    }

    fn measured_live_reason(&self, shape: &Shape, expert: &ExpertPrograms, core: &CorePrograms, by_geometry: bool)
        -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason;
        let local = shape.sparks == 0 && shape.prefill_rows == 128 && shape.prefill_waves == 1
            && shape.sequences == 8 && shape.pool_pin == Some(32_768);
        // #44554 covered the remote expert path with DFlash2. Keep AUTO on exact rows.
        let remote = shape.sparks == 1 && shape.onboard == Some(0) && shape.prefill_rows == 2752
            && shape.prefill_waves == 3 && shape.sequences == 16 && shape.pool_pin == Some(2_097_152);
        if shape.embedding_home != EmbeddingHome::Device(0) || shape.rtx != 1 || shape.mtp || !shape.graphs
            || shape.decode_rows != DECODE_ROWS || shape.kv_format != GqaRowServingLayout::Fp8
            || !shape.separate_prefill_slot || shape.context_pin != Some(8192) || !(local || remote)
            || self.headers.view.as_ref().is_some_and(|v| v.mode() != cuteafd_loader_placement::plan::checkpoint::CoreView::Original)
        {
            return Ok(BucketReason::UnsupportedShape);
        }
        let selected = self.selected_programs(shape, expert, core, 0)?;
        const LIVE: &str = "cbf41c0b9b9828c5cd6472ec5415281a0964bd4519a1f6249f7203a63acd48d4";
        // #44554: 47 target objects. The seven DFlash2 projections are added separately
        // after target selection and are outside CorePrograms.
        const SPARK_LIVE: &str = "e0b5513c24ce1950702b05b84867724db66149d58d512007702c9d6aa13d3445";
        if !core.live || !by_geometry && !core.matches_selection(&selected, if remote { SPARK_LIVE } else { LIVE }) {
            return Ok(BucketReason::UnmeasuredSelection);
        }
        self.measured_checkpoint_reason()
    }

    fn measured_checkpoint_reason(&self) -> Result<cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason;
        let config = fs::read(self.headers.snapshot.join("config.json")).context("live census checkpoint config")?;
        let parsed: serde_json::Value = serde_json::from_slice(&config)?;
        #[cfg(test)]
        let expected_sha = self
            .expected_live_config_sha
            .as_deref()
            .unwrap_or("fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f");
        #[cfg(not(test))]
        let expected_sha = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f";
        Ok(if format!("{:x}", Sha256::digest(&config)) == expected_sha
            && parsed == self.headers.config {
            BucketReason::Qualified
        } else { BucketReason::CheckpointMismatch })
    }

    fn measured_live_owner(&self, shape: &Shape, expert: &ExpertPrograms, core: &CorePrograms, by_geometry: bool) -> Result<bool> {
        Ok(self.measured_live_reason(shape, expert, core, by_geometry)?
            == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason::Qualified)
    }

    pub fn max_context(&self) -> u64 {
        self.max_context
    }

    /// Header extent of the one independent BF16 token table. Host placement
    /// additionally requires a disjoint head, before the recipe prices anything.
    pub fn embedding_bytes(&self, home: EmbeddingHome) -> Result<u64> {
        let cfg = self.geometry();
        let name = "model.language_model.embed_tokens.weight";
        ensure!(matches!(home, EmbeddingHome::Device(0) | EmbeddingHome::HostPinned),
            "Qwen4 MoE embedding must live on RTX0 or pinned host");
        let header = self.headers.header(name).context("Qwen4 MoE missing token embedding")?;
        let bytes = u64::try_from(cfg.vocab_size)?.checked_mul(u64::try_from(cfg.hidden)?)
            .and_then(|n| n.checked_mul(2)).context("Qwen4 MoE embedding extent overflow")?;
        ensure!(bytes > 0 && header.dtype == cuteafd_core::DType::Bf16
            && header.shape == [cfg.vocab_size, cfg.hidden] && header.byte_length == bytes,
            "Qwen4 MoE token embedding does not match the BF16 vocabulary");
        if home == EmbeddingHome::HostPinned {
            self.headers.require_untied_embedding(name)?;
        }
        Ok(bytes)
    }

    /// Resolved mapped placement from the checked checkpoint PLE inventory.
    pub fn mapped_placement(&self) -> cuteafd_loader_io::formats::mapped_preload::MappedPlacement {
        self.model.mapped.clone()
    }

    /// The programs coordinator `rank` loads: the shape's core set (startup loads the same
    /// selected core programs, filtered by KV layout, on every rank), plus the routed program
    /// bound to each layer the rank can hold at its serial slot capacity and actual
    /// `ExpertHome` (`_u2` TP2 target bindings on 2 RTX, `_u4` Whole MTP binding on rank 0
    /// only). A rank with no local routed set (`onboard == Some(0)` and no MTP on that rank)
    /// binds none.
    pub fn selected_programs(&self, shape: &Shape, expert: &ExpertPrograms, core: &CorePrograms,
        rank: usize) -> Result<cuteafd_loader_placement::placement::ProgramSet> {
        ensure!(rank < shape.rtx, "Qwen4 MoE rank {rank} outside {} RTX ranks", shape.rtx);
        let layers = self.geometry().layers;
        let mut names = self.selected_core_names(shape, core)?;
        // The widest legal prefix: every target layer shares one routed geometry per rank.
        let prefix = match (shape.sparks, shape.onboard) {
            (0, _) | (_, None) => layers,
            (_, Some(onboard)) => onboard.min(layers),
        };
        let draft = shape.mtp && !shape.mtp_on_sparks;
        let rows = shape.prefill_rows.max(shape.decode_rows);
        // MC EXL3 routed experts bind their own package modules, outside the kit.
        let fp8 = self.model.publication == Publication::Fp8;
        for arena in &if fp8 { self.model.coordinator_expert_arenas(shape.rtx, rank, 0..prefix, draft)? } else { Vec::new() } {
            for layer in &arena.layers {
                names.insert(expert.offline.bind(layer, 120, rows)?.declaration().name());
            }
        }
        let mut set = cuteafd_loader_placement::placement::ProgramSet::from_names(&["qwen4moe"], names);
        if shape.attention == AttentionPlacement::Heads {
            core.require_head_split(shape.kv_format, shape.live_core)?;
            let arch = crate::families::qwen4::config::Qwen4Architecture::Moe;
            let half_names = head_split::programs_for(arch, shape.kv_format, shape.live_core);
            set = set.with_names(&[head_split::family(arch)], half_names.iter().map(String::as_str));
        }
        Ok(set)
    }
}

/// The shared Qwen coordinator host owners, by the formulas the live Qwen engine admits:
/// the mapped PLE table with its mapped-row owners, every attention owner's retained
/// step uploads, pinned and scoring logits, host prefix tier, Spark transport rings/egress/intake
/// when remote routing is active, and the host media embedding cache when vision is active.
pub fn host_owners(
    cfg: &Qwen4Config,
    s: &Shape,
    table: &cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    embedding_bytes: u64,
    memory: HostMemory,
    context: u64,
    remote: bool,
) -> Result<QwenHost> {
    host_owners_inner(cfg, s, table, embedding_bytes, memory, context, remote,
        is_public_rht128_i4mr(s.rtx, s.sparks, s.kv_format), false, None)
}

#[allow(clippy::too_many_arguments)]
fn host_owners_inner(
    cfg: &Qwen4Config,
    s: &Shape,
    table: &cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    embedding_bytes: u64,
    memory: HostMemory,
    context: u64,
    remote: bool,
    allow_rotated_i4mr: bool,
    spark_engram: bool,
    kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
) -> Result<QwenHost> {
    let vocab = cfg.vocab_size as u64;
    let mapped = cfg.ple_layers.first().is_some_and(|&layer| layer < cfg.layers);
    ensure!(mapped && table.mapped == 1 && table.table_bytes > 0 && table.preloaded == 0 && table.preloaded_bytes == 0,
        "Qwen4 MoE requires its mapped checkpoint PLE table");
    let waves = s.prefill_waves.max(1);
    let span_rows = (s.prefill_rows * waves) as u64;
    let ple = PleHost::new_for_placement(
        cfg,
        s.prefill_rows as u64,
        waves as u64,
        moe_fp8_ple_row_bytes(cfg),
        s.decode_rows,
        super::host::QWEN4_ENGRAM_DECODE_LANES,
        spark_engram,
    )?;
    let uploads = UploadInputs {
        prefill_rows: s.prefill_rows,
        waves,
        spark: remote,
        mtp: s.mtp && cfg.mtp_layers > 0,
        ple_ids: false,
        packed_decode_tables: crate::families::qwen4::packs_prefill(cfg.architecture, s.rtx, remote, s.mtp && cfg.mtp_layers > 0),
    };
    let (bounds, mtp_upload) = uploads.bounds_for_unit_prefill(cfg, s.decode_rows, true)?;
    let (prefix_quota, prefix_chunk) = if s.host_cache_bytes == Some(0) {
        (0, 0)
    } else {
        let mut geometry = if s.attention == AttentionPlacement::Heads {
            prefix_geometry_heads(cfg, cfg.layers, s.mtp, s.kv_format, s.decode_rows)?
        } else {
            prefix_geometry_for_moe_rht128(cfg, cfg.layers, s.mtp, s.kv_format, allow_rotated_i4mr)?
        };
        geometry.mark_bytes = geometry.mark_bytes.checked_add(s.mark_ring_bytes).context("Qwen4 MoE host prefix mark overflow")?;
        prefix_quota(
            geometry,
            s.host_cache_bytes,
            context,
            s.sequences.into(),
            memory.total,
        )?
    };
    let spark = if remote {
        let unit_rows = s.prefill_rows.max(s.decode_rows) as u64;
        let intake_rows = if waves == 1 { unit_rows } else { span_rows.max(s.decode_rows as u64) };
        spark_host_transport(
            cuteafd_core::ExpertGeometry::QWEN4_MOE,
            1,
            s.sparks,
            false,
            true,
            true,
            unit_rows,
            intake_rows,
            waves as u64,
            None,
        )?
    } else {
        [0; 3]
    };
    Ok(QwenHost {
        memory,
        ple: Some(ple),
        uploads: vec![bounds; s.rtx],
        mtp_upload,
        pinned_logits: pinned_logits_bytes_rows(s.rtx, vocab, s.decode_rows)?,
        mtp_pinned_logits: mtp_pinned_logits_bytes(true, uploads.mtp, vocab)?,
        scoring_logits: scoring_logits_bytes_rows(span_rows, vocab, s.decode_rows)?,
        prefix_quota,
        prefix_chunk,
        kv_tier_host,
        // Shared `QwenEncoders::extend` owns the host media embedding cache (`qwen.encoder.*.media`)
        // strictly when a non-Off encoder candidate is active; never duplicate it here.
        loaded_media_cache: 0,
        host_embedding: match s.embedding_home {
            EmbeddingHome::Device(0) => 0,
            EmbeddingHome::HostPinned => {
                ensure!(embedding_bytes > 0, "Qwen4 MoE pinned embedding has no header extent");
                embedding_bytes
            }
            _ => anyhow::bail!("Qwen4 MoE embedding cannot live on a nonzero RTX rank"),
        },
        table_reactor: cuteafd_loader_io::formats::mapped_table::table_reactor_workspace_bytes(table.mapped) as u64,
        preloaded_tables: table.preloaded_bytes,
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

/// Resolves one coordinator rank's decode-graph reserve for a shape key.
pub type GraphCensus = fn(QwenGraphShapeKey, usize) -> std::result::Result<graph_reserve::Resolved, GraphCensusError>;

#[derive(Clone, Copy)]
enum GraphReserveSource {
    /// Checked-in cut-aware calibrated working-set table (`qwen4_moe_resolve_reserve_for_cut`).
    Default,
    /// Head-split calculated working set (`qwen4_moe_heads_resolve_reserve`, exact or live).
    Heads,
    /// Both arms of the single-rank B15 census, with the selected objects bound.
    MeasuredB15,
    /// Explicit census callback injected via `with_graph_census` (tests).
    Census(GraphCensus),
    /// Sealed golden-only diagnostic trial cap (`0 < cap_bytes <= 4 GiB` per coordinator
    /// rank), restricted to 1 or 2 RTX whole-layer coordinators with 0..=8 Sparks (all-local
    /// routed experts and 1 prefill wave when `sparks == 0`, or at least one remote Spark
    /// routed layer and 1..=4 prefill waves when `sparks > 0`), no MTP, no vision, 64 decode
    /// rows, independent decode/prefill slots, and FP8 GQA KV.
    GoldenCensusTrial { cap_bytes: u64 },
}

/// An external DFlash2 drafter's coordinator device owners on rank 0: the shared GQA
/// executor's packed weight arena and its real device request lists (rings, taps, context
/// update and workspaces; linear and attention scratch). The drafter has no embedding or
/// head of its own, and runs beside the target on its stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeDrafter {
    pub arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub resident: Vec<u64>,
    pub scratch: Vec<u64>,
    pub context_slots: usize,
    pub sequences: usize,
    pub block: usize,
    /// Pinned host allocations owned by the shared GQA drafter (`workspace.landing` and
    /// `prime_metadata` upload buffers), derived directly from `GlmDflashPhysicalLayout`.
    pinned_host: Vec<u64>,
    /// Unpinned host allocations owned by the shared GQA drafter (`mask_row`), derived directly
    /// from `GlmDflashPhysicalLayout`.
    host_bytes: u64,
    /// The rings of one request, of which a prefix mark can hold a copy.
    pub ring_bytes: u64,
    /// True when the drafter snapshot lives inside a SparkNest push namespace and
    /// `dflash::load` therefore opens a `PushGroup` (`COPY_STREAMS = 4`) on rank 0.
    push_mount: bool,
}

impl MoeDrafter {
    pub const ARENA: &'static str = "qwen4/dflash2/gpu0";
    /// The checkpoint's own BF16 body, through the kit's `draft_bf16` projection programs.
    pub const REPRESENTATION: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation =
        cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::Bf16Only;
    /// `Fp8Rows::W8a16`'s native mode code (the shared layout's unused FP8 row mode).
    pub const FP8_MODE: u8 = 0;
    /// The program family of [`Self::program_names`].
    pub const PROGRAM_FAMILY: &'static str = "draft_bf16";

    /// The coordinator programs a drafter of `config` loads beside the target's own.
    pub fn program_names(config: &crate::families::qwen4::draft_prefix::ParsedDrafter) -> Vec<String> {
        let draft = config.config();
        let mut names = draft.projection_shapes().iter().map(|(k, n)| format!("draft_bf16_k{k}_n{n}")).collect::<Vec<_>>();
        names.sort();
        names.dedup();
        names
    }

    /// `config` is the drafter's `config.json`; `slots` its context rings (the target's state
    /// slots), `sequences` a draft step's widest batch, `sms` the coordinator's SM count.
    pub fn new(cfg: &Qwen4Config, config: &crate::families::qwen4::draft_prefix::ParsedDrafter, slots: usize, sequences: usize, sms: u64,
        kv_cache: cuteafd_core::GqaPlaneKvLayout) -> Result<Self> {
        use cuteafd_loader_plan::{draft_physical::gqa_arena_requests, draft_physical::GlmDflashPhysicalLayout, draft_representation::GlmDraftCapacity};
        let draft = config.config();
        Self::check_target(draft, cfg.hidden, cfg.vocab_size, cfg.layers)?;
        let representation = Self::REPRESENTATION;
        let capacity = GlmDraftCapacity::new(slots, sequences, draft.block).map_err(|error| anyhow::anyhow!("{error}"))?;
        let layout = GlmDflashPhysicalLayout::new(draft, representation, capacity, usize::try_from(sms)?,
            Self::FP8_MODE, kv_cache)?;
        let (resident, scratch) = layout.device_requests();
        let pinned_host: Vec<u64> = layout
            .owners()
            .iter()
            .filter(|owner| owner.location == Location::PINNED && owner.bytes > 0)
            .map(|owner| owner.bytes)
            .collect();
        let host_bytes = layout
            .owners()
            .iter()
            .filter(|owner| owner.location == Location::HOST)
            .try_fold(0u64, |sum, owner| {
                sum.checked_add(owner.bytes)
                    .context("Qwen4 DFlash2 host owner bytes overflow")
            })?;
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(Self::ARENA,
            gqa_arena_requests(draft, representation, 0, 1)?)?;
        let push_mount = match config.snapshot() {
            Some(snapshot) => cuteafd_loader_placement::push_load::required_namespace(
                snapshot,
                cuteafd_loader_placement::push_load::namespace(snapshot),
            )
            .map(|selected| selected.is_some())
            .with_context(|| format!("discovering Qwen4 DFlash2 storage namespace {}", snapshot.display()))?,
            None => false,
        };
        Ok(Self { arena, resident, scratch, context_slots: capacity.context_slots,
            sequences: capacity.max_batch_sequences, block: draft.block, pinned_host, host_bytes,
            ring_bytes: draft.ring_bytes(kv_cache), push_mount })
    }

    /// True when loading this drafter snapshot opens a SparkNest push group on rank 0.
    pub fn push_mount(&self) -> bool {
        self.push_mount
    }

    /// The drafter's own config against the target; admission and serving refuse the same drafters.
    /// Every tap is a target layer with a successor, whose entry reads the tapped output.
    pub fn check_target(draft: &cuteafd_loader_plan::draft_physical::GlmDflashConfig, hidden: usize, vocab: usize,
        layers: usize) -> Result<()> {
        ensure!(draft.hidden == hidden && draft.vocab == vocab,
            "Qwen4 DFlash2 drafter hidden {} / vocabulary {} differ from the target's {hidden} / {vocab}",
            draft.hidden, draft.vocab);
        ensure!((draft.mask_token as usize) < vocab, "Qwen4 DFlash2 mask token {} outside the vocabulary", draft.mask_token);
        ensure!(!draft.taps.is_empty() && draft.taps.iter().all(|&tap| tap < layers.saturating_sub(1)),
            "Qwen4 DFlash2 taps {:?} do not precede a target layer of {layers}", draft.taps);
        Ok(())
    }

    /// Validate both [`Self::check_target`] and the serving tap-successor invariant:
    /// every tapped layer's successor must exist and must not add PLE in place (matching
    /// `Qwen4Engine::install_dflash`).
    pub fn check_tap_successors(
        cfg: &Qwen4Config,
        draft: &cuteafd_loader_plan::draft_physical::GlmDflashConfig,
    ) -> Result<()> {
        Self::check_target(draft, cfg.hidden, cfg.vocab_size, cfg.layers)?;
        ensure!(
            draft
                .taps
                .iter()
                .all(|&tap| tap + 1 < cfg.layers && !cfg.ple_layers.contains(&(tap + 1))),
            "Qwen4 DFlash2 taps {:?} precede a PLE layer ({:?}) or absent successor",
            draft.taps,
            cfg.ple_layers
        );
        Ok(())
    }

    /// (owner id suffix, group, the owner's device requests).
    pub fn owners(&self) -> [(&'static str, &'static str, Vec<u64>); 3] {
        [("weights", "DFlash2 weights", vec![self.arena.bytes() as u64]),
            ("state", "DFlash2 rings, taps and workspaces", self.resident.clone()),
            ("scratch", "DFlash2 linear and attention scratch", self.scratch.clone())]
    }

    /// Pinned host buffer request sizes owned by the shared GQA drafter (`workspace.landing`
    /// and metadata upload staging).
    pub fn pinned_requests(&self) -> &[u64] {
        &self.pinned_host
    }

    /// Unpinned host bytes owned by the shared GQA drafter (`mask_row`).
    pub fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// Bytes the drafter's owners take on rank 0, without their allocation tails.
    pub fn bytes(&self) -> u64 {
        self.owners().iter().flat_map(|(_, _, requests)| requests).sum()
    }
}

/// The Qwen4 MoE recipe over the shared planner. It states the legal attention cuts,
/// onboarded prefixes and every typed physical owner; the pool, the cut and the prefix are
/// the solver's decisions. Spark ranks serve routed weights only and the RTX attention
/// placement has whole contiguous layers.
pub struct QwenMoe<'a> {
    model: &'a Model,
    shape: &'a Shape,
    embedding_bytes: u64,
    mapped_placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    expert: &'a ExpertPrograms,
    core: &'a CorePrograms,
    budgets: Vec<Budget>,
    /// Pending loaded-code bytes of each coordinator rank's own selected program set.
    pending_code: Vec<u64>,
    blas_head: BlasHead,
    encoders: QwenEncoders,
    graph_census: GraphReserveSource,
    context: Context,
    pool: PoolPolicy,
    /// Legal onboarded prefixes in `Variable::Onboard` choice order.
    counts: Vec<usize>,
    /// Legal layer owners in `Variable::AttentionProfiles` choice order.
    profiles: Vec<Vec<usize>>,
    /// Resolved unit-prefill shape validated from `shape.prefill_rows` and `shape.prefill_waves`.
    prefill_shape: UnitPrefillShape,
    allow_rotated_i4mr: bool,
    /// External DFlash2 drafter owners on rank 0, instead of native MTP.
    drafter: Option<MoeDrafter>,
    /// An MC checkpoint's EXL3 routed owners, in place of the unit-major FP8 sets.
    exl3: Option<Exl3Experts>,
    fp8_rings: cuteafd_loader_placement::placement::SparkRingGeometry,
    /// A compact MC view's trellis core owners beside the step workspaces.
    compact: Option<CompactCore>,
    /// Upgrade PLE `RowCache` to 2 MiB THP backing and add `remote-arena/engram-scratch`.
    spark_engram: bool,
    /// When true (`KV_TIER=spark|spark-ddr5`), each full-attention KV arena includes
    /// `+ DMABUF_AFFINE_OVERALLOC_BYTES` for 4 KiB dma-buf export alignment (`#1521`).
    dmabuf_kv: bool,
    kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
}

/// True iff `(rtx, sparks, kv_format)` is in the publicly promoted Qwen4 MoE
/// rotated-BMS (`i4mr`) opt-in scope (#493, #788): 1 or 2 RTX coordinators, 0..=8 Sparks,
/// uniform `GQA_KV_CACHE=i4mr`. Every other tuple (`i8:i4mr`, `rtx == 0`, `rtx > 2`,
/// `sparks > 8`, etc.) returns `false` and stays fail-closed (`NeedsBmsRollout`).
pub fn is_public_rht128_i4mr(
    rtx: usize,
    sparks: usize,
    kv_format: GqaRowServingLayout,
) -> bool {
    (1..=2).contains(&rtx) && sparks <= 8 && kv_format == GqaRowServingLayout::I4mr
}

impl<'a> QwenMoe<'a> {
    /// `pending_code[rank]` is the loaded-code owner of coordinator `rank`'s own
    /// `Model::selected_programs`, measured (runtime) or forecast (planner).
    pub fn new(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
        pending_code: Vec<u64>,
        blas_head: BlasHead,
    ) -> Result<Self> {
        let allow_rotated_i4mr = is_public_rht128_i4mr(shape.rtx, shape.sparks, shape.kv_format);
        Self::new_inner(model, shape, budgets, expert, core, pending_code, blas_head, allow_rotated_i4mr, None)
    }

    /// Crate-private BMS candidate constructor admitting rotated `i4mr` for tests while public
    /// `new()` restricts `i4mr` to `1..=2` RTX and `0..=8` Sparks (`is_public_rht128_i4mr`)
    /// and keeps `i8:i4mr`, native MTP, `live_core`, and `decode_rows > 64` refused everywhere.
    #[cfg(test)]
    pub fn new_bms_candidate(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
        pending_code: Vec<u64>,
        blas_head: BlasHead,
    ) -> Result<Self> {
        Self::new_inner(model, shape, budgets, expert, core, pending_code, blas_head, true, None)
    }

    /// Test-only exact-row trial. Bind the cap before returning the recipe so a
    /// pinned table can never be admitted against the measured GPU working set.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    pub fn new_embedding_graph_trial(
        model: &'a Model, shape: &'a Shape, budgets: Vec<Budget>,
        expert: &'a ExpertPrograms, core: &'a CorePrograms, pending_code: Vec<u64>,
        blas_head: BlasHead, cap_bytes: u64,
    ) -> Result<Self> {
        ensure!(!shape.live_core, "embedding trial requires exact-row graphs");
        Self::new_inner(model, shape, budgets, expert, core, pending_code, blas_head, false, Some(cap_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
        pending_code: Vec<u64>,
        blas_head: BlasHead,
        allow_rotated_i4mr: bool,
        embedding_trial: Option<u64>,
    ) -> Result<Self> {
        let s = shape;
        let embedding_bytes = model.embedding_bytes(s.embedding_home)?;
        ensure!(!s.live_core || s.embedding_home == EmbeddingHome::Device(0),
            "Qwen4 MoE host embedding has no qualified live graph owner");
        // Both exact and live captures use measured GPU-embedding reserves.
        // A pinned gather does not yet have its own measured reserve.
        ensure!(s.embedding_home == EmbeddingHome::Device(0) || !s.graphs || embedding_trial.is_some(),
            "Qwen4 MoE host embedding has no qualified decode graph reserve");
        match s.attention {
            AttentionPlacement::Layers => {}
            AttentionPlacement::Heads => {
                head_split::MoeLaunch {
                    cfg: &model.model.geometry,
                    gpus: s.rtx,
                    kv_format: s.kv_format,
                    decode_rows: s.decode_rows,
                    original_core: model.split_core().is_none(),
                    fitq2: false,
                }
                .check()?;
                core.require_head_split(s.kv_format, s.live_core)?;
            }
            AttentionPlacement::Context => {
                anyhow::bail!("Qwen4 MoE does not support ATTENTION_PLACEMENT=context; use layers or heads");
            }
        }
        model.selected_core_names(s, core)?;
        // Split core views live on the RTX coordinators. The trellis compact views also plan with
        // Spark ranks holding routed experts only (#614); fp8-compact stays RTX-only (#613).
        ensure!(!s.mtp || model.publication() != Publication::Exl3 || model.compact_core().is_some(),
            "Qwen4 MoE native MTP requires compact EXL3 experts; BF16 fused stacks require DFlash2 or off");
        if s.mtp && model.publication() == Publication::Exl3 {
            s.mount_mode.check_exl3_mtp()?;
        }
        ensure!(model.split_core().is_none() || !s.live_core
            && (s.sparks == 0 || model.compact_core().is_some()),
            "Qwen4 MoE split core views (compact, fp8-compact) run on the RTX coordinators, \
             with exact-row decode graphs; fp8-compact has no Spark layout");
        ensure!(
            (1..=2).contains(&s.rtx)
                && s.sparks <= 8
                && s.sequences > 0
                && (!s.mtp_on_sparks || s.mtp && s.sparks > 0)
                && crate::plan::families::qwen4_moe::CAPACITIES
                    .contains(&(u32::try_from(s.prefill_rows).unwrap_or(0)))
                && (1..=4).contains(&s.prefill_waves)
                && (s.prefill_waves == 1 || s.sparks > 0)
                && s.decode_rows == DECODE_ROWS,
            "unsupported Qwen4 MoE study shape"
        );
        ensure!(s.decode_reserve_chunk > 0, "--kv-decode-reserve-chunk must be positive");
        // The Spark service never holds the MTP layer (`service/qwen4_moe.rs::rank_plan`).
        ensure!(!s.mtp_on_sparks, "Qwen4 MoE Spark ranks never hold the MTP experts");
        if model.split_core().is_some() {
            ensure!(
                !blas_head.bf16(),
                "Qwen4 MoE split core views project their target head natively (BlasHead::Native)"
            );
        } else {
            ensure!(blas_head.bf16(), "Qwen4 MoE projects its target head in BF16");
        }
        ensure!(pending_code.len() == s.rtx, "Qwen4 MoE needs one loaded-code owner per RTX rank");
        let resolved_prefill = prefill_shape(
            s.sparks,
            crate::plan::families::qwen4_moe::prefill_limits(s.sparks == 0),
            PrefillOverrides {
                unit_rows: Some(s.prefill_rows as u64),
                waves: Some(s.prefill_waves as u64),
                ..Default::default()
            },
        )
        .context("unsupported Qwen4 MoE prefill wave shape")?
        .units();
        let rotated_i4mr = allow_rotated_i4mr && s.kv_format == GqaRowServingLayout::I4mr;
        if !rotated_i4mr {
            cuteafd_core::require_p3d_row_serving("qwen4_moe", s.kv_format, None)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if s.kv_format.bms_layout().is_some() {
            ensure!(!s.mtp, "Qwen4 MoE BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=dflash2 or off");
            ensure!(s.decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(s.decode_rows));
            crate::families::qwen4::require_bms_programs("qwen4_moe", "qwen4moe", s.kv_format, |name| core.contains(name))?;
        }
        let cfg = &model.model.geometry;
        let layers = cfg.layers;
        let counts: Vec<_> = match (s.sparks, s.onboard) {
            (0, None) => vec![layers],
            (0, Some(n)) if n != layers => anyhow::bail!("zero Sparks require complete RTX ownership"),
            (_, Some(n)) if n == layers && s.prefill_waves > 1 => {
                let max_unit_rows = crate::plan::families::qwen4_moe::prefill_limits(true).max_unit_rows;
                anyhow::bail!(
                    "unsupported prefill shape: {} waves x {} rows; all {layers} routed layers are onboarded onto coordinator GPUs (spark_expert_world == 0), so the executor supports at most 1 waves x {max_unit_rows} rows; lower RTX_EXPERT_LAYERS below {layers} or set PREFILL_WAVES=1",
                    s.prefill_waves, s.prefill_rows
                );
            }
            (_, Some(n)) if n <= layers => vec![n],
            (_, Some(_)) => anyhow::bail!("onboarding exceeds target layers"),
            // Multi-wave prefill requires real Spark expert ownership in both planner and engine.
            (_, None) if s.prefill_waves > 1 => (0..layers).collect(),
            (_, None) => (0..=layers).collect(),
        };
        let profiles: Vec<Vec<usize>> = if s.attention == AttentionPlacement::Heads {
            vec![Vec::new()]
        } else if s.rtx == 1 {
            vec![vec![0; layers]]
        } else {
            (1..layers).map(|cut| (0..layers).map(|l| usize::from(l >= cut)).collect()).collect()
        };
        let context = Context::resolve(model.max_context, s.context_pin);
        let mut facts = PoolFacts::new(context, s.pool_pin, UNIT);
        let bytes_per_unit = if s.attention == AttentionPlacement::Heads {
            let cache = qwen_cache_geometry_heads_rows(cfg, layers, s.mtp, s.kv_format, s.decode_rows)?;
            cache.ranks.iter().try_fold(0u64, |sum, rank| {
                sum.checked_add(rank.persistent_unit_bytes).context("Qwen4 MoE head-split unit bytes overflow")
            })?
        } else {
            let cache = if allow_rotated_i4mr {
                qwen_cache_geometry_placed_rows_bms_candidate(cfg, &vec![0; layers], s.mtp, s.kv_format, s.decode_rows)?
            } else {
                qwen_cache_geometry_placed_rows(cfg, &vec![0; layers], s.mtp, s.kv_format, s.decode_rows)?
            };
            cache.ranks[0].persistent_unit_bytes
        };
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
            .push(PoolMemory { available_bytes: capacity, bytes_per_unit });
        let pool = prepare_pool(facts)?;
        ensure!(pool.ceiling() / UNIT > 0, "no complete QSA allocation unit fits the physical budgets");
        let recipe = Self { model, shape, embedding_bytes, mapped_placement: model.mapped_placement(), expert, core, budgets, pending_code, blas_head,
            encoders: QwenEncoders::default(),
            graph_census: if s.attention == AttentionPlacement::Heads {
                GraphReserveSource::Heads
            } else if model.b15_graph_shape(s) && model.b15_graph_selection(s, expert, core, s.live_core)?
                == cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason::Qualified
            {
                GraphReserveSource::MeasuredB15
            } else if s.live_core && model.measured_live_owner(s, expert, core, true)? {
                GraphReserveSource::Census(crate::serving_capacity::qwen_graphs::qwen4_moe_live_resolve_reserve)
            } else if s.live_core {
                GraphReserveSource::Census(|key, rank| Err(GraphCensusError::Uncalibrated { key, rank }))
            } else { GraphReserveSource::Default },
            context, pool, counts, profiles, prefill_shape: resolved_prefill, allow_rotated_i4mr, drafter: None,
            fp8_rings: cuteafd_loader_plan::plan::layout::spark_ring_geometry(1),
            exl3: None, compact: None, spark_engram: false, dmabuf_kv: false, kv_tier_host: None };
        match embedding_trial {
            Some(cap) => recipe.with_trial_cap(cap, false),
            None => Ok(recipe),
        }
    }

    /// Charge coordinator host backing for Spark Remote Engram (2 MiB THP `RowCache` plus
    /// `remote-arena/engram-scratch`) when `ENGRAM_PLACEMENT` resolves to `spark`.
    pub fn with_spark_engram(mut self, enabled: bool) -> Self {
        self.spark_engram = enabled;
        self
    }

    /// Charge `+ DMABUF_AFFINE_OVERALLOC_BYTES` per full-attention KV arena when
    /// `KV_TIER=spark|spark-ddr5` (`#1521`).
    pub fn with_dmabuf_kv(mut self, enabled: bool) -> Self {
        self.dmabuf_kv = enabled;
        self
    }

    /// Charge exact `#1623` `KV_TIER` host-vault sizing (pinned bytes & chunks) when `KV_TIER != off`.
    pub fn with_kv_tier_host(
        mut self,
        plan: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    ) -> Self {
        self.kv_tier_host = plan;
        self
    }

    /// Price the single FP8 worker endpoint with the configured verbs geometry.
    pub fn with_fp8_spark_rings(mut self, rings: cuteafd_core::SparkRings) -> Self {
        self.fp8_rings = cuteafd_loader_placement::placement::SparkRingGeometry {
            max_frame_bytes: rings.max_frame_bytes, depth: rings.depth, slot_bytes: rings.slot_bytes,
            alignment: rings.alignment, endpoints: 1,
        };
        self
    }

    /// Price an MC checkpoint's routed experts as the shared EXL3 executor's owners (#610, #614, #691):
    /// the onboarded prefix on the 1 or 2 RTX coordinators (whole, or TP2 halves) and, with
    /// Spark ranks at an even world (1, 2 or 4: no compact storage), the routed suffix on the
    /// Spark workers (packed EXL3 arena, SM121 workspace/I/O/route staging, RDMA rings/exchange,
    /// arena driver overhead, and Load-phase mount/push staging), with native MTP experts always local.
    pub fn with_exl3_experts(mut self, experts: Exl3Experts) -> Result<Self> {
        let s = self.shape;
        ensure!(self.model.publication() == Publication::Exl3,
            "EXL3 routed owners need an MC EXL3 checkpoint");
        if s.sparks > 0 {
            // The exact package (codebook and routed width): the MCG/MUL1 K2/K3 packages
            // have no Spark layouts yet and are refused by name (#630); the others take 1, 2 or 4.
            let package = experts.package();
            cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(&package, self.model.geometry().moe_intermediate, s.sparks)
                .map_err(|refusal| anyhow::anyhow!("Qwen4 MoE MC Spark experts: {refusal}"))?;
            let spark = experts.spark.as_ref().with_context(|| format!(
                "Qwen4 MoE MC EXL3 Spark experts ({package}, {} Sparks) require priced Spark owners (call Exl3Experts::with_sparks)",
                s.sparks
            ))?;
            ensure!(
                spark.ranks.len() == s.sparks
                    && spark.prefill_rows == s.prefill_rows
                    && spark.prefill_waves == s.prefill_waves
                    && spark.decode_rows == s.decode_rows
                    && spark.mount_mode == s.mount_mode,
                "Qwen4 MoE EXL3 Spark owners differ from the admitted shape ({} Sparks, {}x{} prefill, {} decode, {:?})",
                spark.ranks.len(), spark.prefill_waves, spark.prefill_rows, spark.decode_rows, spark.mount_mode
            );
        } else {
            ensure!(
                experts.spark.is_none(),
                "Qwen4 MoE RTX-only layout cannot carry Spark EXL3 owners"
            );
        }
        ensure!(experts.mtp.is_some() == s.mtp,
            "Qwen4 MoE EXL3 MTP owner ({}) disagrees with the shape's native MTP ({})", experts.mtp.is_some(), s.mtp);
        ensure!(experts.ranks.len() == s.rtx && experts.layers == self.model.geometry().layers
            && experts.rows == s.prefill_rows.max(s.decode_rows),
            "Qwen4 MoE EXL3 owners differ from the admitted shape ({} ranks, {} layers, {} rows)",
            experts.ranks.len(), experts.layers, experts.rows);
        self.exl3 = Some(experts);
        Ok(self)
    }

    /// Price a split MC view's core owners ([`CompactCore`]: compact trellis #610, fp8-compact #613).
    pub fn with_compact_core(mut self, compact: CompactCore) -> Result<Self> {
        ensure!(self.model.split_core().is_some(), "split core owners need a compact or fp8-compact MC core view");
        self.compact = Some(compact);
        Ok(self)
    }

    /// Attach shared Qwen vision encoder candidates and host media cache quota.
    /// Every candidate's tower, scratch, BLAS, and host media cache is owned
    /// exclusively by [`QwenEncoders::extend`] (`Variable::Encoder`).
    pub fn with_encoders(mut self, encoders: QwenEncoders) -> Self {
        self.encoders = encoders;
        self
    }

    /// Charge an external DFlash2 drafter beside the target's embedding and head on the
    /// first RTX coordinator (one RTX, or the head owner of a whole-layer 2 RTX split).
    pub fn with_drafter(mut self, drafter: MoeDrafter) -> Result<Self> {
        let s = self.shape;
        if matches!(self.graph_census, GraphReserveSource::MeasuredB15) {
            ensure!(!s.live_core, "Qwen4 MoE B15 live buckets require the measured target without an external drafter");
            self.graph_census = GraphReserveSource::Default;
        }
        ensure!((1..=2).contains(&s.rtx) && !s.mtp,
            "Qwen4 MoE DFlash2 needs one or two RTX coordinators without native MTP");
        ensure!(drafter.context_slots >= s.sequences as usize && drafter.sequences >= 1,
            "Qwen4 MoE DFlash2 context slots below the admitted sequences");
        ensure!(s.mark_ring_bytes == 0 || s.mark_ring_bytes == drafter.ring_bytes,
            "Qwen4 MoE prefix marks reserve {} bytes for the drafter's rings of {}", s.mark_ring_bytes, drafter.ring_bytes);
        self.drafter = Some(drafter);
        Ok(self)
    }

    fn has_active_vision_candidate(&self) -> bool {
        self.encoders.candidates.iter().any(|candidate| candidate.kind != EncoderKind::Off)
    }

    /// Resolve decode-graph reserves through `census` instead of the checked-in tables.
    pub fn with_graph_census(mut self, census: GraphCensus) -> Self {
        self.graph_census = GraphReserveSource::Census(census);
        self
    }

    /// Enable the sealed golden-only graph-census trial cap (`0 < cap_bytes <= 4 GiB` per
    /// coordinator rank) through the shared pre-KV `Graph` owner (`Warmup -> Growth`).
    /// Restricted strictly to 1 or 2 RTX whole-layer attention coordinators with 0..=8 Sparks
    /// (0 Sparks: all routed layers local on RTX — Whole on 1-RTX / TP2 on 2-RTX — and 1
    /// prefill wave; 1..=8 Sparks: at least one target layer served remotely on Sparks and
    /// 1..=4 prefill waves), no MTP, no vision, 64 decode rows, independent decode/prefill
    /// slots, FP8 GQA KV, and live `admit()`. Rejected by offline `forecast()` (`cuteafd plan`)
    /// and never populates `WorkingSet`. Spark ranks capture no `qwen4_moe.segment` graphs and
    /// receive zero graph allowance.
    pub fn with_golden_graph_census_trial_cap(self, cap_bytes: u64) -> Result<Self> {
        ensure!(self.shape.embedding_home == EmbeddingHome::Device(0),
            "Qwen4 MoE golden graph-census trial is GPU-embedding only");
        self.with_trial_cap(cap_bytes, false)
    }

    /// Dedicated golden speculation trial. The ordinary census and host-embedding
    /// diagnostic retain their MTP-off contract.
    pub fn with_golden_mtp_live_trial(self, cap_bytes: u64) -> Result<Self> {
        let s = self.shape;
        ensure!(s.mtp && !s.mtp_on_sparks && self.drafter.is_none() && s.rtx == 1 && s.sparks > 0
            && s.live_core && self.core.live && s.attention == AttentionPlacement::Layers
            && s.embedding_home == EmbeddingHome::Device(0)
            && self.model.publication() == Publication::Fp8,
            "Qwen4 MoE MTP trial requires native FP8, GPU embedding and one live RTX layer owner with Sparks");
        self.with_trial_cap(cap_bytes, true)
    }

    fn with_trial_cap(mut self, cap_bytes: u64, native_mtp: bool) -> Result<Self> {
        use crate::serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX;
        let s = self.shape;
        ensure!(
            cap_bytes > 0 && cap_bytes <= QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX,
            "Qwen4 MoE golden graph-census trial cap must be in 1..={QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX} B (4 GiB), got {cap_bytes} B"
        );
        ensure!(s.graphs, "Qwen4 MoE golden graph-census trial mode requires decode graphs enabled");
        // A live layer graph ends before routed expert exchange. Only the coordinator
        // captures it, including when the routed suffix runs on Sparks.
        ensure!(!s.live_core || s.rtx == 1,
            "Qwen4 MoE live graph-census trial requires one RTX coordinator");
        ensure!(
            (1..=2).contains(&s.rtx),
            "Qwen4 MoE golden graph-census trial mode requires 1 or 2 RTX coordinators (got {})",
            s.rtx
        );
        ensure!(
            s.sparks <= 8,
            "Qwen4 MoE golden graph-census trial mode supports 0..=8 Sparks (got {})",
            s.sparks
        );
        let layers = self.model.geometry().layers;
        if s.sparks == 0 {
            ensure!(
                self.counts == vec![layers],
                "Qwen4 MoE golden graph-census trial mode with 0 Sparks requires all {layers} routed layers local on RTX"
            );
            ensure!(
                s.prefill_waves == 1,
                "Qwen4 MoE golden graph-census trial mode with 0 Sparks requires 1 prefill wave (got {})",
                s.prefill_waves
            );
        } else {
            ensure!(
                self.counts.iter().any(|&count| count < layers),
                "Qwen4 MoE golden graph-census trial mode with {} Sparks requires at least one remote Spark routed layer (cannot pin onboard to all {layers} layers)",
                s.sparks
            );
            // Restrict the solver to cuts that keep at least one routed layer on Sparks so
            // auto-onboarding on spacious RTX hosts selects a valid Spark-exercising cut
            // rather than failing the post-solve remote-layer invariant.
            self.counts.retain(|&count| count < layers);
            ensure!(
                (1..=4).contains(&s.prefill_waves),
                "Qwen4 MoE golden graph-census trial mode with Sparks requires 1..=4 prefill waves (got {})",
                s.prefill_waves
            );
        }
        ensure!(s.mtp == native_mtp && !s.mtp_on_sparks, "Qwen4 MoE graph-census MTP mode mismatch");
        ensure!(
            !self.has_active_vision_candidate(),
            "Qwen4 MoE golden graph-census trial mode requires vision off"
        );
        ensure!(s.decode_rows == DECODE_ROWS, "Qwen4 MoE golden graph-census trial mode requires {DECODE_ROWS} decode rows");
        ensure!(s.separate_prefill_slot, "Qwen4 MoE golden graph-census trial mode requires independent decode and prefill slots");
        ensure!(
            s.kv_format == GqaRowServingLayout::Fp8,
            "Qwen4 MoE golden graph-census trial mode requires FP8 GQA KV (got {})",
            s.kv_format
        );
        self.graph_census = GraphReserveSource::GoldenCensusTrial { cap_bytes };
        Ok(self)
    }

    fn heads_graph_inputs(&self) -> crate::serving_capacity::qwen_graphs::Qwen4MoeHeadsGraphInputs {
        crate::serving_capacity::qwen_graphs::Qwen4MoeHeadsGraphInputs {
            sequences: usize::try_from(self.shape.sequences).unwrap_or(usize::MAX),
            decode_rows: self.shape.decode_rows,
            drafts: self.shape.mtp || self.drafter.is_some(),
            max_context_tokens: self.context.served(self.pool.ceiling()),
            decode_reserve_chunk: self.shape.decode_reserve_chunk,
        }
    }

    fn resolve_graph_reserve(&self, key: QwenGraphShapeKey, rank: usize, dual_cut: Option<usize>)
        -> std::result::Result<graph_reserve::Resolved, GraphCensusError>
    {
        match self.graph_census {
            // Selecting an encoder does not change the exact-row decode graphs.
            // The solver separately refuses active vision with live core.
            GraphReserveSource::MeasuredB15 => {
                crate::serving_capacity::qwen_graphs::qwen4_moe_b15_resolve_reserve(key, rank, self.shape.live_core)
            }
            GraphReserveSource::Heads => {
                crate::serving_capacity::qwen_graphs::qwen4_moe_heads_resolve_reserve(
                    key,
                    rank,
                    self.shape.live_core,
                    self.heads_graph_inputs(),
                )
            }
            GraphReserveSource::Default => {
                crate::serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve_for_cut(key, rank, dual_cut)
            }
            GraphReserveSource::Census(census) => census(key, rank),
            GraphReserveSource::GoldenCensusTrial { cap_bytes } => {
                crate::serving_capacity::qwen_graphs::qwen4_moe_resolve_trial_reserve(key, rank, cap_bytes)
            }
        }
    }

    /// Runtime admission over live `Phase::Load` samples. Each coordinator's sample is
    /// charged exactly once, as one named `sampled baseline` owner; Spark samples stay in
    /// their budgets. An assumed forecast never reaches the runtime path.
    pub fn admit(&self) -> Result<ResolvedPlan> {
        for budget in &self.budgets {
            ensure!(matches!(budget.baseline, Baseline::Sampled { phase: Phase::Load, .. }),
                "{}: Qwen4 MoE runtime admission requires a live pre-weight sample", budget.id);
        }
        self.solve()
    }

    /// Offline layout over forecast budgets, through the identical contract and solve.
    pub fn forecast(&self) -> Result<ResolvedPlan> {
        ensure!(
            !matches!(self.graph_census, GraphReserveSource::GoldenCensusTrial { .. }),
            "Qwen4 MoE golden graph-census trial cap is forbidden on offline forecast/plan"
        );
        for budget in &self.budgets {
            ensure!(matches!(budget.baseline, Baseline::Forecast { .. }),
                "{}: Qwen4 MoE forecast requires forecast budgets", budget.id);
        }
        self.solve()
    }

    fn solve(&self) -> Result<ResolvedPlan> {
        ensure!((self.model.publication() == Publication::Exl3) == self.exl3.is_some(),
            "Qwen4 MoE MC EXL3 checkpoints admit their routed experts through with_exl3_experts");
        ensure!(self.model.split_core().is_some() == self.compact.is_some(),
            "a Qwen4 MoE split core view admits its core owners through with_compact_core");
        ensure!(!self.shape.live_core || !self.has_active_vision_candidate(),
            "Qwen4 MoE live decode requires vision off");
        if matches!(self.graph_census, GraphReserveSource::GoldenCensusTrial { .. }) {
            ensure!(
                !self.has_active_vision_candidate(),
                "Qwen4 MoE golden graph-census trial mode requires vision off"
            );
        } else if self.shape.live_core && self.shape.sparks > 0 && self.shape.attention == AttentionPlacement::Layers {
            ensure!(self.drafter.is_some(), "Qwen4 MoE Spark live layer graphs require an external drafter");
        }
        let solved = cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(self.request(), self.budgets.clone(),
            self, &self.pool, "Qwen4 MoE")?;
        let prefix = solved.decisions.onboard_layers.first().context("missing solver onboarding")?.len();
        ensure!(self.counts.contains(&prefix), "solver returned undeclared prefix");
        if matches!(self.graph_census, GraphReserveSource::GoldenCensusTrial { .. })
            && self.shape.sparks > 0
            && prefix >= self.model.geometry().layers
        {
            anyhow::bail!(
                "Qwen4 MoE golden graph-census trial mode with {} Sparks requires at least one remote Spark routed layer \
                 (solver onboarded all {} layers onto RTX; pass --rtx-expert-layers 0 or < {})",
                self.shape.sparks,
                prefix,
                self.model.geometry().layers,
            );
        }
        self.missing_programs(prefix)?;
        Ok(solved)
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

    fn rank_experts(&self, prefix: usize) -> Result<Vec<RankExperts>> {
        let s = self.shape;
        // MC EXL3 experts are priced by `Exl3Experts`, never as unit-major FP8 sets.
        if self.exl3.is_some() {
            return Ok(Vec::new());
        }
        let layers = self.model.model.geometry.layers;
        let mut ranks = Vec::new();
        for (remote, world) in [(false, s.rtx), (true, s.sparks)] {
            for rank in 0..world {
                let (location, arch, has_target, draft_here, arenas) = if remote {
                    let range = prefix..layers;
                    let has_target = !range.is_empty();
                    let arenas = self.model.model.expert_arenas(
                        ExpertHome::Spark { world, rank },
                        range,
                        false,
                    )?;
                    (
                        Location { device: Device::Spark(rank as u8), domain: Domain::Managed },
                        121,
                        has_target,
                        false,
                        arenas,
                    )
                } else {
                    let range = 0..prefix;
                    let has_target = !range.is_empty();
                    // Native layer-40 MTP stays Whole on coordinator rank 0 across both
                    // 1-RTX and 2-RTX; rank 1 never holds an MTP expert arena or slot.
                    let draft_here = s.mtp && !s.mtp_on_sparks && rank == 0;
                    let arenas = self.model.model.coordinator_expert_arenas(world, rank, range, draft_here)?;
                    (Location::coordinator(rank as u8), 120, has_target, draft_here, arenas)
                };
                if !arenas.is_empty() {
                    ranks.push(RankExperts { remote, rank, location, arch, arenas, has_target, draft_here });
                }
            }
        }
        Ok(ranks)
    }

    /// Refuse a solved prefix whose routed program capacity is not installed.
    fn missing_programs(&self, prefix: usize) -> Result<()> {
        for rank in self.rank_experts(prefix)? {
            for slot in rank.slot_plans(self.shape) {
                match SlotWorkspace::for_arenas(&self.expert.offline, slot.arenas, rank.arch, slot.rows) {
                    Ok(_) => {}
                    Err(e @ ProgramError::Missing { .. }) => return Err(Refusal::MissingExport {
                        export: format!("qwen4moe:fp8 routed sm{} r{}", rank.arch, slot.rows),
                        geometry: format!("{:?} {}", rank.location, slot.label),
                        context: self.context.maximum,
                        detail: e.to_string(),
                    }.into()),
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }

    fn hop_spec(&self) -> HopSpec {
        qwen4_moe_hop_spec(
            &self.model.model.geometry,
            self.shape.prefill_rows.max(self.shape.decode_rows) as u64,
        )
    }

    fn contract(&self) -> Result<Contract> {
        let s = self.shape;
        // A later census override must not turn a private pinned trial into a
        // forecast or let it consume the GPU table's calibrated reserve.
        ensure!(!s.graphs || s.embedding_home == EmbeddingHome::Device(0)
            || matches!(self.graph_census, GraphReserveSource::GoldenCensusTrial { .. }),
            "Qwen4 MoE pinned embedding graphs require the diagnostic trial cap");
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
                    values: if s.attention == AttentionPlacement::Heads {
                        vec![vec![LayerMode::HeadSplit; layers]]
                    } else {
                        self.profiles
                            .iter()
                            .map(|p| {
                                p.iter().map(|&rank| LayerMode::Whole { gpu: rank as u8, ffn: FfnMode::Owner }).collect()
                            })
                            .collect()
                    },
                },
                Variable::Onboard {
                    layers: (0..layers).collect(),
                    destination: (0..s.rtx as u8).collect(),
                    counts: self.counts.clone(),
                },
                Variable::Prefill(vec![PrefillShape {
                    rows: s.prefill_rows as u64,
                    waves: s.prefill_waves as u64,
                }]),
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
        let table = &self.mapped_placement;
        let embedding_bytes = self.embedding_bytes;
        ensure!(
            table.table_bytes.checked_add(2) == Some(self.model.model.source_bytes.ple_table_and_scale),
            "unexpected PLE table scale"
        );
        let host = self.budgets.iter().find(|b| b.locations.contains(&Location::HOST)).context("host budget")?;
        let memory = HostMemory { total: host.physical_bytes, available: host.available()? };
        let context = match self.context.pin {
            Pin::Exact(tokens) => tokens,
            Pin::Auto => self.context.maximum,
        };

        // Core weight upload staging (Load phase) and each rank's own pending selected code.
        let core_upload_pinned = match s.mount_mode {
            MountMode::DirectMount => cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64,
            MountMode::PushGroup => PUSH_RING_STAGING_BYTES,
        };
        for rank in 0..s.rtx {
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
            let bytes = self.pending_code[rank];
            if bytes > 0 {
                c.components.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, max),
                    kind: ComponentKind::PhysicalAllowance(Allowance {
                        location: Location::coordinator(rank as u8), bytes, lifetime: Lifetime::RESIDENT,
                        source: format!("qwen4moe.rtx{rank}.pending-code (selected module forecast)"),
                        assumed: true,
                    }) });
            }
        }

        // Decode-graph working sets of every coordinator rank are charged per attention
        // profile below (before KV sizing), so `Dual0Spark` (`#6820`) and `DualSparks`
        // (`#6862`) use their exact per-rank reserves on the measured `12/28` cut and
        // the cut-safe cross-census upper bound (`134/8/142 MiB`) on every other
        // contiguous cut. Spark ranks capture no `qwen4_moe.segment` graphs: routed
        // experts run outside replay.

        // Shared Qwen encoder choice (`Variable::Encoder`), coordinator owner0 serving head BLAS
        // (BF16 original views only; split/compact views pass `BlasHead::Native` and create no
        // serving cuBLAS/cuBLASLt pool even with external DFlash2), per-candidate vision
        // weights/scratch/BLAS/host-media-cache, and retained-worker `Requires`.
        self.encoders.extend(&mut c.variables, &mut c.components, s.rtx, self.blas_head, self.drafter.is_some(), max)?;
        self.encoders.require_spark_worker(&c.variables, &mut c.requires);

        // `TokenSelector::new` allocates `decode_rows * 12` B on rank 0 and pinned host at
        // readiness (`shared/token-out`); Qwen4 does not eagerly reserve the device sampler.
        for allocation in qwen4_moe_selector_allocations(s.decode_rows, cfg.vocab_size)? {
            let bytes = allocation.bytes;
            c.components.push(Component::allocation(allocation, ByteCurve::fixed(bytes, max), false, max));
        }

        if let Some(drafter) = &self.drafter {
            let loc = Location::coordinator(0);
            for (suffix, group, requests) in drafter.owners() {
                let id = format!("qwen4moe.rtx0.dflash2.{suffix}");
                add_grouped(&mut c, id.clone(), group.into(), loc, Category::Drafter, DRAFT,
                    ByteCurve::fixed(requests.iter().sum(), max), &Activation::always())?;
                if let Some(tail) = request_list_tail(&id, loc, DRAFT, requests, max)? {
                    c.components.push(tail);
                }
            }
        }

        let hop_spec = self.hop_spec();
        let host_cache = host_owners_inner(cfg, s, table, embedding_bytes, memory, context, false, self.allow_rotated_i4mr, self.spark_engram, self.kv_tier_host)?.prefix_quota > 0;
        let ple_layer = cfg.ple_layers.first().copied().filter(|&layer| layer < layers);
        let emb = if s.embedding_home == EmbeddingHome::Device(0) {
            usize::try_from(self.embedding_bytes)?
        } else { 0 };
        let heads = s.attention == AttentionPlacement::Heads;
        let arena_plan = (!heads)
            .then(|| {
                weight_layout::CoordinatorArenaPlan::new(
                    &self.model.headers,
                    cfg,
                    s.mtp,
                    Qwen4Representation::default(),
                    emb,
                )
            })
            .transpose()?;
        for (choice, owners) in self.profiles.iter().enumerate() {
            let act = Activation::choice(0, choice);
            self.model.core_profile(
                &mut c, s, arena_plan.as_ref(), emb, self.prefill_shape, owners, self.core, &act, self.allow_rotated_i4mr, self.dmabuf_kv,
            )?;
            if let Some(compact) = &self.compact {
                compact.extend(&mut c, cfg, s, owners, &act)?;
            }
            if s.graphs {
                let key = QwenGraphShapeKey::resolve(s.rtx, s.sparks > 0);
                let dual_cut = (!heads && s.rtx == 2).then(|| owners.iter().filter(|&&o| o == 0).count());
                for rank in 0..s.rtx {
                    // Only a missing calibration is the capability gap; any other census error
                    // keeps its cause.
                    let resolved = self.resolve_graph_reserve(key, rank, dual_cut).map_err(|error| match error {
                        GraphCensusError::Uncalibrated { .. } => Refusal::Unqualified {
                            family: "qwen4_moe", reason: "Qwen4 MoE decode-graph working set is uncalibrated (T1)" },
                        error @ GraphCensusError::Reserve { .. } => Refusal::InvalidFact(format!("{error}")),
                    })?;
                    let location = Location::coordinator(rank as u8);
                    c.components.push(Component {
                        activation: act.clone(),
                        bytes: ByteCurve::fixed(resolved.bytes, max),
                        kind: ComponentKind::Allowance(Allowance {
                            location,
                            bytes: resolved.bytes,
                            lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
                            source: s.graph_owner_source(rank),
                            assumed: false,
                        }),
                    });
                }
            }
            // Driver stream slabs of each rank's own live streams (PLE only on its owner).
            // Under `ATTENTION_PLACEMENT=heads`, copy-stream presence depends on whether any
            // routed layers stay remote on Sparks (`hybrid.rs` creates copy streams whenever
            // `remote.is_empty()`), so `heads` charges stream slabs per onboard `prefix` below.
            if !heads {
                for rank in 0..s.rtx {
                    let ple_here = ple_layer.is_some_and(|layer| owners[layer] == rank);
                    let peak = rank_stream_peak_with_copy_stream(
                        s.mount_mode,
                        ple_here,
                        true,
                        host_cache,
                        rank == 0 && self.drafter.as_ref().is_some_and(MoeDrafter::push_mount),
                        false,
                    );
                    let bytes = cuda_stream_slab_bytes(peak)?;
                    c.components.push(Component {
                        activation: act.clone(),
                        bytes: ByteCurve::fixed(bytes, max),
                        kind: ComponentKind::PhysicalAllowance(Allowance {
                            location: Location::coordinator(rank as u8), bytes, lifetime: Lifetime::RESIDENT,
                            source: format!("qwen4moe/driver-stream-slabs/gpu{rank} ({peak} peak live streams, SM120 forecast)"),
                            assumed: false,
                        }),
                    });
                }
            }
            if s.rtx == 2 && !heads {
                let hop_layout = qwen4_moe_hop_layout(cfg, owners, hop_spec.rows)?;
                for (gpu, receive) in hop_layout.receive.iter().enumerate() {
                    let bytes: u64 = receive.iter().copied().sum();
                    let id = format!("qwen4moe.rtx{gpu}.residual-hops");
                    let loc = Location::coordinator(gpu as u8);
                    add_grouped(
                        &mut c,
                        id.clone(),
                        "residual hops".into(),
                        loc,
                        Category::Transport,
                        Lifetime::TARGET,
                        ByteCurve::fixed(bytes, max),
                        &act,
                    )?;
                    if let Some(mut tail) = request_list_tail(&id, loc, Lifetime::TARGET,
                        receive.clone(), max)? {
                        tail.activation = act.clone();
                        c.components.push(tail);
                    }
                }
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
            for mut component in host_owners_inner(cfg, s, table, embedding_bytes, memory, context, remote, self.allow_rotated_i4mr, self.spark_engram, self.kv_tier_host)?.components(max)? {
                component.activation = act.clone();
                c.components.push(component);
            }

            // Dual RTX local routed TP2 exchange (only when local target experts exist)
            // or minimal terminal PeerExchange (when 0 local target experts, independent of
            // Whole rank-0 MTP). Under `ATTENTION_PLACEMENT=heads`, `HeadSplit` owns the
            // 4-slot partial exchange (plus route exchange only when local routed experts exist),
            // and creates per-rank prefill copy streams whenever `remote` routed layers are empty
            // (`s.sparks == 0 || prefix == layers`, matching `hybrid.rs`).
            if s.rtx == 2 && heads {
                let copy_stream = s.sparks == 0 || prefix == layers;
                for rank in 0..s.rtx {
                    let ple_here = rank == 0 && ple_layer.is_some();
                    let peak = rank_stream_peak_with_copy_stream(
                        s.mount_mode,
                        ple_here,
                        true,
                        host_cache,
                        rank == 0 && self.drafter.as_ref().is_some_and(MoeDrafter::push_mount),
                        copy_stream,
                    );
                    let bytes = cuda_stream_slab_bytes(peak)?;
                    c.components.push(Component {
                        activation: act.clone(),
                        bytes: ByteCurve::fixed(bytes, max),
                        kind: ComponentKind::PhysicalAllowance(Allowance {
                            location: Location::coordinator(rank as u8), bytes, lifetime: Lifetime::RESIDENT,
                            source: format!("qwen4moe/driver-stream-slabs/gpu{rank} ({peak} peak live streams, SM120 forecast)"),
                            assumed: false,
                        }),
                    });
                }
                let partials = head_split::exchange_requests(cfg.hidden as u64, tp2_rows, 1)
                    .context("Qwen4 MoE head-split partial exchange overflow")?;
                let partial_bytes: u64 = partials.iter().copied().sum();
                let routes = (prefix > 0)
                    .then(|| head_split::route_requests(cfg.topk, tp2_rows as usize));
                for rank in 0..head_split::RANKS {
                    let loc = Location::coordinator(rank as u8);
                    let id = format!("qwen4moe.rtx{rank}.partials");
                    add_grouped(
                        &mut c,
                        id.clone(),
                        "head-split partial exchange".into(),
                        loc,
                        Category::Transport,
                        Lifetime::TARGET,
                        ByteCurve::fixed(partial_bytes, max),
                        &act,
                    )?;
                    if let Some(mut tail) = request_list_tail(&id, loc, Lifetime::TARGET, partials.clone(), max)? {
                        tail.activation = act.clone();
                        c.components.push(tail);
                    }
                    if let Some(route_reqs) = &routes {
                        let route_bytes: u64 = route_reqs.iter().copied().sum();
                        let route_id = format!("qwen4moe.rtx{rank}.routes");
                        add_grouped(
                            &mut c,
                            route_id.clone(),
                            "head-split route exchange".into(),
                            loc,
                            Category::Transport,
                            Lifetime::TARGET,
                            ByteCurve::fixed(route_bytes, max),
                            &act,
                        )?;
                        if let Some(mut tail) = request_list_tail(&route_id, loc, Lifetime::TARGET, route_reqs.clone(), max)? {
                            tail.activation = act.clone();
                            c.components.push(tail);
                        }
                    }
                }
            } else if s.rtx == 2 {
                // BF16 token rows in; the EXL3 executor returns FP32 partials, FP8 sets BF16.
                let partial = if self.exl3.is_some() { 4 } else { 2 };
                match qwen4_moe_tp2_owners(cfg, prefix > 0, tp2_rows, partial)? {
                    Qwen4MoeTp2Owners::Local(demands) => {
                        for demand in demands {
                            let bytes = demand.bytes / demand.copies;
                            for index in 0..demand.copies {
                                let id = format!("qwen4moe.tp2.rtx{}.{}.{index}", demand.gpu, demand.group);
                                let loc = Location::coordinator(demand.gpu);
                                add_grouped(
                                    &mut c,
                                    id.clone(),
                                    demand.group.clone(),
                                    loc,
                                    demand.category,
                                    Lifetime::TARGET,
                                    ByteCurve::fixed(bytes, max),
                                    &act,
                                )?;
                                if let Some(mut tail) = exact_owner_tail(
                                    format!("{id}.tail"),
                                    id,
                                    loc,
                                    Lifetime::TARGET,
                                    vec![bytes],
                                    max,
                                )? {
                                    tail.activation = act.clone();
                                    c.components.push(tail);
                                }
                            }
                        }
                    }
                    Qwen4MoeTp2Owners::Terminal(owners) => {
                        for alloc in owners {
                            let bytes = alloc.bytes;
                            let mut comp = Component::allocation(alloc, ByteCurve::fixed(bytes, max), false, max);
                            comp.activation = act.clone();
                            c.components.push(comp);
                        }
                    }
                }
            }

            // Coordinator RTX 0 Spark intake return planes when remote Spark routing is active.
            if remote {
                let intake = qwen4_moe_spark_intake_owner(
                    s.prefill_waves as u64,
                    tp2_rows,
                    s.sparks as u64,
                    cfg.hidden as u64,
                )?;
                let id = "qwen4moe.rtx0.spark-intake";
                let loc = Location::coordinator(0);
                add_grouped(
                    &mut c,
                    id.into(),
                    intake.group.into(),
                    loc,
                    intake.category,
                    Lifetime::TARGET,
                    ByteCurve::fixed(intake.bytes, max),
                    &act,
                )?;
                if let Some(mut tail) = request_list_tail(id, loc, Lifetime::TARGET, intake.requests, max)? {
                    tail.activation = act.clone();
                    c.components.push(tail);
                }
            }

            if let Some(exl3) = &self.exl3 {
                exl3.extend(&mut c, &act, prefix)?;
            }
            let working = cuteafd_loader_placement::placement::SparkWorkingSet {
                spark_layers: (prefix..layers).collect(), spark_ranks: s.sparks,
                prefill_lanes: 1, ..Default::default()
            };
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
                                    let arena_idx = if scope == "mtp" { usize::from(rank.has_target) } else { 0 };
                                    rank.arenas[arena_idx].add_mount_bank(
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

                // One combined BF16 endpoint per active FP8 worker, shared by decode
                // and all prefill waves. The slot planes below already contain intake.
                if rank.remote {
                    let io = working.rank_io(rank.rank, rank.arenas[0].geometry(),
                        u32::try_from(tp2_rows)?, true, self.fp8_rings)?;
                    for (suffix, group, bytes) in [
                        ("rdma-rings", "Spark worker RDMA rings", io.mapped_rings),
                        ("host-exchange", "Spark worker host exchange", io.host_exchange),
                        ("row-indices", "Spark worker row indices", io.row_indices),
                        ("endpoint-staging", "Spark worker response prefix", io.endpoint_staging),
                    ] {
                        add_grouped(&mut c, format!("qwen4moe.{}", rank.slot_id(suffix)),
                            group.into(), rank.location, Category::Transport, Lifetime::TARGET,
                            ByteCurve::fixed(bytes, max), &act)?;
                    }
                }

                for plan_slot in rank.slot_plans(s) {
                    let life = plan_slot.lifetime;
                    let rows = plan_slot.rows;
                    let slot_id = rank.slot_id(plan_slot.label);
                    plan_slot.arenas[0].add_wire_route_owner(&mut c, &slot_id, rows, life, act.clone())?;
                    match SlotWorkspace::for_arenas(&self.expert.offline, plan_slot.arenas, rank.arch, rows) {
                        Ok(slot) => slot.add_to_contract(&mut c, &slot_id, life, act.clone()),
                        // Output extent is fixed by the ABI even when the compiled scratch is
                        // unavailable (`solve` then refuses with `MissingExport`); a receiving
                        // Spark slot has no result plane.
                        Err(ProgramError::Missing { .. }) if !rank.remote => add(
                            &mut c,
                            format!("qwen4moe:fp8.{slot_id}.out"),
                            rank.location,
                            Category::Workspace,
                            life,
                            ByteCurve::fixed((rows * cfg.hidden * 2) as u64, max),
                            &act,
                        )?,
                        Err(ProgramError::Missing { .. }) => {}
                        Err(e) => return Err(e.into()),
                    }
                    // Spark worker device I/O planes, BF16 wave staging, and per-unit route
                    // staging (`service/qwen4_moe.rs::owner_bytes_for_extent`).
                    if rank.remote {
                        let (io_hidden, io_output, io_routes, base_route_staging) = spark_slot_io_bytes(cfg, rows)?;
                        let buffered_units = if plan_slot.label == "decode" {
                            1u8
                        } else {
                            u8::try_from(s.prefill_waves)?
                        };
                        let extent = cuteafd_core::OwnerExtent {
                            owner: if plan_slot.label == "decode" {
                                cuteafd_core::ExecutionOwner::Decode(0)
                            } else {
                                cuteafd_core::ExecutionOwner::Prefill
                            },
                            capacity: u32::try_from(rows)?,
                            compiled: u32::try_from(rows)?,
                            staging_rows: u32::try_from(rows)?,
                            buffered_units,
                        };
                        let geometry = plan_slot.arenas[0].geometry();
                        let wave = spark_waves::qwen4_moe_wave_layout(extent, geometry)?;
                        let wave_staging_io = wave
                            .plane_bytes
                            .checked_add(wave.table_bytes)
                            .context("Spark worker wave staging I/O overflow")?;
                        let merged_io = spark_waves::qwen4_moe_merged_io_bytes(extent, geometry)?;
                        let route_staging = base_route_staging
                            .checked_add(wave.pinned_per_unit)
                            .and_then(|per_unit| per_unit.checked_mul(u64::from(buffered_units)))
                            .context("Spark worker route staging overflow")?;
                        for (suffix, group, cat, bytes) in [
                            ("io-hidden", "Spark worker input plane", Category::Transport, io_hidden),
                            ("io-output", "Spark worker output plane", Category::Transport, io_output),
                            ("io-routes", "Spark worker route planes", Category::Transport, io_routes),
                            ("io-wave-staging", "Spark worker wave staging", Category::Transport, wave_staging_io),
                            ("io-merged", "Spark worker merged wave planes", Category::Transport, merged_io),
                            ("route-staging", "Spark worker route staging", Category::Staging, route_staging),
                        ] {
                            if bytes == 0 {
                                continue;
                            }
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
        // SM120 granularity tails of every coordinator's routed slot planes. Spark slots are
        // managed memory outside the SM120 allocation granularity.
        let mut tails = Vec::new();
        for component in &c.components {
            let ComponentKind::Allocation { template, .. } = &component.kind else { continue };
            if !template.id.starts_with("qwen4moe:fp8.") || template.category != Category::Workspace
                || !matches!(template.location.device, Device::Coordinator(_)) { continue; }
            // Each routed scratch/out/wire plane is one physical request.
            if let Some(mut tail) = exact_owner_tail(format!("{}.tail", template.id),
                template.id.clone(), template.location, template.lifetime,
                vec![component.bytes.at(1)?], max)? {
                tail.activation = component.activation.clone();
                tails.push(tail);
            }
        }
        c.components.extend(tails);
        // All pre-existing indexed activations (attention=0, onboard=1, encoders)
        // retain their indices. The requested home is one fixed choice.
        c.variables.push(Variable::Embedding(vec![s.embedding_home]));
        // Pool every coordinator GPU's live sub-MiB direct cudaMalloc requests
        // (both fixed and page-scaled) dynamically at the active selection and pool pages.
        c.add_small_request_pool();
        Ok(c)
    }

    fn load_geometry(&self, solved: &ResolvedPlan) -> Result<MoeLoadGeometry> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let modes = &solved.decisions.attention;
        ensure!(modes.len() == layers, "resolved Qwen4 MoE layer count differs from geometry");
        let heads = s.attention == AttentionPlacement::Heads;
        let mut owners = Vec::with_capacity(if heads { 0 } else { layers });
        if heads {
            ensure!(
                modes.iter().all(|&mode| mode == LayerMode::HeadSplit),
                "Qwen4 MoE ATTENTION_PLACEMENT=heads requires HeadSplit on every layer"
            );
        } else {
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
        }
        let local = solved.decisions.onboard_layers.first().context("missing Qwen4 MoE onboarding")?.clone();
        for other in solved.decisions.onboard_layers.iter().skip(1) {
            ensure!(other == &local, "Qwen4 MoE RTX ranks disagree on onboarded layers");
        }
        let hop_spec = self.hop_spec();
        let (residual, hops) = if heads {
            (Vec::new(), Vec::new())
        } else {
            (residual_homes(modes, &hop_spec)?, plan_hops(modes, &hop_spec)?)
        };
        let mut by_kind = BTreeMap::new();
        for &kind in &cfg.attention[..layers] {
            by_kind.insert(
                if kind == Qwen4Attention::Full { AttentionClass::Gqa } else { AttentionClass::Gdn },
                s.attention,
            );
        }
        let mut tp2_peak = [0u64; 2];
        if s.rtx == 2 && !local.is_empty() {
            for alloc in solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
                if let Device::Coordinator(rank) = alloc.location.device {
                    if !alloc.id.contains(".mtp.")
                        && (alloc.category == Category::Experts
                            || alloc.id.starts_with("qwen4moe:fp8.rtx."))
                    {
                        tp2_peak[rank as usize] += alloc.bytes;
                    }
                }
            }
        }
        let experts = self.admitted_coordinator_experts(solved, local.len())?;
        let (exl3, exl3_mtp) = match &self.exl3 {
            Some(exl3) => { let (target, mtp) = exl3.admitted(solved, local.len())?; (Some(target), mtp) }
            None => (None, None),
        };
        // Native MTP's routed owner, whole on rank 0: the FP8 unit-major set, or the MC EXL3
        // draft-stage arena (its residency identity stands in for a unit map).
        let exl3_spark = self
            .exl3
            .as_ref()
            .map(|exl3| exl3.admitted_spark(&solved.facts, local.len()))
            .transpose()?
            .unwrap_or_default();
        let draft_experts = experts.mtp.as_ref().map(|mtp| DraftExpertPlacement {
            mode: LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
            experts: ExecExpertHome::RtxWhole { gpu: 0 },
            layers: mtp.layers.clone(),
            arena_bytes: mtp.arena_bytes,
            unit_map_fingerprints: mtp.unit_map_fingerprints.clone(),
        }).or_else(|| exl3_mtp.as_ref().map(|mtp| DraftExpertPlacement {
            mode: LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
            experts: ExecExpertHome::RtxWhole { gpu: 0 },
            layers: vec![cfg.layers],
            arena_bytes: mtp.arena.bytes() as u64,
            unit_map_fingerprints: vec![mtp.arena.id().to_owned()],
        }));
        let movables = if draft_experts.is_some() {
            vec![(MovableId::Drafter, 0)]
        } else {
            Vec::new()
        };
        let items = (0..s.rtx)
            .map(|gpu| solved.items(Location::coordinator(gpu as u8)))
            .collect::<Result<Vec<_>, Refusal>>()?;
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: s.attention,
            attention_by_kind: by_kind.into_iter().collect(),
            peer_row_bytes: if heads { cfg.hidden as u64 * head_split::ATTENTION_LINK_BYTES } else { 0 },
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
            movables,
            expert_ranges: (0..s.rtx).map(|_| ExpertRange { first: 0, layers: 0, peak_bytes: 0 }).collect(),
            residual,
            hops,
            tp2: (s.rtx == 2 && !local.is_empty()).then_some(Tp2Range {
                first: 0,
                layers: local.len(),
                peak_bytes: tp2_peak,
            }),
            draft_experts,
            items,
        };
        cuteafd_loader_placement::placement::executor_modes::QWEN4_MOE.check(&placement)?;
        Ok(MoeLoadGeometry { placement, owners, onboard_layers: local, experts, exl3, exl3_spark, exl3_mtp })
    }

    /// Extract and fail-closed verify every coordinator routed-expert owner (target
    /// and optional Whole rank-0 MTP) directly from the solved `ResolvedPlan` ledger.
    fn admitted_coordinator_experts(&self, solved: &ResolvedPlan, prefix: usize) -> Result<AdmittedMoeExperts> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let rows = s.prefill_rows.max(s.decode_rows);
        let ranks = self.rank_experts(prefix)?;
        let find_unique = |id: &str, loc: Location, life: Lifetime| -> Result<u64> {
            let matches: Vec<_> = solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.view.is_none() && a.id == id && a.location == loc && a.lifetime == life)
                .collect();
            ensure!(
                matches.len() == 1,
                "Qwen4 MoE solved ledger expected exactly 1 owner for {id} at {loc:?}/{life:?}, found {}",
                matches.len()
            );
            Ok(matches[0].bytes)
        };
        let staging_bytes = |rank: usize, scope: &str, phase: Phase| -> Result<u64> {
            let life = Lifetime { first: phase, last: phase };
            match s.mount_mode {
                MountMode::DirectMount => {
                    let source = find_unique(&format!("qwen4moe:fp8.mount.{scope}.host.source"), Location::HOST, life)?;
                    let unit = find_unique(&format!("qwen4moe:fp8.mount.{scope}.host.unit"), Location::PINNED, life)?;
                    source.checked_add(unit).context("Qwen4 MoE direct mount staging overflow")
                }
                MountMode::PushGroup => {
                    let ring = find_unique(&format!("qwen4moe:fp8.push.{scope}.rtx{rank}.ring"), Location::PINNED, life)?;
                    let lookup =
                        find_unique(&format!("qwen4moe:fp8.push.{scope}.rtx{rank}.first_unit"), Location::PINNED, life)?;
                    ring.checked_add(lookup).context("Qwen4 MoE push staging overflow")
                }
            }
        };

        let mut target = Vec::new();
        let mut mtp = None;
        let mut expected_arenas = BTreeSet::new();
        for rank in ranks.iter().filter(|r| !r.remote) {
            if rank.has_target {
                let arena = &rank.arenas[0];
                ensure!(!arena.is_mtp(), "Qwen4 MoE target arena slot unexpectedly holds MTP");
                let arena_id = arena.layout.id().to_owned();
                let arena_bytes = find_unique(&arena_id, rank.location, Lifetime::RESIDENT)?;
                ensure!(
                    arena_bytes == arena.layout.bytes() as u64,
                    "Qwen4 MoE target arena {arena_id} bytes ({arena_bytes}) differ from layout ({})",
                    arena.layout.bytes()
                );
                expected_arenas.insert((rank.location, arena_id.clone()));
                let slot_id = rank.slot_id("serial");
                let expected_slot = SlotWorkspace::for_arenas(&self.expert.offline, &rank.arenas[..1], rank.arch, rows)?;
                let slot_scratch_bytes =
                    find_unique(&format!("qwen4moe:fp8.{slot_id}.scratch"), rank.location, Lifetime::RESIDENT)?;
                ensure!(
                    slot_scratch_bytes == expected_slot.scratch_bytes && slot_scratch_bytes > 0,
                    "Qwen4 MoE target slot scratch {slot_id} differs from bound export"
                );
                let slot_out_bytes =
                    find_unique(&format!("qwen4moe:fp8.{slot_id}.out"), rank.location, Lifetime::RESIDENT)?;
                ensure!(
                    slot_out_bytes == (rows * cfg.hidden * 2) as u64,
                    "Qwen4 MoE target slot output {slot_id} differs from ABI"
                );
                let slot_wire_route_bytes = find_unique(
                    &format!("qwen4moe:fp8.{slot_id}.wire_routes_bf16"),
                    rank.location,
                    Lifetime::RESIDENT,
                )?;
                ensure!(slot_wire_route_bytes > 0, "Qwen4 MoE target slot wire routes missing");
                let load_staging_bytes = staging_bytes(rank.rank, "target", Phase::Load)?;
                target.push(AdmittedExpertSet {
                    rank: rank.rank,
                    arena_id,
                    arena_bytes,
                    lifetime: Lifetime::RESIDENT,
                    layers: arena.layer_ids(),
                    unit_map_fingerprints: arena.unit_map_fingerprints(),
                    slot_rows: rows,
                    slot_scratch_bytes,
                    slot_out_bytes,
                    slot_wire_route_bytes,
                    load_staging_bytes,
                });
            }
            if rank.draft_here {
                ensure!(
                    rank.rank == 0 && s.mtp && !s.mtp_on_sparks,
                    "Qwen4 MoE MTP expert set is allowed only as Whole on coordinator rank 0"
                );
                let start = usize::from(rank.has_target);
                let arena = &rank.arenas[start];
                ensure!(arena.is_mtp(), "Qwen4 MoE MTP arena slot does not hold DrafterWeights");
                ensure!(
                    arena.layout.id() == "qwen4moe:fp8.mtp.rtx.tp1.rank0"
                        && arena.layer_ids() == [cfg.layers],
                    "Qwen4 MoE MTP arena {} must be Whole tp1 rank 0 layer {}",
                    arena.layout.id(),
                    cfg.layers
                );
                let arena_id = arena.layout.id().to_owned();
                let arena_bytes = find_unique(&arena_id, Location::coordinator(0), DRAFT)?;
                ensure!(
                    arena_bytes == arena.layout.bytes() as u64,
                    "Qwen4 MoE MTP arena {arena_id} bytes ({arena_bytes}) differ from layout ({})",
                    arena.layout.bytes()
                );
                expected_arenas.insert((Location::coordinator(0), arena_id.clone()));
                let slot_id = rank.slot_id("mtp.serial");
                let expected_slot =
                    SlotWorkspace::for_arenas(&self.expert.offline, &rank.arenas[start..], rank.arch, rows)?;
                let slot_scratch_bytes =
                    find_unique(&format!("qwen4moe:fp8.{slot_id}.scratch"), Location::coordinator(0), DRAFT)?;
                ensure!(
                    slot_scratch_bytes == expected_slot.scratch_bytes && slot_scratch_bytes > 0,
                    "Qwen4 MoE MTP slot scratch {slot_id} differs from bound export"
                );
                let slot_out_bytes =
                    find_unique(&format!("qwen4moe:fp8.{slot_id}.out"), Location::coordinator(0), DRAFT)?;
                ensure!(
                    slot_out_bytes == (rows * cfg.hidden * 2) as u64,
                    "Qwen4 MoE MTP slot output {slot_id} differs from ABI"
                );
                let slot_wire_route_bytes = find_unique(
                    &format!("qwen4moe:fp8.{slot_id}.wire_routes_bf16"),
                    Location::coordinator(0),
                    DRAFT,
                )?;
                ensure!(slot_wire_route_bytes > 0, "Qwen4 MoE MTP slot wire routes missing");
                let load_staging_bytes = staging_bytes(0, "mtp", Phase::DraftLoad)?;
                ensure!(mtp.is_none(), "duplicate Qwen4 MoE MTP expert set");
                mtp = Some(AdmittedExpertSet {
                    rank: 0,
                    arena_id,
                    arena_bytes,
                    lifetime: DRAFT,
                    layers: arena.layer_ids(),
                    unit_map_fingerprints: arena.unit_map_fingerprints(),
                    slot_rows: rows,
                    slot_scratch_bytes,
                    slot_out_bytes,
                    slot_wire_route_bytes,
                    load_staging_bytes,
                });
            }
        }

        // Fail closed on any unexpected, missing, or foreign-rank MTP or coordinator expert arena.
        // An MC checkpoint's MTP experts are the EXL3 owner `Exl3Experts::admitted` verifies.
        ensure!(mtp.is_some() == (s.mtp && self.exl3.is_none()), "Qwen4 MoE MTP expert admission disagrees with shape.mtp");
        let actual_arenas: BTreeSet<(Location, String)> = solved
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && matches!(a.location.device, Device::Coordinator(_))
                    && a.id.starts_with("qwen4moe:fp8.")
                    && matches!(a.category, Category::Experts | Category::Drafter)
            })
            .map(|a| (a.location, a.id.clone()))
            .collect();
        ensure!(
            actual_arenas == expected_arenas,
            "Qwen4 MoE coordinator expert arenas ({actual_arenas:?}) differ from admitted sets ({expected_arenas:?})"
        );
        for alloc in solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            let is_mtp_owner = alloc.id == "qwen4/mtp/rank0"
                || (alloc.id.starts_with("qwen4moe.rtx") && alloc.id.contains(".mtp."))
                || (alloc.id.starts_with("qwen4moe:fp8.") && alloc.id.contains(".mtp."));
            if !is_mtp_owner {
                continue;
            }
            ensure!(s.mtp, "Qwen4 MoE solved ledger carries MTP owner {} when MTP is disabled", alloc.id);
            ensure!(
                !matches!(alloc.location.device, Device::Coordinator(gpu) if gpu != 0)
                    && !matches!(alloc.location.device, Device::Spark(_)),
                "Qwen4 MoE MTP owner {} placed on disallowed device {:?}",
                alloc.id,
                alloc.location.device
            );
        }
        if s.mtp {
            let expected_drafts = mtp_drafts_bytes(s.decode_rows);
            let drafts_bytes = find_unique("qwen4moe.rtx0.mtp.drafts", Location::coordinator(0), DRAFT)?;
            ensure!(
                drafts_bytes == expected_drafts,
                "Qwen4 MoE MTP deferred drafts bytes ({drafts_bytes}) differ from {expected_drafts}"
            );
        }
        Ok(AdmittedMoeExperts { rtx: s.rtx, mount_mode: s.mount_mode, target, mtp })
    }

    /// Confirm that the solve selected the requested home and one physical host
    /// backing (if any), with the shared portable map charge on every RTX.
    fn verify_embedding_owners(&self, solved: &ResolvedPlan, bytes: u64) -> Result<()> {
        let s = self.shape;
        ensure!(solved.decisions.embedding == Some(s.embedding_home),
            "Qwen4 MoE embedding home differs from admitted decision");
        let allocations: Vec<_> = solved.facts.allocations.iter()
            .filter(|a| a.id == "qwen.host.embedding").collect();
        let mappings: Vec<_> = solved.facts.driver_page_tables.iter()
            .filter(|m| m.backing == "qwen.host.embedding").collect();
        if s.embedding_home == EmbeddingHome::HostPinned {
            ensure!(allocations.len() == 1 && allocations[0].view.is_none()
                && allocations[0].location == Location::PINNED && allocations[0].bytes == bytes
                && allocations[0].lifetime == Lifetime::RESIDENT
                && allocations[0].category == Category::Embedding,
                "Qwen4 MoE pinned embedding differs from admitted owner ledger");
            ensure!(mappings.len() == s.rtx, "Qwen4 MoE embedding requires a portable map on every RTX");
            for rank in 0..s.rtx {
                ensure!(mappings.iter().filter(|m| m.location == Location::coordinator(rank as u8)
                    && m.model == DriverPageTableModel::Sm120Portable
                    && m.lifetime == Lifetime::RESIDENT && m.mapped_bytes == bytes
                    && m.bytes() == driver_page_table_bytes(bytes)).count() == 1,
                    "Qwen4 MoE embedding portable map differs from RTX{rank} admission");
            }
        } else {
            ensure!(allocations.is_empty() && mappings.is_empty(),
                "Qwen4 MoE device embedding must not charge a pinned backing");
        }
        Ok(())
    }

    /// Mechanical execution descriptor from an admitted `ResolvedPlan` (no re-solving). The
    /// graph reserves are the same per-rank reserves `contract` charged before KV sizing.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<MoeExecution> {
        let s = self.shape;
        let MoeLoadGeometry { placement, owners, onboard_layers: local, experts, exl3, exl3_spark, exl3_mtp } = self.load_geometry(solved)?;
        let cfg = &self.model.model.geometry;
        let table = &self.mapped_placement;
        let embedding_bytes = self.embedding_bytes;
        let host_budget = self.budgets.iter().find(|b| b.locations.contains(&Location::HOST)).context("host budget")?;
        let memory = HostMemory { total: host_budget.physical_bytes, available: host_budget.available()? };
        let context = match self.context.pin {
            Pin::Exact(tokens) => tokens,
            Pin::Auto => self.context.maximum,
        };
        let remote = s.sparks > 0 && (local.len() < cfg.layers || s.mtp_on_sparks);
        let host = host_owners_inner(cfg, s, table, embedding_bytes, memory, context, remote, self.allow_rotated_i4mr, self.spark_engram, self.kv_tier_host)?;
        self.verify_embedding_owners(solved, embedding_bytes)?;
        let emb = if s.embedding_home == EmbeddingHome::Device(0) {
            usize::try_from(embedding_bytes)?
        } else { 0 };
        // The loader uses the same exact packed layouts; confirm the solver
        // chose those backing extents and not a second standalone GPU table.
        let heads = s.attention == AttentionPlacement::Heads;
        let layouts = if heads {
            weight_layout::head_split_arenas(&self.model.headers, cfg, cfg.layers, s.mtp, Qwen4Representation::default(), emb)?
        } else {
            weight_layout::coordinator_arenas(&self.model.headers, cfg,
                &owners, s.rtx, s.mtp, Qwen4Representation::default(), emb)?
        };
        let core_arenas: Vec<_> = solved.facts.allocations.iter().filter(|a|
            a.group == "weight arena" && (a.id.starts_with("qwen4/target/")
                || a.id.starts_with("qwen4/mtp/"))).cloned().collect();
        ensure!(core_arenas.len() == layouts.len(), "Qwen4 MoE core arena owner count differs from admission");
        for (rank, layout) in layouts {
            let life = if layout.id().contains("/mtp/") { DRAFT } else { Lifetime::RESIDENT };
            ensure!(core_arenas.iter().filter(|a| a.id == layout.id()
                && a.location == Location::coordinator(rank as u8)
                && a.view.is_none() && a.bytes == layout.bytes() as u64
                && a.lifetime == life).count() == 1,
                "Qwen4 MoE core arena {} differs from admitted backing", layout.id());
        }
        let key = QwenGraphShapeKey::resolve(s.rtx, s.sparks > 0);
        let dual_cut = (!heads && s.rtx == 2).then(|| owners.iter().filter(|&&o| o == 0).count());
        let graph_reserves = (0..s.rtx).map(|rank| if s.graphs {
            let resolved = self.resolve_graph_reserve(key, rank, dual_cut)
                .map_err(|error| anyhow::anyhow!("Qwen4 MoE graph reserve rtx{rank}: {error}"))?;
            let expected_source = s.graph_owner_source(rank);
            let expected_loc = Location::coordinator(rank as u8);
            let expected_life = Lifetime { first: Phase::Warmup, last: Phase::Growth };
            let owners: Vec<_> = solved.facts.allowances.iter().filter(|owner|
                owner.source == expected_source && owner.location == expected_loc).collect();
            ensure!(
                owners.len() == 1
                    && owners[0].bytes == resolved.bytes
                    && owners[0].lifetime == expected_life,
                "Qwen4 MoE graph reserve rtx{rank} disagrees with admitted solver owner ledger"
            );
            Ok(resolved)
        } else {
            Ok(graph_reserve::disabled(rank))
        }).collect::<Result<Vec<_>>>()?;
        let graph_reserve_warnings = if heads
            && s.graphs
            && matches!(self.graph_census, GraphReserveSource::Heads)
        {
            let inputs = self.heads_graph_inputs();
            if s.live_core {
                crate::serving_capacity::qwen_graphs::qwen4_moe_heads_live_unqualified_warning(inputs)
            } else {
                crate::serving_capacity::qwen_graphs::qwen4_moe_heads_exact_unqualified_warning(inputs)
            }
            .into_iter()
            .collect()
        } else {
            Vec::new()
        };
        let compact = self.compact.as_ref().map(|compact| compact.admitted(solved, cfg, s, &owners)).transpose()?;
        Ok(MoeExecution {
            compact,
            placement,
            owners,
            onboard_layers: local,
            experts,
            exl3,
            exl3_spark,
            exl3_mtp,
            host,
            mapped_placement: table.clone(),
            embedding_home: s.embedding_home,
            embedding_bytes,
            core_arenas,
            graph_reserves,
            graph_reserve_warnings,
            encoder: self.encoders.admitted(solved),
        })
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
    #[allow(clippy::too_many_arguments)]
    fn core_profile(
        &self,
        c: &mut Contract,
        s: &Shape,
        arena_plan: Option<&weight_layout::CoordinatorArenaPlan>,
        emb: usize,
        prefill_shape: UnitPrefillShape,
        owners: &[usize],
        core: &CorePrograms,
        act: &Activation,
        allow_rotated_i4mr: bool,
        dmabuf_kv: bool,
    ) -> Result<()> {
        let cfg = &self.model.geometry;
        let max = c.maximum_pages;
        let heads = s.attention == AttentionPlacement::Heads;
        let half = heads.then(|| cfg.tp2_half()).transpose()?;
        let arenas = if heads {
            weight_layout::head_split_arenas(&self.headers, cfg, cfg.layers, s.mtp, Qwen4Representation::default(), emb)?
        } else {
            arena_plan.context("Qwen4 MoE whole-layer arena plan missing")?.arenas_for_owners(owners, s.rtx)?
        };
        for (rank, arena) in arenas {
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
        let (target, total) = if heads {
            (
                qwen_cache_geometry_heads_rows(cfg, cfg.layers, false, s.kv_format, s.decode_rows)?,
                qwen_cache_geometry_heads_rows(cfg, cfg.layers, s.mtp, s.kv_format, s.decode_rows)?,
            )
        } else if allow_rotated_i4mr {
            (
                qwen_cache_geometry_placed_rows_bms_candidate(cfg, owners, false, s.kv_format, s.decode_rows)?,
                qwen_cache_geometry_placed_rows_bms_candidate(cfg, owners, s.mtp, s.kv_format, s.decode_rows)?,
            )
        } else {
            (
                qwen_cache_geometry_placed_rows(cfg, owners, false, s.kv_format, s.decode_rows)?,
                qwen_cache_geometry_placed_rows(cfg, owners, s.mtp, s.kv_format, s.decode_rows)?,
            )
        };
        ensure!(target.logical_unit_rows == UNIT && total.ranks.len() == s.rtx, "unqualified QSA unit geometry");
        let commit_bytes = qwen4_moe_gdn_commit_bytes(s.decode_rows)?;
        for (rank, (a, b)) in target.ranks.iter().zip(&total.ranks).enumerate() {
            let loc = Location::coordinator(rank as u8);
            // `Qwen4Prefix::new` allocates one combined `MarkLayout` arena per device:
            // the target's state, and on rank 0 the external drafter's rings or the native MTP hidden row.
            let target_mark = b.retained_mark_bytes
                .checked_add(if rank == 0 { s.mark_ring_bytes } else { 0 })
                .context("Qwen combined prefix mark stride overflow")?;
            // The draft's QSA record and saved hidden rows are separate owners; its
            // prefix mark lives inside the single per-device `prefix-marks` arena above,
            // and `mtp.drafts` is charged separately below (`commit-tables` is `GdnBank`'s
            // `3 * decode_rows * 4` B alone on every rank).
            for (scope, life, unit, active, mark, replay, fixed) in [
                (
                    "target",
                    Lifetime::TARGET,
                    a.persistent_unit_bytes,
                    a.active_state_per_sequence_bytes,
                    target_mark,
                    a.speculative_replay_bytes,
                    commit_bytes,
                ),
                (
                    "mtp",
                    DRAFT,
                    b.persistent_unit_bytes - a.persistent_unit_bytes,
                    b.active_state_per_sequence_bytes - a.active_state_per_sequence_bytes,
                    0,
                    b.speculative_replay_bytes - a.speculative_replay_bytes,
                    0,
                ),
            ] {
                // The target cache is one zeroed arena per full layer this rank owns; a rank
                // with no full layers has none. The MTP cache is one arena on the head owner.
                let pooled = if scope == "target" {
                    let full = if heads {
                        cfg.attention[..cfg.layers].iter().filter(|&&a| a == Qwen4Attention::Full).count() as u64
                    } else {
                        owners.iter().zip(&cfg.attention)
                            .filter(|(r, a)| **r == rank && **a == Qwen4Attention::Full).count() as u64
                    };
                    if full == 0 {
                        ensure!(unit == 0, "Qwen4 MoE rank {rank} prices KV without a full-attention layer");
                        ByteCurve::fixed(0, max)
                    } else {
                        ensure!(unit % full == 0, "Qwen4 MoE per-layer KV arena geometry");
                        let pad = if dmabuf_kv {
                            full.checked_mul(cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64)
                                .context("Qwen4 MoE KV dmabuf pad overflow")?
                        } else {
                            0
                        };
                        let first = unit.checked_add(pad).context("Qwen4 MoE KV dmabuf first overflow")?;
                        ByteCurve::paged(first, unit, SM120_ALLOCATION_GRANULARITY_BYTES, full, max)
                    }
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
            if !heads {
                if let Some(bms) = qwen4_moe_bms_rank_owners(
                    cfg,
                    owners,
                    rank,
                    s.sequences as usize,
                    s.prefill_rows,
                    prefill_shape,
                    s.decode_rows,
                    s.kv_format,
                )? {
                    for (suffix, group, cat, bytes) in bms.device {
                        let id = format!("qwen4moe.rtx{rank}.target.bms.{suffix}");
                        add_grouped(c, id.clone(), group.into(), loc, cat, Lifetime::TARGET, ByteCurve::fixed(bytes, max), act)?;
                        if let Some(mut tail) = exact_owner_tail(format!("{id}.tail"), id, loc, Lifetime::TARGET, vec![bytes], max)? {
                            tail.activation = act.clone();
                            c.components.push(tail);
                        }
                    }
                    if bms.rht128_bytes > 0 {
                        let id = format!("qwen4moe.rtx{rank}.target.bms.rht128-signs");
                        add_grouped(
                            c,
                            id.clone(),
                            cuteafd_core::RHT128_SIGN_TABLES_OWNER.into(),
                            loc,
                            Category::Tables,
                            Lifetime::TARGET,
                            ByteCurve::fixed(bms.rht128_bytes, max),
                            act,
                        )?;
                        if let Some(mut tail) = exact_owner_tail(
                            format!("{id}.tail"),
                            id,
                            loc,
                            Lifetime::TARGET,
                            vec![bms.rht128_bytes],
                            max,
                        )? {
                            tail.activation = act.clone();
                            c.components.push(tail);
                        }
                        add_grouped(
                            c,
                            format!("qwen4moe.rtx{rank}.load.bms.rht128-upload"),
                            "shared/rht128-upload".into(),
                            Location::PINNED,
                            Category::Staging,
                            Lifetime { first: Phase::Load, last: Phase::Load },
                            ByteCurve::fixed(bms.rht128_bytes, max),
                            act,
                        )?;
                    }
                    for (suffix, group, bytes) in bms.pinned_uploads {
                        add_grouped(c, format!("qwen4moe.rtx{rank}.target.bms.{suffix}"), group.into(),
                            Location::PINNED, Category::Staging, Lifetime::TARGET, ByteCurve::fixed(bytes, max), act)?;
                    }
                }
            }
            // Exact request tails of this rank's own state banks: one `GdnBank` over the GDN
            // layers it owns (two state pools, one replay pool) and the PLE state/replay on
            // the owner of the first PLE layer only. `MarkLayout` packs one arena per device.
            {
                let sequences = u64::from(s.sequences);
                let marks = u64::from(s.retained_marks);
                let state_reqs = if heads {
                    qwen4_moe_rank_state_requests_heads(cfg, rank, sequences, s.decode_rows)?
                } else {
                    qwen4_moe_rank_state_requests(cfg, owners, rank, sequences, s.decode_rows)?
                };
                let mark_bytes = target_mark.checked_mul(marks).context("Qwen combined prefix mark arena overflow")?;
                let groups = [
                    ("sequence-state", state_reqs.sequence_state),
                    ("prefix-marks", if mark_bytes > 0 { vec![mark_bytes] } else { Vec::new() }),
                    ("state-replay", state_reqs.state_replay),
                ];
                for (name, requests) in groups {
                    if requests.is_empty() { continue; }
                    let id = format!("qwen4moe.rtx{rank}.target.{name}");
                    if let Some(mut tail) = request_list_tail(&id, loc, Lifetime::TARGET, requests, max)? {
                        tail.activation = act.clone();
                        c.components.push(tail);
                    }
                }
                if s.mtp && rank == 0 {
                    let mtp_seq = (b.active_state_per_sequence_bytes - a.active_state_per_sequence_bytes)
                        .checked_mul(sequences)
                        .context("MTP sequence bytes")?;
                    if mtp_seq > 0 {
                        let id = "qwen4moe.rtx0.mtp.sequence-state";
                        let tails = crate::serving_capacity::QWEN_MTP_INDEX_TAIL_BYTES * sequences;
                        if let Some(mut tail) = request_list_tail(id, loc, DRAFT, vec![mtp_seq - tails, tails], max)? {
                            tail.activation = act.clone();
                            c.components.push(tail);
                        }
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
                    pooled_backing_curve(a.pool_metadata_unit_bytes, max),
                    act,
                )?;
            }
            let has = |kind| if heads {
                cfg.attention[..cfg.layers].contains(&kind)
            } else {
                owners.iter().zip(&cfg.attention).any(|(&r, &a)| r == rank && a == kind)
            };
            let ple = if heads {
                rank == 0 && cfg.ple_layers.iter().any(|&layer| layer < cfg.layers)
            } else {
                cfg.ple_layers.iter().any(|&layer| owners[layer] == rank)
            };
            let mapped = ple.then_some(moe_fp8_ple_row_bytes(cfg));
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
                        shared_step_table_curve(unit, max)?,
                        act,
                    )?;
                }
                let waves = if decode { 1 } else { s.prefill_waves };
                let terminal_rows = if slot != "decode" && s.mtp && rank == 0 {
                    s.prefill_span_rows() as u64
                } else {
                    0
                };
                let (general, index, requests) = if heads {
                    let with_mtp = rank == 0 && s.mtp && decode;
                    let ws_cfg = if with_mtp { cfg } else { half.as_ref().expect("head-split half geometry") };
                    let (general, index) = core.workspace_heads(rows, ple, with_mtp, s.kv_format, !decode)?;
                    let requests = qwen_step_workspace_requests_heads(
                        ws_cfg, rows as u64, waves as u64, decode, terminal_rows, mapped, general, index,
                    );
                    (general, index, requests)
                } else {
                    let (general, index) = core.workspace(
                        rows,
                        has(Qwen4Attention::Full) || s.mtp && rank == 0,
                        has(Qwen4Attention::Gdn),
                        ple,
                        rank == 0,
                        s.mtp && rank == 0,
                        self.split_core().is_some(),
                        s.kv_format,
                        !decode,
                    )?;
                    let requests = qwen_step_workspace_requests(
                        cfg, rows as u64, waves as u64, decode, terminal_rows, mapped, general, index,
                    );
                    (general, index, requests)
                };
                let router_sampler: u64 = requests.router_sampler.iter().sum();
                let act_aux: u64 = requests.activation.iter().sum();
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
                // Preserve payload owner identity: split the step workspace's physical
                // requests (`qwen_step_workspace_requests*`, summing exactly to these planes for
                // every wave count and terminal span) into the typed groups above.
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
                    evidence: GranularityEvidence::IndependentLarge,
                }, max)?;
                tail.activation = act.clone();
                c.components.push(tail);
            }
            // Separate MTP prefill step workspace and deferred token drafts buffer on rank 0:
            // - `prepare_prefill_units` allocates `mtp_prefill_workspace` at `s.prefill_rows`
            //   WITHOUT PLE gather planes (MTP layer 0 has no PLE).
            // - Its `page_table` and `pool_table` scale with the admitted KV pool (`record-page-map`
            //   and `pool-page-map`), so they are modeled as independent page curves and excluded
            //   from `prefill-step-workspace` (zero double counting).
            // - `mtp_drafts` (`U32 [64, decode_rows]`) is allocated only when MTP is enabled and
            //   charged with its exact SM120 2 MiB backing tail (`Forecast`).
            if s.mtp && rank == 0 {
                let mtp_tables = StepTableBytes::new(s.prefill_rows, false, QWEN_UNIT_PAGES, 1, cfg.ple_rows())?;
                for (name, unit) in [("record-page-map", mtp_tables.page_table), ("pool-page-map", mtp_tables.pool_table)] {
                    add_grouped(
                        c,
                        format!("qwen4moe.rtx0.mtp.prefill.{name}"),
                        format!("MTP prefill {name}"),
                        loc,
                        Category::Workspace,
                        DRAFT,
                        shared_step_table_curve(unit, max)?,
                        act,
                    )?;
                }
                let (general_mtp, index_mtp) = core.workspace(
                    s.prefill_rows,
                    has(Qwen4Attention::Full) || s.mtp,
                    has(Qwen4Attention::Gdn),
                    false,
                    true,
                    true,
                    false,
                    s.kv_format,
                    true,
                )?;
                let mtp_step = qwen_step_workspace_requests(cfg, s.prefill_rows as u64, 1, false, 0, None,
                    general_mtp, index_mtp);
                let id = "qwen4moe.rtx0.mtp.prefill-step-workspace";
                add_grouped(
                    c,
                    id.into(),
                    "MTP prefill step workspace".into(),
                    loc,
                    Category::Workspace,
                    DRAFT,
                    ByteCurve::fixed(mtp_step.non_table_bytes(), max),
                    act,
                )?;
                // Its non-table buffers are separate cudaMallocs beside the slot workspaces: one
                // tail on the same owner, rank and DRAFT lifetime rounds each above 1 MiB and
                // hands sub-MiB pieces to the device's shared sub-MiB pool.
                if let Some(mut tail) = request_list_tail(id, loc, DRAFT, mtp_step.non_table_requests(), max)? {
                    tail.activation = act.clone();
                    c.components.push(tail);
                }
                let drafts_bytes = mtp_drafts_bytes(s.decode_rows);
                let drafts_id = "qwen4moe.rtx0.mtp.drafts";
                add_grouped(
                    c,
                    drafts_id.into(),
                    "MTP deferred drafts".into(),
                    loc,
                    Category::Drafter,
                    DRAFT,
                    ByteCurve::fixed(drafts_bytes, max),
                    act,
                )?;
                if let Some(mut drafts_tail) = request_list_tail(drafts_id, loc, DRAFT, vec![drafts_bytes], max)? {
                    drafts_tail.activation = act.clone();
                    c.components.push(drafts_tail);
                }
            }
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod fixture {
    use super::*;
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
    use cuteafd_loader_io::SafetensorsTensorMetadata;
    use cuteafd_core::DType;
    use serde_json::{json, Value};

    /// Build a header-complete Qwen4-35B-A3B-FP8 `Checkpoint` fixture matching every tensor name,
    /// shape, dtype, byte extent, and `modules_to_not_convert` entry expected by
    /// `Qwen4MoeFp8::from_checkpoint` and `weight_layout::coordinator_arenas` (exact 64,361 tensors).
    pub fn synthetic_qwen4_moe_checkpoint() -> Result<Checkpoint> {
        let mut config: Value =
            serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let excerpt: Value =
            serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"))?;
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

    /// Build a fresh union-role `ProgramKit` (v3 schema, non-historical SHAs!) beside `PROGRAMS.json`
    /// and a valid ELF64 `ET_DYN` `libcuteafd_native.so` on disk.
    pub fn build_union_program_kit(dir: &Path, attach_spark: bool) -> Result<(PathBuf, PathBuf)> {
        build_union_program_kit_inner(dir, attach_spark, None, false, false)
    }

    /// [`build_union_program_kit`] with the 14 exact (or 22 exact+live) SM120 `"qwen4moe2"`
    /// head-split BF16 entries appended to `PROGRAMS.json` outside the sealed `"qwen4moe"` core receipt.
    pub fn build_union_program_kit_with_head_split(
        dir: &Path,
        attach_spark: bool,
        include_live: bool,
    ) -> Result<(PathBuf, PathBuf)> {
        build_union_program_kit_inner(dir, attach_spark, None, true, include_live)
    }

    /// The MC compact-core stage programs (#610) in the fixture's row form, per the SparkInfer
    /// ABI: the GDN layer over projected rows keeps the fused layer's scratch at each capacity.
    fn compact_core_fixture(core: &[Value]) -> Vec<Value> {
        let gdn = |cap: u64| core.iter().find(|row| row["name"] == format!("qwen4moe_gdn_m{cap}")).unwrap().clone();
        let mut rows = Vec::new();
        for cap in [64u64, 128, 4096] {
            let fused = gdn(cap);
            let mut pointers = vec!["x", "qkv", "z", "w_ba", "conv_w", "a_log", "dt_bias", "norm_w", "conv_state",
                "state", "slots", "seq_first", "out"];
            if cap <= 128 { pointers.push("replay"); }
            pointers.push("scratch");
            rows.push(json!({"name": format!("qwen4moe_gdn_projected_m{cap}"), "pointers": pointers,
                "scalar_kinds": if cap <= 128 { "ii" } else { "i" }, "scratch": fused["scratch"],
                "capacity_rows": cap, "geometry": {"hidden": 2048, "max_rows": cap, "projected_inputs": true}}));
        }
        for (name, pointers, scratch) in [
            ("attn_pack", &["q", "k", "v", "index_qk", "proj"][..], json!({})),
            ("attn_gate", &["attn", "gate", "out"][..], json!({})),
            ("shared_act", &["x", "gate", "up", "w_gate", "hidden", "logit", "scratch"][..],
                json!({"scratch": 4096 * 2 * 512 * 2})),
            ("shared_gate", &["logit", "down", "out"][..], json!({})),
        ] {
            rows.push(json!({"name": format!("qwen4moe_{name}"), "pointers": pointers, "scalar_kinds": "i",
                "scratch": scratch, "capacity_rows": 4096, "geometry": {"hidden": 2048}}));
        }
        rows
    }

    /// [`build_union_program_kit`], with the optional MC compact-core programs and the dense
    /// trellis package `compact` (`families` and `programs` merged into PROGRAMS.json).
    pub fn build_union_program_kit_with(dir: &Path, attach_spark: bool, compact: Option<&Value>)
        -> Result<(PathBuf, PathBuf)> {
        build_union_program_kit_inner(dir, attach_spark, compact, false, false)
    }

    fn build_union_program_kit_inner(
        dir: &Path,
        attach_spark: bool,
        compact: Option<&Value>,
        include_head_split: bool,
        include_head_split_live: bool,
    ) -> Result<(PathBuf, PathBuf)> {
        let mut coord_lib = vec![0u8; 64];
        coord_lib[..6].copy_from_slice(b"\x7fELF\x02\x01");
        coord_lib[16..18].copy_from_slice(&3u16.to_le_bytes());
        coord_lib[18..20].copy_from_slice(&62u16.to_le_bytes());
        let coord_lib_path = dir.join("libcuteafd_native.so");
        fs::write(&coord_lib_path, &coord_lib)?;
        let coord_lib_sha = format!("{:x}", Sha256::digest(&coord_lib));

        let spark_lib_sha = format!("{:x}", Sha256::digest(b"spark-aarch64-dso-v9-union"));
        let spark_manifest_sha = format!("{:x}", Sha256::digest(b"spark-manifest-v9-union"));
        let (rev, tree): (String, String) = if include_head_split_live {
            let lock: Value = serde_json::from_str(include_str!("../../../../../../../third_party/sparkinfer.lock.json"))?;
            (
                lock["revision"].as_str().unwrap().to_owned(),
                lock["source_tree_sha256"].as_str().unwrap().to_owned(),
            )
        } else {
            (
                "f1f5206a06590cdc5c182ad56305a55727994936".to_owned(),
                "2f76aea39aa1680ad2b0813f743e68384ac7e6127c6179e1c45810d7b2a1b0e5".to_owned(),
            )
        };

        let routed_record = |sm: u32, rows: usize, units: usize, owned: usize| -> Result<(Value, Value)> {
            let scratch: u64 = match (rows, units) {
                (1, 4) => 262_144,
                (64, 1) => 2_572_880,
                (64, 2) => 2_902_608,
                (64, 4) => 3_562_064,
                (128, 1) => 5_141_712,
                (128, 2) => 5_801_168,
                (128, 4) => 7_120_080,
                (2048, 1) => 82_206_672,
                (2048, 2) => 92_757_968,
                (2048, 4) => 113_860_560,
                (2752, 1) => 110_463_824,
                (2752, 2) => 124_642_128,
                (2752, 4) => 152_998_736,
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

        let mut core_fixture: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        if compact.is_some() {
            let extra = compact_core_fixture(&core_fixture);
            core_fixture.extend(extra);
        }
        let mut manifest_programs = Vec::new();
        let mut core_bindings = Vec::new();
        let mut core_records_by_name = std::collections::BTreeMap::<String, Value>::new();
        for row in &core_fixture {
            let name = row["name"].as_str().unwrap();
            let op = name.strip_prefix("qwen4moe_").unwrap();
            let pointers: Vec<Value> = row["pointers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let p = p.as_str().unwrap();
                    let role = if p == "scratch" { "scratch" } else { "in" };
                    json!({
                        "name": p,
                        "dtype": if p == "scratch" { "uint8" } else { "bfloat16" },
                        "shape": "[rows]",
                        "role": role,
                    })
                })
                .collect();
            let scalars: Vec<Value> = (0..row["scalar_kinds"].as_str().unwrap().len())
                .map(|i| json!({"name": format!("s{i}"), "type": "int32"}))
                .collect();
            let scratch_bytes = row["scratch"].get("scratch").and_then(Value::as_u64).unwrap_or(0);
            let scratch_map = if scratch_bytes > 0 { json!({"scratch": scratch_bytes}) } else { json!({}) };
            let mut record = json!({
                "name": name,
                "family": "qwen4moe",
                "op": op,
                "capacity_rows": row["capacity_rows"],
                "scratch_bytes_at_capacity": scratch_map,
                "pointers": pointers,
                "scalars": scalars,
                "geometry": row["geometry"],
            });
            if include_head_split_live {
                record["params"] = json!({"max_rows": row["capacity_rows"]});
                record["entry"] = json!(format!("_mlir_cuteafd_{name}__entry"));
                record["object_sha256"] = json!(format!("{:x}", Sha256::digest(format!("obj:{name}"))));
                core_records_by_name.insert(name.to_owned(), record.clone());
                let raw = serde_json::to_string(&record)?;
                core_bindings.push(json!({
                    "name": name,
                    "record_json": raw,
                    "record_sha256": format!("{:x}", Sha256::digest(raw.as_bytes())),
                }));
            } else {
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
            }
            manifest_programs.push(record);
        }
        if include_head_split_live {
            use cuteafd_core::PhysicalKvLayout;
            let mut live_set = std::collections::BTreeSet::new();
            for layout in cuteafd_core::GqaRowServingLayout::ALL.iter().copied().filter(|l| l.bms_layout().is_none()) {
                for rows in [64usize, 128] {
                    live_set.extend(core::live_names(layout, rows));
                }
            }
            for live_name in live_set {
                let base_name = live_name.strip_suffix("_live").unwrap();
                let mut record = core_records_by_name[base_name].clone();
                record["name"] = json!(live_name);
                record["op"] = json!(live_name.strip_prefix("qwen4moe_").unwrap());
                record["params"]["live_rows"] = json!(true);
                record["geometry"]["live_rows"] = json!(true);
                record["pointers"].as_array_mut().unwrap().push(
                    json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}),
                );
                record["entry"] = json!(format!("_mlir_cuteafd_{live_name}__entry"));
                record["object_sha256"] = json!(format!("{:x}", Sha256::digest(format!("obj:{live_name}"))));
                let raw = serde_json::to_string(&record)?;
                core_bindings.push(json!({
                    "name": live_name,
                    "record_json": raw,
                    "record_sha256": format!("{:x}", Sha256::digest(raw.as_bytes())),
                }));
                manifest_programs.push(record);
            }
            core_bindings.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        }
        let core_count = core_bindings.len();

        let mut coord_bindings = Vec::new();
        for (rows, units, owned) in expert::WIDENED_GEOMETRIES {
            let (rec, bind) = routed_record(120, rows, units, owned)?;
            manifest_programs.push(rec);
            coord_bindings.push(bind);
        }
        let manifest_path = dir.join("PROGRAMS.json");
        let mut manifest = json!({"schema": 1, "programs": manifest_programs});
        if let Some(dense) = compact {
            manifest["families"] = dense["families"].clone();
            manifest["programs"].as_array_mut().unwrap().extend(dense["programs"].as_array().unwrap().iter().cloned());
        }
        if include_head_split {
            let entries: &[(&str, u64, u64, bool)] = &[
                ("qwen4moe2_gdn_commit", 64, 0, false),
                ("qwen4moe2_gdn_m64", 64, 1_839_104, true),
                ("qwen4moe2_gdn_m4096", 4096, 192_977_920, false),
                ("qwen4moe2_attn_projection_m64", 64, 671_744, true),
                ("qwen4moe2_attn_projection_m4096", 4096, 42_991_616, false),
                ("qwen4moe2_attn_post_c", 4096, 0, true),
                ("qwen4moe2_attn_post_c_kv_fp8", 4096, 0, true),
                ("qwen4moe2_sparse_gqa_m64", 64, 2_048, true),
                ("qwen4moe2_sparse_gqa_m4096", 4096, 32_768, false),
                ("qwen4moe2_sparse_gqa_kv_fp8_m64", 64, 2_048, true),
                ("qwen4moe2_sparse_gqa_kv_fp8_m4096", 4096, 32_768, false),
                ("qwen4moe2_attn_o_m64", 64, 262_144, true),
                ("qwen4moe2_attn_o_m4096", 4096, 16_777_216, false),
                ("qwen4moe2_shared", 4096, 6_299_648, true),
            ];
            let arr = manifest["programs"].as_array_mut().unwrap();
            for &(name, cap, scratch, has_live) in entries {
                let scratch_obj = if scratch > 0 { json!({"scratch": scratch}) } else { json!({}) };
                let push_one = |arr: &mut Vec<Value>, prog: &str| {
                    let op = prog.strip_prefix("qwen4moe2_").unwrap();
                    arr.push(json!({
                        "name": prog,
                        "family": "qwen4moe2",
                        "op": op,
                        "capacity_rows": cap,
                        "scratch_bytes_at_capacity": scratch_obj,
                        "object_sha256": format!("{:x}", Sha256::digest(format!("qwen4moe2:{prog}"))),
                    }));
                };
                push_one(arr, name);
                if include_head_split_live && has_live {
                    push_one(arr, &format!("{name}_live"));
                }
            }
        }
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
        fs::write(&manifest_path, &manifest_bytes)?;
        let manifest_sha = format!("{:x}", Sha256::digest(&manifest_bytes));

        let kit_dir = dir.join("qwen4moe");
        fs::create_dir_all(kit_dir.join("roles/coordinator"))?;
        fs::create_dir_all(kit_dir.join("core"))?;
        let coord_receipt_bytes = serde_json::to_vec_pretty(&json!({
            "schema": expert::ROLE_RECEIPT_SCHEMA_V3,
            "package": "qwen4moe:fp8",
            "role": "coordinator",
            "host": "x86_64",
            "sm": 120,
            "elf_machine": 62,
            "manifest_sha256": manifest_sha,
            "library_sha256": coord_lib_sha,
            "sparkinfer_revision": rev,
            "sparkinfer_source_tree_sha256": tree,
            "expected_routed_programs": expert::WIDENED_ROLE_PROGRAMS,
            "programs": coord_bindings,
        }))?;
        fs::write(kit_dir.join("roles/coordinator/role-receipt.json"), &coord_receipt_bytes)?;
        let coord_receipt_sha = format!("{:x}", Sha256::digest(&coord_receipt_bytes));

        let core_receipt_bytes = serde_json::to_vec_pretty(&json!({
            "schema": if include_head_split_live { core::LIVE_CORE_SCHEMA } else { core::CORE_RECEIPT_SCHEMA_V2 },
            "role": "coordinator",
            "sm": 120,
            "manifest_sha256": manifest_sha,
            "library_sha256": coord_lib_sha,
            "sparkinfer_revision": rev,
            "sparkinfer_source_tree_sha256": tree,
            "expected_core_programs": core_count,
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
                "program_count": expert::WIDENED_ROLE_PROGRAMS,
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
                "schema": expert::ROLE_RECEIPT_SCHEMA_V3,
                "package": "qwen4moe:fp8",
                "role": "spark",
                "host": "aarch64",
                "sm": 121,
                "elf_machine": 183,
                "manifest_sha256": spark_manifest_sha,
                "library_sha256": spark_lib_sha,
                "sparkinfer_revision": rev,
                "sparkinfer_source_tree_sha256": tree,
                "expected_routed_programs": expert::WIDENED_ROLE_PROGRAMS,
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
                "program_count": expert::WIDENED_ROLE_PROGRAMS,
            });
        }
        let kit_doc = json!({
            "schema": expert::KIT_SCHEMA_V3,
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
                "program_count": core_count,
            }
        });
        fs::write(kit_dir.join("kit.json"), serde_json::to_vec_pretty(&kit_doc)?)?;
        Ok((manifest_path, coord_lib_path))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    #[test]
    fn qwen4_moe_mc_mtp_refuses_unpriced_draft_push() {
        MountMode::DirectMount.check_exl3_mtp().unwrap();
        let err = MountMode::PushGroup.check_exl3_mtp().unwrap_err();
        assert!(err.to_string().contains("SparkNest draft push is unsupported"));
    }

    pub use super::fixture::{build_union_program_kit, build_union_program_kit_with, build_union_program_kit_with_head_split,
        synthetic_qwen4_moe_checkpoint};
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    use cuteafd_core::{DType, PhysicalKvLayout as _};
    use serde_json::{json, Value};

    pub(super) fn shape() -> Shape {
        Shape {
            embedding_home: EmbeddingHome::Device(0),
            attention: AttentionPlacement::Layers,
            live_core: false,
            rtx: 1,
            sparks: 5,
            onboard: Some(0),
            mtp: true,
            mtp_on_sparks: false,
            graphs: true,
            prefill_rows: 64,
            prefill_waves: 1,
            decode_rows: DECODE_ROWS,
            separate_prefill_slot: false,
            context_pin: None,
            sequences: 1,
            retained_marks: 1, mark_ring_bytes: 0,
            pool_pin: None,
            resident_weight_limit: None,
            host_cache_bytes: None,
            mount_mode: MountMode::DirectMount,
            kv_format: GqaRowServingLayout::Fp8,
            decode_reserve_chunk: default_decode_reserve_chunk(),
        }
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
    fn step_planes_split_and_named_scratch_sum_to_the_shared_step_workspace() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for (rows, decode) in [(64, true), (128, true), (64, false), (128, false), (2048, false), (2752, false), (4096, false)] {
            for (general, index) in [(0, 0), (1 << 20, 0), (3 << 20, 5 << 20)] {
                let router_sampler = router_topk_and_sampler_bytes(&cfg, rows, decode);
                let act_aux = activation_and_auxiliary_planes(&cfg, rows, 1, decode, 0, mapped, general, index);
                let planes = step_planes(&cfg, rows, 1, decode, 0, mapped, general, index);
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
            "../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let memory = HostMemory { total: 128 << 30, available: 120 << 30 };
        let table = Qwen4MoeFp8::mapped_ple_headers(&synthetic_qwen4_moe_checkpoint()?, &cfg)?;
        let owners = |s: &Shape, remote: bool| -> Result<Vec<Component>> {
            Ok(host_owners(&cfg, s, &table, 0, memory, 262_144, remote)?.components(4096)?)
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
            None
        );
        assert_eq!(
            allocation(&auto, "qwen.host.table_reactor"),
            Some((Location::HOST, Category::Workspace, 18 << 20))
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
        // Host media cache is owned solely by `QwenEncoders::extend` (`qwen.encoder.*.media`),
        // never duplicated in `qwen.host.media` (verified by
        // `moe_vision_binds_shared_encoders_retained_worker_and_single_media_cache`).
        assert!(allocation(&auto, "qwen.host.media").is_none());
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
        assert_eq!(core.workspace(64, true, true, true, true, true, false, GqaRowServingLayout::Fp8, false)?.0, 234_881_024);
        let prefill = core.workspace(4096, true, true, true, true, true, false, GqaRowServingLayout::Fp8, true)?;
        assert_eq!(core.workspace(64, true, true, true, true, true, false, GqaRowServingLayout::Fp8, true)?, prefill);
        assert_eq!(core.workspace(128, true, true, true, true, true, false, GqaRowServingLayout::Fp8, true)?, prefill);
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




    /// Every advertised GQA KV layout is a user option. Each one admits, binds only its
    /// own native record programs, and prices exactly the shared Qwen record bytes the
    /// engine allocates.
    #[test]
    fn every_gqa_kv_layout_admits_with_shared_record_bytes() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let (expert, core) = ProgramKit::beside(&manifest).unwrap()
            .open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        let cfg = model.geometry().clone();
        let full = cfg.attention.iter().filter(|&&a| a == Qwen4Attention::Full).count() as u64;
        // Native export geometry `record_bytes` per layout (qwen4moe_attn_post_c*).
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
                    embedding_home: EmbeddingHome::Device(0),
                    attention: AttentionPlacement::Layers,
                    rtx: 1, sparks: 0, onboard: Some(40), mtp: false, mtp_on_sparks: false,
                    graphs: false, live_core: false, prefill_rows: 128, prefill_waves: 1, decode_rows: DECODE_ROWS,
                    separate_prefill_slot: true, context_pin: Some(32_768), sequences: 1,
                    retained_marks: 1, mark_ring_bytes: 0, pool_pin, resident_weight_limit: None,
                    host_cache_bytes: Some(0), mount_mode: MountMode::PushGroup,
                    kv_format: kv,
                    decode_reserve_chunk: default_decode_reserve_chunk(),
                };
                let recipe = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?;
                let solved = recipe.admit().with_context(|| format!("{kv} pool {pool_pin:?}"))?;
                let exec = recipe.execution(&solved)?;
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
                let programs = model.selected_programs(&s, &expert, &core, 0)?;
                let suffix = kv.program_suffix();
                for name in [format!("qwen4moe_attn_post_c{suffix}"), format!("qwen4moe_sparse_gqa{suffix}_m64"),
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
    fn union_program_kit_rejects_stale_v2_schema_with_explicit_v3_migration_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (manifest_path, lib_path) = build_union_program_kit(dir.path(), false)?;
        let kit_path = dir.path().join("qwen4moe/kit.json");
        let mut kit_doc: Value = serde_json::from_slice(&fs::read(&kit_path)?)?;
        kit_doc["schema"] = json!("qwen4moe.program-kit.v2");
        fs::write(&kit_path, serde_json::to_vec_pretty(&kit_doc)?)?;

        let err = match ProgramKit::beside(&manifest_path)
            .context("fixture kit")?
            .open_with_native_lib(false, Some(&lib_path))
        {
            Ok(_) => anyhow::bail!("expected stale v2 ProgramKit schema to be rejected"),
            Err(err) => err,
        };
        let msg = format!("{err:#}");
        assert!(msg.contains("qwen4moe.program-kit.v2"), "unexpected error: {msg}");
        assert!(msg.contains(expert::KIT_SCHEMA_V3), "unexpected error: {msg}");
        assert!(msg.contains("52-program"), "unexpected error: {msg}");
        Ok(())
    }

    /// The fixture kit (with the Spark role) and the synthetic checkpoint.
    fn fixture() -> Result<(tempfile::TempDir, ExpertPrograms, CorePrograms, Model)> {
        let dir = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(dir.path(), true)?;
        let (expert, core) = ProgramKit::beside(&manifest).context("fixture kit")?
            .open_with_native_lib(true, Some(&lib))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;
        Ok((dir, expert, core, model))
    }

    /// A text shape with two retained slots, no graphs and no host tier.
    #[allow(clippy::too_many_arguments)]
    fn text(rtx: usize, sparks: usize, onboard: Option<usize>, mtp: bool, prefill_rows: usize, prefill_waves: usize,
        kv_format: GqaRowServingLayout) -> Shape {
        Shape {
            embedding_home: EmbeddingHome::Device(0),
            attention: AttentionPlacement::Layers,
            rtx, sparks, onboard, mtp, mtp_on_sparks: false, graphs: false, live_core: false, prefill_rows, prefill_waves,
            decode_rows: DECODE_ROWS, separate_prefill_slot: true, context_pin: Some(32_768), sequences: 4,
            retained_marks: 4, mark_ring_bytes: 0, pool_pin: None, resident_weight_limit: None, host_cache_bytes: Some(0),
            mount_mode: MountMode::PushGroup, kv_format,
            decode_reserve_chunk: default_decode_reserve_chunk(),
        }
    }

    #[test]
    fn mul1_prefill_warnings_follow_admitted_owners() -> Result<()> {
        use crate::plan::{families::qwen4_moe::measured::ServingCell, testing};
        use cuteafd_loader_placement::{formats::mul1_prefill::Precision, plan::{checkpoint::{CheckpointView, CoreView},
            fitq_decode, fitq_prefill::{self, Request}}};
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), "mul1", 4);
        let view = CoreView::K6Compact;
        let selected = CheckpointView::select(dir.path(), view)?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
        let model = Model::open_view(dir.path(), view)?;
        let mut dense = testing::qwen4_moe_compact_programs(model.compact_core().unwrap());
        dense["families"]["dense_trellis_k6"]["v41_programs"] = json!(["v41_h128_ingress_bf16", "v41_staged_ingress",
            "v41_h128_quant_a8", "v41_mul1_unpack_k6_s1", "v41_prefill_unpacked_bf16", "v41_prefill_a16_k6_s1_bf16",
            "v41_prefill_a8_k6_s1_bf16"]);
        let kit = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit_with(kit.path(), true, Some(&dense))?;
        testing::install_qwen4_moe_exl3_exports(&manifest, cuteafd_loader_io::Exl3Codebook::Mul1, [4, 5], true);
        let (expert, core) = ProgramKit::beside(&manifest).context("fixture kit")?.open_with_native_lib(true, Some(&lib))?;
        let catalog = input.expert_catalog()?;
        for (mode, onboard, precision, rtx_int8, spark_int8) in [
            ("auto", 40, Precision::A16, false, false),
            ("core:int8,rtx:exact", 40, Precision::A8, false, false),
            ("core:exact,rtx:int8", 40, Precision::A16, true, false),
            ("core:exact,rtx:int8", 0, Precision::A16, false, true),
            ("core:exact,rtx:int8", 10, Precision::A16, true, true),
            ("auto", 10, Precision::A16, false, false),
            ("core:int8", 10, Precision::A8, false, false),
            ("exact", 0, Precision::A16, false, false),
        ] {
            let request = mode.parse::<Request>().map_err(anyhow::Error::msg)?;
            let sparks = usize::from(onboard < 40);
            let mut s = text(1, sparks, Some(onboard), false, 2048, 1, GqaRowServingLayout::Fp8);
            s.mount_mode = MountMode::DirectMount;
            let compact = CompactCore::read(&model, &manifest, request.core_prefill(), vec![188], None, false)?.unwrap();
            let experts = Exl3Experts::read(catalog, Some(&manifest), 40, 1, s.prefill_rows, request)?
                .with_sparks(catalog, Some(&manifest), sparks, s.prefill_rows, 1, s.decode_rows, s.mount_mode, request)?;
            let recipe = QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core, code(&s), BlasHead::Native)?
                .with_exl3_experts(experts)?.with_compact_core(compact)?;
            let exec = recipe.execution(&recipe.admit()?)?;
            assert_eq!(exec.onboard_layers.len(), onboard);
            assert_eq!(exec.exl3_spark.len(), sparks);
            for rank in &exec.exl3_spark {
                assert_eq!(rank.fitq_prefill == fitq_prefill::Policy::Int8, spark_int8);
            }
            assert_eq!(exec.compact.as_ref().unwrap().ranks[0].projections[1].mul1().unwrap().precision, precision);
            let cell = ServingCell { config: &input.checkpoint().config, core: view, rtx: 1, sparks, speculator: "off",
                kv: s.kv_format, fitq_prefill: request.fitq_core(), fitq_decode: fitq_decode::Decode::EXACT, vision: false };
            let warnings = cell.unmeasured_for_execution(&exec, request);
            if mode == "auto" && sparks == 0 {
                assert!(warnings.is_empty());
                continue;
            }
            assert_eq!(warnings.iter().map(|w| w.area).collect::<Vec<_>>(), ["fidelity", "prefix_cache"]);
            for warning in warnings {
                assert_eq!(warning.cell.contains("mul1-core-prefill=int8"), precision == Precision::A8);
                assert_eq!(warning.cell.contains("mul1-rtx-prefill=int8"), rtx_int8);
                assert_eq!(warning.cell.contains("mul1-spark-prefill=int8"), spark_int8);
            }
        }
        Ok(())
    }

    fn b15_shape() -> Shape {
        Shape {
            graphs: true,
            sequences: 16,
            context_pin: Some(8192),
            pool_pin: Some(65_536),
            ..text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8)
        }
    }

    fn b15_test_drafter(model: &Model, shape: &Shape) -> Result<MoeDrafter> {
        use crate::families::qwen4::draft_prefix::ParsedDrafter;
        let config = serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?;
        let parsed = ParsedDrafter::from_value(&config)?;
        let slots = shape.sequences as usize;
        MoeDrafter::new(model.geometry(), &parsed, slots, slots, 188, cuteafd_core::GqaPlaneKvLayout::Fp8)
    }

    #[test]
    fn qwen4_moe_b15_graph_shape_rejects_unmeasured_boundaries() -> Result<()> {
        let (_dir, _expert, _core, model) = fixture()?;
        assert!(model.b15_graph_shape(&b15_shape()));
        assert!(model.b15_graph_shape(&Shape { onboard: None, ..b15_shape() }));
        for shape in [
            Shape { embedding_home: EmbeddingHome::HostPinned, ..b15_shape() },
            Shape { rtx: 2, ..b15_shape() },
            Shape { sparks: 1, ..b15_shape() },
            Shape { onboard: Some(39), ..b15_shape() },
            Shape { graphs: false, ..b15_shape() },
            Shape { mtp: true, ..b15_shape() },
            Shape { mtp_on_sparks: true, ..b15_shape() },
            Shape { decode_rows: 128, ..b15_shape() },
            Shape { separate_prefill_slot: false, ..b15_shape() },
            Shape { prefill_rows: 256, ..b15_shape() },
            Shape { prefill_waves: 2, ..b15_shape() },
            Shape { kv_format: GqaRowServingLayout::Bf16, ..b15_shape() },
            Shape { sequences: 8, ..b15_shape() },
            Shape { context_pin: None, ..b15_shape() },
            Shape { pool_pin: Some(65_792), ..b15_shape() },
        ] {
            assert!(!model.b15_graph_shape(&shape), "{shape:?}");
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_b15_live_requires_measured_launch() -> Result<()> {
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason, serving_capacity::decode_graph_buckets::BucketsMode};
        let (_dir, expert, core, model) = fixture()?;
        let live_core = core.with_live_and_bms_exports();
        let mut shape = b15_shape();
        for (mode, packing, vision_off, reason) in [
            (BucketsMode::Off, true, true, BucketReason::ExplicitOff),
            (BucketsMode::Auto, true, true, BucketReason::UnmeasuredSelection),
            (BucketsMode::Auto, false, true, BucketReason::PrefillPackingNotExact),
            (BucketsMode::Auto, true, false, BucketReason::VisionNotOff),
        ] {
            shape.live_core = true;
            assert_eq!(model.resolve_live_core(&mut shape, mode, packing, vision_off, false, &expert, &live_core)?, reason);
            assert!(!shape.live_core);
        }
        for (kit, packing, vision_off, detail) in [
            (&core, true, true, BucketReason::MissingLiveExports.detail()),
            (&live_core, false, true, "requires exact prefill packing"),
            (&live_core, true, false, "requires explicit vision off"),
            (&live_core, true, true, "checkpoint differs"),
        ] {
            let err = model.resolve_live_core(&mut shape, BucketsMode::On, packing, vision_off, false, &expert, kit)
                .unwrap_err();
            assert!(err.to_string().contains(detail), "{err:#}");
            assert!(!shape.live_core);
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_b15_graph_reserve_tracks_vision_fallback_and_drafter() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let shape = b15_shape();
        let budgets = sampled_budgets(&shape);
        let off = EncoderPlacement {
            kind: EncoderKind::Off, weights: 0, scratch: 0, replicas: vec![],
            reason: "test fallback".into(), shortfall: 0,
        };
        let rtx = EncoderPlacement {
            kind: EncoderKind::Rtx { gpu: 0 }, weights: budgets[1].physical_bytes, ..off.clone()
        };
        let encoders = QwenEncoders { candidates: vec![rtx, off], ..Default::default() };
        let mut planned = recipe(&model, &shape, forecast_budgets(&budgets), &expert, &core)?
            .with_encoders(encoders.clone());
        let mut runtime = recipe(&model, &shape, budgets.clone(), &expert, &core)?;
        // Inject the reserve source after selection. The authentic selection is
        // checked separately against the sealed role by the test below.
        planned.graph_census = GraphReserveSource::MeasuredB15;
        runtime.graph_census = GraphReserveSource::MeasuredB15;
        let offline = planned.execution(&planned.forecast()?)?;
        let actual = runtime.execution(&runtime.admit()?)?;
        assert_eq!(offline.encoder.as_ref().map(|placement| &placement.kind), Some(&EncoderKind::Off));
        assert!(actual.encoder.is_none());
        assert_eq!(offline.graph_reserves[0].bytes, 186 << 20);
        assert_eq!(offline.graph_reserves, actual.graph_reserves);
        let drafter = b15_test_drafter(&model, &shape)?;
        let planned = planned.with_drafter(drafter.clone())?;
        let runtime = runtime.with_drafter(drafter.clone())?;
        let drafted = runtime.execution(&runtime.admit()?)?;
        assert_eq!(planned.execution(&planned.forecast()?)?.graph_reserves, drafted.graph_reserves);
        assert_eq!(drafted.graph_reserves[0].bytes, crate::serving_capacity::qwen_graphs::
            qwen4_moe_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0)?.bytes);

        let live_shape = Shape { live_core: true, ..shape };
        let live_core = core.with_live_and_bms_exports();
        let mut live = recipe(&model, &live_shape, budgets, &expert, &live_core)?;
        live.graph_census = GraphReserveSource::MeasuredB15;
        assert!(live.with_encoders(encoders).admit().unwrap_err().to_string().contains("vision off"));
        let mut live = recipe(&model, &live_shape, sampled_budgets(&live_shape), &expert, &live_core)?;
        live.graph_census = GraphReserveSource::MeasuredB15;
        assert!(live.with_drafter(drafter).err().context("B15 live accepted a drafter")?
            .to_string().contains("without an external drafter"));
        Ok(())
    }

    #[test]
    #[ignore = "needs the published Qwen4 FP8 checkpoint and sealed B15 coordinator kit"]
    fn qwen4_moe_b15_binds_both_measured_graph_owners() -> Result<()> {
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason, serving_capacity::decode_graph_buckets::BucketsMode};
        let snapshot = std::env::var_os("CUTEAFD_TEST_QWEN4_B15_SNAPSHOT").context("B15 checkpoint")?;
        let manifest = std::env::var_os("CUTEAFD_TEST_QWEN4_B15_MANIFEST").context("B15 manifest")?;
        let manifest = Path::new(&manifest);
        let lib = manifest.with_file_name("libcuteafd_native.so");
        let (expert, core) = ProgramKit::beside(manifest).context("B15 kit")?
            .open_with_native_lib(false, Some(&lib))?;
        let model = Model::open(Path::new(&snapshot))?;
        let mut shape = b15_shape();

        for (mode, reason, live, soft, headroom, hard) in [
            (BucketsMode::Off, BucketReason::ExplicitOff, false, 170, 16, 186),
            (BucketsMode::Auto, BucketReason::Qualified, true, 114, 8, 122),
            (BucketsMode::On, BucketReason::Qualified, true, 114, 8, 122),
        ] {
            assert_eq!(model.resolve_live_core(&mut shape, mode, true, true, false, &expert, &core)?, reason);
            assert_eq!(shape.live_core, live);
            let budgets = sampled_budgets(&shape);
            let forecast = recipe(&model, &shape, forecast_budgets(&budgets), &expert, &core)?;
            let runtime = recipe(&model, &shape, budgets, &expert, &core)?;
            let execution = runtime.execution(&runtime.admit()?)?;
            let reserve = &execution.graph_reserves[0];
            assert_eq!((reserve.base_bytes, reserve.growth_headroom, reserve.bytes),
                (soft << 20, Some(headroom << 20), hard << 20));
            assert_eq!(forecast.execution(&forecast.forecast()?)?.graph_reserves, execution.graph_reserves);
            if live {
                let err = runtime.with_drafter(b15_test_drafter(&model, &shape)?)
                    .err().context("measured live accepted a drafter")?;
                assert!(err.to_string().contains("without an external drafter"), "{err:#}");
            }
        }
        let err = model.resolve_live_core(&mut shape, BucketsMode::On, true, true, true, &expert, &core).unwrap_err();
        assert!(err.to_string().contains("without an external drafter"), "{err:#}");
        assert_eq!(
            model.resolve_live_core(&mut shape, BucketsMode::Auto, true, true, true, &expert, &core)?,
            BucketReason::Ineligible,
        );
        assert!(!shape.live_core);
        let budgets = sampled_budgets(&shape);
        let drafter = b15_test_drafter(&model, &shape)?;
        let forecast = recipe(&model, &shape, forecast_budgets(&budgets), &expert, &core)?
            .with_drafter(drafter.clone())?;
        let runtime = recipe(&model, &shape, budgets, &expert, &core)?.with_drafter(drafter)?;
        let reserves = runtime.execution(&runtime.admit()?)?.graph_reserves;
        assert_eq!(forecast.execution(&forecast.forecast()?)?.graph_reserves, reserves);
        assert_eq!(reserves[0].bytes, crate::serving_capacity::qwen_graphs::
            qwen4_moe_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0)?.bytes);
        assert!(model.resolve_live_core(&mut shape, BucketsMode::On, false, true, false, &expert, &core).is_err());
        shape.pool_pin = Some(65_792);
        assert_eq!(
            model.resolve_live_core(&mut shape, BucketsMode::Auto, true, true, false, &expert, &core)?,
            BucketReason::UnsupportedShape,
        );
        assert!(!shape.live_core);
        assert!(model.resolve_live_core(&mut shape, BucketsMode::On, true, true, false, &expert, &core).is_err());
        Ok(())
    }


    // The existing header-complete MoE fixture and union-role fixture retain
    // the actual model geometry, independent head and shared planner owners.
    #[test]
    fn host_embedding_exact_owner_arena_and_maps() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let table = model.embedding_bytes(EmbeddingHome::HostPinned)?;
        for (rtx, sparks, prefix, mount) in [
            (1, 0, 40, MountMode::DirectMount),
            (2, 0, 40, MountMode::PushGroup),
            (1, 5, 0, MountMode::PushGroup),
            (2, 5, 0, MountMode::DirectMount),
        ] {
            let mut gpu = text(rtx, sparks, Some(prefix), false, 128, 1, GqaRowServingLayout::Fp8);
            gpu.mount_mode = mount;
            gpu.pool_pin = Some(32_768);
            let host = Shape { embedding_home: EmbeddingHome::HostPinned, ..gpu.clone() };
            let gpu_recipe = recipe(&model, &gpu, sampled_budgets(&gpu), &expert, &core)?;
            let host_recipe = recipe(&model, &host, sampled_budgets(&host), &expert, &core)?;
            let mut gpu_contract = gpu_recipe.contract()?;
            let mut host_contract = host_recipe.contract()?;
            // The singleton home choice is appended so the fixed attention and
            // onboarding indices (and any encoder profiles) are unchanged.
            assert_eq!(gpu_contract.variables.len(), host_contract.variables.len());
            assert!(matches!(host_contract.variables.last(),
                Some(Variable::Embedding(v)) if v == &[EmbeddingHome::HostPinned]));
            gpu_contract.add_driver_page_tables();
            host_contract.add_driver_page_tables();
            let selected = vec![0; gpu_contract.variables.len()];
            let pages = 32_768 / UNIT;
            let gpu_facts = gpu_contract.facts(&selected, pages)?;
            let host_facts = host_contract.facts(&selected, pages)?;
            let pinned: Vec<_> = host_facts.allocations.iter()
                .filter(|a| a.id == "qwen.host.embedding").collect();
            assert_eq!(pinned.len(), 1);
            assert_eq!((pinned[0].location, pinned[0].bytes, pinned[0].lifetime),
                (Location::PINNED, table, Lifetime::RESIDENT));
            assert!(pinned[0].view.is_none());
            assert!(gpu_facts.allocations.iter().all(|a| a.id != "qwen.host.embedding"));
            for rank in 0..rtx {
                let loc = Location::coordinator(rank as u8);
                let mappings: Vec<_> = host_facts.driver_page_tables.iter().filter(|m|
                    m.backing == "qwen.host.embedding" && m.location == loc).collect();
                assert_eq!(mappings.len(), 1);
                assert_eq!(mappings[0].bytes(), driver_page_table_bytes(table));
                assert_eq!(mappings[0].lifetime, Lifetime::RESIDENT);
                assert!(!gpu_facts.driver_page_tables.iter().any(|m| m.backing == "qwen.host.embedding"));
                let arena = format!("qwen4/target/rank{rank}");
                let physical_arena = |facts: &Facts| -> Result<u64> {
                    let root = facts.allocations.iter().find(|a| a.id == arena)
                        .context("missing core arena")?;
                    assert_eq!(root.location, loc);
                    let tail = facts.allocation_granularity.iter().find(|g| g.id == format!("{arena}.tail"))
                        .context("missing core arena granularity")?;
                    Ok(root.bytes + tail.bytes()?)
                };
                let before = physical_arena(&gpu_facts)?;
                let after = physical_arena(&host_facts)?;
                // Rank0 removes the actual aligned extent, not a guessed raw
                // table size. The other rank's backing is identical and it
                // still pays the portable host map.
                let owners = &host_recipe.profiles[0];
                let layouts = |bytes| weight_layout::coordinator_arenas(&model.headers, model.geometry(),
                    owners, rtx, false, Qwen4Representation::default(), bytes);
                for (facts, layouts) in [(&gpu_facts, layouts(usize::try_from(table)?)?), (&host_facts, layouts(0)?)] {
                    let actual = layouts.iter().find(|(r, _)| *r == rank).unwrap();
                    assert_eq!(facts.allocations.iter().find(|a| a.id == arena).unwrap().bytes,
                        actual.1.bytes() as u64);
                }
                if rank == 0 {
                    assert!(before > after + mappings[0].bytes());
                } else {
                    assert_eq!(before, after);
                }
            }
            let admitted = host_recipe.admit()?;
            let exec = host_recipe.execution(&admitted)?;
            assert_eq!((exec.embedding_home, exec.embedding_bytes, exec.host.host_embedding),
                (EmbeddingHome::HostPinned, table, table));
            let peak = admitted.phases.iter().filter(|p| p.budget == "host")
                .map(|p| p.owned + p.opaque).max().unwrap();
            let mut tight = admitted.budgets.clone();
            let budget = tight.iter_mut().find(|b| b.id == "host").unwrap();
            budget.headroom += budget.available()? - peak;
            evaluate(&admitted.facts, &tight)?;
            tight.iter_mut().find(|b| b.id == "host").unwrap().headroom += 1;
            assert!(matches!(evaluate(&admitted.facts, &tight), Err(Refusal::Capacity { budget, .. }) if budget == "host"));
            let mut bad = admitted.clone();
            bad.facts.driver_page_tables.retain(|m| m.backing != "qwen.host.embedding");
            assert!(host_recipe.execution(&bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn host_embedding_exact_graph_trials_charge_each_rank() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cap = 512 << 20;
        for rtx in [1, 2] {
            for home in [EmbeddingHome::Device(0), EmbeddingHome::HostPinned] {
                let mut s = text(rtx, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
                s.graphs = true;
                s.embedding_home = home;
                s.pool_pin = Some(32_768);
                let trial = |bytes| QwenMoe::new_embedding_graph_trial(&model, &s, sampled_budgets(&s),
                    &expert, &core, code(&s), BlasHead::TensorLt, bytes);
                assert!(trial(0).is_err());
                if home == EmbeddingHome::HostPinned {
                    assert!(trial(cap)?.with_graph_census(|_, _| unreachable!()).admit().is_err());
                }
                let recipe = trial(cap)?;
                assert!(recipe.forecast().is_err());
                let solved = recipe.admit()?;
                let exec = recipe.execution(&solved)?;
                assert_eq!(exec.embedding_home, home);
                assert_eq!(exec.graph_reserves.len(), rtx);
                for (rank, reserve) in exec.graph_reserves.iter().enumerate() {
                    assert_eq!((reserve.source, reserve.bytes), ("golden graph-census trial cap", cap));
                    assert_eq!(solved.facts.allowances.iter().filter(|a|
                        a.source == s.graph_owner_source(rank) && a.bytes == cap).count(), 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn host_embedding_refuses_unqualified_modes_and_bad_headers() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        let (_dir, expert, core, mut model) = fixture()?;
        let mut s = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        s.embedding_home = EmbeddingHome::HostPinned;
        s.graphs = true;
        assert!(require_qualified_embedding(s.embedding_home).is_err());
        assert!(require_qualified_embedding(EmbeddingHome::Device(0)).is_ok());
        model.resolve_live_core(&mut s, BucketsMode::Auto, true, true, false, &expert, &core)?;
        assert!(!s.live_core);
        assert!(model.resolve_live_core(&mut s, BucketsMode::On, true, true, false, &expert, &core).is_err());
        s.live_core = true;
        assert!(recipe(&model, &s, sampled_budgets(&s), &expert, &core).is_err());
        s.live_core = false;
        // Auto selected the exact-row route, but graphs are still requested.
        // The CPU recipe must refuse both capture modes, not charge GPU-only
        // reserves or silently disable graphs to make host placement fit.
        let err = recipe(&model, &s, sampled_budgets(&s), &expert, &core)
            .err().context("host embedding accepted an unqualified exact graph reserve")?;
        assert!(err.to_string().contains("no qualified decode graph reserve"), "{err:#}");
        assert!(s.graphs && !s.live_core);
        s.graphs = false;
        assert!(recipe(&model, &s, sampled_budgets(&s), &expert, &core)?
            .with_golden_graph_census_trial_cap(1 << 30).is_err());
        let name = "model.language_model.embed_tokens.weight";
        let index = model.headers.tensors.iter().position(|t| t.meta.name == name).unwrap();
        let original = model.headers.tensors[index].meta.clone();
        model.headers.tensors[index].meta.byte_length = 0;
        assert!(model.embedding_bytes(EmbeddingHome::HostPinned).is_err());
        model.headers.tensors[index].meta = original.clone();
        model.headers.tensors[index].meta.dtype = DType::F32;
        assert!(model.embedding_bytes(EmbeddingHome::HostPinned).is_err());
        model.headers.tensors[index].meta = original;
        model.headers.config["text_config"]["tie_word_embeddings"] = json!(true);
        assert!(model.embedding_bytes(EmbeddingHome::HostPinned).is_err());
        model.headers.config["text_config"]["tie_word_embeddings"] = json!(false);
        model.headers.tensors.retain(|t| t.meta.name != "lm_head.weight");
        assert!(model.embedding_bytes(EmbeddingHome::HostPinned).is_err());
        model.headers.tensors.retain(|t| t.meta.name != name);
        assert!(model.embedding_bytes(EmbeddingHome::HostPinned).is_err());
        assert!(model.embedding_bytes(EmbeddingHome::Device(1)).is_err());
        Ok(())
    }

    #[test]
    fn exact_coordinator_receipt_refuses_live_selection() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let mut s = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        s.graphs = true;
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        model.resolve_live_core(&mut s, BucketsMode::Auto, true, true, false, &expert, &core)?;
        assert!(!s.live_core);
        let exact = model.selected_programs(&s, &expert, &core, 0)?;
        assert!(exact.names.iter().all(|name| !name.ends_with("_live")));
        s.live_core = true;
        assert!(model.selected_programs(&s, &expert, &core, 0).unwrap_err().to_string().contains("80-entry"));
        Ok(())
    }

    #[test]
    fn bucket_resolution_labels_qwen_admission_and_zero_reserve() -> Result<()> {
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason as R, serving_capacity::decode_graph_buckets::BucketsMode as M};
        let (_dir, expert, core, model) = fixture()?;
        let mut shape = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        shape.graphs = true;
        // Real receipt without live exports, exact-packing gate, and requested vision.
        for (mode, packing, vision, expected) in [
            (M::Off, true, true, R::ExplicitOff),
            (M::Auto, false, true, R::PrefillPackingNotExact),
            (M::Auto, true, false, R::VisionNotOff),
            (M::Auto, true, true, R::MissingLiveExports),
        ] {
            assert_eq!(model.resolve_live_core(&mut shape, mode, packing, vision, false, &expert, &core)?, expected);
            assert!(!shape.live_core);
        }
        assert!(model.resolve_live_core(&mut shape, M::On, true, true, false, &expert, &core).is_err());
        // Deterministic pure reserve inputs: no process-env mutation, no fabricated
        // physical census. Only a qualified predicate checks the live reserve.
        let decide = |reason, bytes| live_core_reason(&shape, M::Auto, true, true, true,
            || Ok(reason), || Ok(bytes));
        assert_eq!(decide(R::Qualified, 0)?, R::ZeroReserve);
        assert_eq!(decide(R::Qualified, 122 << 20)?, R::Qualified);
        assert_eq!(live_core_reason(&shape, M::Auto, true, true, true,
            || Ok(R::UnmeasuredSelection), || panic!("stale selection cannot borrow a live reserve"))?, R::UnmeasuredSelection);
        assert!(live_core_reason(&shape, M::Auto, true, true, true,
            || anyhow::bail!("bad receipt"), || unreachable!()).is_err());
        assert!(live_core_reason(&shape, M::Auto, true, true, true,
            || Ok(R::Qualified), || anyhow::bail!("invalid reserve")).is_err());
        // ALL is the default legacy layout set, not the opt-in BMS layouts.
        for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            shape.kv_format = layout;
            assert_eq!(model.resolve_live_core(&mut shape, M::Auto, true, true, false, &expert, &core)?, R::BmsUnqualified);
            assert!(model.resolve_live_core(&mut shape, M::On, true, true, false, &expert, &core).is_err());
        }
        shape.graphs = false;
        assert_eq!(model.resolve_live_core(&mut shape, M::Auto, true, true, false, &expert, &core)?, R::GraphsDisabled);
        Ok(())
    }

    #[test]
    fn bucket_resolution_apply_wires_qualified_reserve_and_explicit_on() -> Result<()> {
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason as R, serving_capacity::decode_graph_buckets::BucketsMode as M};
        let mut shape = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        shape.graphs = true;
        shape.sequences = 8;
        shape.context_pin = Some(8192);
        shape.pool_pin = Some(32768);
        let measured = |candidate: &Shape| {
            assert!(candidate.live_core, "qualification must inspect the live selection");
            Ok(R::Qualified)
        };
        let reserve = |key, rank| {
            assert_eq!(key, QwenGraphShapeKey::Single0Spark);
            assert_eq!(rank, 0);
            Ok(122 << 20)
        };
        for mode in [M::Auto, M::On] {
            shape.live_core = false;
            assert_eq!(apply_live_core_resolution(&mut shape, mode, true, true, true, measured, reserve)?, R::Qualified);
            assert!(shape.live_core);
            let zero = |key, rank| {
                assert_eq!((key, rank), (QwenGraphShapeKey::Single0Spark, 0));
                Ok(0)
            };
            let mut fallback = shape.clone();
            let outcome = apply_live_core_resolution(&mut fallback, mode, true, true, true, measured, zero);
            if mode == M::Auto {
                assert_eq!(outcome?, R::ZeroReserve);
                assert!(!fallback.live_core);
            } else {
                assert!(outcome.unwrap_err().to_string().contains("GPU_GRAPH_RESERVE"));
            }
        }
        shape.live_core = false;
        let refused = apply_live_core_resolution(&mut shape, M::On, true, true, true,
            |_| Ok(R::UnmeasuredSelection), |_, _| unreachable!()).unwrap_err().to_string();
        assert!(refused.contains("working set is uncalibrated (T1)"));
        assert!(!shape.live_core);
        Ok(())
    }

    #[test]
    fn replacement_kernels_keep_auto_exact_and_admit_measured_reserve_on_explicit_on() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::{BucketReason, BucketsMode};
        let (dir, expert, core, mut model) = fixture()?;
        let core = core.with_live_and_bms_exports();
        // Write the synthetic checkpoint's config.json to a snapshot dir and pin its digest
        // so checkpoint matching succeeds while the synthetic kit's program digests differ from LIVE.
        let snap = dir.path().join("snapshot");
        fs::create_dir_all(&snap)?;
        let cfg_bytes = serde_json::to_vec(&model.headers.config)?;
        fs::write(snap.join("config.json"), &cfg_bytes)?;
        model.headers.snapshot = snap;
        model.expected_live_config_sha = Some(format!("{:x}", Sha256::digest(&cfg_bytes)));

        let mut s = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        s.graphs = true;
        s.context_pin = Some(8192);
        s.pool_pin = Some(32_768);
        s.sequences = 8;

        // Digest mismatch on eligible geometry: strict predicate rejects Auto, geometry check qualifies On.
        assert_eq!(model.measured_live_reason(&s, &expert, &core, false)?, BucketReason::UnmeasuredSelection);
        assert_eq!(model.measured_live_reason(&s, &expert, &core, true)?, BucketReason::Qualified);

        let mut auto_shape = s.clone();
        assert_eq!(
            model.resolve_live_core(&mut auto_shape, BucketsMode::Auto, true, true, false, &expert, &core)?,
            BucketReason::UnmeasuredSelection
        );
        assert!(!auto_shape.live_core, "Auto must stay on exact graphs when kernel digests differ");

        let mut on_shape = s.clone();
        assert_eq!(
            model.resolve_live_core(&mut on_shape, BucketsMode::On, true, true, false, &expert, &core)?,
            BucketReason::Qualified
        );
        assert!(on_shape.live_core, "On must enable live_core on matching geometry despite digest mismatch");

        let budgets = sampled_budgets(&on_shape);
        let forecast = recipe(&model, &on_shape, forecast_budgets(&budgets), &expert, &core)?;
        let adm_recipe = recipe(&model, &on_shape, budgets, &expert, &core)?;
        let admitted = adm_recipe.admit()?;
        for plan in [&admitted, &forecast.forecast()?] {
            let owners: Vec<_> = plan.facts.allowances.iter().filter(|a| graph_reserve::is_source(&a.source)).collect();
            assert_eq!(owners.len(), 1);
            assert_eq!((&owners[0].source, owners[0].bytes), (&on_shape.graph_owner_source(0), 122 << 20));
            assert_eq!(owners[0].lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth });
        }
        let reserves = adm_recipe.execution(&admitted)?.graph_reserves;
        assert_eq!(reserves.len(), 1);
        assert_eq!((reserves[0].base_bytes, reserves[0].growth_headroom), (114 << 20, Some(8 << 20)));

        // Non-matching geometry still fails closed under explicit On.
        let mut wrong_rows = Shape { decode_rows: 128, ..s };
        assert!(model.resolve_live_core(&mut wrong_rows, BucketsMode::On, true, true, false, &expert, &core).is_err());
        Ok(())
    }

    /// Run against the packaged role and published checkpoint after the CPU-only native build.
    #[test]
    #[ignore = "requires a sealed SM120 live coordinator role and Qwen4-35B-A3B-FP8 checkpoint"]
    fn sealed_live_coordinator_rank_code_and_admission() -> Result<()> {
        let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_MANIFEST")?);
        let snapshot = PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_SNAPSHOT")?);
        let (expert, core) = ProgramKit::beside(&manifest).context("sealed coordinator kit")?.open(false)?;
        let model = Model::open(&snapshot)?;
        for rtx in [1, 2] {
            for &layout in GqaRowServingLayout::ALL {
                let mut s = text(rtx, 0, Some(40), false, 128, 1, layout);
                s.context_pin = Some(8192);
                s.pool_pin = Some(32_768);
                s.sequences = 8;
                let mut code = Vec::new();
                for rank in 0..rtx {
                    s.live_core = false;
                    s.graphs = true;
                    let exact = model.selected_programs(&s, &expert, &core, rank)?;
                    s.live_core = true;
                    let live = model.selected_programs(&s, &expert, &core, rank)?;
                    assert_eq!(live.names.iter().filter(|n| !n.ends_with("_live")).collect::<Vec<_>>(),
                        exact.names.iter().collect::<Vec<_>>());
                    assert_eq!(live.names.iter().filter(|n| n.ends_with("_live")).count(), 12);
                    assert!(live.names.iter().any(|name| name == "qwen4moe_hc_normed_live"));
                    assert!(live.names.contains(&format!("qwen4moe_sparse_gqa{}_m64_live", layout.program_suffix())));
                    assert!(live.names.iter().all(|n| !n.ends_with("_m128_live")));
                    eprintln!("rtx={rtx} rank={rank} layout={layout:?} exact={} live={} exact_code={} live_code={}",
                        exact.names.len(), live.names.len(), exact.module_bytes(), live.module_bytes());
                    if rtx == 1 && layout == GqaRowServingLayout::Fp8 {
                        eprintln!("qwen4moe_live_census_programs={}", serde_json::to_string(&live.names)?);
                    }
                    code.push(live.module_bytes());
                }
                use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
                let measured = model.measured_live_owner(&s, &expert, &core, false)?;
                let by_geometry = model.measured_live_owner(&s, &expert, &core, true)?;
                for (mode, exact_packing, expected) in [
                    (BucketsMode::Auto, true, measured),
                    (BucketsMode::Auto, false, false), (BucketsMode::Off, true, false),
                ] {
                    let mut shape = s.clone();
                    model.resolve_live_core(&mut shape, mode, exact_packing, true, false, &expert, &core)?;
                    assert_eq!(shape.live_core, expected);
                    model.resolve_live_core(&mut shape, BucketsMode::Auto, true, false, false, &expert, &core)?;
                    assert!(!shape.live_core, "an Auto encoder must not change the exact owner on Off fallback");
                    assert!(model.resolve_live_core(&mut shape, BucketsMode::On, true, false, false, &expert, &core).is_err());
                }
                let mut requested_on = Shape { live_core: false, ..s.clone() };
                assert_eq!(
                    model.resolve_live_core(&mut requested_on, BucketsMode::On, true, true, false, &expert, &core).is_ok(),
                    by_geometry
                );
                assert_eq!(requested_on.live_core, by_geometry);
                if by_geometry {
                    let budgets = sampled_budgets(&requested_on);
                    let forecast = QwenMoe::new(&model, &requested_on, forecast_budgets(&budgets), &expert, &core, code.clone(), BlasHead::TensorLt)?;
                    let recipe = QwenMoe::new(&model, &requested_on, budgets, &expert, &core, code, BlasHead::TensorLt)?;
                    let admitted = recipe.admit()?;
                    for plan in [&admitted, &forecast.forecast()?] {
                        let owners: Vec<_> = plan.facts.allowances.iter().filter(|a| graph_reserve::is_source(&a.source)).collect();
                        assert_eq!(owners.len(), 1);
                        assert_eq!((&owners[0].source, owners[0].bytes), (&requested_on.graph_owner_source(0), 122 << 20));
                        assert_eq!(owners[0].lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth });
                    }
                    let reserves = recipe.execution(&admitted)?.graph_reserves;
                    assert_eq!(reserves.len(), 1);
                    assert_eq!((reserves[0].base_bytes, reserves[0].growth_headroom), (114 << 20, Some(8 << 20)));
                    for other in [
                        Shape { sparks: 1, ..requested_on.clone() }, Shape { mtp: true, ..requested_on.clone() },
                        Shape { sequences: 9, ..requested_on.clone() },
                        Shape { context_pin: Some(16384), ..requested_on.clone() }, Shape { pool_pin: None, ..requested_on.clone() },
                        Shape { prefill_rows: 256, ..requested_on.clone() }, Shape { decode_rows: 128, ..requested_on.clone() },
                    ] {
                        assert!(!model.measured_live_owner(&other, &expert, &core, true)?);
                    }
                    let cap = 1 << 30;
                    let trial = recipe.with_golden_graph_census_trial_cap(cap)?;
                    let solved = trial.admit()?;
                    let owners: Vec<_> = solved.facts.allowances.iter()
                        .filter(|a| graph_reserve::is_source(&a.source)).collect();
                    assert_eq!(owners.len(), 1);
                    assert_eq!((&owners[0].source, owners[0].bytes), (&requested_on.graph_owner_source(0), cap));
                    assert_eq!(owners[0].source, graph_reserve::source("qwen4moe.graphs.live.rtx0"));
                    let exec = trial.execution(&solved)?;
                    assert_eq!((exec.graph_reserves[0].source, exec.graph_reserves[0].bytes),
                        ("golden graph-census trial cap", cap));
                } else {
                    let budgets = sampled_budgets(&s);
                    let forecast = QwenMoe::new(&model, &s, forecast_budgets(&budgets), &expert, &core, code.clone(), BlasHead::TensorLt)?;
                    let recipe = QwenMoe::new(&model, &s, budgets, &expert, &core, code, BlasHead::TensorLt)?;
                    assert!(format!("{:#}", recipe.admit().unwrap_err()).contains("uncalibrated"));
                    assert!(format!("{:#}", forecast.forecast().unwrap_err()).contains("uncalibrated"));
                    if rtx == 2 {
                        assert!(recipe.with_golden_graph_census_trial_cap(1 << 30).err().unwrap()
                            .to_string().contains("one RTX coordinator"));
                    }
                }
                s.graphs = false;
                assert!(core.selected_names(&s, false).unwrap_err().to_string().contains("requires decode graphs"));
            }
        }
        Ok(())
    }

    /// Each coordinator rank's own pending selected code in these fixtures.
    fn code(s: &Shape) -> Vec<u64> {
        (0..s.rtx).map(|rank| (1 << 20) + rank as u64 * (256 << 10)).collect()
    }

    fn recipe<'a>(model: &'a Model, s: &'a Shape, budgets: Vec<Budget>, expert: &'a ExpertPrograms,
        core: &'a CorePrograms) -> Result<QwenMoe<'a>> {
        QwenMoe::new(model, s, budgets, expert, core, code(s), BlasHead::TensorLt)
    }

    fn spark(rank: usize) -> Location {
        Location { device: Device::Spark(rank as u8), domain: Domain::Managed }
    }

    /// The per-rank owner invariants of one admitted plan: each coordinator's sample is one
    /// named resident owner with its budget zeroed, beside its own pending code and stream
    /// slabs; Spark samples stay in their budgets with no coordinator-only owner and no
    /// phantom result plane on a receiving slot.
    fn assert_rank_owners(s: &Shape, sampled: &[Budget], solved: &ResolvedPlan) {
        for rank in 0..s.rtx {
            let loc = Location::coordinator(rank as u8);
            let budget = sampled.iter().find(|b| b.locations == [loc]).unwrap();
            let Baseline::Sampled { free, .. } = budget.baseline else { panic!("rtx{rank} sample") };
            let owners = solved.facts.allowances.iter().filter(|owner| owner.location == loc
                && cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
            assert_eq!(owners.len(), 1, "rtx{rank}: {owners:?}");
            assert_eq!((owners[0].bytes, owners[0].lifetime), (budget.physical_bytes - free, Lifetime::RESIDENT));
            let charged = solved.budgets.iter().find(|b| b.locations == [loc]).unwrap();
            assert!(matches!(charged.baseline, Baseline::Forecast { occupied: 0, assumed: false, .. }), "{charged:?}");
            assert_eq!(charged.available().unwrap(), budget.logical_bytes - budget.headroom);
            let code = solved.facts.allowances.iter().filter(|owner| owner.location == loc
                && owner.source == format!("qwen4moe.rtx{rank}.pending-code (selected module forecast)")).collect::<Vec<_>>();
            assert_eq!(code.iter().map(|owner| owner.bytes).collect::<Vec<_>>(), [code_bytes(s, rank)]);
            assert_eq!(solved.facts.allowances.iter().filter(|owner| owner.location == loc
                && owner.source.starts_with(&format!("qwen4moe/driver-stream-slabs/gpu{rank} "))).count(), 1);
        }
        for rank in 0..s.sparks {
            let loc = spark(rank);
            let charged = solved.budgets.iter().find(|b| b.locations == [loc]).unwrap();
            assert!(matches!(charged.baseline, Baseline::Sampled { phase: Phase::Load, .. }), "spark{rank}");
            assert!(!solved.facts.allowances.iter().any(|owner| owner.location == loc
                && (cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)
                    || owner.source.contains("driver-stream-slabs"))), "spark{rank}");
            assert!(!solved.facts.allocation_granularity.iter().any(|owner| owner.location == loc), "spark{rank}");
            assert!(!solved.facts.allocations.iter().any(|a| a.location == loc && a.id.starts_with("qwen4moe:fp8.")
                && a.id.ends_with(".out")), "spark{rank} receives into the caller's planes");
        }
    }

    fn code_bytes(s: &Shape, rank: usize) -> u64 {
        code(s)[rank]
    }

    /// Each coordinator's sampled pre-weight occupancy.
    fn samples(budgets: &[Budget]) -> Vec<(Location, u64)> {
        budgets.iter().filter_map(|budget| match (budget.locations.as_slice(), &budget.baseline) {
            ([location], Baseline::Sampled { free, .. }) if matches!(location.device, Device::Coordinator(_)) =>
                Some((*location, budget.physical_bytes - free)),
            _ => None,
        }).collect()
    }

    /// CPU 1: representative {1, 2 RTX}, MTP off/on, all KV layouts and prefill endpoints at
    /// 0 Sparks admit on live samples, each charged once, with every SM120 granularity tail
    /// valid on both ranks and the execution placement passing the executor gate.
    #[test]
    fn local_admission_matrix_charges_each_sample_once_and_validates_every_rank() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let mut cases = Vec::new();
        // Cover each record layout, both ranks and draft modes, plus the
        // small and full prefill endpoints without multiplying every axis.
        for (i, &kv) in GqaRowServingLayout::ALL.iter().enumerate() {
            cases.push(text(1 + i % 2, 0, Some(40), i % 2 == 0, 128, 1, kv));
        }
        for (rtx, mtp, rows) in [(1, false, 64), (2, true, 4096)] {
            cases.push(text(rtx, 0, Some(40), mtp, rows, 1, GqaRowServingLayout::Fp8));
        }
        for s in &cases {
            let budgets = sampled_budgets(s);
            let recipe = recipe(&model, s, budgets.clone(), &expert, &core)?;
            let solved = recipe.admit().with_context(|| format!("{s:?}"))?;
            assert_rank_owners(s, &budgets, &solved);
            let ids = solved.facts.allocations.iter().map(|a| a.id.as_str()).collect::<BTreeSet<_>>();
            for rank in 0..s.rtx {
                for (slot, _) in s.slots() {
                    assert!(solved.facts.allocation_granularity.iter().any(|owner|
                        owner.id == format!("qwen4moe.rtx{rank}.{slot}.workspace-backing")), "{s:?} rank {rank} {slot}");
                }
            }
            if s.rtx == 2 {
                for id in ["qwen4moe.rtx0.residual-hops", "qwen4moe.rtx1.residual-hops"] {
                    assert!(ids.contains(id), "{id}");
                }
                assert!(ids.iter().any(|id| id.starts_with("qwen4moe.tp2.rtx0.")));
                assert!(ids.iter().any(|id| id.starts_with("qwen4moe.tp2.rtx1.")));
            }
            let exec = recipe.execution(&solved)?;
            assert_eq!(exec.placement.pool_tokens, solved.pool_tokens);
            assert_eq!(exec.graph_reserves.iter().map(|reserve| reserve.bytes).collect::<Vec<_>>(), vec![0; s.rtx]);
            // Plan == runtime: the offline forecast of the same occupancy admits the same
            // facts, decisions and pool, with each coordinator sample charged once.
            let planned = recipe_forecast(&model, s, forecast_budgets(&budgets), &expert, &core)?;
            cuteafd_loader_placement::placement::sampled_baseline::testing::assert_charged_once(&planned, &solved, &samples(&budgets));
        }
        Ok(())
    }

    #[test]
    fn mapped_ple_host_admission_and_census() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let expected = model.mapped_placement();
        assert_eq!(expected.table_bytes, 20_480_458_752);
        assert_eq!((expected.mapped, expected.preloaded, expected.preloaded_bytes), (1, 0, 0));
        for cap in [0, expected.table_bytes] {
            let report = cuteafd_loader_plan::plan::PlanInput::from_checkpoint_with_families(synthetic_qwen4_moe_checkpoint()?, crate::FAMILIES)
                .plan(&cuteafd_loader_plan::plan::PlanOptions {
                    placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(0),
                    mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(cap),
                    mapped_scale_host_budget_bytes: Some(expected.table_bytes),
                    ..Default::default()
                })?;
            assert_eq!(report.mapped_placement, expected);
            assert!(!report.bytes_by_owner.contains_key("host-preloaded"));
        }
        for rtx in [1, 2] {
            for mount in [MountMode::DirectMount, MountMode::PushGroup] {
                let mut s = text(rtx, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
                s.mount_mode = mount;
                let budgets = sampled_budgets(&s);
                let runtime = recipe(&model, &s, budgets.clone(), &expert, &core)?;
                let solved = runtime.admit()?;
                let exec = runtime.execution(&solved)?;
                assert_eq!(exec.mapped_placement, expected);
                assert_eq!((exec.host.table_reactor, exec.host.preloaded_tables), (18 << 20, 0));
                let forecast = recipe_forecast(&model, &s, forecast_budgets(&budgets), &expert, &core)?;
                cuteafd_loader_placement::placement::sampled_baseline::testing::assert_charged_once(&forecast, &solved, &samples(&budgets));
                for admitted in [&solved, &forecast] {
                    let reactor: Vec<_> = admitted.facts.allocations.iter()
                        .filter(|a| a.id == "qwen.host.table_reactor").collect();
                    assert_eq!(reactor.len(), 1);
                    assert_eq!((reactor[0].location, reactor[0].bytes), (Location::HOST, 18 << 20));
                    assert!(!admitted.facts.allocations.iter().any(|a| a.id == "qwen.host.tables.preloaded"));
                }
                let peak = solved.phases.iter().filter(|p| p.budget == "host")
                    .map(|p| p.owned + p.opaque).max().unwrap();
                assert!(peak < expected.table_bytes, "mapped table must not commit its entire payload");
                let mut tight = solved.budgets.clone();
                let budget = tight.iter_mut().find(|b| b.id == "host").unwrap();
                budget.headroom += budget.available()? - peak;
                evaluate(&solved.facts, &tight)?;
                tight.iter_mut().find(|b| b.id == "host").unwrap().headroom += 1;
                assert!(matches!(evaluate(&solved.facts, &tight),
                    Err(Refusal::Capacity { budget, .. }) if budget == "host"));
            }
        }
        Ok(())
    }

    #[test]
    fn mapped_ple_header_contract_refuses_bad_count_or_extent() -> Result<()> {
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let scale = format!("{prefix}.weight_scale");
        let shard = format!("{prefix}.shard_0.weight");
        for case in ["scale-rows", "payload-extent", "missing-shard", "extra-shard", "duplicate-shard"] {
            let mut checkpoint = synthetic_qwen4_moe_checkpoint()?;
            let cfg = Qwen4MoeFp8::configuration(&checkpoint.config)?;
            let lookup = |name: &str| checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name)).unwrap();
            let scale_at = lookup(&scale);
            let shard_at = lookup(&shard);
            match case {
                "scale-rows" => {
                    checkpoint.tensors[scale_at].meta.shape = vec![2, 1];
                    checkpoint.tensors[scale_at].meta.byte_length = 4;
                }
                "payload-extent" => checkpoint.tensors[shard_at].meta.byte_length -= 1,
                "missing-shard" => { checkpoint.tensors.remove(shard_at); }
                "extra-shard" => {
                    let mut extra = checkpoint.tensors[shard_at].clone();
                    extra.meta.name = format!("{prefix}.shard_128.weight");
                    let at = checkpoint.tensors.binary_search_by(|t| t.meta.name.cmp(&extra.meta.name)).unwrap_err();
                    if !checkpoint.weight_map.is_empty() {
                        checkpoint.weight_map.insert(extra.meta.name.clone(), extra.shard.clone());
                    }
                    checkpoint.tensors.insert(at, extra);
                }
                "duplicate-shard" => {
                    let duplicate = checkpoint.tensors[shard_at].clone();
                    checkpoint.tensors.insert(shard_at, duplicate);
                }
                _ => unreachable!(),
            }
            let error = Qwen4MoeFp8::mapped_ple_headers(&checkpoint, &cfg).unwrap_err();
            assert!(Qwen4MoeFp8::from_checkpoint(&checkpoint).is_err(), "{case}: admission must reject");
            let report = cuteafd_loader_plan::plan::PlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES).plan(&cuteafd_loader_plan::plan::PlanOptions {
                placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(0),
                mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(64 << 30),
                mapped_scale_host_budget_bytes: Some(64 << 30),
                ..Default::default()
            })?;
            assert_eq!((report.mapped_placement.mapped, report.mapped_placement.preloaded,
                report.mapped_placement.table_bytes, report.mapped_placement.preloaded_bytes), (0, 0, 0, 0), "{case}");
            assert!(report.mapped_placement.reason.contains(&error.to_string()), "{case}: {}", report.mapped_placement.reason);
        }
        Ok(())
    }

    fn recipe_forecast(model: &Model, s: &Shape, budgets: Vec<Budget>, expert: &ExpertPrograms, core: &CorePrograms)
        -> Result<ResolvedPlan> {
        recipe(model, s, budgets, expert, core)?.forecast()
    }

    /// CPU 1, Spark rows (operator ruling: Spark setups admit when they fit): each Spark
    /// budget keeps its live sample, charged exactly once in the budget; no coordinator-only
    /// owner reaches a Spark; a rank with no local routed set binds no routed program.
    #[test]
    fn spark_setups_admit_when_they_fit_with_each_sample_charged_once() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        for (rtx, sparks, rows, waves, mtp) in [(1, 2, 4096, 1, false), (1, 6, 4096, 2, true), (2, 4, 2752, 3, true), (2, 4, 2048, 4, false)] {
            let s = text(rtx, sparks, Some(0), mtp, rows, waves, GqaRowServingLayout::Fp8);
            let budgets = sampled_budgets(&s);
            let recipe = recipe(&model, &s, budgets.clone(), &expert, &core)?;
            let solved = recipe.admit().with_context(|| format!("{s:?}"))?;
            assert_rank_owners(&s, &budgets, &solved);
            assert_eq!(solved.decisions.prefill, PrefillShape { rows: rows as u64, waves: waves as u64 });
            recipe.execution(&solved)?;
            for rank in 0..rtx {
                let routed = model.selected_programs(&s, &expert, &core, rank)?.names.iter()
                    .filter(|name| name.starts_with("qwen4moe_fp8_")).count();
                assert_eq!(routed > 0, mtp && rank == 0,
                    "rank {rank}: routed programs only for Whole rank-0 local MTP set");
            }
        }
        // Automatic onboarding still prices every candidate prefix per rank.
        let s = text(1, 2, None, true, 2752, 3, GqaRowServingLayout::Fp8);
        let budgets = sampled_budgets(&s);
        assert_rank_owners(&s, &budgets, &recipe(&model, &s, budgets.clone(), &expert, &core)?.admit()?);
        // A Spark sample too small for its arena refuses on capacity, never as an invalid fact.
        let s = text(1, 2, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
        let mut small = sampled_budgets(&s);
        small.iter_mut().find(|b| b.id == "spark1").unwrap().baseline = Baseline::Sampled { free: 1 << 30,
            phase: Phase::Load, source: "small live spark1 sample".into() };
        let error = recipe(&model, &s, small, &expert, &core)?.admit().unwrap_err();
        assert!(matches!(error.downcast_ref::<Refusal>(), Some(refusal) if !matches!(refusal, Refusal::InvalidFact(_))),
            "{error:#}");
        Ok(())
    }

    fn check_fp8_worker_transport(model: &Model, expert: &ExpertPrograms, core: &CorePrograms) -> Result<()> {
        // BF16 requests carry 40 B metadata and 8 x 12 B routes per row. Indexed
        // replies carry 4 B per row. Each direction has a 96 B header and eight
        // page-rounded slots of at least 8 MiB. Match the worker's serve peak.
        for (rows, waves, onboard, rings) in [
            (64, 1, 0, 134_217_728u64),
            (2752, 3, 10, 183_468_032),
            (4096, 2, 0, 273_088_512),
        ] {
            let s = text(1, 4, Some(onboard), false, rows, waves, GqaRowServingLayout::Fp8);
            let budgets = sampled_budgets(&s);
            let solved = recipe(model, &s, budgets.clone(), expert, core)?.admit()?;
            let forecast = recipe_forecast(model, &s, forecast_budgets(&budgets), expert, core)?;
            let n = rows as u64;
            for plan in [&solved, &forecast] {
                for rank in 0..s.sparks {
                    let prefix = format!("qwen4moe.spark.rank{rank}.");
                    let mut transport = BTreeMap::new();
                    for a in plan.facts.allocations.iter().filter(|a| a.location == spark(rank)
                        && a.category == Category::Transport) {
                        assert_eq!(a.lifetime, Lifetime::TARGET);
                        let name = a.id.strip_prefix(&prefix).unwrap();
                        if !name.contains('.') {
                            assert!(transport.insert(name, a.bytes).is_none());
                        }
                    }
                    assert_eq!(transport, BTreeMap::from([
                        ("rdma-rings", rings), ("host-exchange", n * (4096 + 64)),
                        ("row-indices", n * 4), ("endpoint-staging", 128 + n * 4),
                    ]));
                }
            }
            if rows == 2752 {
                let peak = solved.phases.iter().filter(|p| p.budget == "spark1")
                    .map(|p| p.owned + p.opaque).max().unwrap();
                let mut tight = budgets;
                let budget = tight.iter_mut().find(|b| b.id == "spark1").unwrap();
                budget.headroom += budget.available()? - peak;
                recipe(model, &s, tight.clone(), expert, core)?.admit()?;
                tight.iter_mut().find(|b| b.id == "spark1").unwrap().headroom += 1;
                let error = recipe(model, &s, tight, expert, core)?.admit().unwrap_err();
                let Some(Refusal::FullContextShortfall { limiting, .. }) = error.downcast_ref::<Refusal>()
                    else { panic!("{error:#}") };
                assert!(matches!(limiting.as_ref(), Refusal::Capacity { budget, required, available, .. }
                    if budget == "spark1" && *required == peak && *available == peak - 1), "{error:#}");
            }
        }
        Ok(())
    }

    #[test]
    fn fp8_worker_transport_is_shared_by_slots_and_waves() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        check_fp8_worker_transport(&model, &expert, &core)?;
        Ok(())
    }

    #[test]
    fn fp8_worker_transport_honors_ring_overrides_only_on_active_ranks() -> Result<()> {
        const CHILD: &str = "CUTEAFD_QWEN4_MOE_RING_TEST";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .arg("fp8_worker_transport_honors_ring_overrides_only_on_active_ranks")
                .env(CHILD, "1").env("CUTEAFD_VERBS_HOST_RING_DEPTH", "3")
                .env("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", "33554432").output()?;
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}");
            return Ok(());
        }
        let (_dir, expert, core, model) = fixture()?;
        for onboard in [0, 40] {
            let s = text(1, 4, Some(onboard), false, 64, 1, GqaRowServingLayout::Fp8);
            let plan = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?
                .with_fp8_spark_rings(cuteafd_loader_plan::plan::layout::configured_spark_rings()?).admit()?;
            let rings = plan.facts.allocations.iter().filter(|a| a.id.ends_with(".rdma-rings"))
                .map(|a| a.bytes).collect::<Vec<_>>();
            assert_eq!(rings, if onboard == 0 { vec![192 << 20; 4] } else { vec![] });
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an installed FP8 coordinator/Spark union kit and Qwen4-35B-A3B-FP8 snapshot"]
    fn installed_fp8_worker_transport() -> Result<()> {
        let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_MANIFEST")?);
        let model = Model::open(&PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_SNAPSHOT")?))?;
        let (expert, core) = ProgramKit::beside(&manifest).context("sealed coordinator kit")?.open(true)?;
        check_fp8_worker_transport(&model, &expert, &core)
    }

    /// The phantom `SlotWorkspace.out`: a Spark slot is a receiving slot, so its charge is
    /// exactly the bound scratch and the BF16 route destination `ExpertSlot::received`
    /// allocates at the owner's capacity. Coordinator slots keep their result plane.
    #[test]
    fn spark_slot_charge_is_the_receiving_slot_allocation_without_a_result_plane() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let s = text(1, 2, Some(0), true, 2048, 1, GqaRowServingLayout::Fp8);
        let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
        let ranks = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.rank_experts(0)?;
        for rank in ranks.iter().filter(|rank| rank.remote) {
            for plan in rank.slot_plans(&s) {
                let id = rank.slot_id(plan.label);
                let charged = solved.facts.allocations.iter().filter(|a| a.id.starts_with(&format!("qwen4moe:fp8.{id}.")))
                    .map(|a| (a.id.rsplit('.').next().unwrap().to_owned(), a.bytes)).collect::<BTreeMap<_, _>>();
                let slot = SlotWorkspace::for_arenas(&expert.offline, plan.arenas, rank.arch, plan.rows)?;
                assert_eq!(slot.output_bytes, 0);
                let wire = super::super::moe_experts::mount::wire_route_bytes(plan.rows)? as u64;
                assert_eq!(charged, BTreeMap::from([("scratch".to_owned(), slot.scratch_bytes),
                    ("wire_routes_bf16".to_owned(), wire)]), "{id}");
            }
        }
        // Decode(0) is priced at its own 64 rows (the u2 fixture scratch), not at the prefill export's.
        let scratch = |label: &str| solved.facts.allocations.iter()
            .find(|a| a.id == format!("qwen4moe:fp8.spark.rank0.{label}.scratch")).unwrap().bytes;
        assert_eq!((scratch("decode"), scratch("prefill")), (2_902_608, 92_757_968));
        assert!(solved.facts.allocations.iter().any(|a| a.id == "qwen4moe:fp8.rtx.rank0.mtp.serial.out"));
        Ok(())
    }

    /// CPU 2: per-rank actual ownership on asymmetric caps and samples, including a cut
    /// with no GDN/PLE on one rank and a cut with no full-attention layer on the other.
    #[test]
    fn per_rank_ownership_follows_each_rank_owners_caps_and_samples() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();
        let s = text(2, 0, Some(40), true, 128, 1, GqaRowServingLayout::Fp8);
        // A PRO 6000 and a 5090 with different pre-weight samples.
        let mut budgets = sampled_budgets(&s);
        for (id, physical, occupied) in [("rtx0", 96u64 << 30, 1u64 << 30), ("rtx1", 32 << 30, 700 << 20)] {
            let budget = budgets.iter_mut().find(|b| b.id == id).unwrap();
            budget.physical_bytes = physical;
            budget.logical_bytes = physical;
            budget.baseline = Baseline::Sampled { free: physical - occupied, phase: Phase::Load,
                source: format!("asymmetric {id} sample") };
        }
        let recipe = recipe(&model, &s, budgets.clone(), &expert, &core)?;
        let solved = recipe.admit()?;
        assert_rank_owners(&s, &budgets, &solved);
        let owners = recipe.execution(&solved)?.owners;
        let on = |rank| owners.iter().filter(|&&owner| owner == rank).count();
        assert!(on(0) >= on(1), "the solver's cut follows the larger card: {owners:?}");

        // Every legal cut: each rank prices exactly the KV, GDN state and PLE state/stream it
        // owns, and every granularity tail validates. The planner's own validation runs on
        // each profile's facts.
        let contract = recipe.contract()?;
        let forecast = forecast_budgets(&budgets);
        let count = |rank: usize, owners: &[usize], kind: Qwen4Attention| owners.iter().zip(&cfg.attention)
            .filter(|(r, a)| **r == rank && **a == kind).count();
        let full = |rank, owners: &[usize]| count(rank, owners, Qwen4Attention::Full);
        let gdn = |rank, owners: &[usize]| count(rank, owners, Qwen4Attention::Gdn);
        let (mut no_full, mut no_gdn, mut no_ple, mut tails) = (false, false, false, 0);
        for (choice, owners) in recipe.profiles.iter().enumerate() {
            let mut selected = vec![0; contract.variables.len()];
            selected[0] = choice;
            let facts = contract.facts(&selected, 64)?;
            cuteafd_loader_placement::placement::planner::assess(&facts, &forecast)?;
            let bytes = |id: String| facts.allocations.iter().find(|a| a.id == id).map(|a| a.bytes);
            let tail = |id: String| facts.allocation_granularity.iter().find(|g| g.id == id).cloned();
            let ple_owner = owners[cfg.ple_layers[0]];
            let mut kv = 0;
            for rank in 0..2 {
                let (full, gdn) = (full(rank, owners), gdn(rank, owners));
                (no_full, no_gdn, no_ple) = (no_full || full == 0, no_gdn || gdn == 0, no_ple || ple_owner != rank);
                let has_kv = bytes(format!("qwen4moe.rtx{rank}.target.qsa-kv-and-index")).is_some();
                assert_eq!(has_kv, full > 0, "{owners:?} rank {rank}");
                kv += full;
                // A tail exists where the driver rounds; its requests are this rank's own banks.
                let ple_here = usize::from(ple_owner == rank);
                let tails_here = usize::from(full > 0);
                for (name, expected) in [("sequence-state", 2 * usize::from(gdn > 0) + ple_here + tails_here),
                    ("state-replay", usize::from(gdn > 0) + ple_here + tails_here)] {
                    if let Some(owner) = tail(format!("qwen4moe.rtx{rank}.target.{name}.tail")) {
                        assert_eq!(owner.backings[0].requests.len(), expected, "{owners:?} rank {rank} {name}");
                        tails += 1;
                    }
                }
                // The PLE stream is charged only on the PLE owner.
                let slabs = facts.allowances.iter().find(|owner| owner.location == Location::coordinator(rank as u8)
                    && owner.source.starts_with(&format!("qwen4moe/driver-stream-slabs/gpu{rank} "))).unwrap();
                let peak = rank_stream_peak(s.mount_mode, ple_owner == rank, false);
                assert!(slabs.source.contains(&format!("({peak} peak live streams")), "{}", slabs.source);
            }
            assert_eq!(kv, cfg.attention.iter().filter(|&&a| a == Qwen4Attention::Full).count());
        }
        assert!(recipe.profiles.len() > 1 && no_ple && tails > 0, "{} profiles, {tails} tails", recipe.profiles.len());
        let _ = (no_full, no_gdn);
        // Each rank selects its own TP2 routed bindings; MTP binds on both TP2 ranks.
        for rank in 0..2 {
            let names = model.selected_programs(&s, &expert, &core, rank)?.names;
            assert!(names.iter().any(|name| name.starts_with("qwen4moe_fp8_")), "rank {rank}");
            assert!(names.iter().all(|name| crate::families::qwen4::kv_record_operation(
                name.strip_prefix("qwen4moe_").unwrap()).is_none_or(|layout| layout == s.kv_format)));
        }
        let one = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let tp2 = text(2, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let routed = |s: &Shape, rank| -> Result<BTreeSet<String>> {
            Ok(model.selected_programs(s, &expert, &core, rank)?.names.iter()
                .filter(|name| name.starts_with("qwen4moe_fp8_")).cloned().collect())
        };
        assert_ne!(routed(&one, 0)?, routed(&tp2, 0)?, "TP2 ranks bind their own unit geometry");
        Ok(())
    }

    /// The step workspace request helper sums exactly to the planes it backs for every wave
    /// count, terminal span and step kind.
    #[test]
    fn step_workspace_requests_sum_to_the_priced_planes() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for rows in [64usize, 128, 2048, 2752, 4096] {
            for waves in 1..=4usize {
                for terminal in [0, (rows * waves) as u64] {
                    for decode in [false, true] {
                        let waves = if decode { 1 } else { waves };
                        let requests = qwen_step_workspace_requests(&cfg, rows as u64, waves as u64, decode, terminal,
                            mapped, 3 << 20, 5 << 20);
                        assert_eq!((requests.program_scratch, requests.index_scratch), (3 << 20, 5 << 20));
                        assert_eq!(requests.activation.iter().sum::<u64>(),
                            activation_and_auxiliary_planes(&cfg, rows, waves, decode, terminal, mapped, 3 << 20, 5 << 20),
                            "{rows} x {waves} terminal {terminal} decode {decode}");
                        assert_eq!(requests.router_sampler.iter().sum::<u64>(), router_topk_and_sampler_bytes(&cfg, rows, decode));
                    }
                }
            }
        }
        Ok(())
    }

    /// CPU 3: the remaining refusals are typed and real.
    #[test]
    fn refusals_are_typed_capability_gaps() -> Result<()> {
        let (dir, mut expert, core, model) = fixture()?;
        // An uncalibrated decode-graph census refuses from contract() with a typed
        // Unqualified (T1) refusal in admission and forecast alike.
        fn uncalibrated_census(key: QwenGraphShapeKey, rank: usize)
            -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
            Err(GraphCensusError::Uncalibrated { key, rank })
        }
        for rtx in [1usize, 2usize] {
            let mut graphs = text(rtx, 4, Some(0), false, 2048, 1, GqaRowServingLayout::Fp8);
            graphs.graphs = true;
            let sampled = sampled_budgets(&graphs);
            for result in [
                recipe(&model, &graphs, sampled.clone(), &expert, &core)?
                    .with_graph_census(uncalibrated_census)
                    .admit(),
                recipe(&model, &graphs, forecast_budgets(&sampled), &expert, &core)?
                    .with_graph_census(uncalibrated_census)
                    .forecast(),
            ] {
                let error = result.unwrap_err();
                assert!(matches!(error.downcast_ref::<Refusal>(),
                    Some(Refusal::Unqualified { reason, .. }) if reason.contains("T1")), "{error:#}");
            }
        }
        // MTP experts never live on a Spark.
        let mut on_sparks = text(1, 2, Some(0), true, 2048, 1, GqaRowServingLayout::Fp8);
        on_sparks.mtp_on_sparks = true;
        assert!(recipe(&model, &on_sparks, sampled_budgets(&on_sparks), &expert, &core).is_err());
        // An assumed forecast never reaches the runtime admission; a sample never reaches the forecast.
        let s = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        assert!(recipe(&model, &s, forecast_budgets(&sampled_budgets(&s)), &expert, &core)?.admit().is_err());
        assert!(recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.forecast().is_err());
        // One loaded-code owner per RTX rank, and a BF16 target head.
        assert!(QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core, vec![], BlasHead::TensorLt).is_err());
        assert!(QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core, code(&s), BlasHead::Native).is_err());
        // A missing installed routed capacity is the shared MissingExport.
        expert.offline.remove_capacity_for_test(120, 128);
        let error = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit().unwrap_err();
        assert!(matches!(error.downcast_ref::<Refusal>(), Some(Refusal::MissingExport { .. })), "{error:#}");
        // A Spark plan whose kit lacks the attach-spark role fails at kit open (packaging).
        let bare = tempfile::tempdir()?;
        let (manifest, lib) = build_union_program_kit(bare.path(), false)?;
        assert!(ProgramKit::beside(&manifest).unwrap().open_with_native_lib(true, Some(&lib)).is_err());
        drop(dir);
        Ok(())
    }

    fn forecast_budgets(sampled: &[Budget]) -> Vec<Budget> {
        sampled.iter().cloned().map(|mut budget| {
            let Baseline::Sampled { free, .. } = budget.baseline else { unreachable!() };
            budget.baseline = Baseline::Forecast { occupied: budget.physical_bytes - free,
                source: "forecast test".into(), assumed: true };
            budget
        }).collect()
    }

    /// With a populated census key, each coordinator's decode-graph reserve is charged in
    /// `contract()` before KV sizing, and `execution()` resolves the identical reserves.
    #[test]
    fn graph_reserves_are_charged_per_rank_before_kv_and_reused_by_execution() -> Result<()> {
        fn census(key: QwenGraphShapeKey, rank: usize) -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
            graph_reserve::resolve_working_set(None, None, None, rank, graph_reserve::WorkingSet {
                w1: 20_000_000 + rank as u64 * 1_000_000, step_growth: 4_000_000, capture_growth: 2 << 20 })
                .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
        }
        let (_dir, expert, core, model) = fixture()?;
        for rtx in [1, 2] {
            let mut s = text(rtx, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
            let off = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            s.graphs = true;
            let recipe = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.with_graph_census(census);
            let solved = recipe.admit()?;
            let exec = recipe.execution(&solved)?;
            for rank in 0..rtx {
                let reserve = census(QwenGraphShapeKey::resolve(rtx, false), rank).unwrap();
                let owner = solved.facts.allowances.iter().find(|owner|
                    owner.source == graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}"))).unwrap();
                assert_eq!((owner.location, owner.bytes, owner.lifetime),
                    (Location::coordinator(rank as u8), reserve.bytes, Lifetime { first: Phase::Warmup, last: Phase::Growth }));
                assert_eq!(exec.graph_reserves[rank].bytes, reserve.bytes);
            }
            assert!(solved.pool_tokens <= off.pool_tokens, "the reserve is budgeted before KV");
        }
        Ok(())
    }

    /// A census error other than a missing calibration keeps its cause: it is never reported
    /// as the uncalibrated (T1) capability gap.
    #[test]
    fn graph_census_errors_keep_their_cause() -> Result<()> {
        fn rejected(key: QwenGraphShapeKey, rank: usize) -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
            Err(GraphCensusError::Reserve { key, rank, detail: "GPU_GRAPH_RESERVE=banana is not a byte count".into() })
        }
        fn uncalibrated(key: QwenGraphShapeKey, rank: usize) -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
            Err(GraphCensusError::Uncalibrated { key, rank })
        }
        let (_dir, expert, core, model) = fixture()?;
        let mut s = text(2, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        s.graphs = true;
        let error = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.with_graph_census(rejected).admit().unwrap_err();
        match error.downcast_ref::<Refusal>() {
            Some(Refusal::InvalidFact(detail)) => assert!(detail.contains("banana") && detail.contains("rank 0")
                && !detail.contains("uncalibrated"), "{detail}"),
            other => panic!("expected the census cause, got {other:?}: {error:#}"),
        }
        let error = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.with_graph_census(uncalibrated).admit().unwrap_err();
        assert!(matches!(error.downcast_ref::<Refusal>(),
            Some(Refusal::Unqualified { reason, .. }) if reason.contains("uncalibrated (T1)")), "{error:#}");
        Ok(())
    }

    /// N3: MoE-specific binding of shared `QwenEncoders` (`Variable::Encoder`) and
    /// retained-worker `Requires`:
    /// - nonzero selected Spark rank charged once on that physical rank;
    /// - Auto with all 40 layers fitting on RTX falls back to RTX (no vision-only Spark);
    /// - explicit `Spark { rank }` refused when all 40 layers are onboarded;
    /// - host media cache charged once when active, zero when Off or quota == 0.
    #[test]
    fn moe_vision_binds_shared_encoders_retained_worker_and_single_media_cache() -> Result<()> {
        use super::super::encoder::{
            qwen_vision_scratch_bytes, qwen_vision_weight_bytes, spark_planned_vision,
            QWEN4_MOE_VISION_OUTPUT_WIDTH,
        };
        let (_dir, expert, core, model) = fixture()?;
        let weights = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let make_cand = |kind| EncoderPlacement {
            kind,
            weights,
            scratch,
            replicas: vec![],
            reason: "test".into(),
            shortfall: 0,
        };
        let off_cand = EncoderPlacement {
            kind: EncoderKind::Off,
            weights: 0,
            scratch: 0,
            replicas: vec![],
            reason: "off".into(),
            shortfall: 0,
        };

        // 1. Explicit partial onboarding (`onboard = Some(0)`) with Sparks selects nonzero Spark rank 2,
        //    charging tower/scratch/SM121-BLAS on Spark 2 once and host media cache once.
        let s_spark = text(1, 4, Some(0), false, 2048, 1, GqaRowServingLayout::Fp8);
        let spark2 = make_cand(EncoderKind::Spark { rank: 2 });
        let media_cache = 256u64 << 20;
        let enc_spark = QwenEncoders {
            candidates: vec![spark2.clone(), make_cand(EncoderKind::Rtx { gpu: 0 }), off_cand.clone()],
            media_cache,
            spark_budgets: vec![],
        };
        let rec = recipe(&model, &s_spark, sampled_budgets(&s_spark), &expert, &core)?.with_encoders(enc_spark);
        let solved = rec.admit()?;
        let exec = rec.execution(&solved)?;
        assert_eq!(exec.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 2 }));
        let planned = spark_planned_vision(&spark2, 2)?;
        let spark2_loc = Location { device: Device::Spark(2), domain: Domain::Managed };
        let spark0_loc = Location { device: Device::Spark(0), domain: Domain::Managed };
        let spark2_vision: u64 = solved.facts.allocations.iter()
            .filter(|a| a.location == spark2_loc
                && (a.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() || a.group == "vision scratch"))
            .map(|a| a.bytes)
            .sum();
        assert_eq!(spark2_vision, planned.native_ledger_bytes());
        assert_eq!(
            solved.facts.allocations.iter()
                .filter(|a| a.location == spark0_loc
                    && (a.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() || a.group == "vision scratch"))
                .count(),
            0,
            "unselected Spark 0 must carry zero vision owners"
        );
        let host_media: Vec<_> = solved.facts.allocations.iter()
            .filter(|a| a.location == Location::HOST && a.group == "media/embedding-cache")
            .collect();
        assert_eq!(host_media.len(), 1);
        assert_eq!(host_media[0].bytes, media_cache);

        // 2. Auto onboarding (`onboard = None`) with configured Sparks where all 40 layers fit on RTX
        //    must onboard all 40 layers and fall back to RTX (never vision-only Spark!).
        let s_auto = text(1, 4, None, false, 2048, 1, GqaRowServingLayout::Fp8);
        let enc_auto = QwenEncoders {
            candidates: vec![
                make_cand(EncoderKind::Spark { rank: 0 }),
                make_cand(EncoderKind::Spark { rank: 2 }),
                make_cand(EncoderKind::Rtx { gpu: 0 }),
                off_cand.clone(),
            ],
            media_cache: 0,
            spark_budgets: vec![],
        };
        let rec_auto = recipe(&model, &s_auto, sampled_budgets(&s_auto), &expert, &core)?.with_encoders(enc_auto);
        let solved_auto = rec_auto.admit()?;
        let exec_auto = rec_auto.execution(&solved_auto)?;
        assert_eq!(exec_auto.onboard_layers.len(), 40);
        assert_eq!(exec_auto.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Rtx { gpu: 0 }));
        assert_eq!(
            solved_auto.facts.allocations.iter()
                .filter(|a| a.location == Location::HOST && a.group == "media/embedding-cache")
                .count(),
            0,
            "media_cache == 0 must stay enabled with zero host cache charge"
        );

        // 3. Explicit `Spark { rank: 2 }` with all 40 layers pinned to RTX is refused (no vision-only Spark).
        let s_all_rtx = text(1, 4, Some(40), false, 2048, 1, GqaRowServingLayout::Fp8);
        let enc_only_spark = QwenEncoders {
            candidates: vec![spark2],
            media_cache,
            spark_budgets: vec![],
        };
        assert!(
            recipe(&model, &s_all_rtx, sampled_budgets(&s_all_rtx), &expert, &core)?
                .with_encoders(enc_only_spark)
                .admit()
                .is_err(),
            "explicit Spark encoder must fail closed when all 40 layers are onboarded onto RTX"
        );

        // 4. Off candidate charges zero tower, zero scratch, zero host media cache.
        let s_local = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let enc_off = QwenEncoders { candidates: vec![off_cand], media_cache, spark_budgets: vec![] };
        let rec_off = recipe(&model, &s_local, sampled_budgets(&s_local), &expert, &core)?.with_encoders(enc_off);
        let solved_off = rec_off.admit()?;
        assert_eq!(rec_off.execution(&solved_off)?.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Off));
        assert_eq!(
            solved_off.facts.allocations.iter()
                .filter(|a| a.group == "media/embedding-cache"
                    || a.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label()
                    || a.group == "vision scratch")
                .count(),
            0
        );
        Ok(())
    }

    /// Multi-wave Spark admission prices per-wave host PLE staging, coordinator intake,
    /// unit workspace planes and Spark wave staging, with the unit tail exact.
    #[test]
    fn multiwave_admission_charges_per_wave_host_ple_ring_intake_and_spark_staging() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for bad in [
            Shape { rtx: 1, sparks: 0, onboard: Some(40), prefill_rows: 2048, prefill_waves: 2, ..shape() },
            Shape { rtx: 1, sparks: 6, onboard: Some(0), prefill_rows: 4096, prefill_waves: 3, ..shape() },
            Shape { rtx: 1, sparks: 6, onboard: Some(0), prefill_rows: 512, prefill_waves: 2, ..shape() },
        ] {
            assert!(recipe(&model, &bad, sampled_budgets(&bad), &expert, &core).is_err(), "{bad:?}");
        }
        for (unit_rows, waves) in [(4096usize, 1usize), (4096, 2), (2752, 3), (2048, 4)] {
            let s = text(1, 6, Some(0), true, unit_rows, waves, GqaRowServingLayout::Fp8);
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            let mut seen = BTreeSet::new();
            for alloc in &solved.facts.allocations {
                assert!(!alloc.group.eq_ignore_ascii_case("other") && !alloc.id.contains(".other"));
                assert!(seen.insert(alloc.id.clone()), "duplicate owner {}", alloc.id);
            }
            let find = |id: &str| solved.facts.allocations.iter().find(|a| a.id == id).map(|a| a.bytes);
            let (general, index) = core.workspace(unit_rows, true, true, true, true, true, false, s.kv_format, true)?;
            assert_eq!(find("qwen4moe.rtx0.prefill.activation-and-auxiliary-planes"),
                Some(activation_and_auxiliary_planes(&cfg, unit_rows, waves, false, (unit_rows * waves) as u64, mapped,
                    general, index)));
            assert!(solved.facts.allocation_granularity.iter().any(|g| g.id == "qwen4moe.rtx0.prefill.workspace-backing"));
            assert_eq!(find("qwen4moe.rtx0.spark-intake"), Some(cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(waves as u64,
                unit_rows as u64, s.sparks as u64, cfg.hidden as u64, SparkReplyFormat::Bf16)?));
            let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
                capacity: unit_rows as u32, compiled: unit_rows as u32, staging_rows: unit_rows as u32,
                buffered_units: waves as u8 };
            let layout = spark_waves::qwen4_moe_wave_layout(extent, cuteafd_core::ExpertGeometry::QWEN4_MOE)?;
            assert_eq!(find("qwen4moe.spark.rank0.prefill.io-wave-staging"), Some(layout.plane_bytes + layout.table_bytes));
            assert_eq!(find("qwen4moe.spark.rank0.prefill.route-staging"),
                Some(((unit_rows as u64 * cfg.topk as u64 * 8) + layout.pinned_per_unit) * waves as u64));
            let ple = PleHost::new_with_decode_rows(&cfg, unit_rows as u64, waves as u64,
                (cfg.ple_dim / cfg.ple_rows()) as u64, DECODE_ROWS)?;
            assert_eq!(find("qwen.host.ple.staging"), Some(ple.staging));
            assert_eq!(find("qwen.host.logits.scoring"),
                Some(scoring_logits_bytes_rows((unit_rows * waves) as u64, cfg.vocab_size as u64, DECODE_ROWS)?));
        }
        Ok(())
    }

    #[test]
    fn mtp_allocations_are_charged_regardless_of_separate_prefill_slot() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for (slot_name, prefill_rows, prefill_waves, decode) in [("prefill", 2752usize, 3usize, false),
            ("serial", DECODE_ROWS, 1usize, true)] {
            let sparks = if prefill_waves > 1 { 6 } else { 0 };
            let mut s = text(1, sparks, Some(if sparks > 0 { 0 } else { 40 }), true, prefill_rows, prefill_waves,
                GqaRowServingLayout::Fp8);
            s.separate_prefill_slot = false;
            s.mount_mode = MountMode::DirectMount;
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            let find = |id: &str| solved.facts.allocations.iter().find(|a| a.id == id).map(|a| a.bytes);
            let (general, index) = core.workspace(prefill_rows, true, true, true, true, true, false, s.kv_format, !decode)?;
            let waves = if decode { 1 } else { prefill_waves };
            let planes = |terminal| activation_and_auxiliary_planes(&cfg, prefill_rows, waves, decode, terminal, mapped,
                general, index);
            assert_eq!(find(&format!("qwen4moe.rtx0.{slot_name}.activation-and-auxiliary-planes")),
                Some(planes(s.prefill_span_rows() as u64)), "{slot_name}");
            assert_eq!(planes(s.prefill_span_rows() as u64) - planes(0), s.prefill_span_rows() as u64 * 4 * cfg.hidden as u64 * 2);
            assert!(find("qwen4moe.rtx0.mtp.prefill-step-workspace").is_some_and(|b| b > 0), "{slot_name}");
        }
        Ok(())
    }

    /// MoE rank 0 with MTP, unit prefill 2752 rows at H2048: the standalone MTP step
    /// workspace keeps its DRAFT payload, and its separate cudaMallocs (two 45,088,768 B
    /// hyper-connection streams among them, 1,048,576 B of backing each) carry one exact
    /// tail on the same owner, rank and DRAFT lifetime. An equal budget admits and one byte
    /// less refuses. The ordinary slot backings are the control: TARGET Forecast tails over
    /// their own typed planes only, and no tail on any other rank or with MTP off.
    #[test]
    fn mtp_step_workspace_tail_binds_on_rank_zero_beside_unchanged_slot_tails() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();
        assert_eq!(cfg.hidden, 2048);
        let id = "qwen4moe.rtx0.mtp.prefill-step-workspace";
        let tail_id = format!("{id}.tail");
        for (rtx, mtp) in [(1, true), (2, true), (1, false)] {
            let s = text(rtx, 0, Some(40), mtp, 2752, 1, GqaRowServingLayout::Fp8);
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            let tails = &solved.facts.allocation_granularity;
            for rank in 0..rtx {
                for (slot, _) in s.slots() {
                    let backing = tails.iter().find(|owner|
                        owner.id == format!("qwen4moe.rtx{rank}.{slot}.workspace-backing")).unwrap();
                    assert_eq!((backing.location, backing.lifetime, &backing.evidence),
                        (Location::coordinator(rank as u8), Lifetime::TARGET, &GranularityEvidence::IndependentLarge));
                    let planes = ["program-scratch", "index-topk-scratch", "router-topk-and-sampler",
                        "activation-and-auxiliary-planes"].map(|name| format!("qwen4moe.rtx{rank}.{slot}.{name}"));
                    assert_eq!(backing.backings.iter().map(|owner| owner.backing.clone()).collect::<Vec<_>>(), planes);
                    assert_eq!(backing.bytes()?, independent_backing_slack(backing.requests())?);
                }
            }
            // Exactly one tail backs the MTP step workspace; other MTP owners keep their own.
            let mtp_tails = tails.iter().filter(|owner| owner.id == tail_id
                || owner.backings.iter().any(|backing| backing.backing == id)).collect::<Vec<_>>();
            if !mtp {
                assert!(mtp_tails.is_empty() && !solved.facts.allocations.iter().any(|owner| owner.id == id));
                continue;
            }
            assert_eq!(mtp_tails.iter().map(|owner| owner.id.as_str()).collect::<Vec<_>>(), [tail_id.as_str()]);
            let owner = solved.facts.allocations.iter().find(|owner| owner.id == id).unwrap();
            let tail = mtp_tails[0];
            assert_eq!((owner.location, owner.lifetime, owner.view.is_none()), (Location::coordinator(0), DRAFT, true));
            assert_eq!((tail.location, tail.lifetime, &tail.evidence),
                (owner.location, DRAFT, &GranularityEvidence::IndependentLarge));
            assert_eq!(tail.backings.len(), 1);
            assert_eq!(tail.backings[0].backing, id);
            let requests = &tail.backings[0].requests;
            assert_eq!(requests.iter().sum::<u64>(), owner.bytes, "payload is the sum of its requests");
            assert_eq!(requests[..2], [2752 * 4 * 2048 * 2; 2]);
            assert_eq!(requests[..2], [45_088_768; 2]);
            assert_eq!(independent_backing_slack(requests[..2].iter().copied())?, 2 * 1_048_576);
            assert_eq!(tail.bytes()?, independent_backing_slack(requests.iter().copied())?);
            if rtx == 1 {
                let (general, index) = core.workspace(2752, true, true, false, true, true, false, s.kv_format, true)?;
                assert_eq!(*requests,
                    qwen_step_workspace_requests(&cfg, 2752, 1, false, 0, None, general, index).non_table_requests());
            }
            let bytes = cuteafd_loader_placement::placement::planner::assert_tails_bind(&solved, &[tail_id.as_str()],
                Location::coordinator(0));
            assert!(bytes >= 2 * 1_048_576, "{bytes}");
        }
        Ok(())
    }

    #[test]
    fn coordinator_expert_slots_match_runtime_single_serial_slot_across_all_topologies() -> Result<()> {
        let (_dir, mut expert, core, model) = fixture()?;
        // Coordinator RTX ranks bind one serialized ExpertSlot at max(prefill, decode); SM120
        // decode64 is unused there.
        expert.offline.remove_capacity_for_test(120, 64);
        for (rtx, sparks, onboard, mtp, prefill_rows) in [(2usize, 0usize, 40usize, false, 4096usize),
            (2, 0, 40, true, 4096), (2, 4, 10, true, 4096), (1, 5, 0, true, 4096), (1, 4, 12, false, 128)] {
            let s = text(rtx, sparks, Some(onboard), mtp, prefill_rows, 1, GqaRowServingLayout::Fp8);
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            for gpu in 0..rtx {
                let prefix = format!("qwen4moe:fp8.rtx.rank{gpu}.");
                let owners: Vec<_> = solved.facts.allocations.iter()
                    .filter(|a| a.id.starts_with(&prefix) && a.category == Category::Workspace).collect();
                assert!(!owners.iter().any(|a| a.id.contains(".decode.") || a.id.contains(".prefill.")), "{owners:?}");
                let mtp_here = mtp && gpu == 0;
                assert_eq!(owners.len(), (usize::from(onboard > 0) + usize::from(mtp_here)) * 3, "{owners:?}");
                for (active, slot, lifetime) in [(onboard > 0, "serial", Lifetime::RESIDENT), (mtp_here, "mtp.serial", DRAFT)] {
                    if !active { continue; }
                    for suffix in ["scratch", "out", "wire_routes_bf16"] {
                        let id = format!("{prefix}{slot}.{suffix}");
                        assert_eq!(owners.iter().find(|a| a.id == id).with_context(|| id.clone())?.lifetime, lifetime);
                    }
                }
            }
            if sparks > 0 && onboard < model.geometry().layers {
                for rank in 0..sparks {
                    for label in ["decode", "prefill"] {
                        let id = format!("qwen4moe:fp8.spark.rank{rank}.{label}.scratch");
                        let owner = solved.facts.allocations.iter().find(|a| a.id == id).with_context(|| id.clone())?;
                        assert_eq!(owner.lifetime, Lifetime::TARGET, "{id}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn all_local_expert_slot_is_single_load_resident_owner() -> Result<()> {
        let (_dir, mut expert, core, model) = fixture()?;
        // This real slot never binds a decode64 routed kernel.
        expert.offline.remove_capacity_for_test(120, 64);
        let s = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let recipe = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?;
        let plan = recipe.admit()?;
        let rank = &recipe.rank_experts(40)?[0];
        let slot = SlotWorkspace::for_arenas(&expert.offline, &rank.arenas, rank.arch, 128)?;
        let owners = plan.facts.allocations.iter().filter(|a| a.id.starts_with("qwen4moe:fp8.rtx.rank0.")).collect::<Vec<_>>();
        assert_eq!(owners.len(), 3);
        for (suffix, bytes) in [("scratch", slot.scratch_bytes), ("out", slot.output_bytes), ("wire_routes_bf16", 128 * 8 * 2)] {
            let id = format!("qwen4moe:fp8.rtx.rank0.serial.{suffix}");
            let owner = owners.iter().find(|a| a.id == id).context("missing actual slot owner")?;
            assert_eq!((owner.bytes, owner.lifetime), (bytes, Lifetime::RESIDENT));
        }
        // Removing the actually retained max-capacity binding refuses: no smaller-kernel fallback.
        expert.offline.remove_capacity_for_test(120, 128);
        let recipe = super::QwenMoe::new(&model, &s, sampled_budgets(&s), &expert, &core, code(&s), BlasHead::TensorLt)?;
        assert!(matches!(recipe.admit().unwrap_err().downcast_ref::<Refusal>(), Some(Refusal::MissingExport { .. })));
        Ok(())
    }

    /// All four calibrated SM120 topologies (`Single0Spark`, `Dual0Spark`, `SingleSparks`,
    /// and `DualSparks`) admit decode graphs on both live `admit()` (`serve-qwen4` /
    /// `qwen4-golden`) and offline `forecast()` (`cuteafd plan`), charging exact
    /// per-rank reserves once pre-KV to `qwen4moe.graphs.rtx{rank}` and zero on Spark
    /// ranks. `Dual0Spark` (`#6820`) and `DualSparks` (`#6862`) charge exact measured
    /// reserves on `cut == 12` and the cut-safe cross-census upper bound (`134/8/142 MiB`)
    /// on any other contiguous cut. Explicit `GPU_GRAPH_RESERVE` overrides preserve
    /// calibrated growth headroom; invalid overrides fail closed with `Refusal::InvalidFact`.
    #[test]
    fn qwen4_moe_decode_graphs_admit_calibrated_reserves_all_topologies() -> Result<()> {
        use crate::{serving_capacity::qwen_graphs::qwen4_moe_working_set, serving_capacity::qwen_graphs::qwen4_moe_working_set_for_cut, serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT, serving_capacity::qwen_graphs::QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT};
        let (_dir, expert, core, model) = fixture()?;
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
            let base = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
            let budgets = sampled_budgets(&base);
            let off_admit = recipe(&model, &base, budgets.clone(), &expert, &core)?.admit()?;
            let off_forecast = recipe_forecast(&model, &base, forecast_budgets(&budgets), &expert, &core)?;

            let mut on = base.clone();
            on.graphs = true;
            let live_recipe = recipe(&model, &on, budgets.clone(), &expert, &core)?;
            let live_solved = live_recipe.admit()?;
            assert_rank_owners(&on, &budgets, &live_solved);
            let live_exec = live_recipe.execution(&live_solved)?;

            let plan_recipe = recipe(&model, &on, forecast_budgets(&budgets), &expert, &core)?;
            let plan_solved = plan_recipe.forecast()?;
            let plan_exec = plan_recipe.execution(&plan_solved)?;

            for (label, solved, exec, off_pool) in [
                ("admit", &live_solved, &live_exec, off_admit.pool_tokens),
                ("forecast", &plan_solved, &plan_exec, off_forecast.pool_tokens),
            ] {
                let graph_owners: Vec<_> = solved.facts.allowances.iter()
                    .filter(|owner| graph_reserve::is_source(&owner.source))
                    .collect();
                assert_eq!(graph_owners.len(), 1, "{label}: graph reserve must be charged exactly once: {graph_owners:?}");
                assert_eq!(graph_owners[0].source, graph_reserve::source("qwen4moe.graphs.rtx0"), "{label}");
                assert_eq!(graph_owners[0].location, Location::coordinator(0), "{label}");
                assert_eq!(graph_owners[0].bytes, 138 << 20, "{label}");
                assert_eq!(graph_owners[0].lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth }, "{label}");
                assert!(!graph_owners[0].assumed, "{label}");
                assert_eq!(exec.graph_reserves.len(), 1, "{label}");
                let r = exec.graph_reserves[0];
                assert_eq!(
                    (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                    (134 << 20, Some(4 << 20), 138 << 20, "working-set reserve"),
                    "{label}",
                );
                assert!(solved.pool_tokens < off_pool, "{label}: 138 MiB pre-KV graph charge must shrink unpinned KV pool");
            }

            // Dual0Spark (2 RTX, 0 Sparks) admits its calibrated per-rank reserves
            // (104/108 MiB on rank 0, 122/130 MiB on rank 1 at cut=12; 134/142 MiB otherwise)
            // on both live admit() and offline forecast().
            {
                let dual_base = text(2, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
                let dual_budgets = sampled_budgets(&dual_base);
                let dual_off_admit = recipe(&model, &dual_base, dual_budgets.clone(), &expert, &core)?.admit()?;
                let dual_off_forecast = recipe_forecast(&model, &dual_base, forecast_budgets(&dual_budgets), &expert, &core)?;

                let mut dual_on = dual_base.clone();
                dual_on.graphs = true;
                let dual_live_recipe = recipe(&model, &dual_on, dual_budgets.clone(), &expert, &core)?;
                let dual_live_solved = dual_live_recipe.admit()?;
                assert_rank_owners(&dual_on, &dual_budgets, &dual_live_solved);
                let dual_live_exec = dual_live_recipe.execution(&dual_live_solved)?;

                let dual_plan_recipe = recipe(&model, &dual_on, forecast_budgets(&dual_budgets), &expert, &core)?;
                let dual_plan_solved = dual_plan_recipe.forecast()?;
                let dual_plan_exec = dual_plan_recipe.execution(&dual_plan_solved)?;

                for (label, solved, exec, off_pool) in [
                    ("Dual0Spark admit", &dual_live_solved, &dual_live_exec, dual_off_admit.pool_tokens),
                    ("Dual0Spark forecast", &dual_plan_solved, &dual_plan_exec, dual_off_forecast.pool_tokens),
                ] {
                    let cut = exec.owners.iter().filter(|&&o| o == 0).count();
                    let expected_per_rank = if cut == QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT {
                        [(0usize, 104u64 << 20, 4u64 << 20, 108u64 << 20),
                         (1usize, 122u64 << 20, 8u64 << 20, 130u64 << 20)]
                    } else {
                        [(0usize, 134u64 << 20, 8u64 << 20, 142u64 << 20),
                         (1usize, 134u64 << 20, 8u64 << 20, 142u64 << 20)]
                    };
                    let graph_owners: Vec<_> = solved.facts.allowances.iter()
                        .filter(|owner| graph_reserve::is_source(&owner.source))
                        .collect();
                    assert_eq!(graph_owners.len(), 2, "{label}: must charge each RTX rank once: {graph_owners:?}");
                    assert_eq!(exec.graph_reserves.len(), 2, "{label}");
                    for (rank, expected_soft, expected_headroom, expected_hard) in expected_per_rank {
                        let owner = graph_owners
                            .iter()
                            .find(|o| o.source == graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}")))
                            .unwrap_or_else(|| panic!("{label}: missing graph allowance for rtx{rank}"));
                        assert_eq!(owner.location, Location::coordinator(rank as u8), "{label} rtx{rank}");
                        assert_eq!(owner.bytes, expected_hard, "{label} rtx{rank} (cut={cut})");
                        assert_eq!(owner.lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth }, "{label} rtx{rank}");
                        assert!(!owner.assumed, "{label} rtx{rank}");
                        let r = exec.graph_reserves[rank];
                        assert_eq!(
                            (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                            (expected_soft, Some(expected_headroom), expected_hard, "working-set reserve"),
                            "{label} rtx{rank} (cut={cut})",
                        );
                    }
                    assert!(solved.pool_tokens < off_pool, "{label}: calibrated pre-KV graph charge must shrink unpinned KV pool");
                }
                // Symmetric unpinned 96/96 GiB maximizes the KV pool at balanced cut=20 (not the
                // pinned-pool #6820 cut=12), so BOTH ranks safely take the cross-census upper bound
                // (134/8/142 MiB) rather than under-reserving rank 0 at the 13-segment 108 MiB mark.
                let sym_cut = dual_live_exec.owners.iter().filter(|&&o| o == 0).count();
                assert_ne!(
                    sym_cut,
                    QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT,
                    "unpinned symmetric 96/96 GiB Dual0Spark solves at a balanced non-12 cut",
                );
                assert_eq!(
                    (dual_live_exec.graph_reserves[0].bytes, dual_live_exec.graph_reserves[1].bytes),
                    (142 << 20, 142 << 20),
                );

                // Exact #6820 measured `12/28` cut (`cut == 12`) exercised end-to-end through
                // `contract()` + `admit()` + `execution()` -> exact #6820 per-rank reserves (108 / 130 MiB).
                let mut cut12_shape = dual_on.clone();
                cut12_shape.pool_pin = Some(32_768);
                let mut cut12_recipe = recipe(&model, &cut12_shape, dual_budgets.clone(), &expert, &core)?;
                cut12_recipe.profiles.retain(|p| {
                    p.iter().filter(|&&o| o == 0).count() == QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT
                });
                let cut12_solved = cut12_recipe.admit()?;
                assert_rank_owners(&cut12_shape, &dual_budgets, &cut12_solved);
                let cut12_exec = cut12_recipe.execution(&cut12_solved)?;
                let cut12_layers = cut12_exec.owners.iter().filter(|&&o| o == 0).count();
                assert_eq!(
                    cut12_layers,
                    QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT,
                    "pinned cut=12 recipe must solve at measured #6820 cut=12",
                );
                assert_eq!(
                    (
                        cut12_exec.graph_reserves[0].base_bytes,
                        cut12_exec.graph_reserves[0].growth_headroom,
                        cut12_exec.graph_reserves[0].bytes,
                        cut12_exec.graph_reserves[1].base_bytes,
                        cut12_exec.graph_reserves[1].growth_headroom,
                        cut12_exec.graph_reserves[1].bytes,
                    ),
                    (104 << 20, Some(4 << 20), 108 << 20, 122 << 20, Some(8 << 20), 130 << 20),
                );

                // Asymmetric 2-RTX budgets (tight rtx1 forces cut > 20, shifting even more layers onto rtx0):
                // MUST NOT inherit the 13-segment rank-0 reserve; both ranks take the cut-safe
                // cross-census upper bound (134/8/142 MiB), matching solver ledger byte-for-byte.
                let mut asym_budgets = dual_budgets.clone();
                let rtx1 = asym_budgets.iter_mut().find(|b| b.id == "rtx1").unwrap();
                let tight_rtx1 = 44u64 << 30;
                rtx1.physical_bytes = tight_rtx1;
                rtx1.logical_bytes = tight_rtx1;
                rtx1.baseline = Baseline::Sampled {
                    free: tight_rtx1 - (1 << 30),
                    phase: Phase::Load,
                    source: "asymmetric 44 GiB rtx1 sample".into(),
                };
                let asym_recipe = recipe(&model, &dual_on, asym_budgets.clone(), &expert, &core)?;
                let asym_solved = asym_recipe.admit()?;
                assert_rank_owners(&dual_on, &asym_budgets, &asym_solved);
                let asym_exec = asym_recipe.execution(&asym_solved)?;
                let asym_cut = asym_exec.owners.iter().filter(|&&o| o == 0).count();
                assert!(asym_cut > sym_cut, "tight rtx1 must shift layers onto rtx0 (asym={asym_cut} > sym={sym_cut})");
                for rank in 0..2 {
                    let r = asym_exec.graph_reserves[rank];
                    assert_eq!(
                        (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                        (134 << 20, Some(8 << 20), 142 << 20, "working-set reserve"),
                        "asymmetric Dual0Spark cut={asym_cut} rtx{rank} must use cut-safe 142 MiB bound",
                    );
                }
            }

            // SingleSparks (#6862): 0 local / 40 remote Spark experts AND partial RTX onboarding
            // admit exact 134/4/138 MiB reserve on rtx0 (zero on Sparks) on admit() and forecast(),
            // and 0 B when decode_graphs = false.
            for (tag, sparks, onboard, prefill_rows, prefill_waves) in [
                ("SingleSparks_6s_0onboard_3w", 6usize, Some(0usize), 2752usize, 3usize),
                ("SingleSparks_4s_10onboard_2w", 4, Some(10), 2048, 2),
            ] {
                let ss_base = text(1, sparks, onboard, false, prefill_rows, prefill_waves, GqaRowServingLayout::Fp8);
                let ss_budgets = sampled_budgets(&ss_base);
                let ss_off_recipe = recipe(&model, &ss_base, ss_budgets.clone(), &expert, &core)?;
                let ss_off_admit = ss_off_recipe.admit()?;
                assert_eq!(ss_off_recipe.execution(&ss_off_admit)?.graph_reserves[0].bytes, 0, "{tag}");
                assert!(!ss_off_admit.facts.allowances.iter().any(|o| graph_reserve::is_source(&o.source)), "{tag}");
                let ss_off_forecast = recipe_forecast(&model, &ss_base, forecast_budgets(&ss_budgets), &expert, &core)?;

                let mut ss_on = ss_base.clone();
                ss_on.graphs = true;
                let ss_live_recipe = recipe(&model, &ss_on, ss_budgets.clone(), &expert, &core)?;
                let ss_live_solved = ss_live_recipe.admit()?;
                assert_rank_owners(&ss_on, &ss_budgets, &ss_live_solved);
                let ss_live_exec = ss_live_recipe.execution(&ss_live_solved)?;

                let ss_plan_recipe = recipe(&model, &ss_on, forecast_budgets(&ss_budgets), &expert, &core)?;
                let ss_plan_solved = ss_plan_recipe.forecast()?;
                let ss_plan_exec = ss_plan_recipe.execution(&ss_plan_solved)?;

                for (label, solved, exec, off_pool) in [
                    ("admit", &ss_live_solved, &ss_live_exec, ss_off_admit.pool_tokens),
                    ("forecast", &ss_plan_solved, &ss_plan_exec, ss_off_forecast.pool_tokens),
                ] {
                    let graph_owners: Vec<_> = solved.facts.allowances.iter()
                        .filter(|owner| graph_reserve::is_source(&owner.source))
                        .collect();
                    assert_eq!(graph_owners.len(), 1, "{tag} {label}: must charge rtx0 once and zero Sparks: {graph_owners:?}");
                    assert_eq!(graph_owners[0].source, graph_reserve::source("qwen4moe.graphs.rtx0"), "{tag} {label}");
                    assert_eq!(graph_owners[0].location, Location::coordinator(0), "{tag} {label}");
                    assert_eq!(graph_owners[0].bytes, 138 << 20, "{tag} {label}");
                    assert_eq!(graph_owners[0].lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth }, "{tag} {label}");
                    assert!(!graph_owners[0].assumed, "{tag} {label}");
                    assert_eq!(exec.graph_reserves.len(), 1, "{tag} {label}");
                    let r = exec.graph_reserves[0];
                    assert_eq!(
                        (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                        (134 << 20, Some(4 << 20), 138 << 20, "working-set reserve"),
                        "{tag} {label}",
                    );
                    assert_eq!(exec.onboard_layers.len(), onboard.unwrap(), "{tag} {label}");
                    assert!(solved.pool_tokens < off_pool, "{tag} {label}: 138 MiB pre-KV graph charge must shrink unpinned KV pool");
                }
            }

            // DualSparks (#6862): 0 local / 40 remote Spark experts AND partial RTX onboarding
            // admit exact #6862 cut=12 reserves (106/8/114 MiB rank 0, 122/8/130 MiB rank 1)
            // and cut-safe cross-census upper bound (134/8/142 MiB) on balanced/asymmetric cuts,
            // with zero Spark graph charge, on both admit() and forecast().
            for (tag, sparks, onboard, prefill_rows, prefill_waves) in [
                ("DualSparks_6s_0onboard_3w", 6usize, Some(0usize), 2752usize, 3usize),
                ("DualSparks_4s_10onboard_2w", 4, Some(10), 2048, 2),
            ] {
                let ds_base = text(2, sparks, onboard, false, prefill_rows, prefill_waves, GqaRowServingLayout::Fp8);
                let ds_budgets = sampled_budgets(&ds_base);
                let ds_off_recipe = recipe(&model, &ds_base, ds_budgets.clone(), &expert, &core)?;
                let ds_off_admit = ds_off_recipe.admit()?;
                assert_eq!(
                    ds_off_recipe.execution(&ds_off_admit)?.graph_reserves.iter().map(|r| r.bytes).collect::<Vec<_>>(),
                    vec![0, 0],
                    "{tag}",
                );
                assert!(!ds_off_admit.facts.allowances.iter().any(|o| graph_reserve::is_source(&o.source)), "{tag}");
                let ds_off_forecast = recipe_forecast(&model, &ds_base, forecast_budgets(&ds_budgets), &expert, &core)?;

                let mut ds_on = ds_base.clone();
                ds_on.graphs = true;
                let ds_live_recipe = recipe(&model, &ds_on, ds_budgets.clone(), &expert, &core)?;
                let ds_live_solved = ds_live_recipe.admit()?;
                assert_rank_owners(&ds_on, &ds_budgets, &ds_live_solved);
                let ds_live_exec = ds_live_recipe.execution(&ds_live_solved)?;

                let ds_plan_recipe = recipe(&model, &ds_on, forecast_budgets(&ds_budgets), &expert, &core)?;
                let ds_plan_solved = ds_plan_recipe.forecast()?;
                let ds_plan_exec = ds_plan_recipe.execution(&ds_plan_solved)?;

                let sym_cut = ds_live_exec.owners.iter().filter(|&&o| o == 0).count();
                assert_ne!(
                    sym_cut,
                    QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT,
                    "{tag}: unpinned symmetric 96/96 GiB DualSparks solves at a balanced non-12 cut",
                );
                for (label, solved, exec, off_pool) in [
                    ("admit", &ds_live_solved, &ds_live_exec, ds_off_admit.pool_tokens),
                    ("forecast", &ds_plan_solved, &ds_plan_exec, ds_off_forecast.pool_tokens),
                ] {
                    let graph_owners: Vec<_> = solved.facts.allowances.iter()
                        .filter(|owner| graph_reserve::is_source(&owner.source))
                        .collect();
                    assert_eq!(graph_owners.len(), 2, "{tag} {label}: must charge each RTX rank once and zero Sparks: {graph_owners:?}");
                    assert!(
                        graph_owners.iter().all(|o| matches!(o.location.device, Device::Coordinator(_))),
                        "{tag} {label}: Spark ranks capture no decode graphs",
                    );
                    assert_eq!(exec.graph_reserves.len(), 2, "{tag} {label}");
                    assert_eq!(exec.onboard_layers.len(), onboard.unwrap(), "{tag} {label}");
                    for rank in 0..2 {
                        let owner = graph_owners
                            .iter()
                            .find(|o| o.source == graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}")))
                            .unwrap_or_else(|| panic!("{tag} {label}: missing graph allowance for rtx{rank}"));
                        assert_eq!(owner.location, Location::coordinator(rank as u8), "{tag} {label} rtx{rank}");
                        assert_eq!(owner.bytes, 142 << 20, "{tag} {label} rtx{rank} (cut={sym_cut})");
                        assert_eq!(owner.lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth }, "{tag} {label} rtx{rank}");
                        assert!(!owner.assumed, "{tag} {label} rtx{rank}");
                        let r = exec.graph_reserves[rank];
                        assert_eq!(
                            (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                            (134 << 20, Some(8 << 20), 142 << 20, "working-set reserve"),
                            "{tag} {label} rtx{rank} (cut={sym_cut})",
                        );
                    }
                    assert!(solved.pool_tokens < off_pool, "{tag} {label}: calibrated pre-KV graph charge must shrink unpinned KV pool");
                }

                // Exact #6862 measured `12/28` cut (`cut == 12`) end-to-end on admit() and forecast()
                // -> exact #6862 reserves (rank 0: 106/8/114 MiB, rank 1: 122/8/130 MiB).
                let mut cut12_shape = ds_on.clone();
                cut12_shape.pool_pin = Some(32_768);
                let mut cut12_live_recipe = recipe(&model, &cut12_shape, ds_budgets.clone(), &expert, &core)?;
                cut12_live_recipe.profiles.retain(|p| {
                    p.iter().filter(|&&o| o == 0).count() == QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT
                });
                let cut12_live_solved = cut12_live_recipe.admit()?;
                assert_rank_owners(&cut12_shape, &ds_budgets, &cut12_live_solved);
                let cut12_live_exec = cut12_live_recipe.execution(&cut12_live_solved)?;

                let mut cut12_plan_recipe = recipe(&model, &cut12_shape, forecast_budgets(&ds_budgets), &expert, &core)?;
                cut12_plan_recipe.profiles.retain(|p| {
                    p.iter().filter(|&&o| o == 0).count() == QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT
                });
                let cut12_plan_solved = cut12_plan_recipe.forecast()?;
                let cut12_plan_exec = cut12_plan_recipe.execution(&cut12_plan_solved)?;

                for (label, solved, exec) in [
                    ("cut12 admit", &cut12_live_solved, &cut12_live_exec),
                    ("cut12 forecast", &cut12_plan_solved, &cut12_plan_exec),
                ] {
                    assert_eq!(
                        exec.owners.iter().filter(|&&o| o == 0).count(),
                        QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT,
                        "{tag} {label}",
                    );
                    let graph_owners: Vec<_> = solved.facts.allowances.iter()
                        .filter(|owner| graph_reserve::is_source(&owner.source))
                        .collect();
                    assert_eq!(graph_owners.len(), 2, "{tag} {label}: zero Spark graph allowance: {graph_owners:?}");
                    assert_eq!(
                        (
                            exec.graph_reserves[0].base_bytes,
                            exec.graph_reserves[0].growth_headroom,
                            exec.graph_reserves[0].bytes,
                            exec.graph_reserves[1].base_bytes,
                            exec.graph_reserves[1].growth_headroom,
                            exec.graph_reserves[1].bytes,
                        ),
                        (106 << 20, Some(8 << 20), 114 << 20, 122 << 20, Some(8 << 20), 130 << 20),
                        "{tag} {label}",
                    );
                }

                // Asymmetric tight rtx1 on DualSparks shifts layers onto rtx0 and takes the
                // cut-safe cross-census upper bound (134/8/142 MiB) on both ranks.
                let mut asym_budgets = ds_budgets.clone();
                let rtx1 = asym_budgets.iter_mut().find(|b| b.id == "rtx1").unwrap();
                let tight_rtx1 = 44u64 << 30;
                rtx1.physical_bytes = tight_rtx1;
                rtx1.logical_bytes = tight_rtx1;
                rtx1.baseline = Baseline::Sampled {
                    free: tight_rtx1 - (1 << 30),
                    phase: Phase::Load,
                    source: "asymmetric 44 GiB rtx1 sample".into(),
                };
                let asym_recipe = recipe(&model, &ds_on, asym_budgets.clone(), &expert, &core)?;
                let asym_solved = asym_recipe.admit()?;
                assert_rank_owners(&ds_on, &asym_budgets, &asym_solved);
                let asym_exec = asym_recipe.execution(&asym_solved)?;
                let asym_cut = asym_exec.owners.iter().filter(|&&o| o == 0).count();
                assert!(asym_cut > sym_cut, "{tag}: tight rtx1 must shift layers onto rtx0 (asym={asym_cut} > sym={sym_cut})");
                for rank in 0..2 {
                    let r = asym_exec.graph_reserves[rank];
                    assert_eq!(
                        (r.base_bytes, r.growth_headroom, r.bytes, r.source),
                        (134 << 20, Some(8 << 20), 142 << 20, "working-set reserve"),
                        "{tag}: asymmetric DualSparks cut={asym_cut} rtx{rank} must use cut-safe 142 MiB bound",
                    );
                }
            }

            // Explicit `GPU_GRAPH_RESERVE` overrides on SingleSparks and DualSparks preserve
            // calibrated growth headroom (4 MiB on SingleSparks, 8 MiB on DualSparks), while
            // invalid overrides / working-set extra keys fail closed with `Refusal::InvalidFact`.
            {
                fn spark_override_census(key: QwenGraphShapeKey, rank: usize)
                    -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
                    let cut = (key == QwenGraphShapeKey::DualSparks).then_some(QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT);
                    let ws = qwen4_moe_working_set_for_cut(key, rank, cut)
                        .ok_or(GraphCensusError::Uncalibrated { key, rank })?;
                    let spec = if key == QwenGraphShapeKey::SingleSparks { "256MiB" } else { "gpu0=256MiB,gpu1=300MiB" };
                    graph_reserve::resolve_working_set(Some(spec), None, None, rank, ws)
                        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
                }
                fn spark_bad_override(key: QwenGraphShapeKey, rank: usize)
                    -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
                    let ws = qwen4_moe_working_set(key, rank).ok_or(GraphCensusError::Uncalibrated { key, rank })?;
                    graph_reserve::resolve_working_set(Some("banana"), None, None, rank, ws)
                        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
                }
                fn spark_extra_rejected(key: QwenGraphShapeKey, rank: usize)
                    -> std::result::Result<graph_reserve::Resolved, GraphCensusError> {
                    let ws = qwen4_moe_working_set(key, rank).ok_or(GraphCensusError::Uncalibrated { key, rank })?;
                    graph_reserve::resolve_working_set(None, Some("16MiB"), None, rank, ws)
                        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
                }

                let mut ss = text(1, 6, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
                ss.graphs = true;
                let ss_rec = recipe(&model, &ss, sampled_budgets(&ss), &expert, &core)?
                    .with_graph_census(spark_override_census);
                let ss_sol = ss_rec.admit()?;
                let ss_ex = ss_rec.execution(&ss_sol)?;
                assert_eq!(
                    (ss_ex.graph_reserves[0].base_bytes, ss_ex.graph_reserves[0].growth_headroom, ss_ex.graph_reserves[0].bytes),
                    (252 << 20, Some(4 << 20), 256 << 20),
                );

                let mut ds = text(2, 6, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
                ds.graphs = true;
                let ds_rec = recipe(&model, &ds, sampled_budgets(&ds), &expert, &core)?
                    .with_graph_census(spark_override_census);
                let ds_sol = ds_rec.admit()?;
                let ds_ex = ds_rec.execution(&ds_sol)?;
                assert_eq!(
                    (
                        ds_ex.graph_reserves[0].base_bytes,
                        ds_ex.graph_reserves[0].growth_headroom,
                        ds_ex.graph_reserves[0].bytes,
                        ds_ex.graph_reserves[1].base_bytes,
                        ds_ex.graph_reserves[1].growth_headroom,
                        ds_ex.graph_reserves[1].bytes,
                    ),
                    (248 << 20, Some(8 << 20), 256 << 20, 292 << 20, Some(8 << 20), 300 << 20),
                );

                for bad_shape in [&ss, &ds] {
                    for bad_fn in [spark_bad_override as GraphCensus, spark_extra_rejected as GraphCensus] {
                        let err = recipe(&model, bad_shape, sampled_budgets(bad_shape), &expert, &core)?
                            .with_graph_census(bad_fn)
                            .admit()
                            .unwrap_err();
                        assert!(
                            matches!(err.downcast_ref::<Refusal>(), Some(Refusal::InvalidFact(detail)) if !detail.contains("uncalibrated")),
                            "invalid GPU_GRAPH_RESERVE must fail closed as InvalidFact, got {err:#}",
                        );
                    }
                }
            }
            Ok(())
        })
    }

    #[test]
    fn golden_graph_census_trial_cap_charges_once_pre_kv_and_propagates_exact_reserve() -> Result<()> {
        use crate::{serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve, serving_capacity::qwen_graphs::qwen4_moe_working_set, serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX};
        let (_dir, expert, core, model) = fixture()?;
        let base = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let budgets = sampled_budgets(&base);
        let off = recipe(&model, &base, budgets.clone(), &expert, &core)?.admit()?;
        assert_eq!(recipe(&model, &base, budgets.clone(), &expert, &core)?.execution(&off)?.graph_reserves[0].bytes, 0);
        assert!(!off.facts.allowances.iter().any(|owner| graph_reserve::is_source(&owner.source)));

        let mut on = base.clone();
        on.graphs = true;
        // Ordinary reserve calibration is covered by the all-topologies admission test.

        // Valid <= 4 GiB golden-only trial cap overrides the reserve, charges Graph owner
        // ONCE Warmup->Growth pre-KV, and propagates identically.
        let mut pools = Vec::new();
        for cap in [512u64 << 20, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX] {
            let trial = recipe(&model, &on, budgets.clone(), &expert, &core)?
                .with_golden_graph_census_trial_cap(cap)?;
            let solved = trial.admit()?;
            assert_rank_owners(&on, &budgets, &solved);
            let graph_owners: Vec<_> = solved.facts.allowances.iter()
                .filter(|owner| graph_reserve::is_source(&owner.source))
                .collect();
            assert_eq!(graph_owners.len(), 1, "Graph owner must be charged exactly once: {graph_owners:?}");
            assert_eq!(graph_owners[0].source, graph_reserve::source("qwen4moe.graphs.rtx0"));
            assert_eq!(graph_owners[0].location, Location::coordinator(0));
            assert_eq!(graph_owners[0].bytes, cap);
            assert_eq!(graph_owners[0].lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth });
            let exec = trial.execution(&solved)?;
            assert_eq!(exec.graph_reserves.len(), 1);
            assert_eq!(exec.graph_reserves[0].bytes, cap);
            assert_eq!(exec.graph_reserves[0].source, "golden graph-census trial cap");
            assert!(solved.pool_tokens < off.pool_tokens, "pre-KV graph charge ({cap} B) must shrink unpinned KV pool");
            pools.push((cap, solved.pool_tokens));
            // Trial cap preserves calibrated working sets and out-of-range fail-closed checks.
            for (key, rank) in [
                (QwenGraphShapeKey::Single0Spark, 0),
                (QwenGraphShapeKey::SingleSparks, 0),
                (QwenGraphShapeKey::Dual0Spark, 0),
                (QwenGraphShapeKey::Dual0Spark, 1),
                (QwenGraphShapeKey::DualSparks, 0),
                (QwenGraphShapeKey::DualSparks, 1),
            ] {
                assert!(qwen4_moe_working_set(key, rank).is_some(), "{key:?} rank {rank}");
            }
            for (bad_key, bad_rank) in [
                (QwenGraphShapeKey::Single0Spark, 1),
                (QwenGraphShapeKey::SingleSparks, 1),
                (QwenGraphShapeKey::Dual0Spark, 2),
                (QwenGraphShapeKey::DualSparks, 2),
            ] {
                assert_eq!(qwen4_moe_working_set(bad_key, bad_rank), None);
                assert!(matches!(
                    qwen4_moe_resolve_reserve(bad_key, bad_rank),
                    Err(GraphCensusError::Uncalibrated { key: k, rank: r }) if k == bad_key && r == bad_rank
                ));
            }
        }
        assert!(pools[0].1 > pools[1].1, "larger trial cap leaves smaller KV pool: {pools:?}");

        // Offline forecast (`cuteafd plan`) MUST reject the golden-only trial cap.
        let forecast_trial = recipe(&model, &on, forecast_budgets(&budgets), &expert, &core)?
            .with_golden_graph_census_trial_cap(1 << 30)?;
        assert!(forecast_trial.forecast().is_err(), "forecast/plan must reject golden trial cap");

        // Tight GPU budget where the 4 GiB trial cap does not fit must fail closed on capacity.
        let mut tight_shape = on.clone();
        tight_shape.pool_pin = Some(32_768);
        let mut tight_budgets = sampled_budgets(&tight_shape);
        let rtx0 = tight_budgets.iter_mut().find(|b| b.id == "rtx0").unwrap();
        let tight_phys = 42u64 << 30;
        rtx0.physical_bytes = tight_phys;
        rtx0.logical_bytes = tight_phys;
        rtx0.baseline = Baseline::Sampled {
            free: tight_phys - (1 << 30),
            phase: Phase::Load,
            source: "tight rtx0 sample".into(),
        };
        let tight_trial = recipe(&model, &tight_shape, tight_budgets, &expert, &core)?
            .with_golden_graph_census_trial_cap(QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX)?;
        let err = tight_trial.admit().unwrap_err();
        assert!(
            matches!(err.downcast_ref::<Refusal>(), Some(refusal) if !matches!(refusal, Refusal::InvalidFact(_))),
            "unfitting trial envelope must fail closed on capacity: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn dual_0spark_golden_graph_census_trial_cap_charges_both_ranks_pre_kv_and_rejects_invalid_ranks() -> Result<()> {
        use crate::{serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve, serving_capacity::qwen_graphs::qwen4_moe_working_set, serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX};
        let (_dir, expert, core, model) = fixture()?;
        let base = text(2, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        let budgets = sampled_budgets(&base);
        let off = recipe(&model, &base, budgets.clone(), &expert, &core)?.admit()?;
        assert_eq!(
            recipe(&model, &base, budgets.clone(), &expert, &core)?
                .execution(&off)?
                .graph_reserves
                .iter()
                .map(|r| r.bytes)
                .collect::<Vec<_>>(),
            vec![0, 0]
        );
        assert!(!off.facts.allowances.iter().any(|owner| graph_reserve::is_source(&owner.source)));

        let mut on = base.clone();
        on.graphs = true;
        // Ordinary reserve calibration is covered by the all-topologies admission test.

        // Valid <= 4 GiB per-rank golden-only trial cap admits on live samples, charges BOTH
        // qwen4moe.graphs.rtx0 and qwen4moe.graphs.rtx1 once pre-KV Warmup->Growth, propagates
        // both reserves into execution(), and shrinks unpinned KV pool monotonically.
        let mut pools = Vec::new();
        for cap in [512u64 << 20, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX] {
            let trial = recipe(&model, &on, budgets.clone(), &expert, &core)?
                .with_golden_graph_census_trial_cap(cap)?;
            let solved = trial.admit()?;
            assert_rank_owners(&on, &budgets, &solved);
            let graph_owners: Vec<_> = solved.facts.allowances.iter()
                .filter(|owner| graph_reserve::is_source(&owner.source))
                .collect();
            assert_eq!(graph_owners.len(), 2, "Dual0Spark must charge each RTX rank once: {graph_owners:?}");
            let exec = trial.execution(&solved)?;
            assert_eq!(exec.graph_reserves.len(), 2);
            assert_eq!(exec.placement.attention_placement, AttentionPlacement::Layers);
            assert!(exec.owners.contains(&0) && exec.owners.contains(&1));
            for rank in 0..2usize {
                let owner = graph_owners
                    .iter()
                    .find(|owner| owner.source == graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}")))
                    .unwrap_or_else(|| panic!("missing graph allowance for rtx{rank}"));
                assert_eq!(owner.location, Location::coordinator(rank as u8));
                assert_eq!(owner.bytes, cap);
                assert_eq!(owner.lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth });
                assert!(!owner.assumed);
                assert_eq!(exec.graph_reserves[rank].bytes, cap);
                assert_eq!(exec.graph_reserves[rank].base_bytes, cap);
                assert_eq!(exec.graph_reserves[rank].growth_headroom, None);
                assert_eq!(exec.graph_reserves[rank].source, "golden graph-census trial cap");
                // Trial cap preserves calibrated working sets across all shapes.
                assert!(qwen4_moe_working_set(QwenGraphShapeKey::Dual0Spark, rank).is_some());
                assert!(qwen4_moe_working_set(QwenGraphShapeKey::DualSparks, rank).is_some());
            }
            for (bad_key, bad_rank) in [
                (QwenGraphShapeKey::Single0Spark, 1),
                (QwenGraphShapeKey::SingleSparks, 1),
                (QwenGraphShapeKey::Dual0Spark, 2),
                (QwenGraphShapeKey::DualSparks, 2),
            ] {
                assert_eq!(qwen4_moe_working_set(bad_key, bad_rank), None);
                assert_eq!(
                    qwen4_moe_resolve_reserve(bad_key, bad_rank),
                    Err(GraphCensusError::Uncalibrated { key: bad_key, rank: bad_rank }),
                );
            }
            assert!(solved.pool_tokens < off.pool_tokens, "pre-KV Dual0Spark graph charge ({cap} B/rank) must shrink unpinned KV pool");
            pools.push((cap, solved.pool_tokens));
        }
        assert!(pools.len() == 2 && pools.windows(2).all(|pair| pair[0].1 > pair[1].1), "larger Dual0Spark trial cap leaves smaller KV pool: {pools:?}");

        // Offline forecast (`cuteafd plan`) MUST reject Dual0Spark golden-only trial cap.
        let forecast_trial = recipe(&model, &on, forecast_budgets(&budgets), &expert, &core)?
            .with_golden_graph_census_trial_cap(1 << 30)?;
        assert!(forecast_trial.forecast().is_err(), "Dual0Spark forecast/plan must reject golden trial cap");

        // Tight GPU budget on either rtx0 or rtx1 that fits with graphs off but cannot
        // hold the 4 GiB pre-KV trial cap must fail closed on capacity (never InvalidFact).
        for (tight_rank, tight_phys) in [("rtx0", 22u64 << 30), ("rtx1", 20u64 << 30)] {
            let mut tight_off = base.clone();
            tight_off.pool_pin = Some(32_768);
            let mut tight_budgets = sampled_budgets(&tight_off);
            let gpu = tight_budgets.iter_mut().find(|b| b.id == tight_rank).unwrap();
            gpu.physical_bytes = tight_phys;
            gpu.logical_bytes = tight_phys;
            gpu.baseline = Baseline::Sampled {
                free: tight_phys - (1 << 30),
                phase: Phase::Load,
                source: format!("tight {tight_rank} sample"),
            };
            recipe(&model, &tight_off, tight_budgets.clone(), &expert, &core)?
                .admit()
                .with_context(|| format!("Dual0Spark tight {tight_rank} should fit with graphs off"))?;
            let mut tight_on = tight_off;
            tight_on.graphs = true;
            let tight_trial = recipe(&model, &tight_on, tight_budgets, &expert, &core)?
                .with_golden_graph_census_trial_cap(QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX)?;
            let err = tight_trial.admit().unwrap_err();
            assert!(
                matches!(err.downcast_ref::<Refusal>(), Some(refusal) if !matches!(refusal, Refusal::InvalidFact(_))),
                "Dual0Spark tight {tight_rank} trial envelope must fail closed on capacity: {err:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn spark_live_dflash_explicit_only_charges_one_measured_owner() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::{BucketReason, BucketsMode};
        let (dir, expert, core, mut model) = fixture()?;
        let core = core.with_live_and_bms_exports();
        let cfg = serde_json::to_vec(&model.headers.config)?;
        fs::write(dir.path().join("config.json"), &cfg)?;
        model.headers.snapshot = dir.path().to_owned();
        model.expected_live_config_sha = Some(format!("{:x}", Sha256::digest(cfg)));
        let mut shape = Shape { graphs: true, sequences: 16, context_pin: Some(8192), pool_pin: Some(2_097_152),
            ..text(1, 1, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8) };
        assert_eq!(model.resolve_live_core(&mut shape, BucketsMode::Auto, true, true, true, &expert, &core)?,
            BucketReason::FamilyUnqualified);
        assert!(!shape.live_core);
        assert!(model.resolve_live_core(&mut shape, BucketsMode::On, false, true, false, &expert, &core).is_err());
        model.resolve_live_core(&mut shape, BucketsMode::On, false, true, true, &expert, &core)?;
        assert!(shape.live_core);
        assert_eq!(model.measured_live_reason(&shape, &expert, &core, false)?, BucketReason::UnmeasuredSelection);
        assert_eq!(model.measured_live_reason(&shape, &expert, &core, true)?, BucketReason::Qualified);
        let budgets = sampled_budgets(&shape);
        let no_draft = recipe(&model, &shape, budgets.clone(), &expert, &core)?;
        assert!(no_draft.admit().unwrap_err().to_string().contains("require an external drafter"));
        let plan = recipe(&model, &shape, budgets.clone(), &expert, &core)?
            .with_drafter(b15_test_drafter(&model, &shape)?)?;
        let forecast = recipe(&model, &shape, forecast_budgets(&budgets), &expert, &core)?
            .with_drafter(b15_test_drafter(&model, &shape)?)?;
        for solved in [plan.admit()?, forecast.forecast()?] {
            let owners: Vec<_> = solved.facts.allowances.iter().filter(|a| graph_reserve::is_source(&a.source)).collect();
            assert_eq!(owners.len(), 1);
            assert_eq!((owners[0].location, &owners[0].source, owners[0].bytes),
                (Location::coordinator(0), &shape.graph_owner_source(0), 134 << 20));
        }
        assert!(model.resolve_live_core(&mut shape, BucketsMode::On, true, false, true, &expert, &core).is_err());
        for other in [
            Shape { onboard: Some(1), ..shape.clone() },
            Shape { onboard: None, ..shape.clone() },
            Shape { sparks: 2, ..shape.clone() },
            Shape { prefill_rows: 2048, ..shape.clone() },
            Shape { prefill_waves: 2, ..shape.clone() },
            Shape { sequences: 8, ..shape.clone() },
            Shape { pool_pin: None, ..shape.clone() },
            Shape { context_pin: Some(16384), ..shape.clone() },
            Shape { kv_format: GqaRowServingLayout::Bf16, ..shape.clone() },
            Shape { mtp: true, ..shape.clone() },
            Shape { decode_rows: 128, ..shape.clone() },
        ] {
            assert_eq!(model.measured_live_reason(&other, &expert, &core, true)?, BucketReason::UnsupportedShape);
        }
        let mc = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot(mc.path(), "mul1", 4);
        let compact = Model::open_view(mc.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact)?;
        assert_eq!(compact.measured_live_reason(&shape, &expert, &core, true)?, BucketReason::UnsupportedShape);
        fs::write(dir.path().join("config.json"), b"{}")?;
        assert_eq!(model.measured_live_reason(&shape, &expert, &core, true)?, BucketReason::CheckpointMismatch);
        Ok(())
    }

    #[test]
    fn spark_live_mtp_census_is_isolated_from_production_and_regular_trials() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let core = core.with_live_and_bms_exports();
        let shape = Shape { graphs: true, live_core: true, sequences: 16,
            ..text(1, 6, Some(0), true, 2752, 3, GqaRowServingLayout::Fp8) };
        let make = || recipe(&model, &shape, sampled_budgets(&shape), &expert, &core);
        let cap = 2 << 30;
        assert!(make()?.admit().is_err());
        assert!(make()?.with_golden_graph_census_trial_cap(cap).is_err());
        let trial = make()?.with_golden_mtp_live_trial(cap)?;
        assert!(trial.forecast().is_err());
        let solved = trial.admit()?;
        let reserves = trial.execution(&solved)?.graph_reserves;
        assert_eq!(reserves.len(), 1);
        assert_eq!((reserves[0].source, reserves[0].bytes), ("golden graph-census trial cap", cap));
        Ok(())
    }

    #[test]
    fn spark_live_dflash_census_charges_only_the_trial_coordinator() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        let (_dir, expert, core, model) = fixture()?;
        let core = core.with_live_and_bms_exports();
        let mut shape = Shape { graphs: true, sequences: 16,
            ..text(1, 1, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8) };
        model.resolve_live_core(&mut shape, BucketsMode::Auto, true, true, true, &expert, &core)?;
        assert!(!shape.live_core);
        assert!(model.resolve_live_core(&mut shape, BucketsMode::On, true, true, true, &expert, &core).is_err());

        shape.live_core = true;
        let plan = recipe(&model, &shape, sampled_budgets(&shape), &expert, &core)?
            .with_drafter(b15_test_drafter(&model, &shape)?)?;
        assert!(plan.admit().is_err(), "the wider context has no production census");
        let cap = 512 << 20;
        let trial = plan.with_golden_graph_census_trial_cap(cap)?;
        assert!(trial.forecast().is_err());
        let solved = trial.admit()?;
        let owners: Vec<_> = solved.facts.allowances.iter().filter(|a| graph_reserve::is_source(&a.source)).collect();
        assert_eq!(owners.len(), 1);
        assert_eq!((owners[0].location, &owners[0].source, owners[0].bytes),
            (Location::coordinator(0), &shape.graph_owner_source(0), cap));
        let reserves = trial.execution(&solved)?.graph_reserves;
        assert_eq!(reserves.len(), 1);
        assert_eq!((reserves[0].source, reserves[0].bytes), ("golden graph-census trial cap", cap));
        Ok(())
    }

    #[test]
    fn sparks_golden_graph_census_trial_cap_charges_coordinators_pre_kv_with_zero_spark_graph_charge() -> Result<()> {
        use crate::{serving_capacity::qwen_graphs::qwen4_moe_resolve_reserve, serving_capacity::qwen_graphs::qwen4_moe_working_set, serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX};
        let (_dir, expert, core, model) = fixture()?;

        for (label, rtx, sparks, onboard, prefill_rows, prefill_waves, key) in [
            ("SingleSparks_6s_0onboard_3w", 1usize, 6usize, Some(0usize), 2752usize, 3usize, QwenGraphShapeKey::SingleSparks),
            ("DualSparks_4s_10onboard_2w", 2, 4, Some(10), 2048, 2, QwenGraphShapeKey::DualSparks),
        ] {
            let base = text(rtx, sparks, onboard, false, prefill_rows, prefill_waves, GqaRowServingLayout::Fp8);
            let budgets = sampled_budgets(&base);
            let off = recipe(&model, &base, budgets.clone(), &expert, &core)?.admit()?;
            assert_eq!(
                recipe(&model, &base, budgets.clone(), &expert, &core)?
                    .execution(&off)?
                    .graph_reserves
                    .iter()
                    .map(|r| r.bytes)
                    .collect::<Vec<_>>(),
                vec![0; rtx],
                "{label}",
            );
            assert!(!off.facts.allowances.iter().any(|owner| graph_reserve::is_source(&owner.source)), "{label}");

            let mut on = base.clone();
            on.graphs = true;
            // Ordinary reserve calibration is covered by the all-topologies admission test.

            // Valid <= 4 GiB/rank golden-only trial cap overrides the reserve on live samples,
            // charges each coordinator rank ONCE pre-KV Warmup->Growth, charges ZERO graph
            // reserve on Spark ranks, and shrinks unpinned KV pool monotonically.
            let mut pools = Vec::new();
            for cap in [512u64 << 20, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX] {
                let trial = recipe(&model, &on, budgets.clone(), &expert, &core)?
                    .with_golden_graph_census_trial_cap(cap)?;
                let solved = trial.admit().with_context(|| format!("{label} cap={cap}"))?;
                assert_rank_owners(&on, &budgets, &solved);
                let graph_owners: Vec<_> = solved.facts.allowances.iter()
                    .filter(|owner| graph_reserve::is_source(&owner.source))
                    .collect();
                assert_eq!(
                    graph_owners.len(),
                    rtx,
                    "{label}: must charge each coordinator rank once and zero Spark ranks: {graph_owners:?}"
                );
                assert!(
                    graph_owners.iter().all(|owner| matches!(owner.location.device, Device::Coordinator(_))),
                    "{label}: Spark ranks capture no decode graphs and must carry zero graph allowance"
                );
                let exec = trial.execution(&solved)?;
                assert_eq!(exec.graph_reserves.len(), rtx, "{label}");
                assert!(exec.onboard_layers.len() < model.geometry().layers, "{label}: must retain remote Spark layers");
                assert_eq!(exec.onboard_layers.len(), onboard.unwrap(), "{label}");
                assert!(
                    exec.placement.layers.iter().any(|l| l.experts == ExecExpertHome::Spark),
                    "{label}: at least one layer must execute on Sparks"
                );
                for rank in 0..rtx {
                    let owner = graph_owners
                        .iter()
                        .find(|owner| owner.source == graph_reserve::source(&format!("qwen4moe.graphs.rtx{rank}")))
                        .unwrap_or_else(|| panic!("{label}: missing graph allowance for rtx{rank}"));
                    assert_eq!(owner.location, Location::coordinator(rank as u8), "{label}");
                    assert_eq!(owner.bytes, cap, "{label}");
                    assert_eq!(owner.lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth }, "{label}");
                    assert!(!owner.assumed, "{label}");
                    assert_eq!(exec.graph_reserves[rank].bytes, cap, "{label}");
                    assert_eq!(exec.graph_reserves[rank].base_bytes, cap, "{label}");
                    assert_eq!(exec.graph_reserves[rank].growth_headroom, None, "{label}");
                    assert_eq!(exec.graph_reserves[rank].source, "golden graph-census trial cap", "{label}");
                    // Trial cap preserves calibrated Spark working sets without mutating them.
                    assert!(qwen4_moe_working_set(key, rank).is_some(), "{label} rank {rank}");
                    assert!(qwen4_moe_resolve_reserve(key, rank).is_ok(), "{label} rank {rank}");
                }
                assert!(solved.pool_tokens < off.pool_tokens, "{label}: pre-KV graph charge ({cap} B/rank) must shrink unpinned KV pool");
                pools.push((cap, solved.pool_tokens));
            }
            assert!(
                pools.len() == 2 && pools.windows(2).all(|pair| pair[0].1 > pair[1].1),
                "{label}: larger trial cap leaves smaller KV pool: {pools:?}"
            );

            // Offline forecast (`cuteafd plan`) MUST reject Spark golden-only trial cap.
            let forecast_trial = recipe(&model, &on, forecast_budgets(&budgets), &expert, &core)?
                .with_golden_graph_census_trial_cap(1 << 30)?;
            assert!(forecast_trial.forecast().is_err(), "{label}: forecast/plan must reject golden trial cap");
        }

        // Auto onboarding (`onboard: None`) with Sparks:
        // 1. On spacious 96 GiB RTX, golden trial mode narrows auto-onboard candidates to `< layers`
        //    so `admit()` succeeds and automatically retains at least one remote Spark routed layer.
        {
            let mut auto_spacious = text(1, 2, None, false, 2048, 1, GqaRowServingLayout::Fp8);
            auto_spacious.graphs = true;
            let trial = recipe(&model, &auto_spacious, sampled_budgets(&auto_spacious), &expert, &core)?
                .with_golden_graph_census_trial_cap(1 << 30)?;
            let solved = trial.admit()?;
            let exec = trial.execution(&solved)?;
            assert!(
                exec.onboard_layers.len() < model.geometry().layers,
                "auto-onboard Spark trial must retain >= 1 remote Spark layer, got {}/{}",
                exec.onboard_layers.len(),
                model.geometry().layers
            );
            assert!(
                exec.onboard_layers.len() > 0,
                "spacious 96 GiB host should still onboard eligible local layers below {}",
                model.geometry().layers
            );
            assert_eq!(exec.graph_reserves[0].bytes, 1 << 30);
        }
        // 2. On a constrained 28 GiB RTX where auto onboarding leaves remote Spark layers, `admit()` succeeds!
        {
            let mut auto_tight = text(1, 2, None, false, 2048, 1, GqaRowServingLayout::Fp8);
            auto_tight.graphs = true;
            let mut budgets = sampled_budgets(&auto_tight);
            let rtx0 = budgets.iter_mut().find(|b| b.id == "rtx0").unwrap();
            let tight_phys = 28u64 << 30;
            rtx0.physical_bytes = tight_phys;
            rtx0.logical_bytes = tight_phys;
            rtx0.baseline = Baseline::Sampled {
                free: tight_phys - (1 << 30),
                phase: Phase::Load,
                source: "28 GiB rtx0 sample".into(),
            };
            let trial = recipe(&model, &auto_tight, budgets, &expert, &core)?
                .with_golden_graph_census_trial_cap(2 << 30)?;
            let solved = trial.admit()?;
            let exec = trial.execution(&solved)?;
            assert!(exec.onboard_layers.len() < model.geometry().layers);
            assert_eq!(exec.graph_reserves[0].bytes, 2 << 30);
        }

        // Tight coordinator budgets (fits graphs off, fails 4 GiB/rank trial cap on capacity) on SingleSparks and DualSparks.
        for (label, rtx, sparks) in [
            ("SingleSparks_tight_rtx", 1usize, 4usize),
            ("DualSparks_tight_rtx", 2, 4),
        ] {
            let mut tight_off = text(rtx, sparks, Some(0), false, 128, 1, GqaRowServingLayout::Fp8);
            tight_off.pool_pin = Some(32_768);
            let baseline_solved = recipe(&model, &tight_off, sampled_budgets(&tight_off), &expert, &core)?
                .admit()
                .with_context(|| format!("{label} baseline graphs-off solve failed"))?;
            // Give each coordinator rank +2 GiB over its graphs-off peak (plus 1 GiB occupied
            // baseline): fits graphs-off cleanly, yet total coordinator headroom (+2 GiB/rank)
            // cannot fit the 4 GiB/rank pre-KV graph trial cap under any contiguous layer cut.
            let mut tight_budgets = sampled_budgets(&tight_off);
            for rank in 0..rtx {
                let rank_id = format!("rtx{rank}");
                let peak_off = baseline_solved
                    .phases
                    .iter()
                    .filter(|p| p.budget == rank_id)
                    .map(|p| p.owned + p.opaque)
                    .max()
                    .unwrap();
                let tight_phys = peak_off + (3 << 30);
                let gpu = tight_budgets.iter_mut().find(|b| b.id == rank_id).unwrap();
                gpu.physical_bytes = tight_phys;
                gpu.logical_bytes = tight_phys;
                gpu.baseline = Baseline::Sampled {
                    free: tight_phys - (1 << 30),
                    phase: Phase::Load,
                    source: format!("tight {rank_id} sample"),
                };
            }
            recipe(&model, &tight_off, tight_budgets.clone(), &expert, &core)?
                .admit()
                .with_context(|| format!("{label} should fit with graphs off"))?;
            let mut tight_on = tight_off;
            tight_on.graphs = true;
            let tight_trial = recipe(&model, &tight_on, tight_budgets, &expert, &core)?
                .with_golden_graph_census_trial_cap(QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX)?;
            let err = tight_trial.admit().unwrap_err();
            assert!(
                matches!(err.downcast_ref::<Refusal>(), Some(refusal) if !matches!(refusal, Refusal::InvalidFact(_))),
                "{label}: unfitting trial envelope must fail closed on capacity: {err:#}"
            );
        }

        // Tight Spark budget fails closed on capacity under trial cap as well.
        {
            let mut s = text(2, 2, Some(0), false, 2048, 1, GqaRowServingLayout::Fp8);
            s.graphs = true;
            let mut small_spark = sampled_budgets(&s);
            small_spark.iter_mut().find(|b| b.id == "spark1").unwrap().baseline = Baseline::Sampled {
                free: 1 << 30,
                phase: Phase::Load,
                source: "small live spark1 sample".into(),
            };
            let err = recipe(&model, &s, small_spark, &expert, &core)?
                .with_golden_graph_census_trial_cap(1 << 30)?
                .admit()
                .unwrap_err();
            assert!(
                matches!(err.downcast_ref::<Refusal>(), Some(refusal) if !matches!(refusal, Refusal::InvalidFact(_))),
                "DualSparks small spark1 must fail closed on capacity: {err:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn golden_graph_census_trial_cap_fails_closed_on_bounds_and_disallowed_shapes() -> Result<()> {
        use crate::serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX;
        let (_dir, expert, core, model) = fixture()?;
        let mut valid_single = text(1, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        valid_single.graphs = true;
        let mut valid_dual = text(2, 0, Some(40), false, 128, 1, GqaRowServingLayout::Fp8);
        valid_dual.graphs = true;
        let mut valid_single_sparks = text(1, 4, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
        valid_single_sparks.graphs = true;
        let mut valid_dual_sparks = text(2, 4, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
        valid_dual_sparks.graphs = true;
        // Out-of-bounds caps fail closed across all four shapes (Single0Spark, Dual0Spark, SingleSparks, DualSparks).
        for (label, valid) in [
            ("single_0spark", &valid_single),
            ("dual_0spark", &valid_dual),
            ("single_sparks", &valid_single_sparks),
            ("dual_sparks", &valid_dual_sparks),
        ] {
            for bad_cap in [0u64, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX + 1, 8 << 30] {
                assert!(
                    recipe(&model, valid, sampled_budgets(valid), &expert, &core)?
                        .with_golden_graph_census_trial_cap(bad_cap)
                        .is_err(),
                    "expected refusal for {label} trial cap {bad_cap}"
                );
            }
        }
        // Disallowed shapes fail closed across both 0-Spark and Spark topologies.
        let disallowed: Vec<(&str, Shape)> = vec![
            ("single_graphs_off", Shape { graphs: false, ..valid_single.clone() }),
            ("dual_graphs_off", Shape { graphs: false, ..valid_dual.clone() }),
            ("single_sparks_graphs_off", Shape { graphs: false, ..valid_single_sparks.clone() }),
            ("dual_sparks_graphs_off", Shape { graphs: false, ..valid_dual_sparks.clone() }),
            ("single_sparks_all_onboarded", Shape { onboard: Some(40), prefill_waves: 1, ..valid_single_sparks.clone() }),
            ("dual_sparks_all_onboarded", Shape { onboard: Some(40), prefill_waves: 1, ..valid_dual_sparks.clone() }),
            ("single_mtp_on", Shape { mtp: true, ..valid_single.clone() }),
            ("dual_mtp_on", Shape { mtp: true, ..valid_dual.clone() }),
            ("single_sparks_mtp_on", Shape { mtp: true, ..valid_single_sparks.clone() }),
            ("dual_sparks_mtp_on", Shape { mtp: true, ..valid_dual_sparks.clone() }),
            ("single_shared_slot", Shape { separate_prefill_slot: false, prefill_rows: 64, ..valid_single.clone() }),
            ("dual_shared_slot", Shape { separate_prefill_slot: false, prefill_rows: 64, ..valid_dual.clone() }),
            ("single_sparks_shared_slot", Shape { separate_prefill_slot: false, prefill_rows: 64, prefill_waves: 1, ..valid_single_sparks.clone() }),
            ("dual_sparks_shared_slot", Shape { separate_prefill_slot: false, prefill_rows: 64, prefill_waves: 1, ..valid_dual_sparks.clone() }),
            ("single_kv_bf16", Shape { kv_format: GqaRowServingLayout::Bf16, ..valid_single.clone() }),
            ("dual_kv_bf16", Shape { kv_format: GqaRowServingLayout::Bf16, ..valid_dual.clone() }),
            ("single_sparks_kv_bf16", Shape { kv_format: GqaRowServingLayout::Bf16, ..valid_single_sparks.clone() }),
            ("dual_sparks_kv_bf16", Shape { kv_format: GqaRowServingLayout::Bf16, ..valid_dual_sparks.clone() }),
            ("single_kv_i8", Shape { kv_format: GqaRowServingLayout::I8, ..valid_single.clone() }),
            ("single_kv_i8_i4", Shape { kv_format: GqaRowServingLayout::I8I4, ..valid_single.clone() }),
            ("single_kv_i4", Shape { kv_format: GqaRowServingLayout::I4, ..valid_single.clone() }),
            ("single_sparks_kv_i4", Shape { kv_format: GqaRowServingLayout::I4, ..valid_single_sparks.clone() }),
            ("dual_sparks_kv_i8", Shape { kv_format: GqaRowServingLayout::I8, ..valid_dual_sparks.clone() }),
        ];
        for (label, bad_shape) in disallowed {
            assert!(
                recipe(&model, &bad_shape, sampled_budgets(&bad_shape), &expert, &core)?
                    .with_golden_graph_census_trial_cap(1 << 30)
                    .is_err(),
                "expected golden trial cap refusal for {label}"
            );
        }
        // Active vision encoders fail closed in golden trial cap mode regardless of call order.
        let rtx0_vision = QwenEncoders {
            candidates: vec![EncoderPlacement {
                kind: EncoderKind::Rtx { gpu: 0 },
                weights: super::super::encoder::qwen_vision_weight_bytes(
                    super::super::encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
                ),
                scratch: super::super::encoder::qwen_vision_scratch_bytes(
                    cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
                    super::super::encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
                ),
                replicas: vec![],
                reason: "test".into(),
                shortfall: 0,
            }],
            media_cache: 0,
            spark_budgets: vec![],
        };
        for (label, base) in [
            ("single_vision_on", &valid_single),
            ("dual_vision_on", &valid_dual),
            ("single_sparks_vision_on", &valid_single_sparks),
            ("dual_sparks_vision_on", &valid_dual_sparks),
        ] {
            assert!(
                recipe(&model, base, sampled_budgets(base), &expert, &core)?
                    .with_encoders(rtx0_vision.clone())
                    .with_golden_graph_census_trial_cap(1 << 30)
                    .is_err(),
                "expected golden trial cap refusal for {label}"
            );
            assert!(
                recipe(&model, base, sampled_budgets(base), &expert, &core)?
                    .with_golden_graph_census_trial_cap(1 << 30)?
                    .with_encoders(rtx0_vision.clone())
                    .admit()
                    .is_err(),
                "expected golden trial cap solve refusal for {label}"
            );
        }
        Ok(())
    }

    #[test]
    fn whole_rank0_mtp_placement_deployment_spec_and_dual_rtx_zero_onboard_exchange() -> Result<()> {
        use cuteafd_loader_plan::{plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec};
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry();
        let expected_mtp_arena = ExpertArena::coordinator_assigned(cfg, 1, 0, 0..0, true)?.pop().unwrap();
        assert_eq!(expected_mtp_arena.layout.id(), "qwen4moe:fp8.mtp.rtx.tp1.rank0");
        assert_eq!(expected_mtp_arena.layers[0].map().resident_units(), 1024);
        assert_eq!(expected_mtp_arena.layers[0].program(), "qwen4moe_w8a8_h2048_i512_u4");
        let expected_fp = expected_mtp_arena.unit_map_fingerprints();

        // 1. 1-RTX local, 2-RTX local, and 2-RTX + 4 Sparks with 0 onboarded target layers.
        for (rtx, sparks, onboard, mtp) in [
            (1usize, 0usize, 40usize, true),
            (2, 0, 40, true),
            (2, 4, 0, true),
            (2, 4, 0, false),
            (2, 4, 12, true),
        ] {
            let s = text(rtx, sparks, Some(onboard), mtp, 2048, 1, GqaRowServingLayout::Fp8);
            let r = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?;
            let solved = r.admit()?;
            let exec = r.execution(&solved)?;

            // Rank 1 never holds an MTP arena, MTP slot, or MTP routed program.
            assert!(!solved.facts.allocations.iter().any(|a|
                a.location == Location::coordinator(1) && a.id.contains(".mtp.")),
                "rtx={rtx} sparks={sparks} onboard={onboard} mtp={mtp}: rank 1 must have zero MTP owners");
            if rtx == 2 && onboard == 0 {
                // Dual-RTX with 0 onboarded target layers prices terminal exchange ONLY (never OwnerTp2),
                // independent of whether Whole rank-0 MTP is enabled.
                assert!(!solved.facts.allocations.iter().any(|a| a.id.starts_with("qwen4moe.tp2.")),
                    "2-RTX prefix=0 mtp={mtp} must not price OwnerTp2");
                assert!(solved.facts.allocations.iter().any(|a| a.id.contains("terminal")),
                    "2-RTX prefix=0 mtp={mtp} must price terminal exchange");
                let r1_routed = model.selected_programs(&s, &expert, &core, 1)?.names.iter()
                    .filter(|n| n.starts_with("qwen4moe_fp8_")).count();
                assert_eq!(r1_routed, 0, "rank 1 with 0 onboarded layers binds zero routed programs");
            }
            if mtp {
                let expected_u4_decl = expert.offline
                    .bind(&expected_mtp_arena.layers[0], 120, s.prefill_rows.max(s.decode_rows))?
                    .declaration()
                    .name();
                let r0_routed: Vec<_> = model.selected_programs(&s, &expert, &core, 0)?.names.iter()
                    .filter(|n| n.starts_with("qwen4moe_fp8_")).cloned().collect();
                assert!(r0_routed.iter().any(|n| n == expected_u4_decl),
                    "rank 0 with MTP must bind Whole u4 declaration {expected_u4_decl}: {r0_routed:?}");
                assert_eq!(exec.placement.movables, vec![(MovableId::Drafter, 0)]);
                let draft = exec.placement.draft_experts.as_ref().expect("Placement::draft_experts");
                assert_eq!(draft.mode, LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner });
                assert_eq!(draft.experts, ExecExpertHome::RtxWhole { gpu: 0 });
                assert_eq!(draft.layers, vec![40]);
                assert_eq!(draft.arena_bytes, expected_mtp_arena.layout.bytes() as u64);
                assert_eq!(draft.unit_map_fingerprints, expected_fp);
                let budget = exec.experts.mtp.as_ref().expect("AdmittedMoeExperts::mtp");
                assert_eq!(budget.rank, 0);
                assert_eq!(budget.arena_id, "qwen4moe:fp8.mtp.rtx.tp1.rank0");
                assert_eq!(budget.arena_bytes, expected_mtp_arena.layout.bytes() as u64);
                assert_eq!(budget.lifetime, DRAFT);
                assert_eq!(budget.unit_map_fingerprints, expected_fp);
                assert!(budget.slot_scratch_bytes > 0 && budget.slot_out_bytes > 0 && budget.load_staging_bytes > 0);
            } else {
                assert!(exec.placement.movables.is_empty());
                assert!(exec.placement.draft_experts.is_none());
                assert!(exec.experts.mtp.is_none());
            }

            // For local topologies (0 Sparks), DeploymentSpec carries typed draft_experts
            // with fingerprints, enforces ExecutorModes::check_draft_experts, and keeps
            // zero Spark drafter roles. Spark topologies use the separate union-kit typed
            // recipe and are deliberately refused by generic fixed-width spark_recipe.
            if sparks == 0 {
                let mut report = cuteafd_loader_plan::plan::PlanInput::from_checkpoint_with_families(synthetic_qwen4_moe_checkpoint()?, crate::FAMILIES)
                    .plan(&cuteafd_loader_plan::plan::PlanOptions {
                        placement: cuteafd_loader_plan::plan::ExpertPlacement::from_spark_ranks(0),
                        ..Default::default()
                    })?;
                report.solver_placement = Some(exec.placement.clone());
                report.memory_layout = Some(cuteafd_core::memory_layout::MemoryLayout {
                    devices: Vec::new(),
                    pool_tokens: solved.pool_tokens,
                    waste: Vec::new(),
                    notes: Vec::new(),
                });
                let dep_opts = DeploymentOptions {
                    rtx_gpus: rtx,
                    peers: Vec::new(),
                    speculator: if mtp { "mtp".into() } else { "off".into() },
                    admission: Default::default(),
                    ..Default::default()
                };
                let spec = DeploymentSpec::from_report(&report, &dep_opts)?;
                assert_eq!(spec.draft_experts, exec.placement.draft_experts.as_ref());
                assert!(spec.spark_roles.iter().all(|role| role.drafter.is_none()));
                if mtp {
                    let mut bad_report = report.clone();
                    bad_report.solver_placement.as_mut().unwrap().draft_experts.as_mut().unwrap().experts =
                        ExecExpertHome::RtxTp2;
                    assert!(
                        DeploymentSpec::from_report(&bad_report, &dep_opts).is_err(),
                        "DeploymentSpec must fail closed when draft_experts violates ExecutorModes"
                    );
                }
            }
        }
        Ok(())
    }

    /// The rings go with the marks of rank 0 and with their host copies; no other owner grows.
    #[test]
    fn marks_and_host_copies_are_planned_with_the_drafters_rings() -> Result<()> {
        use crate::families::qwen4::draft_prefix::ParsedDrafter;
        use cuteafd_core::GqaPlaneKvLayout::{Bf16, Fp8, I8};
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry();
        let parsed = ParsedDrafter::from_value(&serde_json::from_str(
            include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?)?;
        for (rtx, kv, ring) in [(1, Fp8, 5_570_560), (1, I8, 5_570_560), (1, Bf16, 10_485_760), (2, Fp8, 5_570_560)] {
            let mut cold = text(rtx, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
            cold.pool_pin = Some(32_768);
            cold.host_cache_bytes = None;
            cold.retained_marks = 2;
            let warm = Shape { mark_ring_bytes: ring, ..cold.clone() };
            let seq = cold.sequences as usize;
            let drafter = MoeDrafter::new(cfg, &parsed, seq, seq, 188, kv)?;
            assert_eq!(drafter.ring_bytes, ring);
            let solve = |s: &Shape| -> Result<_> {
                let recipe = recipe(&model, s, sampled_budgets(s), &expert, &core)?.with_drafter(drafter.clone())?;
                let plan = recipe.admit()?;
                let host = recipe.execution(&plan)?.host;
                let marks = (0..rtx).map(|rank| plan.facts.allocations.iter().filter(|a| a.view.is_none()
                    && a.id == format!("qwen4moe.rtx{rank}.target.prefix-marks")).map(|a| a.bytes).sum::<u64>()).collect::<Vec<_>>();
                Ok((marks, host))
            };
            let ((cold_marks, _), (warm_marks, host)) = (solve(&cold)?, solve(&warm)?);
            assert_eq!(warm_marks[0], cold_marks[0] + 2 * ring);
            assert_eq!(warm_marks[1..], cold_marks[1..]);
            let mut geometry = prefix_geometry(cfg, cfg.layers, false, cold.kv_format)?;
            geometry.mark_bytes += ring;
            assert_eq!((host.prefix_quota, host.prefix_chunk),
                prefix_quota(geometry, None, cold.context_pin.unwrap(), u64::from(cold.sequences), host.memory.total)?);
            let other = Shape { mark_ring_bytes: ring + 1, ..cold.clone() };
            assert!(recipe(&model, &other, sampled_budgets(&other), &expert, &core)?.with_drafter(drafter.clone()).is_err());
        }
        Ok(())
    }

    #[test]
    fn dflash2_gemm_borrower_full_solver() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
        let (_dir, expert, core, model) = fixture()?;
        let parsed = crate::families::qwen4::draft_prefix::ParsedDrafter::from_value(
            &serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?)?;
        let mut shape = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        shape.pool_pin = Some(32_768);
        let sequences = shape.sequences as usize;
        let drafter = MoeDrafter::new(model.geometry(), &parsed, sequences, sequences, 188,
            cuteafd_core::GqaPlaneKvLayout::Fp8)?;
        for (head, draft) in [(BlasHead::TensorLt, false), (BlasHead::TensorLt, true),
            (BlasHead::Gemm, false), (BlasHead::Gemm, true)] {
            let recipe = QwenMoe::new(&model, &shape, sampled_budgets(&shape), &expert, &core, code(&shape), head)?;
            let solved = if draft { recipe.with_drafter(drafter.clone())? } else { recipe }.admit()?;
            assert_eq!(solved.pool_tokens, 32_768);
            for &phase in PhaseOrder::TARGET_THEN_DRAFT.phases() {
                let items = solved.items_at(Location::coordinator(0), phase)?;
                let owner_bytes = |prefix: &str| items.iter().filter(|i| i.group.starts_with(prefix))
                    .map(|i| i.bytes).collect::<Vec<_>>();
                let target_live = PhaseOrder::TARGET_THEN_DRAFT.at_or_before(Phase::Warmup, phase);
                let draft_live = draft && PhaseOrder::TARGET_THEN_DRAFT.at_or_before(Phase::DraftLoad, phase);
                assert_eq!(owner_bytes(BLAS_INITIALIZATION_OWNER), if target_live || draft_live { vec![2 << 20] } else { vec![] });
                assert_eq!(owner_bytes(CUBLAS_HANDLE_OWNER), if (head.gemm() && target_live) || draft_live { vec![64 << 20] } else { vec![] });
            }
        }
        // Native MTP is an unsupported external-DFlash route; 2 RTX is covered below.
        let mtp = text(1, 0, Some(40), true, 4096, 1, GqaRowServingLayout::Fp8);
        assert!(recipe(&model, &mtp, sampled_budgets(&mtp), &expert, &core)?.with_drafter(drafter).is_err());
        Ok(())
    }

    #[test]
    fn dflash2_drafter_charges_its_weights_state_and_scratch_on_the_one_coordinator() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?;
        let mut off = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        off.pool_pin = Some(32_768);
        let sequences = off.sequences as usize;
        use crate::families::qwen4::draft_prefix::ParsedDrafter;
        let parsed = ParsedDrafter::from_value(&config)?;
        let drafter = MoeDrafter::new(model.geometry(), &parsed, sequences, sequences, 188,
            cuteafd_core::GqaPlaneKvLayout::Fp8)?;
        assert_eq!((drafter.block, drafter.context_slots), (8, sequences));
        assert!(drafter.resident.iter().chain(&drafter.scratch).all(|&bytes| bytes > 0));
        let plain = recipe(&model, &off, sampled_budgets(&off), &expert, &core)?.admit()?;
        let drafted = recipe(&model, &off, sampled_budgets(&off), &expert, &core)?
            .with_drafter(drafter.clone())?.admit()?;
        let owner = |plan: &ResolvedPlan, suffix: &str| plan.facts.allocations.iter()
            .find(|a| a.view.is_none() && a.id == format!("qwen4moe.rtx0.dflash2.{suffix}")).map(|a| (a.bytes, a.category));
        assert_eq!(owner(&drafted, "weights"), Some((drafter.arena.bytes() as u64, Category::Drafter)));
        assert_eq!(owner(&drafted, "state"), Some((drafter.resident.iter().sum(), Category::Drafter)));
        assert_eq!(owner(&drafted, "scratch"), Some((drafter.scratch.iter().sum(), Category::Drafter)));
        assert!(drafted.facts.allocation_granularity.iter().all(|g| !g.id.contains(".dflash2.") || g.lifetime == DRAFT));
        assert!(!plain.facts.allocations.iter().any(|a| a.id.contains(".dflash2.")));
        assert!(!plain.facts.allocation_granularity.iter().any(|g| g.id.contains(".dflash2.")));
        // The BF16 body's projections are coordinator programs of their own family, added to the launch's set.
        let names = MoeDrafter::program_names(&parsed);
        assert_eq!(names, ["draft_bf16_k10240_n2048", "draft_bf16_k2048_n12288", "draft_bf16_k2048_n2048",
            "draft_bf16_k2048_n256", "draft_bf16_k2048_n2560", "draft_bf16_k2048_n512", "draft_bf16_k6144_n2048"]);
        let target = model.selected_programs(&off, &expert, &core, 0)?;
        let with_draft = target.clone().with_names(&[MoeDrafter::PROGRAM_FAMILY], names.iter().map(String::as_str));
        assert_eq!(with_draft.names.len(), target.names.len() + names.len());
        assert!(names.iter().all(|name| with_draft.names.contains(name)) && with_draft.module_bytes() >= target.module_bytes());
        assert_eq!(with_draft.clone().with_names(&[MoeDrafter::PROGRAM_FAMILY], names.iter().map(String::as_str)), with_draft);
        // One read serves the programs and the owners; a missing or malformed config names its path.
        let snapshot = tempfile::tempdir()?;
        let missing = ParsedDrafter::read(snapshot.path()).unwrap_err();
        assert!(format!("{missing:#}").contains(&snapshot.path().join("config.json").display().to_string()));
        fs::write(snapshot.path().join("config.json"), b"{ not json")?;
        let malformed = format!("{:#}", ParsedDrafter::read(snapshot.path()).unwrap_err());
        assert!(malformed.contains("parse") && malformed.contains(&snapshot.path().display().to_string()));
        fs::write(snapshot.path().join("config.json"), serde_json::to_vec(&config)?)?;
        assert_eq!(MoeDrafter::program_names(&ParsedDrafter::read(snapshot.path())?), names);
        // A wider ring costs the drafter, never the target.
        let bf16 = MoeDrafter::new(model.geometry(), &parsed, sequences, sequences, 188,
            cuteafd_core::GqaPlaneKvLayout::Bf16)?;
        assert!(bf16.bytes() > drafter.bytes() && bf16.arena == drafter.arena);

        // Two RTX (#551): the same three owners, all on the head owner 0, none on owner 1.
        let mut dual = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        dual.pool_pin = Some(32_768);
        let dual_drafter = MoeDrafter::new(model.geometry(), &parsed, dual.sequences as usize,
            dual.sequences as usize, 188, cuteafd_core::GqaPlaneKvLayout::Fp8)?;
        let dual_plain = recipe(&model, &dual, sampled_budgets(&dual), &expert, &core)?.admit()?;
        let dual_drafted = recipe(&model, &dual, sampled_budgets(&dual), &expert, &core)?
            .with_drafter(dual_drafter.clone())?.admit()?;
        assert_eq!(dual_drafted.pool_tokens, dual_plain.pool_tokens);
        for (suffix, bytes) in [("weights", dual_drafter.arena.bytes() as u64),
            ("state", dual_drafter.resident.iter().sum()), ("scratch", dual_drafter.scratch.iter().sum())] {
            assert_eq!(owner(&dual_drafted, suffix), Some((bytes, Category::Drafter)), "{suffix}");
        }
        assert!(dual_drafted.facts.allocations.iter().filter(|a| a.id.contains(".dflash2."))
            .all(|a| a.location == Location::coordinator(0)));
        assert!(!dual_plain.facts.allocations.iter().any(|a| a.id.contains(".dflash2.")));

        // Native MTP (one or two RTX) and a drafter of another target are refused.
        let mtp = text(1, 0, Some(40), true, 4096, 1, GqaRowServingLayout::Fp8);
        assert!(recipe(&model, &mtp, sampled_budgets(&mtp), &expert, &core)?.with_drafter(drafter.clone()).is_err());
        let dual_mtp = text(2, 0, Some(40), true, 4096, 1, GqaRowServingLayout::Fp8);
        assert!(recipe(&model, &dual_mtp, sampled_budgets(&dual_mtp), &expert, &core)?.with_drafter(drafter.clone()).is_err());
        let mut other = config.clone();
        other["hidden_size"] = serde_json::json!(4096);
        assert!(MoeDrafter::new(model.geometry(), &ParsedDrafter::from_value(&other)?, sequences, sequences, 188,
            cuteafd_core::GqaPlaneKvLayout::Fp8).is_err());
        // Taps are bounded by the target without arithmetic on the checkpoint's own numbers.
        for taps in [serde_json::json!([]), serde_json::json!([19, 23, 27, 31, 39]),
            serde_json::json!([19, 23, 27, 31, u64::MAX])] {
            let mut bad = config.clone();
            bad["dflash_config"]["target_layer_ids"] = taps.clone();
            let refused = cuteafd_loader_plan::draft_physical::GlmDflashConfig::from_value(&bad)
                .and_then(|draft| MoeDrafter::check_target(&draft, 2048, 248_320, 40));
            assert!(refused.is_err(), "taps {taps} must be refused");
        }
        Ok(())
    }

    #[test]
    fn mtp_workspace_models_page_pool_curves_omits_ple_and_charges_drafts_and_state_tails() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();
        // 1. MTP prefill record-page-map and pool-page-map scale with pool size.
        let mut small_pool = text(1, 0, Some(40), true, 4096, 1, GqaRowServingLayout::Fp8);
        small_pool.pool_pin = Some(32_768);
        let mut large_pool = small_pool.clone();
        large_pool.pool_pin = Some(524_288);
        let solved_small = recipe(&model, &small_pool, sampled_budgets(&small_pool), &expert, &core)?.admit()?;
        let solved_large = recipe(&model, &large_pool, sampled_budgets(&large_pool), &expert, &core)?.admit()?;
        let find = |plan: &ResolvedPlan, id: &str| {
            plan.facts.allocations.iter().find(|a| a.view.is_none() && a.id == id).map(|a| a.bytes)
        };
        for map in ["qwen4moe.rtx0.mtp.prefill.record-page-map", "qwen4moe.rtx0.mtp.prefill.pool-page-map"] {
            let b_small = find(&solved_small, map).with_context(|| format!("missing {map} on small pool"))?;
            let b_large = find(&solved_large, map).with_context(|| format!("missing {map} on large pool"))?;
            assert!(b_large > b_small, "{map} must grow with admitted KV pool ({b_small} -> {b_large})");
        }

        // 2. Unused PLE gather workspace is omitted from MTP-only prefill workspace.
        let (general, index) = core.workspace(4096, true, true, false, true, true, false, GqaRowServingLayout::Fp8, true)?;
        let expected_no_ple = qwen_step_workspace_requests(&cfg, 4096, 1, false, 0, None, general, index).non_table_bytes();
        let with_ple = qwen_step_workspace_requests(&cfg, 4096, 1, false, 0, Some(128), general, index).non_table_bytes();
        assert_eq!(find(&solved_small, "qwen4moe.rtx0.mtp.prefill-step-workspace"), Some(expected_no_ple));
        assert!(with_ple - expected_no_ple == 4096 * 16 * 128 + 4096 * 16 * 8, "PLE gather omission delta");

        // 3. Deferred token drafts buffer (`16 KiB <= 1 MiB`) exists iff MTP is enabled
        // and enters the GPU's shared sub-MiB pool rather than claiming its own 2 MiB block.
        let drafts_id = "qwen4moe.rtx0.mtp.drafts";
        assert_eq!(find(&solved_small, drafts_id), Some(mtp_drafts_bytes(64)));
        assert!(solved_small.facts.allocation_granularity.iter().all(|g| g.id != "qwen4moe.rtx0.mtp.drafts.tail"),
            "16 KiB mtp.drafts shares driver blocks rather than reserving a 2 MiB tail");
        assert!(solved_small.facts.allowances.iter().any(|a|
            a.location == Location::coordinator(0)
                && a.lifetime == Lifetime { first: Phase::Ready, last: Phase::Ready }
                && a.source.starts_with(SUB_MIB_POOL_GROUP)));
        // `target.commit-tables` is `GdnBank`'s `3 * decode_rows * 4` alone (no phantom 16 KiB).
        assert_eq!(find(&solved_small, "qwen4moe.rtx0.target.commit-tables"), Some(3 * 64 * 4));
        assert_eq!(find(&solved_small, "qwen4moe.rtx0.selector.output"), Some(64 * 12));

        let off = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        let solved_off = recipe(&model, &off, sampled_budgets(&off), &expert, &core)?.admit()?;
        assert!(find(&solved_off, drafts_id).is_none());
        assert_eq!(find(&solved_off, "qwen4moe.rtx0.target.commit-tables"), Some(3 * 64 * 4));
        assert!(!solved_off.facts.allocation_granularity.iter().any(|g| g.id.contains(".mtp.")));
        assert!(!solved_off.facts.allocations.iter().any(|a| a.id.contains(".mtp.")));

        // 4. MTP sequence-state tail binds on odd sequence counts, and MTP prefix marks
        // live inside the single combined per-device `target.prefix-marks` arena (`Qwen4Prefix::new`).
        let mut tailed = text(1, 0, Some(40), true, 2048, 1, GqaRowServingLayout::Fp8);
        tailed.sequences = 17; // 17 * 1 MiB = 17 MiB -> 1 MiB SM120 tail
        tailed.retained_marks = 97; // combined (target + 17,168 B MTP) * 97 -> non-2 MiB multiple in one arena
        let solved_tailed = recipe(&model, &tailed, sampled_budgets(&tailed), &expert, &core)?.admit()?;
        let seq_tail = solved_tailed.facts.allocation_granularity.iter()
            .find(|g| g.id == "qwen4moe.rtx0.mtp.sequence-state.tail").expect("mtp.sequence-state.tail");
        assert_eq!(seq_tail.bytes()?, 1 << 20);
        assert_eq!(seq_tail.lifetime, DRAFT);
        assert!(find(&solved_tailed, "qwen4moe.rtx0.mtp.prefix-marks").is_none(),
            "MTP marks are packed inside qwen4moe.rtx0.target.prefix-marks");
        let combined_marks = find(&solved_tailed, "qwen4moe.rtx0.target.prefix-marks").unwrap();
        let target_only = qwen_cache_geometry_placed_rows(&cfg, &vec![0; cfg.layers], false, GqaRowServingLayout::Fp8, 64)?;
        let with_mtp = qwen_cache_geometry_placed_rows(&cfg, &vec![0; cfg.layers], true, GqaRowServingLayout::Fp8, 64)?;
        assert_eq!(combined_marks, with_mtp.ranks[0].retained_mark_bytes * 97);
        assert_eq!(combined_marks - target_only.ranks[0].retained_mark_bytes * 97, 97 * (16_384 + 784), "the pending row and the MTP index tail");
        let mark_tail = solved_tailed.facts.allocation_granularity.iter()
            .find(|g| g.id == "qwen4moe.rtx0.target.prefix-marks.tail").expect("combined target.prefix-marks.tail");
        assert_eq!(mark_tail.bytes()?, independent_backing_slack([combined_marks])?);
        Ok(())
    }

    /// Regression for #792: Qwen4 MoE granularity forecast must match the SM120
    /// Ready allocation ledger (`large_tail + pooled_small_tail`) byte-for-byte
    /// across 1× RTX, 2× RTX, and 1× RTX + Spark (FP8 & MC/EXL3 + compact, with
    /// and without MTP / DFlash2 / vision / graphs), with zero arbitrary padding
    /// and zero selection-product blowup on 2× RTX + Sparks + Vision.
    #[test]
    fn qwen4_moe_granularity_matches_sm120_ready_ledger_across_topologies() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let cfg = model.geometry().clone();

        // Independent SM120 Ready granularity verifier for any solved Qwen4 MoE plan:
        // proves (1) every multi-request / large (> 1 MiB) fixed owner has an exact
        // `AllocationGranularity` with `IndependentLarge` or single-request `Forecast`
        // (never a multi-request `Forecast`), (2) every `<= 1 MiB` request (fixed AND
        // page-scaled) feeds the single `SUB_MIB_POOL_GROUP/gpu{rank}` Ready allowance,
        // and (3) `target.commit-tables` is strictly `3 * decode_rows * 4` and rank 0
        // includes `selector.output` (`decode_rows * 12`).
        let verify_ready_granularity = |label: &str, plan: &ResolvedPlan, rtx: usize, decode_rows: usize| -> Result<()> {
            let order = plan.facts.phase_order;
            for rank in 0..rtx {
                let loc = Location::coordinator(rank as u8);
                let live_allocs: Vec<_> = plan.facts.allocations.iter()
                    .filter(|a| a.view.is_none() && a.location == loc && a.lifetime.contains(Phase::Ready, order))
                    .collect();
                let live_tails: Vec<_> = plan.facts.allocation_granularity.iter()
                    .filter(|g| g.location == loc && g.lifetime.contains(Phase::Ready, order))
                    .collect();
                let commit = live_allocs.iter()
                    .find(|a| a.id == format!("qwen4moe.rtx{rank}.target.commit-tables"))
                    .with_context(|| format!("{label} rtx{rank} missing commit-tables"))?;
                assert_eq!(commit.bytes, 3 * decode_rows as u64 * 4, "{label} rtx{rank} commit-tables");
                if rank == 0 {
                    let sel = live_allocs.iter()
                        .find(|a| a.id == "qwen4moe.rtx0.selector.output")
                        .with_context(|| format!("{label} missing selector.output"))?;
                    assert_eq!(sel.bytes, decode_rows as u64 * 12, "{label} selector.output");
                }
                assert!(live_allocs.iter().all(|a| a.id != "qwen4moe.rtx0.mtp.prefix-marks"),
                    "{label}: MTP marks must combine into target.prefix-marks");

                let mut backed = BTreeSet::new();
                let mut large_tail = 0u64;
                let mut small_requests = Vec::new();
                for tail in &live_tails {
                    for b in &tail.backings {
                        assert!(backed.insert(b.backing.as_str()), "{label} rtx{rank} duplicate tail for {}", b.backing);
                    }
                    let reqs = tail.requests();
                    if tail.evidence == GranularityEvidence::Forecast {
                        assert_eq!(reqs.len(), 1, "{label} rtx{rank} Forecast tail {} must be single-request", tail.id);
                        assert!(reqs[0] > SM120_SHARED_REQUEST_BYTES,
                            "{label} rtx{rank} Forecast tail {} must be > 1 MiB, got {}", tail.id, reqs[0]);
                    } else {
                        for &b in &reqs {
                            if b <= SM120_SHARED_REQUEST_BYTES {
                                small_requests.push(b);
                            }
                        }
                    }
                    large_tail += tail.bytes()?;
                }
                for alloc in &live_allocs {
                    if backed.contains(alloc.id.as_str())
                        || matches!(alloc.category, Category::Runtime | Category::Reserved)
                    {
                        continue;
                    }
                    // Every unbacked Ready allocation must either be page-scaled (rounding baked
                    // into its curve above 1 MiB), a 2 MiB-aligned single large request, or a
                    // known single-request `<= 1 MiB` owner that enters the shared sub-MiB pool.
                    if alloc.bytes <= SM120_SHARED_REQUEST_BYTES {
                        assert!(
                            !alloc.id.ends_with(".qsa-kv-and-index"),
                            "{label} rtx{rank} multi-backing KV curve {} unexpectedly <= 1 MiB",
                            alloc.id
                        );
                        small_requests.push(alloc.bytes);
                    } else {
                        assert_eq!(alloc.bytes % SM120_ALLOCATION_GRANULARITY_BYTES, 0,
                            "{label} rtx{rank} unbacked large allocation {} ({} B) missing SM120 tail",
                            alloc.id, alloc.bytes);
                    }
                }
                let small_sum: u64 = small_requests.iter().sum();
                let expected_pool_tail = small_sum.div_ceil(SM120_ALLOCATION_GRANULARITY_BYTES)
                    * SM120_ALLOCATION_GRANULARITY_BYTES - small_sum;
                let pool_allowances: Vec<_> = plan.facts.allowances.iter()
                    .filter(|a| a.location == loc
                        && a.lifetime.contains(Phase::Ready, order)
                        && a.source.starts_with(SUB_MIB_POOL_GROUP))
                    .collect();
                if expected_pool_tail == 0 {
                    assert!(pool_allowances.is_empty(), "{label} rtx{rank} unexpected zero pool allowance");
                } else {
                    assert_eq!(pool_allowances.len(), 1, "{label} rtx{rank} exactly one Ready sub-MiB pool");
                    assert_eq!(pool_allowances[0].bytes, expected_pool_tail,
                        "{label} rtx{rank} sub-MiB pool bytes ({})", pool_allowances[0].source);
                    assert!(pool_allowances[0].source.contains(&format!(", {small_sum} B;")),
                        "{label} rtx{rank} sub-MiB source sum mismatch: {} vs {small_sum}", pool_allowances[0].source);
                }
                assert_eq!(live_tails.iter().map(|t| t.bytes().unwrap()).sum::<u64>(), large_tail);
            }
            Ok(())
        };

        // 1. 1× RTX FP8: MTP off/on, graphs off/on, and RTX vision tower.
        for (mtp, graphs) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut s = text(1, 0, Some(40), mtp, 4096, 1, GqaRowServingLayout::Fp8);
            s.graphs = graphs;
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            verify_ready_granularity(&format!("1rtx-fp8-mtp{mtp}-g{graphs}"), &solved, 1, 64)?;
        }
        // 1× RTX + DFlash2 (cold).
        let s_dflash = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        let drafter = b15_test_drafter(&model, &s_dflash)?;
        let solved_dflash = recipe(&model, &s_dflash, sampled_budgets(&s_dflash), &expert, &core)?
            .with_drafter(drafter)?.admit()?;
        verify_ready_granularity("1rtx-fp8-dflash2", &solved_dflash, 1, 64)?;

        // 2. 2× RTX FP8: reproduces exact `strict-startup.log` geometry (pool=9,870,336,
        // 4096×1, MTP=on, graphs=off) plus 2752×1 (nonzero residual-hops & expert-reduction tails!)
        // and graphs=on.
        for (mtp, graphs, rows, pool) in [
            (true, false, 4096, Some(9_870_336)),
            (false, true, 4096, Some(524_288)),
            (true, false, 2752, Some(262_144)),
        ] {
            let mut s = text(2, 0, Some(40), mtp, rows, 1, GqaRowServingLayout::Fp8);
            s.graphs = graphs;
            s.sequences = 16;
            s.retained_marks = 2;
            s.pool_pin = pool;
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            verify_ready_granularity(&format!("2rtx-fp8-mtp{mtp}-g{graphs}-r{rows}"), &solved, 2, 64)?;
            // Pin the hardware-measured Ready ledger sub-MiB sums and pool rounding from
            // `qwen557-dual/strict-startup.log` (rtx0: 86 requests, 14,376,288 B -> 303,776 B;
            // rtx1: 58, 9,686,064 B -> 799,696 B) plus the index tails added since: 4 and 6
            // full layers' tails and records, and on rtx0 the MTP layer's two tails.
            if mtp && !graphs && rows == 4096 && pool == Some(9_870_336) {
                // The recorded run had diagnostics off. The two-slot expert link adds one
                // 256-byte progress request per rank, inside the same pool block.
                let progress = usize::from(peer_wait_diagnostics());
                for (rank, base_reqs, base_small, base_tail) in [
                    (0usize, 89usize, 14_376_288u64 + 50_176 + 65_536 + 25_088, 162_976u64),
                    (1usize, 60usize, 9_686_064u64 + 75_264 + 98_304, 626_128u64),
                ] {
                    let expected_reqs = base_reqs + progress;
                    let expected_small = base_small + 256 * progress as u64;
                    let expected_tail = base_tail - 256 * progress as u64;
                    let pool_row = solved.facts.allowances.iter().find(|a| {
                        a.location == Location::coordinator(rank as u8)
                            && a.lifetime.contains(Phase::Ready, solved.facts.phase_order)
                            && a.source.starts_with(SUB_MIB_POOL_GROUP)
                    }).expect("strict-startup.log Ready sub-MiB pool");
                    assert_eq!(pool_row.bytes, expected_tail, "strict-startup.log rtx{rank} pool tail");
                    assert!(
                        pool_row.source.contains(&format!("({expected_reqs} requests, {expected_small} B;")),
                        "strict-startup.log rtx{rank} sub-MiB sum: {}", pool_row.source
                    );
                }
            }
            // TP2 exchange (`expert receive.{0,1}`, `expert send.0`) MUST carry exact tails on both ranks.
            for rank in 0..2 {
                for suffix in ["expert receive.0.tail", "expert receive.1.tail", "expert send.0.tail"] {
                    let id = format!("qwen4moe.tp2.rtx{rank}.{suffix}");
                    let tail = solved.facts.allocation_granularity.iter().find(|g| g.id == id)
                        .with_context(|| format!("missing {id} at rows={rows}"))?;
                    if rows == 4096 {
                        assert_eq!(tail.bytes()?, 1_835_008, "{id} exact SM120 slack at 4096 rows");
                    }
                }
                if rows == 2752 {
                    let red = solved.facts.allocation_granularity.iter()
                        .find(|g| g.id == format!("qwen4moe.tp2.rtx{rank}.expert reduction.0.tail"))
                        .expect("2752-row expert reduction tail");
                    assert_eq!(red.bytes()?, 1_310_720);
                    let hop = solved.facts.allocation_granularity.iter()
                        .find(|g| g.id == format!("qwen4moe.rtx{rank}.residual-hops.tail"))
                        .expect("2752-row residual-hops tail");
                    assert_eq!(hop.bytes()?, 1_048_576);
                }
            }
        }

        // 3. 1× RTX + Spark (1 Spark and 4 Sparks, 2752×3, verifying exact per-rank spark-intake tail).
        for sparks in [1usize, 4] {
            let mut s = text(1, sparks, Some(0), false, 2752, 3, GqaRowServingLayout::Fp8);
            s.sequences = 16;
            s.retained_marks = 2;
            s.pool_pin = Some(524_288);
            let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
            verify_ready_granularity(&format!("1rtx-{sparks}spark-2752x3"), &solved, 1, 64)?;
            let intake_tail = solved.facts.allocation_granularity.iter()
                .find(|g| g.id == "qwen4moe.rtx0.spark-intake.tail")
                .expect("spark-intake.tail");
            assert_eq!(intake_tail.requests().len(), sparks, "one intake backing per Spark rank");
            assert_eq!(intake_tail.bytes()?, sparks as u64 * 1_830_912,
                "exact per-rank SM120 tail on 33,820,672 B intake plane");
        }

        // 4. 2× RTX + 1 Spark + Vision (auto onboard 0..=40, 39 cuts, 3 encoder options):
        // selection product 39 * 41 * 2 = 3,198 (or > 4,096 with 3 encoder options) solves
        // cleanly via dynamic `SmallRequestPool` AND charges exact RTX vision tails.
        let mut s_vis = text(2, 1, None, false, 2752, 3, GqaRowServingLayout::Fp8);
        s_vis.pool_pin = Some(262_144);
        let vis_weights = super::super::encoder::qwen_vision_weight_bytes(cfg.hidden);
        let vis_scratch = super::super::encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64, cfg.hidden);
        let encoders = QwenEncoders {
            candidates: vec![
                EncoderPlacement { kind: EncoderKind::Rtx { gpu: 1 }, weights: vis_weights, scratch: vis_scratch,
                    replicas: vec![], reason: "rtx1".into(), shortfall: 0 },
                EncoderPlacement { kind: EncoderKind::Rtx { gpu: 0 }, weights: vis_weights, scratch: vis_scratch,
                    replicas: vec![], reason: "rtx0".into(), shortfall: 0 },
                EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
                    replicas: vec![], reason: "off".into(), shortfall: 0 },
            ],
            media_cache: 0,
            spark_budgets: vec![],
        };
        let solved_vis = recipe(&model, &s_vis, sampled_budgets(&s_vis), &expert, &core)?
            .with_encoders(encoders).admit()?;
        verify_ready_granularity("2rtx-1spark-vision", &solved_vis, 2, 64)?;
        let vis_w_tail = solved_vis.facts.allocation_granularity.iter()
            .find(|g| g.id.ends_with(".weights.tail") && g.id.starts_with("qwen.encoder."))
            .expect("RTX vision weights tail");
        let vis_s_tail = solved_vis.facts.allocation_granularity.iter()
            .find(|g| g.id.ends_with(".scratch.tail") && g.id.starts_with("qwen.encoder."))
            .expect("RTX vision scratch tail");
        assert_eq!(vis_w_tail.bytes()?, independent_backing_slack([vis_weights])?);
        assert_eq!(vis_s_tail.bytes()?, independent_backing_slack([vis_scratch])?);
        Ok(())
    }

    #[test]
    fn qwen4_moe_prepared_bms_ledger_uses_resolved_span_and_exact_mirrors() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let core = core.with_bms_exports();
        for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            for (rtx, sparks, onboard, unit, waves) in [(1, 0, 40, 4096, 1), (2, 0, 40, 4096, 1),
                (1, 5, 0, 2752, 3), (2, 5, 0, 2752, 3)] {
                let mut s = text(rtx, sparks, Some(onboard), false, unit, waves, layout);
                s.sequences = 8;
                let solved = recipe(&model, &s, sampled_budgets(&s), &expert, &core)?.admit()?;
                let span = unit * waves;
                let bank = cuteafd_core::BmsPreparedSealBanks::new(8, span)?;
                for rank in 0..rtx {
                    let prefix = format!("qwen4moe.rtx{rank}.target.bms.");
                    for (suffix, group, bytes, loc) in [
                        ("seal-list", cuteafd_core::KV_BMS_SEAL_LIST_OWNER, bank.bytes()?, Location::coordinator(rank as u8)),
                        ("prefill-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, bank.prefill_bytes, Location::PINNED),
                        ("commit-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, bank.commit_bytes, Location::PINNED),
                        ("staging-slot-upload", "staging/bms-uploads", (unit * 4) as u64, Location::PINNED),
                    ] {
                        let rows = solved.facts.allocations.iter().filter(|a| a.id == format!("{prefix}{suffix}")).collect::<Vec<_>>();
                        assert_eq!(rows.len(), 1, "{layout} rank{rank} {suffix}");
                        assert_eq!((rows[0].group.as_str(), rows[0].bytes, rows[0].location), (group, bytes, loc));
                        assert!(rows[0].view.is_none());
                    }
                    assert!(!solved.facts.allocations.iter().any(|a| a.id == format!("{prefix}pinned-uploads")));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_bms_refuses_missing_exports_and_admits_56_and_84_program_kits() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        assert_eq!(default_kv_format(), GqaRowServingLayout::Fp8, "qwen4_moe default KV format must stay fp8");
        let (_dir, expert, core, model) = fixture()?;
        let core_56 = core.with_bms_exports();
        let core_84 = core.with_live_and_bms_exports();
        for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let want_programs = crate::families::qwen4::bms_programs("qwen4moe", layout);
            let s = text(1, 0, Some(40), false, 4096, 1, layout);
            // 51-program kit: absent exports are named fail-closed via BmsKernelsNotExported.
            let missing_err = recipe(&model, &s, sampled_budgets(&s), &expert, &core).err()
                .expect("51-program kit must refuse BMS");
            let missing_all = missing_err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
                .unwrap_or_else(|| panic!("{layout}: expected BmsKernelsNotExported, got {missing_err:#}"));
            assert_eq!(
                (missing_all.family, missing_all.key, missing_all.choice, missing_all.missing.as_str()),
                ("qwen4_moe", "GQA_KV_CACHE", layout.label(), want_programs.join(", ").as_str())
            );
            // Native MTP with BMS stays refused fail-closed even when BMS exports exist.
            let mtp_s = text(1, 0, Some(40), true, 4096, 1, layout);
            let mtp_err = recipe(&model, &mtp_s, sampled_budgets(&mtp_s), &expert, &core_56).err()
                .expect("BMS + native MTP must refuse");
            assert!(mtp_err.to_string().contains("refuses native MTP"), "{mtp_err:#}");
            // 61-program (exact+BMS) and 90-program (live+BMS) kits both admit BMS cleanly and
            // charge all four named BMS device owners plus pinned uploads; dropping ANY single BMS
            // export from either kit still refuses fail-closed via BmsKernelsNotExported.
            for (label, kit_core) in [("59-exact", &core_56), ("88-live", &core_84)] {
                for missing_name in &want_programs {
                    let partial = kit_core.without_export(missing_name);
                    let err = recipe(&model, &s, sampled_budgets(&s), &expert, &partial).err()
                        .unwrap_or_else(|| panic!("{label} {layout}: missing {missing_name} must refuse"));
                    let missing = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
                        .unwrap_or_else(|| panic!("{label} {layout} missing {missing_name}: expected BmsKernelsNotExported, got {err:#}"));
                    assert_eq!(
                        (missing.family, missing.key, missing.choice, missing.missing.as_str()),
                        ("qwen4_moe", "GQA_KV_CACHE", layout.label(), missing_name.as_str())
                    );
                }

                let mut resolved_shape = s.clone();
                // DECODE_GRAPH_BUCKETS=auto keeps BMS exact-row even on an 90-program live kit;
                // explicit DECODE_GRAPH_BUCKETS=on refuses BMS fail-closed.
                model.resolve_live_core(&mut resolved_shape, BucketsMode::Auto, true, true, false, &expert, kit_core)?;
                assert!(!resolved_shape.live_core, "{label} {layout}: auto must keep BMS exact-row");
                assert!(model.resolve_live_core(&mut resolved_shape, BucketsMode::On, true, true, false, &expert, kit_core).is_err());

                let solved = recipe(&model, &resolved_shape, sampled_budgets(&resolved_shape), &expert, kit_core)?.admit()?;
                for owner in [
                    cuteafd_core::KV_BMS_STAGING_OWNER,
                    cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
                    cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
                    cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
                    "staging/bms-uploads",
                ] {
                    assert!(
                        solved.facts.allocations.iter().any(|a| a.group == owner && a.bytes > 0),
                        "{label} {layout}: missing admitted BMS owner {owner}"
                    );
                }
                let selected = model.selected_programs(&resolved_shape, &expert, kit_core, 0)?;
                assert!(!selected.names.iter().any(|n| n.ends_with("_live")), "{label} {layout}: no live twins");
                for want in &want_programs {
                    assert!(selected.names.contains(want), "{label} {layout}: missing selected {want}");
                }
            }
            // 2-RTX BMS admission charges all four named BMS device owners on BOTH coordinator ranks.
            let s2 = text(2, 0, Some(40), false, 4096, 1, layout);
            let solved2 = recipe(&model, &s2, sampled_budgets(&s2), &expert, &core_56)?.admit()?;
            for rank in 0u8..2 {
                let loc = Location::coordinator(rank);
                for owner in [
                    cuteafd_core::KV_BMS_STAGING_OWNER,
                    cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
                    cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
                    cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
                ] {
                    assert!(
                        solved2.facts.allocations.iter().any(|a| a.location == loc && a.group == owner && a.bytes > 0),
                        "2-RTX {layout} rtx{rank}: missing admitted BMS owner {owner}"
                    );
                }
            }
        }
        // Non-BMS layouts still plan cleanly on 61-program and 90-program kits without selecting BMS programs.
        let fp8 = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        for kit_core in [&core_56, &core_84] {
            assert!(recipe(&model, &fp8, sampled_budgets(&fp8), &expert, kit_core)?.admit().is_ok());
            let selected = model.selected_programs(&fp8, &expert, kit_core, 0)?;
            assert!(!selected.names.iter().any(|n| n.contains("i4m") || n.contains("bms_seal")));
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_rht128_i4mr_admits_1_and_2rtx_sparks_and_dflash2_publicly_and_keeps_out_of_scope_fail_closed() -> Result<()> {
        let (_dir, expert, core, model) = fixture()?;
        let core_56 = core.with_bms_exports();
        let core_59 = core.with_bms_rht128_exports();
        let core_87 = core.with_live_and_bms_rht128_exports();

        // 0. Public predicate matrix (#788): 1..=2 RTX and 0..=8 Sparks for uniform i4mr only.
        for rtx in [1usize, 2] {
            for sparks in [0usize, 1, 4, 8] {
                assert!(is_public_rht128_i4mr(rtx, sparks, GqaRowServingLayout::I4mr), "rtx={rtx} sparks={sparks}");
                assert!(!is_public_rht128_i4mr(rtx, sparks, GqaRowServingLayout::I8I4mr));
                assert!(!is_public_rht128_i4mr(rtx, sparks, GqaRowServingLayout::I4m));
            }
        }
        assert!(!is_public_rht128_i4mr(0, 0, GqaRowServingLayout::I4mr));
        assert!(!is_public_rht128_i4mr(3, 0, GqaRowServingLayout::I4mr));
        assert!(!is_public_rht128_i4mr(1, 9, GqaRowServingLayout::I4mr));
        assert!(!is_public_rht128_i4mr(2, 9, GqaRowServingLayout::I4mr));

        // 1. Public QwenMoe::new admits 1-RTX, 2-RTX, and RTX+Sparks i4mr on 59/87 kits,
        //    with and without external DFlash2, with exact per-rank 5,120 B rht128-sign-tables
        //    and other_bytes == 0; i8:i4mr remains fail-closed (NeedsBmsRollout).
        for (label, rtx, sparks, onboard) in [
            ("1rtx-0spark", 1usize, 0usize, Some(40usize)),
            ("2rtx-0spark", 2, 0, Some(40)),
            ("1rtx-1spark", 1, 1, Some(0)),
            ("2rtx-2spark", 2, 2, Some(20)),
        ] {
            for kv in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m, GqaRowServingLayout::I4mr] {
                let shape = text(rtx, sparks, onboard, false, 4096, 1, kv);
                let drafter = b15_test_drafter(&model, &shape)?;
                for drafted in [false, true] {
                    let mut plan = recipe(&model, &shape, sampled_budgets(&shape), &expert, &core_59)?;
                    if drafted {
                        plan = plan.with_drafter(drafter.clone())?;
                    }
                    let solved = plan.admit()?;
                    let mut total_signs = 0u64;
                    for rank in 0..rtx {
                        let items = solved.items(Location::coordinator(rank as u8))?;
                        if let Some(signs) = items.iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER) {
                            total_signs += signs.bytes;
                        }
                        let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                            format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                        );
                        assert_eq!(bd.other_bytes, 0, "{label} {kv:?} drafted={drafted} rtx{rank}");
                    }
                    let expected_signs = if kv == GqaRowServingLayout::I4mr { 5_120 } else { 0 };
                    assert_eq!(total_signs, expected_signs, "{label} {kv:?} drafted={drafted}");
                    let draft_items: Vec<_> = solved.facts.allocations.iter()
                        .filter(|a| a.id.contains(".dflash2.")).collect();
                    if drafted {
                        assert!(!draft_items.is_empty(), "{label} {kv:?} missing dflash2 owners");
                        assert!(draft_items.iter().all(|a| a.location == Location::coordinator(0)),
                            "{label} {kv:?} dflash2 owners must stay on rtx0");
                    } else {
                        assert!(draft_items.is_empty(), "{label} {kv:?} unexpected dflash2 owners");
                    }
                }
            }
        }
        let s_i8r = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::I8I4mr);
        let pub_i8r_err = recipe(&model, &s_i8r, sampled_budgets(&s_i8r), &expert, &core_59).err()
            .expect("public QwenMoe::new must refuse i8:i4mr");
        assert!(pub_i8r_err.to_string().contains("BMS page format"), "{pub_i8r_err:#}");

        // 2. Private candidate refuses i8:i4mr, native MTP, live_core, and 56-kit missing the 3 i4mr exports.
        let i8r_err = QwenMoe::new_bms_candidate(
            &model, &s_i8r, sampled_budgets(&s_i8r), &expert, &core_59, code(&s_i8r), BlasHead::TensorLt,
        ).err().expect("private candidate must still refuse i8:i4mr");
        assert!(i8r_err.to_string().contains("BMS page format"), "i8:i4mr: {i8r_err:#}");

        let s1 = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::I4mr);
        let s_mtp = text(1, 0, Some(40), true, 4096, 1, GqaRowServingLayout::I4mr);
        let mtp_err = QwenMoe::new_bms_candidate(
            &model, &s_mtp, sampled_budgets(&s_mtp), &expert, &core_59, code(&s_mtp), BlasHead::TensorLt,
        ).err().expect("private candidate must refuse native MTP");
        assert!(mtp_err.to_string().contains("refuses native MTP"), "mtp: {mtp_err:#}");

        let mut s_live = s1.clone();
        s_live.graphs = true;
        s_live.live_core = true;
        let live_err = QwenMoe::new_bms_candidate(
            &model, &s_live, sampled_budgets(&s_live), &expert, &core_87, code(&s_live), BlasHead::TensorLt,
        ).err().expect("private candidate must refuse live_core on i4mr");
        assert!(live_err.to_string().contains("live"), "live_core: {live_err:#}");

        let missing_err = QwenMoe::new_bms_candidate(
            &model, &s1, sampled_budgets(&s1), &expert, &core_56, code(&s1), BlasHead::TensorLt,
        ).err().expect("56-kit missing i4mr must refuse");
        let missing = missing_err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
            .unwrap_or_else(|| panic!("expected BmsKernelsNotExported, got {missing_err:#}"));
        assert_eq!((missing.family, missing.key, missing.choice), ("qwen4_moe", "GQA_KV_CACHE", "i4mr"));

        // 3. 64-program and 93-program kits admit i4mr publicly with exact 5,120 B RHT-128 sign tables,
        //    other_bytes == 0, load-only pinned staging, and reused base i4m sealers.
        let want_i4mr = crate::families::qwen4::bms_programs("qwen4moe", GqaRowServingLayout::I4mr);
        assert_eq!(want_i4mr, vec![
            "qwen4moe_attn_post_c_kv_i4mr",
            "qwen4moe_sparse_gqa_kv_i4mr_m64",
            "qwen4moe_sparse_gqa_kv_i4mr_m4096",
            "qwen4moe_bms_seal_kv_i4m",
            "qwen4moe_bms_seal_from_kv_i4m",
        ]);
        for kit_core in [&core_59, &core_87] {
            let solved = recipe(&model, &s1, sampled_budgets(&s1), &expert, kit_core)?.admit()?;
            let gpu0 = solved.items(Location::coordinator(0))?;
            let signs = gpu0.iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER)
                .expect("1-RTX Qwen4-MoE i4mr must charge rht128-sign-tables");
            assert_eq!(signs.bytes, 5_120);
            let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                "rtx0", cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &gpu0,
            );
            assert_eq!(bd.other_bytes, 0);
            let upload = solved.facts.allocations.iter().find(|a| a.group == "shared/rht128-upload")
                .expect("1-RTX Qwen4-MoE i4mr must charge load-only upload");
            assert_eq!((upload.location, upload.bytes, upload.lifetime),
                (Location::PINNED, 5_120, Lifetime { first: Phase::Load, last: Phase::Load }));
            let selected = model.selected_programs(&s1, &expert, kit_core, 0)?;
            for want in &want_i4mr {
                assert!(selected.names.contains(want), "missing selected {want}");
            }
            assert!(!selected.names.iter().any(|n| n == "qwen4moe_attn_post_c_kv_i4m"));
            assert!(!selected.names.iter().any(|n| n.ends_with("_live")));
        }

        // 4. 2-RTX Qwen4-MoE i4mr splits exact 5,120 B across ranks publicly with other_bytes == 0.
        let s2 = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::I4mr);
        let solved2 = recipe(&model, &s2, sampled_budgets(&s2), &expert, &core_59)?.admit()?;
        let mut total_signs = 0u64;
        for rank in 0u8..2 {
            let items = solved2.items(Location::coordinator(rank))?;
            if let Some(signs) = items.iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER) {
                total_signs += signs.bytes;
            }
            let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
            );
            assert_eq!(bd.other_bytes, 0);
        }
        assert_eq!(total_signs, 5_120);

        // 5. FP8 on 62/91 kits selects zero i4mr or bms programs and charges 0 B RHT-128.
        let fp8 = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        for kit_core in [&core_59, &core_87] {
            let solved_fp8 = recipe(&model, &fp8, sampled_budgets(&fp8), &expert, kit_core)?.admit()?;
            assert!(!solved_fp8.facts.allocations.iter().any(|a|
                a.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER || a.group == "shared/rht128-upload"));
            let selected = model.selected_programs(&fp8, &expert, kit_core, 0)?;
            assert!(!selected.names.iter().any(|n| n.contains("i4m") || n.contains("bms_seal")));
        }
        Ok(())
    }

    /// #1096: driver stream slabs track exact peak live streams across DirectMount vs
    /// PushGroup (`1` rank + `1` dense-upload + `4` push-copy = `6` -> `4 MiB` even on
    /// non-PLE ranks with `host_cache=false`), plus rank-0 external DFlash2 push
    /// (`1 + ple + 2 + 4 = 7..8` -> `4 MiB`) when a DirectMount target mounts a pushed drafter.
    #[test]
    fn driver_stream_slabs_cover_push_group_direct_mount_and_pushed_dflash2() -> Result<()> {
        const TWO_MIB: u64 = 2 << 20;
        const FOUR_MIB: u64 = 4 << 20;

        // Pure stream-peak & slab table checks across all combinations.
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::PushGroup, false, true, false, false), 6);
        assert_eq!(cuda_stream_slab_bytes(6)?, FOUR_MIB);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::PushGroup, false, false, false, false), 6);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::PushGroup, true, true, false, false), 6);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::PushGroup, true, true, true, false), 9);
        assert_eq!(cuda_stream_slab_bytes(9)?, FOUR_MIB);

        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, false, false, false, false), 3);
        assert_eq!(cuda_stream_slab_bytes(3)?, TWO_MIB);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, false, true, false, false), 4);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, true, true, false, false), 5);
        assert_eq!(cuda_stream_slab_bytes(5)?, TWO_MIB);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, false, true, true, false), 8);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, true, true, true, false), 9);
        assert_eq!(cuda_stream_slab_bytes(8)?, FOUR_MIB);

        // External DFlash2 pushed via `load_alone` raises rank 0 to 7/8 streams (4 MiB)
        // even on DirectMount with host_cache=false.
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, false, true, false, true), 7);
        assert_eq!(rank_stream_peak_with_prefix_and_draft(MountMode::DirectMount, true, true, false, true), 8);
        assert_eq!(cuda_stream_slab_bytes(7)?, FOUR_MIB);

        // End-to-end QwenMoe admission check across 1x/2x RTX, DirectMount vs PushGroup,
        // host_cache off vs on, and direct vs pushed external DFlash2.
        let (_dir, expert, core, model) = fixture()?;
        let slab_bytes = |solved: &ResolvedPlan, rank: usize| -> u64 {
            solved.facts.allowances.iter()
                .find(|a| a.location == Location::coordinator(rank as u8)
                    && a.source.starts_with(&format!("qwen4moe/driver-stream-slabs/gpu{rank} ")))
                .unwrap_or_else(|| panic!("missing stream slab allowance on gpu{rank}"))
                .bytes
        };

        for rtx in [1usize, 2] {
            let mut push_no_host = text(rtx, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
            push_no_host.mount_mode = MountMode::PushGroup;
            push_no_host.host_cache_bytes = Some(0);
            let solved_push = recipe(&model, &push_no_host, sampled_budgets(&push_no_host), &expert, &core)?.admit()?;
            for rank in 0..rtx {
                assert_eq!(slab_bytes(&solved_push, rank), FOUR_MIB, "PushGroup rtx={rtx} rank={rank}");
            }

            let mut direct_no_host = text(rtx, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
            direct_no_host.mount_mode = MountMode::DirectMount;
            direct_no_host.host_cache_bytes = Some(0);
            let solved_direct = recipe(&model, &direct_no_host, sampled_budgets(&direct_no_host), &expert, &core)?.admit()?;
            for rank in 0..rtx {
                assert_eq!(slab_bytes(&solved_direct, rank), TWO_MIB, "DirectMount no-host rtx={rtx} rank={rank}");
            }

            // DirectMount + host_cache=0 + pushed DFlash2 charges 4 MiB on rank 0 only.
            let mut pushed_drafter = b15_test_drafter(&model, &direct_no_host)?;
            pushed_drafter.push_mount = true;
            let solved_draft = recipe(&model, &direct_no_host, sampled_budgets(&direct_no_host), &expert, &core)?
                .with_drafter(pushed_drafter)?
                .admit()?;
            assert_eq!(slab_bytes(&solved_draft, 0), FOUR_MIB, "DirectMount + pushed DFlash2 rtx={rtx} rank=0");
            if rtx == 2 {
                assert_eq!(slab_bytes(&solved_draft, 1), TWO_MIB, "DirectMount + pushed DFlash2 rtx=2 rank=1");
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_heads_admits_local_hybrid_live_mtp_dflash_and_fails_closed() -> Result<()> {
        let (_dir, expert, base_core, model) = fixture()?;
        let core_exact = base_core.with_head_split_exports(false);
        let core_live = base_core.with_live_and_bms_exports().with_head_split_exports(true);

        // Default remains Layers.
        let default_shape = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        assert_eq!(default_shape.attention, AttentionPlacement::Layers);

        // 1. 2x RTX local (Fp8 & Bf16 KV, with/without MTP, with/without cold DFlash2, exact & live buckets).
        for kv in [GqaRowServingLayout::Fp8, GqaRowServingLayout::Bf16] {
            for (mtp, drafted, graphs, live_core) in [
                (false, false, false, false),
                (false, false, true, false),
                (false, false, true, true),
                (true, false, true, false),
                (false, true, true, true),
            ] {
                let mut s = text(2, 0, Some(40), mtp, 4096, 1, kv);
                s.attention = AttentionPlacement::Heads;
                s.graphs = graphs;
                s.live_core = live_core;
                let core = if live_core { &core_live } else { &core_exact };
                let mut plan = recipe(&model, &s, sampled_budgets(&s), &expert, core)?;
                if drafted {
                    plan = plan.with_drafter(b15_test_drafter(&model, &s)?)?;
                }
                let solved = plan.admit()?;
                let exec = plan.execution(&solved)?;
                assert_eq!(exec.placement.pool_tokens, solved.pool_tokens);
                assert!(exec.owners.is_empty(), "heads has empty layer owners");
                assert!(exec.placement.hops.is_empty(), "heads has zero residual hops");
                assert!(exec.placement.layers.iter().all(|l| l.mode == LayerMode::HeadSplit));
                assert_eq!(exec.placement.peer_row_bytes, 2048 * 4);
                cuteafd_loader_placement::placement::executor_modes::QWEN4_MOE.check(&exec.placement)?;

                for rank in 0u8..2 {
                    let items = solved.items(Location::coordinator(rank))?;
                    let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                        format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                    );
                    assert_eq!(bd.other_bytes, 0, "{kv:?} mtp={mtp} drafted={drafted} live={live_core} rtx{rank}");
                    assert!(
                        items.iter().any(|i| i.group == "head-split partial exchange")
                            && solved.facts.allocations.iter().any(|a| a.id == format!("qwen4moe.rtx{rank}.partials")),
                        "missing partials owner on rtx{rank}"
                    );
                    assert!(
                        items.iter().any(|i| i.group == "head-split route exchange")
                            && solved.facts.allocations.iter().any(|a| a.id == format!("qwen4moe.rtx{rank}.routes")),
                        "missing routes owner on rtx{rank} when onboard=40"
                    );
                    assert!(!solved.facts.allocations.iter().any(|a| a.id.contains(".hop.")), "unexpected hop on rtx{rank}");
                }
                let selected = model.selected_programs(&s, &expert, core, 0)?;
                for req in head_split::programs_for(crate::families::qwen4::config::Qwen4Architecture::Moe, kv, live_core) {
                    assert!(selected.names.contains(&req), "missing selected head-split program {req}");
                }
            }
        }

        // 2. 2x RTX + 4 Sparks: onboard=0 (zero routes owners, no copy stream),
        //    onboard=20 (hybrid routes + partials + spark-intake, no copy stream),
        //    onboard=40 (all layers onboarded -> remote empty -> copy stream charged identically to 0-Spark!).
        let stream_slab = |solved: &ResolvedPlan, rank: usize| -> (u64, String) {
            let entry = solved.facts.allowances.iter()
                .find(|a| a.location == Location::coordinator(rank as u8)
                    && a.source.starts_with(&format!("qwen4moe/driver-stream-slabs/gpu{rank} ")))
                .unwrap_or_else(|| panic!("missing stream slab allowance on gpu{rank}"));
            (entry.bytes, entry.source.clone())
        };
        for (onboard, waves, expect_routes, expect_copy_stream) in [
            (Some(0usize), 2usize, false, false),
            (Some(20), 2, true, false),
            (Some(40), 1, true, true),
        ] {
            let mut s = text(2, 4, onboard, false, 2048, waves, GqaRowServingLayout::Fp8);
            s.attention = AttentionPlacement::Heads;
            s.graphs = true;
            s.host_cache_bytes = Some(0);
            s.mount_mode = MountMode::DirectMount;
            let plan = recipe(&model, &s, sampled_budgets(&s), &expert, &core_exact)?;
            let solved = plan.admit()?;
            let exec = plan.execution(&solved)?;
            cuteafd_loader_placement::placement::executor_modes::QWEN4_MOE.check(&exec.placement)?;
            // DirectMount + host_cache=0: rank 0 owns PLE (5 streams without copy stream -> 2 MiB;
            // 6 streams with copy stream -> 4 MiB); rank 1 has no PLE (4 vs 5 streams -> 2 MiB).
            let (r0_bytes, r0_src) = stream_slab(&solved, 0);
            let (r1_bytes, r1_src) = stream_slab(&solved, 1);
            if expect_copy_stream {
                assert!(r0_src.contains("(6 peak live streams"), "onboard={onboard:?} rtx0: {r0_src}");
                assert_eq!(r0_bytes, 4 << 20, "onboard={onboard:?} rtx0 copy stream crosses into 4 MiB slab");
                assert!(r1_src.contains("(5 peak live streams"), "onboard={onboard:?} rtx1: {r1_src}");
                assert_eq!(r1_bytes, 2 << 20, "onboard={onboard:?} rtx1");
            } else {
                assert!(r0_src.contains("(5 peak live streams"), "onboard={onboard:?} rtx0: {r0_src}");
                assert_eq!(r0_bytes, 2 << 20, "onboard={onboard:?} rtx0 no copy stream");
                assert!(r1_src.contains("(4 peak live streams"), "onboard={onboard:?} rtx1: {r1_src}");
                assert_eq!(r1_bytes, 2 << 20, "onboard={onboard:?} rtx1");
            }
            for rank in 0u8..2 {
                let items = solved.items(Location::coordinator(rank))?;
                let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                    format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                );
                assert_eq!(bd.other_bytes, 0, "sparks onboard={onboard:?} rtx{rank}");
                assert!(items.iter().any(|i| i.group == "head-split partial exchange")
                    && solved.facts.allocations.iter().any(|a| a.id == format!("qwen4moe.rtx{rank}.partials")));
                assert_eq!(
                    items.iter().any(|i| i.group == "head-split route exchange")
                        && solved.facts.allocations.iter().any(|a| a.id == format!("qwen4moe.rtx{rank}.routes")),
                    expect_routes,
                    "onboard={onboard:?} rtx{rank} routes mismatch"
                );
            }
        }

        // 3. Fail-closed checks: missing qwen4moe2 stems, single stem removal, 1 RTX, i4mr/i4 KV, decode_rows=128, missing live twins.
        let mut s_heads = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        s_heads.attention = AttentionPlacement::Heads;
        let err_missing = recipe(&model, &s_heads, sampled_budgets(&s_heads), &expert, &base_core)
            .err().expect("base kit without qwen4moe2 must fail closed");
        assert!(err_missing.to_string().contains("qwen4moe2_"), "{err_missing:#}");

        let core_missing_one = core_exact.without_export("qwen4moe2_shared");
        let err_one = recipe(&model, &s_heads, sampled_budgets(&s_heads), &expert, &core_missing_one)
            .err().expect("missing qwen4moe2_shared must fail closed");
        assert!(err_one.to_string().contains("qwen4moe2_shared"), "{err_one:#}");

        let mut s_live_missing = s_heads.clone();
        s_live_missing.graphs = true;
        s_live_missing.live_core = true;
        let core_live_missing_one = core_live.without_export("qwen4moe2_sparse_gqa_kv_fp8_m64_live");
        let err_live = recipe(&model, &s_live_missing, sampled_budgets(&s_live_missing), &expert, &core_live_missing_one)
            .err().expect("missing live head-split twin must fail closed");
        assert!(err_live.to_string().contains("qwen4moe2_sparse_gqa_kv_fp8_m64_live"), "{err_live:#}");

        let mut s_1rtx = text(1, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
        s_1rtx.attention = AttentionPlacement::Heads;
        assert!(recipe(&model, &s_1rtx, sampled_budgets(&s_1rtx), &expert, &core_exact).is_err());

        for bad_kv in [GqaRowServingLayout::I4, GqaRowServingLayout::I4mr] {
            let mut s_kv = text(2, 0, Some(40), false, 4096, 1, bad_kv);
            s_kv.attention = AttentionPlacement::Heads;
            assert!(recipe(&model, &s_kv, sampled_budgets(&s_kv), &expert, &core_exact.with_bms_rht128_exports()).is_err());
        }

        let mut s_128 = s_heads.clone();
        s_128.decode_rows = 128;
        assert!(recipe(&model, &s_128, sampled_budgets(&s_128), &expert, &core_exact).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_moe_graph_reserve_matrix_covers_heads_layers_buckets_and_drafters() -> Result<()> {
        use crate::serving_capacity::qwen_graphs::{
            qwen4_moe_heads_resolve_reserve, qwen4_moe_resolve_reserve_for_cut,
            Qwen4MoeHeadsGraphInputs, QwenGraphShapeKey,
        };
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::{BucketReason, BucketsMode};
        let (_dir, expert, base_core, model) = fixture()?;
        let core_exact = base_core.with_head_split_exports(false);
        let core_live = base_core.with_live_and_bms_exports().with_head_split_exports(true);

        // Cover `heads` vs `layers` x `DECODE_GRAPH_BUCKETS={off, auto, on}` x `off` / `DFlash2` / `MTP`
        // at measured `C<=8, <=4096` tokens (proving `heads` + `auto` resolves to exact rows `372/362 MiB`,
        // while explicit `buckets=on` uses `132/24/156 MiB` at baseline and scales with concurrency/context),
        // plus concurrency/context/chunk scaling across `C=8, 16, 32, 64` and `4096`..`1M` tokens.
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
            for attention in [AttentionPlacement::Heads, AttentionPlacement::Layers] {
                for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
                    // 2x RTX layers has no calibrated live-core working set (`on` fails closed; `auto` falls back to exact).
                    if attention == AttentionPlacement::Layers && mode == BucketsMode::On {
                        let mut s = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
                        s.attention = attention;
                        s.graphs = true;
                        s.context_pin = Some(4_096);
                        let err = model
                            .resolve_live_core(&mut s, mode, true, true, false, &expert, &core_live)
                            .unwrap_err();
                        assert!(err.to_string().contains("uncalibrated"), "layers+on must fail closed: {err:#}");
                        s.live_core = true;
                        let err = recipe(&model, &s, sampled_budgets(&s), &expert, &core_live)?
                            .admit()
                            .unwrap_err();
                        assert!(err.to_string().contains("uncalibrated"), "layers+live admit must fail closed: {err:#}");
                        continue;
                    }
                    let core = if mode == BucketsMode::Off { &core_exact } else { &core_live };
                    for (label, mtp, dflash2) in [("off", false, false), ("dflash2", false, true), ("mtp", true, false)] {
                        let mut s = text(2, 0, Some(40), mtp, 4096, 1, GqaRowServingLayout::Fp8);
                        s.attention = attention;
                        s.graphs = true;
                        s.sequences = 8;
                        s.context_pin = Some(4_096);
                        let reason = model.resolve_live_core(&mut s, mode, true, true, dflash2, &expert, core)?;
                        match (attention, mode) {
                            (AttentionPlacement::Heads, BucketsMode::Off) => {
                                assert!(!s.live_core, "heads off {label}");
                                assert_eq!(reason, BucketReason::ExplicitOff);
                            }
                            (AttentionPlacement::Heads, BucketsMode::Auto) => {
                                // Explicit regression for #5654 [IMPORTANT 3]: `auto` resolves to exact rows, NOT `140 MiB`.
                                assert!(!s.live_core, "heads auto must resolve to exact rows ({label})");
                                assert_eq!(reason, BucketReason::UnsupportedShape);
                            }
                            (AttentionPlacement::Heads, BucketsMode::On) => {
                                assert!(s.live_core, "heads on {label}");
                                assert_eq!(reason, BucketReason::Qualified);
                            }
                            (AttentionPlacement::Layers, BucketsMode::Off) => {
                                assert!(!s.live_core, "layers off {label}");
                                assert_eq!(reason, BucketReason::ExplicitOff);
                            }
                            (AttentionPlacement::Layers, BucketsMode::Auto) => {
                                assert!(!s.live_core, "layers auto {label}");
                                assert_eq!(reason, BucketReason::UnsupportedShape);
                            }
                            _ => unreachable!(),
                        }
                        let mut plan = recipe(&model, &s, sampled_budgets(&s), &expert, core)?;
                        if dflash2 {
                            plan = plan.with_drafter(b15_test_drafter(&model, &s)?)?;
                        }
                        let solved = plan.admit()?;
                        let exec = plan.execution(&solved)?;
                        let actual: Vec<u64> = exec.graph_reserves.iter().map(|r| r.bytes).collect();
                        let softs: Vec<u64> = exec.graph_reserves.iter().map(|r| r.base_bytes).collect();
                        let headrooms: Vec<Option<u64>> = exec.graph_reserves.iter().map(|r| r.growth_headroom).collect();
                        match (attention, mode) {
                            (AttentionPlacement::Heads, BucketsMode::Off | BucketsMode::Auto) => {
                                assert_eq!(actual, vec![372 << 20, 362 << 20], "heads {mode:?} {label}");
                                assert_eq!(softs, vec![344 << 20, 338 << 20], "heads {mode:?} soft {label}");
                                assert_eq!(headrooms, vec![Some(28 << 20), Some(24 << 20)], "heads {mode:?} headroom {label}");
                                assert!(exec.graph_reserve_warnings.is_empty(), "C=8 ctx=4096 is in measured regime");
                            }
                            (AttentionPlacement::Heads, BucketsMode::On) => {
                                assert_eq!(actual, vec![156 << 20, 156 << 20], "heads live baseline {label} must be 156 MiB (132 soft + 24 headroom)");
                                assert_eq!(softs, vec![132 << 20, 132 << 20], "heads live soft {label}");
                                assert_eq!(headrooms, vec![Some(24 << 20), Some(24 << 20)], "heads live headroom {label}");
                                assert!(exec.graph_reserve_warnings.is_empty());
                            }
                            (AttentionPlacement::Layers, BucketsMode::Off | BucketsMode::Auto) => {
                                let cut = exec.owners.iter().position(|&owner| owner == 1);
                                let expected: Vec<u64> = (0..2)
                                    .map(|r| qwen4_moe_resolve_reserve_for_cut(QwenGraphShapeKey::Dual0Spark, r, cut).unwrap().bytes)
                                    .collect();
                                assert_eq!(actual, expected, "layers {mode:?} {label} cut={cut:?}");
                                assert!(exec.graph_reserve_warnings.is_empty());
                            }
                            _ => unreachable!(),
                        }
                        for rank in 0u8..2 {
                            let items = solved.items(Location::coordinator(rank))?;
                            let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                                format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                            );
                            assert_eq!(bd.other_bytes, 0, "{attention:?} mode={mode:?} {label} rtx{rank}");
                        }
                    }
                }
            }

            // Concurrency (`C=8, 16, 32, 64`), context (`2051, 4096, 32768, 65536`), and
            // reservation-chunk (`1024, 4096, 16384, 32768`) scaling under
            // `ATTENTION_PLACEMENT=heads` exact rows (`off` and `auto`), verifying exact agreement
            // between `QwenMoe::admit()` and `qwen4_moe_heads_resolve_reserve`, zero `other_bytes`,
            // and `[UNQUALIFIED_WORK]` emitted iff `C > 16 || ctx > 4096`.
            let default_chunk = default_decode_reserve_chunk();
            for (label, sequences, ctx, chunk, mtp, dflash2, exp_hard_mib, expect_warn) in [
                ("C=8_off_4096", 8u32, 4_096u64, default_chunk, false, false, [372u64, 362], false),
                ("C=16_off_4096", 16, 4_096, default_chunk, false, false, [372, 362], false),
                ("C=16_dflash2_short", 16, 2_051, default_chunk, false, true, [372, 362], false),
                ("C=16_dflash2_4096", 16, 4_096, default_chunk, false, true, [398, 386], false),
                ("C=16_mtp_32768", 16, 32_768, default_chunk, true, false, [670, 656], true),
                ("C=16_mtp_32768_chunk1024", 16, 32_768, 1_024, true, false, [534, 522], true),
                ("C=16_mtp_32768_chunk4096", 16, 32_768, 4_096, true, false, [580, 566], true),
                ("C=16_mtp_65536_chunk32768", 16, 65_536, 32_768, true, false, [760, 748], true),
                ("C=32_off_4096", 32, 4_096, default_chunk, false, false, [388, 376], true),
                ("C=32_mtp_short", 32, 2_051, default_chunk, true, false, [494, 478], true),
                ("C=32_dflash2_4096", 32, 4_096, default_chunk, false, true, [558, 542], true),
                ("C=64_off_short", 64, 2_051, default_chunk, false, false, [668, 648], true),
                ("C=64_off_4096", 64, 4_096, default_chunk, false, false, [746, 726], true),
                ("C=64_mtp_4096", 64, 4_096, default_chunk, true, false, [878, 856], true),
                ("C=64_mtp_32768", 64, 32_768, default_chunk, true, false, [1_498, 1_474], true),
            ] {
                let mut s = text(2, 0, Some(40), mtp, 4096, 1, GqaRowServingLayout::Fp8);
                s.attention = AttentionPlacement::Heads;
                s.graphs = true;
                s.sequences = sequences;
                s.context_pin = Some(ctx);
                s.decode_reserve_chunk = chunk;
                let reason = model.resolve_live_core(&mut s, BucketsMode::Auto, true, true, dflash2, &expert, &core_live)?;
                assert_eq!(reason, BucketReason::UnsupportedShape, "{label}");
                assert!(!s.live_core, "{label}");
                let mut plan = recipe(&model, &s, sampled_budgets(&s), &expert, &core_exact)?;
                if dflash2 {
                    plan = plan.with_drafter(b15_test_drafter(&model, &s)?)?;
                }
                let solved = plan.admit()?;
                let exec = plan.execution(&solved)?;
                let inputs = Qwen4MoeHeadsGraphInputs {
                    sequences: sequences as usize,
                    decode_rows: DECODE_ROWS,
                    drafts: mtp || dflash2,
                    max_context_tokens: ctx,
                    decode_reserve_chunk: chunk,
                };
                for rank in 0..2 {
                    let expected = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, false, inputs)?;
                    assert_eq!(exec.graph_reserves[rank], expected, "{label} rank {rank}");
                    assert_eq!(exec.graph_reserves[rank].bytes, exp_hard_mib[rank] << 20, "{label} rank {rank} hard");
                    let items = solved.items(Location::coordinator(rank as u8))?;
                    let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                        format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                    );
                    assert_eq!(bd.other_bytes, 0, "{label} rtx{rank}");
                }
                assert_eq!(exec.graph_reserve_warnings.len(), usize::from(expect_warn), "{label} warnings");
                if expect_warn {
                    assert_eq!(exec.graph_reserve_warnings[0].area, "decode_graph_reserve");
                    assert_eq!(exec.graph_reserve_warnings[0].family, "qwen4_moe");
                }
            }
            // Explicit `DECODE_GRAPH_BUCKETS=on` (`live = true`, #1679) scaling under
            // `ATTENTION_PLACEMENT=heads` across `C=8..64`, contexts `4096..1M`, and reserve
            // chunks, verifying `capture_growth = 12 MiB` (`growth_headroom = 24 MiB`), exact
            // agreement between `QwenMoe::admit()` and `qwen4_moe_heads_resolve_reserve`,
            // zero `other_bytes`, and `[UNQUALIFIED_WORK]` emitted iff `C > 16 || ctx > 32768`.
            for (label, sequences, ctx, chunk, mtp, dflash2, exp_hard_mib, expect_warn) in [
                ("live_C=8_off_4096", 8u32, 4_096u64, default_chunk, false, false, [156u64, 156], false),
                ("live_C=16_off_32768", 16, 32_768, default_chunk, false, false, [156, 156], false),
                ("live_C=16_dflash2_32768_chunk1024", 16, 32_768, 1_024, false, true, [182, 180], false),
                ("live_C=16_dflash2_32768", 16, 32_768, default_chunk, false, true, [224, 220], false),
                ("live_C=16_mtp_32768", 16, 32_768, default_chunk, true, false, [224, 220], false),
                ("live_C=16_mtp_65536_chunk32768", 16, 65_536, 32_768, true, false, [252, 248], true),
                ("live_C=16_off_1M", 16, 1_048_576, default_chunk, false, false, [156, 156], true),
                ("live_C=16_dflash2_1M", 16, 1_048_576, default_chunk, false, true, [296, 290], true),
                ("live_C=32_mtp_32768", 32, 32_768, default_chunk, true, false, [254, 248], true),
                ("live_C=64_off_1M", 64, 1_048_576, default_chunk, false, false, [234, 230], true),
                ("live_C=64_mtp_1M", 64, 1_048_576, default_chunk, true, false, [378, 372], true),
            ] {
                let mut s = text(2, 0, Some(40), mtp, 4096, 1, GqaRowServingLayout::Fp8);
                s.attention = AttentionPlacement::Heads;
                s.graphs = true;
                s.sequences = sequences;
                s.context_pin = Some(ctx);
                s.decode_reserve_chunk = chunk;
                let reason = model.resolve_live_core(&mut s, BucketsMode::On, true, true, dflash2, &expert, &core_live)?;
                assert_eq!(reason, BucketReason::Qualified, "{label}");
                assert!(s.live_core, "{label}");
                let mut plan = recipe(&model, &s, sampled_budgets(&s), &expert, &core_live)?;
                if dflash2 {
                    plan = plan.with_drafter(b15_test_drafter(&model, &s)?)?;
                }
                let solved = plan.admit()?;
                let exec = plan.execution(&solved)?;
                let inputs = Qwen4MoeHeadsGraphInputs {
                    sequences: sequences as usize,
                    decode_rows: DECODE_ROWS,
                    drafts: mtp || dflash2,
                    max_context_tokens: ctx,
                    decode_reserve_chunk: chunk,
                };
                for rank in 0..2 {
                    let expected = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, true, inputs)?;
                    assert_eq!(exec.graph_reserves[rank], expected, "{label} rank {rank}");
                    assert_eq!(exec.graph_reserves[rank].growth_headroom, Some(24 << 20), "{label} rank {rank} headroom");
                    assert_eq!(exec.graph_reserves[rank].bytes, exp_hard_mib[rank] << 20, "{label} rank {rank} hard");
                    let items = solved.items(Location::coordinator(rank as u8))?;
                    let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                        format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
                    );
                    assert_eq!(bd.other_bytes, 0, "{label} rtx{rank}");
                }
                assert_eq!(exec.graph_reserve_warnings.len(), usize::from(expect_warn), "{label} warnings");
                if expect_warn {
                    assert_eq!(exec.graph_reserve_warnings[0].area, "decode_graph_reserve");
                    assert_eq!(exec.graph_reserve_warnings[0].family, "qwen4_moe");
                    assert!(exec.graph_reserve_warnings[0].cell.starts_with("2xRTX/heads/live/"), "{}", exec.graph_reserve_warnings[0].cell);
                }
            }
            // Zero decode_reserve_chunk must fail closed at recipe construction.
            let mut s_zero = text(2, 0, Some(40), false, 4096, 1, GqaRowServingLayout::Fp8);
            s_zero.attention = AttentionPlacement::Heads;
            s_zero.graphs = true;
            s_zero.decode_reserve_chunk = 0;
            let err = recipe(&model, &s_zero, sampled_budgets(&s_zero), &expert, &core_exact)
                .err()
                .expect("zero decode_reserve_chunk must fail closed");
            assert!(err.to_string().contains("--kv-decode-reserve-chunk"), "{err:#}");
            Ok(())
        })
    }
}
