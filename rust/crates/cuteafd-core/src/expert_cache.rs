//! Shared deterministic startup fill planner and exact named ledger accounting
//! for the unidirectional RTX expert cache arena (`#1520` Step 2 — R2.1 Final Lock).
//!
//! Pure, checked-`u64` arithmetic shared by placement solvers, loaders, and
//! SparkNest push builders:
//! - Default mode is [`ExpertSwapBoundary::Off`], leaving v10 whole-layer
//!   onboarding 100% bit-identical.
//! - [`ExpertSwapBoundary::Static`] fills card budget `S` across the `L - P`
//!   non-pinned remote layers in deterministic bottom-up priority order
//!   (priority layers such as GLM-5.4 looped layers or V4.1 encoder layers first,
//!   then remaining routed layers bottom-up), capping each layer to [`local_slot_cap`]
//!   slots (`descriptor_bits = 9`, zero `b12x` ABI change).
//! - Any layer whose table reaches `resident_count == E` automatically sets
//!   `skip_spark_wave = true`, whether whole-pinned in `P` or filled in `S`.
//! - When `P == 0 && S > 0`, card expert execution workspace is explicitly
//!   charged under [`OWNER_EXEC_WORKSPACE`] so zero hidden bytes escape
//!   `memory_report::reconcile` (`other_bytes == 0`).

use crate::memory_layout::{Basis, Category, Item};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

pub mod backing;

/// Environment / config key controlling expert cache residency mode (`#1520` §5.2).
pub const EXPERT_SWAP_BOUNDARY_KEY: &str = "EXPERT_SWAP_BOUNDARY";

/// Environment key: whose turn an expert held on both sides is in a prefill wave (#1645).
pub const EXPERT_PREFILL_ON_CARD_KEY: &str = "EXPERT_PREFILL_ON_CARD";

/// Compact v1 local slot quota of a layer that leaves experts to the Sparks (`descriptor_bits = 9`,
/// `SLOT_ABI_VERSION = 1`, zero SparkInfer / `b12x` ABI changes).
pub const V1_MAX_LOCAL_SLOTS_PER_LAYER: usize = 511;

/// The most local slots of a layer with every expert on the card. Its maps are those of a pinned layer, and their slot
/// words number 512 slots.
pub const V1_MAX_COMPLETE_LAYER_SLOTS: usize = 1 << 9;

/// The most local slots of a layer with `experts`: all of them if the card can hold it whole, otherwise the quota of a
/// partial layer.
pub const fn local_slot_cap(experts: usize) -> usize {
    if experts <= V1_MAX_COMPLETE_LAYER_SLOTS { experts } else { V1_MAX_LOCAL_SLOTS_PER_LAYER }
}

/// Preplanned card cache arena alignment granularity (`#1520` §2.1: 2 MiB).
pub const CACHE_ARENA_ALIGNMENT_BYTES: u64 = 2 << 20;

/// Exact named ledger owners (`#1520` §2.1, `other_bytes == 0`).
pub const OWNER_CACHE_ARENA: &str = "experts/cache-arena";
pub const OWNER_ROTATIONS: &str = "experts/rotations";
pub const OWNER_LANE_META: &str = "experts/lane-meta";
pub const OWNER_SPLIT_WORK: &str = "experts/split-work";
pub const OWNER_EXEC_WORKSPACE: &str = "experts/exec-workspace";
pub const OWNER_LANE_META_STAGE: &str = "experts/lane-meta-stage";
pub const OWNER_PULL_AREA: &str = "experts/pull-area";
pub const OWNER_WRITEBACK_AREA: &str = "experts/writeback-area";
pub const OWNER_WRITEBACK_WORDS: &str = "experts/writeback-words";
pub const OWNER_PULL_WORDS: &str = "experts/pull-words";
pub const OWNER_SPARK_RESIDENT: &str = "experts/resident";

/// Default per-pool staging slack slots reserved for lossless online step-boundary swaps (`#1520` §2.3).
pub const DEFAULT_ONLINE_K_STAGE: usize = 2;
/// Default concurrent `#1518` pull staging slots in the card's registered `experts/pull-area`.
pub const DEFAULT_PULL_STAGING_SLOTS: usize = 4;
/// Spark-side `#1518` expert export ring arena size (`pull_ring::ARENA` = 8 MiB).
pub const EXPERT_EXPORT_RING_ARENA_BYTES: u64 = 8 << 20;
/// Registered host status words per Spark rank (`pull_link::RANK_WORDS = HEAD_WORDS + 3 = 79`).
pub const PULL_STATUS_RANK_WORDS: usize = 79;
/// Alignment granularity (bytes) for each staging slot inside `experts/pull-area`.
pub const PULL_STAGING_SLOT_ALIGN_BYTES: u64 = 4096;
/// Non-blocking step-event and host metadata staging ring depth for online step-boundary swaps.
pub const ONLINE_STEP_EVENT_RING: usize = 8;

/// High-priority tier (looped layers on GLM-5.4, encoder layers on DeepSeek V4.1).
pub const PRIORITY_TIER_HIGH: u8 = 0;
/// Standard routed layer tier (filled bottom-up after high-priority layers).
pub const PRIORITY_TIER_STANDARD: u8 = 1;

/// Residency boundary mode (`#1520` §5.2). Default is [`Self::Off`] so v10
/// placement, owners, compiled programs, and CUDA graphs stay 100% bit-identical.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertSwapBoundary {
    /// Default v10 behavior: whole-layer onboarding only; zero partial-layer cache.
    #[default]
    Off,
    /// Step 2 (#1520): deterministic SparkNest startup fill, 0 online swaps, 100% bitwise.
    Static,
    /// Step 3 (#1520, gated behind Step 1 replay): step-boundary per-lane stream-ordered swaps.
    On,
}

impl ExpertSwapBoundary {
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn is_static(self) -> bool {
        matches!(self, Self::Static)
    }

    pub const fn is_online(self) -> bool {
        matches!(self, Self::On)
    }
}

impl fmt::Display for ExpertSwapBoundary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Static => f.write_str("static"),
            Self::On => f.write_str("on"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unsupported {EXPERT_SWAP_BOUNDARY_KEY}={0:?}; expected off, static, or on")]
pub struct ExpertSwapBoundaryError(pub String);

impl FromStr for ExpertSwapBoundary {
    type Err = ExpertSwapBoundaryError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "static" => Ok(Self::Static),
            "on" => Ok(Self::On),
            other => Err(ExpertSwapBoundaryError(other.to_owned())),
        }
    }
}

/// Which experts of partially cached layers the card computes in prefill, when a Spark holds them too (#1645).
/// Decode always takes the card's copy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertPrefillOnCard {
    /// The Sparks compute the whole prefill wave of such a layer.
    #[default]
    None,
    /// The card computes every expert it holds, the Sparks the others.
    All,
}

impl fmt::Display for ExpertPrefillOnCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::All => "all",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unsupported {EXPERT_PREFILL_ON_CARD_KEY}={0:?}; expected none or all")]
pub struct ExpertPrefillOnCardError(pub String);

/// Spark-side expert pool completeness mode (`#1564` / `#1657`).
///
/// Serving admits only [`Self::Complete`] until card-to-Spark return is qualified.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SparkPoolMode {
    /// Every Spark-backed remote layer holds 100% of experts (`spark_resident` = all-1s).
    #[default]
    Complete,
    /// Host startup planning only. Never accept this mode from a serialized plan.
    #[serde(skip)]
    Capped,
}

impl SparkPoolMode {
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }
}

impl fmt::Display for SparkPoolMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Complete => f.write_str("complete"),
            Self::Capped => f.write_str("capped"),
        }
    }
}

impl FromStr for ExpertPrefillOnCard {
    type Err = ExpertPrefillOnCardError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "all" => Ok(Self::All),
            other => Err(ExpertPrefillOnCardError(other.to_owned())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExpertCacheError {
    #[error("expert cache arithmetic overflow while computing {0}")]
    Overflow(&'static str),
    #[error("invalid expert cache specification: {0}")]
    Invalid(String),
}

/// Planar projection kind within a routed expert (`#1520` §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlanarProjectionKind {
    Gate,
    Up,
    Down,
}

impl PlanarProjectionKind {
    pub const fn slot(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }
}

/// Key identifying one planar fixed-stride pool: `(projection_kind, code_marker)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PlanarPoolKey {
    pub projection: PlanarProjectionKind,
    pub code_marker: u32,
}

mod planar_pool_map {
    use super::PlanarPoolKey;
    use serde::{de::DeserializeOwned, de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    #[derive(Serialize, Deserialize)]
    struct Entry<V> {
        key: PlanarPoolKey,
        value: V,
    }

    pub fn serialize<V: Serialize, S: Serializer>(
        map: &BTreeMap<PlanarPoolKey, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let entries: Vec<Entry<&V>> = map.iter().map(|(&key, value)| Entry { key, value }).collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, V: DeserializeOwned, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<PlanarPoolKey, V>, D::Error> {
        let entries = Vec::<Entry<V>>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for entry in entries {
            if map.insert(entry.key, entry.value).is_some() {
                return Err(D::Error::custom(format!(
                    "duplicate planar pool key ({:?}, {})",
                    entry.key.projection, entry.key.code_marker
                )));
            }
        }
        Ok(map)
    }
}

/// Exact checked byte size of one expert's weight tiles + row scales in a planar pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanarProjectionCost {
    pub projection: PlanarProjectionKind,
    pub code_marker: u32,
    pub slot_bytes: u64,
}

/// Per-expert planar projection costs inside one routed layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupExpertSpec {
    pub expert_id: usize,
    pub projections: Vec<PlanarProjectionCost>,
}

/// Deterministic startup fill input specification for one routed MoE layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupLayerSpec {
    /// Physical layer index in the model.
    pub layer_id: usize,
    /// Priority tier (`0` = looped/encoder priority layers; `1` = standard routed layers).
    /// Within each tier, layers fill bottom-up (ascending `layer_id`).
    pub priority_tier: u8,
    /// `true` iff this layer belongs to the whole-pinned set `P` (`P_min` forced by Spark RAM
    /// or explicit `Pin::Exact(P)`). Whole-pinned layers remain complete, immutable, and
    /// excluded from `S` and from Spark backing.
    pub pinned_whole: bool,
    /// `true` for gated MLP (`gate`, `up`, `down`), `false` for ungated (`up`, `down`).
    pub gated: bool,
    /// Expert-indexed rotation table bytes (`suh`/`svh`/`intermediate_rotations`) charged
    /// under `experts/rotations` when this remote layer receives at least one cached slot.
    pub rotation_bytes: u64,
    /// Per-layer fixed descriptor/scale/header/guard/alignment overhead charged inside
    /// `experts/cache-arena` when this remote layer receives at least one cached slot.
    pub per_layer_fixed_bytes: u64,
    /// Contiguous expert specs `0..E` for this layer.
    pub experts: Vec<StartupExpertSpec>,
}

/// Card budget and geometry inputs for the deterministic startup fill planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupFillBudget {
    pub boundary: ExpertSwapBoundary,
    /// Remaining card VRAM budget `S` available for static expert caching.
    pub cache_bytes: u64,
    /// Maximum resident local slots per layer/pool, up to [`V1_MAX_COMPLETE_LAYER_SLOTS`]. No layer gets more than its
    /// [`local_slot_cap`].
    pub per_layer_local_cap: usize,
    /// Alignment granularity for `experts/cache-arena` (2 MiB in production).
    pub arena_alignment_bytes: u64,
    /// Card expert execution workspace (`scratch + output + TP2 routes if any`), charged
    /// under `experts/exec-workspace` whenever `P == 0 && S > 0`.
    pub exec_workspace_bytes: u64,
    /// Decode lanes owning fixed device metadata tables (`experts/lane-meta`) and pinned
    /// host staging mirrors (`experts/lane-meta-stage`).
    pub decode_lanes: usize,
    /// Per-lane route split/mask/combine scratch (`experts/split-work`), charged whenever
    /// any remote layer is partially cached.
    pub split_work_bytes: u64,
}

/// Number of `u64` words required to store an `E`-expert residency bitset (`ceil(E / 64)`).
pub const fn resident_bitset_words(experts: usize) -> usize {
    experts.div_ceil(64)
}

/// Build the exact `ceil(E / 64)`-word residency bitset representing 100% Spark residency
/// (`0..experts`, with trailing unused bits above `experts` strictly zeroed; `#1657` / `#1564` seam).
pub fn build_complete_spark_resident_bitset(experts: usize) -> Result<Vec<u64>, ExpertCacheError> {
    if experts == 0 {
        return Err(ExpertCacheError::Invalid(
            "layer must have > 0 experts".into(),
        ));
    }
    let words = resident_bitset_words(experts);
    let mut out = vec![u64::MAX; words];
    let rem = experts % 64;
    if rem != 0 {
        out[words - 1] = (1u64 << rem) - 1;
    }
    Ok(out)
}

/// Build the exact `ceil(E / 64)`-word residency bitset for sorted unique `resident` expert IDs.
pub fn build_resident_bitset(
    experts: usize,
    resident: &[usize],
) -> Result<Vec<u64>, ExpertCacheError> {
    if experts == 0 {
        return Err(ExpertCacheError::Invalid("layer must have > 0 experts".into()));
    }
    let mut words = vec![0u64; resident_bitset_words(experts)];
    let mut prev: Option<usize> = None;
    for &expert in resident {
        if expert >= experts {
            return Err(ExpertCacheError::Invalid(format!(
                "resident expert {expert} >= total experts {experts}"
            )));
        }
        if prev.is_some_and(|p| expert <= p) {
            return Err(ExpertCacheError::Invalid(format!(
                "resident experts must be strictly sorted and unique (got {expert} after {:?})",
                prev
            )));
        }
        prev = Some(expert);
        words[expert / 64] |= 1u64 << (expert % 64);
    }
    Ok(words)
}

/// Exact device bytes for one lane's fixed metadata table for one remote layer (`#1520` §2.1):
/// `descriptor_map[3 * E]` (`i32`) + `resident_bitset[ceil(E / 64)]` (`u64`).
pub fn lane_meta_table_bytes(experts: usize) -> Option<u64> {
    let desc = (experts as u64).checked_mul(3)?.checked_mul(4)?;
    let bits = (resident_bitset_words(experts) as u64).checked_mul(8)?;
    desc.checked_add(bits)
}

/// Exact device bytes for per-lane split buffers (`#1520` §2.1):
/// `rtx_ids[M, K]` (`i32`) + `cold_masks[M]` (`u32`) + FP32 hot/cold combine scratch `[M, H]`.
pub fn split_work_bytes(lanes: usize, rows: usize, topk: usize, hidden: usize) -> Option<u64> {
    let rtx_ids = (rows as u64).checked_mul(topk as u64)?.checked_mul(4)?;
    let cold_masks = (rows as u64).checked_mul(4)?;
    let combine = (rows as u64).checked_mul(hidden as u64)?.checked_mul(4)?;
    let per_lane = rtx_ids.checked_add(cold_masks)?.checked_add(combine)?;
    per_lane.checked_mul(lanes as u64)
}

/// Checked upward alignment to a positive byte boundary.
pub fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    if value == 0 {
        return Some(0);
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Checked logical byte size for the card's `#1518` expert pull staging area (`experts/pull-area`):
/// `slots` non-overlapping slots, each 4 KiB-aligned to cover `max_expert_pull_bytes`.
pub fn online_pull_area_logical_bytes(
    max_expert_pull_bytes: u64,
    slots: usize,
) -> Result<(u64, u64), ExpertCacheError> {
    if max_expert_pull_bytes == 0 || slots == 0 {
        return Err(ExpertCacheError::Invalid(
            "online pull area requires nonzero max_expert_pull_bytes and slots".into(),
        ));
    }
    let slot_stride = align_up_u64(max_expert_pull_bytes, PULL_STAGING_SLOT_ALIGN_BYTES)
        .ok_or(ExpertCacheError::Overflow("online pull slot stride"))?;
    let total = slot_stride
        .checked_mul(slots as u64)
        .ok_or(ExpertCacheError::Overflow("online pull area logical bytes"))?;
    Ok((slot_stride, total))
}

/// Raw physical `cudaMalloc` byte size for `experts/pull-area` matching
/// `Allocation::dmabuf_exportable` (`align_up(logical_bytes, page_bytes) + page_bytes`).
pub fn online_pull_area_raw_bytes(
    logical_bytes: u64,
    page_bytes: u64,
) -> Result<u64, ExpertCacheError> {
    if logical_bytes == 0 || page_bytes == 0 || !page_bytes.is_power_of_two() {
        return Err(ExpertCacheError::Invalid(format!(
            "invalid online pull area dma-buf parameters (logical={logical_bytes}, page={page_bytes})"
        )));
    }
    let aligned = align_up_u64(logical_bytes, page_bytes)
        .ok_or(ExpertCacheError::Overflow("online pull area aligned bytes"))?;
    aligned
        .checked_add(page_bytes)
        .ok_or(ExpertCacheError::Overflow("online pull area raw dma-buf bytes"))
}

/// Exact pinned host bytes for the `#1518` pull status-word ring (`pull_attach.rs`).
pub fn online_pull_words_bytes(spark_ranks: usize) -> Result<u64, ExpertCacheError> {
    if spark_ranks == 0 {
        return Err(ExpertCacheError::Invalid(
            "online pull status words require spark_ranks > 0".into(),
        ));
    }
    let raw = (spark_ranks as u64)
        .checked_mul(PULL_STATUS_RANK_WORDS as u64)
        .and_then(|v| v.checked_mul(8))
        .ok_or(ExpertCacheError::Overflow("online pull status words"))?;
    align_up_u64(raw, 4096).ok_or(ExpertCacheError::Overflow("online pull status words alignment"))
}

/// Planned residency outcome for one routed layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerStartupFill {
    pub layer_id: usize,
    pub priority_tier: u8,
    pub total_experts: usize,
    pub pinned_whole: bool,
    /// `true` iff Sparks keep an authoritative copy of this layer (`!pinned_whole`).
    pub spark_backed: bool,
    /// Sorted unique resident expert IDs on the card (`0..E` if whole/full).
    pub resident_experts: Vec<usize>,
    pub resident_count: usize,
    /// Residency bitset (`ceil(E / 64)` u64 words; bit `e` set iff `e` is resident).
    pub resident_bitset: Vec<u64>,
    /// `true` whenever `resident_count == total_experts` (whether in `P` or `S`).
    pub skip_spark_wave: bool,
    /// Per-`(projection, code_marker)` slot count resident in this layer (for remote cached layers).
    #[serde(with = "planar_pool_map")]
    pub planar_pool_counts: BTreeMap<PlanarPoolKey, usize>,
    /// Per-`(projection, code_marker)` raw byte total resident in this layer.
    #[serde(with = "planar_pool_map")]
    pub planar_pool_bytes: BTreeMap<PlanarPoolKey, u64>,
    /// Rotation bytes charged to `experts/rotations` for this layer (`0` if pinned or cold).
    pub rotation_bytes: u64,
    /// Lane metadata bytes charged to `experts/lane-meta` for this layer (`0` if pinned or cold).
    pub lane_meta_bytes: u64,
}

impl LayerStartupFill {
    pub fn is_partial(&self) -> bool {
        !self.pinned_whole && self.resident_count > 0 && self.resident_count < self.total_experts
    }
}

/// Aggregated planar `(projection, code_marker)` pool summary across all `S`-cached layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanarPoolBudget {
    pub slot_count: usize,
    pub raw_bytes: u64,
}

/// Exact named ledger accounting for the static startup cache (`#1520` §2.1, `other_bytes == 0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupCacheLedger {
    pub cache_arena_raw_bytes: u64,
    pub cache_arena_alignment_bytes: u64,
    pub cache_arena_bytes: u64,
    pub rotations_bytes: u64,
    pub lane_meta_bytes: u64,
    pub split_work_bytes: u64,
    /// Charged iff `P == 0 && S > 0` (`charges_exec_workspace == true`); zero when `P > 0`
    /// already charges the card expert execution workspace or when `S == 0`.
    pub exec_workspace_bytes: u64,
    pub charges_exec_workspace: bool,
    /// Pinned host staging mirrors (`experts/lane-meta-stage`), outside card VRAM.
    pub host_lane_meta_stage_bytes: u64,
    pub total_card_bytes: u64,
    /// Strictly zero; no unattributed bytes may escape `memory_report::reconcile`.
    pub other_bytes: u64,
}

impl StartupCacheLedger {
    pub fn verify_reconciled(&self) -> Result<(), ExpertCacheError> {
        if self.other_bytes != 0 {
            return Err(ExpertCacheError::Invalid(format!(
                "other_bytes must be 0, got {}",
                self.other_bytes
            )));
        }
        let expected_arena = self
            .cache_arena_raw_bytes
            .checked_add(self.cache_arena_alignment_bytes)
            .ok_or(ExpertCacheError::Overflow("cache_arena_bytes"))?;
        if expected_arena != self.cache_arena_bytes {
            return Err(ExpertCacheError::Invalid(format!(
                "cache_arena_bytes ({}) != raw ({}) + alignment ({})",
                self.cache_arena_bytes, self.cache_arena_raw_bytes, self.cache_arena_alignment_bytes
            )));
        }
        if !self.charges_exec_workspace && self.exec_workspace_bytes != 0 {
            return Err(ExpertCacheError::Invalid(
                "exec_workspace_bytes must be 0 when charges_exec_workspace is false".into(),
            ));
        }
        let expected_total = self
            .cache_arena_bytes
            .checked_add(self.rotations_bytes)
            .and_then(|v| v.checked_add(self.lane_meta_bytes))
            .and_then(|v| v.checked_add(self.split_work_bytes))
            .and_then(|v| v.checked_add(self.exec_workspace_bytes))
            .ok_or(ExpertCacheError::Overflow("total_card_bytes"))?;
        if expected_total != self.total_card_bytes {
            return Err(ExpertCacheError::Invalid(format!(
                "total_card_bytes ({}) != sum of named owners ({expected_total})",
                self.total_card_bytes
            )));
        }
        Ok(())
    }

    /// Emit exact named card memory-layout [`Item`]s (`other_bytes == 0`).
    pub fn card_items(&self) -> Vec<Item> {
        let mut items = Vec::new();
        let mut push = |category: Category, group: &str, bytes: u64| {
            if bytes > 0 {
                items.push(Item::new(category, group, "", bytes, Basis::Exact));
            }
        };
        push(Category::Experts, OWNER_CACHE_ARENA, self.cache_arena_bytes);
        push(Category::Experts, OWNER_ROTATIONS, self.rotations_bytes);
        push(Category::Workspace, OWNER_LANE_META, self.lane_meta_bytes);
        push(Category::Workspace, OWNER_SPLIT_WORK, self.split_work_bytes);
        if self.charges_exec_workspace {
            push(Category::Workspace, OWNER_EXEC_WORKSPACE, self.exec_workspace_bytes);
        }
        items
    }
}

/// Complete deterministic startup fill plan across all routed layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartupFillPlan {
    pub boundary: ExpertSwapBoundary,
    /// Number of whole-pinned layers `P`.
    pub pinned_layer_count: usize,
    /// Number of remote layers `L - P` that received at least 1 cached slot in `S`.
    pub cached_remote_layer_count: usize,
    /// Total experts cached inside `S` across all remote layers.
    pub cached_expert_count: usize,
    /// Remote layers visited in exact deterministic priority fill order.
    pub fill_order: Vec<usize>,
    /// Per-layer residency outcomes, sorted by ascending `layer_id`.
    pub layers: Vec<LayerStartupFill>,
    /// Aggregated planar `(projection, code_marker)` pool totals across `S`.
    #[serde(with = "planar_pool_map")]
    pub planar_pools: BTreeMap<PlanarPoolKey, PlanarPoolBudget>,
    /// Exact named ledger accounting (`other_bytes == 0`).
    pub ledger: StartupCacheLedger,
}

impl StartupFillPlan {
    pub fn layer(&self, layer_id: usize) -> Option<&LayerStartupFill> {
        self.layers.iter().find(|l| l.layer_id == layer_id)
    }

    /// True whenever at least one expert is cached in `S` (`S > 0`).
    pub fn has_cached_experts(&self) -> bool {
        self.cached_expert_count > 0
    }
}

fn validate_layer_spec(layer: &StartupLayerSpec) -> Result<(), ExpertCacheError> {
    if layer.experts.is_empty() || layer.experts.len() > 1024 {
        return Err(ExpertCacheError::Invalid(format!(
            "layer {} expert count {} outside 1..=1024",
            layer.layer_id,
            layer.experts.len()
        )));
    }
    let expected_projs: &[PlanarProjectionKind] = if layer.gated {
        &[
            PlanarProjectionKind::Gate,
            PlanarProjectionKind::Up,
            PlanarProjectionKind::Down,
        ]
    } else {
        &[PlanarProjectionKind::Up, PlanarProjectionKind::Down]
    };
    for (idx, expert) in layer.experts.iter().enumerate() {
        if expert.expert_id != idx {
            return Err(ExpertCacheError::Invalid(format!(
                "layer {} expert index {} has non-contiguous expert_id {}",
                layer.layer_id, idx, expert.expert_id
            )));
        }
        if expert.projections.len() != expected_projs.len() {
            return Err(ExpertCacheError::Invalid(format!(
                "layer {} expert {} has {} projections, expected {} (gated={})",
                layer.layer_id,
                idx,
                expert.projections.len(),
                expected_projs.len(),
                layer.gated
            )));
        }
        let mut seen = BTreeSet::new();
        for p in &expert.projections {
            if !expected_projs.contains(&p.projection) || !seen.insert(p.projection) {
                return Err(ExpertCacheError::Invalid(format!(
                    "layer {} expert {} has invalid or duplicate projection {:?}",
                    layer.layer_id, idx, p.projection
                )));
            }
            if p.code_marker == 0 || p.slot_bytes == 0 {
                return Err(ExpertCacheError::Invalid(format!(
                    "layer {} expert {} projection {:?} must have nonzero code_marker and slot_bytes",
                    layer.layer_id, idx, p.projection
                )));
            }
        }
    }
    Ok(())
}

fn checked_card_total(
    raw_arena: u64,
    align: u64,
    rotations: u64,
    lane_meta: u64,
    split_work: u64,
    exec_workspace: u64,
) -> Result<(u64, u64), ExpertCacheError> {
    let aligned_arena =
        align_up_u64(raw_arena, align).ok_or(ExpertCacheError::Overflow("aligned cache arena"))?;
    let total = aligned_arena
        .checked_add(rotations)
        .and_then(|v| v.checked_add(lane_meta))
        .and_then(|v| v.checked_add(split_work))
        .and_then(|v| v.checked_add(exec_workspace))
        .ok_or(ExpertCacheError::Overflow("total card cache bytes"))?;
    Ok((aligned_arena, total))
}

fn check_local_cap(budget: &StartupFillBudget) -> Result<(), ExpertCacheError> {
    if !(1..=V1_MAX_COMPLETE_LAYER_SLOTS).contains(&budget.per_layer_local_cap) {
        return Err(ExpertCacheError::Invalid(format!(
            "v1 per_layer_local_cap {} must be in 1..={V1_MAX_COMPLETE_LAYER_SLOTS}",
            budget.per_layer_local_cap
        )));
    }
    Ok(())
}

/// Compute the deterministic startup fill plan (`#1520` §2.1, §2.2, §4.1).
///
/// Pure checked-`u64` arithmetic:
/// - `Off`: returns whole-pinned `P` intact with zero `S` usage (100% bit-identical v10).
/// - `Static` / `On`: keeps whole-pinned `P` immutable, fills remaining remote layers `L - P` in
///   `(priority_tier, layer_id)` ascending order under `budget.cache_bytes` and
///   `per_layer_local_cap` and each layer's [`local_slot_cap`], marks `skip_spark_wave = (resident_count == E)` in both
///   `P` and `S`, and charges `exec_workspace_bytes` when `P == 0 && S > 0`.
pub fn plan_deterministic_startup_fill(
    layers: &[StartupLayerSpec],
    budget: &StartupFillBudget,
) -> Result<StartupFillPlan, ExpertCacheError> {
    if budget.arena_alignment_bytes == 0 {
        return Err(ExpertCacheError::Invalid(
            "arena_alignment_bytes must be > 0".into(),
        ));
    }
    let mut layer_ids = BTreeSet::new();
    for layer in layers {
        if !layer_ids.insert(layer.layer_id) {
            return Err(ExpertCacheError::Invalid(format!(
                "duplicate layer_id {}",
                layer.layer_id
            )));
        }
        validate_layer_spec(layer)?;
    }

    let pinned_layer_count = layers.iter().filter(|l| l.pinned_whole).count();

    if budget.boundary == ExpertSwapBoundary::Off {
        let mut out_layers = Vec::with_capacity(layers.len());
        for layer in layers {
            let total = layer.experts.len();
            let resident_experts: Vec<usize> = if layer.pinned_whole {
                (0..total).collect()
            } else {
                Vec::new()
            };
            let resident_bitset = build_resident_bitset(total, &resident_experts)?;
            let resident_count = resident_experts.len();
            out_layers.push(LayerStartupFill {
                layer_id: layer.layer_id,
                priority_tier: layer.priority_tier,
                total_experts: total,
                pinned_whole: layer.pinned_whole,
                spark_backed: !layer.pinned_whole,
                resident_experts,
                resident_count,
                resident_bitset,
                skip_spark_wave: layer.pinned_whole,
                planar_pool_counts: BTreeMap::new(),
                planar_pool_bytes: BTreeMap::new(),
                rotation_bytes: 0,
                lane_meta_bytes: 0,
            });
        }
        out_layers.sort_by_key(|l| l.layer_id);
        let ledger = StartupCacheLedger::default();
        ledger.verify_reconciled()?;
        return Ok(StartupFillPlan {
            boundary: ExpertSwapBoundary::Off,
            pinned_layer_count,
            cached_remote_layer_count: 0,
            cached_expert_count: 0,
            fill_order: Vec::new(),
            layers: out_layers,
            planar_pools: BTreeMap::new(),
            ledger,
        });
    }

    // `Static` mode validation.
    check_local_cap(budget)?;
    if budget.decode_lanes == 0 {
        return Err(ExpertCacheError::Invalid(
            "decode_lanes must be > 0 for static expert cache".into(),
        ));
    }

    let mut out_layers = Vec::with_capacity(layers.len());
    let mut remote_indices = Vec::new();
    for (idx, layer) in layers.iter().enumerate() {
        if layer.pinned_whole {
            let total = layer.experts.len();
            let resident_experts: Vec<usize> = (0..total).collect();
            let resident_bitset = build_resident_bitset(total, &resident_experts)?;
            out_layers.push(LayerStartupFill {
                layer_id: layer.layer_id,
                priority_tier: layer.priority_tier,
                total_experts: total,
                pinned_whole: true,
                spark_backed: false,
                resident_experts,
                resident_count: total,
                resident_bitset,
                skip_spark_wave: true,
                planar_pool_counts: BTreeMap::new(),
                planar_pool_bytes: BTreeMap::new(),
                rotation_bytes: 0,
                lane_meta_bytes: 0,
            });
        } else {
            remote_indices.push(idx);
        }
    }

    // Deterministic priority order: priority tier ascending, then bottom-up by layer_id.
    remote_indices.sort_by_key(|&idx| (layers[idx].priority_tier, layers[idx].layer_id));
    let fill_order: Vec<usize> = remote_indices.iter().map(|&idx| layers[idx].layer_id).collect();

    let mut raw_arena_bytes = 0u64;
    let mut rotations_bytes = 0u64;
    let mut lane_meta_bytes = 0u64;
    let mut split_work_charged = 0u64;
    let mut exec_workspace_charged = 0u64;
    let mut cached_remote_layer_count = 0usize;
    let mut cached_expert_count = 0usize;
    let mut prior_has_partial = false;
    let mut planar_pools = BTreeMap::<PlanarPoolKey, PlanarPoolBudget>::new();

    for &idx in &remote_indices {
        let layer = &layers[idx];
        let total = layer.experts.len();
        let per_layer_meta = lane_meta_table_bytes(total)
            .and_then(|b| b.checked_mul(budget.decode_lanes as u64))
            .ok_or(ExpertCacheError::Overflow("lane_meta_bytes"))?;

        let local_cap = budget.per_layer_local_cap.min(local_slot_cap(total));
        let mut layer_started = false;
        let mut layer_resident = Vec::new();
        let mut layer_pool_counts = BTreeMap::<PlanarPoolKey, usize>::new();
        let mut layer_pool_bytes = BTreeMap::<PlanarPoolKey, u64>::new();

        for expert in &layer.experts {
            if layer_resident.len() >= local_cap {
                break;
            }
            let pool_cap_hit = expert.projections.iter().any(|p| {
                let key = PlanarPoolKey {
                    projection: p.projection,
                    code_marker: p.code_marker,
                };
                layer_pool_counts.get(&key).copied().unwrap_or(0) >= local_cap
            });
            if pool_cap_hit {
                continue;
            }
            let expert_slot_bytes = expert.projections.iter().try_fold(0u64, |acc, p| {
                acc.checked_add(p.slot_bytes)
                    .ok_or(ExpertCacheError::Overflow("expert slot_bytes"))
            })?;
            let open_fixed = if layer_started {
                0
            } else {
                layer.per_layer_fixed_bytes
            };
            let open_rot = if layer_started {
                0
            } else {
                layer.rotation_bytes
            };
            let open_meta = if layer_started { 0 } else { per_layer_meta };

            let next_raw_arena = raw_arena_bytes
                .checked_add(open_fixed)
                .and_then(|v| v.checked_add(expert_slot_bytes))
                .ok_or(ExpertCacheError::Overflow("cache_arena_raw_bytes"))?;
            let next_rot = rotations_bytes
                .checked_add(open_rot)
                .ok_or(ExpertCacheError::Overflow("rotations_bytes"))?;
            let next_meta = lane_meta_bytes
                .checked_add(open_meta)
                .ok_or(ExpertCacheError::Overflow("lane_meta_bytes"))?;
            let next_has_partial = prior_has_partial || layer_resident.len() + 1 < total;
            let next_split = if next_has_partial {
                budget.split_work_bytes
            } else {
                0
            };
            let next_exec = if pinned_layer_count == 0 {
                budget.exec_workspace_bytes
            } else {
                0
            };

            let (_, next_total) = checked_card_total(
                next_raw_arena,
                budget.arena_alignment_bytes,
                next_rot,
                next_meta,
                next_split,
                next_exec,
            )?;
            if next_total > budget.cache_bytes {
                // A smaller mixed-code expert later in this layer may still fit.
                continue;
            }

            // Commit this expert into `S`.
            raw_arena_bytes = next_raw_arena;
            rotations_bytes = next_rot;
            lane_meta_bytes = next_meta;
            split_work_charged = next_split;
            exec_workspace_charged = next_exec;
            layer_started = true;
            layer_resident.push(expert.expert_id);
            cached_expert_count += 1;

            for p in &expert.projections {
                let key = PlanarPoolKey {
                    projection: p.projection,
                    code_marker: p.code_marker,
                };
                *layer_pool_counts.entry(key).or_default() += 1;
                let entry_bytes = layer_pool_bytes.entry(key).or_default();
                *entry_bytes = entry_bytes
                    .checked_add(p.slot_bytes)
                    .ok_or(ExpertCacheError::Overflow("layer_pool_bytes"))?;

                let global_pool = planar_pools.entry(key).or_default();
                global_pool.slot_count += 1;
                global_pool.raw_bytes = global_pool
                    .raw_bytes
                    .checked_add(p.slot_bytes)
                    .ok_or(ExpertCacheError::Overflow("global_pool_bytes"))?;
            }
        }

        if layer_started {
            cached_remote_layer_count += 1;
            if layer_resident.len() < total {
                prior_has_partial = true;
            }
        }
        let resident_count = layer_resident.len();
        let resident_bitset = build_resident_bitset(total, &layer_resident)?;
        out_layers.push(LayerStartupFill {
            layer_id: layer.layer_id,
            priority_tier: layer.priority_tier,
            total_experts: total,
            pinned_whole: false,
            spark_backed: true,
            resident_experts: layer_resident,
            resident_count,
            resident_bitset,
            skip_spark_wave: resident_count == total,
            planar_pool_counts: layer_pool_counts,
            planar_pool_bytes: layer_pool_bytes,
            rotation_bytes: if layer_started {
                layer.rotation_bytes
            } else {
                0
            },
            lane_meta_bytes: if layer_started { per_layer_meta } else { 0 },
        });
    }

    out_layers.sort_by_key(|l| l.layer_id);

    let (cache_arena_bytes, total_card_bytes) = checked_card_total(
        raw_arena_bytes,
        budget.arena_alignment_bytes,
        rotations_bytes,
        lane_meta_bytes,
        split_work_charged,
        exec_workspace_charged,
    )?;
    let cache_arena_alignment_bytes = cache_arena_bytes
        .checked_sub(raw_arena_bytes)
        .ok_or(ExpertCacheError::Overflow("cache_arena_alignment_bytes"))?;
    let charges_exec_workspace = pinned_layer_count == 0 && cached_expert_count > 0;
    let ledger = StartupCacheLedger {
        cache_arena_raw_bytes: raw_arena_bytes,
        cache_arena_alignment_bytes,
        cache_arena_bytes,
        rotations_bytes,
        lane_meta_bytes,
        split_work_bytes: split_work_charged,
        exec_workspace_bytes: if charges_exec_workspace {
            exec_workspace_charged
        } else {
            0
        },
        charges_exec_workspace,
        host_lane_meta_stage_bytes: lane_meta_bytes,
        total_card_bytes,
        other_bytes: 0,
    };
    ledger.verify_reconciled()?;

    Ok(StartupFillPlan {
        boundary: budget.boundary,
        pinned_layer_count,
        cached_remote_layer_count,
        cached_expert_count,
        fill_order,
        layers: out_layers,
        planar_pools,
        ledger,
    })
}

/// Balanced deterministic startup fill across all `L - P` Spark-backed remote layers
/// (`#1520` Step 2b & Step 3): fills remote layers round-robin in `(priority_tier, layer_id)` order so
/// every remote layer gets an even share of the card budget `S` (matching Gate-0 / `static_even`
/// parallel RTX+Spark overlap across all remote layers).
///
/// When `expert_order` is `None`, experts within each layer fill in canonical deterministic
/// `0..E` order (`STATIC-BLIND`). When `Some(map)` is supplied (diagnostic held-out ranking
/// test override), every remote layer present in `map` must provide a complete permutation of
/// `0..E` (rejected fail-closed otherwise). Resident IDs in each output [`LayerStartupFill`] are
/// always sorted ascending for `build_resident_bitset` and `plan_fitq2_static_startup_fill`.
pub fn plan_balanced_static_startup_fill(
    layers: &[StartupLayerSpec],
    budget: &StartupFillBudget,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
) -> Result<StartupFillPlan, ExpertCacheError> {
    plan_startup_fill_by_use(layers, budget, expert_order, None)
}

/// Use the same pool, layer and byte limits for both balanced and globally ranked fills.
/// When provided, `share` is the observed fraction of decode waves using (layer, expert).
/// The layer permutations supply the tie order within each layer.
pub fn plan_startup_fill_by_use(
    layers: &[StartupLayerSpec],
    budget: &StartupFillBudget,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
    share: Option<&dyn Fn(usize, usize) -> f64>,
) -> Result<StartupFillPlan, ExpertCacheError> {
    if budget.arena_alignment_bytes == 0 {
        return Err(ExpertCacheError::Invalid(
            "arena_alignment_bytes must be > 0".into(),
        ));
    }
    let mut layer_ids = BTreeSet::new();
    for layer in layers {
        if !layer_ids.insert(layer.layer_id) {
            return Err(ExpertCacheError::Invalid(format!(
                "duplicate layer_id {}",
                layer.layer_id
            )));
        }
        validate_layer_spec(layer)?;
    }

    if budget.boundary == ExpertSwapBoundary::Off {
        return plan_deterministic_startup_fill(layers, budget);
    }

    check_local_cap(budget)?;
    if budget.decode_lanes == 0 {
        return Err(ExpertCacheError::Invalid(
            "decode_lanes must be > 0 for static expert cache".into(),
        ));
    }

    let pinned_layer_count = layers.iter().filter(|l| l.pinned_whole).count();
    let mut out_layers = Vec::with_capacity(layers.len());
    let mut remote_indices = Vec::new();
    for (idx, layer) in layers.iter().enumerate() {
        if layer.pinned_whole {
            let total = layer.experts.len();
            let resident_experts: Vec<usize> = (0..total).collect();
            let resident_bitset = build_resident_bitset(total, &resident_experts)?;
            out_layers.push(LayerStartupFill {
                layer_id: layer.layer_id,
                priority_tier: layer.priority_tier,
                total_experts: total,
                pinned_whole: true,
                spark_backed: false,
                resident_experts,
                resident_count: total,
                resident_bitset,
                skip_spark_wave: true,
                planar_pool_counts: BTreeMap::new(),
                planar_pool_bytes: BTreeMap::new(),
                rotation_bytes: 0,
                lane_meta_bytes: 0,
            });
        } else {
            remote_indices.push(idx);
        }
    }

    remote_indices.sort_by_key(|&idx| (layers[idx].priority_tier, layers[idx].layer_id));
    let mut fill_order: Vec<usize> = remote_indices.iter().map(|&idx| layers[idx].layer_id).collect();

    struct RemoteState {
        spec_idx: usize,
        per_layer_meta: u64,
        order: Vec<usize>,
        cursor: usize,
        started: bool,
        resident: Vec<usize>,
        pool_counts: BTreeMap<PlanarPoolKey, usize>,
        pool_bytes: BTreeMap<PlanarPoolKey, u64>,
    }

    let mut states = Vec::with_capacity(remote_indices.len());
    for &idx in &remote_indices {
        let layer = &layers[idx];
        let total = layer.experts.len();
        let per_layer_meta = lane_meta_table_bytes(total)
            .and_then(|b| b.checked_mul(budget.decode_lanes as u64))
            .ok_or(ExpertCacheError::Overflow("lane_meta_bytes"))?;
        let order = if let Some(custom) = expert_order.and_then(|m| m.get(&layer.layer_id)) {
            if custom.len() != total {
                return Err(ExpertCacheError::Invalid(format!(
                    "layer {} custom expert ranking has {} entries, expected {total}",
                    layer.layer_id,
                    custom.len()
                )));
            }
            let mut seen = vec![false; total];
            for &eid in custom {
                if eid >= total || seen[eid] {
                    return Err(ExpertCacheError::Invalid(format!(
                        "layer {} custom expert ranking is not a permutation of 0..{total} (invalid/duplicate {eid})",
                        layer.layer_id
                    )));
                }
                seen[eid] = true;
            }
            custom.clone()
        } else {
            (0..total).collect()
        };
        states.push(RemoteState {
            spec_idx: idx,
            per_layer_meta,
            order,
            cursor: 0,
            started: false,
            resident: Vec::new(),
            pool_counts: BTreeMap::new(),
            pool_bytes: BTreeMap::new(),
        });
    }

    // Each ranked turn visits exactly one expert. A miss on an expensive expert must
    // not let a colder expert in that layer jump ahead of another layer's next turn.
    let turns: Vec<(usize, Option<usize>)> = if let Some(share) = share {
        let mut candidates = Vec::new();
        for (index, state) in states.iter().enumerate() {
            let id = layers[state.spec_idx].layer_id;
            for (rank, &expert) in state.order.iter().enumerate() {
                candidates.push((share(id, expert), rank, index));
            }
        }
        // Equal use retains balanced priority: one expert per layer, in tier and layer order.
        candidates.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
        });
        fill_order.clear();
        let mut visited = vec![false; states.len()];
        candidates.into_iter().map(|(_, rank, index)| {
            if !visited[index] {
                visited[index] = true;
                fill_order.push(layers[states[index].spec_idx].layer_id);
            }
            (index, Some(rank))
        }).collect()
    } else {
        (0..states.len()).map(|index| (index, None)).collect()
    };

    let mut raw_arena_bytes = 0u64;
    let mut rotations_bytes = 0u64;
    let mut lane_meta_bytes = 0u64;
    let mut split_work_charged = 0u64;
    let mut exec_workspace_charged = 0u64;
    let mut cached_expert_count = 0usize;
    let mut planar_pools = BTreeMap::<PlanarPoolKey, PlanarPoolBudget>::new();

    loop {
        let mut added_any = false;
        for &(st_idx, rank) in &turns {
            let layer = &layers[states[st_idx].spec_idx];
            let local_cap = budget.per_layer_local_cap.min(local_slot_cap(layer.experts.len()));
            if states[st_idx].resident.len() >= local_cap {
                continue;
            }
            let end = if let Some(rank) = rank {
                states[st_idx].cursor = rank;
                rank + 1
            } else {
                states[st_idx].order.len()
            };
            while states[st_idx].cursor < end {
                let eid = states[st_idx].order[states[st_idx].cursor];
                states[st_idx].cursor += 1;
                let expert = &layer.experts[eid];
                let pool_cap_hit = expert.projections.iter().any(|p| {
                    let key = PlanarPoolKey {
                        projection: p.projection,
                        code_marker: p.code_marker,
                    };
                    states[st_idx].pool_counts.get(&key).copied().unwrap_or(0) >= local_cap
                });
                if pool_cap_hit {
                    continue;
                }
                let expert_slot_bytes = expert.projections.iter().try_fold(0u64, |acc, p| {
                    acc.checked_add(p.slot_bytes)
                        .ok_or(ExpertCacheError::Overflow("expert slot_bytes"))
                })?;
                let open_fixed = if states[st_idx].started {
                    0
                } else {
                    layer.per_layer_fixed_bytes
                };
                let open_rot = if states[st_idx].started {
                    0
                } else {
                    layer.rotation_bytes
                };
                let open_meta = if states[st_idx].started {
                    0
                } else {
                    states[st_idx].per_layer_meta
                };
                let next_raw_arena = raw_arena_bytes
                    .checked_add(open_fixed)
                    .and_then(|v| v.checked_add(expert_slot_bytes))
                    .ok_or(ExpertCacheError::Overflow("cache_arena_raw_bytes"))?;
                let next_rot = rotations_bytes
                    .checked_add(open_rot)
                    .ok_or(ExpertCacheError::Overflow("rotations_bytes"))?;
                let next_meta = lane_meta_bytes
                    .checked_add(open_meta)
                    .ok_or(ExpertCacheError::Overflow("lane_meta_bytes"))?;
                let any_partial_after = states.iter().enumerate().any(|(i, s)| {
                    let l_total = layers[s.spec_idx].experts.len();
                    let next_cnt = if i == st_idx {
                        s.resident.len() + 1
                    } else {
                        s.resident.len()
                    };
                    next_cnt > 0 && next_cnt < l_total
                });
                let next_split = if any_partial_after {
                    budget.split_work_bytes
                } else {
                    0
                };
                let next_exec = if pinned_layer_count == 0 {
                    budget.exec_workspace_bytes
                } else {
                    0
                };
                let (_, next_total) = checked_card_total(
                    next_raw_arena,
                    budget.arena_alignment_bytes,
                    next_rot,
                    next_meta,
                    next_split,
                    next_exec,
                )?;
                if next_total > budget.cache_bytes {
                    // Try smaller mixed-code experts in this layer if any remain.
                    continue;
                }

                raw_arena_bytes = next_raw_arena;
                rotations_bytes = next_rot;
                lane_meta_bytes = next_meta;
                split_work_charged = next_split;
                exec_workspace_charged = next_exec;
                states[st_idx].started = true;
                states[st_idx].resident.push(expert.expert_id);
                cached_expert_count += 1;
                added_any = true;

                for p in &expert.projections {
                    let key = PlanarPoolKey {
                        projection: p.projection,
                        code_marker: p.code_marker,
                    };
                    *states[st_idx].pool_counts.entry(key).or_default() += 1;
                    let entry_bytes = states[st_idx].pool_bytes.entry(key).or_default();
                    *entry_bytes = entry_bytes
                        .checked_add(p.slot_bytes)
                        .ok_or(ExpertCacheError::Overflow("layer_pool_bytes"))?;
                    let global_pool = planar_pools.entry(key).or_default();
                    global_pool.slot_count += 1;
                    global_pool.raw_bytes = global_pool
                        .raw_bytes
                        .checked_add(p.slot_bytes)
                        .ok_or(ExpertCacheError::Overflow("global_pool_bytes"))?;
                }
                // One expert per layer per round.
                break;
            }
        }
        if share.is_some() || !added_any {
            break;
        }
    }

    let mut cached_remote_layer_count = 0usize;
    for mut st in states {
        let layer = &layers[st.spec_idx];
        let total = layer.experts.len();
        if st.started {
            cached_remote_layer_count += 1;
        }
        st.resident.sort_unstable();
        let resident_count = st.resident.len();
        let resident_bitset = build_resident_bitset(total, &st.resident)?;
        out_layers.push(LayerStartupFill {
            layer_id: layer.layer_id,
            priority_tier: layer.priority_tier,
            total_experts: total,
            pinned_whole: false,
            spark_backed: true,
            resident_experts: st.resident,
            resident_count,
            resident_bitset,
            skip_spark_wave: resident_count == total,
            planar_pool_counts: st.pool_counts,
            planar_pool_bytes: st.pool_bytes,
            rotation_bytes: if st.started { layer.rotation_bytes } else { 0 },
            lane_meta_bytes: if st.started { st.per_layer_meta } else { 0 },
        });
    }

    out_layers.sort_by_key(|l| l.layer_id);

    let (cache_arena_bytes, total_card_bytes) = checked_card_total(
        raw_arena_bytes,
        budget.arena_alignment_bytes,
        rotations_bytes,
        lane_meta_bytes,
        split_work_charged,
        exec_workspace_charged,
    )?;
    let cache_arena_alignment_bytes = cache_arena_bytes
        .checked_sub(raw_arena_bytes)
        .ok_or(ExpertCacheError::Overflow("cache_arena_alignment_bytes"))?;
    let charges_exec_workspace = pinned_layer_count == 0 && cached_expert_count > 0;
    let ledger = StartupCacheLedger {
        cache_arena_raw_bytes: raw_arena_bytes,
        cache_arena_alignment_bytes,
        cache_arena_bytes,
        rotations_bytes,
        lane_meta_bytes,
        split_work_bytes: split_work_charged,
        exec_workspace_bytes: if charges_exec_workspace {
            exec_workspace_charged
        } else {
            0
        },
        charges_exec_workspace,
        host_lane_meta_stage_bytes: lane_meta_bytes,
        total_card_bytes,
        other_bytes: 0,
    };
    ledger.verify_reconciled()?;

    Ok(StartupFillPlan {
        boundary: budget.boundary,
        pinned_layer_count,
        cached_remote_layer_count,
        cached_expert_count,
        fill_order,
        layers: out_layers,
        planar_pools,
        ledger,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_layer(
        layer_id: usize,
        priority_tier: u8,
        pinned_whole: bool,
        experts: usize,
        fc1_code: u32,
        fc2_code: u32,
        proj_bytes: u64,
        rotation_bytes: u64,
    ) -> StartupLayerSpec {
        StartupLayerSpec {
            layer_id,
            priority_tier,
            pinned_whole,
            gated: true,
            rotation_bytes,
            per_layer_fixed_bytes: 0,
            experts: (0..experts)
                .map(|expert_id| StartupExpertSpec {
                    expert_id,
                    projections: vec![
                        PlanarProjectionCost {
                            projection: PlanarProjectionKind::Gate,
                            code_marker: fc1_code,
                            slot_bytes: proj_bytes,
                        },
                        PlanarProjectionCost {
                            projection: PlanarProjectionKind::Up,
                            code_marker: fc1_code,
                            slot_bytes: proj_bytes,
                        },
                        PlanarProjectionCost {
                            projection: PlanarProjectionKind::Down,
                            code_marker: fc2_code,
                            slot_bytes: proj_bytes,
                        },
                    ],
                })
                .collect(),
        }
    }

    #[test]
    fn boundary_parsing_default_off_and_rejects_cohort() {
        assert_eq!(ExpertSwapBoundary::default(), ExpertSwapBoundary::Off);
        assert_eq!("off".parse::<ExpertSwapBoundary>().unwrap(), ExpertSwapBoundary::Off);
        assert_eq!("STATIC".parse::<ExpertSwapBoundary>().unwrap(), ExpertSwapBoundary::Static);
        assert_eq!("on".parse::<ExpertSwapBoundary>().unwrap(), ExpertSwapBoundary::On);
        assert!("cohort".parse::<ExpertSwapBoundary>().is_err());
        assert!("auto".parse::<ExpertSwapBoundary>().is_err());
        assert_eq!(SparkPoolMode::default(), SparkPoolMode::Complete);
        assert!(SparkPoolMode::Complete.is_complete());
        assert_eq!(SparkPoolMode::Complete.to_string(), "complete");
        assert!(serde_json::from_str::<SparkPoolMode>(r#""capped""#).is_err());
        assert!(serde_json::to_string(&SparkPoolMode::Capped).is_err());
        assert!(build_complete_spark_resident_bitset(0).is_err());
        assert_eq!(build_complete_spark_resident_bitset(1).unwrap(), vec![0b1]);
        assert_eq!(build_complete_spark_resident_bitset(64).unwrap(), vec![u64::MAX]);
        assert_eq!(
            build_complete_spark_resident_bitset(65).unwrap(),
            vec![u64::MAX, 0b1]
        );
        assert_eq!(
            build_complete_spark_resident_bitset(128).unwrap(),
            vec![u64::MAX, u64::MAX]
        );
        assert_eq!(
            build_complete_spark_resident_bitset(130).unwrap(),
            vec![u64::MAX, u64::MAX, 0b11]
        );
    }

    #[test]
    fn off_mode_is_bit_identical_to_v10_and_on_mode_plans_startup_fill() {
        let layers = vec![
            uniform_layer(3, PRIORITY_TIER_STANDARD, true, 4, 4, 4, 1024, 512),
            uniform_layer(4, PRIORITY_TIER_STANDARD, false, 4, 4, 4, 1024, 512),
        ];
        let mut budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Off,
            cache_bytes: 1 << 30,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: CACHE_ARENA_ALIGNMENT_BYTES,
            exec_workspace_bytes: 64 << 20,
            decode_lanes: 1,
            split_work_bytes: 4 << 20,
        };
        let off = plan_deterministic_startup_fill(&layers, &budget).unwrap();
        assert_eq!(off.pinned_layer_count, 1);
        assert_eq!(off.cached_remote_layer_count, 0);
        assert_eq!(off.cached_expert_count, 0);
        assert_eq!(off.ledger.total_card_bytes, 0);
        assert_eq!(off.ledger.other_bytes, 0);
        assert!(!off.ledger.charges_exec_workspace);
        assert!(off.layer(3).unwrap().skip_spark_wave);
        assert!(!off.layer(3).unwrap().spark_backed);
        assert_eq!(off.layer(3).unwrap().resident_count, 4);
        assert!(!off.layer(4).unwrap().skip_spark_wave);
        assert!(off.layer(4).unwrap().spark_backed);
        assert_eq!(off.layer(4).unwrap().resident_count, 0);

        budget.boundary = ExpertSwapBoundary::On;
        let on = plan_deterministic_startup_fill(&layers, &budget).unwrap();
        assert_eq!(on.boundary, ExpertSwapBoundary::On);
        assert_eq!(on.cached_expert_count, 4);
        assert_eq!(on.ledger.other_bytes, 0);

        let (stride, logical) = online_pull_area_logical_bytes(10_000, DEFAULT_PULL_STAGING_SLOTS).unwrap();
        assert_eq!(stride, 12_288);
        assert_eq!(logical, 12_288 * DEFAULT_PULL_STAGING_SLOTS as u64);
        assert_eq!(online_pull_area_raw_bytes(logical, 4096).unwrap(), logical + 4096);
        assert_eq!(online_pull_words_bytes(2).unwrap(), 4096);
        assert!(online_pull_area_logical_bytes(0, 4).is_err());
        assert!(online_pull_words_bytes(0).is_err());
    }

    #[test]
    fn glm54_looped_layers_fill_before_standard_layers_bottom_up() {
        // Model GLM-5.4 priority: non-looped L3, L25, L54 (tier 1) vs looped L26, L27, L53 (tier 0).
        let layers = vec![
            uniform_layer(3, PRIORITY_TIER_STANDARD, false, 4, 4, 1046, 1 << 20, 64 << 10),
            uniform_layer(25, PRIORITY_TIER_STANDARD, false, 4, 4, 1046, 1 << 20, 64 << 10),
            uniform_layer(26, PRIORITY_TIER_HIGH, false, 4, 4, 1046, 1 << 20, 64 << 10),
            uniform_layer(27, PRIORITY_TIER_HIGH, false, 4, 4, 1046, 1 << 20, 64 << 10),
            uniform_layer(53, PRIORITY_TIER_HIGH, false, 4, 4, 1046, 1 << 20, 64 << 10),
            uniform_layer(54, PRIORITY_TIER_STANDARD, false, 4, 4, 1046, 1 << 20, 64 << 10),
        ];
        // One expert costs 3 MiB; one full layer (4 experts) = 12 MiB.
        // Give enough for exec_workspace (16 MiB) + split (1 MiB) + 2 full looped layers (24 MiB)
        // + 2 partial experts of L53 (6 MiB) + rotations & meta -> L26 full, L27 full, L53 half, L3/L25/L54 cold!
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 50 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 1 << 20,
            exec_workspace_bytes: 16 << 20,
            decode_lanes: 1,
            split_work_bytes: 1 << 20,
        };
        let plan = plan_deterministic_startup_fill(&layers, &budget).unwrap();
        assert_eq!(plan.fill_order, vec![26, 27, 53, 3, 25, 54]);
        // P == 0 && S > 0 MUST charge exec_workspace_bytes cleanly!
        assert!(plan.ledger.charges_exec_workspace);
        assert_eq!(plan.ledger.exec_workspace_bytes, 16 << 20);
        assert_eq!(plan.ledger.other_bytes, 0);
        assert!(plan.ledger.total_card_bytes <= budget.cache_bytes);

        // L26 and L27 filled completely in S -> skip_spark_wave == true automatically!
        assert_eq!(plan.layer(26).unwrap().resident_count, 4);
        assert!(plan.layer(26).unwrap().skip_spark_wave);
        assert!(plan.layer(26).unwrap().spark_backed);
        assert_eq!(plan.layer(27).unwrap().resident_count, 4);
        assert!(plan.layer(27).unwrap().skip_spark_wave);
        // L53 partially filled (2 of 4) -> skip_spark_wave == false!
        assert_eq!(plan.layer(53).unwrap().resident_experts, vec![0, 1]);
        assert!(!plan.layer(53).unwrap().skip_spark_wave);
        assert!(plan.layer(53).unwrap().is_partial());
        assert_eq!(plan.layer(53).unwrap().resident_bitset, vec![0b0011]);
        // Standard layers stay cold.
        for cold in [3, 25, 54] {
            assert_eq!(plan.layer(cold).unwrap().resident_count, 0);
            assert!(!plan.layer(cold).unwrap().skip_spark_wave);
        }
        // Planar pools distinguish FC1 (gate/up, code 4) from FC2 (down, code 1046)!
        assert_eq!(
            plan.planar_pools[&PlanarPoolKey { projection: PlanarProjectionKind::Gate, code_marker: 4 }].slot_count,
            10
        );
        assert_eq!(
            plan.planar_pools[&PlanarPoolKey { projection: PlanarProjectionKind::Up, code_marker: 4 }].slot_count,
            10
        );
        assert_eq!(
            plan.planar_pools[&PlanarPoolKey { projection: PlanarProjectionKind::Down, code_marker: 1046 }].slot_count,
            10
        );
    }

    #[test]
    fn v41_encoder_priority_and_glm5_flash_bottom_up_and_pinned_p_skip_double_workspace() {
        // V4.1: encoder layers 0..2 priority 0 (with layer 0 pinned whole in P), decoder layers 20..22 priority 1.
        let v41_layers = vec![
            uniform_layer(0, PRIORITY_TIER_HIGH, true, 4, 4, 4, 1 << 20, 0),
            uniform_layer(1, PRIORITY_TIER_HIGH, false, 4, 4, 4, 1 << 20, 0),
            uniform_layer(20, PRIORITY_TIER_STANDARD, false, 4, 4, 4, 1 << 20, 0),
            uniform_layer(21, PRIORITY_TIER_STANDARD, false, 4, 4, 4, 1 << 20, 0),
        ];
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 20 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 1 << 20,
            exec_workspace_bytes: 16 << 20, // NOT charged again because P == 1 > 0!
            decode_lanes: 2,
            split_work_bytes: 1 << 20,
        };
        let plan = plan_deterministic_startup_fill(&v41_layers, &budget).unwrap();
        assert_eq!(plan.pinned_layer_count, 1);
        assert!(!plan.ledger.charges_exec_workspace);
        assert_eq!(plan.ledger.exec_workspace_bytes, 0);
        assert_eq!(plan.fill_order, vec![1, 20, 21]);
        // Layer 0 (in P) and layer 1 (filled in S) BOTH skip Spark wave!
        assert!(plan.layer(0).unwrap().skip_spark_wave && !plan.layer(0).unwrap().spark_backed);
        assert!(plan.layer(1).unwrap().skip_spark_wave && plan.layer(1).unwrap().spark_backed);
        assert_eq!(plan.layer(20).unwrap().resident_experts, vec![0, 1]);
        assert_eq!(plan.layer(21).unwrap().resident_count, 0);
        assert_eq!(plan.ledger.host_lane_meta_stage_bytes, plan.ledger.lane_meta_bytes);

        // GLM-5.3-Flash: all routed layers bottom-up (same priority tier).
        let glmf_layers = vec![
            uniform_layer(5, PRIORITY_TIER_STANDARD, false, 2, 4, 4, 1 << 20, 0),
            uniform_layer(3, PRIORITY_TIER_STANDARD, false, 2, 4, 4, 1 << 20, 0),
            uniform_layer(4, PRIORITY_TIER_STANDARD, false, 2, 4, 4, 1 << 20, 0),
        ];
        let glmf_plan = plan_deterministic_startup_fill(
            &glmf_layers,
            &StartupFillBudget {
                cache_bytes: 12 << 20,
                exec_workspace_bytes: 0,
                split_work_bytes: 0,
                arena_alignment_bytes: 1 << 20,
                ..budget
            },
        )
        .unwrap();
        assert_eq!(glmf_plan.fill_order, vec![3, 4, 5]);
        assert!(glmf_plan.layer(3).unwrap().skip_spark_wave);
        assert_eq!(glmf_plan.layer(4).unwrap().resident_experts, vec![0]);
        assert_eq!(glmf_plan.layer(5).unwrap().resident_count, 0);
    }

    #[test]
    fn v1_511_per_layer_local_cap_is_enforced_and_continues_to_next_layer() {
        // Two layers with E = 600 > 511 experts each: layer 0 caps at 511 slots (not full!),
        // then remaining budget spills into layer 1!
        let layers = vec![
            uniform_layer(0, PRIORITY_TIER_STANDARD, false, 600, 4, 4, 1024, 0),
            uniform_layer(1, PRIORITY_TIER_STANDARD, false, 600, 4, 4, 1024, 0),
        ];
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 64 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 4096,
            exec_workspace_bytes: 1 << 20,
            decode_lanes: 1,
            split_work_bytes: 4096,
        };
        let plan = plan_deterministic_startup_fill(&layers, &budget).unwrap();
        assert_eq!(plan.layer(0).unwrap().resident_count, 511);
        assert!(!plan.layer(0).unwrap().skip_spark_wave);
        assert_eq!(plan.layer(1).unwrap().resident_count, 511);
        assert!(!plan.layer(1).unwrap().skip_spark_wave);
        assert_eq!(plan.cached_expert_count, 1022);
        assert_eq!(plan.ledger.other_bytes, 0);

        // No slot word numbers more than 512 slots.
        let bad = StartupFillBudget { per_layer_local_cap: 513, ..budget };
        assert!(plan_deterministic_startup_fill(&layers, &bad).is_err());
        assert!(plan_balanced_static_startup_fill(&layers, &bad, None).is_err());
    }

    /// A layer gets 512 slots only as a whole one (#1775). Otherwise an expert stays with the Sparks, in every fill.
    #[test]
    fn only_a_complete_layer_gets_512_slots() {
        const EXPERT: u64 = 3 * 256;
        for (experts, whole) in [(256, 256), (511, 511), (512, 512), (513, 511), (600, 511), (896, 511)] {
            assert_eq!(local_slot_cap(experts), whole, "{experts}");
            let layers = [0, 1].map(|layer| uniform_layer(layer, PRIORITY_TIER_STANDARD, false, experts, 4, 4, 256, 0));
            let meta = 2 * lane_meta_table_bytes(experts).unwrap();
            // Room for every expert of both layers, and for one less.
            for missing in [0, 1] {
                let budget = StartupFillBudget { boundary: ExpertSwapBoundary::Static, cache_bytes: (2 * experts as u64 - missing) * EXPERT + meta,
                    per_layer_local_cap: V1_MAX_COMPLETE_LAYER_SLOTS, arena_alignment_bytes: 1, exec_workspace_bytes: 0, decode_lanes: 1,
                    split_work_bytes: 0 };
                let last = if experts <= 512 { whole - missing as usize } else { whole };
                for plan in [plan_deterministic_startup_fill(&layers, &budget), plan_balanced_static_startup_fill(&layers, &budget, None),
                    plan_startup_fill_by_use(&layers, &budget, None, Some(&|layer, _| 1.0 - layer as f64 / 2.0))].map(Result::unwrap) {
                    assert_eq!([0, 1].map(|layer| plan.layer(layer).unwrap().resident_count), [whole, last], "{experts}, {missing} missing");
                    for layer in &plan.layers { assert_eq!(layer.skip_spark_wave, layer.resident_count == experts, "{experts}"); }
                }
            }
        }
    }

    #[test]
    fn split_work_bytes_charged_only_when_a_layer_is_partial() {
        let layers = vec![uniform_layer(0, PRIORITY_TIER_STANDARD, false, 4, 4, 4, 1 << 20, 0)];
        // Exact budget for 4 full experts (12 MiB) + lane meta, with ZERO room for split scratch:
        // completing expert 3 turns the layer full (skip_spark_wave == true), dropping split_work to 0.
        let meta = lane_meta_table_bytes(4).unwrap();
        let full_budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: (12 << 20) + meta,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 1,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 1 << 20,
        };
        let full = plan_deterministic_startup_fill(&layers, &full_budget).unwrap();
        assert_eq!(full.layer(0).unwrap().resident_count, 4);
        assert!(full.layer(0).unwrap().skip_spark_wave);
        assert!(!full.layer(0).unwrap().is_partial());
        assert_eq!(full.ledger.split_work_bytes, 0);

        // One expert short -> partial layer MUST charge split_work_bytes.
        let partial_budget = StartupFillBudget {
            cache_bytes: (11 << 20) + meta,
            ..full_budget
        };
        let partial = plan_deterministic_startup_fill(&layers, &partial_budget).unwrap();
        assert_eq!(partial.layer(0).unwrap().resident_count, 3);
        assert!(partial.layer(0).unwrap().is_partial());
        assert_eq!(partial.ledger.split_work_bytes, 1 << 20);
        partial.ledger.verify_reconciled().unwrap();
    }

    #[test]
    fn startup_fill_plan_roundtrips_through_serde_json_with_nonempty_pools() {
        let layers = vec![
            uniform_layer(0, PRIORITY_TIER_HIGH, false, 4, 4, 1046, 1024, 256),
            uniform_layer(1, PRIORITY_TIER_STANDARD, false, 4, 4, 4, 1024, 256),
        ];
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 1 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 4096,
            exec_workspace_bytes: 4096,
            decode_lanes: 1,
            split_work_bytes: 4096,
        };
        let plan = plan_deterministic_startup_fill(&layers, &budget).unwrap();
        assert!(!plan.planar_pools.is_empty());
        assert!(!plan.layer(0).unwrap().planar_pool_counts.is_empty());
        assert!(!plan.layer(0).unwrap().planar_pool_bytes.is_empty());
        let json = serde_json::to_string(&plan).expect("StartupFillPlan must serialize to JSON");
        let roundtrip: StartupFillPlan =
            serde_json::from_str(&json).expect("StartupFillPlan must deserialize from JSON");
        assert_eq!(roundtrip, plan);
    }

    #[test]
    fn balanced_static_fill_spreads_experts_evenly_and_honors_custom_ranking() {
        let layers: Vec<StartupLayerSpec> = (3..7)
            .map(|id| uniform_layer(id, PRIORITY_TIER_STANDARD, false, 8, 4, 4, 1 << 20, 4096))
            .collect();
        // Each expert = 3 MiB; budget fits ~12 experts across 4 layers (3 per layer).
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: (37 << 20),
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 256 << 10,
            decode_lanes: 1,
            split_work_bytes: 64 << 10,
        };
        let blind = plan_balanced_static_startup_fill(&layers, &budget, None).unwrap();
        assert_eq!(blind.cached_remote_layer_count, 4);
        assert_eq!(blind.cached_expert_count, 12);
        assert!(blind.ledger.charges_exec_workspace);
        assert_eq!(blind.ledger.other_bytes, 0);
        for id in 3..7 {
            let l = blind.layer(id).unwrap();
            assert_eq!(l.resident_experts, vec![0, 1, 2]);
            assert!(l.is_partial());
            assert!(!l.skip_spark_wave);
        }

        // Custom reversed ranking selects [5, 6, 7] (sorted ascending in resident_experts).
        let mut ranking = BTreeMap::new();
        for id in 3..7 {
            ranking.insert(id, vec![7, 6, 5, 4, 3, 2, 1, 0]);
        }
        let ranked = plan_balanced_static_startup_fill(&layers, &budget, Some(&ranking)).unwrap();
        for id in 3..7 {
            assert_eq!(ranked.layer(id).unwrap().resident_experts, vec![5, 6, 7]);
        }

        // Invalid custom ranking (duplicate / wrong len) fails closed.
        let mut bad = BTreeMap::new();
        bad.insert(3, vec![0, 0, 2, 3, 4, 5, 6, 7]);
        assert!(plan_balanced_static_startup_fill(&layers, &budget, Some(&bad)).is_err());

        // Online mode builds the same balanced startup fill with `boundary == On`.
        let on_budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::On,
            ..budget
        };
        let on_plan = plan_balanced_static_startup_fill(&layers, &on_budget, None).unwrap();
        assert_eq!(on_plan.boundary, ExpertSwapBoundary::On);
        assert_eq!(on_plan.cached_expert_count, blind.cached_expert_count);
        assert_eq!(on_plan.ledger, blind.ledger);
    }
}
