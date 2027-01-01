//! One admission solver for every family (PLAN "v3 placement: design",
//! section 1). CPU-only: the planner (`plan::layout`) and each family's
//! runtime admission build a [`PlacementRequest`] from the same family
//! inputs and call [`solve`]; they differ only in the GPU [`Baseline`]
//! (planned charges vs one measured sample).
//!
//! Order (TJ): reserve the KV pool first, then graphs and workspaces (fixed
//! demands, charged before the pool), then RTX expert layers. Mandatory
//! movables (drafter stage experts) are charged before the pool too, so an
//! automatic pool can never crowd them out.
//!
//! Per-layer residual homes and hops are validated against the executor's
//! mode set; hop receive buffers are fixed demands. Peer-accessible two-GPU
//! builds use a contiguous TP2 expert prefix with no additional residual hop;
//! TP1 arena-sharing movables retain a separate arena and workspace.
use cuteafd_core::memory_layout::{Basis, Category, Item, ItemLifetime};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod bms;
pub mod engram;
pub mod executor_modes;
pub mod expert_cache;
pub mod expert_usage;
pub mod fitq2_admission;
pub mod saved_use;
pub mod rtx_onboard;
pub mod inventory;
pub mod graph_nodes;
pub mod planner;
pub mod runtime_memory;
pub mod shared_helpers;
pub mod pool;
pub mod reserve;
pub mod graph_reserve;
pub mod sampled_baseline;
pub mod attention;
pub mod residual;
mod solve;
pub mod spark;
pub mod unified_policy;
pub use engram::{
    plan_and_resolve_engram_placement, resolve_engram_placement,
    resolve_engram_placement_for_spark_plan,
};
pub use spark::{ComponentDemand, PreparedSparkLink, SparkAssignment, SparkBudgetInventory, SparkEndpointOwners, SparkIntakeCandidates, SparkIntakeMode, SparkIntakeOwners, SparkIoBytes, SparkLinkCandidate, SparkLinkOwners, SparkLoadOwners, SparkResidentLayout, SparkRingGeometry, SparkWaveOwners, SparkWaveStaging, SparkWorkerReserve, SparkWorkingSet, WorkingSetComponent};

pub use inventory::{ArchContext, GraphRank, GraphSet, Lifetime, ProgramSet, RuntimeSample, ARCH_CONTEXTS};
pub use pool::{prepare_pool, CoordinatorCard, PoolFacts, PoolMemory, PoolPolicy, AGENTIC_FLOOR_TOKENS};
pub use residual::{validate_layer_pipeline_lanes, LAYER_PIPELINE_MAX_LANES, hop_buffer_bytes, plan_hops, residual_homes, Hop, HopKind, HopLinkLayout, HopPoint, HopSpec, HopStorage, LayerExecutionPlan, LayerPlanError, ResidualHome, RoutedReplication, TerminalHome, Transition, HOP_SLOTS};
pub use solve::{solve, solve_frozen, solve_with_marks, MarkSelection};
pub use attention::{AttentionPlacement, ContextBuffers, ContextExchangeLayout, KvDemand, LayerOwnership, CONTEXT_EXCHANGES};

/// Weight residency is independent of future allocation bytes and CUDA baselines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentWeights(pub u64);

impl ResidentWeights {
    pub const DEFAULT_LIMIT: Self = Self(inventory::PRO_TOTAL_BYTES);

    pub fn check(self, gpu: u8, limit: Self) -> Result<(), PlacementError> {
        if self.0 > limit.0 {
            return Err(PlacementError::ResidentWeightLimit { gpu, required: self.0, limit: limit.0 });
        }
        Ok(())
    }

    pub fn checked_add(self, other: Self) -> Result<Self, PlacementError> {
        self.0.checked_add(other.0).map(Self)
            .ok_or(PlacementError::Overflow("resident weights"))
    }
}

/// What a request asks of the hardware, built by a family from its own
/// geometry; see `families::<family>`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementRequest {
    pub inventory: Inventory,
    /// Independent per-coordinator resident-weight ceiling, including drafters.
    pub resident_weight_limit: Option<ResidentWeights>,
    /// None selects the family default and permits memory-driven mode flips.
    pub attention_placement: Option<AttentionPlacement>,
    pub context_buffers: ContextBuffers,
    /// Owner of the prefix before the contiguous layer switch point.
    pub layers_first_gpu: u8,
    pub pool: PoolPolicy,
    /// One per backbone layer, in order.
    pub layers: Vec<LayerDemand>,
    /// Per-unit pool bytes each KV-owning GPU charges beside its layers'
    /// records (unit metadata, lane page tables), indexed by GPU.
    pub pool_overhead: Vec<u64>,
    /// Pool-indexed allocations that grow linearly to a fixed capacity.
    pub pool_bounded: Vec<BoundedDemand>,
    /// Non-layer items charged before the pool, per GPU.
    pub fixed: Vec<Demand>,
    /// Sequential loading-phase peaks above the baseline. Each phase is checked
    /// independently against physical free memory, before steady-state growth
    /// reserves, and is not retained beside the KV pool.
    pub startup: Vec<Demand>,
    /// Mandatory items the solver places on an allowed GPU (drafter, encoders).
    pub movables: Vec<Movable>,
    /// Workspace of a GPU's local expert arena, charged once on every GPU
    /// that holds a routed layer or an arena-sharing movable.
    pub expert_workspace: u64,
    /// Separate TP2 backbone workspace per rank; excludes TP1 movables.
    pub tp2_workspace: [u64; 2],
    /// Which fixes the plan: the pool (`Auto`) or the RTX expert layers.
    pub onboard: Onboard,
    /// GPUs (from GPU0) whose executors can hold whole routed layers.
    pub expert_gpus: usize,
    /// Compulsory routed prefix admitted before an automatic pool.
    pub minimum_expert_layers: usize,
    pub policy: LayerPolicy,
    /// What one residual hop moves, for the hops the chosen modes imply.
    pub hops: HopSpec,
    /// The modes and hops the family's executor runs; anything else is
    /// refused at plan time.
    pub executor: ExecutorModes,
}

impl PlacementRequest {
    /// A whole-owner cache has one extra scratch page on its owner and a small
    /// empty handle on every rank. Replace a formerly replicated scratch page.
    pub fn owner_local_kv_scratch(&mut self, replicated_group: &str, handle_bytes: u64)
        -> Result<(), PlacementError> {
        self.fixed.retain(|d| d.group != replicated_group);
        for gpu in 0..self.inventory.gpus.len() {
            self.fixed.push(Demand::new(gpu as u8, Category::Kv, "nonowner KV handles",
                (self.layers.len() as u64).checked_mul(handle_bytes)
                    .ok_or(PlacementError::Overflow("nonowner KV handles"))?, Basis::Formula));
        }
        for layer in &mut self.layers {
            layer.fixed_bytes = ModeBytes {
                whole: layer.kv_unit.unit_bytes_whole.checked_sub(handle_bytes)
                    .ok_or(PlacementError::Inventory("KV scratch page smaller than handle"))?,
                split: [0; 2],
            };
        }
        Ok(())
    }
}

/// Descend through pool-dependent inventories until both capacity and the
/// selected execution layout agree. A repeated layout is a refusal, not a
/// license to choose a family-private fallback or change a pinned pool.
pub fn settle_pool<K: Clone + PartialEq, T, E: From<PlacementError>>(
    mut state: (u64, K),
    mut trial: impl FnMut(u64, &K) -> Result<(u64, K, T), E>,
) -> Result<T, E> {
    let mut visited = Vec::new();
    loop {
        if visited.contains(&state) {
            return Err(PlacementError::Inventory("pool-dependent inventory cycle").into());
        }
        visited.push(state.clone());
        let (tokens, key, result) = trial(state.0, &state.1)?;
        if tokens > state.0 {
            return Err(PlacementError::Inventory("pool-dependent inventory did not descend").into());
        }
        if (tokens, &key) == (state.0, &state.1) { return Ok(result); }
        state = (tokens, key);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inventory {
    pub gpus: Vec<GpuBudget>,
    /// Spark expert ranks; 0 makes every routed layer mandatory on RTX.
    pub spark_ranks: usize,
    pub peer_access: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBudget {
    /// The device cap: physical total bounded by `GPU_MEMORY_CAP`.
    pub capacity_bytes: u64,
    /// The memory policy's named reserve (`reserve::gpu`): kept free inside the cap.
    pub reserve_bytes: u64,
    pub baseline: Baseline,
}

/// Where a GPU's free bytes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Baseline {
    /// Nothing allocated yet: the context/modules and every weight the
    /// planner already laid out (`loaded_bytes`) are charged here.
    Planned { context_bytes: u64, loaded_bytes: u64 },
    /// One CUDA sample after the context, modules and whatever the family
    /// loaded before admission; every demand in the request is still future.
    Measured { free_bytes: u64 },
}

impl GpuBudget {
    /// Bytes the request's demands may use.
    pub fn available(&self) -> u64 {
        match self.baseline {
            Baseline::Planned { context_bytes, loaded_bytes } => self.capacity_bytes
                .saturating_sub(self.reserve_bytes).saturating_sub(context_bytes).saturating_sub(loaded_bytes),
            Baseline::Measured { free_bytes } => free_bytes.saturating_sub(self.reserve_bytes),
        }
    }
}

/// Attention class of a layer: what the policy and the memory lever key on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionClass {
    /// DeepSeek V4/V4.1 compressed sparse attention (latent replicated under a split).
    Csa,
    Mla,
    Dsa,
    Gqa,
    Swa,
    Kda,
    Gdn,
    Gdp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerDemand {
    pub kind: AttentionClass,
    /// Coordinator weights of the layer that the solver charges per mode
    /// (0 when the family loads them before admission, inside the baseline).
    pub weights: ModeBytes,
    /// Pool bytes per unit: whole on the owner, or per rank under a split
    /// (halves for partitioned heads, full copies for replicated latents).
    pub kv_unit: KvDemand,
    /// Active state and prefix marks: replicated under context, owned under layers.
    pub fixed_bytes: ModeBytes,
    /// Side tables or other named allocations that follow this layer's mode.
    pub extra: Vec<LayerExtraDemand>,
    /// Whether this context layer exchanges a new candidate list.
    pub context_indexer: bool,
    /// Layers sharing an indexer/source must keep the same whole-layer owner.
    pub colocate: Option<u16>,
    /// Routed experts; `None` for a dense layer.
    pub experts: Option<ExpertCost>,
    /// The modes this build can execute for the layer, in preference order.
    pub modes: Vec<LayerMode>,
}

/// Residency of a layer's side allocation, independent of expert placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerResidency {
    /// Only the whole-width layer owner; split modes have no unique owner.
    Owner,
    /// The whole owner, or one full copy on each rank of a split layer.
    Replicated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExtraDemand {
    pub category: Category,
    pub group: String,
    pub bytes: u64,
    pub resident_weights: ResidentWeights,
    pub residency: LayerResidency,
    pub basis: Basis,
}

impl LayerExtraDemand {
    pub fn new(category: Category, group: impl Into<String>, bytes: u64,
        residency: LayerResidency, basis: Basis) -> Self {
        Self { category, group: group.into(), bytes, resident_weights: ResidentWeights::default(), residency, basis }
    }

    pub fn with_resident_weights(self, resident_weights: ResidentWeights) -> Self {
        Self { resident_weights, ..self }
    }

    pub fn on_gpu(&self, mode: LayerMode, gpu: usize) -> bool {
        match mode {
            LayerMode::Whole { gpu: owner, .. } => usize::from(owner) == gpu,
            LayerMode::HeadSplit | LayerMode::ContextSplit => self.residency == LayerResidency::Replicated,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeBytes {
    pub whole: u64,
    pub split: [u64; 2],
}

impl ModeBytes {
    pub fn replicated(bytes: u64) -> Self { Self { whole: bytes, split: [bytes, bytes] } }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bytes2 {
    pub resident: u64,
    /// Transient load peak beside the resident bytes.
    pub staging: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCost {
    pub whole: Bytes2,
    /// Each rank's half under TP2 (rank 0, rank 1); equal for even splits.
    pub half: [Bytes2; 2],
    /// Half-width TP2 layers exist for this build (placement PR 4): on two
    /// RTX with peer access the layer's RTX home is `RtxTp2`, never `RtxWhole`.
    pub tp2: bool,
    /// The selected homogeneous RTX package can execute this whole layer.
    pub whole_supported: bool,
    pub spark_ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode")]
pub enum LayerMode {
    /// Attention heads split over both GPUs; the residual is replicated.
    HeadSplit,
    /// Head-split projections with page-partitioned KV; residual replicated.
    ContextSplit,
    /// One GPU owns attention, KV and the layer's work.
    Whole { gpu: u8, ffn: FfnMode },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FfnMode {
    /// TP2 halves plus the fused all-reduce (PR 4).
    Split,
    /// The owner reduces (V4.1).
    Owner,
}

/// What a family's executor can run. The solver refuses a placement whose
/// layers would need another mode, and engines check the placement they are
/// handed against the same set before allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorModes {
    pub family: &'static str,
    /// Every mode the executor runs, on any layer.
    pub modes: &'static [LayerMode],
    /// Allowed homes for independently placed draft/MTP routed expert arenas
    /// (`Placement::draft_experts`); empty when the executor runs no separate
    /// solved draft expert residency.
    pub draft_experts: &'static [ExpertHome],
    /// Whether it runs hop points beyond the entry broadcast (ownership
    /// boundaries, split-FFN broadcasts, the exit hop to the head's GPU).
    pub hops: bool,
    /// What `auto` attention placement resolves to on two peer GPUs.
    pub attention: AttentionPlacement,
}

impl ExecutorModes {
    pub fn runs(&self, mode: LayerMode) -> bool {
        self.modes.contains(&mode)
    }

    /// Refuses `placement.draft_experts` unless its mode, expert home, layers,
    /// arena size, and unit-map fingerprints are supported by this executor.
    pub fn check_draft_experts(&self, placement: &Placement) -> Result<(), PlacementError> {
        let Some(draft) = &placement.draft_experts else {
            return Ok(());
        };
        if draft.layers.is_empty()
            || draft.layers.windows(2).any(|w| w[0] >= w[1])
            || draft.arena_bytes == 0
            || draft.unit_map_fingerprints.len() != draft.layers.len()
            || draft.unit_map_fingerprints.iter().any(String::is_empty)
        {
            return Err(PlacementError::UnsupportedDraftExperts {
                family: self.family,
                experts: draft.experts,
                reason: "draft expert placement requires non-empty strictly increasing layers, positive arena bytes, and one non-empty unit-map fingerprint per layer".into(),
            });
        }
        if !self.runs(draft.mode) {
            return Err(PlacementError::UnsupportedMode {
                family: self.family,
                layer: draft.layers[0],
                mode: draft.mode,
            });
        }
        if !self.draft_experts.contains(&draft.experts) {
            return Err(PlacementError::UnsupportedDraftExperts {
                family: self.family,
                experts: draft.experts,
                reason: format!("allowed draft expert homes: {:?}", self.draft_experts),
            });
        }
        if let ExpertHome::RtxWhole { gpu } = draft.experts {
            if !matches!(draft.mode, LayerMode::Whole { gpu: mode_gpu, .. } if mode_gpu == gpu) {
                return Err(PlacementError::UnsupportedDraftExperts {
                    family: self.family,
                    experts: draft.experts,
                    reason: format!("whole draft expert home on rtx{gpu} disagrees with mode {:?}", draft.mode),
                });
            }
        }
        Ok(())
    }

    /// Refuses `placement` unless every layer's mode, every hop, and any
    /// solved draft expert residency are ones this executor runs.
    pub fn check(&self, placement: &Placement) -> Result<(), PlacementError> {
        if let Some((layer, assignment)) = placement.layers.iter().enumerate().find(|(_, a)| !self.runs(a.mode)) {
            return Err(PlacementError::UnsupportedMode { family: self.family, layer, mode: assignment.mode });
        }
        self.check_draft_experts(placement)?;
        match placement.hops.iter().find(|h| h.at != HopPoint::Entry) {
            Some(hop) if !self.hops => Err(PlacementError::UnsupportedHop { family: self.family, hop: *hop }),
            _ => Ok(()),
        }
    }
}

/// Mode preference by attention class; classes absent use `default`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LayerPolicy {
    pub default: Vec<LayerMode>,
    pub by_kind: Vec<(AttentionClass, Vec<LayerMode>)>,
    /// Qualified, measured defaults per attention kind. Explicit CLI placement
    /// overrides these; the solver's memory lever cannot replace them.
    pub attention: Vec<(AttentionClass, AttentionPlacement)>,
    pub ownership: LayerOwnership,
    /// Whole-expert ownership, independent of the attention owner.
    pub expert_ownership: ExpertOwnership,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertOwnership {
    #[default]
    Contiguous,
}

impl LayerPolicy {
    pub fn preference(&self, kind: AttentionClass) -> &[LayerMode] {
        self.by_kind.iter().find(|(k, _)| *k == kind).map_or(&self.default, |(_, modes)| modes)
    }
}

/// A pool-indexed allocation: `(units + offset_units).min(cap_units)` entries.
/// Use this for bounded page tables or fixed-capacity staging, not a maximum
/// table charged at every pool size. Offsets include private reserved units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedDemand {
    pub gpu: u8,
    pub category: Category,
    pub group: String,
    pub bytes_per_unit: u64,
    pub offset_units: u64,
    pub cap_units: u64,
    pub basis: Basis,
}

impl BoundedDemand {
    pub fn bytes(&self, units: u64) -> Result<u64, PlacementError> {
        units.saturating_add(self.offset_units).min(self.cap_units)
            .checked_mul(self.bytes_per_unit)
            .ok_or(PlacementError::Overflow("bounded pool demand"))
    }
}

/// An opaque mandatory owner can mix checkpoint weights and runtime storage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MovablePart {
    pub memory: Bytes2,
    pub resident_weights: ResidentWeights,
}

impl MovablePart {
    pub fn new(memory: Bytes2, resident_weights: ResidentWeights) -> Self {
        Self { memory, resident_weights }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Demand {
    pub gpu: u8,
    pub category: Category,
    pub group: String,
    pub bytes: u64,
    /// Positive for already-loaded weights even when future allocation is zero.
    pub resident_weights: ResidentWeights,
    pub basis: Basis,
    pub lifetime: ItemLifetime,
    /// The driver requests behind `bytes` where the family lists them ([`Demand::listed`]); empty otherwise.
    pub requests: Vec<u64>,
}

impl Demand {
    pub fn new(gpu: u8, category: Category, group: impl Into<String>, bytes: u64, basis: Basis) -> Self {
        Self { gpu, category, group: group.into(), bytes, resident_weights: ResidentWeights::default(),
            basis, lifetime: ItemLifetime::ReadyResident, requests: Vec::new() }
    }

    /// A demand whose every device allocation is known: it owns their sum, and each rounds on its own.
    /// Empty planes (an owner the selected kernel does not allocate) are no request.
    pub fn listed(gpu: u8, category: Category, group: impl Into<String>, mut requests: Vec<u64>, basis: Basis) -> Self {
        requests.retain(|&bytes| bytes > 0);
        Self { bytes: requests.iter().sum(), requests, ..Self::new(gpu, category, group, 0, basis) }
    }

    pub fn with_resident_weights(self, resident_weights: ResidentWeights) -> Self {
        Self { resident_weights, ..self }
    }

    pub fn with_lifetime(self, lifetime: ItemLifetime) -> Self { Self { lifetime, ..self } }

    pub fn item(&self) -> Item {
        Item::new(self.category, self.group.clone(), "", self.bytes, self.basis).with_lifetime(self.lifetime)
    }

    /// This demand on `gpu`.
    pub fn on(self, gpu: u8) -> Self { Self { gpu, ..self } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovableId {
    /// dSpark stage experts (V4); loaded into the GPU's local expert arena.
    DsparkExperts,
    Drafter,
    Head,
    SparkIntake,
    Vision,
    Audio,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Movable {
    pub id: MovableId,
    /// Loaded in order; each part's staging is transient.
    pub parts: Vec<MovablePart>,
    /// Allowed GPUs; most free bytes for ordinary movables, best remaining
    /// pool capacity for candidates with conditional demands.
    pub allowed: Vec<u8>,
    /// Shares the GPU's local expert arena (workspace and peak accounting).
    pub expert_arena: bool,
    /// Additional fixed demands keyed by the selected placement GPU. An absent
    /// key adds nothing; dormant keys may name a present, currently disallowed GPU.
    pub conditional: Vec<MovableDemands>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MovableDemands {
    pub placement_gpu: u8,
    /// Charged on each demand's GPU, which need not be the movable's home.
    pub demands: Vec<Demand>,
}

/// The resolved RTX expert onboarding policy: `auto` or an exact routed-layer
/// count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "onboard", content = "value")]
pub enum Onboard {
    /// Reserve the pool target first, then place expert layers in what is
    /// left (Spark-free: every layer, the pool takes the rest).
    #[default]
    Auto,
    /// Exactly this many routed layers on RTX; the pool fills every
    /// remaining byte (clamped to the policy's ceiling) and is refused below
    /// its floor. TP2 halves count as one layer.
    Layers(usize),
}

impl Onboard {
    /// Routed layers this onboard fixes out of `routed`, or `None` for `Auto`.
    pub fn layers(self, routed: usize) -> Option<usize> {
        match self {
            Self::Auto => None,
            Self::Layers(n) => Some(n.min(routed)),
        }
    }
}

impl std::fmt::Display for Onboard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Layers(n) => write!(f, "{n}"),
        }
    }
}

impl std::str::FromStr for Onboard {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, String> {
        let text = text.trim();
        match text {
            "auto" | "" => Ok(Self::Auto),
            _ => text.parse().map(Self::Layers)
                .map_err(|_| format!("RTX expert layers must be auto or N (got {text:?})")),
        }
    }
}

/// The `RTX_EXPERT_LAYERS` / `--rtx-expert-layers` spelling before admission
/// resolves it against a checkpoint: `auto`, `all` (every routed layer of the
/// target model) or an exact layer count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OnboardSetting {
    #[default]
    Auto,
    /// Every routed-expert layer the target model runs; the drafter's and
    /// MTP's own experts are not counted.
    All,
    Layers(usize),
}

impl OnboardSetting {
    /// Resolve against the target's routed-expert layer count. `all` becomes
    /// the exact count, so a layout that cannot hold every layer refuses with
    /// that count instead of shrinking.
    pub fn resolve(self, routed: usize) -> Onboard {
        match self {
            Self::Auto => Onboard::Auto,
            Self::All => Onboard::Layers(routed),
            Self::Layers(n) => Onboard::Layers(n),
        }
    }
}

impl std::fmt::Display for OnboardSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::All => f.write_str("all"),
            Self::Layers(n) => write!(f, "{n}"),
        }
    }
}

impl std::str::FromStr for OnboardSetting {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, String> {
        let text = text.trim();
        match text {
            "auto" | "" => Ok(Self::Auto),
            "all" => Ok(Self::All),
            _ => text.parse().map(Self::Layers)
                .map_err(|_| format!("RTX expert layers must be auto, all or N (got {text:?})")),
        }
    }
}

/// What the solver decided. Equal requests give equal placements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    pub pool_tokens: u64,
    /// Per-rank pool demands beside the selected fixed and expert allocations.
    pub pool_limits: PoolLimits,
    pub attention_placement: AttentionPlacement,
    /// Resolved modes by attention kind, including mixed step-seven flips.
    pub attention_by_kind: Vec<(AttentionClass, AttentionPlacement)>,
    /// Context exchange bytes per row, each way (existing all-reduces excluded).
    pub peer_row_bytes: u64,
    /// The onboard this placement resolved: RTX-resident routed layers.
    pub onboard_layers: usize,
    /// The legacy solve's no-onboarding pool ceiling, when it computed one.
    /// Contract plans do not compute this counterfactual. Remove this field
    /// outright once the last family moves to the contract planner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pool_tokens_no_onboard: Option<u64>,
    pub layers: Vec<LayerAssignment>,
    pub movables: Vec<(MovableId, u8)>,
    /// Bounding whole-layer RTX expert range per GPU (`layers == 0`: none).
    /// Per-layer `experts` homes are authoritative; alternating owners have gaps.
    /// Under TP2 every GPU's range is empty and [`Placement::tp2`] holds the layers.
    pub expert_ranges: Vec<ExpertRange>,
    /// The residual's home at each layer boundary: before layer `i` at `i`,
    /// after the last layer at `layers.len()`.
    pub residual: Vec<ResidualHome>,
    /// Every residual move the layer modes imply, in execution order.
    pub hops: Vec<Hop>,
    /// TP2 RTX expert halves (placement PR 4): the first and the number of the
    /// routed layers whose halves live on both GPUs, with each GPU's arena peak.
    /// The per-layer `experts` homes say which layers those are; they may have gaps.
    pub tp2: Option<Tp2Range>,
    /// Independently placed draft/MTP expert residency (for example, Qwen4 MoE's
    /// native layer-40 MTP arena held whole on rank 0 across 1-RTX and 2-RTX).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_experts: Option<DraftExpertPlacement>,
    /// Every item the solver charged, per GPU (fixed demands, KV records,
    /// expert arenas); the baseline's loaded bytes are not repeated here.
    pub items: Vec<Vec<Item>>,
}

/// Independently placed draft/MTP routed expert residency solved alongside
/// target layers, validated by [`ExecutorModes::check`] and propagated into
/// `DeploymentSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftExpertPlacement {
    pub mode: LayerMode,
    pub experts: ExpertHome,
    pub layers: Vec<usize>,
    pub arena_bytes: u64,
    pub unit_map_fingerprints: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerAssignment {
    pub mode: LayerMode,
    pub experts: ExpertHome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "home")]
pub enum ExpertHome {
    Dense,
    /// Half-width layers on both GPUs (placement PR 4).
    RtxTp2,
    RtxWhole { gpu: u8 },
    Spark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertRange {
    pub first: usize,
    pub layers: usize,
    /// Arena peak: workspace, arena movables and every layer, with the
    /// largest transient load staging.
    pub peak_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tp2Range {
    pub first: usize,
    pub layers: usize,
    /// Each GPU's TP2 arena peak: workspace and half layers with transient
    /// load staging. Excludes the separate TP1 movable arena.
    pub peak_bytes: [u64; 2],
}

impl Placement {
    /// The `cuteafd plan --layout` line runtimes log once at admission.
    pub fn attention_summary(&self) -> String {
        if self.attention_by_kind.iter().any(|(_, mode)| *mode != self.attention_placement) {
            format!("mixed ({})", self.attention_by_kind.iter().map(|(kind, mode)| format!("{kind:?}={mode}")).collect::<Vec<_>>().join(", "))
        } else { self.attention_placement.to_string() }
    }

    pub fn summary(&self) -> String {
        let attention = self.attention_summary();
        let counterfactual = self.max_pool_tokens_no_onboard
            .map(|maximum| format!(" (max_pool_tokens_no_onboard={maximum})")).unwrap_or_default();
        let charged = self.hops.iter().filter(|h| h.charged()).count();
        let mut hops = if charged == 0 { String::new() } else { format!("; {charged} residual hops") };
        let direct: Vec<_> = self.hops.iter().filter(|h| h.storage == HopStorage::DirectInput).map(|h|
            format!("{:?} rtx{}->rtx{} {} B/row", h.at, h.from, h.to, h.row_bytes)).collect();
        if !direct.is_empty() {
            hops.push_str(&format!("; direct-input residual hops [{}] (no extra receive storage)", direct.join(", ")));
        }
        if let Some(t) = self.tp2 {
            let end = t.first + t.layers;
            let halves = self.layers.iter().enumerate().filter_map(|(layer, a)| (a.experts == ExpertHome::RtxTp2).then_some(layer))
                .collect::<Vec<_>>();
            // A family may give the cards other layers than the first ones.
            let halves = if halves.iter().all(|layer| (t.first..end).contains(layer)) { format!("{}..{end}", t.first) }
                else { format!("{halves:?}") };
            return format!("attention {attention}; pool {} tokens{counterfactual}; onboard {} RTX expert layers: rtx0/rtx1: {} TP2 expert layer halves ({halves}); arenas [{}, {}] B; TP1 dSpark {} B{hops}",
                self.pool_tokens, self.onboard_layers, t.layers,
                t.peak_bytes[0], t.peak_bytes[1], self.expert_ranges[0].peak_bytes);
        }
        let ranges = self.expert_ranges.iter().enumerate()
            .map(|(gpu, r)| format!("rtx{gpu} layers {:?} ({} B)", self.layers.iter().enumerate()
                .filter_map(|(layer, a)| (a.experts == ExpertHome::RtxWhole { gpu: gpu as u8 }).then_some(layer))
                .collect::<Vec<_>>(), r.peak_bytes))
            .collect::<Vec<_>>().join(", ");
        format!("attention {attention}; pool {} tokens{counterfactual}; onboard {} RTX expert layers: {ranges}{hops}",
            self.pool_tokens, self.onboard_layers)
    }
}

/// Pool costs on each rank, retained with the exact candidate that was fitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolLimits(pub Vec<PoolRankLimit>);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolRankLimit {
    pub gpu: u8,
    pub available_bytes: u64,
    pub max_units: u64,
    pub demands: Vec<PoolUnitDemand>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolUnitDemand {
    pub group: String,
    pub bytes_per_unit: u64,
    pub offset_units: u64,
    pub cap_units: u64,
}

impl std::fmt::Display for PoolLimits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fit = self.0.iter().map(|rank| rank.max_units).min().unwrap_or(u64::MAX);
        for (index, rank) in self.0.iter().enumerate() {
            if index > 0 { write!(f, "; ")?; }
            write!(f, "rtx{}{} fits {} units in {} bytes: ", rank.gpu,
                if rank.max_units == fit { " limiting" } else { "" }, rank.max_units, rank.available_bytes)?;
            for (index, demand) in rank.demands.iter().enumerate() {
                if index > 0 { write!(f, ", ")?; }
                write!(f, "{} {} bytes/unit", demand.group, demand.bytes_per_unit)?;
                if demand.offset_units > 0 || demand.cap_units < u64::MAX {
                    write!(f, " (offset {}, cap {})", demand.offset_units, demand.cap_units)?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PlacementError {
    #[error("explicit KV pool of {requested} tokens is below the compiled/max-context floor of {floor} tokens; increase --pool-tokens (POOL_TOKENS, or KV_POOL_SIZE for a byte pool), or lower --max-context-tokens (MAX_CONTEXT_TOKENS) to match")]
    RequestedBelowContext { requested: u64, floor: u64 },
    #[error("placement inventory is invalid: {0}")]
    Inventory(&'static str),
    #[error("placement cannot retain the minimum {minimum} complete exact-restore marks after fixed floors: {reason}")]
    PrefixMarks { minimum: u64, reason: String, #[source] source: Box<PlacementError> },
    #[error("no legal attention owner candidate fits; best attainable KV pool is {fit} tokens with selected-layer owners rtx0={rank0}, rtx1={rank1}: {source}")]
    OwnerCandidates { fit: u64, rank0: usize, rank1: usize, #[source] source: Box<PlacementError> },
    #[error("explicit KV pool of {requested} tokens does not fit beside admitted demands (fits {fit}); {limits}")]
    PoolDoesNotFit { requested: u64, fit: u64, limits: PoolLimits },
    #[error("{family} drafter was placed on rtx{gpu}, where this build has no executor for it")]
    DrafterHome { family: &'static str, gpu: u8 },
    #[error("rtx{gpu} resident weights need {required} bytes, over the {limit} byte weight budget")]
    ResidentWeightLimit { gpu: u8, required: u64, limit: u64 },
    #[error("startup phase {phase} needs {required} bytes on rtx{gpu}, but only {available} bytes are free")]
    StartupPeak { gpu: u8, phase: String, required: u64, available: u64 },
    #[error("KV pool and mandatory {what} do not fit on rtx{gpu}")]
    Mandatory { gpu: u8, what: String },
    #[error("{requested} RTX expert layers do not fit beside the fixed demands (at most {placed})")]
    ExpertLayers { requested: usize, placed: usize },
    #[error("KV pool of {pool} tokens is below the {floor}-token floor after {layers} RTX expert layers (short {short} tokens); {limits}")]
    BelowFloor { pool: u64, floor: u64, layers: usize, short: u64, limits: PoolLimits },
    #[error("Spark-free layout needs every routed layer on RTX: {placed} of {layers} fit")]
    SparkFree { layers: usize, placed: usize },
    #[error("layer {layer} has no mode this build executes (allowed {allowed:?})")]
    NoMode { layer: usize, allowed: Vec<LayerMode> },
    #[error("{family} cannot run layer {layer} as {mode:?}")]
    UnsupportedMode { family: &'static str, layer: usize, mode: LayerMode },
    #[error("layer {layer} demand {group} needs a unique owner, unavailable under {mode:?}")]
    OwnerDemand { layer: usize, group: String, mode: LayerMode },
    #[error("{family} cannot run the residual hop {hop:?}")]
    UnsupportedHop { family: &'static str, hop: Hop },
    #[error("{family} cannot run draft experts at {experts:?}: {reason}")]
    UnsupportedDraftExperts { family: &'static str, experts: ExpertHome, reason: String },
    #[error("{family} cannot run attention placement {mode}: {reason}")]
    AttentionPlacement { family: &'static str, mode: AttentionPlacement, reason: &'static str },
    #[error("{family} attention placement context needs the context-split programs ({programs}); this build's programs manifest lacks at least one of them — export the context-split kernels or request `heads`")]
    MissingContextPrograms { family: &'static str, programs: String },
    #[error("placement arithmetic overflows: {0}")]
    Overflow(&'static str),
    #[error("{what} dma-buf alignment failed: {source}")]
    DmabufAlignment {
        what: &'static str,
        #[source]
        source: cuteafd_core::remote_arena::DmabufAlignmentError,
    },
}

impl From<PlacementError> for crate::serving_capacity::CacheGeometryError {
    fn from(error: PlacementError) -> Self {
        Self::ResidentTensor { name: "placement".into(), what: error.to_string() }
    }
}

#[cfg(test)]
mod tests;
