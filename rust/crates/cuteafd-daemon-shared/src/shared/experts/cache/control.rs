//! Format-neutral expert paging controller state machine (`#1769`, v11 step 1a-2).
//!
//! Decouples cross-thread mode/goal requests from step-boundary enforcement on the engine thread:
//! - Any thread holding a [`ControllerHandle`] may request [`Mode::Run`], [`Mode::Hold`], or
//!   [`Mode::Locked`], install or clear a validated [`Goal`], and read a [`Status`] snapshot.
//! - The engine thread applies queued requests strictly at unpinned step boundaries
//!   ([`Controller::apply_boundary`]), never inside a speculative draft+verify round.
//! - [`ReportedMode::Locked`] is reported only once `in_flight == 0 && ready_to_commit == 0`
//!   (and any active goal is resident-matched); while draining it reports [`ReportedMode::Locking`].
//! - Structural gate predicates on [`Controller`] cover swap ordering, commits, both decode-share
//!   decision sites (`tick_at_inner` and `take_decode_sets_at`), direct decode-share mutations
//!   (group switches, 10 s untimed expiry, `take_decode_sets`), prefill-set changes, finish-time
//!   dropping, and unconditional use counting.
//!
//! This module is intentionally self-contained with zero I/O and zero coupling to `driver.rs` or
//! any specific weight format.

use super::policy::{LayerPolicySpec, SwapPoolKey};
use cuteafd_core::expert_cache::resident_bitset_words;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Requested paging controller mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Normal adaptive residency and share control.
    #[default]
    Run,
    /// Stop ordering new swaps; continue committing in-flight/ready moves and running share rules.
    Hold,
    /// Stop ordering new swaps and freeze decode/prefill sets immediately; commit in-flight/ready
    /// moves until drained, then freeze the residency map as well.
    Locked,
}

/// Effective mode reported by the controller at the latest unpinned step boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportedMode {
    #[default]
    Run,
    Hold,
    /// Transitioning to [`ReportedMode::Locked`]: share/prefill sets and finish times are already
    /// frozen, while remaining goal moves or in-flight/ready transfers drain.
    Locking,
    /// Settled lock: `in_flight == 0`, `ready_to_commit == 0`, and any active goal is satisfied.
    Locked,
}

/// Typed validation and layout errors returned by the paging controller.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ControlError {
    #[error("layer {layer_id} invalid layout: {reason}")]
    InvalidLayerLayout { layer_id: usize, reason: String },
    #[error("missing layer {layer_id} in goal or residency map")]
    MissingLayer { layer_id: usize },
    #[error("unknown layer {layer_id} not present in controller layout")]
    UnknownLayer { layer_id: usize },
    #[error("layer {layer_id} duplicate expert {expert_id} in {field}")]
    DuplicateExpert {
        layer_id: usize,
        expert_id: usize,
        field: &'static str,
    },
    #[error("layer {layer_id} expert {expert_id} out of range (total_experts={total_experts})")]
    ExpertOutOfRange {
        layer_id: usize,
        expert_id: usize,
        total_experts: usize,
    },
    #[error("layer {layer_id} fixed resident expert {expert_id} cannot be evicted")]
    FixedResidentMissing { layer_id: usize, expert_id: usize },
    #[error("layer {layer_id} ineligible expert {expert_id} cannot be made resident")]
    IneligibleExpert { layer_id: usize, expert_id: usize },
    #[error(
        "layer {layer_id} pool {pool_id} resident count mismatch (expected {expected}, actual {actual})"
    )]
    PoolQuotaMismatch {
        layer_id: usize,
        pool_id: usize,
        expected: usize,
        actual: usize,
    },
    #[error("layer {layer_id} decode_on_card expert {expert_id} is not in resident set")]
    DecodeNotSubsetOfResident { layer_id: usize, expert_id: usize },
}

/// Format-neutral slot-pool constraints for one swappable layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerLayout {
    pub total_experts: usize,
    /// Pool ID (`0..`) for each expert `0..total_experts`, or `None` for fixed/ineligible experts.
    pub expert_pools: Vec<Option<usize>>,
    /// Experts with `expert_pools[e].is_none()` that must remain resident.
    pub fixed_residents: BTreeSet<usize>,
    /// Required resident slot count for each swappable pool ID.
    pub pool_quotas: BTreeMap<usize, usize>,
    pool_keys: BTreeMap<usize, SwapPoolKey>,
}

impl LayerLayout {
    /// Construct and validate a format-neutral layer layout.
    pub fn new(
        layer_id: usize,
        total_experts: usize,
        expert_pools: Vec<Option<usize>>,
        fixed_residents: BTreeSet<usize>,
        pool_quotas: BTreeMap<usize, usize>,
    ) -> Result<Self, ControlError> {
        Self::build(
            layer_id,
            total_experts,
            expert_pools,
            fixed_residents,
            pool_quotas,
            BTreeMap::new(),
        )
    }

    /// Convenience constructor for a single uniform swappable pool with no fixed residents.
    pub fn uniform(
        layer_id: usize,
        total_experts: usize,
        resident_count: usize,
    ) -> Result<Self, ControlError> {
        Self::new(
            layer_id,
            total_experts,
            vec![Some(0); total_experts],
            BTreeSet::new(),
            BTreeMap::from([(0, resident_count)]),
        )
    }

    /// Derive a format-neutral layer layout from an existing [`LayerPolicySpec`].
    pub fn from_policy_spec(spec: &LayerPolicySpec) -> Result<Self, ControlError> {
        let layer_id = spec.layer_id;
        if spec.total_experts == 0 || spec.expert_pools.len() != spec.total_experts {
            return Err(ControlError::InvalidLayerLayout {
                layer_id,
                reason: format!(
                    "expert_pools len {} != total_experts {}",
                    spec.expert_pools.len(),
                    spec.total_experts
                ),
            });
        }
        let mut sorted_keys: Vec<SwapPoolKey> =
            spec.expert_pools.iter().flatten().copied().collect();
        sorted_keys.sort_unstable();
        sorted_keys.dedup();
        let mut pool_keys = BTreeMap::new();
        let mut pool_quotas = BTreeMap::new();
        for (pool_id, key) in sorted_keys.iter().copied().enumerate() {
            pool_keys.insert(pool_id, key);
            pool_quotas.insert(pool_id, 0);
        }
        let expert_pools: Vec<Option<usize>> = spec
            .expert_pools
            .iter()
            .map(|opt| {
                opt.map(|key| {
                    sorted_keys
                        .binary_search(&key)
                        .expect("pool key derived from expert_pools")
                })
            })
            .collect();
        let mut seen = BTreeSet::new();
        let mut fixed_residents = BTreeSet::new();
        for &eid in &spec.initial_resident {
            if eid >= spec.total_experts {
                return Err(ControlError::ExpertOutOfRange {
                    layer_id,
                    expert_id: eid,
                    total_experts: spec.total_experts,
                });
            }
            if !seen.insert(eid) {
                return Err(ControlError::DuplicateExpert {
                    layer_id,
                    expert_id: eid,
                    field: "initial_resident",
                });
            }
            match expert_pools[eid] {
                Some(pool_id) => *pool_quotas.entry(pool_id).or_insert(0) += 1,
                None => {
                    fixed_residents.insert(eid);
                }
            }
        }
        Self::build(
            layer_id,
            spec.total_experts,
            expert_pools,
            fixed_residents,
            pool_quotas,
            pool_keys,
        )
    }

    fn build(
        layer_id: usize,
        total_experts: usize,
        expert_pools: Vec<Option<usize>>,
        fixed_residents: BTreeSet<usize>,
        pool_quotas: BTreeMap<usize, usize>,
        pool_keys: BTreeMap<usize, SwapPoolKey>,
    ) -> Result<Self, ControlError> {
        if total_experts == 0 {
            return Err(ControlError::InvalidLayerLayout {
                layer_id,
                reason: "total_experts must be > 0".to_owned(),
            });
        }
        if expert_pools.len() != total_experts {
            return Err(ControlError::InvalidLayerLayout {
                layer_id,
                reason: format!(
                    "expert_pools len {} != total_experts {total_experts}",
                    expert_pools.len()
                ),
            });
        }
        let mut pool_capacities: BTreeMap<usize, usize> = BTreeMap::new();
        for &pool in &expert_pools {
            if let Some(pool_id) = pool {
                *pool_capacities.entry(pool_id).or_insert(0) += 1;
            }
        }
        for &pool_id in pool_capacities.keys() {
            if !pool_quotas.contains_key(&pool_id) {
                return Err(ControlError::InvalidLayerLayout {
                    layer_id,
                    reason: format!("missing quota for pool {pool_id}"),
                });
            }
        }
        for (&pool_id, &quota) in &pool_quotas {
            let cap = pool_capacities.get(&pool_id).copied().unwrap_or(0);
            if quota > cap {
                return Err(ControlError::InvalidLayerLayout {
                    layer_id,
                    reason: format!("pool {pool_id} quota {quota} exceeds capacity {cap}"),
                });
            }
        }
        for &eid in &fixed_residents {
            if eid >= total_experts {
                return Err(ControlError::ExpertOutOfRange {
                    layer_id,
                    expert_id: eid,
                    total_experts,
                });
            }
            if expert_pools[eid].is_some() {
                return Err(ControlError::InvalidLayerLayout {
                    layer_id,
                    reason: format!("fixed resident {eid} is assigned to a swappable pool"),
                });
            }
        }
        Ok(Self {
            total_experts,
            expert_pools,
            fixed_residents,
            pool_quotas,
            pool_keys,
        })
    }

    /// Original policy [`SwapPoolKey`] for `pool_id` when constructed via [`Self::from_policy_spec`].
    pub fn pool_key(&self, pool_id: usize) -> Option<SwapPoolKey> {
        self.pool_keys.get(&pool_id).copied()
    }

    fn validate_residents(
        &self,
        layer_id: usize,
        residents: &BTreeSet<usize>,
    ) -> Result<(), ControlError> {
        let mut counts: BTreeMap<usize, usize> =
            self.pool_quotas.keys().map(|&pool_id| (pool_id, 0)).collect();
        for &eid in residents {
            if eid >= self.total_experts {
                return Err(ControlError::ExpertOutOfRange {
                    layer_id,
                    expert_id: eid,
                    total_experts: self.total_experts,
                });
            }
            match self.expert_pools[eid] {
                Some(pool_id) => {
                    *counts.entry(pool_id).or_insert(0) += 1;
                }
                None => {
                    if !self.fixed_residents.contains(&eid) {
                        return Err(ControlError::IneligibleExpert {
                            layer_id,
                            expert_id: eid,
                        });
                    }
                }
            }
        }
        for &eid in &self.fixed_residents {
            if !residents.contains(&eid) {
                return Err(ControlError::FixedResidentMissing {
                    layer_id,
                    expert_id: eid,
                });
            }
        }
        for (&pool_id, &expected) in &self.pool_quotas {
            let actual = counts.get(&pool_id).copied().unwrap_or(0);
            if actual != expected {
                return Err(ControlError::PoolQuotaMismatch {
                    layer_id,
                    pool_id,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }
}

/// Immutable per-layer schema against which goals and residency snapshots are validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalLayout {
    layers: BTreeMap<usize, LayerLayout>,
}

impl GoalLayout {
    pub fn new(layers: BTreeMap<usize, LayerLayout>) -> Self {
        Self { layers }
    }

    /// Build a layout from existing [`LayerPolicySpec`] entries, rejecting duplicate layer IDs.
    pub fn from_policy_specs(specs: &[LayerPolicySpec]) -> Result<Self, ControlError> {
        let mut layers = BTreeMap::new();
        for spec in specs {
            let layer = LayerLayout::from_policy_spec(spec)?;
            if layers.insert(spec.layer_id, layer).is_some() {
                return Err(ControlError::InvalidLayerLayout {
                    layer_id: spec.layer_id,
                    reason: "duplicate layer_id".to_owned(),
                });
            }
        }
        Ok(Self { layers })
    }

    pub fn layers(&self) -> &BTreeMap<usize, LayerLayout> {
        &self.layers
    }

    pub fn layer(&self, layer_id: usize) -> Option<&LayerLayout> {
        self.layers.get(&layer_id)
    }

    pub fn pool_key(&self, layer_id: usize, pool_id: usize) -> Option<SwapPoolKey> {
        self.layers.get(&layer_id)?.pool_key(pool_id)
    }

    /// Validate a complete per-layer resident map against all layer and pool-quota constraints.
    pub fn validate_residents(
        &self,
        residents: &BTreeMap<usize, BTreeSet<usize>>,
    ) -> Result<(), ControlError> {
        for &layer_id in residents.keys() {
            if !self.layers.contains_key(&layer_id) {
                return Err(ControlError::UnknownLayer { layer_id });
            }
        }
        for (&layer_id, layout) in &self.layers {
            let set = residents
                .get(&layer_id)
                .ok_or(ControlError::MissingLayer { layer_id })?;
            layout.validate_residents(layer_id, set)?;
        }
        Ok(())
    }

    /// Strictly validate every layer, pool slot count, expert bound, and `decode_on_card` subset.
    pub fn validate_goal(&self, goal: &Goal) -> Result<(), ControlError> {
        for &layer_id in goal.layers.keys() {
            if !self.layers.contains_key(&layer_id) {
                return Err(ControlError::UnknownLayer { layer_id });
            }
        }
        for (&layer_id, layout) in &self.layers {
            let layer_goal = goal
                .layers
                .get(&layer_id)
                .ok_or(ControlError::MissingLayer { layer_id })?;
            layout.validate_residents(layer_id, &layer_goal.resident)?;
            if let Some(decode_set) = &layer_goal.decode_on_card {
                for &eid in decode_set {
                    if eid >= layout.total_experts {
                        return Err(ControlError::ExpertOutOfRange {
                            layer_id,
                            expert_id: eid,
                            total_experts: layout.total_experts,
                        });
                    }
                    if !layer_goal.resident.contains(&eid) {
                        return Err(ControlError::DecodeNotSubsetOfResident {
                            layer_id,
                            expert_id: eid,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

fn unique_set(
    layer_id: usize,
    experts: &[usize],
    field: &'static str,
) -> Result<BTreeSet<usize>, ControlError> {
    let mut set = BTreeSet::new();
    for &expert_id in experts {
        if !set.insert(expert_id) {
            return Err(ControlError::DuplicateExpert {
                layer_id,
                expert_id,
                field,
            });
        }
    }
    Ok(set)
}

/// Target residency (and optional decode share subset) for one swappable layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerGoal {
    pub resident: BTreeSet<usize>,
    /// Optional subset of `resident` computed on the card during decode.
    ///
    /// When `None` (goal derived from an explicit map, static estimate, or saved use),
    /// [`Self::effective_decode_on_card`] defaults to all experts in `resident` so two servers
    /// assigned the same map compute identically. When preserving `current` without a goal, the
    /// caller keeps the existing decode share instead.
    pub decode_on_card: Option<BTreeSet<usize>>,
}

impl LayerGoal {
    pub fn new(resident: BTreeSet<usize>, decode_on_card: Option<BTreeSet<usize>>) -> Self {
        Self {
            resident,
            decode_on_card,
        }
    }

    /// Construct from raw slices, explicitly rejecting duplicate expert IDs.
    pub fn from_slices(
        layer_id: usize,
        resident: &[usize],
        decode_on_card: Option<&[usize]>,
    ) -> Result<Self, ControlError> {
        let resident = unique_set(layer_id, resident, "resident")?;
        let decode_on_card = decode_on_card
            .map(|slice| unique_set(layer_id, slice, "decode_on_card"))
            .transpose()?;
        Ok(Self {
            resident,
            decode_on_card,
        })
    }

    /// Decode-on-card expert set for this layer, defaulting to all residents when `None`.
    pub fn effective_decode_on_card(&self) -> &BTreeSet<usize> {
        self.decode_on_card.as_ref().unwrap_or(&self.resident)
    }

    /// Encode [`Self::effective_decode_on_card`] as `ceil(total_experts / 64)` `u64` words.
    pub fn decode_on_card_words(
        &self,
        layer_id: usize,
        total_experts: usize,
    ) -> Result<Vec<u64>, ControlError> {
        let mut words = vec![0u64; resident_bitset_words(total_experts)];
        for &expert_id in self.effective_decode_on_card() {
            if expert_id >= total_experts {
                return Err(ControlError::ExpertOutOfRange {
                    layer_id,
                    expert_id,
                    total_experts,
                });
            }
            words[expert_id / 64] |= 1u64 << (expert_id % 64);
        }
        Ok(words)
    }
}

/// Complete target residency map across all swappable layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Goal {
    pub layers: BTreeMap<usize, LayerGoal>,
}

impl Goal {
    pub fn new(layers: BTreeMap<usize, LayerGoal>) -> Self {
        Self { layers }
    }

    /// Construct a goal from per-layer resident sets with `decode_on_card = None` (all residents
    /// run on card once reached).
    pub fn from_resident_maps(residents: BTreeMap<usize, BTreeSet<usize>>) -> Self {
        let layers = residents
            .into_iter()
            .map(|(layer_id, resident)| (layer_id, LayerGoal::new(resident, None)))
            .collect();
        Self { layers }
    }

    /// Extract per-layer target resident sets.
    pub fn resident_maps(&self) -> BTreeMap<usize, BTreeSet<usize>> {
        self.layers
            .iter()
            .map(|(&layer_id, goal)| (layer_id, goal.resident.clone()))
            .collect()
    }

    /// Extract effective per-layer `decode_on_card` sets (all residents where `None`).
    pub fn effective_decode_on_card(&self) -> BTreeMap<usize, BTreeSet<usize>> {
        self.layers
            .iter()
            .map(|(&layer_id, goal)| (layer_id, goal.effective_decode_on_card().clone()))
            .collect()
    }
}

/// One exact `(evict, promote)` move required to bring `current` closer to `goal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoalMove {
    pub layer_id: usize,
    pub pool_id: usize,
    pub promote_expert: usize,
    pub evict_expert: usize,
    pub promote_score: f64,
    pub evict_score: f64,
}

/// Compute the exact per-layer, per-pool difference between `current` and `goal` with zero
/// threshold and zero throttle, ordered most-used-first by `promote_score` (and coldest-first on
/// victims within each pool).
///
/// Returns an empty vector when `current` already matches `goal`.
pub fn goal_diff(
    layout: &GoalLayout,
    current: &BTreeMap<usize, BTreeSet<usize>>,
    goal: &Goal,
    mut use_score: impl FnMut(usize, usize) -> f64,
) -> Result<Vec<GoalMove>, ControlError> {
    layout.validate_residents(current)?;
    layout.validate_goal(goal)?;

    let mut moves = Vec::new();
    for (&layer_id, layer_layout) in layout.layers() {
        let cur_set = &current[&layer_id];
        let goal_set = &goal.layers[&layer_id].resident;
        let mut admit_by_pool: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        let mut evict_by_pool: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

        for &eid in goal_set.difference(cur_set) {
            let Some(pool_id) = layer_layout.expert_pools[eid] else {
                continue;
            };
            admit_by_pool
                .entry(pool_id)
                .or_default()
                .push((eid, use_score(layer_id, eid)));
        }
        for &eid in cur_set.difference(goal_set) {
            let Some(pool_id) = layer_layout.expert_pools[eid] else {
                continue;
            };
            evict_by_pool
                .entry(pool_id)
                .or_default()
                .push((eid, use_score(layer_id, eid)));
        }

        for (pool_id, mut to_admit) in admit_by_pool {
            let mut to_evict = evict_by_pool.remove(&pool_id).unwrap_or_default();
            debug_assert_eq!(to_admit.len(), to_evict.len());
            // Promote hottest needed experts first; tie-break ascending expert_id.
            to_admit.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            // Evict coldest unneeded experts first; tie-break descending expert_id.
            to_evict.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            for ((promote_expert, promote_score), (evict_expert, evict_score)) in
                to_admit.into_iter().zip(to_evict)
            {
                moves.push(GoalMove {
                    layer_id,
                    pool_id,
                    promote_expert,
                    evict_expert,
                    promote_score,
                    evict_score,
                });
            }
        }
    }

    // Deterministic global order: most-used promote candidate first, coldest victim second,
    // then ascending (layer_id, pool_id, promote_expert, evict_expert).
    moves.sort_by(|a, b| {
        b.promote_score
            .total_cmp(&a.promote_score)
            .then_with(|| a.evict_score.total_cmp(&b.evict_score))
            .then_with(|| a.layer_id.cmp(&b.layer_id))
            .then_with(|| a.pool_id.cmp(&b.pool_id))
            .then_with(|| a.promote_expert.cmp(&b.promote_expert))
            .then_with(|| a.evict_expert.cmp(&b.evict_expert))
    });
    Ok(moves)
}

/// Count exact remaining single-expert swaps (`sum_layer |goal \ current|`).
pub fn goal_remaining_count(
    layout: &GoalLayout,
    current: &BTreeMap<usize, BTreeSet<usize>>,
    goal: &Goal,
) -> Result<usize, ControlError> {
    layout.validate_residents(current)?;
    layout.validate_goal(goal)?;
    Ok(goal_remaining_count_unchecked(current, goal))
}

fn goal_remaining_count_unchecked(
    current: &BTreeMap<usize, BTreeSet<usize>>,
    goal: &Goal,
) -> usize {
    goal.layers
        .iter()
        .map(|(layer_id, layer_goal)| layer_goal.resident.difference(&current[layer_id]).count())
        .sum()
}

/// Engine-thread snapshot passed to [`Controller::apply_boundary`].
#[derive(Debug, Clone, Copy)]
pub struct BoundarySnapshot<'a> {
    pub epoch: u64,
    /// True while a speculative draft+verify round holds the map pinned. Pending requests are
    /// deferred until `!pinned`.
    pub pinned: bool,
    pub in_flight: usize,
    pub ready_to_commit: usize,
    pub current_residents: &'a BTreeMap<usize, BTreeSet<usize>>,
}

/// Serializable controller snapshot exposed to status/admin callers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    pub requested_mode: Mode,
    pub reported_mode: ReportedMode,
    pub has_goal: bool,
    pub goal_remaining_moves: usize,
    pub settled_epoch: Option<u64>,
    pub map_epoch: u64,
    pub pending_request: bool,
    pub in_flight: usize,
    pub ready_to_commit: usize,
}

/// Result of one [`Controller::apply_boundary`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryOutcome {
    /// True when one or more queued requests took effect at this unpinned boundary.
    pub applied_pending: bool,
    /// Emitted once when an active goal becomes resident-matched and drained (`in_flight == 0 &&
    /// ready_to_commit == 0`), carrying the per-layer `decode_on_card` sets to install (defaulting
    /// to all residents when the goal left `decode_on_card` as `None`).
    ///
    /// If installing these sets advances `global_epoch`, call [`Controller::record_epoch_change`]
    /// and re-run [`Controller::apply_boundary`] so `settled_epoch` reflects the new epoch.
    pub apply_decode_goal: Option<BTreeMap<usize, BTreeSet<usize>>>,
    pub status: Status,
}

#[derive(Debug, Clone)]
enum PendingRequest {
    SetMode(Mode),
    SetGoal { goal: Goal, after: Mode },
    ClearGoal,
}

#[derive(Debug, Clone)]
struct ActiveGoal {
    goal: Goal,
    after: Mode,
    decode_goal_emitted: bool,
}

#[derive(Debug, Clone, Copy)]
struct LocalState {
    requested_mode: Mode,
    reported_mode: ReportedMode,
    has_goal: bool,
    goal_remaining_moves: usize,
}

struct Inner {
    layout: Arc<GoalLayout>,
    requested_mode: Mode,
    reported_mode: ReportedMode,
    active_goal: Option<ActiveGoal>,
    goal_remaining_moves: usize,
    settled_epoch: Option<u64>,
    map_epoch: u64,
    in_flight: usize,
    ready_to_commit: usize,
    pending: VecDeque<PendingRequest>,
}

impl Inner {
    fn status(&self) -> Status {
        Status {
            requested_mode: self.requested_mode,
            reported_mode: self.reported_mode,
            has_goal: self.active_goal.is_some(),
            goal_remaining_moves: self.goal_remaining_moves,
            settled_epoch: self.settled_epoch,
            map_epoch: self.map_epoch,
            pending_request: !self.pending.is_empty(),
            in_flight: self.in_flight,
            ready_to_commit: self.ready_to_commit,
        }
    }

    fn local_state(&self) -> LocalState {
        LocalState {
            requested_mode: self.requested_mode,
            reported_mode: self.reported_mode,
            has_goal: self.active_goal.is_some(),
            goal_remaining_moves: self.goal_remaining_moves,
        }
    }
}

/// Cloneable thread-safe handle for submitting requests and reading [`Status`] from any thread.
#[derive(Clone)]
pub struct ControllerHandle {
    layout: Arc<GoalLayout>,
    shared: Arc<Mutex<Inner>>,
}

impl ControllerHandle {
    /// Queue a mode transition (`Run`, `Hold`, or `Locked`). Applied at the next unpinned
    /// boundary. Cancels any active goal once applied.
    pub fn set_mode(&self, mode: Mode) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::SetMode(mode));
    }

    /// Strictly validate `goal` and queue migration toward it, transitioning to `after` once
    /// resident-matched and drained.
    ///
    /// Pass `after = Mode::Hold` or `after = Mode::Locked` to keep the target residency and
    /// observe a `settled_epoch`. If `after = Mode::Run`, normal adaptive policy resumes once the
    /// goal completes and will move away from the goal again (`settled_epoch` becomes `None`).
    pub fn set_goal(&self, goal: Goal, after: Mode) -> Result<(), ControlError> {
        self.layout.validate_goal(&goal)?;
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::SetGoal { goal, after });
        Ok(())
    }

    /// Queue clearing any active goal at the next unpinned boundary. The current `requested_mode`
    /// remains in force (`Locking` continues draining into `Locked`; `Hold` stays held; `Run`
    /// resumes normal policy swaps).
    pub fn clear_goal(&self) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::ClearGoal);
    }

    /// Read a point-in-time controller status snapshot.
    pub fn status(&self) -> Status {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).status()
    }
}

/// Engine-thread-owned expert paging controller.
///
/// Gate methods read a local engine-thread mirror updated inside [`Self::apply_boundary`],
/// [`Self::record_epoch_change`], and [`Self::note_in_flight`], avoiding mutex contention on
/// per-step checks.
pub struct Controller {
    layout: Arc<GoalLayout>,
    shared: Arc<Mutex<Inner>>,
    local: LocalState,
}

impl Controller {
    pub fn new(layout: GoalLayout, initial_epoch: u64) -> Self {
        let layout = Arc::new(layout);
        let local = LocalState {
            requested_mode: Mode::Run,
            reported_mode: ReportedMode::Run,
            has_goal: false,
            goal_remaining_moves: 0,
        };
        let shared = Arc::new(Mutex::new(Inner {
            layout: Arc::clone(&layout),
            requested_mode: Mode::Run,
            reported_mode: ReportedMode::Run,
            active_goal: None,
            goal_remaining_moves: 0,
            settled_epoch: None,
            map_epoch: initial_epoch,
            in_flight: 0,
            ready_to_commit: 0,
            pending: VecDeque::new(),
        }));
        Self {
            layout,
            shared,
            local,
        }
    }

    pub fn handle(&self) -> ControllerHandle {
        ControllerHandle {
            layout: Arc::clone(&self.layout),
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn layout(&self) -> &GoalLayout {
        &self.layout
    }

    pub fn status(&self) -> Status {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).status()
    }

    /// Current active goal, if any.
    pub fn active_goal(&self) -> Option<Goal> {
        self.shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_goal
            .as_ref()
            .map(|active| active.goal.clone())
    }

    /// True while an active goal still has unapplied expert moves (`goal_remaining_moves > 0`).
    /// When true, the engine should source new swaps from [`Self::next_goal_moves`] rather than
    /// the adaptive policy.
    pub fn is_moving_to_goal(&self) -> bool {
        self.local.has_goal && self.local.goal_remaining_moves > 0
    }

    /// Convenience forwarding to [`ControllerHandle::set_mode`].
    pub fn set_mode(&self, mode: Mode) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::SetMode(mode));
    }

    /// Convenience forwarding to [`ControllerHandle::set_goal`].
    pub fn set_goal(&self, goal: Goal, after: Mode) -> Result<(), ControlError> {
        self.layout.validate_goal(&goal)?;
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::SetGoal { goal, after });
        Ok(())
    }

    /// Convenience forwarding to [`ControllerHandle::clear_goal`].
    pub fn clear_goal(&self) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.push_back(PendingRequest::ClearGoal);
    }

    /// Record a map or share epoch change immediately, clearing any prior `settled_epoch`.
    pub fn record_epoch_change(&mut self, epoch: u64) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if epoch != inner.map_epoch {
            inner.map_epoch = epoch;
            inner.settled_epoch = None;
        }
        self.local = inner.local_state();
    }

    /// Update observed transfer counts immediately. Any non-zero count clears `settled_epoch` and
    /// demotes `Locked` back to `Locking` so `Locked` is never reported with work under way.
    pub fn note_in_flight(&mut self, in_flight: usize, ready_to_commit: usize) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.in_flight = in_flight;
        inner.ready_to_commit = ready_to_commit;
        if in_flight > 0 || ready_to_commit > 0 {
            inner.settled_epoch = None;
            if inner.reported_mode == ReportedMode::Locked {
                inner.reported_mode = ReportedMode::Locking;
            }
        }
        self.local = inner.local_state();
    }

    /// Apply queued mode/goal transitions (strictly when `!snapshot.pinned`), refresh remaining
    /// goal moves, update [`ReportedMode`] and `settled_epoch`, and emit any one-shot goal
    /// `decode_on_card` update once the goal is resident-matched and drained.
    pub fn apply_boundary(
        &mut self,
        snapshot: BoundarySnapshot<'_>,
    ) -> Result<BoundaryOutcome, ControlError> {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());

        if !snapshot.pinned {
            let needs_residents = inner.active_goal.is_some()
                || inner
                    .pending
                    .iter()
                    .any(|req| matches!(req, PendingRequest::SetGoal { .. }));
            if needs_residents {
                self.layout.validate_residents(snapshot.current_residents)?;
            }
        }

        inner.in_flight = snapshot.in_flight;
        inner.ready_to_commit = snapshot.ready_to_commit;
        if snapshot.epoch != inner.map_epoch {
            inner.map_epoch = snapshot.epoch;
            inner.settled_epoch = None;
        }
        if snapshot.in_flight > 0 || snapshot.ready_to_commit > 0 {
            inner.settled_epoch = None;
            if inner.reported_mode == ReportedMode::Locked {
                inner.reported_mode = ReportedMode::Locking;
            }
        }

        if snapshot.pinned {
            // Never alter active mode, goal, or gates inside a pinned speculative round.
            self.local = inner.local_state();
            return Ok(BoundaryOutcome {
                applied_pending: false,
                apply_decode_goal: None,
                status: inner.status(),
            });
        }

        let mut applied_pending = false;
        while let Some(req) = inner.pending.pop_front() {
            applied_pending = true;
            match req {
                PendingRequest::SetMode(mode) => {
                    inner.requested_mode = mode;
                    inner.active_goal = None;
                    inner.goal_remaining_moves = 0;
                    inner.settled_epoch = None;
                }
                PendingRequest::SetGoal { goal, after } => {
                    inner.requested_mode = after;
                    inner.active_goal = Some(ActiveGoal {
                        goal,
                        after,
                        decode_goal_emitted: false,
                    });
                    inner.settled_epoch = None;
                }
                PendingRequest::ClearGoal => {
                    inner.active_goal = None;
                    inner.goal_remaining_moves = 0;
                    inner.settled_epoch = None;
                }
            }
        }

        let remaining = inner.active_goal.as_ref().map_or(0, |active| {
            goal_remaining_count_unchecked(snapshot.current_residents, &active.goal)
        });
        if remaining > 0 && inner.goal_remaining_moves == 0 {
            inner.settled_epoch = None;
        }
        inner.goal_remaining_moves = remaining;

        let map_epoch = inner.map_epoch;
        let quiet = inner.in_flight == 0 && inner.ready_to_commit == 0;
        let mut apply_decode_goal = None;

        if let Some(after) = inner.active_goal.as_ref().map(|active| active.after) {
            if remaining == 0 && quiet {
                if let Some(active) = &mut inner.active_goal {
                    if !active.decode_goal_emitted {
                        active.decode_goal_emitted = true;
                        apply_decode_goal = Some(active.goal.effective_decode_on_card());
                    }
                }
                match after {
                    Mode::Locked => {
                        inner.requested_mode = Mode::Locked;
                        inner.reported_mode = ReportedMode::Locked;
                        inner.settled_epoch.get_or_insert(map_epoch);
                    }
                    Mode::Hold => {
                        inner.requested_mode = Mode::Hold;
                        inner.reported_mode = ReportedMode::Hold;
                        inner.settled_epoch.get_or_insert(map_epoch);
                    }
                    Mode::Run => {
                        inner.requested_mode = Mode::Run;
                        inner.reported_mode = ReportedMode::Run;
                        inner.active_goal = None;
                        inner.goal_remaining_moves = 0;
                        inner.settled_epoch = None;
                    }
                }
            } else {
                inner.settled_epoch = None;
                inner.reported_mode = match after {
                    Mode::Run => ReportedMode::Run,
                    Mode::Hold => ReportedMode::Hold,
                    Mode::Locked => ReportedMode::Locking,
                };
            }
        } else {
            match inner.requested_mode {
                Mode::Run => {
                    inner.reported_mode = ReportedMode::Run;
                    inner.settled_epoch = None;
                }
                Mode::Hold => {
                    inner.reported_mode = ReportedMode::Hold;
                    if quiet {
                        inner.settled_epoch.get_or_insert(map_epoch);
                    } else {
                        inner.settled_epoch = None;
                    }
                }
                Mode::Locked => {
                    if quiet {
                        inner.reported_mode = ReportedMode::Locked;
                        inner.settled_epoch.get_or_insert(map_epoch);
                    } else {
                        inner.reported_mode = ReportedMode::Locking;
                        inner.settled_epoch = None;
                    }
                }
            }
        }

        self.local = inner.local_state();
        Ok(BoundaryOutcome {
            applied_pending,
            apply_decode_goal,
            status: inner.status(),
        })
    }

    /// Compute remaining ordered moves toward the active goal (empty when no goal is active or
    /// the goal is already resident-matched).
    pub fn next_goal_moves(
        &self,
        current_residents: &BTreeMap<usize, BTreeSet<usize>>,
        use_score: impl FnMut(usize, usize) -> f64,
    ) -> Result<Vec<GoalMove>, ControlError> {
        let goal = self
            .shared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_goal
            .as_ref()
            .map(|active| active.goal.clone());
        match goal {
            Some(goal) => goal_diff(&self.layout, current_residents, &goal, use_score),
            None => Ok(Vec::new()),
        }
    }

    // --- Structural enforcement gates (called on the engine thread) ---

    /// True when the engine may order new swaps: normal `Run` mode without a goal, or while
    /// working off an active unsettled `Goal` diff via [`Self::next_goal_moves`].
    pub fn allows_new_swaps(&self) -> bool {
        if self.local.has_goal {
            self.local.goal_remaining_moves > 0
        } else {
            self.local.requested_mode == Mode::Run
        }
    }

    /// True while ready/in-flight swaps may still commit (`Run`, `Hold`, and `Locking`).
    /// Becomes `false` once `Locked` is settled.
    pub fn allows_commits(&self) -> bool {
        self.local.reported_mode != ReportedMode::Locked
    }

    /// True when the automatic decode-share rule may evaluate new decisions.
    /// Guards BOTH decision sites (`tick_at_inner` and `take_decode_sets_at`).
    pub fn allows_decode_share_decide(&self) -> bool {
        !matches!(
            self.local.reported_mode,
            ReportedMode::Locking | ReportedMode::Locked
        )
    }

    /// True when `decode_on_card` may change outside a one-shot goal installation.
    /// Guards `tick`, direct `take_decode_sets`, request-group switches, and 10 s untimed expiry.
    pub fn allows_decode_share_change(&self) -> bool {
        !matches!(
            self.local.reported_mode,
            ReportedMode::Locking | ReportedMode::Locked
        )
    }

    /// True when `prefill_on_card` (`set_prefill_on_card` / `PrefillShare::set_wanted`) may change.
    pub fn allows_prefill_set_change(&self) -> bool {
        !matches!(
            self.local.reported_mode,
            ReportedMode::Locking | ReportedMode::Locked
        )
    }

    /// True in `Locking` and `Locked`: incoming finish times must be read and discarded so none
    /// influence the decode-share rule after unlocking.
    pub fn drops_finish_times(&self) -> bool {
        matches!(
            self.local.reported_mode,
            ReportedMode::Locking | ReportedMode::Locked
        )
    }

    /// Always `true` in every mode so expert use counts and saved-use state stay valid.
    pub fn counts_use(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[path = "control_tests.rs"]
mod tests;
