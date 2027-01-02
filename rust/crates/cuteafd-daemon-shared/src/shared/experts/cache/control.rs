//! Format-neutral expert paging controller state machine (`#1769`, v11 step 1a-2).
//!
//! Decouples cross-thread mode/goal requests from step-boundary enforcement on the engine thread:
//! - Any thread holding a [`ControllerHandle`] may request [`Mode::Run`], [`Mode::Hold`], or
//!   [`Mode::Locked`], install or clear a validated [`Goal`], and read a [`Status`] snapshot,
//!   or the map of one boundary ([`View`]).
//! - The engine thread applies queued requests strictly at unpinned step boundaries
//!   ([`Controller::apply_boundary`]), never inside a speculative draft+verify round.
//! - [`ReportedMode::Locked`] is reported only once `in_flight == 0 && ready_to_commit == 0`
//!   (and any active goal is resident-matched with its decode set confirmed via
//!   [`Controller::decode_goal_installed`]); while draining or awaiting confirmation it reports
//!   [`ReportedMode::Locking`].
//! - Every request rings [`Controller::with_wake`]'s object, so that a server without a request takes it over too.
//! - Structural gate predicates on [`Controller`] cover swap ordering, commits, both decode-share
//!   decision sites (`tick_at` and `take_decode_sets_at`), direct decode-share mutations
//!   (group switches, 10 s untimed expiry, `take_decode_sets`), prefill-set changes, and finish-time
//!   dropping.
//!
//! This module is intentionally self-contained with zero I/O and zero coupling to `driver.rs` or
//! any specific weight format.

use super::policy::{AdaptivePerLayerPolicy, LayerPolicySpec, SwapPoolKey};
use cuteafd_core::expert_cache::resident_bitset_words;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use thiserror::Error;
use tokio::sync::Notify;

/// Requested paging controller mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Normal adaptive residency and share control.
    #[default]
    Run,
    /// Stop ordering new swaps; continue committing in-flight/ready moves and running share rules.
    ///
    /// In `Hold`, [`Status::settled_epoch`] indicates only that the **residency map** is settled:
    /// decode and prefill share rules continue deciding and may advance the epoch. Only
    /// [`Mode::Locked`] freezes what is computed.
    Hold,
    /// Stop ordering new swaps and freeze decode/prefill sets immediately; commit in-flight/ready
    /// moves until drained, then freeze the residency map as well.
    Locked,
}

/// Effective mode reported by the controller at the latest unpinned step boundary.
///
/// While working off an active goal with `after = Mode::Run` or `Mode::Hold`, `reported_mode`
/// already reports [`ReportedMode::Run`] or [`ReportedMode::Hold`]; inspect [`Status::has_goal`]
/// and [`Status::goal_remaining_moves`] to see whether swaps are still being ordered toward the
/// goal or awaiting [`Controller::decode_goal_installed`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportedMode {
    #[default]
    Run,
    /// Holding new swaps (or working off a goal with `after = Mode::Hold`; see
    /// [`Status::has_goal`] and [`Status::goal_remaining_moves`]). Share rules keep deciding.
    Hold,
    /// Transitioning to [`ReportedMode::Locked`]: share/prefill sets and finish times are already
    /// frozen, while remaining goal moves, in-flight/ready transfers, or
    /// [`Controller::decode_goal_installed`] confirmation are still pending.
    Locking,
    /// Settled lock: `in_flight == 0`, `ready_to_commit == 0`, and any active goal is
    /// resident-matched with its decode set confirmed via [`Controller::decode_goal_installed`].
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
    #[error("committed residents snapshot required for active or pending goal evaluation")]
    MissingResidentsSnapshot,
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
///
/// Note: `prefill_on_card` is not part of a goal — it is not installed by a goal, and is simply
/// frozen from [`ReportedMode::Locking`] on (via [`Controller::allows_prefill_set_change`]).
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
///
/// Goals cover residency and optional `decode_on_card` subsets only; `prefill_on_card` is not
/// part of a goal and is frozen as-is from [`ReportedMode::Locking`] on.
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
/// When swaps are in flight, callers ordering new goal moves should pass the projected residency
/// map (see [`Controller::next_goal_moves`]); pool quotas remain valid because every swap
/// preserves them. Returns an empty vector when `current` already matches `goal`.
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
    /// Committed (not projected) per-layer resident sets. With `None`,
    /// [`Controller::apply_boundary`] returns [`ControlError::MissingResidentsSnapshot`] if it
    /// needs them, and the caller tries again with them.
    ///
    /// They are not needed when no goal is active or pending, or when an already-reached
    /// goal (`goal_remaining_moves == 0`) is re-checked at the same `epoch`. Keeping this on the
    /// committed map (unlike [`Controller::next_goal_moves`], which takes projected residents)
    /// ensures `goal_remaining_moves` stays `> 0` and `Locked` cannot settle until every swap
    /// commits.
    pub current_residents: Option<&'a BTreeMap<usize, BTreeSet<usize>>>,
}

/// Serializable controller snapshot exposed to status/admin callers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    /// Of the latest request, also while it is pending.
    pub requested_mode: Mode,
    /// Effective mode. While working off an active goal with `after = Mode::Run` or `Mode::Hold`,
    /// this already reports `run` or `hold`; inspect [`Self::has_goal`] and
    /// [`Self::goal_remaining_moves`] to see whether swaps are still being ordered toward the goal
    /// or awaiting [`Controller::decode_goal_installed`].
    pub reported_mode: ReportedMode,
    pub has_goal: bool,
    pub goal_remaining_moves: usize,
    /// Epoch at which `Hold` or `Locked` settled (`None` in `Run`, while draining, or while
    /// waiting for [`Controller::decode_goal_installed`]).
    ///
    /// In [`Mode::Hold`], this means only the **residency map** is settled: decode and prefill
    /// share rules continue deciding and may advance the epoch. Only [`Mode::Locked`] freezes what
    /// is computed.
    pub settled_epoch: Option<u64>,
    pub map_epoch: u64,
    pub pending_request: bool,
    pub in_flight: usize,
    pub ready_to_commit: usize,
    /// Sets for decode or for prefill that were asked for wait until the map is no longer locked. True at any time, not only at a
    /// boundary.
    pub decode_sets_wait: bool,
    pub prefill_sets_wait: bool,
    /// The link to the Sparks is lost: no expert moves any more, whatever is asked.
    pub transport_down: bool,
}

/// The map at one boundary, copied there by the engine thread, so that all of it belongs together.
pub struct View {
    pub epoch: u64,
    /// The experts on the card, and those of them that it computes in decode.
    pub map: Goal,
    /// The experts on the card once the swaps under way have committed: what new moves are counted from.
    pub to_come: BTreeMap<usize, BTreeSet<usize>>,
    /// With the use of every expert.
    pub policy: AdaptivePerLayerPolicy,
}

/// Result of one [`Controller::apply_boundary`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryOutcome {
    /// True when one or more queued requests took effect at this unpinned boundary.
    pub applied_pending: bool,
    /// Returned on every unpinned boundary where an active goal is resident-matched and drained
    /// (`in_flight == 0 && ready_to_commit == 0`) until the engine confirms successful installation
    /// via [`Controller::decode_goal_installed`], carrying the per-layer `decode_on_card` sets to
    /// install (defaulting to all residents when the goal left `decode_on_card` as `None`).
    pub apply_decode_goal: Option<BTreeMap<usize, BTreeSet<usize>>>,
    /// With `apply_decode_goal`: the layers that got a set for decode asked for behind that goal. A goal asked for since then doesn't
    /// count yet.
    pub asked_behind_goal: BTreeSet<usize>,
    /// Somebody waits for [`Controller::show`], also while the map is pinned: the requests that a copy made from now on answers.
    pub view_wanted: Option<u64>,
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
    decode_goal_installed: bool,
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
    residents_checked_epoch: Option<u64>,
    settled_epoch: Option<u64>,
    map_epoch: u64,
    in_flight: usize,
    ready_to_commit: usize,
    /// A set for decode, or one for prefill, is not taken over yet.
    decode_sets_asked: bool,
    prefill_sets_asked: Arc<AtomicBool>,
    /// The layers that got a set for decode asked for behind the latest goal.
    asked_behind_goal: BTreeSet<usize>,
    transport_down: bool,
    pending: VecDeque<PendingRequest>,
    /// How many times a view was asked for, and how many of them [`Self::view`] answers.
    views_asked: u64,
    views_shown: u64,
    view: Option<Arc<View>>,
    shown: Arc<Condvar>,
}

impl Inner {
    fn view_wanted(&self) -> Option<u64> { (self.views_asked > self.views_shown).then_some(self.views_asked) }

    fn needs_residents_snapshot(&self, epoch: u64) -> bool {
        if self
            .pending
            .iter()
            .any(|req| matches!(req, PendingRequest::SetGoal { .. }))
        {
            return true;
        }
        self.active_goal.is_some()
            && (self.goal_remaining_moves > 0
                || epoch != self.map_epoch
                || self.residents_checked_epoch != Some(epoch))
    }

    fn status(&self) -> Status {
        let locks = matches!(self.reported_mode, ReportedMode::Locking | ReportedMode::Locked);
        let pending = self.pending.iter().rev().find_map(|request| match request {
            PendingRequest::SetMode(mode) | PendingRequest::SetGoal { after: mode, .. } => Some(*mode),
            PendingRequest::ClearGoal => None,
        });
        Status {
            requested_mode: pending.unwrap_or(self.requested_mode),
            reported_mode: self.reported_mode,
            has_goal: self.active_goal.is_some(),
            goal_remaining_moves: self.goal_remaining_moves,
            settled_epoch: self.settled_epoch,
            map_epoch: self.map_epoch,
            pending_request: !self.pending.is_empty(),
            in_flight: self.in_flight,
            ready_to_commit: self.ready_to_commit,
            decode_sets_wait: locks && self.decode_sets_asked,
            prefill_sets_wait: locks && self.prefill_sets_asked.load(Ordering::Acquire),
            transport_down: self.transport_down,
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

fn settle_confirmed_goal(inner: &mut Inner) {
    let Some(after) = inner.active_goal.as_ref().map(|active| active.after) else {
        return;
    };
    let map_epoch = inner.map_epoch;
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
            inner.residents_checked_epoch = None;
            inner.settled_epoch = None;
        }
    }
}

/// Cloneable thread-safe handle for submitting requests and reading [`Status`] from any thread.
#[derive(Clone)]
pub struct ControllerHandle {
    layout: Arc<GoalLayout>,
    shared: Arc<Mutex<Inner>>,
    wake: Arc<Notify>,
}

impl ControllerHandle {
    fn ask(&self, request: PendingRequest) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(request, PendingRequest::SetGoal { .. }) { inner.asked_behind_goal.clear(); }
        inner.pending.push_back(request);
        drop(inner);
        self.wake.notify_one();
    }

    /// Queue a mode transition (`Run`, `Hold`, or `Locked`). Applied at the next unpinned
    /// boundary. Cancels any active goal once applied.
    pub fn set_mode(&self, mode: Mode) { self.ask(PendingRequest::SetMode(mode)); }

    /// Strictly validate `goal` and queue migration toward it, transitioning to `after` once
    /// resident-matched, drained, and confirmed via [`Controller::decode_goal_installed`].
    ///
    /// Pass `after = Mode::Hold` or `after = Mode::Locked` to keep the target residency and
    /// observe a `settled_epoch` (in `Hold`, `settled_epoch` covers residency only; share rules
    /// continue deciding). If `after = Mode::Run`, normal adaptive policy resumes once the goal
    /// completes and its decode set is confirmed (`settled_epoch` becomes `None`).
    pub fn set_goal(&self, goal: Goal, after: Mode) -> Result<(), ControlError> {
        self.layout.validate_goal(&goal)?;
        self.ask(PendingRequest::SetGoal { goal, after });
        Ok(())
    }

    /// Queue clearing any active goal at the next unpinned boundary. The current `requested_mode`
    /// remains in force (`Locking` continues draining into `Locked`; `Hold` stays held; `Run`
    /// resumes normal policy swaps).
    pub fn clear_goal(&self) { self.ask(PendingRequest::ClearGoal); }

    /// Read a point-in-time controller status snapshot.
    pub fn status(&self) -> Status {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).status()
    }

    /// The map at the next boundary; `None` if there is none within `wait`. The engine thread copies it for whoever asked and
    /// does nothing for it otherwise: publishing every change would cost a copy in nearly every step of `run`, and a lock on
    /// the map would let a reader hold up a step.
    pub fn view(&self, wait: Duration) -> Option<Arc<View>> {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.views_asked += 1;
        let (asked, shown) = (inner.views_asked, Arc::clone(&inner.shown));
        self.wake.notify_one();
        // Not one that was being copied before.
        let (inner, _) = shown.wait_timeout_while(inner, wait, |inner| inner.views_shown < asked).unwrap_or_else(|e| e.into_inner());
        inner.view.clone().filter(|_| inner.views_shown >= asked)
    }

    pub fn layout(&self) -> &GoalLayout { &self.layout }
}

/// Engine-thread-owned expert paging controller.
///
/// Gate methods read a local engine-thread mirror updated inside [`Self::apply_boundary`] and
/// [`Self::decode_goal_installed`], avoiding mutex contention on per-step checks.
pub struct Controller {
    layout: Arc<GoalLayout>,
    shared: Arc<Mutex<Inner>>,
    wake: Arc<Notify>,
    local: LocalState,
    last_pinned: bool,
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
            residents_checked_epoch: None,
            settled_epoch: None,
            map_epoch: initial_epoch,
            in_flight: 0,
            ready_to_commit: 0,
            decode_sets_asked: false,
            prefill_sets_asked: Arc::default(),
            asked_behind_goal: BTreeSet::new(),
            transport_down: false,
            pending: VecDeque::new(),
            views_asked: 0,
            views_shown: 0,
            view: None,
            shown: Arc::default(),
        }));
        Self {
            layout,
            shared,
            wake: Arc::default(),
            local,
            last_pinned: false,
        }
    }

    /// Every request rings `wake`, before the first [`Self::handle`].
    pub fn with_wake(self, wake: Arc<Notify>) -> Self { Self { wake, ..self } }

    pub fn handle(&self) -> ControllerHandle {
        ControllerHandle {
            layout: Arc::clone(&self.layout),
            shared: Arc::clone(&self.shared),
            wake: Arc::clone(&self.wake),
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
    pub fn set_mode(&self, mode: Mode) { self.handle().set_mode(mode); }

    /// Convenience forwarding to [`ControllerHandle::set_goal`].
    pub fn set_goal(&self, goal: Goal, after: Mode) -> Result<(), ControlError> { self.handle().set_goal(goal, after) }

    /// Convenience forwarding to [`ControllerHandle::clear_goal`].
    pub fn clear_goal(&self) { self.handle().clear_goal(); }

    /// Confirm that the engine successfully installed the `decode_on_card` sets returned by
    /// [`BoundaryOutcome::apply_decode_goal`], recording `epoch` as the resulting map/share
    /// epoch.
    ///
    /// Call this **only after** the install succeeds (even if the installed set already matched
    /// the active set and did not advance `epoch`). Leaving it unconfirmed keeps `reported_mode`
    /// unsettled (`Locking` for `after = Mode::Locked`), keeps `settled_epoch = None`, keeps a
    /// `Mode::Run` goal active, and causes subsequent [`Self::apply_boundary`] calls to re-offer
    /// `apply_decode_goal`.
    ///
    /// Intended to be called at the same unpinned boundary immediately after installing the
    /// returned decode sets. When still unpinned, resident-matched (`goal_remaining_moves == 0`),
    /// and drained (`in_flight == 0 && ready_to_commit == 0`), this settles the post-goal mode
    /// immediately (setting `settled_epoch = Some(epoch)` for `Hold`/`Locked` or clearing the
    /// completed `Run` goal). If `epoch` changed, the next unpinned `apply_boundary` re-checks
    /// committed residents once before skipping snapshots again.
    pub fn decode_goal_installed(&mut self, epoch: u64) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if epoch != inner.map_epoch {
            inner.map_epoch = epoch;
            inner.settled_epoch = None;
        }
        let quiet = inner.in_flight == 0 && inner.ready_to_commit == 0;
        if !self.last_pinned && inner.goal_remaining_moves == 0 && quiet {
            let should_settle = match &mut inner.active_goal {
                Some(active) if !active.decode_goal_installed => {
                    active.decode_goal_installed = true;
                    true
                }
                _ => false,
            };
            if should_settle {
                settle_confirmed_goal(&mut inner);
            }
        }
        self.local = inner.local_state();
    }

    /// A set for decode was asked for, other than by a goal.
    pub fn decode_set_asked(&mut self, layer: usize) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        inner.asked_behind_goal.insert(layer);
        inner.decode_sets_asked = true;
    }

    /// Whether sets for decode were asked for that are not taken over yet.
    pub fn note_decode_sets_asked(&mut self, asked: bool) {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).decode_sets_asked = asked;
    }

    /// `asked` tells from now on whether sets for prefill were asked for that are not taken over yet.
    pub fn watch_prefill_sets(&mut self, asked: Arc<AtomicBool>) {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).prefill_sets_asked = asked;
    }

    /// No expert moves any more.
    pub fn note_transport_down(&mut self) {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).transport_down = true;
    }

    /// Answers the first `asked` requests of [`ControllerHandle::view`], as [`BoundaryOutcome::view_wanted`] counted them before the copy.
    pub fn show(&mut self, asked: u64, view: View) {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        (inner.views_shown, inner.view) = (asked, Some(Arc::new(view)));
        inner.shown.notify_all();
    }

    /// Apply queued mode/goal transitions (strictly when `!snapshot.pinned`), refresh remaining
    /// goal moves against the committed map, update [`ReportedMode`] and `settled_epoch`, and
    /// return `apply_decode_goal` on every unpinned matched-and-drained boundary until confirmed
    /// via [`Self::decode_goal_installed`].
    pub fn apply_boundary(
        &mut self,
        snapshot: BoundarySnapshot<'_>,
    ) -> Result<BoundaryOutcome, ControlError> {
        let mut inner = self.shared.lock().unwrap_or_else(|e| e.into_inner());

        let validated_residents =
            if !snapshot.pinned && inner.needs_residents_snapshot(snapshot.epoch) {
                let residents = snapshot
                    .current_residents
                    .ok_or(ControlError::MissingResidentsSnapshot)?;
                self.layout.validate_residents(residents)?;
                Some(residents)
            } else {
                None
            };

        self.last_pinned = snapshot.pinned;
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
                asked_behind_goal: BTreeSet::new(),
                view_wanted: inner.view_wanted(),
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
                    inner.residents_checked_epoch = None;
                    inner.settled_epoch = None;
                }
                PendingRequest::SetGoal { goal, after } => {
                    inner.requested_mode = after;
                    inner.active_goal = Some(ActiveGoal {
                        goal,
                        after,
                        decode_goal_installed: false,
                    });
                    inner.residents_checked_epoch = None;
                    inner.settled_epoch = None;
                }
                PendingRequest::ClearGoal => {
                    inner.active_goal = None;
                    inner.goal_remaining_moves = 0;
                    inner.residents_checked_epoch = None;
                    inner.settled_epoch = None;
                }
            }
        }

        let remaining = match (&inner.active_goal, validated_residents) {
            (Some(active), Some(residents)) => {
                let count = goal_remaining_count_unchecked(residents, &active.goal);
                inner.residents_checked_epoch = Some(inner.map_epoch);
                count
            }
            (Some(_), None) => {
                debug_assert_eq!(inner.goal_remaining_moves, 0);
                debug_assert_eq!(inner.residents_checked_epoch, Some(inner.map_epoch));
                0
            }
            (None, _) => {
                inner.residents_checked_epoch = None;
                0
            }
        };
        if remaining > 0 {
            if inner.goal_remaining_moves == 0 {
                inner.settled_epoch = None;
            }
            if let Some(active) = &mut inner.active_goal {
                active.decode_goal_installed = false;
            }
        }
        inner.goal_remaining_moves = remaining;

        let map_epoch = inner.map_epoch;
        let quiet = inner.in_flight == 0 && inner.ready_to_commit == 0;
        let mut apply_decode_goal = None;

        if let Some((after, decode_goal_installed)) = inner
            .active_goal
            .as_ref()
            .map(|active| (active.after, active.decode_goal_installed))
        {
            if remaining == 0 && quiet {
                if decode_goal_installed {
                    settle_confirmed_goal(&mut inner);
                } else {
                    inner.requested_mode = after;
                    inner.settled_epoch = None;
                    inner.reported_mode = match after {
                        Mode::Run => ReportedMode::Run,
                        Mode::Hold => ReportedMode::Hold,
                        Mode::Locked => ReportedMode::Locking,
                    };
                    if let Some(active) = &inner.active_goal {
                        apply_decode_goal = Some(active.goal.effective_decode_on_card());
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
        let asked_behind_goal = apply_decode_goal.as_ref().map(|_| inner.asked_behind_goal.clone()).unwrap_or_default();
        Ok(BoundaryOutcome {
            applied_pending,
            apply_decode_goal,
            asked_behind_goal,
            view_wanted: inner.view_wanted(),
            status: inner.status(),
        })
    }

    /// Compute remaining ordered moves toward the active goal from `projected_residents` (empty
    /// when no goal is active or `projected_residents` already matches the goal).
    ///
    /// Pass `projected_residents` as the residency map that will exist once every in-flight and
    /// ready-to-commit swap has committed. Pool quotas stay valid because every swap preserves
    /// them. This prevents re-ordering or re-pairing in-flight goal moves if `use_score` changes
    /// and ensures opposing in-flight policy swaps receive exact compensating moves. Meanwhile
    /// [`Self::apply_boundary`] keeps `goal_remaining_moves` on the **committed** map so
    /// [`ReportedMode::Locked`] cannot settle until all swaps commit.
    pub fn next_goal_moves(
        &self,
        projected_residents: &BTreeMap<usize, BTreeSet<usize>>,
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
            Some(goal) => goal_diff(&self.layout, projected_residents, &goal, use_score),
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
    /// Guards BOTH decision sites (`tick_at` and `take_decode_sets_at`).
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
}

#[cfg(test)]
#[path = "control_tests.rs"]
mod tests;
