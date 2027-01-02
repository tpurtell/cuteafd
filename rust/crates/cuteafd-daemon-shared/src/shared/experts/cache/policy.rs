//! Arm 3 (`adaptive_per_layer`) online hot-expert cache controller (`#1520` Step 3).
//!
//! Matches the proven Arm 3 policy from `glm53-replay-report.md` and
//! `scripts/dev/expert_cache_replay.py`:
//! - Dual-timescale EWMA over distinct-wave appearances (`tau_short = 5s`, `tau_long = 60s`,
//!   `short_weight = 0.65`).
//! - Multiplicative hysteresis margin (`1.35`) + minimum residency hold (`2.0s`), both raised by the
//!   net-benefit throttle (up to `2.5` and `4.0s`) while matured swaps are not worth their transfer.
//! - Per-layer fixed slot quota (`SLOT_ABI_VERSION = 1`, `<= 511` local slots/layer, zero
//!   `b12x` / SparkInfer ABI changes) with exact planar code and slot width matching.
//! - Strictly deterministic tie-breaking (`f64::total_cmp` + `(layer_id, expert_id)`).
//! - Retry cooldown after transient `#1518` `Failed(Link)` / `Failed(Starved)` / `Failed(Stalled)`
//!   so a single expert's failed pull leaves that expert on Spark for now without taking the
//!   transport down or hot-looping retries.

use anyhow::{ensure, Result};
use cuteafd_core::expert_cache::{DEFAULT_PULL_STAGING_SLOTS, V1_MAX_LOCAL_SLOTS_PER_LAYER};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Planar code pair of one routed expert (`gate`/`up` share `fc1_marker`; `down` has `fc2_marker`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertCodePair {
    pub fc1_marker: u32,
    pub fc2_marker: u32,
}

/// Physical capacity in H128 blocks, after rounding in the staging planner.
/// Derived ordering keeps Uniform first, then Compact by increasing capacity for pool indexing.
/// A full-width slot and a compact slot have different layouts even at equal width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WidthClass {
    Uniform,
    Compact(std::num::NonZeroUsize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SwapPoolKey {
    pub codes: ExpertCodePair,
    pub width_class: WidthClass,
    /// Complete pools share RTX slots across groups. Capped swaps reuse a
    /// physical Spark slot, so both experts must belong to the same group.
    pub spark_ep_rank: Option<usize>,
}

impl ExpertCodePair {
    pub fn uniform(self) -> SwapPoolKey {
        SwapPoolKey { codes: self, width_class: WidthClass::Uniform, spark_ep_rank: None }
    }
}

impl SwapPoolKey {
    /// Derive groups from global expert IDs before filtering out fixed or
    /// ineligible experts. A post-selection filter could miss a legal pair.
    pub(super) fn uniform_layer(
        codes: Vec<ExpertCodePair>,
        capped_ep_groups: Option<usize>,
    ) -> Result<Vec<Self>> {
        let total = codes.len();
        let Some(groups) = capped_ep_groups else {
            return Ok(codes.into_iter().map(ExpertCodePair::uniform).collect());
        };
        ensure!(total > 0, "empty capped expert layer");
        codes.into_iter().enumerate().map(|(eid, codes)| {
            let slot = cuteafd_core::tp_units::fitq_expert_group(eid, total, groups)?;
            Ok(Self { spark_ep_rank: Some(slot.ep_rank), ..codes.uniform() })
        }).collect()
    }
}

/// Time by the policy's clock, which stands still while no request is served: an hour without a request is no hour without use.
/// Fading, the hold, the watch of a swap's worth and every choice go by it. Deadlines are in real time, a plain `u64`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ServedNs(pub u64);

impl ServedNs {
    fn since(self, earlier: Self) -> u64 { self.0.saturating_sub(earlier.0) }
}

/// Configuration for the Arm 3 adaptive per-layer hot-expert controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlinePolicyConfig {
    /// Short EWMA time constant (nanoseconds). Default: `5_000_000_000` (5.0 s).
    pub tau_short_ns: u64,
    /// Long EWMA time constant (nanoseconds). Default: `60_000_000_000` (60.0 s).
    pub tau_long_ns: u64,
    /// Blend weight on the short average, both averages taken as rates. Default: `0.65`.
    pub short_weight: f64,
    /// Base hysteresis ratio `promote_score > evict_score * hysteresis`. Default: `1.35`.
    pub base_hysteresis: f64,
    /// Upper bound on adaptive hysteresis throttle. Default: `2.50`.
    pub max_hysteresis: f64,
    /// Minimum residency hold duration before an expert becomes eligible for eviction. Default: `2.0 s`;
    /// the throttle raises it up to twice this.
    pub min_hold_ns: u64,
    /// Per-expert retry cooldown after `Failed(Link)` / `Failed(Starved)` / `Failed(Stalled)`. Default: `5.0 s`.
    pub retry_cooldown_ns: u64,
    /// Minimum positive score required for a cold expert to trigger a promotion. Default: `1e-6`.
    pub min_cold_score: f64,
    /// How long a committed swap is watched before its worth is counted. Default: `4.0 s`.
    pub swap_eval_ns: u64,
    /// Matured swaps per throttle decision. Default: `4`.
    pub throttle_min_swaps: u64,
    /// Hits a swap has to gain beyond those it loses to pay for its transfer. Default: `1.0`.
    pub break_even_hits: f64,
    /// Shortest time between two decisions. A decision reads and scores every expert, so it costs the same
    /// however few swaps come out of it. Default: `0` (every tick); [`super::OnlineStepDriver`] sets 20 ms.
    pub decide_every_ns: u64,
    /// Maximum concurrent pulls + repacks in flight across all layers. Default: `4`.
    pub max_in_flight: usize,
    /// Maximum new swap promotions launched per step-boundary tick. Default: `4`.
    pub max_swaps_per_step: usize,
    /// Compact v1 per-layer local slot quota (`SLOT_ABI_VERSION = 1`, `<= 511`).
    pub max_local_slots_per_layer: usize,
}

impl Default for OnlinePolicyConfig {
    fn default() -> Self {
        Self {
            tau_short_ns: 5_000_000_000,
            tau_long_ns: 60_000_000_000,
            short_weight: 0.65,
            base_hysteresis: 1.35,
            max_hysteresis: 2.50,
            min_hold_ns: 2_000_000_000,
            retry_cooldown_ns: 5_000_000_000,
            min_cold_score: 1e-6,
            swap_eval_ns: 4_000_000_000,
            throttle_min_swaps: 4,
            break_even_hits: 1.0,
            decide_every_ns: 0,
            max_in_flight: DEFAULT_PULL_STAGING_SLOTS,
            max_swaps_per_step: DEFAULT_PULL_STAGING_SLOTS,
            max_local_slots_per_layer: V1_MAX_LOCAL_SLOTS_PER_LAYER,
        }
    }
}

impl OnlinePolicyConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.tau_short_ns > 0 && self.tau_long_ns > 0, "EWMA time constants must be > 0");
        ensure!(
            self.short_weight.is_finite() && (0.0..=1.0).contains(&self.short_weight),
            "short_weight must be in 0..=1"
        );
        ensure!(
            self.base_hysteresis.is_finite()
                && self.max_hysteresis.is_finite()
                && self.base_hysteresis >= 1.0
                && self.max_hysteresis >= self.base_hysteresis,
            "hysteresis bounds must satisfy 1.0 <= base <= max"
        );
        ensure!(
            self.min_cold_score.is_finite() && self.min_cold_score > 0.0,
            "min_cold_score must be finite and > 0"
        );
        ensure!(
            self.max_in_flight > 0 && self.max_swaps_per_step > 0,
            "max_in_flight and max_swaps_per_step must be > 0"
        );
        ensure!(
            (1..=V1_MAX_LOCAL_SLOTS_PER_LAYER).contains(&self.max_local_slots_per_layer),
            "max_local_slots_per_layer {} exceeds v1 cap {V1_MAX_LOCAL_SLOTS_PER_LAYER}",
            self.max_local_slots_per_layer
        );
        Ok(())
    }
}

/// Static geometry and initial residency of one swappable partial layer.
#[derive(Debug, Clone)]
pub struct LayerPolicySpec {
    pub layer_id: usize,
    pub total_experts: usize,
    /// None excludes both fixed residents and ineligible cold sources from selection.
    pub expert_pools: Vec<Option<SwapPoolKey>>,
    /// Sorted unique expert IDs currently resident on the card after initial `k_stage` unmap.
    pub initial_resident: Vec<usize>,
}

/// One deterministic online swap candidate selected by [`AdaptivePerLayerPolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwapDecision {
    pub layer_id: usize,
    pub promote_expert: usize,
    pub evict_expert: usize,
    pub pool: SwapPoolKey,
    pub promote_score: f64,
    pub evict_score: f64,
    pub ratio: f64,
}

/// What one swap was worth over [`OnlinePolicyConfig::swap_eval_ns`]: the waves its promoted expert
/// appeared in (hits gained) against those of the evicted one (hits lost).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapValue {
    pub layer_id: usize,
    pub promote_expert: usize,
    pub evict_expert: usize,
    pub committed_ns: ServedNs,
    pub hits_gained: u64,
    pub hits_lost: u64,
}

#[derive(Debug, Clone, Copy)]
struct ExpertTrack {
    /// Index into [`LayerTrack::pools`]; past its end for an expert whose codes have no pool on the card.
    pool: usize,
    /// Waves the expert appeared in since the start.
    appearances: u64,
    ema_short: f64,
    ema_long: f64,
    resident: bool,
    in_flight: bool,
    retiring: bool,
    /// When a swap brought it onto the card; `None` for experts of the startup fill.
    installed_ns: Option<ServedNs>,
    /// In real time: its last transfer failed, and it is not tried again before.
    cooldown_until_ns: u64,
}

#[derive(Clone)]
struct LayerTrack {
    layer_id: usize,
    /// Swap keys with a pool on the card, ascending.
    pools: Vec<SwapPoolKey>,
    experts: Vec<ExpertTrack>,
    last_update_ns: ServedNs,
    total_waves: u64,
}

/// Arm 3 adaptive per-layer hot-expert controller.
#[derive(Clone)]
pub struct AdaptivePerLayerPolicy {
    config: OnlinePolicyConfig,
    effective_hysteresis: f64,
    effective_hold_ns: f64,
    /// Hits gained and lost of the swaps matured since the last throttle decision, and their number.
    throttle: (u64, u64, u64),
    /// The first observed wave: the averages have seen nothing before it.
    first_observed_ns: Option<ServedNs>,
    layers: BTreeMap<usize, LayerTrack>,
    /// Committed swaps still watched, oldest first; the hits are the experts' counts at the commit.
    watched: VecDeque<SwapValue>,
    /// Swaps committed during `land_transfers` (`allow_order = false`) whose watch starts on the
    /// next ordering tick (`allow_order = true`) so prefill-only wall time is never scored.
    pending_watches: Vec<(usize, usize, usize)>,
}

impl AdaptivePerLayerPolicy {
    pub fn new(config: OnlinePolicyConfig, specs: &[LayerPolicySpec], start_ns: ServedNs) -> Result<Self> {
        config.validate()?;
        let mut layers = BTreeMap::new();
        for spec in specs {
            ensure!(
                spec.total_experts > 0 && spec.expert_pools.len() == spec.total_experts,
                "layer {} invalid expert_pools length {} != {}",
                spec.layer_id,
                spec.expert_pools.len(),
                spec.total_experts
            );
            ensure!(
                spec.initial_resident.len() <= config.max_local_slots_per_layer,
                "layer {} initial_resident {} exceeds v1 cap {}",
                spec.layer_id,
                spec.initial_resident.len(),
                config.max_local_slots_per_layer
            );
            let mut resident_flags = vec![false; spec.total_experts];
            for &eid in &spec.initial_resident {
                ensure!(eid < spec.total_experts && !resident_flags[eid], "layer {} invalid/dup resident {eid}", spec.layer_id);
                resident_flags[eid] = true;
            }
            let mut pools: Vec<_> = spec.expert_pools.iter().flatten().copied().collect();
            pools.sort_unstable();
            pools.dedup();
            let experts = (0..spec.total_experts)
                .map(|eid| ExpertTrack {
                    pool: spec.expert_pools[eid].map_or(usize::MAX, |key| {
                        pools.binary_search(&key).expect("pool derived from expert_pools must be present")
                    }),
                    appearances: 0,
                    ema_short: 0.0,
                    ema_long: 0.0,
                    resident: resident_flags[eid],
                    in_flight: false,
                    retiring: false,
                    // Startup resident experts start immediately eligible for replacement once
                    // real workload signal arrives (so startup blind fill adapts quickly).
                    installed_ns: None,
                    cooldown_until_ns: 0,
                })
                .collect();
            ensure!(
                layers
                    .insert(
                        spec.layer_id,
                        LayerTrack {
                            layer_id: spec.layer_id,
                            pools,
                            experts,
                            last_update_ns: start_ns,
                            total_waves: 0,
                        }
                    )
                    .is_none(),
                "duplicate policy layer_id {}",
                spec.layer_id
            );
        }
        Ok(Self {
            effective_hysteresis: config.base_hysteresis,
            effective_hold_ns: config.min_hold_ns as f64,
            throttle: (0, 0, 0),
            first_observed_ns: None,
            config,
            layers,
            watched: VecDeque::new(),
            pending_watches: Vec::new(),
        })
    }

    pub fn config(&self) -> OnlinePolicyConfig {
        self.config
    }

    #[cfg(test)]
    pub fn set_decide_every_ns(&mut self, ns: u64) {
        self.config.decide_every_ns = ns;
    }

    pub fn effective_hysteresis(&self) -> f64 {
        self.effective_hysteresis
    }

    pub fn effective_hold_ns(&self) -> u64 {
        self.effective_hold_ns as u64
    }

    /// The net-benefit throttle of `scripts/dev/expert_cache_replay.py`: every
    /// [`OnlinePolicyConfig::throttle_min_swaps`] matured swaps, compare the hits they gained with
    /// those they lost plus the break-even, and make swaps rarer (< 1.10) or freer (>= 1.35).
    fn throttle(&mut self, swap: &SwapValue) {
        let (gained, lost, swaps) = &mut self.throttle;
        *gained += swap.hits_gained;
        *lost += swap.hits_lost;
        *swaps += 1;
        if *swaps < self.config.throttle_min_swaps {
            return;
        }
        let cost = *lost as f64 + *swaps as f64 * self.config.break_even_hits;
        let ratio = *gained as f64 / cost.max(1.0);
        self.throttle = (0, 0, 0);
        let (base, hold) = (self.config.base_hysteresis, self.config.min_hold_ns as f64);
        if ratio < 1.10 {
            self.effective_hysteresis = (self.effective_hysteresis * 1.40).min(self.config.max_hysteresis);
            self.effective_hold_ns = (self.effective_hold_ns * 1.25).min(hold * 2.0);
        } else if ratio >= 1.35 {
            self.effective_hysteresis = (self.effective_hysteresis * 0.90).max(base);
            self.effective_hold_ns = (self.effective_hold_ns * 0.95).max(hold);
        }
    }

    /// Decay all experts in `layer_id` to `now_ns` and add observed distinct-wave appearances.
    pub fn observe_layer(
        &mut self,
        layer_id: usize,
        now_ns: ServedNs,
        wave_delta: u64,
        distinct_counts: &[(usize, u64)],
    ) {
        let Some(layer) = self.layers.get_mut(&layer_id) else {
            return;
        };
        if now_ns > layer.last_update_ns {
            let dt = now_ns.since(layer.last_update_ns) as f64;
            let decay_s = (-dt / self.config.tau_short_ns as f64).exp();
            let decay_l = (-dt / self.config.tau_long_ns as f64).exp();
            for e in &mut layer.experts {
                e.ema_short *= decay_s;
                e.ema_long *= decay_l;
            }
            layer.last_update_ns = now_ns;
        }
        layer.total_waves = layer.total_waves.saturating_add(wave_delta);
        if !distinct_counts.is_empty() {
            self.first_observed_ns.get_or_insert(now_ns);
        }
        for &(eid, count) in distinct_counts {
            if let Some(track) = layer.experts.get_mut(eid) {
                let inc = count as f64;
                track.appearances += count;
                track.ema_short += inc;
                track.ema_long += inc;
            }
        }
    }

    /// What one decayed count of the short and of the long average adds to a score. A decayed count at a
    /// constant rate grows with its time constant, so each is divided by the time it has effectively
    /// seen: the blend is then one of rates (waves per second), as in the replay simulator. The decay since
    /// the layer's last update is part of the weights, so layers seen at different times compare.
    fn weights(&self, layer: &LayerTrack, now_ns: ServedNs) -> (f64, f64) {
        let first = self.first_observed_ns.unwrap_or(now_ns);
        let elapsed = now_ns.since(first).max(1_000_000) as f64;
        let stale = now_ns.since(layer.last_update_ns) as f64;
        let weight = |share: f64, tau_ns: u64| {
            let tau = tau_ns as f64;
            share * (-stale / tau).exp() / (tau * 1e-9 * (1.0 - (-elapsed / tau).exp()))
        };
        let w = self.config.short_weight;
        (weight(w, self.config.tau_short_ns), weight(1.0 - w, self.config.tau_long_ns))
    }

    #[inline]
    fn score((short, long): (f64, f64), track: &ExpertTrack) -> f64 {
        short * track.ema_short + long * track.ema_long
    }

    /// Blended Arm 3 score of `(layer_id, expert_id)`, in waves per second, at the layer's last update.
    pub fn expert_score(&self, layer_id: usize, expert_id: usize) -> Option<f64> {
        let layer = self.layers.get(&layer_id)?;
        Some(Self::score(self.weights(layer, layer.last_update_ns), layer.experts.get(expert_id)?))
    }

    /// Appends the scores of all experts of `layer_id`, as the choice of swaps sees them: how much each was used lately,
    /// wherever it was computed.
    pub fn uses(&self, layer_id: usize, out: &mut Vec<f64>) {
        let Some(layer) = self.layers.get(&layer_id) else { return };
        let weights = self.weights(layer, layer.last_update_ns);
        out.extend(layer.experts.iter().map(|track| Self::score(weights, track)));
    }

    /// Select up to `budget` deterministic swaps across all swappable layers, at `served_ns` by the policy's clock and `now_ns` in real
    /// time.
    ///
    /// Guarantees:
    /// - Every candidate matches exact code pair, width class and any fixed Spark EP group.
    /// - Neither `promote_expert` nor `evict_expert` is currently `in_flight` or `retiring`.
    /// - `promote_expert` is outside retry cooldown and exceeds `evict_score * effective_hysteresis`.
    /// - `evict_expert` has been on the card for the effective hold time.
    /// - At most one candidate per `(layer_id, SwapPoolKey)` per call so victims never collide.
    /// - Strictly deterministic ordering via `f64::total_cmp` + `(layer_id, promote_expert, evict_expert)`.
    pub fn select_swaps(
        &self,
        served_ns: ServedNs,
        now_ns: u64,
        budget: usize,
        blocked_pools: &BTreeSet<(usize, SwapPoolKey)>,
    ) -> Vec<SwapDecision> {
        self.choose_swaps(served_ns, now_ns, budget, blocked_pools, |_, _| false).0
    }

    /// [`Self::select_swaps`] without the experts (layer, expert) that are `out_of_reach`, and how many of the swaps it would have chosen
    /// without `blocked_pools` lie in one.
    pub fn choose_swaps(
        &self,
        served_ns: ServedNs,
        now_ns: u64,
        budget: usize,
        blocked_pools: &BTreeSet<(usize, SwapPoolKey)>,
        out_of_reach: impl Fn(usize, usize) -> bool,
    ) -> (Vec<SwapDecision>, usize) {
        let limit = budget.min(self.config.max_swaps_per_step);
        if limit == 0 {
            return (Vec::new(), 0);
        }
        let hyst = self.effective_hysteresis;
        let min_cold = self.config.min_cold_score;
        let hold_ns = self.effective_hold_ns();
        let mut candidates = Vec::new();
        // Per swap pool of the layer: the best expert to promote and the worst resident one.
        let mut pools: Vec<(Option<(usize, f64)>, Option<(usize, f64)>)> = Vec::new();

        for (&layer_id, layer) in &self.layers {
            let weights = self.weights(layer, served_ns);
            pools.clear();
            pools.resize(layer.pools.len(), (None, None));
            for (eid, track) in layer.experts.iter().enumerate() {
                let Some(pool) = pools.get_mut(track.pool) else { continue };
                if track.in_flight || track.retiring {
                    continue;
                }
                let s = Self::score(weights, track);
                if track.resident {
                    if track.installed_ns.is_some_and(|at| served_ns.since(at) < hold_ns) {
                        continue;
                    }
                    // Lowest score; tie-break: the higher expert_id is evicted first.
                    if pool.1.is_none_or(|(_, worst)| s.total_cmp(&worst).is_le()) {
                        pool.1 = Some((eid, s));
                    }
                } else {
                    if now_ns < track.cooldown_until_ns || s < min_cold || out_of_reach(layer_id, eid) {
                        continue;
                    }
                    // Highest score; tie-break: the lower expert_id is promoted first.
                    if pool.0.is_none_or(|(_, best)| s.total_cmp(&best).is_gt()) {
                        pool.0 = Some((eid, s));
                    }
                }
            }
            for (&key, pool) in layer.pools.iter().zip(&pools) {
                let (Some((promote_expert, promote_score)), Some((evict_expert, evict_score))) = *pool else { continue };
                let passes = if evict_score <= 0.0 {
                    promote_score >= min_cold
                } else {
                    promote_score > evict_score * hyst
                };
                if passes {
                    let ratio = if evict_score <= 0.0 { f64::INFINITY } else { promote_score / evict_score };
                    candidates.push(SwapDecision {
                        layer_id, promote_expert, evict_expert, pool: key, promote_score, evict_score, ratio,
                    });
                }
            }
        }

        // Deterministic priority across layers: highest absolute score gain first, then highest ratio,
        // then ascending (layer_id, promote_expert, evict_expert).
        candidates.sort_by(|a, b| {
            let gain_a = a.promote_score - a.evict_score;
            let gain_b = b.promote_score - b.evict_score;
            gain_b
                .total_cmp(&gain_a)
                .then_with(|| b.ratio.total_cmp(&a.ratio))
                .then_with(|| a.layer_id.cmp(&b.layer_id))
                .then_with(|| a.promote_expert.cmp(&b.promote_expert))
                .then_with(|| a.evict_expert.cmp(&b.evict_expert))
        });
        let blocked = |d: &SwapDecision| blocked_pools.contains(&(d.layer_id, d.pool));
        let stalled = candidates.iter().take(limit).filter(|d| blocked(d)).count();
        candidates.retain(|d| !blocked(d));
        candidates.truncate(limit);
        (candidates, stalled)
    }

    /// Where [`Self::select_swaps`] leads from `residents` if the use stays as it is: the experts on the card once it finds nothing
    /// more to swap. What it only waits for, a held expert or one whose transfer failed, doesn't count. While it waits, it can choose
    /// another expert meanwhile and come to rest elsewhere, as the hysteresis keeps what is there; from here, too, it finds nothing.
    pub fn at_rest(mut self, residents: &BTreeMap<usize, BTreeSet<usize>>) -> BTreeMap<usize, BTreeSet<usize>> {
        self.config.max_swaps_per_step = usize::MAX;
        for (layer_id, layer) in &mut self.layers {
            for (eid, track) in layer.experts.iter_mut().enumerate() {
                track.resident = residents.get(layer_id).is_some_and(|set| set.contains(&eid));
                (track.in_flight, track.retiring, track.installed_ns, track.cooldown_until_ns) = (false, false, None, 0);
            }
        }
        let now = self.layers.values().map(|layer| layer.last_update_ns).max().unwrap_or_default();
        let mut residents = residents.clone();
        loop {
            let swaps = self.select_swaps(now, now.0, usize::MAX, &BTreeSet::new());
            if swaps.is_empty() { return residents; }
            for swap in swaps {
                let experts = &mut self.layers.get_mut(&swap.layer_id).expect("a layer of the policy").experts;
                experts[swap.promote_expert].resident = true;
                experts[swap.evict_expert].resident = false;
                let set = residents.entry(swap.layer_id).or_default();
                set.insert(swap.promote_expert);
                set.remove(&swap.evict_expert);
            }
        }
    }

    /// Mark both experts of a newly started pull as in-flight so no concurrent swap touches either.
    pub fn mark_in_flight(&mut self, layer_id: usize, promote_expert: usize, evict_expert: usize) {
        if let Some(layer) = self.layers.get_mut(&layer_id) {
            if let Some(e) = layer.experts.get_mut(promote_expert) {
                e.in_flight = true;
            }
            if let Some(e) = layer.experts.get_mut(evict_expert) {
                e.in_flight = true;
            }
        }
    }

    /// Commit a completed swap at a legal step boundary.
    ///
    /// The evicted expert stays marked `retiring = true` until its epoch drains (prevents
    /// re-promoting an expert whose rotation rows might still be read by an older epoch!).
    ///
    /// `buffered` holds the waves of the promoted and of the evicted expert that were posted before this commit
    /// but not passed to [`Self::observe_layer`] yet: they count neither for nor against the swap.
    pub fn commit_swap(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        now_ns: ServedNs,
        evicted_needs_retire: bool,
        buffered: (u64, u64),
    ) {
        self.commit_swap_inner(
            layer_id,
            promote_expert,
            evict_expert,
            now_ns,
            evicted_needs_retire,
            buffered,
            true,
        );
    }

    /// Commit a completed swap during `land_transfers` (`allow_order = false`): updates residency
    /// and `installed_ns = Some(now_ns)` immediately, but defers starting the `swap_eval_ns` watch
    /// until [`Self::start_pending_watches`] runs on the next ordering tick (`allow_order = true`).
    pub fn commit_swap_deferred_watch(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        now_ns: ServedNs,
        evicted_needs_retire: bool,
    ) {
        self.commit_swap_inner(
            layer_id,
            promote_expert,
            evict_expert,
            now_ns,
            evicted_needs_retire,
            (0, 0),
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_swap_inner(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        now_ns: ServedNs,
        evicted_needs_retire: bool,
        buffered: (u64, u64),
        start_watch: bool,
    ) {
        if let Some(layer) = self.layers.get_mut(&layer_id) {
            if let Some(p) = layer.experts.get_mut(promote_expert) {
                p.resident = true;
                p.in_flight = false;
                p.retiring = false;
                p.installed_ns = Some(now_ns);
            }
            if let Some(v) = layer.experts.get_mut(evict_expert) {
                v.resident = false;
                v.in_flight = false;
                v.retiring = evicted_needs_retire;
            }
            if start_watch {
                let count = |eid: usize| layer.experts.get(eid).map_or(0, |e| e.appearances);
                self.watched.push_back(SwapValue {
                    layer_id,
                    promote_expert,
                    evict_expert,
                    committed_ns: now_ns,
                    hits_gained: count(promote_expert) + buffered.0,
                    hits_lost: count(evict_expert) + buffered.1,
                });
            } else {
                self.pending_watches.push((layer_id, promote_expert, evict_expert));
            }
        }
    }

    /// Start watches for swaps committed via [`Self::commit_swap_deferred_watch`], snapshotting
    /// their baseline counts (`appearances + buffered`) at `now_ns`. Because `now_ns` is
    /// monotonic, appending keeps `self.watched` ordered by `committed_ns`.
    pub fn start_pending_watches(&mut self, now_ns: ServedNs, buffered: impl Fn(usize, usize) -> u64) {
        for (layer_id, promote_expert, evict_expert) in self.pending_watches.drain(..) {
            let count = |eid: usize| {
                self.layers
                    .get(&layer_id)
                    .and_then(|l| l.experts.get(eid))
                    .map_or(0, |e| e.appearances)
                    + buffered(layer_id, eid)
            };
            self.watched.push_back(SwapValue {
                layer_id,
                promote_expert,
                evict_expert,
                committed_ns: now_ns,
                hits_gained: count(promote_expert),
                hits_lost: count(evict_expert),
            });
        }
    }

    /// The swaps whose watch time ended, with what each was worth. They drive the throttle.
    /// `buffered` gives the waves of `(layer, expert)` not observed yet, as in [`Self::commit_swap`].
    pub fn mature_swaps(&mut self, now_ns: ServedNs, buffered: impl Fn(usize, usize) -> u64) -> Vec<SwapValue> {
        let mut matured = Vec::new();
        while let Some(&swap) = self.watched.front() {
            if now_ns.since(swap.committed_ns) < self.config.swap_eval_ns {
                break;
            }
            self.watched.pop_front();
            let count = |eid: usize| self.layers.get(&swap.layer_id).and_then(|l| l.experts.get(eid)).map_or(0, |e| e.appearances)
                + buffered(swap.layer_id, eid);
            let value = SwapValue {
                hits_gained: count(swap.promote_expert).saturating_sub(swap.hits_gained),
                hits_lost: count(swap.evict_expert).saturating_sub(swap.hits_lost),
                ..swap
            };
            self.throttle(&value);
            matured.push(value);
        }
        matured
    }

    /// Abort an in-flight promotion (cancelled, `Failed(Link)`, `Failed(Starved)`, etc.).
    ///
    /// Leaves `promote_expert` cold on Spark and `evict_expert` resident on card; optionally
    /// places `promote_expert` in retry cooldown, in real time, so it is not re-requested immediately.
    pub fn abort_promotion(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        cooldown_now_ns: Option<u64>,
    ) {
        if let Some(layer) = self.layers.get_mut(&layer_id) {
            if let Some(p) = layer.experts.get_mut(promote_expert) {
                p.in_flight = false;
                if let Some(now) = cooldown_now_ns {
                    p.cooldown_until_ns = now.saturating_add(self.config.retry_cooldown_ns);
                }
            }
            if let Some(v) = layer.experts.get_mut(evict_expert) {
                v.in_flight = false;
            }
        }
    }

    /// Whether a transfer of the expert failed so recently that it is not tried again yet.
    pub fn cools_down(&self, layer_id: usize, expert_id: usize, now_ns: u64) -> bool {
        self.layers.get(&layer_id).and_then(|layer| layer.experts.get(expert_id)).is_some_and(|expert| now_ns < expert.cooldown_until_ns)
    }

    /// When the first of the experts that cool down may be tried again, without those (layer, expert) that are `out_of_reach`.
    pub fn next_cooled_ns(&self, now_ns: u64, out_of_reach: impl Fn(usize, usize) -> bool) -> Option<u64> {
        self.layers.iter().flat_map(|(&layer, track)| track.experts.iter().enumerate().map(move |(expert, track)| (layer, expert, track.cooldown_until_ns)))
            .filter(|&(layer, expert, until)| until > now_ns && !out_of_reach(layer, expert)).map(|(.., until)| until).min()
    }

    /// Clear `retiring` once the evicted expert's old epoch has completed on the GPU.
    pub fn clear_retiring(&mut self, layer_id: usize, expert_id: usize) {
        if let Some(layer) = self.layers.get_mut(&layer_id) {
            if let Some(e) = layer.experts.get_mut(expert_id) {
                e.retiring = false;
            }
        }
    }

    pub fn is_resident(&self, layer_id: usize, expert_id: usize) -> Option<bool> {
        Some(self.layers.get(&layer_id)?.experts.get(expert_id)?.resident)
    }

    pub fn is_in_flight(&self, layer_id: usize, expert_id: usize) -> Option<bool> {
        Some(self.layers.get(&layer_id)?.experts.get(expert_id)?.in_flight)
    }

    pub fn is_retiring(&self, layer_id: usize, expert_id: usize) -> Option<bool> {
        Some(self.layers.get(&layer_id)?.experts.get(expert_id)?.retiring)
    }
}

#[cfg(test)]
mod value_tests {
    use super::*;

    const S: u64 = 1_000_000_000;
    const fn at(ns: u64) -> ServedNs { ServedNs(ns) }

    fn policy(config: OnlinePolicyConfig, experts: usize, resident: usize) -> AdaptivePerLayerPolicy {
        let codes = ExpertCodePair { fc1_marker: 4, fc2_marker: 4 };
        let spec = LayerPolicySpec { layer_id: 0, total_experts: experts, expert_pools: vec![Some(codes.uniform()); experts],
            initial_resident: (0..resident).collect() };
        AdaptivePerLayerPolicy::new(config, &[spec], at(0)).unwrap()
    }

    #[test]
    fn a_swap_is_worth_the_waves_of_its_experts_after_the_commit() {
        let mut p = policy(OnlinePolicyConfig::default(), 4, 2);
        p.observe_layer(0, at(S), 9, &[(1, 5), (2, 9)]);
        p.commit_swap(0, 2, 1, at(S), false, (0, 0));
        p.observe_layer(0, at(2 * S), 3, &[(1, 1), (2, 3), (3, 2)]);
        assert!(p.mature_swaps(at(5 * S - 1), |_, _| 0).is_empty());
        let value = SwapValue { layer_id: 0, promote_expert: 2, evict_expert: 1, committed_ns: at(S), hits_gained: 3, hits_lost: 1 };
        assert_eq!(p.mature_swaps(at(5 * S), |_, _| 0), [value]);
        assert!(p.mature_swaps(at(9 * S), |_, _| 0).is_empty(), "each swap is counted once");
    }

    #[test]
    fn deferred_watch_starts_at_ordering_tick_with_buffered_baseline() {
        let mut p = policy(OnlinePolicyConfig::default(), 4, 2);
        p.observe_layer(0, at(S), 5, &[(1, 5), (2, 9)]);
        p.commit_swap_deferred_watch(0, 2, 1, at(S), false);
        assert_eq!(p.is_resident(0, 2), Some(true));
        assert_eq!(p.is_resident(0, 1), Some(false));
        assert_eq!(p.layers[&0].experts[2].installed_ns, Some(at(S)));
        assert!(p.mature_swaps(at(10 * S), |_, _| 0).is_empty(), "watch not started yet");
        p.start_pending_watches(at(11 * S), |_, e| if e == 2 { 4 } else { 1 });
        assert!(p.mature_swaps(at(11 * S), |_, _| 0).is_empty(), "must wait full eval window");
        p.observe_layer(0, at(12 * S), 7, &[(2, 4 + 7), (1, 1 + 2)]);
        assert!(p.mature_swaps(at(15 * S - 1), |_, _| 0).is_empty());
        let value = SwapValue {
            layer_id: 0,
            promote_expert: 2,
            evict_expert: 1,
            committed_ns: at(11 * S),
            hits_gained: 7,
            hits_lost: 2,
        };
        assert_eq!(p.mature_swaps(at(15 * S), |_, _| 0), [value]);
    }

    #[test]
    fn a_constant_rate_scores_as_that_rate_and_the_short_average_has_its_weight() {
        let mut p = policy(OnlinePolicyConfig::default(), 3, 1);
        // Expert 0 at 100 waves/s throughout, expert 1 at 100/s until it stops, expert 2 at 100/s from then on.
        let mut tick = |p: &mut AdaptivePerLayerPolicy, i: u64, busy: usize| p.observe_layer(0, at(i * S / 10), 10, &[(0, 10), (busy, 10)]);
        for i in 0..3000 { tick(&mut p, i, 1); }
        assert!((p.expert_score(0, 0).unwrap() - 100.0).abs() < 2.0, "{:?}", p.expert_score(0, 0));
        // After 5 s = one short time constant: 0.65 * (1 - 1/e) + 0.35 * (1 - e^(-1/12)) = 0.44 of the rate has moved.
        // Raw counts moved 0.16 of it.
        for i in 3000..3050 { tick(&mut p, i, 2); }
        let share = p.expert_score(0, 2).unwrap() / p.expert_score(0, 0).unwrap();
        assert!((share - 0.44).abs() < 0.02, "{share}");
    }

    /// The residents of `p` after a minute of its swaps with the use it has, each under way for a while.
    fn run(mut p: AdaptivePerLayerPolicy, from: u64) -> BTreeSet<usize> {
        for step in 0..600 {
            let now = from + step * S / 10;
            for swap in p.select_swaps(ServedNs(now), now, 1, &BTreeSet::new()) {
                p.mark_in_flight(0, swap.promote_expert, swap.evict_expert);
                // Others could be chosen while it is under way.
                for other in p.select_swaps(ServedNs(now), now, 1, &BTreeSet::new()) { p.commit_swap(0, other.promote_expert, other.evict_expert, ServedNs(now), false, (0, 0)); }
                p.commit_swap(0, swap.promote_expert, swap.evict_expert, ServedNs(now), false, (0, 0));
            }
        }
        assert!(p.select_swaps(ServedNs(from + 60 * S), from + 60 * S, 1, &BTreeSet::new()).is_empty());
        residents(&p)
    }

    fn residents(p: &AdaptivePerLayerPolicy) -> BTreeSet<usize> { (0..p.layers[&0].experts.len()).filter(|&expert| p.layers[&0].experts[expert].resident).collect() }

    fn at_rest(p: &AdaptivePerLayerPolicy) -> BTreeSet<usize> { p.clone().at_rest(&[(0, residents(p))].into()).remove(&0).unwrap() }

    /// For many uses, with experts used alike or not at all among them.
    #[test]
    fn the_use_as_it_is_leads_to_where_the_swaps_end() {
        let (mut random, mut moved) = (1u64, 0);
        for case in 0..2_000 {
            let mut p = policy(OnlinePolicyConfig::default(), 12, 1 + case % 11);
            let uses: Vec<_> = (0..12).map(|expert| {
                random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (expert, (random >> 33) % [6, 40][case % 2])
            }).collect();
            p.observe_layer(0, ServedNs(S), 40, &uses);
            let end = at_rest(&p);
            assert_eq!(end, run(p.clone(), S), "{uses:?}");
            moved += usize::from(end != residents(&p));
        }
        assert!(moved > 1_000, "{moved}");
    }

    /// An expert that came just now is held, and `run` takes the place of another one meanwhile. Both ends are at rest.
    #[test]
    fn a_held_expert_can_lead_the_swaps_elsewhere() {
        let mut p = policy(OnlinePolicyConfig::default(), 4, 2);
        p.observe_layer(0, ServedNs(S), 17, &[(0, 10), (1, 12), (2, 17), (3, 14)]);
        assert_eq!((at_rest(&p), run(p.clone(), S)), ([1, 2].into(), [1, 2].into()));
        p.layers.get_mut(&0).unwrap().experts[0].installed_ns = Some(ServedNs(S));
        assert_eq!((at_rest(&p), run(p.clone(), S)), ([1, 2].into(), [2, 3].into()));
        let mut failed = p.clone();
        failed.abort_promotion(0, 2, 0, Some(S));
        assert_eq!(at_rest(&failed), [1, 2].into(), "nor does the wait after a failed transfer count");
        for (expert, track) in p.layers.get_mut(&0).unwrap().experts.iter_mut().enumerate() { track.resident = [1, 2].contains(&expert); }
        assert_eq!(run(p, S), [1, 2].into(), "nor does run leave the other end");
    }

    #[test]
    fn swaps_that_gain_nothing_become_rarer_and_good_ones_free_again() {
        let mut p = policy(OnlinePolicyConfig { throttle_min_swaps: 2, ..Default::default() }, 4, 2);
        let (mut now, mut hot, mut cold) = (S, 1, 2);
        let mut swaps = |p: &mut AdaptivePerLayerPolicy, gained, lost| {
            for _ in 0..2 {
                p.commit_swap(0, cold, hot, at(now), false, (0, 0));
                p.observe_layer(0, at(now), 9, &[(cold, gained), (hot, lost)]);
                (hot, cold) = (cold, hot);
                now += 4 * S;
                p.mature_swaps(at(now), |_, _| 0);
            }
            (p.effective_hysteresis(), p.effective_hold_ns())
        };
        assert_eq!(swaps(&mut p, 9, 9), (1.35 * 1.40, 2_500_000_000), "as many hits lost as gained");
        assert_eq!(swaps(&mut p, 12, 9).0, 1.35 * 1.40, "1.2 after the break-even: no change");
        for _ in 0..9 { swaps(&mut p, 9, 9); }
        assert_eq!(swaps(&mut p, 9, 9), (2.5, 4_000_000_000), "bounded");
        for _ in 0..19 { swaps(&mut p, 40, 9); }
        assert_eq!(swaps(&mut p, 40, 9), (1.35, 2_000_000_000));
    }

    #[test]
    #[ignore = "CPU microbenchmark of one selection; run explicitly in release with --nocapture"]
    fn selection_microseconds() {
        for pairs in [1u32, 4, 9, 16] {
            let codes: Vec<_> = (0..512u32).map(|e| ExpertCodePair { fc1_marker: e % pairs, fc2_marker: 0 }).collect();
            let specs: Vec<_> = (0..36).map(|layer_id| LayerPolicySpec { layer_id, total_experts: 512, expert_pools: codes.iter().map(|c| Some(c.uniform())).collect(),
                initial_resident: (0..212).collect() }).collect();
            let mut p = AdaptivePerLayerPolicy::new(OnlinePolicyConfig::default(), &specs, at(0)).unwrap();
            for layer in 0..36 { p.observe_layer(layer, at(S), 1, &(0..512).map(|e| (e, 1 + (e as u64 * 7) % 13)).collect::<Vec<_>>()); }
            let start = std::time::Instant::now();
            for _ in 0..200 { std::hint::black_box(p.select_swaps(at(S), S, 4, &BTreeSet::new())); }
            println!("bench: {pairs} code pairs: {:.0} us per selection", start.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
    }
}
