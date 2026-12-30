//! Arm 3 (`adaptive_per_layer`) online hot-expert cache controller (`#1520` Step 3).
//!
//! Matches the proven Arm 3 policy from `glm53-replay-report.md` and
//! `scripts/dev/expert_cache_replay.py`:
//! - Dual-timescale EWMA over distinct-wave appearances (`tau_short = 5s`, `tau_long = 60s`,
//!   `short_weight = 0.65`).
//! - Multiplicative hysteresis margin (`1.35`, with bounded adaptive throttle up to `2.5` when
//!   link failures or low swap utility occur) + minimum residency hold (`2.0s`).
//! - Per-layer fixed slot quota (`SLOT_ABI_VERSION = 1`, `<= 511` local slots/layer, zero
//!   `b12x` / SparkInfer ABI changes) with exact planar `(fc1_marker, fc2_marker)` pool matching.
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

/// Configuration for the Arm 3 adaptive per-layer hot-expert controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlinePolicyConfig {
    /// Short EWMA time constant (nanoseconds). Default: `5_000_000_000` (5.0 s).
    pub tau_short_ns: u64,
    /// Long EWMA time constant (nanoseconds). Default: `60_000_000_000` (60.0 s).
    pub tau_long_ns: u64,
    /// Blend weight on `ema_short` (`score = w * ema_short + (1 - w) * ema_long`). Default: `0.65`.
    pub short_weight: f64,
    /// Base hysteresis ratio `promote_score > evict_score * hysteresis`. Default: `1.35`.
    pub base_hysteresis: f64,
    /// Upper bound on adaptive hysteresis throttle. Default: `2.50`.
    pub max_hysteresis: f64,
    /// Minimum residency hold duration before an expert becomes eligible for eviction. Default: `2.0 s`.
    pub min_hold_ns: u64,
    /// Per-expert retry cooldown after `Failed(Link)` / `Failed(Starved)` / `Failed(Stalled)`. Default: `5.0 s`.
    pub retry_cooldown_ns: u64,
    /// Minimum positive score required for a cold expert to trigger a promotion. Default: `1e-6`.
    pub min_cold_score: f64,
    /// How long a committed swap is watched before its worth is counted. Default: `4.0 s`.
    pub swap_eval_ns: u64,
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
    /// Per-expert planar `(fc1_marker, fc2_marker)` for all `0..total_experts`.
    pub expert_codes: Vec<ExpertCodePair>,
    /// Sorted unique expert IDs currently resident on the card after initial `k_stage` unmap.
    pub initial_resident: Vec<usize>,
    /// Planar `(fc1_marker, fc2_marker)` pairs that have swappable RTX pools allocated in this layer.
    pub swappable_codes: BTreeSet<ExpertCodePair>,
}

/// One deterministic online swap candidate selected by [`AdaptivePerLayerPolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwapDecision {
    pub layer_id: usize,
    pub promote_expert: usize,
    pub evict_expert: usize,
    pub codes: ExpertCodePair,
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
    pub committed_ns: u64,
    pub hits_gained: u64,
    pub hits_lost: u64,
}

#[derive(Debug, Clone, Copy)]
struct ExpertTrack {
    codes: ExpertCodePair,
    /// Waves the expert appeared in since the start.
    appearances: u64,
    ema_short: f64,
    ema_long: f64,
    resident: bool,
    in_flight: bool,
    retiring: bool,
    hold_until_ns: u64,
    cooldown_until_ns: u64,
}

struct LayerTrack {
    layer_id: usize,
    swappable_codes: BTreeSet<ExpertCodePair>,
    experts: Vec<ExpertTrack>,
    last_update_ns: u64,
    total_waves: u64,
}

/// Arm 3 adaptive per-layer hot-expert controller.
pub struct AdaptivePerLayerPolicy {
    config: OnlinePolicyConfig,
    effective_hysteresis: f64,
    layers: BTreeMap<usize, LayerTrack>,
    /// Committed swaps still watched, oldest first; the hits are the experts' counts at the commit.
    watched: VecDeque<SwapValue>,
}

impl AdaptivePerLayerPolicy {
    pub fn new(config: OnlinePolicyConfig, specs: &[LayerPolicySpec], start_ns: u64) -> Result<Self> {
        config.validate()?;
        let mut layers = BTreeMap::new();
        for spec in specs {
            ensure!(
                spec.total_experts > 0 && spec.expert_codes.len() == spec.total_experts,
                "layer {} invalid expert_codes length {} != {}",
                spec.layer_id,
                spec.expert_codes.len(),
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
            let experts = (0..spec.total_experts)
                .map(|eid| ExpertTrack {
                    codes: spec.expert_codes[eid],
                    appearances: 0,
                    ema_short: 0.0,
                    ema_long: 0.0,
                    resident: resident_flags[eid],
                    in_flight: false,
                    retiring: false,
                    // Startup resident experts start immediately eligible for replacement once
                    // real workload signal arrives (so startup blind fill adapts quickly).
                    hold_until_ns: start_ns,
                    cooldown_until_ns: 0,
                })
                .collect();
            ensure!(
                layers
                    .insert(
                        spec.layer_id,
                        LayerTrack {
                            layer_id: spec.layer_id,
                            swappable_codes: spec.swappable_codes.clone(),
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
            config,
            layers,
            watched: VecDeque::new(),
        })
    }

    pub fn config(&self) -> OnlinePolicyConfig {
        self.config
    }

    pub fn effective_hysteresis(&self) -> f64 {
        self.effective_hysteresis
    }

    /// Adjust the effective hysteresis ratio within `[base_hysteresis, max_hysteresis]`.
    pub fn set_effective_hysteresis(&mut self, value: f64) {
        if value.is_finite() {
            self.effective_hysteresis =
                value.clamp(self.config.base_hysteresis, self.config.max_hysteresis);
        }
    }

    /// Decay all experts in `layer_id` to `now_ns` and add observed distinct-wave appearances.
    pub fn observe_layer(
        &mut self,
        layer_id: usize,
        now_ns: u64,
        wave_delta: u64,
        distinct_counts: &[(usize, u64)],
    ) {
        let Some(layer) = self.layers.get_mut(&layer_id) else {
            return;
        };
        if now_ns > layer.last_update_ns {
            let dt = (now_ns - layer.last_update_ns) as f64;
            let decay_s = (-dt / self.config.tau_short_ns as f64).exp();
            let decay_l = (-dt / self.config.tau_long_ns as f64).exp();
            for e in &mut layer.experts {
                e.ema_short *= decay_s;
                e.ema_long *= decay_l;
            }
            layer.last_update_ns = now_ns;
        }
        layer.total_waves = layer.total_waves.saturating_add(wave_delta);
        for &(eid, count) in distinct_counts {
            if let Some(track) = layer.experts.get_mut(eid) {
                let inc = count as f64;
                track.appearances += count;
                track.ema_short += inc;
                track.ema_long += inc;
            }
        }
    }

    #[inline]
    fn score(&self, track: &ExpertTrack) -> f64 {
        let w = self.config.short_weight;
        w * track.ema_short + (1.0 - w) * track.ema_long
    }

    /// Current blended Arm 3 score for `(layer_id, expert_id)`.
    pub fn expert_score(&self, layer_id: usize, expert_id: usize) -> Option<f64> {
        let track = self.layers.get(&layer_id)?.experts.get(expert_id)?;
        Some(self.score(track))
    }

    /// Select up to `budget` deterministic swaps across all swappable layers.
    ///
    /// Guarantees:
    /// - Every candidate matches exact planar `(fc1_marker, fc2_marker)` pool compatibility.
    /// - Neither `promote_expert` nor `evict_expert` is currently `in_flight` or `retiring`.
    /// - `promote_expert` is outside retry cooldown and exceeds `evict_score * effective_hysteresis`.
    /// - `evict_expert` has passed `hold_until_ns`.
    /// - At most one candidate per `(layer_id, codes)` per call so victims never collide.
    /// - Strictly deterministic ordering via `f64::total_cmp` + `(layer_id, promote_expert, evict_expert)`.
    pub fn select_swaps(
        &self,
        now_ns: u64,
        budget: usize,
        blocked_pools: &BTreeSet<(usize, ExpertCodePair)>,
    ) -> Vec<SwapDecision> {
        let limit = budget.min(self.config.max_swaps_per_step);
        if limit == 0 {
            return Vec::new();
        }
        let hyst = self.effective_hysteresis;
        let min_cold = self.config.min_cold_score;
        let mut candidates = Vec::new();

        for (&layer_id, layer) in &self.layers {
            for &codes in &layer.swappable_codes {
                if blocked_pools.contains(&(layer_id, codes)) {
                    continue;
                }
                let mut best_cold: Option<(usize, f64)> = None;
                let mut worst_hot: Option<(usize, f64)> = None;

                for (eid, track) in layer.experts.iter().enumerate() {
                    if track.codes != codes || track.in_flight || track.retiring {
                        continue;
                    }
                    let s = self.score(track);
                    if track.resident {
                        if now_ns < track.hold_until_ns {
                            continue;
                        }
                        // Pick lowest score; deterministic tie-break: higher expert_id evicted first.
                        let better_victim = match worst_hot {
                            None => true,
                            Some((prev_id, prev_s)) => match s.total_cmp(&prev_s) {
                                std::cmp::Ordering::Less => true,
                                std::cmp::Ordering::Equal => eid > prev_id,
                                std::cmp::Ordering::Greater => false,
                            },
                        };
                        if better_victim {
                            worst_hot = Some((eid, s));
                        }
                    } else {
                        if now_ns < track.cooldown_until_ns || s < min_cold {
                            continue;
                        }
                        // Pick highest score; deterministic tie-break: lower expert_id promoted first.
                        let better_promote = match best_cold {
                            None => true,
                            Some((prev_id, prev_s)) => match s.total_cmp(&prev_s) {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Equal => eid < prev_id,
                                std::cmp::Ordering::Less => false,
                            },
                        };
                        if better_promote {
                            best_cold = Some((eid, s));
                        }
                    }
                }

                if let (Some((promote_expert, promote_score)), Some((evict_expert, evict_score))) =
                    (best_cold, worst_hot)
                {
                    let passes = if evict_score <= 0.0 {
                        promote_score >= min_cold
                    } else {
                        promote_score > evict_score * hyst
                    };
                    if passes {
                        let ratio = if evict_score <= 0.0 {
                            f64::INFINITY
                        } else {
                            promote_score / evict_score
                        };
                        candidates.push(SwapDecision {
                            layer_id,
                            promote_expert,
                            evict_expert,
                            codes,
                            promote_score,
                            evict_score,
                            ratio,
                        });
                    }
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
        candidates.truncate(limit);
        candidates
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
    pub fn commit_swap(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        now_ns: u64,
        evicted_needs_retire: bool,
    ) {
        if let Some(layer) = self.layers.get_mut(&layer_id) {
            if let Some(p) = layer.experts.get_mut(promote_expert) {
                p.resident = true;
                p.in_flight = false;
                p.retiring = false;
                p.hold_until_ns = now_ns.saturating_add(self.config.min_hold_ns);
            }
            if let Some(v) = layer.experts.get_mut(evict_expert) {
                v.resident = false;
                v.in_flight = false;
                v.retiring = evicted_needs_retire;
            }
            let count = |eid: usize| layer.experts.get(eid).map_or(0, |e| e.appearances);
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

    /// The swaps whose watch time ended, with what each was worth.
    pub fn mature_swaps(&mut self, now_ns: u64) -> Vec<SwapValue> {
        let mut matured = Vec::new();
        while let Some(&swap) = self.watched.front() {
            if now_ns < swap.committed_ns.saturating_add(self.config.swap_eval_ns) {
                break;
            }
            self.watched.pop_front();
            let count = |eid: usize| self.layers.get(&swap.layer_id).and_then(|l| l.experts.get(eid)).map_or(0, |e| e.appearances);
            matured.push(SwapValue {
                hits_gained: count(swap.promote_expert) - swap.hits_gained,
                hits_lost: count(swap.evict_expert) - swap.hits_lost,
                ..swap
            });
        }
        matured
    }

    /// Abort an in-flight promotion (cancelled, `Failed(Link)`, `Failed(Starved)`, etc.).
    ///
    /// Leaves `promote_expert` cold on Spark and `evict_expert` resident on card; optionally
    /// places `promote_expert` in retry cooldown so it is not re-requested immediately.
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

    fn policy(config: OnlinePolicyConfig, experts: usize, resident: usize) -> AdaptivePerLayerPolicy {
        let codes = ExpertCodePair { fc1_marker: 4, fc2_marker: 4 };
        let spec = LayerPolicySpec { layer_id: 0, total_experts: experts, expert_codes: vec![codes; experts],
            initial_resident: (0..resident).collect(), swappable_codes: [codes].into() };
        AdaptivePerLayerPolicy::new(config, &[spec], 0).unwrap()
    }

    #[test]
    fn a_swap_is_worth_the_waves_of_its_experts_after_the_commit() {
        let mut p = policy(OnlinePolicyConfig::default(), 4, 2);
        p.observe_layer(0, S, 9, &[(1, 5), (2, 9)]);
        p.commit_swap(0, 2, 1, S, false);
        p.observe_layer(0, 2 * S, 3, &[(1, 1), (2, 3), (3, 2)]);
        assert!(p.mature_swaps(5 * S - 1).is_empty());
        let value = SwapValue { layer_id: 0, promote_expert: 2, evict_expert: 1, committed_ns: S, hits_gained: 3, hits_lost: 1 };
        assert_eq!(p.mature_swaps(5 * S), [value]);
        assert!(p.mature_swaps(9 * S).is_empty(), "each swap is counted once");
    }

    #[test]
    #[ignore = "CPU microbenchmark of one selection; run explicitly in release with --nocapture"]
    fn selection_microseconds() {
        for pairs in [1u32, 4, 9, 16] {
            let codes: Vec<_> = (0..512u32).map(|e| ExpertCodePair { fc1_marker: e % pairs, fc2_marker: 0 }).collect();
            let specs: Vec<_> = (0..36).map(|layer_id| LayerPolicySpec { layer_id, total_experts: 512, expert_codes: codes.clone(),
                initial_resident: (0..212).collect(), swappable_codes: codes.iter().copied().collect() }).collect();
            let mut p = AdaptivePerLayerPolicy::new(OnlinePolicyConfig::default(), &specs, 0).unwrap();
            for layer in 0..36 { p.observe_layer(layer, S, 1, &(0..512).map(|e| (e, 1 + (e as u64 * 7) % 13)).collect::<Vec<_>>()); }
            let start = std::time::Instant::now();
            for _ in 0..200 { std::hint::black_box(p.select_swaps(S, 4, &BTreeSet::new())); }
            println!("bench: {pairs} code pairs: {:.0} us per selection", start.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
    }
}
