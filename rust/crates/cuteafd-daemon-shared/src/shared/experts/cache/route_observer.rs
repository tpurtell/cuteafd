//! Lock-free host-side route observer for `#1520` Step 3 online expert swapping.
//!
//! Invoked on the Spark exchange worker thread **after** `transport.dispatch()` so zero latency
//! is added before RDMA sends and zero heap allocations occur on the hot path.

use super::finish::{DecodeWave, Finished, Told};
use cuteafd_core::expert_balance::{Finish, Observation};
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::mpsc;

/// Maximum experts per layer supported by the stack-allocated wave deduplication bitset.
const MAX_OBSERVED_EXPERTS: usize = 1024;
const BITSET_WORDS: usize = MAX_OBSERVED_EXPERTS / 64;

/// Route hits of every masked decode wave (`static` and `on`) since the start, for `/v1/stats` and the
/// log, and the swap counters `on` publishes with them. A route is hot when the card computes
/// its expert: a resident that the Sparks compute (`decode_on_card`) is cold.
#[derive(Default)]
pub struct CacheStats {
    hot: AtomicU64,
    cold: AtomicU64,
    waves: AtomicU64,
    logged_ns: AtomicU64,
    swaps_requested: AtomicU64,
    swaps_committed: AtomicU64,
    /// The decode share (`on`): changed sets of one layer, and in ten thousandths what the card is meant to keep of the residents' use
    /// and the wanted part of waves with the Sparks last.
    sets_changed: AtomicU64,
    kept: AtomicU64,
    target: AtomicU64,
    /// Decode waves by what is known of their finish ([`super::finish`]), and those of `both` with the Sparks last.
    both: AtomicU64,
    no_spark_route: AtomicU64,
    missing: AtomicU64,
    sparks_last: AtomicU64,
    /// Those of `missing` whose card was still not done long after the landing.
    tied: AtomicU64,
    bounded: AtomicU64,
    unordered: AtomicU64,
    overdue: AtomicU64,
}

pub static CACHE_STATS: CacheStats = CacheStats::new();

impl CacheStats {
    const LOG_EVERY_NS: u64 = 10_000_000_000;

    pub const fn new() -> Self {
        const ZERO: AtomicU64 = AtomicU64::new(0);
        Self { hot: ZERO, cold: ZERO, waves: ZERO, logged_ns: ZERO, swaps_requested: ZERO, swaps_committed: ZERO,
            sets_changed: ZERO, kept: ZERO, target: ZERO,
            both: ZERO, no_spark_route: ZERO, missing: ZERO, sparks_last: ZERO, tied: ZERO, bounded: ZERO, unordered: ZERO, overdue: ZERO }
    }

    /// One posted wave with `topk` routes per mask; a set mask bit is a route the Sparks compute.
    /// `log` writes the hit rate every 10 s (`static`, which has no other periodic line).
    pub fn record(&self, topk: usize, masks: &[u32], log: bool) {
        let cold: u64 = masks.iter().map(|mask| u64::from(mask.count_ones())).sum();
        self.hot.fetch_add((masks.len() * topk) as u64 - cold, Relaxed);
        self.cold.fetch_add(cold, Relaxed);
        // The clock is read every 256 waves only.
        if self.waves.fetch_add(1, Relaxed) % 256 == 0 && log {
            let now = crate::shared::experts::pull::now_ns();
            if now.saturating_sub(self.logged_ns.load(Relaxed)) >= Self::LOG_EVERY_NS {
                self.logged_ns.store(now, Relaxed);
                tracing::info!(hit_rate = self.hit_rate(), waves = self.waves.load(Relaxed), "expert cache hits");
            }
        }
    }

    pub fn swaps(&self, requested: u64, committed: u64) {
        self.swaps_requested.store(requested, Relaxed);
        self.swaps_committed.store(committed, Relaxed);
    }

    pub fn share(&self, kept: f64, target: f64, sets_changed: usize) {
        self.kept.store((kept * 1e4) as u64, Relaxed);
        self.target.store((target * 1e4) as u64, Relaxed);
        self.sets_changed.fetch_add(sets_changed as u64, Relaxed);
    }

    /// `(what the card is meant to keep of the residents' use, wanted part of waves with the Sparks last, changed sets of a layer)`;
    /// `None` while no rule runs.
    pub fn decode_share(&self) -> Option<(f64, f64, u64)> {
        let part = |of: &AtomicU64| of.load(Relaxed) as f64 * 1e-4;
        // The target is never 0.
        (part(&self.target) > 0.0).then(|| (part(&self.kept), part(&self.target), self.sets_changed.load(Relaxed)))
    }

    pub fn finished(&self, closed: &Finished) {
        let told = match closed.told {
            Told::Measured | Told::Lost => None,
            Told::Tied => Some(&self.tied),
            Told::Bounded => Some(&self.bounded),
            Told::Unordered => Some(&self.unordered),
            Told::Overdue => Some(&self.overdue),
        };
        if let Some(told) = told { told.fetch_add(1, Relaxed); }
        match closed.wave.finish {
            Finish::Both { card_ns, spark_ns } => {
                self.both.fetch_add(1, Relaxed);
                // After `both`, for `split_waves`.
                self.sparks_last.fetch_add(u64::from(spark_ns > card_ns), Release);
            }
            Finish::NoSparkRoute { .. } => { self.no_spark_route.fetch_add(1, Relaxed); }
            Finish::Missing => { self.missing.fetch_add(1, Relaxed); }
        }
    }

    /// Decode waves with both finish times, and those of them with the Sparks last.
    pub fn split_waves(&self) -> (u64, u64) {
        // Every late wave seen here was added to `both` before (Release), so no reading has more late waves than split ones; the
        // difference of two readings may be off by one wave.
        let last = self.sparks_last.load(Acquire);
        (self.both.load(Relaxed), last)
    }

    fn hit_rate(&self) -> Option<f64> {
        let (hot, cold) = (self.hot.load(Relaxed), self.cold.load(Relaxed));
        (hot + cold > 0).then(|| hot as f64 / (hot + cold) as f64)
    }

    /// `null` until a masked wave was posted (`EXPERT_SWAP_BOUNDARY=off`).
    pub fn snapshot(&self) -> serde_json::Value {
        let Some(hit_rate) = self.hit_rate() else { return serde_json::Value::Null };
        let get = |counter: &AtomicU64| counter.load(Relaxed);
        let mut stats = serde_json::json!({"hit_rate": hit_rate, "hot_routes": get(&self.hot), "cold_routes": get(&self.cold),
            "waves": get(&self.waves), "swaps_requested": get(&self.swaps_requested), "swaps_committed": get(&self.swaps_committed)});
        let (both, sparks_last) = self.split_waves();
        let [no_spark_route, missing] = [&self.no_spark_route, &self.missing].map(get);
        // `static` measures no finish times.
        if both + no_spark_route + missing > 0 {
            stats["finish"] = serde_json::json!({"both": both, "sparks_last": sparks_last, "tied": get(&self.tied),
                "bounded": get(&self.bounded), "no_spark_route": no_spark_route, "missing": missing,
                "unordered": get(&self.unordered), "overdue": get(&self.overdue)});
        }
        if let Some((kept, target, changed)) = self.decode_share() {
            stats["decode_share"] = serde_json::json!({"kept": kept, "sparks_last_target": target, "sets_changed": changed});
        }
        stats
    }
}

/// Lock-free distinct-expert & hot/cold route telemetry shared between the Spark exchange worker
/// thread (producer) and the thread that plans the residency ([`super::residency`], consumer).
pub struct WaveRouteObserver {
    layer_ids: Vec<usize>,
    experts_per_layer: usize,
    distinct_hits: Vec<AtomicU64>,
    wave_counts: Vec<AtomicU64>,
    hot_routes: AtomicU64,
    cold_routes: AtomicU64,
    observed_waves: AtomicU64,
    /// The same counters for prefill waves split between card and Sparks (#1645).
    prefill: std::sync::OnceLock<Box<WaveRouteObserver>>,
    /// Cards that compute a part of every wave.
    cards: usize,
    /// Where the finish times go once someone reads them.
    finishes: std::sync::OnceLock<mpsc::SyncSender<(u64, Observation)>>,
}

impl WaveRouteObserver {
    /// Every wave is computed by `cards` cards, each with a word of its own for its finish.
    pub fn with_cards(mut self, cards: usize) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=crate::shared::spark_waves::MAX_CARDS).contains(&cards), "waves of {cards} cards");
        self.cards = cards;
        Ok(self)
    }

    /// Number of cards expected to report finish times for each observed wave.
    pub fn cards(&self) -> usize {
        self.cards
    }

    /// From now on hands out when card and Sparks were done with each decode wave, with the time of the observation
    /// ([`now_ns`](crate::shared::experts::pull::now_ns)). The worker never waits: what doesn't fit into `capacity`
    /// is lost. `Observation::layer` counts within [`Self::layer_ids`].
    pub fn finish_times(&self, capacity: usize) -> anyhow::Result<mpsc::Receiver<(u64, Observation)>> {
        let (sender, receiver) = mpsc::sync_channel(capacity);
        anyhow::ensure!(self.finishes.set(sender).is_ok(), "the finish times are read already");
        Ok(receiver)
    }

    pub fn finished(&self, closed: &Finished) {
        if let Some(finishes) = self.finishes.get() {
            let _ = finishes.try_send((closed.now_ns, closed.wave));
        }
    }

    /// From now on counts split prefill waves as well, apart from decode. In place: the swap coordinator and the
    /// exchange worker hold this same observer.
    pub fn enable_prefill(&self) -> anyhow::Result<()> {
        let prefill = Box::new(Self::new(self.layer_ids.clone(), self.experts_per_layer)?.with_cards(self.cards)?);
        anyhow::ensure!(self.prefill.set(prefill).is_ok(), "prefill waves are counted already");
        Ok(())
    }

    /// The counters of split prefill waves; they stay until someone drains them.
    pub fn prefill(&self) -> Option<&WaveRouteObserver> {
        self.prefill.get().map(Box::as_ref)
    }

    /// The counters a masked wave belongs to.
    pub fn for_phase(&self, prefill: bool) -> Option<&WaveRouteObserver> {
        if prefill { self.prefill() } else { Some(self) }
    }

    /// `(hot routes, cold routes, waves)` since the start.
    pub fn totals(&self) -> (u64, u64, u64) {
        (self.hot_routes.load(Relaxed), self.cold_routes.load(Relaxed), self.observed_waves.load(Relaxed))
    }

    /// Create an observer tracking `layer_ids` (sorted, unique) with `experts_per_layer` experts.
    pub fn new(mut layer_ids: Vec<usize>, experts_per_layer: usize) -> anyhow::Result<Self> {
        layer_ids.sort_unstable();
        layer_ids.dedup();
        anyhow::ensure!(
            !layer_ids.is_empty() && (1..=MAX_OBSERVED_EXPERTS).contains(&experts_per_layer),
            "invalid wave route observer geometry: {} layers x {experts_per_layer} experts",
            layer_ids.len()
        );
        let total = layer_ids
            .len()
            .checked_mul(experts_per_layer)
            .ok_or_else(|| anyhow::anyhow!("wave route observer counter overflow"))?;
        Ok(Self {
            distinct_hits: (0..total).map(|_| AtomicU64::new(0)).collect(),
            wave_counts: (0..layer_ids.len()).map(|_| AtomicU64::new(0)).collect(),
            layer_ids,
            experts_per_layer,
            hot_routes: AtomicU64::new(0),
            cold_routes: AtomicU64::new(0),
            observed_waves: AtomicU64::new(0),
            prefill: std::sync::OnceLock::new(),
            cards: 1,
            finishes: std::sync::OnceLock::new(),
        })
    }

    pub fn layer_ids(&self) -> &[usize] {
        &self.layer_ids
    }

    pub fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    /// Record one masked wave of this observer's phase **after** RDMA dispatch.
    ///
    /// Deduplicates expert appearances within the wave using a stack-allocated bitset so each
    /// distinct expert appearing in the wave increments its per-layer counter by 1 (matching
    /// Arm 3 distinct-appearance scoring in `glm53-replay-report.md`). Returns what the wave asks of card and Sparks,
    /// `None` for a layer that isn't tracked.
    pub fn record_masked_wave(
        &self,
        layer_id: usize,
        topk: usize,
        routes: &[ExpertProtocolV2RouteEntry],
        masks: &[u32],
    ) -> Option<DecodeWave> {
        let layer_idx = self.layer_ids.binary_search(&layer_id).ok()?;
        if topk == 0 || topk > 32 || masks.is_empty() || routes.len() < masks.len() * topk {
            return None;
        }
        let mut seen = [0u64; BITSET_WORDS];
        let mut on_sparks = [0u64; BITSET_WORDS];
        let mut hot = 0u64;
        let mut cold = 0u64;
        let e = self.experts_per_layer;
        for (row, &mask) in masks.iter().enumerate() {
            let row_base = row * topk;
            for k in 0..topk {
                let eid = routes[row_base + k].expert_id as usize;
                let spark = ((mask >> k) & 1) as u64;
                if eid < e {
                    seen[eid / 64] |= 1u64 << (eid % 64);
                    on_sparks[eid / 64] |= spark << (eid % 64);
                }
                if spark != 0 {
                    cold += 1;
                } else {
                    hot += 1;
                }
            }
        }
        let distinct = |set: &[u64; BITSET_WORDS]| set.iter().map(|word| word.count_ones() as usize).sum::<usize>();
        let spark_experts = distinct(&on_sparks);
        let wave = DecodeWave { layer: layer_idx, rows: masks.len(), card_experts: distinct(&seen) - spark_experts,
            spark_experts, cards: self.cards };
        let base = layer_idx * e;
        let words = e.div_ceil(64);
        for (w, mut bits) in seen.into_iter().take(words).enumerate() {
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let eid = w * 64 + tz;
                if eid < e {
                    self.distinct_hits[base + eid].fetch_add(1, Relaxed);
                }
                bits &= bits - 1;
            }
        }
        self.wave_counts[layer_idx].fetch_add(1, Relaxed);
        self.hot_routes.fetch_add(hot, Relaxed);
        self.cold_routes.fetch_add(cold, Relaxed);
        self.observed_waves.fetch_add(1, Relaxed);
        Some(wave)
    }

    /// In how many waves each expert of a layer appeared since the last [`Self::drain`]; the layer is an index within
    /// [`Self::layer_ids`].
    pub fn counted(&self, layer: usize) -> impl Iterator<Item = u64> + '_ {
        self.distinct_hits[layer * self.experts_per_layer..][..self.experts_per_layer].iter().map(|hits| hits.load(Relaxed))
    }

    /// Reads and clears the use counted since the last call: per layer with any, its index within [`Self::layer_ids`],
    /// its waves, and in how many of them each used expert appeared.
    ///
    /// Not a consistent cut, since the worker goes on counting, but the error is small and doesn't add up. A layer's waves
    /// are read right before its experts, within microseconds, and its next wave is a step away: only the wave being
    /// counted at that moment is torn (more only if this thread is suspended in between). What is not read yet comes with
    /// the next call. No expert is told more waves than its layer, so no rate is above 1; an expert used in every wave
    /// loses the torn one by that, against the 20 waves and more that every comparison of rates rests on.
    pub fn drain(&self, mut each: impl FnMut(usize, u64, &[(usize, u64)])) {
        let mut counts = Vec::with_capacity(self.experts_per_layer);
        for (layer, waves) in self.wave_counts.iter().enumerate() {
            let waves = waves.swap(0, Relaxed);
            if waves == 0 { continue; }
            counts.clear();
            for (expert, hits) in self.distinct_hits[layer * self.experts_per_layer..][..self.experts_per_layer].iter().enumerate() {
                // Many experts are unused, and a plain load costs a tenth of the exchange.
                let hits = if hits.load(Relaxed) == 0 { 0 } else { hits.swap(0, Relaxed) };
                if hits.min(waves) > 0 { counts.push((expert, hits.min(waves))); }
            }
            each(layer, waves, &counts);
        }
    }
}

/// A read in the middle of a wave, whose hits are counted before the wave itself: what is lost is one use of the experts
/// counted by then, and nothing before or after it.
#[cfg(test)]
#[test]
fn a_wave_read_halfway_costs_one_use_of_what_was_counted() {
    let observer = WaveRouteObserver::new(vec![0, 1], 64).unwrap();
    let route = |expert_id| ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 };
    let wave = || { observer.record_masked_wave(1, 2, &[route(3), route(4)], &[0]).unwrap(); };
    let hit = |expert: usize| observer.distinct_hits[64 + expert].fetch_add(1, Relaxed);
    let read = || {
        let mut all = Vec::new();
        observer.drain(|layer, waves, counts| all.push((layer, waves, counts.to_vec())));
        all
    };
    (0..3).for_each(|_| wave());
    // Expert 3 of the fourth wave is counted, 4 and the wave are not.
    hit(3);
    assert_eq!(read(), [(1, 3, vec![(3, 3), (4, 3)])], "all that came before");
    hit(4);
    assert!(read().is_empty(), "no wave yet: the use of 4 stays for the next read");
    observer.wave_counts[1].fetch_add(1, Relaxed);
    assert_eq!(read(), [(1, 1, vec![(4, 1)])], "only expert 3 lost its use");
    (0..2).for_each(|_| wave());
    assert_eq!(read(), [(1, 2, vec![(3, 2), (4, 2)])], "all that came after");
}
