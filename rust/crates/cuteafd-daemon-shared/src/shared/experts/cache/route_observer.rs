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
            "waves": get(&self.waves), "swaps_requested": get(&self.swaps_requested), "swaps_committed": get(&self.swaps_committed),
            "start": cuteafd_loader_placement::placement::saved_use::started_from()});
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

/// Reused scratch buffer populated by [`WaveRouteObserver::drain_deltas`].
#[derive(Debug, Default)]
pub struct RouteDeltaBatch {
    /// Per tracked layer index: `(layer_id, wave_delta, Vec<(expert_id, distinct_appearances)>)`.
    pub layers: Vec<(usize, u64, Vec<(usize, u64)>)>,
    pub hot_routes: u64,
    pub cold_routes: u64,
    pub observed_waves: u64,
}

impl RouteDeltaBatch {
    pub fn clear(&mut self) {
        self.layers.clear();
        self.hot_routes = 0;
        self.cold_routes = 0;
        self.observed_waves = 0;
    }
}

/// Lock-free distinct-expert & hot/cold route telemetry shared between the Spark exchange worker
/// thread (producer) and the coordinator engine thread (consumer at step boundaries).
pub struct WaveRouteObserver {
    layer_ids: Vec<usize>,
    experts_per_layer: usize,
    /// Since the start, as `wave_counts`: a drain lowers neither, so that they can be read beside it.
    distinct_hits: Vec<AtomicU64>,
    wave_counts: Vec<AtomicU64>,
    /// How much of them was drained. Only the thread that drains uses these.
    drained_hits: Vec<AtomicU64>,
    drained_waves: Vec<AtomicU64>,
    hot_routes: AtomicU64,
    cold_routes: AtomicU64,
    observed_waves: AtomicU64,
    /// The same counters for prefill waves split between card and Sparks (#1645).
    prefill: std::sync::OnceLock<Box<WaveRouteObserver>>,
    /// Cards that compute a part of every wave.
    cards: usize,
    /// Whether card and Sparks note when they are done with each wave.
    timed: bool,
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

    /// Only counts: no wave is timed, so the card writes no notes for it. For a map that stays as it is.
    pub fn counting_only(mut self) -> Self {
        self.timed = false;
        self
    }

    pub fn is_timed(&self) -> bool { self.timed }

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

    /// `(hot routes, cold routes, waves)` since the last drain.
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
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            distinct_hits: zeros(total),
            wave_counts: zeros(layer_ids.len()),
            drained_hits: zeros(total),
            drained_waves: zeros(layer_ids.len()),
            layer_ids,
            experts_per_layer,
            hot_routes: AtomicU64::new(0),
            cold_routes: AtomicU64::new(0),
            observed_waves: AtomicU64::new(0),
            prefill: std::sync::OnceLock::new(),
            cards: 1,
            timed: true,
            finishes: std::sync::OnceLock::new(),
        })
    }

    pub fn layer_ids(&self) -> &[usize] {
        &self.layer_ids
    }

    pub fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    /// Waves `expert_id` appeared in since the last drain, for a count between two drains.
    pub fn buffered(&self, layer_id: usize, expert_id: usize) -> u64 {
        match self.layer_ids.binary_search(&layer_id) {
            Ok(layer) if expert_id < self.experts_per_layer => {
                let at = layer * self.experts_per_layer + expert_id;
                self.distinct_hits[at].load(Relaxed) - self.drained_hits[at].load(Relaxed)
            }
            _ => 0,
        }
    }

    /// Record one masked wave of this observer's phase **after** RDMA dispatch.
    ///
    /// Deduplicates expert appearances within the wave using a stack-allocated bitset so each
    /// distinct expert appearing in the wave increments its per-layer counter by 1 (matching
    /// Arm 3 distinct-appearance scoring in `glm53-replay-report.md`). Returns what a timed wave asks of card and Sparks,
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
        self.count_appearances(layer_idx, seen);
        self.hot_routes.fetch_add(hot, Relaxed);
        self.cold_routes.fetch_add(cold, Relaxed);
        self.observed_waves.fetch_add(1, Relaxed);
        self.timed.then_some(wave)
    }

    /// A fully remote layer sends unmasked waves. Only paired fixed maps rank across
    /// layers. These counts do not participate in hit-rate or finish-time telemetry.
    pub(crate) fn record_remote_wave(&self, layer: usize, routes: &[ExpertProtocolV2RouteEntry]) {
        if self.timed || self.cards != 2 || routes.is_empty() { return; }
        let Ok(index) = self.layer_ids.binary_search(&layer) else { return; };
        let mut seen = [0u64; BITSET_WORDS];
        for route in routes {
            let id = route.expert_id as usize;
            if id < self.experts_per_layer { seen[id / 64] |= 1u64 << (id % 64); }
        }
        self.count_appearances(index, seen);
    }

    fn count_appearances(&self, layer_idx: usize, seen: [u64; BITSET_WORDS]) {
        let e = self.experts_per_layer;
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
        // After its experts: a wave that is counted has all its hits.
        self.wave_counts[layer_idx].fetch_add(1, Release);
    }

    /// Per layer the waves and each expert's appearances since the start, drained or not. Of a wave that is being recorded
    /// some experts may be in, and the wave itself not yet; a later copy has all of it.
    pub(super) fn counts(&self) -> super::save_use::Counts {
        self.layer_ids.iter().zip(self.distinct_hits.chunks_exact(self.experts_per_layer)).zip(&self.wave_counts)
            .map(|((&layer, hits), waves)| {
                // Read before the hits, which are counted before their wave.
                let waves = waves.load(Acquire);
                (layer, waves, hits.iter().map(|hits| hits.load(Relaxed)).collect())
            }).collect()
    }

    /// What came since the last drain, into `out`, at a step boundary. For one thread only.
    pub fn drain_deltas(&self, out: &mut RouteDeltaBatch) {
        out.clear();
        out.hot_routes = self.hot_routes.swap(0, Relaxed);
        out.cold_routes = self.cold_routes.swap(0, Relaxed);
        out.observed_waves = self.observed_waves.swap(0, Relaxed);
        let e = self.experts_per_layer;
        for (layer_idx, &layer_id) in self.layer_ids.iter().enumerate() {
            let waves = self.wave_counts[layer_idx].load(Relaxed);
            let waves = waves - self.drained_waves[layer_idx].swap(waves, Relaxed);
            let base = layer_idx * e;
            let mut counts = Vec::new();
            for (eid, (hits, drained)) in self.distinct_hits[base..base + e].iter().zip(&self.drained_hits[base..base + e]).enumerate() {
                let (hits, before) = (hits.load(Relaxed), drained.load(Relaxed));
                if hits != before {
                    drained.store(hits, Relaxed);
                    counts.push((eid, hits - before));
                }
            }
            if waves > 0 || !counts.is_empty() {
                out.layers.push((layer_id, waves, counts));
            }
        }
    }
}
