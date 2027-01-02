//! Which residents the card computes in decode, step by step (#1722): the rule of [`cuteafd_core::expert_balance::Share`]
//! fed with the finish times of the running waves ([`super::finish`]).
//!
//! It moves no expert. A resident the card leaves to the Sparks keeps its slot, and its use counts for the swaps as before:
//! [`WaveRouteObserver`] counts an expert wherever it is computed, and the order in which residents go to the Sparks comes
//! from the same counts ([`AdaptivePerLayerPolicy::uses`](super::AdaptivePerLayerPolicy::uses)).
use super::{route_observer::CACHE_STATS, ExpertPullClient, OnlineSwapCoordinator, RepackExecutor, WaveRouteObserver};
use anyhow::{ensure, Result};
use cuteafd_core::expert_balance::{Observation, Placement, Share};
use std::sync::mpsc;

/// Steps whose finish times wait for the next boundary at most; more are lost.
const STEPS_KEPT: usize = 4;

pub(super) struct DecodeShare {
    pub(super) rule: Share,
    finishes: mpsc::Receiver<(u64, Observation)>,
    /// The layers of the loop: [`Observation::layer`] and the rule count within it.
    layers: Vec<usize>,
    /// Requests of the last decode step; 0 before the first.
    pub(super) requests: usize,
    /// `None` outside the map check. From its first ruled verify step, `Some(requests)` until
    /// the next free boundary and `Some(0)` between rounds.
    map_requests: Option<usize>,
    /// Sets of a layer changed so far.
    sets_changed: u64,
    /// Somebody else has set what the card computes: the next decision asks for the rule's own set of every layer.
    overruled: bool,
}

impl DecodeShare {
    pub(super) fn new(observer: &WaveRouteObserver) -> Result<Self> {
        let layers = observer.layer_ids().to_vec();
        Ok(Self {
            rule: Share::new(layers.len(), observer.experts_per_layer()),
            finishes: observer.finish_times(STEPS_KEPT * layers.len())?,
            layers,
            requests: 0,
            map_requests: None,
            sets_changed: 0,
            overruled: false,
        })
    }

    pub(super) fn map_verify(&mut self, requests: usize) {
        // The previous round's controls can fill the bounded channel after its boundary.
        self.drop_finish_times();
        if self.map_requests.is_none() { self.rule.enable_diagnostics(); }
        self.map_requests = Some(requests);
    }

    /// The waves measured so far count for nothing.
    pub(super) fn drop_finish_times(&mut self) { self.finishes.try_iter().for_each(drop); }

    /// A goal has set what the card computes, and the rule goes on from its own sets when it decides again.
    pub(super) fn overrule(&mut self) { self.overruled = true; }

    /// What the card is meant to keep of the residents' use (mean of the layers), and how many sets of a layer have changed.
    pub(super) fn state(&self) -> (f64, u64) { (self.rule.kept(), self.sets_changed) }

    /// At the boundary of a decode step at which the map may change, not where a prefill ended: takes in the waves measured since the last one and asks for the sets that
    /// change. How many layers did.
    pub(super) fn step<C: ExpertPullClient, R: RepackExecutor>(
        &mut self, now_ns: u64, coordinator: &mut OnlineSwapCoordinator<C, R>,
    ) -> Result<usize> {
        let requests = self.map_requests.as_mut().map_or(self.requests, std::mem::take);
        // Replays and controls each run one row per step. Their timings would dominate a grouped
        // verify. A one-row verify at the tail is indistinguishable, so omit its timing too.
        for (at_ns, wave) in self.finishes.try_iter() {
            if requests > 0 && (self.map_requests.is_none() || wave.rows > 1) { self.rule.observe(at_ns, &wave); }
        }
        if requests == 0 { return Ok(0); }
        let placements: Vec<Placement> = coordinator.master().layers().map(|(_, layer)| layer.placement()).collect();
        ensure!(placements.len() == self.layers.len(), "{} online layers, {} observed", placements.len(), self.layers.len());
        let policy = coordinator.policy();
        let changed = self.rule.step(now_ns, requests, &placements, |layer, uses| policy.uses(self.layers[layer], uses));
        let asked = if std::mem::take(&mut self.overruled) { (0..self.layers.len()).collect() } else { changed.clone() };
        let sets: Vec<_> = asked.iter().map(|&layer| (self.layers[layer], self.rule.decode_on_card(layer, &placements[layer]))).collect();
        for (layer, set) in &sets { coordinator.set_decode_on_card(*layer, set)?; }
        self.sets_changed += changed.len() as u64;
        CACHE_STATS.share(self.rule.kept(), self.rule.target(), changed.len());
        Ok(changed.len())
    }
}
