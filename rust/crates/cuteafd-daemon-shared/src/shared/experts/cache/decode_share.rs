//! Which residents the card computes in decode, step by step (#1722): the rule of [`cuteafd_core::expert_balance::Share`]
//! fed with the finish times of the running waves ([`super::finish`]).
//!
//! It moves no expert. A resident the card leaves to the Sparks keeps its slot, and its use counts for the swaps as before:
//! [`WaveRouteObserver`] counts an expert wherever it is computed, and the order in which residents go to the Sparks comes
//! from the same counts ([`AdaptivePerLayerPolicy::uses`](super::AdaptivePerLayerPolicy::uses)).
use super::{route_observer::CACHE_STATS, ExpertPullClient, OnlineSwapCoordinator, RepackExecutor, WaveRouteObserver};
use anyhow::{ensure, Result};
use cuteafd_core::expert_balance::{Observation, Placement, Share, ShareDiagnostics};
use std::sync::mpsc;

/// Steps whose finish times wait for the next boundary at most; more are lost.
const STEPS_KEPT: usize = 4;

/// What the rule has done in a `--map-lossless` run.
#[derive(Debug, Clone, Default)]
pub struct Ruled {
    /// What the card is meant to keep of the residents' use, as the mean of the layers.
    pub kept: f64,
    /// Sets of a layer changed by a decision with the length of a trip to the Sparks known. Not counted: the sets it began with,
    /// and those that came back because the number of requests moved to another group.
    pub sets: u64,
    /// Whether the rule knows that length now.
    pub trip_known: bool,
    /// How many of the `layers` it has decided on with that length known, whether a set changed or not.
    pub decided: usize,
    pub layers: usize,
    /// By layer number, once the first round has begun.
    pub diagnostics: Vec<(usize, ShareDiagnostics)>,
}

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
    /// See [`Ruled::sets`], and by layer [`Ruled::decided`].
    sets_decided: u64,
    decided: Vec<bool>,
    /// Somebody else has set what the card computes: the next decision asks for the rule's own set of every layer.
    overruled: bool,
}

impl DecodeShare {
    pub(super) fn new(observer: &WaveRouteObserver) -> Result<Self> {
        let layers = observer.layer_ids().to_vec();
        Ok(Self {
            rule: Share::new(layers.len(), observer.experts_per_layer()),
            finishes: observer.finish_times(STEPS_KEPT * layers.len())?,
            sets_decided: 0,
            decided: vec![false; layers.len()],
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

    /// Before the first step of a map check: of every word of the residents the card computes only `on_card`, and the rule knows it.
    /// So nearly every wave needs the Sparks, and there is something to take back or to give away.
    pub(super) fn start_with<C: ExpertPullClient, R: RepackExecutor>(
        &mut self, on_card: impl Fn(u64) -> u64, coordinator: &mut OnlineSwapCoordinator<C, R>,
    ) -> Result<()> {
        let mut sets = Vec::new();
        for (index, (&layer, state)) in coordinator.master().layers().enumerate() {
            ensure!(self.layers.get(index) == Some(&layer), "online layer {layer} is not observed");
            let (placement, mut uses) = (state.placement(), Vec::new());
            coordinator.policy().uses(layer, &mut uses);
            self.rule.start_with(index, &on_card, &placement, &uses);
            sets.push((layer, self.rule.decode_on_card(index, &placement)));
        }
        for (layer, set) in sets { coordinator.set_decode_on_card(layer, &set)?; }
        Ok(())
    }

    /// See [`Ruled::sets`].
    pub(super) fn sets_decided(&self) -> u64 { self.sets_decided }

    pub(super) fn ruled(&self) -> Ruled {
        Ruled {
            kept: self.rule.kept(),
            sets: self.sets_decided,
            trip_known: self.rule.trip_known(),
            decided: self.decided.iter().filter(|decided| **decided).count(),
            layers: self.layers.len(),
            diagnostics: self.layers.iter().copied().zip(self.rule.diagnostics().unwrap_or_default().iter().cloned()).collect(),
        }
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
        // Only a map check counts decisions.
        let decisions = |rule: &Share| rule.diagnostics().unwrap_or_default().iter().map(|layer| layer.decisions).collect::<Vec<_>>();
        let (known, before) = (self.map_requests.is_some() && self.rule.trip_known(), decisions(&self.rule));
        let changed = self.rule.step(now_ns, requests, &placements, |layer, uses| policy.uses(self.layers[layer], uses));
        if known && self.rule.trip_known() {
            for (layer, _) in before.iter().zip(decisions(&self.rule)).enumerate().filter(|(_, (before, now))| now > *before) {
                self.decided[layer] = true;
                self.sets_decided += u64::from(changed.contains(&layer));
            }
        }
        let asked = if std::mem::take(&mut self.overruled) { (0..self.layers.len()).collect() } else { changed.clone() };
        let sets: Vec<_> = asked.iter().map(|&layer| (self.layers[layer], self.rule.decode_on_card(layer, &placements[layer]))).collect();
        for (layer, set) in &sets { coordinator.set_decode_on_card(*layer, set)?; }
        self.sets_changed += changed.len() as u64;
        CACHE_STATS.share(self.rule.kept(), self.rule.target(), changed.len());
        Ok(changed.len())
    }
}
