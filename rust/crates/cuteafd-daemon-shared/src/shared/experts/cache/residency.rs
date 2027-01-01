//! Which experts lie on the card while serving (`EXPERT_SWAP_BOUNDARY=on`, #1690): brings the use counted in decode to
//! the rules of [`cuteafd_core::expert_balance`], and their swaps to the [`OnlineSwapCoordinator`].
//!
//! Reading the counters and planning touches every expert of every layer. A thread of its own does that, every 2 s: the
//! engine thread gives the rules away and takes them back at a later tick. In between no new swap starts, while those on
//! their way go on. The engine thread never waits for the other one, also not if it is slow or gone.

use super::*;
use cuteafd_core::expert_balance::{Expert, Placement, Residency, UseWindow};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};

/// A plan takes milliseconds. One that is this late is worth a warning.
const LATE_NS: u64 = 10_000_000_000;

/// Where the experts of each layer lie: on the card, and on the Sparks. Both, one or the other.
type Map = Vec<[Vec<u64>; 2]>;

struct Job { rules: Residency, map: Map, now_ns: u64 }
struct Planned { rules: Residency, used: UseWindow, us: f64 }

enum Rules {
    Here(Residency),
    /// At the planner since then; the flag says that it has been reported late.
    Away(u64, bool),
    /// The planner is gone, and the rules with it.
    Lost,
}

/// Decides which experts are swapped, and starts the swaps at the pace of the rules.
pub struct Decider {
    rules: Rules,
    /// The rules count layers from 0.
    layer_ids: Vec<usize>,
    jobs: Sender<Job>,
    planned: Receiver<Planned>,
    /// Swaps that ended while the rules were away.
    ended: Vec<EndedSwap>,
    /// The last call and the one before.
    called_ns: Option<(u64, u64)>,
    /// The use as the last plan saw it, and where it has been counted since.
    used: UseWindow,
    observer: Arc<WaveRouteObserver>,
}

/// Reads the use since the last plan and makes the next one.
fn plan(observer: &WaveRouteObserver, Job { mut rules, map, now_ns }: Job) -> Planned {
    let begun = std::time::Instant::now();
    observer.drain(|layer, waves, counts| rules.observe(layer, waves, counts));
    let map: Vec<Placement> = map.iter().map(|[resident, on_sparks]| Placement { resident, on_sparks }).collect();
    rules.plan(now_ns, &map);
    let used = rules.window().clone();
    Planned { rules, used, us: begun.elapsed().as_secs_f64() * 1e6 }
}

impl Decider {
    pub fn new<C: ExpertPullClient, R: RepackExecutor>(
        mover: &OnlineSwapCoordinator<C, R>, observer: Arc<WaveRouteObserver>,
    ) -> Result<Self> {
        Self::with_planner(mover, observer, plan)
    }

    fn with_planner<C: ExpertPullClient, R: RepackExecutor>(
        mover: &OnlineSwapCoordinator<C, R>, observer: Arc<WaveRouteObserver>,
        plan: impl Fn(&WaveRouteObserver, Job) -> Planned + Send + 'static,
    ) -> Result<Self> {
        let layer_ids: Vec<usize> = mover.master().layers().map(|(&layer, _)| layer).collect();
        ensure!(layer_ids == observer.layer_ids(), "the counted layers {:?} are not the swapped ones {layer_ids:?}", observer.layer_ids());
        let experts = mover.master().layers().map(|(&layer_id, layer)| {
            ensure!(layer.layout.experts == observer.experts_per_layer(), "layer {layer_id} has {} experts, counted are {}",
                layer.layout.experts, observer.experts_per_layer());
            let mut keys = Vec::new();
            Ok((0..layer.layout.experts).map(|expert| {
                // An expert that can't be swapped gets a pool of its own.
                let key = layer.swap_pool(expert).ok_or(expert);
                let pool = keys.iter().position(|other| *other == key).unwrap_or_else(|| { keys.push(key); keys.len() - 1 });
                Expert { pool, bytes: mover.pull_bytes(layer_id, expert) }
            }).collect())
        }).collect::<Result<Vec<Vec<Expert>>>>()?;
        let counted = Arc::clone(&observer);
        let (jobs, inbox) = channel::<Job>();
        let (outbox, planned) = channel();
        // Never joined: it ends with `jobs`, and holds nothing of the engine but the counters.
        std::thread::Builder::new().name("expert-plan".into()).spawn(move || {
            for job in inbox {
                if outbox.send(plan(&observer, job)).is_err() { return; }
            }
        }).context("starting the thread that plans the expert residency")?;
        let rules = Residency::new(experts);
        let used = rules.window().clone();
        Ok(Self { rules: Rules::Here(rules), layer_ids, jobs, planned, ended: Vec::new(), called_ns: None, used, observer: counted })
    }

    /// Waits for the plan under way, so that tests with a clock of their own don't race the planner.
    #[cfg(test)]
    pub(crate) fn wait(&mut self) {
        if matches!(self.rules, Rules::Away(..)) {
            let planned = self.planned.recv_timeout(std::time::Duration::from_secs(20)).expect("a plan within 20 s");
            (self.rules, self.used) = (Rules::Here(planned.rules), planned.used);
        }
    }

    /// Takes the rules back if the planner is done with them.
    pub(super) fn receive(&mut self, now_ns: u64) {
        let Rules::Away(since_ns, warned) = &mut self.rules else { return };
        match self.planned.try_recv() {
            Ok(Planned { rules, used, us }) => {
                if let Some(trace) = trace::get() {
                    trace.write(serde_json::json!({"type": "plan", "ns": *since_ns, "us": us, "swaps": rules.waiting(), "spread": rules.spread()}));
                }
                (self.rules, self.used) = (Rules::Here(rules), used);
            }
            Err(TryRecvError::Disconnected) => {
                tracing::error!("EXPERT_SWAP_BOUNDARY=on: the thread that plans the expert residency has failed; the experts on the card stay as they are");
                self.rules = Rules::Lost;
            }
            Err(TryRecvError::Empty) if !*warned && now_ns.saturating_sub(*since_ns) >= LATE_NS => {
                tracing::warn!("EXPERT_SWAP_BOUNDARY=on: an expert residency plan is {} s late; no new swaps until it is there", LATE_NS / 1_000_000_000);
                *warned = true;
            }
            Err(TryRecvError::Empty) => {}
        }
    }

    /// After every tick of `mover`: starts the swaps that are due, or gives the rules away for a new plan. Returns how many
    /// swaps it started.
    pub fn step<C: ExpertPullClient, R: RepackExecutor>(
        &mut self, now_ns: u64, mover: &mut OnlineSwapCoordinator<C, R>,
    ) -> Result<usize> {
        // Calls come in groups: one at the boundary, one or two right after it, and then none for the whole step. The slots
        // of finished repacks come free in the second one, so swaps for the whole step start there, although the next call
        // may be near. The time since the call before the last one has that long stretch in it both times.
        let (last_ns, before_ns) = self.called_ns.unwrap_or((now_ns, now_ns));
        self.called_ns = Some((now_ns, last_ns));
        let until_ns = now_ns + now_ns.saturating_sub(before_ns).max(1);
        self.ended.append(&mut mover.take_ended());
        self.receive(now_ns);
        let Rules::Here(rules) = &mut self.rules else { return Ok(0) };
        for swap in self.ended.drain(..) {
            let Ok(layer) = self.layer_ids.binary_search(&swap.layer_id) else { continue };
            if swap.failed { rules.failed(now_ns, layer, swap.promote_expert) } else { rules.finished(layer, swap.promote_expert) }
        }
        if mover.is_transport_down() { return Ok(0); }
        if rules.due(now_ns) {
            let map = mover.master().layers().map(|(_, layer)| [layer.resident_bitset.clone(), layer.spark_resident.clone()]).collect();
            let Rules::Here(rules) = std::mem::replace(&mut self.rules, Rules::Away(now_ns, false)) else { unreachable!() };
            // A planner that is gone shows when its answer is asked for.
            let _ = self.jobs.send(Job { rules, map, now_ns });
            return Ok(0);
        }
        // The pace is kept on average. What starts together is bounded by the staging slots, after a pause too: time in
        // which nothing moved gives credit for one transfer.
        let (mut started, mut stalled) = (0, false);
        for _ in 0..mover.staging().slot_count() {
            if !mover.takes_orders(now_ns) { break; }
            let next = rules.next(now_ns, until_ns, |swap| {
                let can_start = mover.can_start(self.layer_ids[swap.layer], swap.admit);
                stalled |= !can_start;
                can_start
            });
            let Some(swap) = next else { break };
            started += usize::from(mover.order(now_ns, self.layer_ids[swap.layer], swap.admit, swap.evict)?);
        }
        if stalled { mover.count_stall(); }
        Ok(started)
    }

    /// Appends how much each expert of `layer_id` was used lately, wherever it was computed: as the last plan saw it, and
    /// every wave since then. Without those waves the decode share was up to 6 % slower after a change of load (simulated,
    /// #1690), and knew nothing before the first plan.
    pub fn uses(&self, layer_id: usize, out: &mut Vec<f64>) {
        let Ok(layer) = self.layer_ids.binary_search(&layer_id) else { return };
        out.extend(self.used.uses(layer).iter().zip(self.observer.counted(layer)).map(|(used, since)| used + since as f64));
    }

    /// Swaps of the last plan that have not started, and the measured spread of the use; `None` while the next is made.
    pub fn plan(&self) -> Option<(usize, f64)> {
        match &self.rules {
            Rules::Here(rules) => Some((rules.waiting(), rules.spread())),
            _ => None,
        }
    }
}

#[cfg(test)]
#[path = "residency_tests.rs"]
mod tests;
