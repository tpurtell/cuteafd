//! The decider on the real mover: pulls and repacks take simulated time, everything else is the engine's code.

use super::super::tests::make_synthetic_layer_init;
use super::*;
use crate::shared::experts::pull::Board;
use cuteafd_loader_placement::formats::fitq2::routed_shard;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::rc::Rc;

#[path = "../../../../../cuteafd-core/src/expert_balance/traffic.rs"]
mod traffic;
use traffic::{ranking, routes, Phase, Rng, EXPERTS, LAYERS};

const MS: u64 = 1_000_000;
const S: u64 = 1000 * MS;
/// An expert of 6.4 MB in all.
const HIDDEN: usize = 4096;
const INTERMEDIATE: usize = 1024;
const SPARKS: usize = 2;
/// As in `expert_balance`.
const PACE: f64 = 1.2e9;
const CODES: ExpertCodePair = ExpertCodePair { fc1_marker: 4, fc2_marker: 4 };

struct Pull { ticket: Ticket, at_ns: u64, done_ns: u64, key: (usize, usize), card: u8, open: bool }

/// Pulls of 3 ms on card 0 and 4 ms on card 1.
struct SimPull {
    clock: Rc<Cell<u64>>,
    cards: usize,
    share: u32,
    log: RefCell<Vec<Pull>>,
    /// Layer and expert whose pulls fail, and whose pulls don't end.
    failing: RefCell<BTreeSet<(usize, usize)>>,
    stuck: RefCell<BTreeSet<(usize, usize)>>,
}

impl SimPull {
    /// Time, layer and expert of every pull on card 0.
    fn orders(&self) -> Vec<(u64, usize, usize)> {
        self.log.borrow().iter().filter(|pull| pull.card == 0).map(|pull| (pull.at_ns, pull.key.0, pull.key.1)).collect()
    }
}

impl ExpertPullClient for SimPull {
    fn spark_world(&self) -> usize { SPARKS }
    fn card_count(&self) -> usize { self.cards }
    fn shares(&self, _: ExpertKey) -> Result<Vec<Share>, PullError> {
        Ok((0..SPARKS as u8).map(|rank| Share { rank, bytes: self.share }).collect())
    }
    fn request(&self, _: ExpertKey, _: u64) -> Result<Ticket, PullError> { unreachable!() }
    fn request_on_card(&self, key: ExpertKey, card: u8, _: u64, _: &[u8]) -> Result<Ticket, PullError> {
        let mut log = self.log.borrow_mut();
        let ticket = Board::default().open(log.len() as u64 + 1).unwrap();
        let (at_ns, done_ns) = (self.clock.get(), self.clock.get() + (3 + u64::from(card)) * MS);
        log.push(Pull { ticket, at_ns, done_ns, key: (key.layer as usize, key.expert as usize), card, open: true });
        Ok(ticket)
    }
    fn state(&self, ticket: Ticket) -> State {
        let log = self.log.borrow();
        let pull = log.iter().rfind(|pull| pull.ticket == ticket).unwrap();
        assert!(pull.open, "a closed ticket is asked for");
        if self.stuck.borrow().contains(&pull.key) || pull.done_ns > self.clock.get() { State::Landing }
        else if self.failing.borrow().contains(&pull.key) { State::Failed(Failure::Link) } else { State::Complete }
    }
    fn cancel(&self, ticket: Ticket) {
        self.stuck.borrow_mut().retain(|key| self.log.borrow().iter().rfind(|pull| pull.ticket == ticket).unwrap().key != *key);
    }
    fn close(&self, ticket: Ticket) { self.log.borrow_mut().iter_mut().rfind(|pull| pull.ticket == ticket).unwrap().open = false; }
}

/// Repacks of 50 us, as in the traces (#1690, #1711).
struct SimRepack { clock: Rc<Cell<u64>>, done_ns: Vec<u64> }

impl RepackExecutor for SimRepack {
    fn start_repack(&mut self, _: usize, _: u64, _: &Fitq2RepackPlan) -> std::result::Result<u64, RepackStartError> {
        self.done_ns.push(self.clock.get() + MS / 20);
        Ok(self.done_ns.len() as u64 - 1)
    }
    fn start_repack_on_card(&mut self, _: usize, slot: usize, offset: u64, plan: &Fitq2RepackPlan) -> std::result::Result<u64, RepackStartError> {
        self.start_repack(slot, offset, plan)
    }
    fn poll_repack(&mut self, fence: u64) -> Result<bool> { Ok(self.done_ns[fence as usize] <= self.clock.get()) }
    fn drain_repack_fallback(&mut self, _: u64) -> Result<()> { Ok(()) }
}

struct Sim {
    mover: OnlineSwapCoordinator<SimPull, SimRepack>,
    decider: Decider,
    observer: Arc<WaveRouteObserver>,
    clock: Rc<Cell<u64>>,
    steps: u64,
}

fn mover(cards: usize, residents: &[Vec<usize>], experts: usize) -> (OnlineSwapCoordinator<SimPull, SimRepack>, Rc<Cell<u64>>) {
    let clock = Rc::new(Cell::new(0));
    let shards: Vec<_> = (0..cards).map(|card| routed_shard(INTERMEDIATE, cards, card).unwrap()).collect();
    let (mut inits, mut targets) = (Vec::new(), vec![BTreeMap::new(); cards]);
    for (layer_id, residents) in residents.iter().enumerate() {
        let mut residents = residents.clone();
        residents.sort_unstable();
        let (mut init, geometry) = make_synthetic_layer_init(layer_id, experts, &residents, layer_id * 64);
        (init.layout.world, init.layout.intermediate) = (cards, shards[0].width);
        for buffer in &mut init.layout.buffers {
            match buffer.name.as_str() {
                "descriptor_map" => {}
                "intermediate_rotations" => buffer.bytes = experts * 3 * shards[0].width * 2,
                _ => buffer.bytes = experts * HIDDEN * 2,
            }
        }
        inits.push(init);
        for (card, shard) in shards.iter().enumerate() {
            targets[card].insert(layer_id, Fitq2TargetGeometry { world: cards, rank: card, hidden: HIDDEN, global_intermediate: INTERMEDIATE,
                local_intermediate: shard.width, intermediate_offset: shard.first, ..geometry.clone() });
        }
    }
    let share = fitq2_spark_share_bytes(HIDDEN, INTERMEDIATE, SPARKS, true, CODES).unwrap() as u32;
    let strides = targets.iter().map(|card| fitq2_card_pull_bytes(&card[&0], SPARKS, CODES).unwrap().next_multiple_of(4096) as u64).collect();
    let pull = SimPull { clock: clock.clone(), cards, share, log: RefCell::default(), failing: RefCell::default(), stuck: RefCell::default() };
    let master = MasterResidentTable::new(inits, 2).unwrap();
    let repack = SimRepack { clock: clock.clone(), done_ns: Vec::new() };
    (OnlineSwapCoordinator::new_multi_card(master, targets, cards, 4, strides, SPARKS, Some(pull), repack).unwrap(), clock)
}

impl Sim {
    fn new(cards: usize, residents: &[Vec<usize>], experts: usize) -> Self {
        let (mover, clock) = mover(cards, residents, experts);
        let observer = Arc::new(WaveRouteObserver::new((0..residents.len()).collect(), experts).unwrap());
        let decider = Decider::new(&mover, Arc::clone(&observer)).unwrap();
        Self { mover, decider, observer, clock, steps: 0 }
    }

    /// One layer of 64 experts, residents 0 to 33; the reserve of two slots takes 32 and 33 from the card.
    fn small() -> Self { Self::new(1, &[(0..34).collect()], 64) }

    fn wave(&self, layer: usize, used: impl IntoIterator<Item = usize>) {
        let routes: Vec<_> = used.into_iter().map(|expert| ExpertProtocolV2RouteEntry { row_index: 0, expert_id: expert as u32, gate_weight: 1.0 }).collect();
        self.observer.record_masked_wave(layer, 1, &routes, &vec![0; routes.len()]);
    }

    fn tick(&mut self, now: u64) -> usize {
        self.clock.set(now);
        let done = self.steps;
        self.mover.tick(now, |fence| Ok(fence < done)).unwrap();
        self.decider.step(now, &mut self.mover).unwrap()
    }

    /// One step as the engines do it: a tick, the waves, a tick within the step. Returns the swaps started.
    fn step(&mut self, now: u64, length: u64, waves: impl FnOnce(&Self)) -> usize {
        let mut started = self.tick(now);
        self.decider.wait();
        let (epoch, _) = self.mover.begin_all_lanes_step(SwapEpoch(0)).unwrap();
        waves(self);
        started += self.tick(now + length / 2);
        self.decider.wait();
        self.mover.end_all_lanes_step(epoch, self.steps).unwrap();
        self.steps += 1;
        started
    }

    fn resident(&self, layer: usize) -> Vec<usize> { self.mover.master().layer(layer).unwrap().resident_experts() }
    fn orders(&self) -> Vec<(u64, usize, usize)> { self.mover.pull_client().unwrap().orders() }
}

// ---- Simulated routes.

struct Replay { sim: Sim, on_card: Vec<(f64, f64)>, commits: Vec<(f64, u64)> }

impl Replay {
    fn on_card(&self, from: f64, to: f64) -> f64 {
        let picked: Vec<f64> = self.on_card.iter().filter(|at| (from..to).contains(&at.0)).map(|at| at.1).collect();
        picked.iter().sum::<f64>() / picked.len() as f64
    }
    fn swaps(&self, from: f64, to: f64) -> usize {
        self.sim.orders().iter().filter(|order| (from..to).contains(&(order.0 as f64 * 1e-9))).count()
    }
}

/// `start`: the topic whose most used experts lie on the card at the start.
fn replay(cards: usize, slots: usize, start: u64, steps: &[traffic::Step]) -> Replay {
    let residents: Vec<Vec<usize>> = (0..LAYERS).map(|layer| ranking(start, layer)[..slots].to_vec()).collect();
    let mut run = Replay { sim: Sim::new(cards, &residents, EXPERTS), on_card: Vec::new(), commits: Vec::new() };
    for (index, step) in steps.iter().enumerate() {
        let length = steps.get(index + 1).map_or(20 * MS, |next| next.at_ns - step.at_ns).min(40 * MS);
        let (mut used, mut hot) = (0, 0);
        run.sim.step(step.at_ns, length, |sim| for layer in 0..LAYERS {
            let experts: Vec<usize> = (0..EXPERTS).filter(|e| step.used[layer][e / 64] >> (e % 64) & 1 != 0).collect();
            let table = sim.mover.master().layer(layer).unwrap();
            (used, hot) = (used + experts.len(), hot + experts.iter().filter(|&&e| table.is_resident(e)).count());
            sim.wave(layer, experts);
        });
        let seconds = step.at_ns as f64 * 1e-9;
        run.on_card.push((seconds, hot as f64 / used as f64));
        run.commits.push((seconds, run.sim.mover.telemetry().swaps_committed));
    }
    run
}

/// What the best fixed choice of `slots` experts would have had on the card between two times.
fn best(steps: &[traffic::Step], slots: usize, from: f64, to: f64) -> f64 {
    let mut uses = vec![[0u64; EXPERTS]; LAYERS];
    for step in steps.iter().filter(|step| (from..to).contains(&(step.at_ns as f64 * 1e-9))) {
        for (layer, used) in step.used.iter().enumerate() {
            (0..EXPERTS).for_each(|e| uses[layer][e] += used[e / 64] >> (e % 64) & 1);
        }
    }
    let all: u64 = uses.iter().flatten().sum();
    uses.iter_mut().for_each(|layer| layer.sort_unstable_by(|a, b| b.cmp(a)));
    uses.iter().map(|layer| layer[..slots].iter().sum::<u64>()).sum::<u64>() as f64 / all as f64
}

/// A wrong map at the start, another topic at 25 s, 10 idle minutes at 50 s, then other loads.
#[test]
fn the_card_follows_topic_and_load_at_the_pace_of_the_rules() {
    let phase = |requests, topic, seconds| Phase { requests, topic, seconds };
    let mut steps = routes(&[phase(8, 1, 25.0), phase(8, 2, 25.0), phase(16, 2, 10.0), phase(1, 2, 12.0)], 7);
    let (idle_from, pause) = (50 * S, 600 * S);
    steps.iter_mut().filter(|step| step.at_ns >= idle_from).for_each(|step| step.at_ns += pause);
    for cards in [1, 2] {
        // The reserve of 2 slots per layer is no place for an expert.
        let slots = 206 * cards;
        let run = replay(cards, slots, 3, &steps);
        let at = |from: f64, to: f64| (run.on_card(from, to), best(&steps, slots - 2, from, to));
        for (name, (is, best)) in [("start", at(0.0, 2.0)), ("settled", at(15.0, 25.0)), ("new topic", at(25.0, 27.0)), ("18 s later", at(43.0, 50.0)),
            ("after the pause", at(650.0, 652.0)), ("16 requests", at(655.0, 660.0)), ("1 request", at(664.0, 672.0))] {
            println!("{cards} cards, {name}: {is:.3} of the used experts on the card, best fixed choice {best:.3}");
        }
        println!("{cards} cards: swaps per 5 s {:?}, after the pause {:?}", (0..10).map(|n| run.swaps(5.0 * n as f64, 5.0 * (n + 1) as f64)).collect::<Vec<_>>(),
            (0..5).map(|n| run.swaps(650.0 + 5.0 * n as f64, 655.0 + 5.0 * n as f64)).collect::<Vec<_>>());
        // Some 2900 swaps of 6.4 MB follow a new topic: 15.5 s at the pace.
        for (from, to) in [(15.0, 25.0), (43.0, 50.0), (655.0, 660.0), (664.0, 672.0)] {
            let (is, best) = at(from, to);
            assert!(is > 0.95 * best, "{cards} cards, {from} to {to} s: {is:.3} on the card, best {best:.3}");
        }
        assert!(run.on_card(650.0, 652.0) > 0.98 * run.on_card(45.0, 50.0), "idle time forgets nothing");
        // Bytes on one port, over every 10 orders and at once.
        let bytes = run.sim.mover.pull_bytes(0, 0) as f64;
        let orders = run.sim.orders();
        assert!((bytes * cards as f64 - 6.4e6).abs() < 0.2e6, "{bytes}");
        for pair in orders.windows(11) {
            let (moved, seconds) = (10.0 * bytes, (pair[10].0 - pair[0].0) as f64 * 1e-9);
            assert!(moved <= PACE * (seconds + 0.045) + 2.0 * bytes, "{cards} cards: {moved} bytes in {seconds} s from {} on", pair[0].0);
        }
        // With two cards an expert is half as large per port. Then the four staging slots, which come free only at a
        // tick, set the limit instead of the pace.
        let busy = run.swaps(4.0, 5.0) as f64;
        println!("{cards} cards: {busy} swaps in a second with work waiting, {:.2} GB/s per port", busy * bytes * 1e-9);
        assert!(busy > 0.8 * PACE / 6.4e6, "{cards} cards: {busy} swaps in a second");
        let t = run.sim.mover.telemetry();
        assert_eq!((t.swaps_requested, t.repacks_started), (orders.len() as u64, (orders.len() * cards) as u64), "{t:?}");
        assert!(t.swaps_committed + 4 >= t.swaps_requested);
    }
}

/// The use of every expert varies only by chance: once the most used are on the card, next to nothing moves.
#[test]
fn a_steady_load_moves_nothing() {
    let mut rng = Rng(5);
    let weights: Vec<Vec<f64>> = (0..LAYERS).map(|layer| {
        let mut chance = vec![0.0; EXPERTS];
        ranking(1, layer).into_iter().enumerate().for_each(|(rank, expert)| chance[expert] = 0.9 * (-(rank as f64) / 90.0).exp());
        chance
    }).collect();
    let residents: Vec<Vec<usize>> = (0..LAYERS).map(|layer| ranking(1, layer)[..206].to_vec()).collect();
    let mut sim = Sim::new(1, &residents, EXPERTS);
    let mut swaps = [0; 6];
    for step in 0..3000u64 {
        // Steps of 5 to 35 ms, so that plans see unequal numbers of waves.
        let now = step * 20 * MS + (step % 500) * 10 * MS / 100;
        swaps[(step / 500) as usize] += sim.step(now, 20 * MS, |sim| for (layer, chance) in weights.iter().enumerate() {
            sim.wave(layer, (0..EXPERTS).filter(|&e| rng.unit() < chance[e]));
        });
    }
    println!("steady load: swaps per 10 s {swaps:?} of {} residents", 204 * LAYERS);
    assert!(swaps[3..].iter().all(|&swaps| swaps <= 20), "{swaps:?}");
}

// ---- One rule at a time.

/// Residents 1 to 31 in a tenth of the waves, `hot` in each; 0 unused.
fn busy(sim: &Sim, waves: usize, hot: &[usize]) {
    for wave in 0..waves {
        sim.wave(0, hot.iter().copied().chain((1..32).filter(|e| e % 10 == wave % 10)));
    }
}

/// Runs steps of 20 ms with one wave each from `from` to `to` (in ms); returns the swaps started.
fn run(sim: &mut Sim, from: u64, to: u64, hot: &[usize]) -> usize {
    (from / 20..to / 20).map(|step| sim.step(step * 20 * MS, 20 * MS, |sim| busy(sim, 1, hot))).sum()
}

#[test]
fn the_most_used_expert_replaces_the_least_used_after_two_seconds() {
    let mut sim = Sim::small();
    assert_eq!(sim.resident(0), (0..32).collect::<Vec<_>>());
    assert_eq!(run(&mut sim, 0, 2000, &[40]), 0);
    assert_eq!(run(&mut sim, 2000, 2100, &[40]), 1);
    assert_eq!(sim.resident(0), (1..32).chain([40]).collect::<Vec<_>>());
    assert_eq!(run(&mut sim, 2100, 12_000, &[40]), 0, "and nothing after that");
}

#[test]
fn a_layer_without_waves_keeps_its_experts() {
    let mut sim = Sim::new(1, &[(0..34).collect(), (0..34).collect()], 64);
    run(&mut sim, 0, 9000, &[40, 41]);
    assert_eq!(sim.resident(1), (0..32).collect::<Vec<_>>());
    assert!(sim.resident(0).contains(&40) && sim.resident(0).contains(&41));
    // Many ticks and plans without a wave anywhere.
    let before = sim.orders().len();
    for second in 9..60 { assert_eq!(sim.step(second * S, 20 * MS, |_| {}), 0); }
    assert_eq!(sim.orders().len(), before);
}

#[test]
fn a_failed_transfer_waits_while_the_others_go_on() {
    let mut sim = Sim::small();
    sim.mover.pull_client().unwrap().failing.borrow_mut().insert((0, 40));
    run(&mut sim, 0, 20_000, &[40, 41]);
    let of = |expert| sim.orders().iter().filter(|order| order.2 == expert).map(|order| order.0).collect::<Vec<_>>();
    let tries = of(40);
    assert!((3..=4).contains(&tries.len()), "{tries:?}");
    assert!(tries.windows(2).all(|pair| pair[1] - pair[0] >= 5 * S), "{tries:?}");
    assert_eq!(of(41).len(), 1);
    assert!(sim.resident(0).contains(&41) && !sim.resident(0).contains(&40));
    assert_eq!(sim.mover.telemetry().pull_failed_link, tries.len() as u64);
    sim.mover.pull_client().unwrap().failing.borrow_mut().clear();
    run(&mut sim, 20_000, 28_000, &[40, 41]);
    assert!(sim.resident(0).contains(&40), "once the cause is gone it comes");
}

#[test]
fn a_new_plan_leaves_transfers_under_way_alone() {
    let mut sim = Sim::small();
    sim.mover.pull_client().unwrap().stuck.borrow_mut().insert((0, 40));
    run(&mut sim, 0, 3000, &[40]);
    assert_eq!(sim.orders().len(), 1, "40 for 0");
    // Two more plans, in which 40 is still wanted, 41 comes, and 0 would be the least used.
    run(&mut sim, 3000, 7000, &[40, 41]);
    assert_eq!(sim.orders().iter().map(|order| order.2).collect::<Vec<_>>(), [40, 41]);
    let resident = sim.resident(0);
    assert!(resident.contains(&0) && resident.contains(&41) && resident.len() == 32, "{resident:?}");
    sim.mover.pull_client().unwrap().stuck.borrow_mut().clear();
    run(&mut sim, 7000, 7100, &[40, 41]);
    let resident = sim.resident(0);
    assert!(!resident.contains(&0) && resident.contains(&40) && resident.len() == 32, "{resident:?}");
}

/// Two swaps fill the reserve of the layer. While a step still reads the slots of the first victims, the third waits,
/// but an expert of another layer goes ahead.
#[test]
fn a_full_pool_holds_up_only_its_own_swaps() {
    let mut sim = Sim::new(1, &[(0..34).collect(), (0..34).collect()], 64);
    let stuck = [(0, 40), (0, 41), (0, 42), (0, 43)];
    sim.mover.pull_client().unwrap().stuck.borrow_mut().extend(stuck);
    let waves = |sim: &Sim| for layer in 0..2 {
        // Layer 0 leads by more, so its swaps are first in the plan.
        sim.wave(layer, if layer == 0 { vec![40, 41, 42, 43] } else { vec![50, 1 + sim.steps as usize % 31] });
        if layer == 1 && sim.steps % 3 == 0 { sim.wave(1, [1]); }
    };
    for step in 0..110 { sim.step(step * 20 * MS, 20 * MS, waves); }
    let mut orders: Vec<_> = sim.orders().iter().map(|order| (order.1, order.2)).collect();
    assert_eq!(orders.iter().filter(|order| order.0 == 0).count(), 2, "{orders:?}");
    assert!(orders.contains(&(1, 50)), "{orders:?}");
    assert!(sim.mover.telemetry().k_stage_stalls > 0);
    sim.mover.pull_client().unwrap().stuck.borrow_mut().clear();
    for step in 110..125 { sim.step(step * 20 * MS, 20 * MS, waves); }
    orders = sim.orders().iter().map(|order| (order.1, order.2)).collect();
    assert_eq!(orders.iter().filter(|order| order.0 == 0).count(), 4, "{orders:?}");
}

/// An expert only on the card stays there, one that is nowhere on the Sparks isn't asked for. The mover admits only full
/// Spark pools so far, so nothing is committed here.
#[test]
fn only_experts_with_a_copy_on_the_sparks_move() {
    let mut sim = Sim::small();
    sim.mover.master.layer_mut(0).spark_resident = vec![!(1 << 0 | 1 << 40)];
    sim.mover.pull_client().unwrap().stuck.borrow_mut().insert((0, 41));
    run(&mut sim, 0, 6000, &[40, 41]);
    assert_eq!(sim.orders().iter().map(|order| order.2).collect::<Vec<_>>(), [41]);
    let state = sim.mover.staging().state(0).unwrap();
    assert!(matches!(state, StagingSlotState::Pulling { promote_expert: 41, evict_expert: 1.., .. }), "{state:?}");
}

/// Experts of equal codes but another width class (#1647) don't fit each other's slots: each is swapped within its own.
#[test]
fn compact_experts_are_swapped_within_their_width_class() {
    let mut sim = Sim::small();
    sim.mover.master.make_odd_experts_compact(true);
    sim.decider = Decider::new(&sim.mover, Arc::clone(&sim.observer)).unwrap();
    // 41, 43 and 45 are compact, and the only unused resident is not.
    run(&mut sim, 0, 4500, &[41, 43, 45]);
    let resident = sim.resident(0);
    assert!(resident.contains(&0) && [41, 43, 45].iter().all(|e| resident.contains(e)), "{resident:?}");
    assert_eq!(resident.iter().filter(|e| *e % 2 == 1).count(), 16, "{resident:?}");
    let refused = sim.mover.order(5 * S, 0, 47, 0).unwrap_err();
    assert!(refused.to_string().contains("don't fit"), "{refused}");
}

/// A class without a reserve isn't swapped, and nothing is planned for it that could only be refused.
#[test]
fn experts_of_a_pool_without_reserve_stay_where_they_are() {
    let mut sim = Sim::small();
    sim.mover.master.make_odd_experts_compact(false);
    sim.decider = Decider::new(&sim.mover, Arc::clone(&sim.observer)).unwrap();
    // 3 is hardly used, 41 and 43 are in every wave.
    for wave in 0..300 { sim.wave(0, [41, 43].into_iter().chain((4..32).filter(|e| e % 10 == wave % 10))); }
    sim.tick(0);
    sim.tick(2 * S);
    sim.decider.wait();
    assert_eq!(sim.decider.plan().unwrap().0, 0);
}

#[test]
fn bytes_count_per_port_and_pools_come_from_the_slots() {
    for (cards, bytes) in [(1, 6.4e6), (2, 3.2e6)] {
        let (mover, _) = mover(cards, &[(0..34).collect()], 64);
        assert!((mover.pull_bytes(0, 3) as f64 - bytes).abs() < 0.05 * bytes, "{cards} cards: {}", mover.pull_bytes(0, 3));
    }
}

/// After any pause at most the staging slots fill at once, and what went ahead of the pace is waited for.
#[test]
fn a_pause_leads_to_no_burst() {
    let mut sim = Sim::new(1, &(0..8).map(|_| (0..34).collect()).collect::<Vec<_>>(), 64);
    let waves = |sim: &Sim| for layer in 0..8 { sim.wave(layer, 40..56); };
    for step in 0..101 { sim.step(step * 20 * MS, 20 * MS, waves); }
    let before = sim.orders().len();
    assert!(sim.decider.plan().unwrap().0 > 50);
    // An hour later.
    let start = 3600 * S;
    for tick in 0..100 { sim.tick(start + tick * MS); sim.decider.wait(); }
    let orders: Vec<u64> = sim.orders()[before..].iter().map(|order| order.0).collect();
    let within = |ms: u64| orders.iter().filter(|&&at| at < start + ms * MS).count();
    // 5.3 ms per expert. The first tick makes a plan.
    assert!(within(3) <= 4 && within(100) <= 19 + 4, "{orders:?}");
    assert!(within(100) >= 10, "{orders:?}");
}

/// The ticks of a step as the engines make them (traces of #1690 and #1711): one at the boundary, one right after it, with
/// some families a third, and then the step. A slot comes free in the tick after the one that started its repack, which is
/// the short one. The swaps for it have to start there, for all the time until the next boundary.
#[test]
fn slots_that_come_free_right_after_a_boundary_are_filled_there() {
    // Ticks and length of a step in us; swaps per step that the pace of 1.2 GB/s allows, at 6.4 MB each, and the four slots.
    for (name, ticks, length) in [("Ling-3.3", &[0, 400][..], 36_000), ("NemoChonk", &[0, 150, 1_650], 22_000), ("NemoChonk, 1 request", &[0, 150, 1_650], 13_500)] {
        let mut sim = Sim::new(1, &(0..16).map(|_| (0..34).collect()).collect::<Vec<_>>(), 64);
        let want = (length as f64 * 1e-6 * PACE / 6.4e6).min(4.0);
        let (steps, mut after, mut started) = (3_000_000 / length, 0, [0; 3]);
        for step in 0..steps {
            let boundary = step * length * 1000;
            for layer in 0..16 { sim.wave(layer, 34..64); }
            for (tick, at) in ticks.iter().enumerate() {
                let count = sim.tick(boundary + at * 1000);
                sim.decider.wait();
                // From the second step with swaps on.
                if sim.decider.plan().unwrap().0 > 20 && !sim.orders().is_empty() { started[tick] += count; after += usize::from(tick == 0); }
            }
        }
        let per_step = started.iter().sum::<usize>() as f64 / after as f64;
        println!("{name}: {per_step:.2} swaps per step of {want:.2}, by tick {started:?} in {after} steps");
        assert!(after > 20 && per_step > 0.9 * want, "{name}: {per_step:.2} swaps per step, possible are {want:.2}");
        assert!(per_step < 1.1 * want, "{name}: {per_step:.2} swaps per step are faster than the pace");
    }
}

// ---- The planner's thread.

fn with_planner(plan: impl Fn(&WaveRouteObserver, Job) -> Planned + Send + 'static) -> Sim {
    let mut sim = Sim::small();
    sim.decider = Decider::with_planner(&sim.mover, Arc::clone(&sim.observer), plan).unwrap();
    sim
}

#[test]
fn a_planner_that_fails_leaves_the_map_as_it_is() {
    let mut sim = with_planner(|_, _| panic!("planted: the planner fails"));
    busy(&sim, 100, &[40]);
    sim.tick(0);
    sim.tick(2 * S);
    let begun = std::time::Instant::now();
    while !matches!(sim.decider.rules, Rules::Lost) {
        assert!(begun.elapsed().as_secs() < 20);
        sim.tick(2 * S + 1);
    }
    for second in 3..30 { assert_eq!(sim.tick(second * S), 0); }
    assert_eq!((sim.resident(0).len(), sim.decider.plan(), sim.orders().len()), (32, None, 0));
}

#[test]
fn a_planner_that_hangs_stops_neither_the_steps_nor_the_end() {
    let (release, held) = channel::<()>();
    let held = std::sync::Mutex::new(held);
    let mut sim = with_planner(move |observer, job| {
        let _ = held.lock().unwrap().recv();
        plan(observer, job)
    });
    busy(&sim, 100, &[40]);
    sim.tick(0);
    let begun = std::time::Instant::now();
    for second in 2..30 { assert_eq!(sim.tick(second * S), 0); }
    assert!(matches!(sim.decider.rules, Rules::Away(_, true)), "reported once");
    drop(std::mem::replace(&mut sim.decider, Decider::new(&sim.mover, Arc::clone(&sim.observer)).unwrap()));
    assert!(begun.elapsed().as_secs() < 5, "nobody waited for it");
    drop(release);
}

#[test]
fn a_late_plan_is_still_used() {
    let (release, held) = channel::<()>();
    let held = std::sync::Mutex::new(held);
    let mut sim = with_planner(move |observer, job| {
        let _ = held.lock().unwrap().recv();
        plan(observer, job)
    });
    busy(&sim, 100, &[40]);
    sim.tick(0);
    for second in 2..15 { sim.tick(second * S); }
    release.send(()).unwrap();
    sim.decider.wait();
    assert_eq!(sim.tick(15 * S), 0, "too old to act on: the next plan is due");
    release.send(()).unwrap();
    sim.decider.wait();
    assert_eq!(sim.tick(15 * S + 1), 1);
}

/// A swap that ends while the rules are with the planner is no longer under way afterwards: its expert can leave again.
#[test]
fn a_swap_that_ends_during_a_plan_is_not_forgotten() {
    let (release, held) = channel::<()>();
    let held = std::sync::Mutex::new(held);
    let mut sim = with_planner(move |observer, job| {
        let _ = held.lock().unwrap().recv();
        plan(observer, job)
    });
    let plan_now = |sim: &mut Sim, now: u64| {
        assert_eq!(sim.tick(now), 0);
        release.send(()).unwrap();
        sim.decider.wait();
    };
    busy(&sim, 200, &[40]);
    sim.tick(0);
    plan_now(&mut sim, 2 * S);
    sim.mover.pull_client().unwrap().stuck.borrow_mut().insert((0, 40));
    assert_eq!(sim.tick(2 * S + 1), 1);
    // The next plan is under way when the transfer ends and the map changes.
    assert_eq!(sim.tick(4 * S), 0);
    sim.mover.pull_client().unwrap().stuck.borrow_mut().clear();
    for ms in 1..6 { sim.tick(4 * S + ms * MS); }
    assert!(matches!(sim.decider.rules, Rules::Away(..)) && sim.resident(0).contains(&40));
    release.send(()).unwrap();
    sim.decider.wait();
    // Another topic: everyone is used but 40.
    for wave in 0..1500 { sim.wave(0, [41].into_iter().chain((1..32).filter(|e| e % 2 == wave % 2))); }
    plan_now(&mut sim, 6 * S);
    for ms in 1..12 { sim.tick(6 * S + ms * MS); }
    assert!(sim.resident(0).contains(&41) && !sim.resident(0).contains(&40), "{:?}", sim.resident(0));
}

/// While the exchange worker counts, no expert is told more waves than its layer, and no wave is lost or read twice. What a
/// torn wave costs is counted in `route_observer`; here it depends on the scheduler.
#[test]
fn use_read_while_waves_are_counted_stays_consistent() {
    const WAVES: u64 = 200_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![0, 1], 64).unwrap());
    let counting = Arc::clone(&observer);
    let worker = std::thread::spawn(move || {
        let route = |expert_id| ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 };
        for wave in 0..WAVES { counting.record_masked_wave(1, 2, &[route(3), route(4 + wave as u32 % 2)], &[0]); }
    });
    let (mut waves, mut uses, mut reads) = (0, [0; 3], 0);
    let mut read = |observer: &WaveRouteObserver| observer.drain(|layer, of_layer, counts| {
        assert_eq!(layer, 1);
        assert!(counts.iter().all(|&(_, count)| count <= of_layer));
        reads += 1;
        waves += of_layer;
        counts.iter().for_each(|&(expert, count)| uses[expert - 3] += count);
    });
    while !worker.is_finished() { read(&observer); }
    read(&observer);
    assert_eq!(waves, WAVES);
    println!("{reads} reads, {} of {WAVES} waves of the busiest expert lost", WAVES - uses[0]);
    assert!(uses[0] <= WAVES && uses[1] + uses[2] <= WAVES);
}

/// Host time per step, as [`Sim::step`] ticks, for Ling 3.3: 68 layers of 512 experts, 16 rows.
#[test]
#[ignore = "dev-tier: prints the host time of planning; run with --release --nocapture"]
fn host_time_of_the_engine_and_of_the_planner() {
    const LAYERS: usize = 68;
    let residents: Vec<Vec<usize>> = (0..LAYERS).map(|_| (0..206).collect()).collect();
    let mut sim = Sim::new(1, &residents, EXPERTS);
    let planned = Arc::new(std::sync::Mutex::new(Vec::new()));
    let times = Arc::clone(&planned);
    sim.decider = Decider::with_planner(&sim.mover, Arc::clone(&sim.observer), move |observer, job| {
        let planned = plan(observer, job);
        times.lock().unwrap().push(planned.us);
        planned
    }).unwrap();
    let mut rng = Rng(3);
    let (mut engine, mut longest) = (0.0, 0f64);
    const STEPS: u64 = 1500;
    for step in 0..STEPS {
        // Another topic every 10 s, so that swaps are always waiting.
        let shift = step / 250 * 100;
        for layer in 0..LAYERS {
            let used = (0..160).map(|_| { let u = rng.unit(); ((u * u * 511.0) as usize + shift as usize) % 512 }).collect::<BTreeSet<_>>();
            sim.wave(layer, used);
        }
        for tick in 0..3 {
            let now = step * 40 * MS + tick * 13 * MS;
            sim.clock.set(now);
            sim.mover.tick(now, |_| Ok(true)).unwrap();
            let begun = std::time::Instant::now();
            sim.decider.step(now, &mut sim.mover).unwrap();
            let us = begun.elapsed().as_secs_f64() * 1e6;
            (engine, longest) = (engine + us / STEPS as f64, longest.max(us));
            sim.decider.wait();
        }
    }
    let planned = planned.lock().unwrap();
    println!("bench: {LAYERS} layers of 512, 16 rows: engine thread {engine:.1} us per step of 3 ticks (longest tick {longest:.0}), swaps {}; planner {:.0} us per plan (longest {:.0}), every 2 s",
        sim.orders().len(), planned.iter().sum::<f64>() / planned.len() as f64, planned.iter().copied().fold(0.0, f64::max));
}
