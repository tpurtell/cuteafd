//! One attached bank per RTX. TP1 replays a rank-local whole decode step;
//! TP2 replays one whole-step executable per rank as a pair whose captured
//! peer pushes and waits join the two ranks on device. Host page uploads stay
//! outside every capture.
use super::rank::Rank;
use crate::shared::{
    decode_graph::{
        self,
        census::{Launch, LaunchCoverage},
        device::{self, Basis, BankLaunches, Cycle, EventCycles, Preference, Site},
        sites::{self, Scope},
        CaptureTicket, GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::{bail, ensure, Result};
use cuteafd_loader_lfm3::families::lfm3::REDUCE_SLOTS;
use cuteafd_loader_placement::{placement::graph_reserve::Resolved, placement::graph_reserve::GRAPH_CHUNK};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    rc::Rc,
};

const SITE: &str = "lfm3.target";
pub(super) const SITES: &sites::Table = &[(
    SITE,
    Scope::Declared,
    "engine.rs: verify_and_head_with keeps TP1 rank-local; TP2 run_phases records reduce_join and the direct head gather_send in each rank's whole step",
)];

/// TP2 graphs capture peer pushes and waits: the rank count is the dependency.
pub(super) fn spans(ranks: usize) -> bool {
    sites::spans(SITES, SITE, ranks == 2)
}

/// One whole decode step of `rows` padded rows at `table_stride`. TP2 binds
/// the step's starting reduce slot: its 49 baked reductions alternate from
/// it and its head publishes into that gathered plane. TP1 has one slot, 0.
/// Decode/verify uses fixed `DECODE_SPLITS` and bucketed row counts, so the
/// rows and stride fix every other launch scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub rows: usize,
    pub table_stride: usize,
    pub start_slot: usize,
}

impl Key {
    pub(super) fn decode_step(rows: usize, table_stride: usize, start_slot: usize) -> Self {
        Self { rows, table_stride, start_slot }
    }
}

/// Keys one rank runs for a graphed decode step of `rows` padded rows at
/// `table_stride` (`Engine::verify_and_head_with`): one per starting parity.
pub(super) fn decode_step_keys(world: usize, rows: usize, table_stride: usize) -> Vec<Key> {
    (0..start_slots(world))
        .map(|slot| Key::decode_step(rows, table_stride, slot))
        .collect()
}

fn start_slots(world: usize) -> usize {
    if world == 2 {
        REDUCE_SLOTS
    } else {
        1
    }
}

/// Startup prewarm issues one cycle per geometry back to back. The shared
/// controller refuses a new capture batch until the previous one is measured,
/// so every prewarm cycle drains and polls (as dense Qwen does while warming).
#[derive(Default)]
struct Warming(Cell<bool>);

impl Warming {
    fn scope<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        self.0.set(true);
        let result = body();
        self.0.set(false);
        result
    }
    fn active(&self) -> bool {
        self.0.get()
    }
}

/// A completed cycle drains every rank and polls the controller after a
/// first-touch eager launch, for a census boundary, and on every prewarm cycle.
fn drains_at_boundary(first_touch: bool, census: bool, warming: bool) -> bool {
    first_touch || census || warming
}

#[derive(Clone, Copy)]
struct Limits {
    world: usize,
    capacity: usize,
    head_rows: usize,
}

impl Limits {
    /// A whole step also widens its head: it never exceeds the head rows.
    fn validate(self, key: Key) -> Result<()> {
        ensure!(
            key.rows > 0
                && key.rows <= self.capacity
                && key.rows <= self.head_rows
                && key.start_slot < start_slots(self.world),
            "LFM3 decode step graph exceeds the target or head capacity"
        );
        Ok(())
    }
}

/// How a TP2 step ran: both ranks replayed (or captured and launched) their
/// executables, or the caller runs both ranks eagerly together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pair {
    Launched,
    Eager,
}

/// One rank's recorded, instantiated and never launched executable.
pub(super) struct Captured<E> {
    pub exec: E,
    pub nodes: u64,
    pub width: usize,
    pub spans: bool,
}

/// A rank's capture: `Err` is a failed recording body (the step fails);
/// `Ok(Err)` a capture, instantiation or topology refusal (the pair runs eager).
pub(super) type Capture<E> = Result<std::result::Result<Captured<E>, anyhow::Error>>;

/// The paired TP2 transaction, generic over the executable so CPU tests can
/// drive it. A pair replays only when both ranks hold the key. A miss runs
/// eager unless `capture` (startup prewarm only: spanning executables are
/// sealed at readiness and never captured, donated or evicted at runtime).
/// Capture takes both tickets, records and instantiates both ranks without
/// launching either, then commits both; any one-rank failure destroys the
/// unlaunched executables, removes a committed peer through
/// `cache_remove_drained`, refuses the key for the engine's life and runs
/// eager. Only a complete pair launches, rank 0 then rank 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn pair_step<E>(
    banks: [&RefCell<GraphBank<Key, E>>; 2],
    refused: &RefCell<HashSet<Key>>,
    key: Key,
    capture: bool,
    mut record: impl FnMut(usize, &mut CaptureTicket) -> Capture<E>,
    mut commit: impl FnMut(usize, &mut GraphBank<Key, E>, Captured<E>, CaptureTicket) -> bool,
    mut launch: impl FnMut(usize, &E, Option<&BankLaunches>) -> Result<()>,
) -> Result<Pair> {
    let resident = banks.map(|bank| bank.borrow().contains(&key));
    let captured = match resident {
        [true, true] => false,
        [false, false] => {
            if !capture || refused.borrow().contains(&key) {
                return Ok(Pair::Eager);
            }
            if !capture_pair(banks, key, &mut record, &mut commit)? {
                refused.borrow_mut().insert(key);
                return Ok(Pair::Eager);
            }
            true
        }
        _ => bail!("LFM3 TP2 decode graph {key:?} is resident on one rank only"),
    };
    for (rank, bank) in banks.iter().enumerate() {
        let mut bank = bank.borrow_mut();
        // A replay counts a hit; the first launch of a fresh capture does not.
        ensure!(
            captured || bank.cached_launch(&key).is_some(),
            "LFM3 TP2 decode graph {key:?} left rank {rank}"
        );
        let bank = &*bank;
        let Some(exec) = bank.get(&key) else { bail!("LFM3 TP2 decode graph {key:?} left rank {rank}") };
        launch(rank, exec, bank.launch_tally())?;
    }
    Ok(Pair::Launched)
}

fn capture_pair<E>(
    banks: [&RefCell<GraphBank<Key, E>>; 2],
    key: Key,
    record: &mut impl FnMut(usize, &mut CaptureTicket) -> Capture<E>,
    commit: &mut impl FnMut(usize, &mut GraphBank<Key, E>, Captured<E>, CaptureTicket) -> bool,
) -> Result<bool> {
    // Dropping an unsettled ticket cancels its reservation.
    let Some(first) = banks[0].borrow_mut().cache_ticket(&key, false, None) else { return Ok(false) };
    let Some(second) = banks[1].borrow_mut().cache_ticket(&key, false, None) else { return Ok(false) };
    let mut tickets = [Some(first), Some(second)];
    let mut captured = Vec::with_capacity(2);
    for rank in 0..2 {
        let mut ticket = tickets[rank].take().expect("pair ticket");
        match record(rank, &mut ticket) {
            Ok(Ok(exec)) => captured.push((exec, ticket)),
            Ok(Err(error)) => {
                banks[rank].borrow_mut().cache_ticket_failed(ticket, &error);
                tracing::warn!(rank, ?key, %error, "LFM3 TP2 graph pair capture refused; the shape runs eager");
                return Ok(false);
            }
            Err(error) => {
                banks[rank].borrow_mut().cache_ticket_failed(ticket, &error);
                return Err(error);
            }
        }
    }
    let mut retained = [false; 2];
    for (rank, (exec, ticket)) in captured.into_iter().enumerate() {
        retained[rank] = commit(rank, &mut banks[rank].borrow_mut(), exec, ticket);
        if !retained[rank] {
            break;
        }
    }
    if retained != [true, true] {
        // Neither executable has launched: no queued work can reference them.
        for bank in banks {
            bank.borrow_mut().cache_remove_drained(|k| *k == key);
        }
        tracing::warn!(?key, "LFM3 TP2 graph pair commit failed; the shape runs eager");
        return Ok(false);
    }
    Ok(true)
}

/// First-touch eager gate shared across ranks within one `Graphs` bank set.
/// Once any rank executes an untouched key eagerly, no rank captures a new key
/// until the shared submission drains and its EventCycles boundary clears it.
#[derive(Clone, Default)]
pub struct FirstTouchGate(Rc<Cell<bool>>);

impl FirstTouchGate {
    fn mark(&self) {
        self.0.set(true);
    }
    fn pending(&self) -> bool {
        self.0.get()
    }
    fn observed(&self) {
        self.0.set(false);
    }
}

/// LFM3 has no drafter (`Drafts::None`): decode is its only graphed cycle.
fn capture_cycle(cycle: Cycle) -> bool {
    matches!(cycle, Cycle::Decode)
}

pub(super) fn reserve(ranks: usize, decode_graphs: bool) -> Result<Vec<Resolved>> {
    Ok((0..ranks)
        .map(|index| {
            cuteafd_loader_lfm3::serving_capacity::lfm3_graphs::policy(ranks, index, decode_graphs)
        })
        .collect::<std::result::Result<_, _>>()?)
}

pub struct GraphsResources<'a> {
    banks: Vec<RefCell<GraphBank<Key, GraphOwner<'a, ()>>>>,
    /// TP2: every executable captures peer operations and spans both ranks.
    spanning: bool,
    /// TP2 keys whose pair capture failed: they run eager, never recaptured.
    refused: RefCell<HashSet<Key>>,
    streams: Vec<Rc<Stream<'a>>>,
    touched: Vec<RefCell<HashSet<Key>>>,
    eager: Vec<RefCell<HashSet<Key>>>,
    first_touch: FirstTouchGate,
    warming: Warming,
    cycle: Cell<Cycle>,
    cycles: RefCell<EventCycles<'a>>,
    limits: Limits,
}

pub struct Graphs<'a> {
    resources: std::mem::ManuallyDrop<GraphsResources<'a>>,
}

impl<'a> std::ops::Deref for Graphs<'a> {
    type Target = GraphsResources<'a>;
    fn deref(&self) -> &Self::Target {
        &self.resources
    }
}

impl<'a> Graphs<'a> {
    pub fn new(ranks: &[Rank<'a>], policy: &[Resolved]) -> Result<Option<Self>> {
        ensure!(
            ranks.len() == policy.len() && !ranks.is_empty(),
            "LFM3 graph policy/rank mismatch"
        );
        if policy.iter().all(|p| p.bytes == 0) {
            return Ok(None);
        }
        let lib = ranks[0].stream.device.library;
        let spanning = spans(ranks.len());
        let limits = Limits {
            world: ranks.len(),
            capacity: ranks[0].work.capacity,
            head_rows: ranks[0].work.head_rows,
        };
        let mut banks = Vec::with_capacity(ranks.len());
        let mut streams = Vec::with_capacity(ranks.len());
        let mut event_streams = Vec::with_capacity(ranks.len());
        let mut touched = Vec::with_capacity(ranks.len());
        let mut eager = Vec::with_capacity(ranks.len());
        for (r, p) in ranks.iter().zip(policy) {
            let gpu = r.stream.device.id;
            let mut bank = GraphBank::with_family("lfm3");
            bank.attach_device(
                lib,
                gpu,
                p.bytes,
                Site {
                    name: "lfm3.target",
                    cycle: Cycle::Other,
                    preference: Preference::Adaptive,
                    // The first ticket needs one native heap chunk. Subsequent tickets use observed class growth.
                    bootstrap: GRAPH_CHUNK,
                    basis: Basis::Bytes,
                    spans_devices: spanning,
                },
            )?;
            device::set_reserve_policy(gpu, *p)?;
            bank.cache_lane_owner(0);
            banks.push(RefCell::new(bank));
            streams.push(Rc::clone(&r.stream));
            event_streams.push((gpu, r.stream.raw));
            touched.push(RefCell::new(HashSet::new()));
            eager.push(RefCell::new(HashSet::new()));
        }
        Ok(Some(Self {
            resources: std::mem::ManuallyDrop::new(GraphsResources {
                banks,
                spanning,
                refused: RefCell::new(HashSet::new()),
                streams,
                touched,
                eager,
                first_touch: FirstTouchGate::default(),
                warming: Warming::default(),
                cycle: Cell::new(Cycle::Other),
                cycles: RefCell::new(EventCycles::new(lib, &event_streams)?),
                limits,
            }),
        }))
    }

    /// Whether this layout's executables span both ranks (TP2).
    pub(super) fn spanning(&self) -> bool {
        self.spanning
    }

    /// Run startup prewarm with a drain and poll at every cycle boundary.
    pub(super) fn warm<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        self.warming.scope(body)
    }

    pub fn cycle<T>(
        &self,
        ranks: &[Rank<'_>],
        cycle: Cycle,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.cycle.set(cycle);
        for b in &self.banks {
            b.borrow_mut().cache_cycle(cycle);
        }
        let mut events = self.cycles.borrow_mut();
        // SAFETY: every executable borrows persistent rank arenas. The event pool observes all issuer streams.
        unsafe {
            events.begin_persistent(|visit| {
                for (r, b) in ranks.iter().zip(&self.banks) {
                    visit(r.stream.device.id, "lfm3.target", self.spanning, &mut *b.borrow_mut())?;
                }
                Ok(())
            })?;
        }
        let outcome = body();
        self.cycle.set(Cycle::Other);
        for b in &self.banks {
            b.borrow_mut().cache_cycle(Cycle::Other);
        }
        match outcome {
            Ok(value) => {
                let first_touch = self.first_touch.pending();
                let census = decode_graph::census::enabled()
                    && self.banks.iter().any(|b| b.borrow().cache_needs_boundary());
                for b in &self.banks {
                    b.borrow_mut().cache_tick();
                }
                // SAFETY: all rank submissions for this step have returned.
                unsafe {
                    events.complete()?;
                }
                if drains_at_boundary(first_touch, census, self.warming.active()) {
                    let started = std::time::Instant::now();
                    for r in ranks {
                        r.stream.drain()?;
                    }
                    events.record_drain(started.elapsed());
                    events.poll()?;
                    self.first_touch.observed();
                    if census {
                        for snapshot in device::snapshots() {
                            tracing::info!(
                                device = snapshot.device,
                                charged = snapshot.charged,
                                completed = snapshot.epochs.completed[0],
                                pending = snapshot.pending_capture,
                                soft_margin = snapshot.soft.margin,
                                "LFM3 graph census completed boundary"
                            );
                        }
                    }
                } else {
                    events.poll()?;
                }
                Ok(value)
            }
            Err(e) => {
                events.abandon();
                Err(e)
            }
        }
    }

    pub fn run(
        &self,
        rank: usize,
        stream: &Stream<'a>,
        key: Key,
        prewarm: bool,
        coverage: (&LaunchCoverage, &'static str, &'static str),
        body: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let (cov, mode, segment) = coverage;
        ensure!(!self.spanning, "LFM3 TP2 steps replay only as a pair");
        if !capture_cycle(self.cycle.get()) {
            cov.record(mode, segment, rank, 0, key.rows, Launch::Eager, "cycle");
            return body();
        }
        self.limits.validate(key)?;
        if self.eager[rank].borrow().contains(&key) {
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "small_or_spanning",
            );
            return body();
        }
        if prewarm {
            self.touched[rank].borrow_mut().insert(key);
        } else if self.touched[rank].borrow_mut().insert(key) {
            self.first_touch.mark();
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "first_touch",
            );
            return body();
        }
        let mut bank = self.banks[rank].borrow_mut();
        let lib = stream.device.library;
        let _device = stream.device.enter()?;
        if let Some(raw) = bank.cached_launch(&key).map(|e| e.raw) {
            cov.record(mode, segment, rank, 0, key.rows, Launch::Replay, "replay");
            // SAFETY: key binds every host-dependent launch scalar. The bank and operand arenas survive queued work.
            return unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) };
        }
        if !prewarm && self.first_touch.pending() {
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "first_touch_pending",
            );
            return body();
        }
        let Some(mut ticket) = bank.cache_ticket(&key, false, None) else {
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "budget_or_deferred",
            );
            return body();
        };
        // SAFETY: the scheduler owns the rank stream exclusively. No upload, peer operation or host-state change is recorded.
        if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, &ticket) } {
            bank.cache_ticket_failed(ticket, &error);
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "capture_begin_failed",
            );
            return body();
        }
        let captured = body();
        // SAFETY: always ends capture on the originating stream, including launch failure.
        let ended = unsafe { decode_graph::end_capture(lib, stream.raw, &mut ticket) };
        if let Err(error) = captured {
            bank.cache_ticket_failed(ticket, ended.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = ended {
                // SAFETY: failed recording never launched or transferred this executable.
                unsafe {
                    lib.cuda_graph_exec_destroy(raw)?;
                }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match ended {
            Ok(record) => record,
            Err(error) => {
                bank.cache_ticket_failed(ticket, &error);
                cov.record(
                    mode,
                    segment,
                    rank,
                    0,
                    key.rows,
                    Launch::Eager,
                    "capture_end_failed",
                );
                return body();
            }
        };
        // SAFETY: engine teardown drains the rank streams before retiring the banks or their borrowed operands.
        let owner = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
        if nodes < 2 || spans || inspection.is_some() {
            self.eager[rank].borrow_mut().insert(key);
            drop(owner);
            drop(ticket);
            cov.record(
                mode,
                segment,
                rank,
                0,
                key.rows,
                Launch::Eager,
                "small_or_spanning",
            );
            return body();
        }
        bank.census_capture_device_key(SITE, stream.device.id, &key, raw);
        bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
        cov.record(
            mode,
            segment,
            rank,
            0,
            key.rows,
            Launch::CaptureLaunch,
            "capture",
        );
        // SAFETY: the committed executable is retained by the bank and borrows live rank backing.
        unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) }
    }

    /// Replay one TP2 whole step as a pair (`pair_step`). `body(rank)`
    /// records only that rank's step: no upload, synchronization, allocation
    /// or host-state change. `Pair::Eager` leaves the step to the caller.
    pub(super) fn run_pair(
        &self,
        ranks: &[Rank<'a>],
        key: Key,
        prewarm: bool,
        coverage: (&LaunchCoverage, &'static str, &'static str),
        body: impl Fn(usize) -> Result<()>,
    ) -> Result<Pair> {
        let (cov, mode, segment) = coverage;
        ensure!(self.spanning && ranks.len() == 2, "LFM3 graph pairs need both TP2 ranks");
        let eager = |reason: &'static str| -> Result<Pair> {
            for rank in 0..2 {
                cov.record(mode, segment, rank, 0, key.rows, Launch::Eager, reason);
            }
            Ok(Pair::Eager)
        };
        if !capture_cycle(self.cycle.get()) {
            return eager("cycle");
        }
        if cuteafd_loader_placement::serving_capacity::peer_graph_host_hooks() {
            return eager("peer_host_hooks");
        }
        self.limits.validate(key)?;
        let lib = ranks[0].stream.device.library;
        let capture = prewarm && self.warming.active();
        let mut replayed = true;
        let pair = pair_step(
            [&self.banks[0], &self.banks[1]],
            &self.refused,
            key,
            capture,
            |rank, ticket| {
                replayed = false;
                let stream = &ranks[rank].stream;
                let _device = stream.device.enter()?;
                // SAFETY: the scheduler owns this rank stream; the body records
                // only launches and peer operations on persistent rank storage.
                if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, ticket) } {
                    return Ok(Err(error));
                }
                let recorded = body(rank);
                // SAFETY: always ends capture on the originating stream.
                let ended = unsafe { decode_graph::end_capture(lib, stream.raw, ticket) };
                if let Err(error) = recorded {
                    if let Ok((raw, ..)) = ended {
                        // SAFETY: a failed recording never launched this executable.
                        unsafe { lib.cuda_graph_exec_destroy(raw)? };
                    }
                    return Err(error);
                }
                let (raw, nodes, width, spans, inspection) = match ended {
                    Ok(record) => record,
                    Err(error) => return Ok(Err(error)),
                };
                // SAFETY: engine teardown drains both rank streams before retiring the banks or their operands.
                let exec = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
                if nodes < 2 || inspection.is_some() {
                    return Ok(Err(anyhow::anyhow!(
                        "LFM3 TP2 step on rank {rank} recorded {nodes} nodes ({inspection:?})"
                    )));
                }
                Ok(Ok(Captured { exec, nodes: nodes as u64, width, spans }))
            },
            |rank, bank, captured, ticket| {
                bank.census_capture_device_key(SITE, ranks[rank].stream.device.id, &key, captured.exec.raw);
                bank.cache_commit(key, captured.exec, ticket, captured.nodes, captured.width, captured.spans)
            },
            |rank, exec, tally| {
                let stream = &ranks[rank].stream;
                let _device = stream.device.enter()?;
                // SAFETY: the bank retains this executable; it borrows persistent rank and peer storage.
                unsafe { decode_graph::launch(lib, exec.raw, stream.raw, tally) }
            },
        )?;
        let (launch, reason) = match (pair, replayed) {
            (Pair::Launched, true) => (Launch::Replay, "replay"),
            (Pair::Launched, false) => (Launch::CaptureLaunch, "capture"),
            (Pair::Eager, _) => (Launch::Eager, if capture { "capture_refused" } else { "sealed_miss" }),
        };
        for rank in 0..2 {
            cov.record(mode, segment, rank, 0, key.rows, launch, reason);
        }
        Ok(pair)
    }
}

impl Drop for Graphs<'_> {
    fn drop(&mut self) {
        let drain_all = (|| -> Result<()> {
            for (stream, bank) in self.streams.iter().zip(&self.banks) {
                stream.drain()?;
                bank.borrow_mut().cache_clear_drained();
            }
            Ok(())
        })();
        // SAFETY: called once in Drop with no further access to `self.resources`;
        // on failed drain under FaultEngine, graph banks and streams stay quarantined.
        unsafe {
            decode_graph::drop_or_quarantine(
                &mut self.resources,
                drain_all,
                "LFM3 decode graph owner teardown",
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_spans_only_tp2_and_respects_prewarm_off() {
        decode_graph::sites::testing::assert_classified("lfm3", SITES);
        // TP1: rank-local, lazy under `off`. TP2: spanning pairs always prewarm.
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, SITE, false));
        assert!(decode_graph::sites::testing::assert_off_transitions(SITES, SITE, true));
        assert!(!spans(1) && spans(2));
    }

    #[test]
    fn graph_key_and_geometry_validate_cleanly_without_run_schedules() -> Result<()> {
        assert!(capture_cycle(Cycle::Decode));
        for cycle in [Cycle::Verify, Cycle::Other, Cycle::Prefill, Cycle::Wave] {
            assert!(!capture_cycle(cycle));
        }
        let tp1 = Limits { world: 1, capacity: 4096, head_rows: 64 };
        let tp2 = Limits { world: 2, ..tp1 };
        assert_eq!(decode_step_keys(1, 4, 64), [Key::decode_step(4, 64, 0)]);
        assert_eq!(
            decode_step_keys(2, 4, 64),
            [Key::decode_step(4, 64, 0), Key::decode_step(4, 64, 1)]
        );
        let keys = [
            Key::decode_step(4, 64, 0),
            Key::decode_step(4, 128, 0),
            Key::decode_step(4, 64, 1),
            Key::decode_step(16, 0, 0),
            Key::decode_step(64, 0, 1),
        ];
        for key in keys {
            tp2.validate(key)?;
        }
        assert_eq!(HashSet::<Key>::from_iter(keys).len(), keys.len());
        // TP1 has one starting slot; a whole step also widens its head rows.
        tp1.validate(Key::decode_step(64, 0, 0))?;
        assert!(tp1.validate(Key::decode_step(4, 64, 1)).is_err());
        assert!(tp2.validate(Key::decode_step(4, 64, 2)).is_err());
        assert!(tp2.validate(Key::decode_step(65, 64, 0)).is_err());
        assert!(tp2.validate(Key::decode_step(0, 0, 0)).is_err());
        assert!(Limits { capacity: 8, ..tp2 }.validate(Key::decode_step(16, 0, 0)).is_err());
        Ok(())
    }

    /// CPU stand-in for a rank's executable: counts its destruction.
    struct Exec(Rc<Cell<usize>>);

    impl Drop for Exec {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        None,
        /// Capture, instantiation or topology refusal on this rank.
        Capture(usize),
        /// The device cache does not retain this rank's commit.
        Commit(usize),
        /// This rank's recording body fails.
        Body(usize),
    }

    struct Pairs {
        banks: [RefCell<GraphBank<Key, Exec>>; 2],
        refused: RefCell<HashSet<Key>>,
        log: RefCell<Vec<String>>,
        /// The live-rows scope each recording and launch ran under.
        scoped: RefCell<Vec<(String, Option<usize>)>>,
        made: Cell<usize>,
        dropped: Rc<Cell<usize>>,
    }

    impl Pairs {
        fn new() -> Result<Self> {
            static NEXT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-35_800_000);
            let bank = || -> Result<_> {
                let device = NEXT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                let mut bank = GraphBank::with_family("lfm3");
                bank.attach_device_for_test(device, 1 << 20, Site {
                    name: SITE,
                    cycle: Cycle::Decode,
                    preference: Preference::Adaptive,
                    bootstrap: 10,
                    basis: Basis::Bytes,
                    spans_devices: spans(2),
                })?;
                Ok(RefCell::new(bank))
            };
            Ok(Self {
                banks: [bank()?, bank()?],
                refused: RefCell::default(),
                log: RefCell::default(),
                scoped: RefCell::default(),
                made: Cell::new(0),
                dropped: Rc::default(),
            })
        }

        fn step(&self, key: Key, capture: bool, fault: Fault) -> Result<Pair> {
            let log = |entry: String| {
                let live = crate::families::lfm3::live_rows::live_count();
                self.scoped.borrow_mut().push((entry.clone(), live));
                self.log.borrow_mut().push(entry);
            };
            pair_step(
                [&self.banks[0], &self.banks[1]],
                &self.refused,
                key,
                capture,
                |rank, _| {
                    log(format!("record{rank}"));
                    match fault {
                        Fault::Body(bad) if bad == rank => anyhow::bail!("injected body failure"),
                        Fault::Capture(bad) if bad == rank => Ok(Err(anyhow::anyhow!("injected capture failure"))),
                        _ => {
                            self.made.set(self.made.get() + 1);
                            let exec = Exec(Rc::clone(&self.dropped));
                            Ok(Ok(Captured { exec, nodes: 64, width: 1, spans: true }))
                        }
                    }
                },
                |rank, bank, captured, ticket| {
                    log(format!("commit{rank}"));
                    let retained = bank.cache_commit(key, captured.exec, ticket, captured.nodes, captured.width, captured.spans);
                    retained && fault != Fault::Commit(rank)
                },
                |rank, _, _| {
                    log(format!("launch{rank}"));
                    Ok(())
                },
            )
        }

        fn resident(&self, key: Key) -> [bool; 2] {
            [0, 1].map(|rank| self.banks[rank].borrow().contains(&key))
        }

        fn take_log(&self) -> Vec<String> {
            self.scoped.borrow_mut().clear();
            std::mem::take(&mut *self.log.borrow_mut())
        }

        fn take_scoped(&self) -> Vec<(String, Option<usize>)> {
            self.log.borrow_mut().clear();
            std::mem::take(&mut *self.scoped.borrow_mut())
        }
    }

    /// Both ranks capture before either launches; a complete pair replays
    /// at runtime, and a sealed miss never captures.
    #[test]
    fn graph_pair_captures_both_ranks_before_launch_and_replays_together() -> Result<()> {
        let pairs = Pairs::new()?;
        let key = Key::decode_step(4, 64, 0);
        assert_eq!(pairs.step(key, true, Fault::None)?, Pair::Launched);
        assert_eq!(pairs.take_log(), ["record0", "record1", "commit0", "commit1", "launch0", "launch1"]);
        assert_eq!(pairs.resident(key), [true, true]);
        assert_eq!(pairs.step(key, false, Fault::None)?, Pair::Launched);
        assert_eq!(pairs.take_log(), ["launch0", "launch1"]);
        // The other starting parity is its own pair; after readiness it runs eager.
        let other = Key::decode_step(4, 64, 1);
        assert_eq!(pairs.step(other, false, Fault::None)?, Pair::Eager);
        assert!(pairs.take_log().is_empty());
        assert_eq!(pairs.resident(other), [false, false]);
        assert_eq!(pairs.dropped.get(), 0);
        Ok(())
    }

    /// Master binding: a one-rank startup capture or commit failure leaves
    /// neither rank holding the key (a committed peer is removed through
    /// `cache_remove_drained`), destroys every unlaunched executable, launches
    /// neither rank, and the key never recaptures.
    #[test]
    fn one_rank_capture_or_commit_failure_rolls_back_the_pair_and_launches_neither() -> Result<()> {
        for fault in [Fault::Capture(0), Fault::Capture(1), Fault::Commit(0), Fault::Commit(1)] {
            let pairs = Pairs::new()?;
            let key = Key::decode_step(16, 128, 1);
            assert_eq!(pairs.step(key, true, fault)?, Pair::Eager, "{fault:?}");
            let log = pairs.take_log();
            assert!(log.iter().all(|entry| !entry.starts_with("launch")), "{fault:?}: {log:?}");
            let expected: &[&str] = match fault {
                Fault::Capture(0) => &["record0"],
                Fault::Capture(_) => &["record0", "record1"],
                Fault::Commit(0) => &["record0", "record1", "commit0"],
                _ => &["record0", "record1", "commit0", "commit1"],
            };
            assert_eq!(log, expected, "{fault:?}");
            assert_eq!(pairs.resident(key), [false, false], "{fault:?}");
            for bank in &pairs.banks {
                let bank = bank.borrow();
                assert_eq!(bank.len(), 0, "{fault:?}: an entry outlived the rollback");
                let snapshot = bank.device_snapshot_for_test().expect("attached");
                assert_eq!(snapshot.pending_capture, 0, "{fault:?}: a ticket stayed open");
            }
            assert_eq!(pairs.dropped.get(), pairs.made.get(), "{fault:?}: an executable survived");
            // No steady-state recapture: the refused key stays eager, even at startup.
            for capture in [true, false] {
                assert_eq!(pairs.step(key, capture, Fault::None)?, Pair::Eager);
            }
            assert!(pairs.take_log().is_empty(), "{fault:?}: the refused key recaptured");
            // An unrelated key still captures as a complete pair.
            let next = Key::decode_step(16, 128, 0);
            assert_eq!(pairs.step(next, true, Fault::None)?, Pair::Launched);
            assert_eq!(pairs.resident(next), [true, true]);
        }
        Ok(())
    }

    /// #322 live rows ON with #358 TP2 pairs. A whole step keys by its
    /// zero-waste bucket, never by its live count: every live count of a
    /// bucket replays the one pair both ranks captured for it, and both ranks
    /// record and launch under the live scope the engine sets before either
    /// branch. A one-rank capture or commit failure of a bucket still rolls
    /// the pair back, launches neither rank and never recaptures.
    #[test]
    fn live_rows_pairs_replay_per_bucket_under_one_scope_and_roll_back() -> Result<()> {
        use crate::families::lfm3::live_rows::{self, step_rows};
        let both = |step: &str, live: usize| {
            [0, 1].map(|rank| (format!("{step}{rank}"), Some(live))).to_vec()
        };
        let launched = |live| both("launch", live);
        let pairs = Pairs::new()?;
        // Startup prewarm runs each bucket at its full width (live == bucket).
        for bucket in [4, 8] {
            let _live = live_rows::scope(Some(bucket));
            let key = Key::decode_step(bucket, 64, 0);
            assert_eq!(pairs.step(key, true, Fault::None)?, Pair::Launched);
            let mut expected = both("record", bucket);
            expected.extend(both("commit", bucket));
            expected.extend(launched(bucket));
            assert_eq!(pairs.take_scoped(), expected);
        }
        // Serving: live 2..=8 pads to the 4 and 8 rungs and replays those pairs.
        for live in 2..=8 {
            let bucket = step_rows(live, 64, true);
            assert!(bucket == 4 || bucket == 8, "live={live}");
            let _live = live_rows::scope(Some(live));
            assert_eq!(pairs.step(Key::decode_step(bucket, 64, 0), false, Fault::None)?, Pair::Launched);
            assert_eq!(pairs.take_scoped(), launched(live), "live={live}: both ranks replay bucket {bucket}");
        }
        for bank in &pairs.banks {
            assert_eq!(bank.borrow().len(), 2, "one pair per bucket, never per live count");
        }
        // The committed pairs' captures await measurement; a rollback adds no open ticket.
        let pending = || pairs.banks.each_ref().map(|bank| {
            bank.borrow().device_snapshot_for_test().expect("attached").pending_capture
        });
        let before = pending();
        // A one-rank failure on the 16 rung (live 9..=16), either rank.
        for (fault, slot) in [(Fault::Capture(1), 0), (Fault::Commit(0), 1)] {
            let key = Key::decode_step(16, 64, slot);
            {
                let _live = live_rows::scope(Some(16));
                assert_eq!(pairs.step(key, true, fault)?, Pair::Eager, "{fault:?}");
                let scoped = pairs.take_scoped();
                assert!(!scoped.is_empty() && scoped.iter().all(|(_, live)| *live == Some(16)), "{fault:?}");
                assert!(scoped.iter().all(|(entry, _)| !entry.starts_with("launch")), "{fault:?}: {scoped:?}");
            }
            assert_eq!(pairs.resident(key), [false, false], "{fault:?}");
            for live in 9..=16 {
                assert_eq!(step_rows(live, 64, true), 16);
                let _live = live_rows::scope(Some(live));
                for capture in [true, false] {
                    assert_eq!(pairs.step(key, capture, Fault::None)?, Pair::Eager, "{fault:?} live={live}");
                }
                assert!(pairs.take_log().is_empty(), "{fault:?}: the refused bucket recaptured at live={live}");
            }
        }
        assert_eq!(pairs.dropped.get(), pairs.made.get() - 4, "only the 4 and 8 pairs survive");
        for bank in &pairs.banks {
            assert_eq!(bank.borrow().len(), 2);
        }
        assert_eq!(pending(), before, "a rolled-back pair left a capture ticket open");
        // Unaffected buckets still replay; the scope ends with the step.
        {
            let _live = live_rows::scope(Some(3));
            assert_eq!(pairs.step(Key::decode_step(4, 64, 0), false, Fault::None)?, Pair::Launched);
            assert_eq!(pairs.take_scoped(), launched(3));
        }
        assert_eq!(live_rows::live_count(), None);

        Ok(())
    }

    #[test]
    fn decode_step_scopes_before_split_and_widens_after_tp1_replay() {
        let (_, step) = include_str!("engine.rs").split_once("fn verify_and_head_with(").unwrap();
        let (step, _) = step.split_once("fn run_phases(").unwrap();
        let pos = |name| step.find(name).unwrap_or_else(|| panic!("missing {name}"));
        let split = pos("self.exchange.as_ref()");
        let header = pos("DecodeStepHeader::new(");
        let scope = pos("live_rows::upload_then_scope(");
        let upload = pos(".upload_header(");
        assert!(header < scope && scope < upload && upload < split);
        for call in ["DecodeStepHeader::new(", "live_rows::upload_then_scope(", ".upload_header("] {
            assert_eq!(step.matches(call).count(), 1, "{call}");
        }
        assert!(!step.contains("live_rows::scope("));

        let tp1 = pos("bank.run(");
        let widen = pos(".live_widen(");
        let tp1_end = pos("return Ok(out)");
        let tp2 = pos("bank.run_pair(");
        assert!(split < tp1 && tp1 < widen && widen < tp1_end && tp1_end < tp2);
        assert_eq!(step.matches(".live_widen(").count(), 1);
        assert!(!step[tp1_end..].contains("self.widen("));
    }

    /// A failed recording body fails the step (terminal submission) without
    /// retaining or launching anything; a half-resident key fails closed.
    #[test]
    fn graph_pair_body_failure_and_half_residency_fail_closed() -> Result<()> {
        for bad in 0..2 {
            let pairs = Pairs::new()?;
            let key = Key::decode_step(1, 0, 0);
            let error = pairs.step(key, true, Fault::Body(bad)).unwrap_err();
            assert!(error.to_string().contains("injected body failure"));
            assert!(pairs.take_log().iter().all(|entry| !entry.starts_with("launch")));
            assert_eq!(pairs.resident(key), [false, false]);
            assert_eq!(pairs.dropped.get(), pairs.made.get());
        }
        let pairs = Pairs::new()?;
        let key = Key::decode_step(4, 64, 0);
        let ticket = pairs.banks[1].borrow_mut().cache_ticket(&key, false, None).expect("ticket");
        let exec = Exec(Rc::clone(&pairs.dropped));
        assert!(pairs.banks[1].borrow_mut().cache_commit(key, exec, ticket, 64, 1, true));
        let error = pairs.step(key, true, Fault::None).unwrap_err();
        assert!(error.to_string().contains("resident on one rank only"));
        assert!(pairs.take_log().is_empty());
        Ok(())
    }

    #[test]
    fn warming_drains_and_polls_every_prewarm_cycle() -> Result<()> {
        // Serving drains only after a first touch or for a census boundary.
        assert!(!drains_at_boundary(false, false, false));
        assert!(drains_at_boundary(true, false, false));
        assert!(drains_at_boundary(false, true, false));
        // Prewarm marks keys touched without a first touch: warming alone drains.
        assert!(drains_at_boundary(false, false, true));

        let warming = Warming::default();
        assert!(!warming.active());
        let seen = warming.scope(|| Ok(warming.active()))?;
        assert!(seen && !warming.active());
        assert!(warming.scope(|| -> Result<()> { anyhow::bail!("capture failed") }).is_err());
        assert!(!warming.active(), "a failed prewarm leaves serving undrained");

        // The cycle boundary consults the flag, and prewarm captures run inside it.
        let graphs = include_str!("graphs.rs");
        let graphs = &graphs[..graphs.find("#[cfg(test)]").unwrap()];
        assert!(graphs.contains("if drains_at_boundary(first_touch, census, self.warming.active()) {"));
        let engine = include_str!("engine.rs");
        let prewarm = &engine[engine.find("pub(super) fn prewarm_with_verify_limit").unwrap()..];
        let prewarm = &prewarm[..prewarm.find("\n    }\n").unwrap()];
        let warm = prewarm.find("graphs.warm(||").expect("prewarm runs inside Graphs::warm");
        let captures = prewarm.matches("Some(Cycle::Decode)").count();
        assert_eq!(captures, 1);
        assert!(prewarm.find("Some(Cycle::Decode)").unwrap() > warm);
        Ok(())
    }

    #[test]
    fn first_touch_gate_and_reserve_policy_behave_deterministically() {
        let gate = FirstTouchGate::default();
        let mirror = gate.clone();
        assert!(!mirror.pending());
        gate.mark();
        assert!(mirror.pending());
        gate.observed();
        assert!(!mirror.pending());

        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for ranks in [1, 2] {
                let off = reserve(ranks, false).unwrap();
                assert_eq!(off.len(), ranks);
                assert!(off.iter().all(|p| p.bytes == 0));
                let on = reserve(ranks, true).unwrap();
                assert_eq!(on.len(), ranks);
                assert!(on.iter().all(|p| p.bytes > 0));
            }
        });
    }
}
