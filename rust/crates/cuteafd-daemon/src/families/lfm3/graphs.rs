//! One attached rank-local bank per RTX. Host page uploads and peer exchanges stay outside captures.
use super::rank::Rank;
use crate::shared::{
    decode_graph::{
        self,
        census::{Launch, LaunchCoverage},
        device::{self, Basis, Cycle, EventCycles, Preference, Site},
        sites::{self, Scope},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::{ensure, Result};
use cuteafd_loader::placement::graph_reserve::{Resolved, GRAPH_CHUNK};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    rc::Rc,
};

const SITE: &str = "lfm3.target";
pub(super) const SITES: &sites::Table = &[(
    SITE,
    Scope::Local,
    "graphs.rs:340 rank-local site; engine.rs:560 TP1 whole decode step, :760 TP2 head and :950/:980 TP2 operator/FFN run rank-local while peer exchanges stay outside",
)];

fn spans() -> bool {
    sites::spans(SITES, SITE, false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    DecodeStep,
    Operator(usize),
    Ffn(usize),
    Head,
}

/// Rank-local graph key. Full attention binds the table stride scalar;
/// decode/verify uses fixed `DECODE_SPLITS` and bucketed row counts instead
/// of per-row split run schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub part: Part,
    pub rows: usize,
    pub table_stride: usize,
    pub prev_ffn: bool,
}

impl Key {
    /// TP1 whole decode step: every layer, the last FFN's finish, the
    /// vocabulary head and its BF16-to-F32 widen. No head graph shares it.
    pub(super) fn decode_step(rows: usize, table_stride: usize) -> Self {
        Self { part: Part::DecodeStep, rows, table_stride, prev_ffn: false }
    }
    /// TP2 operator. Only full attention reads the page table, so other
    /// layers key stride zero and share graphs across strides.
    pub(super) fn operator(
        layer: usize,
        rows: usize,
        table_stride: usize,
        full: bool,
        prev_ffn: bool,
    ) -> Self {
        Self {
            part: Part::Operator(layer),
            rows,
            table_stride: if full { table_stride } else { 0 },
            prev_ffn,
        }
    }
    pub(super) fn ffn(layer: usize, rows: usize) -> Self {
        Self { part: Part::Ffn(layer), rows, table_stride: 0, prev_ffn: false }
    }
    pub(super) fn head(rows: usize, prev_ffn: bool) -> Self {
        Self { part: Part::Head, rows, table_stride: 0, prev_ffn }
    }
}

/// Keys one rank runs for a graphed decode step of `rows` padded rows at
/// `table_stride` (`Engine::verify_and_head_with`). `full[layer]` marks
/// full-attention layers; `world` is the rank count.
pub(super) fn decode_step_keys(full: &[bool], world: usize, rows: usize, table_stride: usize) -> Vec<Key> {
    if world == 1 {
        return vec![Key::decode_step(rows, table_stride)];
    }
    let mut keys: Vec<_> = full
        .iter()
        .enumerate()
        .flat_map(|(layer, &full)| {
            [
                Key::operator(layer, rows, table_stride, full, layer > 0),
                Key::ffn(layer, rows),
            ]
        })
        .collect();
    keys.push(Key::head(rows, true));
    keys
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
    layers: usize,
    capacity: usize,
    head_rows: usize,
}

impl Limits {
    fn validate(self, key: Key) -> Result<()> {
        ensure!(key.rows > 0, "LFM3 graph rows must be positive");
        match key.part {
            Part::DecodeStep => ensure!(
                key.rows <= self.capacity && key.rows <= self.head_rows && !key.prev_ffn,
                "LFM3 decode step graph exceeds the target or head capacity"
            ),
            Part::Operator(layer) | Part::Ffn(layer) => {
                ensure!(
                    layer < self.layers && key.rows <= self.capacity,
                    "LFM3 layer graph geometry out of range"
                );
            }
            Part::Head => ensure!(
                key.rows <= self.head_rows && key.table_stride == 0,
                "LFM3 head graph geometry out of range"
            ),
        }
        Ok(())
    }
}

/// First-touch eager gate shared across ranks within one `Graphs` bank set.
/// Once any rank executes an untouched key eagerly, no rank captures a new key
/// until the shared submission drains and its EventCycles boundary clears it.
#[derive(Clone, Default)]
pub(crate) struct FirstTouchGate(Rc<Cell<bool>>);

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
            cuteafd_loader::serving_capacity::lfm3_graphs::policy(ranks, index, decode_graphs)
        })
        .collect::<std::result::Result<_, _>>()?)
}

pub struct Graphs<'a> {
    banks: Vec<RefCell<GraphBank<Key, GraphOwner<'a, ()>>>>,
    streams: Vec<Rc<Stream<'a>>>,
    touched: Vec<RefCell<HashSet<Key>>>,
    eager: Vec<RefCell<HashSet<Key>>>,
    first_touch: FirstTouchGate,
    warming: Warming,
    cycle: Cell<Cycle>,
    cycles: RefCell<EventCycles<'a>>,
    limits: Limits,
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
        let limits = Limits {
            layers: ranks[0].weights.blocks.len(),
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
                    spans_devices: spans(),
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
            banks,
            streams,
            touched,
            eager,
            first_touch: FirstTouchGate::default(),
            warming: Warming::default(),
            cycle: Cell::new(Cycle::Other),
            cycles: RefCell::new(EventCycles::new(lib, &event_streams)?),
            limits,
        }))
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
                    visit(r.stream.device.id, "lfm3.target", spans(), &mut *b.borrow_mut())?;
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

    pub(crate) fn run(
        &self,
        rank: usize,
        stream: &Stream<'a>,
        key: Key,
        prewarm: bool,
        coverage: (&LaunchCoverage, &'static str, &'static str),
        body: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let (cov, mode, segment) = coverage;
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
        decode_graph::fatal_drain(drain_all, "LFM3 decode graph owner teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_rank_local_and_respects_prewarm_off() {
        decode_graph::sites::testing::assert_classified("lfm3", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(
            SITES, SITE, false
        ));
    }

    #[test]
    fn graph_key_and_geometry_validate_cleanly_without_run_schedules() -> Result<()> {
        assert!(capture_cycle(Cycle::Decode));
        for cycle in [Cycle::Verify, Cycle::Other, Cycle::Prefill, Cycle::Wave] {
            assert!(!capture_cycle(cycle));
        }
        let limits = Limits {
            layers: 24,
            capacity: 4096,
            head_rows: 64,
        };
        let keys = [
            Key::decode_step(4, 64),
            Key::decode_step(4, 128),
            Key {
                part: Part::Operator(0),
                rows: 16,
                table_stride: 0,
                prev_ffn: false,
            },
            Key {
                part: Part::Operator(1),
                rows: 16,
                table_stride: 0,
                prev_ffn: true,
            },
            Key {
                part: Part::Ffn(1),
                rows: 16,
                table_stride: 0,
                prev_ffn: false,
            },
            Key {
                part: Part::Head,
                rows: 16,
                table_stride: 0,
                prev_ffn: true,
            },
        ];
        for key in keys {
            limits.validate(key)?;
        }
        assert_eq!(HashSet::<Key>::from_iter(keys).len(), keys.len());
        assert!(limits
            .validate(Key {
                part: Part::Operator(24),
                rows: 1,
                table_stride: 0,
                prev_ffn: true,
            })
            .is_err());
        // A whole decode step also widens its head: it never exceeds the head rows.
        assert!(limits.validate(Key::decode_step(64, 0)).is_ok());
        assert!(limits.validate(Key::decode_step(65, 64)).is_err());
        assert!(limits.validate(Key::decode_step(0, 0)).is_err());
        assert!(limits
            .validate(Key { prev_ffn: true, ..Key::decode_step(4, 64) })
            .is_err());
        assert!(limits
            .validate(Key {
                part: Part::Head,
                rows: 16,
                table_stride: 64,
                prev_ffn: true,
            })
            .is_err());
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
        let prewarm = &engine[engine.find("pub fn prewarm_graphs").unwrap()..];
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
