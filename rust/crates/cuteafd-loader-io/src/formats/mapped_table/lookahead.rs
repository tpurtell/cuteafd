//! Token-table look-ahead: as soon as a prefill's prompt is known, read its rows
//! into each table's bounded row cache ahead of the gathers.
//!
//! A family supplies the tables (one per consuming layer, in layer order) and,
//! per request, a [`RowSource`] that turns prompt token ranges into each table's
//! rows (V4.1 Engram n-gram hashes over a forked history, Qwen PLE n-gram ids).
//! One planner thread reads pieces aligned to the request's prefill units in the
//! units' deadline order. Units run in pipeline order (each one layer behind the
//! previous, a new one starting when the oldest commits), so with depth `d` the
//! deadlines are table 0 of the `d` units in flight, then table 1 of the oldest,
//! and so on: table `k + 1` of unit `u` is read once table `k` has landed through
//! unit `u + d - 1` (whoever read it). The look-ahead never runs past two full
//! prefills ([`window_units`]) beyond the committed unit or past what the caches
//! admit. Across requests it follows admission order, which is execution order.
//! Reads go through each table's mapped-table reader (copy first, then the
//! residency split and the shared read reactor) and never block for a reactor
//! buffer: the planner polls. A piece reserves its rows one reactor batch at a
//! time, only as it submits that batch's read, so it never holds rows nobody is
//! reading: a demand gather that starts on a unit reads the unreserved rest of
//! it itself and joins only reads actually in flight. Pieces stay pinned until
//! commits pass them. Whoever reserves a row first reads it, so the look-ahead,
//! the gathers and decode share one fetch.
use super::row_cache::{Lookup, Pins, RowCache, RowClass};
use super::{ReadPriority, TableStats};
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

/// Units the look-ahead runs past the request's committed unit: two full
/// prefills of `depth` units. Row-cache prefill shares are sized from the same
/// function (plus the unit in flight), so the two cannot drift.
pub const fn window_units(depth: usize) -> usize { 2 * depth }

/// Fewest tokens per piece.
const MIN_PIECE_TOKENS: usize = 64;

/// Tokens per piece: the most whose rows still fit one reactor buffer in every
/// table (so each read streams at full-buffer efficiency), in 64-token steps
/// and never fewer than [`MIN_PIECE_TOKENS`]; and at most a quarter of the
/// smallest prefill share, so two pieces always fit beside what is pinned.
fn piece_tokens(tables: &[Arc<dyn LookaheadTable>]) -> usize {
    let row_bytes = tables.iter().map(|table| table.rows_per_token() * table.cache().width()).max().unwrap_or(1).max(1);
    let share = tables.iter().map(|table| table.cache().share(RowClass::Prefill) / (4 * table.rows_per_token().max(1)))
        .min().unwrap_or(usize::MAX);
    #[cfg(test)]
    if let Some(tokens) = bench_override("LOOKAHEAD_BENCH_PIECE") { return tokens; }
    // One reactor batch per table and piece: rows of a piece are reserved and
    // read in one submission (never sliced before the cache is consulted).
    let batch = tables.iter().map(|table| super::uring::MAX_BATCH / table.rows_per_token().max(1)).min().unwrap_or(usize::MAX);
    (super::reactor::BUFFER_BYTES / row_bytes / 64 * 64).min(share / 64 * 64).min(batch / 64 * 64).max(MIN_PIECE_TOKENS)
}

/// Placement microbenches only: a profile parameter from the environment.
#[cfg(test)]
fn bench_override(name: &str) -> Option<usize> { std::env::var(name).ok().and_then(|v| v.parse().ok()) }

/// Prefill table reads in flight (the placement microbench sweeps this target).
fn prefill_target() -> usize {
    #[cfg(test)]
    if let Some(reads) = bench_override("LOOKAHEAD_BENCH_INFLIGHT") { return reads.max(1); }
    PREFILL_INFLIGHT
}
const PREFILL_INFLIGHT: usize = 3;
const MAX_BUFFERS_PER_READ: usize = 2;

/// One decode piece per lane can read all tables at once. Each table read uses
/// at most two reactor buffers (one per plane); prefill uses the remaining
/// look-ahead credits. The planner alone cannot exhaust the pool, and its reads
/// never wait for a buffer another reader owns.
fn prefill_limit(tables: usize, decode_lanes: usize, target: usize) -> Result<usize> {
    let max_reads = super::reactor::LOOKAHEAD_BUFFER_BUDGET / MAX_BUFFERS_PER_READ;
    let decode_reads = tables.saturating_mul(decode_lanes);
    anyhow::ensure!(decode_lanes > 0 && decode_reads < max_reads,
        "token-table look-ahead exceeds the reactor buffer budget: {decode_lanes} decode lanes, {tables} tables");
    Ok(target.min(max_reads - decode_reads))
}

/// One table the look-ahead fills: its row cache and a reader.
pub trait LookaheadTable: Send + Sync + 'static {
    fn cache(&self) -> &Arc<RowCache>;
    /// Start reading `rows` (distinct) into private buffers or directly into their
    /// reserved `RowCache` `slots` (holding `pins.hold_for_dma(slots)` for direct DMA
    /// landings, RFC #425 R2 §4c), holding at most one reactor buffer per plane and
    /// never waiting for one (the planner polls).
    fn start_read(&self, rows: &[u64], slots: &[u32], pins: &mut Pins, priority: ReadPriority) -> Result<Box<dyn RowLanding>>;
    /// Like [`Self::start_read`], except when `allow_remote_fallback` is `false`
    /// (a running-call batch that must not contend with demand gathers on FUSE),
    /// backend selection returns `Ok(None)` instead of falling through to a
    /// [`Placement::Remote`] mapped file if Spark went inactive concurrently.
    fn start_read_checked(
        &self,
        rows: &[u64],
        slots: &[u32],
        pins: &mut Pins,
        priority: ReadPriority,
        allow_remote_fallback: bool,
    ) -> Result<Option<Box<dyn RowLanding>>> {
        if !allow_remote_fallback && self.placement() == super::placement::Placement::Remote {
            return Ok(None);
        }
        self.start_read(rows, slots, pins, priority).map(Some)
    }
    /// Where look-ahead rows are counted.
    fn stats(&self) -> &TableStats;
    /// Rows a prompt token reads from this table (an upper bound).
    fn rows_per_token(&self) -> usize;
    /// Where the table's rows are read from ([`super::placement`]): only FUSE
    /// [`Placement::Remote`] tables bypass the running call (`Placement::Spark`
    /// runs full look-ahead, RFC #425 R2 §4c).
    fn placement(&self) -> super::placement::Placement;
    /// Validate a completed row (given its physical `row_id` and either `[weight, scale]` slices
    /// for local reads or `[packed_row, &[]]` for direct-to-cache Spark DMA landings) BEFORE
    /// publishing it into [`RowCache`]. Returning an error leaves the slot unpublished
    /// (`State::Failed` on drop) so corrupt rows can never enter `RowCache`.
    fn validate_before_publish(&self, _row_id: u64, _parts: [&[u8]; 2]) -> Result<()> {
        Ok(())
    }
}

/// A read in flight.
pub trait RowLanding: Send {
    /// Land whatever has completed without waiting; true once every row is here
    /// (and, for direct DMA landings, once every `DmaHold` has been released).
    fn poll(&mut self) -> Result<bool>;
    /// Row `index` as the cache stores it (one or two parts). Only called when
    /// [`Self::landed_in_cache`] is `false`.
    fn row(&self, index: usize) -> [&[u8]; 2];
    /// True when rows were landed directly into their reserved `RowCache` slots
    /// (`base + slot * width`), so `publish` flips slot states via
    /// [`Pins::publish_landed`] without copying (RFC #425 R2 §4c).
    fn landed_in_cache(&self) -> bool { false }
}

/// A request's prompt as table rows. `rows` is called once per piece, in order,
/// for consecutive token ranges from 0; it returns each table's rows.
pub trait RowSource: Send + 'static {
    fn tokens(&self) -> usize;
    fn rows(&mut self, tokens: Range<usize>) -> Result<Vec<Vec<u64>>>;
}

/// The prefill units a request's prompt runs in: absolute end positions, in
/// order, the pipeline depth (units in flight at once) and the index of each
/// call's first unit (the units one prefill call runs; empty: every `depth` units).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitPlan { pub ends: Vec<u64>, pub depth: usize, pub calls: Vec<usize> }
impl UnitPlan {
    /// Calls of `depth` units each.
    pub fn new(ends: Vec<u64>, depth: usize) -> Self { Self { ends, depth, calls: Vec::new() } }
    /// The first unit of the call after the one holding unit `unit`.
    fn next_call(&self, unit: usize) -> usize {
        if self.calls.is_empty() { return (unit / self.depth.max(1) + 1) * self.depth.max(1); }
        self.calls.iter().copied().find(|&first| first > unit).unwrap_or(self.ends.len())
    }
}

enum Command {
    Start { id: u64, tag: u64, start: u64, source: Box<dyn RowSource>, units: UnitPlan,
        committed: Arc<AtomicU64>, reserved: Arc<AtomicU64>, running: Arc<std::sync::atomic::AtomicBool> },
    /// A decode round's rows per table: read into the decode shares now,
    /// published and left evictable for the verify gather.
    Decode { lane: usize, rows: Vec<Vec<u64>> },
    Wake,
    Cancel(u64),
    Stop,
}

/// A request's look-ahead. Publish commits with [`Self::commit`]; dropping it
/// stops the look-ahead and releases its rows.
pub struct LookaheadHandle {
    id: u64,
    end: u64,
    /// The request's prefill has started: a remote table's running call is
    /// left to its demand gathers from here on.
    running: Arc<std::sync::atomic::AtomicBool>,
    committed: Arc<AtomicU64>,
    reserved: Arc<AtomicU64>,
    send: mpsc::Sender<Command>,
}

impl LookaheadHandle {
    /// Absolute position through which the look-ahead has reserved the last
    /// table's rows (`u64::MAX` once it stopped): a family that admits its
    /// last-table gathers early does so only behind it, so both readers follow
    /// one deadline order.
    pub fn last_table_gate(&self) -> Arc<AtomicU64> { Arc::clone(&self.reserved) }
    /// The request's prefill is starting (its demand gathers own its running call).
    pub fn running(&self) {
        if !self.running.swap(true, Ordering::AcqRel) { let _ = self.send.send(Command::Wake); }
    }
    /// The request committed through `position`; false once that is the prompt's end.
    pub fn commit(&self, position: u64) -> bool {
        self.committed.fetch_max(position, Ordering::Release);
        let _ = self.send.send(Command::Wake);
        position < self.end
    }
}

impl Drop for LookaheadHandle {
    fn drop(&mut self) { let _ = self.send.send(Command::Cancel(self.id)); }
}

type Read = (Box<dyn RowLanding>, Vec<u64>, Vec<u32>);

/// A decode round's pins and reads, one per table.
struct DecodePiece { pins: Vec<Option<Pins>>, reads: Vec<Option<Read>> }

/// A lane can replace its pending round, but must drain an active one.
#[derive(Default)]
struct DecodeSlot { active: Option<DecodePiece>, pending: Option<Vec<Vec<u64>>> }

impl DecodeSlot {
    fn busy(&self) -> bool { self.active.is_some() || self.pending.is_some() }

    fn start(&mut self, lane: usize, tables: &[Arc<dyn LookaheadTable>]) -> bool {
        if self.active.is_some() { return false; }
        let Some(rows) = self.pending.take() else { return false; };
        match start_decode(&rows, tables) {
            Ok(piece) => { self.active = piece; self.active.is_some() }
            Err(error) => {
                tracing::warn!(lane, %error, "token-table decode look-ahead read failed; rows load on demand");
                false
            }
        }
    }

    fn poll(&mut self, lane: usize, tables: &[Arc<dyn LookaheadTable>]) -> bool {
        let mut progressed = false;
        if let Some(piece) = &mut self.active {
            for (index, table) in tables.iter().enumerate() {
                if let Some((read, _, _)) = piece.reads[index].as_mut() {
                    match read.poll() {
                        Ok(true) => {
                            let read = piece.reads[index].take().expect("landed");
                            let pins = piece.pins[index].as_mut().expect("pins for decode table");
                            match publish(pins, read, table.as_ref(), true) {
                                Ok(_) => progressed = true,
                                Err(error) => {
                                    tracing::warn!(
                                        lane,
                                        table = index,
                                        %error,
                                        "token-table decode look-ahead row failed pre-publish validation; releasing pins immediately"
                                    );
                                    // Release this table's Pins immediately so any demand gather waiting
                                    // in `Pins::wait` unblocks right away instead of stalling behind
                                    // unrelated tables' in-flight I/O.
                                    piece.pins[index] = None;
                                    progressed = true;
                                }
                            }
                        }
                        Ok(false) => {}
                        Err(error) => {
                            tracing::warn!(lane, %error, "token-table decode look-ahead read failed; rows load on demand");
                            piece.reads[index] = None;
                            piece.pins[index] = None;
                            progressed = true;
                        }
                    }
                }
            }
            if piece.reads.iter().all(Option::is_none) { self.active = None; }
        }
        progressed || (self.active.is_none() && self.pending.is_some())
    }
}

/// One table's share of a prefill piece: its distinct rows not yet reserved
/// (until its deadline turn, `started` is false), the pins of the batches
/// reserved so far and the batch being read.
struct Step { started: bool, queue: VecDeque<u64>, pins: Vec<Pins>, read: Option<Read> }
impl Step {
    /// Every row reserved, read and settled (published here or by another reader).
    fn landed(&self) -> bool { self.started && self.queue.is_empty() && self.read.is_none() && self.pins.iter().all(Pins::settled) }
}

/// One prefill piece: a step per table.
struct PlanPiece {
    end: u64,
    /// Index of the prefill unit this piece lies in.
    unit: usize,
    steps: Vec<Step>,
}
impl PlanPiece {
    fn reading(&self) -> usize { self.steps.iter().filter(|step| step.read.is_some()).count() }
    fn landed(&self, table: usize) -> bool { self.steps[table].landed() }
    /// A started step with rows still to reserve and no read in flight.
    fn next_batch(&self, committed: u64) -> Option<usize> {
        if self.end <= committed { return None; }
        self.steps.iter().position(|step| step.started && step.read.is_none() && !step.queue.is_empty())
    }
}

struct Plan {
    id: u64,
    /// The caller's request id, for the per-request summary.
    tag: u64,
    admitted: std::time::Instant,
    /// Read only from the call after the one running (a remote table).
    remote: bool,
    /// The request's prefill has started ([`LookaheadHandle::running`]).
    running: Arc<std::sync::atomic::AtomicBool>,
    source: Box<dyn RowSource>,
    /// Absolute position of the source's token 0.
    start: u64,
    /// Index of the next token to plan.
    next: usize,
    units: UnitPlan,
    committed: Arc<AtomicU64>,
    reserved: Arc<AtomicU64>,
    /// Planned pieces, oldest first, until commits pass them.
    pieces: VecDeque<PlanPiece>,
    /// Tokens of running calls passed without reading (remote tables).
    skipped_tokens: u64,
    /// Per table: distinct rows planned, already cached, being filled by
    /// another reader, read here, and read before the first commit; rows of
    /// later tables committed before their turn (the gathers read them).
    needed: Vec<u64>,
    cached: Vec<u64>,
    joined: Vec<u64>,
    read: Vec<u64>,
    read_waiting: Vec<u64>,
    skipped: u64,
}

/// True when any table currently reads from a FUSE/remote backing (so the
/// running call belongs to its capped demand path rather than speculative
/// look-ahead). Evaluated dynamically so Spark RemoteArena failover switches
/// FUSE-backed tables to the remote policy immediately.
fn any_remote(tables: &[Arc<dyn LookaheadTable>]) -> bool {
    tables
        .iter()
        .any(|table| table.placement() == super::placement::Placement::Remote)
}

/// The planner thread; dropping it stops the look-ahead and releases every row.
pub struct Lookahead {
    send: mpsc::Sender<Command>,
    ids: AtomicU64,
    decode_lanes: usize,
    decode_hint_tokens: usize,
    /// Shared table handles so [`Self::remote`] re-evaluates effective
    /// [`LookaheadTable::placement`] dynamically across Spark failover.
    tables: Vec<Arc<dyn LookaheadTable>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Lookahead {
    /// `tables` in the order their consumers run within a unit.
    pub fn new(name: &str, tables: Vec<Arc<dyn LookaheadTable>>, decode_lanes: usize) -> Result<Self> {
        anyhow::ensure!(!tables.is_empty(), "a look-ahead needs at least one table");
        let prefill_inflight = prefill_limit(tables.len(), decode_lanes, prefill_target())?;
        // One pending and one active round share the decode cache. Keep a
        // single hint inside one reactor batch for each table.
        let decode_hint_tokens = tables.iter().map(|table|
            batch_rows(table.as_ref()).min(table.cache().share(RowClass::Decode) / 2)
                / table.rows_per_token().max(1)).min().unwrap_or(0);
        let remote = any_remote(&tables);
        tracing::info!(name, remote, decode_lanes, prefill_inflight, placements = ?tables.iter().map(|table| table.placement()).collect::<Vec<_>>(),
            "token-table look-ahead");
        let (send, receive) = mpsc::channel();
        let planner_tables = tables.clone();
        let thread = std::thread::Builder::new().name(format!("{name}-lookahead"))
            .spawn(move || run(planner_tables, receive, decode_lanes, prefill_inflight)).context("starting a token-table look-ahead")?;
        Ok(Self { send, ids: AtomicU64::new(1), decode_lanes, decode_hint_tokens, tables, thread: Some(thread) })
    }
    /// Whether prompts are currently read ahead only from the next call (any
    /// table has effective [`Placement::Remote`]). Re-evaluated dynamically so
    /// Spark failover on a FUSE-backed table flips this immediately.
    pub fn remote(&self) -> bool { any_remote(&self.tables) }
    /// Maximum tokens in one bounded complete round hint.
    pub fn decode_hint_tokens(&self) -> usize { self.decode_hint_tokens }

    /// Read a decode round's rows (per table) into the decode shares as soon as
    /// they are known; the verify gather then finds them landed or in flight.
    /// A newer round's rows replace only its lane's unstarted round. Never blocks.
    pub fn decode(&self, lane: usize, rows: Vec<Vec<u64>>) {
        assert!(lane < self.decode_lanes, "invalid token-table decode lane {lane}");
        let _ = self.send.send(Command::Decode { lane, rows });
    }

    /// Read ahead `source`'s tokens, which start at absolute position `start`.
    /// `units` are the prompt's prefill units (absolute ends) and their depth;
    /// `tag` is the caller's request id for the per-request summary.
    pub fn start(&self, tag: u64, start: u64, source: Box<dyn RowSource>, units: UnitPlan) -> LookaheadHandle {
        let id = self.ids.fetch_add(1, Ordering::Relaxed);
        let committed = Arc::new(AtomicU64::new(start));
        let end = start + source.tokens() as u64;
        let reserved = Arc::new(AtomicU64::new(start));
        let running = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _ = self.send.send(Command::Start { id, tag, start, source, units, committed: Arc::clone(&committed),
            reserved: Arc::clone(&reserved), running: Arc::clone(&running) });
        LookaheadHandle { id, end, running, committed, reserved, send: self.send.clone() }
    }
}

impl Drop for Lookahead {
    fn drop(&mut self) {
        // Handles may outlive the look-ahead: stop explicitly. The planner drains
        // its reads and fails unread rows before it exits.
        let _ = self.send.send(Command::Stop);
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

fn run(tables: Vec<Arc<dyn LookaheadTable>>, receive: mpsc::Receiver<Command>,
    decode_lanes: usize, prefill_inflight: usize) {
    let mut plans: Vec<Plan> = Vec::new();
    let mut decode: Vec<_> = (0..decode_lanes).map(|_| DecodeSlot::default()).collect();
    loop {
        loop {
            match receive.try_recv() {
                Ok(Command::Stop) | Err(mpsc::TryRecvError::Disconnected) => return,
                Ok(command) => apply(&mut plans, &mut decode, command, &tables),
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        let mut progressed = false;
        // Submit all ready lanes before polling any of them. Decode keeps its
        // reactor priority over prefill regardless of which lane posted first.
        for (lane, slot) in decode.iter_mut().enumerate() { progressed |= slot.start(lane, &tables); }
        for (lane, slot) in decode.iter_mut().enumerate() { progressed |= slot.poll(lane, &tables); }
        for plan in &mut plans {
            let committed = plan.committed.load(Ordering::Acquire);
            // Committed pieces release their rows; unread later-table rows are no longer needed.
            while plan.pieces.front().is_some_and(|piece| piece.end <= committed && piece.reading() == 0) {
                let piece = plan.pieces.pop_front().expect("checked front");
                plan.skipped += piece.steps.iter().map(|step| step.queue.len() as u64).sum::<u64>();
            }
            match poll(plan, &tables) {
                Ok(landed) => progressed |= landed,
                Err(error) => { abandon(plan, &error); continue; }
            }
            // Pieces the commit passed while their read was in flight go now.
            while plan.pieces.front().is_some_and(|piece| piece.end <= committed && piece.reading() == 0) {
                let piece = plan.pieces.pop_front().expect("checked front");
                plan.skipped += piece.steps.iter().map(|step| step.queue.len() as u64).sum::<u64>();
            }
            match refresh_remote_policy(plan, &tables) {
                Ok(changed) => progressed |= changed,
                Err(error) => { abandon(plan, &error); continue; }
            }
        }
        let reading = |plans: &[Plan]| plans.iter().flat_map(|plan| &plan.pieces).map(PlanPiece::reading).sum::<usize>();
        // The next batch of a started step goes first (oldest piece of the
        // earliest-admitted request): its deadline is the earliest.
        while reading(&plans) < prefill_inflight {
            let Some((plan, index, table)) = plans.iter_mut().find_map(|plan| {
                let committed = plan.committed.load(Ordering::Acquire);
                plan.pieces.iter().enumerate().find_map(|(index, piece)| piece.next_batch(committed).map(|table| (index, table)))
                    .map(|(index, table)| (plan, index, table))
            }) else { break };
            if let Err(error) = next_batch(plan, index, table, &tables) { abandon(plan, &error); }
            progressed = true;
        }
        // Later-table reads that are due go next: their deadline is earlier
        // than any table-0 piece not yet started. `plans` is in admission order.
        while reading(&plans) < prefill_inflight {
            let Some((plan, index, table)) = plans.iter_mut()
                .find_map(|plan| due(plan, &tables).map(|(index, table)| (plan, index, table))) else { break };
            if let Err(error) = start_table(plan, index, table, &tables) { abandon(plan, &error); }
            progressed = true;
        }
        if reading(&plans) < prefill_inflight {
            // The earliest-admitted request with room in its window goes first.
            if let Some(plan) = plans.iter_mut().filter(|plan| ready_to_plan(plan, &tables)).min_by_key(|plan| plan.id) {
                match start_piece(plan, &tables) {
                    Ok(()) => progressed = true,
                    Err(error) => abandon(plan, &error),
                }
            }
        }
        plans.retain(|plan| plan.next < plan.source.tokens() || !plan.pieces.is_empty());
        if progressed { continue; }
        // Reads in flight, or later-table rows waiting on rows a gather is
        // reading: check again shortly, staying responsive to decode commands.
        let decode_busy = decode.iter().any(DecodeSlot::busy);
        let busy = decode_busy || plans.iter().any(|plan| plan.pieces.iter()
            .any(|piece| piece.steps.iter().any(|step| step.read.is_some() || !step.queue.is_empty() || !step.started)));
        let command = if busy {
            match receive.recv_timeout(std::time::Duration::from_micros(if decode_busy { 50 } else { 200 })) {
                Ok(command) => Some(command),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        } else {
            match receive.recv() { Ok(command) => Some(command), Err(_) => return }
        };
        match command {
            Some(Command::Stop) => return,
            Some(command) => apply(&mut plans, &mut decode, command, &tables),
            None => {}
        }
    }
}

fn apply(plans: &mut Vec<Plan>, decode: &mut [DecodeSlot], command: Command, tables: &[Arc<dyn LookaheadTable>]) {
    match command {
        Command::Start { id, tag, start, source, mut units, committed, reserved, running } => {
            let end = start + source.tokens() as u64;
            // Malformed or short plans degrade to one unit through the prompt's end.
            units.ends.retain(|&e| e > start && e < end);
            units.ends.push(end);
            units.depth = units.depth.max(1);
            units.calls.retain(|&first| first < units.ends.len());
            let remote = any_remote(tables);
            plans.push(Plan { id, tag, admitted: std::time::Instant::now(), source, start, next: 0, units, remote, running,
                committed, reserved, pieces: VecDeque::new(), needed: vec![0; tables.len()], cached: vec![0; tables.len()],
                joined: vec![0; tables.len()], read: vec![0; tables.len()], read_waiting: vec![0; tables.len()], skipped: 0, skipped_tokens: 0 });
        }
        Command::Decode { lane, rows } => {
            let replaced = decode[lane].pending.is_some();
            for (table, rows) in tables.iter().zip(&rows) {
                table.stats().record_decode_hint(rows.len(), replaced);
            }
            decode[lane].pending = Some(rows);
        }
        Command::Wake | Command::Stop => {}
        // Dropping the plan drains its reads, then fails unread rows and unpins.
        Command::Cancel(id) => plans.retain(|plan| plan.id != id),
    }
}

fn abandon(plan: &mut Plan, error: &anyhow::Error) {
    tracing::warn!(%error, "token-table look-ahead stopped for a request; its rows load on demand");
    plan.next = plan.source.tokens();
    plan.pieces.clear();
    plan.reserved.store(u64::MAX, Ordering::Release);
}

fn distinct(mut rows: Vec<u64>) -> Vec<u64> {
    rows.sort_unstable();
    rows.dedup();
    rows
}

impl Plan {
    /// Index of the unit holding absolute position `position`.
    fn unit_of(&self, position: u64) -> usize { self.units.ends.partition_point(|&end| end <= position) }
    /// Exclusive absolute end of the currently running call (or `start` when none).
    fn running_call_end_abs(&self) -> u64 {
        let committed = self.committed.load(Ordering::Acquire).max(self.start);
        let first = self.units.next_call(self.unit_of(committed));
        if first == 0 { self.start } else { self.units.ends[first - 1] }
    }
    fn is_running_call_piece(&self, piece_end: u64) -> bool {
        self.running.load(Ordering::Acquire) && piece_end <= self.running_call_end_abs()
    }
    fn tally(&mut self, table: usize, [needed, cached, joined]: [u64; 3]) {
        self.needed[table] += needed;
        self.cached[table] += cached;
        self.joined[table] += joined;
    }
    fn count(&mut self, table: usize, rows: u64) {
        self.read[table] += rows;
        if self.committed.load(Ordering::Acquire) <= self.start { self.read_waiting[table] += rows; }
    }
}

/// More tokens, inside two full prefills past the committed unit, and cache room
/// for a whole piece in every table (later tables follow).
fn ready_to_plan(plan: &Plan, tables: &[Arc<dyn LookaheadTable>]) -> bool {
    let position = plan.start + plan.next as u64;
    let committed = plan.committed.load(Ordering::Acquire).max(plan.start);
    plan.next < plan.source.tokens()
        && plan.unit_of(position) < plan.unit_of(committed) + window_units(plan.units.depth)
        && tables.iter().all(|table| table.cache().room(RowClass::Prefill) >= 2 * piece_tokens(tables) * table.rows_per_token())
}

/// The oldest piece and later table whose rows are due: the previous table has
/// landed through unit `u + d - 1` (or as far as planning has gone when the
/// window or the caches stop it). Scanning every unstarted `(piece, table)`
/// candidate keeps N-table (>2) pipelines advancing table `k` across all pieces
/// of a unit before table `k + 1` becomes due, while preserving 2-table order.
fn due(plan: &Plan, tables: &[Arc<dyn LookaheadTable>]) -> Option<(usize, usize)> {
    let committed = plan.committed.load(Ordering::Acquire);
    let planned_end = plan.start + plan.next as u64;
    let can_plan = ready_to_plan(plan, tables);
    for (index, piece) in plan.pieces.iter().enumerate() {
        if piece.end <= committed {
            continue;
        }
        let last = (piece.unit + plan.units.depth - 1).min(plan.units.ends.len() - 1);
        let horizon = plan.units.ends[last];
        if planned_end < horizon && can_plan {
            continue;
        }
        for table in 1..piece.steps.len() {
            if piece.steps[table].started {
                continue;
            }
            if plan.pieces.iter().filter(|p| p.unit <= last).all(|p| p.landed(table - 1)) {
                return Some((index, table));
            }
        }
    }
    None
}

/// Rows one look-ahead read reserves and submits: one reactor batch.
fn batch_rows(table: &dyn LookaheadTable) -> usize {
    super::uring::MAX_BATCH.min(super::reactor::BUFFER_BYTES / table.cache().width().max(1)).max(1)
}

/// Reserve rows from the front of `step`'s queue until one reactor batch needs
/// reading (or the queue empties), and start that read. Rows already cached or
/// being filled by another reader are pinned, not read. Returns `Some([taken,
/// already_cached, being_filled_elsewhere])`, or `None` when a running-call
/// batch was deferred because Spark failed over to a remote mapped file before
/// submission (reserved slots are released cleanly by dropping `held`).
fn reserve_batch(
    step: &mut Step,
    table: &dyn LookaheadTable,
    allow_remote_fallback: bool,
) -> Result<Option<[u64; 3]>> {
    // One acquire per batch (its read publishes through these pins): at most a
    // batch of rows, fewer read when some are cached or filled elsewhere.
    let take = batch_rows(table).min(step.queue.len());
    let rows: Vec<u64> = step.queue.drain(..take).collect();
    let (mut held, lookups) = table.cache().acquire(&rows, RowClass::Prefill);
    let (mut ids, mut slots, mut counts) = (Vec::new(), Vec::new(), [rows.len() as u64, 0, 0]);
    for (lookup, &row) in lookups.iter().zip(&rows) {
        match *lookup {
            Lookup::Fill(slot) => { ids.push(row); slots.push(slot); }
            Lookup::Ready(_) => counts[1] += 1,
            Lookup::Wait(_) => counts[2] += 1,
            Lookup::Uncached => {}
        }
    }
    // Look-ahead reads are never due before a demand gather (which reads its
    // first table at PrefillFirst): every table's batches queue at Prefill.
    if !ids.is_empty() {
        let Some(landing) = table.start_read_checked(&ids, &slots, &mut held, ReadPriority::Prefill, allow_remote_fallback)? else {
            // Spark went inactive concurrently on a FUSE table for a running call:
            // drop `held` so reserved Fill slots fail cleanly without submitting a FUSE read.
            drop(held);
            return Ok(None);
        };
        step.read = Some((landing, ids, slots));
    }
    step.pins.push(held);
    Ok(Some(counts))
}

fn refresh_remote_policy(plan: &mut Plan, tables: &[Arc<dyn LookaheadTable>]) -> Result<bool> {
    let remote = any_remote(tables);
    let mut changed = false;
    if remote && !plan.remote {
        tracing::info!(
            request_id = plan.tag,
            "token-table look-ahead switched to remote policy after placement failover"
        );
    }
    plan.remote = remote;
    if remote && plan.running.load(Ordering::Acquire) {
        // A remote table's running call belongs to its demand gathers: drop any
        // unsubmitted batches / unstarted later-table steps on existing pieces of
        // the running call (while letting already in-flight reads settle in poll),
        // advance past its remaining tokens, and open its gate immediately.
        let running_end_abs = plan.running_call_end_abs();
        for piece in &mut plan.pieces {
            if piece.end > running_end_abs {
                break;
            }
            for step in &mut piece.steps {
                if !step.queue.is_empty() {
                    plan.skipped += step.queue.len() as u64;
                    step.queue.clear();
                    changed = true;
                }
                if !step.started {
                    step.started = true;
                    changed = true;
                }
            }
        }
        advance_gate(plan);
        let from = (running_end_abs.saturating_sub(plan.start) as usize).min(plan.source.tokens());
        if plan.next < from {
            plan.source.rows(plan.next..from)?;
            plan.skipped_tokens += (from - plan.next) as u64;
            plan.next = from;
            plan.reserved.fetch_max(plan.start + from as u64, Ordering::Release);
            changed = true;
        }
    }
    Ok(changed)
}

fn start_piece(plan: &mut Plan, tables: &[Arc<dyn LookaheadTable>]) -> Result<()> {
    refresh_remote_policy(plan, tables)?;
    if plan.next >= plan.source.tokens() {
        return Ok(());
    }
    // Pieces never cross a unit boundary.
    let position = plan.start + plan.next as u64;
    let unit = plan.unit_of(position);
    let unit_end = (plan.units.ends[unit] - plan.start) as usize;
    let end = (plan.next + piece_tokens(tables)).min(unit_end).min(plan.source.tokens());
    let rows = plan.source.rows(plan.next..end)?;
    anyhow::ensure!(rows.len() == tables.len(), "row source gave {} tables, the look-ahead has {}", rows.len(), tables.len());
    plan.next = end;
    let steps = rows.into_iter().map(|rows| Step { started: false, queue: distinct(rows).into(), pins: Vec::new(), read: None })
        .collect();
    plan.pieces.push_back(PlanPiece { end: plan.start + end as u64, unit, steps });
    let index = plan.pieces.len() - 1;
    start_table(plan, index, 0, tables)
}

/// Start table `table`'s step of piece `index`: its first batch.
fn start_table(plan: &mut Plan, index: usize, table: usize, tables: &[Arc<dyn LookaheadTable>]) -> Result<()> {
    plan.pieces[index].steps[table].started = true;
    next_batch(plan, index, table, tables)
}

/// Reserve and read the next batch of a started step.
fn next_batch(plan: &mut Plan, index: usize, table: usize, tables: &[Arc<dyn LookaheadTable>]) -> Result<()> {
    let allow_remote_fallback = !plan.is_running_call_piece(plan.pieces[index].end);
    let step = &mut plan.pieces[index].steps[table];
    let Some(counts) = reserve_batch(step, tables[table].as_ref(), allow_remote_fallback)? else {
        // Concurrent failover turned this running-call piece remote at submission:
        // drop remaining unsubmitted running-call rows and open the gate now.
        refresh_remote_policy(plan, tables)?;
        return Ok(());
    };
    // A piece whose last batch needed no read is complete now.
    if step.queue.is_empty() && step.read.is_none() { tables[table].stats().record_lookahead(0, true); }
    plan.tally(table, counts);
    if table + 1 == tables.len() { advance_gate(plan); }
    Ok(())
}

/// The last table's gate: the end of the latest piece through which every
/// piece's last-table rows are reserved (pinned and landed or being read), so
/// a last-table demand gather admitted behind it only finds rows in flight.
fn advance_gate(plan: &mut Plan) {
    let mut through = None;
    for piece in &plan.pieces {
        let step = piece.steps.last().expect("a table");
        if !(step.started && step.queue.is_empty()) { break; }
        through = Some(piece.end);
    }
    if let Some(end) = through { plan.reserved.fetch_max(end, Ordering::Release); }
}

/// Reserve a decode round's rows in the decode shares and start reading the ones
/// nobody holds; None when every row is already cached or in flight.
fn start_decode(rows: &[Vec<u64>], tables: &[Arc<dyn LookaheadTable>]) -> Result<Option<DecodePiece>> {
    let mut piece = DecodePiece { pins: Vec::with_capacity(tables.len()), reads: Vec::with_capacity(tables.len()) };
    for (index, table) in tables.iter().enumerate() {
        let rows = distinct(rows.get(index).cloned().unwrap_or_default());
        let (mut held, lookups) = table.cache().acquire(&rows, RowClass::Decode);
        let (mut ids, mut slots) = (Vec::new(), Vec::new());
        for (lookup, &row) in lookups.iter().zip(&rows) {
            if let Lookup::Fill(slot) = *lookup { ids.push(row); slots.push(slot); }
        }
        let priority = if index == 0 { ReadPriority::DecodeFirst } else { ReadPriority::Decode };
        piece.reads.push(if ids.is_empty() {
            None
        } else {
            Some((table.start_read(&ids, &slots, &mut held, priority)?, ids, slots))
        });
        piece.pins.push(Some(held));
    }
    Ok(piece.reads.iter().any(Option::is_some).then_some(piece))
}

/// Publish every read that has landed, without waiting.
fn poll(plan: &mut Plan, tables: &[Arc<dyn LookaheadTable>]) -> Result<bool> {
    let mut landed = vec![0u64; tables.len()];
    for piece in &mut plan.pieces {
        for (index, table) in tables.iter().enumerate() {
            let step = &mut piece.steps[index];
            if let Some((read, _, _)) = step.read.as_mut() {
                if read.poll()? {
                    let read = step.read.take().expect("landed");
                    let last = step.queue.is_empty();
                    landed[index] += publish(step.pins.last_mut().expect("pins of a read"), read, table.as_ref(), last)?;
                }
            }
        }
    }
    for (index, rows) in landed.iter().enumerate() { plan.count(index, *rows); }
    Ok(landed.iter().any(|&rows| rows > 0))
}

fn publish(pins: &mut Pins, (read, ids, slots): Read, table: &dyn LookaheadTable, piece: bool) -> Result<u64> {
    let rows = if read.landed_in_cache() {
        for (&row_id, &slot) in ids.iter().zip(&slots) {
            table.validate_before_publish(row_id, [pins.row(slot), &[]])?;
        }
        pins.publish_landed(&slots)?
    } else {
        for (i, &row_id) in ids.iter().enumerate() {
            table.validate_before_publish(row_id, read.row(i))?;
        }
        pins.publish_all(slots.iter().enumerate().map(|(i, &slot)| (slot, read.row(i))))?
    };
    table.stats().record_lookahead(rows, piece);
    Ok(rows as u64)
}

impl Drop for Plan {
    fn drop(&mut self) {
        // No more reservations: the gathers read the rest themselves.
        self.reserved.store(u64::MAX, Ordering::Release);
        let unplanned = self.source.tokens() - self.next;
        tracing::info!(request_id = self.tag, prompt_tokens = self.source.tokens(), units = self.units.ends.len(),
            unplanned_tokens = unplanned, needed = ?self.needed, cached = ?self.cached, joined = ?self.joined,
            read = ?self.read, read_waiting = ?self.read_waiting, later_tables_skipped = self.skipped,
            remote = self.remote, running_call_tokens_passed = self.skipped_tokens,
            lifetime_ms = self.admitted.elapsed().as_millis() as u64, "token-table look-ahead request");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Shape { cache: Arc<RowCache>, rows: usize, stats: Arc<TableStats> }
    impl LookaheadTable for Shape {
        fn cache(&self) -> &Arc<RowCache> { &self.cache }
        fn start_read(&self, _: &[u64], _: &[u32], _: &mut Pins, _: ReadPriority) -> Result<Box<dyn RowLanding>> { unreachable!() }
        fn stats(&self) -> &TableStats { &self.stats }
        fn rows_per_token(&self) -> usize { self.rows }
        fn placement(&self) -> super::super::placement::Placement { super::super::placement::Placement::Local }
    }
    fn shape(width: usize, rows: usize, shares: [usize; 2]) -> Arc<dyn LookaheadTable> {
        let stats = Arc::new(TableStats::default());
        Arc::new(Shape { cache: RowCache::new(width, shares, Arc::clone(&stats)).unwrap(), rows, stats })
    }

    #[test]
    fn qwen549_hint_capacity_is_one_decode_window_and_one_reactor_batch() -> Result<()> {
        // Physical Qwen4 and Hy4 row widths; the 256-row Hy4 geometry still
        // submits at most 128 tokens (2048 rows) of advisory look-ahead.
        for width in [100, 128, 160, 320] {
            for decode_rows in [16, 64, 128, 256] {
                let shares = [16, 2 * decode_rows * 16];
                let ahead = Lookahead::new("hint-cap", vec![shape(width, 16, shares)], 1)?;
                assert_eq!(ahead.decode_hint_tokens(), decode_rows.min(128));
            }
        }
        let ahead = Lookahead::new("hint-cap", vec![shape(128, 16, [16, 4096]), shape(100, 16, [16, 2048])], 1)?;
        assert_eq!(ahead.decode_hint_tokens(), 64, "all table shares must fit");
        Ok(())
    }

    /// A fake reactor whose reads land only when explicitly released. It uses
    /// the real planner's command loop and real cache pins without OS timing.
    struct ControlledTable {
        cache: Arc<RowCache>,
        stats: Arc<TableStats>,
        started: mpsc::Sender<(u64, ReadPriority, Arc<std::sync::atomic::AtomicBool>)>,
    }
    struct ControlledRead { byte: u8, ready: Arc<std::sync::atomic::AtomicBool> }
    impl RowLanding for ControlledRead {
        fn poll(&mut self) -> Result<bool> { Ok(self.ready.load(Ordering::Acquire)) }
        fn row(&self, _: usize) -> [&[u8]; 2] { [std::slice::from_ref(&self.byte), &[]] }
    }
    impl LookaheadTable for ControlledTable {
        fn cache(&self) -> &Arc<RowCache> { &self.cache }
        fn start_read(&self, rows: &[u64], _: &[u32], _: &mut Pins, priority: ReadPriority) -> Result<Box<dyn RowLanding>> {
            let &[row] = rows else { panic!("expected one distinct row per test piece") };
            let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
            self.started.send((row, priority, Arc::clone(&ready)))?;
            Ok(Box::new(ControlledRead { byte: row as u8, ready }))
        }
        fn stats(&self) -> &TableStats { &self.stats }
        fn rows_per_token(&self) -> usize { 1 }
        fn placement(&self) -> super::super::placement::Placement { super::super::placement::Placement::Local }
    }

    fn check_decode_slots(lanes: usize) {
        let (started, reads) = mpsc::channel();
        let tables: Vec<_> = (0..2).map(|_| {
            let stats = Arc::new(TableStats::default());
            Arc::new(ControlledTable { cache: RowCache::new(1, [8, 8], Arc::clone(&stats)).unwrap(),
                stats, started: started.clone() }) as Arc<dyn LookaheadTable>
        }).collect();
        let (send, receive) = mpsc::channel();
        let post = |lane, row| send.send(Command::Decode { lane, rows: vec![vec![row], vec![row + 10]] }).unwrap();
        // Both lanes post before start. Lane 0's replacement must not discard
        // lane 1's pending round, even though that command arrived in between.
        post(0, 1);
        if lanes == 2 { post(1, 2); }
        post(0, 3);
        let planner = {
            let tables = tables.clone();
            std::thread::spawn(move || run(tables, receive, lanes, PREFILL_INFLIGHT))
        };
        let check_started = |row, priority| {
            let (actual, actual_priority, release) = reads.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            assert_eq!((actual, actual_priority), (row, priority));
            release
        };
        let anchor = check_started(3, ReadPriority::DecodeFirst);
        let later = check_started(13, ReadPriority::Decode);
        let peer = if lanes == 2 {
            Some((check_started(2, ReadPriority::DecodeFirst), check_started(12, ReadPriority::Decode)))
        } else { None };
        post(0, 4);
        post(0, 5);
        let check_landed = |row: u64| {
            for (table, delta) in tables.iter().zip([0, 10]) {
                let id = row + delta;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    let (pins, lookups) = table.cache().acquire(&[id], RowClass::Decode);
                    match lookups[0] {
                        Lookup::Ready(slot) => { assert_eq!(pins.row(slot)[0], id as u8); break; }
                        Lookup::Wait(_) => {}
                        ref other => panic!("submitted row {id} missing from cache: {other:?}"),
                    }
                    assert!(std::time::Instant::now() < deadline, "row {id} did not land");
                    std::thread::yield_now();
                }
            }
        };
        if let Some((peer_anchor, peer_later)) = peer {
            peer_anchor.store(true, Ordering::Release);
            peer_later.store(true, Ordering::Release);
            check_landed(2); // lane 1 lands while lane 0 is still held in flight
        }
        anchor.store(true, Ordering::Release);
        later.store(true, Ordering::Release);
        check_landed(3); // a queued replacement must not cancel an active read
        check_started(5, ReadPriority::DecodeFirst).store(true, Ordering::Release);
        check_started(15, ReadPriority::Decode).store(true, Ordering::Release);
        check_landed(5);
        send.send(Command::Stop).unwrap();
        planner.join().unwrap();
        assert!(reads.try_recv().is_err());
    }

    #[test]
    fn two_decode_lanes_land_independently_and_replace_only_their_own_pending_rounds() {
        check_decode_slots(2)
    }

    #[test]
    fn one_decode_lane_drains_the_active_round_and_keeps_only_the_newest_pending_round() {
        check_decode_slots(1)
    }

    #[test]
    fn all_active_decode_and_prefill_reads_fit_the_reactor_buffer_budget() -> Result<()> {
        for (tables, lanes) in [(1, 1), (2, 1), (2, 2), (4, 1)] {
            assert_eq!(prefill_limit(tables, lanes, PREFILL_INFLIGHT)?, PREFILL_INFLIGHT);
            let at_max = prefill_limit(tables, lanes, usize::MAX)?;
            assert!(at_max > 0);
            assert!((at_max + tables * lanes) * MAX_BUFFERS_PER_READ <= super::super::reactor::LOOKAHEAD_BUFFER_BUDGET);
        }
        assert!(prefill_limit(2, 0, PREFILL_INFLIGHT).is_err());
        assert!(prefill_limit(4, 2, PREFILL_INFLIGHT).is_err());
        Ok(())
    }

    /// One read fills at most a reactor buffer in every table; at the admitted
    /// 2752 x 3 shape the window (2 d units) and a planning step's two pieces fit
    /// the prefill share, so the look-ahead never stops early on room.
    #[test]
    fn pieces_fill_a_reactor_buffer_and_fit_the_admitted_share() {
        let (unit, depth) = (2752, 3);
        // One reactor batch (2048 rows) per piece and table bounds both.
        for (width, rows, expected) in [(264, 24, 64), (160, 16, 128)] {
            let share = (window_units(depth) + 1) * unit * rows;
            let tables = vec![shape(width, rows, [share, 2 * 64 * rows])];
            let tokens = piece_tokens(&tables);
            assert_eq!(tokens, expected, "{width} B x {rows} rows");
            assert!(tokens * rows * width <= super::super::reactor::BUFFER_BYTES || tokens == MIN_PIECE_TOKENS);
            assert!(window_units(depth) * unit * rows + 2 * tokens * rows <= share, "{width} B: window plus a step fits");
        }
        // Several tables: the widest row decides.
        let both = vec![shape(160, 16, [1 << 20, 1024]), shape(264, 24, [1 << 20, 1024])];
        assert_eq!(piece_tokens(&both), 64);
    }

    #[test]
    fn four_table_due_advances_all_pieces_per_table_before_next_table() {
        let tables: Vec<Arc<dyn LookaheadTable>> = (0..4)
            .map(|_| shape(100, 16, [1 << 16, 1024]))
            .collect();
        struct DummySource;
        impl RowSource for DummySource {
            fn tokens(&self) -> usize { 128 }
            fn rows(&mut self, _: Range<usize>) -> Result<Vec<Vec<u64>>> { unreachable!() }
        }
        let make_step = |started: bool| Step { started, queue: VecDeque::new(), pins: Vec::new(), read: None };
        let mut plan = Plan {
            id: 1,
            tag: 1,
            admitted: std::time::Instant::now(),
            remote: false,
            running: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            source: Box::new(DummySource),
            start: 0,
            next: 128,
            units: UnitPlan::new(vec![128], 1),
            committed: Arc::new(AtomicU64::new(0)),
            reserved: Arc::new(AtomicU64::new(0)),
            pieces: VecDeque::from([
                PlanPiece { end: 64, unit: 0, steps: vec![make_step(true), make_step(false), make_step(false), make_step(false)] },
                PlanPiece { end: 128, unit: 0, steps: vec![make_step(true), make_step(false), make_step(false), make_step(false)] },
            ]),
            skipped_tokens: 0,
            needed: vec![0; 4],
            cached: vec![0; 4],
            joined: vec![0; 4],
            read: vec![0; 4],
            read_waiting: vec![0; 4],
            skipped: 0,
        };
        // Table 1 must run on both piece 0 and piece 1 before table 2 becomes due.
        assert_eq!(due(&plan, &tables), Some((0, 1)));
        plan.pieces[0].steps[1].started = true;
        assert_eq!(due(&plan, &tables), Some((1, 1)));
        plan.pieces[1].steps[1].started = true;
        assert_eq!(due(&plan, &tables), Some((0, 2)));
        plan.pieces[0].steps[2].started = true;
        assert_eq!(due(&plan, &tables), Some((1, 2)));
        plan.pieces[1].steps[2].started = true;
        assert_eq!(due(&plan, &tables), Some((0, 3)));
        plan.pieces[0].steps[3].started = true;
        assert_eq!(due(&plan, &tables), Some((1, 3)));
        plan.pieces[1].steps[3].started = true;
        assert_eq!(due(&plan, &tables), None);
    }

    /// RFC #425 R2 §4c: `Placement::Spark` is NOT `Placement::Remote` for the look-ahead
    /// running-call bypass, and direct DMA landings publish via `Pins::publish_landed`
    /// with zero copies while holding a `DmaHold` until completion.
    #[test]
    fn spark_placement_runs_full_lookahead_and_publishes_landed_zero_copy() -> Result<()> {
        use super::super::placement::Placement;
        use super::super::row_cache::DmaHold;

        struct SparkDirectTable {
            cache: Arc<RowCache>,
            stats: Arc<TableStats>,
        }
        struct SparkDirectLanding {
            hold: Option<DmaHold>,
            rows: Vec<u64>,
            slots: Vec<u32>,
            cache: Arc<RowCache>,
            polled: bool,
        }
        impl RowLanding for SparkDirectLanding {
            fn poll(&mut self) -> Result<bool> {
                if !self.polled {
                    self.polled = true;
                    // Simulate direct RDMA DMA landing into `base + slot * width`.
                    for (&row, &slot) in self.rows.iter().zip(&self.slots) {
                        let payload = (row as u32).to_le_bytes();
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                payload.as_ptr(),
                                self.cache.backing_ptr().add(self.cache.slot_offset(slot)),
                                4,
                            );
                        }
                    }
                    // Release DmaHold upon CQE completion before returning `Ok(true)`.
                    self.hold.take();
                }
                Ok(true)
            }
            fn row(&self, _: usize) -> [&[u8]; 2] {
                unreachable!("zero-copy landed_in_cache() must call publish_landed, never row()")
            }
            fn landed_in_cache(&self) -> bool { true }
        }
        impl LookaheadTable for SparkDirectTable {
            fn cache(&self) -> &Arc<RowCache> { &self.cache }
            fn start_read(&self, rows: &[u64], slots: &[u32], pins: &mut Pins, _: ReadPriority) -> Result<Box<dyn RowLanding>> {
                let hold = pins.hold_for_dma(slots)?;
                Ok(Box::new(SparkDirectLanding {
                    hold: Some(hold),
                    rows: rows.to_vec(),
                    slots: slots.to_vec(),
                    cache: Arc::clone(&self.cache),
                    polled: false,
                }))
            }
            fn stats(&self) -> &TableStats { &self.stats }
            fn rows_per_token(&self) -> usize { 1 }
            fn placement(&self) -> Placement { Placement::Spark }
        }
        struct SeqSource(usize);
        impl RowSource for SeqSource {
            fn tokens(&self) -> usize { self.0 }
            fn rows(&mut self, range: Range<usize>) -> Result<Vec<Vec<u64>>> {
                Ok(vec![range.map(|t| t as u64 + 10).collect()])
            }
        }

        let stats = Arc::new(TableStats::default());
        let cache = RowCache::new(4, [4096, 256], Arc::clone(&stats))?;
        let table = Arc::new(SparkDirectTable { cache: Arc::clone(&cache), stats: Arc::clone(&stats) });
        let ahead = Lookahead::new("test-spark", vec![table as Arc<dyn LookaheadTable>], 1)?;
        // `Placement::Spark` is NOT `Remote` for the running-call bypass!
        assert!(!ahead.remote());

        let handle = ahead.start(1, 0, Box::new(SeqSource(128)), UnitPlan { ends: vec![64, 128], depth: 1, calls: vec![0, 1] });
        handle.running();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while stats.snapshot().lookahead_rows < 128 {
            assert!(std::time::Instant::now() < deadline, "Spark look-ahead did not land running call");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Running call rows (10..74) AND next call rows (74..138) must ALL be Ready with exact bytes!
        let expected_ids: Vec<u64> = (10..138).collect();
        let (pins, lookups) = cache.acquire(&expected_ids, RowClass::Decode);
        for (&id, lookup) in expected_ids.iter().zip(&lookups) {
            let Lookup::Ready(slot) = *lookup else { panic!("row {id} missing: {lookup:?}") };
            assert_eq!(pins.row(slot), (id as u32).to_le_bytes());
        }
        assert_eq!(cache.dma_held_slots(), 0);
        drop(pins);
        drop(handle);
        drop(ahead);
        Ok(())
    }

    #[test]
    fn concurrent_failover_inside_start_read_checked_releases_fill_slots_and_opens_gate() -> Result<()> {
        use super::super::placement::Placement;
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        struct FixedLanding {
            rows: Vec<[u8; 4]>,
        }
        impl RowLanding for FixedLanding {
            fn poll(&mut self) -> Result<bool> { Ok(true) }
            fn row(&self, index: usize) -> [&[u8]; 2] { [&self.rows[index], &[]] }
        }
        struct FlippingTable {
            cache: Arc<RowCache>,
            stats: Arc<TableStats>,
            spark_active: AtomicBool,
            refused_running: AtomicUsize,
            allowed_next: AtomicUsize,
            next_gate: std::sync::Mutex<Option<mpsc::Receiver<()>>>,
        }
        impl LookaheadTable for FlippingTable {
            fn cache(&self) -> &Arc<RowCache> { &self.cache }
            fn start_read(&self, rows: &[u64], _: &[u32], _: &mut Pins, _: ReadPriority) -> Result<Box<dyn RowLanding>> {
                Ok(Box::new(FixedLanding {
                    rows: rows.iter().map(|&id| (id as u32).to_le_bytes()).collect(),
                }))
            }
            fn start_read_checked(
                &self,
                rows: &[u64],
                slots: &[u32],
                pins: &mut Pins,
                priority: ReadPriority,
                allow_remote_fallback: bool,
            ) -> Result<Option<Box<dyn RowLanding>>> {
                if !allow_remote_fallback {
                    // Simulate demand-path failover flipping Spark inactive right inside submission.
                    self.spark_active.store(false, Ordering::Release);
                    self.refused_running.fetch_add(1, Ordering::SeqCst);
                    return Ok(None);
                }
                if let Some(rx) = self.next_gate.lock().unwrap().take() {
                    rx.recv_timeout(std::time::Duration::from_secs(30))
                        .expect("test did not release next call after verifying refusal gate");
                }
                self.allowed_next.fetch_add(1, Ordering::SeqCst);
                self.start_read(rows, slots, pins, priority).map(Some)
            }
            fn stats(&self) -> &TableStats { &self.stats }
            fn rows_per_token(&self) -> usize { 1 }
            fn placement(&self) -> Placement {
                if self.spark_active.load(Ordering::Acquire) { Placement::Spark } else { Placement::Remote }
            }
        }
        struct GatedSource {
            tokens: usize,
            caller: std::thread::ThreadId,
            gate: std::sync::Mutex<Option<mpsc::Receiver<()>>>,
        }
        impl RowSource for GatedSource {
            fn tokens(&self) -> usize {
                if std::thread::current().id() != self.caller {
                    if let Some(rx) = self.gate.lock().unwrap().take() {
                        rx.recv_timeout(std::time::Duration::from_secs(30))
                            .expect("test did not mark request running");
                    }
                }
                self.tokens
            }
            fn rows(&mut self, range: Range<usize>) -> Result<Vec<Vec<u64>>> {
                Ok(vec![range.map(|t| t as u64 + 100).collect()])
            }
        }

        let stats = Arc::new(TableStats::default());
        let cache = RowCache::new(4, [4096, 256], Arc::clone(&stats))?;
        let (next_tx, next_rx) = mpsc::channel();
        let table = Arc::new(FlippingTable {
            cache: Arc::clone(&cache),
            stats: Arc::clone(&stats),
            spark_active: AtomicBool::new(true),
            refused_running: AtomicUsize::new(0),
            allowed_next: AtomicUsize::new(0),
            next_gate: std::sync::Mutex::new(Some(next_rx)),
        });
        let ahead = Lookahead::new("test-toctou-refusal", vec![Arc::clone(&table) as Arc<dyn LookaheadTable>], 1)?;

        let (tx, rx) = mpsc::channel();
        let source = GatedSource {
            tokens: 128,
            caller: std::thread::ThreadId::from(std::thread::current().id()),
            gate: std::sync::Mutex::new(Some(rx)),
        };
        let handle = ahead.start(1, 0, Box::new(source), UnitPlan { ends: vec![64, 128], depth: 1, calls: vec![0, 1] });
        handle.running();
        tx.send(())?;

        // 1. Assert refusal ITSELF opens the running-call gate to 64 BEFORE call 1 is allowed to submit.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.refused_running.load(Ordering::SeqCst) == 0
            || handle.last_table_gate().load(Ordering::Acquire) < 64
        {
            assert!(
                std::time::Instant::now() < deadline,
                "refusal alone did not open gate to 64 before next call submitted (refused={}, allowed={}, gate={})",
                table.refused_running.load(Ordering::SeqCst),
                table.allowed_next.load(Ordering::SeqCst),
                handle.last_table_gate().load(Ordering::Acquire),
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(table.allowed_next.load(Ordering::SeqCst), 0, "gate must open before next call submits");
        assert_eq!(handle.last_table_gate().load(Ordering::Acquire), 64, "gate must sit at call 0 end before call 1");
        assert_eq!(stats.snapshot().lookahead_rows, 0, "no rows landed before call 1 is released");

        // 2. Release call 1 and wait for its 64 rows to land cleanly.
        next_tx.send(())?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while stats.snapshot().lookahead_rows < 64 || handle.last_table_gate().load(Ordering::Acquire) < 128 {
            assert!(
                std::time::Instant::now() < deadline,
                "next call did not land after release (allowed={}, gate={}, rows={})",
                table.allowed_next.load(Ordering::SeqCst),
                handle.last_table_gate().load(Ordering::Acquire),
                stats.snapshot().lookahead_rows,
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        assert_eq!(table.refused_running.load(Ordering::SeqCst), 1, "running call must hit submission-time refusal once");
        assert_eq!(table.allowed_next.load(Ordering::SeqCst), 1, "next call must still read ahead");
        assert!(handle.last_table_gate().load(Ordering::Acquire) >= 64, "gate must open past refused running call");
        assert!(ahead.remote(), "planner must reflect post-failover Remote placement");

        // Every row of the refused running call (100..164) must have its Fill slot cleanly released (no stuck Wait/Ready).
        let refused_ids: Vec<u64> = (100..164).collect();
        let (pins, lookups) = cache.acquire(&refused_ids, RowClass::Decode);
        assert!(
            lookups.iter().all(|l| matches!(l, Lookup::Fill(_))),
            "planner must release all Fill slots on Ok(None) refusal: {lookups:?}"
        );
        drop(pins);

        // Next call rows (164..228) landed cleanly.
        let next_ids: Vec<u64> = (164..228).collect();
        let (pins, lookups) = cache.acquire(&next_ids, RowClass::Decode);
        for (&id, lookup) in next_ids.iter().zip(&lookups) {
            let Lookup::Ready(slot) = *lookup else { panic!("next-call row {id} missing: {lookup:?}") };
            assert_eq!(pins.row(slot), (id as u32).to_le_bytes());
        }
        drop(pins);

        drop(handle);
        drop(ahead);
        Ok(())
    }

    #[test]
    fn decode_publish_error_releases_failed_table_pins_immediately_while_other_table_is_inflight() -> Result<()> {
        use std::sync::atomic::AtomicBool;

        struct GatedLanding {
            ready: Arc<AtomicBool>,
            rows: Vec<[u8; 4]>,
        }
        impl RowLanding for GatedLanding {
            fn poll(&mut self) -> Result<bool> { Ok(self.ready.load(Ordering::Acquire)) }
            fn row(&self, index: usize) -> [&[u8]; 2] { [&self.rows[index], &[]] }
        }
        struct Table {
            cache: Arc<RowCache>,
            stats: Arc<TableStats>,
            ready: Arc<AtomicBool>,
            fail_validate: bool,
            seen_row_id: Arc<AtomicU64>,
            started: Arc<AtomicBool>,
        }
        impl LookaheadTable for Table {
            fn cache(&self) -> &Arc<RowCache> { &self.cache }
            fn start_read(&self, rows: &[u64], _: &[u32], _: &mut Pins, _: ReadPriority) -> Result<Box<dyn RowLanding>> {
                self.started.store(true, Ordering::Release);
                Ok(Box::new(GatedLanding {
                    ready: Arc::clone(&self.ready),
                    rows: rows.iter().map(|&r| (r as u32).to_le_bytes()).collect(),
                }))
            }
            fn stats(&self) -> &TableStats { &self.stats }
            fn rows_per_token(&self) -> usize { 1 }
            fn placement(&self) -> super::super::placement::Placement { super::super::placement::Placement::Local }
            fn validate_before_publish(&self, row_id: u64, _parts: [&[u8]; 2]) -> Result<()> {
                self.seen_row_id.store(row_id, Ordering::Release);
                if self.fail_validate {
                    anyhow::bail!("corrupt row {row_id}");
                }
                Ok(())
            }
        }

        let (t0_ready, t1_ready) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (t0_started, t1_started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let seen_row_id = Arc::new(AtomicU64::new(0));
        let s0 = Arc::new(TableStats::default());
        let s1 = Arc::new(TableStats::default());
        let c0 = RowCache::new(4, [16, 16], Arc::clone(&s0))?;
        let c1 = RowCache::new(4, [16, 16], Arc::clone(&s1))?;
        let tbl0 = Arc::new(Table {
            cache: Arc::clone(&c0),
            stats: s0,
            ready: Arc::clone(&t0_ready),
            fail_validate: true,
            seen_row_id: Arc::clone(&seen_row_id),
            started: Arc::clone(&t0_started),
        });
        let tbl1 = Arc::new(Table {
            cache: Arc::clone(&c1),
            stats: s1,
            ready: Arc::clone(&t1_ready),
            fail_validate: false,
            seen_row_id: Arc::new(AtomicU64::new(0)),
            started: Arc::clone(&t1_started),
        });

        let ahead = Lookahead::new("decode-release", vec![tbl0, tbl1], 1)?;
        let target_row = 9_876_543u64;
        ahead.decode(0, vec![vec![target_row], vec![123]]);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !t0_started.load(Ordering::Acquire) || !t1_started.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() < deadline, "decode lookahead did not start both tables");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // A demand gather joins table 0's Filling row while table 1 remains blocked indefinitely.
        let (wait_pins, lookups) = c0.acquire_demand(&[target_row], RowClass::Decode);
        let Lookup::Wait(slot) = lookups[0] else {
            panic!("expected Lookup::Wait while table 0 is filling, got {:?}", lookups[0]);
        };
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let ready = wait_pins.wait(slot);
            let _ = tx.send(ready);
        });

        // Release ONLY table 0 (which fails validate_before_publish); keep table 1 blocked (`t1_ready == false`).
        t0_ready.store(true, Ordering::Release);
        let unblocked = rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("demand gather on table 0 must unblock immediately without waiting for table 1");
        assert!(!unblocked, "failed validation must mark slot Failed (wait returns false)");
        assert_eq!(seen_row_id.load(Ordering::Acquire), target_row, "validate_before_publish must receive exact physical row_id");

        // Now release table 1 so Lookahead drops cleanly.
        t1_ready.store(true, Ordering::Release);
        drop(ahead);
        Ok(())
    }
}
