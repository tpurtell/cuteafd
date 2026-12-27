//! Private measurement for #1490 (probe 0-B); not for `dev`.
//!
//! Reads Spark memory into gpu0 at chosen points of the decode waves. Runs only when
//! `CUTEAFD_DIAG_WAVE_PULLS` names a control directory. `control` holds one line
//! `id arm chunk_kib stagger_us readers quota_kib [copies verify pause_us]`; a new id is taken over when no wave has moved
//! for 20 ms. The finished cell goes to `cell-ID.json`, and `ack` then holds the new id.
//! Arms: 1 no reads, 2 only in the gap, 3 from the landing until the quota is read, 4 only
//! between post and landing. Every reader has one chunk in flight. Arms 5 to 8: `wave_ring`.
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::remote_arena_session::{collect_peer_control_peers, resolve_coordinator_rdma_selection};
use crate::shared::wave_ring;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{remote_arena::RemoteArenaOpcode, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::remote_arena::{ArenaRegistrar, EngineConfig, NativeArenaContext, NativeArenaRegistrar,
    NativeRemoteArenaBackend, NativeRemoteArenaInitiatorDriver, RegisteredHostBuffer, RemoteArenaClusterClient,
    RemoteArenaEngine, TransferId, TransferOp};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const ENV: &str = "CUTEAFD_DIAG_WAVE_PULLS";
const ARENA: usize = 1 << 30;
/// Arms 2 to 4 read the upper half; the ring of `wave_ring` is in the lower one.
const POOL: usize = ARENA / 2;
/// Landing bytes per Spark on the GPU, used in turn.
const LANDING: usize = 2 << 20;
/// Waves with more rows are prefill.
const MAX_ROWS: usize = 8;
const WAIT: Duration = Duration::from_secs(20);

pub fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// The wave worker's two stamps: just before a post, and when a landed wave is published.
#[derive(Default)]
pub struct Stamps { posts: AtomicU64, post_ns: AtomicU64, lands: AtomicU64, land_ns: AtomicU64 }
#[derive(Clone, Copy, Default, Debug)]
pub struct View { pub posts: u64, pub post_ns: u64, pub lands: u64, pub land_ns: u64 }
impl View { pub fn gap(&self) -> bool { self.posts == self.lands } }
static STAMPS: OnceLock<Stamps> = OnceLock::new();
/// The process stamps, only while the probe runs.
pub fn active() -> Option<&'static Stamps> { STAMPS.get() }
impl Stamps {
    pub fn posting(&self, rows: usize) {
        if rows <= MAX_ROWS { self.post_ns.store(now_ns(), Relaxed); self.posts.fetch_add(1, Release); }
    }
    pub fn landed(&self, rows: usize) {
        if rows <= MAX_ROWS { self.land_ns.store(now_ns(), Relaxed); self.lands.fetch_add(1, Release); }
    }
    pub fn view(&self) -> View {
        let (lands, posts) = (self.lands.load(Acquire), self.posts.load(Acquire));
        View { posts, lands, post_ns: self.post_ns.load(Relaxed), land_ns: self.land_ns.load(Relaxed) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell { pub id: u64, pub arm: u8, pub chunk: usize, pub stagger_ns: u64, pub readers: usize, pub quota: u64,
    pub copies: usize, pub verify: bool, pub pause_ns: u64 }
impl Cell {
    pub fn parse(line: &str) -> Result<Self> {
        let v = line.split_whitespace().map(str::parse::<u64>).collect::<Result<Vec<_>, _>>()?;
        ensure!((6..=9).contains(&v.len()) && (1..=8).contains(&v[1]) && v[2].is_power_of_two() && (4..=2048).contains(&v[2]) && v[4] >= 1,
            "bad wave pull cell {line:?}");
        let more = |i: usize, default: u64| v.get(i).copied().unwrap_or(default);
        ensure!(v[1] < 5 || (v[2] >= 128 && (1..=8).contains(&more(6, 3)) && more(6, 3) * v[2] <= 2048), "bad wave ring cell {line:?}");
        Ok(Self { id: v[0], arm: v[1] as u8, chunk: (v[2] as usize) << 10, stagger_ns: v[3] * 1000,
            readers: v[4] as usize, quota: v[5] << 10,
            copies: more(6, 3) as usize, verify: more(7, 0) != 0, pause_ns: more(8, 0) * 1000 })
    }
}

fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
/// What the arena holds at `offset`: depends on rank and address, never a constant.
fn pattern(rank: usize, offset: usize) -> u64 { mix(((rank as u64 + 1) << 48) | (offset as u64 / 8)) }
/// The `n`-th read of a rank: every pass covers each of the `count` (a power of two) chunks once,
/// each pass in another order.
pub fn chunk_index(rank: usize, n: u64, count: u64) -> u64 {
    let key = mix((n / count) << 8 | rank as u64);
    ((n % count).wrapping_mul(key | 1).wrapping_add(key >> 32)) & (count - 1)
}

pub trait Reader {
    fn ranks(&self) -> usize;
    fn read(&mut self, rank: usize, n: u64, bytes: usize) -> Result<()>;
    /// Whether the rank's one read has completed.
    fn done(&mut self, rank: usize) -> Result<bool>;
}

#[derive(Clone, Copy, Debug)]
struct Flight { issued: u64, posts: u64, in_gap: bool }
/// One cell's schedule and counters.
pub struct Pulls {
    pub cell: Cell, flights: Vec<Option<Flight>>, next: Vec<u64>, first: View, seen: View,
    /// Bytes issued since the landing (arms 2, 3) or the post (arm 4) counted by `turn`.
    turn: u64, issued: u64, pub gap_ns: u64, pub chunk_ns: u64,
    gaps: Vec<u64>, chunks: Vec<u64>, pub bytes: u64, pub in_gap: u64, pub late: u64, pub in_wave: u64,
    /// Bytes that arrived in the current gap; per finished gap (without the first 32).
    here: u64, pub carried: Vec<u64>,
    /// Chunk times known at the last gap, gaps since a new one, and the first one that counts.
    timed: usize, dry: u32, since: usize,
}
pub fn quantile(values: &[u64], q: f64) -> u64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted.get(((sorted.len() as f64 * q) as usize).min(sorted.len().saturating_sub(1))).copied().unwrap_or(0)
}
/// 11.7 GB/s on one Spark link (#460), until enough chunks were timed.
fn first_chunk_ns(cell: &Cell) -> u64 { (cell.chunk as f64 / 11.7) as u64 + 10_000 }
fn recent(values: &[u64]) -> &[u64] { &values[values.len().saturating_sub(64)..] }

impl Pulls {
    pub fn new(cell: Cell, view: View, next: Vec<u64>) -> Self {
let chunk_ns = first_chunk_ns(&cell);
        Self { cell, flights: vec![None; next.len()], next, first: view, seen: view, turn: 0, issued: 0, gap_ns: 0, chunk_ns,
            gaps: Vec::with_capacity(1 << 16), chunks: Vec::with_capacity(1 << 18), bytes: 0, in_gap: 0, late: 0, in_wave: 0,
            here: 0, carried: Vec::with_capacity(1 << 16), timed: 0, dry: 0, since: 0 }
    }
    pub fn idle(&self) -> bool { self.flights.iter().all(Option::is_none) }
    pub fn place(&self) -> String { format!("flights {:?}", self.flights) }
    fn may_issue(&self, now: u64, v: &View, place: usize) -> bool {
        let started = now >= v.land_ns + place as u64 * self.cell.stagger_ns;
        match self.cell.arm {
            // No chunk that would still be open at the next post: the gap is the shortest usual
            // one (5th percentile), the chunk the 90th percentile, both of the last 64.
            2 => v.gap() && started && now + self.chunk_ns <= v.land_ns + self.gap_ns,
            3 => v.lands > self.first.lands && started && self.issued < self.cell.quota,
            4 => !v.gap(),
            _ => false,
        }
    }
    pub fn seen(&self) -> View { self.seen }
    /// A chunk landed after `took`, before the next post or not.
    pub fn arrived(&mut self, took: u64, in_gap: bool) {
        self.chunks.push(took);
        self.bytes += self.cell.chunk as u64;
        if in_gap { self.in_gap += 1; self.here += self.cell.chunk as u64 } else { self.late += 1 }
    }
    /// Takes in the wave stamps and the finished gap.
    pub fn observe(&mut self, stamps: &Stamps) -> View {
        let v = stamps.view();
        if v.posts == self.seen.posts + 1 && self.seen.gap() && self.seen.lands > self.first.lands {
            self.gaps.push(v.post_ns.saturating_sub(self.seen.land_ns));
            if self.gaps.len() > 32 { self.carried.push(self.here); }
            if self.gaps.len() >= 32 { self.gap_ns = quantile(recent(&self.gaps), 0.05); }
            // Without reads there are no new chunk times: after 16 such gaps try again and judge by
            // the times from then on, or one slow spell would end the reads for good.
            if self.chunks.len() > self.timed { (self.timed, self.dry) = (self.chunks.len(), 0); } else { self.dry += 1; }
            if self.dry >= 16 { (self.since, self.dry, self.chunk_ns) = (self.chunks.len(), 0, first_chunk_ns(&self.cell)); }
            let fresh = &self.chunks[self.since..];
            if fresh.len() >= if self.since == 0 { 32 } else { 1 } { self.chunk_ns = quantile(recent(fresh), 0.9); }
        }
        if v.posts != self.seen.posts { self.here = 0; }
        self.seen = v;
        v
    }
    /// One pass: takes in completions, then issues what the arm allows now.
    pub fn step(&mut self, stamps: &Stamps, reader: &mut impl Reader, stop: bool) -> Result<()> {
        let v = self.observe(stamps);
        for rank in 0..self.flights.len() {
            let Some(flight) = self.flights[rank] else { continue };
            if !reader.done(rank)? { continue; }
            self.flights[rank] = None;
            let took = now_ns() - flight.issued;
            if flight.in_gap { self.arrived(took, stamps.view().posts == flight.posts); }
            else { self.chunks.push(took); self.bytes += self.cell.chunk as u64; self.in_wave += 1 }
        }
        if stop || self.cell.arm == 1 { return Ok(()); }
        let turn = if self.cell.arm == 4 { v.posts } else { v.lands };
        if turn != self.turn { (self.turn, self.issued) = (turn, 0); }
        let ranks = self.flights.len();
        for place in 0..self.cell.readers.min(ranks) {
            // Fewer readers than Sparks take the Sparks in turn.
            let rank = (place + turn as usize) % ranks;
            if self.flights[rank].is_some() || self.flights.iter().flatten().count() >= self.cell.readers { continue; }
            let v = stamps.view();
            let now = now_ns();
            if v.posts != self.seen.posts || v.lands != self.seen.lands || !self.may_issue(now, &v, place) { continue; }
            reader.read(rank, self.next[rank], self.cell.chunk)?;
            self.next[rank] += 1;
            self.issued += self.cell.chunk as u64;
            self.flights[rank] = Some(Flight { issued: now, posts: v.posts, in_gap: v.gap() });
        }
        Ok(())
    }
    pub fn report(&self, compared: usize) -> serde_json::Value {
        let c = &self.cell;
        serde_json::json!({ "id": c.id, "arm": c.arm, "chunk": c.chunk, "stagger_ns": c.stagger_ns, "readers": c.readers,
            "quota": c.quota, "waves": self.seen.lands - self.first.lands, "bytes": self.bytes, "chunks": self.chunks.len(),
            "chunks_done_in_gap": self.in_gap, "chunks_open_at_next_post": self.late, "chunks_issued_in_wave": self.in_wave,
            "carried": {"p1": quantile(&self.carried, 0.01), "p5": quantile(&self.carried, 0.05), "p50": quantile(&self.carried, 0.5)},
            "gap_ns": {"n": self.gaps.len(), "p1": quantile(&self.gaps, 0.01), "p5": quantile(&self.gaps, 0.05), "p50": quantile(&self.gaps, 0.5), "p95": quantile(&self.gaps, 0.95)},
            "chunk_ns": {"p50": quantile(&self.chunks, 0.5), "p99": quantile(&self.chunks, 0.99)}, "chunks_compared_equal": compared })
    }
}

struct Rank { engine: RemoteArenaEngine<NativeRemoteArenaBackend>, rkey: u32, open: Option<TransferId>, last: Option<(usize, usize, usize)> }
/// `heads`: `HEAD` bytes per rank for ring status, slot numbers and orders; `sums`: each rank's checksums.
struct Native { library: Arc<NativeLibrary>, landing: CuteafdDeviceBuffer, region: u32, ranks: Vec<Rank>,
    heads: RegisteredHostBuffer, sums: Vec<Vec<u64>> }
const HEAD: usize = 64 << 10;
// SAFETY: the landing pointer is only passed to verbs and CUDA copies; `Probe` owns the buffer and joins this thread first.
unsafe impl Send for Native {}
impl Reader for Native {
    fn ranks(&self) -> usize { self.ranks.len() }
    fn read(&mut self, rank: usize, n: u64, bytes: usize) -> Result<()> {
        let remote = POOL + chunk_index(rank, n, (POOL / bytes) as u64) as usize * bytes;
        let local = rank * LANDING + (n as usize % (LANDING / bytes)) * bytes;
        let target = &mut self.ranks[rank];
        target.open = Some(target.engine.submit(RemoteArenaOpcode::Read, vec![TransferOp { local_region: self.region,
            local_offset: local as u64, remote_offset: remote as u64, rkey: target.rkey, bytes: bytes as u32 }], None)?);
        target.last = Some((local, remote, bytes));
        Ok(())
    }
    fn done(&mut self, rank: usize) -> Result<bool> {
        let target = &mut self.ranks[rank];
        match target.open { Some(id) => target.engine.completed(id).map_err(Into::into), None => Ok(true) }
    }
}
impl wave_ring::Link for Native {
    fn ranks(&self) -> usize { self.ranks.len() }
    fn head(&mut self, rank: usize, slot: usize, copies: usize) -> Result<()> {
        self.word_ops(rank, RemoteArenaOpcode::Read, &[(0, wave_ring::STATUS, 24), (64, wave_ring::NUMBERS + slot * 8, copies * 8)])
    }
    fn data(&mut self, rank: usize, from: usize, place: usize, bytes: usize) -> Result<()> {
        let (region, target) = (self.region, &mut self.ranks[rank]);
        target.open = Some(target.engine.submit(RemoteArenaOpcode::Read, vec![TransferOp { local_region: region,
            local_offset: (rank * LANDING + place) as u64, remote_offset: from as u64, rkey: target.rkey, bytes: bytes as u32 }], None)?);
        Ok(())
    }
    fn done(&mut self, rank: usize) -> Result<bool> { Reader::done(self, rank) }
    fn heard(&self, rank: usize) -> (u64, Vec<u64>) { (self.word(rank, 1), (8..16).map(|i| self.word(rank, i)).collect()) }
    fn genuine(&mut self, rank: usize, place: usize, bytes: usize, unit: usize, at: usize) -> Result<bool> {
        let mut host = vec![0u8; bytes];
        // SAFETY: in bounds of the landing buffer; this rank has no read open.
        let source = CuteafdDeviceBuffer { ptr: unsafe { self.landing.ptr.cast::<u8>().add(rank * LANDING + place) }.cast(), bytes, ..self.landing };
        Device { library: &self.library, id: self.landing.device_id }.run(|| self.library.copy_d2h_quiescent(&mut host, source))?;
        let first = (unit * wave_ring::UNIT + at) / wave_ring::GRAIN;
        Ok(host.chunks_exact(wave_ring::GRAIN).enumerate().all(|(i, grain)| wave_ring::checksum(grain) == self.sums[rank][first + i]))
    }
}
impl Native {
    /// Word `i` of the rank's host page, written by the network card.
    fn word(&self, rank: usize, i: usize) -> u64 {
        // SAFETY: in bounds and aligned; the card writes whole words.
        unsafe { self.heads.as_ptr().add(rank * HEAD + i * 8).cast::<u64>().read_volatile() }
    }
    /// Transfers `(host offset, arena offset, bytes)` between the rank's host page and its arena.
    fn word_ops(&mut self, rank: usize, opcode: RemoteArenaOpcode, ops: &[(usize, usize, usize)]) -> Result<()> {
        let (region, target) = (self.heads.region(), &mut self.ranks[rank]);
        let ops = ops.iter().map(|&(local, remote, bytes)| TransferOp { local_region: region, local_offset: (rank * HEAD + local) as u64,
            remote_offset: remote as u64, rkey: target.rkey, bytes: bytes as u32 }).collect();
        target.open = Some(target.engine.submit(opcode, ops, None)?);
        Ok(())
    }
    fn finish(&mut self, rank: usize) -> Result<()> {
        let since = Instant::now();
        while !Reader::done(self, rank)? { ensure!(since.elapsed() < WAIT, "wave ring transfer timed out"); }
        Ok(())
    }
    /// Reads the checksums once every Spark has published them.
    fn learn(&mut self) -> Result<()> {
        for rank in 0..self.ranks.len() {
            let since = Instant::now();
            loop {
                self.word_ops(rank, RemoteArenaOpcode::Read, &[(0, wave_ring::STATUS + 64, 8)])?;
                self.finish(rank)?;
                if self.word(rank, 0) == wave_ring::SUM_WORDS as u64 { break; }
                ensure!(since.elapsed() < WAIT, "Spark rank {rank} published no wave ring");
                std::thread::sleep(Duration::from_millis(5));
            }
            self.word_ops(rank, RemoteArenaOpcode::Read, &[(0, wave_ring::SUMS, wave_ring::SUM_WORDS * 8)])?;
            self.finish(rank)?;
            self.sums.push((0..wave_ring::SUM_WORDS).map(|i| self.word(rank, i)).collect());
        }
        Ok(())
    }
    /// Hands the orders to every Spark, the generation in a write of its own, and waits for them.
    fn order(&mut self, orders: &wave_ring::Orders) -> Result<()> {
        for rank in 0..self.ranks.len() {
            for (i, word) in orders.words().iter().enumerate() {
                self.heads.as_mut_slice()[rank * HEAD + i * 8..][..8].copy_from_slice(&word.to_ne_bytes());
            }
            self.word_ops(rank, RemoteArenaOpcode::Write, &[(8, wave_ring::CONTROL + 8, 40)])?;
            self.finish(rank)?;
            self.word_ops(rank, RemoteArenaOpcode::Write, &[(0, wave_ring::CONTROL, 8)])?;
            self.finish(rank)?;
            let since = Instant::now();
            loop {
                self.word_ops(rank, RemoteArenaOpcode::Read, &[(0, wave_ring::STATUS, 24)])?;
                self.finish(rank)?;
                if self.word(rank, 0) == orders.generation { break; }
                ensure!(since.elapsed() < WAIT, "Spark rank {rank} did not take the wave ring orders");
            }
        }
        Ok(())
    }
    /// Fills every arena once with its pattern.
    fn fill(&mut self, registrar: Arc<NativeArenaRegistrar>) -> Result<()> {
        const PART: usize = 16 << 20;
        let mut source = RegisteredHostBuffer::allocate_and_register(PART, registrar)?;
        for (rank, target) in self.ranks.iter_mut().enumerate() {
            for base in (POOL..ARENA).step_by(PART) {
                for (word, bytes) in source.as_mut_slice().chunks_exact_mut(8).enumerate() {
                    bytes.copy_from_slice(&pattern(rank, base + word * 8).to_le_bytes());
                }
                let ops = (0..PART).step_by(1 << 20).map(|at| TransferOp { local_region: source.region(), local_offset: at as u64,
                    remote_offset: (base + at) as u64, rkey: target.rkey, bytes: 1 << 20 }).collect();
                let id = target.engine.submit(RemoteArenaOpcode::Write, ops, None)?;
                if !target.engine.wait(id, WAIT)? {
                    let error = target.engine.fail_and_drain("wave pull arena fill timed out");
                    source.quarantine();
                    return Err(error.into());
                }
            }
        }
        Ok(())
    }
    /// Compares each rank's last landed chunk with the pattern; no read is in flight.
    fn compare(&self) -> Result<usize> {
        let mut equal = 0;
        for (rank, target) in self.ranks.iter().enumerate() {
            let Some((local, remote, bytes)) = target.last else { continue };
            let mut host = vec![0u8; bytes];
            // SAFETY: in bounds of the landing buffer.
            let source = CuteafdDeviceBuffer { ptr: unsafe { self.landing.ptr.cast::<u8>().add(local) }.cast(), bytes, ..self.landing };
            Device { library: &self.library, id: self.landing.device_id }.run(|| self.library.copy_d2h_quiescent(&mut host, source))?;
            ensure!(host.chunks_exact(8).enumerate().all(|(word, got)| got == pattern(rank, remote + word * 8).to_le_bytes()),
                "wave pull: Spark rank {rank} returned wrong bytes at {remote}");
            equal += 1;
        }
        Ok(equal)
    }
}

/// The reads of both parts, and what happens between two cells.
pub trait Card: Reader + wave_ring::Link {
    /// Compares each rank's last landed chunk with its pattern and forgets it; no read is in flight.
    fn compare_last(&mut self) -> Result<usize>;
    fn give_orders(&mut self, orders: &wave_ring::Orders) -> Result<()>;
}
impl Card for Native {
    fn compare_last(&mut self) -> Result<usize> {
        let equal = self.compare()?;
        for rank in &mut self.ranks { rank.last = None; }
        Ok(equal)
    }
    fn give_orders(&mut self, orders: &wave_ring::Orders) -> Result<()> { self.order(orders) }
}

/// A cell that does not rest this long after the next one was asked for is given up, with a note of where it hung.
const SWITCH_NS: u64 = 1_000_000_000;
/// The whole probe: one cell after the other, as the control file asks.
pub fn run(card: &mut impl Card, dir: &Path, stamps: &Stamps, stop: &AtomicBool) -> Result<()> {
    let ranks = Reader::ranks(card);
    let mut pulls = Pulls::new(Cell::parse("0 1 512 0 1 0")?, stamps.view(), vec![0; ranks]);
    let mut ring: Option<wave_ring::RingPulls> = None;
    let mut checked = now_ns();
    let mut asked: Option<u64> = None;
    loop {
        let stopping = stop.load(Relaxed);
        let idle = match &mut ring {
            Some(ring) => { ring.step(stamps, card, stopping)?; ring.idle() }
            None => { pulls.step(stamps, card, stopping)?; pulls.idle() }
        };
        if stopping && idle { return Ok(()); }
        let (now, v) = (now_ns(), stamps.view());
        if now.saturating_sub(checked.max(v.post_ns).max(v.land_ns)) < 20_000_000 {
            std::hint::spin_loop();
            continue;
        }
        checked = now;
        let Ok(line) = std::fs::read_to_string(dir.join("control")) else { continue };
        let Ok(cell) = Cell::parse(&line) else { continue };
        if cell.id == pulls.cell.id { continue; }
        let mut hung = None;
        if !idle || !v.gap() {
            let waited = now - *asked.get_or_insert(now);
            if waited < SWITCH_NS { continue; }
            let place = format!("{v:?} {}", ring.as_ref().map_or_else(|| pulls.place(), wave_ring::RingPulls::place));
            // A read in flight still writes to the landing buffer: it has to end before the next cell.
            if ring.as_ref().map_or_else(|| !pulls.idle(), wave_ring::RingPulls::reading) {
                ensure!(waited < 10 * SWITCH_NS, "cell {} hangs in a read: {place}", pulls.cell.id);
                continue;
            }
            tracing::warn!(target: "cuteafd::timing", id = pulls.cell.id, %place, "wave pull cell given up");
            hung = Some(place);
        }
        asked = None;
        let compared = card.compare_last()?;
        let mut report = ring.as_ref().map_or_else(|| pulls.report(compared), wave_ring::RingPulls::report);
        if let Some(place) = hung { report["hung"] = place.into(); }
        tracing::info!(target: "cuteafd::timing", %report, "wave pull cell end");
        std::fs::write(dir.join(format!("cell-{}.json", pulls.cell.id)), report.to_string())?;
        pulls = Pulls::new(cell, v, pulls.next);
        let orders = wave_ring::Orders::of(&cell, cell.id + 1);
        card.give_orders(&orders)?;
        ring = (cell.arm >= 5).then(|| wave_ring::RingPulls::new(Pulls::new(cell, stamps.view(), Vec::new()), orders, ranks));
        tracing::info!(target: "cuteafd::timing", id = cell.id, "wave pull cell begin");
        std::fs::write(dir.join("ack"), cell.id.to_string())?;
    }
}

/// Owns the thread, the registration and the landing buffer, given up in that order.
pub struct Probe<'a> { stop: Arc<AtomicBool>, thread: Option<std::thread::JoinHandle<()>>, registrar: Arc<NativeArenaRegistrar>,
    region: u32, _landing: std::mem::ManuallyDrop<Allocation<'a>> }
impl Drop for Probe<'_> {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        let joined = self.thread.take().is_none_or(|thread| thread.join().is_ok());
        // Without proof that no read is open, the buffer stays allocated and registered.
        if joined && self.registrar.deregister(self.region).is_ok() {
            // SAFETY: dropped once, here.
            unsafe { std::mem::ManuallyDrop::drop(&mut self._landing) };
        }
    }
}

/// Attaches the arenas, fills and checks them, and starts the thread; `None` without the variable.
pub fn start<'a>(library: &'a Arc<NativeLibrary>, peers: &[std::net::SocketAddr], gpu: i32) -> Result<Option<Probe<'a>>> {
    let Some(dir) = std::env::var_os(ENV).map(PathBuf::from) else { return Ok(None) };
    let ctx = NativeArenaContext::open(Arc::clone(library), resolve_coordinator_rdma_selection(peers)?)?;
    let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&ctx)));
    let client = RemoteArenaClusterClient::new(Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx))));
    let device = Device { library, id: gpu };
    let landing = Allocation::dmabuf_exportable(device, peers.len() * LANDING, crate::shared::memory::Tag::prefix("probe/wave-pulls"))?;
    let buffer = landing.buffer;
    // SAFETY: `ctx` is live, the buffer is dma-buf exportable and `Probe` keeps it past the registration.
    let (region, _) = device.run(|| unsafe { library.remote_arena_register_device(ctx.raw(), buffer.ptr, buffer.bytes, false) })?;
    let mut probe = Probe { stop: Arc::default(), thread: None, registrar: Arc::clone(&registrar), region,
        _landing: std::mem::ManuallyDrop::new(landing) };
    let ranks = client.attach_kv(&collect_peer_control_peers(peers)?, ARENA, EngineConfig::default())?.into_iter()
        .map(|rank| Rank { engine: rank.engine, rkey: rank.rkey, open: None, last: None }).collect();
    let heads = RegisteredHostBuffer::allocate_and_register(peers.len() * HEAD, Arc::clone(&registrar))?;
    let mut native = Native { library: Arc::clone(library), landing: buffer, region, ranks, heads, sums: Vec::new() };
    native.fill(registrar)?;
    native.learn()?;
    let mut compared = 0;
    for n in 0..4 {
        for rank in 0..native.ranks.len() {
            native.read(rank, n, 512 << 10)?;
            let since = Instant::now();
            while !native.done(rank)? { ensure!(since.elapsed() < WAIT, "wave pull check read timed out"); }
        }
        compared += native.compare()?;
    }
    let stamps = STAMPS.get_or_init(Stamps::default);
    tracing::info!(ranks = native.ranks.len(), arena_bytes = ARENA, chunks_compared_equal = compared, "wave pull probe attached");
    let stop = Arc::clone(&probe.stop);
    probe.thread = Some(std::thread::Builder::new().name("wave-pulls".into()).spawn(move || {
        if let Err(error) = run(&mut native, &dir, stamps, &stop) {
            tracing::error!("wave pull probe failed: {error:#}");
            let _ = std::fs::write(dir.join("failed"), format!("{error:#}"));
        }
    }).context("starting the wave pull thread")?);
    Ok(Some(probe))
}
