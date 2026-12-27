//! Private measurement for #1490 (probe 0-B, part 2); not for `dev`.
//!
//! The Spark copies slices of its resident experts into a ring that the network card can read, one
//! batch of `copies` slots per decode reply; the coordinator reads them in the gaps. Every slot has
//! a number: 0 while it is written, `generation << 40 | n + 1` once the copy's event completed. The
//! reader takes it before and again after the data; only an unchanged number confirms the bytes.
//! Arms: 5 reads a batch in the gap that copied it, 6 reads batches copied `LAG` gaps earlier, 7 copies
//! without reads, 8 overwrites one slot all the time while it is read (forced case).
use super::wave_pull_probe::{now_ns, quantile, Cell, Pulls, Stamps};
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicU64, Ordering::*};
use std::time::Instant;

/// The ring, then one page each for control and status, the slot numbers and the checksums.
pub const RING: usize = 384 << 20;
pub const CONTROL: usize = RING;
pub const STATUS: usize = RING + 4096;
pub const NUMBERS: usize = RING + 8192;
pub const SUMS: usize = RING + 65536;
pub const MAX_SLOTS: usize = 3072;
/// Contiguous pieces of expert weights a batch is taken from, and the checksum grain.
pub const UNIT: usize = 2 << 20;
pub const UNITS: usize = 256;
pub const GRAIN: usize = 128 << 10;
pub const SUM_WORDS: usize = UNITS * UNIT / GRAIN;
/// Arm 6 stays this many batches behind the newest.
const LAG: u64 = 2;
const HEAD_NS: u64 = 6_000;

pub fn unit_of(batch: u64) -> usize { (batch.wrapping_mul(167) % UNITS as u64) as usize }
fn number(generation: u64, n: u64) -> u64 { generation << 40 | (n + 1) }
/// Position-dependent checksum of whole 64-byte lines.
pub fn checksum(bytes: &[u8]) -> u64 {
    let mut lanes = [0x9e37_79b9_7f4a_7c15u64; 8];
    for line in bytes.chunks_exact(64) {
        for (lane, word) in lanes.iter_mut().zip(line.chunks_exact(8)) {
            *lane = (*lane ^ u64::from_le_bytes(word.try_into().expect("8 bytes"))).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
        }
    }
    lanes.iter().fold(1, |sum, lane| (sum ^ lane).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(31))
}
/// What a cell asks the Spark to do; written by the coordinator, the generation last.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Orders { pub generation: u64, pub mode: u64, pub chunk: u64, pub copies: u64, pub batches: u64, pub pause_ns: u64 }
impl Orders {
    pub fn of(cell: &Cell, generation: u64) -> Self {
        let mode = match cell.arm { 5..=7 => 1, 8 => 2, _ => 0 };
        let batches = if cell.arm == 8 { 1 } else { (RING / (cell.chunk * cell.copies)).min(MAX_SLOTS / cell.copies) };
        Self { generation, mode, chunk: cell.chunk as u64, copies: cell.copies as u64, batches: batches as u64, pause_ns: cell.pause_ns }
    }
    pub fn words(&self) -> [u64; 6] { [self.generation, self.mode, self.chunk, self.copies, self.batches, self.pause_ns] }
    fn valid(&self) -> bool {
        self.mode == 0 || (self.chunk >= GRAIN as u64 && self.copies >= 1 && self.batches >= 1 && self.chunk * self.copies <= UNIT as u64
            && self.chunk * self.copies * self.batches <= RING as u64 && self.copies * self.batches <= MAX_SLOTS as u64)
    }
}

/// Starts one copy of `bytes` from a unit to a ring offset, and says whether the last one completed.
pub trait Copier {
    fn begin(&mut self, unit: usize, to: usize, bytes: usize) -> Result<()>;
    fn done(&mut self) -> Result<bool>;
}
/// The Spark's side, driven by the worker's loop.
pub struct Producer<C: Copier> {
    base: *mut u8, pub copier: C, orders: Orders, next: u64, open: Option<(u64, Instant)>, last: Instant, skipped: u64, micros: Vec<u64>,
}
impl<C: Copier> Producer<C> {
    /// # Safety
    /// `base` is 8-byte aligned and valid past `SUMS` plus the table for as long as this lives.
    pub unsafe fn new(base: *mut u8, copier: C, sums: &[u64]) -> Self {
        let me = Self { base, copier, orders: Orders::default(), next: 0, open: None, last: Instant::now(), skipped: 0, micros: Vec::new() };
        for (i, sum) in sums.iter().enumerate() { me.word(SUMS + i * 8).store(*sum, Relaxed); }
        me.word(STATUS + 64).store(sums.len() as u64, Release);
        me
    }
    fn word(&self, at: usize) -> &AtomicU64 {
        // SAFETY: `new`'s contract; every shared word is only accessed atomically here.
        unsafe { &*self.base.add(at).cast::<AtomicU64>() }
    }
    fn slot(&self, batch: u64) -> usize { ((batch % self.orders.batches) * self.orders.copies) as usize }
    fn begin(&mut self) -> Result<()> {
        let (batch, copies) = (self.next, self.orders.copies as usize);
        let slot = self.slot(batch);
        for j in 0..copies { self.word(NUMBERS + (slot + j) * 8).store(0, Release); }
        fence(SeqCst);
        let chunk = self.orders.chunk as usize;
        self.copier.begin(unit_of(batch), slot * chunk, copies * chunk)?;
        self.open = Some((batch, Instant::now()));
        self.next += 1;
        Ok(())
    }
    /// One pass of the worker's loop.
    pub fn poll(&mut self) -> Result<()> {
        if let Some((batch, since)) = self.open {
            if !self.copier.done()? { return Ok(()); }
            let slot = self.slot(batch);
            for j in 0..self.orders.copies {
                self.word(NUMBERS + (slot + j as usize) * 8).store(number(self.orders.generation, batch * self.orders.copies + j), Release);
            }
            self.word(STATUS + 8).store(batch + 1, Release);
            self.micros.push(since.elapsed().as_micros() as u64);
            (self.open, self.last) = (None, Instant::now());
        }
        let generation = self.word(CONTROL).load(Acquire);
        if generation != self.orders.generation {
            tracing::info!(target: "cuteafd::timing", generation = self.orders.generation, mode = self.orders.mode, batches = self.next,
                skipped = self.skipped, copy_p50_us = quantile(&self.micros, 0.5), copy_p99_us = quantile(&self.micros, 0.99), "wave ring copies");
            let at = |i: usize| self.word(CONTROL + i * 8).load(Acquire);
            let orders = Orders { generation, mode: at(1), chunk: at(2), copies: at(3), batches: at(4), pause_ns: at(5) };
            ensure!(orders.valid(), "bad wave ring orders {orders:?}");
            for slot in 0..MAX_SLOTS { self.word(NUMBERS + slot * 8).store(0, Relaxed); }
            (self.orders, self.next, self.skipped) = (orders, 0, 0);
            self.micros.clear();
            self.word(STATUS + 8).store(0, Release);
            self.word(STATUS + 16).store(0, Release);
            self.word(STATUS).store(generation, Release);
        }
        if self.orders.mode == 2 && self.last.elapsed().as_nanos() as u64 >= self.orders.pause_ns { self.begin()?; }
        Ok(())
    }
    /// A decode reply has just been sent.
    pub fn replied(&mut self) -> Result<()> {
        if self.orders.mode != 1 { return Ok(()); }
        if self.open.is_some() { self.poll()?; }
        if self.open.is_some() {
            self.skipped += 1;
            self.word(STATUS + 16).store(self.skipped, Release);
            return Ok(());
        }
        self.begin()
    }
}

/// The worker's copies: one stream of their own, one event.
pub struct CudaCopier<'a> { library: &'a NativeLibrary, base: *mut u8, units: Vec<CuteafdDeviceBuffer>, stream: *mut c_void, event: *mut c_void }
impl Copier for CudaCopier<'_> {
    fn begin(&mut self, unit: usize, to: usize, bytes: usize) -> Result<()> {
        // SAFETY: the ring is page-locked for the process, the weights outlive this (dropped first,
        // after its stream is drained), and `to + bytes` lies in the ring.
        unsafe {
            let target = std::slice::from_raw_parts_mut(self.base.add(to), bytes);
            self.library.copy_d2h_async(target, self.units[unit], self.stream)?;
            self.library.cuda_event_record(self.event, self.stream)
        }
    }
    // SAFETY: the event is live.
    fn done(&mut self) -> Result<bool> { unsafe { self.library.cuda_event_query(self.event) } }
}
impl Drop for CudaCopier<'_> {
    fn drop(&mut self) {
        // SAFETY: both handles are owned; destroyed only after the stream is empty.
        unsafe {
            if self.library.cuda_stream_synchronize(self.stream).is_err() { std::process::abort(); }
            let _ = self.library.cuda_event_destroy(self.event);
            let _ = self.library.cuda_stream_destroy(self.stream);
        }
    }
}
/// Page-locks the ring in the committed KV arena and publishes the checksums of the weights it is
/// filled from: `UNITS` pieces spread over all `planes`, read back by a copy of their own.
pub fn open<'a>(library: &'a NativeLibrary, base: usize, bytes: usize, planes: &[CuteafdDeviceBuffer]) -> Result<Producer<CudaCopier<'a>>> {
    ensure!(bytes >= SUMS + SUM_WORDS * 8 && base % 4096 == 0, "the KV arena is too small for the wave ring");
    let pieces: Vec<_> = planes.iter().flat_map(|plane| (0..plane.bytes / UNIT).map(|i| CuteafdDeviceBuffer {
        // SAFETY: within the plane.
        ptr: unsafe { plane.ptr.cast::<u8>().add(i * UNIT) }.cast(), bytes: UNIT, ..*plane })).collect();
    ensure!(pieces.len() >= UNITS, "only {} pieces of expert weights for the wave ring", pieces.len());
    let units: Vec<_> = (0..UNITS).map(|i| pieces[i * pieces.len() / UNITS]).collect();
    let base = base as *mut u8;
    // SAFETY: `pin_kv` keeps the arena mapped until the process ends.
    unsafe { cuteafd_ffi::push_ring::register_for_process(library, base.cast(), RING)? };
    let copier = CudaCopier { library, base, units, stream: library.cuda_stream_create_named("probe-wave-ring")?,
        event: library.cuda_event_create_ordering()? };
    let (mut host, mut sums) = (vec![0u8; UNIT], Vec::with_capacity(SUM_WORDS));
    for unit in &copier.units {
        // SAFETY: the synchronize below ends the copy before `host` is read.
        unsafe {
            library.copy_d2h_async(&mut host, *unit, copier.stream)?;
            library.cuda_stream_synchronize(copier.stream)?;
        }
        sums.extend(host.chunks_exact(GRAIN).map(checksum));
    }
    let distinct = sums.iter().collect::<std::collections::BTreeSet<_>>().len();
    tracing::info!(target: "cuteafd::timing", planes = planes.len(), pieces = pieces.len(), sums = sums.len(), distinct, "wave ring open");
    // SAFETY: aligned, large enough (checked above) and mapped until the process ends.
    Ok(unsafe { Producer::new(base, copier, &sums) })
}

/// The coordinator's reads; one open per rank.
pub trait Link {
    fn ranks(&self) -> usize;
    /// The status words and `copies` slot numbers from `slot` on.
    fn head(&mut self, rank: usize, slot: usize, copies: usize) -> Result<()>;
    fn data(&mut self, rank: usize, from: usize, place: usize, bytes: usize) -> Result<()>;
    fn done(&mut self, rank: usize) -> Result<bool>;
    /// Completed batches and the slot numbers of the last `head`.
    fn heard(&self, rank: usize) -> (u64, Vec<u64>);
    /// Whether the landed bytes are the expert's.
    fn genuine(&mut self, rank: usize, place: usize, bytes: usize, unit: usize, at: usize) -> Result<bool>;
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase { Idle, Before, Data(usize), After(usize), Check(usize) }
#[derive(Debug)]
struct Lane { phase: Phase, open: bool, since: u64, posts: u64, next: u64, synced: bool, lands: u64, finished: bool, seen: Vec<u64>, same: Vec<bool> }
/// The coordinator's side of one cell.
pub struct RingPulls {
    pub base: Pulls, orders: Orders, lanes: Vec<Lane>, heads: Vec<u64>,
    pub confirmed: u64, pub caught: u64, pub checked: u64, pub wrong_confirmed: u64, pub wrong_caught: u64,
    pub dropped: u64, pub polls: u64, pub resyncs: u64,
}
impl RingPulls {
    pub fn new(base: Pulls, orders: Orders, ranks: usize) -> Self {
        let lands = base.seen().lands;
        let lanes = (0..ranks).map(|_| Lane { phase: Phase::Idle, open: false, since: 0, posts: 0, next: 0, synced: false, lands,
            finished: true, seen: Vec::new(), same: Vec::new() }).collect();
        Self { base, orders, lanes, heads: Vec::with_capacity(1 << 18), confirmed: 0, caught: 0, checked: 0, wrong_confirmed: 0,
            wrong_caught: 0, dropped: 0, polls: 0, resyncs: 0 }
    }
    pub fn idle(&self) -> bool { self.lanes.iter().all(|lane| !lane.open && lane.phase == Phase::Idle) }
    /// Whether a transfer is in flight.
    pub fn reading(&self) -> bool { self.lanes.iter().any(|lane| lane.open) }
    pub fn place(&self) -> String { format!("{:?}", self.lanes) }
    pub fn step(&mut self, stamps: &Stamps, link: &mut impl Link, stop: bool) -> Result<()> {
        self.base.observe(stamps);
        let cell = self.base.cell;
        if cell.arm == 7 { return Ok(()); }
        for rank in 0..self.lanes.len() { self.lane(rank, stamps, link, stop, &cell)?; }
        Ok(())
    }
    fn lane(&mut self, rank: usize, stamps: &Stamps, link: &mut impl Link, stop: bool, cell: &Cell) -> Result<()> {
        let (forced, copies, lag) = (cell.arm == 8, cell.copies, if cell.arm == 6 { LAG } else { 0 });
        let first = |batch: u64| ((batch % self.orders.batches) as usize) * copies;
        let lane = &mut self.lanes[rank];
        if lane.open {
            if !link.done(rank)? { return Ok(()); }
            lane.open = false;
            let took = now_ns() - lane.since;
            match lane.phase {
                Phase::Idle | Phase::Check(_) => unreachable!("a read without a phase"),
                Phase::Before => {
                    self.heads.push(took);
                    let (done, mut words) = link.heard(rank);
                    words.truncate(copies);
                    lane.phase = Phase::Idle;
                    if forced {
                        if words[0] >> 40 == self.orders.generation && words[0] << 24 != 0 {
                            lane.next = ((words[0] & ((1 << 40) - 1)) - 1) / copies as u64;
                            (lane.seen, lane.phase) = (words, Phase::Data(0));
                        } else { self.polls += 1; }
                    } else if !lane.synced {
                        (lane.next, lane.synced) = (done.saturating_sub(lag), true);
                    } else if words.iter().enumerate().all(|(j, &word)| word == number(self.orders.generation, lane.next * copies as u64 + j as u64)) {
                        (lane.seen, lane.phase) = (words, Phase::Data(0));
                    } else if done > lane.next + lag + 1 || done < lane.next {
                        lane.next = done.saturating_sub(lag);
                        self.resyncs += 1;
                    } else { self.polls += 1; }
                }
                Phase::Data(j) => {
                    self.base.arrived(took, stamps.view().posts == lane.posts);
                    lane.phase = if j + 1 == copies { Phase::After(copies) } else { Phase::Data(j + 1) };
                }
                Phase::After(got) => {
                    self.heads.push(took);
                    let (_, words) = link.heard(rank);
                    lane.same = (0..got).map(|j| words[j] == lane.seen[j]).collect();
                    let same = lane.same.iter().filter(|&&same| same).count() as u64;
                    self.confirmed += same;
                    self.caught += got as u64 - same;
                    lane.finished = true;
                    lane.phase = if cell.verify || lane.next % 2048 == 7 { Phase::Check(got) } else { Phase::Idle };
                }
            }
        }
        let (v, now) = (stamps.view(), now_ns());
        let fits = |ns: u64| self.base.gap_ns > 0 && v.gap() && now + ns <= v.land_ns + self.base.gap_ns;
        let lane = &mut self.lanes[rank];
        if let Phase::Check(got) = lane.phase {
            // After the gap: copying from the card and summing takes longer than a read.
            // Bounded by the clock: no wave follows the last gap of a cell.
            if !forced && !stop && v.gap() && v.lands == lane.lands && now <= v.land_ns + self.base.gap_ns { return Ok(()); }
            for j in 0..got {
                self.checked += 1;
                if !link.genuine(rank, j * cell.chunk, cell.chunk, unit_of(lane.next), j * cell.chunk)? {
                    if lane.same[j] { self.wrong_confirmed += 1 } else { self.wrong_caught += 1 }
                }
            }
            lane.phase = Phase::Idle;
            return Ok(());
        }
        if let Phase::Data(j) = lane.phase {
            if !forced && !(v.lands == lane.lands && fits(self.base.chunk_ns)) {
                self.dropped += (copies - j) as u64;
                lane.phase = if j == 0 { lane.finished = true; Phase::Idle } else { Phase::After(j) };
            }
        }
        match lane.phase {
            Phase::Idle => {
                if v.lands != lane.lands {
                    // The Spark copies one batch per landing.
                    lane.next += v.lands - lane.lands;
                    (lane.lands, lane.finished) = (v.lands, false);
                }
                // The forced case rests once the waves have stopped, so that the next cell can start.
                if forced && now.saturating_sub(v.post_ns.max(v.land_ns)) > 10_000_000 { return Ok(()); }
                if stop || !(forced || (!lane.finished && fits(HEAD_NS + self.base.chunk_ns))) { return Ok(()); }
                link.head(rank, if forced { 0 } else { first(lane.next) }, copies)?;
                lane.phase = Phase::Before;
            }
            Phase::Data(j) => link.data(rank, (first(lane.next) + j) * cell.chunk, j * cell.chunk, cell.chunk)?,
            Phase::After(_) => link.head(rank, first(lane.next), copies)?,
            Phase::Before | Phase::Check(_) => unreachable!("handled above"),
        }
        (lane.open, lane.since, lane.posts) = (true, now, v.posts);
        Ok(())
    }
    pub fn report(&self) -> serde_json::Value {
        let mut report = self.base.report(0);
        report["ring"] = serde_json::json!({ "copies": self.base.cell.copies, "batches": self.orders.batches, "slots_confirmed": self.confirmed,
            "slots_caught": self.caught, "slots_checked": self.checked, "wrong_bytes_confirmed": self.wrong_confirmed,
            "wrong_bytes_caught": self.wrong_caught, "slots_dropped": self.dropped, "polls_not_ready": self.polls, "resyncs": self.resyncs,
            "head_ns": {"p50": quantile(&self.heads, 0.5), "p99": quantile(&self.heads, 0.99)} });
        report
    }
}
