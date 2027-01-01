//! Expert pull (#1518), the card's side: brings the bytes the Sparks hold for one expert into
//! card memory, in the gaps between Spark waves and while the server is idle. The Sparks' side
//! and the ring are in `pull_ring.rs`.
//!
//! [`Puller`] is the schedule, driven with a look at the clock and the wave stamps, so the CPU
//! tests run it without threads. Rules it keeps:
//! - A transfer starts only in a gap (no wave posted and not landed) and only if it is expected
//!   to end before the next post, going by the last gaps after the same layer, or after the server
//!   has been idle for [`IDLE_AFTER_NS`].
//!   Nothing starts once a wave is posted (or, when idle, once a job reached the wave worker).
//!   This is a best effort, not a guarantee: the wave worker takes no lock for it. Clock and
//!   stamps are looked at again right before each post, and nothing is posted if a job was
//!   queued or a wave posted since the pass began. A wave that goes out between that look and
//!   the post still meets the transfer; that is seen when the transfer completes (`late`,
//!   `idle_late`) and, in a gap, halves the allowance.
//! - One transfer per Spark at a time, each started only after the previous one's completion
//!   was seen. At most [`READERS`] Sparks and one card per gap.
//! - A piece counts only if its slot number is the same before and after all its reads.
//!   Each chunk needs its own gap check, port credit, completion and deadline.
//! - A slot is acknowledged only when no read from it is open.
//! - Every transfer has a deadline, counted from the first pass that finds it open. Past it the
//!   tickets that wait for that Spark end, and the Spark gets nothing new until the transfer is
//!   in; a ticket's range stays its own while a read into it is open. Only a transfer that stays
//!   open for [`LINK_DEADLINE_NS`] takes the connections down.
//! - A ticket ends after enough chances without progress.
use super::pull_ring::{self as ring, PIECE, QUEUE, SLOTS};
use anyhow::Result;
use cuteafd_transport::remote_arena::port_budget::TURN_AFTER;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::Arc;

/// Tickets open at a time.
pub const PLACES: usize = 64;
/// Sparks read in one gap (#835: four and more stalled the port).
pub const READERS: usize = 3;
pub const MAX_RANKS: usize = cuteafd_core::MAX_SPARK_WORLD;
/// Cards with an area.
pub const CARDS: usize = 2;
/// The reason given to the connections at an orderly stop.
pub const STOP: &str = "the expert pull transport stops";
/// A status read, measured in the probe.
const HEAD_NS: u64 = 6_000;
/// 11.7 GB/s on one Spark link (#460), until pieces were timed.
const FIRST_PIECE_NS: u64 = (PIECE as u64 * 10) / 117 + 10_000;
/// How long a transfer may be open before the tickets that wait for its Spark end.
pub const READ_DEADLINE_NS: u64 = 20_000_000;
/// How long before the connections count as lost. Longer than the queue pair's own retries
/// (timeout 14 and 7 retries in `native/shared/src/remote_arena.cc`: 0.54 s by the standard's
/// formula), so the network card reports a dead Spark first. Not measured.
pub const LINK_DEADLINE_NS: u64 = 5_000_000_000;
/// Without an outstanding job for this long the server counts as idle.
pub const IDLE_AFTER_NS: u64 = 2_000_000;
pub const STALL_GAPS: u32 = 256;
pub const STALL_IDLE_NS: u64 = 1_000_000_000;
pub const STARVE_NS: u64 = 30_000_000_000;
/// Maximum time a persistently refused non-draining card stays sticky before yielding.
const REFUSAL_STICKY_NS: u64 = 2 * TURN_AFTER.as_nanos() as u64;
/// From this many gaps after a place on, the shortest but one of the last 64 bounds the next one there.
const PLACE_KNOWN: usize = 8;
/// How long a Spark with nothing ready is left alone while idle.
const REST_NS: u64 = 20_000;
/// The share of the expected round trip the thread sleeps through after a post (the wave worker's share).
const SLEEP_SHARE: f64 = 0.7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertKey { pub layer: u32, pub expert: u32 }
/// One Spark's part of an expert, in that Spark's resident layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Share { pub rank: u8, pub bytes: u32 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket { place: u8, serial: u64 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure { Link, Stalled, Starved, Mismatch }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State { Queued, Ordered, Landing, Complete, Cancelling, Cancelled, Failed(Failure), Closed }
impl State {
    /// The transport will never write the ticket's range again.
    pub fn ended(self) -> bool { matches!(self, Self::Complete | Self::Cancelled | Self::Failed(_)) }
    fn code(self) -> u64 {
        match self {
            Self::Queued => 1, Self::Ordered => 2, Self::Landing => 3, Self::Complete => 4, Self::Cancelling => 5, Self::Cancelled => 6,
            Self::Failed(Failure::Link) => 7, Self::Failed(Failure::Stalled) => 8, Self::Failed(Failure::Starved) => 9,
            Self::Failed(Failure::Mismatch) => 10, Self::Closed => 0,
        }
    }
    fn of(code: u64) -> Self {
        match code {
            1 => Self::Queued, 2 => Self::Ordered, 3 => Self::Landing, 4 => Self::Complete, 5 => Self::Cancelling, 6 => Self::Cancelled,
            7 => Self::Failed(Failure::Link), 8 => Self::Failed(Failure::Stalled), 9 => Self::Failed(Failure::Starved),
            10 => Self::Failed(Failure::Mismatch), _ => Self::Closed,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PullError {
    #[error("the expert pull transport is down")]
    Down,
    #[error("no Spark holds expert {} of layer {}", .0.expert, .0.layer)]
    Unknown(ExpertKey),
    #[error("the range lies outside the card's area or overlaps an open ticket")]
    Range,
    #[error("{PLACES} tickets are open")]
    Full,
}

/// Nanoseconds on the process clock that the stamps and the schedule share.
pub fn now_ns() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// The wave worker's stamps: a job reached it, a wave is about to be posted, a wave landed.
#[derive(Default)]
pub struct Stamps { queued: AtomicU64, posts: AtomicU64, lands: AtomicU64, post_ns: AtomicU64, land_ns: AtomicU64, place: AtomicU64 }
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct View { pub queued: u64, pub posts: u64, pub lands: u64, pub post_ns: u64, pub land_ns: u64,
    /// The place in the step of the wave posted last; in a gap, of the wave the gap follows.
    pub place: u64 }
impl View {
    /// No wave is posted and not landed.
    pub fn gap(&self) -> bool { self.posts == self.lands }
    /// No job is outstanding at all.
    pub fn idle(&self) -> bool { self.queued == self.lands }
}
impl Stamps {
    pub fn queued(&self) { self.queued.fetch_add(1, Release); }
    pub fn posting(&self, now_ns: u64) { self.post_ns.store(now_ns, Release); self.posts.fetch_add(1, Release); }
    /// Which wave was just posted: how long the gap after it lasts depends on what the card does between
    /// this layer and the next one, and on the kind of wave.
    pub fn at(&self, layer: u32, prefill: bool) { self.place.store(u64::from(layer) << 1 | u64::from(prefill), Release); }
    pub fn landed(&self, now_ns: u64) -> u64 { self.land_ns.store(now_ns, Release); self.lands.fetch_add(1, Release) + 1 }
    /// A worker starts: what the last one left outstanding will never land.
    pub fn restart(&self, now_ns: u64) {
        let queued = self.queued.load(Acquire);
        self.land_ns.store(now_ns, Relaxed);
        self.posts.store(queued, Release);
        self.lands.store(queued, Release);
    }
    /// Read so that a wave in between can only make the view look busier than it is.
    pub fn view(&self) -> View {
        loop {
            let (lands, place, posts, queued) = (self.lands.load(Acquire), self.place.load(Acquire), self.posts.load(Acquire), self.queued.load(Acquire));
            let view = View { queued, posts, lands, post_ns: self.post_ns.load(Acquire), land_ns: self.land_ns.load(Acquire), place };
            // Was a wave posted meanwhile? Its place and its landing do not belong to the post before it: look again.
            if self.posts.load(Acquire) == posts { return view; }
        }
    }
}

/// What both sides of the seam see of the tickets.
pub struct Board { places: [AtomicU64; PLACES], ended_ns: [AtomicU64; PLACES], finished: AtomicU64, down: AtomicBool, wake: Arc<tokio::sync::Notify> }
impl Default for Board {
    fn default() -> Self { Self { places: std::array::from_fn(|_| AtomicU64::new(0)), ended_ns: std::array::from_fn(|_| AtomicU64::new(0)), finished: AtomicU64::new(0), down: AtomicBool::new(false), wake: Arc::default() } }
}
impl Board {
    pub fn state(&self, ticket: Ticket) -> State {
        let word = self.places[ticket.place as usize].load(Acquire);
        if word >> 8 == ticket.serial { State::of(word & 0xff) } else { State::Closed }
    }
    pub fn finished(&self) -> u64 { self.finished.load(Acquire) }
    /// Rings when a ticket ends or is being cancelled.
    pub fn wake(&self) -> Arc<tokio::sync::Notify> { Arc::clone(&self.wake) }
    /// When an ended ticket that is not closed yet reached its end.
    pub fn ended_ns(&self, ticket: Ticket) -> u64 { self.ended_ns[ticket.place as usize].load(Relaxed) }
    pub fn down(&self) -> bool { self.down.load(Acquire) }
    /// Moves an open ticket on; a closed or ended one stays as it is.
    fn set(&self, ticket: Ticket, state: State) {
        let place = &self.places[ticket.place as usize];
        let word = place.load(Acquire);
        // States only move forward: a later rank's first order does not take `Landing` back.
        if word >> 8 != ticket.serial || State::of(word & 0xff).ended() || state.code() <= word & 0xff { return; }
        if state.ended() { self.ended_ns[ticket.place as usize].store(now_ns(), Relaxed); }
        place.store(ticket.serial << 8 | state.code(), Release);
        if state.ended() { self.finished.fetch_add(1, Release); }
        // `Cancelling` too: after a link that failed without a proven drain it is a ticket's last state.
        if state.ended() || state == State::Cancelling { self.wake.notify_one(); }
    }
    /// A free place for `serial`, taken in state `Queued`.
    pub fn open(&self, serial: u64) -> Option<Ticket> {
        (0..PLACES).find(|&place| self.places[place].compare_exchange(0, serial << 8 | State::Queued.code(), AcqRel, Acquire).is_ok())
            .map(|place| Ticket { place: place as u8, serial })
    }
    /// Gives an ended ticket's place back; anything else is left alone.
    pub fn close(&self, ticket: Ticket) {
        let place = &self.places[ticket.place as usize];
        let word = place.load(Acquire);
        if word >> 8 == ticket.serial && State::of(word & 0xff).ended() { let _ = place.compare_exchange(word, 0, AcqRel, Acquire); }
    }
}

/// One transfer to or from a Spark's export arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `count` words of the orders page from word `index` on.
    Write { index: usize, words: [u64; 3], count: usize },
    /// The first `HEAD_WORDS` of the status page, into the rank's host words.
    Head,
    /// `bytes` of slot `slot` to `offset` of `card`'s area.
    Data { slot: usize, bytes: usize, card: u8, offset: u64 },
}
/// The connections to the Sparks; one transfer per rank at a time.
pub trait Link {
    fn ranks(&self) -> usize;
    /// Starts `op` on `rank`, or says `false` when the port's budget gives no credit now.
    /// `card` is the card of the round, which the port counts the transfer for.
    fn start(&mut self, rank: usize, op: Op, card: u8) -> Result<bool>;
    /// Starts one transfer, returning the number of data bytes posted (zero for control),
    /// or `None` when denied. A port may split a piece, resuming at `from` in both buffers.
    /// Links without a port budget always take a whole piece.
    fn start_chunk(&mut self, rank: usize, op: Op, card: u8, from: usize) -> Result<Option<usize>> {
        anyhow::ensure!(from == 0, "Spark rank {rank}: whole-piece link cannot resume at byte {from}");
        let data = match op { Op::Data { bytes, .. } => bytes, _ => 0 };
        Ok(self.start(rank, op, card)?.then_some(data))
    }
    /// Whether the rank's transfer has completed. Never blocks.
    fn done(&mut self, rank: usize) -> Result<bool>;
    /// Optional swap trace and the pressure at this rank's last data read grant.
    fn read_trace(&mut self, _rank: usize) -> Option<(&mut super::cache::trace::Reads, u8)> { None }
    /// Word `index` of the status words the rank's last `Head` brought.
    fn head(&self, rank: usize, index: usize) -> u64;
    /// Takes every connection down. `true` only if it is proven that no transfer is open any more.
    fn fail(&mut self, reason: &str) -> bool;
    /// Whether a ticket for `card` is open: the link announces that to the port's budget.
    fn wants(&mut self, _card: u8, _wanted: bool) {}
    /// Whether the schedule is asking the port for reads on `card`. Announced only for the
    /// round's active card so two cards inside one schedule do not deadlock against
    /// `PortBudget::device_turn` (#1764).
    fn wants_read(&mut self, _card: u8, _wanted: bool) {}
    /// Whether `card`'s device is draining on the port budget.
    fn draining(&self, _card: u8) -> bool { false }
    /// The state of the rank's connection and of the port, for the log of a late transfer.
    fn report(&self, _rank: usize) -> String { String::new() }
}

#[derive(Debug, Clone, Copy)]
struct Order { ticket: Ticket, key: ExpertKey, card: u8, offset: u64, bytes: u64, live: bool, sequence: Option<u64>, cancel_sent: bool, next: u64 }
#[derive(Debug, Clone, Copy)]
struct Planned { n: u64, number: u64, ticket: Ticket, bytes: usize, offset: u64, card: u8 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase { Rest, Write, Before, Data, After }
/// A transfer that is out: the clock of the pass that started it and of the first pass that
/// found it open, the posts at its start, whether it started in a gap, the longest time
/// between two passes while it was open, and whether it passed its deadline.
#[derive(Debug, Clone, Copy)]
struct Out { started: u64, seen: Option<u64>, posts: u64, in_gap: bool, pass_ns: u64, overdue: bool, data: usize }
struct Rank {
    orders: VecDeque<Order>,
    writes: VecDeque<Op>,
    submitted: u64, finished: u64, ready: u64, acknowledged: u64, written: u64,
    phase: Phase,
    open: Option<Out>,
    plan: Vec<Planned>,
    read: usize,
    /// Completed bytes of `plan[read]`. A partial piece keeps its slot across gaps.
    partial: usize,
    /// The landing this rank was last served after, and until when it rests while idle.
    served: Option<u64>,
    rest_until: u64,
}
impl Rank {
    fn new() -> Self {
        Self { orders: VecDeque::new(), writes: VecDeque::new(), submitted: 0, finished: 0, ready: 0, acknowledged: 0, written: 0,
            phase: Phase::Rest, open: None, plan: Vec::with_capacity(ring::BATCH), read: 0, partial: 0, served: None, rest_until: 0 }
    }
    fn wants(&self) -> bool { !self.writes.is_empty() || !self.orders.is_empty() || self.acknowledged < self.ready || self.acknowledged != self.written }
    /// The card of the oldest order that still waits for pieces.
    fn card(&self) -> Option<u8> { self.orders.iter().find(|order| order.live).map(|order| order.card) }
}
struct Open { ticket: Ticket, card: u8, shares: usize, ending: Option<State>, progress_ns: u64, chances: u32, idle_ns: u64, landed: bool }

/// What the thread does until the next step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Next { Spin, Sleep(u64), Park }

/// Last values of something timed, at most 64.
#[derive(Default)]
struct Recent(VecDeque<u64>);
impl Recent {
    fn push(&mut self, value: u64) { if self.0.len() == 64 { self.0.pop_front(); } self.0.push_back(value); }
    /// The second shortest: one freak value does not count.
    fn shortest_but_one(&self) -> u64 {
        let (mut first, mut second) = (u64::MAX, u64::MAX);
        for &value in &self.0 {
            if value < first { (first, second) = (value, first); } else { second = second.min(value); }
        }
        if self.0.len() < 2 { 0 } else { second }
    }
    fn quantile(&self, q: f64) -> u64 {
        let mut sorted: Vec<u64> = self.0.iter().copied().collect();
        sorted.sort_unstable();
        sorted.get(((sorted.len() as f64 * q) as usize).min(sorted.len().saturating_sub(1))).copied().unwrap_or(0)
    }
}

/// Counters for the log and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts { pub pieces: u64, pub discarded: u64, pub skipped: u64, pub late: u64, pub idle_late: u64, pub refused: u64,
    /// The most gaps in a row, and the longest idle time, that any ticket went without a piece.
    pub most_gaps: u64, pub longest_idle_ns: u64,
    /// Transfers that were open past [`READ_DEADLINE_NS`].
    pub overdue: u64,
    /// Transfers that went out that long after the clock of their pass: the thread was kept from running in between.
    pub paused: u64,
    /// The longest time between two passes of the thread, beyond what it had asked to sleep.
    pub longest_pass_ns: u64 }
impl Counts {
    pub const FIELDS: usize = 11;
    pub fn array(self) -> [u64; Self::FIELDS] {
        [self.pieces, self.discarded, self.skipped, self.late, self.idle_late, self.refused, self.most_gaps, self.longest_idle_ns, self.overdue, self.paused, self.longest_pass_ns]
    }
    pub fn of([pieces, discarded, skipped, late, idle_late, refused, most_gaps, longest_idle_ns, overdue, paused, longest_pass_ns]: [u64; Self::FIELDS]) -> Self {
        Self { pieces, discarded, skipped, late, idle_late, refused, most_gaps, longest_idle_ns, overdue, paused, longest_pass_ns }
    }
}

pub struct Puller<L: Link> {
    pub link: L,
    board: Arc<Board>,
    ranks: Vec<Rank>,
    open: Vec<Open>,
    seen: View,
    /// The last gaps, and the last ones after each place of the step.
    gaps: Recent,
    places: BTreeMap<u64, Recent>,
    pieces: Recent,
    /// How long the current gap lasts at least, as far as is known; 0 while nothing is.
    gap_ns: u64,
    piece_ns: u64,
    /// The last waves' round trips, and how long the next one lasts at least; 0 while nothing is known.
    trips: Recent,
    round_trip_ns: u64,
    /// The last landing was seen only with the next wave out.
    overslept: bool,
    /// Pieces per Spark and gap, and gaps since it was last lowered.
    allowance: usize,
    clean: u32,
    /// Gaps closed to reads since the last read in a gap or the last new start: the allowance was 0, or the piece
    /// time kept a ready piece out. Other gaps, such as those without a ready piece, neither count nor end the count.
    dry: u32,
    /// In the current gap: a piece was ready and the piece time kept it from being read; a piece was read.
    kept: bool,
    started: bool,
    /// Ranks and card of the current round, and where the next round's choice starts.
    chosen: [bool; MAX_RANKS],
    card: Option<u8>,
    last_card: u8,
    rotor: usize,
    round: Option<u64>,
    idle_since: u64,
    idle_tick_ns: u64,
    /// What `Link::wants` and `Link::wants_read` were last told per card.
    wanted: [bool; CARDS],
    wanted_read: [bool; CARDS],
    /// Whether the current round started or was refused a read on `self.card`.
    /// When refused without starting any read, `choose` keeps `self.card` for up to
    /// `REFUSAL_STICKY_NS` (`2 * TURN_AFTER`) unless draining so `Waiting.since` ages
    /// to `PortBudget::TURN_AFTER` instead of resetting every pass.
    card_served: bool,
    card_refused: bool,
    card_refused_since: Option<u64>,
    /// Set when a rank finishes `Phase::After` while idle and another non-draining card is
    /// waiting, so `Phase::Rest` ranks yield back to `choose()` after the current batch.
    idle_yield: bool,
    /// The last pass: its clock and what it asked for. And how long this pass came after it,
    /// beyond a sleep it asked for.
    last: Option<(u64, Next)>,
    pass_ns: u64,
    pub counts: Counts,
}

impl<L: Link> Puller<L> {
    pub fn new(link: L, board: Arc<Board>, view: View) -> Self {
        let ranks = (0..link.ranks()).map(|_| Rank::new()).collect();
        Self { link, board, ranks, open: Vec::new(), seen: view, gaps: Recent::default(), places: BTreeMap::new(), pieces: Recent::default(), gap_ns: 0,
            piece_ns: FIRST_PIECE_NS, trips: Recent::default(), round_trip_ns: 0, overslept: false, allowance: ring::BATCH, clean: 0, dry: 0, kept: false, started: false, chosen: [false; MAX_RANKS], card: None,
            last_card: 0, rotor: 0, round: None, idle_since: 0, idle_tick_ns: 0, wanted: [false; CARDS], wanted_read: [false; CARDS],
            card_served: false, card_refused: false, card_refused_since: None, idle_yield: false, last: None, pass_ns: 0, counts: Counts::default() }
    }
    pub fn allowance(&self) -> usize { self.allowance }
    /// For the swap trace: the counters, and what the schedule goes by at the moment. `places` counts every layer and
    /// phase (prefill or decode) with a gap seen so far, also those with fewer than `PLACE_KNOWN`, which go by the common bound.
    pub fn record(&self, now: u64) -> serde_json::Value {
        let c = &self.counts;
        serde_json::json!({"type": "pull", "ns": now, "pieces": c.pieces, "discarded": c.discarded, "skipped": c.skipped, "late": c.late,
            "idle_late": c.idle_late, "refused": c.refused, "overdue": c.overdue, "paused": c.paused, "most_gaps": c.most_gaps,
            "longest_pass_us": c.longest_pass_ns / 1_000, "allowance": self.allowance, "places": self.places.len(), "gap_us": self.gap_ns / 1_000,
            "piece_us": self.piece_ns / 1_000, "round_trip_us": self.round_trip_ns / 1_000})
    }

    /// Takes a ticket the board already holds as `Queued`: one order per share, the shares back to back from `offset`.
    pub fn request(&mut self, ticket: Ticket, key: ExpertKey, card: u8, offset: u64, shares: &[Share], now: u64) {
        if self.board.down() { return self.board.set(ticket, State::Failed(Failure::Link)); }
        let mut at = offset;
        for share in shares {
            self.ranks[share.rank as usize].orders.push_back(Order { ticket, key, card, offset: at, bytes: u64::from(share.bytes), live: true,
                sequence: None, cancel_sent: false, next: 0 });
            at += u64::from(share.bytes);
        }
        self.open.push(Open { ticket, card, shares: shares.len(), ending: None, progress_ns: now, chances: 0, idle_ns: 0, landed: false });
    }
    /// Cancel from the seam: any state, any number of times.
    pub fn cancel(&mut self, ticket: Ticket) { self.end(ticket, State::Cancelled); }

    /// Starts a ticket's end: its orders stop, and it reaches `state` once no read into its range is open.
    fn end(&mut self, ticket: Ticket, state: State) {
        let Some(open) = self.open.iter_mut().find(|open| open.ticket == ticket) else { return };
        if open.ending.is_some() { return; }
        open.ending = Some(state);
        self.board.set(ticket, State::Cancelling);
        for rank in &mut self.ranks {
            // An order the Spark never saw is forgotten; one it has is cancelled there.
            rank.orders.retain(|order| order.ticket != ticket || order.sequence.is_some());
            for order in rank.orders.iter_mut().filter(|order| order.ticket == ticket) { order.live = false; }
        }
    }
    /// Ends tickets whose range no read is open into.
    fn settle(&mut self) {
        let ranks = &self.ranks;
        let reading = |ticket: Ticket| ranks.iter().any(|rank| rank.phase == Phase::Data && rank.open.is_some()
            && rank.plan.get(rank.read).is_some_and(|planned| planned.ticket == ticket));
        let board = &self.board;
        self.open.retain(|open| match open.ending {
            Some(state) if !reading(open.ticket) => { board.set(open.ticket, state); false }
            _ => true,
        });
    }

    fn idle(&self, now: u64, v: &View) -> bool { v.idle() && now >= v.land_ns + IDLE_AFTER_NS }
    /// Whether a transfer of about `ns` may start now.
    fn may_start(&self, now: u64, v: &View, ns: u64) -> bool {
        self.idle(now, v) || (v.gap() && self.gap_ns > 0 && now + ns <= v.land_ns + self.gap_ns)
    }

    /// Takes in what the waves did since the last step.
    fn observe(&mut self, now: u64, v: View) {
        if v.posts == self.seen.posts + 1 && self.seen.gap() {
            let gap = v.post_ns.saturating_sub(self.seen.land_ns);
            // Neither a pause of idle length nor the time before the first landing is a gap between waves.
            if gap < IDLE_AFTER_NS && self.seen.lands > 0 {
                self.gaps.push(gap);
                self.places.entry(self.seen.place).or_default().push(gap);
            }
            // Only a read gives a new piece time. After a slow spell the old one could keep every gap closed for good.
            let (kept, started) = (std::mem::take(&mut self.kept), std::mem::take(&mut self.started));
            if started { self.dry = 0; } else if self.allowance == 0 || kept {
                self.dry += 1;
                // Sixteen closed gaps, not always in a row: try again, judging by piece times from then on.
                if self.dry >= 16 { (self.allowance, self.dry, self.piece_ns) = (self.allowance.max(1), 0, FIRST_PIECE_NS); self.pieces.0.clear(); }
            }
            self.clean += 1;
            if self.clean >= 64 && self.allowance > 0 && self.allowance < ring::BATCH { (self.allowance, self.clean) = (self.allowance + 1, 0); }
        }
        if v.lands != self.seen.lands {
            // Gaps differ several times over between the layers of a step, and little from step to step after
            // the same layer. One bound for all would be the shortest layer's, which a piece hardly fits.
            self.gap_ns = match self.places.get(&v.place) {
                Some(place) if place.0.len() >= PLACE_KNOWN => place.shortest_but_one(),
                _ if self.gaps.0.len() >= 32 => self.gaps.quantile(0.05),
                _ => 0,
            };
        }
        // Then the thread stays awake until this wave lands and gives a sample. Otherwise a sleep that is too long
        // could end inside a wave every time.
        if v.lands != self.seen.lands { self.overslept = !v.gap(); }
        if v.lands != self.seen.lands && v.gap() && v.land_ns > v.post_ns {
            // Both stamps are the last wave's, however many the thread slept through: a value too long must not
            // keep itself up. And not the mean: a prefill wave lasts as long as many decode waves with their gaps.
            self.trips.push(v.land_ns - v.post_ns);
            self.round_trip_ns = self.trips.shortest_but_one();
        }
        if self.idle(now, &v) {
            if self.idle_since == 0 {
                self.idle_since = now;
                self.idle_tick_ns = now;
            }
        } else {
            self.idle_since = 0;
            self.idle_tick_ns = 0;
        }
        self.seen = v;
    }

    fn has_non_draining_card(&self) -> bool {
        self.ranks.iter().filter_map(Rank::card).any(|card| !self.link.draining(card))
    }

    /// Whether `self.card` should be released: either it is draining, or reads on it have been
    /// persistently refused for `REFUSAL_STICKY_NS` while another non-draining card is waiting.
    fn should_release_card(&self, now: u64) -> bool {
        let Some(card) = self.card else { return false };
        if self.link.draining(card) {
            return true;
        }
        self.card_refused_since.is_some_and(|since| now.saturating_sub(since) >= REFUSAL_STICKY_NS)
            && self.ranks.iter().filter_map(Rank::card).any(|other| other != card && !self.link.draining(other))
    }

    /// Drops an unconfirmed `Phase::Data` plan on `rank` when it targets `self.card` and no
    /// transfer is in flight.
    /// Safe on the Spark protocol (`pull_ring.rs`): `me.acknowledged`, `me.written`, `order.next`,
    /// and `open.shares` only advance in `confirmed()` after `Phase::After` (`Op::Head`).
    fn abandon_rank_data(&mut self, rank: usize) {
        let me = &mut self.ranks[rank];
        let for_active_card = me.plan.first().is_some_and(|p| Some(p.card) == self.card)
            || (me.plan.is_empty() && me.card() == self.card);
        if for_active_card && me.phase == Phase::Data && me.open.is_none() {
            me.plan.clear();
            me.read = 0;
            me.partial = 0;
            me.phase = Phase::Rest;
        }
    }

    /// Chooses the ranks and the card of a round: a new gap, or the next pass while idle.
    fn choose(&mut self, now: u64, v: &View) {
        let idle = self.idle(now, v);
        if !idle { self.idle_yield = false; }
        let release = self.should_release_card(now);
        if release {
            for rank in 0..self.ranks.len() {
                self.abandon_rank_data(rank);
            }
        }
        if !release && self.round == Some(v.lands) && !idle { return; }
        if self.ranks.iter().any(|rank| rank.phase != Phase::Rest) { return; }
        self.idle_yield = false;
        if self.round != Some(v.lands) || idle {
            // What the last round gave its tickets: a chance in a gap, or idle time on the active
            // non-draining card (draining cards remain bounded by `STARVE_NS`).
            let prev_tick = if idle { std::mem::replace(&mut self.idle_tick_ns, now) } else { 0 };
            let draining = |card: u8| self.link.draining(card);
            for open in &mut self.open {
                if std::mem::take(&mut open.landed) { (open.chances, open.idle_ns) = (0, 0); }
                else if idle && self.card == Some(open.card) && !draining(open.card) {
                    if prev_tick != 0 {
                        open.idle_ns = open.idle_ns.saturating_add(now.saturating_sub(prev_tick.max(open.progress_ns)));
                    }
                }
                else if !idle && self.round.is_some() && self.card == Some(open.card) { open.chances += 1; }
                (self.counts.most_gaps, self.counts.longest_idle_ns) = (self.counts.most_gaps.max(u64::from(open.chances)), self.counts.longest_idle_ns.max(open.idle_ns));
            }
        }
        let prev_card = self.card;
        let cards: Vec<u8> = self.ranks.iter().filter_map(Rank::card).collect();
        let draining = |card: u8| self.link.draining(card);
        let awake: Vec<u8> = if idle && !release {
            self.ranks.iter().filter(|rank| now >= rank.rest_until).filter_map(Rank::card).collect()
        } else {
            Vec::new()
        };
        if idle && !release && self.card.is_some() && !cards.is_empty() && awake.is_empty()
            && self.ranks.iter().filter(|rank| rank.wants()).all(|rank| now < rank.rest_until)
        {
            return;
        }
        self.round = Some(v.lands);
        let pick_from = if !awake.is_empty() { &awake } else { &cards };
        let sticky = self.card_refused
            && !self.card_served
            && self.card_refused_since.is_some_and(|since| now.saturating_sub(since) < REFUSAL_STICKY_NS)
            && self.card.is_some_and(|card| cards.contains(&card) && !draining(card));
        self.card = if sticky {
            self.card
        } else {
            pick_from.iter().copied().find(|&card| !draining(card) && card != self.last_card)
                .or_else(|| pick_from.iter().copied().find(|&card| !draining(card)))
                .or_else(|| cards.iter().copied().find(|&card| !draining(card) && card != self.last_card))
                .or_else(|| cards.iter().copied().find(|&card| !draining(card)))
                .or_else(|| cards.iter().copied().find(|&card| card != self.last_card))
                .or_else(|| cards.first().copied())
        };
        if self.card != prev_card || self.card_served || self.card.is_some_and(draining) {
            (self.card_served, self.card_refused, self.card_refused_since) = (false, false, None);
        }
        if let Some(card) = self.card { self.last_card = card; }
        self.chosen = [false; MAX_RANKS];
        let count = self.ranks.len();
        let mut taken = 0;
        for i in 0..count {
            let rank = (self.rotor + i) % count;
            if taken < READERS && self.ranks[rank].wants() { self.chosen[rank] = true; taken += 1; }
        }
        self.rotor = (self.rotor + 1) % count.max(1);
        for rank in &mut self.ranks { rank.served = None; }
    }

    /// One pass over tickets and ranks.
    ///
    /// `look` gives the clock and the wave stamps: once for the pass, and again right before each post.
    pub fn step(&mut self, look: &mut dyn FnMut() -> (u64, View)) -> Next {
        let (now, v) = look();
        self.pass_ns = match self.last {
            Some((at, Next::Spin)) => now.saturating_sub(at),
            Some((at, Next::Sleep(ns))) => now.saturating_sub(at).saturating_sub(ns),
            _ => 0,
        };
        self.counts.longest_pass_ns = self.counts.longest_pass_ns.max(self.pass_ns);
        let next = self.pass(now, v, look);
        self.last = Some((now, next));
        next
    }

    fn pass(&mut self, now: u64, v: View, look: &mut dyn FnMut() -> (u64, View)) -> Next {
        if self.board.down() { return Next::Park; }
        self.observe(now, v);
        for i in 0..self.open.len() {
            let (ticket, ending) = (self.open[i].ticket, self.open[i].ending);
            if ending.is_some() { continue; }
            let failure = if self.open[i].chances >= STALL_GAPS || self.open[i].idle_ns >= STALL_IDLE_NS { Failure::Stalled }
                else if now.saturating_sub(self.open[i].progress_ns) >= STARVE_NS { Failure::Starved } else { continue };
            self.log_stalled(i, failure, now, &v);
            self.end(ticket, State::Failed(failure));
        }
        self.choose(now, &v);
        self.sync_wants();
        for rank in 0..self.ranks.len() {
            if let Err(error) = self.lane(rank, now, &v, look) {
                self.down(&format!("{error:#}"));
                return Next::Park;
            }
        }
        self.settle();
        self.sync_wants();
        if self.open.is_empty() && self.ranks.iter().all(|rank| rank.phase == Phase::Rest && !rank.wants()) { return Next::Park; }
        if self.ranks.iter().any(|rank| rank.open.is_some()) { return Next::Spin; }
        if !v.gap() {
            // A wave is out: sleep through the early part of its round trip.
            let wake = v.post_ns + (SLEEP_SHARE * self.round_trip_ns as f64) as u64;
            return if now + REST_NS < wake && !self.overslept { Next::Sleep((wake - now).min(100_000_000)) } else { Next::Spin };
        }
        if self.idle(now, &v) {
            // A Spark without work has no rest to end.
            let rest = self.ranks.iter().filter(|rank| rank.wants()).map(|rank| rank.rest_until).min().unwrap_or(0);
            return if rest > now { Next::Sleep(rest - now) } else { Next::Spin };
        }
        // In a gap the next landing or the idle mark is near; past the gap's bound there is nothing to do until then.
        if v.idle() && now > v.land_ns + self.gap_ns.max(100_000) { return Next::Sleep(REST_NS.min(v.land_ns + IDLE_AFTER_NS - now).max(1)); }
        Next::Spin
    }

    fn sync_wants(&mut self) {
        for card in 0..CARDS {
            let wanted = self.open.iter().any(|open| open.card as usize == card);
            if std::mem::replace(&mut self.wanted[card], wanted) != wanted { self.link.wants(card as u8, wanted); }
            let wanted_read = wanted && self.card == Some(card as u8) && !self.link.draining(card as u8);
            if std::mem::replace(&mut self.wanted_read[card], wanted_read) != wanted_read { self.link.wants_read(card as u8, wanted_read); }
        }
    }

    /// Logs where a ticket that made no progress stands: the schedule, then every Spark it waits for.
    fn log_stalled(&self, index: usize, failure: Failure, now: u64, v: &View) {
        let open = &self.open[index];
        tracing::error!(serial = open.ticket.serial, ?failure, card = open.card, shares_left = open.shares, gaps_without_a_piece = open.chances,
            idle_ms_without_a_piece = open.idle_ns / 1_000_000, ms_since_a_piece = now.saturating_sub(open.progress_ns) / 1_000_000,
            idle = self.idle_since != 0, allowance = self.allowance, gap_us = self.gap_ns / 1_000, piece_us = self.piece_ns / 1_000,
            queued = v.queued, posts = v.posts, lands = v.lands, us_since_landing = now.saturating_sub(v.land_ns) / 1_000,
            "expert pull: a ticket made no progress");
        for (rank, me) in self.ranks.iter().enumerate() {
            let Some(order) = me.orders.iter().find(|order| order.ticket == open.ticket) else { continue };
            let numbers: Vec<u64> = (0..SLOTS).map(|slot| self.link.head(rank, ring::NUMBERS + slot)).collect();
            tracing::error!(rank, serial = open.ticket.serial, phase = ?me.phase, transfer_open = me.open.is_some(), chosen = self.chosen[rank],
                order_sequence = ?order.sequence, order_live = order.live, next_piece = order.next, pieces = ring::pieces(order.bytes),
                writes_queued = me.writes.len(), submitted = me.submitted, finished = me.finished, ready = me.ready, acknowledged = me.acknowledged,
                acknowledged_written = me.written, planned = me.plan.len(), read = me.read, resting_us = me.rest_until.saturating_sub(now) / 1_000,
                spark_finished = self.link.head(rank, ring::FINISHED), spark_ready = self.link.head(rank, ring::READY), slot_numbers = ?numbers,
                "expert pull: a Spark the ticket waited for, as last read");
        }
    }

    /// Takes the link down and gives it back, with whether no transfer is open any more.
    pub fn stop(mut self) -> (L, bool) {
        let proven = self.close(STOP);
        (self.link, proven)
    }

    /// The link failed: everything ends, and nothing is free unless the drain is proven.
    fn down(&mut self, reason: &str) {
        let proven = self.close(reason);
        tracing::error!(reason, proven, "expert pull transport is down");
    }

    fn close(&mut self, reason: &str) -> bool {
        let proven = self.link.fail(reason);
        self.board.down.store(true, Release);
        if !proven {
            // Reads may still land: every open ticket stays `Cancelling` for good.
            for open in &self.open { self.board.set(open.ticket, State::Cancelling); }
            return false;
        }
        for open in std::mem::take(&mut self.open) { self.board.set(open.ticket, State::Failed(Failure::Link)); }
        for rank in &mut self.ranks { *rank = Rank::new(); }
        true
    }

    fn ticket(&mut self, ticket: Ticket) -> Option<&mut Open> { self.open.iter_mut().find(|open| open.ticket == ticket) }

    /// Progress of one rank: takes in a completed transfer, then starts the next one if it may.
    fn lane(&mut self, rank: usize, now: u64, v: &View, look: &mut dyn FnMut() -> (u64, View)) -> Result<()> {
        if let Some(mut out) = self.ranks[rank].open {
            if !self.link.done(rank)? {
                // Its age counts from the first pass that finds it open. That pass read its clock when the
                // transfer was out, so time this thread lost between a pass's clock and its post (the clock
                // `started` holds) is never taken for the transfer's.
                if out.seen.is_none() && now.saturating_sub(out.started) >= READ_DEADLINE_NS {
                    self.counts.paused += 1;
                    tracing::warn!(rank, phase = ?self.ranks[rank].phase, us_after_its_pass = now.saturating_sub(out.started) / 1_000,
                        "expert pull: a transfer went out long after its pass's clock, the thread did not run in between");
                }
                let age = now.saturating_sub(*out.seen.get_or_insert(now));
                out.pass_ns = out.pass_ns.max(self.pass_ns);
                let first = age >= READ_DEADLINE_NS && !out.overdue;
                out.overdue |= first;
                self.ranks[rank].open = Some(out);
                if first || age >= LINK_DEADLINE_NS { self.overdue(rank, now, v, out, first); }
                anyhow::ensure!(age < LINK_DEADLINE_NS, "Spark rank {rank}: a transfer is open for more than {} ms", LINK_DEADLINE_NS / 1_000_000);
                return Ok(());
            }
            self.ranks[rank].open = None;
            if out.overdue { tracing::warn!(rank, open_us = now.saturating_sub(out.seen.unwrap_or(out.started)) / 1_000, "expert pull: the late transfer completed"); }
            let (since, posts, in_gap) = (out.started, out.posts, out.in_gap);
            let late = v.posts != posts;
            match self.ranks[rank].phase {
                Phase::Rest => unreachable!("a transfer without a phase"),
                Phase::Write => { self.ranks[rank].writes.pop_front(); self.ranks[rank].phase = Phase::Rest; }
                Phase::Before => self.planned(rank, now),
                Phase::Data => {
                    let me = &mut self.ranks[rank];
                    let bytes = me.plan[me.read].bytes;
                    if let Some((reads, pressure)) = self.link.read_trace(rank) {
                        let (done_ns, done) = look();
                        reads.push((since, done_ns.saturating_sub(since), rank, bytes, me.partial, out.data, in_gap, posts, done.posts, pressure));
                    }
                    me.partial += out.data;
                    if me.partial == bytes { me.read += 1; me.partial = 0; }
                    // Keep the full-read estimate across pressure changes. A chunk understates
                    // recovery cost and a split piece can span unrelated inter-wave waits.
                    if !late && out.data == bytes { self.pieces.push(now - since); if self.pieces.0.len() >= 8 { self.piece_ns = self.pieces.quantile(0.9); } }
                    if late && in_gap {
                        // It was still open when the next wave went out: fewer pieces from now on.
                        self.counts.late += 1;
                        (self.allowance, self.clean, self.dry) = (self.allowance / 2, 0, 0);
                    } else if late { self.counts.idle_late += 1; }
                }
                Phase::After => {
                    self.confirmed(rank, now);
                    // Yield back to `choose()` after confirming an idle batch so another waiting
                    // non-draining card is not starved across an entire queue of orders.
                    if self.idle(now, v)
                        && self.ranks.iter().filter_map(Rank::card).any(|other| Some(other) != self.card && !self.link.draining(other))
                    {
                        self.idle_yield = true;
                        // Fall through so `should_release_card` (and its backoff) still runs;
                        // without release, `confirmed()` left this rank in `Phase::Rest` so the
                        // `self.idle_yield` guard below returns immediately and `choose()` rotates
                        // cards on the next pass once every rank is `Phase::Rest`.
                    }
                }
            }
        }
        if self.should_release_card(now) {
            self.abandon_rank_data(rank);
            if self.card.is_some_and(|card| self.link.draining(card))
                && !self.has_non_draining_card()
                && self.ranks[rank].wants()
                && now >= self.ranks[rank].rest_until
            {
                self.ranks[rank].rest_until = now + REST_NS;
            }
            return Ok(());
        }
        let idle = self.idle(now, v);
        let (phase, read, planned, served, rest_until) = {
            let me = &self.ranks[rank];
            (me.phase, me.read, me.plan.get(me.read).copied(), me.served, me.rest_until)
        };
        if !self.chosen[rank] || (!idle && served == Some(v.lands)) || (idle && ((phase == Phase::Rest && self.idle_yield) || now < rest_until)) { return Ok(()); }
        let wanted = planned.is_some_and(|planned| self.open.iter().any(|open| open.ticket == planned.ticket && open.ending.is_none()));
        // A piece time of the start or below is no slow spell's: starting over would not help.
        self.kept |= phase == Phase::Data && wanted && !idle && v.gap() && self.piece_ns > FIRST_PIECE_NS && !self.may_start(now, v, self.piece_ns);
        // What comes next, and about how long it takes.
        let (op, phase, ns) = match (phase, planned) {
            // Keep a partial piece planned across a wave. The two may_start checks below
            // still gate each chunk, so a short gap does not require restarting the piece.
            (Phase::Data, Some(planned)) if wanted
                && (self.ranks[rank].partial != 0 || self.may_start(now, v, self.piece_ns)) =>
                (Op::Data { slot: (planned.n % SLOTS as u64) as usize, bytes: planned.bytes, card: planned.card, offset: planned.offset },
                    Phase::Data, self.piece_ns),
            (Phase::Data, _) => {
                // Every planned piece is read, time ran out, or the ticket ended: what was read is checked.
                let me = &mut self.ranks[rank];
                me.plan.truncate(read);
                me.partial = 0;
                if read == 0 { (me.phase, me.served) = (Phase::Rest, Some(v.lands)); return Ok(()); }
                (Op::Head, Phase::After, HEAD_NS)
            }
            (Phase::Rest, _) => {
                self.orders(rank);
                let me = &mut self.ranks[rank];
                match me.writes.front() {
                    Some(&write) => (write, Phase::Write, HEAD_NS),
                    None if me.orders.iter().all(|order| order.live)
                        && me.card().is_some_and(|card| Some(card) != self.card) => {
                        // Safe against stranding: `choose()` clears `rank.served` on every card
                        // selection and rotates `self.card` among non-draining cards (falling
                        // back to draining cards once non-draining ones finish).
                        me.served = Some(v.lands);
                        return Ok(());
                    }
                    None if !me.orders.is_empty() || me.acknowledged < me.ready => (Op::Head, Phase::Before, HEAD_NS),
                    None => { me.served = Some(v.lands); return Ok(()); }
                }
            }
            (Phase::Write | Phase::Before | Phase::After, _) => unreachable!("a phase that waits for its transfer"),
        };
        if !self.may_start(now, v, ns) { return Ok(()); }
        // The pass's look is old by now (other Sparks were polled and posted to since): look again,
        // and leave it to the next pass if the waves moved.
        let (now, fresh) = look();
        if (fresh.queued, fresh.posts) != (v.queued, v.posts) || !self.may_start(now, v, ns) { return Ok(()); }
        let is_read = !matches!(op, Op::Write { .. });
        let Some(data) = self.link.start_chunk(rank, op, self.card.unwrap_or(self.last_card), self.ranks[rank].partial)? else {
            self.counts.refused += 1;
            if is_read {
                self.card_refused = true;
                self.card_refused_since.get_or_insert(now);
            }
            return Ok(());
        };
        self.started |= phase == Phase::Data && !idle;
        if is_read {
            self.card_served = true;
            self.card_refused = false;
            self.card_refused_since = None;
        }
        let me = &mut self.ranks[rank];
        (me.phase, me.open) = (phase, Some(Out { started: now, seen: None, posts: v.posts, in_gap: !idle, pass_ns: 0, overdue: false, data }));
        Ok(())
    }

    /// A transfer is open past a deadline: logs where it and the port stand. At the first deadline the
    /// tickets that wait for this Spark end; a range a read is open into stays its ticket's until that
    /// read is in (`settle`). The connection stays, and the Spark is served again after the transfer.
    fn overdue(&mut self, rank: usize, now: u64, v: &View, out: Out, first: bool) {
        let waiting: Vec<Ticket> = self.ranks[rank].orders.iter().map(|order| order.ticket).collect();
        let seen = out.seen.unwrap_or(now);
        tracing::error!(rank, phase = ?self.ranks[rank].phase, chunk_bytes = out.data, piece_offset = self.ranks[rank].partial,
            open_ms = now.saturating_sub(seen) / 1_000_000,
            us_from_its_start_to_the_first_look = seen.saturating_sub(out.started) / 1_000, longest_pass_us_while_open = out.pass_ns / 1_000,
            longest_pass_us_ever = self.counts.longest_pass_ns / 1_000, started_in_gap = out.in_gap, posts_since = v.posts.saturating_sub(out.posts),
            idle = self.idle_since != 0, queued = v.queued, posts = v.posts, lands = v.lands, tickets = waiting.len(), port = %self.link.report(rank),
            "expert pull: a transfer is open past its deadline");
        if !first { return; }
        self.counts.overdue += 1;
        for ticket in waiting { self.end(ticket, State::Failed(Failure::Link)); }
    }

    /// Queues the writes the rank's orders need: new orders while the Spark has room, and cancels.
    fn orders(&mut self, rank: usize) {
        let board = Arc::clone(&self.board);
        let me = &mut self.ranks[rank];
        if !me.writes.is_empty() { return; }
        for order in me.orders.iter_mut() {
            match order.sequence {
                Some(sequence) if !order.live && !order.cancel_sent => {
                    order.cancel_sent = true;
                    me.writes.push_back(Op::Write { index: ring::CANCELLED + (sequence % QUEUE as u64) as usize, words: [order.ticket.serial, 0, 0], count: 1 });
                }
                None if me.submitted - me.finished < QUEUE as u64 => {
                    order.sequence = Some(me.submitted);
                    board.set(order.ticket, State::Ordered);
                    let entry = ring::ENTRIES + (me.submitted % QUEUE as u64) as usize * ring::ENTRY_WORDS;
                    me.writes.push_back(Op::Write { index: entry, words: [order.ticket.serial, u64::from(order.key.layer) << 32 | u64::from(order.key.expert), order.bytes], count: 3 });
                    me.submitted += 1;
                    // The counter goes last, in a write of its own, so the Spark never reads half an order.
                    me.writes.push_back(Op::Write { index: ring::SUBMITTED, words: [me.submitted, 0, 0], count: 1 });
                }
                _ => {}
            }
        }
        if me.acknowledged != me.written {
            me.written = me.acknowledged;
            me.writes.push_back(Op::Write { index: ring::ACKNOWLEDGED, words: [me.acknowledged, 0, 0], count: 1 });
        }
    }

    /// A status read came in before any data: note the Spark's progress and plan this round's pieces.
    fn planned(&mut self, rank: usize, now: u64) {
        let head = |index: usize| self.link.head(rank, index);
        let (finished, ready) = (head(ring::FINISHED), head(ring::READY));
        let results: Vec<u64> = (0..QUEUE).map(|i| head(ring::RESULTS + i)).collect();
        let numbers: Vec<u64> = (0..SLOTS).map(|slot| head(ring::NUMBERS + slot)).collect();
        // The allowance protects the next post and only gaps bring it back; idle time has no post
        // to protect and its own end (a job with the worker), so it reads a full batch.
        let (allowance, card) = (if self.idle_since != 0 { ring::BATCH } else { self.allowance }, self.card);
        let me = &mut self.ranks[rank];
        (me.finished, me.ready) = (finished.max(me.finished).min(me.submitted), ready.max(me.ready));
        // Orders the Spark refused end their tickets; finished ones that are not wanted any more are forgotten.
        let mut refused = Vec::new();
        for order in me.orders.iter() {
            let Some(sequence) = order.sequence.filter(|&sequence| sequence < me.finished) else { continue };
            let result = results[(sequence % QUEUE as u64) as usize];
            if order.live && result == order.ticket.serial << 8 | ring::MISMATCH { refused.push(order.ticket); }
        }
        let finished = me.finished;
        me.orders.retain(|order| order.live || order.sequence.is_some_and(|sequence| sequence >= finished));
        me.plan.clear();
        me.read = 0;
        let mut n = me.acknowledged;
        while n < me.ready && me.plan.len() < allowance {
            let number = numbers[(n % SLOTS as u64) as usize];
            if number == 0 { break; }
            let (id, piece) = ring::named(number);
            let ahead = me.plan.iter().filter(|planned| planned.ticket.serial == id).count() as u64;
            match me.orders.iter().find(|order| order.live && order.ticket.serial == id) {
                Some(order) if piece == order.next + ahead && piece < ring::pieces(order.bytes) => {
                    if Some(order.card) != card { break; }
                    me.plan.push(Planned { n, number, ticket: order.ticket, bytes: ring::piece_bytes(order.bytes, piece),
                        offset: order.offset + piece * PIECE as u64, card: order.card });
                }
                Some(order) => { refused.push(order.ticket); break; }
                // A piece nobody waits for (its ticket ended): passed over unread, in order only.
                None if me.plan.is_empty() => { me.acknowledged = n + 1; self.counts.skipped += 1; }
                None => break,
            }
            n += 1;
        }
        me.phase = if me.plan.is_empty() { Phase::Rest } else { Phase::Data };
        if me.plan.is_empty() {
            me.served = self.round;
            if me.writes.is_empty() && me.acknowledged == me.written { me.rest_until = now + REST_NS; }
        }
        for ticket in refused { self.end(ticket, State::Failed(Failure::Mismatch)); }
    }

    /// The status read after the data came in: pieces whose number did not change are in.
    fn confirmed(&mut self, rank: usize, now: u64) {
        let board = Arc::clone(&self.board);
        let plan = std::mem::take(&mut self.ranks[rank].plan);
        for planned in &plan {
            if self.link.head(rank, ring::NUMBERS + (planned.n % SLOTS as u64) as usize) != planned.number {
                // Overwritten or reset while it was read: the bytes are dropped and read again later.
                self.counts.discarded += 1;
                break;
            }
            let me = &mut self.ranks[rank];
            me.acknowledged = planned.n + 1;
            let Some(order) = me.orders.iter_mut().find(|order| order.live && order.ticket == planned.ticket) else { continue };
            order.next += 1;
            self.counts.pieces += 1;
            let whole = order.next == ring::pieces(order.bytes);
            if whole { me.orders.retain(|order| order.ticket != planned.ticket); }
            let ticket = planned.ticket;
            let Some(open) = self.ticket(ticket) else { continue };
            (open.progress_ns, open.landed) = (now, true);
            if whole { open.shares -= 1; }
            if open.shares == 0 { open.ending = Some(State::Complete); } else { board.set(ticket, State::Landing); }
        }
        let me = &mut self.ranks[rank];
        (me.plan, me.phase, me.served) = (plan, Phase::Rest, self.round);
        me.plan.clear();
    }
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
