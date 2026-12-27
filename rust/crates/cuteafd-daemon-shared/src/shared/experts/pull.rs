//! Expert pull (#1518), the card's side: brings the bytes the Sparks hold for one expert into
//! card memory, in the gaps between Spark waves and while the server is idle. The Sparks' side
//! and the ring are in `pull_ring.rs`.
//!
//! [`Puller`] is the schedule, driven with a clock value and the wave stamps, so the CPU tests
//! run it without threads. Rules it keeps:
//! - A transfer starts only in a gap (no wave posted and not landed) and only if it is expected
//!   to end before the next post, or after the server has been idle for [`IDLE_AFTER_NS`].
//!   Nothing starts once a wave is posted (or, when idle, once a job reached the wave worker).
//! - One transfer per Spark at a time, each started only after the previous one's completion
//!   was seen. At most [`READERS`] Sparks and one card per gap.
//! - A piece counts only if its slot number is the same before and after its read.
//! - A slot is acknowledged only when no read from it is open.
//! - Every transfer has a deadline; a ticket ends after enough chances without progress.
use super::pull_ring::{self as ring, PIECE, QUEUE, SLOTS};
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::Arc;

/// Tickets open at a time.
pub const PLACES: usize = 64;
/// Sparks read in one gap (#835: four and more stalled the port).
pub const READERS: usize = 3;
pub const MAX_RANKS: usize = cuteafd_core::MAX_SPARK_WORLD;
/// Cards with an area.
pub const CARDS: usize = 2;
/// A status read, measured in the probe.
const HEAD_NS: u64 = 6_000;
/// 11.7 GB/s on one Spark link (#460), until pieces were timed.
const FIRST_PIECE_NS: u64 = (PIECE as u64 * 10) / 117 + 10_000;
pub const READ_DEADLINE_NS: u64 = 20_000_000;
/// Without an outstanding job for this long the server counts as idle.
pub const IDLE_AFTER_NS: u64 = 2_000_000;
pub const STALL_GAPS: u32 = 256;
pub const STALL_IDLE_NS: u64 = 1_000_000_000;
pub const STARVE_NS: u64 = 30_000_000_000;
/// How long a Spark with nothing ready is left alone while idle.
const REST_NS: u64 = 20_000;
/// The share of the mean round trip the thread sleeps through after a post (the wave worker's rule).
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
pub struct Stamps { queued: AtomicU64, posts: AtomicU64, lands: AtomicU64, post_ns: AtomicU64, land_ns: AtomicU64 }
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct View { pub queued: u64, pub posts: u64, pub lands: u64, pub post_ns: u64, pub land_ns: u64 }
impl View {
    /// No wave is posted and not landed.
    pub fn gap(&self) -> bool { self.posts == self.lands }
    /// No job is outstanding at all.
    pub fn idle(&self) -> bool { self.queued == self.lands }
}
impl Stamps {
    pub fn queued(&self) { self.queued.fetch_add(1, Release); }
    pub fn posting(&self, now_ns: u64) { self.post_ns.store(now_ns, Relaxed); self.posts.fetch_add(1, Release); }
    pub fn landed(&self, now_ns: u64) { self.land_ns.store(now_ns, Relaxed); self.lands.fetch_add(1, Release); }
    /// A worker starts: what the last one left outstanding will never land.
    pub fn restart(&self, now_ns: u64) {
        let queued = self.queued.load(Acquire);
        self.land_ns.store(now_ns, Relaxed);
        self.posts.store(queued, Release);
        self.lands.store(queued, Release);
    }
    /// Read so that a wave in between can only make the view look busier than it is.
    pub fn view(&self) -> View {
        let (lands, posts, queued) = (self.lands.load(Acquire), self.posts.load(Acquire), self.queued.load(Acquire));
        View { queued, posts, lands, post_ns: self.post_ns.load(Relaxed), land_ns: self.land_ns.load(Relaxed) }
    }
}

/// What both sides of the seam see of the tickets.
pub struct Board { places: [AtomicU64; PLACES], finished: AtomicU64, down: AtomicBool }
impl Default for Board {
    fn default() -> Self { Self { places: std::array::from_fn(|_| AtomicU64::new(0)), finished: AtomicU64::new(0), down: AtomicBool::new(false) } }
}
impl Board {
    pub fn state(&self, ticket: Ticket) -> State {
        let word = self.places[ticket.place as usize].load(Acquire);
        if word >> 8 == ticket.serial { State::of(word & 0xff) } else { State::Closed }
    }
    pub fn finished(&self) -> u64 { self.finished.load(Acquire) }
    pub fn down(&self) -> bool { self.down.load(Acquire) }
    /// Moves an open ticket on; a closed or ended one stays as it is.
    fn set(&self, ticket: Ticket, state: State) {
        let place = &self.places[ticket.place as usize];
        let word = place.load(Acquire);
        // States only move forward: a later rank's first order does not take `Landing` back.
        if word >> 8 != ticket.serial || State::of(word & 0xff).ended() || state.code() <= word & 0xff { return; }
        place.store(ticket.serial << 8 | state.code(), Release);
        if state.ended() { self.finished.fetch_add(1, Release); }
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
    /// Whether the rank's transfer has completed. Never blocks.
    fn done(&mut self, rank: usize) -> Result<bool>;
    /// Word `index` of the status words the rank's last `Head` brought.
    fn head(&self, rank: usize, index: usize) -> u64;
    /// Takes every connection down. `true` only if it is proven that no transfer is open any more.
    fn fail(&mut self, reason: &str) -> bool;
    /// Whether a ticket for `card` is open: the link announces that to the port's budget.
    fn wants(&mut self, _card: u8, _wanted: bool) {}
}

#[derive(Debug, Clone, Copy)]
struct Order { ticket: Ticket, key: ExpertKey, card: u8, offset: u64, bytes: u64, live: bool, sequence: Option<u64>, cancel_sent: bool, next: u64 }
#[derive(Debug, Clone, Copy)]
struct Planned { n: u64, number: u64, ticket: Ticket, bytes: usize, offset: u64, card: u8 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase { Rest, Write, Before, Data, After }
struct Rank {
    orders: VecDeque<Order>,
    writes: VecDeque<Op>,
    submitted: u64, finished: u64, ready: u64, acknowledged: u64, written: u64,
    phase: Phase,
    /// The open transfer: when it started, the posts then, and whether it started in a gap.
    open: Option<(u64, u64, bool)>,
    plan: Vec<Planned>,
    read: usize,
    /// The landing this rank was last served after, and until when it rests while idle.
    served: Option<u64>,
    rest_until: u64,
}
impl Rank {
    fn new() -> Self {
        Self { orders: VecDeque::new(), writes: VecDeque::new(), submitted: 0, finished: 0, ready: 0, acknowledged: 0, written: 0,
            phase: Phase::Rest, open: None, plan: Vec::with_capacity(ring::BATCH), read: 0, served: None, rest_until: 0 }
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
    fn quantile(&self, q: f64) -> u64 {
        let mut sorted: Vec<u64> = self.0.iter().copied().collect();
        sorted.sort_unstable();
        sorted.get(((sorted.len() as f64 * q) as usize).min(sorted.len().saturating_sub(1))).copied().unwrap_or(0)
    }
}

/// Counters for the log and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts { pub pieces: u64, pub discarded: u64, pub skipped: u64, pub late: u64, pub idle_late: u64, pub refused: u64 }

pub struct Puller<L: Link> {
    pub link: L,
    board: Arc<Board>,
    ranks: Vec<Rank>,
    open: Vec<Open>,
    seen: View,
    gaps: Recent,
    pieces: Recent,
    gap_ns: u64,
    piece_ns: u64,
    round_trip_ns: f64,
    /// Pieces per Spark and gap, and gaps since it was last 0 or lowered.
    allowance: usize,
    dry: u32,
    clean: u32,
    /// Ranks and card of the current round, and where the next round's choice starts.
    chosen: [bool; MAX_RANKS],
    card: Option<u8>,
    last_card: u8,
    rotor: usize,
    round: Option<u64>,
    idle_since: u64,
    /// What `Link::wants` was last told per card.
    wanted: [bool; CARDS],
    pub counts: Counts,
}

impl<L: Link> Puller<L> {
    pub fn new(link: L, board: Arc<Board>, view: View) -> Self {
        let ranks = (0..link.ranks()).map(|_| Rank::new()).collect();
        Self { link, board, ranks, open: Vec::new(), seen: view, gaps: Recent::default(), pieces: Recent::default(), gap_ns: 0,
            piece_ns: FIRST_PIECE_NS, round_trip_ns: 0.0, allowance: ring::BATCH, dry: 0, clean: 0, chosen: [false; MAX_RANKS], card: None,
            last_card: 0, rotor: 0, round: None, idle_since: 0, wanted: [false; CARDS], counts: Counts::default() }
    }
    pub fn allowance(&self) -> usize { self.allowance }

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
            // A pause of idle length is no gap between waves.
            if gap < IDLE_AFTER_NS {
                self.gaps.push(gap);
                if self.gaps.0.len() >= 32 { self.gap_ns = self.gaps.quantile(0.05); }
            }
            if self.allowance == 0 {
                self.dry += 1;
                // Try again after a slow spell, judging by piece times from then on.
                if self.dry >= 16 { (self.allowance, self.dry, self.piece_ns) = (1, 0, FIRST_PIECE_NS); self.pieces.0.clear(); }
            }
            self.clean += 1;
            if self.clean >= 64 && self.allowance > 0 && self.allowance < ring::BATCH { (self.allowance, self.clean) = (self.allowance + 1, 0); }
        }
        if v.lands == self.seen.lands + 1 && v.gap() {
            let sample = v.land_ns.saturating_sub(v.post_ns) as f64;
            self.round_trip_ns = if self.round_trip_ns == 0.0 { sample } else { self.round_trip_ns + 0.125 * (sample - self.round_trip_ns) };
        }
        if self.idle(now, &v) {
            if self.idle_since == 0 { self.idle_since = now; }
        } else { self.idle_since = 0; }
        self.seen = v;
    }

    /// Chooses the ranks and the card of a round: a new gap, or the next pass while idle.
    fn choose(&mut self, now: u64, v: &View) {
        let idle = self.idle(now, v);
        if self.round == Some(v.lands) && !idle { return; }
        if self.ranks.iter().any(|rank| rank.phase != Phase::Rest) { return; }
        if self.round != Some(v.lands) || idle {
            // What the last round gave its tickets: a chance in a gap, or idle time.
            let since = self.idle_since;
            for open in &mut self.open {
                if std::mem::take(&mut open.landed) { (open.chances, open.idle_ns) = (0, 0); }
                else if idle { open.idle_ns = now.saturating_sub(since.max(open.progress_ns)); }
                else if self.round.is_some() && self.card == Some(open.card) { open.chances += 1; }
            }
        }
        self.round = Some(v.lands);
        let cards: Vec<u8> = self.ranks.iter().filter_map(Rank::card).collect();
        self.card = cards.iter().copied().find(|&card| card != self.last_card).or(cards.first().copied());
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
    pub fn step(&mut self, now: u64, v: View) -> Next {
        if self.board.down() { return Next::Park; }
        self.observe(now, v);
        for i in 0..self.open.len() {
            let (ticket, ending) = (self.open[i].ticket, self.open[i].ending);
            if ending.is_some() { continue; }
            if self.open[i].chances >= STALL_GAPS || self.open[i].idle_ns >= STALL_IDLE_NS { self.end(ticket, State::Failed(Failure::Stalled)); }
            else if now.saturating_sub(self.open[i].progress_ns) >= STARVE_NS { self.end(ticket, State::Failed(Failure::Starved)); }
        }
        self.choose(now, &v);
        for rank in 0..self.ranks.len() {
            if let Err(error) = self.lane(rank, now, &v) {
                self.down(&format!("{error:#}"));
                return Next::Park;
            }
        }
        self.settle();
        for card in 0..CARDS {
            let wanted = self.open.iter().any(|open| open.card as usize == card);
            if std::mem::replace(&mut self.wanted[card], wanted) != wanted { self.link.wants(card as u8, wanted); }
        }
        if self.open.is_empty() && self.ranks.iter().all(|rank| rank.phase == Phase::Rest && !rank.wants()) { return Next::Park; }
        if self.ranks.iter().any(|rank| rank.open.is_some()) { return Next::Spin; }
        if !v.gap() {
            // A wave is out: sleep through the early part of its round trip.
            let wake = v.post_ns + (SLEEP_SHARE * self.round_trip_ns) as u64;
            return if now + REST_NS < wake { Next::Sleep((wake - now).min(100_000_000)) } else { Next::Spin };
        }
        if self.idle(now, &v) {
            let rest = self.ranks.iter().map(|rank| rank.rest_until).min().unwrap_or(0);
            return if rest > now { Next::Sleep(rest - now) } else { Next::Spin };
        }
        // In a gap the next landing or the idle mark is near; past the gap's bound there is nothing to do until then.
        if v.idle() && now > v.land_ns + self.gap_ns.max(100_000) { return Next::Sleep(REST_NS.min(v.land_ns + IDLE_AFTER_NS - now).max(1)); }
        Next::Spin
    }

    /// Takes the link down and gives it back, with whether no transfer is open any more.
    pub fn stop(mut self) -> (L, bool) {
        let proven = self.close("the expert pull transport stops");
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
    fn lane(&mut self, rank: usize, now: u64, v: &View) -> Result<()> {
        if let Some((since, posts, in_gap)) = self.ranks[rank].open {
            if !self.link.done(rank)? {
                anyhow::ensure!(now.saturating_sub(since) < READ_DEADLINE_NS, "Spark rank {rank}: a transfer is open for more than {} ms",
                    READ_DEADLINE_NS / 1_000_000);
                return Ok(());
            }
            self.ranks[rank].open = None;
            let late = v.posts != posts;
            match self.ranks[rank].phase {
                Phase::Rest => unreachable!("a transfer without a phase"),
                Phase::Write => { self.ranks[rank].writes.pop_front(); self.ranks[rank].phase = Phase::Rest; }
                Phase::Before => self.planned(rank, now),
                Phase::Data => {
                    self.ranks[rank].read += 1;
                    if !late { self.pieces.push(now - since); if self.pieces.0.len() >= 8 { self.piece_ns = self.pieces.quantile(0.9); } }
                    if late && in_gap {
                        // It was still open when the next wave went out: fewer pieces from now on.
                        self.counts.late += 1;
                        (self.allowance, self.clean, self.dry) = (self.allowance / 2, 0, 0);
                    } else if late { self.counts.idle_late += 1; }
                }
                Phase::After => self.confirmed(rank, now),
            }
        }
        let idle = self.idle(now, v);
        let (phase, read, planned, served, rest_until) = {
            let me = &self.ranks[rank];
            (me.phase, me.read, me.plan.get(me.read).copied(), me.served, me.rest_until)
        };
        if !self.chosen[rank] || (!idle && served == Some(v.lands)) || (idle && now < rest_until) { return Ok(()); }
        // What comes next, and about how long it takes.
        let (op, phase, ns) = match (phase, planned) {
            (Phase::Data, Some(planned)) if self.open.iter().any(|open| open.ticket == planned.ticket && open.ending.is_none())
                && self.may_start(now, v, self.piece_ns) =>
                (Op::Data { slot: (planned.n % SLOTS as u64) as usize, bytes: planned.bytes, card: planned.card, offset: planned.offset },
                    Phase::Data, self.piece_ns),
            (Phase::Data, _) => {
                // Every planned piece is read, time ran out, or the ticket ended: what was read is checked.
                let me = &mut self.ranks[rank];
                me.plan.truncate(read);
                if read == 0 { (me.phase, me.served) = (Phase::Rest, Some(v.lands)); return Ok(()); }
                (Op::Head, Phase::After, HEAD_NS)
            }
            (Phase::Rest, _) => {
                self.orders(rank);
                let me = &mut self.ranks[rank];
                match me.writes.front() {
                    Some(&write) => (write, Phase::Write, HEAD_NS),
                    None if !me.orders.is_empty() || me.acknowledged < me.ready => (Op::Head, Phase::Before, HEAD_NS),
                    None => { me.served = Some(v.lands); return Ok(()); }
                }
            }
            (Phase::Write | Phase::Before | Phase::After, _) => unreachable!("a phase that waits for its transfer"),
        };
        if !self.may_start(now, v, ns) { return Ok(()); }
        if !self.link.start(rank, op, self.card.unwrap_or(self.last_card))? { self.counts.refused += 1; return Ok(()); }
        let me = &mut self.ranks[rank];
        (me.phase, me.open) = (phase, Some((now, v.posts, !idle)));
        Ok(())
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
        let (allowance, card) = (self.allowance, self.card);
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
