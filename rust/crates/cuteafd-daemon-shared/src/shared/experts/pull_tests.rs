//! The card's schedule against the real Spark side (`pull_ring::Producer`) over shared arenas,
//! with a clock the test moves: nothing here depends on the host's timing.
use super::*;
use crate::shared::experts::pull_ring::testing::{catalog, weight, Arena, Copies};
use crate::shared::experts::pull_ring::{Producer, BATCH, HEAD_WORDS, NUMBERS, ORDERS, STATUS};

const WAVE_NS: u64 = 780_000;
const GAP_NS: u64 = 210_000;
const TICK_NS: u64 = 2_000;
const OVERSLEEP_NS: u64 = 50_000;
const AREA: usize = 32 << 20;

/// The connections: transfers take a fixed time and act on the arenas when they complete.
struct Wire {
    arenas: Vec<Arc<Arena>>,
    heads: Vec<Vec<u64>>,
    open: Vec<Option<(Op, u64)>>,
    open_chunk: Vec<Option<(usize, usize)>>,
    cards: [Vec<u8>; 2],
    now: u64,
    piece_ns: u64,
    chunk: Option<usize>,
    /// Every transfer started: rank, op, when.
    log: Vec<(usize, Op, u64)>,
    refuse: bool,
    draining: [bool; CARDS],
    stuck: bool,
    /// This rank's next data read takes that much longer.
    slow: Option<(usize, u64)>,
    broken: bool,
    proven: bool,
    failed: Vec<String>,
    /// Zeroes this rank's slot number when a read of it starts, as an overwrite would.
    tamper: Option<usize>,
    tampered: Vec<(usize, usize, u64)>,
    wants: [bool; CARDS],
    wants_read: [bool; CARDS],
    wants_read_changes: Vec<(u8, bool)>,
}
impl Wire {
    fn new(ranks: usize) -> Self {
        Self { arenas: (0..ranks).map(|_| Arc::new(Arena::new())).collect(), heads: vec![vec![0; HEAD_WORDS]; ranks], open: vec![None; ranks],
            open_chunk: vec![None; ranks], cards: [vec![0; AREA], vec![0; AREA]], now: 0, piece_ns: 50_000, chunk: None, log: Vec::new(),
            refuse: false, draining: [false; CARDS], stuck: false, slow: None, broken: false, proven: true, failed: Vec::new(), tamper: None,
            tampered: Vec::new(), wants: [false; CARDS], wants_read: [false; CARDS], wants_read_changes: Vec::new() }
    }
    fn data(&self) -> Vec<(usize, Op, u64)> { self.log.iter().copied().filter(|entry| matches!(entry.1, Op::Data { .. })).collect() }
}
impl Link for Wire {
    fn ranks(&self) -> usize { self.arenas.len() }
    fn start(&mut self, rank: usize, op: Op, card: u8) -> Result<bool> {
        if self.refuse || self.draining[card as usize] { return Ok(false); }
        assert!(self.open[rank].is_none(), "two transfers open on rank {rank}");
        if let (Op::Data { slot, .. }, Some(target)) = (op, self.tamper) {
            if target == rank {
                let number = self.arenas[rank].word(STATUS, NUMBERS + slot).swap(0, Release);
                self.tampered.push((rank, slot, number));
            }
        }
        let mut took = if matches!(op, Op::Data { .. }) { self.piece_ns } else { 5_000 };
        if matches!(op, Op::Data { .. }) && self.slow.is_some_and(|slow| slow.0 == rank) { took += self.slow.take().unwrap().1; }
        self.open[rank] = Some((op, self.now + took));
        self.log.push((rank, op, self.now));
        Ok(true)
    }
    fn start_chunk(&mut self, rank: usize, op: Op, card: u8, from: usize) -> Result<Option<usize>> {
        let Some(max) = self.chunk else {
            anyhow::ensure!(from == 0, "Spark rank {rank}: whole-piece link cannot resume at byte {from}");
            let data = match op { Op::Data { bytes, .. } => bytes, _ => 0 };
            return Ok(self.start(rank, op, card)?.then_some(data));
        };
        if !self.start(rank, op, card)? { return Ok(None); }
        let len = match op {
            Op::Data { bytes, .. } => bytes.saturating_sub(from).min(max),
            _ => 0,
        };
        self.open_chunk[rank] = matches!(op, Op::Data { .. }).then_some((from, len));
        Ok(Some(len))
    }
    fn done(&mut self, rank: usize) -> Result<bool> {
        anyhow::ensure!(!self.broken, "rank {rank} lost its connection");
        let Some((op, at)) = self.open[rank] else { return Ok(true) };
        if self.stuck || self.now < at { return Ok(false); }
        self.open[rank] = None;
        let arena = &self.arenas[rank];
        match op {
            Op::Write { index, words, count } => for i in 0..count { arena.word(ORDERS, index + i).store(words[i], Release); },
            Op::Head => for i in 0..HEAD_WORDS { self.heads[rank][i] = arena.word(STATUS, i).load(Acquire); },
            Op::Data { slot, bytes, card, offset } => {
                let (from, len) = self.open_chunk[rank].take().unwrap_or((0, bytes));
                self.cards[card as usize][offset as usize + from..][..len].copy_from_slice(&arena.bytes(slot * PIECE + from, len));
            }
        }
        Ok(true)
    }
    fn head(&self, rank: usize, index: usize) -> u64 { self.heads[rank][index] }
    fn fail(&mut self, reason: &str) -> bool { self.failed.push(reason.into()); self.proven }
    fn wants(&mut self, card: u8, wanted: bool) { self.wants[card as usize] = wanted; }
    fn wants_read(&mut self, card: u8, wanted: bool) {
        self.wants_read[card as usize] = wanted;
        self.wants_read_changes.push((card, wanted));
    }
    fn draining(&self, card: u8) -> bool { self.draining[card as usize] }
}

struct World { puller: Puller<Wire>, board: Arc<Board>, sparks: Vec<Producer<Copies>>, v: View, serial: u64, nexts: Vec<Next>,
    /// The thread really sleeps when the schedule says so, wakes [`OVERSLEEP_NS`] late, and a request wakes it.
    sleeps: bool, wake: u64 }
impl World {
    fn new(ranks: usize) -> Self {
        let (wire, board) = (Wire::new(ranks), Arc::new(Board::default()));
        let sparks = wire.arenas.iter().map(|arena| {
            arena.word(ORDERS, ring::EPOCH).store(1, Release);
            // SAFETY: the wire keeps every arena alive as long as the world.
            unsafe { Producer::new(arena.base(), Copies::new(arena.base()), catalog()) }.unwrap()
        }).collect();
        Self { puller: Puller::new(wire, Arc::clone(&board), View::default()), board, sparks, v: View::default(), serial: 0, nexts: Vec::new(), sleeps: false, wake: 0 }
    }
    fn now(&self) -> u64 { self.puller.link.now }
    fn request(&mut self, layer: u32, expert: u32, card: u8, offset: u64, ranks: &[u8]) -> Ticket {
        self.serial += 1;
        let ticket = self.board.open(self.serial).unwrap();
        let bytes = catalog().bytes(layer, expert).unwrap();
        let shares: Vec<Share> = ranks.iter().map(|&rank| Share { rank, bytes }).collect();
        let now = self.now();
        self.puller.request(ticket, ExpertKey { layer, expert }, card, offset, &shares, now);
        self.wake = 0;
        ticket
    }
    /// The clock moves on by `ns`; the puller and the Sparks' loops run every tick.
    fn run(&mut self, ns: u64) {
        let end = self.now() + ns;
        while self.now() < end {
            self.puller.link.now += TICK_NS;
            for spark in &mut self.sparks { spark.step(0).unwrap(); }
            let (now, v) = (self.puller.link.now, self.v);
            if self.sleeps && now < self.wake { continue; }
            let next = self.puller.step(&mut || (now, v));
            self.wake = match next { Next::Spin => 0, Next::Sleep(ns) => now + ns + OVERSLEEP_NS, Next::Park => u64::MAX };
            self.nexts.push(next);
        }
    }
    /// One decode wave: posted, calculated, landed; every Spark then copies its batch; then the gap.
    fn wave(&mut self) { self.wave_with(WAVE_NS, GAP_NS) }
    fn wave_with(&mut self, wave_ns: u64, gap_ns: u64) {
        // The engine runs ahead: the next job is with the worker before this one lands.
        (self.v.queued, self.v.posts, self.v.post_ns) = (self.v.posts + 2, self.v.posts + 1, self.now());
        self.run(wave_ns);
        (self.v.lands, self.v.land_ns) = (self.v.lands + 1, self.now());
        for spark in &mut self.sparks { spark.step(BATCH).unwrap(); }
        self.run(gap_ns);
    }
    fn waves(&mut self, count: usize) { for _ in 0..count { self.wave(); } }
    /// A wave up to its landing and the Sparks' copies; the gap is the test's.
    fn land(&mut self) {
        (self.v.queued, self.v.posts, self.v.post_ns) = (self.v.posts + 2, self.v.posts + 1, self.now());
        self.run(WAVE_NS);
        (self.v.lands, self.v.land_ns) = (self.v.lands + 1, self.now());
        for spark in &mut self.sparks { spark.step(BATCH).unwrap(); }
    }
    /// The burst ends: nothing is outstanding any more.
    fn rest(&mut self, ns: u64) {
        self.v.queued = self.v.lands;
        let end = self.now() + ns;
        while self.now() < end {
            for spark in &mut self.sparks { spark.step(BATCH).unwrap(); }
            self.run(TICK_NS);
        }
    }
    fn landed(&self, card: usize, offset: usize, layer: u32, expert: u32, ranks: usize) -> bool {
        let bytes = catalog().bytes(layer, expert).unwrap() as usize;
        (0..ranks).all(|share| (0..bytes).step_by(4093).chain([bytes - 1])
            .all(|at| self.puller.link.cards[card][offset + share * bytes + at] == weight(layer, expert, at)))
    }
    /// Warm waves, so that the gap is known (32 gaps).
    fn warm(mut self) -> Self { self.waves(40); self }
}

#[test]
fn an_expert_comes_in_from_every_spark_in_the_gaps_only() {
    let mut world = World::new(3).warm();
    let ticket = world.request(3, 2, 0, 4096, &[0, 1, 2]);
    assert_eq!(world.board.state(ticket), State::Queued);
    world.waves(1);
    assert!(matches!(world.board.state(ticket), State::Ordered | State::Landing));
    world.waves(6);
    assert_eq!((world.board.state(ticket), world.board.finished()), (State::Complete, 1));
    assert!(world.landed(0, 4096, 3, 2, 3));
    // Nothing started while a wave was out, and nothing that could not end before the next post.
    let (gap, piece) = (GAP_NS, world.puller.link.piece_ns);
    for (_, op, at) in &world.puller.link.log {
        let since = (at - 40 * (WAVE_NS + GAP_NS)) % (WAVE_NS + GAP_NS);
        assert!(since >= WAVE_NS, "{op:?} started {since} ns after a post");
        if matches!(op, Op::Data { .. }) { assert!(since + piece <= WAVE_NS + gap, "{op:?} could not end in its gap"); }
    }
    assert_eq!(world.puller.counts, Counts { pieces: 9, most_gaps: 1, longest_pass_ns: TICK_NS, ..Counts::default() });
    world.board.close(ticket);
    assert_eq!(world.board.state(ticket), State::Closed);
    // With nothing left the thread parks; during the waves it slept through most of each round trip.
    world.waves(3);
    assert_eq!(world.nexts.last(), Some(&Next::Park));
}

#[test]
fn the_thread_sleeps_through_the_sparks_calculation() {
    let mut world = World::new(3).warm();
    world.nexts.clear();
    world.request(7, 0, 0, 0, &[0, 1, 2]);
    world.waves(10);
    let sleeps = world.nexts.iter().filter(|next| matches!(next, Next::Sleep(_))).count();
    let spins = world.nexts.iter().filter(|&&next| next == Next::Spin).count();
    // A sleep is one pass in this test but spans 0.7 of the round trip on a real clock.
    let first = world.nexts.iter().find_map(|next| match next { Next::Sleep(ns) => Some(*ns), _ => None }).unwrap();
    assert!(first > WAVE_NS / 2 && first < WAVE_NS, "{first}");
    assert!(sleeps > 0 && spins > 0);
}

#[test]
fn a_slot_overwritten_during_its_read_is_dropped_and_read_again() {
    let mut world = World::new(1).warm();
    let ticket = world.request(3, 1, 0, 0, &[0]);
    world.puller.link.tamper = Some(0);
    world.waves(4);
    assert!(world.puller.counts.discarded > 0 && world.puller.counts.pieces == 0);
    assert!(matches!(world.board.state(ticket), State::Ordered), "{:?}", world.board.state(ticket));
    // The slots get their numbers back: the same pieces are read again and now count.
    world.puller.link.tamper = None;
    for (rank, slot, number) in std::mem::take(&mut world.puller.link.tampered) {
        world.puller.link.arenas[rank].word(STATUS, NUMBERS + slot).store(number, Release);
    }
    world.waves(4);
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(0, 0, 3, 1, 1));
}

#[test]
fn nothing_is_read_before_the_copys_event_completed() {
    let mut world = World::new(1).warm();
    world.sparks[0].copier.delay = usize::MAX;
    let ticket = world.request(3, 1, 0, 0, &[0]);
    world.waves(5);
    assert!(world.puller.link.data().is_empty(), "the numbers are still 0");
    assert_eq!(world.board.state(ticket), State::Ordered);
    world.sparks[0].copier.delay = 0;
    world.waves(5);
    assert_eq!(world.board.state(ticket), State::Complete);
}

#[test]
fn a_long_expert_wraps_the_ring_behind_the_acknowledgements() {
    let mut world = World::new(2).warm();
    let ticket = world.request(7, 0, 1, 0, &[0, 1]);
    world.waves(12);
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(1, 0, 7, 0, 2));
    assert_eq!(world.puller.counts.pieces, 40);
    // No slot was copied into while a read from it was open.
    for spark in &world.sparks {
        for copy in &spark.copier.log { assert!(copy.3 + copy.4 <= ring::RING); }
    }
}

#[test]
fn a_lost_connection_ends_every_ticket_and_frees_ranges_only_with_proof() {
    for proven in [true, false] {
        let mut world = World::new(2).warm();
        let tickets = [world.request(7, 0, 0, 0, &[0, 1]), world.request(3, 0, 0, 22 << 20, &[0])];
        world.waves(2);
        world.puller.link.proven = proven;
        world.puller.link.broken = true;
        world.waves(1);
        assert_eq!(world.puller.link.failed.len(), 1);
        assert!(world.board.down());
        let rings = async { tokio::time::timeout(std::time::Duration::from_secs(5), world.board.wake().notified()).await };
        let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        assert!(runtime.block_on(rings).is_ok(), "an idle server hears of it, proven or not");
        let expected = if proven { State::Failed(Failure::Link) } else { State::Cancelling };
        assert_eq!(tickets.map(|ticket| world.board.state(ticket)), [expected; 2]);
        assert_eq!(world.board.finished(), if proven { 2 } else { 0 });
        let started = world.puller.link.log.len();
        world.puller.link.broken = false;
        world.waves(3);
        assert_eq!((world.puller.link.log.len(), world.nexts.last()), (started, Some(&Next::Park)), "nothing moves on a transport that is down");
        // A request on a transport that is down fails at once.
        let late = world.request(3, 0, 0, 0, &[0]);
        assert_eq!(world.board.state(late), State::Failed(Failure::Link));
    }
}

#[test]
fn a_transfer_that_never_completes_ends_its_tickets_and_later_takes_the_transport_down() {
    let mut world = World::new(1).warm();
    let ticket = world.request(3, 0, 0, 0, &[0]);
    world.puller.link.stuck = true;
    world.waves(10);
    assert_eq!((world.board.state(ticket), world.puller.counts.overdue), (State::Ordered, 0), "10 ms are not the deadline yet");
    world.waves(12);
    // The wait for it is over; the connection is not given up yet, and nothing new goes to that Spark.
    assert_eq!((world.board.state(ticket), world.puller.counts.overdue, world.board.down()), (State::Failed(Failure::Link), 1, false));
    let (started, next) = (world.puller.link.log.len(), world.request(3, 1, 0, 0, &[0]));
    world.puller.link.now += LINK_DEADLINE_NS - 30_000_000;
    world.run(TICK_NS);
    assert_eq!((world.board.state(next), world.board.down(), world.puller.link.log.len()), (State::Queued, false, started));
    world.waves(12);
    assert!(world.board.down() && world.puller.link.failed[0].contains("open for more than 5000 ms"), "{:?}", world.puller.link.failed);
    assert_eq!(world.board.state(next), State::Failed(Failure::Link));
}

#[test]
fn time_the_thread_loses_between_its_clock_and_a_post_is_not_the_transfers() {
    let mut world = World::new(1).warm();
    world.rest(3_000_000);
    let ticket = world.request(3, 0, 0, 0, &[0]);
    // Every other pass reads its clock and is then kept off the CPU for 25 ms: whatever it starts goes out
    // that much later than its clock says, and the next pass finds it open a moment after.
    for _ in 0..200 {
        let read = world.now();
        world.puller.link.now += 25_000_000;
        for spark in &mut world.sparks { spark.step(BATCH).unwrap(); }
        let v = world.v;
        world.puller.step(&mut || (read, v));
        world.run(TICK_NS);
        assert!(!world.board.down(), "{:?}", world.puller.link.failed);
        if world.board.state(ticket).ended() { break; }
    }
    assert_eq!((world.board.state(ticket), world.puller.counts.overdue), (State::Complete, 0));
    assert!(world.landed(0, 0, 3, 0, 1) && world.puller.counts.paused > 0, "{:?}", world.puller.counts);
    assert_eq!(world.puller.counts.longest_pass_ns, 25_000_000 + TICK_NS, "the pause shows as the thread's own");
}

#[test]
fn a_late_transfer_ends_the_tickets_that_wait_for_its_spark_and_nothing_else() {
    let mut world = World::new(2).warm();
    world.rest(3_000_000);
    let late = world.request(7, 0, 0, 0, &[0, 1]);
    while world.board.state(late) != State::Landing { world.rest(TICK_NS); }
    // One piece from Spark 0 takes 30 ms.
    world.puller.link.slow = Some((0, 30_000_000));
    while world.puller.link.slow.is_some() { world.rest(TICK_NS); }
    let beside = world.request(3, 0, 0, 22 << 20, &[1]);
    world.rest(19_000_000);
    assert_eq!((world.board.state(late), world.puller.counts.overdue), (State::Landing, 0), "19 ms are not the deadline yet");
    assert_eq!(world.board.state(beside), State::Complete, "Spark 1 was served meanwhile");
    world.rest(2_000_000);
    // The wait is over, but the piece may still land: the range is not free yet, and Spark 0 gets nothing new.
    assert_eq!((world.board.state(late), world.puller.counts.overdue, world.board.finished()), (State::Cancelling, 1, 1));
    assert!(world.puller.link.open[0].is_some_and(|open| matches!(open.0, Op::Data { offset, .. } if offset < 22 << 20)));
    let started = world.puller.link.log.iter().filter(|entry| entry.0 == 0).count();
    let again = world.request(7, 0, 1, 0, &[0, 1]);
    world.rest(5_000_000);
    assert_eq!(world.puller.link.log.iter().filter(|entry| entry.0 == 0).count(), started);
    assert_eq!(world.board.state(late), State::Cancelling);
    // The piece is in: the ticket ends, and the transport serves the next one from both Sparks.
    world.rest(5_000_000);
    assert_eq!((world.board.state(late), world.board.down()), (State::Failed(Failure::Link), false));
    world.rest(60_000_000);
    assert_eq!((world.board.state(again), world.puller.counts.overdue, world.board.down()), (State::Complete, 1, false));
    assert!(world.landed(1, 0, 7, 0, 2) && world.puller.link.failed.is_empty());
}

#[test]
fn at_the_connection_deadline_a_range_a_read_is_open_into_is_free_only_with_proof() {
    for proven in [true, false] {
        let mut world = World::new(2).warm();
        world.rest(3_000_000);
        let late = world.request(7, 0, 0, 0, &[0, 1]);
        while world.board.state(late) != State::Landing { world.rest(TICK_NS); }
        // One piece from Spark 0 never comes in.
        world.puller.link.slow = Some((0, u64::MAX / 2));
        while world.puller.link.slow.is_some() { world.rest(TICK_NS); }
        // This one waits for Spark 0 too, but no read is open into its range.
        let beside = world.request(3, 0, 0, 22 << 20, &[0]);
        world.rest(21_000_000);
        assert_eq!((world.board.state(late), world.board.state(beside)), (State::Cancelling, State::Failed(Failure::Link)));
        assert!(world.puller.link.open[0].is_some_and(|open| matches!(open.0, Op::Data { offset, .. } if offset < 22 << 20)));
        // The connections are taken down with the read still open, with and without proof that it ended.
        world.puller.link.proven = proven;
        world.puller.link.now += LINK_DEADLINE_NS;
        world.rest(TICK_NS);
        assert!(world.board.down() && world.puller.link.failed[0].contains("open for more than 5000 ms"), "{:?}", world.puller.link.failed);
        let expected = if proven { (State::Failed(Failure::Link), 2) } else { (State::Cancelling, 1) };
        assert_eq!((world.board.state(late), world.board.finished()), expected);
        // Without proof nothing frees the range later, whatever comes in or is asked.
        let started = world.puller.link.log.len();
        world.puller.cancel(late);
        world.rest(5_000_000);
        assert_eq!((world.board.state(late), world.board.finished(), world.puller.link.log.len()), (expected.0, expected.1, started));
        world.board.close(late);
        assert_eq!(world.board.state(late) == State::Closed, proven, "a ticket that has not ended cannot be given back");
    }
}

#[test]
fn cancel_works_in_every_state_and_frees_the_range_only_when_no_read_is_open() {
    // Queued: gone at once, the Spark never hears of it.
    let mut world = World::new(1).warm();
    let queued = world.request(3, 0, 0, 0, &[0]);
    world.puller.cancel(queued);
    world.puller.cancel(queued);
    world.run(TICK_NS);
    assert_eq!((world.board.state(queued), world.puller.link.log.len()), (State::Cancelled, 0));
    // Landing, with a read in flight: `Cancelling` until that read is in.
    let landing = world.request(7, 0, 0, 0, &[0]);
    world.waves(3);
    assert_eq!(world.board.state(landing), State::Landing);
    world.land();
    while !world.puller.link.open[0].is_some_and(|open| matches!(open.0, Op::Data { .. })) { world.run(TICK_NS); }
    world.puller.cancel(landing);
    world.run(TICK_NS);
    assert_eq!(world.board.state(landing), State::Cancelling, "its read is still open");
    let reads = world.puller.link.data().len();
    world.run(GAP_NS);
    assert_eq!(world.board.state(landing), State::Cancelled);
    assert_eq!(world.puller.link.data().len(), reads, "no further piece of it is read");
    // The Spark drops the order, the pieces it had staged are passed over, and the next ticket runs.
    let next = world.request(3, 3, 0, 0, &[0]);
    world.waves(8);
    assert_eq!(world.board.state(next), State::Complete);
    assert!(world.landed(0, 0, 3, 3, 1) && world.puller.counts.skipped > 0);
    assert_eq!(world.puller.link.arenas[0].word(STATUS, ring::RESULTS).load(Acquire), landing.serial << 8 | ring::DROPPED);
    // Complete: cancel changes nothing.
    world.puller.cancel(next);
    world.run(TICK_NS);
    assert_eq!(world.board.state(next), State::Complete);
}

#[test]
fn an_old_ticket_never_matches_a_new_one() {
    let board = Board::default();
    let old = board.open(7).unwrap();
    board.close(old);
    assert_eq!(board.state(old), State::Queued, "an open ticket cannot be given back");
    board.set(old, State::Complete);
    board.set(old, State::Cancelled);
    assert_eq!((board.state(old), board.finished()), (State::Complete, 1), "an ended ticket stays as it ended");
    board.close(old);
    let new = board.open(8).unwrap();
    assert_eq!((new.place, board.state(old), board.state(new)), (old.place, State::Closed, State::Queued));
    board.set(old, State::Failed(Failure::Link));
    board.close(old);
    assert_eq!((board.state(new), board.finished()), (State::Queued, 1), "the old ticket moves nothing");
    let all: Vec<_> = (0..PLACES - 1).map(|i| board.open(100 + i as u64).unwrap()).collect();
    assert!(board.open(999).is_none() && all.iter().all(|ticket| board.state(*ticket) == State::Queued));
}

#[test]
fn two_cards_take_the_gaps_in_turn() {
    let mut world = World::new(3).warm();
    let tickets = [world.request(7, 0, 0, 0, &[0, 1]), world.request(7, 0, 1, 0, &[2]), world.request(3, 0, 1, 12 << 20, &[0, 1])];
    world.waves(40);
    assert_eq!(tickets.map(|ticket| world.board.state(ticket)), [State::Complete; 3]);
    assert!(world.landed(0, 0, 7, 0, 2) && world.landed(1, 0, 7, 0, 1) && world.landed(1, 12 << 20, 3, 0, 2));
    let mut cards = std::collections::BTreeMap::<u64, Vec<u8>>::new();
    for (_, op, at) in world.puller.link.data() {
        let Op::Data { card, .. } = op else { unreachable!() };
        cards.entry(at / (WAVE_NS + GAP_NS)).or_default().push(card);
    }
    assert!(cards.values().all(|cards| cards.iter().all(|card| *card == cards[0])), "one card per gap");
    let order: Vec<u8> = cards.values().map(|cards| cards[0]).collect();
    assert!(order.windows(2).any(|pair| pair[0] != pair[1]) && order.contains(&0) && order.contains(&1));
}

#[test]
fn at_most_three_sparks_are_read_per_gap_and_all_get_their_turn() {
    for ranks in [4usize, 6, 8] {
        let mut world = World::new(ranks).warm();
        let all: Vec<u8> = (0..ranks as u8).collect();
        let ticket = world.request(3, 0, 0, 0, &all);
        world.waves(4 * ranks);
        assert_eq!(world.board.state(ticket), State::Complete, "{ranks} Sparks");
        assert!(world.landed(0, 0, 3, 0, ranks));
        let mut gaps = std::collections::BTreeMap::<u64, std::collections::BTreeSet<usize>>::new();
        for (rank, _, at) in &world.puller.link.log { gaps.entry(at / (WAVE_NS + GAP_NS)).or_default().insert(*rank); }
        assert!(gaps.values().all(|ranks| ranks.len() <= READERS), "{ranks} Sparks: {gaps:?}");
    }
}

#[test]
fn a_post_earlier_than_announced_leaves_one_piece_open_and_lowers_the_allowance() {
    let mut world = World::new(3).warm();
    let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
    world.waves(3);
    assert_eq!(world.puller.allowance(), BATCH);
    // A prefill unit is posted 60 us after the landing instead of 210.
    let before = world.puller.link.data().len();
    world.wave_with(WAVE_NS, 60_000);
    let posted = world.now();
    world.wave_with(3 * WAVE_NS, GAP_NS);
    let started_after: Vec<_> = world.puller.link.log.iter().filter(|entry| entry.2 >= posted && entry.2 < posted + 3 * WAVE_NS).collect();
    assert!(started_after.is_empty(), "nothing starts while the unit is out: {started_after:?}");
    assert!(world.puller.link.data().len() - before <= 3 + 9, "at most one piece per Spark was open at the post");
    assert_eq!((world.puller.counts.late, world.puller.allowance()), (3, 0), "three late pieces: 3, 1, 0");
    // After 16 gaps one piece is tried again, and clean gaps bring the rest back.
    world.waves(20);
    assert!(world.puller.allowance() >= 1);
    world.waves(200);
    assert_eq!((world.puller.allowance(), world.board.state(ticket)), (BATCH, State::Complete));
}

#[test]
fn idle_time_is_used_and_ends_when_a_job_reaches_the_worker() {
    let mut world = World::new(2).warm();
    let ticket = world.request(7, 0, 0, 0, &[0, 1]);
    // The burst is over. For 2 ms nothing more than the gap's reads happens.
    world.rest(IDLE_AFTER_NS - GAP_NS);
    let in_gap = world.puller.link.data().len();
    assert!(in_gap <= 2 * BATCH);
    world.rest(40_000_000);
    assert_eq!(world.board.state(ticket), State::Complete, "40 pieces without one wave");
    assert!(world.landed(0, 0, 7, 0, 2));
    // A new burst: once the job is with the worker, nothing starts, though no wave is posted yet.
    let second = world.request(7, 0, 0, 0, &[0, 1]);
    world.rest(400_000);
    assert!(world.puller.link.data().len() > 40);
    world.v.queued += 1;
    world.run(100_000);
    let started = world.puller.link.log.len();
    world.run(1_000_000);
    assert_eq!(world.puller.link.log.len(), started);
    assert_eq!(world.board.state(second), State::Landing);
}

#[test]
fn a_ticket_ends_stalled_with_chances_and_starved_without() {
    // The Spark never produces: every gap is a chance.
    let mut world = World::new(1).warm();
    world.sparks[0].copier.delay = usize::MAX;
    let stalled = world.request(3, 0, 0, 0, &[0]);
    world.waves(STALL_GAPS as usize - 10);
    assert_eq!(world.board.state(stalled), State::Ordered);
    world.waves(20);
    assert_eq!(world.board.state(stalled), State::Failed(Failure::Stalled));
    // Continuous prefill: waves without a gap, so no chance at all for 30 s.
    let mut world = World::new(1).warm();
    let starved = world.request(3, 0, 0, 0, &[0]);
    (world.v.queued, world.v.posts, world.v.post_ns) = (world.v.posts + 2, world.v.posts + 1, world.now());
    for _ in 0..29 { world.puller.link.now += 1_000_000_000; world.run(TICK_NS); }
    assert_eq!(world.board.state(starved), State::Queued);
    world.puller.link.now += 1_000_000_000;
    world.run(TICK_NS);
    assert_eq!(world.board.state(starved), State::Failed(Failure::Starved));
}

#[test]
fn work_without_a_credit_is_kept_and_completions_still_come_in() {
    let mut world = World::new(1).warm();
    let ticket = world.request(3, 0, 0, 0, &[0]);
    world.waves(1);
    // A read is open when the budget closes: it is taken in, nothing new starts, nothing is lost.
    world.land();
    while world.puller.link.open[0].is_none() { world.run(TICK_NS); }
    world.puller.link.refuse = true;
    world.run(GAP_NS);
    assert!(world.puller.link.open[0].is_none() && world.puller.counts.refused > 0);
    world.waves(3);
    assert_ne!(world.board.state(ticket), State::Complete);
    world.puller.link.refuse = false;
    world.waves(4);
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(0, 0, 3, 0, 1));
}

#[test]
fn an_order_the_spark_refuses_ends_only_its_ticket() {
    let mut world = World::new(1).warm();
    world.serial += 1;
    let wrong = world.board.open(world.serial).unwrap();
    let now = world.now();
    world.puller.request(wrong, ExpertKey { layer: 3, expert: 0 }, 0, 0, &[Share { rank: 0, bytes: 77 }], now);
    let right = world.request(3, 1, 0, 4 << 20, &[0]);
    world.waves(6);
    assert_eq!((world.board.state(wrong), world.board.state(right)), (State::Failed(Failure::Mismatch), State::Complete));
    assert!(!world.board.down());
}

#[test]
fn nothing_is_posted_when_the_waves_moved_since_the_pass_began() {
    let mut world = World::new(2).warm();
    world.rest(3_000_000);
    world.request(3, 0, 0, 0, &[0, 1]);
    let (now, v, posted) = (world.puller.link.now, world.v, world.puller.link.log.len());
    // A job reaches the wave worker, or a wave is posted, after the pass looked and before its first post.
    for moved in [View { queued: v.queued + 1, ..v }, View { queued: v.queued + 1, posts: v.posts + 1, post_ns: now, ..v }] {
        let mut looks = 0;
        world.puller.step(&mut || { looks += 1; (now, if looks == 1 { v } else { moved }) });
        assert_eq!((world.puller.link.log.len(), looks), (posted, 3), "the pass and one look per Spark");
    }
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.link.log.len(), posted + 2, "both Sparks get their order when nothing moved");
}

#[test]
fn a_spark_without_work_does_not_keep_the_thread_from_resting() {
    let mut world = World::new(2).warm();
    world.rest(3_000_000);
    // Only Spark 0 has an order, and its copies never complete: nothing can be read from either.
    world.sparks[0].copier.delay = usize::MAX;
    let ticket = world.request(3, 0, 0, 0, &[0]);
    world.rest(500_000);
    assert_eq!(world.board.state(ticket), State::Ordered);
    world.nexts.clear();
    world.rest(1_000_000);
    let sleeps = world.nexts.iter().filter(|next| matches!(next, Next::Sleep(_))).count();
    assert!(sleeps > world.nexts.len() / 4, "{sleeps} of {} passes ask for a sleep", world.nexts.len());
}

#[test]
fn the_stamps_never_show_a_gap_that_is_not_one() {
    let stamps = Stamps::default();
    assert!(stamps.view().gap() && stamps.view().idle());
    stamps.queued();
    assert!(stamps.view().gap() && !stamps.view().idle());
    stamps.posting(10);
    assert!(!stamps.view().gap());
    stamps.landed(20);
    assert_eq!(stamps.view(), View { queued: 1, posts: 1, lands: 1, post_ns: 10, land_ns: 20, place: 0 });
    // A worker that starts anew: what the last one left outstanding never lands.
    stamps.queued();
    stamps.queued();
    stamps.posting(30);
    stamps.restart(40);
    assert!(stamps.view().gap() && stamps.view().idle());
    assert_eq!(stamps.view().land_ns, 40);
}

#[test]
fn a_reply_that_ends_with_no_allowance_left_still_completes_in_idle_time() {
    let mut world = World::new(3).warm();
    let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
    world.waves(3);
    // The reply's last waves come earlier than the gaps before them: three late pieces.
    world.wave_with(WAVE_NS, 60_000);
    world.wave_with(3 * WAVE_NS, GAP_NS);
    assert_eq!(world.puller.allowance(), 0);
    // The reply ends here. No wave is posted any more, so no gap brings the allowance back.
    world.rest(60_000_000);
    assert_eq!(world.board.state(ticket), State::Complete, "idle time reads without the gaps' allowance");
    assert!(world.landed(0, 0, 7, 0, 3));
}

#[test]
fn every_open_ticket_makes_progress_through_any_change_between_decoding_and_idle() {
    progress_through_changes(0..4, 12);
}

/// The long form (8 minutes): run it after every change to the schedule, with `--ignored`.
#[test]
#[ignore = "8 minutes"]
fn every_open_ticket_makes_progress_through_any_change_long() {
    progress_through_changes(0..48, 24);
}

fn progress_through_changes(seeds: std::ops::Range<u64>, phases: usize) {
    for seed in seeds {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut random = |below: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        let mut world = World::new(3).warm();
        let lagging = (seed % 3) as usize;
        let mut ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
        for phase in 0..phases {
            world.sparks[lagging].copier.delay = random(4) as usize;
            let before = world.puller.counts.pieces;
            let idle = random(3) == 0;
            if idle {
                // Long enough for the idle rule to begin and one batch to come in.
                world.rest(6_000_000 + random(4_000_000));
            } else {
                for _ in 0..1 + random(60) {
                    // Now and then a wave is posted early or runs long, as at a reply's end.
                    match random(8) {
                        0 => world.wave_with(WAVE_NS, 40_000 + random(100_000)),
                        1 => world.wave_with(WAVE_NS / 2 + random(2 * WAVE_NS), GAP_NS),
                        _ => world.wave(),
                    }
                }
            }
            let now = world.board.state(ticket);
            assert!(!matches!(now, State::Failed(_)), "seed {seed} phase {phase}: {now:?}");
            if idle {
                assert!(world.puller.counts.pieces > before || now == State::Complete,
                    "seed {seed} phase {phase}: no piece in an idle spell, allowance {}", world.puller.allowance());
            }
            if now == State::Complete {
                assert!(world.landed(0, 0, 7, 0, 3), "seed {seed} phase {phase}");
                world.board.close(ticket);
                ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
            }
        }
    }
}

#[test]
fn a_reply_may_end_at_any_piece_of_an_expert() {
    // 20 pieces per Spark: the change to idle falls before the order, on every piece, and on the last one.
    for waves in 0..=9 {
        let mut world = World::new(3).warm();
        let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
        world.waves(waves);
        world.rest(60_000_000);
        assert_eq!(world.board.state(ticket), State::Complete, "the reply ended after {waves} waves");
        assert!(world.landed(0, 0, 7, 0, 3), "after {waves} waves");
        // And the opposite change: a new reply begins in the middle of the idle reads.
        let mut world = World::new(3).warm();
        let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
        world.rest(IDLE_AFTER_NS + 300_000 * waves as u64);
        world.waves(40);
        assert_eq!(world.board.state(ticket), State::Complete, "a reply began {waves} steps into idle time");
    }
}

#[test]
fn a_reply_that_ends_with_every_slot_unacknowledged_goes_on_in_idle_time() {
    let mut world = World::new(3).warm();
    let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
    world.waves(2);
    // One long wave: the Sparks copy until all 12 slots are full, the card reads nothing.
    (world.v.queued, world.v.posts, world.v.post_ns) = (world.v.posts + 2, world.v.posts + 1, world.now());
    for _ in 0..8 {
        for spark in &mut world.sparks { spark.step(BATCH).unwrap(); }
        world.run(WAVE_NS);
    }
    for spark in &world.sparks { let [_, begun, _, _, _, acknowledged] = spark.progress(); assert_eq!(begun - acknowledged, 12, "the ring is full"); }
    (world.v.lands, world.v.land_ns) = (world.v.lands + 1, world.now());
    world.rest(60_000_000);
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(0, 0, 7, 0, 3));
}

#[test]
fn an_acknowledgement_without_a_credit_at_the_change_is_sent_later() {
    let mut world = World::new(3).warm();
    let ticket = world.request(7, 0, 0, 0, &[0, 1, 2]);
    world.waves(4);
    // The port gives nothing for the first 5 ms of idle time: no acknowledgement goes out, the Sparks fill up and wait.
    world.puller.link.refuse = true;
    world.rest(5_000_000);
    assert_eq!(world.board.state(ticket), State::Landing);
    world.puller.link.refuse = false;
    world.rest(60_000_000);
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(0, 0, 7, 0, 3));
}

#[test]
fn whole_piece_link_rejects_partial_resume_before_posting() {
    let mut wire = Wire::new(1);
    let op = Op::Data { slot: 0, bytes: PIECE, card: 0, offset: 0 };
    assert!(wire.start_chunk(0, op, 0, PIECE / 2).is_err());
    assert!(wire.log.is_empty());
    assert_eq!(wire.start_chunk(0, op, 0, 0).unwrap(), Some(PIECE));
}

#[test]
fn the_trace_record_names_what_the_schedule_goes_by() {
    let mut world = World::new(1).warm();
    world.request(3, 1, 0, 0, &[0]);
    world.waves(4);
    let (record, counts) = (world.puller.record(77), world.puller.counts);
    assert_eq!((record["type"].as_str(), record["ns"].as_u64(), record["pieces"].as_u64()), (Some("pull"), Some(77), Some(3)));
    assert_eq!(record["longest_pass_us"].as_u64(), Some(counts.longest_pass_ns / 1_000));
    assert_eq!([&record["allowance"], &record["gap_us"], &record["round_trip_us"]].map(|v| v.as_u64()), [Some(3), Some(GAP_NS / 1_000), Some(WAVE_NS / 1_000)]);
}

const SHORT_NS: u64 = 66_000;
const LONG_NS: u64 = 330_000;
impl World {
    /// Waves of one step: each place with the gap that follows its wave.
    fn steps(&mut self, count: usize, gaps: &[(u64, u64)]) {
        for _ in 0..count { for &(place, gap) in gaps { self.v.place = place; self.wave_with(WAVE_NS, gap); } }
    }
    /// Data reads as (gap's place, started after the landing), for waves in the order of `gaps` since `from`.
    fn reads(&self, from: u64, gaps: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let step: u64 = gaps.iter().map(|gap| WAVE_NS + gap.1).sum();
        self.puller.link.data().iter().filter(|read| read.2 >= from).map(|read| {
            let mut at = (read.2 - from) % step;
            for &(place, gap) in gaps {
                if at < WAVE_NS + gap { return (place, at.checked_sub(WAVE_NS).expect("a read started while a wave was out")); }
                at -= WAVE_NS + gap;
            }
            unreachable!()
        }).collect()
    }
}

#[test]
fn a_long_gap_is_used_in_full_beside_layers_with_short_ones() {
    let gaps = [(1, SHORT_NS), (2, SHORT_NS), (3, LONG_NS), (4, SHORT_NS)];
    let mut world = World::new(2);
    world.steps(20, &gaps);
    let (ticket, from) = (world.request(7, 0, 0, 0, &[0, 1]), world.now());
    world.steps(8, &gaps);
    // 20 pieces per Spark, `BATCH` in every long gap; the short ones hold one at most.
    assert_eq!(world.board.state(ticket), State::Complete);
    assert!(world.landed(0, 0, 7, 0, 2));
    let reads = world.reads(from, &gaps);
    let long = reads.iter().filter(|read| read.0 == 3).count();
    assert!(long >= 2 * BATCH * 4, "{long} of {} pieces in the long gaps", reads.len());
    for &(place, at) in &reads {
        let gap = gaps.iter().find(|gap| gap.0 == place).unwrap().1;
        assert!(at + world.puller.link.piece_ns <= gap, "a read {at} ns into the gap of {gap} ns after place {place}");
    }
    assert_eq!((world.puller.counts.late, world.puller.allowance()), (0, BATCH));
}

#[test]
fn a_gap_that_shrank_bounds_its_own_place_after_two_steps() {
    let (before, after) = ([(1, LONG_NS), (2, LONG_NS)], [(1, LONG_NS), (2, 90_000)]);
    let mut world = World::new(1);
    world.steps(20, &before);
    world.request(7, 0, 0, 0, &[0]);
    world.steps(2, &before);
    assert_eq!(world.puller.counts.late, 0);
    // The first two short gaps come unannounced and may catch a read each; no later one does.
    world.steps(2, &after);
    assert!(world.puller.counts.late <= 2);
    let (late, from) = (world.puller.counts.late, world.now());
    world.request(7, 0, 0, 20 << 20, &[0]);
    world.steps(12, &after);
    assert_eq!(world.puller.counts.late, late);
    let reads = world.reads(from, &after);
    assert!(reads.iter().filter(|read| read.0 == 1).count() > reads.iter().filter(|read| read.0 == 2).count(), "{reads:?}");
}

#[test]
fn a_place_seen_too_rarely_goes_by_the_common_bound() {
    let known = [(1, SHORT_NS), (2, LONG_NS)];
    let mut world = World::new(1);
    world.steps(20, &known);
    // Long gaps after place 9. Each counts from the next post on: the last one is still open here.
    for _ in 0..PLACE_KNOWN - 1 { world.steps(3, &known); world.steps(1, &[(9, LONG_NS)]); }
    world.v.place = 9;
    world.land();
    world.run(TICK_NS);
    assert_eq!((world.puller.places[&9].0.len(), world.puller.gap_ns), (PLACE_KNOWN - 1, SHORT_NS), "seven are not enough to go by");
    world.run(LONG_NS - TICK_NS);
    // The eighth is, and it holds for that place only.
    for (place, bound) in [(9, LONG_NS), (1, SHORT_NS), (2, LONG_NS)] {
        world.v.place = place;
        world.land();
        world.run(TICK_NS);
        assert_eq!(world.puller.gap_ns, bound, "place {place}");
        world.run(bound - TICK_NS);
    }
}

#[test]
fn a_pause_between_steps_is_no_gap_of_its_place() {
    let gaps = [(1, SHORT_NS), (2, 3_000_000)];
    let mut world = World::new(1);
    // The first wave of all: nothing has landed before it, so no gap ends with its post.
    world.v.place = 1;
    world.wave_with(WAVE_NS, SHORT_NS);
    assert!(world.puller.gaps.0.is_empty() && world.puller.places.is_empty());
    world.steps(20, &gaps);
    assert!(!world.puller.places.contains_key(&2) && world.puller.places[&1].shortest_but_one() == SHORT_NS);
}

#[test]
fn one_freak_gap_does_not_close_a_place() {
    let gaps = [(1, SHORT_NS), (2, LONG_NS)];
    let mut world = World::new(1);
    world.steps(20, &gaps);
    world.steps(1, &[(1, SHORT_NS), (2, 2 * TICK_NS)]);
    let ticket = world.request(7, 0, 0, 0, &[0]);
    world.steps(9, &gaps);
    assert_eq!((world.board.state(ticket), world.puller.counts.late), (State::Complete, 0));
    let mut few = Recent::default();
    assert_eq!(few.shortest_but_one(), 0);
    for (value, but_one) in [(50, 0), (70, 70), (60, 60), (40, 50), (40, 40)] { few.push(value); assert_eq!(few.shortest_but_one(), but_one); }
}

#[test]
fn the_stamps_never_name_a_later_waves_place_in_a_gap() {
    let (stamps, stop, gaps) = (Stamps::default(), AtomicBool::new(false), AtomicU64::new(0));
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| while !stop.load(Relaxed) {
            let view = stamps.view();
            if view.gap() && view.posts > 0 {
                assert_eq!(view.place, view.posts << 1, "the place of another wave");
                // The post can be the next wave's already, but then it is later than the landing.
                assert!(view.post_ns >= view.land_ns || view.land_ns - view.post_ns == 5, "the landing of another wave: {view:?}");
                gaps.fetch_add(1, Relaxed);
            }
        });
        // Until the reader has looked into many gaps, however late it starts; a failed one ends the loop.
        let mut wave = 0;
        while (wave < 400_000 || gaps.load(Relaxed) < 10_000) && !reader.is_finished() {
            wave += 1;
            stamps.posting(10 * u64::from(wave));
            stamps.at(wave, false);
            stamps.landed(10 * u64::from(wave) + 5);
            if wave % 8 == 0 { std::thread::yield_now(); }
        }
        stop.store(true, Relaxed);
        reader.join().unwrap();
    });
    let place = |prefill| { stamps.at(5, prefill); stamps.view().place };
    assert_ne!(place(false), place(true), "prefill and decode of a layer are followed by different gaps");
}

/// Uneven gaps, a Spark whose copies take long, a full ring that wraps, a cancelled order and a second ticket:
/// what arrives is right, nothing starts outside a gap, and an acknowledged slot is the only one written again.
#[test]
fn slow_copies_a_cancel_and_a_wrapping_ring_keep_the_bytes_right_over_uneven_gaps() {
    let gaps = [(1, SHORT_NS), (3, LONG_NS), (4, 150_000), (6, 600_000)];
    let mut world = World::new(2);
    world.steps(16, &gaps);
    let from = world.now();
    let first = world.request(7, 0, 0, 0, &[0, 1]);
    let dropped = world.request(3, 1, 0, 24 << 20, &[0, 1]);
    let last = world.request(3, 2, 0, 28 << 20, &[0, 1]);
    for round in 0..14 {
        // The copies of the next batch are seen as finished only after that many looks: longer than a gap.
        world.sparks[round % 2].copier.delay = 400;
        world.steps(1, &gaps);
        if round == 1 {
            assert_eq!(world.board.state(dropped), State::Ordered);
            world.puller.cancel(dropped);
        }
        for spark in &world.sparks {
            let [_, begun, ready, .., acknowledged] = spark.progress();
            assert!(begun <= acknowledged + SLOTS as u64 && ready <= begun);
        }
    }
    assert_eq!([first, dropped, last].map(|ticket| world.board.state(ticket)), [State::Complete, State::Cancelled, State::Complete]);
    assert!(world.landed(0, 0, 7, 0, 2) && world.landed(0, 28 << 20, 3, 2, 2));
    assert_eq!((world.puller.counts.discarded, world.puller.counts.late), (0, 0));
    assert!(world.reads(from, &gaps).len() >= 2 * (20 + 3), "every piece of both tickets");
}

#[test]
fn a_piece_out_of_sequence_ends_its_ticket_and_is_not_read() {
    let mut world = World::new(1).warm();
    let ticket = world.request(3, 1, 0, 0, &[0]);
    world.waves(1);
    world.land();
    world.sparks[0].step(0).unwrap();
    let slot = world.puller.link.arenas[0].word(STATUS, NUMBERS);
    assert_eq!(slot.load(Acquire), ring::number(ticket.serial, 0));
    // The order's third piece where its first is due: its bytes would go to the wrong place.
    slot.store(ring::number(ticket.serial, 2), Release);
    world.run(GAP_NS);
    assert_eq!(world.board.state(ticket), State::Failed(Failure::Mismatch));
    assert!(world.puller.link.data().is_empty());
}

/// Reads take longer than any gap for a while, seen while idle so that none is late: the piece time then
/// keeps every gap closed, and only a read could correct it.
fn after_a_slow_spell() -> World {
    let mut world = World::new(1).warm();
    world.puller.link.piece_ns = 266_000;
    let slow = world.request(7, 0, 0, 0, &[0]);
    world.rest(9_000_000);
    assert_eq!((world.board.state(slow), world.puller.allowance(), world.puller.counts.late), (State::Complete, BATCH, 0));
    assert!(world.puller.piece_ns > GAP_NS);
    world
}

#[test]
fn pulls_go_on_after_a_slow_spell_left_the_piece_time_above_every_gap() {
    let mut world = after_a_slow_spell();
    world.puller.link.piece_ns = 50_000;
    let (ticket, before) = (world.request(3, 1, 0, 20 << 20, &[0]), world.puller.link.data().len());
    // The order goes out in the first gap and the pieces are ready from the second or third on.
    world.waves(12);
    assert_eq!(world.puller.link.data().len(), before, "the old piece time still holds");
    world.waves(9);
    assert_eq!((world.board.state(ticket), world.puller.counts.late), (State::Complete, 0));
    assert!(world.landed(0, 20 << 20, 3, 1, 1) && world.puller.piece_ns < GAP_NS);
}

#[test]
fn reads_that_stay_too_slow_for_the_gaps_are_tried_once_in_sixteen() {
    let mut world = after_a_slow_spell();
    world.request(7, 0, 0, 0, &[0]);
    let before = world.puller.link.data().len();
    world.waves(160);
    let tried = world.puller.link.data().len() - before;
    // Two at first (three pieces allowed, then one), then one after every sixteen gaps without.
    assert!((8..=2 + 160 / 16).contains(&tried), "{tried} reads in 160 gaps");
    assert_eq!(world.puller.counts.late, tried as u64);
    assert!(world.puller.allowance() <= 1);
}

#[test]
fn only_gaps_without_a_read_and_only_too_long_a_piece_time_count_towards_a_new_start() {
    // A read while idle says nothing about the gaps: the count of a backed-off link stays.
    let mut world = World::new(1).warm();
    (world.puller.allowance, world.puller.dry) = (0, 10);
    let ticket = world.request(3, 1, 0, 0, &[0]);
    world.rest(4_000_000);
    assert_eq!(world.board.state(ticket), State::Complete);
    // The gaps are counted at the next post: five more, and the sixteenth starts over.
    for dry in 10..16 {
        assert_eq!((world.puller.dry, world.puller.allowance), (dry, 0));
        world.waves(1);
    }
    assert_eq!((world.puller.dry, world.puller.allowance), (0, 1));
    // Gaps too short even for a normal piece: the measured time is kept, the start's would be longer.
    let mut world = World::new(1);
    world.steps(20, &[(1, 52_000)]);
    for _ in 0..8 { world.puller.pieces.push(48_000); }
    world.puller.piece_ns = 48_000;
    world.request(3, 1, 0, 0, &[0]);
    world.steps(40, &[(1, 52_000)]);
    assert_eq!((world.puller.piece_ns, world.puller.pieces.0.len(), world.puller.dry), (48_000, 8, 0));
}

#[test]
fn a_long_prefill_does_not_make_the_thread_sleep_through_the_short_waves_after_it() {
    const SHORT_WAVE_NS: u64 = 100_000;
    // Fewer and more long waves than the thread remembers. With 216 us a sleep by the long ones, 6.3 ms and 50 us
    // late, ends 30 us after a post: inside a wave, again and again.
    for (long, gap_ns) in [(12, GAP_NS), (70, GAP_NS), (70, 216_000)] {
        let mut world = World::new(1);
        for _ in 0..40 { world.wave_with(SHORT_WAVE_NS, gap_ns); }
        world.sleeps = true;
        // An expert is on its way during the prefill, and its copies take until the end of it.
        world.sparks[0].copier.delay = usize::MAX;
        let ticket = world.request(3, 1, 0, 0, &[0]);
        for _ in 0..long { world.wave_with(9_000_000, GAP_NS); }
        world.sparks[0].copier.delay = 0;
        for _ in 0..150 { world.wave_with(SHORT_WAVE_NS, gap_ns); }
        assert_eq!(world.board.state(ticket), State::Complete, "after {long} long waves, gaps of {gap_ns} ns");
        // Twenty pieces at up to three in a gap.
        let ticket = world.request(7, 0, 0, 0, &[0]);
        world.nexts.clear();
        for _ in 0..30 { world.wave_with(SHORT_WAVE_NS, gap_ns); }
        assert_eq!(world.board.state(ticket), State::Complete, "after {long} long waves, gaps of {gap_ns} ns");
        assert!(world.nexts.iter().any(|next| matches!(next, Next::Sleep(_))), "it still sleeps, but not for long");
    }
}

/// Whatever the period of the short waves: after at most two sleeps by the old estimate the thread knows better.
#[test]
fn a_sleep_that_is_too_long_corrects_itself_at_every_length_of_the_gaps() {
    const WAVE_NS: u64 = 100_000;
    for gap_ns in (100_000..=400_000).step_by(4_000) {
        let mut world = World::new(1);
        for _ in 0..40 { world.wave_with(WAVE_NS, gap_ns); }
        world.sleeps = true;
        for _ in 0..64 { world.puller.trips.push(9_000_000); }
        world.puller.round_trip_ns = 9_000_000;
        world.request(7, 0, 0, 0, &[0]);
        for _ in 0..3 * 6_350_000 / (WAVE_NS + gap_ns) { world.wave_with(WAVE_NS, gap_ns); }
        assert!(world.puller.round_trip_ns <= WAVE_NS + TICK_NS, "gaps of {gap_ns} ns: {} ns", world.puller.round_trip_ns);
    }
}

#[test]
fn one_freak_wave_and_stamps_of_two_waves_do_not_change_the_sleep() {
    // The first wave alone says nothing about the next: it can be a prefill's.
    let mut world = World::new(1);
    world.request(3, 1, 0, 0, &[0]);
    world.wave_with(9_000_000, GAP_NS);
    world.nexts.clear();
    world.wave();
    assert!(!world.nexts.iter().any(|next| matches!(next, Next::Sleep(ns) if *ns > WAVE_NS)), "{:?}", world.puller.round_trip_ns);
    let mut world = World::new(1).warm();
    let known = world.puller.round_trip_ns;
    assert!(known.abs_diff(WAVE_NS) <= TICK_NS, "{known}");
    world.wave_with(2 * TICK_NS, GAP_NS);
    assert_eq!(world.puller.round_trip_ns, known, "one short wave");
    let now = world.now();
    for i in 1..3 {
        // The look met a post: the wave that landed is known, but the post's time is the next wave's already.
        let v = View { lands: world.v.lands + i, posts: world.v.posts + i, post_ns: now + 10, land_ns: now, ..world.v };
        world.puller.observe(now + 20, v);
        // A wave is out: its post does not belong to the landing before it.
        let v = View { lands: v.lands, posts: v.posts + 1, post_ns: now - 10, land_ns: now, ..v };
        world.puller.observe(now + 20, View { lands: v.lands + 10, posts: v.posts + 10, ..v });
    }
    assert_eq!(world.puller.round_trip_ns, known);
}

#[test]
fn wants_read_announces_only_active_card_and_stays_sticky_while_refused() {
    let mut world = World::new(2);
    world.puller.link.now = IDLE_AFTER_NS + 1_000_000;
    let t0 = world.request(7, 0, 0, 0, &[0]);
    let t1 = world.request(7, 0, 1, 0, &[1]);
    // Submit both orders while free without producing pieces yet so both ranks settle in Rest.
    for _ in 0..200 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        assert!(world.puller.link.wants_read.iter().filter(|&&w| w).count() <= 1, "at most one active card requests reads");
        if world.board.state(t0) == State::Ordered
            && world.board.state(t1) == State::Ordered
            && world.puller.ranks.iter().all(|r| r.writes.is_empty() && r.open.is_none() && r.phase == Phase::Rest)
        {
            break;
        }
    }
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Ordered, State::Ordered));
    assert!(world.puller.ranks.iter().all(|r| r.writes.is_empty() && r.open.is_none() && r.phase == Phase::Rest));
    world.puller.link.refuse = true;
    // Step past REST_NS so both ranks try Op::Head and get refused while remaining in Rest.
    for _ in 0..50 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        assert!(world.puller.link.wants_read.iter().filter(|&&w| w).count() <= 1);
    }
    assert!(world.puller.ranks.iter().all(|r| r.phase == Phase::Rest));
    assert!(world.puller.counts.refused > 0);
    let pinned = world.puller.card.expect("an active card must stay selected while refused");
    assert!(world.puller.link.wants_read[pinned as usize]);
    assert!(!world.puller.link.wants_read[1 - pinned as usize]);
    assert_eq!(world.puller.link.wants, [true, true]);
    world.puller.link.wants_read_changes.clear();
    for _ in 0..100 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        assert_eq!(world.puller.card, Some(pinned), "refused read must not flap active card");
    }
    assert!(world.puller.link.wants_read_changes.is_empty(), "read waiter must not reset while refused");
    // Once credits resume and Sparks produce, both tickets finish and both want flags clear.
    world.puller.link.refuse = false;
    world.rest(40_000_000);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Complete, State::Complete));
    assert_eq!(world.puller.link.wants, [false, false]);
    assert_eq!(world.puller.link.wants_read, [false, false]);
}

/// Submits orders for two idle cards (`t0` on rank 0 / card 0, `t1` on rank 1 / card 1),
/// waits until both ranks settle in `Phase::Rest` with orders queued, and returns `(t0, t1)`.
fn settle_two_idle_cards(world: &mut World) -> (Ticket, Ticket) {
    world.puller.link.now = IDLE_AFTER_NS + 1_000_000;
    let t0 = world.request(7, 0, 0, 0, &[0]);
    let t1 = world.request(7, 0, 1, 0, &[1]);
    for _ in 0..200 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if world.board.state(t0) == State::Ordered
            && world.board.state(t1) == State::Ordered
            && world.puller.ranks.iter().all(|r| r.writes.is_empty() && r.open.is_none() && r.phase == Phase::Rest)
        {
            break;
        }
    }
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Ordered, State::Ordered));
    assert!(world.puller.ranks.iter().all(|r| r.writes.is_empty() && r.open.is_none() && r.phase == Phase::Rest));
    (t0, t1)
}

#[test]
fn drained_card_drops_sticky_and_lets_other_card_complete() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    world.puller.link.refuse = true;
    for _ in 0..50 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
    }
    assert!(world.puller.counts.refused > 0);
    let pinned = world.puller.card.expect("refused card starts sticky");
    let other = 1 - pinned;
    assert!(world.puller.card_refused && world.puller.card_refused_since.is_some());
    assert!(world.puller.link.wants_read[pinned as usize] && !world.puller.link.wants_read[other as usize]);
    let drained_at = world.now();
    world.puller.link.draining[pinned as usize] = true;
    world.puller.link.refuse = false;
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(other), "draining card must drop sticky immediately");
    assert_eq!(world.puller.card_refused_since, None);
    assert!(world.puller.link.wants_read[other as usize] && !world.puller.link.wants_read[pinned as usize]);
    let (t_pinned, t_other) = if pinned == 0 { (t0, t1) } else { (t1, t0) };
    world.rest(40_000_000);
    assert_eq!(world.board.state(t_other), State::Complete);
    assert!(world.landed(other as usize, 0, 7, 0, 1));
    assert!(world.now() - drained_at < REFUSAL_STICKY_NS, "healthy card finished without waiting for 2 * TURN_AFTER");
    assert_eq!(world.board.state(t_pinned), State::Ordered);
    assert_eq!(world.puller.card, Some(pinned), "lone draining card keeps its own card rather than charging healthy last_card");
    assert_eq!(world.puller.link.wants_read, [false, false]);
    world.puller.link.draining[pinned as usize] = false;
    world.rest(40_000_000);
    assert_eq!(world.board.state(t_pinned), State::Complete);
    assert!(world.landed(pinned as usize, 0, 7, 0, 1));
    assert_eq!(world.puller.link.wants, [false, false]);
    assert_eq!(world.puller.link.wants_read, [false, false]);
}

#[test]
fn persistent_read_refusal_yields_after_two_turn_after() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    world.puller.link.refuse = true;
    for _ in 0..50 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
    }
    let pinned = world.puller.card.expect("active card selected");
    let other = 1 - pinned;
    let refused_at = world.puller.card_refused_since.expect("refusal timestamp recorded");
    assert!(world.puller.link.wants_read[pinned as usize] && !world.puller.link.wants_read[other as usize]);
    world.puller.link.wants_read_changes.clear();
    // Strictly before 2 * TURN_AFTER: sticky stays held without resetting the read waiter.
    world.puller.link.now = refused_at + REFUSAL_STICKY_NS - 1;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(pinned), "must remain sticky strictly before 2 * TURN_AFTER");
    assert!(world.puller.link.wants_read_changes.is_empty());
    // At exactly 2 * TURN_AFTER: yields to the other non-draining card and resets refusal timer.
    world.puller.link.now = refused_at + REFUSAL_STICKY_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(other), "must yield once 2 * TURN_AFTER elapsed");
    assert!(world.puller.link.wants_read[other as usize] && !world.puller.link.wants_read[pinned as usize]);
    world.puller.link.refuse = false;
    world.rest(40_000_000);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Complete, State::Complete));
    assert!(world.landed(0, 0, 7, 0, 1) && world.landed(1, 0, 7, 0, 1));
}

#[test]
fn idle_stall_tracks_only_the_active_card() {
    // Part A: sustained chunked progress on card 0 past STALL_IDLE_NS does not stall waiting card 1.
    let mut world = World::new(2);
    world.puller.link.now = IDLE_AFTER_NS + 1_000_000;
    world.puller.link.chunk = Some(16 << 10);
    world.puller.link.piece_ns = 15_000_000;
    let t0 = world.request(3, 0, 0, 0, &[0]);
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(0));
    let t1 = world.request(3, 0, 1, 0, &[1]);
    let mut data_start = None;
    let mut t1_idle_before_data = None;
    for _ in 0..200_000 {
        let next_open = world.puller.link.open.iter().filter_map(|o| o.map(|(_, at)| at)).min();
        let next_rest = world.puller.ranks.iter().filter(|r| r.wants()).map(|r| r.rest_until).filter(|&t| t > world.now()).min();
        let target = [next_open, next_rest].into_iter().flatten().min().unwrap_or(world.now() + TICK_NS);
        world.puller.link.now = target.max(world.now() + TICK_NS);
        for spark in &mut world.sparks { spark.step(BATCH).unwrap(); }
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if data_start.is_none() && world.puller.ranks[0].phase == Phase::Data {
            assert_eq!(world.puller.card, Some(0));
            data_start = Some(world.now());
            t1_idle_before_data = Some(world.puller.open.iter().find(|o| o.ticket == t1).unwrap().idle_ns);
        }
        if world.puller.counts.pieces >= BATCH as u64 && world.puller.card == Some(1) { break; }
    }
    let data_elapsed = world.now() - data_start.expect("card 0 entered Phase::Data");
    assert!(data_elapsed > STALL_IDLE_NS, "card 0 ran past STALL_IDLE_NS: {data_elapsed} ns");
    assert!(world.puller.counts.pieces >= BATCH as u64);
    assert_eq!(world.puller.card, Some(1), "choose ran after card 0 completed its round");
    assert_eq!(
        world.puller.open.iter().find(|o| o.ticket == t1).unwrap().idle_ns,
        t1_idle_before_data.unwrap(),
        "waiting card 1 must gain zero idle_ns while card 0 is active"
    );
    // Run one more pass so pass()'s stall check executes on waiting card 1 after choose().
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.board.state(t1), State::Ordered, "waiting card 1 must not falsely stall while card 0 is active");
    world.puller.link.chunk = None;
    world.puller.link.piece_ns = 50_000;
    world.rest(40_000_000);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Complete, State::Complete));
    assert!(world.landed(0, 0, 3, 0, 1) && world.landed(1, 0, 3, 0, 1));

    // Part B: when active card 0 stops progressing while idle, card 0 still stalls at STALL_IDLE_NS.
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    world.sparks[0].copier.delay = usize::MAX;
    world.puller.link.draining[1] = true;
    // Step until card 0 is active and rank 0 returns to Phase::Rest (no open Op::Head).
    for _ in 0..20 {
        world.puller.link.now += REST_NS + TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if world.puller.card == Some(0) && world.puller.ranks.iter().all(|r| r.open.is_none() && r.phase == Phase::Rest) {
            break;
        }
    }
    assert_eq!(world.puller.card, Some(0));
    let t1_idle_before = world.puller.open.iter().find(|o| o.ticket == t1).unwrap().idle_ns;
    let stall_start = world.now();
    let step_and_drain_head = |world: &mut World, advance: u64| {
        world.puller.link.now += advance;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        while world.puller.ranks.iter().any(|r| r.open.is_some()) {
            world.puller.link.now += 10_000;
            let (now, v) = (world.puller.link.now, world.v);
            world.puller.step(&mut || (now, v));
        }
    };
    for _ in 0..18 {
        step_and_drain_head(&mut world, 50_000_000);
    }
    assert!(world.now() - stall_start < STALL_IDLE_NS);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Ordered, State::Ordered));
    for _ in 0..3 {
        step_and_drain_head(&mut world, 50_000_000);
    }
    assert_eq!(world.board.state(t0), State::Failed(Failure::Stalled));
    assert_eq!(world.board.state(t1), State::Ordered, "inactive card 1 must not accumulate active-card idle_ns");
    assert_eq!(world.puller.open.iter().find(|o| o.ticket == t1).unwrap().idle_ns, t1_idle_before);
}

/// Advances an idle two-card world until the active card has completed piece 0
/// (`Phase::Data`, `read == 1`, `open.is_none()`), with `refuse` left as requested.
fn reach_data_read_one_paused(world: &mut World, refuse_after: bool) -> u8 {
    let mut active = None;
    for _ in 0..500 {
        world.puller.link.now += TICK_NS;
        for spark in &mut world.sparks { spark.step(BATCH).unwrap(); }
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if let Some(card) = world.puller.card {
            let rank = card as usize;
            if world.puller.ranks[rank].phase == Phase::Data
                && world.puller.ranks[rank].read == 0
                && world.puller.ranks[rank].open.is_some()
            {
                active = Some(card);
                break;
            }
        }
    }
    let card = active.expect("entered Phase::Data with piece 0 in flight");
    let rank = card as usize;
    let complete_at = world.puller.link.open[rank].expect("piece 0 open").1;
    // Refuse piece 1 on piece 0's completion pass so the rank rests at read == 1, open == None.
    world.puller.link.refuse = true;
    world.puller.link.now = complete_at;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.ranks[rank].phase, Phase::Data);
    assert_eq!(world.puller.ranks[rank].read, 1);
    assert!(world.puller.ranks[rank].open.is_none());
    world.puller.link.refuse = refuse_after;
    card
}

#[test]
fn drain_mid_phase_data_with_read_gt_zero_releases_card_and_completes_on_resume() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    let pinned = reach_data_read_one_paused(&mut world, false);
    let other = 1 - pinned;
    let (t_pinned, t_other) = if pinned == 0 { (t0, t1) } else { (t1, t0) };
    let pieces_before = world.puller.counts.pieces;
    let drained_at = world.now();
    world.puller.link.draining[pinned as usize] = true;
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_ne!(world.puller.ranks[pinned as usize].phase, Phase::Data, "must abandon unconfirmed Phase::Data");
    assert_eq!(world.puller.ranks[pinned as usize].read, 0);
    assert_eq!(world.puller.ranks[pinned as usize].partial, 0);
    assert!(world.puller.ranks[pinned as usize].plan.is_empty());
    assert_eq!(world.puller.card, Some(other), "must release draining card immediately mid-Phase::Data");
    assert_eq!(world.puller.counts.pieces, pieces_before, "unconfirmed piece must not be counted");
    world.rest(40_000_000);
    assert_eq!(world.board.state(t_other), State::Complete);
    assert!(world.landed(other as usize, 0, 7, 0, 1));
    assert!(world.now() - drained_at < STARVE_NS);
    assert_eq!(world.board.state(t_pinned), State::Ordered);
    world.puller.link.draining[pinned as usize] = false;
    world.rest(40_000_000);
    assert_eq!(world.board.state(t_pinned), State::Complete);
    assert!(world.landed(pinned as usize, 0, 7, 0, 1));
}

#[test]
fn cancel_mid_phase_data_on_draining_card_settles_without_head() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    let pinned = reach_data_read_one_paused(&mut world, false);
    let other = 1 - pinned;
    let (t_pinned, t_other) = if pinned == 0 { (t0, t1) } else { (t1, t0) };
    let ops_before = world.puller.link.log.iter().filter(|e| e.0 == pinned as usize).count();
    world.puller.link.draining[pinned as usize] = true;
    world.puller.cancel(t_pinned);
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.board.state(t_pinned), State::Cancelled, "cancel settles without Phase::After Op::Head on draining card");
    let new_pinned_ops: Vec<_> = world.puller.link.log.iter().filter(|e| e.0 == pinned as usize).skip(ops_before).collect();
    assert!(new_pinned_ops.iter().all(|(_, op, _)| !matches!(op, Op::Head | Op::Data { .. })), "must not issue Op::Head or Op::Data after abandoning draining card: {new_pinned_ops:?}");
    assert_eq!(world.puller.card, Some(other));
    world.rest(40_000_000);
    assert_eq!(world.board.state(t_other), State::Complete);
    assert!(world.landed(other as usize, 0, 7, 0, 1));
    world.puller.link.draining[pinned as usize] = false;
    let next = world.request(3, 1, pinned, 0, &[pinned]);
    world.rest(40_000_000);
    assert_eq!(world.board.state(next), State::Complete);
    assert!(world.landed(pinned as usize, 0, 3, 1, 1));
}

#[test]
fn drain_mid_phase_data_with_partial_and_open_read_waits_then_releases() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    world.puller.link.chunk = Some(128 << 10);
    world.puller.link.piece_ns = 100_000;
    let mut pinned = None;
    for _ in 0..500 {
        world.puller.link.now += TICK_NS;
        for spark in &mut world.sparks { spark.step(BATCH).unwrap(); }
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if let Some(card) = world.puller.card {
            let rank = card as usize;
            if world.puller.ranks[rank].phase == Phase::Data
                && world.puller.ranks[rank].partial > 0
                && world.puller.ranks[rank].open.is_some()
            {
                pinned = Some(card);
                break;
            }
        }
    }
    let pinned = pinned.expect("entered Phase::Data with partial > 0 and an in-flight read");
    let other = 1 - pinned;
    let rank = pinned as usize;
    let (t_pinned, t_other) = if pinned == 0 { (t0, t1) } else { (t1, t0) };
    let open_before = world.puller.link.open[rank];
    let partial_before = world.puller.ranks[rank].partial;
    let ops_before = world.puller.link.log.iter().filter(|e| e.0 == rank).count();
    let drained_at = world.now();
    world.puller.link.draining[rank] = true;
    // While the in-flight chunk is still running, drain must not disturb it or switch cards.
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert!(world.puller.ranks[rank].open.is_some());
    assert_eq!(world.puller.ranks[rank].phase, Phase::Data);
    assert_eq!(world.puller.ranks[rank].partial, partial_before);
    assert_eq!(world.puller.link.open[rank], open_before);
    assert_eq!(world.puller.card, Some(pinned));
    // Advance until the in-flight chunk completes post-drain.
    let complete_at = open_before.unwrap().1;
    world.puller.link.now = complete_at;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert!(world.puller.ranks[rank].open.is_none());
    assert_eq!(world.puller.ranks[rank].phase, Phase::Rest, "abandons remainder immediately after in-flight read completes");
    assert_eq!(world.puller.ranks[rank].read, 0);
    assert_eq!(world.puller.ranks[rank].partial, 0);
    assert!(world.puller.ranks[rank].plan.is_empty());
    assert_eq!(world.puller.link.log.iter().filter(|e| e.0 == rank).count(), ops_before, "no follow-up op posted on draining card");
    // Next pass switches cleanly to healthy card.
    world.puller.link.now += TICK_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(other));
    world.puller.link.piece_ns = 50_000;
    world.rest(80_000_000);
    assert_eq!(world.board.state(t_other), State::Complete);
    assert!(world.landed(other as usize, 0, 7, 0, 1));
    assert!(world.now() - drained_at < STARVE_NS);
    assert_eq!(world.board.state(t_pinned), State::Ordered);
    world.puller.link.draining[rank] = false;
    world.rest(80_000_000);
    assert_eq!(world.board.state(t_pinned), State::Complete);
    assert!(world.landed(rank, 0, 7, 0, 1));
}

#[test]
fn persistent_refusal_mid_phase_data_yields_after_two_turn_after() {
    let mut world = World::new(2);
    let (t0, t1) = settle_two_idle_cards(&mut world);
    // Briefly refuse one read so card_refused_since is populated, then allow reads again
    // and verify the successful Op::Head grant clears the stale refusal timestamp.
    world.puller.link.refuse = true;
    for _ in 0..50 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if world.puller.card_refused_since.is_some() { break; }
    }
    let early_refused_at = world.puller.card_refused_since.expect("early refusal timestamp recorded");
    world.puller.link.refuse = false;
    let pinned = reach_data_read_one_paused(&mut world, true);
    let other = 1 - pinned;
    let rank = pinned as usize;
    assert!(world.puller.card_served);
    assert!(world.puller.card_refused);
    let refused_at = world.puller.card_refused_since.expect("new refusal timestamp recorded");
    assert!(refused_at > early_refused_at, "granted read must clear stale refusal timestamp before new refusal");
    assert_eq!(refused_at, world.now());
    // Strictly before 2 * TURN_AFTER: keeps waiting on pinned card in Phase::Data.
    world.puller.link.now = refused_at + REFUSAL_STICKY_NS - 1;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(pinned));
    assert_eq!(world.puller.ranks[rank].phase, Phase::Data);
    // At exactly 2 * TURN_AFTER: abandons unconfirmed Phase::Data and yields to other card.
    world.puller.link.now = refused_at + REFUSAL_STICKY_NS;
    let (now, v) = (world.puller.link.now, world.v);
    world.puller.step(&mut || (now, v));
    assert_eq!(world.puller.card, Some(other));
    assert_eq!(world.puller.ranks[rank].phase, Phase::Rest);
    assert_eq!(world.puller.ranks[rank].read, 0);
    assert_eq!(world.puller.ranks[rank].partial, 0);
    assert!(world.puller.ranks[rank].plan.is_empty());
    // `choose()` cleared the old refusal timestamp and switched to `other`; `lane()` then
    // immediately tried `other` while `refuse` was still true, recording a fresh timestamp at `now`.
    assert_eq!(world.puller.card_refused_since, Some(now));
    assert_ne!(world.puller.card_refused_since, Some(refused_at));
    world.puller.link.refuse = false;
    world.rest(40_000_000);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Complete, State::Complete));
    assert!(world.landed(0, 0, 7, 0, 1) && world.landed(1, 0, 7, 0, 1));
}

#[test]
fn all_draining_cards_back_off_without_refusals_or_idle_stall() {
    // Use 4 ranks (> READERS) so an unchosen wanting rank also receives the REST_NS backoff.
    let mut world = World::new(4);
    world.puller.link.now = IDLE_AFTER_NS + 1_000_000;
    let t0 = world.request(7, 0, 0, 0, &[0, 1]);
    let t1 = world.request(7, 0, 1, 0, &[2, 3]);
    for _ in 0..400 {
        world.puller.link.now += TICK_NS;
        let (now, v) = (world.puller.link.now, world.v);
        world.puller.step(&mut || (now, v));
        if world.board.state(t0) == State::Ordered
            && world.board.state(t1) == State::Ordered
            && world.puller.ranks.iter().all(|r| r.writes.is_empty() && r.open.is_none() && r.phase == Phase::Rest)
        {
            break;
        }
    }
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Ordered, State::Ordered));
    world.puller.link.draining = [true, true];
    let refused_before = world.puller.counts.refused;
    let start = world.now();
    // Advance past 2 * STALL_IDLE_NS using REST_NS steps (first pass sets rest_until and sleeps REST_NS).
    for _ in 0..200 {
        world.puller.link.now += 10_000_000;
        let (now, v) = (world.puller.link.now, world.v);
        let next = world.puller.step(&mut || (now, v));
        assert_eq!(next, Next::Sleep(REST_NS), "all-draining pass must back off for REST_NS");
    }
    assert!(world.now() - start >= 2 * STALL_IDLE_NS);
    assert_eq!(world.puller.counts.refused, refused_before, "all-draining cards must not hot-spin start_chunk/refused");
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Ordered, State::Ordered));
    for ticket in [t0, t1] {
        assert_eq!(world.puller.open.iter().find(|o| o.ticket == ticket).unwrap().idle_ns, 0, "draining cards must not accrue idle_ns");
    }
    // Resuming restores progress cleanly and delivers byte-exact payloads.
    world.puller.link.draining = [false, false];
    world.rest(80_000_000);
    assert_eq!((world.board.state(t0), world.board.state(t1)), (State::Complete, State::Complete));
    assert!(world.landed(0, 0, 7, 0, 2) && world.landed(1, 0, 7, 0, 2));
}
