//! The card's schedule against the real Spark side (`pull_ring::Producer`) over shared arenas,
//! with a clock the test moves: nothing here depends on the host's timing.
use super::*;
use crate::shared::experts::pull_ring::testing::{catalog, weight, Arena, Copies};
use crate::shared::experts::pull_ring::{Producer, BATCH, HEAD_WORDS, NUMBERS, ORDERS, STATUS};

const WAVE_NS: u64 = 780_000;
const GAP_NS: u64 = 210_000;
const TICK_NS: u64 = 2_000;
const AREA: usize = 32 << 20;

/// The connections: transfers take a fixed time and act on the arenas when they complete.
struct Wire {
    arenas: Vec<Arc<Arena>>,
    heads: Vec<Vec<u64>>,
    open: Vec<Option<(Op, u64)>>,
    cards: [Vec<u8>; 2],
    now: u64,
    piece_ns: u64,
    /// Every transfer started: rank, op, when.
    log: Vec<(usize, Op, u64)>,
    refuse: bool,
    stuck: bool,
    broken: bool,
    proven: bool,
    failed: Vec<String>,
    /// Zeroes this rank's slot number when a read of it starts, as an overwrite would.
    tamper: Option<usize>,
    tampered: Vec<(usize, usize, u64)>,
}
impl Wire {
    fn new(ranks: usize) -> Self {
        Self { arenas: (0..ranks).map(|_| Arc::new(Arena::new())).collect(), heads: vec![vec![0; HEAD_WORDS]; ranks], open: vec![None; ranks],
            cards: [vec![0; AREA], vec![0; AREA]], now: 0, piece_ns: 50_000, log: Vec::new(), refuse: false, stuck: false, broken: false,
            proven: true, failed: Vec::new(), tamper: None, tampered: Vec::new() }
    }
    fn data(&self) -> Vec<(usize, Op, u64)> { self.log.iter().copied().filter(|entry| matches!(entry.1, Op::Data { .. })).collect() }
}
impl Link for Wire {
    fn ranks(&self) -> usize { self.arenas.len() }
    fn start(&mut self, rank: usize, op: Op, _card: u8) -> Result<bool> {
        if self.refuse { return Ok(false); }
        assert!(self.open[rank].is_none(), "two transfers open on rank {rank}");
        if let (Op::Data { slot, .. }, Some(target)) = (op, self.tamper) {
            if target == rank {
                let number = self.arenas[rank].word(STATUS, NUMBERS + slot).swap(0, Release);
                self.tampered.push((rank, slot, number));
            }
        }
        let took = if matches!(op, Op::Data { .. }) { self.piece_ns } else { 5_000 };
        self.open[rank] = Some((op, self.now + took));
        self.log.push((rank, op, self.now));
        Ok(true)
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
                self.cards[card as usize][offset as usize..][..bytes].copy_from_slice(&arena.bytes(slot * PIECE, bytes));
            }
        }
        Ok(true)
    }
    fn head(&self, rank: usize, index: usize) -> u64 { self.heads[rank][index] }
    fn fail(&mut self, reason: &str) -> bool { self.failed.push(reason.into()); self.proven }
}

struct World { puller: Puller<Wire>, board: Arc<Board>, sparks: Vec<Producer<Copies>>, v: View, serial: u64, nexts: Vec<Next> }
impl World {
    fn new(ranks: usize) -> Self {
        let (wire, board) = (Wire::new(ranks), Arc::new(Board::default()));
        let sparks = wire.arenas.iter().map(|arena| {
            arena.word(ORDERS, ring::EPOCH).store(1, Release);
            // SAFETY: the wire keeps every arena alive as long as the world.
            unsafe { Producer::new(arena.base(), Copies::new(arena.base()), catalog()) }.unwrap()
        }).collect();
        Self { puller: Puller::new(wire, Arc::clone(&board), View::default()), board, sparks, v: View::default(), serial: 0, nexts: Vec::new() }
    }
    fn now(&self) -> u64 { self.puller.link.now }
    fn request(&mut self, layer: u32, expert: u32, card: u8, offset: u64, ranks: &[u8]) -> Ticket {
        self.serial += 1;
        let ticket = self.board.open(self.serial).unwrap();
        let bytes = catalog().bytes(layer, expert).unwrap();
        let shares: Vec<Share> = ranks.iter().map(|&rank| Share { rank, bytes }).collect();
        let now = self.now();
        self.puller.request(ticket, ExpertKey { layer, expert }, card, offset, &shares, now);
        ticket
    }
    /// The clock moves on by `ns`; the puller and the Sparks' loops run every tick.
    fn run(&mut self, ns: u64) {
        let end = self.now() + ns;
        while self.now() < end {
            self.puller.link.now += TICK_NS;
            for spark in &mut self.sparks { spark.step(0).unwrap(); }
            let next = self.puller.step(self.puller.link.now, self.v);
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
    assert_eq!(world.puller.counts, Counts { pieces: 9, ..Counts::default() });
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
fn a_transfer_that_never_completes_takes_the_transport_down_after_its_deadline() {
    let mut world = World::new(1).warm();
    let ticket = world.request(3, 0, 0, 0, &[0]);
    world.puller.link.stuck = true;
    world.waves(10);
    assert!(!world.board.down(), "10 ms are not the deadline yet");
    world.waves(12);
    assert!(world.board.down() && world.puller.link.failed[0].contains("open for more than 20 ms"), "{:?}", world.puller.link.failed);
    assert_eq!(world.board.state(ticket), State::Failed(Failure::Link));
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
fn the_stamps_never_show_a_gap_that_is_not_one() {
    let stamps = Stamps::default();
    assert!(stamps.view().gap() && stamps.view().idle());
    stamps.queued();
    assert!(stamps.view().gap() && !stamps.view().idle());
    stamps.posting(10);
    assert!(!stamps.view().gap());
    stamps.landed(20);
    assert_eq!(stamps.view(), View { queued: 1, posts: 1, lands: 1, post_ns: 10, land_ns: 20 });
    // A worker that starts anew: what the last one left outstanding never lands.
    stamps.queued();
    stamps.queued();
    stamps.posting(30);
    stamps.restart(40);
    assert!(stamps.view().gap() && stamps.view().idle());
    assert_eq!(stamps.view().land_ns, 40);
}
