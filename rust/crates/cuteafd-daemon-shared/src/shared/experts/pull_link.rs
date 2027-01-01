//! Expert pull (#1518): the card side's connections, one RemoteArena engine per Spark.
//!
//! Every transfer takes a credit of class `Pull` from the port's budget and hands it to the
//! engine as the transfer's hold, so it comes back at the completion or a proven drain.
use super::pull::{Link, Op, CARDS};
use super::pull_ring::{self as ring, HEAD_WORDS, PIECE};
use anyhow::Result;
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
use cuteafd_transport::remote_arena::port_budget::{Class, Credit, PortBudget, Waiting};
use cuteafd_transport::remote_arena::{RemoteArenaBackend, RemoteArenaEngine, RegisteredHostBuffer, SharedPortState, TransferHold, TransferId, TransferOp};
use std::sync::Arc;

/// Host words per Spark: the status head a `Head` brings, then the words of one `Write`.
pub const RANK_WORDS: usize = HEAD_WORDS + 3;

/// Registered host memory of `ranks * RANK_WORDS` words.
pub trait Words {
    fn region(&self) -> u32;
    fn get(&self, word: usize) -> u64;
    fn set(&mut self, word: usize, value: u64);
}
impl Words for RegisteredHostBuffer {
    fn region(&self) -> u32 { RegisteredHostBuffer::region(self) }
    fn get(&self, word: usize) -> u64 { u64::from_ne_bytes(self.as_slice()[word * 8..][..8].try_into().expect("eight bytes")) }
    fn set(&mut self, word: usize, value: u64) { self.as_mut_slice()[word * 8..][..8].copy_from_slice(&value.to_ne_bytes()); }
}

/// The network card's counters on a port: retried and out-of-order packets, then congestion marks it
/// received and the notices it sent the senders for them.
const PORT_COUNTERS: [&str; 8] = ["roce_adp_retrans", "duplicate_request", "local_ack_timeout_err", "out_of_sequence", "packet_seq_err", "implied_nak_seq_err",
    "np_ecn_marked_roce_packets", "np_cnp_sent"];
fn port_counters(port: Option<(&str, u32)>) -> [Option<u64>; 8] {
    PORT_COUNTERS.map(|name| {
        let (device, port) = port?;
        std::fs::read_to_string(format!("/sys/class/infiniband/{device}/ports/{port}/hw_counters/{name}")).ok()?.trim().parse().ok()
    })
}

/// One card's registered area: its region with the network card and its CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardRegion { pub region: u32, pub device: i32 }

pub struct Lane<B: RemoteArenaBackend> { pub engine: RemoteArenaEngine<B>, pub rkey: u32, open: Option<TransferId>, pressure: Option<SharedPortState> }
impl<B: RemoteArenaBackend> Lane<B> {
    pub fn new(engine: RemoteArenaEngine<B>, rkey: u32) -> Self { Self { engine, rkey, open: None, pressure: None } }
}

pub struct EngineLink<B: RemoteArenaBackend, W: Words> {
    pub lanes: Vec<Lane<B>>,
    pub words: W,
    cards: Vec<CardRegion>,
    budget: Arc<PortBudget>,
    reads: Option<super::cache::trace::Reads>,
    /// While a ticket is open for a card: its place in line for order writes.
    waiting_write: [Option<Waiting>; CARDS],
    /// Only for the round's active card: its place in line for reads.
    waiting: [Option<Waiting>; CARDS],
    /// `fail` was called: nothing is submitted any more.
    stopped: bool,
    /// The port's counters at the attach.
    attached: [Option<u64>; 8],
}

impl<B: RemoteArenaBackend, W: Words> EngineLink<B, W> {
    /// Joins every engine to `budget`, so a drain that proves nothing closes the port.
    /// Refused if an engine is on another RDMA port than the budget's.
    pub fn new(mut lanes: Vec<Lane<B>>, words: W, cards: Vec<CardRegion>, budget: Arc<PortBudget>) -> Result<Self> {
        for lane in &mut lanes { lane.engine.attach_port_budget(Arc::clone(&budget))?; }
        let attached = port_counters(budget.port());
        let reads = super::cache::trace::get().map(|trace| trace.reads());
        Ok(Self { lanes, words, cards, budget, reads, waiting: [None, None], waiting_write: [None, None], stopped: false, attached })
    }
    pub(super) fn read_chunk(&self, rank: usize, card: u8, bytes: usize) -> Option<Credit> {
        self.budget.try_read_chunk(Class::Pull, rank as u8, self.cards[card as usize].device, bytes as u32)
    }

    fn submit(&mut self, rank: usize, op: Op, card: u8, from: Option<usize>) -> Result<Option<usize>> {
        anyhow::ensure!(!self.stopped, "the expert pull's connections were taken down");
        let rkey = self.lanes[rank].rkey;
        let device = |card: u8| self.cards[card as usize].device;
        let read = |device: i32, bytes: usize| self.budget.try_read(Class::Pull, rank as u8, device, bytes as u32);
        let (opcode, transfer, credit) = match op {
            Op::Write { index, words, count } => {
                let bytes = count * 8;
                let credit = self.budget.try_write(Class::Pull, device(card), bytes);
                (RemoteArenaOpcode::Write, TransferOp { local_region: self.words.region(), local_offset: ((rank * RANK_WORDS + HEAD_WORDS) * 8) as u64,
                    remote_offset: (ring::ORDERS + index * 8) as u64, rkey, bytes: bytes as u32 }, credit.map(|credit| (credit, Some((words, count)))))
            }
            Op::Head => (RemoteArenaOpcode::Read, TransferOp { local_region: self.words.region(), local_offset: (rank * RANK_WORDS * 8) as u64,
                remote_offset: ring::STATUS as u64, rkey, bytes: (HEAD_WORDS * 8) as u32 }, read(device(card), HEAD_WORDS * 8).map(|credit| (credit, None))),
            Op::Data { slot, bytes, card, offset } => {
                let credit = match from {
                    Some(at) => self.read_chunk(rank, card, bytes - at),
                    None => read(device(card), bytes),
                };
                let Some(credit) = credit else { return Ok(None) };
                let at = from.unwrap_or(0);
                (RemoteArenaOpcode::Read, TransferOp { local_region: self.cards[card as usize].region, local_offset: offset + at as u64,
                    remote_offset: (slot * PIECE + at) as u64, rkey, bytes: credit.bytes().try_into()? }, Some((credit, None)))
            }
        };
        let Some((credit, source)) = credit else { return Ok(None) };
        if let Some((words, count)) = source {
            for (i, &word) in words[..count].iter().enumerate() { self.words.set(rank * RANK_WORDS + HEAD_WORDS + i, word); }
        }
        self.lanes[rank].pressure = credit.read_pressure();
        let hold: TransferHold = Box::new(credit);
        let lane = &mut self.lanes[rank];
        lane.open = Some(lane.engine.submit(opcode, vec![transfer], Some(hold))?);
        Ok(Some(if matches!(op, Op::Data { .. }) { transfer.bytes as usize } else { 0 }))
    }
}

impl<B: RemoteArenaBackend, W: Words> Link for EngineLink<B, W> {
    fn ranks(&self) -> usize { self.lanes.len() }

    fn start(&mut self, rank: usize, op: Op, card: u8) -> Result<bool> {
        Ok(self.submit(rank, op, card, None)?.is_some())
    }

    fn start_chunk(&mut self, rank: usize, op: Op, card: u8, from: usize) -> Result<Option<usize>> {
        self.submit(rank, op, card, Some(from))
    }

    fn done(&mut self, rank: usize) -> Result<bool> {
        let lane = &mut self.lanes[rank];
        let Some(id) = lane.open else { return Ok(true) };
        if !lane.engine.completed(id)? { return Ok(false); }
        lane.open = None;
        Ok(true)
    }

    fn read_trace(&mut self, rank: usize) -> Option<(&mut super::cache::trace::Reads, u8)> {
        Some((self.reads.as_mut()?, self.lanes[rank].pressure.take()? as u8))
    }

    fn head(&self, rank: usize, index: usize) -> u64 { self.words.get(rank * RANK_WORDS + index) }

    fn fail(&mut self, reason: &str) -> bool {
        self.stopped = true;
        self.waiting = [None, None];
        self.waiting_write = [None, None];
        let mut proven = true;
        for (rank, lane) in self.lanes.iter_mut().enumerate() {
            let error = lane.engine.fail_and_drain(reason);
            let quiet = lane.engine.is_drain_quiescent();
            if quiet && reason == super::pull::STOP { tracing::info!(rank, "expert pull: connection drained") }
            else { tracing::warn!(rank, quiet, %error, "expert pull: connection taken down") }
            proven &= quiet;
        }
        proven
    }

    fn wants(&mut self, card: u8, wanted: bool) {
        let device = self.cards[card as usize].device;
        self.waiting_write[card as usize] = wanted.then(|| self.budget.waiting_write(Class::Pull, device));
    }

    fn wants_read(&mut self, card: u8, wanted: bool) {
        let device = self.cards[card as usize].device;
        self.waiting[card as usize] = wanted.then(|| self.budget.waiting(Class::Pull, device));
    }

    fn draining(&self, card: u8) -> bool {
        self.budget.is_draining(self.cards[card as usize].device)
    }

    fn report(&self, rank: usize) -> String {
        let engine = &self.lanes[rank].engine;
        let port = self.budget.port();
        let state = port.and_then(|(device, port)| std::fs::read_to_string(format!("/sys/class/infiniband/{device}/ports/{port}/state")).ok());
        let counters: Vec<String> = PORT_COUNTERS.iter().zip(port_counters(port)).zip(self.attached).map(|((name, now), then)| match (now, then) {
            (Some(now), Some(then)) => format!("{name} +{}", now.saturating_sub(then)),
            _ => format!("{name} unknown"),
        }).collect();
        format!("connection: {} requests out, {} read bytes, {} queued, terminal {}; budget: {}; port {port:?} state {:?}; since the attach: {}",
            engine.in_flight_wrs(), engine.in_flight_read_bytes(), engine.pending_ops_len(), engine.is_terminal(), self.budget.state(),
            state.as_deref().map(str::trim), counters.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::pull::{Board, ExpertKey, Failure, Puller, Share, State, View, READ_DEADLINE_NS};
    use crate::shared::experts::pull_ring::testing::{catalog, weight, Copies};
    use crate::shared::experts::pull_ring::{Producer, ARENA, BATCH};
    use cuteafd_transport::remote_arena::mock::{MockFault, MockLocalMemory, MockRemoteArenaBackend};
    use cuteafd_transport::remote_arena::port_budget::Limits;
    use cuteafd_transport::remote_arena::{EngineConfig, SharedPortPressure};

    const WORDS: u32 = 1;
    const CARD: u32 = 10;
    struct MockWords(MockLocalMemory);
    impl Words for MockWords {
        fn region(&self) -> u32 { WORDS }
        fn get(&self, word: usize) -> u64 { u64::from_ne_bytes(self.0.read(WORDS, word * 8, 8).try_into().unwrap()) }
        fn set(&mut self, word: usize, value: u64) { self.0.write(WORDS, word * 8, &value.to_ne_bytes()); }
    }
    type Sparks = Vec<Producer<Copies>>;
    /// Two Sparks behind mock engines, each with a ring its producer fills, and one card.
    fn link(area: usize, held: bool, fault: Option<MockFault>) -> (EngineLink<MockRemoteArenaBackend, MockWords>, Sparks, MockLocalMemory, Arc<PortBudget>) {
        let memory = MockLocalMemory::new();
        memory.insert_region(WORDS, 2 * RANK_WORDS * 8);
        memory.insert_region(CARD, area);
        let (mut lanes, mut sparks) = (Vec::new(), Vec::new());
        for rank in 0..2 {
            let mut backend = MockRemoteArenaBackend::with_shared_local(1, 16, memory.clone(), ARENA, 0x100 + rank);
            backend.auto_execute_on_post = !held;
            if let Some(fault) = fault.clone().filter(|_| rank == 0) { backend.push_fault(fault); }
            let base = backend.remote_arena_mut().as_mut_ptr();
            assert_eq!(base as usize % 8, 0);
            // The attach writes the epoch before the first order (`open` below does it for real).
            backend.remote_arena_mut()[ring::ORDERS + ring::EPOCH * 8..][..8].copy_from_slice(&1u64.to_ne_bytes());
            // SAFETY: the arena is the backend's own vector, which the engine keeps for the test.
            sparks.push(unsafe { Producer::new(base, Copies::new(base), catalog()) }.unwrap());
            let rkey = backend.remote_rkey();
            lanes.push(Lane::new(RemoteArenaEngine::with_failure_sink(backend, EngineConfig::default(), Arc::new(|_: &str| {})).unwrap(), rkey));
        }
        let budget = PortBudget::new(Limits::IDLE);
        (EngineLink::new(lanes, MockWords(memory.clone()), vec![CardRegion { region: CARD, device: 0 }], Arc::clone(&budget)).unwrap(), sparks, memory, budget)
    }

    #[test]
    fn an_expert_comes_through_the_engines_on_the_ports_credits() {
        for state in [SharedPortState::Dedicated, SharedPortState::SharedActive] {
            check_credits(state);
        }
    }

    fn check_credits(state: SharedPortState) {
        let key = ExpertKey { layer: 3, expert: 1 };
        let bytes = catalog().bytes(key.layer, key.expert).unwrap();
        let (link, mut sparks, memory, budget) = link(2 * bytes as usize, false, None);
        budget.watch(Arc::new(SharedPortPressure::new(state)));
        let limits = budget.limits();
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let ticket = board.open(1).unwrap();
        // The server is idle (no job outstanding, the last landing long ago), so pieces go at once.
        let mut now = 10_000_000;
        puller.request(ticket, key, 0, 0, &[Share { rank: 0, bytes }, Share { rank: 1, bytes }], now);
        for _ in 0..20_000 {
            puller.step(&mut || (now, View::default()));
            let mut reads = puller.link.lanes.iter().map(|lane| lane.engine.in_flight_read_bytes()).filter(|&n| n != 0);
            assert!(reads.clone().count() <= limits.ranks);
            assert!(reads.clone().sum::<usize>() <= limits.read_bytes);
            assert!(reads.all(|n| n <= limits.chunk_bytes));
            for spark in &mut sparks { spark.step(BATCH).unwrap(); }
            now += 10_000;
            if board.state(ticket).ended() { break; }
        }
        assert_eq!(board.state(ticket), State::Complete);
        assert_eq!(puller.counts.pieces, 6, "three ring slots per Spark regardless of chunking");
        for lane in &puller.link.lanes {
            let reads = lane.engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD).count();
            assert_eq!(reads, (bytes as usize).div_ceil(limits.chunk_bytes));
        }
        let landed = memory.read(CARD, 0, 2 * bytes as usize);
        let expected: Vec<u8> = (0..bytes as usize).map(|at| weight(key.layer, key.expert, at)).collect();
        assert!(landed[..bytes as usize] == expected[..] && landed[bytes as usize..] == expected[..], "both shares, back to back");
        // Every credit came back with its completion, and the waiter went with the ticket.
        puller.step(&mut || (now, View::default()));
        assert!(budget.drain(0) && !budget.closed());
        budget.resume(0);
        assert!(budget.try_read(Class::Pull, 0, 1, 4096).is_some(), "nobody waits for card 0 any more");
    }

    #[test]
    fn a_partial_piece_waits_for_the_wave_and_resumes_at_its_offset() {
        let (key, bytes) = (ExpertKey { layer: 3, expert: 2 }, catalog().bytes(3, 2).unwrap());
        let (link, mut sparks, memory, budget) = link(bytes as usize, false, None);
        let pressure = Arc::new(SharedPortPressure::new(SharedPortState::SharedActive));
        budget.watch(Arc::clone(&pressure));
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        puller.link.reads = Some(crate::shared::experts::cache::trace::SwapTrace::open(&path).unwrap().reads());
        let (ticket, mut now, mut view) = (board.open(1).unwrap(), 10_000_000, View::default());
        puller.request(ticket, key, 0, 0, &[Share { rank: 0, bytes }], now);
        let mut reads = Vec::new();
        for _ in 0..100 {
            puller.step(&mut || (now, view));
            sparks[0].step(BATCH).unwrap();
            now += 10_000;
            let out = puller.link.lanes[0].engine.in_flight_read_bytes();
            if out > HEAD_WORDS * 8 {
                reads.push(out);
                if reads.len() == 1 {
                    // The pressure at completion is not what determined this grant.
                    pressure.set(SharedPortState::Dedicated);
                    view = View { queued: 1, posts: 1, post_ns: now, ..View::default() };
                    puller.step(&mut || (now, view));
                    assert_eq!(puller.link.lanes[0].engine.in_flight_wrs(), 0, "no refill during a wave");
                    assert_eq!(puller.counts.pieces, 0);
                    view.lands = 1;
                    view.land_ns = now;
                    now += 3_000_000;
                }
            }
            if board.state(ticket).ended() { break; }
        }
        assert_eq!(board.state(ticket), State::Complete);
        assert_eq!(reads, [128 << 10, 384 << 10, PIECE, PIECE / 2]);
        drop(puller.link.reads.take());
        let record: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(record["type"], "pull_reads");
        let rows = record["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 4, "one per completed data transfer, no control operations");
        assert_eq!(&rows[0].as_array().unwrap()[1..], serde_json::json!([10_000, 0, PIECE, 0, 128 << 10, false, 0, 1, 1]).as_array().unwrap());
        assert_eq!(&rows[1].as_array().unwrap()[1..], serde_json::json!([10_000, 0, PIECE, 128 << 10, 384 << 10, false, 1, 1, 0]).as_array().unwrap());
        assert_eq!(puller.counts.idle_late, 1);
        assert_eq!(puller.counts.pieces, 3);
        assert!(memory.read(CARD, 0, bytes as usize).into_iter().enumerate().all(|(at, byte)| byte == weight(3, 2, at)));
    }

    #[test]
    fn a_gap_read_records_posts_through_completion_without_changing_the_schedule() {
        let bytes = catalog().bytes(3, 1).unwrap();
        let (link, mut sparks, _, budget) = link(bytes as usize, false, None);
        budget.watch(Arc::new(SharedPortPressure::new(SharedPortState::SharedActive)));
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        puller.link.reads = Some(crate::shared::experts::cache::trace::SwapTrace::open(&path).unwrap().reads());
        let (mut view, mut now) = (View::default(), 0);
        // Learn the gap bound before placing the order. The first status check may precede the copies.
        'gaps: for wave in 1..=43 {
            view.queued = wave + 1;
            view.posts = wave;
            view.post_ns = view.land_ns + 500_000;
            puller.step(&mut || (view.post_ns, view));
            view.lands = wave;
            view.land_ns = view.post_ns + 700_000;
            now = view.land_ns;
            if wave <= 40 {
                puller.step(&mut || (now, view));
                continue;
            }
            if wave == 41 {
                puller.request(board.open(1).unwrap(), ExpertKey { layer: 3, expert: 1 }, 0, 0, &[Share { rank: 0, bytes }], now);
            }
            for _ in 0..40 {
                puller.step(&mut || (now, view));
                sparks[0].step(BATCH).unwrap();
                now += 10_000;
                if puller.link.lanes[0].engine.in_flight_read_bytes() == 128 << 10 { break 'gaps; }
            }
        }
        assert_eq!(puller.link.lanes[0].engine.in_flight_read_bytes(), 128 << 10);
        // A post between the pass's first look and observing the read completion.
        let mut first = true;
        puller.step(&mut || if std::mem::take(&mut first) { (now, view) }
            else { (now + 300, View { posts: view.posts + 1, post_ns: now + 100, ..view }) });
        assert_eq!(puller.counts.late, 0, "the scheduler still uses the pass's first look");
        assert!(puller.link.read_trace(0).is_none(), "pressure is consumed once");
        drop(puller.link.reads.take());
        let record: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(record["rows"][0], serde_json::json!([now - 10_000, 10_300, 0, PIECE, 0, 128 << 10, true, view.posts, view.posts + 1, 1]));
    }

    #[test]
    fn an_overdue_second_chunk_holds_the_range_and_does_not_start_a_third() {
        let bytes = catalog().bytes(3, 1).unwrap();
        let (link, mut sparks, _, budget) = link(bytes as usize, false, None);
        budget.watch(Arc::new(SharedPortPressure::new(SharedPortState::Congested)));
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let (ticket, mut now) = (board.open(1).unwrap(), 10_000_000);
        puller.request(ticket, ExpertKey { layer: 3, expert: 1 }, 0, 0, &[Share { rank: 0, bytes }], now);
        for _ in 0..100 {
            puller.step(&mut || (now, View::default()));
            sparks[0].step(BATCH).unwrap();
            now += 10_000;
            let engine = &mut puller.link.lanes[0].engine;
            if engine.in_flight_read_bytes() == 128 << 10 {
                engine.backend_mut().auto_execute_on_post = false;
                break;
            }
        }
        puller.step(&mut || (now, View::default())); // post the second chunk
        puller.step(&mut || (now, View::default())); // first seen open
        now += READ_DEADLINE_NS;
        puller.step(&mut || (now, View::default()));
        assert_eq!((board.state(ticket), puller.counts.overdue), (State::Cancelling, 1));
        assert!(!budget.drain(0));
        budget.resume(0);
        puller.link.lanes[0].engine.backend_mut().complete_qp(0, false);
        puller.step(&mut || (now, View::default()));
        assert_eq!((board.state(ticket), puller.counts.pieces), (State::Failed(Failure::Link), 0));
        let engine = &puller.link.lanes[0].engine;
        assert_eq!(engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD).count(), 2);
        assert!(budget.drain(0));
    }

    #[test]
    fn a_read_left_open_by_an_unproven_drain_closes_the_port() {
        for proven in [true, false] {
            let fault = (!proven).then_some(MockFault::FailDrainQp { qp_idx: 0 });
            let (mut link, _sparks, _, budget) = link(4096, true, fault);
            assert!(link.start(0, Op::Head, 0).unwrap());
            assert!(!link.done(0).unwrap(), "the mock holds the read back");
            assert!(budget.try_read(Class::Miss, 1, 1, 4096).is_none(), "the head read counts for card 0");
            let report = link.report(0);
            assert!(report.contains("connection: 1 requests out") && report.contains(&format!("pull 1 reads of {} bytes", HEAD_WORDS * 8)), "{report}");
            assert_eq!(link.fail("test"), proven);
            // Once the stop has begun nothing is submitted any more, proven or not.
            assert!(link.start(1, Op::Head, 0).is_err() && link.start(0, Op::Write { index: 0, words: [1, 0, 0], count: 1 }, 0).is_err());
            assert_eq!(budget.closed(), !proven);
            assert_eq!(budget.try_read(Class::Miss, 1, 1, 4096).is_some(), proven);
        }
    }

    #[test]
    fn two_cards_pull_past_the_port_window_without_refusals() {
        const CARD1: u32 = 11;
        let key = ExpertKey { layer: 3, expert: 1 };
        let bytes = catalog().bytes(key.layer, key.expert).unwrap();
        let stride = (bytes as usize).next_multiple_of(PIECE);
        let experts_per_card = 4;
        let area = experts_per_card * stride;
        let memory = MockLocalMemory::new();
        memory.insert_region(WORDS, 2 * RANK_WORDS * 8);
        memory.insert_region(CARD, area);
        memory.insert_region(CARD1, area);
        let (mut lanes, mut sparks) = (Vec::new(), Vec::new());
        for rank in 0..2 {
            let mut backend = MockRemoteArenaBackend::with_shared_local(1, 16, memory.clone(), ARENA, 0x200 + rank);
            backend.auto_execute_on_post = true;
            let base = backend.remote_arena_mut().as_mut_ptr();
            backend.remote_arena_mut()[ring::ORDERS + ring::EPOCH * 8..][..8].copy_from_slice(&1u64.to_ne_bytes());
            // SAFETY: the arena is the backend's own vector, which the engine keeps for the test.
            sparks.push(unsafe { Producer::new(base, Copies::new(base), catalog()) }.unwrap());
            let rkey = backend.remote_rkey();
            lanes.push(Lane::new(RemoteArenaEngine::with_failure_sink(backend, EngineConfig::default(), Arc::new(|_: &str| {})).unwrap(), rkey));
        }
        let budget = PortBudget::new(Limits::IDLE);
        let link = EngineLink::new(
            lanes,
            MockWords(memory.clone()),
            vec![CardRegion { region: CARD, device: 0 }, CardRegion { region: CARD1, device: 1 }],
            Arc::clone(&budget),
        ).unwrap();
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let mut now = 10_000_000;
        let mut tickets = Vec::new();
        for i in 0..experts_per_card {
            for card in 0..2u8 {
                let ticket = board.open((i * 2 + card as usize + 1) as u64).unwrap();
                puller.request(ticket, key, card, (i * stride) as u64, &[Share { rank: card, bytes }], now);
                tickets.push((ticket, card, i * stride));
            }
        }
        for _ in 0..20_000 {
            puller.step(&mut || (now, View::default()));
            for spark in &mut sparks { spark.step(BATCH).unwrap(); }
            now += 10_000;
            if tickets.iter().all(|&(t, _, _)| board.state(t).ended()) { break; }
        }
        for &(ticket, card, offset) in &tickets {
            assert_eq!(board.state(ticket), State::Complete, "card {card} offset {offset}");
            let region = if card == 0 { CARD } else { CARD1 };
            let landed = memory.read(region, offset, bytes as usize);
            assert!(landed.iter().enumerate().all(|(at, &b)| b == weight(key.layer, key.expert, at)));
        }
        assert_eq!(puller.counts.refused, 0, "two cards in one puller must not refuse each other on PortBudget");
        puller.step(&mut || (now, View::default()));
        assert!(budget.drain(0) && budget.drain(1) && !budget.closed());
        budget.resume(0);
        budget.resume(1);
        assert!(budget.try_read(Class::Pull, 0, 1, 4096).is_some(), "waiters released when tickets end");
    }

    #[test]
    fn engine_link_draining_reflects_port_budget() {
        let (link, _sparks, _, budget) = link(4096, false, None);
        assert!(!link.draining(0));
        assert!(budget.drain(0));
        assert!(link.draining(0));
        budget.resume(0);
        assert!(!link.draining(0));
    }

    #[test]
    fn two_cards_share_idle_port_budget_past_16_mib() {
        const CARD1: u32 = 11;
        let key = ExpertKey { layer: 7, expert: 0 };
        let bytes = catalog().bytes(key.layer, key.expert).unwrap();
        let stride = (bytes as usize).next_multiple_of(PIECE);
        let experts_per_card = 2;
        assert!(experts_per_card * bytes as usize > 16 << 20);
        let area = experts_per_card * stride;
        let memory = MockLocalMemory::new();
        memory.insert_region(WORDS, 2 * RANK_WORDS * 8);
        memory.insert_region(CARD, area);
        memory.insert_region(CARD1, area);
        let (mut lanes, mut sparks) = (Vec::new(), Vec::new());
        for rank in 0..2 {
            let mut backend = MockRemoteArenaBackend::with_shared_local(1, 16, memory.clone(), ARENA, 0x300 + rank);
            backend.auto_execute_on_post = true;
            let base = backend.remote_arena_mut().as_mut_ptr();
            backend.remote_arena_mut()[ring::ORDERS + ring::EPOCH * 8..][..8].copy_from_slice(&1u64.to_ne_bytes());
            // SAFETY: the arena is the backend's own vector, which the engine keeps for the test.
            sparks.push(unsafe { Producer::new(base, Copies::new(base), catalog()) }.unwrap());
            let rkey = backend.remote_rkey();
            lanes.push(Lane::new(RemoteArenaEngine::with_failure_sink(backend, EngineConfig::default(), Arc::new(|_: &str| {})).unwrap(), rkey));
        }
        let budget = PortBudget::new(Limits::IDLE);
        let mut link = EngineLink::new(
            lanes,
            MockWords(memory.clone()),
            vec![CardRegion { region: CARD, device: 0 }, CardRegion { region: CARD1, device: 1 }],
            Arc::clone(&budget),
        ).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let trace_path = dir.path().join("trace.jsonl");
        link.reads = Some(crate::shared::experts::cache::trace::SwapTrace::open(&trace_path).unwrap().reads());
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let mut now = 10_000_000;
        let mut tickets = Vec::new();
        for i in 0..experts_per_card {
            for card in 0..2u8 {
                let ticket = board.open((i * 2 + card as usize + 1) as u64).unwrap();
                puller.request(ticket, key, card, (i * stride) as u64, &[Share { rank: card, bytes }], now);
                tickets.push((ticket, card, i * stride));
            }
        }
        let mut first_done = [None::<usize>; 2];
        let mut second_done = [None::<usize>; 2];
        let mut saw_both_before_first_complete = false;
        for step_idx in 0..40_000 {
            puller.step(&mut || (now, View::default()));
            for card in 0..2usize {
                let in_flight = puller.link.lanes[card].engine.in_flight_read_bytes();
                assert!(in_flight <= Limits::IDLE.chunk_bytes, "card {card} posted {in_flight} > {}", Limits::IDLE.chunk_bytes);
            }
            for spark in &mut sparks { spark.step(BATCH).unwrap(); }
            now += 10_000;
            for card in 0..2usize {
                let done_count = tickets.iter().filter(|&&(t, c, _)| c == card as u8 && board.state(t) == State::Complete).count();
                if done_count >= 1 && first_done[card].is_none() {
                    first_done[card] = Some(step_idx);
                }
                if done_count >= 2 && second_done[card].is_none() {
                    second_done[card] = Some(step_idx);
                }
            }
            if first_done[0].is_none() && first_done[1].is_none() {
                let c0 = puller.link.lanes[0].engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD).count();
                let c1 = puller.link.lanes[1].engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD1).count();
                if c0 > 0 && c1 > 0 { saw_both_before_first_complete = true; }
            }
            if tickets.iter().all(|&(t, _, _)| board.state(t).ended()) { break; }
        }
        for &(ticket, card, offset) in &tickets {
            assert_eq!(board.state(ticket), State::Complete, "card {card} offset {offset}");
            let region = if card == 0 { CARD } else { CARD1 };
            let landed = memory.read(region, offset, bytes as usize);
            assert!(landed.iter().enumerate().all(|(at, &b)| b == weight(key.layer, key.expert, at)));
        }
        let (f0, f1) = (first_done[0].expect("card 0 finished expert 0"), first_done[1].expect("card 1 finished expert 0"));
        let (s0, s1) = (second_done[0].expect("card 0 finished expert 1"), second_done[1].expect("card 1 finished expert 1"));
        assert!(saw_both_before_first_complete, "both cards must land pieces before either finishes expert 0");
        assert!(f0 < s1 && f1 < s0, "cards must interleave: first_done={first_done:?}, second_done={second_done:?}");
        assert_eq!(puller.counts.refused, 0, "competing cards must share PortBudget without refusals");
        let pieces_per_expert = ring::pieces(bytes as u64);
        assert_eq!(puller.counts.pieces, experts_per_card as u64 * 2 * pieces_per_expert);
        let card0_reads = puller.link.lanes[0].engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD).count();
        let card1_reads = puller.link.lanes[1].engine.backend().posted_local_regions.iter().filter(|entry| entry.1 == CARD1).count();
        assert_eq!(card0_reads, card1_reads);
        drop(puller.link.reads.take());
        let trace_text = std::fs::read_to_string(trace_path).unwrap();
        let record: serde_json::Value = trace_text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["type"] == "pull_reads")
            .expect("missing pull_reads record in trace");
        let rows = record["rows"].as_array().unwrap();
        assert_eq!(rows.len(), card0_reads + card1_reads);
        for row in rows {
            let chunk_bytes = row[5].as_u64().unwrap() as usize;
            assert!(chunk_bytes > 0 && chunk_bytes <= Limits::IDLE.chunk_bytes, "posted chunk {chunk_bytes} exceeds Limits::IDLE.chunk_bytes");
        }
        assert!(rows.windows(2).any(|w| w[0][2] != w[1][2]), "expected chunk-level interleaving across cards");
        puller.step(&mut || (now, View::default()));
        assert!(budget.drain(0) && budget.drain(1) && !budget.closed());
        budget.resume(0);
        budget.resume(1);
    }
}
