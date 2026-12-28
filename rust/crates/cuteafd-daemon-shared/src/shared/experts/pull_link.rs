//! Expert pull (#1518): the card side's connections, one RemoteArena engine per Spark.
//!
//! Every transfer takes a credit of class `Pull` from the port's budget and hands it to the
//! engine as the transfer's hold, so it comes back at the completion or a proven drain.
use super::pull::{Link, Op, CARDS};
use super::pull_ring::{self as ring, HEAD_WORDS, PIECE};
use anyhow::Result;
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
use cuteafd_transport::remote_arena::port_budget::{Class, PortBudget, Waiting};
use cuteafd_transport::remote_arena::{RemoteArenaBackend, RemoteArenaEngine, RegisteredHostBuffer, TransferHold, TransferId, TransferOp};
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

pub struct Lane<B: RemoteArenaBackend> { pub engine: RemoteArenaEngine<B>, pub rkey: u32, open: Option<TransferId> }
impl<B: RemoteArenaBackend> Lane<B> {
    pub fn new(engine: RemoteArenaEngine<B>, rkey: u32) -> Self { Self { engine, rkey, open: None } }
}

pub struct EngineLink<B: RemoteArenaBackend, W: Words> {
    pub lanes: Vec<Lane<B>>,
    pub words: W,
    cards: Vec<CardRegion>,
    budget: Arc<PortBudget>,
    /// While a ticket is open for a card: its place in line for reads and for the order writes.
    waiting: [Option<(Waiting, Waiting)>; CARDS],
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
        Ok(Self { lanes, words, cards, budget, waiting: [None, None], stopped: false, attached })
    }
}

impl<B: RemoteArenaBackend, W: Words> Link for EngineLink<B, W> {
    fn ranks(&self) -> usize { self.lanes.len() }

    fn start(&mut self, rank: usize, op: Op, card: u8) -> Result<bool> {
        anyhow::ensure!(!self.stopped, "the expert pull's connections were taken down");
        let rkey = self.lanes[rank].rkey;
        let device = |card: u8| self.cards[card as usize].device;
        let read = |device: i32, bytes: usize| self.budget.try_read(Class::Pull, rank as u8, device, bytes as u32);
        let (opcode, transfer, credit) = match op {
            Op::Write { index, words, count } => {
                let credit = self.budget.try_write(Class::Pull, device(card));
                (RemoteArenaOpcode::Write, TransferOp { local_region: self.words.region(), local_offset: ((rank * RANK_WORDS + HEAD_WORDS) * 8) as u64,
                    remote_offset: (ring::ORDERS + index * 8) as u64, rkey, bytes: (count * 8) as u32 }, credit.map(|credit| (credit, Some((words, count)))))
            }
            Op::Head => (RemoteArenaOpcode::Read, TransferOp { local_region: self.words.region(), local_offset: (rank * RANK_WORDS * 8) as u64,
                remote_offset: ring::STATUS as u64, rkey, bytes: (HEAD_WORDS * 8) as u32 }, read(device(card), HEAD_WORDS * 8).map(|credit| (credit, None))),
            Op::Data { slot, bytes, card, offset } => (RemoteArenaOpcode::Read, TransferOp { local_region: self.cards[card as usize].region, local_offset: offset,
                remote_offset: (slot * PIECE) as u64, rkey, bytes: bytes as u32 }, read(device(card), bytes).map(|credit| (credit, None))),
        };
        let Some((credit, source)) = credit else { return Ok(false) };
        if let Some((words, count)) = source {
            for (i, &word) in words[..count].iter().enumerate() { self.words.set(rank * RANK_WORDS + HEAD_WORDS + i, word); }
        }
        let hold: TransferHold = Box::new(credit);
        let lane = &mut self.lanes[rank];
        lane.open = Some(lane.engine.submit(opcode, vec![transfer], Some(hold))?);
        Ok(true)
    }

    fn done(&mut self, rank: usize) -> Result<bool> {
        let lane = &mut self.lanes[rank];
        let Some(id) = lane.open else { return Ok(true) };
        if !lane.engine.completed(id)? { return Ok(false); }
        lane.open = None;
        Ok(true)
    }

    fn head(&self, rank: usize, index: usize) -> u64 { self.words.get(rank * RANK_WORDS + index) }

    fn fail(&mut self, reason: &str) -> bool {
        self.stopped = true;
        self.waiting = [None, None];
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
        self.waiting[card as usize] = wanted.then(|| (self.budget.waiting(Class::Pull, device), self.budget.waiting_write(Class::Pull, device)));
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
    use crate::shared::experts::pull::{Board, ExpertKey, Puller, Share, State, View};
    use crate::shared::experts::pull_ring::testing::{catalog, weight, Copies};
    use crate::shared::experts::pull_ring::{Producer, ARENA, BATCH};
    use cuteafd_transport::remote_arena::mock::{MockFault, MockLocalMemory, MockRemoteArenaBackend};
    use cuteafd_transport::remote_arena::port_budget::Limits;
    use cuteafd_transport::remote_arena::EngineConfig;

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
        let key = ExpertKey { layer: 3, expert: 1 };
        let bytes = catalog().bytes(key.layer, key.expert).unwrap();
        let (link, mut sparks, memory, budget) = link(2 * bytes as usize, false, None);
        let board = Arc::new(Board::default());
        let mut puller = Puller::new(link, Arc::clone(&board), View::default());
        let ticket = board.open(1).unwrap();
        // The server is idle (no job outstanding, the last landing long ago), so pieces go at once.
        let mut now = 10_000_000;
        puller.request(ticket, key, 0, 0, &[Share { rank: 0, bytes }, Share { rank: 1, bytes }], now);
        for _ in 0..20_000 {
            puller.step(&mut || (now, View::default()));
            for spark in &mut sparks { spark.step(BATCH).unwrap(); }
            now += 10_000;
            if board.state(ticket).ended() { break; }
        }
        assert_eq!(board.state(ticket), State::Complete);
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
}
