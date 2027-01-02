//! Expert pull (#1518): the seam to the layer above, and the thread that runs the schedule.
//!
//! "Bring expert E of layer L into this card's area, tell me when it is complete, or cancel."
//! The handle lives on the engine's thread; the thread owns the connections. It blocks on its
//! command channel while no ticket is open, so a server that fetches nothing does no work.
use super::pull::{now_ns, Board, Counts, ExpertKey, Link, Next, PullError, Puller, Share, Stamps, State, Ticket, CARDS};
use super::pull_ring::Catalog;
use anyhow::Result;
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// A card's area: its memory and its registration with the network card. Dropping it gives
/// both up, registration first.
pub trait AreaMemory {
    fn buffer(&self) -> CuteafdDeviceBuffer;
}

pub struct Area<'a> {
    memory: ManuallyDrop<Box<dyn AreaMemory + 'a>>,
    /// Set by the transport once it has proven that no read into any area is open.
    quiet: Arc<AtomicBool>,
}
impl Drop for Area<'_> {
    fn drop(&mut self) {
        if self.quiet.load(Acquire) {
            // SAFETY: dropped once, here; nothing reads `memory` afterwards.
            unsafe { ManuallyDrop::drop(&mut self.memory) };
        } else {
            tracing::error!("expert pull: a card area stays allocated and registered, a read into it may still be open");
        }
    }
}
/// Owns one card's area. Allocation and registration are given up when the last lease is
/// dropped and the transport has proven that no read into the area is open; without that
/// proof they stay until the process ends.
#[derive(Clone)]
pub struct AreaLease<'a>(Rc<Area<'a>>);
impl<'a> AreaLease<'a> {
    #[cfg(test)]
    pub(crate) fn without_transport(memory: impl AreaMemory + 'a) -> Self {
        Self(Rc::new(Area {
            memory: ManuallyDrop::new(Box::new(memory)),
            quiet: Arc::new(AtomicBool::new(true)),
        }))
    }


    pub fn buffer(&self) -> CuteafdDeviceBuffer { self.0.memory.buffer() }
}

/// How often the swap trace gets the schedule's counters.
const TRACE_EVERY_NS: u64 = 1_000_000_000;

enum Command {
    Request { ticket: Ticket, key: ExpertKey, card: u8, offset: u64, shares: Vec<Share> },
    Cancel(Ticket),
    Stop,
}

pub struct PullTransport<'a> {
    board: Arc<Board>,
    commands: mpsc::Sender<Command>,
    thread: Option<std::thread::JoinHandle<bool>>,
    quiet: Arc<AtomicBool>,
    /// The thread's counters as of its last pass.
    counts: Arc<[AtomicU64; Counts::FIELDS]>,
    shares: BTreeMap<(u32, u32), Vec<Share>>,
    serial: Cell<u64>,
    /// The ranges of tickets that have not ended.
    ranges: RefCell<Vec<(Ticket, u8, u64, u64)>>,
    // Dropped last: the transport's own leases.
    areas: Vec<AreaLease<'a>>,
}

impl<'a> PullTransport<'a> {
    /// Starts the thread over `link`. `catalogs` holds what each Spark rank said it holds;
    /// `areas` one area per card. When the thread ends it hands the link to `after`, with
    /// whether it is proven that no transfer is open any more.
    pub fn start<L: Link + Send + 'static>(link: L, areas: Vec<Box<dyn AreaMemory + 'a>>, catalogs: &[Catalog], stamps: &'static Stamps,
        after: impl FnOnce(L, bool) + Send + 'static) -> Result<Self> {
        Self::start_on(link, areas, catalogs, stamps, after, |body| std::thread::Builder::new().name("expert-pull".into()).spawn(body))
    }

    /// `start`, with the thread's creation as an argument for the tests.
    fn start_on<L: Link + Send + 'static>(link: L, areas: Vec<Box<dyn AreaMemory + 'a>>, catalogs: &[Catalog], stamps: &'static Stamps,
        after: impl FnOnce(L, bool) + Send + 'static, spawn: impl FnOnce(Box<dyn FnOnce() -> bool + Send>) -> std::io::Result<std::thread::JoinHandle<bool>>) -> Result<Self> {
        anyhow::ensure!(!areas.is_empty() && areas.len() <= CARDS && catalogs.len() == link.ranks(), "expert pull: {} areas, {} catalogs, {} Sparks",
            areas.len(), catalogs.len(), link.ranks());
        let mut shares = BTreeMap::<(u32, u32), Vec<Share>>::new();
        for (rank, catalog) in catalogs.iter().enumerate() {
            for (layer, experts) in catalog.layers() {
                for (expert, &bytes) in experts.iter().enumerate().filter(|(_, &bytes)| bytes > 0) {
                    shares.entry((layer, expert as u32)).or_default().push(Share { rank: rank as u8, bytes });
                }
            }
        }
        let (board, quiet) = (Arc::new(Board::default()), Arc::new(AtomicBool::new(false)));
        let areas = areas.into_iter().map(|memory| AreaLease(Rc::new(Area { memory: ManuallyDrop::new(memory), quiet: Arc::clone(&quiet) }))).collect();
        let (commands, inbox) = mpsc::channel();
        let puller = Puller::new(link, Arc::clone(&board), stamps.view());
        let counts = Arc::new(<[AtomicU64; Counts::FIELDS]>::default());
        let shared = Arc::clone(&counts);
        // The thread gets what it runs on only once it exists: if it cannot be created, the link is
        // stopped and handed to `after` here, and the areas go with the proof that nothing reads into them.
        let (hand, start) = mpsc::sync_channel::<(Puller<L>, Box<dyn FnOnce(L, bool) + Send>)>(1);
        let thread = spawn(Box::new(move || {
            let Ok((puller, after)) = start.recv() else { return false };
            let (link, proven) = run(puller, &inbox, stamps, &shared);
            after(link, proven);
            proven
        }));
        let thread = match thread {
            Ok(thread) => { hand.send((puller, Box::new(after))).expect("the thread waits for its start"); thread }
            Err(error) => {
                let (link, proven) = puller.stop();
                after(link, proven);
                quiet.store(proven, Release);
                return Err(anyhow::Error::new(error).context("expert pull: the transport's thread could not be created"));
            }
        };
        Ok(Self { board, commands, thread: Some(thread), quiet, counts, shares, serial: Cell::new(0), ranges: RefCell::new(Vec::new()), areas })
    }

    /// A lease on the card's area. Whoever lets a kernel read the area keeps a lease until
    /// that kernel's work has finished.
    pub fn area(&self, card: u8) -> Result<AreaLease<'a>, PullError> { self.areas.get(card as usize).cloned().ok_or(PullError::Range) }

    /// The Sparks that hold `key` and how many bytes each holds.
    pub fn shares(&self, key: ExpertKey) -> Result<&[Share], PullError> {
        self.shares.get(&(key.layer, key.expert)).map(Vec::as_slice).ok_or(PullError::Unknown(key))
    }

    /// Brings `key` into the card's area from `offset` on: the shares back to back in the
    /// order of `shares(key)`.
    pub fn request(&self, key: ExpertKey, card: u8, offset: u64) -> Result<Ticket, PullError> {
        if self.board.down() { return Err(PullError::Down); }
        let shares = self.shares(key)?.to_vec();
        self.request_shares(key, card, offset, shares)
    }

    /// Brings ONLY the Spark ranks listed in `ranks` (strictly ascending, non-empty, all present
    /// in `shares(key)`) into `card`'s area from `offset` on, back to back in rank order.
    ///
    /// Used by 2× RTX (`CARDS = 2`) where each card pulls strictly its overlapping Spark TP ranks
    /// directly into its own VRAM pull area with zero host-RAM payload hops (`#820`).
    pub fn request_ranks(&self, key: ExpertKey, card: u8, offset: u64, ranks: &[u8]) -> Result<Ticket, PullError> {
        if self.board.down() { return Err(PullError::Down); }
        if ranks.is_empty() || ranks.windows(2).any(|w| w[0] >= w[1]) {
            return Err(PullError::Range);
        }
        let all = self.shares(key)?;
        let mut selected = Vec::with_capacity(ranks.len());
        for &rank in ranks {
            let Some(&share) = all.iter().find(|share| share.rank == rank) else {
                return Err(PullError::Unknown(key));
            };
            selected.push(share);
        }
        self.request_shares(key, card, offset, selected)
    }

    fn request_shares(&self, key: ExpertKey, card: u8, offset: u64, shares: Vec<Share>) -> Result<Ticket, PullError> {
        if self.board.down() { return Err(PullError::Down); }
        let bytes = shares
            .iter()
            .try_fold(0u64, |acc, share| acc.checked_add(u64::from(share.bytes)))
            .ok_or(PullError::Range)?;
        let area = self.areas.get(card as usize).ok_or(PullError::Range)?.buffer().bytes as u64;
        let end = offset.checked_add(bytes).filter(|&end| end <= area).ok_or(PullError::Range)?;
        let mut ranges = self.ranges.borrow_mut();
        ranges.retain(|range| !matches!(self.board.state(range.0), State::Closed) && !self.board.state(range.0).ended());
        if ranges.iter().any(|&(_, other, from, to)| other == card && offset < to && from < end) { return Err(PullError::Range); }
        self.serial.set(self.serial.get() + 1);
        let ticket = self.board.open(self.serial.get()).ok_or(PullError::Full)?;
        ranges.push((ticket, card, offset, end));
        if self.commands.send(Command::Request { ticket, key, card, offset, shares }).is_err() { return Err(PullError::Down); }
        Ok(ticket)
    }

    /// One atomic load, never blocks; `Closed` for a ticket that was given back.
    pub fn state(&self, ticket: Ticket) -> State { self.board.state(ticket) }
    /// When a ticket in Complete, Cancelled or Failed got there; before [`Self::close`].
    pub fn ended_ns(&self, ticket: Ticket) -> u64 { self.board.ended_ns(ticket) }
    /// Rings whenever a ticket will make no more progress by itself. It keeps one ring for a wait that begins later.
    pub fn wake(&self) -> Arc<tokio::sync::Notify> { self.board.wake() }
    /// Counts tickets that reached Complete, Cancelled or Failed.
    pub fn finished(&self) -> u64 { self.board.finished() }
    /// Any state; returns at once.
    pub fn cancel(&self, ticket: Ticket) { let _ = self.commands.send(Command::Cancel(ticket)); }
    /// For the log and the hardware test.
    pub fn counts(&self) -> Counts { Counts::of(std::array::from_fn(|index| self.counts[index].load(Relaxed))) }
    /// Gives a ticket in Complete, Cancelled or Failed back.
    pub fn close(&self, ticket: Ticket) { self.board.close(ticket); }
}

impl Drop for PullTransport<'_> {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        let proven = self.thread.take().is_some_and(|thread| thread.join().unwrap_or(false));
        // Only now may the areas go, and only with proof; consumers' leases keep them longer.
        self.quiet.store(proven, Release);
    }
}

fn run<L: Link>(mut puller: Puller<L>, inbox: &mpsc::Receiver<Command>, stamps: &Stamps, counts: &[AtomicU64; Counts::FIELDS]) -> (L, bool) {
    let (mut published, trace, mut recorded_ns) = (Counts::default(), super::cache::trace::get(), 0);
    let take = |puller: &mut Puller<L>, command: Command| match command {
        Command::Request { ticket, key, card, offset, shares } => { puller.request(ticket, key, card, offset, &shares, now_ns()); true }
        Command::Cancel(ticket) => { puller.cancel(ticket); true }
        Command::Stop => false,
    };
    loop {
        loop {
            match inbox.try_recv() {
                Ok(command) => if !take(&mut puller, command) { return puller.stop(); },
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return puller.stop(),
            }
        }
        let next = puller.step(&mut || (now_ns(), stamps.view()));
        // Also while it spins: idle time is read without a sleep in between.
        if puller.counts != published {
            published = puller.counts;
            for (shared, value) in counts.iter().zip(published.array()) { shared.store(value, Relaxed); }
        }
        if let Some(trace) = trace {
            let now = now_ns();
            if now >= recorded_ns + TRACE_EVERY_NS {
                recorded_ns = now;
                trace.write(puller.record(now));
            }
        }
        let waited = match next {
            Next::Spin => { std::hint::spin_loop(); continue; }
            Next::Sleep(ns) => match inbox.recv_timeout(Duration::from_nanos(ns)) {
                Ok(command) => Some(command),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => None,
            },
            // Nothing to fetch: no work at all until the next command.
            Next::Park => inbox.recv().ok(),
        };
        match waited {
            Some(command) => if !take(&mut puller, command) { return puller.stop(); },
            None => return puller.stop(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::pull::{Failure, Op};
    use std::sync::atomic::AtomicUsize;

    /// A link whose transfers complete at once and whose Sparks never copy anything.
    struct Quiet { ranks: usize, proven: bool, started: Arc<AtomicUsize>, failed: bool }
    impl Link for Quiet {
        fn ranks(&self) -> usize { self.ranks }
        fn start(&mut self, _: usize, _: Op, _: u8) -> Result<bool> {
            assert!(!self.failed, "a transfer was started after the stop began");
            self.started.fetch_add(1, Release);
            Ok(true)
        }
        fn done(&mut self, _: usize) -> Result<bool> { Ok(true) }
        fn head(&self, _: usize, _: usize) -> u64 { 0 }
        fn fail(&mut self, _: &str) -> bool { self.failed = true; self.proven }
    }
    struct Memory(Arc<AtomicBool>, usize);
    impl AreaMemory for Memory {
        fn buffer(&self) -> CuteafdDeviceBuffer { CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), bytes: self.1, device_id: 0, flags: 0 } }
    }
    impl Drop for Memory {
        fn drop(&mut self) { self.0.store(true, Release); }
    }
    fn stamps() -> &'static Stamps { Box::leak(Box::default()) }
    fn catalog() -> Catalog { Catalog::new([(3, vec![1000, 0, 3000])]) }
    fn transport(proven: bool, freed: &Arc<AtomicBool>, ended: &Arc<AtomicBool>) -> (PullTransport<'static>, Arc<AtomicUsize>) {
        let started = Arc::new(AtomicUsize::new(0));
        let link = Quiet { ranks: 2, proven, started: Arc::clone(&started), failed: false };
        let ended = Arc::clone(ended);
        let areas: Vec<Box<dyn AreaMemory>> = vec![Box::new(Memory(Arc::clone(freed), 8000))];
        (PullTransport::start(link, areas, &[catalog(), catalog()], stamps(), move |_, proven| ended.store(proven, Release)).unwrap(), started)
    }
    fn wait(what: impl Fn() -> bool) {
        let end = std::time::Instant::now() + Duration::from_secs(20);
        while !what() { assert!(std::time::Instant::now() < end, "timed out"); std::thread::sleep(Duration::from_millis(1)); }
    }

    #[test]
    fn requests_are_checked_and_tickets_end_and_close() {
        let (freed, ended) = Default::default();
        let (pulls, started) = transport(true, &freed, &ended);
        let key = ExpertKey { layer: 3, expert: 2 };
        assert_eq!(pulls.shares(key).unwrap(), [Share { rank: 0, bytes: 3000 }, Share { rank: 1, bytes: 3000 }]);
        assert_eq!(pulls.request(ExpertKey { layer: 3, expert: 1 }, 0, 0), Err(PullError::Unknown(ExpertKey { layer: 3, expert: 1 })));
        assert_eq!(pulls.request(key, 0, 2001), Err(PullError::Range), "past the area's end");
        assert_eq!(pulls.request(key, 1, 0), Err(PullError::Range), "no such card");
        let ticket = pulls.request(key, 0, 2000).unwrap();
        assert_eq!(pulls.request(ExpertKey { layer: 3, expert: 0 }, 0, 1000), Err(PullError::Range), "overlaps an open ticket");
        let beside = pulls.request(ExpertKey { layer: 3, expert: 0 }, 0, 0).unwrap();
        // The order goes out to the Sparks; they never answer, so cancel ends the ticket.
        // `Ordered` is set when the order's writes are queued; wait until one is out.
        wait(|| pulls.state(ticket) == State::Ordered && started.load(Acquire) > 0);
        pulls.cancel(ticket);
        wait(|| pulls.state(ticket).ended());
        assert_eq!((pulls.state(ticket), pulls.finished()), (State::Cancelled, 1));
        // The range is free again once the ticket has ended; the place only after `close`.
        let again = pulls.request(key, 0, 2000).unwrap();
        assert_ne!(again, ticket);
        pulls.close(ticket);
        assert_eq!((pulls.state(ticket), pulls.state(again) == State::Closed), (State::Closed, false));
        pulls.cancel(beside);
        pulls.cancel(again);
        wait(|| pulls.finished() == 3);
        assert!(started.load(Acquire) > 0);
    }

    /// A link on which the thread is kept from running for 25 ms inside its first start, and
    /// every transfer is found open once before it completes.
    struct Paused { paused: bool, looked: bool, looks: Arc<AtomicUsize> }
    impl Link for Paused {
        fn ranks(&self) -> usize { 1 }
        fn start(&mut self, _: usize, _: Op, _: u8) -> Result<bool> {
            if !std::mem::replace(&mut self.paused, true) { std::thread::sleep(Duration::from_millis(25)); }
            self.looked = false;
            Ok(true)
        }
        fn done(&mut self, _: usize) -> Result<bool> {
            self.looks.fetch_add(1, Release);
            Ok(std::mem::replace(&mut self.looked, true))
        }
        fn head(&self, _: usize, _: usize) -> u64 { 0 }
        fn fail(&mut self, _: &str) -> bool { true }
    }

    #[test]
    fn a_thread_paused_between_its_clock_and_a_post_does_not_take_the_transport_down() {
        let (freed, looks): (Arc<AtomicBool>, Arc<AtomicUsize>) = Default::default();
        let areas: Vec<Box<dyn AreaMemory>> = vec![Box::new(Memory(Arc::clone(&freed), 8000))];
        let link = Paused { paused: false, looked: true, looks: Arc::clone(&looks) };
        let pulls = PullTransport::start(link, areas, &[catalog()], stamps(), |_, _| {}).unwrap();
        let key = ExpertKey { layer: 3, expert: 0 };
        let ticket = pulls.request(key, 0, 0).unwrap();
        // The first transfer went out 25 ms after the pass's clock and was found open right after.
        wait(|| looks.load(Acquire) >= 2);
        assert_ne!(pulls.state(ticket), State::Failed(Failure::Link));
        pulls.cancel(ticket);
        wait(|| pulls.state(ticket).ended());
        assert!(pulls.request(key, 0, 0).is_ok(), "the transport is still up");
    }

    #[test]
    fn a_thread_that_cannot_be_created_leaves_nothing_behind() {
        for proven in [true, false] {
            let (freed, ended, called): (Arc<AtomicBool>, Arc<AtomicBool>, Arc<AtomicBool>) = Default::default();
            let link = Quiet { ranks: 1, proven, started: Default::default(), failed: false };
            let areas: Vec<Box<dyn AreaMemory>> = vec![Box::new(Memory(Arc::clone(&freed), 8000))];
            let (after_ended, after_called) = (Arc::clone(&ended), Arc::clone(&called));
            let result = PullTransport::start_on(link, areas, &[catalog()], stamps(),
                move |_, proven| { after_called.store(true, Release); after_ended.store(proven, Release); },
                |_| Err(std::io::Error::from(std::io::ErrorKind::WouldBlock)));
            assert!(result.is_err());
            assert_eq!((called.load(Acquire), ended.load(Acquire)), (true, proven), "the link was stopped and handed over");
            assert_eq!(freed.load(Acquire), proven, "the area goes, but only with proof");
        }
    }

    #[test]
    fn a_parked_thread_does_nothing_until_a_request_comes() {
        let (freed, ended) = Default::default();
        let (pulls, started) = transport(true, &freed, &ended);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(started.load(Acquire), 0);
        let ticket = pulls.request(ExpertKey { layer: 3, expert: 0 }, 0, 0).unwrap();
        wait(|| started.load(Acquire) > 0);
        pulls.cancel(ticket);
        wait(|| pulls.state(ticket) == State::Cancelled);
    }

    #[test]
    fn the_area_goes_with_the_last_lease_but_only_with_proof() {
        for proven in [true, false] {
            let (freed, ended): (Arc<AtomicBool>, Arc<AtomicBool>) = Default::default();
            let (pulls, _) = transport(proven, &freed, &ended);
            let lease = pulls.area(0).unwrap();
            let ticket = pulls.request(ExpertKey { layer: 3, expert: 0 }, 0, 0).unwrap();
            wait(|| pulls.state(ticket) == State::Ordered);
            let board = Arc::clone(&pulls.board);
            drop(pulls);
            assert_eq!(ended.load(Acquire), proven, "the link was handed over with the drain's result");
            // An open ticket ends with the link, or stays `Cancelling` for good without proof.
            assert_eq!(board.state(ticket), if proven { State::Failed(Failure::Link) } else { State::Cancelling });
            assert!(!freed.load(Acquire), "a consumer's lease keeps the area past the transport");
            assert_eq!(lease.buffer().bytes, 8000);
            drop(lease);
            assert_eq!(freed.load(Acquire), proven, "without proof the area stays for good");
        }
    }

    #[test]
    fn request_ranks_pulls_selected_spark_subsets_across_two_cards() {
        use std::sync::Mutex;
        struct RecordingLink {
            ranks: usize,
            /// Records `(spark_rank, ticket_serial, order_bytes)` for every 3-word order entry write.
            orders: Arc<Mutex<Vec<(usize, u64, u64)>>>,
        }
        impl Link for RecordingLink {
            fn ranks(&self) -> usize { self.ranks }
            fn start(&mut self, rank: usize, op: Op, _: u8) -> Result<bool> {
                if let Op::Write { words, count: 3, .. } = op {
                    self.orders.lock().unwrap().push((rank, words[0], words[2]));
                }
                Ok(true)
            }
            fn done(&mut self, _: usize) -> Result<bool> { Ok(true) }
            fn head(&self, _: usize, _: usize) -> u64 { 0 }
            fn fail(&mut self, _: &str) -> bool { true }
        }
        let orders = Arc::new(Mutex::new(Vec::new()));
        let link = RecordingLink { ranks: 3, orders: Arc::clone(&orders) };
        let freed0 = Arc::new(AtomicBool::new(false));
        let freed1 = Arc::new(AtomicBool::new(false));
        let areas: Vec<Box<dyn AreaMemory>> = vec![
            Box::new(Memory(Arc::clone(&freed0), 6000)),
            Box::new(Memory(Arc::clone(&freed1), 4000)),
        ];
        // 3 Spark ranks, asymmetric share sizes for expert 0: [2000, 1500, 2500] = 6000 B total.
        let catalogs = [
            Catalog::new([(3, vec![2000])]),
            Catalog::new([(3, vec![1500])]),
            Catalog::new([(3, vec![2500])]),
        ];
        let pulls = PullTransport::start(link, areas, &catalogs, stamps(), |_, _| {}).unwrap();
        let key = ExpertKey { layer: 3, expert: 0 };

        // Invalid rank lists fail closed before opening tickets.
        assert_eq!(pulls.request_ranks(key, 0, 0, &[]), Err(PullError::Range));
        assert_eq!(pulls.request_ranks(key, 0, 0, &[1, 1]), Err(PullError::Range));
        assert_eq!(pulls.request_ranks(key, 0, 0, &[2, 1]), Err(PullError::Range));
        assert_eq!(pulls.request_ranks(key, 0, 0, &[3]), Err(PullError::Unknown(key)));
        assert_eq!(pulls.request_ranks(key, 2, 0, &[0]), Err(PullError::Range));
        // Card 1 area is 4000 B: ranks [1, 2] = 4000 B fits at 0, fails at 1.
        assert_eq!(pulls.request_ranks(key, 1, 1, &[1, 2]), Err(PullError::Range));

        // Card 0 pulls ranks [0, 1] (3500 B) at offset 0; Card 1 pulls ranks [1, 2] (4000 B) at offset 0.
        let t0 = pulls.request_ranks(key, 0, 0, &[0, 1]).unwrap();
        let t1 = pulls.request_ranks(key, 1, 0, &[1, 2]).unwrap();
        // Card 0 still has [3500..6000) free (2500 B -> fits rank [2] at offset 3500; overlaps at 3499).
        assert_eq!(pulls.request_ranks(key, 0, 3499, &[2]), Err(PullError::Range));
        let t0_tail = pulls.request_ranks(key, 0, 3500, &[2]).unwrap();

        // Wait until all 5 rank-order writes (2 for t0, 2 for t1, 1 for t0_tail) have been posted.
        wait(|| {
            pulls.state(t0) == State::Ordered
                && pulls.state(t1) == State::Ordered
                && pulls.state(t0_tail) == State::Ordered
                && orders.lock().unwrap().len() >= 5
        });
        let recorded = orders.lock().unwrap().clone();
        let ranks_for_serial = |want_serial: u64| -> Vec<(usize, u64)> {
            let mut out: Vec<(usize, u64)> = recorded
                .iter()
                .filter(|&&(_, serial, _)| serial == want_serial)
                .map(|&(rank, _, bytes)| (rank, bytes))
                .collect();
            out.sort_unstable();
            out
        };
        assert_eq!(ranks_for_serial(1), vec![(0, 2000), (1, 1500)], "card 0 (serial 1) must order ONLY ranks [0, 1]");
        assert_eq!(ranks_for_serial(2), vec![(1, 1500), (2, 2500)], "card 1 (serial 2) must order ONLY ranks [1, 2]");
        assert_eq!(ranks_for_serial(3), vec![(2, 2500)], "card 0 tail (serial 3) must order ONLY rank [2]");

        for t in [t0, t1, t0_tail] {
            pulls.cancel(t);
        }
        wait(|| pulls.finished() == 3);
        for t in [t0, t1, t0_tail] {
            pulls.close(t);
        }
        drop(pulls);
        assert!(freed0.load(Acquire) && freed1.load(Acquire));
    }
}
