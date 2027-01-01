//! Expert pull (#1518): the ring a Spark stages pieces of its resident experts in, and the
//! Spark's side of it. The card's side is `pull.rs`.
//!
//! The arena is `ARENA` bytes of RDMA-readable host memory on the Spark. All words are u64:
//!
//! | Offset | Written by | Content |
//! |---|---|---|
//! | 0 | Spark | `SLOTS` slots of `PIECE` bytes |
//! | `ORDERS` | card | word 0 orders submitted, 1 epoch, 2 pieces acknowledged; from word 8 `QUEUE` orders of 4 words (id, layer << 32 \| expert, bytes, unused); from word 32 `QUEUE` cancelled ids |
//! | `STATUS` | Spark | word 0 epoch taken over, 1 orders finished, 2 pieces ready, 3 catalog words, 4 checksum table words, 5 compact layers; from word 8 `QUEUE` results (id << 8 \| code); from word 64 the slot numbers |
//! | `CATALOG` | Spark | u32 words: layers, then per layer its id, its experts and each expert's bytes |
//!
//! Piece `n` (counted from the epoch's start) lies in slot `n % SLOTS`. A slot's number is 0
//! from before its copy is queued until the copy's event has completed, then `id << 20 | piece + 1`.
//! The Spark writes piece `n` only while `n < acknowledged + SLOTS`, so it never overwrites a
//! slot the card has not taken. The card reads the number before and after the data; only an
//! unchanged number confirms the bytes.
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::sync::atomic::{fence, AtomicU64, Ordering::*};

pub const PIECE: usize = 512 << 10;
pub const SLOTS: usize = 12;
pub const RING: usize = SLOTS * PIECE;
pub const ORDERS: usize = RING;
pub const STATUS: usize = RING + 4096;
pub const CATALOG: usize = RING + (64 << 10);
pub const ARENA: usize = 8 << 20;
/// Orders the Spark holds at a time.
pub const QUEUE: usize = 4;
/// Pieces copied after one decode reply (measured: 3 cost about 1% of a wave, 4 more).
pub const BATCH: usize = 3;

/// Word indices in the orders page.
pub const SUBMITTED: usize = 0;
pub const EPOCH: usize = 1;
pub const ACKNOWLEDGED: usize = 2;
/// Not 0: the card asks for the hardware test's checksum table (`pull_check`).
pub const CHECK: usize = 3;
pub const ENTRIES: usize = 8;
pub const ENTRY_WORDS: usize = 4;
pub const CANCELLED: usize = 32;
/// Word indices in the status page (`EPOCH` is word 0 there).
pub const TAKEN_EPOCH: usize = 0;
pub const FINISHED: usize = 1;
pub const READY: usize = 2;
pub const CATALOG_WORDS: usize = 3;
pub const COMPACT_LAYERS: usize = 5;
pub const RESULTS: usize = 8;
pub const NUMBERS: usize = 64;
/// Status words the card reads at the start and end of a gap.
pub const HEAD_WORDS: usize = NUMBERS + SLOTS;

/// How an order ended on the Spark.
pub const COPIED: u64 = 1;
pub const MISMATCH: u64 = 2;
pub const DROPPED: u64 = 3;

pub const MAX_ID: u64 = (1 << 44) - 1;
pub fn number(id: u64, piece: u64) -> u64 { id << 20 | (piece + 1) }
/// The order id and piece a non-zero slot number names.
pub fn named(number: u64) -> (u64, u64) { (number >> 20, (number & 0xf_ffff) - 1) }
pub fn pieces(bytes: u64) -> u64 { bytes.div_ceil(PIECE as u64) }
pub fn piece_bytes(bytes: u64, piece: u64) -> usize { (bytes - piece * PIECE as u64).min(PIECE as u64) as usize }

/// The bytes each Spark holds per expert, as the Spark publishes them.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Catalog(BTreeMap<u32, Vec<u32>>);
impl Catalog {
    pub fn new(layers: impl IntoIterator<Item = (u32, Vec<u32>)>) -> Self { Self(layers.into_iter().collect()) }
    pub fn bytes(&self, layer: u32, expert: u32) -> Option<u32> {
        self.0.get(&layer)?.get(expert as usize).copied().filter(|&bytes| bytes > 0)
    }
    pub fn layers(&self) -> impl Iterator<Item = (u32, &[u32])> { self.0.iter().map(|(layer, experts)| (*layer, experts.as_slice())) }
    pub fn largest(&self) -> u32 { self.0.values().flatten().copied().max().unwrap_or(0) }
    pub fn words(&self) -> Vec<u32> {
        let mut words = vec![self.0.len() as u32];
        for (layer, experts) in &self.0 {
            words.extend([*layer, experts.len() as u32]);
            words.extend(experts);
        }
        words
    }
    pub fn parse(words: &[u32]) -> Result<Self> {
        let mut rest = words.split_first().context("empty expert catalog")?;
        let mut layers = BTreeMap::new();
        for _ in 0..*rest.0 {
            let [layer, experts, tail @ ..] = rest.1 else { anyhow::bail!("expert catalog ends in a layer header") };
            ensure!(tail.len() >= *experts as usize, "expert catalog ends in layer {layer}");
            let (sizes, tail) = tail.split_at(*experts as usize);
            ensure!(layers.insert(*layer, sizes.to_vec()).is_none(), "expert catalog names layer {layer} twice");
            rest = (rest.0, tail);
        }
        ensure!(rest.1.is_empty(), "expert catalog has {} words too many", rest.1.len());
        Ok(Self(layers))
    }
}

/// The Spark's copies out of its resident experts.
pub trait Copier {
    /// Queues the copy of `bytes` of the expert's resident bytes from `from` on to ring offset `to`.
    fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()>;
    /// Ends a batch: `done` then speaks for every copy queued so far.
    fn mark(&mut self) -> Result<()>;
    /// Whether every copy before the last `mark` has completed. Never blocks.
    fn done(&mut self) -> Result<bool>;
}

#[derive(Debug, Clone, Copy)]
struct Order { sequence: u64, id: u64, layer: u32, expert: u32, bytes: u64, next: u64 }
#[derive(Debug, Clone, Copy)]
enum Step { Piece { n: u64, number: u64 }, End { sequence: u64, id: u64, code: u64 } }

/// The Spark's side, driven by the worker's loop.
pub struct Producer<C: Copier> {
    base: *mut u8,
    pub copier: C,
    catalog: Catalog,
    epoch: u64,
    /// Orders taken from the queue and pieces whose copy was queued, in this epoch.
    taken: u64,
    begun: u64,
    ready: u64,
    finished: u64,
    current: Option<Order>,
    /// What the queued batch publishes once its event has completed, in order.
    open: Vec<Step>,
    /// A submitted count outside the window was logged in this epoch.
    refused: bool,
}
impl<C: Copier> Producer<C> {
    /// Publishes the catalog. The pages are expected zeroed.
    ///
    /// # Safety
    /// `base` is 8-byte aligned and valid for `ARENA` bytes for as long as this lives, and
    /// nothing else in this process writes the status page, the catalog or the slots.
    pub unsafe fn new(base: *mut u8, copier: C, catalog: Catalog) -> Result<Self> {
        let words = catalog.words();
        ensure!(words.len() * 4 <= ARENA - CATALOG, "the expert catalog of {} words does not fit the export arena", words.len());
        ensure!(base as usize % 8 == 0, "the export arena is not word aligned");
        for (i, word) in words.iter().enumerate() {
            // SAFETY: in bounds (checked above) and 4-byte aligned.
            unsafe { base.add(CATALOG + i * 4).cast::<u32>().write(word.to_le()) };
        }
        let me = Self { base, copier, catalog, epoch: 0, taken: 0, begun: 0, ready: 0, finished: 0, current: None,
            open: Vec::with_capacity(BATCH + QUEUE), refused: false };
        me.status(CATALOG_WORDS).store(words.len() as u64, Release);
        Ok(me)
    }
    /// Registration telemetry only. Publish before the first epoch is acknowledged.
    pub(crate) fn publish_compact_layers(&self, count: usize) {
        self.status(COMPACT_LAYERS).store(count as u64, Release);
    }
    fn word(&self, page: usize, index: usize) -> &AtomicU64 {
        debug_assert!(index < 512);
        // SAFETY: `new`'s contract; shared words are only accessed atomically.
        unsafe { &*self.base.add(page + index * 8).cast::<AtomicU64>() }
    }
    fn orders(&self, index: usize) -> u64 { self.word(ORDERS, index).load(Acquire) }
    /// For the log: orders taken, pieces begun, pieces ready, orders finished, and what the card says it submitted and acknowledged.
    pub fn progress(&self) -> [u64; 6] { [self.taken, self.begun, self.ready, self.finished, self.orders(SUBMITTED), self.orders(ACKNOWLEDGED)] }
    /// Whether an epoch is taken over and its card asked for the checksum table.
    pub fn check_wanted(&self) -> bool { self.epoch != 0 && self.orders(CHECK) != 0 }
    fn status(&self, index: usize) -> &AtomicU64 { self.word(STATUS, index) }

    /// Whether an order or a copy is open: the worker then keeps stepping instead of parking.
    pub fn busy(&self) -> bool { self.current.is_some() || !self.open.is_empty() }
    /// Whether the open order can only go on once the card has acknowledged pieces: every slot
    /// is taken and no copy is open, so nothing this side does makes progress.
    pub fn waits_for_card(&self) -> bool {
        self.current.is_some() && self.open.is_empty() && self.begun >= self.orders(ACKNOWLEDGED).min(self.ready) + SLOTS as u64
    }

    /// One step. It first publishes a batch whose copies have completed. With `budget > 0`
    /// (a decode reply went out and nothing is held, or the worker is idle) it then takes
    /// orders and queues up to `budget` pieces.
    pub fn step(&mut self, budget: usize) -> Result<()> {
        if self.open.iter().any(|step| matches!(step, Step::Piece { .. })) {
            if !self.copier.done()? { return Ok(()); }
            self.publish();
        }
        if budget == 0 { return Ok(()); }
        let epoch = self.orders(EPOCH);
        if epoch != self.epoch {
            // A new attach: nothing of the old one counts. The epoch is echoed last.
            for slot in 0..SLOTS { self.status(NUMBERS + slot).store(0, Release); }
            for index in [FINISHED, READY].into_iter().chain(RESULTS..RESULTS + QUEUE) { self.status(index).store(0, Release); }
            (self.epoch, self.taken, self.begun, self.ready, self.finished, self.current, self.refused) = (epoch, 0, 0, 0, 0, None, false);
            self.status(TAKEN_EPOCH).store(epoch, Release);
        }
        if epoch == 0 { return Ok(()); }
        let (submitted, room) = (self.orders(SUBMITTED), self.orders(ACKNOWLEDGED).min(self.ready) + SLOTS as u64);
        let mut queued = 0;
        while queued < budget {
            let Some(order) = self.current else {
                // No card leaves more than `QUEUE` orders unfinished: any other count is not followed.
                if self.taken >= submitted { break; }
                if submitted - self.finished > QUEUE as u64 {
                    if !std::mem::replace(&mut self.refused, true) {
                        tracing::error!(epoch = self.epoch, submitted, taken = self.taken, finished = self.finished,
                            "expert pull: the card's submitted count is outside the order window, no order is taken while it is");
                    }
                    break;
                }
                let entry = ENTRIES + (self.taken % QUEUE as u64) as usize * ENTRY_WORDS;
                let (id, key, bytes) = (self.orders(entry), self.orders(entry + 1), self.orders(entry + 2));
                let order = Order { sequence: self.taken, id, layer: (key >> 32) as u32, expert: key as u32, bytes, next: 0 };
                self.taken += 1;
                let known = self.catalog.bytes(order.layer, order.expert).map(u64::from);
                if id == 0 || id > MAX_ID || known != Some(bytes) {
                    self.open.push(Step::End { sequence: order.sequence, id, code: MISMATCH });
                } else { self.current = Some(order); }
                continue;
            };
            if self.orders(CANCELLED + (order.sequence % QUEUE as u64) as usize) == order.id {
                self.open.push(Step::End { sequence: order.sequence, id: order.id, code: DROPPED });
                self.current = None;
                continue;
            }
            if self.begun >= room { break; }
            let slot = (self.begun % SLOTS as u64) as usize;
            self.status(NUMBERS + slot).store(0, Release);
            fence(SeqCst);
            self.copier.copy(order.layer, order.expert, (order.next as usize) * PIECE, slot * PIECE, piece_bytes(order.bytes, order.next))?;
            self.open.push(Step::Piece { n: self.begun, number: number(order.id, order.next) });
            self.begun += 1;
            queued += 1;
            if order.next + 1 == pieces(order.bytes) {
                self.open.push(Step::End { sequence: order.sequence, id: order.id, code: COPIED });
                self.current = None;
            } else { self.current = Some(Order { next: order.next + 1, ..order }); }
        }
        if queued > 0 { self.copier.mark() } else { self.publish(); Ok(()) }
    }

    /// Publishes the open batch: every copy in it has completed (or it holds none).
    fn publish(&mut self) {
        // The batch's storage is kept for the next one.
        let mut open = std::mem::take(&mut self.open);
        for step in open.drain(..) {
            match step {
                Step::Piece { n, number } => {
                    self.status(NUMBERS + (n % SLOTS as u64) as usize).store(number, Release);
                    self.ready = n + 1;
                }
                Step::End { sequence, id, code } => {
                    self.status(RESULTS + (sequence % QUEUE as u64) as usize).store(id << 8 | code, Release);
                    self.finished = sequence + 1;
                }
            }
        }
        self.open = open;
        self.status(READY).store(self.ready, Release);
        self.status(FINISHED).store(self.finished, Release);
    }
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) mod testing {
    use super::*;

    /// An export arena for CPU tests, with word access for both sides.
    pub struct Arena(Vec<AtomicU64>);
    impl Arena {
        pub fn new() -> Self { Self((0..ARENA / 8).map(|_| AtomicU64::new(0)).collect()) }
        pub fn base(&self) -> *mut u8 { self.0.as_ptr() as *mut u8 }
        pub fn word(&self, page: usize, index: usize) -> &AtomicU64 { &self.0[page / 8 + index] }
        pub fn bytes(&self, offset: usize, bytes: usize) -> Vec<u8> {
            // SAFETY: in bounds; tests read while no copy runs, or accept torn bytes.
            (0..bytes).map(|i| unsafe { self.base().add(offset + i).read_volatile() }).collect()
        }
        pub fn catalog(&self) -> Catalog {
            let words = self.word(STATUS, CATALOG_WORDS).load(Acquire) as usize;
            Catalog::parse(&self.bytes(CATALOG, words * 4).chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>()).unwrap()
        }
        /// The card's order `sequence`, the submitted count last.
        pub fn order(&self, sequence: u64, id: u64, layer: u32, expert: u32, bytes: u64) {
            let entry = ENTRIES + (sequence as usize % QUEUE) * ENTRY_WORDS;
            self.word(ORDERS, entry).store(id, Release);
            self.word(ORDERS, entry + 1).store(u64::from(layer) << 32 | u64::from(expert), Release);
            self.word(ORDERS, entry + 2).store(bytes, Release);
            self.word(ORDERS, SUBMITTED).store(sequence + 1, Release);
        }
    }
    /// What an expert's byte `at` is.
    pub fn weight(layer: u32, expert: u32, at: usize) -> u8 {
        ((u64::from(layer) << 40 | u64::from(expert) << 24 | at as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
    }
    /// Copies that land only when `done` is asked after `delay` refusals.
    pub struct Copies { pub base: *mut u8, pub queued: Vec<(u32, u32, usize, usize, usize)>, pub marked: usize, pub delay: usize, pub log: Vec<(u32, u32, usize, usize, usize)> }
    // SAFETY: the pointer is only used while the test's arena lives.
    unsafe impl Send for Copies {}
    impl Copies {
        pub fn new(base: *mut u8) -> Self { Self { base, queued: Vec::new(), marked: 0, delay: 0, log: Vec::new() } }
    }
    impl Copier for Copies {
        fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
            ensure!(to + bytes <= RING, "copy past the ring");
            self.queued.push((layer, expert, from, to, bytes));
            self.log.push((layer, expert, from, to, bytes));
            Ok(())
        }
        fn mark(&mut self) -> Result<()> { self.marked = self.queued.len(); Ok(()) }
        fn done(&mut self) -> Result<bool> {
            if self.delay > 0 { self.delay -= 1; return Ok(false); }
            for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
                // SAFETY: in the ring (checked in `copy`).
                for i in 0..bytes { unsafe { self.base.add(to + i).write_volatile(weight(layer, expert, from + i)) }; }
            }
            self.marked = 0;
            Ok(true)
        }
    }
    pub fn catalog() -> Catalog {
        Catalog::new([(3, vec![5 * PIECE as u32 / 2; 4]), (7, vec![20 * PIECE as u32, 100, 0])])
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    fn producer(arena: &Arena) -> Producer<Copies> {
        // SAFETY: the arena outlives the producer in every test.
        let producer = unsafe { Producer::new(arena.base(), Copies::new(arena.base()), catalog()) }.unwrap();
        arena.word(ORDERS, EPOCH).store(9, Release);
        producer
    }
    fn numbers(arena: &Arena) -> Vec<u64> { (0..SLOTS).map(|slot| arena.word(STATUS, NUMBERS + slot).load(Acquire)).collect() }
    fn status(arena: &Arena, index: usize) -> u64 { arena.word(STATUS, index).load(Acquire) }

    #[test]
    fn the_catalog_round_trips_and_refuses_damage() {
        let arena = Arena::new();
        let _producer = producer(&arena);
        assert_eq!(arena.catalog(), catalog());
        assert_eq!((catalog().bytes(7, 1), catalog().bytes(7, 2), catalog().bytes(7, 3), catalog().bytes(4, 0)), (Some(100), None, None, None));
        assert_eq!(catalog().largest(), 20 * PIECE as u32);
        let words = catalog().words();
        assert!(Catalog::parse(&words[..words.len() - 1]).is_err() && Catalog::parse(&[]).is_err());
        assert!(Catalog::parse(&[words.as_slice(), &[1]].concat()).is_err());
        assert_eq!(named(number(MAX_ID, 1_048_574)), (MAX_ID, 1_048_574));
        assert_eq!((pieces(1), pieces(PIECE as u64), pieces(PIECE as u64 + 1), piece_bytes(PIECE as u64 + 1, 1)), (1, 1, 2, 1));
    }

    #[test]
    fn a_number_appears_only_after_its_copy_completed() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        producer.publish_compact_layers(1);
        arena.order(0, 41, 3, 2, 5 * PIECE as u64 / 2);
        producer.step(0).unwrap();
        assert!(producer.copier.log.is_empty(), "without a budget nothing is taken");
        producer.copier.delay = 2;
        producer.step(BATCH).unwrap();
        assert_eq!(status(&arena, TAKEN_EPOCH), 9);
        assert_eq!(status(&arena, COMPACT_LAYERS), 1);
        assert_eq!(producer.copier.log, [(3, 2, 0, 0, PIECE), (3, 2, PIECE, PIECE, PIECE), (3, 2, 2 * PIECE, 2 * PIECE, PIECE / 2)]);
        // The event is late: two more steps see it open, the numbers stay 0 and no new copy starts.
        for _ in 0..2 {
            producer.step(BATCH).unwrap();
            assert_eq!((numbers(&arena), status(&arena, READY), status(&arena, FINISHED)), (vec![0; SLOTS], 0, 0));
        }
        assert!(producer.busy());
        producer.step(0).unwrap();
        assert_eq!(numbers(&arena)[..4], [number(41, 0), number(41, 1), number(41, 2), 0]);
        assert_eq!((status(&arena, READY), status(&arena, FINISHED), status(&arena, RESULTS)), (3, 1, 41 << 8 | COPIED));
        assert_eq!(arena.bytes(2 * PIECE, PIECE / 2), (0..PIECE / 2).map(|i| weight(3, 2, 2 * PIECE + i)).collect::<Vec<_>>());
        assert!(!producer.busy());
    }

    #[test]
    fn an_unacknowledged_slot_is_never_written_again() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 1, 7, 0, 20 * PIECE as u64);
        for _ in 0..10 { producer.step(BATCH).unwrap(); }
        assert_eq!((producer.copier.log.len(), status(&arena, READY)), (SLOTS, SLOTS as u64));
        assert_eq!(numbers(&arena), (0..SLOTS as u64).map(|piece| number(1, piece)).collect::<Vec<_>>());
        // An acknowledgement beyond what is ready counts only as far as that.
        arena.word(ORDERS, ACKNOWLEDGED).store(5, Release);
        for _ in 0..10 { producer.step(BATCH).unwrap(); }
        assert_eq!(status(&arena, READY), SLOTS as u64 + 5);
        assert_eq!(numbers(&arena)[..6], [number(1, 12), number(1, 13), number(1, 14), number(1, 15), number(1, 16), number(1, 5)]);
        arena.word(ORDERS, ACKNOWLEDGED).store(u64::MAX, Release);
        for _ in 0..10 { producer.step(1).unwrap(); }
        assert_eq!((status(&arena, READY), status(&arena, FINISHED)), (20, 1));
    }

    #[test]
    fn a_slot_has_no_number_while_its_next_copy_runs() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 1, 7, 0, 20 * PIECE as u64);
        for _ in 0..10 { producer.step(BATCH).unwrap(); }
        arena.word(ORDERS, ACKNOWLEDGED).store(BATCH as u64, Release);
        producer.copier.delay = 2;
        for _ in 0..3 {
            // Once to queue the copies, then twice to find them still running.
            producer.step(BATCH).unwrap();
            assert_eq!(numbers(&arena)[..BATCH + 1], [0, 0, 0, number(1, 3)]);
        }
        producer.step(0).unwrap();
        assert_eq!(numbers(&arena)[..BATCH + 1], [number(1, 12), number(1, 13), number(1, 14), number(1, 3)]);
    }

    #[test]
    fn orders_run_on_into_each_other_and_a_cancelled_or_wrong_one_is_skipped() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 5, 7, 1, 100);
        arena.order(1, 6, 7, 1, 101);
        arena.order(2, 7, 4, 0, 100);
        arena.order(3, 8, 7, 0, 20 * PIECE as u64);
        producer.step(BATCH).unwrap();
        producer.step(0).unwrap();
        // One small expert, two refused orders, and two pieces of the next in the same batch.
        assert_eq!(producer.copier.log, [(7, 1, 0, 0, 100), (7, 0, 0, PIECE, PIECE), (7, 0, PIECE, 2 * PIECE, PIECE)]);
        assert_eq!((0..3).map(|i| status(&arena, RESULTS + i)).collect::<Vec<_>>(), [5 << 8 | COPIED, 6 << 8 | MISMATCH, 7 << 8 | MISMATCH]);
        assert_eq!((status(&arena, FINISHED), status(&arena, READY)), (3, 3));
        arena.word(ORDERS, CANCELLED + 3).store(8, Release);
        arena.order(4, 9, 7, 1, 100);
        producer.step(BATCH).unwrap();
        producer.step(0).unwrap();
        assert_eq!(producer.copier.log.len(), 4, "no further piece of the cancelled order");
        assert_eq!((status(&arena, RESULTS + 3), status(&arena, RESULTS), status(&arena, FINISHED)), (8 << 8 | DROPPED, 9 << 8 | COPIED, 5));
        assert_eq!(numbers(&arena)[..4], [number(5, 0), number(8, 0), number(8, 1), number(9, 0)]);
    }

    #[test]
    fn a_new_epoch_starts_from_nothing() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 5, 7, 0, 20 * PIECE as u64);
        producer.step(BATCH).unwrap();
        producer.step(BATCH).unwrap();
        assert_eq!(status(&arena, READY), 3);
        arena.word(ORDERS, SUBMITTED).store(0, Release);
        arena.word(ORDERS, EPOCH).store(10, Release);
        producer.step(BATCH).unwrap();
        assert_eq!((status(&arena, TAKEN_EPOCH), status(&arena, READY), numbers(&arena)), (10, 0, vec![0; SLOTS]));
        assert!(!producer.busy());
        arena.order(0, 6, 7, 1, 100);
        producer.step(BATCH).unwrap();
        producer.step(0).unwrap();
        assert_eq!((numbers(&arena)[0], status(&arena, READY)), (number(6, 0), 1));
    }

    #[test]
    fn a_submitted_count_outside_the_window_is_not_followed() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        // No card leaves more than `QUEUE` orders unfinished; the entries behind this count are empty.
        arena.word(ORDERS, SUBMITTED).store(100_000, Release);
        producer.step(BATCH).unwrap();
        assert!(producer.taken <= QUEUE as u64 && producer.open.len() <= BATCH + QUEUE, "{} taken, {} steps", producer.taken, producer.open.len());
        assert_eq!((status(&arena, FINISHED), producer.busy(), producer.refused), (0, false, true));
        // A count inside the window is served as before.
        arena.order(0, 5, 7, 1, 100);
        producer.step(BATCH).unwrap();
        producer.step(0).unwrap();
        assert_eq!((status(&arena, FINISHED), numbers(&arena)[0]), (1, number(5, 0)));
    }

    #[test]
    fn publishing_keeps_the_batch_storage() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 5, 7, 0, 20 * PIECE as u64);
        producer.step(BATCH).unwrap();
        producer.step(0).unwrap();
        assert_eq!(status(&arena, READY), BATCH as u64);
        assert!(producer.open.is_empty() && producer.open.capacity() >= BATCH + QUEUE, "capacity {}", producer.open.capacity());
    }

    #[test]
    fn a_full_ring_waits_for_the_card_and_for_nothing_else() {
        let arena = Arena::new();
        let mut producer = producer(&arena);
        arena.order(0, 5, 7, 0, 20 * PIECE as u64);
        producer.step(BATCH).unwrap();
        assert!(producer.busy() && !producer.waits_for_card(), "copies are open");
        while status(&arena, READY) < SLOTS as u64 { producer.step(BATCH).unwrap(); }
        producer.step(BATCH).unwrap();
        assert!(producer.busy() && producer.waits_for_card(), "all {SLOTS} slots are taken and published");
        arena.word(ORDERS, ACKNOWLEDGED).store(2, Release);
        assert!(!producer.waits_for_card());
    }
}
