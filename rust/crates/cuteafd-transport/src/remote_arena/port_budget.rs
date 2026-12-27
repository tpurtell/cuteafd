//! One budget for RDMA reads per coordinator port, shared by every engine in the process (#1518).
//!
//! Each engine paces itself today (`RemoteArenaCopyEngine`), and [`super::pacer`] only watches
//! foreign traffic. This counts read bytes, reading Sparks and open requests over all engines
//! until each completion, and gives the right of way by [`Class`].
//!
//! Rules for callers:
//! - Take a [`Credit`] per read and hand it to `RemoteArenaEngine::submit` as the transfer's
//!   hold: it returns at the completion or after a proven drain.
//! - Split a chain into reads of at most [`Limits::chunk_bytes`] before asking.
//! - On `None` keep the work and ask again later, and keep taking in completions meanwhile.
//! - Hold a [`Waiting`] guard only for work that could be posted right now, never for work
//!   that waits for something else.
//! - After a drain that proved nothing, call [`PortBudget::abandon`] for the class.
//!
//! Writes (page saves) take a credit too, so that they have a class and stop for a drained
//! device, but they do not count against the read limits: those were measured for what the
//! port receives, and the engine paces its writes itself.
//!
//! A lower class is not shut out for good: after [`TURN_AFTER`] behind higher classes it gets one
//! read, so a higher class waits for at most that one read more.
use super::pacer::{SharedPortPressure, SharedPortState};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a class is held back by higher ones before it gets one read through.
pub const TURN_AFTER: Duration = Duration::from_millis(100);

/// Who reads, in order of right of way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// A record a running request waits for.
    Miss = 0,
    /// Prefix save or restore.
    Prefix = 1,
    /// Pieces of experts.
    Pull = 2,
}
const CLASSES: usize = 3;
const RANKS: usize = cuteafd_core::MAX_SPARK_WORLD;

/// What may be out on the port at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub read_bytes: usize,
    /// Sparks with a read out.
    pub ranks: usize,
    pub requests: usize,
    /// The largest single read.
    pub chunk_bytes: usize,
}
impl Limits {
    /// The idle port, as measured in #835: 4 MiB out, 3 Sparks, 512 KiB reads.
    pub const IDLE: Self = Self { read_bytes: 4 << 20, ranks: 3, requests: 16, chunk_bytes: 512 << 10 };
    const SHARED_CHUNK: usize = 128 << 10;
    /// The limits while the port monitor reports `state` (the prefix engine's rule, #852).
    pub fn under(self, state: SharedPortState) -> Self {
        let chunk_bytes = self.chunk_bytes.min(Self::SHARED_CHUNK).min(self.read_bytes).max(1);
        match state {
            SharedPortState::Dedicated => self,
            SharedPortState::SharedActive => {
                let ranks = (self.ranks / 3).max(1);
                Self { ranks, read_bytes: (chunk_bytes * 2 * ranks).min(self.read_bytes), chunk_bytes, ..self }
            }
            SharedPortState::Congested => Self { ranks: 1, read_bytes: chunk_bytes, chunk_bytes, ..self },
        }
    }
}

#[derive(Debug, Default, Clone)]
struct Account { bytes: usize, requests: usize, ranks: [u32; RANKS], devices: Vec<(i32, u32)>, writes: Vec<(i32, u32)> }
fn count(devices: &mut Vec<(i32, u32)>, device: i32) -> &mut u32 {
    if let Some(at) = devices.iter().position(|entry| entry.0 == device) { return &mut devices[at].1; }
    devices.push((device, 0));
    &mut devices.last_mut().expect("just pushed").1
}
impl Account {
    fn on(&self, device: i32) -> u32 { self.devices.iter().chain(&self.writes).filter(|entry| entry.0 == device).map(|entry| entry.1).sum() }
    fn busy(&self) -> bool { self.requests > 0 || self.writes.iter().any(|entry| entry.1 > 0) }
}
#[derive(Default)]
struct Inner {
    out: [Account; CLASSES],
    waiting: [usize; CLASSES],
    /// Counts up when a class is abandoned: credits from before no longer count.
    era: [u64; CLASSES],
    abandoned: [bool; CLASSES],
    /// Since when a class is held back only by higher classes.
    held: [Option<Instant>; CLASSES],
    draining: Vec<i32>,
    pressure: Option<Arc<SharedPortPressure>>,
}

pub struct PortBudget { base: Limits, inner: Mutex<Inner> }
impl std::fmt::Debug for PortBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("PortBudget").field("base", &self.base).finish() }
}

/// A read's share of the budget; given back when dropped.
#[derive(Debug)]
pub struct Credit { budget: Arc<PortBudget>, class: Class, rank: u8, device: i32, bytes: u32, era: u64, write: bool }
impl Drop for Credit {
    fn drop(&mut self) {
        let mut inner = self.budget.lock();
        let class = self.class as usize;
        // Its class was abandoned meanwhile: it was taken out of the count then.
        if inner.era[class] != self.era { return; }
        let account = &mut inner.out[class];
        if self.write { *count(&mut account.writes, self.device) -= 1; return; }
        account.bytes -= self.bytes as usize;
        account.requests -= 1;
        account.ranks[self.rank as usize] -= 1;
        *count(&mut account.devices, self.device) -= 1;
    }
}
/// Announces work of a class that is ready to be posted; ends when dropped.
#[derive(Debug)]
pub struct Waiting { budget: Arc<PortBudget>, class: Class }
impl Drop for Waiting {
    fn drop(&mut self) { self.budget.lock().waiting[self.class as usize] -= 1; }
}

impl PortBudget {
    pub fn new(base: Limits) -> Arc<Self> { Arc::new(Self { base, inner: Mutex::new(Inner::default()) }) }
    /// The process's budget for one RDMA device and port, with the idle limits.
    pub fn for_port(device: &str, port: u32) -> Arc<Self> {
        static PORTS: OnceLock<Mutex<Vec<(String, u32, Arc<PortBudget>)>>> = OnceLock::new();
        let mut ports = PORTS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = ports.iter().find(|entry| entry.0 == device && entry.1 == port) { return Arc::clone(&found.2); }
        let budget = Self::new(Limits::IDLE);
        ports.push((device.into(), port, Arc::clone(&budget)));
        budget
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> { self.inner.lock().unwrap_or_else(|e| e.into_inner()) }

    /// The port monitor whose state narrows the limits for every engine.
    pub fn watch(&self, pressure: Arc<SharedPortPressure>) { self.lock().pressure = Some(pressure); }
    /// The limits in force now. A limit that shrank only stops new reads: what is out completes.
    pub fn limits(&self) -> Limits { Self::limits_of(self.base, &self.lock()) }
    fn limits_of(base: Limits, inner: &Inner) -> Limits {
        base.under(inner.pressure.as_ref().map_or(SharedPortState::Dedicated, |pressure| pressure.state()))
    }

    /// Work of `class` is ready to be posted. While the guard lives, no lower class gets a credit.
    pub fn waiting(self: &Arc<Self>, class: Class) -> Waiting {
        self.lock().waiting[class as usize] += 1;
        Waiting { budget: Arc::clone(self), class }
    }

    /// A credit for one read of `bytes` from Spark `rank` into CUDA device `device`. `None` if a
    /// limit would be passed, a higher class is waiting or has work out, another device still
    /// has reads out on this port, `device` is being drained, or the class was abandoned.
    /// A read larger than the limits is granted only when nothing else is out. A class held
    /// back by higher ones for [`TURN_AFTER`] gets one read through, if the limits allow it.
    pub fn try_read(self: &Arc<Self>, class: Class, rank: u8, device: i32, bytes: u32) -> Option<Credit> {
        self.try_read_at(Instant::now(), class, rank, device, bytes)
    }
    fn try_read_at(self: &Arc<Self>, now: Instant, class: Class, rank: u8, device: i32, bytes: u32) -> Option<Credit> {
        let mut inner = self.lock();
        let me = class as usize;
        if rank as usize >= RANKS || inner.abandoned[me] || inner.draining.contains(&device) { return None; }
        if inner.out.iter().any(|account| account.devices.iter().any(|&(other, reads)| other != device && reads > 0)) { return None; }
        let limits = Self::limits_of(self.base, &inner);
        let (bytes_out, requests) = inner.out.iter().fold((0, 0), |sum, account| (sum.0 + account.bytes, sum.1 + account.requests));
        let reading = |rank: usize| inner.out.iter().any(|account| account.ranks[rank] > 0);
        if requests > 0 {
            let ranks = (0..RANKS).filter(|&rank| reading(rank)).count() + usize::from(!reading(rank as usize));
            if requests >= limits.requests || ranks > limits.ranks || bytes as usize > limits.chunk_bytes
                || bytes_out + bytes as usize > limits.read_bytes { return None; }
        }
        if (0..me).any(|higher| inner.waiting[higher] > 0 || inner.out[higher].busy()) {
            // Only the right of way stands against it: one read gets through after a while.
            // The wait starts anew when that read has come back.
            if inner.out[me].requests > 0 { return None; }
            if now.saturating_duration_since(*inner.held[me].get_or_insert(now)) < TURN_AFTER { return None; }
        }
        inner.held[me] = None;
        let account = &mut inner.out[me];
        account.bytes += bytes as usize;
        account.requests += 1;
        account.ranks[rank as usize] += 1;
        *count(&mut account.devices, device) += 1;
        Some(Credit { budget: Arc::clone(self), class, rank, device, bytes, era: inner.era[me], write: false })
    }

    /// A credit for one write from CUDA device `device` (a page save). It gives the write its
    /// class and stops it for a drained device; the read limits do not apply to it.
    pub fn try_write(self: &Arc<Self>, class: Class, device: i32) -> Option<Credit> {
        let mut inner = self.lock();
        let me = class as usize;
        if inner.abandoned[me] || inner.draining.contains(&device) { return None; }
        if (0..me).any(|higher| inner.waiting[higher] > 0 || inner.out[higher].busy()) { return None; }
        *count(&mut inner.out[me].writes, device) += 1;
        Some(Credit { budget: Arc::clone(self), class, rank: 0, device, bytes: 0, era: inner.era[me], write: true })
    }

    /// No more credits for `device`. True once none is out for it.
    pub fn drain(&self, device: i32) -> bool {
        let mut inner = self.lock();
        if !inner.draining.contains(&device) { inner.draining.push(device); }
        inner.out.iter().all(|account| account.on(device) == 0)
    }
    pub fn resume(&self, device: i32) { self.lock().draining.retain(|&draining| draining != device); }

    /// The class's connections were taken down without proof that its reads ended. Its credits
    /// will never come back, so they stop counting, or they would starve the other classes for
    /// good; the class gets no credit any more in this process.
    pub fn abandon(&self, class: Class) {
        let mut inner = self.lock();
        let me = class as usize;
        let lost = std::mem::take(&mut inner.out[me]);
        inner.era[me] += 1;
        inner.abandoned[me] = true;
        tracing::error!(?class, bytes = lost.bytes, requests = lost.requests,
            "RDMA port budget: reads of this class may still be open after an unproven drain; the class reads no more, the others go on");
    }
    pub fn abandoned(&self, class: Class) -> bool { self.lock().abandoned[class as usize] }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIECE: u32 = 512 << 10;
    fn budget() -> Arc<PortBudget> { PortBudget::new(Limits::IDLE) }

    #[test]
    fn bytes_ranks_and_requests_count_over_all_classes_until_the_credit_returns() {
        let port = budget();
        let pulls: Vec<_> = (0..3).map(|rank| port.try_read(Class::Pull, rank, 0, PIECE).unwrap()).collect();
        assert!(port.try_read(Class::Pull, 3, 0, PIECE).is_none(), "a fourth Spark");
        let more: Vec<_> = (0..5).map(|_| port.try_read(Class::Pull, 0, 0, PIECE).unwrap()).collect();
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none(), "4 MiB are out");
        drop(more);
        let small: Vec<_> = (0..13).map(|_| port.try_read(Class::Pull, 1, 0, 8).unwrap()).collect();
        assert!(port.try_read(Class::Pull, 1, 0, 8).is_none(), "16 requests are out");
        drop((pulls, small));
        assert!(port.try_read(Class::Pull, 3, 0, PIECE).is_some());
        assert!(Arc::ptr_eq(&PortBudget::for_port("test-device", 1), &PortBudget::for_port("test-device", 1)));
        assert!(!Arc::ptr_eq(&PortBudget::for_port("test-device", 1), &PortBudget::for_port("test-device", 2)));
    }

    #[test]
    fn a_miss_waits_only_for_the_pieces_that_are_out() {
        let port = budget();
        let mut pulls: Vec<_> = (0..3).map(|rank| port.try_read(Class::Pull, rank, 0, PIECE).unwrap()).collect();
        // The miss is for a fourth Spark: it cannot start yet, but from now on no new piece does.
        let waiting = port.waiting(Class::Miss);
        assert!(port.try_read(Class::Miss, 3, 0, 4096).is_none());
        pulls.pop();
        assert!(port.try_read(Class::Pull, 2, 0, PIECE).is_none(), "no piece is started past a waiting miss");
        let miss = port.try_read(Class::Miss, 3, 0, 4096).expect("one piece came in: the miss goes");
        drop(waiting);
        assert!(port.try_read(Class::Pull, 2, 0, PIECE).is_none(), "nor while a miss is out");
        assert!(port.try_read(Class::Prefix, 2, 0, PIECE).is_none());
        drop(miss);
        assert!(port.try_read(Class::Pull, 2, 0, PIECE).is_some());
    }

    #[test]
    fn waiting_holds_back_lower_classes_only() {
        let port = budget();
        let prefix = port.waiting(Class::Prefix);
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none());
        // A miss that the prefix work depends on is not held back by it.
        assert!(port.try_read(Class::Miss, 0, 0, PIECE).is_some());
        assert!(port.try_read(Class::Prefix, 0, 0, PIECE).is_some());
        drop(prefix);
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_some());
        let pull = port.waiting(Class::Pull);
        assert!(port.try_read(Class::Prefix, 0, 0, PIECE).is_some() && port.try_read(Class::Miss, 0, 0, PIECE).is_some());
        drop(pull);
    }

    #[test]
    fn one_card_at_a_time_and_a_late_completion_holds_its_card() {
        let port = budget();
        let late = port.try_read(Class::Pull, 0, 1, PIECE).unwrap();
        assert!(port.try_read(Class::Pull, 1, 0, PIECE).is_none(), "card 1 still has a read out");
        assert!(port.try_read(Class::Prefix, 1, 0, PIECE).is_none(), "also for a higher class");
        assert!(port.try_read(Class::Prefix, 1, 1, PIECE).is_some());
        assert!(!port.drain(1), "a read is out for the card");
        assert!(port.try_read(Class::Miss, 1, 1, PIECE).is_none(), "nothing new for a card that is drained");
        drop(late);
        assert!(port.drain(1));
        assert!(port.try_read(Class::Pull, 1, 0, PIECE).is_some(), "the other card is free now");
        port.resume(1);
    }

    #[test]
    fn a_shared_port_narrows_every_engine_and_what_is_out_drains() {
        let (port, pressure) = (budget(), Arc::new(SharedPortPressure::new(SharedPortState::Dedicated)));
        port.watch(Arc::clone(&pressure));
        let out: Vec<_> = (0..3).map(|rank| port.try_read(Class::Prefix, rank, 0, PIECE).unwrap()).collect();
        pressure.set(SharedPortState::SharedActive);
        assert_eq!(port.limits(), Limits { read_bytes: 256 << 10, ranks: 1, requests: 16, chunk_bytes: 128 << 10 });
        // Nothing is cancelled: the three reads stay out, and no class adds to them.
        assert!(port.try_read(Class::Prefix, 0, 0, 128 << 10).is_none() && port.try_read(Class::Miss, 0, 0, 4096).is_none());
        drop(out);
        let first = port.try_read(Class::Pull, 0, 0, 128 << 10).unwrap();
        assert!(port.try_read(Class::Pull, 1, 0, 128 << 10).is_none(), "one Spark");
        let second = port.try_read(Class::Pull, 0, 0, 128 << 10).unwrap();
        assert!(port.try_read(Class::Pull, 0, 0, 4096).is_none(), "256 KiB in all");
        drop((first, second));
        pressure.set(SharedPortState::Congested);
        assert_eq!(port.limits(), Limits { read_bytes: 128 << 10, ranks: 1, requests: 16, chunk_bytes: 128 << 10 });
        pressure.set(SharedPortState::Dedicated);
        assert_eq!(port.limits(), Limits::IDLE);
    }

    #[test]
    fn a_read_above_the_chunk_limit_goes_only_alone() {
        let (port, pressure) = (budget(), Arc::new(SharedPortPressure::new(SharedPortState::SharedActive)));
        port.watch(pressure);
        // Callers split to `chunk_bytes`; a read queued before the limit shrank still gets out, alone.
        let small = port.try_read(Class::Prefix, 0, 0, 4096).unwrap();
        assert!(port.try_read(Class::Prefix, 0, 0, PIECE).is_none());
        drop(small);
        let whole = port.try_read(Class::Prefix, 0, 0, PIECE).unwrap();
        assert!(port.try_read(Class::Prefix, 0, 0, 4096).is_none());
        drop(whole);
    }

    #[test]
    fn steady_misses_leave_a_lower_class_one_read_now_and_then() {
        let (port, start) = (budget(), Instant::now());
        let at = |ms: u64| start + Duration::from_millis(ms);
        let _misses = port.waiting(Class::Miss);
        assert!(port.try_read_at(at(0), Class::Pull, 0, 0, PIECE).is_none());
        assert!(port.try_read_at(at(99), Class::Pull, 0, 0, PIECE).is_none());
        let turn = port.try_read_at(at(100), Class::Pull, 0, 0, PIECE).expect("held back for 100 ms: one piece");
        assert!(port.try_read_at(at(300), Class::Pull, 1, 0, PIECE).is_none(), "one at a time");
        // A miss goes at once beside that piece: it never waits for more than the one.
        assert!(port.try_read_at(at(100), Class::Miss, 1, 0, 4096).is_some());
        drop(turn);
        assert!(port.try_read_at(at(101), Class::Pull, 0, 0, PIECE).is_none(), "the wait starts again");
        assert!(port.try_read_at(at(200), Class::Pull, 0, 0, PIECE).is_none());
        assert!(port.try_read_at(at(201), Class::Pull, 0, 0, PIECE).is_some());
        // The turn does not lift a limit: a drained card stays closed.
        port.drain(0);
        assert!(port.try_read_at(at(900), Class::Pull, 0, 0, PIECE).is_none());
    }

    #[test]
    fn a_page_save_has_a_class_but_takes_nothing_from_the_reads() {
        let port = budget();
        let saves: Vec<_> = (0..40).map(|_| port.try_write(Class::Prefix, 1).unwrap()).collect();
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none(), "pulls wait behind a save");
        assert!(port.try_write(Class::Pull, 0).is_none());
        let reads: Vec<_> = (0..7).map(|_| port.try_read(Class::Prefix, 0, 0, PIECE).expect("the read limits are untouched")).collect();
        assert!(port.try_read(Class::Miss, 1, 0, 4096).is_some(), "and a miss passes it");
        assert!(!port.drain(1), "a save is out for the card");
        assert!(port.try_write(Class::Prefix, 1).is_none());
        drop((saves, reads));
        assert!(port.drain(1) && port.try_read(Class::Pull, 0, 0, PIECE).is_some());
    }

    #[test]
    fn credits_lost_in_an_unproven_drain_end_their_class_and_free_the_others() {
        let port = budget();
        let lost: Vec<_> = (0..3).map(|rank| port.try_read(Class::Pull, rank, 1, PIECE).unwrap()).collect();
        // The engine keeps the holds of an unproven drain for good.
        let lost = std::mem::ManuallyDrop::new(lost);
        assert!(port.try_read(Class::Miss, 3, 0, 4096).is_none(), "until then they count");
        port.abandon(Class::Pull);
        assert!(port.abandoned(Class::Pull) && !port.abandoned(Class::Miss));
        assert!(port.try_read(Class::Pull, 0, 1, PIECE).is_none(), "pulling has ended");
        let misses: Vec<_> = (3..6).map(|rank| port.try_read(Class::Miss, rank, 0, PIECE).expect("misses go on, at the full budget")).collect();
        assert!(port.drain(1), "the lost reads no longer hold their card");
        // If such a credit is dropped after all, it is not counted a second time.
        drop(std::mem::ManuallyDrop::into_inner(lost));
        drop(misses);
        assert!(port.try_read(Class::Prefix, 0, 0, PIECE).is_some());
    }
}
