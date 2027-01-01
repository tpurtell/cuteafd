//! One budget for RDMA reads and writes per coordinator port, shared by every engine in the process (#1518).
//!
//! Each engine paces itself today (`RemoteArenaCopyEngine`), and [`super::pacer`] only watches
//! foreign traffic. This counts read and write bytes, reading Sparks and open requests over all engines
//! until each completion, and gives the right of way by [`Class`].
//!
//! Rules for callers:
//! - Take a [`Credit`] per read or write chain and hand it to `RemoteArenaEngine::submit` as the transfer's
//!   hold: it returns at the completion or after a proven drain.
//! - Split a chain into reads of at most [`Limits::chunk_bytes`] before asking.
//! - On `None` keep the work and ask again later, and keep taking in completions meanwhile.
//! - Hold a [`Waiting`] guard for work that is ready for a card, and drop it when the work is
//!   posted or cancelled. It holds back lower classes, takes the port over from another card,
//!   and its age gives a lower class its turn.
//! - An unproven read drain closes the port until every transfer returns its credit.
//!   The engine permanently quarantines the port after an unproven write drain.
//!
//! Writeback takes at most one piece across all cards, sized under current pressure.
//! Outstanding pull orders block a piece and page saves reduce its available bytes. Page saves
//! themselves take a credit too, so that they have a class and stop for a drained
//! device, but they do not count against the read limits: those were measured for what the
//! port receives, and the engine paces its writes itself. A write announced with
//! [`PortBudget::waiting_write`] that has waited [`TURN_AFTER`] behind higher classes gets
//! through, one at a time; that is apart from the turns of reads.
//!
//! Two cards share a port one at a time. While work of the same class waits for the other
//! card, the card that has the port takes reads of up to [`Limits::read_bytes`] in all and
//! then no more, and the next one goes to the other card once the port is empty. Work of a
//! higher class for the other card ends that window at once.
//!
//! A lower class is not shut out for good. Once its work has waited [`TURN_AFTER`], whatever
//! held it back, its next request claims the port: nobody else gets a new read until that one
//! read is granted, for at most [`TURN_HOLD`]. So a higher class waits for what is out plus
//! that one read, once per [`TURN_AFTER`] at most.
use super::pacer::{SharedPortMonitor, SharedPortPressure, SharedPortState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// How long work waits, since it was announced or its class last got a read, before it gets
/// one read through.
pub const TURN_AFTER: Duration = Duration::from_millis(100);
/// How long such a turn keeps the others from starting reads while it waits for the port.
pub const TURN_HOLD: Duration = Duration::from_millis(2);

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
    /// The largest single read or writeback piece.
    pub chunk_bytes: usize,
}
impl Limits {
    /// The prefix engine's default pacing on an idle port (#835): 4 MiB out, 3 Sparks,
    /// 512 KiB reads. An engine that derives its pacing from the link rates sets its own
    /// ([`PortBudget::set_limits`]).
    pub const IDLE: Self = Self { read_bytes: 4 << 20, ranks: 3, requests: usize::MAX, chunk_bytes: 512 << 10 };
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
struct Account { bytes: usize, requests: usize, ranks: [u32; RANKS], devices: Vec<(i32, u32)>, write_bytes: usize, writes: Vec<(i32, u32)> }
fn count(devices: &mut Vec<(i32, u32)>, device: i32) -> &mut u32 {
    if let Some(at) = devices.iter().position(|entry| entry.0 == device) { return &mut devices[at].1; }
    devices.push((device, 0));
    &mut devices.last_mut().expect("just pushed").1
}
impl Account {
    fn on(&self, device: i32) -> u32 { self.devices.iter().chain(&self.writes).filter(|entry| entry.0 == device).map(|entry| entry.1).sum() }
    fn busy(&self) -> bool { self.requests > 0 || self.writes.iter().any(|entry| entry.1 > 0) }
}
#[derive(Debug, Clone, Copy)]
struct Waiter { id: u64, class: Class, device: i32, since: Instant, write: bool }
#[derive(Debug, Clone, Copy)]
struct Claim { class: Class, device: i32, until: Instant }
struct Inner {
    base: Limits,
    out: [Account; CLASSES],
    waiters: Vec<Waiter>,
    next_waiter: u64,
    /// When each class last got a read, and when a write.
    granted: [Option<Instant>; CLASSES],
    written: [Option<Instant>; CLASSES],
    /// The device that got the last read, and the bytes granted to it since it took the port.
    last: Option<i32>,
    taken: usize,
    claim: Option<Claim>,
    unproven: bool,
    writeback_quarantined: bool,
    /// Devices currently draining. Invariant: every mutation must update
    /// `PortBudget::draining_count` with `Ordering::Release` under `self.lock()`.
    draining: Vec<i32>,
    pressure: Option<Arc<SharedPortPressure>>,
}
impl Inner {
    fn reads(&self) -> usize { self.out.iter().map(|account| account.requests).sum() }
    fn any_outstanding(&self) -> bool { self.out.iter().any(Account::busy) }
    fn closed(&self) -> bool { self.unproven || self.writeback_quarantined }
    /// Waiters for reads that count: a drained device's are passed over.
    fn ready(&self) -> impl Iterator<Item = &Waiter> { self.waiters.iter().filter(|waiter| !waiter.write && !self.draining.contains(&waiter.device)) }
    /// Whether `device` may get the next read of `class`, as far as the other card goes.
    /// `window` is what a card may take while the other one waits with the same class.
    fn device_turn(&self, class: Class, device: i32, window: usize) -> bool {
        let rivals = || self.ready().filter(move |waiter| waiter.class <= class && waiter.device != device);
        if rivals().next().is_none() { return true; }
        let open = |card: i32| Some(card) == self.last && self.taken < window;
        if open(device) && rivals().all(|waiter| waiter.class == class) { return true; }
        if self.reads() > 0 { return false; }
        // The port is empty: the highest class first, then the card whose window is open, then
        // the card that did not have the port, then the oldest.
        let place = |card: i32| if open(card) { 0 } else if Some(card) != self.last { 1 } else { 2 };
        let first = self.ready().filter(|waiter| waiter.class <= class).min_by_key(|waiter| (waiter.class, place(waiter.device), waiter.since));
        first.is_some_and(|waiter| waiter.device == device)
    }
    /// Whether work of `class` for `device` has waited long enough for a turn.
    fn due(&self, now: Instant, class: Class, device: i32) -> bool {
        let me = class as usize;
        self.out[me].requests == 0 && self.ready().any(|waiter| {
            let from = self.granted[me].map_or(waiter.since, |granted| granted.max(waiter.since));
            waiter.class == class && waiter.device == device && now.saturating_duration_since(from) >= TURN_AFTER
        })
    }
    fn drop_claim_without_waiter(&mut self) {
        let kept = self.claim.is_some_and(|claim| self.ready().any(|waiter| waiter.class == claim.class && waiter.device == claim.device));
        if !kept { self.claim = None; }
    }
}

pub struct PortBudget {
    inner: Mutex<Inner>,
    /// Cached `inner.draining.len()`, updated strictly under `inner` lock so
    /// `is_draining()` skips the mutex in the common non-draining case.
    draining_count: AtomicUsize,
    port: Option<(String, u32)>,
    // Attach takes monitor before inner, never the reverse. Only monitor spans sysfs
    // I/O and thread creation. Retry failed counter discovery on the next attach.
    monitor: Mutex<Weak<SharedPortMonitor>>,
}
impl std::fmt::Debug for PortBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("PortBudget").field("limits", &self.limits()).finish() }
}

/// A transfer's share of the budget; given back when dropped.
#[derive(Debug)]
pub struct Credit { budget: Arc<PortBudget>, class: Class, rank: u8, device: i32, bytes: usize, write: bool, pressure: Option<SharedPortState> }
impl Credit {
    /// Granted bytes, including every operation in a write chain.
    pub fn bytes(&self) -> usize { self.bytes }
    /// The pressure that determined this read's limits. Only reads produce read telemetry.
    pub fn read_pressure(&self) -> Option<SharedPortState> { self.pressure }
}
impl Drop for Credit {
    fn drop(&mut self) {
        let mut inner = self.budget.lock();
        let account = &mut inner.out[self.class as usize];
        if self.write {
            account.write_bytes -= self.bytes;
            *count(&mut account.writes, self.device) -= 1;
        } else {
            account.bytes -= self.bytes;
            account.requests -= 1;
            account.ranks[self.rank as usize] -= 1;
            *count(&mut account.devices, self.device) -= 1;
        }
        // A forgotten write credit survives the last read. Only proof for every
        // outstanding transfer can reopen a generic drain. Writeback stays latched.
        if inner.unproven && !inner.any_outstanding() { inner.unproven = false; }
    }
}
/// Announces work of a class that is ready for a card; ends when dropped, posted or cancelled.
#[derive(Debug)]
pub struct Waiting { budget: Arc<PortBudget>, id: u64 }
impl Drop for Waiting {
    fn drop(&mut self) {
        let mut inner = self.budget.lock();
        inner.waiters.retain(|waiter| waiter.id != self.id);
        inner.drop_claim_without_waiter();
    }
}

impl PortBudget {
    pub fn new(base: Limits) -> Arc<Self> { Self::build(base, None) }
    fn build(base: Limits, port: Option<(String, u32)>) -> Arc<Self> {
        Arc::new(Self { port, monitor: Mutex::default(), draining_count: AtomicUsize::new(0), inner: Mutex::new(Inner { base, out: Default::default(), waiters: Vec::new(), next_waiter: 0, granted: [None; CLASSES],
            written: [None; CLASSES], last: None, taken: 0, claim: None, unproven: false, writeback_quarantined: false, draining: Vec::new(), pressure: None }) })
    }
    /// The port's limits on an idle port, for all engines together: what the prefix engine
    /// derived from the link rates. What is out stays out; only new reads and writeback pieces see the change.
    pub fn set_limits(&self, base: Limits) { self.lock().base = base; }
    /// The process's budget for one RDMA device and port, with the idle limits.
    pub fn for_port(device: &str, port: u32) -> Arc<Self> {
        static PORTS: OnceLock<Mutex<Vec<(String, u32, Arc<PortBudget>)>>> = OnceLock::new();
        let mut ports = PORTS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = ports.iter().find(|entry| entry.0 == device && entry.1 == port) { return Arc::clone(&found.2); }
        let budget = Self::build(Limits::IDLE, Some((device.into(), port)));
        ports.push((device.into(), port, Arc::clone(&budget)));
        budget
    }
    /// The RDMA device and port this budget is for; `None` for one made with `new`.
    pub fn port(&self) -> Option<(&str, u32)> { self.port.as_ref().map(|port| (port.0.as_str(), port.1)) }
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> { self.inner.lock().unwrap_or_else(|e| e.into_inner()) }

    /// The port monitor whose state narrows the limits for every engine.
    pub fn watch(&self, pressure: Arc<SharedPortPressure>) { self.lock().pressure = Some(pressure); }

    /// Join the off-path monitor for this port, starting it on first attach. Only callers
    /// retain it, so the last detach stops the worker even though the budget is process-wide.
    pub fn monitor(&self) -> Option<Arc<SharedPortMonitor>> {
        self.monitor_with(|device, port| SharedPortMonitor::start_sysfs(device, port, Default::default()))
    }
    fn monitor_with(&self, start: impl FnOnce(&str, u32) -> Option<SharedPortMonitor>) -> Option<Arc<SharedPortMonitor>> {
        let (device, port) = self.port()?;
        let mut current = self.monitor.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(live) = current.upgrade() { return Some(live); }
        let monitor = Arc::new(start(device, port)?);
        self.watch(monitor.pressure());
        *current = Arc::downgrade(&monitor);
        Some(monitor)
    }

    /// The limits in force now. A limit that shrank only stops new reads and writeback pieces: what is out completes.
    pub fn limits(&self) -> Limits { Self::limits_of(&self.lock()) }
    fn limits_of(inner: &Inner) -> Limits {
        inner.base.under(Self::pressure(inner))
    }
    fn pressure(inner: &Inner) -> SharedPortState {
        inner.pressure.as_ref().map_or(SharedPortState::Dedicated, |pressure| pressure.state())
    }

    /// Work of `class` is ready for `device`. While the guard lives, no lower class gets a
    /// credit, a lower class gets no new one for another device, and this class gets there
    /// only what is left of that device's window.
    pub fn waiting(self: &Arc<Self>, class: Class, device: i32) -> Waiting { self.waiting_at(Instant::now(), class, device) }
    fn waiting_at(self: &Arc<Self>, since: Instant, class: Class, device: i32) -> Waiting { self.announce(since, class, device, false) }
    /// A write of `class` from `device` is ready. It holds back lower-priority writeback
    /// pieces and its age gives the write its turn behind higher classes.
    pub fn waiting_write(self: &Arc<Self>, class: Class, device: i32) -> Waiting { self.announce(Instant::now(), class, device, true) }
    fn announce(self: &Arc<Self>, since: Instant, class: Class, device: i32, write: bool) -> Waiting {
        let mut inner = self.lock();
        inner.next_waiter += 1;
        let id = inner.next_waiter;
        inner.waiters.push(Waiter { id, class, device, since, write });
        Waiting { budget: Arc::clone(self), id }
    }

    /// A credit for one read of `bytes` from Spark `rank` into CUDA device `device`. `None` if a
    /// limit would be passed, a higher class is waiting or has work out, another device has
    /// reads out or is next, `device` is being drained, another's turn holds the port, or the
    /// port is closed after an unproven drain. An already queued read larger than the limits
    /// can go alone. Pulls must respect the chunk limit even then (use [`Self::try_read_chunk`]).
    pub fn try_read(self: &Arc<Self>, class: Class, rank: u8, device: i32, bytes: u32) -> Option<Credit> {
        self.try_read_at(Instant::now(), class, rank, device, bytes)
    }
    fn try_read_at(self: &Arc<Self>, now: Instant, class: Class, rank: u8, device: i32, bytes: u32) -> Option<Credit> {
        self.grant(now, class, rank, device, bytes, false)
    }
    /// Size and charge one read of a splittable range under the same snapshot of pressure.
    /// Even on an empty port this never uses the oversized-read exception. Submit exactly
    /// [`Credit::bytes`] and come back for the remainder after the completion.
    pub fn try_read_chunk(self: &Arc<Self>, class: Class, rank: u8, device: i32, remaining: u32) -> Option<Credit> {
        self.grant(Instant::now(), class, rank, device, remaining, true)
    }
    fn grant(self: &Arc<Self>, now: Instant, class: Class, rank: u8, device: i32, bytes: u32, split: bool) -> Option<Credit> {
        let mut inner = self.lock();
        let me = class as usize;
        if rank as usize >= RANKS || inner.closed() || inner.draining.contains(&device) { return None; }
        let pressure = Self::pressure(&inner);
        let limits = inner.base.under(pressure);
        let bytes = if split {
            let size = (bytes as usize).min(limits.chunk_bytes).min(limits.read_bytes);
            if size == 0 { return None; }
            size as u32
        } else {
            if class == Class::Pull && bytes as usize > limits.chunk_bytes {
                // A retry loop must not flood the log or hold the credit lock during logging.
                drop(inner);
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(bytes, chunk = limits.chunk_bytes, rank, device, "unsplit pull exceeds port limit, use try_read_chunk");
                }
                return None;
            }
            bytes
        };
        if let Some(claim) = inner.claim.filter(|claim| now >= claim.until) {
            // The turn was not taken in time: the others go on, and it waits anew.
            inner.granted[claim.class as usize] = Some(now);
            inner.claim = None;
        }
        if inner.claim.is_none() && inner.due(now, class, device) { inner.claim = Some(Claim { class, device, until: now + TURN_HOLD }); }
        let mine = match inner.claim {
            Some(claim) if (claim.class, claim.device) != (class, device) => return None,
            claim => claim.is_some(),
        };
        if inner.out.iter().any(|account| account.devices.iter().any(|&(other, reads)| other != device && reads > 0)) { return None; }
        let (bytes_out, requests) = (inner.out.iter().map(|account| account.bytes).sum::<usize>(), inner.reads());
        let reading = |rank: usize| inner.out.iter().any(|account| account.ranks[rank] > 0);
        if requests > 0 {
            let ranks = (0..RANKS).filter(|&rank| reading(rank)).count() + usize::from(!reading(rank as usize));
            if requests >= limits.requests || ranks > limits.ranks || bytes as usize > limits.chunk_bytes
                || bytes_out + bytes as usize > limits.read_bytes { return None; }
        }
        // A turn passes the right of way of classes and cards, never a limit.
        if !mine {
            if !inner.device_turn(class, device, limits.read_bytes) { return None; }
            if inner.ready().any(|waiter| waiter.class < class) || inner.out[..me].iter().any(Account::busy) { return None; }
        }
        inner.claim = None;
        inner.granted[me] = Some(now);
        if inner.last != Some(device) { inner.taken = 0; }
        inner.taken += bytes as usize;
        inner.last = Some(device);
        let account = &mut inner.out[me];
        account.bytes += bytes as usize;
        account.requests += 1;
        account.ranks[rank as usize] += 1;
        *count(&mut account.devices, device) += 1;
        Some(Credit { budget: Arc::clone(self), class, rank, device, bytes: bytes as usize, write: false, pressure: Some(pressure) })
    }

    /// Charge a complete page-save chain or an indivisible forward pull order.
    /// Both retain their existing engine pacing and may run concurrently across cards.
    pub fn try_write(self: &Arc<Self>, class: Class, device: i32, bytes: usize) -> Option<Credit> {
        self.try_write_at(Instant::now(), class, device, bytes, false)
    }
    /// Charge one splittable writeback piece. Submit exactly [`Credit::bytes`] under
    /// this hold, then ask again for the remainder with the engine's current cap.
    pub fn try_pull_write_chunk(self: &Arc<Self>, device: i32, remaining: usize, engine_cap: Option<usize>) -> Option<Credit> {
        let bytes = remaining.min(engine_cap.unwrap_or(usize::MAX)).min(u32::MAX as usize);
        self.try_write_at(Instant::now(), Class::Pull, device, bytes, true)
    }
    fn try_write_at(self: &Arc<Self>, now: Instant, class: Class, device: i32, mut bytes: usize, writeback: bool) -> Option<Credit> {
        let mut inner = self.lock();
        let me = class as usize;
        if bytes == 0 || inner.closed() || inner.draining.contains(&device) { return None; }
        if writeback {
            debug_assert_eq!(class, Class::Pull);
            // Orders can overlap each other. A data piece waits for all orders
            // and any previous piece, even on an aged turn.
            if inner.out[me].write_bytes != 0 { return None; }
            let limits = Self::limits_of(&inner);
            let available = inner.out[..me].iter().fold(limits.read_bytes, |left, account| left.saturating_sub(account.write_bytes));
            let piece = bytes.min(limits.chunk_bytes).min(available);
            if piece == 0 { return None; }
            bytes = piece;
        }
        let waiting = inner.waiters.iter().any(|waiter| waiter.class < class
            && (!waiter.write || writeback) && !inner.draining.contains(&waiter.device));
        if waiting || inner.out[..me].iter().any(Account::busy) {
            let from = |waiter: &Waiter| inner.written[me].map_or(waiter.since, |written| written.max(waiter.since));
            let due = inner.out[me].writes.iter().all(|entry| entry.1 == 0) && inner.waiters.iter().any(|waiter| {
                waiter.write && waiter.class == class && waiter.device == device && now.saturating_duration_since(from(waiter)) >= TURN_AFTER
            });
            if !due { return None; }
        }
        inner.out[me].write_bytes = inner.out[me].write_bytes.checked_add(bytes)?;
        inner.written[me] = Some(now);
        *count(&mut inner.out[me].writes, device) += 1;
        Some(Credit { budget: Arc::clone(self), class, rank: 0, device, bytes, write: true, pressure: None })
    }

    /// No more credits for `device`, and its waiters and turn no longer count. True once no
    /// credit is out for it.
    pub fn drain(&self, device: i32) -> bool {
        let mut inner = self.lock();
        if !inner.draining.contains(&device) {
            inner.draining.push(device);
            self.draining_count.store(inner.draining.len(), Ordering::Release);
        }
        inner.drop_claim_without_waiter();
        inner.out.iter().all(|account| account.on(device) == 0)
    }
    /// Fast-path draining check. The relaxed visibility window before `drain()`'s
    /// `Ordering::Release` store is self-correcting for pull card selection (bounded by
    /// `REFUSAL_STICKY_NS`).
    pub fn is_draining(&self, device: i32) -> bool {
        if self.draining_count.load(Ordering::Acquire) == 0 { return false; }
        self.lock().draining.contains(&device)
    }
    pub fn resume(&self, device: i32) {
        let mut inner = self.lock();
        let before = inner.draining.len();
        inner.draining.retain(|&draining| draining != device);
        if inner.draining.len() != before {
            self.draining_count.store(inner.draining.len(), Ordering::Release);
        }
    }

    /// A failed drain with live transfers closes both directions until every
    /// credit returns. An unproven transfer retains its credit for process life.
    pub fn unproven(&self) {
        let mut inner = self.lock();
        if inner.any_outstanding() && !std::mem::replace(&mut inner.unproven, true) {
            tracing::error!(reads = inner.reads(),
                "RDMA port closed after an unproven drain with outstanding transfers");
        }
    }
    /// No proof that the NIC stopped reading a write source. Neither a
    /// credit drop nor a later idle read window can establish that proof.
    /// Permanently stop new grants in both directions on this process's port.
    pub(super) fn quarantine_writeback(&self) {
        let already_closed = std::mem::replace(&mut self.lock().writeback_quarantined, true);
        if !already_closed {
            tracing::error!(port = ?self.port(), "write DMA quiescence unproven, RDMA port quarantined until process exit");
        }
    }
    /// Neither reads nor writes may start while closed.
    pub fn closed(&self) -> bool { self.lock().closed() }
    /// What is out and who waits, for a log line.
    pub fn state(&self) -> String {
        let inner = self.lock();
        let out = |class: Class| {
            let account = &inner.out[class as usize];
            format!("{} reads of {} bytes and {} writes of {} bytes", account.requests, account.bytes, account.writes.iter().map(|entry| entry.1).sum::<u32>(), account.write_bytes)
        };
        format!("out: miss {}, prefix {}, pull {}; waiting (class, card, write): {:?}; last card {:?}; turn {:?}; draining {:?}; closed {}; shared {:?}; {:?}",
            out(Class::Miss), out(Class::Prefix), out(Class::Pull), inner.waiters.iter().map(|waiter| (waiter.class, waiter.device, waiter.write)).collect::<Vec<_>>(),
            inner.last, inner.claim.map(|claim| (claim.class, claim.device)), inner.draining, inner.closed(),
            inner.pressure.as_ref().map(|pressure| pressure.state()), Self::limits_of(&inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIECE: u32 = 512 << 10;
    fn budget() -> Arc<PortBudget> { PortBudget::new(Limits::IDLE) }

    #[test]
    fn bytes_ranks_and_requests_count_over_all_classes_until_the_credit_returns() {
        let port = PortBudget::new(Limits { requests: 16, ..Limits::IDLE });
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
        let waiting = port.waiting(Class::Miss, 0);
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
        let prefix = port.waiting(Class::Prefix, 0);
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none());
        // A miss that the prefix work depends on is not held back by it.
        assert!(port.try_read(Class::Miss, 0, 0, PIECE).is_some());
        assert!(port.try_read(Class::Prefix, 0, 0, PIECE).is_some());
        drop(prefix);
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_some());
        let pull = port.waiting(Class::Pull, 0);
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
    fn read_credits_keep_the_pressure_at_grant_and_write_credits_have_none() {
        let (port, pressure) = (budget(), Arc::new(SharedPortPressure::new(SharedPortState::Dedicated)));
        port.watch(Arc::clone(&pressure));
        for state in [SharedPortState::Dedicated, SharedPortState::SharedActive, SharedPortState::Congested] {
            pressure.set(state);
            let read = port.try_read_chunk(Class::Pull, 0, 0, PIECE).unwrap();
            pressure.set(SharedPortState::Dedicated);
            assert_eq!(read.read_pressure(), Some(state));
            assert_eq!(port.try_write(Class::Pull, 0, 4096).unwrap().read_pressure(), None);
        }
    }

    #[test]
    fn a_port_shares_one_monitor_until_the_last_detach() {
        let port = PortBudget::for_port("monitor-test", 1);
        let first = port.monitor_with(|device, number| {
            assert_eq!((device, number), ("monitor-test", 1));
            SharedPortMonitor::spawn_with_reader(device.into(), number, Default::default(), || None)
        }).unwrap();
        let second = PortBudget::for_port("monitor-test", 1).monitor_with(|_, _| panic!("duplicate monitor")).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        drop(first);
        let pressure = second.pressure();
        pressure.set(SharedPortState::SharedActive);
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none(), "no unsplit bypass");
        let read = port.try_read_chunk(Class::Pull, 0, 0, PIECE).unwrap();
        assert_eq!(read.bytes(), 128 << 10, "even the first read on the empty port is split");
        assert!(port.try_read_chunk(Class::Pull, 1, 0, PIECE).is_none(), "one Spark");
        pressure.set(SharedPortState::Congested);
        assert!(port.try_read_chunk(Class::Pull, 0, 0, PIECE).is_none(), "one chunk");
        drop(read);
        assert_eq!(port.try_read_chunk(Class::Pull, 0, 0, 123).unwrap().bytes(), 123);
        drop(second);
        assert!(port.monitor_with(|_, _| None).is_none(), "no monitor kept by the registry");
        assert_eq!(port.try_read_chunk(Class::Pull, 0, 0, PIECE).unwrap().bytes(), PIECE as usize, "no stale pressure");
    }

    #[test]
    fn a_shared_port_narrows_every_engine_and_what_is_out_drains() {
        let (port, pressure) = (budget(), Arc::new(SharedPortPressure::new(SharedPortState::Dedicated)));
        port.watch(Arc::clone(&pressure));
        let out: Vec<_> = (0..3).map(|rank| port.try_read(Class::Prefix, rank, 0, PIECE).unwrap()).collect();
        pressure.set(SharedPortState::SharedActive);
        assert_eq!(port.limits(), Limits { read_bytes: 256 << 10, ranks: 1, requests: usize::MAX, chunk_bytes: 128 << 10 });
        // Nothing is cancelled: the three reads stay out, and no class adds to them.
        assert!(port.try_read(Class::Prefix, 0, 0, 128 << 10).is_none() && port.try_read(Class::Miss, 0, 0, 4096).is_none());
        drop(out);
        let first = port.try_read(Class::Pull, 0, 0, 128 << 10).unwrap();
        assert!(port.try_read(Class::Pull, 1, 0, 128 << 10).is_none(), "one Spark");
        let second = port.try_read(Class::Pull, 0, 0, 128 << 10).unwrap();
        assert!(port.try_read(Class::Pull, 0, 0, 4096).is_none(), "256 KiB in all");
        drop((first, second));
        pressure.set(SharedPortState::Congested);
        assert_eq!(port.limits(), Limits { read_bytes: 128 << 10, ranks: 1, requests: usize::MAX, chunk_bytes: 128 << 10 });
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
        let _misses = port.waiting(Class::Miss, 0);
        let _pulls = port.waiting_at(at(0), Class::Pull, 0);
        assert!(port.try_read_at(at(0), Class::Pull, 0, 0, PIECE).is_none());
        assert!(port.try_read_at(at(99), Class::Pull, 0, 0, PIECE).is_none());
        let turn = port.try_read_at(at(100), Class::Pull, 0, 0, PIECE).expect("held back for 100 ms: one piece");
        assert!(port.try_read_at(at(300), Class::Pull, 1, 0, PIECE).is_none(), "one at a time");
        // A miss goes at once beside that piece: it never waits for more than the one.
        assert!(port.try_read_at(at(100), Class::Miss, 1, 0, 4096).is_some());
        drop(turn);
        assert!(port.try_read_at(at(101), Class::Pull, 0, 0, PIECE).is_none(), "the wait starts again at the grant");
        assert!(port.try_read_at(at(199), Class::Pull, 0, 0, PIECE).is_none());
        assert!(port.try_read_at(at(200), Class::Pull, 0, 0, PIECE).is_some());
        // The turn does not lift a limit: a drained card stays closed.
        port.drain(0);
        assert!(port.try_read_at(at(900), Class::Pull, 0, 0, PIECE).is_none());
    }

    #[test]
    fn a_page_save_has_a_class_but_takes_nothing_from_the_reads() {
        let port = budget();
        let saves: Vec<_> = (0..40).map(|_| port.try_write(Class::Prefix, 1, 4096).unwrap()).collect();
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_none(), "pulls wait behind a save");
        assert!(port.try_write(Class::Pull, 0, 4096).is_none());
        let reads: Vec<_> = (0..7).map(|_| port.try_read(Class::Prefix, 0, 0, PIECE).expect("the read limits are untouched")).collect();
        assert!(port.try_read(Class::Miss, 1, 0, 4096).is_some(), "and a miss passes it");
        assert!(!port.drain(1), "a save is out for the card");
        assert!(port.try_write(Class::Prefix, 1, 4096).is_none());
        drop((saves, reads));
        assert!(port.drain(1) && port.try_read(Class::Pull, 0, 0, PIECE).is_some());
    }

    #[test]
    fn two_busy_cards_take_the_port_a_window_at_a_time() {
        let port = budget();
        let (_zero, _one) = (port.waiting(Class::Pull, 0), port.waiting(Class::Pull, 1));
        let (mut turns, mut total, mut most) = (Vec::new(), [0; 2], 0);
        for turn in 0..6 {
            // The card with the port reads from three Sparks, and refills as the reads come in.
            let (card, mut reads) = (turn % 2, 0);
            loop {
                let batch: Vec<_> = (0..3).filter_map(|rank| port.try_read(Class::Pull, rank, card, PIECE)).collect();
                if batch.is_empty() { break; }
                assert!(port.try_read(Class::Pull, 0, 1 - card, PIECE).is_none(), "one card at a time");
                reads += batch.len();
                most = most.max(batch.len());
            }
            turns.push(reads);
            total[card as usize] += reads;
        }
        assert_eq!((turns, total, most), (vec![8; 6], [24, 24], 3), "4 MiB a turn, three Sparks at once, both cards alike");
        // Work of a higher class for the other card ends a window at once.
        let piece = port.try_read(Class::Prefix, 0, 0, PIECE).unwrap();
        let miss = port.waiting(Class::Miss, 1);
        assert!(port.try_read(Class::Prefix, 1, 0, PIECE).is_none() && port.try_read(Class::Miss, 0, 1, 4096).is_none());
        drop(piece);
        assert!(port.try_read(Class::Miss, 0, 1, 4096).is_some());
        drop(miss);
        // A card with nothing ready gives the port up before its window is used.
        let one = port.try_read(Class::Pull, 0, 1, PIECE).unwrap();
        drop((one, _one));
        assert!(port.try_read(Class::Pull, 0, 0, PIECE).is_some());
    }

    #[test]
    fn the_turn_of_a_lower_class_reaches_the_other_card() {
        let (port, start) = (budget(), Instant::now());
        let at = |ms: u64| start + Duration::from_millis(ms);
        // Misses on card 0 without a break: one is always out and the next is ready.
        let _misses = port.waiting(Class::Miss, 0);
        let _pull = port.waiting_at(at(0), Class::Pull, 1);
        let mut out = port.try_read_at(at(0), Class::Miss, 0, 0, 4096).unwrap();
        for ms in 0..100 {
            assert!(port.try_read_at(at(ms), Class::Pull, 0, 1, PIECE).is_none());
            let next = port.try_read_at(at(ms), Class::Miss, 1, 0, 4096).expect("misses go on for 100 ms");
            out = next;
        }
        // The turn is due: card 0 gets nothing new, its last read comes in, one piece goes to card 1.
        assert!(port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).is_none(), "card 0 still has a read out");
        assert!(port.try_read_at(at(100), Class::Miss, 0, 0, 4096).is_none(), "held for the one piece");
        drop(out);
        let piece = port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).expect("one piece for card 1");
        assert!(port.try_read_at(at(100), Class::Pull, 1, 1, PIECE).is_none(), "only one");
        drop(piece);
        assert!(port.try_read_at(at(100), Class::Miss, 0, 0, 4096).is_some(), "the miss waited for one piece, no longer");
    }

    #[test]
    fn constant_misses_on_one_card_let_a_miss_and_then_a_pull_reach_the_other() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let port = PortBudget::new(Limits { read_bytes: 8192, ..Limits::IDLE });
        let _steady = port.waiting(Class::Miss, 0);
        let first = port.try_read_at(at(0), Class::Miss, 0, 0, 4096).unwrap();
        let pull = port.waiting_at(at(0), Class::Pull, 1);
        let out = port.try_read_at(at(1), Class::Miss, 1, 0, 4096).expect("a waiting pull does not stop misses");
        drop(first);
        // A miss for card 1, and card 0 has had its window: no refill, and card 1 the next read.
        let miss = port.waiting_at(at(2), Class::Miss, 1);
        assert!(port.try_read_at(at(2), Class::Miss, 0, 0, 4096).is_none());
        assert!(port.try_read_at(at(2), Class::Miss, 0, 1, 4096).is_none(), "card 0 still has a read out");
        drop(out);
        assert!(port.try_read_at(at(2), Class::Miss, 0, 0, 4096).is_none(), "the empty port is card 1's, though card 0 waited longer");
        let other = port.try_read_at(at(2), Class::Miss, 0, 1, 4096).expect("card 1's miss");
        drop(miss);
        // Card 0 waits on, so the port goes back after card 1's window, and the pull's turn comes after 100 ms.
        let second = port.try_read_at(at(2), Class::Miss, 1, 1, 4096).expect("card 1's window");
        drop(other);
        assert!(port.try_read_at(at(2), Class::Miss, 0, 1, 4096).is_none());
        drop(second);
        let out = port.try_read_at(at(3), Class::Miss, 0, 0, 4096).unwrap();
        assert!(port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).is_none(), "turn claimed, card 0 has a read out");
        drop(out);
        assert!(port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).is_some());
        drop(pull);
    }

    #[test]
    fn a_cancelled_waiter_gives_up_its_place_and_its_turn() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let port = PortBudget::new(Limits { read_bytes: 3 * 4096, ..Limits::IDLE });
        let out = port.try_read_at(at(0), Class::Miss, 0, 0, 4096).unwrap();
        // Card 0 has had its window, so a waiter for card 1 stops its refill.
        drop((port.try_read_at(at(0), Class::Miss, 1, 0, 4096).unwrap(), port.try_read_at(at(0), Class::Miss, 2, 0, 4096).unwrap()));
        let other = port.waiting_at(at(0), Class::Miss, 1);
        assert!(port.try_read_at(at(0), Class::Miss, 1, 0, 4096).is_none());
        drop(other);
        let more = port.try_read_at(at(0), Class::Miss, 1, 0, 4096).expect("card 0 goes on");
        // A claimed turn ends with its waiter, and with a drain of its card.
        let pull = port.waiting_at(at(0), Class::Pull, 1);
        assert!(port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).is_none());
        assert!(port.try_read_at(at(100), Class::Miss, 2, 0, 4096).is_none(), "held by the turn");
        drop(pull);
        let third = port.try_read_at(at(100), Class::Miss, 2, 0, 4096).expect("the turn was cancelled");
        let _pull = port.waiting_at(at(0), Class::Pull, 1);
        assert!(port.try_read_at(at(100), Class::Pull, 0, 1, PIECE).is_none());
        assert!(port.drain(1));
        drop(third);
        assert!(port.try_read_at(at(100), Class::Miss, 2, 0, 4096).is_some(), "a drained card holds nothing");
        // Nor does a drained card's waiter keep the other card from refilling.
        let _miss = port.waiting_at(at(100), Class::Miss, 1);
        assert!(port.try_read_at(at(100), Class::Miss, 2, 0, 4096).is_some());
        drop((out, more));
    }

    #[test]
    fn a_turn_comes_under_full_limits_too_and_is_given_up_after_its_hold() {
        let (port, start) = (budget(), Instant::now());
        let at = |ms: u64| start + Duration::from_millis(ms);
        let _restore = port.waiting(Class::Prefix, 0);
        let mut out: Vec<_> = (0..8).map(|_| port.try_read_at(at(0), Class::Prefix, 0, 0, PIECE).unwrap()).collect();
        let _pull = port.waiting_at(at(0), Class::Pull, 0);
        // The restore refills at once whenever a read comes in: 4 MiB are always out.
        out.pop();
        out.push(port.try_read_at(at(50), Class::Prefix, 0, 0, PIECE).unwrap());
        assert!(port.try_read_at(at(100), Class::Pull, 1, 0, PIECE).is_none(), "the limit stands, but the turn is claimed");
        out.pop();
        assert!(port.try_read_at(at(100), Class::Prefix, 0, 0, PIECE).is_none(), "no refill past the turn");
        let piece = port.try_read_at(at(100), Class::Pull, 1, 0, PIECE).expect("the pull's piece");
        assert!(port.try_read_at(at(100), Class::Prefix, 0, 0, PIECE).is_none(), "now the piece is out, and 4 MiB with it");
        drop(piece);
        out.push(port.try_read_at(at(100), Class::Prefix, 0, 0, PIECE).unwrap());
        // A claimed turn that is not taken within 2 ms lets the others go on.
        assert!(port.try_read_at(at(200), Class::Pull, 1, 0, PIECE).is_none());
        out.pop();
        assert!(port.try_read_at(at(201), Class::Prefix, 0, 0, PIECE).is_none());
        out.push(port.try_read_at(at(202), Class::Prefix, 0, 0, PIECE).expect("the hold is over"));
        assert!(port.try_read_at(at(301), Class::Pull, 1, 0, PIECE).is_none(), "100 ms from when it was given up");
        out.pop();
        assert!(port.try_read_at(at(302), Class::Pull, 1, 0, PIECE).is_some());
    }

    #[test]
    fn shrinking_limits_drain_before_the_other_card_gets_the_port() {
        let (port, pressure) = (budget(), Arc::new(SharedPortPressure::new(SharedPortState::Dedicated)));
        port.watch(Arc::clone(&pressure));
        let mut out: Vec<_> = (0..3).map(|rank| port.try_read(Class::Prefix, rank, 0, PIECE).unwrap()).collect();
        pressure.set(SharedPortState::SharedActive);
        let _other = port.waiting(Class::Prefix, 1);
        out.pop();
        assert!(port.try_read(Class::Prefix, 0, 1, 128 << 10).is_none() && port.try_read(Class::Prefix, 0, 0, 128 << 10).is_none());
        out.clear();
        let first = port.try_read(Class::Prefix, 0, 1, 128 << 10).expect("card 1, at the narrow limits");
        assert!(port.try_read(Class::Prefix, 1, 1, 128 << 10).is_none(), "one Spark");
        drop(first);
    }

    #[test]
    fn a_waiting_save_gets_through_constant_misses_apart_from_the_read_turns() {
        let (port, start) = (budget(), Instant::now());
        let at = |ms: u64| start + Duration::from_millis(ms);
        // A save that is only announced holds back no read.
        let save = port.announce(at(0), Class::Prefix, 0, true);
        assert!(port.try_read_at(at(0), Class::Pull, 0, 0, PIECE).is_some());
        let _misses = port.waiting(Class::Miss, 0);
        let _miss = port.try_read_at(at(0), Class::Miss, 0, 0, 4096).unwrap();
        let _pull = port.waiting_at(at(0), Class::Pull, 0);
        assert!(port.try_write_at(at(0), Class::Prefix, 0, 4096, false).is_none() && port.try_write_at(at(99), Class::Prefix, 0, 4096, false).is_none());
        assert!(port.try_write_at(at(100), Class::Prefix, 1, 4096, false).is_none(), "the save waits for card 0");
        let first = port.try_write_at(at(100), Class::Prefix, 0, 4096, false).expect("waited 100 ms: one save, with a miss still out");
        assert!(port.try_write_at(at(300), Class::Prefix, 0, 4096, false).is_none(), "one at a time");
        // The pull's read turn is its own: the save did not use it up, nor the other way round.
        let piece = port.try_read_at(at(100), Class::Pull, 1, 0, PIECE).expect("the read turn");
        drop((first, piece));
        assert!(port.try_write_at(at(199), Class::Prefix, 0, 4096, false).is_none());
        assert!(port.try_write_at(at(200), Class::Prefix, 0, 4096, false).is_some());
        // Without an announced save nothing ages.
        drop(save);
        assert!(port.try_write_at(at(900), Class::Prefix, 0, 4096, false).is_none());
    }

    #[test]
    fn forward_orders_overlap_across_cards_and_block_writeback_until_both_return() {
        let port = budget();
        let first = port.try_write(Class::Pull, 0, 24).unwrap();
        let second = port.try_write(Class::Pull, 1, 8).unwrap();
        assert_eq!(port.lock().out[Class::Pull as usize].write_bytes, 32);
        assert!(port.try_pull_write_chunk(0, 4096, None).is_none());
        drop(first);
        assert_eq!(port.lock().out[Class::Pull as usize].write_bytes, 8);
        assert!(port.try_pull_write_chunk(0, 4096, None).is_none());
        drop(second);
        let piece = port.try_pull_write_chunk(0, 4096, None).unwrap();
        assert_eq!(piece.bytes(), 4096);
        drop(piece);
        assert_eq!(port.lock().out[Class::Pull as usize].write_bytes, 0);
    }

    #[test]
    fn writeback_pieces_share_one_port_across_cards_and_resample_pressure() {
        let first = PortBudget::for_port("write-piece-test", 1);
        let second = PortBudget::for_port("write-piece-test", 1);
        let pressure = Arc::new(SharedPortPressure::new(SharedPortState::Dedicated));
        first.watch(Arc::clone(&pressure));
        let out = first.try_pull_write_chunk(0, 1 << 20, None).unwrap();
        assert_eq!(out.bytes(), 512 << 10);
        pressure.set(SharedPortState::SharedActive);
        assert!(second.try_pull_write_chunk(1, 4096, None).is_none());
        assert!(first.try_write(Class::Pull, 0, 8).is_some(), "data does not serialize forward orders");
        assert!(!second.drain(0));
        drop(out);
        assert!(second.drain(0));
        assert!(first.try_pull_write_chunk(0, 4096, None).is_none());
        assert_eq!(second.try_pull_write_chunk(1, 1 << 20, None).unwrap().bytes(), 128 << 10);
        first.resume(0);
        pressure.set(SharedPortState::Congested);
        assert_eq!(second.try_pull_write_chunk(1, 129 << 10, None).unwrap().bytes(), 128 << 10);
        assert_eq!(first.try_pull_write_chunk(0, 1 << 20, None).unwrap().bytes(), 128 << 10);
        pressure.set(SharedPortState::Dedicated);
        assert_eq!(first.try_pull_write_chunk(0, 1 << 20, Some(256 << 10)).unwrap().bytes(), 256 << 10);
        assert_eq!(second.try_pull_write_chunk(1, 17, None).unwrap().bytes(), 17);
        assert!(second.try_pull_write_chunk(1, 0, None).is_none());
        assert!(second.try_pull_write_chunk(1, 4096, Some(0)).is_none());
    }

    #[test]
    fn aged_pull_write_cannot_exceed_bytes_left_by_prefix_chains() {
        let port = budget();
        port.watch(Arc::new(SharedPortPressure::new(SharedPortState::Congested)));
        let now = Instant::now();
        let _pull = port.announce(now, Class::Pull, 1, true);
        let save = port.waiting_write(Class::Prefix, 0);
        assert!(port.try_write_at(now, Class::Pull, 1, 8, true).is_none());
        drop(save);
        let first = port.try_write(Class::Prefix, 0, 96 << 10).unwrap();
        let second = port.try_write(Class::Prefix, 1, 64 << 10).unwrap();
        let due = now + TURN_AFTER;
        assert!(port.try_write_at(due, Class::Pull, 1, 8, true).is_none());
        drop(second);
        let piece = port.try_write_at(due, Class::Pull, 1, 64 << 10, true).unwrap();
        assert_eq!(piece.bytes(), 32 << 10);
        assert!(port.try_write(Class::Prefix, 0, 1 << 20).is_some(), "saves retain engine pacing");
        drop((first, piece));
        assert_eq!(port.try_pull_write_chunk(0, 1 << 20, None).unwrap().bytes(), 128 << 10);
    }

    #[test]
    fn generic_drain_waits_for_concurrent_writes_even_when_reads_finish() {
        for concurrent_read in [false, true] {
            let port = budget();
            let lost = port.try_write(Class::Pull, 0, 4096).unwrap();
            let read = concurrent_read.then(|| port.try_read(Class::Miss, 0, 0, 64).unwrap());
            port.unproven();
            drop(read);
            assert!(port.closed());
            assert!(port.try_read(Class::Miss, 0, 0, 64).is_none());
            assert!(port.try_write(Class::Miss, 0, 4096).is_none());
            drop(lost);
            assert!(!port.closed());
        }
    }

    #[test]
    fn writeback_quarantine_survives_credit_drop_and_read_drain() {
        let port = budget();
        let write = port.try_pull_write_chunk(0, 4096, None).unwrap();
        let read = port.try_read(Class::Miss, 0, 0, 64).unwrap();
        port.quarantine_writeback();
        assert_eq!(port.lock().out[Class::Pull as usize].write_bytes, 4096);
        drop((write, read));
        assert!(port.try_pull_write_chunk(1, 8, None).is_none());
        assert!(port.drain(0));
        port.resume(0);
        assert!(port.closed());
        assert!(port.try_read(Class::Miss, 0, 0, 64).is_none());
        assert!(port.try_write(Class::Miss, 0, 4096).is_none());
    }

    #[test]
    fn reads_left_by_an_unproven_drain_close_the_port() {
        let port = budget();
        port.unproven();
        assert!(!port.closed(), "nothing was out: nothing is lost");
        // The engine keeps the holds of an unproven drain for good.
        let lost = std::mem::ManuallyDrop::new(port.try_read(Class::Pull, 0, 0, PIECE).unwrap());
        assert!(!port.closed());
        port.unproven();
        assert!(port.closed());
        assert!(port.try_write(Class::Miss, 0, 4096).is_none());
        assert!(port.try_read(Class::Miss, 1, 1, 4096).is_none(), "the read on card 0 may still run");
        assert!(port.try_read(Class::Miss, 1, 0, 4096).is_none() && port.try_read(Class::Pull, 1, 0, PIECE).is_none());
        assert!(!port.drain(0), "card 0 is not quiet");
        port.resume(0);
        // Only proof brings the credit back, and with it the port.
        drop(std::mem::ManuallyDrop::into_inner(lost));
        assert!(!port.closed() && port.drain(0));
        assert!(port.try_read(Class::Miss, 1, 1, 4096).is_some());
    }

    #[test]
    fn is_draining_reflects_drain_and_resume() {
        let port = budget();
        assert_eq!(port.draining_count.load(Ordering::Acquire), 0);
        assert!(!port.is_draining(0) && !port.is_draining(1));
        assert!(port.drain(0));
        assert_eq!(port.draining_count.load(Ordering::Acquire), 1);
        assert!(port.is_draining(0) && !port.is_draining(1));
        // Duplicate drain does not double-increment draining_count.
        assert!(port.drain(0));
        assert_eq!(port.draining_count.load(Ordering::Acquire), 1);
        assert!(port.drain(1));
        assert_eq!(port.draining_count.load(Ordering::Acquire), 2);
        assert!(port.is_draining(0) && port.is_draining(1));
        port.resume(0);
        assert_eq!(port.draining_count.load(Ordering::Acquire), 1);
        assert!(!port.is_draining(0) && port.is_draining(1));
        // Duplicate or spurious resume does not decrement or underflow draining_count.
        port.resume(0);
        port.resume(99);
        assert_eq!(port.draining_count.load(Ordering::Acquire), 1);
        assert!(!port.is_draining(0) && port.is_draining(1));
        port.resume(1);
        assert_eq!(port.draining_count.load(Ordering::Acquire), 0);
        assert!(!port.is_draining(0) && !port.is_draining(1));
        port.resume(1);
        assert_eq!(port.draining_count.load(Ordering::Acquire), 0);
        assert!(!port.is_draining(0) && !port.is_draining(1));
    }
}
