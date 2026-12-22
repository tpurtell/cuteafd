//! Keeps a mapped lookup table in memory while the host has room for it.
//!
//! Mapped table pages are ordinary page cache: the kernel drops them when other
//! programs use memory, and decode then waits for storage, longest when the
//! host is busy as well. After readiness one thread reads the table piece by
//! piece and locks each piece's pages. The table is locked whole or not at all.
//!
//! The lock must never be why a host runs out of memory. Every piece is taken
//! only while the host and each container limit keep a margin ([`LockPolicy`]),
//! and the thread then watches the same numbers: when less than half a margin is
//! left, or programs wait for memory while the margin is already being used, it
//! unlocks everything at once and does not lock again in this process. Waiting
//! alone is no reason: programs also wait while most of the host is reclaimable
//! page cache, which is when the lock helps decode.
//! Unlocked pages are clean page cache, which the kernel can take back at once.
//!
//! Servers that map the same file share its pages: a second lock of a page
//! costs the host nothing, and each server's own live check keeps the margin.
use super::mapped_table::{MappedTable, Result};
use super::mapped_warm::{TableWarm, READY_POLL};
use cuteafd_ffi::MemoryLevel;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// [`LockHost::piece`] of a served table.
pub const PIECE_BYTES: usize = 4 << 20;
/// While requests run, each piece is followed by a pause of this many times its own duration.
const BUSY_PAUSE: u32 = 9;
/// How often a held lock checks the margin. One check reads a few small kernel
/// files, and a neighbour with 12 threads took 23 GiB in under a second.
pub const WATCH_INTERVAL: Duration = Duration::from_millis(20);

/// Memory stalls are counted over windows of this length; a tenth of one is pressure.
const PRESSURE_WINDOW: Duration = Duration::from_secs(1);
const PRESSURE_US: u64 = 100_000;

/// Memory a lock leaves available at the host and at every container limit:
/// `floor` bytes or `1/share` of that level's total, whichever is larger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockPolicy { pub floor: u64, pub share: u64 }
impl Default for LockPolicy {
    fn default() -> Self { Self { floor: 16 << 30, share: 4 } }
}
impl LockPolicy {
    fn margin(self, level: &MemoryLevel) -> u64 { self.floor.max(level.total / self.share) }

    /// Why `bytes` more cannot be locked at some level, if they cannot.
    fn refusal(self, levels: &[MemoryLevel], bytes: impl Fn(&MemoryLevel) -> u64) -> Option<String> {
        levels.iter().enumerate().find_map(|(index, level)| {
            let (bytes, margin) = (bytes(level), self.margin(level));
            (level.available < margin.saturating_add(bytes)).then(|| format!(
                "{} has {} bytes available, below {bytes} bytes plus the {margin}-byte margin", name(index), level.available))
        })
    }

    /// Why a held lock must be given up, if it must; `earlier` opened the pressure window.
    fn shortage(self, levels: &[MemoryLevel], earlier: &[MemoryLevel]) -> Option<String> {
        levels.iter().enumerate().find_map(|(index, level)| {
            let (available, margin) = (level.available, self.margin(level));
            let stalled = level.stalled_us.saturating_sub(earlier.get(index).map_or(level.stalled_us, |e| e.stalled_us));
            if available < margin / 2 {
                Some(format!("{} has {available} bytes available, below {}", name(index), margin / 2))
            } else if available < margin && stalled >= PRESSURE_US {
                Some(format!("{} has {available} bytes available, below {margin}, and programs waited {} ms for memory",
                    name(index), stalled / 1000))
            } else { None }
        })
    }
}

fn name(index: usize) -> &'static str { if index == 0 { "the host" } else { "the container" } }

/// How a lock ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockOutcome {
    /// Preloaded tables need no lock.
    Resident,
    /// Never held: no room, or the system refused.
    NotLocked { reason: String },
    /// Held, then given up for good.
    Unlocked { reason: String },
    /// The owner dropped the handle.
    Stopped,
}

/// What a lock asks of its surroundings; tests supply their own.
pub struct LockHost<'a> {
    pub policy: LockPolicy,
    /// Bytes read and locked between two margin checks.
    pub piece: usize,
    pub ready: &'a dyn Fn() -> bool,
    /// Host bytes this process has promised to its caches but not taken yet, read once at readiness.
    pub promised: &'a dyn Fn() -> u64,
    /// Requests are running: the lock then reads a tenth of the time.
    pub busy: &'a dyn Fn() -> bool,
    /// The host first, then every container limit.
    pub levels: &'a dyn Fn() -> anyhow::Result<Vec<MemoryLevel>>,
    pub poll: Duration,
}

/// Wait for readiness, lock `table` whole if the host has room, then hold it
/// until memory runs short or `stop`. Nothing is locked when this returns.
pub fn lock_when_ready(name: &str, table: &MappedTable, stop: &AtomicBool, host: &LockHost<'_>) -> LockOutcome {
    let total = table.warm_bytes();
    if total == 0 { return LockOutcome::Resident; }
    while !(host.ready)() {
        if stop.load(Ordering::Acquire) { return LockOutcome::Stopped; }
        thread::park_timeout(host.poll);
    }
    let started = Instant::now();
    let refused = |reason: String| {
        table.unlock();
        tracing::info!(table = name, table_bytes = total, %reason, "mapped table not locked in memory; rows keep loading from the page cache");
        LockOutcome::NotLocked { reason }
    };
    let promised = (host.promised)();
    let mut buffer = vec![0; host.piece.min(total as usize)];
    let mut left = total;
    for piece in table.lock_pieces(host.piece) {
        if stop.load(Ordering::Acquire) { table.unlock(); return LockOutcome::Stopped; }
        let levels = match (host.levels)() {
            Ok(levels) => levels,
            Err(error) => return refused(format!("available memory is unknown: {error:#}")),
        };
        // The whole rest must fit before the first piece, except for what other
        // servers of this table may already hold: that much costs the host nothing.
        let first = left == total;
        if let Some(reason) = host.policy.refusal(&levels, |level| promised.saturating_add(
            if first { total.saturating_sub(level.mlocked) } else { piece.2 as u64 })) { return refused(reason); }
        let piece_started = Instant::now();
        if let Err(error) = table.lock_piece(piece, &mut buffer) { return refused(error.to_string()); }
        if (host.busy)() { thread::park_timeout(BUSY_PAUSE * piece_started.elapsed()); }
        left -= piece.2 as u64;
    }
    drop(buffer);
    tracing::info!(table = name, locked_bytes = total, seconds = started.elapsed().as_secs_f64(), "mapped table locked in memory");
    let mut window: Option<(Instant, Vec<MemoryLevel>)> = None;
    let reason = loop {
        if stop.load(Ordering::Acquire) { table.unlock(); return LockOutcome::Stopped; }
        match (host.levels)() {
            Ok(levels) => {
                let earlier = window.as_ref().map_or(&levels, |(_, earlier)| earlier);
                if let Some(reason) = host.policy.shortage(&levels, earlier) { break reason; }
                if window.as_ref().is_none_or(|(since, _)| since.elapsed() >= PRESSURE_WINDOW) { window = Some((Instant::now(), levels)); }
            }
            Err(error) => break format!("available memory is unknown: {error:#}"),
        }
        thread::park_timeout(WATCH_INTERVAL);
    };
    let unlocking = Instant::now();
    table.unlock();
    tracing::warn!(table = name, table_bytes = total, %reason, unlock_ms = unlocking.elapsed().as_secs_f64() * 1e3,
        "mapped table unlocked for the rest of this run");
    LockOutcome::Unlocked { reason }
}

/// A table lock on its own thread, which owns `owner` so the table outlives it.
/// Dropping the handle unlocks and joins.
pub struct TableLock { _thread: TableWarm }

impl TableLock {
    pub fn start<T: Send + 'static>(name: &'static str, owner: T, table: fn(&T) -> &MappedTable,
        ready: impl Fn() -> bool + Send + 'static, busy: impl Fn() -> bool + Send + 'static,
        promised: impl Fn() -> u64 + Send + 'static) -> Result<Self> {
        let thread = TableWarm::spawn(&format!("{name}-lock"), move |stop| {
            lock_when_ready(name, table(&owner), stop, &LockHost { policy: LockPolicy::default(), piece: PIECE_BYTES, ready: &ready, busy: &busy,
                promised: &promised, levels: &cuteafd_ffi::memory_levels, poll: READY_POLL });
        })?;
        Ok(Self { _thread: thread })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::mapped_table::RowFormat;
    use std::cell::{Cell, RefCell};

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;
    /// Three pieces far below the usual 64 KiB memlock limit.
    const PIECE: u64 = 4096;
    const ROWS: u64 = 3;
    const TABLE: u64 = ROWS * 4096;
    const MARGIN: u64 = 1 << 30;

    fn table() -> std::result::Result<(tempfile::NamedTempFile, MappedTable), Box<dyn std::error::Error>> {
        let file = tempfile::NamedTempFile::new()?;
        file.as_file().set_len(TABLE)?;
        let format = RowFormat { dtype: cuteafd_core::DType::U8, width: 4096, row_bytes: 4096 };
        // SAFETY: the sparse fixture stays immutable while the table lives.
        let table = unsafe { MappedTable::single(file.path(), 0, ROWS, format)? };
        Ok((file, table))
    }
    fn level(available: u64) -> MemoryLevel { MemoryLevel { total: 2 * MARGIN, available, mlocked: 0, stalled_us: 0 } }
    fn locked(table: &MappedTable) -> u64 { table.stats().snapshot().locked_bytes }
    /// Runs a lock against `samples`, the last one repeating; returns the outcome,
    /// the most bytes locked at any check and the number of checks.
    fn run(table: &MappedTable, promised: u64, samples: Vec<Vec<MemoryLevel>>) -> (LockOutcome, u64, usize) {
        let (checks, most) = (Cell::new(0usize), Cell::new(0u64));
        let samples = RefCell::new(samples);
        let outcome = lock_when_ready("test", table, &AtomicBool::new(false), &LockHost {
            policy: LockPolicy { floor: MARGIN, share: 4 }, piece: PIECE as usize, ready: &|| true, busy: &|| true, promised: &|| promised,
            levels: &|| {
                checks.set(checks.get() + 1);
                most.set(most.get().max(locked(table)));
                let mut samples = samples.borrow_mut();
                Ok(if samples.len() > 1 { samples.remove(0) } else { samples[0].clone() })
            }, poll: Duration::from_millis(1) });
        (outcome, most.get(), checks.get())
    }

    #[test]
    fn the_margin_is_the_larger_of_the_floor_and_a_quarter_at_each_level() {
        let policy = LockPolicy::default();
        let level = |gib: u64| MemoryLevel { total: gib << 30, available: 0, mlocked: 0, stalled_us: 0 };
        assert_eq!(policy.margin(&level(40)), 16 << 30);
        assert_eq!(policy.margin(&level(184)), 46 << 30);
    }

    #[test]
    fn a_table_is_locked_whole_then_unlocked_once_for_good_when_memory_runs_short() -> TestResult {
        let (_file, table) = table()?;
        let room = vec![level(MARGIN + TABLE)];
        // Three pieces and one quiet check, then half the margin is gone.
        let (outcome, most, checks) = run(&table, 0, vec![room.clone(), room.clone(), room.clone(), room, vec![level(MARGIN / 2 - 1)]]);
        assert!(matches!(outcome, LockOutcome::Unlocked { .. }), "{outcome:?}");
        assert_eq!((most, checks, locked(&table)), (TABLE, 5, 0));
        Ok(())
    }

    #[test]
    fn a_held_lock_gives_way_at_half_the_margin_or_to_pressure_inside_it() {
        let policy = LockPolicy { floor: MARGIN, share: 4 };
        let after = |available, stalled_us| MemoryLevel { stalled_us, ..level(available) };
        let before = [after(MARGIN, 7), after(MARGIN, 7)];
        // Inside the margin without waiting, and waiting with the margin intact, both keep it.
        assert_eq!(policy.shortage(&[after(MARGIN / 2, 7), after(MARGIN - 1, PRESSURE_US + 6)], &before), None);
        assert_eq!(policy.shortage(&[after(MARGIN, 9 * PRESSURE_US), after(MARGIN, 9 * PRESSURE_US)], &before), None);
        assert!(policy.shortage(&[after(MARGIN, 7), after(MARGIN / 2 - 1, 7)], &before).unwrap().contains("container"));
        assert!(policy.shortage(&[after(MARGIN - 1, PRESSURE_US + 7), before[1]], &before).unwrap().contains("the host"));
    }

    #[test]
    fn pressure_inside_the_margin_unlocks_a_held_table() -> TestResult {
        let (_file, table) = table()?;
        let room = vec![level(MARGIN + TABLE)];
        let waiting = vec![MemoryLevel { stalled_us: PRESSURE_US, ..level(MARGIN - 1) }];
        let (outcome, most, checks) = run(&table, 0, vec![room.clone(), room.clone(), room.clone(), room, waiting]);
        assert!(matches!(&outcome, LockOutcome::Unlocked { reason } if reason.contains("waited 100 ms")), "{outcome:?}");
        assert_eq!((most, checks, locked(&table)), (TABLE, 5, 0));
        Ok(())
    }

    #[test]
    fn a_table_that_does_not_fit_beside_the_margin_and_promises_is_never_read() -> TestResult {
        let (_file, table) = table()?;
        for (promised, levels) in [
            (0, vec![level(MARGIN + TABLE - 1)]),
            (1, vec![level(MARGIN + TABLE)]),
            (0, vec![level(4 * MARGIN), level(MARGIN + TABLE - 1)]),
        ] {
            let (outcome, _, checks) = run(&table, promised, vec![levels]);
            assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
            assert_eq!((checks, locked(&table)), (1, 0));
        }
        Ok(())
    }

    #[test]
    fn pages_another_server_holds_are_not_charged_to_the_host_again() -> TestResult {
        let (_file, table) = table()?;
        // The table is already locked on this host, so only each piece must fit.
        let shared = vec![MemoryLevel { mlocked: TABLE, ..level(MARGIN + PIECE) }];
        let (outcome, most, _) = run(&table, 0, vec![shared.clone(), shared.clone(), shared, vec![level(0)]]);
        assert!(matches!(outcome, LockOutcome::Unlocked { .. }), "{outcome:?}");
        assert_eq!(most, TABLE);
        // A container is charged in full: its limit may have to hold every page.
        let host = MemoryLevel { mlocked: TABLE, ..level(MARGIN + PIECE) };
        let (outcome, most, _) = run(&table, 0, vec![vec![host, level(MARGIN + TABLE - 1)]]);
        assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
        assert_eq!(most, 0);
        Ok(())
    }

    #[test]
    fn memory_taken_during_the_lock_gives_every_piece_back() -> TestResult {
        let (_file, table) = table()?;
        let room = vec![level(MARGIN + TABLE)];
        let (outcome, most, checks) = run(&table, 0, vec![room.clone(), room, vec![level(MARGIN + PIECE - 1)]]);
        assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
        assert_eq!((most, checks, locked(&table)), (2 * PIECE, 3, 0));
        Ok(())
    }

    #[test]
    fn unknown_memory_never_locks_and_a_dropped_handle_unlocks() -> TestResult {
        let (_file, table) = table()?;
        let host = |levels: &dyn Fn() -> anyhow::Result<Vec<MemoryLevel>>, stop: &AtomicBool| lock_when_ready("test", &table, stop,
            &LockHost { policy: LockPolicy { floor: MARGIN, share: 4 }, piece: PIECE as usize, ready: &|| true, busy: &|| false, promised: &|| 0, levels, poll: READY_POLL });
        assert!(matches!(host(&|| anyhow::bail!("no meminfo"), &AtomicBool::new(false)), LockOutcome::NotLocked { .. }));
        let stop = AtomicBool::new(false);
        let outcome = host(&|| {
            if locked(&table) == TABLE { stop.store(true, Ordering::Release); }
            Ok(vec![level(MARGIN + TABLE)])
        }, &stop);
        assert_eq!((outcome, locked(&table)), (LockOutcome::Stopped, 0));
        Ok(())
    }

    #[test]
    fn dropping_a_waiting_lock_ends_it_and_returns_the_table() -> TestResult {
        let (_file, table) = table()?;
        let table = std::sync::Arc::new(table);
        let lock = TableLock::start("lock-test", std::sync::Arc::clone(&table), |table| table, || false, || false, || 0)?;
        drop(lock);
        assert_eq!(std::sync::Arc::strong_count(&table), 1);
        Ok(())
    }
}
