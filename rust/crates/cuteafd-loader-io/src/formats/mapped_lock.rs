//! Keeps a mapped lookup table in memory while the host has room for it.
//!
//! Mapped table pages are ordinary page cache: the kernel drops them when other
//! programs use memory, and decode then waits for storage, longest when the
//! host is busy as well. After readiness the table is read piece by piece and
//! each piece's pages are locked. The table is locked whole or not at all.
//!
//! The lock must never be why a host runs out of memory. It is taken only while
//! the host and each container limit keep a margin beside the whole table
//! ([`LockPolicy`]), and one thread checks that margin every [`WATCH_INTERVAL`],
//! also while a read is slow. As soon as the margin is touched it unlocks
//! everything and does not lock again in this process. The margin is what a fast
//! neighbour can take while the pages are being unlocked. Unlocked pages are
//! clean page cache, which the kernel can take back at once.
//!
//! Servers that map the same file share its pages, but each requires room for
//! the whole table: the kernel does not say whose locked pages it counts.
use super::mapped_table::{MappedTable, Result};
use super::mapped_warm::{TableWarm, READY_POLL};
use cuteafd_ffi::MemoryLevel;
use std::sync::{atomic::{AtomicBool, Ordering}, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// [`LockHost::piece`] of a served table.
pub const PIECE_BYTES: usize = 4 << 20;
/// [`LockHost::slice`] of a served table.
const SLICE_BYTES: usize = 1 << 20;
/// While requests run, each piece is followed by a pause of this many times its read time.
const BUSY_PAUSE: u32 = 9;
/// How often the margin is checked. One check reads a few small kernel files,
/// and a neighbour with 12 threads took 23 GiB in under a second.
pub const WATCH_INTERVAL: Duration = Duration::from_millis(20);

/// Memory a lock leaves available at the host and at every container limit:
/// `floor` bytes or `1/share` of that level's total, whichever is larger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockPolicy { pub floor: u64, pub share: u64 }
impl Default for LockPolicy {
    fn default() -> Self { Self { floor: 16 << 30, share: 4 } }
}
impl LockPolicy {
    fn margin(self, level: &MemoryLevel) -> u64 { self.floor.max(level.total / self.share) }

    /// Why some level has no room for `bytes` more beside its margin, if one has not.
    fn shortage(self, levels: &[MemoryLevel], bytes: u64) -> Option<String> {
        levels.iter().enumerate().find_map(|(index, level)| {
            let margin = self.margin(level);
            (level.available < margin.saturating_add(bytes)).then(|| format!(
                "{} has {} bytes available, below the {margin}-byte margin plus {bytes} bytes",
                if index == 0 { "the host" } else { "the container" }, level.available))
        })
    }
}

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
pub(crate) struct LockHost<'a> {
    pub policy: LockPolicy,
    /// Bytes read and locked between two margin checks.
    pub piece: usize,
    /// Bytes of one read; a stop waits for at most one.
    pub slice: usize,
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
pub(crate) fn lock_when_ready(name: &str, table: &MappedTable, stop: &AtomicBool, host: &LockHost<'_>) -> LockOutcome {
    let total = table.warm_bytes();
    if total == 0 { return LockOutcome::Resident; }
    while !(host.ready)() {
        if stop.load(Ordering::Acquire) { return LockOutcome::Stopped; }
        thread::park_timeout(host.poll);
    }
    let shortage = |bytes: u64| match (host.levels)() {
        Ok(levels) => host.policy.shortage(&levels, bytes),
        Err(error) => Some(format!("available memory is unknown: {error:#}")),
    };
    let started = Instant::now();
    let ended = lock_pieces(table, stop, host, &shortage, &|slice, buffer| table.read_piece(slice, buffer));
    if ended.is_none() {
        tracing::info!(table = name, locked_bytes = total, seconds = started.elapsed().as_secs_f64(), "mapped table locked in memory");
    }
    let held = ended.is_none();
    let ended = ended.unwrap_or_else(|| loop {
        if stop.load(Ordering::Acquire) { break End::Stop; }
        if let Some(reason) = shortage(0) { break End::Short(reason); }
        thread::park_timeout(WATCH_INTERVAL);
    });
    let unlocking = Instant::now();
    table.unlock();
    match ended {
        End::Stop => LockOutcome::Stopped,
        End::Short(reason) if held => {
            tracing::warn!(table = name, table_bytes = total, %reason, unlock_ms = unlocking.elapsed().as_secs_f64() * 1e3,
                "mapped table unlocked for the rest of this run");
            LockOutcome::Unlocked { reason }
        }
        End::Short(reason) => {
            tracing::info!(table = name, table_bytes = total, %reason, "mapped table not locked in memory; rows keep loading from the page cache");
            LockOutcome::NotLocked { reason }
        }
    }
}

enum End { Stop, Short(String) }

/// A payload range: part, offset in it, bytes.
type Piece = (usize, u64, usize);

/// Lock every piece, or say why not. A second thread reads the pieces, so that
/// a slow read does not keep this one from checking the margin. An early end
/// unlocks at once and then waits for the slice being read, as dropping a warm
/// waits for its chunk. Storage that never answers blocks both, and row reads too.
fn lock_pieces(table: &MappedTable, stop: &AtomicBool, host: &LockHost<'_>, shortage: &dyn Fn(u64) -> Option<String>,
    read: &(dyn Fn(Piece, &mut [u8]) -> Result<()> + Sync)) -> Option<End> {
    let promised = (host.promised)();
    if let Some(reason) = shortage(promised.saturating_add(table.warm_bytes())) { return Some(End::Short(reason)); }
    let pieces = table.lock_pieces(host.piece);
    let (mut left, slice, over) = (pieces.len(), host.slice, &AtomicBool::new(false));
    thread::scope(|scope| {
        let (send, receive) = mpsc::sync_channel(0);
        scope.spawn(move || {
            let mut buffer = vec![0; slice];
            for piece @ (part, offset, length) in pieces {
                let started = Instant::now();
                let mut result = Ok(());
                for at in (0..length).step_by(slice) {
                    if over.load(Ordering::Acquire) { return; }
                    result = read((part, offset + at as u64, slice.min(length - at)), &mut buffer);
                    if result.is_err() { break; }
                }
                let failed = result.is_err();
                if send.send((result.map(|()| piece), started.elapsed())).is_err() || failed { return; }
            }
        });
        let mut resume = Instant::now();
        let ended = loop {
            if left == 0 { break None; }
            if stop.load(Ordering::Acquire) { break Some(End::Stop); }
            let pause = resume.saturating_duration_since(Instant::now());
            let read = if pause.is_zero() {
                match receive.recv_timeout(WATCH_INTERVAL) {
                    Ok(read) => Some(read),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break Some(End::Short("the reading thread ended".into())),
                }
            } else {
                thread::park_timeout(pause.min(WATCH_INTERVAL));
                None
            };
            let bytes = read.as_ref().map_or(0, |(piece, _)| piece.as_ref().map_or(0, |piece| piece.2 as u64));
            if let Some(reason) = shortage(promised.saturating_add(bytes)) { break Some(End::Short(reason)); }
            let Some((piece, took)) = read else { continue };
            if let Err(error) = piece.and_then(|piece| table.lock_piece(piece)) { break Some(End::Short(error.to_string())); }
            left -= 1;
            if (host.busy)() { resume = Instant::now() + BUSY_PAUSE * took; }
        };
        over.store(true, Ordering::Release);
        // The scope waits for the reader's current slice; the pages must not.
        if ended.is_some() { table.unlock(); }
        ended
    })
}

/// A table lock on its own thread, which owns `owner` so the table outlives it.
/// Dropping the handle unlocks and joins.
pub struct TableLock { _thread: TableWarm }

impl TableLock {
    pub fn start<T: Send + 'static>(name: &'static str, owner: T, table: fn(&T) -> &MappedTable,
        ready: impl Fn() -> bool + Send + 'static, busy: impl Fn() -> bool + Send + 'static,
        promised: impl Fn() -> u64 + Send + 'static) -> Result<Self> {
        let thread = TableWarm::spawn(&format!("{name}-lock"), move |stop| {
            lock_when_ready(name, table(&owner), stop, &LockHost { policy: LockPolicy::default(), piece: PIECE_BYTES, slice: SLICE_BYTES, ready: &ready, busy: &busy,
                promised: &promised, levels: &cuteafd_ffi::memory_levels, poll: READY_POLL });
        })?;
        Ok(Self { _thread: thread })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::mapped_table::RowFormat;
    use std::cell::Cell;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;
    /// Three pieces far below the usual 64 KiB memlock limit.
    const PIECE: u64 = 4096;
    const TABLE: u64 = 3 * PIECE;
    const MARGIN: u64 = 1 << 30;

    fn table() -> std::result::Result<(tempfile::NamedTempFile, MappedTable), Box<dyn std::error::Error>> {
        let file = tempfile::NamedTempFile::new()?;
        file.as_file().set_len(TABLE)?;
        let format = RowFormat { dtype: cuteafd_core::DType::U8, width: 4096, row_bytes: 4096 };
        // SAFETY: the sparse fixture stays immutable while the table lives.
        let table = unsafe { MappedTable::single(file.path(), 0, 3, format)? };
        Ok((file, table))
    }
    fn level(available: u64) -> MemoryLevel { MemoryLevel { total: 2 * MARGIN, available } }
    fn locked(table: &MappedTable) -> u64 { table.stats().snapshot().locked_bytes }
    /// Runs a lock whose memory is `levels(locked bytes)`; returns the outcome and the most bytes locked at any check.
    fn run(table: &MappedTable, promised: u64, stop: &AtomicBool,
        levels: impl Fn(u64) -> anyhow::Result<Vec<MemoryLevel>>) -> (LockOutcome, u64) {
        let most = Cell::new(0);
        let outcome = lock_when_ready("test", table, stop, &LockHost { policy: LockPolicy { floor: MARGIN, share: 4 },
            piece: PIECE as usize, slice: PIECE as usize / 2, ready: &|| true, busy: &|| true, promised: &|| promised,
            levels: &|| { most.set(most.get().max(locked(table))); levels(locked(table)) }, poll: Duration::from_millis(1) });
        assert_eq!(locked(table), 0, "nothing stays locked");
        (outcome, most.get())
    }

    #[test]
    fn the_margin_is_the_larger_of_the_floor_and_a_quarter_at_each_level() {
        let policy = LockPolicy::default();
        let level = |gib: u64| MemoryLevel { total: gib << 30, available: 0 };
        assert_eq!(policy.margin(&level(40)), 16 << 30);
        assert_eq!(policy.margin(&level(184)), 46 << 30);
    }

    #[test]
    fn a_held_table_is_unlocked_for_good_as_soon_as_the_margin_is_touched() -> TestResult {
        let (_file, table) = table()?;
        // Locking takes the table's bytes from what is available; then one byte more is gone, at the host or the container.
        for container in [false, true] {
            let checks_after = Cell::new(0);
            let (outcome, most) = run(&table, 0, &AtomicBool::new(false), |locked| {
                if locked == TABLE { checks_after.set(checks_after.get() + 1); }
                let short = level(MARGIN + TABLE - locked - u64::from(checks_after.get() == 3));
                Ok(if container { vec![level(4 * MARGIN), short] } else { vec![short, level(4 * MARGIN)] })
            });
            assert!(matches!(&outcome, LockOutcome::Unlocked { reason } if reason.contains(if container { "container" } else { "host" })), "{outcome:?}");
            assert_eq!((most, checks_after.get()), (TABLE, 3));
        }
        Ok(())
    }

    #[test]
    fn a_table_that_does_not_fit_beside_the_margin_and_promises_is_never_locked() -> TestResult {
        let (_file, table) = table()?;
        for (promised, levels) in [
            (0, vec![level(MARGIN + TABLE - 1)]),
            (1, vec![level(MARGIN + TABLE)]),
            (0, vec![level(4 * MARGIN), level(MARGIN + TABLE - 1)]),
        ] {
            let checks = Cell::new(0);
            let (outcome, most) = run(&table, promised, &AtomicBool::new(false), |_| { checks.set(checks.get() + 1); Ok(levels.clone()) });
            assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
            assert_eq!((most, checks.get()), (0, 1));
        }
        Ok(())
    }

    #[test]
    fn memory_taken_during_the_lock_gives_every_piece_back() -> TestResult {
        let (_file, table) = table()?;
        let (outcome, most) = run(&table, 0, &AtomicBool::new(false), |locked|
            Ok(vec![level(if locked < 2 * PIECE { MARGIN + TABLE } else { MARGIN - 1 })]));
        assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
        assert_eq!(most, 2 * PIECE);
        Ok(())
    }

    #[test]
    fn unknown_memory_never_locks_and_a_stopped_lock_unlocks() -> TestResult {
        let (_file, table) = table()?;
        let (outcome, most) = run(&table, 0, &AtomicBool::new(false), |_| anyhow::bail!("no meminfo"));
        assert!(matches!(outcome, LockOutcome::NotLocked { .. }), "{outcome:?}");
        assert_eq!(most, 0);
        for held in [PIECE, TABLE] {
            let stop = AtomicBool::new(false);
            let (outcome, most) = run(&table, 0, &stop, |locked| {
                if locked == held { stop.store(true, Ordering::Release); }
                Ok(vec![level(4 * MARGIN)])
            });
            assert_eq!((outcome, most), (LockOutcome::Stopped, held));
        }
        Ok(())
    }

    #[test]
    fn a_failed_read_unlocks_what_was_locked() -> TestResult {
        let (file, table) = table()?;
        // The last page is gone from the file, so its read ends early; the mapping is not touched there.
        let (outcome, most) = run(&table, 0, &AtomicBool::new(false), |locked| {
            if locked == 0 { file.as_file().set_len(2 * PIECE)?; }
            Ok(vec![level(4 * MARGIN)])
        });
        assert!(matches!(&outcome, LockOutcome::NotLocked { reason } if reason.contains("read")), "{outcome:?}");
        assert_eq!(most, 2 * PIECE);
        Ok(())
    }

    #[test]
    fn an_early_end_during_a_slow_read_unlocks_first_and_reads_no_further_slice() -> TestResult {
        let (_file, table) = table()?;
        for short in [false, true] {
            let (stop, slices) = (AtomicBool::new(false), std::sync::atomic::AtomicUsize::new(0));
            let (reading, unlocked) = (AtomicBool::new(false), AtomicBool::new(false));
            // The first piece is read and locked. The first slice of the second then takes until the table is unlocked.
            let read = |(_, offset, _): Piece, _: &mut [u8]| -> Result<()> {
                slices.fetch_add(1, Ordering::Relaxed);
                if offset < PIECE { return Ok(()); }
                while locked(&table) != PIECE && !reading.load(Ordering::Acquire) { thread::yield_now(); }
                reading.store(true, Ordering::Release);
                let started = Instant::now();
                while locked(&table) != 0 && started.elapsed() < Duration::from_secs(20) { thread::yield_now(); }
                unlocked.store(locked(&table) == 0, Ordering::Release);
                Ok(())
            };
            let shortage = |_: u64| {
                if !reading.load(Ordering::Acquire) { return None; }
                if short { return Some("short".to_string()); }
                stop.store(true, Ordering::Release);
                None
            };
            let host = LockHost { policy: LockPolicy::default(), piece: PIECE as usize, slice: PIECE as usize / 4, ready: &|| true,
                busy: &|| false, promised: &|| 0, levels: &|| Ok(Vec::new()), poll: READY_POLL };
            let ended = lock_pieces(&table, &stop, &host, &shortage, &read);
            assert!(matches!((&ended, short), (Some(End::Stop), false) | (Some(End::Short(_)), true)));
            assert!(unlocked.load(Ordering::Acquire), "the pages do not wait for the read");
            assert_eq!(slices.load(Ordering::Relaxed), 4 + 1, "a whole piece, then one slice of the next");
        }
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
