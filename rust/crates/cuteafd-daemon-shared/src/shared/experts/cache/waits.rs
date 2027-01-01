//! Test means of #1723, no option: who waits for whom. With `CUTEAFD_PREFILL_WAITS_TEST=FILE` in the coordinator's process
//! environment every prefill wave writes `{"card": [sequence, rows, work_us, wait_us]}`: how long the card's stream ran since its last
//! wait for the Sparks (`null` if the wave before it is not the one before), and how long it then stood still for this wave.
//! Every landed prefill wave writes `{"sparks": [sequence, rows, unix_s, [[busy_us, idle_us], ...]]}` from the reply headers, by
//! rank: idle counts from the end of the unit before on that Spark. The card's stream gets two CUDA events per prefill wave and
//! nothing that waits; decode waves get nothing.

use super::trace::CardEvents;
use crate::shared::speculation_trace::Trace;
use anyhow::Result;
use cuteafd_ffi::NativeLibrary;
use serde_json::json;
use std::{collections::VecDeque, ffi::c_void, path::Path, sync::OnceLock};

const ENV: &str = "CUTEAFD_PREFILL_WAITS_TEST";

pub struct WaitLog(Trace);

/// The process's log; `None` while it is off.
pub fn get() -> Option<&'static WaitLog> {
    static LOG: OnceLock<Option<WaitLog>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = std::env::var(ENV).ok().filter(|path| !path.is_empty())?;
        match Trace::open_path(Path::new(&path)) {
            Ok(trace) => { tracing::warn!(path, "{ENV}: the waits of card and Sparks are written"); Some(WaitLog(trace)) }
            Err(error) => { tracing::error!(%error, path, "{ENV}: the file cannot be written"); None }
        }
    }).as_ref()
}

impl WaitLog {
    #[cfg(test)]
    pub(crate) fn for_test(path: &Path) -> &'static Self { Box::leak(Box::new(Self(Trace::open_path(path).unwrap()))) }
    #[cfg(test)]
    pub(crate) fn close_for_test(&self) { self.0.close_for_test().unwrap(); }

    fn write(&self, record: serde_json::Value) {
        if let Err(error) = self.0.write(record) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(%error, "{ENV}: write failed"));
        }
    }

    /// The worker saw the last reply of a wave; a decode wave has no pace.
    pub fn landed(&self, sequence: u32, rows: usize, pace: &[Option<(u32, u32)>]) {
        let pace: Vec<_> = pace.iter().flatten().collect();
        if pace.is_empty() { return; }
        let unix_s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |since| since.as_secs_f64());
        self.write(json!({"sparks": [sequence, rows, unix_s, pace]}));
    }
}

struct Wait { sequence: u32, rows: usize, from: *mut c_void, to: *mut c_void }

/// The card's side, on the stream that lands the waves.
pub struct CardWaits<'a> {
    events_of: &'a dyn CardEvents,
    log: &'static WaitLog,
    free: Vec<*mut c_void>,
    /// Queued and not read yet, in stream order.
    open: VecDeque<Wait>,
    /// The end of the last wait that was read.
    last: Option<(u32, *mut c_void)>,
}

impl<'a> CardWaits<'a> {
    pub fn new(library: &'a NativeLibrary) -> Option<Self> { get().map(|log| Self::with_events(library, log)) }
    fn with_events(events_of: &'a dyn CardEvents, log: &'static WaitLog) -> Self {
        Self { events_of, log, free: Vec::new(), open: VecDeque::new(), last: None }
    }

    fn mark(&mut self, stream: *mut c_void) -> Result<*mut c_void> {
        let event = self.free.pop().map_or_else(|| self.events_of.create(), Ok)?;
        // Kept whatever the record says, so that `drop` destroys it.
        self.events_of.record(event, stream).inspect_err(|_| self.free.push(event))?;
        Ok(event)
    }

    /// Queues `wait`, the wait of `stream` for the wave `sequence`, between two events.
    ///
    /// # Safety
    /// `stream` is a live stream of the current device, and always the same one.
    pub unsafe fn around(&mut self, sequence: u32, rows: usize, stream: *mut c_void, wait: impl FnOnce() -> Result<()>) -> Result<()> {
        self.read();
        let from = self.mark(stream)?;
        let to = wait().and_then(|()| self.mark(stream)).inspect_err(|_| self.free.push(from))?;
        self.open.push_back(Wait { sequence, rows, from, to });
        Ok(())
    }

    /// Writes the waits that are over.
    fn read(&mut self) {
        while self.open.front().is_some_and(|wait| self.events_of.done(wait.to)) {
            let Some(Wait { sequence, rows, from, to }) = self.open.pop_front() else { return };
            let before = self.last.replace((sequence, to));
            let work = before.filter(|(last, _)| last.wrapping_add(1) == sequence).and_then(|(_, end)| self.events_of.elapsed_us(end, from));
            self.log.write(json!({"card": [sequence, rows, work, self.events_of.elapsed_us(from, to)]}));
            self.free.extend(before.map(|(_, end)| end).into_iter().chain([from]));
        }
    }
}

impl Drop for CardWaits<'_> {
    fn drop(&mut self) {
        // The link's owner has drained its streams.
        self.read();
        let open = self.open.drain(..).flat_map(|wait| [wait.from, wait.to]);
        for event in self.free.drain(..).chain(open).chain(self.last.take().map(|(_, end)| end)) { self.events_of.destroy(event); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::{Cell, RefCell}, collections::BTreeMap};

    /// The card's clock stands at `now` when an event is recorded; events after `reached` are still to come.
    struct Card { now: Cell<u64>, reached: Cell<u64>, at: RefCell<BTreeMap<usize, u64>>, made: Cell<usize>, alive: Cell<usize> }
    impl CardEvents for Card {
        fn create(&self) -> Result<*mut c_void> {
            (self.made.set(self.made.get() + 1), self.alive.set(self.alive.get() + 1));
            Ok(self.made.get() as *mut c_void)
        }
        fn record(&self, event: *mut c_void, _: *mut c_void) -> Result<()> { self.at.borrow_mut().insert(event as usize, self.now.get()); Ok(()) }
        fn done(&self, event: *mut c_void) -> bool { self.at.borrow()[&(event as usize)] <= self.reached.get() }
        fn elapsed_us(&self, from: *mut c_void, to: *mut c_void) -> Option<f64> {
            let at = self.at.borrow();
            Some(at[&(to as usize)].checked_sub(at[&(from as usize)])? as f64)
        }
        fn destroy(&self, _: *mut c_void) { self.alive.set(self.alive.get() - 1); }
    }

    #[test]
    fn every_wave_tells_the_cards_work_and_its_wait() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("waits.jsonl");
        let log: &'static WaitLog = WaitLog::for_test(&path);
        let card = Card { now: Cell::new(0), reached: Cell::new(0), at: RefCell::default(), made: Cell::new(0), alive: Cell::new(0) };
        let mut waits = CardWaits::with_events(&card, log);
        // (sequence, the card's work before it, its wait); 9 doesn't follow 4. Everything is queued long before the card gets there.
        for (sequence, work, wait) in [(1, 100, 7), (2, 50, 0), (3, 60, 5), (4, 70, 1), (9, 80, 2)] {
            card.now.set(card.now.get() + work);
            // SAFETY: the events of this test never use the stream.
            unsafe { waits.around(sequence, 2752, std::ptr::null_mut(), || { card.now.set(card.now.get() + wait); Ok(()) }) }.unwrap();
        }
        assert_eq!((waits.open.len(), card.made.get()), (5, 10), "nothing is read or used again before the card was there");
        card.reached.set(card.now.get());
        // SAFETY: as above.
        let failed = unsafe { waits.around(10, 1, std::ptr::null_mut(), || anyhow::bail!("no wait")) };
        assert!(failed.is_err() && waits.open.is_empty());
        for sequence in 11..40 {
            // SAFETY: as above.
            unsafe { waits.around(sequence, 1, std::ptr::null_mut(), || Ok(())) }.unwrap();
        }
        assert_eq!(card.made.get(), 10, "events are used again");
        log.landed(3, 2752, &[Some((10, 2)), Some((11, 0)), None]);
        log.landed(4, 8, &[None, None]);
        drop(waits);
        assert_eq!(card.alive.get(), 0, "every event is destroyed");
        log.close_for_test();
        let records: Vec<serde_json::Value> = std::fs::read_to_string(&path).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let of = |kind: &str| records.iter().filter_map(|record| record.get(kind).cloned()).collect::<Vec<_>>();
        assert_eq!(of("card")[..5], [json!([1, 2752, null, 7.0]), json!([2, 2752, 50.0, 0.0]), json!([3, 2752, 60.0, 5.0]),
            json!([4, 2752, 70.0, 1.0]), json!([9, 2752, null, 2.0])]);
        let sparks = of("sparks");
        assert_eq!((sparks.len(), &sparks[0][0], &sparks[0][1], &sparks[0][3]), (1, &json!(3), &json!(2752), &json!([[10, 2], [11, 0]])));
    }

    /// Events that take the time at which a synchronous stream reaches them.
    #[derive(Default)]
    struct Clock(RefCell<Vec<Option<std::time::Instant>>>);
    impl CardEvents for Clock {
        fn create(&self) -> Result<*mut c_void> { self.0.borrow_mut().push(None); Ok(self.0.borrow().len() as *mut c_void) }
        fn record(&self, event: *mut c_void, _: *mut c_void) -> Result<()> { self.0.borrow_mut()[event as usize - 1] = Some(std::time::Instant::now()); Ok(()) }
        fn done(&self, event: *mut c_void) -> bool { self.0.borrow()[event as usize - 1].is_some() }
        fn elapsed_us(&self, from: *mut c_void, to: *mut c_void) -> Option<f64> {
            let at = |event: *mut c_void| self.0.borrow()[event as usize - 1];
            Some(at(to)?.duration_since(at(from)?).as_secs_f64() * 1e6)
        }
        fn destroy(&self, _: *mut c_void) {}
    }

    /// One side is held back on purpose, each way round, with real threads and real time.
    #[test]
    fn the_late_side_shows_in_the_waits() {
        use std::{sync::{atomic::{AtomicU32, Ordering}, mpsc}, thread::sleep, time::Duration};
        const LATE: Duration = Duration::from_millis(40);
        let folder = tempfile::tempdir().unwrap();
        for (name, card_late, sparks_late) in [("sparks", Duration::ZERO, LATE), ("card", LATE, Duration::ZERO)] {
            let path = folder.path().join(name);
            let log = WaitLog::for_test(&path);
            let (events, landed) = (Clock::default(), AtomicU32::new(0));
            let mut waits = CardWaits::with_events(&events, log);
            let (send, sent) = mpsc::channel::<u32>();
            std::thread::scope(|scope| {
                let landed = &landed;
                scope.spawn(move || for sequence in sent { sleep(sparks_late); landed.store(sequence, Ordering::Release); });
                for sequence in 1..=4 {
                    send.send(sequence).unwrap();
                    sleep(card_late);
                    let wait = || { while landed.load(Ordering::Acquire) < sequence { std::thread::yield_now(); } Ok(()) };
                    // SAFETY: the events of this test never use the stream.
                    unsafe { waits.around(sequence, 2752, std::ptr::null_mut(), wait) }.unwrap();
                }
                drop(send);
            });
            drop(waits);
            log.close_for_test();
            for line in std::fs::read_to_string(&path).unwrap().lines().skip(1) {
                let wave: serde_json::Value = serde_json::from_str(line).unwrap();
                let [work, wait] = [2, 3].map(|n| wave["card"][n].as_f64().unwrap());
                assert!(work + wait >= 39_000.0, "{name}: {line}");
                assert_eq!(wait > work, name == "sparks", "{name} late: {line}");
            }
        }
    }
}
