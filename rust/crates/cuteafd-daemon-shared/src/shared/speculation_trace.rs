//! One bounded, buffered append owner per file, shared by every producer.
use anyhow::{Context, Result};
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;

// Field expressions only capture owned data. JSON trees are built by the writer.
#[macro_export]
macro_rules! __cuteafd_speculation_trace_record {
    ($($field:ident: $value:expr),* $(,)?) => {{
        #[allow(non_camel_case_types)]
        mod __record {
            #[derive(serde::Serialize)]
            pub struct Record<$($field),*> { $(pub $field: $field),* }
        }
        __record::Record { $($field: $value),* }
    }};
}
pub use crate::__cuteafd_speculation_trace_record as record;

/// Small family-specific metadata whose JSON formatting also belongs to the writer.
pub struct Deferred(Box<dyn Fn() -> serde_json::Value + Send>);
impl Deferred {
    pub fn new(build: impl Fn() -> serde_json::Value + Send + 'static) -> Self { Self(Box::new(build)) }
}
impl serde::Serialize for Deferred {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        (self.0)().serialize(serializer)
    }
}

type Job = Box<dyn FnOnce() -> io::Result<serde_json::Value> + Send>;
// At five records per round this buffers >800 C16 rounds, without unbounded growth.
const CAPACITY: usize = 4096;
type FileId = (u64, u64);
type Writers = HashMap<FileId, Entry>;
static WRITERS: OnceLock<Mutex<Writers>> = OnceLock::new();
thread_local! {
    /// Whether this thread writes a trace.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

struct Entry {
    lease: Weak<Lease>,
    writer: Arc<Writer>,
}

#[derive(Clone)]
pub struct Trace(Arc<Lease>);

struct Lease {
    writer: Arc<Writer>,
}

struct Writer {
    closed: AtomicBool,
    sender: Mutex<Option<mpsc::SyncSender<Job>>>,
    thread: Mutex<Option<JoinHandle<io::Result<()>>>>,
}

struct WorkerExit {
    id: FileId,
    writer: Weak<Writer>,
}

fn remove_entry(id: FileId, writer: &Arc<Writer>) {
    let removed = {
        let mut writers = WRITERS.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner());
        if writers.get(&id).is_some_and(|entry| Arc::ptr_eq(&entry.writer, writer)) {
            writers.remove(&id)
        } else {
            None
        }
    };
    // Drop outside `WRITERS` so `Writer::drop` never runs while holding the registry lock.
    drop(removed);
}

impl Writer {
    fn closed(&self) -> bool { self.closed.load(Ordering::Acquire) }
    fn close(&self) {
        self.sender.lock().unwrap_or_else(|p| p.into_inner()).take();
        self.closed.store(true, Ordering::Release);
    }
    fn shutdown(&self) -> io::Result<()> {
        // Serialize shutdowns as well as sends; never join while holding sender.
        let mut thread = self.thread.lock().unwrap_or_else(|p| p.into_inner());
        self.close();
        let Some(thread) = thread.take() else { return Ok(()) };
        match thread.join() {
            Ok(result) => result,
            Err(_) => Err(io::Error::other("speculation trace writer panicked")),
        }
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        if WORKER.get() {
            self.close();
        } else {
            // `write_records` and `WorkerExit` already log write, flush, and panic failures.
            let _ = self.shutdown();
        }
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if WORKER.get() {
            // Trace workers never wait for another writer (or themselves): close the channel
            // and let that writer flush and remove its registry entry on exit.
            self.writer.close();
        } else {
            // `WorkerExit` removes the registry entry before `shutdown()`'s join returns.
            let _ = self.writer.shutdown();
        }
    }
}
impl Drop for WorkerExit {
    fn drop(&mut self) {
        if let Some(writer) = self.writer.upgrade() {
            writer.close();
            remove_entry(self.id, &writer);
        }
        if std::thread::panicking() {
            tracing::warn!("speculation trace writer panicked");
        }
    }
}

pub fn shutdown() {
    if WORKER.get() {
        let writers: Vec<_> = WRITERS.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner())
            .values().map(|entry| Arc::clone(&entry.writer)).collect();
        for writer in writers {
            writer.close();
        }
        return;
    }
    // Loop until empty so traces opened and dropped by a closing worker's last records also drain.
    // `WorkerExit` removes each entry before `shutdown()`'s join returns.
    loop {
        let writer = WRITERS.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner())
            .values().next().map(|entry| Arc::clone(&entry.writer));
        let Some(writer) = writer else { break };
        let _ = writer.shutdown();
    }
}

impl Trace {
    pub fn open() -> Result<Option<Self>> {
        // Round and request ids in this file belong to the primary engine.
        if super::console::is_sidecar_scope() { return Ok(None); }
        std::env::var("CUTEAFD_SPECULATION_TRACE").ok().filter(|path| !path.is_empty())
            .map(|path| Self::open_path(Path::new(&path)).with_context(|| format!("CUTEAFD_SPECULATION_TRACE {path}")))
            .transpose()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn open_path_for_test(path: &Path) -> io::Result<Self> {
        Self::open_path(path)
    }

    /// Writes everything handed over so far and closes this file.
    #[cfg(test)]
    pub fn close_for_test(&self) -> io::Result<()> { self.0.writer.shutdown() }

    pub fn open_path(path: &Path) -> io::Result<Self> {
        let (mut writers, file, id) = loop {
            let writers = WRITERS.get_or_init(Mutex::default).lock()
                .map_err(|_| io::Error::other("speculation trace registry poisoned"))?;
            // Identity also unifies symlinks and hard links. Only this worker writes.
            let file = OpenOptions::new().create(true).append(true).mode(0o600).open(path)?;
            let metadata = file.metadata()?;
            let id = (metadata.dev(), metadata.ino());
            let Some(entry) = writers.get(&id) else { break (writers, file, id) };
            if !entry.writer.closed() {
                if let Some(lease) = entry.lease.upgrade() {
                    return Ok(Self(lease));
                }
            }
            // A writer that waits for another, or for itself, may be what that one waits for.
            // Returning Deadlock when a worker drops a trace and immediately reopens the same
            // file before its worker exits is the deliberate price of never blocking worker threads.
            if WORKER.get() {
                return Err(io::Error::new(io::ErrorKind::Deadlock, "a closing speculation trace opened by a trace writer"));
            }
            // Its last records may open traces themselves. Meanwhile another thread may install the new writer.
            let writer = Arc::clone(&entry.writer);
            drop(writers);
            // If the last handle just dropped, we may reach shutdown ahead of `Lease::drop`.
            let _ = writer.shutdown();
        };
        let (sender, receiver) = mpsc::sync_channel::<Job>(CAPACITY);
        let writer = Arc::new(Writer {
            closed: AtomicBool::new(false),
            sender: Mutex::new(Some(sender)),
            thread: Mutex::new(None),
        });
        let worker_writer = Arc::downgrade(&writer);
        let thread = std::thread::Builder::new().name("speculation-trace".into()).spawn(move || {
            WORKER.set(true);
            let _exit = WorkerExit { id, writer: worker_writer };
            write_records(file, receiver)
        })?;
        *writer.thread.lock().unwrap_or_else(|p| p.into_inner()) = Some(thread);
        let lease = Arc::new(Lease { writer: Arc::clone(&writer) });
        let replaced = writers.insert(id, Entry { lease: Arc::downgrade(&lease), writer });
        drop(writers);
        debug_assert!(replaced.is_none());
        drop(replaced);
        Ok(Self(lease))
    }

    pub fn write<T: serde::Serialize + Send + 'static>(&self, record: T) -> io::Result<()> {
        self.defer(move || serde_json::to_value(record).map_err(io::Error::other))
    }

    pub fn defer(&self, record: impl FnOnce() -> io::Result<serde_json::Value> + Send + 'static) -> io::Result<()> {
        let sender = self.0.writer.sender.lock()
            .map_err(|_| io::Error::other("speculation trace sender poisoned"))?
            .as_ref()
            .ok_or_else(|| io::Error::other("speculation trace closed"))?
            .clone();
        sender.send(Box::new(record)).map_err(|_| io::Error::other("speculation trace writer stopped"))
    }
}

fn write_records(file: File, receiver: mpsc::Receiver<Job>) -> io::Result<()> {
    let mut writer = BufWriter::with_capacity(256 << 10, file);
    let mut error = None;
    // Continue draining after an error, releasing producers and reporting failure on join.
    for record in receiver {
        if error.is_some() { continue; }
        let result = record().and_then(|value| {
            serde_json::to_writer(&mut writer, &value).map_err(io::Error::other)?;
            writer.write_all(b"\n")
        });
        if let Err(failed) = result { tracing::warn!(%failed, "speculation trace write failed"); error = Some(failed); }
    }
    if let Err(failed) = writer.flush() {
        if error.is_none() {
            tracing::warn!(%failed, "speculation trace flush failed");
            error = Some(failed);
        }
    }
    error.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "CPU speculation trace round microbenchmark; run explicitly with --nocapture"]
    fn round_capture_microseconds() {
        // Five JSON records matching MiMo's measured 57/16/2.5/2.2/0.3 KB mix.
        let payloads: Vec<_> = [57_000, 16_000, 2_500, 2_200, 300].into_iter()
            .map(|bytes| vec![12345u32; bytes / 6]).collect();
        let repeats = 200;
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            for (kind, tokens) in payloads.iter().enumerate() {
                let value = serde_json::json!({"kind": kind, "tokens": tokens});
                std::hint::black_box(serde_json::to_vec(&value).unwrap());
            }
        }
        let before = start.elapsed().as_secs_f64() * 1e6 / repeats as f64;
        let directory = tempfile::tempdir().unwrap();
        let trace = Trace::open_path(&directory.path().join("trace.jsonl")).unwrap();
        let mut cost = std::time::Duration::ZERO;
        for _ in 0..repeats {
            let start = std::time::Instant::now();
            for (kind, tokens) in payloads.iter().enumerate() {
                trace.write(record! { kind: kind, tokens: tokens.clone() }).unwrap();
            }
            cost += start.elapsed();
            // Outside timing: do not include artificial writer saturation in caller cost.
            let (done, wait) = mpsc::channel();
            trace.defer(move || { done.send(()).unwrap(); Ok(serde_json::Value::Null) }).unwrap();
            wait.recv().unwrap();
        }
        drop(trace);
        println!("speculation trace 78 KB / 5 records: legacy {:.1} us -> typed copy+send {:.1} us ({} iterations, no legacy filesystem)",
            before, cost.as_secs_f64() * 1e6 / repeats as f64, repeats);
    }

    #[test]
    fn full_channel_blocks_instead_of_losing_records() {
        let directory = tempfile::tempdir().unwrap();
        let trace = Trace::open_path(&directory.path().join("trace.jsonl")).unwrap();
        let (entered, started) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        trace.defer(move || { entered.send(()).unwrap(); wait.recv().unwrap(); Ok(serde_json::Value::Null) }).unwrap();
        started.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        for n in 0..CAPACITY { trace.write(record! { record: n }).unwrap(); }
        let (done, completed) = mpsc::channel();
        let other = trace.clone();
        let producer = std::thread::spawn(move || { other.write(record! { last: true }).unwrap(); done.send(()).unwrap(); });
        assert!(completed.recv_timeout(std::time::Duration::from_millis(10)).is_err());
        release.send(()).unwrap();
        completed.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        producer.join().unwrap();
        drop(trace);
        let text = std::fs::read_to_string(directory.path().join("trace.jsonl")).unwrap();
        assert_eq!(text.lines().count(), CAPACITY + 2);
        assert_eq!(text.lines().last(), Some("{\"last\":true}"));
    }

    #[test]
    fn concurrent_producers_keep_order_and_every_complete_record_on_drop() {
        const PRODUCERS: usize = 8;
        const RECORDS: usize = 128;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        let owner = Trace::open_path(&path).unwrap();
        let symlink = directory.path().join("symlink.jsonl");
        std::os::unix::fs::symlink(&path, &symlink).unwrap();
        let hardlink = directory.path().join("hardlink.jsonl");
        std::fs::hard_link(&path, &hardlink).unwrap();
        std::thread::scope(|scope| {
            for producer in 0..PRODUCERS {
                let path = match producer % 3 { 0 => &path, 1 => &symlink, _ => &hardlink };
                let owner = &owner;
                scope.spawn(move || {
                    let writer = Trace::open_path(path).unwrap();
                    assert!(Arc::ptr_eq(&owner.0, &writer.0));
                    for record in 0..RECORDS {
                        writer.write(record! { producer: producer, record: record,
                            routes: vec![producer; if producer % 2 == 0 { 12_000 } else { 4 }],
                            text: "escaped\nnewline\"quote" }).unwrap();
                    }
                });
            }
        });
        drop(owner);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.last(), Some(&b'\n'));
        let mut next = [0; PRODUCERS];
        for line in std::str::from_utf8(&bytes).unwrap().lines() {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let producer = value["producer"].as_u64().unwrap() as usize;
            assert_eq!(value["record"], next[producer]);
            next[producer] += 1;
            assert_eq!(value["routes"].as_array().unwrap().len(), if producer % 2 == 0 { 12_000 } else { 4 });
            assert_eq!(value["text"], "escaped\nnewline\"quote");
        }
        assert_eq!(next, [RECORDS; PRODUCERS]);
    }

    #[test]
    fn writer_builds_json_off_producer_and_explicit_shutdown_joins() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        let trace = Trace::open_path(&path).unwrap();
        let producer = std::thread::current().id();
        trace.defer(move || {
            assert_ne!(std::thread::current().id(), producer);
            Ok(serde_json::json!({"last": true}))
        }).unwrap();
        trace.0.writer.shutdown().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{\"last\":true}\n");
        assert!(trace.write(record! { last: false }).is_err());
    }

    #[test]
    fn a_closed_writer_isnt_handed_out_again() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        let closed = Trace::open_path(&path).unwrap();
        let metadata = File::open(&path).unwrap().metadata().unwrap();
        let id = (metadata.dev(), metadata.ino());
        closed.close_for_test().unwrap();
        assert!(!WRITERS.get().unwrap().lock().unwrap().contains_key(&id), "closed writer left in registry");
        let trace = Trace::open_path(&path).unwrap();
        assert!(!Arc::ptr_eq(&closed.0, &trace.0));
        trace.write(record! { kept: true }).unwrap();
        assert!(Arc::ptr_eq(&trace.0, &Trace::open_path(&path).unwrap().0), "an open writer is shared");
        trace.close_for_test().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{\"kept\":true}\n");
    }

    #[test]
    fn the_last_records_of_a_closed_writer_may_open_traces() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let (path, other) = (directory.path().join("trace.jsonl"), directory.path().join("other.jsonl"));
        let old = Trace::open_path(&path).unwrap();
        let (release, wait) = mpsc::channel();
        let (opened, result) = mpsc::channel();
        let (own, another) = (path.clone(), other.clone());
        old.defer(move || {
            wait.recv().unwrap();
            let own = Trace::open_path(&own).map(drop).map_err(|error| error.kind());
            Trace::open_path(&another)?.write(record! { from: "the old writer" })?;
            opened.send(own).unwrap();
            Ok(serde_json::json!({"old": true}))
        }).unwrap();
        // Threads that nobody joins, so that a deadlock fails the test instead of hanging it.
        let closing = old.clone();
        let (closed, done) = mpsc::channel();
        std::thread::spawn(move || closed.send(closing.close_for_test()).unwrap());
        let start = std::time::Instant::now();
        while !old.0.writer.closed() { assert!(start.elapsed() < WAIT); std::thread::yield_now(); }
        let (open, new) = mpsc::channel();
        for _ in 0..2 {
            let (open, path) = (open.clone(), path.clone());
            std::thread::spawn(move || open.send(Trace::open_path(&path)).unwrap());
        }
        // Both have found the old writer, beside the lease and registry here: they wait for its last record.
        while Arc::strong_count(&old.0.writer) < 4 {
            assert!(start.elapsed() < WAIT, "one waits with the registry locked");
            std::thread::yield_now();
        }
        release.send(()).unwrap();
        let own = result.recv_timeout(WAIT).expect("the old writer waits for a thread that waits for it");
        assert_eq!(own, Err(io::ErrorKind::Deadlock), "its own file");
        done.recv_timeout(WAIT).unwrap().unwrap();
        let [first, second] = [(); 2].map(|()| new.recv_timeout(WAIT).unwrap().unwrap());
        assert!(Arc::ptr_eq(&first.0, &second.0) && !Arc::ptr_eq(&first.0, &old.0), "one new writer for both");
        first.write(record! { new: true }).unwrap();
        first.close_for_test().unwrap();
        // `other` was dropped from `old`'s worker thread; opening and dropping it drains its writer.
        drop(Trace::open_path(&other).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"old\":true}\n{\"new\":true}\n");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "{\"from\":\"the old writer\"}\n");
    }

    #[test]
    fn closing_writers_that_open_each_others_file_end() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let paths = ["a.jsonl", "b.jsonl"].map(|name| directory.path().join(name));
        let traces = paths.each_ref().map(|path| Trace::open_path(path).unwrap());
        // The last records start when both writers are closing, and end when both have tried the other file.
        let (start, tried) = (Arc::new(std::sync::Barrier::new(3)), Arc::new(std::sync::Barrier::new(2)));
        let (opened, results) = mpsc::channel();
        let (closed, done) = mpsc::channel();
        for (trace, other) in traces.iter().zip([&paths[1], &paths[0]]) {
            let (start, tried, opened, other) = (start.clone(), tried.clone(), opened.clone(), other.clone());
            trace.defer(move || {
                start.wait();
                opened.send(Trace::open_path(&other).map(drop).map_err(|error| error.kind())).unwrap();
                tried.wait();
                Ok(serde_json::json!({"last": true}))
            }).unwrap();
            // Nobody joins these threads, so that a deadlock fails the test instead of hanging it.
            let (closing, closed) = (trace.clone(), closed.clone());
            std::thread::spawn(move || closed.send(closing.close_for_test()).unwrap());
        }
        let since = std::time::Instant::now();
        while !traces.iter().all(|trace| trace.0.writer.closed()) { assert!(since.elapsed() < WAIT); std::thread::yield_now(); }
        start.wait();
        for _ in 0..2 {
            assert_eq!(results.recv_timeout(WAIT).expect("two writers wait for each other"), Err(io::ErrorKind::Deadlock));
        }
        for _ in 0..2 { done.recv_timeout(WAIT).unwrap().unwrap(); }
        for path in &paths { assert_eq!(std::fs::read_to_string(path).unwrap(), "{\"last\":true}\n"); }
    }

    #[test]
    fn dropping_the_last_handle_hands_the_file_to_the_next_writer_without_overlap() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let (path, other) = (directory.path().join("trace.jsonl"), directory.path().join("other.jsonl"));
        let old = Trace::open_path(&path).unwrap();
        let old_lease = Arc::downgrade(&old.0);
        let old_writer = Arc::downgrade(&old.0.writer);

        let (entered, running) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (opened, worker_result) = mpsc::channel();
        let (own, another) = (path.clone(), other.clone());
        old.defer(move || {
            entered.send(()).unwrap();
            wait.recv().unwrap();
            let own = Trace::open_path(&own).map(drop).map_err(|error| error.kind());
            Trace::open_path(&another)?.write(record! { from: "dropping writer" })?;
            opened.send(own).unwrap();
            Ok(serde_json::json!({"writer": "old"}))
        }).unwrap();
        running.recv_timeout(WAIT).unwrap();

        let (dropped, drop_done) = mpsc::channel();
        std::thread::spawn(move || {
            drop(old);
            dropped.send(()).unwrap();
        });
        let start = std::time::Instant::now();
        while old_lease.strong_count() > 0 {
            assert!(start.elapsed() < WAIT);
            std::thread::yield_now();
        }

        let (reopen_tx, reopened) = mpsc::channel();
        for _ in 0..2 {
            let (reopen_tx, path) = (reopen_tx.clone(), path.clone());
            std::thread::spawn(move || reopen_tx.send(Trace::open_path(&path)).unwrap());
        }
        // Both reopeners must find the dropping writer and wait outside the registry lock,
        // never returning a second live writer while the old worker is still active.
        while old_writer.strong_count() < 4 {
            assert!(reopened.try_recv().is_err(), "a second writer opened while the old one was still running");
            assert!(start.elapsed() < WAIT, "one waits with the registry locked");
            std::thread::yield_now();
        }
        assert!(reopened.try_recv().is_err(), "a second writer opened before the old writer finished");

        release.send(()).unwrap();
        let own = worker_result.recv_timeout(WAIT).expect("the dropping writer waits for a thread that waits for it");
        assert_eq!(own, Err(io::ErrorKind::Deadlock), "its own dropping file");
        drop_done.recv_timeout(WAIT).unwrap();

        let [first, second] = [(); 2].map(|()| reopened.recv_timeout(WAIT).unwrap().unwrap());
        assert!(Arc::ptr_eq(&first.0, &second.0), "one new writer for both reopeners");
        first.write(record! { writer: "new" }).unwrap();
        drop(second);
        drop(first);
        drop(Trace::open_path(&other).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"writer\":\"old\"}\n{\"writer\":\"new\"}\n");
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "{\"from\":\"dropping writer\"}\n");
    }

    #[test]
    fn dropping_writers_that_open_each_others_file_end() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let paths = ["a.jsonl", "b.jsonl"].map(|name| directory.path().join(name));
        let traces = paths.each_ref().map(|path| Trace::open_path(path).unwrap());
        let leases = traces.each_ref().map(|trace| Arc::downgrade(&trace.0));
        let (start, tried) = (Arc::new(std::sync::Barrier::new(3)), Arc::new(std::sync::Barrier::new(2)));
        let (opened, results) = mpsc::channel();
        let (dropped, done) = mpsc::channel();
        for (trace, other) in traces.into_iter().zip([&paths[1], &paths[0]]) {
            let (start, tried, opened, other) = (start.clone(), tried.clone(), opened.clone(), other.clone());
            trace.defer(move || {
                start.wait();
                opened.send(Trace::open_path(&other).map(drop).map_err(|error| error.kind())).unwrap();
                tried.wait();
                Ok(serde_json::json!({"last": true}))
            }).unwrap();
            let dropped = dropped.clone();
            std::thread::spawn(move || {
                drop(trace);
                dropped.send(()).unwrap();
            });
        }
        let since = std::time::Instant::now();
        while !leases.iter().all(|lease| lease.strong_count() == 0) {
            assert!(since.elapsed() < WAIT);
            std::thread::yield_now();
        }
        start.wait();
        for _ in 0..2 {
            assert_eq!(
                results.recv_timeout(WAIT).expect("two dropping writers wait for each other"),
                Err(io::ErrorKind::Deadlock),
            );
        }
        for _ in 0..2 { done.recv_timeout(WAIT).unwrap(); }
        for path in &paths { assert_eq!(std::fs::read_to_string(path).unwrap(), "{\"last\":true}\n"); }
    }

    #[test]
    fn workers_dropping_each_others_last_handle_and_their_own_end() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let paths = ["a.jsonl", "b.jsonl", "c.jsonl"].map(|name| directory.path().join(name));
        let [a, b, c] = paths.each_ref().map(|path| Trace::open_path(path).unwrap());
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let (done_tx, done_rx) = mpsc::channel();

        let (b_in_a, a_in_b, c_in_c) = (b.clone(), a.clone(), c.clone());
        for (trace, held, label) in [(&a, b_in_a, "a"), (&b, a_in_b, "b"), (&c, c_in_c, "c")] {
            let (barrier, done_tx) = (Arc::clone(&barrier), done_tx.clone());
            trace.defer(move || {
                barrier.wait();
                drop(held);
                done_tx.send(label).unwrap();
                Ok(serde_json::json!({"from": label}))
            }).unwrap();
        }
        // Drop outer handles first so the worker closures hold the sole remaining handles.
        drop((a, b, c));
        barrier.wait();
        let mut finished = Vec::new();
        for _ in 0..3 {
            finished.push(done_rx.recv_timeout(WAIT).expect("workers deadlocked dropping last trace handles"));
        }
        finished.sort_unstable();
        assert_eq!(finished, ["a", "b", "c"]);
        for (path, label) in paths.iter().zip(["a", "b", "c"]) {
            // Reopening on this non-worker thread waits for each worker-closed trace to finish flushing.
            drop(Trace::open_path(path).unwrap());
            assert_eq!(std::fs::read_to_string(path).unwrap(), format!("{{\"from\":\"{label}\"}}\n"));
        }
    }

    #[test]
    fn shutdown_drains_traces_opened_by_a_closing_worker() {
        const CHILD: &str = "CUTEAFD_TEST_SHUTDOWN_CASCADING_TRACE";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "shared::speculation_trace::tests::shutdown_drains_traces_opened_by_a_closing_worker"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}{stderr}");
            return;
        }
        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let directory = tempfile::tempdir().unwrap();
        let (a_path, c_path) = (directory.path().join("a.jsonl"), directory.path().join("c.jsonl"));
        let a = Trace::open_path(&a_path).unwrap();
        let (a_release, a_wait) = mpsc::channel();
        let (c_entered_tx, c_entered) = mpsc::channel();
        let (c_release, c_wait) = mpsc::channel();
        let c_in_a = c_path.clone();
        a.defer(move || {
            a_wait.recv().unwrap();
            let c = Trace::open_path(&c_in_a)?;
            c.defer(move || {
                c_entered_tx.send(()).unwrap();
                c_wait.recv().unwrap();
                Ok(serde_json::json!({"from": "c"}))
            })?;
            drop(c);
            Ok(serde_json::json!({"from": "a"}))
        }).unwrap();

        let (shutdown_done_tx, shutdown_done) = mpsc::channel();
        std::thread::spawn(move || {
            super::shutdown();
            shutdown_done_tx.send(()).unwrap();
        });
        let start = std::time::Instant::now();
        while !a.0.writer.closed() {
            assert!(start.elapsed() < WAIT);
            std::thread::yield_now();
        }
        // `shutdown()` has already picked `a` and is joining its worker; now let `a` open, write,
        // and drop `c` inside `a`'s worker while `c`'s worker stays blocked on `c_wait`.
        a_release.send(()).unwrap();
        c_entered.recv_timeout(WAIT).unwrap();
        // Wait until `a`'s worker exited (`WorkerExit` removed `a`) and `shutdown()` released `a`.
        while Arc::strong_count(&a.0.writer) > 1 {
            assert!(start.elapsed() < WAIT);
            std::thread::yield_now();
        }
        // `c` is still blocked on `c_wait`, so `shutdown()` must still be waiting for `c`.
        assert!(
            shutdown_done.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
            "shutdown returned before worker-opened trace C finished draining (c={:?})",
            std::fs::read_to_string(&c_path),
        );
        c_release.send(()).unwrap();
        shutdown_done.recv_timeout(WAIT).unwrap();
        // Immediately upon `shutdown()` returning, both A and cascading trace C are flushed on disk.
        assert_eq!(std::fs::read_to_string(&a_path).unwrap(), "{\"from\":\"a\"}\n");
        assert_eq!(std::fs::read_to_string(&c_path).unwrap(), "{\"from\":\"c\"}\n");
        drop(a);
    }

    #[test]
    fn final_flush_failure_is_logged_when_dropped_in_worker_and_returned_without_double_log() {
        const CHILD: &str = "CUTEAFD_TEST_FLUSH_FAILURE_LOGGED";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "shared::speculation_trace::tests::final_flush_failure_is_logged_when_dropped_in_worker_and_returned_without_double_log",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}{stderr}");
            return;
        }
        use std::collections::BTreeMap;
        use tracing::{
            field::{Field, Visit},
            span::{Attributes, Id, Record},
            Event, Level, Metadata, Subscriber,
        };
        struct Capture(Arc<Mutex<Vec<(Level, BTreeMap<String, String>)>>>);
        struct Fields<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Fields<'_> {
            fn record_str(&mut self, f: &Field, v: &str) {
                self.0.insert(f.name().into(), v.into());
            }
            fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
                self.0.insert(f.name().into(), format!("{v:?}"));
            }
        }
        impl Subscriber for Capture {
            fn enabled(&self, _: &Metadata<'_>) -> bool { true }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, ev: &Event<'_>) {
                let mut map = BTreeMap::new();
                ev.record(&mut Fields(&mut map));
                self.0.lock().unwrap().push((*ev.metadata().level(), map));
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        const WAIT: std::time::Duration = std::time::Duration::from_secs(30);
        let events = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::set_global_default(Capture(Arc::clone(&events))).unwrap();

        let full = Path::new("/dev/full");
        let full_meta = File::open(full).unwrap().metadata().unwrap();
        let full_id = (full_meta.dev(), full_meta.ino());

        // 1. Worker opens `/dev/full`, buffers a small record (<256 KiB so only the final
        //    `writer.flush()` fails with ENOSPC), and drops the last handle inside the worker
        //    so nobody calls `join()`. The worker must still log the final flush warning.
        let directory = tempfile::tempdir().unwrap();
        let outer = Trace::open_path(&directory.path().join("outer.jsonl")).unwrap();
        outer.defer(move || {
            let failing = Trace::open_path(Path::new("/dev/full"))?;
            failing.write(record! { buffered_until_flush: true })?;
            drop(failing);
            Ok(serde_json::json!({"outer": true}))
        }).unwrap();
        drop(outer);
        // Wait for `/dev/full`'s worker to finish flushing and remove itself via `WorkerExit`
        // (without calling `shutdown()` or joining it from this thread).
        let start = std::time::Instant::now();
        while WRITERS.get().unwrap().lock().unwrap().contains_key(&full_id) {
            assert!(start.elapsed() < WAIT, "/dev/full worker did not exit");
            std::thread::yield_now();
        }
        {
            let mut logged = events.lock().unwrap();
            assert_eq!(logged.len(), 1, "expected exactly 1 warning, got {logged:?}");
            assert_eq!(logged[0].0, Level::WARN);
            assert_eq!(logged[0].1.get("message").map(String::as_str), Some("speculation trace flush failed"));
            assert!(logged[0].1.contains_key("failed"), "missing failed field: {:?}", logged[0].1);
            logged.clear();
        }

        // 2. Non-worker explicit close still returns the flush `io::Error` and logs once.
        let explicit = Trace::open_path(full).unwrap();
        explicit.write(record! { buffered_until_flush: true }).unwrap();
        let err = explicit.close_for_test().unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::ENOSPC));
        drop(explicit);
        {
            let mut logged = events.lock().unwrap();
            assert_eq!(logged.len(), 1, "expected single warning on close_for_test, got {logged:?}");
            assert_eq!(logged[0].1.get("message").map(String::as_str), Some("speculation trace flush failed"));
            logged.clear();
        }

        // 3. Non-worker drop also logs exactly once (no double-logging).
        let dropped = Trace::open_path(full).unwrap();
        dropped.write(record! { buffered_until_flush: true }).unwrap();
        drop(dropped);
        {
            let logged = events.lock().unwrap();
            assert_eq!(logged.len(), 1, "expected single warning on non-worker drop, got {logged:?}");
            assert_eq!(logged[0].1.get("message").map(String::as_str), Some("speculation trace flush failed"));
        }
    }
}
