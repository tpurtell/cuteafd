//! One bounded, buffered append owner per file, shared by every producer.
use anyhow::{Context, Result};
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex, OnceLock, TryLockError, Weak};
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
type Writers = HashMap<FileId, Weak<Writer>>;
static WRITERS: OnceLock<Mutex<Writers>> = OnceLock::new();
thread_local! {
    /// Whether this thread writes a trace.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone)]
pub struct Trace(Arc<Writer>);
struct Writer {
    sender: Mutex<Option<mpsc::SyncSender<Job>>>,
    thread: Mutex<Option<JoinHandle<io::Result<()>>>>,
}

impl Writer {
    fn closed(&self) -> bool { self.sender.lock().unwrap_or_else(|p| p.into_inner()).is_none() }
    /// Closed, and its thread has ended. A shutdown holds `thread` for as long as it waits.
    fn drained(&self) -> bool {
        self.closed() && match self.thread.try_lock() {
            Ok(thread) => thread.is_none(),
            Err(TryLockError::Poisoned(p)) => p.into_inner().is_none(),
            Err(TryLockError::WouldBlock) => false,
        }
    }
    fn shutdown(&self) -> io::Result<()> {
        // Serialize shutdowns as well as sends; never join while holding sender.
        let mut thread = self.thread.lock().unwrap_or_else(|p| p.into_inner());
        self.sender.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(thread) = thread.take() {
            thread.join().map_err(|_| io::Error::other("speculation trace writer panicked"))??;
        }
        Ok(())
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() { tracing::warn!(%error, "speculation trace drain failed"); }
    }
}

pub fn shutdown() {
    let writers: Vec<_> = WRITERS.get_or_init(Mutex::default).lock().unwrap_or_else(|p| p.into_inner())
        .values().filter_map(Weak::upgrade).collect();
    for writer in writers {
        if let Err(error) = writer.shutdown() { tracing::warn!(%error, "speculation trace drain failed"); }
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
    pub fn close_for_test(&self) -> io::Result<()> { self.0.shutdown() }

    pub fn open_path(path: &Path) -> io::Result<Self> {
        let (mut writers, file, id) = loop {
            let writers = WRITERS.get_or_init(Mutex::default).lock()
                .map_err(|_| io::Error::other("speculation trace registry poisoned"))?;
            // Identity also unifies symlinks and hard links. Only this worker writes.
            let file = OpenOptions::new().create(true).append(true).mode(0o600).open(path)?;
            let metadata = file.metadata()?;
            let id = (metadata.dev(), metadata.ino());
            let Some(writer) = writers.get(&id).and_then(Weak::upgrade) else { break (writers, file, id) };
            if !writer.closed() { return Ok(Self(writer)); }
            // Its file may be gone and the inode in use again. If not, its last records go before the new writer's.
            if writer.drained() { break (writers, file, id); }
            // A writer that waits for another, or for itself, may be what that one waits for.
            if WORKER.get() {
                return Err(io::Error::new(io::ErrorKind::Deadlock, "a closing speculation trace opened by a trace writer"));
            }
            // Its last records may open traces themselves. Meanwhile another thread may install the new writer.
            drop(writers);
            writer.shutdown()?;
        };
        writers.retain(|_, writer| writer.strong_count() != 0);
        let (sender, receiver) = mpsc::sync_channel::<Job>(CAPACITY);
        let thread = std::thread::Builder::new().name("speculation-trace".into()).spawn(move || {
            WORKER.set(true);
            write_records(file, receiver)
        })?;
        let writer = Arc::new(Writer { sender: Mutex::new(Some(sender)), thread: Mutex::new(Some(thread)) });
        writers.insert(id, Arc::downgrade(&writer));
        Ok(Self(writer))
    }

    pub fn write<T: serde::Serialize + Send + 'static>(&self, record: T) -> io::Result<()> {
        self.defer(move || serde_json::to_value(record).map_err(io::Error::other))
    }

    pub fn defer(&self, record: impl FnOnce() -> io::Result<serde_json::Value> + Send + 'static) -> io::Result<()> {
        self.0.sender.lock().map_err(|_| io::Error::other("speculation trace sender poisoned"))?
            .as_ref().ok_or_else(|| io::Error::other("speculation trace closed"))?
            .send(Box::new(record)).map_err(|_| io::Error::other("speculation trace writer stopped"))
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
    writer.flush()?;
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
        trace.0.shutdown().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{\"last\":true}\n");
        assert!(trace.write(record! { last: false }).is_err());
    }

    #[test]
    fn a_closed_writer_isnt_handed_out_again() {
        let directory = tempfile::tempdir().unwrap();
        let closed = Trace::open_path(&directory.path().join("old.jsonl")).unwrap();
        closed.close_for_test().unwrap();
        // The new file has the inode of the deleted one, while somebody still holds its writer.
        let path = directory.path().join("new.jsonl");
        let metadata = File::create(&path).unwrap().metadata().unwrap();
        WRITERS.get().unwrap().lock().unwrap().insert((metadata.dev(), metadata.ino()), Arc::downgrade(&closed.0));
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
        while !old.0.closed() { assert!(start.elapsed() < WAIT); std::thread::yield_now(); }
        let (open, new) = mpsc::channel();
        for _ in 0..2 {
            let (open, path) = (open.clone(), path.clone());
            std::thread::spawn(move || open.send(Trace::open_path(&path)).unwrap());
        }
        // Both have found the old writer, beside its two owners here: they wait for its last record.
        while Arc::strong_count(&old.0) < 4 {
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
        while !traces.iter().all(|trace| trace.0.closed()) { assert!(since.elapsed() < WAIT); std::thread::yield_now(); }
        start.wait();
        for _ in 0..2 {
            assert_eq!(results.recv_timeout(WAIT).expect("two writers wait for each other"), Err(io::ErrorKind::Deadlock));
        }
        for _ in 0..2 { done.recv_timeout(WAIT).unwrap().unwrap(); }
        for path in &paths { assert_eq!(std::fs::read_to_string(path).unwrap(), "{\"last\":true}\n"); }
    }
}
