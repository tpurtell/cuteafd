//! Optional, reusable GPU events for the native expert boundary.
use anyhow::Result;
use cuteafd_ffi::NativeLibrary;
use std::ffi::c_void;

pub struct Event<'a> {
    library: &'a NativeLibrary,
    raw: *mut c_void,
}
impl<'a> Event<'a> {
    fn new(library: &'a NativeLibrary) -> Result<Self> {
        Ok(Self {
            library,
            raw: library.cuda_event_create()?,
        })
    }

    fn ordering(library: &'a NativeLibrary) -> Result<Self> {
        Ok(Self { library, raw: library.cuda_event_create_ordering()? })
    }
}
impl Drop for Event<'_> {
    fn drop(&mut self) {
        if let Err(error) = unsafe { self.library.cuda_event_destroy(self.raw) } {
            tracing::error!(%error, "destroying expert timing event");
        }
    }
}

/// The owner stream's last completed unit end, shared by every adapter that
/// queues on that stream (FP8 weight groups), so the idle gap follows the
/// stream rather than one group's queue.
pub type PaceClock<'a> = std::rc::Rc<std::cell::RefCell<Option<std::rc::Rc<Event<'a>>>>>;

/// One unit's measured pace on its owner stream (#762): busy from its
/// arrival (before its input copies) to its fence, idle from the previous
/// unit's fence on the same stream to its arrival (zero for the stream's
/// first unit, or when it was queued behind its predecessor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitPace { pub busy_us: u32, pub idle_us: u32 }

/// Prefill units: per staging slot an arrival and a fence. A fence is shared
/// with the pace clock, which retains the newest completed one; a slot whose
/// fence the clock still holds takes the spare before it is recorded again.
struct UnitEvents<'a> {
    events: Vec<(Event<'a>, std::rc::Rc<Event<'a>>)>,
    /// Always exactly one spare fence.
    spare: std::rc::Rc<Event<'a>>,
    /// Slot whose arrival was recorded and whose fence is not yet queued.
    arrived: Option<usize>,
    clock: PaceClock<'a>,
}

enum Completion<'a> {
    SingleFlight(*mut c_void),
    UnitEvents(UnitEvents<'a>),
}

/// Decode has one retained unit, so stream idleness is its completion fence
/// (decode owners report no pace). Prefill retains independent unit fences so
/// an earlier reply need not wait for later work, and records each unit's
/// arrival before its input copies, so its pace is read from the completed
/// events after its fence (no added wait). All events are allocated before
/// serving; hot-path submission never allocates.
pub struct PendingUnits<'a> {
    library: &'a NativeLibrary,
    completion: Completion<'a>,
    slots: usize,
    free: std::collections::VecDeque<usize>,
    reserved: [bool; cuteafd_core::spark_executions::MAX_BUFFERED_PREFILL_UNITS as usize],
    queued: std::collections::VecDeque<(usize, (u64, u32, u32, u64))>,
}
impl<'a> PendingUnits<'a> {
    pub fn new(library: &'a NativeLibrary, capacity: usize) -> Result<Self> {
        Self::for_owner(library, capacity, cuteafd_core::ExecutionOwner::Prefill)
    }

    pub fn for_owner(library: &'a NativeLibrary, capacity: usize,
        owner: cuteafd_core::ExecutionOwner) -> Result<Self> {
        Self::with_clock(library, capacity, owner, Default::default())
    }

    /// A queue whose prefill idle gaps follow `clock` (one per owner stream).
    pub fn with_clock(library: &'a NativeLibrary, capacity: usize, owner: cuteafd_core::ExecutionOwner,
        clock: PaceClock<'a>) -> Result<Self> {
        anyhow::ensure!(
            (1..=cuteafd_core::spark_executions::MAX_BUFFERED_PREFILL_UNITS as usize).contains(&capacity),
            "invalid expert unit queue capacity"
        );
        let completion = match owner {
            cuteafd_core::ExecutionOwner::Decode(_) => {
                anyhow::ensure!(capacity == 1, "decode completion requires a single retained unit");
                Completion::SingleFlight(std::ptr::null_mut())
            },
            cuteafd_core::ExecutionOwner::Prefill => Completion::UnitEvents(UnitEvents {
                events: (0..capacity).map(|_| Ok((Event::new(library)?, std::rc::Rc::new(Event::new(library)?))))
                    .collect::<Result<_>>()?,
                spare: std::rc::Rc::new(Event::new(library)?), arrived: None, clock }),
        };
        Ok(Self { library, completion, slots: capacity,
            free: (0..capacity).collect(), reserved: [false; cuteafd_core::spark_executions::MAX_BUFFERED_PREFILL_UNITS as usize], queued: std::collections::VecDeque::with_capacity(capacity) })
    }
    /// The staging slot the next unit uses.
    pub fn next_slot(&self) -> Result<usize> {
        self.free.front().copied().ok_or_else(|| anyhow::anyhow!("expert unit queue exhausted"))
    }
    pub fn reserve(&mut self) -> Result<usize> {
        let slot = self.free.pop_front().ok_or_else(|| anyhow::anyhow!("expert unit queue exhausted"))?;
        self.reserved[slot] = true;
        Ok(slot)
    }
    pub fn cancel_reserved(&mut self, slot: usize) -> Result<()> {
        anyhow::ensure!(self.reserved.get(slot) == Some(&true), "unit is not staged");
        self.reserved[slot] = false;
        self.free.push_back(slot);
        Ok(())
    }
    /// # Safety
    /// The reserved slot and stream remain live through record_reserved/pop.
    pub unsafe fn arrive_reserved(&mut self, slot: usize, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(self.reserved.get(slot) == Some(&true), "unit is not staged");
        let Completion::UnitEvents(units) = &self.completion else { anyhow::bail!("decode cannot stage"); };
        // SAFETY: the reservation exclusively owns this event.
        unsafe { self.library.cuda_event_record(units.events[slot].0.raw, stream) }
    }
    /// # Safety
    /// Called only after the shared launch on its stream. The staged slot is
    /// retained until this member fence; cancellation is no longer permitted.
    pub unsafe fn record_reserved(&mut self, slot: usize, identity: (u64, u32, u32, u64),
        stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(self.reserved.get(slot) == Some(&true), "unit is not staged");
        let Completion::UnitEvents(units) = &mut self.completion else {
            anyhow::bail!("decode cannot stage units");
        };
        if std::rc::Rc::strong_count(&units.events[slot].1) > 1 {
            std::mem::swap(&mut units.events[slot].1, &mut units.spare);
        }
        // SAFETY: the reserved slot owns both events until publication.
        unsafe {
            self.library.cuda_event_record(units.events[slot].1.raw, stream)?;
        }
        self.reserved[slot] = false;
        self.queued.push_back((slot, identity));
        Ok(())
    }
    pub fn is_empty(&self) -> bool { self.queued.is_empty() && !self.reserved.contains(&true) }
    pub fn len(&self) -> usize { self.queued.len() }
    pub fn slots(&self) -> usize {
        debug_assert_eq!(
            self.slots,
            self.free.len()
                + self.queued.len()
                + self.reserved.iter().filter(|&&reserved| reserved).count()
        );
        self.slots
    }
    /// Marks the next prefill unit's arrival on `stream`, before its input
    /// copies (decode: nothing).
    /// # Safety
    /// `stream` is the owner stream the unit's fence is later recorded on.
    pub unsafe fn arrive(&mut self, stream: *mut c_void) -> Result<()> {
        let slot = self.next_slot()?;
        if let Completion::UnitEvents(units) = &mut self.completion {
            // SAFETY: this slot's events are exclusively reserved until the unit is popped.
            unsafe { self.library.cuda_event_record(units.events[slot].0.raw, stream)?; }
            units.arrived = Some(slot);
        }
        Ok(())
    }
    /// # Safety
    /// The stream and every borrowed request/reply owner remain live until pop.
    pub unsafe fn record(&mut self, identity: (u64, u32, u32, u64), stream: *mut c_void) -> Result<()> {
        let slot = self.next_slot()?;
        match &mut self.completion {
            Completion::SingleFlight(owner_stream) => *owner_stream = stream,
            Completion::UnitEvents(units) => {
                anyhow::ensure!(units.arrived.take() == Some(slot), "expert unit fence without its arrival");
                // The clock may still hold this slot's previous fence (it is the
                // stream's newest completed end): give the slot the spare instead.
                if std::rc::Rc::strong_count(&units.events[slot].1) > 1 {
                    std::mem::swap(&mut units.events[slot].1, &mut units.spare);
                }
                // SAFETY: this event is exclusively reserved until the unit is popped.
                unsafe { self.library.cuda_event_record(units.events[slot].1.raw, stream)?; }
            },
        }
        self.free.pop_front();
        self.queued.push_back((slot, identity));
        Ok(())
    }
    pub fn ready(&self) -> Result<bool> {
        let Some((slot, _)) = self.queued.front() else { return Ok(!self.reserved.contains(&true)) };
        // SAFETY: the queued unit retains its owner stream or exclusive event.
        unsafe { match &self.completion {
            Completion::SingleFlight(stream) => self.library.cuda_stream_query(*stream),
            Completion::UnitEvents(units) => self.library.cuda_event_query(units.events[*slot].1.raw),
        } }
    }
    /// The oldest unit's FIFO slot, identity, and measured pace (decode: zero),
    /// once its fence completed. Callers with per-slot completion state (such as
    /// checked partial-epilogue readback) inspect the returned slot before publishing.
    pub fn pop_with_slot(&mut self) -> Result<Option<(usize, (u64, u32, u32, u64), UnitPace)>> {
        anyhow::ensure!(self.ready()?, "expert unit completed before its fence");
        let Some((slot, identity)) = self.queued.pop_front() else { return Ok(None) };
        let pace = match &self.completion {
            Completion::SingleFlight(_) => UnitPace { busy_us: 0, idle_us: 0 },
            Completion::UnitEvents(units) => {
                let (arrived, end) = &units.events[slot];
                let elapsed_us = |from: *mut c_void, to: *mut c_void| -> Result<u32> {
                    // SAFETY: both events were recorded on this owner stream and have
                    // completed: the fence is ready and every earlier record precedes it.
                    let ms = unsafe { self.library.cuda_event_elapsed_ms(from, to)? };
                    Ok((f64::from(ms).max(0.0) * 1000.0).min(f64::from(u32::MAX)) as u32)
                };
                let busy_us = elapsed_us(arrived.raw, end.raw)?;
                let idle_us = match units.clock.borrow().as_ref() {
                    Some(previous) => elapsed_us(previous.raw, arrived.raw)?,
                    None => 0,
                };
                *units.clock.borrow_mut() = Some(end.clone());
                UnitPace { busy_us, idle_us }
            }
        };
        self.free.push_back(slot);
        Ok(Some((slot, identity, pace)))
    }
    /// The oldest unit's identity and measured pace (decode: zero), once its fence completed.
    pub fn pop(&mut self) -> Result<Option<((u64, u32, u32, u64), UnitPace)>> {
        Ok(self.pop_with_slot()?.map(|(_, identity, pace)| (identity, pace)))
    }
}

pub(in crate::shared::experts) fn safe_host(host: &str) -> String {
    let name: String = host.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
        c
    } else { '_' }).collect();
    if name.is_empty() { "unknown".into() } else { name }
}

fn enabled(value: Option<&str>) -> bool { value == Some("1") }

#[derive(serde::Serialize)]
struct WorkerSample<'a> {
    event: &'static str,
    host: &'a str,
    rank: usize,
    request_id: u64,
    layer: u32,
    rows: u32,
    executor_id: u64,
    format: &'a str,
    completed_unix_ns: u64,
    compute_us: f32,
    previous_request_id: Option<u64>,
    previous_layer: Option<u32>,
    gpu_gap_us: Option<f32>,
}
impl WorkerSample<'_> {
    fn line(&self) -> Result<Vec<u8>> {
        let mut line = serde_json::to_vec(self)?;
        line.push(b'\n');
        Ok(line)
    }
}

/// Lines that can wait for the file, far more than the units of one write-back. A longer hold drops lines.
const WAITING_LINES: usize = 16_384;

type SharedWriter = std::rc::Rc<std::cell::RefCell<LineWriter>>;
thread_local! {
    /// The owner thread's open timing files. Its executions (decode lanes, prefill) append to one file, and one
    /// writer keeps their lines in the order of publication.
    static TIMING_FILES: std::cell::RefCell<std::collections::HashMap<std::path::PathBuf,
        std::rc::Weak<std::cell::RefCell<LineWriter>>>> = Default::default();
}

/// Writes lines in order on a thread of its own (#1703). The owner thread posts the replies, and an append
/// can block for tens of milliseconds while the kernel writes the file back.
struct LineWriter {
    /// Dropped first, it ends the thread after the last line.
    lines: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    /// Lines left out because the queue was full.
    dropped: std::sync::Arc<std::sync::atomic::AtomicU64>,
    thread: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}
impl LineWriter {
    /// The writer of `path`, shared by every execution of this owner thread. The last one to go finishes the file.
    fn append_to(path: std::path::PathBuf) -> Result<SharedWriter> {
        TIMING_FILES.with_borrow_mut(|files| {
            if let Some(open) = files.get(&path).and_then(std::rc::Weak::upgrade) { return Ok(open); }
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
            let writer = std::rc::Rc::new(std::cell::RefCell::new(Self::start(file, WAITING_LINES)?));
            files.insert(path, std::rc::Rc::downgrade(&writer));
            Ok(writer)
        })
    }

    fn start(output: impl std::io::Write + Send + 'static, waiting: usize) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        let (lines, arriving) = std::sync::mpsc::sync_channel::<Vec<u8>>(waiting);
        let dropped = std::sync::Arc::new(AtomicU64::new(0));
        let left_out = dropped.clone();
        let thread = std::thread::Builder::new().name("expert-timing".into()).spawn(move || {
            use std::io::Write;
            let mut output = std::io::BufWriter::new(output);
            let mut reported = 0;
            while let Ok(first) = arriving.recv() {
                output.write_all(&first)?;
                for line in arriving.try_iter().take(waiting) { output.write_all(&line)?; }
                output.flush()?;
                let total = left_out.load(Ordering::Relaxed);
                if total > reported {
                    tracing::warn!(dropped = total - reported, total, "the expert timing file lacks lines: its disk fell behind");
                    reported = total;
                }
            }
            Ok(())
        })?;
        Ok(Self { lines: Some(lines), dropped, thread: Some(thread) })
    }

    /// Never waits for the file: a full queue leaves the line out and counts it. Returns the writer's error once it stopped.
    fn send(&mut self, line: Vec<u8>) -> Result<()> {
        use std::sync::mpsc::TrySendError;
        match self.lines.as_ref().map(|lines| lines.try_send(line)) {
            Some(Ok(())) => Ok(()),
            Some(Err(TrySendError::Full(_))) => {
                self.dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Some(Err(TrySendError::Disconnected(_))) | None => {
                self.finish()?;
                anyhow::bail!("the expert timing writer has stopped")
            }
        }
    }

    /// Waits until every queued line is in the file.
    fn finish(&mut self) -> Result<()> {
        drop(self.lines.take());
        match self.thread.take().map(|thread| thread.join()) {
            Some(Ok(written)) => written.map_err(|error| anyhow::anyhow!("writing the expert timing file: {error}")),
            Some(Err(_)) => anyhow::bail!("the expert timing writer panicked"),
            None => Ok(()),
        }
    }
}
impl Drop for LineWriter {
    fn drop(&mut self) {
        if let Err(error) = self.finish() { tracing::error!(%error, "the expert timing file is incomplete"); }
    }
}

struct WorkerSpans<'a> {
    free: std::collections::VecDeque<usize>,
    recording: Option<usize>,
    queued: std::collections::VecDeque<usize>,
    previous_end: Option<std::rc::Rc<Event<'a>>>,
}

/// Startup-only diagnostics shared by every Spark weight format.
/// The measured pipeline includes device routing and output reduction, not host copies.
pub struct WorkerTiming<'a> {
    events: Vec<[std::rc::Rc<Event<'a>>; 2]>,
    state: std::cell::RefCell<WorkerSpans<'a>>,
    previous: Option<(u64, u32)>,
    rank: usize,
    host: String,
    output: Option<SharedWriter>,
}
impl<'a> WorkerTiming<'a> {
    pub fn from_env(library: &'a NativeLibrary, rank: usize) -> Result<Option<Self>> {
        if !enabled(std::env::var("CUTEAFD_EXPERT_TIMING").ok().as_deref()) {
            return Ok(None);
        }
        let host = std::env::var("CUTEAFD_PROFILE_HOST").or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "unknown".into());
        let host = safe_host(&host);
        let output = std::env::var_os("CUTEAFD_PROFILE_DIR").map(|directory| {
            let path = std::path::Path::new(&directory).join(format!("expert-timing-{host}-rank{rank}.jsonl"));
            LineWriter::append_to(path)
        }).transpose()?;
        Ok(Some(Self::new(library, rank, host, output)?))
    }

    fn new(library: &'a NativeLibrary, rank: usize, host: String,
        output: Option<SharedWriter>) -> Result<Self> {
        // One extra span retains the preceding end while up to four units queue.
        let count = usize::from(cuteafd_transport::worker_selection::MAX_BUFFERED_PREFILL_UNITS) + 1;
        let events = (0..count).map(|_| Ok([std::rc::Rc::new(Event::new(library)?),
            std::rc::Rc::new(Event::new(library)?)] )).collect::<Result<_>>()?;
        Ok(Self { events, state: std::cell::RefCell::new(WorkerSpans {
            free: (0..count).collect(), recording: None, queued: Default::default(), previous_end: None }),
            previous: None, rank, host, output })
    }

    /// The worker retains its stream and inputs until the existing completion barrier.
    pub unsafe fn record(&self, index: usize, stream: *mut c_void) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let slot = if index == 0 {
            anyhow::ensure!(state.recording.is_none(), "expert timing span already recording");
            let slot = state.free.pop_front().ok_or_else(|| anyhow::anyhow!("expert timing queue exhausted"))?;
            state.recording = Some(slot);
            slot
        } else {
            state.recording.ok_or_else(|| anyhow::anyhow!("expert timing end without start"))?
        };
        let event = &self.events[slot][usize::from(index != 0)];
        // SAFETY: this event pair remains reserved through this unit's publication.
        unsafe { event.library.cuda_event_record(event.raw, stream)?; }
        if index != 0 { state.recording = None; state.queued.push_back(slot); }
        Ok(())
    }

    /// Called after this unit's completion fence; never adds a GPU wait.
    pub unsafe fn publish(&mut self, request_id: u64, layer: u32, rows: u32, executor_id: u64,
        format: &str) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let slot = *state.queued.front().ok_or_else(|| anyhow::anyhow!("no completed expert timing span"))?;
        let [start, end] = &self.events[slot];
        // SAFETY: the caller completed this unit's event, not necessarily its stream.
        let compute_us = unsafe { start.library.cuda_event_elapsed_ms(start.raw, end.raw)? } * 1000.0;
        let gpu_gap_us = state.previous_end.as_ref().map(|previous_end| {
            // SAFETY: both retained records completed before this publication.
            unsafe { start.library.cuda_event_elapsed_ms(previous_end.raw, start.raw) }
                .map(|ms| ms * 1000.0)
        }).transpose()?;
        let unix_ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos().min(u64::MAX as u128) as u64;
        if let Some(output) = &self.output {
            output.borrow_mut().send(WorkerSample { event: "expert_compute", host: &self.host, rank: self.rank,
                request_id, layer, rows, executor_id, format, completed_unix_ns: unix_ns,
                compute_us, previous_request_id: self.previous.map(|p| p.0),
                previous_layer: self.previous.map(|p| p.1), gpu_gap_us }.line()?)?;
        } else {
            tracing::debug!(target: "cuteafd::expert_timing", host=%self.host, rank=self.rank,
                request_id, layer, rows, executor_id, format, compute_us, completed_unix_ns=unix_ns,
                previous_request_id=?self.previous.map(|p| p.0), previous_layer=?self.previous.map(|p| p.1), ?gpu_gap_us,
                "Spark expert compute");
        }
        self.previous = Some((request_id, layer));
        state.previous_end = Some(end.clone());
        state.queued.pop_front();
        state.free.push_back(slot);
        Ok(())
    }
}

#[cfg(test)]
mod worker_tests {
    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn decode_stream_completion_preserves_credit_identity_and_timing_without_unit_events() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_core::ExecutionOwner;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        library.cuda_set_device(7)?;
        fixture.configure_memory(&library, 7, 1 << 20)?;
        fixture.queued_experts(&library)?;
        let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let allocation = crate::shared::memory::DeviceAllocation::new(&library, 1, crate::shared::memory::TEST)?;
        let input = [13u8; 1];
        let mut pending = PendingUnits::for_owner(&library, 1, ExecutionOwner::Decode(1))?;
        assert!(matches!(&pending.completion, Completion::SingleFlight(_)));
        assert!(PendingUnits::for_owner(&library, 2, ExecutionOwner::Decode(0)).is_err());
        let prefill = PendingUnits::for_owner(&library, 1, ExecutionOwner::Prefill)?;
        assert!(matches!(&prefill.completion, Completion::UnitEvents(units) if units.events.len() == 1));
        let path = fixture.directory().join("decode-timing.jsonl");
        let output = LineWriter::append_to(path.clone())?;
        let mut timing = WorkerTiming::new(&library, 0, "fixture".into(), Some(output))?;
        for request_id in 0..3 {
            assert!(pending.ready()? && pending.is_empty());
            // SAFETY: the source, buffers, stream and timing records outlive completion.
            unsafe {
                timing.record(0, stream.raw)?;
                library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                timing.record(1, stream.raw)?;
                pending.record((request_id, 20, 24, 27), stream.raw)?;
            }
            assert_eq!(pending.len(), 1);
            assert!(pending.next_slot().is_err() && !pending.ready()?);
            assert!(pending.pop().is_err());
            fixture.advance_queued_experts(&library, 1)?;
            assert!(pending.ready()?);
            let (identity, pace) = pending.pop()?.unwrap();
            assert_eq!(identity, (request_id, 20, 24, 27));
            // Decode owners report no pace (#762: prefill owner only).
            assert_eq!(pace, UnitPace { busy_us: 0, idle_us: 0 });
            assert_eq!(pending.next_slot()?, 0);
            // SAFETY: the exclusive owner stream is idle after both timing records.
            unsafe { timing.publish(identity.0, identity.1, identity.2, identity.3, "native")?; }
        }
        drop(timing);
        let records = std::fs::read_to_string(path)?.lines().map(serde_json::from_str::<serde_json::Value>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(records.len(), 3);
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record["request_id"], index as u64);
            assert!((record["compute_us"].as_f64().unwrap() - 1.0).abs() < 0.001);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn staged_descriptor_slots_cannot_publish_or_reuse_before_group_fences() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        library.cuda_set_device(7)?;
        fixture.configure_memory(&library, 7, 1 << 20)?;
        fixture.queued_experts(&library)?;
        let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let allocation = crate::shared::memory::DeviceAllocation::new(&library, 1, crate::shared::memory::TEST)?;
        let mut pending = PendingUnits::new(&library, 2)?;
        let first = pending.reserve()?;
        let cancelled = pending.reserve()?;
        assert!(!pending.ready()? && pending.next_slot().is_err());
        assert!(pending.pop().is_err());
        pending.cancel_reserved(cancelled)?;
        assert_eq!(pending.next_slot()?, cancelled);
        let second = pending.reserve()?;
        let input = [42u8];
        // SAFETY: fixture allocations and staging survive all queued copies and fences.
        unsafe {
            pending.arrive_reserved(first, stream.raw)?;
            pending.arrive_reserved(second, stream.raw)?;
            library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
            pending.record_reserved(first, (11, 1, 2752, 0), stream.raw)?;
            pending.record_reserved(second, (12, 1, 2752, 0), stream.raw)?;
        }
        assert!(pending.next_slot().is_err());
        assert!(pending.cancel_reserved(first).is_err());
        assert!(!pending.ready()? && pending.pop().is_err());
        fixture.advance_queued_experts(&library, 1)?;
        assert_eq!(pending.pop()?.unwrap().0.0, 11);
        assert_eq!(pending.pop()?.unwrap().0.0, 12);
        assert_eq!(pending.next_slot()?, first);
        Ok(())
    }

    #[test]
    fn typed_owner_selects_completion_for_every_spark_backend() {
        let local = include_str!("../service/local.rs");
        assert!(local.contains("extent.staging_rows as usize, extent.owner)?"));
        for source in [include_str!("../execution.rs"), include_str!("../exl3/worker.rs")] {
            assert!(source.contains("PendingUnits::for_owner(self.library, units, owner)?"));
        }
        // FP8 weight groups on one owner stream share its pace clock.
        assert!(include_str!("../fp8/worker.rs")
            .contains("PendingUnits::with_clock(self.library, units, owner,\n            self.clock.clone())?"));
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn queued_spans_keep_fifo_identities_and_gpu_gaps_across_event_reuse() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        library.cuda_set_device(7)?;
        fixture.configure_memory(&library, 7, 1 << 20)?;
        fixture.queued_experts(&library)?;
        let path = fixture.directory().join("timing.jsonl");
        let output = LineWriter::append_to(path.clone())?;
        let mut timing = WorkerTiming::new(&library, 0, "fixture".into(), Some(output))?;
        let input = [13u8; 1];
        let allocation = crate::shared::memory::DeviceAllocation::new(&library, 1, crate::shared::memory::TEST)?;
        let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let mut pending = PendingUnits::new(&library, 4)?;
        for round in 0..3 {
            for unit in 0..4 {
                // SAFETY: the source and destination outlive this stream drain.
                unsafe {
                    pending.arrive(stream.raw)?;
                    library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                    timing.record(0, stream.raw)?;
                    library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                    timing.record(1, stream.raw)?;
                    pending.record((round * 4 + unit, 3, 1, 0), stream.raw)?;
                }
            }
            assert_eq!(pending.len(), 4);
            assert!(pending.next_slot().is_err());
            for unit in 0..4 {
                assert!(!pending.ready()?);
                fixture.advance_queued_experts(&library, 2)?;
                let (identity, pace) = pending.pop()?.unwrap();
                assert_eq!(identity.0, round * 4 + unit);
                // Two queued copies per unit, back to back on the stream.
                assert!(pace.busy_us > 0 && pace.idle_us <= pace.busy_us, "{pace:?}");
                // SAFETY: the unit's fence is ready while later spans may be queued.
                unsafe { timing.publish(identity.0, identity.1, identity.2, identity.3, "fp8_moe")?; }
            }
        }
        drop(timing);
        let rows = std::fs::read_to_string(path)?.lines().map(serde_json::from_str::<serde_json::Value>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 12);
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row["request_id"], index as u64);
            assert!((row["compute_us"].as_f64().unwrap() - 1.0).abs() < 0.001);
            if index == 0 { assert!(row["gpu_gap_us"].is_null()); }
            else {
                assert_eq!(row["previous_request_id"], index as u64 - 1);
                assert!((row["gpu_gap_us"].as_f64().unwrap() - 1.0).abs() < 0.001);
            }
        }
        Ok(())
    }

    #[test]
    fn worker_spans_emit_the_same_jsonl_contract_for_all_formats() -> anyhow::Result<()> {
        let mut output = Vec::new();
        for format in ["native", "exl3", "fp8_moe"] {
            output.extend(super::WorkerSample { event: "expert_compute", host: "worker", rank: 2,
                request_id: 17, layer: 3, rows: 65, executor_id: 23, format,
                completed_unix_ns: 29, compute_us: 31.5, previous_request_id: Some(16),
                previous_layer: Some(3), gpu_gap_us: Some(2.5) }.line()?);
        }
        let text = String::from_utf8(output)?;
        assert!(text.ends_with('\n'));
        let records = text.lines().map(serde_json::from_str::<serde_json::Value>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(records.len(), 3);
        for (record, format) in records.iter().zip(["native", "exl3", "fp8_moe"]) {
            assert_eq!(record, &serde_json::json!({"event": "expert_compute", "host": "worker",
                "rank": 2, "request_id": 17, "layer": 3, "rows": 65, "executor_id": 23,
                "format": format, "completed_unix_ns": 29, "compute_us": 31.5,
                "previous_request_id": 16, "previous_layer": 3, "gpu_gap_us": 2.5}));
        }
        Ok(())
    }

    /// A file whose first write blocks until the test lets go, as a write-back does.
    struct HeldFile {
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::mpsc::Receiver<()>,
        held: bool,
        written: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    }
    impl std::io::Write for HeldFile {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if std::mem::take(&mut self.held) {
                self.entered.send(()).map_err(std::io::Error::other)?;
                self.release.recv_timeout(std::time::Duration::from_secs(20))
                    .map_err(|_| std::io::Error::other("the owner waited for the file"))?;
            }
            self.written.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    type Held = (super::LineWriter, std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>,
        std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    fn held_writer(waiting: usize) -> anyhow::Result<Held> {
        let (entered, blocked) = std::sync::mpsc::channel();
        let (let_go, release) = std::sync::mpsc::channel();
        let written = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let file = HeldFile { entered, release, held: true, written: written.clone() };
        Ok((super::LineWriter::start(file, waiting)?, blocked, let_go, written))
    }

    #[test]
    fn units_publish_while_the_timing_file_is_blocked_and_no_line_is_lost() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        library.cuda_set_device(7)?;
        fixture.configure_memory(&library, 7, 1 << 20)?;
        fixture.queued_experts(&library)?;
        let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let allocation = crate::shared::memory::DeviceAllocation::new(&library, 1, crate::shared::memory::TEST)?;
        let input = [13u8; 1];
        let (output, blocked, let_go, written) = held_writer(WAITING_LINES)?;
        let output = std::rc::Rc::new(std::cell::RefCell::new(output));
        let mut timing = WorkerTiming::new(&library, 0, "fixture".into(), Some(output))?;
        for request_id in 0..100 {
            // SAFETY: the source, buffers and stream outlive the completed copy.
            unsafe {
                timing.record(0, stream.raw)?;
                library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                timing.record(1, stream.raw)?;
                fixture.advance_queued_experts(&library, 1)?;
                // The owner posts this unit's reply as soon as this returns.
                timing.publish(request_id, 20, 24, 27, "native")?;
            }
            if request_id == 0 { blocked.recv_timeout(std::time::Duration::from_secs(20))?; }
        }
        assert!(written.lock().unwrap().is_empty(), "all 100 units were published before the file took a byte");
        let_go.send(())?;
        drop(timing);
        let text = String::from_utf8(written.lock().unwrap().clone())?;
        let rows = text.lines().map(serde_json::from_str::<serde_json::Value>).collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 100);
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row["request_id"], index as u64);
            if index > 0 {
                assert_eq!(row["previous_request_id"], index as u64 - 1);
                // The time stamp is the publication, not the write.
                assert!(row["completed_unix_ns"].as_u64() >= rows[index - 1]["completed_unix_ns"].as_u64());
            }
        }
        Ok(())
    }

    #[test]
    fn executions_of_one_owner_keep_their_common_order_in_the_file() -> anyhow::Result<()> {
        use super::LineWriter;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("timing.jsonl");
        // Two decode lanes and the prefill, opened one by one as the worker does. A later worker appends.
        for start in [0, 9_000] {
            let writers = (0..3).map(|_| LineWriter::append_to(path.clone())).collect::<anyhow::Result<Vec<_>>>()?;
            for line in start..start + 9_000 { writers[line % 3].borrow_mut().send(format!("{line}\n").into_bytes())?; }
            drop(writers);
            let expected: String = (0..start + 9_000).map(|line| format!("{line}\n")).collect();
            assert!(std::fs::read_to_string(&path)? == expected, "lines are missing or out of order");
        }
        Ok(())
    }

    #[test]
    fn a_full_timing_queue_counts_the_lines_it_leaves_out() -> anyhow::Result<()> {
        let (mut output, blocked, let_go, written) = held_writer(4)?;
        output.send(b"0\n".to_vec())?;
        blocked.recv_timeout(std::time::Duration::from_secs(20))?;
        for line in 1..8 { output.send(format!("{line}\n").into_bytes())?; }
        assert_eq!(output.dropped.load(std::sync::atomic::Ordering::Relaxed), 3);
        let_go.send(())?;
        output.finish()?;
        assert_eq!(String::from_utf8(written.lock().unwrap().clone())?, "0\n1\n2\n3\n4\n");
        Ok(())
    }

    #[test]
    fn a_failed_timing_file_is_reported_to_the_owner() -> anyhow::Result<()> {
        struct Full(std::sync::mpsc::Sender<()>);
        impl std::io::Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { Err(std::io::Error::other("disk full")) }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let (alive, ended) = std::sync::mpsc::channel();
        let mut output = super::LineWriter::start(Full(alive), 4)?;
        output.send(b"lost\n".to_vec())?;
        // The thread drops its file when it stops.
        assert!(ended.recv().is_err());
        while output.thread.as_ref().is_some_and(|thread| !thread.is_finished()) { std::thread::yield_now(); }
        let error = output.send(b"refused\n".to_vec()).unwrap_err().to_string();
        assert!(error.contains("disk full"), "{error}");
        Ok(())
    }

    #[test]
    fn timing_requires_explicit_one() {
        assert!(super::enabled(Some("1")));
        for value in [None, Some(""), Some("0"), Some("true")] {
            assert!(!super::enabled(value));
        }
    }

    #[test]
    fn host_cannot_escape_profile_directory() {
        assert_eq!(super::safe_host("ostrich"), "ostrich");
        assert_eq!(super::safe_host("../host/a"), "___host_a");
        assert_eq!(super::safe_host(""), "unknown");
    }

    #[test]
    fn pending_units_slots_matches_configured_capacity_across_transitions() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_core::ExecutionOwner;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        library.cuda_set_device(0)?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        fixture.queued_experts(&library)?;
        let stream = crate::shared::memory::LoadStream { library: &library, raw: library.cuda_stream_create()? };
        let allocation = crate::shared::memory::DeviceAllocation::new(&library, 1, crate::shared::memory::TEST)?;
        let input = [7u8; 1];

        // Decode-depth (capacity 1) queue reports 1 across record/pop.
        let mut decode = PendingUnits::for_owner(&library, 1, ExecutionOwner::Decode(0))?;
        assert_eq!(decode.slots(), 1);
        // SAFETY: fixture allocation and stream survive completion below.
        unsafe {
            library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
            decode.record((1, 1, 1, 0), stream.raw)?;
        }
        assert_eq!(decode.slots(), 1);
        fixture.advance_queued_experts(&library, 1)?;
        assert_eq!(decode.pop_with_slot()?.unwrap().0, 0);
        assert_eq!(decode.slots(), 1);

        // Prefill queues of capacity 1, 2, and 4 report their exact configured capacity
        // across reserve, cancel_reserved, record_reserved, arrive/record, and pop transitions.
        for capacity in [1usize, 2, 4] {
            let mut pending = PendingUnits::new(&library, capacity)?;
            assert_eq!(pending.slots(), capacity);

            let first = pending.reserve()?;
            assert_eq!(pending.slots(), capacity);
            pending.cancel_reserved(first)?;
            assert_eq!(pending.slots(), capacity);

            let mut reserved = Vec::with_capacity(capacity);
            for _ in 0..capacity {
                reserved.push(pending.reserve()?);
                assert_eq!(pending.slots(), capacity);
            }
            assert!(pending.reserve().is_err());
            assert_eq!(pending.slots(), capacity);

            // SAFETY: fixture allocation and stream outlive every queued unit below.
            unsafe {
                for &slot in &reserved {
                    pending.arrive_reserved(slot, stream.raw)?;
                }
                library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                for (idx, &slot) in reserved.iter().enumerate() {
                    pending.record_reserved(slot, (100 + idx as u64, 1, 8, 0), stream.raw)?;
                    assert_eq!(pending.slots(), capacity);
                }
            }
            fixture.advance_queued_experts(&library, 1)?;
            for (idx, &slot) in reserved.iter().enumerate() {
                let (popped_slot, identity, _) = pending.pop_with_slot()?.unwrap();
                assert_eq!(popped_slot, slot);
                assert_eq!(identity.0, 100 + idx as u64);
                assert_eq!(pending.slots(), capacity);
            }

            // Also verify direct arrive -> record -> pop preserves configured slot capacity.
            // SAFETY: fixture allocation and stream outlive every queued unit below.
            unsafe {
                pending.arrive(stream.raw)?;
                library.copy_h2d_async(allocation.buffer, &input, stream.raw)?;
                pending.record((200, 1, 8, 0), stream.raw)?;
            }
            assert_eq!(pending.slots(), capacity);
            fixture.advance_queued_experts(&library, 1)?;
            assert_eq!(pending.pop()?.unwrap().0.0, 200);
            assert_eq!(pending.slots(), capacity);
        }
        Ok(())
    }
}

/// The wave owns these events and drains its stream before dropping them.
pub(super) struct ExpertTiming<'a> {
    events: [Event<'a>; 3],
}
impl<'a> ExpertTiming<'a> {
    pub fn new(library: &'a NativeLibrary) -> Result<Self> {
        Ok(Self {
            events: [
                Event::new(library)?,
                Event::new(library)?,
                Event::new(library)?,
            ],
        })
    }
    pub unsafe fn record(&self, index: usize, stream: *mut c_void) -> Result<()> {
        let event = &self.events[index];
        unsafe { event.library.cuda_event_record(event.raw, stream) }
    }
    /// Call only after the owning stream's existing completion barrier.
    pub unsafe fn elapsed_us(&self) -> Result<(f32, f32)> {
        let [start, kernel_end, compact_end] = &self.events;
        Ok(unsafe {
            (
                1000.0
                    * start
                        .library
                        .cuda_event_elapsed_ms(start.raw, kernel_end.raw)?,
                1000.0
                    * start
                        .library
                        .cuda_event_elapsed_ms(kernel_end.raw, compact_end.raw)?,
            )
        })
    }
}
