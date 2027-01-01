//! The exchange worker against a fake GPU (counters a test thread advances)
//! and a fake transport: wave order, slot reuse by counters, a decode step
//! queued far ahead of its exchange, and failure release, without hardware.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Bound on a wait for something that does happen (a landing, an answer, a
/// worker's no-progress guard when stalling is not under test). Generous, so
/// that concurrently running gates descheduling a thread never trip it.
const HANG: Duration = Duration::from_secs(30);

/// #1183: idle CE throughput at the actual Muse 2752-row reply size. No
/// network/model is involved; this is a prerequisite, not an overlap claim.
#[test]
#[ignore = "requires one idle GPU and CUTEAFD_PLANE_UPLOAD_LIBRARY; run alone (--exact)"]
fn gpu_reply_copy_engine_bandwidth() -> Result<()> {
    use crate::shared::memory::{DeviceAllocation, device::{Device, Event, Stream}};
    const BYTES: usize = 304_349_184;
    const RANKS: usize = 6;
    let path = library_path()?;
    // SAFETY: the opt-in path names the matching built native library.
    let library = unsafe { NativeLibrary::load(&path)? };
    library.cuda_set_device(0)?;
    let device = Device { library: &library, id: 0 };
    let mut host = HostAllocation::new(&library, BYTES, crate::shared::memory::TEST)?;
    for (i, byte) in host.bytes_mut().iter_mut().enumerate() { *byte = (i % 251) as u8; }
    let output = DeviceAllocation::new(&library, BYTES, crate::shared::memory::TEST)?;
    let streams = (0..RANKS).map(|_| Stream::new(device)).collect::<Result<Vec<_>>>()?;
    let mut start = Event::timing(device)?;
    let mut end = Event::timing(device)?;
    let mut done = (0..RANKS).map(|_| Event::new(device)).collect::<Result<Vec<_>>>()?;
    for (name, copies, stream_count) in [("one", 1, 1), ("six_serial", RANKS, 1), ("six_streams", RANKS, RANKS)] {
        let chunk = BYTES / copies;
        let mut samples = Vec::new();
        for repeat in 0..6 {
            start.record(&streams[0])?;
            for stream in streams.iter().take(stream_count).skip(1) {
                // SAFETY: start is already recorded for this repeat; all owners survive drainage.
                unsafe { library.cuda_stream_wait_event(stream.raw, start.raw)?; }
            }
            for copy in 0..copies {
                let offset = copy * chunk;
                let mut dst = output.buffer;
                let mut src = host.buffer;
                // SAFETY: the disjoint slices are within the BYTES-sized live allocations.
                unsafe {
                    dst.ptr = dst.ptr.cast::<u8>().add(offset).cast();
                    src.ptr = src.ptr.cast::<u8>().add(offset).cast();
                }
                dst.bytes = chunk;
                src.bytes = chunk;
                // SAFETY: immutable pinned source and disjoint device destination outlive all copies.
                unsafe { library.copy_host_buffers_h2d_batch_async(&[dst], &[src], &[chunk], streams[copy % stream_count].raw)?; }
            }
            for index in 1..stream_count {
                done[index].record(&streams[index])?;
                // SAFETY: each current completion event is recorded before this fan-in wait.
                unsafe { library.cuda_stream_wait_event(streams[0].raw, done[index].raw)?; }
            }
            end.record(&streams[0])?;
            streams[0].drain()?;
            // SAFETY: both timing events completed; fan-in includes every copy stream.
            let ms = unsafe { library.cuda_event_elapsed_ms(start.raw, end.raw)? };
            ensure!(ms.is_finite() && ms > 0.0, "invalid CE timing {ms}");
            if repeat > 0 {
                let gbps = BYTES as f64 / (ms as f64 * 1e6);
                samples.push(gbps);
                eprintln!("reply_ce case={name} bytes={BYTES} copies={copies} streams={stream_count} repeat={repeat} ms={ms:.6} gbps={gbps:.3}");
            }
        }
        samples.sort_by(f64::total_cmp);
        eprintln!("reply_ce case={name} median_gbps={:.3} min_gbps={:.3} max_gbps={:.3}", samples[2], samples[0], samples[4]);
        let mut actual = vec![0u8; BYTES];
        library.copy_d2h_quiescent(&mut actual, output.buffer)?;
        ensure!(actual == host.bytes(), "CE output differs for {name}");
    }
    Ok(())
}

/// #815: queue compute before arrival and hold representative kernel/H2D work
/// on other streams. Report whether a fresh CE stream can release compute;
/// always release the host words before draining, including error paths.
#[test]
#[ignore = "requires one idle GPU, CUDA_MODULE_LOADING=EAGER and CUTEAFD_PLANE_UPLOAD_LIBRARY"]
fn gpu_reply_ce_land_before_arrival_pressure() -> Result<()> {
    use crate::shared::memory::{DeviceAllocation, device::{Device, Event, Stream}};
    ensure!(std::env::var("CUDA_MODULE_LOADING").as_deref() == Ok("EAGER"), "run with CUDA_MODULE_LOADING=EAGER");
    let path = library_path()?;
    // SAFETY: the opt-in path names the matching built native library.
    let library = unsafe { NativeLibrary::load(&path)? };
    library.cuda_set_device(0)?;
    let device = Device { library: &library, id: 0 };
    let host = HostAllocation::new(&library, 304_349_184, crate::shared::memory::TEST)?;
    let output = DeviceAllocation::new(&library, host.buffer.bytes, crate::shared::memory::TEST)?;
    struct ReleaseWords<'a>(&'a HostAllocation<'a>);
    impl Drop for ReleaseWords<'_> {
        fn drop(&mut self) {
            for offset in [0, 64] {
                // SAFETY: aligned atomics of the live mapped control allocation.
                unsafe { (*self.0.buffer.ptr.cast::<u8>().add(offset).cast::<AtomicU32>()).store(1, Ordering::Release); }
            }
        }
    }
    for pressure in [0, 4, 16] {
        let control = HostAllocation::new(&library, 128, crate::shared::memory::TEST)?;
        let pressure_outputs = (0..=pressure).map(|_| DeviceAllocation::new(&library, 65536, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        let streams = (0..=pressure).map(|_| Stream::new(device)).collect::<Result<Vec<_>>>()?;
        let copy_stream = Stream::new(device)?;
        let mut done = Event::new(device)?;
        // Warm the exact kernel and copy API before any memory wait exists.
        for (stream, target) in streams.iter().zip(&pressure_outputs) {
            // SAFETY: live disjoint destinations and immutable pinned source; drained below.
            unsafe {
                library.sm_copy_regions(&[(target.buffer.ptr, host.buffer.ptr.cast_const(), 65536)], stream.raw)?;
                library.copy_host_buffers_h2d_batch_async(&[target.buffer], &[host.buffer], &[65536], stream.raw)?;
            }
            stream.drain()?;
        }
        // Declared after every stream: unwinding releases words before stream Drop drains.
        let release = ReleaseWords(&control);
        let copied = control.buffer.ptr.cast::<u32>();
        let ready = control.buffer.ptr.cast::<u8>().wrapping_add(64).cast::<u32>();
        for (index, (stream, target)) in streams.iter().zip(&pressure_outputs).enumerate() {
            // SAFETY: current compute waits for copied; pressure waits for a host release.
            // All sources/words survive stream drainage, and release covers errors too.
            unsafe {
                library.cuda_stream_wait_value32(stream.raw, if index == 0 { copied } else { ready }, 1)?;
                library.sm_copy_regions(&[(target.buffer.ptr, host.buffer.ptr.cast_const(), 65536)], stream.raw)?;
                library.copy_host_buffers_h2d_batch_async(&[target.buffer], &[host.buffer], &[65536], stream.raw)?;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
        // Simulated host-observed arrival: NO unsatisfied wait on the CE stream.
        // SAFETY: the immutable pinned source and full destination are retained to drain.
        unsafe {
            library.copy_host_buffers_h2d_batch_async(&[output.buffer], &[host.buffer], &[host.buffer.bytes], copy_stream.raw)?;
            library.cuda_stream_write_value32(copy_stream.raw, copied, 1)?;
        }
        done.record(&copy_stream)?;
        let started = Instant::now();
        let completed = loop {
            // SAFETY: the current completion event was recorded above and remains live.
            if unsafe { library.cuda_event_query(done.raw)? } { break true; }
            if started.elapsed() >= Duration::from_millis(50) { break false; }
            std::thread::sleep(Duration::from_millis(1));
        };
        eprintln!("reply_ce_pressure pressure_streams={pressure} completed_before_host_release={completed} observed_ms={:.3}", started.elapsed().as_secs_f64() * 1e3);
        drop(release);
        copy_stream.drain()?;
        for stream in &streams { stream.drain()?; }
        let mut actual = vec![0u8; host.buffer.bytes];
        library.copy_d2h_quiescent(&mut actual, output.buffer)?;
        ensure!(actual == host.bytes(), "CE output differs under {pressure}-stream pressure");
    }
    Ok(())
}

/// #1183: the Muse dependency shape, not synthetic blocked CE pressure.
/// One compute stream, depth-three slots, 19 ms replies and 750 us rank skew;
/// compare total ring time, including the CE current-record host handshake.
#[test]
#[ignore = "requires one idle GPU, CUDA_MODULE_LOADING=EAGER and CUTEAFD_PLANE_UPLOAD_LIBRARY"]
fn gpu_reply_ce_current_event_depth_three() -> Result<()> {
    use crate::shared::memory::{DeviceAllocation, device::{Device, Event, Stream}};
    const RANKS: usize = 6;
    const SLOTS: usize = 3;
    const WAVES: u32 = 18;
    const CHUNK: usize = 50_724_864;
    const BYTES: usize = RANKS * CHUNK;
    const STAGING: usize = 2752 * (2 * 8 * 4 + 4224);
    const TABLES: usize = 22_144;
    ensure!(std::env::var("CUDA_MODULE_LOADING").as_deref() == Ok("EAGER"), "run with CUDA_MODULE_LOADING=EAGER");
    let path = library_path()?;
    // SAFETY: the opt-in path names the matching built native library.
    let library = Arc::new(unsafe { NativeLibrary::load(&path)? });
    crate::shared::inventory::preload_native_modules(&library)?;
    library.cuda_set_device(0)?;
    let device = Device { library: &library, id: 0 };
    let mut host = HostAllocation::new(&library, BYTES, crate::shared::memory::TEST)?;
    for (i, byte) in host.bytes_mut().iter_mut().enumerate() { *byte = (i % 251) as u8; }
    let output = DeviceAllocation::new(&library, SLOTS * BYTES, crate::shared::memory::TEST)?;
    let input = DeviceAllocation::new(&library, STAGING, crate::shared::memory::TEST)?;
    let staging = HostAllocation::new(&library, SLOTS * STAGING, crate::shared::memory::TEST)?;
    let table = DeviceAllocation::new(&library, SLOTS * TABLES, crate::shared::memory::TEST)?;
    let descriptors = HostAllocation::new(&library, Pulls::bytes(SLOTS), crate::shared::memory::TEST)?;
    let pulls = Pulls { base: descriptors.buffer.ptr as usize };
    let stream = Stream::new(device)?;
    let copy = Stream::new(device)?;
    let copied = (0..SLOTS).map(|_| Event::new(device)).collect::<Result<Vec<_>>>()?;
    let mut staged = (0..SLOTS).map(|_| Event::new(device)).collect::<Result<Vec<_>>>()?;
    // All allocation, lazy loading and ordered-upload reservations precede waits.
    library.tp2_native_initialize()?;
    library.peer_exchange_initialize()?;
    library.copy_h2d(input.buffer, &vec![0x35; STAGING])?;
    for slot in 0..SLOTS {
        let target = cuteafd_ffi::CuteafdDeviceBuffer { ptr: (table.buffer.ptr as usize + slot * TABLES) as *mut c_void,
            bytes: TABLES, ..table.buffer };
        // SAFETY: fixed admitted table destinations on the compute stream.
        unsafe { library.reserve_h2d_ordered(target, stream.raw)?; }
        for rank in 0..RANKS {
            pulls.write(slot, rank, &[PullEntry { source: (host.buffer.ptr as usize + rank * CHUNK) as u64,
                offset: 0, bytes: CHUNK as u64 }]);
        }
    }
    // Warm exact launch shapes, including the SM path, before either arm.
    // SAFETY: live, disjoint destinations and immutable sources, drained below.
    unsafe {
        library.sm_copy_regions(&[(staging.buffer.ptr, input.buffer.ptr.cast_const(), STAGING as u64)], stream.raw)?;
        library.pull_frames(&[pulls.at(0, 0).cast_const()], &[(output.buffer.ptr, CHUNK as u64)], stream.raw)?;
        library.copy_host_buffers_h2d_batch_async(&[CuteafdDeviceBuffer { bytes: BYTES, ..output.buffer }],
            &[host.buffer], &[BYTES], copy.raw)?;
    }
    stream.drain()?;
    copy.drain()?;
    let mut results = Vec::new();
    for ce in [false, true] {
        let control = HostAllocation::new(&library, Counter::words(SLOTS) * LINE, crate::shared::memory::TEST)?;
        let words = Words { base: control.buffer.ptr as usize, slots: SLOTS };
        let stop = Arc::new(AtomicBool::new(false));
        let (send, receive) = std::sync::mpsc::channel::<(u32, usize)>();
        let (recorded, acknowledgement) = std::sync::mpsc::channel::<u32>();
        let worker_library = library.clone();
        let worker_stop = stop.clone();
        let (source, destination, copy_raw) = (host.buffer.ptr as usize, output.buffer.ptr as usize, copy.raw as usize);
        let events: Vec<usize> = copied.iter().map(|event| event.raw as usize).collect();
        let started = Instant::now();
        let mut host_wait = Duration::ZERO;
        let mut max_ahead = 0usize;
        let mut first_land_gpu_staged = 0usize;
        let result = std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(move || -> Result<()> {
                struct ReleaseOnExit(Words);
                impl Drop for ReleaseOnExit {
                    fn drop(&mut self) {
                        for rank in 0..RANKS { self.0.store(Counter::Arrived(rank), WAVES); }
                        self.0.store(Counter::Landed, WAVES);
                    }
                }
                // A worker error must not leave the engine's SM/table upload stuck.
                let _release = ReleaseOnExit(words);
                worker_library.cuda_set_device(0)?;
                let mut jobs = VecDeque::<(u32, usize, Option<Instant>, usize)>::new();
                let mut closed = false;
                let mut progress = Instant::now();
                loop {
                    if worker_stop.load(Ordering::Acquire) { return Ok(()); }
                    loop {
                        match receive.try_recv() {
                            Ok((sequence, slot)) => { jobs.push_back((sequence, slot, None, 0)); progress = Instant::now(); }
                            Err(std::sync::mpsc::TryRecvError::Empty) => break,
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => { closed = true; break; }
                        }
                    }
                    if closed && jobs.is_empty() { break; }
                    ensure!(progress.elapsed() < HANG, "fixture worker progress timeout");
                    // Post all staged/free waves, so reply delays overlap at depth three.
                    for (sequence, slot, arrival, _) in &mut jobs {
                        if arrival.is_none() && reached(words.load(Counter::Staged(*slot)), *sequence)
                            && reached(words.load(Counter::Consumed(*slot)), (*sequence - 1) / SLOTS as u32) {
                            *arrival = Some(Instant::now() + Duration::from_millis(19));
                            progress = Instant::now();
                        }
                    }
                    let Some((sequence, slot, Some(arrival), index)) = jobs.front_mut() else {
                        std::thread::sleep(Duration::from_micros(50)); continue;
                    };
                    if Instant::now() < *arrival + Duration::from_micros(*index as u64 * 150) {
                        std::thread::sleep(Duration::from_micros(50)); continue;
                    }
                    let (sequence, slot) = (*sequence, *slot);
                    let rank = [1usize, 4, 0, 5, 3, 2][*index];
                    if ce {
                        let dst = CuteafdDeviceBuffer { ptr: (destination + slot * BYTES + rank * CHUNK) as *mut c_void,
                            bytes: CHUNK, device_id: 0, flags: 0 };
                        let src = cuteafd_ffi::CuteafdHostBuffer { ptr: (source + rank * CHUNK) as *mut c_void,
                            bytes: CHUNK, flags: cuteafd_ffi::CUTEAFD_HOST_BUFFER_FLAG_PINNED };
                        // SAFETY: receive source retained through final drain; slot's prior consumer completed.
                        unsafe { worker_library.copy_host_buffers_h2d_batch_async(&[dst], &[src], &[CHUNK], copy_raw as *mut c_void)?; }
                    }
                    words.store(Counter::Arrived(rank), sequence);
                    *index += 1;
                    progress = Instant::now();
                    if *index != RANKS { continue; }
                    jobs.pop_front();
                    if ce {
                        // SAFETY: current record is submitted BEFORE acknowledgement; no future-record wait.
                        unsafe { worker_library.cuda_event_record(events[slot] as *mut c_void, copy_raw as *mut c_void)?; }
                    }
                    words.store(Counter::Landed, sequence);
                    if ce && recorded.send(sequence).is_err() { return Ok(()); }
                }
                Ok(())
            });
            let engine = (|| -> Result<()> {
                let mut pending = VecDeque::new();
                for sequence in 1..=WAVES {
                    let slot = (sequence as usize - 1) % SLOTS;
                    let previous = sequence.saturating_sub(SLOTS as u32);
                    // Under the fallback, a reused slot's prior wave was host-acknowledged at land.
                    if ce { ensure!(reached(words.load(Counter::Landed), previous), "unsatisfied staging reuse wait before CE"); }
                    // SAFETY: live slot staging/control and input; reuse waits precede SM staging.
                    unsafe {
                        library.cuda_stream_wait_value32(stream.raw, words.ptr(Counter::Landed), previous)?;
                        library.sm_copy_regions(&[((staging.buffer.ptr as usize + slot * STAGING) as *mut c_void,
                            input.buffer.ptr.cast_const(), STAGING as u64)], stream.raw)?;
                        library.cuda_stream_write_value32(stream.raw, words.ptr(Counter::Staged(slot)), sequence)?;
                    }
                    staged[slot].record(&stream)?;
                    send.send((sequence, slot))?;
                    pending.push_back((sequence, slot));
                    max_ahead = max_ahead.max(pending.len());
                    if pending.len() < SLOTS && sequence < WAVES { continue; }
                    loop {
                        let (sequence, slot) = pending.pop_front().context("fixture oldest wave")?;
                        if ce {
                            let waiting = Instant::now();
                            ensure!(acknowledgement.recv_timeout(HANG)? == sequence, "fixture event generation mismatch");
                            host_wait += waiting.elapsed();
                            if sequence == 1 {
                                for event in &staged {
                                    // SAFETY: all three current staging records precede first land.
                                    first_land_gpu_staged += usize::from(unsafe { library.cuda_event_query(event.raw)? });
                                }
                                ensure!(first_land_gpu_staged == SLOTS, "host land wait prevented depth-three GPU run-ahead");
                            }
                            // SAFETY: worker recorded THIS generation before acknowledging; slot not reused until consumed.
                            unsafe { library.cuda_stream_wait_event(stream.raw, copied[slot].raw)?; }
                        } else {
                            for rank in 0..RANKS {
                                // SAFETY: same host-release/per-rank SM pulls as today's Waves::land.
                                unsafe {
                                    library.cuda_stream_wait_value32(stream.raw, words.ptr(Counter::Arrived(rank)), sequence)?;
                                    library.pull_frames(&[pulls.at(slot, rank).cast_const()],
                                        &[((output.buffer.ptr as usize + slot * BYTES + rank * CHUNK) as *mut c_void, CHUNK as u64)], stream.raw)?;
                                }
                            }
                            // SAFETY: the worker publishes all completed replies from the host.
                            unsafe { library.cuda_stream_wait_value32(stream.raw, words.ptr(Counter::Landed), sequence)?; }
                        }
                        let target = CuteafdDeviceBuffer { ptr: (table.buffer.ptr as usize + slot * TABLES) as *mut c_void,
                            bytes: TABLES, ..table.buffer };
                        // SAFETY: actual Muse table-upload API after the landing dependency; reserved before waits.
                        unsafe {
                            library.copy_h2d_ordered(target, &vec![0x51; TABLES], stream.raw)?;
                            library.cuda_stream_write_value32(stream.raw, words.ptr(Counter::Consumed(slot)),
                                (sequence - 1) / SLOTS as u32 + 1)?;
                        }
                        if sequence < WAVES - SLOTS as u32 + 1 || pending.is_empty() { break; }
                    }
                }
                Ok(())
            })();
            drop(send);
            if engine.is_err() {
                stop.store(true, Ordering::Release);
                for rank in 0..RANKS { words.store(Counter::Arrived(rank), WAVES); }
                words.store(Counter::Landed, WAVES);
            }
            let worker_result = worker.join().map_err(|_| anyhow::anyhow!("fixture worker panicked"))?;
            engine?;
            worker_result?;
            Ok(())
        });
        // A failed worker must release every current/future SM wait before RAII stream drainage.
        if result.is_err() {
            for rank in 0..RANKS { words.store(Counter::Arrived(rank), WAVES); }
            words.store(Counter::Landed, WAVES);
        }
        stream.drain()?;
        copy.drain()?;
        result?;
        let elapsed = started.elapsed();
        for slot in 0..SLOTS {
            let mut actual = vec![0u8; BYTES];
            let view = CuteafdDeviceBuffer { ptr: (output.buffer.ptr as usize + slot * BYTES) as *mut c_void,
                bytes: BYTES, ..output.buffer };
            library.copy_d2h_quiescent(&mut actual, view)?;
            ensure!(actual == host.bytes(), "fixture slot {slot} differs, CE={ce}");
        }
        eprintln!("reply_ce_ring ce={ce} waves={WAVES} depth={SLOTS} bytes={BYTES} arrival_delay_us=19000 rank_skew_us=750 elapsed_ms={:.3} wave_ms={:.3} host_land_wait_ms={:.3} max_ahead={max_ahead}",
            elapsed.as_secs_f64() * 1e3, elapsed.as_secs_f64() * 1e3 / WAVES as f64, host_wait.as_secs_f64() * 1e3);
        results.push(elapsed.as_secs_f64());
    }
    eprintln!("reply_ce_ring speedup={:.6}", results[0] / results[1]);
    Ok(())
}

/// The "GPU": the control words, written by the engine side of the test as
/// a stream would (staged after copies, consumed after a reduce) and read by
/// the worker; the worker publishes `landed` here.
struct World {
    words: Vec<AtomicU32>,
    slots: usize,
    /// Posted sequences, in order, and the slot each went to.
    posted: Mutex<Vec<(u32, usize)>>,
    /// Per slot: the sequence currently posted into it and not yet landed.
    occupied: Mutex<Vec<Option<u32>>>,
    fail_post: Option<u32>,
    fail_poll: Option<u32>,
    /// A wave whose replies never arrive (a stalled Spark rank): never lands.
    stall_poll: Option<u32>,
    released: AtomicBool,
    polls: AtomicUsize,
    /// This world's own exchange counters (never the process ones).
    stats: exchange_stats::ExchangeStats,
    /// The unit pace every landed wave's replies carry, per rank.
    pace: [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD],
    /// Per posted wave what it asks of card and Sparks, as the native backend finds out from its routes.
    decode: Mutex<std::collections::BTreeMap<u32, DecodeWave>>,
    finished: Mutex<Vec<Finished>>,
    /// While set, no wave lands.
    hold: AtomicBool,
    /// Milliseconds the worker is off its core in its next look at the Sparks.
    stall_ms: AtomicU32,
    /// Milliseconds it is off its core right after its next landing became visible.
    publish_ms: AtomicU32,
    /// Looks at a card's word.
    looks: AtomicUsize,
}

impl World {
    fn new(slots: usize) -> Arc<Self> {
        Arc::new(Self { words: (0..Counter::words(slots) * LINE / 4).map(|_| AtomicU32::new(0)).collect(), slots,
            posted: Mutex::new(Vec::new()), occupied: Mutex::new(vec![None; slots]), fail_post: None, fail_poll: None, stall_poll: None,
            released: AtomicBool::new(false), polls: AtomicUsize::new(0),
            stats: exchange_stats::ExchangeStats::new(), pace: [None; cuteafd_core::MAX_SPARK_WORLD],
            decode: Mutex::default(), finished: Mutex::default(), hold: AtomicBool::new(false), stall_ms: AtomicU32::new(0),
            publish_ms: AtomicU32::new(0), looks: AtomicUsize::new(0) })
    }
    fn load(&self, counter: Counter) -> u32 { self.words[counter.offset(self.slots) / 4].load(Ordering::Acquire) }
    fn store(&self, counter: Counter, value: u32) { self.words[counter.offset(self.slots) / 4].store(value, Ordering::Release) }
}

struct Fake { world: Arc<World>, last: u32 }
struct FakeWave { sequence: u32, slot: usize, polls: usize }

impl Backend for Fake {
    type Wave = FakeWave;
    fn counter(&self, counter: Counter) -> u32 {
        self.world.looks.fetch_add(usize::from(matches!(counter, Counter::CardDone { .. })), Ordering::Relaxed);
        self.world.load(counter)
    }
    fn post(&mut self, job: Job) -> Result<FakeWave> {
        if self.world.fail_post == Some(job.sequence) { anyhow::bail!("injected post failure"); }
        let mut occupied = self.world.occupied.lock().unwrap();
        assert!(occupied[job.slot].is_none(), "slot {} reposted before its wave landed", job.slot);
        // The planes are free: every fenced slot's previous reduce was consumed.
        assert!(job.consumed.iter().all(|&(slot, uses)| reached(self.world.load(Counter::Consumed(slot)), uses)));
        if let Source::Staged { .. } = job.source {
            assert!(reached(self.world.load(Counter::Staged(job.slot)), job.sequence), "posted before staged");
        }
        let mut posted = self.world.posted.lock().unwrap();
        if let Some(&(previous, _)) = posted.last() { assert_eq!(job.sequence, previous.wrapping_add(1), "posts out of order"); }
        posted.push((job.sequence, job.slot));
        occupied[job.slot] = Some(job.sequence);
        self.last = job.sequence;
        Ok(FakeWave { sequence: job.sequence, slot: job.slot, polls: 0 })
    }
    fn poll(&mut self, wave: &mut FakeWave, _info: &WaveInfo) -> Result<bool> {
        let slot = wave.slot;
        self.world.polls.fetch_add(1, Ordering::Relaxed);
        wave.polls += 1;
        if self.world.fail_poll == Some(wave.sequence) && wave.polls == 2 { anyhow::bail!("injected receive failure"); }
        std::thread::sleep(Duration::from_millis(self.world.stall_ms.swap(0, Ordering::AcqRel).into()));
        if self.world.hold.load(Ordering::Acquire) { return Ok(false); }
        if wave.polls < 3 || self.world.stall_poll == Some(wave.sequence) { return Ok(false); }
        self.world.occupied.lock().unwrap()[slot] = None;
        Ok(true)
    }
    fn unit_pace(&self, _wave: &FakeWave) -> [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD] { self.world.pace }
    fn stats(&self) -> &exchange_stats::ExchangeStats { &self.world.stats }
    fn decode_wave(&mut self) -> Option<DecodeWave> { self.world.decode.lock().unwrap().remove(&self.last) }
    fn finished(&mut self, closed: &Finished) { self.world.finished.lock().unwrap().push(*closed); }
    fn publish(&mut self, sequence: u32) {
        if !reached(self.world.load(Counter::Landed), sequence) { self.world.store(Counter::Landed, sequence); }
        self.world.released.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(self.world.publish_ms.swap(0, Ordering::AcqRel).into()));
    }
}

#[test]
fn native_reductions_cover_every_row_once_within_the_launch_cap() {
    for rows in [1, 64, 2752, 4095, 4096, 4097, 8192, 8256, 12289] {
        let launches: Vec<_> = native_reducer_launches(rows).collect();
        assert_eq!(launches.len(), rows.div_ceil(NATIVE_REDUCER_ROWS));
        let mut next = 0;
        for (first, count) in launches {
            assert_eq!(first, next, "{rows} rows leave a gap or overlap");
            assert!((1..=NATIVE_REDUCER_ROWS).contains(&count));
            next += count;
        }
        assert_eq!(next, rows);
    }
    assert_eq!(native_reducer_launches(0).count(), 0);
}

#[test]
fn row_launches_split_only_above_the_cap_and_cover_every_row_once() {
    for (rows, cap) in [(1, 64), (64, 64), (65, 64), (4096, 4096), (8192, 4096), (2752 * 3, 4096)] {
        let launches: Vec<_> = row_launches(rows, cap).collect();
        assert_eq!(launches.len(), rows.div_ceil(cap));
        assert_eq!(launches.iter().map(|&(_, count)| count).sum::<usize>(), rows);
        assert!(launches.windows(2).all(|pair| pair[0].0 + pair[0].1 == pair[1].0));
        assert!(launches.iter().all(|&(_, count)| (1..=cap).contains(&count)));
    }
    assert_eq!(row_launches(4096, 4096).collect::<Vec<_>>(), [(0, 4096)]);
}

#[test]
fn worker_census_reports_actual_mock_views_without_post_poll_or_retry() -> Result<()> {
    use cuteafd_transport::{TransportAllocationCensus, TransportHostAllocation};
    struct CensusBackend { bytes: Vec<u8>, observed: Arc<AtomicUsize> }
    impl Backend for CensusBackend {
        type Wave = ();
        fn allocation_census(&self) -> TransportAllocationCensus {
            self.observed.fetch_add(1, Ordering::Relaxed);
            TransportAllocationCensus { host: vec![TransportHostAllocation { owner: "rank.0.receive".into(),
                address: self.bytes.as_ptr() as u64, bytes: self.bytes.len() as u64,
                flags: cuteafd_ffi::CUTEAFD_HOST_BUFFER_FLAG_PINNED, mapped: None, audit_owner: None }],
                unclassified: Vec::new(), pinned_frame_audits: Vec::new() }
        }
        fn counter(&self, _: Counter) -> u32 { 0 }
        fn post(&mut self, _: Job) -> Result<()> { panic!("census must not post") }
        fn poll(&mut self, _: &mut (), _: &WaveInfo) -> Result<bool> { panic!("census must not poll") }
        fn publish(&mut self, _: u32) { panic!("census must not publish") }
    }
    let observed = Arc::new(AtomicUsize::new(0));
    let mut backend = CensusBackend { bytes: vec![0; 768], observed: observed.clone() };
    let expected = (backend.bytes.as_ptr() as u64, backend.bytes.len() as u64);
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| -> Result<()> {
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, HANG, false));
        let census = worker_census(Some(&jobs), HANG);
        assert!(census.unclassified.is_empty());
        assert_eq!(census.host.len(), 1);
        assert_eq!((census.host[0].address, census.host[0].bytes), expected);
        assert_eq!(observed.load(Ordering::Relaxed), 1);
        jobs.send(Command::Cancel).map_err(|_| anyhow::anyhow!("worker command channel closed"))?;
        assert_eq!(worker.join().unwrap().0?, Stop::Cancelled);
        Ok(())
    })?;
    assert_eq!(observed.load(Ordering::Relaxed), 1);
    let absent = worker_census(None, Duration::from_millis(1));
    assert_eq!(absent.unclassified[0].owner, "worker");
    assert!(absent.unclassified[0].reason.contains("unavailable"));
    let (jobs, inbox) = mpsc::channel();
    let unavailable = worker_census(Some(&jobs), Duration::from_millis(1));
    assert!(unavailable.host.is_empty());
    assert!(unavailable.unclassified[0].reason.contains("did not answer"));
    assert!(matches!(inbox.try_recv(), Ok(Command::Census(_))));
    assert!(matches!(inbox.try_recv(), Err(mpsc::TryRecvError::Empty)), "census must not retry");
    drop(inbox);
    assert!(worker_census(Some(&jobs), Duration::from_millis(1)).unclassified[0].reason.contains("closed"));
    Ok(())
}

#[test]
fn worker_census_marks_busy_and_missing_backend_unclassified() -> Result<()> {
    let world = World::new(1);
    let mut backend = Fake { world: world.clone(), last: 0 };
    let (jobs, inbox) = mpsc::channel();
    jobs.send(Command::Wave(job(1, 0, 0))).map_err(|_| anyhow::anyhow!("worker command channel closed"))?;
    let (reply, answer) = mpsc::sync_channel(1);
    jobs.send(Command::Census(reply)).map_err(|_| anyhow::anyhow!("worker command channel closed"))?;
    jobs.send(Command::Cancel).map_err(|_| anyhow::anyhow!("worker command channel closed"))?;
    assert_eq!(run_worker(&mut backend, &inbox, Duration::from_secs(1), false).0?, Stop::Cancelled);
    let census = answer.recv_timeout(Duration::from_secs(1))?;
    assert!(census.host.is_empty());
    assert!(census.unclassified[0].reason.contains("in-flight"));
    assert!(world.posted.lock().unwrap().is_empty());
    assert_eq!(world.polls.load(Ordering::Relaxed), 0);
    let missing = backend.allocation_census();
    assert!(missing.unclassified[0].reason.contains("unavailable"));
    Ok(())
}

fn job(sequence: u32, slot: usize, consumed: u32) -> Job {
    Job { sequence, slot, rows: 1, payload_bytes: 64, consumed: vec![(slot, consumed)], slice: (slot * 64, 64),
        release: consumed + 1, sent: Instant::now(),
        source: Source::Staged { layout: RouteStaging::new(1, 8, 16).unwrap(), combined_reply: false, in_place: None,
            build: Box::new(|_, _| anyhow::bail!("the fake posts without building")) } }
}

/// Spins (bounded) until `counter` reaches `target`, as a stream wait would.
fn wait(world: &World, counter: Counter, target: u32) -> Result<()> {
    let started = Instant::now();
    while !reached(world.load(counter), target) {
        ensure!(started.elapsed() < HANG, "{counter:?} never reached {target}");
        std::thread::yield_now();
    }
    Ok(())
}

/// The engine as a single stream: a decode step of `layers` layers queued on
/// it as send (wait for the slot's previous landing, stage, write staged),
/// land (wait for landed), reduce (write consumed). The host side (sending
/// jobs) runs ahead of the "stream" thread, which executes the queued ops in
/// order: exactly the run-ahead serving does.
fn drive(world: &Arc<World>, slots: usize, layers: u32, timeout: Duration)
    -> (Result<()>, Result<Stop>, Option<u32>) {
    #[derive(Debug)]
    enum Op { WaitLanded(u32), Staged(usize, u32), Consumed(usize, u32) }
    let (jobs, inbox) = mpsc::channel();
    let (ops, queue) = mpsc::channel::<Op>();
    std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, timeout, false));
        let stream = scope.spawn(|| -> Result<()> {
            for op in queue {
                match op {
                    Op::WaitLanded(sequence) => wait(world, Counter::Landed, sequence)?,
                    Op::Staged(slot, sequence) => world.store(Counter::Staged(slot), sequence),
                    Op::Consumed(slot, uses) => world.store(Counter::Consumed(slot), uses),
                }
            }
            Ok(())
        });
        // The host queues the whole step without waiting for anything.
        let mut uses = vec![0u32; slots];
        for sequence in 1..=layers {
            let slot = (sequence as usize - 1) % slots;
            ops.send(Op::WaitLanded(sequence.wrapping_sub(slots as u32))).unwrap();
            ops.send(Op::Staged(slot, sequence)).unwrap();
            jobs.send(Command::Wave(job(sequence, slot, uses[slot]))).unwrap();
            ops.send(Op::WaitLanded(sequence)).unwrap();
            uses[slot] += 1;
            ops.send(Op::Consumed(slot, uses[slot])).unwrap();
        }
        drop(ops);
        let stream = stream.join().unwrap();
        drop(jobs);
        let (worker, highest) = worker.join().unwrap();
        (stream, worker, highest)
    })
}

#[test]
fn a_decode_step_queued_ahead_lands_every_layer_in_order() {
    for slots in 1..=4 {
        let world = World::new(slots);
        let (stream, worker, highest) = drive(&world, slots, 80, HANG);
        stream.unwrap();
        worker.unwrap();
        assert_eq!(highest, Some(80));
        let posted = world.posted.lock().unwrap();
        assert_eq!(posted.iter().map(|p| p.0).collect::<Vec<_>>(), (1..=80).collect::<Vec<_>>());
        assert!(posted.iter().all(|&(sequence, slot)| slot == (sequence as usize - 1) % slots));
        assert_eq!(world.load(Counter::Landed), 80);
    }
}

#[test]
fn a_wave_waits_for_its_staged_copies_and_its_slots_previous_reduce() {
    let world = World::new(1);
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, HANG, false));
        // Wave 2 reuses slot 0, whose wave 1 is landed but not yet reduced.
        world.store(Counter::Staged(0), 1);
        jobs.send(Command::Wave(job(1, 0, 0))).unwrap();
        wait(&world, Counter::Landed, 1).unwrap();
        jobs.send(Command::Wave(job(2, 0, 1))).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(world.posted.lock().unwrap().len(), 1, "posted before staged");
        world.store(Counter::Staged(0), 2);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(world.posted.lock().unwrap().len(), 1, "posted into planes a pending reduce still reads");
        world.store(Counter::Consumed(0), 1);
        wait(&world, Counter::Landed, 2).unwrap();
        drop(jobs);
        let (result, _) = worker.join().unwrap();
        result.unwrap();
    });
}

#[test]
fn a_failure_releases_every_queued_and_later_wait() {
    for (fail_post, fail_poll) in [(Some(3), None), (None, Some(2)), (Some(1), None), (None, Some(40))] {
        let mut world = World::new(2);
        Arc::get_mut(&mut world).unwrap().fail_post = fail_post;
        Arc::get_mut(&mut world).unwrap().fail_poll = fail_poll;
        let (jobs, inbox) = mpsc::channel();
        std::thread::scope(|scope| {
            let world2 = world.clone();
            let worker = scope.spawn(move || {
                let mut backend = Fake { world: world2, last: 0 };
                let (result, highest) = run_worker(&mut backend, &inbox, HANG, false);
                assert!(result.is_err());
                release_until_closed(&mut backend, &inbox, highest);
            });
            // The engine keeps queueing (it does not know yet) and waits on
            // the GPU: every wait must release.
            let mut uses = [0u32; 2];
            for sequence in 1..=60u32 {
                let slot = (sequence as usize - 1) % 2;
                wait(&world, Counter::Landed, sequence.wrapping_sub(2)).unwrap();
                world.store(Counter::Staged(slot), sequence);
                if jobs.send(Command::Wave(job(sequence, slot, uses[slot]))).is_err() { break; }
                wait(&world, Counter::Landed, sequence).unwrap();
                uses[slot] += 1;
                world.store(Counter::Consumed(slot), uses[slot]);
            }
            drop(jobs);
            worker.join().unwrap();
        });
        assert!(world.released.load(Ordering::Acquire));
    }
}

#[test]
fn closing_with_waves_in_flight_fails_instead_of_hanging() {
    let world = World::new(2);
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, Duration::from_secs(5), false));
        // Wave 2's copies never complete: the engine errored before.
        world.store(Counter::Staged(0), 1);
        jobs.send(Command::Wave(job(1, 0, 0))).unwrap();
        jobs.send(Command::Wave(job(2, 1, 0))).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        drop(jobs);
        let (result, highest) = worker.join().unwrap();
        assert!(result.is_err() && highest == Some(2));
    });
}

/// A prefill unit chain whose Spark wave never
/// lands (a stalled rank) runs out its drain and unwinds into its drop. The
/// worker would release the device wait only at its own no-progress bound
/// (the transport deadline, 120 s in serving), which outlasts the drain's
/// (60 s): a drop that drains first runs out again and the owner aborts
/// (`fatal_drain`). `drain_unit_chains` releases
/// the waits first, as a cancel: the drop's drain completes at once and the
/// worker stops without a failure (the process stays healthy). The device
/// wait is the `Landed` counter, polled to the drain's bound as
/// `StageChain::drain_bounded` polls its fence; here the unit's bound is
/// 300 ms. The drop's drain gets a generous hang guard instead, still below
/// the worker's no-progress bound, so only the release can satisfy it: its
/// success, not its duration, proves it did not wait out a second bound.
#[test]
fn a_cancelled_unit_chain_releases_its_spark_waits_before_draining() {
    const DRAIN: Duration = Duration::from_millis(300);
    let mut world = World::new(1);
    Arc::get_mut(&mut world).unwrap().stall_poll = Some(1);
    let (jobs, inbox) = mpsc::channel();
    let drain = |limit: Duration| -> Result<()> {
        let started = Instant::now();
        while !reached(world.load(Counter::Landed), 1) {
            ensure!(started.elapsed() < limit,
                "device-ordered pass did not complete within {limit:?} (a device wait never released)");
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    };
    let (unit, dropped, took, worker) = std::thread::scope(|scope| {
        let world2 = world.clone();
        let worker = scope.spawn(move || {
            let mut backend = Fake { world: world2, last: 0 };
            let (result, highest) = run_worker(&mut backend, &inbox, 2 * HANG, false);
            // As `finish_worker`: a cancel or a failure releases every wait until the channel closes.
            release_until_closed(&mut backend, &inbox, highest);
            result
        });
        world.store(Counter::Staged(0), 1);
        jobs.send(Command::Wave(job(1, 0, 0))).unwrap();
        // The unit's own drain runs out: the chain unwinds into its drop.
        let unit = drain(DRAIN);
        let started = Instant::now();
        let dropped = drain_unit_chains(false, || send_release(Some(&jobs)), std::iter::once_with(|| drain(HANG)));
        let took = started.elapsed();
        drop(jobs);
        (unit, dropped, took, worker.join().unwrap())
    });
    assert!(unit.is_err(), "the stalled wave holds the unit's own drain");
    dropped.expect("the cancelled chain's drop drains once its waits are released");
    assert!(took < HANG, "the drop unwinds bounded, not after the worker's no-progress bound ({took:?})");
    assert!(matches!(worker, Ok(Stop::Cancelled)), "the release is a cancel, not a failure: {worker:?}");
    assert!(world.released.load(Ordering::Acquire) && reached(world.load(Counter::Landed), 1));
    // A completed chain only drains: nothing is released.
    let mut released = false;
    drain_unit_chains(true, || released = true, [Ok(())]).unwrap();
    assert!(!released);
}

#[test]
fn a_stalled_gpu_times_out_instead_of_hanging() {
    let world = World::new(1);
    let (jobs, inbox) = mpsc::channel();
    let (result, _) = std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, Duration::from_millis(50), false));
        jobs.send(Command::Wave(job(1, 0, 0))).unwrap();
        let joined = worker.join().unwrap();
        drop(jobs);
        joined
    });
    assert!(format!("{:#}", result.unwrap_err()).contains("no progress"));
}

#[test]
fn an_idle_worker_blocks_instead_of_spinning() {
    let world = World::new(1);
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, HANG, false));
        world.store(Counter::Staged(0), 1);
        jobs.send(Command::Wave(job(1, 0, 0))).unwrap();
        wait(&world, Counter::Landed, 1).unwrap();
        let polls = world.polls.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(50));
        // Blocked on its channel: no further progress passes while idle.
        assert_eq!(world.polls.load(Ordering::Relaxed), polls);
        // The next request wakes it and lands.
        world.store(Counter::Staged(0), 2);
        world.store(Counter::Consumed(0), 1);
        jobs.send(Command::Wave(job(2, 0, 1))).unwrap();
        wait(&world, Counter::Landed, 2).unwrap();
        drop(jobs);
        worker.join().unwrap().0.unwrap();
    });
}

#[test]
fn counters_compare_cyclically_across_wraparound() {
    assert!(reached(5, 5) && reached(6, 5) && !reached(4, 5));
    assert!(reached(1, u32::MAX) && !reached(u32::MAX, 1));
    // A slot's first use waits for `sequence - waves`, already reached.
    for waves in 1..=4u32 { assert!(reached(0, 1u32.wrapping_sub(waves))); }
    assert!(reached(0, 0u32.wrapping_sub(3)));
}

/// No family exchanges inline any more: every Spark wave goes through the
/// link's persistent exchange, and nothing waits on the host for routes or
/// a receive around it.
#[test]
fn no_family_exchanges_on_the_engine_thread() {
    let banned = [
        [".dis", "patch(&"].concat(), ["block_", "on(self.moe_land"].concat(), ["block_", "on(spark_land"].concat(),
        [".rece", "ive(wave"].concat(), ["receive_", "wave("].concat(), ["with_", "waves("].concat(),
        ["with_link_", "waves("].concat(),
    ];
    for (family, source) in [
        ("glm5", crate::shared::source_paths::read_family_source("glm5", "engine.rs")),
        ("glm5 layers", crate::shared::source_paths::read_family_source("glm5", "engine/layers.rs")),
        ("glm5 mod", crate::shared::source_paths::read_family_source("glm5", "mod.rs")),
        ("glm5_flash", crate::shared::source_paths::read_family_source("glm5_flash", "engine.rs")),
        ("glm5_flash mod", crate::shared::source_paths::read_family_source("glm5_flash", "mod.rs")),
        ("mimo_v2", crate::shared::source_paths::read_family_source("mimo_v2", "engine.rs")),
        ("mimo_v2 mod", crate::shared::source_paths::read_family_source("mimo_v2", "mod.rs")),
        ("qwen4", crate::shared::source_paths::read_family_source("qwen4", "engine.rs")),
        ("step5", crate::shared::source_paths::read_family_source("step5", "execution.rs")),
        ("deepseek_v4", crate::shared::source_paths::read_family_source("deepseek_v4", "engine.rs")),
        ("deepseek_v4 prefill", crate::shared::source_paths::read_family_source("deepseek_v4", "engine/prefill.rs")),
        ("kimi_k3", crate::shared::source_paths::read_family_source("kimi_k3", "spark.rs")),
        ("deepseek_v41", crate::shared::source_paths::read_family_source("deepseek_v41", "v41_experts/coordinator.rs")),
    ] {
        for needle in &banned {
            assert!(!source.contains(needle.as_str()), "{family} still exchanges inline ({needle})");
        }
    }
}

/// A reply frame of the echo world: a mapped pinned buffer from a pool. When
/// the exchange releases it, it is scribbled over (as the NIC would rewrite a
/// reposted receive) and returned, so a pull that ran after the release reads
/// garbage and the byte-exact check fails.
struct EchoFrame { host: usize, bytes: usize, capacity: usize, rank: usize, buffers: Arc<EchoBuffers> }

/// The echo world's pinned frame buffers, freed when the last frame and the
/// world are gone.
struct EchoBuffers {
    library: Arc<NativeLibrary>,
    /// The buffers (host address, bytes) to free.
    owned: Mutex<Vec<(usize, usize)>>,
    /// Per rank: free buffers (host address, bytes) of its ring.
    pools: Vec<Mutex<Vec<(usize, usize)>>>,
    /// Frames released so far (every rank).
    released: AtomicUsize,
}
impl Drop for EchoBuffers {
    fn drop(&mut self) {
        for (ptr, bytes) in self.owned.get_mut().unwrap().drain(..) {
            let mut buffer = cuteafd_ffi::CuteafdHostBuffer { ptr: ptr as *mut c_void, bytes,
                flags: cuteafd_ffi::CUTEAFD_HOST_BUFFER_FLAG_PINNED | cuteafd_ffi::CUTEAFD_HOST_BUFFER_FLAG_MAPPED };
            if let Err(error) = self.library.free_host_buffer(&mut buffer) { eprintln!("freeing an echo frame: {error:#}"); }
        }
    }
}
impl ReplyFrame for EchoFrame {
    fn len(&self) -> usize { self.bytes }
    fn device_address(&self) -> Option<u64> { Some(self.host as u64) }
}
impl Drop for EchoFrame {
    fn drop(&mut self) {
        // SAFETY: a pinned buffer of `buffers`, which this frame keeps alive.
        unsafe { std::ptr::write_bytes(self.host as *mut u8, 0x7f, self.capacity) };
        self.buffers.released.fetch_add(1, Ordering::SeqCst);
        self.buffers.pools[self.rank].lock().unwrap().push((self.host, self.capacity));
    }
}

/// An in-process "Spark world" for the GPU exchange test: each rank answers a
/// request with its rows scaled by `rank + 1` (BF16 bit patterns), from its
/// own thread-free reply queue, a few polls after the post; rank r arrives
/// `r * stagger` after rank 0. Ranks in `landing` write their rows straight
/// into device planes, the way GPUDirect landing does (here by a blocking H2D
/// copy the "NIC" finishes before it reports the wave); the others arrive in
/// pooled mapped pinned frames ([`EchoFrame`]), at most `depth` per rank held
/// at once (a receive ring).
struct EchoWorld {
    library: std::sync::Arc<NativeLibrary>,
    ranks: usize,
    row_bytes: usize,
    landing: u8,
    /// Each rank's reserve range base (an integer: it crosses to the worker).
    ranges: Vec<usize>,
    /// Each layer's input rows: a request must carry exactly its layer's.
    inputs: Vec<Vec<u8>>,
    /// The exchange's counters, set once it started (diagnosis).
    words: Arc<std::sync::OnceLock<Words>>,
    /// A rank's rows arrive this long after the post (a Spark round trip).
    delay: Duration,
    /// The worker thread's CPU seconds and wall time over the run.
    cpu: Option<(f64, Instant)>,
    spent: Option<(f64, f64)>,
    /// Rank r's rows arrive `r * stagger` after rank 0's.
    stagger: Duration,
    buffers: Arc<EchoBuffers>,
}
struct EchoWave { offset: usize, rows: Vec<Vec<u8>>, polls: usize, posted: Instant, sent: u8 }

impl EchoWorld {
    /// A ring of `depth` replies per rank (two frame buffers of
    /// `frame_bytes` each per reply, offset by 4 bytes, so frames start 4-byte
    /// aligned like real payloads after their row indices).
    #[allow(clippy::too_many_arguments)]
    fn new(library: Arc<NativeLibrary>, ranks: usize, row_bytes: usize, landing: u8, ranges: Vec<usize>,
        inputs: Vec<Vec<u8>>, words: Arc<std::sync::OnceLock<Words>>, delay: Duration, stagger: Duration,
        depth: usize, frame_bytes: usize) -> Result<Self> {
        let buffers = Arc::new(EchoBuffers { library: library.clone(), owned: Mutex::new(Vec::new()),
            pools: (0..ranks).map(|_| Mutex::new(Vec::new())).collect(), released: AtomicUsize::new(0) });
        for rank in 0..ranks {
            for _ in 0..2 * depth {
                let host = library.alloc_host_buffer(frame_bytes + 16, crate::shared::memory::TEST)?;
                buffers.owned.lock().unwrap().push((host.ptr as usize, host.bytes));
                buffers.pools[rank].lock().unwrap().push((host.ptr as usize + 4, frame_bytes));
            }
        }
        Ok(Self { library, ranks, row_bytes, landing, ranges, inputs, words, delay, cpu: None, spent: None,
            stagger, buffers })
    }
    fn frame(&self, rank: usize, rows: &[u8]) -> Result<EchoFrame> {
        let (host, capacity) = self.buffers.pools[rank].lock().unwrap().pop()
            .with_context(|| format!("rank {rank}'s receive ring ran dry"))?;
        ensure!(rows.len() <= capacity, "echo frame too small");
        // SAFETY: a free pooled pinned buffer of `capacity` bytes.
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), host as *mut u8, rows.len()) };
        Ok(EchoFrame { host, bytes: rows.len(), capacity, rank, buffers: self.buffers.clone() })
    }
}

fn library_path() -> Result<std::ffi::OsString> {
    std::env::var_os("CUTEAFD_PLANE_UPLOAD_LIBRARY").context("set CUTEAFD_PLANE_UPLOAD_LIBRARY")
}

fn rank_rows(hidden: &[u8], rank: usize) -> Vec<u8> {
    hidden.chunks_exact(2).flat_map(|word| {
        let value = f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16) * (rank as f32 + 1.0);
        ((value.to_bits() >> 16) as u16).to_le_bytes()
    }).collect()
}

impl Transport for EchoWorld {
    type Wave = EchoWave;
    type Frame = EchoFrame;
    fn dispatch(&mut self, request: &ExpertProtocolV2Request, landing: Option<&[cuteafd_transport::LandingSlice]>)
        -> Result<EchoWave> {
        // A landing link places every wave; a host-receive link names none.
        ensure!(landing.is_some() == (self.landing != 0), "landing slices: {landing:?}, landing ranks {:#b}", self.landing);
        let offset = landing.map_or(0, |slices| slices[0].offset);
        ensure!(landing.is_none_or(|slices| slices.len() == self.ranks && slices.iter().all(|s| s.offset == offset
            && s.bytes >= request.header.row_count as usize * self.row_bytes)), "landing slices disagree: {landing:?}");
        let hidden = request.hidden_payload.as_ref();
        ensure!(hidden.len() == request.header.row_count as usize * self.row_bytes, "echo rows differ");
        let layer = request.header.layer_id as usize;
        if hidden != self.inputs[layer].as_slice() {
            // Snapshot now, then again later: still arriving (own layer
            // later) or overwritten (a later layer)?
            let words = self.words.get().copied();
            let counters = || words.map(|w| (w.load(Counter::Landed), w.load(Counter::Staged(0)), w.load(Counter::Consumed(0))));
            let mut report = Vec::new();
            for delay_us in [0u64, 50, 500, 5000, 20000] {
                std::thread::sleep(Duration::from_micros(delay_us));
                let snapshot: Vec<u8> = hidden.to_vec();
                let matches = self.inputs.iter().position(|input| input.as_slice() == snapshot.as_slice());
                let differ = snapshot.iter().zip(&self.inputs[layer]).filter(|(a, b)| a != b).count();
                let first = snapshot.iter().zip(&self.inputs[layer]).position(|(a, b)| a != b);
                report.push(format!("+{delay_us}us: differ {differ} first {first:?} matches {matches:?} \
                    (landed, staged, consumed) {:?}", counters()));
            }
            anyhow::bail!("request for layer {layer}: {}", report.join("; "));
        }
        if self.cpu.is_none() { self.cpu = Some((cuteafd_ffi::thread_cpu_seconds()?, Instant::now())); }
        Ok(EchoWave { offset, rows: (0..self.ranks).map(|rank| rank_rows(hidden, rank)).collect(), polls: 0,
            posted: Instant::now(), sent: 0 })
    }
    fn poll(&mut self, wave: &mut EchoWave, sink: &mut dyn FnMut(usize, u32, EchoFrame) -> Result<()>)
        -> Result<Option<u8>> {
        wave.polls += 1;
        if wave.polls < 3 { return Ok(None); }
        let age = wave.posted.elapsed();
        for (rank, rows) in wave.rows.iter().enumerate() {
            if wave.sent & (1 << rank) != 0 || age < self.delay + self.stagger * rank as u32 { continue; }
            wave.sent |= 1 << rank;
            if self.landing & (1 << rank) != 0 {
                let ptr = self.ranges[rank] + wave.offset;
                self.library.copy_h2d(CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes: rows.len(),
                    ..Default::default() }, rows)?;
            } else {
                // Two frames per rank, row-indexed, as chunked replies arrive.
                let half = (rows.len() / self.row_bytes / 2) * self.row_bytes;
                let (first, second) = (self.frame(rank, &rows[..half])?, self.frame(rank, &rows[half..])?);
                sink(rank, 0, first)?;
                sink(rank, (half / self.row_bytes) as u32, second)?;
            }
        }
        let all = if self.ranks == 8 { u8::MAX } else { (1u8 << self.ranks) - 1 };
        if wave.sent != all { return Ok(None); }
        if let Some((cpu, wall)) = self.cpu {
            self.spent = Some((cuteafd_ffi::thread_cpu_seconds()? - cpu, wall.elapsed().as_secs_f64()));
        }
        Ok(Some(self.landing))
    }
    fn timeout(&self) -> Duration { Duration::from_secs(10) }
    fn abandon(&mut self) {}
    fn retained_reply_slots(&self) -> Vec<usize> {
        // Two frames per reply here: a ring of `2 * depth` frames holds `depth` waves.
        self.buffers.pools.iter().map(|pool| pool.lock().unwrap().len() / 2).collect()
    }
}

/// GPU gate: a whole decode step (80 layers, one slot) and prefill runs
/// (several slots) queued ahead on one stream through the real exchange:
/// counters in mapped memory, stream waits and writes, staging copies,
/// pinned-rank uploads behind the wait, and the reduce. Each case runs its
/// layers at its fixed cut (slices placed per wave); the reduced output of
/// every layer must equal the host reference byte for byte. Opt in with
/// `CUTEAFD_PLANE_UPLOAD_LIBRARY` (the built native library).
#[test]
#[ignore = "requires a GPU and the native library (CUTEAFD_PLANE_UPLOAD_LIBRARY)"]
fn gpu_exchange_queues_a_step_ahead_and_lands_byte_exact() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    let path = std::env::var_os("CUTEAFD_PLANE_UPLOAD_LIBRARY").context("set CUTEAFD_PLANE_UPLOAD_LIBRARY")?;
    // SAFETY: the opt-in path names the built native library for this GPU.
    let library = std::sync::Arc::new(unsafe {
        NativeLibrary::load_for_experts(&path, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    crate::shared::inventory::preload_native_modules(&library)?;
    cuteafd_transport::set_verbs_host_native_library_path(std::path::PathBuf::from(&path))?;
    // The compact reducer sums rows of the explicitly selected expert hidden size
    // (V4.1 5120 here), so the planes are V4.1-shaped. Top-6 also takes the byte path of the
    // staging copy (24-byte route rows are not 16-byte multiples).
    let (hidden, topk) = (5120usize, 6usize);
    let row_bytes = hidden * 2;
    // (ranks, landing ranks, slots, rows, layers, delay, per-rank stagger).
    // The 800 us case models a Spark round trip and reports the worker
    // thread's CPU share. Slot rows scale the shared 2752-row unit down to
    // test size; 128 rows x 10 KiB x 4 pinned ranks crosses the per-rank pull
    // threshold (#815), so those waves pull rank by rank as each arrives.
    for (ranks, landing, slots, max_rows, layers, delay_us, stagger_us) in [
        (3usize, 0u8, 1usize, 16usize, 80u32, 0u64, 0u64),
        (4, 0b0101, 1, 64, 80, 0, 0), (3, 0b111, 1, 1, 80, 0, 0),
        (4, 0, 3, 128, 36, 0, 0), (4, 0, 3, 128, 36, 200, 300), (4, 0, 4, 64, 36, 0, 0),
        (6, 0b100001, 3, 128, 36, 0, 100),
        (4, 0b1111, 3, 128, 36, 0, 0), (3, 0b111, 1, 1, 80, 800, 0)] {
        let (delay, stagger) = (Duration::from_micros(delay_us), Duration::from_micros(stagger_us));
        let cuts = [(slots, max_rows)];
        let reserve = slots * max_rows;
        let total = layers as usize;
        let ranges_owned = (0..ranks).map(|_| DeviceAllocation::new(&library, reserve * row_bytes, crate::shared::memory::TEST))
            .collect::<Result<Vec<_>>>()?;
        let ranges: Vec<CuteafdDeviceBuffer> = ranges_owned.iter().map(|range| range.buffer).collect();
        let max_layout = RouteStaging::new(max_rows, topk, row_bytes)?;
        let arenas = (0..slots).map(|_| StagingArena::new(max_layout.bytes)).collect::<Result<Vec<_>>>()?;
        let words = Arc::new(std::sync::OnceLock::new());
        // Each layer's rows at its cut's width (the widest rows the layer may carry).
        let widths: Vec<usize> = cuts.iter().flat_map(|&(_, rows)| std::iter::repeat_n(rows, layers as usize)).collect();
        let hosts: Vec<Vec<u8>> = (0..total).map(|layer| (0..widths[layer] * hidden).flat_map(|i| {
            // Multiples of 0.5 in [-2, 2]: every rank partial (x rank + 1) and
            // every sum over up to six ranks is exact in BF16, so the reference
            // does not depend on the reducer's summation order.
            // The first eight values carry the layer's bits (0 or 0.5), so
            // every layer's rows differ.
            let value = if i < 8 { ((layer >> i) & 1) as f32 / 2.0 } else { ((i * 7 + layer * 13) % 9) as f32 / 2.0 - 2.0 };
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        }).collect()).collect();
        // A ring as deep as the admitted slots: the exchange holds a wave's
        // frames until its reduce, so a shallower ring would run dry.
        let echo = EchoWorld::new(library.clone(), ranks, row_bytes, landing,
            ranges.iter().map(|range| range.ptr as usize).collect(), hosts.clone(), words.clone(), delay, stagger,
            slots, max_rows.div_ceil(2) * row_bytes)?;
        let geometry = crate::shared::wave_geometry::SlotGeometry::new(slots, max_rows)?;
        let intake = Intake { prefill: true, ranks, row_bytes, ranges, geometry, landing, placed: true, next_slot: 0, masked_routes: false };
        let storage = std::rc::Rc::new(ExchangeStorage::new(&library, &intake)?);
        let mut exchange = Waves::start(&library, intake, echo, Vec::new(), arenas, false, storage.clone())?;
        let _ = words.set(exchange.words());
        let stream = crate::shared::spark_intake::WarmStream::new(library.as_ref())?;
        let ids = DeviceAllocation::new(&library, max_rows * topk * 4, crate::shared::memory::TEST)?;
        let weights = DeviceAllocation::new(&library, max_rows * topk * 4, crate::shared::memory::TEST)?;
        // One input and one output per layer, all live until the end.
        let inputs = (0..total).map(|layer| DeviceAllocation::new(&library, widths[layer] * row_bytes, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        let outputs = (0..total).map(|layer| DeviceAllocation::new(&library, widths[layer] * row_bytes, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        let mut expected = Vec::new();
        for (layer, input) in inputs.iter().enumerate() {
            let host = &hosts[layer];
            library.copy_h2d(input.buffer, host)?;
            let sum: Vec<u8> = (0..widths[layer] * hidden).flat_map(|i| {
                let total: f32 = (0..ranks).map(|rank| {
                    let word = rank_rows(&host[2 * i..2 * i + 2], rank);
                    f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16)
                }).sum();
                ((total.to_bits() >> 16) as u16).to_le_bytes()
            }).collect();
            expected.push(sum);
        }
        let mut tickets = std::collections::VecDeque::new();
        let land = |exchange: &mut Waves<'_>, layer: usize, ticket: WaveTicket| -> Result<()> {
            let slot = ticket.slot();
            exchange.land(ticket, stream.raw())?;
            // SAFETY: planes, output and the null shared plane are live.
            unsafe { exchange.reduce(slot, std::ptr::null(),
                outputs[layer].buffer.ptr.cast(), widths[layer], stream.raw()) }
        };
        for (index, &(waves, rows)) in cuts.iter().enumerate() {
            assert_eq!(exchange.waves(), waves);
            let layout = RouteStaging::new(rows, topk, row_bytes)?;
            // The host queues every layer of this cut before the GPU runs the
            // first: send, land, reduce, consumed, back to back, with up to
            // `waves` waves in flight (prefill units).
            for layer in index * layers as usize..(index + 1) * layers as usize {
                if tickets.len() == waves {
                    let (layer, ticket) = tickets.pop_front().unwrap();
                    land(&mut exchange, layer, ticket)?;
                }
                let (h, l) = (hidden, layer);
                // SAFETY: ids, weights and the layer's input are live device buffers of the layout's extents.
                let ticket = unsafe { exchange.send(rows, rows * row_bytes, layout, [ids.buffer, weights.buffer, inputs[layer].buffer],
                    stream.raw(), false, Box::new(move |routes, wire| ExpertProtocolV2Request::new_bytes(l as u64 + 1, 1, l as u32,
                        h as u32, cuteafd_transport::ExpertV2Dtype::Bf16, (0..rows as u32).map(|row|
                            cuteafd_transport::ExpertProtocolV2RowDescriptor { row_id: row.into(),
                            source_kind: cuteafd_transport::ExpertV2SourceKind::Decode, source_request_id: 1,
                            token_position: row.into(), route_offset: row * topk as u32, route_count: topk as u32 })
                            .collect(), routes, wire)))? };
                tickets.push_back((layer, ticket));
            }
        }
        while let Some((layer, ticket)) = tickets.pop_front() { land(&mut exchange, layer, ticket)?; }
        stream.finish()?;
        healthy()?;
        let all = &expected;
        for (layer, (output, expected)) in outputs.iter().zip(all).enumerate() {
            let rows = widths[layer];
            let mut actual = vec![0u8; rows * row_bytes];
            library.copy_d2h_quiescent(&mut actual, output.buffer)?;
            if actual != *expected {
                let first = actual.iter().zip(expected.iter()).position(|(a, e)| a != e).unwrap();
                let bad = actual.chunks(row_bytes).zip(expected.chunks(row_bytes)).filter(|(a, e)| a != e).count();
                panic!("ranks={ranks} landing={landing:#b} cuts={cuts:?} layer {layer} differs: first byte {first}, \
                    {bad} of {rows} rows");
            }
        }
        let (echo, frames, _) = exchange.stop::<EchoWorld>()?;
        assert!(frames.is_empty(), "a stopped exchange whose waves were all consumed holds no frames");
        if landing != (1 << ranks) - 1 {
            assert_eq!(echo.buffers.released.load(Ordering::SeqCst), 2 * total * (ranks - landing.count_ones() as usize),
                "every pinned frame went back to its ring");
        }
        let share = echo.spent.map(|(cpu, wall)| format!(", worker CPU {:.0}% of {:.1} ms", 100.0 * cpu / wall, wall * 1e3))
            .filter(|_| delay_us > 0).unwrap_or_default();
        eprintln!("exchange ranks={ranks} landing={landing:#b} cuts={cuts:?}: {total} layers byte-exact{share}");
    }
    Ok(())
}

/// #784: terminal teardown closes the exchange with waves still in flight
/// (an engine that stopped mid-step) and gets its transport back to quiesce
/// and release the QPs; the worker reports the abandoned waves and releases
/// every wait it was queued, so no stream blocks behind them.
#[test]
#[ignore = "requires a GPU and the native library (CUTEAFD_PLANE_UPLOAD_LIBRARY)"]
fn gpu_terminal_close_returns_the_transport_with_waves_in_flight() -> Result<()> {
    terminal_close_with_codec(false)
}

#[test]
#[ignore = "requires a GPU and native codec exports; run alone (--exact)"]
fn gpu_compressed_close_retains_reducer_and_reset_reuses_storage() -> Result<()> {
    cuteafd_core::spark_reply::set_requested(cuteafd_core::spark_reply::SparkReplyFormats {
        prefill: Some(cuteafd_core::SparkReplyFormat::Nvfp4), decode: Some(cuteafd_core::SparkReplyFormat::Nvfp4) })
        .map_err(anyhow::Error::msg)?;
    terminal_close_with_codec(true)
}

#[test]
#[ignore = "requires a GPU and native codec exports; run alone (--exact)"]
fn gpu_decode_reduction_captured_before_first_wave_reads_replay_format() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    use cuteafd_core::{SparkReplyFormat::Fp8, spark_reply::SparkReplyFormats};
    cuteafd_core::spark_reply::set_requested(SparkReplyFormats { prefill: None, decode: Some(Fp8) })
        .map_err(anyhow::Error::msg)?;
    let path = library_path()?;
    // SAFETY: the opt-in path names the matching built native library.
    let library = Arc::new(unsafe {
        NativeLibrary::load_for_experts(&path, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    crate::shared::inventory::preload_native_modules(&library)?;
    let (hidden, rows, ranks) = (5120usize, 8usize, 2usize);
    let row_bytes = hidden * 2;
    let planes = (0..ranks).map(|_| DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
    let ranges = planes.iter().map(|plane| plane.buffer).collect::<Vec<_>>();
    let words = Arc::new(std::sync::OnceLock::new());
    let echo = EchoWorld::new(library.clone(), ranks, row_bytes, 3,
        ranges.iter().map(|range| range.ptr as usize).collect(), Vec::new(), words.clone(), Duration::ZERO,
        Duration::ZERO, 1, rows * row_bytes)?;
    let intake = Intake { prefill: false, ranks, row_bytes, ranges,
        geometry: crate::shared::wave_geometry::SlotGeometry::new(1, rows)?, landing: 3, placed: true, next_slot: 0, masked_routes: false };
    let storage = std::rc::Rc::new(ExchangeStorage::new(&library, &intake)?);
    let layout = RouteStaging::new(rows, 6, row_bytes)?;
    let exchange = Waves::start(&library, intake, echo, Vec::new(), vec![StagingArena::new(layout.bytes)?], false, storage)?;
    let binding = exchange.reduction(0)?;
    assert!(binding.fused.is_some(), "decode format is bound before any host-observed wave");
    let stream = crate::shared::spark_intake::WarmStream::new(library.as_ref())?;
    let output = DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST)?;
    // Warm module loading before capture. The mode defaults to BF16.
    for plane in &planes { library.copy_h2d(plane.buffer, &vec![0; rows * row_bytes])?; }
    // SAFETY: all planes, mode, output and stream survive the captured graph and drainage.
    let graph = unsafe {
        binding.launch(&library, std::ptr::null(), output.buffer.ptr.cast(), rows, stream.raw())?;
        library.cuda_stream_synchronize(stream.raw())?;
        library.cuda_graph_begin_capture(stream.raw())?;
        binding.launch(&library, std::ptr::null(), output.buffer.ptr.cast(), rows, stream.raw())?;
        let raw = library.cuda_graph_end_capture_for_test(stream.raw())?;
        crate::shared::decode_graph::GraphOwner::new(&library, library.cuda_get_device()?, raw, binding)?
    };
    for mode in [0u32, 1, 2, 0, 2, 1] {
        let payload: Vec<u8> = match mode {
            0 => (0..rows * hidden).flat_map(|_| 0x3f80u16.to_le_bytes()).collect(),
            1 => (0..rows).flat_map(|_| [vec![0x38; hidden], vec![127; hidden / 32]].concat()).collect(),
            _ => (0..rows).flat_map(|_| [vec![0x22; hidden / 2], vec![0x38; hidden / 16]].concat()).collect(),
        };
        for plane in &planes { library.copy_h2d(plane.buffer, &payload)?; }
        exchange.words.store(Counter::ReplyFormat(0), mode);
        // SAFETY: graph and all captured resources remain live; mode/planes were published before replay.
        unsafe { library.cuda_graph_launch(graph.raw, stream.raw())?; }
        // SAFETY: this live stream has no concurrent writers.
        unsafe { library.cuda_stream_synchronize(stream.raw())?; }
        let mut actual = vec![0; rows * row_bytes];
        library.copy_d2h_quiescent(&mut actual, output.buffer)?;
        assert!(actual.chunks_exact(2).all(|b| b == 0x4000u16.to_le_bytes()), "replay mode {mode}");
    }
    drop(graph);
    exchange.stop::<EchoWorld>()?;
    Ok(())
}

fn terminal_close_with_codec(compressed: bool) -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    let path = std::env::var_os("CUTEAFD_PLANE_UPLOAD_LIBRARY").context("set CUTEAFD_PLANE_UPLOAD_LIBRARY")?;
    // SAFETY: the opt-in path names the built native library for this GPU.
    let library = std::sync::Arc::new(unsafe {
        NativeLibrary::load_for_experts(&path, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    crate::shared::inventory::preload_native_modules(&library)?;
    cuteafd_transport::set_verbs_host_native_library_path(std::path::PathBuf::from(&path))?;
    let (hidden, topk, ranks, rows, waves, layers) = (5120usize, 6usize, 3usize,
        if compressed { 65usize } else { 4usize }, 2usize, 4usize);
    let row_bytes = hidden * 2;
    let owner = crate::shared::spark_intake::SparkIntake::with_waves(&library,
        crate::shared::spark_intake::IntakeMode::Pinned, ranks, rows, row_bytes, waves)?;
    let ranges = owner.ranges();
    let layout = RouteStaging::new(rows, topk, row_bytes)?;
    let arenas = (0..waves).map(|_| StagingArena::new(layout.bytes)).collect::<Result<Vec<_>>>()?;
    let words = Arc::new(std::sync::OnceLock::new());
    let hosts: Vec<Vec<u8>> = (0..layers).map(|_| vec![0u8; rows * row_bytes]).collect();
    // Replies take a minute: every wave is still in flight when teardown
    // closes, and anything that waited for one (or for the echo's 10 s
    // no-progress deadline) would overrun `PROMPT` by far.
    const PROMPT: Duration = Duration::from_secs(5);
    let echo = EchoWorld::new(library.clone(), ranks, row_bytes, 0, ranges.iter().map(|range| range.ptr as usize).collect(),
        hosts, words.clone(), Duration::from_secs(60), Duration::ZERO, waves, rows * row_bytes)?;
    let geometry = crate::shared::wave_geometry::SlotGeometry::new(waves, rows)?;
    let intake = Intake { prefill: true, ranks, row_bytes, ranges, geometry, landing: 0, placed: true, next_slot: 0, masked_routes: false };
    let ledger_owner = "test/reply-codec-terminal-close";
    let device = library.cuda_get_device()?;
    let receipt = || {
        cuteafd_ffi::memory_ledger::snapshot().rows.iter().filter(|row|
            row.key.space == cuteafd_ffi::memory_ledger::Space::Device && row.key.device == device
                && row.key.owner == Some(ledger_owner) && row.key.scope == "spark-intake/reply_codec")
            .fold((0usize, 0usize), |(bytes, allocations), row| (bytes + row.bytes, allocations + row.allocations))
    };
    assert_eq!(receipt(), (0, 0));
    let storage = {
        let _owner = cuteafd_ffi::memory_ledger::owner(ledger_owner);
        owner.exchange_storage(&intake)?
    };
    let expected_receipt = (0, 0);
    assert_eq!(receipt(), expected_receipt, "fused decode/reduce allocates no codec scratch");
    let weak = std::rc::Rc::downgrade(&storage);
    let control = storage.control.buffer.ptr;
    let pull_block = storage.pull_block.as_ref().unwrap().buffer.ptr;
    let reducer = storage.reply_reduce.as_ref().map(std::rc::Rc::as_ptr);
    assert_eq!(reducer.is_some(), compressed);
    assert!(owner.exchange_storage(&intake).is_err(), "live exchange storage must not be reset");
    let mut exchange = Waves::start(&library, intake, echo, Vec::new(), arenas, false, storage)?;
    let _ = words.set(exchange.words());
    let stream = crate::shared::spark_intake::WarmStream::new(library.as_ref())?;
    let ids = DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?;
    let weights = DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?;
    let input = DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST)?;
    let mut tickets = Vec::new();
    for layer in 0..waves {
        let h = hidden;
        // SAFETY: ids, weights and input are live device buffers of the layout's extents.
        tickets.push(unsafe { exchange.send(rows, rows * row_bytes, layout, [ids.buffer, weights.buffer, input.buffer], stream.raw(), compressed && rows > 64,
            Box::new(move |routes, wire| ExpertProtocolV2Request::new_bytes(layer as u64 + 1, 1, layer as u32,
                h as u32, cuteafd_transport::ExpertV2Dtype::Bf16, (0..rows as u32).map(|row|
                    cuteafd_transport::ExpertProtocolV2RowDescriptor { row_id: row.into(),
                    source_kind: if compressed { cuteafd_transport::ExpertV2SourceKind::Prefill }
                        else { cuteafd_transport::ExpertV2SourceKind::Decode }, source_request_id: 1,
                    token_position: row.into(), route_offset: row * topk as u32, route_count: topk as u32 })
                    .collect(), routes, wire)))? });
    }
    std::thread::sleep(Duration::from_millis(20));
    assert!(!tickets.iter().any(|ticket| exchange.landed(ticket)), "replies must still be in flight");
    // The first wave's landing is queued as a layer's collect would queue it:
    // a device wait on the reply, a second away. The second stays unlanded.
    let first = tickets.remove(0);
    exchange.land(first, stream.raw())?;
    let started = std::time::Instant::now();
    let (echo, frames, result) = exchange.close::<EchoWorld>()?;
    assert!(frames.is_empty(), "no reply arrived, so none is held");
    assert!(started.elapsed() < PROMPT, "close must not wait out the in-flight replies");
    let error = result.expect_err("closing with waves in flight reports them");
    assert!(format!("{error:#}").contains("outstanding"), "{error:#}");
    assert_eq!(echo.ranks, ranks, "the transport comes back to the link");
    // Both queued waits and queued pull descriptor loads still own storage
    // after the consuming close returned, before any stream synchronization.
    assert!(weak.upgrade().is_some());
    assert_eq!(weak.upgrade().unwrap().control.buffer.ptr, control);
    assert_eq!(weak.upgrade().unwrap().pull_block.as_ref().unwrap().buffer.ptr, pull_block);
    assert_eq!(receipt(), expected_receipt, "close retains queued codec storage before drainage");
    // The landing wait queued behind an abandoned wave was released (a
    // worker that did not release it would leave this stream blocked).
    stream.finish()?;
    let geometry = Intake { prefill: true, ranks, row_bytes, ranges: owner.ranges(), geometry: owner.geometry(),
        landing: 0, placed: true, next_slot: 0, masked_routes: false };
    let reset = owner.exchange_storage(&geometry)?;
    assert_eq!(reset.control.buffer.ptr, control, "reset reuses counters");
    assert_eq!(reset.pull_block.as_ref().unwrap().buffer.ptr, pull_block, "reset reuses descriptors");
    assert_eq!(reset.reply_reduce.as_ref().map(std::rc::Rc::as_ptr), reducer, "reset reuses the prebound reducer");
    assert_eq!(receipt(), expected_receipt, "reset allocates no additional codec storage");
    assert_eq!(reset.control.bytes().iter().copied().max(), Some(0));
    assert_eq!(reset.pull_block.as_ref().unwrap().bytes().iter().copied().max(), Some(0));
    drop(reset);
    owner.terminal_release_payloads()?;
    assert!(weak.upgrade().is_none(), "only proved terminal drainage releases storage");
    assert_eq!(receipt(), (0, 0), "terminal release removes the codec ledger owner");
    eprintln!("reply codec receipt: bytes={} allocations={} ranks={ranks} slots={waves} rows={rows}; retained through close, reused on reset, released after drain",
        expected_receipt.0, expected_receipt.1);
    assert!(started.elapsed() < PROMPT, "the queued landing waited out the reply");
    drop(tickets);
    Ok(())
}

/// #784: no link path drops its started exchange without taking the
/// transport back (the exchange owns it once started).
#[test]
fn link_teardown_and_reset_take_the_transport_back_from_the_exchange() {
    let link = include_str!("spark_intake.rs");
    for name in ["pub fn terminal_quiesce(&mut self)", "pub fn reset_connections(&mut self)"] {
        let body = link.split(name).nth(1).unwrap().split("\n    }\n").next().unwrap();
        let stop = if name.contains("reset") { "exchange.cancel::<SparkExperts>()?" } else { "exchange.close::<SparkExperts>()?" };
        assert!(body.contains(stop) && body.contains("self.transport = Some(transport);")
            && !body.contains("drop(exchange)"), "{name}: {body}");
    }
    // A reset re-opens the sessions before the exchange restarts: its device
    // landing mask is read from the live sessions, as after bootstrap.
    let reset = link.split("pub fn reset_connections(&mut self)").nth(1).unwrap().split("\n    }\n").next().unwrap();
    let reopened = reset.find("transport.bootstrap(shape)?").expect("reset re-opens the sessions");
    assert!(reopened < reset.find("self.start()").unwrap(), "{reset}");
}

/// Block-mode pacing spins through the hybrid window: a decode wave (Kimi
/// K3's 0.6-0.7 ms per-layer round) never sleeps, however early it is in its
/// expected duration; only a wait past 50 ms sleeps, and only while early.
#[test]
fn pacing_spins_through_the_hybrid_window_before_sleeping() {
    let window = cuteafd_transport::wait_policy::BLOCK_SPIN.as_secs_f64();
    assert_eq!(window, 0.050);
    // A Kimi layer round: early in its mean, but inside the window.
    assert!(!Pace::early(Some(700e-6), 100e-6));
    assert!(!Pace::early(Some(700e-6), 400e-6));
    // A long wave: still spins for the window, then sleeps while early.
    assert!(!Pace::early(Some(0.250), 0.025));
    assert!(Pace::early(Some(0.250), 0.060));
    // Late in its expected duration: spins again.
    assert!(!Pace::early(Some(0.250), 0.200));
    // No mean yet: never sleeps.
    assert!(!Pace::early(None, 0.080));
}

/// A CPU receive ring for the [`Native`] backend tests (#815): each rank holds
/// `depth` receive slots; a reply takes a free one, and the transport refuses
/// to post a wave while any rank has none free. Frames are plain host
/// buffers; dropping one returns its slot.
struct Ring {
    ranks: usize,
    depth: usize,
    rows: usize,
    row_bytes: usize,
    /// Per rank: free slot buffers (address, bytes).
    free: Vec<Arc<Mutex<Vec<(usize, usize)>>>>,
    /// Per rank: arrivals per poll pass (rank r answers on pass r + 1).
    posted: Arc<AtomicUsize>,
    _buffers: Vec<Vec<u8>>,
    fail_poll_after: Option<usize>,
    /// Polls before a wave's replies start arriving (a slow wire).
    hold_polls: usize,
    /// A rank that never answers (a dead or stalled Spark).
    silent_rank: Option<usize>,
    payload_bytes: Option<usize>,
    request_bytes: Option<Vec<u8>>,
    landing_slices: Vec<(usize, usize)>,
    /// Waves given up after a failure / for a deliberate reset.
    abandoned: Arc<AtomicUsize>,
    cancelled: Arc<AtomicUsize>,
}
struct RingFrame { address: usize, bytes: usize, capacity: usize, free: Arc<Mutex<Vec<(usize, usize)>>> }
impl ReplyFrame for RingFrame {
    fn len(&self) -> usize { self.bytes }
    fn device_address(&self) -> Option<u64> { Some(self.address as u64) }
}
impl Drop for RingFrame {
    fn drop(&mut self) { self.free.lock().unwrap().push((self.address, self.capacity)); }
}
struct RingWave { passes: usize, sent: u8, bytes: usize }

impl Ring {
    fn new(ranks: usize, depth: usize, rows: usize, row_bytes: usize) -> Self {
        let mut buffers = Vec::new();
        let free = (0..ranks).map(|_| {
            let slots = (0..depth).map(|_| {
                let mut buffer = vec![0u8; rows * row_bytes];
                let entry = (buffer.as_mut_ptr() as usize, buffer.len());
                buffers.push(buffer);
                entry
            }).collect();
            Arc::new(Mutex::new(slots))
        }).collect();
        Self { ranks, depth, rows, row_bytes, free, posted: Arc::new(AtomicUsize::new(0)), _buffers: buffers,
            fail_poll_after: None, hold_polls: 0, silent_rank: None, payload_bytes: None, request_bytes: None, landing_slices: Vec::new(), abandoned: Arc::new(AtomicUsize::new(0)),
            cancelled: Arc::new(AtomicUsize::new(0)) }
    }
}

impl Transport for Ring {
    type Wave = RingWave;
    type Frame = RingFrame;
    fn dispatch(&mut self, request: &ExpertProtocolV2Request, landing: Option<&[cuteafd_transport::LandingSlice]>)
        -> Result<RingWave> {
        // A wave needs a free receive on every rank (an RC SEND into an empty
        // receive queue stalls the link).
        for (rank, free) in self.free.iter().enumerate() {
            ensure!(!free.lock().unwrap().is_empty(), "rank {rank}'s receive ring is dry at post");
        }
        self.posted.fetch_add(1, Ordering::SeqCst);
        self.request_bytes = request.encode().ok();
        self.landing_slices = landing.unwrap_or_default().iter().map(|s| (s.offset, s.bytes)).collect();
        Ok(RingWave { passes: 0, sent: 0, bytes: self.payload_bytes.unwrap_or(request.header.row_count as usize * self.row_bytes) })
    }
    fn poll(&mut self, wave: &mut RingWave, sink: &mut dyn FnMut(usize, u32, RingFrame) -> Result<()>)
        -> Result<Option<u8>> {
        wave.passes += 1;
        if let Some(limit) = self.fail_poll_after { ensure!(wave.passes <= limit, "injected receive failure"); }
        for rank in 0..self.ranks {
            if wave.sent & (1 << rank) != 0 || wave.passes <= rank + self.hold_polls
                || self.silent_rank == Some(rank) { continue; }
            let (address, bytes) = self.free[rank].lock().unwrap().pop()
                .with_context(|| format!("rank {rank}'s receive ring ran dry"))?;
            wave.sent |= 1 << rank;
            ensure!(wave.bytes <= bytes, "reply larger than its receive");
            sink(rank, 0, RingFrame { address, bytes: wave.bytes, capacity: bytes, free: self.free[rank].clone() })?;
        }
        Ok((wave.sent.count_ones() as usize == self.ranks).then_some(0))
    }
    fn timeout(&self) -> Duration { Duration::from_secs(5) }
    fn abandon(&mut self) { self.abandoned.fetch_add(1, Ordering::SeqCst); }
    fn cancel(&mut self) { self.cancelled.fetch_add(1, Ordering::SeqCst); }
    fn retained_reply_slots(&self) -> Vec<usize> { vec![self.depth; self.ranks] }
}

/// The real [`Native`] backend over a [`Ring`], with host memory for the
/// mapped control and descriptor blocks.
fn ring_backend(ring: Ring, slots: usize) -> (Native<Ring>, Vec<u8>, Vec<u8>) {
    let mut control = vec![0u8; Counter::words(slots) * LINE + LINE];
    let mut pulls = vec![0u8; Pulls::bytes(slots) + PULL_STRIDE];
    let words = Words { base: (control.as_mut_ptr() as usize).next_multiple_of(LINE), slots };
    let pulls_at = Pulls { base: (pulls.as_mut_ptr() as usize).next_multiple_of(16) };
    let ranks = ring.ranks;
    let row_bytes = ring.row_bytes;
    (Native { transport: ring, reply_formats: cuteafd_core::spark_reply::SparkReplyFormats::default(), reply_payloads: vec![0; slots],
        prefill_rows: 0, compressed_prefill_rows: 0, mixed_decode_rows: 0, timing: false, arenas: Vec::new(), unstaged_rows: bytes::Bytes::new(), words, pulls: pulls_at, slots, ranks, row_bytes, landing: 0,
        placed: true, receiving: (0..ranks).map(|_| (0, Vec::new(), Vec::new())).collect(), retained: VecDeque::new(), route_observer: None, decode_wave: None, pre_read_delay_ns: Arc::default() },
        control, pulls)
}

fn built_job(sequence: u32, slot: usize, rows: usize, uses: &[u32], fences: Vec<(usize, u32)>) -> Job {
    let mut request = ExpertProtocolV2Request::new_bytes(sequence.into(), 1, 0, 4, cuteafd_transport::ExpertV2Dtype::Bf16,
        Vec::new(), Vec::new(), bytes::Bytes::new()).unwrap();
    // The fake ring sizes each reply by the request's rows.
    request.header.row_count = rows as u32;
    Job { sequence, slot, rows, payload_bytes: rows * 16, source: Source::Built(request), consumed: fences, slice: (0, rows * 16),
        release: uses[slot] + 1, sent: Instant::now() }
}

#[test]
fn pull_replies_do_not_inherit_a_masked_layer_when_workers_reuse_sequence_one() -> Result<()> {
    use cuteafd_transport::{ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind::{Decode, Prefill}};
    use crate::shared::experts::{cache::trace::SwapTrace, pull::Stamps};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("trace.jsonl");
    let trace = SwapTrace::open(&path)?;
    let stamps = Stamps::default();
    for (source_kind, masked) in [(Decode, true), (Prefill, true), (Decode, false)] {
        let (mut backend, _control, _pulls) = ring_backend(Ring::new(1, 1, 1, 16), 1);
        let mut job = built_job(1, 0, 1, &[0], Vec::new());
        let request = ExpertProtocolV2Request::new_bytes(1, 1, 7, 8, ExpertV2Dtype::Bf16,
            vec![ExpertProtocolV2RowDescriptor { row_id: 0, source_kind, source_request_id: 1,
                token_position: 0, route_offset: 0, route_count: 1 }],
            vec![ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 }],
            bytes::Bytes::from(vec![0; 16]))?;
        job.source = Source::Built(if masked { request.with_masked_routes(vec![1])? } else { request });
        let (send, inbox) = mpsc::channel();
        send.send(Command::Wave(job)).unwrap();
        drop(send);
        assert_eq!(run_worker_with_trace(&mut backend, &inbox, HANG, false, Some(&trace), || Some(&stamps)).0?, Stop::Closed);
        // Native::publish marks the process trace. Mirror it for this test's private trace
        // so the next worker sees the preceding worker's landed stamp for sequence 1.
        trace.landed(1);
    }
    drop(trace);
    let replies: Vec<serde_json::Value> = std::fs::read_to_string(path)?.lines()
        .map(|line| serde_json::from_str(line).unwrap()).filter(|v: &serde_json::Value| v["type"] == "pull_replies")
        .map(|v| v["rows"][0].clone()).collect();
    assert_eq!(replies.len(), 3);
    for (index, row) in replies.iter().enumerate() {
        assert_eq!(row[1], index + 1, "landing numbers continue across worker resets");
        assert_eq!(row[2], 1);
        assert_eq!(row[3], serde_json::json!((index == 0).then_some(7)));
    }
    Ok(())
}

#[test]
fn exchange_timing_posts_and_arrivals_are_opt_in() -> Result<()> {
    struct Writer(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    for timing in [false, true] {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer = bytes.clone();
        let subscriber = tracing_subscriber::fmt().without_time().with_ansi(false)
            .with_writer(move || Writer(writer.clone())).finish();
        let _guard = cuteafd_core::test_tracing::set_default(subscriber);
        let (mut backend, _control, _pulls) = ring_backend(Ring::new(2, 1, 1, 16), 1);
        backend.timing = timing;
        let job = built_job(42, 0, 1, &[0], Vec::new());
        let info = WaveInfo { sequence: 42, slot: 0, rows: 1, payload_bytes: 16, slice: job.slice, release: 1 };
        let mut wave = backend.post(job)?;
        while !backend.poll(&mut wave, &info)? {}
        let output = String::from_utf8(bytes.lock().unwrap().clone())?;
        if timing {
            let posted = output.lines().find(|line| line.contains("spark exchange wave posted")).unwrap();
            for field in ["sequence=42", "slot=0", "request_id=42", "layer_id=0", "rows=1", "payload_bytes=16"] {
                assert!(posted.contains(field), "missing {field}: {posted}");
            }
            for rank in 0..2 {
                assert!(output.lines().any(|line| line.contains("spark exchange rank arrived")
                    && line.contains("sequence=42") && line.contains(&format!("rank={rank}"))), "{output}");
            }
        } else { assert!(output.is_empty(), "{output}"); }
    }
    Ok(())
}

/// #815: reply frames stay in their receive slots until their wave's reduce
/// is consumed, so the ring bounds the waves in flight. At the deepest
/// admission (4 slots, every one landed and unread while the engine queues
/// ahead), with decode-sized and prefill-sized waves interleaved on the one
/// link as a decode lane and prefill units share it, a ring of exactly 4
/// never blocks a post on a slot that only a later wave's consumed frees; the
/// arrivals and descriptors are published per rank, and every frame goes back
/// once consumed. The bound is tight: one receive fewer runs the ring dry.
#[test]
fn retained_frames_never_starve_the_ring_at_the_deepest_admission() {
    for slots in 1..=4usize {
        let (ranks, rows, row_bytes) = (4usize, 8usize, 16usize);
        let ring = Ring::new(ranks, slots, rows, row_bytes);
        check_reply_ring(&ring.retained_reply_slots(), 0b1111, slots).unwrap();
        let free = ring.free.clone();
        let (mut backend, _control, _pulls) = ring_backend(ring, slots);
        let world_words = backend.words;
        let (jobs, inbox) = mpsc::channel();
        let total = 40u32;
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let result = run_worker(&mut backend, &inbox, HANG, false);
                (result, backend)
            });
            // The engine: every slot's wave queued at once (as prefill units
            // queue ahead), each reduced only `slots` waves later.
            let mut uses = vec![0u32; slots];
            let mut unread = VecDeque::new();
            for sequence in 1..=total {
                let slot = (sequence as usize - 1) % slots;
                if unread.len() == slots {
                    let (old, old_slot): (u32, usize) = unread.pop_front().unwrap();
                    let started = Instant::now();
                    while !reached(world_words.load(Counter::Landed), old) {
                        if worker.is_finished() { panic!("worker ended early: {:?}", worker.join().unwrap().0 .0); }
                        assert!(started.elapsed() < HANG, "wave {old} never landed ({slots} slots)");
                        std::thread::yield_now();
                    }
                    // Every rank arrived and published its frame before `landed`.
                    for rank in 0..ranks {
                        assert!(reached(world_words.load(Counter::Arrived(rank)), old), "rank {rank} of wave {old}");
                    }
                    uses[old_slot] += 1;
                    world_words.store(Counter::Consumed(old_slot), uses[old_slot]);
                }
                // Odd waves decode-sized (one row), even ones prefill-sized.
                let width = if sequence % 2 == 1 { 1 } else { rows };
                jobs.send(Command::Wave(built_job(sequence, slot, width, &uses, vec![(slot, uses[slot])]))).unwrap();
                unread.push_back((sequence, slot));
            }
            while let Some((old, old_slot)) = unread.pop_front() {
                let started = Instant::now();
                while !reached(world_words.load(Counter::Landed), old) {
                    assert!(started.elapsed() < HANG, "wave {old} never landed ({slots} slots)");
                    std::thread::yield_now();
                }
                uses[old_slot] += 1;
                world_words.store(Counter::Consumed(old_slot), uses[old_slot]);
            }
            // Closing at rest returns the frames of every consumed reduce.
            drop(jobs);
            let (result, backend) = worker.join().unwrap();
            result.0.unwrap();
            assert_eq!(backend.transport.posted.load(Ordering::SeqCst), total as usize);
            assert!(backend.retained.is_empty() && free.iter().all(|rank| rank.lock().unwrap().len() == slots),
                "{slots} slots: every frame went back to its ring");
        });
    }
}

/// Negative control for the bound: with one receive fewer than the admitted
/// slots, the deepest admission (every slot landed, none reduced yet) leaves
/// the next post without a receive on every rank.
#[test]
fn one_receive_fewer_than_the_admitted_slots_runs_the_ring_dry() {
    let (ranks, rows, row_bytes, slots) = (4usize, 8usize, 16usize, 4usize);
    let ring = Ring::new(ranks, slots - 1, rows, row_bytes);
    let (mut backend, _control, _pulls) = ring_backend(ring, slots);
    let uses = vec![0u32; slots];
    let mut held = Vec::new();
    for sequence in 1..=slots as u32 {
        let slot = sequence as usize - 1;
        let job = built_job(sequence, slot, if sequence % 2 == 1 { 1 } else { rows }, &uses, vec![(slot, 0)]);
        let info = WaveInfo { sequence, slot, rows: job.rows, payload_bytes: job.payload_bytes, slice: job.slice, release: 1 };
        match backend.post(job) {
            Ok(mut wave) => {
                while backend.poll(&mut wave, &info).unwrap() == false {}
                held.push(sequence);
            }
            Err(error) => {
                assert_eq!(sequence as usize, slots, "the ring ran dry before the deepest wave: {error:#}");
                assert!(format!("{error:#}").contains("dry"), "{error:#}");
                return;
            }
        }
    }
    panic!("a ring of {} held {} unreduced waves", slots - 1, held.len());
}

/// A ring shallower than the admitted slots is refused at start: the
/// exchange would otherwise hold every receive with frames that only a later
/// wave's consumed frees.
#[test]
fn a_ring_shallower_than_the_admitted_waves_is_refused() {
    assert!(check_reply_ring(&[4, 4, 3, 4], 0b1111, 4).is_err());
    assert!(check_reply_ring(&[4, 4, 3, 4], 0b1011, 4).is_ok(), "a GPU-landing rank keeps no frames");
    assert!(check_reply_ring(&[0, 0], 0b11, 4).is_ok(), "copied frames keep no receive");
    check_reply_ring(&[8; 6], 0b111111, 4).unwrap();
    let error = check_reply_ring(&[2, 8], 0b11, 3).unwrap_err();
    assert!(format!("{error:#}").contains("rank 0 keeps 2 reply frames"), "{error:#}");
}

/// A rank's descriptor and arrival are published once its rows are all in,
/// before the wave lands; a pull reads the frames the descriptor names.
#[test]
fn each_pinned_rank_publishes_its_frames_before_the_wave_lands() {
    let (ranks, rows, row_bytes) = (3usize, 4usize, 16usize);
    let ring = Ring::new(ranks, 1, rows, row_bytes);
    let (mut backend, _control, _pulls) = ring_backend(ring, 1);
    let job = built_job(1, 0, rows, &[0], vec![(0, 0)]);
    let info = WaveInfo { sequence: 1, slot: 0, rows, payload_bytes: rows * row_bytes, slice: (0, rows * row_bytes), release: 1 };
    let mut wave = backend.post(job).unwrap();
    // Pass 1: rank 0 only.
    assert!(backend.poll(&mut wave, &info).unwrap() == false);
    assert!(reached(backend.words.load(Counter::Arrived(0)), 1) && !reached(backend.words.load(Counter::Arrived(1)), 1));
    // SAFETY: the test's descriptor block.
    let published = unsafe { *backend.pulls.at(0, 0) };
    assert_eq!(published.count, 1);
    assert_eq!((published.frame[0].offset, published.frame[0].bytes), (0, (rows * row_bytes) as u64));
    assert_eq!(unsafe { *backend.pulls.at(0, 1) }.count, 0, "rank 1 not published before it arrived");
    assert!(backend.poll(&mut wave, &info).unwrap() == false);
    assert!(backend.poll(&mut wave, &info).unwrap(), "the third pass completes the wave");
    assert_eq!(backend.retained.len(), 1);
    assert_eq!(backend.retained[0].frames.len(), ranks, "the frames stay until the reduce");
    assert!(!backend.release_consumed(), "not consumed yet");
    backend.words.store(Counter::Consumed(0), 1);
    assert!(backend.release_consumed() && backend.retained.is_empty());
}

/// #815 failure path: a receive failure mid-wave (one rank arrived and
/// published, the rest never will) clears every descriptor before it releases
/// the waits, so a pull that runs afterwards copies nothing, and the frames
/// already received are handed back with the transport (the link keeps them
/// until its streams drained) instead of being released under a running pull.
#[test]
fn a_failure_mid_wave_clears_the_pulls_and_hands_the_frames_back() {
    let (ranks, rows, row_bytes) = (3usize, 4usize, 16usize);
    let mut ring = Ring::new(ranks, 2, rows, row_bytes);
    ring.fail_poll_after = Some(2);
    let free = ring.free.clone();
    let (mut backend, _control, _pulls) = ring_backend(ring, 2);
    let words = backend.words;
    let (jobs, inbox) = mpsc::channel();
    jobs.send(Command::Wave(built_job(1, 0, rows, &[0, 0], vec![(0, 0), (1, 0)]))).unwrap();
    jobs.send(Command::Wave(built_job(2, 1, rows, &[0, 0], vec![(1, 0)]))).unwrap();
    let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(5), false);
    assert!(format!("{:#}", result.unwrap_err()).contains("injected receive failure"));
    // Ranks 0 and 1 arrived (passes 1-2) and published; rank 2 never did.
    for rank in 0..2 { assert!(reached(words.load(Counter::Arrived(rank)), 1)); }
    // SAFETY: the test's descriptor block.
    assert!(unsafe { (*backend.pulls.at(0, 0)).count } > 0);
    drop(jobs);
    release_until_closed(&mut backend, &inbox, highest);
    for slot in 0..2 {
        for rank in 0..MAX_INTAKE_RANKS {
            // SAFETY: as above.
            assert_eq!(unsafe { (*backend.pulls.at(slot, rank)).count }, 0, "slot {slot} rank {rank} still pullable");
        }
    }
    for rank in 0..ranks { assert!(reached(words.load(Counter::Arrived(rank)), 2), "rank {rank}'s waits released"); }
    assert!(reached(words.load(Counter::Landed), 2));
    // The arrived frames are still held (not back in the ring) until handed over.
    assert_eq!(free[0].lock().unwrap().len(), 1, "rank 0's frame is held, not reposted under a pull");
    let frames = backend.frames();
    assert_eq!(frames.len(), 2, "ranks 0 and 1's frames of the failed wave");
    drop(frames);
    assert!(free.iter().all(|rank| rank.lock().unwrap().len() == 2));
}

/// GPU gate (#815): a pinned rank's pull is ordered by its own arrival wait,
/// and the reduce behind it by `landed`. Warm the exact calls first (eager
/// module loading: a lazily loaded kernel behind a pending wait stalls the
/// host), then queue a wide wave whose rank 1 arrives 3 s after rank 0:
/// the stream's output stays pending until rank 1's arrival, and the reduce is
/// byte-exact. Negative control: the same pull queued without its arrival
/// wait (and before `landed`) runs at once and reads the receive slot before
/// the reply is in (the echo world parks stale bytes there), so its output is
/// wrong. Run with `CUDA_MODULE_LOADING=EAGER`.
#[test]
#[ignore = "requires a GPU and the native library (CUTEAFD_PLANE_UPLOAD_LIBRARY)"]
fn gpu_pinned_pull_waits_for_its_rank_and_the_control_clobbers() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    ensure!(std::env::var("CUDA_MODULE_LOADING").as_deref() == Ok("EAGER"), "run with CUDA_MODULE_LOADING=EAGER");
    let path = library_path()?;
    // SAFETY: the opt-in path names the built native library for this GPU.
    let library = std::sync::Arc::new(unsafe {
        NativeLibrary::load_for_experts(&path, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    crate::shared::inventory::preload_native_modules(&library)?;
    cuteafd_transport::set_verbs_host_native_library_path(std::path::PathBuf::from(&path))?;
    let (hidden, topk, ranks, rows) = (5120usize, 6usize, 2usize, 64usize);
    let row_bytes = hidden * 2;
    for control in [false, true] {
        let ranges_owned = (0..ranks).map(|_| DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST))
            .collect::<Result<Vec<_>>>()?;
        let ranges: Vec<CuteafdDeviceBuffer> = ranges_owned.iter().map(|range| range.buffer).collect();
        let layout = RouteStaging::new(rows, topk, row_bytes)?;
        let arenas = vec![StagingArena::new(layout.bytes)?];
        let words = Arc::new(std::sync::OnceLock::new());
        let inputs_host: Vec<Vec<u8>> = (0..2).map(|layer| (0..rows * hidden).flat_map(|i| {
            let value = ((i * 7 + layer * 13) % 9) as f32 / 2.0 - 2.0;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        }).collect()).collect();
        // Layer 0 warms every call (no stagger needed); layer 1 is the probe:
        // rank 1 replies 3 s after rank 0 (far beyond the 100 ms probe below,
        // so a descheduled test thread cannot oversleep past the reply).
        let mut echo = EchoWorld::new(library.clone(), ranks, row_bytes, 0, ranges.iter().map(|r| r.ptr as usize).collect(),
            inputs_host.clone(), words.clone(), Duration::ZERO, Duration::ZERO, 1, (rows / 2) * row_bytes)?;
        // Stale bytes in every receive buffer: a pull before the reply reads them.
        for pool in &echo.buffers.pools {
            for &(host, bytes) in pool.lock().unwrap().iter() {
                // SAFETY: a free pooled pinned buffer.
                unsafe { std::ptr::write_bytes(host as *mut u8, 0x55, bytes) };
            }
        }
        let buffers = echo.buffers.clone();
        echo.stagger = Duration::ZERO;
        let geometry = crate::shared::wave_geometry::SlotGeometry::new(1, rows)?;
        let intake = Intake { prefill: true, ranks, row_bytes, ranges, geometry, landing: 0, placed: true, next_slot: 0, masked_routes: false };
        let stagger = Arc::new(AtomicUsize::new(0));
        let storage = std::rc::Rc::new(ExchangeStorage::new(&library, &intake)?);
        let mut exchange = Waves::start(&library, intake, StaggerSwitch { echo, stagger: stagger.clone() }, Vec::new(),
            arenas, false, storage.clone())?;
        let _ = words.set(exchange.words());
        let stream = crate::shared::spark_intake::WarmStream::new(library.as_ref())?;
        let ids = DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?;
        let weights = DeviceAllocation::new(&library, rows * topk * 4, crate::shared::memory::TEST)?;
        let inputs = (0..2).map(|_| DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        let outputs = (0..2).map(|_| DeviceAllocation::new(&library, rows * row_bytes, crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        for (input, host) in inputs.iter().zip(&inputs_host) { library.copy_h2d(input.buffer, host)?; }
        let done = library.cuda_event_create()?;
        for layer in 0..2usize {
            if layer == 1 { stagger.store(3_000_000, Ordering::SeqCst); }
            let h = hidden;
            // SAFETY: ids, weights and the layer's input are live device buffers of the layout's extents.
            let ticket = unsafe { exchange.send(rows, rows * row_bytes, layout, [ids.buffer, weights.buffer, inputs[layer].buffer],
                stream.raw(), false, Box::new(move |routes, wire| ExpertProtocolV2Request::new_bytes(layer as u64 + 1, 1,
                    layer as u32, h as u32, cuteafd_transport::ExpertV2Dtype::Bf16, (0..rows as u32).map(|row|
                        cuteafd_transport::ExpertProtocolV2RowDescriptor { row_id: row.into(),
                        source_kind: cuteafd_transport::ExpertV2SourceKind::Decode, source_request_id: 1,
                        token_position: row.into(), route_offset: row * topk as u32, route_count: topk as u32 })
                        .collect(), routes, wire)))? };
            let slot = ticket.slot();
            if control && layer == 1 {
                // The pull without its arrival wait and ahead of `landed`:
                // it runs as soon as the stream reaches it.
                let started = Instant::now();
                while !reached(exchange.words().load(Counter::Arrived(0)), ticket.sequence) {
                    ensure!(started.elapsed() < HANG, "rank 0 never arrived");
                    std::thread::yield_now();
                }
                // SAFETY: the test's live planes and descriptors; the control
                // reads rank 1's receive slot before its reply is in.
                unsafe { exchange.pull(ticket.sequence, slot, rows, 0b11, false, stream.raw())? };
                exchange.outstanding.front_mut().unwrap().2 = 0b11;
            }
            exchange.land(ticket, stream.raw())?;
            // SAFETY: planes, output and the null shared plane are live.
            unsafe {
                exchange.reduce(slot, std::ptr::null(),
                    outputs[layer].buffer.ptr.cast(), rows, stream.raw())?;
                library.cuda_event_record(done, stream.raw())?;
            }
            if layer == 1 && !control {
                std::thread::sleep(Duration::from_millis(100));
                // SAFETY: a live event of this device.
                ensure!(!unsafe { library.cuda_event_query(done)? },
                    "the reduce ran before rank 1's reply arrived");
            }
            stream_sync(&library, stream.raw())?;
        }
        let expected: Vec<u8> = (0..rows * hidden).flat_map(|i| {
            let host = &inputs_host[1];
            let total: f32 = (0..ranks).map(|rank| {
                let word = rank_rows(&host[2 * i..2 * i + 2], rank);
                f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16)
            }).sum();
            ((total.to_bits() >> 16) as u16).to_le_bytes()
        }).collect();
        let mut actual = vec![0u8; rows * row_bytes];
        library.copy_d2h_quiescent(&mut actual, outputs[1].buffer)?;
        if control {
            ensure!(actual != expected, "negative control: a pull without its arrival wait read the reply anyway");
        } else {
            ensure!(actual == expected, "the ordered pull's reduce differs from the reference");
        }
        let (_, frames, _) = exchange.stop::<StaggerSwitch>()?;
        drop(frames);
        stream.finish()?;
        // SAFETY: the event is idle (the stream drained).
        unsafe { library.cuda_event_destroy(done)? };
        drop(buffers);
        eprintln!("pinned pull ordering, control={control}: ok");
    }
    Ok(())
}

fn stream_sync(library: &NativeLibrary, stream: *mut c_void) -> Result<()> {
    // SAFETY: the caller's live stream.
    unsafe { library.cuda_stream_synchronize(stream) }
}

/// The echo world with a stagger the test changes between waves (µs).
struct StaggerSwitch { echo: EchoWorld, stagger: Arc<AtomicUsize> }
impl Transport for StaggerSwitch {
    type Wave = EchoWave;
    type Frame = EchoFrame;
    fn dispatch(&mut self, request: &ExpertProtocolV2Request, landing: Option<&[cuteafd_transport::LandingSlice]>)
        -> Result<EchoWave> {
        self.echo.stagger = Duration::from_micros(self.stagger.load(Ordering::SeqCst) as u64);
        self.echo.dispatch(request, landing)
    }
    fn poll(&mut self, wave: &mut EchoWave, sink: &mut dyn FnMut(usize, u32, EchoFrame) -> Result<()>)
        -> Result<Option<u8>> { self.echo.poll(wave, sink) }
    fn timeout(&self) -> Duration { self.echo.timeout() }
    fn abandon(&mut self) {}
    fn retained_reply_slots(&self) -> Vec<usize> { self.echo.retained_reply_slots() }
}

/// A link's first `waves` sends wait for sequence 0 (landed at start), never
/// on a wrapped value; later sends wait for the slot's previous wave.
#[test]
fn a_slots_first_use_waits_for_nothing_beyond_the_initial_landing() {
    for waves in 1..=4usize {
        for sequence in 1..=waves as u32 { assert_eq!(super::staging_reuse(sequence, waves), 0, "{waves} {sequence}"); }
        assert_eq!(super::staging_reuse(waves as u32 + 1, waves), 1);
        assert_eq!(super::staging_reuse(100, waves), 100 - waves as u32);
    }
}

/// #784 reset after a cancelled request: the link stops its exchange with
/// waves still outstanding (their replies never consumed). The worker gives
/// them up as a cancel, not a failure: the process stays healthy (a failure
/// is terminal for every later request), the transport's waves are dropped
/// without the failure record, and every queued wait is released so no
/// stream waits on a wave that will never land. A real failure still records.
#[test]
fn a_reset_with_waves_outstanding_cancels_without_poisoning_health() {
    // Control block intentionally triggers a terminal close that poisons the
    // process-global transport health latch; isolate in a child process so
    // sibling tests running under `cargo test` keep a clean latch.
    const CHILD: &str = "CUTEAFD_SPARK_WAVES_RESET_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shared::spark_waves::tests::a_reset_with_waves_outstanding_cancels_without_poisoning_health",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated reset/health test failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let (ranks, rows, row_bytes) = (2usize, 4usize, 16usize);
    let mut ring = Ring::new(ranks, 2, rows, row_bytes);
    // Replies stay out long enough for the cancel to find both waves in flight.
    ring.hold_polls = usize::MAX / 2;
    let (cancelled, abandoned) = (ring.cancelled.clone(), ring.abandoned.clone());
    let (mut backend, _control, _pulls) = ring_backend(ring, 2);
    let words = backend.words;
    let (jobs, inbox) = mpsc::channel();
    jobs.send(Command::Wave(built_job(1, 0, rows, &[0, 0], vec![(0, 0)]))).unwrap();
    jobs.send(Command::Wave(built_job(2, 1, rows, &[0, 0], vec![(1, 0)]))).unwrap();
    jobs.send(Command::Cancel).unwrap();
    let healthy_before = cuteafd_transport::health::failure_reason().is_none();
    let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(5), false);
    assert_eq!(result.as_ref().ok(), Some(&Stop::Cancelled), "{result:?}");
    assert_eq!(highest, Some(2));
    drop(jobs);
    finish_worker(&mut backend, &inbox, result, highest).expect("a cancel is not a failure");
    assert_eq!((cancelled.load(Ordering::SeqCst), abandoned.load(Ordering::SeqCst)), (1, 0));
    if healthy_before {
        assert!(cuteafd_transport::health::failure_reason().is_none(), "a cancel marked the process unhealthy");
    }
    // Every wait over the given-up waves is released.
    assert!(reached(words.load(Counter::Landed), 2));
    for rank in 0..ranks { assert!(reached(words.load(Counter::Arrived(rank)), 2), "rank {rank}'s wait"); }

    // Control: closing (not cancelling) with waves outstanding is a failure,
    // abandons the waves and is reported.
    let mut ring = Ring::new(ranks, 2, rows, row_bytes);
    ring.hold_polls = usize::MAX / 2;
    let (cancelled, abandoned) = (ring.cancelled.clone(), ring.abandoned.clone());
    let (mut backend, _control, _pulls) = ring_backend(ring, 2);
    let (jobs, inbox) = mpsc::channel();
    jobs.send(Command::Wave(built_job(1, 0, rows, &[0, 0], vec![(0, 0)]))).unwrap();
    drop(jobs);
    let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(5), false);
    let error = finish_worker(&mut backend, &inbox, result, highest).unwrap_err();
    assert!(format!("{error:#}").contains("waves outstanding"), "{error:#}");
    assert_eq!((cancelled.load(Ordering::SeqCst), abandoned.load(Ordering::SeqCst)), (0, 1));
}

/// A prefill unit chain cancelled with waves in flight, on the real
/// [`Native`] backend over a fake Spark ring whose rank 1 never answers (a
/// dead Spark). Wave 1 is half-arrived (rank 0's frame sits in its receive,
/// published to its pull), wave 2 is posted behind it. The drop's
/// `drain_unit_chains` releases the waits first, in the order a reset uses:
/// the transport cancels its waves and the pull descriptors are cleared
/// before any device wait releases, so a released pull copies nothing and no
/// reply lands behind a released wait. The reply frames (the link's storage)
/// stay held after the drain, until the link closes the channel. Nothing
/// waits on the dead rank: the drop returns within one drain bound and the
/// process stays healthy. A wait the release cannot satisfy fails closed: its
/// drain errors within the bound (the owner aborts on it) instead of hanging.
/// The bounds that must hold are hang guards below the worker's 60 s
/// no-progress bound (which would also release the waits, as a failure).
#[test]
fn a_cancelled_chain_with_waves_in_flight_releases_after_the_cancel_and_before_storage() {
    const DRAIN: Duration = HANG;
    let (ranks, rows, row_bytes) = (2usize, 4usize, 16usize);
    let mut ring = Ring::new(ranks, 2, rows, row_bytes);
    ring.silent_rank = Some(1);
    let (cancelled, abandoned, free) = (ring.cancelled.clone(), ring.abandoned.clone(), ring.free[0].clone());
    let (mut backend, _control, _pulls) = ring_backend(ring, 2);
    let (words, pulls) = (backend.words, backend.pulls);
    // SAFETY: an aligned descriptor of the test's live block.
    let descriptor = |slot: usize, rank: usize| unsafe { std::ptr::read_volatile(pulls.at(slot, rank)) }.count;
    let healthy_before = cuteafd_transport::health::failure_reason().is_none();
    let (jobs, inbox) = mpsc::channel();
    // The cancelled unit's device waits (`land` of wave 2: every rank's
    // arrival, then `landed`), polled to a bound as `drain_bounded` polls its
    // fence. Once they release, what the worker had done before them.
    let drain = |limit: Duration| -> Result<(usize, u32, usize)> {
        let started = Instant::now();
        while !((0..ranks).all(|rank| reached(words.load(Counter::Arrived(rank)), 2))
            && reached(words.load(Counter::Landed), 2)) {
            ensure!(started.elapsed() < limit,
                "device-ordered pass did not complete within {limit:?} (a device wait never released)");
            std::thread::yield_now();
        }
        Ok((cancelled.load(Ordering::SeqCst), descriptor(0, 0), free.lock().unwrap().len()))
    };
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            // As `Waves::start`'s worker thread.
            let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(60), false);
            let result = finish_worker(&mut backend, &inbox, result, highest);
            (result, highest, backend.frames())
        });
        jobs.send(Command::Wave(built_job(1, 0, rows, &[0, 0], vec![(0, 0)]))).unwrap();
        jobs.send(Command::Wave(built_job(2, 1, rows, &[0, 0], vec![(1, 0)]))).unwrap();
        let started = Instant::now();
        while !reached(words.load(Counter::Arrived(0)), 1) {
            assert!(started.elapsed() < DRAIN, "rank 0's reply never arrived");
            std::thread::yield_now();
        }
        assert_eq!(descriptor(0, 0), 1, "rank 0's frame is published to its pull");
        assert_eq!(free.lock().unwrap().len(), 1, "rank 0's frame holds one of its two receives");
        assert!(!reached(words.load(Counter::Landed), 1), "the dead rank's wave has not landed");

        // Fail-closed: without a release the drain errors within its bound.
        let started = Instant::now();
        let stuck = drain_unit_chains(false, || {},
            std::iter::once_with(|| drain(Duration::from_millis(100)).map(drop)));
        assert!(stuck.is_err() && started.elapsed() < DRAIN, "an unreleased wait fails its drain in bound");
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);

        // The cancelled chain's drop: release, then drain.
        let started = Instant::now();
        let mut at_release = None;
        drain_unit_chains(false, || send_release(Some(&jobs)),
            std::iter::once_with(|| drain(DRAIN).map(|seen| at_release = Some(seen))))
            .expect("the cancelled chain drains once its waits are released");
        assert!(started.elapsed() < DRAIN, "the drop never waits on the dead rank");
        let (cancels, published, held) = at_release.unwrap();
        assert_eq!(cancels, 1, "the transport gave its waves up before any wait released");
        assert_eq!(published, 0, "pull descriptors are cleared before any wait released");
        assert_eq!(held, 1, "rank 0's frame is still held when the drain completes");
        assert!(!worker.is_finished(), "the worker keeps the frames until the link closes the channel");

        // The link's reset closes the channel: the frames go back only now.
        drop(jobs);
        let (result, highest, frames) = worker.join().unwrap();
        result.expect("a release is a cancel, not a failure");
        assert_eq!(highest, Some(2));
        assert_eq!((frames.len(), free.lock().unwrap().len()), (1, 1));
        drop(frames);
        assert_eq!(free.lock().unwrap().len(), 2);
    });
    assert_eq!(abandoned.load(Ordering::SeqCst), 0, "a release abandons nothing");
    if healthy_before {
        assert!(cuteafd_transport::health::failure_reason().is_none(), "a release marked the process unhealthy");
    }
}

/// W48-12: a link whose ranks all land in device memory has no pull
/// descriptor block (base 0). A failed wave must still release its waiters
/// without touching descriptors (p10.4.2 wrote through a null pointer here:
/// SIGSEGV in `spark-exchange` when a parked prefill's client disconnected).
#[test]
fn fail_without_a_descriptor_block_writes_no_descriptor() {
    let slots = 128;
    let (mut native, _control, _pulls) = ring_backend(Ring::new(2, 2, 4, 16), slots);
    native.pulls = Pulls { base: 0 };
    native.landing = 0b11;
    Pulls { base: 0 }.clear(slots);
    Backend::fail(&mut native, 7);
    for rank in 0..2 {
        assert!(reached(native.words.load(Counter::Arrived(rank)), 7), "rank {rank} not released");
    }
}

/// A mixed-format reply uses its exact extent, not the padded worst-mix stride.
/// The same backend covers compact replies without changing their request bytes.
#[test]
fn wave_payload_is_independent_of_reserved_slot_stride() -> Result<()> {
    for (rows, row_bytes, payload_bytes) in [(16, 16, 16 * 16), (1700, 34864, 1700 * 18432)] {
        let ring = Ring::new(1, 1, 1, 16);
        let (mut backend, _control, _pulls) = ring_backend(ring, 1);
        backend.row_bytes = row_bytes;
        backend.transport.payload_bytes = Some(payload_bytes);
        // The fake frame points at a small host buffer; this CPU test never
        // reads its bytes, only the descriptor published by the real backend.
        backend.transport.free[0].lock().unwrap()[0].1 = payload_bytes;
        let mut job = built_job(1, 0, rows, &[0], vec![(0, 0)]);
        job.payload_bytes = payload_bytes;
        job.slice = (123456, 2752 * row_bytes);
        let info = WaveInfo { sequence: 1, slot: 0, rows, payload_bytes, slice: job.slice, release: 1 };
        let mut wave = backend.post(job)?;
        assert!(backend.poll(&mut wave, &info)?);
        // SAFETY: ring_backend owns this mapped descriptor for the test's life.
        let descriptor = unsafe { *backend.pulls.at(0, 0) };
        assert_eq!((descriptor.frame[0].offset, descriptor.frame[0].bytes), (0, payload_bytes as u64));
        assert!(reached(backend.words.load(Counter::Arrived(0)), 1));
        assert_eq!(backend.retained[0].frames[0].bytes, payload_bytes);
        assert!(validate_payload(payload_bytes, payload_bytes - 1).is_err());
    }
    assert!(validate_payload(0, 1234).is_err());
    Ok(())
}

#[test]
fn native_post_selects_reply_wire_and_preserves_bf16_slot_geometry() -> Result<()> {
    use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
    use cuteafd_transport::{ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
        ExpertV2SourceKind::{Decode, MtpVerify, Prefill},
        EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32,
        EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3};
    let (ranks, slots, slot_rows) = (3usize, 2usize, 130usize);
    let cases = [
        (vec![(65, Prefill)], true),
        (vec![(64, Prefill)], false),
        (vec![(64, Prefill), (64, Prefill)], false),
        (vec![(65, Prefill), (65, Prefill)], true),
        (vec![(65, Prefill), (64, Prefill)], false),
        (vec![(65, Prefill), (1, Decode)], false),
        (vec![(65, Prefill), (1, MtpVerify)], false),
        (vec![(65, Decode)], false),
        (vec![(65, MtpVerify)], false),
    ];
    for (family, hidden) in [("v41", 5120usize), ("v4-flash", 4096), ("v4-pro", 7168),
        ("glm53", 6144), ("glm-flash", 4096),
        ("mimo-flash", 4096), ("mimo-pro", 6144), ("kimi", 3584),
        ("qwen", 2560), ("step5", 4096), ("ml4", 6144)] {
    let row_bytes = hidden * 2;
    for (selected, decode) in [Bf16, Fp8, Nvfp4].into_iter()
        .flat_map(|prefill| [Bf16, Fp8, Nvfp4].map(|decode| (prefill, decode))) {
        for landing in [0, (1 << ranks) - 1] {
            let (mut backend, _control, _pulls) = ring_backend(Ring::new(ranks, slots, slot_rows, row_bytes), slots);
            backend.reply_formats = cuteafd_core::spark_reply::SparkReplyFormats { prefill: Some(selected), decode: Some(decode) };
            backend.landing = landing;
            for (index, (sources, _eligible)) in cases.iter().enumerate() {
                let origins: Vec<_> = sources.iter().enumerate().flat_map(|(id, &(rows, kind))|
                    std::iter::repeat_n((id as u64 + 1, kind), rows)).collect();
                let rows = origins.len();
                let request = ExpertProtocolV2Request::new_bytes(index as u64 + 1, 1, 0, hidden as u32, ExpertV2Dtype::Bf16,
                    origins.iter().enumerate().map(|(row, &(source_request_id, source_kind))| ExpertProtocolV2RowDescriptor {
                        row_id: row as u64, source_kind, source_request_id, token_position: row as u64,
                        route_offset: row as u32, route_count: 1 }).collect(),
                    (0..rows as u32).map(|row| ExpertProtocolV2RouteEntry {
                        row_index: row, expert_id: 0, gate_weight: 1.0 }).collect(),
                    bytes::Bytes::from(vec![0; rows * row_bytes]))?;
                let before = request.encode()?;
                let actual = if sources.iter().all(|(_, kind)| *kind == Prefill) { selected } else { decode };
                let payload_bytes = rows * actual.row_bytes(hidden).unwrap();
                backend.transport.payload_bytes = Some(payload_bytes);
                let sequence = index as u32 + 1;
                let slot = index % slots;
                let slice = (slot * slot_rows * row_bytes, slot_rows * row_bytes);
                let mut job = built_job(sequence, slot, rows, &[0, 0], vec![(slot, 0)]);
                job.source = Source::Built(request);
                job.payload_bytes = rows * row_bytes;
                job.slice = slice;
                let mut wave = backend.post(job)?;
                let encoded = backend.transport.request_bytes.as_ref().unwrap();
                let posted = ExpertProtocolV2Request::decode(encoded)?;
                let (mode, flags) = match actual {
                    Bf16 => (0, 0),
                    Fp8 => (1, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32),
                    Nvfp4 => (2, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3),
                    cuteafd_core::SparkReplyFormat::I8 | cuteafd_core::SparkReplyFormat::I6 =>
                        unreachable!("not a combined reply format"),
                };
                assert_eq!(posted.header.flags, flags, "{family} {selected} {sources:?}");
                assert_eq!(backend.words.load(Counter::ReplyFormat(slot)), mode);
                assert_eq!(backend.payload_bytes(slot, rows * row_bytes), payload_bytes);
                if actual == Bf16 { assert_eq!(encoded, &before, "fallback/default preserves the request bytes"); }
                if landing != 0 {
                    assert_eq!(backend.transport.landing_slices, vec![(slice.0, payload_bytes); ranks]);
                } else {
                    assert!(backend.transport.landing_slices.is_empty());
                    let info = WaveInfo { sequence, slot, rows, payload_bytes, slice, release: sequence };
                    for _ in 0..ranks { backend.poll(&mut wave, &info)?; }
                    for rank in 0..ranks {
                        // SAFETY: ring_backend retains the mapped descriptor block until the backend drops.
                        let descriptor = unsafe { *backend.pulls.at(slot, rank) };
                        assert_eq!(descriptor.count, 1);
                        assert_eq!((descriptor.frame[0].offset, descriptor.frame[0].bytes), (0, payload_bytes as u64));
                    }
                    backend.words.store(Counter::Consumed(slot), sequence);
                    assert!(backend.release_consumed());
                }
            }
            assert_eq!(backend.compressed_prefill_rows,
                (if selected == Bf16 { 0 } else { 516 }) + if decode == Bf16 { 0 } else { 130 }, "{family} {selected}");
        }
    }
    }
    Ok(())
}

#[test]
fn native_compressed_poll_rejects_wrong_frame_extent() -> Result<()> {
    use cuteafd_core::SparkReplyFormat::{Fp8, Nvfp4};
    for format in [Fp8, Nvfp4] {
        let (hidden, rows) = (32usize, 65usize);
        let expected = rows * format.row_bytes(hidden).unwrap();
        for actual in [expected - 1, expected + 1] {
            let mut ring = Ring::new(1, 1, rows, hidden * 2);
            ring.payload_bytes = Some(actual);
            let (mut backend, _control, _pulls) = ring_backend(ring, 1);
            let job = built_job(1, 0, rows, &[0], vec![(0, 0)]);
            let mut wave = backend.post(job)?;
            let info = WaveInfo { sequence: 1, slot: 0, rows, payload_bytes: expected,
                slice: (0, rows * hidden * 2), release: 1 };
            let error = backend.poll(&mut wave, &info).unwrap_err();
            assert!(format!("{error:#}").contains("variable reply plane must arrive whole"), "{error:#}");
            assert!(!reached(backend.words.load(Counter::Arrived(0)), 1));
        }
    }
    Ok(())
}

#[test]
fn compact_wave_keeps_wire_bytes_and_reserved_landing_offsets() -> Result<()> {
    for rows in [1, 16] {
        let request = ExpertProtocolV2Request::new_bytes(1, 1, 0, 8, cuteafd_transport::ExpertV2Dtype::Bf16,
            (0..rows as u32).map(|row| cuteafd_transport::ExpertProtocolV2RowDescriptor {
                row_id: row.into(), source_kind: cuteafd_transport::ExpertV2SourceKind::Decode,
                source_request_id: 1, token_position: row.into(), route_offset: row, route_count: 1 }).collect(),
            (0..rows as u32).map(|row| ExpertProtocolV2RouteEntry { row_index: row, expert_id: 0, gate_weight: 1.0 }).collect(),
            bytes::Bytes::from(vec![0; rows * 16]))?;
        let before = request.encode()?;
        let ring = Ring::new(1, 1, rows, 16);
        let (mut backend, _control, _pulls) = ring_backend(ring, 1);
        backend.landing = 1;
        let mut job = built_job(1, 0, rows, &[0], vec![(0, 0)]);
        job.source = Source::Built(request);
        job.slice = (8192, 4096);
        backend.post(job)?;
        assert_eq!(backend.transport.request_bytes.as_deref(), Some(before.as_slice()));
        assert_eq!(backend.transport.landing_slices, vec![(8192, rows * 16)]);
    }
    Ok(())
}

#[test]
fn omitted_phase_settings_keep_all_combined_replies_bf16() {
    use cuteafd_transport::ExpertV2SourceKind::{Decode, MtpVerify, Prefill};
    for (rows, kind) in [(1, Decode), (96, Decode), (192, MtpVerify), (64, Prefill), (65, Prefill)] {
        assert!(!single_reply_eligible(rows, kind));
    }
    assert!(!combined_reply_eligible([(1, true), (2, false)]));
}

#[test]
fn native_wait_guard_reuses_preweight_load_on_each_device() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    for device in [0, 1] {
        library.cuda_set_device(device)?;
        let before = fixture.native_initializations(&library)?;
        assert!(native_initialize_before_waits(&library).is_err());
        assert_eq!(fixture.native_initializations(&library)?, before, "guard must not be the first loader");
        crate::shared::inventory::preload_native_modules(&library)?;
        let loaded = fixture.native_initializations(&library)?;
        assert_eq!(loaded, device + 1);
        native_initialize_before_waits(&library)?;
        native_initialize_before_waits(&library)?;
        assert_eq!(fixture.native_initializations(&library)?, loaded, "Spark start must not load again");
    }
    library.cuda_set_device(0)?;
    native_initialize_before_waits(&library)?;
    assert_eq!(fixture.native_initializations(&library)?, 2);
    Ok(())
}

/// Drives the real worker loop over the fake backend until `waves` waves landed, and
/// returns the world (its own counters, so nothing another test lands is counted).
fn land_waves(waves: u32, pace: [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD]) -> Result<Arc<World>> {
    let mut world = World::new(1);
    Arc::get_mut(&mut world).unwrap().pace = pace;
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| -> Result<()> {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, HANG, false));
        for sequence in 1..=waves {
            world.store(Counter::Staged(0), sequence);
            jobs.send(Command::Wave(Job { rows: 16, ..job(sequence, 0, sequence - 1) }))
                .map_err(|_| anyhow::anyhow!("worker command channel closed"))?;
            wait(&world, Counter::Landed, sequence)?;
            world.store(Counter::Consumed(0), sequence);
        }
        drop(jobs);
        let (result, _) = worker.join().unwrap();
        result.map(|_| ())
    })?;
    Ok(world)
}

/// The worker counts every wave it lands: its host times, its rows (the wave's own count,
/// whatever the workers merged), one rank's reply plane, and nothing for a rank whose reply
/// carried no pace (decode units report none).
#[test]
fn a_landed_wave_moves_the_exchange_counters() -> Result<()> {
    let world = land_waves(2, [None; cuteafd_core::MAX_SPARK_WORLD])?;
    let stats = world.stats.snapshot();
    assert_eq!(stats["waves_total"], 2, "two landed waves");
    assert_eq!(stats["wave_rows_total"], 2 * 16, "each wave's rows, once");
    assert_eq!(stats["reply_plane_bytes_total"], 2 * 64, "one rank's reply plane per wave");
    let times = &stats["wave_ns_total"];
    assert!(times["staging"].as_u64().unwrap() + times["post"].as_u64().unwrap() + times["wait"].as_u64().unwrap() > 0,
        "the waves' host times were recorded");
    assert!(stats["expert_prefill_units"]["units_total"].as_array().unwrap().iter().all(|units| units == 0),
        "no reply carried a pace");
    Ok(())
}

/// The prefill unit pace each worker returns in its reply header reaches the coordinator's
/// counters with no worker flag set: per rank, one unit per landed wave and the sums of its
/// busy and idle times. A rank that reported none stays at zero.
#[test]
fn the_reply_pace_of_every_rank_reaches_the_exchange_counters() -> Result<()> {
    let mut pace = [None; cuteafd_core::MAX_SPARK_WORLD];
    pace[0] = Some((700, 30));
    pace[2] = Some((900, 0));
    let world = land_waves(3, pace)?;
    let units = &world.stats.snapshot()["expert_prefill_units"];
    assert_eq!(units["units_total"], serde_json::json!([3, 0, 3, 0, 0, 0, 0, 0]));
    assert_eq!(units["busy_ns_total"], serde_json::json!([2_100_000, 0, 2_700_000, 0, 0, 0, 0, 0]));
    assert_eq!(units["idle_ns_total"], serde_json::json!([90_000, 0, 0, 0, 0, 0, 0, 0]));
    Ok(())
}

#[test]
fn fp32_rank_plane_order_and_final_destination_cover_every_spark_world() -> Result<()> {
    const SUM: usize = 8;
    const SCRATCH: usize = 9;
    for ranks in 1..=8 {
        let mut sequence = vec![Vec::<usize>::new(); 10];
        for (rank, ids) in sequence.iter_mut().enumerate().take(ranks) {
            ids.push(rank);
        }
        let sequence = std::cell::RefCell::new(sequence);
        sum_rank_planes(0..ranks, ranks, SUM, SCRATCH, |dst, src| {
            assert_eq!((ranks, dst, src), (1, SUM, 0));
            let ids = sequence.borrow()[src].clone();
            sequence.borrow_mut()[dst] = ids;
            Ok(())
        }, |a, b, out| {
            assert_ne!(a, out);
            assert_ne!(b, out);
            let ids = [sequence.borrow()[a].as_slice(), &[b]].concat();
            assert_eq!(ids, (0..=b).collect::<Vec<_>>());
            sequence.borrow_mut()[out] = ids;
            Ok(())
        })?;
        assert_eq!(sequence.borrow()[SUM], (0..ranks).collect::<Vec<_>>());
    }
    Ok(())
}

/// Test double modeling the `#10928` two-phase CUDA/RDMA contract:
/// - `quiesce` (called by `cancel`/`abandon` or on a `poll` error) stops the QPs
///   WITHOUT freeing CUDA-pinned endpoint storage.
/// - Dropping the transport frees that pinned storage (`cudaFreeHost`), which in
///   CUDA synchronously blocks until all engine streams waiting on
///   `Counter::Landed`/`Arrived` have drained. If storage were freed before
///   `gpu_streams_drained` is set, this double panics (catching any regression
///   that calls `reset_connections` / `cudaFreeHost` before `release_until_closed`).
struct GuardedRing {
    inner: Ring,
    /// When `Some(seq)`, fails `poll()` once wave `seq` is reached (simulating a
    /// Spark TCP control-plane close mid-prefill after `seq - 1` waves landed).
    die_on_wave: Option<usize>,
    /// Number of waves dispatched so far.
    dispatched: usize,
    quiesced: Arc<AtomicUsize>,
    pinned_storage_freed: Arc<AtomicBool>,
    gpu_streams_drained: Arc<AtomicBool>,
}

impl GuardedRing {
    fn new(ranks: usize, depth: usize, rows: usize, row_bytes: usize) -> Self {
        Self {
            inner: Ring::new(ranks, depth, rows, row_bytes),
            die_on_wave: None,
            dispatched: 0,
            quiesced: Arc::new(AtomicUsize::new(0)),
            pinned_storage_freed: Arc::new(AtomicBool::new(false)),
            gpu_streams_drained: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Drop for GuardedRing {
    fn drop(&mut self) {
        assert!(
            self.gpu_streams_drained.load(Ordering::Acquire),
            "pinned RDMA session storage freed (cudaFreeHost) while GPU streams were still blocked on Spark waits"
        );
        self.pinned_storage_freed.store(true, Ordering::Release);
    }
}

impl Transport for GuardedRing {
    type Wave = RingWave;
    type Frame = RingFrame;
    fn dispatch(
        &mut self,
        request: &ExpertProtocolV2Request,
        landing: Option<&[cuteafd_transport::LandingSlice]>,
    ) -> Result<RingWave> {
        self.dispatched += 1;
        if let Some(dead) = self.die_on_wave {
            if self.dispatched >= dead {
                // Stop rank 3 from answering once the dead wave starts, mimicking `kiwi` dying.
                self.inner.silent_rank = Some(self.inner.ranks - 1);
            }
        }
        self.inner.dispatch(request, landing)
    }
    fn poll(
        &mut self,
        wave: &mut RingWave,
        sink: &mut dyn FnMut(usize, u32, RingFrame) -> Result<()>,
    ) -> Result<Option<u8>> {
        if let Some(dead) = self.die_on_wave {
            if self.dispatched >= dead && wave.passes >= self.inner.ranks {
                // Mirrors `SparkExperts::poll_wave` -> `finish_receive(Err)` -> `quiesce_connections()`:
                // quiesce QPs without freeing pinned storage before returning the error.
                self.quiesced.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("expert worker rank {} TCP control plane closed", self.inner.ranks - 1);
            }
        }
        self.inner.poll(wave, sink)
    }
    fn timeout(&self) -> Duration { Duration::from_secs(5) }
    fn abandon(&mut self) {
        self.quiesced.fetch_add(1, Ordering::SeqCst);
        self.inner.abandon();
    }
    fn cancel(&mut self) {
        self.quiesced.fetch_add(1, Ordering::SeqCst);
        self.inner.cancel();
    }
    fn retained_reply_slots(&self) -> Vec<usize> { self.inner.retained_reply_slots() }
}

fn guarded_ring_backend(ring: GuardedRing, slots: usize) -> (Native<GuardedRing>, Vec<u8>, Vec<u8>) {
    let mut control = vec![0u8; Counter::words(slots) * LINE + LINE];
    let mut pulls = vec![0u8; Pulls::bytes(slots) + PULL_STRIDE];
    let words = Words { base: (control.as_mut_ptr() as usize).next_multiple_of(LINE), slots };
    let pulls_at = Pulls { base: (pulls.as_mut_ptr() as usize).next_multiple_of(16) };
    let ranks = ring.inner.ranks;
    let row_bytes = ring.inner.row_bytes;
    (
        Native {
            transport: ring,
            reply_formats: cuteafd_core::spark_reply::SparkReplyFormats::default(),
            reply_payloads: vec![0; slots],
            prefill_rows: 0,
            compressed_prefill_rows: 0,
            mixed_decode_rows: 0,
            timing: false,
            arenas: Vec::new(),
            unstaged_rows: bytes::Bytes::new(),
            words,
            pulls: pulls_at,
            slots,
            ranks,
            row_bytes,
            landing: 0,
            placed: true,
            receiving: (0..ranks).map(|_| (0, Vec::new(), Vec::new())).collect(),
            retained: VecDeque::new(),
            route_observer: None,
            decode_wave: None,
            pre_read_delay_ns: Arc::default(),
        },
        control,
        pulls,
    )
}

/// #10928 regression: mid-prefill cancellation with `sent > landed` (waves 1..=2
/// landed, waves 3..=4 stuck on a dead Spark rank) must quiesce QPs WITHOUT
/// freeing CUDA-pinned storage (`cudaFreeHost`), clear pull descriptors, and
/// promptly release `Counter::Arrived`/`Landed` to `sent`. Pinned storage may be
/// freed ONLY after GPU streams finish draining and the link closes the channel.
#[test]
fn mid_prefill_cancel_quiesces_without_freeing_storage_before_wait_release() {
    let (ranks, slots, rows, row_bytes) = (4usize, 2usize, 4usize, 16usize);
    let mut ring = GuardedRing::new(ranks, slots, rows, row_bytes);
    ring.die_on_wave = None;
    let (quiesced, freed, drained) = (
        ring.quiesced.clone(),
        ring.pinned_storage_freed.clone(),
        ring.gpu_streams_drained.clone(),
    );
    let (cancelled, abandoned) = (ring.inner.cancelled.clone(), ring.inner.abandoned.clone());
    let healthy_before = cuteafd_transport::health::failure_reason().is_none();
    let (mut backend, _control, _pulls) = guarded_ring_backend(ring, slots);
    let (words, pulls) = (backend.words, backend.pulls);
    // SAFETY: aligned descriptor inside the live test block.
    let descriptor_count = |slot: usize, rank: usize| unsafe { std::ptr::read_volatile(pulls.at(slot, rank)) }.count;
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(60), false);
            let result = finish_worker(&mut backend, &inbox, result, highest);
            (backend, result, highest)
        });
        // Land waves 1 and 2 cleanly (`sent=2, landed=2`), mimicking the healthy prefix of `#10928`.
        let mut uses = [0u32; 2];
        for seq in 1..=2u32 {
            let slot = (seq as usize - 1) % slots;
            jobs.send(Command::Wave(built_job(seq, slot, rows, &uses, vec![(slot, uses[slot])]))).unwrap();
            uses[slot] += 1;
            let started = Instant::now();
            while !reached(words.load(Counter::Landed), seq) {
                assert!(started.elapsed() < HANG, "healthy wave {seq} did not land");
                std::thread::yield_now();
            }
            words.store(Counter::Consumed(slot), uses[slot]);
        }
        // Now simulate a silent/dead Spark on wave 3 and queue waves 3 & 4 (`sent=4, landed=2`),
        // then cancel through `drain_unit_chains` as `UnitHooks::drop` does.
        let mut stall_ring = GuardedRing::new(ranks, slots, rows, row_bytes);
        stall_ring.inner.silent_rank = Some(3);
        let (q2, f2, d2) = (
            stall_ring.quiesced.clone(),
            stall_ring.pinned_storage_freed.clone(),
            stall_ring.gpu_streams_drained.clone(),
        );
        let (c2, a2) = (stall_ring.inner.cancelled.clone(), stall_ring.inner.abandoned.clone());
        let (mut b2, _ctrl2, _pulls2) = guarded_ring_backend(stall_ring, slots);
        let (w2, p2) = (b2.words, b2.pulls);
        let desc2 = |slot: usize, rank: usize| unsafe { std::ptr::read_volatile(p2.at(slot, rank)) }.count;
        let (jobs2, inbox2) = mpsc::channel();
        let worker2 = scope.spawn(move || {
            let (result, highest) = run_worker(&mut b2, &inbox2, Duration::from_secs(60), false);
            let result = finish_worker(&mut b2, &inbox2, result, highest);
            (b2, result, highest)
        });
        jobs2.send(Command::Wave(built_job(3, 0, rows, &[1, 1], vec![(0, 0)]))).unwrap();
        jobs2.send(Command::Wave(built_job(4, 1, rows, &[1, 1], vec![(1, 0)]))).unwrap();
        let started = Instant::now();
        while !reached(w2.load(Counter::Arrived(0)), 3) {
            assert!(started.elapsed() < HANG, "live ranks 0..3 never arrived on wave 3");
            std::thread::yield_now();
        }
        assert_eq!(desc2(0, 0), 1, "rank 0 reply is published to pull descriptor before cancel");
        assert!(!reached(w2.load(Counter::Landed), 3), "wave 3 must stay unlanded while rank 3 is dead");

        let started = Instant::now();
        drain_unit_chains(false, || send_release(Some(&jobs2)), std::iter::once_with(|| {
            while !((0..ranks).all(|r| reached(w2.load(Counter::Arrived(r)), 4))
                && reached(w2.load(Counter::Landed), 4))
            {
                ensure!(started.elapsed() < HANG, "cancelled Spark waits did not release promptly");
                std::thread::yield_now();
            }
            assert!(q2.load(Ordering::SeqCst) >= 1, "cancel must quiesce QPs before releasing waits");
            assert_eq!(desc2(0, 0), 0, "pull descriptors must clear before releasing waits");
            assert!(!f2.load(Ordering::Acquire), "pinned storage must NOT be freed before GPU streams drain");
            Ok(())
        })).expect("cancelled chain drains promptly without cudaFreeHost deadlock");
        assert!(started.elapsed() < HANG);
        assert_eq!((c2.load(Ordering::SeqCst), a2.load(Ordering::SeqCst)), (1, 0));

        // Only after GPU streams drain does closing/dropping the link free pinned storage.
        d2.store(true, Ordering::Release);
        drop(jobs2);
        let (b2, res2, high2) = worker2.join().unwrap();
        res2.expect("cancel finishes cleanly");
        assert_eq!(high2, Some(4));
        drop(b2);
        assert!(f2.load(Ordering::Acquire), "pinned storage frees cleanly once streams have drained");

        // Cleanly shut down the healthy prefix worker too.
        assert_eq!(descriptor_count(0, 0), 1);
        drained.store(true, Ordering::Release);
        drop(jobs);
        let (backend, res1, high1) = worker.join().unwrap();
        res1.expect("healthy waves finish cleanly");
        assert_eq!(high1, Some(2));
        assert_eq!((quiesced.load(Ordering::SeqCst), cancelled.load(Ordering::SeqCst), abandoned.load(Ordering::SeqCst)), (0, 0, 0));
        drop(backend);
        assert!(freed.load(Ordering::Acquire));
    });
    if healthy_before {
        assert!(cuteafd_transport::health::failure_reason().is_none(), "cancel must not poison global health");
    }
}

/// #10928 regression: when a Spark rank dies mid-prefill (`sent=4, landed=2`),
/// the transport `poll` error quiesces QPs without freeing pinned storage,
/// `finish_worker` records process-terminal health and clears pull descriptors,
/// and immediately writes `Counter::Arrived`/`Landed` = `sent` so blocked GPU
/// streams unblock and drain within milliseconds instead of stalling 60 s + aborting.
#[test]
fn mid_prefill_spark_death_quiesces_records_health_and_releases_waits() {
    const CHILD: &str = "CUTEAFD_SPARK_DEATH_MID_PREFILL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shared::spark_waves::tests::mid_prefill_spark_death_quiesces_records_health_and_releases_waits",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated Spark-death test failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let (ranks, slots, rows, row_bytes) = (4usize, 2usize, 4usize, 16usize);
    let mut ring = GuardedRing::new(ranks, slots, rows, row_bytes);
    ring.die_on_wave = Some(3);
    let (quiesced, freed, drained) = (
        ring.quiesced.clone(),
        ring.pinned_storage_freed.clone(),
        ring.gpu_streams_drained.clone(),
    );
    let (cancelled, abandoned) = (ring.inner.cancelled.clone(), ring.inner.abandoned.clone());
    let (mut backend, _control, _pulls) = guarded_ring_backend(ring, slots);
    let (words, pulls) = (backend.words, backend.pulls);
    let descriptor_count = |slot: usize, rank: usize| unsafe { std::ptr::read_volatile(pulls.at(slot, rank)) }.count;
    let (jobs, inbox) = mpsc::channel();

    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let (result, highest) = run_worker(&mut backend, &inbox, Duration::from_secs(60), false);
            let result = finish_worker(&mut backend, &inbox, result, highest);
            (backend, result, highest)
        });
        let mut uses = [0u32; 2];
        // Waves 1..=2 succeed (`landed=2`).
        for seq in 1..=2u32 {
            let slot = (seq as usize - 1) % slots;
            jobs.send(Command::Wave(built_job(seq, slot, rows, &uses, vec![(slot, uses[slot])]))).unwrap();
            uses[slot] += 1;
            let started = Instant::now();
            while !reached(words.load(Counter::Landed), seq) {
                assert!(started.elapsed() < HANG, "wave {seq} did not land");
                std::thread::yield_now();
            }
            words.store(Counter::Consumed(slot), uses[slot]);
        }
        // Waves 3..=4 are in flight when rank 3 dies (`sent=4, landed=2`).
        for seq in 3..=4u32 {
            let slot = (seq as usize - 1) % slots;
            jobs.send(Command::Wave(built_job(seq, slot, rows, &uses, vec![(slot, uses[slot])]))).unwrap();
            uses[slot] += 1;
        }

        // Wait for `finish_worker` to release all GPU waits up through wave 4 without deadlocking.
        let started = Instant::now();
        while !((0..ranks).all(|r| reached(words.load(Counter::Arrived(r)), 4))
            && reached(words.load(Counter::Landed), 4))
        {
            assert!(started.elapsed() < HANG, "dead Spark wave waits never released");
            std::thread::yield_now();
        }
        assert!(quiesced.load(Ordering::SeqCst) >= 1, "poll/abandon must quiesce QPs");
        assert_eq!(descriptor_count(0, 0), 0, "pull descriptors must clear before waits release");
        assert!(!freed.load(Ordering::Acquire), "pinned storage must stay live until GPU streams drain");
        let reason = cuteafd_transport::health::failure_reason().expect("Spark death must record process health failure");
        assert!(reason.contains("TCP control plane closed"), "unexpected health reason: {reason}");

        // GPU streams have now drained; closing the channel joins the worker and frees storage safely.
        drained.store(true, Ordering::Release);
        drop(jobs);
        let (backend, result, highest) = worker.join().unwrap();
        let err = result.unwrap_err();
        assert!(format!("{err:#}").contains("TCP control plane closed"), "{err:#}");
        assert!(matches!(highest, Some(3 | 4)), "unexpected highest: {highest:?}");
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        assert_eq!(abandoned.load(Ordering::SeqCst), 1);
        drop(backend);
        assert!(freed.load(Ordering::Acquire), "storage frees cleanly after streams drain");
    });
}

/// Control test: normal healthy multi-wave prefill lands every wave in order
/// with zero quiesces, zero cancels/abandons, and clean health.
#[test]
fn healthy_multi_wave_prefill_lands_in_order_without_quiesce_or_health_fault() {
    let (ranks, slots, rows, row_bytes) = (4usize, 2usize, 4usize, 16usize);
    let ring = GuardedRing::new(ranks, slots, rows, row_bytes);
    let (quiesced, freed, drained) = (
        ring.quiesced.clone(),
        ring.pinned_storage_freed.clone(),
        ring.gpu_streams_drained.clone(),
    );
    let (cancelled, abandoned) = (ring.inner.cancelled.clone(), ring.inner.abandoned.clone());
    let healthy_before = cuteafd_transport::health::failure_reason().is_none();
    let (mut backend, _control, _pulls) = guarded_ring_backend(ring, slots);
    let words = backend.words;
    let (jobs, inbox) = mpsc::channel();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let (result, highest) = run_worker(&mut backend, &inbox, HANG, false);
            let result = finish_worker(&mut backend, &inbox, result, highest);
            (backend, result, highest)
        });
        let mut uses = [0u32; 2];
        for seq in 1..=6u32 {
            let slot = (seq as usize - 1) % slots;
            jobs.send(Command::Wave(built_job(seq, slot, rows, &uses, vec![(slot, uses[slot])]))).unwrap();
            uses[slot] += 1;
            let started = Instant::now();
            while !reached(words.load(Counter::Landed), seq) {
                assert!(started.elapsed() < HANG, "healthy wave {seq} did not land");
                std::thread::yield_now();
            }
            for rank in 0..ranks {
                assert!(reached(words.load(Counter::Arrived(rank)), seq), "rank {rank} missing wave {seq}");
            }
            words.store(Counter::Consumed(slot), uses[slot]);
        }
        drained.store(true, Ordering::Release);
        drop(jobs);
        let (backend, result, highest) = worker.join().unwrap();
        result.expect("healthy prefill must complete without error");
        assert_eq!(highest, Some(6));
        assert_eq!(
            (quiesced.load(Ordering::SeqCst), cancelled.load(Ordering::SeqCst), abandoned.load(Ordering::SeqCst)),
            (0, 0, 0)
        );
        drop(backend);
        assert!(freed.load(Ordering::Acquire));
    });
    if healthy_before {
        assert!(cuteafd_transport::health::failure_reason().is_none());
    }
}

/// A link session registers the whole host pages that hold a request plane;
/// a plane whose pages reach outside its allocation is refused when it is made.
#[test]
fn a_request_plane_keeps_its_host_pages_inside_its_allocation() {
    // SAFETY: no arguments; reads a system constant.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let buffer = |ptr: usize, bytes: usize, device_id| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes, device_id, flags: 0 };
    // SAFETY (all): the addresses are never read; only the bounds check runs.
    let plane = |start: usize, bytes: usize, base: usize, extent: usize| unsafe {
        super::RequestPlane::new(buffer(start, bytes, 0), buffer(base, extent, 0)) };
    let base = 64 * page;
    assert!(plane(base, 8 * page, base, 8 * page).is_ok());
    assert!(plane(base + page + 256, 1000, base, 8 * page).is_ok());
    assert!(plane(base + 256, 8 * page - 256, base, 8 * page).is_ok());
    // The last page is cut short by the allocation's end.
    assert!(plane(base + 7 * page, page - 100, base, 8 * page - 100).is_err());
    // The first page starts before the allocation.
    assert!(plane(base + 256, page, base + 256, 8 * page).is_err());
    assert!(plane(base + 8 * page, page, base, 8 * page).is_err());
    assert!(plane(base, 0, base, 8 * page).is_err());
    assert!(unsafe { super::RequestPlane::new(buffer(base, page, 1), buffer(base, 8 * page, 0)) }.is_err());
    assert_eq!(plane(base + page, 3 * page, base, 8 * page).unwrap().buffer().ptr as usize, base + page);
}

/// `RequestPlane::new_at` and `RequestPlane::view` allow multi-slot slices
/// (including non-4K inner offsets like Kimi slot 1 at `1024 mod 4096`) to
/// share one registered `region` (1 MR per Spark rank) while validating region
/// host-page containment and slice bounds fail-closed.
#[test]
fn request_plane_new_at_supports_non_4k_inner_offsets_and_bounds_checks() -> Result<()> {
    let page = super::host_page_size()?;
    let buffer = |ptr: usize, bytes: usize, device_id: i32| CuteafdDeviceBuffer {
        ptr: ptr as *mut c_void, bytes, device_id, flags: 0,
    };
    let base = 64 * page;
    // Kimi K3 `unit=2752, waves=3`: wire = 8256 * 3696 = 30,514,176 B (3072 mod 4096),
    // paired with combined = 8256 * 7168 = 59,179,008 B in one allocation.
    let (unit_rows, waves, wire_stride, combined_stride) = (2752usize, 3usize, 3696usize, 7168usize);
    let wire_bytes = waves * unit_rows * wire_stride;
    let total_bytes = wire_bytes + waves * unit_rows * combined_stride;
    assert_eq!(wire_bytes % 4096, 3072, "standalone wire has 1 KiB trailing page overrun");
    let alloc = buffer(base, total_bytes, 0);
    let region = buffer(base, wire_bytes, 0);

    // Standalone wire allocation fails host-page containment; paired allocation succeeds.
    assert!(unsafe { super::RequestPlane::new_at(region, 0, unit_rows * wire_stride, region) }.is_err());

    let unit_bytes = unit_rows * wire_stride;
    assert_eq!(unit_bytes % 4096, 1024, "slot 1 starts at a non-4K inner offset");
    assert_eq!((2 * unit_bytes) % 4096, 2048, "slot 2 starts at a non-4K inner offset");

    let slots: Vec<_> = (0..waves).map(|slot| unsafe {
        super::RequestPlane::new_at(region, slot * unit_bytes, unit_bytes, alloc)
    }).collect::<Result<_>>()?;
    for (slot, plane) in slots.iter().enumerate() {
        assert_eq!(plane.region().ptr, region.ptr);
        assert_eq!(plane.region().bytes, region.bytes);
        assert_eq!(plane.offset(), slot * unit_bytes);
        assert_eq!(plane.slice().ptr as usize, base + slot * unit_bytes);
        assert_eq!(plane.slice().bytes, unit_bytes);
        assert_eq!(plane.buffer().ptr, plane.slice().ptr);
        assert_eq!(plane.buffer().bytes, plane.slice().bytes);
    }

    // Narrowing view inside `slots[1]` keeps the single registered region and shares `slots[1].out`.
    let sub_offset = unit_bytes + 64 * wire_stride;
    let sub_len = 1344 * wire_stride;
    let view = unsafe { slots[1].view(buffer(base + sub_offset, sub_len, 0)) }?;
    assert_eq!(view.region().ptr, region.ptr);
    assert_eq!(view.offset(), sub_offset);
    assert_eq!(view.slice().bytes, sub_len);
    assert!(Arc::ptr_eq(&view.out, &slots[1].out), "view must share its slot's in-flight guard");
    assert!(!Arc::ptr_eq(&slots[0].out, &slots[1].out), "distinct slots must keep independent guards");

    // N2: `view` validates against the slot slice, never the whole region — cross-slot aliasing
    // and widening back out of a narrowed view both fail closed.
    assert!(unsafe { slots[0].view(slots[1].slice()) }.is_err(), "slot 0 must refuse slot 1's slice");
    assert!(unsafe { slots[1].view(slots[0].slice()) }.is_err(), "slot 1 must refuse slot 0's slice");
    assert!(unsafe { slots[1].view(slots[2].slice()) }.is_err(), "slot 1 must refuse slot 2's slice");
    assert!(unsafe { slots[0].view(buffer(base + unit_bytes - 16, 32, 0)) }.is_err(),
        "straddling slot 0/1 boundary must fail closed");
    assert!(unsafe { view.view(slots[1].slice()) }.is_err(),
        "narrowed view must not widen back to parent slot");

    // Bounds, overflow, zero-length, null-pointer, and device mismatches all fail closed.
    assert!(unsafe { super::RequestPlane::new_at(region, 0, 0, alloc) }.is_err());
    assert!(unsafe { super::RequestPlane::new_at(region, wire_bytes, 1, alloc) }.is_err());
    assert!(unsafe { super::RequestPlane::new_at(region, wire_bytes - unit_bytes + 1, unit_bytes, alloc) }.is_err());
    assert!(unsafe { super::RequestPlane::new_at(region, usize::MAX, 1, alloc) }.is_err());
    assert!(unsafe { super::RequestPlane::new_at(buffer(0, page, 0), 0, page, alloc) }.is_err());
    assert!(unsafe { super::RequestPlane::new_at(region, 0, unit_bytes, buffer(base, total_bytes, 1)) }.is_err());
    assert!(unsafe { slots[0].view(buffer(base, 0, 0)) }.is_err());
    assert!(unsafe { slots[0].view(buffer(base - 16, unit_bytes, 0)) }.is_err());
    assert!(unsafe { slots[0].view(buffer(base + wire_bytes - 16, 32, 0)) }.is_err());
    assert!(unsafe { slots[0].view(buffer(base, unit_bytes, 1)) }.is_err());
    Ok(())
}

/// N6 CPU verification of the real `Waves::send_from` -> worker -> `Waves::land` ->
/// `Drop for Waves` lifecycle across multi-slot offsets:
/// - Multi-slot `RequestPlane::new_at` waves >= `IN_PLACE_MIN_BYTES` (including
///   non-4K inner offsets and narrowed `.view()` slices) emit `DevicePayload::at`
///   sharing ONE `(plane, plane_bytes)` registration across slots without copying
///   wire bytes into the staging arena;
/// - `Waves::send_from` arms each slot's `out` guard independently, refuses a
///   second in-place wave on the same slot (direct or via `.view()`), `Waves::land`
///   clears only that landed slot's guard, and `Drop for Waves` clears every
///   remaining unlanded slot's guard after joining the worker;
/// - Waves below `IN_PLACE_MIN_BYTES` or on a non-in-place transport fall back to
///   staging from `plane.slice()` (verified via real `sm_copy_regions` sentinel
///   bytes at the non-4K slot offset) and leave `out` false.
#[test]
fn send_from_multi_slot_offsets_guards_each_slot_and_stages_slice_on_fallback() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    struct EmptyFrame;
    impl ReplyFrame for EmptyFrame {
        fn len(&self) -> usize { 0 }
        fn device_address(&self) -> Option<u64> { None }
    }
    struct Captured {
        payload: Option<cuteafd_transport::DevicePayload>,
        first_wire_byte: u8,
        last_wire_byte: u8,
    }
    struct CaptureTransport {
        sends_device: bool,
        captured: Arc<Mutex<Vec<Captured>>>,
    }
    impl Transport for CaptureTransport {
        type Wave = ();
        type Frame = EmptyFrame;
        fn dispatch(&mut self, request: &ExpertProtocolV2Request, _landing: Option<&[cuteafd_transport::LandingSlice]>) -> Result<()> {
            self.captured.lock().unwrap().push(Captured {
                payload: request.device_payload(),
                first_wire_byte: request.hidden_payload.first().copied().unwrap_or(0),
                last_wire_byte: request.hidden_payload.last().copied().unwrap_or(0),
            });
            Ok(())
        }
        fn poll(&mut self, _wave: &mut (), _sink: &mut dyn FnMut(usize, u32, EmptyFrame) -> Result<()>) -> Result<Option<u8>> {
            Ok(Some(1))
        }
        fn timeout(&self) -> Duration { HANG }
        fn abandon(&mut self) {}
        fn retained_reply_slots(&self) -> Vec<usize> { vec![0] }
        fn sends_device_payloads(&self) -> bool { self.sends_device }
    }

    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;

    // Non-4K inner offsets (unit = 304 rows -> 304 * 3696 = 1,123,584 B >= 1 MiB,
    // 1,123,584 % 4096 == 1280 != 0) paired with trailing BF16 combined rows.
    let (slots, unit_rows, hidden, topk) = (3usize, 304usize, 3584usize, 16usize);
    let wire_row = hidden + hidden / 32; // 3696 B
    let reply_row = hidden * 2;
    let wire_unit = unit_rows * wire_row;
    assert!(wire_unit >= IN_PLACE_MIN_BYTES && wire_unit % 4096 != 0);
    let wire_total = slots * wire_unit;
    let combined_total = slots * unit_rows * reply_row;
    let arena = DeviceAllocation::new(&library, wire_total + combined_total, crate::shared::memory::TEST)?;
    let wire_region = CuteafdDeviceBuffer { bytes: wire_total, ..arena.buffer };
    // Stamp each slot with a distinct sentinel byte so staged fallback proves `plane.slice()` is copied.
    for slot in 0..slots {
        let slice = CuteafdDeviceBuffer {
            ptr: (wire_region.ptr as usize + slot * wire_unit) as *mut c_void,
            bytes: wire_unit, ..wire_region
        };
        library.copy_h2d(slice, &vec![0x31 + slot as u8; wire_unit])?;
    }
    let route_ids = DeviceAllocation::new(&library, unit_rows * topk * 4, crate::shared::memory::TEST)?;
    let route_weights = DeviceAllocation::new(&library, unit_rows * topk * 4, crate::shared::memory::TEST)?;
    library.copy_h2d(route_ids.buffer, &vec![0u8; route_ids.buffer.bytes])?;
    library.copy_h2d(route_weights.buffer, &vec![0u8; route_weights.buffer.bytes])?;
    let intake_range = DeviceAllocation::new(&library, slots * unit_rows * reply_row, crate::shared::memory::TEST)?;
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) { let _ = unsafe { self.0.cuda_stream_destroy(self.1) }; }
    }
    let _stream_guard = StreamGuard(&library, stream);

    let planes: Vec<_> = (0..slots).map(|slot| unsafe {
        super::RequestPlane::new_at(wire_region, slot * wire_unit, wire_unit, arena.buffer)
    }).collect::<Result<_>>()?;

    let make_build = |rows: usize| -> BuildRequest {
        Box::new(move |routes, wire| {
            let descriptors = (0..rows as u32).map(|r| cuteafd_transport::ExpertProtocolV2RowDescriptor {
                row_id: u64::from(r), source_kind: cuteafd_transport::ExpertV2SourceKind::Prefill,
                source_request_id: 1, token_position: u64::from(r),
                route_offset: r * topk as u32, route_count: topk as u32,
            }).collect();
            ExpertProtocolV2Request::new_bytes(1, 1, 0, hidden as u32,
                cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32, descriptors, routes, wire)
        })
    };

    for sends_device in [true, false] {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let max_layout = RouteStaging::new(unit_rows, topk, wire_row)?;
        let arenas: Vec<_> = (0..slots).map(|_| StagingArena::with_library(library.clone(), max_layout.bytes)).collect::<Result<_>>()?;
        let arena_alias: Vec<usize> = arenas.iter()
            .map(|a| library.cuda_host_buffer_device_alias(a.host()).map(|buf| buf.ptr as usize))
            .collect::<Result<_>>()?;
        let geometry = crate::shared::wave_geometry::SlotGeometry::new(slots, unit_rows)?;
        let storage = std::rc::Rc::new(ExchangeStorage {
            control: HostAllocation::new(&library, Counter::words(slots) * LINE, crate::shared::memory::TEST)?,
            pull_block: None, reply_reduce: None, geometry: geometry.clone(),
            prefill: true, format: cuteafd_core::SparkReplyFormat::Bf16,
        });
        let words = Words { base: storage.control.buffer.ptr as usize, slots };
        let mut native = Native {
            transport: CaptureTransport { sends_device, captured: captured.clone() },
            reply_formats: cuteafd_core::spark_reply::SparkReplyFormats::default(),
            reply_payloads: vec![0; slots], prefill_rows: 0, compressed_prefill_rows: 0,
            mixed_decode_rows: 0, timing: false, arenas: arenas.clone(),
            unstaged_rows: bytes::Bytes::from(vec![0u8; if sends_device { max_layout.bytes } else { 0 }]),
            words, pulls: Pulls { base: 0 }, slots, ranks: 1, row_bytes: reply_row, landing: 1,
            placed: true, receiving: vec![(0, Vec::new(), Vec::new())], retained: VecDeque::new(),
            route_observer: None,
            decode_wave: None,
            pre_read_delay_ns: Arc::default(),
        };
        let (jobs, inbox) = mpsc::channel();
        let worker = std::thread::Builder::new().name("test-send-from".into()).spawn(move || {
            let (result, highest) = run_worker(&mut native, &inbox, HANG, false);
            let result = finish_worker(&mut native, &inbox, result, highest);
            let frames = native.frames();
            (Box::new((native.transport, frames)) as Box<dyn std::any::Any + Send>, result)
        })?;
        let mut waves = Waves {
            library: &library, device_id: intake_range.buffer.device_id, jobs: Some(Arc::new(jobs)), worker: Some(worker),
            _storage: storage, words, arenas: arenas.clone(), arena_alias, pulls: None,
            pinned: 0, ranges: vec![intake_range.buffer], geometry, layouts: vec![None; slots],
            unread: vec![false; slots], uses: vec![0; slots], ranks: 1, row_bytes: reply_row,
            next_slot: 0, sequence: 0, outstanding: VecDeque::new(), grouping: Vec::new(),
            released: false, in_place: sends_device, masked_routes: false, sent_from: Vec::new(), clock: None,
            timed: false,
            mock_wait: true,
        };
        let wait_captured = |expected_len: usize| -> Result<()> {
            let started = Instant::now();
            while captured.lock().unwrap().len() < expected_len {
                ensure!(started.elapsed() < HANG, "timed out waiting for captured dispatch {expected_len}");
                std::thread::yield_now();
            }
            Ok(())
        };

        // 1) Small prefill wave (< 1 MiB) on slot 1 falls back to staged from slot 1's slice (`0x32`).
        let small_rows = 64usize;
        let small_layout = RouteStaging::new(small_rows, topk, wire_row)?;
        let small_ticket = unsafe {
            waves.send_from(small_rows, small_rows * reply_row, small_layout,
                [route_ids.buffer, route_weights.buffer], &planes[1], stream, false, make_build(small_rows))?
        };
        assert!(!planes[1].out.load(Ordering::Relaxed), "sub-threshold wave must stay staged without arming out");
        wait_captured(1)?;
        {
            let got = &captured.lock().unwrap()[0];
            assert_eq!(got.payload, None);
            assert_eq!((got.first_wire_byte, got.last_wire_byte), (0x32, 0x32),
                "staged fallback must copy from slot 1's non-4K offset slice");
        }
        let small_slot = small_ticket.slot();
        waves.land(small_ticket, stream)?;
        waves.consumed(small_slot, stream)?;

        // 2) Oversized wave exceeding the plane's slice fails closed.
        let over_layout = RouteStaging::new(unit_rows, topk, wire_row)?;
        let narrowed = unsafe { planes[0].view(CuteafdDeviceBuffer { bytes: wire_unit - wire_row, ..planes[0].slice() })? };
        assert!(unsafe {
            waves.send_from(unit_rows, unit_rows * reply_row, over_layout,
                [route_ids.buffer, route_weights.buffer], &narrowed, stream, false, make_build(unit_rows))
        }.is_err());

        // 3) Full concurrent waves across slots 0, 1 (non-4K offset), and 2 (288-row tail >= 1 MiB).
        // Zero arena wire regions first to verify in-place waves never stage wire bytes to host.
        for arena in &arenas {
            unsafe { std::ptr::write_bytes(arena.host().ptr.cast::<u8>(), 0, arena.bytes()); }
        }
        let mut tickets = VecDeque::new();
        for (i, (slot_idx, rows)) in [(0usize, unit_rows), (1, unit_rows), (2, 288)].into_iter().enumerate() {
            let layout = RouteStaging::new(rows, topk, wire_row)?;
            let ticket = unsafe {
                waves.send_from(rows, rows * reply_row, layout,
                    [route_ids.buffer, route_weights.buffer], &planes[slot_idx], stream, false, make_build(rows))?
            };
            if sends_device {
                assert!(planes[slot_idx].out.load(Ordering::Relaxed), "in-place send_from must arm slot {slot_idx} out");
                // Same slot (direct or via a narrowed view) refuses a second concurrent wave.
                let dup = RouteStaging::new(rows, topk, wire_row)?;
                assert!(unsafe {
                    waves.send_from(rows, rows * reply_row, dup,
                        [route_ids.buffer, route_weights.buffer], &planes[slot_idx], stream, false, make_build(rows))
                }.is_err());
                let view = unsafe { planes[slot_idx].view(planes[slot_idx].slice()) }?;
                let dup_view = RouteStaging::new(rows, topk, wire_row)?;
                assert!(unsafe {
                    waves.send_from(rows, rows * reply_row, dup_view,
                        [route_ids.buffer, route_weights.buffer], &view, stream, false, make_build(rows))
                }.is_err());
            } else {
                assert!(!planes[slot_idx].out.load(Ordering::Relaxed));
            }
            wait_captured(2 + i)?;
            {
                let got = &captured.lock().unwrap()[1 + i];
                if sends_device {
                    let p = got.payload.expect("transport must receive DevicePayload::at");
                    assert_eq!((p.plane(), p.plane_bytes(), p.offset(), p.bytes()),
                        (wire_region.ptr as u64, wire_total, slot_idx * wire_unit, rows * wire_row));
                    // Wire staging region in host arena stayed untouched (2 SM copy regions only).
                    let wire_offset = 2 * layout.route_bytes;
                    let host_wire = unsafe {
                        std::slice::from_raw_parts(arenas[ticket.slot()].host().ptr.cast::<u8>().add(wire_offset), 16)
                    };
                    assert!(host_wire.iter().all(|&b| b == 0), "in-place wave must not stage wire bytes to host");
                } else {
                    assert_eq!(got.payload, None);
                    let expected = 0x31 + slot_idx as u8;
                    assert_eq!((got.first_wire_byte, got.last_wire_byte), (expected, expected),
                        "non-in-place fallback must stage slot {slot_idx}'s exact offset slice");
                }
            }
            tickets.push_back(ticket);
        }

        // 4) Real `Waves::land` on ticket 0 clears ONLY slot 0's `out` guard while slots 1 & 2 stay armed.
        let t0 = tickets.pop_front().unwrap();
        let t0_slot = t0.slot();
        waves.land(t0, stream)?;
        waves.consumed(t0_slot, stream)?;
        if sends_device {
            assert!(!planes[0].out.load(Ordering::Relaxed), "land must clear landed slot 0");
            assert!(planes[1].out.load(Ordering::Relaxed), "unlanded slot 1 must stay guarded");
            assert!(planes[2].out.load(Ordering::Relaxed), "unlanded slot 2 must stay guarded");
            // Slot 0 immediately accepts a fresh `send_from` while slot 1 still refuses.
            let reuse = RouteStaging::new(unit_rows, topk, wire_row)?;
            let ticket0_again = unsafe {
                waves.send_from(unit_rows, unit_rows * reply_row, reuse,
                    [route_ids.buffer, route_weights.buffer], &planes[0], stream, false, make_build(unit_rows))?
            };
            assert!(planes[0].out.load(Ordering::Relaxed));
            wait_captured(5)?;
            let dup1 = RouteStaging::new(unit_rows, topk, wire_row)?;
            assert!(unsafe {
                waves.send_from(unit_rows, unit_rows * reply_row, dup1,
                    [route_ids.buffer, route_weights.buffer], &planes[1], stream, false, make_build(unit_rows))
            }.is_err());
            let _ = ticket0_again;
        }

        // 5) Real `Drop for Waves` with unlanded waves joins the worker cleanly and clears every guard.
        drop(waves);
        for (slot, plane) in planes.iter().enumerate() {
            assert!(!plane.out.load(Ordering::Relaxed), "Waves::drop must clear slot {slot}'s out guard");
        }
    }
    Ok(())
}

#[test]
fn mock_exchange_rejects_intake_overflow_before_staging() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    for (rows, reply_bytes) in [(usize::MAX, 1), (1, usize::MAX)] {
        let error = test_support::MockExchange::new(&library, 0, 2, rows, reply_bytes, 1, 64, false, None)
            .err().context("accepted an overflowing intake range")?;
        assert!(error.to_string().contains("mock Spark intake byte extent overflow"));
    }
    Ok(())
}

/// Shared [`PrefillRequestPlanes`] + [`WaveSend`] helper:
/// - Constructs per-slot `RequestPlane`s from `DeviceArena`s (`from_arenas`) and rejects
///   missing fields, overlapping slots, cross-device slots, and host-page overhang.
/// - Dispatches prefill waves >= `IN_PLACE_MIN_BYTES` via `Waves::send_from` (zero host wire
///   copy, exact `DevicePayload`), while keeping decode waves strictly host-staged (`Waves::send`)
///   even when `wire_bytes >= IN_PLACE_MIN_BYTES` and `sends_device == true`.
/// - Produces byte-identical headers, packed `ReplyOrigins`, `combined_reply` eligibility,
///   routes, and effective wire payloads across `send_from` (`sends_device = true`) and
///   `send` (`sends_device = false`), and stays format-agnostic (tested for both FP8 K32 and BF16).
#[test]
fn prefill_request_planes_dispatches_prefill_in_place_keeps_decode_staged_and_matches_origins_and_formats() -> Result<()> {
    use crate::shared::{
        memory::{device::Device, weight_arena::DeviceArena, DeviceAllocation},
        prefill_pipeline::{Unit, UnitSegment},
    };
    use cuteafd_core::memory_layout::ArenaTag;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use cuteafd_transport::{
        expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2RowDescriptor,
        ExpertV2Dtype, ExpertV2SourceKind,
    };

    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.configure_memory(&library, 1, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;

    let device0 = Device { library: &library, id: 0 };
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) { let _ = unsafe { self.0.cuda_stream_destroy(self.1) }; }
    }
    let _stream_guard = StreamGuard(&library, stream);

    // Format-agnostic: exercise both FP8 K32 (hidden=4096 -> 4224 B/row) and BF16 (hidden=2048 -> 4096 B/row).
    for (label, hidden, wire_row, dtype) in [
        ("fp8_k32", 4096usize, 4096 + 4096 / 32, ExpertV2Dtype::Fp8E4m3Ue8m0K32),
        ("bf16", 2048usize, 2048 * 2, ExpertV2Dtype::Bf16),
    ] {
        let (slots, unit_rows, topk) = (3usize, 260usize, 8usize);
        let wire_bytes = unit_rows * wire_row;
        assert!(wire_bytes >= IN_PLACE_MIN_BYTES, "{label}: {wire_bytes}");
        let reply_row = hidden * 2;

        // Build per-slot wave arenas with `"wire"` between `"input"` and `"delta"` (host-page contained).
        let make_arena = |device_id: i32, id: String| -> Result<DeviceArena<'_, cuteafd_core::memory_layout::arena_class::ReadWrite>> {
            let layout = WeightArenaLayout::new(
                id,
                [
                    ("input".into(), unit_rows * hidden * 2),
                    ("wire".into(), wire_bytes),
                    ("delta".into(), unit_rows * hidden * 2),
                    ("route_ids".into(), unit_rows * topk * 4),
                    ("route_weights".into(), unit_rows * topk * 4),
                ],
            )?;
            DeviceArena::new(Device { library: &library, id: device_id }, layout, ArenaTag::workspace("test/wave"))
        };
        let arenas: Vec<_> = (0..slots)
            .map(|slot| make_arena(0, format!("test.wave.{label}.{slot}")))
            .collect::<Result<_>>()?;
        let decode_arena = make_arena(0, format!("test.wave.{label}.decode"))?;

        let view_of = |arena: &DeviceArena<'_, cuteafd_core::memory_layout::arena_class::ReadWrite>, name: &str| -> Result<CuteafdDeviceBuffer> {
            let v = arena.layout().view(name).context("view")?;
            crate::shared::prefix::view(arena.allocation().buffer, v.offset(), v.bytes())
        };

        // Stamp distinct sentinel bytes into each slot's wire and routes, plus decode's wire.
        let mut slot_wire_sentinels = Vec::new();
        for (slot, arena) in arenas.iter().enumerate() {
            let wire = view_of(arena, "wire")?;
            let bytes = vec![0x41 + slot as u8; wire.bytes];
            library.copy_h2d(wire, &bytes)?;
            slot_wire_sentinels.push(bytes);
            let ids: Vec<u8> = (0..(unit_rows * topk) as u32)
                .map(|i| (slot as u32 * 13 + i) % 64)
                .flat_map(u32::to_ne_bytes)
                .collect();
            let weights: Vec<u8> = (0..unit_rows * topk)
                .map(|i| ((slot + 1) as f32) * 0.125 + (i % 8) as f32 * 0.01)
                .flat_map(f32::to_ne_bytes)
                .collect();
            library.copy_h2d(view_of(arena, "route_ids")?, &ids)?;
            library.copy_h2d(view_of(arena, "route_weights")?, &weights)?;
        }
        let decode_wire_bytes = vec![0x7au8; wire_bytes];
        library.copy_h2d(view_of(&decode_arena, "wire")?, &decode_wire_bytes)?;
        library.copy_h2d(view_of(&decode_arena, "route_ids")?, &vec![0u8; unit_rows * topk * 4])?;
        library.copy_h2d(view_of(&decode_arena, "route_weights")?, &vec![0u8; unit_rows * topk * 4])?;

        // Fail-closed constructor checks.
        assert!(unsafe { PrefillRequestPlanes::from_arenas(&arenas, "missing") }.is_err());
        let dup_buf = view_of(&arenas[0], "wire")?;
        let dup_alloc = arenas[0].allocation().raw_buffer();
        assert!(unsafe { PrefillRequestPlanes::new([(dup_buf, dup_alloc), (dup_buf, dup_alloc)]) }.is_err(),
            "overlapping slots must fail closed");
        let gpu1_arena = make_arena(1, format!("test.wave.{label}.gpu1"))?;
        let gpu1_buf = view_of(&gpu1_arena, "wire")?;
        let gpu1_alloc = gpu1_arena.allocation().raw_buffer();
        assert!(unsafe { PrefillRequestPlanes::new([(dup_buf, dup_alloc), (gpu1_buf, gpu1_alloc)]) }.is_err(),
            "cross-device slots must fail closed");
        // A 256-byte wire in a 256-byte allocation always spills outside its allocation
        // when rounded to 4 KiB host pages, regardless of allocator base alignment.
        let bad_wire_arena = DeviceArena::new(
            device0,
            WeightArenaLayout::new(format!("test.wave.{label}.bad"), [("wire".into(), 256)])?,
            ArenaTag::workspace("test/bad"),
        )?;
        assert!(unsafe { PrefillRequestPlanes::from_arenas(&[bad_wire_arena], "wire") }.is_err());

        // Valid per-slot registration.
        let planes = unsafe { PrefillRequestPlanes::from_arenas(&arenas, "wire") }?;
        assert_eq!(planes.len(), slots);
        assert!(!planes.is_empty());

        // Fail-closed selection checks.
        assert!(planes.select(true, 1, view_of(&decode_arena, "wire")?).is_err(), "decode slot != 0");
        assert!(planes.select(false, slots, view_of(&arenas[0], "wire")?).is_err(), "slot out of range");
        assert!(planes.select(false, 0, view_of(&arenas[1], "wire")?).is_err(), "wrong slot wire ptr");
        let short = CuteafdDeviceBuffer { bytes: wire_bytes - wire_row, ..view_of(&arenas[0], "wire")? };
        assert!(planes.select(false, 0, short).is_err(), "mismatched wire extent");
        assert!(planes.select(true, 0, view_of(&decode_arena, "wire")?)?.is_none(), "decode always staged");

        // Packed unit with two prompt segments (total = unit_rows >= 1 MiB).
        let packed_unit = Unit {
            index: 0,
            sequence: 0,
            segments: vec![
                UnitSegment { sequence: 0, rows: 0..110, tokens: 0..110, prompt_end: false, snapshot: false, head: true },
                UnitSegment { sequence: 1, rows: 110..unit_rows, tokens: 50..(50 + unit_rows - 110), prompt_end: false, snapshot: false, head: true },
            ],
            rows: 0..unit_rows,
            layers: 0..1,
            slot: 2,
            barrier: false,
        };
        let packed_origins = Arc::new(packed_unit.reply_origins()?.context("packed origins")?);

        let run_mode = |sends_device: bool| -> Result<Vec<test_support::CapturedWave>> {
            let mut mock = test_support::MockExchange::new(
                &library, 0, slots, unit_rows, reply_row, topk, wire_row, sends_device, None,
            )?;
            mock.zero_staging();
            let make_build = |id: u64, layer: usize, rows: usize, decode: bool| -> BuildRequest {
                let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
                Box::new(move |routes, wire| {
                    let descriptors = (0..rows as u32)
                        .map(|r| ExpertProtocolV2RowDescriptor {
                            row_id: u64::from(r),
                            source_kind: kind,
                            source_request_id: 1,
                            token_position: u64::from(r),
                            route_offset: r * topk as u32,
                            route_count: topk as u32,
                        })
                        .collect();
                    let mut req = ExpertProtocolV2Request::new_bytes(
                        id, 1, layer as u32, hidden as u32, dtype, descriptors, routes, wire,
                    )?;
                    req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    Ok(req)
                })
            };

            // 1) Concurrent multi-slot prefill: slot 0 singleton (>=1 MiB), slot 1 sub-threshold (32 rows),
            //    slot 2 packed with `ReplyOrigins` (>=1 MiB).
            let mut tickets = VecDeque::new();
            for (seq, (slot, rows, origins)) in [
                (1u64, (0usize, unit_rows, None)),
                (2u64, (1usize, 32usize, None)),
                (3u64, (2usize, unit_rows, Some(Arc::clone(&packed_origins)))),
            ] {
                let arena = &arenas[slot];
                let send = WaveSend {
                    decode: false,
                    slot,
                    rows,
                    topk,
                    wire_row_bytes: wire_row,
                    sources: [view_of(arena, "route_ids")?, view_of(arena, "route_weights")?, view_of(arena, "wire")?],
                    cold_masks: None,
                    origins,
                };
                let ticket = unsafe {
                    planes.send(&mut mock.waves, send, stream, make_build(seq, slot, rows, false))?
                };
                if sends_device && rows * wire_row >= IN_PLACE_MIN_BYTES {
                    assert!(planes.slot(slot).unwrap().out.load(Ordering::Relaxed));
                    // Duplicate in-place send on the same slot before `land` must fail closed.
                    let dup = WaveSend {
                        decode: false,
                        slot,
                        rows,
                        topk,
                        wire_row_bytes: wire_row,
                        sources: [view_of(arena, "route_ids")?, view_of(arena, "route_weights")?, view_of(arena, "wire")?],
                        cold_masks: None,
                        origins: None,
                    };
                    assert!(unsafe { planes.send(&mut mock.waves, dup, stream, make_build(99, slot, rows, false)) }.is_err());
                } else {
                    assert!(!planes.slot(slot).unwrap().out.load(Ordering::Relaxed));
                }
                tickets.push_back((slot, rows, ticket));
            }
            for (slot, rows, ticket) in tickets {
                mock.wait_landed(&ticket)?;
                if sends_device && rows * wire_row >= IN_PLACE_MIN_BYTES {
                    let layout = RouteStaging::new(rows, topk, wire_row)?;
                    let host_wire = mock.staging_bytes(ticket.slot(), 2 * layout.route_bytes, 32)?;
                    assert!(host_wire.iter().all(|&b| b == 0), "{label} slot {slot}: in-place wave staged wire bytes to host");
                }
                let rslot = ticket.slot();
                mock.waves.land(ticket, stream)?;
                mock.waves.consumed(rslot, stream)?;
                assert!(!planes.slot(slot).unwrap().out.load(Ordering::Relaxed));
            }

            // 2) Decode wave with `unit_rows` (>= 1 MiB!) MUST STILL stay host-staged (`device_payload == None`).
            let decode_send = WaveSend {
                decode: true,
                slot: 0,
                rows: unit_rows,
                topk,
                wire_row_bytes: wire_row,
                sources: [
                    view_of(&decode_arena, "route_ids")?,
                    view_of(&decode_arena, "route_weights")?,
                    view_of(&decode_arena, "wire")?,
                ],
                cold_masks: None,
                origins: None,
            };
            let dec_ticket = unsafe {
                planes.send(&mut mock.waves, decode_send, stream, make_build(4, 7, unit_rows, true))?
            };
            mock.wait_landed(&dec_ticket)?;
            let dec_slot = dec_ticket.slot();
            mock.waves.land(dec_ticket, stream)?;
            mock.waves.consumed(dec_slot, stream)?;

            Ok(mock.take_captured())
        };

        let in_place = run_mode(true)?;
        let staged = run_mode(false)?;
        assert_eq!(in_place.len(), 4);
        assert_eq!(staged.len(), 4);

        // Compare `send_from` vs `send` wave-by-wave: headers, packed origins, routes, and wire bytes match.
        for (idx, (ip, st)) in in_place.iter().zip(&staged).enumerate() {
            assert_eq!(ip.header, st.header, "{label} wave {idx} header");
            assert_eq!(ip.rows, st.rows, "{label} wave {idx} rows/origins");
            assert_eq!(ip.routes, st.routes, "{label} wave {idx} routes");
            assert_eq!(st.device_payload, None, "{label} staged wave {idx} must have no device_payload");
        }
        // Wave 0 (slot 0, >=1 MiB prefill): in-place DevicePayload targeting slot 0's `wire`.
        let p0 = in_place[0].device_payload.context("wave 0 in-place payload")?;
        let w0 = view_of(&arenas[0], "wire")?;
        assert_eq!((p0.plane(), p0.plane_bytes(), p0.offset(), p0.bytes()), (w0.ptr as u64, w0.bytes, 0, wire_bytes));
        assert_eq!(staged[0].hidden_payload, slot_wire_sentinels[0]);

        // Wave 1 (slot 1, 32 rows < 1 MiB prefill): staged fallback from slot 1's `wire`.
        assert_eq!(in_place[1].device_payload, None);
        assert_eq!(in_place[1].hidden_payload, slot_wire_sentinels[1][..32 * wire_row]);
        assert_eq!(staged[1].hidden_payload, slot_wire_sentinels[1][..32 * wire_row]);

        // Wave 2 (slot 2, >=1 MiB packed prefill with ReplyOrigins): in-place targeting slot 2's `wire`,
        // with packed `source_request_id` (1 then 2) and `token_position` preserved identically.
        let p2 = in_place[2].device_payload.context("wave 2 packed in-place payload")?;
        let w2 = view_of(&arenas[2], "wire")?;
        assert_eq!((p2.plane(), p2.plane_bytes(), p2.offset(), p2.bytes()), (w2.ptr as u64, w2.bytes, 0, wire_bytes));
        assert_eq!(in_place[2].rows[0].source_request_id, 1);
        assert_eq!(in_place[2].rows[109].token_position, 109);
        assert_eq!(in_place[2].rows[110].source_request_id, 2);
        assert_eq!(in_place[2].rows[110].token_position, 50);
        assert_eq!(staged[2].hidden_payload, slot_wire_sentinels[2]);

        // Wave 3 (decode, even >= 1 MiB!): ALWAYS host-staged (`device_payload == None`).
        assert_eq!(in_place[3].device_payload, None, "{label}: decode wave must never use send_from");
        assert_eq!(in_place[3].hidden_payload, decode_wire_bytes);
        assert_eq!(staged[3].hidden_payload, decode_wire_bytes);
    }

    // Smoke-check zero-slot PrefillRequestPlanes fails closed on prefill but allows decode.
    let empty = unsafe { PrefillRequestPlanes::new(std::iter::empty()) }?;
    assert!(empty.is_empty());
    let dummy = DeviceAllocation::new(&library, 4096, crate::shared::memory::TEST)?;
    assert!(empty.select(true, 0, dummy.buffer)?.is_none());
    assert!(empty.select(false, 0, dummy.buffer).is_err());
    Ok(())
}

/// #1520 §5.4 / §6.3: dual-zero test (`flag == 0, +36 == 0` executes ALL canonical routes vs
/// `flag == 1, +36 == 0` skips ALL routes) across BOTH staged (`Waves::send` / `Waves::send_masked`)
/// AND in-place (`Waves::send_from` / `Waves::send_from_masked`) paths, plus both phases
/// of `PrefillRequestPlanes::send`.
#[test]
fn spark_waves_masked_routes_dual_zero_staged_and_in_place() -> Result<()> {
    use crate::shared::memory::{
        device::Device,
        weight_arena::DeviceArena,
        DeviceAllocation,
    };
    use cuteafd_core::{memory_layout::ArenaTag, ExpertGeometry};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use cuteafd_transport::{
        expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
        ExpertV2SourceKind,
    };

    let geometry = ExpertGeometry::DEEPSEEK_V41;
    let _ = cuteafd_core::set_expert_geometry(geometry);
    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let topk = geometry.topk as usize;
    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
    let wire_row = dtype.row_bytes(hidden)?;
    let reply_row = geometry.reply_row_bytes().context("reply_row_bytes")?;
    // Choose row count so `unit_rows * wire_row >= IN_PLACE_MIN_BYTES` (1 MiB) for real in-place send!
    let unit_rows = IN_PLACE_MIN_BYTES.div_ceil(wire_row);
    let wire_bytes = unit_rows * wire_row;
    let full_mask = (1u32 << topk) - 1;

    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let device0 = Device { library: &library, id: 0 };
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.cuda_stream_destroy(self.1) };
        }
    }
    let _stream_guard = StreamGuard(&library, stream);

    let arena = DeviceArena::new(
        device0,
        WeightArenaLayout::new(
            "test.masked.wave",
            [
                ("wire".into(), wire_bytes),
                ("route_ids".into(), unit_rows * topk * 4),
                ("route_weights".into(), unit_rows * topk * 4),
                ("cold_masks_zero".into(), unit_rows * 4),
                ("cold_masks_mixed".into(), unit_rows * 4),
            ],
        )?,
        ArenaTag::workspace("test/masked_wave"),
    )?;
    let view_of = |name: &str| -> Result<CuteafdDeviceBuffer> {
        let v = arena.layout().view(name).context("view")?;
        crate::shared::prefix::view(arena.allocation().buffer, v.offset(), v.bytes())
    };
    let wire_buf = view_of("wire")?;
    let ids_buf = view_of("route_ids")?;
    let weights_buf = view_of("route_weights")?;
    let zero_masks_buf = view_of("cold_masks_zero")?;
    let mixed_masks_buf = view_of("cold_masks_mixed")?;

    let wire_payload = vec![0x5cu8; wire_bytes];
    library.copy_h2d(wire_buf, &wire_payload)?;
    let expected_ids: Vec<u32> = (0..unit_rows)
        .flat_map(|row| (0..topk).map(move |slot| ((row * topk + slot) % geometry.experts as usize) as u32))
        .collect();
    let expected_weights: Vec<f32> = (0..unit_rows * topk)
        .map(|i| 0.125 + (i % 7) as f32 * 0.01)
        .collect();
    library.copy_h2d(
        ids_buf,
        &expected_ids.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
    )?;
    library.copy_h2d(
        weights_buf,
        &expected_weights.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
    )?;
    let zero_masks = vec![0u32; unit_rows];
    let mixed_masks: Vec<u32> = (0..unit_rows)
        .map(|r| match r % 3 {
            0 => 0,
            1 => full_mask,
            _ => 0x5555_5555u32 & full_mask,
        })
        .collect();
    library.copy_h2d(
        zero_masks_buf,
        &zero_masks.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
    )?;
    library.copy_h2d(
        mixed_masks_buf,
        &mixed_masks.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
    )?;

    let arenas = [arena];
    let planes = unsafe { PrefillRequestPlanes::from_arenas(&arenas, "wire") }?;
    let plane = planes.slot(0).context("slot 0 plane")?;

    let make_build = |id: u64, decode: bool| -> BuildRequest {
        let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        Box::new(move |routes, wire| {
            let descriptors = (0..unit_rows as u32)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: u64::from(r),
                    source_kind: kind,
                    source_request_id: 1,
                    token_position: u64::from(r),
                    route_offset: r * topk as u32,
                    route_count: topk as u32,
                })
                .collect();
            let mut req = ExpertProtocolV2Request::new_bytes(
                id,
                1,
                0,
                hidden as u32,
                dtype,
                descriptors,
                routes,
                wire,
            )?;
            req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(req)
        })
    };

    // Exercise BOTH staged (`sends_device = false`) AND in-place (`sends_device = true`).
    for sends_device in [false, true] {
        let mut mock = test_support::MockExchange::new(
            &library,
            0,
            2,
            unit_rows,
            reply_row,
            topk,
            wire_row,
            sends_device,
            None,
        )?;
        let payload_bytes = unit_rows * reply_row;
        let unmasked_layout = RouteStaging::new(unit_rows, topk, wire_row)?;
        let masked_layout = RouteStaging::with_masks(unit_rows, topk, wire_row)?;

        // Wave 0: unmasked (`flag == 0, +36 == 0`) via staged `send` or in-place `send_from`.
        let t0 = if sends_device {
            unsafe {
                mock.waves.send_from(
                    unit_rows,
                    payload_bytes,
                    unmasked_layout,
                    [ids_buf, weights_buf],
                    plane,
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Prefill),
                    make_build(10, false),
                )?
            }
        } else {
            unsafe {
                mock.waves.send(
                    unit_rows,
                    payload_bytes,
                    unmasked_layout,
                    [ids_buf, weights_buf, wire_buf],
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Decode),
                    make_build(10, true),
                )?
            }
        };
        mock.wait_landed(&t0)?;
        let s0 = t0.slot();
        mock.waves.land(t0, stream)?;
        mock.waves.consumed(s0, stream)?;

        // Wave 1: masked with all-zero masks (`flag == 1, +36 == 0`) via staged `send_masked` or in-place `send_from_masked`.
        let t1 = if sends_device {
            unsafe {
                mock.waves.send_from_masked(
                    unit_rows,
                    payload_bytes,
                    masked_layout,
                    [ids_buf, weights_buf],
                    zero_masks_buf,
                    plane,
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Prefill),
                    make_build(11, false),
                )?
            }
        } else {
            unsafe {
                mock.waves.send_masked(
                    unit_rows,
                    payload_bytes,
                    masked_layout,
                    [ids_buf, weights_buf, wire_buf],
                    zero_masks_buf,
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Decode),
                    make_build(11, true),
                )?
            }
        };
        mock.wait_landed(&t1)?;
        let s1 = t1.slot();
        mock.waves.land(t1, stream)?;
        mock.waves.consumed(s1, stream)?;

        // Wave 2: masked with mixed all-hot / all-cold / alternating masks.
        let t2 = if sends_device {
            unsafe {
                mock.waves.send_from_masked(
                    unit_rows,
                    payload_bytes,
                    masked_layout,
                    [ids_buf, weights_buf],
                    mixed_masks_buf,
                    plane,
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Prefill),
                    make_build(12, false),
                )?
            }
        } else {
            unsafe {
                mock.waves.send_masked(
                    unit_rows,
                    payload_bytes,
                    masked_layout,
                    [ids_buf, weights_buf, wire_buf],
                    mixed_masks_buf,
                    stream,
                    single_reply_eligible(unit_rows, ExpertV2SourceKind::Decode),
                    make_build(12, true),
                )?
            }
        };
        mock.wait_landed(&t2)?;
        let s2 = t2.slot();
        mock.waves.land(t2, stream)?;
        mock.waves.consumed(s2, stream)?;

        let captured = mock.take_captured();
        assert_eq!(captured.len(), 3);
        for wave in &captured {
            assert_eq!(wave.device_payload.is_some(), sends_device);
        }

        // Re-encode each captured wave into a wire frame and parse with `BackboneRequest::parse` + `copy_routes_into`!
        let reencode = |w: &test_support::CapturedWave| -> Result<Vec<u8>> {
            let payload = if sends_device {
                wire_payload.clone()
            } else {
                w.hidden_payload.clone()
            };
            let mut req = ExpertProtocolV2Request::new(
                w.header.request_id,
                w.header.placement_version,
                w.header.layer_id,
                w.header.hidden_dim,
                w.header.hidden_dtype,
                w.rows.clone(),
                w.routes.clone(),
                payload,
            )?;
            req.header.flags = w.header.flags & !EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
            if let Some(masks) = &w.route_masks {
                req = req.with_masked_routes(masks.clone())?;
            }
            req.encode()
        };

        let frame0 = reencode(&captured[0])?;
        let frame1 = reencode(&captured[1])?;
        let frame2 = reencode(&captured[2])?;
        assert_eq!(frame0.len(), frame1.len());
        assert_eq!(frame1.len(), frame2.len());
        assert_eq!(captured[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 0);
        assert_ne!(captured[1].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 0);
        assert_eq!(captured[0].route_masks, None);
        assert_eq!(captured[1].route_masks.as_deref(), Some(zero_masks.as_slice()));
        assert_eq!(captured[2].route_masks.as_deref(), Some(mixed_masks.as_slice()));

        // Dual-zero verification through `copy_routes_into` on poisoned buffers!
        let mut out_ids = vec![888_888i32; unit_rows * topk];
        let mut out_weights = vec![f32::NAN; unit_rows * topk];
        let br0 = BackboneRequest::parse(&frame0, unit_rows as u32)?;
        br0.copy_routes_into(&mut out_ids, &mut out_weights)?;
        for i in 0..unit_rows * topk {
            assert_eq!(out_ids[i], expected_ids[i] as i32);
            assert_eq!(out_weights[i].to_bits(), expected_weights[i].to_bits());
        }

        out_ids.fill(888_888);
        out_weights.fill(f32::NAN);
        let br1 = BackboneRequest::parse(&frame1, unit_rows as u32)?;
        br1.copy_routes_into(&mut out_ids, &mut out_weights)?;
        assert!(out_ids.iter().all(|&id| id == -1), "sends_device={sends_device}: flag=1,+36=0 must skip all");
        assert!(out_weights.iter().all(|&w| w == 0.0 && w.to_bits() == 0));

        out_ids.fill(888_888);
        out_weights.fill(f32::NAN);
        let br2 = BackboneRequest::parse(&frame2, unit_rows as u32)?;
        br2.copy_routes_into(&mut out_ids, &mut out_weights)?;
        for row in 0..unit_rows {
            let mask = mixed_masks[row];
            for slot in 0..topk {
                let idx = row * topk + slot;
                if (mask >> slot) & 1 != 0 {
                    assert_eq!(out_ids[idx], expected_ids[idx] as i32);
                    assert_eq!(out_weights[idx].to_bits(), expected_weights[idx].to_bits());
                } else {
                    assert_eq!(out_ids[idx], -1);
                    assert_eq!(out_weights[idx], 0.0);
                }
            }
        }
    }

    // `PrefillRequestPlanes::send` takes masks in both phases: prefill in place, decode staged by the host.
    for decode in [false, true] {
        let mut mock = test_support::MockExchange::new(&library, 0, 2, unit_rows, reply_row, topk, wire_row, true, None)?;
        let send = WaveSend {
            decode,
            slot: 0,
            rows: unit_rows,
            topk,
            wire_row_bytes: wire_row,
            sources: [ids_buf, weights_buf, wire_buf],
            cold_masks: Some(mixed_masks_buf),
            origins: None,
        };
        let ticket = unsafe { planes.send(&mut mock.waves, send, stream, make_build(20, decode))? };
        mock.wait_landed(&ticket)?;
        let rslot = ticket.slot();
        mock.waves.land(ticket, stream)?;
        mock.waves.consumed(rslot, stream)?;
        let cap = mock.take_captured();
        assert_eq!(cap.len(), 1);
        assert_eq!(cap[0].device_payload.is_some(), !decode);
        assert_ne!(cap[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 0);
        assert_eq!(cap[0].route_masks.as_deref(), Some(mixed_masks.as_slice()));
    }
    let _ = DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?;
    Ok(())
}

/// #1520 §5.4: exercise production `spark_intake::bootstrap_staging_bytes` with full-capacity
/// masked decode waves (including odd `rows = 3` needing 16-byte wire alignment padding).
/// Masked sizing succeeds end-to-end while default unmasked sizing fails closed in `submit`.
#[test]
fn production_bootstrap_staging_sizes_full_capacity_masked_decode_wave() -> Result<()> {
    use crate::shared::memory::{device::Device, weight_arena::DeviceArena};
    use cuteafd_core::{memory_layout::ArenaTag, ExpertGeometry};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use cuteafd_transport::{
        EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
        ExpertV2SourceKind, SparkSessionShape,
    };

    let _ = cuteafd_core::set_expert_geometry(ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let topk = geometry.topk as usize;
    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
    let wire_row = dtype.row_bytes(hidden)?;
    let reply_row = geometry.reply_row_bytes().context("reply_row_bytes")?;

    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let device0 = Device { library: &library, id: 0 };
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.cuda_stream_destroy(self.1) };
        }
    }
    let _stream_guard = StreamGuard(&library, stream);

    for rows in [3usize, 64] {
        let shape_req = ExpertProtocolV2Request::new(
            0,
            1,
            0,
            hidden as u32,
            dtype,
            (0..rows as u32)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: u64::from(r),
                    source_kind: ExpertV2SourceKind::Decode,
                    source_request_id: 1,
                    token_position: u64::from(r),
                    route_offset: r * topk as u32,
                    route_count: topk as u32,
                })
                .collect(),
            (0..rows as u32)
                .flat_map(|r| {
                    (0..topk as u32).map(move |slot| cuteafd_transport::ExpertProtocolV2RouteEntry {
                        row_index: r,
                        expert_id: slot,
                        gate_weight: 0.0,
                    })
                })
                .collect(),
            vec![0u8; rows * wire_row],
        )?;
        let shape = SparkSessionShape::from_request(&shape_req)?;
        let unmasked_bytes = crate::shared::spark_intake::bootstrap_staging_bytes(&shape, false)?;
        let masked_bytes = crate::shared::spark_intake::bootstrap_staging_bytes(&shape, true)?;
        let expected_layout = RouteStaging::with_masks(rows, topk, wire_row)?;
        assert_eq!(masked_bytes, expected_layout.bytes);
        assert_eq!(expected_layout.route_meta_bytes() % 16, 0);
        assert!(masked_bytes > unmasked_bytes);

        let arena = DeviceArena::new(
            device0,
            WeightArenaLayout::new_aligned_64k(
                format!("test.prod_masked.{rows}"),
                [
                    ("wire".into(), rows * wire_row, 256),
                    ("route_ids".into(), rows * topk * 4, 256),
                    ("route_weights".into(), rows * topk * 4, 256),
                    ("cold_masks".into(), rows * 4, 256),
                    ("page_pad".into(), 4096, 256),
                ],
            )?,
            ArenaTag::workspace("test/prod_masked"),
        )?;
        let view_of = |name: &str| -> Result<CuteafdDeviceBuffer> {
            let v = arena.layout().view(name).context("view")?;
            crate::shared::prefix::view(arena.allocation().buffer, v.offset(), v.bytes())
        };
        let wire_buf = view_of("wire")?;
        let ids_buf = view_of("route_ids")?;
        let weights_buf = view_of("route_weights")?;
        let masks_buf = view_of("cold_masks")?;
        let wire_payload: Vec<u8> = (0..rows * wire_row).map(|i| (i * 31 % 251) as u8).collect();
        let masks: Vec<u32> = (0..rows).map(|r| (r as u32 + 1) & ((1u32 << topk) - 1)).collect();
        library.copy_h2d(wire_buf, &wire_payload)?;
        library.copy_h2d(ids_buf, &vec![0u8; rows * topk * 4])?;
        library.copy_h2d(weights_buf, &vec![0u8; rows * topk * 4])?;
        library.copy_h2d(
            masks_buf,
            &masks.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
        )?;

        let make_build = |id: u64| -> BuildRequest {
            Box::new(move |routes, wire| {
                let descriptors = (0..rows as u32)
                    .map(|r| ExpertProtocolV2RowDescriptor {
                        row_id: u64::from(r),
                        source_kind: ExpertV2SourceKind::Decode,
                        source_request_id: 1,
                        token_position: u64::from(r),
                        route_offset: r * topk as u32,
                        route_count: topk as u32,
                    })
                    .collect();
                ExpertProtocolV2Request::new_bytes(
                    id,
                    1,
                    0,
                    hidden as u32,
                    dtype,
                    descriptors,
                    routes,
                    wire,
                )
            })
        };

        let arenas = [arena];
        let planes = unsafe { PrefillRequestPlanes::from_arenas(&arenas, "wire") }?;

        // Default unmasked production staging MUST reject a full-capacity masked wave by link state!
        let mut unmasked_mock = test_support::MockExchange::new_with_masks(
            &library,
            0,
            1,
            rows,
            reply_row,
            topk,
            wire_row,
            false,
            false,
            None,
        )?;
        let err = unsafe {
            planes.send(
                &mut unmasked_mock.waves,
                WaveSend {
                    decode: true,
                    slot: 0,
                    rows,
                    topk,
                    wire_row_bytes: wire_row,
                    sources: [ids_buf, weights_buf, wire_buf],
                    cold_masks: Some(masks_buf),
                    origins: None,
                },
                stream,
                make_build(1),
            )
        }
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("masked wave on a link bootstrapped without mask staging"),
            "unexpected error: {err:#}"
        );

        // Even if an unmasked link's arena is oversized to fit `masked_bytes`, dispatch MUST still
        // fail immediately by `masked_routes` link state (before touching arena sizing).
        let mut oversized_unmasked = test_support::MockExchange::new_with_masks(
            &library,
            0,
            1,
            rows,
            reply_row,
            topk,
            wire_row,
            true,
            false,
            None,
        )?;
        assert!(oversized_unmasked.waves.fits(masked_bytes));
        oversized_unmasked.waves.masked_routes = false;
        let masked_layout = RouteStaging::with_masks(rows, topk, wire_row)?;
        let state_err = unsafe {
            oversized_unmasked.waves.send_masked(
                rows,
                rows * reply_row,
                masked_layout,
                [ids_buf, weights_buf, wire_buf],
                masks_buf,
                stream,
                false,
                make_build(1),
            )
        }
        .unwrap_err();
        assert!(
            format!("{state_err:#}").contains("masked wave on a link bootstrapped without mask staging"),
            "unexpected error: {state_err:#}"
        );
        let plane0 = planes.slot(0).context("slot 0 plane")?;
        let from_state_err = unsafe {
            oversized_unmasked.waves.send_from_masked(
                rows,
                rows * reply_row,
                masked_layout,
                [ids_buf, weights_buf],
                masks_buf,
                plane0,
                stream,
                false,
                make_build(1),
            )
        }
        .unwrap_err();
        assert!(
            format!("{from_state_err:#}").contains("masked wave on a link bootstrapped without mask staging"),
            "unexpected error: {from_state_err:#}"
        );
        let dispatch_state_err = unsafe {
            planes.send(
                &mut oversized_unmasked.waves,
                WaveSend {
                    decode: true,
                    slot: 0,
                    rows,
                    topk,
                    wire_row_bytes: wire_row,
                    sources: [ids_buf, weights_buf, wire_buf],
                    cold_masks: Some(masks_buf),
                    origins: None,
                },
                stream,
                make_build(1),
            )
        }
        .unwrap_err();
        assert!(
            format!("{dispatch_state_err:#}").contains("masked wave on a link bootstrapped without mask staging"),
            "unexpected error: {dispatch_state_err:#}"
        );

        // Masked production staging MUST accept the full-capacity masked wave cleanly!
        let mut masked_mock = test_support::MockExchange::new_with_masks(
            &library,
            0,
            1,
            rows,
            reply_row,
            topk,
            wire_row,
            true,
            false,
            None,
        )?;
        let ticket = unsafe {
            planes.send(
                &mut masked_mock.waves,
                WaveSend {
                    decode: true,
                    slot: 0,
                    rows,
                    topk,
                    wire_row_bytes: wire_row,
                    sources: [ids_buf, weights_buf, wire_buf],
                    cold_masks: Some(masks_buf),
                    origins: None,
                },
                stream,
                make_build(2),
            )?
        };
        masked_mock.wait_landed(&ticket)?;
        let slot = ticket.slot();
        masked_mock.waves.land(ticket, stream)?;
        masked_mock.waves.consumed(slot, stream)?;
        let cap = masked_mock.take_captured();
        assert_eq!(cap.len(), 1);
        assert_ne!(cap[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 0);
        assert_eq!(cap[0].route_masks.as_deref(), Some(masks.as_slice()));
        assert_eq!(cap[0].hidden_payload, wire_payload);
    }
    Ok(())
}

/// The card reads a block of zeros as zeros, and tiny blocks as their values: the bytes and values are written out by hand.
#[test]
#[ignore = "requires a CUDA GPU and CUTEAFD_PLANE_UPLOAD_LIBRARY of a build with expert_reply_reduce"]
fn gpu_reads_zero_and_tiny_reply_blocks() -> Result<()> {
    use crate::shared::{experts::reply::host, memory::{DeviceAllocation, TEST}};
    use cuteafd_core::SparkReplyFormat::{Fp8, Nvfp4};
    const HIDDEN: usize = 32;
    let path = library_path()?;
    // SAFETY: the opt-in path names the matching built native library.
    let library = unsafe { NativeLibrary::load(&path)? };
    let fused = std::rc::Rc::new(library.programs()?.bound("expert_reply_reduce",
        &["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "shared", "out", "mode"])?);
    let stream = crate::shared::spark_intake::WarmStream::new(&library)?;
    let mut wrong = Vec::new();
    for (format, word) in [(Fp8, 1u32), (Nvfp4, 2)] {
        let edges = host::edges().into_iter().filter(|edge| edge.0 == format).collect::<Vec<_>>();
        let (rows, wire) = (edges.len(), edges.iter().flat_map(|edge| edge.2.clone()).collect::<Vec<u8>>());
        let read = edges.iter().flat_map(|edge| edge.3.clone()).collect::<Vec<u16>>();
        let planes = [wire.clone(), vec![0; wire.len()]].iter().map(|bytes| {
            let plane = DeviceAllocation::new(&library, 4096, TEST)?;
            library.copy_h2d(plane.buffer, bytes)?;
            Ok(plane)
        }).collect::<Result<Vec<_>>>()?;
        let output = DeviceAllocation::new(&library, rows * HIDDEN * 2, TEST)?;
        let mut mode = HostAllocation::new(&library, 64, TEST)?;
        mode.bytes_mut()[..4].copy_from_slice(&word.to_le_bytes());
        for ranks in [1usize, 2] {
            library.copy_h2d(output.buffer, &vec![0xa5; rows * HIDDEN * 2])?;
            let mut pointers = [std::ptr::null::<u16>(); MAX_INTAKE_RANKS];
            for (pointer, plane) in pointers.iter_mut().zip(&planes[..ranks]) { *pointer = plane.buffer.ptr.cast(); }
            let reduction = ReplyReduction { planes: pointers, ranks: ranks as u32, hidden: HIDDEN, capacity: rows,
                fused: Some(fused.clone()), mode: mode.buffer.ptr.cast() };
            // SAFETY: planes, mode, output and stream live until the stream has drained; none of them overlap.
            unsafe {
                reduction.launch(&library, std::ptr::null(), output.buffer.ptr.cast(), rows, stream.raw())?;
                library.cuda_stream_synchronize(stream.raw())?;
            }
            let mut out = vec![0; rows * HIDDEN * 2];
            library.copy_d2h_quiescent(&mut out, output.buffer)?;
            let got = out.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
            // A second Spark that sends zeros changes nothing but the sign of -0.
            let want = read.iter().map(|&v| if ranks == 2 && v == 0x8000 { 0 } else { v }).collect::<Vec<_>>();
            let differ = got.iter().zip(&want).enumerate().filter(|(_, (got, want))| got != want)
                .map(|(at, (got, want))| format!("row {} column {}: {got:#06x} for {want:#06x}", at / HIDDEN, at % HIDDEN)).collect::<Vec<_>>();
            println!("{format}, {ranks} ranks, {rows} rows: {} values differ {differ:?}", differ.len());
            if !differ.is_empty() { wrong.push(format!("{format}, {ranks} ranks")); }
        }
    }
    ensure!(wrong.is_empty(), "wrong: {}", wrong.join("; "));
    Ok(())
}

/// The card's side of a compressed reply: the engine's own reduction of the replies that
/// `glm54_spark_compressed_replies_lose_what_their_format_loses` kept, against the host, bit by bit. BF16 replies also go
/// through the native reducer that runs when no format is set.
#[test]
#[ignore = "requires a GPU, CUTEAFD_PLANE_UPLOAD_LIBRARY with the kernel library beside it, and CUTEAFD_REPLY_DIR with the Sparks' replies; run alone"]
fn gpu_adds_the_replies_of_glm54_sparks() -> Result<()> {
    use crate::shared::{experts::reply::host, memory::{DeviceAllocation, TEST}};
    use cuteafd_core::SparkReplyFormat::{self, Bf16, Fp8, Nvfp4};
    use cuteafd_loader_glm54::families::glm54::live::{error, FP8_REPLY_LIMIT, LIMIT, NVFP4_REPLY_LIMIT};
    use cuteafd_loader_glm54::families::glm54::routed::GEOMETRY;
    const HIDDEN: usize = GEOMETRY.hidden as usize;
    const ROWS: usize = 64;
    let folder = std::path::PathBuf::from(std::env::var_os("CUTEAFD_REPLY_DIR").context("set CUTEAFD_REPLY_DIR")?);
    let path = library_path()?;
    // The native reducer takes its width from the geometry the library is loaded for.
    // SAFETY: the opt-in path names the matching built native library.
    let library = unsafe { NativeLibrary::load_for_experts(&path, GEOMETRY)? };
    let fused = std::rc::Rc::new(library.programs()?.bound("expert_reply_reduce",
        &["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "shared", "out", "mode"])?);
    let stream = crate::shared::spark_intake::WarmStream::new(&library)?;
    let bytes = ROWS * HIDDEN * 2;
    let planes = (0..4).map(|_| DeviceAllocation::new(&library, bytes, TEST)).collect::<Result<Vec<_>>>()?;
    let (shared, output) = (DeviceAllocation::new(&library, bytes, TEST)?, DeviceAllocation::new(&library, bytes, TEST)?);
    let mut mode = HostAllocation::new(&library, 64, TEST)?;
    // The dense part that the step adds to the experts' sum: other values in every row and column.
    let dense: Vec<f32> = (0..ROWS * HIDDEN).map(|at| ((at * 37 % 255) as f32 - 127.0) / 64.0).collect();
    library.copy_h2d(shared.buffer, &dense.iter().flat_map(|&v| host::bf16(v).to_le_bytes()).collect::<Vec<_>>())?;
    let mut wrong = Vec::new();
    for world in [2usize, 4] {
        for layer in [26, 53] {
            let read = |name: String| std::fs::read(folder.join(&name)).with_context(|| format!("reading {name}"));
            let want: Vec<f32> = read(format!("{layer}-reference"))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let of = |format: SparkReplyFormat| (0..world).map(|rank| read(format!("{world}-{layer}-{format}-{rank}"))).collect::<Result<Vec<_>>>();
            let plain = host::sum(Bf16, &of(Bf16)?, HIDDEN);
            // What follows compares with the BF16 replies, so a mistake in all three formats shows only here.
            if error(&plain, &want) > LIMIT { wrong.push(format!("{world} Sparks, layer {layer}: the BF16 replies against the reference")); }
            for (format, word, program) in [(Bf16, 0u32, None), (Bf16, 0, Some(&fused)), (Fp8, 1, Some(&fused)), (Nvfp4, 2, Some(&fused))] {
                let replies = of(format)?;
                for (plane, reply) in planes.iter().zip(&replies) { library.copy_h2d(plane.buffer, reply)?; }
                let mut run = |word: u32, rows: usize, dense: bool| -> Result<Vec<u16>> {
                    mode.bytes_mut()[..4].copy_from_slice(&word.to_le_bytes());
                    library.copy_h2d(output.buffer, &vec![0xa5; bytes])?;
                    let mut pointers = [std::ptr::null::<u16>(); MAX_INTAKE_RANKS];
                    for (pointer, plane) in pointers.iter_mut().zip(&planes[..world]) { *pointer = plane.buffer.ptr.cast(); }
                    let reduction = ReplyReduction { planes: pointers, ranks: world as u32, hidden: HIDDEN, capacity: ROWS,
                        fused: program.cloned(), mode: mode.buffer.ptr.cast() };
                    // SAFETY: planes, mode, output and stream live until the stream has drained; none of them overlap.
                    unsafe {
                        reduction.launch(&library, if dense { shared.buffer.ptr.cast() } else { std::ptr::null() },
                            output.buffer.ptr.cast(), rows, stream.raw())?;
                        library.cuda_stream_synchronize(stream.raw())?;
                    }
                    let mut out = vec![0; bytes];
                    library.copy_d2h_quiescent(&mut out, output.buffer)?;
                    ensure!(out[rows * HIDDEN * 2..].iter().all(|&b| b == 0xa5), "{rows} rows write past their output");
                    Ok(out[..rows * HIDDEN * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
                };
                let name = format!("{world} Sparks, layer {layer}, {format}, {}", if program.is_some() { "expert_reply_reduce" } else { "native reducer" });
                let sum = host::sum(format, &replies, HIDDEN);
                let mut differ = 0;
                for rows in [64usize, 1, 2, 7, 15, 16, 17, 31, 33, 48, 63] {
                    for add in [false, true] {
                        let expected = sum[..rows * HIDDEN].iter().zip(&dense).map(|(&v, &d)| host::bf16(if add { v + d } else { v }));
                        differ += run(word, rows, add)?.into_iter().zip(expected).filter(|(got, want)| got != want).count();
                    }
                }
                let widen = |bits: Vec<u16>| bits.into_iter().map(|b| f32::from_bits(u32::from(b) << 16)).collect::<Vec<_>>();
                let got = widen(run(word, ROWS, false)?);
                let (added, limit) = (error(&got, &plain), match format { Fp8 => FP8_REPLY_LIMIT, Nvfp4 => NVFP4_REPLY_LIMIT, _ => LIMIT });
                println!("{name}: {differ} values differ from the host, error {:.5}, added to bf16 {added:.5}, limit {limit}", error(&got, &want));
                if differ > 0 || added.is_nan() || added > limit { wrong.push(name.clone()); }
                if format != Bf16 {
                    // The mode word of the other format: every plane is large enough for it.
                    let other = error(&widen(run(3 - word, ROWS, false)?), &plain);
                    println!("{name} read as the other format: {other:.5}");
                    if other <= limit { wrong.push(format!("{name} as the other format")); }
                }
            }
        }
    }
    ensure!(wrong.is_empty(), "wrong: {}", wrong.join("; "));
    Ok(())
}

#[test]
fn mock_exchange_waits_for_slow_worker_on_submit_and_land_and_cancels_cleanly() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{
        expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    };

    let _ = cuteafd_core::set_expert_geometry(ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let topk = geometry.topk as usize;
    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
    let wire_row = dtype.row_bytes(hidden)?;
    let reply_row = geometry.reply_row_bytes().context("reply_row_bytes")?;
    const CAPACITY: usize = 16;

    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.cuda_stream_destroy(self.1) };
        }
    }
    let _stream_guard = StreamGuard(&library, stream);

    let ids_alloc = DeviceAllocation::new(&library, CAPACITY * topk * 4, crate::shared::memory::TEST)?;
    let weights_alloc = DeviceAllocation::new(&library, CAPACITY * topk * 4, crate::shared::memory::TEST)?;
    let wire_alloc = DeviceAllocation::new(&library, CAPACITY * wire_row, crate::shared::memory::TEST)?;
    let masks_alloc = DeviceAllocation::new(&library, CAPACITY * 4, crate::shared::memory::TEST)?;
    let weights_bytes: Vec<u8> = (0..(CAPACITY * topk)).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    library.copy_h2d(weights_alloc.buffer, &weights_bytes)?;
    let masks_bytes: Vec<u8> = (0..CAPACITY).flat_map(|_| 0x2Au32.to_le_bytes()).collect();
    library.copy_h2d(masks_alloc.buffer, &masks_bytes)?;

    let make_build = |id: u64, layer: u32, rows: usize, kind: ExpertV2SourceKind| -> BuildRequest {
        Box::new(move |routes, wire| {
            let descriptors = (0..rows as u32)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: u64::from(r),
                    source_kind: kind,
                    source_request_id: id,
                    token_position: u64::from(r),
                    route_offset: r * topk as u32,
                    route_count: topk as u32,
                })
                .collect();
            let mut req = ExpertProtocolV2Request::new_bytes(
                id, 1, layer, hidden as u32, dtype, descriptors, routes, wire,
            )?;
            req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            BackboneRequest::validate_owned(&req, rows as u32)?;
            Ok(req)
        })
    };
    let pattern_ids = |seed: usize, rows: usize| -> Vec<u32> {
        (0..rows)
            .flat_map(|r| {
                let base = ((seed * 11 + r) % 60) as u32 * topk as u32;
                (0..topk as u32).map(move |k| base + k)
            })
            .collect()
    };

    // 1. Sequential alternating row widths + mixed unmasked/masked without any manual wait_landed.
    let mut mock = test_support::MockExchange::new_with_masks(
        &library, 0, 2, CAPACITY, reply_row, topk, wire_row, true, false, None,
    )?;
    mock.set_pre_read_delay(Duration::from_millis(2));
    let mut req_id = 1u64;
    for round in 0..20usize {
        for (layer, rows, masked) in [(1u32, 6usize, false), (2, 1, true), (3, 1, false)] {
            let ids = pattern_ids(round * 3 + layer as usize, rows);
            let ids_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..ids_alloc.buffer };
            let weights_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..weights_alloc.buffer };
            let wire_slice = CuteafdDeviceBuffer { bytes: rows * wire_row, ..wire_alloc.buffer };
            let masks_slice = CuteafdDeviceBuffer { bytes: rows * 4, ..masks_alloc.buffer };
            library.copy_h2d(ids_slice, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            let build = make_build(req_id, layer, rows, ExpertV2SourceKind::Decode);
            req_id += 1;
            let ticket = if masked {
                let layout = RouteStaging::with_masks(rows, topk, wire_row)?;
                // SAFETY: live test buffers outlive `land` below.
                unsafe {
                    mock.waves.send_masked(
                        rows, rows * reply_row, layout, [ids_slice, weights_slice, wire_slice],
                        masks_slice, stream, single_reply_eligible(rows, ExpertV2SourceKind::Decode), build,
                    )?
                }
            } else {
                let layout = RouteStaging::new(rows, topk, wire_row)?;
                // SAFETY: live test buffers outlive `land` below.
                unsafe {
                    mock.waves.send(
                        rows, rows * reply_row, layout, [ids_slice, weights_slice, wire_slice],
                        stream, single_reply_eligible(rows, ExpertV2SourceKind::Decode), build,
                    )?
                }
            };
            let slot = ticket.slot();
            mock.waves.land(ticket, stream)?;
            mock.waves.consumed(slot, stream)?;
            healthy()?;
            let captured = mock.take_captured();
            assert_eq!(captured.len(), 1, "round {round} layer {layer}: land must wait for worker");
            assert_eq!(captured[0].header.layer_id, layer);
            assert_eq!(captured[0].header.row_count, rows as u32);
            let got_ids: Vec<u32> = captured[0].routes.iter().map(|r| r.expert_id).collect();
            assert_eq!(got_ids, ids, "round {round} layer {layer}: routes corrupted");
            assert_eq!(captured[0].route_masks.as_deref(), masked.then_some(&vec![0x2Au32; rows][..]));
        }
    }

    // 2. Pipelined 2-in-flight waves (slots = 2) with delayed worker: wave 0 & wave 1 are
    //    both queued before either lands, then wave 2 reuses slot 0 with a narrower width.
    let mut pipelined = test_support::MockExchange::new_with_masks(
        &library, 0, 2, CAPACITY, reply_row, topk, wire_row, true, false, None,
    )?;
    pipelined.set_pre_read_delay(Duration::from_millis(4));
    let send_one = |ex: &mut test_support::MockExchange<'_>, id: u64, layer: u32, rows: usize| -> Result<(WaveTicket, Vec<u32>)> {
        let ids = pattern_ids(id as usize, rows);
        let ids_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..ids_alloc.buffer };
        let weights_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..weights_alloc.buffer };
        let wire_slice = CuteafdDeviceBuffer { bytes: rows * wire_row, ..wire_alloc.buffer };
        library.copy_h2d(ids_slice, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let layout = RouteStaging::new(rows, topk, wire_row)?;
        let ticket = unsafe {
            ex.waves.send(
                rows, rows * reply_row, layout, [ids_slice, weights_slice, wire_slice],
                stream, single_reply_eligible(rows, ExpertV2SourceKind::Prefill),
                make_build(id, layer, rows, ExpertV2SourceKind::Prefill),
            )?
        };
        Ok((ticket, ids))
    };
    let (t0, ids0) = send_one(&mut pipelined, 200, 10, 6)?;
    let (t1, ids1) = send_one(&mut pipelined, 201, 11, 4)?;
    let s0 = t0.slot();
    pipelined.waves.land(t0, stream)?;
    pipelined.waves.consumed(s0, stream)?;
    let (t2, ids2) = send_one(&mut pipelined, 202, 12, 1)?;
    let (s1, s2) = (t1.slot(), t2.slot());
    pipelined.waves.land(t1, stream)?;
    pipelined.waves.consumed(s1, stream)?;
    pipelined.waves.land(t2, stream)?;
    pipelined.waves.consumed(s2, stream)?;
    healthy()?;
    let cap = pipelined.take_captured();
    assert_eq!(cap.len(), 3);
    for (got, (layer, rows, want)) in cap.iter().zip([(10, 6, ids0), (11, 4, ids1), (12, 1, ids2)]) {
        assert_eq!((got.header.layer_id, got.header.row_count), (layer, rows));
        let got_ids: Vec<u32> = got.routes.iter().map(|r| r.expert_id).collect();
        assert_eq!(got_ids, want);
    }

    // 3. Cancel (`release_waits`) followed by `land` or early drop while a delayed wave is in
    //    flight must wake cleanly without deadlock or poisoning process health.
    let mut cancelled = test_support::MockExchange::new_with_masks(
        &library, 0, 2, CAPACITY, reply_row, topk, wire_row, true, false, None,
    )?;
    cancelled.set_pre_read_delay(Duration::from_millis(15));
    let (ct0, _) = send_one(&mut cancelled, 300, 20, 4)?;
    let (ct1, _) = send_one(&mut cancelled, 301, 21, 2)?;
    cancelled.waves.release_waits();
    cancelled.waves.land(ct0, stream)?;
    drop(ct1);
    drop(cancelled);
    healthy()?;
    Ok(())
}

#[test]
fn mock_exchange_submit_waits_for_unlanded_slot_reuse_and_land_error_preserves_ticket() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{
        expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    };

    let _ = cuteafd_core::set_expert_geometry(ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let topk = geometry.topk as usize;
    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
    let wire_row = dtype.row_bytes(hidden)?;
    let reply_row = geometry.reply_row_bytes().context("reply_row_bytes")?;
    const CAPACITY: usize = 16;

    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.cuda_stream_destroy(self.1) };
        }
    }
    let _stream_guard = StreamGuard(&library, stream);

    let ids_alloc = DeviceAllocation::new(&library, CAPACITY * topk * 4, crate::shared::memory::TEST)?;
    let weights_alloc = DeviceAllocation::new(&library, CAPACITY * topk * 4, crate::shared::memory::TEST)?;
    let wire_alloc = DeviceAllocation::new(&library, CAPACITY * wire_row, crate::shared::memory::TEST)?;
    let weights_bytes: Vec<u8> = (0..(CAPACITY * topk)).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    library.copy_h2d(weights_alloc.buffer, &weights_bytes)?;

    let make_build = |id: u64, layer: u32, rows: usize| -> BuildRequest {
        Box::new(move |routes, wire| {
            let descriptors = (0..rows as u32)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: u64::from(r),
                    source_kind: ExpertV2SourceKind::Prefill,
                    source_request_id: id,
                    token_position: u64::from(r),
                    route_offset: r * topk as u32,
                    route_count: topk as u32,
                })
                .collect();
            let mut req = ExpertProtocolV2Request::new_bytes(
                id, 1, layer, hidden as u32, dtype, descriptors, routes, wire,
            )?;
            req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            BackboneRequest::validate_owned(&req, rows as u32)?;
            Ok(req)
        })
    };
    let pattern_ids = |seed: usize, rows: usize| -> Vec<u32> {
        (0..rows)
            .flat_map(|r| {
                let base = ((seed * 11 + r) % 60) as u32 * topk as u32;
                (0..topk as u32).map(move |k| base + k)
            })
            .collect()
    };
    let send_one = |ex: &mut test_support::MockExchange<'_>, id: u64, layer: u32, rows: usize| -> Result<(WaveTicket, Vec<u32>)> {
        let ids = pattern_ids(id as usize, rows);
        let ids_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..ids_alloc.buffer };
        let weights_slice = CuteafdDeviceBuffer { bytes: rows * topk * 4, ..weights_alloc.buffer };
        let wire_slice = CuteafdDeviceBuffer { bytes: rows * wire_row, ..wire_alloc.buffer };
        library.copy_h2d(ids_slice, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let layout = RouteStaging::new(rows, topk, wire_row)?;
        let ticket = unsafe {
            ex.waves.send(
                rows, rows * reply_row, layout, [ids_slice, weights_slice, wire_slice],
                stream, single_reply_eligible(rows, ExpertV2SourceKind::Prefill),
                make_build(id, layer, rows),
            )?
        };
        Ok((ticket, ids))
    };

    // 1. Direct regression for `Waves::submit`'s staging-reuse wait:
    //    bypass `land` so slot 0 is re-entered while wave 1 is still unlanded inside the delayed
    //    mock worker (`staging_reuse(2, 1) == 1`). Without `submit`'s own wait, `sm_copy_regions`
    //    immediately overwrites slot 0 with wave 2's narrower f32 weights before wave 1 is read.
    let mut reuse = test_support::MockExchange::new_with_masks(
        &library, 0, 1, CAPACITY, reply_row, topk, wire_row, true, false, None,
    )?;
    reuse.set_pre_read_delay(Duration::from_millis(80));
    let (t0, ids0) = send_one(&mut reuse, 400, 10, 6)?;
    assert!(!reuse.waves.landed(&t0), "wave 1 must still be unlanded during pre-read delay");
    assert_eq!(reuse.waves.outstanding.pop_front(), Some((t0.sequence, 0, 0)));
    assert_eq!(staging_reuse(reuse.waves.sequence.wrapping_add(1), reuse.waves.waves()), t0.sequence);

    let (t1, ids1) = send_one(&mut reuse, 401, 11, 1)?;
    assert!(
        reuse.waves.landed(&t0),
        "Waves::submit must wait for the slot's previous wave to land before reusing staging"
    );
    let s1 = t1.slot();
    reuse.waves.land(t1, stream)?;
    reuse.waves.consumed(s1, stream)?;
    healthy()?;
    let cap = reuse.take_captured();
    assert_eq!(cap.len(), 2);
    for (got, (layer, rows, want)) in cap.iter().zip([(10, 6, ids0), (11, 1, ids1)]) {
        assert_eq!((got.header.layer_id, got.header.row_count), (layer, rows));
        let got_ids: Vec<u32> = got.routes.iter().map(|r| r.expert_id).collect();
        assert_eq!(got_ids, want);
    }

    // 2. A failed mock wait in `Waves::land` must leave `outstanding`, `unread`, and `sent_from`
    //    untouched so a subsequent retry succeeds once `Counter::Landed` advances.
    let mut retry = test_support::MockExchange::new_with_masks(
        &library, 0, 1, CAPACITY, reply_row, topk, wire_row, true, false, None,
    )?;
    let (rt0, _) = send_one(&mut retry, 500, 30, 2)?;
    retry.wait_landed(&rt0)?;
    let retry_ticket = WaveTicket {
        sequence: rt0.sequence,
        slot: rt0.slot,
        rows: rt0.rows,
        payload_bytes: rt0.payload_bytes,
        timed: rt0.timed,
    };
    let out_flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
    retry.waves.sent_from.push((rt0.sequence, Arc::clone(&out_flag)));
    drop(retry.waves.jobs.take());
    let _ = retry.waves.worker.take().unwrap().join().unwrap();
    let dead = std::thread::spawn(|| (Box::new(()) as Box<dyn std::any::Any + Send>, Ok(())));
    while !dead.is_finished() {
        std::thread::yield_now();
    }
    retry.waves.worker = Some(dead);
    retry.waves.words.store(Counter::Landed, 0);

    let err = retry.waves.land(rt0, stream).expect_err("exited worker must fail land wait");
    assert!(err.to_string().contains("exited before landing wave"), "unexpected error: {err:#}");
    assert_eq!(
        retry.waves.outstanding.front(),
        Some(&(retry_ticket.sequence, retry_ticket.slot, 0)),
        "failed mock wait must keep the ticket at the front of outstanding"
    );
    assert!(!retry.waves.unread[retry_ticket.slot], "failed mock wait must not mark slot unread");
    assert!(out_flag.load(Ordering::Relaxed), "failed mock wait must not clear sent_from flag");
    assert_eq!(retry.waves.sent_from.len(), 1);

    retry.waves.words.store(Counter::Landed, retry_ticket.sequence);
    let slot = retry_ticket.slot();
    retry.waves.land(retry_ticket, stream)?;
    assert!(retry.waves.outstanding.is_empty());
    assert!(retry.waves.unread[slot]);
    assert!(!out_flag.load(Ordering::Relaxed));
    assert!(retry.waves.sent_from.is_empty());
    retry.waves.consumed(slot, stream)?;
    healthy()?;
    Ok(())
}

/// Regression test for `#1789`: under `queued_experts`, `Waves::submit` queues `sm_copy_regions`
/// followed by `cuda_stream_write_value32(Staged(slot), seq)`. The worker must NOT observe
/// `Staged(slot)` or read poisoned staging bytes before `advance_queued_experts` executes the
/// queued copies, and `MockExchange::close_worker` must stop the worker while keeping staging
/// and control words live until `cuda_stream_synchronize` flushes any still-queued stream ops.
#[test]
fn mock_exchange_queued_staging_fences_staged_counter_and_retains_buffers_across_close_worker() -> Result<()> {
    use crate::shared::memory::DeviceAllocation;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{
        expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    };

    let _ = cuteafd_core::set_expert_geometry(ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let topk = geometry.topk as usize;
    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
    let wire_row = dtype.row_bytes(hidden)?;
    let reply_row = geometry.reply_row_bytes().context("reply_row_bytes")?;
    const ROWS: usize = 4;

    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.peer_ordering_model(&library)?;
    fixture.queued_experts(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let stream = library.cuda_stream_create()?;
    struct StreamGuard<'a>(&'a NativeLibrary, *mut c_void);
    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            let _ = unsafe { self.0.cuda_stream_destroy(self.1) };
        }
    }
    let _stream_guard = StreamGuard(&library, stream);

    let ids_alloc = DeviceAllocation::new(&library, ROWS * topk * 4, crate::shared::memory::TEST)?;
    let weights_alloc = DeviceAllocation::new(&library, ROWS * topk * 4, crate::shared::memory::TEST)?;
    let wire_alloc = DeviceAllocation::new(&library, ROWS * wire_row, crate::shared::memory::TEST)?;
    let masks_alloc = DeviceAllocation::new(&library, ROWS * 4, crate::shared::memory::TEST)?;
    let valid_ids: Vec<u32> = (0..ROWS)
        .flat_map(|r| (0..topk as u32).map(move |k| (r * topk) as u32 + k))
        .collect();
    library.copy_h2d(ids_alloc.buffer, &valid_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    library.copy_h2d(weights_alloc.buffer, &(0..ROWS * topk).flat_map(|_| (1.0f32 / 6.0).to_le_bytes()).collect::<Vec<_>>())?;
    library.copy_h2d(wire_alloc.buffer, &vec![0u8; ROWS * wire_row])?;
    library.copy_h2d(masks_alloc.buffer, &[0x2Au32; ROWS].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;

    let make_build = |id: u64, layer: u32| -> BuildRequest {
        Box::new(move |routes, wire| {
            let descriptors = (0..ROWS as u32)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: u64::from(r),
                    source_kind: ExpertV2SourceKind::Decode,
                    source_request_id: id,
                    token_position: u64::from(r),
                    route_offset: r * topk as u32,
                    route_count: topk as u32,
                })
                .collect();
            let mut req = ExpertProtocolV2Request::new_bytes(
                id, 1, layer, hidden as u32, dtype, descriptors, routes, wire,
            )?;
            req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            BackboneRequest::validate_owned(&req, ROWS as u32)?;
            Ok(req)
        })
    };

    // 1. Poison staging with 0xFF (expert_id = u32::MAX >= 384 -> guaranteed "invalid native expert route"
    //    if worker reads ahead of queued sm_copy_regions), pause 15ms before advancing, then land.
    let mut mock = test_support::MockExchange::new_with_masks(
        &library, 0, 2, ROWS, reply_row, topk, wire_row, true, false, None,
    )?;
    mock.fill_staging(0xFF);
    let layout = RouteStaging::with_masks(ROWS, topk, wire_row)?;
    let ticket = unsafe {
        mock.waves.send_masked(
            ROWS, ROWS * reply_row, layout,
            [ids_alloc.buffer, weights_alloc.buffer, wire_alloc.buffer],
            masks_alloc.buffer, stream,
            single_reply_eligible(ROWS, ExpertV2SourceKind::Decode),
            make_build(1, 1),
        )?
    };
    // Give the worker thread plenty of time to race if `write_value32` had bypassed `queued_ops`.
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(
        mock.waves.words().load(Counter::Staged(ticket.slot())),
        0,
        "Staged(slot) must stay 0 until queued sm_copy_regions + write_value32 advance"
    );
    assert!(!mock.waves.landed(&ticket), "worker must not land a wave whose staging has not executed");
    assert!(mock.take_captured().is_empty(), "worker must not read poisoned staging before copies run");
    healthy()?;

    fixture.advance_queued_experts(&library, 65536)?;
    let slot = ticket.slot();
    mock.waves.land(ticket, stream)?;
    mock.waves.consumed(slot, stream)?;
    fixture.advance_queued_experts(&library, 65536)?;
    healthy()?;
    let cap = mock.take_captured();
    assert_eq!(cap.len(), 1);
    assert_eq!(cap[0].routes.iter().map(|r| r.expert_id).collect::<Vec<_>>(), valid_ids);
    assert_eq!(cap[0].route_masks.as_deref(), Some(&[0x2Au32; ROWS][..]));

    // 2. Cancel with an unadvanced wave still in `queued_ops`: `close_worker` stops the worker
    //    without freeing staging/control words, so `cuda_stream_synchronize` flushes queued ops
    //    into live buffers before `mock` drops.
    let ticket2 = unsafe {
        mock.waves.send_masked(
            ROWS, ROWS * reply_row, layout,
            [ids_alloc.buffer, weights_alloc.buffer, wire_alloc.buffer],
            masks_alloc.buffer, stream,
            single_reply_eligible(ROWS, ExpertV2SourceKind::Decode),
            make_build(2, 2),
        )?
    };
    let slot2 = ticket2.slot();
    drop(ticket2);
    mock.close_worker();
    // SAFETY: `mock` keeps staging arenas and control words live until dropped after drain.
    unsafe { library.cuda_stream_synchronize(stream)? };
    assert_eq!(mock.waves.words().load(Counter::Staged(slot2)), 2);
    drop(mock);
    healthy()?;
    Ok(())
}

#[path = "spark_waves_finish_tests.rs"]
mod finish_times;
