//! Expert pull (#1518), the Spark worker's side: fills the staging ring the coordinator's
//! cards read from, with CUDA copies out of the resident experts.
//!
//! The ring is the `remote-arena/expert-export` arena, which the coordinator's attach makes
//! the arena host allocate. Without that attach this costs one atomic load per loop pass.
//! The arena is page-locked for CUDA here (`cudaHostRegister`); that is given up only after
//! the host destroyed the arena's QP set and this stream has drained, and only then does
//! the host unmap it.
use crate::shared::experts::pull_check::{self as check, Build};
use crate::shared::experts::pull_ring::{self as ring, Catalog, Copier, Producer};
use anyhow::{ensure, Context, Result};
use cuteafd_core::remote_arena::RemoteArenaOwner;
use cuteafd_ffi::push_ring::RegisteredHostMapping;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::remote_arena::{NativeRemoteArenaResponderDriver, SparkRemoteArenaHost};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Release};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Without a request for this long the worker copies ahead for orders on its own.
const IDLE_AFTER: Duration = Duration::from_millis(2);
/// An order open for this long without a break is logged once.
const HELD_LOG: Duration = Duration::from_millis(100);
/// A full ring the card has not read from for this long no longer keeps the worker from
/// parking: only the card can make progress then, and the worker looks again at every wake
/// (100 ms at most). Not measured.
const CARD_WAIT: Duration = Duration::from_millis(100);
/// Bytes of the first expert copied into the ring and into ordinary memory when the ring
/// is opened, to see that CUDA writes the registered mapping.
const CHECK: usize = 4096;

/// One resident layer: its id, its experts, and its planes with one expert's bytes in each.
#[derive(Clone, Copy)]
pub(super) struct Layer { pub id: u32, pub experts: usize, pub planes: [(CuteafdDeviceBuffer, usize); 4] }
impl Layer {
    fn strides(&self) -> [usize; 4] { self.planes.map(|plane| plane.1) }
}

/// The parts of `bytes` from `from` on, of an expert whose planes hold `strides` bytes each:
/// (plane, offset in the expert's part of the plane, bytes).
fn segments(strides: [usize; 4], from: usize, bytes: usize) -> Result<Vec<(usize, usize, usize)>> {
    ensure!(from + bytes <= strides.iter().sum::<usize>(), "a piece past the expert's end");
    let (mut parts, mut start, mut at, mut left) = (Vec::with_capacity(4), 0, from, bytes);
    for (plane, &stride) in strides.iter().enumerate() {
        if left > 0 && at < start + stride {
            let take = left.min(start + stride - at);
            parts.push((plane, at - start, take));
            (at, left) = (at + take, left - take);
        }
        start += stride;
    }
    Ok(parts)
}

struct CudaCopier<'a> { library: &'a NativeLibrary, base: *mut u8, layers: Vec<Layer>, stream: *mut c_void, event: *mut c_void }
impl CudaCopier<'_> {
    /// Queues a copy of `bytes` from `at` of a plane to `target`.
    ///
    /// # Safety
    /// `target..target + bytes` is page-locked memory that outlives the stream's work.
    unsafe fn queue(&self, plane: CuteafdDeviceBuffer, at: usize, target: *mut u8, bytes: usize) -> Result<()> {
        ensure!(at + bytes <= plane.bytes, "a copy past a plane's end");
        // SAFETY: in the plane (checked); the caller's contract for the target.
        unsafe {
            let source = CuteafdDeviceBuffer { ptr: plane.ptr.cast::<u8>().add(at).cast(), bytes, ..plane };
            self.library.copy_d2h_async(std::slice::from_raw_parts_mut(target, bytes), source, self.stream)
        }
    }
}
impl Copier for CudaCopier<'_> {
    fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
        let layer = self.layers.iter().find(|candidate| candidate.id == layer).context("an order for a layer this Spark does not hold")?;
        ensure!((expert as usize) < layer.experts && to + bytes <= ring::RING, "an order outside the layer or the ring");
        let mut done = 0;
        for (plane, at, part) in segments(layer.strides(), from, bytes)? {
            let (buffer, stride) = layer.planes[plane];
            // SAFETY: the ring stays registered and mapped until this stream has drained.
            unsafe { self.queue(buffer, expert as usize * stride + at, self.base.add(to + done), part)? };
            done += part;
        }
        Ok(())
    }
    // SAFETY: stream and event are live until `Ring::close`.
    fn mark(&mut self) -> Result<()> { unsafe { self.library.cuda_event_record(self.event, self.stream) } }
    // SAFETY: the event is live.
    fn done(&mut self) -> Result<bool> { unsafe { self.library.cuda_event_query(self.event) } }
}

/// Gives a ring up in order: drain the copies, give up the CUDA registration, let the host
/// unmap. A step runs only if every step before it succeeded; `false` if one failed, and
/// then what the later steps would have given up stays for the process.
fn give_up(drain: impl FnOnce() -> Result<()>, unregister: impl FnOnce() -> Result<()>, unmap: impl FnOnce()) -> bool {
    let result = drain().context("draining the copy stream").and_then(|()| unregister().context("cudaHostUnregister"));
    match result {
        Ok(()) => { unmap(); true }
        Err(error) => {
            tracing::error!(error = %format!("{error:#}"), "expert pull: the ring stays registered and mapped on this Spark");
            false
        }
    }
}

/// What closing does. A ring is given up. Without one the host may unmap what it retired,
/// unless a ring's teardown failed before (`stuck`): CUDA may still use such a mapping, so
/// from then on nothing is unpinned.
fn close_ring<R>(ring: Option<R>, stuck: &mut bool, give_up: impl FnOnce(R) -> bool, unpin: impl FnOnce()) {
    match ring {
        Some(ring) => *stuck |= !give_up(ring),
        None if !*stuck => unpin(),
        None => {}
    }
}

/// The checksum table's state: not asked for, in the making, published.
enum Sums { No, Building(Build), Done }

struct Ring<'a> { producer: Producer<CudaCopier<'a>>, registration: RegisteredHostMapping<'a>, base: *mut u8, table: Sums }
impl Ring<'_> {
    /// Drains the stream, gives the CUDA registration up and lets the host unmap.
    fn close(self, host: &Host) -> bool {
        let (copier, registration) = (self.producer.copier, self.registration);
        // SAFETY: the stream is live; after the synchronize nothing of it runs any more, and
        // only then are the event, the stream and the registration given up. `give_up` lets
        // the host unmap only after both succeeded, and this worker has one ring at a time.
        give_up(|| unsafe {
            copier.library.cuda_stream_synchronize(copier.stream)?;
            copier.library.cuda_event_destroy(copier.event)?;
            copier.library.cuda_stream_destroy(copier.stream)
        }, || unsafe { registration.unregister() }, || unsafe { host.unpin_expert_export() })
    }
}

type Host = SparkRemoteArenaHost<NativeRemoteArenaResponderDriver>;
pub(super) struct Export<'a> { library: &'a NativeLibrary, host: Arc<Host>, rank: u8, layers: Vec<Layer>, seen: u64, ring: Option<Ring<'a>>,
    /// Since when the ring has had an order or a copy open without a break, and whether that was logged.
    held: Option<(Instant, bool)>,
    /// Since when the ring has been full with nothing for this side to do.
    full: Option<Instant>,
    /// A ring's teardown failed: its registration and mapping stay for the process, and this
    /// Spark neither exports again nor unpins anything.
    stuck: bool }
impl<'a> Export<'a> {
    pub(super) fn new(library: &'a NativeLibrary, host: Arc<Host>, rank: u8, layers: Vec<Layer>) -> Self {
        Self { library, host, rank, layers, seen: 0, ring: None, held: None, full: None, stuck: false }
    }

    /// Whether an order or a copy is open that this side can take further, or the hardware
    /// test's table is in the making: the worker then keeps stepping instead of parking.
    pub(super) fn busy(&self) -> bool {
        let Some(ring) = &self.ring else { return false };
        matches!(ring.table, Sums::Building(_)) || (ring.producer.busy() && !self.full.is_some_and(|since| since.elapsed() >= CARD_WAIT))
    }

    /// One pass of the worker's loop: publishes copies that completed, and queues new ones
    /// if a decode or verify reply just went out with nothing held (`replied`) or the worker
    /// has been idle for a while.
    pub(super) fn step(&mut self, replied: bool, staged: bool, last_activity: Instant) {
        let generation = self.host.expert_export_generation();
        if generation != self.seen {
            self.seen = generation;
            self.close();
            if !self.stuck {
                self.ring = self.open().unwrap_or_else(|error| {
                    tracing::error!(error = %format!("{error:#}"), "expert pull: this Spark does not export experts");
                    None
                });
            }
        }
        let Some(ring) = &mut self.ring else { return };
        let ahead = replied || (!staged && last_activity.elapsed() >= IDLE_AFTER);
        let mut result = ring.producer.step(if ahead { ring::BATCH } else { 0 });
        if !ring.producer.waits_for_card() { self.full = None; } else if self.full.is_none() { self.full = Some(Instant::now()); }
        if !ring.producer.busy() { self.held = None; } else {
            let held = self.held.get_or_insert_with(|| (Instant::now(), false));
            if !held.1 && held.0.elapsed() >= HELD_LOG {
                held.1 = true;
                let [taken, begun, ready, finished, submitted, acknowledged] = ring.producer.progress();
                tracing::warn!(rank = self.rank, replied, staged, idle_ms = last_activity.elapsed().as_millis() as u64, taken, begun, ready, finished, submitted,
                    acknowledged, "expert pull: an order has been open for 100 ms");
            }
        }
        // The hardware test's table: an expert per pass, and only on passes that may copy ahead,
        // so building it never holds a staged decode up for more than one expert's copy.
        if result.is_ok() && ahead && !matches!(ring.table, Sums::Done) && ring.producer.check_wanted() {
            if matches!(ring.table, Sums::No) {
                ring.table = Sums::Building(Build::new(self.rank, self.layers.iter().map(|layer| (layer.id, layer.experts, layer.strides())).collect(), check::COVERED));
            }
            let Sums::Building(build) = &mut ring.table else { unreachable!("set above") };
            let (stream, base) = (ring.producer.copier.stream, ring.base);
            let done = Self::sum(self.library, &self.layers, build, stream).and_then(|done| {
                if !done { return Ok(false); }
                let sums = build.table().words();
                ensure!(sums.len() <= check::CAPACITY, "a checksum table of {} words", sums.len());
                // SAFETY: in the arena behind the catalog, word aligned; the card reads it
                // only after the length is stored.
                unsafe {
                    for (index, word) in sums.iter().enumerate() { base.add(check::TABLE + index * 8).cast::<u64>().write(word.to_le()); }
                    (*base.add(ring::STATUS + check::TABLE_WORDS * 8).cast::<AtomicU64>()).store(sums.len() as u64, Release);
                }
                tracing::info!(experts = build.table().covered().count(), "expert pull: checksum table built for the hardware test");
                Ok(true)
            });
            match done {
                Ok(true) => ring.table = Sums::Done,
                Ok(false) => {}
                Err(error) => result = Err(error),
            }
        }
        if let Err(error) = result {
            tracing::error!(error = %format!("{error:#}"), "expert pull: the ring's copies failed, this Spark exports no more");
            self.close();
        }
    }

    /// The next expert of the hardware test's checksum table, from plain copies into ordinary
    /// memory that are complete before they are read. `true` once the table is complete.
    fn sum(library: &NativeLibrary, layers: &[Layer], build: &mut Build, stream: *mut c_void) -> Result<bool> {
        build.step(|layer, expert, plane| {
            let layer = layers.iter().find(|candidate| candidate.id == layer).context("a layer outside the layout")?;
            let (buffer, stride) = layer.planes[plane];
            ensure!((expert as usize + 1) * stride <= buffer.bytes, "an expert past its plane's end");
            let mut bytes = vec![0u8; stride];
            if stride == 0 { return Ok(bytes); }
            // SAFETY: in the plane (checked); `bytes` outlives the synchronize.
            unsafe {
                let source = CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().add(expert as usize * stride).cast(), bytes: stride, ..buffer };
                library.copy_d2h_async(&mut bytes, source, stream)?;
                library.cuda_stream_synchronize(stream)?;
            }
            Ok(bytes)
        })
    }

    fn close(&mut self) {
        self.full = None;
        // SAFETY: without a ring nothing of ours touches a released arena, and `close_ring`
        // never unpins after a teardown that failed.
        close_ring(self.ring.take(), &mut self.stuck, |ring| ring.close(&self.host), || unsafe { self.host.unpin_expert_export() });
    }

    /// Takes the committed arena over. `None` if none is committed; an error names why this
    /// Spark cannot export, and the coordinator's attach then times out on its side.
    fn open(&mut self) -> Result<Option<Ring<'a>>> {
        let Some((base, bytes)) = self.host.pin_expert_export() else { return Ok(None) };
        // An error from here on leaves the pin set and no ring. That keeps nothing for good: the
        // arena's release changes the generation, and the next pass's `close` unpins.
        ensure!(bytes == ring::ARENA && base % 4096 == 0, "the expert-export arena is {bytes} B, the ring needs {}", ring::ARENA);
        let first = self.layers.first().context("the resident experts are not four flat planes per layer (only the full format is exported)")?;
        let catalog = Catalog::new(self.layers.iter().map(|layer| (layer.id, vec![layer.strides().iter().sum::<usize>() as u32; layer.experts])));
        let base = base as *mut u8;
        // SAFETY: the host keeps the pinned arena mapped until `unpin_expert_export`, which
        // `close` calls only after the registration is gone.
        let registration = unsafe { RegisteredHostMapping::register(self.library, base.cast(), bytes, RemoteArenaOwner::ExpertExport.tag()) }
            .context("cudaHostRegister refused the expert-export arena")?;
        let mut streams = (std::ptr::null_mut(), std::ptr::null_mut());
        let opened = (|| -> Result<Producer<CudaCopier<'a>>> {
            streams.0 = self.library.cuda_stream_create_named("expert-export")?;
            streams.1 = self.library.cuda_event_create_ordering()?;
            let copier = CudaCopier { library: self.library, base, layers: self.layers.clone(), stream: streams.0, event: streams.1 };
            // The same bytes into the registered ring and into ordinary memory must agree.
            let check = CHECK.min(first.planes[0].1);
            let mut plain = vec![0u8; check];
            // SAFETY: both targets outlive the synchronize; the ring's slots are unnumbered.
            let registered = unsafe {
                copier.queue(first.planes[0].0, 0, base, check)?;
                self.library.copy_d2h_async(&mut plain, CuteafdDeviceBuffer { bytes: check, ..first.planes[0].0 }, copier.stream)?;
                self.library.cuda_stream_synchronize(copier.stream)?;
                std::slice::from_raw_parts_mut(base, check)
            };
            ensure!(registered == &plain[..], "a CUDA copy into the cudaHostRegister'ed expert-export arena did not arrive as it does in ordinary memory");
            registered.fill(0);
            // SAFETY: page-aligned, `ARENA` bytes, mapped while this lives; only the producer
            // writes the status page, the catalog and the slots in this process.
            unsafe { Producer::new(base, copier, catalog) }
        })();
        match opened {
            Ok(producer) => {
                tracing::info!(layers = self.layers.len(), bytes, "expert pull: this Spark exports its experts");
                Ok(Some(Ring { producer, registration, base, table: Sums::No }))
            }
            Err(error) => {
                // SAFETY: created above or null; the synchronize ends what was queued before the
                // registration goes. If that fails, everything stays for the process.
                self.stuck |= !give_up(|| unsafe {
                    if !streams.0.is_null() { self.library.cuda_stream_synchronize(streams.0)?; }
                    if !streams.1.is_null() { self.library.cuda_event_destroy(streams.1)?; }
                    if !streams.0.is_null() { self.library.cuda_stream_destroy(streams.0)?; }
                    Ok(())
                }, || unsafe { registration.unregister() }, || unsafe { self.host.unpin_expert_export() });
                Err(error)
            }
        }
    }
}
impl Drop for Export<'_> {
    fn drop(&mut self) { self.close(); }
}

#[cfg(test)]
mod tests {
    use super::{close_ring, give_up, segments};
    use std::cell::RefCell;

    #[test]
    fn the_cuda_pin_and_the_mapping_outlive_a_drain_that_failed() {
        let ran = RefCell::new(Vec::new());
        let step = |name: &'static str, ok: bool| {
            let ran = &ran;
            move || { ran.borrow_mut().push(name); if ok { Ok(()) } else { anyhow::bail!("{name} failed") } }
        };
        assert!(give_up(step("drain", true), step("unregister", true), || ran.borrow_mut().push("unmap")));
        assert_eq!(ran.take(), ["drain", "unregister", "unmap"]);
        // The copies are not proven ended: the page lock and the mapping stay.
        assert!(!give_up(step("drain", false), step("unregister", true), || ran.borrow_mut().push("unmap")));
        assert_eq!(ran.take(), ["drain"]);
        // The page lock could not be given up: the mapping stays.
        assert!(!give_up(step("drain", true), step("unregister", false), || ran.borrow_mut().push("unmap")));
        assert_eq!(ran.take(), ["drain", "unregister"]);
    }

    #[test]
    fn after_a_teardown_that_failed_nothing_is_unpinned_any_more() {
        let unpinned = RefCell::new(0);
        let unpin = || *unpinned.borrow_mut() += 1;
        let mut stuck = false;
        // A generation change without a ring lets the host unmap what it retired.
        close_ring(None::<()>, &mut stuck, |()| true, unpin);
        assert_eq!((stuck, unpinned.take()), (false, 1));
        // A ring's teardown fails (its own unmap did not run): CUDA may still use the mapping.
        close_ring(Some(()), &mut stuck, |()| false, unpin);
        assert_eq!((stuck, unpinned.take()), (true, 0));
        // The next generation change, and the drop, must not let the host unmap it.
        close_ring(None::<()>, &mut stuck, |()| true, unpin);
        close_ring(None::<()>, &mut stuck, |()| true, unpin);
        assert_eq!((stuck, unpinned.take()), (true, 0));
    }

    #[test]
    fn a_piece_is_cut_at_the_planes_of_its_expert() {
        let strides = [100, 8, 300, 16];
        assert_eq!(segments(strides, 0, 424).unwrap(), [(0, 0, 100), (1, 0, 8), (2, 0, 300), (3, 0, 16)]);
        assert_eq!(segments(strides, 50, 60).unwrap(), [(0, 50, 50), (1, 0, 8), (2, 0, 2)]);
        assert_eq!(segments(strides, 108, 300).unwrap(), [(2, 0, 300)]);
        assert_eq!(segments(strides, 420, 4).unwrap(), [(3, 12, 4)]);
        assert_eq!(segments(strides, 424, 0).unwrap(), []);
        assert!(segments(strides, 420, 5).is_err());
        assert_eq!(segments([0, 8, 0, 4], 2, 9).unwrap(), [(1, 2, 6), (3, 0, 3)]);
    }
}
