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

/// Layout of one resident Spark layer exported through the `#1518` ring.
#[derive(Clone)]
pub(crate) enum ExportLayout {
    /// Four uniform flat planes across `experts` experts (native full format).
    Flat {
        experts: usize,
        planes: [(CuteafdDeviceBuffer, usize); 4],
    },
    /// Per-expert ordered device extents `(buffer, offset, bytes)` (FITQ 2.0 `Slots` format,
    /// where different experts may hold different quantization codes and byte sizes).
    PerExpert {
        experts: Vec<Vec<(CuteafdDeviceBuffer, usize, usize)>>,
    },
}

/// One resident layer: its id and how its resident experts map to device memory.
#[derive(Clone)]
pub(crate) struct Layer {
    pub id: u32,
    pub layout: ExportLayout,
    compact: bool,
}

impl Layer {
    pub(crate) fn flat(id: u32, experts: usize, planes: [(CuteafdDeviceBuffer, usize); 4]) -> Self {
        Self {
            id,
            layout: ExportLayout::Flat { experts, planes },
            compact: false,
        }
    }

    pub(crate) fn per_expert(
        id: u32,
        experts: Vec<Vec<(CuteafdDeviceBuffer, usize, usize)>>,
        compact: bool,
    ) -> Self {
        Self {
            id,
            layout: ExportLayout::PerExpert { experts },
            compact,
        }
    }

    fn flat_strides(&self) -> Option<(usize, [usize; 4])> {
        match &self.layout {
            ExportLayout::Flat { experts, planes } => Some((*experts, planes.map(|p| p.1))),
            ExportLayout::PerExpert { .. } => None,
        }
    }

    fn catalog_sizes(&self) -> Vec<u32> {
        match &self.layout {
            ExportLayout::Flat { experts, planes } => {
                let bytes = planes.iter().map(|p| p.1).sum::<usize>() as u32;
                vec![bytes; *experts]
            }
            ExportLayout::PerExpert { experts } => experts
                .iter()
                .map(|slices| slices.iter().map(|s| s.2).sum::<usize>() as u32)
                .collect(),
        }
    }

    fn first_check_slice(&self) -> Option<(CuteafdDeviceBuffer, usize, usize)> {
        match &self.layout {
            ExportLayout::Flat { planes, .. } => {
                planes.iter().find(|p| p.1 > 0).map(|&(buf, stride)| (buf, 0, stride))
            }
            ExportLayout::PerExpert { experts } => experts
                .iter()
                .flat_map(|slices| slices.iter())
                .find(|s| s.2 > 0)
                .copied(),
        }
    }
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

/// Slice `[from..from + bytes)` across an arbitrary ordered sequence of `(buffer, offset, len)` extents.
fn slice_extents<B: Copy>(
    extents: &[(B, usize, usize)],
    from: usize,
    bytes: usize,
) -> Result<Vec<(B, usize, usize)>> {
    let total: usize = extents.iter().try_fold(0usize, |acc, &(_, _, len)| {
        acc.checked_add(len).context("expert export extent length overflow")
    })?;
    ensure!(
        from.checked_add(bytes).is_some_and(|end| end <= total),
        "a piece [{from}..+{bytes}] past the expert's end ({total})"
    );
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut at = from;
    let mut left = bytes;
    for &(buf, base_off, len) in extents {
        if left > 0 && at < start + len {
            let take = left.min(start + len - at);
            out.push((buf, base_off + (at - start), take));
            at += take;
            left -= take;
        }
        start += len;
    }
    Ok(out)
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
        ensure!(to + bytes <= ring::RING, "an order outside the ring");
        let mut done = 0;
        match &layer.layout {
            ExportLayout::Flat { experts, planes } => {
                ensure!((expert as usize) < *experts, "an order outside the layer");
                for (plane, at, part) in segments(planes.map(|p| p.1), from, bytes)? {
                    let (buffer, stride) = planes[plane];
                    // SAFETY: the ring stays registered and mapped until this stream has drained.
                    unsafe { self.queue(buffer, expert as usize * stride + at, self.base.add(to + done), part)? };
                    done += part;
                }
            }
            ExportLayout::PerExpert { experts } => {
                let extents = experts
                    .get(expert as usize)
                    .context("an order for an expert outside the layer")?;
                for (buffer, at, part) in slice_extents(extents, from, bytes)? {
                    // SAFETY: the ring stays registered and mapped until this stream has drained.
                    unsafe { self.queue(buffer, at, self.base.add(to + done), part)? };
                    done += part;
                }
            }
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

/// Type-erased marker for owning Spark source weight handles (e.g. `Rc<Vec<Exl3Weights<'a>>>`)
/// retained by [`Export`] across async D2H export copies.
pub(crate) trait SourceWeightOwner {}
impl<T: ?Sized> SourceWeightOwner for T {}

/// Retains Spark source weight owners across async `expert-export` copies. Releases them ONLY
/// when copy-stream quiescence is proven (`proven_quiescent == true`); otherwise permanently
/// retains (forgets) every owner so CUDA weight arenas cannot be unmapped while copies may run.
pub(crate) struct SourceOwnerHold<'a> {
    owners: Vec<Box<dyn SourceWeightOwner + 'a>>,
}

impl<'a> SourceOwnerHold<'a> {
    pub(crate) fn new(owners: Vec<Box<dyn SourceWeightOwner + 'a>>) -> Self {
        Self { owners }
    }

    pub(crate) fn finish(mut self, proven_quiescent: bool) -> bool {
        if proven_quiescent {
            self.owners.clear();
            true
        } else {
            tracing::error!(
                owner_count = self.owners.len(),
                "expert pull: export copy stream drain unproven; permanently retaining Spark source weight owners"
            );
            for owner in self.owners.drain(..) {
                std::mem::forget(owner);
            }
            false
        }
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
    stuck: bool,
    /// Owning handles for exported Spark source weights; forgotten on unproven drain.
    source_owners: Option<SourceOwnerHold<'a>>,
}
impl<'a> Export<'a> {
    pub(super) fn new(
        library: &'a NativeLibrary,
        host: Arc<Host>,
        rank: u8,
        layers: Vec<Layer>,
        source_owners: Vec<Box<dyn SourceWeightOwner + 'a>>,
    ) -> Self {
        Self {
            library,
            host,
            rank,
            layers,
            seen: 0,
            ring: None,
            held: None,
            full: None,
            stuck: false,
            source_owners: Some(SourceOwnerHold::new(source_owners)),
        }
    }

    /// Close any open export ring and prove copy-stream quiescence BEFORE Spark source weights
    /// can be released at worker teardown. Returns `Err` if either this close or an earlier
    /// runtime failure left the export copy stream unproven (`stuck == true`), so the caller
    /// (`fatal_drain`) aborts before freeing GPU weight arenas.
    pub(super) fn drain_for_teardown(&mut self) -> Result<()> {
        self.close();
        ensure!(
            !self.stuck,
            "Spark expert pull export copy stream failed to drain; source GPU weights cannot be safely released"
        );
        Ok(())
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
                let flat_layers: Vec<_> = self
                    .layers
                    .iter()
                    .filter_map(|layer| {
                        let (experts, strides) = layer.flat_strides()?;
                        Some((layer.id, experts, strides))
                    })
                    .collect();
                ring.table = Sums::Building(Build::new(self.rank, flat_layers, check::COVERED));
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
            let ExportLayout::Flat { planes, .. } = &layer.layout else {
                anyhow::bail!("checksum table is supported only for flat-plane exports");
            };
            let (buffer, stride) = planes[plane];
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
        ensure!(!self.layers.is_empty(), "this Spark holds no exportable resident expert layers");
        // A compact TP rank may own only empty shards. Publish their zero sizes:
        // the ring rejects orders for them, and there is no source to probe.
        let first_check = self.layers.iter().find_map(Layer::first_check_slice);
        let catalog = Catalog::new(
            self.layers
                .iter()
                .map(|layer| (layer.id, layer.catalog_sizes())),
        );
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
            if let Some((check_buf, check_off, check_len)) = first_check {
                let check = CHECK.min(check_len);
                let mut plain = vec![0u8; check];
                // SAFETY: both targets outlive the synchronize; the ring's slots are unnumbered.
                let registered = unsafe {
                    copier.queue(check_buf, check_off, base, check)?;
                    let check_src = CuteafdDeviceBuffer {
                        ptr: check_buf.ptr.cast::<u8>().add(check_off).cast(),
                        bytes: check,
                        ..check_buf
                    };
                    self.library.copy_d2h_async(&mut plain, check_src, copier.stream)?;
                    self.library.cuda_stream_synchronize(copier.stream)?;
                    std::slice::from_raw_parts_mut(base, check)
                };
                ensure!(registered == &plain[..], "a CUDA copy into the cudaHostRegister'ed expert-export arena did not arrive as it does in ordinary memory");
                registered.fill(0);
            }
            // SAFETY: page-aligned, `ARENA` bytes, mapped while this lives; only the producer
            // writes the status page, the catalog and the slots in this process.
            unsafe { Producer::new(base, copier, catalog) }
        })();
        match opened {
            Ok(producer) => {
                let compact_layers = self.layers.iter().filter(|layer| layer.compact).count();
                producer.publish_compact_layers(compact_layers);
                tracing::info!(layers = self.layers.len(), compact_layers, bytes, "expert pull: this Spark registered its export catalog");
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
    fn drop(&mut self) {
        self.close();
        if let Some(hold) = self.source_owners.take() {
            let _ = hold.finish(!self.stuck);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{close_ring, give_up, segments, slice_extents, Layer, SourceOwnerHold};
    use cuteafd_ffi::CuteafdDeviceBuffer;
    use std::cell::RefCell;
    use std::sync::{
        atomic::{AtomicBool, Ordering::Acquire, Ordering::Release},
        Arc,
    };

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

    #[test]
    fn per_expert_variable_extents_slice_and_catalog_accurately() {
        let extents = [(0u8, 100usize, 50usize), (1u8, 200, 10), (2u8, 0, 40)];
        assert_eq!(
            slice_extents(&extents, 0, 100).unwrap(),
            [(0, 100, 50), (1, 200, 10), (2, 0, 40)]
        );
        assert_eq!(
            slice_extents(&extents, 45, 20).unwrap(),
            [(0, 145, 5), (1, 200, 10), (2, 0, 5)]
        );
        assert_eq!(slice_extents(&extents, 95, 5).unwrap(), [(2, 35, 5)]);
        assert_eq!(slice_extents(&extents, 100, 0).unwrap(), []);
        assert!(slice_extents(&extents, 95, 6).is_err());

        let dummy = CuteafdDeviceBuffer {
            ptr: std::ptr::null_mut(),
            bytes: 1024,
            device_id: 0,
            flags: 0,
        };
        let layer = Layer::per_expert(
            7,
            vec![
                vec![],
                vec![(dummy, 0, 100), (dummy, 100, 20)],
                vec![(dummy, 0, 200), (dummy, 200, 40)],
            ],
            true,
        );
        assert_eq!(layer.catalog_sizes(), vec![0, 120, 240]);
        assert!(layer.flat_strides().is_none());
        assert_eq!(layer.first_check_slice().map(|(_, o, l)| (o, l)), Some((0, 100)));
    }

    #[test]
    fn source_weight_owners_drop_only_on_proven_export_drain_and_stay_retained_when_stuck() {
        struct TrackedSparkWeight(Arc<AtomicBool>);
        impl Drop for TrackedSparkWeight {
            fn drop(&mut self) {
                self.0.store(true, Release);
            }
        }

        // Proven drain (`stuck == false`): Spark source weight owner drops cleanly.
        let dropped_ok = Arc::new(AtomicBool::new(false));
        let mut stuck_ok = false;
        close_ring(Some(()), &mut stuck_ok, |()| true, || {});
        assert!(!stuck_ok);
        let hold_ok = SourceOwnerHold::new(vec![Box::new(TrackedSparkWeight(Arc::clone(&dropped_ok)))]);
        assert!(hold_ok.finish(!stuck_ok));
        assert!(dropped_ok.load(Acquire), "proven export drain must release Spark source weights");

        // Unproven drain (`stuck == true`, e.g., failed cuda_stream_synchronize): Spark source
        // weight owner MUST remain permanently retained so CUDA weights cannot be unmapped!
        let dropped_stuck = Arc::new(AtomicBool::new(false));
        let mut stuck_err = false;
        close_ring(Some(()), &mut stuck_err, |()| false, || {});
        assert!(stuck_err);
        let hold_err = SourceOwnerHold::new(vec![Box::new(TrackedSparkWeight(Arc::clone(&dropped_stuck)))]);
        assert!(!hold_err.finish(!stuck_err));
        assert!(
            !dropped_stuck.load(Acquire),
            "unproven export drain MUST permanently retain Spark source weights"
        );
    }
}
