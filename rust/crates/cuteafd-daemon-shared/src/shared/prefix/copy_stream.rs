//! One prefix copy stream per rank: snapshot captures, restores, tail copies,
//! replica copies and slot initialization run on it instead of on the compute
//! streams, ordered against those streams by events (`#717` item 14).
//!
//! [`PrefixCopies::ordered`] is a two-sided fence around a batch of copies:
//! every reader stream (each compute stream that reads or writes the rank's
//! KV pages or prefix state) records a `produced` event and the copy stream
//! waits on all of them; the copies run on the copy stream; it records
//! `landed`, and every reader waits on that before its next queued work. A
//! copy therefore sees everything the readers queued before it, and nothing a
//! reader queues after it can overtake it, with no host wait.
//!
//! [`PrefixCopies::drain`] is an empty `ordered` (a fence joining every
//! reader) followed by a host synchronization of the copy stream alone.
//!
//! Safety argument for the prefix cache's drain contract
//! (`cuteafd_engine::prefix::PrefixFamily`: no queued copy, and no queued
//! compute work, may still touch storage the cache releases, stores to the
//! host tier or promotes). The fence makes the copy stream wait for every
//! reader's last queued work, so when the copy stream's synchronization
//! returns, every copy and every reader operation queued before the drain has
//! completed, exactly what a synchronization of each reader stream gave. Work
//! queued after the drain on a reader follows its `landed` wait, so it cannot
//! read a released page before the cache hands that page to someone else
//! (that hand-off happens on the host, after the drain returned).
//!
//! The reader list must name every stream that touches the rank's prefix
//! storage; a stream missing from it is not ordered and would race.
//!
//! Page-split KV (`PageOwners::Parity`) has readers on the other GPU too: a
//! prefill unit gathers both GPUs' pages by P2P. [`PrefixCopies::pair`] puts
//! the other GPU's readers inside the fence too, on both sides (#1231). After
//! the copies: nothing else orders a restore's tail copy on GPU 1 before GPU
//! 0's gather of that page in a unit's first gathered layer, and the committed
//! rows it would miss are never rewritten. Before them: a copy must not fill a
//! reused page that the other GPU still gathers from. The attention exchange
//! after each gather orders that already, but in family code, so the fence
//! does not depend on it.
//!
//! A paired fence must run between engine steps, where every peer wait queued
//! on either GPU already has its push queued: with an open wait, each GPU would
//! wait for the other. [`engine_step`] marks a step, and a paired owner refuses
//! to queue inside one.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use crate::shared::memory::device::Stream;
use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;

/// A raw CUDA stream of `device`, owned elsewhere and live for the copies'
/// lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reader {
    pub device: i32,
    pub stream: *mut c_void,
}

thread_local! { static ENGINE_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// The calling thread queues an engine step until this is dropped.
#[must_use]
pub struct EngineStep(std::marker::PhantomData<*const ()>);

/// Marks the start of an engine step on this thread; steps may nest. The shared
/// submission and prefill runners call it, for every family.
pub fn engine_step() -> EngineStep {
    ENGINE_STEPS.set(ENGINE_STEPS.get() + 1);
    EngineStep(std::marker::PhantomData)
}
impl Drop for EngineStep {
    fn drop(&mut self) { ENGINE_STEPS.set(ENGINE_STEPS.get() - 1); }
}

/// A reader of the other GPU inside a [`PrefixCopies::pair`]ed rank's fence.
struct Peer<'a> {
    library: &'a NativeLibrary,
    reader: Reader,
    /// Recorded on `reader`, on its GPU.
    produced: *mut c_void,
    /// The reader stream, when the other GPU's copies have an owner of their
    /// own: this rank may queue copies after that owner is gone.
    _stream: Option<Rc<Stream<'a>>>,
}
impl Drop for Peer<'_> {
    fn drop(&mut self) {
        // SAFETY: created by `pair` for this fence alone. Waits already queued
        // keep the recorded work they wait for.
        unsafe { let _ = self.library.cuda_event_destroy(self.produced); }
    }
}

struct Rank<'a> {
    device: i32,
    stream: *mut c_void,
    readers: Vec<*mut c_void>,
    produced: Vec<*mut c_void>,
    landed: *mut c_void,
    /// The other GPU's readers of this rank's pages ([`PrefixCopies::pair`]).
    peers: Vec<Peer<'a>>,
}

/// One copy stream and its join events per rank (see the module docs).
pub struct PrefixCopies<'a> {
    library: &'a NativeLibrary,
    ranks: Vec<RefCell<Rank<'a>>>,
}

impl<'a> PrefixCopies<'a> {
    /// A copy stream on each rank's device, ordered against that rank's
    /// `readers` (rank order; every reader stream on that rank's device).
    pub fn new(library: &'a NativeLibrary, readers: Vec<Vec<Reader>>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("prefix/copy-stream");
        let previous = library.cuda_get_device()?;
        let mut copies = Self { library, ranks: Vec::with_capacity(readers.len()) };
        let built = (|| -> Result<()> {
            for list in readers {
                let device = list.first().context("a prefix copy rank has no reader stream")?.device;
                ensure!(list.iter().all(|reader| reader.device == device && !reader.stream.is_null()),
                    "prefix copy readers of one rank must be live streams of one device");
                library.cuda_set_device(device)?;
                let mut rank = Rank { device, stream: std::ptr::null_mut(), readers: Vec::new(),
                    produced: Vec::new(), landed: std::ptr::null_mut(), peers: Vec::new() };
                rank.stream = library.cuda_stream_create()?;
                // Pushed before the rest so a later failure still destroys it.
                copies.ranks.push(RefCell::new(rank));
                let mut rank = copies.ranks.last().expect("pushed").borrow_mut();
                rank.landed = library.cuda_event_create_ordering()?;
                for reader in list {
                    if rank.readers.contains(&reader.stream) { continue; }
                    rank.produced.push(library.cuda_event_create_ordering()?);
                    rank.readers.push(reader.stream);
                }
            }
            Ok(())
        })();
        library.cuda_set_device(previous)?;
        built.map(|()| copies)
    }

    pub fn ranks(&self) -> usize { self.ranks.len() }

    /// Fences each GPU's copies against the other GPU's readers as well, for KV
    /// whose pages the two GPUs share out by parity (see the module docs):
    /// `owners` names each GPU's copies, as two ranks of one owner or one rank
    /// of two. Two owners may die separately, so each also hands over its reader
    /// streams, which the other then keeps alive; ranks never hold each other.
    /// Pairing again replaces the pairing, and a failure changes neither side.
    pub fn pair(owners: [(&Self, usize, &[Rc<Stream<'a>>]); 2]) -> Result<()> {
        let [first, second] = owners.map(|(copies, rank, _)| copies.ranks.get(rank).context("prefix copy rank out of range"));
        let (first, second) = (first?, second?);
        ensure!(!std::ptr::eq(first, second), "paired prefix copies need two GPUs");
        let (mut first, mut second) = (first.try_borrow_mut()?, second.try_borrow_mut()?);
        ensure!(first.device != second.device, "paired prefix copies need two GPUs");
        let library = owners[0].0.library;
        let separate = !std::ptr::eq(owners[0].0, owners[1].0);
        let peers = |of: &Rank<'a>, streams: &[Rc<Stream<'a>>]| -> Result<Vec<Peer<'a>>> {
            library.cuda_set_device(of.device)?;
            of.readers.iter().map(|&stream| {
                let kept = streams.iter().find(|kept| kept.raw == stream).cloned();
                ensure!(kept.is_some() || !separate, "a separate owner's prefix readers must be kept alive");
                Ok(Peer { library, reader: Reader { device: of.device, stream },
                    produced: library.cuda_event_create_ordering()?, _stream: kept })
            }).collect()
        };
        let previous = library.cuda_get_device()?;
        let built = peers(&second, owners[1].2).and_then(|to_first| Ok((to_first, peers(&first, owners[0].2)?)));
        library.cuda_set_device(previous)?;
        (first.peers, second.peers) = built?;
        Ok(())
    }

    /// Refuses a family whose `layout` shares its pages out over two GPUs while
    /// these copies are not [`Self::pair`]ed. Every page-split family checks it at
    /// the end of its construction: the cache builds the page pool from the same
    /// layout, so no launch starts serving split pages without the pairing.
    pub fn check_layout(&self, layout: &cuteafd_engine::prefix::FamilyLayout) -> Result<()> {
        ensure!(layout.page_owners == cuteafd_engine::prefix::PageOwners::Uniform
            || self.ranks.iter().all(|rank| !rank.borrow().peers.is_empty()),
            "page-split KV needs prefix copies paired over both GPUs");
        Ok(())
    }

    /// Rank `rank`'s copy stream and its fenced readers on both GPUs.
    #[cfg(any(test, feature = "test-support"))]
    pub fn streams(&self, rank: usize) -> (*mut c_void, Vec<*mut c_void>) {
        let rank = self.ranks[rank].borrow();
        (rank.stream, rank.readers.iter().copied().chain(rank.peers.iter().map(|peer| peer.reader.stream)).collect())
    }

    /// Stream/event driver storage is measured separately at startup, not invented as buffers.
    pub fn allocation_receipts(&self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        inventory.host(&format!("{name}.ranks"), &self.ranks)?;
        for (index, rank) in self.ranks.iter().enumerate() {
            let rank = rank.try_borrow()?;
            inventory.host(&format!("{name}.rank.{index}.readers"), &rank.readers)?;
            inventory.host(&format!("{name}.rank.{index}.events"), &rank.produced)?;
            inventory.host(&format!("{name}.rank.{index}.peers"), &rank.peers)?;
        }
        Ok(())
    }

    /// Runs `copies` on rank `rank`'s copy stream (the argument), fenced
    /// against every reader on both sides (the other GPU's too when
    /// [`Self::pair`]ed); `copies` runs with the rank's
    /// device current. Even when `copies` fails part way, the `landed` join is
    /// still queued, so whatever it queued stays ordered before every reader.
    pub fn ordered<T>(&self, rank: usize, copies: impl FnOnce(*mut c_void) -> Result<T>) -> Result<T> {
        let state = self.ranks.get(rank).context("prefix copy rank out of range")?.borrow();
        ensure!(state.peers.is_empty() || ENGINE_STEPS.get() == 0,
            "prefix copies for two GPUs inside an engine step: a queued peer wait may lack its push, and the GPUs would wait for each other");
        let library = self.library;
        let previous = library.cuda_get_device()?;
        library.cuda_set_device(state.device)?;
        let result = (|| -> Result<T> {
            for (&event, &reader) in state.produced.iter().zip(&state.readers) {
                // SAFETY: the reader streams are live for this owner's lifetime
                // (constructor contract), and the events were created here on
                // their device; recording and waiting only order device work.
                unsafe {
                    library.cuda_event_record(event, reader)?;
                    library.cuda_stream_wait_event(state.stream, event)?;
                }
            }
            for peer in &state.peers {
                // SAFETY: as above; `pair` created the event on the reader's
                // device and keeps a separately owned reader alive.
                unsafe {
                    library.cuda_set_device(peer.reader.device)?;
                    library.cuda_event_record(peer.produced, peer.reader.stream)?;
                    library.cuda_set_device(state.device)?;
                    library.cuda_stream_wait_event(state.stream, peer.produced)?;
                }
            }
            let result = copies(state.stream);
            // SAFETY: as above; the landed join orders every reader after
            // whatever the copies queued, including a partial failure's.
            unsafe {
                library.cuda_event_record(state.landed, state.stream)?;
                for &reader in &state.readers {
                    library.cuda_stream_wait_event(reader, state.landed)?;
                }
                for peer in &state.peers {
                    library.cuda_set_device(peer.reader.device)?;
                    library.cuda_stream_wait_event(peer.reader.stream, state.landed)?;
                }
            }
            result
        })();
        library.cuda_set_device(previous)?;
        result
    }

    /// Queues device-to-device `copies` `(rank, destination, source)`, one
    /// fenced batch per rank that has any (rank order, then queue order).
    ///
    /// # Safety
    /// Every view lies inside a live allocation of its rank's device and stays
    /// allocated until a later [`Self::drain`]; destinations of one batch do
    /// not overlap a source or another destination of it.
    pub unsafe fn copy_d2d(&self, copies: &[(usize, cuteafd_ffi::CuteafdDeviceBuffer,
        cuteafd_ffi::CuteafdDeviceBuffer)]) -> Result<()> {
        for rank in 0..self.ranks.len() {
            if !copies.iter().any(|&(owner, ..)| owner == rank) { continue; }
            self.ordered(rank, |stream| {
                for &(_, dst, src) in copies.iter().filter(|&&(owner, ..)| owner == rank) {
                    ensure!(dst.bytes == src.bytes, "prefix copy extents differ");
                    // SAFETY: forwarded from this function's contract; the
                    // fence orders the copy against every reader stream.
                    unsafe { self.library.copy_d2d_async(dst, src, src.bytes, stream)? };
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The bytes of `parts`, each on the GPU of one of the ranks, behind everything queued before.
    pub fn read(&self, parts: &[CuteafdDeviceBuffer]) -> Result<Vec<u8>> {
        self.drain()?;
        let mut bytes = Vec::new();
        for &part in parts {
            let start = bytes.len();
            bytes.resize(start + part.bytes, 0);
            self.copy_d2h(self.rank_on(part)?, &mut bytes[start..], part)?;
        }
        Ok(bytes)
    }

    /// Queues zeros for all of `parts`, each on the GPU of one of the ranks.
    ///
    /// # Safety
    /// As for [`Self::copy_d2d`].
    pub unsafe fn zero(&self, parts: &[CuteafdDeviceBuffer]) -> Result<()> {
        for &part in parts {
            // SAFETY: forwarded from this function's contract; the fence orders the fill against every reader stream.
            self.ordered(self.rank_on(part)?, |stream| unsafe { self.library.cuda_zero_bytes_async(part, part.bytes, stream) })?;
        }
        Ok(())
    }

    fn rank_on(&self, part: CuteafdDeviceBuffer) -> Result<usize> {
        self.ranks.iter().position(|rank| rank.borrow().device == part.device_id).context("a buffer on no rank's GPU")
    }

    /// Waits for every copy queued so far and for every reader's work queued
    /// before this call (see the module docs); never synchronizes a reader.
    pub fn drain(&self) -> Result<()> {
        let mut failures = Vec::new();
        for rank in 0..self.ranks.len() {
            let drained = self.ordered(rank, |_| Ok(())).and_then(|()| self.synchronize(rank));
            if let Err(error) = drained { failures.push(format!("rank {rank}: {error:#}")); }
        }
        ensure!(failures.is_empty(), "prefix copy drain failed: {}", failures.join("; "));
        Ok(())
    }

    /// Waits for rank `rank`'s queued copies only (no reader fence): what a
    /// host read of bytes those copies wrote needs.
    pub fn synchronize(&self, rank: usize) -> Result<()> {
        let state = self.ranks.get(rank).context("prefix copy rank out of range")?.borrow();
        let previous = self.library.cuda_get_device()?;
        self.library.cuda_set_device(state.device)?;
        // SAFETY: the copy stream was created by this owner and is live.
        let result = unsafe { self.library.cuda_stream_synchronize(state.stream) };
        self.library.cuda_set_device(previous)?;
        result
    }

    /// Copy `dst.len()` bytes from `src` to host memory on rank `rank`'s copy stream.
    pub fn copy_d2h(&self, rank: usize, dst: &mut [u8], src: CuteafdDeviceBuffer) -> Result<()> {
        let state = self.ranks.get(rank).context("prefix copy rank out of range")?.borrow();
        let previous = self.library.cuda_get_device()?;
        self.library.cuda_set_device(state.device)?;
        // SAFETY: the copy stream was created by this owner on `state.device` and is live.
        let result = unsafe { self.library.copy_d2h(dst, src, state.stream) };
        let restored = self.library.cuda_set_device(previous);
        result.and(restored)
    }
}

impl Drop for PrefixCopies<'_> {
    fn drop(&mut self) {
        if self.library.is_quarantined_after_failed_drain() {
            // Retain copy streams and ordering events on a quarantined library so
            // teardown never synchronizes or destroys them on a shared CUDA context.
            return;
        }
        let previous = self.library.cuda_get_device();
        for rank in &self.ranks {
            let rank = rank.borrow();
            let _ = self.library.cuda_set_device(rank.device);
            if !rank.stream.is_null() {
                // SAFETY: created by this owner; queued copies retire before the
                // stream and events are destroyed.
                crate::shared::decode_graph::fatal_drain(
                    unsafe { self.library.cuda_stream_synchronize(rank.stream) }, "prefix copy stream teardown");
                // SAFETY: as above, drained just now.
                unsafe { let _ = self.library.cuda_stream_destroy(rank.stream); }
            }
            for &event in rank.produced.iter().chain((!rank.landed.is_null()).then_some(&rank.landed)) {
                // SAFETY: created by this owner; every wait on it was queued on a
                // stream that drained or is drained by its own owner before reuse.
                unsafe { let _ = self.library.cuda_event_destroy(event); }
            }
        }
        if let Ok(previous) = previous { let _ = self.library.cuda_set_device(previous); }
    }
}

/// Source-contract checks inspect the native drain, not a backend trait's
/// declaration, empty mock or generic device delegation.
#[cfg(any(test, feature = "test-support"))]
pub fn drain_body(source: &str) -> &str {
    let signature = "fn drain(&self) -> Result<(), BoxError>";
    for (start, _) in source.match_indices(signature) {
        let tail = &source[start + signature.len()..];
        if !tail.trim_start().starts_with('{') { continue; }
        let open = start + signature.len() + tail.find('{').unwrap();
        let mut depth = 0;
        let close = source[open..].char_indices().find_map(|(offset, ch)| {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {},
            }
            (depth == 0).then_some(open + offset)
        }).expect("a complete drain body");
        let body: String = source[open + 1..close].chars().filter(|ch| !ch.is_whitespace()).collect();
        if matches!(body.as_str(), "" | "Ok(())" | "self.device.drain()" | "returnself.device.drain();") {
            continue;
        }
        return &source[start + 3..close + 1];
    }
    panic!("a native prefix drain body");
}

#[cfg(test)]
mod tests {
    use super::drain_body;

    #[test]
    fn drain_body_skips_declarations_and_empty_delegations() {
        let source = "fn drain(&self) -> Result<(), BoxError>;\n\
            fn drain(&self) -> Result<(), BoxError> {}\n\
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }\n\
            fn drain(&self) -> Result<(), BoxError> { self.device.drain() }\n\
            fn drain(&self) -> Result<(), BoxError> {\n\
                if true { self.copies.drain()?; }\n\
                Ok(())\n\
            }\n\
            fn next(&self) {}";
        let body = drain_body(source);
        assert!(body.contains("copies.drain()"));
        assert!(body.ends_with("Ok(())\n}"));
        assert!(!body.contains("fn next"));
    }

    #[test]
    #[should_panic(expected = "a native prefix drain body")]
    fn drain_body_requires_a_native_implementation() {
        drain_body("fn drain(&self) -> Result<(), BoxError>;\n\
            fn drain(&self) -> Result<(), BoxError> { self.device.drain() }");
    }

    #[test]
    fn drain_body_does_not_skip_a_compute_stream_drain() {
        let source = "fn drain(&self) -> Result<(), BoxError> { self.engine.synchronize() }\n\
            fn drain(&self) -> Result<(), BoxError> { self.copies.drain() }";
        assert!(drain_body(source).contains("engine.synchronize()"));
        assert!(!drain_body(source).contains("copies.drain()"));
    }

    /// After [`super::PrefixCopies::pair`], a copy on either GPU runs after the earlier work and before the later work of
    /// every reader of both. An unpaired owner is fenced against its own GPU's readers only.
    #[test]
    fn paired_copies_are_fenced_against_both_gpus_readers() -> anyhow::Result<()> {
        use super::{PrefixCopies, Reader};
        use crate::shared::memory::device::{Device, Stream};
        use crate::shared::peer_split::order::recorded::unfenced;
        use std::rc::Rc;
        use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners, ReuseRule};
        let layout = |page_owners| FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 2,
            page_bytes: 64, mark_bytes: 0, draft_bytes: 0, draft_page_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners };
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let streams = [0, 0, 1].into_iter().map(|id| Stream::new(Device { library: &library, id }).map(Rc::new)).collect::<anyhow::Result<Vec<_>>>()?;
        let of = |device| streams.iter().filter(|s| s.device.id == device)
            .map(|s| Reader { device, stream: s.raw }).collect::<Vec<_>>();
        let whole = PrefixCopies::new(&library, vec![of(0), of(1)])?;
        let halves = [PrefixCopies::new(&library, vec![of(0)])?, PrefixCopies::new(&library, vec![of(1)])?];
        assert!(PrefixCopies::pair([(&whole, 0, &[]), (&whole, 0, &[])]).is_err());
        assert!(PrefixCopies::pair([(&whole, 0, &streams), (&halves[0], 0, &streams)]).is_err(), "both on GPU 0");
        assert!(PrefixCopies::pair([(&whole, 0, &[]), (&whole, 2, &[])]).is_err());
        for owners in [[(&whole, 0), (&whole, 1)], [(&halves[0], 0), (&halves[1], 0)]] {
            for paired in [false, true, true] {
                if paired { PrefixCopies::pair(owners.map(|(copies, rank)| (copies, rank, &streams[..])))?; }
                for (copies, _) in owners {
                    copies.check_layout(&layout(PageOwners::Uniform))?;
                    assert_eq!(copies.check_layout(&layout(PageOwners::Parity)).is_ok(), paired);
                }
                assert!(owners.iter().all(|&(copies, rank)| copies.streams(rank).1.len() == if paired { 3 } else {
                    copies.ranks[rank].borrow().readers.len() }));
                for (device, (copies, rank)) in owners.into_iter().enumerate() {
                    for reader in &streams {
                        let missing = unfenced(&fixture, &library, &[reader], copies.streams(rank).0,
                            || copies.ordered(rank, |_| Ok(())))?;
                        let fenced = paired || reader.device.id == device as i32;
                        assert_eq!(missing.len(), if fenced { 0 } else { 2 }, "GPU {device}'s copy: {missing:?}");
                    }
                }
            }
        }
        Ok(())
    }

    /// A pairing that fails half way, for want of an event or of a reader to keep, changes neither side and leaks no event.
    #[test]
    fn a_failed_pairing_leaves_both_owners_as_they_were() -> anyhow::Result<()> {
        use super::{PrefixCopies, Reader};
        use crate::shared::memory::device::{Device, Stream};
        use std::rc::Rc;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let streams = [0, 1].into_iter().map(|id| Stream::new(Device { library: &library, id }).map(Rc::new)).collect::<anyhow::Result<Vec<_>>>()?;
        let owners = streams.iter().map(|s| PrefixCopies::new(&library, vec![vec![Reader { device: s.device.id, stream: s.raw }]]))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let pair = |kept: usize| PrefixCopies::pair([(&owners[0], 0, &streams[..kept]), (&owners[1], 0, &streams)]);
        let readers = || [0, 1].map(|i| owners[i].streams(0).1.len());
        let live = || fixture.events().map(|events| events.matches('C').count() - events.matches('E').count());
        for paired in [false, true] {
            if paired { pair(2)?; }
            let (readers_before, live_before) = (readers(), live()?);
            assert_eq!(readers_before, if paired { [2, 2] } else { [1, 1] });
            assert!(pair(0).unwrap_err().to_string().contains("kept alive"));
            // One free event: enough for the first direction only.
            let mut taken = Vec::new();
            while let Ok(event) = library.cuda_event_create_ordering() { taken.push(event); }
            // SAFETY: created above, never recorded.
            unsafe { library.cuda_event_destroy(taken.pop().expect("a full event table"))?; }
            assert!(pair(2).is_err());
            // SAFETY: as above.
            for event in taken { unsafe { library.cuda_event_destroy(event)?; } }
            assert_eq!((readers(), live()?), (readers_before, live_before), "paired: {paired}");
        }
        // Pairing again replaces the pairing: no more readers, no more events.
        let before = live()?;
        pair(2)?;
        assert_eq!((readers(), live()?), ([2, 2], before));
        Ok(())
    }

    /// A paired owner queues nothing inside an engine step, under either shared runner, and works again after it, also in
    /// a failed step's teardown. An unpaired owner is not restricted.
    #[test]
    fn paired_copies_refuse_to_queue_inside_an_engine_step() -> anyhow::Result<()> {
        use super::{PrefixCopies, Reader};
        use crate::shared::experts::rtx::pair::submit;
        use crate::shared::memory::device::{Device, Stream};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let streams = [0, 1].into_iter().map(|id| Stream::new(Device { library: &library, id })).collect::<anyhow::Result<Vec<_>>>()?;
        let readers = || streams.iter().map(|s| vec![Reader { device: s.device.id, stream: s.raw }]).collect::<Vec<_>>();
        let (paired, single) = (PrefixCopies::new(&library, readers())?, PrefixCopies::new(&library, readers())?);
        PrefixCopies::pair([(&paired, 0, &[]), (&paired, 1, &[])])?;
        let queue = |copies: &PrefixCopies<'_>| copies.ordered(1, |_| Ok(()));
        let refused = |result: anyhow::Result<()>| assert!(result.unwrap_err().to_string().contains("inside an engine step"));
        submit(|| queue(&paired), || Ok(()), || { refused(queue(&paired)); queue(&single) })?;
        queue(&paired)?;
        let events = fixture.events()?;
        let failed: anyhow::Result<()> = submit(|| Ok(()), || queue(&paired), || { refused(paired.drain()); anyhow::bail!("a failed step") });
        assert!(failed.unwrap_err().to_string().contains("queued streams drained"));
        assert!(fixture.events()?.len() > events.len(), "the teardown's copies were queued");
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let _step = super::engine_step(); panic!("a step panicked") }));
        assert!(unwound.is_err());
        queue(&paired)
    }

    /// Every family that shares its KV pages out by parity pairs its two GPUs' prefix copies, and checks its
    /// layout for it when it is built.
    #[test]
    fn every_page_split_family_pairs_its_prefix_copies() {
        for (family, file) in [("deepseek_v4", "prefix.rs"), ("glm5", "prefix.rs"), ("glm5_flash", "prefix.rs"),
            ("kimi_k3", "prefix.rs"), ("hy4", "cache.rs"), ("hy4_flash", "cache.rs"), ("ernie55_flash", "cache.rs")] {
            let source = crate::shared::source_paths::read_family_source(family, file);
            assert!(source.contains("PageOwners::Parity") && source.contains("PrefixCopies::pair("), "{family}");
            assert_eq!(source.matches(".check_layout(&").count(), 1, "{family}");
        }
    }

    /// Every `PrefixFamily` implementation drains its copy stream (with the
    /// reader fence), not the engine, lane or bank streams themselves.
    #[test]
    fn no_family_drain_synchronizes_a_compute_stream() {
        // (family, PrefixFamily source, what its drain must call)
        let families = [
            ("deepseek_v4", crate::shared::source_paths::read_family_source("deepseek_v4", "prefix.rs"), "copies.drain()"),
            ("deepseek_v41", crate::shared::source_paths::read_family_source("deepseek_v41", "v41_native_serve/prefix.rs"), "prefix_drain()"),
            ("glm5", crate::shared::source_paths::read_family_source("glm5", "prefix.rs"), "copies.drain()"),
            ("glm5_flash", crate::shared::source_paths::read_family_source("glm5_flash", "prefix.rs"), "copies.drain()"),
            ("mimo_v2", crate::shared::source_paths::read_family_source("mimo_v2", "prefix.rs"), "copies.drain()"),
            ("qwen3_5", crate::shared::source_paths::read_family_source("qwen3_5", "prefix.rs"), "copies.drain()"),
            ("kimi_k3", crate::shared::source_paths::read_family_source("kimi_k3", "prefix.rs"), "copies.drain()"),
            ("qwen4", crate::shared::source_paths::read_family_source("qwen4", "prefix.rs"), "copies.drain()"),
            // Step-5's per-rank cache owner drains through its own lane fence (checked below).
            ("step5", crate::shared::source_paths::read_family_source("step5", "prefix.rs"), "owner.borrow().drain()"),
        ];
        let forbidden = [["cuda_stream", "_synchronize"].concat(), ["stream", ".drain()"].concat(),
            ["engine", ".synchronize()"].concat(), ["drain", "_state()"].concat(), ["drain", "_prefix_stream"].concat()];
        for (family, source, required) in families {
            let body = drain_body(&source);
            assert!(body.contains(required), "{family}: drain does not go through the prefix copy stream:\n{body}");
            for needle in &forbidden {
                assert!(!body.contains(needle.as_str()), "{family}: drain calls {needle}:\n{body}");
            }
        }
        // Step-5: the fence, then the maintenance stream alone; no lane is synchronized.
        let cache = crate::shared::source_paths::read_family_source("step5", "cache.rs");
        let start = cache.find("    pub fn drain(&self) -> Result<()> {").expect("Step-5 cache drain");
        let body = &cache[start..start + cache[start..].find("\n    }\n").expect("drain end")];
        assert!(body.contains("self.ordered(|| Ok(()))?") && body.contains("self.stream.drain()"), "{body}");
        assert!(!body.contains("lane_streams") && !body.contains("upgrade"), "Step-5 drain synchronizes lanes:\n{body}");
        // V4.1: its drain waits on the prefix stream only, and a queued capture joins it on the
        // device rather than draining it.
        let v41 = crate::shared::source_paths::read_family_source("deepseek_v41", "v41_backbone_cache/prefix.rs");
        let start = v41.find("pub fn prefix_drain(&self)").expect("V4.1 prefix drain");
        let tail = &v41[start..];
        let end = tail.find("\n    }\n").expect("complete prefix_drain body") + "\n    }".len();
        assert!(tail[..end].contains("self.prefix_stream.raw"));
        let serve = crate::shared::source_paths::read_family_source("deepseek_v41", "v41_native_serve/prefix.rs");
        let queued = &serve[serve.find("fn queue_capture(").expect("V4.1 queue_capture")..];
        let queued = &queued[..queued.find("\n    fn ").unwrap_or(queued.len())];
        assert!(!queued.contains("prefix_drain") && !queued.contains("_synchronize"), "{queued}");
    }
}
