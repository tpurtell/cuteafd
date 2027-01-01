//! Two-GPU head split plumbing shared by the families that split attention
//! heads over the coordinator's two GPUs (MiMo V2.6 Pro, GLM 5.x): the ranks'
//! devices and streams, and both ends of the exchange between them.
//!
//! Exchange: size-routed pushes into the other GPU's receive buffers with a release
//! flag, and a spinning acquire wait on the receiving stream (the
//! `peer_exchange` kernels; device-side sequence numbers, so graphs replay
//! them). Every slot has its own flag and sequences: each push into a slot is
//! matched, in order, by one wait on that slot on the other GPU, whatever the
//! interleaving of slots (prefill lanes); the host queues a push before it
//! waits on either stream. Callers pick slots by layer parity (and lane), so a
//! push never lands on rows the other GPU may still read. One extra flag
//! (`DIRECT`) serves pushes into buffers outside the slots.
use crate::shared::memory::Tag;
use crate::shared::memory::DeviceAllocation;
use anyhow::{ensure, Context, Result};

// K3 (GLM 5.3 `context`) is the first executor; until it lands nothing outside tests uses this.
#[allow(dead_code)]
pub mod context;
// Family bindings qualify these shared executors incrementally.
#[allow(dead_code)]
pub mod attention;
pub mod hop;
pub mod order;
use cuteafd_ffi::peer_exchange::PeerDiagnostic;
use cuteafd_ffi::NativeLibrary;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

static PEER_ISSUE: AtomicU64 = AtomicU64::new(1);

/// Probe both directions before admitting or loading a two-GPU layout. Cards
/// without peer access (including GeForce) retain the single-device path.
pub fn probed_device(library: &NativeLibrary, home: i32, requested: Option<i32>) -> Result<Option<i32>> {
    let Some(peer) = requested else { return Ok(None) };
    ensure!(home != peer, "--split-device must differ from --device");
    let result = if std::env::var("CUTEAFD_P2P_PROBE").is_ok_and(|v| v == "unavailable") {
        Err(anyhow::anyhow!("P2P probe forced unavailable"))
    } else {
        crate::shared::memory::device::Device { library, id: home }.run(|| library.cuda_enable_peer(peer))
            .and_then(|()| crate::shared::memory::device::Device { library, id: peer }.run(|| library.cuda_enable_peer(home)))
    };
    // A failed peer capability must not leave subsequent allocations on the peer.
    library.cuda_set_device(home)?;
    Ok(peer_probe_result(peer, result))
}

fn peer_probe_result(peer: i32, result: Result<()>) -> Option<i32> {
    match result {
        Ok(()) => Some(peer),
        Err(error) => {
            tracing::warn!(peer, reason = %format!("{error:#}"), "P2P unavailable; serving from one GPU");
            None
        }
    }
}

#[cfg(test)]
mod probe_tests {
    #[test]
    fn unavailable_peer_falls_back_before_loading() {
        assert_eq!(super::peer_probe_result(1, Err(anyhow::anyhow!("unavailable"))), None);
        assert_eq!(super::peer_probe_result(1, Ok(())), Some(1));
    }
}

#[cfg(test)]
mod terminal_state_tests {
    use super::*;

    #[test]
    fn second_abort_publication_succeeds_without_republishing() {
        let state = Cell::new(TerminalState::Active);
        assert!(TerminalState::begin_abort(&state).unwrap());
        assert_eq!(state.get(), TerminalState::Aborting);
        // #2543: an error path already published; shutdown publishes again.
        assert!(!TerminalState::begin_abort(&state).unwrap());
        assert_eq!(state.get(), TerminalState::Aborting);
        state.set(TerminalState::Drained);
        assert!(!TerminalState::begin_abort(&state).unwrap());
        assert_eq!(state.get(), TerminalState::Drained);
        state.set(TerminalState::Retained);
        assert!(matches!(TerminalState::begin_abort(&state),
            Err(TerminalPeerError::Closed(TerminalState::Retained))));
    }

    #[test]
    fn publish_all_reaches_every_owner_past_a_failure_then_drains_and_finishes_each() {
        struct Owner { fail: bool, events: std::cell::RefCell<Vec<&'static str>> }
        impl TerminalOwner for Owner {
            fn publish_abort(&self) -> Result<()> {
                self.events.borrow_mut().push("publish");
                if self.fail { anyhow::bail!("injected publication failure") } else { Ok(()) }
            }
            fn drain_terminal(&self) -> Result<()> { self.events.borrow_mut().push("drain"); Ok(()) }
            fn finish_terminal(&self, drained: bool) { self.events.borrow_mut().push(if drained { "drained" } else { "retained" }); }
        }
        let owners = [false, true, false].map(|fail| Owner { fail, events: Default::default() });
        let all = owners.iter().map(|owner| owner as &dyn TerminalOwner).collect::<Vec<_>>();
        let error = publish_all(&all).unwrap_err().to_string();
        assert!(error.contains("injected publication failure"), "{error}");
        assert!(owners.iter().all(|owner| *owner.events.borrow() == ["publish"]));
        drain_all(&all).unwrap();
        finish_all(&all, true);
        assert!(owners.iter().all(|owner| *owner.events.borrow() == ["publish", "drain", "drained"]));

        // The full sequence: a publication failure skips every drain and
        // retains every owner; success drains then finishes each one.
        let owners = [false, true].map(|fail| Owner { fail, events: Default::default() });
        let all = owners.iter().map(|owner| owner as &dyn TerminalOwner).collect::<Vec<_>>();
        let order = std::cell::RefCell::new(Vec::new());
        assert!(terminal_sequence(&all, || { order.borrow_mut().push("quiesce"); Ok(()) },
            || { order.borrow_mut().push("rest"); Ok(()) }).is_err());
        assert!(order.borrow().is_empty());
        assert!(owners.iter().all(|owner| *owner.events.borrow() == ["publish", "retained"]));
        let owners = [false, false].map(|fail| Owner { fail, events: Default::default() });
        let all = owners.iter().map(|owner| owner as &dyn TerminalOwner).collect::<Vec<_>>();
        terminal_sequence(&all, || { order.borrow_mut().push("quiesce"); Ok(()) },
            || { order.borrow_mut().push("rest"); Ok(()) }).unwrap();
        assert_eq!(*order.borrow(), ["quiesce", "rest"]);
        assert!(owners.iter().all(|owner| *owner.events.borrow() == ["publish", "drain", "drained"]));
    }

    /// Kimi's shape (#2543): the error path published, then the engine's
    /// teardown publishes again. Every drain phase must still run.
    #[test]
    fn teardown_after_an_earlier_publication_still_drains_every_phase() {
        use crate::shared::experts::rtx::pair::{teardown, Teardown};
        let state = Cell::new(TerminalState::Active);
        assert!(TerminalState::begin_abort(&state).unwrap());
        let events = std::cell::RefCell::new(Vec::new());
        let result = teardown(&mut Teardown {
            abort: || { events.borrow_mut().push("abort"); TerminalState::begin_abort(&state).map(drop).map_err(Into::into) },
            ranks: || { events.borrow_mut().push("ranks"); Ok(()) },
            links: || { events.borrow_mut().push("links"); Ok(()) },
            copies: || { events.borrow_mut().push("copies"); Ok(()) },
            graphs: || { events.borrow_mut().push("graphs"); Ok(()) },
            finish: |drained| { state.set(if drained { TerminalState::Drained } else { TerminalState::Retained }); },
        });
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(*events.borrow(), ["abort", "ranks", "links", "copies", "graphs"]);
        assert_eq!(state.get(), TerminalState::Drained);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalState {
    Active,
    Aborting,
    Drained,
    Retained,
}

impl TerminalState {
    /// The abort-publication transition: `Ok(true)` when this call must publish
    /// (and is now `Aborting`), `Ok(false)` when another error path already
    /// published or the exchange already drained. Publication is idempotent,
    /// so every terminal path may publish without first inspecting the state;
    /// only a retained (failed-drain) exchange refuses.
    fn begin_abort(cell: &Cell<Self>) -> Result<bool, TerminalPeerError> {
        match cell.get() {
            Self::Active => { cell.set(Self::Aborting); Ok(true) }
            Self::Aborting | Self::Drained => Ok(false),
            state @ Self::Retained => Err(TerminalPeerError::Closed(state)),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TerminalPeerError {
    #[error("terminal head-split engine cannot be reused ({0:?})")]
    Closed(TerminalState),
    #[error("terminal head-split abort/drain failed; queued storage must be retained: {0}")]
    Retain(String),
    #[error("head split was not constructed with terminal cancellation ownership")]
    NotAbortable,
}

struct AbortSide<'a> {
    library: &'a NativeLibrary,
    device: i32,
    word: DeviceAllocation<'a>,
    stream: *mut c_void,
}

impl Drop for AbortSide<'_> {
    fn drop(&mut self) {
        // No blocked wait is ever enqueued on this independent stream. The
        // complete engine is quarantined instead of dropped after a failed drain.
        if let Err(error) = on_device(self.library, self.device, || {
            // SAFETY: this owned stream only publishes into the still-live word.
            unsafe {
                self.library.cuda_stream_synchronize(self.stream)?;
                self.library.cuda_stream_destroy(self.stream)
            }
        }) {
            tracing::error!(error = %format!("{error:#}"), "destroying terminal-abort stream");
        }
    }
}

struct TerminalAbort<'a> {
    sides: [AbortSide<'a>; 2],
    state: Cell<TerminalState>,
}

/// One engine-owned producer of device-side peer waits. An engine's terminal
/// path publishes every owner's abort before draining any compute stream, then
/// drains each owner, then finishes each with the joint verdict.
pub trait TerminalOwner {
    /// Idempotent: an owner an earlier error path aborted publishes nothing.
    fn publish_abort(&self) -> Result<()>;
    /// After every owner of the engine published.
    fn drain_terminal(&self) -> Result<()>;
    fn finish_terminal(&self, drained: bool);
}

/// Publish every owner (a failure does not skip the rest), then fail if any failed.
pub fn publish_all(owners: &[&dyn TerminalOwner]) -> Result<()> {
    let failures = owners.iter().filter_map(|owner| owner.publish_abort().err())
        .map(|error| format!("{error:#}")).collect::<Vec<_>>();
    ensure!(failures.is_empty(), "terminal abort publication: {}", failures.join("; "));
    Ok(())
}

pub fn drain_all(owners: &[&dyn TerminalOwner]) -> Result<()> {
    owners.iter().try_for_each(|owner| owner.drain_terminal())
}

pub fn finish_all(owners: &[&dyn TerminalOwner], drained: bool) {
    for owner in owners { owner.finish_terminal(drained); }
}

/// An engine's terminal order over all its wait owners: publish every abort,
/// quiesce external links, drain every owner, drain the engine's remaining
/// streams/copies, then finish every owner with the joint verdict.
pub fn terminal_sequence(owners: &[&dyn TerminalOwner], quiesce: impl FnOnce() -> Result<()>,
    rest: impl FnOnce() -> Result<()>) -> Result<()> {
    let result = (|| {
        publish_all(owners)?;
        quiesce()?;
        drain_all(owners)?;
        rest()
    })();
    finish_all(owners, result.is_ok());
    result
}

impl TerminalOwner for PeerExchange<'_> {
    fn publish_abort(&self) -> Result<()> { PeerExchange::publish_abort(self) }
    fn drain_terminal(&self) -> Result<()> {
        match self.terminal_state() {
            TerminalState::Aborting => self.drain_compute(),
            TerminalState::Drained => Ok(()),
            state => Err(TerminalPeerError::Closed(state).into()),
        }
    }
    fn finish_terminal(&self, drained: bool) {
        if self.terminal_state() == TerminalState::Aborting { PeerExchange::finish_terminal(self, drained); }
    }
}

/// One GPU of a head split: its device and the stream its work runs on.
#[derive(Debug, Clone, Copy)]
pub struct RankDevice {
    pub device: i32,
    pub stream: *mut c_void,
}

fn check_cooperative_wait_stream(waiter: RankDevice, producer: RankDevice) -> Result<()> {
    ensure!(waiter.device == producer.device && waiter.stream == producer.stream && !producer.stream.is_null(),
        "resident peer wait is not serialized with its cooperative producer");
    Ok(())
}

#[cfg(test)]
mod cooperative_wait_tests {
    use super::*;

    #[test]
    fn independent_resident_wait_stream_requires_an_event_edge() {
        let producer = RankDevice { device: 1, stream: 1usize as *mut c_void };
        assert!(check_cooperative_wait_stream(producer, producer).is_ok());
        assert!(check_cooperative_wait_stream(RankDevice { stream: 2usize as *mut c_void, ..producer }, producer).is_err());
        assert!(check_cooperative_wait_stream(RankDevice { device: 0, ..producer }, producer).is_err());
        let default = RankDevice { stream: std::ptr::null_mut(), ..producer };
        assert!(check_cooperative_wait_stream(default, default).is_err());
    }
}

fn run_on_rank<T>(library: &NativeLibrary, rank: RankDevice, body: impl FnOnce() -> Result<T>) -> Result<T> {
    on_device(library, rank.device, body)
}

/// Runs synchronous work on `device`, restoring the caller's device on every exit.
pub fn on_device<T>(
    library: &NativeLibrary,
    device: i32,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    crate::shared::memory::device::Device { library, id: device }.run(body)
}

/// One GPU's end: receive buffers and, per flag (slot, plus [`DIRECT`]), four
/// control words: `[0]` the sequence the other GPU publishes, `[1..3]` this
/// GPU's send state, `[3]` its receive state.
struct End<'a> {
    recv: Vec<DeviceAllocation<'a>>,
    control: DeviceAllocation<'a>,
    progress: Option<DeviceAllocation<'a>>,
}

impl End<'_> {
    fn word(&self, flag: usize, word: usize) -> *mut u32 {
        debug_assert!((flag * 4 + word) * 4 < self.control.buffer.bytes);
        // SAFETY: four words per flag inside the zeroed control allocation (sized in `new`).
        unsafe { self.control.buffer.ptr.cast::<u32>().add(flag * 4 + word) }
    }

    fn flag(&self, flag: usize) -> *mut u32 {
        self.word(flag, 0)
    }

    fn send_state(&self, flag: usize) -> *mut u32 {
        self.word(flag, 1)
    }

    fn recv_state(&self, flag: usize) -> *mut u32 {
        self.word(flag, 3)
    }
}

/// The flag of pushes into buffers outside the receive slots.
pub const DIRECT: usize = usize::MAX;

pub fn validate_slot_sizes(devices: [i32; 2], sizes: &[usize]) -> Result<()> {
    ensure!(devices[0] != devices[1],
        "head split requires two different GPUs, got devices {} and {}", devices[0], devices[1]);
    ensure!(!sizes.is_empty(), "head split requires at least one receive slot");
    for (slot, &bytes) in sizes.iter().enumerate() {
        ensure!(bytes > 0 && bytes % 16 == 0,
            "head split receive slot {slot} has invalid size {bytes} bytes; expected nonzero 16-byte rows");
    }
    Ok(())
}

struct PartialOps<'a> {
    narrow: cuteafd_ffi::F32Bf16Narrow<'a>,
    bf16_f32_add: cuteafd_ffi::Bf16F32Add<'a>,
}

/// Optional per-rank copy stream and ordering events for overlapping P2P partial-sum
/// copies with prefill compute on the rank's main stream (#955).
struct CopySide<'a> {
    // Drop `stream` (which drains) before destroying the ordering events it may reference.
    stream: crate::shared::memory::device::Stream<'a>,
    ready: Vec<crate::shared::memory::device::Event<'a>>,
    done: crate::shared::memory::device::Event<'a>,
}

/// Both ends of the exchange between ranks 0 and 1.
pub struct PeerExchange<'a> {
    library: &'a NativeLibrary,
    ranks: [RankDevice; 2],
    // Drop copy streams before `ends` so all in-flight copy-stream DMA/signals drain
    // before peer receive slots and control flags are freed.
    copy: Option<[CopySide<'a>; 2]>,
    ends: [End<'a>; 2],
    partial_ops: [Option<PartialOps<'a>>; 2],
    abort: Option<TerminalAbort<'a>>,
    decode_lane_bytes: usize,
    trace_name: Cell<&'static str>,
    host_ordinals: RefCell<Vec<[[u64; 2]; 2]>>,
}

/// Decode copies stay on SMs; wider transfers use the sender's copy engine.
fn validate_decode_extent(bytes: usize) -> Result<()> {
    ensure!(bytes > 0 && bytes % 16 == 0, "decode peer extent must contain aligned rows");
    Ok(())
}

/// Check both buffer ranges before submitting an F32-to-BF16 peer publication.
pub fn validate_narrow_partial(device: i32, src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
    dst_bf16: cuteafd_ffi::CuteafdDeviceBuffer, count: usize) -> Result<()> {
    let src_bytes = count.checked_mul(4).filter(|&b| b > 0).context("invalid F32 partial count")?;
    let dst_bytes = count.checked_mul(2).context("invalid BF16 partial count")?;
    ensure!(
        !src_f32.ptr.is_null()
            && !dst_bf16.ptr.is_null()
            && src_f32.device_id == device
            && dst_bf16.device_id == device
            && src_f32.bytes >= src_bytes
            && dst_bf16.bytes >= dst_bytes,
        "narrow_partial buffer device or extent mismatch"
    );
    let (s0, d0) = (src_f32.ptr as usize, dst_bf16.ptr as usize);
    let s1 = s0.checked_add(src_bytes).context("narrow_partial source overflow")?;
    let d1 = d0.checked_add(dst_bytes).context("narrow_partial destination overflow")?;
    ensure!(s1 <= d0 || d1 <= s0, "narrow_partial source and destination overlap");
    Ok(())
}

impl<'a> PeerExchange<'a> {
    /// Physical retained owners, never reconstructed from requested slot extents.
    pub fn allocation_buffers(&self) -> Vec<(usize, String, cuteafd_ffi::CuteafdDeviceBuffer)> {
        let mut out = Vec::new();
        for (rank, end) in self.ends.iter().enumerate() {
            for (slot, recv) in end.recv.iter().enumerate() {
                out.push((rank, format!("peer.recv.{slot}"), recv.buffer));
            }
            out.push((rank, "peer.control".into(), end.control.buffer));
            if let Some(progress) = &end.progress {
                out.push((rank, "peer.progress".into(), progress.buffer));
            }
            if let Some(abort) = &self.abort {
                out.push((rank, "peer.abort".into(), abort.sides[rank].word.buffer));
            }
        }
        out
    }

    /// Ordinary host backing retained by opt-in progress diagnostics.
    pub fn diagnostic_host_backing(&self) -> Result<Option<(u64, u64)>> {
        let ordinals = self.host_ordinals.try_borrow()?;
        if ordinals.capacity() == 0 { return Ok(None); }
        let bytes = ordinals.capacity().checked_mul(std::mem::size_of::<[[u64; 2]; 2]>())
            .context("peer diagnostic host backing overflow")?;
        Ok(Some((ordinals.as_ptr() as u64, u64::try_from(bytes)?)))
    }

    /// Enables peer access both ways and allocates `slots` zeroed receive
    /// buffers of `slot_bytes` and the control words on each rank; `ranks[0]`'s
    /// device must be current (and is again on return).
    pub fn new(
        library: &'a NativeLibrary,
        ranks: [RankDevice; 2],
        slots: usize,
        slot_bytes: usize,
        decode_lane_bytes: usize,
    ) -> Result<Self> {
        Self::new_sized(library, ranks, &vec![slot_bytes; slots], decode_lane_bytes)
    }

    fn new_sized(library: &'a NativeLibrary, ranks: [RankDevice; 2], sizes: &[usize], decode_lane_bytes: usize) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("peer-split");
        validate_decode_extent(decode_lane_bytes)?;
        let slots = sizes.len();
        validate_slot_sizes(ranks.map(|rank| rank.device), sizes)?;
        let diagnostics = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
        let storage = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(slots, *sizes.iter().max().context("empty peer slots")?, diagnostics)?;
        let end = |rank: usize| -> Result<(End<'a>, Option<PartialOps<'a>>)> {
            on_device(library, ranks[rank].device, || {
                library.cuda_enable_peer(ranks[1 - rank].device)?;
                // Lazy native module loading may synchronize behind an unmatched
                // peer wait. Force every registered helper before any wait exists.
                let started = std::time::Instant::now();
                library.tp2_native_initialize()?;
                tracing::info!(device = ranks[rank].device,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "TP2 native kernels loaded before peer waits");
                library.peer_exchange_initialize()?;
                if diagnostics { library.peer_diagnostic_initialize()?; }
                let partial_ops = match (
                    library.f32_bf16_narrow(),
                    library.bf16_f32_add(),
                ) {
                    (Ok(narrow), Ok(bf16_f32_add)) => {
                        Some(PartialOps { narrow, bf16_f32_add })
                    }
                    _ => None,
                };
                let zeroed = |bytes: usize| -> Result<DeviceAllocation<'a>> {
                    let allocation = DeviceAllocation::new(library, bytes.max(256), Tag::transport("shared/peer-split"))?;
                    library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
                    Ok(allocation)
                };
                Ok((End {
                    recv: sizes.iter()
                        .map(|&bytes| zeroed(bytes))
                        .collect::<Result<_>>()?,
                    control: zeroed(storage.control_bytes)?,
                    progress: if diagnostics { Some(zeroed(storage.progress_bytes)?) } else { None },
                }, partial_ops))
            })
        };
        let (end0, ops0) = end(0)?;
        let (end1, ops1) = end(1)?;
        Ok(Self {
            library,
            ranks,
            ends: [end0, end1],
            partial_ops: [ops0, ops1],
            abort: None,
            copy: None,
            decode_lane_bytes,
            trace_name: Cell::new("unnamed"),
            host_ordinals: RefCell::new(if diagnostics { vec![[[0; 2]; 2]; slots + 1] } else { Vec::new() }),
        })
    }

    /// Optional MiMo terminal ownership. Other families retain the legacy ABI.
    pub fn new_abortable(
        library: &'a NativeLibrary,
        ranks: [RankDevice; 2],
        slots: usize,
        slot_bytes: usize,
        decode_lane_bytes: usize,
    ) -> Result<Self> {
        Self::new_abortable_sized(library, ranks, &vec![slot_bytes; slots], decode_lane_bytes)
    }

    /// Receive extents are admitted per slot, including private decode slots.
    pub fn new_abortable_sized(library: &'a NativeLibrary, ranks: [RankDevice; 2], sizes: &[usize], decode_lane_bytes: usize) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("peer-split");
        validate_decode_extent(decode_lane_bytes)?;
        library.peer_abort_available()?;
        let mut exchange = Self::new_sized(library, ranks, sizes, decode_lane_bytes)?;
        let side = |rank: usize| {
            on_device(library, ranks[rank].device, || {
                let probe = |stage| crate::shared::inventory::startup_probe(
                    library, &[ranks[rank].device], stage, Default::default());
                probe("peer-abort-before-preload")?;
                library.peer_abort_initialize()?;
                if let Some(timeout) = crate::shared::fault::drop_push_wait_timeout() {
                    library.peer_wait_timeout_configure(timeout)?;
                }
                probe("peer-abort-after-preload")?;
                let word = DeviceAllocation::new(library, 256, Tag::transport("shared/peer-abort-word"))?;
                library.cuda_zero_bytes(word.buffer, word.buffer.bytes)?;
                probe("peer-abort-after-word")?;
                let stream = library.cuda_stream_create()?;
                probe("peer-abort-after-publisher-stream")?;
                Ok(AbortSide {
                    library,
                    device: ranks[rank].device,
                    word,
                    stream,
                })
            })
        };
        if crate::shared::stack_dump::enabled() {
            if let Some(probe) = library.peer_wait_timeout_probe() {
                crate::shared::stack_dump::watch_timeout_record(probe);
            }
        }
        exchange.abort = Some(TerminalAbort {
            sides: [side(0)?, side(1)?],
            state: Cell::new(TerminalState::Active),
        });
        Ok(exchange)
    }

    /// Startup-only pointer map for failure-only CUDA watchdog messages. Do
    /// not download control words or add synchronization to the exchange path.
    pub fn trace_identity(&self, name: &'static str) {
        self.trace_name.set(name);
        if self.ends[0].progress.is_none() { return }
        for rank in 0..2 {
            let end = &self.ends[rank];
            for flag in 0..=end.recv.len() {
                let abort = self.abort.as_ref().map(|a| a.sides[rank].word.buffer.ptr);
                tracing::info!(exchange = name, rank, device = self.ranks[rank].device,
                    stream = ?self.ranks[rank].stream, flag_index = flag,
                    direct = flag == end.recv.len(), flag = ?end.flag(flag),
                    send_state = ?end.send_state(flag), receive_state = ?end.recv_state(flag),
                    abort = ?abort, "peer wait watchdog pointer map");
            }
        }
    }

    fn diagnostic(&self, rank: usize, slot: usize, operation: &'static str) -> Option<PeerDiagnostic> {
        self.diagnostic_on(rank, slot, operation, self.stream(rank))
    }

    fn diagnostic_on(&self, rank: usize, slot: usize, operation: &'static str, stream: *mut c_void) -> Option<PeerDiagnostic> {
        let local = self.ends[rank].progress.as_ref()?;
        let peer = self.ends[1 - rank].progress.as_ref()?;
        let issue = PEER_ISSUE.fetch_add(1, Ordering::Relaxed);
        let op = usize::from(operation == "wait");
        let ordinal = {
            let mut ordinals = self.host_ordinals.borrow_mut();
            ordinals[slot][rank][op] += 1;
            ordinals[slot][rank][op]
        };
        // Graph replay retains issue/ordinal, but advances the actual device
        // sequence. Never label this host ordinal as a publication sequence.
        tracing::info!(exchange = self.trace_name.get(), plane = ?self.ends[0].control.buffer.ptr,
            rank, slot, operation, issue, host_ordinal = ordinal, seq = "device-runtime",
            stream = ?stream, "peer host issue begin");
        Some(PeerDiagnostic {
            local: local.buffer.ptr.cast(), peer: peer.buffer.ptr.cast(),
            local_control: self.ends[rank].control.buffer.ptr.cast(),
            peer_control: self.ends[1 - rank].control.buffer.ptr.cast(),
            issue, host_stream: stream as usize as u64,
            rank: rank as u32, slot: slot as u32, slots: (self.ends[rank].recv.len() + 1) as u32,
        })
    }

    fn diagnostic_return(&self, diagnostic: Option<PeerDiagnostic>, result: &Result<()>) {
        if let Some(d) = diagnostic {
            tracing::info!(exchange = self.trace_name.get(), issue = d.issue,
                rank = d.rank, slot = d.slot, stream = d.host_stream,
                ok = result.is_ok(), "peer host issue returned");
        }
    }

    pub fn terminal_state(&self) -> TerminalState {
        self.abort
            .as_ref()
            .map_or(TerminalState::Active, |abort| abort.state.get())
    }

    pub fn require_live(&self) -> Result<()> {
        let state = self.terminal_state();
        if state != TerminalState::Active {
            return Err(TerminalPeerError::Closed(state).into());
        }
        // A timed-out abortable wait skipped itself instead of faulting: this
        // exchange's sequences no longer match, so no further step may queue.
        if self.abort.is_some() { self.library.check_peer_wait_timeout()?; }
        Ok(())
    }

    /// Terminal only: publish both abort words before draining either compute
    /// stream. Idempotent: an exchange an earlier error path already aborted
    /// (or drained) succeeds without republishing, so the caller's teardown
    /// still drains. A failure requires the complete engine/native owners to be
    /// quarantined; this object must then never be dropped or reused.
    pub fn publish_abort(&self) -> Result<()> {
        let abort = self.abort.as_ref().ok_or(TerminalPeerError::NotAbortable)?;
        if !TerminalState::begin_abort(&abort.state)? { return Ok(()); }
        let mut failures = Vec::new();
        for (rank, side) in abort.sides.iter().enumerate() {
            // SAFETY: independent owned stream, preloaded publisher, persistent
            // word shared by every wait including both lanes and graph replay.
            if let Err(error) = self.on(rank, || unsafe {
                self.library
                    .peer_abort_publish(side.word.buffer.ptr.cast(), side.stream)
            }) {
                failures.push(format!("publish rank {rank}: {error:#}"));
            }
        }
        for (rank, side) in abort.sides.iter().enumerate() {
            // SAFETY: no compute dependency or wait is queued on this stream.
            if let Err(error) = self.on(rank, || unsafe {
                self.library.cuda_stream_synchronize(side.stream)
            }) {
                failures.push(format!("publish drain rank {rank}: {error:#}"));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            abort.state.set(TerminalState::Retained);
            Err(TerminalPeerError::Retain(failures.join("; ")).into())
        }
    }

    /// External QPs must quiesce while all owners remain live between abort
    /// publication and this compute drain. Only the full engine can prove all
    /// intake copies also drained and publish the final ownership state.
    pub fn drain_compute(&self) -> Result<()> {
        ensure!(
            self.terminal_state() == TerminalState::Aborting,
            "compute drain requires visible terminal abort words"
        );
        let mut failures = Vec::new();
        for rank in 0..2 {
            // SAFETY: abort words are visible; every graph/plane owner remains
            // live until the engine also drains the external intake streams.
            if let Err(error) = self.on(rank, || unsafe {
                self.library
                    .cuda_stream_synchronize(self.ranks[rank].stream)
            }) {
                failures.push(format!("compute drain rank {rank}: {error:#}"));
            }
        }
        if let Err(error) = self.drain_copy_streams() {
            failures.push(format!("copy drain: {error:#}"));
        }
        ensure!(
            failures.is_empty(),
            "terminal compute drainage failed: {}",
            failures.join("; ")
        );
        Ok(())
    }

    pub fn finish_terminal(&self, drained: bool) {
        if let Some(abort) = &self.abort {
            abort.state.set(if drained {
                TerminalState::Drained
            } else {
                TerminalState::Retained
            });
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn fault_fixture_control(&self, rank: usize) -> Result<Vec<u8>> {
        self.on(rank, || {
            let buffer = self.ends[rank].control.buffer;
            let mut bytes = vec![0; buffer.bytes];
            self.library.copy_d2h_quiescent(&mut bytes, buffer)?;
            Ok(bytes)
        })
    }

    /// External fixture cleanup only: publish the already-owned words without
    /// changing terminal state or allowing reuse, then drain the two streams.
    #[cfg(any(test, feature = "test-support"))]
    pub fn fault_fixture_external_drain(&self) -> Result<()> {
        self.library.terminal_fault_fixture_clear()?;
        let abort = self.abort.as_ref().context("fixture has no abort words")?;
        for (rank, side) in abort.sides.iter().enumerate() {
            self.on(rank, || {
                // SAFETY: live fixture word and independent publisher stream;
                // injection is cleared and no state/counters are rewritten.
                unsafe {
                    self.library
                        .peer_abort_publish(side.word.buffer.ptr.cast(), side.stream)?;
                    self.library.cuda_stream_synchronize(side.stream)
                }
            })?;
        }
        for rank in 0..2 {
            self.on(rank, || {
                // SAFETY: persistent abort word is visible; fixture owners live.
                unsafe {
                    self.library
                        .cuda_stream_synchronize(self.ranks[rank].stream)
                }
            })?;
        }
        Ok(())
    }

    /// Rank `rank`'s terminal abort word (None: a legacy, non-abortable
    /// exchange). Other exchanges on the same streams (the context exchange)
    /// spin on it too, so this exchange's publish/drain covers their waits;
    /// they must be dropped before this exchange.
    #[allow(dead_code)] // first used by K3's context executor
    pub fn abort_word(&self, rank: usize) -> Result<Option<*const u32>> {
        ensure!(rank < 2, "abort word of rank {rank}");
        Ok(self.abort.as_ref().map(|abort| abort.sides[rank].word.buffer.ptr.cast_const().cast()))
    }

    /// Startup check for exchanges sharing a full-grid cooperative producer.
    /// A different wait stream needs an explicit producer-event prerequisite
    /// instead (as the remote draft bridge enforces at every context wave).
    pub fn require_cooperative_producer_stream(&self, rank: usize, producer: RankDevice) -> Result<()> {
        ensure!(rank < 2, "invalid cooperative peer-wait rank {rank}");
        check_cooperative_wait_stream(self.ranks[rank], producer)
    }

    /// An independent waiter must join a retained event on the same device as
    /// its cooperative producer before submitting any resident exchange wait.
    pub fn require_cooperative_producer_event(&self,rank:usize,producer:RankDevice,
        event_device:i32,event:*mut c_void)->Result<()> {
        ensure!(rank<2,"invalid cooperative peer-wait rank {rank}");
        if self.require_cooperative_producer_stream(rank,producer).is_ok() { return Ok(()); }
        ensure!(self.device(rank)==producer.device && event_device==producer.device
            && !producer.stream.is_null() && !event.is_null(),
            "independent resident peer wait requires its cooperative producer event");
        Ok(())
    }

    pub fn stream(&self, rank: usize) -> *mut c_void {
        self.ranks[rank].stream
    }

    pub fn device(&self, rank: usize) -> i32 {
        self.ranks[rank].device
    }

    /// Runs `body` with rank `rank`'s device current.
    pub fn on<T>(&self, rank: usize, body: impl FnOnce() -> Result<T>) -> Result<T> {
        run_on_rank(self.library, self.ranks[rank], body)
    }

    /// Receive buffer `slot` of rank `rank`.
    pub fn recv(&self, rank: usize, slot: usize) -> Result<*mut c_void> {
        Ok(self.recv_buffer(rank, slot)?.ptr)
    }

    /// Admitted receive allocation, including its actual device and capacity.
    pub fn recv_buffer(&self, rank: usize, slot: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        Ok(self.ends.get(rank).with_context(|| format!("exchange rank {rank}"))?
            .recv.get(slot).with_context(|| format!("exchange slot {slot}"))?.buffer)
    }

    /// Bytes of each receive buffer.
    pub fn slot_bytes(&self) -> usize {
        self.ends[0].recv[0].buffer.bytes
    }

    /// Control index of `slot` ([`DIRECT`]: the one after the slots).
    fn flag_index(&self, slot: usize) -> Result<usize> {
        let slots = self.ends[0].recv.len();
        if slot == DIRECT {
            return Ok(slots);
        }
        ensure!(slot < slots, "exchange slot {slot} of {slots}");
        Ok(slot)
    }

    /// Queues on `from`'s stream: push `bytes` of `source` (rows final on that
    /// stream) into the other GPU's receive slot `slot` and publish that slot's
    /// next sequence.
    pub fn push(
        &self,
        from: usize,
        slot: usize,
        source: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        let capacity = self.ends.get(1 - from).and_then(|end| end.recv.get(slot))
            .context("peer receive slot")?.buffer.bytes;
        ensure!(bytes <= capacity, "push of {bytes} bytes past the {capacity}-byte exchange slot");
        self.push_to(from, slot, source, self.recv(1 - from, slot)?, bytes)
    }

    /// [`Self::push`] into any `destination` on the other GPU, signalling flag
    /// `slot` (usually [`DIRECT`]): the destination's reader waits on that flag.
    pub fn push_to(
        &self,
        from: usize,
        slot: usize,
        source: *const c_void,
        destination: *mut c_void,
        bytes: usize,
    ) -> Result<()> {
        self.require_live()?;
        crate::shared::stack_dump::progress();
        let flag = self.flag_index(slot)?;
        // Test-only (`shared::fault`): leave this push's matching wait without it.
        if crate::shared::fault::fire(crate::shared::fault::Site::DropPeerPush) { return Ok(()); }
        tracing::trace!(from, flag, bytes, "peer push");
        let (mine, theirs) = (&self.ends[from], &self.ends[1 - from]);
        let diagnostic = self.diagnostic(from, flag, "push");
        // SAFETY: peer access is enabled both ways (new); the source rows are final on
        // this stream and untouched until later work on it; the destination is a live
        // buffer of the other GPU that it reads only after its matching wait.
        let result = self.on(from, || unsafe {
            let bytes = if crate::shared::memory::device::sm_peer_copy_for(true, bytes, self.decode_lane_bytes) {
                bytes
            } else {
                let buffer = |ptr, device_id| cuteafd_ffi::CuteafdDeviceBuffer { ptr, bytes, device_id, flags: 0 };
                self.library.copy_d2d_async(buffer(destination, self.device(1 - from)),
                    buffer(source.cast_mut(), self.device(from)), bytes, self.stream(from))?;
                // Publication follows the copy on the same issuing stream.
                0
            };
            if let Some(d) = &diagnostic {
                return self.library.peer_push_signal_diagnostic(destination, source, bytes,
                    theirs.flag(flag), mine.send_state(flag), 0, self.stream(from), d);
            }
            self.library.peer_push_signal(
                destination,
                source,
                bytes,
                theirs.flag(flag),
                mine.send_state(flag),
                0,
                self.ranks[from].stream,
            )
        });
        self.diagnostic_return(diagnostic, &result);
        result
    }

    /// Push strided planes on the source rank's stream, then publish one
    /// sequence. As with `push_to`, the caller orders destination reuse after
    /// its previous consumer, not merely after the previous publication.
    pub fn push_planes(&self, from: usize, slot: usize, planes: &[cuteafd_ffi::peer_exchange::PeerPlane]) -> Result<()> {
        self.require_live()?;
        ensure!(from < 2, "peer plane source rank {from}");
        let flag = self.flag_index(slot)?;
        let (mine, theirs) = (&self.ends[from], &self.ends[1 - from]);
        let diagnostic = self.diagnostic(from, flag, "push_planes");
        // SAFETY: callers keep every plane live and immutable through the
        // source stream's copy; the destination reads only after its wait.
        let result = self.on(from, || unsafe {
            if let Some(d) = &diagnostic {
                return self.library.peer_push_planes_diagnostic(planes,
                    theirs.flag(flag), mine.send_state(flag), 0, self.stream(from), d);
            }
            self.library.peer_push_planes(planes,
                Some((theirs.flag(flag), mine.send_state(flag))), 0, self.stream(from))
        });
        self.diagnostic_return(diagnostic, &result);
        result
    }

    /// Publish completion of earlier work without copying payload bytes. This
    /// acknowledgement orders the peer's next write after this rank's reader.
    pub fn signal(&self, from: usize, slot: usize) -> Result<()> {
        ensure!(from < 2, "peer signal source rank {from}");
        self.push_to(from, slot, self.ends[from].control.buffer.ptr.cast_const(),
            self.ends[1 - from].control.buffer.ptr, 0)
    }

    /// Queues on `rank`'s stream: `out = bf16(a + b)` over `count` elements (the same
    /// bits whichever order the two partials come in).
    pub fn add(
        &self,
        rank: usize,
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        count: usize,
    ) -> Result<()> {
        // SAFETY: callers pass live, disjoint [count] BF16 buffers of rank `rank`'s GPU whose
        // producers are ordered before on its stream.
        self.on(rank, || unsafe {
            self.library
                .peer_add_bf16(a, b, out, count, self.ranks[rank].stream)
        })
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::add`].
    #[allow(clippy::too_many_arguments)]
    pub fn add_live(
        &self,
        rank: usize,
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        rows: usize,
        hidden: usize,
        live_rows_ptr: *const u32,
    ) -> Result<()> {
        self.on(rank, || unsafe {
            self.library.peer_add_bf16_live(
                a,
                b,
                out,
                rows,
                hidden,
                live_rows_ptr,
                self.ranks[rank].stream,
            )
        })
    }

    fn partial_ops(&self, rank: usize) -> Result<&PartialOps<'a>> {
        ensure!(rank < 2, "partial ops rank {rank}");
        self.partial_ops[rank]
            .as_ref()
            .context("PeerExchange partial narrow/reduce kernels unavailable in native library")
    }

    pub fn bf16_f32_add(&self, rank: usize) -> Result<&cuteafd_ffi::Bf16F32Add<'a>> {
        Ok(&self.partial_ops(rank)?.bf16_f32_add)
    }

    /// Narrow `count` F32 values into a disjoint BF16 buffer on `rank` and `stream`.
    pub fn narrow_partial_on(
        &self,
        rank: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        dst_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let ops = self.partial_ops(rank)?;
        validate_narrow_partial(self.device(rank), src_f32, dst_bf16, count)?;
        // SAFETY: validated distinct same-device buffers with live extents ordered on `stream`.
        self.on(rank, || unsafe { ops.narrow.launch(src_f32.ptr, dst_bf16.ptr, count, stream) })
    }

    /// [`Self::narrow_partial_on`] on `rank`'s exchange stream.
    pub fn narrow_partial(
        &self,
        rank: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        dst_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
    ) -> Result<()> {
        self.narrow_partial_on(rank, src_f32, dst_bf16, count, self.stream(rank))
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::narrow_partial_on`]: narrows only
    /// `min(rows, *live_rows_ptr) * width` F32 values into `dst_bf16` on `rank` and `stream`
    /// so inactive padded suffix rows are neither read nor converted. A null `live_rows_ptr`
    /// delegates to [`Self::narrow_partial_on`].
    #[allow(clippy::too_many_arguments)]
    pub fn narrow_partial_on_live(
        &self,
        rank: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        dst_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        rows: usize,
        width: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let count = rows.checked_mul(width).context("live F32 narrowing extent overflow")?;
        if live_rows_ptr.is_null() {
            return self.narrow_partial_on(rank, src_f32, dst_bf16, count, stream);
        }
        ensure!(live_rows_ptr as usize % 4 == 0, "unaligned live_rows_ptr for partial narrow");
        let ops = self.partial_ops(rank)?;
        validate_narrow_partial(self.device(rank), src_f32, dst_bf16, count)?;
        // SAFETY: validated distinct same-device buffers with live extents ordered on `stream`;
        // caller keeps `live_rows_ptr` valid through every graph replay.
        self.on(rank, || unsafe {
            ops.narrow.launch_live(src_f32.ptr.cast_const(), dst_bf16.ptr, rows, width, live_rows_ptr, stream)
        })
    }

    /// Push `count` partial-sum elements on `from`'s exchange stream into the peer's `slot`.
    /// Always narrows `src_f32` once into `narrow_bf16` and sends `count * 2` bytes on the wire.
    pub fn push_partial(
        &self,
        from: usize,
        slot: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        narrow_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
    ) -> Result<()> {
        self.narrow_partial(from, src_f32, narrow_bf16, count)?;
        self.push(from, slot, narrow_bf16.ptr, count.checked_mul(2).context("BF16 partial bytes overflow")?)
    }

    /// [`Self::push_partial`] targeting an explicit `destination` on the peer GPU.
    pub fn push_partial_to(
        &self,
        from: usize,
        slot: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        narrow_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        destination: *mut c_void,
        count: usize,
    ) -> Result<()> {
        self.narrow_partial(from, src_f32, narrow_bf16, count)?;
        self.push_to(
            from,
            slot,
            narrow_bf16.ptr,
            destination,
            count.checked_mul(2).context("BF16 partial bytes overflow")?,
        )
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push_partial_to`]: runs live-aware
    /// F32->BF16 narrowing bounded by `*live_rows_ptr` (skipping padded F32 rows), then
    /// issues the capture-safe fixed-size peer transfer of `rows * width * 2` bytes to
    /// `destination`. A null `live_rows_ptr` delegates to [`Self::push_partial_to`].
    #[allow(clippy::too_many_arguments)]
    pub fn push_partial_to_live(
        &self,
        from: usize,
        slot: usize,
        src_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        narrow_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        destination: *mut c_void,
        rows: usize,
        width: usize,
        live_rows_ptr: *const u32,
    ) -> Result<()> {
        let count = rows.checked_mul(width).context("live BF16 partial extent overflow")?;
        if live_rows_ptr.is_null() {
            return self.push_partial_to(from, slot, src_f32, narrow_bf16, destination, count);
        }
        self.narrow_partial_on_live(from, src_f32, narrow_bf16, rows, width, live_rows_ptr, self.stream(from))?;
        self.push_to(
            from,
            slot,
            narrow_bf16.ptr,
            destination,
            count.checked_mul(2).context("BF16 partial bytes overflow")?,
        )
    }

    /// Accumulate BF16 wire partials `local_bf16` and `peer_ptr` in physical rank
    /// order (rank 0 then rank 1) into F32 `sum_f32` on `rank` and `stream`.
    pub fn reduce_partial_on(
        &self,
        rank: usize,
        local_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        peer_ptr: *const c_void,
        sum_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let ops = self.partial_ops(rank)?;
        let bytes = count.checked_mul(2).filter(|&b| b > 0).context("invalid partial reduction count")?;
        let sum_bytes = count.checked_mul(4).context("partial F32 sum overflow")?;
        let device = self.device(rank);
        ensure!(
            !local_bf16.ptr.is_null()
                && !peer_ptr.is_null()
                && !sum_f32.ptr.is_null()
                && local_bf16.device_id == device
                && sum_f32.device_id == device
                && local_bf16.bytes >= bytes
                && sum_f32.bytes >= sum_bytes,
            "reduce_partial buffer device or extent mismatch"
        );
        let peer = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: peer_ptr.cast_mut(),
            bytes,
            device_id: device,
            flags: 0,
        };
        let (rank0, rank1) = if rank == 0 { (local_bf16, peer) } else { (peer, local_bf16) };
        // SAFETY: peer wait ordered `peer_ptr`; `sum_f32` is disjoint from inputs on `stream`.
        self.on(rank, || unsafe { ops.bf16_f32_add.launch(rank0, rank1, sum_f32, count, stream) })
    }

    /// [`Self::reduce_partial_on`] followed by a single RNE narrow into `output_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_partial_narrow_on(
        &self,
        rank: usize,
        local_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        peer_ptr: *const c_void,
        sum_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        output_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.reduce_partial_on(rank, local_bf16, peer_ptr, sum_f32, count, stream)?;
        self.narrow_partial_on(rank, sum_f32, output_bf16, count, stream)
    }

    /// Zero-waste [`Self::reduce_partial_narrow_on`] (#309) over `rows` x `width` elements:
    /// the same rank-ordered BF16 widening add and one RNE narrow, bounded by `*live_rows_ptr`
    /// (`rows` is the bucket). A null `live_rows_ptr` is [`Self::reduce_partial_narrow_on`].
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // Bound by the family bucket rollouts (#300 W1/W2).
    pub fn reduce_partial_narrow_on_live(
        &self,
        rank: usize,
        local_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        peer_ptr: *const c_void,
        sum_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        output_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        rows: usize,
        width: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let count = rows.checked_mul(width).context("partial reduction extent overflow")?;
        if live_rows_ptr.is_null() {
            return self.reduce_partial_narrow_on(rank, local_bf16, peer_ptr, sum_f32, output_bf16, count, stream);
        }
        ensure!(live_rows_ptr as usize % 4 == 0, "unaligned live_rows_ptr for partial reduction");
        let ops = self.partial_ops(rank)?;
        let bytes = count.checked_mul(2).filter(|&b| b > 0).context("invalid partial reduction count")?;
        let device = self.device(rank);
        ensure!(
            !local_bf16.ptr.is_null() && !peer_ptr.is_null() && local_bf16.device_id == device
                && local_bf16.bytes >= bytes,
            "reduce_partial buffer device or extent mismatch"
        );
        validate_narrow_partial(device, sum_f32, output_bf16, count)?;
        let peer = cuteafd_ffi::CuteafdDeviceBuffer { ptr: peer_ptr.cast_mut(), bytes, device_id: device, flags: 0 };
        let (rank0, rank1) = if rank == 0 { (local_bf16, peer) } else { (peer, local_bf16) };
        // SAFETY: peer wait ordered `peer_ptr`; `sum_f32` and `output_bf16` are disjoint from the
        // inputs on `stream`; the caller keeps `live_rows_ptr` valid through every replay.
        self.on(rank, || unsafe {
            ops.bf16_f32_add.launch_live(rank0, rank1, sum_f32, rows, width, live_rows_ptr, stream)?;
            ops.narrow.launch_live(sum_f32.ptr.cast_const(), output_bf16.ptr, rows, width, live_rows_ptr, stream)
        })
    }

    /// [`Self::reduce_partial_narrow_on`] on `rank`'s exchange stream.
    pub fn reduce_partial_narrow(
        &self,
        rank: usize,
        local_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        peer_ptr: *const c_void,
        sum_f32: cuteafd_ffi::CuteafdDeviceBuffer,
        output_bf16: cuteafd_ffi::CuteafdDeviceBuffer,
        count: usize,
    ) -> Result<()> {
        self.reduce_partial_narrow_on(rank, local_bf16, peer_ptr, sum_f32, output_bf16, count, self.stream(rank))
    }

    /// Queues on `at`'s stream: wait for the other GPU's next push on flag `slot`.
    pub fn wait(&self, at: usize, slot: usize) -> Result<()> {
        self.require_live()?;
        crate::shared::stack_dump::progress();
        let flag = self.flag_index(slot)?;
        tracing::trace!(at, flag, "peer wait");
        let end = &self.ends[at];
        let diagnostic = self.diagnostic(at, flag, "wait");
        // SAFETY: the flag and state are this GPU's control words; every wait is matched by a
        // push the host queues before it waits on either stream.
        let result = self.on(at, || unsafe {
            if let Some(d) = &diagnostic {
                let aborted = self.abort.as_ref().map_or(std::ptr::null(),
                    |a| a.sides[at].word.buffer.ptr.cast_const().cast());
                return self.library.peer_wait_diagnostic(end.flag(flag), end.recv_state(flag),
                    aborted, self.stream(at), d);
            }
            match &self.abort {
                Some(abort) => self.library.peer_wait_abortable(
                    end.flag(flag),
                    end.recv_state(flag),
                    abort.sides[at].word.buffer.ptr.cast(),
                    self.ranks[at].stream,
                ),
                None => self.library.peer_wait(
                    end.flag(flag),
                    end.recv_state(flag),
                    self.ranks[at].stream,
                ),
            }
        });
        self.diagnostic_return(diagnostic, &result);
        result
    }

    /// Attach a dedicated per-rank copy stream and `max_blocks` producer-ready events
    /// (plus one copy-done event) per rank for overlapping prefill partial-sum copies
    /// with compute on the main streams (#955). Allocates zero device buffers.
    pub fn with_copy_streams(mut self, max_blocks: usize) -> Result<Self> {
        use crate::shared::memory::device::{Device, Event, Stream};
        ensure!(max_blocks > 0, "copy streams require at least one block ready event");
        let make = |rank: usize| -> Result<CopySide<'a>> {
            let device = Device { library: self.library, id: self.ranks[rank].device };
            let stream = Stream::new_named(device, "shared/peer-split-copy")?;
            let ready = (0..max_blocks).map(|_| Event::new(device)).collect::<Result<Vec<_>>>()?;
            let done = Event::new(device)?;
            Ok(CopySide { ready, done, stream })
        };
        self.copy = Some([make(0)?, make(1)?]);
        Ok(self)
    }

    /// Rank `rank`'s dedicated copy stream, when attached via [`Self::with_copy_streams`].
    pub fn copy_stream(&self, rank: usize) -> Option<*mut c_void> {
        self.copy.as_ref().and_then(|sides| sides.get(rank)).map(|side| side.stream.raw)
    }

    /// Raw handles of all copy-stream ordering events (`ready` + `done`) across both ranks,
    /// for recording copy-stream synchronization edges in CPU ordering tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn copy_events(&self) -> Vec<usize> {
        let Some(sides) = &self.copy else { return Vec::new(); };
        sides.iter()
            .flat_map(|side| side.ready.iter().map(|e| e.raw as usize).chain([side.done.raw as usize]))
            .collect()
    }

    /// Synchronize both dedicated copy streams when attached.
    pub fn drain_copy_streams(&self) -> Result<()> {
        let Some(sides) = &self.copy else { return Ok(()); };
        let mut failures = Vec::new();
        for (rank, side) in sides.iter().enumerate() {
            if let Err(error) = side.stream.drain() {
                failures.push(format!("copy stream rank {rank}: {error:#}"));
            }
        }
        ensure!(failures.is_empty(), "{}", failures.join("; "));
        Ok(())
    }

    fn copy_side(&self, rank: usize) -> Result<&CopySide<'a>> {
        ensure!(rank < 2, "copy stream rank {rank} out of range");
        self.copy.as_ref().context("PeerExchange copy streams not enabled").map(|sides| &sides[rank])
    }

    /// Records producer-ready event `block` on rank `from`'s main compute stream so the
    /// copy stream can begin reading that block's partial sum as soon as it completes.
    pub fn record_copy_ready(&self, from: usize, block: usize) -> Result<()> {
        self.require_live()?;
        let side = self.copy_side(from)?;
        let event = side.ready.get(block).with_context(|| format!("copy ready event {block} out of range"))?;
        // SAFETY: owned ordering event on `from`'s device, recorded on `from`'s main stream.
        self.on(from, || unsafe { self.library.cuda_event_record(event.raw, self.ranks[from].stream) })
    }

    /// Queues on rank `from`'s dedicated copy stream: optionally wait for producer-ready
    /// event `ready_block`, copy `bytes` of `source` into the peer's receive slot `slot`
    /// at `slot_byte_offset`, and publish `slot`'s next monotonic sequence on the copy stream.
    ///
    /// Callers must call [`Self::record_copy_done`] after the last block of an overlapped
    /// phase and [`Self::wait_copy_done`] on the main stream before reusing `source` or
    /// issuing a main-stream push on the same `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_slice_on_copy_stream(
        &self,
        from: usize,
        slot: usize,
        source: *const c_void,
        slot_byte_offset: usize,
        bytes: usize,
        ready_block: Option<usize>,
    ) -> Result<()> {
        self.require_live()?;
        ensure!(from < 2, "copy stream source rank {from}");
        ensure!(slot != DIRECT, "copy-stream slice push targets a receive slot");
        ensure!(bytes > 0, "copy-stream slice push must copy nonzero bytes");
        let side = self.copy_side(from)?;
        let recv_buf = self.ends[1 - from].recv.get(slot).context("peer receive slot")?.buffer;
        let end = slot_byte_offset.checked_add(bytes).context("copy-stream slice offset overflow")?;
        ensure!(end <= recv_buf.bytes,
            "copy-stream slice [{slot_byte_offset}..{end}) exceeds {}-byte receive slot {slot}",
            recv_buf.bytes);
        let ready_event = ready_block.map(|block| {
            side.ready.get(block).with_context(|| format!("copy ready event {block} out of range"))
        }).transpose()?;
        crate::shared::stack_dump::progress();
        let flag = self.flag_index(slot)?;
        if crate::shared::fault::fire(crate::shared::fault::Site::DropPeerPush) { return Ok(()); }
        let destination = recv_buf.ptr.wrapping_byte_add(slot_byte_offset);
        let stream = side.stream.raw;
        tracing::trace!(from, flag, slot_byte_offset, bytes, ?ready_block, "peer copy-stream slice push");
        let (mine, theirs) = (&self.ends[from], &self.ends[1 - from]);
        let diagnostic = self.diagnostic_on(from, flag, "push_copy", stream);
        // SAFETY: peer access is enabled both ways; when `ready_event` is supplied, the
        // wait orders the copy after the main stream's block producer; the destination
        // slice lies within the peer's receive slot and is read only after its wait.
        let result = self.on(from, || unsafe {
            if let Some(event) = ready_event {
                self.library.cuda_stream_wait_event(stream, event.raw)?;
            }
            let sm_bytes = if crate::shared::memory::device::sm_peer_copy_for(true, bytes, self.decode_lane_bytes) {
                bytes
            } else {
                let buffer = |ptr, device_id| cuteafd_ffi::CuteafdDeviceBuffer { ptr, bytes, device_id, flags: 0 };
                self.library.copy_d2d_async(buffer(destination, self.device(1 - from)),
                    buffer(source.cast_mut(), self.device(from)), bytes, stream)?;
                0
            };
            if let Some(d) = &diagnostic {
                return self.library.peer_push_signal_diagnostic(destination, source, sm_bytes,
                    theirs.flag(flag), mine.send_state(flag), 0, stream, d);
            }
            self.library.peer_push_signal(
                destination,
                source,
                sm_bytes,
                theirs.flag(flag),
                mine.send_state(flag),
                0,
                stream,
            )
        });
        self.diagnostic_return(diagnostic, &result);
        result
    }

    /// Records the copy-done event on rank `from`'s copy stream after its last slice push.
    pub fn record_copy_done(&self, from: usize) -> Result<()> {
        self.require_live()?;
        let side = self.copy_side(from)?;
        // SAFETY: owned ordering event on `from`'s device, recorded on `from`'s copy stream.
        self.on(from, || unsafe { self.library.cuda_event_record(side.done.raw, side.stream.raw) })
    }

    /// Orders rank `rank`'s main compute stream after the latest [`Self::record_copy_done`]
    /// on `rank`'s copy stream, so subsequent writes to the local send buffer or main-stream
    /// pushes on the same slot cannot race with in-flight copy-stream operations.
    pub fn wait_copy_done(&self, rank: usize) -> Result<()> {
        self.require_live()?;
        let side = self.copy_side(rank)?;
        // SAFETY: owned ordering event on `rank`'s device, waited on by `rank`'s main stream.
        self.on(rank, || unsafe { self.library.cuda_stream_wait_event(self.ranks[rank].stream, side.done.raw) })
    }

    /// Holds `rank`'s CUDA device current across a synchronous batch of stream ops on that rank,
    /// avoiding per-op `cudaGetDevice`/`cudaSetDevice` calls. Restores the caller's device on drop.
    pub fn batch(&self, rank: usize) -> Result<RankBatch<'_, 'a>> {
        self.require_live()?;
        ensure!(rank < 2, "exchange rank {rank} out of range");
        let active = ActiveRankBatchGuard::acquire()?;
        let scope = crate::shared::memory::device::Device {
            library: self.library,
            id: self.ranks[rank].device,
        }.enter()?;
        Ok(RankBatch {
            exchange: self,
            rank,
            _scope: scope,
            _active: active,
            _not_send: std::marker::PhantomData,
        })
    }
}

thread_local! {
    static ACTIVE_RANK_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct ActiveRankBatchGuard;

impl ActiveRankBatchGuard {
    fn acquire() -> Result<Self> {
        let already = ACTIVE_RANK_BATCH.with(|active| {
            let was = active.get();
            if !was {
                active.set(true);
            }
            was
        });
        ensure!(!already, "overlapping PeerExchange::batch guards on the same thread are forbidden");
        Ok(Self)
    }
}

impl Drop for ActiveRankBatchGuard {
    fn drop(&mut self) {
        ACTIVE_RANK_BATCH.with(|active| active.set(false));
    }
}

/// Synchronous, thread-local guard holding one exchange rank's CUDA device current for a batch
/// of `PeerExchange` launches on that rank. Never hold across an `.await` or yield point.
pub struct RankBatch<'e, 'a> {
    exchange: &'e PeerExchange<'a>,
    rank: usize,
    _scope: crate::shared::memory::device::DeviceScope<'a>,
    _active: ActiveRankBatchGuard,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl<'e, 'a> RankBatch<'e, 'a> {
    /// Queues on this rank's stream: push `bytes` of `source` into the peer's receive `slot`.
    pub fn push(&self, slot: usize, source: *const c_void, bytes: usize) -> Result<()> {
        let capacity = self.exchange.ends.get(1 - self.rank).and_then(|end| end.recv.get(slot))
            .context("peer receive slot")?.buffer.bytes;
        ensure!(bytes <= capacity, "push of {bytes} bytes past the {capacity}-byte exchange slot");
        self.push_to(slot, source, self.exchange.recv(1 - self.rank, slot)?, bytes)
    }

    /// Queues on this rank's stream: push `bytes` of `source` into `destination` on the peer.
    pub fn push_to(&self, slot: usize, source: *const c_void, destination: *mut c_void, bytes: usize) -> Result<()> {
        let ex = self.exchange;
        let from = self.rank;
        ex.require_live()?;
        crate::shared::stack_dump::progress();
        let flag = ex.flag_index(slot)?;
        if crate::shared::fault::fire(crate::shared::fault::Site::DropPeerPush) { return Ok(()); }
        tracing::trace!(from, flag, bytes, "peer push");
        let (mine, theirs) = (&ex.ends[from], &ex.ends[1 - from]);
        let diagnostic = ex.diagnostic(from, flag, "push");
        // SAFETY: `self._scope` holds `from`'s device current; peer access and caller ordering match `PeerExchange::push_to`.
        let result = unsafe {
            let bytes = if crate::shared::memory::device::sm_peer_copy_for(true, bytes, ex.decode_lane_bytes) {
                bytes
            } else {
                let buffer = |ptr, device_id| cuteafd_ffi::CuteafdDeviceBuffer { ptr, bytes, device_id, flags: 0 };
                ex.library.copy_d2d_async(buffer(destination, ex.device(1 - from)),
                    buffer(source.cast_mut(), ex.device(from)), bytes, ex.stream(from))?;
                0
            };
            if let Some(d) = &diagnostic {
                ex.library.peer_push_signal_diagnostic(destination, source, bytes,
                    theirs.flag(flag), mine.send_state(flag), 0, ex.stream(from), d)
            } else {
                ex.library.peer_push_signal(
                    destination, source, bytes, theirs.flag(flag), mine.send_state(flag), 0, ex.ranks[from].stream,
                )
            }
        };
        ex.diagnostic_return(diagnostic, &result);
        result
    }

    /// Publish completion of earlier work without copying payload bytes.
    pub fn signal(&self, slot: usize) -> Result<()> {
        let ex = self.exchange;
        self.push_to(slot, ex.ends[self.rank].control.buffer.ptr.cast_const(),
            ex.ends[1 - self.rank].control.buffer.ptr, 0)
    }

    /// Queues on this rank's stream: `out = bf16(a + b)` over `count` elements.
    pub fn add(&self, a: *const c_void, b: *const c_void, out: *mut c_void, count: usize) -> Result<()> {
        let ex = self.exchange;
        // SAFETY: `self._scope` holds `self.rank`'s device current; callers pass live disjoint buffers on its stream.
        unsafe { ex.library.peer_add_bf16(a, b, out, count, ex.ranks[self.rank].stream) }
    }

    /// Queues on this rank's stream: wait for the peer's next push on flag `slot`.
    pub fn wait(&self, slot: usize) -> Result<()> {
        let ex = self.exchange;
        let at = self.rank;
        ex.require_live()?;
        crate::shared::stack_dump::progress();
        let flag = ex.flag_index(slot)?;
        tracing::trace!(at, flag, "peer wait");
        let end = &ex.ends[at];
        let diagnostic = ex.diagnostic(at, flag, "wait");
        // SAFETY: `self._scope` holds `at`'s device current; matching push was queued earlier on the host.
        let result = unsafe {
            if let Some(d) = &diagnostic {
                let aborted = ex.abort.as_ref().map_or(std::ptr::null(),
                    |a| a.sides[at].word.buffer.ptr.cast_const().cast());
                ex.library.peer_wait_diagnostic(end.flag(flag), end.recv_state(flag),
                    aborted, ex.stream(at), d)
            } else {
                match &ex.abort {
                    Some(abort) => ex.library.peer_wait_abortable(
                        end.flag(flag), end.recv_state(flag),
                        abort.sides[at].word.buffer.ptr.cast(), ex.ranks[at].stream,
                    ),
                    None => ex.library.peer_wait(end.flag(flag), end.recv_state(flag), ex.ranks[at].stream),
                }
            }
        };
        ex.diagnostic_return(diagnostic, &result);
        result
    }
}

/// How a head split slices a 2-D weight: by output rows or by input columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Rows,
    Cols,
}

/// `part` of `ranks` equal slices of a row-major `[rows, cols]` tensor of
/// `elem`-byte elements along `axis`, as contiguous bytes.
pub fn slice_2d(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    elem: usize,
    axis: Axis,
    part: usize,
    ranks: usize,
) -> Vec<u8> {
    match axis {
        Axis::Rows => {
            let n = rows / ranks;
            bytes[part * n * cols * elem..(part + 1) * n * cols * elem].to_vec()
        }
        Axis::Cols => {
            let n = cols / ranks;
            let mut out = Vec::with_capacity(rows * n * elem);
            for row in bytes.chunks_exact(cols * elem) {
                out.extend_from_slice(&row[part * n * elem..(part + 1) * n * elem]);
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn rank_callback_restores_remote_ambient_device_on_error_and_unwind() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        library.cuda_set_device(1)?;
        let target = RankDevice { device: 0, stream: std::ptr::null_mut() };
        let remote = RankDevice { device: 1, stream: std::ptr::null_mut() };
        assert_eq!(on_device(&library, target.device, || library.cuda_get_device())?, 0);
        assert_eq!(library.cuda_get_device()?, 1);
        assert_eq!(on_device(&library, remote.device, || library.cuda_get_device())?, 1);
        assert_eq!(library.cuda_get_device()?, 1);
        let result: Result<()> = run_on_rank(&library, target, || {
            assert_eq!(library.cuda_get_device()?, 0);
            assert_eq!(run_on_rank(&library, remote, || library.cuda_get_device())?, 1);
            assert_eq!(library.cuda_get_device()?, 0);
            anyhow::bail!("injected callback failure")
        });
        assert!(result.is_err());
        assert_eq!(library.cuda_get_device()?, 1);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = run_on_rank(&library, target, || panic!("injected callback unwind"));
        }));
        assert!(panic.is_err());
        assert_eq!(library.cuda_get_device()?, 1);
        Ok(())
    }

    #[test]
    fn decode_extent_validation_and_copy_boundary() {
        for invalid in [0, 1, 17, usize::MAX] { assert!(validate_decode_extent(invalid).is_err()); }
        let decode = 64 * 6144 * 2;
        assert!(validate_decode_extent(decode).is_ok());
        for bytes in [16, decode - 16, decode] {
            assert!(crate::shared::memory::device::sm_peer_copy_for(true, bytes, decode));
        }
        assert!(!crate::shared::memory::device::sm_peer_copy_for(true, decode + 16, decode));
    }

    #[test]
    fn invalid_slot_sizes_name_the_slot_and_extent() {
        for bytes in [0, 17] {
            let error = validate_slot_sizes([0, 1], &[256, bytes]).unwrap_err().to_string();
            assert!(error.contains("slot 1") && error.contains(&format!("{bytes} bytes")), "{error}");
        }
        assert!(validate_slot_sizes([0, 0], &[256]).unwrap_err().to_string().contains("devices 0 and 0"));
        assert!(validate_slot_sizes([0, 1], &[]).is_err());
        assert!(validate_slot_sizes([0, 1], &[16, 256, 1024]).is_ok());
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn heterogeneous_slots_keep_decode_and_prefill_extents_separate() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let ranks = [RankDevice { device: 0, stream: std::ptr::null_mut() },
            RankDevice { device: 1, stream: std::ptr::null_mut() }];
        let sizes = [256, 256, 1024, 1024, 1024];
        let exchange = PeerExchange::new_sized(&library, ranks, &sizes, 256)?;
        for rank in 0..2 {
            for (slot, &bytes) in sizes.iter().enumerate() {
                assert_eq!(exchange.ends[rank].recv[slot].buffer.bytes, bytes);
                for other in 0..sizes.len() {
                    assert_eq!(exchange.recv(rank, slot)? == exchange.recv(rank, other)?, slot == other);
                }
            }
        }
        let source = DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST)?;
        assert!(exchange.push(0, 0, source.buffer.ptr, 272).is_err());
        assert!(exchange.push(0, sizes.len(), source.buffer.ptr, 16).is_err());
        assert!(PeerExchange::new_sized(&library, ranks, &[0], 256).is_err());
        assert!(PeerExchange::new_sized(&library, ranks, &[17], 256).is_err());
        Ok(())
    }

    #[test]
    fn sender_stream_wide_push_uses_p2p_d2d_entry_point() {
        let source = include_str!("peer_split.rs");
        let push = source.split("    pub fn push_to(").nth(1).unwrap()
            .split("    /// Push strided planes").next().unwrap();
        assert!(push.contains("self.on(from, || unsafe"));
        assert!(push.contains("self.library.copy_d2d_async(buffer(destination, self.device(1 - from)),"));
        assert!(!push.contains("copy_peer_async"));
        assert!(push.contains("buffer(source.cast_mut(), self.device(from)), bytes, self.stream(from))?"));
        assert!(push.find("copy_d2d_async").unwrap() < push.find("peer_push_signal(").unwrap());
    }

    #[test]
    fn push_partial_to_live_validates_live_ptr_and_fails_closed_without_live_narrow_abi() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let ranks = [
            RankDevice { device: 0, stream: std::ptr::null_mut() },
            RankDevice { device: 1, stream: std::ptr::null_mut() },
        ];
        let exchange = PeerExchange::new_sized(&library, ranks, &[256], 256)?;
        let src_f32 = DeviceAllocation::new(&library, 4 * 8 * 4, crate::shared::memory::TEST)?;
        let narrow_bf16 = DeviceAllocation::new(&library, 4 * 8 * 2, crate::shared::memory::TEST)?;
        let dst = exchange.recv(1, 0)?;

        // Unaligned live_rows_ptr is rejected before touching any device op.
        let unaligned = 1usize as *const u32;
        let err = exchange
            .push_partial_to_live(0, 0, src_f32.buffer, narrow_bf16.buffer, dst, 4, 8, unaligned)
            .unwrap_err();
        assert!(err.to_string().contains("unaligned live_rows_ptr"), "{err:#}");

        // Extent overflow is rejected before launching.
        let live_word = 2u32;
        assert!(exchange
            .push_partial_to_live(0, 0, src_f32.buffer, narrow_bf16.buffer, dst, usize::MAX, 8, &live_word)
            .is_err());

        // Non-null live_rows_ptr requires cuteafd_load_narrow_f32_bf16_live (never falls back to
        // full-bucket narrowing when the live ABI symbol is missing).
        let err = exchange
            .push_partial_to_live(0, 0, src_f32.buffer, narrow_bf16.buffer, dst, 4, 8, &live_word)
            .unwrap_err();
        assert!(err.to_string().contains("cuteafd_load_narrow_f32_bf16_live"), "{err:#}");

        // Null live_rows_ptr delegates to exact-row push_partial_to cleanly.
        exchange.push_partial_to_live(0, 0, src_f32.buffer, narrow_bf16.buffer, dst, 4, 8, std::ptr::null())?;

        // Structural contract: live narrow precedes the fixed-size peer transfer.
        let source = include_str!("peer_split.rs");
        let body = source
            .split("    pub fn push_partial_to_live(")
            .nth(1)
            .unwrap()
            .split("    /// Accumulate BF16 wire partials")
            .next()
            .unwrap();
        assert!(body.find("self.narrow_partial_on_live(").unwrap() < body.find("self.push_to(").unwrap());
        Ok(())
    }

    #[test]
    fn rank_batch_executes_ops_and_restores_device_on_error_and_unwind() -> Result<()> {
        use crate::shared::memory::device::{Device, Stream};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let ranks = [
            RankDevice { device: 0, stream: streams[0].raw },
            RankDevice { device: 1, stream: streams[1].raw },
        ];
        let exchange = PeerExchange::new_sized(&library, ranks, &[256], 256)?;
        let other_exchange = PeerExchange::new_sized(&library, ranks, &[256], 256)?;
        let src = devices[0].run(|| DeviceAllocation::new(&library, 64, crate::shared::memory::TEST))?;
        let peer_dst = devices[1].run(|| DeviceAllocation::new(&library, 64, crate::shared::memory::TEST))?;
        let peer_out = devices[1].run(|| DeviceAllocation::new(&library, 64, crate::shared::memory::TEST))?;

        library.cuda_set_device(1)?;
        assert!(exchange.batch(2).is_err());
        assert_eq!(library.cuda_get_device()?, 1);

        {
            let lead = exchange.batch(0)?;
            assert_eq!(library.cuda_get_device()?, 0);
            // Overlapping batches (same or different PeerExchange) must fail without clobbering device 0.
            assert!(exchange.batch(1).is_err());
            assert_eq!(library.cuda_get_device()?, 0);
            assert!(other_exchange.batch(1).is_err());
            assert_eq!(library.cuda_get_device()?, 0);
            lead.push(0, src.buffer.ptr, 64)?;
            lead.signal(DIRECT)?;
        }
        assert_eq!(library.cuda_get_device()?, 1);

        let err: Result<()> = (|| {
            let _lead = exchange.batch(0)?;
            assert_eq!(library.cuda_get_device()?, 0);
            anyhow::bail!("injected batch error")
        })();
        assert!(err.is_err());
        assert_eq!(library.cuda_get_device()?, 1);

        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let lead = exchange.batch(0).unwrap();
            assert_eq!(library.cuda_get_device().unwrap(), 0);
            let _ = &lead;
            panic!("injected batch unwind");
        }));
        assert!(panic.is_err());
        assert_eq!(library.cuda_get_device()?, 1);

        {
            let peer = exchange.batch(1)?;
            assert_eq!(library.cuda_get_device()?, 1);
            peer.wait(0)?;
            peer.add(peer_dst.buffer.ptr, exchange.recv(1, 0)?, peer_out.buffer.ptr, 32)?;
            peer.wait(DIRECT)?;
        }
        assert_eq!(library.cuda_get_device()?, 1);
        for rank in 0..2 {
            // SAFETY: fixture streams are valid handles for the peer ordering model.
            unsafe { library.cuda_stream_synchronize(exchange.stream(rank))?; }
        }
        fixture.forget_peer_operations(&library)?;
        drop((other_exchange, exchange, src, peer_dst, peer_out, streams));
        assert_eq!(fixture.mapped_bytes(&library)?, 0);
        Ok(())
    }

    #[test]
    fn peer_scopes_restore_the_caller_instead_of_a_fixed_home() {
        let source = include_str!("peer_split.rs");
        let helper = source.split("pub fn on_device<T>").nth(1).unwrap()
            .split("/// One GPU's end").next().unwrap();
        assert!(helper.contains("Device { library, id: device }.run(body)"));
        assert!(!helper.contains("home"));
        let mimo = crate::shared::source_paths::read_family_source("mimo_v2", "engine.rs");
        let rank_scope = mimo.split("pub fn on<T>").nth(1).unwrap()
            .split("pub fn is_terminal").next().unwrap();
        assert!(rank_scope.contains("Device { library: self.library, id: device }.run(body)"));
        assert!(!rank_scope.contains("cuda_set_device"));
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
    fn peer_scopes_preserve_terminal_device_for_blocking_stream_waits() -> Result<()> {
        use crate::shared::memory::{device::{Device, Event, Stream}, BlockingWait};
        use cuteafd_transport::wait_policy::{set_wait_policy, HostWait, WaitPolicy};
        set_wait_policy(WaitPolicy { wait: HostWait::Block, ..Default::default() })?;
        // SAFETY: all streams and events are destroyed before the loaded library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let devices = [Device { library: &library, id: 0 }, Device { library: &library, id: 1 }];
        let streams = devices.map(Stream::new).into_iter().collect::<Result<Vec<_>>>()?;
        let mut landed = BlockingWait::new(&library);
        for terminal in [1usize, 0] {
            library.cuda_set_device(terminal as i32)?;
            let mut produced = Event::new(devices[terminal])?;
            for rank in [0usize, 1, 0] {
                on_device(&library, rank as i32, || {
                    assert_eq!(library.cuda_get_device()?, rank as i32);
                    Ok(())
                })?;
                assert_eq!(library.cuda_get_device()?, terminal as i32);
                produced.record(&streams[terminal])?;
                // SAFETY: this terminal-device stream remains owned through the wait.
                unsafe { landed.wait(streams[terminal].raw)?; }
            }
            let failure: Result<()> = on_device(&library, 1 - terminal as i32,
                || anyhow::bail!("injected peer failure"));
            assert!(failure.is_err());
            assert_eq!(library.cuda_get_device()?, terminal as i32);
            // SAFETY: failed peer work restored the same live terminal-device stream.
            unsafe { landed.wait(streams[terminal].raw)?; }
        }
        Ok(())
    }

    /// #1878: a missing push times out an abortable wait without a device fault (no
    /// Xid 43 / CUDA 719): the stream drains, the exchange reports a typed terminal
    /// timeout, later waits on either GPU exit, and the abort/drain teardown succeeds.
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two peer-capable CUDA GPUs; one process per run (the timeout record is sticky)"]
    fn missing_push_times_out_cleanly_and_terminal_teardown_drains() -> Result<()> {
        // SAFETY: every stream, exchange and buffer is dropped before the loaded library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let s0 = on_device(&library, 0, || library.cuda_stream_create())?;
        let s1 = on_device(&library, 1, || library.cuda_stream_create())?;
        let ranks = [RankDevice { device: 0, stream: s0 }, RankDevice { device: 1, stream: s1 }];
        let result = (|| -> Result<()> {
            let exchange = PeerExchange::new_abortable(&library, ranks, 2, 256, 256)?;
            for device in [0, 1] {
                on_device(&library, device, || library.peer_wait_timeout_configure(std::time::Duration::from_millis(200)))?;
            }
            assert!(library.peer_wait_timeout().is_none());
            let source = on_device(&library, 0, || DeviceAllocation::new(&library, 256, crate::shared::memory::TEST))?;
            // A matched generation first: one push and its wait complete normally.
            exchange.push(0, 0, source.buffer.ptr, 256)?;
            exchange.wait(1, 0)?;
            // Rank 1 waits for a second push rank 0 never queues, then a later wait behind it
            // (a captured step's next exchange); rank 0 waits on a flag rank 1 never feeds.
            exchange.wait(1, 0)?;
            exchange.wait(1, 1)?;
            exchange.wait(0, 1)?;
            for (rank, stream) in [(0, s0), (1, s1)] {
                // SAFETY: the exchange's live streams; nothing faults, so both drain.
                on_device(&library, rank, || unsafe { library.cuda_stream_synchronize(stream) })
                    .with_context(|| format!("rank {rank} drained without a device fault"))?;
            }
            let timeout = library.peer_wait_timeout().context("timed-out wait was recorded")?;
            assert_eq!((timeout.expected, timeout.observed), (2, 1), "{timeout:?}");
            let error = exchange.require_live().unwrap_err();
            assert!(error.downcast_ref::<cuteafd_ffi::peer_exchange::PeerWaitTimeout>().is_some(), "{error:#}");
            // Terminal teardown: publish both abort words, drain compute, finish.
            exchange.publish_abort()?;
            exchange.drain_compute()?;
            exchange.finish_terminal(true);
            assert_eq!(exchange.terminal_state(), TerminalState::Drained);
            // The devices stay healthy: ordinary work still runs on both.
            for device in [0, 1] {
                on_device(&library, device, || library.cuda_device_synchronize())?;
            }
            Ok(())
        })();
        for (device, stream) in [(0, s0), (1, s1)] {
            // SAFETY: drained above (or the test failed before queuing anything blocking).
            let _ = on_device(&library, device, || unsafe { library.cuda_stream_destroy(stream) });
        }
        result
    }

    #[test]
    fn slices_cover_the_tensor() {
        let bytes: Vec<u8> = (0..24).collect();
        assert_eq!(
            slice_2d(&bytes, 4, 6, 1, Axis::Rows, 1, 2),
            (12..24).collect::<Vec<u8>>()
        );
        assert_eq!(
            slice_2d(&bytes, 4, 6, 1, Axis::Cols, 0, 2),
            vec![0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20]
        );
        assert_eq!(
            slice_2d(&bytes, 2, 6, 2, Axis::Cols, 1, 3),
            vec![4, 5, 6, 7, 16, 17, 18, 19]
        );
    }

    #[test]
    fn copy_stream_slice_push_delivers_exact_slices_and_validates_bounds() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let s0 = on_device(&library, 0, || library.cuda_stream_create())?;
        let s1 = on_device(&library, 1, || library.cuda_stream_create())?;
        let ranks = [RankDevice { device: 0, stream: s0 }, RankDevice { device: 1, stream: s1 }];
        let exchange = PeerExchange::new_abortable(&library, ranks, 2, 1024, 256)?.with_copy_streams(4)?;
        assert!(exchange.copy_stream(0).is_some() && exchange.copy_stream(1).is_some());
        assert_ne!(exchange.copy_stream(0), Some(s0));
        assert_ne!(exchange.copy_stream(1), Some(s1));
        // Zero-block creation fails closed; zero device allocations added beyond the base slots.
        assert!(PeerExchange::new_abortable(&library, ranks, 2, 1024, 256)?.with_copy_streams(0).is_err());

        let src = on_device(&library, 0, || DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST))?;
        let pattern: Vec<u8> = (0..1024).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        on_device(&library, 0, || library.copy_h2d(src.buffer, &pattern))?;

        // Bounds and argument checks fail closed before queuing.
        assert!(exchange.push_slice_on_copy_stream(0, DIRECT, src.buffer.ptr, 0, 256, Some(0)).is_err());
        assert!(exchange.push_slice_on_copy_stream(0, 0, src.buffer.ptr, 0, 0, Some(0)).is_err());
        assert!(exchange.push_slice_on_copy_stream(0, 0, src.buffer.ptr, 768, 512, Some(0)).is_err());
        assert!(exchange.push_slice_on_copy_stream(0, 0, src.buffer.ptr, 0, 256, Some(4)).is_err());
        assert!(exchange.record_copy_ready(0, 4).is_err());

        // Push two 512-byte slices (> decode_lane_bytes=256 -> copy engine path) and verify exact arrival.
        for (b, off) in [0usize, 512].into_iter().enumerate() {
            exchange.record_copy_ready(0, b)?;
            exchange.push_slice_on_copy_stream(0, 0, src.buffer.ptr.wrapping_byte_add(off), off, 512, Some(b))?;
        }
        exchange.record_copy_done(0)?;
        exchange.wait(1, 0)?;
        exchange.wait(1, 0)?;
        exchange.wait_copy_done(0)?;
        for (rank, stream) in [(0, s0), (1, s1)] {
            // SAFETY: live fixture streams.
            on_device(&library, rank, || unsafe { library.cuda_stream_synchronize(stream) })?;
        }
        exchange.drain_copy_streams()?;
        let mut received = vec![0u8; 1024];
        let recv_buf = exchange.recv_buffer(1, 0)?;
        on_device(&library, 1, || library.copy_d2h_quiescent(&mut received, recv_buf))?;
        assert_eq!(received, pattern);
        // Verify stream events were recorded in exact order (R, W, R, W, R, W).
        let stream_events = fixture.stream_events(&library)?;
        let copy0 = exchange.copy_stream(0).unwrap() as usize;
        let main0 = s0 as usize;
        assert_eq!(stream_events.len(), 6);
        assert_eq!(stream_events[0].stream, main0); assert!(!stream_events[0].is_wait);
        assert_eq!(stream_events[1].stream, copy0); assert!(stream_events[1].is_wait);
        assert_eq!(stream_events[1].event, stream_events[0].event);
        assert_eq!(stream_events[2].stream, main0); assert!(!stream_events[2].is_wait);
        assert_eq!(stream_events[3].stream, copy0); assert!(stream_events[3].is_wait);
        assert_eq!(stream_events[3].event, stream_events[2].event);
        assert_eq!(stream_events[4].stream, copy0); assert!(!stream_events[4].is_wait);
        assert_eq!(stream_events[5].stream, main0); assert!(stream_events[5].is_wait);
        assert_eq!(stream_events[5].event, stream_events[4].event);

        drop(exchange);
        for (device, stream) in [(0, s0), (1, s1)] {
            // SAFETY: drained streams.
            on_device(&library, device, || unsafe { library.cuda_stream_destroy(stream) })?;
        }
        Ok(())
    }

    /// Simulates a failure immediately after copy-stream pushes on both ranks and verifies:
    /// 1. `drain_compute` explicitly synchronizes both rank 0 and rank 1 copy streams (and main
    ///    streams) before any peer or source device memory is freed;
    /// 2. `PeerExchange::drop` drains both rank 0 and rank 1 copy streams strictly before freeing
    ///    any receive slot, control word, or abort word (`copy` field drop order before `ends`).
    #[test]
    fn copy_stream_teardown_drains_both_copy_streams_before_freeing_peer_memory() -> Result<()> {
        use std::collections::HashSet;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let s0 = on_device(&library, 0, || library.cuda_stream_create())?;
        let s1 = on_device(&library, 1, || library.cuda_stream_create())?;
        let ranks = [RankDevice { device: 0, stream: s0 }, RankDevice { device: 1, stream: s1 }];

        let check_order = |label: &str, events: &str, syncs: &[usize], frees: &[usize],
                           copy0: usize, copy1: usize, watched: &HashSet<usize>| {
            let (mut sync_iter, mut free_iter) = (syncs.iter().copied(), frees.iter().copied());
            let (mut copy0_pos, mut copy1_pos, mut first_free_pos) = (None, None, None);
            for (pos, ch) in events.chars().enumerate() {
                match ch {
                    's' => {
                        let stream = sync_iter.next().expect("peer sync record for 's' event");
                        if stream == copy0 { copy0_pos.get_or_insert(pos); }
                        if stream == copy1 { copy1_pos.get_or_insert(pos); }
                    }
                    'd' => {
                        let ptr = free_iter.next().expect("device free record for 'd' event");
                        if watched.contains(&ptr) { first_free_pos.get_or_insert(pos); }
                    }
                    _ => {}
                }
            }
            assert!(sync_iter.next().is_none() && free_iter.next().is_none(), "{label}: event/record mismatch");
            let c0 = copy0_pos.unwrap_or_else(|| panic!("{label}: rank 0 copy stream was never drained"));
            let c1 = copy1_pos.unwrap_or_else(|| panic!("{label}: rank 1 copy stream was never drained"));
            let free = first_free_pos.unwrap_or_else(|| panic!("{label}: expected peer/shared memory to be freed"));
            assert!(c0 < free, "{label}: rank 0 copy stream drained at event {c0} after memory free at {free}");
            assert!(c1 < free, "{label}: rank 1 copy stream drained at event {c1} after memory free at {free}");
        };

        // Part A: terminal abort + `drain_compute` immediately after copy-stream pushes on both ranks.
        {
            let exchange = PeerExchange::new_abortable(&library, ranks, 2, 1024, 256)?.with_copy_streams(4)?;
            let copy0 = exchange.copy_stream(0).context("rank 0 copy stream")? as usize;
            let copy1 = exchange.copy_stream(1).context("rank 1 copy stream")? as usize;
            let src0 = on_device(&library, 0, || DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST))?;
            let src1 = on_device(&library, 1, || DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST))?;
            let mut watched: HashSet<usize> = exchange.allocation_buffers().into_iter().map(|(_, _, b)| b.ptr as usize).collect();
            watched.insert(src0.buffer.ptr as usize);
            watched.insert(src1.buffer.ptr as usize);

            // Queue live copy-stream pushes on both ranks, plus an unmatched wait simulating a mid-step failure.
            exchange.record_copy_ready(0, 0)?;
            exchange.push_slice_on_copy_stream(0, 0, src0.buffer.ptr, 0, 512, Some(0))?;
            exchange.record_copy_ready(1, 0)?;
            exchange.push_slice_on_copy_stream(1, 0, src1.buffer.ptr, 0, 512, Some(0))?;
            exchange.wait(0, 1)?;

            let events_before = fixture.events()?.len();
            let syncs_before = fixture.peer_syncs(&library)?.len();
            let frees_before = fixture.device_frees(&library)?.len();

            exchange.publish_abort()?;
            exchange.drain_compute()?;
            exchange.finish_terminal(true);

            // Immediately after `drain_compute` (before dropping anything), BOTH copy streams and
            // BOTH main streams must already have been explicitly synchronized, with zero frees.
            let syncs_after_drain = &fixture.peer_syncs(&library)?[syncs_before..];
            let frees_after_drain = &fixture.device_frees(&library)?[frees_before..];
            assert!(frees_after_drain.is_empty(),
                "no device memory may be freed during drain_compute, saw {frees_after_drain:?}");
            for (name, stream) in [
                ("rank 0 main", s0 as usize),
                ("rank 1 main", s1 as usize),
                ("rank 0 copy", copy0),
                ("rank 1 copy", copy1),
            ] {
                assert!(syncs_after_drain.contains(&stream),
                    "drain_compute did not synchronize {name} stream ({stream:#x}); synced={syncs_after_drain:?}");
            }

            drop(exchange);
            drop(src0);
            drop(src1);

            let events = fixture.events()?;
            let syncs = fixture.peer_syncs(&library)?;
            let frees = fixture.device_frees(&library)?;
            check_order(
                "drain_compute + drop",
                &events[events_before..],
                &syncs[syncs_before..],
                &frees[frees_before..],
                copy0,
                copy1,
                &watched,
            );
        }

        // Part B: direct `Drop` of `PeerExchange` right after copy-stream pushes on both ranks
        // must still drain both copy streams BEFORE freeing any receive slot or control allocation.
        {
            let exchange = PeerExchange::new_abortable(&library, ranks, 2, 1024, 256)?.with_copy_streams(4)?;
            let copy0 = exchange.copy_stream(0).context("rank 0 copy stream")? as usize;
            let copy1 = exchange.copy_stream(1).context("rank 1 copy stream")? as usize;
            let src0 = on_device(&library, 0, || DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST))?;
            let src1 = on_device(&library, 1, || DeviceAllocation::new(&library, 1024, crate::shared::memory::TEST))?;
            let peer_ptrs: HashSet<usize> = exchange.allocation_buffers().into_iter().map(|(_, _, b)| b.ptr as usize).collect();

            exchange.record_copy_ready(0, 0)?;
            exchange.push_slice_on_copy_stream(0, 0, src0.buffer.ptr, 0, 512, Some(0))?;
            exchange.record_copy_ready(1, 0)?;
            exchange.push_slice_on_copy_stream(1, 0, src1.buffer.ptr, 0, 512, Some(0))?;

            let events_before = fixture.events()?.len();
            let syncs_before = fixture.peer_syncs(&library)?.len();
            let frees_before = fixture.device_frees(&library)?.len();

            drop(exchange);

            let events = fixture.events()?;
            let syncs = fixture.peer_syncs(&library)?;
            let frees = fixture.device_frees(&library)?;
            check_order(
                "PeerExchange::drop",
                &events[events_before..],
                &syncs[syncs_before..],
                &frees[frees_before..],
                copy0,
                copy1,
                &peer_ptrs,
            );
            drop(src0);
            drop(src1);
        }

        for (device, stream) in [(0, s0), (1, s1)] {
            // SAFETY: drained streams.
            on_device(&library, device, || unsafe { library.cuda_stream_destroy(stream) })?;
        }
        Ok(())
    }
}
