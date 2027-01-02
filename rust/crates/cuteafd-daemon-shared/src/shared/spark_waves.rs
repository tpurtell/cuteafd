//! The shared Spark expert exchange (#717 items 1–2, PLAN "Prefill contract"):
//! one persistent transport worker per link carries every wave, decode and
//! prefill alike, and the GPU-issuing thread never waits for it.
//!
//! A link's [`Waves`] owns a worker thread for the link's life (until it is
//! stopped to hand the transport back for a reset or terminal teardown). The
//! worker owns the link's QPs and CQs, so no queue pair is shared between
//! threads, waves stay FIFO on every rank, and there are no locks (one
//! channel in). It meets the engine's streams through monotone u32 counters
//! in pinned, device-mapped host memory, compared cyclically ([`reached`]):
//!
//! - `staged[slot]`: after a wave's route ids, gate weights and expert input
//!   rows copy into its slot's pinned staging on the engine stream, the
//!   stream writes the wave's sequence (`cuStreamWriteValue32`, fenced behind
//!   the copies). The worker polls the word; once it reaches the wave, the
//!   staging is complete. One word per slot: a slot's waves are ordered on
//!   the GPU (below), so the word never goes backwards.
//! - `arrived[rank]`: for a rank whose rows arrive in pinned host memory (no
//!   GPU landing), once its reply is in, the worker writes the reply frames'
//!   addresses into the slot's mapped pull descriptor for that rank and stores
//!   the wave's sequence. The frames stay in their registered receive slots:
//!   nothing copies them on the host.
//! - `landed`: once every rank's rows arrived, the worker stores the wave's
//!   sequence from the host. [`Waves::land`] queues, per pinned rank not yet
//!   pulled, `cuStreamWaitValue32(arrived[rank] >= sequence)` and an SM pull
//!   of that rank's frames into its plane (the kernel reads the descriptor when
//!   it runs), then `landed >= sequence`, and returns at once. Early ranks'
//!   pulls run while later ranks are still on the wire; a host-ordered owner
//!   queues them from its wait loop instead ([`Waves::pull_arrived`]). Small
//!   (decode) waves pull every rank in one launch behind `landed`. Later work
//!   on the stream (the reduce) sees the planes.
//! - `consumed[slot]`: after the reduce, the consuming stream writes the
//!   slot's use count; the worker releases the slot's retained reply frames
//!   (their receive slots go back to the NIC) and posts the slot's next wave
//!   (whose rows overwrite the planes and descriptors) only once it is reached.
//!   Each rank's reply is one frame, and a link has at most its admitted slots
//!   of waves between post and consumed, so a receive ring at least that deep
//!   never runs dry ([`Waves::start`] checks it).
//! - `card_done[slot][card]`: only with a route observer (`EXPERT_SWAP_BOUNDARY=on`). Before its first wait for a
//!   masked wave's Sparks, a card's stream writes the wave's sequence ([`Waves::card_done`]). Nothing waits for it:
//!   the worker looks when it is there ([`FinishClock`]). The words lie behind `consumed[slot]` on its line, which
//!   only cards write. One per slot, as waves of different slots may land on different streams.
//!
//! Every copy the engine queues around these waits (the staging copies in
//! [`Waves::send`], the pinned ranks' pulls in [`Waves::land`]) is an SM
//! copy through mapped host memory, never `cudaMemcpyAsync`. CUDA documents that ordering through stream memory
//! operations is invisible to its scheduler, and a small H2D may read its
//! host source when queued; a kernel reads and writes when it runs. A lazily
//! loaded kernel's first launch can wait for the device to idle, so a first
//! launch behind a pending wait stalls the engine thread until that wait is
//! released, and for good when the release depends on the stalled thread
//! (the first Engram dequantization of a cold-start request hung a
//! 0-RTX-layer prefill this way). Shared pre-weight inventory loads every native
//! kernel; [`Waves::start`] checks that it happened before any wait exists.
//!
//! The worker queues no GPU work at all. A stream memory wait stalls its
//! hardware queue, and streams share queues, so a wait released by GPU work
//! (an upload on a copy stream) could deadlock behind itself; here every wait
//! is released by a host store alone. Measured (#815, RTX PRO 6000): with four
//! streams each holding a kernel and an H2D copy behind a host-word wait, a
//! copy-engine H2D on a fresh stream never completes until the word is
//! released, so a worker-issued `cudaMemcpyAsync` landing could not gate
//! `landed`. Events are not used for these counters:
//! with a non-blocking `land`, the engine can re-record a slot's event for a
//! later wave before the worker queried the earlier record, losing a
//! completion. Counters never alias.
//!
//! Ordering without host waits. Wave `k` takes slot `k % waves`. Before its
//! staging copies, [`Waves::send`] queues a wait for `landed >= k - waves`
//! on the sending stream: the slot's previous wave (and with it every rank's
//! receipt of its request, which the NIC may have been reading from the same
//! staging) is complete before the copies overwrite it. A decode step
//! therefore queues all its layers back to back (send, land, reduce, next
//! layer...): the stream stops at each wait until the worker publishes,
//! while the host is already ahead. A link's sends, lands and consumes are
//! issued in one stream order (one stream, or streams ordered by events).
//!
//! Failure. A transport error records a terminal [`health`] failure, after
//! which every request refuses. The worker clears every pull descriptor (a
//! pull that runs after that copies nothing), then releases every wait the
//! engine queued or will queue, by storing each sequence it is sent, until
//! the link stops it. Retained reply frames go back with the transport
//! ([`Waves::stop`], [`Waves::close`]); the link keeps them until its streams
//! drained, since a pull may already have been reading them. The planes of those waves are garbage: every consumer
//! checks [`healthy`] after its step's sampling sync, so a released step
//! fails instead of producing tokens.
//!
//! [`health`]: cuteafd_transport::health
use crate::shared::experts::cache::finish::{DecodeWave, Finished, FinishClock};
use crate::shared::experts::staging::RouteStaging;
use crate::shared::wave_geometry::SlotGeometry;
use crate::shared::memory::HostAllocation;
use crate::shared::spark_intake::{upload_offset, MAX_INTAKE_RANKS};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::peer_exchange::{PullEntry, PullFrames, PULL_MAX_FRAMES};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::expert::{SparkExperts, SparkExpertWave, WaveReceipt};
use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, StagingArena,
    VerbsHostProtocolV2ResponsePayload};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use crate::shared::memory::Tag;

/// Builds a wave's request on the transport worker from its staged route
/// entries and its hidden payload (a view of the slot's staging arena).
pub type BuildRequest = Box<dyn FnOnce(Vec<ExpertProtocolV2RouteEntry>, bytes::Bytes)
    -> Result<ExpertProtocolV2Request> + Send>;

/// The smallest expert input a wave sends in place ([`Waves::send_from`]).
/// Decode-sized requests stay staged: reading them from the host costs
/// nothing measurable, and a staged request leaves its plane free at once.
pub use cuteafd_loader_placement::serving_capacity::spark_waves::IN_PLACE_MIN_BYTES;

/// Host page size (power-of-two bytes), used for dma-buf registration page bounds.
pub fn host_page_size() -> Result<usize> {
    // SAFETY: no arguments; reads a system constant.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    ensure!(page > 0, "host page size is unavailable (sysconf returned {page})");
    let page = usize::try_from(page).context("host page size overflow")?;
    ensure!(page.is_power_of_two(), "host page size {page} is not a power of two");
    Ok(page)
}

/// A device plane a family's prefill waves send their expert input rows
/// from ([`Waves::send_from`]): one per unit workspace, made once.
///
/// Multiple slot planes may share one backing `region` at disjoint inner
/// offsets (`RequestPlane::new_at`), so each transport session registers one
/// whole MR per Spark rank across all slots while each slot retains its own
/// independent in-flight guard (`out`).
pub struct RequestPlane {
    /// Whole device region registered once with each transport session.
    region: CuteafdDeviceBuffer,
    /// Byte offset of this unit/slot's slice inside `region`.
    offset: usize,
    /// Byte length of this unit/slot's slice (`offset + len <= region.bytes`).
    len: usize,
    /// A wave is out from this plane in place and its land is not queued yet.
    out: Arc<std::sync::atomic::AtomicBool>,
}

impl RequestPlane {
    /// `plane`, inside the device allocation `allocation`. Refused when the host pages that hold the plane reach outside the
    /// allocation: a link session registers whole pages.
    ///
    /// # Safety
    /// As [`Self::new_at`] with `offset = 0` and `len = plane.bytes`.
    pub unsafe fn new(plane: CuteafdDeviceBuffer, allocation: CuteafdDeviceBuffer) -> Result<Self> {
        // SAFETY: forwarded from caller.
        unsafe { Self::new_at(plane, 0, plane.bytes, allocation) }
    }

    /// The slice `[offset, offset + len)` inside `region` (within the device
    /// allocation `allocation`). Refused when the host pages that hold `region`
    /// reach outside `allocation` (a link session registers whole pages) or
    /// when `[offset, offset + len)` is empty or exceeds `region`. `offset`
    /// need not be host-page aligned; only `region`'s enclosing pages must lie
    /// inside `allocation`.
    ///
    /// # Safety
    /// - Every write of `[region.ptr + offset, region.ptr + offset + len)` is
    ///   queued on one stream, the one its waves are sent on. A wave's rows are
    ///   written before its [`Waves::send_from`], and the next write is queued
    ///   only after that wave's [`Waves::land`] (or one of its variants), also
    ///   when the wave fails or is cancelled (queue pairs quiesce before waits
    ///   release).
    /// - `allocation` stays allocated until every link the plane is sent on
    ///   has released its registrations, after the streams drained.
    pub unsafe fn new_at(
        region: CuteafdDeviceBuffer,
        offset: usize,
        len: usize,
        allocation: CuteafdDeviceBuffer,
    ) -> Result<Self> {
        let page = host_page_size()?;
        let (start, base) = (region.ptr as usize, allocation.ptr as usize);
        let end = start.checked_add(region.bytes).context("Spark request plane extent overflow")?;
        let limit = base.checked_add(allocation.bytes).context("Spark request plane allocation overflow")?;
        ensure!(start != 0 && base != 0 && region.bytes > 0 && allocation.bytes > 0
            && region.device_id == allocation.device_id, "Spark request plane is empty or on another device");
        ensure!(start / page * page >= base && end.checked_next_multiple_of(page).is_some_and(|end| end <= limit),
            "Spark request plane's host pages reach outside its allocation ({} bytes at offset {} of {})",
            region.bytes, start.wrapping_sub(base), allocation.bytes);
        ensure!(len > 0 && offset <= region.bytes && len <= region.bytes - offset,
            "Spark request plane slice ({offset} + {len} bytes) exceeds its {}-byte region",
            region.bytes);
        Ok(Self { region, offset, len, out: Arc::default() })
    }

    /// A sub-slice inside this plane's own slot slice (`[self.offset, self.offset + self.len)`),
    /// sharing this slot's in-flight guard (`out`) and single registered MR (`self.region`).
    /// Refused if `slice` reaches outside this plane's slot slice, so a view can never alias
    /// another slot's slice inside `self.region`.
    ///
    /// # Safety
    /// `slice` must be owned exclusively by this slot's stream and lifecycle
    /// while any wave from it is out, disjoint from every other slot's
    /// in-flight slice inside `self.region`.
    pub unsafe fn view(&self, slice: CuteafdDeviceBuffer) -> Result<Self> {
        ensure!(!slice.ptr.is_null() && slice.bytes > 0 && slice.device_id == self.region.device_id,
            "Spark request plane view is empty or on another device");
        let start = slice.ptr as usize;
        let base = self.region.ptr as usize;
        let slot_start = base.checked_add(self.offset)
            .context("Spark request plane slot start overflow")?;
        let rel = start.checked_sub(slot_start)
            .context("Spark request plane view starts before its slot slice")?;
        ensure!(rel <= self.len && slice.bytes <= self.len - rel,
            "Spark request plane view ({rel} + {} bytes) exceeds its {}-byte slot slice",
            slice.bytes, self.len);
        Ok(Self { region: self.region, offset: self.offset + rel, len: slice.bytes, out: self.out.clone() })
    }

    /// This slot's slice inside [`Self::region`], for the kernel that writes
    /// its rows and for staged fallback copies.
    pub fn slice(&self) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer {
            ptr: self.region.ptr.cast::<u8>().wrapping_add(self.offset).cast(),
            bytes: self.len,
            ..self.region
        }
    }

    /// Alias of [`Self::slice`].
    pub fn buffer(&self) -> CuteafdDeviceBuffer { self.slice() }

    /// The whole registered device region backing this plane.
    pub fn region(&self) -> CuteafdDeviceBuffer { self.region }

    /// Byte offset of [`Self::slice`] inside [`Self::region`].
    pub fn offset(&self) -> usize { self.offset }

    /// Validates a wave of `wire_bytes` against this plane and resolves its
    /// staging slice and optional in-place [`cuteafd_transport::DevicePayload`].
    ///
    /// # Safety
    /// As [`cuteafd_transport::DevicePayload::at`] when this returns `Ok((_, Some(_)))`.
    pub(crate) unsafe fn prepare_send(
        &self,
        link_in_place: bool,
        wire_bytes: usize,
    ) -> Result<(CuteafdDeviceBuffer, Option<cuteafd_transport::DevicePayload>)> {
        ensure!(self.len >= wire_bytes, "Spark request plane holds {} bytes; the wave has {}",
            self.len, wire_bytes);
        let slice = self.slice();
        if !(link_in_place && wire_bytes >= IN_PLACE_MIN_BYTES) {
            return Ok((slice, None));
        }
        ensure!(!self.out.load(Ordering::Relaxed), "Spark request plane already has a wave out whose land is not queued");
        // SAFETY: `RequestPlane::new_at`'s contract is `DevicePayload::at`'s; the fence is in `Waves::send_from`.
        let payload = unsafe {
            cuteafd_transport::DevicePayload::at(self.region.ptr as u64, self.region.bytes, self.offset, wire_bytes)
        };
        Ok((slice, Some(payload)))
    }
}

/// Inputs for one Spark expert wave dispatched through [`PrefillRequestPlanes::send`].
///
/// Format-agnostic: carries raw wire row width and a caller-supplied request builder
/// so families with different expert formats or wire encodings share the exact same
/// prefill in-place vs decode host-staged dispatch path.
pub struct WaveSend {
    /// `true` for decode/verify (always host-staged via [`Waves::send`] for strict
    /// `spec == decode` bitwise invariance); `false` for prefill (uses the slot's
    /// registered [`RequestPlane`] via [`Waves::send_from`]).
    pub decode: bool,
    /// Prefill flight slot (`0..planes.len()`) when `!decode`; must be `0` when `decode`.
    pub slot: usize,
    /// Live rows in this wave.
    pub rows: usize,
    /// Top-k routed experts per row.
    pub topk: usize,
    /// Wire bytes per row (e.g. `hidden + hidden / 32` for FP8 K32, `hidden * 2` for BF16).
    pub wire_row_bytes: usize,
    /// Device buffers in staging order: `[route_ids, route_weights, wire_input]`.
    pub sources: [CuteafdDeviceBuffer; 3],
    /// Optional per-row `u32[rows]` cold-route bitmask device buffer (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`,
    /// #1520 §5.4). Allowed on decode waves only (`decode == true`); v1 prefill always sends
    /// unmasked (`flag == 0, +36 == 0`).
    pub cold_masks: Option<CuteafdDeviceBuffer>,
    /// Optional packed-prefill request origins (used to compute `combined_reply` and
    /// applied identically to the built request on both staged and in-place sends).
    pub origins: Option<Arc<crate::shared::prefill_pipeline::ReplyOrigins>>,
}

/// Per-prefill-slot [`RequestPlane`] registry shared by families whose prefill slots
/// send expert input rows directly from GPU memory ([`Waves::send_from`]) while
/// keeping decode/verify waves host-staged ([`Waves::send`]).
pub struct PrefillRequestPlanes {
    planes: Vec<RequestPlane>,
}

impl PrefillRequestPlanes {
    /// Registers one [`RequestPlane`] per prefill slot from `(plane, allocation)` pairs,
    /// verifying host-page containment, identical device ownership, and pairwise disjointness
    /// across all slots.
    ///
    /// # Safety
    /// As [`RequestPlane::new`] for every `(plane, allocation)` pair.
    pub unsafe fn new(
        slots: impl IntoIterator<Item = (CuteafdDeviceBuffer, CuteafdDeviceBuffer)>,
    ) -> Result<Self> {
        let mut planes: Vec<RequestPlane> = Vec::new();
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        for (slot, (plane, allocation)) in slots.into_iter().enumerate() {
            // SAFETY: forwarded from caller.
            let rp = unsafe { RequestPlane::new(plane, allocation) }
                .with_context(|| format!("Spark prefill request plane for slot {slot}"))?;
            let slice = rp.slice();
            let start = slice.ptr as usize;
            let end = start
                .checked_add(slice.bytes)
                .context("Spark prefill request plane extent overflow")?;
            if let Some(first) = planes.first() {
                ensure!(
                    slice.device_id == first.slice().device_id,
                    "Spark prefill request plane slot {slot} is on GPU {}, expected GPU {}",
                    slice.device_id,
                    first.slice().device_id
                );
            }
            for &(other_slot, other_start, other_end) in &spans {
                ensure!(
                    end <= other_start || other_end <= start,
                    "Spark prefill request plane slot {slot} overlaps slot {other_slot}"
                );
            }
            spans.push((slot, start, end));
            planes.push(rp);
        }
        Ok(Self { planes })
    }

    /// Registers one [`RequestPlane`] per prefill wave [`crate::shared::memory::weight_arena::DeviceArena`]
    /// over its named `field` buffer (e.g. `"wire"`), backed by each arena's raw physical allocation.
    ///
    /// # Safety
    /// As [`RequestPlane::new`] for each arena's `field` slice and backing allocation.
    pub unsafe fn from_arenas<'a>(
        arenas: &[crate::shared::memory::weight_arena::DeviceArena<'a, cuteafd_core::memory_layout::arena_class::ReadWrite>],
        field: &str,
    ) -> Result<Self> {
        let slots = arenas
            .iter()
            .enumerate()
            .map(|(slot, arena)| {
                let view = arena.layout().view(field).with_context(|| {
                    format!(
                        "prefill wave arena {} (slot {slot}) has no buffer {field}",
                        arena.layout().id()
                    )
                })?;
                let plane = crate::shared::prefix::view(
                    arena.allocation().buffer,
                    view.offset(),
                    view.bytes(),
                )?;
                Ok((plane, arena.allocation().raw_buffer()))
            })
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: forwarded from caller.
        unsafe { Self::new(slots) }
    }

    /// Number of registered prefill slot planes.
    pub fn len(&self) -> usize {
        self.planes.len()
    }

    /// Whether zero prefill slot planes are registered.
    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// The registered [`RequestPlane`] for prefill `slot`, if present.
    pub fn slot(&self, slot: usize) -> Option<&RequestPlane> {
        self.planes.get(slot)
    }

    /// Combined-reply eligibility for a wave of `rows` rows, honoring packed `origins`
    /// identically on staged (`Waves::send`) and in-place (`Waves::send_from`) dispatches.
    pub fn combined_reply(
        rows: usize,
        decode: bool,
        origins: Option<&crate::shared::prefill_pipeline::ReplyOrigins>,
    ) -> bool {
        let kind = if decode {
            cuteafd_transport::ExpertV2SourceKind::Decode
        } else {
            cuteafd_transport::ExpertV2SourceKind::Prefill
        };
        origins.map_or_else(
            || single_reply_eligible(rows, kind),
            crate::shared::prefill_pipeline::ReplyOrigins::combined_reply_eligible,
        )
    }

    /// Resolves the [`RequestPlane`] to use for a wave:
    /// - Decode/verify (`decode == true`): always returns `Ok(None)` so decode stays
    ///   strictly host-staged (`Waves::send`) for bitwise `spec == decode` invariance.
    /// - Prefill (`decode == false`): returns `Ok(Some(plane))` after verifying `slot`
    ///   is in bounds and `input` matches the registered plane's address, extent, and device.
    pub fn select(
        &self,
        decode: bool,
        slot: usize,
        input: CuteafdDeviceBuffer,
    ) -> Result<Option<&RequestPlane>> {
        if decode {
            ensure!(slot == 0, "Spark decode wave must use slot 0, got {slot}");
            return Ok(None);
        }
        let plane = self.planes.get(slot).with_context(|| {
            format!(
                "Spark prefill slot {slot} exceeds {} registered request plane(s)",
                self.planes.len()
            )
        })?;
        let slice = plane.slice();
        ensure!(
            slice.ptr == input.ptr && slice.device_id == input.device_id && slice.bytes == input.bytes,
            "Spark prefill slot {slot} wire buffer ({:p}, {} B, gpu {}) differs from registered RequestPlane ({:p}, {} B, gpu {})",
            input.ptr,
            input.bytes,
            input.device_id,
            slice.ptr,
            slice.bytes,
            slice.device_id
        );
        Ok(Some(plane))
    }

    /// Dispatches one Spark expert wave on `waves`:
    /// - Prefill (`!send.decode`) sends via [`Waves::send_from`] against the slot's
    ///   registered [`RequestPlane`].
    /// - Decode/verify (`send.decode`) stays host-staged via [`Waves::send`].
    /// - With `send.cold_masks` the Sparks compute the masked routes only, in either phase.
    ///
    /// Computes `combined_reply` and applies `send.origins` identically on both paths.
    ///
    /// # Safety
    /// - `send.sources` hold live device buffers on `stream`'s device written in `stream`
    ///   order before this call.
    /// - For prefill (`!send.decode`), `stream` is the single writer stream for this plane
    ///   and the slot's wire buffer is not rewritten before the returned ticket is landed
    ///   via [`Waves::land`].
    /// - Every plane's backing allocation outlives `waves` and its transport MR registrations.
    pub unsafe fn send(
        &self,
        waves: &mut Waves<'_>,
        send: WaveSend,
        stream: *mut c_void,
        build: BuildRequest,
    ) -> Result<WaveTicket> {
        let combined = Self::combined_reply(send.rows, send.decode, send.origins.as_deref());
        let origins = send.origins;
        let build: BuildRequest = Box::new(move |routes, wire| {
            let mut request = build(routes, wire)?;
            if let Some(origins) = origins {
                origins.apply(&mut request)?;
            }
            Ok(request)
        });
        let layout = if send.cold_masks.is_some() {
            RouteStaging::with_masks(send.rows, send.topk, send.wire_row_bytes)?
        } else {
            RouteStaging::new(send.rows, send.topk, send.wire_row_bytes)?
        };
        let payload_bytes = waves.compact_payload(send.rows);
        match self.select(send.decode, send.slot, send.sources[2])? {
            Some(plane) => {
                let routes = [send.sources[0], send.sources[1]];
                // SAFETY: forwarded from caller; `select` verified `plane.slice() == send.sources[2]`.
                unsafe {
                    match send.cold_masks {
                        Some(masks) => waves.send_from_masked(send.rows, payload_bytes, layout, routes, masks, plane, stream,
                            combined, build),
                        None => waves.send_from(send.rows, payload_bytes, layout, routes, plane, stream, combined, build),
                    }
                }
            }
            None => match send.cold_masks {
                Some(masks) => {
                    // SAFETY: forwarded from caller; decode/verify stays strictly host-staged.
                    unsafe {
                        waves.send_masked(
                            send.rows,
                            payload_bytes,
                            layout,
                            send.sources,
                            masks,
                            stream,
                            combined,
                            build,
                        )
                    }
                }
                None => {
                    // SAFETY: forwarded from caller; decode/verify stays strictly host-staged.
                    unsafe {
                        waves.send(
                            send.rows,
                            payload_bytes,
                            layout,
                            send.sources,
                            stream,
                            combined,
                            build,
                        )
                    }
                }
            },
        }
    }
}

/// Reply extent is independent of the reserved slot stride (mixed-format planes).
pub fn validate_payload(payload_bytes: usize, capacity: usize) -> Result<()> {
    ensure!(payload_bytes > 0 && payload_bytes <= capacity,
        "Spark wave payload {payload_bytes} exceeds its {capacity}-byte return slot or is empty");
    Ok(())
}

/// Compression selection is known from the phase policy before asynchronous staging.
pub fn combined_reply_eligible(rows: impl IntoIterator<Item = (u64, bool)>) -> bool {
    cuteafd_core::spark_reply::requested().combined(rows).format != cuteafd_core::SparkReplyFormat::Bf16
}

pub fn single_reply_eligible(rows: usize, kind: cuteafd_transport::ExpertV2SourceKind) -> bool {
    combined_reply_eligible((0..rows).map(|_| (1, kind == cuteafd_transport::ExpertV2SourceKind::Prefill)))
}

/// Slot-owned reply reduction binding, never a raw-BF16 plane view. The
/// owner retains the planes and mode word through stream/graph drainage.
#[derive(Clone)]
pub struct ReplyReduction<'a> {
    planes: [*const u16; MAX_INTAKE_RANKS],
    ranks: u32,
    hidden: usize,
    capacity: usize,
    fused: Option<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>>,
    mode: *mut u32,
}

impl ReplyReduction<'_> {
    /// Maximum row count bound to this return slot's planes.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Launches the same reduction used by `Waves::reduce`, without consuming
    /// the slot. Captured decode publishes consumption after each replay.
    ///
    /// # Safety
    /// The owner and its unchanged slot cut outlive stream completion and all
    /// graph replays. `land` precedes every execution; shared/output are live
    /// BF16 [rows, hidden] views on this device, with no plane/output overlap.
    pub unsafe fn launch(&self, library: &NativeLibrary, shared: *const u16,
        output: *mut u16, rows: usize, stream: *mut c_void) -> Result<()> {
        ensure!(rows <= self.capacity, "reply reduction rows exceed slot capacity");
        if let Some(program) = &self.fused {
            use cuteafd_ffi::programs::Scalar;
            let mut pointers = [std::ptr::null_mut(); MAX_INTAKE_RANKS + 3];
            for (pointer, plane) in pointers.iter_mut().zip(self.planes) { *pointer = plane.cast_mut().cast(); }
            pointers[MAX_INTAKE_RANKS] = shared.cast_mut().cast();
            pointers[MAX_INTAKE_RANKS + 1] = output.cast();
            pointers[MAX_INTAKE_RANKS + 2] = self.mode.cast();
            // SAFETY: live slot planes/mode and disjoint output, retained through drainage.
            unsafe { program.launch(&pointers, &[Scalar::I32(i32::try_from(rows)?),
                Scalar::I32(i32::try_from(self.hidden)?), Scalar::I32(i32::try_from(self.ranks)?),
                Scalar::I32(i32::from(!shared.is_null())), Scalar::I32(-1)], stream) }
        } else {
            ensure!(rows > 0, "reply reduction needs at least one row");
            let reducer = library.v41_compact_reducer()?;
            for (first, count) in native_reducer_launches(rows) {
                let offset = first * self.hidden;
                // SAFETY: every active plane, `shared` and `output` hold `rows` BF16 rows of
                // `hidden`, so each launch reads and writes its own disjoint row range.
                unsafe {
                    reducer.reduce_planes(self.planes.map(|plane| if plane.is_null() { plane } else { plane.add(offset) }),
                        self.ranks, if shared.is_null() { shared } else { shared.add(offset) }, output.add(offset),
                        u32::try_from(count)?, stream)?;
                }
            }
            Ok(())
        }
    }
}

/// Rows one native BF16 plane reduction launch accepts (`reduce_planes`).
pub const NATIVE_REDUCER_ROWS: usize = 4096;

/// `(first row, rows)` of the consecutive launches that reduce a wave of `rows`
/// rank-combined BF16 rows. Rows reduce independently, so the split is exact.
pub fn native_reducer_launches(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    row_launches(rows, NATIVE_REDUCER_ROWS)
}

/// `(first row, rows)` of consecutive launches over disjoint row ranges, each at most
/// `cap` rows. Only for row-independent operations, where the split is exact.
pub fn row_launches(rows: usize, cap: usize) -> impl Iterator<Item = (usize, usize)> {
    assert!(cap > 0, "row launch cap must be positive");
    (0..rows).step_by(cap).map(move |first| (first, (rows - first).min(cap)))
}

/// The odd/even choice of the first output keeps each addition disjoint
/// and leaves the final value in sum. The single-rank case preserves -0.
fn sum_rank_planes<T: Copy>(mut planes: impl Iterator<Item = T>, ranks: usize, sum: T, scratch: T,
    mut copy: impl FnMut(T, T) -> Result<()>, mut add: impl FnMut(T, T, T) -> Result<()>) -> Result<()> {
    ensure!((1..=MAX_INTAKE_RANKS).contains(&ranks), "invalid FP32 plane count");
    let mut previous = planes.next().context("Spark sum has no planes")?;
    if ranks == 1 {
        copy(sum, previous)?;
    }
    for rank in 1..ranks {
        let plane = planes.next().context("Spark sum missing a rank")?;
        let output = if (ranks - rank) % 2 == 1 { sum } else { scratch };
        add(previous, plane, output)?;
        previous = output;
    }
    ensure!(planes.next().is_none(), "Spark sum has surplus planes");
    Ok(())
}

/// A wave handed to the worker; land it with [`Waves::land`], oldest first.
#[derive(Debug)]
#[must_use = "every sent wave must be landed in dispatch order"]
pub struct WaveTicket {
    sequence: u32,
    slot: usize,
    rows: usize,
    payload_bytes: usize,
    /// Its cards write down when they are done ([`Waves::card_done`]).
    timed: bool,
}

impl WaveTicket {
    /// The return slot this wave's planes land in.
    pub fn slot(&self) -> usize { self.slot }
    /// The wave's rows.
    pub fn rows(&self) -> usize { self.rows }
    /// Whether this wave records per-card finish times ([`Waves::card_done`]).
    pub fn is_timed(&self) -> bool { self.timed }
}

/// Typed failures of the exchange.
#[derive(Debug, thiserror::Error)]
pub enum WaveError {
    #[error("Spark expert wire failed: {0}")]
    Failed(String),
    #[error("Spark exchange worker stopped before wave {0}")]
    Lost(u32),
    #[error("Spark wave {found} landed out of order (expected {expected})")]
    Order { expected: u32, found: u32 },
    #[error("Spark wave admission exceeded: {0} waves outstanding")]
    Admission(usize),
    #[error("Spark wave of {rows} rows exceeds the {capacity}-row return slot")]
    Rows { rows: usize, capacity: usize },
    #[error("return slot {0} takes a new wave before its reduce was marked consumed")]
    Unconsumed(usize),
    #[error("rank {rank} keeps {depth} reply frames but the link admits {slots} waves")]
    RingDepth { rank: usize, depth: usize, slots: usize },
    #[error("rank {rank}'s reply arrived in {frames} frames (at most {PULL_MAX_FRAMES})")]
    Frames { rank: usize, frames: usize },
}

/// Whether cyclic counter `value` has reached `target`.
/// The landed sequence a wave's request staging waits for before its slot
/// is rewritten: the slot's previous wave, `sequence - waves`. A slot's first
/// use (the link's first `waves` sequences) waits for 0, landed at start.
/// (`cuStreamWaitValue32` GEQ is cyclic, so a wrapped value would also pass;
/// the explicit floor keeps the first use readable without that reasoning.)
pub fn staging_reuse(sequence: u32, waves: usize) -> u32 {
    sequence.checked_sub(waves as u32).unwrap_or(0)
}

pub fn reached(value: u32, target: u32) -> bool {
    (value.wrapping_sub(target) as i32) >= 0
}

/// Whether the expert wire is still usable: false once any exchange recorded
/// a terminal failure, after which waits were released over garbage planes.
/// Every step checks it after its sampling sync, before using its results.
pub fn healthy() -> Result<()> {
    match cuteafd_transport::health::failure_reason() {
        Some(reason) => Err(WaveError::Failed(reason).into()),
        None => Ok(()),
    }
}

/// One cache line per counter (written by different agents).
const LINE: usize = 64;
/// Cards that may compute a part of one wave.
pub const MAX_CARDS: usize = 2;
/// A wave whose pinned ranks carry more than this lands rank by rank (a wait
/// and a pull each, overlapping the later ranks' replies); a smaller (decode)
/// wave pulls all its ranks in one launch behind `landed`.
const PULL_PER_RANK_BYTES: usize = 1 << 20;

/// A counter word of the control block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter { Landed, Staged(usize), Consumed(usize), Arrived(usize), ReplyFormat(usize), CardDone { slot: usize, card: usize } }

impl Counter {
    fn index(self, slots: usize) -> usize {
        match self {
            Self::Landed => 0,
            Self::Staged(slot) => { assert!(slot < slots, "staged counter of slot {slot} past {slots}"); 1 + 2 * slot }
            Self::Consumed(slot) => { assert!(slot < slots, "consumed counter of slot {slot} past {slots}"); 2 + 2 * slot }
            Self::ReplyFormat(slot) => { assert!(slot < slots); 1 + 2 * slots + MAX_INTAKE_RANKS + slot }
            Self::Arrived(rank) => { assert!(rank < MAX_INTAKE_RANKS, "arrived counter of rank {rank}"); 1 + 2 * slots + rank }
            Self::CardDone { slot, .. } => Self::Consumed(slot).index(slots),
        }
    }
    /// Byte offset in the control block.
    fn offset(self, slots: usize) -> usize {
        let word = match self {
            Self::CardDone { card, .. } => { assert!(card < MAX_CARDS, "word of card {card}"); 1 + card }
            _ => 0,
        };
        self.index(slots) * LINE + word * size_of::<u32>()
    }
    fn words(slots: usize) -> usize { 1 + 3 * slots + MAX_INTAKE_RANKS }
}

/// The control block's words as raw addresses: pinned, device-mapped host
/// memory owned by the [`Waves`], which joins the worker before freeing it.
#[derive(Clone, Copy)]
pub struct Words { base: usize, slots: usize }

impl Words {
    pub fn ptr(self, counter: Counter) -> *mut u32 {
        (self.base + counter.offset(self.slots)) as *mut u32
    }
    pub fn load(self, counter: Counter) -> u32 {
        // SAFETY: an aligned u32 of the live control block, accessed only
        // atomically (host atomics here, stream memory operations on the GPU).
        unsafe { (*self.ptr(counter).cast::<AtomicU32>()).load(Ordering::Acquire) }
    }
    pub fn store(self, counter: Counter, value: u32) {
        // SAFETY: as `load`.
        unsafe { (*self.ptr(counter).cast::<AtomicU32>()).store(value, Ordering::Release) }
    }
}

/// Where a wave's request comes from.
pub enum Source {
    /// Staged by the engine stream into the slot's arena; built on the worker.
    /// `in_place`: the expert input rows were not staged and go out from
    /// that device plane ([`Waves::send_from`]).
    Staged { layout: RouteStaging, build: BuildRequest, combined_reply: bool,
        in_place: Option<cuteafd_transport::DevicePayload> },
    /// Built on the host already (warm-ups, gates): posted as is.
    Built(ExpertProtocolV2Request),
}

pub struct Job {
    sequence: u32,
    slot: usize,
    rows: usize,
    payload_bytes: usize,
    source: Source,
    /// The use counts the worker waits for before posting (planes free): the
    /// slot's own last use.
    consumed: Vec<(usize, u32)>,
    /// Byte offset and extent of the wave's return slot in each rank's range
    /// (also its placed GPU landing slice).
    slice: (usize, usize),
    /// The slot's use count once this wave's reduce is marked consumed: its
    /// retained reply frames go back to the transport when `consumed[slot]`
    /// reaches it.
    release: u32,
    sent: Instant,
}

/// What the worker knows of a posted wave when it progresses it.
#[derive(Clone, Copy, Debug)]
pub struct WaveInfo {
    pub sequence: u32,
    pub slot: usize,
    pub rows: usize,
    pub payload_bytes: usize,
    /// Byte offset and extent of the wave's return slot in each rank's range.
    pub slice: (usize, usize),
    pub release: u32,
}

/// A command to the worker.
pub enum Command {
    Wave(Job),
    /// A deliberate stop (a link reset after a cancelled request): waves
    /// still outstanding are given up without marking the process unhealthy.
    Cancel,
    /// One startup/test-only observation. Never schedules or drains work.
    Census(mpsc::SyncSender<cuteafd_transport::TransportAllocationCensus>),
    #[cfg(any(test, feature = "test-support"))]
    AdvanceFinish(u64, mpsc::Sender<()>),
}

fn worker_census(jobs: Option<&mpsc::Sender<Command>>, timeout: Duration)
    -> cuteafd_transport::TransportAllocationCensus {
    use cuteafd_transport::TransportAllocationCensus;
    let Some(jobs) = jobs else {
        return TransportAllocationCensus::unavailable("worker", "worker command channel is unavailable");
    };
    let (reply, answer) = mpsc::sync_channel(1);
    if jobs.send(Command::Census(reply)).is_err() {
        return TransportAllocationCensus::unavailable("worker", "worker command channel is closed");
    }
    match answer.recv_timeout(timeout) {
        Ok(census) => census,
        Err(reason) => TransportAllocationCensus::unavailable("worker", format!("worker did not answer: {reason}")),
    }
}

fn answer_census<B: Backend>(backend: &B, idle: bool,
    reply: mpsc::SyncSender<cuteafd_transport::TransportAllocationCensus>) {
    let census = if idle { backend.allocation_census() } else {
        cuteafd_transport::TransportAllocationCensus::unavailable("worker", "worker has queued or in-flight waves")
    };
    let _ = reply.send(census);
}

/// Always-on exchange counters, published in `/v1/stats` `exchange`.
///
/// The `CUTEAFD_PROTOCOL_V2_TCP_TIMING` profile prints one `spark exchange wave` line per
/// landed wave. These counters carry the same three host times, the wave's rows and its
/// reply plane, plus each rank's prefill unit pace: the worker measures every prefill unit
/// on its owner stream and returns (busy, idle) in the reply header (#762), so no worker
/// flag and no worker endpoint is needed for it to reach the coordinator.
///
/// A wave is one layer's exchange (a decode step posts one wave per layer), so the cost is
/// per layer: six relaxed adds per landed wave, and three more per rank that reported a
/// pace. Nothing allocates, no lock is taken and no clock is read that the worker did not
/// already read.
pub mod exchange_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    const RANKS: usize = cuteafd_core::MAX_SPARK_WORLD;

    /// One link set's counters. Serving uses [`GLOBAL`]; a test backend owns its own, so its
    /// assertions never see another test's waves.
    pub struct ExchangeStats {
        /// From the engine's send until the wave's staged copies completed.
        staging_ns: AtomicU64,
        /// Request build and post.
        post_ns: AtomicU64,
        /// From the post until the last rank's rows arrived (and were copied).
        wait_ns: AtomicU64,
        /// One rank's reply plane per landed wave (every rank returns a plane this size).
        reply_plane_bytes: AtomicU64,
        /// Rows carried by landed waves (each wave's row count, counted once, not per rank).
        rows: AtomicU64,
        waves: AtomicU64,
        /// Per rank: prefill units whose reply carried a pace, and the sums of that pace.
        /// Busy is from the unit's arrival on its owner stream (before its input copies) to
        /// its fence; idle is from the previous unit's fence on that stream to this arrival.
        /// Decode units report no pace and are not counted here. When units merge, each
        /// merged member's pace runs from its own arrival to a fence after the shared
        /// launch, so `expert_prefill_units.busy_ns_total` can exceed wall time.
        unit_busy_ns: [AtomicU64; RANKS],
        unit_idle_ns: [AtomicU64; RANKS],
        units: [AtomicU64; RANKS],
    }

    pub static GLOBAL: ExchangeStats = ExchangeStats::new();

    impl ExchangeStats {
        pub const fn new() -> Self {
            const ZERO: AtomicU64 = AtomicU64::new(0);
            Self { staging_ns: ZERO, post_ns: ZERO, wait_ns: ZERO, reply_plane_bytes: ZERO, rows: ZERO, waves: ZERO,
                unit_busy_ns: [ZERO; RANKS], unit_idle_ns: [ZERO; RANKS], units: [ZERO; RANKS] }
        }

        /// One landed wave: its three host times, its rows, one rank's reply plane and the
        /// pace each rank's reply header carried.
        pub fn record_wave(&self, times: &super::WaveTimes, rows: u64, reply_plane_bytes: u64,
            pace: &[Option<(u32, u32)>; RANKS]) {
            self.staging_ns.fetch_add((times.staged.max(0.0) * 1e9) as u64, Ordering::Relaxed);
            self.post_ns.fetch_add((times.posted.max(0.0) * 1e9) as u64, Ordering::Relaxed);
            self.wait_ns.fetch_add((times.received.max(0.0) * 1e9) as u64, Ordering::Relaxed);
            self.reply_plane_bytes.fetch_add(reply_plane_bytes, Ordering::Relaxed);
            self.rows.fetch_add(rows, Ordering::Relaxed);
            self.waves.fetch_add(1, Ordering::Relaxed);
            for (rank, pace) in pace.iter().enumerate() {
                let Some((busy_us, idle_us)) = *pace else { continue };
                self.unit_busy_ns[rank].fetch_add(u64::from(busy_us) * 1000, Ordering::Relaxed);
                self.unit_idle_ns[rank].fetch_add(u64::from(idle_us) * 1000, Ordering::Relaxed);
                self.units[rank].fetch_add(1, Ordering::Relaxed);
            }
        }

        pub fn snapshot(&self) -> serde_json::Value {
            let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
            let ranks = |c: &[AtomicU64; RANKS]| c.iter().map(get).collect::<Vec<_>>();
            serde_json::json!({
                "wave_ns_total": {"staging": get(&self.staging_ns), "post": get(&self.post_ns), "wait": get(&self.wait_ns)},
                "waves_total": get(&self.waves),
                "wave_rows_total": get(&self.rows),
                "reply_plane_bytes_total": get(&self.reply_plane_bytes),
                // Indexed by Spark rank.
                "expert_prefill_units": {
                    "busy_ns_total": ranks(&self.unit_busy_ns),
                    "idle_ns_total": ranks(&self.unit_idle_ns),
                    "units_total": ranks(&self.units),
                },
            })
        }
    }
}

/// Host seconds of one wave on the worker (the transport-timing profile).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WaveTimes {
    /// From the engine's send until its staged copies completed.
    pub staged: f64,
    /// Request build and post.
    pub posted: f64,
    /// From the post until the last rank's rows arrived (and were copied).
    pub received: f64,
}

/// What the worker needs from the GPU and the transport; [`Native`] in
/// serving, a fake in the CPU tests.
pub trait Backend {
    type Wave;
    fn allocation_census(&self) -> cuteafd_transport::TransportAllocationCensus {
        cuteafd_transport::TransportAllocationCensus::unavailable("worker", "backend census is unavailable")
    }
    /// The current value of `counter` (never blocks).
    fn counter(&self, counter: Counter) -> u32;
    /// Builds (from its slot's staging) and posts the job's request.
    fn post(&mut self, job: Job) -> Result<Self::Wave>;
    /// Return the masked decode layer with its own wave. Sequence numbers restart on reconnect.
    fn post_with_trace(&mut self, job: Job, _trace: Option<&super::experts::cache::trace::SwapTrace>) -> Result<(Self::Wave, Option<u32>)> {
        Ok((self.post(job)?, None))
    }
    /// One progress pass over the oldest wave: a pinned rank whose rows are
    /// all in gets its pull descriptor and `arrived` published (its frames
    /// retained until the wave's `release`). `true` once every rank's rows
    /// are in place.
    fn poll(&mut self, wave: &mut Self::Wave, info: &WaveInfo) -> Result<bool>;
    fn payload_bytes(&self, _slot: usize, admitted: usize) -> usize { admitted }
    /// Per rank: the prefill unit pace (busy µs, idle µs) a landed wave's reply
    /// headers carried; `None` for a rank that reported none.
    fn unit_pace(&self, _wave: &Self::Wave) -> [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD] {
        [None; cuteafd_core::MAX_SPARK_WORLD]
    }
    /// Where this backend's landed waves are counted.
    fn stats(&self) -> &exchange_stats::ExchangeStats { &exchange_stats::GLOBAL }
    /// What the wave just posted asks of card and Sparks, if its finish times are wanted.
    fn decode_wave(&mut self) -> Option<DecodeWave> { None }
    fn finished(&mut self, _closed: &Finished) {}
    /// Stores `landed = sequence`.
    fn publish(&mut self, sequence: u32);
    /// Returns retained reply frames whose wave's reduce was consumed; true
    /// when any went back.
    fn release_consumed(&mut self) -> bool { false }
    /// After a failure: clears every pull descriptor, then releases every
    /// wait up to `sequence` (`arrived` of every rank and `landed`).
    fn fail(&mut self, sequence: u32) { self.publish(sequence) }
}

struct Inflight<W> {
    trace_layer: Option<u32>,
    info: WaveInfo,
    wave: W,
    posted: Instant,
    times: WaveTimes,
}

/// Idle passes the worker spins after progress before it may sleep (each
/// pass polls the counters and the CQs: a few tens of microseconds).
const SPIN_PASSES: u32 = 256;
/// Idle passes between clock reads (the no-progress deadline and the sleep
/// decisions are tens of microseconds and up).
const IDLE_CLOCK: u32 = 64;
/// One sleep while a wave cannot complete yet. With the thread's timer slack
/// at 1 us and shallow idle states this wakes within a few microseconds.
const SLEEP: Duration = Duration::from_micros(20);
/// A wave sleeps only through this share of its expected duration (the
/// running mean of the last waves), then spins: completion stays within a
/// spin of the event, while the long middle of a long Spark round trip or GPU
/// stage costs no CPU. A wait first spins through the hybrid window
/// ([`BLOCK_SPIN`](cuteafd_transport::wait_policy::BLOCK_SPIN), 50 ms), so a
/// decode wave (a per-layer round well under that) never sleeps.
const SLEEP_SHARE: f64 = 0.7;
/// Weight of the newest wave in the running means.
const MEAN_WEIGHT: f64 = 0.125;
/// With nothing outstanding it keeps polling this long (a step's layers are
/// queued in one burst), then blocks on its channel.
const IDLE_SPIN: Duration = Duration::from_micros(30);

/// Running means of how long waves take, which decide how long the worker
/// may sleep before a wave can complete.
#[derive(Default)]
struct Pace { round_trip: Option<f64>, staging: Option<f64> }
impl Pace {
    fn add(mean: &mut Option<f64>, sample: f64) {
        *mean = Some(mean.map_or(sample, |mean| mean + MEAN_WEIGHT * (sample - mean)));
    }
    /// Whether a wait that has lasted `age` seconds, of a kind whose mean is
    /// `mean`, may sleep: past the hybrid spin window and still early in its
    /// expected duration.
    fn early(mean: Option<f64>, age: f64) -> bool {
        !cuteafd_transport::wait_policy::block_spins(Duration::from_secs_f64(age))
            && mean.is_some_and(|mean| age < SLEEP_SHARE * mean)
    }
}

/// The worker's loop until its channel closes or a transport error. It never
/// blocks on one condition while another could progress: it posts the oldest
/// job once its staging is complete and its slot's planes are free, and
/// progresses the oldest wave meanwhile. Returns the highest sequence sent.
/// How a worker that did not fail stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The link closed the channel at rest.
    Closed,
    /// The link cancelled (a reset): waves may still be outstanding.
    Cancelled,
}

/// Where the expert pull (#1518) sees jobs, posts and landings; `None` while it is off.
fn pull_stamps() -> Option<&'static super::experts::pull::Stamps> { super::experts::pull_attach::stamps() }

fn look_for_finishes(finish: &mut FinishClock, backend: &mut impl Backend) {
    finish.look(|slot, sequence, cards| (0..cards).all(|card| reached(backend.counter(Counter::CardDone { slot, card }), sequence)));
    for closed in finish.ready.drain(..) { backend.finished(&closed); }
}

#[cfg(any(test, feature = "test-support"))]
fn advance_finish(finish: &mut FinishClock, backend: &mut impl Backend, delta_ns: u64, reply: mpsc::Sender<()>) {
    finish.mock_ns = Some(finish.mock_ns.unwrap_or_default() + delta_ns);
    look_for_finishes(finish, backend);
    let _ = reply.send(());
}

pub fn run_worker<B: Backend>(backend: &mut B, inbox: &mpsc::Receiver<Command>, timeout: Duration,
    timing: bool) -> (Result<Stop>, Option<u32>) {
    run_worker_with_trace(backend, inbox, timeout, timing, super::experts::cache::trace::get(), pull_stamps)
}

fn run_worker_with_trace<'a, B: Backend>(backend: &mut B, inbox: &mpsc::Receiver<Command>, timeout: Duration,
    timing: bool, swap_trace: Option<&super::experts::cache::trace::SwapTrace>,
    pull_stamps: impl Fn() -> Option<&'a super::experts::pull::Stamps>) -> (Result<Stop>, Option<u32>) {
    // What an earlier worker left outstanding will never land.
    if let Some(stamps) = pull_stamps() { stamps.restart(super::experts::pull::now_ns()); }
    let mut queued = VecDeque::<Job>::new();
    let mut inflight = VecDeque::<Inflight<B::Wave>>::new();
    let mut highest: Option<u32> = None;
    // When the current idle stretch began, read every IDLE_CLOCK idle passes
    // (a busy loop must not spend its time reading the clock).
    let mut idle_since: Option<Instant> = None;
    let mut idle_passes = 0u32;
    let mut pace = Pace::default();
    // `--host-wait block` spins through the first `BLOCK_SPIN` of a wave's
    // wait, then paces the polling to its completion; `spin` polls throughout
    // (lowest latency).
    let paced = cuteafd_transport::wait_policy::wait_policy().wait == cuteafd_transport::wait_policy::HostWait::Block;
    // Whether the current wait is early enough to sleep through, and whether
    // the last pass slept (the next one re-decides).
    let (mut early, mut slept) = (false, false);
    // When the last wave landed: a queued job's staging on the GPU cannot
    // finish before that (its slot or stream waits for the landing), so its
    // wait is timed from the later of this and its send (the host runs ahead).
    let mut last_landed = Instant::now();
    // Sleeps taken and seconds slept (the CPU the pacing saved).
    let mut sleeps = (0u64, 0.0f64);
    let mut finish = FinishClock::default();
    let mut replies = swap_trace.map(|trace| trace.replies());
    let result = (|| -> Result<Stop> {
        loop {
            look_for_finishes(&mut finish, backend);
            let mut progressed = false;
            let mut closed = false;
            let empty = queued.is_empty() && inflight.is_empty();
            if empty && idle_passes % IDLE_CLOCK == 0 && idle_since.is_some_and(|since| since.elapsed() >= IDLE_SPIN.max(finish.linger())) {
                // Nothing outstanding: block until the engine sends, and look for a card that isn't done yet now and then.
                let command = match finish.nap() {
                    Some(nap) => match inbox.recv_timeout(nap) {
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        command => command.ok(),
                    },
                    None => inbox.recv().ok(),
                };
                match command {
                    Some(Command::Wave(job)) => {
                        if let Some(stamps) = pull_stamps() { stamps.queued(); }
                        highest = Some(job.sequence); queued.push_back(job); progressed = true;
                    }
                    Some(Command::Cancel) => { backend.release_consumed(); return Ok(Stop::Cancelled); }
                    #[cfg(any(test, feature = "test-support"))]
                    Some(Command::AdvanceFinish(ns, reply)) => advance_finish(&mut finish, backend, ns, reply),
                    Some(Command::Census(reply)) => answer_census(backend, true, reply),
                    None => {
                        // At rest: the frames of reduces already consumed go back now.
                        backend.release_consumed();
                        return Ok(Stop::Closed);
                    }
                }
            }
            loop {
                match inbox.try_recv() {
                    Ok(Command::Wave(job)) => {
                        if let Some(stamps) = pull_stamps() { stamps.queued(); }
                        highest = Some(job.sequence); queued.push_back(job); progressed = true;
                    }
                    // Outstanding waves are given up by the caller (`finish_worker`).
                    Ok(Command::Cancel) => return Ok(Stop::Cancelled),
                    #[cfg(any(test, feature = "test-support"))]
                    Ok(Command::AdvanceFinish(ns, reply)) => advance_finish(&mut finish, backend, ns, reply),
                    Ok(Command::Census(reply)) => answer_census(backend, queued.is_empty() && inflight.is_empty(), reply),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => { closed = true; break; }
                }
            }
            // Reply frames go back to the transport once their reduce ran
            // (before a post, which needs a free receive per rank).
            if backend.release_consumed() { progressed = true; }
            // Post the next job once its rows are staged and its slot's planes are free.
            if let Some(job) = queued.front() {
                let staged = match job.source {
                    Source::Staged { .. } => reached(backend.counter(Counter::Staged(job.slot)), job.sequence),
                    Source::Built(_) => true,
                };
                let free = job.consumed.iter().all(|&(slot, uses)| reached(backend.counter(Counter::Consumed(slot)), uses));
                if staged && free {
                    // After the fence check: the frames of every wave whose
                    // reduce that check saw consumed go back first, so the
                    // post finds their receives (counters only grow).
                    backend.release_consumed();
                    let job = queued.pop_front().expect("front job");
                    let mut info = WaveInfo { sequence: job.sequence, slot: job.slot, rows: job.rows, payload_bytes: job.payload_bytes, slice: job.slice,
                        release: job.release };
                    let mut times = WaveTimes { staged: job.sent.elapsed().as_secs_f64(), ..Default::default() };
                    Pace::add(&mut pace.staging, job.sent.max(last_landed).elapsed().as_secs_f64());
                    let started = Instant::now();
                    if let Some(stamps) = pull_stamps() { stamps.posting(super::experts::pull::now_ns()); }
                    let (wave, trace_layer) = backend.post_with_trace(job, swap_trace)?;
                    info.payload_bytes = backend.payload_bytes(info.slot, info.payload_bytes);
                    times.posted = started.elapsed().as_secs_f64();
                    if let Some(wave) = backend.decode_wave() {
                        let start_ns = super::experts::pull::now_ns().saturating_sub(started.elapsed().as_nanos() as u64);
                        finish.posted(wave, info.slot, info.sequence, start_ns);
                    }
                    inflight.push_back(Inflight { trace_layer, info, wave, posted: Instant::now(), times });
                    progressed = true;
                }
            }
            // Progress the oldest wave.
            if let Some(front) = inflight.front_mut() {
                if backend.poll(&mut front.wave, &front.info)? {
                    let mut done = inflight.pop_front().expect("front wave");
                    done.times.received = done.posted.elapsed().as_secs_f64();
                    Pace::add(&mut pace.round_trip, done.times.received);
                    last_landed = Instant::now();
                    let before_ns = finish.publishing();
                    backend.publish(done.info.sequence);
                    finish.landed(done.info.sequence, before_ns);
                    if let Some(stamps) = pull_stamps() {
                        let ns = super::experts::pull::now_ns();
                        let wave = stamps.landed(ns);
                        if let Some(replies) = &mut replies {
                            let sequence = done.info.sequence;
                            replies.push((ns, wave, sequence, done.trace_layer, done.info.rows,
                                (done.times.posted * 1e9) as u64, (done.times.received * 1e9) as u64));
                        }
                    }
                    // Counted on every landed wave; the `spark exchange wave` line
                    // below stays behind its own flag.
                    backend.stats().record_wave(&done.times, done.info.rows as u64, done.info.payload_bytes as u64,
                        &backend.unit_pace(&done.wave));
                    if timing {
                        tracing::info!(target: "cuteafd::timing", sequence = done.info.sequence, slot = done.info.slot,
                            rows = done.info.rows, staged_us = (done.times.staged * 1e6) as u64,
                            posted_us = (done.times.posted * 1e6) as u64,
                            received_us = (done.times.received * 1e6) as u64, "spark exchange wave");
                    }
                    progressed = true;
                } else { finish.unanswered(front.info.sequence); }
            }
            let empty = queued.is_empty() && inflight.is_empty();
            if closed {
                // The link closed the channel: at rest, or unwinding with
                // waves it will never land.
                ensure!(empty, "Spark exchange closed with {} waves outstanding", queued.len() + inflight.len());
                backend.release_consumed();
                return Ok(Stop::Closed);
            }
            if progressed {
                idle_since = None;
                idle_passes = 0;
                (early, slept) = (false, false);
                continue;
            }
            idle_passes = idle_passes.wrapping_add(1);
            if idle_since.is_none() || idle_passes % IDLE_CLOCK == 0 {
                let since = *idle_since.get_or_insert_with(Instant::now);
                // Waiting on the GPU (staged copies, a pending reduce) or on a
                // reply, which carries its own transport deadline.
                ensure!(empty || since.elapsed() < timeout, "Spark exchange made no progress for {timeout:?}");
            }
            if idle_passes < SPIN_PASSES || empty || !paced {
                std::hint::spin_loop();
                continue;
            }
            // Sleep only while what blocks progress is early in its expected
            // duration: the oldest wave's round trip, or the next job's
            // staging on the GPU. Decided after a sleep or every IDLE_CLOCK
            // passes, so spinning near completion reads no clock.
            if slept || idle_passes % IDLE_CLOCK == 0 {
                early = match (inflight.front(), queued.front()) {
                    (Some(wave), _) => Pace::early(pace.round_trip, wave.posted.elapsed().as_secs_f64()),
                    (None, Some(job)) => Pace::early(pace.staging, job.sent.max(last_landed).elapsed().as_secs_f64()),
                    (None, None) => false,
                };
            }
            slept = early;
            if early {
                let started = Instant::now();
                std::thread::sleep(SLEEP);
                sleeps.0 += 1;
                sleeps.1 += started.elapsed().as_secs_f64();
            } else { std::hint::spin_loop(); }
        }
    })();
    finish.stop();
    for closed in finish.ready.drain(..) { backend.finished(&closed); }
    tracing::debug!(sleeps = sleeps.0, slept_ms = sleeps.1 * 1e3, round_trip_us = pace.round_trip.map(|m| m * 1e6),
        staging_us = pace.staging.map(|m| m * 1e6), "Spark exchange worker pacing");
    #[cfg(any(test, feature = "test-support"))]
    eprintln!("worker pacing: {} sleeps, {:.1} ms slept, round trip {:?} us, staging {:?} us", sleeps.0, sleeps.1 * 1e3,
        pace.round_trip.map(|m| (m * 1e6) as u64), pace.staging.map(|m| (m * 1e6) as u64));
    (result, highest)
}

/// After a failure: release every wait queued for `highest` and every wave
/// the engine still sends, so no stream waits forever, until the channel closes.
fn release_until_closed<B: Backend>(backend: &mut B, inbox: &mpsc::Receiver<Command>, highest: Option<u32>) {
    if let Some(highest) = highest { backend.fail(highest); }
    while let Ok(command) = inbox.recv() {
        match command {
            Command::Wave(job) => backend.fail(job.sequence),
            Command::Census(reply) => { let _ = reply.send(cuteafd_transport::TransportAllocationCensus::unavailable(
                "worker", "worker is stopping after cancel or failure")); }
            #[cfg(any(test, feature = "test-support"))]
            Command::AdvanceFinish(..) => {}
            Command::Cancel => {}
        }
    }
}

/// The one message that releases a running worker's waits without a failure
/// ([`Waves::release_waits`]; a reset's [`Waves::cancel`] sends the same).
fn send_release(jobs: Option<&mpsc::Sender<Command>>) {
    // A worker that already failed has hung up; it released its waits then.
    if let Some(jobs) = jobs { let _ = jobs.send(Command::Cancel); }
}

/// The teardown order of a prefill unit chain. One that
/// did not complete (an error, a drain that ran out its bound, a dropped
/// future) may sit on a device wait for a Spark wave that is not coming
/// (`cuda_stream_wait_value32` on `Landed`/`Arrived`). The worker releases
/// that wait only at its own no-progress bound (the transport's response
/// deadline, 120 s), which is longer than the unit drain's 60 s, so a drain
/// before the release runs out and the owner aborts. Here the waits are
/// released first (`release_waits`, a cancel: no health failure), then every
/// chain drains. A completed chain only drains. The first drain failure is
/// returned: a wait that never released even after the release (the caller
/// aborts on it, as before).
pub fn drain_unit_chains(complete: bool, release_waits: impl FnOnce(),
    drains: impl IntoIterator<Item = Result<()>>) -> Result<()> {
    if !complete { release_waits(); }
    for drain in drains { drain?; }
    Ok(())
}

/// The worker's exit: a failure marks the process unhealthy (other lanes may
/// still own queued work from the failed pass) and abandons the transport's
/// waves; a cancel gives its outstanding waves up without a failure. Either
/// way the transport quiesces QPs WITHOUT freeing CUDA-pinned endpoint memory
/// (`cudaFreeHost` would block on streams still waiting for `Landed`/`Arrived`
/// and deadlock before `release_until_closed` can store them), and then every
/// queued wait is released until the link closes the channel.
fn finish_worker<T: Transport>(native: &mut Native<T>, inbox: &mpsc::Receiver<Command>,
    result: Result<Stop>, highest: Option<u32>) -> Result<()> {
    match result {
        Ok(Stop::Closed) => Ok(()),
        Ok(Stop::Cancelled) => {
            native.transport.cancel();
            release_until_closed(native, inbox, highest);
            Ok(())
        }
        Err(error) => {
            cuteafd_transport::health::record_failure(format!("Spark exchange: {error:#}"));
            tracing::error!(error = %format!("{error:#}"), "Spark exchange failed");
            native.transport.abandon();
            release_until_closed(native, inbox, highest);
            Err(error)
        }
    }
}

/// A reply frame the worker keeps until its wave's reduce ran: the payload's
/// length and, when it lies in mapped pinned host memory, the address a
/// kernel reads it at (UVA: the host address, checked at [`Waves::start`]).
pub trait ReplyFrame: Send + 'static {
    fn len(&self) -> usize;
    fn device_address(&self) -> Option<u64>;
    fn allocation_census(&self, owner: &str) -> cuteafd_transport::TransportAllocationCensus {
        cuteafd_transport::TransportAllocationCensus::unavailable(owner, "retained frame census is unavailable")
    }
}

impl ReplyFrame for VerbsHostProtocolV2ResponsePayload {
    fn allocation_census(&self, owner: &str) -> cuteafd_transport::TransportAllocationCensus {
        VerbsHostProtocolV2ResponsePayload::allocation_census(self, owner)
    }
    fn len(&self) -> usize { self.as_ref().len() }
    fn device_address(&self) -> Option<u64> {
        self.pinned_host_buffer().filter(|buffer| buffer.flags & cuteafd_ffi::CUTEAFD_HOST_BUFFER_FLAG_MAPPED != 0)
            .map(|buffer| buffer.ptr as u64)
    }
}

/// The Spark side of the worker: posts a request and progresses its wave.
/// [`SparkExperts`] in serving; an in-process echo in the GPU exchange test.
pub trait Transport: Send + 'static {
    type Wave: Send;
    type Frame: ReplyFrame;
    fn allocation_census(&self) -> cuteafd_transport::TransportAllocationCensus {
        cuteafd_transport::TransportAllocationCensus::unavailable("transport", "transport census is unavailable")
    }
    /// Posts `request`; `landing` places the payload of each GPU-landing rank
    /// at that slice of its registered range.
    fn dispatch(&mut self, request: &ExpertProtocolV2Request, landing: Option<&[cuteafd_transport::LandingSlice]>)
        -> Result<Self::Wave>;
    /// One non-blocking pass: arrived rows go to `sink(rank, first row,
    /// frame)`, which keeps the frame; `Some(landed ranks)` once every
    /// rank's rows arrived.
    fn poll(&mut self, wave: &mut Self::Wave, sink: &mut dyn FnMut(usize, u32, Self::Frame) -> Result<()>)
        -> Result<Option<u8>>;
    /// Per rank: the unit pace a wave's reply headers carried so far.
    fn unit_pace(_wave: &Self::Wave) -> [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD] {
        [None; cuteafd_core::MAX_SPARK_WORLD]
    }
    /// The response deadline every wave is held to.
    fn timeout(&self) -> Duration;
    /// Gives up every outstanding wave (after a failure). Must quiesce QPs
    /// without calling any synchronizing CUDA API (e.g. `cudaFreeHost`), because
    /// engine streams remain blocked on `Counter::Landed`/`Arrived` until
    /// `release_until_closed` runs immediately after.
    fn abandon(&mut self);
    /// Gives up every outstanding wave for a deliberate reset: nothing failed.
    /// Same non-CUDA-blocking quiesce contract as [`Self::abandon`].
    fn cancel(&mut self) { self.abandon() }
    /// Per rank: reply frames its receive ring lets consumers keep at once
    /// (0: frames are copies, which keep no receive).
    fn retained_reply_slots(&self) -> Vec<usize>;
    /// Whether every rank sends a request's device payload
    /// ([`cuteafd_transport::DevicePayload`]) from device memory.
    fn sends_device_payloads(&self) -> bool { false }
}

impl Transport for SparkExperts {
    fn allocation_census(&self) -> cuteafd_transport::TransportAllocationCensus {
        SparkExperts::allocation_census(self)
    }
    type Wave = (SparkExpertWave, WaveReceipt);
    type Frame = VerbsHostProtocolV2ResponsePayload;
    fn dispatch(&mut self, request: &ExpertProtocolV2Request, landing: Option<&[cuteafd_transport::LandingSlice]>)
        -> Result<Self::Wave> {
        Ok((self.dispatch_wave_at(request, landing)?, WaveReceipt::default()))
    }
    /// Every rank lands its replies in device memory, so its NIC already
    /// holds a registration of this GPU's memory.
    fn sends_device_payloads(&self) -> bool {
        let landing = self.gpu_landing_ranks();
        !landing.is_empty() && landing.iter().all(|&device| device)
    }
    fn poll(&mut self, wave: &mut Self::Wave, sink: &mut dyn FnMut(usize, u32, Self::Frame) -> Result<()>)
        -> Result<Option<u8>> {
        let (wave, receipt) = wave;
        let done = self.poll_wave(wave, receipt, |rank, first, payload| sink(rank, first, payload))?;
        Ok(done.then_some(receipt.landed))
    }
    fn unit_pace(wave: &Self::Wave) -> [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD] { wave.1.pace }
    fn timeout(&self) -> Duration { SparkExperts::timeout(self) }
    fn abandon(&mut self) { self.abandon_waves("Spark exchange failed with waves in flight"); }
    fn cancel(&mut self) { self.cancel_waves(); }
    fn retained_reply_slots(&self) -> Vec<usize> { SparkExperts::retained_reply_slots(self) }
}

/// Bytes of one rank's pull descriptor ([`PullFrames`]) in the mapped block.
const PULL_STRIDE: usize = 128;
const _: () = assert!(std::mem::size_of::<PullFrames>() <= PULL_STRIDE);

/// The mapped pull descriptors: one [`PullFrames`] per (admitted slot, rank),
/// written by the worker, read by pull kernels when they run.
#[derive(Clone, Copy)]
pub struct Pulls { base: usize }

impl Pulls {
    fn bytes(slots: usize) -> usize { slots * MAX_INTAKE_RANKS * PULL_STRIDE }
    fn at(self, slot: usize, rank: usize) -> *mut PullFrames {
        (self.base + (slot * MAX_INTAKE_RANKS + rank) * PULL_STRIDE) as *mut PullFrames
    }
    /// Publishes `rank`'s frames of the wave in `slot`.
    fn write(self, slot: usize, rank: usize, frames: &[PullEntry]) {
        let mut reply = PullFrames { count: frames.len() as u32, ..Default::default() };
        reply.frame[..frames.len()].copy_from_slice(frames);
        // SAFETY: an aligned descriptor of the live block; no pull of this
        // slot runs until `arrived[rank]` reaches the wave (stored after this),
        // and the slot's previous wave's pulls completed before its consumed.
        unsafe { std::ptr::write_volatile(self.at(slot, rank), reply) };
    }
    /// Clears every descriptor: a pull that runs afterwards copies nothing.
    /// W48-12 (2026-10-30): a link whose ranks all land in device memory has
    /// no descriptor block (`base` 0, see `Native`'s construction); clearing
    /// it wrote through a null pointer when a wave failed (p10.4.2 segfault
    /// in `spark-exchange` on a client disconnect during a parked prefill).
    fn clear(self, slots: usize) {
        if self.base == 0 { return; }
        for slot in 0..slots {
            for rank in 0..MAX_INTAKE_RANKS {
                // SAFETY: as `write`; a racing pull reads the old (retained)
                // frames or none (a zero source copies nothing).
                unsafe { std::ptr::write_volatile(std::ptr::addr_of_mut!((*self.at(slot, rank)).count), 0) };
            }
        }
    }
}

/// Every pinned rank's receive ring must hold a reply frame of every wave
/// between its post and its reduce. Every wave on a link, decode and prefill
/// alike, goes through its one exchange and takes one of its `slots` admitted
/// return slots, and a slot's next wave is posted only after the slot's
/// previous reduce released its frames, so at most `slots` waves hold frames
/// on a ring at once, whatever mix of decode steps and prefill units is in
/// flight. (Another lane's link has its own QPs, so its own rings.) A
/// shallower ring would leave a wave without a posted receive while the
/// frames that free one wait for a later wave's reduce.
pub fn check_reply_ring(depths: &[usize], pinned: u8, slots: usize) -> Result<()> {
    for (rank, &depth) in depths.iter().enumerate() {
        if pinned & (1 << rank) != 0 && depth != 0 && depth < slots {
            return Err(WaveError::RingDepth { rank, depth, slots }.into());
        }
    }
    Ok(())
}

/// A wave's reply frames, retained until its reduce was consumed.
struct Retained<F> {
    slot: usize,
    release: u32,
    frames: Vec<F>,
}

/// Whether card and Sparks note when they are done with each masked decode wave: for swaps, not for a fixed map.
fn times_waves(observer: &Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>) -> bool {
    observer.as_ref().is_some_and(|observer| observer.is_timed())
}

/// The worker's backend over a [`Transport`]: the slots' request staging,
/// the pull descriptors, the retained reply frames and the control counters.
struct Native<T: Transport> {
    transport: T,
    reply_formats: cuteafd_core::spark_reply::SparkReplyFormats,
    reply_payloads: Vec<usize>,
    prefill_rows: u64,
    compressed_prefill_rows: u64,
    mixed_decode_rows: u64,
    timing: bool,
    arenas: Vec<StagingArena>,
    /// Zeroes as long as a request slot: what the request builder is given
    /// for the rows of an in-place wave, whose real rows stay in device
    /// memory. Never sent, and its pages are never touched.
    unstaged_rows: bytes::Bytes,
    words: Words,
    pulls: Pulls,
    /// Admitted slots (the descriptor block's extent).
    slots: usize,
    ranks: usize,
    row_bytes: usize,
    /// Bit r: rank r lands in device memory; others arrive pinned.
    landing: u8,
    /// Whether the GPU-landing ranks' ranges are placed (each wave's request
    /// names its slice); false only for legacy rotating landings.
    placed: bool,
    /// The oldest wave's arrived frames per rank: (bytes, frames).
    receiving: Vec<(usize, Vec<PullEntry>, Vec<T::Frame>)>,
    /// Landed waves' frames, oldest first, until their reduce was consumed.
    retained: VecDeque<Retained<T::Frame>>,
    /// Counts the masked decode waves: for the swaps with `EXPERT_SWAP_BOUNDARY=on`, and with `static` for the next start.
    route_observer: Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>,
    /// The decode wave just posted, until the worker takes it.
    decode_wave: Option<DecodeWave>,
    /// Test-only artificial delay before reading a slot's staged routes (`MockExchange::set_pre_read_delay`).
    #[cfg(any(test, feature = "test-support"))]
    pre_read_delay_ns: Arc<std::sync::atomic::AtomicU64>,
}

impl<T: Transport> Native<T> {
    /// Every frame still held (after the worker ended): the wave being received
    /// and the retained ones.
    fn frames(&mut self) -> Vec<T::Frame> {
        let mut frames: Vec<T::Frame> = self.retained.drain(..).flat_map(|retained| retained.frames).collect();
        for (_, _, receiving) in &mut self.receiving { frames.append(receiving); }
        frames
    }
}

impl<T: Transport> Backend for Native<T> {
    type Wave = T::Wave;

    fn allocation_census(&self) -> cuteafd_transport::TransportAllocationCensus {
        let mut census = self.transport.allocation_census();
        for (rank, (_, _, frames)) in self.receiving.iter().enumerate() {
            for (index, frame) in frames.iter().enumerate() {
                census.extend(frame.allocation_census(&format!("receiving.{rank}.{index}")));
            }
        }
        for (wave, retained) in self.retained.iter().enumerate() {
            for (index, frame) in retained.frames.iter().enumerate() {
                census.extend(frame.allocation_census(&format!("retained.{wave}.{index}")));
            }
        }
        // The link combines any engine-held frames before resolving the audit.
        census
    }

    fn counter(&self, counter: Counter) -> u32 { self.words.load(counter) }

    fn post(&mut self, job: Job) -> Result<Self::Wave> {
        Ok(self.post_with_trace(job, super::experts::cache::trace::get())?.0)
    }

    fn post_with_trace(&mut self, job: Job, swap_trace: Option<&super::experts::cache::trace::SwapTrace>) -> Result<(Self::Wave, Option<u32>)> {
        let mut trace_layer = None;
        let staged_ns = swap_trace.map_or(0, |_| super::experts::pull::now_ns());
        let expected_reply = match &job.source {
            Source::Staged { combined_reply, .. } => Some(*combined_reply),
            Source::Built(_) => None,
        };
        let mut request = match job.source {
            Source::Built(request) => request,
            Source::Staged { layout, build, in_place, .. } => {
                let arena = &self.arenas[job.slot];
                // The slot's previous request was released when its wave landed.
                ensure!(arena.writable(), "staging arena {} is still viewed by an unfinished request", job.slot);
                // SAFETY: `staged[slot]` reached this wave, so the engine's
                // copies into the arena are complete; the next copies into it
                // wait (on the GPU) for this wave's landing.
                // In place, that is the routes only: the arena's rows were
                // never written and no host view of them is made.
                #[cfg(any(test, feature = "test-support"))]
                {
                    let delay_ns = self.pre_read_delay_ns.load(Ordering::Acquire);
                    if delay_ns > 0 {
                        std::thread::sleep(Duration::from_nanos(delay_ns));
                    }
                }
                let staged_bytes = if in_place.is_some() { layout.route_meta_bytes() } else { layout.bytes };
                let staged = unsafe { arena.read(staged_bytes)? };
                let routes = layout.routes(staged)?;
                let masks = layout.masks(staged)?;
                let mut req = match in_place {
                    Some(payload) => {
                        ensure!(layout.wire_bytes <= self.unstaged_rows.len(),
                            "in-place wave of {} bytes exceeds the link's {}-byte request slot",
                            layout.wire_bytes, self.unstaged_rows.len());
                        build(routes, self.unstaged_rows.slice(..layout.wire_bytes))?.with_device_payload(payload)?
                    }
                    None => build(routes, arena.payload(layout.route_meta_bytes(), layout.wire_bytes)?)?,
                };
                if let Some(masks) = masks {
                    req = req.with_masked_routes(masks)?;
                }
                req
            }
        };
        if let Some(expected) = expected_reply {
            let actual = request.header.flags & cuteafd_transport::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES == 0
                && combined_reply_eligible(request.rows.iter().map(|row|
                (row.source_request_id, row.source_kind == cuteafd_transport::ExpertV2SourceKind::Prefill)));
            ensure!(expected == actual, "Spark host reply eligibility differs from built request");
        }
        let mut payload_bytes = job.payload_bytes;
        self.words.store(Counter::ReplyFormat(job.slot), 0);
        let combined = request.header.flags & cuteafd_transport::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES == 0;
        if combined {
            let explicit = self.reply_formats.prefill.is_some() || self.reply_formats.decode.is_some();
            let decision = if explicit { request.select_combined_reply(self.reply_formats)? } else {
                self.reply_formats.combined(request.rows.iter().map(|row|
                    (row.source_request_id, row.source_kind == cuteafd_transport::ExpertV2SourceKind::Prefill)))
            };
            static MIXED_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if decision.mixed && !MIXED_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(format = %decision.format,
                    "mixed-phase Spark unit uses decode reply selection (once per launch)");
            }
            if explicit {
                self.prefill_rows += decision.prefill_rows as u64;
                self.mixed_decode_rows += if decision.mixed { decision.prefill_rows as u64 } else { 0 };
                if decision.format != cuteafd_core::SparkReplyFormat::Bf16 {
                    self.compressed_prefill_rows += decision.prefill_rows as u64;
                }
                payload_bytes = job.rows * decision.format.row_bytes(request.header.hidden_dim as usize)
                    .context("invalid combined reply width")?;
                self.words.store(Counter::ReplyFormat(job.slot), match decision.format {
                    cuteafd_core::SparkReplyFormat::Bf16 => 0,
                    cuteafd_core::SparkReplyFormat::Fp8 => 1,
                    cuteafd_core::SparkReplyFormat::Nvfp4 => 2,
                    // select_combined_reply above refuses it.
                    cuteafd_core::SparkReplyFormat::I8 | cuteafd_core::SparkReplyFormat::I6 =>
                        unreachable!("a combined Spark reply has no {} format", decision.format),
                });
                if decision.prefill_rows != 0 {
                    tracing::info!(target: "cuteafd::spark_reply", sequence = job.sequence, format = %decision.format,
                        prefill_rows = self.prefill_rows, compressed_prefill_rows = self.compressed_prefill_rows,
                        mixed_decode_rows = self.mixed_decode_rows,
                        mixed_decode_fraction = self.mixed_decode_rows as f64 / self.prefill_rows as f64,
                        "Spark reply prefill rows (cumulative per link)");
                }
            }
        }
        self.reply_payloads[job.slot] = payload_bytes;
        validate_payload(payload_bytes, job.slice.1)?;
        ensure!(request.header.row_count as usize == job.rows, "wave request rows differ from admission");
        let slices = (self.placed && self.landing != 0).then(|| vec![cuteafd_transport::LandingSlice {
            offset: job.slice.0, bytes: payload_bytes }; self.ranks]);
        let wave = self.transport.dispatch(&request, slices.as_deref())?;
        let prefill = request.rows.first().is_some_and(|row| row.source_kind == cuteafd_transport::ExpertV2SourceKind::Prefill);
        if let Some(stamps) = pull_stamps() { stamps.at(request.header.layer_id, prefill); }
        // Record masked route telemetry AFTER RDMA dispatch, prefill apart from decode (zero critical-path latency,
        // borrowing `request.route_masks` directly with zero per-wave allocation!).
        if let Some(masks) = request.route_masks.as_deref() {
            let rows = request.header.row_count as usize;
            if rows > 0 && request.routes.len() % rows == 0 {
                let topk = request.routes.len() / rows;
                // The hit rate and the swap trace describe decode, whose waves the swaps are chosen by.
                if !prefill {
                    crate::shared::experts::cache::route_observer::CACHE_STATS.record(topk, masks, !times_waves(&self.route_observer));
                }
                if let Some(observer) = self.route_observer.as_deref().and_then(|observer| observer.for_phase(prefill)) {
                    let wave = observer.record_masked_wave(
                        request.header.layer_id as usize,
                        topk,
                        &request.routes,
                        masks,
                    );
                    self.decode_wave = wave.filter(|_| !prefill);
                }
                if let Some(trace) = swap_trace.filter(|_| !prefill) {
                    trace_layer = Some(request.header.layer_id as u32);
                    trace.posted(job.sequence, request.header.layer_id as u32, topk, &request.routes, masks, staged_ns);
                }
            }
        } else if !prefill {
            if let Some(observer) = &self.route_observer {
                observer.record_remote_wave(request.header.layer_id as usize, &request.routes);
            }
        }
        if self.timing {
            tracing::info!(target: "cuteafd::timing", sequence = job.sequence, slot = job.slot,
                rows = job.rows, request_id = request.header.request_id, layer_id = request.header.layer_id,
                payload_bytes, "spark exchange wave posted");
        }
        Ok((wave, trace_layer))
    }

    fn payload_bytes(&self, slot: usize, _admitted: usize) -> usize { self.reply_payloads[slot] }

    fn unit_pace(&self, wave: &Self::Wave) -> [Option<(u32, u32)>; cuteafd_core::MAX_SPARK_WORLD] {
        T::unit_pace(wave)
    }

    fn poll(&mut self, wave: &mut Self::Wave, info: &WaveInfo) -> Result<bool> {
        let (ranks, row_bytes, landing, words, pulls) = (self.ranks, self.row_bytes, self.landing, self.words, self.pulls);
        let plane_bytes = info.payload_bytes;
        validate_payload(plane_bytes, info.slice.1)?;
        let receiving = &mut self.receiving;
        let timing = self.timing;
        let done = self.transport.poll(wave, &mut |rank, first, frame| {
            ensure!(rank < ranks && landing & (1 << rank) == 0,
                "rank {rank} arrived in host memory but its link lands it in device memory");
            let bytes = frame.len();
            if plane_bytes != info.rows * row_bytes {
                ensure!(first == 0 && bytes == plane_bytes, "variable reply plane must arrive whole at offset zero");
            }
            let offset = upload_offset(ranks, rank, first, row_bytes, bytes, plane_bytes)?;
            let source = frame.device_address()
                .with_context(|| format!("rank {rank}'s reply frame is not in mapped pinned memory"))?;
            let (received, entries, frames) = &mut receiving[rank];
            ensure!(entries.len() < PULL_MAX_FRAMES, WaveError::Frames { rank, frames: entries.len() + 1 });
            entries.push(PullEntry { source, offset: offset as u64, bytes: bytes as u64 });
            frames.push(frame);
            *received += bytes;
            if *received == plane_bytes {
                if timing {
                    tracing::info!(target: "cuteafd::timing", sequence = info.sequence, slot = info.slot,
                        rows = info.rows, rank, payload_bytes = plane_bytes, frames = entries.len(),
                        "spark exchange rank arrived");
                }
                // The rank's rows are all in: its pull may run now. The
                // frames stay in their receive slots until the reduce.
                pulls.write(info.slot, rank, entries);
                if !reached(words.load(Counter::Arrived(rank)), info.sequence) {
                    words.store(Counter::Arrived(rank), info.sequence);
                }
            }
            Ok(())
        })?;
        let Some(landed) = done else { return Ok(false) };
        ensure!(landed == self.landing,
            "ranks {landed:#b} landed in device memory; the link expects {:#b}", self.landing);
        let mut frames = Vec::new();
        for (rank, (received, entries, held)) in self.receiving.iter_mut().enumerate().take(ranks) {
            if landing & (1 << rank) != 0 { continue; }
            ensure!(*received == plane_bytes, "rank {rank} finished with {received} of {plane_bytes} bytes");
            *received = 0;
            entries.clear();
            frames.append(held);
        }
        self.retained.push_back(Retained { slot: info.slot, release: info.release, frames });
        Ok(true)
    }

    fn decode_wave(&mut self) -> Option<DecodeWave> { self.decode_wave.take() }

    fn finished(&mut self, closed: &Finished) {
        crate::shared::experts::cache::route_observer::CACHE_STATS.finished(closed);
        if let Some(observer) = &self.route_observer { observer.finished(closed); }
        if let Some(trace) = crate::shared::experts::cache::trace::get() { trace.finished(closed); }
    }

    fn publish(&mut self, sequence: u32) {
        if let Some(trace) = crate::shared::experts::cache::trace::get() { trace.landed(sequence); }
        // Ranks in device memory: the NIC's writes completed before their
        // completions were polled (GPUDirect writes ordered for consumers,
        // checked at the landing probe); pinned ranks: published per rank above.
        if !reached(self.words.load(Counter::Landed), sequence) {
            self.words.store(Counter::Landed, sequence);
        }
    }

    fn release_consumed(&mut self) -> bool {
        let words = self.words;
        let before = self.retained.len();
        // A wave's frames go back once its reduce (and so its pulls) ran.
        self.retained.retain(|retained| !reached(words.load(Counter::Consumed(retained.slot)), retained.release));
        self.retained.len() != before
    }

    fn fail(&mut self, sequence: u32) {
        // Descriptors first: a pull released below copies nothing. Frames stay
        // held (a pull may be reading them) until the link's streams drained.
        self.pulls.clear(self.slots);
        for rank in 0..self.ranks {
            if !reached(self.words.load(Counter::Arrived(rank)), sequence) {
                self.words.store(Counter::Arrived(rank), sequence);
            }
        }
        self.publish(sequence);
    }
}

/// What a link hands its exchange: each rank's reserve range and the
/// admitted/current cut of it ([`SlotGeometry`]) the worker lands in.
pub struct Intake {
    /// Physical link can carry prefill; dedicated decode/verify links are false.
    pub prefill: bool,
    pub ranks: usize,
    pub row_bytes: usize,
    /// Per rank: the device range every return slot is a slice of.
    pub ranges: Vec<CuteafdDeviceBuffer>,
    pub geometry: SlotGeometry,
    /// Bit r: rank r lands in device memory.
    pub landing: u8,
    /// The GPU-landing ranks' ranges are placed: each request names its slice
    /// ([`cuteafd_transport::DeviceLanding::placed`]). False keeps a legacy
    /// rotating landing.
    pub placed: bool,
    /// The slot the transport's next wave lands in (a rotating landing's phase).
    pub next_slot: usize,
    /// Whether this link's staging slots reserve cold-route mask bytes (#1520 §5.4).
    pub masked_routes: bool,
}

impl Intake {
    fn reply_format(&self) -> cuteafd_core::SparkReplyFormat {
        let formats = cuteafd_core::spark_reply::requested();
        if self.prefill { formats.prefill(false) } else { formats.decode() }
    }

    fn pinned(&self) -> u8 {
        let all = if self.ranks == 8 { u8::MAX } else { (1u8 << self.ranks) - 1 };
        all & !self.landing
    }

    /// Rank planes of `slot` under the current cut, in rank order.
    pub fn slot_planes(&self, slot: usize) -> Vec<CuteafdDeviceBuffer> {
        let (offset, bytes) = self.geometry.slice(slot, self.row_bytes);
        self.ranges.iter().map(|range| CuteafdDeviceBuffer { ptr: (range.ptr as usize + offset) as *mut c_void,
            bytes, ..*range }).collect()
    }
}

/// Runs the compact reducer once over slot 0's planes on a scratch stream
/// with nothing pending, so its module is loaded before any decode step
/// queues a reduce behind an exchange wait.
fn warm_reducer(library: &NativeLibrary, intake: &Intake) -> Result<()> {
    let mut pointers = [std::ptr::null::<u16>(); MAX_INTAKE_RANKS];
    for (pointer, plane) in pointers.iter_mut().zip(&intake.slot_planes(0)) { *pointer = plane.ptr.cast(); }
    let output = crate::shared::memory::DeviceAllocation::new(library, intake.row_bytes.max(256), Tag::workspace("shared/reducer-warm"))?;
    let stream = crate::shared::spark_intake::WarmStream::new(library)?;
    // SAFETY: slot 0's planes and the output hold one row; the stream is
    // drained (finish) before either can be released.
    unsafe {
        library.v41_compact_reducer()?.reduce_planes(pointers, intake.ranks as u32, std::ptr::null(),
            output.buffer.ptr.cast(), 1, stream.raw())?;
    }
    stream.finish()
}

/// Inputs and scratch of queued waits, pulls and codec kernels. The intake retains this
/// owner beyond a consuming Waves::close until terminal consumer drainage.
pub struct ExchangeStorage<'a> {
    control: HostAllocation<'a>,
    pull_block: Option<HostAllocation<'a>>,
    reply_reduce: Option<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>>,
    geometry: SlotGeometry,
    prefill: bool,
    format: cuteafd_core::SparkReplyFormat,
}
impl<'a> ExchangeStorage<'a> {
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        inventory.backed_pinned(&format!("{name}.control"), self.control.buffer, self.control.buffer)?;
        if let Some(block) = &self.pull_block {
            inventory.backed_pinned(&format!("{name}.pull"), block.buffer, block.buffer)?;
        }
        Ok(())
    }

    pub fn allocation_aliases(&self, census: &mut crate::shared::memory::receipts::Census,
        devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>, name: &str) -> Result<()> {
        for (field, owner) in [("control", Some(&self.control)), ("pull", self.pull_block.as_ref())] {
            if let Some(owner) = owner {
                census.mapped_pinned(owner.library, devices, format!("{name}.{field}.mapped"), owner.buffer)?;
            }
        }
        Ok(())
    }

    pub fn new(library: &'a NativeLibrary, intake: &Intake) -> Result<Self> {
        let slots = intake.geometry.slots();
        let pinned = intake.pinned() != 0;
        let format = intake.reply_format();
        let _scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
        let control = HostAllocation::new(library, Counter::words(slots) * LINE, Tag::transport("shared/spark-wave-control"))?;
        let pull_block = pinned.then(|| HostAllocation::new(library, Pulls::bytes(slots), Tag::transport("shared/spark-wave-pulls"))).transpose()?;
        if let Some(block) = &pull_block {
            let alias = library.cuda_host_buffer_device_alias(block.buffer)?;
            ensure!(alias.ptr == block.buffer.ptr,
                "mapped pinned memory is not device-visible at its host address (no unified addressing)");
        }
        let reply_reduce = if combined_codec_enabled(intake, format) {
            Some(std::rc::Rc::new(library.programs()?.bound("expert_reply_reduce",
                &["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "shared", "out", "mode"])?))
        } else { None };
        Ok(Self { control, pull_block, reply_reduce, geometry: intake.geometry.clone(), prefill: intake.prefill, format })
    }

    pub fn matches(&self, intake: &Intake) -> bool {
        self.geometry == intake.geometry && self.prefill == intake.prefill
            && self.format == intake.reply_format() && self.pull_block.is_some() == (intake.pinned() != 0)
    }

    /// Only after the previous worker joined and every consumer drained.
    pub fn reset_drained(&self) {
        // SAFETY: the sole intake owner calls this before handing a clone to
        // a new Waves; its old worker and consumer streams have drained.
        unsafe {
            std::ptr::write_bytes(self.control.buffer.ptr.cast::<u8>(), 0, self.control.buffer.bytes);
            if let Some(block) = &self.pull_block {
                std::ptr::write_bytes(block.buffer.ptr.cast::<u8>(), 0, block.buffer.bytes);
            }
        }
    }
}

fn combined_codec_enabled(_intake: &Intake, format: cuteafd_core::SparkReplyFormat) -> bool {
    (format != cuteafd_core::SparkReplyFormat::Bf16 || cuteafd_core::spark_reply::requested().can_compress())
        && !cuteafd_core::expert_geometry().partial_replies()
        && !cuteafd_core::expert_geometry().fp32_combined_reply()
}

/// A link's persistent exchange: the engine side of the worker.
pub struct Waves<'a> {
    library: &'a NativeLibrary,
    /// CUDA device owning this Spark link's intake planes, landing stream, and timing events.
    device_id: i32,
    /// Dropped first: closing it ends the worker, joined in `Drop`.
    jobs: Option<Arc<mpsc::Sender<Command>>>,
    worker: Option<std::thread::JoinHandle<(Box<dyn std::any::Any + Send>, Result<()>)>>,
    /// Also retained by SparkIntake until all consumer streams drained.
    _storage: std::rc::Rc<ExchangeStorage<'a>>,
    words: Words,
    arenas: Vec<StagingArena>,
    /// Per slot: the request arena's device alias (mapped pinned memory).
    arena_alias: Vec<usize>,
    pulls: Option<Pulls>,
    /// Bit r: rank r's rows arrive in pinned host memory and are pulled.
    pinned: u8,
    /// Per rank: the range its return slots live in.
    ranges: Vec<CuteafdDeviceBuffer>,
    geometry: SlotGeometry,
    /// Per slot: the layout of its last staged wave (route bytes for probes).
    layouts: Vec<Option<RouteStaging>>,
    /// Per slot: landed and not yet marked consumed.
    unread: Vec<bool>,
    /// Per slot: waves consumed from it (the worker posts the slot's next
    /// wave once `consumed[slot]` reaches this).
    uses: Vec<u32>,
    ranks: usize,
    row_bytes: usize,
    next_slot: usize,
    sequence: u32,
    /// Per outstanding wave: sequence, slot and the pinned ranks whose pull
    /// is already queued ([`Self::pull_arrived`]).
    outstanding: VecDeque<(u32, usize, u8)>,
    /// The workers' installed grouping, fixed at bootstrap.
    grouping: Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>,
    /// [`Self::release_waits`] ran; no wave is sent
    /// until the link resets (a new exchange).
    released: bool,
    /// The transport sends device payloads ([`Self::send_from`]).
    in_place: bool,
    /// Whether this exchange's link was bootstrapped with mask staging (#1520 §5.4).
    masked_routes: bool,
    /// Masked waves are timed: the link has a route observer that wants it.
    timed: bool,
    /// Per wave out in place: its sequence and its plane's mark ([`RequestPlane`]).
    sent_from: Vec<(u32, Arc<std::sync::atomic::AtomicBool>)>,
    /// Card times of masked waves, only under the expert swap trace.
    clock: Option<crate::shared::experts::cache::trace::WaveClock<'a>>,
    /// CPU-only [`test_support::MockExchange`]: wait on the host for `Counter::Landed` at the
    /// same `submit` and `land` points where a real GPU stream blocks in `cuStreamWaitValue32`.
    #[cfg(any(test, feature = "test-support"))]
    mock_wait: bool,
}

fn native_initialize_before_waits(library: &NativeLibrary) -> Result<()> {
    ensure!(library.native_modules_preloaded()?,
        "native modules must be preloaded inside the measured pre-weight window before Spark waits");
    library.tp2_native_initialize()
}

impl<'a> Waves<'a> {
    /// Bounded, one-shot observation only; not called by send/land/reduce.
    pub fn worker_allocation_census(&self) -> cuteafd_transport::TransportAllocationCensus {
        worker_census(self.jobs.as_deref(), Duration::from_secs(1))
    }

    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        self._storage.allocation_receipts(inventory, &format!("{name}.exchange"))?;
        for (slot, arena) in self.arenas.iter().enumerate() {
            inventory.backed_pinned(&format!("{name}.egress.{slot}"), arena.host(), arena.allocation_buffer())?;
        }
        inventory.host(&format!("{name}.arena_alias"), &self.arena_alias)?;
        inventory.host(&format!("{name}.ranges"), &self.ranges)?;
        inventory.host(&format!("{name}.layouts"), &self.layouts)?;
        inventory.host(&format!("{name}.unread"), &self.unread)?;
        inventory.host(&format!("{name}.uses"), &self.uses)?;
        inventory.host(&format!("{name}.grouping"), &self.grouping)
    }

    pub fn allocation_aliases(&self, census: &mut crate::shared::memory::receipts::Census,
        devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>, name: &str) -> Result<()> {
        // Report whole egress backing, not a separately charged alias per slot.
        let mut observed = std::collections::BTreeSet::new();
        for (slot, arena) in self.arenas.iter().enumerate() {
            let buffer = arena.allocation_buffer();
            if observed.insert((buffer.ptr as usize, buffer.bytes)) {
                census.mapped_pinned(self.library, devices, format!("{name}.egress.{slot}.mapped"), buffer)?;
            }
        }
        Ok(())
    }

    /// Starts the worker on `transport` (bootstrapped; connections open) for
    /// `intake`'s slots, staging each wave's request in `arenas` (one per slot).
    pub fn start<T: Transport>(library: &'a NativeLibrary, intake: Intake, transport: T,
        grouping: Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>,
        arenas: Vec<StagingArena>, timing: bool, storage: std::rc::Rc<ExchangeStorage<'a>>) -> Result<Self> {
        Self::start_with_observer(library, intake, transport, grouping, arenas, timing, storage, None)
    }

    /// Like [`Self::start`], attaching an optional lock-free `#1520` Step 3 [`WaveRouteObserver`]
    /// invoked strictly after `transport.dispatch()` (`None` in `off` mode, and in `static` mode without a place to save)
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_observer<T: Transport>(library: &'a NativeLibrary, intake: Intake, transport: T,
        grouping: Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>,
        arenas: Vec<StagingArena>, timing: bool, storage: std::rc::Rc<ExchangeStorage<'a>>,
        route_observer: Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
        let slots = intake.geometry.slots();
        let range_bytes = intake.geometry.reserve_rows() * intake.row_bytes;
        ensure!(arenas.len() == slots, "one staging arena per admitted slot");
        ensure!(intake.ranges.len() == intake.ranks && intake.ranges.iter().all(|range| range.bytes >= range_bytes),
            "one reserve range of {range_bytes} bytes per rank");
        let words = Words { base: storage.control.buffer.ptr as usize, slots };
        let all = if intake.ranks == 8 { u8::MAX } else { (1u8 << intake.ranks) - 1 };
        let pinned = all & !intake.landing;
        check_reply_ring(&transport.retained_reply_slots(), pinned, slots)?;
        ensure!(storage.matches(&intake), "exchange storage differs from link geometry");
        let pulls = storage.pull_block.as_ref().map(|block| Pulls { base: block.buffer.ptr as usize });
        let arena_alias = arenas.iter().map(|arena| library.cuda_host_buffer_device_alias(arena.host())
            .map(|alias| alias.ptr as usize)).collect::<Result<Vec<_>>>()?;
        // Admission already loaded every native module. Never let the first
        // load occur here, after KV sizing or behind another link's waits.
        let started = std::time::Instant::now();
        native_initialize_before_waits(library)?;
        tracing::info!(elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
            "native kernels loaded before Spark waits");
        library.peer_exchange_initialize()?;
        if !cuteafd_core::expert_geometry().fp32_combined_reply() {
            warm_reducer(library, &intake)?;
        }
        let timeout = transport.timeout();
        let in_place = transport.sends_device_payloads();
        let reply_format = intake.reply_format();
        ensure!(storage.reply_reduce.is_some() == combined_codec_enabled(&intake, reply_format),
            "reply reducer does not match physical link policy");
        let timed = times_waves(&route_observer);
        let mut native = Native { transport, reply_formats: cuteafd_core::spark_reply::requested(), reply_payloads: vec![0; slots],
            prefill_rows: 0, compressed_prefill_rows: 0, mixed_decode_rows: 0, timing, arenas: arenas.clone(), words,
            unstaged_rows: bytes::Bytes::from(vec![0u8; if in_place { arenas.first().map_or(0, StagingArena::bytes) } else { 0 }]),
            pulls: pulls.unwrap_or(Pulls { base: 0 }), slots, ranks: intake.ranks, row_bytes: intake.row_bytes,
            landing: intake.landing, placed: intake.placed,
            receiving: (0..intake.ranks).map(|_| (0, Vec::new(), Vec::new())).collect(), retained: VecDeque::new(),
            route_observer, decode_wave: None,
            #[cfg(any(test, feature = "test-support"))]
            pre_read_delay_ns: Arc::default(),
        };
        let cut = intake.geometry.cut();
        tracing::info!(slots, waves = cut.waves, rows = cut.rows, reserve_rows = intake.geometry.reserve_rows(),
            ranks = intake.ranks, landing = format!("{:#b}", intake.landing), placed = intake.placed,
            staging_bytes = arenas.first().map_or(0, StagingArena::bytes), "Spark exchange worker started");
        // A link that fell back to a pinned intake stages every request on the host.
        tracing::info!(rows_from = if in_place { "device memory" } else { "host staging" },
            min_bytes = IN_PLACE_MIN_BYTES, "Spark in-place request source");
        let device_id = match intake.ranges.first() {
            Some(range) => range.device_id,
            None => library.cuda_get_device()?,
        };
        let clock = crate::shared::experts::cache::trace::get().filter(|_| intake.masked_routes)
            .map(|trace| crate::shared::experts::cache::trace::WaveClock::new_on_device(library, device_id, trace)).transpose()?;
        let (jobs, inbox) = mpsc::channel();
        let worker = std::thread::Builder::new().name("spark-exchange".into()).spawn(move || {
            // Short sleeps between a wave's post and its expected completion
            // must wake on time (see `SLEEP`).
            if let Err(error) = cuteafd_ffi::set_thread_timer_slack_ns(1_000) {
                tracing::warn!("Spark exchange worker keeps the default timer slack: {error:#}");
            }
            let (result, highest) = run_worker(&mut native, &inbox, timeout, timing);
            let result = finish_worker(&mut native, &inbox, result, highest);
            // Frames still held (a failure, or waves never consumed) go back
            // with the transport: the link keeps them until its streams drained.
            let frames = native.frames();
            (Box::new((native.transport, frames)) as Box<dyn std::any::Any + Send>, result)
        })?;
        Ok(Self { library, device_id, jobs: Some(Arc::new(jobs)), worker: Some(worker), _storage: storage, words, arenas, arena_alias,
            pulls, pinned, ranges: intake.ranges, layouts: vec![None; slots],
            unread: vec![false; slots], uses: vec![0; slots], ranks: intake.ranks, row_bytes: intake.row_bytes,
            next_slot: intake.next_slot % cut.waves, geometry: intake.geometry, sequence: 0,
            outstanding: VecDeque::new(), grouping, released: false, in_place, masked_routes: intake.masked_routes, timed, sent_from: Vec::new(), clock,
            #[cfg(any(test, feature = "test-support"))]
            mock_wait: false,
        })
    }

    /// Device planes of `slot` under the current cut, in rank order.
    fn slot_planes(&self, slot: usize) -> impl Iterator<Item = CuteafdDeviceBuffer> + '_ {
        let (offset, bytes) = self.geometry.slice(slot, self.row_bytes);
        self.ranges.iter().map(move |range| CuteafdDeviceBuffer {
            ptr: (range.ptr as usize + offset) as *mut c_void, bytes, ..*range })
    }

    /// The workers' installed expert grouping (from the bootstrap).
    pub fn installed_grouping(&self) -> &[cuteafd_transport::worker_selection::InstalledExpertGrouping] {
        &self.grouping
    }

    /// Whether this exchange sends eligible `RequestPlane` wire payloads directly from device memory.
    pub fn in_place_requests(&self) -> bool { self.in_place }

    /// Whether this exchange's link was bootstrapped with cold-route mask staging (#1520 §5.4).
    pub fn masked_routes(&self) -> bool { self.masked_routes }

    /// Whether each slot's request staging holds `bytes`.
    pub fn fits(&self, bytes: usize) -> bool { self.arenas.iter().all(|arena| arena.bytes() >= bytes) }

    /// Exact per-rank reply extent for compact rows at this exchange's admitted width.
    pub fn compact_payload(&self, rows: usize) -> usize { rows * self.row_bytes }

    fn submit(&mut self, rows: usize, payload_bytes: usize, source: Source, stage: Option<(*mut c_void, RouteStaging,
        [CuteafdDeviceBuffer; 3], Option<CuteafdDeviceBuffer>)>) -> Result<WaveTicket> {
        let in_place = matches!(source, Source::Staged { in_place: Some(_), .. });
        let cut = self.geometry.cut();
        ensure!(self.outstanding.len() < cut.waves, WaveError::Admission(self.outstanding.len()));
        ensure!(rows > 0 && rows <= cut.rows, WaveError::Rows { rows, capacity: cut.rows });
        validate_payload(payload_bytes, self.geometry.slice(self.next_slot, self.row_bytes).1)?;
        healthy()?;
        ensure!(!self.released, "Spark exchange released its waits for a cancelled prefill unit chain; reset the link first");
        let slot = self.next_slot;
        ensure!(!self.unread[slot], WaveError::Unconsumed(slot));
        let sequence = self.sequence.wrapping_add(1);
        let masked = stage
            .as_ref()
            .filter(|stage| stage.3.is_some())
            .map(|stage| (stage.2[0].device_id, stage.0));
        if let Some((stream, layout, sources, mask_source)) = stage {
            if mask_source.is_some() || layout.has_masks() {
                ensure!(
                    self.masked_routes,
                    "masked wave on a link bootstrapped without mask staging"
                );
            }
            ensure!(mask_source.is_some() == layout.has_masks(),
                "Spark staging mask buffer disagrees with RouteStaging layout");
            let arena = &self.arenas[slot];
            ensure!(layout.bytes <= arena.bytes(), "wave staging of {} bytes exceeds its {}-byte arena",
                layout.bytes, arena.bytes());
            // SAFETY: a live stream of the link's device; the control words
            // outlive every queued wait and write (the worker stores every
            // sequence it is sent before the link frees them, and the link's
            // owner drains its streams before dropping it). The wait comes
            // first and is unconditional: the slot's previous wave (cyclically
            // already reached on a slot's first use) has landed before the
            // copies overwrite its staging, so the NIC no longer reads it. The
            // caller vouches for the sources (`send`'s contract).
            // The staging copies are SM copies into the arena's mapped alias:
            // copy-engine work is not held by a stream memory wait, so a
            // `cudaMemcpyAsync` here could overwrite the arena while the
            // worker still reads the slot's previous wave.
            let alias = self.arena_alias[slot];
            ensure!(layout.route_meta_bytes() + layout.wire_bytes == layout.bytes && layout.bytes <= arena.bytes(),
                "Spark staging regions run past their {}-byte arena", arena.bytes());
            let mut regions: Vec<(*mut c_void, *const c_void, u64)> = Vec::with_capacity(4);
            let mut push_region = |offset: usize, src: CuteafdDeviceBuffer, size: usize| -> Result<()> {
                ensure!(src.bytes >= size && !src.ptr.is_null(), "Spark staging source is short or null");
                regions.push(((alias + offset) as *mut c_void, src.ptr.cast_const(), size as u64));
                Ok(())
            };
            push_region(0, sources[0], layout.route_bytes)?;
            push_region(layout.route_bytes, sources[1], layout.route_bytes)?;
            if let Some(masks) = mask_source {
                push_region(2 * layout.route_bytes, masks, layout.mask_bytes)?;
            }
            if !in_place {
                push_region(layout.route_meta_bytes(), sources[2], layout.wire_bytes)?;
            }
            let previous = staging_reuse(sequence, cut.waves);
            // On the CPU fixture `cuda_stream_wait_value32` is a no-op while `sm_copy_regions`
            // copies immediately; wait for `previous` to land before reusing this slot's arena,
            // matching the hardware stream wait below.
            #[cfg(any(test, feature = "test-support"))]
            if self.mock_wait {
                self.wait_mock_landed_sequence(previous)?;
            }
            unsafe {
                self.library.cuda_stream_wait_value32(stream, self.words.ptr(Counter::Landed), previous)?;
                self.library.sm_copy_regions(&regions, stream)?;
                self.library.cuda_stream_write_value32(stream, self.words.ptr(Counter::Staged(slot)), sequence)?;
            }
            self.layouts[slot] = Some(layout);
        } else {
            self.layouts[slot] = None;
        }
        if let (Some(clock), Some((stage_device, stream))) = (&mut self.clock, masked) {
            // SAFETY: `stream` lives on `stage_device`; `staged_on_device` guards cross-device calls.
            unsafe { clock.staged_on_device(sequence, stage_device, stream)? };
        }
        cuteafd_transport::wait_policy::note_active();
        let consumed = vec![(slot, self.uses[slot])];
        let slice = self.geometry.slice(slot, self.row_bytes);
        let release = self.uses[slot].wrapping_add(1);
        let job = Job { sequence, slot, rows, payload_bytes, source, consumed, slice, release, sent: Instant::now() };
        self.jobs.as_ref().context("Spark exchange stopped")?.send(Command::Wave(job))
            .map_err(|_| WaveError::Lost(sequence))?;
        self.sequence = sequence;
        self.outstanding.push_back((sequence, slot, 0));
        self.next_slot = (slot + 1) % cut.waves;
        Ok(WaveTicket { sequence, slot, rows, payload_bytes, timed: self.timed && masked.is_some() })
    }

    /// Queues a `rows`-row wave with exactly `payload_bytes` per rank into the next return slot: its route ids, gate
    /// weights and expert input rows (`sources`, in that order) copy into the
    /// slot's staging on `stream`, which then publishes `staged`; the worker
    /// builds, posts and lands it. The engine thread does not wait.
    ///
    /// # Safety
    /// `sources` are live device buffers of `layout`'s extents on `stream`'s
    /// device, written in `stream` order before this call (the copies read
    /// them in stream order, so later stream work may rewrite them).
    /// `combined_reply` must equal the shared policy on the built row origins;
    /// partial-reply requests always pass false. The worker checks this agreement.
    pub unsafe fn send(&mut self, rows: usize, payload_bytes: usize, layout: RouteStaging, sources: [CuteafdDeviceBuffer; 3],
        stream: *mut c_void, combined_reply: bool, build: BuildRequest) -> Result<WaveTicket> {
        self.submit(rows, payload_bytes, Source::Staged { layout, build, combined_reply, in_place: None },
            Some((stream, layout, sources, None)))
    }

    /// [`Self::send`] with per-row `u32[rows]` cold-route masks (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`,
    /// #1520 §5.4). `masks` is staged in stream order by the same `sm_copy_regions` launch as routes
    /// and wire rows; `layout` must be constructed with [`RouteStaging::with_masks`].
    ///
    /// # Safety
    /// As [`Self::send`], plus `masks` is a live `rows * 4`-byte device buffer on `stream`'s device
    /// written in `stream` order before this call.
    pub unsafe fn send_masked(&mut self, rows: usize, payload_bytes: usize, layout: RouteStaging,
        sources: [CuteafdDeviceBuffer; 3], masks: CuteafdDeviceBuffer, stream: *mut c_void,
        combined_reply: bool, build: BuildRequest) -> Result<WaveTicket> {
        ensure!(
            self.masked_routes,
            "masked wave on a link bootstrapped without mask staging"
        );
        self.submit(rows, payload_bytes, Source::Staged { layout, build, combined_reply, in_place: None },
            Some((stream, layout, sources, Some(masks))))
    }

    /// [`Self::send`] for a wave whose expert input rows are in `plane`. A
    /// wave of at least [`IN_PLACE_MIN_BYTES`], on a link whose NIC reads
    /// device memory, is sent in place: its rows are not copied to the host
    /// and every rank's request takes them straight from the plane. Any
    /// other wave is staged exactly as by `send`. Route ids and gate weights
    /// are staged either way.
    ///
    /// The NIC reading a prefill request from host memory while the replies
    /// land in the same GPU halves the landing rate (#820); reading it from
    /// the GPU does not.
    ///
    /// Fence between the GPU's write and the NIC's read: the kernel that
    /// writes the plane precedes this call on `stream`, which then runs
    /// the route copies and writes `staged[slot]`. The worker posts the
    /// SENDs only after it reads that word, so the writing kernel has
    /// completed, and a completed kernel's writes are in device memory,
    /// which is what the NIC reads. Nothing is ordered on the host.
    ///
    /// A plane with a wave out in place refuses a second one until the
    /// first one's land is queued: a lane that routes and sends again
    /// before that would rewrite rows a SEND may still read.
    ///
    /// If a wave fails or is cancelled with requests in flight, the worker
    /// stops every queue pair before releasing stream waits in `finish_worker`.
    /// This includes a dispatch that only reached some ranks. If a queue pair
    /// cannot be stopped, the process aborts before the GPU can reuse a plane.
    ///
    /// # Safety
    /// As [`Self::send`] for `routes` (ids, then gate weights); `stream` is
    /// the plane's one stream ([`RequestPlane::new`]).
    pub unsafe fn send_from(&mut self, rows: usize, payload_bytes: usize, layout: RouteStaging,
        routes: [CuteafdDeviceBuffer; 2], plane: &RequestPlane, stream: *mut c_void, combined_reply: bool,
        build: BuildRequest) -> Result<WaveTicket> {
        // SAFETY: `RequestPlane::new_at`'s contract is `DevicePayload::at`'s; the fence is above.
        let (slice, payload) = unsafe { plane.prepare_send(self.in_place, layout.wire_bytes)? };
        let sources = [routes[0], routes[1], slice];
        let Some(payload) = payload else {
            // SAFETY: forwarded; the staging copies read `plane.slice()` in stream order.
            return unsafe { self.send(rows, payload_bytes, layout, sources, stream, combined_reply, build) };
        };
        let ticket = self.submit(rows, payload_bytes, Source::Staged { layout, build, combined_reply, in_place: Some(payload) },
            Some((stream, layout, sources, None)))?;
        plane.out.store(true, Ordering::Relaxed);
        self.sent_from.push((ticket.sequence, plane.out.clone()));
        Ok(ticket)
    }

    /// [`Self::send_from`] with per-row `u32[rows]` cold-route masks (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`,
    /// #1520 §5.4). Stages routes and `masks` via `sm_copy_regions` while keeping `plane` in place
    /// (falling back to [`Self::send_masked`] when below [`IN_PLACE_MIN_BYTES`] or without NIC device read).
    ///
    /// # Safety
    /// As [`Self::send_from`], plus `masks` is a live `rows * 4`-byte device buffer on `stream`'s device
    /// written in `stream` order before this call.
    pub unsafe fn send_from_masked(&mut self, rows: usize, payload_bytes: usize, layout: RouteStaging,
        routes: [CuteafdDeviceBuffer; 2], masks: CuteafdDeviceBuffer, plane: &RequestPlane,
        stream: *mut c_void, combined_reply: bool, build: BuildRequest) -> Result<WaveTicket> {
        ensure!(
            self.masked_routes,
            "masked wave on a link bootstrapped without mask staging"
        );
        // SAFETY: `RequestPlane::new_at`'s contract is `DevicePayload::at`'s; the fence is above.
        let (slice, payload) = unsafe { plane.prepare_send(self.in_place, layout.wire_bytes)? };
        let sources = [routes[0], routes[1], slice];
        let Some(payload) = payload else {
            // SAFETY: forwarded; the staging copies read `plane.slice()` in stream order.
            return unsafe { self.send_masked(rows, payload_bytes, layout, sources, masks, stream, combined_reply, build) };
        };
        let ticket = self.submit(rows, payload_bytes, Source::Staged { layout, build, combined_reply, in_place: Some(payload) },
            Some((stream, layout, sources, Some(masks))))?;
        plane.out.store(true, Ordering::Relaxed);
        self.sent_from.push((ticket.sequence, plane.out.clone()));
        Ok(ticket)
    }

    /// Queues a wave whose request the host already built (warm-ups, gates):
    /// the worker posts it once its slot's planes are free.
    pub fn send_request(&mut self, request: ExpertProtocolV2Request, payload_bytes: usize) -> Result<WaveTicket> {
        let rows = request.header.row_count as usize;
        self.submit(rows, payload_bytes, Source::Built(request), None)
    }

    /// Orders `stream` after `ticket`'s wave (the oldest) has landed in its
    /// slot's planes, which are readable on `stream` from here on. Never
    /// waits on the host. Mark the planes read with [`Self::consumed`] after
    /// the reduce, or reduce with [`Self::reduce`].
    ///
    /// Pinned ranks: a wide wave queues, per rank not yet pulled
    /// ([`Self::pull_arrived`]), a wait for the rank's arrival and its pull, so
    /// early ranks cross PCIe while later ones are on the wire; a decode-sized
    /// wave pulls every rank in one launch behind `landed`.
    pub fn land(&mut self, ticket: WaveTicket, stream: *mut c_void) -> Result<()> {
        let (expected, slot, pulled) = *self.outstanding.front().ok_or(WaveError::Lost(ticket.sequence))?;
        ensure!(expected == ticket.sequence && slot == ticket.slot,
            WaveError::Order { expected, found: ticket.sequence });
        let cut = self.geometry.cut();
        ensure!(ticket.rows <= cut.rows, "Spark wave of {} rows lands past its {}-row planes", ticket.rows, cut.rows);
        self.card_done(&ticket, 0, stream)?;
        let rest = self.pinned & !pulled;
        if rest != 0 && self.wide(ticket.payload_bytes, rest) {
            for rank in (0..self.ranks).filter(|rank| rest & (1 << rank) != 0) {
                // SAFETY: as `pull`'s contract; the wait precedes the pull.
                unsafe { self.pull(ticket.sequence, slot, ticket.payload_bytes, 1 << rank, true, stream)? };
            }
        }
        // On the CPU fixture `cuda_stream_wait_value32` is a no-op; wait for the mock Spark
        // worker to publish `Landed >= ticket.sequence` here (after `card_done` and before
        // `outstanding.pop_front()`, `reduce`, and `consumed`), matching the hardware stream wait
        // below. Keeping the ticket queued until the wait succeeds ensures a timeout or worker-exit
        // error leaves `outstanding`, `unread`, and `sent_from` intact for retry or cancellation.
        #[cfg(any(test, feature = "test-support"))]
        if self.mock_wait {
            self.wait_mock_landed_sequence(ticket.sequence)?;
        }
        self.outstanding.pop_front();
        // SAFETY: as `submit`'s waits, on the same live stream of `self.device_id`.
        unsafe {
            if let Some(clock) = &mut self.clock {
                clock.waiting_on_device(ticket.sequence, self.device_id, stream)?;
            }
            self.library.cuda_stream_wait_value32(stream, self.words.ptr(Counter::Landed), ticket.sequence)?;
            if let Some(clock) = &mut self.clock {
                clock.waited_on_device(ticket.sequence, self.device_id, stream)?;
            }
        }
        if rest != 0 && !self.wide(ticket.payload_bytes, rest) {
            // SAFETY: as `pull`'s contract; behind the `landed` wait.
            unsafe { self.pull(ticket.sequence, slot, ticket.payload_bytes, rest, false, stream)? };
        }
        self.unread[slot] = true;
        // The plane's next write is queued from here on, behind the wait above.
        self.sent_from.retain(|(sequence, out)| {
            if *sequence == ticket.sequence { out.store(false, Ordering::Relaxed); }
            *sequence != ticket.sequence
        });
        Ok(())
    }

    /// Queues on `stream` the note that `card` is done with its own part of `ticket`'s layer, if the wave is timed: at the
    /// point where the card would next wait for the Sparks. [`Self::land`] does it for card 0; a second card does it on
    /// its own stream (with its CUDA device active), before the landing is queued.
    pub fn card_done(&self, ticket: &WaveTicket, card: usize, stream: *mut c_void) -> Result<()> {
        ensure!(card < MAX_CARDS, "Spark card_done card {card} outside 0..{MAX_CARDS}");
        if !ticket.timed { return Ok(()); }
        let word = self.words.ptr(Counter::CardDone { slot: ticket.slot, card });
        // SAFETY: as `submit`'s writes.
        unsafe { self.library.cuda_stream_write_value32(stream, word, ticket.sequence) }
    }

    /// Device-safe [`Self::card_done`]: enters `device` only when `ticket` is timed so multi-card
    /// callers never risk issuing `cuda_stream_write_value32` under the wrong current CUDA device.
    pub fn card_done_on_device(
        &self,
        ticket: &WaveTicket,
        card: usize,
        device: crate::shared::memory::device::Device<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(card < MAX_CARDS, "Spark card_done card {card} outside 0..{MAX_CARDS}");
        if !ticket.timed {
            return Ok(());
        }
        device.run(|| self.card_done(ticket, card, stream))
    }

    /// Whether `ranks` of a `payload_bytes`-byte plane carry enough to pull rank by rank.
    fn wide(&self, payload_bytes: usize, ranks: u8) -> bool {
        payload_bytes.saturating_mul(ranks.count_ones() as usize) > PULL_PER_RANK_BYTES
    }

    /// For a host-ordered owner waiting on the host for `ticket`'s wave (the
    /// oldest): queues on `stream` the pull of every pinned rank of a wide
    /// wave whose rows arrived since the last call, so they cross PCIe while
    /// the rest are on the wire; [`Self::land`] then queues only what is
    /// left. Never waits. `stream` is the one the wave lands and reduces on.
    pub fn pull_arrived(&mut self, ticket: &WaveTicket, stream: *mut c_void) -> Result<()> {
        if !self.wide(ticket.payload_bytes, self.pinned) { return Ok(()); }
        let Some(front) = self.outstanding.front_mut() else { return Err(WaveError::Lost(ticket.sequence).into()) };
        ensure!(front.0 == ticket.sequence && front.1 == ticket.slot,
            WaveError::Order { expected: front.0, found: ticket.sequence });
        let mut arrived = 0u8;
        for rank in (0..self.ranks).filter(|rank| self.pinned & !front.2 & (1 << rank) != 0) {
            if reached(self.words.load(Counter::Arrived(rank)), ticket.sequence) { arrived |= 1 << rank; }
        }
        if arrived == 0 { return Ok(()); }
        front.2 |= arrived;
        // SAFETY: as `pull`'s contract; every rank's arrival is already
        // published (the wait it queues is satisfied).
        unsafe { self.pull(ticket.sequence, ticket.slot, ticket.payload_bytes, arrived, true, stream) }
    }

    /// Queues on `stream` the pull of `ranks`' published frames of wave
    /// `sequence` (in `slot`, exactly `payload_bytes` per rank) into their planes, each behind its
    /// own arrival wait when `wait`.
    ///
    /// # Safety
    /// `stream` is a live stream of the link's device, ordered after the
    /// slot's previous reduce; a pull without its waits sits behind `landed`.
    unsafe fn pull(&self, sequence: u32, slot: usize, payload_bytes: usize, ranks: u8, wait: bool, stream: *mut c_void)
        -> Result<()> {
        let pulls = self.pulls.context("no pinned ranks to pull")?;
        let planes: Vec<CuteafdDeviceBuffer> = self.slot_planes(slot).collect();
        let mut replies = Vec::new();
        let mut targets = Vec::new();
        for rank in (0..self.ranks).filter(|rank| ranks & (1 << rank) != 0) {
            if wait {
                // SAFETY: as `submit`'s waits (the worker stores every rank's
                // arrival, or releases it on failure).
                unsafe { self.library.cuda_stream_wait_value32(stream, self.words.ptr(Counter::Arrived(rank)), sequence)? };
            }
            replies.push(pulls.at(slot, rank).cast_const());
            validate_payload(payload_bytes, planes[rank].bytes)?;
            targets.push((planes[rank].ptr, payload_bytes as u64));
        }
        // SAFETY: the kernel runs after the arrival (or `landed`) wait, when
        // the worker has published the rank's frames, which it keeps in their
        // receive slots until this slot's `consumed` (written after the
        // reduce that follows this pull on the stream); the planes are the
        // slot's, unread before the reduce. Descriptors and planes outlive the
        // launch (the link's owner drains its streams before dropping it).
        unsafe { self.library.pull_frames(&replies, &targets, stream) }
    }

    /// Whether `ticket`'s wave has landed (or the wire failed, which releases
    /// every wave): a host check, for host-ordered owners that hold a wave's
    /// [`Self::land`] until it completes so no stream sits blocked on a device
    /// wait through the round trip.
    pub fn landed(&self, ticket: &WaveTicket) -> bool {
        reached(self.words.load(Counter::Landed), ticket.sequence)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn wait_mock_landed_sequence(&self, target: u32) -> Result<()> {
        let started = Instant::now();
        loop {
            if reached(self.words.load(Counter::Landed), target) {
                return Ok(());
            }
            if self.worker.as_ref().is_some_and(|worker| worker.is_finished()) {
                // Re-check once after seeing the worker exit: `finish_worker` stores
                // `Counter::Landed` before returning, so the final release may have
                // landed right between the two checks.
                if reached(self.words.load(Counter::Landed), target) {
                    return Ok(());
                }
                anyhow::bail!("mock Spark exchange worker exited before landing wave {target}");
            }
            ensure!(
                started.elapsed() < Duration::from_secs(30),
                "mock Spark exchange timed out waiting for wave {target}"
            );
            std::thread::yield_now();
        }
    }

    /// Opaque slot binding for a captured reduction. It exposes no BF16 view:
    /// the slot may carry packed wire bytes, decoded only inside the reduction.
    /// The owner must drain every graph using it before changing the slot cut.
    pub fn reduction(&self, slot: usize) -> Result<ReplyReduction<'a>> {
        ensure!(!cuteafd_core::expert_geometry().fp32_combined_reply(), "BF16 reducer cannot consume native FP32 planes");
        let mut planes = [std::ptr::null::<u16>(); MAX_INTAKE_RANKS];
        for (pointer, plane) in planes.iter_mut().zip(self.slot_planes(slot)) { *pointer = plane.ptr.cast(); }
        Ok(ReplyReduction { planes, ranks: self.ranks as u32,
            hidden: cuteafd_core::expert_geometry().hidden as usize, capacity: self.geometry.cut().rows,
            // Bind from immutable launch capability, not the last host-observed
            // wave: graph replays read each wave's device-visible mode word.
            fused: self._storage.reply_reduce.clone(),
            mode: self.words.ptr(Counter::ReplyFormat(slot)) })
    }

    /// Sum one landed FP32 rank plane per Spark in canonical rank order.
    ///
    /// # Safety
    /// The ticket belongs to this link. Both distinct target buffers and
    /// every intake plane remain live through the final queued consumption.
    pub unsafe fn land_sum_f32(&mut self, ticket: WaveTicket, sum: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer, add: &cuteafd_ffi::F32Add<'_>, stream: *mut c_void) -> Result<()> {
        let geometry = cuteafd_core::expert_geometry();
        let (slot, rows) = (ticket.slot, ticket.rows);
        ensure!(geometry.fp32_combined_reply() && ticket.payload_bytes == self.compact_payload(rows),
            "invalid native FP32 Spark payload");
        let count = rows.checked_mul(geometry.hidden as usize).context("Spark sum extent overflow")?;
        let bytes = count.checked_mul(size_of::<f32>()).context("Spark sum byte extent overflow")?;
        self.land(ticket, stream)?;
        // SAFETY: the land precedes these reads on this same stream and the
        // caller retains both disjoint output buffers through consumption.
        sum_rank_planes(self.slot_planes(slot), self.ranks, sum, scratch,
            |out, source| unsafe { self.library.copy_d2d_async(out, source, bytes, stream) },
            |a, b, out| unsafe { add.launch(a, b, out, count, stream) })?;
        self.consumed(slot, stream)
    }

    /// Byte addresses for Muse's separate partial-wire region tables, not a
    /// combined-reply BF16 view. Its combine kernel interprets each region.
    pub fn partial_reply_addresses(&self, slot: usize) -> Result<Vec<u64>> {
        ensure!(cuteafd_core::expert_geometry().partial_replies(), "partial reply addresses require partial-wire geometry");
        Ok(self.slot_planes(slot).map(|plane| plane.ptr as u64).collect())
    }

    pub fn ranks(&self) -> usize { self.ranks }

    /// A weak command channel cannot keep a terminal worker alive during join.
    pub fn cancellation(&self) -> Result<std::sync::Weak<mpsc::Sender<Command>>> {
        Ok(Arc::downgrade(self.jobs.as_ref().context("Spark exchange stopped")?))
    }

    /// The counter words' base address (tests: diagnosis from the worker).
    #[cfg(any(test, feature = "test-support"))]
    pub fn words(&self) -> Words { self.words }

    /// Marks `slot`'s planes read once `stream` reaches this point (after the
    /// reduce): the worker posts the slot's next wave only after it.
    pub fn consumed(&mut self, slot: usize, stream: *mut c_void) -> Result<()> {
        ensure!(slot < self.geometry.cut().waves && self.unread[slot], "return slot {slot} has no landed wave to consume");
        let uses = self.uses[slot].wrapping_add(1);
        // SAFETY: as `submit`'s writes.
        unsafe { self.library.cuda_stream_write_value32(stream, self.words.ptr(Counter::Consumed(slot)), uses)? };
        self.uses[slot] = uses;
        self.unread[slot] = false;
        Ok(())
    }

    /// Queues `output = shared + sum of slot`'s planes for `rows` rows on
    /// `stream` and marks the planes read (`shared` may be null).
    ///
    /// # Safety
    /// `shared` (when not null) and `output` are live `[rows, hidden]` BF16
    /// device buffers ordered on `stream`; `slot`'s wave landed on `stream`.
    pub unsafe fn reduce(&mut self, slot: usize, shared: *const u16, output: *mut u16, rows: usize,
        stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded from this function's contract.
        unsafe {
            self.reduction(slot)?.launch(self.library, shared, output, rows, stream)?;
        }
        self.consumed(slot, stream)
    }

    /// Lands `ticket` on `stream`, marks it consumed (nothing reads the
    /// planes) and drains `stream`: warm-ups and gates.
    pub fn land_drained(&mut self, ticket: WaveTicket, stream: *mut c_void) -> Result<()> {
        let slot = ticket.slot();
        self.land(ticket, stream)?;
        self.consumed(slot, stream)?;
        // SAFETY: the caller's live stream.
        unsafe { self.library.cuda_stream_synchronize(stream)? };
        healthy()
    }


    pub fn has_pinned_landing(&self) -> bool { self.pinned != 0 }

    /// Return slots of the current cut.
    pub fn waves(&self) -> usize { self.geometry.cut().waves }

    /// Whether any dispatched wave has not yet been landed on this exchange.
    pub fn has_outstanding(&self) -> bool { !self.outstanding.is_empty() }

    /// Stops the worker and returns the transport (after a failure, with its
    /// waves abandoned) and the slot its next wave lands in. Every sent wave
    /// must have been landed and consumed, and the consuming streams drained.
    pub fn stop<T: Transport>(mut self) -> Result<(T, Vec<T::Frame>, usize)> {
        ensure!(self.outstanding.is_empty() && self.unread.iter().all(|unread| !unread),
            "Spark exchange stopped with waves not landed and consumed");
        drop(self.jobs.take());
        let worker = self.worker.take().context("Spark exchange already stopped")?;
        let (transport, result) = worker.join().map_err(|_| anyhow::anyhow!("Spark exchange worker panicked"))?;
        result?;
        let (transport, frames) = *transport.downcast::<(T, Vec<T::Frame>)>()
            .map_err(|_| anyhow::anyhow!("Spark exchange transport type differs"))?;
        Ok((transport, frames, self.next_slot))
    }

    /// Terminal teardown (#784): closes the worker and returns its transport
    /// whatever state the exchange is in (at rest, failed, or with waves the
    /// engine will never land: the worker then abandons them and releases
    /// every queued wait), with the worker's result, so the link can quiesce
    /// and release the QPs itself. Only a panicked worker loses the transport.
    pub fn close<T: Transport>(self) -> Result<(T, Vec<T::Frame>, Result<()>)> {
        self.join_worker(false)
    }

    /// A reset's stop (a cancelled request, #784): as [`Self::close`], but
    /// waves still outstanding are given up without marking the process
    /// unhealthy; the worker releases every queued wait over them.
    pub fn cancel<T: Transport>(self) -> Result<(T, Vec<T::Frame>, Result<()>)> {
        self.join_worker(true)
    }

    /// Gives up this exchange's outstanding waves while
    /// the link keeps it, so a cancelled prefill unit chain's drain completes
    /// ([`drain_unit_chains`]). The worker stops as on [`Self::cancel`] (the
    /// process stays healthy) and releases every queued device wait up to the
    /// highest wave it was sent, then every wave sent after. The exchange then
    /// refuses new waves (`submit`) until the link resets it
    /// (`SparkLink::reset_connections`, which every failed call runs).
    pub fn release_waits(&mut self) {
        if !self.released {
            self.released = true;
            // The request fails instead of the process aborting; say which
            // waves were given up (the link reset follows the failure).
            tracing::warn!(sent = self.sequence, landed = self.words.load(Counter::Landed),
                outstanding = self.outstanding.len(), "releasing a cancelled prefill unit chain's Spark waits");
            send_release(self.jobs.as_deref());
        }
    }

    fn join_worker<T: Transport>(mut self, cancel: bool) -> Result<(T, Vec<T::Frame>, Result<()>)> {
        if cancel { send_release(self.jobs.as_deref()); }
        drop(self.jobs.take());
        let worker = self.worker.take().context("Spark exchange already stopped")?;
        let (transport, result) = worker.join().map_err(|_| {
            // Waits may still be queued against these words: keep them.
            self.library.quarantine_module_after_failed_drain();
            anyhow::anyhow!("Spark exchange worker panicked")
        })?;
        let (transport, frames) = *transport.downcast::<(T, Vec<T::Frame>)>()
            .map_err(|_| anyhow::anyhow!("Spark exchange transport type differs"))?;
        Ok((transport, frames, result))
    }
}

impl Drop for Waves<'_> {
    fn drop(&mut self) {
        // Closing the channel ends the worker. With waves outstanding (an
        // unwinding owner) it fails, which releases every sequence it was
        // sent, so no queued stream wait outlives the counters' use; the
        // owner drains its streams before freeing the link.
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                // Waits may still be queued against these words: keep them.
                tracing::error!("Spark exchange worker panicked; retaining its control block");
                self.library.quarantine_module_after_failed_drain();
            }
        }
        // No wave of this exchange is out any more: its planes take sends again.
        for (_, out) in self.sent_from.drain(..) { out.store(false, Ordering::Relaxed); }
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod test_support {
    //! CPU-only mock Spark exchange over a real [`super::Waves`] worker thread,
    //! capturing every dispatched [`ExpertProtocolV2Request`] and its optional
    //! GPUDirect [`cuteafd_transport::DevicePayload`] without real hardware or RDMA.
    use super::*;
    use std::sync::Mutex;

    /// One request dispatched by the real [`Waves`] worker to its transport.
    #[derive(Debug, Clone)]
    pub struct CapturedWave {
        pub header: cuteafd_transport::ExpertProtocolV2RequestHeader,
        pub rows: Vec<cuteafd_transport::ExpertProtocolV2RowDescriptor>,
        pub routes: Vec<cuteafd_transport::ExpertProtocolV2RouteEntry>,
        pub route_masks: Option<Vec<u32>>,
        pub hidden_payload: Vec<u8>,
        pub device_payload: Option<cuteafd_transport::DevicePayload>,
        pub landing: Option<Vec<cuteafd_transport::LandingSlice>>,
    }

    struct EmptyFrame;
    impl ReplyFrame for EmptyFrame {
        fn len(&self) -> usize { 0 }
        fn device_address(&self) -> Option<u64> { None }
    }

    struct CaptureTransport {
        sends_device: bool,
        captured: Arc<Mutex<Vec<CapturedWave>>>,
    }

    impl Transport for CaptureTransport {
        type Wave = ();
        type Frame = EmptyFrame;
        fn dispatch(
            &mut self,
            request: &ExpertProtocolV2Request,
            landing: Option<&[cuteafd_transport::LandingSlice]>,
        ) -> Result<()> {
            // Copy `hidden_payload` into an owned Vec so staged sends release their
            // `StagingArena` view immediately, matching real verbs transport semantics.
            self.captured.lock().unwrap().push(CapturedWave {
                header: request.header.clone(),
                rows: request.rows.clone(),
                routes: request.routes.clone(),
                route_masks: request.route_masks.clone(),
                hidden_payload: request.hidden_payload.to_vec(),
                device_payload: request.device_payload(),
                landing: landing.map(|s| s.to_vec()),
            });
            Ok(())
        }
        fn poll(
            &mut self,
            _wave: &mut (),
            _sink: &mut dyn FnMut(usize, u32, EmptyFrame) -> Result<()>,
        ) -> Result<Option<u8>> {
            Ok(Some(1))
        }
        fn timeout(&self) -> Duration { Duration::from_secs(30) }
        fn abandon(&mut self) {}
        fn retained_reply_slots(&self) -> Vec<usize> { vec![0] }
        fn sends_device_payloads(&self) -> bool { self.sends_device }
    }

    /// Manifest JSON entry for a CPU-fixture stub of `expert_reply_reduce` so
    /// [`Waves::reduce`] executes through [`ReplyReduction`] without CUDA kernels.
    pub fn reply_reduce_manifest_entry(capacity_rows: usize) -> serde_json::Value {
        serde_json::json!({
            "name": "expert_reply_reduce",
            "pointers": [
                {"name": "p0"}, {"name": "p1"}, {"name": "p2"}, {"name": "p3"},
                {"name": "p4"}, {"name": "p5"}, {"name": "p6"}, {"name": "p7"},
                {"name": "shared"}, {"name": "out"}, {"name": "mode"}
            ],
            "scalars": [
                {"type": "int32"}, {"type": "int32"}, {"type": "int32"},
                {"type": "int32"}, {"type": "int32"}
            ],
            "capacity_rows": capacity_rows
        })
    }

    /// Binds the CPU-fixture stub of `expert_reply_reduce` from `programs`.
    pub fn bind_reply_reduce<'a>(
        programs: &'a cuteafd_ffi::programs::Programs<'a>,
    ) -> Result<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>> {
        Ok(std::rc::Rc::new(programs.bound(
            "expert_reply_reduce",
            &["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "shared", "out", "mode"],
        )?))
    }

    /// Owns a live [`Waves`] backed by [`CaptureTransport`] plus its device intake
    /// range and staging arenas. `waves` is declared first so it drops (and joins its
    /// worker thread) before `intake_range` is freed.
    pub struct MockExchange<'a> {
        pub waves: Waves<'a>,
        captured: Arc<Mutex<Vec<CapturedWave>>>,
        arenas: Vec<StagingArena>,
        intake_range: crate::shared::memory::DeviceAllocation<'a>,
        pre_read_delay_ns: Arc<std::sync::atomic::AtomicU64>,
    }

    impl<'a> MockExchange<'a> {
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            library: &'a Arc<NativeLibrary>,
            device_id: i32,
            slots: usize,
            unit_rows: usize,
            reply_row_bytes: usize,
            topk: usize,
            wire_row_bytes: usize,
            sends_device: bool,
            reply_reduce: Option<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>>,
        ) -> Result<Self> {
            Self::new_with_masks(
                library,
                device_id,
                slots,
                unit_rows,
                reply_row_bytes,
                topk,
                wire_row_bytes,
                true,
                sends_device,
                reply_reduce,
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub fn new_with_masks(
            library: &'a Arc<NativeLibrary>,
            device_id: i32,
            slots: usize,
            unit_rows: usize,
            reply_row_bytes: usize,
            topk: usize,
            wire_row_bytes: usize,
            masked_routes: bool,
            sends_device: bool,
            reply_reduce: Option<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>>,
        ) -> Result<Self> {
            Self::new_observed(
                library, device_id, slots, unit_rows, reply_row_bytes, topk, wire_row_bytes, masked_routes, sends_device,
                reply_reduce, None,
            )
        }

        /// With the route observer of `EXPERT_SWAP_BOUNDARY=on`.
        #[allow(clippy::too_many_arguments)]
        pub fn new_observed(
            library: &'a Arc<NativeLibrary>,
            device_id: i32,
            slots: usize,
            unit_rows: usize,
            reply_row_bytes: usize,
            topk: usize,
            wire_row_bytes: usize,
            masked_routes: bool,
            sends_device: bool,
            reply_reduce: Option<std::rc::Rc<cuteafd_ffi::programs::BoundProgram<'a>>>,
            route_observer: Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>,
        ) -> Result<Self> {
            let geometry = SlotGeometry::new(slots, unit_rows)?;
            let intake_bytes = slots.checked_mul(unit_rows)
                .and_then(|rows| rows.checked_mul(reply_row_bytes))
                .context("mock Spark intake byte extent overflow")?;
            let layout = if masked_routes {
                RouteStaging::with_masks(unit_rows, topk, wire_row_bytes)?
            } else {
                RouteStaging::new(unit_rows, topk, wire_row_bytes)?
            };
            let captured = Arc::new(Mutex::new(Vec::new()));
            let arena_bytes = layout.bytes.max(256);
            let arenas: Vec<_> = (0..slots)
                .map(|_| StagingArena::with_library(Arc::clone(library), arena_bytes))
                .collect::<Result<_>>()?;
            let arena_alias: Vec<usize> = arenas
                .iter()
                .map(|a| {
                    library
                        .cuda_host_buffer_device_alias(a.host())
                        .map(|buf| buf.ptr as usize)
                })
                .collect::<Result<_>>()?;
            library.cuda_set_device(device_id)?;
            let intake_range = crate::shared::memory::DeviceAllocation::new(
                library,
                intake_bytes,
                crate::shared::memory::TEST,
            )?;
            let storage = std::rc::Rc::new(ExchangeStorage {
                control: HostAllocation::new(
                    library,
                    Counter::words(slots) * LINE,
                    crate::shared::memory::TEST,
                )?,
                pull_block: None,
                reply_reduce,
                geometry: geometry.clone(),
                prefill: true,
                format: cuteafd_core::SparkReplyFormat::Bf16,
            });
            let words = Words {
                base: storage.control.buffer.ptr as usize,
                slots,
            };
            let timed = times_waves(&route_observer);
            let pre_read_delay_ns = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let mut native = Native {
                transport: CaptureTransport {
                    sends_device,
                    captured: Arc::clone(&captured),
                },
                reply_formats: cuteafd_core::spark_reply::requested(),
                reply_payloads: vec![0; slots],
                prefill_rows: 0,
                compressed_prefill_rows: 0,
                mixed_decode_rows: 0,
                timing: false,
                arenas: arenas.clone(),
                unstaged_rows: bytes::Bytes::from(vec![
                    0u8;
                    if sends_device { arena_bytes } else { 0 }
                ]),
                words,
                pulls: Pulls { base: 0 },
                slots,
                ranks: 1,
                row_bytes: reply_row_bytes,
                landing: 1,
                placed: true,
                receiving: vec![(0, Vec::new(), Vec::new())],
                retained: VecDeque::new(),
                route_observer,
                decode_wave: None,
                pre_read_delay_ns: Arc::clone(&pre_read_delay_ns),
            };
            let (jobs, inbox) = mpsc::channel();
            let worker = std::thread::Builder::new()
                .name("mock-spark-exchange".into())
                .spawn(move || {
                    let (result, highest) =
                        run_worker(&mut native, &inbox, Duration::from_secs(30), false);
                    let result = finish_worker(&mut native, &inbox, result, highest);
                    let frames = native.frames();
                    (
                        Box::new((native.transport, frames)) as Box<dyn std::any::Any + Send>,
                        result,
                    )
                })?;
            let waves = Waves {
                library,
                device_id: intake_range.buffer.device_id,
                jobs: Some(Arc::new(jobs)),
                worker: Some(worker),
                _storage: storage,
                words,
                arenas: arenas.clone(),
                arena_alias,
                pulls: None,
                pinned: 0,
                ranges: vec![intake_range.buffer],
                geometry,
                layouts: vec![None; slots],
                unread: vec![false; slots],
                uses: vec![0; slots],
                ranks: 1,
                row_bytes: reply_row_bytes,
                next_slot: 0,
                sequence: 0,
                outstanding: VecDeque::new(),
                grouping: Vec::new(),
                released: false,
                in_place: sends_device,
                masked_routes,
                timed,
                sent_from: Vec::new(), clock: None,
                mock_wait: true,
            };
            Ok(Self {
                waves,
                captured,
                arenas,
                intake_range,
                pre_read_delay_ns,
            })
        }

        /// Injects a delay in the mock Spark worker immediately before it reads a wave's
        /// staged route arena, reproducing a slow/preempted Spark worker on a loaded host.
        pub fn set_pre_read_delay(&self, delay: Duration) {
            self.pre_read_delay_ns
                .store(delay.as_nanos().min(u64::MAX as u128) as u64, Ordering::Release);
        }

        /// The device range the replies land in; a wave's `landing` offsets count from its start.
        pub fn intake(&self) -> CuteafdDeviceBuffer { self.intake_range.buffer }

        /// Zeroes all pinned host staging arenas (only safe when no waves are in flight).
        pub fn zero_staging(&self) {
            self.fill_staging(0);
        }

        /// Fills all pinned host staging arenas with `byte` (only safe when no waves are in flight;
        /// tests use `0xFF` to deterministically catch any worker read before staging copies complete).
        pub fn fill_staging(&self, byte: u8) {
            for arena in &self.arenas {
                // SAFETY: caller ensures no wave is currently reading the staging arena.
                unsafe {
                    std::ptr::write_bytes(arena.host().ptr.cast::<u8>(), byte, arena.bytes());
                }
            }
        }

        /// Stops and joins the mock worker thread (releasing queued waits without poisoning process
        /// health) while retaining `arenas`, `intake_range`, and control words until `MockExchange`
        /// drops after stream drains complete, mirroring `SparkLink::close_exchange`.
        pub fn close_worker(&mut self) {
            self.waves.release_waits();
            drop(self.waves.jobs.take());
            if let Some(worker) = self.waves.worker.take() {
                if worker.join().is_err() {
                    tracing::error!("mock Spark exchange worker panicked; retaining its control block");
                    self.waves.library.quarantine_module_after_failed_drain();
                }
            }
            for (_, out) in self.waves.sent_from.drain(..) {
                out.store(false, Ordering::Relaxed);
            }
        }

        /// Inspects a byte slice of slot `slot`'s pinned host staging arena (for verifying
        /// in-place sends did not copy wire bytes to the host).
        pub fn staging_bytes(&self, slot: usize, offset: usize, len: usize) -> Result<Vec<u8>> {
            let arena = self.arenas.get(slot).context("staging arena slot out of range")?;
            ensure!(
                offset.checked_add(len).is_some_and(|end| end <= arena.bytes()),
                "staging slice {offset}..+{len} exceeds {}-byte arena",
                arena.bytes()
            );
            // SAFETY: bounds checked above against the live pinned staging arena.
            Ok(unsafe {
                std::slice::from_raw_parts(arena.host().ptr.cast::<u8>().add(offset), len).to_vec()
            })
        }

        /// Freeze the worker's finish clock before dispatch with zero, then step it by
        /// `delta_ns`. Returns after the worker checked all card words and delivered any observations.
        pub fn advance_finish_clock(&self, delta_ns: u64) -> Result<()> {
            let (reply, ack) = mpsc::channel();
            self.waves.jobs.as_ref().context("mock exchange stopped")?
                .send(Command::AdvanceFinish(delta_ns, reply))
                .map_err(|_| anyhow::anyhow!("mock worker stopped"))?;
            ack.recv_timeout(Duration::from_secs(5))?;
            Ok(())
        }

        /// Waits until `ticket` has been posted and marked `Landed` by the mock worker.
        pub fn wait_landed(&self, ticket: &WaveTicket) -> Result<()> {
            self.waves.wait_mock_landed_sequence(ticket.sequence)
        }

        /// Takes all waves captured so far.
        pub fn take_captured(&self) -> Vec<CapturedWave> {
            std::mem::take(&mut *self.captured.lock().unwrap())
        }

        /// Snapshot of all waves captured so far.
        pub fn captured(&self) -> Vec<CapturedWave> {
            self.captured.lock().unwrap().clone()
        }
    }
}

#[cfg(test)]
#[path = "spark_waves_tests.rs"]
mod tests;
