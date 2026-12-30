//! Target-only backend for the common request, sampling, scoring and prefix scheduler.
use super::{
    batch::{Placement as Address, Tables},
    draft,
    bms::PreparedStep,
    engine::{BmsRunner, Engine},
    prefix::{Placement, Prefix, Snapshots},
    storage::CacheLayout,
    weights::{PinnedWeightMirror, ELASTIC_H2D_CHUNK_BYTES},
};
use crate::shared::{
    bms_kernels::SealPrograms,
    bms_seal::{BmsPageSealer, BmsSeal, SealSite},
    decode_graph::device::Cycle,
    elastic_vmm::{ElasticVmmConfig, SidecarWakeSender},
    memory::device::Stream,
    prefill_packing::{Limits, MemberOutcome, PackingMode},
    prefill_pipeline::UnitSegment,
    prefix::{HostCopyEngine, PrefixArgs, Toggle},
    probe,
    qwen::{
        scheduler::{self, Backend},
        Encoder,
    },
    speculation_trace::Deferred,
    token_io::{DeviceLogits, TokenSelector},
};
use crate::shared::{draft::state::DraftState, speculation::dflash::{RingSpan, TAP_ROWS}};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    elastic::{GatePhase, LaunchGate, LaunchGuard, LaunchKind},
    media::{EmbeddingCache, EncodeJob, MediaKeys, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_lfm3::families::lfm3::Config;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{cell::RefCell, collections::HashSet, ops::Range, path::Path, rc::Rc};

fn validate_member_append(
    cache_pages: usize,
    cache_slots: usize,
    served_context: usize,
    p: &Placement,
    input: &[u32],
    pool: Option<&RefPagePool>,
    written: &mut HashSet<u32>,
) -> Result<usize> {
    let end = p
        .len
        .checked_add(input.len())
        .context("LFM3 sequence overflow")?;
    ensure!(
        !input.is_empty() && end <= served_context,
        "invalid LFM3 append"
    );
    ensure!(p.slot < cache_slots, "LFM3 slot exceeds cache slots");
    let total_pages = end.div_ceil(64);
    let all_pages = p
        .pages
        .get(..total_pages)
        .context("LFM3 append lacks pages")?;
    for &page in all_pages {
        ensure!((page as usize) < cache_pages, "LFM3 page out of cache range");
    }
    let writes = &all_pages[p.len / 64..];
    for &page in writes {
        ensure!(
            written.insert(page),
            "LFM3 writes overlap across packed members"
        );
        if let Some(pool) = pool {
            ensure!(
                (page as usize) < pool.capacity() && pool.refs(page) == 1,
                "LFM3 append needs private writable pages"
            )
        }
    }
    Ok(end)
}

struct PlannedPrefill {
    call_end: usize,
    units: Vec<crate::shared::prefill_pipeline::Unit>,
}

/// Validate the full prefill append (end frontier, read/write page bounds,
/// writable-page ownership, and final-unit logit width) up front so a split
/// append can never mutate KV or `p.len` on an earlier unit before returning
/// an error on a later chunk.
fn plan_prefill_append(
    cache_pages: usize,
    cache_slots: usize,
    served_context: usize,
    unit_rows: usize,
    head_rows: usize,
    bms: bool,
    p: &Placement,
    tokens: &[u32],
    logit_rows: usize,
    scoring: bool,
    pool: &RefPagePool,
) -> Result<PlannedPrefill> {
    ensure!(
        !tokens.is_empty() && logit_rows <= tokens.len(),
        "invalid LFM3 prefill logit range"
    );
    let mut written = HashSet::new();
    let call_end = validate_member_append(
        cache_pages,
        cache_slots,
        served_context,
        p,
        tokens,
        Some(pool),
        &mut written,
    )?;
    let units = crate::shared::bms_seal::call_units(bms, p.len, tokens.len(), unit_rows, 1, 1)?;
    if !scoring && logit_rows > 0 {
        let final_live = units
            .last()
            .context("empty LFM3 prefill unit plan")?
            .rows
            .len();
        ensure!(
            logit_rows <= final_live,
            "LFM3 split prefill logit_rows ({logit_rows}) exceed final unit ({final_live})"
        );
        ensure!(
            logit_rows <= head_rows,
            "LFM3 prefill logit_rows ({logit_rows}) exceed head capacity ({head_rows})"
        );
    }
    Ok(PlannedPrefill { call_end, units })
}

/// The actual LFM3 table builder used by legacy and candidate paths. The
/// candidate calls it with a live pool witness, one eager unit, no graph cycle.
pub(super) fn pack_rows(
    cap: &CacheLayout,
    context: usize,
    served_context: usize,
    members: &[(&Placement, &[u32])],
    pool: Option<&RefPagePool>,
    for_decode: bool,
    padded_rows: usize,
    cycle: Option<Cycle>,
) -> Result<(usize, Vec<UnitSegment>, Tables, Vec<u32>)> {
    let mut segments = Vec::with_capacity(members.len());
    let mut tokens = Vec::new();
    let mut written = HashSet::new();
    for (id, (p, input)) in members.iter().enumerate() {
        let start = tokens.len();
        let end = validate_member_append(
            cap.pages,
            cap.slots,
            served_context,
            p,
            input,
            pool,
            &mut written,
        )?;
        tokens.extend_from_slice(input);
        segments.push(UnitSegment {
            sequence: id,
            rows: start..tokens.len(),
            tokens: p.len..end,
            prompt_end: false,
            snapshot: false,
            head: false,
        });
    }
    let count = tokens.len();
    ensure!(
        padded_rows >= count,
        "LFM3 padded rows below live token count"
    );
    if padded_rows > count {
        tokens.resize(padded_rows, 0);
    }
    let mut tables = Tables::new(
        &segments,
        padded_rows,
        context,
        cap.ring,
        cap.pages,
        cap.slots,
        |id| {
            Ok(Address {
                slot: members[id].0.slot,
                pages: &members[id].0.pages,
            })
        },
    )?;
    tables.decode = for_decode;
    if for_decode || cycle.is_some() {
        tables.decode_stride(cap.pages, context)?;
    }
    Ok((count, segments, tables, tokens))
}


/// Elastic VMM wake/reinit/LaunchGate controller attached to an in-process LFM3 sidecar
/// `Runtime` when `ELASTIC_VMM=on` (`None` when `ELASTIC_VMM=off` -> zero overhead).
pub struct ElasticLfm3Controller<'a> {
    pub slot_id: u32,
    pub launch_gate: Arc<LaunchGate>,
    pub wake_tx: SidecarWakeSender,
    pub config: ElasticVmmConfig,
    pub active_requests: Arc<AtomicUsize>,
    pub activity_seq: Arc<AtomicU64>,
    pub admission_lock: Arc<Mutex<()>>,
    pub mirror: PinnedWeightMirror,
    pub weights_va: CuteafdDeviceBuffer,
    pub h2d_stream: Rc<Stream<'a>>,
    pub cfg: Config,
    pub decode_rows: usize,
    pub decode_graphs: bool,
    pub stop_flag: Arc<AtomicBool>,
    pub stop_notify: Arc<tokio::sync::Notify>,
    graphs_prewarmed: Cell<bool>,
    wait_rt: tokio::runtime::Runtime,
}

impl<'a> ElasticLfm3Controller<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slot_id: u32,
        launch_gate: Arc<LaunchGate>,
        wake_tx: SidecarWakeSender,
        config: ElasticVmmConfig,
        active_requests: Arc<AtomicUsize>,
        activity_seq: Arc<AtomicU64>,
        admission_lock: Arc<Mutex<()>>,
        mirror: PinnedWeightMirror,
        weights_va: CuteafdDeviceBuffer,
        h2d_stream: Rc<Stream<'a>>,
        cfg: Config,
        decode_rows: usize,
        decode_graphs: bool,
        stop_flag: Arc<AtomicBool>,
        stop_notify: Arc<tokio::sync::Notify>,
    ) -> Result<Self> {
        let wait_rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .context("creating LFM3 elastic wake wait runtime")?;
        Ok(Self {
            slot_id,
            launch_gate,
            wake_tx,
            config,
            active_requests,
            activity_seq,
            admission_lock,
            mirror,
            weights_va,
            h2d_stream,
            cfg,
            decode_rows,
            decode_graphs,
            stop_flag,
            stop_notify,
            graphs_prewarmed: Cell::new(false),
            wait_rt,
        })
    }

    /// Ensure `sidecar_va["lfm3"]` is `Resident` within `SIDECAR_STAGE_TIMEOUT_MS`:
    /// - Fast path: already `Resident` -> immediate `Ok(())`.
    /// - `Faulted`: immediate fail-closed `Err` (HTTP 503).
    /// - `Cold`/`Closing`: sends `SidecarWakeEvent::WakeRequest`, waits up to deadline, streams
    ///   weights in 32 MiB chunks under `LaunchGate(Waking)`, runs `reinit_persistent_state()`
    ///   (`ids` zero + `probabilities` 1.0f32 + RoPE tables + zero KV/conv/SWA) under
    ///   `LaunchGate(Waking)`, optionally prewarms decode graphs ONCE on wake #1, drains streams,
    ///   sends `UploadComplete`, and waits for `GatePhase::Resident` promotion!
    pub fn ensure_resident(
        &self,
        engine: &Engine<'a>,
        cache: &mut Snapshots<'a>,
    ) -> std::result::Result<(), String> {
        if self.stop_flag.load(Ordering::Acquire) {
            return Err("LFM3 elastic sidecar shutting down".into());
        }
        match self.launch_gate.phase() {
            GatePhase::Resident => return Ok(()),
            GatePhase::Faulted => {
                return Err("LFM3 elastic sidecar is permanently faulted".into());
            }
            _ => {}
        }

        // Evicted or cold: drop any stale CPU prefix entries before staging fresh KV.
        cache.clear_for_evicted_sidecar();

        let timeout = Duration::from_millis(self.config.stage_timeout_ms);
        let deadline = Instant::now() + timeout;
        let reply_rx = self
            .wake_tx
            .request_wake(self.slot_id)
            .map_err(|e| format!("LFM3 elastic sidecar wake request failed: {e}"))?;
        let gen = await_wake_grant_bounded(
            &self.wait_rt,
            &self.wake_tx,
            self.slot_id,
            reply_rx,
            deadline,
            self.config.stage_timeout_ms,
            &self.stop_flag,
            &self.stop_notify,
        )?;

        if self.launch_gate.phase() == GatePhase::Resident
            && self.launch_gate.generation() == gen
        {
            return Ok(());
        }

        // Perform 32 MiB chunked H2D upload + persistent constant/RoPE reinit + KV zeroing
        // strictly under generation-bound `LaunchGate(Waking)` guards with deadline + stop checks!
        let library = engine.ranks[0].stream.device.library;
        let device_id = engine.ranks[0].stream.device.id;
        let stage_res: Result<()> = (|| {
            self.mirror.upload_chunked_under_gate(
                library,
                device_id,
                self.weights_va,
                self.h2d_stream.raw,
                &self.launch_gate,
                gen,
                ELASTIC_H2D_CHUNK_BYTES,
                deadline,
                &self.stop_flag,
            )?;
            wait_stream_bounded(
                library,
                device_id,
                self.h2d_stream.raw,
                deadline,
                &self.stop_flag,
                "LFM3 H2D weight upload",
            )?;

            if self.stop_flag.load(Ordering::Acquire) {
                bail!("LFM3 elastic staging aborted by sidecar shutdown before persistent reinit");
            }
            if Instant::now() >= deadline {
                bail!(
                    "LFM3 elastic staging timed out after {} ms before persistent reinit",
                    self.config.stage_timeout_ms
                );
            }

            // Reinitialize workspace constants (`ids`, `probabilities`), RoPE tables, and zero KV.
            {
                let _guard = self
                    .launch_gate
                    .try_enter(gen, LaunchKind::Waking)
                    .map_err(|e| anyhow::anyhow!("LFM3 reinit_persistent_state preempted: {e}"))?;
                engine.reinit_persistent_state(&self.cfg)?;
            }

            // One-time decode graph prewarm on wake #1 ONLY (invariant sidecar_va -> 0 recaptures
            // across all subsequent wakes #2..#N!), followed by re-zeroing KV/conv/SWA scratch.
            if self.decode_graphs && !self.graphs_prewarmed.get() {
                if self.stop_flag.load(Ordering::Acquire) {
                    bail!("LFM3 elastic staging aborted by sidecar shutdown before graph prewarm");
                }
                if Instant::now() >= deadline {
                    bail!(
                        "LFM3 elastic staging timed out after {} ms before graph prewarm",
                        self.config.stage_timeout_ms
                    );
                }
                {
                    let _guard = self
                        .launch_gate
                        .try_enter(gen, LaunchKind::Waking)
                        .map_err(|e| anyhow::anyhow!("LFM3 one-time graph prewarm preempted: {e}"))?;
                    engine.prewarm_graphs(self.decode_rows)?;
                    engine.ranks[0].cache.zero_buffers_async(&engine.ranks[0].stream)?;
                }
                self.graphs_prewarmed.set(true);
            }

            wait_stream_bounded(
                library,
                device_id,
                engine.ranks[0].stream.raw,
                deadline,
                &self.stop_flag,
                "LFM3 compute staging",
            )?;
            Ok(())
        })();

        publish_stage_outcome(
            &self.wake_tx,
            self.slot_id,
            gen,
            stage_res,
            deadline,
            self.config.stage_timeout_ms,
            &self.stop_flag,
        )?;

        // Wait bounded up to overall `SIDECAR_STAGE_TIMEOUT_MS` deadline for scheduler promotion.
        loop {
            let phase = self.launch_gate.phase();
            let cur_gen = self.launch_gate.generation();
            if phase == GatePhase::Resident && cur_gen == gen {
                return Ok(());
            }
            if phase == GatePhase::Faulted {
                return Err("LFM3 elastic sidecar faulted during wake promotion".into());
            }
            if cur_gen > gen {
                return Err("LFM3 elastic sidecar wake preempted by urgent primary KV pressure".into());
            }
            if self.stop_flag.load(Ordering::Acquire) {
                return Err("LFM3 elastic sidecar shutting down during wake promotion".into());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "LFM3 elastic sidecar promotion timed out after {} ms",
                    self.config.stage_timeout_ms
                ));
            }
            std::thread::sleep(Duration::from_micros(250));
        }
    }

    pub fn enter_inference(&self) -> std::result::Result<LaunchGuard, String> {
        let gen = self.launch_gate.generation();
        self.launch_gate
            .try_enter(gen, LaunchKind::Inference)
            .map_err(|e| format!("LFM3 elastic sidecar evicted or unavailable: {e}"))
    }
}

trait StreamWaitOps {
    fn get_device(&mut self) -> Result<i32>;
    fn set_device(&mut self, device_id: i32) -> Result<()>;
    fn event_create_ordering(&mut self) -> Result<*mut std::ffi::c_void>;
    unsafe fn event_record(
        &mut self,
        event: *mut std::ffi::c_void,
        stream: *mut std::ffi::c_void,
    ) -> Result<()>;
    unsafe fn event_query(&mut self, event: *mut std::ffi::c_void) -> Result<bool>;
    unsafe fn event_destroy(&mut self, event: *mut std::ffi::c_void) -> Result<()>;
}

impl StreamWaitOps for &NativeLibrary {
    fn get_device(&mut self) -> Result<i32> {
        self.cuda_get_device()
    }
    fn set_device(&mut self, device_id: i32) -> Result<()> {
        self.cuda_set_device(device_id)
    }
    fn event_create_ordering(&mut self) -> Result<*mut std::ffi::c_void> {
        self.cuda_event_create_ordering()
    }
    unsafe fn event_record(
        &mut self,
        event: *mut std::ffi::c_void,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        unsafe { self.cuda_event_record(event, stream) }
    }
    unsafe fn event_query(&mut self, event: *mut std::ffi::c_void) -> Result<bool> {
        unsafe { self.cuda_event_query(event) }
    }
    unsafe fn event_destroy(&mut self, event: *mut std::ffi::c_void) -> Result<()> {
        unsafe { self.cuda_event_destroy(event) }
    }
}

/// Publish the final staging outcome to the coordinator, rechecking shutdown and the wake
/// deadline BEFORE emitting `UploadComplete(Ok(()))` so a worker descheduled across expiry
/// cannot publish success for an expired or shutting-down wake.
fn publish_stage_outcome(
    wake_tx: &SidecarWakeSender,
    slot_id: u32,
    gen: u64,
    stage_res: Result<()>,
    deadline: Instant,
    stage_timeout_ms: u64,
    stop_flag: &AtomicBool,
) -> std::result::Result<(), String> {
    let checked = match stage_res {
        Ok(()) if stop_flag.load(Ordering::Acquire) => {
            Err(anyhow::anyhow!("LFM3 elastic staging aborted by sidecar shutdown before publish"))
        }
        Ok(()) if Instant::now() >= deadline => Err(anyhow::anyhow!(
            "LFM3 elastic staging timed out after {stage_timeout_ms} ms before publish"
        )),
        other => other,
    };
    match checked {
        Ok(()) => {
            wake_tx
                .notify_upload_complete(slot_id, gen, Ok(()))
                .map_err(|e| format!("LFM3 upload completion notify failed: {e}"))?;
            Ok(())
        }
        Err(err) => {
            let msg = format!("{err:#}");
            let _ = wake_tx.notify_upload_complete(slot_id, gen, Err(msg.clone()));
            Err(format!("LFM3 elastic sidecar wake staging failed: {msg}"))
        }
    }
}

/// Deadline- and shutdown-aware CUDA stream completion wait using `cudaEventRecord` +
/// non-blocking `cudaEventQuery` polling instead of unbounded `cudaStreamSynchronize`.
///
/// Rechecks `stop_flag` and `deadline` BEFORE querying AND BEFORE accepting readiness so a
/// worker descheduled across expiry never treats a late-ready event as an in-time completion.
/// Always calls `cudaEventDestroy` before returning (CUDA defers release of recorded,
/// incomplete events non-blockingly). Callers route timeout/stop errors through failed-wake
/// `UploadComplete(Err)` cleanup so the coordinator fences/quarantines without unmapping
/// in-flight GPU work.
fn wait_stream_bounded_with<O: StreamWaitOps>(
    ops: &mut O,
    device_id: i32,
    stream: *mut std::ffi::c_void,
    deadline: Instant,
    stop_flag: &AtomicBool,
    stage: &str,
) -> Result<()> {
    if stop_flag.load(Ordering::Acquire) {
        bail!("{stage} aborted by sidecar shutdown");
    }
    if Instant::now() >= deadline {
        bail!("{stage} timed out before stream fence");
    }
    let prev_dev = ops.get_device().ok();
    ops.set_device(device_id)
        .with_context(|| format!("cuda_set_device({device_id}) failed for {stage}"))?;

    let outcome = (|| -> Result<()> {
        let ev = ops
            .event_create_ordering()
            .with_context(|| format!("cudaEventCreate failed for {stage}"))?;
        // SAFETY: `ev` is newly created on `device_id`, `stream` is live on this worker thread.
        if let Err(err) = unsafe { ops.event_record(ev, stream) } {
            let _ = unsafe { ops.event_destroy(ev) };
            return Err(err).with_context(|| format!("cudaEventRecord failed for {stage}"));
        }
        let res = loop {
            if stop_flag.load(Ordering::Acquire) {
                break Err(anyhow::anyhow!(
                    "{stage} aborted by sidecar shutdown while awaiting GPU completion"
                ));
            }
            if Instant::now() >= deadline {
                break Err(anyhow::anyhow!("{stage} timed out awaiting GPU completion"));
            }
            // SAFETY: `ev` was recorded on `stream` on `device_id`.
            match unsafe { ops.event_query(ev) } {
                Ok(true) => {
                    if stop_flag.load(Ordering::Acquire) {
                        break Err(anyhow::anyhow!(
                            "{stage} aborted by sidecar shutdown before accepting GPU completion"
                        ));
                    }
                    if Instant::now() >= deadline {
                        break Err(anyhow::anyhow!(
                            "{stage} timed out before accepting GPU completion"
                        ));
                    }
                    break Ok(());
                }
                Ok(false) => {}
                Err(err) => {
                    break Err(err).with_context(|| format!("cudaEventQuery failed for {stage}"));
                }
            }
            if stop_flag.load(Ordering::Acquire) {
                break Err(anyhow::anyhow!(
                    "{stage} aborted by sidecar shutdown while awaiting GPU completion"
                ));
            }
            if Instant::now() >= deadline {
                break Err(anyhow::anyhow!("{stage} timed out awaiting GPU completion"));
            }
            std::thread::sleep(Duration::from_micros(100));
        };
        // SAFETY: `ev` is destroyed exactly once; CUDA defers release if still incomplete.
        let _ = unsafe { ops.event_destroy(ev) };
        res
    })();

    if let Some(prev) = prev_dev {
        if prev != device_id {
            let _ = ops.set_device(prev);
        }
    }
    outcome
}

/// Deadline-bounded multi-stream drain for clean elastic sidecar retirement (replaces unbounded
/// `cudaStreamSynchronize` so a stalled stream from a shutdown-interrupted wake fails cleanly
/// within `timeout` instead of hanging forever while holding the slot stream mutex).
pub(crate) fn drain_streams_bounded_with<O: StreamWaitOps>(
    ops: &mut O,
    device_id: i32,
    streams: &[*mut std::ffi::c_void],
    timeout: Duration,
    stage: &str,
) -> Result<()> {
    let active: Vec<*mut std::ffi::c_void> =
        streams.iter().copied().filter(|p| !p.is_null()).collect();
    if active.is_empty() {
        return Ok(());
    }
    let deadline = Instant::now() + timeout;
    let prev_dev = ops.get_device().ok();
    ops.set_device(device_id)
        .with_context(|| format!("cuda_set_device({device_id}) failed for {stage}"))?;

    let outcome = (|| -> Result<()> {
        let mut events: Vec<*mut std::ffi::c_void> = Vec::with_capacity(active.len());
        for stream in active {
            let ev = match ops.event_create_ordering() {
                Ok(ev) => ev,
                Err(err) => {
                    for created in events {
                        let _ = unsafe { ops.event_destroy(created) };
                    }
                    return Err(err).with_context(|| format!("cudaEventCreate failed for {stage}"));
                }
            };
            // SAFETY: `ev` is newly created on `device_id`, `stream` is live on this worker thread.
            if let Err(err) = unsafe { ops.event_record(ev, stream) } {
                let _ = unsafe { ops.event_destroy(ev) };
                for created in events {
                    let _ = unsafe { ops.event_destroy(created) };
                }
                return Err(err).with_context(|| format!("cudaEventRecord failed for {stage}"));
            }
            events.push(ev);
        }

        let mut pending = vec![true; events.len()];
        let res = loop {
            let mut any_pending = false;
            for (idx, &ev) in events.iter().enumerate() {
                if !pending[idx] {
                    continue;
                }
                // SAFETY: `ev` was recorded on a live stream of `device_id`.
                match unsafe { ops.event_query(ev) } {
                    Ok(true) => pending[idx] = false,
                    Ok(false) => any_pending = true,
                    Err(err) => {
                        for created in &events {
                            let _ = unsafe { ops.event_destroy(*created) };
                        }
                        return Err(err)
                            .with_context(|| format!("cudaEventQuery failed for {stage}"));
                    }
                }
            }
            if !any_pending {
                break Ok(());
            }
            if Instant::now() >= deadline {
                break Err(anyhow::anyhow!(
                    "{stage} timed out after {} ms awaiting stream retirement",
                    timeout.as_millis()
                ));
            }
            std::thread::sleep(Duration::from_micros(100));
        };

        for ev in events {
            // SAFETY: each created event is destroyed exactly once (CUDA defers release if pending).
            let _ = unsafe { ops.event_destroy(ev) };
        }
        res
    })();

    if let Some(prev) = prev_dev {
        if prev != device_id {
            let _ = ops.set_device(prev);
        }
    }
    outcome
}

fn wait_stream_bounded(
    library: &NativeLibrary,
    device_id: i32,
    stream: *mut std::ffi::c_void,
    deadline: Instant,
    stop_flag: &AtomicBool,
    stage: &str,
) -> Result<()> {
    let mut ops: &NativeLibrary = library;
    wait_stream_bounded_with(&mut ops, device_id, stream, deadline, stop_flag, stage)
}

/// Wait for a wake grant reply up to `deadline` while watching `stop_flag`/`stop_notify`.
///
/// If waiting times out or is cancelled by shutdown, explicitly closes `reply_rx` and checks
/// `reply_rx.try_recv()` for a grant that raced into the channel immediately prior to `close()`;
/// if one arrived, immediately reports `UploadComplete(Err)` so the coordinator rolls back the
/// generation instead of stranding slabs in `Waking`.
fn await_wake_grant_bounded(
    wait_rt: &tokio::runtime::Runtime,
    wake_tx: &SidecarWakeSender,
    slot_id: u32,
    mut reply_rx: tokio::sync::oneshot::Receiver<
        std::result::Result<u64, crate::shared::elastic_vmm::SidecarWakeError>,
    >,
    deadline: Instant,
    stage_timeout_ms: u64,
    stop_flag: &AtomicBool,
    stop_notify: &tokio::sync::Notify,
) -> std::result::Result<u64, String> {
    enum GrantOutcome {
        Reply(
            std::result::Result<
                std::result::Result<u64, crate::shared::elastic_vmm::SidecarWakeError>,
                tokio::sync::oneshot::error::RecvError,
            >,
        ),
        TimedOut,
        Stopped,
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        reply_rx.close();
        if let Ok(Ok(gen)) = reply_rx.try_recv() {
            let _ = wake_tx.notify_upload_complete(
                slot_id,
                gen,
                Err(format!(
                    "LFM3 elastic sidecar stage wake timed out after {stage_timeout_ms} ms before staging"
                )),
            );
        }
        return Err(format!(
            "LFM3 elastic sidecar stage wake timed out after {stage_timeout_ms} ms"
        ));
    }

    let outcome = wait_rt.block_on(async {
        let notified = stop_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if stop_flag.load(Ordering::Acquire) {
            return GrantOutcome::Stopped;
        }
        let sleep = tokio::time::sleep(remaining);
        tokio::pin!(sleep);
        tokio::select! {
            res = &mut reply_rx => GrantOutcome::Reply(res),
            _ = &mut sleep => GrantOutcome::TimedOut,
            _ = notified => GrantOutcome::Stopped,
        }
    });

    match outcome {
        GrantOutcome::Reply(Ok(Ok(gen))) => Ok(gen),
        GrantOutcome::Reply(Ok(Err(err))) => {
            Err(format!("LFM3 elastic sidecar wake refused: {err}"))
        }
        GrantOutcome::Reply(Err(_)) => Err("LFM3 elastic sidecar wake reply dropped".to_string()),
        GrantOutcome::TimedOut => {
            reply_rx.close();
            if let Ok(Ok(gen)) = reply_rx.try_recv() {
                let _ = wake_tx.notify_upload_complete(
                    slot_id,
                    gen,
                    Err(format!(
                        "LFM3 elastic sidecar stage wake timed out after {stage_timeout_ms} ms before staging"
                    )),
                );
            }
            Err(format!(
                "LFM3 elastic sidecar stage wake timed out after {stage_timeout_ms} ms"
            ))
        }
        GrantOutcome::Stopped => {
            reply_rx.close();
            if let Ok(Ok(gen)) = reply_rx.try_recv() {
                let _ = wake_tx.notify_upload_complete(
                    slot_id,
                    gen,
                    Err("LFM3 elastic sidecar shutting down before wake staging".into()),
                );
            }
            Err("LFM3 elastic sidecar shutting down during wake".to_string())
        }
    }
}

pub struct Runtime<'a> {
    pub engine: Engine<'a>,
    decode_rows: usize,
    served_context: usize,
    host: Option<cuteafd_hostcache::config::Config>,
    planned_kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    profile: RefCell<[f64; 2]>,
    packing: PackingMode,
    elastic: Option<ElasticLfm3Controller<'a>>,
}
impl BmsPageSealer for Runtime<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(
            site == SealSite::Commit,
            "LFM3 public sealer accepts only commit"
        );
        self.engine.seal_commit(seals)
    }
}

impl<'a> Runtime<'a> {
    /// The drafter of the one card, if this target was loaded with it.
    fn spec(&self) -> Option<&draft::Speculation<'a>> {
        self.engine.ranks[0].spec.as_ref()
    }
    pub fn new(
        engine: Engine<'a>,
        decode_rows: usize,
        served_context: usize,
        host: Option<cuteafd_hostcache::config::Config>,
        packing: PackingMode,
    ) -> Result<Self> {
        super::validate_bms_decode_rows(engine.full_kv_layout(), Some(u32::try_from(decode_rows)?))?;
        ensure!(
            decode_rows > 0
                && engine
                    .ranks
                    .iter()
                    .all(|r| decode_rows <= r.work.capacity && decode_rows <= r.work.head_rows),
            "LFM3 decode head capacity"
        );
        ensure!(
            served_context > 0 && served_context <= engine.ranks[0].work.context,
            "LFM3 served context differs from admission"
        );
        Ok(Self {
            engine,
            decode_rows,
            served_context,
            host,
            planned_kv_tier_host: None,
            profile: RefCell::new([0.0; 2]),
            packing,
            elastic: None,
        })
    }

    /// Attach the planner-admitted `#1623` `KV_TIER` host-vault sizing plan verified
    /// non-tautologically before runtime vault allocation.
    pub fn with_planned_kv_tier_host(
        mut self,
        plan: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    ) -> Self {
        self.planned_kv_tier_host = plan;
        self
    }

    /// Attach the opt-in elastic VMM controller (`ELASTIC_VMM=on` sidecar mode only).
    pub fn with_elastic_controller(mut self, controller: ElasticLfm3Controller<'a>) -> Self {
        self.elastic = Some(controller);
        self
    }

    /// Deadline-bounded drain of the sidecar's compute and H2D CUDA streams before retiring them
    /// on clean shutdown (must run BEFORE `retire_sidecar_backend` destroys the streams). Uses
    /// non-blocking `cudaEventRecord` + `cudaEventQuery` polling instead of unbounded
    /// `cudaStreamSynchronize` so a stalled stream from an interrupted wake fails closed within
    /// `timeout` rather than hanging forever under the slot stream lock.
    pub fn drain_elastic_streams_bounded(&self, timeout: Duration) -> Result<()> {
        let Some(first_rank) = self.engine.ranks.first() else {
            return Ok(());
        };
        let library = first_rank.stream.device.library;
        let device_id = first_rank.stream.device.id;
        let mut streams: Vec<*mut std::ffi::c_void> = self
            .engine
            .ranks
            .iter()
            .map(|r| r.stream.raw)
            .collect();
        if let Some(ctrl) = &self.elastic {
            streams.push(ctrl.h2d_stream.raw);
        }
        let mut ops: &NativeLibrary = library;
        drain_streams_bounded_with(
            &mut ops,
            device_id,
            &streams,
            timeout,
            "LFM3 elastic retirement drain",
        )
    }

    fn enter_elastic_inference(&self) -> Result<Option<LaunchGuard>> {
        match &self.elastic {
            Some(ctrl) => ctrl
                .enter_inference()
                .map(Some)
                .map_err(|e| anyhow::anyhow!("{e}")),
            None => Ok(None),
        }
    }

    fn packed(
        &self,
        members: &[(&Placement, &[u32])],
        pool: Option<&RefPagePool>,
        for_decode: bool,
        padded_rows: usize,
        cycle: Option<Cycle>,
    ) -> Result<(usize, Vec<UnitSegment>, Tables, Vec<u32>)> {
        let base = &self.engine.ranks[0];
        pack_rows(
            &base.cache.layout,
            base.work.context,
            self.served_context,
            members,
            pool,
            for_decode,
            padded_rows,
            cycle,
        )
    }
    fn head(&self, range: std::ops::Range<usize>, live: usize) -> Result<DeviceLogits> {
        let rows = range.len();
        Ok(self.head_logits(self.engine.head(range, live)?, rows))
    }
    fn head_logits(&self, buffer: CuteafdDeviceBuffer, rows: usize) -> DeviceLogits {
        DeviceLogits {
            ptr: buffer.ptr,
            rows,
            vocab: 128000,
            stride: 128000,
            stream: self.engine.ranks[0].stream.raw,
            greedy: None,
        }
    }
    /// A decode step over each member's rows: one row without drafts, an anchor and its drafts with them. A plain
    /// step commits its rows here; a speculative one leaves the frontier and the conv histories to `accept`.
    fn verify(
        &self,
        members: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
        cycle: Option<Cycle>,
        speculative: bool,
    ) -> Result<Option<DeviceLogits>> {
        let _elastic_guard = self.enter_elastic_inference()?;
        if self.engine.bms() {
            for (p, tokens) in members.iter() {
                ensure!(
                    !tokens.is_empty()
                        && p.len / cuteafd_core::KV_BMS_SEAL_ROWS
                            == (p.len + tokens.len() - 1) / cuteafd_core::KV_BMS_SEAL_ROWS,
                    "LFM3 BMS decode append must not straddle an open 64-token page"
                );
            }
        }
        let raw_count: usize = members.iter().map(|(_, i)| i.len()).sum();
        let padded_rows = if cycle.is_some() {
            self.verify_bucket_rows(raw_count, false)
        } else {
            raw_count
        };
        let (count, segments, tables, tokens) = self.packed(
            &members.iter().map(|(p, i)| (&**p, *i)).collect::<Vec<_>>(),
            Some(pool),
            true,
            padded_rows,
            cycle,
        )?;
        let buffer = self.engine.verify_and_head(
            &tables,
            &tokens,
            &segments,
            0..padded_rows,
            padded_rows,
            cycle,
            "decode",
            members.len(),
            count,
            speculative,
        )?;
        let logits = DeviceLogits {
            ptr: buffer.ptr,
            rows: count,
            vocab: 128000,
            stride: 128000,
            stream: self.engine.ranks[0].stream.raw,
            greedy: None,
        };
        if !speculative {
            for (p, tokens) in members {
                p.len += tokens.len()
            }
        }
        Ok(Some(logits))
    }

    fn prefill_with(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        scoring: Option<probe::ScoringRows<'_>>,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        let _elastic_guard = self.enter_elastic_inference()?;
        let base = &self.engine.ranks[0];
        let plan = plan_prefill_append(
            base.cache.layout.pages,
            base.cache.layout.slots,
            self.served_context,
            base.work.capacity,
            base.work.head_rows,
            self.engine.bms(),
            p,
            tokens,
            logit_rows,
            scoring.is_some(),
            pool,
        )?;
        let head_first = tokens.len() - logit_rows;
        let last_index = plan.units.len() - 1;
        let mut device_logits = None;
        for (index, unit) in plan.units.into_iter().enumerate() {
            let first = unit.rows.start;
            let end = unit.rows.end;
            let chunk = &tokens[first..end];
            let (live, segments, tables, padded_tokens) =
                self.packed(&[(p, chunk)], Some(pool), false, chunk.len(), None)?;
            if self.engine.bms() {
                let prepared = PreparedStep::prefill(
                    &tables,
                    &segments,
                    |_| {
                        Ok(Address {
                            slot: p.slot,
                            pages: &p.pages,
                        })
                    },
                    |_| Ok(plan.call_end),
                )?;
                self.engine
                    .forward_bms_prefill(&prepared, &padded_tokens, &segments)?;
            } else {
                // The drafter reads the call's last rows, whichever units they fall in.
                self.engine.tapped(
                    || draft::prefill_tap(tokens.len(), first..end).into_iter().collect(),
                    || self.engine.forward(&tables, &padded_tokens, &segments),
                )?;
            }
            p.len += live;
            if let Some(scoring) = scoring {
                let first_scored = first.max(head_first);
                if first_scored < end {
                    let count = end - first_scored;
                    let base = first_scored - first;
                    let unit_scoring = probe::ScoringRows {
                        consumer: scoring.consumer,
                        position: scoring.position + (first_scored - head_first),
                    };
                    for span in probe::head_spans(count, self.engine.ranks[0].work.head_rows)? {
                        let logits = self.head(base + span.start..base + span.end, live)?;
                        unit_scoring.record(self.library(), span.start, &logits)?;
                    }
                }
            } else if index == last_index && logit_rows > 0 {
                device_logits = Some(self.head(live - logit_rows..live, live)?);
            }
        }
        if logit_rows == 0 {
            return Ok(None);
        }
        if scoring.is_some() {
            Ok(Some(probe::ScoreLogits::Recorded))
        } else {
            Ok(device_logits.map(probe::ScoreLogits::Device))
        }
    }
}

/// A caller's live placement witness captured when preparing this private
/// eager unit. Both committed frontier and physical page generations must
/// still match; the pool is borrowed during execution and no prefix/state
/// publication occurs until every seal completes.
pub(super) struct CandidateMember<'p> {
    pub placement: &'p mut Placement,
    pub tokens: &'p [u32],
    pub start: usize,
    pub slot: usize,
    /// All prefix+append pages read or written by this unit, in logical order.
    pub pages: &'p [(u32, u32)],
    /// Whole-call final token frontier for prefill; None for decode.
    pub call_end: Option<usize>,
}

fn validate_candidate_members(
    members: &[CandidateMember<'_>],
    pool: &RefPagePool,
    context: usize,
    decode: bool,
) -> Result<usize> {
    ensure!(
        !members.is_empty() && !pool.is_parity() && pool.reserved() == 0,
        "LFM3 candidate requires a nonempty uniform page pool/unit"
    );
    let mut total = 0usize;
    let mut slots = HashSet::new();
    for m in members {
        let p = &*m.placement;
        let end = p
            .len
            .checked_add(m.tokens.len())
            .context("LFM3 candidate frontier overflow")?;
        ensure!(
            p.len == m.start
                && p.slot == m.slot
                && slots.insert(p.slot)
                && !m.tokens.is_empty()
                && end <= context,
            "stale or invalid LFM3 candidate member frontier"
        );
        if decode {
            ensure!(
                m.call_end.is_none() && p.len / 64 == (end - 1) / 64,
                "LFM3 candidate decode may not straddle an open page"
            );
        } else {
            let call_end = m
                .call_end
                .context("LFM3 BMS needs the whole prefill call end")?;
            ensure!(
                call_end >= end && call_end <= context,
                "invalid LFM3 candidate whole prefill frontier"
            );
            cuteafd_core::prefill_seals(p.len..end, call_end)?;
        }
        let pages = p
            .pages
            .get(..end.div_ceil(64))
            .context("LFM3 candidate lacks pages")?;
        ensure!(
            pages.len() == m.pages.len(),
            "stale LFM3 candidate page list"
        );
        for (&id, &(witness_id, generation)) in pages.iter().zip(m.pages) {
            ensure!(
                id == witness_id
                    && (id as usize) < pool.capacity()
                    && pool.refs(id) > 0
                    && pool.generation(id) == generation,
                "stale LFM3 candidate page generation"
            );
        }
        total = total
            .checked_add(m.tokens.len())
            .context("LFM3 candidate row count overflow")?;
    }
    Ok(total)
}

fn publish_candidate_frontiers<T>(
    submitted: Result<T>,
    members: &mut [CandidateMember<'_>],
    segments: &[UnitSegment],
    retire_after_drift: impl FnOnce(),
) -> Result<T> {
    // A pre-submit refusal leaves the engine live, and a submission failure
    // has already been retired by Engine::execute. Neither is publication drift.
    let output = submitted?;
    if members.len() != segments.len()
        || !members
            .iter()
            .zip(segments)
            .all(|(m, s)| m.placement.len == s.tokens.start && m.start == s.tokens.start)
    {
        // The native append completed but its state cannot be published.
        // Retire before returning rather than allowing a subsequent writer.
        retire_after_drift();
        bail!("LFM3 candidate frontier changed before publication");
    }
    for (member, span) in members.iter_mut().zip(segments) {
        member.placement.len = span.tokens.end;
    }
    Ok(output)
}

/// Private eager backend, deliberately not a public scheduler Backend. It
/// consumes caller-supplied actual admitted rank owners; a native role/pin
/// and placement qualification are required before a serving route exists.
pub(super) struct CandidateRuntime<'e, 'a> {
    runner: BmsRunner<'e, 'a>,
    served_context: usize,
}

impl<'e, 'a> CandidateRuntime<'e, 'a> {
    pub fn new(
        engine: &'e mut Engine<'a>,
        seals: Vec<SealPrograms<'a>>,
        served_context: usize,
    ) -> Result<Self> {
        ensure!(
            !engine.ranks.is_empty()
                && served_context > 0
                && served_context <= engine.ranks[0].work.context,
            "invalid LFM3 BMS candidate context"
        );
        Ok(Self {
            runner: BmsRunner::new(engine, seals)?,
            served_context,
        })
    }

    /// One page-bounded packed unit. No automatic chunk split, padded graph
    /// bucket, speculative acceptance or multi-wave route. The caller chooses
    /// a single contiguous head range in packed row space (or no head).
    pub fn append(
        &mut self,
        members: &mut [CandidateMember<'_>],
        pool: &RefPagePool,
        decode: bool,
        head: Option<Range<usize>>,
    ) -> Result<Option<DeviceLogits>> {
        let total = validate_candidate_members(members, pool, self.served_context, decode)?;
        let engine = self.runner.engine();
        let rank = &engine.ranks[0];
        ensure!(
            total <= rank.work.capacity && pool.capacity() == rank.cache.layout.pages,
            "LFM3 candidate unit exceeds one admitted wave/pool"
        );
        let reads = members
            .iter()
            .map(|m| (&*m.placement, m.tokens))
            .collect::<Vec<_>>();
        let (count, segments, tables, tokens) = pack_rows(
            &rank.cache.layout,
            rank.work.context,
            self.served_context,
            &reads,
            Some(pool),
            decode,
            total,
            None,
        )?;
        ensure!(count == total, "LFM3 candidate packed row count drift");
        let placement = |id: usize| {
            Ok(Address {
                slot: members[id].placement.slot,
                pages: &members[id].placement.pages,
            })
        };
        let prepared = if decode {
            PreparedStep::decode(&tables, &segments, placement)?
        } else {
            PreparedStep::prefill(&tables, &segments, placement, |id| {
                members[id].call_end.context("missing LFM3 whole call end")
            })?
        };
        let committed = if decode {
            members
                .iter()
                .zip(&segments)
                .map(|(m, s)| Ok((i32::try_from(m.placement.slot)?, s.tokens.end)))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let head_rows = head.as_ref().map_or(0, |r| r.len());
        let submitted = self.runner.run_unit(&prepared, &tokens, head, &committed);
        // The eager runner drained every rank including all seals. Only now
        // publish placement lengths; an error above leaves these untouched.
        let output = publish_candidate_frontiers(submitted, members, &segments, || {
            self.runner.abort_publication()
        })?;
        Ok(output.map(|buffer| DeviceLogits {
            ptr: buffer.ptr,
            rows: head_rows,
            vocab: 128000,
            stride: 128000,
            stream: self.runner.engine().ranks[0].stream.raw,
            greedy: None,
        }))
    }
}

impl<'a> Backend<'a> for Runtime<'a> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    /// What the drafter's rings in a snapshot's mark hold.
    type Meta = RingSpan;
    type Prefix = Prefix<'a>;
    fn geometry(&self) -> scheduler::Geometry {
        let r = &self.engine.ranks[0];
        scheduler::Geometry {
            family: "lfm3",
            vocab_size: 128000,
            max_context: self.served_context,
            slots: r.cache.layout.slots,
            prefill_rows: r.work.capacity,
            decode_rows: self.decode_rows,
        }
    }
    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::CHATML_USER)
    }
    fn library(&self) -> &'a NativeLibrary {
        self.engine.ranks[0].stream.device.library
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        selector.reserve_sampler()
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> Result<(Self::Prefix, Snapshots<'a>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "LFM3 convolution requires exact prefix marks"
        );
        if args.kv_tier.into_mode().is_enabled() {
            ensure!(
                self.elastic.is_none(),
                "LFM3 elastic VMM sidecar does not support KV_TIER={} (use KV_TIER=off; #1521)",
                args.kv_tier.into_mode().label()
            );
        }
        let family = self.engine.prefix()?;
        let layout = family.layout();
        let host = self
            .host
            .clone()
            .map(|config| {
                let owners = self
                    .engine
                    .ranks
                    .iter()
                    .flat_map(|r| {
                        std::iter::once(r.cache.paged.clone())
                            .chain(r.cache.marks.iter().map(Rc::clone))
                    })
                    .collect();
                HostCopyEngine::registered_owned(self.library(), owners).map(|copy| (config, copy))
            })
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, host)?;
        let conf = PrefixConfig {
            entries: args.table_entries(&layout, self.engine.ranks[0].cache.mark_slots),
            mark_slots: self.engine.ranks[0].cache.mark_slots,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        let cache = PrefixCache::new(layout.clone(), conf, host)?;
        if !crate::shared::console::is_sidecar_scope() {
            cuteafd_bench::context::set_kv(
                (layout.pages * layout.page_rows) as u64,
                Some((layout.pages * layout.page_rows) as u64),
                layout.pages as u64,
                &family.record_format().to_string(),
                host_bytes,
            );
        }
        Ok((family, cache))
    }
    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>>
    {
        let mode = args.kv_tier.into_mode();
        if mode.is_enabled() {
            ensure!(
                self.elastic.is_none(),
                "LFM3 elastic VMM sidecar does not support KV_TIER={} (use KV_TIER=off; #1521)",
                mode.label()
            );
            ensure!(
                !mode.uses_spark(),
                "LFM3 KV_TIER={} is not supported (LFM3 is RTX-only with 0 Spark peers; use KV_TIER=host-ddr5 or KV_TIER=off; #1521)",
                mode.label()
            );
        }
        crate::shared::kv_paging::build_shared_kv_tier_runtime_with_plan(
            args,
            family,
            cache,
            self.planned_kv_tier_host,
        )
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(job.media.is_empty(), "LFM3 checkpoint accepts text");
        let keys = MediaKeys::new(&tokens, 128000, &[])?;
        let media = RequestMedia::new(Vec::new(), 2048, tokens.len())?;
        Ok((scheduler::Prompt { job, tokens, keys }, media, Vec::new()))
    }
    fn probe_features(
        &self,
        _: &scheduler::Prompt,
        media: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        ensure!(media.spans().is_empty(), "LFM3 has no media embeddings");
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> {
        Ok(())
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            pages,
            slot: slot as usize,
            len: 0,
        }
    }
    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        _: RequestMedia,
        _: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(p.len == resume, "LFM3 restored frontier mismatch");
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    /// The request goes on with the drafter's context that its snapshot kept, or without any. It drafts once a row of
    /// its own has come in.
    fn restore_draft(&self, p: &Placement, frontier: usize, _: &[u32], draft: &mut DraftState) -> Result<()> {
        let kept = self.spec().map_or(Ok(None), |spec| spec.drafter.context_span(p.slot, frontier))?;
        draft::restored(draft, frontier, kept);
        Ok(())
    }
    fn require_live(&self) -> Result<()> {
        self.engine.require_live()
    }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        match self.prefill_with(p, tokens, logit_rows, None, pool)? {
            Some(probe::ScoreLogits::Device(logits)) => Ok(Some(logits)),
            None => Ok(None),
            Some(_) => unreachable!("ordinary LFM3 prefill returns device logits"),
        }
    }
    fn streamed_prefill_scoring(&self) -> bool {
        true
    }

    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        self.prefill_with(
            p,
            tokens,
            logit_rows,
            (logit_rows > 0).then_some(probe::ScoringRows {
                consumer: probe,
                position,
            }),
            pool,
        )
    }

    /// LFM3 attests no packed-route cap: `exact` prefills each request alone.
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }
    fn packed_limits(&self) -> Option<Limits> {
        if self.engine.bms() {
            return None;
        }
        let s = self.geometry();
        Some(Limits {
            rows: s.prefill_rows,
            chunk_rows: s.prefill_rows,
            max_context: s.max_context,
            taps: self.spec().map(|_| TAP_ROWS),
        })
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let _elastic_guard = self.enter_elastic_inference()?;
        ensure!(
            sequences
                .iter()
                .all(|s| s.start == s.placement.len && (!s.neural || self.spec().is_some())),
            "invalid LFM3 packed member frontier or drafter"
        );
        // Each member's last rows, one after another in the tap rows; the shared plan bounds their sum.
        let taps = match (self.spec(), self.packed_limits()) {
            (Some(_), Some(limits)) => crate::shared::prefill_packing::plan(
                &sequences.iter().map(|s| (s.placement.len, s.tokens.len())).collect::<Vec<_>>(),
                &limits,
            )?,
            _ => Vec::new(),
        };
        let total_rows: usize = sequences.iter().map(|s| s.tokens.len()).sum();
        let (count, segments, tables, padded_tokens) = self.packed(
            &sequences
                .iter()
                .map(|s| (&*s.placement, s.tokens))
                .collect::<Vec<_>>(),
            Some(pool),
            false,
            total_rows,
            None,
        )?;
        let outcomes = self.engine.tapped(
            || {
                taps.iter()
                    .filter(|segment| segment.tap_rows > 0)
                    .map(|segment| draft::TapSpan {
                        first: segment.first + segment.rows - segment.tap_rows,
                        rows: segment.tap_rows,
                        to: segment.tap_offset,
                    })
                    .collect()
            },
            || {
                self.engine.packed_prefill(
                    &tables,
                    &padded_tokens,
                    &segments,
                    count,
                    |i, buffer| on_logits(i, self.head_logits(buffer, 1)),
                )
            },
        )?;
        for (s, span) in sequences.iter_mut().zip(&segments) {
            s.placement.len = span.tokens.end;
        }
        if let Some(spec) = self.spec() {
            let rows = draft::packed_context(
                sequences.iter().zip(&taps).map(|(s, segment)| (s.neural, s.placement.slot, *segment)),
                spec.positions,
            );
            self.engine.execute(|| spec.update(&rows))?;
            for s in sequences.iter_mut().filter(|s| s.neural) {
                s.draft.extend(s.start, s.next);
            }
        }
        Ok(outcomes)
    }
    fn verify_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify(s, pool, Some(Cycle::Decode), speculative)
    }
    fn score_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify(s, pool, None, false)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        self.engine.step_rows(rows, self.decode_rows)
    }
    fn max_verify_rows_per_sequence(&self) -> Option<usize> {
        Some(self.spec().map_or(VERIFY_ROWS_PER_SEQUENCE, |spec| spec.block()))
    }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> Deferred {
        let contexts = contexts.to_vec();
        Deferred::new(
            move || serde_json::json!({"kind":"lfm3_gqa","rows":rows,"contexts":contexts}),
        )
    }
    /// The chunk's last rows were tapped during its prefill call: they become context.
    fn prefill_draft(
        &self,
        p: &Placement,
        start: usize,
        chunk: &[u32],
        next: Option<u32>,
        seq: &mut DraftState,
    ) -> Result<()> {
        let Some(spec) = self.spec() else { return Ok(()) };
        ensure!(
            !chunk.is_empty() && p.len == start + chunk.len(),
            "LFM3 draft prefill differs from the committed target frontier"
        );
        let rows = draft::prefill_context(p.slot, start, chunk.len(), spec.positions);
        self.engine.execute(|| spec.update(&rows))?;
        seq.extend(start, next);
        Ok(())
    }
    fn draft(
        &self,
        sequences: &mut [scheduler::DraftSeq<'_, Placement, DraftState>],
        timing: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let spec = self.spec().context("the LFM3 target was loaded without its drafter")?;
        let started = Instant::now();
        let mut output = vec![Vec::new(); sequences.len()];
        for seq in sequences.iter_mut() {
            seq.seq.confidence.clear();
        }
        // A request with no whole block left before the drafter's last position gets none and goes on alone.
        let selected = draft::drafting(sequences, spec.block(), spec.positions)?;
        let embed = self.engine.ranks[0].weights.embed.buffer;
        for batch in selected.chunks(spec.drafter.max_batch_sequences()) {
            let rows = batch.iter().map(|(_, seq, _)| *seq).collect::<Vec<_>>();
            let depths = batch.iter().map(|(_, _, depth)| *depth).collect::<Vec<_>>();
            let proposals = self.engine.execute(|| spec.draft(&rows, &depths, embed))?;
            ensure!(proposals.len() == batch.len(), "LFM3 draft output count differs from its batch");
            for ((index, _, depth), proposal) in batch.iter().zip(proposals) {
                ensure!(
                    proposal.tokens.len() == *depth,
                    "LFM3 draft token count {} differs from requested depth {depth}",
                    proposal.tokens.len()
                );
                sequences[*index].seq.confidence = proposal.confidence;
                output[*index] = proposal.tokens;
            }
            timing.steps += 1;
        }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(output)
    }
    fn has_draft_block(&self, placement: &Placement) -> bool {
        self.spec().is_some_and(|spec| draft::has_block(placement, spec.block(), spec.positions))
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.spec().map_or(cuteafd_core::HeadScore::None, |spec| spec.drafter.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(spec) = self.spec() {
            spec.drafter.set_selector_readback(traced, scored);
        }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        self.spec().map(|_| draft.confidence.as_slice())
    }
    /// A request that ends between a speculative step and its accept leaves rows in the replay record.
    fn cancel(&self, p: &Placement) -> Result<()> {
        if let Some(spec) = self.spec() {
            spec.cancel(p.slot);
        }
        Ok(())
    }
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
        self.engine.bms().then_some(self as &dyn BmsPageSealer)
    }
    /// Without a drafter decode commits in `verify` and there is nothing to do. With one, a speculative step's
    /// kept rows go from the replay record into the conv histories, and every drafting request's kept rows become
    /// drafter context.
    fn accept(
        &self,
        verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>],
        speculative: bool,
    ) -> Result<()> {
        let Some(spec) = self.spec() else {
            ensure!(!speculative, "LFM3 speculative accept without a drafter");
            return Ok(());
        };
        let accepted = draft::accept(verified, speculative, spec.positions)?;
        if speculative {
            self.engine.commit_conv(Some(&accepted.commits))?;
        }
        self.engine.execute(|| spec.update(&accepted.context))?;
        draft::continue_drafts(verified);
        Ok(())
    }
    fn prepare_request_for_elastic_sidecar(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        _family: &Self::Prefix,
    ) -> std::result::Result<(), String> {
        match &self.elastic {
            Some(ctrl) => {
                ctrl.activity_seq.fetch_add(1, Ordering::Release);
                ctrl.ensure_resident(&self.engine, cache)
            }
            None => Ok(()),
        }
    }
    fn enter_step_gate(&self) -> std::result::Result<Option<LaunchGuard>, String> {
        match &self.elastic {
            Some(ctrl) => ctrl.enter_inference().map(Some),
            None => Ok(None),
        }
    }
    fn on_active_requests_changed(&self, active_count: usize) {
        if let Some(ctrl) = &self.elastic {
            let prev = if active_count > 0 {
                let _admit = ctrl.admission_lock.lock().unwrap_or_else(|e| e.into_inner());
                ctrl.active_requests.swap(active_count, Ordering::SeqCst)
            } else {
                ctrl.active_requests.swap(0, Ordering::SeqCst)
            };
            if active_count > 0 || prev > 0 {
                ctrl.activity_seq.fetch_add(1, Ordering::Release);
            }
        }
    }
    fn elastic_sidecar_stop_signal(
        &self,
    ) -> Option<(Arc<AtomicBool>, Arc<tokio::sync::Notify>)> {
        self.elastic
            .as_ref()
            .map(|ctrl| (Arc::clone(&ctrl.stop_flag), Arc::clone(&ctrl.stop_notify)))
    }
}

/// Verify rows one sequence contributes to a decode step, anchor included.
/// LFM3 has no drafter (`Drafts::None`), so the scheduler verifies one row per
/// sequence; graph prewarm keys single-segment (stride-zero) tables on it.
pub const VERIFY_ROWS_PER_SEQUENCE: usize = 1;

/// Keep the padded ladder through 64. Above it the shared padded helper
/// returns exact widths, multiplying prewarm keys by every stride and TP2
/// parity. Use the admitted M128 head extent as the final padded rung.
pub fn bucket_rows(rows: usize, decode_rows: usize) -> usize {
    if (65..=128).contains(&rows) {
        128.min(decode_rows)
    } else {
        crate::shared::decode_graph::row_bucket(rows).min(decode_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_eager_candidate_rejects_stale_generation_frontier_and_straddled_units() -> Result<()>
    {
        let mut pool = RefPagePool::new(8, 64);
        let pages = pool.alloc(3)?;
        let witness = pages
            .iter()
            .map(|&id| (id, pool.generation(id)))
            .collect::<Vec<_>>();
        let mut placement = Placement {
            pages,
            slot: 2,
            len: 63,
        };
        let mut member = CandidateMember {
            placement: &mut placement,
            tokens: &[42],
            start: 63,
            slot: 2,
            pages: &witness[..1],
            call_end: None,
        };
        assert_eq!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, true)?,
            1
        );
        member.start = 62;
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, true).is_err()
        );
        member.start = 63;
        member.slot = 1;
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, true).is_err()
        );
        member.slot = 2;
        let bad = [(witness[0].0, witness[0].1.wrapping_add(1))];
        member.pages = &bad;
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, true).is_err()
        );
        member.pages = &witness[..2];
        member.tokens = &[42, 43];
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, true).is_err()
        );
        member.call_end = Some(128);
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, false).is_err(),
            "resumed partial-page unit cannot straddle a boundary"
        );
        member.tokens = &[42];
        member.pages = &witness[..1];
        assert_eq!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, false)?,
            1
        );
        member.call_end = None;
        assert!(
            validate_candidate_members(std::slice::from_ref(&member), &pool, 192, false).is_err()
        );
        Ok(())
    }

    #[test]
    fn private_eager_publication_is_atomic_across_members_after_success() -> Result<()> {
        let mut a = Placement {
            pages: vec![0],
            slot: 0,
            len: 63,
        };
        let mut b = Placement {
            pages: vec![1],
            slot: 1,
            len: 9,
        };
        let mut members = [
            CandidateMember {
                placement: &mut a,
                tokens: &[1],
                start: 63,
                slot: 0,
                pages: &[],
                call_end: None,
            },
            CandidateMember {
                placement: &mut b,
                tokens: &[2],
                start: 9,
                slot: 1,
                pages: &[],
                call_end: None,
            },
        ];
        let segment = |id, rows, tokens| UnitSegment {
            sequence: id,
            rows,
            tokens,
            prompt_end: false,
            snapshot: false,
            head: false,
        };
        let mut segments = [segment(0, 0..1, 63..64), segment(1, 1..2, 9..10)];
        let retired = std::cell::Cell::new(0);
        let retire = || retired.set(retired.get() + 1);
        for cause in [
            "pre-submit head range refusal",
            "native seal submission failed; engine retired",
        ] {
            let error = publish_candidate_frontiers::<()>(
                Err(anyhow::anyhow!(cause)),
                &mut members,
                &segments,
                retire,
            )
            .unwrap_err();
            assert_eq!(error.to_string(), cause);
            assert_eq!(retired.get(), 0, "run_unit errors must not retire at publication");
            assert_eq!([members[0].placement.len, members[1].placement.len], [63, 9]);
        }

        // A valid retry after the safe pre-submit refusal can publish normally.
        publish_candidate_frontiers(Ok(()), &mut members, &segments, retire)?;
        assert_eq!(retired.get(), 0, "normal successful publication must not retire");
        assert_eq!([members[0].placement.len, members[1].placement.len], [64, 10]);

        // A later successful native append whose publication frontier drifted
        // must retire, without publishing even the first matching member.
        members[0].start = 64;
        members[1].start = 10;
        segments[0].tokens = 64..65;
        segments[1].tokens = 9..10;
        let error = publish_candidate_frontiers(Ok(()), &mut members, &segments, retire)
            .unwrap_err();
        assert!(error.to_string().contains("frontier changed before publication"));
        assert_eq!(retired.get(), 1, "successful native append with publication drift must retire");
        assert_eq!([members[0].placement.len, members[1].placement.len], [64, 10]);
        Ok(())
    }

    #[test]
    fn verify_bucket_rows_quantizes_and_clamps_to_decode_budget() {
        for (rows, expected) in [
            (1, 1),
            (2, 4),
            (4, 4),
            (5, 16),
            (16, 16),
            (17, 64),
            (64, 64),
        ] {
            assert_eq!(bucket_rows(rows, 64), expected, "rows={rows}");
        }
        assert_eq!(bucket_rows(17, 32), 32);
        for budget in 65..=128 {
            for rows in 1..=budget {
                let expected = if rows <= 64 { bucket_rows(rows, 64) } else { budget };
                assert_eq!(bucket_rows(rows, budget), expected, "rows={rows} budget={budget}");
            }
        }
    }

    #[test]
    fn prefill_plan_validates_whole_split_append_before_first_unit() -> Result<()> {
        let (cache_pages, cache_slots) = (8, 4);
        let mut pool = RefPagePool::new(8, 64);
        let pages = pool.alloc(3)?;
        let tokens = vec![1u32; 8];
        let p = Placement {
            pages: pages.clone(),
            slot: 0,
            len: 60,
        };

        // Valid BMS split append: 60..64 (unit 0) + 64..68 (unit 1).
        let ok = plan_prefill_append(
            cache_pages,
            cache_slots,
            128,
            64,
            4,
            true,
            &p,
            &tokens,
            4,
            false,
            &pool,
        )?;
        assert_eq!(ok.call_end, 68);
        assert_eq!(ok.units.len(), 2);
        assert_eq!(ok.units[0].rows, 0..4);
        assert_eq!(ok.units[1].rows, 4..8);

        // Later chunk exceeds served_context: rejected up front even though unit 0 (60..64) fits.
        assert!(
            plan_prefill_append(
                cache_pages,
                cache_slots,
                66,
                64,
                4,
                true,
                &p,
                &tokens,
                1,
                false,
                &pool,
            )
            .is_err(),
            "later chunk past served_context must fail before unit 0"
        );

        // Later chunk lacks a backing page: rejected up front even though unit 0 has page 0.
        let short_pages = Placement {
            pages: vec![pages[0]],
            slot: 0,
            len: 60,
        };
        assert!(
            plan_prefill_append(
                cache_pages,
                cache_slots,
                128,
                64,
                4,
                true,
                &short_pages,
                &tokens,
                1,
                false,
                &pool,
            )
            .is_err(),
            "missing later-chunk page must fail before unit 0"
        );

        // Later chunk targets a shared (non-private) page: rejected up front.
        let mut shared_pool = RefPagePool::new(8, 64);
        let src_pages = shared_pool.alloc(2)?;
        let forked = shared_pool.fork(&src_pages, 128, 2)?;
        assert_eq!(shared_pool.refs(src_pages[1]), 2);
        let shared_second = Placement {
            pages: vec![shared_pool.alloc(1)?[0], src_pages[1]],
            slot: 0,
            len: 60,
        };
        assert!(
            plan_prefill_append(
                cache_pages,
                cache_slots,
                128,
                64,
                4,
                true,
                &shared_second,
                &tokens,
                1,
                false,
                &shared_pool,
            )
            .is_err(),
            "non-private later-chunk page must fail before unit 0"
        );
        drop(forked);

        // Final-unit logit-width overflow (logit_rows=5 > final_live=4) rejected up front when not scoring.
        assert!(
            plan_prefill_append(
                cache_pages,
                cache_slots,
                128,
                64,
                8,
                true,
                &p,
                &tokens,
                5,
                false,
                &pool,
            )
            .is_err(),
            "logit_rows exceeding final unit must fail before unit 0"
        );
        // Scoring streams every unit's rows through head_spans, so logit_rows=8 across two units is valid.
        let scored = plan_prefill_append(
            cache_pages,
            cache_slots,
            128,
            64,
            4,
            true,
            &p,
            &tokens,
            8,
            true,
            &pool,
        )?;
        assert_eq!(scored.units.len(), 2);
        // Non-scoring logit_rows exceeding head capacity rejected up front.
        assert!(
            plan_prefill_append(
                cache_pages,
                cache_slots,
                128,
                64,
                2,
                true,
                &p,
                &tokens,
                4,
                false,
                &pool,
            )
            .is_err(),
            "logit_rows exceeding head capacity must fail before unit 0"
        );
        Ok(())
    }

    #[test]
    fn wait_stream_bounded_enforces_deadline_and_stop_flag_and_destroys_events() -> Result<()> {
        use std::collections::BTreeSet;

        struct MockStreamWait {
            device: i32,
            next_ev: usize,
            live_events: BTreeSet<usize>,
            destroyed_events: Vec<usize>,
            queries_before_ready: usize,
            query_calls: usize,
            query_error: bool,
            sleep_on_query: Option<Duration>,
            set_stop_on_query: Option<Arc<AtomicBool>>,
        }

        impl MockStreamWait {
            fn new(queries_before_ready: usize) -> Self {
                Self {
                    device: 0,
                    next_ev: 100,
                    live_events: BTreeSet::new(),
                    destroyed_events: Vec::new(),
                    queries_before_ready,
                    query_calls: 0,
                    query_error: false,
                    sleep_on_query: None,
                    set_stop_on_query: None,
                }
            }
        }

        impl StreamWaitOps for MockStreamWait {
            fn get_device(&mut self) -> Result<i32> {
                Ok(self.device)
            }
            fn set_device(&mut self, device_id: i32) -> Result<()> {
                self.device = device_id;
                Ok(())
            }
            fn event_create_ordering(&mut self) -> Result<*mut std::ffi::c_void> {
                let id = self.next_ev;
                self.next_ev += 1;
                self.live_events.insert(id);
                Ok(id as *mut std::ffi::c_void)
            }
            unsafe fn event_record(
                &mut self,
                event: *mut std::ffi::c_void,
                _stream: *mut std::ffi::c_void,
            ) -> Result<()> {
                assert!(self.live_events.contains(&(event as usize)));
                Ok(())
            }
            unsafe fn event_query(&mut self, event: *mut std::ffi::c_void) -> Result<bool> {
                assert!(self.live_events.contains(&(event as usize)));
                self.query_calls += 1;
                if let Some(delay) = self.sleep_on_query {
                    std::thread::sleep(delay);
                }
                if let Some(flag) = &self.set_stop_on_query {
                    flag.store(true, Ordering::Release);
                }
                if self.query_error {
                    bail!("simulated CUDA event query error");
                }
                Ok(self.query_calls > self.queries_before_ready)
            }
            unsafe fn event_destroy(&mut self, event: *mut std::ffi::c_void) -> Result<()> {
                let id = event as usize;
                assert!(self.live_events.remove(&id), "double destroy of event {id}");
                self.destroyed_events.push(id);
                Ok(())
            }
        }

        let fake_stream = 0x1000usize as *mut std::ffi::c_void;
        let stop = AtomicBool::new(false);

        // 1. Stream completes before deadline -> Ok(()), event destroyed, device restored.
        let mut ok_ops = MockStreamWait::new(2);
        ok_ops.device = 3;
        wait_stream_bounded_with(
            &mut ok_ops,
            1,
            fake_stream,
            Instant::now() + Duration::from_secs(1),
            &stop,
            "H2D upload",
        )?;
        assert!(ok_ops.live_events.is_empty(), "event must be destroyed on completion");
        assert_eq!(ok_ops.destroyed_events.len(), 1);
        assert_eq!(ok_ops.device, 3, "previous CUDA device must be restored");

        // 2. Stalled stream exceeds stage deadline -> returns Err promptly, destroys event
        //    (so caller routes failure through UploadComplete(Err) without unmapping in-flight work!).
        let mut stalled_ops = MockStreamWait::new(usize::MAX);
        let started = Instant::now();
        let err = wait_stream_bounded_with(
            &mut stalled_ops,
            0,
            fake_stream,
            Instant::now() + Duration::from_millis(15),
            &stop,
            "LFM3 compute staging",
        )
        .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(
            stalled_ops.live_events.is_empty(),
            "event must be destroyed even on timeout"
        );
        assert_eq!(stalled_ops.destroyed_events.len(), 1);

        // 3. Shutdown stop_flag set while stream is pending -> aborts immediately and destroys event.
        let stop_arc = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop_arc);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            stop_trigger.store(true, Ordering::Release);
        });
        let mut stopped_ops = MockStreamWait::new(usize::MAX);
        let started = Instant::now();
        let err = wait_stream_bounded_with(
            &mut stopped_ops,
            0,
            fake_stream,
            Instant::now() + Duration::from_secs(5),
            &stop_arc,
            "LFM3 H2D staging",
        )
        .unwrap_err();
        trigger.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(err.to_string().contains("shutdown"), "{err:#}");
        assert!(stopped_ops.live_events.is_empty());

        // 4. Query error returns Err and still destroys event.
        let mut err_ops = MockStreamWait::new(0);
        err_ops.query_error = true;
        let err = wait_stream_bounded_with(
            &mut err_ops,
            0,
            fake_stream,
            Instant::now() + Duration::from_secs(1),
            &AtomicBool::new(false),
            "LFM3 compute staging",
        )
        .unwrap_err();
        assert!(err.to_string().contains("cudaEventQuery"), "{err:#}");
        assert!(err_ops.live_events.is_empty());

        // 5. Ready-after-deadline (worker descheduled across deadline before/during query):
        //    even though event_query returns Ok(true), wait MUST fail with timeout and destroy event!
        let mut late_ready_ops = MockStreamWait::new(0);
        late_ready_ops.sleep_on_query = Some(Duration::from_millis(25));
        let err = wait_stream_bounded_with(
            &mut late_ready_ops,
            0,
            fake_stream,
            Instant::now() + Duration::from_millis(5),
            &AtomicBool::new(false),
            "LFM3 compute staging",
        )
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(late_ready_ops.live_events.is_empty());

        // 6. Ready-after-shutdown: stop_flag trips concurrently while event_query returns Ok(true)
        //    -> MUST fail with shutdown instead of accepting readiness!
        let late_stop = Arc::new(AtomicBool::new(false));
        let mut late_stop_ops = MockStreamWait::new(0);
        late_stop_ops.set_stop_on_query = Some(Arc::clone(&late_stop));
        let err = wait_stream_bounded_with(
            &mut late_stop_ops,
            0,
            fake_stream,
            Instant::now() + Duration::from_secs(1),
            &late_stop,
            "LFM3 compute staging",
        )
        .unwrap_err();
        assert!(err.to_string().contains("shutdown"), "{err:#}");
        assert!(late_stop_ops.live_events.is_empty());

        // 7. `publish_stage_outcome` rechecks deadline and stop_flag BEFORE emitting UploadComplete(Ok(())),
        //    publishing UploadComplete(Err) for an expired or shutting-down wake!
        {
            use crate::shared::elastic_vmm::{sidecar_wake_channel, SidecarWakeEvent};
            let (wake_tx, mut wake_rx) = sidecar_wake_channel();
            let stop_false = AtomicBool::new(false);
            let res_expired = publish_stage_outcome(
                &wake_tx,
                3,
                9,
                Ok(()),
                Instant::now() - Duration::from_millis(1),
                50,
                &stop_false,
            );
            assert!(res_expired.is_err());
            let evs = wake_rx.try_drain();
            assert_eq!(evs.len(), 1);
            assert!(matches!(
                &evs[0],
                SidecarWakeEvent::UploadComplete {
                    slot_id: 3,
                    generation: 9,
                    outcome: Err(_),
                }
            ));

            let stop_true = AtomicBool::new(true);
            let res_stopped = publish_stage_outcome(
                &wake_tx,
                3,
                10,
                Ok(()),
                Instant::now() + Duration::from_secs(5),
                5000,
                &stop_true,
            );
            assert!(res_stopped.is_err());
            let evs2 = wake_rx.try_drain();
            assert_eq!(evs2.len(), 1);
            assert!(matches!(
                &evs2[0],
                SidecarWakeEvent::UploadComplete {
                    slot_id: 3,
                    generation: 10,
                    outcome: Err(_),
                }
            ));
        }

        // 8. `drain_streams_bounded_with` drains multiple streams cleanly and times out promptly on stall.
        let fake_stream2 = 0x2000usize as *mut std::ffi::c_void;
        let mut drain_ok = MockStreamWait::new(1);
        drain_ok.device = 2;
        drain_streams_bounded_with(
            &mut drain_ok,
            0,
            &[fake_stream, fake_stream2],
            Duration::from_secs(1),
            "LFM3 elastic retirement drain",
        )?;
        assert!(drain_ok.live_events.is_empty());
        assert_eq!(drain_ok.destroyed_events.len(), 2);
        assert_eq!(drain_ok.device, 2);

        let mut drain_stalled = MockStreamWait::new(usize::MAX);
        let t_start = Instant::now();
        let err = drain_streams_bounded_with(
            &mut drain_stalled,
            0,
            &[fake_stream, fake_stream2],
            Duration::from_millis(15),
            "LFM3 elastic retirement drain",
        )
        .unwrap_err();
        assert!(t_start.elapsed() < Duration::from_secs(1));
        assert!(err.to_string().contains("timed out"), "{err:#}");
        assert!(drain_stalled.live_events.is_empty());
        assert_eq!(drain_stalled.destroyed_events.len(), 2);
        Ok(())
    }

    #[test]
    fn await_wake_grant_bounded_reports_failed_wake_if_grant_races_with_timeout_or_stop() -> Result<()> {
        use crate::shared::elastic_vmm::{sidecar_wake_channel, SidecarWakeEvent};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?;
        let (wake_tx, mut wake_rx) = sidecar_wake_channel();
        let stop_flag = AtomicBool::new(false);
        let stop_notify = tokio::sync::Notify::new();

        // Case 1: Grant already arrived in channel right as deadline hits 0 -> close() + try_recv()
        // MUST emit `UploadComplete(Err)` so coordinator rolls back generation 42 immediately!
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        reply_tx.send(Ok(42)).unwrap();
        let res = await_wake_grant_bounded(
            &rt,
            &wake_tx,
            7,
            reply_rx,
            Instant::now() - Duration::from_millis(1),
            50,
            &stop_flag,
            &stop_notify,
        );
        assert!(res.is_err());
        let events = wake_rx.try_drain();
        assert_eq!(events.len(), 1);
        match &events[0] {
            SidecarWakeEvent::UploadComplete {
                slot_id,
                generation,
                outcome: Err(msg),
            } => {
                assert_eq!((*slot_id, *generation), (7, 42));
                assert!(msg.contains("timed out"), "{msg}");
            }
            other => panic!("expected UploadComplete(Err) rollback, got {other:?}"),
        }

        // Case 2: Timeout while sender is still alive -> receiver is closed so subsequent
        // coordinator `reply.send(Ok(gen))` observes `Err(Ok(gen))` and rolls back!
        let (reply_tx2, reply_rx2) = tokio::sync::oneshot::channel();
        let res2 = await_wake_grant_bounded(
            &rt,
            &wake_tx,
            7,
            reply_rx2,
            Instant::now() + Duration::from_millis(10),
            10,
            &stop_flag,
            &stop_notify,
        );
        assert!(res2.is_err());
        assert!(
            reply_tx2.is_closed(),
            "receiver must be closed on timeout so coordinator sees cancellation"
        );
        assert!(reply_tx2.send(Ok(43)).is_err());

        // Case 3: Shutdown while awaiting grant -> returns promptly even with long deadline,
        // and emits UploadComplete(Err) if a grant raced before close.
        stop_flag.store(true, Ordering::Release);
        let (reply_tx3, reply_rx3) = tokio::sync::oneshot::channel();
        reply_tx3.send(Ok(44)).unwrap();
        let started = Instant::now();
        let res3 = await_wake_grant_bounded(
            &rt,
            &wake_tx,
            7,
            reply_rx3,
            Instant::now() + Duration::from_secs(30),
            30_000,
            &stop_flag,
            &stop_notify,
        );
        assert!(res3.is_err());
        assert!(started.elapsed() < Duration::from_secs(1));
        let events3 = wake_rx.try_drain();
        assert_eq!(events3.len(), 1);
        assert!(matches!(
            &events3[0],
            SidecarWakeEvent::UploadComplete {
                slot_id: 7,
                generation: 44,
                outcome: Err(_),
            }
        ));
        Ok(())
    }
}
