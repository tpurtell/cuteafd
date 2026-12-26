//! Shared elastic VMM sidecar staging, pinned host weight mirror, bounded CUDA event
//! stream wait/drain, and wake/eviction lifecycle controller (`#1290` Track 5 PR 5c-audio).
//!
//! Used by `Qwen3-ASR-0.6B` and `Qwen3-TTS-0.6B` (and reusable by any future elastic
//! sidecar) without duplicating `LaunchGate` / bounded-timeout / rollback safety logic.

use super::wake_channel::{SidecarWakeError, SidecarWakeSender};
use crate::shared::memory::Tag;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::elastic::{
    GatePhase, LaunchGate, LaunchGateRejected, LaunchGuard, LaunchKind,
};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary, PinnedBytes};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Default H2D chunk size for elastic sidecar weight uploads (32 MiB per chunk, yielding
/// ~57.8 GB/s on SM120 while letting `LaunchGate` preempt between chunks).
pub const ELASTIC_H2D_CHUNK_BYTES: usize = 32 << 20;

/// Bounded stream retirement drain timeout on worker exit so a wedged stream never hangs
/// `deterministic_bounded_shutdown`.
pub const ELASTIC_RETIRE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Typed elastic sidecar residency error classifying fail-closed HTTP `503` + `Retry-After: 1`
/// and `/v1/realtime` `sidecar_busy` vs `response.cancelled` (`reason: "evicted"`) vs terminal faults.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ElasticStageError {
    /// Cold wake timed out or primary KV had insufficient room (`503 sidecar_busy` + `Retry-After: 1`).
    #[error("{0}")]
    BusyTimeout(String),
    /// Sidecar was evicted under urgent primary KV pressure (`503 evicted_for_primary_kv` / WS `evicted`).
    #[error("{0}")]
    Evicted(String),
    /// Sidecar slot or CUDA context is permanently faulted (`503 sidecar_unavailable` + `Retry-After: 1`).
    #[error("{0}")]
    Faulted(String),
    /// Sidecar worker is shutting down (`503 sidecar_unavailable` + `Retry-After: 1`).
    #[error("{0}")]
    ShuttingDown(String),
    /// Non-sticky staging/upload failure whose slabs were cleanly reclaimed (`503 sidecar_unavailable`).
    #[error("{0}")]
    StagingFailed(String),
}

impl ElasticStageError {
    /// Stable OpenAI / `/v1/realtime` wire error code.
    pub const fn wire_code(&self) -> &'static str {
        match self {
            Self::BusyTimeout(_) => "sidecar_busy",
            Self::Evicted(_) => "evicted_for_primary_kv",
            Self::Faulted(_) | Self::ShuttingDown(_) | Self::StagingFailed(_) => {
                "sidecar_unavailable"
            }
        }
    }

    /// True ONLY when this error represents a permanent slot fault rather than a retryable
    /// wake timeout, eviction, or normal shutdown.
    pub const fn is_terminal_fault(&self) -> bool {
        matches!(self, Self::Faulted(_))
    }
}

/// Pinned host mirror of one elastic sidecar's canonical packed weights (`Space::Pinned`,
/// tagged `sidecar/<id>/host-weights`). Loaded once on startup with 0 B GPU VRAM while `Cold`
/// and streamed into `sidecar_va` in 32 MiB chunks under generation-bound `LaunchGate(Waking)`.
pub struct PinnedHostWeightMirror {
    owner: &'static str,
    bytes: usize,
    pinned: PinnedBytes,
}

impl PinnedHostWeightMirror {
    /// Allocate a zero-initialized pinned host buffer tagged `owner` (e.g.
    /// `"sidecar/asr/host-weights"` or `"sidecar/tts/host-weights"`).
    pub fn alloc_zeroed(
        library: &NativeLibrary,
        bytes: usize,
        owner: &'static str,
    ) -> Result<Self> {
        ensure!(bytes > 0, "{owner}: mirror byte length must be positive");
        let mut pinned = library.pinned_bytes(bytes, Tag::weights(owner))?;
        pinned.bytes_mut().fill(0);
        Ok(Self {
            owner,
            bytes,
            pinned,
        })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.pinned.bytes_mut()[..self.bytes]
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.pinned.bytes()[..self.bytes]
    }

    /// Stream `self.bytes` into `dst_base` inside `sidecar_va` in `chunk_bytes` (default 32 MiB)
    /// chunks on `stream`, acquiring a fresh generation-bound `LaunchGate::try_enter(expected_gen, Waking)`
    /// guard around EVERY chunk and checking `stop_flag` and `deadline` before each chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_chunked_under_gate(
        &self,
        library: &NativeLibrary,
        device_id: i32,
        dst_base: CuteafdDeviceBuffer,
        stream: *mut c_void,
        gate: &Arc<LaunchGate>,
        expected_gen: u64,
        chunk_bytes: usize,
        deadline: Instant,
        stop_flag: &AtomicBool,
    ) -> Result<()> {
        let total = self.bytes;
        ensure!(
            dst_base.device_id == device_id
                && !dst_base.ptr.is_null()
                && dst_base.bytes >= total
                && chunk_bytes > 0,
            "{}: invalid elastic H2D upload target (dst_bytes={}, total={total}, chunk={chunk_bytes})",
            self.owner,
            dst_base.bytes
        );
        let src_host = self.pinned.buffer();
        ensure!(
            !src_host.ptr.is_null() && src_host.bytes >= total,
            "{}: pinned weight mirror smaller than expected ({} < {total})",
            self.owner,
            src_host.bytes
        );
        let mut offset = 0usize;
        while offset < total {
            if stop_flag.load(Ordering::Acquire) {
                bail!(
                    "{}: H2D chunk aborted by sidecar shutdown at offset {offset}/{total}",
                    self.owner
                );
            }
            if Instant::now() >= deadline {
                bail!(
                    "{}: H2D staging timed out before chunk at offset {offset}/{total}",
                    self.owner
                );
            }
            let len = (total - offset).min(chunk_bytes);
            // Register-first-then-check generation-bound guard per 32 MiB chunk (`claude #4679 B2`).
            let _guard = gate.try_enter(expected_gen, LaunchKind::Waking).map_err(|e| {
                anyhow::anyhow!("{}: H2D chunk preempted by LaunchGate: {e}", self.owner)
            })?;
            let src_chunk = CuteafdHostBuffer {
                ptr: (src_host.ptr as usize + offset) as *mut c_void,
                bytes: len,
                flags: src_host.flags,
            };
            let dst_chunk = CuteafdDeviceBuffer {
                ptr: (dst_base.ptr as usize + offset) as *mut c_void,
                bytes: len,
                ..dst_base
            };
            // SAFETY: `_guard` prevents `cuMemUnmap(sidecar_va)` while this async H2D copy
            // is enqueued, `self.pinned` outlives the fenced stream, and extents were verified.
            unsafe {
                library.copy_host_buffer_h2d_async(dst_chunk, src_chunk, len, stream)?;
            }
            offset += len;
        }
        Ok(())
    }
}

/// Abstract CUDA ordering-event operations for bounded stream wait/drain so CPU unit tests can
/// verify timeout, shutdown, and event-destruction invariants without a GPU.
pub trait StreamWaitOps {
    fn get_device(&mut self) -> Result<i32>;
    fn set_device(&mut self, device_id: i32) -> Result<()>;
    fn event_create_ordering(&mut self) -> Result<*mut c_void>;
    /// # Safety
    /// `event` and `stream` must be valid live CUDA handles on the active device.
    unsafe fn event_record(&mut self, event: *mut c_void, stream: *mut c_void) -> Result<()>;
    /// # Safety
    /// `event` must be a live CUDA event handle.
    unsafe fn event_query(&mut self, event: *mut c_void) -> Result<bool>;
    /// # Safety
    /// `event` must be a live CUDA event handle destroyed at most once.
    unsafe fn event_destroy(&mut self, event: *mut c_void) -> Result<()>;
}

impl StreamWaitOps for &NativeLibrary {
    fn get_device(&mut self) -> Result<i32> {
        self.cuda_get_device()
    }
    fn set_device(&mut self, device_id: i32) -> Result<()> {
        self.cuda_set_device(device_id)
    }
    fn event_create_ordering(&mut self) -> Result<*mut c_void> {
        self.cuda_event_create_ordering()
    }
    unsafe fn event_record(&mut self, event: *mut c_void, stream: *mut c_void) -> Result<()> {
        unsafe { self.cuda_event_record(event, stream) }
    }
    unsafe fn event_query(&mut self, event: *mut c_void) -> Result<bool> {
        unsafe { self.cuda_event_query(event) }
    }
    unsafe fn event_destroy(&mut self, event: *mut c_void) -> Result<()> {
        unsafe { self.cuda_event_destroy(event) }
    }
}

/// Deadline- and shutdown-aware CUDA stream wait using `cudaEventRecord` + non-blocking
/// `cudaEventQuery` polling (always destroying created events even on timeout/stop).
pub fn wait_stream_bounded_with<O: StreamWaitOps>(
    ops: &mut O,
    device_id: i32,
    stream: *mut c_void,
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

/// Convenience wrapper over [`wait_stream_bounded_with`] using a real [`NativeLibrary`].
pub fn wait_stream_bounded(
    library: &NativeLibrary,
    device_id: i32,
    stream: *mut c_void,
    deadline: Instant,
    stop_flag: &AtomicBool,
    stage: &str,
) -> Result<()> {
    let mut ops: &NativeLibrary = library;
    wait_stream_bounded_with(&mut ops, device_id, stream, deadline, stop_flag, stage)
}

/// Deadline-bounded multi-stream drain for clean elastic sidecar retirement.
pub fn drain_streams_bounded_with<O: StreamWaitOps>(
    ops: &mut O,
    device_id: i32,
    streams: &[*mut c_void],
    timeout: Duration,
    stage: &str,
) -> Result<()> {
    let active: Vec<*mut c_void> = streams.iter().copied().filter(|p| !p.is_null()).collect();
    if active.is_empty() {
        return Ok(());
    }
    let deadline = Instant::now() + timeout;
    let prev_dev = ops.get_device().ok();
    ops.set_device(device_id)
        .with_context(|| format!("cuda_set_device({device_id}) failed for {stage}"))?;

    let outcome = (|| -> Result<()> {
        let mut events: Vec<*mut c_void> = Vec::with_capacity(active.len());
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
            // SAFETY: each created event is destroyed exactly once.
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

/// Convenience wrapper over [`drain_streams_bounded_with`] using a real [`NativeLibrary`].
pub fn drain_streams_bounded(
    library: &NativeLibrary,
    device_id: i32,
    streams: &[*mut c_void],
    timeout: Duration,
    stage: &str,
) -> Result<()> {
    let mut ops: &NativeLibrary = library;
    drain_streams_bounded_with(&mut ops, device_id, streams, timeout, stage)
}

/// Wait for a coordinator wake grant reply up to `deadline` while watching `stop_flag`/`stop_notify`.
/// Closes `reply_rx` on timeout/shutdown and rolls back any racing grant via `UploadComplete(Err)`.
#[allow(clippy::too_many_arguments)]
pub fn await_wake_grant_bounded(
    wait_rt: &tokio::runtime::Runtime,
    wake_tx: &SidecarWakeSender,
    slot_id: u32,
    label: &str,
    mut reply_rx: tokio::sync::oneshot::Receiver<std::result::Result<u64, SidecarWakeError>>,
    deadline: Instant,
    stage_timeout_ms: u64,
    stop_flag: &AtomicBool,
    stop_notify: &tokio::sync::Notify,
) -> std::result::Result<u64, ElasticStageError> {
    enum GrantOutcome {
        Reply(
            std::result::Result<
                std::result::Result<u64, SidecarWakeError>,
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
                    "{label} elastic sidecar stage wake timed out after {stage_timeout_ms} ms before staging"
                )),
            );
        }
        return Err(ElasticStageError::BusyTimeout(format!(
            "{label} elastic sidecar stage wake timed out after {stage_timeout_ms} ms"
        )));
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
        GrantOutcome::Reply(Ok(Err(err))) => Err(match err {
            SidecarWakeError::InsufficientRoom { .. } | SidecarWakeError::StageTimeout { .. } => {
                ElasticStageError::BusyTimeout(format!("{label} elastic sidecar busy: {err}"))
            }
            SidecarWakeError::Preempted { .. } => {
                ElasticStageError::Evicted(format!("{label} elastic sidecar wake preempted: {err}"))
            }
            SidecarWakeError::Faulted { .. } => {
                ElasticStageError::Faulted(format!("{label} elastic sidecar faulted: {err}"))
            }
            SidecarWakeError::TransientLendFailed { .. } => ElasticStageError::StagingFailed(
                format!("{label} elastic sidecar lend failed transiently: {err}"),
            ),
            SidecarWakeError::ChannelClosed => {
                ElasticStageError::ShuttingDown(format!("{label} elastic wake channel closed"))
            }
        }),
        GrantOutcome::Reply(Err(_)) => Err(ElasticStageError::ShuttingDown(format!(
            "{label} elastic sidecar wake reply dropped"
        ))),
        GrantOutcome::TimedOut => {
            reply_rx.close();
            if let Ok(Ok(gen)) = reply_rx.try_recv() {
                let _ = wake_tx.notify_upload_complete(
                    slot_id,
                    gen,
                    Err(format!(
                        "{label} elastic sidecar stage wake timed out after {stage_timeout_ms} ms before staging"
                    )),
                );
            }
            Err(ElasticStageError::BusyTimeout(format!(
                "{label} elastic sidecar stage wake timed out after {stage_timeout_ms} ms"
            )))
        }
        GrantOutcome::Stopped => {
            reply_rx.close();
            if let Ok(Ok(gen)) = reply_rx.try_recv() {
                let _ = wake_tx.notify_upload_complete(
                    slot_id,
                    gen,
                    Err(format!(
                        "{label} elastic sidecar shutting down before staging"
                    )),
                );
            }
            Err(ElasticStageError::ShuttingDown(format!(
                "{label} elastic sidecar shutting down"
            )))
        }
    }
}

/// Publish staging outcome to coordinator, rechecking shutdown and deadline before `Ok(())`.
#[allow(clippy::too_many_arguments)]
pub fn publish_stage_outcome(
    wake_tx: &SidecarWakeSender,
    slot_id: u32,
    label: &str,
    gen: u64,
    stage_res: Result<()>,
    deadline: Instant,
    stage_timeout_ms: u64,
    stop_flag: &AtomicBool,
) -> std::result::Result<(), ElasticStageError> {
    enum Checked {
        Ok,
        Stopped(String),
        TimedOut(String),
        Failed(String),
    }
    let checked = match stage_res {
        Ok(()) if stop_flag.load(Ordering::Acquire) => Checked::Stopped(format!(
            "{label} elastic staging aborted by sidecar shutdown before publish"
        )),
        Ok(()) if Instant::now() >= deadline => Checked::TimedOut(format!(
            "{label} elastic staging timed out after {stage_timeout_ms} ms before publish"
        )),
        Ok(()) => Checked::Ok,
        Err(err) => {
            let msg = format!("{err:#}");
            if stop_flag.load(Ordering::Acquire) {
                Checked::Stopped(msg)
            } else if msg.contains("timed out") {
                Checked::TimedOut(msg)
            } else {
                Checked::Failed(msg)
            }
        }
    };
    match checked {
        Checked::Ok => {
            wake_tx
                .notify_upload_complete(slot_id, gen, Ok(()))
                .map_err(|e| {
                    ElasticStageError::ShuttingDown(format!(
                        "{label} upload completion notify failed: {e}"
                    ))
                })?;
            Ok(())
        }
        Checked::Stopped(msg) => {
            let _ = wake_tx.notify_upload_complete(slot_id, gen, Err(msg.clone()));
            Err(ElasticStageError::ShuttingDown(msg))
        }
        Checked::TimedOut(msg) => {
            let _ = wake_tx.notify_upload_complete(slot_id, gen, Err(msg.clone()));
            Err(ElasticStageError::BusyTimeout(msg))
        }
        Checked::Failed(msg) => {
            let _ = wake_tx.notify_upload_complete(slot_id, gen, Err(msg.clone()));
            if msg.contains("LaunchGate") || msg.contains("preempted") {
                Err(ElasticStageError::Evicted(format!(
                    "{label} elastic sidecar wake preempted: {msg}"
                )))
            } else {
                Err(ElasticStageError::StagingFailed(format!(
                    "{label} elastic sidecar wake staging failed: {msg}"
                )))
            }
        }
    }
}

/// RAII active-request guard keeping `active_requests` and `activity_seq` synchronized with
/// the primary coordinator across normal completion, early errors, and panics.
pub struct ActiveRequestGuard {
    active_requests: Arc<AtomicUsize>,
    activity_seq: Arc<AtomicU64>,
}

impl ActiveRequestGuard {
    pub fn enter(active_requests: &Arc<AtomicUsize>, activity_seq: &Arc<AtomicU64>) -> Self {
        active_requests.fetch_add(1, Ordering::SeqCst);
        activity_seq.fetch_add(1, Ordering::Release);
        Self {
            active_requests: Arc::clone(active_requests),
            activity_seq: Arc::clone(activity_seq),
        }
    }

    /// Enter an active sidecar request serialized under the slot's `admission_lock` so the
    /// coordinator's idle-victim recheck + `LaunchGate::close_and_drain` can never race with
    /// request admission and cancel an equal-priority voice request.
    pub fn enter_locked(
        active_requests: &Arc<AtomicUsize>,
        activity_seq: &Arc<AtomicU64>,
        admission_lock: &Arc<Mutex<()>>,
    ) -> Self {
        let _admit = admission_lock.lock().unwrap_or_else(|e| e.into_inner());
        active_requests.fetch_add(1, Ordering::SeqCst);
        activity_seq.fetch_add(1, Ordering::Release);
        drop(_admit);
        Self {
            active_requests: Arc::clone(active_requests),
            activity_seq: Arc::clone(activity_seq),
        }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.active_requests.fetch_sub(1, Ordering::SeqCst);
        self.activity_seq.fetch_add(1, Ordering::Release);
    }
}

/// Reusable single-thread elastic VMM residency controller for voice sidecars (`ASR` / `TTS`).
pub struct ElasticVoiceWakeController {
    slot_id: u32,
    label: &'static str,
    launch_gate: Arc<LaunchGate>,
    wake_tx: SidecarWakeSender,
    stage_timeout_ms: u64,
    active_requests: Arc<AtomicUsize>,
    activity_seq: Arc<AtomicU64>,
    admission_lock: Arc<Mutex<()>>,
    stop_flag: Arc<AtomicBool>,
    stop_notify: Arc<tokio::sync::Notify>,
    staged_generation: Cell<Option<u64>>,
    wait_rt: tokio::runtime::Runtime,
}

impl ElasticVoiceWakeController {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slot_id: u32,
        label: &'static str,
        launch_gate: Arc<LaunchGate>,
        wake_tx: SidecarWakeSender,
        stage_timeout_ms: u64,
        active_requests: Arc<AtomicUsize>,
        activity_seq: Arc<AtomicU64>,
        admission_lock: Arc<Mutex<()>>,
        stop_flag: Arc<AtomicBool>,
        stop_notify: Arc<tokio::sync::Notify>,
    ) -> Result<Self> {
        let wait_rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .with_context(|| format!("creating {label} elastic wake wait runtime"))?;
        Ok(Self {
            slot_id,
            label,
            launch_gate,
            wake_tx,
            stage_timeout_ms,
            active_requests,
            activity_seq,
            admission_lock,
            stop_flag,
            stop_notify,
            staged_generation: Cell::new(None),
            wait_rt,
        })
    }

    pub fn launch_gate(&self) -> &Arc<LaunchGate> {
        &self.launch_gate
    }

    pub fn stop_flag(&self) -> &Arc<AtomicBool> {
        &self.stop_flag
    }

    pub fn begin_request(&self) -> ActiveRequestGuard {
        ActiveRequestGuard::enter_locked(
            &self.active_requests,
            &self.activity_seq,
            &self.admission_lock,
        )
    }

    /// Ensure this sidecar slot is `Resident` within `stage_timeout_ms`, running `stage_fn`
    /// (chunked H2D weight upload + persistent state reinit + bounded stream wait) whenever
    /// waking from `Cold` or a prior eviction. Returns the pinned `residency_generation: u64`.
    pub fn ensure_resident_with<F>(&self, stage_fn: F) -> std::result::Result<u64, ElasticStageError>
    where
        F: FnOnce(u64, Instant) -> Result<()>,
    {
        if self.stop_flag.load(Ordering::Acquire) {
            return Err(ElasticStageError::ShuttingDown(format!(
                "{} elastic sidecar shutting down",
                self.label
            )));
        }
        let cur_phase = self.launch_gate.phase();
        let cur_gen = self.launch_gate.generation();
        if cur_phase == GatePhase::Resident && self.staged_generation.get() == Some(cur_gen) {
            self.activity_seq.fetch_add(1, Ordering::Release);
            return Ok(cur_gen);
        }
        if cur_phase == GatePhase::Faulted {
            return Err(ElasticStageError::Faulted(format!(
                "{} elastic sidecar is permanently faulted",
                self.label
            )));
        }

        let deadline = Instant::now() + Duration::from_millis(self.stage_timeout_ms);
        let reply_rx = self.wake_tx.request_wake(self.slot_id).map_err(|e| {
            ElasticStageError::ShuttingDown(format!(
                "{} elastic wake request failed: {e}",
                self.label
            ))
        })?;
        let gen = await_wake_grant_bounded(
            &self.wait_rt,
            &self.wake_tx,
            self.slot_id,
            self.label,
            reply_rx,
            deadline,
            self.stage_timeout_ms,
            &self.stop_flag,
            &self.stop_notify,
        )?;

        if self.launch_gate.phase() == GatePhase::Resident
            && self.launch_gate.generation() == gen
            && self.staged_generation.get() == Some(gen)
        {
            self.activity_seq.fetch_add(1, Ordering::Release);
            return Ok(gen);
        }

        if self.staged_generation.get() != Some(gen) {
            let stage_res = stage_fn(gen, deadline);
            publish_stage_outcome(
                &self.wake_tx,
                self.slot_id,
                self.label,
                gen,
                stage_res,
                deadline,
                self.stage_timeout_ms,
                &self.stop_flag,
            )?;
            // Record staged generation immediately upon successful UploadComplete(Ok)
            // publication BEFORE waiting for promotion: if the promotion wait times out
            // and the coordinator promotes `gen` later (or while a retry is waiting), the
            // retry reuses this staged generation instead of attempting a `Waking`-only
            // upload against a `Resident` gate. Fast-path inference still requires
            // observing `LaunchGate::phase() == GatePhase::Resident && generation() == gen`.
            self.staged_generation.set(Some(gen));
        }

        loop {
            let phase = self.launch_gate.phase();
            let live_gen = self.launch_gate.generation();
            if phase == GatePhase::Resident && live_gen == gen {
                self.activity_seq.fetch_add(1, Ordering::Release);
                return Ok(gen);
            }
            if phase == GatePhase::Faulted {
                return Err(ElasticStageError::Faulted(format!(
                    "{} elastic sidecar faulted during wake promotion",
                    self.label
                )));
            }
            if live_gen > gen {
                return Err(ElasticStageError::Evicted(format!(
                    "{} elastic sidecar wake preempted by urgent primary KV pressure",
                    self.label
                )));
            }
            if self.stop_flag.load(Ordering::Acquire) {
                return Err(ElasticStageError::ShuttingDown(format!(
                    "{} elastic sidecar shutting down during wake promotion",
                    self.label
                )));
            }
            if Instant::now() >= deadline {
                return Err(ElasticStageError::BusyTimeout(format!(
                    "{} elastic sidecar promotion timed out after {} ms",
                    self.label, self.stage_timeout_ms
                )));
            }
            std::thread::sleep(Duration::from_micros(250));
        }
    }

    /// Acquire a generation-pinned `LaunchGate` inference guard for `expected_gen`.
    pub fn enter_inference(
        &self,
        expected_gen: u64,
    ) -> std::result::Result<LaunchGuard, ElasticStageError> {
        self.launch_gate
            .try_enter(expected_gen, LaunchKind::Inference)
            .map_err(|err| match err {
                LaunchGateRejected::StateMismatch {
                    phase: GatePhase::Faulted,
                    ..
                } => ElasticStageError::Faulted(format!(
                    "{} elastic sidecar is permanently faulted",
                    self.label
                )),
                other => ElasticStageError::Evicted(format!(
                    "{} elastic sidecar evicted for primary KV ({other})",
                    self.label
                )),
            })
    }
}
