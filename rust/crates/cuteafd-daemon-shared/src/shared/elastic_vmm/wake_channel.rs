//! Busy + idle scheduler wake-up channel (`#1290` Track 5, RFC §1, `claude #4679 I3`).
//!
//! Replaces `GpuTurn` on 1-GPU hosts so a `Cold` sidecar request, an upload completion, or an
//! idle-evict timer tick can immediately wake the primary scheduler thread both:
//! - **while busy** (non-blocking [`SidecarWakeReceiver::try_drain`] between primary step
//!   submissions), AND
//! - **while idle** (awaitable [`SidecarWakeReceiver::recv`] inside `tokio::select!` alongside
//!   the primary request receive loop at `qwen/scheduler.rs:1333`, or synchronous
//!   [`SidecarWakeReceiver::recv_blocking_timeout`]).

use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot, Notify};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SidecarWakeError {
    #[error("sidecar {slot_id} is faulted ({reason}); returning fail-closed 503")]
    Faulted { slot_id: u32, reason: String },
    #[error("sidecar {slot_id} transient lend failure ({reason}); slot remains Cold and retryable")]
    TransientLendFailed { slot_id: u32, reason: String },
    #[error("sidecar {slot_id} stage wake timed out after {timeout_ms} ms")]
    StageTimeout { slot_id: u32, timeout_ms: u64 },
    #[error("insufficient elastic KV room to wake sidecar {slot_id}")]
    InsufficientRoom { slot_id: u32 },
    #[error("sidecar {slot_id} wake preempted by urgent primary KV pressure")]
    Preempted { slot_id: u32 },
    #[error("primary elastic VMM wake channel closed")]
    ChannelClosed,
}

/// Messages sent from sidecar HTTP/WS handlers, background H2D upload workers, and idle-evict
/// timers directly to the primary scheduler thread.
#[derive(Debug)]
pub enum SidecarWakeEvent {
    /// Request the primary scheduler to lend slabs and begin waking a `Cold` sidecar slot.
    WakeRequest {
        slot_id: u32,
        reply: oneshot::Sender<Result<u64, SidecarWakeError>>,
    },
    /// Notification from a background H2D upload + `reinit_persistent_state()` worker.
    /// The primary scheduler verifies `generation == slot.residency_generation` and drops stale
    /// completions from interrupted wakes or prior evictions.
    UploadComplete {
        slot_id: u32,
        generation: u64,
        outcome: Result<(), String>,
    },
    /// Periodic idle-evict timer tick so idle `Resident` sidecars return slabs to primary KV
    /// even while the primary scheduler is otherwise idle.
    IdleEvictTick { now: Instant },
    /// Deterministic shutdown request.
    Shutdown { reply: oneshot::Sender<()> },
}

/// Cloneable producer handle shared by sidecar handlers, upload workers, and idle timers.
#[derive(Clone, Debug)]
pub struct SidecarWakeSender {
    tx: mpsc::UnboundedSender<SidecarWakeEvent>,
    wakeup: Arc<Notify>,
}

impl SidecarWakeSender {
    pub fn request_wake(
        &self,
        slot_id: u32,
    ) -> Result<oneshot::Receiver<Result<u64, SidecarWakeError>>, SidecarWakeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(SidecarWakeEvent::WakeRequest {
                slot_id,
                reply: reply_tx,
            })
            .map_err(|_| SidecarWakeError::ChannelClosed)?;
        self.wakeup.notify_one();
        Ok(reply_rx)
    }

    pub fn notify_upload_complete(
        &self,
        slot_id: u32,
        generation: u64,
        outcome: Result<(), String>,
    ) -> Result<(), SidecarWakeError> {
        self.tx
            .send(SidecarWakeEvent::UploadComplete {
                slot_id,
                generation,
                outcome,
            })
            .map_err(|_| SidecarWakeError::ChannelClosed)?;
        self.wakeup.notify_one();
        Ok(())
    }

    pub fn notify_idle_evict_tick(&self, now: Instant) -> Result<(), SidecarWakeError> {
        self.tx
            .send(SidecarWakeEvent::IdleEvictTick { now })
            .map_err(|_| SidecarWakeError::ChannelClosed)?;
        self.wakeup.notify_one();
        Ok(())
    }

    pub fn request_shutdown(&self) -> Result<oneshot::Receiver<()>, SidecarWakeError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(SidecarWakeEvent::Shutdown { reply: reply_tx })
            .map_err(|_| SidecarWakeError::ChannelClosed)?;
        self.wakeup.notify_one();
        Ok(reply_rx)
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

/// Single-consumer receiver owned exclusively by the primary scheduler thread.
#[derive(Debug)]
pub struct SidecarWakeReceiver {
    rx: mpsc::UnboundedReceiver<SidecarWakeEvent>,
    wakeup: Arc<Notify>,
}

impl SidecarWakeReceiver {
    /// Non-blocking drain polled between primary step submissions while the scheduler is busy.
    pub fn try_drain(&mut self) -> Vec<SidecarWakeEvent> {
        let mut events = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            events.push(ev);
        }
        events
    }

    /// Await the next wake event inside `tokio::select!` while the primary scheduler is idle.
    pub async fn recv(&mut self) -> Option<SidecarWakeEvent> {
        self.rx.recv().await
    }

    /// Expose the wake-up `Notify` for integration with custom poll/select loops.
    pub fn wakeup_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.wakeup)
    }

    /// Blocking bounded wait helper for synchronous scheduler threads and CPU tests.
    pub fn recv_blocking_timeout(
        &mut self,
        runtime: &tokio::runtime::Handle,
        timeout: Duration,
    ) -> Option<SidecarWakeEvent> {
        runtime.block_on(async { tokio::time::timeout(timeout, self.rx.recv()).await.ok().flatten() })
    }
}

/// Create a paired `(SidecarWakeSender, SidecarWakeReceiver)` wake channel.
pub fn sidecar_wake_channel() -> (SidecarWakeSender, SidecarWakeReceiver) {
    let (tx, rx) = mpsc::unbounded_channel();
    let wakeup = Arc::new(Notify::new());
    (
        SidecarWakeSender {
            tx,
            wakeup: Arc::clone(&wakeup),
        },
        SidecarWakeReceiver { rx, wakeup },
    )
}
