//! RFC #425 R2 §3 one-shot startup control-plane handshake for RemoteArena.
//!
//! Multiplexes cleanly on the Spark worker's existing control `TcpListener` using a 4-byte
//! binary magic prefix (`b"RACT"`) followed by explicit 4-byte big-endian length-prefixed JSON
//! frames (`1..=1 MiB`) authenticated by the worker's active `worker_session_id`.
//!
//! Protocol flows:
//! - **`remote-arena/kv`**:
//!   `RemoteArenaStart(Kv)` -> `RemoteArenaReady(kv_qps, rkey)` -> two-phase `Commit` / `Abort`.
//! - **`remote-arena/engram` (`SparkNestPush`)**:
//!   `RemoteArenaStart(Engram, SparkNestPush)` adopts the already host-pushed `ThpHostArena`,
//!   registers `REMOTE_READ`-only `ENGRAM_SERVING` directly (zero fill MR), connects
//!   `engram_decode` + `engram_prefill` QP sets -> `RemoteArenaReady` -> `Commit` / `Abort`.
//! - **`remote-arena/engram` (`CoordinatorRdmaWrite`)**:
//!   1. `RemoteArenaStart(Engram, CoordinatorRdmaWrite)` allocates strict 2 MiB THP + registers
//!      `ENGRAM_FILL` (`LOCAL_WRITE | REMOTE_WRITE`), connects `engram_fill` QP set ->
//!      `RemoteArenaReady` -> `Commit` / `Abort`.
//!   2. Coordinator executes `fill_spark_engram` (`release_barrier` on every rank) and destroys
//!      its fill QP sets.
//!   3. `EngramFillComplete` destroys Spark's responder `engram_fill` QP set, deregisters
//!      `ENGRAM_FILL`, re-registers `REMOTE_READ`-only `ENGRAM_SERVING` with a fresh
//!      `serving_rkey`, connects `engram_decode` + `engram_prefill` QP sets ->
//!      `EngramServingReady` -> two-phase `CommitServing` / `Abort`.

use crate::fabric::{self, RdmaSelection};
use crate::remote_arena::engine::{
    EngineConfig, NativeRemoteArenaBackend, RemoteArenaBackend, RemoteArenaEngine,
};
use crate::remote_arena::error::RemoteArenaError;
use crate::remote_arena::g0::protocol::{WireArenaCaps, WireQpDesc};
use crate::remote_arena::lifecycle::{
    ArenaRegistrar, CommittedRemoteArena, NativeArenaContext, NativeArenaRegistrar,
    StagedRemoteArena,
};
use cuteafd_core::remote_arena::{
    decide_two_phase, RemoteArenaDecision, RemoteArenaGrant, RemoteArenaOwner,
    RemoteArenaPhase1Outcome, RemoteArenaPhase1Report, RemoteArenaRefusal,
    REMOTE_ARENA_DEFAULT_QPS, REMOTE_ARENA_DEFAULT_WINDOW,
};
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaCaps, CuteafdRemoteArenaQp, RemoteArenaAccess, RemoteArenaRole,
};
use cuteafd_ffi::thp_arena::{LinuxThpSystem, ThpHostArena, ThpSystem};
use cuteafd_ffi::NativeLibrary;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// 4-byte ASCII magic header distinguishing RemoteArena control streams from legacy JSON-line
/// Spark worker control streams (which always begin with `b'{'`).
pub const REMOTE_ARENA_CONTROL_MAGIC: [u8; 4] = *b"RACT";
/// Wire protocol version for the RemoteArena startup control handshake.
///
/// v2 adds `RemoteArenaRelease`, monotonic `mr_generation` fields on `RemoteArenaReady` /
/// `EngramServingReady`, and the typed `OwnerInProgress` response variant.
/// v3 adds required `discard_prepopulated: bool` on `RemoteArenaRelease` so same-build peers
/// fail closed up front on stale v1/v2 control frames with zero compat shims.
pub const REMOTE_ARENA_CONTROL_VERSION: u32 = 3;
/// Hard upper bound on any single length-prefixed JSON control frame (1 MiB).
pub const MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES: usize = 1024 * 1024;
/// Default per-RPC I/O timeout for startup control handshakes (covers 2 MiB THP fault-in on large arenas).
pub const DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT: Duration = Duration::from_secs(60);
/// Default time-based deadline for retrying `RemoteArenaRelease` when a Spark owner slot is still
/// `InProgress` (matches the responder's Phase-2 Commit/Abort control timeout).
pub const RELEASE_IN_PROGRESS_DEADLINE: Duration = DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT;
/// Bounded wall-clock deadline for post-commit error-path `RemoteArenaRelease` rollbacks so a
/// failed partial commit or post-commit assembly error releases healthy Spark ranks without
/// stalling teardown for the full control timeout.
pub const POST_COMMIT_RELEASE_DEADLINE: Duration = Duration::from_secs(5);
const RELEASE_IN_PROGRESS_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Typed errors for the RemoteArena startup control-plane handshake.
#[derive(Debug, Error)]
pub enum RemoteArenaControlError {
    #[error("control socket I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("control socket timed out during {operation}: {source}")]
    SocketTimeout {
        operation: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("control frame JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid control magic header")]
    InvalidMagic,
    #[error("control frame length {bytes} outside 1..={MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES}")]
    InvalidFrameLength { bytes: usize },
    #[error("control protocol version mismatch: expected {expected}, got {actual}")]
    VersionMismatch { expected: u32, actual: u32 },
    #[error("worker_session_id mismatch: expected {expected}, got {actual}")]
    SessionMismatch { expected: u64, actual: u64 },
    #[error("rank mismatch: expected {expected}, got {actual}")]
    RankMismatch { expected: usize, actual: usize },
    #[error("unexpected control response: {0}")]
    UnexpectedResponse(String),
    #[error("two-phase {owner:?} allocation aborted across cluster: {detail}")]
    TwoPhaseAborted {
        owner: RemoteArenaOwner,
        detail: String,
    },
    #[error("Engram serving transition failed: {0}")]
    ServingTransitionFailed(String),
    #[error("RemoteArena backend error: {0}")]
    Backend(#[from] RemoteArenaError),
    #[error("invalid control argument: {0}")]
    InvalidArgument(String),
}

impl RemoteArenaControlError {
    /// Only call for I/O on a blocking, timeout-configured control stream. Linux
    /// SO_RCVTIMEO/SO_SNDTIMEO expiration appears as EAGAIN (WouldBlock); other
    /// platforms may return TimedOut. Do not retry a partially transferred frame.
    fn blocking_socket_io(operation: &'static str, source: std::io::Error) -> Self {
        if matches!(source.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
            Self::SocketTimeout { operation, source }
        } else {
            Self::Io(source)
        }
    }

    fn is_timeout(&self) -> bool {
        matches!(self, Self::SocketTimeout { .. })
            || matches!(self, Self::Io(err) if err.kind() == ErrorKind::TimedOut)
    }
}

/// How the Spark Engram arena is populated during startup (RFC #425 R2 §4b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngramArenaMode {
    /// SparkNest host-pushed `PublishedRemoteEngramArena`: Spark adopts the pre-populated
    /// `ThpHostArena` and registers `REMOTE_READ`-only `ENGRAM_SERVING` directly (zero fill MR).
    SparkNestPush,
    /// Non-push snapshot: Spark allocates fresh 2 MiB THP + temporary `ENGRAM_FILL` MR,
    /// coordinator runs `fill_spark_engram`, then `EngramFillComplete` swaps to `ENGRAM_SERVING`.
    CoordinatorRdmaWrite,
}

/// Initiator QP descriptors sent from coordinator to one Spark rank in `RemoteArenaStart`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestedQpSets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_fill: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_decode: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_prefill: Option<Vec<WireQpDesc>>,
}

/// Responder QP descriptors returned from one Spark rank in `RemoteArenaReady`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadyQpSets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_fill: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_decode: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_prefill: Option<Vec<WireQpDesc>>,
}

/// Wire requests sent by the coordinator on a `b"RACT"` framed control stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RemoteArenaControlRequest {
    /// Phase 1: allocate (or adopt pre-pushed) 2 MiB THP arena, register MR, and connect QP sets.
    RemoteArenaStart {
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        owner: RemoteArenaOwner,
        arena_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        engram_mode: Option<EngramArenaMode>,
        initiator_caps: WireArenaCaps,
        qp_sets: RequestedQpSets,
    },
    /// Phase 2 commit: promote staged arena and connected QP sets into serving lifetime.
    Commit {
        worker_session_id: u64,
        owner: RemoteArenaOwner,
    },
    /// Phase 2 abort: immediately destroy staged QP sets, deregister MR, and unmap THP arena.
    Abort {
        worker_session_id: u64,
        owner: RemoteArenaOwner,
        reason: String,
    },
    /// Post-fill transition (`CoordinatorRdmaWrite` Engram only): destroy responder fill QP set,
    /// deregister `ENGRAM_FILL`, re-register `REMOTE_READ`-only `ENGRAM_SERVING`, and connect
    /// `engram_decode` + `engram_prefill` responder QP sets.
    EngramFillComplete {
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        initiator_caps: WireArenaCaps,
        engram_decode: Vec<WireQpDesc>,
        engram_prefill: Vec<WireQpDesc>,
    },
    /// Phase 2 commit for `EngramFillComplete` once every rank's `engram_decode` + `engram_prefill`
    /// initiator QPs are connected.
    CommitServing { worker_session_id: u64 },
    /// Post-commit release: tears down a previously committed `kv` or `engram` owner slot on a
    /// Spark rank (destroying responder QPs, deregistering the MR, retiring registration ledger
    /// accounting, and unmapping the THP arena — or restoring it to `prepopulated_engram` when it
    /// was adopted from a SparkNest push and `discard_prepopulated == false`).
    ///
    /// When `discard_prepopulated == true`:
    /// - Refused fail-closed with a typed error when `owner == RemoteArenaOwner::Kv`.
    /// - For `owner == RemoteArenaOwner::Engram`: unmaps BOTH `OwnerSlot::Committed(Engram)`
    ///   (even when `from_prepopulated == true`) AND any uncommitted `prepopulated_engram` arena
    ///   retained while `OwnerSlot::Empty`, leaving `guard.kv` and routed-expert owners untouched.
    RemoteArenaRelease {
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        owner: RemoteArenaOwner,
        reason: String,
        discard_prepopulated: bool,
    },
}

/// Wire responses returned by a Spark worker on a `b"RACT"` framed control stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RemoteArenaControlResponse {
    RemoteArenaReady {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
        arena_bytes: u64,
        registration_bytes: u64,
        rkey: u32,
        #[serde(default)]
        mr_generation: u64,
        rdma_device: String,
        rdma_port: u32,
        gid_index: u32,
        mtu: u32,
        caps: WireArenaCaps,
        negotiated_depth: u32,
        qp_sets: ReadyQpSets,
    },
    Refused {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
        reason: RemoteArenaRefusal,
    },
    Committed {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
    },
    Aborted {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
    },
    EngramServingReady {
        worker_session_id: u64,
        rank: usize,
        serving_rkey: u32,
        #[serde(default)]
        mr_generation: u64,
        registration_bytes: u64,
        rdma_device: String,
        rdma_port: u32,
        gid_index: u32,
        mtu: u32,
        caps: WireArenaCaps,
        negotiated_depth: u32,
        engram_decode: Vec<WireQpDesc>,
        engram_prefill: Vec<WireQpDesc>,
    },
    ServingCommitted {
        worker_session_id: u64,
        rank: usize,
    },
    RemoteArenaReleaseAck {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
        was_committed: bool,
    },
    /// Typed retryable refusal returned when `RemoteArenaRelease` arrives while another handshake
    /// on `owner` is still tearing down (`OwnerSlot::InProgress`).
    OwnerInProgress {
        worker_session_id: u64,
        rank: usize,
        owner: RemoteArenaOwner,
    },
    Error {
        message: String,
    },
}

/// Configures TCP nodelay and symmetric read/write timeouts on a control stream.
pub fn configure_control_stream(
    stream: &TcpStream,
    timeout: Duration,
) -> Result<(), RemoteArenaControlError> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(())
}

/// Peeks the first bytes of a newly accepted Spark worker control stream without consuming them.
///
/// Returns `Ok(true)` iff the stream begins with [`REMOTE_ARENA_CONTROL_MAGIC`] (`b"RACT"`).
/// Legacy newline-delimited JSON control streams begin with `b'{'`, which returns `Ok(false)` on
/// the very first byte without waiting for 4 bytes.
pub fn peek_is_remote_arena_control(stream: &TcpStream) -> std::io::Result<bool> {
    let mut buf = [0u8; 4];
    let prev_timeout = stream.read_timeout().ok().flatten();
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let deadline = Instant::now() + Duration::from_secs(5);
    let result = loop {
        match stream.peek(&mut buf) {
            Ok(0) => break Ok(false),
            Ok(_n) if buf[0] != REMOTE_ARENA_CONTROL_MAGIC[0] => break Ok(false),
            Ok(n) if n < REMOTE_ARENA_CONTROL_MAGIC.len() => {
                if &buf[..n] != &REMOTE_ARENA_CONTROL_MAGIC[..n] {
                    break Ok(false);
                }
                if Instant::now() >= deadline {
                    break Ok(false);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(_) => break Ok(buf == REMOTE_ARENA_CONTROL_MAGIC),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => break Err(err),
        }
    };
    let _ = stream.set_read_timeout(prev_timeout);
    result
}

/// Writes one 4-byte big-endian length-prefixed JSON control frame (`1..=1 MiB`)
/// on a blocking, timeout-configured control stream.
pub fn write_len_frame<T: Serialize>(
    stream: &mut TcpStream,
    msg: &T,
) -> Result<(), RemoteArenaControlError> {
    let payload = serde_json::to_vec(msg)?;
    if payload.is_empty() || payload.len() > MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES {
        return Err(RemoteArenaControlError::InvalidFrameLength {
            bytes: payload.len(),
        });
    }
    let len_be = (payload.len() as u32).to_be_bytes();
    stream.write_all(&len_be).map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("write frame length", err)
    })?;
    stream.write_all(&payload).map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("write frame payload", err)
    })?;
    stream.flush().map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("flush frame", err)
    })?;
    Ok(())
}

/// Reads one 4-byte big-endian length-prefixed JSON control frame (`1..=1 MiB`)
/// on a blocking, timeout-configured control stream.
pub fn read_len_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
) -> Result<T, RemoteArenaControlError> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("read frame length", err)
    })?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES {
        return Err(RemoteArenaControlError::InvalidFrameLength { bytes: len });
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("read frame payload", err)
    })?;
    Ok(serde_json::from_slice(&payload)?)
}

fn remaining_until(deadline: Instant) -> Result<Duration, RemoteArenaControlError> {
    match deadline.checked_duration_since(Instant::now()) {
        Some(rem) if !rem.is_zero() => Ok(rem),
        _ => Err(RemoteArenaControlError::Io(std::io::Error::new(
            ErrorKind::TimedOut,
            "RemoteArena control cleanup deadline expired",
        ))),
    }
}

fn socket_timeout_until(deadline: Instant) -> Result<Duration, RemoteArenaControlError> {
    // Clamp strictly positive sub-microsecond remainders to 1 us so `setsockopt` can never round
    // down to a zero `timeval` (which Linux treats as an infinite socket timeout).
    Ok(remaining_until(deadline)?.max(Duration::from_micros(1)))
}

fn write_all_until(
    stream: &mut TcpStream,
    mut buf: &[u8],
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    while !buf.is_empty() {
        let rem = socket_timeout_until(deadline)?;
        stream.set_write_timeout(Some(rem))?;
        match stream.write(buf) {
            Ok(0) => {
                return Err(RemoteArenaControlError::Io(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole control frame before EOF",
                )));
            }
            Ok(n) => buf = &buf[n..],
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(RemoteArenaControlError::blocking_socket_io(
                    "write before cleanup deadline",
                    err,
                ));
            }
        }
    }
    stream.flush().map_err(|err| {
        RemoteArenaControlError::blocking_socket_io("flush before cleanup deadline", err)
    })?;
    Ok(())
}

fn read_exact_until(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    while !buf.is_empty() {
        let rem = socket_timeout_until(deadline)?;
        stream.set_read_timeout(Some(rem))?;
        match stream.read(buf) {
            Ok(0) => {
                return Err(RemoteArenaControlError::Io(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF reading control frame",
                )));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(RemoteArenaControlError::blocking_socket_io(
                    "read before cleanup deadline",
                    err,
                ));
            }
        }
    }
    Ok(())
}

fn write_len_frame_until<T: Serialize>(
    stream: &mut TcpStream,
    msg: &T,
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    let payload = serde_json::to_vec(msg)?;
    if payload.is_empty() || payload.len() > MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES {
        return Err(RemoteArenaControlError::InvalidFrameLength {
            bytes: payload.len(),
        });
    }
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    write_all_until(stream, &frame, deadline)
}

fn read_len_frame_until<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
    deadline: Instant,
) -> Result<T, RemoteArenaControlError> {
    #[cfg(test)]
    let read_started = Instant::now();
    let result = (|| {
        let mut len_buf = [0u8; 4];
        read_exact_until(stream, &mut len_buf, deadline)?;
        let len = u32::from_be_bytes(len_buf) as usize;
        if len == 0 || len > MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES {
            return Err(RemoteArenaControlError::InvalidFrameLength { bytes: len });
        }
        let mut payload = vec![0u8; len];
        read_exact_until(stream, &mut payload, deadline)?;
        Ok(serde_json::from_slice(&payload)?)
    })();
    #[cfg(test)]
    tests::record_deadline_read(stream, deadline, read_started, &result);
    result
}

fn negotiate_read_depth(
    local_caps: CuteafdRemoteArenaCaps,
    peer_caps: WireArenaCaps,
) -> u32 {
    local_caps
        .max_qp_rd_atom
        .min(peer_caps.max_qp_init_rd_atom)
        .max(1)
}

fn negotiated_mtu(local_caps: CuteafdRemoteArenaCaps, peer_caps: WireArenaCaps) -> u32 {
    if local_caps.active_mtu == 0 {
        peer_caps.active_mtu
    } else if peer_caps.active_mtu == 0 {
        local_caps.active_mtu
    } else {
        local_caps.active_mtu.min(peer_caps.active_mtu)
    }
}

/// Active RDMA endpoint metadata + registrar exposed by a [`RemoteArenaResponderDriver`].
pub struct ResponderEndpoint<R: ArenaRegistrar> {
    pub registrar: Arc<R>,
    pub rdma_device: String,
    pub rdma_port: u32,
    pub gid_index: u32,
    pub caps: CuteafdRemoteArenaCaps,
}

/// Spark-side verbs & THP driver abstraction (real `NativeLibrary` or deterministic mock fabric).
pub trait RemoteArenaResponderDriver: Send + Sync {
    type Registrar: ArenaRegistrar + 'static;
    type QpSet: Send + 'static;

    fn thp_system(&self) -> &dyn ThpSystem;

    fn open_for_stream(
        &self,
        stream: &TcpStream,
    ) -> Result<ResponderEndpoint<Self::Registrar>, RemoteArenaError>;

    fn create_and_connect_responder_set(
        &self,
        endpoint: &ResponderEndpoint<Self::Registrar>,
        label: &'static str,
        initiator_qps: &[WireQpDesc],
        negotiated_depth: u32,
    ) -> Result<(Self::QpSet, Vec<WireQpDesc>), RemoteArenaError>;
}

/// RAII owner of a native responder QP set handle (destroyed strictly before `NativeArenaContext`).
pub struct NativeResponderQpSet {
    set: *mut c_void,
    qps: Vec<CuteafdRemoteArenaQp>,
    // Field order guarantees `Drop::drop` destroys `self.set` before `ctx` drops.
    ctx: Arc<NativeArenaContext>,
}

// SAFETY: exclusively owned by `SparkRemoteArenaHost` under mutex and destroyed before `ctx`.
unsafe impl Send for NativeResponderQpSet {}

impl NativeResponderQpSet {
    fn create_and_connect(
        ctx: Arc<NativeArenaContext>,
        initiator_qps: &[WireQpDesc],
        negotiated_depth: u32,
    ) -> Result<(Self, Vec<WireQpDesc>), RemoteArenaError> {
        let qps = u32::try_from(initiator_qps.len()).map_err(|_| {
            RemoteArenaError::InvalidArgument(format!("invalid QP count {}", initiator_qps.len()))
        })?;
        // SAFETY: `ctx` stays pinned in `Self` until after `remote_arena_destroy_set`.
        let (set, descriptors) = unsafe {
            ctx.library()
                .remote_arena_create_set(ctx.raw(), RemoteArenaRole::Responder, qps, 0)
                .map_err(|e| RemoteArenaError::Backend(format!("responder create_set failed: {e:#}")))?
        };
        let handle = Self {
            set,
            qps: descriptors,
            ctx,
        };
        for (idx, peer) in initiator_qps.iter().enumerate() {
            let native_peer: CuteafdRemoteArenaQp = (*peer).into();
            // SAFETY: `handle.set` is live and exclusively owned.
            unsafe {
                handle
                    .ctx
                    .library()
                    .remote_arena_connect(handle.set, idx as u32, &native_peer, negotiated_depth)
                    .map_err(|e| {
                        RemoteArenaError::Backend(format!("responder connect qp {idx} failed: {e:#}"))
                    })?;
            }
        }
        let wire_qps = handle.qps.iter().copied().map(WireQpDesc::from).collect();
        Ok((handle, wire_qps))
    }
}

impl Drop for NativeResponderQpSet {
    fn drop(&mut self) {
        if !self.set.is_null() {
            // SAFETY: exclusively owned; destroyed before `self.ctx` drops.
            if let Err(err) = unsafe { self.ctx.library().remote_arena_destroy_set(self.set) } {
                tracing::error!(%err, "failed to destroy NativeResponderQpSet on drop");
            }
            self.set = std::ptr::null_mut();
        }
    }
}

/// Production Spark responder driver backed by `libcuteafd_native` and Linux 2 MiB THP.
pub struct NativeRemoteArenaResponderDriver {
    library: Arc<NativeLibrary>,
    ctx: Mutex<Option<Arc<NativeArenaContext>>>,
}

impl NativeRemoteArenaResponderDriver {
    pub fn new(library: Arc<NativeLibrary>) -> Self {
        Self {
            library,
            ctx: Mutex::new(None),
        }
    }

    fn resolve_selection(stream: &TcpStream) -> Result<RdmaSelection, RemoteArenaError> {
        let report = fabric::discover()
            .map_err(|e| RemoteArenaError::Backend(format!("RDMA fabric discovery failed: {e:#}")))?;
        fabric::select_rdma_for_stream(&report.ports, stream).map_err(|e| {
            RemoteArenaError::Backend(format!(
                "RDMA route selection for RemoteArena responder stream failed: {e:#}"
            ))
        })
    }

    fn get_or_open_context(&self, stream: &TcpStream) -> Result<Arc<NativeArenaContext>, RemoteArenaError> {
        let mut guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let selection = Self::resolve_selection(stream)?;
        let opened = NativeArenaContext::open(Arc::clone(&self.library), selection)?;
        *guard = Some(Arc::clone(&opened));
        Ok(opened)
    }
}

impl RemoteArenaResponderDriver for NativeRemoteArenaResponderDriver {
    type Registrar = NativeArenaRegistrar;
    type QpSet = NativeResponderQpSet;

    fn thp_system(&self) -> &dyn ThpSystem {
        &LinuxThpSystem
    }

    fn open_for_stream(
        &self,
        stream: &TcpStream,
    ) -> Result<ResponderEndpoint<Self::Registrar>, RemoteArenaError> {
        let ctx = self.get_or_open_context(stream)?;
        let sel = ctx.selection().clone();
        let caps = ctx.caps();
        let registrar = Arc::new(NativeArenaRegistrar::from_context(ctx));
        Ok(ResponderEndpoint {
            registrar,
            rdma_device: sel.device,
            rdma_port: sel.port,
            gid_index: sel.gid_index,
            caps,
        })
    }

    fn create_and_connect_responder_set(
        &self,
        endpoint: &ResponderEndpoint<Self::Registrar>,
        _label: &'static str,
        initiator_qps: &[WireQpDesc],
        negotiated_depth: u32,
    ) -> Result<(Self::QpSet, Vec<WireQpDesc>), RemoteArenaError> {
        let ctx = endpoint
            .registrar
            .context()
            .cloned()
            .ok_or_else(|| RemoteArenaError::Backend("responder registrar missing context".into()))?;
        NativeResponderQpSet::create_and_connect(ctx, initiator_qps, negotiated_depth)
    }
}

struct CommittedKvSlot<D: RemoteArenaResponderDriver> {
    // Field drop order: QP sets MUST drop BEFORE `_arena` deregisters its MR!
    _kv_qps: D::QpSet,
    _arena: CommittedRemoteArena<D::Registrar>,
}

enum CommittedEngramQps<Q> {
    Fill {
        _fill: Q,
    },
    Serving {
        _decode: Q,
        _prefill: Q,
    },
}

struct CommittedEngramSlot<D: RemoteArenaResponderDriver> {
    // Field drop order: QP sets MUST drop BEFORE `arena` deregisters its MR!
    qps: Option<CommittedEngramQps<D::QpSet>>,
    arena: CommittedRemoteArena<D::Registrar>,
    /// True when the backing `ThpHostArena` came from SparkNest `prepopulated_engram` and should
    /// be returned untouched on post-commit `RemoteArenaRelease` instead of unmapped.
    from_prepopulated: bool,
}

enum OwnerSlot<T> {
    Empty,
    InProgress,
    Committed(T),
}

struct HostState<D: RemoteArenaResponderDriver> {
    prepopulated_engram: Option<ThpHostArena>,
    kv: OwnerSlot<CommittedKvSlot<D>>,
    engram: OwnerSlot<CommittedEngramSlot<D>>,
}

/// RAII reservation clearing `OwnerSlot::InProgress` back to `OwnerSlot::Empty` on any early
/// return, error, abort, or unwind unless explicitly disarmed upon commit.
struct OwnerReservationGuard<'a, D: RemoteArenaResponderDriver> {
    host: &'a SparkRemoteArenaHost<D>,
    owner: RemoteArenaOwner,
    armed: bool,
}

impl<'a, D: RemoteArenaResponderDriver> OwnerReservationGuard<'a, D> {
    fn new(host: &'a SparkRemoteArenaHost<D>, owner: RemoteArenaOwner) -> Self {
        Self {
            host,
            owner,
            armed: true,
        }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl<D: RemoteArenaResponderDriver> Drop for OwnerReservationGuard<'_, D> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.host.state.lock().unwrap_or_else(|e| e.into_inner());
        match self.owner {
            RemoteArenaOwner::Kv => {
                if matches!(guard.kv, OwnerSlot::InProgress) {
                    guard.kv = OwnerSlot::Empty;
                }
            }
            RemoteArenaOwner::Engram => {
                if matches!(guard.engram, OwnerSlot::InProgress) {
                    guard.engram = OwnerSlot::Empty;
                }
            }
        }
    }
}

/// Live Spark worker RemoteArena host retaining committed KV & Engram arenas and responder QP sets
/// for the lifetime of the worker process.
pub struct SparkRemoteArenaHost<D: RemoteArenaResponderDriver> {
    rank: usize,
    worker_session_id: u64,
    driver: Arc<D>,
    state: Mutex<HostState<D>>,
    next_mr_generation: AtomicU64,
    timeout: Duration,
}

impl<D: RemoteArenaResponderDriver> SparkRemoteArenaHost<D> {
    pub fn new(
        rank: usize,
        worker_session_id: u64,
        driver: Arc<D>,
        prepopulated_engram: Option<ThpHostArena>,
    ) -> Self {
        Self {
            rank,
            worker_session_id,
            driver,
            state: Mutex::new(HostState {
                prepopulated_engram,
                kv: OwnerSlot::Empty,
                engram: OwnerSlot::Empty,
            }),
            next_mr_generation: AtomicU64::new(0),
            timeout: DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn worker_session_id(&self) -> u64 {
        self.worker_session_id
    }

    pub fn has_committed_kv(&self) -> bool {
        matches!(
            self.state.lock().unwrap_or_else(|e| e.into_inner()).kv,
            OwnerSlot::Committed(_)
        )
    }

    pub fn has_committed_engram(&self) -> bool {
        matches!(
            self.state.lock().unwrap_or_else(|e| e.into_inner()).engram,
            OwnerSlot::Committed(_)
        )
    }

    pub fn has_prepopulated_engram(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prepopulated_engram
            .is_some()
    }

    pub fn committed_engram_rkey(&self) -> Option<u32> {
        match &self.state.lock().unwrap_or_else(|e| e.into_inner()).engram {
            OwnerSlot::Committed(slot) => slot.arena.mr().map(|mr| mr.rkey),
            OwnerSlot::Empty | OwnerSlot::InProgress => None,
        }
    }

    fn next_mr_generation(&self) -> u64 {
        self.next_mr_generation.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn abort_staged_arena(
        &self,
        staged_arena: StagedRemoteArena<D::Registrar>,
        restore_prepopulated_engram: bool,
    ) -> Result<(), RemoteArenaError> {
        if restore_prepopulated_engram {
            let maybe_thp = staged_arena.abort_returning_arena()?;
            if let Some(thp) = maybe_thp {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.prepopulated_engram = Some(thp);
            }
            Ok(())
        } else {
            staged_arena.abort()
        }
    }

    /// Serves one authenticated `b"RACT"` control connection from the coordinator.
    pub fn serve_stream(&self, mut stream: TcpStream) -> Result<(), RemoteArenaControlError> {
        configure_control_stream(&stream, self.timeout)?;
        let mut magic = [0u8; 4];
        stream.read_exact(&mut magic).map_err(|err| {
            RemoteArenaControlError::blocking_socket_io("read magic", err)
        })?;
        if magic != REMOTE_ARENA_CONTROL_MAGIC {
            return Err(RemoteArenaControlError::InvalidMagic);
        }

        let req: RemoteArenaControlRequest = read_len_frame(&mut stream)?;
        match req {
            RemoteArenaControlRequest::RemoteArenaStart {
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                arena_bytes,
                engram_mode,
                initiator_caps,
                qp_sets,
            } => self.handle_start(
                &mut stream,
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                arena_bytes,
                engram_mode,
                initiator_caps,
                qp_sets,
            ),
            RemoteArenaControlRequest::EngramFillComplete {
                protocol_version,
                worker_session_id,
                expected_rank,
                initiator_caps,
                engram_decode,
                engram_prefill,
            } => self.handle_engram_fill_complete(
                &mut stream,
                protocol_version,
                worker_session_id,
                expected_rank,
                initiator_caps,
                engram_decode,
                engram_prefill,
            ),
            RemoteArenaControlRequest::RemoteArenaRelease {
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                reason,
                discard_prepopulated,
            } => self.handle_release(
                &mut stream,
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                reason,
                discard_prepopulated,
            ),
            other => {
                let _ = write_len_frame(
                    &mut stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("unexpected initial control request: {other:?}"),
                    },
                );
                Err(RemoteArenaControlError::UnexpectedResponse(format!(
                    "{other:?}"
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_start(
        &self,
        stream: &mut TcpStream,
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        owner: RemoteArenaOwner,
        arena_bytes: u64,
        engram_mode: Option<EngramArenaMode>,
        initiator_caps: WireArenaCaps,
        qp_sets: RequestedQpSets,
    ) -> Result<(), RemoteArenaControlError> {
        if protocol_version != REMOTE_ARENA_CONTROL_VERSION {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "protocol version mismatch: expected {REMOTE_ARENA_CONTROL_VERSION}, got {protocol_version}"
                    ),
                },
            );
            return Err(RemoteArenaControlError::VersionMismatch {
                expected: REMOTE_ARENA_CONTROL_VERSION,
                actual: protocol_version,
            });
        }
        if worker_session_id != self.worker_session_id {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "worker_session_id mismatch: expected {}, got {worker_session_id}",
                        self.worker_session_id
                    ),
                },
            );
            return Err(RemoteArenaControlError::SessionMismatch {
                expected: self.worker_session_id,
                actual: worker_session_id,
            });
        }
        if expected_rank != self.rank {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!("rank mismatch: expected {}, got {expected_rank}", self.rank),
                },
            );
            return Err(RemoteArenaControlError::RankMismatch {
                expected: self.rank,
                actual: expected_rank,
            });
        }

        let Ok(arena_len) = usize::try_from(arena_bytes) else {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Refused {
                    worker_session_id: self.worker_session_id,
                    rank: self.rank,
                    owner,
                    reason: RemoteArenaRefusal::InvalidSize { bytes: usize::MAX },
                },
            );
            return Ok(());
        };

        // Atomically reserve the owner slot (`Empty -> InProgress`) BEFORE allocating or taking
        // `prepopulated_engram`, so two concurrent `RemoteArenaStart` requests for the same owner
        // can never race past the duplicate-owner check. `reservation_guard` resets `InProgress`
        // back to `Empty` on any early return, error, abort, or unwind unless disarmed at commit.
        let reservation_guard = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let slot_state = match owner {
                RemoteArenaOwner::Kv => match &guard.kv {
                    OwnerSlot::Empty => {
                        guard.kv = OwnerSlot::InProgress;
                        Ok(())
                    }
                    OwnerSlot::InProgress => Err(format!(
                        "owner {owner:?} handshake already in progress on rank {}",
                        self.rank
                    )),
                    OwnerSlot::Committed(_) => Err(format!(
                        "owner {owner:?} already committed on rank {}",
                        self.rank
                    )),
                },
                RemoteArenaOwner::Engram => match &guard.engram {
                    OwnerSlot::Empty => {
                        guard.engram = OwnerSlot::InProgress;
                        Ok(())
                    }
                    OwnerSlot::InProgress => Err(format!(
                        "owner {owner:?} handshake already in progress on rank {}",
                        self.rank
                    )),
                    OwnerSlot::Committed(_) => Err(format!(
                        "owner {owner:?} already committed on rank {}",
                        self.rank
                    )),
                },
            };
            if let Err(detail) = slot_state {
                drop(guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Refused {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        reason: RemoteArenaRefusal::RegistrationFailed { detail },
                    },
                );
                return Ok(());
            }
            OwnerReservationGuard::new(self, owner)
        };

        let endpoint = match self.driver.open_for_stream(stream) {
            Ok(ep) => ep,
            Err(err) => {
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Refused {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        reason: RemoteArenaRefusal::RegistrationFailed {
                            detail: err.to_string(),
                        },
                    },
                );
                return Ok(());
            }
        };

        let depth = negotiate_read_depth(endpoint.caps, initiator_caps);
        let mtu = negotiated_mtu(endpoint.caps, initiator_caps);
        let is_sparknest_push =
            matches!((owner, engram_mode), (RemoteArenaOwner::Engram, Some(EngramArenaMode::SparkNestPush)));

        // Stage the THP arena + MR according to owner & Engram population mode.
        let staged_arena = match (owner, engram_mode) {
            (RemoteArenaOwner::Kv, None) => StagedRemoteArena::allocate_with_system(
                RemoteArenaOwner::Kv,
                arena_len,
                self.driver.thp_system(),
                Arc::clone(&endpoint.registrar),
            ),
            (RemoteArenaOwner::Engram, Some(EngramArenaMode::SparkNestPush)) => {
                let maybe_pushed = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .prepopulated_engram
                    .take();
                match maybe_pushed {
                    None => Err(RemoteArenaRefusal::RegistrationFailed {
                        detail: format!(
                            "rank {} has no SparkNest-pushed PublishedRemoteEngramArena",
                            self.rank
                        ),
                    }),
                    Some(thp) if thp.len() != arena_len => {
                        let actual = thp.len();
                        self.state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .prepopulated_engram = Some(thp);
                        Err(RemoteArenaRefusal::RegistrationFailed {
                            detail: format!(
                                "rank {} prepopulated Engram arena is {actual} B, expected {arena_len} B",
                                self.rank
                            ),
                        })
                    }
                    Some(thp) => match StagedRemoteArena::from_prepopulated_thp(
                        RemoteArenaOwner::Engram,
                        thp,
                        RemoteArenaAccess::ENGRAM_SERVING,
                        Arc::clone(&endpoint.registrar),
                    ) {
                        Ok(staged) => Ok(staged),
                        Err((refusal, thp)) => {
                            // Preserve the SparkNest-pushed arena so a subsequent retry succeeds.
                            self.state
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .prepopulated_engram = Some(thp);
                            Err(refusal)
                        }
                    },
                }
            }
            (RemoteArenaOwner::Engram, Some(EngramArenaMode::CoordinatorRdmaWrite)) => {
                StagedRemoteArena::allocate_with_system(
                    RemoteArenaOwner::Engram,
                    arena_len,
                    self.driver.thp_system(),
                    Arc::clone(&endpoint.registrar),
                )
            }
            (RemoteArenaOwner::Kv, Some(_)) | (RemoteArenaOwner::Engram, None) => {
                Err(RemoteArenaRefusal::RegistrationFailed {
                    detail: format!(
                        "invalid engram_mode {engram_mode:?} for owner {owner:?}"
                    ),
                })
            }
        };

        let staged_arena = match staged_arena {
            Ok(s) => s,
            Err(reason) => {
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Refused {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        reason,
                    },
                );
                return Ok(());
            }
        };

        // Create & connect the requested responder QP set(s). On any error, drop QPs first then
        // abort `staged_arena` cleanly (restoring `prepopulated_engram` in `SparkNestPush` mode).
        enum StagedQps<Q> {
            Kv(Q),
            EngramFill(Q),
            EngramServing { decode: Q, prefill: Q },
        }

        let qp_build: Result<(StagedQps<D::QpSet>, ReadyQpSets), RemoteArenaError> = (|| {
            match (owner, engram_mode) {
                (RemoteArenaOwner::Kv, None) => {
                    let req_qps = qp_sets.kv.as_deref().filter(|q| !q.is_empty()).ok_or_else(
                        || RemoteArenaError::InvalidArgument("missing kv QP descriptors".into()),
                    )?;
                    let (set, wire) = self.driver.create_and_connect_responder_set(
                        &endpoint,
                        "kv",
                        req_qps,
                        depth,
                    )?;
                    Ok((
                        StagedQps::Kv(set),
                        ReadyQpSets {
                            kv: Some(wire),
                            ..Default::default()
                        },
                    ))
                }
                (RemoteArenaOwner::Engram, Some(EngramArenaMode::SparkNestPush)) => {
                    let req_dec = qp_sets
                        .engram_decode
                        .as_deref()
                        .filter(|q| !q.is_empty())
                        .ok_or_else(|| {
                            RemoteArenaError::InvalidArgument(
                                "missing engram_decode QP descriptors".into(),
                            )
                        })?;
                    let req_pre = qp_sets
                        .engram_prefill
                        .as_deref()
                        .filter(|q| !q.is_empty())
                        .ok_or_else(|| {
                            RemoteArenaError::InvalidArgument(
                                "missing engram_prefill QP descriptors".into(),
                            )
                        })?;
                    let (dec_set, dec_wire) = self.driver.create_and_connect_responder_set(
                        &endpoint,
                        "engram-decode",
                        req_dec,
                        depth,
                    )?;
                    let (pre_set, pre_wire) = self.driver.create_and_connect_responder_set(
                        &endpoint,
                        "engram-prefill",
                        req_pre,
                        depth,
                    )?;
                    Ok((
                        StagedQps::EngramServing {
                            decode: dec_set,
                            prefill: pre_set,
                        },
                        ReadyQpSets {
                            engram_decode: Some(dec_wire),
                            engram_prefill: Some(pre_wire),
                            ..Default::default()
                        },
                    ))
                }
                (RemoteArenaOwner::Engram, Some(EngramArenaMode::CoordinatorRdmaWrite)) => {
                    let req_fill = qp_sets
                        .engram_fill
                        .as_deref()
                        .filter(|q| !q.is_empty())
                        .ok_or_else(|| {
                            RemoteArenaError::InvalidArgument(
                                "missing engram_fill QP descriptors".into(),
                            )
                        })?;
                    let (fill_set, fill_wire) = self.driver.create_and_connect_responder_set(
                        &endpoint,
                        "engram-fill",
                        req_fill,
                        depth,
                    )?;
                    Ok((
                        StagedQps::EngramFill(fill_set),
                        ReadyQpSets {
                            engram_fill: Some(fill_wire),
                            ..Default::default()
                        },
                    ))
                }
                _ => Err(RemoteArenaError::InvalidArgument(
                    "invalid owner/engram_mode combination".into(),
                )),
            }
        })();

        let (staged_qps, ready_qps) = match qp_build {
            Ok(v) => v,
            Err(err) => {
                let _ = self.abort_staged_arena(staged_arena, is_sparknest_push);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Refused {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        reason: RemoteArenaRefusal::RegistrationFailed {
                            detail: err.to_string(),
                        },
                    },
                );
                return Ok(());
            }
        };

        let mr = staged_arena.mr();
        let mr_generation = self.next_mr_generation();
        let ready = RemoteArenaControlResponse::RemoteArenaReady {
            worker_session_id: self.worker_session_id,
            rank: self.rank,
            owner,
            arena_bytes: staged_arena.bytes() as u64,
            registration_bytes: staged_arena.registration_bytes(),
            rkey: mr.rkey,
            mr_generation,
            rdma_device: endpoint.rdma_device,
            rdma_port: endpoint.rdma_port,
            gid_index: endpoint.gid_index,
            mtu,
            caps: endpoint.caps.into(),
            negotiated_depth: depth,
            qp_sets: ready_qps,
        };
        if let Err(err) = write_len_frame(stream, &ready) {
            // Destroy staged QPs FIRST, then abort arena cleanly (restoring pushed THP if applicable).
            drop(staged_qps);
            let _ = self.abort_staged_arena(staged_arena, is_sparknest_push);
            drop(reservation_guard);
            return Err(err);
        }

        // Wait for Phase 2 decision (`Commit` or `Abort`). Any I/O error or unexpected message
        // aborts cleanly with zero leaks (and preserves `prepopulated_engram` in SparkNestPush).
        let decision: RemoteArenaControlRequest = match read_len_frame(stream) {
            Ok(msg) => msg,
            Err(err) => {
                drop(staged_qps);
                let _ = self.abort_staged_arena(staged_arena, is_sparknest_push);
                drop(reservation_guard);
                return Err(err);
            }
        };

        match decision {
            RemoteArenaControlRequest::Commit {
                worker_session_id: commit_sid,
                owner: commit_owner,
            } if commit_sid == self.worker_session_id && commit_owner == owner => {
                let committed = staged_arena.commit();
                {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    match staged_qps {
                        StagedQps::Kv(kv_qps) => {
                            debug_assert!(matches!(guard.kv, OwnerSlot::InProgress));
                            guard.kv = OwnerSlot::Committed(CommittedKvSlot {
                                _kv_qps: kv_qps,
                                _arena: committed,
                            });
                        }
                        StagedQps::EngramFill(fill_qps) => {
                            debug_assert!(matches!(guard.engram, OwnerSlot::InProgress));
                            guard.engram = OwnerSlot::Committed(CommittedEngramSlot {
                                qps: Some(CommittedEngramQps::Fill { _fill: fill_qps }),
                                arena: committed,
                                from_prepopulated: false,
                            });
                        }
                        StagedQps::EngramServing { decode, prefill } => {
                            debug_assert!(matches!(guard.engram, OwnerSlot::InProgress));
                            guard.engram = OwnerSlot::Committed(CommittedEngramSlot {
                                qps: Some(CommittedEngramQps::Serving {
                                    _decode: decode,
                                    _prefill: prefill,
                                }),
                                arena: committed,
                                from_prepopulated: is_sparknest_push,
                            });
                        }
                    }
                    reservation_guard.disarm();
                }
                write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Committed {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                    },
                )?;
                Ok(())
            }
            RemoteArenaControlRequest::Abort {
                worker_session_id: abort_sid,
                owner: abort_owner,
                reason,
            } if abort_sid == self.worker_session_id && abort_owner == owner => {
                tracing::info!(
                    rank = self.rank,
                    ?owner,
                    is_sparknest_push,
                    %reason,
                    "aborting staged RemoteArena per coordinator Phase 2 Abort"
                );
                drop(staged_qps);
                let abort_res = self.abort_staged_arena(staged_arena, is_sparknest_push);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Aborted {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                    },
                );
                abort_res?;
                Ok(())
            }
            other => {
                drop(staged_qps);
                let _ = self.abort_staged_arena(staged_arena, is_sparknest_push);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("invalid Phase 2 request for {owner:?}: {other:?}"),
                    },
                );
                Err(RemoteArenaControlError::UnexpectedResponse(format!(
                    "{other:?}"
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_engram_fill_complete(
        &self,
        stream: &mut TcpStream,
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        initiator_caps: WireArenaCaps,
        engram_decode: Vec<WireQpDesc>,
        engram_prefill: Vec<WireQpDesc>,
    ) -> Result<(), RemoteArenaControlError> {
        if protocol_version != REMOTE_ARENA_CONTROL_VERSION {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "protocol version mismatch: expected {REMOTE_ARENA_CONTROL_VERSION}, got {protocol_version}"
                    ),
                },
            );
            return Err(RemoteArenaControlError::VersionMismatch {
                expected: REMOTE_ARENA_CONTROL_VERSION,
                actual: protocol_version,
            });
        }
        if worker_session_id != self.worker_session_id {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "worker_session_id mismatch: expected {}, got {worker_session_id}",
                        self.worker_session_id
                    ),
                },
            );
            return Err(RemoteArenaControlError::SessionMismatch {
                expected: self.worker_session_id,
                actual: worker_session_id,
            });
        }
        if expected_rank != self.rank {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!("rank mismatch: expected {}, got {expected_rank}", self.rank),
                },
            );
            return Err(RemoteArenaControlError::RankMismatch {
                expected: self.rank,
                actual: expected_rank,
            });
        }
        if engram_decode.is_empty() || engram_prefill.is_empty() {
            let msg = "EngramFillComplete requires non-empty engram_decode and engram_prefill QPs";
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: msg.into(),
                },
            );
            return Err(RemoteArenaControlError::InvalidArgument(msg.into()));
        }

        let endpoint = match self.driver.open_for_stream(stream) {
            Ok(ep) => ep,
            Err(err) => {
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: err.to_string(),
                    },
                );
                return Err(err.into());
            }
        };
        let depth = negotiate_read_depth(endpoint.caps, initiator_caps);
        let mtu = negotiated_mtu(endpoint.caps, initiator_caps);

        // Inspect `guard.engram` BEFORE taking or mutating it: ONLY a slot currently committed in
        // `CommittedEngramQps::Fill` may transition to Serving. A stray/duplicate request against
        // a `SparkNestPush` or already-serving slot returns `Error` immediately without touching
        // or dropping the live serving slot!
        let (mut slot, reservation_guard) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let is_fill = matches!(
                &guard.engram,
                OwnerSlot::Committed(slot)
                    if matches!(slot.qps, Some(CommittedEngramQps::Fill { .. }))
            );
            if !is_fill {
                let msg = match &guard.engram {
                    OwnerSlot::Empty => format!(
                        "rank {} received EngramFillComplete with no committed Engram arena",
                        self.rank
                    ),
                    OwnerSlot::InProgress => format!(
                        "rank {} received EngramFillComplete while an Engram handshake is already in progress",
                        self.rank
                    ),
                    OwnerSlot::Committed(_) => format!(
                        "rank {} received EngramFillComplete for an Engram arena already in Serving state",
                        self.rank
                    ),
                };
                drop(guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: msg.clone(),
                    },
                );
                return Err(RemoteArenaControlError::ServingTransitionFailed(msg));
            }
            let OwnerSlot::Committed(slot) =
                std::mem::replace(&mut guard.engram, OwnerSlot::InProgress)
            else {
                unreachable!("validated Committed(Fill) above");
            };
            (slot, OwnerReservationGuard::new(self, RemoteArenaOwner::Engram))
        };

        // Step 1: destroy responder fill QP set before touching the MR.
        slot.qps.take();

        // Step 2: deregister ENGRAM_FILL and re-register REMOTE_READ-only ENGRAM_SERVING.
        let serving_mr = match slot.arena.transition_engram_to_serving() {
            Ok(mr) => mr,
            Err(err) => {
                drop(slot);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("transition_engram_to_serving failed: {err}"),
                    },
                );
                return Err(err.into());
            }
        };
        let mr_generation = self.next_mr_generation();

        // Step 3: create & connect `engram_decode` and `engram_prefill` responder QP sets.
        let dec_res = self.driver.create_and_connect_responder_set(
            &endpoint,
            "engram-decode",
            &engram_decode,
            depth,
        );
        let (dec_set, dec_wire) = match dec_res {
            Ok(v) => v,
            Err(err) => {
                drop(slot);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("engram_decode responder setup failed: {err}"),
                    },
                );
                return Err(err.into());
            }
        };
        let pre_res = self.driver.create_and_connect_responder_set(
            &endpoint,
            "engram-prefill",
            &engram_prefill,
            depth,
        );
        let (pre_set, pre_wire) = match pre_res {
            Ok(v) => v,
            Err(err) => {
                drop(dec_set);
                drop(slot);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("engram_prefill responder setup failed: {err}"),
                    },
                );
                return Err(err.into());
            }
        };

        let ready = RemoteArenaControlResponse::EngramServingReady {
            worker_session_id: self.worker_session_id,
            rank: self.rank,
            serving_rkey: serving_mr.rkey,
            mr_generation,
            registration_bytes: slot.arena.registration_bytes(),
            rdma_device: endpoint.rdma_device,
            rdma_port: endpoint.rdma_port,
            gid_index: endpoint.gid_index,
            mtu,
            caps: endpoint.caps.into(),
            negotiated_depth: depth,
            engram_decode: dec_wire,
            engram_prefill: pre_wire,
        };
        if let Err(err) = write_len_frame(stream, &ready) {
            drop(pre_set);
            drop(dec_set);
            drop(slot);
            drop(reservation_guard);
            return Err(err);
        }

        let decision: RemoteArenaControlRequest = match read_len_frame(stream) {
            Ok(msg) => msg,
            Err(err) => {
                drop(pre_set);
                drop(dec_set);
                drop(slot);
                drop(reservation_guard);
                return Err(err);
            }
        };

        match decision {
            RemoteArenaControlRequest::CommitServing {
                worker_session_id: commit_sid,
            } if commit_sid == self.worker_session_id => {
                slot.qps = Some(CommittedEngramQps::Serving {
                    _decode: dec_set,
                    _prefill: pre_set,
                });
                {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    debug_assert!(matches!(guard.engram, OwnerSlot::InProgress));
                    guard.engram = OwnerSlot::Committed(slot);
                    reservation_guard.disarm();
                }
                write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::ServingCommitted {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                    },
                )?;
                Ok(())
            }
            RemoteArenaControlRequest::Abort {
                worker_session_id: abort_sid,
                owner: RemoteArenaOwner::Engram,
                reason,
            } if abort_sid == self.worker_session_id => {
                tracing::info!(
                    rank = self.rank,
                    %reason,
                    "aborting Engram serving transition per coordinator Abort"
                );
                drop(pre_set);
                drop(dec_set);
                let rel_res = slot.arena.release();
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Aborted {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner: RemoteArenaOwner::Engram,
                    },
                );
                rel_res?;
                Ok(())
            }
            other => {
                drop(pre_set);
                drop(dec_set);
                drop(slot);
                drop(reservation_guard);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("invalid Engram serving decision: {other:?}"),
                    },
                );
                Err(RemoteArenaControlError::UnexpectedResponse(format!(
                    "{other:?}"
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_release(
        &self,
        stream: &mut TcpStream,
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        owner: RemoteArenaOwner,
        reason: String,
        discard_prepopulated: bool,
    ) -> Result<(), RemoteArenaControlError> {
        if protocol_version != REMOTE_ARENA_CONTROL_VERSION {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "protocol version mismatch: expected {REMOTE_ARENA_CONTROL_VERSION}, got {protocol_version}"
                    ),
                },
            );
            return Err(RemoteArenaControlError::VersionMismatch {
                expected: REMOTE_ARENA_CONTROL_VERSION,
                actual: protocol_version,
            });
        }
        if worker_session_id != self.worker_session_id {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!(
                        "worker_session_id mismatch: expected {}, got {worker_session_id}",
                        self.worker_session_id
                    ),
                },
            );
            return Err(RemoteArenaControlError::SessionMismatch {
                expected: self.worker_session_id,
                actual: worker_session_id,
            });
        }
        if expected_rank != self.rank {
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: format!("rank mismatch: expected {}, got {expected_rank}", self.rank),
                },
            );
            return Err(RemoteArenaControlError::RankMismatch {
                expected: self.rank,
                actual: expected_rank,
            });
        }
        if discard_prepopulated && owner == RemoteArenaOwner::Kv {
            let detail = format!(
                "RemoteArenaRelease discard_prepopulated=true is forbidden for owner {:?} on rank {}",
                owner, self.rank
            );
            let _ = write_len_frame(
                stream,
                &RemoteArenaControlResponse::Error {
                    message: detail.clone(),
                },
            );
            return Err(RemoteArenaControlError::InvalidArgument(detail));
        }

        enum TakenSlot<D: RemoteArenaResponderDriver> {
            Kv(CommittedKvSlot<D>),
            Engram(CommittedEngramSlot<D>),
        }

        enum ReleaseSlotLookup<'a, D: RemoteArenaResponderDriver> {
            Empty(Option<ThpHostArena>),
            InProgress,
            Committed(TakenSlot<D>, Option<ThpHostArena>, OwnerReservationGuard<'a, D>),
        }

        let lookup = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match owner {
                RemoteArenaOwner::Kv => match &guard.kv {
                    OwnerSlot::Empty => ReleaseSlotLookup::Empty(None),
                    OwnerSlot::InProgress => ReleaseSlotLookup::InProgress,
                    OwnerSlot::Committed(_) => {
                        let OwnerSlot::Committed(slot) =
                            std::mem::replace(&mut guard.kv, OwnerSlot::InProgress)
                        else {
                            unreachable!();
                        };
                        ReleaseSlotLookup::Committed(
                            TakenSlot::Kv(slot),
                            None,
                            OwnerReservationGuard::new(self, owner),
                        )
                    }
                },
                RemoteArenaOwner::Engram => match &guard.engram {
                    OwnerSlot::Empty => {
                        let discarded_prepop = if discard_prepopulated {
                            guard.prepopulated_engram.take()
                        } else {
                            None
                        };
                        ReleaseSlotLookup::Empty(discarded_prepop)
                    }
                    OwnerSlot::InProgress => ReleaseSlotLookup::InProgress,
                    OwnerSlot::Committed(_) => {
                        let OwnerSlot::Committed(slot) =
                            std::mem::replace(&mut guard.engram, OwnerSlot::InProgress)
                        else {
                            unreachable!();
                        };
                        let discarded_prepop = if discard_prepopulated {
                            guard.prepopulated_engram.take()
                        } else {
                            None
                        };
                        ReleaseSlotLookup::Committed(
                            TakenSlot::Engram(slot),
                            discarded_prepop,
                            OwnerReservationGuard::new(self, owner),
                        )
                    }
                },
            }
        };

        let (taken_slot, stray_prepop, reservation_guard) = match lookup {
            ReleaseSlotLookup::Committed(slot, stray_prepop, guard) => (slot, stray_prepop, guard),
            ReleaseSlotLookup::InProgress => {
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::OwnerInProgress {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                    },
                );
                return Err(RemoteArenaControlError::InvalidArgument(format!(
                    "owner {owner:?} handshake currently in progress on rank {}",
                    self.rank
                )));
            }
            ReleaseSlotLookup::Empty(discarded_prepop) => {
                if let Some(thp) = discarded_prepop {
                    tracing::info!(
                        rank = self.rank,
                        ?owner,
                        bytes = thp.len(),
                        %reason,
                        "unmapping uncommitted prepopulated Engram THP arena per discard_prepopulated=true"
                    );
                    drop(thp);
                }
                // Idempotent when already Empty.
                write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::RemoteArenaReleaseAck {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        was_committed: false,
                    },
                )?;
                return Ok(());
            }
        };

        tracing::info!(
            rank = self.rank,
            ?owner,
            discard_prepopulated,
            %reason,
            "releasing committed RemoteArena per coordinator RemoteArenaRelease"
        );

        drop(stray_prepop);

        let release_res: Result<(), RemoteArenaError> = match taken_slot {
            TakenSlot::Kv(CommittedKvSlot { _kv_qps, _arena }) => {
                // Destroy responder QP set BEFORE deregistering MR and unmapping THP.
                drop(_kv_qps);
                _arena.release()
            }
            TakenSlot::Engram(CommittedEngramSlot {
                mut qps,
                arena,
                from_prepopulated,
            }) => {
                // Destroy responder QP sets BEFORE touching the MR.
                qps.take();
                if from_prepopulated && !discard_prepopulated {
                    match arena.release_returning_arena() {
                        Ok(Some(thp)) => {
                            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            guard.prepopulated_engram = Some(thp);
                            Ok(())
                        }
                        Ok(None) => Ok(()),
                        Err(err) => Err(err),
                    }
                } else {
                    arena.release()
                }
            }
        };

        // Transition `InProgress -> Empty` BEFORE sending the ack so an immediate coordinator retry
        // never observes a stale `InProgress` slot.
        drop(reservation_guard);

        match release_res {
            Ok(()) => {
                write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::RemoteArenaReleaseAck {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        was_committed: true,
                    },
                )?;
                Ok(())
            }
            Err(err) => {
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("failed to release committed {owner:?} arena: {err}"),
                    },
                );
                Err(err.into())
            }
        }
    }
}

/// Target Spark peer identity passed into coordinator cluster handshakes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkControlPeer {
    pub rank: usize,
    pub addr: SocketAddr,
    pub worker_session_id: u64,
}

/// Coordinator-side verbs driver abstraction (real `NativeArenaContext` or deterministic mock).
pub trait RemoteArenaInitiatorDriver: Send + Sync {
    type Backend: RemoteArenaBackend + 'static;

    fn caps(&self) -> CuteafdRemoteArenaCaps;

    fn create_initiator_set(
        &self,
        qps: u32,
        window: u32,
    ) -> Result<(Self::Backend, Vec<WireQpDesc>), RemoteArenaError>;

    fn connect_initiator_set(
        &self,
        backend: &mut Self::Backend,
        peers: &[WireQpDesc],
        depth: u32,
    ) -> Result<(), RemoteArenaError>;
}

/// Production coordinator initiator driver backed by an `Arc<NativeArenaContext>`.
pub struct NativeRemoteArenaInitiatorDriver {
    ctx: Arc<NativeArenaContext>,
}

impl NativeRemoteArenaInitiatorDriver {
    pub fn new(ctx: Arc<NativeArenaContext>) -> Self {
        Self { ctx }
    }

    pub fn context(&self) -> &Arc<NativeArenaContext> {
        &self.ctx
    }
}

impl RemoteArenaInitiatorDriver for NativeRemoteArenaInitiatorDriver {
    type Backend = NativeRemoteArenaBackend;

    fn caps(&self) -> CuteafdRemoteArenaCaps {
        self.ctx.caps()
    }

    fn create_initiator_set(
        &self,
        qps: u32,
        window: u32,
    ) -> Result<(Self::Backend, Vec<WireQpDesc>), RemoteArenaError> {
        let (backend, descs) = NativeRemoteArenaBackend::create_initiator_set_on_context(
            Arc::clone(&self.ctx),
            qps,
            window,
        )?;
        let wire = descs.into_iter().map(WireQpDesc::from).collect();
        Ok((backend, wire))
    }

    fn connect_initiator_set(
        &self,
        backend: &mut Self::Backend,
        peers: &[WireQpDesc],
        depth: u32,
    ) -> Result<(), RemoteArenaError> {
        if peers.len() != backend.num_qps() {
            return Err(RemoteArenaError::InvalidArgument(format!(
                "responder QP count {} differs from initiator QP count {}",
                peers.len(),
                backend.num_qps()
            )));
        }
        for (idx, peer) in peers.iter().enumerate() {
            let native_peer: CuteafdRemoteArenaQp = (*peer).into();
            backend.connect_qp(idx, &native_peer, depth)?;
        }
        Ok(())
    }
}

/// Sends `RemoteArenaRelease` across `peers` in parallel under ONE absolute wall-clock
/// `deadline_budget` without requiring an RDMA initiator context (pure TCP `b"RACT"` control RPC).
///
/// Refuses `discard_prepopulated == true` when `owner == RemoteArenaOwner::Kv` up front with
/// [`RemoteArenaControlError::InvalidArgument`]. Retries typed
/// [`RemoteArenaControlResponse::OwnerInProgress`] until `deadline_budget` elapses and returns
/// `Ok(())` iff EVERY peer confirmed [`RemoteArenaControlResponse::RemoteArenaReleaseAck`].
pub fn release_remote_arena_peers_with_deadline(
    peers: &[SparkControlPeer],
    owner: RemoteArenaOwner,
    reason: &str,
    discard_prepopulated: bool,
    deadline_budget: Duration,
) -> Result<(), RemoteArenaControlError> {
    let deadline = Instant::now() + deadline_budget;
    release_remote_arena_peers_until(peers, owner, reason, discard_prepopulated, deadline)
}

fn release_remote_arena_peers_until(
    peers: &[SparkControlPeer],
    owner: RemoteArenaOwner,
    reason: &str,
    discard_prepopulated: bool,
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    if discard_prepopulated && owner == RemoteArenaOwner::Kv {
        return Err(RemoteArenaControlError::InvalidArgument(
            "RemoteArenaRelease discard_prepopulated=true is forbidden for owner Kv".into(),
        ));
    }
    if peers.is_empty() {
        return Ok(());
    }
    let errors: Vec<String> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(peers.len());
        for &peer in peers {
            handles.push(scope.spawn(move || {
                release_one_peer_until(peer, owner, reason, discard_prepopulated, deadline)
            }));
        }
        handles
            .into_iter()
            .enumerate()
            .filter_map(|(idx, h)| match h.join() {
                Ok(Ok(())) => None,
                Ok(Err(err)) => {
                    let msg = format!("rank {}: {err}", peers[idx].rank);
                    tracing::warn!(
                        rank = peers[idx].rank,
                        ?owner,
                        discard_prepopulated,
                        %err,
                        "RemoteArenaRelease failed"
                    );
                    Some(msg)
                }
                Err(_) => {
                    let msg = format!("rank {}: release thread panicked", peers[idx].rank);
                    tracing::warn!(
                        rank = peers[idx].rank,
                        ?owner,
                        discard_prepopulated,
                        "RemoteArenaRelease thread panicked"
                    );
                    Some(msg)
                }
            })
            .collect()
    });
    if errors.is_empty() {
        Ok(())
    } else {
        Err(RemoteArenaControlError::TwoPhaseAborted {
            owner,
            detail: format!("RemoteArenaRelease failed on {}", errors.join("; ")),
        })
    }
}

fn release_one_peer_until(
    peer: SparkControlPeer,
    owner: RemoteArenaOwner,
    reason: &str,
    discard_prepopulated: bool,
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    let mut saw_in_progress = false;
    let in_progress_timeout_err = || {
        RemoteArenaControlError::UnexpectedResponse(format!(
            "rank {} RemoteArenaRelease({owner:?}) timed out waiting for in-progress handshake",
            peer.rank
        ))
    };
    let map_deadline_err = |err: RemoteArenaControlError, saw_in_progress: bool| {
        if saw_in_progress && err.is_timeout() {
            in_progress_timeout_err()
        } else {
            err
        }
    };
    let req = RemoteArenaControlRequest::RemoteArenaRelease {
        protocol_version: REMOTE_ARENA_CONTROL_VERSION,
        worker_session_id: peer.worker_session_id,
        expected_rank: peer.rank,
        owner,
        reason: reason.to_owned(),
        discard_prepopulated,
    };
    loop {
        let connect_rem = remaining_until(deadline)
            .map_err(|err| map_deadline_err(err, saw_in_progress))?;
        let mut stream = TcpStream::connect_timeout(&peer.addr, connect_rem)
            .map_err(|err| map_deadline_err(err.into(), saw_in_progress))?;
        stream.set_nodelay(true)?;
        write_all_until(&mut stream, &REMOTE_ARENA_CONTROL_MAGIC, deadline)
            .map_err(|err| map_deadline_err(err, saw_in_progress))?;
        write_len_frame_until(&mut stream, &req, deadline)
            .map_err(|err| map_deadline_err(err, saw_in_progress))?;
        match read_len_frame_until::<RemoteArenaControlResponse>(&mut stream, deadline)
            .map_err(|err| map_deadline_err(err, saw_in_progress))?
        {
            RemoteArenaControlResponse::RemoteArenaReleaseAck {
                worker_session_id,
                rank,
                owner: resp_owner,
                ..
            } if worker_session_id == peer.worker_session_id
                && rank == peer.rank
                && resp_owner == owner =>
            {
                return Ok(());
            }
            RemoteArenaControlResponse::OwnerInProgress {
                worker_session_id,
                rank,
                owner: resp_owner,
            } if worker_session_id == peer.worker_session_id
                && rank == peer.rank
                && resp_owner == owner =>
            {
                saw_in_progress = true;
                let now = Instant::now();
                if now >= deadline {
                    return Err(in_progress_timeout_err());
                }
                let sleep_for = (deadline - now).min(RELEASE_IN_PROGRESS_POLL_INTERVAL);
                std::thread::sleep(sleep_for);
                continue;
            }
            RemoteArenaControlResponse::Error { message } => {
                return Err(RemoteArenaControlError::UnexpectedResponse(message));
            }
            other => {
                return Err(RemoteArenaControlError::UnexpectedResponse(format!(
                    "rank {} RemoteArenaRelease({owner:?}) reply: {other:?}",
                    peer.rank
                )));
            }
        }
    }
}

/// Committed per-rank `remote-arena/kv` attachment returned by [`RemoteArenaClusterClient::attach_kv`].
pub struct AttachedKvRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub rkey: u32,
    pub rdma_device: String,
    pub rdma_port: u32,
    pub gid_index: u32,
    pub mtu: u32,
    pub negotiated_depth: u32,
    pub engine: RemoteArenaEngine<B>,
}

/// Committed per-rank `ENGRAM_FILL` attachment returned by [`RemoteArenaClusterClient::attach_engram_fill`].
pub struct AttachedEngramFillRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub fill_rkey: u32,
    pub mr_generation: u64,
    pub engine: RemoteArenaEngine<B>,
}

/// Committed per-rank `ENGRAM_SERVING` (`REMOTE_READ`-only) attachment with separate decode and
/// prefill QP sets (RFC #425 R2 §3, §4b).
pub struct AttachedEngramServingRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub serving_rkey: u32,
    pub mr_generation: u64,
    pub decode_engine: RemoteArenaEngine<B>,
    pub prefill_engine: RemoteArenaEngine<B>,
}

/// Coordinator-side cluster client executing parallel two-phase RemoteArena control handshakes.
pub struct RemoteArenaClusterClient<D: RemoteArenaInitiatorDriver> {
    driver: Arc<D>,
    qps_per_set: u32,
    window_per_qp: u32,
    timeout: Duration,
    release_in_progress_deadline: Option<Duration>,
    post_commit_release_deadline: Option<Duration>,
}

impl<D: RemoteArenaInitiatorDriver> RemoteArenaClusterClient<D> {
    pub fn new(driver: Arc<D>) -> Self {
        Self {
            driver,
            qps_per_set: REMOTE_ARENA_DEFAULT_QPS,
            window_per_qp: REMOTE_ARENA_DEFAULT_WINDOW,
            timeout: DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
            release_in_progress_deadline: None,
            post_commit_release_deadline: None,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Overrides the wall-clock retry deadline for `RemoteArenaRelease` when a Spark owner slot
    /// returns typed [`RemoteArenaControlResponse::OwnerInProgress`]. Defaults to `self.timeout`
    /// (`RELEASE_IN_PROGRESS_DEADLINE` = 60 s for default clients).
    pub fn with_release_in_progress_deadline(mut self, deadline: Duration) -> Self {
        self.release_in_progress_deadline = Some(deadline);
        self
    }

    /// Overrides the end-to-end wall-clock cleanup deadline used by error-path aborts and
    /// partial-commit `Abort` + `RemoteArenaRelease` rollbacks (defaults to
    /// [`POST_COMMIT_RELEASE_DEADLINE`] = 5 s).
    pub fn with_post_commit_release_deadline(mut self, deadline: Duration) -> Self {
        self.post_commit_release_deadline = Some(deadline);
        self
    }

    fn rollback_deadline(&self) -> Duration {
        self.post_commit_release_deadline
            .unwrap_or(POST_COMMIT_RELEASE_DEADLINE)
    }

    pub fn with_qp_geometry(mut self, qps_per_set: u32, window_per_qp: u32) -> Self {
        self.qps_per_set = qps_per_set;
        self.window_per_qp = window_per_qp;
        self
    }

    /// Two-phase `remote-arena/kv` cluster attachment across `peers`.
    ///
    /// Guarantees `Commit` iff EVERY rank succeeds and connects locally, and sends `Abort` to
    /// every rank that staged on ANY refusal, timeout, mismatch, or local connect error.
    pub fn attach_kv(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedKvRank<D::Backend>>, RemoteArenaControlError> {
        let staged = self.start_cluster_phase1(
            peers,
            RemoteArenaOwner::Kv,
            per_rank_bytes,
            None,
        )?;
        self.commit_kv_phase2(staged, engine_config)
    }

    /// Two-phase `remote-arena/engram` (`SparkNestPush`) cluster attachment across `peers`.
    ///
    /// Adopts each Spark's already host-pushed `PublishedRemoteEngramArena` directly as a
    /// `REMOTE_READ`-only `ENGRAM_SERVING` MR (zero fill MR) with `engram_decode` + `engram_prefill`.
    pub fn attach_engram_serving_pushed(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramServingRank<D::Backend>>, RemoteArenaControlError> {
        let staged = self.start_cluster_phase1(
            peers,
            RemoteArenaOwner::Engram,
            per_rank_bytes,
            Some(EngramArenaMode::SparkNestPush),
        )?;
        self.commit_engram_serving_phase2(staged, engine_config)
    }

    /// Two-phase `remote-arena/engram` (`CoordinatorRdmaWrite`) Phase A attachment across `peers`.
    ///
    /// Allocates strict 2 MiB THP + temporary `ENGRAM_FILL` MR (`LOCAL_WRITE | REMOTE_WRITE`)
    /// and connects the `engram_fill` QP set on every rank.
    pub fn attach_engram_fill(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramFillRank<D::Backend>>, RemoteArenaControlError> {
        let staged = self.start_cluster_phase1(
            peers,
            RemoteArenaOwner::Engram,
            per_rank_bytes,
            Some(EngramArenaMode::CoordinatorRdmaWrite),
        )?;
        self.commit_engram_fill_phase2(staged, engine_config)
    }

    /// Best-effort post-commit release of `owner` across every target Spark peer in `peers`.
    ///
    /// Connects to every peer in parallel, sends `RemoteArenaRelease`, and logs any per-rank
    /// failure without short-circuiting sibling ranks so every reachable Spark frees its arena,
    /// MR, and responder QPs cleanly. Retries typed [`RemoteArenaControlResponse::OwnerInProgress`]
    /// up to `release_in_progress_deadline` (defaulting to `self.timeout`, matching
    /// [`RELEASE_IN_PROGRESS_DEADLINE`] in production). Returns `Ok(())` iff every peer
    /// acknowledged release.
    pub fn release_owner(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        reason: &str,
    ) -> Result<(), RemoteArenaControlError> {
        let deadline = self.release_in_progress_deadline.unwrap_or(self.timeout);
        self.release_owner_with_deadline(peers, owner, reason, deadline)
    }

    /// Like [`Self::release_owner`], but bounds the entire end-to-end cluster release (connect,
    /// write, response header/payload reads, and typed
    /// [`RemoteArenaControlResponse::OwnerInProgress`] retries across every peer in parallel) to
    /// one single absolute wall-clock `deadline_budget` (used by error-path rollbacks so slow or
    /// unreachable Sparks cannot stall teardown past the cleanup budget).
    pub fn release_owner_with_deadline(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        reason: &str,
        deadline_budget: Duration,
    ) -> Result<(), RemoteArenaControlError> {
        self.release_owner_with_options(peers, owner, reason, false, deadline_budget)
    }

    /// Releases `owner` across `peers` within one single end-to-end `deadline_budget`, setting
    /// `discard_prepopulated` on each `RemoteArenaRelease` request.
    ///
    /// Refuses `discard_prepopulated == true` when `owner == RemoteArenaOwner::Kv` up front with
    /// [`RemoteArenaControlError::InvalidArgument`].
    pub fn release_owner_with_options(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        reason: &str,
        discard_prepopulated: bool,
        deadline_budget: Duration,
    ) -> Result<(), RemoteArenaControlError> {
        release_remote_arena_peers_with_deadline(
            peers,
            owner,
            reason,
            discard_prepopulated,
            deadline_budget,
        )
    }

    /// Convenience wrapper for pre-ready Engram rollback/fallback: sends
    /// `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` across every peer so
    /// BOTH committed and uncommitted `prepopulated_engram` THP arenas unmap cleanly while
    /// leaving `guard.kv` and routed-expert owners untouched.
    pub fn release_engram_discarding_prepopulated_with_deadline(
        &self,
        peers: &[SparkControlPeer],
        reason: &str,
        deadline_budget: Duration,
    ) -> Result<(), RemoteArenaControlError> {
        release_remote_arena_peers_with_deadline(
            peers,
            RemoteArenaOwner::Engram,
            reason,
            true,
            deadline_budget,
        )
    }

    fn release_owner_until(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        reason: &str,
        deadline: Instant,
    ) -> Result<(), RemoteArenaControlError> {
        release_remote_arena_peers_until(peers, owner, reason, false, deadline)
    }

    /// Two-phase `EngramFillComplete` transition after `fill_spark_engram` completes (`release_barrier`
    /// finished and caller dropped all fill engines).
    ///
    /// Every Spark rank destroys its responder fill QP set, deregisters `ENGRAM_FILL`, registers
    /// a fresh `REMOTE_READ`-only `ENGRAM_SERVING` MR (verified by monotonic `mr_generation`; HCA
    /// `rkey` integer reuse after deregistration is explicitly allowed), and connects
    /// `engram_decode` + `engram_prefill`. Aborts and releases cleanly across all ranks on any
    /// rank failure (zero leaks).
    pub fn finish_engram_fill_and_attach_serving(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        previous_mr_generations: &[u64],
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramServingRank<D::Backend>>, RemoteArenaControlError> {
        if peers.is_empty() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "at least one Spark peer is required".into(),
            ));
        }
        if previous_mr_generations.len() != peers.len() {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "previous_mr_generations len {} differs from peers len {}",
                previous_mr_generations.len(),
                peers.len()
            )));
        }
        for (idx, &prev_gen) in previous_mr_generations.iter().enumerate() {
            if prev_gen == 0 {
                return Err(RemoteArenaControlError::InvalidArgument(format!(
                    "previous_mr_generations[{idx}] has invalid mr_generation 0"
                )));
            }
        }

        let initiator_caps: WireArenaCaps = self.driver.caps().into();
        let mut results: Vec<Result<StagedServingTransition<D::Backend>, (SparkControlPeer, String)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(peers.len());
                for (idx, &peer) in peers.iter().enumerate() {
                    let prev_gen = previous_mr_generations[idx];
                    handles.push(scope.spawn(move || {
                        self.phase1_engram_fill_complete_rank(
                            peer,
                            initiator_caps,
                            per_rank_bytes as u64,
                            prev_gen,
                        )
                    }));
                }
                handles
                    .into_iter()
                    .enumerate()
                    .map(|(idx, h)| match h.join() {
                        Ok(res) => res,
                        Err(_) => Err((
                            peers[idx],
                            "worker thread panicked during EngramFillComplete".into(),
                        )),
                    })
                    .collect()
            });

        let mut errors = Vec::new();
        let mut staged = Vec::with_capacity(peers.len());
        for res in results.drain(..) {
            match res {
                Ok(rank_staged) => staged.push(rank_staged),
                Err((peer, detail)) => {
                    errors.push(format!("rank {}: {detail}", peer.rank));
                }
            }
        }

        if !errors.is_empty() {
            let reason = errors.join("; ");
            Self::abort_serving_transitions_until(
                staged,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
        }

        staged.sort_by_key(|s| s.peer.rank);

        // Connect local initiator decode + prefill QP sets AND construct every RemoteArenaEngine
        // BEFORE sending CommitServing to any rank.
        let mut connect_err: Option<String> = None;
        for entry in &mut staged {
            if let Err(err) = self.driver.connect_initiator_set(
                entry.decode_backend.as_mut().expect("staged decode backend"),
                &entry.remote_decode_qps,
                entry.negotiated_depth,
            ) {
                connect_err = Some(format!(
                    "rank {} initiator engram_decode connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
            if let Err(err) = self.driver.connect_initiator_set(
                entry.prefill_backend.as_mut().expect("staged prefill backend"),
                &entry.remote_prefill_qps,
                entry.negotiated_depth,
            ) {
                connect_err = Some(format!(
                    "rank {} initiator engram_prefill connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
        }
        if let Some(reason) = connect_err {
            Self::abort_serving_transitions_until(
                staged,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
        }

        let mut built_engines = Vec::with_capacity(staged.len());
        let mut engine_err: Option<String> = None;
        for entry in &mut staged {
            let dec_backend = entry.decode_backend.take().expect("validated decode backend");
            let pre_backend = entry.prefill_backend.take().expect("validated prefill backend");
            let dec_engine = match RemoteArenaEngine::new(dec_backend, engine_config) {
                Ok(e) => e,
                Err(err) => {
                    engine_err = Some(format!(
                        "rank {} engram_decode RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            };
            let pre_engine = match RemoteArenaEngine::new(pre_backend, engine_config) {
                Ok(e) => e,
                Err(err) => {
                    drop(dec_engine);
                    engine_err = Some(format!(
                        "rank {} engram_prefill RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            };
            built_engines.push((dec_engine, pre_engine));
        }
        if let Some(reason) = engine_err {
            drop(built_engines);
            Self::abort_serving_transitions_until(
                staged,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
        }

        // Send CommitServing to every rank. On any rank failure, Abort remaining uncommitted ranks
        // AND send RemoteArenaRelease to every already-committed rank (+ the failed rank) so zero
        // Spark Engram arenas leak.
        let mut attached = Vec::with_capacity(staged.len());
        let mut committed_peers = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter().zip(built_engines);
        while let Some((mut entry, (decode_engine, prefill_engine))) = iter.next() {
            let commit_res = (|| -> Result<(), RemoteArenaControlError> {
                write_len_frame(
                    &mut entry.stream,
                    &RemoteArenaControlRequest::CommitServing {
                        worker_session_id: entry.peer.worker_session_id,
                    },
                )?;
                match read_len_frame::<RemoteArenaControlResponse>(&mut entry.stream)? {
                    RemoteArenaControlResponse::ServingCommitted {
                        worker_session_id,
                        rank,
                    } if worker_session_id == entry.peer.worker_session_id
                        && rank == entry.peer.rank =>
                    {
                        Ok(())
                    }
                    other => Err(RemoteArenaControlError::UnexpectedResponse(format!(
                        "rank {} CommitServing reply: {other:?}",
                        entry.peer.rank
                    ))),
                }
            })();

            if let Err(err) = commit_res {
                let failed_peer = entry.peer;
                let reason = format!("rank {} CommitServing failed: {err}", failed_peer.rank);
                let remaining: Vec<_> = iter.map(|(s, _e)| s).collect();
                drop(attached);
                drop(decode_engine);
                drop(prefill_engine);
                drop(entry);
                committed_peers.push(failed_peer);
                if let Err(release_err) =
                    self.rollback_partial_serving_commit(remaining, &committed_peers, &reason)
                {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Engram,
                        %release_err,
                        "Spark Engram release after CommitServing failure incomplete; arenas may stay committed"
                    );
                }
                return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
            }

            committed_peers.push(entry.peer);
            attached.push(AttachedEngramServingRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                serving_rkey: entry.serving_rkey,
                mr_generation: entry.mr_generation,
                decode_engine,
                prefill_engine,
            });
        }

        Ok(attached)
    }

    fn start_cluster_phase1(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        per_rank_bytes: usize,
        engram_mode: Option<EngramArenaMode>,
    ) -> Result<Vec<StagedStartRank<D::Backend>>, RemoteArenaControlError> {
        if peers.is_empty() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "at least one Spark peer is required".into(),
            ));
        }
        let grant = RemoteArenaGrant {
            owner,
            bytes: per_rank_bytes,
        };
        let initiator_caps: WireArenaCaps = self.driver.caps().into();

        let outcomes: Vec<Phase1RankResult<D::Backend>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(peers.len());
            for &peer in peers {
                handles.push(scope.spawn(move || {
                    self.phase1_start_rank(peer, owner, per_rank_bytes, engram_mode, initiator_caps)
                }));
            }
            handles
                .into_iter()
                .enumerate()
                .map(|(idx, h)| match h.join() {
                    Ok(v) => v,
                    Err(_) => Phase1RankResult::Failed {
                        rank: idx,
                        refusal: RemoteArenaRefusal::RegistrationFailed {
                            detail: "phase 1 thread panicked".into(),
                        },
                    },
                })
                .collect()
        });

        let mut reports = Vec::with_capacity(peers.len());
        let mut staged = Vec::with_capacity(peers.len());
        for outcome in outcomes {
            match outcome {
                Phase1RankResult::Staged(rank_staged) => {
                    reports.push(RemoteArenaPhase1Report {
                        rank: rank_staged.reported_rank,
                        owner: rank_staged.reported_owner,
                        bytes: usize::try_from(rank_staged.arena_bytes).unwrap_or(usize::MAX),
                        outcome: RemoteArenaPhase1Outcome::Allocated {
                            rkey: rank_staged.rkey,
                            registration_bytes: rank_staged.registration_bytes,
                        },
                    });
                    staged.push(rank_staged);
                }
                Phase1RankResult::Failed { rank, refusal } => {
                    reports.push(RemoteArenaPhase1Report {
                        rank,
                        owner,
                        bytes: per_rank_bytes,
                        outcome: RemoteArenaPhase1Outcome::Refused { reason: refusal },
                    });
                }
            }
        }

        match decide_two_phase(grant, peers.len(), &reports) {
            RemoteArenaDecision::Commit => {
                staged.sort_by_key(|s| s.peer.rank);
                Ok(staged)
            }
            abort @ RemoteArenaDecision::Abort { .. } => {
                let reason = format!("{abort:?}");
                Self::abort_start_ranks_until(
                    staged,
                    owner,
                    &reason,
                    Instant::now() + self.rollback_deadline(),
                );
                Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner,
                    detail: reason,
                })
            }
        }
    }

    fn phase1_start_rank(
        &self,
        peer: SparkControlPeer,
        owner: RemoteArenaOwner,
        per_rank_bytes: usize,
        engram_mode: Option<EngramArenaMode>,
        initiator_caps: WireArenaCaps,
    ) -> Phase1RankResult<D::Backend> {
        let mut kv_backend = None;
        let mut fill_backend = None;
        let mut dec_backend = None;
        let mut pre_backend = None;
        let mut req_qps = RequestedQpSets::default();

        let prep: Result<(), RemoteArenaError> = (|| match (owner, engram_mode) {
            (RemoteArenaOwner::Kv, None) => {
                let (b, wire) = self
                    .driver
                    .create_initiator_set(self.qps_per_set, self.window_per_qp)?;
                kv_backend = Some(b);
                req_qps.kv = Some(wire);
                Ok(())
            }
            (RemoteArenaOwner::Engram, Some(EngramArenaMode::SparkNestPush)) => {
                let (db, dw) = self
                    .driver
                    .create_initiator_set(self.qps_per_set, self.window_per_qp)?;
                let (pb, pw) = self
                    .driver
                    .create_initiator_set(self.qps_per_set, self.window_per_qp)?;
                dec_backend = Some(db);
                pre_backend = Some(pb);
                req_qps.engram_decode = Some(dw);
                req_qps.engram_prefill = Some(pw);
                Ok(())
            }
            (RemoteArenaOwner::Engram, Some(EngramArenaMode::CoordinatorRdmaWrite)) => {
                let (fb, fw) = self
                    .driver
                    .create_initiator_set(self.qps_per_set, self.window_per_qp)?;
                fill_backend = Some(fb);
                req_qps.engram_fill = Some(fw);
                Ok(())
            }
            _ => Err(RemoteArenaError::InvalidArgument(format!(
                "invalid owner/engram_mode ({owner:?}, {engram_mode:?})"
            ))),
        })();
        if let Err(err) = prep {
            return Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed {
                    detail: err.to_string(),
                },
            };
        }

        let mut stream = match TcpStream::connect_timeout(&peer.addr, self.timeout) {
            Ok(s) => s,
            Err(err) => {
                return Phase1RankResult::Failed {
                    rank: peer.rank,
                    refusal: RemoteArenaRefusal::RegistrationFailed {
                        detail: format!("connect {} failed: {err}", peer.addr),
                    },
                };
            }
        };
        if let Err(err) = configure_control_stream(&stream, self.timeout) {
            return Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed {
                    detail: err.to_string(),
                },
            };
        }
        if let Err(err) = stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC) {
            return Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed {
                    detail: RemoteArenaControlError::blocking_socket_io("write magic", err)
                        .to_string(),
                },
            };
        }

        let start = RemoteArenaControlRequest::RemoteArenaStart {
            protocol_version: REMOTE_ARENA_CONTROL_VERSION,
            worker_session_id: peer.worker_session_id,
            expected_rank: peer.rank,
            owner,
            arena_bytes: per_rank_bytes as u64,
            engram_mode,
            initiator_caps,
            qp_sets: req_qps,
        };
        if let Err(err) = write_len_frame(&mut stream, &start) {
            return Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed {
                    detail: err.to_string(),
                },
            };
        }

        let resp: RemoteArenaControlResponse = match read_len_frame(&mut stream) {
            Ok(r) => r,
            Err(err) => {
                return Phase1RankResult::Failed {
                    rank: peer.rank,
                    refusal: RemoteArenaRefusal::RegistrationFailed {
                        detail: err.to_string(),
                    },
                };
            }
        };

        match resp {
            RemoteArenaControlResponse::RemoteArenaReady {
                worker_session_id,
                rank,
                owner: resp_owner,
                arena_bytes,
                registration_bytes,
                rkey,
                mr_generation,
                rdma_device,
                rdma_port,
                gid_index,
                mtu,
                negotiated_depth,
                qp_sets,
                ..
            } => {
                if worker_session_id != peer.worker_session_id {
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner,
                            reason: "worker_session_id mismatch in RemoteArenaReady".into(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Phase1RankResult::Failed {
                        rank: peer.rank,
                        refusal: RemoteArenaRefusal::RegistrationFailed {
                            detail: format!(
                                "worker_session_id mismatch: expected {}, got {worker_session_id}",
                                peer.worker_session_id
                            ),
                        },
                    };
                }
                if mr_generation == 0 {
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner,
                            reason: "RemoteArenaReady reported invalid mr_generation 0".into(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Phase1RankResult::Failed {
                        rank: peer.rank,
                        refusal: RemoteArenaRefusal::RegistrationFailed {
                            detail: "RemoteArenaReady reported invalid mr_generation 0".into(),
                        },
                    };
                }
                Phase1RankResult::Staged(StagedStartRank {
                    peer,
                    stream,
                    reported_rank: rank,
                    reported_owner: resp_owner,
                    arena_bytes,
                    registration_bytes,
                    rkey,
                    mr_generation,
                    rdma_device,
                    rdma_port,
                    gid_index,
                    mtu,
                    negotiated_depth,
                    remote_qps: qp_sets,
                    kv_backend,
                    fill_backend,
                    decode_backend: dec_backend,
                    prefill_backend: pre_backend,
                })
            }
            RemoteArenaControlResponse::Refused { reason, .. } => Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: reason,
            },
            RemoteArenaControlResponse::Error { message } => Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed { detail: message },
            },
            other => Phase1RankResult::Failed {
                rank: peer.rank,
                refusal: RemoteArenaRefusal::RegistrationFailed {
                    detail: format!("unexpected response: {other:?}"),
                },
            },
        }
    }

    fn phase1_engram_fill_complete_rank(
        &self,
        peer: SparkControlPeer,
        initiator_caps: WireArenaCaps,
        arena_bytes: u64,
        previous_mr_generation: u64,
    ) -> Result<StagedServingTransition<D::Backend>, (SparkControlPeer, String)> {
        let (decode_backend, dec_wire) = self
            .driver
            .create_initiator_set(self.qps_per_set, self.window_per_qp)
            .map_err(|e| (peer, e.to_string()))?;
        let (prefill_backend, pre_wire) = self
            .driver
            .create_initiator_set(self.qps_per_set, self.window_per_qp)
            .map_err(|e| (peer, e.to_string()))?;

        let mut stream = TcpStream::connect_timeout(&peer.addr, self.timeout)
            .map_err(|e| (peer, format!("connect {} failed: {e}", peer.addr)))?;
        configure_control_stream(&stream, self.timeout).map_err(|e| (peer, e.to_string()))?;
        stream
            .write_all(&REMOTE_ARENA_CONTROL_MAGIC)
            .map_err(|err| {
                (
                    peer,
                    RemoteArenaControlError::blocking_socket_io("write magic", err).to_string(),
                )
            })?;

        write_len_frame(
            &mut stream,
            &RemoteArenaControlRequest::EngramFillComplete {
                protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                worker_session_id: peer.worker_session_id,
                expected_rank: peer.rank,
                initiator_caps,
                engram_decode: dec_wire,
                engram_prefill: pre_wire,
            },
        )
        .map_err(|e| (peer, e.to_string()))?;

        let resp: RemoteArenaControlResponse =
            read_len_frame(&mut stream).map_err(|e| (peer, e.to_string()))?;
        match resp {
            RemoteArenaControlResponse::EngramServingReady {
                worker_session_id,
                rank,
                serving_rkey,
                mr_generation,
                registration_bytes,
                negotiated_depth,
                engram_decode,
                engram_prefill,
                ..
            } => {
                if worker_session_id != peer.worker_session_id || rank != peer.rank {
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: "identity mismatch in EngramServingReady".into(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Err((
                        peer,
                        format!(
                            "EngramServingReady identity mismatch (rank={rank}, sid={worker_session_id})"
                        ),
                    ));
                }
                // Reject omitted / zero `mr_generation` outright and enforce strict monotonicity
                // against the fill `mr_generation` (without rejecting legal HCA `rkey` value reuse).
                if mr_generation == 0 {
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: "EngramServingReady reported invalid mr_generation 0".into(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Err((
                        peer,
                        "EngramServingReady reported invalid mr_generation 0".into(),
                    ));
                }
                if previous_mr_generation == 0 || mr_generation <= previous_mr_generation {
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: format!(
                                "serving mr_generation ({mr_generation}) did not advance past fill mr_generation ({previous_mr_generation})"
                            ),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Err((
                        peer,
                        format!(
                            "serving mr_generation ({mr_generation}) did not advance past fill mr_generation ({previous_mr_generation})"
                        ),
                    ));
                }
                Ok(StagedServingTransition {
                    peer,
                    stream,
                    arena_bytes,
                    registration_bytes,
                    serving_rkey,
                    mr_generation,
                    negotiated_depth,
                    remote_decode_qps: engram_decode,
                    remote_prefill_qps: engram_prefill,
                    decode_backend: Some(decode_backend),
                    prefill_backend: Some(prefill_backend),
                })
            }
            RemoteArenaControlResponse::Error { message } => Err((peer, message)),
            other => Err((peer, format!("unexpected response: {other:?}"))),
        }
    }

    fn commit_kv_phase2(
        &self,
        mut staged: Vec<StagedStartRank<D::Backend>>,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedKvRank<D::Backend>>, RemoteArenaControlError> {
        let mut connect_err = None;
        for entry in &mut staged {
            let Some(remote_qps) = entry.remote_qps.kv.as_deref() else {
                connect_err = Some(format!(
                    "rank {} missing kv responder QP descriptors",
                    entry.peer.rank
                ));
                break;
            };
            let Some(backend) = entry.kv_backend.as_mut() else {
                connect_err = Some(format!(
                    "rank {} missing local kv initiator backend",
                    entry.peer.rank
                ));
                break;
            };
            if let Err(err) =
                self.driver
                    .connect_initiator_set(backend, remote_qps, entry.negotiated_depth)
            {
                connect_err = Some(format!(
                    "rank {} kv initiator connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
        }
        if let Some(reason) = connect_err {
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Kv,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Kv,
                detail: reason,
            });
        }

        // Construct every `RemoteArenaEngine` BEFORE sending `Commit` to any rank so any local
        // engine configuration error triggers Phase 2 `Abort` on every rank with zero commits.
        let mut built_engines = Vec::with_capacity(staged.len());
        let mut engine_err = None;
        for entry in &mut staged {
            let backend = entry.kv_backend.take().expect("validated kv backend");
            match RemoteArenaEngine::new(backend, engine_config) {
                Ok(engine) => built_engines.push(engine),
                Err(err) => {
                    engine_err = Some(format!(
                        "rank {} kv RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            }
        }
        if let Some(reason) = engine_err {
            drop(built_engines);
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Kv,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Kv,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut committed_peers = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter().zip(built_engines);
        while let Some((mut entry, engine)) = iter.next() {
            if let Err(err) = Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Kv)
            {
                let failed_peer = entry.peer;
                let reason = format!("rank {} Commit(Kv) failed: {err}", failed_peer.rank);
                let remaining: Vec<_> = iter.map(|(s, _e)| s).collect();
                drop(attached);
                drop(engine);
                drop(entry);
                committed_peers.push(failed_peer);
                if let Err(release_err) = self.rollback_partial_start_commit(
                    remaining,
                    &committed_peers,
                    RemoteArenaOwner::Kv,
                    &reason,
                ) {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Kv,
                        %release_err,
                        "Spark KV release after Commit(Kv) failure incomplete; arenas may stay committed"
                    );
                }
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Kv,
                    detail: reason,
                });
            }
            committed_peers.push(entry.peer);
            attached.push(AttachedKvRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                rkey: entry.rkey,
                rdma_device: entry.rdma_device,
                rdma_port: entry.rdma_port,
                gid_index: entry.gid_index,
                mtu: entry.mtu,
                negotiated_depth: entry.negotiated_depth,
                engine,
            });
        }
        Ok(attached)
    }

    fn commit_engram_fill_phase2(
        &self,
        mut staged: Vec<StagedStartRank<D::Backend>>,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramFillRank<D::Backend>>, RemoteArenaControlError> {
        let mut connect_err = None;
        for entry in &mut staged {
            let Some(remote_qps) = entry.remote_qps.engram_fill.as_deref() else {
                connect_err = Some(format!(
                    "rank {} missing engram_fill responder QP descriptors",
                    entry.peer.rank
                ));
                break;
            };
            let Some(backend) = entry.fill_backend.as_mut() else {
                connect_err = Some(format!(
                    "rank {} missing local engram_fill initiator backend",
                    entry.peer.rank
                ));
                break;
            };
            if let Err(err) =
                self.driver
                    .connect_initiator_set(backend, remote_qps, entry.negotiated_depth)
            {
                connect_err = Some(format!(
                    "rank {} engram_fill initiator connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
        }
        if let Some(reason) = connect_err {
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Engram,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut built_engines = Vec::with_capacity(staged.len());
        let mut engine_err = None;
        for entry in &mut staged {
            let backend = entry.fill_backend.take().expect("validated fill backend");
            match RemoteArenaEngine::new(backend, engine_config) {
                Ok(engine) => built_engines.push(engine),
                Err(err) => {
                    engine_err = Some(format!(
                        "rank {} engram_fill RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            }
        }
        if let Some(reason) = engine_err {
            drop(built_engines);
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Engram,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut committed_peers = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter().zip(built_engines);
        while let Some((mut entry, engine)) = iter.next() {
            if let Err(err) =
                Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Engram)
            {
                let failed_peer = entry.peer;
                let reason = format!("rank {} Commit(Engram/Fill) failed: {err}", failed_peer.rank);
                let remaining: Vec<_> = iter.map(|(s, _e)| s).collect();
                drop(attached);
                drop(engine);
                drop(entry);
                committed_peers.push(failed_peer);
                if let Err(release_err) = self.rollback_partial_start_commit(
                    remaining,
                    &committed_peers,
                    RemoteArenaOwner::Engram,
                    &reason,
                ) {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Engram,
                        %release_err,
                        "Spark Engram release after Commit(Engram/Fill) failure incomplete; arenas may stay committed"
                    );
                }
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Engram,
                    detail: reason,
                });
            }
            committed_peers.push(entry.peer);
            attached.push(AttachedEngramFillRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                fill_rkey: entry.rkey,
                mr_generation: entry.mr_generation,
                engine,
            });
        }
        Ok(attached)
    }

    fn commit_engram_serving_phase2(
        &self,
        mut staged: Vec<StagedStartRank<D::Backend>>,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramServingRank<D::Backend>>, RemoteArenaControlError> {
        let mut connect_err = None;
        for entry in &mut staged {
            let Some(dec_qps) = entry.remote_qps.engram_decode.as_deref() else {
                connect_err = Some(format!(
                    "rank {} missing engram_decode responder QP descriptors",
                    entry.peer.rank
                ));
                break;
            };
            let Some(pre_qps) = entry.remote_qps.engram_prefill.as_deref() else {
                connect_err = Some(format!(
                    "rank {} missing engram_prefill responder QP descriptors",
                    entry.peer.rank
                ));
                break;
            };
            let Some(dec_backend) = entry.decode_backend.as_mut() else {
                connect_err = Some(format!(
                    "rank {} missing local engram_decode backend",
                    entry.peer.rank
                ));
                break;
            };
            let Some(pre_backend) = entry.prefill_backend.as_mut() else {
                connect_err = Some(format!(
                    "rank {} missing local engram_prefill backend",
                    entry.peer.rank
                ));
                break;
            };
            if let Err(err) =
                self.driver
                    .connect_initiator_set(dec_backend, dec_qps, entry.negotiated_depth)
            {
                connect_err = Some(format!(
                    "rank {} engram_decode initiator connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
            if let Err(err) =
                self.driver
                    .connect_initiator_set(pre_backend, pre_qps, entry.negotiated_depth)
            {
                connect_err = Some(format!(
                    "rank {} engram_prefill initiator connect failed: {err}",
                    entry.peer.rank
                ));
                break;
            }
        }
        if let Some(reason) = connect_err {
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Engram,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut built_engines = Vec::with_capacity(staged.len());
        let mut engine_err = None;
        for entry in &mut staged {
            let dec_backend = entry.decode_backend.take().expect("validated decode backend");
            let pre_backend = entry
                .prefill_backend
                .take()
                .expect("validated prefill backend");
            let dec_engine = match RemoteArenaEngine::new(dec_backend, engine_config) {
                Ok(e) => e,
                Err(err) => {
                    engine_err = Some(format!(
                        "rank {} engram_decode RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            };
            let pre_engine = match RemoteArenaEngine::new(pre_backend, engine_config) {
                Ok(e) => e,
                Err(err) => {
                    drop(dec_engine);
                    engine_err = Some(format!(
                        "rank {} engram_prefill RemoteArenaEngine::new failed: {err}",
                        entry.peer.rank
                    ));
                    break;
                }
            };
            built_engines.push((dec_engine, pre_engine));
        }
        if let Some(reason) = engine_err {
            drop(built_engines);
            Self::abort_start_ranks_until(
                staged,
                RemoteArenaOwner::Engram,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut committed_peers = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter().zip(built_engines);
        while let Some((mut entry, (decode_engine, prefill_engine))) = iter.next() {
            if let Err(err) =
                Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Engram)
            {
                let failed_peer = entry.peer;
                let reason =
                    format!("rank {} Commit(Engram/Serving) failed: {err}", failed_peer.rank);
                let remaining: Vec<_> = iter.map(|(s, _e)| s).collect();
                drop(attached);
                drop(decode_engine);
                drop(prefill_engine);
                drop(entry);
                committed_peers.push(failed_peer);
                if let Err(release_err) = self.rollback_partial_start_commit(
                    remaining,
                    &committed_peers,
                    RemoteArenaOwner::Engram,
                    &reason,
                ) {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Engram,
                        %release_err,
                        "Spark Engram release after Commit(Engram/Serving) failure incomplete; arenas may stay committed"
                    );
                }
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Engram,
                    detail: reason,
                });
            }
            committed_peers.push(entry.peer);
            attached.push(AttachedEngramServingRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                serving_rkey: entry.rkey,
                mr_generation: entry.mr_generation,
                decode_engine,
                prefill_engine,
            });
        }
        Ok(attached)
    }

    fn send_commit(
        stream: &mut TcpStream,
        peer: SparkControlPeer,
        owner: RemoteArenaOwner,
    ) -> Result<(), RemoteArenaControlError> {
        write_len_frame(
            stream,
            &RemoteArenaControlRequest::Commit {
                worker_session_id: peer.worker_session_id,
                owner,
            },
        )?;
        match read_len_frame::<RemoteArenaControlResponse>(stream)? {
            RemoteArenaControlResponse::Committed {
                worker_session_id,
                rank,
                owner: resp_owner,
            } if worker_session_id == peer.worker_session_id
                && rank == peer.rank
                && resp_owner == owner =>
            {
                Ok(())
            }
            other => Err(RemoteArenaControlError::UnexpectedResponse(format!(
                "rank {} Commit({owner:?}) reply: {other:?}",
                peer.rank
            ))),
        }
    }

    /// Runs uncommitted `Abort`s and committed `RemoteArenaRelease`s concurrently under ONE
    /// absolute end-to-end cleanup deadline (`Instant::now() + self.rollback_deadline()`).
    fn rollback_partial_start_commit(
        &self,
        remaining: Vec<StagedStartRank<D::Backend>>,
        committed_peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        reason: &str,
    ) -> Result<(), RemoteArenaControlError> {
        let deadline = Instant::now() + self.rollback_deadline();
        std::thread::scope(|scope| {
            let abort_handle = scope.spawn(|| {
                Self::abort_start_ranks_until(remaining, owner, reason, deadline);
            });
            let release_res = self.release_owner_until(committed_peers, owner, reason, deadline);
            let _ = abort_handle.join();
            release_res
        })
    }

    /// Runs uncommitted `CommitServing` `Abort`s and committed `RemoteArenaRelease`s concurrently
    /// under ONE absolute end-to-end cleanup deadline (`Instant::now() + self.rollback_deadline()`).
    fn rollback_partial_serving_commit(
        &self,
        remaining: Vec<StagedServingTransition<D::Backend>>,
        committed_peers: &[SparkControlPeer],
        reason: &str,
    ) -> Result<(), RemoteArenaControlError> {
        let deadline = Instant::now() + self.rollback_deadline();
        std::thread::scope(|scope| {
            let abort_handle = scope.spawn(|| {
                Self::abort_serving_transitions_until(remaining, reason, deadline);
            });
            let release_res = self.release_owner_until(
                committed_peers,
                RemoteArenaOwner::Engram,
                reason,
                deadline,
            );
            let _ = abort_handle.join();
            release_res
        })
    }

    fn abort_start_ranks_until(
        staged: Vec<StagedStartRank<D::Backend>>,
        owner: RemoteArenaOwner,
        reason: &str,
        deadline: Instant,
    ) {
        if staged.is_empty() {
            return;
        }
        std::thread::scope(|scope| {
            for mut entry in staged {
                scope.spawn(move || {
                    let _ = write_len_frame_until(
                        &mut entry.stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: entry.peer.worker_session_id,
                            owner,
                            reason: reason.to_owned(),
                        },
                        deadline,
                    );
                    let _: Result<RemoteArenaControlResponse, _> =
                        read_len_frame_until(&mut entry.stream, deadline);
                });
            }
        });
    }

    fn abort_serving_transitions_until(
        staged: Vec<StagedServingTransition<D::Backend>>,
        reason: &str,
        deadline: Instant,
    ) {
        if staged.is_empty() {
            return;
        }
        std::thread::scope(|scope| {
            for mut entry in staged {
                scope.spawn(move || {
                    let _ = write_len_frame_until(
                        &mut entry.stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: entry.peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: reason.to_owned(),
                        },
                        deadline,
                    );
                    let _: Result<RemoteArenaControlResponse, _> =
                        read_len_frame_until(&mut entry.stream, deadline);
                });
            }
        });
    }
}

enum Phase1RankResult<B> {
    Staged(StagedStartRank<B>),
    Failed {
        rank: usize,
        refusal: RemoteArenaRefusal,
    },
}

struct StagedStartRank<B> {
    peer: SparkControlPeer,
    stream: TcpStream,
    reported_rank: usize,
    reported_owner: RemoteArenaOwner,
    arena_bytes: u64,
    registration_bytes: u64,
    rkey: u32,
    mr_generation: u64,
    rdma_device: String,
    rdma_port: u32,
    gid_index: u32,
    mtu: u32,
    negotiated_depth: u32,
    remote_qps: ReadyQpSets,
    kv_backend: Option<B>,
    fill_backend: Option<B>,
    decode_backend: Option<B>,
    prefill_backend: Option<B>,
}

struct StagedServingTransition<B> {
    peer: SparkControlPeer,
    stream: TcpStream,
    arena_bytes: u64,
    registration_bytes: u64,
    serving_rkey: u32,
    mr_generation: u64,
    negotiated_depth: u32,
    remote_decode_qps: Vec<WireQpDesc>,
    remote_prefill_qps: Vec<WireQpDesc>,
    decode_backend: Option<B>,
    prefill_backend: Option<B>,
}

/// Deterministic in-memory RDMA control+data fabric for fast (<0.5 s) loopback integration tests
/// across both `cuteafd-transport` and `cuteafd-daemon` (available under `test` / `test-support`).
#[cfg(any(test, feature = "test-support"))]
pub mod test_fabric {
    use super::*;
    use crate::remote_arena::error::BackendPostError;
    use crate::remote_arena::lifecycle::RegisteredMr;
    use cuteafd_ffi::remote_arena::{
        CuteafdRemoteArenaOp, CuteafdRemoteArenaWc, RemoteArenaOpcode,
        CUTEAFD_REMOTE_ARENA_WC_SUCCESS, CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
    };
    use cuteafd_ffi::thp_arena::ThpArenaError;
    use std::collections::{HashMap, VecDeque};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// Synthetic Linux THP system probe allowing instant `ThpHostArena` allocation in CPU tests
    /// without requiring host hugepage pools.
    pub struct SyntheticThpSystem;

    impl ThpSystem for SyntheticThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok("always [madvise] never\n".into())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok(concat!(
                "MemTotal:       134217728 kB\n",
                "MemFree:        100000000 kB\n",
                "MemAvailable:   120000000 kB\n",
                "Inactive(file):   4000000 kB\n",
                "CommitLimit:    134217728 kB\n",
                "Committed_AS:     1000000 kB\n",
            )
            .into())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok("Node 0, zone Normal\n  pages free 20000000\n        low 2000\n        high 4000\n"
                .into())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(None)
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(&self, addr: usize, bytes: usize) -> Result<String, ThpArenaError> {
            let end = addr + bytes;
            let kib = bytes / 1024;
            Ok(format!(
                "{addr:x}-{end:x} rw-p 00000000 00:00 0\n\
                 Size:               {kib} kB\n\
                 KernelPageSize:        4 kB\n\
                 MMUPageSize:           4 kB\n\
                 Rss:                {kib} kB\n\
                 AnonHugePages:      {kib} kB\n\
                 VmFlags: rd wr mr mw me ac hg sd\n"
            ))
        }
        unsafe fn collapse_huge_pages(
            &self,
            _ptr: *mut c_void,
            _bytes: usize,
        ) -> Result<(), ThpArenaError> {
            Ok(())
        }
    }

    /// Always-refusing THP system (simulates THP `[never]` on one failing rank).
    pub struct RefusingThpSystem;

    impl ThpSystem for RefusingThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok("always madvise [never]\n".into())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            unreachable!()
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            unreachable!()
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            unreachable!()
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            unreachable!()
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            unreachable!()
        }
        unsafe fn collapse_huge_pages(
            &self,
            _ptr: *mut c_void,
            _bytes: usize,
        ) -> Result<(), ThpArenaError> {
            unreachable!()
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct LiveRegion {
        ptr: usize,
        bytes: usize,
        access: RemoteArenaAccess,
        rkey: u32,
        owner_rank: Option<usize>,
    }

    #[derive(Default)]
    struct FabricTables {
        /// Coordinator-side registered local regions (keyed by `region` ID).
        local_regions: HashMap<u32, LiveRegion>,
        /// Spark-side registered remote MRs (keyed by `rkey`), plus region->rkey index.
        remote_by_rkey: HashMap<u32, LiveRegion>,
        remote_region_to_rkey: HashMap<u32, u32>,
        /// History of responder registrations `(rank, access, rkey)`.
        responder_register_history: Vec<(usize, RemoteArenaAccess, u32)>,
        /// Deregistered responder rkeys recycled when `reuse_responder_rkeys` is enabled (N1 test).
        recycled_responder_rkeys: Vec<u32>,
        responder_deregister_count: usize,
        live_responder_qp_sets: usize,
    }

    /// Shared in-memory mock RDMA fabric executing real byte-level RDMA READ/WRITE between live
    /// coordinator host buffers and Spark `ThpHostArena` backings while enforcing MR access flags
    /// and rkey liveness.
    pub struct MockControlFabric {
        tables: Mutex<FabricTables>,
        next_region: AtomicU32,
        next_rkey: AtomicU32,
        next_qpn: AtomicU32,
        reuse_responder_rkeys: AtomicBool,
    }

    impl MockControlFabric {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                tables: Mutex::new(FabricTables::default()),
                next_region: AtomicU32::new(1),
                next_rkey: AtomicU32::new(0x10_000),
                next_qpn: AtomicU32::new(100),
                reuse_responder_rkeys: AtomicBool::new(false),
            })
        }

        /// Simulates an HCA that legally recycles a deregistered responder `rkey` value on the
        /// very next MR registration.
        pub fn set_reuse_responder_rkeys(&self, reuse: bool) {
            self.reuse_responder_rkeys.store(reuse, Ordering::Relaxed);
        }

        pub fn responder_driver(
            self: &Arc<Self>,
            rank: usize,
            refuse_thp: bool,
        ) -> Arc<MockResponderDriver> {
            Arc::new(MockResponderDriver {
                fabric: Arc::clone(self),
                rank,
                refuse_thp,
            })
        }

        pub fn initiator_driver(self: &Arc<Self>) -> Arc<MockInitiatorDriver> {
            Arc::new(MockInitiatorDriver {
                fabric: Arc::clone(self),
            })
        }

        pub fn live_remote_mr_count(&self) -> usize {
            self.tables.lock().unwrap().remote_by_rkey.len()
        }

        /// Waits (30 s hang guard) for `done`: loopback per-connection handler threads release
        /// their responder state after the peer closes, asynchronously to the test thread, so
        /// zero-leak checks wait for the release instead of racing it under load.
        pub fn settle(&self, done: impl Fn(&Self) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !done(self) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        pub fn live_local_mr_count(&self) -> usize {
            self.tables.lock().unwrap().local_regions.len()
        }

        pub fn live_responder_qp_sets(&self) -> usize {
            self.tables.lock().unwrap().live_responder_qp_sets
        }

        pub fn responder_deregister_count(&self) -> usize {
            self.tables.lock().unwrap().responder_deregister_count
        }

        pub fn responder_register_history(&self) -> Vec<(usize, RemoteArenaAccess, u32)> {
            self.tables
                .lock()
                .unwrap()
                .responder_register_history
                .clone()
        }

        /// Direct local-region registration helper for tests using raw backing pointers (e.g.
        /// mock KV device slices).
        ///
        /// # Safety
        /// `[ptr, ptr + bytes)` must stay valid until deregistered via `deregister_local_region`.
        pub unsafe fn register_local_raw(
            &self,
            ptr: *mut c_void,
            bytes: usize,
            access: RemoteArenaAccess,
        ) -> RegisteredMr {
            let region = self.next_region.fetch_add(1, Ordering::Relaxed);
            let rkey = self.next_rkey.fetch_add(1, Ordering::Relaxed);
            let lkey = rkey ^ 0x8000_0000;
            self.tables.lock().unwrap().local_regions.insert(
                region,
                LiveRegion {
                    ptr: ptr as usize,
                    bytes,
                    access,
                    rkey,
                    owner_rank: None,
                },
            );
            RegisteredMr {
                region,
                lkey,
                rkey,
                access,
            }
        }

        pub fn deregister_local_region(&self, region: u32) -> Result<(), RemoteArenaError> {
            if self
                .tables
                .lock()
                .unwrap()
                .local_regions
                .remove(&region)
                .is_none()
            {
                return Err(RemoteArenaError::DeregisterFailed {
                    detail: format!("local region {region} not registered"),
                });
            }
            Ok(())
        }

        fn mock_caps() -> CuteafdRemoteArenaCaps {
            CuteafdRemoteArenaCaps {
                max_qp_rd_atom: 16,
                max_qp_init_rd_atom: 16,
                max_qp_wr: 1024,
                max_cqe: 4096,
                active_mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                max_msg_sz: 64 * 1024 * 1024,
                max_mr_size: u64::MAX / 2,
            }
        }
    }

    pub struct MockResponderRegistrar {
        fabric: Arc<MockControlFabric>,
        rank: usize,
    }

    impl ArenaRegistrar for MockResponderRegistrar {
        unsafe fn register_host(
            &self,
            ptr: *mut c_void,
            bytes: usize,
            access: RemoteArenaAccess,
            _iova_zero: bool,
        ) -> Result<RegisteredMr, RemoteArenaError> {
            let region = self.fabric.next_region.fetch_add(1, Ordering::Relaxed);
            let mut tables = self.fabric.tables.lock().unwrap();
            let rkey = if self.fabric.reuse_responder_rkeys.load(Ordering::Relaxed) {
                tables
                    .recycled_responder_rkeys
                    .pop()
                    .unwrap_or_else(|| self.fabric.next_rkey.fetch_add(1, Ordering::Relaxed))
            } else {
                self.fabric.next_rkey.fetch_add(1, Ordering::Relaxed)
            };
            let lkey = rkey ^ 0x8000_0000;
            tables.remote_by_rkey.insert(
                rkey,
                LiveRegion {
                    ptr: ptr as usize,
                    bytes,
                    access,
                    rkey,
                    owner_rank: Some(self.rank),
                },
            );
            tables.remote_region_to_rkey.insert(region, rkey);
            tables
                .responder_register_history
                .push((self.rank, access, rkey));
            Ok(RegisteredMr {
                region,
                lkey,
                rkey,
                access,
            })
        }

        fn deregister(&self, region: u32) -> Result<(), RemoteArenaError> {
            let mut tables = self.fabric.tables.lock().unwrap();
            let Some(rkey) = tables.remote_region_to_rkey.remove(&region) else {
                return Err(RemoteArenaError::DeregisterFailed {
                    detail: format!("responder region {region} not registered"),
                });
            };
            tables.remote_by_rkey.remove(&rkey);
            tables.recycled_responder_rkeys.push(rkey);
            tables.responder_deregister_count += 1;
            Ok(())
        }
    }

    pub struct MockResponderQpSet {
        fabric: Arc<MockControlFabric>,
    }

    impl Drop for MockResponderQpSet {
        fn drop(&mut self) {
            let mut tables = self.fabric.tables.lock().unwrap();
            tables.live_responder_qp_sets = tables.live_responder_qp_sets.saturating_sub(1);
        }
    }

    pub struct MockResponderDriver {
        fabric: Arc<MockControlFabric>,
        rank: usize,
        refuse_thp: bool,
    }

    impl RemoteArenaResponderDriver for MockResponderDriver {
        type Registrar = MockResponderRegistrar;
        type QpSet = MockResponderQpSet;

        fn thp_system(&self) -> &dyn ThpSystem {
            if self.refuse_thp {
                &RefusingThpSystem
            } else {
                &SyntheticThpSystem
            }
        }

        fn open_for_stream(
            &self,
            _stream: &TcpStream,
        ) -> Result<ResponderEndpoint<Self::Registrar>, RemoteArenaError> {
            Ok(ResponderEndpoint {
                registrar: Arc::new(MockResponderRegistrar {
                    fabric: Arc::clone(&self.fabric),
                    rank: self.rank,
                }),
                rdma_device: format!("mlx5_mock_rank{}", self.rank),
                rdma_port: 1,
                gid_index: 3,
                caps: MockControlFabric::mock_caps(),
            })
        }

        fn create_and_connect_responder_set(
            &self,
            _endpoint: &ResponderEndpoint<Self::Registrar>,
            _label: &'static str,
            initiator_qps: &[WireQpDesc],
            _negotiated_depth: u32,
        ) -> Result<(Self::QpSet, Vec<WireQpDesc>), RemoteArenaError> {
            self.fabric.tables.lock().unwrap().live_responder_qp_sets += 1;
            let mut wire = Vec::with_capacity(initiator_qps.len());
            for _ in 0..initiator_qps.len() {
                let qpn = self.fabric.next_qpn.fetch_add(1, Ordering::Relaxed);
                wire.push(WireQpDesc {
                    qpn,
                    psn: qpn & 0x00ff_ffff,
                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                    cap: 16,
                    gid: [0; 16],
                    lid: 0,
                });
            }
            Ok((
                MockResponderQpSet {
                    fabric: Arc::clone(&self.fabric),
                },
                wire,
            ))
        }
    }

    pub struct MockInitiatorDriver {
        fabric: Arc<MockControlFabric>,
    }

    impl MockInitiatorDriver {
        pub fn fabric(&self) -> &Arc<MockControlFabric> {
            &self.fabric
        }
    }

    impl ArenaRegistrar for MockInitiatorDriver {
        unsafe fn register_host(
            &self,
            ptr: *mut c_void,
            bytes: usize,
            access: RemoteArenaAccess,
            _iova_zero: bool,
        ) -> Result<RegisteredMr, RemoteArenaError> {
            // SAFETY: caller upholds `[ptr, ptr+bytes)` lifetime until deregistered.
            Ok(unsafe { self.fabric.register_local_raw(ptr, bytes, access) })
        }

        fn deregister(&self, region: u32) -> Result<(), RemoteArenaError> {
            self.fabric.deregister_local_region(region)
        }
    }

    impl RemoteArenaInitiatorDriver for MockInitiatorDriver {
        type Backend = MockFabricBackend;

        fn caps(&self) -> CuteafdRemoteArenaCaps {
            MockControlFabric::mock_caps()
        }

        fn create_initiator_set(
            &self,
            qps: u32,
            window: u32,
        ) -> Result<(Self::Backend, Vec<WireQpDesc>), RemoteArenaError> {
            let mut qp_nums = Vec::with_capacity(qps as usize);
            let mut wire = Vec::with_capacity(qps as usize);
            for _ in 0..qps {
                let qpn = self.fabric.next_qpn.fetch_add(1, Ordering::Relaxed);
                qp_nums.push(qpn);
                wire.push(WireQpDesc {
                    qpn,
                    psn: qpn & 0x00ff_ffff,
                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                    cap: 16,
                    gid: [0; 16],
                    lid: 0,
                });
            }
            Ok((
                MockFabricBackend {
                    fabric: Arc::clone(&self.fabric),
                    qp_nums,
                    window_per_qp: window as usize,
                    max_msg_sz: MockControlFabric::mock_caps().max_msg_sz,
                    connected: false,
                    destroyed: false,
                    cq: VecDeque::new(),
                },
                wire,
            ))
        }

        fn connect_initiator_set(
            &self,
            backend: &mut Self::Backend,
            peers: &[WireQpDesc],
            _depth: u32,
        ) -> Result<(), RemoteArenaError> {
            if peers.len() != backend.qp_nums.len() {
                return Err(RemoteArenaError::InvalidArgument(
                    "peer QP count mismatch".into(),
                ));
            }
            backend.connected = true;
            Ok(())
        }
    }

    /// Live byte-copying `RemoteArenaBackend` over `MockControlFabric` enforcing remote MR rkey
    /// validity and access flags (`ENGRAM_FILL` vs `ENGRAM_SERVING` vs `KV_ARENA`).
    pub struct MockFabricBackend {
        fabric: Arc<MockControlFabric>,
        qp_nums: Vec<u32>,
        window_per_qp: usize,
        max_msg_sz: u32,
        connected: bool,
        destroyed: bool,
        cq: VecDeque<CuteafdRemoteArenaWc>,
    }

    impl RemoteArenaBackend for MockFabricBackend {
        fn num_qps(&self) -> usize {
            self.qp_nums.len()
        }

        fn qp_nums(&self) -> Vec<u32> {
            self.qp_nums.clone()
        }

        fn window_per_qp(&self) -> usize {
            self.window_per_qp
        }

        fn max_msg_sz(&self) -> u32 {
            self.max_msg_sz
        }

        fn post(
            &mut self,
            qp_idx: usize,
            opcode: RemoteArenaOpcode,
            ops: &[CuteafdRemoteArenaOp],
        ) -> Result<u32, BackendPostError> {
            if self.destroyed || !self.connected {
                return Err(BackendPostError {
                    posted: 0,
                    requested: ops.len() as u32,
                    detail: "MockFabricBackend QP set not connected or destroyed".into(),
                });
            }
            let qp_num = self.qp_nums[qp_idx];
            let tables = self.fabric.tables.lock().unwrap();
            for (idx, op) in ops.iter().enumerate() {
                let signaled = opcode == RemoteArenaOpcode::Read || (idx + 1 == ops.len());
                let Some(local) = tables.local_regions.get(&op.local_region).copied() else {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: 2, // IBV_WC_LOC_PROT_ERR
                        opcode: 0,
                        qp_num,
                        vendor_err: 0x11,
                    });
                    return Ok(ops.len() as u32);
                };
                let Some(remote) = tables.remote_by_rkey.get(&op.rkey).copied() else {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: 10, // IBV_WC_REM_ACCESS_ERR (stale/deregistered rkey)
                        opcode: 0,
                        qp_num,
                        vendor_err: 0x22,
                    });
                    return Ok(ops.len() as u32);
                };
                let access_ok = match opcode {
                    RemoteArenaOpcode::Read => {
                        local.access.has_local_write() && remote.access.has_remote_read()
                    }
                    RemoteArenaOpcode::Write => remote.access.has_remote_write(),
                };
                let l_start = op.local_offset as usize;
                let l_end = l_start.saturating_add(op.bytes as usize);
                let r_start = op.remote_offset as usize;
                let r_end = r_start.saturating_add(op.bytes as usize);
                if !access_ok || l_end > local.bytes || r_end > remote.bytes {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: 10, // IBV_WC_REM_ACCESS_ERR
                        opcode: 0,
                        qp_num,
                        vendor_err: 0x33,
                    });
                    return Ok(ops.len() as u32);
                }
                // SAFETY: both local and remote regions are live and bounds-checked above.
                unsafe {
                    let l_ptr = (local.ptr as *mut u8).add(l_start);
                    let r_ptr = (remote.ptr as *mut u8).add(r_start);
                    match opcode {
                        RemoteArenaOpcode::Read => {
                            std::ptr::copy_nonoverlapping(r_ptr, l_ptr, op.bytes as usize);
                        }
                        RemoteArenaOpcode::Write => {
                            std::ptr::copy_nonoverlapping(l_ptr, r_ptr, op.bytes as usize);
                        }
                    }
                }
                if signaled {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                        opcode: opcode.as_raw(),
                        qp_num,
                        vendor_err: 0,
                    });
                }
            }
            Ok(ops.len() as u32)
        }

        fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
            let mut n = 0usize;
            while n < out.len() {
                let Some(wc) = self.cq.pop_front() else {
                    break;
                };
                out[n] = wc;
                n += 1;
            }
            Ok(n)
        }

        fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
            let qp_num = self.qp_nums[qp_idx];
            self.cq.push_back(CuteafdRemoteArenaWc {
                wr_id: marker_wr_id,
                status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                opcode: 0,
                qp_num,
                vendor_err: 0,
            });
            Ok(())
        }

        fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
            self.destroyed = true;
            Ok(())
        }
    }

    /// Spawns a background loopback TCP listener multiplexing `b"RACT"` onto `host`, stopping
    /// cleanly when dropped.
    pub struct LoopbackSparkControlServer<D: RemoteArenaResponderDriver + 'static> {
        pub addr: SocketAddr,
        pub host: Arc<SparkRemoteArenaHost<D>>,
        stop: Arc<AtomicBool>,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl<D: RemoteArenaResponderDriver + 'static> LoopbackSparkControlServer<D> {
        pub fn spawn(host: Arc<SparkRemoteArenaHost<D>>) -> Self {
            Self::spawn_inner(host, false)
        }

        /// One outstanding RPC per rank: the HostTier integration tests complete
        /// each handshake (including release ACK) before opening the next one.
        /// Run the whole RPC on the rank's joined thread, with no dispatch delay
        /// or detached connection handler between release and retry.
        pub fn spawn_serial(host: Arc<SparkRemoteArenaHost<D>>) -> Self {
            Self::spawn_inner(host, true)
        }

        fn spawn_inner(host: Arc<SparkRemoteArenaHost<D>>, serial: bool) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("local_addr");
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let host_bg = Arc::clone(&host);
            let join = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if stop_bg.load(Ordering::Acquire) {
                                break;
                            }
                            if serial {
                                // Dedicated RemoteArena socket: serve_stream reads
                                // and validates its own magic; no timed discriminator.
                                let _ = host_bg.serve_stream(stream);
                            } else {
                                let h = Arc::clone(&host_bg);
                                std::thread::spawn(move || {
                                    if peek_is_remote_arena_control(&stream).unwrap_or(false) {
                                        let _ = h.serve_stream(stream);
                                    }
                                });
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                host,
                stop,
                join: Some(join),
            }
        }
    }

    impl<D: RemoteArenaResponderDriver + 'static> Drop for LoopbackSparkControlServer<D> {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            // Wake the blocking accept; the stop check prevents dispatching
            // a spurious handshake for this connection.
            let _ = TcpStream::connect(self.addr);
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_fabric::*;
    use super::*;

    use crate::remote_arena::engine::TransferOp;
    use crate::remote_arena::engram::{
        fill_spark_engram, spot_check_spark_engram, RegisteredHostBuffer, RegisteredRowCacheMr,
        RegisteredScratchPool, RemoteEngramLayerReader, SparkRankFillTarget,
        SparkRankServingTarget,
    };
    use crate::remote_arena::mock::thp_lifecycle_test_guard;
    use cuteafd_core::{
        remote_arena::{
            EngramColumnMap, ENGRAM_FP8_ROW_BYTES, OWNER_REMOTE_ARENA_KV,
            OWNER_REMOTE_ARENA_REGISTRATION, REMOTE_ARENA_THP_BYTES,
        },
        DType,
    };
    use cuteafd_ffi::memory_ledger;
    use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
    use cuteafd_ffi::thp_arena::unregistered_thp_bytes;
    use cuteafd_loader::formats::mapped_table::{
        row_cache::RowCache, ReadPriority, TableStats,
    };
    use cuteafd_loader::{EngramTable, MappedTable, RowFormat, SparkEngramReader};

    #[test]
    fn blocking_control_socket_classifies_timeout_without_retrying_io() {
        use std::io::Error;
        for source in [
            #[cfg(target_os = "linux")]
            // Linux EAGAIN is os error 11, as seen in #537. Keep the actual errno.
            Error::from_raw_os_error(11),
            Error::from(ErrorKind::WouldBlock),
            Error::from(ErrorKind::TimedOut),
        ] {
            let kind = source.kind();
            let errno = source.raw_os_error();
            let err = RemoteArenaControlError::blocking_socket_io("read frame payload", source);
            assert!(err.is_timeout());
            assert!(err.to_string().contains("timed out during read frame payload"));
            assert!(matches!(err, RemoteArenaControlError::SocketTimeout { source, .. }
                if source.kind() == kind && source.raw_os_error() == errno));
        }
        for kind in [
            ErrorKind::UnexpectedEof,
            ErrorKind::ConnectionReset,
            ErrorKind::BrokenPipe,
        ] {
            let err =
                RemoteArenaControlError::blocking_socket_io("read frame payload", Error::from(kind));
            assert!(!err.is_timeout());
            assert!(matches!(err, RemoteArenaControlError::Io(source) if source.kind() == kind));
        }
        // An unqualified WouldBlock is not necessarily a timed blocking socket.
        let err = RemoteArenaControlError::from(Error::from(ErrorKind::WouldBlock));
        assert!(!err.is_timeout());
    }

    fn build_synthetic_fp8_engram_table(
        dir: &std::path::Path,
        name: &str,
        rows: u64,
        seed: u8,
    ) -> EngramTable {
        let weight_path = dir.join(format!("{name}.w.bin"));
        let scale_path = dir.join(format!("{name}.s.bin"));
        let mut weights = vec![0u8; rows as usize * 256];
        let mut scales = vec![0u8; rows as usize * 8];
        for r in 0..rows as usize {
            let w_off = r * 256;
            for j in 0..256 {
                weights[w_off + j] =
                    seed.wrapping_add((r as u8).wrapping_mul(31)).wrapping_add(j as u8);
            }
            let s_off = r * 8;
            for j in 0..8 {
                scales[s_off + j] = (seed ^ ((r >> 2) as u8)).wrapping_add(j as u8 * 17);
            }
        }
        std::fs::write(&weight_path, &weights).unwrap();
        std::fs::write(&scale_path, &scales).unwrap();
        // SAFETY: temp files in `dir` outlive the returned `EngramTable`.
        let wm = unsafe {
            MappedTable::single(&weight_path, 0, rows, RowFormat::of(DType::U8, 256).unwrap())
                .unwrap()
        };
        let sm = unsafe {
            MappedTable::single(&scale_path, 0, rows, RowFormat::of(DType::U8, 8).unwrap())
                .unwrap()
        };
        EngramTable::new(wm, sm).unwrap()
    }

    #[test]
    fn peek_multiplexes_remote_arena_magic_without_consuming_legacy_json() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // 1. Legacy JSON stream starting with `{` returns false immediately and preserves every byte.
        let legacy_client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(b"{\"kind\":\"worker_selection_start\"}\n")
                .unwrap();
        });
        let (mut srv, _) = listener.accept().unwrap();
        assert!(!peek_is_remote_arena_control(&srv).unwrap());
        let mut line = String::new();
        srv.read_to_string(&mut line).unwrap();
        assert_eq!(line, "{\"kind\":\"worker_selection_start\"}\n");
        legacy_client.join().unwrap();

        // 2. `b"RACT"` stream returns true and leaves magic intact for `serve_stream`.
        let ract_client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
            s.write_all(b"tail").unwrap();
        });
        let (mut srv2, _) = listener.accept().unwrap();
        assert!(peek_is_remote_arena_control(&srv2).unwrap());
        let mut all = Vec::new();
        srv2.read_to_end(&mut all).unwrap();
        assert_eq!(all, b"RACTtail");
        ract_client.join().unwrap();
    }

    #[test]
    fn two_phase_kv_commit_retains_arenas_and_partial_refusal_aborts_with_zero_leaks() {
        let _guard = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);

        // --- Part A: 1 of 3 ranks refuses THP -> Abort sent to other 2 ranks -> 0 leaks! ---
        {
            let fabric = MockControlFabric::new();
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                1000,
                fabric.responder_driver(0, false),
                None,
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                1001,
                fabric.responder_driver(1, false),
                None,
            )));
            let s2 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                2,
                1002,
                fabric.responder_driver(2, true), // Refuses THP!
                None,
            )));

            let client = RemoteArenaClusterClient::new(fabric.initiator_driver())
                .with_timeout(Duration::from_secs(30));
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 1000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 1001,
                },
                SparkControlPeer {
                    rank: 2,
                    addr: s2.addr,
                    worker_session_id: 1002,
                },
            ];

            let err = client
                .attach_kv(&peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .err()
                .expect("1 refusing rank must abort entire cluster");
            assert!(matches!(
                err,
                RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Kv,
                    ..
                }
            ));

            // Ranks 0 and 1 must have aborted cleanly: 0 live MRs, 0 live responder QPs, 0 leaked bytes!
            assert!(!s0.host.has_committed_kv());
            assert!(!s1.host.has_committed_kv());
            assert!(!s2.host.has_committed_kv());
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
            assert_eq!(fabric.responder_deregister_count(), 2);
            assert_eq!(unregistered_thp_bytes(), 0);
            assert_eq!(
                memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
                pinned_before,
                "aborted two-phase allocation must leave zero bytes in memory_ledger"
            );
        }

        // --- Part B: all 2 ranks succeed -> Commit retains arenas + named ledger owners + RDMA roundtrip! ---
        {
            let fabric = MockControlFabric::new();
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                2000,
                fabric.responder_driver(0, false),
                None,
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                2001,
                fabric.responder_driver(1, false),
                None,
            )));
            let initiator = fabric.initiator_driver();
            let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
                .with_timeout(Duration::from_secs(30));

            // Wrong worker_session_id is rejected before any allocation happens!
            let bad_peers = vec![SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 9999,
            }];
            assert!(client
                .attach_kv(&bad_peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .is_err());
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);

            // Real session IDs commit cleanly.
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 2000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 2001,
                },
            ];
            let mut attached = client
                .attach_kv(&peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .expect("all healthy ranks must commit");
            assert_eq!(attached.len(), 2);
            assert!(s0.host.has_committed_kv());
            assert!(s1.host.has_committed_kv());
            assert_eq!(fabric.live_remote_mr_count(), 2);
            assert_eq!(fabric.live_responder_qp_sets(), 2);

            // Verify memory_ledger carries BOTH `remote-arena/kv` and `remote-arena/registration`!
            let snap = memory_ledger::snapshot();
            let pinned_owners = snap.by_owner(memory_ledger::Space::Pinned, -1);
            let kv_owner_bytes = pinned_owners.get(OWNER_REMOTE_ARENA_KV).copied().unwrap_or(0);
            let reg_owner_bytes = pinned_owners
                .get(OWNER_REMOTE_ARENA_REGISTRATION)
                .copied()
                .unwrap_or(0);
            assert!(kv_owner_bytes >= 2 * REMOTE_ARENA_THP_BYTES);
            assert!(reg_owner_bytes > 0);

            // Byte-exact RDMA WRITE -> RDMA READ roundtrip over committed KV arenas!
            let mut buf = RegisteredHostBuffer::allocate_and_register(8192, Arc::clone(&initiator))
                .unwrap();
            for (i, b) in buf.as_mut_slice()[..4096].iter_mut().enumerate() {
                *b = ((i * 73 + 11) & 0xff) as u8;
            }
            for rank in &mut attached {
                let w = rank
                    .engine
                    .submit(
                        RemoteArenaOpcode::Write,
                        vec![TransferOp {
                            local_region: buf.region(),
                            local_offset: 0,
                            remote_offset: 4096,
                            rkey: rank.rkey,
                            bytes: 4096,
                        }],
                        None,
                    )
                    .unwrap();
                assert!(rank.engine.wait(w, Duration::from_secs(1)).unwrap());

                buf.as_mut_slice()[4096..8192].fill(0);
                let r = rank
                    .engine
                    .submit(
                        RemoteArenaOpcode::Read,
                        vec![TransferOp {
                            local_region: buf.region(),
                            local_offset: 4096,
                            remote_offset: 4096,
                            rkey: rank.rkey,
                            bytes: 4096,
                        }],
                        None,
                    )
                    .unwrap();
                assert!(rank.engine.wait(r, Duration::from_secs(1)).unwrap());
                assert_eq!(&buf.as_slice()[..4096], &buf.as_slice()[4096..8192]);
            }

            drop(buf);
            drop(attached);
            drop(s0);
            drop(s1);
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            assert_eq!(fabric.live_local_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
            assert_eq!(
                memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
                pinned_before
            );
        }
    }

    #[test]
    fn engram_sparknest_push_and_coordinator_rdma_write_full_lifecycles() {
        let _guard = thp_lifecycle_test_guard();
        let tmp = tempfile::tempdir().unwrap();
        // 2 layers * 2,500 FP8 rows (264 B/row) across 2 ranks -> fits comfortably inside 2 MiB/rank.
        let col_rows = 1250u64;
        let layer_cols = [col_rows, col_rows];
        let rows_per_layer = col_rows * layer_cols.len() as u64;
        let t0 = build_synthetic_fp8_engram_table(tmp.path(), "layer0", rows_per_layer, 0x11);
        let t1 = build_synthetic_fp8_engram_table(tmp.path(), "layer1", rows_per_layer, 0x57);
        let col_map = Arc::new(
            EngramColumnMap::from_layer_columns(
                &[&layer_cols[..], &layer_cols[..]],
                ENGRAM_FP8_ROW_BYTES,
                2,
            )
            .unwrap(),
        );
        let rank_bytes = col_map.per_rank_arena_bytes() as usize;
        assert_eq!(rank_bytes, REMOTE_ARENA_THP_BYTES);

        // === Path 1: SparkNestPush (zero ENGRAM_FILL MR, direct REMOTE_READ-only ENGRAM_SERVING) ===
        {
            let fabric = MockControlFabric::new();
            let mut prepop = [
                ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )
                .unwrap(),
                ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )
                .unwrap(),
            ];
            let tables = [&t0, &t1];
            for col in col_map.all_columns() {
                let dst_start = col.remote_base_offset as usize;
                let dst_len = col.byte_len as usize;
                tables[col.layer]
                    .pack_row_range(
                        col.row_start,
                        col.row_count as usize,
                        &mut prepop[col.rank].as_mut_slice()[dst_start..dst_start + dst_len],
                        false,
                    )
                    .unwrap();
            }
            let [p0, p1] = prepop;
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                3000,
                fabric.responder_driver(0, false),
                Some(p0),
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                3001,
                fabric.responder_driver(1, false),
                Some(p1),
            )));
            let initiator = fabric.initiator_driver();
            let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
                .with_timeout(Duration::from_secs(30));
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 3000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 3001,
                },
            ];

            let mut serving = client
                .attach_engram_serving_pushed(&peers, rank_bytes, EngineConfig::default())
                .expect("SparkNestPush must commit directly as ENGRAM_SERVING");
            assert_eq!(serving.len(), 2);
            // Zero ENGRAM_FILL MRs registered — every registration was ENGRAM_SERVING (REMOTE_READ only)!
            let hist = fabric.responder_register_history();
            assert_eq!(hist.len(), 2);
            assert!(hist
                .iter()
                .all(|(_, access, _)| *access == RemoteArenaAccess::ENGRAM_SERVING));

            // 1,024-row per-column spot-check passes byte-exact!
            let mut readback = RegisteredHostBuffer::allocate_and_register(
                1024 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&initiator),
            )
            .unwrap();
            {
                let mut targets: Vec<_> = serving
                    .iter_mut()
                    .map(|r| SparkRankServingTarget {
                        engine: &mut r.prefill_engine,
                        serving_rkey: r.serving_rkey,
                    })
                    .collect();
                let report = spot_check_spark_engram(
                    &[&t0, &t1],
                    &col_map,
                    &mut targets,
                    &mut readback,
                    Duration::from_secs(30),
                )
                .unwrap();
                assert_eq!(report.tables_dropped_cached, 2);
                assert!(report.rows_checked >= 2048);
            }
            drop(readback);

            // Wire RemoteEngramLayerReader and verify byte-exact cached + uncached reads!
            let serving_rkeys: Vec<u32> = serving.iter().map(|r| r.serving_rkey).collect();
            let mut decode_engines = Vec::new();
            let mut prefill_engines = Vec::new();
            for r in serving {
                decode_engines.push(Arc::new(Mutex::new(r.decode_engine)));
                prefill_engines.push(Arc::new(Mutex::new(r.prefill_engine)));
            }
            let cache = RowCache::new(
                ENGRAM_FP8_ROW_BYTES,
                [128, 128],
                Arc::new(TableStats::default()),
            )
            .unwrap();
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(&cache), Arc::clone(&initiator)).unwrap(),
            );
            let scratch =
                RegisteredScratchPool::new(2, 64 * ENGRAM_FP8_ROW_BYTES, Arc::clone(&initiator))
                    .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&col_map),
                cache_mr,
                serving_rkeys,
                decode_engines,
                prefill_engines,
                scratch,
                Duration::from_secs(30),
            )
            .unwrap();
            let sample_rows = [0u64, 17, 1249, 1250, 2499];
            let mut read_handle = reader
                .start_read(&[], &[], None, &sample_rows, ReadPriority::Decode)
                .unwrap();
            read_handle.finish().unwrap();
            let mut expected = vec![0u8; sample_rows.len() * ENGRAM_FP8_ROW_BYTES];
            t0.pack_rows(&sample_rows, &mut expected).unwrap();
            for (i, exp_row) in expected.chunks_exact(ENGRAM_FP8_ROW_BYTES).enumerate() {
                assert_eq!(read_handle.uncached_row(i), exp_row);
            }
        }

        // === Path 2: CoordinatorRdmaWrite (ENGRAM_FILL -> fill_spark_engram -> EngramFillComplete -> ENGRAM_SERVING) ===
        {
            let fabric = MockControlFabric::new();
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                4000,
                fabric.responder_driver(0, false),
                None,
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                4001,
                fabric.responder_driver(1, false),
                None,
            )));
            let initiator = fabric.initiator_driver();
            let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
                .with_timeout(Duration::from_secs(30));
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 4000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 4001,
                },
            ];

            // Phase A: allocate ENGRAM_FILL + fill QP sets.
            let mut fill_ranks = client
                .attach_engram_fill(&peers, rank_bytes, EngineConfig::default())
                .expect("CoordinatorRdmaWrite Phase A must commit ENGRAM_FILL");
            let fill_generations: Vec<u64> = fill_ranks.iter().map(|r| r.mr_generation).collect();

            // Run real `fill_spark_engram` into Spark THP arenas.
            let mut staging = RegisteredHostBuffer::allocate_and_register(
                512 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&initiator),
            )
            .unwrap();
            {
                let mut targets: Vec<_> = fill_ranks
                    .iter_mut()
                    .map(|r| SparkRankFillTarget {
                        engine: &mut r.engine,
                        fill_rkey: r.fill_rkey,
                    })
                    .collect();
                let fill_report = fill_spark_engram(
                    &[&t0, &t1],
                    &col_map,
                    &mut targets,
                    &mut staging,
                    Duration::from_secs(30),
                )
                .unwrap();
                assert_eq!(fill_report.total_rows, 2 * rows_per_layer);
            }
            drop(staging);
            // Drop initiator fill QP sets before EngramFillComplete.
            drop(fill_ranks);

            // Phase B: EngramFillComplete -> deregister ENGRAM_FILL -> register REMOTE_READ-only ENGRAM_SERVING.
            let mut serving = client
                .finish_engram_fill_and_attach_serving(
                    &peers,
                    rank_bytes,
                    &fill_generations,
                    EngineConfig::default(),
                )
                .expect("EngramFillComplete must swap to fresh REMOTE_READ-only ENGRAM_SERVING");
            assert_eq!(serving.len(), 2);
            for (idx, r) in serving.iter().enumerate() {
                assert!(
                    r.mr_generation > fill_generations[idx],
                    "serving mr_generation must strictly advance past fill mr_generation"
                );
            }
            assert_eq!(fabric.responder_deregister_count(), 2);
            assert_eq!(fabric.live_remote_mr_count(), 2);

            // Verify 1,024-row spot-check passes byte-exact over new serving_rkeys!
            let mut readback = RegisteredHostBuffer::allocate_and_register(
                1024 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&initiator),
            )
            .unwrap();
            {
                let mut targets: Vec<_> = serving
                    .iter_mut()
                    .map(|r| SparkRankServingTarget {
                        engine: &mut r.prefill_engine,
                        serving_rkey: r.serving_rkey,
                    })
                    .collect();
                let spot = spot_check_spark_engram(
                    &[&t0, &t1],
                    &col_map,
                    &mut targets,
                    &mut readback,
                    Duration::from_secs(30),
                )
                .unwrap();
                assert_eq!(spot.tables_dropped_cached, 2);
            }

            // Attempting an RDMA WRITE to the read-only serving_rkey MUST fail closed!
            let r0_serving_rkey = serving[0].serving_rkey;
            let write_tid = serving[0]
                .decode_engine
                .submit(
                    RemoteArenaOpcode::Write,
                    vec![TransferOp {
                        local_region: readback.region(),
                        local_offset: 0,
                        remote_offset: 0,
                        rkey: r0_serving_rkey,
                        bytes: 64,
                    }],
                    None,
                )
                .unwrap();
            let err = serving[0]
                .decode_engine
                .wait(write_tid, Duration::from_secs(1))
                .expect_err("RDMA_WRITE against REMOTE_READ-only ENGRAM_SERVING must fail");
            assert!(matches!(err, RemoteArenaError::CompletionError { .. }));

            drop(readback);
            drop(serving);
            drop(s0);
            drop(s1);
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            assert_eq!(fabric.live_local_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
        }
    }

    fn dummy_wire_qps(count: usize) -> Vec<WireQpDesc> {
        (0..count)
            .map(|i| WireQpDesc {
                qpn: 500 + i as u32,
                psn: i as u32,
                mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                cap: 16,
                gid: [0; 16],
                lid: 0,
            })
            .collect()
    }

    /// Review #1298 I1: overlapping `RemoteArenaStart` requests for the same owner MUST be
    /// serialized by an `InProgress` slot reservation so a second concurrent start is refused
    /// while the first is in progress AND after the first commits, and cleared cleanly on abort.
    #[test]
    fn concurrent_start_for_same_owner_is_rejected_while_in_progress_and_after_commit() {
        let _guard = thp_lifecycle_test_guard();
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);

        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8100,
            fabric.responder_driver(0, false),
            None,
        )));
        let peer0 = SparkControlPeer {
            rank: 0,
            addr: s0.addr,
            worker_session_id: 8100,
        };
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));

        // Open Client 1 manually and hold the KV slot in `OwnerSlot::InProgress` after Phase 1.
        let mut c1 = TcpStream::connect(s0.addr).unwrap();
        configure_control_stream(&c1, Duration::from_secs(30)).unwrap();
        c1.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
        write_len_frame(
            &mut c1,
            &RemoteArenaControlRequest::RemoteArenaStart {
                protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                worker_session_id: 8100,
                expected_rank: 0,
                owner: RemoteArenaOwner::Kv,
                arena_bytes: REMOTE_ARENA_THP_BYTES as u64,
                engram_mode: None,
                initiator_caps: initiator.caps().into(),
                qp_sets: RequestedQpSets {
                    kv: Some(dummy_wire_qps(REMOTE_ARENA_DEFAULT_QPS as usize)),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        let ready: RemoteArenaControlResponse = read_len_frame(&mut c1).unwrap();
        assert!(matches!(
            ready,
            RemoteArenaControlResponse::RemoteArenaReady {
                owner: RemoteArenaOwner::Kv,
                ..
            }
        ));
        assert!(!s0.host.has_committed_kv());

        // Client 2 arrives concurrently while Client 1 is still in Phase 2 -> MUST be refused!
        let err = client
            .attach_kv(&[peer0], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .err()
            .expect("concurrent RemoteArenaStart while InProgress must be refused");
        assert!(
            err.to_string().contains("already in progress"),
            "unexpected error: {err}"
        );

        // Abort Client 1 -> reservation guard clears `InProgress -> Empty`, zero leaks!
        write_len_frame(
            &mut c1,
            &RemoteArenaControlRequest::Abort {
                worker_session_id: 8100,
                owner: RemoteArenaOwner::Kv,
                reason: "test abort clears InProgress".into(),
            },
        )
        .unwrap();
        let aborted: RemoteArenaControlResponse = read_len_frame(&mut c1).unwrap();
        assert!(matches!(
            aborted,
            RemoteArenaControlResponse::Aborted {
                owner: RemoteArenaOwner::Kv,
                ..
            }
        ));
        drop(c1);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // Now Client 2 succeeds cleanly and commits KV.
        let attached = client
            .attach_kv(&[peer0], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .expect("start after abort must succeed once InProgress is cleared");
        assert!(s0.host.has_committed_kv());
        assert_eq!(fabric.live_remote_mr_count(), 1);
        assert_eq!(fabric.live_responder_qp_sets(), 1);

        // Client 3 arrives after Commit -> MUST be refused without clobbering Client 2!
        let dup_err = client
            .attach_kv(&[peer0], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .err()
            .expect("duplicate RemoteArenaStart after Commit must be refused");
        assert!(
            dup_err.to_string().contains("already committed"),
            "unexpected error: {dup_err}"
        );
        assert!(s0.host.has_committed_kv());
        assert_eq!(fabric.live_remote_mr_count(), 1);
        assert_eq!(fabric.live_responder_qp_sets(), 1);

        drop(attached);
        drop(s0);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );
    }

    /// Review #1298 I2: aborting a `SparkNestPush` handshake (or releasing a committed pushed
    /// slot) deregisters the MR and restores `prepopulated_engram` untouched so retry succeeds!
    #[test]
    fn sparknest_push_abort_and_release_preserve_prepopulated_engram_for_retry() {
        let _guard = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);

        let fabric = MockControlFabric::new();
        let rank_bytes = REMOTE_ARENA_THP_BYTES;
        let mut p0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        let mut p1 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        // Fill distinctive byte patterns so we prove the preserved arena is byte-identical.
        let pattern0: Vec<u8> = (0..4096).map(|i| ((i * 37 + 5) & 0xff) as u8).collect();
        let pattern1: Vec<u8> = (0..4096).map(|i| ((i * 53 + 9) & 0xff) as u8).collect();
        p0.as_mut_slice()[..4096].copy_from_slice(&pattern0);
        p1.as_mut_slice()[..4096].copy_from_slice(&pattern1);

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8200,
            fabric.responder_driver(0, false),
            Some(p0),
        )));
        // Rank 1 initially lacks prepopulated_engram -> forces Phase 2 Abort on Rank 0!
        let s1_missing = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            8201,
            fabric.responder_driver(1, false),
            None,
        )));

        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));
        let failing_peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 8200,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1_missing.addr,
                worker_session_id: 8201,
            },
        ];

        let err = client
            .attach_engram_serving_pushed(&failing_peers, rank_bytes, EngineConfig::default())
            .err()
            .expect("missing pushed arena on rank 1 must abort rank 0");
        assert!(matches!(
            err,
            RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                ..
            }
        ));
        // Rank 0 MUST still retain its prepopulated_engram with MR deregistered & reg ledger retired!
        assert!(!s0.host.has_committed_engram());
        assert!(
            s0.host.has_prepopulated_engram(),
            "SparkNestPush abort must restore prepopulated_engram"
        );
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(fabric.responder_deregister_count(), 1);
        assert_eq!(
            memory_ledger::snapshot()
                .by_owner(memory_ledger::Space::Pinned, -1)
                .get(OWNER_REMOTE_ARENA_REGISTRATION)
                .copied()
                .unwrap_or(0),
            0,
            "aborted SparkNestPush MR must retire registration ledger bytes"
        );
        drop(s1_missing);

        // Retry with healthy Rank 1 -> MUST succeed and serve byte-exact Rank 0 data!
        let s1_ok = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            8202,
            fabric.responder_driver(1, false),
            Some(p1),
        )));
        let ok_peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 8200,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1_ok.addr,
                worker_session_id: 8202,
            },
        ];
        let mut serving = client
            .attach_engram_serving_pushed(&ok_peers, rank_bytes, EngineConfig::default())
            .expect("retry after SparkNestPush abort must succeed");
        assert!(s0.host.has_committed_engram());
        assert!(s1_ok.host.has_committed_engram());

        // Read back 4096 bytes from Rank 0 and verify pushed content survived the abort intact!
        let mut read_buf =
            RegisteredHostBuffer::allocate_and_register(4096, Arc::clone(&initiator)).unwrap();
        let r0_rkey = serving[0].serving_rkey;
        let tid = serving[0]
            .decode_engine
            .submit(
                RemoteArenaOpcode::Read,
                vec![TransferOp {
                    local_region: read_buf.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: r0_rkey,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        assert!(serving[0]
            .decode_engine
            .wait(tid, Duration::from_secs(1))
            .unwrap());
        assert_eq!(read_buf.as_slice(), &pattern0[..]);

        // Also test post-commit `RemoteArenaRelease` on SparkNestPush restores prepopulated_engram!
        drop(serving);
        client
            .release_owner(&ok_peers, RemoteArenaOwner::Engram, "test release pushed")
            .expect("release_owner must succeed");
        assert!(!s0.host.has_committed_engram());
        assert!(!s1_ok.host.has_committed_engram());
        assert!(s0.host.has_prepopulated_engram());
        assert!(s1_ok.host.has_prepopulated_engram());
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // Second retry after post-commit release ALSO succeeds with intact data!
        let mut serving2 = client
            .attach_engram_serving_pushed(&ok_peers, rank_bytes, EngineConfig::default())
            .expect("retry after post-commit release of SparkNestPush must succeed");
        read_buf.as_mut_slice().fill(0);
        let r1_rkey = serving2[1].serving_rkey;
        let tid2 = serving2[1]
            .prefill_engine
            .submit(
                RemoteArenaOpcode::Read,
                vec![TransferOp {
                    local_region: read_buf.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: r1_rkey,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        assert!(serving2[1]
            .prefill_engine
            .wait(tid2, Duration::from_secs(1))
            .unwrap());
        assert_eq!(read_buf.as_slice(), &pattern1[..]);

        drop(read_buf);
        drop(serving2);
        drop(s0);
        drop(s1_ok);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );
    }

    /// Review #1298 I10: if rank `i` fails during Phase 2 `Commit` after ranks `0..i` already
    /// committed, coordinator sends `RemoteArenaRelease` to ranks `0..i` and `Abort` to `i+1..`
    /// so zero Spark arenas leak and a subsequent retry succeeds cleanly.
    #[test]
    fn partial_commit_failure_releases_already_committed_ranks_with_zero_leaks() {
        let _guard = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);

        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8300,
            fabric.responder_driver(0, false),
            None,
        )));
        let s2 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            2,
            8302,
            fabric.responder_driver(2, false),
            None,
        )));

        // Faulty rank 1: accepts Phase 1 (`RemoteArenaStart` -> `RemoteArenaReady`) cleanly, then
        // fails Phase 2 (`Commit` -> `Error`) AFTER rank 0 has already committed!
        let fault_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fault_addr = fault_listener.local_addr().unwrap();
        let fault_thread = std::thread::spawn(move || {
            // Connection 1: RemoteArenaStart -> Ready -> Commit -> Error.
            if let Ok((mut stream, _)) = fault_listener.accept() {
                let mut magic = [0u8; 4];
                if stream.read_exact(&mut magic).is_ok() {
                    if let Ok(RemoteArenaControlRequest::RemoteArenaStart {
                        worker_session_id,
                        expected_rank,
                        owner,
                        arena_bytes,
                        qp_sets,
                        ..
                    }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                    {
                        let n_qps = qp_sets.kv.as_ref().map_or(1, Vec::len);
                        let _ = write_len_frame(
                            &mut stream,
                            &RemoteArenaControlResponse::RemoteArenaReady {
                                worker_session_id,
                                rank: expected_rank,
                                owner,
                                arena_bytes,
                                registration_bytes: 4096,
                                rkey: 0xdead_0001,
                                mr_generation: 1,
                                rdma_device: "mlx5_fault".into(),
                                rdma_port: 1,
                                gid_index: 3,
                                mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                caps: WireArenaCaps {
                                    max_qp_rd_atom: 16,
                                    max_qp_init_rd_atom: 16,
                                    max_qp_wr: 1024,
                                    max_cqe: 4096,
                                    active_mtu:
                                        cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                    max_msg_sz: 64 * 1024 * 1024,
                                    max_mr_size: u64::MAX / 2,
                                },
                                negotiated_depth: 16,
                                qp_sets: ReadyQpSets {
                                    kv: Some(dummy_wire_qps(n_qps)),
                                    ..Default::default()
                                },
                            },
                        );
                        // Read Commit and reply Error!
                        let _: Result<RemoteArenaControlRequest, _> = read_len_frame(&mut stream);
                        let _ = write_len_frame(
                            &mut stream,
                            &RemoteArenaControlResponse::Error {
                                message: "simulated Phase 2 Commit failure on rank 1".into(),
                            },
                        );
                    }
                }
            }
            // Connection 2: best-effort RemoteArenaRelease from rollback -> ack cleanly.
            if let Ok((mut stream, _)) = fault_listener.accept() {
                let mut magic = [0u8; 4];
                if stream.read_exact(&mut magic).is_ok() {
                    if let Ok(RemoteArenaControlRequest::RemoteArenaRelease {
                        worker_session_id,
                        expected_rank,
                        owner,
                        ..
                    }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                    {
                        let _ = write_len_frame(
                            &mut stream,
                            &RemoteArenaControlResponse::RemoteArenaReleaseAck {
                                worker_session_id,
                                rank: expected_rank,
                                owner,
                                was_committed: false,
                            },
                        );
                    }
                }
            }
        });

        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));
        let peers_with_fault = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 8300,
            },
            SparkControlPeer {
                rank: 1,
                addr: fault_addr,
                worker_session_id: 8301,
            },
            SparkControlPeer {
                rank: 2,
                addr: s2.addr,
                worker_session_id: 8302,
            },
        ];

        let err = client
            .attach_kv(&peers_with_fault, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .err()
            .expect("Phase 2 Commit failure on rank 1 must abort entire cluster");
        assert!(err.to_string().contains("Commit(Kv) failed"), "{err}");
        fault_thread.join().unwrap();

        // Rank 0 (which HAD committed!) MUST have been released via RemoteArenaRelease, and Rank 2
        // MUST have been aborted via Phase 2 Abort -> ZERO leaks on every real Spark rank!
        assert!(!s0.host.has_committed_kv(), "rank 0 must be released after partial commit failure");
        assert!(!s2.host.has_committed_kv(), "rank 2 must be aborted after partial commit failure");
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );

        // Retry with healthy rank 1 -> succeeds cleanly without "already committed"!
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            8301,
            fabric.responder_driver(1, false),
            None,
        )));
        let healthy_peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 8300,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 8301,
            },
            SparkControlPeer {
                rank: 2,
                addr: s2.addr,
                worker_session_id: 8302,
            },
        ];
        let attached = client
            .attach_kv(&healthy_peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .expect("retry after partial-commit rollback must succeed cleanly");
        assert_eq!(attached.len(), 3);
        assert!(s0.host.has_committed_kv());
        assert!(s1.host.has_committed_kv());
        assert!(s2.host.has_committed_kv());

        drop(attached);
        drop(s0);
        drop(s1);
        drop(s2);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );
    }

    /// Review #1298 I11: a stray or duplicate `EngramFillComplete` against a `SparkNestPush` or
    /// already-serving Engram slot MUST return `Error` while leaving the committed serving slot,
    /// its rkey, its MR, and its live QPs completely intact.
    #[test]
    fn engram_fill_complete_rejects_already_serving_slot_without_destroying_it() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let rank_bytes = REMOTE_ARENA_THP_BYTES;
        let mut p0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        let expected: Vec<u8> = (0..4096).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        p0.as_mut_slice()[..4096].copy_from_slice(&expected);

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8400,
            fabric.responder_driver(0, false),
            Some(p0),
        )));
        let peer0 = SparkControlPeer {
            rank: 0,
            addr: s0.addr,
            worker_session_id: 8400,
        };
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));

        let mut serving = client
            .attach_engram_serving_pushed(&[peer0], rank_bytes, EngineConfig::default())
            .expect("SparkNestPush attach must succeed");
        let rkey_before = serving[0].serving_rkey;
        let mr_count_before = fabric.live_remote_mr_count();
        let qp_count_before = fabric.live_responder_qp_sets();
        let dereg_before = fabric.responder_deregister_count();

        // Send a stray `EngramFillComplete` against the live SparkNestPush serving slot.
        let err = client
            .finish_engram_fill_and_attach_serving(
                &[peer0],
                rank_bytes,
                &[serving[0].mr_generation],
                EngineConfig::default(),
            )
            .err()
            .expect("stray EngramFillComplete against Serving slot must fail");
        assert!(
            err.to_string().contains("already in Serving state"),
            "unexpected error: {err}"
        );

        // Live serving slot, rkey, MR, and QPs MUST remain completely intact!
        assert!(s0.host.has_committed_engram());
        assert_eq!(s0.host.committed_engram_rkey(), Some(rkey_before));
        assert_eq!(fabric.live_remote_mr_count(), mr_count_before);
        assert_eq!(fabric.live_responder_qp_sets(), qp_count_before);
        assert_eq!(fabric.responder_deregister_count(), dereg_before);

        // Verify live serving reads still return byte-exact Engram data using the original rkey!
        let buf =
            RegisteredHostBuffer::allocate_and_register(4096, Arc::clone(&initiator)).unwrap();
        let tid = serving[0]
            .decode_engine
            .submit(
                RemoteArenaOpcode::Read,
                vec![TransferOp {
                    local_region: buf.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: rkey_before,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        assert!(serving[0]
            .decode_engine
            .wait(tid, Duration::from_secs(1))
            .unwrap());
        assert_eq!(buf.as_slice(), &expected[..]);

        drop(buf);
        drop(serving);
        drop(s0);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
    }

    /// Review #1298 N1: if an HCA legally reuses the exact same `rkey` integer after deregistering
    /// `ENGRAM_FILL` and registering `ENGRAM_SERVING`, `finish_engram_fill_and_attach_serving`
    /// MUST succeed rather than falsely aborting and destroying the filled Engram arena.
    #[test]
    fn engram_fill_complete_allows_hca_rkey_reuse_after_deregister() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        fabric.set_reuse_responder_rkeys(true);

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8500,
            fabric.responder_driver(0, false),
            None,
        )));
        let peer0 = SparkControlPeer {
            rank: 0,
            addr: s0.addr,
            worker_session_id: 8500,
        };
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));

        let fill = client
            .attach_engram_fill(&[peer0], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .expect("attach_engram_fill must succeed");
        let fill_rkey = fill[0].fill_rkey;
        let fill_gen = fill[0].mr_generation;
        drop(fill);

        let serving = client
            .finish_engram_fill_and_attach_serving(
                &[peer0],
                REMOTE_ARENA_THP_BYTES,
                &[fill_gen],
                EngineConfig::default(),
            )
            .expect("HCA rkey reuse after MR deregistration must succeed");
        assert_eq!(
            serving[0].serving_rkey, fill_rkey,
            "mock HCA recycled the exact rkey value"
        );
        assert!(serving[0].mr_generation > fill_gen);
        assert_eq!(fabric.responder_deregister_count(), 1);
        assert_eq!(fabric.live_remote_mr_count(), 1);

        drop(serving);
        drop(s0);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
    }

    /// Review #1301 I5 & #1714 Nit: bumping `REMOTE_ARENA_CONTROL_VERSION` to 3 MUST fail closed
    /// up front on stale v1 and v2 requests across `Start`, `EngramFillComplete`, and
    /// `RemoteArenaRelease`, and omitting required `discard_prepopulated` must fail JSON decode.
    #[test]
    fn protocol_version_3_rejects_stale_v1_v2_requests_and_missing_discard_prepopulated() {
        assert_eq!(REMOTE_ARENA_CONTROL_VERSION, 3);
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8600,
            fabric.responder_driver(0, false),
            None,
        )));

        for stale_version in [1u32, 2u32] {
            let stale_requests = [
                RemoteArenaControlRequest::RemoteArenaStart {
                    protocol_version: stale_version,
                    worker_session_id: 8600,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::Kv,
                    arena_bytes: REMOTE_ARENA_THP_BYTES as u64,
                    engram_mode: None,
                    initiator_caps: WireArenaCaps::from(fabric.initiator_driver().caps()),
                    qp_sets: RequestedQpSets::default(),
                },
                RemoteArenaControlRequest::EngramFillComplete {
                    protocol_version: stale_version,
                    worker_session_id: 8600,
                    expected_rank: 0,
                    initiator_caps: WireArenaCaps::from(fabric.initiator_driver().caps()),
                    engram_decode: Vec::new(),
                    engram_prefill: Vec::new(),
                },
                RemoteArenaControlRequest::RemoteArenaRelease {
                    protocol_version: stale_version,
                    worker_session_id: 8600,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::Kv,
                    reason: format!("v{stale_version} release probe"),
                    discard_prepopulated: false,
                },
            ];

            for req in stale_requests {
                let mut stream = TcpStream::connect(s0.addr).unwrap();
                configure_control_stream(&stream, Duration::from_secs(30)).unwrap();
                stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
                write_len_frame(&mut stream, &req).unwrap();
                match read_len_frame::<RemoteArenaControlResponse>(&mut stream).unwrap() {
                    RemoteArenaControlResponse::Error { message } => {
                        assert!(
                            message.contains(&format!(
                                "protocol version mismatch: expected 3, got {stale_version}"
                            )),
                            "unexpected version mismatch message: {message}"
                        );
                    }
                    other => panic!(
                        "expected Error response for v{stale_version} request, got {other:?}"
                    ),
                }
            }
        }

        // Verify `discard_prepopulated` is strictly required (no `#[serde(default)]` compat shim).
        let legacy_release_json = serde_json::json!({
            "type": "remote_arena_release",
            "protocol_version": REMOTE_ARENA_CONTROL_VERSION,
            "worker_session_id": 8600u64,
            "expected_rank": 0usize,
            "owner": "engram",
            "reason": "missing discard_prepopulated"
        });
        assert!(
            serde_json::from_value::<RemoteArenaControlRequest>(legacy_release_json).is_err(),
            "RemoteArenaRelease without required discard_prepopulated must fail deserialization"
        );
        drop(s0);
    }

    /// Review #1301 I6: `mr_generation == 0` (explicit OR omitted in wire JSON) MUST be rejected
    /// outright on both `RemoteArenaReady` and `EngramServingReady`, and `previous_mr_generations`
    /// containing `0` MUST be rejected without bypassing the monotonicity guard.
    #[test]
    fn mr_generation_zero_or_omitted_fails_closed_for_serving_and_start() {
        let fabric = MockControlFabric::new();
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));

        // 1. `previous_mr_generations = &[0]` fails closed immediately before network I/O.
        let dummy_peer = SparkControlPeer {
            rank: 0,
            addr: "127.0.0.1:1".parse().unwrap(),
            worker_session_id: 8700,
        };
        let err = client
            .finish_engram_fill_and_attach_serving(
                &[dummy_peer],
                REMOTE_ARENA_THP_BYTES,
                &[0],
                EngineConfig::default(),
            )
            .err()
            .expect("previous_mr_generations containing 0 must fail closed");
        assert!(
            err.to_string().contains("invalid mr_generation 0"),
            "unexpected error: {err}"
        );

        // Helper spawning a one-shot mock responder that writes a raw JSON frame (so we can omit
        // `mr_generation` entirely on the wire) and records whether the client sent `Abort`.
        let run_raw_response = |raw_json: String| -> (SocketAddr, std::thread::JoinHandle<bool>) {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(30)).unwrap();
                let mut magic = [0u8; 4];
                stream.read_exact(&mut magic).unwrap();
                assert_eq!(magic, REMOTE_ARENA_CONTROL_MAGIC);
                let _req: RemoteArenaControlRequest = read_len_frame(&mut stream).unwrap();
                let payload = raw_json.into_bytes();
                stream
                    .write_all(&(payload.len() as u32).to_be_bytes())
                    .unwrap();
                stream.write_all(&payload).unwrap();
                stream.flush().unwrap();
                matches!(
                    read_len_frame::<RemoteArenaControlRequest>(&mut stream),
                    Ok(RemoteArenaControlRequest::Abort { .. })
                )
            });
            (addr, handle)
        };

        // 2. Omitted `mr_generation` AND explicit `mr_generation: 0` on `EngramServingReady`.
        for raw_serving_json in [
            serde_json::json!({
                "type": "engram_serving_ready",
                "worker_session_id": 8701,
                "rank": 0,
                "serving_rkey": 42,
                "registration_bytes": 4096,
                "rdma_device": "mlx5_mock",
                "rdma_port": 1,
                "gid_index": 3,
                "mtu": 4096,
                "caps": WireArenaCaps::from(initiator.caps()),
                "negotiated_depth": 1,
                "engram_decode": [],
                "engram_prefill": []
            })
            .to_string(),
            serde_json::json!({
                "type": "engram_serving_ready",
                "worker_session_id": 8701,
                "rank": 0,
                "serving_rkey": 42,
                "mr_generation": 0,
                "registration_bytes": 4096,
                "rdma_device": "mlx5_mock",
                "rdma_port": 1,
                "gid_index": 3,
                "mtu": 4096,
                "caps": WireArenaCaps::from(initiator.caps()),
                "negotiated_depth": 1,
                "engram_decode": [],
                "engram_prefill": []
            })
            .to_string(),
        ] {
            let (addr, server) = run_raw_response(raw_serving_json);
            let peer = SparkControlPeer {
                rank: 0,
                addr,
                worker_session_id: 8701,
            };
            let err = client
                .finish_engram_fill_and_attach_serving(
                    &[peer],
                    REMOTE_ARENA_THP_BYTES,
                    &[1],
                    EngineConfig::default(),
                )
                .err()
                .expect("zero/omitted mr_generation on EngramServingReady must fail closed");
            assert!(
                err.to_string().contains("invalid mr_generation 0"),
                "unexpected error: {err}"
            );
            assert!(server.join().unwrap(), "client must send Abort on invalid mr_generation");
        }

        // 3. Omitted `mr_generation` on `RemoteArenaReady` also fails closed and sends `Abort`.
        let raw_start_json = serde_json::json!({
            "type": "remote_arena_ready",
            "worker_session_id": 8702,
            "rank": 0,
            "owner": "kv",
            "arena_bytes": REMOTE_ARENA_THP_BYTES,
            "registration_bytes": 4096,
            "rkey": 99,
            "rdma_device": "mlx5_mock",
            "rdma_port": 1,
            "gid_index": 3,
            "mtu": 4096,
            "caps": WireArenaCaps::from(initiator.caps()),
            "negotiated_depth": 1,
            "qp_sets": ReadyQpSets::default()
        })
        .to_string();
        let (addr, server) = run_raw_response(raw_start_json);
        let peer = SparkControlPeer {
            rank: 0,
            addr,
            worker_session_id: 8702,
        };
        let err = client
            .attach_kv(&[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .err()
            .expect("omitted mr_generation on RemoteArenaReady must fail closed");
        assert!(
            err.to_string().contains("invalid mr_generation 0"),
            "unexpected error: {err}"
        );
        assert!(server.join().unwrap(), "client must send Abort on invalid mr_generation");
    }

    /// Review #1301 I8: `release_owner` MUST retry on the typed `OwnerInProgress` response variant
    /// up to its time-based deadline (waiting past the old 200 ms fixed cap), fail cleanly when
    /// the deadline expires, and NEVER retry on arbitrary `Error` text containing `"in progress"`.
    #[test]
    fn release_owner_retries_typed_owner_in_progress_until_deadline_and_never_matches_error_strings(
    ) {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8800,
            fabric.responder_driver(0, false),
            None,
        )));
        let peer0 = SparkControlPeer {
            rank: 0,
            addr: s0.addr,
            worker_session_id: 8800,
        };
        let initiator = fabric.initiator_driver();

        // 1. Hold KV slot in `OwnerSlot::InProgress` for 320 ms (> old 200 ms budget), then commit.
        //    Concurrent `release_owner` with 2 s deadline MUST wait on typed `OwnerInProgress` and
        //    release the newly committed arena cleanly with zero leaks!
        let (backend, wire_qps) = initiator
            .create_initiator_set(REMOTE_ARENA_DEFAULT_QPS, REMOTE_ARENA_DEFAULT_WINDOW)
            .unwrap();
        let mut holder = TcpStream::connect(s0.addr).unwrap();
        configure_control_stream(&holder, Duration::from_secs(30)).unwrap();
        holder.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
        write_len_frame(
            &mut holder,
            &RemoteArenaControlRequest::RemoteArenaStart {
                protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                worker_session_id: 8800,
                expected_rank: 0,
                owner: RemoteArenaOwner::Kv,
                arena_bytes: REMOTE_ARENA_THP_BYTES as u64,
                engram_mode: None,
                initiator_caps: WireArenaCaps::from(initiator.caps()),
                qp_sets: RequestedQpSets {
                    kv: Some(wire_qps),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert!(matches!(
            read_len_frame::<RemoteArenaControlResponse>(&mut holder).unwrap(),
            RemoteArenaControlResponse::RemoteArenaReady { .. }
        ));

        // Direct one-shot probe verifies responder emits typed `OwnerInProgress` (not `Error`).
        {
            let mut probe = TcpStream::connect(s0.addr).unwrap();
            configure_control_stream(&probe, Duration::from_secs(30)).unwrap();
            probe.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
            write_len_frame(
                &mut probe,
                &RemoteArenaControlRequest::RemoteArenaRelease {
                    protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                    worker_session_id: 8800,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::Kv,
                    reason: "typed variant check".into(),
                    discard_prepopulated: false,
                },
            )
            .unwrap();
            assert_eq!(
                read_len_frame::<RemoteArenaControlResponse>(&mut probe).unwrap(),
                RemoteArenaControlResponse::OwnerInProgress {
                    worker_session_id: 8800,
                    rank: 0,
                    owner: RemoteArenaOwner::Kv,
                }
            );
        }

        // First verify bounded deadline expires cleanly while holder remains `InProgress`.
        let short_client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30))
            .with_release_in_progress_deadline(Duration::from_millis(120));
        let start_short = Instant::now();
        let short_err = short_client
            .release_owner(&[peer0], RemoteArenaOwner::Kv, "short deadline probe")
            .err()
            .expect("release_owner must time out once release_in_progress_deadline elapses");
        assert!(
            short_err.to_string().contains("timed out waiting for in-progress handshake"),
            "unexpected timeout error: {short_err}"
        );
        assert!(
            // Far below the 30 s control timeout; the slack only absorbs descheduling.
            start_short.elapsed() >= Duration::from_millis(100)
                && start_short.elapsed() < Duration::from_secs(10),
            "elapsed {:?} should track bounded 120 ms deadline",
            start_short.elapsed()
        );

        // Now release after 320 ms (> old 200 ms budget) via a background thread completing Commit.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(320));
            write_len_frame(
                &mut holder,
                &RemoteArenaControlRequest::Commit {
                    worker_session_id: 8800,
                    owner: RemoteArenaOwner::Kv,
                },
            )
            .unwrap();
            let _ = read_len_frame::<RemoteArenaControlResponse>(&mut holder).unwrap();
            drop(backend);
        });

        let wait_client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));
        let start_wait = Instant::now();
        wait_client
            .release_owner(&[peer0], RemoteArenaOwner::Kv, "wait past 200ms")
            .expect("release_owner must wait past 320 ms and release committed KV slot");
        releaser.join().unwrap();
        assert!(
            start_wait.elapsed() >= Duration::from_millis(280),
            "release_owner returned too early: {:?}",
            start_wait.elapsed()
        );
        assert!(!s0.host.has_committed_kv());
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);

        // 2. Arbitrary `Error { message: "... in progress ..." }` MUST NOT be retried!
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let err_addr = listener.local_addr().unwrap();
        let accepts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let accepts_bg = Arc::clone(&accepts);
        let err_server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            accepts_bg.fetch_add(1, Ordering::AcqRel);
            configure_control_stream(&stream, Duration::from_secs(30)).unwrap();
            let mut magic = [0u8; 4];
            stream.read_exact(&mut magic).unwrap();
            let _req: RemoteArenaControlRequest = read_len_frame(&mut stream).unwrap();
            write_len_frame(
                &mut stream,
                &RemoteArenaControlResponse::Error {
                    message: "fatal hardware fault in progress".into(),
                },
            )
            .unwrap();
        });
        let err_peer = SparkControlPeer {
            rank: 0,
            addr: err_addr,
            worker_session_id: 8801,
        };
        let err = wait_client
            .release_owner(&[err_peer], RemoteArenaOwner::Kv, "no string retry")
            .err()
            .expect("Error response must fail immediately without retrying");
        assert!(err.to_string().contains("fatal hardware fault in progress"), "{err}");
        err_server.join().unwrap();
        assert_eq!(
            accepts.load(Ordering::Acquire),
            1,
            "release_owner must never retry on untyped Error text matching"
        );
        drop(s0);
    }

    /// Review #1305 Finding 2: `release_owner_with_deadline` MUST enforce ONE single absolute
    /// wall-clock deadline end-to-end across connect, write, response header/payload reads,
    /// slow-drip reads, and multiple peers in parallel (never separate per-op or per-rank timers).
    #[test]
    fn release_owner_with_deadline_enforces_single_end_to_end_budget_across_slow_multi_phase_peers()
    {
        use std::sync::atomic::AtomicBool;

        let fabric = MockControlFabric::new();
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(60));
        let stop = Arc::new(AtomicBool::new(false));

        let wait_until_stopped = |flag: &Arc<AtomicBool>| {
            let max_wait = Instant::now() + Duration::from_secs(60);
            while !flag.load(Ordering::Acquire) && Instant::now() < max_wait {
                std::thread::sleep(Duration::from_millis(10));
            }
        };

        // Timings are 8x the original 250 ms design so a descheduled thread under parallel gates
        // stays inside the slack between one budget and the per-op alternatives.
        // Peer 0: reads request, waits 640 ms, sends 4-byte length=64, then drips 1 byte every
        // 480 ms (>9.6 s total if SO_RCVTIMEO reset per read!).
        let l0 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let stop0 = Arc::clone(&stop);
        let t0 = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = l0.accept() {
                let _ = configure_control_stream(&stream, Duration::from_secs(30));
                let mut magic = [0u8; 4];
                let _ = stream.read_exact(&mut magic);
                let _: Result<RemoteArenaControlRequest, _> = read_len_frame(&mut stream);
                std::thread::sleep(Duration::from_millis(640));
                if stream.write_all(&64u32.to_be_bytes()).is_ok() {
                    for _ in 0..20 {
                        if stop0.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(480));
                        if stream.write_all(&[b' ']).is_err() {
                            break;
                        }
                    }
                }
                wait_until_stopped(&stop0);
            }
        });

        // Peer 1: reads request, waits 1.5 s, sends 4-byte length=64, then stalls before payload
        // (would take 1.5 s + 2 s = 3.5 s+ if header & payload got separate timeouts).
        let l1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let stop1 = Arc::clone(&stop);
        let t1 = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = l1.accept() {
                let _ = configure_control_stream(&stream, Duration::from_secs(30));
                let mut magic = [0u8; 4];
                let _ = stream.read_exact(&mut magic);
                let _: Result<RemoteArenaControlRequest, _> = read_len_frame(&mut stream);
                std::thread::sleep(Duration::from_millis(1500));
                let _ = stream.write_all(&64u32.to_be_bytes());
                wait_until_stopped(&stop1);
            }
        });

        // Peer 2: accepts and hangs silently without ever replying.
        let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a2 = l2.local_addr().unwrap();
        let stop2 = Arc::clone(&stop);
        let t2 = std::thread::spawn(move || {
            if let Ok((_stream, _)) = l2.accept() {
                wait_until_stopped(&stop2);
            }
        });

        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: a0,
                worker_session_id: 8900,
            },
            SparkControlPeer {
                rank: 1,
                addr: a1,
                worker_session_id: 8901,
            },
            SparkControlPeer {
                rank: 2,
                addr: a2,
                worker_session_id: 8902,
            },
        ];

        let budget = Duration::from_secs(2);
        let started = Instant::now();
        let err = client
            .release_owner_with_deadline(&peers, RemoteArenaOwner::Kv, "e2e deadline test", budget)
            .err()
            .expect("3 hung/slow peers must time out under end-to-end deadline");
        let elapsed = started.elapsed();
        stop.store(true, Ordering::Release);
        t0.join().unwrap();
        t1.join().unwrap();
        t2.join().unwrap();

        let msg = err.to_string();
        assert!(msg.contains("rank 0"), "missing rank 0 error: {msg}");
        assert!(msg.contains("rank 1"), "missing rank 1 error: {msg}");
        assert!(msg.contains("rank 2"), "missing rank 2 error: {msg}");
        assert!(
            elapsed >= budget - Duration::from_millis(50) && elapsed < Duration::from_millis(3400),
            "3 slow/multi-phase peers must finish within one {budget:?} end-to-end budget (elapsed={elapsed:?})"
        );
    }

    // Observe the absolute deadline and outcome at the actual framed read, not
    // at its caller. Filter by each fixture's addresses so concurrently running
    // control tests cannot contribute records.
    #[derive(Debug, Clone, Copy)]
    struct DeadlineRead {
        peer: SocketAddr,
        deadline: Instant,
        started: Instant,
        timed_out: bool,
        ok: bool,
    }

    static DEADLINE_READS: Mutex<Option<([SocketAddr; 3], Vec<DeadlineRead>)>> = Mutex::new(None);

    pub(super) fn record_deadline_read<T>(
        stream: &TcpStream,
        deadline: Instant,
        started: Instant,
        result: &Result<T, RemoteArenaControlError>,
    ) {
        let Ok(peer) = stream.peer_addr() else { return };
        let mut observation = DEADLINE_READS.lock().unwrap();
        if let Some((peers, reads)) = observation.as_mut() {
            if peers.contains(&peer) {
                reads.push(DeadlineRead {
                    peer,
                    deadline,
                    started,
                    timed_out: matches!(result, Err(err) if err.is_timeout()),
                    ok: result.is_ok(),
                });
            }
        }
    }

    struct DeadlineReadGuard;
    impl DeadlineReadGuard {
        fn start(peers: [SocketAddr; 3]) -> Self {
            assert!(DEADLINE_READS.lock().unwrap().replace((peers, vec![])).is_none());
            Self
        }

        fn assert_shared_deadline(&self, started: Instant, budget: Duration) {
            let (peers, reads) = DEADLINE_READS.lock().unwrap().as_ref().unwrap().clone();
            assert_eq!(reads.len(), 3, "one cleanup read per rank: {reads:?}");
            let deadline = reads[0].deadline;
            assert!(deadline >= started + budget, "{reads:?}");
            for (rank, peer) in peers.iter().enumerate() {
                let read = reads.iter().find(|r| &r.peer == peer)
                    .expect("every rank must execute its cleanup read");
                assert_eq!(read.deadline, deadline, "all ranks share one absolute deadline: {reads:?}");
                assert!(deadline.saturating_duration_since(read.started) <= budget,
                    "cleanup must not inherit the Phase-1 timeout: {reads:?}");
                assert_eq!(read.ok, rank == 0, "{reads:?}");
                assert_eq!(read.timed_out, rank != 0, "{reads:?}");
            }
        }
    }
    impl Drop for DeadlineReadGuard {
        fn drop(&mut self) {
            // Also clear on assertion failure, without poisoning later tests.
            DEADLINE_READS.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    // Fixture watchdog only: longer than the deliberately distinct 60s Phase-1
    // budget. Deadline correctness is checked by DeadlineReadGuard, not by this.
    const ROLLBACK_MOCK_WATCHDOG: Duration = Duration::from_secs(120);

    #[derive(Default)]
    struct RollbackMockStop {
        stopped: Mutex<bool>,
        changed: std::sync::Condvar,
    }

    impl RollbackMockStop {
        fn wait_until_stopped(&self) {
            let (stopped, _) = self.changed.wait_timeout_while(
                self.stopped.lock().unwrap(), ROLLBACK_MOCK_WATCHDOG, |stopped| !*stopped,
            ).unwrap();
            assert!(*stopped, "rollback mock watchdog expired");
        }

        fn accept(&self, listener: &std::net::TcpListener) -> Option<TcpStream> {
            listener.set_nonblocking(true).unwrap();
            let deadline = Instant::now() + ROLLBACK_MOCK_WATCHDOG;
            let mut stopped = self.stopped.lock().unwrap();
            while !*stopped {
                match listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        configure_control_stream(&stream, ROLLBACK_MOCK_WATCHDOG).unwrap();
                        return Some(stream);
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "rollback mock accept watchdog expired");
                        stopped = self.changed.wait_timeout(stopped, Duration::from_millis(10))
                            .unwrap().0;
                    }
                    Err(err) => panic!("rollback mock accept failed: {err}"),
                }
            }
            None
        }
    }

    #[derive(Default)]
    struct RollbackMockWorkers {
        stop: Arc<RollbackMockStop>,
        workers: Vec<std::thread::JoinHandle<()>>,
    }

    impl RollbackMockWorkers {
        fn spawn(&mut self, worker: impl FnOnce(Arc<RollbackMockStop>) + Send + 'static) {
            let stop = Arc::clone(&self.stop);
            self.workers.push(std::thread::spawn(move || worker(stop)));
        }

        fn stop_and_join(&mut self) -> bool {
            // Notify even during unwind; join ALL workers even if one panicked.
            *self.stop.stopped.lock().unwrap_or_else(|err| err.into_inner()) = true;
            self.stop.changed.notify_all();
            let mut ok = true;
            for worker in self.workers.drain(..) {
                ok &= worker.join().is_ok();
            }
            ok
        }

        fn finish(mut self) {
            assert!(self.stop_and_join(), "rollback mock worker panicked");
        }
    }

    impl Drop for RollbackMockWorkers {
        fn drop(&mut self) {
            // No detached mock threads, including when setup/assertions unwind.
            self.stop_and_join();
        }
    }

    /// Review #1305 Finding 2: partial-commit rollback (`attach_kv` AND
    /// `finish_engram_fill_and_attach_serving`) MUST bound BOTH uncommitted `Abort` and committed
    /// `RemoteArenaRelease` to ONE single end-to-end cleanup deadline (never stalling for the
    /// 60 s Phase-1 socket timeout on `Abort` or chaining `Abort` + `Release` sequentially).
    #[test]
    fn partial_commit_rollback_bounds_abort_and_release_to_single_end_to_end_deadline() {
        use std::sync::atomic::AtomicBool;

        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let initiator = fabric.initiator_driver();
        let budget = Duration::from_secs(3);
        // Use a deliberately different Phase-1 timeout. Inspect the actual
        // I/O deadlines, not caller elapsed time, to detect an accidental reset.
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(60))
            .with_post_commit_release_deadline(budget);

        // --- Part 1: `attach_kv` partial Commit rollback ---
        {
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                9000,
                fabric.responder_driver(0, false),
                None,
            )));
            let mut mocks = RollbackMockWorkers::default();
            let rank2_aborted = Arc::new(AtomicBool::new(false));

            // Rank 1: stages cleanly, rejects Commit with Error, then hangs silently on Release.
            let l1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let a1 = l1.local_addr().unwrap();
            mocks.spawn(move |stop| {
                if let Some(mut stream) = stop.accept(&l1) {
                    let mut magic = [0u8; 4];
                    if stream.read_exact(&mut magic).is_ok() {
                        if let Ok(RemoteArenaControlRequest::RemoteArenaStart {
                            worker_session_id,
                            expected_rank,
                            owner,
                            arena_bytes,
                            qp_sets,
                            ..
                        }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                        {
                            let n_qps = qp_sets.kv.as_ref().map_or(1, Vec::len);
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::RemoteArenaReady {
                                    worker_session_id,
                                    rank: expected_rank,
                                    owner,
                                    arena_bytes,
                                    registration_bytes: 4096,
                                    rkey: 0xfeed_0001,
                                    mr_generation: 1,
                                    rdma_device: "mlx5_fault".into(),
                                    rdma_port: 1,
                                    gid_index: 3,
                                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                    caps: WireArenaCaps::from(MockControlFabric::new().initiator_driver().caps()),
                                    negotiated_depth: 16,
                                    qp_sets: ReadyQpSets {
                                        kv: Some(dummy_wire_qps(n_qps)),
                                        ..Default::default()
                                    },
                                },
                            );
                            let _: Result<RemoteArenaControlRequest, _> = read_len_frame(&mut stream);
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::Error {
                                    message: "injected rank 1 Commit failure".into(),
                                },
                            );
                        }
                    }
                }
                // Connection 2: accept RemoteArenaRelease and hang silently until test finishes!
                if let Some(_rel_stream) = stop.accept(&l1) {
                    stop.wait_until_stopped();
                }
            });

            // Rank 2: stages cleanly, receives Abort, records it, then hangs silently (no Aborted!).
            let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let a2 = l2.local_addr().unwrap();
            let aborted2 = Arc::clone(&rank2_aborted);
            mocks.spawn(move |stop| {
                if let Some(mut stream) = stop.accept(&l2) {
                    let mut magic = [0u8; 4];
                    if stream.read_exact(&mut magic).is_ok() {
                        if let Ok(RemoteArenaControlRequest::RemoteArenaStart {
                            worker_session_id,
                            expected_rank,
                            owner,
                            arena_bytes,
                            qp_sets,
                            ..
                        }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                        {
                            let n_qps = qp_sets.kv.as_ref().map_or(1, Vec::len);
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::RemoteArenaReady {
                                    worker_session_id,
                                    rank: expected_rank,
                                    owner,
                                    arena_bytes,
                                    registration_bytes: 4096,
                                    rkey: 0xfeed_0002,
                                    mr_generation: 1,
                                    rdma_device: "mlx5_hang".into(),
                                    rdma_port: 1,
                                    gid_index: 3,
                                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                    caps: WireArenaCaps::from(MockControlFabric::new().initiator_driver().caps()),
                                    negotiated_depth: 16,
                                    qp_sets: ReadyQpSets {
                                        kv: Some(dummy_wire_qps(n_qps)),
                                        ..Default::default()
                                    },
                                },
                            );
                            if matches!(
                                read_len_frame::<RemoteArenaControlRequest>(&mut stream),
                                Ok(RemoteArenaControlRequest::Abort { .. })
                            ) {
                                aborted2.store(true, Ordering::Release);
                            }
                            // Intentionally never write `Aborted` — tests bounded Abort deadline!
                            stop.wait_until_stopped();
                        }
                    }
                }
            });

            let peers = [
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 9000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: a1,
                    worker_session_id: 9001,
                },
                SparkControlPeer {
                    rank: 2,
                    addr: a2,
                    worker_session_id: 9002,
                },
            ];

            let trace = DeadlineReadGuard::start([s0.addr, a1, a2]);
            let started = Instant::now();
            let err = client
                .attach_kv(&peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .err()
                .expect("partial Commit(Kv) failure must return Err");
            mocks.finish();

            assert!(err.to_string().contains("Commit(Kv) failed"), "{err}");
            assert!(
                rank2_aborted.load(Ordering::Acquire),
                "uncommitted rank 2 must receive Abort during rollback"
            );
            assert!(
                !s0.host.has_committed_kv(),
                "healthy committed rank 0 must be released cleanly despite hung rank 1 and rank 2"
            );
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
            trace.assert_shared_deadline(started, budget);
            drop(s0);
        }

        // --- Part 2: `finish_engram_fill_and_attach_serving` partial CommitServing rollback ---
        {
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                9100,
                fabric.responder_driver(0, false),
                None,
            )));
            let peer0 = SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 9100,
            };
            let fill = client
                .attach_engram_fill(&[peer0], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .expect("rank 0 fill attach must succeed");
            let fill_gen = fill[0].mr_generation;
            drop(fill);

            let mut mocks = RollbackMockWorkers::default();
            let rank2_aborted = Arc::new(AtomicBool::new(false));

            // Rank 1: returns EngramServingReady, rejects CommitServing, hangs on Release.
            let l1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let a1 = l1.local_addr().unwrap();
            mocks.spawn(move |stop| {
                if let Some(mut stream) = stop.accept(&l1) {
                    let mut magic = [0u8; 4];
                    if stream.read_exact(&mut magic).is_ok() {
                        if let Ok(RemoteArenaControlRequest::EngramFillComplete {
                            worker_session_id,
                            expected_rank,
                            engram_decode,
                            engram_prefill,
                            ..
                        }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                        {
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::EngramServingReady {
                                    worker_session_id,
                                    rank: expected_rank,
                                    serving_rkey: 0xbeef_0001,
                                    mr_generation: fill_gen + 1,
                                    registration_bytes: 4096,
                                    rdma_device: "mlx5_fault".into(),
                                    rdma_port: 1,
                                    gid_index: 3,
                                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                    caps: WireArenaCaps::from(MockControlFabric::new().initiator_driver().caps()),
                                    negotiated_depth: 16,
                                    engram_decode: dummy_wire_qps(engram_decode.len()),
                                    engram_prefill: dummy_wire_qps(engram_prefill.len()),
                                },
                            );
                            let _: Result<RemoteArenaControlRequest, _> = read_len_frame(&mut stream);
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::Error {
                                    message: "injected rank 1 CommitServing failure".into(),
                                },
                            );
                        }
                    }
                }
                if let Some(_rel_stream) = stop.accept(&l1) {
                    stop.wait_until_stopped();
                }
            });

            // Rank 2: returns EngramServingReady, receives Abort, hangs silently (no Aborted!).
            let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let a2 = l2.local_addr().unwrap();
            let aborted2 = Arc::clone(&rank2_aborted);
            mocks.spawn(move |stop| {
                if let Some(mut stream) = stop.accept(&l2) {
                    let mut magic = [0u8; 4];
                    if stream.read_exact(&mut magic).is_ok() {
                        if let Ok(RemoteArenaControlRequest::EngramFillComplete {
                            worker_session_id,
                            expected_rank,
                            engram_decode,
                            engram_prefill,
                            ..
                        }) = read_len_frame::<RemoteArenaControlRequest>(&mut stream)
                        {
                            let _ = write_len_frame(
                                &mut stream,
                                &RemoteArenaControlResponse::EngramServingReady {
                                    worker_session_id,
                                    rank: expected_rank,
                                    serving_rkey: 0xbeef_0002,
                                    mr_generation: fill_gen + 1,
                                    registration_bytes: 4096,
                                    rdma_device: "mlx5_hang".into(),
                                    rdma_port: 1,
                                    gid_index: 3,
                                    mtu: cuteafd_ffi::remote_arena::CUTEAFD_REMOTE_ARENA_MTU_4096,
                                    caps: WireArenaCaps::from(MockControlFabric::new().initiator_driver().caps()),
                                    negotiated_depth: 16,
                                    engram_decode: dummy_wire_qps(engram_decode.len()),
                                    engram_prefill: dummy_wire_qps(engram_prefill.len()),
                                },
                            );
                            if matches!(
                                read_len_frame::<RemoteArenaControlRequest>(&mut stream),
                                Ok(RemoteArenaControlRequest::Abort { .. })
                            ) {
                                aborted2.store(true, Ordering::Release);
                            }
                            stop.wait_until_stopped();
                        }
                    }
                }
            });

            let peers = [
                peer0,
                SparkControlPeer {
                    rank: 1,
                    addr: a1,
                    worker_session_id: 9101,
                },
                SparkControlPeer {
                    rank: 2,
                    addr: a2,
                    worker_session_id: 9102,
                },
            ];

            let trace = DeadlineReadGuard::start([s0.addr, a1, a2]);
            let started = Instant::now();
            let err = client
                .finish_engram_fill_and_attach_serving(
                    &peers,
                    REMOTE_ARENA_THP_BYTES,
                    &[fill_gen, fill_gen, fill_gen],
                    EngineConfig::default(),
                )
                .err()
                .expect("partial CommitServing failure must return Err");
            mocks.finish();

            assert!(err.to_string().contains("CommitServing failed"), "{err}");
            assert!(
                rank2_aborted.load(Ordering::Acquire),
                "uncommitted rank 2 must receive Abort during CommitServing rollback"
            );
            assert!(
                !s0.host.has_committed_engram(),
                "healthy committed rank 0 must release its Engram arena cleanly"
            );
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
            trace.assert_shared_deadline(started, budget);
            drop(s0);
        }
    }

    /// Review #1714 (2):
    /// 1. `RemoteArenaRelease { owner: Kv, discard_prepopulated: true }` MUST fail closed on both
    ///    the client and the raw `SparkRemoteArenaHost` wire responder.
    /// 2. `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` MUST unmap BOTH
    ///    `OwnerSlot::Committed(Engram)` (even when `from_prepopulated == true`) AND
    ///    `OwnerSlot::Empty` holding `prepopulated_engram`, while leaving `guard.kv` (`remote-arena/kv`
    ///    arena, MR, QPs, and data) 100% untouched!
    #[test]
    fn discard_prepopulated_refuses_kv_and_preserves_kv_when_discarding_engram() {
        let _guard = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);

        let fabric = MockControlFabric::new();
        let rank_bytes = REMOTE_ARENA_THP_BYTES;
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        let prepop1 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            9200,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            9201,
            fabric.responder_driver(1, false),
            Some(prepop1),
        )));
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator));
        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 9200,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 9201,
            },
        ];

        // Attach KV on both ranks and verify KV data round-trip before any Engram discard.
        let mut kv_ranks = client
            .attach_kv(&peers, rank_bytes, EngineConfig::default())
            .expect("KV attach must succeed");
        assert!(s0.host.has_committed_kv());
        assert!(s1.host.has_committed_kv());
        let mut kv_buf =
            RegisteredHostBuffer::allocate_and_register(4096, Arc::clone(&initiator)).unwrap();
        let kv_pattern: Vec<u8> = (0..4096).map(|i| ((i * 7 + 13) & 0xff) as u8).collect();
        kv_buf.as_mut_slice().copy_from_slice(&kv_pattern);
        let kv_rkey = kv_ranks[0].rkey;
        let write_tid = kv_ranks[0]
            .engine
            .submit(
                RemoteArenaOpcode::Write,
                vec![TransferOp {
                    local_region: kv_buf.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: kv_rkey,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        assert!(kv_ranks[0]
            .engine
            .wait(write_tid, Duration::from_secs(1))
            .unwrap());

        // 1a. Client-side refusal: `discard_prepopulated=true` with `owner=Kv` MUST return InvalidArgument.
        let client_err = client
            .release_owner_with_options(
                &peers,
                RemoteArenaOwner::Kv,
                "illegal kv discard",
                true,
                Duration::from_secs(2),
            )
            .unwrap_err();
        assert!(
            matches!(client_err, RemoteArenaControlError::InvalidArgument(_)),
            "expected InvalidArgument for Kv discard_prepopulated=true, got {client_err:?}"
        );

        // 1b. Raw wire-level refusal directly against `SparkRemoteArenaHost`: MUST return Error
        //     and leave both KV and prepopulated Engram untouched!
        {
            let mut stream = TcpStream::connect(s0.addr).unwrap();
            configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
            stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
            write_len_frame(
                &mut stream,
                &RemoteArenaControlRequest::RemoteArenaRelease {
                    protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                    worker_session_id: 9200,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::Kv,
                    reason: "raw illegal kv discard".into(),
                    discard_prepopulated: true,
                },
            )
            .unwrap();
            match read_len_frame::<RemoteArenaControlResponse>(&mut stream).unwrap() {
                RemoteArenaControlResponse::Error { message } => {
                    assert!(
                        message.contains("discard_prepopulated=true is forbidden"),
                        "unexpected KV discard error: {message}"
                    );
                }
                other => panic!("expected Error frame for Kv discard_prepopulated=true, got {other:?}"),
            }
        }
        assert!(s0.host.has_committed_kv());
        assert!(s1.host.has_committed_kv());
        assert!(s0.host.has_prepopulated_engram());
        assert!(s1.host.has_prepopulated_engram());

        // 2a. Commit Engram (`from_prepopulated == true`) on rank 0 ONLY, while rank 1 remains
        //     `OwnerSlot::Empty` with `prepopulated_engram = Some(thp)`.
        let serving_r0 = client
            .attach_engram_serving_pushed(&[peers[0]], rank_bytes, EngineConfig::default())
            .expect("rank 0 SparkNestPush attach must succeed");
        assert!(s0.host.has_committed_engram());
        assert!(!s0.host.has_prepopulated_engram());
        assert!(!s1.host.has_committed_engram());
        assert!(s1.host.has_prepopulated_engram());
        assert_eq!(unregistered_thp_bytes(), rank_bytes as u64); // rank 1 uncommitted prepopulated arena

        // Drop rank 0 initiator engines before releasing Engram with `discard_prepopulated = true`
        // across BOTH ranks (testing BOTH `Committed(from_prepopulated=true)` AND `Empty(Some(prepop))`).
        drop(serving_r0);
        client
            .release_engram_discarding_prepopulated_with_deadline(
                &peers,
                "auto fallback full unmap",
                Duration::from_secs(5),
            )
            .expect("discard_prepopulated Engram release must succeed on both committed and empty slots");

        // Both Engram slots MUST be empty AND prepopulated arenas completely unmapped (0 bytes!).
        assert!(!s0.host.has_committed_engram());
        assert!(!s0.host.has_prepopulated_engram());
        assert!(!s1.host.has_committed_engram());
        assert!(!s1.host.has_prepopulated_engram());
        assert_eq!(unregistered_thp_bytes(), 0);

        // 2b. Verify KV on BOTH ranks is 100% untouched (committed, MRs live, data intact)!
        assert!(s0.host.has_committed_kv());
        assert!(s1.host.has_committed_kv());
        fabric.settle(|f| f.live_remote_mr_count() == 2);
        assert_eq!(fabric.live_remote_mr_count(), 2);
        kv_buf.as_mut_slice().fill(0);
        let read_tid = kv_ranks[0]
            .engine
            .submit(
                RemoteArenaOpcode::Read,
                vec![TransferOp {
                    local_region: kv_buf.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: kv_rkey,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        assert!(kv_ranks[0]
            .engine
            .wait(read_tid, Duration::from_secs(1))
            .unwrap());
        assert_eq!(kv_buf.as_slice(), &kv_pattern[..]);

        // Clean teardown of KV & servers.
        drop(kv_buf);
        drop(kv_ranks);
        client
            .release_owner(&peers, RemoteArenaOwner::Kv, "cleanup kv")
            .unwrap();
        assert!(!s0.host.has_committed_kv());
        assert!(!s1.host.has_committed_kv());
        drop(s0);
        drop(s1);
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );
    }
}
