//! RFC #425 R2 §3 one-shot startup control-plane handshake for RemoteArena.
//!
//! Multiplexes cleanly on the Spark worker's existing control `TcpListener` using a 4-byte
//! binary magic prefix (`b"RACT"`) followed by explicit 4-byte big-endian length-prefixed JSON
//! frames (`1..=1 MiB`) authenticated by the worker's active `worker_session_id`.
//!
//! Protocol flows:
//! - **`remote-arena/kv`**:
//!   `RemoteArenaStart(Kv)` -> `RemoteArenaReady(kv_qps, rkey)` -> two-phase `Commit` / `Abort`.
//! - **`remote-arena/engram`** (both SparkNest push and Spark-local parallel mount read):
//!   `RemoteArenaStart(Engram)` adopts each Spark's already-prepopulated `ThpHostArena`,
//!   registers `REMOTE_READ`-only `ENGRAM_SERVING` directly, connects `engram_decode` +
//!   `engram_prefill` QP sets -> `RemoteArenaReady` -> two-phase `Commit` / `Abort`.
//! - **`remote-arena/reply-ref`** (#573 PR5, single use at startup):
//!   `RemoteArenaStart(ReplyRef)` adopts the worker's derived reply-ref `ThpHostArena`
//!   ([`SparkRemoteArenaHost::with_reply_ref`]), registers it `REMOTE_READ`-only, connects one
//!   `reply_ref` QP set -> `RemoteArenaReady` (carrying the rank's [`TableDigest`]) -> `Commit` /
//!   `Abort`. The coordinator RDMA_READs the table into its host slice, verifies it, and
//!   `RemoteArenaRelease(ReplyRef)` deregisters and unmaps the arena. Any failure unmaps it too;
//!   the table is never restored, so a second `RemoteArenaStart(ReplyRef)` is refused.
//! - `RemoteArenaStart(ExpertWriteback)` adopts the worker's single-use landing.
//!   A worker pin can outlive Release until CUDA access has drained.

pub mod migration;
mod writeback;
pub use writeback::{ExpertWritebackAttachment, ExpertWritebackPin, WritebackImage};

use crate::fabric::{self, RdmaSelection};
use crate::remote_arena::engine::{
    EngineConfig, NativeRemoteArenaBackend, RemoteArenaBackend, RemoteArenaEngine, TransferOp,
};
use crate::remote_arena::error::RemoteArenaError;
use crate::remote_arena::port_budget::PortBudget;
use crate::remote_arena::g0::protocol::{WireArenaCaps, WireQpDesc};
use crate::remote_arena::lifecycle::{
    ArenaRegistrar, CommittedRemoteArena, NativeArenaContext, NativeArenaRegistrar,
    StagedRemoteArena,
};
use cuteafd_core::remote_arena::{
    decide_two_phase, RemoteArenaDecision, RemoteArenaGrant, RemoteArenaOwner,
    RemoteArenaPhase1Outcome, RemoteArenaPhase1Report, RemoteArenaRefusal,
    REMOTE_ARENA_DEFAULT_QPS, REMOTE_ARENA_DEFAULT_WINDOW, REMOTE_ARENA_STRIPE_BYTES,
    REMOTE_ARENA_THP_BYTES,
};
use cuteafd_core::reply_ref_table::{TableDigest, TableDigestError};
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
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
/// v2 adds `RemoteArenaRelease`, monotonic `mr_generation` on `RemoteArenaReady`, and the typed
/// `OwnerInProgress` response variant.
/// v3 adds required `discard_prepopulated: bool` on `RemoteArenaRelease` so same-build peers
/// fail closed up front on stale control frames with zero compat shims.
/// v4 removes the old multi-phase coordinator RDMA write fill flow: every Spark Engram arena is
/// prepopulated before `RemoteArenaStart(Engram)` (either via single-pass contiguous SparkNest
/// bulk push or Spark-local parallel mount read) and attached directly as `REMOTE_READ`-only
/// `ENGRAM_SERVING`.
/// v5 adds the `reply_ref` owner, its `reply_ref` QP sets, and `reply_ref_digest` on
/// `RemoteArenaReady` (#573 PR5).
/// v6 adds the single-use expert_writeback owner with a dedicated writable MR
/// and one-shot migration RPCs scoped to that committed MR.
/// Start and its Commit/Abort share a stream. Release uses a separate RPC.
pub const REMOTE_ARENA_CONTROL_VERSION: u32 = 6;
/// Per-rank budget for the reply-ref RDMA_READ plus in-place sha256 verify (R3 §6).
pub const REPLY_REF_READ_TIMEOUT: Duration = Duration::from_secs(120);
/// Hard upper bound on any single length-prefixed JSON control frame (1 MiB).
pub const MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES: usize = 1024 * 1024;
/// Default per-RPC I/O timeout for startup control handshakes (covers 2 MiB THP fault-in on large arenas).
pub const DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT: Duration = Duration::from_secs(60);
/// Default timeout for peeking the opening bytes of a Spark worker control stream
/// (matches [`DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT`] and the verbs-host 60 s control timeout).
pub const DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT: Duration = DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT;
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
    #[error("expert migration refused: {0:?}")]
    MigrationRefused(migration::Refusal),
    #[error("reply-ref table from rank {rank} failed verification: {source}")]
    ReplyRefDigest {
        rank: usize,
        #[source]
        source: TableDigestError,
    },
    #[error("reply-ref table read from rank {rank} failed: {detail}")]
    ReplyRefRead { rank: usize, detail: String },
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

/// Initiator QP descriptors sent from coordinator to one Spark rank in `RemoteArenaStart`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestedQpSets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_decode: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_prefill: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_ref: Option<Vec<WireQpDesc>>,
}

/// Responder QP descriptors returned from one Spark rank in `RemoteArenaReady`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadyQpSets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_decode: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram_prefill: Option<Vec<WireQpDesc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_ref: Option<Vec<WireQpDesc>>,
}

/// Wire requests sent by the coordinator on a `b"RACT"` framed control stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RemoteArenaControlRequest {
    ExpertMigration(migration::Request),
    /// Phase 1: allocate KV 2 MiB THP arena (or adopt prepopulated Engram THP arena), register
    /// MR, and connect QP sets.
    RemoteArenaStart {
        protocol_version: u32,
        worker_session_id: u64,
        expected_rank: usize,
        owner: RemoteArenaOwner,
        arena_bytes: u64,
        initiator_caps: WireArenaCaps,
        qp_sets: RequestedQpSets,
    },
    /// Distinct wire tag so an ordinary worker cannot acknowledge a gather grant.
    #[cfg(feature = "dev-gather1519")]
    CommitGatherV1 { worker_session_id: u64 },
    /// Phase 2 commit: promote staged arena and connected QP sets into serving lifetime.
    Commit {
        worker_session_id: u64,
        owner: RemoteArenaOwner,
    },
    /// Phase 2 abort: immediately destroy staged QP sets, deregister MR, and unmap KV THP arena
    /// (or restore prepopulated Engram THP arena).
    Abort {
        worker_session_id: u64,
        owner: RemoteArenaOwner,
        reason: String,
    },
    /// Post-commit release: tears down a previously committed `kv` or `engram` owner slot on a
    /// Spark rank (destroying responder QPs, deregistering the MR, retiring registration ledger
    /// accounting, and unmapping the KV THP arena — or restoring the prepopulated Engram THP arena
    /// when `discard_prepopulated == false`).
    ///
    /// For `owner == RemoteArenaOwner::ReplyRef` the arena is always unmapped (committed or still
    /// awaiting adoption), whatever `discard_prepopulated` says: the table is single use.
    ///
    /// When `discard_prepopulated == true`:
    /// - Refused fail-closed with a typed error for KV, export and writeback arenas.
    /// - For `owner == RemoteArenaOwner::Engram`: unmaps BOTH `OwnerSlot::Committed(Engram)` AND
    ///   any uncommitted `prepopulated_engram` arena retained while `OwnerSlot::Empty`, leaving
    ///   `guard.kv` and routed-expert owners untouched.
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
    ExpertMigration {
        request: migration::Request,
        result: Result<migration::Receipt, migration::Refusal>,
    },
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
        /// The rank's reply-ref table digest; present exactly for `owner == ReplyRef`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reply_ref_digest: Option<TableDigest>,
        /// Responder's effective RDMA port rate (`min(link_gbps, pcie_gbps)`) in Mb/s, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        port_rate_mbps: Option<u64>,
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

/// Classification of the opening bytes peeked from an accepted Spark worker control stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlStreamKind {
    /// Begins with [`REMOTE_ARENA_CONTROL_MAGIC`] (`b"RACT"`).
    RemoteArena,
    /// Begins with non-`b"RACT"` bytes (e.g. legacy newline-delimited JSON starting with `b'{'`).
    Legacy,
    /// Peer closed the connection cleanly (`0` bytes sent before FIN).
    CleanEof,
}

/// Peeks the first bytes of a newly accepted Spark worker control stream without consuming them,
/// using [`DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT`] (60 s).
///
/// Returns `Ok(true)` iff the stream begins with [`REMOTE_ARENA_CONTROL_MAGIC`] (`b"RACT"`).
/// Legacy newline-delimited JSON control streams begin with `b'{'`, which returns `Ok(false)` on
/// the very first byte without waiting for 4 bytes.
pub fn peek_is_remote_arena_control(stream: &TcpStream) -> std::io::Result<bool> {
    peek_is_remote_arena_control_with_timeout(stream, DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT)
}

/// Peeks the first bytes of a newly accepted Spark worker control stream without consuming them,
/// bounded by `timeout`.
///
/// Returns `Ok(true)` iff the stream begins with [`REMOTE_ARENA_CONTROL_MAGIC`] (`b"RACT"`).
/// Legacy newline-delimited JSON control streams begin with `b'{'`, which returns `Ok(false)` on
/// the very first byte without waiting for 4 bytes. Clean EOF (`0` bytes) returns `Ok(false)`.
/// A silent peer or a stalled partial `b"RACT"` prefix fails with `ErrorKind::TimedOut`.
pub fn peek_is_remote_arena_control_with_timeout(
    stream: &TcpStream,
    timeout: Duration,
) -> std::io::Result<bool> {
    Ok(matches!(
        peek_control_stream_kind_with_timeout(stream, timeout)?,
        ControlStreamKind::RemoteArena
    ))
}

/// Peeks the first bytes of a newly accepted Spark worker control stream without consuming them,
/// bounded by `timeout`, distinguishing `b"RACT"`, legacy control frames, and clean immediate EOF.
///
/// Linux reports `SO_RCVTIMEO` expiry as `EAGAIN`/`WouldBlock`; this helper normalizes timeout
/// errors to `ErrorKind::TimedOut` so callers and logs report silent-peer timeouts unambiguously.
pub fn peek_control_stream_kind_with_timeout(
    stream: &TcpStream,
    timeout: Duration,
) -> std::io::Result<ControlStreamKind> {
    if timeout.is_zero() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "RemoteArena control peek timeout must be positive",
        ));
    }
    let mut buf = [0u8; 4];
    let prev_timeout = stream.read_timeout().ok().flatten();
    let deadline = Instant::now() + timeout;
    let result = loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "timed out waiting for RemoteArena control stream header",
            ));
        };
        if remaining.is_zero() {
            break Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "timed out waiting for RemoteArena control stream header",
            ));
        }
        // Clamp strictly positive sub-microsecond remainders to 1 us so `setsockopt`
        // can never round down to a zero `timeval` (which Linux treats as infinite).
        if let Err(err) = stream.set_read_timeout(Some(remaining.max(Duration::from_micros(1)))) {
            break Err(err);
        }
        match stream.peek(&mut buf) {
            Ok(0) => break Ok(ControlStreamKind::CleanEof),
            Ok(_n) if buf[0] != REMOTE_ARENA_CONTROL_MAGIC[0] => {
                break Ok(ControlStreamKind::Legacy);
            }
            Ok(n) if n < REMOTE_ARENA_CONTROL_MAGIC.len() => {
                if &buf[..n] != &REMOTE_ARENA_CONTROL_MAGIC[..n] {
                    break Ok(ControlStreamKind::Legacy);
                }
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break Err(std::io::Error::new(
                        ErrorKind::TimedOut,
                        "timed out waiting for complete RemoteArena control magic header",
                    ));
                };
                if rem.is_zero() {
                    break Err(std::io::Error::new(
                        ErrorKind::TimedOut,
                        "timed out waiting for complete RemoteArena control magic header",
                    ));
                }
                std::thread::sleep(rem.min(Duration::from_millis(1)));
            }
            Ok(_) if buf == REMOTE_ARENA_CONTROL_MAGIC => {
                break Ok(ControlStreamKind::RemoteArena);
            }
            Ok(_) => break Ok(ControlStreamKind::Legacy),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                break Err(std::io::Error::new(
                    ErrorKind::TimedOut,
                    format!("timed out waiting for RemoteArena control stream header: {err}"),
                ));
            }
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
    /// Effective RDMA port rate (`min(link_gbps, pcie_gbps)`) in Mb/s, when known.
    pub port_rate_mbps: Option<u64>,
}

/// Spark-side verbs & THP driver abstraction (real `NativeLibrary` or deterministic mock fabric).
pub trait RemoteArenaResponderDriver: Send + Sync {
    type Registrar: ArenaRegistrar + 'static;
    type QpSet: Send + 'static;

    #[cfg(feature = "dev-gather1519")]
    fn gather_library(&self) -> Option<Arc<NativeLibrary>> {
        None
    }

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
    ctx: Mutex<Option<(Arc<NativeArenaContext>, Option<u64>)>>,
}

impl NativeRemoteArenaResponderDriver {
    pub fn new(library: Arc<NativeLibrary>) -> Self {
        Self {
            library,
            ctx: Mutex::new(None),
        }
    }

    fn resolve_selection(stream: &TcpStream) -> Result<(RdmaSelection, Option<u64>), RemoteArenaError> {
        let report = fabric::discover()
            .map_err(|e| RemoteArenaError::Backend(format!("RDMA fabric discovery failed: {e:#}")))?;
        let selection = fabric::select_rdma_for_stream(&report.ports, stream).map_err(|e| {
            RemoteArenaError::Backend(format!(
                "RDMA route selection for RemoteArena responder stream failed: {e:#}"
            ))
        })?;
        let port_rate_mbps = fabric::effective_port_mbps(&report.ports, &selection);
        Ok((selection, port_rate_mbps))
    }

    fn get_or_open_context(
        &self,
        stream: &TcpStream,
    ) -> Result<(Arc<NativeArenaContext>, Option<u64>), RemoteArenaError> {
        let mut guard = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((existing, rate)) = guard.as_ref() {
            return Ok((Arc::clone(existing), *rate));
        }
        let (selection, port_rate_mbps) = Self::resolve_selection(stream)?;
        let opened = NativeArenaContext::open(Arc::clone(&self.library), selection)?;
        *guard = Some((Arc::clone(&opened), port_rate_mbps));
        Ok((opened, port_rate_mbps))
    }
}

impl RemoteArenaResponderDriver for NativeRemoteArenaResponderDriver {
    type Registrar = NativeArenaRegistrar;
    type QpSet = NativeResponderQpSet;

    #[cfg(feature = "dev-gather1519")]
    fn gather_library(&self) -> Option<Arc<NativeLibrary>> {
        Some(Arc::clone(&self.library))
    }

    fn thp_system(&self) -> &dyn ThpSystem {
        &LinuxThpSystem
    }

    fn open_for_stream(
        &self,
        stream: &TcpStream,
    ) -> Result<ResponderEndpoint<Self::Registrar>, RemoteArenaError> {
        let (ctx, port_rate_mbps) = self.get_or_open_context(stream)?;
        let sel = ctx.selection().clone();
        let caps = ctx.caps();
        let registrar = Arc::new(NativeArenaRegistrar::from_context(ctx));
        Ok(ResponderEndpoint {
            registrar,
            rdma_device: sel.device,
            rdma_port: sel.port,
            gid_index: sel.gid_index,
            caps,
            port_rate_mbps,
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
    #[cfg(feature = "dev-gather1519")]
    responder: Option<cuteafd_ffi::gather1519::Responder>,
    _arena: CommittedRemoteArena<D::Registrar>,
    mr_generation: u64,
}

struct CommittedEngramSlot<D: RemoteArenaResponderDriver> {
    // Field drop order: QP sets MUST drop BEFORE `arena` deregisters its MR!
    _decode_qps: D::QpSet,
    _prefill_qps: D::QpSet,
    arena: CommittedRemoteArena<D::Registrar>,
}

struct CommittedReplyRefSlot<D: RemoteArenaResponderDriver> {
    // Field drop order: QP set MUST drop BEFORE `arena` deregisters its MR!
    qps: D::QpSet,
    arena: CommittedRemoteArena<D::Registrar>,
}

/// The worker's derived reply-ref table awaiting `RemoteArenaStart(ReplyRef)`.
struct PrepopulatedReplyRef {
    arena: ThpHostArena,
    digest: TableDigest,
}

enum OwnerSlot<T> {
    Empty,
    InProgress,
    Committed(T),
}

struct HostState<D: RemoteArenaResponderDriver> {
    prepopulated_engram: Option<ThpHostArena>,
    prepopulated_reply_ref: Option<PrepopulatedReplyRef>,
    kv: OwnerSlot<CommittedKvSlot<D>>,
    engram: OwnerSlot<CommittedEngramSlot<D>>,
    reply_ref: OwnerSlot<CommittedReplyRefSlot<D>>,
    /// The expert pull's ring (#1518): allocated and connected like `kv`.
    expert_export: OwnerSlot<CommittedKvSlot<D>>,
    /// Released expert-export arenas the worker had pinned: MR gone, memory still mapped.
    retired_expert_export: Vec<ThpHostArena>,
    writeback: writeback::WritebackState<D>,
}

impl<T> OwnerSlot<T> {
    /// `Empty -> InProgress`, or what stands against it.
    fn reserve(&mut self) -> Result<(), &'static str> {
        match self {
            Self::Empty => {
                *self = Self::InProgress;
                Ok(())
            }
            Self::InProgress => Err("handshake already in progress"),
            Self::Committed(_) => Err("already committed"),
        }
    }
}

impl<D: RemoteArenaResponderDriver> HostState<D> {
    /// The slot of an owner using one KV-shaped QP set. Each owner has its own MR and QPs.
    fn fresh(&mut self, owner: RemoteArenaOwner) -> &mut OwnerSlot<CommittedKvSlot<D>> {
        match owner {
            RemoteArenaOwner::Kv => &mut self.kv,
            RemoteArenaOwner::ExpertExport => &mut self.expert_export,
            RemoteArenaOwner::ExpertWriteback => &mut self.writeback.slot,
            RemoteArenaOwner::Engram | RemoteArenaOwner::ReplyRef => unreachable!("prepopulated arena"),
        }
    }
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
            RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback => {
                let slot = guard.fresh(self.owner);
                if matches!(slot, OwnerSlot::InProgress) {
                    *slot = OwnerSlot::Empty;
                }
            }
            RemoteArenaOwner::Engram => {
                if matches!(guard.engram, OwnerSlot::InProgress) {
                    guard.engram = OwnerSlot::Empty;
                }
            }
            RemoteArenaOwner::ReplyRef => {
                if matches!(guard.reply_ref, OwnerSlot::InProgress) {
                    guard.reply_ref = OwnerSlot::Empty;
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
    /// Counts up when the expert-export arena is committed and when it is released.
    expert_export_generation: AtomicU64,
    expert_export_pinned: std::sync::atomic::AtomicBool,
}

impl<D: RemoteArenaResponderDriver> SparkRemoteArenaHost<D> {
    /// Changes whenever the expert pull's arena is committed or released: one atomic load.
    pub fn expert_export_generation(&self) -> u64 {
        self.expert_export_generation.load(Ordering::Acquire)
    }

    /// The committed expert-export arena's address and length, for the worker that fills it.
    /// From now on a release destroys the QP set and the network card's registration but
    /// keeps the memory mapped until [`Self::unpin_expert_export`].
    pub fn pin_expert_export(&self) -> Option<(usize, usize)> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let OwnerSlot::Committed(slot) = &state.expert_export else {
            return None;
        };
        self.expert_export_pinned.store(true, Ordering::Release);
        Some((slot._arena.ptr(), slot._arena.bytes()))
    }

    /// The worker has stopped using every released expert-export arena: unmaps them.
    ///
    /// # Safety
    /// Nothing may read or write a released arena any more, in this process or through a
    /// device: every CUDA stream that copies into one has been synchronized and every CUDA
    /// registration of one (`cudaHostRegister`) has been given up. A caller whose teardown
    /// of either failed must never call this again.
    pub unsafe fn unpin_expert_export(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(state.expert_export, OwnerSlot::Committed(_)) {
            self.expert_export_pinned.store(false, Ordering::Release);
        }
        state.retired_expert_export.clear();
    }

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
                prepopulated_reply_ref: None,
                kv: OwnerSlot::Empty,
                engram: OwnerSlot::Empty,
                reply_ref: OwnerSlot::Empty,
                expert_export: OwnerSlot::Empty,
                retired_expert_export: Vec::new(),
                writeback: writeback::WritebackState::new(),
            }),
            next_mr_generation: AtomicU64::new(0),
            timeout: DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
            expert_export_generation: AtomicU64::new(0),
            expert_export_pinned: Default::default(),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Hands the host the worker's derived reply-ref table (#573 PR5): `arena` holds this rank's
    /// `q[Ls][256][8192]` BF16 table, already populated and not yet MR-registered, and `digest`
    /// describes it. `RemoteArenaStart(ReplyRef)` adopts it `REMOTE_READ`-only. A refused or
    /// aborted handshake that adopted it unmaps it, and `RemoteArenaRelease(ReplyRef)` unmaps it
    /// whether committed or still waiting. Refuses a digest that is invalid, names another rank,
    /// or whose `table_bytes` differ from the arena.
    pub fn with_reply_ref(
        mut self,
        arena: ThpHostArena,
        digest: TableDigest,
    ) -> Result<Self, RemoteArenaControlError> {
        digest.validate().map_err(|source| RemoteArenaControlError::ReplyRefDigest {
            rank: self.rank,
            source,
        })?;
        if digest.rank != self.rank {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "reply-ref digest names rank {}, host is rank {}",
                digest.rank, self.rank
            )));
        }
        if arena.len() as u64 != digest.table_bytes || arena.len() % REMOTE_ARENA_THP_BYTES != 0 {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "reply-ref arena is {} B, digest binds {} B in whole 2 MiB pages",
                arena.len(),
                digest.table_bytes
            )));
        }
        if arena.is_mr_registered() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "reply-ref arena is already MR-registered".into(),
            ));
        }
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if state.prepopulated_reply_ref.is_some() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "reply-ref table already handed to this host".into(),
            ));
        }
        state.prepopulated_reply_ref = Some(PrepopulatedReplyRef { arena, digest });
        Ok(self)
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

    pub fn has_prepopulated_reply_ref(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prepopulated_reply_ref
            .is_some()
    }

    pub fn has_committed_reply_ref(&self) -> bool {
        matches!(
            self.state.lock().unwrap_or_else(|e| e.into_inner()).reply_ref,
            OwnerSlot::Committed(_)
        )
    }

    /// Reply-ref table bytes this host still maps (awaiting adoption or committed).
    pub fn reply_ref_retained_bytes(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pending = guard
            .prepopulated_reply_ref
            .as_ref()
            .map_or(0, |p| p.arena.len());
        let committed = match &guard.reply_ref {
            OwnerSlot::Committed(slot) => slot.arena.bytes(),
            OwnerSlot::Empty | OwnerSlot::InProgress => 0,
        };
        pending + committed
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
            RemoteArenaControlRequest::ExpertMigration(request) => {
                self.handle_migration(&mut stream, request)
            }
            RemoteArenaControlRequest::RemoteArenaStart {
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                arena_bytes,
                initiator_caps,
                qp_sets,
            } => self.handle_start(
                &mut stream,
                protocol_version,
                worker_session_id,
                expected_rank,
                owner,
                arena_bytes,
                initiator_caps,
                qp_sets,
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
        // Reply-ref and writeback are single use. Take their mappings under this same lock.
        // A refusal before reservation leaves them in place, a failure afterwards retires them.
        let mut reply_ref_table = None;
        let mut writeback_landing = None;
        let reservation_guard = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let slot_state = match owner {
                RemoteArenaOwner::ExpertWriteback
                    if qp_sets.kv.as_ref().map(Vec::len) != Some(1) =>
                {
                    Err("writeback requires exactly one RC QP".into())
                }
                RemoteArenaOwner::ExpertWriteback
                    if qp_sets.engram_decode.is_some()
                        || qp_sets.engram_prefill.is_some()
                        || qp_sets.reply_ref.is_some() =>
                {
                    Err("writeback forbids engram and reply_ref QPs".into())
                }
                RemoteArenaOwner::ExpertWriteback => guard
                    .writeback
                    .reserve(arena_len)
                    .map(|arena| writeback_landing = Some(arena)),
                RemoteArenaOwner::ExpertExport if guard.writeback.migration.is_some()
                    && self.expert_export_generation() != 0 =>
                    Err("sealed Spark export cannot be replaced".into()),
                RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport => guard
                    .fresh(owner)
                    .reserve()
                    .map_err(|what| format!("owner {owner:?} {what} on rank {}", self.rank)),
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
                RemoteArenaOwner::ReplyRef => match &guard.reply_ref {
                    OwnerSlot::Empty => {
                        guard.reply_ref = OwnerSlot::InProgress;
                        reply_ref_table = guard.prepopulated_reply_ref.take();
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
                // Unmap before the slot reopens and before the coordinator hears of the refusal.
                drop(reply_ref_table);
                drop(writeback_landing);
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
        let is_prepopulated_engram = matches!(owner, RemoteArenaOwner::Engram);
        let mut reply_ref_digest = None;

        // Only KV and the forward export need fresh backing.
        let staged_arena = match owner {
            RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport => StagedRemoteArena::allocate_with_system(
                owner,
                arena_len,
                self.driver.thp_system(),
                Arc::clone(&endpoint.registrar),
            ),
            RemoteArenaOwner::ExpertWriteback => StagedRemoteArena::from_prepopulated_thp(
                owner,
                writeback_landing.expect("successful writeback reservation took its landing"),
                super::lifecycle::phase1_responder_access(owner),
                Arc::clone(&endpoint.registrar),
            )
            .map_err(|(refusal, landing)| {
                // Start spent the arm. Unmap and release its ledger entry
                // even though the reservation guard will reopen the slot.
                drop(landing);
                refusal
            }),
            RemoteArenaOwner::Engram => {
                let maybe_prepopulated = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .prepopulated_engram
                    .take();
                match maybe_prepopulated {
                    None => Err(RemoteArenaRefusal::RegistrationFailed {
                        detail: format!(
                            "rank {} has no prepopulated Engram THP arena",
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
                            // Preserve the prepopulated arena so a subsequent retry succeeds.
                            self.state
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .prepopulated_engram = Some(thp);
                            Err(refusal)
                        }
                    },
                }
            }
            RemoteArenaOwner::ReplyRef => match reply_ref_table {
                None => Err(RemoteArenaRefusal::RegistrationFailed {
                    detail: format!(
                        "rank {} has no reply-ref table to serve (never derived, or already released)",
                        self.rank
                    ),
                }),
                Some(PrepopulatedReplyRef { arena, .. }) if arena.len() != arena_len => {
                    Err(RemoteArenaRefusal::RegistrationFailed {
                        detail: format!(
                            "rank {} reply-ref table is {} B, coordinator expects {arena_len} B",
                            self.rank,
                            arena.len()
                        ),
                    })
                }
                Some(PrepopulatedReplyRef { arena, digest }) => {
                    reply_ref_digest = Some(digest);
                    StagedRemoteArena::from_prepopulated_thp(
                        RemoteArenaOwner::ReplyRef,
                        arena,
                        RemoteArenaAccess::ENGRAM_SERVING,
                        Arc::clone(&endpoint.registrar),
                    )
                    .map_err(|(refusal, _unmapped)| refusal)
                }
            },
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
        // abort `staged_arena` cleanly (restoring `prepopulated_engram` for Engram).
        enum StagedQps<Q> {
            Kv(Q),
            EngramServing { decode: Q, prefill: Q },
            ReplyRef(Q),
        }

        let qp_build: Result<(StagedQps<D::QpSet>, ReadyQpSets), RemoteArenaError> = (|| {
            match owner {
                // These owners each use their own set of `kv` descriptors.
                RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback => {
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
                RemoteArenaOwner::Engram => {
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
                RemoteArenaOwner::ReplyRef => {
                    let req = qp_sets
                        .reply_ref
                        .as_deref()
                        .filter(|q| !q.is_empty())
                        .ok_or_else(|| {
                            RemoteArenaError::InvalidArgument(
                                "missing reply_ref QP descriptors".into(),
                            )
                        })?;
                    let (set, wire) = self.driver.create_and_connect_responder_set(
                        &endpoint,
                        "reply-ref",
                        req,
                        depth,
                    )?;
                    Ok((
                        StagedQps::ReplyRef(set),
                        ReadyQpSets {
                            reply_ref: Some(wire),
                            ..Default::default()
                        },
                    ))
                }
            }
        })();

        let (staged_qps, ready_qps) = match qp_build {
            Ok(v) => v,
            Err(err) => {
                let _ = self.abort_staged_arena(staged_arena, is_prepopulated_engram);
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
            reply_ref_digest,
            port_rate_mbps: endpoint.port_rate_mbps.filter(|&mbps| mbps > 0),
        };
        if let Err(err) = write_len_frame(stream, &ready) {
            // Destroy staged QPs FIRST, then abort arena cleanly (restoring prepopulated THP for Engram).
            drop(staged_qps);
            let _ = self.abort_staged_arena(staged_arena, is_prepopulated_engram);
            drop(reservation_guard);
            return Err(err);
        }

        // Wait for Phase 2 decision (`Commit` or `Abort`). Any I/O error or unexpected message
        // aborts cleanly with zero leaks (and preserves `prepopulated_engram` for Engram).
        let decision: RemoteArenaControlRequest = match read_len_frame(stream) {
            Ok(msg) => msg,
            Err(err) => {
                drop(staged_qps);
                let _ = self.abort_staged_arena(staged_arena, is_prepopulated_engram);
                drop(reservation_guard);
                return Err(err);
            }
        };

        #[cfg(feature = "dev-gather1519")]
        let (decision, gather) = match decision {
            RemoteArenaControlRequest::CommitGatherV1 { worker_session_id } => (
                RemoteArenaControlRequest::Commit { worker_session_id, owner: RemoteArenaOwner::Kv },
                true,
            ),
            other => (other, false),
        };
        match decision {
            RemoteArenaControlRequest::Commit {
                worker_session_id: commit_sid,
                owner: commit_owner,
            } if commit_sid == self.worker_session_id && commit_owner == owner => {
                #[cfg(feature = "dev-gather1519")]
                let responder = if gather {
                    use cuteafd_ffi::gather1519::{Responder, GRANT};
                    let worker = if staged_arena.bytes() == GRANT {
                        self.driver.gather_library().and_then(|library| {
                            // SAFETY: fresh zeroed KV grant. The coordinator waits for
                            // Commit before publishing. Both teardown paths join first.
                            unsafe { Responder::start(library, staged_arena.ptr()) }
                        })
                    } else {
                        None
                    };
                    if worker.is_none() {
                        drop(staged_qps);
                        let cleanup = staged_arena.abort();
                        drop(reservation_guard);
                        let message = match cleanup {
                            Ok(()) => "KV gather startup failed".to_owned(),
                            Err(err) => format!("KV gather startup failed, cleanup failed: {err}"),
                        };
                        write_len_frame(stream, &RemoteArenaControlResponse::Error {
                            message: message.clone(),
                        })?;
                        return Err(RemoteArenaError::Backend(message).into());
                    }
                    worker
                } else {
                    None
                };
                let committed = staged_arena.commit();
                {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    match staged_qps {
                        StagedQps::Kv(kv_qps) => {
                            let slot = guard.fresh(owner);
                            debug_assert!(matches!(slot, OwnerSlot::InProgress));
                            *slot = OwnerSlot::Committed(CommittedKvSlot {
                                _kv_qps: kv_qps,
                                #[cfg(feature = "dev-gather1519")]
                                responder,
                                _arena: committed,
                                mr_generation,
                            });
                            if owner == RemoteArenaOwner::ExpertExport {
                                self.expert_export_generation.fetch_add(1, Ordering::AcqRel);
                            } else if owner == RemoteArenaOwner::ExpertWriteback {
                                guard.writeback.generation += 1;
                            }
                        }
                        StagedQps::EngramServing { decode, prefill } => {
                            debug_assert!(matches!(guard.engram, OwnerSlot::InProgress));
                            guard.engram = OwnerSlot::Committed(CommittedEngramSlot {
                                _decode_qps: decode,
                                _prefill_qps: prefill,
                                arena: committed,
                            });
                        }
                        StagedQps::ReplyRef(qps) => {
                            debug_assert!(matches!(guard.reply_ref, OwnerSlot::InProgress));
                            guard.reply_ref = OwnerSlot::Committed(CommittedReplyRefSlot {
                                qps,
                                arena: committed,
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
                    is_prepopulated_engram,
                    %reason,
                    "aborting staged RemoteArena per coordinator Phase 2 Abort"
                );
                drop(staged_qps);
                let abort_res = self.abort_staged_arena(staged_arena, is_prepopulated_engram);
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
                let _ = self.abort_staged_arena(staged_arena, is_prepopulated_engram);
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
        if discard_prepopulated && !can_discard_prepopulated(owner) {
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
            ReplyRef(CommittedReplyRefSlot<D>),
        }

        enum ReleaseSlotLookup<'a, D: RemoteArenaResponderDriver> {
            Empty(Option<ThpHostArena>),
            InProgress,
            Committed(TakenSlot<D>, Option<ThpHostArena>, OwnerReservationGuard<'a, D>),
        }

        let mut release_ack = None;
        let lookup = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match owner {
                RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback => match guard.fresh(owner) {
                    OwnerSlot::Empty => ReleaseSlotLookup::Empty(None),
                    OwnerSlot::InProgress => ReleaseSlotLookup::InProgress,
                    committed => {
                        let OwnerSlot::Committed(slot) =
                            std::mem::replace(committed, OwnerSlot::InProgress)
                        else {
                            unreachable!();
                        };
                        if matches!(owner, RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback) {
                            release_ack = guard.writeback.migration.as_ref().map(|route| route.releasing(owner));
                        }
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
                // Single use: release always unmaps a table still awaiting adoption, whatever
                // `discard_prepopulated` says, so a failed startup leaves zero reply-ref bytes.
                RemoteArenaOwner::ReplyRef => match &guard.reply_ref {
                    OwnerSlot::Empty => ReleaseSlotLookup::Empty(
                        guard.prepopulated_reply_ref.take().map(|p| p.arena),
                    ),
                    OwnerSlot::InProgress => ReleaseSlotLookup::InProgress,
                    OwnerSlot::Committed(_) => {
                        let OwnerSlot::Committed(slot) =
                            std::mem::replace(&mut guard.reply_ref, OwnerSlot::InProgress)
                        else {
                            unreachable!();
                        };
                        ReleaseSlotLookup::Committed(
                            TakenSlot::ReplyRef(slot),
                            guard.prepopulated_reply_ref.take().map(|p| p.arena),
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
                        "unmapping uncommitted prepopulated THP arena on RemoteArenaRelease"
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
            TakenSlot::Kv(CommittedKvSlot {
                _kv_qps, _arena,
                #[cfg(feature = "dev-gather1519")]
                responder,
                ..
            }) => {
                // Destroy responder QP set BEFORE deregistering MR and unmapping THP.
                drop(_kv_qps);
                #[cfg(feature = "dev-gather1519")]
                drop(responder);
                match owner {
                    RemoteArenaOwner::Kv => _arena.release(),
                    RemoteArenaOwner::ExpertWriteback => {
                        // Failed deregistration quarantines the backing inside the
                        // lifecycle owner. Still publish retirement so the worker
                        // stops using this generation. Never munmap under state.
                        let (backing, result) = match _arena.release_returning_arena() {
                            Ok(backing) => (backing, Ok(())),
                            Err(err) => (None, Err(err)),
                        };
                        let retired = {
                            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            state.writeback.retire(backing)
                        };
                        drop(retired);
                        result
                    }
                    RemoteArenaOwner::ExpertExport => {
                        let released = if self.expert_export_pinned.load(Ordering::Acquire) {
                            // The worker still copies into it with CUDA: it unmaps when the worker
                            // has stopped (`unpin_expert_export`).
                            _arena.release_returning_arena().map(|arena| {
                                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                                state.retired_expert_export.extend(arena);
                            })
                        } else {
                            _arena.release()
                        };
                        // Only now: the worker unpins when it sees this, and must find the arena.
                        self.expert_export_generation.fetch_add(1, Ordering::AcqRel);
                        released
                    }
                    RemoteArenaOwner::Engram | RemoteArenaOwner::ReplyRef => unreachable!("wrong QP set"),
                }
            }
            TakenSlot::Engram(CommittedEngramSlot {
                _decode_qps,
                _prefill_qps,
                arena,
            }) => {
                // Destroy responder QP sets BEFORE touching the MR.
                drop(_decode_qps);
                drop(_prefill_qps);
                if !discard_prepopulated {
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
            TakenSlot::ReplyRef(CommittedReplyRefSlot { qps, arena }) => {
                // Destroy the responder QP set BEFORE deregistering the MR and unmapping.
                drop(qps);
                arena.release()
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
                if let Some(done) = release_ack {
                    let _ = done.send(());
                }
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

    /// A strict host registrar on the same PD as the writeback QPs.
    fn writeback_registrar(self: Arc<Self>) -> Option<Arc<dyn ArenaRegistrar>> {
        None
    }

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

    fn writeback_registrar(self: Arc<Self>) -> Option<Arc<dyn ArenaRegistrar>> {
        Some(Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&self.ctx))))
    }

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
/// Refuses `discard_prepopulated == true` for KV, export and writeback arenas up front with
/// [`RemoteArenaControlError::InvalidArgument`]. Writeback must use
/// [`ExpertWritebackAttachment::release`] to prove DMA quiescence first. Retries typed
/// [`RemoteArenaControlResponse::OwnerInProgress`] until `deadline_budget` elapses and returns
/// `Ok(())` iff EVERY peer confirmed [`RemoteArenaControlResponse::RemoteArenaReleaseAck`].
pub fn release_remote_arena_peers_with_deadline(
    peers: &[SparkControlPeer],
    owner: RemoteArenaOwner,
    reason: &str,
    discard_prepopulated: bool,
    deadline_budget: Duration,
) -> Result<(), RemoteArenaControlError> {
    if owner == RemoteArenaOwner::ExpertWriteback {
        return Err(RemoteArenaControlError::InvalidArgument(
            "release writeback through its attachment after proving DMA quiescence".into(),
        ));
    }
    let deadline = Instant::now() + deadline_budget;
    release_remote_arena_peers_until(peers, owner, reason, discard_prepopulated, deadline)
}

fn can_discard_prepopulated(owner: RemoteArenaOwner) -> bool {
    matches!(owner, RemoteArenaOwner::Engram | RemoteArenaOwner::ReplyRef)
}

fn release_remote_arena_peers_until(
    peers: &[SparkControlPeer],
    owner: RemoteArenaOwner,
    reason: &str,
    discard_prepopulated: bool,
    deadline: Instant,
) -> Result<(), RemoteArenaControlError> {
    if discard_prepopulated && !can_discard_prepopulated(owner) {
        return Err(RemoteArenaControlError::InvalidArgument(
            format!("RemoteArenaRelease discard_prepopulated=true is forbidden for owner {owner:?}"),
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
                was_committed,
            } if worker_session_id == peer.worker_session_id
                && rank == peer.rank
                && resp_owner == owner =>
            {
                if matches!(owner, RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback) {
                    tracing::info!(rank, ?owner, was_committed, "RemoteArenaRelease acknowledged");
                }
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

/// Quarantines a reply-ref landing on drop, also while unwinding, unless every READ into it was
/// proven quiescent.
struct LandingGuard<'a, L: ReplyRefLanding + ?Sized> {
    landing: &'a mut L,
    quiescent: bool,
}

impl<L: ReplyRefLanding + ?Sized> Drop for LandingGuard<'_, L> {
    fn drop(&mut self) {
        if !self.quiescent {
            // First, so that a panicking log subscriber cannot skip it.
            self.landing.quarantine();
            tracing::error!("reply-ref READ quiescence unproven; retaining the landing table, its MR and context");
        }
    }
}

/// READs one rank's whole reply-ref table into its landing slice (one op per 2 MiB stripe at the
/// same offset in the slice), then verifies its sha256 in place, all within `timeout`.
fn read_one_reply_ref_rank<B: RemoteArenaBackend, L: ReplyRefLanding + ?Sized>(
    rank: &mut AttachedReplyRefRank<B>,
    landing: &L,
    region: u32,
    slice_bytes: usize,
    timeout: Duration,
) -> Result<(), RemoteArenaControlError> {
    let started = Instant::now();
    let deadline = started + timeout;
    let read_err = |detail: String| RemoteArenaControlError::ReplyRefRead {
        rank: rank.rank,
        detail,
    };
    let base = rank.rank as u64 * slice_bytes as u64;
    let ops: Vec<TransferOp> = (0..slice_bytes / REMOTE_ARENA_STRIPE_BYTES)
        .map(|stripe| {
            let offset = (stripe * REMOTE_ARENA_STRIPE_BYTES) as u64;
            TransferOp {
                local_region: region,
                local_offset: base + offset,
                remote_offset: offset,
                rkey: rank.rkey,
                bytes: REMOTE_ARENA_STRIPE_BYTES as u32,
            }
        })
        .collect();
    let transfer = rank
        .engine
        .submit(RemoteArenaOpcode::Read, ops, None)
        .map_err(|err| read_err(format!("submit: {err}")))?;
    let done = rank
        .engine
        .wait(transfer, deadline.saturating_duration_since(Instant::now()))
        .map_err(|err| read_err(format!("RDMA_READ: {err}")))?;
    if !done {
        // The caller quarantines the landing unless this bounded drain proves quiescence.
        let drained = rank.engine.fail_and_drain("reply-ref RDMA_READ timed out");
        return Err(read_err(format!("RDMA_READ timed out after {timeout:?}: {drained}")));
    }
    // SAFETY: the one transfer into this rank's slice completed above, and nothing posts into
    // it again; the other ranks' threads only write their own disjoint slices.
    let landed = unsafe { landing.slice(rank.rank) };
    rank.digest
        .verify_table_bytes(landed)
        .map_err(|source| RemoteArenaControlError::ReplyRefDigest {
            rank: rank.rank,
            source,
        })?;
    if Instant::now() > deadline {
        return Err(read_err(format!("READ plus verify exceeded {timeout:?}")));
    }
    Ok(())
}

/// Committed per-rank `remote-arena/kv` attachment returned by [`RemoteArenaClusterClient::attach_kv`].
pub struct AttachedKvRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub rkey: u32,
    pub mr_generation: u64,
    pub rdma_device: String,
    pub rdma_port: u32,
    pub gid_index: u32,
    pub mtu: u32,
    pub negotiated_depth: u32,
    /// Responder's effective RDMA port rate (`min(link_gbps, pcie_gbps)`) in Mb/s, when reported.
    pub port_rate_mbps: Option<u64>,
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

/// Committed per-rank `remote-arena/reply-ref` (`REMOTE_READ`-only) attachment returned by
/// [`RemoteArenaClusterClient::attach_reply_ref`].
pub struct AttachedReplyRefRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub rkey: u32,
    pub mr_generation: u64,
    /// The rank's table digest from its `RemoteArenaReady` frame (not yet verified).
    pub digest: TableDigest,
    pub engine: RemoteArenaEngine<B>,
}

/// Coordinator landing for reply-ref tables: one registered local MR (`LOCAL_WRITE`) holding
/// `ranks()` contiguous slices of `slice_bytes()` each, rank `r`'s slice at `r * slice_bytes()`
/// (the rank-major host table `host[R][Ls][256][8192]`).
pub trait ReplyRefLanding {
    /// Local MR region every READ lands in.
    fn local_region(&self) -> u32;
    fn ranks(&self) -> usize;
    fn slice_bytes(&self) -> usize;
    /// Rank `rank`'s landed slice. Implementations form it from a raw pointer, never by
    /// borrowing the whole landing: the NIC may still be writing the other ranks' slices.
    ///
    /// # Safety
    /// Every READ into this rank's slice has completed or was proven drained, and none is
    /// posted into it while the returned borrow lives. Slices of different ranks are disjoint.
    unsafe fn slice(&self, rank: usize) -> &[u8];

    /// Leaks the landing's memory, MR and RDMA context together. Called when a READ into it
    /// could not be proven quiescent, so the NIC may still write there; the landing is
    /// unusable afterwards.
    fn quarantine(&mut self);
}

/// Coordinator-side cluster client executing parallel two-phase RemoteArena control handshakes.
pub struct RemoteArenaClusterClient<D: RemoteArenaInitiatorDriver> {
    driver: Arc<D>,
    #[cfg(feature = "dev-gather1519")]
    gather: bool,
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
            #[cfg(feature = "dev-gather1519")]
            gather: false,
            qps_per_set: REMOTE_ARENA_DEFAULT_QPS,
            window_per_qp: REMOTE_ARENA_DEFAULT_WINDOW,
            timeout: DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
            release_in_progress_deadline: None,
            post_commit_release_deadline: None,
        }
    }

    /// Use only with dedicated KV grants whose first RESERVED bytes are
    /// excluded from all prefix and page allocations on the coordinator.
    #[cfg(feature = "dev-gather1519")]
    pub fn for_gather_qualification(mut self) -> Self {
        self.gather = true;
        self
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
        let staged = self.start_cluster_phase1(peers, RemoteArenaOwner::Kv, per_rank_bytes)?;
        self.commit_kv_phase2(staged, SingleSet::Kv, engine_config)
    }

    /// Two-phase `remote-arena/expert-export` attachment (#1518): each Spark allocates the
    /// expert pull's ring and connects one read/write QP set, exactly as for `kv`.
    pub fn attach_expert_export(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedKvRank<D::Backend>>, RemoteArenaControlError> {
        let staged =
            self.start_cluster_phase1(peers, RemoteArenaOwner::ExpertExport, per_rank_bytes)?;
        self.commit_kv_phase2(staged, SingleSet::ExpertExport, engine_config)
    }

    /// Two-phase `remote-arena/engram` cluster attachment across `peers`.
    ///
    /// Adopts each Spark's already-prepopulated Engram `ThpHostArena` (either SparkNest bulk push
    /// or Spark-local parallel mount read) directly as a `REMOTE_READ`-only `ENGRAM_SERVING` MR
    /// with `engram_decode` + `engram_prefill`.
    pub fn attach_engram_serving(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramServingRank<D::Backend>>, RemoteArenaControlError> {
        let staged = self.start_cluster_phase1(peers, RemoteArenaOwner::Engram, per_rank_bytes)?;
        self.commit_engram_serving_phase2(staged, engine_config)
    }

    /// Two-phase `remote-arena/reply-ref` cluster attachment across `peers` (#573 PR5): every rank
    /// adopts its derived table `REMOTE_READ`-only and connects one `reply_ref` QP set; each
    /// returned rank carries the digest from its `RemoteArenaReady`. Callers normally use
    /// [`Self::read_reply_ref_tables`], which also reads, verifies, and releases.
    pub fn attach_reply_ref(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedReplyRefRank<D::Backend>>, RemoteArenaControlError> {
        let staged =
            self.start_cluster_phase1(peers, RemoteArenaOwner::ReplyRef, per_rank_bytes)?;
        let committed = self.commit_single_set_phase2(staged, SingleSet::ReplyRef, engine_config)?;
        let mut attached = Vec::with_capacity(committed.len());
        let mut missing = None;
        for c in committed {
            let Some(digest) = c.reply_ref_digest else {
                missing = Some(c.peer.rank);
                break;
            };
            attached.push(AttachedReplyRefRank {
                rank: c.peer.rank,
                arena_bytes: c.arena_bytes,
                registration_bytes: c.registration_bytes,
                rkey: c.rkey,
                mr_generation: c.mr_generation,
                digest,
                engine: c.engine,
            });
        }
        if let Some(rank) = missing {
            drop(attached);
            let reason = format!("rank {rank} committed reply-ref without a digest");
            let _ = self.release_owner_with_deadline(
                peers,
                RemoteArenaOwner::ReplyRef,
                &reason,
                self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::ReplyRef,
                detail: reason,
            });
        }
        Ok(attached)
    }

    /// Startup reply-ref transport (#573 PR5, R3 §6): attaches `remote-arena/reply-ref` on every
    /// rank of `peers` (rank order, `peers[r].rank == r`), checks each `RemoteArenaReady` digest
    /// against `predicted[r]` (every field but `table_sha256`), RDMA_READs each rank's table into
    /// `landing` slice `r` over its QP set (one 2 MiB `TransferOp` per stripe), verifies the
    /// sha256 of each landed slice in place within `per_rank_timeout` (READ plus verify), then
    /// releases every rank. Every rank is released on failure as well, and any failure (digest,
    /// QP error, timeout, release) is fatal: no partial result and no retry. Returns the
    /// received digests in rank order.
    pub fn read_reply_ref_tables<L: ReplyRefLanding + Sync + ?Sized>(
        &self,
        peers: &[SparkControlPeer],
        landing: &mut L,
        predicted: &[TableDigest],
        per_rank_timeout: Duration,
    ) -> Result<Vec<TableDigest>, RemoteArenaControlError> {
        let result = self.read_reply_ref_tables_attached(peers, landing, predicted, per_rank_timeout);
        let (reason, deadline) = match &result {
            Ok(_) => (
                "reply-ref tables landed and verified".to_owned(),
                self.release_in_progress_deadline.unwrap_or(self.timeout),
            ),
            Err(err) => (format!("reply-ref startup read failed: {err}"), self.rollback_deadline()),
        };
        let released =
            self.release_owner_with_deadline(peers, RemoteArenaOwner::ReplyRef, &reason, deadline);
        match (result, released) {
            (Ok(digests), Ok(())) => Ok(digests),
            (Ok(_), Err(release_err)) => Err(release_err),
            (Err(err), Ok(())) => Err(err),
            (Err(err), Err(release_err)) => {
                tracing::error!(
                    %err,
                    %release_err,
                    "reply-ref release after a failed startup read is incomplete"
                );
                Err(err)
            }
        }
    }

    fn read_reply_ref_tables_attached<L: ReplyRefLanding + Sync + ?Sized>(
        &self,
        peers: &[SparkControlPeer],
        landing: &mut L,
        predicted: &[TableDigest],
        per_rank_timeout: Duration,
    ) -> Result<Vec<TableDigest>, RemoteArenaControlError> {
        let ranks = peers.len();
        let slice_bytes = landing.slice_bytes();
        if ranks == 0 {
            return Err(RemoteArenaControlError::InvalidArgument(
                "reply-ref read requires at least one Spark peer".into(),
            ));
        }
        if landing.ranks() != ranks || predicted.len() != ranks {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "reply-ref read has {ranks} peers, {} landing slices, {} predicted digests",
                landing.ranks(),
                predicted.len()
            )));
        }
        if slice_bytes == 0 || slice_bytes % REMOTE_ARENA_STRIPE_BYTES != 0 {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "reply-ref slice of {slice_bytes} B is not whole 2 MiB stripes"
            )));
        }
        for (idx, (peer, digest)) in peers.iter().zip(predicted).enumerate() {
            if peer.rank != idx {
                return Err(RemoteArenaControlError::InvalidArgument(format!(
                    "reply-ref peers must be in rank order: position {idx} holds rank {}",
                    peer.rank
                )));
            }
            digest
                .validate()
                .map_err(|source| RemoteArenaControlError::ReplyRefDigest { rank: idx, source })?;
            if digest.rank != idx || digest.world != ranks || digest.table_bytes != slice_bytes as u64
            {
                return Err(RemoteArenaControlError::InvalidArgument(format!(
                    "predicted reply-ref digest {idx} is rank {} of {} with {} B; landing expects rank {idx} of {ranks} with {slice_bytes} B",
                    digest.rank, digest.world, digest.table_bytes
                )));
            }
        }

        let mut attached = self.attach_reply_ref(peers, slice_bytes, EngineConfig::default())?;
        for (rank, predicted) in attached.iter().zip(predicted) {
            if rank.arena_bytes != slice_bytes as u64 {
                return Err(RemoteArenaControlError::ReplyRefRead {
                    rank: rank.rank,
                    detail: format!(
                        "Spark serves {} B, landing slice is {slice_bytes} B",
                        rank.arena_bytes
                    ),
                });
            }
            rank.digest.check_against_prediction(predicted).map_err(|source| {
                RemoteArenaControlError::ReplyRefDigest {
                    rank: rank.rank,
                    source,
                }
            })?;
        }

        let region = landing.local_region();
        // The READs carry no transfer hold: the landing is borrowed, so its owner could free it as
        // soon as this returns or unwinds. Armed until every rank proves the NIC is done with it.
        let mut guard = LandingGuard { landing, quiescent: false };
        let shared: &L = guard.landing;
        let mut panicked = false;
        let outcomes: Vec<Result<(), RemoteArenaControlError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = attached
                .iter_mut()
                .map(|rank| {
                    scope.spawn(move || {
                        read_one_reply_ref_rank(rank, shared, region, slice_bytes, per_rank_timeout)
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(rank, handle)| {
                    handle.join().unwrap_or_else(|_| {
                        panicked = true;
                        Err(RemoteArenaControlError::ReplyRefRead {
                            rank,
                            detail: "reply-ref read thread panicked".into(),
                        })
                    })
                })
                .collect()
        });
        for rank in &mut attached {
            if !rank.engine.dma_quiescent() {
                rank.engine.fail_and_drain("reply-ref read ended with READs in flight");
            }
        }
        // A reader that panicked may have left its engine's accounting behind what it posted.
        guard.quiescent = !panicked && attached.iter().all(|rank| rank.engine.dma_quiescent());
        drop(guard);
        if let Some(err) = outcomes.into_iter().find_map(Result::err) {
            return Err(err);
        }
        Ok(attached.into_iter().map(|rank| rank.digest).collect())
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
    /// Refuses `discard_prepopulated == true` for KV, export and writeback arenas up front with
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

    fn start_cluster_phase1(
        &self,
        peers: &[SparkControlPeer],
        owner: RemoteArenaOwner,
        per_rank_bytes: usize,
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
                    self.phase1_start_rank(peer, owner, per_rank_bytes, initiator_caps)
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
        initiator_caps: WireArenaCaps,
    ) -> Phase1RankResult<D::Backend> {
        let mut kv_backend = None;
        let mut dec_backend = None;
        let mut pre_backend = None;
        let mut reply_ref_backend = None;
        let mut req_qps = RequestedQpSets::default();

        let prep: Result<(), RemoteArenaError> = (|| match owner {
            RemoteArenaOwner::Kv | RemoteArenaOwner::ExpertExport | RemoteArenaOwner::ExpertWriteback => {
                // Keep both cards and the readback on one ordered RC send queue.
                let qps = if owner == RemoteArenaOwner::ExpertWriteback { 1 } else { self.qps_per_set };
                let (b, wire) = self.driver.create_initiator_set(qps, self.window_per_qp)?;
                kv_backend = Some(b);
                req_qps.kv = Some(wire);
                Ok(())
            }
            RemoteArenaOwner::Engram => {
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
            RemoteArenaOwner::ReplyRef => {
                let (b, wire) = self
                    .driver
                    .create_initiator_set(self.qps_per_set, self.window_per_qp)?;
                reply_ref_backend = Some(b);
                req_qps.reply_ref = Some(wire);
                Ok(())
            }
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
                reply_ref_digest,
                port_rate_mbps,
                ..
            } => {
                if worker_session_id != peer.worker_session_id
                    || (owner == RemoteArenaOwner::ExpertWriteback && rank != peer.rank)
                {
                    let detail = if worker_session_id != peer.worker_session_id {
                        format!("worker_session_id mismatch: expected {}, got {worker_session_id}", peer.worker_session_id)
                    } else {
                        format!("rank mismatch: expected {}, got {rank}", peer.rank)
                    };
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner,
                            reason: detail.clone(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Phase1RankResult::Failed {
                        rank: peer.rank,
                        refusal: RemoteArenaRefusal::RegistrationFailed {
                            detail,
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
                if (owner == RemoteArenaOwner::ReplyRef) != reply_ref_digest.is_some() {
                    let detail = format!(
                        "RemoteArenaReady({owner:?}) reply_ref_digest presence is {}, expected {}",
                        reply_ref_digest.is_some(),
                        owner == RemoteArenaOwner::ReplyRef
                    );
                    let _ = write_len_frame_until(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner,
                            reason: detail.clone(),
                        },
                        Instant::now() + self.rollback_deadline(),
                    );
                    return Phase1RankResult::Failed {
                        rank: peer.rank,
                        refusal: RemoteArenaRefusal::RegistrationFailed { detail },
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
                    reply_ref_digest,
                    port_rate_mbps: port_rate_mbps.filter(|&mbps| mbps > 0),
                    kv_backend,
                    decode_backend: dec_backend,
                    prefill_backend: pre_backend,
                    reply_ref_backend,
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

    fn commit_kv_phase2(
        &self,
        staged: Vec<StagedStartRank<D::Backend>>,
        set: SingleSet<'_>,
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedKvRank<D::Backend>>, RemoteArenaControlError> {
        Ok(self
            .commit_single_set_phase2(staged, set, engine_config)?
            .into_iter()
            .map(|c| AttachedKvRank {
                rank: c.peer.rank,
                arena_bytes: c.arena_bytes,
                registration_bytes: c.registration_bytes,
                rkey: c.rkey,
                mr_generation: c.mr_generation,
                rdma_device: c.rdma_device,
                rdma_port: c.rdma_port,
                gid_index: c.gid_index,
                mtu: c.mtu,
                negotiated_depth: c.negotiated_depth,
                port_rate_mbps: c.port_rate_mbps,
                engine: c.engine,
            })
            .collect())
    }

    /// Phase 2 for a start that connects one QP set: connects every rank's
    /// initiator set and builds every engine BEFORE sending any `Commit`, aborting every rank on
    /// a local failure, then commits rank by rank, rolling back (Abort the rest, Release the
    /// committed) on a failed `Commit`.
    fn commit_single_set_phase2(
        &self,
        mut staged: Vec<StagedStartRank<D::Backend>>,
        set: SingleSet<'_>,
        engine_config: EngineConfig,
    ) -> Result<Vec<CommittedStartRank<D::Backend>>, RemoteArenaControlError> {
        let owner = set.owner();
        let label = set.label();
        let mut connect_err = None;
        for entry in &mut staged {
            let rank = entry.peer.rank;
            let depth = entry.negotiated_depth;
            let (remote_qps, backend) = entry.single_set(set);
            let Some(remote_qps) = remote_qps else {
                connect_err = Some(format!("rank {rank} missing {label} responder QP descriptors"));
                break;
            };
            if owner == RemoteArenaOwner::ExpertWriteback && (remote_qps.len() != 1 || depth == 0) {
                connect_err = Some(format!("rank {rank} requires one writeback QP with read depth"));
                break;
            }
            let Some(backend) = backend else {
                connect_err = Some(format!("rank {rank} missing local {label} initiator backend"));
                break;
            };
            if let Err(err) = self.driver.connect_initiator_set(backend, remote_qps, depth) {
                connect_err = Some(format!("rank {rank} {label} initiator connect failed: {err}"));
                break;
            }
        }
        if let Some(reason) = connect_err {
            Self::abort_start_ranks_until(
                staged,
                owner,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner,
                detail: reason,
            });
        }

        // Construct every `RemoteArenaEngine` BEFORE sending `Commit` to any rank so any local
        // engine configuration error triggers Phase 2 `Abort` on every rank with zero commits.
        let mut built_engines = Vec::with_capacity(staged.len());
        let mut engine_err = None;
        for entry in &mut staged {
            let backend = entry
                .take_single_backend(set)
                .expect("validated single-set backend");
            match RemoteArenaEngine::new(backend, engine_config).and_then(|mut engine| {
                if let SingleSet::ExpertWriteback(budget) = set {
                    engine.bind_writeback_port(budget)?;
                }
                Ok(engine)
            }) {
                Ok(engine) => built_engines.push(engine),
                Err(err) => {
                    engine_err = Some(format!(
                        "rank {} {label} RemoteArenaEngine::new failed: {err}",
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
                owner,
                &reason,
                Instant::now() + self.rollback_deadline(),
            );
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner,
                detail: reason,
            });
        }

        let mut committed = Vec::with_capacity(staged.len());
        let mut committed_peers = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter().zip(built_engines);
        while let Some((mut entry, engine)) = iter.next() {
            if let Err(err) = self.send_commit(&mut entry.stream, entry.peer, owner) {
                let failed_peer = entry.peer;
                let reason = format!("rank {} Commit({owner:?}) failed: {err}", failed_peer.rank);
                let remaining: Vec<_> = iter.map(|(s, _e)| s).collect();
                drop(committed);
                drop(engine);
                drop(entry);
                committed_peers.push(failed_peer);
                if let Err(release_err) = self.rollback_partial_start_commit(
                    remaining,
                    &committed_peers,
                    owner,
                    &reason,
                ) {
                    tracing::error!(
                        ?owner,
                        %release_err,
                        "Spark release after Commit failure incomplete; arenas may stay committed"
                    );
                }
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner,
                    detail: reason,
                });
            }
            committed_peers.push(entry.peer);
            committed.push(CommittedStartRank {
                peer: entry.peer,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                rkey: entry.rkey,
                mr_generation: entry.mr_generation,
                rdma_device: entry.rdma_device,
                rdma_port: entry.rdma_port,
                gid_index: entry.gid_index,
                mtu: entry.mtu,
                negotiated_depth: entry.negotiated_depth,
                reply_ref_digest: entry.reply_ref_digest,
                port_rate_mbps: entry.port_rate_mbps,
                engine,
            });
        }
        Ok(committed)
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
                self.send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Engram)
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
        &self,
        stream: &mut TcpStream,
        peer: SparkControlPeer,
        owner: RemoteArenaOwner,
    ) -> Result<(), RemoteArenaControlError> {
        let request = RemoteArenaControlRequest::Commit {
            worker_session_id: peer.worker_session_id,
            owner,
        };
        #[cfg(feature = "dev-gather1519")]
        let request = if self.gather && owner == RemoteArenaOwner::Kv {
            RemoteArenaControlRequest::CommitGatherV1 { worker_session_id: peer.worker_session_id }
        } else {
            request
        };
        write_len_frame(stream, &request)?;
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
    reply_ref_digest: Option<TableDigest>,
    port_rate_mbps: Option<u64>,
    kv_backend: Option<B>,
    decode_backend: Option<B>,
    prefill_backend: Option<B>,
    reply_ref_backend: Option<B>,
}

/// The single QP set a fresh arena or reply-ref start connects before commit.
#[derive(Debug, Clone, Copy)]
enum SingleSet<'a> {
    Kv,
    ReplyRef,
    ExpertExport,
    ExpertWriteback(&'a Arc<PortBudget>),
}

impl SingleSet<'_> {
    fn owner(self) -> RemoteArenaOwner {
        match self {
            Self::Kv => RemoteArenaOwner::Kv,
            Self::ReplyRef => RemoteArenaOwner::ReplyRef,
            Self::ExpertExport => RemoteArenaOwner::ExpertExport,
            Self::ExpertWriteback(_) => RemoteArenaOwner::ExpertWriteback,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Kv => "kv",
            Self::ReplyRef => "reply_ref",
            Self::ExpertExport => "expert_export",
            Self::ExpertWriteback(_) => "expert_writeback",
        }
    }
}

impl<B> StagedStartRank<B> {
    fn single_set(&mut self, set: SingleSet<'_>) -> (Option<&[WireQpDesc]>, Option<&mut B>) {
        match set {
            SingleSet::Kv | SingleSet::ExpertExport | SingleSet::ExpertWriteback(_) => {
                (self.remote_qps.kv.as_deref(), self.kv_backend.as_mut())
            }
            SingleSet::ReplyRef => (
                self.remote_qps.reply_ref.as_deref(),
                self.reply_ref_backend.as_mut(),
            ),
        }
    }

    fn take_single_backend(&mut self, set: SingleSet<'_>) -> Option<B> {
        match set {
            SingleSet::Kv | SingleSet::ExpertExport | SingleSet::ExpertWriteback(_) => self.kv_backend.take(),
            SingleSet::ReplyRef => self.reply_ref_backend.take(),
        }
    }
}

/// One rank committed by [`RemoteArenaClusterClient::commit_single_set_phase2`].
struct CommittedStartRank<B: RemoteArenaBackend> {
    peer: SparkControlPeer,
    arena_bytes: u64,
    registration_bytes: u64,
    rkey: u32,
    mr_generation: u64,
    rdma_device: String,
    rdma_port: u32,
    gid_index: u32,
    mtu: u32,
    negotiated_depth: u32,
    reply_ref_digest: Option<TableDigest>,
    port_rate_mbps: Option<u64>,
    engine: RemoteArenaEngine<B>,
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
        /// Optional simulated effective port rate (Mb/s) per responder rank for pacing tests.
        responder_port_rate_mbps: HashMap<usize, u64>,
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
        refuse_responder_open: AtomicBool,
        read_fault: Mutex<Option<(u32, ReadFault)>>,
        pub(super) hang_write_undrained: AtomicBool,
        #[cfg(test)]
        pub(super) on_qp_drop: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        #[cfg(test)]
        pub(super) fail_responder_register: AtomicBool,
        #[cfg(test)]
        pub(super) fail_deregister: AtomicBool,
        #[cfg(test)]
        pub(super) fail_local_deregister: AtomicBool,
        #[cfg(test)]
        pub(super) no_writeback_registrar: AtomicBool,
    }

    /// What happens to the READs against one responder `rkey`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ReadFault {
        #[cfg(test)]
        AccessError,
        #[cfg(test)]
        SuccessWithoutData,
        /// They never complete, and the drain proves quiescence.
        Hang,
        /// They never complete, and neither does the drain.
        HangUndrained,
        /// They never complete, and the QP set cannot be destroyed.
        HangUndestroyed,
        /// The reader's thread panics after it posted.
        Panic,
        /// As `Panic`, and the coordinator panics too when it drains that reader's engine.
        PanicInDrain,
    }

    impl MockControlFabric {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                tables: Mutex::new(FabricTables::default()),
                next_region: AtomicU32::new(1),
                next_rkey: AtomicU32::new(0x10_000),
                next_qpn: AtomicU32::new(100),
                reuse_responder_rkeys: AtomicBool::new(false),
                refuse_responder_open: AtomicBool::new(false),
                read_fault: Mutex::new(None),
                hang_write_undrained: AtomicBool::new(false),
                #[cfg(test)]
                on_qp_drop: Mutex::new(None),
                #[cfg(test)]
                fail_responder_register: AtomicBool::new(false),
                #[cfg(test)]
                fail_deregister: AtomicBool::new(false),
                #[cfg(test)]
                fail_local_deregister: AtomicBool::new(false),
                #[cfg(test)]
                no_writeback_registrar: AtomicBool::new(false),
            })
        }

        /// Drop completions and refuse the drain for subsequent posted WRITEs.
        pub fn hang_writes_undrained(&self, enabled: bool) {
            self.hang_write_undrained.store(enabled, Ordering::Relaxed);
        }

        /// Makes every responder `open_for_stream` fail while set.
        pub fn set_refuse_responder_open(&self, refuse: bool) {
            self.refuse_responder_open.store(refuse, Ordering::Relaxed);
        }

        /// Sets the simulated effective RDMA port rate (Mb/s) reported by responder `rank`
        /// in `RemoteArenaReady`.
        pub fn set_responder_port_rate_mbps(&self, rank: usize, mbps: Option<u64>) {
            let mut tables = self.tables.lock().unwrap();
            match mbps {
                Some(v) => {
                    tables.responder_port_rate_mbps.insert(rank, v);
                }
                None => {
                    tables.responder_port_rate_mbps.remove(&rank);
                }
            }
        }

        /// Applies `fault` to the READs of the first rank whose rkey a READ names from now on.
        pub fn set_read_fault(&self, fault: ReadFault) {
            *self.read_fault.lock().unwrap() = Some((0, fault));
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

        #[cfg(test)]
        pub(super) fn assert_single_control_page(&self) {
            let tables = self.tables.lock().unwrap();
            assert_eq!(tables.local_regions.len(), 1);
            let page = tables.local_regions.values().next().unwrap();
            assert_eq!((page.ptr % 4096, page.bytes), (0, 4096));
            assert_eq!(page.access, RemoteArenaAccess::COORDINATOR_LANDING);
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
            #[cfg(test)]
            if self.fabric.fail_responder_register.load(Ordering::Relaxed) {
                return Err(RemoteArenaError::Backend(
                    "injected registration refusal".into(),
                ));
            }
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
            #[cfg(test)]
            if self.fabric.fail_deregister.load(Ordering::Relaxed) {
                return Err(RemoteArenaError::DeregisterFailed {
                    detail: "injected responder deregistration failure".into(),
                });
            }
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
            #[cfg(test)]
            if let Some(hook) = self.fabric.on_qp_drop.lock().unwrap().take() {
                hook();
            }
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
            if self.fabric.refuse_responder_open.load(Ordering::Relaxed) {
                return Err(RemoteArenaError::Backend("mock responder open refused".into()));
            }
            let port_rate_mbps = self
                .fabric
                .tables
                .lock()
                .unwrap()
                .responder_port_rate_mbps
                .get(&self.rank)
                .copied();
            Ok(ResponderEndpoint {
                registrar: Arc::new(MockResponderRegistrar {
                    fabric: Arc::clone(&self.fabric),
                    rank: self.rank,
                }),
                rdma_device: format!("mlx5_mock_rank{}", self.rank),
                rdma_port: 1,
                gid_index: 3,
                caps: MockControlFabric::mock_caps(),
                port_rate_mbps,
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
            #[cfg(test)]
            if self.fabric.fail_local_deregister.load(Ordering::Relaxed) {
                return Err(RemoteArenaError::DeregisterFailed {
                    detail: "injected initiator deregistration failure".into(),
                });
            }
            self.fabric.deregister_local_region(region)
        }
    }

    impl RemoteArenaInitiatorDriver for MockInitiatorDriver {
        type Backend = MockFabricBackend;

        fn writeback_registrar(self: Arc<Self>) -> Option<Arc<dyn ArenaRegistrar>> {
            #[cfg(test)]
            if self.fabric.no_writeback_registrar.load(Ordering::Relaxed) { return None; }
            Some(self)
        }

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
                    fault: None,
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
    /// validity and access flags (`ENGRAM_SERVING` vs `KV_ARENA`).
    pub struct MockFabricBackend {
        fabric: Arc<MockControlFabric>,
        qp_nums: Vec<u32>,
        window_per_qp: usize,
        pub(super) max_msg_sz: u32,
        connected: bool,
        destroyed: bool,
        fault: Option<ReadFault>,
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
            if opcode == RemoteArenaOpcode::Write && self.fabric.hang_write_undrained.load(Ordering::Relaxed) {
                self.fault = Some(ReadFault::HangUndrained);
                return Ok(ops.len() as u32);
            }
            if opcode == RemoteArenaOpcode::Read {
                if let Some((rkey, fault)) = self.fabric.read_fault.lock().unwrap().as_mut() {
                    if *rkey == 0 {
                        *rkey = ops[0].rkey;
                    }
                    if *rkey == ops[0].rkey {
                        #[cfg(test)]
                        if matches!(*fault, ReadFault::AccessError | ReadFault::SuccessWithoutData) {
                            self.cq.push_back(CuteafdRemoteArenaWc {
                                wr_id: ops[0].wr_id,
                                status: if *fault == ReadFault::AccessError { 10 } else { CUTEAFD_REMOTE_ARENA_WC_SUCCESS },
                                opcode: opcode.as_raw(),
                                qp_num,
                                vendor_err: 0,
                            });
                            return Ok(ops.len() as u32);
                        }
                        self.fault = Some(*fault);
                        if *fault != ReadFault::Panic {
                            return Ok(ops.len() as u32);
                        }
                    }
                }
            }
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
            assert_ne!(self.fault.take_if(|f| *f == ReadFault::Panic), Some(ReadFault::Panic),
                "injected reader panic");
            assert_ne!(self.fault, Some(ReadFault::PanicInDrain), "injected reader panic");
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
            assert_ne!(self.fault, Some(ReadFault::PanicInDrain), "injected drain panic");
            if self.fault == Some(ReadFault::HangUndrained) {
                return Err(RemoteArenaError::Backend("mock drain_qp failed".into()));
            }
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
            if self.fault == Some(ReadFault::HangUndestroyed) {
                return Err(RemoteArenaError::Backend("mock destroy_set failed".into()));
            }
            self.destroyed = true;
            Ok(())
        }
    }

    /// Heap-backed [`ReplyRefLanding`] over one coordinator-registered `LOCAL_WRITE` MR holding
    /// `ranks` contiguous slices (the CPU stand-in for the pinned device-mapped host table).
    pub struct HeapReplyRefLanding {
        buffer: crate::remote_arena::engram::RegisteredHostBuffer,
        ranks: usize,
        slice_bytes: usize,
    }

    impl HeapReplyRefLanding {
        pub fn new(ranks: usize, slice_bytes: usize, registrar: Arc<MockInitiatorDriver>) -> Self {
            let buffer = crate::remote_arena::engram::RegisteredHostBuffer::allocate_and_register(
                ranks * slice_bytes,
                registrar,
            )
            .expect("register heap reply-ref landing");
            Self {
                buffer,
                ranks,
                slice_bytes,
            }
        }
    }

    impl ReplyRefLanding for HeapReplyRefLanding {
        fn local_region(&self) -> u32 {
            self.buffer.region()
        }
        fn ranks(&self) -> usize {
            self.ranks
        }
        fn slice_bytes(&self) -> usize {
            self.slice_bytes
        }
        unsafe fn slice(&self, rank: usize) -> &[u8] {
            assert!(rank < self.ranks);
            // SAFETY: in bounds of the live buffer; the caller proves this slice is quiescent.
            unsafe { std::slice::from_raw_parts(self.buffer.as_ptr().add(rank * self.slice_bytes), self.slice_bytes) }
        }
        fn quarantine(&mut self) {
            self.buffer.quarantine();
        }
    }

    pub fn synthetic_writeback_landing(bytes: usize) -> ThpHostArena {
        ThpHostArena::allocate_spark_remote_arena_with_system(
            RemoteArenaOwner::ExpertWriteback.tag(),
            bytes,
            &SyntheticThpSystem,
        )
        .expect("synthetic writeback landing")
    }

    /// Deterministic reply-ref table of `layers` layers for `rank` (distinct bytes per rank),
    /// in a synthetic 2 MiB THP arena tagged `remote-arena/reply-ref`, plus its valid digest.
    pub fn synthetic_reply_ref_table(
        rank: usize,
        world: usize,
        layers: usize,
    ) -> (ThpHostArena, TableDigest) {
        use cuteafd_core::reply_ref_table::{
            reply_ref_table_bytes, table_sha256_hex, REPLY_REF_EXPERTS, REPLY_REF_HIDDEN,
            REPLY_REF_Q_DTYPE, REPLY_REF_TRANSPORT_VERSION,
        };
        let bytes = reply_ref_table_bytes(layers, REPLY_REF_EXPERTS, REPLY_REF_HIDDEN)
            .expect("reply-ref table bytes") as usize;
        let mut arena = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::ReplyRef.tag(),
            bytes,
            &SyntheticThpSystem,
        )
        .expect("synthetic reply-ref arena");
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((rank as u64 + 1) << 32);
        for chunk in arena.as_mut_slice().chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
        }
        let digest = TableDigest {
            transport_version: REPLY_REF_TRANSPORT_VERSION,
            derivation_version: 1,
            mode: "mean".into(),
            min_rows: 64,
            q_dtype: REPLY_REF_Q_DTYPE.into(),
            sidecar_sha256: "ab".repeat(32),
            source_repo: "Amazon-FMR/Ergo".into(),
            source_revision: "0123456789abcdef0123456789abcdef01234567".into(),
            weight_identity: format!("{:064x}", rank + 1),
            identity_mode: "header-length-test".into(),
            rank,
            world,
            first_served: 1,
            layers,
            experts: REPLY_REF_EXPERTS,
            hidden: REPLY_REF_HIDDEN,
            rank_units_fingerprints: (0..layers)
                .map(|layer| format!("{:064x}", (rank << 16) | layer))
                .collect(),
            table_bytes: bytes as u64,
            table_sha256: table_sha256_hex(arena.as_slice()),
        };
        (arena, digest)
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
    use crate::remote_arena::port_budget::{Class, Limits};
    use super::*;

    use crate::remote_arena::engine::TransferOp;
    use crate::remote_arena::engram::{
        spot_check_spark_engram, RegisteredHostBuffer, RegisteredRowCacheMr, RegisteredScratchPool,
        RemoteEngramLayerReader, SparkRankServingTarget,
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
    use cuteafd_loader_io::{formats::mapped_table::row_cache::RowCache, formats::mapped_table::ReadPriority, formats::mapped_table::TableStats};
    use cuteafd_loader_io::{MappedTable, RowFormat};
    use cuteafd_loader_placement::{EngramTable, SparkEngramReader};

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
    fn peek_default_timeout_matches_control_timeout() {
        assert_eq!(
            DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT,
            DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT
        );
        assert_eq!(DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT, Duration::from_secs(60));
    }

    #[test]
    fn peek_with_timeout_honors_explicit_bound_and_restores_socket_timeout() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // 1. Zero timeout fails closed immediately instead of setting Linux's infinite SO_RCVTIMEO.
        let _silent_zero = TcpStream::connect(addr).unwrap();
        let (srv_zero, _) = listener.accept().unwrap();
        let err = peek_is_remote_arena_control_with_timeout(&srv_zero, Duration::ZERO).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // 2. Silent peer times out near the explicit short bound and restores prior SO_RCVTIMEO.
        let _silent = TcpStream::connect(addr).unwrap();
        let (srv_silent, _) = listener.accept().unwrap();
        let prior = Some(Duration::from_secs(17));
        srv_silent.set_read_timeout(prior).unwrap();
        let started = Instant::now();
        let err = peek_is_remote_arena_control_with_timeout(&srv_silent, Duration::from_millis(60))
            .unwrap_err();
        let elapsed = started.elapsed();
        assert_eq!(
            err.kind(),
            ErrorKind::TimedOut,
            "silent peer timeout must normalize Linux WouldBlock to TimedOut, got {err:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(40) && elapsed < Duration::from_secs(2),
            "expected peek timeout near 60 ms, took {elapsed:?}"
        );
        assert_eq!(srv_silent.read_timeout().unwrap(), prior);

        // 3. Delayed legacy JSON header succeeds when timeout exceeds peer delay.
        let delayed_legacy = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            std::thread::sleep(Duration::from_millis(80));
            s.write_all(b"{\"message\":\"delayed\"}\n").unwrap();
        });
        let (mut srv_legacy, _) = listener.accept().unwrap();
        assert!(
            !peek_is_remote_arena_control_with_timeout(&srv_legacy, Duration::from_secs(2))
                .unwrap()
        );
        let mut line = String::new();
        srv_legacy.read_to_string(&mut line).unwrap();
        assert_eq!(line, "{\"message\":\"delayed\"}\n");
        delayed_legacy.join().unwrap();

        // 4. Split `b"RACT"` header arriving after delay succeeds without consuming bytes.
        let delayed_ract = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            std::thread::sleep(Duration::from_millis(60));
            s.write_all(b"RA").unwrap();
            std::thread::sleep(Duration::from_millis(40));
            s.write_all(b"CTbody").unwrap();
        });
        let (mut srv_ract, _) = listener.accept().unwrap();
        assert!(
            peek_is_remote_arena_control_with_timeout(&srv_ract, Duration::from_secs(2)).unwrap()
        );
        let mut all = Vec::new();
        srv_ract.read_to_end(&mut all).unwrap();
        assert_eq!(all, b"RACTbody");
        delayed_ract.join().unwrap();

        // 5. Partial `b"RA"` prefix that stalls past timeout fails with TimedOut.
        let mut partial = TcpStream::connect(addr).unwrap();
        let (srv_partial, _) = listener.accept().unwrap();
        partial.write_all(b"RA").unwrap();
        let err =
            peek_is_remote_arena_control_with_timeout(&srv_partial, Duration::from_millis(60))
                .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::TimedOut);
        drop(partial);

        // 6. Clean immediate EOF distinguishes CleanEof and maps to Ok(false) without blocking.
        let eof_client = TcpStream::connect(addr).unwrap();
        let (srv_eof, _) = listener.accept().unwrap();
        drop(eof_client);
        assert_eq!(
            peek_control_stream_kind_with_timeout(&srv_eof, Duration::from_secs(2)).unwrap(),
            ControlStreamKind::CleanEof
        );
        assert!(
            !peek_is_remote_arena_control_with_timeout(&srv_eof, Duration::from_secs(2)).unwrap()
        );
    }

    #[test]
    fn fresh_arenas_reject_discard_before_contacting_workers() {
        for owner in [RemoteArenaOwner::Kv, RemoteArenaOwner::ExpertExport, RemoteArenaOwner::ExpertWriteback] {
            let result = release_remote_arena_peers_until(&[], owner, "discard", true, Instant::now());
            assert!(matches!(result, Err(RemoteArenaControlError::InvalidArgument(_))));
        }
    }

    #[test]
    fn writeback_is_single_use_and_isolated_from_kv_and_export() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let host = Arc::new(SparkRemoteArenaHost::new(0, 42, fabric.responder_driver(0, false), None));
        let server = LoopbackSparkControlServer::spawn(Arc::clone(&host));
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let peer = SparkControlPeer { rank: 0, addr: server.addr, worker_session_id: 42 };
        let bytes = REMOTE_ARENA_THP_BYTES;
        let budget = PortBudget::new(Limits::IDLE);
        let attach = |peer, bytes| client.attach_expert_writeback(&[peer], bytes, EngineConfig::default(), &budget);
        assert!(attach(peer, bytes).is_err());
        let mut landing = synthetic_writeback_landing(bytes);
        let original = landing.as_ptr() as usize;
        for (session, rank, extent) in [(41, 0, bytes), (42, 1, bytes), (42, 0, bytes * 2)] {
            let (_, returned) = host
                .arm_expert_writeback(session, rank, extent, landing)
                .unwrap_err();
            assert_eq!(returned.as_ptr() as usize, original);
            landing = returned;
        }
        host.arm_expert_writeback(42, 0, bytes, landing)
            .map_err(|(e, _)| e)
            .unwrap();
        assert!(host
            .arm_expert_writeback(42, 0, bytes, synthetic_writeback_landing(bytes))
            .is_err());
        let closed = PortBudget::new(Limits::IDLE);
        closed.quarantine_writeback();
        assert!(matches!(
            client.attach_expert_writeback(&[peer], bytes, EngineConfig::default(), &closed),
            Err(RemoteArenaControlError::InvalidArgument(_))
        ));
        assert!(fabric.responder_register_history().is_empty());
        assert!(attach(SparkControlPeer { worker_session_id: 41, ..peer }, bytes).is_err());
        assert!(attach(peer, 2 * bytes).is_err());
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert!(host.pin_expert_writeback().is_none());

        let kv = client.attach_kv(&[peer], bytes, EngineConfig::default()).unwrap();
        let export = client.attach_expert_export(&[peer], bytes, EngineConfig::default()).unwrap();
        assert!(host.bind_migration_owner(&"ab".repeat(32), migration::OwnerWake::new().unwrap()).is_err());
        let mut wb = attach(peer, bytes).unwrap();
        assert!(client.release_owner(&[peer], RemoteArenaOwner::ExpertWriteback, "bypass").is_err());
        assert_eq!(fabric.live_remote_mr_count(), 3);
        let pin = host.pin_expert_writeback().unwrap();
        assert!(host.pin_expert_writeback().is_none());
        assert!(!pin.retired_after_drain());
        assert_eq!(host.expert_writeback_generation(), 1);
        assert_eq!(pin.address, original);
        assert_eq!(pin.bytes, bytes);
        let rank = &wb.ranks()[0];
        assert_eq!(pin.mr_generation, rank.mr_generation);
        assert_ne!(rank.rkey, kv[0].rkey);
        assert_ne!(rank.rkey, export[0].rkey);
        let (registered_rank, access, key) = fabric.responder_register_history()[2];
        assert_eq!((registered_rank, key), (0, rank.rkey));
        assert!(access.has_local_write() && access.has_remote_write() && access.has_remote_read());
        let mut source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
        source.as_mut_slice()[0] = 73;
        assert_eq!(rank.engine.backend().num_qps(), 1);
        assert_eq!(kv[0].engine.backend().num_qps(), REMOTE_ARENA_DEFAULT_QPS as usize);
        assert!(wb.image(0, 4095, 4095, 0).is_err());
        assert!(wb.image(0, 4096, 4097, 0).is_err());
        assert!(wb.image(0, bytes as u64, 4096, 0).is_err());
        let mut image = wb.image(0, 4096, 4096, 0).unwrap();
        assert_eq!(image.try_write(0, source.region(), 0, 2048, Box::new(source)).unwrap(), 2048);
        assert!(image.try_fence(0).is_err(), "missing second card");
        let mut second = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
        second.as_mut_slice()[16] = 91;
        assert!(image.try_write(1, second.region(), 16, 2049, Box::new(())).is_err());
        assert_eq!(image.try_write(1, second.region(), 16, 2048, Box::new(second)).unwrap(), 2048);
        assert!(!image.try_fence(0).unwrap(), "READ completion required");
        assert!(!budget.drain(0), "readback owns a port credit");
        assert!(image.try_fence(0).unwrap());
        assert!(budget.drain(0));
        budget.resume(0);
        wb.release("done").unwrap();
        assert!(pin.retired_after_drain());
        assert_eq!(host.expert_writeback_generation(), 2);
        assert_eq!(host.expert_export_generation(), 1);
        assert!(host.has_committed_kv());
        assert_eq!(fabric.live_remote_mr_count(), 2);
        assert_eq!(fabric.live_responder_qp_sets(), 2);
        assert!(host.pin_expert_writeback().is_none());
        // SAFETY: the write completed and the pin keeps the retired mapping alive.
        assert_eq!(unsafe { (pin.address as *const u8).read_volatile() }, 73);
        // SAFETY: both writes completed and the pin is still held.
        assert_eq!(unsafe { (pin.address as *const u8).add(2048).read_volatile() }, 91);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        // SAFETY: the worker did not register this mapping with CUDA and has stopped reading it.
        unsafe { pin.unpin() };
        assert_eq!(unregistered_thp_bytes(), 0);
        assert!(host
            .arm_expert_writeback(42, 0, bytes, synthetic_writeback_landing(bytes))
            .is_err());
        assert!(attach(peer, bytes).is_err());
        drop((kv, export));
        for owner in [RemoteArenaOwner::Kv, RemoteArenaOwner::ExpertExport] {
            client.release_owner(&[peer], owner, "done").unwrap();
        }
        assert_eq!(fabric.live_remote_mr_count(), 0);
    }

    fn arm_writeback(host: &SparkRemoteArenaHost<MockResponderDriver>, session: u64, rank: usize) {
        let bytes = REMOTE_ARENA_THP_BYTES;
        host.arm_expert_writeback(session, rank, bytes, synthetic_writeback_landing(bytes))
            .map_err(|(e, _)| e)
            .unwrap();
    }

    #[test]
    fn writeback_failed_open_or_registration_consumes_and_unmaps_the_reserved_landing() {
        let _guard = thp_lifecycle_test_guard();
        let before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);
        for fail_open in [true, false] {
            let fabric = MockControlFabric::new();
            let (server, peer) = armed_writeback_server(&fabric, 0);
            let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
            let budget = PortBudget::new(Limits::IDLE);
            let bytes = REMOTE_ARENA_THP_BYTES;
            let attach =
                || client.attach_expert_writeback(&[peer], bytes, EngineConfig::default(), &budget);
            assert_eq!(unregistered_thp_bytes(), bytes as u64);
            fabric.set_refuse_responder_open(fail_open);
            fabric
                .fail_responder_register
                .store(!fail_open, Ordering::Relaxed);
            let error = attach().err().expect("injected refusal").to_string();
            assert!(
                error.contains(if fail_open {
                    "open refused"
                } else {
                    "registration refusal"
                }),
                "{error}"
            );
            assert_eq!(unregistered_thp_bytes(), 0);
            fabric.set_refuse_responder_open(false);
            fabric
                .fail_responder_register
                .store(false, Ordering::Relaxed);
            assert!(attach().is_err());
            assert!(server.host.pin_expert_writeback().is_none());
            assert!(fabric.responder_register_history().is_empty());
            assert_eq!(
                memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
                before
            );
        }
    }

    #[test]
    fn writeback_unpin_during_qp_teardown_retires_exactly_once() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let host = Arc::new(SparkRemoteArenaHost::new(0, 42, fabric.responder_driver(0, false), None));
        let server = LoopbackSparkControlServer::spawn(Arc::clone(&host));
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let peer = SparkControlPeer { rank: 0, addr: server.addr, worker_session_id: 42 };
        arm_writeback(&host, 42, 0);
        let budget = PortBudget::new(Limits::IDLE);
        let wb = client.attach_expert_writeback(
            &[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        let pin = host.pin_expert_writeback().unwrap();
        let during = Arc::clone(&host);
        *fabric.on_qp_drop.lock().unwrap() = Some(Box::new(move || {
            assert!(matches!(during.state.lock().unwrap().writeback.slot, OwnerSlot::InProgress));
            assert!(!pin.retired_after_drain());
            // SAFETY: no device registered this mapping and this worker is done.
            unsafe { pin.unpin() };
            assert_eq!(during.expert_writeback_generation(), 1);
            assert!(during.pin_expert_writeback().is_none());
        }));
        wb.release("concurrent unpin").unwrap();
        assert!(fabric.on_qp_drop.lock().unwrap().is_none());
        assert_eq!(host.expert_writeback_generation(), 2);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    fn armed_writeback_server(
        fabric: &Arc<MockControlFabric>,
        rank: usize,
    ) -> (LoopbackSparkControlServer<MockResponderDriver>, SparkControlPeer) {
        let worker_session_id = 42 + rank as u64;
        let host = Arc::new(SparkRemoteArenaHost::new(
            rank,
            worker_session_id,
            fabric.responder_driver(rank, true),
            None,
        ));
        arm_writeback(&host, worker_session_id, rank);
        // Join all RPC handling on drop so only an abandoned pin can retain the host.
        let server = LoopbackSparkControlServer::spawn_serial(host);
        let peer = SparkControlPeer { rank, addr: server.addr, worker_session_id };
        (server, peer)
    }

    #[test]
    fn writeback_deregister_failure_retires_generation_and_retains_backing() {
        if !in_health_fault_child("writeback_deregister_failure_retires_generation_and_retains_backing") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let wb = client.attach_expert_writeback(
            &[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        let pin = server.host.pin_expert_writeback().unwrap();
        fabric.fail_deregister.store(true, Ordering::Relaxed);
        let error = wb.release("injected deregistration failure").unwrap_err();
        assert!(!pin.retired_after_drain());
        assert!(error.to_string().contains("injected responder deregistration failure"), "{error}");
        assert_eq!(server.host.expert_writeback_generation(), 2);
        assert!(server.host.pin_expert_writeback().is_none());
        // SAFETY: the mapping was never registered with CUDA, and no worker still reads it.
        unsafe { pin.unpin() };
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(fabric.live_remote_mr_count(), 1);
        let bytes = REMOTE_ARENA_THP_BYTES;
        assert!(server
            .host
            .arm_expert_writeback(42, 0, bytes, synthetic_writeback_landing(bytes))
            .is_err());
    }

    #[test]
    fn writeback_abandoned_pin_retains_retired_mapping() {
        if !in_health_fault_child("writeback_abandoned_pin_retains_retired_mapping") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let wb = client.attach_expert_writeback(
            &[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        let pin = server.host.pin_expert_writeback().unwrap();
        let host = Arc::downgrade(&server.host);
        drop(pin);
        wb.release("abandoned worker").unwrap();
        drop(server);
        assert!(host.upgrade().is_some());
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(unregistered_thp_bytes(), REMOTE_ARENA_THP_BYTES as u64);
    }

    #[test]
    fn writeback_refuses_invalid_geometry_and_missing_registrar_before_reservation() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_server, peer) = armed_writeback_server(&fabric, 0);
        let driver = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&driver));
        let budget = PortBudget::new(Limits::IDLE);
        for (count, extra) in [
            (0, None),
            (2, None),
            (1, Some("engram_decode")),
            (1, Some("engram_prefill")),
            (1, Some("reply_ref")),
        ] {
            let mut stream = TcpStream::connect(peer.addr).unwrap();
            configure_control_stream(&stream, Duration::from_secs(30)).unwrap();
            stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
            write_len_frame(
                &mut stream,
                &RemoteArenaControlRequest::RemoteArenaStart {
                    protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                    worker_session_id: peer.worker_session_id,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::ExpertWriteback,
                    arena_bytes: REMOTE_ARENA_THP_BYTES as u64,
                    initiator_caps: driver.caps().into(),
                    qp_sets: RequestedQpSets {
                        kv: Some(dummy_wire_qps(count)),
                        engram_decode: (extra == Some("engram_decode")).then(|| dummy_wire_qps(1)),
                        engram_prefill: (extra == Some("engram_prefill")).then(|| dummy_wire_qps(1)),
                        reply_ref: (extra == Some("reply_ref")).then(|| dummy_wire_qps(1)),
                    },
                },
            )
            .unwrap();
            let expected = if extra.is_some() { "forbids" } else { "exactly one RC QP" };
            assert!(matches!(read_len_frame::<RemoteArenaControlResponse>(&mut stream).unwrap(),
                RemoteArenaControlResponse::Refused {
                    reason: RemoteArenaRefusal::RegistrationFailed { detail }, ..
                } if detail.contains(expected)));
        }
        for (qps, max_msg, limit) in [(2, 8, None), (1, 7, None), (1, 8, Some(0))] {
            let (mut backend, _) = driver.create_initiator_set(qps, 8).unwrap();
            backend.max_msg_sz = max_msg;
            let mut engine = RemoteArenaEngine::new(backend, EngineConfig {
                max_inflight_write_bytes: limit, ..Default::default()
            }).unwrap();
            assert!(engine.bind_writeback_port(&budget).is_err());
        }
        let attach = |config| client.attach_expert_writeback(&[peer], REMOTE_ARENA_THP_BYTES, config, &budget);
        assert!(attach(EngineConfig { max_inflight_write_bytes: Some(0), ..Default::default() }).is_err());
        fabric.no_writeback_registrar.store(true, Ordering::Relaxed);
        assert!(attach(EngineConfig::default()).is_err());
        fabric.no_writeback_registrar.store(false, Ordering::Relaxed);
        assert!(fabric.responder_register_history().is_empty());
        let wb = attach(EngineConfig::default()).unwrap();
        fabric.assert_single_control_page();
        wb.release("done").unwrap();
    }

    #[test]
    fn writeback_partial_writes_and_read_credit_backpressure() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let mut wb = client.attach_expert_writeback(&[peer], REMOTE_ARENA_THP_BYTES,
            EngineConfig { max_inflight_write_bytes: Some(8), ..Default::default() }, &budget).unwrap();
        let source = Arc::new(RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap());
        let mut image = wb.image(0, 4096, 16, 0).unwrap();
        let write = budget.try_pull_write_chunk(1, 16, None).unwrap();
        assert_eq!(image.try_write(0, source.region(), 0, 16, Box::new(source.clone())).unwrap(), 0);
        drop(write);
        assert_eq!(image.try_write(0, source.region(), 0, 16, Box::new(source.clone())).unwrap(), 8);
        assert!(image.poll_once().unwrap());
        assert_eq!(Arc::strong_count(&source), 1);
        assert_eq!(image.try_write(1, source.region(), 8, 8, Box::new(source)).unwrap(), 8);
        assert!(budget.drain(0));
        assert!(!image.try_fence(0).unwrap());
        assert!(image.poll_once().unwrap());
        budget.resume(0);
        assert!(!image.try_fence(0).unwrap());
        assert!(image.try_fence(0).unwrap());
        wb.release("done").unwrap();
    }

    #[test]
    fn writeback_dropped_image_requires_cross_rank_quiescence() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_first, peer0) = armed_writeback_server(&fabric, 0);
        let (_second, peer1) = armed_writeback_server(&fabric, 1);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let mut wb = client.attach_expert_writeback(&[peer0, peer1], REMOTE_ARENA_THP_BYTES,
            EngineConfig::default(), &budget).unwrap();
        for read in [false, true] {
            {
                let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
                let mut image = wb.image(0, 4096, if read { 8 } else { 16 }, 0).unwrap();
                assert_eq!(image.try_write(0, source.region(), 0, 8, Box::new(source)).unwrap(), 8);
                if read { assert!(!image.try_fence(0).unwrap()); }
            }
            assert!(wb.image(1, 4096, 8, 0).is_err());
            assert!(!budget.drain(0));
            assert!(wb.poll_once().unwrap());
            assert!(budget.drain(0));
            budget.resume(0);
            assert!(wb.image(1, 4096, 8, 0).is_ok());
        }
        wb.release("done").unwrap();
    }

    #[test]
    fn writeback_closed_port_reaps_then_rejects_progress() {
        let _guard = thp_lifecycle_test_guard();
        for read in [false, true] {
            let fabric = MockControlFabric::new();
            let (_server, peer) = armed_writeback_server(&fabric, 0);
            let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
            let budget = PortBudget::new(Limits::IDLE);
            let mut wb = client.attach_expert_writeback(&[peer], REMOTE_ARENA_THP_BYTES,
                EngineConfig::default(), &budget).unwrap();
            let source = Arc::new(RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap());
            let mut image = wb.image(0, 4096, if read { 8 } else { 16 }, 0).unwrap();
            assert_eq!(image.try_write(0, source.region(), 0, 8, Box::new(source.clone())).unwrap(), 8);
            if read { assert!(!image.try_fence(0).unwrap()); }
            budget.quarantine_writeback();
            if read {
                assert!(matches!(image.try_fence(0), Err(RemoteArenaError::Terminal { .. })));
            } else {
                assert!(matches!(image.try_write(0, source.region(), 8, 8, Box::new(source)),
                    Err(RemoteArenaError::Terminal { .. })));
            }
            assert!(budget.drain(0));
            assert!(matches!(wb.image(0, 4096, 8, 0), Err(RemoteArenaError::Terminal { .. })));
            wb.release("closed").unwrap();
        }
    }

    #[test]
    fn writeback_read_access_error_proves_drain_and_releases_page() {
        if !in_health_fault_child("writeback_read_access_error_proves_drain_and_releases_page") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let mut wb = client.attach_expert_writeback(&[peer], REMOTE_ARENA_THP_BYTES,
            EngineConfig::default(), &budget).unwrap();
        for fault in [None, Some(ReadFault::SuccessWithoutData), Some(ReadFault::AccessError)] {
            if let Some(fault) = fault { fabric.set_read_fault(fault); }
            let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
            let mut image = wb.image(0, 4096, 8, 0).unwrap();
            assert_eq!(image.try_write(0, source.region(), 0, 8, Box::new(source)).unwrap(), 8);
            assert!(!image.try_fence(0).unwrap());
            let result = image.try_fence(0);
            match fault {
                None => assert!(result.unwrap()),
                Some(ReadFault::SuccessWithoutData) => assert!(matches!(result,
                    Err(RemoteArenaError::ProtocolViolation { .. })), "must poison even on retry"),
                _ => assert!(matches!(result, Err(RemoteArenaError::CompletionError { status: 10, .. }))),
            }
        }
        assert!(wb.ranks()[0].engine.dma_quiescent());
        assert!(budget.drain(0));
        assert!(!budget.closed());
        wb.release("read error").unwrap();
        assert_eq!(fabric.live_local_mr_count(), 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
    }

    fn writeback_page_bytes() -> usize {
        memory_ledger::snapshot().by_owner(memory_ledger::Space::Pinned, -1)
            .get(cuteafd_core::expert_cache::OWNER_WRITEBACK_WORDS).copied().unwrap_or(0)
    }

    fn assert_writeback_page(receipt: &cuteafd_loader_placement::placement::planner::Receipt) {
        let allocation = &receipt.allocation;
        assert_eq!(allocation.location, cuteafd_loader_placement::placement::planner::Location::PINNED);
        assert_eq!(allocation.bytes, 4096);
        assert_eq!(allocation.alignment, 4096);
        assert_eq!(receipt.address % allocation.alignment, 0);
        let records = memory_ledger::allocations();
        assert_eq!(records.iter().filter(|r| {
            r.key.space == memory_ledger::Space::Pinned && r.key.device == -1
                && r.key.owner == Some(allocation.group.as_str())
                && r.address as u64 == receipt.address && r.bytes as u64 == allocation.bytes
        }).count(), 1);
        let header = format!("{:x}-{:x} rw-p ", receipt.address, receipt.address + allocation.bytes);
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        assert!(smaps.lines().any(|line| line.starts_with(&header)), "missing isolated VMA {header}");
    }

    #[test]
    fn writeback_failed_local_deregistration_retains_mapping_and_receipt() {
        if !in_health_fault_child("writeback_failed_local_deregistration_retains_mapping_and_receipt") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let wb = client.attach_expert_writeback(
            &[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        let receipt = wb.readback_receipt("cache.writeback_words");
        fabric.fail_local_deregister.store(true, Ordering::Relaxed);
        wb.release("done").unwrap();
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_local_mr_count(), 1);
        assert_writeback_page(&receipt);
    }

    #[test]
    fn writeback_commit_needs_all_rank_readbacks_and_matching_apply_receipts() -> anyhow::Result<()> {
        use migration::{Cutoff, Operation, OwnerWake, Receipt, Refusal, Transaction};
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let digest = "ab".repeat(32);
        let mut servers = Vec::new();
        let mut peers = Vec::new();
        let mut owners = Vec::new();
        for rank in 0..2 {
            let session = 42 + rank as u64;
            let host = Arc::new(SparkRemoteArenaHost::new(
                rank, session, fabric.responder_driver(rank, true), None,
            ));
            arm_writeback(&host, session, rank);
            owners.push(host.bind_migration_owner(&digest, OwnerWake::new()?)?);
            let server = LoopbackSparkControlServer::spawn(host);
            peers.push(SparkControlPeer { rank, addr: server.addr, worker_session_id: session });
            servers.push(server);
        }
        let mut wb = RemoteArenaClusterClient::new(fabric.initiator_driver()).attach_expert_writeback(
            &peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &PortBudget::new(Limits::IDLE),
        )?;
        let pins: Vec<_> = servers.iter().map(|s| s.host.pin_expert_writeback().unwrap()).collect();
        let timeout = Duration::from_secs(5);
        let deadline = || Instant::now() + timeout;
        let cutoff = Cutoff { published_epoch: 1, last_replies: [Some(0); 8] };
        let tx = [0, 1].map(|rank| Transaction {
            promotion_id: 1, epoch: 0, layer: 5, promote: 22, victim: 25,
            slot_generation: 3 + rank, stride: 4096, bytes: 4096 - rank * 256,
        });
        let mut group = vec![
            wb.drain_client(0, &digest, tx[0], cutoff)?,
            wb.drain_client(1, &digest, tx[1], cutoff)?,
        ];
        std::thread::scope(|scope| -> anyhow::Result<()> {
            for (rank, owner) in owners.into_iter().enumerate() {
                scope.spawn(move || {
                    for (expected, reply) in [
                        (Operation::Drain(tx[rank], cutoff), Ok(Receipt::Drained(cutoff))),
                        // Apply completed but its receipt was unavailable. The client
                        // must recover through Status without applying a second time.
                        (Operation::Apply(tx[rank], cutoff), Err(Refusal::Unavailable)),
                        (Operation::Status(tx[rank]), Ok(Receipt::Applied(cutoff))),
                        (Operation::Commit(tx[rank]), Ok(Receipt::Committed(cutoff))),
                    ] {
                        owner.wake.wait(timeout).unwrap();
                        owner.try_next().expect("owner request").respond(|req| {
                            assert_eq!(req.operation, expected);
                            reply
                        });
                    }
                });
            }
            for rank in 0..2 {
                let client = &mut group[rank];
                assert!(client.request(false, deadline())?);
                let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver())?;
                assert!(!client.advance_image(&mut wb, rank, &digest, tx[rank], |image| {
                    let bytes = tx[rank].bytes as u32;
                    assert_eq!(image.try_write(0, source.region(), 0, bytes, Box::new(source))?, bytes);
                    image.try_seal(0).map(|_| ())
                })?);
                assert!(client.request(false, deadline()).is_err(), "READ still pending");
                assert!(wb.image(rank, 4096, tx[rank].bytes, 0).is_err());
                assert!(client.advance_image(&mut wb, rank, &digest, tx[rank], |image| image.try_seal(0).map(|_| ()))?);
                assert!(wb.begin_commits(&mut group).is_err(), "missing Apply");
                assert!(matches!(group[rank].request(false, deadline()),
                    Err(RemoteArenaControlError::MigrationRefused(Refusal::Unavailable))));
                assert!(wb.begin_commits(&mut group).is_err(), "unconfirmed Apply");
                assert!(group[rank].request(true, deadline())?);
            }
            assert!(wb.begin_commits(&mut group[..1]).is_err());
            group.swap(0, 1);
            assert!(wb.begin_commits(&mut group).is_err());
            group.swap(0, 1);
            wb.begin_commits(&mut group)?;
            assert!(group[0].request(false, deadline())?);
            assert!(wb.committed_transactions(&group).is_err());
            assert!(group[1].request(false, deadline())?);
            assert_eq!(wb.committed_transactions(&group)?, tx);
            Ok(())
        })?;
        wb.release("committed")?;
        for pin in pins {
            assert!(pin.retired_after_drain());
            // SAFETY: No GPU registration. Both ranks completed readback and release.
            unsafe { pin.unpin() };
        }
        Ok(())
    }

    #[test]
    fn writeback_fence_checks_only_the_previous_ready_word() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_first, peer0) = armed_writeback_server(&fabric, 0);
        let (server, peer) = armed_writeback_server(&fabric, 1);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let before = writeback_page_bytes();
        let mut wb = client.attach_expert_writeback(
            &[peer0, peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        assert_eq!(writeback_page_bytes(), before + 4096);
        assert_writeback_page(&wb.readback_receipt("cache.writeback_words"));
        let pin = server.host.pin_expert_writeback().unwrap();
        // SAFETY: the aligned worker stamp is inside the pinned, idle mapping.
        unsafe { (pin.address as *mut u64).add(4096 / 8).write(37u64.to_le()) };
        for expected in [37, 38] {
            let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
            let mut image = wb.image(1, 4096, 16, expected).unwrap();
            assert_eq!(image.try_write(0, source.region(), 0, 16, Box::new(source)).unwrap(), 16);
            assert!(!image.try_fence(0).unwrap());
            if expected == 37 {
                assert!(image.try_fence(0).unwrap());
            } else {
                assert!(matches!(image.try_fence(0), Err(RemoteArenaError::ProtocolViolation { .. })));
            }
        }
        wb.release("done").unwrap();
        assert_eq!(writeback_page_bytes(), before);
        // SAFETY: no CUDA registration or work and both readbacks completed.
        unsafe { pin.unpin() };
        assert_eq!(fabric.live_remote_mr_count(), 0);
    }

    #[test]
    fn writeback_unproven_readback_retains_page_and_credit() {
        if !in_health_fault_child("writeback_unproven_readback_retains_page_and_credit") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (_server, peer) = armed_writeback_server(&fabric, 0);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let before = writeback_page_bytes();
        let mut wb = client.attach_expert_writeback(
            &[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        fabric.set_read_fault(ReadFault::HangUndrained);
        let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
        let mut image = wb.image(0, 4096, 16, 0).unwrap();
        assert_eq!(image.try_write(0, source.region(), 0, 16, Box::new(source)).unwrap(), 16);
        assert!(!image.try_fence(0).unwrap());
        assert!(!image.try_fence(0).unwrap(), "initial page contents cannot satisfy the fence");
        assert_eq!(wb.ranks()[0].engine.in_flight_read_bytes(), 8);
        assert!(wb.release("unproven readback").is_err());
        assert_eq!(writeback_page_bytes(), before + 4096);
        assert!(budget.closed());
        assert!(!budget.drain(0));
        assert_eq!(fabric.live_local_mr_count(), 1);
        assert_eq!(fabric.live_remote_mr_count(), 1);
    }

    #[test]
    fn writeback_unproven_drain_retains_source_and_spark() {
        if !in_health_fault_child("writeback_unproven_drain_retains_source_and_spark") { return; }
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let (first, peer0) = armed_writeback_server(&fabric, 0);
        let (second, peer1) = armed_writeback_server(&fabric, 1);
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let budget = PortBudget::new(Limits::IDLE);
        let mut wb = client.attach_expert_writeback(
            &[peer0, peer1], REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &budget,
        ).unwrap();
        for rank in 0..2 {
            let source = RegisteredHostBuffer::allocate_and_register(4096, fabric.initiator_driver()).unwrap();
            fabric.hang_writes_undrained(rank == 1);
            let mut image = wb.image(rank, 4096, 4096, 0).unwrap();
            assert_eq!(image.try_write(0, source.region(), 0, 4096, Box::new(source)).unwrap(), 4096);
            assert!(!image.try_fence(0).unwrap());
            if rank == 0 {
                assert!(image.try_fence(0).unwrap());
            }
        }
        assert_eq!(wb.ranks()[1].engine.in_flight_read_bytes(), 0, "no READ past a hung WRITE");
        assert!(wb.release("fault").is_err());
        assert!(budget.closed());
        assert!(budget.try_write(Class::Miss, 1, 4096).is_none());
        assert!(budget.try_read(Class::Miss, 0, 1, 64).is_none());
        assert_eq!(first.host.expert_writeback_generation(), 1);
        assert_eq!(second.host.expert_writeback_generation(), 1);
        assert!(!budget.drain(0), "the failed write still owns its credit");
        assert_eq!(fabric.live_local_mr_count(), 1);
        assert_eq!(fabric.live_remote_mr_count(), 2);
        assert_eq!(fabric.live_responder_qp_sets(), 2);
        assert!(crate::health::failure_reason().is_some());
    }

    #[test]
    fn expert_export_attaches_like_kv_and_a_pinned_arena_outlives_its_release() {
        let _guard = thp_lifecycle_test_guard();
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);
        let fabric = MockControlFabric::new();
        let server = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            1000,
            fabric.responder_driver(0, false),
            None,
        )));
        let host = &server.host;
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver())
            .with_timeout(Duration::from_secs(30));
        let peers = vec![SparkControlPeer {
            rank: 0,
            addr: server.addr,
            worker_session_id: 1000,
        }];
        let bytes = 4 * REMOTE_ARENA_THP_BYTES;
        assert_eq!((host.expert_export_generation(), host.pin_expert_export()), (0, None));

        let attached = client
            .attach_expert_export(&peers, bytes, EngineConfig::default())
            .expect("the ring attaches");
        assert_eq!((attached.len(), attached[0].arena_bytes), (1, bytes as u64));
        assert_eq!(host.expert_export_generation(), 1);
        assert!(!host.has_committed_kv(), "kv is its own owner");
        let (ptr, len) = host.pin_expert_export().expect("committed");
        assert_eq!(len, bytes);
        let err = client
            .attach_expert_export(&peers, bytes, EngineConfig::default())
            .err()
            .expect("a second ring is refused while one is committed");
        assert!(matches!(err, RemoteArenaControlError::TwoPhaseAborted { owner: RemoteArenaOwner::ExpertExport, .. }));
        // kv attaches beside it and is released on its own.
        let kv = client
            .attach_kv(&peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .expect("kv beside the ring");
        drop(kv);
        client
            .release_owner(&peers, RemoteArenaOwner::Kv, "test")
            .expect("kv release");
        assert_eq!(host.expert_export_generation(), 1);

        // The worker still copies into the ring: a release keeps the memory mapped.
        drop(attached);
        client
            .release_owner(&peers, RemoteArenaOwner::ExpertExport, "test")
            .expect("ring release");
        assert_eq!(host.expert_export_generation(), 2);
        assert!(host.pin_expert_export().is_none());
        // The QP set and the network card's registration are gone before the memory goes.
        assert_eq!((fabric.live_responder_qp_sets(), fabric.live_remote_mr_count()), (0, 0));
        assert!(memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1) >= pinned_before + bytes);
        // SAFETY: the retired arena is still mapped until `unpin_expert_export`.
        unsafe { (ptr as *mut u8).write_volatile(7) };

        // A new attach gets a new arena while the old one is still retired.
        let again = client
            .attach_expert_export(&peers, bytes, EngineConfig::default())
            .expect("the ring attaches again");
        assert_eq!(host.expert_export_generation(), 3);
        // SAFETY: the test never registered the arenas with CUDA and reads none after this.
        unsafe { host.unpin_expert_export() };
        assert!(host.pin_expert_export().is_some(), "only the retired arena went");
        drop(again);
        client
            .release_owner(&peers, RemoteArenaOwner::ExpertExport, "test")
            .expect("second release");
        // SAFETY: as above.
        unsafe { host.unpin_expert_export() };
        assert_eq!(memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1), pinned_before);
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

    // These faults deliberately trip the production process-wide health latch.
    // Run the entire test (including its teardown) in a fresh process.
    fn in_health_fault_child(test: &str) -> bool {
        const CHILD: &str = "CUTEAFD_TEST_REMOTE_ARENA_FAULT_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(test) {
            assert!(crate::health::failure_reason().is_none());
            return true;
        }
        let before = crate::health::failure_reason();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("remote_arena::control::tests::{test}"), "--nocapture"])
            .env(CHILD, test)
            .output()
            .expect("run isolated RemoteArena fault");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated {test} failed: {stdout}\n{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(crate::health::failure_reason(), before);
        false
    }

    #[test]
    fn engram_prepopulated_serving_full_lifecycle() {
        if !in_health_fault_child("engram_prepopulated_serving_full_lifecycle") { return; }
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

        // === Prepopulated Engram -> direct REMOTE_READ-only ENGRAM_SERVING ===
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
                .attach_engram_serving(&peers, rank_bytes, EngineConfig::default())
                .expect("prepopulated Engram must commit directly as ENGRAM_SERVING");
            assert_eq!(serving.len(), 2);
            // Every registration was ENGRAM_SERVING (REMOTE_READ only)!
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
                    &[
                        &t0 as &dyn cuteafd_loader_io::SpotCheckTable,
                        &t1 as &dyn cuteafd_loader_io::SpotCheckTable,
                    ],
                    &col_map,
                    &mut targets,
                    &mut readback,
                    Duration::from_secs(30),
                )
                .unwrap();
                assert_eq!(report.tables_dropped_cached, 2);
                assert!(report.rows_checked >= 2048);
            }

            // Wire RemoteEngramLayerReader and verify byte-exact cached + uncached reads!
            let r0_serving_rkey = serving[0].serving_rkey;
            let serving_rkeys: Vec<u32> = serving.iter().map(|r| r.serving_rkey).collect();
            let mut decode_engines = Vec::new();
            let mut prefill_engines = Vec::new();
            for r in serving {
                decode_engines.push(Arc::new(Mutex::new(r.decode_engine)));
                prefill_engines.push(Arc::new(Mutex::new(r.prefill_engine)));
            }
            let r0_decode = Arc::clone(&decode_engines[0]);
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
            drop(read_handle);
            drop(reader);

            // Attempting an RDMA WRITE to the read-only serving_rkey MUST fail closed!
            {
                let mut eng = r0_decode.lock().unwrap();
                let write_tid = eng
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
                let err = eng
                    .wait(write_tid, Duration::from_secs(1))
                    .expect_err("RDMA_WRITE against REMOTE_READ-only ENGRAM_SERVING must fail");
                assert!(matches!(err, RemoteArenaError::CompletionError { .. }));
                assert!(crate::health::failure_reason().is_some_and(|reason|
                    reason.contains("RemoteArena terminal failure")));
            }
            drop(readback);
            drop(r0_decode);
            drop(s0);
            drop(s1);
            fabric.settle(|f| f.live_remote_mr_count() == 0);
            assert_eq!(fabric.live_remote_mr_count(), 0);
            assert_eq!(fabric.live_local_mr_count(), 0);
            fabric.settle(|f| f.live_responder_qp_sets() == 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
        }
    }

    #[cfg(feature = "dev-gather1519")]
    #[test]
    fn gather_commit_rejects_wrong_grant_and_releases_staged_resources() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let server = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0, 8101, fabric.responder_driver(0, false), None,
        )));
        let peer = SparkControlPeer {
            rank: 0, addr: server.addr, worker_session_id: 8101,
        };
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver())
            .for_gather_qualification();
        // The ordinary KV client accepts this grant. The distinct gather
        // commit must reject it before attempting any CUDA registration.
        assert!(matches!(
            client.attach_kv(&[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default()),
            Err(RemoteArenaControlError::TwoPhaseAborted { detail, .. })
                if detail.contains("KV gather startup failed")
        ));
        assert!(!server.host.has_committed_kv());
        fabric.settle(|f| f.live_remote_mr_count() == 0 && f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.responder_deregister_count(), 1);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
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
            .attach_engram_serving(&failing_peers, rank_bytes, EngineConfig::default())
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
            .attach_engram_serving(&ok_peers, rank_bytes, EngineConfig::default())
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
            .attach_engram_serving(&ok_peers, rank_bytes, EngineConfig::default())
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
        check_partial_commit_failure(false);
    }

    #[test]
    fn writeback_partial_commit_releases_committed_and_aborts_staged_ranks() {
        check_partial_commit_failure(true);
    }

    fn check_partial_commit_failure(writeback: bool) {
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
                                reply_ref_digest: None,
                                port_rate_mbps: None,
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

        let (owner, error) = if writeback {
            arm_writeback(&s0.host, 8300, 0);
            arm_writeback(&s2.host, 8302, 2);
            (RemoteArenaOwner::ExpertWriteback, client
                .attach_expert_writeback(&peers_with_fault, REMOTE_ARENA_THP_BYTES, EngineConfig::default(), &PortBudget::new(Limits::IDLE)).err())
        } else {
            (RemoteArenaOwner::Kv, client
                .attach_kv(&peers_with_fault, REMOTE_ARENA_THP_BYTES, EngineConfig::default()).err())
        };
        let err = error.expect("Phase 2 Commit failure on rank 1 must abort entire cluster");
        assert!(err.to_string().contains(&format!("Commit({owner:?}) failed")), "{err}");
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

        if writeback {
            assert_eq!(s0.host.expert_writeback_generation(), 2);
            assert_eq!(s2.host.expert_writeback_generation(), 0);
            assert!(s0.host.pin_expert_writeback().is_none());
            assert!(s2.host.pin_expert_writeback().is_none());
            return;
        }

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

    /// Bumping `REMOTE_ARENA_CONTROL_VERSION` to 6 MUST fail closed up front on stale v1 through v5
    /// requests across `Start` and `RemoteArenaRelease`, and omitting required
    /// `discard_prepopulated` must fail JSON decode.
    #[test]
    fn protocol_version_6_rejects_stale_requests_and_missing_discard_prepopulated() {
        assert_eq!(REMOTE_ARENA_CONTROL_VERSION, 6);
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8600,
            fabric.responder_driver(0, false),
            None,
        )));

        for stale_version in 1..REMOTE_ARENA_CONTROL_VERSION {
            let stale_requests = [
                RemoteArenaControlRequest::RemoteArenaStart {
                    protocol_version: stale_version,
                    worker_session_id: 8600,
                    expected_rank: 0,
                    owner: RemoteArenaOwner::Kv,
                    arena_bytes: REMOTE_ARENA_THP_BYTES as u64,
                    initiator_caps: WireArenaCaps::from(fabric.initiator_driver().caps()),
                    qp_sets: RequestedQpSets::default(),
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
                                "protocol version mismatch: expected 6, got {stale_version}"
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
    /// outright on `RemoteArenaReady` and trigger `Abort`.
    #[test]
    fn mr_generation_zero_or_omitted_fails_closed_for_start() {
        let fabric = MockControlFabric::new();
        let initiator = fabric.initiator_driver();
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator))
            .with_timeout(Duration::from_secs(30));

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

        // Omitted AND explicit `mr_generation: 0` on `RemoteArenaReady` both fail closed + Abort.
        for raw_start_json in [
            serde_json::json!({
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
            .to_string(),
            serde_json::json!({
                "type": "remote_arena_ready",
                "worker_session_id": 8702,
                "rank": 0,
                "owner": "kv",
                "arena_bytes": REMOTE_ARENA_THP_BYTES,
                "registration_bytes": 4096,
                "rkey": 99,
                "mr_generation": 0,
                "rdma_device": "mlx5_mock",
                "rdma_port": 1,
                "gid_index": 3,
                "mtu": 4096,
                "caps": WireArenaCaps::from(initiator.caps()),
                "negotiated_depth": 1,
                "qp_sets": ReadyQpSets::default()
            })
            .to_string(),
        ] {
            let (addr, server) = run_raw_response(raw_start_json);
            let peer = SparkControlPeer {
                rank: 0,
                addr,
                worker_session_id: 8702,
            };
            let err = client
                .attach_kv(&[peer], REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .err()
                .expect("zero/omitted mr_generation on RemoteArenaReady must fail closed");
            assert!(
                err.to_string().contains("invalid mr_generation 0"),
                "unexpected error: {err}"
            );
            assert!(
                server.join().unwrap(),
                "client must send Abort on invalid mr_generation"
            );
        }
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
    /// `attach_kv` / `attach_engram_serving` MUST bound BOTH uncommitted `Abort` and committed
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
                                    reply_ref_digest: None,
                                    port_rate_mbps: None,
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
                                    reply_ref_digest: None,
                                    port_rate_mbps: None,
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
            .attach_engram_serving(&[peers[0]], rank_bytes, EngineConfig::default())
            .expect("rank 0 prepopulated Engram attach must succeed");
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

    struct ReplyRefCluster {
        fabric: Arc<MockControlFabric>,
        servers: Vec<LoopbackSparkControlServer<MockResponderDriver>>,
        peers: Vec<SparkControlPeer>,
        tables: Vec<Vec<u8>>,
        digests: Vec<TableDigest>,
    }

    impl ReplyRefCluster {
        /// `world` Spark ranks with `layers`-layer tables; `skip_rank` derives no table.
        fn spawn(world: usize, layers: usize, skip_rank: Option<usize>) -> Self {
            let fabric = MockControlFabric::new();
            let mut servers = Vec::new();
            let mut peers = Vec::new();
            let mut tables = Vec::new();
            let mut digests = Vec::new();
            for rank in 0..world {
                let sid = 9100 + rank as u64;
                let (arena, digest) = synthetic_reply_ref_table(rank, world, layers);
                tables.push(arena.as_slice().to_vec());
                digests.push(digest.clone());
                let host = SparkRemoteArenaHost::new(rank, sid, fabric.responder_driver(rank, false), None);
                let host = if skip_rank == Some(rank) {
                    drop(arena);
                    host
                } else {
                    host.with_reply_ref(arena, digest).unwrap()
                };
                let server = LoopbackSparkControlServer::spawn(Arc::new(host));
                peers.push(SparkControlPeer {
                    rank,
                    addr: server.addr,
                    worker_session_id: sid,
                });
                servers.push(server);
            }
            Self {
                fabric,
                servers,
                peers,
                tables,
                digests,
            }
        }

        fn client(&self) -> RemoteArenaClusterClient<MockInitiatorDriver> {
            RemoteArenaClusterClient::new(self.fabric.initiator_driver())
                .with_timeout(Duration::from_secs(30))
        }

        /// Predictions as the coordinator makes them: every field but `table_sha256`.
        fn predicted(&self) -> Vec<TableDigest> {
            self.digests
                .iter()
                .map(|d| TableDigest {
                    table_sha256: "00".repeat(32),
                    ..d.clone()
                })
                .collect()
        }

        fn assert_released(&self) {
            self.fabric.settle(|f| {
                f.live_remote_mr_count() == 0 && f.live_responder_qp_sets() == 0
            });
            assert_eq!(self.fabric.live_remote_mr_count(), 0);
            assert_eq!(self.fabric.live_responder_qp_sets(), 0);
            for server in &self.servers {
                assert_eq!(server.host.reply_ref_retained_bytes(), 0);
                assert!(!server.host.has_prepopulated_reply_ref());
                assert!(!server.host.has_committed_reply_ref());
            }
            assert_eq!(unregistered_thp_bytes(), 0);
        }
    }

    #[test]
    fn reply_ref_read_lands_each_rank_at_its_slice_verifies_and_releases() {
        let _guard = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let pinned_before = memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1);
        // Two layers: 8 MiB per rank, four 2 MiB stripes each.
        let cluster = ReplyRefCluster::spawn(3, 2, None);
        let slice_bytes = cluster.tables[0].len();
        assert_eq!(slice_bytes, 8 << 20);
        for server in &cluster.servers {
            assert_eq!(server.host.reply_ref_retained_bytes(), slice_bytes);
        }
        assert_ne!(cluster.tables[0], cluster.tables[1]);
        assert_ne!(cluster.tables[1], cluster.tables[2]);

        let initiator = cluster.fabric.initiator_driver();
        let mut landing = HeapReplyRefLanding::new(3, slice_bytes, Arc::clone(&initiator));
        let received = cluster
            .client()
            .read_reply_ref_tables(&cluster.peers, &mut landing, &cluster.predicted(), REPLY_REF_READ_TIMEOUT)
            .expect("reply-ref startup read");
        assert_eq!(received, cluster.digests);
        for rank in 0..3 {
            // SAFETY: the read returned, so no READ is outstanding.
            assert!(unsafe { landing.slice(rank) } == cluster.tables[rank].as_slice(), "rank {rank} slice");
        }
        // Every Spark registration was REMOTE_READ-only.
        let history = cluster.fabric.responder_register_history();
        assert_eq!(history.len(), 3);
        assert!(history
            .iter()
            .all(|(_, access, _)| *access == RemoteArenaAccess::ENGRAM_SERVING));
        cluster.assert_released();
        assert_eq!(
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1),
            pinned_before
        );

        // Single use: a second Start after release is refused on every rank.
        let again = cluster
            .client()
            .attach_reply_ref(&cluster.peers, slice_bytes, EngineConfig::default());
        match again {
            Err(RemoteArenaControlError::TwoPhaseAborted { owner, detail }) => {
                assert_eq!(owner, RemoteArenaOwner::ReplyRef);
                assert!(detail.contains("no reply-ref table"), "{detail}");
            }
            Err(other) => panic!("expected TwoPhaseAborted, got {other}"),
            Ok(_) => panic!("second reply-ref Start must be refused"),
        }
        cluster.assert_released();
        drop(landing);
        assert_eq!(cluster.fabric.live_local_mr_count(), 0);
    }

    #[test]
    fn reply_ref_digest_field_mismatch_is_fatal_and_releases_every_rank() {
        let _guard = thp_lifecycle_test_guard();
        let cluster = ReplyRefCluster::spawn(2, 1, None);
        let slice_bytes = cluster.tables[0].len();
        let mut predicted = cluster.predicted();
        predicted[1].weight_identity = "ee".repeat(32);
        let mut landing =
            HeapReplyRefLanding::new(2, slice_bytes, cluster.fabric.initiator_driver());
        let err = cluster
            .client()
            .read_reply_ref_tables(&cluster.peers, &mut landing, &predicted, REPLY_REF_READ_TIMEOUT)
            .expect_err("digest mismatch must be fatal");
        match &err {
            RemoteArenaControlError::ReplyRefDigest {
                rank: 1,
                source: TableDigestError::FieldMismatch { field, .. },
            } => assert_eq!(*field, "weight_identity"),
            other => panic!("expected weight_identity mismatch on rank 1, got {other}"),
        }
        // Nothing was read: the mismatch is caught from the Ready digests.
        // SAFETY: the read returned, so no READ is outstanding.
        assert!(unsafe { landing.slice(0) }.iter().all(|&b| b == 0));
        cluster.assert_released();
    }

    #[test]
    fn reply_ref_landed_sha256_mismatch_is_fatal_and_releases_every_rank() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let mut servers = Vec::new();
        let mut peers = Vec::new();
        let mut digests = Vec::new();
        for rank in 0..2 {
            let (mut arena, digest) = synthetic_reply_ref_table(rank, 2, 1);
            if rank == 1 {
                // The served bytes no longer hash to the digest the rank reports.
                arena.as_mut_slice()[4097] ^= 0x40;
            }
            digests.push(TableDigest {
                table_sha256: "00".repeat(32),
                ..digest.clone()
            });
            let sid = 9300 + rank as u64;
            let host = SparkRemoteArenaHost::new(rank, sid, fabric.responder_driver(rank, false), None)
                .with_reply_ref(arena, digest)
                .unwrap();
            let server = LoopbackSparkControlServer::spawn(Arc::new(host));
            peers.push(SparkControlPeer {
                rank,
                addr: server.addr,
                worker_session_id: sid,
            });
            servers.push(server);
        }
        let slice_bytes = digests[0].table_bytes as usize;
        let mut landing = HeapReplyRefLanding::new(2, slice_bytes, fabric.initiator_driver());
        let err = RemoteArenaClusterClient::new(fabric.initiator_driver())
            .with_timeout(Duration::from_secs(30))
            .read_reply_ref_tables(&peers, &mut landing, &digests, REPLY_REF_READ_TIMEOUT)
            .expect_err("sha256 mismatch must be fatal");
        assert!(
            matches!(
                err,
                RemoteArenaControlError::ReplyRefDigest {
                    rank: 1,
                    source: TableDigestError::TableSha256 { .. },
                }
            ),
            "{err}"
        );
        fabric.settle(|f| f.live_remote_mr_count() == 0 && f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        for server in &servers {
            assert_eq!(server.host.reply_ref_retained_bytes(), 0);
        }
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn reply_ref_refusal_on_one_rank_releases_tables_on_every_rank() {
        let _guard = thp_lifecycle_test_guard();
        // Rank 1 never derived a table: its Start is refused, ranks 0 and 2 abort, and the
        // release that follows still unmaps their unadopted or aborted tables.
        let cluster = ReplyRefCluster::spawn(3, 1, Some(1));
        let slice_bytes = cluster.tables[0].len();
        let mut landing =
            HeapReplyRefLanding::new(3, slice_bytes, cluster.fabric.initiator_driver());
        let err = cluster
            .client()
            .read_reply_ref_tables(&cluster.peers, &mut landing, &cluster.predicted(), REPLY_REF_READ_TIMEOUT)
            .expect_err("a refused rank is fatal");
        assert!(
            matches!(
                err,
                RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::ReplyRef,
                    ..
                }
            ),
            "{err}"
        );
        cluster.assert_released();

        // A release with no Start at all also unmaps a waiting table.
        let solo = ReplyRefCluster::spawn(1, 1, None);
        assert_eq!(solo.servers[0].host.reply_ref_retained_bytes(), slice_bytes);
        release_remote_arena_peers_with_deadline(
            &solo.peers,
            RemoteArenaOwner::ReplyRef,
            "startup failed elsewhere",
            false,
            Duration::from_secs(30),
        )
        .unwrap();
        solo.assert_released();
    }

    /// Review #3020 B1: the landing is freed after a failed read only if every rank's drain
    /// proved that the NIC is done with it.
    #[test]
    fn reply_ref_landing_is_quarantined_unless_every_read_is_proven_quiescent() {
        if !in_health_fault_child("reply_ref_landing_is_quarantined_unless_every_read_is_proven_quiescent") { return; }
        let _guard = thp_lifecycle_test_guard();
        for (fault, freed) in [
            (ReadFault::Hang, true),
            (ReadFault::HangUndrained, false),
            (ReadFault::HangUndestroyed, false),
            (ReadFault::Panic, false),
        ] {
            let cluster = ReplyRefCluster::spawn(3, 1, None);
            let slice_bytes = cluster.tables[0].len();
            let mut landing = HeapReplyRefLanding::new(3, slice_bytes, cluster.fabric.initiator_driver());
            cluster.fabric.set_read_fault(fault);
            let err = cluster
                .client()
                .read_reply_ref_tables(&cluster.peers, &mut landing, &cluster.predicted(), Duration::from_secs(2))
                .expect_err("a faulted READ is fatal");
            assert!(matches!(err, RemoteArenaControlError::ReplyRefRead { .. }), "{fault:?}: {err}");
            cluster.assert_released();
            drop(landing);
            // A quarantined landing never deregisters, so its MR, and the memory behind it, stay.
            assert_eq!(cluster.fabric.live_local_mr_count(), usize::from(!freed), "{fault:?}");
        }

        assert!(crate::health::failure_reason().is_some_and(|reason| reason.contains("reply-ref RDMA_READ timed out")));

        // Review #3028: the same when the coordinator itself unwinds with READs outstanding.
        let cluster = ReplyRefCluster::spawn(3, 1, None);
        let mut landing = HeapReplyRefLanding::new(3, cluster.tables[0].len(), cluster.fabric.initiator_driver());
        cluster.fabric.set_read_fault(ReadFault::PanicInDrain);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cluster.client().read_reply_ref_tables(
                &cluster.peers, &mut landing, &cluster.predicted(), Duration::from_secs(2))
        }));
        assert!(unwound.is_err(), "the coordinator's drain panics");
        drop(landing);
        assert_eq!(cluster.fabric.live_local_mr_count(), 1);
    }

    /// Review #3020 I1: a Start refused because its endpoint cannot open unmaps the table it
    /// reserved, with no Release; requests refused before the reservation leave it alone.
    #[test]
    fn reply_ref_open_refusal_unmaps_the_table_without_a_release() {
        let _guard = thp_lifecycle_test_guard();
        let cluster = ReplyRefCluster::spawn(1, 1, None);
        let host = Arc::clone(&cluster.servers[0].host);
        let slice_bytes = cluster.tables[0].len();
        let start = |worker_session_id: u64| -> RemoteArenaControlResponse {
            let mut stream = TcpStream::connect(cluster.peers[0].addr).unwrap();
            configure_control_stream(&stream, Duration::from_secs(30)).unwrap();
            stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC).unwrap();
            write_len_frame(&mut stream, &RemoteArenaControlRequest::RemoteArenaStart {
                protocol_version: REMOTE_ARENA_CONTROL_VERSION,
                worker_session_id,
                expected_rank: 0,
                owner: RemoteArenaOwner::ReplyRef,
                arena_bytes: slice_bytes as u64,
                initiator_caps: cluster.fabric.initiator_driver().caps().into(),
                qp_sets: RequestedQpSets {
                    reply_ref: Some(dummy_wire_qps(REMOTE_ARENA_DEFAULT_QPS as usize)),
                    ..Default::default()
                },
            }).unwrap();
            read_len_frame(&mut stream).unwrap()
        };
        let session = cluster.peers[0].worker_session_id;
        cluster.fabric.set_refuse_responder_open(true);
        assert!(matches!(start(session + 1), RemoteArenaControlResponse::Error { .. }));
        assert_eq!(host.reply_ref_retained_bytes(), slice_bytes, "a stale session leaves the table");

        let refused = start(session);
        assert!(matches!(refused, RemoteArenaControlResponse::Refused { .. }), "{refused:?}");
        assert_eq!(host.reply_ref_retained_bytes(), 0);
        cluster.assert_released();

        // The retry finds nothing to adopt.
        cluster.fabric.set_refuse_responder_open(false);
        match start(session) {
            RemoteArenaControlResponse::Refused {
                reason: RemoteArenaRefusal::RegistrationFailed { detail }, ..
            } => assert!(detail.contains("no reply-ref table"), "{detail}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        cluster.assert_released();
    }

    #[test]
    fn reply_ref_host_refuses_inconsistent_tables() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        let host = || SparkRemoteArenaHost::new(0, 9400, fabric.responder_driver(0, false), None);
        let (arena, digest) = synthetic_reply_ref_table(0, 2, 1);
        let wrong_rank = TableDigest {
            rank: 1,
            ..digest.clone()
        };
        assert!(matches!(
            host().with_reply_ref(arena, wrong_rank),
            Err(RemoteArenaControlError::InvalidArgument(_))
        ));
        let (arena, digest) = synthetic_reply_ref_table(0, 2, 1);
        let wrong_bytes = TableDigest {
            layers: 2,
            table_bytes: digest.table_bytes * 2,
            rank_units_fingerprints: vec![digest.rank_units_fingerprints[0].clone(); 2],
            ..digest.clone()
        };
        assert!(matches!(
            host().with_reply_ref(arena, wrong_bytes),
            Err(RemoteArenaControlError::InvalidArgument(_))
        ));
        let (arena, digest) = synthetic_reply_ref_table(0, 2, 1);
        let bad_dtype = TableDigest {
            q_dtype: "fp8".into(),
            ..digest
        };
        assert!(matches!(
            host().with_reply_ref(arena, bad_dtype),
            Err(RemoteArenaControlError::ReplyRefDigest { rank: 0, .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn attach_kv_round_trips_responder_port_rate_mbps_and_normalizes_zero_to_none() {
        let _guard = thp_lifecycle_test_guard();
        let fabric = MockControlFabric::new();
        fabric.set_responder_port_rate_mbps(0, Some(100_000));
        fabric.set_responder_port_rate_mbps(1, Some(0));
        fabric.set_responder_port_rate_mbps(2, None);

        let servers: Vec<_> = (0..3usize)
            .map(|rank| {
                let host = Arc::new(SparkRemoteArenaHost::new(
                    rank,
                    9500 + rank as u64,
                    fabric.responder_driver(rank, false),
                    None,
                ));
                LoopbackSparkControlServer::spawn(host)
            })
            .collect();
        let peers: Vec<_> = servers
            .iter()
            .enumerate()
            .map(|(rank, srv)| SparkControlPeer {
                rank,
                addr: srv.addr,
                worker_session_id: 9500 + rank as u64,
            })
            .collect();

        let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
        let attached = client
            .attach_kv(&peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
            .expect("attach_kv should succeed");
        assert_eq!(attached[0].port_rate_mbps, Some(100_000));
        assert_eq!(attached[1].port_rate_mbps, None);
        assert_eq!(attached[2].port_rate_mbps, None);
        drop(attached);
        client
            .release_owner_with_deadline(&peers, RemoteArenaOwner::Kv, "done", POST_COMMIT_RELEASE_DEADLINE)
            .unwrap();
        drop(servers);
    }
}
