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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// 4-byte ASCII magic header distinguishing RemoteArena control streams from legacy JSON-line
/// Spark worker control streams (which always begin with `b'{'`).
pub const REMOTE_ARENA_CONTROL_MAGIC: [u8; 4] = *b"RACT";
/// Wire protocol version for the RemoteArena startup control handshake.
pub const REMOTE_ARENA_CONTROL_VERSION: u32 = 1;
/// Hard upper bound on any single length-prefixed JSON control frame (1 MiB).
pub const MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES: usize = 1024 * 1024;
/// Default per-RPC I/O timeout for startup control handshakes (covers 2 MiB THP fault-in on large arenas).
pub const DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT: Duration = Duration::from_secs(60);

/// Typed errors for the RemoteArena startup control-plane handshake.
#[derive(Debug, Error)]
pub enum RemoteArenaControlError {
    #[error("control socket I/O error: {0}")]
    Io(#[from] std::io::Error),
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

/// Writes one 4-byte big-endian length-prefixed JSON control frame (`1..=1 MiB`).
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
    stream.write_all(&len_be)?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

/// Reads one 4-byte big-endian length-prefixed JSON control frame (`1..=1 MiB`).
pub fn read_len_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
) -> Result<T, RemoteArenaControlError> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES {
        return Err(RemoteArenaControlError::InvalidFrameLength { bytes: len });
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    Ok(serde_json::from_slice(&payload)?)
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
        if let Ok(sel) = fabric::select_rdma_for_stream(&report.ports, stream) {
            return Ok(sel);
        }
        for port in &report.ports {
            if port.active && port.link_layer == "Ethernet" && !port.roce_v2.is_empty() {
                return Ok(RdmaSelection {
                    device: port.device.clone(),
                    port: port.port,
                    gid_index: port.roce_v2[0].0,
                });
            }
        }
        Err(RemoteArenaError::Backend(
            "no active RoCEv2 Ethernet RDMA port available for RemoteArena responder".into(),
        ))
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
}

struct HostState<D: RemoteArenaResponderDriver> {
    prepopulated_engram: Option<ThpHostArena>,
    kv: Option<CommittedKvSlot<D>>,
    engram: Option<CommittedEngramSlot<D>>,
}

/// Live Spark worker RemoteArena host retaining committed KV & Engram arenas and responder QP sets
/// for the lifetime of the worker process.
pub struct SparkRemoteArenaHost<D: RemoteArenaResponderDriver> {
    rank: usize,
    worker_session_id: u64,
    driver: Arc<D>,
    state: Mutex<HostState<D>>,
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
                kv: None,
                engram: None,
            }),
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
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .kv
            .is_some()
    }

    pub fn has_committed_engram(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .engram
            .is_some()
    }

    pub fn committed_engram_rkey(&self) -> Option<u32> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .engram
            .as_ref()
            .and_then(|slot| slot.arena.mr().map(|mr| mr.rkey))
    }

    /// Serves one authenticated `b"RACT"` control connection from the coordinator.
    pub fn serve_stream(&self, mut stream: TcpStream) -> Result<(), RemoteArenaControlError> {
        configure_control_stream(&stream, self.timeout)?;
        let mut magic = [0u8; 4];
        stream.read_exact(&mut magic)?;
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

        // Check duplicate owner BEFORE allocating or taking prepopulated Engram arena.
        {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let already_committed = match owner {
                RemoteArenaOwner::Kv => guard.kv.is_some(),
                RemoteArenaOwner::Engram => guard.engram.is_some(),
            };
            if already_committed {
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Refused {
                        worker_session_id: self.worker_session_id,
                        rank: self.rank,
                        owner,
                        reason: RemoteArenaRefusal::RegistrationFailed {
                            detail: format!("owner {owner:?} already committed on rank {}", self.rank),
                        },
                    },
                );
                return Ok(());
            }
        }

        let endpoint = match self.driver.open_for_stream(stream) {
            Ok(ep) => ep,
            Err(err) => {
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
                        // Return mismatched arena untouched? Drop it? Keep it untouched so error is diagnostic.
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
                    Some(thp) => StagedRemoteArena::from_prepopulated_thp(
                        RemoteArenaOwner::Engram,
                        thp,
                        RemoteArenaAccess::ENGRAM_SERVING,
                        Arc::clone(&endpoint.registrar),
                    ),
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
        // abort `staged_arena` cleanly so zero MRs or THP bytes leak.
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
                let _ = staged_arena.abort();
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
        let ready = RemoteArenaControlResponse::RemoteArenaReady {
            worker_session_id: self.worker_session_id,
            rank: self.rank,
            owner,
            arena_bytes: staged_arena.bytes() as u64,
            registration_bytes: staged_arena.registration_bytes(),
            rkey: mr.rkey,
            rdma_device: endpoint.rdma_device,
            rdma_port: endpoint.rdma_port,
            gid_index: endpoint.gid_index,
            mtu,
            caps: endpoint.caps.into(),
            negotiated_depth: depth,
            qp_sets: ready_qps,
        };
        if let Err(err) = write_len_frame(stream, &ready) {
            // Destroy staged QPs FIRST, then abort arena cleanly.
            drop(staged_qps);
            let _ = staged_arena.abort();
            return Err(err);
        }

        // Wait for Phase 2 decision (`Commit` or `Abort`). Any I/O error or unexpected message
        // aborts cleanly with zero leaks!
        let decision: RemoteArenaControlRequest = match read_len_frame(stream) {
            Ok(msg) => msg,
            Err(err) => {
                drop(staged_qps);
                let _ = staged_arena.abort();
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
                            guard.kv = Some(CommittedKvSlot {
                                _kv_qps: kv_qps,
                                _arena: committed,
                            });
                        }
                        StagedQps::EngramFill(fill_qps) => {
                            guard.engram = Some(CommittedEngramSlot {
                                qps: Some(CommittedEngramQps::Fill { _fill: fill_qps }),
                                arena: committed,
                            });
                        }
                        StagedQps::EngramServing { decode, prefill } => {
                            guard.engram = Some(CommittedEngramSlot {
                                qps: Some(CommittedEngramQps::Serving {
                                    _decode: decode,
                                    _prefill: prefill,
                                }),
                                arena: committed,
                            });
                        }
                    }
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
                    %reason,
                    "aborting staged RemoteArena per coordinator Phase 2 Abort"
                );
                drop(staged_qps);
                let abort_res = staged_arena.abort();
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
                let _ = staged_arena.abort();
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

        // Take the committed Engram slot out of `state`, destroy the fill QP set FIRST, then
        // deregister `ENGRAM_FILL` and re-register `REMOTE_READ`-only `ENGRAM_SERVING`.
        let mut slot = match self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .engram
            .take()
        {
            Some(slot) => slot,
            None => {
                let msg = format!(
                    "rank {} received EngramFillComplete with no committed Engram arena",
                    self.rank
                );
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: msg.clone(),
                    },
                );
                return Err(RemoteArenaControlError::ServingTransitionFailed(msg));
            }
        };

        // Step 1: destroy responder fill QP set before touching the MR.
        slot.qps.take();

        // Step 2: deregister ENGRAM_FILL and re-register REMOTE_READ-only ENGRAM_SERVING.
        let serving_mr = match slot.arena.transition_engram_to_serving() {
            Ok(mr) => mr,
            Err(err) => {
                drop(slot);
                let _ = write_len_frame(
                    stream,
                    &RemoteArenaControlResponse::Error {
                        message: format!("transition_engram_to_serving failed: {err}"),
                    },
                );
                return Err(err.into());
            }
        };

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
            return Err(err);
        }

        let decision: RemoteArenaControlRequest = match read_len_frame(stream) {
            Ok(msg) => msg,
            Err(err) => {
                drop(pre_set);
                drop(dec_set);
                drop(slot);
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
                self.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .engram = Some(slot);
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
    pub engine: RemoteArenaEngine<B>,
}

/// Committed per-rank `ENGRAM_SERVING` (`REMOTE_READ`-only) attachment with separate decode and
/// prefill QP sets (RFC #425 R2 §3, §4b).
pub struct AttachedEngramServingRank<B: RemoteArenaBackend> {
    pub rank: usize,
    pub arena_bytes: u64,
    pub registration_bytes: u64,
    pub serving_rkey: u32,
    pub decode_engine: RemoteArenaEngine<B>,
    pub prefill_engine: RemoteArenaEngine<B>,
}

/// Coordinator-side cluster client executing parallel two-phase RemoteArena control handshakes.
pub struct RemoteArenaClusterClient<D: RemoteArenaInitiatorDriver> {
    driver: Arc<D>,
    qps_per_set: u32,
    window_per_qp: u32,
    timeout: Duration,
}

impl<D: RemoteArenaInitiatorDriver> RemoteArenaClusterClient<D> {
    pub fn new(driver: Arc<D>) -> Self {
        Self {
            driver,
            qps_per_set: REMOTE_ARENA_DEFAULT_QPS,
            window_per_qp: REMOTE_ARENA_DEFAULT_WINDOW,
            timeout: DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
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

    /// Two-phase `EngramFillComplete` transition after `fill_spark_engram` completes (`release_barrier`
    /// finished and caller dropped all fill engines).
    ///
    /// Every Spark rank destroys its responder fill QP set, deregisters `ENGRAM_FILL`, registers
    /// a fresh `REMOTE_READ`-only `ENGRAM_SERVING` MR (`serving_rkey != fill_rkey`), and connects
    /// `engram_decode` + `engram_prefill`. Aborts cleanly across all ranks on any rank failure.
    pub fn finish_engram_fill_and_attach_serving(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        previous_fill_rkeys: &[u32],
        engine_config: EngineConfig,
    ) -> Result<Vec<AttachedEngramServingRank<D::Backend>>, RemoteArenaControlError> {
        if peers.is_empty() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "at least one Spark peer is required".into(),
            ));
        }
        if previous_fill_rkeys.len() != peers.len() {
            return Err(RemoteArenaControlError::InvalidArgument(format!(
                "previous_fill_rkeys len {} differs from peers len {}",
                previous_fill_rkeys.len(),
                peers.len()
            )));
        }

        let initiator_caps: WireArenaCaps = self.driver.caps().into();
        let mut results: Vec<Result<StagedServingTransition<D::Backend>, (usize, String)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(peers.len());
                for (idx, &peer) in peers.iter().enumerate() {
                    let prev_rkey = previous_fill_rkeys[idx];
                    handles.push(scope.spawn(move || {
                        self.phase1_engram_fill_complete_rank(
                            peer,
                            initiator_caps,
                            per_rank_bytes as u64,
                            prev_rkey,
                        )
                    }));
                }
                handles
                    .into_iter()
                    .enumerate()
                    .map(|(idx, h)| match h.join() {
                        Ok(res) => res,
                        Err(_) => Err((idx, "worker thread panicked during EngramFillComplete".into())),
                    })
                    .collect()
            });

        let mut errors = Vec::new();
        let mut staged = Vec::with_capacity(peers.len());
        for res in results.drain(..) {
            match res {
                Ok(rank_staged) => staged.push(rank_staged),
                Err((rank, detail)) => errors.push(format!("rank {rank}: {detail}")),
            }
        }

        if !errors.is_empty() {
            let reason = errors.join("; ");
            Self::abort_serving_transitions(staged, &reason);
            return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
        }

        staged.sort_by_key(|s| s.peer.rank);

        // Connect local initiator decode + prefill QP sets BEFORE sending CommitServing.
        let mut connect_err: Option<String> = None;
        for entry in &mut staged {
            if let Err(err) = self.driver.connect_initiator_set(
                &mut entry.decode_backend,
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
                &mut entry.prefill_backend,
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
            Self::abort_serving_transitions(staged, &reason);
            return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
        }

        // Send CommitServing to every rank.
        let mut attached = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter();
        while let Some(mut entry) = iter.next() {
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
                let reason = format!("rank {} CommitServing failed: {err}", entry.peer.rank);
                let remaining: Vec<_> = iter.collect();
                Self::abort_serving_transitions(remaining, &reason);
                return Err(RemoteArenaControlError::ServingTransitionFailed(reason));
            }

            let decode_engine = RemoteArenaEngine::new(entry.decode_backend, engine_config)?;
            let prefill_engine = RemoteArenaEngine::new(entry.prefill_backend, engine_config)?;
            attached.push(AttachedEngramServingRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                serving_rkey: entry.serving_rkey,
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
                Self::abort_start_ranks(staged, owner, &reason);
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
                    detail: format!("write magic failed: {err}"),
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
                rdma_device,
                rdma_port,
                gid_index,
                mtu,
                negotiated_depth,
                qp_sets,
                ..
            } => {
                if worker_session_id != peer.worker_session_id {
                    let _ = write_len_frame(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner,
                            reason: "worker_session_id mismatch in RemoteArenaReady".into(),
                        },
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
                Phase1RankResult::Staged(StagedStartRank {
                    peer,
                    stream,
                    reported_rank: rank,
                    reported_owner: resp_owner,
                    arena_bytes,
                    registration_bytes,
                    rkey,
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
        previous_fill_rkey: u32,
    ) -> Result<StagedServingTransition<D::Backend>, (usize, String)> {
        let (decode_backend, dec_wire) = self
            .driver
            .create_initiator_set(self.qps_per_set, self.window_per_qp)
            .map_err(|e| (peer.rank, e.to_string()))?;
        let (prefill_backend, pre_wire) = self
            .driver
            .create_initiator_set(self.qps_per_set, self.window_per_qp)
            .map_err(|e| (peer.rank, e.to_string()))?;

        let mut stream = TcpStream::connect_timeout(&peer.addr, self.timeout)
            .map_err(|e| (peer.rank, format!("connect {} failed: {e}", peer.addr)))?;
        configure_control_stream(&stream, self.timeout).map_err(|e| (peer.rank, e.to_string()))?;
        stream
            .write_all(&REMOTE_ARENA_CONTROL_MAGIC)
            .map_err(|e| (peer.rank, format!("write magic failed: {e}")))?;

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
        .map_err(|e| (peer.rank, e.to_string()))?;

        let resp: RemoteArenaControlResponse =
            read_len_frame(&mut stream).map_err(|e| (peer.rank, e.to_string()))?;
        match resp {
            RemoteArenaControlResponse::EngramServingReady {
                worker_session_id,
                rank,
                serving_rkey,
                registration_bytes,
                negotiated_depth,
                engram_decode,
                engram_prefill,
                ..
            } => {
                if worker_session_id != peer.worker_session_id || rank != peer.rank {
                    let _ = write_len_frame(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: "identity mismatch in EngramServingReady".into(),
                        },
                    );
                    return Err((
                        peer.rank,
                        format!(
                            "EngramServingReady identity mismatch (rank={rank}, sid={worker_session_id})"
                        ),
                    ));
                }
                if serving_rkey == previous_fill_rkey {
                    let _ = write_len_frame(
                        &mut stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: "serving_rkey must differ from deregistered fill_rkey".into(),
                        },
                    );
                    return Err((
                        peer.rank,
                        format!(
                            "serving_rkey ({serving_rkey:#x}) matched deregistered fill_rkey"
                        ),
                    ));
                }
                Ok(StagedServingTransition {
                    peer,
                    stream,
                    arena_bytes,
                    registration_bytes,
                    serving_rkey,
                    negotiated_depth,
                    remote_decode_qps: engram_decode,
                    remote_prefill_qps: engram_prefill,
                    decode_backend,
                    prefill_backend,
                })
            }
            RemoteArenaControlResponse::Error { message } => Err((peer.rank, message)),
            other => Err((peer.rank, format!("unexpected response: {other:?}"))),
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
            Self::abort_start_ranks(staged, RemoteArenaOwner::Kv, &reason);
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Kv,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter();
        while let Some(mut entry) = iter.next() {
            if let Err(err) = Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Kv)
            {
                let reason = format!("rank {} Commit(Kv) failed: {err}", entry.peer.rank);
                let remaining: Vec<_> = iter.collect();
                Self::abort_start_ranks(remaining, RemoteArenaOwner::Kv, &reason);
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Kv,
                    detail: reason,
                });
            }
            let backend = entry.kv_backend.take().expect("validated kv backend");
            let engine = RemoteArenaEngine::new(backend, engine_config)?;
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
            Self::abort_start_ranks(staged, RemoteArenaOwner::Engram, &reason);
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter();
        while let Some(mut entry) = iter.next() {
            if let Err(err) =
                Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Engram)
            {
                let reason = format!("rank {} Commit(Engram/Fill) failed: {err}", entry.peer.rank);
                let remaining: Vec<_> = iter.collect();
                Self::abort_start_ranks(remaining, RemoteArenaOwner::Engram, &reason);
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Engram,
                    detail: reason,
                });
            }
            let backend = entry.fill_backend.take().expect("validated fill backend");
            let engine = RemoteArenaEngine::new(backend, engine_config)?;
            attached.push(AttachedEngramFillRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                fill_rkey: entry.rkey,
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
            Self::abort_start_ranks(staged, RemoteArenaOwner::Engram, &reason);
            return Err(RemoteArenaControlError::TwoPhaseAborted {
                owner: RemoteArenaOwner::Engram,
                detail: reason,
            });
        }

        let mut attached = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter();
        while let Some(mut entry) = iter.next() {
            if let Err(err) =
                Self::send_commit(&mut entry.stream, entry.peer, RemoteArenaOwner::Engram)
            {
                let reason =
                    format!("rank {} Commit(Engram/Serving) failed: {err}", entry.peer.rank);
                let remaining: Vec<_> = iter.collect();
                Self::abort_start_ranks(remaining, RemoteArenaOwner::Engram, &reason);
                return Err(RemoteArenaControlError::TwoPhaseAborted {
                    owner: RemoteArenaOwner::Engram,
                    detail: reason,
                });
            }
            let dec_backend = entry.decode_backend.take().expect("validated decode backend");
            let pre_backend = entry
                .prefill_backend
                .take()
                .expect("validated prefill backend");
            let decode_engine = RemoteArenaEngine::new(dec_backend, engine_config)?;
            let prefill_engine = RemoteArenaEngine::new(pre_backend, engine_config)?;
            attached.push(AttachedEngramServingRank {
                rank: entry.peer.rank,
                arena_bytes: entry.arena_bytes,
                registration_bytes: entry.registration_bytes,
                serving_rkey: entry.rkey,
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

    fn abort_start_ranks(
        staged: Vec<StagedStartRank<D::Backend>>,
        owner: RemoteArenaOwner,
        reason: &str,
    ) {
        std::thread::scope(|scope| {
            for mut entry in staged {
                scope.spawn(move || {
                    let _ = write_len_frame(
                        &mut entry.stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: entry.peer.worker_session_id,
                            owner,
                            reason: reason.to_owned(),
                        },
                    );
                    let _: Result<RemoteArenaControlResponse, _> =
                        read_len_frame(&mut entry.stream);
                });
            }
        });
    }

    fn abort_serving_transitions(
        staged: Vec<StagedServingTransition<D::Backend>>,
        reason: &str,
    ) {
        std::thread::scope(|scope| {
            for mut entry in staged {
                scope.spawn(move || {
                    let _ = write_len_frame(
                        &mut entry.stream,
                        &RemoteArenaControlRequest::Abort {
                            worker_session_id: entry.peer.worker_session_id,
                            owner: RemoteArenaOwner::Engram,
                            reason: reason.to_owned(),
                        },
                    );
                    let _: Result<RemoteArenaControlResponse, _> =
                        read_len_frame(&mut entry.stream);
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
    negotiated_depth: u32,
    remote_decode_qps: Vec<WireQpDesc>,
    remote_prefill_qps: Vec<WireQpDesc>,
    decode_backend: B,
    prefill_backend: B,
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
    }

    impl MockControlFabric {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                tables: Mutex::new(FabricTables::default()),
                next_region: AtomicU32::new(1),
                next_rkey: AtomicU32::new(0x10_000),
                next_qpn: AtomicU32::new(100),
            })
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
            let rkey = self.fabric.next_rkey.fetch_add(1, Ordering::Relaxed);
            let lkey = rkey ^ 0x8000_0000;
            let mut tables = self.fabric.tables.lock().unwrap();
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
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            listener.set_nonblocking(true).expect("set_nonblocking");
            let addr = listener.local_addr().expect("local_addr");
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let host_bg = Arc::clone(&host);
            let join = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let h = Arc::clone(&host_bg);
                            std::thread::spawn(move || {
                                if peek_is_remote_arena_control(&stream).unwrap_or(false) {
                                    let _ = h.serve_stream(stream);
                                }
                            });
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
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
            self.stop.store(true, Ordering::Relaxed);
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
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
                .with_timeout(Duration::from_secs(5));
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
            assert_eq!(fabric.live_remote_mr_count(), 0);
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
                .with_timeout(Duration::from_secs(5));

            // Wrong worker_session_id is rejected before any allocation happens!
            let bad_peers = vec![SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 9999,
            }];
            assert!(client
                .attach_kv(&bad_peers, REMOTE_ARENA_THP_BYTES, EngineConfig::default())
                .is_err());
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
            assert_eq!(fabric.live_remote_mr_count(), 0);
            assert_eq!(fabric.live_local_mr_count(), 0);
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
                .with_timeout(Duration::from_secs(5));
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
                    Duration::from_secs(2),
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
                Duration::from_secs(2),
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
                .with_timeout(Duration::from_secs(5));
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
            let fill_rkeys: Vec<u32> = fill_ranks.iter().map(|r| r.fill_rkey).collect();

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
                    Duration::from_secs(2),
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
                    &fill_rkeys,
                    EngineConfig::default(),
                )
                .expect("EngramFillComplete must swap to fresh REMOTE_READ-only ENGRAM_SERVING");
            assert_eq!(serving.len(), 2);
            for (idx, r) in serving.iter().enumerate() {
                assert_ne!(
                    r.serving_rkey, fill_rkeys[idx],
                    "serving_rkey must be freshly minted after deregistering fill_rkey"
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
                    Duration::from_secs(2),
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
            assert_eq!(fabric.live_remote_mr_count(), 0);
            assert_eq!(fabric.live_local_mr_count(), 0);
            assert_eq!(fabric.live_responder_qp_sets(), 0);
        }
    }
}
