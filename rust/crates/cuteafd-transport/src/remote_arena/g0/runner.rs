//! Production RDMA and `--mock` CPU loopback execution engine for all 4 RemoteArena G0 suites.
//!
//! Production roles:
//! - **Spark target (`run_g0_server`):** opens `cuteafd_remote_arena_open`, allocates a strict
//!   2 MiB THP arena via `StagedRemoteArena::allocate` -> `commit()` (`ThpHostArena`,
//!   `LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE`, `iova_zero = true`), creates responder QP sets,
//!   serves the TCP control protocol (connects QPs via `ibv_query_qp`-verified
//!   `cuteafd_remote_arena_connect`, captures sysfs IB/RoCE/PFC counters before/after each trial,
//!   fills/poisons/verifies arena bytes), and performs strict ordered teardown on `Shutdown`/EOF.
//! - **RTX initiator (`run_g0_client`):** selects CUDA device, runs `gpu_landing_probe`, opens
//!   `cuteafd_remote_arena_open`, allocates registered host landing and 4 KiB-aligned GPUDirect
//!   dmabuf GPU buffers (`dmabuf_overalloc_bytes` + `dmabuf_interior_range` +
//!   `remote_arena_register_device` for both `RO=0` and `RO=1`), drives 1/2/6 concurrent Spark
//!   ranks through real [`RemoteArenaEngine<NativeRemoteArenaBackend>`], runs all 4 G0 suites,
//!   and emits `results.json` + `REPORT.md`.
//! - **Mock initiator (`run_g0_mock_client`):** strictly opt-in `--mock` mode driving the exact
//!   same suite logic and real [`RemoteArenaEngine<LoopbackRemoteArenaBackend>`] on CPU without
//!   RDMA/CUDA hardware.

use crate::fabric::{self, RdmaSelection};
use crate::remote_arena::counters::{
    read_port_counters_from, PortCounterDelta, PortCounterSnapshot,
};
use crate::remote_arena::engine::{
    EngineConfig, FailureSink, NativeRemoteArenaBackend, RemoteArenaEngine, TerminalState,
    TransferOp,
};
use crate::remote_arena::error::RemoteArenaError;
use crate::remote_arena::g0::loopback::{LoopbackLocalRegion, LoopbackRemoteArenaBackend};
use crate::remote_arena::g0::payload::{
    build_expected_contiguous, build_poisoned_contiguous, generate_offsets, prepare_arena_slices,
    verify_arena_slices, verify_contiguous_buffer, verify_poison_intact,
};
use crate::remote_arena::g0::protocol::{
    compute_hello_auth_proof, configure_control_stream, decode_hex_32, encode_hex,
    generate_challenge_nonce, read_frame, verify_hello_auth_proof, write_frame, ControlRequest,
    ControlResponse, ProtocolError, ThpVerificationStats, WireArenaCaps, WireOp, WireQpDesc,
    G0_PROTOCOL_VERSION,
};
use crate::remote_arena::g0::report::{
    compute_paired_ratio, recommend_write_inflight_limit, summarize_cell, write_reports,
    CellReport, G0Metadata, G0OverallVerdict, G0Results, G0RunMode, GpuProbeReport,
    GpuRoWriteComparison, MeasuredEngineConfig, RankInfoReport, RankTrialSample,
    Ro1ReadFailClosedCheck, Suite1DecisiveReport, Suite2WriteCongestionReport,
    Suite3WriteInflightAbReport, Suite4GpuRoAbReport, TrialSample, WriteInflightCellAb,
    G0_REPORT_SCHEMA_VERSION,
};
use crate::remote_arena::g0::{
    engram_latency_bar_us, interleaved_arm_order, plan_suite1_cells, plan_suite2_cells,
    write_limit_label, G0Error, G0MatrixConfig, G0Suite, InitiatorMemory, PlannedCell,
    G0_ENGRAM_ROW_BYTES, G0_KV_THROUGHPUT_BAR_GB_S,
};
use crate::remote_arena::lifecycle::{
    CommittedRemoteArena, NativeArenaRegistrar, StagedRemoteArena,
};
use crate::gpu_landing_probe;
use cuteafd_core::memory_layout::{MemoryKind, Tag};
use cuteafd_core::remote_arena::{
    dmabuf_aligned_export_bytes, dmabuf_interior_range, dmabuf_overalloc_bytes,
    registration_overhead_bytes, RemoteArenaAccounting, RemoteArenaOwner,
    REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_DRAIN_BOUND_MS, REMOTE_ARENA_MAX_CHAIN,
    REMOTE_ARENA_THP_BYTES,
};
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaCaps, CuteafdRemoteArenaQp, RemoteArenaAccess, RemoteArenaOpcode,
    RemoteArenaRole,
};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::io::{BufReader, Write as _};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const REGION_MOCK_HOST: u32 = 0;
const REGION_MOCK_GPU_RO0: u32 = 1;
const REGION_MOCK_GPU_RO1: u32 = 2;

fn short_hostname() -> String {
    if let Ok(raw) = fs::read_to_string("/proc/sys/kernel/hostname") {
        let host = raw.trim();
        if !host.is_empty() {
            return host.split('.').next().unwrap_or(host).to_owned();
        }
    }
    std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".into())
}

fn read_process_cpu_ns() -> Option<u64> {
    let raw = fs::read_to_string("/proc/self/schedstat").ok()?;
    raw.split_whitespace().next()?.parse::<u64>().ok()
}

fn default_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("g0-{}-{:x}", std::process::id(), nanos)
}

fn detect_git_sha() -> String {
    if let Ok(sha) = std::env::var("CUTEAFD_GIT_SHA") {
        if !sha.trim().is_empty() {
            return sha.trim().to_owned();
        }
    }
    if let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "unknown".into()
}

fn read_optional_counters(
    sysfs_root: &Path,
    device: &str,
    port: u32,
) -> Option<PortCounterSnapshot> {
    let allow_ethtool = sysfs_root == Path::new("/sys");
    read_port_counters_from(sysfs_root, device, port, allow_ethtool).ok()
}

fn resolve_rdma_selection(
    device_override: Option<&str>,
    port_override: Option<u32>,
    gid_override: Option<u32>,
    local_ip: Option<IpAddr>,
) -> Result<RdmaSelection, G0Error> {
    if let (Some(dev), Some(port), Some(gid)) = (device_override, port_override, gid_override) {
        return Ok(RdmaSelection {
            device: dev.to_owned(),
            port,
            gid_index: gid,
        });
    }
    let report = fabric::discover()
        .map_err(|e| G0Error::Runtime(format!("RDMA fabric discovery failed: {e:#}")))?;
    if let Some(ip) = local_ip {
        if let Ok(sel) = fabric::select_rdma_address(&report.ports, ip, device_override) {
            return Ok(RdmaSelection {
                device: sel.device,
                port: port_override.unwrap_or(sel.port),
                gid_index: gid_override.unwrap_or(sel.gid_index),
            });
        }
    }
    for port in &report.ports {
        if !port.active || port.link_layer != "Ethernet" || port.roce_v2.is_empty() {
            continue;
        }
        if let Some(dev) = device_override {
            if port.device != dev {
                continue;
            }
        }
        if let Some(req_port) = port_override {
            if port.port != req_port {
                continue;
            }
        }
        let gid_index = gid_override.unwrap_or(port.roce_v2[0].0);
        return Ok(RdmaSelection {
            device: port.device.clone(),
            port: port.port,
            gid_index,
        });
    }
    Err(G0Error::Runtime(format!(
        "no active RoCEv2 RDMA port found (device_override={device_override:?}, port_override={port_override:?}, gid_override={gid_override:?})"
    )))
}

/// RAII owner of a native `cuteafd_remote_arena_open` context handle.
/// Kept behind `Arc` by all QP sets and MRs so `remote_arena_close` runs strictly LAST.
struct NativeArenaContext {
    library: Arc<NativeLibrary>,
    ctx: *mut c_void,
    caps: CuteafdRemoteArenaCaps,
    selection: RdmaSelection,
}

// SAFETY: `NativeArenaContext` wraps a `CuteafdRemoteArenaCtx*` whose region table and active set
// counter are synchronized internally in C++ (`regions_mu` + atomic `active_sets`), and
// `remote_arena_close` runs only when the final `Arc` drops.
unsafe impl Send for NativeArenaContext {}
unsafe impl Sync for NativeArenaContext {}

impl NativeArenaContext {
    fn open(library: Arc<NativeLibrary>, selection: RdmaSelection) -> Result<Arc<Self>, G0Error> {
        let (caps, ctx) = library
            .remote_arena_open(&selection.device, selection.port, selection.gid_index)
            .map_err(|e| G0Error::Runtime(format!("remote_arena_open failed: {e:#}")))?;
        Ok(Arc::new(Self {
            library,
            ctx,
            caps,
            selection,
        }))
    }

    fn raw(&self) -> *mut c_void {
        self.ctx
    }
}

impl Drop for NativeArenaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: all QP sets and MRs holding `Arc<NativeArenaContext>` have dropped first.
            if let Err(err) = unsafe { self.library.remote_arena_close(self.ctx) } {
                tracing::error!(%err, "failed to close NativeArenaContext on drop");
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// RAII owner of a native responder QP set handle (destroyed before MRs and context).
struct ResponderQpSet {
    ctx: Arc<NativeArenaContext>,
    set: *mut c_void,
    qps: Vec<CuteafdRemoteArenaQp>,
}

// SAFETY: exclusively owned by the single-threaded server loop; destroyed before `ctx`.
unsafe impl Send for ResponderQpSet {}

impl ResponderQpSet {
    fn create(ctx: Arc<NativeArenaContext>, qps: u32) -> Result<Self, G0Error> {
        // SAFETY: `ctx.raw()` stays live via `Arc<NativeArenaContext>` inside `Self`.
        let (set, descriptors) = unsafe {
            ctx.library
                .remote_arena_create_set(ctx.raw(), RemoteArenaRole::Responder, qps, 0)
                .map_err(|e| G0Error::Runtime(format!("responder create_set failed: {e:#}")))?
        };
        Ok(Self {
            ctx,
            set,
            qps: descriptors,
        })
    }

    fn connect_all(&mut self, peers: &[WireQpDesc], depth: u32) -> Result<(), G0Error> {
        if peers.len() != self.qps.len() {
            return Err(G0Error::InvalidConfig(format!(
                "responder expected {} initiator QPs, got {}",
                self.qps.len(),
                peers.len()
            )));
        }
        for (idx, peer) in peers.iter().enumerate() {
            let native_peer: CuteafdRemoteArenaQp = (*peer).into();
            // SAFETY: `self.set` is live and exclusively owned.
            unsafe {
                self.ctx
                    .library
                    .remote_arena_connect(self.set, idx as u32, &native_peer, depth)
                    .map_err(|e| {
                        G0Error::Runtime(format!("responder connect qp {idx} failed: {e:#}"))
                    })?;
            }
        }
        Ok(())
    }
}

impl Drop for ResponderQpSet {
    fn drop(&mut self) {
        if !self.set.is_null() {
            // SAFETY: exclusively owned; destroyed before `self.ctx` drops.
            if let Err(err) = unsafe { self.ctx.library.remote_arena_destroy_set(self.set) } {
                tracing::error!(%err, "failed to destroy ResponderQpSet on drop");
            }
            self.set = std::ptr::null_mut();
        }
    }
}

/// RAII owner of a registered host or device MR handle on `NativeArenaContext`.
struct RegisteredRegionGuard {
    ctx: Arc<NativeArenaContext>,
    region: u32,
    active: bool,
}

impl RegisteredRegionGuard {
    fn new(ctx: Arc<NativeArenaContext>, region: u32) -> Self {
        Self {
            ctx,
            region,
            active: true,
        }
    }
}

impl Drop for RegisteredRegionGuard {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: all initiator engines/QP sets drop before MR guards (struct field order).
            if let Err(err) = unsafe {
                self.ctx
                    .library
                    .remote_arena_deregister(self.ctx.raw(), self.region)
            } {
                tracing::error!(region = self.region, %err, "failed to deregister MR on drop");
            }
            self.active = false;
        }
    }
}

/// RAII owner of an allocated host pinned buffer via `NativeLibrary::alloc_host_buffer`.
struct OwnedHostBuffer {
    library: Arc<NativeLibrary>,
    buf: CuteafdHostBuffer,
}

// SAFETY: exclusively owned host pinned allocation; freed on Drop after MR deregister.
unsafe impl Send for OwnedHostBuffer {}

impl OwnedHostBuffer {
    fn alloc(library: Arc<NativeLibrary>, bytes: usize) -> Result<Self, G0Error> {
        let tag = Tag::new(MemoryKind::Staging, "remote-arena/g0-host-landing");
        let buf = library
            .alloc_host_buffer(bytes, tag)
            .map_err(|e| G0Error::Runtime(format!("alloc_host_buffer({bytes}) failed: {e:#}")))?;
        Ok(Self { library, buf })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.buf.ptr` is a live host allocation of `self.buf.bytes`.
        unsafe { std::slice::from_raw_parts(self.buf.ptr.cast::<u8>(), self.buf.bytes) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `[ptr, ptr + bytes)`.
        unsafe { std::slice::from_raw_parts_mut(self.buf.ptr.cast::<u8>(), self.buf.bytes) }
    }
}

impl Drop for OwnedHostBuffer {
    fn drop(&mut self) {
        if !self.buf.ptr.is_null() {
            if let Err(err) = self.library.free_host_buffer(&mut self.buf) {
                tracing::error!(%err, "failed to free OwnedHostBuffer on drop");
            }
        }
    }
}

/// RAII owner of an over-allocated, 4 KiB-interior-aligned GPUDirect dmabuf device buffer (RFC B2).
struct OwnedDmabufDeviceBuffer {
    library: Arc<NativeLibrary>,
    raw_buf: CuteafdDeviceBuffer,
    interior_ptr: usize,
    interior_bytes: usize,
}

// SAFETY: exclusively owned CUDA device allocation; freed on Drop after MR deregister.
unsafe impl Send for OwnedDmabufDeviceBuffer {}

impl OwnedDmabufDeviceBuffer {
    fn alloc(library: Arc<NativeLibrary>, logical_bytes: usize) -> Result<Self, G0Error> {
        let raw_bytes = dmabuf_overalloc_bytes(logical_bytes, REMOTE_ARENA_DMABUF_ALIGN)?;
        let tag = Tag::new(MemoryKind::Transport, "remote-arena/g0-gpu-dmabuf");
        let raw_buf = library
            .alloc_device_buffer(raw_bytes, tag)
            .map_err(|e| G0Error::Runtime(format!("alloc_device_buffer({raw_bytes}) failed: {e:#}")))?;
        let interior = dmabuf_interior_range(
            raw_buf.ptr as usize,
            raw_buf.bytes,
            logical_bytes,
            REMOTE_ARENA_DMABUF_ALIGN,
        )?;
        Ok(Self {
            library,
            raw_buf,
            interior_ptr: interior.interior_ptr,
            interior_bytes: interior.interior_bytes,
        })
    }

    fn slice_view(&self, offset: usize, len: usize) -> Result<CuteafdDeviceBuffer, G0Error> {
        if offset.checked_add(len).is_none_or(|e| e > self.interior_bytes) {
            return Err(G0Error::InvalidConfig(format!(
                "GPU slice [{offset}, +{len}) exceeds interior bytes {}",
                self.interior_bytes
            )));
        }
        Ok(CuteafdDeviceBuffer {
            ptr: (self.interior_ptr + offset) as *mut c_void,
            bytes: len,
            device_id: self.raw_buf.device_id,
            flags: self.raw_buf.flags,
        })
    }
}

impl Drop for OwnedDmabufDeviceBuffer {
    fn drop(&mut self) {
        if !self.raw_buf.ptr.is_null() {
            if let Err(err) = self.library.free_device_buffer(&mut self.raw_buf) {
                tracing::error!(%err, "failed to free OwnedDmabufDeviceBuffer on drop");
            }
        }
    }
}

/// Configuration for the Spark target/responder server (`cuteafd bench-remote-arena --mode server`).
#[derive(Clone)]
pub struct G0ServerConfig {
    pub listen: String,
    pub rank: usize,
    pub arena_bytes: usize,
    pub qps: u32,
    pub native_lib: PathBuf,
    pub rdma_device: Option<String>,
    pub rdma_port: Option<u32>,
    pub gid_index: Option<u32>,
    pub sysfs_root: PathBuf,
    pub timeout: Duration,
    /// Per-run shared authentication secret required whenever binding a non-loopback interface
    /// (and enforced on loopback whenever configured).
    pub auth_token: Option<String>,
}

impl std::fmt::Debug for G0ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G0ServerConfig")
            .field("listen", &self.listen)
            .field("rank", &self.rank)
            .field("arena_bytes", &self.arena_bytes)
            .field("qps", &self.qps)
            .field("native_lib", &self.native_lib)
            .field("rdma_device", &self.rdma_device)
            .field("rdma_port", &self.rdma_port)
            .field("gid_index", &self.gid_index)
            .field("sysfs_root", &self.sysfs_root)
            .field("timeout", &self.timeout)
            .field("auth_token", &self.auth_token.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

fn validate_bind_addr_auth(addr: SocketAddr, auth_token: Option<&str>) -> Result<(), G0Error> {
    if matches!(auth_token, Some("")) {
        return Err(G0Error::InvalidConfig(
            "server auth_token must not be empty".into(),
        ));
    }
    if !addr.ip().is_loopback() && auth_token.is_none() {
        return Err(G0Error::InvalidConfig(format!(
            "refusing to bind RemoteArena G0 responder on non-loopback address {addr} without \
             --auth-token / CUTEAFD_G0_AUTH_TOKEN"
        )));
    }
    Ok(())
}

fn validate_listen_spec_auth(listen: &str, auth_token: Option<&str>) -> Result<(), G0Error> {
    if matches!(auth_token, Some("")) {
        return Err(G0Error::InvalidConfig(
            "server auth_token must not be empty".into(),
        ));
    }
    if let Ok(addr) = listen.parse::<SocketAddr>() {
        return validate_bind_addr_auth(addr, auth_token);
    }
    if let Ok(addrs) = listen.to_socket_addrs() {
        for addr in addrs {
            validate_bind_addr_auth(addr, auth_token)?;
        }
    }
    Ok(())
}

fn authenticate_hello(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    expected_rank: usize,
    expected_auth_token: Option<&str>,
) -> Result<(String, u32), G0Error> {
    // Issue a fresh per-connection 32-byte random challenge so the initiator proves possession
    // of `auth_token` via one-shot HMAC-SHA256 without ever transmitting the raw token.
    let challenge_nonce = generate_challenge_nonce()?;
    write_frame(
        stream,
        &ControlResponse::Challenge {
            protocol_version: G0_PROTOCOL_VERSION,
            challenge_nonce_hex: encode_hex(&challenge_nonce),
        },
    )?;

    let hello: ControlRequest = read_frame(reader)?;
    match hello {
        ControlRequest::Hello {
            protocol_version,
            session_id,
            expected_rank: req_rank,
            qps,
            auth_proof,
        } => {
            if let Some(expected) = expected_auth_token {
                if !verify_hello_auth_proof(
                    expected,
                    &challenge_nonce,
                    &session_id,
                    req_rank,
                    auth_proof.as_deref(),
                ) {
                    let _ = write_frame(
                        stream,
                        &ControlResponse::Error {
                            message: "authentication failed".into(),
                        },
                    );
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return Err(ProtocolError::Unauthorized.into());
                }
            }
            if protocol_version != G0_PROTOCOL_VERSION {
                let err = format!(
                    "protocol version mismatch: expected {G0_PROTOCOL_VERSION}, got {protocol_version}"
                );
                let _ = write_frame(stream, &ControlResponse::Error { message: err });
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return Err(ProtocolError::VersionMismatch {
                    expected: G0_PROTOCOL_VERSION,
                    actual: protocol_version,
                }
                .into());
            }
            if req_rank != expected_rank {
                let err = format!(
                    "rank mismatch: server is rank {expected_rank}, initiator expected {req_rank}"
                );
                let _ = write_frame(stream, &ControlResponse::Error { message: err.clone() });
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return Err(G0Error::InvalidConfig(err));
            }
            Ok((session_id, qps))
        }
        other => {
            let err = format!("expected Hello request, got {other:?}");
            let _ = write_frame(stream, &ControlResponse::Error { message: err.clone() });
            let _ = stream.shutdown(std::net::Shutdown::Both);
            Err(G0Error::Runtime(err))
        }
    }
}

/// Client side of the one-shot server-challenge HMAC-SHA256 `Hello` handshake.
/// Reads `ControlResponse::Challenge`, computes `auth_proof` when `auth_token` is present, and
/// sends `ControlRequest::Hello` without ever placing the raw bearer token on the wire.
fn client_send_hello_handshake(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    session_id: &str,
    rank: usize,
    qps: u32,
    auth_token: Option<&str>,
) -> Result<(), G0Error> {
    let challenge_nonce = match read_frame::<ControlResponse>(reader)? {
        ControlResponse::Challenge {
            protocol_version,
            challenge_nonce_hex,
        } => {
            if protocol_version != G0_PROTOCOL_VERSION {
                return Err(ProtocolError::VersionMismatch {
                    expected: G0_PROTOCOL_VERSION,
                    actual: protocol_version,
                }
                .into());
            }
            decode_hex_32(&challenge_nonce_hex).ok_or_else(|| {
                G0Error::Runtime(format!(
                    "invalid challenge nonce from rank {rank} (expected 64 hex chars)"
                ))
            })?
        }
        ControlResponse::Error { message } => {
            return Err(ProtocolError::RemoteError(message).into());
        }
        other => {
            return Err(G0Error::Runtime(format!(
                "expected Challenge from rank {rank}, got {other:?}"
            )));
        }
    };

    let auth_proof = auth_token
        .map(|tok| compute_hello_auth_proof(tok, &challenge_nonce, session_id, rank));
    write_frame(
        stream,
        &ControlRequest::Hello {
            protocol_version: G0_PROTOCOL_VERSION,
            session_id: session_id.to_owned(),
            expected_rank: rank,
            qps,
            auth_proof,
        },
    )?;
    Ok(())
}

/// Runs the production Spark responder role:
/// binds control TCP socket, prints a machine-readable `REMOTE_ARENA_G0_READY` line, accepts
/// the RTX initiator session, verifies per-run authentication in constant time BEFORE exposing
/// arena credentials or accepting QP descriptors, allocates a strict 2 MiB THP arena via
/// `StagedRemoteArena` -> `CommittedRemoteArena` (`ThpHostArena`), registers
/// `LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE` at IOVA 0 via `cuteafd_remote_arena_register_host`,
/// exchanges QP metadata, captures sysfs counters before/after every trial, verifies written bytes
/// on demand, and exits cleanly.
pub fn run_g0_server(cfg: G0ServerConfig) -> Result<(), G0Error> {
    if cfg.arena_bytes == 0 || cfg.arena_bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(G0Error::InvalidConfig(format!(
            "server arena_bytes ({}) must be nonzero and a multiple of 2 MiB ({REMOTE_ARENA_THP_BYTES})",
            cfg.arena_bytes
        )));
    }
    if cfg.qps == 0 || cfg.qps > 16 {
        return Err(G0Error::InvalidConfig(format!(
            "server qps ({}) must be in 1..=16",
            cfg.qps
        )));
    }
    validate_listen_spec_auth(&cfg.listen, cfg.auth_token.as_deref())?;

    // SAFETY: caller provides the path to `libcuteafd_native.so`.
    let library = Arc::new(
        unsafe { NativeLibrary::load(&cfg.native_lib) }.map_err(|e| {
            G0Error::Runtime(format!(
                "loading native library {}: {e:#}",
                cfg.native_lib.display()
            ))
        })?,
    );

    let listener = TcpListener::bind(&cfg.listen)?;
    let local_addr = listener.local_addr()?;
    validate_bind_addr_auth(local_addr, cfg.auth_token.as_deref())?;
    let hostname = short_hostname();

    // Emit single-line readiness banner for the fleet runner (`scripts/bench/remote-arena-g0.py`).
    let ready_json = serde_json::json!({
        "rank": cfg.rank,
        "hostname": hostname,
        "listen": local_addr.to_string(),
        "arena_bytes": cfg.arena_bytes,
        "pid": std::process::id(),
    });
    println!("REMOTE_ARENA_G0_READY {ready_json}");
    let _ = std::io::stdout().flush();

    // Wait for initiator connection with bounded accept timeout so orphan servers never linger.
    listener.set_nonblocking(true)?;
    let accept_deadline = Instant::now() + cfg.timeout;
    let (mut stream, peer_addr) = loop {
        match listener.accept() {
            Ok(pair) => break pair,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= accept_deadline {
                    return Err(G0Error::Runtime(format!(
                        "timed out waiting for initiator connection after {} ms",
                        cfg.timeout.as_millis()
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => return Err(G0Error::Io(err)),
        }
    };
    stream.set_nonblocking(false)?;
    configure_control_stream(&stream, cfg.timeout)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    tracing::info!(rank = cfg.rank, %peer_addr, "RemoteArena G0 server accepted initiator");

    // Step 1: Authenticate Hello in constant time BEFORE opening RDMA or sharing rkey/QPs.
    let (session_id, requested_qps) = authenticate_hello(
        &mut stream,
        &mut reader,
        cfg.rank,
        cfg.auth_token.as_deref(),
    )?;

    // Step 2: Resolve RDMA route, open production RemoteArena context, allocate strict 2 MiB THP
    // arena + register KV_ARENA MR (LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE, iova_zero=true).
    let selection = match resolve_rdma_selection(
        cfg.rdma_device.as_deref(),
        cfg.rdma_port,
        cfg.gid_index,
        stream.local_addr().ok().map(|addr| addr.ip()),
    ) {
        Ok(sel) => sel,
        Err(err) => {
            let _ = write_frame(
                &mut stream,
                &ControlResponse::Error {
                    message: err.to_string(),
                },
            );
            return Err(err);
        }
    };

    let ctx = match NativeArenaContext::open(Arc::clone(&library), selection.clone()) {
        Ok(c) => c,
        Err(err) => {
            let _ = write_frame(
                &mut stream,
                &ControlResponse::Error {
                    message: err.to_string(),
                },
            );
            return Err(err);
        }
    };

    // SAFETY: `ctx` stays alive in this stack frame strictly past `committed_arena` release.
    let registrar = Arc::new(unsafe { NativeArenaRegistrar::new(Arc::clone(&library), ctx.raw()) });
    let staged = match StagedRemoteArena::allocate(RemoteArenaOwner::Kv, cfg.arena_bytes, registrar) {
        Ok(s) => s,
        Err(refusal) => {
            let _ = write_frame(
                &mut stream,
                &ControlResponse::Error {
                    message: refusal.to_string(),
                },
            );
            return Err(G0Error::Refusal(refusal));
        }
    };
    let mut committed: CommittedRemoteArena<NativeArenaRegistrar> = staged.commit();
    let mr = committed
        .mr()
        .ok_or_else(|| G0Error::Runtime("committed RemoteArena missing active MR".into()))?;
    let smaps = committed
        .smaps_check()
        .ok_or_else(|| G0Error::Runtime("committed RemoteArena missing smaps check".into()))?;
    let admission = committed
        .admission()
        .ok_or_else(|| G0Error::Runtime("committed RemoteArena missing admission report".into()))?;
    let thp_stats = ThpVerificationStats::from_arena(
        committed.bytes() as u64,
        smaps,
        admission,
        committed.accounting(),
    );

    // Step 3: Create main responder QP set (declared AFTER `committed` so Rust drops QPs FIRST!).
    let mut main_set = ResponderQpSet::create(Arc::clone(&ctx), requested_qps)?;
    let mut probe_set: Option<ResponderQpSet> = None;

    write_frame(
        &mut stream,
        &ControlResponse::HelloAck {
            protocol_version: G0_PROTOCOL_VERSION,
            session_id: session_id.clone(),
            rank: cfg.rank,
            hostname,
            rdma_device: selection.device.clone(),
            rdma_port: selection.port,
            gid_index: selection.gid_index,
            caps: ctx.caps.into(),
            arena_bytes: committed.bytes() as u64,
            rkey: mr.rkey,
            thp_stats,
            responder_qps: main_set.qps.iter().copied().map(Into::into).collect(),
        },
    )?;

    // Step 4: Serve control loop until Shutdown or clean EOF.
    let mut active_before_counters: Option<PortCounterSnapshot> = None;
    let mut active_cpu_start: Option<u64> = None;
    let mut active_wall_start = Instant::now();

    loop {
        let req: ControlRequest = match read_frame(&mut reader) {
            Ok(req) => req,
            Err(ProtocolError::UnexpectedEof) => {
                tracing::info!(rank = cfg.rank, "initiator closed control stream; tearing down");
                break;
            }
            Err(err) => {
                drop(probe_set);
                drop(main_set);
                let _ = committed.release();
                return Err(err.into());
            }
        };

        match req {
            ControlRequest::Connect {
                session_id: req_sess,
                set_name,
                initiator_qps,
                negotiated_depth,
            } => {
                if req_sess != session_id {
                    let msg = format!("session mismatch in Connect: {req_sess}");
                    let _ = write_frame(&mut stream, &ControlResponse::Error { message: msg.clone() });
                    return Err(ProtocolError::SessionMismatch {
                        expected: session_id,
                        actual: req_sess,
                    }
                    .into());
                }
                let connect_res = match set_name.as_str() {
                    "main" => main_set.connect_all(&initiator_qps, negotiated_depth),
                    "probe" => match probe_set.as_mut() {
                        Some(ps) => ps.connect_all(&initiator_qps, negotiated_depth),
                        None => Err(G0Error::Runtime("probe QP set not created".into())),
                    },
                    other => Err(G0Error::InvalidConfig(format!("unknown QP set `{other}`"))),
                };
                if let Err(err) = connect_res {
                    let _ = write_frame(
                        &mut stream,
                        &ControlResponse::Error {
                            message: err.to_string(),
                        },
                    );
                    return Err(err);
                }
                write_frame(
                    &mut stream,
                    &ControlResponse::Connected {
                        session_id: session_id.clone(),
                        set_name,
                        negotiated_depth,
                    },
                )?;
            }
            ControlRequest::CreateProbeSet {
                session_id: req_sess,
                qps,
            } => {
                if req_sess != session_id {
                    let _ = write_frame(
                        &mut stream,
                        &ControlResponse::Error {
                            message: "session mismatch in CreateProbeSet".into(),
                        },
                    );
                    return Err(ProtocolError::SessionMismatch {
                        expected: session_id,
                        actual: req_sess,
                    }
                    .into());
                }
                drop(probe_set.take());
                let ps = ResponderQpSet::create(Arc::clone(&ctx), qps)?;
                let responder_qps = ps.qps.iter().copied().map(Into::into).collect();
                probe_set = Some(ps);
                write_frame(
                    &mut stream,
                    &ControlResponse::ProbeSetReady {
                        session_id: session_id.clone(),
                        responder_qps,
                    },
                )?;
            }
            ControlRequest::PrepareTrial {
                trial_id,
                op,
                payload_bytes,
                batch,
                payload_seed,
                index_seed,
            } => {
                let unique = matches!(op, WireOp::Write);
                let offsets = match generate_offsets(
                    committed.bytes() as u64,
                    payload_bytes,
                    batch,
                    cfg.rank,
                    index_seed,
                    unique,
                ) {
                    Ok(o) => o,
                    Err(err) => {
                        let _ = write_frame(
                            &mut stream,
                            &ControlResponse::Error {
                                message: err.to_string(),
                            },
                        );
                        drop(probe_set);
                        drop(main_set);
                        let _ = committed.release();
                        return Err(err.into());
                    }
                };
                // READ: fill expected pattern into arena; WRITE: poison arena with expected^0xFF.
                let poison = matches!(op, WireOp::Write);
                if let Err(err) = prepare_arena_slices(
                    committed.as_mut_slice(),
                    &offsets,
                    payload_bytes,
                    payload_seed,
                    cfg.rank,
                    poison,
                ) {
                    let _ = write_frame(
                        &mut stream,
                        &ControlResponse::Error {
                            message: err.to_string(),
                        },
                    );
                    drop(probe_set);
                    drop(main_set);
                    let _ = committed.release();
                    return Err(err.into());
                }
                let counters_before =
                    read_optional_counters(&cfg.sysfs_root, &selection.device, selection.port);
                active_before_counters = counters_before.clone();
                active_cpu_start = read_process_cpu_ns();
                active_wall_start = Instant::now();
                write_frame(
                    &mut stream,
                    &ControlResponse::Prepared {
                        trial_id,
                        counters_before,
                    },
                )?;
            }
            ControlRequest::FinishTrial {
                trial_id,
                op,
                payload_bytes,
                batch,
                payload_seed,
                index_seed,
            } => {
                let wall_ns = active_wall_start.elapsed().as_nanos() as u64;
                let cpu_end = read_process_cpu_ns();
                let spark_cpu_ns = active_cpu_start
                    .zip(cpu_end)
                    .and_then(|(b, a)| a.checked_sub(b));
                let counters_after =
                    read_optional_counters(&cfg.sysfs_root, &selection.device, selection.port);
                let counter_delta = active_before_counters
                    .take()
                    .zip(counters_after)
                    .and_then(|(b, a)| b.delta(&a).ok());

                let write_verify = if matches!(op, WireOp::Write) {
                    let offsets = match generate_offsets(
                        committed.bytes() as u64,
                        payload_bytes,
                        batch,
                        cfg.rank,
                        index_seed,
                        true,
                    ) {
                        Ok(o) => o,
                        Err(err) => {
                            let _ = write_frame(
                                &mut stream,
                                &ControlResponse::Error {
                                    message: err.to_string(),
                                },
                            );
                            drop(probe_set);
                            drop(main_set);
                            let _ = committed.release();
                            return Err(err.into());
                        }
                    };
                    match verify_arena_slices(
                        committed.as_slice(),
                        &offsets,
                        payload_bytes,
                        payload_seed,
                        cfg.rank,
                    ) {
                        Ok(report) => Some(report),
                        Err(err) => {
                            let _ = write_frame(
                                &mut stream,
                                &ControlResponse::Error {
                                    message: err.to_string(),
                                },
                            );
                            drop(probe_set);
                            drop(main_set);
                            let _ = committed.release();
                            return Err(err.into());
                        }
                    }
                } else {
                    None
                };

                write_frame(
                    &mut stream,
                    &ControlResponse::Finished {
                        trial_id,
                        counter_delta,
                        write_verify,
                        spark_cpu_ns,
                        spark_wall_ns: wall_ns.max(1),
                    },
                )?;
            }
            ControlRequest::Shutdown {
                session_id: req_sess,
            } => {
                let _ = write_frame(
                    &mut stream,
                    &ControlResponse::ShutdownAck {
                        session_id: req_sess,
                    },
                );
                break;
            }
            ControlRequest::Hello { .. } => {
                let _ = write_frame(
                    &mut stream,
                    &ControlResponse::Error {
                        message: "unexpected duplicate Hello".into(),
                    },
                );
            }
        }
    }

    // Strict ordered teardown: destroy QP sets -> release THP arena & deregister MR -> close ctx.
    drop(probe_set);
    drop(main_set);
    committed.release()?;
    drop(ctx);
    tracing::info!(rank = cfg.rank, "RemoteArena G0 server shut down cleanly");
    Ok(())
}

/// Configuration for the RTX initiator client (`cuteafd bench-remote-arena --mode client`).
#[derive(Clone)]
pub struct G0ClientConfig {
    pub peers: Vec<String>,
    pub matrix: G0MatrixConfig,
    pub cuda_device: i32,
    pub native_lib: Option<PathBuf>,
    pub rdma_device: Option<String>,
    pub rdma_port: Option<u32>,
    pub gid_index: Option<u32>,
    pub sysfs_root: PathBuf,
    pub output_dir: PathBuf,
    pub timeout: Duration,
    pub skip_gpu_probe: bool,
    pub auth_token: Option<String>,
    pub mock: bool,
    pub mock_ranks: usize,
    pub mock_arena_bytes: usize,
    pub mock_options: MockSimulationOptions,
}

impl std::fmt::Debug for G0ClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G0ClientConfig")
            .field("peers", &self.peers)
            .field("matrix", &self.matrix)
            .field("cuda_device", &self.cuda_device)
            .field("native_lib", &self.native_lib)
            .field("rdma_device", &self.rdma_device)
            .field("rdma_port", &self.rdma_port)
            .field("gid_index", &self.gid_index)
            .field("sysfs_root", &self.sysfs_root)
            .field("output_dir", &self.output_dir)
            .field("timeout", &self.timeout)
            .field("skip_gpu_probe", &self.skip_gpu_probe)
            .field("auth_token", &self.auth_token.as_ref().map(|_| "<redacted>"))
            .field("mock", &self.mock)
            .field("mock_ranks", &self.mock_ranks)
            .field("mock_arena_bytes", &self.mock_arena_bytes)
            .field("mock_options", &self.mock_options)
            .finish()
    }
}

/// Optional deterministic simulation toggles used in CPU unit tests (`--mock` mode only).
#[derive(Debug, Clone, Default)]
pub struct MockSimulationOptions {
    pub ro1_registration_unsupported: bool,
    pub ro1_inject_write_corruption: bool,
    pub ro1_inject_warmup_only_write_corruption: bool,
    pub ro0_inject_warmup_only_write_corruption: bool,
    pub ro1_probe_drop_marker_flush: bool,
    pub mock_rdma_device: Option<String>,
    pub mock_rdma_port: Option<u32>,
}

/// Abstract cluster session shared by production RDMA hardware and `--mock` CPU loopback so
/// all 4 G0 suites execute identical scheduling, verification, and reporting code.
trait G0ClusterSession {
    fn metadata(&self) -> G0Metadata;
    fn rank_count(&self) -> usize;
    fn ro1_registration_status(&self) -> (bool, Option<String>);

    /// Executes one synchronized multi-rank trial across ranks `0..cell.rank_count`.
    fn run_trial(
        &mut self,
        cell: &PlannedCell,
        trial_id: &str,
        repetition: usize,
        payload_seed: u64,
        index_seed: u64,
    ) -> Result<TrialSample, G0Error>;

    /// Executes Suite 4's dedicated `RO=1` RDMA_READ fail-closed verification on rank 0 without
    /// terminating the main timed QP set.
    fn verify_ro1_read_fail_closed(&mut self, payload_bytes: usize) -> Result<Ro1ReadFailClosedCheck, G0Error>;

    /// Graceful teardown of all remote servers and local handles.
    fn shutdown(&mut self);
}

/// Per-rank state inside the production RDMA initiator session.
struct RdmaRankPeer {
    info: RankInfoReport,
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    engine: RemoteArenaEngine<NativeRemoteArenaBackend>,
}

/// Production RTX initiator session over `libcuteafd_native` Appendix A FFI + `RemoteArenaEngine`.
struct RdmaClusterSession {
    // Field order is teardown order:
    // 1. `peers` (destroys all initiator QP sets first)
    // 2. `host_mr`, `gpu_mr_ro0`, `gpu_mr_ro1` (deregisters all MRs second)
    // 3. `host_buf`, `gpu_buf` (frees pinned host + CUDA device allocations third)
    // 4. `ctx` (closes RemoteArena context last)
    peers: Vec<RdmaRankPeer>,
    host_mr: RegisteredRegionGuard,
    gpu_mr_ro0: RegisteredRegionGuard,
    gpu_mr_ro1: Option<RegisteredRegionGuard>,
    ro1_registration_error: Option<String>,
    host_buf: OwnedHostBuffer,
    gpu_buf: OwnedDmabufDeviceBuffer,
    host_rank_stride: usize,
    gpu_rank_stride: usize,
    ctx: Arc<NativeArenaContext>,
    metadata: G0Metadata,
    sysfs_root: PathBuf,
    timeout: Duration,
    session_id: String,
}

impl RdmaClusterSession {
    fn connect(cfg: &G0ClientConfig) -> Result<Self, G0Error> {
        if cfg.peers.is_empty() {
            return Err(G0Error::InvalidConfig(
                "production RDMA client requires at least one --peers HOST:PORT".into(),
            ));
        }
        cfg.matrix.validate(cfg.peers.len())?;

        let native_path = cfg
            .native_lib
            .clone()
            .or_else(|| std::env::var_os("CUTEAFD_NATIVE_LIB").map(PathBuf::from))
            .ok_or_else(|| {
                G0Error::InvalidConfig(
                    "production RDMA mode requires --native-lib or CUTEAFD_NATIVE_LIB".into(),
                )
            })?;

        // SAFETY: caller provides the path to `libcuteafd_native.so`.
        let library = Arc::new(
            unsafe { NativeLibrary::load(&native_path) }.map_err(|e| {
                G0Error::Runtime(format!(
                    "loading native library {}: {e:#}",
                    native_path.display()
                ))
            })?,
        );

        library
            .cuda_set_device(cfg.cuda_device)
            .map_err(|e| G0Error::Runtime(format!("cuda_set_device({}) failed: {e:#}", cfg.cuda_device)))?;
        let gpu_pci_bus_id = library.cuda_device_pci_bus_id(cfg.cuda_device);

        // Resolve peer addresses and local RoCE route first without opening TCP sockets
        // yet so local GPU probe and MR registrations never leave Spark control sockets idle.
        let mut peer_addrs = Vec::with_capacity(cfg.peers.len());
        for (rank, peer_str) in cfg.peers.iter().enumerate() {
            let addr: SocketAddr = peer_str
                .to_socket_addrs()
                .map_err(|e| {
                    G0Error::Runtime(format!("resolving peer rank {rank} `{peer_str}`: {e}"))
                })?
                .next()
                .ok_or_else(|| {
                    G0Error::Runtime(format!("peer rank {rank} `{peer_str}` resolved to no address"))
                })?;
            peer_addrs.push((peer_str.clone(), addr));
        }

        let routed_local_ip = if cfg.rdma_device.is_some()
            && cfg.rdma_port.is_some()
            && cfg.gid_index.is_some()
        {
            None
        } else {
            match peer_addrs.first() {
                Some((peer_str, addr)) => Some(fabric::route_source(*addr).map_err(|e| {
                    G0Error::Runtime(format!(
                        "resolving local RoCE route to peer rank 0 `{peer_str}` ({addr}): {e}"
                    ))
                })?),
                None => None,
            }
        };
        let selection = resolve_rdma_selection(
            cfg.rdma_device.as_deref(),
            cfg.rdma_port,
            cfg.gid_index,
            routed_local_ip,
        )?;

        let gpu_landing_probe = if cfg.skip_gpu_probe {
            None
        } else {
            let probe = gpu_landing_probe(&library, &selection, 64 * 1024, 16)
                .map_err(|e| G0Error::Runtime(format!("gpu_landing_probe failed: {e:#}")))?;
            Some(GpuProbeReport::from(&probe))
        };

        let ctx = NativeArenaContext::open(Arc::clone(&library), selection.clone())?;
        let session_id = default_session_id();

        // Size initiator per-rank host and GPU buffers for the largest requested cell.
        let max_engram_bytes = cfg
            .matrix
            .engram_batches
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .saturating_mul(G0_ENGRAM_ROW_BYTES);
        let max_kv_bytes = cfg
            .matrix
            .kv_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(4096)
            .saturating_mul(cfg.matrix.kv_batch);

        let host_rank_stride =
            dmabuf_aligned_export_bytes(max_engram_bytes.max(4096), REMOTE_ARENA_DMABUF_ALIGN)?;
        let gpu_rank_stride =
            dmabuf_aligned_export_bytes(max_kv_bytes.max(4096), REMOTE_ARENA_DMABUF_ALIGN)?;
        let total_host_bytes = host_rank_stride.saturating_mul(cfg.peers.len());
        let total_gpu_bytes = gpu_rank_stride.saturating_mul(cfg.peers.len());

        let mut host_buf = OwnedHostBuffer::alloc(Arc::clone(&library), total_host_bytes)?;
        // SAFETY: `host_buf` is dropped strictly after `host_mr` (field order).
        let host_reg = unsafe {
            library
                .remote_arena_register_host(
                    ctx.raw(),
                    host_buf.buf.ptr,
                    host_buf.buf.bytes,
                    RemoteArenaAccess::COORDINATOR_LANDING,
                    false,
                )
                .map_err(|e| G0Error::Runtime(format!("register host landing MR failed: {e:#}")))?
        };
        let host_mr = RegisteredRegionGuard::new(Arc::clone(&ctx), host_reg.region);

        let gpu_buf = OwnedDmabufDeviceBuffer::alloc(Arc::clone(&library), total_gpu_bytes)?;
        // SAFETY: `gpu_buf` interior is 4 KiB-aligned and outlives `gpu_mr_ro0` & `gpu_mr_ro1`.
        let (ro0_region, _ro0_lkey) = unsafe {
            library
                .remote_arena_register_device(
                    ctx.raw(),
                    gpu_buf.interior_ptr as *mut c_void,
                    gpu_buf.interior_bytes,
                    false,
                )
                .map_err(|e| {
                    G0Error::Runtime(format!("register GPU dmabuf RO=0 MR failed: {e:#}"))
                })?
        };
        let gpu_mr_ro0 = RegisteredRegionGuard::new(Arc::clone(&ctx), ro0_region);

        // Attempt RO=1 (`relaxed_read_source = true`) device dmabuf MR registration over the same
        // aligned GPU interior; if unsupported by NIC/kernel, record fail-closed rather than aborting.
        let (gpu_mr_ro1, ro1_registration_error) = match unsafe {
            library.remote_arena_register_device(
                ctx.raw(),
                gpu_buf.interior_ptr as *mut c_void,
                gpu_buf.interior_bytes,
                true,
            )
        } {
            Ok((ro1_region, _ro1_lkey)) => (
                Some(RegisteredRegionGuard::new(Arc::clone(&ctx), ro1_region)),
                None,
            ),
            Err(err) => {
                tracing::warn!(%err, "GPU dmabuf RO=1 (relaxed_read_source=true) MR registration unsupported; Suite 4 will report fail-closed");
                (None, Some(format!("{err:#}")))
            }
        };

        // Connect each Spark control channel immediately before its Hello handshake
        // (after all local probe/context/MR registrations have finished).
        let mut peers = Vec::with_capacity(peer_addrs.len());
        let mut min_negotiated_depth = u32::MAX;

        for (rank, (peer_addr, addr)) in peer_addrs.into_iter().enumerate() {
            let mut stream = TcpStream::connect_timeout(&addr, cfg.timeout)?;
            configure_control_stream(&stream, cfg.timeout)?;
            let mut reader = BufReader::new(stream.try_clone()?);
            client_send_hello_handshake(
                &mut stream,
                &mut reader,
                &session_id,
                rank,
                cfg.matrix.qps_per_rank,
                cfg.auth_token.as_deref(),
            )?;
            let resp: ControlResponse = read_frame(&mut reader)?;
            let (
                hostname,
                rdma_device,
                rdma_port,
                gid_index,
                peer_caps,
                arena_bytes,
                rkey,
                thp_stats,
                responder_qps,
            ) = match resp {
                ControlResponse::HelloAck {
                    hostname,
                    rdma_device,
                    rdma_port,
                    gid_index,
                    caps,
                    arena_bytes,
                    rkey,
                    thp_stats,
                    responder_qps,
                    ..
                } => (
                    hostname,
                    rdma_device,
                    rdma_port,
                    gid_index,
                    caps,
                    arena_bytes,
                    rkey,
                    thp_stats,
                    responder_qps,
                ),
                ControlResponse::Error { message } => {
                    return Err(ProtocolError::RemoteError(message).into());
                }
                other => {
                    return Err(G0Error::Runtime(format!(
                        "unexpected Hello response from rank {rank}: {other:?}"
                    )));
                }
            };

            // Verify arena fits the largest requested KV WRITE batch.
            if arena_bytes < max_kv_bytes as u64 {
                return Err(G0Error::InvalidConfig(format!(
                    "rank {rank} ({hostname}) arena_bytes ({arena_bytes}) < max KV batch extent ({max_kv_bytes})"
                )));
            }

            // SAFETY: `ctx` outlives `backend` via `RdmaClusterSession` field drop order.
            let (mut backend, init_qps) = unsafe {
                NativeRemoteArenaBackend::create_initiator_set(
                    Arc::clone(&library),
                    ctx.raw(),
                    cfg.matrix.qps_per_rank,
                    cfg.matrix.window_per_qp,
                    ctx.caps.max_msg_sz,
                )?
            };

            let depth = ctx
                .caps
                .max_qp_init_rd_atom
                .min(peer_caps.max_qp_rd_atom)
                .min(255)
                .min(cfg.matrix.window_per_qp);
            if depth == 0 {
                return Err(G0Error::Runtime(format!(
                    "zero negotiated RDMA read depth with rank {rank} (local_init={}, peer_resp={})",
                    ctx.caps.max_qp_init_rd_atom, peer_caps.max_qp_rd_atom
                )));
            }
            min_negotiated_depth = min_negotiated_depth.min(depth);

            // Tell responder to transition its QPs to RTR/RTS first, then transition initiator QPs.
            write_frame(
                &mut stream,
                &ControlRequest::Connect {
                    session_id: session_id.clone(),
                    set_name: "main".into(),
                    initiator_qps: init_qps.iter().copied().map(Into::into).collect(),
                    negotiated_depth: depth,
                },
            )?;
            match read_frame::<ControlResponse>(&mut reader)? {
                ControlResponse::Connected { .. } => {}
                ControlResponse::Error { message } => {
                    return Err(ProtocolError::RemoteError(message).into());
                }
                other => {
                    return Err(G0Error::Runtime(format!(
                        "unexpected Connect response from rank {rank}: {other:?}"
                    )));
                }
            }

            for (qp_idx, peer_qp) in responder_qps.iter().enumerate() {
                let native_peer: CuteafdRemoteArenaQp = (*peer_qp).into();
                backend.connect_qp(qp_idx, &native_peer, depth)?;
            }

            let engine_cfg = EngineConfig {
                drain_timeout: Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS),
                max_inflight_write_bytes: None,
            };
            let engine = RemoteArenaEngine::new(backend, engine_cfg)?;

            let info = RankInfoReport {
                rank,
                hostname,
                peer_addr,
                rdma_device,
                rdma_port,
                gid_index,
                rkey,
                arena_bytes,
                caps: peer_caps,
                thp_stats,
            };
            peers.push(RdmaRankPeer {
                info,
                stream,
                reader,
                engine,
            });
        }

        // Touch host buffer so pages are faulted before timed trials.
        host_buf.as_mut_slice().fill(0x5a);

        let ranks_meta: Vec<RankInfoReport> = peers.iter().map(|p| p.info.clone()).collect();
        let metadata = G0Metadata {
            schema_version: G0_REPORT_SCHEMA_VERSION,
            mode: G0RunMode::Rdma,
            git_sha: detect_git_sha(),
            session_id: session_id.clone(),
            hostname: short_hostname(),
            cuda_device: cfg.cuda_device,
            gpu_pci_bus_id,
            gpu_landing_probe,
            rdma_device: selection.device,
            rdma_port: selection.port,
            gid_index: selection.gid_index,
            caps: ctx.caps.into(),
            qps_per_rank: cfg.matrix.qps_per_rank,
            window_per_qp: cfg.matrix.window_per_qp,
            negotiated_read_depth: min_negotiated_depth,
            warmup_trials: cfg.matrix.warmup_trials,
            timed_trials: cfg.matrix.timed_trials,
            ranks: ranks_meta,
        };

        Ok(Self {
            peers,
            host_mr,
            gpu_mr_ro0,
            gpu_mr_ro1,
            ro1_registration_error,
            host_buf,
            gpu_buf,
            host_rank_stride,
            gpu_rank_stride,
            ctx,
            metadata,
            sysfs_root: cfg.sysfs_root.clone(),
            timeout: cfg.timeout,
            session_id,
        })
    }
}

impl G0ClusterSession for RdmaClusterSession {
    fn metadata(&self) -> G0Metadata {
        self.metadata.clone()
    }

    fn rank_count(&self) -> usize {
        self.peers.len()
    }

    fn ro1_registration_status(&self) -> (bool, Option<String>) {
        (
            self.gpu_mr_ro1.is_some(),
            self.ro1_registration_error.clone(),
        )
    }

    fn run_trial(
        &mut self,
        cell: &PlannedCell,
        trial_id: &str,
        repetition: usize,
        payload_seed: u64,
        index_seed: u64,
    ) -> Result<TrialSample, G0Error> {
        let active = cell.rank_count;
        if active == 0 || active > self.peers.len() {
            return Err(G0Error::InvalidConfig(format!(
                "active rank count {active} exceeds connected peers {}",
                self.peers.len()
            )));
        }

        let local_region = match (cell.memory, cell.relaxed_read_source) {
            (InitiatorMemory::HostPinned, _) => self.host_mr.region,
            (InitiatorMemory::GpuDmabuf, false) => self.gpu_mr_ro0.region,
            (InitiatorMemory::GpuDmabuf, true) => self
                .gpu_mr_ro1
                .as_ref()
                .ok_or_else(|| G0Error::Runtime("RO=1 GPU MR is not registered".into()))?
                .region,
        };
        let rank_stride = match cell.memory {
            InitiatorMemory::HostPinned => self.host_rank_stride,
            InitiatorMemory::GpuDmabuf => self.gpu_rank_stride,
        };
        let extent_bytes = cell.payload_bytes.saturating_mul(cell.batch_per_rank);
        let is_write = cell.opcode == RemoteArenaOpcode::Write;

        // Step 1: Prepare deterministic offsets, initiator buffers, engine write limits, and
        // Spark target arenas (which also capture BEFORE Spark NIC counters).
        let mut per_rank_offsets = Vec::with_capacity(active);
        let mut expected_shas = Vec::with_capacity(active);
        let mut per_rank_ops = Vec::with_capacity(active);

        for rank in 0..active {
            let peer = &mut self.peers[rank];
            peer.engine
                .set_max_inflight_write_bytes(cell.max_inflight_write_bytes)?;
            let offsets = generate_offsets(
                peer.info.arena_bytes,
                cell.payload_bytes,
                cell.batch_per_rank,
                rank,
                index_seed,
                is_write,
            )?;

            let slice_base = rank * rank_stride;
            if is_write {
                let (expected, sha) =
                    build_expected_contiguous(&offsets, cell.payload_bytes, payload_seed, rank);
                match cell.memory {
                    InitiatorMemory::HostPinned => {
                        self.host_buf.as_mut_slice()[slice_base..slice_base + extent_bytes]
                            .copy_from_slice(&expected);
                    }
                    InitiatorMemory::GpuDmabuf => {
                        let dst = self.gpu_buf.slice_view(slice_base, extent_bytes)?;
                        self.ctx
                            .library
                            .copy_h2d(dst, &expected)
                            .map_err(|e| G0Error::Runtime(format!("copy_h2d write source: {e:#}")))?;
                    }
                }
                expected_shas.push(sha);
            } else {
                // Poison local landing buffer before RDMA_READ so stale bytes can never pass.
                let poison =
                    build_poisoned_contiguous(&offsets, cell.payload_bytes, payload_seed, rank);
                match cell.memory {
                    InitiatorMemory::HostPinned => {
                        self.host_buf.as_mut_slice()[slice_base..slice_base + extent_bytes]
                            .copy_from_slice(&poison);
                    }
                    InitiatorMemory::GpuDmabuf => {
                        let dst = self.gpu_buf.slice_view(slice_base, extent_bytes)?;
                        self.ctx
                            .library
                            .copy_h2d(dst, &poison)
                            .map_err(|e| G0Error::Runtime(format!("copy_h2d read poison: {e:#}")))?;
                    }
                }
                expected_shas.push(String::new());
            }

            let ops: Vec<TransferOp> = offsets
                .iter()
                .enumerate()
                .map(|(i, &remote_offset)| TransferOp {
                    local_region,
                    local_offset: (slice_base + i * cell.payload_bytes) as u64,
                    remote_offset,
                    rkey: peer.info.rkey,
                    bytes: cell.payload_bytes as u32,
                })
                .collect();
            per_rank_ops.push(ops);
            per_rank_offsets.push(offsets);

            write_frame(
                &mut peer.stream,
                &ControlRequest::PrepareTrial {
                    trial_id: trial_id.to_owned(),
                    op: cell.opcode.into(),
                    payload_bytes: cell.payload_bytes,
                    batch: cell.batch_per_rank,
                    payload_seed,
                    index_seed,
                },
            )?;
        }

        // Wait for all active Spark targets to finish preparing and capturing BEFORE counters.
        for rank in 0..active {
            match read_frame::<ControlResponse>(&mut self.peers[rank].reader)? {
                ControlResponse::Prepared { .. } => {}
                ControlResponse::Error { message } => {
                    return Err(ProtocolError::RemoteError(message).into());
                }
                other => {
                    return Err(G0Error::Runtime(format!(
                        "unexpected PrepareTrial response from rank {rank}: {other:?}"
                    )));
                }
            }
        }

        // Step 2: Capture initiator BEFORE sysfs IB/RoCE/PFC counters.
        let init_counters_before = read_optional_counters(
            &self.sysfs_root,
            &self.ctx.selection.device,
            self.ctx.selection.port,
        );

        // Step 3: Execute concurrent multi-rank RDMA trial through real RemoteArenaEngine!
        let origin = Instant::now();
        let barrier = Barrier::new(active);
        let timeout = self.timeout;
        let opcode = cell.opcode;

        let timings: Vec<Result<(u64, u64), RemoteArenaError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active);
            for (peer, ops) in self.peers[..active].iter_mut().zip(per_rank_ops.into_iter()) {
                let barrier_ref = &barrier;
                handles.push(scope.spawn(move || {
                    barrier_ref.wait();
                    let start_ns = origin.elapsed().as_nanos() as u64;
                    peer.engine.submit(opcode, ops, None)?;
                    peer.engine.release_barrier(timeout)?;
                    let end_ns = origin.elapsed().as_nanos() as u64;
                    Ok((start_ns, end_ns.max(start_ns + 1)))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(RemoteArenaError::Backend("rank worker panicked".into())))
                })
                .collect()
        });

        let mut rank_intervals = Vec::with_capacity(active);
        for (rank, res) in timings.into_iter().enumerate() {
            let (s, e) = res.map_err(|err| {
                G0Error::Runtime(format!("rank {rank} trial `{trial_id}` RDMA failed: {err}"))
            })?;
            rank_intervals.push((s, e));
        }

        // Step 4: Capture initiator AFTER sysfs counters and ask every active Spark rank to
        // capture AFTER counters + verify written bytes.
        let init_counters_after = read_optional_counters(
            &self.sysfs_root,
            &self.ctx.selection.device,
            self.ctx.selection.port,
        );
        let initiator_counter_delta = init_counters_before
            .zip(init_counters_after)
            .and_then(|(b, a)| b.delta(&a).ok());

        for rank in 0..active {
            write_frame(
                &mut self.peers[rank].stream,
                &ControlRequest::FinishTrial {
                    trial_id: trial_id.to_owned(),
                    op: cell.opcode.into(),
                    payload_bytes: cell.payload_bytes,
                    batch: cell.batch_per_rank,
                    payload_seed,
                    index_seed,
                },
            )?;
        }

        let mut rank_samples = Vec::with_capacity(active);
        for rank in 0..active {
            let (target_delta, write_verify, spark_cpu_ns, spark_wall_ns) =
                match read_frame::<ControlResponse>(&mut self.peers[rank].reader)? {
                    ControlResponse::Finished {
                        counter_delta,
                        write_verify,
                        spark_cpu_ns,
                        spark_wall_ns,
                        ..
                    } => (counter_delta, write_verify, spark_cpu_ns, spark_wall_ns),
                    ControlResponse::Error { message } => {
                        return Err(ProtocolError::RemoteError(message).into());
                    }
                    other => {
                        return Err(G0Error::Runtime(format!(
                            "unexpected FinishTrial response from rank {rank}: {other:?}"
                        )));
                    }
                };

            let byte_verify = if is_write {
                let mut report = write_verify.ok_or_else(|| {
                    G0Error::Runtime(format!("rank {rank} missing write_verify report"))
                })?;
                if report.sha256_hex != expected_shas[rank] {
                    report.passed = false;
                }
                report
            } else {
                let slice_base = rank * rank_stride;
                let actual_bytes: Vec<u8> = match cell.memory {
                    InitiatorMemory::HostPinned => {
                        self.host_buf.as_slice()[slice_base..slice_base + extent_bytes].to_vec()
                    }
                    InitiatorMemory::GpuDmabuf => {
                        let src = self.gpu_buf.slice_view(slice_base, extent_bytes)?;
                        let mut host_readback = vec![0u8; extent_bytes];
                        self.ctx
                            .library
                            .copy_d2h_quiescent(&mut host_readback, src)
                            .map_err(|e| {
                                G0Error::Runtime(format!("copy_d2h_quiescent read verify: {e:#}"))
                            })?;
                        host_readback
                    }
                };
                verify_contiguous_buffer(
                    &actual_bytes,
                    &per_rank_offsets[rank],
                    cell.payload_bytes,
                    payload_seed,
                    rank,
                )?
            };

            let (start_ns, end_ns) = rank_intervals[rank];
            let dur_ns = end_ns.saturating_sub(start_ns).max(1);
            let dur_us = dur_ns as f64 / 1_000.0;
            let dur_s = dur_ns as f64 / 1e9;
            let spark_process_cpu_pct = spark_cpu_ns.map(|cpu| 100.0 * cpu as f64 / spark_wall_ns.max(1) as f64);

            rank_samples.push(RankTrialSample {
                rank,
                hostname: self.peers[rank].info.hostname.clone(),
                start_ns,
                end_ns,
                duration_us: dur_us,
                effective_gb_s: (extent_bytes as f64) / dur_s / 1e9,
                ops_per_sec: (cell.batch_per_rank as f64) / dur_s,
                byte_verify,
                spark_cpu_ns,
                spark_wall_ns,
                spark_process_cpu_pct,
                counter_delta: target_delta,
            });
        }

        Ok(build_trial_sample(
            trial_id,
            repetition,
            payload_seed,
            index_seed,
            extent_bytes as u64,
            cell.batch_per_rank as u64,
            initiator_counter_delta,
            rank_samples,
        ))
    }

    fn verify_ro1_read_fail_closed(
        &mut self,
        payload_bytes: usize,
    ) -> Result<Ro1ReadFailClosedCheck, G0Error> {
        let Some(ro1_guard) = &self.gpu_mr_ro1 else {
            return Ok(Ro1ReadFailClosedCheck {
                attempted: false,
                rejected_fail_closed: true,
                probe_engine_drained_terminal: false,
                failure_sink_invoked: false,
                poison_buffer_intact: true,
                rejection_error: Some(
                    self.ro1_registration_error
                        .clone()
                        .unwrap_or_else(|| "RO=1 registration unavailable (fail-closed)".into()),
                ),
            });
        };

        let ro1_region = ro1_guard.region;
        let peer0 = &mut self.peers[0];

        // Ask rank 0 to open an auxiliary probe responder QP set so we never disturb the main QPs.
        write_frame(
            &mut peer0.stream,
            &ControlRequest::CreateProbeSet {
                session_id: self.session_id.clone(),
                qps: 1,
            },
        )?;
        let resp_qps = match read_frame::<ControlResponse>(&mut peer0.reader)? {
            ControlResponse::ProbeSetReady { responder_qps, .. } => responder_qps,
            ControlResponse::Error { message } => {
                return Err(ProtocolError::RemoteError(message).into());
            }
            other => {
                return Err(G0Error::Runtime(format!(
                    "unexpected CreateProbeSet response: {other:?}"
                )));
            }
        };

        // SAFETY: `self.ctx` outlives `probe_backend` within this function scope.
        let (mut probe_backend, init_qps) = unsafe {
            NativeRemoteArenaBackend::create_initiator_set(
                Arc::clone(&self.ctx.library),
                self.ctx.raw(),
                1,
                16,
                self.ctx.caps.max_msg_sz,
            )?
        };
        let depth = self
            .ctx
            .caps
            .max_qp_init_rd_atom
            .min(peer0.info.caps.max_qp_rd_atom)
            .min(16)
            .max(1);

        write_frame(
            &mut peer0.stream,
            &ControlRequest::Connect {
                session_id: self.session_id.clone(),
                set_name: "probe".into(),
                initiator_qps: init_qps.iter().copied().map(Into::into).collect(),
                negotiated_depth: depth,
            },
        )?;
        match read_frame::<ControlResponse>(&mut peer0.reader)? {
            ControlResponse::Connected { .. } => {}
            ControlResponse::Error { message } => {
                return Err(ProtocolError::RemoteError(message).into());
            }
            other => {
                return Err(G0Error::Runtime(format!(
                    "unexpected Connect(probe) response: {other:?}"
                )));
            }
        }
        probe_backend.connect_qp(0, &resp_qps[0].into(), depth)?;

        // Poison GPU destination buffer before attempting the illegal RO=1 RDMA_READ.
        let offsets = vec![0u64];
        let poison = build_poisoned_contiguous(&offsets, payload_bytes, 0xbad_f00d, 0);
        let gpu_slice = self.gpu_buf.slice_view(0, payload_bytes)?;
        self.ctx
            .library
            .copy_h2d(gpu_slice, &poison)
            .map_err(|e| G0Error::Runtime(format!("copy_h2d RO=1 negative-control poison: {e:#}")))?;

        let sink_fired = Arc::new(AtomicBool::new(false));
        let sink_flag = Arc::clone(&sink_fired);
        let diag_sink: FailureSink = Arc::new(move |_reason| {
            sink_flag.store(true, Ordering::SeqCst);
        });

        let mut probe_engine = RemoteArenaEngine::with_failure_sink(
            probe_backend,
            EngineConfig::default(),
            diag_sink,
        )?;
        let res = probe_engine.submit(
            RemoteArenaOpcode::Read,
            vec![TransferOp {
                local_region: ro1_region,
                local_offset: 0,
                remote_offset: 0,
                rkey: peer0.info.rkey,
                bytes: payload_bytes as u32,
            }],
            None,
        );

        let (post_rejected_zero, rejection_error) = match res {
            Err(err @ RemoteArenaError::PostFailed { posted: 0, .. }) => {
                (true, Some(err.to_string()))
            }
            Err(other) => (false, Some(format!("unexpected error: {other}"))),
            Ok(_) => {
                let _ = probe_engine.release_barrier(self.timeout);
                (
                    false,
                    Some("SECURITY VIOLATION: RO=1 RDMA_READ was not rejected!".into()),
                )
            }
        };
        let drain_quiescent = probe_engine.terminal_state() == Some(TerminalState::Quiescent);
        let rejected_fail_closed = post_rejected_zero && drain_quiescent;
        let rejection_error = if post_rejected_zero && !drain_quiescent {
            Some(format!(
                "{} (incomplete #408 drain: terminal_state={:?}, engine_state={:?})",
                rejection_error.unwrap_or_default(),
                probe_engine.terminal_state(),
                probe_engine.state()
            ))
        } else {
            rejection_error
        };

        let mut readback = vec![0u8; payload_bytes];
        self.ctx
            .library
            .copy_d2h_quiescent(&mut readback, gpu_slice)
            .map_err(|e| G0Error::Runtime(format!("copy_d2h_quiescent RO=1 negative control: {e:#}")))?;
        let poison_buffer_intact =
            verify_poison_intact(&readback, &offsets, payload_bytes, 0xbad_f00d, 0)?;

        Ok(Ro1ReadFailClosedCheck {
            attempted: true,
            rejected_fail_closed,
            probe_engine_drained_terminal: drain_quiescent,
            failure_sink_invoked: sink_fired.load(Ordering::SeqCst),
            poison_buffer_intact,
            rejection_error,
        })
    }

    fn shutdown(&mut self) {
        for peer in &mut self.peers {
            let _ = write_frame(
                &mut peer.stream,
                &ControlRequest::Shutdown {
                    session_id: self.session_id.clone(),
                },
            );
            let _ = read_frame::<ControlResponse>(&mut peer.reader);
        }
    }
}

/// Deterministic CPU loopback session driving the REAL [`RemoteArenaEngine`] for `--mock` mode
/// and pure-CPU unit/integration tests.
struct MockRankPeer {
    info: RankInfoReport,
    arena: Arc<Mutex<Vec<u8>>>,
    engine: RemoteArenaEngine<LoopbackRemoteArenaBackend>,
}

struct MockClusterSession {
    peers: Vec<MockRankPeer>,
    local_regions: Arc<Mutex<BTreeMap<u32, LoopbackLocalRegion>>>,
    host_rank_stride: usize,
    gpu_rank_stride: usize,
    ro1_supported: bool,
    ro1_error: Option<String>,
    mock_options: MockSimulationOptions,
    metadata: G0Metadata,
    sysfs_root: PathBuf,
    timeout: Duration,
}

impl MockClusterSession {
    fn new(cfg: &G0ClientConfig) -> Result<Self, G0Error> {
        let rank_count = cfg.mock_ranks.max(1);
        cfg.matrix.validate(rank_count)?;

        let max_engram_bytes = cfg
            .matrix
            .engram_batches
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .saturating_mul(G0_ENGRAM_ROW_BYTES);
        let max_kv_bytes = cfg
            .matrix
            .kv_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(4096)
            .saturating_mul(cfg.matrix.kv_batch);
        let host_rank_stride =
            dmabuf_aligned_export_bytes(max_engram_bytes.max(4096), REMOTE_ARENA_DMABUF_ALIGN)?;
        let gpu_rank_stride =
            dmabuf_aligned_export_bytes(max_kv_bytes.max(4096), REMOTE_ARENA_DMABUF_ALIGN)?;

        let arena_bytes = cfg
            .mock_arena_bytes
            .max(max_kv_bytes)
            .next_multiple_of(REMOTE_ARENA_THP_BYTES);
        let host_shared = Arc::new(Mutex::new(vec![0x5au8; host_rank_stride * rank_count]));
        let gpu_shared = Arc::new(Mutex::new(vec![0x5au8; gpu_rank_stride * rank_count]));

        let mut regions = BTreeMap::new();
        regions.insert(
            REGION_MOCK_HOST,
            LoopbackLocalRegion {
                bytes: Arc::clone(&host_shared),
                local_write: true,
                relaxed_read_source: false,
                inject_write_corruption: false,
            },
        );
        regions.insert(
            REGION_MOCK_GPU_RO0,
            LoopbackLocalRegion {
                bytes: Arc::clone(&gpu_shared),
                local_write: true,
                relaxed_read_source: false,
                inject_write_corruption: false,
            },
        );
        let (ro1_supported, ro1_error) = if cfg.mock_options.ro1_registration_unsupported {
            (
                false,
                Some("simulated RO=1 IBV_ACCESS_RELAXED_ORDERING unsupported on mock HCA".into()),
            )
        } else {
            regions.insert(
                REGION_MOCK_GPU_RO1,
                LoopbackLocalRegion {
                    bytes: Arc::clone(&gpu_shared),
                    local_write: false,
                    relaxed_read_source: true,
                    inject_write_corruption: cfg.mock_options.ro1_inject_write_corruption,
                },
            );
            (true, None)
        };
        let local_regions = Arc::new(Mutex::new(regions));

        let rdma_dev = cfg
            .mock_options
            .mock_rdma_device
            .clone()
            .or_else(|| cfg.rdma_device.clone())
            .unwrap_or_else(|| "mock_mlx5_0".into());
        let rdma_port = cfg
            .mock_options
            .mock_rdma_port
            .or(cfg.rdma_port)
            .unwrap_or(1);

        let reg_est = registration_overhead_bytes(
            arena_bytes as u64,
            4096,
            REMOTE_ARENA_THP_BYTES as u64,
        )
        .unwrap_or(4096);
        let caps = WireArenaCaps {
            max_qp_rd_atom: 16,
            max_qp_init_rd_atom: 16,
            max_qp_wr: 4096,
            max_cqe: 65536,
            active_mtu: 5,
            max_msg_sz: 64 * 1024 * 1024,
            max_mr_size: u64::MAX,
        };
        let default_hosts = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"];

        let mut peers = Vec::with_capacity(rank_count);
        for rank in 0..rank_count {
            let rkey = 0x55aa_0000 + rank as u32 + 1;
            let arena = Arc::new(Mutex::new(vec![0u8; arena_bytes]));
            let backend = LoopbackRemoteArenaBackend::new(
                rank,
                cfg.matrix.qps_per_rank as usize,
                cfg.matrix.window_per_qp as usize,
                Arc::clone(&local_regions),
                Arc::clone(&arena),
                rkey,
            );
            let sink: FailureSink = Arc::new(|reason| {
                tracing::warn!(%reason, "mock RemoteArenaEngine terminal sink");
            });
            let engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                sink,
            )?;
            let hostname = default_hosts
                .get(rank)
                .map(|s| format!("mock-{s}"))
                .unwrap_or_else(|| format!("mock-spark-{rank}"));
            let kib = (arena_bytes / 1024) as u64;
            let thp_stats = ThpVerificationStats {
                verified_2mib_thp: true,
                arena_bytes: arena_bytes as u64,
                rss_kib: kib,
                anon_huge_kib: kib,
                kernel_page_kib: 4,
                mmu_page_kib: 4,
                nohuge_flag: false,
                base_page_bytes: 4096,
                registration_estimate_bytes: reg_est,
                accounting: RemoteArenaAccounting::for_arena(
                    RemoteArenaOwner::Kv,
                    arena_bytes as u64,
                    reg_est,
                ),
            };
            peers.push(MockRankPeer {
                info: RankInfoReport {
                    rank,
                    hostname,
                    peer_addr: format!("mock://rank-{rank}"),
                    rdma_device: rdma_dev.clone(),
                    rdma_port,
                    gid_index: 3,
                    rkey,
                    arena_bytes: arena_bytes as u64,
                    caps,
                    thp_stats,
                },
                arena,
                engine,
            });
        }

        let ranks_meta = peers.iter().map(|p| p.info.clone()).collect();
        let metadata = G0Metadata {
            schema_version: G0_REPORT_SCHEMA_VERSION,
            mode: G0RunMode::Mock,
            git_sha: detect_git_sha(),
            session_id: default_session_id(),
            hostname: short_hostname(),
            cuda_device: cfg.cuda_device,
            gpu_pci_bus_id: None,
            gpu_landing_probe: None,
            rdma_device: rdma_dev,
            rdma_port,
            gid_index: cfg.gid_index.unwrap_or(3),
            caps,
            qps_per_rank: cfg.matrix.qps_per_rank,
            window_per_qp: cfg.matrix.window_per_qp,
            negotiated_read_depth: 16.min(cfg.matrix.window_per_qp),
            warmup_trials: cfg.matrix.warmup_trials,
            timed_trials: cfg.matrix.timed_trials,
            ranks: ranks_meta,
        };

        Ok(Self {
            peers,
            local_regions,
            host_rank_stride,
            gpu_rank_stride,
            ro1_supported,
            ro1_error,
            mock_options: cfg.mock_options.clone(),
            metadata,
            sysfs_root: cfg.sysfs_root.clone(),
            timeout: cfg.timeout,
        })
    }
}

/// RAII scope guard that temporarily enables `LoopbackLocalRegion::inject_write_corruption`
/// and deterministically restores the prior value on every exit path (normal completion, `?`,
/// or unwind).
struct TempWriteCorruptionGuard {
    local_regions: Arc<Mutex<BTreeMap<u32, LoopbackLocalRegion>>>,
    region_id: u32,
    prev_flag: bool,
    active: bool,
}

impl TempWriteCorruptionGuard {
    fn activate(
        local_regions: Arc<Mutex<BTreeMap<u32, LoopbackLocalRegion>>>,
        region_id: u32,
        enable: bool,
    ) -> Result<(Arc<Mutex<Vec<u8>>>, Self), G0Error> {
        let mut map = local_regions.lock().unwrap_or_else(|e| e.into_inner());
        let reg = map
            .get_mut(&region_id)
            .ok_or_else(|| G0Error::Runtime("missing mock local region".into()))?;
        let prev_flag = reg.inject_write_corruption;
        if enable {
            reg.inject_write_corruption = true;
        }
        let local_arc = Arc::clone(&reg.bytes);
        drop(map);
        Ok((
            local_arc,
            Self {
                local_regions,
                region_id,
                prev_flag,
                active: enable,
            },
        ))
    }
}

impl Drop for TempWriteCorruptionGuard {
    fn drop(&mut self) {
        if self.active {
            let mut map = self.local_regions.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reg) = map.get_mut(&self.region_id) {
                reg.inject_write_corruption = self.prev_flag;
            }
            self.active = false;
        }
    }
}

impl G0ClusterSession for MockClusterSession {
    fn metadata(&self) -> G0Metadata {
        self.metadata.clone()
    }

    fn rank_count(&self) -> usize {
        self.peers.len()
    }

    fn ro1_registration_status(&self) -> (bool, Option<String>) {
        (self.ro1_supported, self.ro1_error.clone())
    }

    fn run_trial(
        &mut self,
        cell: &PlannedCell,
        trial_id: &str,
        repetition: usize,
        payload_seed: u64,
        index_seed: u64,
    ) -> Result<TrialSample, G0Error> {
        let active = cell.rank_count;
        let local_region = match (cell.memory, cell.relaxed_read_source) {
            (InitiatorMemory::HostPinned, _) => REGION_MOCK_HOST,
            (InitiatorMemory::GpuDmabuf, false) => REGION_MOCK_GPU_RO0,
            (InitiatorMemory::GpuDmabuf, true) => {
                if !self.ro1_supported {
                    return Err(G0Error::Runtime("RO=1 mock region unavailable".into()));
                }
                REGION_MOCK_GPU_RO1
            }
        };
        let rank_stride = match cell.memory {
            InitiatorMemory::HostPinned => self.host_rank_stride,
            InitiatorMemory::GpuDmabuf => self.gpu_rank_stride,
        };
        let extent_bytes = cell.payload_bytes.saturating_mul(cell.batch_per_rank);
        let is_write = cell.opcode == RemoteArenaOpcode::Write;
        let is_warmup = trial_id.contains("_warmup_");
        let temp_corrupt = is_write
            && is_warmup
            && ((cell.relaxed_read_source
                && self.mock_options.ro1_inject_warmup_only_write_corruption)
                || (!cell.relaxed_read_source
                    && self.mock_options.ro0_inject_warmup_only_write_corruption));

        let (local_arc, corrupt_guard) = TempWriteCorruptionGuard::activate(
            Arc::clone(&self.local_regions),
            local_region,
            temp_corrupt,
        )?;

        let mut per_rank_offsets = Vec::with_capacity(active);
        let mut expected_shas = Vec::with_capacity(active);
        let mut per_rank_ops = Vec::with_capacity(active);
        let mut target_before = Vec::with_capacity(active);

        for rank in 0..active {
            let peer = &mut self.peers[rank];
            peer.engine
                .set_max_inflight_write_bytes(cell.max_inflight_write_bytes)?;
            let offsets = generate_offsets(
                peer.info.arena_bytes,
                cell.payload_bytes,
                cell.batch_per_rank,
                rank,
                index_seed,
                is_write,
            )?;

            // Prepare Spark mock arena slices.
            {
                let mut arena_guard = peer.arena.lock().unwrap_or_else(|e| e.into_inner());
                prepare_arena_slices(
                    &mut arena_guard,
                    &offsets,
                    cell.payload_bytes,
                    payload_seed,
                    rank,
                    is_write,
                )?;
            }

            // Prepare initiator local slice.
            let slice_base = rank * rank_stride;
            {
                let mut local_guard = local_arc.lock().unwrap_or_else(|e| e.into_inner());
                if is_write {
                    let (expected, sha) = build_expected_contiguous(
                        &offsets,
                        cell.payload_bytes,
                        payload_seed,
                        rank,
                    );
                    local_guard[slice_base..slice_base + extent_bytes].copy_from_slice(&expected);
                    expected_shas.push(sha);
                } else {
                    let poison = build_poisoned_contiguous(
                        &offsets,
                        cell.payload_bytes,
                        payload_seed,
                        rank,
                    );
                    local_guard[slice_base..slice_base + extent_bytes].copy_from_slice(&poison);
                    expected_shas.push(String::new());
                }
            }

            let ops: Vec<TransferOp> = offsets
                .iter()
                .enumerate()
                .map(|(i, &remote_offset)| TransferOp {
                    local_region,
                    local_offset: (slice_base + i * cell.payload_bytes) as u64,
                    remote_offset,
                    rkey: peer.info.rkey,
                    bytes: cell.payload_bytes as u32,
                })
                .collect();
            per_rank_ops.push(ops);
            per_rank_offsets.push(offsets);
            target_before.push(read_optional_counters(
                &self.sysfs_root,
                &peer.info.rdma_device,
                peer.info.rdma_port,
            ));
        }

        let init_before = read_optional_counters(
            &self.sysfs_root,
            &self.metadata.rdma_device,
            self.metadata.rdma_port,
        );

        let origin = Instant::now();
        let barrier = Barrier::new(active);
        let timeout = self.timeout;
        let opcode = cell.opcode;

        let timings: Vec<Result<(u64, u64), RemoteArenaError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active);
            for (peer, ops) in self.peers[..active].iter_mut().zip(per_rank_ops.into_iter()) {
                let barrier_ref = &barrier;
                handles.push(scope.spawn(move || {
                    barrier_ref.wait();
                    let start_ns = origin.elapsed().as_nanos() as u64;
                    peer.engine.submit(opcode, ops, None)?;
                    peer.engine.release_barrier(timeout)?;
                    let end_ns = origin.elapsed().as_nanos() as u64;
                    Ok((start_ns, end_ns.max(start_ns + 1)))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(RemoteArenaError::Backend("mock worker panicked".into())))
                })
                .collect()
        });
        drop(corrupt_guard);

        let init_after = read_optional_counters(
            &self.sysfs_root,
            &self.metadata.rdma_device,
            self.metadata.rdma_port,
        );
        let initiator_counter_delta = init_before
            .zip(init_after)
            .and_then(|(b, a)| b.delta(&a).ok());

        let mut rank_samples = Vec::with_capacity(active);
        for (rank, res) in timings.into_iter().enumerate() {
            let (start_ns, end_ns) = res?;
            let peer = &self.peers[rank];
            let target_after = read_optional_counters(
                &self.sysfs_root,
                &peer.info.rdma_device,
                peer.info.rdma_port,
            );
            let target_delta = target_before[rank]
                .clone()
                .zip(target_after)
                .and_then(|(b, a)| b.delta(&a).ok());

            let byte_verify = if is_write {
                let arena_guard = peer.arena.lock().unwrap_or_else(|e| e.into_inner());
                let mut report = verify_arena_slices(
                    &arena_guard,
                    &per_rank_offsets[rank],
                    cell.payload_bytes,
                    payload_seed,
                    rank,
                )?;
                if report.sha256_hex != expected_shas[rank] {
                    report.passed = false;
                }
                report
            } else {
                let slice_base = rank * rank_stride;
                let local_guard = local_arc.lock().unwrap_or_else(|e| e.into_inner());
                verify_contiguous_buffer(
                    &local_guard[slice_base..slice_base + extent_bytes],
                    &per_rank_offsets[rank],
                    cell.payload_bytes,
                    payload_seed,
                    rank,
                )?
            };

            let dur_ns = end_ns.saturating_sub(start_ns).max(1);
            let dur_us = dur_ns as f64 / 1_000.0;
            let dur_s = dur_ns as f64 / 1e9;
            rank_samples.push(RankTrialSample {
                rank,
                hostname: peer.info.hostname.clone(),
                start_ns,
                end_ns,
                duration_us: dur_us,
                effective_gb_s: (extent_bytes as f64) / dur_s / 1e9,
                ops_per_sec: (cell.batch_per_rank as f64) / dur_s,
                byte_verify,
                spark_cpu_ns: Some(0),
                spark_wall_ns: dur_ns,
                spark_process_cpu_pct: Some(0.0),
                counter_delta: target_delta,
            });
        }

        Ok(build_trial_sample(
            trial_id,
            repetition,
            payload_seed,
            index_seed,
            extent_bytes as u64,
            cell.batch_per_rank as u64,
            initiator_counter_delta,
            rank_samples,
        ))
    }

    fn verify_ro1_read_fail_closed(
        &mut self,
        payload_bytes: usize,
    ) -> Result<Ro1ReadFailClosedCheck, G0Error> {
        if !self.ro1_supported {
            return Ok(Ro1ReadFailClosedCheck {
                attempted: false,
                rejected_fail_closed: true,
                probe_engine_drained_terminal: false,
                failure_sink_invoked: false,
                poison_buffer_intact: true,
                rejection_error: self.ro1_error.clone(),
            });
        }

        let offsets = vec![0u64];
        let poison = build_poisoned_contiguous(&offsets, payload_bytes, 0xbad_f00d, 0);
        let gpu_arc = {
            let map = self.local_regions.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&map[&REGION_MOCK_GPU_RO1].bytes)
        };
        {
            let mut guard = gpu_arc.lock().unwrap_or_else(|e| e.into_inner());
            guard[..payload_bytes].copy_from_slice(&poison);
        }

        let peer0 = &self.peers[0];
        let mut probe_backend = LoopbackRemoteArenaBackend::new(
            100,
            1,
            16,
            Arc::clone(&self.local_regions),
            Arc::clone(&peer0.arena),
            peer0.info.rkey,
        );
        let probe_cfg = if self.mock_options.ro1_probe_drop_marker_flush {
            probe_backend.set_drop_marker_flush(true);
            EngineConfig {
                drain_timeout: Duration::from_millis(10),
                max_inflight_write_bytes: None,
            }
        } else {
            EngineConfig::default()
        };
        let sink_fired = Arc::new(AtomicBool::new(false));
        let sink_flag = Arc::clone(&sink_fired);
        let diag_sink: FailureSink = Arc::new(move |_| {
            sink_flag.store(true, Ordering::SeqCst);
        });
        let mut probe_engine = RemoteArenaEngine::with_failure_sink(
            probe_backend,
            probe_cfg,
            diag_sink,
        )?;

        let res = probe_engine.submit(
            RemoteArenaOpcode::Read,
            vec![TransferOp {
                local_region: REGION_MOCK_GPU_RO1,
                local_offset: 0,
                remote_offset: 0,
                rkey: peer0.info.rkey,
                bytes: payload_bytes as u32,
            }],
            None,
        );
        let (post_rejected_zero, rejection_error) = match res {
            Err(err @ RemoteArenaError::PostFailed { posted: 0, .. }) => {
                (true, Some(err.to_string()))
            }
            Err(other) => (false, Some(format!("unexpected error: {other}"))),
            Ok(_) => (
                false,
                Some("SECURITY VIOLATION: mock RO=1 RDMA_READ was not rejected".into()),
            ),
        };
        let drain_quiescent = probe_engine.terminal_state() == Some(TerminalState::Quiescent);
        let rejected_fail_closed = post_rejected_zero && drain_quiescent;
        let rejection_error = if post_rejected_zero && !drain_quiescent {
            Some(format!(
                "{} (incomplete #408 drain: terminal_state={:?}, engine_state={:?})",
                rejection_error.unwrap_or_default(),
                probe_engine.terminal_state(),
                probe_engine.state()
            ))
        } else {
            rejection_error
        };

        let guard = gpu_arc.lock().unwrap_or_else(|e| e.into_inner());
        let poison_buffer_intact =
            verify_poison_intact(&guard[..payload_bytes], &offsets, payload_bytes, 0xbad_f00d, 0)?;

        Ok(Ro1ReadFailClosedCheck {
            attempted: true,
            rejected_fail_closed,
            probe_engine_drained_terminal: drain_quiescent,
            failure_sink_invoked: sink_fired.load(Ordering::SeqCst),
            poison_buffer_intact,
            rejection_error,
        })
    }

    fn shutdown(&mut self) {}
}

#[allow(clippy::too_many_arguments)]
fn build_trial_sample(
    trial_id: &str,
    repetition: usize,
    payload_seed: u64,
    index_seed: u64,
    per_rank_bytes: u64,
    per_rank_ops: u64,
    initiator_counter_delta: Option<PortCounterDelta>,
    ranks: Vec<RankTrialSample>,
) -> TrialSample {
    let active_ranks = ranks.len();
    let min_start = ranks.iter().map(|r| r.start_ns).min().unwrap_or(0);
    let max_start = ranks.iter().map(|r| r.start_ns).max().unwrap_or(0);
    let min_end = ranks.iter().map(|r| r.end_ns).min().unwrap_or(0);
    let max_end = ranks.iter().map(|r| r.end_ns).max().unwrap_or(1);

    let span_ns = max_end.saturating_sub(min_start).max(1);
    let skew_ns = max_start.saturating_sub(min_start);
    let overlap_ns = min_end.saturating_sub(max_start);
    let all_ranks_overlap = active_ranks <= 1 || overlap_ns > 0;

    let total_bytes = per_rank_bytes.saturating_mul(active_ranks as u64);
    let total_ops = per_rank_ops.saturating_mul(active_ranks as u64);
    let span_s = span_ns as f64 / 1e9;
    let effective_gb_s = (total_bytes as f64) / span_s / 1e9;
    let ops_per_sec = (total_ops as f64) / span_s;
    let mops_per_sec = ops_per_sec / 1e6;
    let all_bytes_verified = !ranks.is_empty() && ranks.iter().all(|r| r.byte_verify.passed);

    TrialSample {
        trial_id: trial_id.to_owned(),
        repetition,
        payload_seed,
        index_seed,
        active_ranks,
        total_bytes,
        total_ops,
        fleet_span_us: span_ns as f64 / 1_000.0,
        start_skew_us: skew_ns as f64 / 1_000.0,
        overlap_us: overlap_ns as f64 / 1_000.0,
        all_ranks_overlap,
        effective_gb_s,
        ops_per_sec,
        mops_per_sec,
        all_bytes_verified,
        initiator_counter_delta,
        ranks,
    }
}

fn measured_config(meta: &G0Metadata, cell: &PlannedCell) -> MeasuredEngineConfig {
    MeasuredEngineConfig {
        qps_per_rank: meta.qps_per_rank,
        window_per_qp: meta.window_per_qp,
        max_chain: REMOTE_ARENA_MAX_CHAIN,
        negotiated_read_depth: meta.negotiated_read_depth,
        drain_timeout_ms: REMOTE_ARENA_DRAIN_BOUND_MS,
        max_inflight_write_bytes: cell.max_inflight_write_bytes,
        relaxed_read_source: cell.relaxed_read_source,
    }
}

fn run_single_cell(
    session: &mut dyn G0ClusterSession,
    meta: &G0Metadata,
    cell: &PlannedCell,
    seed_base: u64,
) -> Result<CellReport, G0Error> {
    // Warmup trials excluded from stats, still byte-verified to catch setup regressions early.
    for w in 0..meta.warmup_trials {
        let trial_id = format!("{}_warmup_{w}", cell.cell_id);
        let sample = session.run_trial(
            cell,
            &trial_id,
            w,
            seed_base + w as u64,
            seed_base + 10_000 + w as u64,
        )?;
        if !sample.all_bytes_verified {
            return Err(G0Error::Runtime(format!(
                "warmup trial `{trial_id}` failed byte integrity verification"
            )));
        }
    }

    let mut samples = Vec::with_capacity(meta.timed_trials);
    for rep in 0..meta.timed_trials {
        let trial_id = format!("{}_rep_{rep}", cell.cell_id);
        let sample = session.run_trial(
            cell,
            &trial_id,
            rep,
            seed_base + 1_000 + rep as u64,
            seed_base + 20_000 + rep as u64,
        )?;
        samples.push(sample);
    }

    let summary = summarize_cell(meta.warmup_trials, &samples);
    let (bar_description, bar_passed) = evaluate_cell_bar(cell, &summary);
    Ok(CellReport {
        cell_id: cell.cell_id.clone(),
        suite: format!("{:?}", cell.suite),
        op: match cell.opcode {
            RemoteArenaOpcode::Read => "read".into(),
            RemoteArenaOpcode::Write => "write".into(),
        },
        memory_kind: cell.memory.label().into(),
        payload_bytes: cell.payload_bytes,
        batch_per_rank: cell.batch_per_rank,
        rank_count: cell.rank_count,
        engine_config: measured_config(meta, cell),
        bar_description,
        bar_passed,
        summary,
        samples,
    })
}

fn evaluate_cell_bar(
    cell: &PlannedCell,
    summary: &crate::remote_arena::g0::report::CellSummary,
) -> (Option<String>, Option<bool>) {
    if cell.suite != G0Suite::Decisive {
        return (None, None);
    }
    if cell.memory == InitiatorMemory::HostPinned && cell.payload_bytes == G0_ENGRAM_ROW_BYTES {
        if let Some(bar_us) = engram_latency_bar_us(cell.batch_per_rank) {
            let measured = if cell.batch_per_rank == 4 {
                summary.max_rank_p50_us
            } else {
                summary.fleet_latency_us.p50_us
            };
            let desc = if cell.batch_per_rank == 4 {
                format!("<= {bar_us:.0} us per-rank p50")
            } else {
                format!("<= {bar_us:.0} us fleet p50")
            };
            return (Some(desc), Some(summary.all_bytes_verified && measured <= bar_us));
        }
    } else if cell.memory == InitiatorMemory::GpuDmabuf {
        let desc = format!(">= {G0_KV_THROUGHPUT_BAR_GB_S:.0} GB/s");
        return (
            Some(desc),
            Some(summary.all_bytes_verified && summary.median_gb_s >= G0_KV_THROUGHPUT_BAR_GB_S),
        );
    }
    (None, None)
}

fn execute_suite1(
    session: &mut dyn G0ClusterSession,
    cfg: &G0MatrixConfig,
    meta: &G0Metadata,
) -> Result<Suite1DecisiveReport, G0Error> {
    let (engram_plan, kv_plan) = plan_suite1_cells(cfg, session.rank_count());
    let mut engram_cells = Vec::with_capacity(engram_plan.len());
    for (i, cell) in engram_plan.iter().enumerate() {
        engram_cells.push(run_single_cell(
            session,
            meta,
            cell,
            100_000 + (i as u64) * 1_000,
        )?);
    }
    let mut kv_cells = Vec::with_capacity(kv_plan.len());
    for (i, cell) in kv_plan.iter().enumerate() {
        kv_cells.push(run_single_cell(
            session,
            meta,
            cell,
            200_000 + (i as u64) * 1_000,
        )?);
    }
    Ok(Suite1DecisiveReport {
        engram_cells,
        kv_cells,
    })
}

fn execute_suite2(
    session: &mut dyn G0ClusterSession,
    cfg: &G0MatrixConfig,
    meta: &G0Metadata,
) -> Result<Suite2WriteCongestionReport, G0Error> {
    let plan = plan_suite2_cells(cfg, session.rank_count())?;
    let mut cells = Vec::with_capacity(plan.len());
    for (i, cell) in plan.iter().enumerate() {
        cells.push(run_single_cell(
            session,
            meta,
            cell,
            300_000 + (i as u64) * 1_000,
        )?);
    }
    Ok(Suite2WriteCongestionReport { cells })
}

fn execute_suite3(
    session: &mut dyn G0ClusterSession,
    cfg: &G0MatrixConfig,
    meta: &G0Metadata,
) -> Result<Suite3WriteInflightAbReport, G0Error> {
    let rank_counts = cfg.resolved_rank_counts(session.rank_count())?;
    let mut comparisons = Vec::new();

    for (geom_idx, (&ranks, &size)) in rank_counts
        .iter()
        .flat_map(|r| cfg.kv_sizes.iter().map(move |s| (r, s)))
        .enumerate()
    {
        let arm_specs: Vec<(String, PlannedCell)> = cfg
            .write_inflight_limits
            .iter()
            .map(|&limit| {
                let label = write_limit_label(limit);
                let cell = PlannedCell {
                    cell_id: format!("s3_write_ab_{ranks}r_{size}b_{label}"),
                    suite: G0Suite::WriteInflightAb,
                    opcode: RemoteArenaOpcode::Write,
                    memory: InitiatorMemory::GpuDmabuf,
                    payload_bytes: size,
                    batch_per_rank: cfg.kv_batch,
                    rank_count: ranks,
                    max_inflight_write_bytes: limit,
                    relaxed_read_source: false,
                };
                (label, cell)
            })
            .collect();

        let seed_base = 400_000 + (geom_idx as u64) * 50_000;

        // Warmup each arm (excluded from stats).
        for (arm_idx, (_, cell)) in arm_specs.iter().enumerate() {
            for w in 0..meta.warmup_trials {
                let tid = format!("{}_warmup_{w}", cell.cell_id);
                let sample = session.run_trial(
                    cell,
                    &tid,
                    w,
                    seed_base + (arm_idx as u64) * 100 + w as u64,
                    seed_base + 5_000 + w as u64,
                )?;
                if !sample.all_bytes_verified {
                    return Err(G0Error::Runtime(format!(
                        "Suite 3 warmup `{tid}` failed byte verification"
                    )));
                }
            }
        }

        // Interleaved repetitions: identical (payload_seed, index_seed) per repetition across arms,
        // with balanced cyclic order rotation.
        let mut arm_samples: Vec<Vec<TrialSample>> =
            (0..arm_specs.len()).map(|_| Vec::with_capacity(meta.timed_trials)).collect();
        for rep in 0..meta.timed_trials {
            let p_seed = seed_base + 10_000 + rep as u64;
            let i_seed = seed_base + 20_000 + rep as u64;
            for arm_idx in interleaved_arm_order(arm_specs.len(), rep) {
                let (_, cell) = &arm_specs[arm_idx];
                let tid = format!("{}_rep_{rep}", cell.cell_id);
                let sample = session.run_trial(cell, &tid, rep, p_seed, i_seed)?;
                arm_samples[arm_idx].push(sample);
            }
        }

        let mut arms_map = BTreeMap::new();
        for ((label, cell), samples) in arm_specs.iter().zip(arm_samples.into_iter()) {
            let summary = summarize_cell(meta.warmup_trials, &samples);
            arms_map.insert(
                label.clone(),
                CellReport {
                    cell_id: cell.cell_id.clone(),
                    suite: format!("{:?}", cell.suite),
                    op: "write".into(),
                    memory_kind: cell.memory.label().into(),
                    payload_bytes: size,
                    batch_per_rank: cfg.kv_batch,
                    rank_count: ranks,
                    engine_config: measured_config(meta, cell),
                    bar_description: None,
                    bar_passed: None,
                    summary,
                    samples,
                },
            );
        }

        let mut paired_ratios = Vec::new();
        if let (Some(a1), Some(unb)) = (arms_map.get("1_mib"), arms_map.get("unbounded")) {
            paired_ratios.push(compute_paired_ratio("1_mib", a1, "unbounded", unb));
        }
        if let (Some(a2), Some(unb)) = (arms_map.get("2_mib"), arms_map.get("unbounded")) {
            paired_ratios.push(compute_paired_ratio("2_mib", a2, "unbounded", unb));
        }
        if let (Some(a2), Some(a1)) = (arms_map.get("2_mib"), arms_map.get("1_mib")) {
            paired_ratios.push(compute_paired_ratio("2_mib", a2, "1_mib", a1));
        }
        // Fallback pairwise ratios if custom non-standard limits were configured.
        if paired_ratios.is_empty() && arm_specs.len() >= 2 {
            let base_label = &arm_specs.last().unwrap().0;
            if let Some(base_cell) = arms_map.get(base_label) {
                for (label, _) in &arm_specs[..arm_specs.len() - 1] {
                    if let Some(num_cell) = arms_map.get(label) {
                        paired_ratios.push(compute_paired_ratio(
                            label, num_cell, base_label, base_cell,
                        ));
                    }
                }
            }
        }

        comparisons.push(WriteInflightCellAb {
            rank_count: ranks,
            payload_bytes: size,
            batch_per_rank: cfg.kv_batch,
            arms: arms_map,
            paired_ratios,
        });
    }

    let (recommended_limit, recommended_arm_label, recommendation_rationale) =
        recommend_write_inflight_limit(&comparisons);

    Ok(Suite3WriteInflightAbReport {
        comparisons,
        recommended_max_inflight_write_bytes: recommended_limit,
        recommended_arm_label,
        recommendation_rationale,
    })
}

fn execute_suite4(
    session: &mut dyn G0ClusterSession,
    cfg: &G0MatrixConfig,
    meta: &G0Metadata,
) -> Result<Suite4GpuRoAbReport, G0Error> {
    let ranks = session.rank_count();
    let (ro1_supported, ro1_reg_error) = session.ro1_registration_status();
    let mut write_comparisons = Vec::new();
    let mut kv_read_ro0_cells = Vec::new();
    let mut ro1_write_data_integrity_passed = ro1_supported;

    for (idx, &size) in cfg.kv_sizes.iter().enumerate() {
        let seed_base = 600_000 + (idx as u64) * 50_000;
        let ro0_cell = PlannedCell {
            cell_id: format!("s4_gpu{}_kv_write_{size}b_ro0", meta.cuda_device),
            suite: G0Suite::GpuRoAb,
            opcode: RemoteArenaOpcode::Write,
            memory: InitiatorMemory::GpuDmabuf,
            payload_bytes: size,
            batch_per_rank: cfg.kv_batch,
            rank_count: ranks,
            max_inflight_write_bytes: None,
            relaxed_read_source: false,
        };
        let ro1_cell = PlannedCell {
            cell_id: format!("s4_gpu{}_kv_write_{size}b_ro1", meta.cuda_device),
            suite: G0Suite::GpuRoAb,
            opcode: RemoteArenaOpcode::Write,
            memory: InitiatorMemory::GpuDmabuf,
            payload_bytes: size,
            batch_per_rank: cfg.kv_batch,
            rank_count: ranks,
            max_inflight_write_bytes: None,
            relaxed_read_source: true,
        };

        let (ro0_report, ro1_report, ratio) = if ro1_supported {
            // Warmup both arms: exclude warmup timings from latency/throughput stats,
            // but propagate ANY warmup byte mismatch into the integrity verdicts so
            // warmup-only corruption can never produce a safe-for-write verdict.
            let mut ro0_warmup_verified = true;
            let mut ro0_warmup_mismatched_bytes = 0u64;
            let mut ro1_warmup_verified = true;
            let mut ro1_warmup_mismatched_bytes = 0u64;
            for w in 0..meta.warmup_trials {
                let ro0_w = session.run_trial(
                    &ro0_cell,
                    &format!("{}_warmup_{w}", ro0_cell.cell_id),
                    w,
                    seed_base + w as u64,
                    seed_base + 1_000 + w as u64,
                )?;
                if !ro0_w.all_bytes_verified {
                    ro0_warmup_verified = false;
                }
                ro0_warmup_mismatched_bytes = ro0_warmup_mismatched_bytes.saturating_add(
                    ro0_w
                        .ranks
                        .iter()
                        .map(|r| r.byte_verify.mismatched_bytes)
                        .sum(),
                );
                let ro1_w = session.run_trial(
                    &ro1_cell,
                    &format!("{}_warmup_{w}", ro1_cell.cell_id),
                    w,
                    seed_base + 100 + w as u64,
                    seed_base + 1_000 + w as u64,
                )?;
                if !ro1_w.all_bytes_verified {
                    ro1_warmup_verified = false;
                }
                ro1_warmup_mismatched_bytes = ro1_warmup_mismatched_bytes.saturating_add(
                    ro1_w
                        .ranks
                        .iter()
                        .map(|r| r.byte_verify.mismatched_bytes)
                        .sum(),
                );
            }

            let mut ro0_samples = Vec::with_capacity(meta.timed_trials);
            let mut ro1_samples = Vec::with_capacity(meta.timed_trials);
            for rep in 0..meta.timed_trials {
                let p_seed = seed_base + 10_000 + rep as u64;
                let i_seed = seed_base + 20_000 + rep as u64;
                for arm_idx in interleaved_arm_order(2, rep) {
                    if arm_idx == 0 {
                        let s = session.run_trial(
                            &ro0_cell,
                            &format!("{}_rep_{rep}", ro0_cell.cell_id),
                            rep,
                            p_seed,
                            i_seed,
                        )?;
                        ro0_samples.push(s);
                    } else {
                        let s = session.run_trial(
                            &ro1_cell,
                            &format!("{}_rep_{rep}", ro1_cell.cell_id),
                            rep,
                            p_seed,
                            i_seed,
                        )?;
                        ro1_samples.push(s);
                    }
                }
            }

            let mut ro0_summary = summarize_cell(meta.warmup_trials, &ro0_samples);
            if !ro0_warmup_verified {
                ro0_summary.all_bytes_verified = false;
                ro0_summary.total_mismatched_bytes = ro0_summary
                    .total_mismatched_bytes
                    .saturating_add(ro0_warmup_mismatched_bytes);
            }
            let mut ro1_summary = summarize_cell(meta.warmup_trials, &ro1_samples);
            if !ro1_warmup_verified {
                ro1_summary.all_bytes_verified = false;
                ro1_summary.total_mismatched_bytes = ro1_summary
                    .total_mismatched_bytes
                    .saturating_add(ro1_warmup_mismatched_bytes);
            }
            if !ro1_summary.all_bytes_verified {
                ro1_write_data_integrity_passed = false;
            }
            let ro0_rep = CellReport {
                cell_id: ro0_cell.cell_id.clone(),
                suite: format!("{:?}", ro0_cell.suite),
                op: "write".into(),
                memory_kind: ro0_cell.memory.label().into(),
                payload_bytes: size,
                batch_per_rank: cfg.kv_batch,
                rank_count: ranks,
                engine_config: measured_config(meta, &ro0_cell),
                bar_description: None,
                bar_passed: None,
                summary: ro0_summary,
                samples: ro0_samples,
            };
            let ro1_rep = CellReport {
                cell_id: ro1_cell.cell_id.clone(),
                suite: format!("{:?}", ro1_cell.suite),
                op: "write".into(),
                memory_kind: ro1_cell.memory.label().into(),
                payload_bytes: size,
                batch_per_rank: cfg.kv_batch,
                rank_count: ranks,
                engine_config: measured_config(meta, &ro1_cell),
                bar_description: None,
                bar_passed: None,
                summary: ro1_summary,
                samples: ro1_samples,
            };
            let ratio = compute_paired_ratio("ro1", &ro1_rep, "ro0", &ro0_rep);
            (ro0_rep, Some(ro1_rep), Some(ratio))
        } else {
            let ro0_rep = run_single_cell(session, meta, &ro0_cell, seed_base)?;
            (ro0_rep, None, None)
        };

        write_comparisons.push(GpuRoWriteComparison {
            payload_bytes: size,
            batch_per_rank: cfg.kv_batch,
            rank_count: ranks,
            ro0: ro0_report,
            ro1: ro1_report,
            ro1_over_ro0: ratio,
        });

        // KV READ over strict RO=0 dmabuf MR (RO=1 RDMA_READ is tested fail-closed below).
        let read_cell = PlannedCell {
            cell_id: format!("s4_gpu{}_kv_read_{size}b_ro0", meta.cuda_device),
            suite: G0Suite::GpuRoAb,
            opcode: RemoteArenaOpcode::Read,
            memory: InitiatorMemory::GpuDmabuf,
            payload_bytes: size,
            batch_per_rank: cfg.kv_batch,
            rank_count: ranks,
            max_inflight_write_bytes: None,
            relaxed_read_source: false,
        };
        kv_read_ro0_cells.push(run_single_cell(session, meta, &read_cell, seed_base + 30_000)?);
    }

    // Explicit fail-closed verification: RDMA_READ into an RO=1 MR MUST be rejected!
    let probe_bytes = cfg.kv_sizes.first().copied().unwrap_or(41_984);
    let ro1_read_fail_closed = session.verify_ro1_read_fail_closed(probe_bytes)?;

    let ro0_all_ok = write_comparisons
        .iter()
        .all(|c| c.ro0.summary.all_bytes_verified)
        && kv_read_ro0_cells
            .iter()
            .all(|c| c.summary.all_bytes_verified);
    let ro1_probe_clean = ro1_read_fail_closed.rejected_fail_closed
        && ro1_read_fail_closed.poison_buffer_intact
        && (!ro1_read_fail_closed.attempted
            || (ro1_read_fail_closed.probe_engine_drained_terminal
                && ro1_read_fail_closed.failure_sink_invoked));
    let ro1_safe_for_write_source =
        ro1_supported && ro1_write_data_integrity_passed && ro1_probe_clean;

    let verdict_summary = if !ro1_supported {
        format!(
            "RO=1 registration unsupported on gpu{} (fail-closed cleanly to RO=0; RO=0 integrity={ro0_all_ok})",
            meta.cuda_device
        )
    } else if !ro1_write_data_integrity_passed {
        format!(
            "FAIL-CLOSED: RO=1 KV WRITE detected byte corruption on gpu{}; keep RO=0 strictly",
            meta.cuda_device
        )
    } else if !ro1_probe_clean {
        "FAIL-CLOSED VIOLATION: RO=1 RDMA_READ was not cleanly rejected/drained quiescent or touched poisoned GPU memory".into()
    } else {
        format!(
            "RO=1 KV WRITE passed 100% byte verification on gpu{} and RO=1 RDMA_READ failed closed cleanly (quiescent drain, poison intact)",
            meta.cuda_device
        )
    };

    Ok(Suite4GpuRoAbReport {
        cuda_device: meta.cuda_device,
        ro1_registration_supported: ro1_supported,
        ro1_registration_error: ro1_reg_error,
        write_comparisons,
        kv_read_ro0_cells,
        ro1_read_fail_closed,
        ro1_write_data_integrity_passed,
        ro1_safe_for_write_source,
        verdict_summary,
    })
}

fn run_suites_on_session(
    session: &mut dyn G0ClusterSession,
    cfg: &G0MatrixConfig,
) -> Result<G0Results, G0Error> {
    let meta = session.metadata();
    let suite1 = if cfg.suites.contains(&G0Suite::Decisive) {
        Some(execute_suite1(session, cfg, &meta)?)
    } else {
        None
    };
    let suite2 = if cfg.suites.contains(&G0Suite::WriteCongestion) {
        Some(execute_suite2(session, cfg, &meta)?)
    } else {
        None
    };
    let suite3 = if cfg.suites.contains(&G0Suite::WriteInflightAb) {
        Some(execute_suite3(session, cfg, &meta)?)
    } else {
        None
    };
    let suite4 = if cfg.suites.contains(&G0Suite::GpuRoAb) {
        Some(execute_suite4(session, cfg, &meta)?)
    } else {
        None
    };

    let all_thp_verified = meta
        .ranks
        .iter()
        .all(|r| r.thp_stats.verified_2mib_thp);

    let mut all_bytes_verified = true;
    let mut notes = Vec::new();
    if let Some(s1) = &suite1 {
        for c in s1.engram_cells.iter().chain(s1.kv_cells.iter()) {
            if !c.summary.all_bytes_verified {
                all_bytes_verified = false;
                notes.push(format!("Suite 1 byte verification failed on {}", c.cell_id));
            }
        }
    }
    if let Some(s2) = &suite2 {
        for c in &s2.cells {
            if !c.summary.all_bytes_verified {
                all_bytes_verified = false;
                notes.push(format!("Suite 2 byte verification failed on {}", c.cell_id));
            }
        }
    }
    if let Some(s3) = &suite3 {
        for cmp in &s3.comparisons {
            for c in cmp.arms.values() {
                if !c.summary.all_bytes_verified {
                    all_bytes_verified = false;
                    notes.push(format!("Suite 3 byte verification failed on {}", c.cell_id));
                }
            }
        }
    }
    let mut ro1_fail_closed_verified = true;
    if let Some(s4) = &suite4 {
        for cmp in &s4.write_comparisons {
            if !cmp.ro0.summary.all_bytes_verified {
                all_bytes_verified = false;
                notes.push(format!("Suite 4 RO=0 byte verification failed on {}", cmp.ro0.cell_id));
            }
            if let Some(r1) = &cmp.ro1 {
                if !r1.summary.all_bytes_verified {
                    all_bytes_verified = false;
                    notes.push(format!(
                        "Suite 4 RO=1 WRITE byte corruption detected on {} (fail-closed)",
                        r1.cell_id
                    ));
                }
            }
        }
        for rd in &s4.kv_read_ro0_cells {
            if !rd.summary.all_bytes_verified {
                all_bytes_verified = false;
                notes.push(format!("Suite 4 KV READ byte verification failed on {}", rd.cell_id));
            }
        }
        let ro1_probe_clean = s4.ro1_read_fail_closed.rejected_fail_closed
            && s4.ro1_read_fail_closed.poison_buffer_intact
            && (!s4.ro1_read_fail_closed.attempted
                || (s4.ro1_read_fail_closed.probe_engine_drained_terminal
                    && s4.ro1_read_fail_closed.failure_sink_invoked));
        if !ro1_probe_clean {
            ro1_fail_closed_verified = false;
            notes.push(
                "Suite 4 RO=1 RDMA_READ fail-closed check failed (rejection, quiescent #408 drain, or poison integrity)".into(),
            );
        }
    }
    if !all_thp_verified {
        notes.push("One or more Spark ranks failed strict 2 MiB THP smaps certification".into());
    }

    let overall_verdict = G0OverallVerdict {
        all_bytes_verified,
        all_thp_verified,
        ro1_fail_closed_verified,
        passed: all_bytes_verified && all_thp_verified && ro1_fail_closed_verified,
        notes,
    };

    Ok(G0Results {
        metadata: meta,
        suite1_decisive: suite1,
        suite2_write_congestion: suite2,
        suite3_write_inflight_ab: suite3,
        suite4_gpu_ro_ab: suite4,
        overall_verdict,
    })
}

/// Runs the G0 client harness (either production RDMA mode or `--mock` CPU loopback mode),
/// writes `<output_dir>/results.json` and `<output_dir>/REPORT.md`, and returns [`G0Results`].
pub fn run_g0_client(cfg: &G0ClientConfig) -> Result<G0Results, G0Error> {
    let results = if cfg.mock {
        let mut session = MockClusterSession::new(cfg)?;
        let res = run_suites_on_session(&mut session, &cfg.matrix);
        session.shutdown();
        res?
    } else {
        let mut session = RdmaClusterSession::connect(cfg)?;
        let res = run_suites_on_session(&mut session, &cfg.matrix);
        session.shutdown();
        res?
    };

    write_reports(&cfg.output_dir, &results)?;
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_sysfs_fixture(root: &Path, dev: &str) {
        let port = root.join(format!("class/infiniband/{dev}/ports/1"));
        fs::create_dir_all(port.join("counters")).unwrap();
        fs::create_dir_all(port.join("hw_counters")).unwrap();
        fs::create_dir_all(port.join("gid_attrs/ndevs")).unwrap();
        fs::write(port.join("state"), "4: ACTIVE\n").unwrap();
        fs::write(port.join("rate"), "400 Gb/sec (4X NDR)\n").unwrap();
        fs::write(port.join("counters/port_xmit_data"), "100\n").unwrap();
        fs::write(port.join("counters/port_rcv_data"), "100\n").unwrap();
        fs::write(port.join("counters/port_xmit_wait"), "0\n").unwrap();
        fs::write(port.join("hw_counters/np_ecn_marked_roce_packets"), "0\n").unwrap();
        fs::write(port.join("hw_counters/rp_cnp_handled"), "0\n").unwrap();
        fs::write(port.join("hw_counters/out_of_sequence"), "0\n").unwrap();
        fs::write(port.join("hw_counters/packet_seq_err"), "0\n").unwrap();
        fs::write(port.join("hw_counters/rx_write_requests"), "0\n").unwrap();
        fs::write(port.join("gid_attrs/ndevs/0"), "eth0\n").unwrap();
        fs::create_dir_all(root.join("class/net/eth0/statistics")).unwrap();
        fs::write(root.join("class/net/eth0/statistics/rx_prio3_pause"), "0\n").unwrap();
        fs::write(root.join("class/net/eth0/statistics/tx_prio3_pause"), "0\n").unwrap();
    }

    fn fast_mock_config(out: &Path, sysfs: &Path) -> G0ClientConfig {
        G0ClientConfig {
            peers: Vec::new(),
            matrix: G0MatrixConfig {
                suites: G0Suite::ALL.to_vec(),
                qps_per_rank: 4,
                window_per_qp: 64,
                warmup_trials: 1,
                timed_trials: 2,
                engram_batches: vec![4, 256, 11_008],
                kv_sizes: vec![41_984, 91_136],
                kv_batch: 4,
                rank_counts: vec![1, 2, 6],
                write_inflight_limits: vec![Some(1_048_576), Some(2_097_152), None],
            },
            cuda_device: 0,
            native_lib: None,
            rdma_device: Some("mlx5_0".into()),
            rdma_port: Some(1),
            gid_index: Some(3),
            sysfs_root: sysfs.to_path_buf(),
            output_dir: out.to_path_buf(),
            timeout: Duration::from_secs(10),
            skip_gpu_probe: true,
            auth_token: None,
            mock: true,
            mock_ranks: 6,
            mock_arena_bytes: 4 * 1024 * 1024, // 4 MiB THP-aligned >= 11,008 * 264 B and 4 * 91,136 B
            mock_options: MockSimulationOptions::default(),
        }
    }

    #[test]
    fn mock_end_to_end_executes_all_four_suites_and_writes_json_and_markdown() {
        let out_dir = TempDir::new().unwrap();
        let sysfs_dir = TempDir::new().unwrap();
        write_sysfs_fixture(sysfs_dir.path(), "mlx5_0");

        let cfg = fast_mock_config(out_dir.path(), sysfs_dir.path());
        let results = run_g0_client(&cfg).unwrap();

        assert_eq!(results.metadata.mode, G0RunMode::Mock);
        assert_eq!(results.metadata.ranks.len(), 6);
        assert!(results.overall_verdict.passed);
        assert!(results.overall_verdict.all_bytes_verified);
        assert!(results.overall_verdict.all_thp_verified);
        assert!(results.overall_verdict.ro1_fail_closed_verified);

        // Suite 1: 3 Engram cells (4, 256, 11,008 rows/Spark) + 4 KV cells (41,984 & 91,136 READ/WRITE).
        let s1 = results.suite1_decisive.as_ref().unwrap();
        assert_eq!(s1.engram_cells.len(), 3);
        assert_eq!(s1.kv_cells.len(), 4);
        assert!(s1.engram_cells.iter().all(|c| c.summary.all_bytes_verified));
        assert!(s1.kv_cells.iter().all(|c| c.summary.all_bytes_verified));
        assert_eq!(s1.engram_cells[2].batch_per_rank, 11_008);
        assert_eq!(s1.engram_cells[2].samples[0].total_ops, 6 * 11_008);

        // Suite 2: 1, 2, and 6 ranks * 2 KV sizes = 6 congestion cells, with captured sysfs deltas.
        let s2 = results.suite2_write_congestion.as_ref().unwrap();
        assert_eq!(s2.cells.len(), 6);
        assert!(s2.cells.iter().all(|c| c.summary.all_bytes_verified));
        assert_eq!(
            s2.cells[0].summary.initiator_counter_totals.port_xmit_wait,
            Some(0)
        );
        assert_eq!(
            s2.cells[0]
                .summary
                .initiator_counter_totals
                .pfc_rx_pause_total,
            Some(0)
        );

        // Suite 3: matched interleaved A/B across 1 MiB, 2 MiB, unbounded on 1/2/6 ranks.
        let s3 = results.suite3_write_inflight_ab.as_ref().unwrap();
        assert_eq!(s3.comparisons.len(), 6);
        for cmp in &s3.comparisons {
            assert_eq!(cmp.arms.len(), 3);
            assert!(cmp.arms.contains_key("1_mib"));
            assert!(cmp.arms.contains_key("2_mib"));
            assert!(cmp.arms.contains_key("unbounded"));
            assert_eq!(cmp.paired_ratios.len(), 3);
            // Verify matched seeds per repetition across arms!
            let s_1m = &cmp.arms["1_mib"].samples;
            let s_2m = &cmp.arms["2_mib"].samples;
            let s_unb = &cmp.arms["unbounded"].samples;
            for rep in 0..2 {
                assert_eq!(s_1m[rep].payload_seed, s_2m[rep].payload_seed);
                assert_eq!(s_1m[rep].payload_seed, s_unb[rep].payload_seed);
                assert_eq!(s_1m[rep].index_seed, s_unb[rep].index_seed);
            }
        }
        assert!(!s3.recommended_arm_label.is_empty());

        // Suite 4: RO=0 vs RO=1 WRITE A/B + RO=0 KV READ + RO=1 RDMA_READ fail-closed check.
        let s4 = results.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(s4.ro1_registration_supported);
        assert!(s4.ro1_write_data_integrity_passed);
        assert!(s4.ro1_safe_for_write_source);
        assert_eq!(s4.write_comparisons.len(), 2);
        assert_eq!(s4.kv_read_ro0_cells.len(), 2);
        assert!(s4.ro1_read_fail_closed.attempted);
        assert!(s4.ro1_read_fail_closed.rejected_fail_closed);
        assert!(s4.ro1_read_fail_closed.probe_engine_drained_terminal);
        assert!(s4.ro1_read_fail_closed.failure_sink_invoked);
        assert!(s4.ro1_read_fail_closed.poison_buffer_intact);

        // Verify both output files exist, parse cleanly, and contain key sections.
        let json_text = fs::read_to_string(out_dir.path().join("results.json")).unwrap();
        let parsed: G0Results = serde_json::from_str(&json_text).unwrap();
        assert_eq!(parsed.metadata.mode, G0RunMode::Mock);

        let md_text = fs::read_to_string(out_dir.path().join("REPORT.md")).unwrap();
        for heading in [
            "Suite 1 — Production Decisive Cells",
            "Suite 2 — 1/2/6-Rank 400G -> 100G WRITE Congestion",
            "Suite 3 — Matched Interleaved A/B",
            "Suite 4 — `gpu0` `RO=0` vs `RO=1`",
            "REJECTED (OK)",
        ] {
            assert!(md_text.contains(heading), "REPORT.md missing `{heading}`");
        }
    }

    #[test]
    fn suite4_fails_closed_when_ro1_unsupported_or_corrupts_data() {
        let sysfs_dir = TempDir::new().unwrap();

        // Case 1: RO=1 registration unsupported on HCA -> clean fail-closed, RO=0 still passes.
        let out1 = TempDir::new().unwrap();
        let mut cfg1 = fast_mock_config(out1.path(), sysfs_dir.path());
        cfg1.matrix.suites = vec![G0Suite::GpuRoAb];
        cfg1.matrix.kv_sizes = vec![4096];
        cfg1.mock_ranks = 2;
        cfg1.matrix.timed_trials = 1;
        cfg1.mock_options.ro1_registration_unsupported = true;
        let res1 = run_g0_client(&cfg1).unwrap();
        let s4_1 = res1.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(!s4_1.ro1_registration_supported);
        assert!(!s4_1.ro1_safe_for_write_source);
        assert!(s4_1.ro1_read_fail_closed.rejected_fail_closed);
        assert!(s4_1.write_comparisons.iter().all(|c| c.ro1.is_none() && c.ro0.summary.all_bytes_verified));
        assert!(res1.overall_verdict.passed);

        // Case 2: RO=1 WRITE corrupts a byte -> immediately caught & flagged fail-closed!
        let out2 = TempDir::new().unwrap();
        let mut cfg2 = fast_mock_config(out2.path(), sysfs_dir.path());
        cfg2.matrix.suites = vec![G0Suite::GpuRoAb];
        cfg2.matrix.kv_sizes = vec![4096];
        cfg2.mock_ranks = 2;
        cfg2.matrix.timed_trials = 1;
        cfg2.mock_options.ro1_inject_write_corruption = true;
        let res2 = run_g0_client(&cfg2).unwrap();
        let s4_2 = res2.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(s4_2.ro1_registration_supported);
        assert!(!s4_2.ro1_write_data_integrity_passed);
        assert!(!s4_2.ro1_safe_for_write_source);
        assert!(!res2.overall_verdict.all_bytes_verified);
        assert!(!res2.overall_verdict.passed);
        assert!(s4_2.verdict_summary.contains("FAIL-CLOSED"));
    }

    #[test]
    fn suite4_propagates_warmup_only_corruption_for_ro1_and_ro0_while_excluding_warmup_timings() {
        let sysfs_dir = TempDir::new().unwrap();

        // Case A: RO=1 corrupts bytes ONLY during warmup; all timed trials pass 100%.
        // Suite 4 MUST still flag RO=1 unsafe and fail overall byte verification, while
        // keeping timed trial count & latency stats strictly over timed reps only.
        let out1 = TempDir::new().unwrap();
        let mut cfg1 = fast_mock_config(out1.path(), sysfs_dir.path());
        cfg1.matrix.suites = vec![G0Suite::GpuRoAb];
        cfg1.matrix.kv_sizes = vec![4096];
        cfg1.mock_ranks = 2;
        cfg1.matrix.warmup_trials = 1;
        cfg1.matrix.timed_trials = 2;
        cfg1.mock_options.ro1_inject_warmup_only_write_corruption = true;

        let res1 = run_g0_client(&cfg1).unwrap();
        let s4_1 = res1.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(!s4_1.ro1_write_data_integrity_passed);
        assert!(!s4_1.ro1_safe_for_write_source);
        assert!(!res1.overall_verdict.all_bytes_verified);
        assert!(!res1.overall_verdict.passed);
        for cmp in &s4_1.write_comparisons {
            let r1 = cmp.ro1.as_ref().unwrap();
            assert_eq!(r1.samples.len(), 2, "warmup must stay excluded from timed samples");
            assert_eq!(r1.summary.timed_trials, 2);
            assert_eq!(r1.summary.warmup_excluded, 1);
            assert!(
                r1.samples.iter().all(|s| s.all_bytes_verified),
                "timed samples themselves had zero injected corruption"
            );
            assert!(!r1.summary.all_bytes_verified);
            assert!(r1.summary.total_mismatched_bytes > 0);
            assert!(cmp.ro0.summary.all_bytes_verified);
        }

        // Case B: RO=0 corrupts bytes ONLY during warmup -> RO=0 summary and overall verdict fail!
        let out2 = TempDir::new().unwrap();
        let mut cfg2 = fast_mock_config(out2.path(), sysfs_dir.path());
        cfg2.matrix.suites = vec![G0Suite::GpuRoAb];
        cfg2.matrix.kv_sizes = vec![4096];
        cfg2.mock_ranks = 2;
        cfg2.matrix.warmup_trials = 1;
        cfg2.matrix.timed_trials = 2;
        cfg2.mock_options.ro0_inject_warmup_only_write_corruption = true;

        let res2 = run_g0_client(&cfg2).unwrap();
        let s4_2 = res2.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(!res2.overall_verdict.all_bytes_verified);
        assert!(!res2.overall_verdict.passed);
        for cmp in &s4_2.write_comparisons {
            assert_eq!(cmp.ro0.samples.len(), 2);
            assert!(cmp.ro0.samples.iter().all(|s| s.all_bytes_verified));
            assert!(!cmp.ro0.summary.all_bytes_verified);
            assert!(cmp.ro0.summary.total_mismatched_bytes > 0);
        }
    }

    #[test]
    fn suite4_ro1_fail_closed_requires_proven_quiescent_408_drain() {
        let sysfs_dir = TempDir::new().unwrap();
        let out = TempDir::new().unwrap();
        let mut cfg = fast_mock_config(out.path(), sysfs_dir.path());
        cfg.matrix.suites = vec![G0Suite::GpuRoAb];
        cfg.matrix.kv_sizes = vec![4096];
        cfg.mock_ranks = 2;
        cfg.matrix.timed_trials = 1;
        cfg.mock_options.ro1_probe_drop_marker_flush = true;

        let res = run_g0_client(&cfg).unwrap();
        let s4 = res.suite4_gpu_ro_ab.as_ref().unwrap();
        assert!(s4.ro1_read_fail_closed.attempted);
        assert!(s4.ro1_read_fail_closed.failure_sink_invoked);
        assert!(
            !s4.ro1_read_fail_closed.probe_engine_drained_terminal,
            "DropMarkerFlush leaves #408 drain Unproven"
        );
        assert!(!s4.ro1_read_fail_closed.rejected_fail_closed);
        assert!(!s4.ro1_safe_for_write_source);
        assert!(!res.overall_verdict.ro1_fail_closed_verified);
        assert!(!res.overall_verdict.passed);
    }

    #[test]
    fn server_refuses_non_loopback_bind_without_auth_token_fail_closed() {
        for listen in ["0.0.0.0:18760", "10.55.0.1:18760", "[::]:18760"] {
            let cfg = G0ServerConfig {
                listen: listen.into(),
                rank: 0,
                arena_bytes: REMOTE_ARENA_THP_BYTES,
                qps: 4,
                native_lib: PathBuf::from("/nonexistent/libcuteafd_native.so"),
                rdma_device: None,
                rdma_port: None,
                gid_index: None,
                sysfs_root: PathBuf::from("/sys"),
                timeout: Duration::from_secs(1),
                auth_token: None,
            };
            let err = run_g0_server(cfg).unwrap_err();
            assert!(
                matches!(err, G0Error::InvalidConfig(ref msg) if msg.contains("non-loopback")),
                "expected non-loopback refusal for {listen}, got: {err:?}"
            );
        }

        // Loopback with empty string token also fails closed.
        let err_empty = validate_listen_spec_auth("127.0.0.1:18760", Some("")).unwrap_err();
        assert!(matches!(err_empty, G0Error::InvalidConfig(_)));
        // Loopback without token is allowed; non-loopback with token is allowed.
        validate_listen_spec_auth("127.0.0.1:18760", None).unwrap();
        validate_listen_spec_auth("10.55.0.1:18760", Some("valid-secret-token")).unwrap();
    }

    #[test]
    fn mock_warmup_corruption_guard_restores_flag_on_early_error() {
        let sysfs_dir = TempDir::new().unwrap();
        let out_dir = TempDir::new().unwrap();
        let mut cfg = fast_mock_config(out_dir.path(), sysfs_dir.path());
        cfg.mock_ranks = 2;
        cfg.mock_arena_bytes = 4 * 1024 * 1024;
        cfg.mock_options.ro1_inject_warmup_only_write_corruption = true;
        cfg.mock_options.ro1_inject_write_corruption = false;

        let mut session = MockClusterSession::new(&cfg).unwrap();
        assert!(
            !session.local_regions.lock().unwrap()[&REGION_MOCK_GPU_RO1].inject_write_corruption
        );

        // Trigger an early `?` error inside `run_trial` (payload exceeds mock arena bytes,
        // failing inside `generate_offsets`) during a warmup trial while temporary corruption
        // is active. The RAII guard MUST still restore `inject_write_corruption == false`.
        let failing_warmup = PlannedCell {
            cell_id: "s4_gpu0_kv_write_oversized_ro1".into(),
            suite: G0Suite::GpuRoAb,
            opcode: RemoteArenaOpcode::Write,
            memory: InitiatorMemory::GpuDmabuf,
            payload_bytes: cfg.mock_arena_bytes + 4096,
            batch_per_rank: 1,
            rank_count: 1,
            max_inflight_write_bytes: None,
            relaxed_read_source: true,
        };
        let err = session
            .run_trial(
                &failing_warmup,
                "s4_gpu0_kv_write_oversized_ro1_warmup_0",
                0,
                100,
                200,
            )
            .unwrap_err();
        assert!(
            matches!(err, G0Error::Payload(_)),
            "expected Payload error from oversized offset generation, got: {err:?}"
        );
        assert!(
            !session.local_regions.lock().unwrap()[&REGION_MOCK_GPU_RO1].inject_write_corruption,
            "TempWriteCorruptionGuard must restore inject_write_corruption=false on early error"
        );

        // Confirm a subsequent valid non-warmup RO=1 WRITE trial passes 100% byte verification.
        let valid_timed = PlannedCell {
            cell_id: "s4_gpu0_kv_write_4096b_ro1".into(),
            suite: G0Suite::GpuRoAb,
            opcode: RemoteArenaOpcode::Write,
            memory: InitiatorMemory::GpuDmabuf,
            payload_bytes: 4096,
            batch_per_rank: 4,
            rank_count: 1,
            max_inflight_write_bytes: None,
            relaxed_read_source: true,
        };
        let sample = session
            .run_trial(&valid_timed, "s4_gpu0_kv_write_4096b_ro1_rep_0", 0, 300, 400)
            .unwrap();
        assert!(
            sample.all_bytes_verified,
            "subsequent timed trial must remain uncorrupted after failed warmup"
        );
    }

    #[test]
    fn server_hello_authentication_uses_challenge_hmac_and_rejects_replay() {
        let secret = "deadbeef0123456789abcdef";

        // 1. Unauthorized peer (missing auth_proof) is rejected and disconnected.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                authenticate_hello(&mut stream, &mut reader, 0, Some(secret))
            });
            let mut client = TcpStream::connect(addr).unwrap();
            configure_control_stream(&client, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            client_send_hello_handshake(&mut client, &mut reader, "unauth-1", 0, 4, None).unwrap();
            let resp: ControlResponse = read_frame(&mut reader).unwrap();
            assert!(matches!(
                resp,
                ControlResponse::Error { ref message } if message.contains("authentication failed")
            ));
            assert!(matches!(
                read_frame::<ControlResponse>(&mut reader),
                Err(ProtocolError::UnexpectedEof)
            ));
            let srv_res = srv.join().unwrap();
            assert!(matches!(
                srv_res,
                Err(G0Error::Protocol(ProtocolError::Unauthorized))
            ));
        }

        // 2. Unauthorized peer (wrong token or raw bearer token sent directly as proof) is rejected.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                authenticate_hello(&mut stream, &mut reader, 0, Some(secret))
            });
            let mut client = TcpStream::connect(addr).unwrap();
            configure_control_stream(&client, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            let _challenge: ControlResponse = read_frame(&mut reader).unwrap();
            write_frame(
                &mut client,
                &ControlRequest::Hello {
                    protocol_version: G0_PROTOCOL_VERSION,
                    session_id: "unauth-2".into(),
                    expected_rank: 0,
                    qps: 4,
                    auth_proof: Some(secret.into()),
                },
            )
            .unwrap();
            let resp: ControlResponse = read_frame(&mut reader).unwrap();
            assert!(matches!(
                resp,
                ControlResponse::Error { ref message } if message.contains("authentication failed")
            ));
            let srv_res = srv.join().unwrap();
            assert!(matches!(
                srv_res,
                Err(G0Error::Protocol(ProtocolError::Unauthorized))
            ));
        }

        // 3. Authorized peer succeeds via challenge-response HMAC, never puts the raw token on
        // the wire, and a captured proof from connection A is rejected when replayed on B.
        let captured_proof: String;
        let nonce_a: [u8; 32];
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                authenticate_hello(&mut stream, &mut reader, 3, Some(secret))
            });
            let mut client = TcpStream::connect(addr).unwrap();
            configure_control_stream(&client, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            let challenge: ControlResponse = read_frame(&mut reader).unwrap();
            nonce_a = match challenge {
                ControlResponse::Challenge {
                    challenge_nonce_hex,
                    ..
                } => decode_hex_32(&challenge_nonce_hex).unwrap(),
                other => panic!("expected Challenge, got {other:?}"),
            };
            captured_proof = compute_hello_auth_proof(secret, &nonce_a, "auth-ok", 3);
            let hello = ControlRequest::Hello {
                protocol_version: G0_PROTOCOL_VERSION,
                session_id: "auth-ok".into(),
                expected_rank: 3,
                qps: 4,
                auth_proof: Some(captured_proof.clone()),
            };
            let wire_json = serde_json::to_string(&hello).unwrap();
            assert!(
                !wire_json.contains(secret),
                "raw bearer token must never appear on the wire"
            );
            write_frame(&mut client, &hello).unwrap();
            let (sess, qps) = srv.join().unwrap().unwrap();
            assert_eq!(sess, "auth-ok");
            assert_eq!(qps, 4);
        }

        // Replay the exact captured proof on a fresh connection (nonce_b != nonce_a) -> rejected!
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                authenticate_hello(&mut stream, &mut reader, 3, Some(secret))
            });
            let mut client = TcpStream::connect(addr).unwrap();
            configure_control_stream(&client, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            let challenge_b: ControlResponse = read_frame(&mut reader).unwrap();
            let nonce_b = match challenge_b {
                ControlResponse::Challenge {
                    challenge_nonce_hex,
                    ..
                } => decode_hex_32(&challenge_nonce_hex).unwrap(),
                other => panic!("expected Challenge, got {other:?}"),
            };
            assert_ne!(nonce_a, nonce_b);
            write_frame(
                &mut client,
                &ControlRequest::Hello {
                    protocol_version: G0_PROTOCOL_VERSION,
                    session_id: "auth-ok".into(),
                    expected_rank: 3,
                    qps: 4,
                    auth_proof: Some(captured_proof),
                },
            )
            .unwrap();
            let resp: ControlResponse = read_frame(&mut reader).unwrap();
            assert!(matches!(
                resp,
                ControlResponse::Error { ref message } if message.contains("authentication failed")
            ));
            let srv_res = srv.join().unwrap();
            assert!(matches!(
                srv_res,
                Err(G0Error::Protocol(ProtocolError::Unauthorized))
            ));
        }

        // 4. Full helper round-trip via `client_send_hello_handshake` with matching secret succeeds.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                configure_control_stream(&stream, Duration::from_secs(5)).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                authenticate_hello(&mut stream, &mut reader, 5, Some(secret))
            });
            let mut client = TcpStream::connect(addr).unwrap();
            configure_control_stream(&client, Duration::from_secs(5)).unwrap();
            let mut reader = BufReader::new(client.try_clone().unwrap());
            client_send_hello_handshake(&mut client, &mut reader, "auth-helper", 5, 4, Some(secret))
                .unwrap();
            let (sess, qps) = srv.join().unwrap().unwrap();
            assert_eq!(sess, "auth-helper");
            assert_eq!(qps, 4);
        }
    }
}
