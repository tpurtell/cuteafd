//! `CAFDSC03` authenticated one-connection-per-request TCP RPC for Spark-hosted sidecars.
//!
//! Contracts (locked Tier 2 Design RFC `rfc-1290-track2-spark-sidecar-r2-final.md` §4):
//! - Dedicated `TCP_NODELAY` connection per RPC request bound strictly to `<SPARK_r_LANE_A>:<port>`.
//! - Pre-disclosure HMAC-SHA256 authentication (~35 LOC using workspace `sha2`):
//!   - Server sends ONLY 40 bytes: `[magic: "CAFDSC03" (8 B)][server_nonce: [u8; 32]]`.
//!   - Client replies: `[auth_mac: HMAC-SHA256(secret, "CAFDSC03" || plan_hash || server_nonce) (32 B)][op: u16 LE][payload_len: u32 LE][payload]`.
//!   - Constant-time MAC verification FIRST; wrong secret or 2 s auth timeout closes the
//!     socket with ZERO response bytes.
//! - **NO client half-close** (`claude #4702` I1): request framing is length-prefixed; the client
//!   keeps its TCP write half OPEN until the response completes and ONLY closes/drops the socket
//!   to cancel.
//! - Per-connection EOF/FIN/RST watcher flips `cancelled: Arc<AtomicBool>` immediately and
//!   tracks **wire cancel detection** separately from **compute drain** latency.
//! - Exact ASR byte semaphore (`57,600,000 B` = `3 * 19,200,000 B`, `1` active + `2` queued
//!   canonical `16 kHz mono f32le` clips `<= 19,200,000 B` each) acquired BEFORE allocating the
//!   PCM payload buffer; saturation returns typed `QUEUE_FULL` (`503` + `Retry-After: 1`).

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, Semaphore};

use crate::worker_selection::PreweightMemorySample;

/// 8-byte wire magic for `CAFDSC03`.
pub const SIDECAR_RPC_MAGIC: &[u8; 8] = b"CAFDSC03";

/// Default server auth header timeout (RFC §4.2: 2 seconds).
pub const DEFAULT_AUTH_TIMEOUT: Duration = Duration::from_secs(2);

/// Default server upload deadline across the entire metadata + PCM upload (`OP_ASR_REQ`).
/// Ensures stalled peers release byte & slot permits promptly instead of exhausting capacity.
pub const DEFAULT_UPLOAD_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum canonical 300 s `16 kHz mono f32le` clip payload in bytes (`4,800,000 * 4 B`).
pub const ASR_MAX_PCM_BYTES: usize = 300 * 16_000 * 4; // 19,200,000 B exact

/// Minimum canonical ASR clip payload in bytes (`160 * 4 B = 640 B`).
pub const ASR_MIN_PCM_BYTES: usize = 160 * 4;

/// Maximum JSON metadata header length on `OP_ASR_REQ` (64 KiB).
pub const ASR_MAX_META_BYTES: usize = 65_536;

/// Exact Spark UMA byte semaphore cap for ASR (`3 * 19,200,000 B = 57,600,000 B` = `54.93 MiB`).
pub const ASR_BYTE_SEMAPHORE_CAP: usize = 3 * ASR_MAX_PCM_BYTES;

/// Exact concurrent ASR request cap (`1` active + `2` queued).
pub const ASR_MAX_INFLIGHT_REQUESTS: usize = 3;

/// RPC operation codes (`op: u16 LE`).
pub const OP_PROBE: u16 = 1;
pub const OP_HEALTH: u16 = 2;
pub const OP_ASR_REQ: u16 = 3;

/// RPC response status codes (`status: u16 LE`).
pub const STATUS_OK: u16 = 0;
/// Intermediate `OP_ASR_REQ` admission acknowledgement sent after validating metadata and
/// acquiring the Spark byte/slot permit, BEFORE the client uploads PCM bytes.
pub const STATUS_ADMITTED: u16 = 100;
pub const STATUS_BAD_REQUEST: u16 = 400;
pub const STATUS_CANCELLED: u16 = 499;
pub const STATUS_QUEUE_FULL: u16 = 503;
pub const STATUS_RECOVERABLE_ERROR: u16 = 504;
pub const STATUS_FATAL_CUDA: u16 = 599;

const SERVER_GREETING_LEN: usize = 8 + 32;
const CLIENT_HEADER_LEN: usize = 32 + 2 + 4;
const RESPONSE_HEADER_LEN: usize = 2 + 4;
const MAX_RESPONSE_PAYLOAD_BYTES: usize = 4 << 20;

/// 32-byte shared HMAC secret loaded from a `0600` file.
/// Never printed in `Debug`/`Display` logs.
#[derive(Clone, PartialEq, Eq)]
pub struct SidecarAuthSecret([u8; 32]);

impl fmt::Debug for SidecarAuthSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SidecarAuthSecret([REDACTED])")
    }
}

impl SidecarAuthSecret {
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Load a 32-byte secret (either 64 hex chars or 32 raw bytes) from a `0600` file.
    /// Fails closed on Unix if group/other permission bits are set (`mode & 0o077 != 0`).
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)
            .with_context(|| format!("reading sidecar auth file metadata {}", path.display()))?;
        ensure!(
            meta.is_file(),
            "sidecar auth path {} is not a regular file",
            path.display()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode() & 0o777;
            ensure!(
                mode & 0o077 == 0,
                "sidecar auth file {} has unsafe permissions {:04o} (must be 0600, zero group/other bits)",
                path.display(),
                mode
            );
        }
        let raw = std::fs::read(path)
            .with_context(|| format!("reading sidecar auth file {}", path.display()))?;
        if raw.len() == 32 {
            let mut key = [0u8; 32];
            key.copy_from_slice(&raw);
            return Ok(Self(key));
        }
        let text = std::str::from_utf8(&raw).context(
            "sidecar auth file must contain either 32 raw bytes or 64 lowercase/uppercase hex chars",
        )?;
        let bytes = parse_hex_32(text.trim())
            .with_context(|| format!("parsing 64-hex secret from {}", path.display()))?;
        Ok(Self(bytes))
    }
}

/// Parse a 64-character hex string into `[u8; 32]`.
pub fn parse_hex_32(hex: &str) -> Result<[u8; 32]> {
    ensure!(
        hex.len() == 64 && hex.is_ascii(),
        "expected 64 hexadecimal digits, got {} chars",
        hex.len()
    );
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .context("invalid hexadecimal digit in 32-byte digest/secret")?;
    }
    Ok(out)
}

/// Encode `[u8; 32]` as 64 lowercase hexadecimal characters.
pub fn encode_hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Standard RFC 2104 HMAC-SHA256 using workspace `sha2` (zero extra crates).
pub fn hmac_sha256(key: &[u8; 32], parts: &[&[u8]]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    for part in parts {
        inner.update(part);
    }
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out_digest = outer.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&out_digest);
    out
}

/// Compute `HMAC-SHA256(secret, "CAFDSC03" || plan_hash || server_nonce)`.
pub fn compute_auth_mac(
    secret: &SidecarAuthSecret,
    plan_hash: &[u8; 32],
    server_nonce: &[u8; 32],
) -> [u8; 32] {
    hmac_sha256(
        secret.as_bytes(),
        &[
            SIDECAR_RPC_MAGIC.as_slice(),
            plan_hash.as_slice(),
            server_nonce.as_slice(),
        ],
    )
}

/// Constant-time 32-byte equality check (no early exit on first differing byte).
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= std::hint::black_box(a[i]) ^ std::hint::black_box(b[i]);
    }
    std::hint::black_box(diff) == 0
}

fn generate_server_nonce() -> Result<[u8; 32]> {
    let mut nonce = [0u8; 32];
    let mut urandom =
        File::open("/dev/urandom").context("opening /dev/urandom for CAFDSC03 nonce")?;
    urandom
        .read_exact(&mut nonce)
        .context("reading 32-byte CAFDSC03 server nonce")?;
    Ok(nonce)
}

/// Phase at which an ASR RPC request was cancelled (RFC §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelPhase {
    MidUpload,
    Queued,
    PostEncode,
    PostPrefill,
    MidDecode,
}

/// Thread-safe cancel observability metrics recording wire-cancel detection and
/// compute drain latencies separately (RFC §4.3).
#[derive(Debug, Default)]
pub struct SidecarCancelMetrics {
    pub mid_upload: AtomicU64,
    pub queued: AtomicU64,
    pub post_encode: AtomicU64,
    pub post_prefill: AtomicU64,
    pub mid_decode: AtomicU64,
    pub last_wire_detect_us: AtomicU64,
    pub max_wire_detect_us: AtomicU64,
    pub last_compute_drain_us: AtomicU64,
    pub max_compute_drain_us: AtomicU64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarCancelMetricsSnapshot {
    pub mid_upload: u64,
    pub queued: u64,
    pub post_encode: u64,
    pub post_prefill: u64,
    pub mid_decode: u64,
    pub last_wire_detect_us: u64,
    pub max_wire_detect_us: u64,
    pub last_compute_drain_us: u64,
    pub max_compute_drain_us: u64,
}

impl SidecarCancelMetrics {
    pub fn record(&self, phase: CancelPhase, wire_detect_us: u64, compute_drain_us: u64) {
        match phase {
            CancelPhase::MidUpload => self.mid_upload.fetch_add(1, Ordering::Relaxed),
            CancelPhase::Queued => self.queued.fetch_add(1, Ordering::Relaxed),
            CancelPhase::PostEncode => self.post_encode.fetch_add(1, Ordering::Relaxed),
            CancelPhase::PostPrefill => self.post_prefill.fetch_add(1, Ordering::Relaxed),
            CancelPhase::MidDecode => self.mid_decode.fetch_add(1, Ordering::Relaxed),
        };
        self.last_wire_detect_us
            .store(wire_detect_us, Ordering::Relaxed);
        self.max_wire_detect_us
            .fetch_max(wire_detect_us, Ordering::Relaxed);
        self.last_compute_drain_us
            .store(compute_drain_us, Ordering::Relaxed);
        self.max_compute_drain_us
            .fetch_max(compute_drain_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SidecarCancelMetricsSnapshot {
        SidecarCancelMetricsSnapshot {
            mid_upload: self.mid_upload.load(Ordering::Relaxed),
            queued: self.queued.load(Ordering::Relaxed),
            post_encode: self.post_encode.load(Ordering::Relaxed),
            post_prefill: self.post_prefill.load(Ordering::Relaxed),
            mid_decode: self.mid_decode.load(Ordering::Relaxed),
            last_wire_detect_us: self.last_wire_detect_us.load(Ordering::Relaxed),
            max_wire_detect_us: self.max_wire_detect_us.load(Ordering::Relaxed),
            last_compute_drain_us: self.last_compute_drain_us.load(Ordering::Relaxed),
            max_compute_drain_us: self.max_compute_drain_us.load(Ordering::Relaxed),
        }
    }
}

/// Named Spark sidecar device ledger reported in `PROBE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarLedgerReport {
    pub sidecar: String,
    pub device: i32,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub workspace_bytes: u64,
    pub graphs_bytes: u64,
    pub other_bytes: u64,
    pub pool_tokens: u64,
    pub served_context: usize,
    pub rpc_buffer_cap_bytes: u64,
}

impl SidecarLedgerReport {
    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.workspace_bytes)
            .saturating_add(self.graphs_bytes)
            .saturating_add(self.other_bytes)
    }
}

/// Model metadata reported in `PROBE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarModelMetadata {
    pub kind: String,
    pub model_id: String,
    pub pool_tokens: u64,
    pub max_new_tokens: usize,
    pub tied_weights: bool,
}

/// Response to authenticated `OP_PROBE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarProbeResponse {
    pub plan_hash: String,
    pub rank: usize,
    pub world: usize,
    pub sidecar_only: bool,
    pub preweight: PreweightMemorySample,
    pub sidecar_ledgers: Vec<SidecarLedgerReport>,
    pub process_rss_bytes: u64,
    pub models: Vec<SidecarModelMetadata>,
    #[serde(default)]
    pub cancel_metrics: SidecarCancelMetricsSnapshot,
}

/// Response to authenticated `OP_HEALTH`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarHealthResponse {
    pub ok: bool,
    pub plan_hash: String,
    pub rank: usize,
    pub sidecar_only: bool,
    pub active_asr_requests: usize,
    pub queued_asr_bytes: usize,
    pub asr_byte_cap: usize,
    #[serde(default)]
    pub cancel_metrics: SidecarCancelMetricsSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Metadata JSON prefixed onto `OP_ASR_REQ` ahead of canonical `16 kHz mono f32le` PCM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarAsrRequestMeta {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub max_new_tokens: Option<usize>,
    pub sample_count: u32,
    /// Qualification-only recoverable fault injection flag (ignored unless the server was
    /// started with fault injection enabled).
    #[serde(default)]
    pub inject_prelaunch_alloc_failure: bool,
}

/// Response JSON for `OP_ASR_REQ`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarAsrResponse {
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    pub duration_seconds: f64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub truncated: bool,
    pub finish_reason: String,
    #[serde(default)]
    pub encode_ms: f64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_start_epoch_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_end_epoch_ms: Option<u64>,
}

/// Structured JSON error payload for non-OK RPC status responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarRpcErrorBody {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_secs: Option<u64>,
}

/// Execution error returned by the Spark worker's ASR compute handler.
#[derive(Debug, Clone)]
pub enum SidecarAsrExecutionError {
    /// Bad input (HTTP 400): invalid language, prompt overflow, etc.
    BadRequest(String),
    /// Request cancelled at an explicit compute phase boundary.
    Cancelled(CancelPhase),
    /// Recoverable error (HTTP 503): pre-launch alloc failure, caught panic, timeout.
    /// Does NOT poison the Spark worker or shared CUDA context.
    Recoverable(String),
    /// Sticky CUDA context fault (`700, 709, 710, 714-719`): worker MUST exit fatally.
    FatalCuda { code: i32, message: String },
}

/// Client-facing typed RPC error.
#[derive(Debug, thiserror::Error)]
pub enum SidecarRpcClientError {
    #[error("bad ASR request: {0}")]
    BadRequest(String),
    #[error("Spark sidecar queue full (retry after {retry_after_secs}s): {message}")]
    QueueFull {
        message: String,
        retry_after_secs: u64,
    },
    #[error("Spark sidecar recoverable error: {0}")]
    Recoverable(String),
    #[error("Spark sidecar request cancelled")]
    Cancelled,
    #[error("Spark sidecar fatal CUDA fault: {0}")]
    FatalCuda(String),
    #[error("Spark sidecar transport/auth error: {0}")]
    Transport(String),
}

/// Exact Spark UMA byte + slot semaphore (`57,600,000 B` = `3 * 19,200,000 B`, `1` active + `2` queued).
#[derive(Debug)]
pub struct AsrByteSemaphore {
    max_bytes: usize,
    max_requests: usize,
    state: Mutex<(usize, usize)>, // (used_bytes, active_and_queued_count)
}

#[derive(Debug)]
pub struct AsrBytePermit {
    sem: Arc<AsrByteSemaphore>,
    bytes: usize,
}

impl Drop for AsrBytePermit {
    fn drop(&mut self) {
        let mut guard = self.sem.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = guard.0.saturating_sub(self.bytes);
        guard.1 = guard.1.saturating_sub(1);
    }
}

impl AsrByteSemaphore {
    pub fn new(max_bytes: usize, max_requests: usize) -> Arc<Self> {
        Arc::new(Self {
            max_bytes,
            max_requests,
            state: Mutex::new((0, 0)),
        })
    }

    pub fn try_acquire(self: &Arc<Self>, bytes: usize) -> Option<AsrBytePermit> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.1 >= self.max_requests {
            return None;
        }
        let next_bytes = guard.0.checked_add(bytes)?;
        if next_bytes > self.max_bytes {
            return None;
        }
        guard.0 = next_bytes;
        guard.1 += 1;
        Some(AsrBytePermit {
            sem: Arc::clone(self),
            bytes,
        })
    }

    pub fn snapshot(&self) -> (usize, usize) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }
}

/// Handler trait implemented by the Spark worker to answer `CAFDSC03` requests.
pub trait SidecarRpcHandler: Send + Sync + 'static {
    fn probe(&self) -> Result<SidecarProbeResponse>;
    fn health(&self) -> SidecarHealthResponse;
    fn transcribe_pcm(
        &self,
        meta: SidecarAsrRequestMeta,
        pcm_16k: Vec<f32>,
        cancelled: Arc<AtomicBool>,
    ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError>;
    /// Called immediately on a sticky CUDA fault so even an idle expert loop wakes fatally.
    fn on_fatal_cuda(&self, code: i32, message: &str);
}

#[derive(Debug, Clone)]
pub struct SidecarRpcServerConfig {
    pub listen: SocketAddr,
    pub secret: SidecarAuthSecret,
    pub plan_hash: [u8; 32],
    pub auth_timeout: Duration,
    pub upload_timeout: Duration,
    pub asr_byte_cap: usize,
    pub asr_max_inflight: usize,
    pub allow_fault_injection: bool,
}

impl SidecarRpcServerConfig {
    pub fn new(listen: SocketAddr, secret: SidecarAuthSecret, plan_hash: [u8; 32]) -> Self {
        let allow_fault_injection = std::env::var("CUTEAFD_SIDECAR_ALLOW_FAULT_INJECT")
            .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"));
        Self {
            listen,
            secret,
            plan_hash,
            auth_timeout: DEFAULT_AUTH_TIMEOUT,
            upload_timeout: DEFAULT_UPLOAD_TIMEOUT,
            asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
            asr_max_inflight: ASR_MAX_INFLIGHT_REQUESTS,
            allow_fault_injection,
        }
    }
}

struct ServerShared<H: SidecarRpcHandler> {
    secret: SidecarAuthSecret,
    plan_hash: [u8; 32],
    auth_timeout: Duration,
    upload_timeout: Duration,
    allow_fault_injection: bool,
    asr_sem: Arc<AsrByteSemaphore>,
    /// Single active GPU execution permit (`1` active; up to `2` waiting inside `asr_sem`).
    asr_exec_gate: Arc<Semaphore>,
    active_asr: AtomicUsize,
    cancel_metrics: Arc<SidecarCancelMetrics>,
    handler: Arc<H>,
}

/// Running `CAFDSC03` TCP RPC server backed by a dedicated lightweight Tokio runtime.
pub struct SidecarRpcServer {
    address: SocketAddr,
    cancel_metrics: Arc<SidecarCancelMetrics>,
    asr_sem: Arc<AsrByteSemaphore>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl SidecarRpcServer {
    pub fn start<H: SidecarRpcHandler>(
        config: SidecarRpcServerConfig,
        handler: Arc<H>,
    ) -> Result<Self> {
        let std_listener = std::net::TcpListener::bind(config.listen).with_context(|| {
            format!(
                "binding CAFDSC03 sidecar RPC listener on {}",
                config.listen
            )
        })?;
        std_listener.set_nonblocking(true)?;
        let address = std_listener.local_addr()?;

        let asr_sem = AsrByteSemaphore::new(config.asr_byte_cap, config.asr_max_inflight);
        let cancel_metrics = Arc::new(SidecarCancelMetrics::default());
        let shared = Arc::new(ServerShared {
            secret: config.secret,
            plan_hash: config.plan_hash,
            auth_timeout: config.auth_timeout,
            upload_timeout: config.upload_timeout,
            allow_fault_injection: config.allow_fault_injection,
            asr_sem: Arc::clone(&asr_sem),
            asr_exec_gate: Arc::new(Semaphore::new(1)),
            active_asr: AtomicUsize::new(0),
            cancel_metrics: Arc::clone(&cancel_metrics),
            handler,
        });

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);

        let thread = std::thread::Builder::new()
            .name("cuteafd-sidecar-rpc".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .thread_name("cuteafd-sc-io")
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        let _ = ready_tx.send(Err(anyhow::anyhow!(
                            "building CAFDSC03 Tokio runtime: {err}"
                        )));
                        return;
                    }
                };
                rt.block_on(async move {
                    let listener = match TcpListener::from_std(std_listener) {
                        Ok(l) => l,
                        Err(err) => {
                            let _ = ready_tx.send(Err(anyhow::anyhow!(
                                "converting CAFDSC03 listener: {err}"
                            )));
                            return;
                        }
                    };
                    let _ = ready_tx.send(Ok(()));
                    let mut shutdown = shutdown_rx;
                    loop {
                        tokio::select! {
                            _ = &mut shutdown => {
                                break;
                            }
                            accepted = listener.accept() => {
                                match accepted {
                                    Ok((stream, _peer)) => {
                                        let _ = stream.set_nodelay(true);
                                        let shared = Arc::clone(&shared);
                                        tokio::spawn(async move {
                                            handle_connection(stream, shared).await;
                                        });
                                    }
                                    Err(err) => {
                                        tracing::warn!(%err, "CAFDSC03 accept error");
                                        tokio::time::sleep(Duration::from_millis(5)).await;
                                    }
                                }
                            }
                        }
                    }
                });
            })
            .context("spawning CAFDSC03 sidecar RPC thread")?;

        ready_rx
            .recv()
            .context("CAFDSC03 RPC server thread exited before readiness")??;

        Ok(Self {
            address,
            cancel_metrics,
            asr_sem,
            shutdown_tx: Some(shutdown_tx),
            thread: Some(thread),
        })
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    pub fn cancel_metrics(&self) -> Arc<SidecarCancelMetrics> {
        Arc::clone(&self.cancel_metrics)
    }

    pub fn byte_semaphore(&self) -> Arc<AsrByteSemaphore> {
        Arc::clone(&self.asr_sem)
    }
}

impl Drop for SidecarRpcServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

async fn write_response_frame(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut hdr = [0u8; RESPONSE_HEADER_LEN];
    hdr[0..2].copy_from_slice(&status.to_le_bytes());
    hdr[2..6].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    writer.write_all(&hdr).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    writer.flush().await
}

async fn write_error_frame(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    code: &str,
    message: impl Into<String>,
    retry_after_secs: Option<u64>,
) {
    let body = SidecarRpcErrorBody {
        code: code.to_owned(),
        message: message.into(),
        retry_after_secs,
    };
    if let Ok(bytes) = serde_json::to_vec(&body) {
        let _ = write_response_frame(writer, status, &bytes).await;
    }
}

async fn handle_connection<H: SidecarRpcHandler>(
    mut stream: TcpStream,
    shared: Arc<ServerShared<H>>,
) {
    let nonce = match generate_server_nonce() {
        Ok(n) => n,
        Err(_) => return,
    };

    // Step 1 (Pre-disclosure): send ONLY magic (8 B) + random server_nonce (32 B).
    let mut greeting = [0u8; SERVER_GREETING_LEN];
    greeting[0..8].copy_from_slice(SIDECAR_RPC_MAGIC);
    greeting[8..40].copy_from_slice(&nonce);
    if tokio::time::timeout(shared.auth_timeout, stream.write_all(&greeting))
        .await
        .ok()
        .and_then(|r| r.ok())
        .is_none()
    {
        return;
    }

    // Step 2: read 38-byte client auth header within auth_timeout.
    // On timeout, short read, or wrong MAC -> drop socket IMMEDIATELY with 0 response bytes!
    let mut client_hdr = [0u8; CLIENT_HEADER_LEN];
    match tokio::time::timeout(shared.auth_timeout, stream.read_exact(&mut client_hdr)).await {
        Ok(Ok(_)) => {}
        _ => return,
    }
    let mut client_mac = [0u8; 32];
    client_mac.copy_from_slice(&client_hdr[0..32]);
    let expected_mac = compute_auth_mac(&shared.secret, &shared.plan_hash, &nonce);
    if !constant_time_eq_32(&client_mac, &expected_mac) {
        // Constant-time mismatch -> close immediately with ZERO response bytes.
        return;
    }

    let op = u16::from_le_bytes([client_hdr[32], client_hdr[33]]);
    let payload_len = u32::from_le_bytes([
        client_hdr[34],
        client_hdr[35],
        client_hdr[36],
        client_hdr[37],
    ]) as usize;

    let (reader, mut writer) = stream.into_split();

    match op {
        OP_PROBE => {
            if payload_len != 0 {
                write_error_frame(
                    &mut writer,
                    STATUS_BAD_REQUEST,
                    "invalid_payload",
                    "PROBE expects zero payload bytes",
                    None,
                )
                .await;
                return;
            }
            match shared.handler.probe() {
                Ok(mut resp) => {
                    resp.cancel_metrics = shared.cancel_metrics.snapshot();
                    if let Ok(bytes) = serde_json::to_vec(&resp) {
                        let _ = write_response_frame(&mut writer, STATUS_OK, &bytes).await;
                    }
                }
                Err(err) => {
                    write_error_frame(
                        &mut writer,
                        STATUS_RECOVERABLE_ERROR,
                        "probe_failed",
                        format!("{err:#}"),
                        Some(1),
                    )
                    .await;
                }
            }
        }
        OP_HEALTH => {
            if payload_len != 0 {
                write_error_frame(
                    &mut writer,
                    STATUS_BAD_REQUEST,
                    "invalid_payload",
                    "HEALTH expects zero payload bytes",
                    None,
                )
                .await;
                return;
            }
            let mut health = shared.handler.health();
            let (queued_bytes, _) = shared.asr_sem.snapshot();
            health.active_asr_requests = shared.active_asr.load(Ordering::Relaxed);
            health.queued_asr_bytes = queued_bytes;
            health.asr_byte_cap = shared.asr_sem.max_bytes();
            health.cancel_metrics = shared.cancel_metrics.snapshot();
            if let Ok(bytes) = serde_json::to_vec(&health) {
                let _ = write_response_frame(&mut writer, STATUS_OK, &bytes).await;
            }
        }
        OP_ASR_REQ => {
            handle_asr_request(reader, &mut writer, payload_len, &shared).await;
        }
        other => {
            write_error_frame(
                &mut writer,
                STATUS_BAD_REQUEST,
                "unknown_op",
                format!("unknown CAFDSC03 op {other}"),
                None,
            )
            .await;
        }
    }
}

async fn handle_asr_request<H: SidecarRpcHandler>(
    mut reader: tokio::net::tcp::OwnedReadHalf,
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    payload_len: usize,
    shared: &Arc<ServerShared<H>>,
) {
    let upload_started = Instant::now();
    // Bounded deadline across the ENTIRE metadata + PCM upload so a stalled peer
    // promptly releases its byte and request-slot permits.
    let upload_deadline = tokio::time::Instant::now() + shared.upload_timeout;

    if payload_len < 4 {
        write_error_frame(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_payload",
            "ASR_REQ payload truncated before metadata length",
            None,
        )
        .await;
        return;
    }
    let mut meta_len_buf = [0u8; 4];
    match tokio::time::timeout_at(upload_deadline, reader.read_exact(&mut meta_len_buf)).await {
        Ok(Ok(_)) => {}
        _ => {
            shared.cancel_metrics.record(
                CancelPhase::MidUpload,
                upload_started.elapsed().as_micros() as u64,
                0,
            );
            return;
        }
    }
    let meta_len = u32::from_le_bytes(meta_len_buf) as usize;
    if meta_len == 0 || meta_len > ASR_MAX_META_BYTES || 4 + meta_len > payload_len {
        write_error_frame(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_metadata",
            format!("invalid ASR_REQ metadata length {meta_len} (payload {payload_len})"),
            None,
        )
        .await;
        return;
    }
    let pcm_len = payload_len - 4 - meta_len;
    if pcm_len < ASR_MIN_PCM_BYTES || pcm_len > ASR_MAX_PCM_BYTES || pcm_len % 4 != 0 {
        write_error_frame(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_pcm_length",
            format!(
                "canonical 16 kHz mono f32le PCM length {pcm_len} B out of bounds ({ASR_MIN_PCM_BYTES}..={ASR_MAX_PCM_BYTES} B, multiple of 4)"
            ),
            None,
        )
        .await;
        return;
    }

    let mut meta_bytes = vec![0u8; meta_len];
    match tokio::time::timeout_at(upload_deadline, reader.read_exact(&mut meta_bytes)).await {
        Ok(Ok(_)) => {}
        _ => {
            shared.cancel_metrics.record(
                CancelPhase::MidUpload,
                upload_started.elapsed().as_micros() as u64,
                0,
            );
            return;
        }
    }
    let mut meta: SidecarAsrRequestMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            write_error_frame(
                writer,
                STATUS_BAD_REQUEST,
                "invalid_metadata_json",
                format!("malformed ASR_REQ metadata JSON: {err}"),
                None,
            )
            .await;
            return;
        }
    };
    if (meta.sample_count as usize) * 4 != pcm_len {
        write_error_frame(
            writer,
            STATUS_BAD_REQUEST,
            "sample_count_mismatch",
            format!(
                "ASR_REQ sample_count={} implies {} B, but payload carries {pcm_len} B",
                meta.sample_count,
                (meta.sample_count as usize) * 4
            ),
            None,
        )
        .await;
        return;
    }
    if !shared.allow_fault_injection {
        meta.inject_prelaunch_alloc_failure = false;
    }

    // Acquire exact Spark UMA byte semaphore BEFORE acknowledging admission or allocating PCM!
    let _byte_permit = match shared.asr_sem.try_acquire(pcm_len) {
        Some(permit) => permit,
        None => {
            write_error_frame(
                writer,
                STATUS_QUEUE_FULL,
                "queue_full",
                format!(
                    "Spark ASR queue full (byte cap {} B, max {} concurrent requests)",
                    shared.asr_sem.max_bytes(),
                    ASR_MAX_INFLIGHT_REQUESTS
                ),
                Some(1),
            )
            .await;
            return;
        }
    };

    // Admission handshake: confirm admission BEFORE the client uploads PCM bytes so any
    // QUEUE_FULL or metadata rejection is received cleanly without broken-pipe writes.
    match tokio::time::timeout_at(
        upload_deadline,
        write_response_frame(writer, STATUS_ADMITTED, &[]),
    )
    .await
    {
        Ok(Ok(())) => {}
        _ => {
            shared.cancel_metrics.record(
                CancelPhase::MidUpload,
                upload_started.elapsed().as_micros() as u64,
                0,
            );
            return;
        }
    }

    // Read canonical 16 kHz mono f32le PCM incrementally directly into the final `Vec<f32>`
    // using a fixed 64 KiB staging buffer (zero second full-size wire allocation, keeping
    // peak heap within the single-buffer permit & 57.6 MB planner allowance).
    // If a nonfinite sample is observed mid-stream, keep draining the remaining body under
    // `upload_deadline` before sending `STATUS_BAD_REQUEST` so large-clip clients receive a
    // clean typed `BadRequest` instead of an RST/EPIPE transport error.
    let mut pcm_f32 = Vec::with_capacity(pcm_len / 4);
    let mut chunk_buf = [0u8; 65_536];
    let mut carry = [0u8; 4];
    let mut carry_len = 0usize;
    let mut remaining = pcm_len;
    let mut nonfinite_detected = false;
    while remaining > 0 {
        let to_read = remaining.min(chunk_buf.len());
        let n = match tokio::time::timeout_at(
            upload_deadline,
            reader.read(&mut chunk_buf[..to_read]),
        )
        .await
        {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => {
                shared.cancel_metrics.record(
                    CancelPhase::MidUpload,
                    upload_started.elapsed().as_micros() as u64,
                    0,
                );
                return;
            }
            Ok(Ok(n)) => n,
        };
        remaining -= n;
        if nonfinite_detected {
            continue;
        }
        let mut slice = &chunk_buf[..n];
        if carry_len > 0 {
            let need = 4 - carry_len;
            if slice.len() < need {
                carry[carry_len..carry_len + slice.len()].copy_from_slice(slice);
                carry_len += slice.len();
                continue;
            }
            carry[carry_len..4].copy_from_slice(&slice[..need]);
            let sample = f32::from_le_bytes(carry);
            if !sample.is_finite() {
                nonfinite_detected = true;
                pcm_f32 = Vec::new();
                carry_len = 0;
                continue;
            }
            pcm_f32.push(sample);
            carry_len = 0;
            slice = &slice[need..];
        }
        let mut chunks = slice.chunks_exact(4);
        for c in &mut chunks {
            let sample = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !sample.is_finite() {
                nonfinite_detected = true;
                pcm_f32 = Vec::new();
                carry_len = 0;
                break;
            }
            pcm_f32.push(sample);
        }
        if nonfinite_detected {
            continue;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            carry[..rem.len()].copy_from_slice(rem);
            carry_len = rem.len();
        }
    }
    if nonfinite_detected {
        write_error_frame(
            writer,
            STATUS_BAD_REQUEST,
            "nonfinite_pcm",
            "ASR_REQ PCM contains NaN or Inf sample",
            None,
        )
        .await;
        return;
    }
    debug_assert_eq!(carry_len, 0);
    debug_assert_eq!(pcm_f32.len(), pcm_len / 4);

    // Spawn per-connection EOF/FIN/RST cancel watcher.
    // Because clients NEVER half-close their write half while waiting for a response,
    // ANY EOF/error/extra trailing byte on `reader` is an immediate client cancellation signal!
    let request_enqueued_at = Instant::now();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancel_detected_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let (cancel_notify_tx, mut cancel_notify_rx) = oneshot::channel::<()>();
    let (watcher_stop_tx, mut watcher_stop_rx) = oneshot::channel::<()>();
    {
        let cancelled = Arc::clone(&cancelled);
        let cancel_detected_at = Arc::clone(&cancel_detected_at);
        tokio::spawn(async move {
            let mut probe = [0u8; 16];
            tokio::select! {
                _ = &mut watcher_stop_rx => {}
                _ = reader.read(&mut probe) => {
                    // Peer sent FIN/EOF, RST, or illegal trailing bytes -> cancel immediately!
                    let now = Instant::now();
                    let mut guard = cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(now);
                    }
                    drop(guard);
                    cancelled.store(true, Ordering::Release);
                    let _ = cancel_notify_tx.send(());
                }
            }
        });
    }

    // Acquire the single active GPU execution slot; abort cleanly if cancelled while queued.
    let exec_permit = tokio::select! {
        biased;
        _ = &mut cancel_notify_rx => {
            let detected = cancel_detected_at
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(Instant::now);
            let wire_us = detected
                .saturating_duration_since(request_enqueued_at)
                .as_micros() as u64;
            let drain_us = detected.elapsed().as_micros() as u64;
            shared.cancel_metrics.record(CancelPhase::Queued, wire_us, drain_us);
            let _ = watcher_stop_tx.send(());
            return;
        }
        permit = shared.asr_exec_gate.acquire() => {
            match permit {
                Ok(p) => p,
                Err(_) => {
                    let _ = watcher_stop_tx.send(());
                    write_error_frame(
                        writer,
                        STATUS_RECOVERABLE_ERROR,
                        "server_closing",
                        "Spark ASR server is shutting down",
                        Some(1),
                    )
                    .await;
                    return;
                }
            }
        }
    };

    if cancelled.load(Ordering::Acquire) {
        let detected = cancel_detected_at
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or_else(Instant::now);
        let wire_us = detected
            .saturating_duration_since(request_enqueued_at)
            .as_micros() as u64;
        let drain_us = detected.elapsed().as_micros() as u64;
        shared
            .cancel_metrics
            .record(CancelPhase::Queued, wire_us, drain_us);
        drop(exec_permit);
        let _ = watcher_stop_tx.send(());
        return;
    }

    // Run native ASR compute on blocking pool while watcher remains active.
    shared.active_asr.fetch_add(1, Ordering::Relaxed);
    let handler = Arc::clone(&shared.handler);
    let compute_cancelled = Arc::clone(&cancelled);
    let compute_res =
        tokio::task::spawn_blocking(move || handler.transcribe_pcm(meta, pcm_f32, compute_cancelled))
            .await;
    let compute_done_at = Instant::now();
    shared.active_asr.fetch_sub(1, Ordering::Relaxed);
    drop(exec_permit);
    let _ = watcher_stop_tx.send(());

    match compute_res {
        Ok(Ok(resp)) => {
            if let Ok(bytes) = serde_json::to_vec(&resp) {
                let _ = write_response_frame(writer, STATUS_OK, &bytes).await;
            }
        }
        Ok(Err(SidecarAsrExecutionError::BadRequest(msg))) => {
            write_error_frame(writer, STATUS_BAD_REQUEST, "invalid_request", msg, None).await;
        }
        Ok(Err(SidecarAsrExecutionError::Cancelled(phase))) => {
            let detected = cancel_detected_at
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or(compute_done_at);
            let wire_us = detected
                .saturating_duration_since(request_enqueued_at)
                .as_micros() as u64;
            let drain_us = compute_done_at
                .saturating_duration_since(detected)
                .as_micros() as u64;
            shared.cancel_metrics.record(phase, wire_us, drain_us);
            write_error_frame(
                writer,
                STATUS_CANCELLED,
                "cancelled",
                format!("ASR request cancelled at phase {phase:?}"),
                None,
            )
            .await;
        }
        Ok(Err(SidecarAsrExecutionError::Recoverable(msg))) => {
            write_error_frame(
                writer,
                STATUS_RECOVERABLE_ERROR,
                "sidecar_recoverable_error",
                msg,
                Some(1),
            )
            .await;
        }
        Ok(Err(SidecarAsrExecutionError::FatalCuda { code, message })) => {
            shared.handler.on_fatal_cuda(code, &message);
            write_error_frame(
                writer,
                STATUS_FATAL_CUDA,
                "fatal_cuda_fault",
                format!("fatal sticky CUDA fault (code {code}): {message}"),
                None,
            )
            .await;
        }
        Err(join_err) => {
            write_error_frame(
                writer,
                STATUS_RECOVERABLE_ERROR,
                "worker_panic",
                format!("ASR task panicked (isolated): {join_err}"),
                Some(1),
            )
            .await;
        }
    }
}

/// One-connection-per-request async client for `CAFDSC03`.
///
/// Strictly keeps its TCP write half OPEN until the full response is read (never half-closes).
/// Dropping any in-flight future drops the `TcpStream`, delivering FIN/RST to trigger immediate
/// Spark-side cancellation.
#[derive(Clone, Debug)]
pub struct SidecarRpcClient {
    addr: SocketAddr,
    secret: SidecarAuthSecret,
    plan_hash: [u8; 32],
    connect_timeout: Duration,
}

impl SidecarRpcClient {
    pub fn new(addr: SocketAddr, secret: SidecarAuthSecret, plan_hash: [u8; 32]) -> Self {
        Self {
            addr,
            secret,
            plan_hash,
            connect_timeout: Duration::from_secs(5),
        }
    }

    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    pub fn address(&self) -> SocketAddr {
        self.addr
    }

    pub fn plan_hash_hex(&self) -> String {
        encode_hex_32(&self.plan_hash)
    }

    async fn connect_and_auth(
        &self,
        op: u16,
        payload_len: usize,
    ) -> std::result::Result<TcpStream, SidecarRpcClientError> {
        self.connect_and_auth_until(
            op,
            payload_len,
            tokio::time::Instant::now() + self.connect_timeout,
        )
        .await
    }

    async fn connect_until(
        &self,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<TcpStream, SidecarRpcClientError> {
        let stream = tokio::time::timeout_at(deadline, TcpStream::connect(self.addr))
            .await
            .map_err(|_| {
                SidecarRpcClientError::Transport(format!(
                    "connect timeout to CAFDSC03 sidecar {}",
                    self.addr
                ))
            })?
            .map_err(|e| {
                SidecarRpcClientError::Transport(format!(
                    "connect failed to CAFDSC03 sidecar {}: {e}",
                    self.addr
                ))
            })?;
        let _ = stream.set_nodelay(true);
        Ok(stream)
    }

    async fn authenticate_stream_until<
        S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    >(
        &self,
        stream: &mut S,
        op: u16,
        payload_len: usize,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<(), SidecarRpcClientError> {
        let mut greeting = [0u8; SERVER_GREETING_LEN];
        tokio::time::timeout_at(deadline, stream.read_exact(&mut greeting))
            .await
            .map_err(|_| {
                SidecarRpcClientError::Transport("timeout reading CAFDSC03 server greeting".into())
            })?
            .map_err(|e| {
                SidecarRpcClientError::Transport(format!(
                    "failed reading CAFDSC03 server greeting: {e}"
                ))
            })?;

        if &greeting[0..8] != SIDECAR_RPC_MAGIC {
            return Err(SidecarRpcClientError::Transport(format!(
                "unexpected CAFDSC03 magic {:?}",
                &greeting[0..8]
            )));
        }
        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&greeting[8..40]);
        let mac = compute_auth_mac(&self.secret, &self.plan_hash, &nonce);

        let mut hdr = [0u8; CLIENT_HEADER_LEN];
        hdr[0..32].copy_from_slice(&mac);
        hdr[32..34].copy_from_slice(&op.to_le_bytes());
        hdr[34..38].copy_from_slice(&(payload_len as u32).to_le_bytes());
        tokio::time::timeout_at(deadline, stream.write_all(&hdr))
            .await
            .map_err(|_| {
                SidecarRpcClientError::Transport("timeout writing CAFDSC03 auth header".into())
            })?
            .map_err(|e| {
                SidecarRpcClientError::Transport(format!(
                    "failed writing CAFDSC03 auth header: {e}"
                ))
            })?;
        Ok(())
    }

    async fn connect_and_auth_until(
        &self,
        op: u16,
        payload_len: usize,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<TcpStream, SidecarRpcClientError> {
        let mut stream = self.connect_until(deadline).await?;
        self.authenticate_stream_until(&mut stream, op, payload_len, deadline)
            .await?;
        Ok(stream)
    }

    async fn read_response<R: tokio::io::AsyncRead + Unpin>(
        stream: &mut R,
        timeout: Option<Duration>,
    ) -> std::result::Result<(u16, Vec<u8>), SidecarRpcClientError> {
        let mut hdr = [0u8; RESPONSE_HEADER_LEN];
        let hdr_res = match timeout {
            Some(t) => tokio::time::timeout(t, stream.read_exact(&mut hdr))
                .await
                .map_err(|_| {
                    SidecarRpcClientError::Transport("CAFDSC03 response header timeout".into())
                })?,
            None => stream.read_exact(&mut hdr).await,
        };
        hdr_res.map_err(|e| {
            SidecarRpcClientError::Transport(format!("CAFDSC03 response closed/failed: {e}"))
        })?;

        let status = u16::from_le_bytes([hdr[0], hdr[1]]);
        let len = u32::from_le_bytes([hdr[2], hdr[3], hdr[4], hdr[5]]) as usize;
        if len > MAX_RESPONSE_PAYLOAD_BYTES {
            return Err(SidecarRpcClientError::Transport(format!(
                "CAFDSC03 response payload {len} exceeds {MAX_RESPONSE_PAYLOAD_BYTES} B limit"
            )));
        }
        let mut payload = vec![0u8; len];
        if len > 0 {
            let body_res = match timeout {
                Some(t) => tokio::time::timeout(t, stream.read_exact(&mut payload))
                    .await
                    .map_err(|_| {
                        SidecarRpcClientError::Transport("CAFDSC03 response body timeout".into())
                    })?,
                None => stream.read_exact(&mut payload).await,
            };
            body_res.map_err(|e| {
                SidecarRpcClientError::Transport(format!("CAFDSC03 response body truncated: {e}"))
            })?;
        }
        Ok((status, payload))
    }

    async fn read_response_until<R: tokio::io::AsyncRead + Unpin>(
        stream: &mut R,
        deadline: Option<tokio::time::Instant>,
    ) -> std::result::Result<(u16, Vec<u8>), SidecarRpcClientError> {
        let mut hdr = [0u8; RESPONSE_HEADER_LEN];
        let hdr_res = match deadline {
            Some(d) => tokio::time::timeout_at(d, stream.read_exact(&mut hdr))
                .await
                .map_err(|_| {
                    SidecarRpcClientError::Transport("CAFDSC03 response header timeout".into())
                })?,
            None => stream.read_exact(&mut hdr).await,
        };
        hdr_res.map_err(|e| {
            SidecarRpcClientError::Transport(format!("CAFDSC03 response closed/failed: {e}"))
        })?;

        let status = u16::from_le_bytes([hdr[0], hdr[1]]);
        let len = u32::from_le_bytes([hdr[2], hdr[3], hdr[4], hdr[5]]) as usize;
        if len > MAX_RESPONSE_PAYLOAD_BYTES {
            return Err(SidecarRpcClientError::Transport(format!(
                "CAFDSC03 response payload {len} exceeds {MAX_RESPONSE_PAYLOAD_BYTES} B limit"
            )));
        }
        let mut payload = vec![0u8; len];
        if len > 0 {
            let body_res = match deadline {
                Some(d) => tokio::time::timeout_at(d, stream.read_exact(&mut payload))
                    .await
                    .map_err(|_| {
                        SidecarRpcClientError::Transport("CAFDSC03 response body timeout".into())
                    })?,
                None => stream.read_exact(&mut payload).await,
            };
            body_res.map_err(|e| {
                SidecarRpcClientError::Transport(format!("CAFDSC03 response body truncated: {e}"))
            })?;
        }
        Ok((status, payload))
    }

    fn decode_error(status: u16, payload: &[u8]) -> SidecarRpcClientError {
        let body = serde_json::from_slice::<SidecarRpcErrorBody>(payload).unwrap_or(
            SidecarRpcErrorBody {
                code: format!("status_{status}"),
                message: String::from_utf8_lossy(payload).into_owned(),
                retry_after_secs: Some(1),
            },
        );
        match status {
            STATUS_BAD_REQUEST => SidecarRpcClientError::BadRequest(body.message),
            STATUS_QUEUE_FULL => SidecarRpcClientError::QueueFull {
                message: body.message,
                retry_after_secs: body.retry_after_secs.unwrap_or(1),
            },
            STATUS_CANCELLED => SidecarRpcClientError::Cancelled,
            STATUS_FATAL_CUDA => SidecarRpcClientError::FatalCuda(body.message),
            _ => SidecarRpcClientError::Recoverable(body.message),
        }
    }

    /// Authenticated `PROBE` returning worker pre-weight sample, ledgers, RSS, and metadata.
    pub async fn probe(&self) -> std::result::Result<SidecarProbeResponse, SidecarRpcClientError> {
        self.probe_with_timeout(Duration::from_secs(10)).await
    }

    /// Authenticated `PROBE` bounded by a single wall-clock `timeout` across connect, auth,
    /// flush, response header, and response body.
    pub async fn probe_with_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<SidecarProbeResponse, SidecarRpcClientError> {
        let deadline = tokio::time::Instant::now() + timeout;
        let stream = self.connect_until(deadline).await?;
        self.probe_over_stream_with_timeout(stream, deadline).await
    }

    async fn probe_over_stream_with_timeout<
        S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    >(
        &self,
        mut stream: S,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<SidecarProbeResponse, SidecarRpcClientError> {
        self.authenticate_stream_until(&mut stream, OP_PROBE, 0, deadline)
            .await?;
        tokio::time::timeout_at(deadline, stream.flush())
            .await
            .map_err(|_| {
                SidecarRpcClientError::Transport("CAFDSC03 PROBE flush timeout".into())
            })?
            .map_err(|e| {
                SidecarRpcClientError::Transport(format!("flushing PROBE request: {e}"))
            })?;
        let (status, payload) = Self::read_response_until(&mut stream, Some(deadline)).await?;
        if status != STATUS_OK {
            return Err(Self::decode_error(status, &payload));
        }
        serde_json::from_slice(&payload).map_err(|e| {
            SidecarRpcClientError::Transport(format!("decoding PROBE response JSON: {e}"))
        })
    }

    /// Authenticated `HEALTH` check returning readiness + `plan_hash` + cancel/queue telemetry.
    pub async fn health(&self) -> std::result::Result<SidecarHealthResponse, SidecarRpcClientError> {
        let mut stream = self.connect_and_auth(OP_HEALTH, 0).await?;
        stream.flush().await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("flushing HEALTH request: {e}"))
        })?;
        let (status, payload) =
            Self::read_response(&mut stream, Some(Duration::from_secs(5))).await?;
        if status != STATUS_OK {
            return Err(Self::decode_error(status, &payload));
        }
        serde_json::from_slice(&payload).map_err(|e| {
            SidecarRpcClientError::Transport(format!("decoding HEALTH response JSON: {e}"))
        })
    }

    /// Authenticated `OP_ASR_REQ` sending canonical `16 kHz mono f32le` PCM (`<= 19,200,000 B`).
    ///
    /// Strictly keeps the TCP write half OPEN until the full response completes (never calls
    /// `shutdown(Write)`). Dropping the returned future drops the TCP socket immediately,
    /// triggering Spark-side cancellation.
    pub async fn transcribe_asr(
        &self,
        mut meta: SidecarAsrRequestMeta,
        pcm_16k: &[f32],
    ) -> std::result::Result<SidecarAsrResponse, SidecarRpcClientError> {
        let pcm_bytes_len = pcm_16k.len().saturating_mul(4);
        if pcm_bytes_len < ASR_MIN_PCM_BYTES || pcm_bytes_len > ASR_MAX_PCM_BYTES {
            return Err(SidecarRpcClientError::BadRequest(format!(
                "canonical 16 kHz mono PCM length {} samples ({pcm_bytes_len} B) out of bounds",
                pcm_16k.len()
            )));
        }
        meta.sample_count = pcm_16k.len() as u32;
        let meta_bytes = serde_json::to_vec(&meta).map_err(|e| {
            SidecarRpcClientError::BadRequest(format!("encoding ASR metadata: {e}"))
        })?;
        if meta_bytes.len() > ASR_MAX_META_BYTES {
            return Err(SidecarRpcClientError::BadRequest(format!(
                "ASR metadata exceeds {} B cap",
                ASR_MAX_META_BYTES
            )));
        }
        let payload_len = 4 + meta_bytes.len() + pcm_bytes_len;

        let mut stream = self.connect_and_auth(OP_ASR_REQ, payload_len).await?;
        stream
            .write_all(&(meta_bytes.len() as u32).to_le_bytes())
            .await
            .map_err(|e| SidecarRpcClientError::Transport(format!("writing ASR meta_len: {e}")))?;
        stream
            .write_all(&meta_bytes)
            .await
            .map_err(|e| SidecarRpcClientError::Transport(format!("writing ASR metadata: {e}")))?;
        stream.flush().await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("flushing ASR admission header: {e}"))
        })?;

        // Wait for server admission acknowledgement BEFORE uploading PCM bytes so a
        // QUEUE_FULL (503) or metadata rejection returns cleanly without broken-pipe writes.
        let (admit_status, admit_payload) =
            Self::read_response(&mut stream, Some(Duration::from_secs(10))).await?;
        if admit_status != STATUS_ADMITTED {
            return Err(Self::decode_error(admit_status, &admit_payload));
        }

        // Write canonical f32le PCM in chunks without half-closing!
        let mut chunk_buf = Vec::with_capacity(65_536);
        for chunk in pcm_16k.chunks(16_384) {
            chunk_buf.clear();
            for &sample in chunk {
                chunk_buf.extend_from_slice(&sample.to_le_bytes());
            }
            stream.write_all(&chunk_buf).await.map_err(|e| {
                SidecarRpcClientError::Transport(format!("writing ASR PCM payload: {e}"))
            })?;
        }
        stream.flush().await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("flushing ASR request: {e}"))
        })?;

        // IMPORTANT (`claude #4702` I1): DO NOT call `stream.shutdown()` here!
        // The write half MUST stay open until `read_response` finishes.
        let (status, payload) = Self::read_response(&mut stream, None).await?;
        if status != STATUS_OK {
            return Err(Self::decode_error(status, &payload));
        }
        serde_json::from_slice(&payload).map_err(|e| {
            SidecarRpcClientError::Transport(format!("decoding ASR_RESP JSON: {e}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker_selection::PreweightSamplePhase;
    use tokio::sync::Notify;

    struct PhaseMockHandler {
        plan_hash: String,
        hold_entered: Option<Arc<Notify>>,
        encode_entered: Option<Arc<Notify>>,
        encode_release: Option<Arc<AtomicBool>>,
        prefill_entered: Option<Arc<Notify>>,
        prefill_release: Option<Arc<AtomicBool>>,
        decode_step_entered: Option<Arc<Notify>>,
        decode_release: Option<Arc<AtomicBool>>,
        hold_gate: Option<Arc<AtomicBool>>,
        encode_calls: Arc<AtomicUsize>,
        prefill_calls: Arc<AtomicUsize>,
        decode_steps: Arc<AtomicUsize>,
        fatal_code: Arc<Mutex<Option<(i32, String)>>>,
        trigger_sticky_cuda: Arc<AtomicBool>,
        last_pcm_sum: Arc<Mutex<Option<f64>>>,
    }

    impl PhaseMockHandler {
        fn basic(plan_hash: &str) -> Self {
            Self {
                plan_hash: plan_hash.to_owned(),
                hold_entered: None,
                encode_entered: None,
                encode_release: None,
                prefill_entered: None,
                prefill_release: None,
                decode_step_entered: None,
                decode_release: None,
                hold_gate: None,
                encode_calls: Arc::new(AtomicUsize::new(0)),
                prefill_calls: Arc::new(AtomicUsize::new(0)),
                decode_steps: Arc::new(AtomicUsize::new(0)),
                fatal_code: Arc::new(Mutex::new(None)),
                trigger_sticky_cuda: Arc::new(AtomicBool::new(false)),
                last_pcm_sum: Arc::new(Mutex::new(None)),
            }
        }
    }

    impl SidecarRpcHandler for PhaseMockHandler {
        fn probe(&self) -> Result<SidecarProbeResponse> {
            Ok(SidecarProbeResponse {
                plan_hash: self.plan_hash.clone(),
                rank: 0,
                world: 1,
                sidecar_only: true,
                preweight: PreweightMemorySample {
                    rank: 0,
                    world: 1,
                    session_id: 0xdead_beef,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: 130_594_156_544,
                    free_bytes: 124_000_000_000,
                    pre_media_free_bytes: Some(126_625_000_000),
                    media_reserved_bytes: 2_625_000_000,
                    source: "loopback test".into(),
                },
                sidecar_ledgers: vec![SidecarLedgerReport {
                    sidecar: "qwen3-asr".into(),
                    device: 0,
                    weights_bytes: 1_564_852_480,
                    kv_bytes: 939_524_096,
                    workspace_bytes: 120_623_424,
                    graphs_bytes: 0,
                    other_bytes: 0,
                    pool_tokens: 8_192,
                    served_context: 8_192,
                    rpc_buffer_cap_bytes: ASR_BYTE_SEMAPHORE_CAP as u64,
                }],
                process_rss_bytes: 4_500_000_000,
                models: vec![SidecarModelMetadata {
                    kind: "qwen3-asr".into(),
                    model_id: "Qwen/Qwen3-ASR-0.6B".into(),
                    pool_tokens: 8_192,
                    max_new_tokens: 512,
                    tied_weights: true,
                }],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
            })
        }

        fn health(&self) -> SidecarHealthResponse {
            SidecarHealthResponse {
                ok: self.fatal_code.lock().unwrap().is_none(),
                plan_hash: self.plan_hash.clone(),
                rank: 0,
                sidecar_only: true,
                active_asr_requests: 0,
                queued_asr_bytes: 0,
                asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                reason: None,
            }
        }

        fn transcribe_pcm(
            &self,
            meta: SidecarAsrRequestMeta,
            pcm_16k: Vec<f32>,
            cancelled: Arc<AtomicBool>,
        ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
            if meta.inject_prelaunch_alloc_failure {
                return Err(SidecarAsrExecutionError::Recoverable(
                    "injected pre-launch allocation failure (context clean)".into(),
                ));
            }
            if self.trigger_sticky_cuda.load(Ordering::Acquire) {
                return Err(SidecarAsrExecutionError::FatalCuda {
                    code: 700,
                    message: "cudaErrorIllegalAddress".into(),
                });
            }
            *self.last_pcm_sum.lock().unwrap() =
                Some(pcm_16k.iter().map(|&v| f64::from(v)).sum());
            if let Some(hold) = &self.hold_gate {
                if hold.load(Ordering::Acquire) {
                    if let Some(notify) = &self.hold_entered {
                        notify.notify_one();
                    }
                }
                while hold.load(Ordering::Acquire) {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(SidecarAsrExecutionError::Cancelled(CancelPhase::Queued));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            }

            // Phase 1: AuT encode
            self.encode_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(notify) = &self.encode_entered {
                notify.notify_one();
            }
            if let Some(rel) = &self.encode_release {
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            // Explicit check immediately AFTER AuT encode before prefill.
            if cancelled.load(Ordering::Acquire) {
                return Err(SidecarAsrExecutionError::Cancelled(CancelPhase::PostEncode));
            }

            // Phase 2: Decoder prefill
            self.prefill_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(notify) = &self.prefill_entered {
                notify.notify_one();
            }
            if let Some(rel) = &self.prefill_release {
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            // Explicit check immediately AFTER prefill before decode step 0.
            if cancelled.load(Ordering::Acquire) {
                return Err(SidecarAsrExecutionError::Cancelled(CancelPhase::PostPrefill));
            }

            // Phase 3: Autoregressive decode loop (checked before EVERY step)
            for step in 0..8 {
                if cancelled.load(Ordering::Acquire) {
                    return Err(SidecarAsrExecutionError::Cancelled(CancelPhase::MidDecode));
                }
                self.decode_steps.fetch_add(1, Ordering::Relaxed);
                if step == 1 {
                    if let Some(notify) = &self.decode_step_entered {
                        notify.notify_one();
                    }
                    if let Some(rel) = &self.decode_release {
                        while !rel.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                }
            }

            Ok(SidecarAsrResponse {
                text: format!("ok:{}samples", pcm_16k.len()),
                language: meta.language.or_else(|| Some("English".into())),
                duration_seconds: pcm_16k.len() as f64 / 16_000.0,
                prompt_tokens: 32,
                output_tokens: 8,
                truncated: false,
                finish_reason: "stop".into(),
                encode_ms: 1.0,
                prefill_ms: 1.0,
                decode_ms: 2.0,
                compute_start_epoch_ms: Some(1_700_000_000_000),
                compute_end_epoch_ms: Some(1_700_000_000_004),
            })
        }

        fn on_fatal_cuda(&self, code: i32, message: &str) {
            *self.fatal_code.lock().unwrap() = Some((code, message.to_owned()));
        }
    }

    fn test_secret_and_hash() -> (SidecarAuthSecret, [u8; 32], String) {
        let secret = SidecarAuthSecret::from_bytes([0x42; 32]);
        let plan_hash = [0xab; 32];
        let hex = encode_hex_32(&plan_hash);
        (secret, plan_hash, hex)
    }

    #[test]
    fn auth_secret_file_enforces_0600_and_redacts_debug() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let hex_path = dir.path().join("auth.hex");
        let secret_bytes = [0x5a; 32];
        std::fs::write(&hex_path, format!("{}\n", encode_hex_32(&secret_bytes)))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&hex_path, std::fs::Permissions::from_mode(0o644))?;
            assert!(SidecarAuthSecret::load_from_file(&hex_path).is_err());
            std::fs::set_permissions(&hex_path, std::fs::Permissions::from_mode(0o600))?;
        }
        let loaded = SidecarAuthSecret::load_from_file(&hex_path)?;
        assert_eq!(loaded.as_bytes(), &secret_bytes);
        assert_eq!(format!("{loaded:?}"), "SidecarAuthSecret([REDACTED])");
        assert!(!format!("{loaded:?}").contains("5a5a"));
        Ok(())
    }

    #[tokio::test]
    async fn hmac_wrong_secret_wrong_plan_and_timeout_close_with_zero_bytes() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let handler = Arc::new(PhaseMockHandler::basic(&plan_hex));
        let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
        cfg.auth_timeout = Duration::from_millis(150);
        let server = SidecarRpcServer::start(cfg, handler)?;

        // 1. Wrong secret -> server sends ONLY 40-byte greeting then closes with 0 response bytes!
        for (bad_secret, bad_hash) in [
            (SidecarAuthSecret::from_bytes([0x99; 32]), plan_hash),
            (secret.clone(), [0xcd; 32]),
        ] {
            let mut stream = TcpStream::connect(server.address()).await?;
            let mut greeting = [0u8; SERVER_GREETING_LEN];
            stream.read_exact(&mut greeting).await?;
            assert_eq!(&greeting[0..8], SIDECAR_RPC_MAGIC);
            let mut nonce = [0u8; 32];
            nonce.copy_from_slice(&greeting[8..40]);
            let bad_mac = compute_auth_mac(&bad_secret, &bad_hash, &nonce);
            let mut hdr = [0u8; CLIENT_HEADER_LEN];
            hdr[0..32].copy_from_slice(&bad_mac);
            hdr[32..34].copy_from_slice(&OP_PROBE.to_le_bytes());
            hdr[34..38].copy_from_slice(&0u32.to_le_bytes());
            stream.write_all(&hdr).await?;
            let mut trailing = Vec::new();
            let n = stream.read_to_end(&mut trailing).await?;
            assert_eq!(n, 0, "wrong auth MUST close with 0 response bytes, got {trailing:?}");
        }

        // 2. Auth timeout -> server closes with 0 response bytes after auth_timeout!
        {
            let mut stream = TcpStream::connect(server.address()).await?;
            let mut greeting = [0u8; SERVER_GREETING_LEN];
            stream.read_exact(&mut greeting).await?;
            let mut trailing = Vec::new();
            let n = stream.read_to_end(&mut trailing).await?;
            assert_eq!(n, 0, "auth timeout MUST close with 0 response bytes");
        }

        // 3. Valid auth succeeds on PROBE and HEALTH.
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);
        let probe = client.probe().await?;
        assert_eq!(probe.plan_hash, plan_hex);
        assert_eq!(probe.sidecar_ledgers[0].other_bytes, 0);
        let health = client.health().await?;
        assert!(health.ok);
        assert_eq!(health.asr_byte_cap, ASR_BYTE_SEMAPHORE_CAP);
        Ok(())
    }

    #[tokio::test]
    async fn no_client_half_close_succeeds_while_explicit_half_close_cancels() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let mut mock = PhaseMockHandler::basic(&plan_hex);
        let hold = Arc::new(AtomicBool::new(false));
        let hold_entered = Arc::new(Notify::new());
        mock.hold_gate = Some(Arc::clone(&hold));
        mock.hold_entered = Some(Arc::clone(&hold_entered));
        let handler = Arc::new(mock);
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            handler,
        )?;

        // 1. Standard SidecarRpcClient keeps write half OPEN -> completes cleanly!
        let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
        let pcm = vec![0.25f32; 1600];
        let resp = client
            .transcribe_asr(
                SidecarAsrRequestMeta {
                    language: Some("en".into()),
                    prompt: None,
                    temperature: 0.0,
                    max_new_tokens: None,
                    sample_count: 1600,
                    inject_prelaunch_alloc_failure: false,
                },
                &pcm,
            )
            .await?;
        assert_eq!(resp.text, "ok:1600samples");

        // 2. Deliberately calling shutdown(Write) (half-close) AFTER compute entry deterministically
        //    returns STATUS_CANCELLED!
        hold.store(true, Ordering::Release);
        let mut raw = TcpStream::connect(server.address()).await?;
        let mut greeting = [0u8; SERVER_GREETING_LEN];
        raw.read_exact(&mut greeting).await?;
        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&greeting[8..40]);
        let mac = compute_auth_mac(&secret, &plan_hash, &nonce);
        let meta = serde_json::to_vec(&SidecarAsrRequestMeta {
            language: None,
            prompt: None,
            temperature: 0.0,
            max_new_tokens: None,
            sample_count: 1600,
            inject_prelaunch_alloc_failure: false,
        })?;
        let payload_len = 4 + meta.len() + 1600 * 4;
        let mut hdr = [0u8; CLIENT_HEADER_LEN];
        hdr[0..32].copy_from_slice(&mac);
        hdr[32..34].copy_from_slice(&OP_ASR_REQ.to_le_bytes());
        hdr[34..38].copy_from_slice(&(payload_len as u32).to_le_bytes());
        raw.write_all(&hdr).await?;
        raw.write_all(&(meta.len() as u32).to_le_bytes()).await?;
        raw.write_all(&meta).await?;
        raw.flush().await?;
        let (admit_status, _) =
            SidecarRpcClient::read_response(&mut raw, Some(Duration::from_secs(5))).await?;
        assert_eq!(admit_status, STATUS_ADMITTED);
        raw.write_all(&vec![0u8; 1600 * 4]).await?;
        raw.flush().await?;
        // Wait for server compute entry (with bounded timeout so regressions never hang)
        // before half-closing so the EOF cancel is deterministic!
        if tokio::time::timeout(Duration::from_secs(5), hold_entered.notified())
            .await
            .is_err()
        {
            hold.store(false, Ordering::Release);
            panic!("timed out waiting for mock compute entry");
        }
        raw.shutdown().await?;
        let (status, _) = SidecarRpcClient::read_response(&mut raw, Some(Duration::from_secs(5))).await?;
        assert_eq!(status, STATUS_CANCELLED);
        hold.store(false, Ordering::Release);
        Ok(())
    }

    #[tokio::test]
    async fn full_byte_semaphore_57_600_000_returns_503_queue_full() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let mut mock = PhaseMockHandler::basic(&plan_hex);
        let hold = Arc::new(AtomicBool::new(true));
        mock.hold_gate = Some(Arc::clone(&hold));
        let handler = Arc::new(mock);
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            handler,
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);
        // 3 full 300 s canonical clips = 3 * 19,200,000 B = 57,600,000 B exact!
        let clip_300s = Arc::new(vec![0.0f32; 4_800_000]);
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let c = client.clone();
            let pcm = Arc::clone(&clip_300s);
            tasks.push(tokio::spawn(async move {
                c.transcribe_asr(
                    SidecarAsrRequestMeta {
                        language: None,
                        prompt: None,
                        temperature: 0.0,
                        max_new_tokens: None,
                        sample_count: 4_800_000,
                        inject_prelaunch_alloc_failure: false,
                    },
                    &pcm,
                )
                .await
            }));
        }

        // Wait until all 3 full-size clips hold the exact 57,600,000 B semaphore.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (used, count) = server.byte_semaphore().snapshot();
            if count == 3 && used == ASR_BYTE_SEMAPHORE_CAP {
                break;
            }
            assert!(Instant::now() < deadline, "semaphore did not saturate: used={used}, count={count}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 4th clip — even at maximum 300 s (19.2 MB) size — MUST fail fast with typed
        // QUEUE_FULL (503 + Retry-After: 1) via the pre-upload admission handshake (NEVER a
        // broken-pipe transport error!).
        let err = client
            .transcribe_asr(
                SidecarAsrRequestMeta {
                    language: None,
                    prompt: None,
                    temperature: 0.0,
                    max_new_tokens: None,
                    sample_count: 4_800_000,
                    inject_prelaunch_alloc_failure: false,
                },
                &clip_300s,
            )
            .await
            .unwrap_err();
        match err {
            SidecarRpcClientError::QueueFull { retry_after_secs, .. } => {
                assert_eq!(retry_after_secs, 1);
            }
            other => panic!("expected QueueFull(503) for full 300s clip, got {other:?}"),
        }

        // Release and verify all 3 succeed and semaphore returns to 0!
        hold.store(false, Ordering::Release);
        for t in tasks {
            let res = t.await??;
            assert_eq!(res.text, "ok:4800000samples");
        }
        assert_eq!(server.byte_semaphore().snapshot(), (0, 0));
        Ok(())
    }

    #[tokio::test]
    async fn all_four_cancel_phases_and_split_wire_vs_drain_observability() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();

        // Phase 1: mid-upload cancel (0 GPU calls)
        {
            let handler = Arc::new(PhaseMockHandler::basic(&plan_hex));
            let encode_calls = Arc::clone(&handler.encode_calls);
            let server = SidecarRpcServer::start(
                SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
                handler,
            )?;
            let mut raw = TcpStream::connect(server.address()).await?;
            let mut greeting = [0u8; SERVER_GREETING_LEN];
            raw.read_exact(&mut greeting).await?;
            let mut nonce = [0u8; 32];
            nonce.copy_from_slice(&greeting[8..40]);
            let mac = compute_auth_mac(&secret, &plan_hash, &nonce);
            let meta = serde_json::to_vec(&SidecarAsrRequestMeta {
                language: None,
                prompt: None,
                temperature: 0.0,
                max_new_tokens: None,
                sample_count: 16_000,
                inject_prelaunch_alloc_failure: false,
            })?;
            let payload_len = 4 + meta.len() + 16_000 * 4;
            let mut hdr = [0u8; CLIENT_HEADER_LEN];
            hdr[0..32].copy_from_slice(&mac);
            hdr[32..34].copy_from_slice(&OP_ASR_REQ.to_le_bytes());
            hdr[34..38].copy_from_slice(&(payload_len as u32).to_le_bytes());
            raw.write_all(&hdr).await?;
            raw.write_all(&(meta.len() as u32).to_le_bytes()).await?;
            raw.write_all(&meta).await?;
            raw.flush().await?;
            let (admit_status, _) =
                SidecarRpcClient::read_response(&mut raw, Some(Duration::from_secs(5))).await?;
            assert_eq!(admit_status, STATUS_ADMITTED);
            // Send only half the PCM then drop socket!
            raw.write_all(&vec![0u8; 8_000 * 4]).await?;
            raw.flush().await?;
            drop(raw);

            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().mid_upload == 0 {
                assert!(Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(encode_calls.load(Ordering::Relaxed), 0);
        }

        // Phase 2: mid-encode -> caught immediately post-encode (prefill == 0)
        {
            let mut mock = PhaseMockHandler::basic(&plan_hex);
            let entered = Arc::new(Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            mock.encode_entered = Some(Arc::clone(&entered));
            mock.encode_release = Some(Arc::clone(&release));
            let prefill_calls = Arc::clone(&mock.prefill_calls);
            let server = SidecarRpcServer::start(
                SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
                Arc::new(mock),
            )?;
            let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
            let req = tokio::spawn(async move {
                client
                    .transcribe_asr(
                        SidecarAsrRequestMeta {
                            language: None,
                            prompt: None,
                            temperature: 0.0,
                            max_new_tokens: None,
                            sample_count: 1600,
                            inject_prelaunch_alloc_failure: false,
                        },
                        &vec![0.0f32; 1600],
                    )
                    .await
            });
            if tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .is_err()
            {
                release.store(true, Ordering::Release);
                req.abort();
                panic!("timed out waiting for encode entry");
            }
            // Drop client while inside AuT encode!
            req.abort();
            tokio::time::sleep(Duration::from_millis(20)).await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().post_encode == 0 {
                assert!(Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(prefill_calls.load(Ordering::Relaxed), 0);
        }

        // Phase 3: mid-prefill -> caught immediately post-prefill (decode_steps == 0)
        {
            let mut mock = PhaseMockHandler::basic(&plan_hex);
            let entered = Arc::new(Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            mock.prefill_entered = Some(Arc::clone(&entered));
            mock.prefill_release = Some(Arc::clone(&release));
            let decode_steps = Arc::clone(&mock.decode_steps);
            let server = SidecarRpcServer::start(
                SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
                Arc::new(mock),
            )?;
            let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
            let req = tokio::spawn(async move {
                client
                    .transcribe_asr(
                        SidecarAsrRequestMeta {
                            language: None,
                            prompt: None,
                            temperature: 0.0,
                            max_new_tokens: None,
                            sample_count: 1600,
                            inject_prelaunch_alloc_failure: false,
                        },
                        &vec![0.0f32; 1600],
                    )
                    .await
            });
            if tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .is_err()
            {
                release.store(true, Ordering::Release);
                req.abort();
                panic!("timed out waiting for prefill entry");
            }
            req.abort();
            tokio::time::sleep(Duration::from_millis(20)).await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().post_prefill == 0 {
                assert!(Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(decode_steps.load(Ordering::Relaxed), 0);
        }

        // Phase 4: mid-decode -> stops before step 2 (decode_steps == 2) & reports wire vs drain metrics!
        {
            let mut mock = PhaseMockHandler::basic(&plan_hex);
            let entered = Arc::new(Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            mock.decode_step_entered = Some(Arc::clone(&entered));
            mock.decode_release = Some(Arc::clone(&release));
            let decode_steps = Arc::clone(&mock.decode_steps);
            let server = SidecarRpcServer::start(
                SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
                Arc::new(mock),
            )?;
            let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
            let req = tokio::spawn(async move {
                client
                    .transcribe_asr(
                        SidecarAsrRequestMeta {
                            language: None,
                            prompt: None,
                            temperature: 0.0,
                            max_new_tokens: None,
                            sample_count: 1600,
                            inject_prelaunch_alloc_failure: false,
                        },
                        &vec![0.0f32; 1600],
                    )
                    .await
            });
            if tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .is_err()
            {
                release.store(true, Ordering::Release);
                req.abort();
                panic!("timed out waiting for decode step entry");
            }
            req.abort();
            tokio::time::sleep(Duration::from_millis(20)).await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().mid_decode == 0 {
                assert!(Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(decode_steps.load(Ordering::Relaxed), 2);
            let health = SidecarRpcClient::new(server.address(), secret, plan_hash)
                .health()
                .await?;
            assert_eq!(health.cancel_metrics.mid_decode, 1);
            assert!(health.cancel_metrics.last_wire_detect_us > 0);
        }
        Ok(())
    }

    #[tokio::test]
    async fn injectable_prelaunch_alloc_failure_isolated_and_sticky_cuda_wakes_fatal() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let handler = Arc::new(PhaseMockHandler::basic(&plan_hex));
        let fatal_slot = Arc::clone(&handler.fatal_code);
        let trigger_sticky = Arc::clone(&handler.trigger_sticky_cuda);
        let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
        cfg.allow_fault_injection = true;
        let server = SidecarRpcServer::start(cfg, handler)?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        // 1. Pre-launch alloc failure -> Recoverable (503), zero fatal poison, next request succeeds!
        let err = client
            .transcribe_asr(
                SidecarAsrRequestMeta {
                    language: None,
                    prompt: None,
                    temperature: 0.0,
                    max_new_tokens: None,
                    sample_count: 1600,
                    inject_prelaunch_alloc_failure: true,
                },
                &vec![0.0f32; 1600],
            )
            .await
            .unwrap_err();
        assert!(matches!(err, SidecarRpcClientError::Recoverable(_)), "{err:?}");
        assert!(fatal_slot.lock().unwrap().is_none());

        let ok = client
            .transcribe_asr(
                SidecarAsrRequestMeta {
                    language: None,
                    prompt: None,
                    temperature: 0.0,
                    max_new_tokens: None,
                    sample_count: 1600,
                    inject_prelaunch_alloc_failure: false,
                },
                &vec![0.0f32; 1600],
            )
            .await?;
        assert_eq!(ok.text, "ok:1600samples");

        // 2. Sticky CUDA fault (code 700) -> immediately invokes on_fatal_cuda!
        trigger_sticky.store(true, Ordering::Release);
        let fatal_err = client
            .transcribe_asr(
                SidecarAsrRequestMeta {
                    language: None,
                    prompt: None,
                    temperature: 0.0,
                    max_new_tokens: None,
                    sample_count: 1600,
                    inject_prelaunch_alloc_failure: false,
                },
                &vec![0.0f32; 1600],
            )
            .await
            .unwrap_err();
        assert!(matches!(fatal_err, SidecarRpcClientError::FatalCuda(_)), "{fatal_err:?}");
        assert_eq!(fatal_slot.lock().unwrap().as_ref().map(|(c, _)| *c), Some(700));
        Ok(())
    }

    #[tokio::test]
    async fn stalled_upload_releases_permits_on_deadline_and_fragmented_incremental_decode_is_exact(
    ) -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let handler = Arc::new(PhaseMockHandler::basic(&plan_hex));
        let last_sum = Arc::clone(&handler.last_pcm_sum);
        let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
        cfg.upload_timeout = Duration::from_millis(150);
        let server = SidecarRpcServer::start(cfg, handler)?;

        // 1. Stalled peer sends metadata, gets STATUS_ADMITTED, sends 13 bytes of a 64 KiB clip,
        //    and holds the TCP socket open -> upload_timeout MUST abort and release byte/slot permit!
        let mut stalled = TcpStream::connect(server.address()).await?;
        let mut greeting = [0u8; SERVER_GREETING_LEN];
        stalled.read_exact(&mut greeting).await?;
        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&greeting[8..40]);
        let mac = compute_auth_mac(&secret, &plan_hash, &nonce);
        let meta = serde_json::to_vec(&SidecarAsrRequestMeta {
            language: None,
            prompt: None,
            temperature: 0.0,
            max_new_tokens: None,
            sample_count: 16_384,
            inject_prelaunch_alloc_failure: false,
        })?;
        let payload_len = 4 + meta.len() + 16_384 * 4;
        let mut hdr = [0u8; CLIENT_HEADER_LEN];
        hdr[0..32].copy_from_slice(&mac);
        hdr[32..34].copy_from_slice(&OP_ASR_REQ.to_le_bytes());
        hdr[34..38].copy_from_slice(&(payload_len as u32).to_le_bytes());
        stalled.write_all(&hdr).await?;
        stalled.write_all(&(meta.len() as u32).to_le_bytes()).await?;
        stalled.write_all(&meta).await?;
        stalled.flush().await?;
        let (admit_status, _) =
            SidecarRpcClient::read_response(&mut stalled, Some(Duration::from_secs(5))).await?;
        assert_eq!(admit_status, STATUS_ADMITTED);
        assert_eq!(server.byte_semaphore().snapshot(), (16_384 * 4, 1));
        stalled.write_all(&[0u8; 13]).await?;
        stalled.flush().await?;
        // Keep `stalled` open past upload_timeout: server MUST release permit cleanly!
        let deadline = Instant::now() + Duration::from_secs(5);
        while server.byte_semaphore().snapshot() != (0, 0) {
            assert!(Instant::now() < deadline, "stalled upload never released byte permit");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(server.cancel_metrics().snapshot().mid_upload >= 1);
        drop(stalled);

        // 2. Fragmented non-4-byte-aligned PCM upload decodes incrementally into exact f32 samples!
        let mut frag = TcpStream::connect(server.address()).await?;
        frag.read_exact(&mut greeting).await?;
        nonce.copy_from_slice(&greeting[8..40]);
        let mac2 = compute_auth_mac(&secret, &plan_hash, &nonce);
        let samples: Vec<f32> = (0..1_024).map(|i| (i as f32) * 0.001 - 0.5).collect();
        let expected_sum: f64 = samples.iter().map(|&v| f64::from(v)).sum();
        let mut raw_pcm = Vec::with_capacity(samples.len() * 4);
        for &s in &samples {
            raw_pcm.extend_from_slice(&s.to_le_bytes());
        }
        let meta2 = serde_json::to_vec(&SidecarAsrRequestMeta {
            language: Some("en".into()),
            prompt: None,
            temperature: 0.0,
            max_new_tokens: None,
            sample_count: samples.len() as u32,
            inject_prelaunch_alloc_failure: false,
        })?;
        let payload_len2 = 4 + meta2.len() + raw_pcm.len();
        hdr[0..32].copy_from_slice(&mac2);
        hdr[32..34].copy_from_slice(&OP_ASR_REQ.to_le_bytes());
        hdr[34..38].copy_from_slice(&(payload_len2 as u32).to_le_bytes());
        frag.write_all(&hdr).await?;
        frag.write_all(&(meta2.len() as u32).to_le_bytes()).await?;
        frag.write_all(&meta2).await?;
        frag.flush().await?;
        let (admit2, _) =
            SidecarRpcClient::read_response(&mut frag, Some(Duration::from_secs(5))).await?;
        assert_eq!(admit2, STATUS_ADMITTED);
        // Send in awkward 7-byte, 3-byte, and 11-byte fragments spanning f32 boundaries!
        let mut off = 0usize;
        for step in [7usize, 3, 11, 5, 13, 1, 2, 17].into_iter().cycle() {
            if off >= raw_pcm.len() {
                break;
            }
            let end = (off + step).min(raw_pcm.len());
            frag.write_all(&raw_pcm[off..end]).await?;
            off = end;
        }
        frag.flush().await?;
        let (status2, body2) =
            SidecarRpcClient::read_response(&mut frag, Some(Duration::from_secs(5))).await?;
        assert_eq!(status2, STATUS_OK);
        let parsed: SidecarAsrResponse = serde_json::from_slice(&body2)?;
        assert_eq!(parsed.text, "ok:1024samples");
        let got_sum = last_sum.lock().unwrap().expect("handler ran");
        assert!((got_sum - expected_sum).abs() < 1e-6, "got={got_sum} expected={expected_sum}");
        Ok(())
    }

    #[tokio::test]
    async fn nonfinite_pcm_in_large_multichunk_clip_returns_typed_bad_request() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let handler = Arc::new(PhaseMockHandler::basic(&plan_hex));
        let encode_calls = Arc::clone(&handler.encode_calls);
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            handler,
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        // 2 MiB clip (524,288 f32 samples = 32 x 64 KiB chunks) with NaN at sample 0
        // and Inf mid-stream: server MUST drain remaining upload before replying STATUS_BAD_REQUEST
        // so the client receives typed BadRequest instead of a broken-pipe Transport error!
        for (bad_idx, bad_val) in [(0usize, f32::NAN), (278_531usize, f32::INFINITY)] {
            let mut pcm = vec![0.125f32; 524_288];
            pcm[bad_idx] = bad_val;
            let err = client
                .transcribe_asr(
                    SidecarAsrRequestMeta {
                        language: Some("en".into()),
                        prompt: None,
                        temperature: 0.0,
                        max_new_tokens: None,
                        sample_count: pcm.len() as u32,
                        inject_prelaunch_alloc_failure: false,
                    },
                    &pcm,
                )
                .await
                .unwrap_err();
            match err {
                SidecarRpcClientError::BadRequest(msg) => {
                    assert!(msg.contains("NaN or Inf"), "unexpected BadRequest: {msg}");
                }
                other => panic!("expected typed BadRequest for large nonfinite clip, got {other:?}"),
            }
        }
        assert_eq!(encode_calls.load(Ordering::Relaxed), 0);
        assert_eq!(server.byte_semaphore().snapshot(), (0, 0));
        Ok(())
    }

    #[tokio::test]
    async fn stale_protocol_version_magic_is_rejected_at_handshake() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();

        // 1. Stale peer sending pre-bump magic ("CAFDSC02") -> client fails immediately at PROBE!
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let stale_addr = listener.local_addr()?;
        let stale_server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut greeting = [0u8; SERVER_GREETING_LEN];
                greeting[0..8].copy_from_slice(b"CAFDSC02");
                let _ = sock.write_all(&greeting).await;
            }
        });
        let client = SidecarRpcClient::new(stale_addr, secret.clone(), plan_hash);
        let err = client.probe().await.unwrap_err();
        assert!(
            matches!(err, SidecarRpcClientError::Transport(ref m) if m.contains("unexpected CAFDSC03 magic")),
            "expected immediate magic mismatch error, got {err:?}"
        );
        let _ = stale_server.await;

        // 2. Client signing auth MAC with stale "CAFDSC02" against CAFDSC03 server -> 0 bytes closed!
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(PhaseMockHandler::basic(&plan_hex)),
        )?;
        let mut raw = TcpStream::connect(server.address()).await?;
        let mut greeting = [0u8; SERVER_GREETING_LEN];
        raw.read_exact(&mut greeting).await?;
        assert_eq!(&greeting[0..8], b"CAFDSC03");
        let stale_mac = hmac_sha256(
            secret.as_bytes(),
            &[b"CAFDSC02", &plan_hash, &greeting[8..40]],
        );
        let mut hdr = [0u8; CLIENT_HEADER_LEN];
        hdr[0..32].copy_from_slice(&stale_mac);
        hdr[32..34].copy_from_slice(&OP_PROBE.to_le_bytes());
        hdr[34..38].copy_from_slice(&0u32.to_le_bytes());
        raw.write_all(&hdr).await?;
        let mut trailing = Vec::new();
        assert_eq!(raw.read_to_end(&mut trailing).await?, 0);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn probe_with_timeout_enforces_single_deadline_across_header_and_body() -> Result<()> {
        // Deterministic paused-clock verification on in-memory `tokio::io::duplex` (zero OS TCP
        // scheduling jitter under CI load!):
        //
        // 1. `read_response_until` (used by `probe_with_timeout`) enforces ONE shared absolute
        //    deadline across header + body: when the header arrives at t = 140 ms under a 220 ms
        //    deadline, the body times out at EXACTLY t = 220 ms (NOT t = 140 + 220 = 360 ms).
        {
            let (mut client_io, mut server_io) = tokio::io::duplex(256);
            let start = tokio::time::Instant::now();
            let deadline = start + Duration::from_millis(220);
            let mut read_task = tokio::spawn(async move {
                SidecarRpcClient::read_response_until(&mut client_io, Some(deadline)).await
            });

            // Deliver header at t = 140 ms (on time), then hold the body open.
            tokio::time::sleep(Duration::from_millis(140)).await;
            let mut resp_hdr = [0u8; RESPONSE_HEADER_LEN];
            resp_hdr[0..2].copy_from_slice(&STATUS_OK.to_le_bytes());
            resp_hdr[2..6].copy_from_slice(&64u32.to_le_bytes());
            server_io.write_all(&resp_hdr).await?;
            tokio::task::yield_now().await;
            assert!(
                !read_task.is_finished(),
                "read_response_until must still be parked on the body at t=140ms"
            );

            // Auto-advance resolves the body timeout at the exact shared 220 ms deadline.
            let err = (&mut read_task).await?.unwrap_err();
            let elapsed = tokio::time::Instant::now().duration_since(start);
            assert!(
                matches!(err, SidecarRpcClientError::Transport(ref m) if m.contains("response body timeout")),
                "expected response body timeout under shared deadline, got {err:?}"
            );
            assert_eq!(
                elapsed,
                Duration::from_millis(220),
                "expected exact single 220 ms deadline (not two separate timers)"
            );
            drop(server_io);
        }

        // 2. `read_response` (used by HEALTH and ASR admission responses) preserves independent
        //    per-read timeouts: a header arriving at t = 140 ms followed by a body at t = 260 ms
        //    (120 ms after the header, within its own 220 ms per-read budget) SUCCEEDS cleanly!
        {
            let (mut client_io, mut server_io) = tokio::io::duplex(256);
            let read_task = tokio::spawn(async move {
                SidecarRpcClient::read_response(&mut client_io, Some(Duration::from_millis(220)))
                    .await
            });

            tokio::time::sleep(Duration::from_millis(140)).await;
            let mut resp_hdr = [0u8; RESPONSE_HEADER_LEN];
            resp_hdr[0..2].copy_from_slice(&STATUS_QUEUE_FULL.to_le_bytes());
            resp_hdr[2..6].copy_from_slice(&8u32.to_le_bytes());
            server_io.write_all(&resp_hdr).await?;
            tokio::task::yield_now().await;

            // Body arrives 120 ms after header (total 260 ms > 220 ms, per-read 120 ms < 220 ms).
            tokio::time::sleep(Duration::from_millis(120)).await;
            server_io.write_all(b"rejected").await?;

            let (status, body) = read_task.await??;
            assert_eq!(status, STATUS_QUEUE_FULL);
            assert_eq!(body, b"rejected");
        }

        // 3. Caller-level production `probe_over_stream_with_timeout` flow (called directly by
        //    `probe_with_timeout`): slow auth (50 ms) + slow header (90 ms, t = 140 ms) MUST keep
        //    the ORIGINAL 220 ms deadline across auth, flush, header, and body — NEVER resetting
        //    the budget after auth or falling back to `read_response`!
        {
            let (secret, plan_hash, _plan_hex) = test_secret_and_hash();
            let client =
                SidecarRpcClient::new("127.0.0.1:1".parse()?, secret.clone(), plan_hash);
            let (client_io, mut server_io) = tokio::io::duplex(256);
            let start = tokio::time::Instant::now();
            let deadline = start + Duration::from_millis(220);
            let mut probe_task = tokio::spawn(async move {
                client
                    .probe_over_stream_with_timeout(client_io, deadline)
                    .await
            });

            // Deliver greeting at t = 50 ms and consume the authenticated client header.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let mut greeting = [0u8; SERVER_GREETING_LEN];
            greeting[0..8].copy_from_slice(SIDECAR_RPC_MAGIC);
            greeting[8..40].copy_from_slice(&[0x33; 32]);
            server_io.write_all(&greeting).await?;
            let mut client_hdr = [0u8; CLIENT_HEADER_LEN];
            server_io.read_exact(&mut client_hdr).await?;
            assert_eq!(
                &client_hdr[0..32],
                &compute_auth_mac(&secret, &plan_hash, &[0x33; 32])
            );

            // Deliver 6-byte PROBE response header at t = 140 ms (90 ms after auth), then stall body.
            tokio::time::sleep(Duration::from_millis(90)).await;
            let mut resp_hdr = [0u8; RESPONSE_HEADER_LEN];
            resp_hdr[0..2].copy_from_slice(&STATUS_OK.to_le_bytes());
            resp_hdr[2..6].copy_from_slice(&64u32.to_le_bytes());
            server_io.write_all(&resp_hdr).await?;
            tokio::task::yield_now().await;
            assert!(
                !probe_task.is_finished(),
                "probe_over_stream_with_timeout must still be parked on body at t=140ms"
            );

            // Auto-advance expires the body read at the EXACT original t = 220 ms deadline.
            let err = (&mut probe_task).await?.unwrap_err();
            let elapsed = tokio::time::Instant::now().duration_since(start);
            assert!(
                matches!(err, SidecarRpcClientError::Transport(ref m) if m.contains("response body timeout")),
                "expected response body timeout from production probe flow, got {err:?}"
            );
            assert_eq!(
                elapsed,
                Duration::from_millis(220),
                "probe_over_stream_with_timeout must enforce the original 220 ms deadline across auth+header+body"
            );
            drop(server_io);
        }

        // 4. Caller-level flush timeout: wrap DuplexStream so `poll_flush` stays Pending and
        //    verify `probe_over_stream_with_timeout` returns the PROBE flush timeout at the
        //    EXACT original 220 ms deadline!
        {
            struct PendingFlushStream<S>(S);

            impl<S: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for PendingFlushStream<S> {
                fn poll_read(
                    mut self: std::pin::Pin<&mut Self>,
                    cx: &mut std::task::Context<'_>,
                    buf: &mut tokio::io::ReadBuf<'_>,
                ) -> std::task::Poll<std::io::Result<()>> {
                    std::pin::Pin::new(&mut self.0).poll_read(cx, buf)
                }
            }

            impl<S: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for PendingFlushStream<S> {
                fn poll_write(
                    mut self: std::pin::Pin<&mut Self>,
                    cx: &mut std::task::Context<'_>,
                    buf: &[u8],
                ) -> std::task::Poll<std::io::Result<usize>> {
                    std::pin::Pin::new(&mut self.0).poll_write(cx, buf)
                }

                fn poll_flush(
                    self: std::pin::Pin<&mut Self>,
                    _cx: &mut std::task::Context<'_>,
                ) -> std::task::Poll<std::io::Result<()>> {
                    std::task::Poll::Pending
                }

                fn poll_shutdown(
                    mut self: std::pin::Pin<&mut Self>,
                    cx: &mut std::task::Context<'_>,
                ) -> std::task::Poll<std::io::Result<()>> {
                    std::pin::Pin::new(&mut self.0).poll_shutdown(cx)
                }
            }

            let (secret, plan_hash, _plan_hex) = test_secret_and_hash();
            let client =
                SidecarRpcClient::new("127.0.0.1:1".parse()?, secret.clone(), plan_hash);
            let (client_io, mut server_io) = tokio::io::duplex(256);
            let start = tokio::time::Instant::now();
            let deadline = start + Duration::from_millis(220);
            let mut probe_task = tokio::spawn(async move {
                client
                    .probe_over_stream_with_timeout(PendingFlushStream(client_io), deadline)
                    .await
            });

            // Complete auth at t = 50 ms so flush hangs until the original 220 ms deadline.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let mut greeting = [0u8; SERVER_GREETING_LEN];
            greeting[0..8].copy_from_slice(SIDECAR_RPC_MAGIC);
            greeting[8..40].copy_from_slice(&[0x44; 32]);
            server_io.write_all(&greeting).await?;
            let mut client_hdr = [0u8; CLIENT_HEADER_LEN];
            server_io.read_exact(&mut client_hdr).await?;
            tokio::task::yield_now().await;
            assert!(
                !probe_task.is_finished(),
                "probe_over_stream_with_timeout must still be parked on flush at t=50ms"
            );

            let err = (&mut probe_task).await?.unwrap_err();
            let elapsed = tokio::time::Instant::now().duration_since(start);
            assert!(
                matches!(err, SidecarRpcClientError::Transport(ref m) if m.contains("PROBE flush timeout")),
                "expected PROBE flush timeout under original deadline, got {err:?}"
            );
            assert_eq!(
                elapsed,
                Duration::from_millis(220),
                "PROBE flush timeout must expire at exact original 220 ms deadline"
            );
            drop(server_io);
        }
        Ok(())
    }
}
