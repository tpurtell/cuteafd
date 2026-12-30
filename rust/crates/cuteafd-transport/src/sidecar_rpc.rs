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

use std::collections::HashMap;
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
use tokio::sync::{oneshot, Notify, Semaphore};

use crate::worker_selection::PreweightMemorySample;

/// 8-byte wire magic for `CAFDSC03`.
pub const SIDECAR_RPC_MAGIC: &[u8; 8] = b"CAFDSC03";

/// Default server auth header timeout (RFC §4.2: 2 seconds).
pub const DEFAULT_AUTH_TIMEOUT: Duration = Duration::from_secs(2);

/// Default server upload deadline across the entire metadata + PCM upload (`OP_ASR_REQ`).
/// Ensures stalled peers release byte & slot permits promptly instead of exhausting capacity.
pub const DEFAULT_UPLOAD_TIMEOUT: Duration = Duration::from_secs(15);

/// Default server write timeout per response/chunk frame so a stalled reader cannot pin
/// execution permits indefinitely.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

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

/// Maximum JSON request payload size for `OP_TTS_SYNTH_REQ` (32 KiB).
/// Worst-case valid 4,096-character text (`TTS_MAX_INPUT_CHARS`) expands to at most
/// `4,096 * 6 = 24,576 B` under JSON `\uXXXX` escaping (or `16,384 B` for 4-byte UTF-8),
/// leaving >8 KiB for request metadata fields while still strictly enforcing the
/// 4,096-character text limit in `validate_tts_request`.
pub const TTS_MAX_REQUEST_BYTES: usize = 32 * 1024;

/// Maximum JSON payload size for `OP_TTS_CANCEL` (1 KiB).
pub const TTS_MAX_CANCEL_BYTES: usize = 1024;

/// Maximum Unicode scalar character count accepted by `OP_TTS_SYNTH_REQ`.
pub const TTS_MAX_INPUT_CHARS: usize = 4_096;

/// Exact concurrent TTS request cap (`1` active + `15` queued, matching `TTS_RPC_BUFFER_BYTES`).
pub const TTS_MAX_INFLIGHT_REQUESTS: usize = 16;

/// Maximum raw 24 kHz mono PCM16 bytes per streaming `STATUS_TTS_CHUNK` frame (8 MiB staging cap).
pub const TTS_MAX_CHUNK_PCM_BYTES: usize = 8 * 1024 * 1024;

/// Canonical 24 kHz output sample rate for `Qwen3-TTS-0.6B`.
pub const TTS_PCM_SAMPLE_RATE: u32 = 24_000;

/// Bounded in-flight chunk channel capacity between Spark TTS compute and TCP writer.
const TTS_STREAM_CHANNEL_CAP: usize = 8;

/// RPC operation codes (`op: u16 LE`).
pub const OP_PROBE: u16 = 1;
pub const OP_HEALTH: u16 = 2;
pub const OP_ASR_REQ: u16 = 3;
pub const OP_TTS_SYNTH_REQ: u16 = 4;
pub const OP_TTS_CANCEL: u16 = 5;

/// RPC response status codes (`status: u16 LE`).
pub const STATUS_OK: u16 = 0;
/// Intermediate admission acknowledgement sent after validating request metadata and
/// acquiring the Spark queue/byte permit, BEFORE PCM upload (ASR) or audio streaming (TTS).
pub const STATUS_ADMITTED: u16 = 100;
/// Streaming TTS incremental PCM16 chunk frame (`[meta_len: u32 LE][SidecarTtsChunkMeta JSON][s16le PCM]`).
pub const STATUS_TTS_CHUNK: u16 = 101;
/// Streaming TTS final completion frame (`SidecarTtsDoneResponse` JSON).
pub const STATUS_TTS_DONE: u16 = 102;
pub const STATUS_BAD_REQUEST: u16 = 400;
pub const STATUS_CANCELLED: u16 = 499;
pub const STATUS_QUEUE_FULL: u16 = 503;
pub const STATUS_RECOVERABLE_ERROR: u16 = 504;
pub const STATUS_FATAL_CUDA: u16 = 599;

/// Protocol frame aliases for streaming TTS responses.
pub const OP_TTS_CHUNK: u16 = STATUS_TTS_CHUNK;
pub const OP_TTS_DONE: u16 = STATUS_TTS_DONE;
pub const OP_TTS_ERROR: u16 = STATUS_RECOVERABLE_ERROR;

const SERVER_GREETING_LEN: usize = 8 + 32;
const CLIENT_HEADER_LEN: usize = 32 + 2 + 4;
const RESPONSE_HEADER_LEN: usize = 2 + 4;
const MAX_RESPONSE_PAYLOAD_BYTES: usize = 16 << 20;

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

/// Phase at which a streaming TTS RPC request was cooperatively cancelled (`#1290` PR 2b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsCancelPhase {
    /// Cancelled while queued awaiting the single active Spark GPU TTS execution slot (0 GPU calls).
    Queued,
    /// Cancelled after acquiring the execution slot / during tokenization before Talker prefill.
    PreSynthesize,
    /// Cancelled mid-piece at a `#1314` bounded frame-group checkpoint inside native CUDA synthesis.
    MidPiece,
    /// Cancelled cleanly between pieces of a multi-piece utterance.
    BetweenPieces,
}

/// Thread-safe TTS cooperative cancellation observability recording wire-cancel detection
/// separately from compute drain latency.
#[derive(Debug, Default)]
pub struct SidecarTtsCancelMetrics {
    pub queued: AtomicU64,
    pub pre_synthesize: AtomicU64,
    pub mid_piece: AtomicU64,
    pub between_pieces: AtomicU64,
    pub last_wire_detect_us: AtomicU64,
    pub max_wire_detect_us: AtomicU64,
    pub last_compute_drain_us: AtomicU64,
    pub max_compute_drain_us: AtomicU64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarTtsCancelMetricsSnapshot {
    pub queued: u64,
    pub pre_synthesize: u64,
    pub mid_piece: u64,
    pub between_pieces: u64,
    pub last_wire_detect_us: u64,
    pub max_wire_detect_us: u64,
    pub last_compute_drain_us: u64,
    pub max_compute_drain_us: u64,
}

impl SidecarTtsCancelMetrics {
    pub fn record(&self, phase: TtsCancelPhase, wire_detect_us: u64, compute_drain_us: u64) {
        match phase {
            TtsCancelPhase::Queued => self.queued.fetch_add(1, Ordering::Relaxed),
            TtsCancelPhase::PreSynthesize => self.pre_synthesize.fetch_add(1, Ordering::Relaxed),
            TtsCancelPhase::MidPiece => self.mid_piece.fetch_add(1, Ordering::Relaxed),
            TtsCancelPhase::BetweenPieces => self.between_pieces.fetch_add(1, Ordering::Relaxed),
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

    pub fn snapshot(&self) -> SidecarTtsCancelMetricsSnapshot {
        SidecarTtsCancelMetricsSnapshot {
            queued: self.queued.load(Ordering::Relaxed),
            pre_synthesize: self.pre_synthesize.load(Ordering::Relaxed),
            mid_piece: self.mid_piece.load(Ordering::Relaxed),
            between_pieces: self.between_pieces.load(Ordering::Relaxed),
            last_wire_detect_us: self.last_wire_detect_us.load(Ordering::Relaxed),
            max_wire_detect_us: self.max_wire_detect_us.load(Ordering::Relaxed),
            last_compute_drain_us: self.last_compute_drain_us.load(Ordering::Relaxed),
            max_compute_drain_us: self.max_compute_drain_us.load(Ordering::Relaxed),
        }
    }
}

/// Model metadata reported in `PROBE` and `HEALTH`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarModelMetadata {
    pub kind: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub pool_tokens: u64,
    pub max_new_tokens: usize,
    pub tied_weights: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voices: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prefill_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_talker_positions: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_decode_frames: Option<u32>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_cancel_metrics: Option<SidecarTtsCancelMetricsSnapshot>,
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
    pub active_tts_requests: usize,
    #[serde(default)]
    pub queued_tts_requests: usize,
    #[serde(default)]
    pub tts_inflight_cap: usize,
    #[serde(default)]
    pub cancel_metrics: SidecarCancelMetricsSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_cancel_metrics: Option<SidecarTtsCancelMetricsSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<SidecarModelMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecar_ledgers: Vec<SidecarLedgerReport>,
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

fn default_true_bool() -> bool {
    true
}

/// Bounded validated synthesis request for `OP_TTS_SYNTH_REQ`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarTtsRequest {
    /// Unique per-request ID enabling cooperative cancellation via `OP_TTS_CANCEL`.
    pub request_id: String,
    /// Input text to synthesize (1..=4096 Unicode scalar chars).
    pub text: String,
    /// Optional speaker name or OpenAI voice alias.
    #[serde(default)]
    pub voice: Option<String>,
    /// Optional language/dialect name.
    #[serde(default)]
    pub language: Option<String>,
    /// Optional instructions (non-empty fails closed with HTTP 400 on CustomVoice 0.6B).
    #[serde(default)]
    pub instructions: Option<String>,
    /// `true` for sentence-level incremental streaming (`pcm`/`g711`/`realtime`),
    /// `false` for buffered paragraph piece splitting (`wav`/compressed).
    #[serde(default)]
    pub stream: bool,
    /// Optional piece character cap override (`None` uses worker default).
    #[serde(default)]
    pub max_piece_chars: Option<usize>,
    /// Deterministic utterance seed (`0` lets the worker assign a monotonic seed).
    #[serde(default)]
    pub utterance_seed: u64,
    /// Starting piece index offset (for multi-sentence `/v1/realtime` streams).
    #[serde(default)]
    pub piece_index_offset: usize,
    /// Optional relative deadline in milliseconds (`0` = no server-side deadline).
    #[serde(default)]
    pub deadline_ms: u64,
    /// Whether completion increments the worker utterance counter.
    #[serde(default = "default_true_bool")]
    pub count_utterance: bool,
    /// Qualification-only recoverable fault injection flag (ignored unless server allows it).
    #[serde(default)]
    pub inject_prelaunch_alloc_failure: bool,
}

/// Metadata JSON prefixed onto each `STATUS_TTS_CHUNK` streaming frame ahead of raw s16le PCM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarTtsChunkMeta {
    pub sample_rate: u32,
    pub codec_frames: u64,
    pub text_tokens: u64,
    pub hit_max_frames: bool,
    pub piece_index: u32,
    pub chunk_index: u32,
}

/// Incremental 24 kHz mono PCM16 chunk yielded by the Spark TTS worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarTtsStreamChunk {
    pub meta: SidecarTtsChunkMeta,
    pub pcm_i16: Vec<i16>,
}

/// Terminal completion payload for `STATUS_TTS_DONE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarTtsDoneResponse {
    pub request_id: String,
    pub sample_rate: u32,
    pub total_frames: u64,
    pub total_samples: u64,
    pub text_tokens: u64,
    pub pieces: u32,
    pub hit_max_frames: bool,
    pub speaker: String,
    pub language: String,
    #[serde(default)]
    pub queue_wait_ms: f64,
    #[serde(default)]
    pub first_chunk_ms: f64,
    #[serde(default)]
    pub synth_ms: f64,
}

/// Request payload for `OP_TTS_CANCEL`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarTtsCancelRequest {
    pub request_id: String,
}

/// Response payload for `OP_TTS_CANCEL`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarTtsCancelResponse {
    pub request_id: String,
    pub found: bool,
    pub already_cancelled: bool,
}

/// Structured JSON error payload for non-OK RPC status responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarRpcErrorBody {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_secs: Option<u64>,
}

/// Execution error returned by the Spark worker's TTS compute handler.
#[derive(Debug, Clone)]
pub enum SidecarTtsExecutionError {
    /// Client validation error (HTTP 400, non-fault): bad voice, language, input, instructions.
    BadRequest {
        param: Option<String>,
        message: String,
    },
    /// Cooperative cancellation completed cleanly at a named phase boundary (non-fault).
    Cancelled(TtsCancelPhase),
    /// Recoverable error (HTTP 503): pre-launch alloc failure, caught panic, timeout.
    /// Does NOT poison the Spark worker or shared CUDA context.
    Recoverable(String),
    /// Sticky CUDA context fault (`700, 709, 710, 714-719`): worker MUST exit fatally.
    FatalCuda { code: i32, message: String },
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
    #[error("bad sidecar request: {0}")]
    BadRequest(String),
    #[error("bad sidecar request ({param:?}): {message}")]
    BadRequestParam {
        param: Option<String>,
        message: String,
    },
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
/// Supports ASR-only, TTS-only, or co-hosted ASR + TTS on one multiplexed listener.
pub trait SidecarRpcHandler: Send + Sync + 'static {
    fn probe(&self) -> Result<SidecarProbeResponse>;
    fn health(&self) -> SidecarHealthResponse;
    fn transcribe_pcm(
        &self,
        _meta: SidecarAsrRequestMeta,
        _pcm_16k: Vec<f32>,
        _cancelled: Arc<AtomicBool>,
    ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
        Err(SidecarAsrExecutionError::BadRequest(
            "qwen3-asr is not hosted on this Spark sidecar worker".into(),
        ))
    }
    fn synthesize_tts(
        &self,
        _req: SidecarTtsRequest,
        _cancelled: Arc<AtomicBool>,
        _emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
    ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
        Err(SidecarTtsExecutionError::BadRequest {
            param: Some("model".into()),
            message: "qwen3-tts is not hosted on this Spark sidecar worker".into(),
        })
    }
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
    pub write_timeout: Duration,
    pub asr_byte_cap: usize,
    pub asr_max_inflight: usize,
    pub tts_max_inflight: usize,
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
            write_timeout: DEFAULT_WRITE_TIMEOUT,
            asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
            asr_max_inflight: ASR_MAX_INFLIGHT_REQUESTS,
            tts_max_inflight: TTS_MAX_INFLIGHT_REQUESTS,
            allow_fault_injection,
        }
    }
}

struct ActiveTtsEntry {
    cancelled: Arc<AtomicBool>,
    cancel_detected_at: Arc<Mutex<Option<Instant>>>,
    cancel_notify: Arc<Notify>,
}

struct ServerShared<H: SidecarRpcHandler> {
    secret: SidecarAuthSecret,
    plan_hash: [u8; 32],
    auth_timeout: Duration,
    upload_timeout: Duration,
    write_timeout: Duration,
    allow_fault_injection: bool,
    asr_sem: Arc<AsrByteSemaphore>,
    /// Single active GPU execution permit (`1` active; up to `2` waiting inside `asr_sem`).
    asr_exec_gate: Arc<Semaphore>,
    active_asr: AtomicUsize,
    cancel_metrics: Arc<SidecarCancelMetrics>,
    /// Bounded TTS queue semaphore (`1` active + up to `tts_max_inflight - 1` queued).
    tts_queue_sem: Arc<Semaphore>,
    tts_inflight_cap: usize,
    /// Single active GPU execution permit for TTS (`1` active at a time on Spark GPU).
    tts_exec_gate: Arc<Semaphore>,
    active_tts: AtomicUsize,
    queued_tts: AtomicUsize,
    active_tts_requests: Mutex<HashMap<String, ActiveTtsEntry>>,
    tts_cancel_metrics: Arc<SidecarTtsCancelMetrics>,
    handler: Arc<H>,
}

/// Running `CAFDSC03` TCP RPC server backed by a dedicated lightweight Tokio runtime.
pub struct SidecarRpcServer {
    address: SocketAddr,
    cancel_metrics: Arc<SidecarCancelMetrics>,
    tts_cancel_metrics: Arc<SidecarTtsCancelMetrics>,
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
        let tts_cancel_metrics = Arc::new(SidecarTtsCancelMetrics::default());
        let tts_inflight_cap = config.tts_max_inflight.max(1);
        let shared = Arc::new(ServerShared {
            secret: config.secret,
            plan_hash: config.plan_hash,
            auth_timeout: config.auth_timeout,
            upload_timeout: config.upload_timeout,
            write_timeout: config.write_timeout,
            allow_fault_injection: config.allow_fault_injection,
            asr_sem: Arc::clone(&asr_sem),
            asr_exec_gate: Arc::new(Semaphore::new(1)),
            active_asr: AtomicUsize::new(0),
            cancel_metrics: Arc::clone(&cancel_metrics),
            tts_queue_sem: Arc::new(Semaphore::new(tts_inflight_cap)),
            tts_inflight_cap,
            tts_exec_gate: Arc::new(Semaphore::new(1)),
            active_tts: AtomicUsize::new(0),
            queued_tts: AtomicUsize::new(0),
            active_tts_requests: Mutex::new(HashMap::new()),
            tts_cancel_metrics: Arc::clone(&tts_cancel_metrics),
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
            tts_cancel_metrics,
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

    pub fn tts_cancel_metrics(&self) -> Arc<SidecarTtsCancelMetrics> {
        Arc::clone(&self.tts_cancel_metrics)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteAbort {
    /// Cancellation fired before any byte of this frame was written to the socket;
    /// stream framing remains 100% intact so a clean `STATUS_CANCELLED` can still follow.
    CancelledClean,
    /// Cancellation, timeout, or I/O error fired mid-frame (or after socket write timeout);
    /// caller MUST shut down the write half immediately so partial framing cannot corrupt.
    Poisoned,
}

async fn write_response_frame_bounded(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    payload: &[u8],
    write_timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> std::result::Result<(), WriteAbort> {
    if cancelled.load(Ordering::Acquire) {
        return Err(WriteAbort::CancelledClean);
    }
    let mut frame = Vec::with_capacity(RESPONSE_HEADER_LEN + payload.len());
    frame.extend_from_slice(&status.to_le_bytes());
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(payload);

    let deadline = tokio::time::Instant::now() + write_timeout;
    let mut written = 0usize;
    while written < frame.len() {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if cancelled.load(Ordering::Acquire) {
            return Err(if written == 0 {
                WriteAbort::CancelledClean
            } else {
                WriteAbort::Poisoned
            });
        }
        tokio::select! {
            biased;
            _ = &mut notified => {
                return Err(if written == 0 {
                    WriteAbort::CancelledClean
                } else {
                    WriteAbort::Poisoned
                });
            }
            _ = tokio::time::sleep_until(deadline) => {
                return Err(WriteAbort::Poisoned);
            }
            res = writer.write(&frame[written..]) => {
                match res {
                    Ok(0) | Err(_) => return Err(WriteAbort::Poisoned),
                    Ok(n) => written += n,
                }
            }
        }
    }
    let notified = cancel_notify.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    tokio::select! {
        biased;
        res = writer.flush() => res.map_err(|_| WriteAbort::Poisoned),
        _ = &mut notified => Err(WriteAbort::Poisoned),
        _ = tokio::time::sleep_until(deadline) => Err(WriteAbort::Poisoned),
    }
}

async fn write_response_frame_timeout(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    payload: &[u8],
    write_timeout: Duration,
) -> bool {
    tokio::time::timeout(write_timeout, write_response_frame(writer, status, payload))
        .await
        .ok()
        .and_then(|r| r.ok())
        .is_some()
}

async fn write_error_frame_with_param_timeout(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    code: &str,
    param: Option<String>,
    message: impl Into<String>,
    retry_after_secs: Option<u64>,
    write_timeout: Duration,
) {
    let body = SidecarRpcErrorBody {
        code: code.to_owned(),
        message: message.into(),
        param,
        retry_after_secs,
    };
    if let Ok(bytes) = serde_json::to_vec(&body) {
        let _ = write_response_frame_timeout(writer, status, &bytes, write_timeout).await;
    }
}

async fn write_error_frame_timeout(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    code: &str,
    message: impl Into<String>,
    retry_after_secs: Option<u64>,
    write_timeout: Duration,
) {
    write_error_frame_with_param_timeout(
        writer,
        status,
        code,
        None,
        message,
        retry_after_secs,
        write_timeout,
    )
    .await;
}

async fn write_error_frame_with_param(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    code: &str,
    param: Option<String>,
    message: impl Into<String>,
    retry_after_secs: Option<u64>,
) {
    let body = SidecarRpcErrorBody {
        code: code.to_owned(),
        message: message.into(),
        param,
        retry_after_secs,
    };
    if let Ok(bytes) = serde_json::to_vec(&body) {
        let _ = write_response_frame(writer, status, &bytes).await;
    }
}

async fn write_error_frame(
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    status: u16,
    code: &str,
    message: impl Into<String>,
    retry_after_secs: Option<u64>,
) {
    write_error_frame_with_param(writer, status, code, None, message, retry_after_secs).await;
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
                    resp.tts_cancel_metrics = Some(shared.tts_cancel_metrics.snapshot());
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
            health.active_tts_requests = shared.active_tts.load(Ordering::Relaxed);
            health.queued_tts_requests = shared.queued_tts.load(Ordering::Relaxed);
            health.tts_inflight_cap = shared.tts_inflight_cap;
            health.cancel_metrics = shared.cancel_metrics.snapshot();
            health.tts_cancel_metrics = Some(shared.tts_cancel_metrics.snapshot());
            if let Ok(bytes) = serde_json::to_vec(&health) {
                let _ = write_response_frame(&mut writer, STATUS_OK, &bytes).await;
            }
        }
        OP_ASR_REQ => {
            handle_asr_request(reader, &mut writer, payload_len, &shared).await;
        }
        OP_TTS_SYNTH_REQ => {
            handle_tts_synth_request(reader, &mut writer, payload_len, &shared).await;
        }
        OP_TTS_CANCEL => {
            handle_tts_cancel_request(reader, &mut writer, payload_len, &shared).await;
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

struct ActiveTtsGuard<H: SidecarRpcHandler> {
    shared: Arc<ServerShared<H>>,
    request_id: String,
}

impl<H: SidecarRpcHandler> Drop for ActiveTtsGuard<H> {
    fn drop(&mut self) {
        self.shared
            .active_tts_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.request_id);
        self.shared.queued_tts.fetch_sub(1, Ordering::Relaxed);
    }
}

fn validate_tts_request(req: &SidecarTtsRequest) -> std::result::Result<(), (&'static str, String)> {
    if req.request_id.trim().is_empty() || req.request_id.len() > 128 {
        return Err((
            "request_id",
            "TTS request_id must be 1..=128 non-empty bytes".into(),
        ));
    }
    if req.text.trim().is_empty() {
        return Err((
            "input",
            "input text must not be empty or whitespace-only".into(),
        ));
    }
    let chars = req.text.chars().count();
    if chars > TTS_MAX_INPUT_CHARS {
        return Err((
            "input",
            format!(
                "input exceeds maximum length of {TTS_MAX_INPUT_CHARS} characters (got {chars})"
            ),
        ));
    }
    if req
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err((
            "instructions",
            "instructions is unsupported on Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
        ));
    }
    if let Some(max_chars) = req.max_piece_chars {
        if max_chars == 0 || max_chars > TTS_MAX_INPUT_CHARS {
            return Err((
                "max_piece_chars",
                format!("max_piece_chars must be in 1..={TTS_MAX_INPUT_CHARS} (got {max_chars})"),
            ));
        }
    }
    if req.deadline_ms > 3_600_000 {
        return Err((
            "deadline_ms",
            format!("deadline_ms {} exceeds 3,600,000 ms bound", req.deadline_ms),
        ));
    }
    Ok(())
}

fn encode_tts_chunk_payload(chunk: &SidecarTtsStreamChunk) -> Result<Vec<u8>> {
    let pcm_bytes_len = chunk
        .pcm_i16
        .len()
        .checked_mul(2)
        .context("TTS chunk PCM byte length overflow")?;
    ensure!(
        pcm_bytes_len <= TTS_MAX_CHUNK_PCM_BYTES,
        "TTS chunk PCM length {pcm_bytes_len} B exceeds {TTS_MAX_CHUNK_PCM_BYTES} B staging cap"
    );
    let meta_bytes = serde_json::to_vec(&chunk.meta).context("encoding SidecarTtsChunkMeta")?;
    let mut payload = Vec::with_capacity(4 + meta_bytes.len() + pcm_bytes_len);
    payload.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    payload.extend_from_slice(&meta_bytes);
    for &sample in &chunk.pcm_i16 {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(payload)
}

fn decode_tts_chunk_payload(
    payload: &[u8],
) -> std::result::Result<SidecarTtsStreamChunk, SidecarRpcClientError> {
    if payload.len() < 4 {
        return Err(SidecarRpcClientError::Transport(
            "STATUS_TTS_CHUNK payload truncated before meta_len".into(),
        ));
    }
    let meta_len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if meta_len == 0 || 4 + meta_len > payload.len() {
        return Err(SidecarRpcClientError::Transport(format!(
            "invalid STATUS_TTS_CHUNK meta_len {meta_len} (payload {} B)",
            payload.len()
        )));
    }
    let meta: SidecarTtsChunkMeta = serde_json::from_slice(&payload[4..4 + meta_len]).map_err(|e| {
        SidecarRpcClientError::Transport(format!("decoding SidecarTtsChunkMeta JSON: {e}"))
    })?;
    let pcm_bytes = &payload[4 + meta_len..];
    if pcm_bytes.len() % 2 != 0 || pcm_bytes.len() > TTS_MAX_CHUNK_PCM_BYTES {
        return Err(SidecarRpcClientError::Transport(format!(
            "invalid STATUS_TTS_CHUNK PCM byte length {}",
            pcm_bytes.len()
        )));
    }
    let mut pcm_i16 = Vec::with_capacity(pcm_bytes.len() / 2);
    for pair in pcm_bytes.chunks_exact(2) {
        pcm_i16.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok(SidecarTtsStreamChunk { meta, pcm_i16 })
}

async fn handle_tts_cancel_request<H: SidecarRpcHandler>(
    mut reader: tokio::net::tcp::OwnedReadHalf,
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    payload_len: usize,
    shared: &Arc<ServerShared<H>>,
) {
    if payload_len == 0 || payload_len > TTS_MAX_CANCEL_BYTES {
        write_error_frame_with_param(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_payload",
            Some("request_id".into()),
            format!("TTS_CANCEL payload length {payload_len} out of bounds (1..={TTS_MAX_CANCEL_BYTES})"),
            None,
        )
        .await;
        return;
    }
    let mut body = vec![0u8; payload_len];
    if tokio::time::timeout(shared.upload_timeout, reader.read_exact(&mut body))
        .await
        .ok()
        .and_then(|r| r.ok())
        .is_none()
    {
        return;
    }
    let req: SidecarTtsCancelRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(err) => {
            write_error_frame_with_param(
                writer,
                STATUS_BAD_REQUEST,
                "invalid_cancel_json",
                Some("request_id".into()),
                format!("malformed TTS_CANCEL JSON: {err}"),
                None,
            )
            .await;
            return;
        }
    };
    if req.request_id.trim().is_empty() || req.request_id.len() > 128 {
        write_error_frame_with_param(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_request_id",
            Some("request_id".into()),
            "TTS_CANCEL request_id must be 1..=128 non-empty bytes",
            None,
        )
        .await;
        return;
    }
    let (found, already_cancelled) = {
        let map = shared
            .active_tts_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&req.request_id) {
            let now = Instant::now();
            let mut det = entry
                .cancel_detected_at
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if det.is_none() {
                *det = Some(now);
            }
            drop(det);
            let prev = entry.cancelled.swap(true, Ordering::AcqRel);
            entry.cancel_notify.notify_waiters();
            (true, prev)
        } else {
            (false, false)
        }
    };
    let resp = SidecarTtsCancelResponse {
        request_id: req.request_id,
        found,
        already_cancelled,
    };
    if let Ok(bytes) = serde_json::to_vec(&resp) {
        let _ = write_response_frame(writer, STATUS_OK, &bytes).await;
    }
}

async fn handle_tts_synth_request<H: SidecarRpcHandler>(
    mut reader: tokio::net::tcp::OwnedReadHalf,
    writer: &mut tokio::net::tcp::OwnedWriteHalf,
    payload_len: usize,
    shared: &Arc<ServerShared<H>>,
) {
    let upload_deadline = tokio::time::Instant::now() + shared.upload_timeout;
    if payload_len == 0 || payload_len > TTS_MAX_REQUEST_BYTES {
        write_error_frame_with_param(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_payload",
            Some("input".into()),
            format!("TTS_SYNTH_REQ payload length {payload_len} out of bounds (1..={TTS_MAX_REQUEST_BYTES})"),
            None,
        )
        .await;
        return;
    }
    let mut req_bytes = vec![0u8; payload_len];
    if tokio::time::timeout_at(upload_deadline, reader.read_exact(&mut req_bytes))
        .await
        .ok()
        .and_then(|r| r.ok())
        .is_none()
    {
        return;
    }
    let mut req: SidecarTtsRequest = match serde_json::from_slice(&req_bytes) {
        Ok(r) => r,
        Err(err) => {
            write_error_frame_with_param(
                writer,
                STATUS_BAD_REQUEST,
                "invalid_request_json",
                None,
                format!("malformed TTS_SYNTH_REQ JSON: {err}"),
                None,
            )
            .await;
            return;
        }
    };
    if let Err((param, msg)) = validate_tts_request(&req) {
        write_error_frame_with_param(
            writer,
            STATUS_BAD_REQUEST,
            "invalid_request",
            Some(param.to_owned()),
            msg,
            None,
        )
        .await;
        return;
    }
    if !shared.allow_fault_injection {
        req.inject_prelaunch_alloc_failure = false;
    }

    // Acquire bounded TTS queue permit (1 active + up to 15 queued) BEFORE admitting.
    let _queue_permit = match shared.tts_queue_sem.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            write_error_frame(
                writer,
                STATUS_QUEUE_FULL,
                "queue_full",
                format!(
                    "Spark TTS queue full (max {} concurrent requests)",
                    shared.tts_inflight_cap
                ),
                Some(1),
            )
            .await;
            return;
        }
    };

    let request_enqueued_at = Instant::now();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancel_detected_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let cancel_notify = Arc::new(Notify::new());
    let req_id = req.request_id.clone();

    let duplicate = {
        let mut map = shared
            .active_tts_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&req_id) {
            true
        } else {
            map.insert(
                req_id.clone(),
                ActiveTtsEntry {
                    cancelled: Arc::clone(&cancelled),
                    cancel_detected_at: Arc::clone(&cancel_detected_at),
                    cancel_notify: Arc::clone(&cancel_notify),
                },
            );
            false
        }
    };
    if duplicate {
        write_error_frame_with_param(
            writer,
            STATUS_BAD_REQUEST,
            "duplicate_request_id",
            Some("request_id".into()),
            format!("TTS request_id {:?} is already in flight", req_id),
            None,
        )
        .await;
        return;
    }
    shared.queued_tts.fetch_add(1, Ordering::Relaxed);
    let _active_guard = ActiveTtsGuard {
        shared: Arc::clone(shared),
        request_id: req_id.clone(),
    };

    // Confirm admission BEFORE queuing/streaming audio chunks.
    if tokio::time::timeout_at(
        upload_deadline,
        write_response_frame(writer, STATUS_ADMITTED, &[]),
    )
    .await
    .ok()
    .and_then(|r| r.ok())
    .is_none()
    {
        return;
    }

    // Spawn per-connection EOF/FIN/RST cancel watcher (wired to the exact same cancel flag
    // and cancel_notify as explicit `OP_TTS_CANCEL`).
    let (watcher_stop_tx, mut watcher_stop_rx) = oneshot::channel::<()>();
    {
        let cancelled = Arc::clone(&cancelled);
        let cancel_detected_at = Arc::clone(&cancel_detected_at);
        let cancel_notify = Arc::clone(&cancel_notify);
        tokio::spawn(async move {
            let mut probe = [0u8; 16];
            tokio::select! {
                _ = &mut watcher_stop_rx => {}
                _ = reader.read(&mut probe) => {
                    let now = Instant::now();
                    let mut guard = cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(now);
                    }
                    drop(guard);
                    cancelled.store(true, Ordering::Release);
                    cancel_notify.notify_waiters();
                }
            }
        });
    }

    // Optional server-side deadline watcher.
    let deadline_task = if req.deadline_ms > 0 {
        let cancelled = Arc::clone(&cancelled);
        let cancel_detected_at = Arc::clone(&cancel_detected_at);
        let cancel_notify = Arc::clone(&cancel_notify);
        let d = Duration::from_millis(req.deadline_ms);
        Some(tokio::spawn(async move {
            tokio::time::sleep(d).await;
            let now = Instant::now();
            let mut guard = cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(now);
            }
            drop(guard);
            cancelled.store(true, Ordering::Release);
            cancel_notify.notify_waiters();
        }))
    } else {
        None
    };

    // Wait for single active Spark GPU TTS execution slot, aborting immediately on cancel.
    // Pre-register and enable `notified` BEFORE reading `cancelled` so a concurrent
    // `notify_waiters()` cannot be lost between the flag check and entering `select!`.
    let exec_permit = loop {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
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
                .tts_cancel_metrics
                .record(TtsCancelPhase::Queued, wire_us, drain_us);
            if let Some(t) = deadline_task {
                t.abort();
            }
            let _ = watcher_stop_tx.send(());
            write_error_frame_timeout(
                writer,
                STATUS_CANCELLED,
                "cancelled",
                "TTS request cancelled while queued",
                None,
                shared.write_timeout,
            )
            .await;
            return;
        }
        tokio::select! {
            biased;
            _ = &mut notified => continue,
            permit = shared.tts_exec_gate.acquire() => {
                match permit {
                    Ok(p) => break p,
                    Err(_) => {
                        if let Some(t) = deadline_task {
                            t.abort();
                        }
                        let _ = watcher_stop_tx.send(());
                        write_error_frame_timeout(
                            writer,
                            STATUS_RECOVERABLE_ERROR,
                            "server_closing",
                            "Spark TTS server is shutting down",
                            Some(1),
                            shared.write_timeout,
                        )
                        .await;
                        return;
                    }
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
            .tts_cancel_metrics
            .record(TtsCancelPhase::Queued, wire_us, drain_us);
        drop(exec_permit);
        if let Some(t) = deadline_task {
            t.abort();
        }
        let _ = watcher_stop_tx.send(());
        write_error_frame_timeout(
            writer,
            STATUS_CANCELLED,
            "cancelled",
            "TTS request cancelled while queued",
            None,
            shared.write_timeout,
        )
        .await;
        return;
    }

    let queue_wait_ms = request_enqueued_at.elapsed().as_secs_f64() * 1000.0;
    let synth_started = Instant::now();
    let (chunk_tx, mut chunk_rx) =
        tokio::sync::mpsc::channel::<SidecarTtsStreamChunk>(TTS_STREAM_CHANNEL_CAP);

    shared.active_tts.fetch_add(1, Ordering::Relaxed);
    let handler = Arc::clone(&shared.handler);
    let compute_cancelled = Arc::clone(&cancelled);
    let emit_cancelled = Arc::clone(&cancelled);
    let compute_handle = tokio::task::spawn_blocking(move || {
        let mut emit = |mut chunk: SidecarTtsStreamChunk| -> bool {
            loop {
                if emit_cancelled.load(Ordering::Acquire) || chunk_tx.is_closed() {
                    return false;
                }
                match chunk_tx.try_send(chunk) {
                    Ok(()) => return true,
                    Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => return false,
                    Err(tokio::sync::mpsc::error::TrySendError::Full(returned)) => {
                        chunk = returned;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        };
        handler.synthesize_tts(req, compute_cancelled, &mut emit)
    });

    // Stream incremental `STATUS_TTS_CHUNK` frames as soon as each frame group is decoded.
    // Track forwarding completeness explicitly:
    // - `interrupted_forwarding`: any cancel/deadline/write-abort stopped forwarding before
    //   all produced chunks were written (MUST NOT send `STATUS_TTS_DONE` claiming full counts!).
    // - `connection_poisoned`: a socket write was aborted/timed-out/errored mid-frame; close
    //   the write half immediately so framing cannot corrupt and write no further frames.
    let mut first_chunk_ms: Option<f64> = None;
    let mut connection_poisoned = false;
    let mut interrupted_forwarding = false;
    loop {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if cancelled.load(Ordering::Acquire) {
            interrupted_forwarding = true;
            drop(chunk_rx);
            break;
        }
        let next_chunk = tokio::select! {
            biased;
            _ = &mut notified => {
                interrupted_forwarding = true;
                drop(chunk_rx);
                break;
            }
            item = chunk_rx.recv() => item,
        };
        let Some(chunk) = next_chunk else {
            break;
        };
        if cancelled.load(Ordering::Acquire) {
            interrupted_forwarding = true;
            drop(chunk_rx);
            break;
        }
        if first_chunk_ms.is_none() {
            first_chunk_ms = Some(synth_started.elapsed().as_secs_f64() * 1000.0);
        }
        match encode_tts_chunk_payload(&chunk) {
            Ok(wire_payload) => {
                match write_response_frame_bounded(
                    writer,
                    STATUS_TTS_CHUNK,
                    &wire_payload,
                    shared.write_timeout,
                    &cancelled,
                    &cancel_notify,
                )
                .await
                {
                    Ok(()) => {}
                    Err(WriteAbort::CancelledClean) => {
                        {
                            let now = Instant::now();
                            let mut guard =
                                cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.is_none() {
                                *guard = Some(now);
                            }
                        }
                        cancelled.store(true, Ordering::Release);
                        cancel_notify.notify_waiters();
                        interrupted_forwarding = true;
                        drop(chunk_rx);
                        break;
                    }
                    Err(WriteAbort::Poisoned) => {
                        {
                            let now = Instant::now();
                            let mut guard =
                                cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.is_none() {
                                *guard = Some(now);
                            }
                        }
                        cancelled.store(true, Ordering::Release);
                        cancel_notify.notify_waiters();
                        // Abort/close partially written stream immediately so the peer cannot
                        // see corrupted frame boundaries and the sole permit drains promptly.
                        let _ = tokio::time::timeout(
                            Duration::from_millis(200),
                            writer.shutdown(),
                        )
                        .await;
                        connection_poisoned = true;
                        interrupted_forwarding = true;
                        drop(chunk_rx);
                        break;
                    }
                }
            }
            Err(err) => {
                tracing::error!(%err, "failed encoding STATUS_TTS_CHUNK payload");
                {
                    let now = Instant::now();
                    let mut guard = cancel_detected_at.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(now);
                    }
                }
                cancelled.store(true, Ordering::Release);
                cancel_notify.notify_waiters();
                interrupted_forwarding = true;
                drop(chunk_rx);
                break;
            }
        }
    }

    // Always wait for GPU synthesis to drain before releasing `exec_permit`.
    let compute_res = compute_handle.await;
    let compute_done_at = Instant::now();
    shared.active_tts.fetch_sub(1, Ordering::Relaxed);
    drop(exec_permit);
    if let Some(t) = deadline_task {
        t.abort();
    }
    let _ = watcher_stop_tx.send(());

    match compute_res {
        Ok(Ok(mut done)) => {
            if interrupted_forwarding || cancelled.load(Ordering::Acquire) {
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
                shared
                    .tts_cancel_metrics
                    .record(TtsCancelPhase::MidPiece, wire_us, drain_us);
                if !connection_poisoned {
                    write_error_frame_timeout(
                        writer,
                        STATUS_CANCELLED,
                        "cancelled",
                        "TTS request cancelled while forwarding buffered audio",
                        None,
                        shared.write_timeout.min(Duration::from_secs(2)),
                    )
                    .await;
                }
            } else if !connection_poisoned {
                done.queue_wait_ms = queue_wait_ms;
                if let Some(fc) = first_chunk_ms {
                    done.first_chunk_ms = fc;
                }
                done.synth_ms = synth_started.elapsed().as_secs_f64() * 1000.0;
                if let Ok(bytes) = serde_json::to_vec(&done) {
                    let _ = write_response_frame_timeout(
                        writer,
                        STATUS_TTS_DONE,
                        &bytes,
                        shared.write_timeout,
                    )
                    .await;
                }
            }
        }
        Ok(Err(SidecarTtsExecutionError::BadRequest { param, message })) => {
            if !connection_poisoned {
                write_error_frame_with_param_timeout(
                    writer,
                    STATUS_BAD_REQUEST,
                    "invalid_request",
                    param,
                    message,
                    None,
                    shared.write_timeout,
                )
                .await;
            }
        }
        Ok(Err(SidecarTtsExecutionError::Cancelled(phase))) => {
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
            shared
                .tts_cancel_metrics
                .record(phase, wire_us, drain_us);
            if !connection_poisoned {
                write_error_frame_timeout(
                    writer,
                    STATUS_CANCELLED,
                    "cancelled",
                    format!("TTS request cancelled at phase {phase:?}"),
                    None,
                    shared.write_timeout,
                )
                .await;
            }
        }
        Ok(Err(SidecarTtsExecutionError::Recoverable(msg))) => {
            if !connection_poisoned {
                write_error_frame_timeout(
                    writer,
                    STATUS_RECOVERABLE_ERROR,
                    "sidecar_recoverable_error",
                    msg,
                    Some(1),
                    shared.write_timeout,
                )
                .await;
            }
        }
        Ok(Err(SidecarTtsExecutionError::FatalCuda { code, message })) => {
            shared.handler.on_fatal_cuda(code, &message);
            if !connection_poisoned {
                write_error_frame_timeout(
                    writer,
                    STATUS_FATAL_CUDA,
                    "fatal_cuda_fault",
                    format!("fatal sticky CUDA fault (code {code}): {message}"),
                    None,
                    shared.write_timeout,
                )
                .await;
            }
        }
        Err(join_err) => {
            if !connection_poisoned {
                write_error_frame_timeout(
                    writer,
                    STATUS_RECOVERABLE_ERROR,
                    "worker_panic",
                    format!("TTS task panicked (isolated): {join_err}"),
                    Some(1),
                    shared.write_timeout,
                )
                .await;
            }
        }
    }
}

/// Incremental streaming event produced by [`SidecarTtsStream::next_event`].
#[derive(Debug, Clone)]
pub enum SidecarTtsStreamEvent {
    Chunk(SidecarTtsStreamChunk),
    Done(SidecarTtsDoneResponse),
}

/// Active authenticated streaming TTS connection returned after `STATUS_ADMITTED`.
///
/// Strictly keeps its TCP write half OPEN until `STATUS_TTS_DONE` (or error/cancel).
/// Dropping this handle closes the TCP connection immediately, triggering Spark-side EOF cancel
/// (complementing explicit [`SidecarRpcClient::cancel_tts`]).
pub struct SidecarTtsStream {
    stream: TcpStream,
    request_id: String,
    finished: bool,
}

impl SidecarTtsStream {
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Read the next incremental frame (`Chunk` or terminal `Done`).
    /// Returns `Ok(None)` after `Done` has already been yielded.
    pub async fn next_event(
        &mut self,
        read_timeout: Option<Duration>,
    ) -> std::result::Result<Option<SidecarTtsStreamEvent>, SidecarRpcClientError> {
        if self.finished {
            return Ok(None);
        }
        let (status, payload) =
            SidecarRpcClient::read_response(&mut self.stream, read_timeout).await?;
        match status {
            STATUS_TTS_CHUNK => {
                let chunk = decode_tts_chunk_payload(&payload)?;
                Ok(Some(SidecarTtsStreamEvent::Chunk(chunk)))
            }
            STATUS_TTS_DONE => {
                self.finished = true;
                let done: SidecarTtsDoneResponse =
                    serde_json::from_slice(&payload).map_err(|e| {
                        SidecarRpcClientError::Transport(format!(
                            "decoding STATUS_TTS_DONE JSON: {e}"
                        ))
                    })?;
                Ok(Some(SidecarTtsStreamEvent::Done(done)))
            }
            other => {
                self.finished = true;
                Err(SidecarRpcClient::decode_error(other, &payload))
            }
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
                param: None,
                retry_after_secs: Some(1),
            },
        );
        match status {
            STATUS_BAD_REQUEST => match body.param {
                Some(param) => SidecarRpcClientError::BadRequestParam {
                    param: Some(param),
                    message: body.message,
                },
                None => SidecarRpcClientError::BadRequest(body.message),
            },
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

    /// Authenticated `OP_TTS_SYNTH_REQ` opening an incremental streaming PCM16 synthesis
    /// session on the Spark TTS worker.
    ///
    /// Waits for `STATUS_ADMITTED` before returning [`SidecarTtsStream`] so validation errors
    /// (`STATUS_BAD_REQUEST`) or queue saturation (`STATUS_QUEUE_FULL`) fail immediately before
    /// the caller commits streaming HTTP 200 headers. Keeps the TCP write half OPEN throughout.
    pub async fn start_tts_stream(
        &self,
        request: &SidecarTtsRequest,
    ) -> std::result::Result<SidecarTtsStream, SidecarRpcClientError> {
        let req_bytes = serde_json::to_vec(request).map_err(|e| {
            SidecarRpcClientError::BadRequestParam {
                param: None,
                message: format!("encoding TTS request: {e}"),
            }
        })?;
        if req_bytes.len() > TTS_MAX_REQUEST_BYTES {
            return Err(SidecarRpcClientError::BadRequestParam {
                param: Some("input".into()),
                message: format!(
                    "TTS request payload ({} B) exceeds {TTS_MAX_REQUEST_BYTES} B cap",
                    req_bytes.len()
                ),
            });
        }
        let mut stream = self
            .connect_and_auth(OP_TTS_SYNTH_REQ, req_bytes.len())
            .await?;
        stream.write_all(&req_bytes).await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("writing TTS_SYNTH_REQ payload: {e}"))
        })?;
        stream.flush().await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("flushing TTS_SYNTH_REQ header: {e}"))
        })?;

        let (admit_status, admit_payload) =
            Self::read_response(&mut stream, Some(Duration::from_secs(10))).await?;
        if admit_status != STATUS_ADMITTED {
            return Err(Self::decode_error(admit_status, &admit_payload));
        }

        Ok(SidecarTtsStream {
            stream,
            request_id: request.request_id.clone(),
            finished: false,
        })
    }

    /// Authenticated `OP_TTS_CANCEL` signaling cooperative cancellation for an in-flight
    /// `request_id` (complementing TCP socket drop for millisecond barge-in drain).
    pub async fn cancel_tts(
        &self,
        request_id: &str,
    ) -> std::result::Result<SidecarTtsCancelResponse, SidecarRpcClientError> {
        let payload = serde_json::to_vec(&SidecarTtsCancelRequest {
            request_id: request_id.to_owned(),
        })
        .map_err(|e| SidecarRpcClientError::BadRequest(format!("encoding TTS_CANCEL: {e}")))?;
        let mut stream = self
            .connect_and_auth(OP_TTS_CANCEL, payload.len())
            .await?;
        stream.write_all(&payload).await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("writing TTS_CANCEL payload: {e}"))
        })?;
        stream.flush().await.map_err(|e| {
            SidecarRpcClientError::Transport(format!("flushing TTS_CANCEL request: {e}"))
        })?;
        let (status, body) =
            Self::read_response(&mut stream, Some(Duration::from_secs(5))).await?;
        if status != STATUS_OK {
            return Err(Self::decode_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| {
            SidecarRpcClientError::Transport(format!("decoding TTS_CANCEL response JSON: {e}"))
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
        last_cancelled: Arc<Mutex<Option<Arc<AtomicBool>>>>,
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
                last_cancelled: Arc::new(Mutex::new(None)),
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
                    ..Default::default()
                }],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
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
                active_tts_requests: 0,
                queued_tts_requests: 0,
                tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
                capabilities: vec!["qwen3-asr".into()],
                models: Vec::new(),
                sidecar_ledgers: Vec::new(),
                reason: None,
            }
        }

        fn transcribe_pcm(
            &self,
            meta: SidecarAsrRequestMeta,
            pcm_16k: Vec<f32>,
            cancelled: Arc<AtomicBool>,
        ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
            *self.last_cancelled.lock().unwrap() = Some(Arc::clone(&cancelled));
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

    /// Wait for the server's background `cuteafd-sc-io` handler tasks to drop their
    /// `AsrBytePermit` after flushing the final response frame over TCP.
    async fn wait_for_semaphore_drain(server: &SidecarRpcServer, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            let snap = server.byte_semaphore().snapshot();
            if snap == (0, 0) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "byte semaphore did not drain to (0, 0) within {timeout:?}: snapshot={snap:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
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
        wait_for_semaphore_drain(&server, Duration::from_secs(2)).await;
        Ok(())
    }

    /// Abort an in-flight client request while `PhaseMockHandler` is parked inside a compute
    /// phase and wait deterministically until the server's EOF/FIN cancel watcher flips the
    /// handler's `cancelled` flag. Always releases `release_gate` before panicking so dropping
    /// `SidecarRpcServer` never deadlocks on a parked `spawn_blocking` handler.
    async fn abort_and_wait_for_server_cancel<T>(
        req: tokio::task::JoinHandle<T>,
        last_cancelled: &Mutex<Option<Arc<AtomicBool>>>,
        release_gate: &AtomicBool,
        phase_label: &str,
        timeout: Duration,
    ) {
        let server_cancelled = last_cancelled.lock().unwrap().clone().unwrap_or_else(|| {
            release_gate.store(true, Ordering::Release);
            req.abort();
            panic!("handler did not publish cancelled flag before {phase_label}");
        });
        if server_cancelled.load(Ordering::Acquire) {
            release_gate.store(true, Ordering::Release);
            req.abort();
            panic!("server cancelled flag already set before client abort during {phase_label}");
        }
        req.abort();
        let _ = req.await;
        let deadline = Instant::now() + timeout;
        while !server_cancelled.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                release_gate.store(true, Ordering::Release);
                panic!(
                    "timed out after {timeout:?} waiting for server EOF/FIN cancel watcher during {phase_label}"
                );
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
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
            let last_cancelled = Arc::clone(&mock.last_cancelled);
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
            // Drop client while inside AuT encode and wait until the server EOF/FIN watcher
            // observes the disconnect before releasing encode to check its phase boundary!
            abort_and_wait_for_server_cancel(
                req,
                &last_cancelled,
                &release,
                "encode",
                Duration::from_secs(5),
            )
            .await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().post_encode == 0 {
                assert!(
                    Instant::now() < deadline,
                    "post_encode metric stayed 0: {:?}",
                    server.cancel_metrics().snapshot()
                );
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
            let last_cancelled = Arc::clone(&mock.last_cancelled);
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
            abort_and_wait_for_server_cancel(
                req,
                &last_cancelled,
                &release,
                "prefill",
                Duration::from_secs(5),
            )
            .await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().post_prefill == 0 {
                assert!(
                    Instant::now() < deadline,
                    "post_prefill metric stayed 0: {:?}",
                    server.cancel_metrics().snapshot()
                );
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
            let last_cancelled = Arc::clone(&mock.last_cancelled);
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
            abort_and_wait_for_server_cancel(
                req,
                &last_cancelled,
                &release,
                "decode",
                Duration::from_secs(5),
            )
            .await;
            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.cancel_metrics().snapshot().mid_decode == 0 {
                assert!(
                    Instant::now() < deadline,
                    "mid_decode metric stayed 0: {:?}",
                    server.cancel_metrics().snapshot()
                );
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
        wait_for_semaphore_drain(&server, Duration::from_secs(5)).await;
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
        wait_for_semaphore_drain(&server, Duration::from_secs(2)).await;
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

    struct TtsMockHandler {
        plan_hash: String,
        pre_synth_entered: Option<Arc<Notify>>,
        pre_synth_release: Option<Arc<AtomicBool>>,
        mid_piece_entered: Option<Arc<Notify>>,
        mid_piece_release: Option<Arc<AtomicBool>>,
        between_pieces_entered: Option<Arc<Notify>>,
        between_pieces_release: Option<Arc<AtomicBool>>,
        hold_gate: Option<Arc<AtomicBool>>,
        hold_entered: Option<Arc<Notify>>,
        synth_calls: Arc<AtomicUsize>,
        chunks_emitted: Arc<AtomicUsize>,
        fatal_code: Arc<Mutex<Option<(i32, String)>>>,
        trigger_sticky_cuda: Arc<AtomicBool>,
    }

    impl TtsMockHandler {
        fn basic(plan_hash: &str) -> Self {
            Self {
                plan_hash: plan_hash.to_owned(),
                pre_synth_entered: None,
                pre_synth_release: None,
                mid_piece_entered: None,
                mid_piece_release: None,
                between_pieces_entered: None,
                between_pieces_release: None,
                hold_gate: None,
                hold_entered: None,
                synth_calls: Arc::new(AtomicUsize::new(0)),
                chunks_emitted: Arc::new(AtomicUsize::new(0)),
                fatal_code: Arc::new(Mutex::new(None)),
                trigger_sticky_cuda: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    impl SidecarRpcHandler for TtsMockHandler {
        fn probe(&self) -> Result<SidecarProbeResponse> {
            let tts_ledger = SidecarLedgerReport {
                sidecar: "qwen3-tts".into(),
                device: 0,
                weights_bytes: 2_268_872_960,
                kv_bytes: 474_284_032,
                workspace_bytes: 102_811_648,
                graphs_bytes: 0,
                other_bytes: 0,
                pool_tokens: 4_096,
                served_context: 4_096,
                rpc_buffer_cap_bytes: 8_454_144,
            };
            let tts_model = SidecarModelMetadata {
                kind: "qwen3-tts".into(),
                model_id: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
                revision: Some("85e237c12c027371202489a0ec509ded67b5e4b5".into()),
                pool_tokens: 4_096,
                max_new_tokens: 512,
                tied_weights: false,
                voices: vec!["vivian".into(), "serena".into(), "ryan".into()],
                languages: vec!["english".into(), "chinese".into()],
                sample_rate: Some(TTS_PCM_SAMPLE_RATE),
                max_prefill_tokens: Some(512),
                max_talker_positions: Some(4_096),
                max_decode_frames: Some(512),
            };
            Ok(SidecarProbeResponse {
                plan_hash: self.plan_hash.clone(),
                rank: 0,
                world: 1,
                sidecar_only: true,
                preweight: PreweightMemorySample {
                    rank: 0,
                    world: 1,
                    session_id: 0xbeef_cafe,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: 130_594_156_544,
                    free_bytes: 123_000_000_000,
                    pre_media_free_bytes: Some(126_400_000_000),
                    media_reserved_bytes: 2_845_968_640,
                    source: "tts loopback test".into(),
                },
                sidecar_ledgers: vec![tts_ledger],
                process_rss_bytes: 4_600_000_000,
                models: vec![tts_model],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: Some(SidecarTtsCancelMetricsSnapshot::default()),
            })
        }

        fn health(&self) -> SidecarHealthResponse {
            let probe = self.probe().unwrap();
            SidecarHealthResponse {
                ok: self.fatal_code.lock().unwrap().is_none(),
                plan_hash: self.plan_hash.clone(),
                rank: 0,
                sidecar_only: true,
                active_asr_requests: 0,
                queued_asr_bytes: 0,
                asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
                active_tts_requests: 0,
                queued_tts_requests: 0,
                tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: Some(SidecarTtsCancelMetricsSnapshot::default()),
                capabilities: vec!["qwen3-tts".into()],
                models: probe.models,
                sidecar_ledgers: probe.sidecar_ledgers,
                reason: None,
            }
        }

        fn synthesize_tts(
            &self,
            req: SidecarTtsRequest,
            cancelled: Arc<AtomicBool>,
            emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
        ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
            if req.inject_prelaunch_alloc_failure {
                return Err(SidecarTtsExecutionError::Recoverable(
                    "injected TTS pre-launch alloc failure".into(),
                ));
            }
            if self.trigger_sticky_cuda.load(Ordering::Acquire) {
                return Err(SidecarTtsExecutionError::FatalCuda {
                    code: 700,
                    message: "cudaErrorIllegalAddress".into(),
                });
            }
            if req.voice.as_deref() == Some("invalid_speaker") {
                return Err(SidecarTtsExecutionError::BadRequest {
                    param: Some("voice".into()),
                    message: "unknown voice 'invalid_speaker'".into(),
                });
            }
            if let Some(hold) = &self.hold_gate {
                if hold.load(Ordering::Acquire) {
                    if let Some(notify) = &self.hold_entered {
                        notify.notify_one();
                    }
                }
                while hold.load(Ordering::Acquire) {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(SidecarTtsExecutionError::Cancelled(
                            TtsCancelPhase::PreSynthesize,
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            }

            // Phase 2: PreSynthesize (tokenization before Talker prefill)
            self.synth_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(notify) = &self.pre_synth_entered {
                notify.notify_one();
            }
            if let Some(rel) = &self.pre_synth_release {
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            if cancelled.load(Ordering::Acquire) {
                return Err(SidecarTtsExecutionError::Cancelled(
                    TtsCancelPhase::PreSynthesize,
                ));
            }

            // Piece 0: emit 2 incremental frame groups (checks cancel at mid-piece boundary).
            let mut total_samples = 0u64;
            let mut total_frames = 0u64;
            for chunk_idx in 0u32..2 {
                let pcm = vec![(chunk_idx as i16 + 1) * 100; 1920];
                total_samples += pcm.len() as u64;
                total_frames += 1;
                self.chunks_emitted.fetch_add(1, Ordering::Relaxed);
                let cont = emit(SidecarTtsStreamChunk {
                    meta: SidecarTtsChunkMeta {
                        sample_rate: TTS_PCM_SAMPLE_RATE,
                        codec_frames: 1,
                        text_tokens: if chunk_idx == 1 { 4 } else { 0 },
                        hit_max_frames: false,
                        piece_index: 0,
                        chunk_index: chunk_idx,
                    },
                    pcm_i16: pcm,
                });
                if !cont {
                    return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                }
                if chunk_idx == 0 {
                    if let Some(notify) = &self.mid_piece_entered {
                        notify.notify_one();
                    }
                    if let Some(rel) = &self.mid_piece_release {
                        while !rel.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                    if cancelled.load(Ordering::Acquire) {
                        return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                    }
                }
            }

            // Phase 4: BetweenPieces
            if let Some(notify) = &self.between_pieces_entered {
                notify.notify_one();
            }
            if let Some(rel) = &self.between_pieces_release {
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            if cancelled.load(Ordering::Acquire) {
                return Err(SidecarTtsExecutionError::Cancelled(
                    TtsCancelPhase::BetweenPieces,
                ));
            }

            // Piece 1
            let pcm2 = vec![300i16; 1920];
            total_samples += pcm2.len() as u64;
            total_frames += 1;
            self.chunks_emitted.fetch_add(1, Ordering::Relaxed);
            if !emit(SidecarTtsStreamChunk {
                meta: SidecarTtsChunkMeta {
                    sample_rate: TTS_PCM_SAMPLE_RATE,
                    codec_frames: 1,
                    text_tokens: 3,
                    hit_max_frames: false,
                    piece_index: 1,
                    chunk_index: 2,
                },
                pcm_i16: pcm2,
            }) {
                return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
            }

            Ok(SidecarTtsDoneResponse {
                request_id: req.request_id,
                sample_rate: TTS_PCM_SAMPLE_RATE,
                total_frames,
                total_samples,
                text_tokens: 7,
                pieces: 2,
                hit_max_frames: false,
                speaker: req.voice.unwrap_or_else(|| "vivian".into()),
                language: req.language.unwrap_or_else(|| "english".into()),
                queue_wait_ms: 0.0,
                first_chunk_ms: 0.0,
                synth_ms: 0.0,
            })
        }

        fn on_fatal_cuda(&self, code: i32, message: &str) {
            *self.fatal_code.lock().unwrap() = Some((code, message.to_owned()));
        }
    }

    fn tts_req(id: &str, text: &str) -> SidecarTtsRequest {
        SidecarTtsRequest {
            request_id: id.into(),
            text: text.into(),
            voice: Some("vivian".into()),
            language: Some("english".into()),
            instructions: None,
            stream: true,
            max_piece_chars: None,
            utterance_seed: 1,
            piece_index_offset: 0,
            deadline_ms: 0,
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        }
    }

    #[tokio::test]
    async fn tts_streaming_delivers_incremental_chunks_before_done_and_advertises_health() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();
        let mut mock = TtsMockHandler::basic(&plan_hex);
        let mid_entered = Arc::new(Notify::new());
        let mid_release = Arc::new(AtomicBool::new(false));
        mock.mid_piece_entered = Some(Arc::clone(&mid_entered));
        mock.mid_piece_release = Some(Arc::clone(&mid_release));
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(mock),
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        // Verify HEALTH advertises TTS capability, model, revision, speakers, and exact ledger!
        let health = client.health().await?;
        assert!(health.ok);
        assert_eq!(health.capabilities, vec!["qwen3-tts"]);
        assert_eq!(health.models.len(), 1);
        assert_eq!(health.models[0].model_id, "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice");
        assert_eq!(
            health.models[0].revision.as_deref(),
            Some("85e237c12c027371202489a0ec509ded67b5e4b5")
        );
        assert!(health.models[0].voices.contains(&"vivian".to_owned()));
        assert_eq!(health.sidecar_ledgers[0].total_bytes(), 2_845_968_640);
        assert_eq!(health.sidecar_ledgers[0].other_bytes, 0);

        // Start streaming synthesis: chunk 0 MUST arrive BEFORE we release mid_release!
        let mut stream = client.start_tts_stream(&tts_req("req-stream-1", "Hello world. Second piece.")).await?;
        let ev0 = stream.next_event(Some(Duration::from_secs(5))).await?.unwrap();
        match ev0 {
            SidecarTtsStreamEvent::Chunk(c) => {
                assert_eq!(c.meta.chunk_index, 0);
                assert_eq!(c.meta.sample_rate, TTS_PCM_SAMPLE_RATE);
                assert_eq!(c.pcm_i16.len(), 1920);
                assert_eq!(c.pcm_i16[0], 100);
            }
            other => panic!("expected first incremental Chunk before Done, got {other:?}"),
        }
        // Now release worker to emit remaining chunks + Done.
        mid_release.store(true, Ordering::Release);

        let mut chunks = 1usize;
        let mut done_resp = None;
        while let Some(ev) = stream.next_event(Some(Duration::from_secs(5))).await? {
            match ev {
                SidecarTtsStreamEvent::Chunk(c) => {
                    assert_eq!(c.pcm_i16.len(), 1920);
                    chunks += 1;
                }
                SidecarTtsStreamEvent::Done(d) => {
                    done_resp = Some(d);
                }
            }
        }
        assert_eq!(chunks, 3);
        let done = done_resp.expect("expected STATUS_TTS_DONE");
        assert_eq!(done.request_id, "req-stream-1");
        assert_eq!(done.total_frames, 3);
        assert_eq!(done.total_samples, 3 * 1920);
        assert_eq!(done.text_tokens, 7);
        assert_eq!(done.pieces, 2);
        assert!(done.synth_ms >= 0.0);
        Ok(())
    }

    #[tokio::test]
    async fn tts_four_phase_cooperative_cancel_and_bad_request_non_fault_and_queue_full() -> Result<()> {
        let (secret, plan_hash, plan_hex) = test_secret_and_hash();

        // 1. Phase 1 (Queued): occupy exec_gate with req-hold, queue req-queued, cancel via OP_TTS_CANCEL!
        {
            let mut mock = TtsMockHandler::basic(&plan_hex);
            let hold = Arc::new(AtomicBool::new(true));
            let hold_entered = Arc::new(Notify::new());
            mock.hold_gate = Some(Arc::clone(&hold));
            mock.hold_entered = Some(Arc::clone(&hold_entered));
            let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
            cfg.tts_max_inflight = 2;
            let server = SidecarRpcServer::start(cfg, Arc::new(mock))?;
            let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);

            let mut s1 = client.start_tts_stream(&tts_req("req-hold", "Holding GPU.")).await?;
            tokio::time::timeout(Duration::from_secs(5), hold_entered.notified()).await?;

            let mut s2 = client.start_tts_stream(&tts_req("req-queued", "Waiting in queue.")).await?;

            // 3rd request hits bounded queue_full (503 + Retry-After: 1)!
            let qerr = client
                .start_tts_stream(&tts_req("req-overflow", "Too many."))
                .await
                .err()
                .expect("expected QueueFull");
            assert!(matches!(qerr, SidecarRpcClientError::QueueFull { retry_after_secs: 1, .. }), "{qerr:?}");

            // Cooperative cancel of req-queued via OP_TTS_CANCEL!
            let cancel_resp = client.cancel_tts("req-queued").await?;
            assert!(cancel_resp.found);
            assert!(!cancel_resp.already_cancelled);
            let s2_err = s2.next_event(Some(Duration::from_secs(5))).await.unwrap_err();
            assert!(matches!(s2_err, SidecarRpcClientError::Cancelled), "{s2_err:?}");
            assert_eq!(server.tts_cancel_metrics().snapshot().queued, 1);

            // Release hold -> req-hold completes cleanly!
            hold.store(false, Ordering::Release);
            let mut saw_done = false;
            while let Some(ev) = s1.next_event(Some(Duration::from_secs(5))).await? {
                if matches!(ev, SidecarTtsStreamEvent::Done(_)) {
                    saw_done = true;
                }
            }
            assert!(saw_done);
        }

        // 2. Phase 2 (PreSynthesize) + Phase 3 (MidPiece) + Phase 4 (BetweenPieces) via OP_TTS_CANCEL
        for (phase_name, expected_phase) in [
            ("pre_synth", TtsCancelPhase::PreSynthesize),
            ("mid_piece", TtsCancelPhase::MidPiece),
            ("between_pieces", TtsCancelPhase::BetweenPieces),
        ] {
            let mut mock = TtsMockHandler::basic(&plan_hex);
            let entered = Arc::new(Notify::new());
            let release = Arc::new(AtomicBool::new(false));
            match expected_phase {
                TtsCancelPhase::PreSynthesize => {
                    mock.pre_synth_entered = Some(Arc::clone(&entered));
                    mock.pre_synth_release = Some(Arc::clone(&release));
                }
                TtsCancelPhase::MidPiece => {
                    mock.mid_piece_entered = Some(Arc::clone(&entered));
                    mock.mid_piece_release = Some(Arc::clone(&release));
                }
                TtsCancelPhase::BetweenPieces => {
                    mock.between_pieces_entered = Some(Arc::clone(&entered));
                    mock.between_pieces_release = Some(Arc::clone(&release));
                }
                TtsCancelPhase::Queued => unreachable!(),
            }
            let server = SidecarRpcServer::start(
                SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
                Arc::new(mock),
            )?;
            let client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
            let req_id = format!("req-{phase_name}");
            let mut stream = client.start_tts_stream(&tts_req(&req_id, "Two pieces.")).await?;
            tokio::time::timeout(Duration::from_secs(5), entered.notified()).await?;
            let cres = client.cancel_tts(&req_id).await?;
            assert!(cres.found, "{phase_name}");
            release.store(true, Ordering::Release);

            // Drain any already-written chunks until STATUS_CANCELLED arrives!
            loop {
                match stream.next_event(Some(Duration::from_secs(5))).await {
                    Ok(Some(SidecarTtsStreamEvent::Chunk(_))) => continue,
                    Err(SidecarRpcClientError::Cancelled) => break,
                    other => panic!("{phase_name}: expected Cancelled, got {other:?}"),
                }
            }
            let metrics = server.tts_cancel_metrics().snapshot();
            match expected_phase {
                TtsCancelPhase::PreSynthesize => assert_eq!(metrics.pre_synthesize, 1),
                TtsCancelPhase::MidPiece => assert_eq!(metrics.mid_piece, 1),
                TtsCancelPhase::BetweenPieces => assert_eq!(metrics.between_pieces, 1),
                TtsCancelPhase::Queued => unreachable!(),
            }
            // Worker stays 100% healthy after cancellation!
            assert!(client.health().await?.ok);
        }

        // 3. Validation errors (HTTP 400 non-fault) + injectable recoverable fault + sticky CUDA fault
        {
            let handler = Arc::new(TtsMockHandler::basic(&plan_hex));
            let fatal_slot = Arc::clone(&handler.fatal_code);
            let trigger_sticky = Arc::clone(&handler.trigger_sticky_cuda);
            let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
            cfg.allow_fault_injection = true;
            let server = SidecarRpcServer::start(cfg, handler)?;
            let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

            // Empty text -> BadRequestParam(param="input")
            let e_empty = client.start_tts_stream(&tts_req("bad-1", "   ")).await.err().unwrap();
            assert!(matches!(e_empty, SidecarRpcClientError::BadRequestParam { param: Some(ref p), .. } if p == "input"), "{e_empty:?}");

            // Instructions -> BadRequestParam(param="instructions")
            let mut bad_inst = tts_req("bad-2", "Hello.");
            bad_inst.instructions = Some("whisper".into());
            let e_inst = client.start_tts_stream(&bad_inst).await.err().unwrap();
            assert!(matches!(e_inst, SidecarRpcClientError::BadRequestParam { param: Some(ref p), .. } if p == "instructions"), "{e_inst:?}");

            // Invalid speaker from handler -> BadRequestParam(param="voice"), worker stays healthy!
            let mut bad_voice = tts_req("bad-3", "Hello.");
            bad_voice.voice = Some("invalid_speaker".into());
            let mut s_bad = client.start_tts_stream(&bad_voice).await?;
            let e_voice = s_bad.next_event(Some(Duration::from_secs(5))).await.unwrap_err();
            assert!(matches!(e_voice, SidecarRpcClientError::BadRequestParam { param: Some(ref p), .. } if p == "voice"), "{e_voice:?}");
            assert!(client.health().await?.ok);

            // Injectable pre-launch alloc failure -> Recoverable (503), zero fatal poison!
            let mut inj = tts_req("inj-1", "Hello.");
            inj.inject_prelaunch_alloc_failure = true;
            let mut s_inj = client.start_tts_stream(&inj).await?;
            let e_inj = s_inj.next_event(Some(Duration::from_secs(5))).await.unwrap_err();
            assert!(matches!(e_inj, SidecarRpcClientError::Recoverable(_)), "{e_inj:?}");
            assert!(fatal_slot.lock().unwrap().is_none());

            // Subsequent valid request succeeds!
            let mut s_ok = client.start_tts_stream(&tts_req("ok-after-inj", "Hello.")).await?;
            let mut saw_done = false;
            while let Some(ev) = s_ok.next_event(Some(Duration::from_secs(5))).await? {
                if matches!(ev, SidecarTtsStreamEvent::Done(_)) {
                    saw_done = true;
                }
            }
            assert!(saw_done);

            // Sticky CUDA fault invokes on_fatal_cuda!
            trigger_sticky.store(true, Ordering::Release);
            let mut s_fatal = client.start_tts_stream(&tts_req("fatal-1", "Hello.")).await?;
            let e_fatal = s_fatal.next_event(Some(Duration::from_secs(5))).await.unwrap_err();
            assert!(matches!(e_fatal, SidecarRpcClientError::FatalCuda(_)), "{e_fatal:?}");
            assert_eq!(fatal_slot.lock().unwrap().as_ref().map(|(c, _)| *c), Some(700));
        }
        Ok(())
    }

    #[tokio::test]
    async fn tts_cancel_after_producer_success_never_emits_done_for_discarded_buffered_chunks() -> Result<()> {
        // Review #4869 Blocker #1: producer emits chunks and returns Ok(done) into the bounded
        // channel, then deadline/cancel fires BEFORE all buffered chunks finish forwarding.
        // Server must NEVER emit STATUS_TTS_DONE claiming full counts; it must report cancel!
        struct FastProducerHandler {
            plan_hex: String,
            producer_finished: Arc<Notify>,
        }
        impl SidecarRpcHandler for FastProducerHandler {
            fn probe(&self) -> Result<SidecarProbeResponse> {
                Ok(TtsMockHandler::basic(&self.plan_hex).probe()?)
            }
            fn health(&self) -> SidecarHealthResponse {
                TtsMockHandler::basic(&self.plan_hex).health()
            }
            fn synthesize_tts(
                &self,
                req: SidecarTtsRequest,
                _cancelled: Arc<AtomicBool>,
                emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
            ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
                // Emit 6 large (2 MiB) chunks quickly so they queue inside channel / TCP send buf,
                // then immediately return Ok(done) BEFORE the client has drained them!
                let pcm = vec![123i16; 1_048_576]; // 2 MiB each
                for idx in 0..6u32 {
                    if !emit(SidecarTtsStreamChunk {
                        meta: SidecarTtsChunkMeta {
                            sample_rate: TTS_PCM_SAMPLE_RATE,
                            codec_frames: 100,
                            text_tokens: if idx == 5 { 10 } else { 0 },
                            hit_max_frames: false,
                            piece_index: 0,
                            chunk_index: idx,
                        },
                        pcm_i16: pcm.clone(),
                    }) {
                        break;
                    }
                }
                self.producer_finished.notify_waiters();
                Ok(SidecarTtsDoneResponse {
                    request_id: req.request_id,
                    sample_rate: TTS_PCM_SAMPLE_RATE,
                    total_frames: 600,
                    total_samples: 6 * 1_048_576,
                    text_tokens: 10,
                    pieces: 1,
                    hit_max_frames: false,
                    speaker: "vivian".into(),
                    language: "english".into(),
                    queue_wait_ms: 0.0,
                    first_chunk_ms: 0.0,
                    synth_ms: 0.0,
                })
            }
            fn on_fatal_cuda(&self, _code: i32, _message: &str) {}
        }

        let secret = SidecarAuthSecret::from_bytes([0x61; 32]);
        let plan_hash = [0x62; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let producer_finished = Arc::new(Notify::new());
        let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
        cfg.write_timeout = Duration::from_millis(500);
        let server = SidecarRpcServer::start(
            cfg,
            Arc::new(FastProducerHandler {
                plan_hex: plan_hex.clone(),
                producer_finished: Arc::clone(&producer_finished),
            }),
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        let req = SidecarTtsRequest {
            request_id: "buf-cancel-1".into(),
            text: "Buffered chunks cancelled after producer finish.".into(),
            voice: Some("vivian".into()),
            language: Some("english".into()),
            instructions: None,
            stream: true,
            max_piece_chars: None,
            utterance_seed: 1,
            piece_index_offset: 0,
            deadline_ms: 80, // fires while client pauses before draining chunks
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        };
        let mut stream = client.start_tts_stream(&req).await?;
        // Wait past the 80 ms deadline without reading chunks so cancel fires while chunks are buffered.
        tokio::time::sleep(Duration::from_millis(160)).await;

        let mut saw_done = false;
        let mut chunks_seen = 0usize;
        let mut saw_abort_or_cancel = false;
        loop {
            match stream.next_event(Some(Duration::from_secs(3))).await {
                Ok(Some(SidecarTtsStreamEvent::Chunk(_))) => chunks_seen += 1,
                Ok(Some(SidecarTtsStreamEvent::Done(_))) => {
                    saw_done = true;
                    break;
                }
                Ok(None) => {
                    saw_abort_or_cancel = true;
                    break;
                }
                Err(SidecarRpcClientError::Cancelled) | Err(SidecarRpcClientError::Transport(_)) => {
                    saw_abort_or_cancel = true;
                    break;
                }
                Err(other) => panic!("unexpected event after buffered cancel: {other:?}"),
            }
        }
        assert!(
            !saw_done,
            "server must NEVER emit STATUS_TTS_DONE after cancel discarded buffered chunks (chunks_seen={chunks_seen})"
        );
        assert!(saw_abort_or_cancel);
        assert!(server.tts_cancel_metrics().snapshot().mid_piece >= 1);
        Ok(())
    }

    #[tokio::test]
    async fn tts_stalled_reader_releases_sole_permit_on_cancel_or_write_timeout() -> Result<()> {
        // Review #4869 Blocker #2: a client that never reads large PCM chunks fills OS TCP
        // send buffers. Bounded cancel/timeout writes MUST abort the stalled socket, drain
        // compute, release `tts_exec_gate`, and let the very next healthy request succeed!
        struct BulkPcmHandler {
            plan_hex: String,
        }
        impl SidecarRpcHandler for BulkPcmHandler {
            fn probe(&self) -> Result<SidecarProbeResponse> {
                Ok(TtsMockHandler::basic(&self.plan_hex).probe()?)
            }
            fn health(&self) -> SidecarHealthResponse {
                TtsMockHandler::basic(&self.plan_hex).health()
            }
            fn synthesize_tts(
                &self,
                req: SidecarTtsRequest,
                cancelled: Arc<AtomicBool>,
                emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
            ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
                let count = if req.request_id.starts_with("stalled") { 64 } else { 1 };
                let pcm = if req.request_id.starts_with("stalled") {
                    vec![7i16; 1_048_576] // 2 MiB per chunk -> 128 MiB total saturates loopback sndbuf
                } else {
                    vec![7i16; 1_920]
                };
                for idx in 0..count {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                    }
                    if !emit(SidecarTtsStreamChunk {
                        meta: SidecarTtsChunkMeta {
                            sample_rate: TTS_PCM_SAMPLE_RATE,
                            codec_frames: 1,
                            text_tokens: if idx + 1 == count { 3 } else { 0 },
                            hit_max_frames: false,
                            piece_index: 0,
                            chunk_index: idx as u32,
                        },
                        pcm_i16: pcm.clone(),
                    }) {
                        return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                    }
                }
                Ok(SidecarTtsDoneResponse {
                    request_id: req.request_id,
                    sample_rate: TTS_PCM_SAMPLE_RATE,
                    total_frames: count as u64,
                    total_samples: (count * pcm.len()) as u64,
                    text_tokens: 3,
                    pieces: 1,
                    hit_max_frames: false,
                    speaker: "vivian".into(),
                    language: "english".into(),
                    queue_wait_ms: 0.0,
                    first_chunk_ms: 0.0,
                    synth_ms: 0.0,
                })
            }
            fn on_fatal_cuda(&self, _code: i32, _message: &str) {}
        }

        let secret = SidecarAuthSecret::from_bytes([0x63; 32]);
        let plan_hash = [0x64; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let mut cfg = SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash);
        cfg.write_timeout = Duration::from_millis(150);
        let server = SidecarRpcServer::start(
            cfg,
            Arc::new(BulkPcmHandler { plan_hex }),
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        // Case A: Stalled reader + explicit OP_TTS_CANCEL releases permit without waiting for write_timeout.
        let stalled_cancel_stream = client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: "stalled-cancel".into(),
                text: "Stalled reader cancel.".into(),
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 1,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        // Never read from `stalled_cancel_stream`; give server a moment to hit socket backpressure.
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = client.cancel_tts("stalled-cancel").await?;

        // Next healthy request MUST acquire the sole permit and finish promptly even while
        // `stalled_cancel_stream` stays alive in this scope!
        let mut healthy1 = client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: "healthy-after-cancel".into(),
                text: "Healthy.".into(),
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 2,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        let mut got_done1 = false;
        while let Some(ev) = healthy1.next_event(Some(Duration::from_secs(3))).await? {
            if matches!(ev, SidecarTtsStreamEvent::Done(_)) {
                got_done1 = true;
            }
        }
        assert!(got_done1);
        drop(stalled_cancel_stream);

        // Case B: Stalled reader with NO explicit cancel hits `write_timeout` (150 ms) and still
        // releases the sole permit so the next healthy request succeeds cleanly!
        let stalled_timeout_stream = client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: "stalled-timeout".into(),
                text: "Stalled reader timeout.".into(),
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 3,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        let mut healthy2 = client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: "healthy-after-timeout".into(),
                text: "Healthy 2.".into(),
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 4,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        let mut got_done2 = false;
        while let Some(ev) = healthy2.next_event(Some(Duration::from_secs(3))).await? {
            if matches!(ev, SidecarTtsStreamEvent::Done(_)) {
                got_done2 = true;
            }
        }
        assert!(got_done2);
        drop(stalled_timeout_stream);
        Ok(())
    }

    #[tokio::test]
    async fn tts_request_cap_accepts_4096_4byte_utf8_and_json_escaped_chars_and_rejects_4097() -> Result<()> {
        // Review #4869 Important #5: valid 4,096-char UTF-8 (4 B/char = 16,384 B) AND worst-case
        // JSON-escaped 4,096-char text (quotes/control chars up to 24,576 B) + full metadata MUST
        // fit within `TTS_MAX_REQUEST_BYTES` (32 KiB), while 4,097 chars STILL fails with 400!
        let secret = SidecarAuthSecret::from_bytes([0x65; 32]);
        let plan_hash = [0x66; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(TtsMockHandler::basic(&plan_hex)),
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        for (label, text) in [
            ("4096-4byte-utf8", "😀".repeat(TTS_MAX_INPUT_CHARS)),
            ("4096-json-quotes", "\"".repeat(TTS_MAX_INPUT_CHARS)),
            ("4096-json-control-u0001", "\u{0001}".repeat(TTS_MAX_INPUT_CHARS - 1) + "a"),
        ] {
            assert_eq!(text.chars().count(), TTS_MAX_INPUT_CHARS, "{label}");
            let req = SidecarTtsRequest {
                request_id: format!("boundary-{label}-{}", "x".repeat(48)),
                text,
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: Some(256),
                utterance_seed: 99,
                piece_index_offset: 7,
                deadline_ms: 60_000,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            };
            let wire_len = serde_json::to_vec(&req)?.len();
            assert!(
                wire_len > 16 * 1024 || label == "4096-json-quotes",
                "{label} wire_len={wire_len}"
            );
            assert!(wire_len <= TTS_MAX_REQUEST_BYTES, "{label} wire_len={wire_len}");
            let mut stream = client.start_tts_stream(&req).await?;
            let mut saw_done = false;
            while let Some(ev) = stream.next_event(Some(Duration::from_secs(5))).await? {
                if matches!(ev, SidecarTtsStreamEvent::Done(_)) {
                    saw_done = true;
                }
            }
            assert!(saw_done, "{label} must complete cleanly");
        }

        // 4,097 characters MUST still be rejected with BadRequestParam(param="input")!
        let over_req = SidecarTtsRequest {
            request_id: "boundary-4097".into(),
            text: "a".repeat(TTS_MAX_INPUT_CHARS + 1),
            voice: Some("vivian".into()),
            language: Some("english".into()),
            instructions: None,
            stream: true,
            max_piece_chars: None,
            utterance_seed: 1,
            piece_index_offset: 0,
            deadline_ms: 0,
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        };
        let err = client.start_tts_stream(&over_req).await.err().unwrap();
        assert!(
            matches!(err, SidecarRpcClientError::BadRequestParam { param: Some(ref p), .. } if p == "input"),
            "expected BadRequestParam(input) for 4097 chars, got {err:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn tts_queued_cancel_with_enabled_notify_never_loses_wakeup() -> Result<()> {
        // Review #4869 Important #4: hammer rapid queued-cancel cycles while holder holds the
        // sole permit so pre-registered `enable()` before flag check never loses a wakeup!
        let secret = SidecarAuthSecret::from_bytes([0x67; 32]);
        let plan_hash = [0x68; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let holder_entered = Arc::new(Notify::new());
        let holder_release = Arc::new(AtomicBool::new(false));
        let mut h = TtsMockHandler::basic(&plan_hex);
        h.pre_synth_entered = Some(Arc::clone(&holder_entered));
        h.pre_synth_release = Some(Arc::clone(&holder_release));
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(h),
        )?;
        let client = SidecarRpcClient::new(server.address(), secret, plan_hash);

        let mut holder = client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: "q-holder".into(),
                text: "Hold sole permit.".into(),
                voice: Some("vivian".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 1,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: true,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        tokio::time::timeout(Duration::from_secs(5), holder_entered.notified()).await?;

        for iter in 0..10u32 {
            let rid = format!("q-rapid-{iter}");
            let mut queued = client
                .start_tts_stream(&SidecarTtsRequest {
                    request_id: rid.clone(),
                    text: "Queued.".into(),
                    voice: Some("vivian".into()),
                    language: Some("english".into()),
                    instructions: None,
                    stream: true,
                    max_piece_chars: None,
                    utterance_seed: iter as u64,
                    piece_index_offset: 0,
                    deadline_ms: 0,
                    count_utterance: true,
                    inject_prelaunch_alloc_failure: false,
                })
                .await?;
            // Cancel immediately after ADMITTED (racing right against exec_permit loop entry!)
            let ack = client.cancel_tts(&rid).await?;
            assert!(ack.found, "iter {iter} must be registered");
            let ev = queued.next_event(Some(Duration::from_secs(2))).await;
            assert!(
                matches!(ev, Err(SidecarRpcClientError::Cancelled)),
                "iter {iter} expected Cancelled without lost wakeup, got {ev:?}"
            );
        }
        assert_eq!(server.tts_cancel_metrics().snapshot().queued, 10);
        holder_release.store(true, Ordering::Release);
        while let Some(_) = holder.next_event(Some(Duration::from_secs(5))).await? {}
        Ok(())
    }
}
