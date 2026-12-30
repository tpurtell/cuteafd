//! Framed TCP + optional `ibverbs`/RoCE `M2AF` transport and `magi2-sparkd` worker server.
//!
//! Wire framing contract:
//! - Full-width MAGI-2 MoE waves (`head_dim == 512`) cross the wire using the EXACT frozen
//!   64-byte `M2afHeader` (`b"M2AF"`) + raw little-endian BF16 payload + 16-byte `M2afTrailer`
//!   (`seq` + 7 zero bytes + `0xA5` sentinel), verified by `M2afFifoValidator` on both endpoints!
//! - Compact test geometries (`head_dim != 512`) use `M2AX` (64-byte header + payload + 16B trailer)
//!   preserving identical slot/seq/mask/sentinel verification.
//! - Spark-distributed attention offload uses `M2AT` (32-byte header + serialized `WirePacket` + 16B trailer).
//! - Control / health / cancellation / clean teardown uses `M2AC` (16-byte header + JSON).

use anyhow::{bail, ensure, Context, Result};
use magi2_core::config::MOE_HEAD_DIM;
use magi2_core::m2af::{
    M2afFifoValidator, M2afFrameKind, M2afHeader, M2afTrailer, M2AF_HEADER_BYTES, M2AF_MAGIC,
    M2AF_RING_DEPTH, M2AF_TRAILER_BYTES, M2AF_VERSION,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const M2AX_MAGIC: [u8; 4] = *b"M2AX";
pub const M2AT_MAGIC: [u8; 4] = *b"M2AT";
pub const M2AC_MAGIC: [u8; 4] = *b"M2AC";

pub const M2AT_HEADER_BYTES: usize = 32;
pub const M2AC_HEADER_BYTES: usize = 16;
pub const M2AC_MAX_JSON_BYTES: u32 = 4 * 1024 * 1024;
pub const M2AF_MAX_PAYLOAD_BYTES: u32 = 256 * 1024 * 1024;

pub const CTRL_OP_PING: u16 = 1;
pub const CTRL_OP_CANCEL_SESSION: u16 = 2;
pub const CTRL_OP_SHUTDOWN: u16 = 3;
pub const CTRL_OP_UPGRADE_ROCE: u16 = 4;
pub const CTRL_OP_REPLY_OK: u16 = 0x8000;
pub const CTRL_OP_REPLY_ERR: u16 = 0xFFFF;

/// Selectable fabric transport mode for `M2AF` coordinator <-> Spark links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum M2afTransportMode {
    Tcp,
    RoceIbverbs,
    Auto,
}

impl M2afTransportMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "tcp" => Ok(Self::Tcp),
            "roce" | "ibverbs" | "roce_ibverbs" => Ok(Self::RoceIbverbs),
            "auto" => Ok(Self::Auto),
            other => bail!("unsupported M2AF transport mode {other:?} (expected tcp|roce|auto)"),
        }
    }

    /// Probes `/sys/class/infiniband` (CPU-only, zero GPU/CUDA calls) to check if `ibverbs`/RoCE
    /// HCAs are present on this host.
    pub fn probe_roce_ibverbs_available() -> bool {
        let ib_dir = Path::new("/sys/class/infiniband");
        if !ib_dir.is_dir() {
            return false;
        }
        std::fs::read_dir(ib_dir)
            .map(|mut it| it.next().is_some())
            .unwrap_or(false)
    }

    pub fn resolve(self) -> Self {
        match self {
            Self::Tcp => Self::Tcp,
            Self::RoceIbverbs => Self::RoceIbverbs,
            Self::Auto => {
                if crate::roce_m2af::probe_roce_ibverbs_runtime() {
                    Self::RoceIbverbs
                } else {
                    Self::Tcp
                }
            }
        }
    }
}

/// Metadata returned by a `magi2-sparkd` worker on `M2AC Ping`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkWorkerInfo {
    pub rank: u8,
    pub world: u8,
    pub head_mask: u16,
    pub owned_heads: Vec<u8>,
    pub owned_attn_q_heads: Vec<usize>,
    pub owned_attn_kv_heads: Vec<usize>,
    pub backend_name: String,
    pub transport_mode: M2afTransportMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CancelSessionMsg {
    session: u64,
    reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ErrorMsg {
    error: String,
}

/// Unified MoE wave request crossing `M2AF` (`head_dim == 512`) or `M2AX` (compact test geometry).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeWaveRequest {
    pub session: u64,
    pub seq: u64,
    pub step: u16,
    pub layer: u16,
    pub origin: u8,
    pub owner: u8,
    pub head_mask: u16,
    pub row_start: u32,
    pub live_rows: u32,
    pub head_dim: u16,
    pub plan_tag: u64,
    pub request_id: u64,
    pub payload_bf16: Vec<u16>,
}

impl MoeWaveRequest {
    pub fn slot(&self) -> u8 {
        (self.seq % u64::from(M2AF_RING_DEPTH)) as u8
    }

    pub fn num_heads(&self) -> u8 {
        self.head_mask.count_ones() as u8
    }

    pub fn expected_tensor_bytes(&self) -> Result<u32> {
        let bytes = u64::from(self.live_rows)
            .checked_mul(u64::from(self.num_heads()))
            .and_then(|v| v.checked_mul(u64::from(self.head_dim)))
            .and_then(|v| v.checked_mul(2))
            .context("MoeWaveRequest tensor_bytes overflow")?;
        u32::try_from(bytes).context("MoeWaveRequest tensor_bytes exceeds u32")
    }

    pub fn to_m2af_header(&self, kind: M2afFrameKind) -> Result<M2afHeader> {
        ensure!(
            usize::from(self.head_dim) == MOE_HEAD_DIM,
            "M2afHeader requires head_dim={MOE_HEAD_DIM}, got {}",
            self.head_dim
        );
        Ok(M2afHeader::new(
            kind,
            self.session,
            self.seq,
            self.step,
            self.layer,
            self.origin,
            self.owner,
            self.head_mask,
            self.row_start,
            self.live_rows,
            self.plan_tag,
            self.request_id,
        )?)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeWaveReply {
    pub seq: u64,
    pub layer: u16,
    pub head_mask: u16,
    pub live_rows: u32,
    pub head_dim: u16,
    pub m2af_strict_64b_verified: bool,
    pub payload_bf16: Vec<u16>,
}

/// Spark-distributed attention offload frame (`M2AT`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkAttentionRequest {
    pub rtx_rank: u8,
    pub spark_rank: u8,
    pub layer: u16,
    pub step: u16,
    pub seq: u64,
    pub payload: Vec<u8>,
}

pub(crate) fn encode_bf16_le_into(slice: &[u16], dst: &mut [u8]) -> Result<()> {
    let byte_len = slice
        .len()
        .checked_mul(2)
        .context("BF16 byte_len overflow")?;
    ensure!(
        dst.len() == byte_len,
        "BF16 encode dst len {} != expected {byte_len}",
        dst.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` has identical little-endian representation; lengths verified equal and non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr().cast::<u8>(), dst.as_mut_ptr(), byte_len);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (&v, chunk) in slice.iter().zip(dst.chunks_exact_mut(2)) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(())
}

pub(crate) fn encode_bf16_le(slice: &[u16]) -> Vec<u8> {
    let byte_len = slice.len() * 2;
    let mut out = Vec::with_capacity(byte_len);
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `out` has capacity `byte_len`; `copy_nonoverlapping` initializes all `byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr().cast::<u8>(), out.as_mut_ptr(), byte_len);
            out.set_len(byte_len);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub(crate) fn decode_bf16_le(bytes: &[u8]) -> Result<Vec<u16>> {
    ensure!(bytes.len() % 2 == 0, "odd BF16 payload byte length {}", bytes.len());
    let elems = bytes.len() / 2;
    let mut out: Vec<u16> = Vec::with_capacity(elems);
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `out` has capacity `elems` (`bytes.len()` bytes); `copy_nonoverlapping` initializes all elements.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
            out.set_len(elems);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for chunk in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
    }
    Ok(out)
}

pub(crate) fn encode_m2ax_header(
    req: &MoeWaveRequest,
    kind: M2afFrameKind,
) -> Result<[u8; M2AF_HEADER_BYTES]> {
    let h = req.num_heads();
    ensure!(h > 0 && h <= 16, "invalid head count {h}");
    ensure!(req.live_rows > 0, "zero live_rows");
    let tensor_bytes = req.expected_tensor_bytes()?;
    let mut buf = [0u8; M2AF_HEADER_BYTES];
    buf[0..4].copy_from_slice(&M2AX_MAGIC);
    buf[4..6].copy_from_slice(&M2AF_VERSION.to_le_bytes());
    buf[6] = kind as u8;
    buf[7] = 0;
    buf[8..16].copy_from_slice(&req.session.to_le_bytes());
    buf[16..24].copy_from_slice(&req.seq.to_le_bytes());
    buf[24..26].copy_from_slice(&req.step.to_le_bytes());
    buf[26..28].copy_from_slice(&req.layer.to_le_bytes());
    buf[28] = req.origin;
    buf[29] = req.owner;
    buf[30] = req.slot();
    buf[31] = h;
    buf[32..34].copy_from_slice(&req.head_mask.to_le_bytes());
    buf[34..36].copy_from_slice(&req.head_dim.to_le_bytes());
    buf[36..40].copy_from_slice(&req.row_start.to_le_bytes());
    buf[40..44].copy_from_slice(&req.live_rows.to_le_bytes());
    buf[44..48].copy_from_slice(&tensor_bytes.to_le_bytes());
    buf[48..56].copy_from_slice(&req.plan_tag.to_le_bytes());
    buf[56..64].copy_from_slice(&req.request_id.to_le_bytes());
    Ok(buf)
}

pub(crate) fn decode_m2ax_header(
    buf: &[u8; M2AF_HEADER_BYTES],
) -> Result<(M2afFrameKind, MoeWaveRequest, u32)> {
    ensure!(&buf[0..4] == &M2AX_MAGIC, "bad M2AX magic");
    let ver = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    ensure!(ver == M2AF_VERSION, "unsupported M2AX version {ver}");
    let kind = M2afFrameKind::from_u8(buf[6])?;
    ensure!(buf[7] == 0, "non-zero M2AX flags");
    let session = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let seq = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let step = u16::from_le_bytes(buf[24..26].try_into().unwrap());
    let layer = u16::from_le_bytes(buf[26..28].try_into().unwrap());
    let origin = buf[28];
    let owner = buf[29];
    let slot = buf[30];
    let h = buf[31];
    let head_mask = u16::from_le_bytes(buf[32..34].try_into().unwrap());
    let head_dim = u16::from_le_bytes(buf[34..36].try_into().unwrap());
    let row_start = u32::from_le_bytes(buf[36..40].try_into().unwrap());
    let live_rows = u32::from_le_bytes(buf[40..44].try_into().unwrap());
    let tensor_bytes = u32::from_le_bytes(buf[44..48].try_into().unwrap());
    let plan_tag = u64::from_le_bytes(buf[48..56].try_into().unwrap());
    let request_id = u64::from_le_bytes(buf[56..64].try_into().unwrap());

    ensure!(
        slot == (seq % u64::from(M2AF_RING_DEPTH)) as u8,
        "M2AX slot mismatch"
    );
    ensure!(head_mask.count_ones() == u32::from(h), "M2AX head_mask count mismatch");
    ensure!(tensor_bytes <= M2AF_MAX_PAYLOAD_BYTES, "M2AX payload exceeds max");

    let req = MoeWaveRequest {
        session,
        seq,
        step,
        layer,
        origin,
        owner,
        head_mask,
        row_start,
        live_rows,
        head_dim,
        plan_tag,
        request_id,
        payload_bf16: Vec::new(),
    };
    ensure!(
        req.expected_tensor_bytes()? == tensor_bytes,
        "M2AX tensor_bytes mismatch"
    );
    Ok((kind, req, tensor_bytes))
}

fn write_ctrl_frame<W: Write>(w: &mut W, op: u16, json: &[u8]) -> Result<()> {
    let json_len = u32::try_from(json.len()).context("M2AC json overflow")?;
    ensure!(json_len <= M2AC_MAX_JSON_BYTES, "M2AC json exceeds limit");
    let mut hdr = [0u8; M2AC_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&M2AC_MAGIC);
    hdr[4..6].copy_from_slice(&M2AF_VERSION.to_le_bytes());
    hdr[6..8].copy_from_slice(&op.to_le_bytes());
    hdr[8..12].copy_from_slice(&json_len.to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(json)?;
    w.flush()?;
    Ok(())
}

fn read_ctrl_after_magic<R: Read>(r: &mut R) -> Result<(u16, Vec<u8>)> {
    let mut rest = [0u8; M2AC_HEADER_BYTES - 4];
    r.read_exact(&mut rest)?;
    let ver = u16::from_le_bytes(rest[0..2].try_into().unwrap());
    ensure!(ver == M2AF_VERSION, "bad M2AC version {ver}");
    let op = u16::from_le_bytes(rest[2..4].try_into().unwrap());
    let json_len = u32::from_le_bytes(rest[4..8].try_into().unwrap());
    ensure!(json_len <= M2AC_MAX_JSON_BYTES, "M2AC json exceeds cap");
    let mut body = vec![0u8; json_len as usize];
    r.read_exact(&mut body)?;
    Ok((op, body))
}

fn write_m2at_frame<W: Write>(
    w: &mut W,
    kind: M2afFrameKind,
    req: &SparkAttentionRequest,
) -> Result<()> {
    let payload_len = u32::try_from(req.payload.len()).context("M2AT payload overflow")?;
    ensure!(payload_len <= M2AF_MAX_PAYLOAD_BYTES, "M2AT payload exceeds cap");
    let mut hdr = [0u8; M2AT_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&M2AT_MAGIC);
    hdr[4..6].copy_from_slice(&M2AF_VERSION.to_le_bytes());
    hdr[6] = kind as u8;
    hdr[7] = req.rtx_rank;
    hdr[8] = req.spark_rank;
    hdr[9] = 0;
    hdr[10..12].copy_from_slice(&req.layer.to_le_bytes());
    hdr[12..14].copy_from_slice(&req.step.to_le_bytes());
    hdr[14..16].copy_from_slice(&0u16.to_le_bytes());
    hdr[16..24].copy_from_slice(&req.seq.to_le_bytes());
    hdr[24..28].copy_from_slice(&payload_len.to_le_bytes());
    hdr[28..32].copy_from_slice(&0u32.to_le_bytes());
    let tr = M2afTrailer::new(req.seq).encode();
    w.write_all(&hdr)?;
    w.write_all(&req.payload)?;
    w.write_all(&tr)?;
    w.flush()?;
    Ok(())
}

fn read_m2at_after_magic<R: Read>(r: &mut R) -> Result<(M2afFrameKind, SparkAttentionRequest)> {
    let mut rest = [0u8; M2AT_HEADER_BYTES - 4];
    r.read_exact(&mut rest)?;
    let ver = u16::from_le_bytes(rest[0..2].try_into().unwrap());
    ensure!(ver == M2AF_VERSION, "bad M2AT version {ver}");
    let kind = M2afFrameKind::from_u8(rest[2])?;
    let rtx_rank = rest[3];
    let spark_rank = rest[4];
    let layer = u16::from_le_bytes(rest[6..8].try_into().unwrap());
    let step = u16::from_le_bytes(rest[8..10].try_into().unwrap());
    let seq = u64::from_le_bytes(rest[12..20].try_into().unwrap());
    let payload_len = u32::from_le_bytes(rest[20..24].try_into().unwrap());
    ensure!(payload_len <= M2AF_MAX_PAYLOAD_BYTES, "M2AT payload exceeds cap");

    let mut payload = vec![0u8; payload_len as usize];
    r.read_exact(&mut payload)?;
    let mut tr_buf = [0u8; M2AF_TRAILER_BYTES];
    r.read_exact(&mut tr_buf)?;
    M2afTrailer::decode(&tr_buf, seq)?;

    Ok((
        kind,
        SparkAttentionRequest {
            rtx_rank,
            spark_rank,
            layer,
            step,
            seq,
            payload,
        },
    ))
}

/// Pluggable execution handler backing `TcpM2afWorkerServer` (`magi2-sparkd`).
pub trait M2afSparkHandler: Send + Sync {
    fn worker_info(&self) -> SparkWorkerInfo;

    /// Executes ONLY this Spark worker's statically owned MoE heads on packed BF16 input.
    fn handle_moe_wave(&self, req: &MoeWaveRequest) -> Result<Vec<u16>>;

    /// Optional Spark-distributed attention handler (`spark_attn_heads > 0`).
    fn handle_attention(&self, _req: &SparkAttentionRequest) -> Result<Vec<u8>> {
        bail!("Spark worker has no attention offload heads configured")
    }
}

/// Telemetry counters observed on a `TcpM2afWorkerServer`.
#[derive(Debug, Default)]
pub struct WorkerServerStats {
    pub connections_accepted: AtomicU64,
    pub m2af_strict_frames_served: AtomicU64,
    pub m2ax_frames_served: AtomicU64,
    pub m2at_attn_frames_served: AtomicU64,
    pub cancelled_sessions_count: AtomicU64,
}

/// Real framed TCP `M2AF` worker server powering `magi2-sparkd` and `cuteafd-magi2 spark-worker`.
pub struct TcpM2afWorkerServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    handler: Arc<dyn M2afSparkHandler>,
    cancelled_sessions: Arc<Mutex<BTreeSet<u64>>>,
    stats: Arc<WorkerServerStats>,
}

impl TcpM2afWorkerServer {
    pub fn bind(addr: &str, handler: Arc<dyn M2afSparkHandler>) -> Result<Self> {
        let listener = TcpListener::bind(addr)
            .with_context(|| format!("bind magi2-sparkd TCP listener on {addr}"))?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            local_addr,
            handler,
            cancelled_sessions: Arc::new(Mutex::new(BTreeSet::new())),
            stats: Arc::new(WorkerServerStats::default()),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn stats(&self) -> Arc<WorkerServerStats> {
        Arc::clone(&self.stats)
    }

    /// Serves concurrent coordinator TCP connections until `shutdown` becomes `true` (via SIGTERM
    /// or `M2AC Shutdown`), cleanly joining every connection worker thread before returning!
    pub fn serve_until(&self, shutdown: Arc<AtomicBool>) -> Result<()> {
        let mut children: Vec<JoinHandle<()>> = Vec::new();
        while !shutdown.load(Ordering::Acquire) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    self.stats
                        .connections_accepted
                        .fetch_add(1, Ordering::Relaxed);
                    let handler = Arc::clone(&self.handler);
                    let cancelled = Arc::clone(&self.cancelled_sessions);
                    let stop = Arc::clone(&shutdown);
                    let stats = Arc::clone(&self.stats);
                    let handle = thread::spawn(move || {
                        let _ = handle_worker_connection(stream, handler, cancelled, stop, stats);
                    });
                    children.push(handle);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    return Err(e.into());
                }
            }
            // Reap finished connection threads opportunistically
            children.retain(|h| !h.is_finished());
        }
        for h in children {
            let _ = h.join();
        }
        Ok(())
    }
}

fn read_magic_with_shutdown(
    stream: &mut TcpStream,
    shutdown: &AtomicBool,
) -> io::Result<Option<[u8; 4]>> {
    let mut magic = [0u8; 4];
    let mut filled = 0usize;
    while filled < 4 {
        if shutdown.load(Ordering::Acquire) {
            return Ok(None);
        }
        match stream.read(&mut magic[filled..]) {
            Ok(0) => return Ok(None), // clean EOF
            Ok(n) => filled += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(Some(magic))
}

fn handle_worker_connection(
    mut stream: TcpStream,
    handler: Arc<dyn M2afSparkHandler>,
    cancelled_sessions: Arc<Mutex<BTreeSet<u64>>>,
    shutdown: Arc<AtomicBool>,
    stats: Arc<WorkerServerStats>,
) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_millis(50)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let info = handler.worker_info();

    loop {
        let magic = match read_magic_with_shutdown(&mut stream, &shutdown)? {
            Some(m) => m,
            None => break,
        };

        if magic == M2AF_MAGIC {
            // Exact frozen 64-byte M2AF header + BF16 payload + 16-byte 0xA5 trailer!
            let mut hdr_buf = [0u8; M2AF_HEADER_BYTES];
            hdr_buf[0..4].copy_from_slice(&magic);
            stream.read_exact(&mut hdr_buf[4..])?;
            let hdr = M2afHeader::decode(&hdr_buf, Some(M2AF_MAX_PAYLOAD_BYTES))?;
            ensure!(hdr.kind == M2afFrameKind::Request, "worker expected M2AF Request");

            let mut payload_raw = vec![0u8; hdr.tensor_bytes as usize];
            stream.read_exact(&mut payload_raw)?;
            let mut tr_buf = [0u8; M2AF_TRAILER_BYTES];
            stream.read_exact(&mut tr_buf)?;
            M2afTrailer::decode(&tr_buf, hdr.seq)?;

            if cancelled_sessions.lock().unwrap().contains(&hdr.session) {
                let err = serde_json::to_vec(&ErrorMsg {
                    error: format!("session {} cancelled", hdr.session),
                })?;
                write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                continue;
            }

            if hdr.head_mask != info.head_mask || hdr.owner != info.rank {
                let err = serde_json::to_vec(&ErrorMsg {
                    error: format!(
                        "owner/head_mask mismatch: frame owner={} mask=0x{:04x}, worker rank={} mask=0x{:04x}",
                        hdr.owner, hdr.head_mask, info.rank, info.head_mask
                    ),
                })?;
                write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                continue;
            }

            let req = MoeWaveRequest {
                session: hdr.session,
                seq: hdr.seq,
                step: hdr.step,
                layer: hdr.layer,
                origin: hdr.origin,
                owner: hdr.owner,
                head_mask: hdr.head_mask,
                row_start: hdr.row_start,
                live_rows: hdr.live_rows,
                head_dim: MOE_HEAD_DIM as u16,
                plan_tag: hdr.plan_tag,
                request_id: hdr.request_id,
                payload_bf16: decode_bf16_le(&payload_raw)?,
            };

            match handler.handle_moe_wave(&req) {
                Ok(out_bf16) => {
                    let out_bytes = encode_bf16_le(&out_bf16);
                    ensure!(
                        out_bytes.len() == hdr.tensor_bytes as usize,
                        "handler output len {} != {}",
                        out_bytes.len(),
                        hdr.tensor_bytes
                    );
                    let rep_hdr = hdr.into_reply().encode();
                    let rep_tr = M2afTrailer::new(hdr.seq).encode();
                    stream.write_all(&rep_hdr)?;
                    stream.write_all(&out_bytes)?;
                    stream.write_all(&rep_tr)?;
                    stream.flush()?;
                    stats
                        .m2af_strict_frames_served
                        .fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    let err = serde_json::to_vec(&ErrorMsg {
                        error: e.to_string(),
                    })?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                }
            }
        } else if magic == M2AX_MAGIC {
            // Compact geometry MoE wave frame (preserves identical header/trailer contract)
            let mut hdr_buf = [0u8; M2AF_HEADER_BYTES];
            hdr_buf[0..4].copy_from_slice(&magic);
            stream.read_exact(&mut hdr_buf[4..])?;
            let (kind, mut req, tensor_bytes) = decode_m2ax_header(&hdr_buf)?;
            ensure!(kind == M2afFrameKind::Request, "worker expected M2AX Request");

            let mut payload_raw = vec![0u8; tensor_bytes as usize];
            stream.read_exact(&mut payload_raw)?;
            let mut tr_buf = [0u8; M2AF_TRAILER_BYTES];
            stream.read_exact(&mut tr_buf)?;
            M2afTrailer::decode(&tr_buf, req.seq)?;

            if cancelled_sessions.lock().unwrap().contains(&req.session) {
                let err = serde_json::to_vec(&ErrorMsg {
                    error: format!("session {} cancelled", req.session),
                })?;
                write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                continue;
            }

            req.payload_bf16 = decode_bf16_le(&payload_raw)?;
            match handler.handle_moe_wave(&req) {
                Ok(out_bf16) => {
                    let out_bytes = encode_bf16_le(&out_bf16);
                    ensure!(out_bytes.len() == tensor_bytes as usize, "M2AX output len mismatch");
                    let rep_hdr = encode_m2ax_header(&req, M2afFrameKind::Reply)?;
                    let rep_tr = M2afTrailer::new(req.seq).encode();
                    stream.write_all(&rep_hdr)?;
                    stream.write_all(&out_bytes)?;
                    stream.write_all(&rep_tr)?;
                    stream.flush()?;
                    stats.m2ax_frames_served.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    let err = serde_json::to_vec(&ErrorMsg {
                        error: e.to_string(),
                    })?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                }
            }
        } else if magic == M2AT_MAGIC {
            let (kind, req) = read_m2at_after_magic(&mut stream)?;
            ensure!(kind == M2afFrameKind::Request, "worker expected M2AT Request");
            match handler.handle_attention(&req) {
                Ok(out_payload) => {
                    let rep = SparkAttentionRequest {
                        rtx_rank: req.rtx_rank,
                        spark_rank: req.spark_rank,
                        layer: req.layer,
                        step: req.step,
                        seq: req.seq,
                        payload: out_payload,
                    };
                    write_m2at_frame(&mut stream, M2afFrameKind::Reply, &rep)?;
                    stats
                        .m2at_attn_frames_served
                        .fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    let err = serde_json::to_vec(&ErrorMsg {
                        error: e.to_string(),
                    })?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                }
            }
        } else if magic == M2AC_MAGIC {
            let (op, body) = read_ctrl_after_magic(&mut stream)?;
            match op {
                CTRL_OP_PING => {
                    let json = serde_json::to_vec(&info)?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_OK, &json)?;
                }
                CTRL_OP_CANCEL_SESSION => {
                    let msg: CancelSessionMsg = serde_json::from_slice(&body)?;
                    cancelled_sessions.lock().unwrap().insert(msg.session);
                    stats
                        .cancelled_sessions_count
                        .fetch_add(1, Ordering::Relaxed);
                    let ack = serde_json::to_vec(&serde_json::json!({
                        "cancelled_session": msg.session,
                        "reason": msg.reason,
                    }))?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_OK, &ack)?;
                }
                CTRL_OP_SHUTDOWN => {
                    let ack = serde_json::to_vec(&serde_json::json!({"shutting_down": true}))?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_OK, &ack)?;
                    shutdown.store(true, Ordering::Release);
                    break;
                }
                CTRL_OP_UPGRADE_ROCE => {
                    if info.transport_mode == M2afTransportMode::Tcp
                        || !crate::roce_m2af::probe_roce_ibverbs_runtime()
                    {
                        let err = serde_json::to_vec(&ErrorMsg {
                            error: format!(
                                "spark{} RoCE ibverbs upgrade unavailable (worker transport_mode={:?})",
                                info.rank, info.transport_mode
                            ),
                        })?;
                        write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                        continue;
                    }
                    let peer_cfg: crate::roce_m2af::RoceDeviceConfig =
                        serde_json::from_slice(&body).unwrap_or_default();
                    // Never inherit the coordinator's local HCA name or GID index: resolve this
                    // Spark worker's OWN HCA/port/GID matched to `stream.local_addr()`!
                    let worker_cfg = crate::roce_m2af::RoceDeviceConfig {
                        device_name: None,
                        port_num: 1,
                        gid_index: None,
                        max_payload_bytes: peer_cfg.max_payload_bytes,
                        wait_policy: peer_cfg.wait_policy,
                    };
                    let ack = serde_json::to_vec(&serde_json::json!({
                        "roce_ready": true,
                        "rank": info.rank,
                    }))?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_OK, &ack)?;
                    // Hand off data-plane wave loop to real `libibverbs.so.1` RC QP + single MR!
                    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
                    let mut lane = crate::roce_m2af::open_real_roce_m2af_lane(
                        &mut stream,
                        &worker_cfg,
                        true,
                        info.rank,
                    )?;
                    while !shutdown.load(Ordering::Acquire) {
                        match lane.serve_one_moe_wave_until_shutdown(handler.as_ref(), &shutdown) {
                            Ok(Some(true)) => {
                                stats
                                    .m2af_strict_frames_served
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(Some(false)) => {
                                stats.m2ax_frames_served.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(None) => break,
                            Err(e) => {
                                tracing::warn!(
                                    rank = info.rank,
                                    error = %e,
                                    "RoCE M2AF worker lane ended"
                                );
                                break;
                            }
                        }
                    }
                    lane.shutdown();
                    break;
                }
                other => {
                    let err = serde_json::to_vec(&ErrorMsg {
                        error: format!("unknown M2AC op 0x{other:04x}"),
                    })?;
                    write_ctrl_frame(&mut stream, CTRL_OP_REPLY_ERR, &err)?;
                }
            }
        } else {
            bail!("invalid frame magic {:?}", magic);
        }
    }

    Ok(())
}

struct TcpM2afConn {
    stream: TcpStream,
    fifo: M2afFifoValidator,
    roce_lane: Option<crate::roce_m2af::RoceM2afLane<crate::roce_m2af::RealIbverbsEndpoint>>,
    active_mode: M2afTransportMode,
    poisoned: bool,
}

/// Thread-safe framed TCP / dynamic `libibverbs.so.1` RoCE `M2AF` client connecting a coordinator
/// rank to one `magi2-sparkd` worker.
pub struct TcpM2afClient {
    pub spark_rank: u8,
    pub endpoint: String,
    conn: Mutex<TcpM2afConn>,
}

impl TcpM2afClient {
    pub fn connect(endpoint: impl Into<String>, spark_rank: u8) -> Result<Self> {
        Self::connect_with_mode(endpoint, spark_rank, M2afTransportMode::Tcp, None)
    }

    /// Connects to `magi2-sparkd` under the requested `M2afTransportMode`:
    /// - `Tcp`: framed TCP `M2AF`/`M2AX`
    /// - `RoceIbverbs`: requires real `libibverbs.so.1` RC QP upgrade; fails closed if absent!
    /// - `Auto`: upgrades to real `libibverbs.so.1` RoCE RC QP when both sides support it,
    ///   cleanly falling back to framed TCP `M2AF` when RDMA is unavailable.
    pub fn connect_with_mode(
        endpoint: impl Into<String>,
        spark_rank: u8,
        mode: M2afTransportMode,
        roce_cfg: Option<crate::roce_m2af::RoceDeviceConfig>,
    ) -> Result<Self> {
        let ep = endpoint.into();
        let clean = ep.strip_prefix("tcp://").unwrap_or(&ep);
        let addr = clean
            .to_socket_addrs()
            .with_context(|| format!("resolve magi2-sparkd endpoint {ep}"))?
            .next()
            .with_context(|| format!("no socket address for {ep}"))?;
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
            .with_context(|| format!("connect to magi2-sparkd spark{spark_rank} at {ep}"))?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(60)))?;
        stream.set_write_timeout(Some(Duration::from_secs(60)))?;

        let negotiated = crate::roce_m2af::negotiate_m2af_transport_mode(mode, None)?;
        let mut roce_lane = None;
        let mut active_mode = M2afTransportMode::Tcp;

        if negotiated == M2afTransportMode::RoceIbverbs {
            let cfg = roce_cfg.unwrap_or_default();
            let req_body = serde_json::to_vec(&cfg)?;
            write_ctrl_frame(&mut stream, CTRL_OP_UPGRADE_ROCE, &req_body)?;
            let mut magic = [0u8; 4];
            stream.read_exact(&mut magic)?;
            ensure!(magic == M2AC_MAGIC, "expected M2AC RoCE upgrade reply");
            let (op, rep_body) = read_ctrl_after_magic(&mut stream)?;
            if op == CTRL_OP_REPLY_OK {
                match crate::roce_m2af::open_real_roce_m2af_lane(
                    &mut stream,
                    &cfg,
                    false,
                    spark_rank,
                ) {
                    Ok(lane) => {
                        roce_lane = Some(lane);
                        active_mode = M2afTransportMode::RoceIbverbs;
                    }
                    Err(e) if mode == M2afTransportMode::RoceIbverbs => return Err(e),
                    Err(e) => {
                        tracing::warn!(
                            spark_rank,
                            error = %e,
                            "RoCE ibverbs lane bootstrap failed in Auto mode; reopening framed TCP M2AF"
                        );
                        stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))?;
                        stream.set_nodelay(true)?;
                        stream.set_read_timeout(Some(Duration::from_secs(60)))?;
                        stream.set_write_timeout(Some(Duration::from_secs(60)))?;
                    }
                }
            } else {
                let err_msg = serde_json::from_slice::<ErrorMsg>(&rep_body)
                    .map(|e| e.error)
                    .unwrap_or_else(|_| String::from_utf8_lossy(&rep_body).into_owned());
                if mode == M2afTransportMode::RoceIbverbs {
                    bail!(
                        "spark{spark_rank} rejected RoCE ibverbs upgrade (fail-closed): {err_msg}"
                    );
                }
                tracing::info!(
                    spark_rank,
                    reason = %err_msg,
                    "Auto mode falling back cleanly to framed TCP M2AF"
                );
            }
        }

        Ok(Self {
            spark_rank,
            endpoint: ep,
            conn: Mutex::new(TcpM2afConn {
                stream,
                fifo: M2afFifoValidator::new(M2AF_MAX_PAYLOAD_BYTES),
                roce_lane,
                active_mode,
                poisoned: false,
            }),
        })
    }

    pub fn active_transport_mode(&self) -> M2afTransportMode {
        self.conn.lock().unwrap().active_mode
    }

    pub fn roce_telemetry(&self) -> Option<crate::roce_m2af::RoceLaneTelemetry> {
        self.conn
            .lock()
            .unwrap()
            .roce_lane
            .as_ref()
            .map(|l| l.telemetry().clone())
    }

    fn open_control_stream(&self) -> Result<TcpStream> {
        let clean = self
            .endpoint
            .strip_prefix("tcp://")
            .unwrap_or(&self.endpoint);
        let addr = clean
            .to_socket_addrs()
            .with_context(|| format!("resolve control endpoint {}", self.endpoint))?
            .next()
            .with_context(|| format!("no socket address for {}", self.endpoint))?;
        let s = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
            .with_context(|| format!("connect M2AC control to spark{}", self.spark_rank))?;
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(Duration::from_secs(15)))?;
        s.set_write_timeout(Some(Duration::from_secs(15)))?;
        Ok(s)
    }

    pub fn ping(&self) -> Result<SparkWorkerInfo> {
        let mut c = self.conn.lock().unwrap();
        let mut ctrl_opt = if c.roce_lane.is_some() {
            Some(self.open_control_stream()?)
        } else {
            None
        };
        let s: &mut TcpStream = ctrl_opt.as_mut().unwrap_or(&mut c.stream);
        write_ctrl_frame(s, CTRL_OP_PING, b"{}")?;
        let mut magic = [0u8; 4];
        s.read_exact(&mut magic)?;
        ensure!(magic == M2AC_MAGIC, "expected M2AC Ping reply");
        let (op, body) = read_ctrl_after_magic(s)?;
        if op == CTRL_OP_REPLY_ERR {
            let err: ErrorMsg = serde_json::from_slice(&body)?;
            bail!("spark{} ping error: {}", self.spark_rank, err.error);
        }
        ensure!(op == CTRL_OP_REPLY_OK, "unexpected M2AC reply op 0x{op:04x}");
        Ok(serde_json::from_slice(&body)?)
    }

    pub fn cancel_session(&self, session: u64, reason: &str) -> Result<()> {
        let mut c = self.conn.lock().unwrap();
        let mut ctrl_opt = if c.roce_lane.is_some() {
            Some(self.open_control_stream()?)
        } else {
            None
        };
        let s: &mut TcpStream = ctrl_opt.as_mut().unwrap_or(&mut c.stream);
        let body = serde_json::to_vec(&CancelSessionMsg {
            session,
            reason: reason.to_string(),
        })?;
        write_ctrl_frame(s, CTRL_OP_CANCEL_SESSION, &body)?;
        let mut magic = [0u8; 4];
        s.read_exact(&mut magic)?;
        ensure!(magic == M2AC_MAGIC, "expected M2AC CancelSession reply");
        let (op, rep) = read_ctrl_after_magic(s)?;
        if op == CTRL_OP_REPLY_ERR {
            let err: ErrorMsg = serde_json::from_slice(&rep)?;
            bail!("spark{} cancel error: {}", self.spark_rank, err.error);
        }
        ensure!(op == CTRL_OP_REPLY_OK, "unexpected cancel reply op 0x{op:04x}");
        Ok(())
    }

    pub fn shutdown_worker(&self) -> Result<()> {
        let mut c = self.conn.lock().unwrap();
        let mut ctrl_opt = if c.roce_lane.is_some() {
            Some(self.open_control_stream()?)
        } else {
            None
        };
        let s: &mut TcpStream = ctrl_opt.as_mut().unwrap_or(&mut c.stream);
        write_ctrl_frame(s, CTRL_OP_SHUTDOWN, b"{}")?;
        let mut magic = [0u8; 4];
        s.read_exact(&mut magic)?;
        ensure!(magic == M2AC_MAGIC, "expected M2AC Shutdown reply");
        let (op, _) = read_ctrl_after_magic(s)?;
        ensure!(op == CTRL_OP_REPLY_OK, "unexpected shutdown reply op 0x{op:04x}");
        Ok(())
    }

    /// Sends one MoE wave frame (`M2AF` exact 64B header + payload + 16B trailer when
    /// `head_dim == 512`, or `M2AX` for compact test geometry) over the active RoCE RC QP or TCP
    /// link and reads & validates the reply.
    pub fn exchange_moe_wave(&self, req: &MoeWaveRequest) -> Result<MoeWaveReply> {
        let mut c = self.conn.lock().unwrap();
        ensure!(!c.poisoned, "TcpM2afClient spark{} is poisoned", self.spark_rank);
        if let Some(lane) = c.roce_lane.as_mut() {
            let res = lane.exchange_moe_wave(req);
            if res.is_err() {
                c.poisoned = true;
            }
            return res;
        }

        let payload_bytes = encode_bf16_le(&req.payload_bf16);
        let expected_len = req.expected_tensor_bytes()? as usize;
        ensure!(
            payload_bytes.len() == expected_len,
            "MoeWaveRequest payload bytes {} != expected {expected_len}",
            payload_bytes.len()
        );

        let strict_m2af = usize::from(req.head_dim) == MOE_HEAD_DIM;
        let tr_raw = M2afTrailer::new(req.seq).encode();

        if strict_m2af {
            let m2_req = req.to_m2af_header(M2afFrameKind::Request)?;
            let m2_rep = m2_req.into_reply();
            c.fifo.push_expected(m2_rep)?;
            c.stream.write_all(&m2_req.encode())?;
            c.stream.write_all(&payload_bytes)?;
            c.stream.write_all(&tr_raw)?;
            c.stream.flush()?;

            let mut magic = [0u8; 4];
            c.stream.read_exact(&mut magic)?;
            if magic == M2AC_MAGIC {
                let (op, body) = read_ctrl_after_magic(&mut c.stream)?;
                c.poisoned = true;
                let msg = if op == CTRL_OP_REPLY_ERR {
                    serde_json::from_slice::<ErrorMsg>(&body)
                        .map(|e| e.error)
                        .unwrap_or_else(|_| String::from_utf8_lossy(&body).into_owned())
                } else {
                    format!("unexpected M2AC op 0x{op:04x}")
                };
                bail!("spark{} rejected M2AF wave: {msg}", self.spark_rank);
            }
            if magic != M2AF_MAGIC {
                c.poisoned = true;
                bail!("spark{} bad reply magic {:?}", self.spark_rank, magic);
            }
            let mut rep_hdr_buf = [0u8; M2AF_HEADER_BYTES];
            rep_hdr_buf[0..4].copy_from_slice(&magic);
            c.stream.read_exact(&mut rep_hdr_buf[4..])?;

            let mut rep_payload_raw = vec![0u8; expected_len];
            c.stream.read_exact(&mut rep_payload_raw)?;
            let mut rep_tr_buf = [0u8; M2AF_TRAILER_BYTES];
            c.stream.read_exact(&mut rep_tr_buf)?;

            let total_wire = (M2AF_HEADER_BYTES + expected_len + M2AF_TRAILER_BYTES) as u64;
            if let Err(e) = c.fifo.validate_next(&rep_hdr_buf, &rep_tr_buf, total_wire) {
                c.poisoned = true;
                return Err(e.into());
            }
            Ok(MoeWaveReply {
                seq: req.seq,
                layer: req.layer,
                head_mask: req.head_mask,
                live_rows: req.live_rows,
                head_dim: req.head_dim,
                m2af_strict_64b_verified: true,
                payload_bf16: decode_bf16_le(&rep_payload_raw)?,
            })
        } else {
            let hdr_raw = encode_m2ax_header(req, M2afFrameKind::Request)?;
            c.stream.write_all(&hdr_raw)?;
            c.stream.write_all(&payload_bytes)?;
            c.stream.write_all(&tr_raw)?;
            c.stream.flush()?;

            let mut magic = [0u8; 4];
            c.stream.read_exact(&mut magic)?;
            if magic == M2AC_MAGIC {
                let (op, body) = read_ctrl_after_magic(&mut c.stream)?;
                c.poisoned = true;
                let msg = if op == CTRL_OP_REPLY_ERR {
                    serde_json::from_slice::<ErrorMsg>(&body)
                        .map(|e| e.error)
                        .unwrap_or_else(|_| String::from_utf8_lossy(&body).into_owned())
                } else {
                    format!("unexpected M2AC op 0x{op:04x}")
                };
                bail!("spark{} rejected M2AX wave: {msg}", self.spark_rank);
            }
            if magic != M2AX_MAGIC {
                c.poisoned = true;
                bail!("spark{} bad M2AX reply magic {:?}", self.spark_rank, magic);
            }
            let mut rep_hdr_buf = [0u8; M2AF_HEADER_BYTES];
            rep_hdr_buf[0..4].copy_from_slice(&magic);
            c.stream.read_exact(&mut rep_hdr_buf[4..])?;
            let (rep_kind, rep_req, rep_bytes) = decode_m2ax_header(&rep_hdr_buf)?;
            ensure!(rep_kind == M2afFrameKind::Reply, "expected M2AX Reply");
            ensure!(
                rep_req.session == req.session
                    && rep_req.seq == req.seq
                    && rep_req.layer == req.layer
                    && rep_req.head_mask == req.head_mask
                    && rep_bytes as usize == expected_len,
                "M2AX reply header mismatch"
            );

            let mut rep_payload_raw = vec![0u8; expected_len];
            c.stream.read_exact(&mut rep_payload_raw)?;
            let mut rep_tr_buf = [0u8; M2AF_TRAILER_BYTES];
            c.stream.read_exact(&mut rep_tr_buf)?;
            M2afTrailer::decode(&rep_tr_buf, req.seq)?;

            Ok(MoeWaveReply {
                seq: req.seq,
                layer: req.layer,
                head_mask: req.head_mask,
                live_rows: req.live_rows,
                head_dim: req.head_dim,
                m2af_strict_64b_verified: false,
                payload_bf16: decode_bf16_le(&rep_payload_raw)?,
            })
        }
    }

    /// Sends one Spark-distributed attention packet (`M2AT` + 16B trailer) and receives reply payload.
    pub fn exchange_attention(&self, req: &SparkAttentionRequest) -> Result<Vec<u8>> {
        let mut c = self.conn.lock().unwrap();
        ensure!(!c.poisoned, "TcpM2afClient spark{} is poisoned", self.spark_rank);
        write_m2at_frame(&mut c.stream, M2afFrameKind::Request, req)?;

        let mut magic = [0u8; 4];
        c.stream.read_exact(&mut magic)?;
        if magic == M2AC_MAGIC {
            let (_, body) = read_ctrl_after_magic(&mut c.stream)?;
            let err: ErrorMsg = serde_json::from_slice(&body)?;
            bail!("spark{} M2AT attention error: {}", self.spark_rank, err.error);
        }
        ensure!(magic == M2AT_MAGIC, "expected M2AT reply magic");
        let (kind, rep) = read_m2at_after_magic(&mut c.stream)?;
        ensure!(
            kind == M2afFrameKind::Reply && rep.seq == req.seq && rep.layer == req.layer,
            "M2AT reply mismatch"
        );
        Ok(rep.payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoHandler {
        rank: u8,
        head_mask: u16,
    }

    impl M2afSparkHandler for EchoHandler {
        fn worker_info(&self) -> SparkWorkerInfo {
            SparkWorkerInfo {
                rank: self.rank,
                world: 6,
                head_mask: self.head_mask,
                owned_heads: vec![4, 5],
                owned_attn_q_heads: vec![],
                owned_attn_kv_heads: vec![],
                backend_name: "echo_test".into(),
                transport_mode: M2afTransportMode::Tcp,
            }
        }

        fn handle_moe_wave(&self, req: &MoeWaveRequest) -> Result<Vec<u16>> {
            Ok(req.payload_bf16.iter().map(|&v| v.wrapping_add(1)).collect())
        }
    }

    #[test]
    fn tcp_m2af_64b_header_16b_trailer_roundtrip_and_cancellation_and_clean_teardown() {
        let handler = Arc::new(EchoHandler {
            rank: 0,
            head_mask: 0x0030, // heads 4, 5
        });
        let server = TcpM2afWorkerServer::bind("127.0.0.1:0", handler).unwrap();
        let addr = server.local_addr();
        let stats = server.stats();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&shutdown);
        let t = thread::spawn(move || server.serve_until(stop_clone).unwrap());

        let client = TcpM2afClient::connect(addr.to_string(), 0).unwrap();
        let info = client.ping().unwrap();
        assert_eq!(info.rank, 0);
        assert_eq!(info.head_mask, 0x0030);

        // Send exact full-width head_dim=512 M2AF 64B header + 16B trailer wave!
        let payload = vec![0x3F80u16; 4 * 2 * 512];
        let req = MoeWaveRequest {
            session: 9001,
            seq: 0,
            step: 0,
            layer: 2,
            origin: 0,
            owner: 0,
            head_mask: 0x0030,
            row_start: 0,
            live_rows: 4,
            head_dim: 512,
            plan_tag: 0xABCD,
            request_id: 7,
            payload_bf16: payload.clone(),
        };
        let rep = client.exchange_moe_wave(&req).unwrap();
        assert!(rep.m2af_strict_64b_verified);
        assert_eq!(rep.payload_bf16.len(), payload.len());
        assert_eq!(rep.payload_bf16[0], 0x3F81);
        assert_eq!(stats.m2af_strict_frames_served.load(Ordering::Relaxed), 1);

        // Cancel session -> next wave on session 9001 fails closed cleanly!
        client.cancel_session(9001, "test cancel").unwrap();
        let mut req2 = req.clone();
        req2.seq = 1;
        assert!(client.exchange_moe_wave(&req2).is_err());

        // Clean shutdown
        shutdown.store(true, Ordering::Release);
        t.join().unwrap();
    }

    #[test]
    fn transport_mode_auto_falls_back_to_tcp_and_roce_fails_closed_when_worker_tcp_only() {
        let handler = Arc::new(EchoHandler {
            rank: 0,
            head_mask: 0x0030,
        });
        let server = TcpM2afWorkerServer::bind("127.0.0.1:0", handler).unwrap();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&shutdown);
        let t = thread::spawn(move || server.serve_until(stop_clone).unwrap());

        // 1. Auto mode against TCP-only worker falls back cleanly to TCP and serves waves!
        let auto_client =
            TcpM2afClient::connect_with_mode(addr.to_string(), 0, M2afTransportMode::Auto, None)
                .unwrap();
        assert_eq!(auto_client.active_transport_mode(), M2afTransportMode::Tcp);
        let info = auto_client.ping().unwrap();
        assert_eq!(info.rank, 0);

        // 2. Explicit RoceIbverbs against TCP-only worker MUST fail closed!
        let roce_res = TcpM2afClient::connect_with_mode(
            addr.to_string(),
            0,
            M2afTransportMode::RoceIbverbs,
            None,
        );
        assert!(
            roce_res.is_err(),
            "explicit RoceIbverbs must fail closed when peer refuses RoCE upgrade"
        );

        shutdown.store(true, Ordering::Release);
        t.join().unwrap();
    }
}
