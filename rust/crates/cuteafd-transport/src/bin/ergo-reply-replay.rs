//! Step 0B wire-ingest micro-benchmark for RFC #574 (§4.1B): `ergo-reply-replay`.
//!
//! Streams Ergo's exact 8K prefill `i8` per-route partial-reply traffic (63 routed
//! layers × 3 waves = 189 waves across 6 Spark ranks -> 1 RTX coordinator) over
//! CuteAFD's real persistent RoCE RC QP transport (`SparkExperts` +
//! `serve_protocol_v2_verbs_host_with_executor`) with **zero Spark GPU compute**.
//!
//! Exact Ergo 8K prefill wire math (`ExpertGeometry::ERGO`: H=8192, K=8, E=256,
//! 63 routed layers 1..=63, `unit_rows = 2752`, `waves = [2752, 2752, 2688]`):
//! - One `(row, route)` `i8` record: `8192 + 8192/32 + 8192/64 = 8,576` B.
//! - One token row per rank (`K = 8`): `8 * 8,576 = 68,608` B.
//! - Full 2752-row wave reply per rank: `188,809,216` B payload (`188,809,312` B wire,
//!   `188,809,344` B debug-bound ring slot capacity).
//! - 189 waves × 6 ranks reply ingest (6 Sparks -> 1 RTX):
//!   `212,449,886,208` B payload / `212,449,995,072` B wire (`212.450 GB`).
//! - 189 waves × 6 ranks request egress (1 RTX -> 6 Sparks, FP8 K32 + routes + headers):
//!   `26,581,117,248` B wire (`26.581 GB`).
//! - Total coordinator NIC engine wire bytes (TX + RX):
//!   `239,031,112,320` B (`239.031 GB`, `29.18 MB/token`) — matching live `sp574-s1`
//!   measurements (`coordinator mlx5_0/1 = 239031112320`, per-rank `= 39838518720`).
//!
//! Hard stop / re-plan rule (RFC #574 §4.1B): fail-closed STOP if sustained
//! 6-Spark -> 1-RTX reply ingest is `<= 26.0 GB/s` (reporting both pure RX reply
//! ingest GB/s and bidirectional TX+RX total wire GB/s alongside wall seconds).

use anyhow::{anyhow, bail, ensure, Context, Result};
use bytes::Bytes;
use cuteafd_core::expert_geometry::PARTIAL_RESPONSE_HEADER_BYTES;
use cuteafd_core::memory_layout::{MemoryKind, Tag};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader::families::ergo::replies::PartialFormat;
use cuteafd_transport::expert::{BackboneRequest, SparkExperts, SparkWorld, V41Tp4Tcp, WaveReceipt};
use cuteafd_transport::traffic::{self, HostLoad, PortSample};
use cuteafd_transport::{
    fabric, gpu_landing_probe, load_verbs_host_native_library,
    serve_protocol_v2_tcp_listener_with_executor, serve_protocol_v2_verbs_host_with_executor,
    set_verbs_host_native_library_path, DeviceLanding, ExpertProtocolV2Request,
    ExpertProtocolV2Response, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind, GpuLandingProbe, LandingSlice, PartialReplyPlan,
    PartialWire, ProtocolV2ExecutorResponseRef, ProtocolV2ExpertExecutor,
    ProtocolV2RequestDevicePayload, SparkSessionShape, TcpTransportConfig,
    VerbsHostProtocolV2ResponsePayload, EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES,
    EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
    EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN, EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::env;
use std::ffi::c_void;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ERGO_ROUTED_LAYERS: usize = 63;
const ERGO_DEFAULT_TOKENS: usize = 8192;
const ERGO_DEFAULT_UNIT_ROWS: u32 = 2752;
const ERGO_DEFAULT_WAVES_IN_FLIGHT: usize = 3;
const ERGO_DEFAULT_RING_DEPTH: usize = 4;
const ERGO_DEFAULT_WORLD: usize = 6;
const ERGO_DEFAULT_WARMUP_WAVES: usize = 6;
const DEFAULT_STOP_THRESHOLD_GB_S: f64 = 26.0;
const PLACEMENT_VERSION: u64 = 17;
const LANDING_ALIGNMENT: usize = cuteafd_core::serving_capacity::SPARK_INTAKE_EXPORT_ALIGNMENT as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum WireFormat {
    I8,
    Fp8,
    Nvfp4,
    Bf16,
}

impl WireFormat {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "i8" => Ok(Self::I8),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" | "nvfp4r" => Ok(Self::Nvfp4),
            "bf16" => Ok(Self::Bf16),
            other => bail!("unsupported Ergo partial format `{other}`; expected i8|fp8|nvfp4|bf16"),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Bf16 => "bf16",
        }
    }

    const fn partial_format(self) -> PartialFormat {
        match self {
            Self::I8 => PartialFormat::I8,
            Self::Fp8 => PartialFormat::Fp8,
            Self::Nvfp4 => PartialFormat::Nvfp4,
            Self::Bf16 => PartialFormat::Bf16,
        }
    }

    #[cfg(test)]
    const fn core_format(self) -> cuteafd_core::SparkReplyFormat {
        match self {
            Self::I8 => cuteafd_core::SparkReplyFormat::I8,
            Self::Fp8 => cuteafd_core::SparkReplyFormat::Fp8,
            Self::Nvfp4 => cuteafd_core::SparkReplyFormat::Nvfp4,
            Self::Bf16 => cuteafd_core::SparkReplyFormat::Bf16,
        }
    }

    /// Matches `families/ergo/operators.rs::Reply::region` verbatim.
    const fn region(self) -> (PartialWire, u8) {
        match self {
            Self::Bf16 => (PartialWire::Nvfp4, 0),
            Self::Nvfp4 => (PartialWire::Nvfp4Row, 1),
            Self::Fp8 => (PartialWire::Fp8, 1),
            Self::I8 => (PartialWire::I8, 1),
        }
    }

    fn plan(self, rows: usize) -> Result<PartialReplyPlan> {
        ensure!(rows > 0 && rows <= 4096, "Ergo rows {rows} outside 1..=4096");
        let (wide, region) = self.region();
        Ok(PartialReplyPlan {
            wide,
            regions: vec![region; rows],
        })
    }

    const fn record_bytes(self, hidden: usize) -> usize {
        self.partial_format().row_bytes(hidden)
    }

    const fn token_rank_bytes(self, hidden: usize, topk: usize) -> usize {
        topk * self.record_bytes(hidden)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum TransportKind {
    Roce,
    Tcp,
}

impl TransportKind {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "roce" | "verbs" => Ok(Self::Roce),
            "tcp" => Ok(Self::Tcp),
            other => bail!("unsupported transport `{other}`; expected roce|tcp"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum IntakeMode {
    /// Pinned registered receive slots on the coordinator host (zero GPU copy).
    Host,
    /// GPUDirect dma-buf GPU landing directly into device memory (Ergo shipping default on raptor).
    Gpu,
    /// Pinned registered receive slots followed by async H2D copy onto `--device`.
    PinnedH2d,
}

impl IntakeMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "host" | "pinned" => Ok(Self::Host),
            "gpu" => Ok(Self::Gpu),
            "pinned-h2d" | "pinned_h2d" => Ok(Self::PinnedH2d),
            other => bail!("unsupported intake mode `{other}`; expected host|gpu|pinned-h2d"),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Gpu => "gpu",
            Self::PinnedH2d => "pinned-h2d",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum ServerMode {
    /// Zero-copy RDMA SEND directly from the registered send ring slot (`device_buffers_match == true`).
    ZeroCopy,
    /// Copies deterministic non-zero marker bytes from a pre-allocated host slab (for pattern check / TCP).
    HostCopy,
}

impl ServerMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "zero-copy" | "zero_copy" => Ok(Self::ZeroCopy),
            "host-copy" | "host_copy" => Ok(Self::HostCopy),
            other => bail!("unsupported server mode `{other}`; expected zero-copy|host-copy"),
        }
    }
}

/// Complete static byte accounting for an Ergo wire-replay pass.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct WorkloadPlan {
    geometry: &'static str,
    hidden: u32,
    topk: u32,
    experts: u32,
    world: usize,
    layers: usize,
    tokens_per_layer: usize,
    unit_rows: u32,
    uniform_unit_rows: bool,
    waves_per_layer: Vec<u32>,
    total_waves: usize,
    total_rows_dispatched: u64,
    format: WireFormat,
    record_bytes: usize,
    token_reply_bytes_per_rank: usize,
    max_wave_reply_payload_bytes_per_rank: usize,
    max_wave_reply_wire_bytes_per_rank: usize,
    max_wave_reply_ring_capacity_bytes: usize,
    max_wave_request_wire_bytes_per_rank: usize,
    max_frame_bytes: usize,
    waves_in_flight: usize,
    ring_depth: usize,
    pass_reply_payload_bytes_per_rank: u64,
    pass_reply_wire_bytes_per_rank: u64,
    pass_request_wire_bytes_per_rank: u64,
    pass_total_wire_bytes_per_rank: u64,
    pass_reply_payload_bytes_total: u64,
    pass_reply_wire_bytes_total: u64,
    pass_request_wire_bytes_total: u64,
    pass_total_wire_bytes_total: u64,
    pass_reply_gb: f64,
    pass_request_gb: f64,
    pass_total_wire_gb: f64,
    bytes_per_token_total_wire: f64,
}

fn wave_rows_for_layer(tokens: usize, unit_rows: u32, uniform_unit_rows: bool) -> Result<Vec<u32>> {
    ensure!(tokens > 0, "tokens must be positive");
    ensure!(unit_rows > 0 && unit_rows <= 4096, "unit_rows {unit_rows} outside 1..=4096");
    let unit = unit_rows as usize;
    let count = tokens.div_ceil(unit);
    if uniform_unit_rows {
        return Ok(vec![unit_rows; count]);
    }
    let mut out = Vec::with_capacity(count);
    let mut remaining = tokens;
    while remaining > 0 {
        let take = remaining.min(unit);
        out.push(u32::try_from(take)?);
        remaining -= take;
    }
    Ok(out)
}

fn ergo_request_wire_bytes(rows: usize) -> Result<usize> {
    let geometry = ExpertGeometry::ERGO;
    let hidden_row_bytes = ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(geometry.hidden as usize)?;
    let prefix = cuteafd_core::expert_geometry::expert_request_payload_offset(
        EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN,
        rows.checked_mul(EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN)
            .context("request descriptor bytes overflow")?,
        rows.checked_mul(geometry.topk as usize)
            .and_then(|n| n.checked_mul(EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN))
            .context("request route bytes overflow")?,
    )
    .context("request payload offset overflow")?;
    let payload = rows
        .checked_mul(hidden_row_bytes)
        .context("request hidden payload bytes overflow")?;
    prefix.checked_add(payload).context("request wire bytes overflow")
}

impl WorkloadPlan {
    #[allow(clippy::too_many_arguments)]
    fn build(
        world: usize,
        layers: usize,
        tokens: usize,
        unit_rows: u32,
        uniform_unit_rows: bool,
        format: WireFormat,
        waves_in_flight: usize,
        ring_depth: usize,
    ) -> Result<Self> {
        ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world), "world {world} outside 1..=8");
        ensure!((1..=63).contains(&layers), "Ergo routed layers {layers} outside 1..=63");
        ensure!((1..=4).contains(&waves_in_flight), "waves_in_flight {waves_in_flight} outside 1..=4");
        ensure!(
            (1..=8).contains(&ring_depth) && ring_depth >= waves_in_flight,
            "ring_depth {ring_depth} must be in {waves_in_flight}..=8"
        );
        let geometry = ExpertGeometry::ERGO;
        let waves_per_layer = wave_rows_for_layer(tokens, unit_rows, uniform_unit_rows)?;
        let total_waves = layers
            .checked_mul(waves_per_layer.len())
            .context("total waves overflow")?;
        let tokens_per_layer: usize = waves_per_layer.iter().map(|&r| r as usize).sum();
        let total_rows_dispatched = (layers as u64)
            .checked_mul(tokens_per_layer as u64)
            .context("total rows overflow")?;
        let record_bytes = format.record_bytes(geometry.hidden as usize);
        let token_reply_bytes_per_rank =
            format.token_rank_bytes(geometry.hidden as usize, geometry.topk as usize);
        let max_rows = waves_per_layer.iter().copied().max().unwrap_or(unit_rows) as usize;
        let max_wave_reply_payload_bytes_per_rank = max_rows
            .checked_mul(token_reply_bytes_per_rank)
            .context("max wave reply payload overflow")?;
        let max_wave_reply_wire_bytes_per_rank = max_wave_reply_payload_bytes_per_rank
            .checked_add(EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN)
            .context("max wave reply wire overflow")?;
        let max_wave_reply_ring_capacity_bytes = max_wave_reply_payload_bytes_per_rank
            .checked_add(PARTIAL_RESPONSE_HEADER_BYTES)
            .context("max wave reply ring capacity overflow")?;
        let max_wave_request_wire_bytes_per_rank = ergo_request_wire_bytes(max_rows)?;
        let max_frame_bytes = max_wave_reply_ring_capacity_bytes
            .max(max_wave_request_wire_bytes_per_rank);

        let mut layer_reply_payload_per_rank = 0u64;
        let mut layer_reply_wire_per_rank = 0u64;
        let mut layer_request_wire_per_rank = 0u64;
        for &rows in &waves_per_layer {
            let rows_usize = rows as usize;
            let reply_payload = (rows_usize * token_reply_bytes_per_rank) as u64;
            let reply_wire = reply_payload + EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN as u64;
            let req_wire = ergo_request_wire_bytes(rows_usize)? as u64;
            layer_reply_payload_per_rank += reply_payload;
            layer_reply_wire_per_rank += reply_wire;
            layer_request_wire_per_rank += req_wire;
        }
        let pass_reply_payload_bytes_per_rank = layer_reply_payload_per_rank * layers as u64;
        let pass_reply_wire_bytes_per_rank = layer_reply_wire_per_rank * layers as u64;
        let pass_request_wire_bytes_per_rank = layer_request_wire_per_rank * layers as u64;
        let pass_total_wire_bytes_per_rank =
            pass_reply_wire_bytes_per_rank + pass_request_wire_bytes_per_rank;

        let world_u64 = world as u64;
        let pass_reply_payload_bytes_total = pass_reply_payload_bytes_per_rank * world_u64;
        let pass_reply_wire_bytes_total = pass_reply_wire_bytes_per_rank * world_u64;
        let pass_request_wire_bytes_total = pass_request_wire_bytes_per_rank * world_u64;
        let pass_total_wire_bytes_total = pass_total_wire_bytes_per_rank * world_u64;

        Ok(Self {
            geometry: "ergo",
            hidden: geometry.hidden,
            topk: geometry.topk,
            experts: geometry.experts,
            world,
            layers,
            tokens_per_layer,
            unit_rows,
            uniform_unit_rows,
            waves_per_layer,
            total_waves,
            total_rows_dispatched,
            format,
            record_bytes,
            token_reply_bytes_per_rank,
            max_wave_reply_payload_bytes_per_rank,
            max_wave_reply_wire_bytes_per_rank,
            max_wave_reply_ring_capacity_bytes,
            max_wave_request_wire_bytes_per_rank,
            max_frame_bytes,
            waves_in_flight,
            ring_depth,
            pass_reply_payload_bytes_per_rank,
            pass_reply_wire_bytes_per_rank,
            pass_request_wire_bytes_per_rank,
            pass_total_wire_bytes_per_rank,
            pass_reply_payload_bytes_total,
            pass_reply_wire_bytes_total,
            pass_request_wire_bytes_total,
            pass_total_wire_bytes_total,
            pass_reply_gb: pass_reply_wire_bytes_total as f64 / 1e9,
            pass_request_gb: pass_request_wire_bytes_total as f64 / 1e9,
            pass_total_wire_gb: pass_total_wire_bytes_total as f64 / 1e9,
            bytes_per_token_total_wire: pass_total_wire_bytes_total as f64 / tokens_per_layer as f64,
        })
    }

    fn session_shape(&self) -> Result<SparkSessionShape> {
        let geometry = ExpertGeometry::ERGO;
        let mut shape = SparkSessionShape::for_geometry(
            self.unit_rows,
            geometry,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        )?;
        shape.flags |= EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
        shape.request_wire_bytes = self.max_wave_request_wire_bytes_per_rank;
        shape.response_wire_bytes = self.max_wave_reply_ring_capacity_bytes;
        Ok(shape)
    }
}

/// How reply bytes in a pass were accounted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ByteAccounting {
    /// Client directly observed every reply payload slice's byte length (`payload.as_ref().len()`).
    ObservedPayloadLen,
    /// GPU landing (`SparkExperts::poll_wave`) exposes only `WaveReceipt::landed` bitmask;
    /// the verbs layer (`verbs/landing.rs::accept_landed_chunk_frame` + `expert/chunks.rs::push_landed`)
    /// validates the wire response header's `output_payload_bytes`/`wire_bytes` against the
    /// partial plan on `IBV_WC_SUCCESS`, while `ibv_wc.byte_len` is not surfaced by
    /// `CuteafdRdmaRcCompletionStats` or `WaveReceipt`. Reply bytes are derived from the
    /// validated expected payload length gated by `landed_mask` and corroborated physically by
    /// NIC `port_rcv_data` deltas in `nic_deltas`.
    PlanDerivedLandedMask,
}

impl ByteAccounting {
    const fn for_intake(intake: IntakeMode) -> Self {
        match intake {
            IntakeMode::Host | IntakeMode::PinnedH2d => Self::ObservedPayloadLen,
            IntakeMode::Gpu => Self::PlanDerivedLandedMask,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::ObservedPayloadLen => "observed_payload_len",
            Self::PlanDerivedLandedMask => "plan_derived_landed_mask",
        }
    }

    const fn note(self) -> &'static str {
        match self {
            Self::ObservedPayloadLen => {
                "reply bytes accumulated directly from observed payload slice lengths in receive callbacks"
            }
            Self::PlanDerivedLandedMask => {
                "GPU landing WaveReceipt exposes only landed_mask (wire header output_payload_bytes/wire_bytes validated by verbs push_landed on IBV_WC_SUCCESS, but ibv_wc.byte_len is not surfaced); reply bytes are plan-derived gated by landed_mask and require clean hardware nic_deltas rx_bytes corroboration for gate_eligible=true"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum VerdictKind {
    PassProceedPhase1a,
    StopReplanWireCodecs,
}

#[derive(Debug, Clone, Serialize)]
struct GateVerdict {
    verdict: VerdictKind,
    threshold_gb_s: f64,
    reply_ingest_gb_s: f64,
    reply_payload_gb_s: f64,
    request_egress_gb_s: f64,
    total_wire_gb_s: f64,
    wall_seconds: f64,
    implied_wire_ceiling_tok_s: f64,
    reply_ingest_clears_gate: bool,
    total_wire_clears_gate: bool,
    margin_gb_s: f64,
    reason: String,
}

/// Evaluates the RFC #574 §4.1B stop/re-plan gate fail-closed.
///
/// Primary gate: sustained 6-Spark -> 1-RTX reply ingest (`reply_wire_bytes / 1e9 / wall_s`)
/// MUST strictly exceed `threshold_gb_s` (default `26.0 GB/s`). Exact equality fails closed.
/// Bidirectional `total_wire_gb_s` (`239.031 GB / wall_s`) is also reported alongside it so
/// borderline cases (`reply_ingest <= 26.0` while `total_wire > 26.0`) are explicitly visible.
fn evaluate_gate(
    reply_payload_bytes: u64,
    reply_wire_bytes: u64,
    request_wire_bytes: u64,
    tokens_per_layer: usize,
    wall_seconds: f64,
    threshold_gb_s: f64,
) -> Result<GateVerdict> {
    ensure!(
        wall_seconds.is_finite() && wall_seconds > 0.0,
        "wall_seconds must be positive and finite, got {wall_seconds}"
    );
    ensure!(
        threshold_gb_s.is_finite() && threshold_gb_s > 0.0,
        "threshold_gb_s must be positive and finite, got {threshold_gb_s}"
    );
    ensure!(reply_wire_bytes > 0, "reply_wire_bytes must be positive");
    let total_wire_bytes = reply_wire_bytes
        .checked_add(request_wire_bytes)
        .context("total wire bytes overflow")?;
    let reply_ingest_gb_s = reply_wire_bytes as f64 / 1e9 / wall_seconds;
    let reply_payload_gb_s = reply_payload_bytes as f64 / 1e9 / wall_seconds;
    let request_egress_gb_s = request_wire_bytes as f64 / 1e9 / wall_seconds;
    let total_wire_gb_s = total_wire_bytes as f64 / 1e9 / wall_seconds;
    let implied_wire_ceiling_tok_s = tokens_per_layer as f64 / wall_seconds;
    let reply_ingest_clears_gate = reply_ingest_gb_s > threshold_gb_s;
    let total_wire_clears_gate = total_wire_gb_s > threshold_gb_s;
    let margin_gb_s = reply_ingest_gb_s - threshold_gb_s;

    let (verdict, reason) = if reply_ingest_clears_gate {
        (
            VerdictKind::PassProceedPhase1a,
            format!(
                "PASS: sustained 6-Spark->1-RTX reply ingest {reply_ingest_gb_s:.2} GB/s > {threshold_gb_s:.2} GB/s \
                 (total TX+RX wire {total_wire_gb_s:.2} GB/s, wall {wall_seconds:.3} s, wire ceiling {implied_wire_ceiling_tok_s:.0} tok/s); \
                 Phase 1a may proceed"
            ),
        )
    } else if total_wire_clears_gate {
        (
            VerdictKind::StopReplanWireCodecs,
            format!(
                "STOP (fail-closed borderline): pure 6-Spark->1-RTX reply ingest {reply_ingest_gb_s:.2} GB/s <= {threshold_gb_s:.2} GB/s \
                 (even though bidirectional TX+RX wire is {total_wire_gb_s:.2} GB/s, wall {wall_seconds:.3} s); \
                 re-plan wire codecs or evaluate intake mode before Phase 1a"
            ),
        )
    } else {
        (
            VerdictKind::StopReplanWireCodecs,
            format!(
                "STOP: sustained 6-Spark->1-RTX reply ingest {reply_ingest_gb_s:.2} GB/s <= {threshold_gb_s:.2} GB/s \
                 (total TX+RX wire {total_wire_gb_s:.2} GB/s <= {threshold_gb_s:.2} GB/s, wall {wall_seconds:.3} s); \
                 STOP Phase 1a before AOT export and re-plan directly to wire codecs (i6/EP)"
            ),
        )
    };

    Ok(GateVerdict {
        verdict,
        threshold_gb_s,
        reply_ingest_gb_s,
        reply_payload_gb_s,
        request_egress_gb_s,
        total_wire_gb_s,
        wall_seconds,
        implied_wire_ceiling_tok_s,
        reply_ingest_clears_gate,
        total_wire_clears_gate,
        margin_gb_s,
        reason,
    })
}

fn deterministic_pattern_byte(executor_id: u64, request_id: u64, layer_id: u32) -> u8 {
    let mixed = executor_id
        .wrapping_mul(31)
        .wrapping_add(request_id.wrapping_mul(17))
        .wrapping_add(u64::from(layer_id).wrapping_mul(7));
    ((mixed % 251) as u8).saturating_add(1)
}

fn build_ergo_request(
    request_id: u64,
    layer_id: u32,
    rows: u32,
    format: WireFormat,
    hidden_payload: Bytes,
) -> Result<ExpertProtocolV2Request> {
    let geometry = ExpertGeometry::ERGO;
    let rows_usize = rows as usize;
    let topk = geometry.topk as usize;
    let experts = geometry.experts;
    let descriptors = (0..rows)
        .map(|row| ExpertProtocolV2RowDescriptor {
            row_id: u64::from(row),
            source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: 1,
            token_position: u64::from(row),
            route_offset: row * geometry.topk,
            route_count: geometry.topk,
        })
        .collect();
    let mut routes = Vec::with_capacity(rows_usize * topk);
    for row in 0..rows {
        for slot in 0..geometry.topk {
            routes.push(ExpertProtocolV2RouteEntry {
                row_index: row,
                expert_id: (row * geometry.topk + slot) % experts,
                gate_weight: 0.125,
            });
        }
    }
    ExpertProtocolV2Request::new_bytes(
        request_id,
        PLACEMENT_VERSION,
        layer_id,
        geometry.hidden,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        descriptors,
        routes,
        hidden_payload,
    )?
    .with_partial_replies(format.plan(rows_usize)?)
}

/// Pre-built request template for a `(slot, rows)` pair so the timed dispatch loop
/// performs zero heap allocations for descriptors, routes, partial plans, payload `Bytes`,
/// or GPU `LandingSlice` vectors.
struct RequestTemplate {
    request: ExpertProtocolV2Request,
    request_wire_bytes: usize,
    expected_payload_bytes: usize,
    landing_slices: Vec<LandingSlice>,
}

struct RequestTemplateTable {
    row_kinds: Vec<u32>,
    slots: usize,
    templates: Vec<RequestTemplate>,
}

impl RequestTemplateTable {
    fn build(
        plan: &WorkloadPlan,
        slots: usize,
        aligned_slot_bytes: usize,
        intake: IntakeMode,
        egress_arenas: Option<&[cuteafd_transport::StagingArena]>,
        fallback_hidden: &Bytes,
    ) -> Result<Self> {
        ensure!(slots > 0, "request template table requires at least one slot");
        let hidden_row_bytes =
            ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(ExpertGeometry::ERGO.hidden as usize)?;
        let mut row_kinds: Vec<u32> = Vec::new();
        for &rows in &plan.waves_per_layer {
            if !row_kinds.contains(&rows) {
                row_kinds.push(rows);
            }
        }
        let mut templates = Vec::with_capacity(slots * row_kinds.len());
        for slot in 0..slots {
            for &rows in &row_kinds {
                let hidden_len = (rows as usize) * hidden_row_bytes;
                let hidden = match egress_arenas {
                    Some(arenas) => arenas[slot].payload(0, hidden_len)?,
                    None => fallback_hidden.slice(0..hidden_len),
                };
                let request = build_ergo_request(1, 1, rows, plan.format, hidden)?;
                let request_wire_bytes = request.wire_stats().wire_bytes;
                let expected_payload_bytes = (rows as usize) * plan.token_reply_bytes_per_rank;
                let landing_slices = if intake == IntakeMode::Gpu {
                    vec![
                        LandingSlice {
                            offset: slot * aligned_slot_bytes,
                            bytes: expected_payload_bytes,
                        };
                        plan.world
                    ]
                } else {
                    Vec::new()
                };
                templates.push(RequestTemplate {
                    request,
                    request_wire_bytes,
                    expected_payload_bytes,
                    landing_slices,
                });
            }
        }
        Ok(Self {
            row_kinds,
            slots,
            templates,
        })
    }

    fn index_for(&self, slot: usize, rows: u32) -> Result<usize> {
        ensure!(
            slot < self.slots,
            "template slot {slot} out of range (slots={})",
            self.slots
        );
        let row_idx = self
            .row_kinds
            .iter()
            .position(|&r| r == rows)
            .with_context(|| format!("no pre-built request template for rows={rows}"))?;
        Ok(slot * self.row_kinds.len() + row_idx)
    }

    /// Updates `request_id` and `layer_id` in-place on the pre-built template with zero
    /// heap allocation.
    fn prepare_mut(
        &mut self,
        index: usize,
        request_id: u64,
        layer_id: u32,
    ) -> &RequestTemplate {
        let tpl = &mut self.templates[index];
        tpl.request.header.request_id = request_id;
        tpl.request.header.layer_id = layer_id;
        tpl
    }
}

const MAX_POOLED_PATTERN_SLABS: usize = 4;

/// Lock-outside-I/O pool of reusable synthetic slabs for `--verify-pattern`.
///
/// The mutex is held ONLY for `Vec::pop()` on checkout and `Vec::push()` on drop —
/// never during slab `.fill()`, `native.response(...)`, or streaming `emit(...)`
/// callbacks. Only sequential reuse (and concurrent checkouts within the currently
/// pooled count) is allocation-free; concurrent or re-entrant checkouts exceeding
/// the pool allocate transiently on demand (peak memory up to
/// `concurrency * slab_bytes`), and on drop at most `MAX_POOLED_PATTERN_SLABS`
/// slabs are retained while any excess slabs are freed. `--verify-pattern` is
/// diagnostic-only (`gate_eligible = false`), so transient concurrent allocations
/// never affect gate-eligible timing.
struct PatternSlabPool {
    slab_bytes: usize,
    slabs: Mutex<Vec<Vec<u8>>>,
}

impl PatternSlabPool {
    fn new(slab_bytes: usize, preallocate: bool) -> Self {
        let initial = if preallocate {
            vec![vec![0u8; slab_bytes]]
        } else {
            Vec::new()
        };
        Self {
            slab_bytes,
            slabs: Mutex::new(initial),
        }
    }

    fn checkout(&self) -> PatternSlabGuard<'_> {
        let slab = {
            let mut pool = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop()
        }
        // Transient allocation when concurrent checkouts exceed pooled slabs
        // (peak = concurrency * slab_bytes; at most MAX_POOLED_PATTERN_SLABS retained).
        .unwrap_or_else(|| vec![0u8; self.slab_bytes]);
        PatternSlabGuard {
            pool: self,
            slab: Some(slab),
        }
    }
}

struct PatternSlabGuard<'a> {
    pool: &'a PatternSlabPool,
    slab: Option<Vec<u8>>,
}

impl PatternSlabGuard<'_> {
    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.slab
            .as_deref_mut()
            .expect("pattern slab guard holds slab")
    }
}

impl Drop for PatternSlabGuard<'_> {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            let mut pool = self.pool.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED_PATTERN_SLABS {
                pool.push(slab);
            }
        }
    }
}

/// Zero-compute Spark responder for `ergo-reply-replay`.
///
/// Validates every Ergo partial request via `BackboneRequest::parse` and
/// `PartialReplyPlan::validate`, then replies with the exact `rows * 8 * record_bytes`
/// slab:
/// - In `ServerMode::ZeroCopy` over persistent RoCE verbs (`device_payload.response_slot`
///   present and no debug checksum), emits `ProtocolV2ExecutorResponseRef::Device`
///   pointing directly at `response_slot + 96`. `LocalVerbsExpertConnection` observes
///   `device_buffers_match == true`, writes only the 96-byte response header, and posts
///   one zero-copy RDMA SEND with zero CPU memcpy and zero GPU compute.
/// - In `ServerMode::HostCopy` (or TCP loopback where `response_slot` is absent), emits
///   a pre-allocated synthetic slab (or checks out a reusable slab from `pattern_pool`
///   outside any lock when `pattern_fill` is enabled, performing zero per-request heap
///   allocations on sequential reuse while allocating transiently for concurrent
///   checkouts exceeding the pool, and never holding a mutex across `emit`).
struct ErgoReplayExecutor {
    executor_id: u64,
    max_rows: u32,
    expected_format: WireFormat,
    mode: ServerMode,
    pattern_fill: bool,
    host_slab: Vec<u8>,
    pattern_pool: PatternSlabPool,
}

impl ErgoReplayExecutor {
    fn new(
        rank: usize,
        world: usize,
        max_rows: u32,
        expected_format: WireFormat,
        transport: TransportKind,
        mode: ServerMode,
        pattern_fill: bool,
    ) -> Result<Self> {
        let executor_id = SparkWorld::canonical(world)?.topology().executor_id(rank)?;
        let geometry = ExpertGeometry::ERGO;
        let max_bytes = (max_rows as usize)
            .checked_mul(
                expected_format
                    .token_rank_bytes(geometry.hidden as usize, geometry.topk as usize),
            )
            .context("server slab size overflow")?;
        let (host_slab, pattern_pool) = if pattern_fill {
            (Vec::new(), PatternSlabPool::new(max_bytes, true))
        } else if mode == ServerMode::HostCopy || transport == TransportKind::Tcp {
            let fill = deterministic_pattern_byte(executor_id, 1, 1);
            (vec![fill; max_bytes], PatternSlabPool::new(0, false))
        } else {
            (Vec::new(), PatternSlabPool::new(0, false))
        };
        Ok(Self {
            executor_id,
            max_rows,
            expected_format,
            mode,
            pattern_fill,
            host_slab,
            pattern_pool,
        })
    }

    fn validate_ergo_partial(&self, native: &BackboneRequest<'_>) -> Result<usize> {
        let rows = native.rows() as usize;
        let plan = native
            .partial_plan()?
            .context("ergo-reply-replay requires EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES")?;
        plan.validate(rows)?;
        let (expected_wide, expected_region) = self.expected_format.region();
        ensure!(
            plan.wide == expected_wide && plan.regions.iter().all(|&r| r == expected_region),
            "received partial plan (wide={:?}, expected_wide={:?}, expected_region={}) does not match configured Ergo format {}",
            plan.wide,
            expected_wide,
            expected_region,
            self.expected_format.label()
        );
        let expected_bytes = rows
            * self.expected_format.token_rank_bytes(
                ExpertGeometry::ERGO.hidden as usize,
                ExpertGeometry::ERGO.topk as usize,
            );
        let plane_bytes = native.plane_bytes()?;
        ensure!(
            plane_bytes == expected_bytes,
            "partial plane bytes {plane_bytes} != expected {expected_bytes} for rows={rows}"
        );
        Ok(plane_bytes)
    }
}

impl ProtocolV2ExpertExecutor for ErgoReplayExecutor {
    fn name(&self) -> &'static str {
        "ergo-reply-replay"
    }

    fn execute(&self, request: &cuteafd_transport::ExpertProtocolV2RequestView<'_>) -> Result<ExpertProtocolV2Response> {
        let native = BackboneRequest::parse(request.frame_bytes(), self.max_rows)?;
        let payload_bytes = self.validate_ergo_partial(&native)?;
        if self.pattern_fill {
            let marker = deterministic_pattern_byte(
                self.executor_id,
                request.header.request_id,
                request.header.layer_id,
            );
            let mut guard = self.pattern_pool.checkout();
            let slab = guard.as_mut_slice();
            ensure!(
                slab.len() >= payload_bytes,
                "pattern slab ({}) smaller than payload ({payload_bytes})",
                slab.len()
            );
            slab[..payload_bytes].fill(marker);
            return native
                .response(self.executor_id, &slab[..payload_bytes])?
                .to_owned();
        }
        ensure!(
            self.host_slab.len() >= payload_bytes,
            "host slab ({}) smaller than payload ({payload_bytes}); pass --server-mode host-copy for non-zero-copy responses",
            self.host_slab.len()
        );
        native
            .response(self.executor_id, &self.host_slab[..payload_bytes])?
            .to_owned()
    }

    fn execute_with_identity(
        &self,
        request: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
    ) -> Result<ExpertProtocolV2Response> {
        // Preserve the canonical SparkTopology executor_id rather than hashing `self.name()`.
        self.execute(request)
    }

    fn execute_streaming_with_identity(
        &self,
        request: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
        emit: &mut dyn FnMut(cuteafd_transport::ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    ) -> Result<()> {
        let native = BackboneRequest::parse(request.frame_bytes(), self.max_rows)?;
        let payload_bytes = self.validate_ergo_partial(&native)?;
        if self.pattern_fill {
            let marker = deterministic_pattern_byte(
                self.executor_id,
                request.header.request_id,
                request.header.layer_id,
            );
            let mut guard = self.pattern_pool.checkout();
            let slab = guard.as_mut_slice();
            ensure!(
                slab.len() >= payload_bytes,
                "pattern slab ({}) smaller than payload ({payload_bytes})",
                slab.len()
            );
            slab[..payload_bytes].fill(marker);
            emit(native.response(self.executor_id, &slab[..payload_bytes])?)
        } else {
            ensure!(
                self.host_slab.len() >= payload_bytes,
                "host slab ({}) smaller than payload ({payload_bytes}); pass --server-mode host-copy for non-zero-copy responses",
                self.host_slab.len()
            );
            emit(native.response(self.executor_id, &self.host_slab[..payload_bytes])?)
        }
    }

    fn execute_streaming_device_payload_with_identity(
        &self,
        request: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
        device_payload: ProtocolV2RequestDevicePayload,
        emit: &mut dyn FnMut(ProtocolV2ExecutorResponseRef<'_>) -> Result<()>,
    ) -> Result<()> {
        let native = BackboneRequest::parse(request.frame_bytes(), self.max_rows)?;
        let payload_bytes = self.validate_ergo_partial(&native)?;
        if self.mode == ServerMode::ZeroCopy
            && !self.pattern_fill
            && native.permits_device_response()
        {
            if let Some(slot) = device_payload.response_slot {
                let end = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
                    .checked_add(payload_bytes)
                    .context("direct response slot end overflow")?;
                ensure!(
                    end <= slot.bytes && !slot.ptr.is_null(),
                    "mapped send ring slot ({} B) cannot hold {end}-byte reply",
                    slot.bytes
                );
                // SAFETY: `end <= slot.bytes` is checked above; `slot` is the active
                // mapped send-ring slot owned exclusively by this request until post.
                let direct_payload = CuteafdDeviceBuffer {
                    ptr: unsafe {
                        slot.ptr
                            .cast::<u8>()
                            .add(EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN)
                            .cast()
                    },
                    bytes: payload_bytes,
                    device_id: slot.device_id,
                    flags: slot.flags,
                };
                return emit(ProtocolV2ExecutorResponseRef::Device(
                    native.response_device(self.executor_id, direct_payload)?,
                ));
            }
        }
        if self.pattern_fill {
            let marker = deterministic_pattern_byte(
                self.executor_id,
                request.header.request_id,
                request.header.layer_id,
            );
            let mut guard = self.pattern_pool.checkout();
            let slab = guard.as_mut_slice();
            ensure!(
                slab.len() >= payload_bytes,
                "pattern slab ({}) smaller than payload ({payload_bytes})",
                slab.len()
            );
            slab[..payload_bytes].fill(marker);
            return emit(ProtocolV2ExecutorResponseRef::Host(
                native.response(self.executor_id, &slab[..payload_bytes])?,
            ));
        }
        ensure!(
            self.host_slab.len() >= payload_bytes,
            "host slab ({}) smaller than payload ({payload_bytes}); pass --server-mode host-copy for non-zero-copy responses",
            self.host_slab.len()
        );
        emit(ProtocolV2ExecutorResponseRef::Host(
            native.response(self.executor_id, &self.host_slab[..payload_bytes])?,
        ))
    }
}

#[derive(Debug, Clone, Serialize)]
struct PortCounterDelta {
    device: String,
    port: u32,
    link_gbps: Option<f64>,
    mtu: Option<u32>,
    rx_bytes: Option<u64>,
    tx_bytes: Option<u64>,
    rx_gb_s: Option<f64>,
    tx_gb_s: Option<f64>,
    total_gb_s: Option<f64>,
    hw_error_deltas: BTreeMap<String, u64>,
    counter_reset_detected: bool,
}

fn compute_port_deltas(
    before: &[PortSample],
    after: &[PortSample],
    wall_seconds: f64,
) -> Vec<PortCounterDelta> {
    let before_map: BTreeMap<(&str, u32), &PortSample> = before
        .iter()
        .map(|p| ((p.device.as_str(), p.port), p))
        .collect();
    let mut out = Vec::new();
    for after_port in after {
        let Some(before_port) = before_map.get(&(after_port.device.as_str(), after_port.port))
        else {
            continue;
        };
        let mut reset = after_port.counter_epoch != before_port.counter_epoch;
        let diff = |key: &str, reset: &mut bool| -> Option<u64> {
            let a = *after_port.counters.get(key)?;
            let b = *before_port.counters.get(key)?;
            if a < b {
                *reset = true;
                None
            } else {
                Some(a - b)
            }
        };
        let rx_bytes = diff("port_rcv_data", &mut reset);
        let tx_bytes = diff("port_xmit_data", &mut reset);
        let mut hw_error_deltas = BTreeMap::new();
        for key in [
            "hw_counters/out_of_sequence",
            "hw_counters/packet_seq_err",
            "hw_counters/rnr_nak_retry_err",
            "hw_counters/implied_nak_seq_err",
            "hw_counters/req_remote_access_errors",
            "hw_counters/local_ack_timeout_err",
            "port_xmit_discards",
            "port_rcv_errors",
        ] {
            if let Some(d) = diff(key, &mut reset) {
                if d > 0 {
                    hw_error_deltas.insert(key.to_owned(), d);
                }
            }
        }
        let valid_wall = wall_seconds.is_finite() && wall_seconds > 0.0;
        let rx_gb_s = rx_bytes.filter(|_| valid_wall).map(|b| b as f64 / 1e9 / wall_seconds);
        let tx_gb_s = tx_bytes.filter(|_| valid_wall).map(|b| b as f64 / 1e9 / wall_seconds);
        let total_gb_s = rx_bytes
            .zip(tx_bytes)
            .filter(|_| valid_wall)
            .map(|(r, t)| (r + t) as f64 / 1e9 / wall_seconds);
        out.push(PortCounterDelta {
            device: after_port.device.clone(),
            port: after_port.port,
            link_gbps: after_port.link_gbps,
            mtu: after_port.mtu,
            rx_bytes,
            tx_bytes,
            rx_gb_s,
            tx_gb_s,
            total_gb_s,
            hw_error_deltas,
            counter_reset_detected: reset,
        });
    }
    out
}

#[derive(Debug, Clone, Serialize)]
struct HostLoadWindow {
    before: HostLoad,
    after: HostLoad,
    cpu_some_stall_ms: Option<f64>,
    pgscan_kswapd_delta: Option<u64>,
    pgscan_direct_delta: Option<u64>,
}

impl HostLoadWindow {
    fn from_samples(before: HostLoad, after: HostLoad) -> Self {
        let cpu_some_stall_ms = after
            .cpu_some_total_us
            .zip(before.cpu_some_total_us)
            .and_then(|(a, b)| a.checked_sub(b))
            .map(|us| us as f64 / 1e3);
        let pgscan_kswapd_delta = after
            .pgscan_kswapd
            .zip(before.pgscan_kswapd)
            .and_then(|(a, b)| a.checked_sub(b));
        let pgscan_direct_delta = after
            .pgscan_direct
            .zip(before.pgscan_direct)
            .and_then(|(a, b)| a.checked_sub(b));
        Self {
            before,
            after,
            cpu_some_stall_ms,
            pgscan_kswapd_delta,
            pgscan_direct_delta,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct RankMetrics {
    rank: usize,
    peer: String,
    executor_id: u64,
    reply_payload_bytes: u64,
    reply_wire_bytes: u64,
    request_wire_bytes: u64,
    total_wire_bytes: u64,
    reply_ingest_gb_s: f64,
    total_wire_gb_s: f64,
    gpu_landed_waves: usize,
    /// CUDA device this rank's replies land in (`None` for host landing).
    landing_device: Option<i32>,
    wave_arrival_p50_ms: Option<f64>,
    wave_arrival_p95_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct PassReport {
    repeat: usize,
    wall_seconds: f64,
    waves_completed: usize,
    reply_payload_bytes: u64,
    reply_wire_bytes: u64,
    request_wire_bytes: u64,
    total_wire_bytes: u64,
    reply_ingest_gb_s: f64,
    request_egress_gb_s: f64,
    total_wire_gb_s: f64,
    implied_wire_ceiling_tok_s: f64,
    wave_ms_mean: f64,
    wave_ms_p50: f64,
    wave_ms_p95: f64,
    wave_ms_p99: f64,
    per_rank: Vec<RankMetrics>,
    /// Per landing GPU (empty for host landing); one entry per `--devices` GPU.
    per_device: Vec<DeviceMetrics>,
    nic_deltas: Vec<PortCounterDelta>,
    host_load: HostLoadWindow,
    verdict: GateVerdict,
}

#[derive(Debug, Clone, Serialize)]
struct ReplayReport {
    tool: &'static str,
    transport: TransportKind,
    intake: IntakeMode,
    /// `[primary]` or the `--devices` split list; empty for TCP.
    cuda_devices: Vec<i32>,
    /// Landing CUDA device per Spark rank (empty for host landing).
    rank_landing_devices: Vec<i32>,
    registered_egress: bool,
    verify_pattern: bool,
    gate_eligible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    gate_ineligible_reason: Option<String>,
    byte_accounting: ByteAccounting,
    byte_accounting_note: &'static str,
    warmup_waves: usize,
    plan: WorkloadPlan,
    /// One dma-buf landing probe per distinct CUDA device (same NIC route).
    gpu_landing_probes: Vec<GpuLandingProbe>,
    passes: Vec<PassReport>,
    observed_reply_payload_bytes: u64,
    observed_reply_wire_bytes: u64,
    observed_request_wire_bytes: u64,
    summary_wall_seconds_median: f64,
    summary_verdict: GateVerdict,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct DeviceAllocGuard {
    library: Arc<NativeLibrary>,
    buffers: Vec<CuteafdDeviceBuffer>,
    stream: Option<*mut c_void>,
}

impl Drop for DeviceAllocGuard {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.take() {
            // SAFETY: stream was created by `library.cuda_stream_create` and all work drained.
            unsafe {
                let _ = self.library.cuda_stream_synchronize(stream);
                let _ = self.library.cuda_stream_destroy(stream);
            }
        }
        // Split landing allocates on several devices: free each on its own device,
        // then hand the thread back to the device it held before.
        let previous = self.library.cuda_get_device().ok();
        for buf in &mut self.buffers {
            if buf.device_id >= 0 {
                let _ = self.library.cuda_set_device(buf.device_id);
            }
            let _ = self.library.free_device_buffer(buf);
        }
        if let Some(device) = previous {
            let _ = self.library.cuda_set_device(device);
        }
    }
}

/// Parses `--devices` (`0,1`): a non-empty list of distinct, non-negative CUDA ordinals.
fn parse_device_list(raw: &str) -> Result<Vec<i32>> {
    let mut devices = Vec::new();
    for tok in raw.split(',') {
        let tok = tok.trim();
        ensure!(!tok.is_empty(), "--devices `{raw}` has an empty entry");
        let device: i32 = tok
            .parse()
            .with_context(|| format!("invalid CUDA device `{tok}` in --devices `{raw}`"))?;
        ensure!(device >= 0, "CUDA device must be >= 0, got {device}");
        ensure!(!devices.contains(&device), "duplicate CUDA device {device} in --devices `{raw}`");
        devices.push(device);
    }
    ensure!(!devices.is_empty(), "--devices needs at least one CUDA device");
    Ok(devices)
}

/// Split landing: Spark ranks are cut into `devices.len()` contiguous equal blocks and
/// block `i` lands in `devices[i]` (6 ranks on `0,1`: ranks 0-2 -> GPU0, 3-5 -> GPU1).
/// Unequal splits fail closed so every GPU lands the same reply bytes per wave.
fn rank_landing_devices(world: usize, devices: &[i32]) -> Result<Vec<i32>> {
    ensure!(!devices.is_empty(), "split landing needs at least one CUDA device");
    ensure!(world > 0, "split landing needs at least one Spark rank");
    ensure!(
        world % devices.len() == 0,
        "{world} Spark ranks do not split evenly across {} CUDA devices {devices:?}",
        devices.len()
    );
    let per_device = world / devices.len();
    Ok((0..world).map(|rank| devices[rank / per_device]).collect())
}

/// Landing devices in first-use order, each with the ranks that land in it.
fn device_groups(rank_devices: &[i32]) -> Vec<(i32, Vec<usize>)> {
    let mut groups: Vec<(i32, Vec<usize>)> = Vec::new();
    for (rank, &device) in rank_devices.iter().enumerate() {
        match groups.iter_mut().find(|(d, _)| *d == device) {
            Some((_, ranks)) => ranks.push(rank),
            None => groups.push((device, vec![rank])),
        }
    }
    groups
}

/// Per landing GPU totals for one timed pass.
#[derive(Debug, Clone, Serialize)]
struct DeviceMetrics {
    device: i32,
    ranks: Vec<usize>,
    reply_wire_bytes: u64,
    /// This GPU's landed reply bytes over the whole pass wall time.
    reply_ingest_gb_s: f64,
    /// Per wave: dispatch -> the last of this GPU's ranks observed landed (`gpu` intake only;
    /// observed while that wave is being drained, so later waves include queueing).
    wave_landed_p50_ms: Option<f64>,
    wave_landed_p95_ms: Option<f64>,
}

fn summarize_devices(
    rank_devices: &[i32],
    rank_reply_wire: &[u64],
    device_wave_landed_ms: &[Vec<f64>],
    wall_seconds: f64,
) -> Result<Vec<DeviceMetrics>> {
    ensure!(
        rank_devices.len() == rank_reply_wire.len(),
        "rank device map ({}) != rank byte counts ({})",
        rank_devices.len(),
        rank_reply_wire.len()
    );
    ensure!(
        wall_seconds.is_finite() && wall_seconds > 0.0,
        "wall_seconds must be positive and finite, got {wall_seconds}"
    );
    let groups = device_groups(rank_devices);
    ensure!(
        device_wave_landed_ms.is_empty() || device_wave_landed_ms.len() == groups.len(),
        "per-device landing samples ({}) != landing devices ({})",
        device_wave_landed_ms.len(),
        groups.len()
    );
    Ok(groups
        .into_iter()
        .enumerate()
        .map(|(idx, (device, ranks))| {
            let reply_wire_bytes: u64 = ranks.iter().map(|&r| rank_reply_wire[r]).sum();
            let mut landed = device_wave_landed_ms.get(idx).cloned().unwrap_or_default();
            landed.sort_by(f64::total_cmp);
            DeviceMetrics {
                device,
                ranks,
                reply_wire_bytes,
                reply_ingest_gb_s: reply_wire_bytes as f64 / 1e9 / wall_seconds,
                wave_landed_p50_ms: (!landed.is_empty()).then(|| percentile(&landed, 0.50)),
                wave_landed_p95_ms: (!landed.is_empty()).then(|| percentile(&landed, 0.95)),
            }
        })
        .collect())
}

#[derive(Clone)]
struct ClientConfig {
    peers: Vec<SocketAddr>,
    transport: TransportKind,
    intake: IntakeMode,
    /// CUDA devices: `[primary]`, or with `--devices` the split-landing list (`gpu` intake).
    /// `devices[0]` owns the transport thread's CUDA context, probes and pinned-h2d copies.
    devices: Vec<i32>,
    native_lib: Option<PathBuf>,
    layers: usize,
    tokens: usize,
    unit_rows: u32,
    uniform_unit_rows: bool,
    waves_in_flight: usize,
    ring_depth: usize,
    warmup_waves: usize,
    repeats: usize,
    format: WireFormat,
    threshold_gb_s: f64,
    timeout_secs: u64,
    registered_egress: bool,
    verify_pattern: bool,
    json_out: Option<PathBuf>,
    fail_on_stop: bool,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            peers: Vec::new(),
            transport: TransportKind::Roce,
            intake: IntakeMode::Host,
            devices: vec![0],
            native_lib: None,
            layers: ERGO_ROUTED_LAYERS,
            tokens: ERGO_DEFAULT_TOKENS,
            unit_rows: ERGO_DEFAULT_UNIT_ROWS,
            uniform_unit_rows: false,
            waves_in_flight: ERGO_DEFAULT_WAVES_IN_FLIGHT,
            ring_depth: ERGO_DEFAULT_RING_DEPTH,
            warmup_waves: ERGO_DEFAULT_WARMUP_WAVES,
            repeats: 1,
            format: WireFormat::I8,
            threshold_gb_s: DEFAULT_STOP_THRESHOLD_GB_S,
            timeout_secs: 60,
            registered_egress: true,
            verify_pattern: false,
            json_out: None,
            fail_on_stop: false,
        }
    }
}

impl ClientConfig {
    fn primary_device(&self) -> i32 {
        self.devices[0]
    }

    /// Landing device per Spark rank: `gpu` intake splits ranks across `devices`;
    /// `pinned-h2d` copies every rank onto the primary device; `host` and TCP land
    /// in host memory (empty). More than one device is accepted only for RoCE `gpu`.
    fn rank_landing_devices(&self, world: usize) -> Result<Vec<i32>> {
        ensure!(!self.devices.is_empty(), "at least one CUDA device is required");
        if self.devices.len() > 1 {
            ensure!(
                self.transport == TransportKind::Roce && self.intake == IntakeMode::Gpu,
                "--devices {:?} splits dma-buf landing and needs --transport roce --intake gpu (got {:?}, {})",
                self.devices,
                self.transport,
                self.intake.label()
            );
        }
        match (self.transport, self.intake) {
            (TransportKind::Roce, IntakeMode::Gpu) => rank_landing_devices(world, &self.devices),
            (TransportKind::Roce, IntakeMode::PinnedH2d) => Ok(vec![self.primary_device(); world]),
            _ => Ok(Vec::new()),
        }
    }
}

fn ensure_ergo_geometry() -> Result<()> {
    cuteafd_core::set_expert_geometry(ExpertGeometry::ERGO)
        .map_err(|old| anyhow!("process expert geometry already set to {old:?}, expected ERGO"))
}

fn run_roce_client(cfg: &ClientConfig, plan: &WorkloadPlan) -> Result<ReplayReport> {
    ensure_ergo_geometry()?;
    if let Some(lib) = &cfg.native_lib {
        set_verbs_host_native_library_path(lib.clone())?;
    }
    if env::var_os("CUTEAFD_VERBS_HOST_RING_DEPTH").is_none() {
        // Set ring depth to match production Ergo (`waves + 1 = 4`) before any QP threads start.
        env::set_var("CUTEAFD_VERBS_HOST_RING_DEPTH", plan.ring_depth.to_string());
    }

    let rank_devices = cfg.rank_landing_devices(plan.world)?;
    let groups = device_groups(&rank_devices);
    let primary = cfg.primary_device();
    let library = load_verbs_host_native_library()?;
    library
        .cuda_set_device(primary)
        .with_context(|| format!("selecting CUDA device {primary}"))?;

    let world = SparkWorld::canonical(plan.world)?;
    let executors = world.topology().executor_ids();
    let transport_cfg = TcpTransportConfig {
        timing: cuteafd_transport::protocol_v2_timing_from_env(),
        timeout: Duration::from_secs(cfg.timeout_secs),
        max_frame_bytes: plan.max_frame_bytes,
    };

    // Device allocations MUST outlive `SparkExperts` (dma-buf MRs deregister when `tp` drops).
    let mut device_guard = DeviceAllocGuard {
        library: Arc::clone(&library),
        buffers: Vec::new(),
        stream: None,
    };
    let aligned_slot_bytes = plan
        .max_wave_reply_payload_bytes_per_rank
        .next_multiple_of(LANDING_ALIGNMENT);

    let mut tp = SparkExperts::new_world(world, &cfg.peers, plan.unit_rows, transport_cfg, 0)?;
    tp.set_max_waves(plan.waves_in_flight)?;

    // One loopback dma-buf probe per landing device, all on the transport's NIC route.
    let mut landing_probes: Vec<GpuLandingProbe> = Vec::new();
    if cfg.intake != IntakeMode::Host {
        if let Ok(rdma) = tp.rdma_route() {
            for &(device, _) in &groups {
                library
                    .cuda_set_device(device)
                    .with_context(|| format!("selecting CUDA device {device} for its landing probe"))?;
                if let Ok(probe) = gpu_landing_probe(&library, &rdma, 64 << 20, 4) {
                    landing_probes.push(probe);
                }
            }
            library.cuda_set_device(primary)?;
        }
    }

    match cfg.intake {
        IntakeMode::Host => {}
        IntakeMode::Gpu => {
            ensure!(
                !cfg.verify_pattern,
                "--verify-pattern is not supported with --intake gpu (landed device planes stay on GPU)"
            );
            let total_per_rank = aligned_slot_bytes
                .checked_mul(plan.waves_in_flight)
                .context("GPU landing per-rank bytes overflow")?;
            let alloc_bytes = total_per_rank
                .checked_add(LANDING_ALIGNMENT)
                .context("GPU landing allocation bytes overflow")?;
            let mut planes = Vec::with_capacity(plan.world);
            for &device in &rank_devices {
                // Each rank's plane lives on its own landing GPU; dma-buf registration
                // (`register_device_dmabuf`) selects the owning device per range.
                library
                    .cuda_set_device(device)
                    .with_context(|| format!("selecting CUDA device {device} for GPU landing"))?;
                let raw = library.alloc_device_buffer(
                    alloc_bytes,
                    Tag::new(MemoryKind::Transport, "ergo-reply-replay/gpu-landing"),
                )?;
                let addr = raw.ptr as usize;
                let offset = (LANDING_ALIGNMENT - (addr % LANDING_ALIGNMENT)) % LANDING_ALIGNMENT;
                // SAFETY: `alloc_bytes == total_per_rank + LANDING_ALIGNMENT`, so `offset + total_per_rank <= raw.bytes`.
                let view = CuteafdDeviceBuffer {
                    ptr: unsafe { raw.ptr.cast::<u8>().add(offset).cast() },
                    bytes: total_per_rank,
                    device_id: raw.device_id,
                    flags: raw.flags,
                };
                device_guard.buffers.push(raw);
                planes.push(DeviceLanding::placed(view)?);
            }
            library.cuda_set_device(primary)?;
            // SAFETY: `device_guard` is declared before `tp`, so `tp` drops and deregisters
            // dma-buf MRs strictly before `device_guard` frees device buffers.
            unsafe { tp.set_gpu_landing(Some(planes))? };
        }
        IntakeMode::PinnedH2d => {
            device_guard.stream = Some(library.cuda_stream_create()?);
            for _ in 0..plan.world {
                let buf = library.alloc_device_buffer(
                    aligned_slot_bytes,
                    Tag::new(MemoryKind::Transport, "ergo-reply-replay/pinned-h2d"),
                )?;
                device_guard.buffers.push(buf);
            }
        }
    }

    let hidden_row_bytes =
        ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(ExpertGeometry::ERGO.hidden as usize)?;
    let max_hidden_bytes = (plan.unit_rows as usize) * hidden_row_bytes;

    let egress_arenas = if cfg.registered_egress {
        tp.enable_egress(max_hidden_bytes)?;
        let arenas = tp.egress_arenas()?;
        ensure!(
            arenas.len() == plan.waves_in_flight,
            "egress arenas ({}) != waves_in_flight ({})",
            arenas.len(),
            plan.waves_in_flight
        );
        for (slot, arena) in arenas.iter().enumerate() {
            let host = arena.host();
            ensure!(!host.ptr.is_null() && host.bytes >= max_hidden_bytes);
            // SAFETY: exclusive ownership prior to bootstrap; no requests exist yet.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(host.ptr.cast::<u8>(), max_hidden_bytes) };
            slice.fill(((slot * 37 + 19) % 251 + 1) as u8);
        }
        Some(arenas)
    } else {
        None
    };

    let shape = plan.session_shape()?;
    tp.bootstrap(&shape)
        .context("bootstrapping persistent Ergo RoCE sessions across all ranks")?;
    if cfg.intake == IntakeMode::Gpu {
        let landed = tp.gpu_landing_ranks();
        ensure!(
            landed.iter().all(|&ok| ok),
            "expected GPU landing on all {} ranks, got {:?}",
            plan.world,
            landed
        );
    }

    let fallback_hidden = Bytes::from(vec![0x3cu8; max_hidden_bytes]);
    let mut templates = RequestTemplateTable::build(
        plan,
        plan.waves_in_flight,
        aligned_slot_bytes,
        cfg.intake,
        egress_arenas.as_deref(),
        &fallback_hidden,
    )?;
    let mut seq = 1u64;

    let mut run_wave_schedule = |wave_specs: &[(u32, u32)],
                                 timed: bool,
                                 repeat: usize|
     -> Result<Option<PassReport>> {
        // Resolve every wave's pre-built template index and pre-allocate per-slot retained
        // receive buffers BEFORE starting the measurement timer.
        let wave_template_indices: Vec<usize> = wave_specs
            .iter()
            .enumerate()
            .map(|(idx, &(_layer, rows))| templates.index_for(idx % plan.waves_in_flight, rows))
            .collect::<Result<Vec<_>>>()?;
        let mut retained_slots: Vec<Vec<VerbsHostProtocolV2ResponsePayload>> = (0..plan
            .waves_in_flight)
            .map(|_| {
                Vec::with_capacity(if cfg.intake == IntakeMode::PinnedH2d {
                    plan.world
                } else {
                    0
                })
            })
            .collect();

        let nic_before = if timed {
            traffic::read_ports(Path::new("/sys/class/infiniband"))
        } else {
            Vec::new()
        };
        let host_before = if timed {
            traffic::read_host_load(Path::new("/"))
        } else {
            HostLoad::default()
        };

        let mut rank_reply_payload = vec![0u64; plan.world];
        let mut rank_reply_wire = vec![0u64; plan.world];
        let mut rank_req_wire = vec![0u64; plan.world];
        let mut rank_gpu_landed = vec![0usize; plan.world];
        let mut rank_arrivals_ms: Vec<Vec<f64>> = (0..plan.world)
            .map(|_| Vec::with_capacity(if timed { wave_specs.len() } else { 0 }))
            .collect();
        let mut device_wave_landed_ms: Vec<Vec<f64>> = if cfg.intake == IntakeMode::Gpu {
            groups
                .iter()
                .map(|_| Vec::with_capacity(if timed { wave_specs.len() } else { 0 }))
                .collect()
        } else {
            Vec::new()
        };
        let mut wave_latencies_ms = Vec::with_capacity(if timed { wave_specs.len() } else { 0 });

        struct InFlightWave {
            wave: cuteafd_transport::expert::SparkExpertWave,
            receipt: WaveReceipt,
            slot: usize,
            dispatched_at: Instant,
            request_id: u64,
            layer_id: u32,
            expected_payload_bytes: usize,
            request_wire_bytes: usize,
        }

        let mut inflight: VecDeque<InFlightWave> = VecDeque::with_capacity(plan.waves_in_flight);
        let mut next_idx = 0usize;
        let started = Instant::now();

        let drain_one = |tp: &mut SparkExperts,
                         item: &mut InFlightWave,
                         retained: &mut Vec<VerbsHostProtocolV2ResponsePayload>,
                         device_guard: &DeviceAllocGuard,
                         rank_reply_payload: &mut [u64],
                         rank_reply_wire: &mut [u64],
                         rank_gpu_landed: &mut [usize],
                         rank_arrivals_ms: &mut [Vec<f64>],
                         device_wave_landed_ms: &mut [Vec<f64>]|
         -> Result<()> {
            // GPU landing never calls the sink: time each rank from the first poll that
            // shows its `WaveReceipt::landed` bit.
            let mut seen_landed = 0u8;
            let mut wave_rank_landed_ms = [0f64; cuteafd_core::MAX_SPARK_WORLD];
            loop {
                let done = tp.poll_wave(&mut item.wave, &mut item.receipt, |rank, start, payload| {
                    ensure!(start == 0, "Ergo partial reply must start at row 0, got {start}");
                    let payload_len = {
                        let bytes = payload.as_ref();
                        ensure!(
                            bytes.len() == item.expected_payload_bytes,
                            "rank {rank} reply payload {} != expected {}",
                            bytes.len(),
                            item.expected_payload_bytes
                        );
                        if cfg.verify_pattern {
                            let expected = deterministic_pattern_byte(
                                executors[rank],
                                item.request_id,
                                item.layer_id,
                            );
                            ensure!(
                                bytes.first() == Some(&expected)
                                    && bytes.last() == Some(&expected)
                                    && bytes[bytes.len() / 2] == expected,
                                "rank {rank} request {} pattern mismatch",
                                item.request_id
                            );
                        }
                        bytes.len()
                    };
                    if cfg.intake == IntakeMode::PinnedH2d {
                        let host_buf = payload
                            .pinned_host_buffer()
                            .context("pinned-h2d requires CUDA-pinned receive slot")?;
                        let stream = device_guard.stream.context("missing copy stream")?;
                        // SAFETY: `device_guard.buffers[rank]` has `aligned_slot_bytes >= payload_len`,
                        // and `payload` is retained in `retained` until `cuda_stream_synchronize` below.
                        unsafe {
                            device_guard.library.copy_host_buffer_h2d_async(
                                device_guard.buffers[rank],
                                host_buf,
                                payload_len,
                                stream,
                            )?;
                        }
                        retained.push(payload);
                    }
                    if timed {
                        rank_arrivals_ms[rank].push(item.dispatched_at.elapsed().as_secs_f64() * 1e3);
                    }
                    rank_reply_payload[rank] += payload_len as u64;
                    rank_reply_wire[rank] +=
                        (payload_len + EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN) as u64;
                    Ok(())
                })?;
                if timed && cfg.intake == IntakeMode::Gpu {
                    let newly = item.receipt.landed & !seen_landed;
                    if newly != 0 {
                        let ms = item.dispatched_at.elapsed().as_secs_f64() * 1e3;
                        for rank in (0..plan.world).filter(|r| newly & (1u8 << r) != 0) {
                            rank_arrivals_ms[rank].push(ms);
                            wave_rank_landed_ms[rank] = ms;
                        }
                        seen_landed |= newly;
                    }
                }
                if done {
                    break;
                }
                std::hint::spin_loop();
            }
            if timed && cfg.intake == IntakeMode::Gpu {
                for (idx, (_, ranks)) in groups.iter().enumerate() {
                    let last = ranks
                        .iter()
                        .map(|&r| wave_rank_landed_ms[r])
                        .fold(0f64, f64::max);
                    device_wave_landed_ms[idx].push(last);
                }
            }
            if cfg.intake == IntakeMode::PinnedH2d {
                let stream = device_guard.stream.context("missing copy stream")?;
                // SAFETY: all async H2D copies for this wave were queued on `stream`;
                // synchronize before dropping `retained` to return pinned receive slots.
                unsafe { device_guard.library.cuda_stream_synchronize(stream)? };
                retained.clear();
            }
            if cfg.intake == IntakeMode::Gpu {
                let expected_mask = (1u8 << plan.world).wrapping_sub(1);
                ensure!(
                    item.receipt.landed == expected_mask,
                    "GPU-landed mask {:#x} != expected {:#x}",
                    item.receipt.landed,
                    expected_mask
                );
                // Audit note: `SparkExperts::poll_wave` surfaces only `WaveReceipt::landed`
                // (`u8` bitmask) after `verbs/landing.rs::accept_landed_chunk_frame` and
                // `expert/chunks.rs::push_landed` validate the wire response header's
                // `output_payload_bytes`/`wire_bytes` against the partial plan on
                // `IBV_WC_SUCCESS`, while `cuteafd_rdma_rc_endpoint_poll_with_timeout` does
                // not surface `ibv_wc.byte_len`. This report therefore tags GPU intake with
                // `byte_accounting = "plan_derived_landed_mask"` and records physical NIC
                // `port_rcv_data` deltas in `nic_deltas` for corroboration.
                for rank in 0..plan.world {
                    rank_gpu_landed[rank] += 1;
                    rank_reply_payload[rank] += item.expected_payload_bytes as u64;
                    rank_reply_wire[rank] +=
                        (item.expected_payload_bytes + EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN) as u64;
                }
            }
            Ok(())
        };

        while next_idx < wave_specs.len() || !inflight.is_empty() {
            while next_idx < wave_specs.len() && inflight.len() < plan.waves_in_flight {
                let (layer_id, _rows) = wave_specs[next_idx];
                let slot = next_idx % plan.waves_in_flight;
                let tpl_idx = wave_template_indices[next_idx];
                let request_id = seq;
                seq += 1;
                let tpl = templates.prepare_mut(tpl_idx, request_id, layer_id);
                let req_wire = tpl.request_wire_bytes;
                let expected_payload = tpl.expected_payload_bytes;
                let dispatched_at = Instant::now();
                let wave = if cfg.intake == IntakeMode::Gpu {
                    tp.dispatch_wave_at(&tpl.request, Some(&tpl.landing_slices))?
                } else {
                    tp.dispatch_wave(&tpl.request)?
                };
                inflight.push_back(InFlightWave {
                    wave,
                    receipt: WaveReceipt::default(),
                    slot,
                    dispatched_at,
                    request_id,
                    layer_id,
                    expected_payload_bytes: expected_payload,
                    request_wire_bytes: req_wire,
                });
                next_idx += 1;
            }
            if let Some(mut oldest) = inflight.pop_front() {
                let oldest_slot = oldest.slot;
                drain_one(
                    &mut tp,
                    &mut oldest,
                    &mut retained_slots[oldest_slot],
                    &device_guard,
                    &mut rank_reply_payload,
                    &mut rank_reply_wire,
                    &mut rank_gpu_landed,
                    &mut rank_arrivals_ms,
                    &mut device_wave_landed_ms,
                )?;
                for r in &mut rank_req_wire {
                    *r += oldest.request_wire_bytes as u64;
                }
                if timed {
                    wave_latencies_ms.push(oldest.dispatched_at.elapsed().as_secs_f64() * 1e3);
                }
            }
        }

        let wall_seconds = started.elapsed().as_secs_f64();
        if !timed {
            return Ok(None);
        }

        let nic_after = traffic::read_ports(Path::new("/sys/class/infiniband"));
        let host_after = traffic::read_host_load(Path::new("/"));
        let nic_deltas = compute_port_deltas(&nic_before, &nic_after, wall_seconds);
        let host_load = HostLoadWindow::from_samples(host_before, host_after);

        let (reply_payload_bytes, reply_wire_bytes, request_wire_bytes) =
            verify_pass_rank_totals(
                plan,
                &rank_reply_payload,
                &rank_reply_wire,
                &rank_req_wire,
            )?;
        if cfg.intake == IntakeMode::Gpu {
            for (rank, &landed) in rank_gpu_landed.iter().enumerate() {
                ensure!(
                    landed == plan.total_waves,
                    "rank {rank} GPU-landed wave count {landed} != planned {}",
                    plan.total_waves
                );
            }
        }
        let total_wire_bytes = reply_wire_bytes + request_wire_bytes;

        let verdict = evaluate_gate(
            reply_payload_bytes,
            reply_wire_bytes,
            request_wire_bytes,
            plan.tokens_per_layer,
            wall_seconds,
            cfg.threshold_gb_s,
        )?;
        let mut sorted_waves = wave_latencies_ms.clone();
        sorted_waves.sort_by(f64::total_cmp);
        let wave_ms_mean =
            wave_latencies_ms.iter().sum::<f64>() / wave_latencies_ms.len().max(1) as f64;
        let mut per_rank = Vec::with_capacity(plan.world);
        for rank in 0..plan.world {
            let mut r_sorted = rank_arrivals_ms[rank].clone();
            r_sorted.sort_by(f64::total_cmp);
            let r_total = rank_reply_wire[rank] + rank_req_wire[rank];
            per_rank.push(RankMetrics {
                rank,
                peer: cfg.peers[rank].to_string(),
                executor_id: executors[rank],
                reply_payload_bytes: rank_reply_payload[rank],
                reply_wire_bytes: rank_reply_wire[rank],
                request_wire_bytes: rank_req_wire[rank],
                total_wire_bytes: r_total,
                reply_ingest_gb_s: rank_reply_wire[rank] as f64 / 1e9 / wall_seconds,
                total_wire_gb_s: r_total as f64 / 1e9 / wall_seconds,
                gpu_landed_waves: rank_gpu_landed[rank],
                landing_device: rank_devices.get(rank).copied(),
                wave_arrival_p50_ms: (!r_sorted.is_empty()).then(|| percentile(&r_sorted, 0.50)),
                wave_arrival_p95_ms: (!r_sorted.is_empty()).then(|| percentile(&r_sorted, 0.95)),
            });
        }
        let per_device = if rank_devices.is_empty() {
            Vec::new()
        } else {
            summarize_devices(&rank_devices, &rank_reply_wire, &device_wave_landed_ms, wall_seconds)?
        };

        Ok(Some(PassReport {
            repeat,
            wall_seconds,
            waves_completed: wave_specs.len(),
            reply_payload_bytes,
            reply_wire_bytes,
            request_wire_bytes,
            total_wire_bytes,
            reply_ingest_gb_s: verdict.reply_ingest_gb_s,
            request_egress_gb_s: verdict.request_egress_gb_s,
            total_wire_gb_s: verdict.total_wire_gb_s,
            implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
            wave_ms_mean,
            wave_ms_p50: percentile(&sorted_waves, 0.50),
            wave_ms_p95: percentile(&sorted_waves, 0.95),
            wave_ms_p99: percentile(&sorted_waves, 0.99),
            per_rank,
            per_device,
            nic_deltas,
            host_load,
            verdict,
        }))
    };

    // Untimed warmup pass (excluded from measurement per AGENTS.md).
    if cfg.warmup_waves > 0 {
        let warmup_specs: Vec<(u32, u32)> = (0..cfg.warmup_waves)
            .map(|i| {
                let layer = (i % plan.layers) as u32 + 1;
                let rows = plan.waves_per_layer[i % plan.waves_per_layer.len()];
                (layer, rows)
            })
            .collect();
        run_wave_schedule(&warmup_specs, false, 0)?;
    }

    let mut pass_specs = Vec::with_capacity(plan.total_waves);
    for layer in 1..=plan.layers {
        for &rows in &plan.waves_per_layer {
            pass_specs.push((layer as u32, rows));
        }
    }

    let mut passes = Vec::with_capacity(cfg.repeats);
    for repeat in 1..=cfg.repeats {
        let pass = run_wave_schedule(&pass_specs, true, repeat)?
            .context("timed pass produced no report")?;
        passes.push(pass);
    }

    // Drop templates & egress views, then `SparkExperts`, before `device_guard` frees GPU memory.
    drop(run_wave_schedule);
    drop(templates);
    drop(egress_arenas);
    drop(tp);
    drop(device_guard);

    summarize_report(
        TransportKind::Roce,
        cfg,
        plan.clone(),
        landing_probes,
        passes,
    )
}

async fn run_tcp_client(cfg: &ClientConfig, plan: &WorkloadPlan) -> Result<ReplayReport> {
    ensure_ergo_geometry()?;
    ensure!(
        cfg.intake == IntakeMode::Host,
        "TCP loopback transport supports only --intake host"
    );
    let world = SparkWorld::canonical(plan.world)?;
    let executors = world.topology().executor_ids();
    let transport_cfg = TcpTransportConfig {
        timing: false,
        timeout: Duration::from_secs(cfg.timeout_secs),
        max_frame_bytes: plan.max_frame_bytes.max(1 << 20),
    };
    let mut tp = V41Tp4Tcp::new_world(world, &cfg.peers, plan.unit_rows, transport_cfg)?;
    let hidden_row_bytes =
        ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(ExpertGeometry::ERGO.hidden as usize)?;
    let max_hidden_bytes = (plan.unit_rows as usize) * hidden_row_bytes;
    let hidden_buf = Bytes::from(vec![0x3cu8; max_hidden_bytes]);
    let mut templates = RequestTemplateTable::build(
        plan,
        1,
        0,
        IntakeMode::Host,
        None,
        &hidden_buf,
    )?;
    let mut seq = 1u64;

    if cfg.warmup_waves > 0 {
        for i in 0..cfg.warmup_waves {
            let layer = (i % plan.layers) as u32 + 1;
            let rows = plan.waves_per_layer[i % plan.waves_per_layer.len()];
            let tpl_idx = templates.index_for(0, rows)?;
            let tpl = templates.prepare_mut(tpl_idx, seq, layer);
            seq += 1;
            tp.execute(&tpl.request, |_rank, _start, _bytes| Ok(())).await?;
        }
    }

    let mut pass_specs = Vec::with_capacity(plan.total_waves);
    for layer in 1..=plan.layers {
        for &rows in &plan.waves_per_layer {
            pass_specs.push((layer as u32, rows));
        }
    }
    let pass_template_indices: Vec<usize> = pass_specs
        .iter()
        .map(|&(_layer, rows)| templates.index_for(0, rows))
        .collect::<Result<Vec<_>>>()?;

    let mut passes = Vec::with_capacity(cfg.repeats);
    for repeat in 1..=cfg.repeats {
        let host_before = traffic::read_host_load(Path::new("/"));
        let mut rank_reply_payload = vec![0u64; plan.world];
        let mut rank_reply_wire = vec![0u64; plan.world];
        let mut rank_req_wire = vec![0u64; plan.world];
        let mut rank_arrivals_ms: Vec<Vec<f64>> = (0..plan.world)
            .map(|_| Vec::with_capacity(pass_specs.len()))
            .collect();
        let mut wave_latencies_ms = Vec::with_capacity(pass_specs.len());
        let started = Instant::now();

        for (wave_idx, &(layer_id, _rows)) in pass_specs.iter().enumerate() {
            let request_id = seq;
            seq += 1;
            let tpl = templates.prepare_mut(pass_template_indices[wave_idx], request_id, layer_id);
            let req_wire = tpl.request_wire_bytes as u64;
            let expected_payload = tpl.expected_payload_bytes;
            let wave_started = Instant::now();
            tp.execute(&tpl.request, |rank, start, bytes| {
                ensure!(start == 0, "Ergo partial reply must start at row 0, got {start}");
                ensure!(
                    bytes.len() == expected_payload,
                    "rank {rank} payload {} != expected {expected_payload}",
                    bytes.len()
                );
                if cfg.verify_pattern {
                    let expected = deterministic_pattern_byte(executors[rank], request_id, layer_id);
                    ensure!(
                        bytes.first() == Some(&expected)
                            && bytes.last() == Some(&expected)
                            && bytes[bytes.len() / 2] == expected,
                        "rank {rank} request {request_id} pattern mismatch"
                    );
                }
                rank_arrivals_ms[rank].push(wave_started.elapsed().as_secs_f64() * 1e3);
                rank_reply_payload[rank] += bytes.len() as u64;
                rank_reply_wire[rank] +=
                    (bytes.len() + EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN) as u64;
                Ok(())
            })
            .await?;
            for r in &mut rank_req_wire {
                *r += req_wire;
            }
            wave_latencies_ms.push(wave_started.elapsed().as_secs_f64() * 1e3);
        }

        let wall_seconds = started.elapsed().as_secs_f64();
        let host_after = traffic::read_host_load(Path::new("/"));
        let host_load = HostLoadWindow::from_samples(host_before, host_after);
        let (reply_payload_bytes, reply_wire_bytes, request_wire_bytes) =
            verify_pass_rank_totals(
                plan,
                &rank_reply_payload,
                &rank_reply_wire,
                &rank_req_wire,
            )?;
        let total_wire_bytes = reply_wire_bytes + request_wire_bytes;
        let verdict = evaluate_gate(
            reply_payload_bytes,
            reply_wire_bytes,
            request_wire_bytes,
            plan.tokens_per_layer,
            wall_seconds,
            cfg.threshold_gb_s,
        )?;
        let mut sorted_waves = wave_latencies_ms.clone();
        sorted_waves.sort_by(f64::total_cmp);
        let wave_ms_mean =
            wave_latencies_ms.iter().sum::<f64>() / wave_latencies_ms.len().max(1) as f64;
        let mut per_rank = Vec::with_capacity(plan.world);
        for rank in 0..plan.world {
            let mut r_sorted = rank_arrivals_ms[rank].clone();
            r_sorted.sort_by(f64::total_cmp);
            let r_total = rank_reply_wire[rank] + rank_req_wire[rank];
            per_rank.push(RankMetrics {
                rank,
                peer: cfg.peers[rank].to_string(),
                executor_id: executors[rank],
                reply_payload_bytes: rank_reply_payload[rank],
                reply_wire_bytes: rank_reply_wire[rank],
                request_wire_bytes: rank_req_wire[rank],
                total_wire_bytes: r_total,
                reply_ingest_gb_s: rank_reply_wire[rank] as f64 / 1e9 / wall_seconds,
                total_wire_gb_s: r_total as f64 / 1e9 / wall_seconds,
                gpu_landed_waves: 0,
                landing_device: None,
                wave_arrival_p50_ms: (!r_sorted.is_empty()).then(|| percentile(&r_sorted, 0.50)),
                wave_arrival_p95_ms: (!r_sorted.is_empty()).then(|| percentile(&r_sorted, 0.95)),
            });
        }
        passes.push(PassReport {
            repeat,
            wall_seconds,
            waves_completed: pass_specs.len(),
            reply_payload_bytes,
            reply_wire_bytes,
            request_wire_bytes,
            total_wire_bytes,
            reply_ingest_gb_s: verdict.reply_ingest_gb_s,
            request_egress_gb_s: verdict.request_egress_gb_s,
            total_wire_gb_s: verdict.total_wire_gb_s,
            implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
            wave_ms_mean,
            wave_ms_p50: percentile(&sorted_waves, 0.50),
            wave_ms_p95: percentile(&sorted_waves, 0.95),
            wave_ms_p99: percentile(&sorted_waves, 0.99),
            per_rank,
            per_device: Vec::new(),
            nic_deltas: Vec::new(),
            host_load,
            verdict,
        });
    }

    summarize_report(TransportKind::Tcp, cfg, plan.clone(), Vec::new(), passes)
}

fn verify_pass_totals_against_plan(
    plan: &WorkloadPlan,
    observed_reply_payload_bytes: u64,
    observed_reply_wire_bytes: u64,
    observed_request_wire_bytes: u64,
) -> Result<()> {
    ensure!(
        observed_reply_payload_bytes == plan.pass_reply_payload_bytes_total
            && observed_reply_wire_bytes == plan.pass_reply_wire_bytes_total
            && observed_request_wire_bytes == plan.pass_request_wire_bytes_total,
        "observed byte count mismatch: got (reply_payload={observed_reply_payload_bytes}, reply_wire={observed_reply_wire_bytes}, req_wire={observed_request_wire_bytes}) vs plan ({}, {}, {})",
        plan.pass_reply_payload_bytes_total,
        plan.pass_reply_wire_bytes_total,
        plan.pass_request_wire_bytes_total
    );
    Ok(())
}

fn verify_pass_rank_totals(
    plan: &WorkloadPlan,
    rank_reply_payload: &[u64],
    rank_reply_wire: &[u64],
    rank_req_wire: &[u64],
) -> Result<(u64, u64, u64)> {
    ensure!(
        rank_reply_payload.len() == plan.world
            && rank_reply_wire.len() == plan.world
            && rank_req_wire.len() == plan.world,
        "rank byte arrays ({}, {}, {}) do not match world {}",
        rank_reply_payload.len(),
        rank_reply_wire.len(),
        rank_req_wire.len(),
        plan.world
    );
    for rank in 0..plan.world {
        ensure!(
            rank_reply_payload[rank] == plan.pass_reply_payload_bytes_per_rank
                && rank_reply_wire[rank] == plan.pass_reply_wire_bytes_per_rank
                && rank_req_wire[rank] == plan.pass_request_wire_bytes_per_rank,
            "rank {rank} observed byte count mismatch: got (reply_payload={}, reply_wire={}, req_wire={}) vs plan per-rank ({}, {}, {})",
            rank_reply_payload[rank],
            rank_reply_wire[rank],
            rank_req_wire[rank],
            plan.pass_reply_payload_bytes_per_rank,
            plan.pass_reply_wire_bytes_per_rank,
            plan.pass_request_wire_bytes_per_rank
        );
    }
    let observed_reply_payload: u64 = rank_reply_payload.iter().sum();
    let observed_reply_wire: u64 = rank_reply_wire.iter().sum();
    let observed_request_wire: u64 = rank_req_wire.iter().sum();
    verify_pass_totals_against_plan(
        plan,
        observed_reply_payload,
        observed_reply_wire,
        observed_request_wire,
    )?;
    Ok((
        observed_reply_payload,
        observed_reply_wire,
        observed_request_wire,
    ))
}

fn midpoint_u64(a: u64, b: u64) -> u64 {
    a.min(b) + a.abs_diff(b) / 2
}

/// Computes the summary median wall time and gate verdict strictly from observed
/// per-pass byte totals (never from static `plan.pass_*` totals).
fn summarize_observed_gate(
    passes: &[PassReport],
    tokens_per_layer: usize,
    threshold_gb_s: f64,
) -> Result<(f64, u64, u64, u64, GateVerdict)> {
    ensure!(!passes.is_empty(), "at least one timed pass is required");
    let mut order: Vec<usize> = (0..passes.len()).collect();
    order.sort_by(|&a, &b| passes[a].wall_seconds.total_cmp(&passes[b].wall_seconds));
    let mid = order.len() / 2;
    let (median_wall, observed_reply_payload, observed_reply_wire, observed_request_wire) =
        if order.len() % 2 == 1 {
            let p = &passes[order[mid]];
            (
                p.wall_seconds,
                p.reply_payload_bytes,
                p.reply_wire_bytes,
                p.request_wire_bytes,
            )
        } else {
            let lo = &passes[order[mid - 1]];
            let hi = &passes[order[mid]];
            (
                0.5 * (lo.wall_seconds + hi.wall_seconds),
                midpoint_u64(lo.reply_payload_bytes, hi.reply_payload_bytes),
                midpoint_u64(lo.reply_wire_bytes, hi.reply_wire_bytes),
                midpoint_u64(lo.request_wire_bytes, hi.request_wire_bytes),
            )
        };
    let summary_verdict = evaluate_gate(
        observed_reply_payload,
        observed_reply_wire,
        observed_request_wire,
        tokens_per_layer,
        median_wall,
        threshold_gb_s,
    )?;
    Ok((
        median_wall,
        observed_reply_payload,
        observed_reply_wire,
        observed_request_wire,
        summary_verdict,
    ))
}

/// Verifies that every timed GPU-intake pass (`ByteAccounting::PlanDerivedLandedMask`)
/// is corroborated by clean hardware NIC `port_rcv_data` deltas (`rx_bytes >=
/// plan.pass_reply_wire_bytes_total`, `counter_reset_detected == false`, and empty
/// `hw_error_deltas`). Fails closed (`Err(reason)`) when hardware counters are absent,
/// when a probed `rdma_device` is empty or absent from `nic_deltas`, or when counters are
/// reset, errored, or short so GPU intake cannot claim `gate_eligible = true` on a
/// plan-derived tautology or unrelated NIC traffic.
fn verify_gpu_nic_corroboration(
    plan: &WorkloadPlan,
    gpu_landing_probes: &[GpuLandingProbe],
    passes: &[PassReport],
) -> std::result::Result<(), String> {
    // Split landing probes every GPU over the same NIC route: they must all name it.
    let mut preferred_device: Option<&str> = None;
    for probe in gpu_landing_probes {
        let dev = probe.rdma_device.trim();
        if dev.is_empty() {
            return Err(
                "GPU intake (plan_derived_landed_mask) NIC corroboration failed: probe rdma_device is empty"
                    .to_owned(),
            );
        }
        match preferred_device {
            Some(prev) if prev != dev => {
                return Err(format!(
                    "GPU intake (plan_derived_landed_mask) NIC corroboration failed: landing probes disagree on rdma_device ({prev} vs {dev})"
                ));
            }
            _ => preferred_device = Some(dev),
        }
    }
    for pass in passes {
        if pass.nic_deltas.is_empty() {
            return Err(format!(
                "GPU intake (plan_derived_landed_mask) requires hardware NIC counter corroboration: pass {} recorded no nic_deltas",
                pass.repeat
            ));
        }
        let matched: Vec<&PortCounterDelta> = match preferred_device {
            Some(dev) => {
                let exact: Vec<&PortCounterDelta> =
                    pass.nic_deltas.iter().filter(|d| d.device == dev).collect();
                if exact.is_empty() {
                    return Err(format!(
                        "GPU intake (plan_derived_landed_mask) NIC corroboration failed on pass {}: probe device {dev} absent from hardware nic_deltas",
                        pass.repeat
                    ));
                }
                exact
            }
            None => pass.nic_deltas.iter().collect(),
        };
        let mut total_rx_bytes = 0u64;
        let mut any_rx_present = false;
        for delta in &matched {
            if delta.counter_reset_detected {
                return Err(format!(
                    "GPU intake (plan_derived_landed_mask) NIC corroboration failed on pass {}: counter_reset_detected=true on {}:{}",
                    pass.repeat, delta.device, delta.port
                ));
            }
            if !delta.hw_error_deltas.is_empty() {
                let errs: Vec<String> = delta
                    .hw_error_deltas
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                return Err(format!(
                    "GPU intake (plan_derived_landed_mask) NIC corroboration failed on pass {}: non-empty hw_error_deltas on {}:{} ({})",
                    pass.repeat,
                    delta.device,
                    delta.port,
                    errs.join(", ")
                ));
            }
            if let Some(rx) = delta.rx_bytes {
                any_rx_present = true;
                total_rx_bytes = total_rx_bytes.saturating_add(rx);
            }
        }
        if !any_rx_present {
            return Err(format!(
                "GPU intake (plan_derived_landed_mask) NIC corroboration failed on pass {}: rx_bytes missing from hardware nic_deltas",
                pass.repeat
            ));
        }
        if total_rx_bytes < plan.pass_reply_wire_bytes_total {
            return Err(format!(
                "GPU intake (plan_derived_landed_mask) NIC corroboration failed on pass {}: hardware rx_bytes ({total_rx_bytes}) < planned pass_reply_wire_bytes_total ({})",
                pass.repeat, plan.pass_reply_wire_bytes_total
            ));
        }
    }
    Ok(())
}

fn summarize_report(
    transport: TransportKind,
    cfg: &ClientConfig,
    plan: WorkloadPlan,
    gpu_landing_probes: Vec<GpuLandingProbe>,
    passes: Vec<PassReport>,
) -> Result<ReplayReport> {
    ensure!(!passes.is_empty(), "at least one timed pass is required");
    for pass in &passes {
        ensure!(
            pass.waves_completed == plan.total_waves,
            "pass {} completed {} waves != planned {}",
            pass.repeat,
            pass.waves_completed,
            plan.total_waves
        );
        ensure!(
            pass.per_rank.len() == plan.world,
            "pass {} reported {} ranks != planned world {}",
            pass.repeat,
            pass.per_rank.len(),
            plan.world
        );
        verify_pass_totals_against_plan(
            &plan,
            pass.reply_payload_bytes,
            pass.reply_wire_bytes,
            pass.request_wire_bytes,
        )?;
    }
    let (
        median_wall,
        observed_reply_payload_bytes,
        observed_reply_wire_bytes,
        observed_request_wire_bytes,
        summary_verdict,
    ) = summarize_observed_gate(&passes, plan.tokens_per_layer, cfg.threshold_gb_s)?;
    let byte_accounting = ByteAccounting::for_intake(cfg.intake);
    let mut ineligible_reasons: Vec<String> = Vec::new();
    if cfg.verify_pattern {
        ineligible_reasons.push(
            "--verify-pattern is diagnostic-only: server pattern fill and client byte scanning run inside the timed window".to_owned(),
        );
    }
    if byte_accounting == ByteAccounting::PlanDerivedLandedMask {
        if let Err(reason) = verify_gpu_nic_corroboration(&plan, &gpu_landing_probes, &passes)
        {
            ineligible_reasons.push(reason);
        }
    }
    let gate_eligible = ineligible_reasons.is_empty();
    let gate_ineligible_reason = (!ineligible_reasons.is_empty()).then(|| ineligible_reasons.join("; "));
    let (cuda_devices, rank_landing_devices) = if transport == TransportKind::Roce {
        (cfg.devices.clone(), cfg.rank_landing_devices(plan.world)?)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(ReplayReport {
        tool: "ergo-reply-replay",
        transport,
        intake: cfg.intake,
        cuda_devices,
        rank_landing_devices,
        registered_egress: cfg.registered_egress && transport == TransportKind::Roce,
        verify_pattern: cfg.verify_pattern,
        gate_eligible,
        gate_ineligible_reason,
        byte_accounting,
        byte_accounting_note: byte_accounting.note(),
        warmup_waves: cfg.warmup_waves,
        plan,
        gpu_landing_probes,
        passes,
        observed_reply_payload_bytes,
        observed_reply_wire_bytes,
        observed_request_wire_bytes,
        summary_wall_seconds_median: median_wall,
        summary_verdict,
    })
}

async fn run_inproc_tcp_loopback(mut cfg: ClientConfig) -> Result<ReplayReport> {
    ensure_ergo_geometry()?;
    cfg.transport = TransportKind::Tcp;
    cfg.intake = IntakeMode::Host;
    cfg.registered_egress = false;
    let world = if cfg.peers.is_empty() {
        ERGO_DEFAULT_WORLD
    } else {
        cfg.peers.len()
    };
    let plan = WorkloadPlan::build(
        world,
        cfg.layers,
        cfg.tokens,
        cfg.unit_rows,
        cfg.uniform_unit_rows,
        cfg.format,
        cfg.waves_in_flight,
        cfg.ring_depth,
    )?;
    // TCP server's fixed frame limit is 64 MiB; enforce upfront so callers get a clear message.
    ensure!(
        plan.max_frame_bytes <= 64 * 1024 * 1024,
        "loopback TCP frame {} B exceeds 64 MiB TCP test ceiling; pass smaller --unit-rows (e.g. 16..64) for CPU loopback",
        plan.max_frame_bytes
    );

    let mut peers = Vec::with_capacity(world);
    let mut handles = Vec::with_capacity(world);
    for rank in 0..world {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        peers.push(listener.local_addr()?);
        let executor: Arc<dyn ProtocolV2ExpertExecutor> = Arc::new(ErgoReplayExecutor::new(
            rank,
            world,
            plan.unit_rows,
            plan.format,
            TransportKind::Tcp,
            ServerMode::HostCopy,
            cfg.verify_pattern,
        )?);
        handles.push(tokio::spawn(async move {
            let _ = serve_protocol_v2_tcp_listener_with_executor(listener, executor).await;
        }));
    }
    cfg.peers = peers;
    let report = run_tcp_client(&cfg, &plan).await;
    for handle in handles {
        handle.abort();
    }
    report
}

fn print_report_banner(report: &ReplayReport) {
    let v = &report.summary_verdict;
    eprintln!(
        "=== ergo-reply-replay ({:?}, intake={}, format={}, world={}, waves={}, repeats={}, byte_accounting={}, gate_eligible={}) ===",
        report.transport,
        report.intake.label(),
        report.plan.format.label(),
        report.plan.world,
        report.plan.total_waves,
        report.passes.len(),
        report.byte_accounting.label(),
        report.gate_eligible,
    );
    if let Some(reason) = &report.gate_ineligible_reason {
        eprintln!("  [DIAGNOSTIC ONLY — NOT GATE-ELIGIBLE]: {reason}");
    }
    if !report.cuda_devices.is_empty() {
        eprintln!(
            "  cuda_devices={:?}  rank_landing_devices={:?}",
            report.cuda_devices, report.rank_landing_devices
        );
    }
    eprintln!(
        "  observed bytes/pass: reply={:.3} GB ({} B) + request={:.3} GB ({} B) = total_wire={:.3} GB ({} B)",
        report.observed_reply_wire_bytes as f64 / 1e9,
        report.observed_reply_wire_bytes,
        report.observed_request_wire_bytes as f64 / 1e9,
        report.observed_request_wire_bytes,
        (report.observed_reply_wire_bytes + report.observed_request_wire_bytes) as f64 / 1e9,
        report.observed_reply_wire_bytes + report.observed_request_wire_bytes
    );
    eprintln!("  byte_accounting: {} ({})", report.byte_accounting.label(), report.byte_accounting_note);
    eprintln!(
        "  median: wall={:.3}s  reply_ingest={:.2} GB/s  total_wire={:.2} GB/s  wire_ceiling={:.0} tok/s",
        v.wall_seconds, v.reply_ingest_gb_s, v.total_wire_gb_s, v.implied_wire_ceiling_tok_s
    );
    if let Some(last) = report.passes.last() {
        for r in &last.per_rank {
            eprintln!(
                "  rank {} ({}): reply_ingest={:.2} GB/s  total_wire={:.2} GB/s  landed_waves={}",
                r.rank, r.peer, r.reply_ingest_gb_s, r.total_wire_gb_s, r.gpu_landed_waves
            );
        }
        for d in &last.per_device {
            let fmt_ms = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1}"));
            eprintln!(
                "  device {} (ranks {:?}): reply_ingest={:.2} GB/s  wave_landed p50={} ms p95={} ms",
                d.device,
                d.ranks,
                d.reply_ingest_gb_s,
                fmt_ms(d.wave_landed_p50_ms),
                fmt_ms(d.wave_landed_p95_ms)
            );
        }
    }
    eprintln!("  VERDICT: {:?} — {}", v.verdict, v.reason);
}

fn parse_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .with_context(|| format!("missing value for {flag}"))
}

fn parse_client_args(args: &[String], loopback_defaults: bool) -> Result<ClientConfig> {
    let mut cfg = ClientConfig::default();
    if loopback_defaults {
        cfg.transport = TransportKind::Tcp;
        cfg.intake = IntakeMode::Host;
        cfg.layers = 3;
        cfg.tokens = 48;
        cfg.unit_rows = 16;
        cfg.warmup_waves = 2;
        cfg.registered_egress = false;
        cfg.verify_pattern = true;
    }
    let mut device_flag: Option<&'static str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            flag @ ("--device" | "--devices") => {
                if let Some(prev) = device_flag {
                    bail!("pass one of --device or --devices once (got {prev} and {flag})");
                }
                let raw = parse_flag_value(args, &mut i, flag)?;
                cfg.devices = if flag == "--device" {
                    let device: i32 = raw
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid CUDA device `{raw}` for --device"))?;
                    ensure!(device >= 0, "CUDA device must be >= 0, got {device}");
                    vec![device]
                } else {
                    parse_device_list(&raw)?
                };
                device_flag = Some(if flag == "--device" { "--device" } else { "--devices" });
            }
            "--peers" => {
                let raw = parse_flag_value(args, &mut i, "--peers")?;
                cfg.peers = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<SocketAddr>()
                            .with_context(|| format!("invalid peer SocketAddr `{s}`"))
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
            "--transport" => {
                cfg.transport = TransportKind::parse(&parse_flag_value(args, &mut i, "--transport")?)?;
            }
            "--intake" => {
                cfg.intake = IntakeMode::parse(&parse_flag_value(args, &mut i, "--intake")?)?;
            }
            "--native-lib" => {
                cfg.native_lib = Some(PathBuf::from(parse_flag_value(args, &mut i, "--native-lib")?));
            }
            "--layers" => {
                cfg.layers = parse_flag_value(args, &mut i, "--layers")?.parse()?;
            }
            "--tokens" => {
                cfg.tokens = parse_flag_value(args, &mut i, "--tokens")?.parse()?;
            }
            "--unit-rows" => {
                cfg.unit_rows = parse_flag_value(args, &mut i, "--unit-rows")?.parse()?;
            }
            "--uniform-unit-rows" => cfg.uniform_unit_rows = true,
            "--waves-in-flight" => {
                cfg.waves_in_flight = parse_flag_value(args, &mut i, "--waves-in-flight")?.parse()?;
            }
            "--ring-depth" => {
                cfg.ring_depth = parse_flag_value(args, &mut i, "--ring-depth")?.parse()?;
            }
            "--warmup-waves" => {
                cfg.warmup_waves = parse_flag_value(args, &mut i, "--warmup-waves")?.parse()?;
            }
            "--repeats" => {
                cfg.repeats = parse_flag_value(args, &mut i, "--repeats")?.parse()?;
            }
            "--format" => {
                cfg.format = WireFormat::parse(&parse_flag_value(args, &mut i, "--format")?)?;
            }
            "--threshold-gb-s" => {
                cfg.threshold_gb_s = parse_flag_value(args, &mut i, "--threshold-gb-s")?.parse()?;
            }
            "--timeout-secs" => {
                cfg.timeout_secs = parse_flag_value(args, &mut i, "--timeout-secs")?.parse()?;
            }
            "--no-egress" => cfg.registered_egress = false,
            "--verify-pattern" => cfg.verify_pattern = true,
            "--json-out" => {
                cfg.json_out = Some(PathBuf::from(parse_flag_value(args, &mut i, "--json-out")?));
            }
            "--fail-on-stop" => cfg.fail_on_stop = true,
            other => bail!("unknown flag `{other}`"),
        }
        i += 1;
    }
    ensure!(cfg.repeats > 0, "--repeats must be >= 1");
    ensure!(
        !(cfg.verify_pattern && cfg.fail_on_stop),
        "--verify-pattern is diagnostic-only (gate_eligible=false) and cannot be combined with --fail-on-stop"
    );
    // Fail before any hardware is touched: split landing is RoCE `gpu` only and must
    // divide the Spark ranks evenly.
    if !cfg.peers.is_empty() {
        cfg.rank_landing_devices(cfg.peers.len())?;
    } else if cfg.devices.len() > 1 {
        cfg.rank_landing_devices(cfg.devices.len())?;
    }
    Ok(cfg)
}

#[derive(Debug, Clone)]
struct ServerConfig {
    rank: usize,
    world: usize,
    bind: String,
    transport: TransportKind,
    format: WireFormat,
    max_rows: u32,
    server_mode: ServerMode,
    verify_pattern: bool,
    native_lib: Option<PathBuf>,
}

fn parse_server_args(args: &[String]) -> Result<ServerConfig> {
    let mut rank: Option<usize> = None;
    let mut world = ERGO_DEFAULT_WORLD;
    let mut bind: Option<String> = None;
    let mut transport = TransportKind::Roce;
    let mut format = WireFormat::I8;
    let mut max_rows = ERGO_DEFAULT_UNIT_ROWS;
    let mut explicit_server_mode: Option<ServerMode> = None;
    let mut verify_pattern = false;
    let mut native_lib: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rank" => rank = Some(parse_flag_value(args, &mut i, "--rank")?.parse()?),
            "--world" => world = parse_flag_value(args, &mut i, "--world")?.parse()?,
            "--bind" => bind = Some(parse_flag_value(args, &mut i, "--bind")?),
            "--transport" => {
                transport = TransportKind::parse(&parse_flag_value(args, &mut i, "--transport")?)?
            }
            "--format" => format = WireFormat::parse(&parse_flag_value(args, &mut i, "--format")?)?,
            "--max-rows" => max_rows = parse_flag_value(args, &mut i, "--max-rows")?.parse()?,
            "--server-mode" => {
                explicit_server_mode = Some(ServerMode::parse(&parse_flag_value(
                    args,
                    &mut i,
                    "--server-mode",
                )?)?)
            }
            "--verify-pattern" => verify_pattern = true,
            "--native-lib" => {
                native_lib = Some(PathBuf::from(parse_flag_value(args, &mut i, "--native-lib")?))
            }
            other => bail!("unknown server flag `{other}`"),
        }
        i += 1;
    }

    let rank = rank.context("server requires --rank <0..world-1>")?;
    let bind = bind.context("server requires --bind <ip:port>")?;
    let server_mode = match (transport, explicit_server_mode) {
        (TransportKind::Roce, None) => ServerMode::ZeroCopy,
        (TransportKind::Tcp, None) => ServerMode::HostCopy,
        (TransportKind::Tcp, Some(ServerMode::ZeroCopy)) => {
            bail!(
                "--server-mode zero-copy requires --transport roce; omit --server-mode or pass --server-mode host-copy for --transport tcp"
            );
        }
        (_, Some(mode)) => mode,
    };

    Ok(ServerConfig {
        rank,
        world,
        bind,
        transport,
        format,
        max_rows,
        server_mode,
        verify_pattern,
        native_lib,
    })
}

fn usage() -> &'static str {
    "Usage:\n  \
     ergo-reply-replay dry-run [--world 6] [--layers 63] [--tokens 8192] [--unit-rows 2752] [--uniform-unit-rows] [--format i8] [--devices 0,1]\n  \
     ergo-reply-replay server --rank <0..world-1> --bind <ip:port> [--world 6] [--transport roce|tcp] [--format i8] [--max-rows 2752] [--server-mode zero-copy|host-copy] [--verify-pattern] [--native-lib PATH]\n  \
     ergo-reply-replay client --peers <ip:port,...> [--transport roce|tcp] [--intake host|gpu|pinned-h2d] [--device 0 | --devices 0,1 (gpu intake: ranks split evenly, block i lands in devices[i])] [--layers 63] [--tokens 8192] [--unit-rows 2752] [--uniform-unit-rows] [--waves-in-flight 3] [--ring-depth 4] [--warmup-waves 6] [--repeats 1] [--format i8] [--threshold-gb-s 26.0] [--no-egress] [--verify-pattern] [--native-lib PATH] [--json-out PATH] [--fail-on-stop]\n  \
     ergo-reply-replay loopback-test [--layers 3] [--tokens 48] [--unit-rows 16] [--format i8] [--json-out PATH]"
}

fn run_server_cli(args: &[String]) -> Result<()> {
    ensure_ergo_geometry()?;
    let cfg = parse_server_args(args)?;
    if let Some(lib) = cfg.native_lib {
        set_verbs_host_native_library_path(lib)?;
    }
    let executor_id = SparkWorld::canonical(cfg.world)?
        .topology()
        .executor_id(cfg.rank)?;
    let executor: Arc<dyn ProtocolV2ExpertExecutor> = Arc::new(ErgoReplayExecutor::new(
        cfg.rank,
        cfg.world,
        cfg.max_rows,
        cfg.format,
        cfg.transport,
        cfg.server_mode,
        cfg.verify_pattern,
    )?);
    eprintln!(
        "ERGO_REPLY_REPLAY_SERVER_STARTING {}",
        serde_json::json!({
            "rank": cfg.rank,
            "world": cfg.world,
            "executor_id": executor_id,
            "bind": cfg.bind,
            "transport": cfg.transport,
            "format": cfg.format,
            "max_rows": cfg.max_rows,
            "server_mode": cfg.server_mode,
            "verify_pattern": cfg.verify_pattern,
        })
    );
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async {
        match cfg.transport {
            TransportKind::Roce => {
                serve_protocol_v2_verbs_host_with_executor(&cfg.bind, executor).await
            }
            TransportKind::Tcp => {
                let listener = tokio::net::TcpListener::bind(&cfg.bind).await?;
                serve_protocol_v2_tcp_listener_with_executor(listener, executor).await
            }
        }
    })
}

fn run_dry_run_cli(args: &[String]) -> Result<()> {
    let mut world = ERGO_DEFAULT_WORLD;
    let mut layers = ERGO_ROUTED_LAYERS;
    let mut tokens = ERGO_DEFAULT_TOKENS;
    let mut unit_rows = ERGO_DEFAULT_UNIT_ROWS;
    let mut uniform_unit_rows = false;
    let mut format = WireFormat::I8;
    let mut waves_in_flight = ERGO_DEFAULT_WAVES_IN_FLIGHT;
    let mut ring_depth = ERGO_DEFAULT_RING_DEPTH;
    let mut threshold_gb_s = DEFAULT_STOP_THRESHOLD_GB_S;
    let mut devices: Option<Vec<i32>> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--devices" => devices = Some(parse_device_list(&parse_flag_value(args, &mut i, "--devices")?)?),
            "--world" => world = parse_flag_value(args, &mut i, "--world")?.parse()?,
            "--layers" => layers = parse_flag_value(args, &mut i, "--layers")?.parse()?,
            "--tokens" => tokens = parse_flag_value(args, &mut i, "--tokens")?.parse()?,
            "--unit-rows" => unit_rows = parse_flag_value(args, &mut i, "--unit-rows")?.parse()?,
            "--uniform-unit-rows" => uniform_unit_rows = true,
            "--format" => format = WireFormat::parse(&parse_flag_value(args, &mut i, "--format")?)?,
            "--waves-in-flight" => {
                waves_in_flight = parse_flag_value(args, &mut i, "--waves-in-flight")?.parse()?
            }
            "--ring-depth" => ring_depth = parse_flag_value(args, &mut i, "--ring-depth")?.parse()?,
            "--threshold-gb-s" => {
                threshold_gb_s = parse_flag_value(args, &mut i, "--threshold-gb-s")?.parse()?
            }
            other => bail!("unknown dry-run flag `{other}`"),
        }
        i += 1;
    }

    let plan = WorkloadPlan::build(
        world,
        layers,
        tokens,
        unit_rows,
        uniform_unit_rows,
        format,
        waves_in_flight,
        ring_depth,
    )?;
    let split_landing = devices
        .map(|devices| dry_run_split_landing(&plan, &devices))
        .transpose()?;
    let fabric_report = fabric::discover().ok();
    let max_wall_for_reply_gate_s = plan.pass_reply_gb / threshold_gb_s;
    let max_wall_for_total_wire_gate_s = plan.pass_total_wire_gb / threshold_gb_s;
    let out = serde_json::json!({
        "mode": "dry-run",
        "plan": plan,
        "split_landing": split_landing,
        "gate": {
            "threshold_gb_s": threshold_gb_s,
            "max_wall_seconds_reply_ingest_gate": max_wall_for_reply_gate_s,
            "max_wall_seconds_total_wire_gate": max_wall_for_total_wire_gate_s,
            "verdicts": {
                "pass": VerdictKind::PassProceedPhase1a,
                "stop": VerdictKind::StopReplanWireCodecs,
            },
        },
        "local_fabric": fabric_report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// CPU-only view of a `--devices` split: which ranks land where and each GPU's planned
/// reply bytes per pass (the GB/s each GPU needs for a given pass wall time).
fn dry_run_split_landing(plan: &WorkloadPlan, devices: &[i32]) -> Result<serde_json::Value> {
    let rank_devices = rank_landing_devices(plan.world, devices)?;
    let per_device: Vec<serde_json::Value> = device_groups(&rank_devices)
        .into_iter()
        .map(|(device, ranks)| {
            let reply_wire_bytes = plan.pass_reply_wire_bytes_per_rank * ranks.len() as u64;
            serde_json::json!({
                "device": device,
                "ranks": ranks,
                "pass_reply_wire_bytes": reply_wire_bytes,
                "pass_reply_gb": reply_wire_bytes as f64 / 1e9,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "devices": devices,
        "rank_landing_devices": rank_devices,
        "per_device": per_device,
    }))
}

fn emit_report(report: &ReplayReport, json_out: Option<&Path>, fail_on_stop: bool) -> Result<()> {
    print_report_banner(report);
    let json = serde_json::to_string_pretty(report)?;
    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, format!("{json}\n"))?;
    }
    println!("{json}");
    if fail_on_stop
        && (!report.gate_eligible
            || report.summary_verdict.verdict == VerdictKind::StopReplanWireCodecs)
    {
        std::process::exit(3);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("dry-run") => run_dry_run_cli(&args[2..]),
        Some("server") => run_server_cli(&args[2..]),
        Some("client") => {
            let cfg = parse_client_args(&args[2..], false)?;
            ensure!(!cfg.peers.is_empty(), "client requires --peers <ip:port,...>");
            let plan = WorkloadPlan::build(
                cfg.peers.len(),
                cfg.layers,
                cfg.tokens,
                cfg.unit_rows,
                cfg.uniform_unit_rows,
                cfg.format,
                cfg.waves_in_flight,
                cfg.ring_depth,
            )?;
            let report = match cfg.transport {
                TransportKind::Roce => run_roce_client(&cfg, &plan)?,
                TransportKind::Tcp => {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(run_tcp_client(&cfg, &plan))?
                }
            };
            emit_report(&report, cfg.json_out.as_deref(), cfg.fail_on_stop)
        }
        Some("loopback-test") => {
            let cfg = parse_client_args(&args[2..], true)?;
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let report = rt.block_on(run_inproc_tcp_loopback(cfg.clone()))?;
            emit_report(&report, cfg.json_out.as_deref(), cfg.fail_on_stop)
        }
        Some("-h" | "--help" | "help") => {
            println!("{}", usage());
            Ok(())
        }
        _ => bail!("{}", usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies exact Ergo 8K prefill `i8` slab and wire math against live
    /// `PartialFormat::I8`, `ExpertProtocolV2Request::wire_stats()`, and the
    /// measured `sp574-s1-12101501` coordinator (`239,031,112,320` B) and per-rank
    /// (`39,838,518,720` B) counters.
    #[test]
    fn ergo_8k_i8_workload_matches_live_sp574_wire_bytes_to_the_byte() -> Result<()> {
        let plan = WorkloadPlan::build(
            6,
            63,
            8192,
            2752,
            false,
            WireFormat::I8,
            3,
            4,
        )?;
        assert_eq!(plan.waves_per_layer, vec![2752, 2752, 2688]);
        assert_eq!(plan.total_waves, 189);
        assert_eq!(plan.tokens_per_layer, 8192);
        assert_eq!(plan.record_bytes, 8576);
        assert_eq!(Some(plan.record_bytes), cuteafd_core::i8_row::record_bytes(8192));
        assert_eq!(plan.token_reply_bytes_per_rank, 68_608);

        // Exact single-wave slab sizes matching `sp574-s1` coordinator connect logs.
        assert_eq!(plan.max_wave_reply_payload_bytes_per_rank, 188_809_216);
        assert_eq!(plan.max_wave_reply_wire_bytes_per_rank, 188_809_312);
        assert_eq!(plan.max_wave_reply_ring_capacity_bytes, 188_809_344);
        assert_eq!(plan.max_wave_request_wire_bytes_per_rank, 23_623_264);

        // Exact 189-wave x 6-rank totals matching `sp574-s1/summary.md`:
        //   coordinator mlx5_0/1 Engine = 239,031,112,320 B (239.031 GB)
        //   per-Spark rocep1s0f0/1 Engine = 39,838,518,720 B (39.839 GB)
        assert_eq!(plan.pass_reply_payload_bytes_total, 212_449_886_208);
        assert_eq!(plan.pass_reply_wire_bytes_total, 212_449_995_072);
        assert_eq!(plan.pass_request_wire_bytes_total, 26_581_117_248);
        assert_eq!(plan.pass_total_wire_bytes_total, 239_031_112_320);
        assert_eq!(plan.pass_total_wire_bytes_per_rank, 39_838_518_720);
        assert!((plan.pass_total_wire_gb - 239.031_112_32).abs() < 1e-6);
        assert!((plan.bytes_per_token_total_wire / 1e6 - 29.1786).abs() < 1e-3);

        // Cross-check constructed ExpertProtocolV2Request wire size against our formula.
        let hidden = Bytes::from(vec![0u8; 2752 * 8448]);
        let req = build_ergo_request(1, 1, 2752, WireFormat::I8, hidden)?;
        assert_eq!(req.wire_stats().wire_bytes, 23_623_264);
        assert_eq!(
            req.partial_payload_bytes(8, 8192)?,
            Some(188_809_216)
        );

        // Cross-check uniform 189 x 2752-row schedule (`63 * 3 * 2752 * 8 * 8576 * 6`).
        let uniform = WorkloadPlan::build(6, 63, 8192, 2752, true, WireFormat::I8, 3, 4)?;
        assert_eq!(uniform.waves_per_layer, vec![2752, 2752, 2752]);
        assert_eq!(uniform.total_waves, 189);
        assert_eq!(uniform.pass_reply_payload_bytes_total, 214_109_650_944);
        assert_eq!(uniform.pass_reply_wire_bytes_total, 214_109_759_808);
        assert_eq!(uniform.pass_request_wire_bytes_total, 26_788_781_376);
        assert_eq!(uniform.pass_total_wire_bytes_total, 240_898_541_184);

        // Verify all Ergo partial wire formats stay consistent with loader `PartialFormat`.
        for (fmt, expected_rec) in [
            (WireFormat::I8, 8576usize),
            (WireFormat::Fp8, 8448),
            (WireFormat::Nvfp4, 4624),
            (WireFormat::Bf16, 16384),
        ] {
            assert_eq!(fmt.record_bytes(8192), expected_rec);
            assert_eq!(PartialFormat::from(fmt.core_format()).row_bytes(8192), expected_rec);
        }
        Ok(())
    }

    /// Verifies fail-closed `> 26.0 GB/s` stop/re-plan verdict boundaries.
    #[test]
    fn stop_replan_gate_enforces_strict_26_gb_s_boundary_fail_closed() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;

        // Clear PASS: 5.0s -> ~42.49 GB/s reply ingest, ~47.81 GB/s total wire.
        let pass = evaluate_gate(
            plan.pass_reply_payload_bytes_total,
            plan.pass_reply_wire_bytes_total,
            plan.pass_request_wire_bytes_total,
            plan.tokens_per_layer,
            5.0,
            26.0,
        )?;
        assert_eq!(pass.verdict, VerdictKind::PassProceedPhase1a);
        assert!(pass.reply_ingest_clears_gate && pass.total_wire_clears_gate);
        assert!(pass.reply_ingest_gb_s > 42.0);
        assert!(pass.total_wire_gb_s > 47.0);

        // Exact boundary (reply_ingest == 26.0 GB/s) MUST fail closed (STOP).
        let exact_wall = plan.pass_reply_wire_bytes_total as f64 / 1e9 / 26.0;
        let boundary = evaluate_gate(
            plan.pass_reply_payload_bytes_total,
            plan.pass_reply_wire_bytes_total,
            plan.pass_request_wire_bytes_total,
            plan.tokens_per_layer,
            exact_wall,
            26.0,
        )?;
        assert_eq!(boundary.verdict, VerdictKind::StopReplanWireCodecs);
        assert!(!boundary.reply_ingest_clears_gate);
        assert!(boundary.total_wire_clears_gate);

        // Borderline case (8.5s: reply_ingest = 24.99 GB/s <= 26, total_wire = 28.12 GB/s > 26):
        // fails closed on reply ingest while clearly noting total_wire > 26.
        let borderline = evaluate_gate(
            plan.pass_reply_payload_bytes_total,
            plan.pass_reply_wire_bytes_total,
            plan.pass_request_wire_bytes_total,
            plan.tokens_per_layer,
            8.5,
            26.0,
        )?;
        assert_eq!(borderline.verdict, VerdictKind::StopReplanWireCodecs);
        assert!(!borderline.reply_ingest_clears_gate);
        assert!(borderline.total_wire_clears_gate);
        assert!(borderline.reason.contains("borderline"));

        // Clear STOP (11.24s, matching raptor cross-RC dma-buf GPU landing at ~18.9 GB/s).
        let stop = evaluate_gate(
            plan.pass_reply_payload_bytes_total,
            plan.pass_reply_wire_bytes_total,
            plan.pass_request_wire_bytes_total,
            plan.tokens_per_layer,
            11.24,
            26.0,
        )?;
        assert_eq!(stop.verdict, VerdictKind::StopReplanWireCodecs);
        assert!(!stop.reply_ingest_clears_gate && !stop.total_wire_clears_gate);
        assert!(stop.reply_ingest_gb_s < 19.5);

        // Invalid wall_seconds / threshold rejected fail-closed.
        assert!(evaluate_gate(1, 1, 1, 1, 0.0, 26.0).is_err());
        assert!(evaluate_gate(1, 1, 1, 1, f64::NAN, 26.0).is_err());
        assert!(evaluate_gate(1, 1, 1, 1, 1.0, 0.0).is_err());
        Ok(())
    }

    #[test]
    fn nic_counter_delta_detects_resets_and_hw_errors() {
        let mut before = PortSample {
            device: "mlx5_0".into(),
            port: 1,
            link_gbps: Some(400.0),
            mtu: Some(4200),
            counter_epoch: 1,
            ..Default::default()
        };
        before.counters.insert("port_rcv_data".into(), 100_000_000_000);
        before.counters.insert("port_xmit_data".into(), 10_000_000_000);
        before.counters.insert("hw_counters/out_of_sequence".into(), 2);

        let mut after = before.clone();
        after.counters.insert("port_rcv_data".into(), 312_450_000_000);
        after.counters.insert("port_xmit_data".into(), 36_581_000_000);
        after.counters.insert("hw_counters/out_of_sequence".into(), 5);

        let deltas = compute_port_deltas(&[before.clone()], &[after], 5.0);
        assert_eq!(deltas.len(), 1);
        assert!(!deltas[0].counter_reset_detected);
        assert_eq!(deltas[0].rx_bytes, Some(212_450_000_000));
        assert_eq!(deltas[0].tx_bytes, Some(26_581_000_000));
        assert!((deltas[0].rx_gb_s.unwrap() - 42.49).abs() < 1e-3);
        assert_eq!(deltas[0].hw_error_deltas.get("hw_counters/out_of_sequence"), Some(&3));

        // Counter wrap/reset marks reset_detected and returns None instead of underflowing.
        let mut wrapped = before.clone();
        wrapped.counters.insert("port_rcv_data".into(), 50);
        let deltas = compute_port_deltas(&[before], &[wrapped], 5.0);
        assert!(deltas[0].counter_reset_detected);
        assert_eq!(deltas[0].rx_bytes, None);
    }

    /// End-to-end 6-rank loopback test exercising real `ExpertProtocolV2Request`
    /// partial-`i8` frames, real `BackboneRequest::parse`, canonical TP6 executor IDs
    /// (`27..=32`), deterministic pattern verification, per-rank GB/s, and gate verdict.
    #[test]
    fn six_rank_ergo_i8_partial_loopback_end_to_end() -> Result<()> {
        let cfg = ClientConfig {
            transport: TransportKind::Tcp,
            intake: IntakeMode::Host,
            layers: 2,
            tokens: 20,
            unit_rows: 8,
            uniform_unit_rows: false,
            waves_in_flight: 3,
            ring_depth: 4,
            warmup_waves: 2,
            repeats: 2,
            format: WireFormat::I8,
            threshold_gb_s: 26.0,
            timeout_secs: 30,
            registered_egress: false,
            verify_pattern: true,
            ..Default::default()
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let report = rt.block_on(run_inproc_tcp_loopback(cfg))?;
        assert_eq!(report.plan.world, 6);
        assert_eq!(report.plan.waves_per_layer, vec![8, 8, 4]);
        assert_eq!(report.plan.total_waves, 6);
        assert_eq!(report.passes.len(), 2);
        for pass in &report.passes {
            assert_eq!(pass.waves_completed, 6);
            assert_eq!(pass.reply_payload_bytes, report.plan.pass_reply_payload_bytes_total);
            assert_eq!(pass.reply_wire_bytes, report.plan.pass_reply_wire_bytes_total);
            assert_eq!(pass.request_wire_bytes, report.plan.pass_request_wire_bytes_total);
            assert_eq!(pass.per_rank.len(), 6);
            let ids: Vec<u64> = pass.per_rank.iter().map(|r| r.executor_id).collect();
            assert_eq!(ids, vec![27, 28, 29, 30, 31, 32]);
            for r in &pass.per_rank {
                assert_eq!(r.reply_payload_bytes, 2 * 20 * 8 * 8576);
                assert!(r.reply_ingest_gb_s > 0.0);
                assert!(r.wave_arrival_p50_ms.is_some());
            }
        }
        assert!(report.summary_wall_seconds_median > 0.0);
        assert!(!report.gate_eligible);
        assert!(report.gate_ineligible_reason.is_some());
        assert_eq!(report.byte_accounting, ByteAccounting::ObservedPayloadLen);
        assert_eq!(
            report.observed_reply_payload_bytes,
            report.plan.pass_reply_payload_bytes_total
        );
        assert_eq!(
            report.observed_reply_wire_bytes,
            report.plan.pass_reply_wire_bytes_total
        );
        assert_eq!(
            report.observed_request_wire_bytes,
            report.plan.pass_request_wire_bytes_total
        );
        Ok(())
    }

    #[test]
    fn session_shape_and_server_validation_match_ergo_contract_and_fail_closed() -> Result<()> {
        ensure_ergo_geometry()?;
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let shape = plan.session_shape()?;
        assert_eq!(shape.row_count, 2752);
        assert_eq!(shape.hidden_dim, 8192);
        assert_eq!(shape.route_count, 2752 * 8);
        assert_eq!(shape.flags, EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES);
        assert_eq!(shape.request_wire_bytes, 23_623_264);
        assert_eq!(shape.response_wire_bytes, 188_809_344);

        let exec = ErgoReplayExecutor::new(
            0,
            6,
            16,
            WireFormat::I8,
            TransportKind::Tcp,
            ServerMode::HostCopy,
            true,
        )?;
        assert_eq!(exec.executor_id, 27);
        let hidden = Bytes::from(vec![0x11u8; 4 * 8448]);
        let good = build_ergo_request(1, 1, 4, WireFormat::I8, hidden.clone())?.encode()?;
        let good_native = BackboneRequest::parse(&good, 16)?;
        assert_eq!(exec.validate_ergo_partial(&good_native)?, 4 * 8 * 8576);

        // Wrong partial wire format (fp8 instead of i8) MUST be rejected fail-closed.
        let wrong = build_ergo_request(2, 1, 4, WireFormat::Fp8, hidden.clone())?.encode()?;
        let wrong_native = BackboneRequest::parse(&wrong, 16)?;
        assert!(exec.validate_ergo_partial(&wrong_native).is_err());

        // [N4] BF16 (expected_region == 0) MUST still validate `plan.wide == PartialWire::Nvfp4`.
        let bf16_exec = ErgoReplayExecutor::new(
            0,
            6,
            16,
            WireFormat::Bf16,
            TransportKind::Tcp,
            ServerMode::HostCopy,
            false,
        )?;
        let bf16_good = build_ergo_request(3, 1, 4, WireFormat::Bf16, hidden.clone())?.encode()?;
        let bf16_good_native = BackboneRequest::parse(&bf16_good, 16)?;
        assert_eq!(bf16_exec.validate_ergo_partial(&bf16_good_native)?, 4 * 8 * 16384);

        let mut bf16_bad_req = build_ergo_request(4, 1, 4, WireFormat::Bf16, hidden)?;
        bf16_bad_req.partial = Some(PartialReplyPlan {
            wide: PartialWire::Fp8,
            regions: vec![0; 4],
        });
        let bf16_bad = bf16_bad_req.encode()?;
        let bf16_bad_native = BackboneRequest::parse(&bf16_bad, 16)?;
        assert!(
            bf16_exec.validate_ergo_partial(&bf16_bad_native).is_err(),
            "BF16 executor must reject mismatched plan.wide even when all rows use region 0"
        );

        // CLI parser verifies required flags, defaults, and diagnostic-only --verify-pattern rule.
        let parsed = parse_client_args(
            &[
                "--peers".into(),
                "10.55.0.1:19891,10.55.0.2:19892".into(),
                "--intake".into(),
                "gpu".into(),
                "--device".into(),
                "1".into(),
                "--uniform-unit-rows".into(),
                "--fail-on-stop".into(),
            ],
            false,
        )?;
        assert_eq!(parsed.peers.len(), 2);
        assert_eq!(parsed.intake, IntakeMode::Gpu);
        assert_eq!(parsed.devices, vec![1]);
        assert!(parsed.uniform_unit_rows);
        assert!(parsed.fail_on_stop);
        assert!(parse_client_args(&["--unknown-flag".into()], false).is_err());
        assert!(
            parse_client_args(&["--verify-pattern".into(), "--fail-on-stop".into()], false)
                .is_err(),
            "--verify-pattern must be rejected with --fail-on-stop"
        );
        Ok(())
    }

    /// [I4 & I5] Pre-built `RequestTemplateTable` produces byte-identical frames to
    /// `build_ergo_request` while preserving all backing allocation pointers across dispatches.
    #[test]
    fn request_template_table_reuses_allocations_and_matches_wire_frames() -> Result<()> {
        let plan = WorkloadPlan::build(6, 2, 20, 8, false, WireFormat::I8, 3, 4)?;
        let hidden_row_bytes =
            ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(ExpertGeometry::ERGO.hidden as usize)?;
        let fallback = Bytes::from(vec![0x5au8; 8 * hidden_row_bytes]);
        let aligned_slot_bytes = plan
            .max_wave_reply_payload_bytes_per_rank
            .next_multiple_of(LANDING_ALIGNMENT);

        let mut table = RequestTemplateTable::build(
            &plan,
            plan.waves_in_flight,
            aligned_slot_bytes,
            IntakeMode::Gpu,
            None,
            &fallback,
        )?;
        let idx_full = table.index_for(1, 8)?;
        let idx_tail = table.index_for(2, 4)?;
        assert!(table.index_for(0, 7).is_err());
        assert!(table.index_for(3, 8).is_err());

        // Capture backing pointers before repeated prepare_mut mutations.
        let (rows_ptr, routes_ptr, regions_ptr, hidden_ptr, slices_ptr) = {
            let t = table.prepare_mut(idx_full, 10, 1);
            assert_eq!(t.landing_slices.len(), 6);
            assert_eq!(t.landing_slices[0].offset, aligned_slot_bytes);
            assert_eq!(t.landing_slices[0].bytes, 8 * plan.token_reply_bytes_per_rank);
            (
                t.request.rows.as_ptr(),
                t.request.routes.as_ptr(),
                t.request.partial.as_ref().unwrap().regions.as_ptr(),
                t.request.hidden_payload.as_ptr(),
                t.landing_slices.as_ptr(),
            )
        };

        for (req_id, layer_id) in [(11u64, 2u32), (42, 63), (999, 7)] {
            let tpl = table.prepare_mut(idx_full, req_id, layer_id);
            assert_eq!(tpl.request.rows.as_ptr(), rows_ptr);
            assert_eq!(tpl.request.routes.as_ptr(), routes_ptr);
            assert_eq!(tpl.request.partial.as_ref().unwrap().regions.as_ptr(), regions_ptr);
            assert_eq!(tpl.request.hidden_payload.as_ptr(), hidden_ptr);
            assert_eq!(tpl.landing_slices.as_ptr(), slices_ptr);

            let fresh = build_ergo_request(
                req_id,
                layer_id,
                8,
                WireFormat::I8,
                fallback.slice(0..8 * hidden_row_bytes),
            )?;
            assert_eq!(tpl.request, fresh);
            assert_eq!(tpl.request.encode()?, fresh.encode()?);
            assert_eq!(tpl.request_wire_bytes, fresh.wire_stats().wire_bytes);
        }

        let tail = table.prepare_mut(idx_tail, 77, 5);
        let tail_fresh = build_ergo_request(
            77,
            5,
            4,
            WireFormat::I8,
            fallback.slice(0..4 * hidden_row_bytes),
        )?;
        assert_eq!(tail.request.encode()?, tail_fresh.encode()?);
        assert_eq!(tail.landing_slices[0].offset, 2 * aligned_slot_bytes);
        assert_eq!(tail.landing_slices[0].bytes, 4 * plan.token_reply_bytes_per_rank);
        Ok(())
    }

    /// [I3 & I8] `summarize_observed_gate` computes gate math strictly from observed pass bytes
    /// (not `plan.pass_*`), `summarize_report` fails closed on plan mismatch, and
    /// `byte_accounting` labels GPU vs host intake honestly.
    #[test]
    fn summarize_gate_uses_observed_bytes_and_fails_closed_on_plan_mismatch() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let make_pass = |repeat: usize,
                         wall: f64,
                         reply_payload: u64,
                         reply_wire: u64,
                         req_wire: u64|
         -> Result<PassReport> {
            let verdict = evaluate_gate(
                reply_payload,
                reply_wire,
                req_wire,
                plan.tokens_per_layer,
                wall,
                26.0,
            )?;
            let per_rank = (0..plan.world)
                .map(|rank| RankMetrics {
                    rank,
                    peer: format!("10.55.0.{}:1989{}", rank + 1, rank + 1),
                    executor_id: 27 + rank as u64,
                    reply_payload_bytes: reply_payload / plan.world as u64,
                    reply_wire_bytes: reply_wire / plan.world as u64,
                    request_wire_bytes: req_wire / plan.world as u64,
                    total_wire_bytes: (reply_wire + req_wire) / plan.world as u64,
                    reply_ingest_gb_s: (reply_wire / plan.world as u64) as f64 / 1e9 / wall,
                    total_wire_gb_s: ((reply_wire + req_wire) / plan.world as u64) as f64 / 1e9 / wall,
                    gpu_landed_waves: 0,
                    landing_device: None,
                    wave_arrival_p50_ms: None,
                    wave_arrival_p95_ms: None,
                })
                .collect();
            Ok(PassReport {
                repeat,
                wall_seconds: wall,
                waves_completed: plan.total_waves,
                reply_payload_bytes: reply_payload,
                reply_wire_bytes: reply_wire,
                request_wire_bytes: req_wire,
                total_wire_bytes: reply_wire + req_wire,
                reply_ingest_gb_s: verdict.reply_ingest_gb_s,
                request_egress_gb_s: verdict.request_egress_gb_s,
                total_wire_gb_s: verdict.total_wire_gb_s,
                implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
                wave_ms_mean: 0.0,
                wave_ms_p50: 0.0,
                wave_ms_p95: 0.0,
                wave_ms_p99: 0.0,
                per_rank,
                per_device: Vec::new(),
                nic_deltas: Vec::new(),
                host_load: HostLoadWindow::from_samples(HostLoad::default(), HostLoad::default()),
                verdict,
            })
        };

        // Halved observed bytes at 5.0s -> ~21.24 GB/s (STOP), proving `summarize_observed_gate`
        // uses actual observed bytes instead of static `plan.pass_*` (which would give ~42.49 GB/s).
        let halved = make_pass(
            1,
            5.0,
            plan.pass_reply_payload_bytes_total / 2,
            plan.pass_reply_wire_bytes_total / 2,
            plan.pass_request_wire_bytes_total / 2,
        )?;
        let (_wall, obs_payload, obs_reply, obs_req, v_halved) =
            summarize_observed_gate(&[halved.clone()], plan.tokens_per_layer, 26.0)?;
        assert_eq!(obs_payload, plan.pass_reply_payload_bytes_total / 2);
        assert_eq!(obs_reply, plan.pass_reply_wire_bytes_total / 2);
        assert_eq!(obs_req, plan.pass_request_wire_bytes_total / 2);
        assert_eq!(v_halved.verdict, VerdictKind::StopReplanWireCodecs);
        assert!(v_halved.reply_ingest_gb_s < 22.0);

        // `summarize_report` MUST reject a pass whose observed bytes diverge from `plan.pass_*`.
        let cfg_gpu = ClientConfig {
            intake: IntakeMode::Gpu,
            ..Default::default()
        };
        assert!(
            summarize_report(TransportKind::Roce, &cfg_gpu, plan.clone(), Vec::new(), vec![halved])
                .is_err()
        );

        // Valid full pass tags GPU intake honestly as `plan_derived_landed_mask`, and
        // fails closed (`gate_eligible=false`) when hardware `nic_deltas` are absent,
        // short, reset, or errored (Review #1833 [I4]).
        let full = make_pass(
            1,
            5.0,
            plan.pass_reply_payload_bytes_total,
            plan.pass_reply_wire_bytes_total,
            plan.pass_request_wire_bytes_total,
        )?;
        let gpu_no_nic =
            summarize_report(TransportKind::Roce, &cfg_gpu, plan.clone(), Vec::new(), vec![full.clone()])?;
        assert_eq!(gpu_no_nic.byte_accounting, ByteAccounting::PlanDerivedLandedMask);
        assert_eq!(
            serde_json::to_value(gpu_no_nic.byte_accounting)?,
            serde_json::json!("plan_derived_landed_mask")
        );
        assert!(
            !gpu_no_nic.gate_eligible,
            "GPU intake without hardware nic_deltas must fail closed with gate_eligible=false"
        );
        assert!(
            gpu_no_nic
                .gate_ineligible_reason
                .as_deref()
                .unwrap_or("")
                .contains("no nic_deltas"),
            "unexpected reason: {:?}",
            gpu_no_nic.gate_ineligible_reason
        );
        assert_eq!(gpu_no_nic.summary_verdict.verdict, VerdictKind::PassProceedPhase1a);

        // Clean hardware NIC corroboration (`rx_bytes >= plan.pass_reply_wire_bytes_total`,
        // `counter_reset_detected == false`, empty `hw_error_deltas`) grants `gate_eligible=true`.
        let make_nic_delta = |device: &str, rx: Option<u64>, reset: bool, errs: BTreeMap<String, u64>| {
            PortCounterDelta {
                device: device.to_owned(),
                port: 1,
                link_gbps: Some(400.0),
                mtu: Some(9000),
                rx_bytes: rx,
                tx_bytes: Some(plan.pass_request_wire_bytes_total + 4096),
                rx_gb_s: rx.map(|b| b as f64 / 1e9 / 5.0),
                tx_gb_s: Some((plan.pass_request_wire_bytes_total + 4096) as f64 / 1e9 / 5.0),
                total_gb_s: rx.map(|b| (b + plan.pass_request_wire_bytes_total + 4096) as f64 / 1e9 / 5.0),
                hw_error_deltas: errs,
                counter_reset_detected: reset,
            }
        };
        let mut full_clean_nic = full.clone();
        full_clean_nic.nic_deltas = vec![make_nic_delta(
            "mlx5_0",
            Some(plan.pass_reply_wire_bytes_total + 3_000_000_000),
            false,
            BTreeMap::new(),
        )];
        let gpu_clean = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan.clone(),
            Vec::new(),
            vec![full_clean_nic.clone()],
        )?;
        assert!(gpu_clean.gate_eligible);
        assert!(gpu_clean.gate_ineligible_reason.is_none());

        // Short `rx_bytes` -> fail closed (`gate_eligible=false`).
        let mut full_short_nic = full.clone();
        full_short_nic.nic_deltas = vec![make_nic_delta(
            "mlx5_0",
            Some(plan.pass_reply_wire_bytes_total - 1),
            false,
            BTreeMap::new(),
        )];
        let gpu_short = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan.clone(),
            Vec::new(),
            vec![full_short_nic.clone()],
        )?;
        assert!(!gpu_short.gate_eligible);
        assert!(gpu_short
            .gate_ineligible_reason
            .as_deref()
            .unwrap_or("")
            .contains("hardware rx_bytes"));

        // Counter reset -> fail closed (`gate_eligible=false`).
        let mut full_reset_nic = full.clone();
        full_reset_nic.nic_deltas = vec![make_nic_delta(
            "mlx5_0",
            Some(plan.pass_reply_wire_bytes_total + 1024),
            true,
            BTreeMap::new(),
        )];
        let gpu_reset = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan.clone(),
            Vec::new(),
            vec![full_reset_nic],
        )?;
        assert!(!gpu_reset.gate_eligible);
        assert!(gpu_reset
            .gate_ineligible_reason
            .as_deref()
            .unwrap_or("")
            .contains("counter_reset_detected"));

        // Non-empty `hw_error_deltas` -> fail closed (`gate_eligible=false`).
        let mut errs = BTreeMap::new();
        errs.insert("hw_counters/out_of_sequence".to_owned(), 2);
        let mut full_err_nic = full.clone();
        full_err_nic.nic_deltas = vec![make_nic_delta(
            "mlx5_0",
            Some(plan.pass_reply_wire_bytes_total + 1024),
            false,
            errs,
        )];
        let gpu_err = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan.clone(),
            Vec::new(),
            vec![full_err_nic],
        )?;
        assert!(!gpu_err.gate_eligible);
        assert!(gpu_err
            .gate_ineligible_reason
            .as_deref()
            .unwrap_or("")
            .contains("hw_error_deltas"));

        // When `gpu_landing_probe` names `mlx5_0`, an unrelated `mlx5_1` with high traffic
        // MUST NOT mask a short `mlx5_0`.
        let probe_mlx5_0 = GpuLandingProbe {
            rdma_device: "mlx5_0".to_owned(),
            cuda_device: 0,
            dma_buf: true,
            gpudirect_rdma: true,
            writes_ordering: 100,
            can_flush_remote_writes: false,
            flush_writes_options: 1,
            same_root_complex: false,
            rdma_root_bus: "pci0000:00".to_owned(),
            gpu_root_bus: "pci0000:10".to_owned(),
            registered: true,
            gpu_gbps: 20.0,
            host_gbps: 50.0,
            status: "ok".to_owned(),
            error: None,
        };
        let mut mixed_nics = full.clone();
        mixed_nics.nic_deltas = vec![
            make_nic_delta("mlx5_0", Some(1024), false, BTreeMap::new()),
            make_nic_delta(
                "mlx5_1",
                Some(plan.pass_reply_wire_bytes_total * 2),
                false,
                BTreeMap::new(),
            ),
        ];
        let gpu_mixed = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan.clone(),
            vec![probe_mlx5_0],
            vec![mixed_nics],
        )?;
        assert!(!gpu_mixed.gate_eligible);

        let cfg_host = ClientConfig {
            intake: IntakeMode::Host,
            ..Default::default()
        };
        let host_report =
            summarize_report(TransportKind::Roce, &cfg_host, plan, Vec::new(), vec![full])?;
        assert_eq!(host_report.byte_accounting, ByteAccounting::ObservedPayloadLen);
        assert_eq!(
            serde_json::to_value(host_report.byte_accounting)?,
            serde_json::json!("observed_payload_len")
        );
        assert!(host_report.gate_eligible);
        Ok(())
    }

    /// Review #1848 [I3]: when `gpu_landing_probe.rdma_device` is set and absent from
    /// `nic_deltas`, GPU intake MUST fail closed (`gate_eligible = false`) instead of
    /// falling back to summing unrelated NICs.
    #[test]
    fn gpu_intake_missing_probe_rdma_device_fails_closed() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let wall_seconds = 5.0;
        let reply_payload = plan.pass_reply_payload_bytes_total;
        let reply_wire = plan.pass_reply_wire_bytes_total;
        let req_wire = plan.pass_request_wire_bytes_total;
        let per_rank: Vec<RankMetrics> = (0..plan.world)
            .map(|rank| RankMetrics {
                rank,
                peer: format!("10.55.0.{}:1989{}", rank + 1, rank + 1),
                executor_id: 27 + rank as u64,
                reply_payload_bytes: reply_payload / plan.world as u64,
                reply_wire_bytes: reply_wire / plan.world as u64,
                request_wire_bytes: req_wire / plan.world as u64,
                total_wire_bytes: (reply_wire + req_wire) / plan.world as u64,
                reply_ingest_gb_s: (reply_wire / plan.world as u64) as f64 / 1e9 / wall_seconds,
                total_wire_gb_s: ((reply_wire + req_wire) / plan.world as u64) as f64
                    / 1e9
                    / wall_seconds,
                gpu_landed_waves: 0,
                landing_device: None,
                wave_arrival_p50_ms: None,
                wave_arrival_p95_ms: None,
            })
            .collect();
        let verdict = evaluate_gate(
            reply_payload,
            reply_wire,
            req_wire,
            plan.tokens_per_layer,
            wall_seconds,
            26.0,
        )?;
        let pass = PassReport {
            repeat: 1,
            wall_seconds,
            waves_completed: plan.total_waves,
            reply_payload_bytes: reply_payload,
            reply_wire_bytes: reply_wire,
            request_wire_bytes: req_wire,
            total_wire_bytes: reply_wire + req_wire,
            reply_ingest_gb_s: verdict.reply_ingest_gb_s,
            request_egress_gb_s: verdict.request_egress_gb_s,
            total_wire_gb_s: verdict.total_wire_gb_s,
            implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
            wave_ms_mean: 1.0,
            wave_ms_p50: 1.0,
            wave_ms_p95: 1.1,
            wave_ms_p99: 1.2,
            per_rank,
            per_device: Vec::new(),
            nic_deltas: vec![PortCounterDelta {
                device: "mlx5_1".to_owned(),
                port: 1,
                link_gbps: Some(400.0),
                mtu: Some(9000),
                rx_bytes: Some(reply_wire * 2),
                tx_bytes: Some(req_wire + 4096),
                rx_gb_s: Some((reply_wire * 2) as f64 / 1e9 / wall_seconds),
                tx_gb_s: Some((req_wire + 4096) as f64 / 1e9 / wall_seconds),
                total_gb_s: Some((reply_wire * 2 + req_wire + 4096) as f64 / 1e9 / wall_seconds),
                hw_error_deltas: BTreeMap::new(),
                counter_reset_detected: false,
            }],
            host_load: HostLoadWindow::from_samples(HostLoad::default(), HostLoad::default()),
            verdict,
        };
        let probe_mlx5_0 = GpuLandingProbe {
            rdma_device: "mlx5_0".to_owned(),
            cuda_device: 0,
            dma_buf: true,
            gpudirect_rdma: true,
            writes_ordering: 100,
            can_flush_remote_writes: false,
            flush_writes_options: 1,
            same_root_complex: false,
            rdma_root_bus: "pci0000:00".to_owned(),
            gpu_root_bus: "pci0000:10".to_owned(),
            registered: true,
            gpu_gbps: 20.0,
            host_gbps: 50.0,
            status: "ok".to_owned(),
            error: None,
        };
        let cfg_gpu = ClientConfig {
            intake: IntakeMode::Gpu,
            ..Default::default()
        };
        let report = summarize_report(
            TransportKind::Roce,
            &cfg_gpu,
            plan,
            vec![probe_mlx5_0],
            vec![pass],
        )?;
        assert!(
            !report.gate_eligible,
            "missing preferred rdma_device must fail closed even when another NIC has high rx_bytes"
        );
        let reason = report
            .gate_ineligible_reason
            .as_deref()
            .unwrap_or("");
        assert!(
            reason.contains("probe device mlx5_0 absent from hardware nic_deltas"),
            "unexpected gate_ineligible_reason: {reason:?}"
        );
        Ok(())
    }

    /// Review #1852 [I1]: when `gpu_landing_probe` is `Some(probe)` with an empty or
    /// whitespace-only `rdma_device`, GPU intake MUST fail closed (`gate_eligible = false`)
    /// instead of falling back to the `None` arm and summing unrelated NICs.
    #[test]
    fn gpu_intake_empty_probe_rdma_device_fails_closed() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let wall_seconds = 5.0;
        let reply_payload = plan.pass_reply_payload_bytes_total;
        let reply_wire = plan.pass_reply_wire_bytes_total;
        let req_wire = plan.pass_request_wire_bytes_total;
        let per_rank: Vec<RankMetrics> = (0..plan.world)
            .map(|rank| RankMetrics {
                rank,
                peer: format!("10.55.0.{}:1989{}", rank + 1, rank + 1),
                executor_id: 27 + rank as u64,
                reply_payload_bytes: reply_payload / plan.world as u64,
                reply_wire_bytes: reply_wire / plan.world as u64,
                request_wire_bytes: req_wire / plan.world as u64,
                total_wire_bytes: (reply_wire + req_wire) / plan.world as u64,
                reply_ingest_gb_s: (reply_wire / plan.world as u64) as f64 / 1e9 / wall_seconds,
                total_wire_gb_s: ((reply_wire + req_wire) / plan.world as u64) as f64
                    / 1e9
                    / wall_seconds,
                gpu_landed_waves: 0,
                landing_device: None,
                wave_arrival_p50_ms: None,
                wave_arrival_p95_ms: None,
            })
            .collect();
        let verdict = evaluate_gate(
            reply_payload,
            reply_wire,
            req_wire,
            plan.tokens_per_layer,
            wall_seconds,
            26.0,
        )?;
        let pass = PassReport {
            repeat: 1,
            wall_seconds,
            waves_completed: plan.total_waves,
            reply_payload_bytes: reply_payload,
            reply_wire_bytes: reply_wire,
            request_wire_bytes: req_wire,
            total_wire_bytes: reply_wire + req_wire,
            reply_ingest_gb_s: verdict.reply_ingest_gb_s,
            request_egress_gb_s: verdict.request_egress_gb_s,
            total_wire_gb_s: verdict.total_wire_gb_s,
            implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
            wave_ms_mean: 1.0,
            wave_ms_p50: 1.0,
            wave_ms_p95: 1.1,
            wave_ms_p99: 1.2,
            per_rank,
            per_device: Vec::new(),
            nic_deltas: vec![PortCounterDelta {
                device: "mlx5_0".to_owned(),
                port: 1,
                link_gbps: Some(400.0),
                mtu: Some(9000),
                rx_bytes: Some(reply_wire * 2),
                tx_bytes: Some(req_wire + 4096),
                rx_gb_s: Some((reply_wire * 2) as f64 / 1e9 / wall_seconds),
                tx_gb_s: Some((req_wire + 4096) as f64 / 1e9 / wall_seconds),
                total_gb_s: Some((reply_wire * 2 + req_wire + 4096) as f64 / 1e9 / wall_seconds),
                hw_error_deltas: BTreeMap::new(),
                counter_reset_detected: false,
            }],
            host_load: HostLoadWindow::from_samples(HostLoad::default(), HostLoad::default()),
            verdict,
        };
        let cfg_gpu = ClientConfig {
            intake: IntakeMode::Gpu,
            ..Default::default()
        };

        for bad_dev in ["", "   \t\n "] {
            let probe = GpuLandingProbe {
                rdma_device: bad_dev.to_owned(),
                cuda_device: 0,
                dma_buf: true,
                gpudirect_rdma: true,
                writes_ordering: 100,
                can_flush_remote_writes: false,
                flush_writes_options: 1,
                same_root_complex: false,
                rdma_root_bus: "pci0000:00".to_owned(),
                gpu_root_bus: "pci0000:10".to_owned(),
                registered: true,
                gpu_gbps: 20.0,
                host_gbps: 50.0,
                status: "ok".to_owned(),
                error: None,
            };
            let report = summarize_report(
                TransportKind::Roce,
                &cfg_gpu,
                plan.clone(),
                vec![probe],
                vec![pass.clone()],
            )?;
            assert!(
                !report.gate_eligible,
                "empty/whitespace probe rdma_device {bad_dev:?} must fail closed"
            );
            let reason = report.gate_ineligible_reason.as_deref().unwrap_or("");
            assert!(
                reason.contains("probe rdma_device is empty"),
                "unexpected gate_ineligible_reason for {bad_dev:?}: {reason:?}"
            );
        }

        // Only with no landing probes may corroboration sum `nic_deltas`.
        let no_probe_report =
            summarize_report(TransportKind::Roce, &cfg_gpu, plan, Vec::new(), vec![pass])?;
        assert!(no_probe_report.gate_eligible);
        Ok(())
    }

    fn args(raw: &[&str]) -> Vec<String> {
        raw.iter().map(|s| (*s).to_owned()).collect()
    }

    const SIX_PEERS: &str = "10.55.0.1:19891,10.55.0.2:19892,10.55.0.3:19893,10.55.0.4:19894,10.55.0.5:19895,10.55.0.6:19896";

    /// #574 dual-GPU probe: `--devices 0,1` puts Spark ranks 0-2 on GPU0 and 3-5 on GPU1.
    #[test]
    fn devices_flag_splits_six_ranks_three_per_gpu() -> Result<()> {
        let cfg = parse_client_args(
            &args(&["--peers", SIX_PEERS, "--intake", "gpu", "--devices", "0,1"]),
            false,
        )?;
        assert_eq!(cfg.devices, vec![0, 1]);
        assert_eq!(cfg.primary_device(), 0);
        assert_eq!(cfg.rank_landing_devices(6)?, vec![0, 0, 0, 1, 1, 1]);

        // Order is the block order: `1,0` lands ranks 0-2 on GPU1.
        assert_eq!(rank_landing_devices(6, &[1, 0])?, vec![1, 1, 1, 0, 0, 0]);
        assert_eq!(rank_landing_devices(6, &[0])?, vec![0; 6]);
        assert_eq!(rank_landing_devices(6, &[0, 1, 2])?, vec![0, 0, 1, 1, 2, 2]);
        assert!(rank_landing_devices(5, &[0, 1]).is_err(), "uneven split must fail closed");
        assert!(rank_landing_devices(4, &[0, 1, 2]).is_err());
        assert!(rank_landing_devices(0, &[0]).is_err());
        assert!(rank_landing_devices(6, &[]).is_err());

        assert_eq!(
            device_groups(&[0, 0, 0, 1, 1, 1]),
            vec![(0, vec![0, 1, 2]), (1, vec![3, 4, 5])]
        );
        assert_eq!(device_groups(&[1, 1, 0, 0]), vec![(1, vec![0, 1]), (0, vec![2, 3])]);

        // `--device N` stays the single-GPU form; gpu intake lands every rank there.
        let single = parse_client_args(&args(&["--peers", SIX_PEERS, "--intake", "gpu", "--device", "1"]), false)?;
        assert_eq!(single.devices, vec![1]);
        assert_eq!(single.rank_landing_devices(6)?, vec![1; 6]);
        let pinned = parse_client_args(&args(&["--peers", SIX_PEERS, "--intake", "pinned-h2d"]), false)?;
        assert_eq!(pinned.rank_landing_devices(6)?, vec![0; 6]);
        let host = parse_client_args(&args(&["--peers", SIX_PEERS]), false)?;
        assert!(host.rank_landing_devices(6)?.is_empty());
        Ok(())
    }

    #[test]
    fn devices_flag_rejects_bad_lists_and_non_gpu_intakes() {
        for bad in ["", "0,", ",1", "0,0", "-1", "0,-1", "a", "0;1", "1.5"] {
            assert!(parse_device_list(bad).is_err(), "--devices `{bad}` must be rejected");
        }
        assert_eq!(parse_device_list(" 0 , 1 ").unwrap(), vec![0, 1]);

        let reject = |raw: &[&str], why: &str| {
            assert!(parse_client_args(&args(raw), false).is_err(), "{why}");
        };
        reject(&["--peers", SIX_PEERS, "--intake", "host", "--devices", "0,1"], "host intake cannot split");
        reject(&["--peers", SIX_PEERS, "--intake", "pinned-h2d", "--devices", "0,1"], "pinned-h2d cannot split");
        reject(
            &["--peers", SIX_PEERS, "--transport", "tcp", "--intake", "gpu", "--devices", "0,1"],
            "tcp cannot split",
        );
        reject(
            &["--peers", "10.55.0.1:19891,10.55.0.2:19892,10.55.0.3:19893", "--intake", "gpu", "--devices", "0,1"],
            "3 ranks do not split over 2 GPUs",
        );
        reject(&["--peers", SIX_PEERS, "--intake", "gpu", "--device", "0", "--devices", "0,1"], "both flags");
        reject(&["--peers", SIX_PEERS, "--intake", "gpu", "--devices", "0,1", "--devices", "0,1"], "flag twice");
        reject(&["--peers", SIX_PEERS, "--intake", "gpu", "--device", "-1"], "negative device");
        reject(&["--intake", "host", "--devices", "0,1"], "no peers still validates the intake");
        // Loopback self-test is TCP + host: no split.
        assert!(parse_client_args(&args(&["--devices", "0,1"]), true).is_err());
    }

    /// Per-GPU totals: each GPU's bytes are its own ranks' bytes and its landing time is the
    /// last of its ranks per wave; total equals the sum over GPUs.
    #[test]
    fn per_device_metrics_split_bytes_and_landing_times() -> Result<()> {
        let rank_devices = [0, 0, 0, 1, 1, 1];
        let rank_bytes = [10_000_000_000u64, 10_000_000_000, 10_000_000_000, 5_000_000_000, 5_000_000_000, 5_000_000_000];
        let landed = vec![vec![30.0, 10.0, 20.0], vec![50.0, 40.0, 60.0]];
        let devices = summarize_devices(&rank_devices, &rank_bytes, &landed, 2.0)?;
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].device, 0);
        assert_eq!(devices[0].ranks, vec![0, 1, 2]);
        assert_eq!(devices[0].reply_wire_bytes, 30_000_000_000);
        assert!((devices[0].reply_ingest_gb_s - 15.0).abs() < 1e-9);
        assert_eq!(devices[0].wave_landed_p50_ms, Some(20.0));
        assert_eq!(devices[1].device, 1);
        assert_eq!(devices[1].ranks, vec![3, 4, 5]);
        assert!((devices[1].reply_ingest_gb_s - 7.5).abs() < 1e-9);
        assert_eq!(devices[1].wave_landed_p95_ms, Some(60.0));
        let total: f64 = devices.iter().map(|d| d.reply_ingest_gb_s).sum();
        assert!((total - 22.5).abs() < 1e-9);

        // pinned-h2d: one device, no landing samples.
        let one = summarize_devices(&[0; 6], &rank_bytes, &[], 2.0)?;
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].ranks, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(one[0].wave_landed_p50_ms, None);

        assert!(summarize_devices(&[0, 1], &rank_bytes, &[], 2.0).is_err(), "rank count mismatch");
        assert!(summarize_devices(&rank_devices, &rank_bytes, &[vec![1.0]], 2.0).is_err(), "sample groups mismatch");
        assert!(summarize_devices(&rank_devices, &rank_bytes, &landed, 0.0).is_err(), "zero wall");
        Ok(())
    }

    /// CPU dry run of the split: per-GPU planned bytes sum to the 6-rank pass total.
    #[test]
    fn dry_run_split_landing_reports_per_gpu_plan_bytes() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let split = dry_run_split_landing(&plan, &[0, 1])?;
        assert_eq!(split["rank_landing_devices"], serde_json::json!([0, 0, 0, 1, 1, 1]));
        let per_device = split["per_device"].as_array().context("per_device array")?;
        assert_eq!(per_device.len(), 2);
        let sum: u64 = per_device
            .iter()
            .map(|d| d["pass_reply_wire_bytes"].as_u64().unwrap())
            .sum();
        assert_eq!(sum, plan.pass_reply_wire_bytes_total);
        assert_eq!(per_device[0]["pass_reply_wire_bytes"].as_u64(), Some(3 * plan.pass_reply_wire_bytes_per_rank));
        assert_eq!(per_device[1]["ranks"], serde_json::json!([3, 4, 5]));
        assert!(dry_run_split_landing(&plan, &[0, 1, 2, 3]).is_err());
        Ok(())
    }

    /// Split-landing reports carry the device split, and every per-GPU probe must name the
    /// same NIC for GPU-intake NIC corroboration (fail closed otherwise).
    #[test]
    fn split_landing_report_lists_devices_and_requires_one_nic() -> Result<()> {
        let plan = WorkloadPlan::build(6, 63, 8192, 2752, false, WireFormat::I8, 3, 4)?;
        let wall = 4.5;
        let reply_wire = plan.pass_reply_wire_bytes_total;
        let req_wire = plan.pass_request_wire_bytes_total;
        let verdict = evaluate_gate(plan.pass_reply_payload_bytes_total, reply_wire, req_wire, plan.tokens_per_layer, wall, 26.0)?;
        let rank_devices = [0, 0, 0, 1, 1, 1];
        let per_rank: Vec<RankMetrics> = (0..plan.world)
            .map(|rank| RankMetrics {
                rank,
                peer: format!("10.55.0.{}:1989{}", rank + 1, rank + 1),
                executor_id: 27 + rank as u64,
                reply_payload_bytes: plan.pass_reply_payload_bytes_per_rank,
                reply_wire_bytes: plan.pass_reply_wire_bytes_per_rank,
                request_wire_bytes: plan.pass_request_wire_bytes_per_rank,
                total_wire_bytes: plan.pass_total_wire_bytes_per_rank,
                reply_ingest_gb_s: plan.pass_reply_wire_bytes_per_rank as f64 / 1e9 / wall,
                total_wire_gb_s: plan.pass_total_wire_bytes_per_rank as f64 / 1e9 / wall,
                gpu_landed_waves: plan.total_waves,
                landing_device: Some(rank_devices[rank]),
                wave_arrival_p50_ms: Some(10.0),
                wave_arrival_p95_ms: Some(12.0),
            })
            .collect();
        let rank_reply_wire = vec![plan.pass_reply_wire_bytes_per_rank; plan.world];
        let pass = PassReport {
            repeat: 1,
            wall_seconds: wall,
            waves_completed: plan.total_waves,
            reply_payload_bytes: plan.pass_reply_payload_bytes_total,
            reply_wire_bytes: reply_wire,
            request_wire_bytes: req_wire,
            total_wire_bytes: reply_wire + req_wire,
            reply_ingest_gb_s: verdict.reply_ingest_gb_s,
            request_egress_gb_s: verdict.request_egress_gb_s,
            total_wire_gb_s: verdict.total_wire_gb_s,
            implied_wire_ceiling_tok_s: verdict.implied_wire_ceiling_tok_s,
            wave_ms_mean: 1.0,
            wave_ms_p50: 1.0,
            wave_ms_p95: 1.1,
            wave_ms_p99: 1.2,
            per_rank,
            per_device: summarize_devices(&rank_devices, &rank_reply_wire, &[], wall)?,
            nic_deltas: vec![PortCounterDelta {
                device: "mlx5_0".to_owned(),
                port: 1,
                link_gbps: Some(400.0),
                mtu: Some(9000),
                rx_bytes: Some(reply_wire + 1_000_000),
                tx_bytes: Some(req_wire + 4096),
                rx_gb_s: Some((reply_wire + 1_000_000) as f64 / 1e9 / wall),
                tx_gb_s: Some((req_wire + 4096) as f64 / 1e9 / wall),
                total_gb_s: Some((reply_wire + req_wire) as f64 / 1e9 / wall),
                hw_error_deltas: BTreeMap::new(),
                counter_reset_detected: false,
            }],
            host_load: HostLoadWindow::from_samples(HostLoad::default(), HostLoad::default()),
            verdict,
        };
        let probe = |cuda_device: i32, rdma: &str, gpu_root: &str| GpuLandingProbe {
            rdma_device: rdma.to_owned(),
            cuda_device,
            dma_buf: true,
            gpudirect_rdma: true,
            writes_ordering: 100,
            can_flush_remote_writes: false,
            flush_writes_options: 1,
            same_root_complex: false,
            rdma_root_bus: "pci0000:00".to_owned(),
            gpu_root_bus: gpu_root.to_owned(),
            registered: true,
            gpu_gbps: 20.0,
            host_gbps: 50.0,
            status: "ok".to_owned(),
            error: None,
        };
        let cfg_split = parse_client_args(
            &args(&["--peers", SIX_PEERS, "--intake", "gpu", "--devices", "0,1"]),
            false,
        )?;
        let report = summarize_report(
            TransportKind::Roce,
            &cfg_split,
            plan.clone(),
            vec![probe(0, "mlx5_0", "pci0000:10"), probe(1, "mlx5_0", "pci0000:e0")],
            vec![pass.clone()],
        )?;
        assert!(report.gate_eligible, "{:?}", report.gate_ineligible_reason);
        assert_eq!(report.cuda_devices, vec![0, 1]);
        assert_eq!(report.rank_landing_devices, vec![0, 0, 0, 1, 1, 1]);
        let json = serde_json::to_value(&report)?;
        assert_eq!(json["cuda_devices"], serde_json::json!([0, 1]));
        assert_eq!(json["gpu_landing_probes"][1]["gpu_root_bus"], "pci0000:e0");
        assert_eq!(json["passes"][0]["per_device"][1]["ranks"], serde_json::json!([3, 4, 5]));
        assert_eq!(json["passes"][0]["per_rank"][4]["landing_device"], 1);

        let disagree = summarize_report(
            TransportKind::Roce,
            &cfg_split,
            plan,
            vec![probe(0, "mlx5_0", "pci0000:10"), probe(1, "mlx5_1", "pci0000:e0")],
            vec![pass],
        )?;
        assert!(!disagree.gate_eligible);
        assert!(disagree
            .gate_ineligible_reason
            .as_deref()
            .unwrap_or("")
            .contains("disagree on rdma_device"));
        Ok(())
    }

    /// Locks Rust `VerdictKind` serialized strings against `scripts/bench/ergo-reply-replay.py`
    /// so Rust and Python verdict strings can never drift.
    #[test]
    fn verdict_serialization_matches_python_runner_constants() -> Result<()> {
        let pass_str = serde_json::to_value(VerdictKind::PassProceedPhase1a)?
            .as_str()
            .context("PassProceedPhase1a must serialize as JSON string")?
            .to_owned();
        let stop_str = serde_json::to_value(VerdictKind::StopReplanWireCodecs)?
            .as_str()
            .context("StopReplanWireCodecs must serialize as JSON string")?
            .to_owned();
        assert_eq!(pass_str, "PASS_PROCEED_PHASE1A");
        assert_eq!(stop_str, "STOP_REPLAN_WIRE_CODECS");

        let py_runner = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../scripts/bench/ergo-reply-replay.py");
        let py_src = std::fs::read_to_string(&py_runner)
            .with_context(|| format!("reading {}", py_runner.display()))?;
        assert!(
            py_src.contains(&format!("VERDICT_PASS = \"{pass_str}\"")),
            "scripts/bench/ergo-reply-replay.py VERDICT_PASS must match Rust serialized `{pass_str}`"
        );
        assert!(
            py_src.contains(&format!("VERDICT_STOP = \"{stop_str}\"")),
            "scripts/bench/ergo-reply-replay.py VERDICT_STOP must match Rust serialized `{stop_str}`"
        );
        Ok(())
    }

    /// [I6 & I9] `server --transport tcp` works out of the box (defaults to `HostCopy` with
    /// allocated `host_slab`), rejects explicit `--transport tcp --server-mode zero-copy`, and
    /// `pattern_fill` reuses its pre-allocated `pattern_slab` with zero per-request reallocation.
    #[test]
    fn tcp_server_defaults_and_preallocated_pattern_slab_work_out_of_the_box() -> Result<()> {
        ensure_ergo_geometry()?;
        // Default `server --transport tcp` resolves to HostCopy cleanly.
        let tcp_cfg = parse_server_args(&[
            "--rank".into(),
            "0".into(),
            "--world".into(),
            "2".into(),
            "--bind".into(),
            "127.0.0.1:0".into(),
            "--transport".into(),
            "tcp".into(),
            "--max-rows".into(),
            "8".into(),
        ])?;
        assert_eq!(tcp_cfg.transport, TransportKind::Tcp);
        assert_eq!(tcp_cfg.server_mode, ServerMode::HostCopy);

        // Explicit `--transport tcp --server-mode zero-copy` fails closed at startup.
        assert!(parse_server_args(&[
            "--rank".into(),
            "0".into(),
            "--bind".into(),
            "127.0.0.1:0".into(),
            "--transport".into(),
            "tcp".into(),
            "--server-mode".into(),
            "zero-copy".into(),
        ])
        .is_err());

        // Even if constructed directly in Rust with (Tcp, ZeroCopy, false), host_slab is allocated.
        let direct_tcp_exec = ErgoReplayExecutor::new(
            0,
            2,
            8,
            WireFormat::I8,
            TransportKind::Tcp,
            ServerMode::ZeroCopy,
            false,
        )?;
        assert_eq!(direct_tcp_exec.host_slab.len(), 8 * 8 * 8576);

        // End-to-end TCP roundtrip using the default `parse_server_args` config (no --server-mode).
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(async {
            let mut peers = Vec::new();
            let mut handles = Vec::new();
            for rank in 0..2 {
                let scfg = parse_server_args(&[
                    "--rank".into(),
                    rank.to_string(),
                    "--world".into(),
                    "2".into(),
                    "--bind".into(),
                    "127.0.0.1:0".into(),
                    "--transport".into(),
                    "tcp".into(),
                    "--max-rows".into(),
                    "8".into(),
                ])?;
                let listener = tokio::net::TcpListener::bind(&scfg.bind).await?;
                peers.push(listener.local_addr()?);
                let exec: Arc<dyn ProtocolV2ExpertExecutor> = Arc::new(ErgoReplayExecutor::new(
                    scfg.rank,
                    scfg.world,
                    scfg.max_rows,
                    scfg.format,
                    scfg.transport,
                    scfg.server_mode,
                    scfg.verify_pattern,
                )?);
                handles.push(tokio::spawn(async move {
                    let _ = serve_protocol_v2_tcp_listener_with_executor(listener, exec).await;
                }));
            }
            let ccfg = ClientConfig {
                peers,
                transport: TransportKind::Tcp,
                intake: IntakeMode::Host,
                layers: 1,
                tokens: 8,
                unit_rows: 8,
                warmup_waves: 0,
                repeats: 1,
                format: WireFormat::I8,
                registered_egress: false,
                verify_pattern: false,
                ..Default::default()
            };
            let plan = WorkloadPlan::build(2, 1, 8, 8, false, WireFormat::I8, 1, 1)?;
            let rep = run_tcp_client(&ccfg, &plan).await?;
            for h in handles {
                h.abort();
            }
            assert!(rep.gate_eligible);
            assert_eq!(rep.observed_reply_payload_bytes, plan.pass_reply_payload_bytes_total);
            Ok::<(), anyhow::Error>(())
        })?;

        // [I6 & Review #1833 I1] Pre-allocated pattern_pool keeps exact buffer address across
        // sequential requests AND does NOT hold any mutex across `native.response` or `emit`.
        let pat_exec = ErgoReplayExecutor::new(
            0,
            6,
            8,
            WireFormat::I8,
            TransportKind::Tcp,
            ServerMode::HostCopy,
            true,
        )?;
        let initial_ptr = {
            let pool = pat_exec.pattern_pool.slabs.lock().unwrap();
            assert_eq!(pool.len(), 1);
            assert_eq!(pool[0].len(), 8 * 8 * 8576);
            pool[0].as_ptr()
        };
        let hidden = Bytes::from(vec![0x22u8; 4 * 8448]);
        for (req_id, layer_id) in [(1u64, 1u32), (2, 3), (3, 7)] {
            let encoded = build_ergo_request(req_id, layer_id, 4, WireFormat::I8, hidden.clone())?
                .encode()?;
            let view = cuteafd_transport::ExpertProtocolV2RequestView::parse(&encoded)?;
            let expected_marker = deterministic_pattern_byte(pat_exec.executor_id, req_id, layer_id);
            let mut observed_ptr = std::ptr::null();
            pat_exec.execute_streaming_with_identity(&view, &mut |resp| {
                // Mutex MUST be free while `emit` runs (try_lock succeeds immediately).
                assert!(
                    pat_exec.pattern_pool.slabs.try_lock().is_ok(),
                    "pattern_pool mutex must not be held during emit callback"
                );
                let bytes = resp.partial_output_payload;
                observed_ptr = bytes.as_ptr();
                assert_eq!(bytes.len(), 4 * 8 * 8576);
                assert_eq!(bytes[0], expected_marker);
                assert_eq!(bytes[bytes.len() - 1], expected_marker);
                Ok(())
            })?;
            assert_eq!(
                observed_ptr, initial_ptr,
                "pattern_fill must reuse the pre-allocated slab without heap allocation on sequential calls"
            );
        }

        // Re-entrant / overlapping execution inside `emit` MUST NOT deadlock or overwrite the
        // outer request's emitted slice.
        let outer_encoded =
            build_ergo_request(10, 1, 4, WireFormat::I8, hidden.clone())?.encode()?;
        let inner_encoded = build_ergo_request(11, 2, 4, WireFormat::I8, hidden)?.encode()?;
        let outer_view = cuteafd_transport::ExpertProtocolV2RequestView::parse(&outer_encoded)?;
        let inner_view = cuteafd_transport::ExpertProtocolV2RequestView::parse(&inner_encoded)?;
        let outer_marker = deterministic_pattern_byte(pat_exec.executor_id, 10, 1);
        let inner_marker = deterministic_pattern_byte(pat_exec.executor_id, 11, 2);
        assert_ne!(outer_marker, inner_marker);
        let mut inner_ran = false;
        pat_exec.execute_streaming_with_identity(&outer_view, &mut |outer_resp| {
            let outer_bytes = outer_resp.partial_output_payload;
            assert_eq!(outer_bytes[0], outer_marker);
            pat_exec.execute_streaming_with_identity(&inner_view, &mut |inner_resp| {
                let inner_bytes = inner_resp.partial_output_payload;
                assert_ne!(inner_bytes.as_ptr(), outer_bytes.as_ptr());
                assert_eq!(inner_bytes[0], inner_marker);
                assert_eq!(inner_bytes[inner_bytes.len() - 1], inner_marker);
                inner_ran = true;
                Ok(())
            })?;
            // Outer slice MUST remain untouched after concurrent inner request completes.
            assert_eq!(outer_bytes[0], outer_marker);
            assert_eq!(outer_bytes[outer_bytes.len() - 1], outer_marker);
            Ok(())
        })?;
        assert!(inner_ran);
        Ok(())
    }
}
