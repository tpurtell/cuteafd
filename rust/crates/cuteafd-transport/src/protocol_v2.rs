use anyhow::{Context, Result, bail};
use bytes::Bytes;
use cuteafd_ffi::CuteafdDeviceBuffer;
use sha2::{Digest, Sha256};

/// Maximum FP8 K32 ingress and compact BF16 partial frames for a configured lane.
/// Shared by worker admission and the coordinator's first-connect negotiation.
pub fn compact_expert_wire_bytes(
    geometry: cuteafd_core::ExpertGeometry,
    capacity: u32,
    bf16: bool,
) -> Result<(usize, usize)> {
    geometry
        .compact_wire_bytes(capacity, bf16)
        .context("expert wire size overflow")
}

const MAGIC: &[u8; 8] = b"CUTEAFD3";
// v5 aligns request payloads to 16 bytes; old peers must rebuild.
const VERSION: u16 = 5;
const REQUEST_KIND: u16 = 1;
const RESPONSE_KIND: u16 = 2;
pub const EXPERT_PROTOCOL_V2_FRAME_PROTOCOL: &str = "ExpertProtocolV2";
pub const EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN: usize = 96;
pub const EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN: usize = 96;
pub const EXPERT_PROTOCOL_V2_REQUEST_DEBUG_HEADER_LEN: usize = 128;
pub const EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN: usize = 128;
pub const EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN: usize = 40;
pub const EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN: usize = 12;
pub const EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM: u32 = 1 << 0;
pub const EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP: u32 = 1 << 1;
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_INDICES: u32 = 1 << 2;
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS: u32 = 1 << 3;
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED: u32 = 1 << 4;
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3: u32 = 1 << 5;
pub const EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN: u32 = 1 << 6;
pub const EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA: u32 = 1 << 7;
pub const EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL: u32 = 1 << 8;
pub const EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION: u32 = 1 << 9;
// Native V4.1 compact BF16 rank partials; echoed in responses.
pub const EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16: u32 = 1 << 16;
// Final empty Error: output_dim carries the worker's admitted row capacity.
// Header-only metadata is also readable when the response lands on the GPU.
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_CAPACITY_ERROR: u32 = 1 << 17;
// The worker's prefill-unit pace (#762): busy and idle microseconds of the
// unit on its prefill owner, two LE u32 at bytes 88..96. Never combined with
// the debug checksum, which occupies those bytes.
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE: u32 = 1 << 19;
// Bit 18 is reserved (free for future use) and rejected by `validate_flags`.
pub const EXPERT_PROTOCOL_V2_FLAG_SPARK_ROW_SHARDED_REDUCTION: u32 = 1 << 11;
/// Per-expert partial replies (models whose experts carry a per-expert output
/// norm): the worker returns each routed (row, slot)'s unweighted partial in the
/// region each row's descriptor names (BF16, or the request's wide format), and
/// the coordinator combines them. A per-request capability; echoed in responses.
pub const EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES: u32 = 1 << 20;
/// Combined native replies: the same E4M3/UE8M0 K32 layout as partial FP8 replies.
pub const EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32: u32 = 1 << 21;
/// Referenced partial replies (`cuteafd_core::reply_ref`): every compressed record carries
/// its rank's gain against a reference direction (`PartialWire::reference_record_bytes`).
/// Valid only with `EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES`; echoed in responses.
pub const EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE: u32 = 1 << 22;
/// Masked per-row routes (#1520): each row descriptor's reserved trailing u32 at
/// byte `+36` carries a low-`K` cold-route bitmask (`1` = Spark executes route slot
/// `k`, `0` = resident on RTX, Spark skips). Echoed in responses.
pub const EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES: u32 = 1 << 23;
const EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_SHIFT: u32 = 12;
const EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_MASK: u32 =
    0x0f << EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_SHIFT;
pub const EXPERT_PROTOCOL_V2_MAX_SPARK_COLLECTIVE_PARTS: usize = 15;
const CHECKSUM_LEN: usize = 32;
const REQUEST_CHECKSUM_OFFSET: usize = 92;
const RESPONSE_EXECUTOR_ID_OFFSET: usize = 80;
const RESPONSE_CHECKSUM_OFFSET: usize = 88;
const RESPONSE_PACE_OFFSET: usize = 88;

mod batch;
mod request;
mod response;
mod stream;
mod view;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertV2Dtype {
    Bf16 = 1,
    F16 = 2,
    Fp8Debug = 3,
    Nvfp4E2m1Fp8E4m3 = 4,
    /// E4M3 values followed by one little-endian FP32 dequantization scale per row.
    Fp8E4m3RowScaled = 5,
    /// Unrounded native expert partial sums.
    F32 = 6,
    /// Each row stores E4M3 payload bytes, then one UE8M0 scale byte per
    /// contiguous 32 values. Distinct from FP32 row-scaled E4M3.
    /// Native V4.1 producers quantize BF16-rounded values with an amax floor
    /// of 1e-4; consumers must preserve the supplied payload and scales.
    Fp8E4m3Ue8m0K32 = 7,
    /// Pre-quantized NVFP4 W4A4 expert input: per row the packed E2M1 values
    /// (`H/2`), E4M3 scales per 16 values (`H/16`), the F32 row amax (zero for
    /// a calibrated static scale) and 12 zero bytes
    /// ([`cuteafd_core::nvfp4_wire_row_bytes`]). Bit-identical to the rows the
    /// Spark's W4A4 program would quantize from BF16; consumers never requantize.
    Nvfp4E2m1E4m3K16Amax = 8,
}

impl ExpertV2Dtype {
    pub fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::Fp8Debug
            | Self::Nvfp4E2m1Fp8E4m3
            | Self::Fp8E4m3RowScaled
            | Self::Fp8E4m3Ue8m0K32
            | Self::Nvfp4E2m1E4m3K16Amax => 1,
        }
    }

    pub fn row_bytes(self, elements: usize) -> Result<usize> {
        match self {
            Self::F32 => elements
                .checked_mul(4)
                .context("FP32 row byte count overflow"),
            Self::Bf16 | Self::F16 => elements
                .checked_mul(2)
                .context("16-bit row byte count overflow"),
            Self::Fp8Debug => Ok(elements),
            Self::Fp8E4m3Ue8m0K32 => {
                if elements == 0 || elements % 32 != 0 {
                    bail!("E4M3/UE8M0 K32 row width must be a nonzero multiple of 32");
                }
                elements
                    .checked_add(elements / 32)
                    .context("E4M3/UE8M0 K32 row byte count overflow")
            }
            Self::Nvfp4E2m1Fp8E4m3 => {
                if elements == 0 || elements % 16 != 0 {
                    bail!(
                        "NVFP4 E2M1 + FP8 E4M3 row width must be a nonzero multiple of 16, got {elements}"
                    );
                }
                elements
                    .checked_div(2)
                    .and_then(|packed| packed.checked_add(elements / 16))
                    .context("NVFP4 E2M1 + FP8 E4M3 row byte count overflow")
            }
            Self::Fp8E4m3RowScaled => elements
                .checked_add(std::mem::size_of::<f32>())
                .context("row-scaled FP8 E4M3 row byte count overflow"),
            Self::Nvfp4E2m1E4m3K16Amax => {
                if elements == 0 || elements % 32 != 0 {
                    bail!("pre-quantized NVFP4 row width must be a nonzero multiple of 32, got {elements}");
                }
                Ok(cuteafd_core::nvfp4_wire_row_bytes(elements))
            }
        }
    }

    fn from_u16(value: u16) -> Result<Self> {
        match value {
            1 => Ok(Self::Bf16),
            2 => Ok(Self::F16),
            3 => Ok(Self::Fp8Debug),
            4 => Ok(Self::Nvfp4E2m1Fp8E4m3),
            5 => Ok(Self::Fp8E4m3RowScaled),
            6 => Ok(Self::F32),
            7 => Ok(Self::Fp8E4m3Ue8m0K32),
            8 => Ok(Self::Nvfp4E2m1E4m3K16Amax),
            other => bail!("unknown ExpertProtocolV2 dtype {other}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertV2SourceKind {
    Decode = 1,
    Prefill = 2,
    MtpVerify = 3,
    Benchmark = 4,
}

impl ExpertV2SourceKind {
    fn from_u16(value: u16) -> Result<Self> {
        match value {
            1 => Ok(Self::Decode),
            2 => Ok(Self::Prefill),
            3 => Ok(Self::MtpVerify),
            4 => Ok(Self::Benchmark),
            other => bail!("unknown ExpertProtocolV2 source kind {other}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProtocolV2Status {
    Ok = 0,
    Error = 1,
}

impl ExpertProtocolV2Status {
    fn from_u16(value: u16) -> Result<Self> {
        match value {
            0 => Ok(Self::Ok),
            1 => Ok(Self::Error),
            other => bail!("unknown ExpertProtocolV2 response status {other}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertProtocolV2WireStats {
    pub logical_payload_bytes: usize,
    pub wire_bytes: usize,
}

#[derive(Debug, Default)]
pub struct ExpertProtocolV2FrameBuffer {
    bytes: Vec<u8>,
    response_row_capacity: Option<u32>,
}

impl ExpertProtocolV2FrameBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            response_row_capacity: None,
        }
    }

    pub(crate) fn for_endpoint_response(endpoint: cuteafd_core::SparkEndpoint) -> Result<Self> {
        let capacity = endpoint.response_prefix_bytes().context("invalid response prefix capacity")?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(capacity)?;
        anyhow::ensure!(bytes.capacity() == capacity, "response prefix allocation exceeds admission");
        Ok(Self { bytes, response_row_capacity: Some(endpoint.capacity) })
    }

    fn check_response_rows(&self, rows: u32) -> Result<()> {
        if let Some(capacity) = self.response_row_capacity {
            anyhow::ensure!(rows <= capacity, "response rows {rows} exceed admitted prefix capacity {capacity}");
        }
        Ok(())
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    pub fn encode_request(&mut self, request: &ExpertProtocolV2Request) -> Result<&[u8]> {
        request.encode_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    /// The frame up to the payload, for a caller that appends the host payload.
    pub(crate) fn encode_request_prefix(
        &mut self,
        request: &ExpertProtocolV2Request,
    ) -> Result<&[u8]> {
        request.host_payload()?;
        request.encode_prefix_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    /// The frame up to the payload, for a gathered send that takes the
    /// payload from wherever the request keeps it.
    pub(crate) fn encode_gathered_request_prefix(
        &mut self,
        request: &ExpertProtocolV2Request,
    ) -> Result<&[u8]> {
        request.encode_prefix_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    pub fn encode_response(&mut self, response: &ExpertProtocolV2Response) -> Result<&[u8]> {
        response.encode_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    pub(crate) fn encode_response_prefix(
        &mut self,
        response: &ExpertProtocolV2Response,
    ) -> Result<&[u8]> {
        self.check_response_rows(response.header.row_count)?;
        response.encode_prefix_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    pub(crate) fn encode_borrowed_response_prefix(
        &mut self,
        response: &ExpertProtocolV2ResponseRef<'_>,
    ) -> Result<&[u8]> {
        self.check_response_rows(response.header.row_count)?;
        response.encode_prefix_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    pub(crate) fn encode_device_response_prefix(
        &mut self,
        response: &ExpertProtocolV2DeviceResponseRef<'_>,
    ) -> Result<&[u8]> {
        self.check_response_rows(response.header.row_count)?;
        response.encode_prefix_into(&mut self.bytes)?;
        Ok(self.as_slice())
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut Vec<u8> {
        &mut self.bytes
    }
}

pub fn expert_protocol_v2_compact_id(value: &str) -> u64 {
    let digest = Sha256::digest(value.as_bytes());
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertProtocolV2RequestHeader {
    pub request_id: u64,
    pub placement_version: u64,
    pub layer_id: u32,
    pub row_count: u32,
    pub hidden_dim: u32,
    pub hidden_dtype: ExpertV2Dtype,
    pub hidden_row_stride_bytes: u32,
    pub route_count: u32,
    pub row_descriptor_bytes: u32,
    pub route_bytes: u32,
    pub hidden_payload_bytes: u64,
    pub flags: u32,
}

/// Layer-free geometry for opening persistent expert sessions. No rows are dispatched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkSessionShape {
    pub row_count: u32,
    pub hidden_dim: u32,
    pub hidden_dtype: ExpertV2Dtype,
    pub route_count: u32,
    pub hidden_row_stride_bytes: u32,
    pub hidden_payload_bytes: u64,
    pub flags: u32,
    pub request_wire_bytes: usize,
    pub response_wire_bytes: usize,
}

impl SparkSessionShape {
    pub fn new(rows: u32, hidden: u32, topk: u32, dtype: ExpertV2Dtype) -> Result<Self> {
        Self::with_reply_stride(rows, hidden, topk, dtype, hidden as usize * 2)
    }

    pub fn for_geometry(rows: u32, geometry: cuteafd_core::ExpertGeometry, dtype: ExpertV2Dtype) -> Result<Self> {
        anyhow::ensure!(!geometry.fp32_combined_reply() || ((1..=4096).contains(&rows) && dtype == ExpertV2Dtype::Bf16), "invalid ERNIE Spark endpoint shape");
        Self::with_reply_stride(rows, geometry.hidden, geometry.topk, dtype,
            geometry.reply_row_bytes().context("Spark reply row overflow")?)
    }

    fn with_reply_stride(rows: u32, hidden: u32, topk: u32, dtype: ExpertV2Dtype, reply: usize) -> Result<Self> {
        anyhow::ensure!(rows > 0 && hidden > 0 && topk > 0, "invalid Spark session geometry");
        let stride = dtype.row_bytes(hidden as usize)?;
        let routes = rows.checked_mul(topk).context("Spark session route overflow")?;
        let payload = (rows as usize).checked_mul(stride).context("Spark session payload overflow")?;
        let request = cuteafd_core::expert_geometry::expert_request_payload_offset(
            EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN, rows as usize * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
            routes as usize * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN).context("Spark session prefix overflow")?;
        let response = (rows as usize).checked_mul(stride.max(reply) + 4)
            .and_then(|n| n.checked_add(EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN))
            .context("Spark session response overflow")?;
        Ok(Self { row_count: rows, hidden_dim: hidden, hidden_dtype: dtype, route_count: routes,
            hidden_row_stride_bytes: u32::try_from(stride)?, hidden_payload_bytes: payload as u64,
            flags: 0, request_wire_bytes: request.checked_add(payload).context("Spark session wire overflow")?,
            response_wire_bytes: response })
    }

    pub fn from_request(request: &ExpertProtocolV2Request) -> Result<Self> {
        let h = &request.header;
        Ok(Self { row_count: h.row_count, hidden_dim: h.hidden_dim, hidden_dtype: h.hidden_dtype,
            route_count: h.route_count, hidden_row_stride_bytes: h.hidden_row_stride_bytes,
            hidden_payload_bytes: h.hidden_payload_bytes, flags: h.flags,
            request_wire_bytes: request.wire_stats().wire_bytes,
            response_wire_bytes: crate::verbs::verbs_host_expected_response_wire_bytes(request)? })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertProtocolV2RowDescriptor {
    pub row_id: u64,
    pub source_kind: ExpertV2SourceKind,
    pub source_request_id: u64,
    pub token_position: u64,
    pub route_offset: u32,
    pub route_count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertProtocolV2RouteEntry {
    pub row_index: u32,
    pub expert_id: u32,
    pub gate_weight: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertProtocolV2ResponseHeader {
    pub request_id: u64,
    pub placement_version: u64,
    pub layer_id: u32,
    pub row_count: u32,
    pub output_dim: u32,
    pub output_dtype: ExpertV2Dtype,
    pub output_row_stride_bytes: u32,
    pub output_payload_bytes: u64,
    pub status: ExpertProtocolV2Status,
    pub flags: u32,
    pub executor_id: u64,
    /// The worker's measured (busy µs, idle µs) for this unit on its prefill
    /// owner; present exactly when `EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE` is set.
    pub pace: Option<(u32, u32)>,
}

/// A request payload that stays in device memory: `bytes` at `offset` inside
/// the device region at `plane` (`plane_bytes` long). A registered RDMA
/// session registers the whole region once and its NIC reads each wave's
/// payload from `plane + offset`, so no host copy of it exists and multi-slot
/// contiguous planes reuse a single registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevicePayload {
    plane: u64,
    plane_bytes: usize,
    offset: usize,
    bytes: usize,
}

impl DevicePayload {
    /// The first `bytes` of the `plane_bytes`-long device plane at `plane`.
    ///
    /// # Safety
    /// As [`Self::at`] with `offset = 0`.
    pub unsafe fn new(plane: u64, plane_bytes: usize, bytes: usize) -> Self {
        // SAFETY: forwarded from caller.
        unsafe { Self::at(plane, plane_bytes, 0, bytes) }
    }

    /// `bytes` at byte `offset` inside the `plane_bytes`-long device region at `plane`.
    ///
    /// # Safety
    /// - `plane` is live device memory of `plane_bytes` bytes and stays
    ///   allocated until every session that registered it releases its MR;
    /// - whatever wrote `[plane + offset, plane + offset + bytes)` has
    ///   completed on the device;
    /// - nothing rewrites `[plane + offset, plane + offset + bytes)` until
    ///   all ranks reply or the transport stops all of their queue pairs on
    ///   failure or cancellation. Stopping a queue pair permits reuse but
    ///   does not release the registration.
    pub unsafe fn at(plane: u64, plane_bytes: usize, offset: usize, bytes: usize) -> Self {
        Self { plane, plane_bytes, offset, bytes }
    }
    pub fn plane(&self) -> u64 { self.plane }
    pub fn plane_bytes(&self) -> usize { self.plane_bytes }
    pub fn offset(&self) -> usize { self.offset }
    pub fn bytes(&self) -> usize { self.bytes }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertProtocolV2Request {
    pub header: ExpertProtocolV2RequestHeader,
    pub rows: Vec<ExpertProtocolV2RowDescriptor>,
    pub routes: Vec<ExpertProtocolV2RouteEntry>,
    /// The payload's host bytes; empty when `device_payload` holds it.
    pub hidden_payload: Bytes,
    /// Set by [`Self::with_device_payload`]: the payload is in device memory
    /// and only a registered RDMA session can send the request.
    device_payload: Option<DevicePayload>,
    /// Per-expert partial replies: set exactly when the flag is.
    pub partial: Option<PartialReplyPlan>,
    /// Per-row cold-route bitmasks (`len == rows.len()`): set exactly when
    /// `EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES` is set. Low `route_count` bits
    /// select routes executed by Sparks (`1` = cold/Spark, `0` = hot/RTX);
    /// upper bits `route_count..32` must be zero.
    pub route_masks: Option<Vec<u32>>,
}

/// The wide partial format (rows outside the BF16 region).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialWire {
    /// E2M1 values with an E4M3 scale per 16 (record `E/2 + E/16` bytes).
    Nvfp4 = 1,
    /// E4M3 values with a UE8M0 scale per 32 (record `E + E/32` bytes).
    Fp8 = 2,
    /// Row-scaled NVFP4 (`cuteafd_core::nvfp4_row`): the NVFP4 record plus a 16-byte
    /// row scale (record `E/2 + E/16 + 16` bytes), for partials normalized after the reply.
    Nvfp4Row = 3,
    /// K1 v1 per-64 `i8` groups (`cuteafd_core::i8_row`; record `E + E/32 + E/64` bytes).
    I8 = 4,
    /// Row-scaled signed 6-bit codes with an E5M3 scale per 32 (`cuteafd_core::i6_row`;
    /// record `E * 6/8 + E/32 + 16` bytes with or without a reference).
    I6 = 5,
}

impl PartialWire {
    pub fn from_u16(value: u16) -> Result<Self> {
        match value { 1 => Ok(Self::Nvfp4), 2 => Ok(Self::Fp8), 3 => Ok(Self::Nvfp4Row), 4 => Ok(Self::I8), 5 => Ok(Self::I6),
            other => bail!("ExpertProtocolV2 partial wide format {other} is not nvfp4 (1), fp8 (2), row-scaled nvfp4 (3), i8 (4) or i6 (5)") }
    }
    pub fn other(self) -> Self {
        match self { Self::Nvfp4 | Self::Nvfp4Row | Self::I8 | Self::I6 => Self::Fp8, Self::Fp8 => Self::Nvfp4 }
    }
    pub fn record_bytes(self, width: usize) -> usize {
        match self { Self::Nvfp4 => width / 2 + width / 16, Self::Fp8 => width + width / 32,
            Self::Nvfp4Row => width / 2 + width / 16 + cuteafd_core::nvfp4_row::ROW_SCALE_BYTES,
            Self::I8 => width + width / 32 + width / 64,
            Self::I6 => width * 6 / 8 + width / 32 + cuteafd_core::i6_row::TRAILER_BYTES }
    }
    /// The record a reference-capable format writes (`cuteafd_core::reply_ref`); plain
    /// NVFP4 never carries a reference.
    pub fn reference_format(self) -> Option<cuteafd_core::reply_ref::ReferenceFormat> {
        use cuteafd_core::reply_ref::ReferenceFormat;
        match self { Self::Nvfp4 => None, Self::Fp8 => Some(ReferenceFormat::Fp8),
            Self::Nvfp4Row => Some(ReferenceFormat::Nvfp4Row), Self::I8 => Some(ReferenceFormat::I8),
            Self::I6 => Some(ReferenceFormat::I6) }
    }
    /// Record bytes under `EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE`: FP8 and `i8` append a
    /// 16-byte gain trailer; row-scaled NVFP4 and `i6` keep the gain in their own trailer.
    pub fn reference_record_bytes(self, width: usize) -> Result<usize> {
        self.checked_record_bytes(width, true)
    }

    /// Bytes of one record at `width`, with or without the reference, from the codec's own
    /// geometry (`cuteafd_core`): row-scaled NVFP4, `i8` and `i6` take positive multiples of
    /// 1024, plain NVFP4 and FP8 multiples of 32, and a referenced record also needs a
    /// format that carries a reference (`reply_ref::ReferenceFormat::record_bytes`).
    pub fn checked_record_bytes(self, width: usize, reference: bool) -> Result<usize> {
        use cuteafd_core::{i6_row, i8_row, nvfp4_row};
        let bytes = if reference {
            self.reference_format()
                .with_context(|| format!("ExpertProtocolV2 {self:?} partial records never carry a reference"))?
                .record_bytes(width, true)
        } else {
            match self {
                Self::Nvfp4 | Self::Fp8 => (width > 0 && width % 32 == 0).then(|| self.record_bytes(width)),
                Self::Nvfp4Row => nvfp4_row::record_bytes(width),
                Self::I8 => i8_row::record_bytes(width),
                Self::I6 => i6_row::record_bytes(width),
            }
        };
        bytes.with_context(|| format!("ExpertProtocolV2 {self:?} partial records are not written at width {width}"))
    }
}

/// Record bytes of the three partial regions (BF16, wide, `wide.other()`) at `width`: the one
/// capability and geometry check of a partial reply, shared by `ExpertProtocolV2Request::validate`,
/// the zero-copy `ExpertProtocolV2RequestView` and `PartialReplyPlan::layout_with`. Only a used
/// compressed region is checked (an unused one sizes 0), so an all-BF16 plan accepts any wide
/// format and the reference flag; BF16 records never carry a reference.
pub fn partial_region_records(wide: PartialWire, used: [bool; 3], width: usize, reference: bool) -> Result<[usize; 3]> {
    let compressed = |wire: PartialWire, used: bool| if used { wire.checked_record_bytes(width, reference) } else { Ok(0) };
    Ok([width.checked_mul(2).context("partial BF16 record overflow")?,
        compressed(wide, used[1])?, compressed(wide.other(), used[2])?])
}

/// Region of every request row (0: BF16, 1: wide, 2: the other compressed format), computed by the coordinator
/// and carried in each row descriptor; the worker never derives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialReplyPlan {
    pub wide: PartialWire,
    pub regions: Vec<u8>,
}

/// The response payload extent a header implies: `rows x stride` for ordinary
/// responses; for partial replies the stride is 0 and the payload is the
/// requester's region layout (`PartialReplyPlan::payload`), which only the
/// requester can size exactly, so it is checked there.
pub(crate) fn response_payload_bytes(header: &ExpertProtocolV2ResponseHeader) -> Result<Option<usize>> {
    if header.flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES != 0 {
        if header.output_row_stride_bytes != 0 {
            bail!("ExpertProtocolV2 partial reply must have row stride 0");
        }
        if header.flags & (EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_INDICES | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS) != 0 {
            bail!("ExpertProtocolV2 partial reply is never row-indexed or chunked");
        }
        return Ok(None);
    }
    if header.output_dim == 0 {
        bail!("ExpertProtocolV2 response output_dim must be non-zero");
    }
    let logical_row_bytes = header.output_dtype.row_bytes(header.output_dim as usize)
        .context("ExpertProtocolV2 response output row byte count")?;
    let stride = header.output_row_stride_bytes as usize;
    if stride < logical_row_bytes {
        bail!("ExpertProtocolV2 response output row stride bytes {stride} smaller than logical row bytes {logical_row_bytes}");
    }
    Ok(Some((header.row_count as usize).checked_mul(stride)
        .context("ExpertProtocolV2 response output payload byte count overflow")?))
}

/// Payload alignment of each partial region.
pub const EXPERT_PROTOCOL_V2_PARTIAL_REGION_ALIGN: usize = 256;

impl PartialReplyPlan {
    /// Which of the three regions any row uses.
    pub fn used_regions(&self) -> [bool; 3] {
        std::array::from_fn(|region| self.regions.contains(&(region as u8)))
    }

    pub fn validate(&self, rows: usize) -> Result<()> {
        if self.regions.len() != rows {
            bail!("ExpertProtocolV2 partial plan has {} region bits for {rows} rows", self.regions.len());
        }
        if let Some(bad) = self.regions.iter().find(|&&r| r > 2) {
            bail!("ExpertProtocolV2 partial region {bad} is outside 0 (BF16), 1 (wide), 2 (other compressed)");
        }
        Ok(())
    }

    /// Each non-empty region starts at a 256-byte boundary. Empty regions do
    /// not extend the payload. The format of region 2 is `wide.other()`.
    pub fn layout(&self, topk: usize, width: usize) -> Result<PartialReplyLayout> {
        self.layout_with(topk, width, false)
    }

    /// `layout` for a request with or without `EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE`:
    /// referenced compressed records include their gain; BF16 records never carry one, and a
    /// non-empty plain NVFP4 region refuses the flag, and a used region refuses a width its
    /// codec does not write (`partial_region_records`).
    pub fn layout_with(&self, topk: usize, width: usize, reference: bool) -> Result<PartialReplyLayout> {
        self.validate(self.regions.len())?;
        anyhow::ensure!(topk > 0 && width > 0 && width % 32 == 0, "invalid partial reply geometry");
        let records = partial_region_records(self.wide, self.used_regions(), width, reference)?;
        let mut offsets = [0; 3];
        let mut bytes = [0; 3];
        let mut total = 0usize;
        for region in 0..3 {
            offsets[region] = total.checked_add(EXPERT_PROTOCOL_V2_PARTIAL_REGION_ALIGN - 1)
                .context("partial alignment overflow")? / EXPERT_PROTOCOL_V2_PARTIAL_REGION_ALIGN
                * EXPERT_PROTOCOL_V2_PARTIAL_REGION_ALIGN;
            bytes[region] = self.regions.iter().filter(|&&r| r as usize == region).count()
                .checked_mul(topk).and_then(|n| n.checked_mul(records[region]))
                .context("partial region overflow")?;
            if bytes[region] != 0 {
                total = offsets[region].checked_add(bytes[region]).context("partial payload overflow")?;
            }
        }
        Ok(PartialReplyLayout { offsets, bytes, total })
    }

    /// The first two regions and the complete payload extent. Call `layout`
    /// for all three offsets; existing two-region consumers use this summary.
    pub fn payload(&self, topk: usize, width: usize) -> Result<(usize, usize, usize, usize)> {
        let layout = self.layout(topk, width)?;
        Ok((layout.bytes[0], layout.offsets[1], layout.bytes[1], layout.total))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartialReplyLayout {
    pub offsets: [usize; 3],
    pub bytes: [usize; 3],
    pub total: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertProtocolV2Response {
    pub header: ExpertProtocolV2ResponseHeader,
    pub row_indices: Option<Vec<u32>>,
    pub partial_output_payload: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertProtocolV2ResponseRef<'a> {
    pub header: ExpertProtocolV2ResponseHeader,
    pub row_indices: Option<&'a [u32]>,
    pub partial_output_payload: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct ExpertProtocolV2DeviceResponseRef<'a> {
    pub header: ExpertProtocolV2ResponseHeader,
    pub row_indices: Option<&'a [u32]>,
    pub partial_output_payload: CuteafdDeviceBuffer,
}

pub use stream::{ExpertProtocolV2StreamPlan, ExpertProtocolV2StreamRouteGroup};
pub use view::{ExpertProtocolV2RequestView, ExpertProtocolV2ResponseView};

#[derive(Debug, Default)]
pub struct ExpertProtocolV2FrameArena {
    request_buffer: ExpertProtocolV2FrameBuffer,
    response_buffer: ExpertProtocolV2FrameBuffer,
}

impl ExpertProtocolV2FrameArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacities(request_capacity: usize, response_capacity: usize) -> Self {
        Self {
            request_buffer: ExpertProtocolV2FrameBuffer::with_capacity(request_capacity),
            response_buffer: ExpertProtocolV2FrameBuffer::with_capacity(response_capacity),
        }
    }

    pub fn request_frame(&self) -> &[u8] {
        self.request_buffer.as_slice()
    }

    pub fn response_frame(&self) -> &[u8] {
        self.response_buffer.as_slice()
    }

    pub fn request_capacity(&self) -> usize {
        self.request_buffer.capacity()
    }

    pub fn response_capacity(&self) -> usize {
        self.response_buffer.capacity()
    }

    pub fn request_ptr(&self) -> *const u8 {
        self.request_buffer.as_ptr()
    }

    pub fn response_ptr(&self) -> *const u8 {
        self.response_buffer.as_ptr()
    }

    pub fn request_buffer_mut(&mut self) -> &mut ExpertProtocolV2FrameBuffer {
        &mut self.request_buffer
    }

    pub fn response_buffer_mut(&mut self) -> &mut ExpertProtocolV2FrameBuffer {
        &mut self.response_buffer
    }

    pub fn encode_request_view(
        &mut self,
        request: &ExpertProtocolV2Request,
    ) -> Result<ExpertProtocolV2RequestView<'_>> {
        self.request_buffer.encode_request(request)?;
        ExpertProtocolV2RequestView::parse(self.request_buffer.as_slice())
    }

    pub fn encode_response_view(
        &mut self,
        response: &ExpertProtocolV2Response,
    ) -> Result<ExpertProtocolV2ResponseView<'_>> {
        self.response_buffer.encode_response(response)?;
        ExpertProtocolV2ResponseView::parse(self.response_buffer.as_slice())
    }
}

fn debug_checksum_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM != 0
}

fn precompile_warmup_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP != 0
}

fn response_fp8_e4m3_row_scaled_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED != 0
}

fn response_nvfp4_e2m1_fp8_e4m3_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3 != 0
}

fn stream_plan_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN != 0
}

fn stream_data_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA != 0
}

fn stream_final_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL != 0
}

fn spark_reduction_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION != 0
}

fn spark_row_sharded_reduction_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_SPARK_ROW_SHARDED_REDUCTION != 0
}

fn spark_collective_part_count(flags: u32) -> usize {
    let encoded = (flags & EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_MASK)
        >> EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_SHIFT;
    usize::try_from(encoded).expect("four-bit Spark collective part count fits usize")
}

fn masked_routes_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0
}

fn response_row_indices_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_INDICES != 0
}

fn response_more_chunks_enabled(flags: u32) -> bool {
    flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS != 0
}

fn request_header_len_from_flags(flags: u32) -> usize {
    if debug_checksum_enabled(flags) {
        EXPERT_PROTOCOL_V2_REQUEST_DEBUG_HEADER_LEN
    } else {
        EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN
    }
}

fn response_header_len_from_flags(flags: u32) -> usize {
    if debug_checksum_enabled(flags) {
        EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN
    } else {
        EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
    }
}

fn validate_flags(flags: u32, label: &str) -> Result<()> {
    let allowed = match label {
        "request" => {
            EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM
                | EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32
                | EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3
                | EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN
                | EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA
                | EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL
                | EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION
                | EXPERT_PROTOCOL_V2_FLAG_SPARK_ROW_SHARDED_REDUCTION
                | EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_MASK
                | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES
                | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE
                | EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES
        }
        "response" => {
            EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3
                | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_CAPACITY_ERROR
                | EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM
                | EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_ROW_INDICES
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS
                | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE
                | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE
                | EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES
        }
        _ => EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM,
    };
    let unknown = flags & !allowed;
    if unknown != 0 {
        bail!("ExpertProtocolV2 {label} has unknown flags 0x{unknown:08x}");
    }
    let formats = flags & (EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED
        | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32
        | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3);
    if formats.count_ones() > 1 {
        bail!("ExpertProtocolV2 {label} selects multiple low-precision response dtypes");
    }
    if flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE != 0 && flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES == 0 {
        bail!("ExpertProtocolV2 {label} carries a partial reference without partial replies");
    }
    if label == "request" {
        if stream_plan_enabled(flags) && stream_data_enabled(flags) {
            bail!("ExpertProtocolV2 request cannot be both a stream plan and stream data frame");
        }
        if stream_final_enabled(flags) && !stream_data_enabled(flags) {
            bail!("ExpertProtocolV2 stream-final flag requires a stream data frame");
        }
        if spark_row_sharded_reduction_enabled(flags) && !spark_reduction_enabled(flags) {
            bail!("ExpertProtocolV2 row-sharded reduction requires Spark reduction");
        }
        let collective_parts = spark_collective_part_count(flags);
        if collective_parts == 1 {
            bail!("ExpertProtocolV2 striped Spark collective requires at least two parts");
        }
        if collective_parts > 0 && !spark_row_sharded_reduction_enabled(flags) {
            bail!("ExpertProtocolV2 striped Spark collective requires row-sharded reduction");
        }
        if precompile_warmup_enabled(flags)
            && (stream_plan_enabled(flags) || stream_data_enabled(flags))
        {
            bail!("ExpertProtocolV2 precompile warmup cannot use streamed ingress frames");
        }
        if flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES != 0 && (stream_plan_enabled(flags)
            || stream_data_enabled(flags) || spark_reduction_enabled(flags)
            || formats != 0) {
            bail!("ExpertProtocolV2 partial replies are whole-row requests with their own reply formats");
        }
        if masked_routes_enabled(flags) && (stream_plan_enabled(flags) || stream_data_enabled(flags)) {
            bail!("ExpertProtocolV2 masked routes cannot be used with streamed ingress frames");
        }
    }
    Ok(())
}

/// The unit pace a response header carries (flag-gated; never with a checksum).
fn read_response_pace(bytes: &[u8], flags: u32) -> Result<Option<(u32, u32)>> {
    if flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE == 0 { return Ok(None); }
    if flags & EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM != 0 {
        bail!("ExpertProtocolV2 response unit pace cannot share the header with a debug checksum");
    }
    Ok(Some((read_u32(bytes, RESPONSE_PACE_OFFSET, "pace_busy_us")?,
        read_u32(bytes, RESPONSE_PACE_OFFSET + 4, "pace_idle_us")?)))
}

/// Writes a response header's pace after its executor id (the 88..96 tail).
fn push_response_pace(out: &mut Vec<u8>, header: &ExpertProtocolV2ResponseHeader) {
    if let Some((busy, idle)) = header.pace.filter(|_| header.flags & EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM == 0) {
        debug_assert_eq!(out.len(), RESPONSE_PACE_OFFSET);
        push_u32(out, busy);
        push_u32(out, idle);
    }
}

fn validate_header_len(header_len: usize, expected_header_len: usize) -> Result<()> {
    if header_len != expected_header_len {
        bail!(
            "ExpertProtocolV2 header length mismatch: header={} expected={expected_header_len}",
            header_len
        );
    }
    Ok(())
}

fn validate_common_header(bytes: &[u8], expected_kind: u16) -> Result<usize> {
    if &bytes[..8] != MAGIC {
        bail!("invalid ExpertProtocolV2 magic");
    }
    let version = read_u16(bytes, 8, "version")?;
    if version != VERSION {
        bail!("unsupported ExpertProtocolV2 version {version}");
    }
    let kind = read_u16(bytes, 10, "kind")?;
    if kind != expected_kind {
        bail!("unexpected ExpertProtocolV2 message kind {kind}");
    }
    Ok(read_u32(bytes, 12, "header_len")? as usize)
}

fn encode_row_descriptor(
    out: &mut Vec<u8>,
    row: &ExpertProtocolV2RowDescriptor,
    region: u8,
    route_mask: u32,
) {
    push_u64(out, row.row_id);
    push_u16(out, row.source_kind as u16);
    // Partial-reply region of this row (0 without the flag).
    push_u16(out, u16::from(region));
    push_u64(out, row.source_request_id);
    push_u64(out, row.token_position);
    push_u32(out, row.route_offset);
    push_u32(out, row.route_count);
    // Flag-gated per-row cold-route bitmask (0 without MASKED_ROUTES).
    push_u32(out, route_mask);
}

/// The partial-reply region a row descriptor carries (byte +10).
fn decode_row_region(bytes: &[u8], offset: usize) -> Result<u16> {
    read_u16(bytes, offset + 10, "row_region")
}

/// The masked-routes bitmask a row descriptor carries (byte +36).
fn decode_row_route_mask(bytes: &[u8], offset: usize) -> Result<u32> {
    read_u32(bytes, offset + 36, "row_route_mask")
}

/// Validate a row descriptor's `+36` cold-route mask against `MASKED_ROUTES` and `route_count`.
pub(crate) fn validate_row_route_mask(
    row_index: usize,
    route_count: u32,
    masked: bool,
    mask: u32,
) -> Result<()> {
    if !masked {
        if mask != 0 {
            bail!(
                "ExpertProtocolV2 row {row_index} carries nonzero route mask 0x{mask:08x} without MASKED_ROUTES flag"
            );
        }
        return Ok(());
    }
    if route_count > 32 {
        bail!(
            "ExpertProtocolV2 row {row_index} route_count {route_count} exceeds 32-bit route mask"
        );
    }
    let allowed = if route_count == 32 {
        u32::MAX
    } else {
        (1u32 << route_count) - 1
    };
    let stray = mask & !allowed;
    if stray != 0 {
        bail!(
            "ExpertProtocolV2 row {row_index} route mask 0x{mask:08x} has stray bits 0x{stray:08x} outside route_count {route_count}"
        );
    }
    Ok(())
}

fn decode_row_descriptor(bytes: &[u8], offset: usize) -> Result<ExpertProtocolV2RowDescriptor> {
    Ok(ExpertProtocolV2RowDescriptor {
        row_id: read_u64(bytes, offset, "row_id")?,
        source_kind: ExpertV2SourceKind::from_u16(read_u16(bytes, offset + 8, "source_kind")?)?,
        source_request_id: read_u64(bytes, offset + 12, "source_request_id")?,
        token_position: read_u64(bytes, offset + 20, "token_position")?,
        route_offset: read_u32(bytes, offset + 28, "route_offset")?,
        route_count: read_u32(bytes, offset + 32, "route_count")?,
    })
}

fn encode_route_entry(out: &mut Vec<u8>, route: &ExpertProtocolV2RouteEntry) {
    push_u32(out, route.row_index);
    push_u32(out, route.expert_id);
    out.extend_from_slice(&route.gate_weight.to_le_bytes());
}

fn decode_route_entry(bytes: &[u8], offset: usize) -> Result<ExpertProtocolV2RouteEntry> {
    Ok(ExpertProtocolV2RouteEntry {
        row_index: read_u32(bytes, offset, "row_index")?,
        expert_id: read_u32(bytes, offset + 4, "expert_id")?,
        gate_weight: f32::from_le_bytes(
            bytes
                .get(offset + 8..offset + 12)
                .context("reading FP32 gate_weight")?
                .try_into()
                .unwrap(),
        ),
    })
}

fn request_checksum(prefix: &[u8], hidden_payload: &[u8]) -> [u8; CHECKSUM_LEN] {
    let mut hasher = Sha256::new();
    // Hash the actual wire image, excluding only the checksum's own bytes.
    hasher.update(&prefix[..REQUEST_CHECKSUM_OFFSET]);
    hasher.update(&prefix[REQUEST_CHECKSUM_OFFSET + CHECKSUM_LEN..]);
    hasher.update(hidden_payload);
    hasher.finalize().into()
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn read_u16(bytes: &[u8], offset: usize, field: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(
        bytes
            .get(offset..offset + 2)
            .with_context(|| format!("reading {field}"))?
            .try_into()
            .unwrap(),
    ))
}

fn read_u32(bytes: &[u8], offset: usize, field: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .with_context(|| format!("reading {field}"))?
            .try_into()
            .unwrap(),
    ))
}

fn read_u64(bytes: &[u8], offset: usize, field: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .with_context(|| format!("reading {field}"))?
            .try_into()
            .unwrap(),
    ))
}

fn checked_u32(value: usize, label: &str) -> Result<u32> {
    value
        .try_into()
        .with_context(|| format!("{label} exceeds u32"))
}

fn checked_usize(value: u64, label: &str) -> Result<usize> {
    value
        .try_into()
        .with_context(|| format!("{label} exceeds usize"))
}

#[cfg(test)]
mod tests;
