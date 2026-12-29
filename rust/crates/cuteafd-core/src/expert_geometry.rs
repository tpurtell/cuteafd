//! Routed-expert geometry shared by the coordinator, the transport and the
//! Spark expert service. One process serves one model, so the geometry is a
//! process-wide value fixed at startup; it defaults to DeepSeek V4.1 so every
//! V4.1 path (and its tests) behaves exactly as before.
/// Request metadata is followed by zero padding so mapped payloads support
/// native 16-byte vector loads, independent of row and route counts.
pub fn expert_request_payload_offset(header: usize, row_bytes: usize, route_bytes: usize) -> Option<usize> {
    header.checked_add(row_bytes)?.checked_add(route_bytes)?.checked_add(15).map(|n| n & !15)
}

/// Validation error returned by [`RouteStagingSize::compute`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteStagingError {
    Zero(&'static str),
    UnalignedWireRowBytes(u64),
    ProtocolOverflow(&'static str),
    ArithmeticOverflow(&'static str),
}

impl std::fmt::Display for RouteStagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Zero(what) => write!(f, "Spark staging {what} must be positive"),
            Self::UnalignedWireRowBytes(bytes) => write!(
                f,
                "Spark masked staging wire row bytes ({bytes}) must be a multiple of 16 for vector copies"
            ),
            Self::ProtocolOverflow(what) => write!(f, "Spark staging {what} exceeds protocol fields"),
            Self::ArithmeticOverflow(what) => write!(f, "Spark staging {what} overflow"),
        }
    }
}

impl std::error::Error for RouteStagingError {}

/// Canonical layout dimensions for host-staged Spark request metadata and wire rows.
///
/// Shared by admission (`cuteafd-loader-placement`) and exchange staging
/// (`cuteafd-daemon-shared`) so both sides compute identical byte counts and offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteStagingSize {
    pub route_bytes: u64,
    /// Per-row `u32` cold-route bitmask bytes (`0` when unmasked, `rows * 4` when masked).
    pub mask_bytes: u64,
    /// Alignment padding (`0..15` bytes) immediately after `masks` so the masked `wire` offset
    /// (`route_meta_bytes()`) is 16-byte aligned relative to the slot base for
    /// `cuteafd_sm_copy_regions` on every row/top-k count (`0` when unmasked).
    ///
    /// Unmasked layouts preserve the legacy unpadded layout, so their `wire` offset
    /// (`8 * rows * topk`) is only 8-byte aligned when `rows * topk` is odd.
    pub mask_pad_bytes: u64,
    pub wire_bytes: u64,
    pub bytes: u64,
}

impl RouteStagingSize {
    /// Bytes of staged routing metadata before `wire`
    /// (`2 * route_bytes + mask_bytes + mask_pad_bytes`).
    pub const fn route_meta_bytes(self) -> u64 {
        2 * self.route_bytes + self.mask_bytes + self.mask_pad_bytes
    }

    /// Computes canonical staging extents with checked `u64` arithmetic.
    ///
    /// When `masked_routes` is `true`, pads `route_meta_bytes()` to a 16-byte boundary for
    /// `cuteafd_sm_copy_regions`. When `masked_routes` is `false`, preserves the exact legacy
    /// unmasked layout (8-byte aligned `8 * rows * topk`, unpadded when `rows * topk` is odd).
    ///
    /// Rejects zero extents, counts exceeding `u32` protocol fields, and arithmetic overflow.
    pub fn compute(
        rows: u64,
        topk: u64,
        wire_row_bytes: u64,
        masked_routes: bool,
    ) -> Result<Self, RouteStagingError> {
        if rows == 0 {
            return Err(RouteStagingError::Zero("rows"));
        }
        if topk == 0 {
            return Err(RouteStagingError::Zero("top-k"));
        }
        if wire_row_bytes == 0 {
            return Err(RouteStagingError::Zero("wire row bytes"));
        }
        if masked_routes && wire_row_bytes % 16 != 0 {
            return Err(RouteStagingError::UnalignedWireRowBytes(wire_row_bytes));
        }
        if u32::try_from(rows).is_err() {
            return Err(RouteStagingError::ProtocolOverflow("row count"));
        }
        if u32::try_from(topk).is_err() {
            return Err(RouteStagingError::ProtocolOverflow("top-k count"));
        }
        let routes = rows
            .checked_mul(topk)
            .ok_or(RouteStagingError::ArithmeticOverflow("route count"))?;
        if u32::try_from(routes).is_err() {
            return Err(RouteStagingError::ProtocolOverflow("route offsets"));
        }
        let route_bytes = routes
            .checked_mul(4)
            .ok_or(RouteStagingError::ArithmeticOverflow("route size"))?;
        let routes_meta = route_bytes
            .checked_mul(2)
            .ok_or(RouteStagingError::ArithmeticOverflow("route metadata"))?;
        let (mask_bytes, mask_pad_bytes, meta_bytes) = if masked_routes {
            let mask_bytes = rows
                .checked_mul(4)
                .ok_or(RouteStagingError::ArithmeticOverflow("mask size"))?;
            let unpadded = routes_meta
                .checked_add(mask_bytes)
                .ok_or(RouteStagingError::ArithmeticOverflow("masked metadata"))?;
            let aligned = unpadded
                .checked_next_multiple_of(16)
                .ok_or(RouteStagingError::ArithmeticOverflow("masked metadata alignment"))?;
            (mask_bytes, aligned - unpadded, aligned)
        } else {
            // Preserve legacy unmasked layout (only 8-byte aligned when rows * topk is odd).
            (0, 0, routes_meta)
        };
        let wire_bytes = rows
            .checked_mul(wire_row_bytes)
            .ok_or(RouteStagingError::ArithmeticOverflow("wire size"))?;
        let bytes = meta_bytes
            .checked_add(wire_bytes)
            .ok_or(RouteStagingError::ArithmeticOverflow("size"))?;
        Ok(Self {
            route_bytes,
            mask_bytes,
            mask_pad_bytes,
            wire_bytes,
            bytes,
        })
    }
}

use std::sync::OnceLock;
use serde::{Deserialize, Serialize};

/// Capacity-specific execution payload from the selected installed packages.
/// Mapped request/reply rings retain each network unit separately; device I/O
/// and scratch are reused in stream order by one execution owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkOwnerWorkspace {
    pub scratch_bytes: u64,
    pub io_bytes: u64,
    pub pinned_staging_bytes: u64,
    pub buffered_units: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparkWorkspaceBytes {
    pub device_bytes: u64,
    pub pinned_bytes: u64,
}
impl SparkWorkspaceBytes {
    pub fn total(self) -> Option<u64> { self.device_bytes.checked_add(self.pinned_bytes) }
}

/// Shared planner/worker owner census. Unit buffering multiplies only pinned
/// route staging, never compute scratch or stream-ordered device input planes.
pub fn spark_owner_workspace_bytes(owners: impl IntoIterator<Item = SparkOwnerWorkspace>)
    -> Option<SparkWorkspaceBytes> {
    owners.into_iter().try_fold(SparkWorkspaceBytes::default(), |mut total, owner| {
        if !(1..=4).contains(&owner.buffered_units) { return None; }
        total.device_bytes = total.device_bytes.checked_add(owner.scratch_bytes)?.checked_add(owner.io_bytes)?;
        total.pinned_bytes = total.pinned_bytes.checked_add(owner.pinned_staging_bytes
            .checked_mul(u64::from(owner.buffered_units))?)?;
        Some(total)
    })
}

/// Kimi K3 latent expert request placement version.
pub const KIMI_K3_PLACEMENT_VERSION: u64 = 17;

/// Debug response header bytes a partial reply frame may carry (no row indices).
pub const PARTIAL_RESPONSE_HEADER_BYTES: usize = 128;

/// One persistent coordinator-to-Spark connection, resolved before allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkEndpoint {
    pub capacity: u32,
    pub ingress: SparkIngress,
    /// Overrides only this connection's depth; other endpoints keep the model default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ring_depth: Option<usize>,
    /// Partial-reply endpoints (`EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES`): the
    /// largest per-rank partial payload any admitted wave replies (the family's
    /// worst region mix at its unit, cutoff and sequences). Sizes the response
    /// frame instead of the compact BF16 plane; absent for every other endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_reply_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparkIngress {
    Fp8K32,
    Bf16,
    /// Each layer uses its package's native input; the worker checks the dtype.
    Native,
    /// Decode rows are unquantized; prefill uses FP8 K32 on the same QP.
    Bf16Decode { rows: u32 },
    /// NVFP4 W4A4 experts whose activation quantization is the same for every
    /// expert of a layer (one shared static input scale, or per-token dynamic
    /// amax): the coordinator sends each token's exact W4A4 activation once
    /// ([`nvfp4_wire_row_bytes`]), the Spark skips its own quantize step.
    Nvfp4,
}

/// One pre-quantized NVFP4 activation row: packed E2M1 (`H/2`), E4M3 block
/// scales per 16 (`H/16`), the F32 row amax (0 for calibrated scales) and 12
/// zero bytes, so rows stay 16-byte aligned. Bit-identical to the chunk rows
/// a BF16-input W4A4 program quantizes on the Spark.
pub const fn nvfp4_wire_row_bytes(hidden: usize) -> usize { hidden / 2 + hidden / 16 + 16 }

impl SparkIngress {
    /// The widest request row this ingress admits, in bytes.
    pub const fn request_row_bytes(self, hidden: usize) -> usize {
        match self {
            Self::Bf16 | Self::Native => hidden * 2,
            Self::Fp8K32 | Self::Bf16Decode { .. } => hidden + hidden / 32,
            Self::Nvfp4 => nvfp4_wire_row_bytes(hidden),
        }
    }
}

/// Header-derived resident slice. EXL3 counts retain gate/up/down tier geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkSlice {
    /// Canonical source-unit map seal for unit-sliced expert backends.
    pub unit_map: Option<String>,
    pub layer: u32,
    pub first: u32,
    pub width: u32,
    /// Physical kernel width, including checkpoint-format block padding.
    pub stored_width: u32,
    pub tiers: Vec<u32>,
    pub projection_counts: Vec<[u32; 3]>,
}

/// Shared runtime sample, measured on the device that owns the allocations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeSample {
    pub device: i32,
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// Device use outside this process's tracked allocations, including modules.
    pub context_bytes: u64,
    /// Program module growth measured between the two runtime samples.
    pub module_bytes: u64,
    pub sms: u32,
    pub arch: String,
    pub driver: String,
}

/// A retained allocation delta from the process ledger. Aliases are not owners.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkAllocationTerm {
    pub space: String,
    pub scope: String,
    pub tensor: Option<String>,
    pub format: Option<String>,
    pub bytes: u64,
    pub allocations: u64,
    pub method: String,
}

#[path = "spark_census.rs"]
mod spark_census;
pub use spark_census::{spark_census_deltas, CensusDeviceKind, CensusDeviceWitness, SparkCensusDeltas, SparkCensusError};

/// Raw counters for one visible memory-cgroup ancestor; not process attribution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CgroupMemorySample {
    pub path: String,
    pub version: u8,
    pub current_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    /// Missing file and an explicitly unlimited ceiling are distinct.
    pub max: Option<CgroupMemoryLimit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CgroupMemoryLimit { Bytes(u64), Unlimited }

/// Same-process evidence: integrated CUDA uses system/cgroup phase deltas;
/// process maps attribute host-only memory, never driver-owned CUDA UMA.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkProcessSample {
    pub phase: String,
    pub pid: u32,
    pub monotonic_ns: u64,
    pub rss_bytes: u64,
    /// Process lifetime peak RSS from /proc/self/status, absent without an mm.
    pub peak_rss_bytes: Option<u64>,
    /// Current and lifetime peak counters, including visible ancestor limits.
    pub cgroup_memory: Vec<CgroupMemorySample>,
    pub pss_bytes: u64,
    pub private_bytes: u64,
    pub tracked_device_bytes: u64,
    pub tracked_pinned_bytes: u64,
    pub raw_cuda_free_bytes: Option<u64>,
    pub device_kind: Option<CensusDeviceKind>,
    pub device_witness: Option<CensusDeviceWitness>,
    pub cuda_mapping_pss_bytes: u64,
    pub anonymous_pss_bytes: u64,
    pub file_pss_bytes: u64,
    pub system_available_bytes: u64,
    pub system_total_bytes: u64,
    pub system_headroom_bytes: u64,
    pub allocatable_bytes: Option<u64>,
    pub method: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkRuntimeDetail {
    /// Checkpoint-derived, layer-sequential load-only owners, absent for backends
    /// without a qualified load plan. Never added to the serving workspace.
    pub load_transient: Vec<SparkAllocationTerm>,
    pub allocations: Vec<SparkAllocationTerm>,
    pub process_samples: Vec<SparkProcessSample>,
    /// PostLoad's GB10 free-memory residual includes unrelated system/cache
    /// state and must not become an offline context/modules calibration.
    pub runtime_sample_method: String,
    pub context_modules_qualified: bool,
    /// Optional raw CUDA sample and provenance beside the GB10 admission sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_reconciliation: Option<serde_json::Value>,
}

/// Measurements made by the Spark owner, not coordinator-architecture estimates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkRuntimeInventory {
    pub detail: SparkRuntimeDetail,
    pub sample: RuntimeSample,
    /// All retained native/AOT device workspace, including worker intake.
    pub workspace_bytes: u64,
    /// Retained native/AOT pinned scratch, excluding endpoint rings and exchange.
    pub pinned_workspace_bytes: u64,
}

/// Outcome of Spark-side Remote Engram host-arena loading during model admission (Item #570).
///
/// Carried as a required field on [`ModelAdmissionResponse`] (same-build peers, no compat shim)
/// so every Spark rank settles Engram population (single-pass SparkNest bulk push or Spark-local
/// parallel mount read) before acknowledging readiness without killing the worker process on a
/// clean resource/THP decline.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum RemoteEngramAdmissionOutcome {
    /// Remote Engram host-arena loading was not requested for this admission (inactive).
    #[default]
    NotRequested,
    /// Remote Engram columns were loaded/interleaved, verified, and converted to a 2 MiB
    /// `ThpHostArena` prior to `ModelAdmissionResponse` ack.
    Accepted,
    /// Remote Engram loading declined cleanly; the rank dropped/unmapped its host-arena backing
    /// prior to ack (`0` bytes retained in `prepopulated_engram`).
    Declined { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAdmissionResponse {
    pub rank: u32,
    pub resident_bytes: u64,
    pub slices: Vec<SparkSlice>,
    pub runtime: SparkRuntimeInventory,
    pub mapped_ring_bytes: u64,
    pub host_exchange_bytes: u64,
    pub row_indices_bytes: u64,
    pub remote_engram: RemoteEngramAdmissionOutcome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparkRings {
    pub max_frame_bytes: usize,
    pub depth: usize,
    pub slot_bytes: usize,
    pub alignment: usize,
}

/// Bytes one admitted row lands in a Spark worker's intake owners: the coordinator's
/// report check, the planner's Spark charge and Ergo's owner sizing all use this.
/// Sum-reply workers land the request row, F32-route pairs and a BF16 accumulation
/// row. Ergo's per-expert partial ranks land the request row, U32 expert ids and a
/// U32 identity map, and reply partials from the mapped ring (no accumulation row);
/// Ergo EXL3 owner I/O holds these planes plus its F32 planes.
pub fn spark_worker_intake_row_bytes(geometry: ExpertGeometry, request_row_bytes: u64, partial_reply: bool) -> u64 {
    let topk = geometry.topk as u64;
    if partial_reply && geometry.family() == Some("ergo") {
        request_row_bytes + topk * 4 + 4
    } else {
        request_row_bytes + topk * 8 + geometry.hidden as u64 * 2
    }
}

impl SparkEndpoint {
    /// The planner and both transport peers use the same admitted ring depth.
    pub fn resolved_rings(self, rings: SparkRings) -> Option<SparkRings> {
        let depth = self.ring_depth.unwrap_or(rings.depth);
        (1..=8).contains(&depth).then_some(SparkRings { depth, ..rings })
    }

    /// Retained response metadata per QP: largest header plus indexed rows.
    pub fn response_prefix_bytes(self) -> Option<usize> {
        if !(1..=4096).contains(&self.capacity) { return None; }
        (self.capacity as usize).checked_mul(4)?.checked_add(128)
    }

    pub fn wire_bytes(self, geometry: ExpertGeometry) -> Option<(usize, usize)> {
        if !(1..=4096).contains(&self.capacity) || geometry.fp32_combined_reply()
            && (self.ingress != SparkIngress::Bf16 || self.partial_reply_bytes.is_some()) { return None; }
        let (request, response) = geometry.compact_wire_bytes_for(self.capacity,
            self.ingress.request_row_bytes(geometry.hidden as usize))?;
        let request = match self.ingress {
            SparkIngress::Bf16Decode { rows } => {
                if rows == 0 || rows > self.capacity { return None; }
                request.max(geometry.compact_wire_bytes(rows, true)?.0)
            }
            _ => request,
        };
        // A partial reply is never row-indexed: header plus the region payload.
        let response = match self.partial_reply_bytes {
            Some(bytes) => usize::try_from(bytes).ok()?.checked_add(PARTIAL_RESPONSE_HEADER_BYTES)?,
            None => response,
        };
        Some((request, response))
    }

    /// The frame this endpoint needs: the model's budget, or this endpoint's
    /// larger partial reply (one SEND per frame, never chunked).
    pub fn frame_bytes(self, geometry: ExpertGeometry, rings: SparkRings) -> Option<usize> {
        let (request, response) = self.wire_bytes(geometry)?;
        Some(if self.partial_reply_bytes.is_some() { rings.max_frame_bytes.max(request).max(response) }
            else { rings.max_frame_bytes })
    }

    pub fn ring_bytes(self, geometry: ExpertGeometry, rings: SparkRings) -> Option<usize> {
        let (request, response) = self.wire_bytes(geometry)?;
        geometry.ring_bytes_for_wire(request, response, self.endpoint_rings(geometry, rings)?, 1)
    }

    /// Rings resolved for this endpoint: its depth, and its own frame budget.
    pub fn endpoint_rings(self, geometry: ExpertGeometry, rings: SparkRings) -> Option<SparkRings> {
        let resolved = self.resolved_rings(rings)?;
        Some(SparkRings { max_frame_bytes: self.frame_bytes(geometry, resolved)?, ..resolved })
    }
}

/// Explicit routed-expert activation/clamp discriminator on [`ExpertGeometry`].
///
/// Families with identical `(hidden, experts, topk, intermediate)` dimensions
/// (such as [`ExpertGeometry::GLM5`] unclamped SiLU vs [`ExpertGeometry::HY4`]
/// SwiGLU clamped at 10.0) stay distinct in [`ExpertGeometry::same_shape`],
/// [`ExpertGeometry::family`], [`ExpertGeometry::swiglu_limit`], and
/// [`ExpertGeometry::activation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertActivation {
    /// Pre-SiLU gate/up unclamped (`SiluBf16Product { limit: None }`).
    SiluUnclamped,
    /// Pre-SiLU gate/up clamped at 10.0 (`SiluBf16Product { limit: Some(10.0) }`).
    SiluClamp10,
    /// Post-SiLU clamped at 7.0 in FP32 (`SiluPostClampFp32Product { limit: 7.0 }`).
    SiluPostClamp7,
    /// SwiGLU-OAI (`alpha=1.702, beta=1.0, limit=7.0`).
    SwigluOai7,
    /// SiTU (`beta=4.0, linear_beta=Some(25.0)`).
    Situ4_25,
    /// Ungated squared ReLU (`Relu2`, two-projection `up` -> `down`).
    Relu2,
    /// Ungated tanh-clamped squared ReLU (`ClampedRelu2 { limit: 16.0 }`, two-projection `up` -> `down`).
    ClampedRelu2,
    /// Ling `once0-v1`: unclamped FP32 SiLU/product rounded once (`SiluFp32Once`).
    SiluFp32Once,
    /// Ling `post10-v1`: post-SiLU clamp 10 in FP32 (`SiluPostClampFp32Product { limit: 10.0 }`).
    SiluPostClamp10,
}

impl ExpertActivation {
    pub const fn is_gated(self) -> bool {
        !matches!(self, Self::Relu2 | Self::ClampedRelu2)
    }

    pub const fn projection_count(self) -> usize {
        if self.is_gated() { 3 } else { 2 }
    }
}

/// Declared Spark package/execution contract for an [`ExpertGeometry`]'s MXFP4
/// routed experts when served through an FP8/MXFP4 Spark package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mxfp4SparkPackage {
    /// Native or pre-export `:mxfp4` package with widened BF16 stream activations
    /// (row-addressed from row 641).
    NativeWidenedBf16,
    /// Legacy FP8-family package that widens MXFP4 weights to BF16 (`:fp8` recipe
    /// suffix, row-addressed from row 641; MiMo V2.6 Flash/Pro).
    LegacyFp8WidenedBf16,
    /// Native `:mxfp4` W4A8 MXFP4xMXFP8 ungated stream package with MXFP8 stream
    /// activations (row-addressed from row 1; NemoChonk Nano/Flash).
    W4a8Mxfp8Stream,
}

impl Mxfp4SparkPackage {
    /// Planner recipe format suffix for `spark_recipe("{package_family}:{suffix}", ...)`.
    pub const fn recipe_format(self) -> &'static str {
        match self {
            Self::LegacyFp8WidenedBf16 => "fp8",
            Self::NativeWidenedBf16 | Self::W4a8Mxfp8Stream => "mxfp4",
        }
    }

    /// Smallest merged-wave staging row count admitted by the row-addressed stream program.
    pub const fn segment_min_rows(self) -> u32 {
        match self {
            Self::W4a8Mxfp8Stream => 1,
            Self::NativeWidenedBf16 | Self::LegacyFp8WidenedBf16 => 641,
        }
    }

    /// Whether the row-addressed stream program stores MXFP8 activations (`mxfp8_act_row_bytes`)
    /// rather than widened BF16 (`width * 2`).
    pub const fn uses_mxfp8_stream_activations(self) -> bool {
        matches!(self, Self::W4a8Mxfp8Stream)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertGeometry {
    /// Model hidden size: the width of every routed row and partial.
    pub hidden: u32,
    /// Routed experts per layer.
    pub experts: u32,
    /// Experts selected per token.
    pub topk: u32,
    /// Full (un-sliced) expert intermediate size.
    pub intermediate: u32,
    /// Backbone layers with routed experts.
    pub layers: u32,
    /// Routed-expert activation / SwiGLU clamp class.
    pub activation: ExpertActivation,
}

impl ExpertGeometry {
    pub const DEEPSEEK_V41: Self = Self { hidden: 5120, experts: 384, topk: 6, intermediate: 2304, layers: 40, activation: ExpertActivation::SiluClamp10 };
    pub const DEEPSEEK_V4_FLASH: Self = Self { hidden: 4096, experts: 256, topk: 6, intermediate: 2048, layers: 43, activation: ExpertActivation::SiluClamp10 };
    pub const DEEPSEEK_V4_PRO: Self = Self { hidden: 7168, experts: 384, topk: 6, intermediate: 3072, layers: 61, activation: ExpertActivation::SiluClamp10 };
    /// GLM 5.3 (glm_moe_dsa): routed layers 3..78 (layers is the id bound), unclamped SiLU.
    pub const GLM5: Self = Self { hidden: 6144, experts: 256, topk: 8, intermediate: 2048, layers: 78, activation: ExpertActivation::SiluUnclamped };
    /// MiMo V2 Flash (mimo_v2_flash): routed layers 1..48, FP8 experts.
    pub const MIMO_V2_FLASH: Self = Self { hidden: 4096, experts: 256, topk: 8, intermediate: 2048, layers: 48, activation: ExpertActivation::SiluUnclamped };
    /// MiMo V2.6 Pro (mimo_v2): routed layers 1..70, MXFP4 experts.
    pub const MIMO_V26_PRO: Self = Self { hidden: 6144, experts: 384, topk: 8, intermediate: 2048, layers: 70, activation: ExpertActivation::SiluUnclamped };
    /// GLM 5.3 Flash (glm5_next): routed layers 3..45, SwiGLU clamped at 10.
    pub const GLM5_FLASH: Self = Self { hidden: 4096, experts: 288, topk: 8, intermediate: 2048, layers: 45, activation: ExpertActivation::SiluClamp10 };
    /// Qwen 3.8 Flash Next (qwen4_exp): 48 routed layers, softmax top-10, SiLU unclamped.
    pub const QWEN4: Self = Self { hidden: 2560, experts: 512, topk: 10, intermediate: 640, layers: 48, activation: ExpertActivation::SiluUnclamped };
    /// Qwen4-35B-A3B (qwen4_moe): 40 routed layers, softmax top-8 of 256, SiLU unclamped.
    pub const QWEN4_MOE: Self = Self { hidden: 2048, experts: 256, topk: 8, intermediate: 512, layers: 40, activation: ExpertActivation::SiluUnclamped };
    /// Kimi K3 latent MoE: experts see the 3584-wide `routed_expert_down_proj`
    /// output (not the 7168 residual); routed layers 1..93, sigmoid top-16, Situ.
    pub const KIMI_K3: Self = Self { hidden: 3584, experts: 896, topk: 16, intermediate: 3072, layers: 93, activation: ExpertActivation::Situ4_25 };

    /// Mistral Large 4 (mistral_large4): routed layers 1..72, softmax top-4,
    /// SiLU unclamped, one shared expert on the coordinator.
    pub const MISTRAL_LARGE4: Self = Self { hidden: 6144, experts: 128, topk: 4, intermediate: 6144, layers: 72, activation: ExpertActivation::SiluUnclamped };
    /// MiniMax M3.1 Flash: native NVFP4 routed layers 3..60, SwiGLU-OAI.
    pub const MINIMAX_M3: Self = Self { hidden: 6144, experts: 128, topk: 4, intermediate: 3072, layers: 60, activation: ExpertActivation::SwigluOai7 };
    /// Inkling 2 Small: every layer routed (48), sigmoid top-8, SiTU (4/25);
    /// experts MXFP8, native NVFP4 or EXL3 K4 by checkpoint and layer.
    pub const INKLING2: Self = Self { hidden: 4608, experts: 384, topk: 8, intermediate: 2304, layers: 48, activation: ExpertActivation::Situ4_25 };
    /// Inkling 2 Mini (`inkling2_loop`): 24 physical layers (core 6..18 looped 3x -> 48 visits),
    /// sigmoid top-8 of 128, SiTU (4/25); layers 0..20 native NVFP4, 20..24 MXFP8.
    pub const INKLING2_MINI: Self = Self { hidden: 2304, experts: 128, topk: 8, intermediate: 1152, layers: 24, activation: ExpertActivation::Situ4_25 };

    /// Step-5 routed target layers 3..91 (layer 91 is dense).
    pub const STEP5: Self = Self { hidden: 4096, experts: 352, topk: 8, intermediate: 1536, layers: 91, activation: ExpertActivation::SiluPostClamp7 };
    /// Muse Spark: experts see the 4096-wide `pre_expert_proj` stream (not the
    /// 8192 residual); 62 routed layers, sigmoid top-8, each expert's output
    /// RMS-normalized before its routing weight.
    pub const MUSE_SPARK: Self = Self { hidden: 4096, experts: 256, topk: 8, intermediate: 4096, layers: 62, activation: ExpertActivation::SiluUnclamped };
    /// Hy4-flash (`hy_v4_flash`): latent MoE experts see the 1536-wide
    /// `routed_expert_down_proj` stream (not the 3072 residual); routed layers
    /// 1..42 (41 layers, layer 0 dense), sigmoid top-16, SwiGLU clamped at 10.
    pub const HY4_FLASH: Self = Self { hidden: 1536, experts: 512, topk: 16, intermediate: 1536, layers: 42, activation: ExpertActivation::SiluClamp10 };
    /// Hy4 (`hy_v4_vl`): direct MoE on 6144 hidden, routed layers 1..78 (77 layers,
    /// layer 0 dense), 256 experts top-8, intermediate 2048, SwiGLU clamped at 10,
    /// EXL3 K4 MUL1 only (#2550). Distinguished from [`Self::GLM5`] (unclamped SiLU)
    /// by `activation: ExpertActivation::SiluClamp10`.
    pub const HY4: Self = Self { hidden: 6144, experts: 256, topk: 8, intermediate: 2048, layers: 78, activation: ExpertActivation::SiluClamp10 };
    /// ERNIE 5.5 Flash (`ernie5_5_moe`): latent MoE experts see the 2048-wide
    /// `fc1_latent_proj` stream (not the 4096 residual); routed layers 1..43
    /// (42 layers, layer 0 dense), sigmoid top-10 of 512, SiTU (4/25).
    pub const ERNIE55_FLASH: Self = Self { hidden: 2048, experts: 512, topk: 10, intermediate: 2048, layers: 43, activation: ExpertActivation::Situ4_25 };
    /// Ergo (`ergo`): 64 layers (layer 0 dense, layers 1..63 routed), 256 experts top-8,
    /// intermediate 4096, two-projection ReLU^2, per-expert output RMS norm before weights.
    pub const ERGO: Self = Self { hidden: 8192, experts: 256, topk: 8, intermediate: 4096, layers: 64, activation: ExpertActivation::Relu2 };
    /// NemoChonk Nano (Mistral Large 5 Nano): latent MoE experts see the 768-wide
    /// `routed_expert_down_proj` stream (not the 3072 residual); 72 backbone layers
    /// (28 trunk MoE layers + 1 MTP MoE layer at id 72), 512 experts top-10,
    /// intermediate 4096, ungated MXFP4 W4A8 `clamped_relu2` (`limit = 16.0`).
    pub const NEMOCHONK_NANO: Self = Self { hidden: 768, experts: 512, topk: 10, intermediate: 4096, layers: 72, activation: ExpertActivation::ClampedRelu2 };
    /// NemoChonk Flash (Mistral Large 5 Flash): latent MoE experts see the 1536-wide
    /// `routed_expert_down_proj` stream (not the 5632 residual); 92 backbone layers
    /// (36 trunk MoE layers + 1 MTP MoE layer at id 92), 512 experts top-10,
    /// intermediate 7168, ungated MXFP4 W4A8 `clamped_relu2` (`limit = 16.0`).
    pub const NEMOCHONK_FLASH: Self = Self { hidden: 1536, experts: 512, topk: 10, intermediate: 7168, layers: 92, activation: ExpertActivation::ClampedRelu2 };

    /// Ling-3.3-flash (`bailing_moe_v3_vl` with a sparse index): routed layers 4..64, sigmoid top-8 of 512, unclamped.
    /// Like Ling-3.2-flash it has two activations in one checkpoint, so neither is in [`Self::FAMILIES`].
    pub const LING33_UNCLAMPED: Self = Self { hidden: 4096, experts: 512, topk: 8, intermediate: 1280, layers: 72, activation: ExpertActivation::SiluFp32Once };
    /// Ling-3.3-flash's routed layers 64..72: clamped at 10 after the SiLU.
    pub const LING33_CLAMP10: Self = Self { activation: ExpertActivation::SiluPostClamp10, ..Self::LING33_UNCLAMPED };
    /// The FP8 packages of Ling-3.3-flash's own checkpoint: a layer needs the one with its activation.
    pub const LING33_FP8_PACKAGES: [(Self, &'static str); 2] = [(Self::LING33_UNCLAMPED, "ling33"), (Self::LING33_CLAMP10, "ling33_post10")];

    /// Ling-3.2-flash routed geometry for one decode activation class:
    /// `once0-v1` (FP32-once SiLU, layers before 64) or `post10-v1` (post-SiLU
    /// FP32 clamp 10). Ling has two classes in one checkpoint, so it is never
    /// in [`Self::FAMILIES`] nor inferred from dimensions; callers pass this
    /// geometry explicitly to Ling package validation. Other tags are refused.
    pub fn ling3(class: &str) -> Result<Self, &'static str> {
        let activation = match class {
            "once0-v1" => ExpertActivation::SiluFp32Once,
            "post10-v1" => ExpertActivation::SiluPostClamp10,
            _ => return Err("Ling routed geometry requires class once0-v1 or post10-v1"),
        };
        Ok(Self { hidden: 4096, experts: 512, topk: 8, intermediate: 1280, layers: 72, activation })
    }

    /// Construct a geometry from legacy 5-tuple wire dimensions (such as
    /// `WorkerIdentity`'s fixed `[u32; 5]` field, where the checkpoint digest
    /// already distinguishes families and only wire/ring sizing is computed).
    /// Callers selecting a family kernel or activation must pass `activation`
    /// explicitly (or use the family `const`) so `GLM5` and `HY4` never alias.
    pub const fn from_wire_dims(hidden: u32, experts: u32, topk: u32, intermediate: u32, layers: u32) -> Self {
        let activation = match (hidden, experts, topk, intermediate) {
            (6144, 256, 8, 2048)
            | (4096, 256, 8, 2048)
            | (6144, 384, 8, 2048)
            | (2560, 512, 10, 640)
            | (2048, 256, 8, 512)
            | (6144, 128, 4, 6144)
            | (4096, 256, 8, 4096) => ExpertActivation::SiluUnclamped,
            (4096, 352, 8, 1536) => ExpertActivation::SiluPostClamp7,
            (6144, 128, 4, 3072) => ExpertActivation::SwigluOai7,
            (3584, 896, 16, 3072) | (4608, 384, 8, 2304) | (2304, 128, 8, 1152) | (2048, 512, 10, 2048) => ExpertActivation::Situ4_25,
            (8192, 256, 8, 4096) => ExpertActivation::Relu2,
            (768, 512, 10, 4096) | (1536, 512, 10, 7168) => ExpertActivation::ClampedRelu2,
            _ => ExpertActivation::SiluClamp10,
        };
        Self { hidden, experts, topk, intermediate, layers, activation }
    }

    /// BF16 bytes of one hidden-width row (a routed input or a rank partial).
    pub const fn row_bytes(&self) -> u32 {
        self.hidden * 2
    }

    pub fn fp32_combined_reply(&self) -> bool { self.same_shape(&Self::ERNIE55_FLASH) }

    /// Bytes per row of the uncompressed rank reply, independent of ingress.
    pub fn reply_row_bytes(&self) -> Option<usize> {
        (self.hidden as usize).checked_mul(if self.fp32_combined_reply() { 4 } else { 2 })
    }

    /// Compact request and indexed native response frame upper bounds.
    pub fn compact_wire_bytes(&self, capacity: u32, bf16: bool) -> Option<(usize, usize)> {
        let hidden = self.hidden as usize;
        self.compact_wire_bytes_for(capacity, if bf16 { hidden * 2 } else { hidden + hidden / 32 })
    }

    /// Independent request and indexed response bounds for `row_bytes`-wide ingress.
    pub fn compact_wire_bytes_for(&self, capacity: u32, row_bytes: usize) -> Option<(usize, usize)> {
        let rows = capacity as usize;
        let prefix = expert_request_payload_offset(96, rows.checked_mul(40)?,
            rows.checked_mul(self.topk as usize)?.checked_mul(12)?)?;
        let request = prefix.checked_add(rows.checked_mul(row_bytes)?)?;
        let response = rows.checked_mul(4usize.checked_add(self.reply_row_bytes()?)?)?.checked_add(96)?;
        Some((request, response))
    }

    /// Native frames include indexed combined replies and the largest partial plane.
    /// Keep the transport's ordinary 64 MiB frame floor.
    pub fn native_frame_budget(&self, capacity: u32) -> Option<usize> {
        let endpoint = SparkEndpoint { capacity, ingress: SparkIngress::Bf16,
            ring_depth: None, partial_reply_bytes: None };
        let (request, response) = endpoint.wire_bytes(*self)?;
        let debug_delta = PARTIAL_RESPONSE_HEADER_BYTES - 96;
        let partial = match self.partial_reply_bound(capacity) {
            Some(bytes) => bytes.checked_add(PARTIAL_RESPONSE_HEADER_BYTES)?,
            None => 0,
        };
        Some(request.max(response).checked_add(debug_delta)?.max(partial).max(64 << 20))
    }

    /// Persistent request/response mapped rings, shared by admission and planning.
    pub fn compact_ring_bytes(&self, capacity: u32, max_frame: usize, depth: usize,
        slot: usize, alignment: usize, endpoints: usize, bf16: bool) -> Option<usize> {
        let hidden = self.hidden as usize;
        self.compact_ring_bytes_for(capacity, max_frame, depth, slot, alignment, endpoints,
            if bf16 { hidden * 2 } else { hidden + hidden / 32 })
    }

    /// [`Self::compact_ring_bytes`] for `row_bytes`-wide request rows.
    pub fn compact_ring_bytes_for(&self, capacity: u32, max_frame: usize, depth: usize,
        slot: usize, alignment: usize, endpoints: usize, row_bytes: usize) -> Option<usize> {
        let (request, response) = self.compact_wire_bytes_for(capacity, row_bytes)?;
        self.ring_bytes_for_wire(request, response, SparkRings {
            max_frame_bytes: max_frame, depth, slot_bytes: slot, alignment }, endpoints)
    }

    fn ring_bytes_for_wire(&self, request: usize, response: usize, rings: SparkRings,
        endpoints: usize) -> Option<usize> {
        let SparkRings { max_frame_bytes, depth, slot_bytes, alignment } = rings;
        if !(1..=8).contains(&depth) || slot_bytes == 0 || alignment == 0 || endpoints == 0 { return None; }
        if request > max_frame_bytes || response > max_frame_bytes { return None; }
        let align = |bytes: usize| bytes.max(slot_bytes).min(max_frame_bytes).checked_add(alignment - 1)
            .map(|bytes| bytes / alignment * alignment);
        align(request)?.checked_add(align(response)?)?.checked_mul(depth)?.checked_mul(endpoints)
    }

    /// Per-rank intermediate slice for tensor parallelism of degree `tp`.
    pub fn slice(&self, tp: u32) -> Option<u32> {
        (tp > 0 && self.intermediate % tp == 0).then(|| self.intermediate / tp)
    }

    /// Native expert kernel family: the symbol prefix (`cuteafd_{family}_*`)
    /// and exporter `--geometry` name of the AOT kernels built for this shape.
    /// The layer-id bound is not part of the kernel shape: an FP8 GLM catalog
    /// also serves its MTP layer (id 78, bound 79) with the `glm` kernels.
    /// `same_shape` includes `activation`, so `GLM5` (unclamped) and `HY4`
    /// (SwiGLU clamped at 10) never collide.
    pub fn family(&self) -> Option<&'static str> {
        Self::FAMILIES.into_iter().find_map(|(shape, family)| self.same_shape(&shape).then_some(family))
    }

    /// Look up a registered geometry by its [`Self::FAMILIES`] package family key
    /// (including `"mimof"`, MiMo V2 Flash's MXFP4 package family key).
    pub fn by_package_family(package_family: &str) -> Option<Self> {
        if package_family == "mimof" {
            return Some(Self::MIMO_V2_FLASH);
        }
        Self::FAMILIES
            .into_iter()
            .find_map(|(shape, family)| (family == package_family).then_some(shape))
    }

    /// Native FP8/MXFP4/NVFP4 Spark package family key for this geometry.
    pub fn spark_package_family(&self, is_mxfp4: bool) -> Option<&'static str> {
        match (self.family(), is_mxfp4) {
            (Some("mimo"), true) => Some("mimof"),
            (family, _) => family,
        }
    }

    /// Declared MXFP4 Spark package recipe and stream-activation contract for this geometry.
    pub fn mxfp4_spark_package(&self) -> Mxfp4SparkPackage {
        if self.same_shape(&Self::MIMO_V2_FLASH) || self.same_shape(&Self::MIMO_V26_PRO) {
            Mxfp4SparkPackage::LegacyFp8WidenedBf16
        } else if self.same_shape(&Self::NEMOCHONK_NANO) || self.same_shape(&Self::NEMOCHONK_FLASH) {
            Mxfp4SparkPackage::W4a8Mxfp8Stream
        } else {
            Mxfp4SparkPackage::NativeWidenedBf16
        }
    }

    /// Whether this family's Spark workers publish an installed expert grouping in
    /// their session-ready handshake: the worker reports one exactly when this holds,
    /// and the coordinator's bootstrap requires one from every rank exactly when it
    /// holds. Ergo's legacy per-expert rank arithmetic runs one fixed native M16 route
    /// at every row count, so it publishes none unless the opt-in grouped EXL3 TP6
    /// backend is selected ([`Self::publishes_installed_grouping_for`]).
    pub fn publishes_installed_grouping(&self) -> bool {
        self.family() != Some("ergo")
    }

    /// Whether a Spark worker serving `self` with `exl3` weights and `world`
    /// ranks uses the typed grouped Ergo EXL3 backend (`exl3-ergo-k45-mul1` +
    /// checked rotated BF16 partials) instead of legacy unit-major `ergo_exl3_rank_*`.
    pub fn uses_ergo_spark_grouped_exl3(&self, exl3: bool, world: usize, mode: ErgoSparkExl3Mode) -> bool {
        exl3 && self.family() == Some("ergo") && world == 6 && mode == ErgoSparkExl3Mode::Grouped
    }

    /// Backend-driven installed expert grouping expectation: true for all
    /// non-Ergo families and for Ergo Spark Grouped EXL3; false for legacy
    /// Ergo EXL3 rank mode and Ergo MXFP4.
    pub fn publishes_installed_grouping_for(&self, exl3: bool, world: usize, mode: ErgoSparkExl3Mode) -> bool {
        self.family() != Some("ergo") || self.uses_ergo_spark_grouped_exl3(exl3, world, mode)
    }

    /// Every family kernel shape and its native kernel family name.
    pub const FAMILIES: [(Self, &'static str); 22] = [
        (Self::DEEPSEEK_V41, "v41"),
        (Self::DEEPSEEK_V4_FLASH, "dsv4f"),
        (Self::DEEPSEEK_V4_PRO, "dsv4p"),
        (Self::GLM5, "glm"),
        (Self::MIMO_V2_FLASH, "mimo"),
        (Self::MIMO_V26_PRO, "mimop"),
        (Self::GLM5_FLASH, "glmf"),
        (Self::QWEN4, "qwen4"),
        (Self::QWEN4_MOE, "qwen4moe"),
        (Self::STEP5, "step5"),
        (Self::KIMI_K3, "kimik3"),
        (Self::MUSE_SPARK, "muse"),
        (Self::MISTRAL_LARGE4, "ml4"),
        (Self::MINIMAX_M3, "minimax"),
        (Self::INKLING2, "inkling2"),
        (Self::INKLING2_MINI, "inkling2_mini"),
        (Self::HY4_FLASH, "hy4f"),
        (Self::HY4, "hy4"),
        (Self::ERNIE55_FLASH, "ernie55f"),
        (Self::ERGO, "ergo"),
        (Self::NEMOCHONK_NANO, "nemochonk_nano"),
        (Self::NEMOCHONK_FLASH, "nemochonk_flash"),
    ];

    /// Whether each routed expert's output is RMS-normalized before the routing weight.
    pub fn per_expert_output_norm(&self) -> bool {
        self.same_shape(&Self::MUSE_SPARK) || self.same_shape(&Self::ERGO)
    }

    /// Whether this geometry's Spark replies are per-expert partials
    /// (`EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES`: a per-expert output norm the
    /// coordinator applies), not the weighted top-k sum.
    pub fn partial_replies(&self) -> bool { self.per_expert_output_norm() }

    /// Upper bound of one rank's partial reply payload at `capacity` rows: every
    /// routed (row, expert) as a BF16 record (the widest reply format). The
    /// admitted endpoint carries the exact worst mix; this bounds the frame.
    pub fn partial_reply_bound(&self, capacity: u32) -> Option<usize> {
        self.partial_replies().then(|| (capacity as usize).checked_mul(self.topk as usize)?
            .checked_mul(self.hidden as usize * 2)).flatten()
    }

    /// Routed-expert SwiGLU clamp derived from the explicit [`Self::activation`]
    /// field: DeepSeek, GLM 5.3 Flash, Hy4-flash, and Hy4 clamp gate/up at 10;
    /// Step-5 and MiniMax clamp at 7; unclamped SiLU, SiTU, and ReLU2 families return `None`.
    pub const fn swiglu_limit(&self) -> Option<f32> {
        match self.activation {
            ExpertActivation::SiluClamp10 => Some(10.0),
            ExpertActivation::SiluPostClamp7 | ExpertActivation::SwigluOai7 => Some(7.0),
            ExpertActivation::SiluPostClamp10 => Some(10.0),
            ExpertActivation::ClampedRelu2 => Some(16.0),
            ExpertActivation::SiluUnclamped | ExpertActivation::Situ4_25 | ExpertActivation::Relu2
                | ExpertActivation::SiluFp32Once => None,
        }
    }

    /// Expert arithmetic; existing families retain their legacy rounding exactly.
    pub const fn activation(&self) -> crate::FfnActivation {
        match self.activation {
            ExpertActivation::SiluUnclamped => crate::FfnActivation::SiluBf16Product { limit: None },
            ExpertActivation::SiluClamp10 => crate::FfnActivation::SiluBf16Product { limit: Some(10.0) },
            ExpertActivation::SiluPostClamp7 => crate::FfnActivation::SiluPostClampFp32Product { limit: 7.0 },
            ExpertActivation::SwigluOai7 => crate::FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: 7.0 },
            ExpertActivation::Situ4_25 => crate::FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) },
            ExpertActivation::Relu2 => crate::FfnActivation::Relu2,
            ExpertActivation::ClampedRelu2 => crate::FfnActivation::ClampedRelu2 { limit: 16.0 },
            ExpertActivation::SiluFp32Once => crate::FfnActivation::SiluFp32Once,
            ExpertActivation::SiluPostClamp10 => crate::FfnActivation::SiluPostClampFp32Product { limit: 10.0 },
        }
    }

    /// Equal kernel shape (hidden, experts, top-k, intermediate, activation),
    /// independent of the layer bound.
    pub fn same_shape(&self, other: &Self) -> bool {
        Self { layers: other.layers, ..*self } == *other
    }

    /// Whether the coordinator's RTX EXL3 routed packages take BF16 token rows (ERNIE's
    /// latent experts, Qwen4 MoE's experts beside its BF16 router input, NemoChonk's
    /// latent experts) rather than the FP8 K32 wire rows the shared executor reconstructs
    /// BF16 from.
    pub fn exl3_bf16_input(&self) -> bool {
        self.same_shape(&Self::ERNIE55_FLASH)
            || self.same_shape(&Self::QWEN4_MOE)
            || self.same_shape(&Self::NEMOCHONK_NANO)
            || self.same_shape(&Self::NEMOCHONK_FLASH)
    }

    /// A short stable key for artifact and symbol names.
    pub fn key(&self) -> String {
        format!("h{}e{}k{}i{}l{}", self.hidden, self.experts, self.topk, self.intermediate, self.layers)
    }
}

/// Routed-row widths the native expert helpers instantiate, ascending: the
/// `CUTEAFD_WITH_HIDDEN` cases in native/shared/cuda/expert_hidden.cuh. Every
/// [`ExpertGeometry::FAMILIES`] width must be listed (tests check both).
pub const NATIVE_EXPERT_HIDDEN_SIZES: [u32; 13] = [768, 1536, 2048, 2304, 2560, 3072, 3584, 4096, 4608, 5120, 6144, 7168, 8192];

/// Every EXL3 package's capacity ladder (native/cmake/shared/exl3.cmake):
/// decode and verify (1/16/80/128), tails (256/1024), and the prefill wave units
/// (2048/2752/4096: an 8192-row reserve split into 4/3/2 waves, #762).
pub const EXL3_CAPACITIES: [u32; 9] = [1, 16, 80, 128, 256, 1024, 2048, 2752, 4096];

/// Capacity selects the compiled reduction geometry, never the live row count.
/// GLM Flash and Kimi use K64 at m1/m80; m16 uses K128 and causes drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3RowPolicy {
    Nearest,
    GlmFlashK64,
}

impl Exl3RowPolicy {
    pub fn for_geometry(geometry: ExpertGeometry) -> Self {
        if geometry.same_shape(&ExpertGeometry::GLM5_FLASH)
            || geometry.same_shape(&ExpertGeometry::KIMI_K3)
        { Self::GlmFlashK64 } else { Self::Nearest }
    }

    pub fn active() -> Self { Self::for_geometry(expert_geometry()) }

    pub fn required_capacity(self, live_rows: usize) -> usize {
        if self == Self::GlmFlashK64 && (2..=16).contains(&live_rows) { 80 } else { live_rows }
    }

    /// Shared by loader admission, artifact preload and runtime dispatch.
    pub fn capacities(self, max_live_rows: usize) -> Result<Vec<u32>, crate::serving_capacity::CapacityError> {
        let capacities = EXL3_CAPACITIES;
        if !(1..=4096).contains(&max_live_rows) {
            return Err(crate::serving_capacity::CapacityError::Invalid("EXL3 live capacity must be 1..4096"));
        }
        // Keep a canonical-reduction decode export available even at narrow admission.
        let required = max_live_rows.max(if max_live_rows > 1 { 80 } else { 1 });
        let maximum = capacities.into_iter().find(|&c| c as usize >= required).unwrap();
        Ok(capacities.into_iter().filter(|&c| c <= maximum
            && (self != Self::GlmFlashK64 || c != 16)).collect())
    }
}

/// Ling's explicit logical decode plan is separate from the legacy nearest
/// capacity selector until the class-bank consumer is installed. Both formats
/// use ordered physical bricks, never a live-row selected arithmetic route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LingFixed64 { rows: usize }

impl LingFixed64 {
    pub const LOGICAL_ROWS: usize = 128;
    pub const BRICK_ROWS: usize = 64;
    pub const EXL3_CAPACITY: usize = 80;
    pub const FP8_CAPACITY: usize = 64;

    pub fn new(rows: usize) -> Result<Self, crate::serving_capacity::CapacityError> {
        if !(1..=Self::LOGICAL_ROWS).contains(&rows) {
            return Err(crate::serving_capacity::CapacityError::Invalid("Ling decode rows must be 1..128"));
        }
        Ok(Self { rows })
    }

    /// Host-guarded exact slices. A second physical launch exists only when
    /// rows > 64; neither native wrapper accepts a zero-row launch.
    pub fn stripes(self) -> impl Iterator<Item = std::ops::Range<usize>> {
        (0..self.rows).step_by(Self::BRICK_ROWS)
            .map(move |start| start..self.rows.min(start + Self::BRICK_ROWS))
    }
}

static GEOMETRY: OnceLock<ExpertGeometry> = OnceLock::new();

/// Ergo Spark EXL3 backend selection (`ERGO_SPARK_EXL3`): `Grouped` (default on
/// EXL3 TP6) selects the shared grouped MUL1 K45 package (`exl3-ergo-k45-mul1`)
/// with checked rotated BF16 partial epilogues (`ergo_exl3_rot_partial_*`);
/// `Rank` (opt-out on TP6, and automatic on MXFP4 or non-TP6 EXL3 worlds) keeps
/// the unit-major single-tier K4 `ergo_exl3_rank_*` path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErgoSparkExl3Mode {
    Rank,
    #[default]
    Grouped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErgoSparkExl3ModeError {
    RequiresExl3,
    UnsupportedWorld { world: usize },
}

impl std::fmt::Display for ErgoSparkExl3ModeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RequiresExl3 => write!(
                f,
                "ERGO_SPARK_EXL3=grouped requires an EXL3 Ergo checkpoint, not MXFP4"
            ),
            Self::UnsupportedWorld { world } => write!(
                f,
                "ERGO_SPARK_EXL3=grouped qualifies TP6 Spark worlds only, got TP{world}"
            ),
        }
    }
}

impl std::error::Error for ErgoSparkExl3ModeError {}

impl ErgoSparkExl3Mode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rank => "rank",
            Self::Grouped => "grouped",
        }
    }

    /// Validate that `self` is compatible with the Ergo checkpoint format and Spark world.
    pub fn validate_ergo(self, exl3: bool, world: usize) -> Result<(), ErgoSparkExl3ModeError> {
        if self == Self::Grouped {
            if !exl3 {
                return Err(ErgoSparkExl3ModeError::RequiresExl3);
            }
            if world != 6 {
                return Err(ErgoSparkExl3ModeError::UnsupportedWorld { world });
            }
        }
        Ok(())
    }

    /// Resolve the effective Ergo Spark EXL3 backend for `(exl3, world)`:
    /// - Explicit selection (`Some(mode)`) validates fail-closed (`Grouped` refuses MXFP4 and non-TP6).
    /// - Omitted (`None`) defaults to `Grouped` on EXL3 TP6 and `Rank` on MXFP4 or non-TP6 EXL3 worlds.
    pub fn resolve(requested: Option<Self>, exl3: bool, world: usize) -> Result<Self, ErgoSparkExl3ModeError> {
        match requested {
            Some(mode) => {
                mode.validate_ergo(exl3, world)?;
                Ok(mode)
            }
            None => Ok(if exl3 && world == 6 { Self::Grouped } else { Self::Rank }),
        }
    }
}

impl std::str::FromStr for ErgoSparkExl3Mode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "rank" => Ok(Self::Rank),
            "grouped" => Ok(Self::Grouped),
            other => Err(format!("ERGO_SPARK_EXL3 must be rank or grouped, got {other:?}")),
        }
    }
}

static ERGO_SPARK_EXL3_MODE: OnceLock<ErgoSparkExl3Mode> = OnceLock::new();

/// Fixes the process's Ergo Spark EXL3 backend mode; coordinator and every
/// Spark worker read the same launch key. A second differing selection is refused.
pub fn set_ergo_spark_exl3_mode(value: ErgoSparkExl3Mode) -> Result<(), String> {
    let set = *ERGO_SPARK_EXL3_MODE.get_or_init(|| value);
    if set != value {
        return Err(format!("Ergo Spark EXL3 mode already fixed to {}", set.label()));
    }
    Ok(())
}

/// Explicit process-level `ERGO_SPARK_EXL3` selection, or `None` when omitted.
pub fn requested_ergo_spark_exl3_mode() -> Option<ErgoSparkExl3Mode> {
    ERGO_SPARK_EXL3_MODE.get().copied()
}

/// Resolve the process's effective Ergo Spark EXL3 backend for `(exl3, world)`:
/// explicit `ERGO_SPARK_EXL3=grouped` fails closed on MXFP4 or non-TP6; omitted
/// defaults to `Grouped` on EXL3 TP6 and `Rank` on MXFP4 or non-TP6 EXL3 worlds.
pub fn resolve_ergo_spark_exl3_mode(exl3: bool, world: usize) -> Result<ErgoSparkExl3Mode, ErgoSparkExl3ModeError> {
    ErgoSparkExl3Mode::resolve(requested_ergo_spark_exl3_mode(), exl3, world)
}

/// The process's Ergo Spark EXL3 backend mode (`Grouped` by default unless selected).
pub fn ergo_spark_exl3_mode() -> ErgoSparkExl3Mode {
    ERGO_SPARK_EXL3_MODE.get().copied().unwrap_or_default()
}

/// Ergo Spark request rows (`ERGO_EXPERT_INPUT`, #819): `fp8` (default, FP8 K32,
/// 8,448 bytes) or `bf16` (the normed rows as they are, 16,384 bytes; EXL3 only,
/// whose grouped and rank programs both read BF16 rows and need no other export).
/// The coordinator's plan and link read it; workers learn it from the endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErgoExpertInput {
    #[default]
    Fp8,
    Bf16,
}

impl ErgoExpertInput {
    pub const fn label(self) -> &'static str {
        match self { Self::Fp8 => "fp8", Self::Bf16 => "bf16" }
    }

    pub const fn ingress(self) -> SparkIngress {
        match self { Self::Fp8 => SparkIngress::Fp8K32, Self::Bf16 => SparkIngress::Bf16 }
    }

    /// The Sparks' MXFP4 programs are exported for FP8 K32 rows only.
    pub fn validate(self, exl3: bool) -> Result<(), String> {
        if self == Self::Bf16 && !exl3 {
            return Err("ERGO_EXPERT_INPUT=bf16 needs an EXL3 checkpoint; the Spark MXFP4 programs read fp8 rows only".into());
        }
        Ok(())
    }
}

impl std::str::FromStr for ErgoExpertInput {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "fp8" => Ok(Self::Fp8),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!("ERGO_EXPERT_INPUT must be fp8 or bf16, got {other:?}")),
        }
    }
}

static ERGO_EXPERT_INPUT: OnceLock<ErgoExpertInput> = OnceLock::new();

/// Fixes the process's Ergo request rows; a second differing selection is refused.
pub fn set_ergo_expert_input(value: ErgoExpertInput) -> Result<(), String> {
    let set = *ERGO_EXPERT_INPUT.get_or_init(|| value);
    if set != value {
        return Err(format!("Ergo expert input already fixed to {}", set.label()));
    }
    Ok(())
}

/// The process's Ergo request rows (`Fp8` unless selected).
pub fn ergo_expert_input() -> ErgoExpertInput {
    ERGO_EXPERT_INPUT.get().copied().unwrap_or_default()
}

/// Fixes the process geometry. Allowed once, before first use; setting the
/// value it already has is a no-op.
pub fn set_expert_geometry(geometry: ExpertGeometry) -> Result<(), ExpertGeometry> {
    match GEOMETRY.set(geometry) {
        Ok(()) => Ok(()),
        Err(_) if *GEOMETRY.get().unwrap() == geometry => Ok(()),
        Err(_) => Err(*GEOMETRY.get().unwrap()),
    }
}

/// Explicitly selected process geometry, or `None` when none has been set yet.
/// Unlike [`expert_geometry`], this never falls back to DeepSeek V4.1.
pub fn selected_expert_geometry() -> Option<ExpertGeometry> {
    GEOMETRY.get().copied()
}

/// Geometry used by legacy V4.1 callers that do not select one. A read must
/// not prevent a subsequent startup from explicitly choosing its geometry.
pub fn expert_geometry() -> ExpertGeometry {
    expert_geometry_or_v41(&GEOMETRY)
}

fn expert_geometry_or_v41(selection: &OnceLock<ExpertGeometry>) -> ExpertGeometry {
    selection.get().copied().unwrap_or(ExpertGeometry::DEEPSEEK_V41)
}

#[cfg(test)]
mod tests {
    #[test]
    fn ling_fixed_decode_bricks_cover_every_row_without_empty_launch() {
        use super::LingFixed64;
        assert_eq!((LingFixed64::EXL3_CAPACITY, LingFixed64::FP8_CAPACITY), (80, 64));
        for rows in 1..=128 {
            let stripes = LingFixed64::new(rows).unwrap().stripes().collect::<Vec<_>>();
            assert_eq!(stripes.len(), if rows <= 64 { 1 } else { 2 });
            assert!(stripes.iter().all(|span| (1..=64).contains(&span.len())));
            assert_eq!(stripes.into_iter().flatten().collect::<Vec<_>>(), (0..rows).collect::<Vec<_>>());
        }
        assert!(LingFixed64::new(0).is_err());
        assert!(LingFixed64::new(129).is_err());
    }

    #[test]
    fn only_ergo_workers_publish_no_installed_grouping() {
        for (geometry, family) in super::ExpertGeometry::FAMILIES {
            assert_eq!(geometry.publishes_installed_grouping(), family != "ergo", "{family}");
        }
    }

    #[test]
    fn ergo_spark_exl3_mode_and_backend_driven_installed_grouping() {
        use super::{ErgoSparkExl3Mode, ErgoSparkExl3ModeError, ExpertGeometry};
        assert_eq!(ErgoSparkExl3Mode::default(), ErgoSparkExl3Mode::Grouped);
        assert_eq!("rank".parse::<ErgoSparkExl3Mode>().unwrap(), ErgoSparkExl3Mode::Rank);
        assert_eq!("grouped".parse::<ErgoSparkExl3Mode>().unwrap(), ErgoSparkExl3Mode::Grouped);
        assert!("legacy".parse::<ErgoSparkExl3Mode>().is_err());

        // Rank mode is always valid; Grouped requires EXL3 + TP6.
        assert!(ErgoSparkExl3Mode::Rank.validate_ergo(false, 4).is_ok());
        assert!(ErgoSparkExl3Mode::Rank.validate_ergo(true, 6).is_ok());
        assert!(ErgoSparkExl3Mode::Grouped.validate_ergo(true, 6).is_ok());
        assert_eq!(ErgoSparkExl3Mode::Grouped.validate_ergo(false, 6), Err(ErgoSparkExl3ModeError::RequiresExl3));
        for bad_world in [1, 2, 3, 4, 5, 7, 8] {
            assert_eq!(
                ErgoSparkExl3Mode::Grouped.validate_ergo(true, bad_world),
                Err(ErgoSparkExl3ModeError::UnsupportedWorld { world: bad_world })
            );
        }

        // Omitted resolves to Grouped on EXL3 TP6 and Rank on MXFP4 or non-TP6 EXL3.
        assert_eq!(ErgoSparkExl3Mode::resolve(None, true, 6), Ok(ErgoSparkExl3Mode::Grouped));
        assert_eq!(ErgoSparkExl3Mode::resolve(None, false, 6), Ok(ErgoSparkExl3Mode::Rank));
        assert_eq!(ErgoSparkExl3Mode::resolve(None, false, 4), Ok(ErgoSparkExl3Mode::Rank));
        for non_tp6 in [1, 2, 4, 7, 8] {
            assert_eq!(ErgoSparkExl3Mode::resolve(None, true, non_tp6), Ok(ErgoSparkExl3Mode::Rank));
        }
        // Explicit selection honors rank rollback on TP6 and fails closed on invalid grouped.
        assert_eq!(ErgoSparkExl3Mode::resolve(Some(ErgoSparkExl3Mode::Rank), true, 6), Ok(ErgoSparkExl3Mode::Rank));
        assert_eq!(ErgoSparkExl3Mode::resolve(Some(ErgoSparkExl3Mode::Grouped), true, 6), Ok(ErgoSparkExl3Mode::Grouped));
        assert_eq!(
            ErgoSparkExl3Mode::resolve(Some(ErgoSparkExl3Mode::Grouped), false, 6),
            Err(ErgoSparkExl3ModeError::RequiresExl3)
        );
        assert_eq!(
            ErgoSparkExl3Mode::resolve(Some(ErgoSparkExl3Mode::Grouped), true, 4),
            Err(ErgoSparkExl3ModeError::UnsupportedWorld { world: 4 })
        );

        // Backend-driven grouping: Ergo Grouped EXL3 TP6 publishes grouping;
        // legacy Ergo Rank and Ergo MXFP4 publish none; non-Ergo unchanged.
        assert!(ExpertGeometry::ERGO.publishes_installed_grouping_for(true, 6, ErgoSparkExl3Mode::Grouped));
        assert!(!ExpertGeometry::ERGO.publishes_installed_grouping_for(true, 6, ErgoSparkExl3Mode::Rank));
        assert!(!ExpertGeometry::ERGO.publishes_installed_grouping_for(false, 6, ErgoSparkExl3Mode::Rank));
        assert!(!ExpertGeometry::ERGO.publishes_installed_grouping_for(false, 4, ErgoSparkExl3Mode::Rank));
        assert!(!ExpertGeometry::ERGO.publishes_installed_grouping_for(true, 4, ErgoSparkExl3Mode::Grouped));
        assert!(ExpertGeometry::MUSE_SPARK.publishes_installed_grouping_for(true, 4, ErgoSparkExl3Mode::Rank));
        assert!(ExpertGeometry::GLM5.publishes_installed_grouping_for(true, 6, ErgoSparkExl3Mode::Rank));
    }

    #[test]
    fn legacy_geometry_read_does_not_claim_the_process_slot() {
        use super::{expert_geometry_or_v41, ExpertGeometry};
        let selection = std::sync::OnceLock::new();
        assert_eq!(selection.get().copied(), None);
        assert_eq!(expert_geometry_or_v41(&selection), ExpertGeometry::DEEPSEEK_V41);
        assert_eq!(selection.get().copied(), None);
        selection.set(ExpertGeometry::INKLING2).unwrap();
        assert_eq!(selection.get().copied(), Some(ExpertGeometry::INKLING2));
        assert_eq!(expert_geometry_or_v41(&selection), ExpertGeometry::INKLING2);
    }

    #[test]
    fn runtime_detail_accepts_old_missing_and_future_optional_fields() {
        use super::SparkRuntimeDetail;
        let mut older = serde_json::to_value(SparkRuntimeDetail::default()).unwrap();
        older.as_object_mut().unwrap().remove("memory_reconciliation");
        assert!(serde_json::from_value::<SparkRuntimeDetail>(older.clone()).unwrap().memory_reconciliation.is_none());
        older["memory_reconciliation"] = serde_json::json!({"cuda_used_bytes": 10});
        older["future_worker_detail"] = serde_json::json!({"version": 2});
        assert!(serde_json::from_value::<SparkRuntimeDetail>(older.clone()).unwrap().memory_reconciliation.is_some());
        // The supported release-pair schema tolerates a newer coordinator's
        // optional detail when this same tolerant schema is the worker reader.
        let decoded: SparkRuntimeDetail = serde_json::from_value(older).unwrap();
        let roundtrip: SparkRuntimeDetail = serde_json::from_value(serde_json::to_value(decoded).unwrap()).unwrap();
        assert_eq!(roundtrip.memory_reconciliation.unwrap()["cuda_used_bytes"], 10);
    }

    #[test]
    fn execution_workspace_charges_scratch_once_and_retains_every_route_stage() {
        use super::*;
        let decode = SparkOwnerWorkspace { scratch_bytes: 7, io_bytes: 11,
            pinned_staging_bytes: 13, buffered_units: 1 };
        let prefill = SparkOwnerWorkspace { scratch_bytes: 101, io_bytes: 103,
            pinned_staging_bytes: 107, buffered_units: 3 };
        let bytes = spark_owner_workspace_bytes([decode, decode, prefill]).unwrap();
        assert_eq!(bytes.device_bytes, 2 * (7 + 11) + 101 + 103);
        assert_eq!(bytes.pinned_bytes, 2 * 13 + 3 * 107);
        assert_eq!(bytes.total(), Some(bytes.device_bytes + bytes.pinned_bytes));
        assert!(spark_owner_workspace_bytes([SparkOwnerWorkspace { buffered_units: 0, ..decode }]).is_none());
        assert!(spark_owner_workspace_bytes([SparkOwnerWorkspace { buffered_units: 5, ..decode }]).is_none());
        assert!(spark_owner_workspace_bytes([SparkOwnerWorkspace { scratch_bytes: u64::MAX, ..decode }]).is_none());
        assert!(spark_owner_workspace_bytes([SparkOwnerWorkspace { pinned_staging_bytes: u64::MAX,
            buffered_units: 3, ..decode }]).is_none());
    }

    use super::*;

    #[test]
    fn odd_request_capacity_charges_padding_before_ring_alignment() {
        for geometry in [ExpertGeometry::MIMO_V2_FLASH, ExpertGeometry::DEEPSEEK_V41,
            ExpertGeometry::GLM5, ExpertGeometry::KIMI_K3] {
            for rows in [1u32, 3, 2487, 2752] {
                for bf16 in [false, true] {
                    let n = rows as usize;
                    let raw_prefix = 96 + n * (40 + geometry.topk as usize * 12);
                    let padding = (16 - raw_prefix % 16) % 16;
                    let (request, response) = geometry.compact_wire_bytes(rows, bf16).unwrap();
                    let stride = if bf16 { geometry.hidden as usize * 2 }
                        else { geometry.hidden as usize * 33 / 32 };
                    assert_eq!(request, raw_prefix + padding + n * stride);
                    // Alignment=1 exposes the exact padding charge, not just page rounding.
                    assert_eq!(geometry.compact_ring_bytes(rows, 64 << 20, 3, 1, 1, 2, bf16),
                        Some((request + response) * 3 * 2));
                    let page = |bytes: usize| (bytes + 4095) / 4096 * 4096;
                    assert_eq!(geometry.compact_ring_bytes(rows, 64 << 20, 3, 1, 4096, 2, bf16),
                        Some((page(request) + page(response)) * 3 * 2));
                }
            }
        }
    }

    #[test]
    fn endpoint_ring_depth_resolves_default_and_rejects_invalid_depths() {
        let endpoint = SparkEndpoint { capacity: 4096, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None };
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8,
            slot_bytes: 8 << 20, alignment: 4096 };
        assert_eq!(endpoint.resolved_rings(rings), Some(rings));
        let default_bytes = endpoint.ring_bytes(geometry, rings).unwrap();
        for depth in 1..=8 {
            let endpoint = SparkEndpoint { ring_depth: Some(depth), ..endpoint };
            assert_eq!(endpoint.resolved_rings(rings), Some(SparkRings { depth, ..rings }));
            assert_eq!(endpoint.ring_bytes(geometry, rings), Some(default_bytes / 8 * depth));
        }
        for depth in [0, 9, usize::MAX] {
            assert!(endpoint.resolved_rings(SparkRings { depth, ..rings }).is_none());
            let endpoint = SparkEndpoint { ring_depth: Some(depth), ..endpoint };
            assert!(endpoint.resolved_rings(rings).is_none());
            assert!(endpoint.ring_bytes(geometry, rings).is_none());
        }
        let serialized = serde_json::to_value(endpoint).unwrap();
        assert!(serialized.get("ring_depth").is_none());
        assert_eq!(serde_json::from_value::<SparkEndpoint>(serialized).unwrap(), endpoint);
        let endpoint = SparkEndpoint { ring_depth: Some(2), ..endpoint };
        let serialized = serde_json::to_value(endpoint).unwrap();
        assert_eq!(serialized["ring_depth"], 2);
        assert_eq!(serde_json::from_value::<SparkEndpoint>(serialized).unwrap(), endpoint);
    }

    /// A partial-reply endpoint's response frame is its admitted worst reply
    /// plus a header, and its own frame budget covers it; every other endpoint
    /// keeps the compact response and the model budget (serde-identical seal).
    #[test]
    fn partial_reply_endpoint_sizes_its_own_frame() {
        let geometry = ExpertGeometry::MUSE_SPARK;
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        let plain = SparkEndpoint { capacity: 2752, ingress: SparkIngress::Fp8K32, ring_depth: Some(4),
            partial_reply_bytes: None };
        assert_eq!(plain.frame_bytes(geometry, rings), Some(64 << 20));
        assert!(serde_json::to_value(plain).unwrap().get("partial_reply_bytes").is_none());
        let reply = 96 << 20;
        let partial = SparkEndpoint { partial_reply_bytes: Some(reply), ..plain };
        let (request, response) = partial.wire_bytes(geometry).unwrap();
        assert_eq!(response, reply as usize + PARTIAL_RESPONSE_HEADER_BYTES);
        assert_eq!(request, plain.wire_bytes(geometry).unwrap().0);
        let frame = partial.frame_bytes(geometry, rings).unwrap();
        assert_eq!(frame, response);
        let resolved = partial.endpoint_rings(geometry, rings).unwrap();
        assert_eq!((resolved.max_frame_bytes, resolved.depth), (frame, 4));
        // Four slots of the worst frame per direction, page aligned.
        let page = |bytes: usize| bytes.div_ceil(4096) * 4096;
        assert_eq!(partial.ring_bytes(geometry, rings), Some((page(request.max(8 << 20)) + page(response)) * 4));
        let encoded = serde_json::to_value(partial).unwrap();
        assert_eq!(encoded["partial_reply_bytes"], reply);
        assert_eq!(serde_json::from_value::<SparkEndpoint>(encoded).unwrap(), partial);
        // A small partial reply never shrinks the model budget.
        let small = SparkEndpoint { partial_reply_bytes: Some(1 << 20), ..plain };
        assert_eq!(small.frame_bytes(geometry, rings), Some(64 << 20));
        assert!(geometry.partial_replies() && !ExpertGeometry::GLM5.partial_replies());
        assert_eq!(geometry.partial_reply_bound(2752), Some(2752 * 8 * 8192));
        assert_eq!(ExpertGeometry::KIMI_K3.partial_reply_bound(2752), None);
    }

    #[test]
    fn native_endpoint_reserves_bf16_maximum() {
        for capacity in [1, 80, 2048, 2752, 4096] {
            let native = SparkEndpoint { ring_depth: None, capacity, ingress: SparkIngress::Native, partial_reply_bytes: None };
            let bf16 = SparkEndpoint { ingress: SparkIngress::Bf16, ..native };
            let fp8 = SparkEndpoint { ingress: SparkIngress::Fp8K32, ..native };
            assert_eq!(native.wire_bytes(ExpertGeometry::STEP5), bf16.wire_bytes(ExpertGeometry::STEP5));
            assert!(native.wire_bytes(ExpertGeometry::STEP5).unwrap().0 > fp8.wire_bytes(ExpertGeometry::STEP5).unwrap().0);
            let encoded = serde_json::to_value(native).unwrap();
            assert_eq!(serde_json::from_value::<SparkEndpoint>(encoded).unwrap(), native);
        }
    }

    #[test]
    fn endpoint_response_prefix_is_bounded_by_admitted_rows() {
        for capacity in [0, 1, 640, 4096, 4097, u32::MAX] {
            let endpoint = SparkEndpoint { ring_depth: None, capacity, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
            assert_eq!(endpoint.response_prefix_bytes(), if (1..=4096).contains(&capacity) {
                Some(128 + capacity as usize * 4)
            } else { None });
        }
    }

    #[test]
    fn exl3_row_policy_preserves_glmf_k64_at_narrow_admission() {
        let policy = Exl3RowPolicy::for_geometry(ExpertGeometry::GLM5_FLASH);
        assert_eq!(policy, Exl3RowPolicy::GlmFlashK64);
        assert!(policy.capacities(0).is_err());
        assert!(policy.capacities(4097).is_err());
        assert_eq!(policy.capacities(1).unwrap(), [1]);
        for rows in 2..=16 {
            assert_eq!(policy.required_capacity(rows), 80);
            assert_eq!(policy.capacities(rows).unwrap(), [1, 80]);
            assert_eq!(Exl3RowPolicy::Nearest.capacities(rows).unwrap(), [1, 16, 80]);
        }
        assert_eq!(policy.capacities(128).unwrap(), [1, 80, 128]);
        assert_eq!(Exl3RowPolicy::Nearest.capacities(128).unwrap(), [1, 16, 80, 128]);
        assert_eq!(policy.capacities(4096).unwrap(), [1, 80, 128, 256, 1024, 2048, 2752, 4096]);
        assert_eq!(Exl3RowPolicy::Nearest.capacities(4096).unwrap(), EXL3_CAPACITIES);
        assert_eq!(policy.capacities(2048).unwrap(), [1, 80, 128, 256, 1024, 2048]);
        assert_eq!(policy.capacities(2049).unwrap(), [1, 80, 128, 256, 1024, 2048, 2752]);
        assert_eq!(Exl3RowPolicy::for_geometry(ExpertGeometry::KIMI_K3), policy);
        let old = [1, 16, 80, 128, 256, 1024, 2048, 2752, 4096];
        let new = policy.capacities(4096).unwrap();
        for rows in 1..=4096 {
            let required = policy.required_capacity(rows);
            let before = old.iter().find(|&&c| c >= required).unwrap();
            let after = new.iter().find(|&&c| c as usize >= required).unwrap();
            assert_eq!(*before, *after as usize, "GLM Flash selection changed at {rows}");
            assert_ne!(*after, 16);
        }
    }

    #[test]
    fn minimax_native_geometry_keeps_oai_activation() {
        let g = ExpertGeometry::MINIMAX_M3;
        assert_eq!(g.family(), Some("minimax"));
        assert_eq!(g.row_bytes(), 12288);
        assert_eq!(g.slice(6), Some(512));
        assert_eq!(g.swiglu_limit(), Some(7.0));
        assert_eq!(g.activation(), crate::FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: 7.0 });
        assert!(!g.same_shape(&ExpertGeometry::MISTRAL_LARGE4));
        assert_eq!(ExpertGeometry { layers: 61, ..g }.family(), Some("minimax"));
    }

    #[test]
    fn v41_defaults_and_slices() {
        let g = ExpertGeometry::DEEPSEEK_V41;
        assert_eq!(g.row_bytes(), 10240);
        assert_eq!(g.slice(4), Some(576));
        assert_eq!(ExpertGeometry::DEEPSEEK_V4_FLASH.slice(4), Some(512));
        assert_eq!(ExpertGeometry::DEEPSEEK_V4_PRO.slice(6), Some(512));
        assert_eq!(g.slice(5), None);
        assert_eq!(g.key(), "h5120e384k6i2304l40");
        assert_eq!(g.family(), Some("v41"));
        assert_eq!(ExpertGeometry::DEEPSEEK_V4_FLASH.family(), Some("dsv4f"));
        assert_eq!(g.swiglu_limit(), Some(10.0));
        assert_eq!(ExpertGeometry::GLM5.swiglu_limit(), None);
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.family(), Some("mimo"));
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.swiglu_limit(), None);
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.slice(4), Some(512));
        let glm_with_mtp = ExpertGeometry { layers: 79, ..ExpertGeometry::GLM5 };
        assert_eq!(glm_with_mtp.family(), Some("glm"));
        assert_eq!(glm_with_mtp.swiglu_limit(), None);
        assert_eq!(ExpertGeometry::QWEN4.family(), Some("qwen4"));
        assert_eq!(ExpertGeometry::QWEN4.swiglu_limit(), None);
        let kimi = ExpertGeometry::KIMI_K3;
        assert_eq!(kimi.family(), Some("kimik3"));
        assert_eq!(kimi.swiglu_limit(), None);
        assert_eq!(kimi.activation(), crate::FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) });
        assert_eq!(kimi.slice(6), Some(512));
        // Latent rows: BF16 ingress is sized from 3584, not the 7168 residual.
        assert_eq!(kimi.row_bytes(), 7168);
        assert_eq!(kimi.compact_wire_bytes(1, true), Some((336 + 3584 * 2, 4 + 3584 * 2 + 96)));
        assert_eq!(ExpertGeometry::QWEN4.slice(4), Some(160));
        let muse = ExpertGeometry::MUSE_SPARK;
        assert_eq!(muse.family(), Some("muse"));
        assert_eq!(muse.swiglu_limit(), None);
        assert_eq!(muse.activation(), crate::FfnActivation::SiluBf16Product { limit: None });
        // Rows on the wire are the 4096-wide pre-expert stream, not the 8192 residual.
        assert_eq!(muse.row_bytes(), 8192);
        let hy4 = ExpertGeometry::HY4_FLASH;
        assert_eq!(hy4.family(), Some("hy4f"));
        assert_eq!(hy4.swiglu_limit(), Some(10.0));
        assert_eq!(hy4.activation(), crate::FfnActivation::SiluBf16Product { limit: Some(10.0) });
        assert_eq!(hy4.row_bytes(), 3072);
        assert_eq!(hy4.slice(2), Some(768));
        assert_eq!(hy4.slice(3), Some(512));
        assert_eq!(hy4.slice(4), Some(384));
        assert_eq!(hy4.slice(6), Some(256));
    }

    #[test]
    fn ernie55_wire_dims_select_situ_not_the_clamp_fallback() {
        let wire = ExpertGeometry::from_wire_dims(2048, 512, 10, 2048, 43);
        assert_eq!(wire, ExpertGeometry::ERNIE55_FLASH);
        assert_eq!(wire.activation, ExpertActivation::Situ4_25);
        assert_ne!(wire.activation, ExpertActivation::SiluClamp10);
        assert_eq!(wire.swiglu_limit(), None);
        assert_eq!(wire.family(), Some("ernie55f"));
        // The latent stream sizes BF16 ingress, not the 4096 residual.
        assert_eq!(wire.row_bytes(), 4096);
        for (tp, slice) in [(2, 1024), (4, 512), (8, 256)] { assert_eq!(wire.slice(tp), Some(slice)); }
        assert_eq!(Exl3RowPolicy::for_geometry(wire), Exl3RowPolicy::Nearest);
    }

    #[test]
    fn glm5_and_hy4_are_distinct_and_all_family_consts_map_cleanly() {
        use crate::FfnActivation;
        // GLM5 and HY4 share identical (hidden, experts, topk, intermediate, layers)
        // but must never collide in equality, same_shape, family, swiglu_limit, or activation.
        assert_eq!(
            (ExpertGeometry::GLM5.hidden, ExpertGeometry::GLM5.experts, ExpertGeometry::GLM5.topk,
             ExpertGeometry::GLM5.intermediate, ExpertGeometry::GLM5.layers),
            (ExpertGeometry::HY4.hidden, ExpertGeometry::HY4.experts, ExpertGeometry::HY4.topk,
             ExpertGeometry::HY4.intermediate, ExpertGeometry::HY4.layers),
        );
        assert_ne!(ExpertGeometry::GLM5, ExpertGeometry::HY4);
        assert!(!ExpertGeometry::GLM5.same_shape(&ExpertGeometry::HY4));
        assert!(!ExpertGeometry::HY4.same_shape(&ExpertGeometry::GLM5));
        assert_eq!(ExpertGeometry::GLM5.family(), Some("glm"));
        assert_eq!(ExpertGeometry::GLM5.swiglu_limit(), None);
        assert_eq!(ExpertGeometry::GLM5.activation(), FfnActivation::SiluBf16Product { limit: None });
        assert_eq!(ExpertGeometry::HY4.family(), Some("hy4"));
        assert_eq!(ExpertGeometry::HY4.swiglu_limit(), Some(10.0));
        assert_eq!(ExpertGeometry::HY4.activation(), FfnActivation::SiluBf16Product { limit: Some(10.0) });
        // Layer-bound variations preserve family identity without aliasing.
        assert_eq!(ExpertGeometry { layers: 79, ..ExpertGeometry::GLM5 }.family(), Some("glm"));
        assert_eq!(ExpertGeometry { layers: 79, ..ExpertGeometry::HY4 }.family(), Some("hy4"));
        assert!(!ExpertGeometry { layers: 79, ..ExpertGeometry::GLM5 }.same_shape(&ExpertGeometry::HY4));
        assert!(!ExpertGeometry { layers: 79, ..ExpertGeometry::HY4 }.same_shape(&ExpertGeometry::GLM5));

        // Exhaustive check: every existing family const keeps its exact mapping,
        // and no two family consts collide under same_shape().
        let expected: &[(ExpertGeometry, &str, Option<f32>, FfnActivation, bool)] = &[
            (ExpertGeometry::DEEPSEEK_V41, "v41", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::DEEPSEEK_V4_FLASH, "dsv4f", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::DEEPSEEK_V4_PRO, "dsv4p", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::GLM5, "glm", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::MIMO_V2_FLASH, "mimo", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::MIMO_V26_PRO, "mimop", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::GLM5_FLASH, "glmf", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::QWEN4, "qwen4", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::QWEN4_MOE, "qwen4moe", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::KIMI_K3, "kimik3", None, FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) }, false),
            (ExpertGeometry::MISTRAL_LARGE4, "ml4", None, FfnActivation::SiluBf16Product { limit: None }, false),
            (ExpertGeometry::MINIMAX_M3, "minimax", Some(7.0), FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: 7.0 }, false),
            (ExpertGeometry::INKLING2, "inkling2", None, FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) }, false),
            (ExpertGeometry::INKLING2_MINI, "inkling2_mini", None, FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) }, false),
            (ExpertGeometry::STEP5, "step5", Some(7.0), FfnActivation::SiluPostClampFp32Product { limit: 7.0 }, false),
            (ExpertGeometry::MUSE_SPARK, "muse", None, FfnActivation::SiluBf16Product { limit: None }, true),
            (ExpertGeometry::HY4_FLASH, "hy4f", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::HY4, "hy4", Some(10.0), FfnActivation::SiluBf16Product { limit: Some(10.0) }, false),
            (ExpertGeometry::ERNIE55_FLASH, "ernie55f", None, FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) }, false),
            (ExpertGeometry::ERGO, "ergo", None, FfnActivation::Relu2, true),
            (ExpertGeometry::NEMOCHONK_NANO, "nemochonk_nano", Some(16.0), FfnActivation::ClampedRelu2 { limit: 16.0 }, false),
            (ExpertGeometry::NEMOCHONK_FLASH, "nemochonk_flash", Some(16.0), FfnActivation::ClampedRelu2 { limit: 16.0 }, false),
        ];
        for (i, &(g, fam, limit, act, partial)) in expected.iter().enumerate() {
            assert_eq!(g.family(), Some(fam), "family mismatch for {fam}");
            assert_eq!(g.swiglu_limit(), limit, "swiglu_limit mismatch for {fam}");
            assert_eq!(g.activation(), act, "activation mismatch for {fam}");
            assert_eq!(g.partial_replies(), partial, "partial_replies mismatch for {fam}");
            assert_eq!(g.per_expert_output_norm(), partial, "per_expert_output_norm mismatch for {fam}");
            let ungated = matches!(fam, "ergo" | "nemochonk_nano" | "nemochonk_flash");
            assert_eq!(g.activation.is_gated(), !ungated);
            assert_eq!(g.activation.projection_count(), if ungated { 2 } else { 3 });
            assert!(g.same_shape(&g), "self same_shape failed for {fam}");
            for (j, &(other, other_fam, ..)) in expected.iter().enumerate() {
                if i != j {
                    assert!(!g.same_shape(&other), "collision between {fam} and {other_fam}");
                }
            }
        }
        assert_eq!(ExpertGeometry::from_wire_dims(8192, 256, 8, 4096, 64), ExpertGeometry::ERGO);
        assert_eq!(ExpertGeometry::from_wire_dims(768, 512, 10, 4096, 72), ExpertGeometry::NEMOCHONK_NANO);
        assert_eq!(ExpertGeometry::from_wire_dims(1536, 512, 10, 7168, 92), ExpertGeometry::NEMOCHONK_FLASH);
        assert_eq!(SparkIngress::Fp8K32.request_row_bytes(ExpertGeometry::NEMOCHONK_NANO.hidden as usize), 792);
        assert_eq!(SparkIngress::Fp8K32.request_row_bytes(ExpertGeometry::NEMOCHONK_FLASH.hidden as usize), 1584);
        assert_eq!(ExpertGeometry::from_wire_dims(2048, 256, 8, 512, 40), ExpertGeometry::QWEN4_MOE);
        assert_eq!(ExpertGeometry::ERGO.partial_reply_bound(1), Some(8 * 8192 * 2));
    }

    #[test]
    fn ling_geometry_is_keyed_by_class_never_by_dimensions() {
        use super::{ExpertActivation, ExpertGeometry};
        use crate::FfnActivation;
        let once = ExpertGeometry::ling3("once0-v1").unwrap();
        let post = ExpertGeometry::ling3("post10-v1").unwrap();
        assert_eq!((once.hidden, once.experts, once.topk, once.intermediate), (4096, 512, 8, 1280));
        assert_eq!(once.activation(), FfnActivation::SiluFp32Once);
        assert_eq!(once.swiglu_limit(), None);
        assert_eq!(post.activation(), FfnActivation::SiluPostClampFp32Product { limit: 10.0 });
        assert_eq!(post.swiglu_limit(), Some(10.0));
        assert!(!once.same_shape(&post));
        assert_eq!([once, post], [ExpertGeometry::LING33_UNCLAMPED, ExpertGeometry::LING33_CLAMP10]);
        for bad in ["", "once0", "post10", "silu_bf16_product", "post7-v1", "ONCE0-V1"] {
            assert!(ExpertGeometry::ling3(bad).is_err(), "{bad}");
        }
        // Not a family and not an alias of the clamp-10 pre-SiLU families.
        for g in [once, post] {
            assert_eq!(g.family(), None);
            assert_ne!(g.activation, ExpertActivation::SiluClamp10);
            assert!(ExpertGeometry::FAMILIES.iter().all(|(f, _)| !g.same_shape(f)));
        }
    }

    #[test]
    fn native_expert_hidden_sizes_match_the_cuda_switch_and_cover_every_family() {
        use super::*;
        // The native helpers fail at library load (a Spark worker's first
        // step) for an unlisted width; CPU tests only load stub libraries.
        let cuh = include_str!("../../../../native/shared/cuda/expert_hidden.cuh");
        let cases: Vec<u32> = cuh.lines().filter_map(|line| line.trim().strip_prefix("CUTEAFD_HIDDEN_CASE("))
            .map(|case| case.split(',').next().unwrap().trim().parse().unwrap()).collect();
        assert_eq!(cases, NATIVE_EXPERT_HIDDEN_SIZES, "expert_hidden.cuh and NATIVE_EXPERT_HIDDEN_SIZES differ");
        assert!(NATIVE_EXPERT_HIDDEN_SIZES.windows(2).all(|pair| pair[0] < pair[1]), "keep the list ascending");
        for (geometry, family) in ExpertGeometry::FAMILIES {
            assert!(NATIVE_EXPERT_HIDDEN_SIZES.contains(&geometry.hidden),
                "{family} hidden {} has no native expert helper instantiation", geometry.hidden);
        }
    }

    #[test]
    fn nvfp4_ingress_sizes_exact_wire_rows_everywhere() {
        use super::*;
        assert_eq!(nvfp4_wire_row_bytes(6144), 3472);
        assert_eq!(nvfp4_wire_row_bytes(4608), 2608);
        assert_eq!(SparkIngress::Nvfp4.request_row_bytes(6144) % 16, 0);
        let geometry = ExpertGeometry::MINIMAX_M3;
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 3, slot_bytes: 1, alignment: 4096 };
        for capacity in [1, 16, 1024, 4096] {
            let at = |ingress| SparkEndpoint { capacity, ingress, ring_depth: None, partial_reply_bytes: None };
            let (bf16, response) = at(SparkIngress::Bf16).wire_bytes(geometry).unwrap();
            let (nvfp4, same) = at(SparkIngress::Nvfp4).wire_bytes(geometry).unwrap();
            assert_eq!(response, same, "replies keep their format");
            assert_eq!(bf16 - nvfp4, capacity as usize * (12288 - 3472));
            assert_eq!(geometry.compact_wire_bytes_for(capacity, 3472).unwrap().0, nvfp4);
            assert!(at(SparkIngress::Nvfp4).ring_bytes(geometry, rings).unwrap()
                <= at(SparkIngress::Bf16).ring_bytes(geometry, rings).unwrap());
        }
    }

    #[test]
    fn mxfp4_spark_package_metadata_covers_registered_families_without_string_guessing() {
        use super::*;
        assert_eq!(ExpertGeometry::by_package_family("mimof"), Some(ExpertGeometry::MIMO_V2_FLASH));
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.spark_package_family(false), Some("mimo"));
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.spark_package_family(true), Some("mimof"));
        assert_eq!(ExpertGeometry::MIMO_V2_FLASH.mxfp4_spark_package(), Mxfp4SparkPackage::LegacyFp8WidenedBf16);
        assert_eq!(ExpertGeometry::MIMO_V26_PRO.spark_package_family(true), Some("mimop"));
        assert_eq!(ExpertGeometry::MIMO_V26_PRO.mxfp4_spark_package(), Mxfp4SparkPackage::LegacyFp8WidenedBf16);
        assert_eq!(ExpertGeometry::MIMO_V26_PRO.mxfp4_spark_package().recipe_format(), "fp8");
        assert_eq!(ExpertGeometry::MIMO_V26_PRO.mxfp4_spark_package().segment_min_rows(), 641);
        assert!(!ExpertGeometry::MIMO_V26_PRO.mxfp4_spark_package().uses_mxfp8_stream_activations());

        for (geom, expected_family) in [
            (ExpertGeometry::NEMOCHONK_NANO, "nemochonk_nano"),
            (ExpertGeometry::NEMOCHONK_FLASH, "nemochonk_flash"),
        ] {
            assert_eq!(ExpertGeometry::by_package_family(expected_family), Some(geom));
            assert_eq!(geom.spark_package_family(true), Some(expected_family));
            let pkg = geom.mxfp4_spark_package();
            assert_eq!(pkg, Mxfp4SparkPackage::W4a8Mxfp8Stream);
            assert_eq!(pkg.recipe_format(), "mxfp4");
            assert_eq!(pkg.segment_min_rows(), 1);
            assert!(pkg.uses_mxfp8_stream_activations());
        }

        for (geom, expected_family) in [
            (ExpertGeometry::ERGO, "ergo"),
            (ExpertGeometry::DEEPSEEK_V41, "v41"),
            (ExpertGeometry::DEEPSEEK_V4_FLASH, "dsv4f"),
            (ExpertGeometry::DEEPSEEK_V4_PRO, "dsv4p"),
        ] {
            assert_eq!(ExpertGeometry::by_package_family(expected_family), Some(geom));
            assert_eq!(geom.spark_package_family(true), Some(expected_family));
            let pkg = geom.mxfp4_spark_package();
            assert_eq!(pkg, Mxfp4SparkPackage::NativeWidenedBf16);
            assert_eq!(pkg.recipe_format(), "mxfp4");
            assert_eq!(pkg.segment_min_rows(), 641);
            assert!(!pkg.uses_mxfp8_stream_activations());
        }
        assert_eq!(ExpertGeometry::by_package_family("unknown"), None);
    }

    #[test]
    fn route_staging_size_matches_expected_alignment_and_rejects_invalid() {
        use super::{RouteStagingError, RouteStagingSize};
        for topk in [7u64, 8] {
            for rows in [1u64, 2, 3, 4, 8, 63, 64] {
                let row_bytes = 7168 + 7168 / 32;
                let unmasked = RouteStagingSize::compute(rows, topk, row_bytes, false).unwrap();
                let masked = RouteStagingSize::compute(rows, topk, row_bytes, true).unwrap();
                assert_eq!(unmasked.route_bytes, rows * topk * 4);
                assert_eq!(unmasked.mask_bytes, 0);
                assert_eq!(unmasked.mask_pad_bytes, 0);
                assert_eq!(unmasked.route_meta_bytes(), 8 * rows * topk);
                assert_eq!(unmasked.route_meta_bytes() % 8, 0);
                assert_eq!(unmasked.bytes, unmasked.route_meta_bytes() + rows * row_bytes);

                let mask_end = 2 * masked.route_bytes + rows * 4;
                assert_eq!(masked.mask_bytes, rows * 4);
                assert_eq!(masked.route_meta_bytes(), mask_end.next_multiple_of(16));
                assert_eq!(masked.route_meta_bytes() % 16, 0);
                assert_eq!(masked.mask_pad_bytes, masked.route_meta_bytes() - mask_end);
                assert_eq!(masked.bytes, masked.route_meta_bytes() + rows * row_bytes);
                assert_eq!(masked.bytes % 16, 0);
            }
        }
        for masked in [false, true] {
            assert!(matches!(
                RouteStagingSize::compute(0, 8, 16, masked),
                Err(RouteStagingError::Zero("rows"))
            ));
            assert!(matches!(
                RouteStagingSize::compute(1, 0, 16, masked),
                Err(RouteStagingError::Zero("top-k"))
            ));
            assert!(matches!(
                RouteStagingSize::compute(1, 8, 0, masked),
                Err(RouteStagingError::Zero("wire row bytes"))
            ));
            assert!(matches!(
                RouteStagingSize::compute(u64::MAX, 8, 16, masked),
                Err(RouteStagingError::ProtocolOverflow(_))
            ));
            assert!(matches!(
                RouteStagingSize::compute(u32::MAX as u64, 2, 16, masked),
                Err(RouteStagingError::ProtocolOverflow(_))
            ));
            assert!(matches!(
                RouteStagingSize::compute(1, 8, u64::MAX & !15, masked),
                Err(RouteStagingError::ArithmeticOverflow(_))
            ));
        }
        // Masked staging requires 16-byte-aligned wire rows so sm_copy_regions stays vectorized
        // (e.g. FP8-K32 `hidden + hidden/32` is 16B-aligned iff `hidden % 512 == 0`).
        for bad_row_bytes in [1u64, 4, 8, 15, 24, 40, 768 + 768 / 32] {
            assert!(RouteStagingSize::compute(1, 8, bad_row_bytes, false).is_ok());
            assert_eq!(
                RouteStagingSize::compute(1, 8, bad_row_bytes, true),
                Err(RouteStagingError::UnalignedWireRowBytes(bad_row_bytes))
            );
        }
        // Verify compact_wire_bytes_for strictly exceeds masked staging across all production geometries.
        for geom in [
            ExpertGeometry::GLM5_FLASH,
            ExpertGeometry::GLM5,
            ExpertGeometry::DEEPSEEK_V41,
            ExpertGeometry::DEEPSEEK_V4_PRO,
            ExpertGeometry::KIMI_K3,
        ] {
            for ingress in [SparkIngress::Fp8K32, SparkIngress::Bf16] {
                let row_bytes = ingress.request_row_bytes(geom.hidden as usize);
                if row_bytes % 16 != 0 {
                    continue;
                }
                for rows in [1u32, 4, 8, 32, 64, 128, 2752] {
                    let masked = RouteStagingSize::compute(
                        u64::from(rows),
                        u64::from(geom.topk),
                        row_bytes as u64,
                        true,
                    )
                    .unwrap();
                    let (wire, _) = geom.compact_wire_bytes_for(rows, row_bytes).unwrap();
                    assert!(
                        (wire as u64) > masked.bytes.max(256),
                        "{:?} {:?} rows={rows}: compact_wire ({wire}) must exceed masked staging ({})",
                        geom.key(),
                        ingress,
                        masked.bytes
                    );
                }
            }
        }
    }
}
