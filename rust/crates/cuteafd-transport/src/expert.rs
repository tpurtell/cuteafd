//! Complete native backbone batches carried by revision-3 frames.
//! Rank replies use the request's compact BF16 or per-expert region contract.
use crate::{
    EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM,
    ExpertProtocolV2RequestView, ExpertProtocolV2ResponseHeader, ExpertProtocolV2ResponseRef,
    ExpertProtocolV2ResponseView, ExpertProtocolV2Status, ExpertV2Dtype,
};
use anyhow::{Context, Result, ensure};

pub use crate::protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;

mod chunks;
pub use chunks::V41Tp4ChunkReceiver;
mod roce;
pub use roce::{SparkExpertPending, SparkExpertWave, SparkExperts, WaveReceipt};
mod tcp;
pub use tcp::{V41Tp4Pending, V41Tp4Tcp};
mod topology;
pub use topology::{SparkTopology, V41_ROUTED_EXPERTS};

pub const V41_HIDDEN: u32 = 5120;
pub const V41_BACKBONE_TOPK: u32 = 6;
pub const V41_PARTIAL_ROW_BYTES: u32 = V41_HIDDEN * 2;

/// Per-endpoint ceiling for native frames, including indexed BF16 rank partials.
/// Each peer carries one rank plane; rank count multiplies retained intake/rings,
/// never this frame bound. Keep the ordinary transport default as the floor.
pub fn native_frame_budget(geometry: cuteafd_core::ExpertGeometry, capacity: u32) -> Result<usize> {
    geometry.native_frame_budget(capacity).context("invalid native frame capacity or geometry")
}

fn validate_frame_budget(capacity: u32, max_frame_bytes: usize) -> Result<()> {
    let geometry = cuteafd_core::expert_geometry();
    let minimum = cuteafd_core::expert_geometry::expert_request_payload_offset(
        crate::protocol_v2::EXPERT_PROTOCOL_V2_REQUEST_DEBUG_HEADER_LEN,
        crate::EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
        geometry.topk as usize * crate::EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN)
        .context("native frame prefix overflow")? + geometry.hidden as usize * 2;
    let minimum = if geometry.fp32_combined_reply() {
        let (incoming, reply) = geometry.compact_wire_bytes(capacity, true).context("native FP32 frame geometry")?;
        minimum.max(incoming).max(reply)
    } else { minimum };
    let maximum = native_frame_budget(geometry, capacity)?;
    ensure!((minimum..=maximum).contains(&max_frame_bytes),
        "invalid native frame budget {max_frame_bytes}: expected {minimum}..={maximum} for capacity {capacity}");
    Ok(())
}

/// The Spark world a coordinator or worker is launched for: every rank
/// receives the same canonical request and returns its tensor-parallel plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkWorld {
    topology: SparkTopology,
}

impl SparkWorld {
    pub fn canonical(ranks: usize) -> Result<Self> {
        let tp = u8::try_from(ranks).context("Spark rank count exceeds topology range")?;
        let topology = SparkTopology::new(tp)?;
        ensure!(topology.world_size() <= cuteafd_core::MAX_SPARK_WORLD, "Spark world exceeds physical rank ceiling");
        Ok(Self { topology })
    }

    pub const fn topology(self) -> SparkTopology {
        self.topology
    }

    /// The canonical device producer supports TP4 and TP6 rank planes.
    pub fn supports_device_exchange(self) -> bool {
        matches!(self.topology.tp(), 4 | 6)
    }
}

const COMPRESSED_REPLY_FLAGS: u32 = crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32
    | crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3;
/// The reply agreement a response echoes from its request.
const REPLY_FLAGS: u32 = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
    | crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES
    | crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE
    | crate::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES
    | COMPRESSED_REPLY_FLAGS;

fn combined_output_dtype(flags: u32) -> ExpertV2Dtype {
    if cuteafd_core::expert_geometry().fp32_combined_reply() { ExpertV2Dtype::F32 }
    else if flags & crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3 != 0 {
        ExpertV2Dtype::Nvfp4E2m1Fp8E4m3
    } else if flags & crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32 != 0 {
        ExpertV2Dtype::Fp8E4m3Ue8m0K32
    } else { ExpertV2Dtype::Bf16 }
}

// Shared by wire parsing on workers and validation of owned coordinator requests.
fn validate_canonical_body(
    header: &crate::ExpertProtocolV2RequestHeader,
    max_rows: u32,
    row_at: impl Fn(usize) -> Result<crate::ExpertProtocolV2RowDescriptor>,
    row_mask_at: impl Fn(usize) -> Result<u32>,
    mut route_at: impl FnMut(usize) -> Result<crate::ExpertProtocolV2RouteEntry>,
) -> Result<()> {
    ensure!(
        header.row_count > 0 && header.row_count <= max_rows,
        "native batch exceeds admitted row capacity"
    );
    let geometry = cuteafd_core::expert_geometry();
    ensure!(
        header.layer_id < geometry.layers,
        "native backbone layer out of range"
    );
    ensure!(
        header.hidden_dim == cuteafd_core::expert_geometry().hidden
            && matches!(header.hidden_dtype,
                ExpertV2Dtype::Bf16 | ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax)
            && header.hidden_row_stride_bytes as usize
                == header
                    .hidden_dtype
                    .row_bytes(cuteafd_core::expert_geometry().hidden as usize)?,
        "native backbone input dtype or contiguous row geometry differs from its wire contract"
    );
    ensure!(
        header.route_count
            == header
                .row_count
                .checked_mul(geometry.topk)
                .context("route count overflow")?,
        "native backbone needs top-k routes per token"
    );
    let masked = header.flags & crate::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0;
    for row_index in 0..header.row_count {
        let row = row_at(row_index as usize)?;
        ensure!(
            row.route_offset == row_index * geometry.topk && row.route_count == geometry.topk,
            "noncanonical native row route span"
        );
        let topk = geometry.topk as usize;
        ensure!(
            topk <= 16,
            "native backbone supports at most 16 routes per token"
        );
        let mask = row_mask_at(row_index as usize)?;
        crate::protocol_v2::validate_row_route_mask(row_index as usize, geometry.topk, masked, mask)?;
        let mut ids = [u32::MAX; 16];
        for slot in 0..topk {
            let route = route_at(row_index as usize * topk + slot)?;
            ensure!(
                route.row_index == row_index && route.expert_id < geometry.experts,
                "invalid native expert route"
            );
            ensure!(
                route.gate_weight.is_finite() && route.gate_weight >= 0.0,
                "invalid native FP32 routing weight"
            );
            ensure!(
                !ids[..slot].contains(&route.expert_id),
                "duplicate native expert route in one row"
            );
            ids[slot] = route.expert_id;
        }
    }
    Ok(())
}

fn validate_reply_agreement(geometry: cuteafd_core::ExpertGeometry, ingress: ExpertV2Dtype, flags: u32) -> Result<()> {
    let response = flags & (EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
        | crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES);
    ensure!(matches!(response, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
        | crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES),
        "native request requires exactly one compact BF16 or per-expert partial response agreement");
    let reference = flags & crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE;
    ensure!(reference == 0 || response == crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES,
        "a partial reference needs per-expert partial replies");
    let masked = flags & crate::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
    let unexpected = flags
        & !(EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM
            | response
            | reference
            | masked
            | COMPRESSED_REPLY_FLAGS);
    ensure!(unexpected == 0, "native complete batches cannot use legacy reduction/compression or stream flags \
        (0x{unexpected:08x})");
    ensure!(geometry.partial_replies()
        == (response == crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES),
        "native response agreement differs from the worker geometry");
    if geometry.fp32_combined_reply() {
        ensure!(ingress == ExpertV2Dtype::Bf16 && flags &
            (COMPRESSED_REPLY_FLAGS | EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM) == 0,
            "native FP32 replies require BF16 ingress and a whole uncompressed mapped response");
    }
    Ok(())
}

fn validate_canonical(
    header: &crate::ExpertProtocolV2RequestHeader,
    max_rows: u32,
    row_at: impl Fn(usize) -> Result<crate::ExpertProtocolV2RowDescriptor>,
    row_mask_at: impl Fn(usize) -> Result<u32>,
    route_at: impl FnMut(usize) -> Result<crate::ExpertProtocolV2RouteEntry>,
) -> Result<()> {
    validate_reply_agreement(cuteafd_core::expert_geometry(), header.hidden_dtype, header.flags)?;
    validate_canonical_body(header, max_rows, row_at, row_mask_at, route_at)
}

/// Validated canonical row-major routing; the same request must reach every TP rank.
pub struct BackboneRequest<'a> {
    view: ExpertProtocolV2RequestView<'a>,
}
impl<'a> BackboneRequest<'a> {
    pub fn parse(frame: &'a [u8], max_rows: u32) -> Result<Self> {
        let view = ExpertProtocolV2RequestView::parse(frame)?;
        validate_canonical(
            &view.header,
            max_rows,
            |i| view.row(i),
            |i| view.row_route_mask(i),
            |i| view.route(i),
        )?;
        Ok(Self { view })
    }
    /// Check a locally owned request using the worker's canonical contract,
    /// without serializing or copying its activation payload.
    pub fn validate_owned(request: &crate::ExpertProtocolV2Request, max_rows: u32) -> Result<()> {
        request.validate()?;
        validate_canonical(
            &request.header,
            max_rows,
            |i| Ok(request.rows[i].clone()),
            |i| Ok(request.route_masks.as_ref().map_or(0, |masks| masks[i])),
            |i| Ok(request.routes[i].clone()),
        )
    }
    /// Protocol correlation identity shared by all ranks of this exchange.
    pub fn request_id(&self) -> u64 {
        self.view.header.request_id
    }
    pub fn rows(&self) -> u32 {
        self.view.header.row_count
    }
    pub fn layer(&self) -> u32 {
        self.view.header.layer_id
    }
    /// Require the representation advertised by the bound native kernel before
    /// copying bytes into its input allocation. Wire parsing alone cannot do this.
    pub fn require_input_dtype(&self, native_dtype: u32) -> Result<()> {
        ensure!(
            self.view.header.hidden_dtype as u32 == native_dtype,
            "request input representation does not match native expert kernel"
        );
        Ok(())
    }
    pub fn hidden(&self) -> &'a [u8] {
        self.view.hidden_payload()
    }
    /// The representation of the hidden rows (the endpoint's ingress dtype).
    pub fn input_dtype(&self) -> ExpertV2Dtype {
        self.view.header.hidden_dtype
    }
    pub fn output_dtype(&self) -> ExpertV2Dtype {
        combined_output_dtype(self.view.header.flags)
    }
    pub fn output_row_bytes(&self) -> Result<u32> {
        u32::try_from(
            self.output_dtype()
                .row_bytes(cuteafd_core::expert_geometry().hidden as usize)?,
        )
        .context("native output row bytes overflow")
    }
    pub fn plane_bytes(&self) -> Result<usize> {
        if let Some(plan) = self.view.partial_plan()? {
            let geometry = cuteafd_core::expert_geometry();
            return Ok(plan.layout_with(geometry.topk as usize, geometry.hidden as usize, self.partial_reference())?.total);
        }
        (self.rows() as usize)
            .checked_mul(self.output_row_bytes()? as usize)
            .context("route plane byte overflow")
    }
    /// The request's partial-reply regions (the worker writes each row's partials
    /// into the region its descriptor names), when the request asks for them.
    pub fn partial_plan(&self) -> Result<Option<crate::PartialReplyPlan>> {
        self.view.partial_plan()
    }
    /// Referenced partial replies (`EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE`).
    pub fn partial_reference(&self) -> bool {
        self.view.partial_reference()
    }
    /// Masked per-row cold routes (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`).
    pub fn masked_routes(&self) -> bool {
        self.view.masked_routes()
    }
    /// Row `row`'s cold-route mask (byte +36; 0 when unmasked).
    pub fn row_route_mask(&self, row: usize) -> Result<u32> {
        self.view.row_route_mask(row)
    }
    /// Fill caller-owned GPU-upload arrays without reordering or rounding routes.
    /// Masking is explicitly gated on `EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`:
    /// - `flag == 0, +36 == 0`: executes ALL canonical routes untouched.
    /// - `flag == 1, +36 == mask`: executes only slots with bit `k == 1`; overwrites
    ///   masked slots (`bit k == 0`, including `+36 == 0`) with `ids = -1, weights = 0.0`.
    pub fn copy_routes_into(&self, ids: &mut [i32], weights: &mut [f32]) -> Result<()> {
        let count = self.view.header.route_count as usize;
        ensure!(
            ids.len() >= count && weights.len() >= count,
            "native routing buffers are too short"
        );
        let masked = self.view.masked_routes();
        let topk = cuteafd_core::expert_geometry().topk as usize;
        let rows = self.view.header.row_count as usize;
        ensure!(
            rows.checked_mul(topk) == Some(count),
            "native route count disagrees with canonical rows * topk"
        );
        for row in 0..rows {
            let mask = if masked { self.view.row_route_mask(row)? } else { 0 };
            for slot in 0..topk {
                let index = row * topk + slot;
                let route = self.view.route(index)?;
                if masked && ((mask >> slot) & 1 == 0) {
                    ids[index] = -1;
                    weights[index] = 0.0;
                } else {
                    ids[index] = route.expert_id as i32;
                    weights[index] = route.gate_weight;
                }
            }
        }
        Ok(())
    }
    fn response_header(&self, executor_id: u64) -> Result<ExpertProtocolV2ResponseHeader> {
        ensure!(
            executor_id != 0,
            "native response needs an executor identity"
        );
        let header = &self.view.header;
        Ok(ExpertProtocolV2ResponseHeader {
            request_id: header.request_id,
            placement_version: header.placement_version,
            layer_id: header.layer_id,
            row_count: self.rows(),
            output_dim: cuteafd_core::expert_geometry().hidden,
            output_dtype: self.output_dtype(),
            // Partial replies carry two regions, not rows: stride 0.
            output_row_stride_bytes: if self.view.partial_replies() { 0 } else { self.output_row_bytes()? },
            output_payload_bytes: self.plane_bytes()? as u64,
            status: ExpertProtocolV2Status::Ok,
            flags: header.flags,
            executor_id,
            pace: None,
        })
    }
    pub fn response_device(
        &self,
        executor_id: u64,
        output: cuteafd_ffi::CuteafdDeviceBuffer,
    ) -> Result<crate::ExpertProtocolV2DeviceResponseRef<'static>> {
        let response = crate::ExpertProtocolV2DeviceResponseRef {
            header: self.response_header(executor_id)?,
            row_indices: None,
            partial_output_payload: output,
        };
        response.validate()?;
        Ok(response)
    }
    pub fn permits_device_response(&self) -> bool {
        self.view.header.flags & EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM == 0
    }
    pub fn response<'p>(
        &self,
        executor_id: u64,
        partials: &'p [u8],
    ) -> Result<ExpertProtocolV2ResponseRef<'p>> {
        ensure!(
            executor_id != 0,
            "native response needs an executor identity"
        );
        ensure!(
            partials.len() == self.plane_bytes()?,
            "native route plane extent mismatch"
        );
        let response = ExpertProtocolV2ResponseRef {
            header: self.response_header(executor_id)?,
            row_indices: None,
            partial_output_payload: partials,
        };
        response.validate()?;
        Ok(response)
    }
}

// Fixed-size rank identities keep per-wave validation allocation-free.
struct V41Executors {
    ids: [u64; cuteafd_core::MAX_SPARK_WORLD],
    len: usize,
}
impl V41Executors {
    fn new(executors: &[u64]) -> Result<Self> {
        ensure!(
            (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&executors.len()),
            "native TP/EP requires 1..=8 executors, got {}",
            executors.len()
        );
        let mut ids = [0; cuteafd_core::MAX_SPARK_WORLD];
        ids[..executors.len()].copy_from_slice(executors);
        Ok(Self {
            ids,
            len: executors.len(),
        })
    }
    fn as_slice(&self) -> &[u64] {
        &self.ids[..self.len]
    }
    fn len(&self) -> usize {
        self.len
    }
}

/// Collects complete native rank planes in rank order, independently of arrival
/// order, for every validated world size (1..=8). Payloads are borrowed;
/// keep their frame storage alive until GPU copies finish. Request IDs must
/// uniquely identify in-flight waves within a placement version.
pub struct V41Tp4Planes<'a> {
    request_id: u64,
    placement_version: u64,
    layer: u32,
    rows: u32,
    executors: V41Executors,
    partial_flag: u32,
    output_dtype: ExpertV2Dtype,
    output_row_bytes: u32,
    partial_payload_bytes: Option<u64>,
    planes: [Option<&'a [u8]>; cuteafd_core::MAX_SPARK_WORLD],
}
impl<'a> V41Tp4Planes<'a> {
    pub fn new(request: &BackboneRequest<'_>, executors: [u64; 4]) -> Result<Self> {
        Self::new_ranks(request, &executors)
    }
    /// Generic constructor for the validated physical rank counts 1..=8.
    pub fn new_ranks(request: &BackboneRequest<'_>, executors: &[u64]) -> Result<Self> {
        let mut identity = Self::from_header_ranks(&request.view.header, executors)?;
        identity.set_partial_plan(request.partial_plan()?.as_ref())?;
        Ok(identity)
    }
    fn set_partial_plan(&mut self, plan: Option<&crate::PartialReplyPlan>) -> Result<()> {
        let declared = self.partial_flag & crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES != 0;
        let reference = self.partial_flag & crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE != 0;
        ensure!(declared == plan.is_some(), "native response flag and partial plan disagree");
        if let Some(plan) = plan {
            plan.validate(self.rows as usize)?;
            let geometry = cuteafd_core::expert_geometry();
            self.partial_payload_bytes = Some(u64::try_from(
                plan.layout_with(geometry.topk as usize, geometry.hidden as usize, reference)?.total)?);
            self.output_row_bytes = 0;
        }
        Ok(())
    }
    fn check_frame_budget(&self, max_frame_bytes: usize, header_bytes: usize) -> Result<()> {
        let payload = match self.partial_payload_bytes {
            Some(bytes) => usize::try_from(bytes)?,
            None => self.output_row_bytes as usize + 4,
        };
        ensure!(header_bytes.checked_add(payload).is_some_and(|bytes| bytes <= max_frame_bytes),
            "response frame cannot fit the declared rank payload");
        Ok(())
    }
    fn from_header_ranks(
        h: &crate::ExpertProtocolV2RequestHeader,
        executors: &[u64],
    ) -> Result<Self> {
        ensure!(
            (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&executors.len()),
            "native TP/EP requires 1..=8 executors"
        );
        for (rank, id) in executors.iter().enumerate() {
            ensure!(
                *id != 0 && !executors[..rank].contains(id),
                "native TP requires distinct nonzero executor identities"
            );
        }
        Ok(Self {
            request_id: h.request_id,
            placement_version: h.placement_version,
            layer: h.layer_id,
            rows: h.row_count,
            executors: V41Executors::new(executors)?,
            partial_flag: h.flags & REPLY_FLAGS,
            output_dtype: combined_output_dtype(h.flags),
            output_row_bytes: u32::try_from(combined_output_dtype(h.flags)
                .row_bytes(cuteafd_core::expert_geometry().hidden as usize)?)?,
            partial_payload_bytes: None,
            planes: [None; cuteafd_core::MAX_SPARK_WORLD],
        })
    }
    /// Rejections leave the collection unchanged.
    pub fn insert(&mut self, frame: &'a [u8]) -> Result<usize> {
        let response = ExpertProtocolV2ResponseView::parse(frame)?;
        let h = &response.header;
        let rank = self.response_rank(h)?;
        ensure!(
            h.flags & !(EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM | self.partial_flag) == 0,
            "native route planes must be complete and unindexed"
        );
        ensure!(
            h.row_count == self.rows,
            "native TP route plane row count mismatch"
        );
        ensure!(self.planes[rank].is_none(), "duplicate native TP response");
        self.planes[rank] = Some(response.partial_output_payload());
        Ok(rank)
    }
    fn response_rank(&self, h: &ExpertProtocolV2ResponseHeader) -> Result<usize> {
        ensure!(
            h.flags & REPLY_FLAGS == self.partial_flag,
            "native response partial domain differs from request agreement"
        );
        ensure!(
            h.request_id == self.request_id
                && h.placement_version == self.placement_version
                && h.layer_id == self.layer,
            "stale or mismatched native TP response"
        );
        h.ensure_success(self.rows)?;
        ensure!(
            h.output_dim == cuteafd_core::expert_geometry().hidden
                && h.output_dtype == self.output_dtype
                && h.output_row_stride_bytes == self.output_row_bytes,
            "native TP route plane geometry mismatch"
        );
        if let Some(bytes) = self.partial_payload_bytes {
            ensure!(h.row_count == self.rows && h.output_payload_bytes == bytes
                && h.flags & !(self.partial_flag | EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM) == 0,
                "per-expert partial response must match the whole declared rank payload");
        }
        self.executors
            .as_slice()
            .iter()
            .position(|id| *id == h.executor_id)
            .context("unknown native TP executor")
    }
    /// Physical ranks represented by this collection.
    pub fn world_size(&self) -> usize {
        self.executors.len()
    }
    pub fn complete(&self) -> bool {
        self.planes[..self.executors.len()]
            .iter()
            .all(Option::is_some)
    }
    /// Legacy four-plane accessor. Worlds 2, 3 and 6 use [`Self::plane`].
    pub fn planes(&self) -> Result<[&'a [u8]; 4]> {
        ensure!(
            self.world_size() == 4,
            "four-plane accessor requires exactly four executors"
        );
        ensure!(self.complete(), "native TP response set is incomplete");
        Ok([
            self.planes[0].expect("complete native TP rank plane"),
            self.planes[1].expect("complete native TP rank plane"),
            self.planes[2].expect("complete native TP rank plane"),
            self.planes[3].expect("complete native TP rank plane"),
        ])
    }
    /// One complete rank plane, for any validated world size.
    pub fn plane(&self, rank: usize) -> Result<&'a [u8]> {
        ensure!(rank < self.world_size(), "native TP rank out of range");
        self.planes[rank].context("native TP rank plane is not complete")
    }
}

#[cfg(test)]
mod tcp_tests;

#[cfg(test)]
pub(crate) fn test_request(rows: u32) -> crate::ExpertProtocolV2Request { tests::request(rows) }

#[cfg(test)]
mod tests {

    #[test]
    fn ernie_rejects_compression_regions_checksum_and_non_bf16_ingress() {
        let geometry = cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
        let native = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        assert!(validate_reply_agreement(geometry, ExpertV2Dtype::Bf16, native).is_ok());
        for flags in [crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES, EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM,
            crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32,
            crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3] {
            assert!(validate_reply_agreement(geometry, ExpertV2Dtype::Bf16, native | flags).is_err());
        }
        for ingress in [ExpertV2Dtype::F32, ExpertV2Dtype::Fp8E4m3Ue8m0K32] {
            assert!(validate_reply_agreement(geometry, ingress, native).is_err());
        }
    }
    use super::*;
    use crate::{
        EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2SourceKind,
    };
    #[test]
    fn native_frame_budget_tracks_capacity_and_one_rank_plane() -> Result<()> {
        for geometry in [cuteafd_core::ExpertGeometry::GLM5, cuteafd_core::ExpertGeometry::DEEPSEEK_V41] {
            for capacity in [1, 64, 4096] {
                let rows = capacity as usize;
                let indexed_reply = 128 + rows * (geometry.hidden as usize * 2 + 4);
                let request = cuteafd_core::expert_geometry::expert_request_payload_offset(128, rows * 40,
                    rows * geometry.topk as usize * 12).unwrap() + rows * geometry.hidden as usize * 2;
                let budget = native_frame_budget(geometry, capacity)?;
                assert_eq!(budget, indexed_reply.max(request).max(crate::DEFAULT_MAX_FRAME_BYTES));
                let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity,
                    ingress: cuteafd_core::SparkIngress::Bf16, partial_reply_bytes: None };
                let (input, output) = endpoint.wire_bytes(geometry).unwrap();
                assert_eq!(output + 32, indexed_reply);
                assert!(input + 32 <= budget && output + 32 <= budget);
                // Rank aggregation belongs to retained storage, not a peer frame.
                for ranks in [1, 4, 6] {
                    assert_eq!(rows * geometry.hidden as usize * 2 * ranks,
                        (output - 96 - rows * 4) * ranks);
                }
            }
        }
        assert_eq!(native_frame_budget(cuteafd_core::ExpertGeometry::GLM5, 4096)?, 64 << 20);
        for capacity in [0, 4097, u32::MAX] {
            assert!(native_frame_budget(cuteafd_core::ExpertGeometry::GLM5, capacity).is_err());
        }
        assert_eq!(crate::TcpTransportConfig::default().max_frame_bytes, 64 << 20);
        // Partial-reply geometry: the budget admits one unchunked SEND of every
        // routed BF16 record (the endpoint seals the exact worst mix below it).
        let muse = cuteafd_core::ExpertGeometry::MUSE_SPARK;
        assert_eq!(native_frame_budget(muse, 2752)?, 2752 * 8 * 8192 + 128);
        assert_eq!(native_frame_budget(muse, 64)?, 64 << 20);
        Ok(())
    }

    #[test]
    fn native_frame_budget_constructor_boundaries_match_tcp_and_roce() -> Result<()> {
        const CHILD: &str = "CUTEAFD_TEST_FRAME_GEOMETRY";
        let Ok(family) = std::env::var(CHILD) else {
            // Geometry is process-wide; isolate both real constructor arms.
            for family in ["glm", "v41"] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", "expert::tests::native_frame_budget_constructor_boundaries_match_tcp_and_roce", "--nocapture"])
                    .env(CHILD, family).output()?;
                ensure!(output.status.success(), "{family} constructor boundary child failed; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            }
            return Ok(());
        };
        let geometry = if family == "glm" { cuteafd_core::ExpertGeometry::GLM5 }
            else { cuteafd_core::ExpertGeometry::DEEPSEEK_V41 };
        cuteafd_core::set_expert_geometry(geometry).unwrap();
        for capacity in [1, 64, 4096] {
            let maximum = native_frame_budget(geometry, capacity)?;
            let minimum = cuteafd_core::expert_geometry::expert_request_payload_offset(128, 40,
                geometry.topk as usize * 12).unwrap() + geometry.hidden as usize * 2;
            for ranks in [1, 4, 6] {
                let peers = (0..ranks).map(|rank| format!("127.0.0.1:{}", 19441 + rank).parse())
                    .collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
                for (bytes, valid) in [(minimum - 1, false), (minimum, true),
                    (crate::DEFAULT_MAX_FRAME_BYTES, true), (maximum, true), (maximum + 1, false)] {
                    let config = crate::TcpTransportConfig { max_frame_bytes: bytes,
                        ..crate::TcpTransportConfig::default() };
                    let world = SparkWorld::canonical(ranks)?;
                    assert_eq!(SparkExperts::new_world(world, &peers, capacity, config.clone(), 0).is_ok(), valid,
                        "RoCE capacity={capacity} ranks={ranks} frame={bytes}");
                    assert_eq!(V41Tp4Tcp::new_world(world, &peers, capacity, config).is_ok(), valid,
                        "TCP capacity={capacity} ranks={ranks} frame={bytes}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn declared_worlds_cover_one_through_eight_ranks() -> Result<()> {
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            let world = SparkWorld::canonical(ranks)?;
            assert_eq!(world.topology().world_size(), ranks);
            assert_eq!(world.supports_device_exchange(), matches!(ranks, 4 | 6));
        }
        for ranks in [0, 9, usize::MAX] {
            assert!(SparkWorld::canonical(ranks).is_err(), "TP{ranks}");
        }
        assert_eq!(SparkWorld::canonical(4)?.topology().executor_ids(), [1, 2, 3, 4]);
        assert_eq!(SparkWorld::canonical(6)?.topology().executor_ids(), [27, 28, 29, 30, 31, 32]);
        Ok(())
    }

    #[test]
    fn spark_executor_namespaces_reject_other_world_responses() -> Result<()> {
        let tp4 = [0, 1, 2, 3].map(|rank| {
            SparkWorld::canonical(4)
                .unwrap()
                .topology()
                .executor_id(rank)
                .unwrap()
        });
        let tp2 = [0, 1].map(|rank| {
            SparkWorld::canonical(2)
                .unwrap()
                .topology()
                .executor_id(rank)
                .unwrap()
        });
        // The canonical three-rank group answers in the TP3 namespace,
        // exactly as the two-rank group keeps TP2's 5..=6.
        let tp3 = [0, 1, 2].map(|rank| {
            SparkWorld::canonical(3)
                .unwrap()
                .topology()
                .executor_id(rank)
                .unwrap()
        });
        assert_eq!(tp4, [1, 2, 3, 4]);
        assert_eq!(tp2, [5, 6]);
        assert_eq!(tp3, [7, 8, 9]);
        assert_eq!(tp3.to_vec(), SparkTopology::new(3)?.executor_ids());
        // The canonical six-rank group keeps the TP6 namespace.
        let tp6: Vec<u64> = (0..6)
            .map(|rank| SparkWorld::canonical(6)?.topology().executor_id(rank))
            .collect::<Result<_>>()?;
        assert_eq!(tp6, SparkTopology::new(6)?.executor_ids());
        let tp1 = SparkWorld::canonical(1)?.topology().executor_id(0)?;
        assert_eq!(tp1, 33);
        for tp in 2..=8 {
            assert!(!SparkTopology::new(tp)?.executor_ids().contains(&tp1));
        }
        // Every implicit namespace stays disjoint from the other worlds'.
        for (world, rank) in [
            (0, 0),
            (1, 1),
            (6, 6),
            (9, 0),
            (2, 2),
            (3, 3),
            (4, 4),
            (usize::MAX, 0),
            (2, usize::MAX),
        ] {
            assert!(
                SparkWorld::canonical(world)
                    .and_then(|world| world.topology().executor_id(rank))
                    .is_err()
            );
        }
        let frame = request(1).encode()?;
        let native = BackboneRequest::parse(&frame, 1)?;
        let payload = vec![0; V41_PARTIAL_ROW_BYTES as usize];
        let mut two = V41Tp4ChunkReceiver::new_tp2(&native, tp2, 200_000)?;
        let mut four = V41Tp4ChunkReceiver::new(&native, tp4, 200_000)?;
        for id in tp4 {
            let response = native.response(id, &payload)?.to_owned()?.encode()?;
            assert!(
                two.push(&response, |_, _, _| panic!("TP4 response reached TP2 sink"))
                    .is_err()
            );
        }
        for (rank, id) in tp2.into_iter().enumerate() {
            let response = native.response(id, &payload)?.to_owned()?.encode()?;
            assert!(
                four.push(&response, |_, _, _| panic!("TP2 response reached TP4 sink"))
                    .is_err()
            );
            two.push(&response, |actual, start, _| {
                assert_eq!((actual, start), (rank, 0));
                Ok(())
            })?;
            assert_eq!(two.complete(), rank == 1);
        }
        assert_eq!(four.received_rows(), [0; 4]);
        Ok(())
    }

    pub(crate) fn request(rows: u32) -> ExpertProtocolV2Request {
        let mut request = ExpertProtocolV2Request::new(
            91,
            17,
            39,
            5120,
            ExpertV2Dtype::Bf16,
            (0..rows)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: r as u64,
                    source_kind: ExpertV2SourceKind::Decode,
                    source_request_id: 100 + r as u64,
                    token_position: 7,
                    route_offset: r * 6,
                    route_count: 6,
                })
                .collect(),
            (0..rows * 6)
                .map(|r| ExpertProtocolV2RouteEntry {
                    row_index: r / 6,
                    expert_id: (r % 6) * 63,
                    gate_weight: if r == 0 { f32::from_bits(1) } else { 0.1234567 },
                })
                .collect(),
            vec![0; rows as usize * 5120 * 2],
        )
        .unwrap();
        request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        request
    }
    #[test]
    fn combined_reply_formats_roundtrip_and_bind_the_agreement() -> Result<()> {
        use cuteafd_core::SparkReplyFormat;
        for (format, dtype, stride) in [
            (SparkReplyFormat::Bf16, ExpertV2Dtype::Bf16, 10240),
            (SparkReplyFormat::Fp8, ExpertV2Dtype::Fp8E4m3Ue8m0K32, 5280),
            (SparkReplyFormat::Nvfp4, ExpertV2Dtype::Nvfp4E2m1Fp8E4m3, 2880),
        ] {
            let mut owned = request(65);
            for row in &mut owned.rows {
                row.source_kind = crate::ExpertV2SourceKind::Prefill;
                row.source_request_id = 1;
            }
            assert_eq!(owned.select_combined_reply(cuteafd_core::spark_reply::SparkReplyFormats { prefill: Some(format), decode: Some(format) })?.format, format);
            let encoded = owned.encode()?;
            let native = BackboneRequest::parse(&encoded, 65)?;
            assert_eq!(native.output_dtype(), dtype);
            assert_eq!(native.output_row_bytes()?, stride);
            let payload = vec![0; 65 * stride as usize];
            let response = native.response(11, &payload)?;
            let frame = response.to_owned()?.encode()?;
            let mut planes = V41Tp4Planes::new_ranks(&native, &[11])?;
            assert_eq!(planes.insert(&frame)?, 0);
            let mut mismatch = owned.clone();
            mismatch.select_combined_reply(cuteafd_core::spark_reply::SparkReplyFormats { prefill: Some(if format == SparkReplyFormat::Bf16 {
                SparkReplyFormat::Fp8
            } else { SparkReplyFormat::Bf16 }), decode: None })?;
            let other_frame = mismatch.encode()?;
            let other = BackboneRequest::parse(&other_frame, 65)?;
            assert!(V41Tp4Planes::new_ranks(&other, &[11])?.insert(&frame).is_err());
            if format != SparkReplyFormat::Bf16 {
                for kind in [crate::ExpertV2SourceKind::Decode, crate::ExpertV2SourceKind::MtpVerify] {
                    let mut invalid = owned.clone();
                    invalid.rows[0].source_kind = kind;
                    assert!(BackboneRequest::parse(&invalid.encode()?, 65).is_ok());
                }
                let mut invalid = owned.clone();
                invalid.rows[0].source_request_id = 2;
                assert!(BackboneRequest::parse(&invalid.encode()?, 65).is_ok());
            }
        }
        Ok(())
    }

    #[test]
    fn fp8_k32_wire_roundtrip_preserves_rows_and_bf16_worker_rejects_it() {
        for rows in [1, 16, 80] {
            let base = request(rows);
            let mut payload = Vec::new();
            for row in 0..rows {
                // Distinguish payload from scales and adjacent row boundaries.
                payload.extend((0..5120).map(|i| ((i + row * 7) % 127) as u8));
                payload.extend((0..160).map(|i| (105 + (i + row) % 20) as u8));
            }
            let mut input = ExpertProtocolV2Request::new(
                base.header.request_id,
                base.header.placement_version,
                base.header.layer_id,
                5120,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                base.rows,
                base.routes,
                payload.clone(),
            )
            .unwrap();
            input.header.flags = base.header.flags;
            let frame = input.with_debug_checksum().encode().unwrap();
            let owned = ExpertProtocolV2Request::decode(&frame).unwrap();
            let view = ExpertProtocolV2RequestView::parse(&frame).unwrap();
            assert_eq!(owned.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
            assert_eq!(owned.header.hidden_row_stride_bytes, 5280);
            assert_eq!(view.hidden_payload(), payload);
            assert_eq!(owned.hidden_payload.as_ref(), payload);
            let native = BackboneRequest::parse(&frame, rows).unwrap();
            assert!(native.require_input_dtype(1).is_err());
            native.require_input_dtype(7).unwrap();
            assert_eq!(native.hidden(), payload);
            assert!(ExpertProtocolV2Request::decode(&frame[..frame.len() - 1]).is_err());
            assert!(ExpertProtocolV2RequestView::parse(&frame[..frame.len() - 1]).is_err());
        }
        let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
        assert_eq!(dtype.row_bytes(32).unwrap(), 33);
        assert_eq!(dtype.row_bytes(5120).unwrap(), 5280);
        for width in [0, 31, 33, usize::MAX, usize::MAX - 31] {
            assert!(dtype.row_bytes(width).is_err());
        }
    }

    /// Exact NVFP4 W4A4 rows (`SparkIngress::Nvfp4`) cross the wire and pass
    /// the worker's canonical backbone validation unchanged.
    #[test]
    fn nvfp4_wire_roundtrip_preserves_rows_and_reaches_the_worker() {
        let stride = cuteafd_core::nvfp4_wire_row_bytes(5120);
        assert_eq!(stride, 5120 / 2 + 5120 / 16 + 16);
        for rows in [1, 16, 80] {
            let base = request(rows);
            let payload = (0..rows as usize * stride).map(|i| (i * 31 % 251) as u8).collect::<Vec<_>>();
            let mut input = ExpertProtocolV2Request::new(base.header.request_id, base.header.placement_version,
                base.header.layer_id, 5120, ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax, base.rows, base.routes,
                payload.clone()).unwrap();
            input.header.flags = base.header.flags;
            let frame = input.with_debug_checksum().encode().unwrap();
            let owned = ExpertProtocolV2Request::decode(&frame).unwrap();
            assert_eq!(owned.header.hidden_dtype, ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax);
            assert_eq!(owned.header.hidden_row_stride_bytes as usize, stride);
            let native = BackboneRequest::parse(&frame, rows).unwrap();
            assert!(native.require_input_dtype(1).is_err() && native.require_input_dtype(7).is_err());
            native.require_input_dtype(8).unwrap();
            assert_eq!(native.hidden(), payload);
        }
        for width in [0, 16, 5121] {
            assert!(ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax.row_bytes(width).is_err());
        }
    }

    #[test]
    fn declared_response_contracts_and_compact_wire_bytes() -> Result<()> {
        use crate::{PartialReplyPlan, PartialWire, EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES as PARTIAL};
        use sha2::{Digest, Sha256};
        const CHILD: &str = "CUTEAFD_TEST_RESPONSE_CONTRACT";
        let Ok(family) = std::env::var(CHILD) else {
            for family in ["v41", "glm", "muse", "ernie", "ergo"] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", "expert::tests::declared_response_contracts_and_compact_wire_bytes", "--nocapture"])
                    .env(CHILD, family).output()?;
                ensure!(output.status.success(), "{family} response contract child failed; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            }
            return Ok(());
        };
        let geometry = match family.as_str() {
            "ernie" => cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
            "muse" => cuteafd_core::ExpertGeometry::MUSE_SPARK,
            "ergo" => cuteafd_core::ExpertGeometry::ERGO,
            "glm" => cuteafd_core::ExpertGeometry::GLM5,
            _ => cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
        };
        cuteafd_core::set_expert_geometry(geometry).unwrap();
        let make = |dtype: ExpertV2Dtype| -> Result<ExpertProtocolV2Request> {
            let rows = 2;
            ExpertProtocolV2Request::new(91, 17, 3, geometry.hidden, dtype,
                (0..rows).map(|r| ExpertProtocolV2RowDescriptor { row_id: u64::from(r),
                    source_kind: ExpertV2SourceKind::Decode, source_request_id: 100 + u64::from(r),
                    token_position: 7, route_offset: r * geometry.topk, route_count: geometry.topk }).collect(),
                (0..rows * geometry.topk).map(|r| ExpertProtocolV2RouteEntry {
                    row_index: r / geometry.topk, expert_id: r % geometry.topk, gate_weight: 0.125 }).collect(),
                vec![0x5a; rows as usize * dtype.row_bytes(geometry.hidden as usize)?])
        };
        if geometry.fp32_combined_reply() {
            let mut owned = make(ExpertV2Dtype::Bf16)?;
            owned.header.flags = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            let frame = owned.encode()?;
            let request = BackboneRequest::parse(&frame, 2)?;
            assert_eq!(request.output_dtype(), ExpertV2Dtype::F32);
            assert_eq!(request.output_row_bytes()?, 8192);
            let payload = (-0.0f32).to_ne_bytes().repeat(request.plane_bytes()? / 4);
            for ranks in 1..=8 {
                let ids = (1..=ranks).collect::<Vec<u64>>();
                let mut planes = V41Tp4Planes::new_ranks(&request, &ids)?;
                let replies = ids.iter().map(|&id| request.response(id, &payload)?.to_owned()?.encode()).collect::<Result<Vec<_>>>()?;
                for (rank, reply) in replies.iter().enumerate().rev() {
                    assert_eq!(planes.insert(reply)?, rank);
                    assert!(planes.insert(reply).is_err());
                }
                assert!(planes.complete());
            }
            let mut wrong = request.response(1, &payload)?.to_owned()?;
            wrong.header.request_id += 1;
            let stale = wrong.encode()?;
            assert!(V41Tp4Planes::new_ranks(&request, &[1])?.insert(&stale).is_err());
            wrong.header.request_id -= 1;
            wrong.header.output_dtype = ExpertV2Dtype::Bf16;
            let wrong_dtype = wrong.encode()?;
            assert!(V41Tp4Planes::new_ranks(&request, &[1])?.insert(&wrong_dtype).is_err());
            assert!(request.response(1, &payload[..payload.len() - 4]).is_err());
            assert!(BackboneRequest::validate_owned(&owned.with_debug_checksum(), 2).is_err());
            return Ok(());
        }
        if family == "ergo" {
            // Whole-unit replies with and without the reference (#573): the worker's extent, both
            // of the coordinator's receive checks and the verbs session agree on one size, and a
            // reply landed on the GPU must echo its request's reference bit.
            for (wide, region, reference) in [(PartialWire::Fp8, 0, false), (PartialWire::Nvfp4Row, 1, false),
                (PartialWire::Fp8, 1, false), (PartialWire::I8, 1, false), (PartialWire::I6, 1, false),
                (PartialWire::Fp8, 1, true), (PartialWire::I8, 1, true), (PartialWire::I6, 1, true)] {
                let mut owned = make(ExpertV2Dtype::Fp8E4m3Ue8m0K32)?.with_partial_replies(
                    PartialReplyPlan { wide, regions: vec![region; 2] })?;
                if reference { owned = owned.with_partial_reference()?; }
                BackboneRequest::validate_owned(&owned, 2)?;
                let frame = owned.encode()?;
                let native = BackboneRequest::parse(&frame, 2)?;
                let bytes = native.plane_bytes()?;
                assert_eq!(Some(bytes), owned.partial_payload_bytes(geometry.topk as usize, geometry.hidden as usize)?);
                assert_eq!(crate::verbs::verbs_host_expected_response_wire_bytes(&owned)?, 96 + bytes);
                let payload = vec![0x37; bytes];
                for flip in [false, true] {
                    let mut landed = V41Tp4ChunkReceiver::from_owned_ranks(&owned, 2, &[11], frame.len().max(bytes + 96))?;
                    let mut header = native.response(11, &payload)?.header;
                    if flip { header.flags ^= crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE; }
                    let chunk = crate::VerbsHostProtocolV2ResponseChunk { stream_id: 0, header, row_indices: None,
                        partial_output_payload: crate::VerbsHostProtocolV2ResponsePayload::from_owned(Vec::new()),
                        wire_bytes: 96 + bytes, landed: true };
                    assert_eq!(landed.push_landed(&chunk).is_ok(), !flip, "{wide:?} reference {reference}");
                }
                // The reference is a property of partial replies alone.
                let mut combined = owned.clone();
                combined.header.flags = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16
                    | crate::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE;
                combined.partial = None;
                assert!(BackboneRequest::validate_owned(&combined, 2).is_err());
            }
            return Ok(());
        }
        if family != "muse" {
            // Frozen revision-5 bytes before response admission changed: both
            // compact families retain BF16 and K32 ingress byte for byte.
            let hashes = if family == "v41" {
                ["b149ff00c16120610c82d70b5ac8067af857ec8e53c4ada23609158e4b790cf2",
                 "f9824f665db08dd651df10c8f02cfecaf4f6bd624b8c23f2d64e04753d61cc4d"]
            } else {
                ["48ff9ec14adea18480663b0d08dfee63eee8cc8f782d37b75eb8db33a045a242",
                 "e000210ecd8067171e226fc16e17652689a0332baf6ae5e843b008b9f97e7927"]
            };
            for (dtype, hash) in [ExpertV2Dtype::Bf16, ExpertV2Dtype::Fp8E4m3Ue8m0K32].into_iter().zip(hashes) {
                let mut owned = make(dtype)?;
                owned.header.flags = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                let frame = owned.encode()?;
                assert_eq!(format!("{:x}", Sha256::digest(&frame)), hash);
                BackboneRequest::validate_owned(&owned, 2)?;
                let parsed = BackboneRequest::parse(&frame, 2)?;
                assert_eq!(owned.encode()?, frame);
                assert_eq!(parsed.plane_bytes()?, 2 * geometry.hidden as usize * 2);
                let mut wrong = make(dtype)?.with_partial_replies(PartialReplyPlan {
                    wide: PartialWire::Nvfp4, regions: vec![0, 1] })?;
                assert!(BackboneRequest::validate_owned(&wrong, 2).is_err());
                assert!(BackboneRequest::parse(&wrong.encode()?, 2).is_err());
                wrong.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                assert!(BackboneRequest::validate_owned(&wrong, 2).is_err());
            }
            return Ok(());
        }
        for wide in [PartialWire::Nvfp4, PartialWire::Fp8] {
            for regions in [vec![0, 0], vec![0, 1], vec![1, 1], vec![0, 2], vec![1, 2], vec![2, 2]] {
                let owned = make(ExpertV2Dtype::Fp8E4m3Ue8m0K32)?.with_partial_replies(
                    PartialReplyPlan { wide, regions })?;
                BackboneRequest::validate_owned(&owned, 2)?;
                let frame = owned.encode()?;
                let native = BackboneRequest::parse(&frame, 2)?;
                assert_eq!(native.partial_plan()?, owned.partial);
                let debug_frame = owned.clone().with_debug_checksum().encode()?;
                BackboneRequest::parse(&debug_frame, 2)?;
                let payload = vec![0x37; native.plane_bytes()?];
                let budget = frame.len().max(payload.len() + 96);
                let mut receiver = V41Tp4ChunkReceiver::from_owned_ranks(&owned, 2, &[11, 22], budget)?;
                let mut planes = V41Tp4Planes::new_ranks(&native, &[11, 22])?;
                let responses = [11, 22].map(|executor| native.response(executor, &payload)
                    .and_then(|response| response.to_owned()).and_then(|response| response.encode())).into_iter()
                    .collect::<Result<Vec<_>>>()?;
                for (rank, response) in responses.iter().enumerate() {
                    planes.insert(response)?;
                    receiver.push(response, |actual, start, bytes| {
                        assert_eq!((actual, start, bytes), (rank, 0, payload.as_slice())); Ok(())
                    })?;
                }
                assert!(receiver.complete() && planes.complete());
                assert!(native.response_chunk_rows(budget).is_err());
                assert!(V41Tp4ChunkReceiver::from_owned_ranks(&owned, 2, &[11, 22], payload.len() + 95).is_err());
                for corruption in 0..7 {
                    let mut bad = owned.clone();
                    match corruption {
                        0 => bad.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
                        1 => bad.header.flags &= !PARTIAL,
                        2 => bad.partial = None,
                        3 => bad.partial.as_mut().unwrap().regions.pop().map(|_| ()).unwrap(),
                        4 => bad.partial.as_mut().unwrap().regions[0] = 3,
                        5 => bad.routes[1].expert_id = bad.routes[0].expert_id,
                        _ => { bad.header.flags = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16; bad.partial = None; }
                    }
                    assert!(BackboneRequest::validate_owned(&bad, 2).is_err(), "corruption {corruption}");
                    if let Ok(frame) = bad.encode() { assert!(BackboneRequest::parse(&frame, 2).is_err()); }
                }
                for (offset, bytes) in [(46, 0u16.to_le_bytes()), (96 + 10, 3u16.to_le_bytes())] {
                    let mut bad = frame.clone();
                    bad[offset..offset + 2].copy_from_slice(&bytes);
                    assert!(BackboneRequest::parse(&bad, 2).is_err());
                }
                for corruption in 0..5 {
                    let mut bad = native.response(11, &payload)?.to_owned()?;
                    match corruption {
                        0 => bad.header.flags = EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
                        1 => bad.header.output_row_stride_bytes = geometry.hidden * 2,
                        2 => { bad.partial_output_payload.pop(); bad.header.output_payload_bytes -= 1; }
                        3 => bad.header.row_count = 1,
                        _ => bad.header.flags |= crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS,
                    }
                    let mut fresh = V41Tp4ChunkReceiver::from_owned_ranks(&owned, 2, &[11, 22], budget)?;
                    if let Ok(bytes) = bad.encode() {
                        assert!(fresh.push(&bytes, |_, _, _| panic!("malformed reply reached sink")).is_err());
                    }
                    assert_eq!(fresh.received_rows_slice(), &[0, 0]);
                }
                let mut landed = V41Tp4ChunkReceiver::new_ranks(&native, &[11, 22], budget)?;
                for executor in [11, 22] {
                    let response = native.response(executor, &payload)?;
                    let header = response.header;
                    let chunk = crate::VerbsHostProtocolV2ResponseChunk { stream_id: (executor / 11 - 1) as usize, header,
                        row_indices: None, partial_output_payload: crate::VerbsHostProtocolV2ResponsePayload::from_owned(Vec::new()),
                        wire_bytes: 96 + payload.len(), landed: true };
                    landed.push_landed(&chunk)?;
                }
                assert!(landed.complete());
            }
        }
        Ok(())
    }

    #[test]
    fn native_routes_preserve_order_and_fp32_bits() {
        let owned = request(16).with_debug_checksum();
        let frame = owned.encode().unwrap();
        let native = BackboneRequest::parse(&frame, 16).unwrap();
        assert_eq!(native.request_id(), owned.header.request_id);
        let (mut ids, mut weights) = (vec![-1; 100], vec![-1.; 100]);
        native.copy_routes_into(&mut ids, &mut weights).unwrap();
        for (i, route) in owned.routes.iter().enumerate() {
            assert_eq!(ids[i], route.expert_id as i32);
            assert_eq!(weights[i].to_bits(), route.gate_weight.to_bits());
        }
        assert_eq!(&ids[96..], &[-1; 4]);
        assert_eq!(&weights[96..], &[-1.; 4]);
        assert_eq!(native.hidden(), owned.hidden_payload.as_ref());
        assert_eq!(native.plane_bytes().unwrap(), 163_840);
        assert!(
            native
                .copy_routes_into(&mut ids[..95], &mut weights)
                .is_err()
        );
        assert!(BackboneRequest::parse(&frame, 15).is_err());
    }
    #[test]
    fn native_request_rejects_invalid_routing_and_legacy_modes() {
        for kind in 0..7 {
            let mut owned = request(1);
            match kind {
                0 => owned.routes[1].expert_id = owned.routes[0].expert_id,
                1 => owned.routes[0].expert_id = 384,
                2 => owned.routes[0].gate_weight = -0.5,
                3 => owned.header.layer_id = 40,
                4 => owned.header.flags |= COMPRESSED_REPLY_FLAGS,
                6 => owned.header.flags = 0,
                _ => {
                    owned.routes.pop();
                    owned.rows[0].route_count = 5;
                    owned.header.route_count = 5;
                    owned.header.route_bytes = 60;
                }
            }
            assert!(
                V41Tp4ChunkReceiver::from_owned(&owned, 16, [11, 22, 33, 44], 1 << 20).is_err()
            );
            match owned.encode() {
                Ok(frame) => assert!(BackboneRequest::parse(&frame, 16).is_err()),
                Err(_) => {}
            }
        }
    }
    #[test]
    fn owned_receiver_validates_capacity_extent_and_response_identity() {
        let executors = [11, 22, 33, 44];
        let budget = 64 << 20;
        for rows in [1, 80, 1024, 4096] {
            let owned = request(rows);
            let frame = owned.encode().unwrap();
            let native = BackboneRequest::parse(&frame, 4096).unwrap();
            let mut receiver =
                V41Tp4ChunkReceiver::from_owned(&owned, 4096, executors, budget).unwrap();
            assert!(V41Tp4ChunkReceiver::from_owned(&owned, rows - 1, executors, budget).is_err());
            assert!(
                V41Tp4ChunkReceiver::from_owned(&owned, 4096, executors, frame.len() - 1).is_err()
            );
            assert!(V41Tp4ChunkReceiver::from_owned(&owned, 4096, [11; 4], budget).is_err());
            let payload = vec![0; native.plane_bytes().unwrap()];
            for rank in [3, 0, 2, 1] {
                let response = native
                    .response(executors[rank], &payload)
                    .unwrap()
                    .to_owned()
                    .unwrap()
                    .encode()
                    .unwrap();
                receiver
                    .push(&response, |r, start, bytes| {
                        assert_eq!((r, start, bytes.len()), (rank, 0, payload.len()));
                        Ok(())
                    })
                    .unwrap();
            }
            assert!(receiver.complete());
            let mut malformed = owned.clone();
            malformed.hidden_payload = bytes::Bytes::new();
            assert!(V41Tp4ChunkReceiver::from_owned(&malformed, 4096, executors, budget).is_err());
        }
    }
    #[test]
    fn tp4_assembly_checks_identity_geometry_duplicates_and_arrival_order() {
        let frame = request(1).encode().unwrap();
        let native = BackboneRequest::parse(&frame, 16).unwrap();
        let executors = [11, 22, 33, 44];
        assert!(V41Tp4Planes::new(&native, [11, 11, 33, 44]).is_err());
        assert!(V41Tp4Planes::new(&native, [0, 22, 33, 44]).is_err());
        let payloads: Vec<_> = (0..4)
            .map(|rank| vec![rank as u8 + 1; native.plane_bytes().unwrap()])
            .collect();
        let responses: Vec<_> = (0..4)
            .map(|rank| {
                native
                    .response(executors[rank], &payloads[rank])
                    .unwrap()
                    .to_owned()
                    .unwrap()
                    .encode()
                    .unwrap()
            })
            .collect();
        let mut collector = V41Tp4Planes::new(&native, executors).unwrap();
        assert!(collector.planes().is_err());
        for rank in [3, 1, 0, 2] {
            assert_eq!(collector.insert(&responses[rank]).unwrap(), rank);
            assert!(collector.insert(&responses[rank]).is_err());
        }
        for (plane, expected) in collector.planes().unwrap().into_iter().zip(&payloads) {
            assert_eq!(plane, expected);
        }
        for kind in 0..7 {
            let mut bad = native
                .response(11, &payloads[0])
                .unwrap()
                .to_owned()
                .unwrap();
            match kind {
                0 => bad.header.request_id += 1,
                1 => bad.header.placement_version += 1,
                2 => bad.header.layer_id -= 1,
                3 => bad.header.executor_id = 99,
                4 => {
                    bad.header.output_dtype = ExpertV2Dtype::F16;
                }
                6 => bad.header.flags = 0,
                _ => {
                    bad.header.output_dim = 2560;
                }
            }
            let frame = bad.encode().unwrap();
            let mut c = V41Tp4Planes::new(&native, executors).unwrap();
            assert!(c.insert(&frame).is_err());
            assert!(!c.complete());
            assert_eq!(c.insert(&responses[0]).unwrap(), 0);
        }
    }

    /// #1520 §5.4 / §6.3: dual-zero test (`flag == 0, +36 == 0` executes ALL canonical routes vs
    /// `flag == 1, +36 == 0` skips ALL routes), mixed/all-cold/all-hot on poisoned reused buffers,
    /// stray-bit & unflagged-nonzero rejection, and echoed response flag agreement.
    #[test]
    fn masked_routes_dual_zero_poisoned_buffers_and_reply_echo() -> Result<()> {
        let geometry = cuteafd_core::expert_geometry();
        let topk = geometry.topk as usize;
        let full_mask = (1u32 << topk) - 1;
        let rows = 3u32;
        let count = rows as usize * topk;

        let base = request(rows);
        let unmasked_frame = base.encode()?;
        let all_hot_req = base.clone().with_masked_routes(vec![0; rows as usize])?;
        let all_hot_frame = all_hot_req.encode()?;
        assert_eq!(unmasked_frame.len(), all_hot_frame.len());

        // Dual-zero check: both frames have `+36 == 0` for every row!
        let hdr_len = crate::EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN;
        for row in 0..rows as usize {
            let off = hdr_len + row * crate::EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 36;
            assert_eq!(&unmasked_frame[off..off + 4], &0u32.to_le_bytes());
            assert_eq!(&all_hot_frame[off..off + 4], &0u32.to_le_bytes());
        }

        // Poisoned reused output buffers (nonzero sentinel IDs & NaN weights).
        let mut ids = vec![999_999i32; count];
        let mut weights = vec![f32::NAN; count];

        // 1) `flag == 0, +36 == 0`: executes ALL canonical routes!
        let unmasked = BackboneRequest::parse(&unmasked_frame, rows)?;
        assert!(!unmasked.masked_routes());
        unmasked.copy_routes_into(&mut ids, &mut weights)?;
        for i in 0..count {
            assert_eq!(ids[i], base.routes[i].expert_id as i32);
            assert_eq!(weights[i].to_bits(), base.routes[i].gate_weight.to_bits());
        }

        // 2) `flag == 1, +36 == 0`: skips ALL routes (overwrites poisoned buffers to -1 / 0.0)!
        ids.fill(777_777);
        weights.fill(f32::NAN);
        let all_hot = BackboneRequest::parse(&all_hot_frame, rows)?;
        assert!(all_hot.masked_routes());
        all_hot.copy_routes_into(&mut ids, &mut weights)?;
        assert!(ids.iter().all(|&id| id == -1));
        assert!(weights.iter().all(|&w| w == 0.0 && w.to_bits() == 0));

        // 3) Mixed masks: row 0 = all-hot (0), row 1 = all-cold (full_mask), row 2 = alternating.
        let alt = 0x5555_5555u32 & full_mask;
        let mixed_req = base.clone().with_masked_routes(vec![0, full_mask, alt])?;
        BackboneRequest::validate_owned(&mixed_req, rows)?;
        let mixed_frame = mixed_req.encode()?;
        let mixed = BackboneRequest::parse(&mixed_frame, rows)?;
        ids.fill(123_456);
        weights.fill(f32::NEG_INFINITY);
        mixed.copy_routes_into(&mut ids, &mut weights)?;
        for row in 0..rows as usize {
            let mask = [0, full_mask, alt][row];
            for slot in 0..topk {
                let idx = row * topk + slot;
                if (mask >> slot) & 1 != 0 {
                    assert_eq!(ids[idx], base.routes[idx].expert_id as i32);
                    assert_eq!(weights[idx].to_bits(), base.routes[idx].gate_weight.to_bits());
                } else {
                    assert_eq!(ids[idx], -1);
                    assert_eq!(weights[idx], 0.0);
                }
            }
        }

        // 4) Stray bit >= topk and unflagged nonzero +36 fail closed!
        let stray_bit = 1u32 << topk;
        assert!(base.clone().with_masked_routes(vec![stray_bit, 0, 0]).is_err());
        let mut raw_stray = mixed_frame.clone();
        raw_stray[hdr_len + 36..hdr_len + 40].copy_from_slice(&stray_bit.to_le_bytes());
        assert!(BackboneRequest::parse(&raw_stray, rows).is_err());
        let mut raw_unflagged = unmasked_frame.clone();
        raw_unflagged[hdr_len + 36..hdr_len + 40].copy_from_slice(&1u32.to_le_bytes());
        assert!(BackboneRequest::parse(&raw_unflagged, rows).is_err());

        // 5) Canonical validation STILL runs BEFORE masking (invalid expert_id even if masked off -> error!).
        let mut bad_route = base.clone();
        bad_route.routes[0].expert_id = geometry.experts;
        let bad_masked = bad_route.with_masked_routes(vec![0; rows as usize])?;
        assert!(BackboneRequest::validate_owned(&bad_masked, rows).is_err());
        assert!(BackboneRequest::parse(&bad_masked.encode()?, rows).is_err());

        // 6) Response echoes MASKED_ROUTES; flipping the echoed flag fails closed on both planes & chunks!
        let payload = vec![0x22u8; mixed.plane_bytes()?];
        let executors = [11u64, 22];
        let mut planes = V41Tp4Planes::new_ranks(&mixed, &executors)?;
        let mut receiver = V41Tp4ChunkReceiver::from_owned_ranks(&mixed_req, rows, &executors, mixed_frame.len().max(payload.len() + 128))?;
        let encoded_replies: Vec<Vec<u8>> = executors
            .iter()
            .map(|&exec| {
                let reply = mixed.response(exec, &payload)?.to_owned()?;
                assert_ne!(reply.header.flags & crate::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 0);
                reply.encode()
            })
            .collect::<Result<_>>()?;
        for encoded in &encoded_replies {
            planes.insert(encoded)?;
            receiver.push(encoded, |_, _, _| Ok(()))?;
        }
        assert!(planes.complete() && receiver.complete());
        // Flipping MASKED_ROUTES off in a reply must fail closed.
        let mut flipped = mixed.response(11, &payload)?.to_owned()?;
        flipped.header.flags &= !crate::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
        let flipped_frame = flipped.encode()?;
        assert!(V41Tp4Planes::new_ranks(&mixed, &executors)?.insert(&flipped_frame).is_err());
        assert!(V41Tp4ChunkReceiver::from_owned_ranks(&mixed_req, rows, &executors, mixed_frame.len().max(payload.len() + 128))?
            .push(&flipped_frame, |_, _, _| Ok(())).is_err());
        Ok(())
    }
}
