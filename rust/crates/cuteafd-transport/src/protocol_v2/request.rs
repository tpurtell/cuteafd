use cuteafd_core::expert_geometry::expert_request_payload_offset;
use anyhow::{Context, Result, bail};
use bytes::Bytes;

use super::{
    CHECKSUM_LEN, EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM,
    EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP,
    EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED,
    EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3, EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION,
    EXPERT_PROTOCOL_V2_FLAG_SPARK_ROW_SHARDED_REDUCTION, EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA,
    EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL, EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN,
    EXPERT_PROTOCOL_V2_MAX_SPARK_COLLECTIVE_PARTS, EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN,
    EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN, EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
    EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_MASK,
    EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_SHIFT, ExpertProtocolV2Request,
    ExpertProtocolV2RequestHeader, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertProtocolV2WireStats, ExpertV2Dtype, MAGIC, REQUEST_CHECKSUM_OFFSET, REQUEST_KIND,
    VERSION, checked_u32, checked_usize, debug_checksum_enabled, decode_route_entry,
    decode_row_descriptor, decode_row_region, decode_row_route_mask, encode_route_entry,
    encode_row_descriptor, masked_routes_enabled, request_checksum,
    DevicePayload, PartialReplyPlan, PartialWire, EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
    EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES,
    precompile_warmup_enabled, push_u16, push_u32, push_u64, read_u16, read_u32, read_u64,
    request_header_len_from_flags, response_fp8_e4m3_row_scaled_enabled,
    response_nvfp4_e2m1_fp8_e4m3_enabled, spark_collective_part_count, spark_reduction_enabled,
    spark_row_sharded_reduction_enabled, stream_data_enabled, stream_final_enabled,
    stream_plan_enabled, validate_common_header, validate_flags, validate_header_len,
    validate_row_route_mask,
};

impl ExpertProtocolV2Request {
    /// Select one reply format from the complete unit phase, without splitting it.
    pub fn select_combined_reply(&mut self, formats: cuteafd_core::spark_reply::SparkReplyFormats)
        -> Result<cuteafd_core::spark_reply::ReplyDecision> {
        anyhow::ensure!(self.header.flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES == 0,
            "combined reply policy cannot replace a partial-region agreement");
        let decision = formats.combined(self.rows.iter().map(|row|
            (row.source_request_id, row.source_kind == super::ExpertV2SourceKind::Prefill)));
        self.header.flags &= !(super::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32
            | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3);
        self.header.flags |= match decision.format {
            cuteafd_core::SparkReplyFormat::Bf16 => 0,
            cuteafd_core::SparkReplyFormat::Fp8 => super::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32,
            cuteafd_core::SparkReplyFormat::Nvfp4 => EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3,
            cuteafd_core::SparkReplyFormat::I8 | cuteafd_core::SparkReplyFormat::I6 =>
                anyhow::bail!("a combined Spark reply has no {} format", decision.format),
        };
        self.validate()?;
        Ok(decision)
    }

    pub fn new(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        rows: Vec<ExpertProtocolV2RowDescriptor>,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        hidden_payload: Vec<u8>,
    ) -> Result<Self> {
        Self::new_bytes(
            request_id,
            placement_version,
            layer_id,
            hidden_dim,
            hidden_dtype,
            rows,
            routes,
            hidden_payload.into(),
        )
    }

    /// [`Self::new`] with a shared payload (e.g. a view of a transport's
    /// egress buffer), which is not copied.
    #[allow(clippy::too_many_arguments)]
    pub fn new_bytes(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        rows: Vec<ExpertProtocolV2RowDescriptor>,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        hidden_payload: Bytes,
    ) -> Result<Self> {
        let hidden_row_stride_bytes = default_hidden_row_stride_bytes(hidden_dim, hidden_dtype)?;
        Self::new_with_hidden_stride_bytes(
            request_id,
            placement_version,
            layer_id,
            hidden_dim,
            hidden_dtype,
            hidden_row_stride_bytes,
            rows,
            routes,
            hidden_payload,
        )
    }

    pub fn new_with_hidden_stride(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        hidden_row_stride_bytes: u32,
        rows: Vec<ExpertProtocolV2RowDescriptor>,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        hidden_payload: Vec<u8>,
    ) -> Result<Self> {
        Self::new_with_hidden_stride_bytes(
            request_id,
            placement_version,
            layer_id,
            hidden_dim,
            hidden_dtype,
            hidden_row_stride_bytes,
            rows,
            routes,
            hidden_payload.into(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_hidden_stride_bytes(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        hidden_row_stride_bytes: u32,
        rows: Vec<ExpertProtocolV2RowDescriptor>,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        hidden_payload: Bytes,
    ) -> Result<Self> {
        let header = ExpertProtocolV2RequestHeader {
            request_id,
            placement_version,
            layer_id,
            row_count: rows.len() as u32,
            hidden_dim,
            hidden_dtype,
            hidden_row_stride_bytes,
            route_count: routes.len() as u32,
            row_descriptor_bytes: checked_u32(
                rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
                "row descriptor bytes",
            )?,
            route_bytes: checked_u32(
                routes.len() * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN,
                "route bytes",
            )?,
            hidden_payload_bytes: hidden_payload.len() as u64,
            flags: 0,
        };
        let request = Self {
            header,
            rows,
            routes,
            hidden_payload,
            device_payload: None,
            partial: None,
            route_masks: None,
        };
        request.validate()?;
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_stream_plan_with_hidden_stride(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        hidden_row_stride_bytes: u32,
        rows: Vec<ExpertProtocolV2RowDescriptor>,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        plan_payload: Vec<u8>,
    ) -> Result<Self> {
        let header = ExpertProtocolV2RequestHeader {
            request_id,
            placement_version,
            layer_id,
            row_count: checked_u32(rows.len(), "stream plan row count")?,
            hidden_dim,
            hidden_dtype,
            hidden_row_stride_bytes,
            route_count: checked_u32(routes.len(), "stream plan route count")?,
            row_descriptor_bytes: checked_u32(
                rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
                "stream plan row descriptor bytes",
            )?,
            route_bytes: checked_u32(
                routes.len() * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN,
                "stream plan route bytes",
            )?,
            hidden_payload_bytes: plan_payload.len() as u64,
            flags: EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN,
        };
        let request = Self {
            header,
            rows,
            routes,
            hidden_payload: plan_payload.into(),
            device_payload: None,
            partial: None,
            route_masks: None,
        };
        request.validate()?;
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_stream_data(
        request_id: u64,
        placement_version: u64,
        layer_id: u32,
        hidden_dim: u32,
        hidden_dtype: ExpertV2Dtype,
        hidden_row_stride_bytes: u32,
        stream_row_offset: u32,
        row_count: u32,
        hidden_payload: Vec<u8>,
        final_frame: bool,
    ) -> Result<Self> {
        let request = Self {
            header: ExpertProtocolV2RequestHeader {
                request_id,
                placement_version,
                layer_id,
                row_count,
                hidden_dim,
                hidden_dtype,
                hidden_row_stride_bytes,
                // Stream-data frames have no route entries. This field is the
                // offset into the plan's activation-row order.
                route_count: stream_row_offset,
                row_descriptor_bytes: 0,
                route_bytes: 0,
                hidden_payload_bytes: hidden_payload.len() as u64,
                flags: EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA
                    | if final_frame {
                        EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL
                    } else {
                        0
                    },
            },
            rows: Vec::new(),
            routes: Vec::new(),
            hidden_payload: hidden_payload.into(),
            device_payload: None,
            partial: None,
            route_masks: None,
        };
        request.validate()?;
        Ok(request)
    }

    /// Per-expert partial replies in the regions `plan` names (one bit per row).
    pub fn with_partial_replies(mut self, plan: PartialReplyPlan) -> Result<Self> {
        plan.validate(self.rows.len())?;
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
        self.partial = Some(plan);
        self.validate()?;
        Ok(self)
    }

    /// Referenced partial replies (`EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE`): every
    /// compressed record carries its gain. Set after `with_partial_replies`.
    pub fn with_partial_reference(mut self) -> Result<Self> {
        self.header.flags |= super::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE;
        self.validate()?;
        Ok(self)
    }

    pub fn partial_reference(&self) -> bool {
        self.header.flags & super::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE != 0
    }

    /// Attach per-row cold-route bitmasks (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`).
    /// Low `route_count` bits select routes executed by Sparks (`1` = cold/Spark,
    /// `0` = resident on RTX, Spark skips). Upper bits must be zero.
    pub fn with_masked_routes(mut self, masks: Vec<u32>) -> Result<Self> {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
        self.route_masks = Some(masks);
        self.validate()?;
        Ok(self)
    }

    /// Whether `EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES` is set on this request.
    pub fn masked_routes(&self) -> bool {
        masked_routes_enabled(self.header.flags)
    }

    /// The partial reply payload this request asks for, trailers included under the
    /// reference flag; `None` without partial replies.
    pub fn partial_payload_bytes(&self, topk: usize, width: usize) -> Result<Option<usize>> {
        self.partial.as_ref().map(|plan| Ok(plan.layout_with(topk, width, self.partial_reference())?.total))
            .transpose()
    }

    pub fn with_debug_checksum(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM;
        self
    }

    pub fn with_precompile_warmup(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP;
        self
    }

    pub fn with_fp8_e4m3_row_scaled_response(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_ROW_SCALED;
        self
    }

    pub fn with_nvfp4_e2m1_fp8_e4m3_response(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3;
        self
    }

    pub fn with_spark_reduction(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION;
        self
    }

    pub fn with_spark_row_sharded_reduction(mut self) -> Self {
        self.header.flags |= EXPERT_PROTOCOL_V2_FLAG_SPARK_REDUCTION
            | EXPERT_PROTOCOL_V2_FLAG_SPARK_ROW_SHARDED_REDUCTION;
        self
    }

    pub fn set_spark_collective_part_count(&mut self, part_count: usize) -> Result<()> {
        anyhow::ensure!(
            (2..=EXPERT_PROTOCOL_V2_MAX_SPARK_COLLECTIVE_PARTS).contains(&part_count),
            "Spark collective part count {part_count} must be in 2..={EXPERT_PROTOCOL_V2_MAX_SPARK_COLLECTIVE_PARTS}"
        );
        anyhow::ensure!(
            self.spark_row_sharded_reduction_enabled(),
            "striped Spark collective requires row-sharded reduction"
        );
        let encoded =
            u32::try_from(part_count).context("Spark collective part count exceeds u32")?;
        self.header.flags = (self.header.flags
            & !EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_MASK)
            | (encoded << EXPERT_PROTOCOL_V2_SPARK_COLLECTIVE_PART_COUNT_SHIFT);
        self.validate()
    }

    pub fn debug_checksum_enabled(&self) -> bool {
        debug_checksum_enabled(self.header.flags)
    }

    pub fn precompile_warmup_enabled(&self) -> bool {
        precompile_warmup_enabled(self.header.flags)
    }

    pub fn fp8_e4m3_row_scaled_response_enabled(&self) -> bool {
        response_fp8_e4m3_row_scaled_enabled(self.header.flags)
    }

    pub fn nvfp4_e2m1_fp8_e4m3_response_enabled(&self) -> bool {
        response_nvfp4_e2m1_fp8_e4m3_enabled(self.header.flags)
    }

    pub fn stream_plan_enabled(&self) -> bool {
        stream_plan_enabled(self.header.flags)
    }

    pub fn stream_data_enabled(&self) -> bool {
        stream_data_enabled(self.header.flags)
    }

    pub fn stream_final_enabled(&self) -> bool {
        stream_final_enabled(self.header.flags)
    }

    pub fn spark_reduction_enabled(&self) -> bool {
        spark_reduction_enabled(self.header.flags)
    }

    pub fn spark_row_sharded_reduction_enabled(&self) -> bool {
        spark_row_sharded_reduction_enabled(self.header.flags)
    }

    pub fn spark_collective_part_count(&self) -> usize {
        spark_collective_part_count(self.header.flags)
    }

    pub fn stream_data_row_offset(&self) -> Option<usize> {
        self.stream_data_enabled()
            .then_some(self.header.route_count as usize)
    }

    pub fn header_len(&self) -> usize {
        request_header_len_from_flags(self.header.flags)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        let payload = self.host_payload()?;
        self.encode_prefix_into(out)?;
        out.extend_from_slice(payload);
        Ok(())
    }

    /// The payload's byte count, wherever it is kept.
    pub fn payload_len(&self) -> usize {
        self.device_payload.map_or(self.hidden_payload.len(), |payload| payload.bytes)
    }

    /// Where the payload is when it is in device memory instead of `hidden_payload`.
    pub fn device_payload(&self) -> Option<DevicePayload> { self.device_payload }

    /// The payload's host bytes. A request whose payload is in device memory
    /// has none: every path that needs them refuses it here.
    pub fn host_payload(&self) -> Result<&Bytes> {
        anyhow::ensure!(self.device_payload.is_none(),
            "ExpertProtocolV2 request {} keeps its payload in device memory; this path needs host bytes",
            self.header.request_id);
        Ok(&self.hidden_payload)
    }

    /// Replaces the host payload with the same bytes in device memory
    /// (`payload`), which the caller keeps unchanged until every reply to
    /// this request has arrived. The host bytes are dropped unread.
    pub fn with_device_payload(mut self, payload: DevicePayload) -> Result<Self> {
        anyhow::ensure!(self.device_payload.is_none() && payload.bytes() == self.hidden_payload.len(),
            "device payload of {} bytes replaces a {}-byte request payload", payload.bytes(), self.hidden_payload.len());
        self.hidden_payload = Bytes::new();
        self.device_payload = Some(payload);
        self.validate()?;
        Ok(self)
    }

    pub(crate) fn encode_prefix_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        let header_len = self.header_len();
        let wire_bytes = self.wire_stats().wire_bytes;
        let prefix_bytes = wire_bytes
            .checked_sub(self.payload_len())
            .context("ExpertProtocolV2 request prefix byte count underflows")?;
        out.clear();
        if out.capacity() < prefix_bytes {
            out.reserve(prefix_bytes - out.capacity());
        }
        out.extend_from_slice(MAGIC);
        push_u16(out, VERSION);
        push_u16(out, REQUEST_KIND);
        push_u32(out, header_len as u32);
        push_u64(out, self.header.request_id);
        push_u64(out, self.header.placement_version);
        push_u32(out, self.header.layer_id);
        push_u32(out, self.header.row_count);
        push_u32(out, self.header.hidden_dim);
        push_u16(out, self.header.hidden_dtype as u16);
        // Partial-reply wide format (0 without the flag).
        push_u16(out, self.partial.as_ref().map_or(0, |plan| plan.wide as u16));
        push_u32(out, self.header.route_count);
        push_u32(out, self.header.row_descriptor_bytes);
        push_u32(out, self.header.route_bytes);
        push_u64(out, self.header.hidden_payload_bytes);
        push_u64(out, self.wire_stats().logical_payload_bytes as u64);
        push_u64(out, wire_bytes as u64);
        push_u32(out, self.header.flags);
        push_u32(out, self.header.hidden_row_stride_bytes);
        out.resize(header_len, 0);

        for (index, row) in self.rows.iter().enumerate() {
            encode_row_descriptor(
                out,
                row,
                self.partial.as_ref().map_or(0, |plan| plan.regions[index]),
                self.route_masks.as_ref().map_or(0, |masks| masks[index]),
            );
        }
        for route in &self.routes {
            encode_route_entry(out, route);
        }
        out.resize(prefix_bytes, 0);
        if self.debug_checksum_enabled() {
            let checksum = request_checksum(out, &self.hidden_payload);
            out[REQUEST_CHECKSUM_OFFSET..REQUEST_CHECKSUM_OFFSET + CHECKSUM_LEN]
                .copy_from_slice(&checksum);
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN {
            bail!("ExpertProtocolV2 request frame too short: {}", bytes.len());
        }
        let header_len = validate_common_header(bytes, REQUEST_KIND)?;
        let request_id = read_u64(bytes, 16, "request_id")?;
        let placement_version = read_u64(bytes, 24, "placement_version")?;
        let layer_id = read_u32(bytes, 32, "layer_id")?;
        let row_count = read_u32(bytes, 36, "row_count")?;
        let hidden_dim = read_u32(bytes, 40, "hidden_dim")?;
        let hidden_dtype = ExpertV2Dtype::from_u16(read_u16(bytes, 44, "hidden_dtype")?)?;
        let partial_wide = read_u16(bytes, 46, "partial_wide")?;
        let route_count = read_u32(bytes, 48, "route_count")?;
        let row_descriptor_bytes = read_u32(bytes, 52, "row_descriptor_bytes")?;
        let route_bytes = read_u32(bytes, 56, "route_bytes")?;
        let hidden_payload_bytes = read_u64(bytes, 60, "hidden_payload_bytes")?;
        let wire_bytes = read_u64(bytes, 76, "wire_bytes")? as usize;
        let flags = read_u32(bytes, 84, "flags")?;
        let hidden_row_stride_bytes = read_u32(bytes, 88, "hidden_row_stride_bytes")?;
        validate_flags(flags, "request")?;
        validate_header_len(header_len, request_header_len_from_flags(flags))?;
        if bytes.len() < header_len {
            bail!(
                "ExpertProtocolV2 request frame shorter than declared header: frame={} header={header_len}",
                bytes.len()
            );
        }
        if wire_bytes != bytes.len() {
            bail!(
                "ExpertProtocolV2 request wire bytes mismatch: header={} actual={}",
                wire_bytes,
                bytes.len()
            );
        }

        let rows_len = if stream_data_enabled(flags) {
            0
        } else {
            row_count as usize
        };
        let routes_len = if stream_data_enabled(flags) {
            0
        } else {
            route_count as usize
        };
        let row_descriptor_bytes_usize = row_descriptor_bytes as usize;
        let route_bytes_usize = route_bytes as usize;
        let hidden_payload_bytes_usize = checked_usize(hidden_payload_bytes, "hidden payload")?;
        let expected_rows_bytes = rows_len
            .checked_mul(EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN)
            .context("row descriptor byte count overflow")?;
        let expected_route_bytes = routes_len
            .checked_mul(EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN)
            .context("route byte count overflow")?;
        if row_descriptor_bytes_usize != expected_rows_bytes {
            bail!(
                "ExpertProtocolV2 request row descriptor bytes mismatch: header={} expected={expected_rows_bytes}",
                row_descriptor_bytes_usize
            );
        }
        if route_bytes_usize != expected_route_bytes {
            bail!(
                "ExpertProtocolV2 request route bytes mismatch: header={} expected={expected_route_bytes}",
                route_bytes_usize
            );
        }

        let rows_start = header_len;
        let routes_start = rows_start + row_descriptor_bytes_usize;
        let routes_end = routes_start + route_bytes_usize;
        let payload_start = expert_request_payload_offset(header_len, row_descriptor_bytes_usize, route_bytes_usize)
            .context("request metadata extent overflow")?;
        let frame_end = payload_start.checked_add(hidden_payload_bytes_usize)
            .context("request frame extent overflow")?;
        if frame_end != bytes.len() {
            bail!(
                "ExpertProtocolV2 request length mismatch: sections end at {frame_end}, frame has {}",
                bytes.len()
            );
        }
        anyhow::ensure!(bytes[routes_end..payload_start].iter().all(|&byte| byte == 0),
            "request alignment padding must be zero");

        let mut partial = if flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES != 0 {
            Some(PartialReplyPlan { wide: PartialWire::from_u16(partial_wide)?,
                regions: Vec::with_capacity(rows_len) })
        } else {
            if partial_wide != 0 {
                bail!("ExpertProtocolV2 request without partial replies carries partial region data");
            }
            None
        };
        let masked = masked_routes_enabled(flags);
        let mut route_masks = masked.then(|| Vec::with_capacity(rows_len));
        let rows = (0..rows_len)
            .map(|idx| {
                let offset = rows_start + idx * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN;
                let row = decode_row_descriptor(bytes, offset)?;
                let region = decode_row_region(bytes, offset)?;
                if let Some(plan) = &mut partial {
                    if region > 2 {
                        bail!("ExpertProtocolV2 partial region {region} is outside 0..=2");
                    }
                    plan.regions.push(region as u8);
                } else if region != 0 {
                    bail!("ExpertProtocolV2 request without partial replies carries partial region data");
                }
                let mask = decode_row_route_mask(bytes, offset)?;
                validate_row_route_mask(idx, row.route_count, masked, mask)?;
                if let Some(masks) = &mut route_masks {
                    masks.push(mask);
                }
                Ok(row)
            })
            .collect::<Result<Vec<_>>>()?;
        let routes = (0..routes_len)
            .map(|idx| {
                let offset = routes_start + idx * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN;
                decode_route_entry(bytes, offset)
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden_payload = Bytes::copy_from_slice(&bytes[payload_start..frame_end]);

        if debug_checksum_enabled(flags) {
            let expected_checksum = &bytes[REQUEST_CHECKSUM_OFFSET
                ..REQUEST_CHECKSUM_OFFSET
                    .checked_add(CHECKSUM_LEN)
                    .expect("checksum range overflow")];
            let actual_checksum = request_checksum(&bytes[..payload_start], &bytes[payload_start..frame_end]);
            if actual_checksum.as_slice() != expected_checksum {
                bail!("ExpertProtocolV2 request checksum mismatch");
            }
        }

        let request = Self {
            header: ExpertProtocolV2RequestHeader {
                request_id,
                placement_version,
                layer_id,
                row_count,
                hidden_dim,
                hidden_dtype,
                hidden_row_stride_bytes,
                route_count,
                row_descriptor_bytes,
                route_bytes,
                hidden_payload_bytes,
                flags,
            },
            rows,
            routes,
            hidden_payload,
            device_payload: None,
            partial,
            route_masks,
        };
        request.validate()?;
        Ok(request)
    }

    pub fn wire_stats(&self) -> ExpertProtocolV2WireStats {
        ExpertProtocolV2WireStats {
            logical_payload_bytes: self.payload_len(),
            wire_bytes: expert_request_payload_offset(self.header_len(),
                self.rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
                self.routes.len() * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN)
                .expect("validated request metadata") + self.payload_len(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_flags(self.header.flags, "request")?;
        match (&self.partial, self.header.flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES != 0) {
            (Some(plan), true) => plan.validate(self.rows.len())?,
            (None, false) => {}
            _ => bail!("ExpertProtocolV2 partial reply flag and plan disagree"),
        }
        match (&self.route_masks, self.masked_routes()) {
            (Some(masks), true) => {
                if masks.len() != self.rows.len() {
                    bail!(
                        "ExpertProtocolV2 route_masks has {} entries for {} rows",
                        masks.len(),
                        self.rows.len()
                    );
                }
            }
            (None, false) => {}
            _ => bail!("ExpertProtocolV2 masked routes flag and route_masks disagree"),
        }
        if let Some(plan) = &self.partial {
            super::partial_region_records(plan.wide, plan.used_regions(), self.header.hidden_dim as usize,
                self.partial_reference())?;
        }
        let stream_plan = self.stream_plan_enabled();
        let stream_data = self.stream_data_enabled();
        if stream_data {
            if !self.rows.is_empty() || !self.routes.is_empty() {
                bail!("ExpertProtocolV2 stream data frame cannot contain row or route descriptors");
            }
            if self.header.row_count == 0 {
                bail!("ExpertProtocolV2 stream data frame must contain at least one row");
            }
            self.header
                .route_count
                .checked_add(self.header.row_count)
                .context("ExpertProtocolV2 stream data row range overflow")?;
        } else {
            if self.header.row_count as usize != self.rows.len() {
                bail!("ExpertProtocolV2 request row_count does not match rows");
            }
            if self.header.route_count as usize != self.routes.len() {
                bail!("ExpertProtocolV2 request route_count does not match routes");
            }
            if stream_plan && self.rows.is_empty() {
                bail!("ExpertProtocolV2 stream plan must contain at least one row");
            }
        }
        if self.header.hidden_dim == 0 {
            bail!("ExpertProtocolV2 request hidden_dim must be non-zero");
        }
        let logical_row_bytes = self
            .header
            .hidden_dtype
            .row_bytes(self.header.hidden_dim as usize)
            .context("ExpertProtocolV2 request hidden row byte count")?;
        let hidden_row_stride_bytes = self.header.hidden_row_stride_bytes as usize;
        if hidden_row_stride_bytes < logical_row_bytes {
            bail!(
                "ExpertProtocolV2 request hidden row stride bytes {} smaller than logical row bytes {}",
                self.header.hidden_row_stride_bytes,
                logical_row_bytes
            );
        }
        if stream_plan {
            if self.hidden_payload.is_empty() {
                bail!("ExpertProtocolV2 stream plan payload must be non-empty");
            }
        } else {
            let payload_rows = if stream_data {
                self.header.row_count as usize
            } else {
                self.rows.len()
            };
            let expected_payload = payload_rows
                .checked_mul(hidden_row_stride_bytes)
                .context("ExpertProtocolV2 request hidden payload byte count overflow")?;
            if expected_payload != self.payload_len() {
                bail!(
                    "ExpertProtocolV2 request hidden payload bytes mismatch: expected={} actual={}",
                    expected_payload,
                    self.payload_len()
                );
            }
        }
        if self.header.row_descriptor_bytes as usize
            != self.rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN
        {
            bail!("ExpertProtocolV2 request row_descriptor_bytes mismatch");
        }
        if self.header.route_bytes as usize
            != self.routes.len() * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN
        {
            bail!("ExpertProtocolV2 request route_bytes mismatch");
        }
        if self.header.hidden_payload_bytes as usize != self.payload_len() {
            bail!("ExpertProtocolV2 request hidden_payload_bytes mismatch");
        }
        if let Some(payload) = self.device_payload {
            // The checksum and a stream plan are computed from host bytes.
            if !self.hidden_payload.is_empty() || payload.plane == 0 || payload.bytes == 0
                || payload.offset > payload.plane_bytes || payload.bytes > payload.plane_bytes - payload.offset
                || stream_plan || self.debug_checksum_enabled()
            {
                bail!("ExpertProtocolV2 request device payload is invalid for this request");
            }
        }
        let masked = self.masked_routes();
        for (row_index, row) in self.rows.iter().enumerate() {
            let mask = self.route_masks.as_ref().map_or(0, |masks| masks[row_index]);
            validate_row_route_mask(row_index, row.route_count, masked, mask)?;
            let end =
                row.route_offset
                    .checked_add(row.route_count)
                    .context("ExpertProtocolV2 row route range overflow")? as usize;
            if end > self.routes.len() {
                bail!(
                    "ExpertProtocolV2 row {row_index} route range {}..{} exceeds route count {}",
                    row.route_offset,
                    end,
                    self.routes.len()
                );
            }
        }
        for route in &self.routes {
            if route.row_index as usize >= self.rows.len() {
                bail!(
                    "ExpertProtocolV2 route row_index {} exceeds row count {}",
                    route.row_index,
                    self.rows.len()
                );
            }
            if !route.gate_weight.is_finite() {
                bail!("ExpertProtocolV2 route gate_weight must be finite");
            }
        }
        Ok(())
    }

    pub fn wire_bytes_from_header(header: &[u8]) -> Result<usize> {
        if header.len() < EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN {
            bail!(
                "ExpertProtocolV2 request header too short: {}",
                header.len()
            );
        }
        let header_len = validate_common_header(header, REQUEST_KIND)?;
        let flags = read_u32(header, 84, "flags")?;
        validate_flags(flags, "request")?;
        validate_header_len(header_len, request_header_len_from_flags(flags))?;
        checked_usize(read_u64(header, 76, "wire_bytes")?, "request wire bytes")
    }
}

fn default_hidden_row_stride_bytes(hidden_dim: u32, hidden_dtype: ExpertV2Dtype) -> Result<u32> {
    checked_u32(
        hidden_dtype
            .row_bytes(hidden_dim as usize)
            .context("hidden row stride byte count")?,
        "hidden row stride bytes",
    )
}
