use super::*;
use cuteafd_core::{
    plan_completion_first_routes, CompletionRoutePlanEntry, DType, DecodeStep, ExpertBatch,
    ExpertBatchRoute, ExpertHostBatch, GraphBucket, LayerId, LayerWave, ModelFacts, MtpVerifyBlock,
    PlacementPolicy, PositionId, PrefillChunk, Priority, DS4_FLASH_HIDDEN_BF16_BYTES,
    DS4_FLASH_HIDDEN_SIZE, EXPERT_HOSTS,
};

fn request(row_count: usize, source_kind: ExpertV2SourceKind) -> Result<ExpertProtocolV2Request> {
    let hidden_dim = DS4_FLASH_HIDDEN_SIZE as u32;
    let rows = (0..row_count)
        .map(|row| ExpertProtocolV2RowDescriptor {
            row_id: row as u64,
            source_kind,
            source_request_id: 1000 + row as u64,
            token_position: row as u64,
            route_offset: row as u32,
            route_count: 1,
        })
        .collect::<Vec<_>>();
    let routes = (0..row_count)
        .map(|row| ExpertProtocolV2RouteEntry {
            row_index: row as u32,
            expert_id: (row % 256) as u32,
            gate_weight: 1.0,
        })
        .collect::<Vec<_>>();
    let hidden_payload = (0..row_count * DS4_FLASH_HIDDEN_BF16_BYTES)
        .map(|idx| (idx % 251) as u8)
        .collect::<Vec<_>>();
    ExpertProtocolV2Request::new(
        42,
        7,
        13,
        hidden_dim,
        ExpertV2Dtype::Bf16,
        rows,
        routes,
        hidden_payload,
    )
}

#[test]
fn session_shape_has_no_layer_identity_and_sizes_native_payload() -> Result<()> {
    for rows in [1, 80, 4096] {
        let shape = SparkSessionShape::new(rows, 4096, 8, ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
        assert_eq!(shape.route_count, rows * 8);
        assert_eq!(shape.hidden_payload_bytes, u64::from(rows) * 4224);
        let payload = cuteafd_core::expert_geometry::expert_request_payload_offset(
            EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN, rows as usize * 40, rows as usize * 8 * 12).unwrap();
        assert_eq!(shape.request_wire_bytes, payload + rows as usize * 4224);
        assert!(shape.response_wire_bytes >= rows as usize * 4096 * 2 + EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN);
    }
    let mut first = request(1, ExpertV2SourceKind::Decode)?;
    let shape = SparkSessionShape::from_request(&first)?;
    first.header.layer_id = 42;
    first.header.request_id += 1;
    assert_eq!(shape, SparkSessionShape::from_request(&first)?);
    assert!(SparkSessionShape::new(0, 4096, 8, ExpertV2Dtype::Bf16).is_err());
    Ok(())
}

#[test]
fn capacity_error_is_final_empty_and_preserves_request_identity() -> Result<()> {
    let mut request = request(128, ExpertV2SourceKind::Prefill)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    let response = ExpertProtocolV2ResponseRef::row_capacity_error(&request.header, 80, 99)?;
    assert_eq!(response.header.request_id, request.header.request_id);
    assert_eq!(response.header.placement_version, request.header.placement_version);
    assert_eq!(response.header.layer_id, request.header.layer_id);
    assert_eq!(response.header.executor_id, 99);
    assert_eq!(response.header.status, ExpertProtocolV2Status::Error);
    assert!(!response.more_chunks());
    assert!(response.partial_output_payload.is_empty());
    let mut frame = ExpertProtocolV2FrameBuffer::default();
    let encoded = frame.encode_borrowed_response_prefix(&response)?;
    let decoded = ExpertProtocolV2Response::decode(encoded)?;
    assert_eq!(decoded.header, response.header);
    assert_eq!(decoded.header.ensure_success(128).unwrap_err().to_string(),
        "expert worker rejected 128 rows: capacity 80");
    let mut malformed = response.clone();
    malformed.header.status = ExpertProtocolV2Status::Ok;
    assert!(malformed.validate().is_err());
    malformed = response.clone();
    malformed.header.flags |= EXPERT_PROTOCOL_V2_FLAG_RESPONSE_MORE_CHUNKS;
    assert!(malformed.validate().is_err());
    malformed = response.clone();
    malformed.header.row_count = 1;
    assert!(malformed.validate().is_err());
    Ok(())
}

#[test]
fn encode_decode_one_row_flash_request_has_8192_payload_bytes() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?;
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;

    assert_eq!(decoded, request);
    assert_eq!(
        decoded.header.hidden_payload_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES as u64
    );
    assert_eq!(
        decoded.header.hidden_row_stride_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES as u32
    );
    assert_eq!(
        decoded.wire_stats().logical_payload_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES
    );
    assert!(decoded.wire_stats().wire_bytes > decoded.wire_stats().logical_payload_bytes);
    Ok(())
}

#[test]
fn regular_decode_request_roundtrips_spark_reduction_flag() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?.with_spark_reduction();
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert!(decoded.spark_reduction_enabled());
    assert!(view.spark_reduction_enabled());
    assert!(!decoded.stream_plan_enabled());
    assert!(!decoded.stream_data_enabled());
    Ok(())
}

#[test]
fn prefill_request_roundtrips_row_sharded_reduction_flag() -> Result<()> {
    let mut request = request(4, ExpertV2SourceKind::Prefill)?.with_spark_row_sharded_reduction();
    request.set_spark_collective_part_count(2)?;
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert!(decoded.spark_reduction_enabled());
    assert!(decoded.spark_row_sharded_reduction_enabled());
    assert!(view.spark_reduction_enabled());
    assert!(view.spark_row_sharded_reduction_enabled());
    assert_eq!(decoded.spark_collective_part_count(), 2);
    assert_eq!(view.spark_collective_part_count(), 2);
    Ok(())
}

#[test]
fn striped_collective_part_count_requires_row_sharding_and_multiple_parts() -> Result<()> {
    let mut regular = request(4, ExpertV2SourceKind::Prefill)?;
    assert!(regular.set_spark_collective_part_count(2).is_err());

    let mut row_sharded = regular.with_spark_row_sharded_reduction();
    assert!(row_sharded.set_spark_collective_part_count(1).is_err());
    assert!(row_sharded
        .set_spark_collective_part_count(EXPERT_PROTOCOL_V2_MAX_SPARK_COLLECTIVE_PARTS + 1)
        .is_err());
    Ok(())
}

#[test]
fn row_scaled_fp8_response_negotiation_and_payload_roundtrip() -> Result<()> {
    let request = request(2, ExpertV2SourceKind::Prefill)?.with_fp8_e4m3_row_scaled_response();
    let request_wire = request.encode()?;
    let decoded_request = ExpertProtocolV2Request::decode(&request_wire)?;
    let request_view = ExpertProtocolV2RequestView::parse(&request_wire)?;
    assert!(decoded_request.fp8_e4m3_row_scaled_response_enabled());
    assert!(request_view.fp8_e4m3_row_scaled_response_enabled());

    let row_bytes = ExpertV2Dtype::Fp8E4m3RowScaled.row_bytes(DS4_FLASH_HIDDEN_SIZE)?;
    assert_eq!(row_bytes, 4_100);
    let payload = vec![0x35_u8; 2 * row_bytes];
    let response = ExpertProtocolV2Response::new(
        request.header.request_id,
        request.header.placement_version,
        request.header.layer_id,
        2,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Fp8E4m3RowScaled,
        ExpertProtocolV2Status::Ok,
        payload.clone(),
    )?;
    let response_wire = response.encode()?;
    let decoded_response = ExpertProtocolV2Response::decode(&response_wire)?;
    let response_view = ExpertProtocolV2ResponseView::parse(&response_wire)?;
    assert_eq!(decoded_response, response);
    assert_eq!(
        decoded_response.header.output_row_stride_bytes,
        row_bytes as u32
    );
    assert_eq!(
        response_view.partial_output_row_payload(1)?,
        &payload[row_bytes..]
    );
    Ok(())
}

#[test]
fn nvfp4_response_negotiation_and_payload_roundtrip() -> Result<()> {
    let request = request(2, ExpertV2SourceKind::Prefill)?.with_nvfp4_e2m1_fp8_e4m3_response();
    let request_wire = request.encode()?;
    let decoded_request = ExpertProtocolV2Request::decode(&request_wire)?;
    let request_view = ExpertProtocolV2RequestView::parse(&request_wire)?;
    assert!(decoded_request.nvfp4_e2m1_fp8_e4m3_response_enabled());
    assert!(request_view.nvfp4_e2m1_fp8_e4m3_response_enabled());

    let row_bytes = ExpertV2Dtype::Nvfp4E2m1Fp8E4m3.row_bytes(DS4_FLASH_HIDDEN_SIZE)?;
    assert_eq!(row_bytes, 2_304);
    let payload = vec![0x12_u8; 2 * row_bytes];
    let response = ExpertProtocolV2Response::new(
        request.header.request_id,
        request.header.placement_version,
        request.header.layer_id,
        2,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Nvfp4E2m1Fp8E4m3,
        ExpertProtocolV2Status::Ok,
        payload.clone(),
    )?;
    let response_wire = response.encode()?;
    let decoded_response = ExpertProtocolV2Response::decode(&response_wire)?;
    let response_view = ExpertProtocolV2ResponseView::parse(&response_wire)?;
    assert_eq!(decoded_response, response);
    assert_eq!(
        response_view.partial_output_row_payload(1)?,
        &payload[row_bytes..]
    );
    Ok(())
}

#[test]
fn encode_decode_nvfp4_hidden_exchange_uses_packed_values_plus_fp8_scales() -> Result<()> {
    let hidden_dim = DS4_FLASH_HIDDEN_SIZE as u32;
    let row_bytes = ExpertV2Dtype::Nvfp4E2m1Fp8E4m3.row_bytes(hidden_dim as usize)?;
    let payload = vec![7_u8; 2 * row_bytes];
    let request = ExpertProtocolV2Request::new(
        44,
        9,
        13,
        hidden_dim,
        ExpertV2Dtype::Nvfp4E2m1Fp8E4m3,
        (0..2)
            .map(|row| ExpertProtocolV2RowDescriptor {
                row_id: row,
                source_kind: ExpertV2SourceKind::Prefill,
                source_request_id: 1000,
                token_position: row,
                route_offset: 0,
                route_count: 0,
            })
            .collect(),
        Vec::new(),
        payload.clone(),
    )?;
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(row_bytes, 2_304);
    assert_eq!(decoded, request);
    assert_eq!(decoded.header.hidden_row_stride_bytes, row_bytes as u32);
    assert_eq!(view.hidden_row_payload(1)?, &payload[row_bytes..]);
    Ok(())
}

#[test]
fn streamed_ingress_plan_roundtrips_without_treating_plan_as_hidden_rows() -> Result<()> {
    let base = request(3, ExpertV2SourceKind::Prefill)?;
    let plan_payload = vec![0x50, 0x4c, 0x41, 0x4e, 1, 2, 3, 4];
    let plan = ExpertProtocolV2Request::new_stream_plan_with_hidden_stride(
        base.header.request_id,
        base.header.placement_version,
        base.header.layer_id,
        base.header.hidden_dim,
        base.header.hidden_dtype,
        base.header.hidden_row_stride_bytes,
        base.rows,
        base.routes,
        plan_payload.clone(),
    )?
    .with_fp8_e4m3_row_scaled_response()
    .with_spark_reduction()
    .with_debug_checksum();
    let encoded = plan.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(decoded, plan);
    assert!(decoded.stream_plan_enabled());
    assert!(!decoded.stream_data_enabled());
    assert!(view.stream_plan_enabled());
    assert!(decoded.spark_reduction_enabled());
    assert!(view.spark_reduction_enabled());
    assert_eq!(view.hidden_payload(), plan_payload);
    assert!(view.hidden_row_payload(0).is_err());
    view.verify_checksum()?;
    Ok(())
}

#[test]
fn streamed_ingress_data_roundtrips_offset_rows_and_final_marker() -> Result<()> {
    let stride = ExpertV2Dtype::Nvfp4E2m1Fp8E4m3.row_bytes(DS4_FLASH_HIDDEN_SIZE)?;
    let payload = vec![0x37_u8; 2 * stride];
    let data = ExpertProtocolV2Request::new_stream_data(
        91,
        7,
        13,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Nvfp4E2m1Fp8E4m3,
        stride as u32,
        64,
        2,
        payload.clone(),
        true,
    )?
    .with_nvfp4_e2m1_fp8_e4m3_response()
    .with_spark_reduction()
    .with_debug_checksum();
    let encoded = data.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(decoded, data);
    assert!(decoded.stream_data_enabled());
    assert!(decoded.stream_final_enabled());
    assert!(decoded.spark_reduction_enabled());
    assert!(view.spark_reduction_enabled());
    assert_eq!(decoded.stream_data_row_offset(), Some(64));
    assert!(decoded.rows.is_empty());
    assert!(decoded.routes.is_empty());
    assert_eq!(view.stream_data_row_offset(), Some(64));
    assert_eq!(view.hidden_row_payload(1)?, &payload[stride..]);
    assert!(view.row(0).is_err());
    assert!(view.route(0).is_err());
    view.verify_checksum()?;
    Ok(())
}

#[test]
fn streamed_ingress_rejects_conflicting_frame_flags() -> Result<()> {
    let mut request = request(1, ExpertV2SourceKind::Prefill)?;
    request.header.flags =
        EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN | EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA;
    assert!(request.validate().is_err());

    request.header.flags = EXPERT_PROTOCOL_V2_FLAG_STREAM_FINAL;
    assert!(request.validate().is_err());
    Ok(())
}

#[test]
fn streamed_ingress_completion_plan_roundtrips_and_matches_request_routes() -> Result<()> {
    let rows = vec![
        ExpertProtocolV2RowDescriptor {
            row_id: 0,
            source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: 10,
            token_position: 0,
            route_offset: 0,
            route_count: 2,
        },
        ExpertProtocolV2RowDescriptor {
            row_id: 1,
            source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: 10,
            token_position: 1,
            route_offset: 2,
            route_count: 1,
        },
        ExpertProtocolV2RowDescriptor {
            row_id: 2,
            source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: 10,
            token_position: 2,
            route_offset: 3,
            route_count: 1,
        },
    ];
    let routes = vec![
        ExpertProtocolV2RouteEntry {
            row_index: 0,
            expert_id: 5,
            gate_weight: 0.5,
        },
        ExpertProtocolV2RouteEntry {
            row_index: 0,
            expert_id: 9,
            gate_weight: 0.5,
        },
        ExpertProtocolV2RouteEntry {
            row_index: 1,
            expert_id: 5,
            gate_weight: 1.0,
        },
        ExpertProtocolV2RouteEntry {
            row_index: 2,
            expert_id: 9,
            gate_weight: 1.0,
        },
    ];
    let entries = routes
        .iter()
        .map(|route| CompletionRoutePlanEntry {
            row_index: route.row_index as usize,
            expert_id: route.expert_id as usize,
            intermediate_rows: 1_536,
        })
        .collect::<Vec<_>>();
    let completion = plan_completion_first_routes(&entries, rows.len(), 256)?;
    let plan =
        ExpertProtocolV2StreamPlan::from_completion_first(rows.len(), routes.len(), &completion)?;
    plan.validate_against_request(&rows, &routes)?;
    let decoded = ExpertProtocolV2StreamPlan::decode(&plan.encode()?)?;

    assert_eq!(decoded, plan);
    assert_eq!(decoded.activation_row_order, vec![1, 0, 2]);
    assert_eq!(decoded.groups[0].completed_rows, vec![1]);
    assert_eq!(decoded.groups[1].completed_rows, vec![0, 2]);

    let mut mixed_expert_plan = decoded;
    let first = mixed_expert_plan.groups[0].route_indices[1];
    let second = mixed_expert_plan.groups[1].route_indices[0];
    mixed_expert_plan.groups[0].route_indices[1] = second;
    mixed_expert_plan.groups[1].route_indices[0] = first;
    assert!(mixed_expert_plan
        .validate_against_request(&rows, &routes)
        .is_err());
    Ok(())
}

#[test]
fn route_entries_preserve_fp32_gate_weights_on_wire() -> Result<()> {
    let hidden_dim = 2;
    let hidden_payload = vec![0_u8; hidden_dim * ExpertV2Dtype::Bf16.bytes_per_element()];
    let request = ExpertProtocolV2Request::new(
        43,
        8,
        13,
        hidden_dim as u32,
        ExpertV2Dtype::Bf16,
        vec![ExpertProtocolV2RowDescriptor {
            row_id: 0,
            source_kind: ExpertV2SourceKind::Decode,
            source_request_id: 1000,
            token_position: 0,
            route_offset: 0,
            route_count: 1,
        }],
        vec![ExpertProtocolV2RouteEntry {
            row_index: 0,
            expert_id: 17,
            gate_weight: 0.1,
        }],
        hidden_payload,
    )?;
    let expected_gate_bits = 0.1_f32.to_bits();
    let expected_gate = f32::from_bits(expected_gate_bits);
    let encoded = request.encode()?;
    let route_offset =
        EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN + EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN, 12);
    assert_eq!(request.header.route_bytes, 12);
    assert_eq!(
        request.routes[0].gate_weight.to_bits(),
        expected_gate.to_bits()
    );
    assert_eq!(
        &encoded[route_offset + 8..route_offset + 12],
        &expected_gate_bits.to_le_bytes()
    );
    assert_eq!(
        decoded.routes[0].gate_weight.to_bits(),
        expected_gate.to_bits()
    );
    assert_eq!(
        view.route(0)?.gate_weight.to_bits(),
        expected_gate.to_bits()
    );
    assert_eq!(view.route_bytes().len(), EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN);
    Ok(())
}

#[test]
fn request_header_carries_explicit_hidden_stride() -> Result<()> {
    let rows = (0..2)
        .map(|row| ExpertProtocolV2RowDescriptor {
            row_id: row,
            source_kind: ExpertV2SourceKind::Benchmark,
            source_request_id: 99,
            token_position: row,
            route_offset: 0,
            route_count: 0,
        })
        .collect::<Vec<_>>();
    let hidden_payload = vec![3_u8; 2 * 8];
    let request = ExpertProtocolV2Request::new_with_hidden_stride(
        91,
        92,
        3,
        3,
        ExpertV2Dtype::Bf16,
        8,
        rows,
        Vec::new(),
        hidden_payload.clone(),
    )?;
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(decoded, request);
    assert_eq!(decoded.header.hidden_dim, 3);
    assert_eq!(decoded.header.hidden_row_stride_bytes, 8);
    assert_eq!(
        decoded.header.hidden_payload_bytes,
        hidden_payload.len() as u64
    );
    assert_eq!(view.header.hidden_row_stride_bytes, 8);
    assert_eq!(view.hidden_payload(), hidden_payload.as_slice());
    Ok(())
}

#[test]
fn encode_decode_mtp_request_shapes() -> Result<()> {
    for row_count in [1, 2, 4, 8] {
        let request = request(row_count, ExpertV2SourceKind::MtpVerify)?;
        let decoded = ExpertProtocolV2Request::decode(&request.encode()?)?;

        assert_eq!(decoded.rows.len(), row_count);
        assert_eq!(
            decoded.wire_stats().logical_payload_bytes,
            row_count * DS4_FLASH_HIDDEN_BF16_BYTES
        );
        assert!(decoded
            .rows
            .iter()
            .all(|row| row.source_kind == ExpertV2SourceKind::MtpVerify));
    }
    Ok(())
}

#[test]
fn encode_decode_prefill_request_shapes() -> Result<()> {
    for row_count in [16, 64, 256, 512] {
        let request = request(row_count, ExpertV2SourceKind::Prefill)?;
        let decoded = ExpertProtocolV2Request::decode(&request.encode()?)?;

        assert_eq!(decoded.rows.len(), row_count);
        assert_eq!(
            decoded.header.hidden_payload_bytes as usize,
            row_count * DS4_FLASH_HIDDEN_BF16_BYTES
        );
        assert!(decoded
            .rows
            .iter()
            .all(|row| row.source_kind == ExpertV2SourceKind::Prefill));
    }
    Ok(())
}

#[test]
fn malformed_length_is_rejected() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?;
    let mut encoded = request.encode()?;
    encoded.truncate(encoded.len() - 1);

    let err = ExpertProtocolV2Request::decode(&encoded)
        .unwrap_err()
        .to_string();

    assert!(err.contains("wire bytes mismatch") || err.contains("length mismatch"));
    Ok(())
}

#[test]
fn hidden_row_stride_too_small_is_rejected() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?;
    let mut encoded = request.encode()?;
    encoded[88..92].copy_from_slice(&(1_u32).to_le_bytes());

    let err = ExpertProtocolV2Request::decode(&encoded)
        .unwrap_err()
        .to_string();

    assert!(err.contains("hidden row stride"));
    Ok(())
}

#[test]
fn row_descriptor_route_offsets_are_bounds_checked() {
    let mut request = request(2, ExpertV2SourceKind::Prefill).unwrap();
    request.rows[1].route_offset = 2;
    request.rows[1].route_count = 1;

    let err = request.validate().unwrap_err().to_string();

    assert!(err.contains("route range"));
}

#[test]
fn response_encode_decode_reports_wire_and_logical_bytes() -> Result<()> {
    let row_count = 2;
    let payload = vec![7_u8; row_count * DS4_FLASH_HIDDEN_BF16_BYTES];
    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        row_count as u32,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        payload,
    )?;
    let decoded = ExpertProtocolV2Response::decode(&response.encode()?)?;

    assert_eq!(decoded, response);
    assert_eq!(decoded.header.executor_id, 0);
    assert_eq!(decoded.header.output_dim, DS4_FLASH_HIDDEN_SIZE as u32);
    assert_eq!(
        decoded.header.output_row_stride_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES as u32
    );
    assert_eq!(
        decoded.wire_stats().logical_payload_bytes,
        row_count * DS4_FLASH_HIDDEN_BF16_BYTES
    );
    assert!(decoded.wire_stats().wire_bytes > decoded.wire_stats().logical_payload_bytes);
    Ok(())
}

#[test]
fn response_header_carries_explicit_output_shape_and_stride() -> Result<()> {
    let row_count = 3;
    let output_dim = 5;
    let output_row_stride_bytes = 16;
    let payload = vec![11_u8; row_count * output_row_stride_bytes as usize];
    let executor_name = "protocol-v2-test-executor";
    let executor_id = expert_protocol_v2_compact_id(executor_name);
    let response = ExpertProtocolV2Response::new_with_output_stride(
        50,
        51,
        7,
        row_count as u32,
        output_dim,
        ExpertV2Dtype::Bf16,
        output_row_stride_bytes,
        ExpertProtocolV2Status::Ok,
        payload.clone(),
    )?
    .with_executor_name(executor_name);
    let encoded = response.encode()?;
    let decoded = ExpertProtocolV2Response::decode(&encoded)?;
    let view = ExpertProtocolV2ResponseView::parse(&encoded)?;

    assert_eq!(decoded, response);
    assert_eq!(decoded.header.output_dim, output_dim);
    assert_eq!(
        decoded.header.output_row_stride_bytes,
        output_row_stride_bytes
    );
    assert_eq!(decoded.header.output_payload_bytes, payload.len() as u64);
    assert_eq!(decoded.header.executor_id, executor_id);
    assert_eq!(view.header.output_dim, output_dim);
    assert_eq!(view.header.output_row_stride_bytes, output_row_stride_bytes);
    assert_eq!(view.header.executor_id, executor_id);
    assert_eq!(view.partial_output_payload(), payload.as_slice());
    Ok(())
}

#[test]
fn row_indexed_response_chunk_round_trips_without_changing_default_frames() -> Result<()> {
    let response = ExpertProtocolV2Response::new_with_output_stride(
        61,
        62,
        7,
        2,
        2,
        ExpertV2Dtype::Bf16,
        4,
        ExpertProtocolV2Status::Ok,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    )?
    .with_row_indices(vec![7, 2], true)?
    .with_debug_checksum();
    let encoded = response.encode()?;
    let decoded = ExpertProtocolV2Response::decode(&encoded)?;
    let view = ExpertProtocolV2ResponseView::parse(&encoded)?;

    assert_eq!(decoded, response);
    assert!(view.row_indexed());
    assert!(view.more_chunks());
    assert_eq!(view.request_row_index(0)?, 7);
    assert_eq!(view.request_row_index(1)?, 2);
    assert_eq!(view.partial_output_payload(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        encoded.len(),
        response.header_len() + 2 * std::mem::size_of::<u32>() + 8
    );
    view.verify_checksum()?;

    let duplicate = ExpertProtocolV2Response::new(
        61,
        62,
        7,
        2,
        2,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![0; 8],
    )?
    .with_row_indices(vec![3, 3], false);
    assert!(duplicate.is_err());
    Ok(())
}

#[test]
fn default_frames_omit_debug_checksum_from_hot_path() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?;
    let mut encoded_request = request.encode()?;
    assert!(!request.debug_checksum_enabled());
    assert!(!request.precompile_warmup_enabled());
    assert_eq!(request.header_len(), EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN);
    assert_eq!(encoded_request.len(), request.wire_stats().wire_bytes);
    assert_eq!(
        request
            .clone()
            .with_debug_checksum()
            .wire_stats()
            .wire_bytes,
        request.wire_stats().wire_bytes + CHECKSUM_LEN
    );

    let request_view = ExpertProtocolV2RequestView::parse(&encoded_request)?;
    assert!(!request_view.debug_checksum_enabled());
    assert!(!request_view.precompile_warmup_enabled());
    assert_eq!(
        request_view.header_len(),
        EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN
    );
    assert!(request_view
        .verify_checksum()
        .unwrap_err()
        .to_string()
        .contains("debug checksum flag is not set"));
    let payload_start = request_payload_offset(&request);
    encoded_request[payload_start] ^= 0x5a;
    let corrupted_request = ExpertProtocolV2Request::decode(&encoded_request)?;
    assert_ne!(corrupted_request.hidden_payload, request.hidden_payload);

    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        1,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![7_u8; DS4_FLASH_HIDDEN_BF16_BYTES],
    )?;
    let mut encoded_response = response.encode()?;
    assert!(!response.debug_checksum_enabled());
    assert_eq!(
        response.header_len(),
        EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
    );
    assert_eq!(encoded_response.len(), response.wire_stats().wire_bytes);
    assert_eq!(
        response
            .clone()
            .with_debug_checksum()
            .wire_stats()
            .wire_bytes,
        response.wire_stats().wire_bytes + CHECKSUM_LEN
    );

    let response_view = ExpertProtocolV2ResponseView::parse(&encoded_response)?;
    assert!(!response_view.debug_checksum_enabled());
    assert_eq!(
        response_view.header_len(),
        EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
    );
    assert!(response_view
        .verify_checksum()
        .unwrap_err()
        .to_string()
        .contains("debug checksum flag is not set"));
    encoded_response[response.header_len()] ^= 0x5a;
    let corrupted_response = ExpertProtocolV2Response::decode(&encoded_response)?;
    assert_ne!(
        corrupted_response.partial_output_payload,
        response.partial_output_payload
    );
    Ok(())
}

#[test]
fn precompile_warmup_request_flag_keeps_hot_header_shape() -> Result<()> {
    let hot_request = request(1, ExpertV2SourceKind::Decode)?;
    let request = hot_request.clone().with_precompile_warmup();
    let encoded = request.encode()?;
    let decoded = ExpertProtocolV2Request::decode(&encoded)?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert!(request.precompile_warmup_enabled());
    assert!(decoded.precompile_warmup_enabled());
    assert!(view.precompile_warmup_enabled());
    assert!(!request.debug_checksum_enabled());
    assert!(!view.debug_checksum_enabled());
    assert_eq!(request.header_len(), EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN);
    assert_eq!(encoded.len(), hot_request.wire_stats().wire_bytes);
    assert_eq!(
        request.wire_stats().wire_bytes,
        hot_request.wire_stats().wire_bytes
    );
    assert_eq!(
        request.header.flags,
        EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP
    );
    assert!(view
        .verify_checksum()
        .unwrap_err()
        .to_string()
        .contains("debug checksum flag is not set"));
    Ok(())
}

#[test]
fn response_rejects_request_only_precompile_warmup_flag() -> Result<()> {
    let mut response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        1,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![7_u8; DS4_FLASH_HIDDEN_BF16_BYTES],
    )?;
    response.header.flags |= EXPERT_PROTOCOL_V2_FLAG_PRECOMPILE_WARMUP;

    assert!(response
        .encode()
        .unwrap_err()
        .to_string()
        .contains("unknown flags"));
    Ok(())
}

#[test]
fn request_frame_view_borrows_sections_without_decoding_payload() -> Result<()> {
    let request = request(2, ExpertV2SourceKind::Prefill)?.with_debug_checksum();
    let encoded = request.encode()?;
    let view = ExpertProtocolV2RequestView::parse(&encoded)?;

    assert_eq!(view.header, request.header);
    assert_eq!(
        view.row_descriptor_bytes().len(),
        2 * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN
    );
    assert_eq!(
        view.route_bytes().len(),
        2 * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN
    );
    assert_eq!(
        view.hidden_payload().as_ptr(),
        request_payload_ptr(&encoded, &request)
    );
    assert_eq!(view.hidden_payload(), request.hidden_payload.as_ref());
    assert_eq!(view.hidden_row_payload(1)?.as_ptr(), unsafe {
        request_payload_ptr(&encoded, &request).add(DS4_FLASH_HIDDEN_BF16_BYTES)
    });
    assert_eq!(
        view.hidden_row_payload(1)?,
        &request.hidden_payload[DS4_FLASH_HIDDEN_BF16_BYTES..2 * DS4_FLASH_HIDDEN_BF16_BYTES]
    );
    assert!(view
        .hidden_row_payload(2)
        .unwrap_err()
        .to_string()
        .contains("row index"));
    assert_eq!(view.row(1)?.row_id, request.rows[1].row_id);
    assert_eq!(view.route(1)?.expert_id, request.routes[1].expert_id);
    assert_eq!(view.wire_stats(), request.wire_stats());
    assert!(view.debug_checksum_enabled());
    view.verify_checksum()?;
    Ok(())
}

#[test]
fn request_frame_view_checksum_is_explicit_debug_validation() -> Result<()> {
    let request = request(1, ExpertV2SourceKind::Decode)?.with_debug_checksum();
    let mut encoded = request.encode()?;
    let payload_start = request_payload_offset(&request);
    encoded[payload_start] ^= 0x5a;

    let view = ExpertProtocolV2RequestView::parse(&encoded)?;
    assert_ne!(view.hidden_payload(), request.hidden_payload.as_ref());
    assert!(view
        .verify_checksum()
        .unwrap_err()
        .to_string()
        .contains("checksum mismatch"));
    assert!(ExpertProtocolV2Request::decode(&encoded)
        .unwrap_err()
        .to_string()
        .contains("checksum mismatch"));
    Ok(())
}

#[test]
fn request_checksum_covers_header_regions_routes_and_payload() -> Result<()> {
    let request = request(6, ExpertV2SourceKind::Prefill)?
        .with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 0, 1, 1, 1, 0] })?
        .with_debug_checksum();
    let encoded = request.encode()?;
    let prefix = request_payload_offset(&request);
    let mut split_prefix = Vec::new();
    request.encode_prefix_into(&mut split_prefix)?;
    assert_eq!(split_prefix, encoded[..prefix]);
    ExpertProtocolV2RequestView::parse(&encoded)?.verify_checksum()?;
    assert_eq!(ExpertProtocolV2Request::decode(&encoded)?, request);
    for (offset, value) in [
        (16, encoded[16] ^ 1), // request id, still structurally valid
        (46, PartialWire::Fp8 as u8),
        (request.header_len() + 10, 1), // real row region
        (request.header_len() + request.rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 4, 1),
        (prefix, encoded[prefix] ^ 1),
    ] {
        let mut damaged = encoded.clone();
        damaged[offset] = value;
        let view = ExpertProtocolV2RequestView::parse(&damaged)?;
        assert!(view.verify_checksum().unwrap_err().to_string().contains("checksum mismatch"), "offset {offset}");
        assert!(ExpertProtocolV2Request::decode(&damaged).unwrap_err().to_string().contains("checksum mismatch"),
            "offset {offset}");
    }
    Ok(())
}

#[test]
fn response_frame_view_checksum_is_explicit_debug_validation() -> Result<()> {
    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        1,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![7_u8; DS4_FLASH_HIDDEN_BF16_BYTES],
    )?
    .with_debug_checksum();
    let mut encoded = response.encode()?;
    encoded[response.header_len()] ^= 0x5a;

    let view = ExpertProtocolV2ResponseView::parse(&encoded)?;
    assert_ne!(
        view.partial_output_payload(),
        response.partial_output_payload.as_slice()
    );
    assert!(view.debug_checksum_enabled());
    assert!(view
        .verify_checksum()
        .unwrap_err()
        .to_string()
        .contains("checksum mismatch"));
    assert!(ExpertProtocolV2Response::decode(&encoded)
        .unwrap_err()
        .to_string()
        .contains("checksum mismatch"));
    Ok(())
}

#[test]
fn response_frame_view_borrows_payload_without_decoding_owned_vec() -> Result<()> {
    let row_count = 2;
    let payload = vec![7_u8; row_count * DS4_FLASH_HIDDEN_BF16_BYTES];
    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        row_count as u32,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        payload,
    )?
    .with_debug_checksum();
    let encoded = response.encode()?;
    let view = ExpertProtocolV2ResponseView::parse(&encoded)?;

    assert_eq!(view.header, response.header);
    assert_eq!(
        view.partial_output_payload().as_ptr(),
        encoded[response.header_len()..].as_ptr()
    );
    assert_eq!(
        view.partial_output_payload(),
        response.partial_output_payload.as_slice()
    );
    assert_eq!(view.partial_output_row_payload(1)?.as_ptr(), unsafe {
        encoded[response.header_len()..]
            .as_ptr()
            .add(DS4_FLASH_HIDDEN_BF16_BYTES)
    });
    assert_eq!(
        view.partial_output_row_payload(1)?,
        &response.partial_output_payload
            [DS4_FLASH_HIDDEN_BF16_BYTES..2 * DS4_FLASH_HIDDEN_BF16_BYTES]
    );
    assert!(view
        .partial_output_row_payload(2)
        .unwrap_err()
        .to_string()
        .contains("row index"));
    assert_eq!(view.wire_stats(), response.wire_stats());
    assert!(view.debug_checksum_enabled());
    view.verify_checksum()?;
    Ok(())
}

#[test]
fn reusable_frame_buffer_preserves_request_allocation() -> Result<()> {
    let request = request(16, ExpertV2SourceKind::Prefill)?;
    let mut buffer = ExpertProtocolV2FrameBuffer::with_capacity(request.wire_stats().wire_bytes);
    let first_ptr = {
        let frame = buffer.encode_request(&request)?;
        assert_eq!(ExpertProtocolV2Request::decode(frame)?, request);
        frame.as_ptr()
    };
    let first_capacity = buffer.capacity();

    let second_ptr = {
        let frame = buffer.encode_request(&request)?;
        assert_eq!(ExpertProtocolV2Request::decode(frame)?, request);
        frame.as_ptr()
    };

    assert_eq!(second_ptr, first_ptr);
    assert_eq!(buffer.capacity(), first_capacity);
    Ok(())
}

#[test]
fn reusable_frame_buffer_preserves_response_allocation() -> Result<()> {
    let row_count = 4;
    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        row_count,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![9_u8; row_count as usize * DS4_FLASH_HIDDEN_BF16_BYTES],
    )?;
    let mut buffer = ExpertProtocolV2FrameBuffer::with_capacity(response.wire_stats().wire_bytes);
    let first_ptr = {
        let frame = buffer.encode_response(&response)?;
        assert_eq!(ExpertProtocolV2Response::decode(frame)?, response);
        frame.as_ptr()
    };
    let first_capacity = buffer.capacity();

    let second_ptr = {
        let frame = buffer.encode_response(&response)?;
        assert_eq!(ExpertProtocolV2Response::decode(frame)?, response);
        frame.as_ptr()
    };

    assert_eq!(second_ptr, first_ptr);
    assert_eq!(buffer.capacity(), first_capacity);
    Ok(())
}

/// A request whose payload stays in device memory puts the same bytes on the
/// wire ahead of the payload as its host twin, and every path that would
/// read or append host payload bytes refuses it.
#[test]
fn device_payload_request_keeps_the_wire_prefix_and_has_no_host_frame() -> Result<()> {
    let host = request(4, ExpertV2SourceKind::Prefill)?;
    let bytes = host.hidden_payload.len();
    // SAFETY: never sent; only the request's bookkeeping is under test.
    let at = |plane, plane_bytes, bytes| unsafe { crate::DevicePayload::new(plane, plane_bytes, bytes) };
    let plane = at(0x7f00_0000_0100, bytes + 512, bytes);
    let device = host.clone().with_device_payload(plane)?;
    assert!(device.hidden_payload.is_empty());
    assert_eq!(device.device_payload(), Some(plane));
    assert_eq!((device.payload_len(), device.wire_stats()), (bytes, host.wire_stats()));
    assert_eq!(device.header, host.header);

    let mut frame = ExpertProtocolV2FrameBuffer::new();
    let host_prefix = frame.encode_request_prefix(&host)?.to_vec();
    assert_eq!(frame.encode_gathered_request_prefix(&host)?, host_prefix.as_slice());
    assert_eq!(frame.encode_gathered_request_prefix(&device)?, host_prefix.as_slice());
    for error in [frame.encode_request_prefix(&device).map(|_| ()).unwrap_err(),
        frame.encode_request(&device).map(|_| ()).unwrap_err(), device.encode().map(|_| ()).unwrap_err(),
        device.host_payload().map(|_| ()).unwrap_err()] {
        assert!(error.to_string().contains("keeps its payload in device memory"), "{error:#}");
    }

    // The checksum is computed from host bytes; a second or mis-sized plane is refused.
    assert!(host.clone().with_debug_checksum().with_device_payload(plane).is_err());
    assert!(device.clone().with_device_payload(plane).is_err());
    assert!(host.clone().with_device_payload(at(0x7f00_0000_0100, bytes + 512, bytes - 1)).is_err());
    assert!(host.clone().with_device_payload(at(0x7f00_0000_0100, bytes - 1, bytes)).is_err());
    assert!(host.clone().with_device_payload(at(0, bytes + 512, bytes)).is_err());

    // Offset slices inside a single multi-slot backing region preserve prefix and bounds-check cleanly.
    let slice = |offset, region_bytes| unsafe { crate::DevicePayload::at(0x7f00_0000_1000, region_bytes, offset, bytes) };
    let mid = host.clone().with_device_payload(slice(bytes, bytes * 3))?;
    assert_eq!(mid.device_payload().map(|p| (p.plane(), p.plane_bytes(), p.offset(), p.bytes())),
        Some((0x7f00_0000_1000, bytes * 3, bytes, bytes)));
    assert_eq!(frame.encode_gathered_request_prefix(&mid)?, host_prefix.as_slice());
    let tail = host.clone().with_device_payload(slice(bytes * 2, bytes * 3))?;
    assert_eq!(tail.device_payload().unwrap().offset(), bytes * 2);
    assert!(host.clone().with_device_payload(slice(bytes * 2 + 1, bytes * 3)).is_err());
    assert!(host.clone().with_device_payload(slice(usize::MAX, bytes * 3)).is_err());
    assert!(host.with_device_payload(slice(bytes * 3 + 1, bytes * 3)).is_err());
    Ok(())
}

#[test]
fn frame_prefix_encoders_match_full_wire_frames() -> Result<()> {
    let request = request(4, ExpertV2SourceKind::Prefill)?.with_debug_checksum();
    let mut full_request = ExpertProtocolV2FrameBuffer::new();
    let full_request = full_request.encode_request(&request)?.to_vec();
    let mut request_prefix = ExpertProtocolV2FrameBuffer::new();
    let mut split_request = request_prefix.encode_request_prefix(&request)?.to_vec();
    split_request.extend_from_slice(&request.hidden_payload);
    assert_eq!(split_request, full_request);
    assert_eq!(ExpertProtocolV2Request::decode(&split_request)?, request);

    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        4,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![9_u8; 4 * DS4_FLASH_HIDDEN_BF16_BYTES],
    )?
    .with_debug_checksum()
    .with_executor_name("test-executor");
    let mut full_response = ExpertProtocolV2FrameBuffer::new();
    let full_response = full_response.encode_response(&response)?.to_vec();
    let mut response_prefix = ExpertProtocolV2FrameBuffer::new();
    let mut split_response = response_prefix.encode_response_prefix(&response)?.to_vec();
    split_response.extend_from_slice(&response.partial_output_payload);
    assert_eq!(split_response, full_response);
    assert_eq!(ExpertProtocolV2Response::decode(&split_response)?, response);

    let borrowed_response = response.as_borrowed();
    let mut borrowed_prefix = ExpertProtocolV2FrameBuffer::new();
    let mut split_borrowed = borrowed_prefix
        .encode_borrowed_response_prefix(&borrowed_response)?
        .to_vec();
    split_borrowed.extend_from_slice(borrowed_response.partial_output_payload);
    assert_eq!(split_borrowed, full_response);
    assert_eq!(borrowed_response.to_owned()?, response);
    Ok(())
}

#[test]
fn admitted_response_prefix_never_grows_and_rejects_oversized_rows() -> Result<()> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    let endpoint = SparkEndpoint { ring_depth: None, capacity: 640, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
    let mut buffer = ExpertProtocolV2FrameBuffer::for_endpoint_response(endpoint)?;
    assert_eq!(buffer.capacity(), EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN + 640 * 4);
    assert_eq!(buffer.capacity(), endpoint.response_prefix_bytes().unwrap());
    let pointer = buffer.as_ptr();
    for rows in [1, 640, 16, 640, 641] {
        let indices: Vec<_> = (0..rows).collect();
        let response = ExpertProtocolV2Response::new(42, 7, 13, rows, 4096,
            ExpertV2Dtype::Bf16, ExpertProtocolV2Status::Ok,
            vec![0; rows as usize * 8192])?.with_debug_checksum()
            .with_row_indices(indices.clone(), false)?;
        let device = ExpertProtocolV2DeviceResponseRef::new_with_output_stride(42, 7, 13, rows,
            4096, ExpertV2Dtype::Bf16, 8192, ExpertProtocolV2Status::Ok,
            cuteafd_ffi::CuteafdDeviceBuffer { ptr: 0x10_0000_usize as *mut std::ffi::c_void,
                bytes: rows as usize * 8192, device_id: 0, flags: 0 })?
            .with_row_indices(&indices, false)?;
        if rows > endpoint.capacity {
            assert!(buffer.encode_response_prefix(&response).is_err());
            assert!(buffer.encode_borrowed_response_prefix(&response.as_borrowed()).is_err());
            assert!(buffer.encode_device_response_prefix(&device).is_err());
        } else {
            assert_eq!(buffer.encode_response_prefix(&response)?.len(), 128 + rows as usize * 4);
            assert_eq!(buffer.encode_borrowed_response_prefix(&response.as_borrowed())?.len(), 128 + rows as usize * 4);
            assert_eq!(buffer.encode_device_response_prefix(&device)?.len(), 96 + rows as usize * 4);
        }
        assert_eq!(buffer.as_ptr(), pointer);
        assert_eq!(buffer.capacity(), 2688);
    }
    Ok(())
}

#[test]
fn device_response_prefix_matches_host_response_metadata() -> Result<()> {
    let row_indices = [7_u32, 3_u32];
    let payload_bytes = 2 * DS4_FLASH_HIDDEN_BF16_BYTES;
    let host = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        2,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![0_u8; payload_bytes],
    )?
    .with_row_indices(row_indices.to_vec(), false)?
    .with_executor_name("test-executor");
    let device = ExpertProtocolV2DeviceResponseRef::new_with_output_stride(
        42,
        7,
        13,
        2,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        DS4_FLASH_HIDDEN_BF16_BYTES as u32,
        ExpertProtocolV2Status::Ok,
        cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: 0x10_0000_usize as *mut std::ffi::c_void,
            bytes: payload_bytes,
            device_id: 0,
            flags: 0,
        },
    )?
    .with_row_indices(&row_indices, false)?
    .with_executor_name("test-executor");

    let mut host_prefix = ExpertProtocolV2FrameBuffer::new();
    let host_prefix = host_prefix.encode_response_prefix(&host)?.to_vec();
    let mut device_prefix = ExpertProtocolV2FrameBuffer::new();
    let device_prefix = device_prefix
        .encode_device_response_prefix(&device)?
        .to_vec();

    assert_eq!(device_prefix, host_prefix);
    assert_eq!(device.wire_stats(), host.wire_stats());
    Ok(())
}

#[test]
fn frame_arena_preserves_request_response_allocations_and_returns_views() -> Result<()> {
    let request = request(8, ExpertV2SourceKind::MtpVerify)?;
    let response = ExpertProtocolV2Response::new(
        request.header.request_id,
        request.header.placement_version,
        request.header.layer_id,
        request.header.row_count,
        DS4_FLASH_HIDDEN_SIZE as u32,
        ExpertV2Dtype::Bf16,
        ExpertProtocolV2Status::Ok,
        vec![13_u8; 8 * DS4_FLASH_HIDDEN_BF16_BYTES],
    )?;
    let mut arena = ExpertProtocolV2FrameArena::with_capacities(
        request.wire_stats().wire_bytes,
        response.wire_stats().wire_bytes,
    );
    let request_ptr = arena.request_ptr();
    let request_capacity = arena.request_capacity();
    let response_ptr = arena.response_ptr();
    let response_capacity = arena.response_capacity();

    {
        let view = arena.encode_request_view(&request)?;
        assert_eq!(view.header, request.header);
        assert_eq!(view.hidden_payload(), request.hidden_payload.as_ref());
        assert_eq!(view.hidden_payload().as_ptr(), unsafe {
            request_ptr.add(request_payload_offset(&request))
        });
    }
    assert_eq!(arena.request_frame().len(), request.wire_stats().wire_bytes);
    assert_eq!(arena.request_ptr(), request_ptr);
    assert_eq!(arena.request_capacity(), request_capacity);

    {
        let view = arena.encode_response_view(&response)?;
        assert_eq!(view.header, response.header);
        assert_eq!(
            view.partial_output_payload(),
            response.partial_output_payload.as_slice()
        );
        assert_eq!(view.partial_output_payload().as_ptr(), unsafe {
            response_ptr.add(response.header_len())
        });
    }
    assert_eq!(
        arena.response_frame().len(),
        response.wire_stats().wire_bytes
    );
    assert_eq!(arena.response_ptr(), response_ptr);
    assert_eq!(arena.response_capacity(), response_capacity);

    {
        let view = arena.encode_request_view(&request)?;
        assert_eq!(view.wire_stats(), request.wire_stats());
    }
    {
        let view = arena.encode_response_view(&response)?;
        assert_eq!(view.wire_stats(), response.wire_stats());
    }
    assert_eq!(arena.request_ptr(), request_ptr);
    assert_eq!(arena.request_capacity(), request_capacity);
    assert_eq!(arena.response_ptr(), response_ptr);
    assert_eq!(arena.response_capacity(), response_capacity);
    Ok(())
}

#[test]
fn expert_batch_mixed_rows_build_protocol_v2_request() -> Result<()> {
    let batch = mixed_expert_batch()?;
    let routes = routes_for_batch(&batch);
    let hidden_payload = vec![3_u8; batch.num_rows() * batch.hidden_bytes_per_row];
    let request =
        ExpertProtocolV2Request::from_expert_batch(777, &batch, routes, hidden_payload.clone())?;
    let decoded = ExpertProtocolV2Request::decode(&request.encode()?)?;

    assert_eq!(decoded, request);
    assert_eq!(
        decoded.header.placement_version,
        expert_protocol_v2_compact_id("placement-mixed")
    );
    assert_eq!(decoded.header.layer_id, 3);
    assert_eq!(decoded.header.hidden_dim, DS4_FLASH_HIDDEN_SIZE as u32);
    assert_eq!(
        decoded.header.hidden_row_stride_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES as u32
    );
    assert_eq!(decoded.header.hidden_dtype, ExpertV2Dtype::Bf16);
    assert_eq!(decoded.hidden_payload, hidden_payload);
    assert_eq!(
        decoded
            .rows
            .iter()
            .map(|row| row.source_kind)
            .collect::<Vec<_>>(),
        vec![
            ExpertV2SourceKind::Prefill,
            ExpertV2SourceKind::Prefill,
            ExpertV2SourceKind::Prefill,
            ExpertV2SourceKind::Prefill,
            ExpertV2SourceKind::MtpVerify,
            ExpertV2SourceKind::MtpVerify,
            ExpertV2SourceKind::Decode,
        ]
    );
    assert_eq!(decoded.rows[0].route_offset, 0);
    assert_eq!(decoded.rows[4].route_offset, 24);
    assert_eq!(decoded.rows[6].route_offset, 36);
    assert_eq!(decoded.routes.len(), batch.route_count());
    Ok(())
}

#[test]
fn expert_batch_protocol_v2_builder_rejects_misaligned_routes() -> Result<()> {
    let batch = mixed_expert_batch()?;
    let mut routes = routes_for_batch(&batch);
    routes[batch.rows[1].route_offset].row_index = 0;
    let hidden_payload = vec![3_u8; batch.num_rows() * batch.hidden_bytes_per_row];

    let err = ExpertProtocolV2Request::from_expert_batch(777, &batch, routes, hidden_payload)
        .unwrap_err()
        .to_string();

    assert!(err.contains("does not match batch row index"));
    Ok(())
}

#[test]
fn expert_host_batch_builds_compact_protocol_v2_request() -> Result<()> {
    let batch = mixed_expert_batch()?;
    let hosts = expert_hosts();
    let routes = core_routes_for_batch(&batch);
    let host_batch = ExpertHostBatch::from_expert_batch(
        &batch,
        "spark-1",
        &routes,
        &hosts,
        PlacementPolicy::Modulo,
    )?;
    let global_hidden = hidden_payload_for_batch(&batch);
    let compact_hidden = host_batch.compact_hidden_payload(&global_hidden, batch.num_rows())?;
    let request =
        ExpertProtocolV2Request::from_expert_host_batch(778, &host_batch, compact_hidden.clone())?;
    let decoded = ExpertProtocolV2Request::decode(&request.encode()?)?;

    assert_eq!(decoded, request);
    assert_eq!(decoded.header.layer_id, 3);
    assert_eq!(decoded.header.hidden_dim, DS4_FLASH_HIDDEN_SIZE as u32);
    assert_eq!(
        decoded.header.hidden_row_stride_bytes,
        DS4_FLASH_HIDDEN_BF16_BYTES as u32
    );
    assert_eq!(decoded.rows.len(), host_batch.num_rows());
    assert_eq!(decoded.routes.len(), host_batch.route_count());
    assert_eq!(decoded.hidden_payload, compact_hidden);
    assert_eq!(
        decoded
            .rows
            .iter()
            .map(|row| row.row_id)
            .collect::<Vec<_>>(),
        host_batch
            .rows
            .iter()
            .map(|row| row.row_id)
            .collect::<Vec<_>>()
    );
    assert!(decoded
        .routes
        .iter()
        .all(|route| route.row_index < decoded.rows.len() as u32));
    assert!(host_batch.routes.iter().all(|route| {
        cuteafd_core::owner_for_expert(
            host_batch.layer_id.0 as usize,
            route.expert_id,
            batch.routed_experts,
            &hosts,
            PlacementPolicy::Modulo,
        )
        .as_deref()
            == Some("spark-1")
    }));
    Ok(())
}

#[test]
fn expert_host_batch_protocol_v2_response_scatters_to_global_rows() -> Result<()> {
    let batch = mixed_expert_batch()?;
    let hosts = expert_hosts();
    let routes = core_routes_for_batch(&batch);
    let host_batch = ExpertHostBatch::from_expert_batch(
        &batch,
        "spark-1",
        &routes,
        &hosts,
        PlacementPolicy::Modulo,
    )?;
    let global_hidden = hidden_payload_for_batch(&batch);
    let compact_hidden = host_batch.compact_hidden_payload(&global_hidden, batch.num_rows())?;
    let request =
        ExpertProtocolV2Request::from_expert_host_batch(779, &host_batch, compact_hidden)?;
    let response = crate::protocol_v2_synthetic_response(&request)?;
    let encoded_response = response.encode()?;
    let response_view = ExpertProtocolV2ResponseView::parse(&encoded_response)?;
    assert_eq!(
        response_view.partial_output_payload().as_ptr(),
        encoded_response[response_view.header_len()..].as_ptr()
    );
    let partials = (0..response_view.header.row_count as usize)
        .map(|row_index| {
            response_view
                .partial_output_row_payload(row_index)
                .map(|row| row.to_vec())
        })
        .collect::<Result<Vec<_>>>()?;

    let scattered = host_batch.scatter_partial_outputs(&partials, batch.num_rows())?;
    let host_global_rows = host_batch.global_row_indices().collect::<Vec<_>>();
    assert_eq!(partials.len(), host_batch.num_rows());
    for (host_row_index, global_row_index) in host_global_rows.iter().copied().enumerate() {
        assert_eq!(
            scattered[global_row_index].as_deref(),
            Some(partials[host_row_index].as_slice())
        );
        let start = global_row_index * batch.hidden_bytes_per_row;
        assert_ne!(
            partials[host_row_index].as_slice(),
            &global_hidden[start..start + batch.hidden_bytes_per_row]
        );
    }
    for global_row_index in 0..batch.num_rows() {
        if !host_global_rows.contains(&global_row_index) {
            assert!(scattered[global_row_index].is_none());
        }
    }
    Ok(())
}

#[test]
fn expert_host_batches_partition_all_hosts_and_reconstruct_route_counts() -> Result<()> {
    let batch = mixed_expert_batch()?;
    let hosts = expert_hosts();
    let routes = core_routes_for_batch(&batch);
    let global_hidden = hidden_payload_for_batch(&batch);
    let mut routes_by_global_row = vec![0_usize; batch.num_rows()];
    let mut host_touches_by_global_row = vec![0_usize; batch.num_rows()];
    let mut total_host_routes = 0_usize;

    for (host_index, host) in hosts.iter().enumerate() {
        let host_batch = ExpertHostBatch::from_expert_batch(
            &batch,
            host,
            &routes,
            &hosts,
            PlacementPolicy::Modulo,
        )?;
        let compact_hidden = host_batch.compact_hidden_payload(&global_hidden, batch.num_rows())?;
        assert_eq!(
            compact_hidden.len(),
            host_batch.num_rows() * batch.hidden_bytes_per_row
        );
        assert!(host_batch.routes.iter().all(|route| {
            cuteafd_core::owner_for_expert(
                host_batch.layer_id.0 as usize,
                route.expert_id,
                batch.routed_experts,
                &hosts,
                PlacementPolicy::Modulo,
            )
            .as_deref()
                == Some(host.as_str())
        }));

        total_host_routes += host_batch.route_count();
        for row in &host_batch.rows {
            routes_by_global_row[row.global_row_index] += row.route_count;
            host_touches_by_global_row[row.global_row_index] += 1;
        }

        let request = ExpertProtocolV2Request::from_expert_host_batch(
            790 + host_index as u64,
            &host_batch,
            compact_hidden.clone(),
        )?;
        let request_frame = request.encode()?;
        let request_view = ExpertProtocolV2RequestView::parse(&request_frame)?;
        assert_eq!(request_view.hidden_payload(), compact_hidden.as_slice());
        for (host_row_index, row) in host_batch.rows.iter().enumerate() {
            let global_start = row.global_row_index * batch.hidden_bytes_per_row;
            assert_eq!(
                request_view.hidden_row_payload(host_row_index)?,
                &global_hidden[global_start..global_start + batch.hidden_bytes_per_row]
            );
        }

        let response = crate::protocol_v2_synthetic_response(&request)?;
        let encoded_response = response.encode()?;
        let response_view = ExpertProtocolV2ResponseView::parse(&encoded_response)?;
        let partials = (0..host_batch.num_rows())
            .map(|host_row_index| {
                response_view
                    .partial_output_row_payload(host_row_index)
                    .map(|row| row.to_vec())
            })
            .collect::<Result<Vec<_>>>()?;
        let scattered = host_batch.scatter_partial_outputs(&partials, batch.num_rows())?;
        for (host_row_index, row) in host_batch.rows.iter().enumerate() {
            let start = row.global_row_index * batch.hidden_bytes_per_row;
            assert_eq!(
                scattered[row.global_row_index].as_deref(),
                Some(partials[host_row_index].as_slice())
            );
            assert_ne!(
                partials[host_row_index].as_slice(),
                &global_hidden[start..start + batch.hidden_bytes_per_row]
            );
        }
        for (global_row_index, maybe_output) in scattered.iter().enumerate() {
            if !host_batch
                .rows
                .iter()
                .any(|row| row.global_row_index == global_row_index)
            {
                assert!(maybe_output.is_none());
            }
        }
    }

    assert_eq!(total_host_routes, batch.route_count());
    for (row_index, row) in batch.rows.iter().enumerate() {
        assert_eq!(routes_by_global_row[row_index], row.route_count);
        assert!(host_touches_by_global_row[row_index] > 0);
    }
    Ok(())
}

fn mixed_expert_batch() -> Result<ExpertBatch> {
    let graph_bucket = GraphBucket::new(8);
    let prefill = LayerWave::prefill(PrefillChunk::new(
        "request-a",
        "sequence-a",
        LayerId(3),
        PositionId(16),
        4,
        1,
        Priority(1),
        graph_bucket,
        "placement-mixed",
    ));
    let mtp = LayerWave::mtp_verify(MtpVerifyBlock::new(
        "request-a",
        "sequence-a",
        LayerId(3),
        PositionId(20),
        2,
        Some(1),
        Priority(2),
        graph_bucket,
        "placement-mixed",
    ));
    let decode = LayerWave::decode(DecodeStep::new(
        "request-b",
        "sequence-b",
        LayerId(3),
        PositionId(22),
        Some(1),
        Priority(3),
        "placement-mixed",
    ));
    let recipe = ModelFacts::default().quantization_recipe;
    let mut batch =
        ExpertBatch::from_wave_with_envelope(&prefill, DType::Bf16, recipe.clone(), graph_bucket)?;
    batch.try_append_wave(&mtp, DType::Bf16, recipe.clone())?;
    batch.try_append_wave(&decode, DType::Bf16, recipe)?;
    Ok(batch)
}

fn routes_for_batch(batch: &ExpertBatch) -> Vec<ExpertProtocolV2RouteEntry> {
    batch
        .rows
        .iter()
        .enumerate()
        .flat_map(|(row_index, row)| {
            (0..row.route_count).map(move |route| ExpertProtocolV2RouteEntry {
                row_index: row_index as u32,
                expert_id: ((row_index * row.route_count + route) % 256) as u32,
                gate_weight: 1.0 / row.route_count as f32,
            })
        })
        .collect()
}

fn core_routes_for_batch(batch: &ExpertBatch) -> Vec<ExpertBatchRoute> {
    batch
        .rows
        .iter()
        .enumerate()
        .flat_map(|(row_index, row)| {
            (0..row.route_count).map(move |route| ExpertBatchRoute {
                row_index,
                expert_id: (row_index * row.route_count + route) % 256,
                gate_weight: 1.0 / row.route_count as f32,
            })
        })
        .collect()
}

fn hidden_payload_for_batch(batch: &ExpertBatch) -> Vec<u8> {
    let mut payload = vec![0_u8; batch.num_rows() * batch.hidden_bytes_per_row];
    for (row_index, row) in batch.rows.iter().enumerate() {
        let start = row_index * batch.hidden_bytes_per_row;
        payload[start..start + 8].copy_from_slice(&row.row_id.to_le_bytes());
        payload[start + 8..start + 16].copy_from_slice(&row.token_position.0.to_le_bytes());
    }
    payload
}

fn expert_hosts() -> Vec<String> {
    EXPERT_HOSTS.iter().map(|host| (*host).to_owned()).collect()
}

fn request_payload_offset(request: &ExpertProtocolV2Request) -> usize {
    cuteafd_core::expert_geometry::expert_request_payload_offset(request.header_len(),
        request.rows.len() * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN,
        request.routes.len() * EXPERT_PROTOCOL_V2_ROUTE_ENTRY_LEN).unwrap()
}

fn request_payload_ptr<'a>(encoded: &'a [u8], request: &ExpertProtocolV2Request) -> *const u8 {
    encoded[request_payload_offset(request)..].as_ptr()
}

#[test]
fn native_v41_fp32_weights_survive_owned_and_borrowed_frames() -> Result<()> {
    for bits in [
        0x3dcc_cccd,
        0x3f80_0001,
        0x0000_0001,
        0x0080_0001,
        0x7f7f_ffff,
    ] {
        let mut frame = request(1, ExpertV2SourceKind::MtpVerify)?;
        frame.routes[0].gate_weight = f32::from_bits(bits);
        let wire = frame.with_debug_checksum().encode()?;
        assert_eq!(
            ExpertProtocolV2Request::decode(&wire)?.routes[0]
                .gate_weight
                .to_bits(),
            bits
        );
        assert_eq!(
            ExpertProtocolV2RequestView::parse(&wire)?
                .route(0)?
                .gate_weight
                .to_bits(),
            bits
        );
    }
    Ok(())
}

#[test]
fn native_v41_route_planes_roundtrip_as_fp32_without_payload_conversion() -> Result<()> {
    let rows = 16;
    let output_dim = 6 * 5120;
    let payload = (0..rows * output_dim)
        .flat_map(|i| ((i as f32 - 1000.25) / 17.0).to_le_bytes())
        .collect::<Vec<_>>();
    let response = ExpertProtocolV2Response::new(
        42,
        7,
        13,
        rows,
        output_dim,
        ExpertV2Dtype::F32,
        ExpertProtocolV2Status::Ok,
        payload.clone(),
    )?
    .with_debug_checksum();
    let wire = response.encode()?;
    let owned = ExpertProtocolV2Response::decode(&wire)?;
    assert_eq!(owned.header.output_dtype, ExpertV2Dtype::F32);
    assert_eq!(owned.header.output_row_stride_bytes, 6 * 5120 * 4);
    assert_eq!(owned.partial_output_payload, payload);
    let view = ExpertProtocolV2ResponseView::parse(&wire)?;
    assert_eq!(view.header.output_payload_bytes, 16 * 6 * 5120 * 4);
    assert!(ExpertV2Dtype::F32.row_bytes(usize::MAX).is_err());
    Ok(())
}

#[test]
fn native_v41_wire_rejects_previous_signature_and_version() -> Result<()> {
    let mut wire = request(1, ExpertV2SourceKind::Decode)?.encode()?;
    wire[8..10].copy_from_slice(&2_u16.to_le_bytes());
    assert!(ExpertProtocolV2Request::decode(&wire).is_err());
    assert!(ExpertProtocolV2RequestView::parse(&wire).is_err());
    wire[8..10].copy_from_slice(&3_u16.to_le_bytes());
    wire[..8].copy_from_slice(b"CUTEAFD2");
    assert!(ExpertProtocolV2Request::decode(&wire).is_err());
    assert!(ExpertProtocolV2RequestView::parse(&wire).is_err());
    Ok(())
}

#[test]
fn unit_pace_round_trips_in_the_header_tail_and_only_when_set() -> Result<()> {
    let plain = ExpertProtocolV2Response::new_with_output_stride(70, 71, 3, 2, 2, ExpertV2Dtype::Bf16, 4,
        ExpertProtocolV2Status::Ok, vec![9; 8])?.with_executor_name("pace-test");
    let with_pace = plain.clone().with_pace(Some((12_345, 678)));
    let (a, b) = (plain.encode()?, with_pace.encode()?);
    assert_eq!(a.len(), b.len(), "pace lives inside the fixed header");
    assert_eq!(&a[88..96], &[0; 8]);
    assert_eq!(u32::from_le_bytes(b[88..92].try_into()?), 12_345);
    assert_eq!(u32::from_le_bytes(b[92..96].try_into()?), 678);
    let wire_flags = u32::from_le_bytes(b[68..72].try_into()?);
    assert_ne!(wire_flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE, 0);
    assert_eq!(u32::from_le_bytes(a[68..72].try_into()?) & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE, 0);
    let decoded = ExpertProtocolV2Response::decode(&b)?;
    assert_eq!(decoded, with_pace);
    assert_eq!(decoded.header.pace, Some((12_345, 678)));
    // The framing bit never leaks into the decoded flags.
    assert_eq!(decoded.header.flags & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE, 0);
    assert_eq!(ExpertProtocolV2ResponseView::parse(&b)?.header.pace, Some((12_345, 678)));
    assert_eq!(ExpertProtocolV2ResponseView::parse(&b)?.header.flags, plain.header.flags);
    assert_eq!(ExpertProtocolV2Response::decode(&a)?.header.pace, None);
    assert_eq!(ExpertProtocolV2ResponseView::parse_landed_header(&b[..EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN])?.pace,
        Some((12_345, 678)));
    assert_eq!(ExpertProtocolV2ResponseView::parse_landed_header(&a[..EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN])?.pace,
        None);
    Ok(())
}

#[test]
fn checksummed_frames_never_carry_a_unit_pace() -> Result<()> {
    let base = ExpertProtocolV2Response::new_with_output_stride(72, 73, 3, 1, 2, ExpertV2Dtype::Bf16, 4,
        ExpertProtocolV2Status::Ok, vec![1, 2, 3, 4])?;
    for response in [base.clone().with_pace(Some((1, 2))).with_debug_checksum(),
        base.clone().with_debug_checksum().with_pace(Some((1, 2)))] {
        assert_eq!(response.header.pace, None);
        let encoded = response.encode()?;
        assert_eq!(u32::from_le_bytes(encoded[68..72].try_into()?) & EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE, 0);
        assert_eq!(ExpertProtocolV2Response::decode(&encoded)?, response);
    }
    // A forged frame with both bits is refused rather than read as a pace.
    let mut forged = base.with_debug_checksum().encode()?;
    let flags = u32::from_le_bytes(forged[68..72].try_into()?) | EXPERT_PROTOCOL_V2_FLAG_RESPONSE_UNIT_PACE;
    forged[68..72].copy_from_slice(&flags.to_le_bytes());
    assert!(ExpertProtocolV2Response::decode(&forged).is_err());
    assert!(ExpertProtocolV2ResponseView::parse(&forged).is_err());
    Ok(())
}

#[test]
fn mapped_request_padding_aligns_odd_rows_and_sparse_routes() -> Result<()> {
    use cuteafd_core::expert_geometry::expert_request_payload_offset;
    for (rows, topk) in [(1usize, 0usize), (1, 1), (2, 1), (3, 3), (2752, 8), (2688, 8), (2487, 8), (2557, 8)] {
        for debug in [false, true] {
            let descriptors = (0..rows).map(|row| ExpertProtocolV2RowDescriptor {
                row_id: row as u64, source_kind: ExpertV2SourceKind::Prefill,
                source_request_id: 1, token_position: row as u64,
                route_offset: (row * topk) as u32, route_count: topk as u32 }).collect();
            let routes = (0..rows).flat_map(|row| (0..topk).map(move |slot| ExpertProtocolV2RouteEntry {
                row_index: row as u32, expert_id: slot as u32, gate_weight: 1.0 / topk as f32 })).collect();
            let mut request = ExpertProtocolV2Request::new(1, 1, 1, 4096,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32, descriptors, routes, vec![0x5a; rows * 4224])?;
            if debug { request = request.with_debug_checksum(); }
            let wire = request.encode()?;
            let raw = request.header_len() + rows * 40 + rows * topk * 12;
            let offset = expert_request_payload_offset(request.header_len(), rows * 40, rows * topk * 12).unwrap();
            assert_eq!(offset % 16, 0);
            assert!(offset - raw < 16);
            if rows == 2487 { assert_eq!(raw % 16, 8, "old layout reproduces the failing tail"); }
            assert!(wire[raw..offset].iter().all(|&byte| byte == 0));
            let view = ExpertProtocolV2RequestView::parse(&wire)?;
            assert_eq!(view.hidden_payload().as_ptr() as usize - wire.as_ptr() as usize, offset);
            assert_eq!(view.route_bytes().len(), rows * topk * 12);
            assert_eq!(view.hidden_payload(), request.hidden_payload.as_ref());
            assert_eq!(ExpertProtocolV2Request::decode(&wire)?, request);
            assert_eq!(view.wire_stats(), request.wire_stats());
            assert_eq!(wire.len(), offset + rows * 4224);
            if topk == 8 {
                assert_eq!(cuteafd_core::ExpertGeometry::MIMO_V2_FLASH.compact_wire_bytes(rows as u32, false).unwrap().0
                    + if debug { 32 } else { 0 }, wire.len());
            }
            let mut split = ExpertProtocolV2FrameBuffer::default();
            let mut gathered = split.encode_request_prefix(&request)?.to_vec();
            gathered.extend_from_slice(&request.hidden_payload);
            assert_eq!(gathered, wire);
            if raw != offset {
                let mut corrupt = wire.clone(); corrupt[raw] = 1;
                assert!(ExpertProtocolV2RequestView::parse(&corrupt).is_err());
                assert!(ExpertProtocolV2Request::decode(&corrupt).is_err());
            }
            let mut old = wire; old[8..10].copy_from_slice(&4u16.to_le_bytes());
            assert!(ExpertProtocolV2RequestView::parse(&old).unwrap_err().to_string().contains("version 4"));
            assert!(ExpertProtocolV2Request::decode(&old).unwrap_err().to_string().contains("version 4"));
        }
    }
    assert!(expert_request_payload_offset(usize::MAX, 40, 12).is_none());
    Ok(())
}

#[test]
fn partial_reply_regions_ride_in_reserved_fields_and_round_trip() -> Result<()> {
    let regions = vec![0, 2, 1, 1, 2, 0];
    let plain = request(6, ExpertV2SourceKind::Prefill)?;
    let partial = plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: regions.clone() })?;
    assert_ne!(partial.header.flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES, 0);
    let mut bytes = Vec::new();
    partial.encode_into(&mut bytes)?;
    let decoded = ExpertProtocolV2Request::decode(&bytes)?;
    assert_eq!(decoded.partial, Some(PartialReplyPlan { wide: PartialWire::Nvfp4, regions }));
    assert_eq!(decoded, partial);
    // The wide format sits in the header's reserved u16; row regions in each descriptor's.
    assert_eq!(u16::from_le_bytes([bytes[46], bytes[47]]), 1);
    let header_len = EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN;
    assert_eq!(u16::from_le_bytes([bytes[header_len + 2 * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 10],
        bytes[header_len + 2 * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 11]]), 1);
    // Without the flag the reserved fields stay zero and decode unchanged (other families byte-identical).
    let mut plain_bytes = Vec::new();
    plain.encode_into(&mut plain_bytes)?;
    assert_eq!(ExpertProtocolV2Request::decode(&plain_bytes)?.partial, None);
    let fp8 = plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![1; 6] })?;
    let mut fp8_bytes = Vec::new();
    fp8.encode_into(&mut fp8_bytes)?;
    assert_eq!(ExpertProtocolV2Request::decode(&fp8_bytes)?.partial.unwrap().wide, PartialWire::Fp8);
    Ok(())
}

#[test]
fn malformed_partial_region_data_is_refused() -> Result<()> {
    let plain = request(4, ExpertV2SourceKind::Decode)?;
    // Wrong bit count, a bit that is neither 0 nor 1, an unknown wide format.
    assert!(plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0; 3] }).is_err());
    assert!(plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 3, 0, 0] }).is_err());
    let partial = plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0; 4] })?;
    let mut bytes = Vec::new();
    partial.encode_into(&mut bytes)?;
    let header_len = EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN;
    let mut corrupt = bytes.clone();
    corrupt[header_len + 10] = 3;
    assert!(ExpertProtocolV2Request::decode(&corrupt).is_err(), "region 3");
    let mut corrupt = bytes.clone();
    corrupt[46] = 6;
    assert!(ExpertProtocolV2Request::decode(&corrupt).is_err(), "wide format 6");
    // A request without the flag carrying region data or a wide format is refused.
    let mut plain_bytes = Vec::new();
    plain.encode_into(&mut plain_bytes)?;
    let mut stray = plain_bytes.clone();
    stray[header_len + 10] = 1;
    assert!(ExpertProtocolV2Request::decode(&stray).is_err(), "stray region bit");
    let mut stray = plain_bytes.clone();
    stray[46] = 1;
    assert!(ExpertProtocolV2Request::decode(&stray).is_err(), "stray wide format");
    // The flag and the plan must agree.
    let mut flagged = plain.clone();
    flagged.header.flags |= EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
    assert!(flagged.validate().is_err());
    let mut planned = plain.clone();
    planned.partial = Some(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0; 4] });
    assert!(planned.validate().is_err());
    // Partial replies are whole-row requests: no Spark reduction or low-precision combined reply.
    assert!(plain.clone().with_spark_reduction()
        .with_partial_replies(PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0; 4] }).is_err());
    Ok(())
}

#[test]
fn compact_reserved_regions_are_checked_in_every_descriptor() -> Result<()> {
    let plain = request(16, ExpertV2SourceKind::Decode)?;
    let bytes = plain.encode()?;
    assert!(ExpertProtocolV2Request::decode(&bytes)?.partial.is_none());
    assert!(ExpertProtocolV2RequestView::parse(&bytes)?.partial_plan()?.is_none());
    for row in 0..16 {
        for reserved in [1u16, 2, 256, u16::MAX] {
            let mut corrupt = bytes.clone();
            let offset = EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN
                + row * EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 10;
            corrupt[offset..offset + 2].copy_from_slice(&reserved.to_le_bytes());
            assert!(ExpertProtocolV2Request::decode(&corrupt).is_err(), "row {row}: {reserved}");
            assert!(ExpertProtocolV2RequestView::parse(&corrupt).is_err(), "row {row}: {reserved}");
        }
    }
    Ok(())
}

#[test]
fn partial_reply_payload_is_two_aligned_regions_with_stride_zero() -> Result<()> {
    let plan = PartialReplyPlan { wide: PartialWire::Nvfp4, regions: vec![0, 1, 1] };
    let (bf16, wide_at, wide, total) = plan.payload(8, 4096)?;
    assert_eq!((bf16, wide), (8 * 8192, 2 * 8 * 2304));
    assert_eq!(wide_at % EXPERT_PROTOCOL_V2_PARTIAL_REGION_ALIGN, 0);
    assert_eq!(total, wide_at + wide);
    let bf16_only = PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![0; 2] };
    assert_eq!(bf16_only.payload(8, 4096)?.3, 2 * 8 * 8192);
    assert_eq!(PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![1] }.payload(8, 4096)?.2, 8 * 4224);
    // Row-scaled NVFP4: the NVFP4 record plus a 16-byte row scale; region 2 is FP8.
    let row_scaled = PartialReplyPlan { wide: PartialWire::Nvfp4Row, regions: vec![1, 1, 2] };
    assert_eq!(row_scaled.layout(8, 8192)?.bytes, [0, 2 * 8 * 4624, 8 * 8448]);
    assert_eq!(PartialWire::from_u16(PartialWire::Nvfp4Row as u16)?, PartialWire::Nvfp4Row);
    assert_eq!(Some(PartialWire::Nvfp4Row.record_bytes(8192)), cuteafd_core::nvfp4_row::record_bytes(8192));
    assert_eq!(PartialWire::from_u16(PartialWire::I8 as u16)?, PartialWire::I8);
    assert_eq!(Some(PartialWire::I8.record_bytes(8192)), cuteafd_core::i8_row::record_bytes(8192));
    assert!(PartialWire::from_u16(6).is_err());
    // A partial response has stride 0 and is never read per row.
    let mut response = ExpertProtocolV2Response::new_with_output_stride(42, 7, 13, 3, 4096, ExpertV2Dtype::Bf16,
        8192, ExpertProtocolV2Status::Ok, vec![0; 3 * 8192])?;
    response.header.flags |= EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
    response.header.output_row_stride_bytes = 0;
    response.header.output_payload_bytes = total as u64;
    response.partial_output_payload = vec![0; total].into();
    response.validate()?;
    let mut bytes = Vec::new();
    response.encode_into(&mut bytes)?;
    let decoded = ExpertProtocolV2Response::decode(&bytes)?;
    assert_eq!(decoded.partial_output_payload.len(), total);
    let view = ExpertProtocolV2ResponseView::parse(&bytes)?;
    assert!(view.partial_output_row_payload(0).is_err());
    // An ordinary response with stride 0 is still refused.
    let mut ordinary = response.clone();
    ordinary.header.flags &= !EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
    assert!(ordinary.validate().is_err());
    // A partial reply with a nonzero stride is refused.
    let mut strided = response.clone();
    strided.header.output_row_stride_bytes = 8192;
    assert!(strided.validate().is_err());
    Ok(())
}

#[test]
fn partial_reference_needs_partial_replies_and_sizes_each_trailer() -> Result<()> {
    use PartialWire::{Fp8, I6, I8, Nvfp4, Nvfp4Row};
    assert_eq!(PartialWire::from_u16(I6 as u16)?, I6);
    assert_eq!(Some(I6.record_bytes(8192)), cuteafd_core::i6_row::record_bytes(8192));
    assert_eq!(I6.other(), Fp8);
    for (wire, off, on) in [(Fp8, 8448, 8464), (Nvfp4Row, 4624, 4624), (I8, 8576, 8592), (I6, 6416, 6416)] {
        assert_eq!((wire.record_bytes(8192), wire.reference_record_bytes(8192)?), (off, on), "{wire:?}");
        assert_eq!(wire.reference_format().unwrap().record_bytes(8192, true), Some(on), "{wire:?}");
        assert_eq!(wire.reference_format().unwrap().record_bytes(8192, false), Some(off), "{wire:?}");
    }
    assert!(Nvfp4.reference_format().is_none() && Nvfp4.reference_record_bytes(8192).is_err());
    // BF16 records never carry a gain; the compressed region does.
    let plan = PartialReplyPlan { wide: I8, regions: vec![0, 1, 1] };
    assert_eq!(plan.layout_with(8, 8192, true)?.bytes, [8 * 16384, 2 * 8 * 8592, 0]);
    assert_eq!(plan.layout_with(8, 8192, false)?, plan.layout(8, 8192)?);
    // An FP8 plan's region 2 is plain NVFP4: the flag refuses it only where it is used.
    assert_eq!(PartialReplyPlan { wide: Fp8, regions: vec![1, 0] }.layout_with(8, 8192, true)?.bytes[1], 8 * 8464);
    assert!(PartialReplyPlan { wide: Fp8, regions: vec![2] }.layout_with(8, 8192, true).is_err());

    let plain = request(4, ExpertV2SourceKind::Prefill)?;
    assert!(plain.clone().with_partial_reference().is_err(), "a reference without partial replies");
    let referenced = plain.clone().with_partial_replies(PartialReplyPlan { wide: I6, regions: vec![1, 1, 0, 1] })?
        .with_partial_reference()?;
    assert!(referenced.partial_reference());
    let hidden = referenced.header.hidden_dim as usize;
    let i6 = I6.record_bytes(hidden);
    // One BF16 row, then three i6 records from the next 256-byte boundary.
    assert_eq!(referenced.partial_payload_bytes(1, hidden)?, Some((2 * hidden).next_multiple_of(256) + 3 * i6));
    let mut bytes = Vec::new();
    referenced.encode_into(&mut bytes)?;
    let decoded = ExpertProtocolV2Request::decode(&bytes)?;
    assert_eq!(decoded, referenced);
    assert_ne!(decoded.header.flags & EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE, 0);
    assert_eq!(ExpertProtocolV2RequestView::parse(&bytes)?.partial_plan()?, referenced.partial);
    assert!(plain.clone().with_partial_replies(PartialReplyPlan { wide: Nvfp4, regions: vec![1, 0, 0, 0] })?
        .with_partial_reference().is_err(), "plain NVFP4 never carries a reference");
    assert!(plain.clone().with_partial_replies(PartialReplyPlan { wide: Nvfp4, regions: vec![0; 4] })?
        .with_partial_reference().is_ok(), "an unused plain NVFP4 region does not refuse the flag");
    // Without the flag, the same plan has no trailers to size.
    let unreferenced = plain.with_partial_replies(PartialReplyPlan { wide: I8, regions: vec![1; 4] })?;
    assert_eq!(unreferenced.partial_payload_bytes(1, hidden)?, Some(4 * I8.record_bytes(hidden)));

    // Responses echo the flag beside partial replies, never alone; bit 18 stays reserved.
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE,
        "response").is_ok());
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE, "response").is_err());
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE, "request").is_err());
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES | 1 << 18, "request").is_err());
    assert_eq!(EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE, 1 << 22);
    Ok(())
}

#[test]
fn owned_request_and_view_share_one_partial_capability_and_geometry_check() -> Result<()> {
    use PartialWire::{Fp8, I6, I8, Nvfp4, Nvfp4Row};
    // Patch the wide format, the reference flag and hidden_dim of encoded requests: the
    // owned decode, the zero-copy view and `partial_region_records` must agree on each.
    // 2080 and 4064 are multiples of 32 but not of 1024; every patched width is at most the
    // encoded 4096, so the hidden row stride stays large enough.
    let mut cases = 0;
    for regions in [vec![1, 2, 0, 1], vec![0; 4], vec![2, 2, 0, 0], vec![1; 4], vec![0, 1, 0, 0]] {
        let mut bytes = Vec::new();
        request(4, ExpertV2SourceKind::Prefill)?
            .with_partial_replies(PartialReplyPlan { wide: Fp8, regions: regions.clone() })?
            .encode_into(&mut bytes)?;
        let plan_used = PartialReplyPlan { wide: Fp8, regions: regions.clone() }.used_regions();
        for wide in [Nvfp4, Fp8, Nvfp4Row, I8, I6] {
            for reference in [false, true] {
                for hidden in [4096u32, 2080, 4064, 1024] {
                    let mut patched = bytes.clone();
                    patched[46..48].copy_from_slice(&(wide as u16).to_le_bytes());
                    let flags = u32::from_le_bytes(patched[84..88].try_into().unwrap());
                    let flags = if reference { flags | EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE }
                        else { flags & !EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE };
                    patched[84..88].copy_from_slice(&flags.to_le_bytes());
                    patched[40..44].copy_from_slice(&hidden.to_le_bytes());
                    let expected = partial_region_records(wide, plan_used, hidden as usize, reference).is_ok();
                    let owned = ExpertProtocolV2Request::decode(&patched);
                    let view = ExpertProtocolV2RequestView::parse(&patched);
                    assert_eq!((owned.is_ok(), view.is_ok()), (expected, expected),
                        "{wide:?} regions {regions:?} reference {reference} hidden {hidden}: owned {:?} view {:?}",
                        owned.err(), view.err());
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 5 * 5 * 2 * 4);
    // The check itself: a used region refuses a width its codec does not write, an unused
    // one never does, and plain NVFP4 refuses the reference only where it is used.
    for wide in [Nvfp4Row, I8, I6] {
        assert!(partial_region_records(wide, [false, true, false], 2080, false).is_err(), "{wide:?}");
        assert!(partial_region_records(wide, [true, false, true], 2080, false).is_ok(), "{wide:?}");
        assert_eq!(partial_region_records(wide, [false, true, false], 8192, false)?[1], wide.record_bytes(8192));
    }
    assert!(partial_region_records(Fp8, [false, false, true], 8192, true).is_err());
    assert!(partial_region_records(Fp8, [false, true, false], 8192, true).is_ok());
    assert!(partial_region_records(Fp8, [false, true, false], 2080, false).is_ok());
    assert!(partial_region_records(Fp8, [false, true, false], 2080, true).is_err(), "referenced FP8 is 1024-wide");
    assert!(partial_region_records(Nvfp4, [true, false, false], 4064, true).is_ok(), "all-BF16 accepts the flag");
    assert!(PartialReplyPlan { wide: I8, regions: vec![1] }.layout(8, 2080).is_err());
    assert!(PartialReplyPlan { wide: I8, regions: vec![0] }.layout(8, 2080).is_ok());
    Ok(())
}

#[test]
fn all_three_partial_regions_have_disjoint_aligned_extents() -> Result<()> {
    for wide in [PartialWire::Fp8, PartialWire::Nvfp4] {
        let plan = PartialReplyPlan { wide, regions: vec![2, 0, 1, 2, 0, 1] };
        let layout = plan.layout(3, 32)?;
        assert_eq!(layout.bytes, [384, 6 * wide.record_bytes(32), 6 * wide.other().record_bytes(32)]);
        assert_eq!(layout.offsets[0], 0);
        for i in 1..3 {
            assert_eq!(layout.offsets[i] % 256, 0);
            assert!(layout.offsets[i] >= layout.offsets[i - 1] + layout.bytes[i - 1]);
        }
        assert_eq!(layout.total, layout.offsets[2] + layout.bytes[2]);
        let only_other = PartialReplyPlan { wide, regions: vec![2] }.layout(3, 32)?;
        assert_eq!(only_other.offsets, [0; 3]);
        assert_eq!(only_other.total, 3 * wide.other().record_bytes(32));
        assert!(plan.layout(usize::MAX, 32).is_err());
        assert!(plan.layout(1, usize::MAX - 31).is_err());
        assert!(plan.layout(0, 32).is_err());
        assert!(plan.layout(1, 16).is_err());
    }
    Ok(())
}

#[test]
fn request_view_reads_and_validates_partial_regions() -> Result<()> {
    let plain = request(5, ExpertV2SourceKind::Prefill)?;
    let partial = plain.clone().with_partial_replies(PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![1, 0, 2, 1, 0] })?;
    let mut bytes = Vec::new();
    partial.encode_into(&mut bytes)?;
    let view = ExpertProtocolV2RequestView::parse(&bytes)?;
    assert!(view.partial_replies());
    assert_eq!(view.partial_plan()?, partial.partial);
    assert_eq!((0..5).map(|r| view.row_region(r).unwrap()).collect::<Vec<_>>(), [1, 0, 2, 1, 0]);
    // The zero-copy view refuses what the owned decode refuses.
    let header_len = EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN;
    let mut corrupt = bytes.clone();
    corrupt[header_len + EXPERT_PROTOCOL_V2_ROW_DESCRIPTOR_LEN + 10] = 7;
    assert!(ExpertProtocolV2RequestView::parse(&corrupt).is_err());
    let mut plain_bytes = Vec::new();
    plain.encode_into(&mut plain_bytes)?;
    let view = ExpertProtocolV2RequestView::parse(&plain_bytes)?;
    assert!(!view.partial_replies() && view.partial_plan()?.is_none());
    let mut stray = plain_bytes.clone();
    stray[header_len + 10] = 1;
    assert!(ExpertProtocolV2RequestView::parse(&stray).is_err());
    Ok(())
}

#[test]
fn ernie_session_budgets_bf16_requests_and_indexed_f32_replies() -> Result<()> {
    let geometry = cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
    for rows in [1, 1023, 1024, 2048, 2752, 4096] {
        let shape = SparkSessionShape::for_geometry(rows, geometry, ExpertV2Dtype::Bf16)?;
        let endpoint = cuteafd_core::SparkEndpoint { capacity: rows, ingress: cuteafd_core::SparkIngress::Bf16,
            ring_depth: None, partial_reply_bytes: None };
        assert_eq!(shape.hidden_row_stride_bytes, 4096);
        assert_eq!(shape.response_wire_bytes, 96 + rows as usize * (8192 + 4));
        assert_eq!(endpoint.wire_bytes(geometry), Some((shape.request_wire_bytes, shape.response_wire_bytes)));
        assert!(SparkSessionShape::for_geometry(rows, geometry, ExpertV2Dtype::F32).is_err());
        assert!(cuteafd_core::SparkEndpoint { partial_reply_bytes: Some(4), ..endpoint }.wire_bytes(geometry).is_none());
    }
    Ok(())
}

#[test]
fn masked_routes_wire_layout_preserves_length_partial_region_and_rejects_stray_bits() -> Result<()> {
    let base = request(3, ExpertV2SourceKind::Decode)?;
    let plain_frame = base.encode()?;
    assert_eq!(EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, 1 << 23);

    // Every row in `request(...)` has route_count == 1 (bit 0 allowed; bits 1..32 stray).
    let masked = base.clone().with_masked_routes(vec![0, 1, 0])?;
    let masked_frame = masked.encode()?;
    // Exact frame length and zero alignment padding unchanged (#1520 §5.4).
    assert_eq!(masked_frame.len(), plain_frame.len());
    assert_eq!(masked.wire_stats(), base.wire_stats());

    // Roundtrip through both owned decode and zero-copy view.
    let decoded = ExpertProtocolV2Request::decode(&masked_frame)?;
    assert_eq!(decoded, masked);
    assert!(decoded.masked_routes());
    assert_eq!(decoded.route_masks.as_deref(), Some(&[0u32, 1, 0][..]));
    let view = ExpertProtocolV2RequestView::parse(&masked_frame)?;
    assert!(view.masked_routes());
    assert_eq!(
        (0..3).map(|r| view.row_route_mask(r).unwrap()).collect::<Vec<_>>(),
        [0, 1, 0]
    );

    // Byte +36 holds the mask; byte +10 preserves partial-reply regions simultaneously!
    let with_partial = base
        .clone()
        .with_partial_replies(PartialReplyPlan { wide: PartialWire::Fp8, regions: vec![0, 1, 2] })?
        .with_masked_routes(vec![1, 0, 1])?;
    let partial_frame = with_partial.encode()?;
    assert_eq!(partial_frame.len(), plain_frame.len());
    let partial_view = ExpertProtocolV2RequestView::parse(&partial_frame)?;
    assert!(partial_view.partial_replies() && partial_view.masked_routes());
    assert_eq!((0..3).map(|r| partial_view.row_region(r).unwrap()).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!((0..3).map(|r| partial_view.row_route_mask(r).unwrap()).collect::<Vec<_>>(), [1, 0, 1]);
    assert_eq!(ExpertProtocolV2Request::decode(&partial_frame)?, with_partial);

    // Stray bit (>= route_count) fails closed in builder, decode, and view!
    assert!(base.clone().with_masked_routes(vec![0b10, 0, 0]).is_err());
    let header_len = EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN;
    let mut stray_masked = masked_frame.clone();
    stray_masked[header_len + 36..header_len + 40].copy_from_slice(&0b10u32.to_le_bytes());
    assert!(ExpertProtocolV2Request::decode(&stray_masked).is_err());
    assert!(ExpertProtocolV2RequestView::parse(&stray_masked).is_err());

    // Unflagged nonzero +36 fails closed in decode and view!
    let mut unflagged_nonzero = plain_frame.clone();
    unflagged_nonzero[header_len + 36..header_len + 40].copy_from_slice(&1u32.to_le_bytes());
    assert!(ExpertProtocolV2Request::decode(&unflagged_nonzero).is_err());
    assert!(ExpertProtocolV2RequestView::parse(&unflagged_nonzero).is_err());

    // Flag/field disagreement and streamed ingress fail closed.
    let mut wrong_len = base.clone();
    wrong_len.header.flags |= EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
    wrong_len.route_masks = Some(vec![0, 1]);
    assert!(wrong_len.validate().is_err());
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, "request").is_ok());
    assert!(validate_flags(EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES, "response").is_ok());
    assert!(validate_flags(
        EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES | EXPERT_PROTOCOL_V2_FLAG_STREAM_PLAN,
        "request"
    ).is_err());
    assert!(validate_flags(
        EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES | EXPERT_PROTOCOL_V2_FLAG_STREAM_DATA,
        "request"
    ).is_err());
    Ok(())
}
