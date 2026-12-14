//! #667: native MXFP4 merged prefill waves with FP8/NVFP4 replies on one Spark.
use super::*;
use crate::shared::experts::layer::ExpertLayer;
use crate::shared::memory::HostAllocation;
use cuteafd_transport::{expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    ExpertProtocolV2Request, ExpertProtocolV2RequestView, ExpertProtocolV2RowDescriptor, ExpertProtocolV2RouteEntry,
    ExpertV2Dtype, ExpertV2SourceKind, ProtocolV2RequestDevicePayload, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32,
    EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN};

/// Units staged and flushed as one merged wave run the core-only segments
/// program once, then each member's own `expert_reply_native` producer over
/// its rows of the wave's FP32 route plane. Every member's reply must be
/// byte-identical to that unit run alone through the shipped singleton path
/// (ordinary stream pipeline, then the same producer), for the full
/// 8192-row wave in both orders and uneven members. One Spark, one real
/// checkpoint layer for this TP rank, a release-kind native library.
#[test]
#[ignore = "requires an SM121 Spark, a release CUTEAFD_NATIVE_LIB (expert_reply_native_*, native_experts_*_segments_core) with its CUTEAFD_PROGRAMS, CUTEAFD_NATIVE_SNAPSHOT (MXFP4 DeepSeek V4/V4.1), CUTEAFD_NATIVE_WORLD, CUTEAFD_NATIVE_RANK, CUTEAFD_NATIVE_LAYER and CUTEAFD_NATIVE_REPLY (bf16|fp8|nvfp4)"]
fn native_compressed_merged_waves_are_byte_identical_to_singleton_units() -> Result<()> {
    let snapshot = std::env::var("CUTEAFD_NATIVE_SNAPSHOT")?;
    let catalog = cuteafd_loader::read_expert_catalog(std::path::Path::new(&snapshot))?;
    let geometry = catalog.routed_experts().geometry()?;
    cuteafd_core::set_expert_geometry(geometry)
        .map_err(|set| anyhow::anyhow!("process geometry already {set:?}; run this test alone"))?;
    let (dtype, flag) = match std::env::var("CUTEAFD_NATIVE_REPLY")?.as_str() {
        "bf16" => (ExpertV2Dtype::Bf16, 0),
        "fp8" => (ExpertV2Dtype::Fp8E4m3Ue8m0K32, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32),
        "nvfp4" => (ExpertV2Dtype::Nvfp4E2m1Fp8E4m3, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3),
        other => anyhow::bail!("CUTEAFD_NATIVE_REPLY must be bf16, fp8 or nvfp4, not {other}"),
    };
    // SAFETY: this opt-in test accepts only operator-selected trusted build artifacts.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let programs = std::path::PathBuf::from(std::env::var("CUTEAFD_PROGRAMS")?);
    let world: usize = std::env::var("CUTEAFD_NATIVE_WORLD")?.parse()?;
    let rank: usize = std::env::var("CUTEAFD_NATIVE_RANK")?.parse()?;
    let layer: usize = std::env::var("CUTEAFD_NATIVE_LAYER")?.parse()?;
    let unit = 4096u32;
    let weights = vec![ExpertWeights::load(&library, &catalog, ExpertLayer::BackboneSparkTp { layer, world, rank },
        usize::MAX)?];
    let width = weights[0].layer.native_shard()?.width;
    let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: unit, compiled: unit, staging_rows: unit, buffered_units: 3 };
    let mut execution = ExpertWeights::execution_layers(&weights, unit, unit, usize::MAX)?;
    execution.prepare_segments(&programs, extent, [width].into_iter())?;
    execution.prepare_waves(extent)?;
    execution.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    ensure!(execution.waves.is_some() && execution.segments.is_some(), "prefill owner did not prepare merged waves");
    if dtype != ExpertV2Dtype::Bf16 {
        ensure!(execution.native_reply.as_ref().is_some_and(|reply| reply.produces(dtype)),
            "the native library has no {dtype:?} reply producer; build it with CUTEAFD_BUILD_KIND=release");
        ensure!(execution.segments.as_ref().unwrap().has_core(width),
            "PROGRAMS.json has no {}; build it with CUTEAFD_BUILD_KIND=release", native_waves::core_name(
                geometry.family().context("native family")?, width));
    }
    // Every member must select the stream recipe the merged program matches.
    for rows in [unit, 1153] {
        let (kernel, _, _) = execution.execution_state(rows)?;
        let (capacity, output_kind) = (kernel.info().capacity_rows, kernel.output_kind());
        let recipe = execution.reduction_plan.as_ref().map(|plan| plan.stream_recipe(capacity as usize));
        ensure!(matches!(recipe, Some(Some(_))), "{rows} rows run capacity {capacity} ({output_kind:?}) without a \
            merging stream recipe: plan {recipe:?}");
    }
    let (hidden, topk, experts) = (geometry.hidden as usize, geometry.topk as usize, geometry.experts as usize);
    let pitch = hidden + hidden / 32;
    let reply_row = dtype.row_bytes(hidden)?;
    let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    // Every member runs the main stream-recipe kernel alone, so every pair merges.
    let rows = [unit, unit, 2487, 1900, 1153];
    let mut frames = Vec::new();
    let mut replies = Vec::new();
    for (index, &count) in rows.iter().enumerate() {
        // Slots 0/1 on two hot experts shared by every member; the rest spread.
        let ids = (0..count as usize * topk).map(|route| {
            let (row, slot) = (route / topk, route % topk);
            if slot < 2 { slot as u32 } else {
                (2 + (row * 13 + index * 29 + (slot - 2) * ((experts - 2) / topk).max(1)) % (experts - 2)) as u32 }
        }).collect::<Vec<_>>();
        // FP8 E4M3 values with in-range UE8M0 scales (2^-8..2^-1).
        let mut wire = vec![0u8; count as usize * pitch];
        for (row, bytes) in wire.chunks_exact_mut(pitch).enumerate() {
            for (column, value) in bytes[..hidden].iter_mut().enumerate() {
                let code = ((row * 31 + column * 7 + index * 977) % 110) as u8 + 8;
                *value = if (row + column) % 3 == 0 { code | 0x80 } else { code };
            }
            for (group, scale) in bytes[hidden..].iter_mut().enumerate() { *scale = 119 + ((row + group + index) % 8) as u8; }
        }
        let mut owned = ExpertProtocolV2Request::new(900 + index as u64, 17, layer as u32, geometry.hidden,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..count).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row),
                source_kind: ExpertV2SourceKind::Prefill, source_request_id: index as u64,
                token_position: u64::from(row), route_offset: row * topk as u32, route_count: topk as u32 }).collect(),
            ids.iter().enumerate().map(|(route, &expert_id)| ExpertProtocolV2RouteEntry {
                row_index: (route / topk) as u32, expert_id,
                gate_weight: ((route % topk + 1 + index) as f32) / 32.0 }).collect(), wire)?;
        owned.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16 | flag;
        let encoded = owned.encode()?;
        let mut frame = HostAllocation::new(&library, encoded.len(), crate::shared::memory::TEST)?;
        frame.bytes_mut().copy_from_slice(&encoded);
        frames.push(frame);
        replies.push(HostAllocation::new(&library, prefix + count as usize * reply_row + 64, crate::shared::memory::TEST)?);
    }
    let mut exchange = HostExpertExchange::new(unit)?;
    let mut run = |members: &[usize], execution: &mut ExpertExecution<'_, '_>| -> Result<Vec<Vec<u8>>> {
        for &member in members {
            replies[member].bytes_mut().fill(0xa5);
            let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
            let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
            ensure!(request.output_dtype() == dtype, "request reply dtype {:?}", request.output_dtype());
            let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
            let mapped = ProtocolV2RequestDevicePayload {
                hidden_payload: CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
                    bytes: view.hidden_payload().len(), ..alias }, execution_lane: 0,
                response_slot: Some(library.cuda_host_buffer_device_alias(replies[member].buffer)?) };
            // SAFETY: every frame and reply outlives the drain below.
            let response = unsafe { execution.execute_mapped_payload(&request, 1, &mut exchange, mapped)? };
            ensure!(response.is_some(), "member {member} did not take the mapped reply path");
        }
        execution.flush_staged()?;
        execution.synchronize()?;
        while !execution.pending.is_empty() { ensure!(execution.unit_ready()?, "drained unit not ready"); execution.complete()?; }
        members.iter().map(|&member| {
            let end = prefix + rows[member] as usize * reply_row;
            let bytes = replies[member].bytes();
            ensure!(bytes[..prefix].iter().all(|&b| b == 0xa5) && bytes[end..].iter().all(|&b| b == 0xa5),
                "reply guard overwritten");
            Ok(bytes[prefix..end].to_vec())
        }).collect()
    };
    // The shipped singleton path: no staging, the unit's own kernel and producer.
    let staging = execution.waves.take();
    let singles = (0..rows.len()).map(|member| run(&[member], &mut execution).map(|mut out| out.remove(0)))
        .collect::<Result<Vec<_>>>()?;
    execution.waves = staging;
    for single in &singles { ensure!(single.iter().any(|&b| b != 0), "zero singleton reply"); }
    // A lone staged member flushes through the wave's singleton branch.
    for member in 0..rows.len() {
        ensure!(run(&[member], &mut execution)?[0] == singles[member], "staged lone member {member} differs");
    }
    let merged_before = execution.waves.as_ref().unwrap().merged;
    let bypassed_before = execution.waves.as_ref().unwrap().bypassed;
    for pair in [[0usize, 1], [1, 0], [1, 2], [2, 3], [3, 0], [0, 4], [4, 2]] {
        let merged = run(&pair, &mut execution)?;
        for (position, &member) in pair.iter().enumerate() {
            let different = merged[position].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "members {pair:?}: member {member} differs in {different} bytes from its singleton");
        }
        eprintln!("native {dtype:?} merged wave {:?} ({} rows): byte-identical to singletons", pair,
            pair.iter().map(|&m| rows[m]).sum::<u32>());
    }
    let waves = execution.waves.as_ref().unwrap();
    ensure!(waves.merged - merged_before == 7 && waves.bypassed == bypassed_before,
        "every pair must flush as one merged launch ({} merged, {} bypassed)", waves.merged - merged_before,
        waves.bypassed - bypassed_before);
    eprintln!("native {dtype:?} merged waves: {}/{world} rank {rank} width {width} layer {layer}: 5 singletons, 5 staged singletons + 7 waves",
        geometry.family().unwrap_or("?"));
    Ok(())
}
