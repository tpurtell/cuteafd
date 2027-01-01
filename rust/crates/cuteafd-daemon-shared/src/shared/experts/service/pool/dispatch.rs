//! Drive the production worker with the sealed Nano mount and committed push.
use super::{Execution, LoadedRank, Weights};
use crate::shared::{
    experts::execution::HostExpertExchange,
    memory::{HostAllocation, TEST},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExecutionOwner, ExpertGeometry};
use cuteafd_ffi::{
    memory_ledger::{self, Space},
    native_library_lifetime_fixture::Fixture,
    thp_arena::unregistered_thp_bytes,
    NativeLibrary,
};
use cuteafd_transport::remote_arena::control::test_fabric::{
    RefusingThpSystem, SyntheticThpSystem,
};
use cuteafd_transport::{
    expert::{BackboneRequest, SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
};
use std::net::TcpStream;

const G: ExpertGeometry = ExpertGeometry::NEMOCHONK_NANO;

fn frame(kind: ExpertV2SourceKind, masks: Option<[u32; 2]>) -> Result<Vec<u8>> {
    let mut request = ExpertProtocolV2Request::new(
        91,
        17,
        3,
        G.hidden,
        ExpertV2Dtype::Bf16,
        (0u32..2)
            .map(|row| ExpertProtocolV2RowDescriptor {
                row_id: row.into(),
                source_kind: kind,
                source_request_id: 1,
                token_position: row.into(),
                route_offset: row * G.topk,
                route_count: G.topk,
            })
            .collect(),
        (0..2 * G.topk)
            .map(|route| {
                let slot = route % G.topk;
                // A zero gate does not authorize skipping a cold, enabled ID.
                ExpertProtocolV2RouteEntry {
                    row_index: route / G.topk,
                    expert_id: match slot {
                        0 => 2,
                        2 => 0,
                        other => other,
                    },
                    gate_weight: if slot == 2 { 0.0 } else { 0.125 },
                }
            })
            .collect(),
        vec![0x34; 2 * G.row_bytes() as usize],
    )?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    if let Some(masks) = masks {
        request = request.with_masked_routes(masks.to_vec())?;
    }
    request.encode()
}

pub(super) fn check(
    loaded: &mut LoadedRank<'_>,
    fixture: &Fixture,
    stream: &TcpStream,
    modules: &[NativeLibrary],
) -> Result<()> {
    let rank = &loaded.verified;
    let library = loaded.device.library;
    let empty = rank.resident.layers()[&3].mount().projections().is_empty();
    let executor = SparkWorld::canonical(rank.world)?
        .topology()
        .executor_id(rank.rank)?;
    let launches = || -> Result<_> {
        let mut records = Vec::new();
        for module in modules {
            records.extend(Fixture::take_exl3_launches(module)?);
        }
        Ok(records)
    };
    let resident = fixture.device_bytes(library, 0)?;
    let (free, total) = library.cuda_physical_memory_info()?;
    let workspace = loaded.workspace()?;
    let peak = resident + usize::try_from(workspace.total().unwrap())? + rank.migration_bytes()?;
    let unregistered = unregistered_thp_bytes();
    // The staging window has drained. Admission includes both actual return
    // roots and the unspent MR reserve, with the live resident charged once.
    if empty {
        fixture.configure_memory_usage(library, 0, peak - 1, resident)?;
        let error = loaded
            .executions(stream, &SyntheticThpSystem)
            .err()
            .context("bound one byte over the live budget")?;
        ensure!(
            error.to_string().contains("bytes are available"),
            "{error:#}"
        );
        assert_eq!(fixture.device_bytes(library, 0)?, resident);
    }
    fixture.configure_memory_usage(library, 0, peak, resident)?;
    loaded.verified.budget = peak;
    if empty {
        let before = memory_ledger::allocations();
        let error = loaded
            .executions(stream, &RefusingThpSystem)
            .err()
            .context("bound without Spark THP")?;
        assert!(
            error.is::<cuteafd_ffi::thp_arena::ThpArenaError>(),
            "{error:#}"
        );
        assert_eq!(memory_ledger::allocations(), before);
        assert_eq!(unregistered_thp_bytes(), unregistered);
    }
    let payload = 2 * G.row_bytes() as usize;
    let start = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    let mut reply = HostAllocation::new(library, start + payload + 64, TEST)?;
    let slot = library.cuda_host_buffer_device_alias(reply.buffer)?;
    let mut hidden = HostAllocation::new(library, payload, TEST)?;
    let hidden_slot = library.cuda_host_buffer_device_alias(hidden.buffer)?;
    let mut exchange = HostExpertExchange::new(64)?;
    let baseline = memory_ledger::allocations();
    let pinned = || memory_ledger::snapshot().total(Space::Pinned, -1);
    let before = pinned();
    let mut generation = loaded.executions(stream, &SyntheticThpSystem)?;
    let rank = &generation.rank.verified;
    let Weights::Exl3(weights) = &generation.rank.weights else {
        anyhow::bail!("expected FITQ")
    };
    let credit = &mut generation.returns;
    let (image, ready) = rank.landing.views(&mut credit.host)?;
    let stride = usize::try_from(rank.writeback.stride)?;
    assert_eq!(rank.landing.image, 0..stride);
    assert_eq!(rank.landing.ready, stride..stride + 8);
    image[stride - 1] = 0x5a;
    assert_eq!(*ready, 0u64.to_le_bytes());
    assert_eq!(
        fixture.device_extent(library, credit.repack.buffer.ptr as usize)?,
        Some((0, stride))
    );
    assert_eq!(
        unregistered_thp_bytes() - unregistered,
        rank.writeback.landing_bytes
    );
    assert_eq!(
        pinned() - before,
        usize::try_from(workspace.pinned_bytes + rank.writeback.landing_bytes)?
    );
    assert_eq!(
        fixture.device_bytes(library, 0)?,
        resident + workspace.device_bytes as usize + stride
    );
    assert_eq!(generation.owners.len(), 2);
    for (owner, extent) in generation
        .owners
        .iter_mut()
        .zip(rank.model.executions.owners())
    {
        owner.bind_layer(&generation.rank.weights, 0)?;
        let kind = match extent.owner {
            ExecutionOwner::Decode(_) => ExpertV2SourceKind::Decode,
            ExecutionOwner::Prefill => ExpertV2SourceKind::Prefill,
        };
        reply.bytes_mut().fill(0xa5);
        for mask in [None, Some([1, 4])] {
            let bytes = frame(kind, mask)?;
            let request = BackboneRequest::parse(&bytes, 64)?;
            // SAFETY: the frame and the reply stay live until completion.
            let result = unsafe {
                owner.execute_mapped_request(&request, executor, &mut exchange, slot, None)
            };
            let error = result.err().context("accepted a missing contribution")?;
            assert!(error.to_string().contains("cold expert"), "{error:#}");
            assert!(owner.complete()?.is_none() && launches()?.is_empty());
            assert!(reply.bytes().iter().all(|&b| b == 0xa5));
        }
        if !empty {
            // Expert 2 in slot 0, followed by a row with no Spark contribution.
            let bytes = frame(kind, Some([1, 0]))?;
            let request = BackboneRequest::parse(&bytes, 64)?;
            hidden.bytes_mut().copy_from_slice(request.hidden());
            let mapped = (extent.owner == ExecutionOwner::Prefill).then_some(hidden_slot);
            // SAFETY: the mapped input and reply outlive the owner drain.
            unsafe {
                owner.execute_mapped_request(&request, executor, &mut exchange, slot, mapped)?
            }
            .context("missing mapped reply")?;
            owner.synchronize()?;
            assert!(owner.complete()?.is_some());
            let calls = launches()?;
            assert_eq!(calls.iter().map(|c| c.kind).collect::<String>(), "rcs");
            assert_eq!(calls[0].rows, 2);
            let Execution::Exl3(worker) = &*owner else {
                anyhow::bail!("expected EXL3")
            };
            let read = |name: &str| -> Result<Vec<u32>> {
                let (_, plane) = worker
                    .census_views()
                    .into_iter()
                    .find(|(key, _)| key == name)
                    .context("route plane")?;
                assert!(calls[1].ptrs.contains(&(plane.ptr as usize)));
                let mut data = vec![0; 2 * G.topk as usize * 4];
                library.copy_d2h_quiescent(&mut data, plane)?;
                Ok(data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect())
            };
            let ids = read("input.route_ids")?;
            let gates = read("input.route_weights")?;
            assert_eq!((ids[0], gates[0]), (2, 0.125f32.to_bits()));
            assert!(
                ids[1..].iter().all(|&id| id == u32::MAX)
                    && gates[1..].iter().all(|&gate| gate == 0)
            );
            for name in ["descriptor_map", "tier0_w13", "tier0_w2"] {
                assert!(calls[1]
                    .ptrs
                    .contains(&(weights[0].buffer(name)?.ptr as usize)));
            }
        }
        let bytes = frame(kind, Some([0, 0]))?;
        let request = BackboneRequest::parse(&bytes, 64)?;
        reply.bytes_mut().fill(0xa5);
        let prefill = extent.owner == ExecutionOwner::Prefill;
        fixture.hold_device_events(library, 0, prefill)?;
        // SAFETY: the frame and exclusive send slot outlive the owner drain.
        let result =
            unsafe { owner.execute_mapped_request(&request, executor, &mut exchange, slot, None) };
        let ready = owner.unit_ready();
        fixture.hold_device_events(library, 0, false)?;
        let response = result?.context("no zero response")?;
        assert_eq!(
            (response.header.executor_id, response.header.row_count),
            (executor, 2)
        );
        assert_eq!(ready?, !prefill);
        owner.synchronize()?;
        assert!(owner.complete()?.is_some() && owner.complete()?.is_none());
        let end = start + payload;
        assert!(reply.bytes()[..start]
            .iter()
            .chain(&reply.bytes()[end..])
            .all(|&b| b == 0xa5));
        assert!(reply.bytes()[start..end].iter().all(|&b| b == 0));
        exchange.partials.fill(0xa5);
        let mut replies = 0;
        owner.execute_host_chunks(
            &request,
            executor,
            &mut exchange,
            &mut [0; 64],
            1 << 20,
            |reply| {
                assert_eq!(reply.partial_output_payload, vec![0; payload]);
                replies += 1;
                Ok(())
            },
        )?;
        assert_eq!(replies, 1);
        assert!(exchange.partials[payload..].iter().all(|&b| b == 0xa5));
        assert!(launches()?.is_empty());
    }
    assert_eq!(generation.returns.host.as_slice()[stride - 1], 0x5a);
    drop(generation);
    library.release_sync_h2d_staging()?;
    assert_eq!(fixture.device_bytes(library, 0)?, resident);
    assert_eq!(unregistered_thp_bytes(), unregistered);
    assert_eq!(memory_ledger::allocations(), baseline);
    fixture.configure_memory_usage(library, 0, total, total - free)?;
    Ok(())
}
