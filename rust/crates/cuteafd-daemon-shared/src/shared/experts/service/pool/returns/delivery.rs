//! Check the ordered first return on two independently loaded Nano ranks.
use super::{Outbound, Return, VerifiedRank};
use crate::shared::{
    experts::{
        cache::{
            fitq2_repack::{reconstruct_spark_streams_from_inverse_plans, Fitq2InversePlan},
            ExpertCodePair, Fitq2TargetGeometry, PromotionId, ResidentInverse, SlotBundle,
            SwapEpoch,
        },
        service::push::tests::control_pair,
    },
    fitq2_staging::{stage_routed_layer, HostArenaSink},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    memory_ledger, native_library_lifetime_fixture::Fixture, thp_arena::unregistered_thp_bytes,
    NativeLibrary,
};
use cuteafd_loader_placement::{
    formats::fitq2::{plan_partial_routed_layer_staging, ExpertTileOrder},
    plan::checkpoint::CheckpointView,
    push_load::PushClient,
    V41Exl3Layer,
};
use cuteafd_transport::remote_arena::{
    control::test_fabric::{LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem},
    port_budget::{Limits, PortBudget},
    EngineConfig, RegisteredHostBuffer, RemoteArenaClusterClient, SparkControlPeer,
    SparkRemoteArenaHost,
};
use std::{collections::BTreeMap, sync::Arc};

/// Use the checkpoint's partial RTX loader and production inverse, including
/// row scales and rotations. No full Spark layer or second host mirror.
fn inverse(
    view: &CheckpointView,
    fabric: &Arc<MockControlFabric>,
    key: Return,
    rank_bytes: BTreeMap<usize, usize>,
) -> Result<(ResidentInverse, Vec<Arc<RegisteredHostBuffer>>)> {
    let mut sources = Vec::new();
    let mut plans = Vec::new();
    let mut bundle = None;
    for card in 0..2 {
        let layout = plan_partial_routed_layer_staging(
            view,
            &format!("layers.{}", key.layer),
            2,
            card,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &[key.victim],
        )?;
        let mut sink = HostArenaSink::new(layout.arena_layout("routed")?);
        stage_routed_layer(view.snapshot(), &layout, &mut sink)?;
        sink.verify_complete()?;
        let weights = layout
            .arena_regions
            .iter()
            .map(|(name, _)| Ok((name.clone(), sink.view_bytes(name)?.to_vec())))
            .collect::<Result<_>>()?;
        let up = layout
            .projections
            .iter()
            .find(|p| !p.kind.is_down())
            .context("up")?;
        let down = layout
            .projections
            .iter()
            .find(|p| p.kind.is_down())
            .context("down")?;
        let source = SlotBundle {
            fc1_tier: up.tier_index,
            fc1_local: up.tier_slot,
            fc2_tier: down.tier_index,
            fc2_local: down.tier_slot,
        };
        assert_eq!(*bundle.get_or_insert(source), source);
        let codes = ExpertCodePair {
            fc1_marker: up.marker,
            fc2_marker: down.marker,
        };
        let slots = layout
            .mount()
            .slot_layout(V41Exl3Layer::Backbone(key.layer))?;
        let target = Fitq2TargetGeometry::from_routed_shard(
            key.layer,
            2,
            card,
            layout.hidden,
            layout.global_intermediate,
            layout.experts,
            layout.gated,
            layout.tile_order,
            slots.tiers,
            slots.projection_counts,
        )?;
        let plan = Fitq2InversePlan::build(&target, 2, 2, key.victim, codes, source)?;
        let mut out = RegisteredHostBuffer::allocate_and_register(
            plan.outbound_staging_bytes,
            fabric.initiator_driver(),
        )?;
        plan.execute_cpu(&weights, out.as_mut_slice())?;
        sources.push(Arc::new(out));
        plans.push(plan);
    }
    Ok((
        ResidentInverse {
            layer_epoch: key.before,
            source: bundle.unwrap(),
            cards: plans,
            rank_bytes,
        },
        sources,
    ))
}

pub(in crate::shared::experts::service::pool) enum Case {
    LostGrant,
    Delivered,
    FailedDrain,
}

/// The failed-drain case runs last in the isolated process.
pub(in crate::shared::experts::service::pool) fn check(
    [first, second]: [VerifiedRank; 2],
    view: &CheckpointView,
    fixture: &Fixture,
    library: &NativeLibrary,
    case: Case,
) -> Result<()> {
    let fail_drain = matches!(case, Case::FailedDrain);
    let key = Return {
        id: PromotionId(23),
        before: SwapEpoch(0),
        layer: 3,
        promote: 2,
        victim: 0,
    };
    let bytes = usize::try_from(first.writeback.landing_bytes)?;
    let stride = first.writeback.stride;
    let rank_bytes = [&first, &second]
        .iter()
        .map(|r| {
            Ok((
                r.rank,
                usize::try_from(r.return_extent(key.layer, key.victim)?.end)?,
            ))
        })
        .collect::<Result<_>>()?;
    let fabric = MockControlFabric::new();
    let (mut plan, sources) = inverse(view, &fabric, key, rank_bytes)?;
    let slots = sources
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.as_slice()))
        .collect();
    let expected =
        reconstruct_spark_streams_from_inverse_plans(&plan.cards, &slots, &plan.rank_bytes)?;

    fixture.configure_memory(library, 0, 1 << 30)?;
    let baseline = memory_ledger::allocations();
    let (_a, mut stream_a) = control_pair()?;
    let (_b, mut stream_b) = control_pair()?;
    let mut a = first.load(library, &mut stream_a, &PushClient::default())?;
    let mut b = second.load(library, &mut stream_b, &PushClient::default())?;
    let extent = a.verified.return_extent(key.layer, key.victim)?;
    // Same-width resident victim, changed descriptor, then a different
    // tier marker without changing any payload lengths.
    assert!(a
        .return_slot(
            Return {
                victim: key.promote,
                ..key
            },
            &extent
        )
        .is_err());
    let layout = |rank: &mut super::LoadedRank<'_>, tier: bool| {
        let super::super::Weights::Exl3(weights) = &mut rank.weights else {
            unreachable!()
        };
        let layout = &mut std::rc::Rc::get_mut(weights).unwrap()[0].layout;
        if tier {
            layout.tiers.swap(0, 1);
        } else {
            let descriptors = layout
                .buffers
                .iter_mut()
                .find(|b| b.name == "descriptor_map")
                .unwrap();
            descriptors.initial_words[layout.experts + key.promote] ^= 1;
        }
    };
    for tier in [false, true] {
        layout(&mut a, tier);
        assert!(a.return_slot(key, &extent).is_err());
        layout(&mut a, tier);
    }
    a.return_slot(key, &extent)?;
    let host = |rank, session| {
        SparkRemoteArenaHost::new(rank, session, fabric.responder_driver(rank, true), None)
    };
    let mut workers = [
        a.executions(&stream_a, &SyntheticThpSystem)?
            .arm_writeback(host(0, 11))?,
        b.executions(&stream_b, &SyntheticThpSystem)?
            .arm_writeback(host(1, 12))?,
    ];
    let servers =
        [0, 1].map(|i| LoopbackSparkControlServer::spawn_serial(Arc::clone(&workers[i].transport)));
    let peers = [0, 1].map(|rank| SparkControlPeer {
        rank,
        worker_session_id: 11 + rank as u64,
        addr: servers[rank].addr,
    });
    let before_attach = memory_ledger::allocations();
    let mut attached = RemoteArenaClusterClient::new(fabric.initiator_driver())
        .attach_expert_writeback(
            &peers,
            bytes,
            EngineConfig {
                max_inflight_write_bytes: Some(128 << 10),
                ..EngineConfig::default()
            },
            &PortBudget::new(Limits::IDLE),
        )?;
    let mut credits = Vec::new();
    let mut prior = Vec::new();
    for (i, worker) in workers.iter_mut().enumerate() {
        assert!(worker.reserve_return(key).is_err());
        assert_eq!(
            worker.pin_writeback()?,
            Some(attached.ranks()[i].mr_generation)
        );
        for invalid in [
            Return {
                id: PromotionId(0),
                ..key
            },
            Return {
                before: SwapEpoch(1),
                ..key
            },
            Return { victim: 2, ..key },
            Return { victim: 1, ..key },
            Return { promote: 4, ..key },
            Return { layer: 1, ..key },
        ] {
            assert!(worker.reserve_return(invalid).is_err(), "{invalid:?}");
        }
        if i == 0 {
            let other = Return {
                id: PromotionId(22),
                ..key
            };
            let pending = worker.reserve_return(other)?;
            assert_eq!(pending.slot.slot_generation, 2);
            worker.cancel_unposted(pending.confirm_no_write()?)?;
            assert!(worker.reserve_return(other).is_err());
        }
        let permit = worker.reserve_return(key)?;
        assert_eq!(permit.slot.slot_generation, if i == 0 { 3 } else { 2 });
        let mount = worker.rank.verified.resident.layers()[&key.layer].mount();
        for projection in mount
            .projections()
            .iter()
            .filter(|p| p.expert == key.promote)
        {
            let bundle = permit.slot.bundle;
            let expected = (projection.tier_index, projection.tier_slot);
            assert_eq!(
                if projection.kind.is_down() {
                    (bundle.fc2_tier, bundle.fc2_local)
                } else {
                    (bundle.fc1_tier, bundle.fc1_local)
                },
                expected
            );
        }
        assert!(
            matches!(worker.rank.slots.state.get(), super::State::Posted(s) if s == permit.slot)
        );
        credits.push(permit);
        assert!(worker.reserve_return(key).is_err());
        assert!(worker.poll_return(key).is_err());
        let mut original = vec![0; stride as usize];
        library.copy_d2h_quiescent(&mut original, worker.repack.buffer)?;
        prior.push(original);
    }
    if matches!(case, Case::LostGrant) {
        // Neither sender replies. Only the second worker has Release proof
        // when it drains its CUDA streams.
        drop(credits);
        let mut pending = workers.into_iter();
        drop(pending.next().unwrap());
        attached.release("retire lost grants")?;
        drop(pending);
        assert!(!a.slots.available());
        assert!(b.slots.available());
        drop(servers);
        drop((a, b));
        assert_eq!(memory_ledger::allocations(), baseline);
        return Ok(());
    }
    assert!(Outbound::open(&mut attached, &mut credits[..1], &plan, 0).is_err());
    assert!(Outbound::open(&mut attached, &mut credits, &plan, 2).is_err());
    // A different logical expert of the same size cannot substitute for V.
    for card in &mut plan.cards {
        card.expert_id = 4;
    }
    assert!(Outbound::open(&mut attached, &mut credits, &plan, 0).is_err());
    for card in &mut plan.cards {
        card.expert_id = key.victim;
    }
    let digest = std::mem::take(&mut credits[1].digest);
    assert!(Outbound::open(&mut attached, &mut credits, &plan, 0).is_err());
    credits[1].digest = digest;
    credits.swap(0, 1);
    assert!(Outbound::open(&mut attached, &mut credits, &plan, 0).is_err());
    credits.swap(0, 1);
    plan.layer_epoch = SwapEpoch(1);
    assert!(Outbound::open(&mut attached, &mut credits, &plan, 0).is_err());
    plan.layer_epoch = key.before;
    let len = plan.rank_bytes[&1];
    for wrong in [len - 1, len + 1, usize::MAX] {
        plan.rank_bytes.insert(1, wrong);
        assert!(Outbound::open(&mut attached, &mut credits, &plan, 0).is_err());
    }
    plan.rank_bytes.insert(1, len);
    // Delay both worker events independently of transport progress.
    let event_start = fixture.events()?.len();
    fixture.hold_device_events(library, 0, true)?;
    for i in 0..2 {
        let mut outbound = Outbound::open(&mut attached, &mut credits, &plan, i)?;
        assert!(outbound.try_deliver(0).is_err());
        let card = outbound.next_card().context("missing first piece")?;
        assert_eq!(card, i);
        let source = &sources[card];
        for (wrong, size) in [(1 - card, source.len()), (card, 0)] {
            assert!(outbound
                .try_write(
                    wrong,
                    card as i32,
                    source.region(),
                    size,
                    Box::new(Arc::clone(source))
                )
                .is_err());
        }
        let mut sent = 0;
        while let Some(card) = outbound.next_card() {
            let source = &sources[card];
            let wrote = outbound.try_write(
                card,
                card as i32,
                source.region(),
                source.len(),
                Box::new(Arc::clone(source)),
            )?;
            ensure!(wrote > 0 && wrote <= 128 << 10, "invalid loopback grant");
            sent += wrote as usize;
        }
        assert_eq!(sent, expected[&i].len());
        assert!(outbound.try_deliver(0)?.is_none());
        assert!(workers[i].poll_return(key).is_err());
        let mut delivered = outbound
            .try_deliver(0)?
            .context("missing ordered readback")?;
        assert!(outbound.try_deliver(0).is_err());
        assert!(workers[1 - i].stage_return(&delivered).is_err());
        let saved = delivered.slot;
        let changes: [fn(&mut super::Reservation); 6] = [
            |s| s.session += 1,
            |s| s.mr_generation += 1,
            |s| s.slot_generation -= 1,
            |s| s.bundle.fc1_local += 1,
            |s| s.bundle.fc2_local += 1,
            |s| s.key.id = PromotionId(24),
        ];
        for change in changes {
            change(&mut delivered.slot);
            assert!(workers[i].stage_return(&delivered).is_err());
            delivered.slot = saved;
        }
        workers[i].stage_return(&delivered)?;
        assert!(workers[i].stage_return(&delivered).is_err());
        assert!(workers[i]
            .poll_return(Return {
                id: PromotionId(24),
                ..key
            })
            .is_err());
        assert!(!workers[i].poll_return(key)?);
        assert!(attached.image(i, stride, sent as u64, 0).is_err());
    }
    let word = |address: usize| {
        // SAFETY: the pinned word is outside the copy and both rank QPs are
        // sealed. Only this test thread can advance the worker.
        unsafe { u64::from_le(((address + stride as usize) as *const u64).read_volatile()) }
    };
    for worker in &workers {
        assert_eq!(word(worker.address), 0);
    }
    let events = fixture.events()?;
    assert_eq!(events[event_start..].matches("QR").count(), 2);
    assert!(!events[event_start..].contains('S'));
    if !fail_drain {
        fixture.hold_device_events(library, 0, false)?;
        for (i, worker) in workers.iter_mut().enumerate() {
            // The second worker observes a completed event after Release.
            if i == 0 {
                assert!(worker.poll_return(key)? && worker.poll_return(key)?);
                assert_eq!(word(worker.address), key.id.0);
            }
            let mut actual = vec![0; stride as usize];
            library.copy_d2h_quiescent(&mut actual, worker.repack.buffer)?;
            let end = expected[&i].len();
            ensure!(
                &actual[..end] == expected[&i].as_slice() && actual[end..] == prior[i][end..],
                "rank {i} return changed payload or tail"
            );
            assert!(worker.reserve_return(key).is_err());
        }
    }
    attached.release("retire private images")?;
    assert_eq!(fabric.live_remote_mr_count(), 0);
    assert_eq!(memory_ledger::allocations(), before_attach);
    for worker in &mut workers {
        assert!(worker.poll_return(key).is_err());
    }
    if fail_drain {
        fixture.configure_pack(library, 0, 1)?;
    }
    for permit in credits {
        assert!(permit.confirm_no_write().is_err());
    }
    drop(workers);
    assert_eq!(a.slots.available(), !fail_drain);
    assert_eq!(b.slots.available(), !fail_drain);
    drop(servers);
    drop((a, b));
    if fail_drain {
        assert!(library.is_quarantined_after_failed_drain());
        assert!(!fixture.events()?[event_start..].contains('g'));
        assert_eq!(unregistered_thp_bytes(), (2 * bytes) as u64);
        assert_eq!(memory_ledger::allocations(), before_attach);
    } else {
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(fixture.device_bytes(library, 0)?, 0);
        assert_eq!(memory_ledger::allocations(), baseline);
    }
    Ok(())
}
