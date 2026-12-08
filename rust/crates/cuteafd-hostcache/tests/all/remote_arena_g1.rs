//! RFC #425 R2 §6 G1 pure-CPU simulation, property, and fault-injection suites driving
//! `HostCache` and `Simulator` over `StubRemoteArena`.

use cuteafd_core::remote_arena::REMOTE_ARENA_STRIPE_BYTES;
use cuteafd_hostcache::cache::{
    DevicePage, DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome, RestoreTarget,
    StoreOutcome,
};
use cuteafd_hostcache::config::{Config, StoreMode};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Stream};
use cuteafd_hostcache::pool::{HostRange, Layout, PinnedMemory};
use cuteafd_hostcache::remote_arena_stub::{
    ClockedRemoteCache, RemoteArenaFault, RemoteArenaModel, StubDeviceRegion, StubRemoteArena,
    StubTerminalState,
};
use cuteafd_hostcache::sim::{clocked, EngineModel, Simulator, Workload};
use cuteafd_hostcache::snapshot::{DevicePageId, EvictionOrder, SnapshotMeta};
use cuteafd_hostcache::{SnapshotKind, COMPRESSORS, PAGE_BANKS, PAGE_BYTES, TAIL_BYTES};
use proptest::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn patterned(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_mul(31).wrapping_add((i as u8).wrapping_mul(17)).wrapping_add((i >> 8) as u8))
        .collect()
}

fn make_snapshot(
    token_seed: u32,
    pages_per_comp: usize,
    page_base_idx: u32,
    tail_addr: u64,
) -> DeviceSnapshot {
    let mut pages: [Vec<DevicePage>; PAGE_BANKS] = Default::default();
    for comp in 0..COMPRESSORS {
        for i in 0..pages_per_comp {
            let slot = page_base_idx + i as u32;
            let addr = ((comp as u64) * 64 + slot as u64) * PAGE_BYTES as u64;
            pages[comp].push(DevicePage {
                id: DevicePageId {
                    compressor: comp as u8,
                    page: slot,
                    generation: token_seed,
                },
                segments: vec![DeviceRange {
                    addr,
                    bytes: PAGE_BYTES,
                }],
            });
        }
    }
    DeviceSnapshot {
        meta: SnapshotMeta {
            kind: SnapshotKind::Prompt,
            tokens: (0..1024).map(|i| token_seed * 10_000 + i).collect(),
            end: 1024,
            has_draft: false,
        },
        pages,
        tail: vec![DeviceRange {
            addr: tail_addr,
            bytes: TAIL_BYTES,
        }],
        draft: None,
        scores: Vec::new(),
    }
}

fn write_snapshot_bytes(engine: &mut StubRemoteArena, snap: &DeviceSnapshot, seed: u8) -> Vec<Vec<u8>> {
    let mut expected = Vec::new();
    let mut idx = 0u8;
    for comp in 0..COMPRESSORS {
        for page in &snap.pages[comp] {
            for &seg in &page.segments {
                let data = patterned(seg.bytes, seed.wrapping_add(idx));
                engine.write_device(seg, &data);
                expected.push(data);
                idx = idx.wrapping_add(1);
            }
        }
    }
    for &seg in &snap.tail {
        let data = patterned(seg.bytes, seed.wrapping_add(0x77));
        engine.write_device(seg, &data);
        expected.push(data);
    }
    expected
}

fn zero_snapshot_bytes(engine: &mut StubRemoteArena, snap: &DeviceSnapshot) {
    for comp in 0..COMPRESSORS {
        for page in &snap.pages[comp] {
            for &seg in &page.segments {
                engine.write_device(seg, &vec![0u8; seg.bytes]);
            }
        }
    }
    for &seg in &snap.tail {
        engine.write_device(seg, &vec![0u8; seg.bytes]);
    }
}

fn read_snapshot_bytes(engine: &StubRemoteArena, target: &RestoreTarget) -> Vec<Vec<u8>> {
    let mut actual = Vec::new();
    for comp in 0..COMPRESSORS {
        for page in &target.pages[comp] {
            for &seg in &page.segments {
                actual.push(engine.read_device(seg));
            }
        }
    }
    for &seg in &target.tail {
        actual.push(engine.read_device(seg));
    }
    actual
}

#[test]
fn multi_chunk_cross_stripe_and_multi_region_restore_is_byte_exact() {
    // 6 Spark ranks x 8 MiB = 48 MiB cluster; 8 MiB chunks; 2 MiB stripes; 2 device regions
    // (splitting page pools and tail arena across GPU0 and GPU1).
    let page_pool_bytes = COMPRESSORS * 64 * PAGE_BYTES;
    let tail_arena_bytes = 4 * TAIL_BYTES;
    let device_bytes = page_pool_bytes + tail_arena_bytes;
    let mut model = RemoteArenaModel::for_cluster(6, 48 << 20);
    model.device_regions = vec![
        StubDeviceRegion {
            base: 0,
            bytes: page_pool_bytes,
            device_id: 0,
        },
        StubDeviceRegion {
            base: page_pool_bytes as u64,
            bytes: tail_arena_bytes,
            device_id: 1,
        },
    ];
    // Exercise write pacing (1 MiB per rank) concurrently with 2 MiB stripe splitting!
    model.max_inflight_write_bytes = Some(1 << 20);

    let engine = StubRemoteArena::new(model, device_bytes).unwrap();
    let config = Config {
        bytes: 48 << 20,
        chunk_bytes: 8 << 20,
        store: StoreMode::OnRetain,
        ..Config::default()
    };
    let mut cache: HostCache<StubRemoteArena, u64> =
        HostCache::new(config, Layout::engine(0), engine).unwrap();

    // Store 4 distinct snapshots so multiple chunks and all 6 ranks receive 2 MiB stripes;
    // TAIL_BYTES (2,720,064 B) exceeds 2 MiB and is guaranteed to cross a stripe boundary!
    let mut saved = Vec::new();
    for round in 1..=4u32 {
        let tail_addr = page_pool_bytes as u64 + ((round - 1) as u64) * TAIL_BYTES as u64;
        let snap = make_snapshot(round, 3, (round - 1) * 3, tail_addr);
        let expected = write_snapshot_bytes(cache.engine_mut(), &snap, round as u8 * 13);
        let StoreOutcome::Issued(ticket) = cache.store(&snap, u64::from(round)) else {
            panic!("round {round} store was not issued");
        };
        // RFC I1: before_device_evict completes via direct CQ wait without calling tick()!
        let decision = cache.before_device_evict(Some(ticket));
        assert!(
            matches!(decision, EvictDecision::WaitedClean { .. }),
            "round {round} evict decision = {decision:?}"
        );
        saved.push((snap, expected));
    }

    assert!(
        cache.engine().stripe_splits() > 0,
        "2.72 MiB tails across 2 MiB stripes must trigger stripe splitting"
    );
    let stats = cache.engine().rank_stats();
    let active_ranks = stats.iter().filter(|r| r.bytes_written > 0).count();
    assert!(
        active_ranks >= 4,
        "multi-chunk stores must stripe across Spark ranks, stats={stats:?}"
    );

    // Wipe device VRAM completely, then restore each snapshot into a fresh target and verify
    // byte-for-byte identity across every page and tail segment!
    for (idx, (snap, expected)) in saved.iter().enumerate() {
        zero_snapshot_bytes(cache.engine_mut(), snap);
        let hit = cache
            .lookup(&snap.meta.tokens)
            .expect("stored snapshot must be lookup-visible");
        assert_eq!(cache.payload(hit.key), Some(&((idx + 1) as u64)));
        let mut target = RestoreTarget {
            pages: snap.pages.clone(),
            tail: snap.tail.clone(),
            draft: None,
            scores: Vec::new(),
        };
        for comp in 0..COMPRESSORS {
            for page in &mut target.pages[comp] {
                page.id.generation += 100;
            }
        }
        let outcome = cache.restore(hit.key, &target);
        assert!(
            matches!(outcome, RestoreOutcome::Done { .. }),
            "restore {idx} failed: {outcome:?}"
        );
        let actual = read_snapshot_bytes(cache.engine(), &target);
        assert_eq!(actual, *expected, "restored bytes mismatch on snapshot {idx}");
    }

    // Verify give_back works cleanly under eviction pressure once we store beyond quota.
    for extra in 5..=20u32 {
        let tail_addr = page_pool_bytes as u64;
        let snap = make_snapshot(extra, 3, 0, tail_addr);
        write_snapshot_bytes(cache.engine_mut(), &snap, extra as u8);
        if let StoreOutcome::Issued(ticket) = cache.store(&snap, u64::from(extra)) {
            assert!(matches!(
                cache.before_device_evict(Some(ticket)),
                EvictDecision::WaitedClean { .. }
            ));
        }
    }
    assert!(cache.metrics().host_evictions > 0, "pressure must evict and give_back slabs");
    assert!(cache.metrics().bytes_used <= cache.config().bytes);
}

#[test]
fn direct_cq_progress_works_without_tick_for_evict_prefill_hold_and_drain() {
    let page_pool_bytes = COMPRESSORS * 64 * PAGE_BYTES;
    let device_bytes = page_pool_bytes + 2 * TAIL_BYTES;
    let model = RemoteArenaModel::for_cluster(4, 32 << 20);
    let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
    // Slow rank 2 to exercise prefill_hold and evict wait cleanly!
    engine.inject(RemoteArenaFault::SlowRank {
        rank: 2,
        extra_latency_ns: 2_000_000, // 2 ms
    });

    let config = Config {
        bytes: 32 << 20,
        chunk_bytes: 8 << 20,
        store: StoreMode::OnRetain,
        store_pace_ns: 100_000,      // 100 us pace
        copy_budget_ns: 20_000_000,  // 20 ms evict budget
        ..Config::default()
    };
    let mut cache: HostCache<StubRemoteArena, ()> =
        HostCache::new(config, Layout::engine(0), engine).unwrap();

    let snap = make_snapshot(1, 2, 0, page_pool_bytes as u64);
    write_snapshot_bytes(cache.engine_mut(), &snap, 9);
    let StoreOutcome::Issued(ticket) = cache.store(&snap, ()) else {
        panic!("store not issued");
    };

    // Advance just past store_pace_ns so prefill_hold triggers a bounded direct-CQ wait
    // without calling tick().
    cache.engine_mut().advance(150_000);
    cache.prefill_hold().unwrap();
    assert_eq!(cache.metrics().prefill_holds, 1);

    // before_device_evict finishes the slow rank via direct CQ wait — still zero tick() calls!
    let decision = cache.before_device_evict(Some(ticket));
    assert!(matches!(decision, EvictDecision::WaitedClean { .. }));
    assert!(cache.lookup(&snap.meta.tokens).is_some());

    // release_barrier drains pending work directly on both streams without tick().
    cache.engine_mut().release_barrier(Stream::Store).unwrap();
    cache.engine_mut().release_barrier(Stream::Restore).unwrap();
}

#[test]
fn simulator_suites_pass_cleanly_over_striped_stub_remote_arena() {
    let model = EngineModel {
        device_pool_tokens: 160_000,
        retain: 4,
        lanes: 4,
        ..EngineModel::default()
    };
    let quota: u64 = 48 << 20; // 6 chunks of 8 MiB -> 24 stripes of 2 MiB across 6 ranks

    let workloads = [
        (
            "agent_loop",
            Workload::AgentLoop {
                sessions: 6,
                turns: 3,
                context_tokens: 2048,
                new_tokens_per_turn: 256,
                think_ns: 50_000_000,
            },
        ),
        (
            "burst",
            Workload::Burst {
                prompts: 12,
                tokens: 2048,
            },
        ),
        (
            "churn",
            Workload::Churn {
                sessions: 10,
                turns: 3,
                context_tokens: 2048,
                live_ratio: 0.75,
            },
        ),
    ];

    for (num_ranks, order) in [
        (1usize, EvictionOrder::LeastRecent),
        (2usize, EvictionOrder::Banks),
        (6usize, EvictionOrder::LeastRecent),
        (6usize, EvictionOrder::Banks),
    ] {
        for (name, workload) in &workloads {
            let mut ra_model = RemoteArenaModel::for_cluster(num_ranks, quota as usize);
            if num_ranks == 6 {
                ra_model.max_inflight_write_bytes = Some(2 << 20);
            }
            let engine = StubRemoteArena::new(ra_model, model.device_bytes()).unwrap();
            let cache =
                ClockedRemoteCache::with_order(clocked::config(quota), engine, order).unwrap();
            let mut sim = Simulator::new(model.clone(), cache, 0x425_0000 + num_ranks as u64);
            let report = sim.run(workload);
            assert!(
                report.invariant_failures.is_empty(),
                "ranks={num_ranks} order={order:?} workload={name} failures={:?}",
                report.invariant_failures
            );
            if *name == "churn" {
                assert!(
                    report.host_hits > 0,
                    "churn must produce host hits over StubRemoteArena (ranks={num_ranks})"
                );
            }
            if num_ranks == 6 && *name == "churn" {
                let stats = sim.cache().cache().engine().rank_stats();
                let touched = stats.iter().filter(|r| r.bytes_written > 0).count();
                assert!(
                    touched == 6,
                    "6-rank Churn must stripe across all 6 ranks: {stats:?}"
                );
            }
        }
    }
}

#[test]
fn fault_injection_partial_post_mid_chain_error_and_rank_crash_trigger_408_drain_without_corruption() {
    let page_pool_bytes = COMPRESSORS * 64 * PAGE_BYTES;
    let device_bytes = page_pool_bytes + 2 * TAIL_BYTES;

    // 1) PartialPost during store -> fails store, drains all 6 ranks, zero corrupt snapshot visible.
    //    With 3 chunks of 8 MiB (24 MiB), SlabPool pops chunk 2 (flat offset 16 MiB = stripe 8),
    //    whose 2 MiB stripe maps to `8 % 6 = rank 2`.
    {
        let model = RemoteArenaModel::for_cluster(6, 24 << 20);
        let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
        engine.inject(RemoteArenaFault::PartialPost {
            rank: 2,
            accepted_ops: 1,
        });
        let config = Config {
            bytes: 24 << 20,
            chunk_bytes: 8 << 20,
            ..Config::default()
        };
        let mut cache: HostCache<StubRemoteArena, ()> =
            HostCache::new(config, Layout::engine(0), engine).unwrap();
        let snap = make_snapshot(1, 2, 0, page_pool_bytes as u64);
        write_snapshot_bytes(cache.engine_mut(), &snap, 5);
        let StoreOutcome::Issued(ticket) = cache.store(&snap, ()) else {
            panic!("failed store still issues ticket for settlement");
        };
        let tick = cache.tick();
        assert_eq!(tick.failed, vec![ticket]);
        assert!(tick.completed.is_empty());
        assert!(cache.lookup(&snap.meta.tokens).is_none());
        assert!(matches!(
            cache.engine().terminal_state(),
            StubTerminalState::TerminalQuiescent { .. }
        ));
        assert!(cache.engine().rank_stats().iter().all(|r| r.set_destroyed));
        assert_eq!(cache.engine().failure_records().len(), 1);
    }

    // 2) MidChainCqeError during store -> partial bytes land remotely, CQE error fires #408 drain,
    //    HostCache NEVER commits or returns corrupt bytes!
    {
        let model = RemoteArenaModel::for_cluster(6, 24 << 20);
        let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
        engine.inject(RemoteArenaFault::MidChainCqeError {
            rank: 2,
            fail_op_index: 1,
        });
        let config = Config {
            bytes: 24 << 20,
            chunk_bytes: 8 << 20,
            ..Config::default()
        };
        let mut cache: HostCache<StubRemoteArena, ()> =
            HostCache::new(config, Layout::engine(0), engine).unwrap();
        let snap = make_snapshot(2, 2, 0, page_pool_bytes as u64);
        write_snapshot_bytes(cache.engine_mut(), &snap, 11);
        let StoreOutcome::Issued(ticket) = cache.store(&snap, ()) else {
            panic!("store not issued");
        };
        cache.engine_mut().advance(10_000_000);
        let tick = cache.tick();
        assert_eq!(tick.failed, vec![ticket]);
        assert!(tick.completed.is_empty());
        assert!(cache.lookup(&snap.meta.tokens).is_none());
        assert!(cache.engine().is_terminal());
        assert!(cache.engine().rank_stats().iter().all(|r| r.set_destroyed));
    }

    // 3) RankCrash mid-restore -> restore returns TimedOut (never Done!), #408 drains all 6 ranks.
    {
        let model = RemoteArenaModel::for_cluster(6, 24 << 20);
        let engine = StubRemoteArena::new(model, device_bytes).unwrap();
        let config = Config {
            bytes: 24 << 20,
            chunk_bytes: 8 << 20,
            ..Config::default()
        };
        let mut cache: HostCache<StubRemoteArena, ()> =
            HostCache::new(config, Layout::engine(0), engine).unwrap();
        let snap = make_snapshot(3, 2, 0, page_pool_bytes as u64);
        write_snapshot_bytes(cache.engine_mut(), &snap, 19);
        let StoreOutcome::Issued(ticket) = cache.store(&snap, ()) else {
            panic!("store not issued");
        };
        assert!(matches!(
            cache.before_device_evict(Some(ticket)),
            EvictDecision::WaitedClean { .. }
        ));
        let hit = cache.lookup(&snap.meta.tokens).unwrap();

        // Arm rank crash on rank 2 (stripe 8 = 16 MiB chunk 2) before restore!
        cache
            .engine_mut()
            .inject(RemoteArenaFault::RankCrash { rank: 2 });
        let target = RestoreTarget {
            pages: snap.pages.clone(),
            tail: snap.tail.clone(),
            draft: None,
            scores: Vec::new(),
        };
        let outcome = cache.restore(hit.key, &target);
        assert!(
            matches!(outcome, RestoreOutcome::TimedOut | RestoreOutcome::Failed),
            "crashed restore must never return Done, got {outcome:?}"
        );
        assert!(cache.engine().is_terminal());
        assert!(cache.engine().rank_stats().iter().all(|r| r.set_destroyed));
    }
}

#[test]
fn drain_timeout_keeps_storage_held_and_cancel_then_drain_orders_holds_strictly_after_quiescence() {
    let page_pool_bytes = COMPRESSORS * 64 * PAGE_BYTES;
    let device_bytes = page_pool_bytes + 2 * TAIL_BYTES;

    // Case A: DrainTimeout on rank 1 -> unproven quiescence -> before_device_evict returns Held
    // and attached DMA hold is NOT released!
    {
        let model = RemoteArenaModel::for_cluster(4, 16 << 20);
        let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
        let hold_released = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&hold_released);
        engine.attach_dma_hold(move || flag.store(true, Ordering::SeqCst));
        engine.inject(RemoteArenaFault::DrainTimeout { rank: 1 });
        engine.inject(RemoteArenaFault::MidChainCqeError {
            rank: 0,
            fail_op_index: 0,
        });
        let config = Config {
            bytes: 16 << 20,
            chunk_bytes: 8 << 20,
            ..Config::default()
        };
        let mut cache: HostCache<StubRemoteArena, ()> =
            HostCache::new(config, Layout::engine(0), engine).unwrap();
        let snap = make_snapshot(10, 2, 0, page_pool_bytes as u64);
        write_snapshot_bytes(cache.engine_mut(), &snap, 3);
        let StoreOutcome::Issued(ticket) = cache.store(&snap, ()) else {
            panic!("store not issued");
        };
        let decision = cache.before_device_evict(Some(ticket));
        assert_eq!(
            decision,
            EvictDecision::Held,
            "unproven drain quiescence must hold device storage"
        );
        assert!(matches!(
            cache.engine().terminal_state(),
            StubTerminalState::TerminalUnproven { .. }
        ));
        assert!(
            !hold_released.load(Ordering::SeqCst),
            "DMA hold MUST NOT release when drain marker timed out"
        );
        assert_eq!(cache.engine().retained_holds_after_unproven_drain(), 1);
    }

    // Case B: #408 cancel-then-drain with proven quiescence -> hold stays alive while in flight,
    // then releases strictly AFTER destroy_set on all ranks!
    {
        let model = RemoteArenaModel::for_cluster(4, 16 << 20);
        let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
        let chunk = engine.allocate_chunk(8 << 20).unwrap();
        let hold_released = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&hold_released);
        engine.attach_dma_hold(move || flag.store(true, Ordering::SeqCst));
        engine
            .d2h(
                Stream::Store,
                DeviceRange {
                    addr: 0,
                    bytes: REMOTE_ARENA_STRIPE_BYTES + 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: REMOTE_ARENA_STRIPE_BYTES + 4096,
                },
            )
            .unwrap();
        // Cancel mid-flight before virtual clock advances: hold MUST still be live!
        assert!(!hold_released.load(Ordering::SeqCst));
        engine.trigger_terminal_drain("request cancel escalated to #408 drain");
        assert!(hold_released.load(Ordering::SeqCst));
        let trace = engine.drain_trace();
        let last_destroy = trace
            .iter()
            .rposition(|e| e.starts_with("destroy_set("))
            .unwrap();
        let release_pos = trace
            .iter()
            .position(|e| e == "release_holds_quiescent")
            .unwrap();
        let health_pos = trace
            .iter()
            .position(|e| e.starts_with("health_record_failure:"))
            .unwrap();
        assert!(last_destroy < release_pos && release_pos < health_pos, "trace={trace:?}");
        // Proven quiescence allows release_barrier to succeed while new work is rejected.
        engine.release_barrier(Stream::Store).unwrap();
        assert!(engine.record(Stream::Store).is_err());
    }
}

#[test]
fn stub_remote_arena_mixed_chunk_sizes_never_overlap() {
    // Regression for Review #1229 Finding #4: allocating [S, T > S, S] must place every chunk at
    // strictly disjoint flat offsets instead of aliasing chunk 2 inside chunk 1.
    let small = 1 << 20; // 1 MiB
    let large = 3 << 20; // 3 MiB (> small)
    let model = RemoteArenaModel::for_cluster(4, 16 << 20);
    let mut engine = StubRemoteArena::new(model, 4 << 20).unwrap();

    let c0 = engine.allocate_chunk(small).unwrap();
    let c1 = engine.allocate_chunk(large).unwrap();
    let c2 = engine.allocate_chunk(small).unwrap();

    let p0 = patterned(small, 0x11);
    let p1 = patterned(large, 0x55);
    let p2 = patterned(small, 0x99);

    for (chunk, payload) in [(c0, &p0), (c1, &p1), (c2, &p2)] {
        let dev = DeviceRange { addr: 0, bytes: payload.len() };
        let host = HostRange { chunk: chunk.id, offset: 0, bytes: payload.len() };
        engine.write_device(dev, payload);
        engine.d2h(Stream::Store, dev, host).unwrap();
        let ev = engine.record(Stream::Store).unwrap();
        assert!(engine.wait(ev, u64::MAX / 2).unwrap());
    }

    for (chunk, expected) in [(c0, &p0), (c1, &p1), (c2, &p2)] {
        let dev = DeviceRange { addr: 0, bytes: expected.len() };
        let host = HostRange { chunk: chunk.id, offset: 0, bytes: expected.len() };
        engine.write_device(dev, &vec![0u8; expected.len()]);
        engine.h2d(Stream::Restore, host, dev).unwrap();
        let ev = engine.record(Stream::Restore).unwrap();
        assert!(engine.wait(ev, u64::MAX / 2).unwrap());
        assert_eq!(engine.read_device(dev), *expected, "chunk {} corrupted by overlap", chunk.id);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn striped_multi_region_store_and_restore_preserves_every_byte(
        num_ranks in 1usize..=8,
        chunk_count in 1usize..=3,
        region_split in 4096usize..=524_288,
        offset_in_chunk in 0usize..=3_000_000,
        extent_len in 1usize..=3_000_000,
        max_msg_kib in prop_oneof![Just(64usize), Just(512usize), Just(2048usize), Just(65536usize)],
    ) {
        let chunk_bytes = 8 << 20; // 8 MiB virtual chunk
        let total_virtual = chunk_count * chunk_bytes;
        prop_assume!(offset_in_chunk + extent_len <= chunk_bytes);
        let device_bytes = 4 << 20;
        prop_assume!(extent_len <= device_bytes);

        let mut model = RemoteArenaModel::for_cluster(num_ranks, total_virtual);
        model.max_msg_bytes = max_msg_kib * 1024;
        model.device_regions = vec![
            StubDeviceRegion { base: 0, bytes: region_split, device_id: 0 },
            StubDeviceRegion { base: region_split as u64, bytes: device_bytes - region_split, device_id: 1 },
        ];
        let mut engine = StubRemoteArena::new(model, device_bytes).unwrap();
        let mut chunks = Vec::new();
        for _ in 0..chunk_count {
            chunks.push(engine.allocate_chunk(chunk_bytes).unwrap());
        }
        let target_chunk = chunks[chunk_count - 1];
        let dev_start = (region_split.saturating_sub(extent_len / 2)).min(device_bytes - extent_len);
        let dev_range = DeviceRange { addr: dev_start as u64, bytes: extent_len };
        let host_range = HostRange { chunk: target_chunk.id, offset: offset_in_chunk, bytes: extent_len };

        let payload = patterned(extent_len, (num_ranks as u8).wrapping_add(chunk_count as u8));
        engine.write_device(dev_range, &payload);
        engine.d2h(Stream::Store, dev_range, host_range).unwrap();
        let store_ev = engine.record(Stream::Store).unwrap();
        prop_assert!(engine.wait(store_ev, u64::MAX / 2).unwrap());

        engine.write_device(dev_range, &vec![0u8; extent_len]);
        engine.h2d(Stream::Restore, host_range, dev_range).unwrap();
        let restore_ev = engine.record(Stream::Restore).unwrap();
        prop_assert!(engine.wait(restore_ev, u64::MAX / 2).unwrap());

        let restored = engine.read_device(dev_range);
        prop_assert_eq!(restored, payload);
    }
}
