//! Functional suite for packet HC-5: the cache facade's five calls on their happy paths, every
//! documented error path (skips, exhaustion, issue failure, budget timeouts), the disabled
//! no-ops, exact sharing end to end, content fidelity, the late-overwrite hazard, and proptest
//! properties over random store/tick/evict/lookup/restore sequences against the HC-2 model.
use super::common;
use super::common_hc_5;

use common::{reconcile, Model};
use common_hc_5::{
    cache, config, default_cache, device_pages, ordered_cache, restored_bytes, settle, snapshot,
    store_resident, stored_bytes, target, tokens, write_snapshot, Device, FailAfter, Payload,
    DEVICE_BYTES,
};
use cuteafd_core::prefix::ReuseRule;
use cuteafd_hostcache::cache::{
    DevicePage, DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome, SkipReason, StoreOutcome,
    StoreTicket, TickReport,
};
use cuteafd_hostcache::config::{Config, StoreMode};
use cuteafd_hostcache::copy::{CopyFault, CopyModel, DeviceRange, Stream, StubCopyEngine};
use cuteafd_hostcache::pool::testing::{layout, CHUNK};
use cuteafd_hostcache::pool::Layout;
use cuteafd_hostcache::snapshot::{DevicePageId, EvictionOrder, Key, SnapshotMeta};
use cuteafd_hostcache::{SnapshotKind, COMPRESSORS};
use proptest::prelude::*;
use std::collections::{HashMap, HashSet};

#[test]
fn store_tick_lookup_restore_happy_path() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        happy_path(mode);
    }
}

fn happy_path(mode: StoreMode) {
    let mut cache = default_cache(4 * CHUNK as u64, mode);
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 2, true, 1);
    write_snapshot(cache.engine_mut(), &snapshot);
    let expected = stored_bytes(cache.engine_mut(), &snapshot);

    let _ticket = store_resident(&mut cache, &snapshot, 42);
    assert_eq!(cache.metrics().stores_issued, 1);
    assert_eq!(cache.metrics().stores_completed, 1);
    assert!(cache.metrics().bytes_used > 0);

    let hit = cache.lookup(&tokens(8)).expect("host hit");
    assert_eq!(hit.kind, SnapshotKind::Turn);
    assert_eq!(hit.common, 8);
    assert_eq!(cache.payload(hit.key), Some(&42));
    assert_eq!(cache.snapshot_tokens(hit.key), Some(tokens(8).as_slice()));

    let target = target(&mut device, &snapshot, 2);
    let RestoreOutcome::Done { bytes, .. } = cache.restore(hit.key, &target) else {
        panic!("expected a completed restore");
    };
    assert!(bytes > 0);
    assert_eq!(restored_bytes(cache.engine_mut(), &target), expected);
    assert_eq!(cache.metrics().restores, 1);
    assert_eq!(cache.metrics().restore_bytes, bytes);
    assert_eq!(
        cache.metrics().restore_latency_buckets.iter().sum::<u64>(),
        1
    );
}

#[test]
fn store_skips_by_size_kind_and_shape() {
    let mut config = config(4 * CHUNK as u64, StoreMode::OnRetain);
    config.min_tokens = 512;
    config.max_tokens = 1024;
    config.kinds.prompt = false;
    let mut cache = cache(config, CopyModel::default(), DEVICE_BYTES);
    let mut device = Device::new(DEVICE_BYTES);

    let small = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    assert_eq!(
        cache.store(&small, 1),
        StoreOutcome::Skipped(SkipReason::TooSmall)
    );
    let large = snapshot(&mut device, SnapshotKind::Turn, &tokens(2048), 1, false, 2);
    assert_eq!(
        cache.store(&large, 2),
        StoreOutcome::Skipped(SkipReason::TooLarge)
    );
    let prompt = snapshot(&mut device, SnapshotKind::Prompt, &tokens(600), 1, false, 3);
    assert_eq!(
        cache.store(&prompt, 3),
        StoreOutcome::Skipped(SkipReason::KindOff)
    );
    let mut malformed = snapshot(&mut device, SnapshotKind::Turn, &tokens(600), 1, false, 4);
    malformed.pages[0][0].segments = vec![DeviceRange {
        addr: 0,
        bytes: 8192,
    }];
    assert_eq!(
        cache.store(&malformed, 4),
        StoreOutcome::Skipped(SkipReason::Malformed)
    );
    assert_eq!(cache.metrics().stores_skipped, 4);
    assert_eq!(cache.metrics().stores_issued, 0);
    assert_eq!(cache.metrics().bytes_used, 0);
}

#[test]
fn pool_exhaustion_skips_without_holding_anything() {
    // Two chunks: the tail and scores classes take one each, leaving none for a page.
    let mut cache = default_cache(2 * CHUNK as u64, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    assert_eq!(
        cache.store(&snapshot, 1),
        StoreOutcome::Skipped(SkipReason::Exhausted)
    );
    assert_eq!(cache.metrics().stores_skipped, 1);
    assert_eq!(cache.metrics().bytes_used, 0);
}

#[test]
fn disabled_cache_is_a_no_op() {
    let mut cache = default_cache(0, StoreMode::OnRetain);
    assert!(!cache.enabled());
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    assert_eq!(
        cache.store(&snapshot, 1),
        StoreOutcome::Skipped(SkipReason::KindOff)
    );
    assert_eq!(cache.tick(), TickReport::default());
    assert_eq!(cache.before_device_evict(None), EvictDecision::Clean);
    assert_eq!(
        cache.before_device_evict(Some(StoreTicket(0))),
        EvictDecision::Clean
    );
    assert!(cache.lookup(&tokens(8)).is_none());
    assert!(cache.payload(0).is_none());
    assert!(cache.snapshot_tokens(0).is_none());
    assert_eq!(
        cache.restore(0, &target(&mut device, &snapshot, 2)),
        RestoreOutcome::Failed
    );
    let metrics = cache.metrics();
    assert_eq!(metrics.bytes_used, 0);
    assert_eq!(metrics.quota_bytes, 0);
    assert_eq!(metrics.stores_issued, 0);
    assert_eq!(metrics.lookups, 0);
}

#[test]
fn shared_device_pages_are_copied_once() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(8 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let first = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 2, false, 1);
        write_snapshot(cache.engine_mut(), &first);
        store_resident(&mut cache, &first, 1);
        assert_eq!(cache.metrics().pages_copied, 8);

        // The second snapshot shares the first two pages of every compressor and adds one.
        let second = snapshot(&mut device, SnapshotKind::Turn, &tokens(9), 3, false, 1);
        write_snapshot(cache.engine_mut(), &second);
        store_resident(&mut cache, &second, 2);
        assert_eq!(cache.metrics().pages_copied, 12);
        assert_eq!(cache.metrics().pages_shared, 8);
    }
}

#[test]
fn content_fidelity_through_store_and_restore() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(4 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let snapshot = snapshot(&mut device, SnapshotKind::Prompt, &tokens(16), 2, true, 1);
        write_snapshot(cache.engine_mut(), &snapshot);
        let expected = stored_bytes(cache.engine_mut(), &snapshot);
        store_resident(&mut cache, &snapshot, 7);
        let key = cache.lookup(&tokens(16)).expect("host hit").key;
        let target = target(&mut device, &snapshot, 2);
        assert!(matches!(
            cache.restore(key, &target),
            RestoreOutcome::Done { .. }
        ));
        assert_eq!(restored_bytes(cache.engine_mut(), &target), expected);
    }
}

#[test]
fn late_overwrite_before_tick_is_what_restores() {
    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    write_snapshot(cache.engine_mut(), &snapshot);
    let StoreOutcome::Issued(_) = cache.store(&snapshot, 1) else {
        panic!("expected an issued store");
    };
    // The copy reads its source when it executes, so an overwrite before `tick` is what lands.
    let overwritten = snapshot.pages[0][0].segments[0];
    let new_bytes: Vec<u8> = (0..overwritten.bytes).map(|i| 0xAB ^ i as u8).collect();
    cache.engine_mut().write_device(overwritten, &new_bytes);
    settle(&mut cache);
    cache.tick();
    let key = cache.lookup(&tokens(8)).expect("host hit").key;
    let target = target(&mut device, &snapshot, 2);
    assert!(matches!(
        cache.restore(key, &target),
        RestoreOutcome::Done { .. }
    ));
    let restored = restored_bytes(cache.engine_mut(), &target);
    assert_eq!(&restored[..overwritten.bytes], new_bytes.as_slice());
}

#[test]
fn before_device_evict_waits_or_drops() {
    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnRetain);
    assert_eq!(cache.before_device_evict(None), EvictDecision::Clean);

    let mut device = Device::new(DEVICE_BYTES);
    let snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    write_snapshot(cache.engine_mut(), &snap);
    let StoreOutcome::Issued(ticket) = cache.store(&snap, 1) else {
        panic!("expected an issued store");
    };
    assert!(matches!(
        cache.before_device_evict(Some(ticket)),
        EvictDecision::WaitedClean { .. }
    ));
    assert_eq!(cache.metrics().stores_completed, 1);
    assert_eq!(cache.metrics().evict_waits, 1);
    assert!(cache.metrics().evict_wait_ns > 0);
    // A ticket that is no longer pending is clean.
    assert_eq!(
        cache.before_device_evict(Some(ticket)),
        EvictDecision::Clean
    );

    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);
    let stalled = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    write_snapshot(cache.engine_mut(), &stalled);
    cache
        .engine_mut()
        .inject(CopyFault::StreamStalls(Stream::Store));
    let StoreOutcome::Issued(ticket) = cache.store(&stalled, 1) else {
        panic!("expected an issued store");
    };
    assert_eq!(
        cache.before_device_evict(Some(ticket)),
        EvictDecision::Held
    );
    assert_eq!(cache.metrics().stores_failed, 0);
    assert_eq!(cache.metrics().evict_drops_uncached, 0);
    assert!(cache.metrics().bytes_used > 0);
    assert!(cache.tick().failed.is_empty());
}

#[test]
fn an_issue_failure_is_reported_by_tick() {
    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    write_snapshot(cache.engine_mut(), &snapshot);
    cache
        .engine_mut()
        .inject(CopyFault::IssueFails(Stream::Store));
    let StoreOutcome::Issued(ticket) = cache.store(&snapshot, 1) else {
        panic!("expected an issued store");
    };
    let report = cache.tick();
    assert_eq!(report.failed, vec![ticket]);
    assert!(report.completed.is_empty());
    assert_eq!(cache.metrics().stores_failed, 1);
    assert_eq!(cache.metrics().bytes_used, 0);
}

#[test]
fn restore_timeout_leaves_the_snapshot_resident() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let slow = CopyModel {
            d2h_bytes_per_ns: 25.0,
            h2d_bytes_per_ns: 0.001,
            per_copy_latency_ns: 10_000,
        };
        let mut config = config(4 * CHUNK as u64, mode);
        config.restore_budget_ns = 1_000;
        let mut cache = cache(config, slow, DEVICE_BYTES);
        let mut device = Device::new(DEVICE_BYTES);
        let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &snapshot);
        store_resident(&mut cache, &snapshot, 1);
        let key = cache.lookup(&tokens(8)).expect("host hit").key;
        let target = target(&mut device, &snapshot, 2);
        assert_eq!(cache.restore(key, &target), RestoreOutcome::TimedOut);
        assert!(cache.snapshot_tokens(key).is_some());
        assert_eq!(cache.metrics().restore_timeouts, 1);
        assert_eq!(cache.metrics().restores, 0);
    }
}

#[test]
fn a_mismatched_restore_target_fails() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(4 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &snapshot);
        store_resident(&mut cache, &snapshot, 1);
        let key = cache.lookup(&tokens(8)).expect("host hit").key;
        let mut target = target(&mut device, &snapshot, 2);
        target.pages[0].pop();
        assert_eq!(cache.restore(key, &target), RestoreOutcome::Failed);
        assert_eq!(cache.metrics().restore_failures, 1);
        assert!(cache.snapshot_tokens(key).is_some());
    }
}

#[test]
fn on_evict_defers_until_the_device_evicts() {
    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnEvict);
    let mut device = Device::new(DEVICE_BYTES);
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    write_snapshot(cache.engine_mut(), &snapshot);
    let StoreOutcome::Deferred(ticket) = cache.store(&snapshot, 1) else {
        panic!("expected a deferred store");
    };
    // Nothing is planned or copied until the engine evicts the snapshot.
    assert_eq!(cache.engine_mut().pending(Stream::Store), 0);
    assert_eq!(cache.metrics().bytes_used, 0);
    assert_eq!(cache.tick(), TickReport::default());
    assert!(cache.lookup(&tokens(8)).is_none());
    assert!(matches!(
        cache.before_device_evict(Some(ticket)),
        EvictDecision::WaitedClean { .. }
    ));
    assert!(cache.lookup(&tokens(8)).is_some());
    assert_eq!(cache.metrics().stores_completed, 1);
}

#[test]
fn payload_follows_the_snapshot() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(4 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let first = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &first);
        store_resident(&mut cache, &first, 10);
        let key = cache.lookup(&tokens(8)).expect("host hit").key;
        assert_eq!(cache.payload(key), Some(&10));

        // A same-tokens store replaces the snapshot and drops the old payload.
        let second = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 2);
        write_snapshot(cache.engine_mut(), &second);
        store_resident(&mut cache, &second, 20);
        let new_key = cache.lookup(&tokens(8)).expect("host hit").key;
        assert_ne!(new_key, key);
        assert_eq!(cache.payload(new_key), Some(&20));
        assert_eq!(cache.payload(key), None);
        assert_eq!(cache.metrics().stores_replaced, 1);
    }
}

#[test]
fn host_eviction_keeps_bytes_within_quota() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let quota = 4 * CHUNK as u64;
        let mut cache = default_cache(quota, mode);
        let mut device = Device::new(DEVICE_BYTES);
        for generation in 0..40u32 {
            let snapshot = snapshot(
                &mut device,
                SnapshotKind::Turn,
                &tokens(8 + generation as usize),
                1,
                false,
                generation,
            );
            write_snapshot(cache.engine_mut(), &snapshot);
            store_resident(&mut cache, &snapshot, generation as u64);
            assert!(cache.metrics().bytes_used <= quota);
        }
        assert!(cache.metrics().host_evictions > 0);
        assert!(cache.metrics().resident_snapshots > 0);
        assert!(cache.metrics().host_evicted_bytes > 0);
    }
}

#[test]
fn a_restored_page_is_shared_by_a_later_store() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(8 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &snapshot);
        store_resident(&mut cache, &snapshot, 1);
        let copied = cache.metrics().pages_copied;
        let key = cache.lookup(&tokens(8)).expect("host hit").key;
        let target = target(&mut device, &snapshot, 2);
        assert!(matches!(
            cache.restore(key, &target),
            RestoreOutcome::Done { .. }
        ));
        // A store of the restored identities shares every page: nothing is copied again.
        let restored = DeviceSnapshot {
            meta: snapshot.meta.clone(),
            pages: target.pages.clone(),
            tail: target.tail.clone(),
            draft: target.draft.clone(),
            scores: target.scores.clone(),
        };
        store_resident(&mut cache, &restored, 2);
        assert_eq!(cache.metrics().pages_copied, copied);
    }
}

/// Two restores of one snapshot share its host pages. A failed store, freed device pages and the
/// eviction of either follow-up leave the bytes to the others, and the last one frees them.
#[test]
fn pages_shared_by_two_restores_stay_until_their_last_snapshot_goes() {
    for (failed, leaves_first) in [(false, 0), (true, 0), (true, 1), (true, 2)] {
        let mut cache = default_cache(8 * CHUNK as u64, StoreMode::OnRetain);
        let mut device = Device::new(DEVICE_BYTES);
        let original = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &original);
        store_resident(&mut cache, &original, 1);
        let mut keys = vec![cache.lookup(&tokens(8)).expect("host hit").key];
        let copied = cache.metrics().pages_copied;
        // Both restores run before either follow-up is stored.
        let targets = [2, 3].map(|generation| target(&mut device, &original, generation));
        for target in &targets { assert!(matches!(cache.restore(keys[0], target), RestoreOutcome::Done { .. })); }
        let mut kept = vec![original.clone()];
        for (index, target) in targets.iter().enumerate() {
            let mut next = snapshot(&mut device, SnapshotKind::Turn, &[90 + index as u32, 7], 0, false, 9);
            write_snapshot(cache.engine_mut(), &next);
            next.pages = target.pages.clone();
            if failed {
                cache.engine_mut().inject(CopyFault::IssueFails(Stream::Store));
                let StoreOutcome::Issued(ticket) = cache.store(&next, 0) else { panic!("expected an issued store") };
                assert_eq!(cache.tick().failed, vec![ticket]);
            }
            store_resident(&mut cache, &next, 2);
            keys.push(cache.lookup(&next.meta.tokens).expect("host hit").key);
            kept.push(next);
        }
        assert_eq!(cache.metrics().pages_copied, copied, "a follow-up copied the shared pages");
        let expected: Vec<_> = kept.iter().map(|next| stored_bytes(cache.engine(), next)).collect();
        for page in targets[0].pages.iter().flatten() { cache.device_page_freed(page.id); }

        for gone in (0..3).map(|index| (leaves_first + index) % 3) {
            assert!(cache.remove_for_test(keys[gone]));
            keys[gone] = Key::MAX;
            // A stranger takes every page that is free by now.
            let stranger = snapshot(&mut device, SnapshotKind::Prompt, &[500 + gone as u32], 3, false, 50 + gone as u32);
            let junk: Vec<_> = stranger.pages.iter().flatten().flat_map(|page| page.segments.clone()).collect();
            for range in junk { cache.engine_mut().write_device(range, &vec![0xEE; range.bytes]); }
            store_resident(&mut cache, &stranger, 3);
            for index in (0..3).filter(|&index| keys[index] != Key::MAX) {
                let target = target(&mut device, &kept[index], 100 + index as u32);
                assert!(matches!(cache.restore(keys[index], &target), RestoreOutcome::Done { .. }));
                assert_eq!(restored_bytes(cache.engine(), &target), expected[index],
                    "failed {failed}, {gone} gone: snapshot {index} came back with other bytes");
            }
            let key = cache.lookup(&stranger.meta.tokens).expect("host hit").key;
            assert!(cache.remove_for_test(key));
        }
        assert_eq!(cache.metrics().bytes_used, 0);
    }
}

#[test]
fn device_page_freed_forgets_the_share() {
    for mode in [StoreMode::OnRetain, StoreMode::OnEvict] {
        let mut cache = default_cache(8 * CHUNK as u64, mode);
        let mut device = Device::new(DEVICE_BYTES);
        let first = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
        write_snapshot(cache.engine_mut(), &first);
        store_resident(&mut cache, &first, 1);
        let copied = cache.metrics().pages_copied;
        cache.device_page_freed(first.pages[0][0].id);
        let second = snapshot(&mut device, SnapshotKind::Turn, &tokens(9), 1, false, 1);
        write_snapshot(cache.engine_mut(), &second);
        store_resident(&mut cache, &second, 2);
        // The freed identity is copied again; the other three pages stay shared.
        assert_eq!(cache.metrics().pages_copied, copied + 1);
    }
}

/// A class can be exhausted while `bytes_used` is under quota (chunks are carved per class).
/// Stores then evict the least recently used unpinned snapshot and retry, and only skip once
/// every resident snapshot is pinned.
#[test]
fn class_exhaustion_evicts_until_it_fits() {
    let quota = 3 * CHUNK as u64;
    let mut cache = default_cache(quota, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);
    // The page class fills first: four one-page-per-compressor snapshots fill the page chunk.
    for generation in 0..4u32 {
        let snapshot = snapshot(
            &mut device,
            SnapshotKind::Turn,
            &tokens(8 + generation as usize),
            1,
            false,
            generation,
        );
        write_snapshot(cache.engine_mut(), &snapshot);
        let StoreOutcome::Issued(_) = cache.store(&snapshot, generation as u64) else {
            panic!("store {generation} skipped");
        };
        settle(&mut cache);
        cache.tick();
    }
    let evictions_before = cache.metrics().host_evictions;
    // Further stores keep succeeding by evicting, never skipping.
    for generation in 4..12u32 {
        let snapshot = snapshot(
            &mut device,
            SnapshotKind::Turn,
            &tokens(8 + generation as usize),
            1,
            false,
            generation,
        );
        write_snapshot(cache.engine_mut(), &snapshot);
        let StoreOutcome::Issued(_) = cache.store(&snapshot, generation as u64) else {
            panic!("store {generation} skipped");
        };
        settle(&mut cache);
        cache.tick();
        assert!(cache.metrics().bytes_used <= quota);
    }
    assert!(cache.metrics().host_evictions > evictions_before);

    // Pin every resident snapshot: a store now has nothing to evict and skips.
    for generation in 0..12u32 {
        if let Some(hit) = cache.lookup(&tokens(8 + generation as usize)) {
            cache.pin(hit.key);
        }
    }
    let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(64), 1, false, 99);
    write_snapshot(cache.engine_mut(), &snapshot);
    assert_eq!(
        cache.store(&snapshot, 99),
        StoreOutcome::Skipped(SkipReason::Exhausted)
    );
}

/// A snapshot of one page in compressor 0 over `tokens`, as the eviction tests size them.
fn one_page(device: &mut Device, kind: SnapshotKind, tokens: &[u32], page: u32) -> DeviceSnapshot {
    let layout = layout();
    let mut pages: [Vec<DevicePage>; cuteafd_hostcache::PAGE_BANKS] = std::array::from_fn(|_| Vec::new());
    pages[0].push(DevicePage {
        id: DevicePageId { compressor: 0, page, generation: 0 },
        segments: vec![device.range(layout.page)],
    });
    DeviceSnapshot {
        meta: SnapshotMeta { kind, tokens: tokens.to_vec(), end: tokens.len() as u32, has_draft: false },
        pages,
        tail: vec![device.range(layout.tail)],
        draft: None,
        scores: vec![device.range(layout.scores)],
    }
}

/// One poll commits every store that completed since the last at one clock reading.
/// `LeastRecent` still evicts them in commit order, whatever their kind; the per-poll
/// timestamp tied them and evicted the newer prompt snapshot first.
#[test]
fn stores_committed_by_one_poll_are_evicted_in_commit_order() {
    // Four 8 KiB chunks hold two one-page snapshots; a third store's tail evicts one.
    let config = Config { bytes: 4 * 8192, chunk_bytes: 8192, ..config(0, StoreMode::OnRetain) };
    let engine = StubCopyEngine::new(CopyModel::default(), DEVICE_BYTES, config.bytes as usize);
    let mut cache: HostCache<StubCopyEngine, Payload> =
        HostCache::with_rule(config, layout(), engine, ReuseRule::V41, EvictionOrder::LeastRecent).expect("cache");
    let mut device = Device::new(DEVICE_BYTES);
    // A turn snapshot, then another conversation's prompt snapshot, completed by one poll.
    let turn: Vec<u32> = (100..120).collect();
    let prompt: Vec<u32> = (200..220).collect();
    let first = one_page(&mut device, SnapshotKind::Turn, &turn, 1);
    let second = one_page(&mut device, SnapshotKind::Prompt, &prompt, 2);
    assert!(matches!(cache.store(&first, 1), StoreOutcome::Issued(_)));
    assert!(matches!(cache.store(&second, 2), StoreOutcome::Issued(_)));
    settle(&mut cache);
    assert_eq!(cache.tick().completed.len(), 2);
    let third = one_page(&mut device, SnapshotKind::Turn, &(300..320).collect::<Vec<u32>>(), 3);
    store_resident(&mut cache, &third, 3);
    assert_eq!(cache.metrics().host_evictions, 1);
    assert!(cache.lookup(&turn).is_none(), "the first commit is the least recently used");
    assert!(cache.lookup(&prompt).is_some(), "the newer prompt snapshot stays");
}

/// A stub that fails the `skip + 1`-th store-stream copy, with a configurable copy budget.
fn fail_after_cache(
    bytes: u64,
    model: CopyModel,
    skip: usize,
    copy_budget_ns: u64,
) -> HostCache<FailAfter, Payload> {
    let mut config = config(bytes, StoreMode::OnRetain);
    config.copy_budget_ns = copy_budget_ns;
    let engine = FailAfter::new(
        StubCopyEngine::new(model, DEVICE_BYTES, bytes as usize),
        skip,
    );
    HostCache::new(config, layout(), engine).expect("cache")
}

/// A mid-plan issue failure must drain the copies already issued before the plan's slabs are
/// released; an exceptional barrier finishes slow copies and holds genuinely stalled copies.
#[test]
fn a_mid_plan_issue_failure_drains_before_releasing_slabs() {
    // Fast copies: the already-issued copy drains within the budget, so the plan is released.
    let mut cache = fail_after_cache(4 * CHUNK as u64, CopyModel::default(), 1, 50_000_000);
    let mut device = Device::new(DEVICE_BYTES);
    let snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 2, false, 1);
    write_snapshot(cache.engine_mut().inner_mut(), &snap);
    let StoreOutcome::Issued(ticket) = cache.store(&snap, 1) else {
        panic!("expected an issued store");
    };
    let report = cache.tick();
    assert_eq!(report.failed, vec![ticket]);
    assert_eq!(cache.metrics().stores_failed, 1);
    assert_eq!(cache.metrics().store_drain_timeouts, 0);
    assert_eq!(cache.metrics().bytes_used, 0);

    // Slow copies exceed the ordinary budget, but the release barrier drains them.
    let slow = CopyModel {
        d2h_bytes_per_ns: 0.001,
        h2d_bytes_per_ns: 25.0,
        per_copy_latency_ns: 10_000,
    };
    let mut cache = fail_after_cache(4 * CHUNK as u64, slow, 1, 1_000);
    let mut device = Device::new(DEVICE_BYTES);
    let snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 2, false, 1);
    write_snapshot(cache.engine_mut().inner_mut(), &snap);
    let StoreOutcome::Issued(ticket) = cache.store(&snap, 1) else {
        panic!("expected an issued store");
    };
    assert_eq!(cache.engine_mut().inner_mut().pending(Stream::Store), 0);
    assert_eq!(cache.metrics().bytes_used, 0);
    let report = cache.tick();
    assert_eq!(report.failed, vec![ticket]);
    assert_eq!(cache.metrics().stores_failed, 1);
    assert_eq!(cache.metrics().store_drain_timeouts, 0);

    // A stalled stream cannot prove completion: neither tier may reuse its storage.
    let mut cache = fail_after_cache(4 * CHUNK as u64, slow, 1, 1_000);
    write_snapshot(cache.engine_mut().inner_mut(), &snap);
    cache.engine_mut().inner_mut().inject(CopyFault::StreamStalls(Stream::Store));
    let StoreOutcome::Issued(ticket) = cache.store(&snap, 1) else {
        panic!("expected an issued store");
    };
    let held = cache.metrics().bytes_used;
    assert!(held > 0);
    assert!(cache.tick().failed.is_empty());
    assert_eq!(cache.before_device_evict(Some(ticket)), EvictDecision::Held);
    assert_eq!(cache.metrics().store_drain_timeouts, 1);
    cache.engine_mut().inner_mut().advance(1_000_000_000);
    assert_eq!(cache.metrics().bytes_used, held);
}

/// Every shape inconsistency `parts_fit` documents is a `Malformed` skip.
#[test]
fn malformed_shapes_are_skipped() {
    let mut cache = default_cache(4 * CHUNK as u64, StoreMode::OnRetain);
    let mut device = Device::new(DEVICE_BYTES);

    // Draft present without `has_draft`.
    let mut snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 1);
    snap.draft = Some(device.ranges(1, layout().draft));
    assert_eq!(
        cache.store(&snap, 1),
        StoreOutcome::Skipped(SkipReason::Malformed)
    );

    // Draft absent with `has_draft`.
    let mut snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, true, 2);
    snap.draft = None;
    assert_eq!(
        cache.store(&snap, 2),
        StoreOutcome::Skipped(SkipReason::Malformed)
    );

    // Empty tail.
    let mut snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 3);
    snap.tail.clear();
    assert_eq!(
        cache.store(&snap, 3),
        StoreOutcome::Skipped(SkipReason::Malformed)
    );

    // Empty scores with the class enabled.
    let mut snap = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, false, 4);
    snap.scores.clear();
    assert_eq!(
        cache.store(&snap, 4),
        StoreOutcome::Skipped(SkipReason::Malformed)
    );
}

/// A part the layout disables must be absent, not merely empty.
#[test]
fn disabled_classes_reject_present_parts() {
    for layout in [
        Layout {
            scores: 0,
            ..layout()
        },
        Layout {
            draft: 0,
            ..layout()
        },
    ] {
        let config = config(4 * CHUNK as u64, StoreMode::OnRetain);
        let engine = StubCopyEngine::new(CopyModel::default(), DEVICE_BYTES, config.bytes as usize);
        let mut cache = HostCache::new(config, layout, engine).expect("cache");
        let mut device = Device::new(DEVICE_BYTES);
        let snapshot = snapshot(&mut device, SnapshotKind::Turn, &tokens(8), 1, true, 1);
        assert_eq!(
            cache.store(&snapshot, 1),
            StoreOutcome::Skipped(SkipReason::Malformed)
        );
    }
}

#[derive(Clone, Debug)]
enum Op {
    Store {
        kind: SnapshotKind,
        tokens: Vec<u32>,
        pages: usize,
        has_draft: bool,
    },
    Tick,
    Evict,
    Lookup {
        tokens: Vec<u32>,
    },
    Restore,
    Free {
        id: DevicePageId,
    },
}

fn operation() -> impl Strategy<Value = Op> {
    prop_oneof![
        (
            any::<bool>(),
            prop::collection::vec(0u32..4, 1..8),
            0usize..3,
            any::<bool>(),
        )
            .prop_map(|(turn, tokens, pages, has_draft)| Op::Store {
                kind: if turn {
                    SnapshotKind::Turn
                } else {
                    SnapshotKind::Prompt
                },
                tokens,
                pages,
                has_draft,
            }),
        Just(Op::Tick),
        Just(Op::Evict),
        prop::collection::vec(0u32..4, 1..8).prop_map(|tokens| Op::Lookup { tokens }),
        Just(Op::Restore),
        (0u8..4, 0u32..8, 0u32..3).prop_map(|(compressor, page, generation)| Op::Free {
            id: DevicePageId {
                compressor,
                page,
                generation,
            },
        }),
    ]
}

/// Take the model key of a reported ticket out of the pending list.
fn take_pending(pending: &mut Vec<(StoreTicket, Key)>, ticket: StoreTicket) -> Key {
    let index = pending
        .iter()
        .position(|(candidate, _)| *candidate == ticket)
        .expect("reported ticket was pending");
    pending.remove(index).1
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn random_sequences_keep_the_invariants(ops in prop::collection::vec(operation(), 1..40), banks: bool) {
        let quota = 8 * CHUNK as u64;
        // The facade evicts to the pool's quota exactly after every commit.
        let evict_quota = quota;
        // Each case runs in one host eviction order, the model in the same.
        let order = if banks { EvictionOrder::Banks } else { EvictionOrder::LeastRecent };
        let mut cache = ordered_cache(quota, StoreMode::OnRetain, order);
        let mut model = Model::with_order(order);
        let mut device = Device::new(DEVICE_BYTES);
        let mut stored: HashMap<Key, DeviceSnapshot> = HashMap::new();
        let mut planned: HashMap<Key, DeviceSnapshot> = HashMap::new();
        let mut pending: Vec<(StoreTicket, Key)> = Vec::new();
        let mut issued: HashSet<StoreTicket> = HashSet::new();
        let mut reported: HashSet<StoreTicket> = HashSet::new();
        let mut generation = 0u32;

        for op in ops {
            match op {
                Op::Store { kind, tokens, pages, has_draft } => {
                    generation += 1;
                    let snapshot = snapshot(&mut device, kind, &tokens, pages, has_draft, generation);
                    write_snapshot(cache.engine_mut(), &snapshot);
                    let outcome = cache.store(&snapshot, generation as u64);
                    // The cache may evict unpinned snapshots while planning under class
                    // exhaustion; mirror that before planning the model's copy.
                    reconcile(&cache, &mut model, &snapshot.meta);
                    stored.retain(|key, _| model.snapshots.contains_key(key));
                    if let StoreOutcome::Issued(ticket) | StoreOutcome::Deferred(ticket) = outcome {
                        let key = model.plan(&snapshot.meta, &device_pages(&snapshot));
                        planned.insert(key, snapshot);
                        pending.push((ticket, key));
                        issued.insert(ticket);
                    }
                }
                Op::Tick => {
                    settle(&mut cache);
                    let report = cache.tick();
                    for ticket in report.completed {
                        let key = take_pending(&mut pending, ticket);
                        model.commit(key);
                        model.evict_to(evict_quota);
                        if let Some(snapshot) = planned.remove(&key) {
                            stored.insert(key, snapshot);
                        }
                        stored.retain(|key, _| model.snapshots.contains_key(key));
                        prop_assert!(reported.insert(ticket), "ticket reported twice");
                    }
                    for ticket in report.failed {
                        let key = take_pending(&mut pending, ticket);
                        model.abort(key);
                        planned.remove(&key);
                        prop_assert!(reported.insert(ticket), "ticket reported twice");
                    }
                }
                Op::Evict => {
                    if let Some(index) = pending.len().checked_sub(1) {
                        let (ticket, key) = pending.remove(index);
                        match cache.before_device_evict(Some(ticket)) {
                            EvictDecision::WaitedClean { .. } => {
                                model.commit(key);
                                model.evict_to(evict_quota);
                                if let Some(snapshot) = planned.remove(&key) {
                                    stored.insert(key, snapshot);
                                }
                                stored.retain(|key, _| model.snapshots.contains_key(key));
                            }
                            EvictDecision::DroppedUncached => {
                                model.abort(key);
                                planned.remove(&key);
                            }
                            EvictDecision::Held => panic!("non-stalling schedule failed its release barrier"),
                            EvictDecision::Clean => {
                                prop_assert!(false, "a pending ticket was clean");
                            }
                        }
                        prop_assert!(reported.insert(ticket), "ticket reported twice");
                    }
                }
                Op::Lookup { tokens } => {
                    let hit = cache.lookup(&tokens);
                    let expected = model.lookup(&tokens);
                    match (hit, expected) {
                        (Some(hit), Some((common, frontier, key))) => {
                            prop_assert_eq!(hit.key, key);
                            prop_assert_eq!(hit.common, common);
                            prop_assert_eq!(hit.frontier, frontier);
                        }
                        (None, None) => {}
                        (hit, expected) => {
                            prop_assert!(false, "lookup mismatch: {:?} vs {:?}", hit, expected);
                        }
                    }
                }
                Op::Restore => {
                    if let Some((&key, snapshot)) = stored.iter().next() {
                        generation += 1;
                        let target = target(&mut device, snapshot, generation);
                        let _ = cache.restore(key, &target);
                        prop_assert!(
                            cache.snapshot_tokens(key).is_some(),
                            "a restored snapshot was evicted"
                        );
                    }
                }
                Op::Free { id } => {
                    cache.device_page_freed(id);
                    model.device_page_freed(id);
                }
            }
            prop_assert!(cache.metrics().bytes_used <= quota);
        }

        // Drain whatever is still in flight; every issued ticket is reported exactly once.
        while let Some((ticket, key)) = pending.pop() {
            match cache.before_device_evict(Some(ticket)) {
                EvictDecision::WaitedClean { .. } => {
                    model.commit(key);
                    model.evict_to(evict_quota);
                }
                EvictDecision::DroppedUncached => model.abort(key),
                EvictDecision::Held => panic!("non-stalling schedule failed its release barrier"),
                EvictDecision::Clean => {}
            }
            planned.remove(&key);
            prop_assert!(reported.insert(ticket), "ticket reported twice");
        }
        prop_assert_eq!(issued, reported);
    }
}

/// A stub wrapper that can fail `Stream::Restore` barriers (and optionally `record`) on demand
/// while counting barrier attempts, leaving queued copies in the inner stub until recovery.
struct BarrierControl {
    inner: StubCopyEngine,
    fail_restore_barrier: bool,
    fail_restore_record: bool,
    restore_barrier_calls: usize,
}

impl BarrierControl {
    fn new(inner: StubCopyEngine) -> Self {
        Self {
            inner,
            fail_restore_barrier: false,
            fail_restore_record: false,
            restore_barrier_calls: 0,
        }
    }
}

impl cuteafd_hostcache::pool::PinnedMemory for BarrierControl {
    fn allocate_chunk(
        &mut self,
        bytes: usize,
    ) -> anyhow::Result<cuteafd_hostcache::pool::HostChunk> {
        self.inner.allocate_chunk(bytes)
    }

    fn release_chunk(
        &mut self,
        chunk: cuteafd_hostcache::pool::HostChunk,
    ) -> anyhow::Result<()> {
        self.inner.release_chunk(chunk)
    }
}

impl cuteafd_hostcache::copy::CopyEngine for BarrierControl {
    fn d2h(
        &mut self,
        stream: Stream,
        src: DeviceRange,
        dst: cuteafd_hostcache::pool::HostRange,
    ) -> anyhow::Result<()> {
        self.inner.d2h(stream, src, dst)
    }

    fn h2d(
        &mut self,
        stream: Stream,
        src: cuteafd_hostcache::pool::HostRange,
        dst: DeviceRange,
    ) -> anyhow::Result<()> {
        self.inner.h2d(stream, src, dst)
    }

    fn d2h_many(
        &mut self,
        stream: Stream,
        copies: &[(DeviceRange, cuteafd_hostcache::pool::HostRange)],
    ) -> anyhow::Result<()> {
        self.inner.d2h_many(stream, copies)
    }

    fn h2d_many(
        &mut self,
        stream: Stream,
        copies: &[(cuteafd_hostcache::pool::HostRange, DeviceRange)],
    ) -> anyhow::Result<()> {
        self.inner.h2d_many(stream, copies)
    }

    fn submission_count(&self) -> u64 {
        self.inner.submission_count()
    }

    fn record(&mut self, stream: Stream) -> anyhow::Result<cuteafd_hostcache::copy::Event> {
        if stream == Stream::Restore && self.fail_restore_record {
            self.fail_restore_record = false;
            anyhow::bail!("injected restore record failure");
        }
        self.inner.record(stream)
    }

    fn completed(&mut self, event: cuteafd_hostcache::copy::Event) -> anyhow::Result<bool> {
        self.inner.completed(event)
    }

    fn wait(&mut self, event: cuteafd_hostcache::copy::Event, budget_ns: u64) -> anyhow::Result<bool> {
        self.inner.wait(event, budget_ns)
    }

    fn release_barrier(&mut self, stream: Stream) -> anyhow::Result<()> {
        if stream == Stream::Restore {
            self.restore_barrier_calls += 1;
            if self.fail_restore_barrier {
                anyhow::bail!("injected transient restore barrier failure");
            }
        }
        self.inner.release_barrier(stream)
    }

    fn now_ns(&self) -> u64 {
        self.inner.now_ns()
    }
}

fn barrier_cache(
    bytes: u64,
    mode: StoreMode,
    restore_budget_ns: u64,
) -> HostCache<BarrierControl, Payload> {
    let slow = CopyModel {
        d2h_bytes_per_ns: 25.0,
        h2d_bytes_per_ns: 0.001,
        per_copy_latency_ns: 10_000,
    };
    let mut cfg = config(bytes, mode);
    cfg.restore_budget_ns = restore_budget_ns;
    let engine = BarrierControl::new(StubCopyEngine::new(slow, DEVICE_BYTES, bytes as usize));
    HostCache::new(cfg, layout(), engine).expect("cache")
}

fn fill_pattern(engine: &mut StubCopyEngine, snap: &DeviceSnapshot, seed: u8) {
    for list in &snap.pages {
        for page in list {
            for seg in &page.segments {
                let data: Vec<u8> = (0..seg.bytes).map(|i| seed.wrapping_add(i as u8)).collect();
                engine.write_device(*seg, &data);
            }
        }
    }
    for seg in snap
        .tail
        .iter()
        .chain(snap.draft.iter().flatten())
        .chain(snap.scores.iter())
    {
        let data: Vec<u8> = (0..seg.bytes).map(|i| seed.wrapping_add(i as u8)).collect();
        engine.write_device(*seg, &data);
    }
}

#[test]
fn failed_restore_barrier_keeps_pin_blocks_same_token_replace_and_retries_on_tick() {
    let mut cache = barrier_cache(8 * CHUNK as u64, StoreMode::OnRetain, 1_000);
    let mut device = Device::new(DEVICE_BYTES);
    let key_tokens = tokens(8);

    let first = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 1);
    fill_pattern(&mut cache.engine_mut().inner, &first, 0x11);
    let expected_first = stored_bytes(&cache.engine().inner, &first);
    let StoreOutcome::Issued(_) = cache.store(&first, 10) else {
        panic!("expected issued store");
    };
    cache.engine_mut().inner.advance(1_000_000_000);
    assert_eq!(cache.tick().committed.len(), 1);
    let key1 = cache.lookup(&key_tokens).expect("first hit").key;
    let single_bytes = cache.metrics().bytes_used;

    // A timed-out restore whose release_barrier fails must keep its pin.
    cache.engine_mut().fail_restore_barrier = true;
    let target1 = target(&mut device, &first, 2);
    assert_eq!(cache.restore(key1, &target1), RestoreOutcome::TimedOut);
    assert!(cache.pinned(key1), "failed release_barrier must keep pin");
    assert_eq!(cache.engine().restore_barrier_calls, 1);

    // While the barrier still fails, tick retries it, keeps the pin, and refuses same-token replace.
    let second = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 3);
    fill_pattern(&mut cache.engine_mut().inner, &second, 0x22);
    let StoreOutcome::Issued(ticket2) = cache.store(&second, 20) else {
        panic!("expected issued replacement store");
    };
    cache.engine_mut().inner.advance(1_000_000_000);
    let report = cache.tick();
    assert_eq!(cache.engine().restore_barrier_calls, 2);
    assert!(cache.pinned(key1), "pin must stay while barrier fails");
    assert_eq!(report.failed, vec![ticket2]);
    assert!(report.completed.is_empty() && report.committed.is_empty());
    assert_eq!(cache.payload(key1), Some(&10));
    assert_eq!(cache.metrics().stores_replaced, 0);
    assert_eq!(cache.metrics().stores_failed, 1);
    assert_eq!(cache.metrics().stores_completed, 1);
    assert_eq!(cache.metrics().bytes_used, single_bytes);

    // Once the barrier recovers, tick retries it and drops the restore pin; the queued H2D
    // drained into target1 with first's intact bytes.
    cache.engine_mut().fail_restore_barrier = false;
    let report = cache.tick();
    assert!(report.completed.is_empty() && report.failed.is_empty());
    assert_eq!(cache.engine().restore_barrier_calls, 3);
    assert!(!cache.pinned(key1), "recovered barrier retry must unpin");
    assert_eq!(restored_bytes(&cache.engine().inner, &target1), expected_first);

    // A replacement with the same tokens now succeeds and drops the old snapshot.
    let third = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 7);
    fill_pattern(&mut cache.engine_mut().inner, &third, 0x33);
    let StoreOutcome::Issued(ticket3) = cache.store(&third, 30) else {
        panic!("expected issued third store");
    };
    cache.engine_mut().inner.advance(1_000_000_000);
    let report = cache.tick();
    assert_eq!(report.completed, vec![ticket3]);
    assert_eq!(cache.metrics().stores_replaced, 1);
    assert_eq!(cache.metrics().stores_completed, 2);
    assert_eq!(cache.metrics().bytes_used, single_bytes);
    let key3 = cache.lookup(&key_tokens).expect("third hit").key;
    assert_ne!(key3, key1);
    assert_eq!(cache.payload(key1), None);
    assert_eq!(cache.payload(key3), Some(&30));
    // No extra barrier calls once no restore pin is held.
    assert_eq!(cache.engine().restore_barrier_calls, 3);
}

#[test]
fn failed_issue_barrier_keeps_multiple_pins_honors_caller_pin_and_blocks_on_evict_replace() {
    let mut cache = barrier_cache(8 * CHUNK as u64, StoreMode::OnEvict, 100_000_000_000);
    let mut device = Device::new(DEVICE_BYTES);
    let key_tokens = tokens(8);

    let first = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 1);
    fill_pattern(&mut cache.engine_mut().inner, &first, 0x44);
    let StoreOutcome::Deferred(ticket1) = cache.store(&first, 10) else {
        panic!("expected deferred store");
    };
    assert!(matches!(
        cache.before_device_evict(Some(ticket1)),
        EvictDecision::WaitedClean { .. }
    ));
    let key1 = cache.lookup(&key_tokens).expect("first hit").key;
    let single_bytes = cache.metrics().bytes_used;
    let expected_first = stored_bytes(&cache.engine().inner, &first);

    // Hold a caller retention pin plus two failed IssueOutcome::FailedHeld restores.
    cache.pin(key1);
    cache.engine_mut().fail_restore_barrier = true;
    let target1 = target(&mut device, &first, 2);
    for expected_calls in [1usize, 2usize] {
        cache.engine_mut().fail_restore_record = true;
        assert_eq!(cache.restore(key1, &target1), RestoreOutcome::TimedOut);
        assert_eq!(cache.engine().restore_barrier_calls, expected_calls);
    }
    assert!(cache.pinned(key1) && !cache.singly_pinned(key1));

    // In OnEvict mode, replacing the pinned entry via before_device_evict is refused cleanly.
    let second = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 3);
    fill_pattern(&mut cache.engine_mut().inner, &second, 0x55);
    let StoreOutcome::Deferred(ticket2) = cache.store(&second, 20) else {
        panic!("expected deferred replacement");
    };
    let (decision, committed_key) = cache.before_device_evict_with_key(Some(ticket2));
    assert_eq!(decision, EvictDecision::DroppedUncached);
    assert_eq!(committed_key, None);
    assert_eq!(cache.payload(key1), Some(&10));
    assert_eq!(cache.metrics().stores_replaced, 0);
    assert_eq!(cache.metrics().stores_failed, 1);
    assert_eq!(cache.metrics().evict_drops_uncached, 1);
    assert_eq!(cache.metrics().stores_completed, 1);
    assert_eq!(cache.metrics().bytes_used, single_bytes);

    // Barrier recovery releases both failed-restore pins while leaving the caller pin intact.
    cache.engine_mut().fail_restore_barrier = false;
    cache.tick();
    assert_eq!(cache.engine().restore_barrier_calls, 3);
    assert!(cache.singly_pinned(key1), "caller pin must remain after retry");

    // Restoring key1 proves its bytes were never overwritten by the refused replacement.
    let verify_target = target(&mut device, &first, 4);
    assert!(matches!(
        cache.restore(key1, &verify_target),
        RestoreOutcome::Done { .. }
    ));
    assert_eq!(
        restored_bytes(&cache.engine().inner, &verify_target),
        expected_first
    );

    // Same-token replacement is still refused while the caller pin is held.
    let third = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 5);
    fill_pattern(&mut cache.engine_mut().inner, &third, 0x66);
    let StoreOutcome::Deferred(ticket3) = cache.store(&third, 30) else {
        panic!("expected deferred third store");
    };
    let (decision, committed_key) = cache.before_device_evict_with_key(Some(ticket3));
    assert_eq!(decision, EvictDecision::DroppedUncached);
    assert_eq!(committed_key, None);
    assert_eq!(cache.payload(key1), Some(&10));

    // Releasing the caller pin allows same-token replacement.
    cache.release_pin(key1);
    assert!(!cache.pinned(key1));
    let fourth = snapshot(&mut device, SnapshotKind::Turn, &key_tokens, 1, false, 6);
    fill_pattern(&mut cache.engine_mut().inner, &fourth, 0x77);
    let expected_fourth = stored_bytes(&cache.engine().inner, &fourth);
    let StoreOutcome::Deferred(ticket4) = cache.store(&fourth, 40) else {
        panic!("expected deferred fourth store");
    };
    let (decision, committed_key) = cache.before_device_evict_with_key(Some(ticket4));
    assert!(matches!(decision, EvictDecision::WaitedClean { .. }));
    let key4 = committed_key.expect("fourth commit key");
    assert_ne!(key4, key1);
    assert_eq!(cache.payload(key1), None);
    assert_eq!(cache.payload(key4), Some(&40));
    assert_eq!(cache.metrics().stores_replaced, 1);
    assert_eq!(cache.metrics().bytes_used, single_bytes);
    let verify_fourth = target(&mut device, &fourth, 7);
    assert!(matches!(
        cache.restore(key4, &verify_fourth),
        RestoreOutcome::Done { .. }
    ));
    assert_eq!(
        restored_bytes(&cache.engine().inner, &verify_fourth),
        expected_fourth
    );
}
