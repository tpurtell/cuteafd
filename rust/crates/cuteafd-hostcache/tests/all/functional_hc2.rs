//! Functional suite for packet HC-2: host snapshots, exact page sharing, the reuse radix and
//! eviction. Every public operation on its happy path, every documented error path, and
//! proptest properties over random store/lookup/evict/free sequences against a model.
use super::common;

use common::{apply, Model, Op};
use cuteafd_hostcache::pool::testing::CHUNK;
use cuteafd_hostcache::pool::{Class, Layout};
use cuteafd_hostcache::snapshot::testing::{
    id, meta, pages, resident_snapshots, snapshots, snapshots_ordered, snapshots_with_layout,
};
use cuteafd_hostcache::snapshot::{DevicePageId, EvictionOrder};
use cuteafd_hostcache::SnapshotKind;
use proptest::prelude::*;

#[test]
fn store_lookup_evict_happy_path() {
    let mut store = snapshots(1 << 30);
    let plan = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1, 2, 3], true),
            &pages(&[id(1), id(2)]),
        )
        .expect("plan");
    assert_eq!(plan.copies.len(), 2);
    assert!(plan.draft.is_some());
    let key = store.commit_store(plan, 10).expect("commit");
    assert_eq!(store.len(), 1);
    assert!(!store.is_empty());
    let hit = store.lookup(&[1, 2, 3, 4], 20).expect("hit");
    assert_eq!(hit.key, key);
    assert_eq!(hit.kind, SnapshotKind::Turn);
    assert_eq!((hit.common, hit.frontier), (3, 3));
    assert_eq!(store.get(key).expect("snapshot").last_access_ns, 20);
    let (evicted, freed) = store.evict_to(0);
    assert_eq!(evicted, vec![key]);
    assert!(freed > 0);
    assert!(store.is_empty());
    assert_eq!(store.bytes_used(), 0);
    assert_eq!(store.live_pages(), 0);
}

#[test]
fn plan_exhaustion_holds_nothing() {
    // Two chunks: the tail and scores classes take one each, leaving none for a page.
    let mut store = snapshots(2 * CHUNK as u64);
    let error = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
        .expect_err("page class exhausted");
    assert_eq!(error.class, Class::Page);
    assert_eq!(store.bytes_used(), 0);
    assert_eq!(store.live_pages(), 0);
    assert!(store.is_empty());
}

#[test]
fn exact_sharing_copies_shared_pages_once() {
    let mut store = snapshots(1 << 30);
    let first = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1, 2, 3], false),
            &pages(&[id(1), id(2), id(3)]),
        )
        .expect("plan");
    assert_eq!(first.copies.len(), 3);
    let first_key = store.commit_store(first, 0).expect("commit");
    let second = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1, 2, 4], false),
            &pages(&[id(1), id(2), id(4)]),
        )
        .expect("plan");
    assert_eq!(second.copies.len(), 1);
    assert_eq!(second.copies[0].2, id(4));
    let second_key = store.commit_store(second, 1).expect("commit");
    assert_eq!(store.live_pages(), 4);
    let shared = store.get(first_key).expect("first").pages[0][0];
    assert_eq!(store.page_ref_count(shared), 2);
    assert!(store.remove(first_key));
    // id(3) was private to the first snapshot; the two shared pages stay.
    assert_eq!(store.live_pages(), 3);
    assert!(store.remove(second_key));
    assert_eq!(store.live_pages(), 0);
    assert_eq!(store.bytes_used(), 0);
}

#[test]
fn freed_device_page_is_copied_again_while_the_old_host_page_persists() {
    let mut store = snapshots(1 << 30);
    let first = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let first_key = store.commit_store(first, 0).expect("commit");
    let old_page = store.get(first_key).expect("first").pages[0][0];
    store.device_page_freed(id(1));
    assert!(store.page_devices(old_page).is_empty());
    assert_eq!(store.page_ref_count(old_page), 1);
    let second = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1, 2], false),
            &pages(&[id(1), id(2)]),
        )
        .expect("plan");
    assert_eq!(second.copies.len(), 2);
    let second_key = store.commit_store(second, 1).expect("commit");
    let new_page = store.get(second_key).expect("second").pages[0][0];
    assert_ne!(old_page, new_page);
    assert_eq!(store.page_devices(new_page), [id(1)]);
    assert_eq!(store.live_pages(), 3);
}

#[test]
fn replace_on_same_tokens_releases_the_old_snapshot() {
    let mut store = snapshots(1 << 30);
    let first = store
        .plan_store(meta(SnapshotKind::Turn, &[5, 6], false), &pages(&[id(1)]))
        .expect("plan");
    let first_key = store.commit_store(first, 0).expect("commit");
    let second = store
        .plan_store(meta(SnapshotKind::Turn, &[5, 6], false), &pages(&[id(2)]))
        .expect("plan");
    let second_key = store.commit_store(second, 1).expect("commit");
    assert_eq!(store.len(), 1);
    assert!(store.get(first_key).is_none());
    assert!(store.get(second_key).is_some());
    assert_eq!(store.live_pages(), 1);
}

#[test]
fn pin_blocks_eviction_until_unpinned() {
    let mut store = snapshots(1 << 30);
    let a = store
        .plan_store(meta(SnapshotKind::Prompt, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let a_key = store.commit_store(a, 0).expect("commit");
    let b = store
        .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(2)]))
        .expect("plan");
    let b_key = store.commit_store(b, 1).expect("commit");
    store.pin(a_key);
    let (evicted, _) = store.evict_to(0);
    assert_eq!(evicted, vec![b_key]);
    assert!(store.get(a_key).is_some());
    let (evicted, _) = store.evict_to(0);
    assert!(evicted.is_empty());
    store.unpin(a_key);
    let (evicted, _) = store.evict_to(0);
    assert_eq!(evicted, vec![a_key]);
    assert!(store.is_empty());
}

#[test]
fn a_snapshot_pinned_twice_survives_one_unpin() {
    let mut store = snapshots(1 << 30);
    let plan = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let key = store.commit_store(plan, 0).expect("commit");
    store.pin(key);
    store.pin(key);
    let (evicted, _) = store.evict_to(0);
    assert!(evicted.is_empty());
    assert!(store.get(key).is_some());
    store.unpin(key);
    let (evicted, _) = store.evict_to(0);
    assert!(evicted.is_empty());
    assert!(store.get(key).is_some());
    store.unpin(key);
    let (evicted, _) = store.evict_to(0);
    assert_eq!(evicted, vec![key]);
    assert!(store.is_empty());
}

#[test]
fn eviction_order_is_prompts_before_turns_oldest_first() {
    let mut store = snapshots_ordered(1 << 30, EvictionOrder::Banks);
    let p1 = store
        .plan_store(meta(SnapshotKind::Prompt, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let p1 = store.commit_store(p1, 0).expect("commit");
    let p2 = store
        .plan_store(meta(SnapshotKind::Prompt, &[2], false), &pages(&[id(2)]))
        .expect("plan");
    let p2 = store.commit_store(p2, 1).expect("commit");
    let t1 = store
        .plan_store(meta(SnapshotKind::Turn, &[3], false), &pages(&[id(3)]))
        .expect("plan");
    let t1 = store.commit_store(t1, 2).expect("commit");
    assert!(store.lookup(&[2], 3).is_some());
    let (evicted, _) = store.evict_to(0);
    assert_eq!(evicted, vec![p1, p2, t1]);
}

fn lru_snapshots() -> cuteafd_hostcache::snapshot::Snapshots {
    let (pool, _memory) = cuteafd_hostcache::pool::testing::pool(1 << 30);
    cuteafd_hostcache::snapshot::Snapshots::with_rule(pool, cuteafd_core::prefix::ReuseRule::V41,
        cuteafd_hostcache::snapshot::EvictionOrder::LeastRecent)
}

#[test]
fn eviction_order_is_least_recently_used_first_across_banks() {
    let mut store = lru_snapshots();
    let p1 = store
        .plan_store(meta(SnapshotKind::Prompt, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let p1 = store.commit_store(p1, 0).expect("commit");
    let p2 = store
        .plan_store(meta(SnapshotKind::Prompt, &[2], false), &pages(&[id(2)]))
        .expect("plan");
    let p2 = store.commit_store(p2, 1).expect("commit");
    let t1 = store
        .plan_store(meta(SnapshotKind::Turn, &[3], false), &pages(&[id(3)]))
        .expect("plan");
    let t1 = store.commit_store(t1, 2).expect("commit");
    assert!(store.lookup(&[2], 3).is_some());
    let (evicted, _) = store.evict_to(0);
    assert_eq!(evicted, vec![p1, t1, p2]);
}

#[test]
fn a_fresh_prompt_snapshot_outlives_a_stale_turn_snapshot() {
    // Two conversations, each a prompt snapshot plus a turn snapshot that shares its pages; A
    // is older than B. Evict down to exactly B's footprint.
    let mut store = lru_snapshots();
    let mut now = 0;
    let mut commit = |kind, tokens: &[u32], ids: &[u32]| {
        let ids: Vec<DevicePageId> = ids.iter().map(|&page| id(page)).collect();
        let plan = store
            .plan_store(meta(kind, tokens, false), &pages(&ids))
            .expect("plan");
        now += 1;
        store.commit_store(plan, now).expect("commit")
    };
    let a_prompt = commit(SnapshotKind::Prompt, &[1, 2, 3, 4], &[1, 2]);
    let a_turn = commit(SnapshotKind::Turn, &[1, 2, 3, 4, 5, 6], &[1, 2, 3]);
    let b_prompt = commit(SnapshotKind::Prompt, &[11, 12, 13, 14], &[11, 12]);
    commit(SnapshotKind::Turn, &[11, 12, 13, 14, 15, 16], &[11, 12, 13]);
    let layout = cuteafd_hostcache::pool::testing::layout();
    let b_bytes = 2 * (layout.tail + layout.scores) as u64 + 3 * layout.page as u64;

    // A's leaf turn leaves before its ancestor prompt. With that descendant gone, A's
    // prompt becomes a leaf and its older use beats B's leaf turn. B's reusable base survives.
    let (evicted, _) = store.evict_to(b_bytes);
    assert_eq!(evicted, vec![a_turn, a_prompt]);
    assert_eq!(store.bytes_used(), b_bytes);

    // An exact repeat of B's prompt still restores from RAM instead of prefilling.
    let hit = store
        .lookup(&[11, 12, 13, 14], 5)
        .expect("fresh prompt snapshot resident");
    assert_eq!(hit.key, b_prompt);
    assert_eq!(hit.kind, SnapshotKind::Prompt);
    assert_eq!((hit.common, hit.frontier), (4, 4));
    assert!(store.lookup(&[1, 2, 3, 4], 6).is_none());
}

#[test]
fn remove_reports_whether_the_key_was_present() {
    let mut store = snapshots(1 << 30);
    let plan = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let key = store.commit_store(plan, 0).expect("commit");
    assert!(store.remove(key));
    assert!(!store.remove(key));
    assert!(store.lookup(&[1], 1).is_none());
}

#[test]
fn abort_store_releases_every_part() {
    let mut store = snapshots(1 << 30);
    let plan = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1, 2], true),
            &pages(&[id(1), id(2)]),
        )
        .expect("plan");
    store.abort_store(plan);
    assert_eq!(store.bytes_used(), 0);
    assert_eq!(store.live_pages(), 0);
    assert!(store.is_empty());
}

#[test]
fn abort_of_a_plan_that_shared_a_committed_page_restores_the_count() {
    let mut store = snapshots(1 << 30);
    let first = store
        .plan_store(
            meta(SnapshotKind::Turn, &[1], false),
            &pages(&[id(1), id(2)]),
        )
        .expect("plan");
    let first_key = store.commit_store(first, 0).expect("commit");
    let shared = store.get(first_key).expect("first").pages[0][0];
    assert_eq!(store.page_ref_count(shared), 1);
    let second = store
        .plan_store(
            meta(SnapshotKind::Turn, &[2], false),
            &pages(&[id(1), id(3)]),
        )
        .expect("plan");
    assert_eq!(store.page_ref_count(shared), 2);
    store.abort_store(second);
    assert_eq!(store.page_ref_count(shared), 1);
    assert_eq!(store.live_pages(), 2);
}

#[test]
fn plan_exhaustion_restores_shared_page_counts() {
    // Three chunks: tail, scores and exactly sixteen pages fill them.
    let mut store = snapshots(3 * CHUNK as u64);
    let ids: Vec<DevicePageId> = (0..16).map(id).collect();
    let first = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&ids))
        .expect("plan");
    let first_key = store.commit_store(first, 0).expect("commit");
    let before = store.page_ref_counts();
    // The second plan shares all sixteen pages and then needs a seventeenth, which the pool
    // cannot supply; the shared counts must return to their prior values.
    let mut more = ids.clone();
    more.push(id(99));
    let error = store
        .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&more))
        .expect_err("page class exhausted");
    assert_eq!(error.class, Class::Page);
    assert_eq!(store.page_ref_counts(), before);
    assert_eq!(store.live_pages(), 16);
    assert!(store.get(first_key).is_some());
}

#[test]
fn two_plans_of_a_live_page_before_commit_do_not_share() {
    let mut store = snapshots(1 << 30);
    let first = store
        .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
        .expect("plan");
    let second = store
        .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(1)]))
        .expect("plan");
    // The identity is not mapped until commit, so both plans copy it.
    assert_eq!(first.copies.len(), 1);
    assert_eq!(second.copies.len(), 1);
    assert_eq!(store.live_pages(), 2);
    // The first copy fails; its page is released.
    store.abort_store(first);
    assert_eq!(store.live_pages(), 1);
    // The second commits with the correct bytes and references.
    let second_key = store.commit_store(second, 1).expect("commit");
    assert_eq!(store.live_pages(), 1);
    assert_eq!(store.page_ref_total(), 1);
    let page = store.get(second_key).expect("second").pages[0][0];
    assert_eq!(store.page_devices(page), [id(1)]);
    assert_eq!(store.page_ref_count(page), 1);
}

#[test]
fn zero_scores_layout_stores_without_a_scores_slab() {
    let layout = Layout::engine(0);
    let mut store = snapshots_with_layout(8 * layout.tail as u64, layout);
    let plan = store
        .plan_store(meta(SnapshotKind::Turn, &[1, 2], false), &pages(&[id(1)]))
        .expect("plan");
    assert!(plan.scores.is_none());
    let key = store.commit_store(plan, 0).expect("commit");
    assert!(store.get(key).expect("snapshot").scores.is_none());
    assert_eq!(store.bytes_used(), (layout.tail + layout.page) as u64);
}

fn device_id() -> impl Strategy<Value = DevicePageId> {
    (0u8..4, 0u32..8, 0u32..3).prop_map(|(compressor, page, generation)| DevicePageId {
        compressor,
        page,
        generation,
    })
}

fn token_sequence() -> impl Strategy<Value = Vec<u32>> {
    prop::collection::vec(0u32..4, 1..8)
}

fn operation() -> impl Strategy<Value = Op> {
    prop_oneof![
        (
            any::<bool>(),
            token_sequence(),
            any::<bool>(),
            prop::collection::vec(device_id(), 0..6),
        )
            .prop_map(|(turn, tokens, has_draft, pages)| Op::Store {
                kind: if turn {
                    SnapshotKind::Turn
                } else {
                    SnapshotKind::Prompt
                },
                tokens,
                has_draft,
                pages,
            }),
        token_sequence().prop_map(|tokens| Op::Lookup { tokens }),
        (0u64..3).prop_map(|quota| Op::Evict {
            quota: quota * 1_000_000
        }),
        device_id().prop_map(|id| Op::Free { id }),
        (device_id(), 0usize..8, 0usize..6).prop_map(|(id, snapshot, page)| Op::Register { id, snapshot, page }),
        (0u64..20).prop_map(|key| Op::Pin { key }),
        (0u64..20).prop_map(|key| Op::Unpin { key }),
        (0u64..20).prop_map(|key| Op::Remove { key }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn random_sequences_match_the_model(ops in prop::collection::vec(operation(), 1..40), banks: bool) {
        // Each case runs in one eviction order, the model in the same.
        let order = if banks { EvictionOrder::Banks } else { EvictionOrder::LeastRecent };
        let mut store = snapshots_ordered(1 << 24, order);
        let mut model = Model::with_order(order);
        for (step, op) in ops.iter().enumerate() {
            apply(&mut store, &mut model, op, step as u64, &mut None);
        }
    }
}

/// Planted fault: a failed store gives back one reference too many of a page that two device pages share.
/// The model finds it at once; unnoticed, the next eviction frees the page under a resident snapshot.
#[test]
fn a_shared_page_freed_too_early_is_found() {
    for planted in [false, true] {
        let mut store = snapshots(1 << 30);
        let mut model = Model::new();
        let store_op = |tokens: &[u32], device| Op::Store { kind: SnapshotKind::Turn, tokens: tokens.to_vec(),
            has_draft: false, pages: vec![id(device)] };
        let first = apply(&mut store, &mut model, &store_op(&[1], 1), 0, &mut None).expect("key");
        for device in [2, 3] {
            apply(&mut store, &mut model, &Op::Register { id: id(device), snapshot: 0, page: 0 }, 0, &mut None);
        }
        let second = apply(&mut store, &mut model, &store_op(&[2], 2), 0, &mut None).expect("key");
        let page = store.get(first).expect("first").pages[0][0];
        assert_eq!((store.get(second).expect("second").pages[0][0], store.page_ref_count(page)), (page, 2));

        // The store of the other device page fails.
        let mut plan = store.plan_store(meta(SnapshotKind::Turn, &[3], false), &pages(&[id(3)])).expect("plan");
        let key = model.plan(&meta(SnapshotKind::Turn, &[3], false), &pages(&[id(3)]));
        if planted { plan.pages[0].push(page); }
        store.abort_store(plan);
        model.abort(key);
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.check(&store))).is_err();
        assert_eq!(found, planted);

        assert!(store.remove(second));
        assert_eq!(store.page_ref_count(page), u32::from(!planted), "{first} still has the page");
    }
}
