//! Exhaustive unit tests for `SlabMap`, `LaunchGate`, `RefPagePool` elastic hooks,
//! `PrefixCache::make_room_for` across all 8 allocation sites, 5-tier eviction priority,
//! `settled()`, quarantine capacity deduction, and `ELASTIC_VMM=off` zero-regression LIFO order.

use super::*;
use crate::prefix::{
    After, BoxError, FamilyLayout, MarkSlot, MarkStore, Need, PageOwners, PrefixCache,
    PrefixConfig, PrefixError, PrefixFamily, RefPagePool, ReuseRule, SlabReclaimer, SnapshotKind,
    TailCopy,
};
use crate::reserve::{Demand, KvReserve, Ledger, ReserveConfig, Room};
use cuteafd_hostcache::config::Config as HostConfig;
use cuteafd_hostcache::copy::{CopyEngine, CopyModel, DeviceRange, Event, Stream, StubCopyEngine};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn border_pages_399_point_6_per_slab_in_both_return_orders_and_deduplicated_room() {
    // Hy4-flash geometry: 16 MiB slab, 41,984 B per page -> 399.6097... pages/slab!
    // Group 0: [0, 16 MiB) -> pages 0..400 (page 399 straddles 0|1)
    // Group 1: [16 MiB, 32 MiB) -> pages 399..800 (page 399 straddles 0|1, page 799 straddles 1|2)
    // Group 2: [32 MiB, 48 MiB) -> pages 799..1199 (50,331,648 / 41,984 = 1198.829 -> ceil = 1199;
    //          page 799 straddles 1|2, page 1198 straddles 2|3)
    // Group 3: [48 MiB, 64 MiB) -> pages 1198..1598
    let slab_bytes = MIN_SLAB_BYTES; // 16 MiB = 16,777,216 B
    let page_bytes = 41_984usize;
    let total_pages = (4 * slab_bytes) / page_bytes; // 1598 pages
    assert_eq!(total_pages, 1598);

    // Test BOTH return orders: (g=1 -> g=2) AND (g=2 -> g=1)!
    for return_order in [[1usize, 2usize], [2usize, 1usize]] {
        let mut pool = RefPagePool::with_reserved(total_pages, 64, 1);
        let mut map = SlabMap::new(
            &[page_bytes, page_bytes],
            &[4 * slab_bytes, 4 * slab_bytes],
            slab_bytes,
            total_pages,
            1,
        )
        .unwrap();

        assert_eq!(map.pages_in_group(0), 0..400);
        assert_eq!(map.pages_in_group(1), 399..800);
        assert_eq!(map.pages_in_group(2), 799..1199);
        // Border page 799 sits in BOTH group 1 and group 2!
        assert!(map.pages_in_group(1).contains(&799));
        assert!(map.pages_in_group(2).contains(&799));

        // Lend group 1 to slot 10 and group 2 to slot 20.
        let g1_slabs = [(0, 1), (1, 1)];
        let g2_slabs = [(0, 2), (1, 2)];
        let w1 = map.commit_lend(10, &g1_slabs, &mut pool).unwrap();
        assert_eq!(w1.len(), 401); // 399..800 inclusive of both border pages 399 and 799
        assert_eq!(map.withheld_groups_for_page(799), 1);
        assert!(pool.is_withheld(799));

        let w2 = map.commit_lend(20, &g2_slabs, &mut pool).unwrap();
        // Page 799 is ALREADY withheld, so only 800..1199 (399 pages) are newly withheld!
        assert_eq!(w2.len(), 399);
        assert!(!w2.contains(&799));
        assert_eq!(map.withheld_groups_for_page(799), 2);

        // Deduplicated lent_reclaimable_halves MUST count page 799 ONCE: 399..1199 = 800 pages!
        assert_eq!(map.lent_reclaimable_halves(), [800, 0]);
        assert_eq!(pool.withheld_halves(), [800, 0]);
        assert_eq!(pool.free() + 800, pool.capacity());

        // First return (either g=1 or g=2): border page 799 MUST STAY WITHHELD!
        let first = return_order[0];
        let (first_slot, first_slabs) = if first == 1 {
            (10, g1_slabs)
        } else {
            (20, g2_slabs)
        };
        let r1 = map.commit_reclaim(first_slot, &first_slabs, &mut pool).unwrap();
        assert!(
            !r1.contains(&799),
            "return_order={return_order:?}: border page 799 must stay withheld while neighbor still lent"
        );
        assert_eq!(map.withheld_groups_for_page(799), 1);
        assert!(pool.is_withheld(799));
        let expected_after_first = if first == 1 { 400 } else { 399 };
        assert_eq!(r1.len(), expected_after_first);
        assert_eq!(
            map.lent_reclaimable_halves(),
            [800 - expected_after_first, 0]
        );

        // Second return: border page 799 count drops 1 -> 0 and is NOW republished!
        let second = return_order[1];
        let (second_slot, second_slabs) = if second == 1 {
            (10, g1_slabs)
        } else {
            (20, g2_slabs)
        };
        let r2 = map
            .commit_reclaim(second_slot, &second_slabs, &mut pool)
            .unwrap();
        assert!(
            r2.contains(&799),
            "return_order={return_order:?}: border page 799 must be republished once both covering groups return"
        );
        assert_eq!(map.withheld_groups_for_page(799), 0);
        assert!(!pool.is_withheld(799));
        assert_eq!(map.lent_reclaimable_halves(), [0, 0]);
        assert_eq!(pool.withheld_halves(), [0, 0]);
        assert_eq!(pool.free(), pool.capacity());
    }
}

#[test]
fn slab_0_permanently_refused_and_mixed_page_bytes_rejected() {
    let slab_bytes = MIN_SLAB_BYTES;
    // Mixed page_bytes (e.g. GLM5 656 B RoPE vs 528 B NoPE) must fail closed at creation!
    let err = SlabMap::new(
        &[656, 528],
        &[4 * slab_bytes, 4 * slab_bytes],
        slab_bytes,
        1024,
        1,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        SlabMapError::MixedPageBytes {
            plane: 1,
            expected: 656,
            actual: 528
        }
    ));

    // < 16 MiB slab size must fail closed!
    assert!(matches!(
        SlabMap::new(&[4096], &[8 << 20], 2 << 20, 1024, 1).unwrap_err(),
        SlabMapError::InvalidSlabBytes(_)
    ));

    let mut pool = RefPagePool::with_reserved(2048, 64, 1);
    let mut map = SlabMap::new(
        &[32_768, 32_768],
        &[4 * slab_bytes, 4 * slab_bytes],
        slab_bytes,
        2048,
        1,
    )
    .unwrap();
    assert_eq!(map.owner(0, 0), Some(SlabOwner::PinnedNonLendable));
    assert_eq!(map.owner(1, 0), Some(SlabOwner::PinnedNonLendable));

    // Attempting to lend slab 0 MUST fail closed!
    let err = map.commit_lend(1, &[(0, 0)], &mut pool).unwrap_err();
    assert_eq!(err, SlabMapError::SlabZeroPinned { plane: 0 });
    // Attempting to select slabs when only slab 0 exists must never return slab 0!
    let selected = map.select_slabs_to_lend(6, &pool, 0).unwrap();
    assert!(selected.iter().all(|&(_, slab)| slab != 0));
    assert!(map.select_slabs_to_lend(7, &pool, 0).is_none());
}

#[test]
fn two_helpers_sharing_single_drained_slab_group_keep_pages_and_borders_withheld_until_both_return() {
    let slab_bytes = MIN_SLAB_BYTES;
    let page_bytes = 41_984usize; // 399.6 pages/slab -> border pages exist!
    let total_pages = (4 * slab_bytes) / page_bytes;
    let planes = 4; // 4 planes => 4 physical 16 MiB slabs per slab group!

    let mut pool = RefPagePool::with_reserved(total_pages, 64, 1);
    let mut map = SlabMap::new(
        &vec![page_bytes; planes],
        &vec![4 * slab_bytes; planes],
        slab_bytes,
        total_pages,
        1,
    )
    .unwrap();

    // Helper A borrows 2 slabs from group 2 (planes 0, 1). Group 2 covers 799..1199 = 400 pages
    // (border pages 799 and 1198 straddle groups 1|2 and 2|3 respectively).
    let a_slabs = [(0, 2), (1, 2)];
    let g2_count = map.pages_in_group(2).len();
    assert_eq!(g2_count, 400);
    let w_a = map.commit_lend(1, &a_slabs, &mut pool).unwrap();
    assert_eq!(w_a.len(), g2_count);
    assert_eq!(map.lent_slabs_in_group(2), 2);
    assert_eq!(map.withheld_groups_for_page(799), 1);
    assert_eq!(map.withheld_groups_for_page(1198), 1);

    // Helper B requests 2 slabs: select_slabs_to_lend MUST prefer already-drained group 2!
    let b_slabs = map.select_slabs_to_lend(2, &pool, 0).unwrap();
    assert_eq!(b_slabs, vec![(2, 2), (3, 2)]);
    let w_b = map.commit_lend(2, &b_slabs, &mut pool).unwrap();
    // Zero additional pages withheld because group 2 was already drained!
    assert!(w_b.is_empty());
    assert_eq!(map.lent_slabs_in_group(2), 4);
    assert_eq!(map.withheld_groups_for_page(799), 1);
    assert_eq!(map.lent_reclaimable_halves(), [g2_count, 0]);

    // Helper A returns its 2 slabs: group 2 still has lent_slabs_in_group == 2 (Helper B),
    // so ZERO pages (including borders 799 and 1198) may be republished!
    let r_a = map.commit_reclaim(1, &a_slabs, &mut pool).unwrap();
    assert!(r_a.is_empty());
    assert_eq!(map.lent_slabs_in_group(2), 2);
    assert!(pool.is_withheld(799));
    assert!(pool.is_withheld(1198));
    assert_eq!(map.lent_reclaimable_halves(), [g2_count, 0]);

    // Helper B returns its 2 slabs: group 2 drops to 0 -> ALL 400 pages republished!
    let r_b = map.commit_reclaim(2, &b_slabs, &mut pool).unwrap();
    assert_eq!(r_b.len(), g2_count);
    assert_eq!(map.lent_slabs_in_group(2), 0);
    assert!(!pool.is_withheld(799));
    assert!(!pool.is_withheld(1198));
    assert_eq!(map.lent_reclaimable_halves(), [0, 0]);
    assert_eq!(pool.free(), pool.capacity());

    // Now test Helper A faulting & quarantining its 2 slabs in shared group 2 while Helper B
    // later returns cleanly: pages of group 2 MUST stay permanently quarantined and deducted
    // from pool.capacity()!
    let cap_before = pool.capacity();
    map.commit_lend(1, &a_slabs, &mut pool).unwrap();
    map.commit_lend(2, &b_slabs, &mut pool).unwrap();
    let q = map.quarantine_slabs(&a_slabs, &mut pool).unwrap();
    assert_eq!(q.len(), g2_count);
    assert_eq!(pool.capacity(), cap_before - g2_count);
    assert_eq!(map.lent_reclaimable_halves(), [0, 0]);
    assert_eq!(map.quarantined_pages_halves(), [g2_count, 0]);

    // Helper B returning its 2 healthy slabs in the same group must NOT republish quarantined pages!
    let r_b2 = map.commit_reclaim(2, &b_slabs, &mut pool).unwrap();
    assert!(r_b2.is_empty());
    assert_eq!(pool.capacity(), cap_before - g2_count);
    assert!(pool.is_quarantined(799));
    assert!(pool.is_quarantined(1198));
}

#[derive(Clone)]
struct SharedStub(Rc<RefCell<StubCopyEngine>>);

impl PinnedMemory for SharedStub {
    fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> {
        self.0.borrow_mut().allocate_chunk(bytes)
    }
    fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> {
        self.0.borrow_mut().release_chunk(chunk)
    }
}

impl CopyEngine for SharedStub {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> {
        self.0.borrow_mut().d2h(stream, src, dst)
    }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> {
        self.0.borrow_mut().h2d(stream, src, dst)
    }
    fn d2h_many(
        &mut self,
        stream: Stream,
        copies: &[(DeviceRange, HostRange)],
    ) -> anyhow::Result<()> {
        self.0.borrow_mut().d2h_many(stream, copies)
    }
    fn h2d_many(
        &mut self,
        stream: Stream,
        copies: &[(HostRange, DeviceRange)],
    ) -> anyhow::Result<()> {
        self.0.borrow_mut().h2d_many(stream, copies)
    }
    fn record(&mut self, stream: Stream) -> anyhow::Result<Event> {
        self.0.borrow_mut().record(stream)
    }
    fn completed(&mut self, event: Event) -> anyhow::Result<bool> {
        self.0.borrow_mut().completed(event)
    }
    fn wait(&mut self, event: Event, budget_ns: u64) -> anyhow::Result<bool> {
        self.0.borrow_mut().wait(event, budget_ns)
    }
    fn release_barrier(&mut self, stream: Stream) -> anyhow::Result<()> {
        self.0.borrow_mut().release_barrier(stream)
    }
    fn now_ns(&self) -> u64 {
        self.0.borrow().now_ns()
    }
}

struct SimpleFamily {
    pages: usize,
    page_rows: usize,
    mark_store: MarkStore,
    mark_bytes: usize,
}

#[derive(Clone)]
struct SimplePlacement {
    pages: Vec<u32>,
    committed: usize,
}

impl PrefixFamily for SimpleFamily {
    type Placement = SimplePlacement;

    fn layout(&self) -> FamilyLayout {
        FamilyLayout {
            open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: self.page_rows,
            pages: self.pages,
            page_bytes: 64,
            mark_bytes: self.mark_bytes,
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: self.mark_store,
            page_owners: PageOwners::Uniform,
            draft_page_bytes: 0,
        }
    }

    fn kv_tier_spec(&self) -> crate::prefix::FamilyKvTierSpec {
        crate::prefix::FamilyKvTierSpec::test_only(
            "test_simple_elastic",
            self.page_rows,
            self.mark_bytes > 0,
            false,
            false,
        )
    }

    fn pages<'p>(&self, placement: &'p Self::Placement) -> &'p [u32] {
        &placement.pages
    }

    fn extend_pages(&self, placement: &mut Self::Placement, pages: &[u32]) -> Result<(), BoxError> {
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &Self::Placement) -> usize {
        placement.committed
    }

    fn capture(&self, _: MarkSlot, _: &Self::Placement, _: usize) -> Result<(), BoxError> {
        Ok(())
    }

    fn capture_pages(&self, _: &[u32], _: &Self::Placement, _: usize) -> Result<(), BoxError> {
        Ok(())
    }

    fn restore(&self, _: Option<MarkSlot>, _: &mut Self::Placement, _: usize) -> Result<(), BoxError> {
        Ok(())
    }

    fn restore_pages(
        &self,
        _: &[u32],
        _: &mut Self::Placement,
        _: usize,
    ) -> Result<(), BoxError> {
        Ok(())
    }

    fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> {
        Ok(())
    }

    fn drain(&self) -> Result<(), BoxError> {
        Ok(())
    }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        vec![DeviceRange {
            addr: u64::from(page) * 64,
            bytes: 64,
        }]
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        vec![DeviceRange {
            addr: 100_000 + u64::from(slot.0) * 64,
            bytes: self.mark_bytes.max(1),
        }]
    }

    fn mark_page_segments(&self, pages: &[u32]) -> Result<Vec<DeviceRange>, BoxError> {
        Ok(pages
            .iter()
            .map(|&p| DeviceRange {
                addr: u64::from(p) * 64,
                bytes: 64,
            })
            .collect())
    }

    fn host_tail(&self) -> Vec<DeviceRange> {
        if self.mark_bytes == 0 {
            vec![DeviceRange {
                addr: 120_000,
                bytes: 1,
            }]
        } else {
            Vec::new()
        }
    }
}

struct MockReclaimer {
    idle_lent: Vec<u32>,
    active_lent: Vec<u32>,
    quarantined: Vec<u32>,
    in_flight: bool,
    events: Vec<&'static str>,
}

impl MockReclaimer {
    fn new() -> Self {
        Self {
            idle_lent: Vec::new(),
            active_lent: Vec::new(),
            quarantined: Vec::new(),
            in_flight: false,
            events: Vec::new(),
        }
    }
}

impl SlabReclaimer for MockReclaimer {
    fn reclaim_for(&mut self, pool: &mut RefPagePool, need: Need) -> Result<usize, PrefixError> {
        let mut n = self.reclaim_idle_for(pool, need)?;
        if !pool.fits(need) {
            n += self.reclaim_active_for(pool, need)?;
        }
        Ok(n)
    }

    fn reclaim_idle_for(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        if self.idle_lent.is_empty() || pool.fits(need) {
            return Ok(0);
        }
        self.events.push("reclaim_idle");
        let pages = std::mem::take(&mut self.idle_lent);
        let n = pages.len();
        pool.republish_pages(&pages);
        Ok(n)
    }

    fn reclaim_active_for(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        if self.active_lent.is_empty() || pool.fits(need) {
            return Ok(0);
        }
        self.events.push("reclaim_active");
        let pages = std::mem::take(&mut self.active_lent);
        let n = pages.len();
        pool.republish_pages(&pages);
        Ok(n)
    }

    fn lent_reclaimable_halves(&self) -> [usize; 2] {
        [self.idle_lent.len() + self.active_lent.len(), 0]
    }

    fn quarantined_pages_halves(&self) -> [usize; 2] {
        [self.quarantined.len(), 0]
    }

    fn transition_in_flight(&self) -> bool {
        self.in_flight
    }
}

#[test]
fn prefix_cache_make_room_for_reclaims_across_all_8_allocation_sites() {
    // Exercise EVERY single one of the 8 allocation sites in PrefixCache:
    // 1. admit_cold
    // 2. restore_hit
    // 3. prepare_capture
    // 4. grow
    // 5. extend
    // 6. fork_step
    // 7. restore_mark (pool-page marks)
    // 8. promote (from host tier)
    let page_rows = 4;
    let total_pages = 10;

    let setup_with_host = |mark_store: MarkStore, mark_bytes: usize| {
        let family = SimpleFamily {
            pages: total_pages,
            page_rows,
            mark_store,
            mark_bytes,
        };
        let stub = Rc::new(RefCell::new(StubCopyEngine::new(CopyModel::default(), 200_000, 1 << 20)));
        let host_cfg = HostConfig {
            bytes: 64 * 1024,
            chunk_bytes: 4096,
            min_tokens: 1,
            ..HostConfig::default()
        };
        let mut cache = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 8,
                mark_slots: 4,
                keep_logits: false,
                min_tokens: 1,
            },
            Some((host_cfg, SharedStub(Rc::clone(&stub)))),
        )
        .unwrap();
        let reclaimer = Rc::new(RefCell::new(MockReclaimer::new()));
        cache.set_reclaimer(Some(Box::new(Rc::clone(&reclaimer))));
        (family, stub, cache, reclaimer)
    };

    let lend_all_free =
        |cache: &mut PrefixCache<SharedStub>, reclaimer: &Rc<RefCell<MockReclaimer>>| {
            cache.with_pool_and_reclaimer(|pool, _| {
                let mut free_pages = Vec::new();
                for p in (pool.reserved() as u32)..(pool.total_pages() as u32) {
                    if pool.refs(p) == 0 && !pool.is_withheld_or_quarantined(p) {
                        free_pages.push(p);
                    }
                }
                if !free_pages.is_empty() {
                    pool.withhold_pages(&free_pages);
                    reclaimer.borrow_mut().idle_lent.extend(free_pages);
                }
            });
            assert_eq!(cache.pool().free(), 0);
        };

    // Site 1: admit_cold
    {
        let (family, _stub, mut cache, reclaimer) = setup_with_host(MarkStore::Arena, 0);
        lend_all_free(&mut cache, &reclaimer);
        let admitted = cache
            .admit_cold(&family, 8, 8, |pages| SimplePlacement {
                pages,
                committed: 8,
            })
            .unwrap();
        assert_eq!(admitted.placement.pages.len(), 2);
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));
    }

    // Site 2 (restore_hit), Site 3 (prepare_capture), Site 4 (grow), Site 5 (extend), Site 6 (fork_step)
    {
        let (family, _stub, mut cache, reclaimer) = setup_with_host(MarkStore::Arena, 0);
        let mut placement = cache
            .admit_cold(&family, 4, 4, |pages| SimplePlacement {
                pages,
                committed: 4,
            })
            .unwrap()
            .placement;

        // Site 3: prepare_capture with partial tail (tokens=5 -> 2 pages, fork copies partial page!)
        placement.committed = 5;
        cache.grow(&family, &mut placement.pages, 5).unwrap();
        lend_all_free(&mut cache, &reclaimer);
        assert!(cache
            .capture(
                &family,
                SnapshotKind::Prompt,
                &[1, 2, 3, 4, 5],
                &placement,
                After::default()
            )
            .unwrap());
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));

        // Site 2: restore_hit (needs fresh pages for tail copy + growth to capacity 12!)
        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        let hit = cache
            .admit(&family, &[1, 2, 3, 4, 5, 6], 12, false, |pages| {
                SimplePlacement {
                    pages,
                    committed: 5,
                }
            })
            .unwrap();
        assert!(hit.source.is_some());
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));
        cache.release(&family, &hit.placement.pages).unwrap();

        // Site 4: grow
        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        cache.grow(&family, &mut placement.pages, 12).unwrap();
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));

        // Site 5: extend
        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        assert!(cache.extend(&family, &mut placement, 16).unwrap());
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));

        // Site 6: fork_step
        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        let forked = cache
            .fork_step(&family, &placement.pages, 13, 20)
            .unwrap();
        assert_eq!(forked.len(), 5);
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));
        cache.release(&family, &forked).unwrap();
        cache.release(&family, &placement.pages).unwrap();
    }

    // Site 7: restore_mark (MarkStore::Pool with host-resident mark!)
    {
        let (family, stub, mut cache, reclaimer) = setup_with_host(
            MarkStore::Pool {
                pages: 1,
                reserved: 1,
            },
            64,
        );
        let p = cache
            .admit_cold(&family, 4, 4, |pages| SimplePlacement {
                pages,
                committed: 4,
            })
            .unwrap()
            .placement;
        assert!(cache
            .capture(
                &family,
                SnapshotKind::Prompt,
                &[10, 20, 30, 40],
                &p,
                After::default()
            )
            .unwrap());
        cache.release(&family, &p.pages).unwrap();
        // Complete host write so the entry's mark lives ONLY on host (host_mark: Some).
        stub.borrow_mut().advance(10_000_000);
        cache.tick();
        assert_eq!(cache.stats().marks_on_host, 1);

        // Withhold ALL remaining free pages EXCEPT 1 page needed for fork? Wait: withhold ALL
        // free pages so restore_mark MUST reclaim a pool page for the temporary mark!
        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        let admitted = cache
            .admit(&family, &[10, 20, 30, 40, 50], 8, false, |pages| {
                SimplePlacement {
                    pages,
                    committed: 4,
                }
            })
            .unwrap();
        assert!(admitted.source.is_some());
        assert!(admitted.source.unwrap().host);
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));
        cache.release(&family, &admitted.placement.pages).unwrap();
    }

    // Site 8: promote (device cache cleared, host tier holds snapshot, all device pages lent!)
    {
        let (family, stub, mut cache, reclaimer) = setup_with_host(MarkStore::Arena, 0);
        let p = cache
            .admit_cold(&family, 8, 8, |pages| SimplePlacement {
                pages,
                committed: 8,
            })
            .unwrap()
            .placement;
        assert!(cache
            .capture(
                &family,
                SnapshotKind::Prompt,
                &[7, 8, 9, 10, 11, 12, 13, 14],
                &p,
                After::default()
            )
            .unwrap());
        cache.release(&family, &p.pages).unwrap();
        stub.borrow_mut().advance(10_000_000);
        cache.tick();
        // Clear device entries so snapshot lives ONLY on host tier.
        cache.clear(&family).unwrap();
        assert_eq!(cache.stats().entries_prompt, 0);

        reclaimer.borrow_mut().events.clear();
        lend_all_free(&mut cache, &reclaimer);
        let promoted = cache
            .admit(
                &family,
                &[7, 8, 9, 10, 11, 12, 13, 14, 15],
                12,
                false,
                |pages| SimplePlacement {
                    pages,
                    committed: 8,
                },
            )
            .unwrap();
        assert!(promoted.source.is_some());
        assert!(promoted.source.unwrap().host);
        assert_eq!(cache.stats().host_promotions, 1);
        assert!(reclaimer.borrow().events.contains(&"reclaim_idle"));
    }
}

#[test]
fn make_room_for_enforces_five_tier_priority_order_and_settled_quarantine_invariants() {
    let family = SimpleFamily {
        pages: 10,
        page_rows: 4,
        mark_store: MarkStore::Arena,
        mark_bytes: 0,
    };
    let stub = Rc::new(RefCell::new(StubCopyEngine::new(CopyModel::default(), 200_000, 1 << 20)));
    let host_cfg = HostConfig {
        bytes: 64 * 1024,
        chunk_bytes: 4096,
        min_tokens: 1,
        ..HostConfig::default()
    };
    let mut cache = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            mark_slots: 4,
            keep_logits: false,
            min_tokens: 1,
        },
        Some((host_cfg, SharedStub(Rc::clone(&stub)))),
    )
    .unwrap();
    let reclaimer = Rc::new(RefCell::new(MockReclaimer::new()));
    cache.set_reclaimer(Some(Box::new(Rc::clone(&reclaimer))));

    // Entry A: host-mirrored (2 pages)
    let p_a = cache
        .admit_cold(&family, 8, 8, |pages| SimplePlacement { pages, committed: 8 })
        .unwrap()
        .placement;
    cache
        .capture(&family, SnapshotKind::Prompt, &[1, 2, 3, 4, 5, 6, 7, 8], &p_a, After::default())
        .unwrap();
    cache.release(&family, &p_a.pages).unwrap();
    stub.borrow_mut().advance(10_000_000);
    cache.tick();

    // Entry B: device-only (store NOT ticked yet, 2 pages)
    let p_b = cache
        .admit_cold(&family, 8, 8, |pages| SimplePlacement { pages, committed: 8 })
        .unwrap()
        .placement;
    cache
        .capture(&family, SnapshotKind::Prompt, &[9, 10, 11, 12, 13, 14, 15, 16], &p_b, After::default())
        .unwrap();
    cache.release(&family, &p_b.pages).unwrap();

    // Remaining 6 free pages: 1 free local, 2 lent to idle sidecar, 2 lent to active sidecar, 1 quarantined!
    cache.with_pool_and_reclaimer(|pool, _| {
        let mut free: Vec<u32> = (0..10u32)
            .filter(|&p| pool.refs(p) == 0 && !pool.is_withheld_or_quarantined(p))
            .collect();
        assert_eq!(free.len(), 6);
        let q = vec![free.pop().unwrap()];
        let active = vec![free.pop().unwrap(), free.pop().unwrap()];
        let idle = vec![free.pop().unwrap(), free.pop().unwrap()];
        pool.quarantine_pages(&q);
        pool.withhold_pages(&idle);
        pool.withhold_pages(&active);
        let mut r = reclaimer.borrow_mut();
        r.quarantined = q;
        r.idle_lent = idle;
        r.active_lent = active;
    });

    // Quarantine immediately reduced BOTH pool.capacity() (10 -> 9) AND target_room() (9)!
    assert_eq!(cache.pool().capacity(), 9);
    assert_eq!(cache.target_room().total(), 9);

    // settled() MUST return false while transition_in_flight() == true!
    assert!(cache.settled());
    reclaimer.borrow_mut().in_flight = true;
    assert!(!cache.settled());
    reclaimer.borrow_mut().in_flight = false;
    assert!(cache.settled());

    // Priority 1: need 1 -> satisfied by 1 free local page (no evictions, no reclaims!).
    assert!(cache.make_room(&family, 1, None).unwrap());
    assert_eq!(cache.stats().evictions, 0);
    assert!(reclaimer.borrow().events.is_empty());

    // Priority 2: need 3 -> evicts host-mirrored Entry A FIRST (1 + 2 = 3), NOT idle sidecar or Entry B!
    assert!(cache.make_room(&family, 3, None).unwrap());
    assert_eq!(cache.stats().evictions, 1);
    assert!(reclaimer.borrow().events.is_empty());

    // Priority 3: need 5 -> reclaims idle sidecar (3 + 2 = 5) BEFORE evicting device-only Entry B!
    assert!(cache.make_room(&family, 5, None).unwrap());
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(reclaimer.borrow().events, vec!["reclaim_idle"]);

    // Priority 4: need 7 -> evicts device-only Entry B (5 + 2 = 7) BEFORE preempting active sidecar!
    assert!(cache.make_room(&family, 7, None).unwrap());
    assert_eq!(cache.stats().evictions, 2);
    assert_eq!(reclaimer.borrow().events, vec!["reclaim_idle"]);

    // Priority 5: need 9 -> preempts active sidecar (7 + 2 = 9)!
    assert!(cache.make_room(&family, 9, None).unwrap());
    assert_eq!(reclaimer.borrow().events, vec!["reclaim_idle", "reclaim_active"]);

    // Need 10 -> impossible because 1 page is permanently quarantined!
    assert!(!cache.make_room(&family, 10, None).unwrap());
}

#[test]
fn settled_false_prevents_kv_reserve_premature_deadlock_termination() {
    struct MockLedger {
        room: Room,
        settled: bool,
        lease: crate::reserve::Lease,
        ended: usize,
        stalled: bool,
    }
    impl Ledger for MockLedger {
        fn room(&self) -> Room {
            self.room
        }
        fn settled(&self) -> bool {
            self.settled
        }
        fn demands(&self) -> (Vec<Demand<'_>>, Vec<bool>) {
            (
                vec![Demand {
                    lease: self.lease,
                    held: 4,
                    pages: &[],
                    committed: 256,
                    produced: 1,
                    decoding: true,
                    draft: None,
                }],
                vec![self.stalled],
            )
        }
        fn end(&mut self, _: usize) {
            self.ended += 1;
        }
        fn grow(&mut self, _: usize, _: usize) -> bool {
            false
        }
        fn set_stalled(&mut self, _: usize, stalled: bool) {
            self.stalled = stalled;
        }
    }

    let cfg = ReserveConfig::new(256, 0, -1, 4096).unwrap();
    let mut reserve = KvReserve::new(cfg, 64);
    let lease = reserve.lease(64, 512, 4, 4096).unwrap();

    // While elastic move is in flight (settled == false), 0 room stalls instead of deadlock-breaking!
    let mut ledger = MockLedger {
        room: Room::uniform(0),
        settled: false,
        lease,
        ended: 0,
        stalled: false,
    };
    reserve.round(&mut ledger);
    assert_eq!(ledger.ended, 0, "unsettled elastic move must not trigger deadlock break");
    assert!(ledger.stalled);
}

#[test]
fn elastic_vmm_off_keeps_exact_unmodified_lifo_free_list_order() {
    let mut pool = RefPagePool::with_reserved(8, 64, 1);
    let a = pool.alloc(4).unwrap();
    assert_eq!(a, vec![1, 2, 3, 4]);
    pool.release(&[2, 4]);
    // Pure LIFO: 4 was pushed last, so 4 pops first, then 2, then 5!
    let b = pool.alloc(3).unwrap();
    assert_eq!(b, vec![4, 2, 5]);
    assert_eq!(pool.withheld_halves(), [0, 0]);
    assert_eq!(pool.quarantined_halves(), [0, 0]);
}

#[test]
fn launch_gate_register_then_check_concurrency_covers_waking_and_inference_and_timeout() {
    // 1. Phase & generation discipline across Waking (H2D + reinit) and Resident (Inference).
    let gate = Arc::new(LaunchGate::new());
    assert_eq!(gate.phase(), GatePhase::Closed);
    assert!(gate.try_enter(0, LaunchKind::Waking).is_err());
    assert!(gate.try_enter(0, LaunchKind::Inference).is_err());

    gate.open_for_waking(1).unwrap();
    // Waking allows Waking (H2D + reinit_persistent_state) at gen 1, rejects Inference & wrong gen!
    let wake_guard = gate.try_enter(1, LaunchKind::Waking).unwrap();
    assert!(gate.try_enter(1, LaunchKind::Inference).is_err());
    assert!(gate.try_enter(2, LaunchKind::Waking).is_err());
    assert_eq!(gate.active_count(), 1);
    drop(wake_guard);
    assert_eq!(gate.active_count(), 0);

    // Promote Waking(1) -> Resident(1): allows Inference(1), rejects Waking(1)!
    gate.promote_to_resident(1).unwrap();
    assert!(gate.try_enter(1, LaunchKind::Waking).is_err());
    let inf_guard = gate.try_enter(1, LaunchKind::Inference).unwrap();
    assert_eq!(gate.active_count(), 1);
    drop(inf_guard);

    // Close & drain bumps generation 1 -> 2.
    let next_gen = gate.close_and_drain(Duration::from_millis(50)).unwrap();
    assert_eq!(next_gen, 2);
    assert_eq!(gate.phase(), GatePhase::Closed);
    assert_eq!(gate.generation(), 2);

    // 2. Multi-threaded register-then-check stress test: verify close_and_drain NEVER returns Ok
    // while ANY worker thread holds a guard (zero race across 200 cycles x 4 threads!).
    for cycle in 0..200u64 {
        let g = Arc::new(LaunchGate::new());
        let gen = cycle + 1;
        g.open_for_waking(gen).unwrap();
        let kind = if cycle % 2 == 0 {
            LaunchKind::Waking
        } else {
            g.promote_to_resident(gen).unwrap();
            LaunchKind::Inference
        };
        let barrier = Arc::new(Barrier::new(5));
        let in_critical = Arc::new(AtomicUsize::new(0));
        let drained_flag = Arc::new(AtomicBool::new(false));
        let race_detected = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let g = Arc::clone(&g);
            let b = Arc::clone(&barrier);
            let crit = Arc::clone(&in_critical);
            let drained = Arc::clone(&drained_flag);
            let race = Arc::clone(&race_detected);
            handles.push(thread::spawn(move || {
                b.wait();
                for _ in 0..32 {
                    if let Ok(_guard) = g.try_enter(gen, kind) {
                        crit.fetch_add(1, Ordering::SeqCst);
                        if drained.load(Ordering::SeqCst) {
                            race.store(true, Ordering::SeqCst);
                        }
                        thread::yield_now();
                        crit.fetch_sub(1, Ordering::SeqCst);
                    } else {
                        break;
                    }
                }
            }));
        }
        barrier.wait();
        let drained_gen = g.close_and_drain(Duration::from_secs(2)).unwrap();
        drained_flag.store(true, Ordering::SeqCst);
        assert_eq!(drained_gen, gen + 1);
        // Zero workers may be inside the guarded critical section after close_and_drain returns!
        assert_eq!(in_critical.load(Ordering::SeqCst), 0);
        for h in handles {
            h.join().unwrap();
        }
        // Once all looping threads exit any register-then-reject check, active_count is 0.
        assert_eq!(g.active_count(), 0);
        assert!(
            !race_detected.load(Ordering::SeqCst),
            "register-then-check invariant violated on cycle {cycle}"
        );
    }

    // 3. Bounded timeout test: wedged launch guard MUST cause DrainTimeout and permanently
    // Fault the gate (never hanging, never returning Ok while active > 0!).
    let wedged_gate = Arc::new(LaunchGate::new());
    wedged_gate.open_for_waking(7).unwrap();
    let _stuck_guard = wedged_gate.try_enter(7, LaunchKind::Waking).unwrap();
    let start = Instant::now();
    let err = wedged_gate
        .close_and_drain(Duration::from_millis(25))
        .unwrap_err();
    let elapsed = start.elapsed();
    assert_eq!(
        err,
        LaunchGateError::DrainTimeout {
            active: 1,
            generation: 7
        }
    );
    assert!(elapsed < Duration::from_secs(1), "close_and_drain must be bounded");
    assert_eq!(wedged_gate.phase(), GatePhase::Faulted);
    assert!(wedged_gate.open_for_waking(8).is_err());
}

#[test]
fn launch_gate_open_for_waking_tolerates_concurrent_stale_try_enter_probes() {
    let gate = Arc::new(LaunchGate::new());
    let stop = Arc::new(AtomicBool::new(false));
    let mut probers = Vec::new();
    for _ in 0..4 {
        let g = Arc::clone(&gate);
        let s = Arc::clone(&stop);
        probers.push(thread::spawn(move || {
            // Hammer stale generation 0 probes on Closed / Waking / Resident gates so
            // `active` is continually bumped transiently during `open_for_waking`.
            while !s.load(Ordering::Relaxed) {
                assert!(g.try_enter(0, LaunchKind::Waking).is_err());
                assert!(g.try_enter(0, LaunchKind::Inference).is_err());
            }
        }));
    }

    let mut next_gen = 1u64;
    for _ in 0..200 {
        gate.open_for_waking(next_gen)
            .expect("transient stale try_enter probes must never fail open_for_waking");
        assert_eq!(gate.phase(), GatePhase::Waking);
        gate.promote_to_resident(next_gen).unwrap();
        let closed_gen = gate.close_and_drain(Duration::from_secs(1)).unwrap();
        assert_eq!(closed_gen, next_gen + 1);
        next_gen = closed_gen + 1;
    }

    stop.store(true, Ordering::Relaxed);
    for h in probers {
        h.join().unwrap();
    }
    assert_eq!(gate.phase(), GatePhase::Closed);
    assert_eq!(gate.active_count(), 0);
}

#[test]
fn launch_gate_close_and_drain_never_overwrites_concurrent_mark_faulted() {
    let gate = Arc::new(LaunchGate::new());
    gate.open_for_waking(3).unwrap();
    let held_guard = gate.try_enter(3, LaunchKind::Waking).unwrap();

    let gate_bg = Arc::clone(&gate);
    let drain_handle = thread::spawn(move || gate_bg.close_and_drain(Duration::from_secs(2)));

    // Wait until `close_and_drain` has moved the gate into `Closing` and is waiting for active==0.
    while gate.phase() != GatePhase::Closing {
        thread::yield_now();
    }

    // Concurrently fault the gate BEFORE releasing the active guard; `close_and_drain` MUST
    // return `Faulted` and MUST NOT overwrite `GatePhase::Faulted` back to `Closed`!
    gate.mark_faulted();
    assert_eq!(gate.phase(), GatePhase::Faulted);
    drop(held_guard);

    let err = drain_handle.join().unwrap().unwrap_err();
    assert!(
        matches!(err, LaunchGateError::Faulted { generation: 3 }),
        "expected Faulted(3), got {err:?}"
    );
    assert_eq!(gate.phase(), GatePhase::Faulted);
    assert_eq!(gate.active_count(), 0);
}

#[test]
fn launch_gate_concurrent_close_and_drain_observes_closed_ok_not_faulted() {
    // 1. Two concurrent `close_and_drain` callers both waiting on the same `Closing(gen)`
    // generation MUST both return `Ok(gen + 1)` when the guard drops (never `Faulted`).
    for &(gen, promote) in &[(5u64, false), (11u64, true)] {
        let gate = Arc::new(LaunchGate::new());
        gate.open_for_waking(gen).unwrap();
        let kind = if promote {
            gate.promote_to_resident(gen).unwrap();
            LaunchKind::Inference
        } else {
            LaunchKind::Waking
        };
        let held_guard = gate.try_enter(gen, kind).unwrap();

        let barrier = Arc::new(Barrier::new(3));
        let stop_probes = Arc::new(AtomicBool::new(false));
        let probe_gate = Arc::clone(&gate);
        let probe_stop = Arc::clone(&stop_probes);
        let prober = thread::spawn(move || {
            while !probe_stop.load(Ordering::Relaxed) {
                let _ = probe_gate.try_enter(0, LaunchKind::Waking);
            }
        });

        let g1 = Arc::clone(&gate);
        let b1 = Arc::clone(&barrier);
        let c1 = thread::spawn(move || {
            b1.wait();
            g1.close_and_drain(Duration::from_secs(2))
        });

        let g2 = Arc::clone(&gate);
        let b2 = Arc::clone(&barrier);
        let c2 = thread::spawn(move || {
            b2.wait();
            g2.close_and_drain(Duration::from_secs(2))
        });

        barrier.wait();
        while gate.phase() != GatePhase::Closing {
            thread::yield_now();
        }
        // Give both closers time to enter the Closing(gen) wait path before dropping the guard.
        thread::sleep(Duration::from_millis(5));
        drop(held_guard);

        let r1 = c1.join().unwrap();
        let r2 = c2.join().unwrap();
        stop_probes.store(true, Ordering::Relaxed);
        prober.join().unwrap();

        assert_eq!(
            r1,
            Ok(gen + 1),
            "first concurrent closer must succeed with gen+1"
        );
        assert_eq!(
            r2,
            Ok(gen + 1),
            "second concurrent closer observing Closed(g > gen) must return Ok(g), not Faulted"
        );
        assert_eq!(gate.phase(), GatePhase::Closed);
        assert_eq!(gate.generation(), gen + 1);
        assert_eq!(gate.active_count(), 0);
        // Gate remains healthy and can reopen cleanly.
        gate.open_for_waking(gen + 1).unwrap();
        assert_eq!(gate.phase(), GatePhase::Waking);
    }

    // 2. Repeated 3-closer concurrency stress loop: no closer may ever misreport Faulted.
    for cycle in 0..100u64 {
        let gate = Arc::new(LaunchGate::new());
        let gen = cycle + 1;
        gate.open_for_waking(gen).unwrap();
        let guard = gate.try_enter(gen, LaunchKind::Waking).unwrap();
        let start = Arc::new(Barrier::new(4));

        let mut closers = Vec::new();
        for _ in 0..3 {
            let g = Arc::clone(&gate);
            let b = Arc::clone(&start);
            closers.push(thread::spawn(move || {
                b.wait();
                g.close_and_drain(Duration::from_secs(2))
            }));
        }
        start.wait();
        thread::yield_now();
        drop(guard);

        for h in closers {
            let closed_gen = h.join().unwrap().expect("concurrent closer must not fail");
            assert!(
                closed_gen > gen,
                "returned generation {closed_gen} must be > {gen}"
            );
        }
        assert_eq!(gate.phase(), GatePhase::Closed);
        assert_eq!(gate.active_count(), 0);
    }
}
