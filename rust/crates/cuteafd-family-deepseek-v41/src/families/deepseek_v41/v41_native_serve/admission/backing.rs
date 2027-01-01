//! Price the physical request list of the not-yet-created V4.1 cache.
//! Window, compressor carry and source planes are separate allocations.
use anyhow::{Result, ensure, Context};
use cuteafd_ffi::memory_ledger::Granularity;
use cuteafd_loader_placement::placement::planner::{independent_request, independent_backing_slack,
    SM120_ALLOCATION_GRANULARITY_BYTES};
use crate::families::deepseek_v41::{
    v41_backbone_cache::{BackboneCache, CachePlacement},
};
use cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_requests;

use cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::{BACKING_OWNER, MeasuredOccupancy};
use cuteafd_loader_placement::placement::planner::{Allowance, Budget, Facts, Location, PhaseBudget, Refusal, evaluate};

#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub rounding: Granularity,
    pub arenas: u64,
    pub unattributed: u64,
}

pub(super) fn price(samples: &[Sample], slots: usize, groups: u64, replicated: bool, dmabuf: bool)
    -> Result<Vec<MeasuredOccupancy>, Refusal> {
    let invalid = |e: anyhow::Error| Refusal::InvalidFact(e.to_string());
    let requests = requests(samples.len(), slots, usize::try_from(groups)
        .map_err(|_| Refusal::Overflow("V4.1 source groups"))?, replicated, dmabuf).map_err(invalid)?;
    samples.iter().zip(requests).enumerate().map(|(gpu, (sample, pending))| {
        Ok(MeasuredOccupancy {
            gpu: gpu as u8,
            cache_raw: pending.iter().sum(),
            backing: additional(sample.rounding, sample.arenas, &pending).map_err(invalid)?,
            unattributed: sample.unattributed,
        })
    }).collect()
}

pub(super) fn requests(ranks: usize, slots: usize, groups: usize, replicated: bool, dmabuf: bool)
    -> Result<Vec<Vec<u64>>> {
    ensure!((1..=2).contains(&ranks) && (!replicated || ranks == 2)
        && (1..=131072).contains(&groups), "invalid V4.1 backing geometry");
    let map = CachePlacement::encoder_decoder();
    let pages = [groups, groups, groups, groups * 2];
    let expected = if ranks == 1 {
        vec![BackboneCache::device_bytes_for(slots, pages, dmabuf)?]
    } else if replicated {
        BackboneCache::replicated_device_bytes_for(map, slots, pages, dmabuf)?.to_vec()
    } else {
        BackboneCache::distributed_device_bytes_for(map, slots, pages, dmabuf)?.to_vec()
    };
    deepseek_v41_cache_requests(ranks, slots as u64, replicated).into_iter().zip(expected).enumerate()
        .map(|(rank, (requests, expected))| {
            let mut list = Vec::new();
            for request in requests {
                let bytes = request.at(groups as u64);
                let bytes = if request.exported && dmabuf { crate::shared::memory::dmabuf_raw_bytes(bytes as usize)? as u64 }
                    else { bytes };
                list.extend(vec![bytes; request.count as usize]);
            }
            ensure!(list.iter().sum::<u64>() == expected as u64, "V4.1 cache request drift on rank {rank}");
            Ok(list)
        }).collect()
}

/// Backing the live and pending requests need beyond the `planned` tails. A planned tail whose allocation is not live
/// (a transient of the load) stays charged and takes nothing from the others.
pub(super) fn additional(live: Granularity, planned: u64, pending: &[u64]) -> Result<u64> {
    let independent = (live.tail as u64).checked_sub(live.pooled_small_tail() as u64)
        .context("V4.1 pooled tail exceeds the live backing")?.saturating_sub(planned);
    let small = pending.iter().filter(|&&n| !independent_request(n))
        .try_fold(live.small_bytes as u64, |sum, &n| sum.checked_add(n)).context("V4.1 pooled bytes")?;
    let rounded = small.checked_next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES)
        .context("V4.1 pooled backing")?;
    independent.checked_add(independent_backing_slack(pending.iter().copied())?)
        .and_then(|n| n.checked_add(rounded - small)).context("V4.1 request backing")
}

/// Requires exclusive use of GPU1 during cache construction. CUDA free memory
/// reflects allocations by every context, while the ledger covers this process.
/// GPU0 keeps its forecast because the constructor also opens three snapshot
/// streams there, so its occupancy delta includes unrelated stream backing.
pub(in super::super) struct PeerCacheSample {
    used: u64,
    direct: u64,
    rounding: Granularity,
}

impl PeerCacheSample {
    pub(in super::super) fn capture(device: crate::shared::memory::device::Device<'_>) -> Result<Self> {
        use cuteafd_ffi::memory_ledger::{Space, snapshot};
        ensure!(device.id == 1, "KV peer measurement requires the non-snapshot device");
        let (free, total) = device.run(|| Ok(device.library.cuda_memory_info()?))?;
        let ledger = snapshot();
        Ok(Self {
            used: total.checked_sub(free).context("invalid device memory sample")? as u64,
            direct: ledger.total(Space::Device, device.id) as u64,
            rounding: ledger.granularity.get(&(Space::Device, device.id)).copied().unwrap_or_default(),
        })
    }

    /// A fragmented small-request pool can already have space that the
    /// sizes-only forecast cannot see. Keep all independent blocks and the
    /// pre-pool backing. Replace just the incremental cost of the KV requests.
    fn backing(&self, after: &Self, pending: &[u64], pre: u64, bank_slabs: u64) -> Result<u64> {
        let page = SM120_ALLOCATION_GRANULARITY_BYTES;
        let raw = pending.iter().sum::<u64>();
        let small = pending.iter().filter(|&&n| !independent_request(n)).sum::<u64>();
        let independent = raw - small + independent_backing_slack(pending.iter().copied())?;
        let physical = after.used.checked_sub(self.used).and_then(|growth| growth.checked_sub(bank_slabs))
            .context("V4.1 peer KV growth below bank stream backing")?;
        ensure!(after.direct.checked_sub(self.direct) == Some(raw)
            && after.rounding.small_bytes.checked_sub(self.rounding.small_bytes) == Some(small as usize)
            && after.rounding.large_requests.checked_sub(self.rounding.large_requests)
                == Some(pending.iter().filter(|&&n| independent_request(n)).count()),
            "V4.1 peer KV allocation ledger differs from requests");
        ensure!(physical % page == 0 && physical >= independent && physical <= independent + small.next_multiple_of(page),
            "V4.1 inconsistent peer KV growth {physical} for {independent} independent and {small} pooled bytes");
        pre.checked_add(physical).and_then(|n| n.checked_sub(raw)).context("V4.1 invalid measured KV backing")
    }

    fn bank_slabs(allowances: &[Allowance], replicated: bool) -> Result<u64> {
        // The prefix queues are already live (or absent on the peer). Only the bank
        // opens replica streams inside this sample. Keep that allowance in the plan.
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::streams::REPLICA_BANK_SLABS;
        let mut banks = allowances.iter().filter(|a|
            a.location == Location::coordinator(1) && a.source.starts_with(REPLICA_BANK_SLABS));
        let bank = banks.next();
        ensure!(bank.is_some() == replicated && banks.next().is_none(),
            "V4.1 peer bank stream allowance differs from cache replication");
        Ok(bank.map_or(0, |a| a.bytes))
    }

    pub(in super::super) fn apply(&self, after: Self, pool: &mut super::Admitted, slots: usize, replicated: bool)
        -> Result<()> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::{
            pre_pool_tails, whole_gpu_reserve,
        };
        if whole_gpu_reserve() { return Ok(()); }
        let pending = &requests(2, slots, pool.pages[0], replicated, pool.spark_host_cache_active())?[1];
        let plan = &mut pool.solved;
        let arenas = pre_pool_tails(&plan.facts, 1)?;
        let pre = additional(self.rounding, arenas, &[])?;
        let forecast = additional(self.rounding, arenas, pending)?;
        let bank_slabs = Self::bank_slabs(&plan.facts.allowances, replicated)?;
        let measured = self.backing(&after, pending, pre, bank_slabs)?;
        tracing::info!(gpu = 1, raw_bytes = after.direct - self.direct, physical_bytes = after.used - self.used,
            bank_slabs, forecast, measured, "V4.1 peer KV allocation backing");
        if forecast == measured { return Ok(()); }
        plan.phases = reprice_peer(&mut plan.facts, &plan.budgets, forecast, measured)?;
        pool.placement.items[1] = plan.items(Location::coordinator(1))?;
        cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
        Ok(())
    }
}

fn reprice_peer(facts: &mut Facts, budgets: &[Budget], forecast: u64, measured: u64)
    -> Result<Vec<PhaseBudget>> {
    let owner = facts.allocations.iter_mut()
        .find(|a| a.location == Location::coordinator(1) && a.group == BACKING_OWNER)
        .context("missing peer allocation backing")?;
    ensure!(owner.bytes == forecast, "V4.1 peer backing changed since pool adoption");
    owner.bytes = measured;
    owner.shape = vec![measured];
    let phases = evaluate(facts, budgets);
    if measured > forecast {
        return phases.with_context(|| format!(
            "V4.1 GPU1 measured KV backing ({measured} bytes) exceeded the admitted forecast \
             ({forecast} bytes) by {} bytes after allocation. Check exclusive GPU1 use and the KV pool size",
            measured - forecast));
    }
    Ok(phases?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_backing_overrun_preserves_capacity_refusal() -> Result<()> {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::placement::planner::{Allocation, Baseline, Lifetime, Phase, PhaseOrder};
        let peer = Location::coordinator(1);
        let forecast = 4_066_052;
        let measured = forecast + SM120_ALLOCATION_GRANULARITY_BYTES;
        let mut facts = Facts {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            allocations: vec![Allocation::buffer("v41.measured.1.0", peer, forecast,
                Lifetime { first: Phase::Ready, last: Phase::Growth }, Category::Runtime, BACKING_OWNER)],
            resident_weights: vec![], deferred: vec![], sequential: vec![], reservations: vec![],
            allowances: vec![], driver_page_tables: vec![], allocation_granularity: vec![],
        };
        let mut budgets = [Budget {
            id: "GPU1".into(), locations: vec![peer], physical_bytes: measured, logical_bytes: forecast,
            baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false }, headroom: 0,
        }];
        evaluate(&facts, &budgets)?;
        let error = reprice_peer(&mut facts.clone(), &budgets, forecast, measured).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("GPU1 measured KV backing (6163204 bytes)"));
        assert!(message.contains("exceeded the admitted forecast (4066052 bytes) by 2097152 bytes"));
        assert!(matches!(error.downcast_ref::<Refusal>(),
            Some(Refusal::Capacity { phase: Phase::Ready, required, available, .. })
                if *required == measured && *available == forecast));

        // A larger measurement still fits when there is room in the admitted budget.
        budgets[0].logical_bytes = measured;
        reprice_peer(&mut facts, &budgets, forecast, measured)?;
        assert_eq!(facts.allocations[0].bytes, measured);
        assert_eq!(facts.allocations[0].shape, [measured]);
        Ok(())
    }

    #[test]
    fn peer_bank_sample_requires_and_retains_exactly_one_peer_bank_when_replicated() -> Result<()> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::streams::{
            ServingStreams, Solved, REPLICA_BANK_SLABS,
        };
        for (draft_lanes, mib) in [(0, 12u64), (2, 10)] {
            let streams = ServingStreams { gpus: 2, decode_lanes: 2, prefill_slots: 1, sparks: false,
                draft_lanes, draft_pair: draft_lanes > 0, dual_attention: true, projections: Default::default(), vision: Some(0),
                host_cache: true, expert_usage: true };
            let mut owners: Vec<_> = streams.allowances(Solved::new(40, 40, None))?.into_iter()
                .map(|a| Allowance { location: a.location, source: a.source, bytes: a.bytes,
                    lifetime: a.lifetime, assumed: false }).collect();
            let original = owners.clone();
            assert_eq!(PeerCacheSample::bank_slabs(&owners, true)?, mib << 20);
            assert_eq!(owners, original);
            assert!(PeerCacheSample::bank_slabs(&owners, false).is_err());
            let index = owners.iter().position(|a| a.location == Location::coordinator(1)
                && a.source.starts_with(REPLICA_BANK_SLABS)).unwrap();
            let bank = owners.remove(index);
            assert!(PeerCacheSample::bank_slabs(&owners, true).is_err());
            assert_eq!(PeerCacheSample::bank_slabs(&owners, false)?, 0);
            owners.extend([bank.clone(), bank]);
            assert!(PeerCacheSample::bank_slabs(&owners, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn exl3_27449_peer_reuses_live_backing_only_for_pooled_requests() -> Result<()> {
        // Both #27449 arms, C32, 4272 pages and 112 private tails.
        let pending = &requests(2, 32, 4384, false, false)?[1];
        let before = PeerCacheSample {
            used: 98_708_029_440, direct: 97_602_703_996,
            rounding: Granularity { small_bytes: 59_039_740, large_requests: 330, tail: 231_853_440 + 1_777_668 },
        };
        let mut after = PeerCacheSample {
            used: 99_553_181_696, direct: 98_445_567_868,
            rounding: Granularity { small_bytes: 60_880_124, large_requests: 354, tail: 231_853_440 + 6_163_204 },
        };
        let pre = additional(before.rounding, 231_853_440, &[])?;
        let forecast = additional(before.rounding, 231_853_440, pending)?;
        assert_eq!(forecast, 6_163_204);
        assert_eq!(before.backing(&after, pending, pre, 0)?, 4_066_052);
        after.used += SM120_ALLOCATION_GRANULARITY_BYTES;
        assert_eq!(before.backing(&after, pending, pre, 0)?, forecast);
        // The same ledger delta with six additional driver slabs inside the sample.
        let bank = 6 * SM120_ALLOCATION_GRANULARITY_BYTES;
        after.used += bank;
        assert_eq!(before.backing(&after, pending, pre, bank)?, forecast);
        assert!(before.backing(&after, pending, pre, 0).is_err());
        after.used -= bank;
        after.used += SM120_ALLOCATION_GRANULARITY_BYTES;
        assert!(before.backing(&after, pending, pre, 0).is_err());
        after.used -= 3 * SM120_ALLOCATION_GRANULARITY_BYTES;
        assert!(before.backing(&after, pending, pre, 0).is_err());
        after.used += SM120_ALLOCATION_GRANULARITY_BYTES;
        after.direct -= 1;
        assert!(before.backing(&after, pending, pre, 0).is_err());
        Ok(())
    }

    #[test]
    fn backing_matches_physical_requests_at_boundaries() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::allocation_granularity_forecast;
        for (ranks, replica) in [(1, false), (2, false), (2, true)] {
            for dmabuf in [false, true] {
                for slots in [1, 16, 17, 64] {
                    for groups in [1, 16, 17, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 4519] {
                        for list in requests(ranks, slots, groups, replica, dmabuf)? {
                            assert_eq!(additional(Granularity::default(), 0, &list)?,
                                allocation_granularity_forecast(&list)?);
                        }
                    }
                }
            }
        }
        assert!(requests(1, 16, 4519, true, false).is_err());
        assert!(requests(2, 16, 0, false, false).is_err());
        assert_eq!(additional(Granularity::default(), 1, &[])?, 0);
        Ok(())
    }

    #[test]
    fn flash_1214_minimum_19340_preserves_one_shared_tail() -> Result<()> {
        // #19340 sampled before four local expert output and four scratch
        // buffers. They now precede the sample. All eight were independent.
        let live = Granularity { tail: 201_538_248 + 1_572_864 + 5_918_656,
            small_bytes: 48_803_000, large_requests: 228 + 8 };
        let arenas = 982_784 + 829_184;
        let cache = requests(1, 16, 4519, false, false)?.pop().unwrap();
        assert_eq!(cache.iter().sum::<u64>(), 2_103_722_496);
        assert_eq!(cache.len(), 150);
        assert_eq!(additional(live, arenas, &cache)? + arenas, 229_722_248);
        assert_eq!(additional(live, arenas, &cache)? - additional(live, arenas, &[])?, 21_156_864 - 464_384);
        Ok(())
    }
}
