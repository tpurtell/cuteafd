//! Price the physical request list of the not-yet-created V4.1 cache.
//! Window, compressor carry and source planes are separate allocations.
use anyhow::{Result, ensure, Context};
use cuteafd_ffi::memory_ledger::Granularity;
use cuteafd_loader_placement::placement::planner::{independent_request, independent_backing_slack,
    SM120_ALLOCATION_GRANULARITY_BYTES};
use crate::families::deepseek_v41::{
    v41_backbone_cache::{BackboneCache, CachePlacement},
    v41_compressor::{PAGE_ROWS, DMABUF_PLANE_ROW_BYTES},
};

use cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::MeasuredOccupancy;
use cuteafd_loader_placement::placement::planner::Refusal;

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
    let mut requests = vec![Vec::<u64>::new(); ranks];
    for (rank, list) in requests.iter_mut().enumerate() {
        for layer in 0..40 {
            if ranks == 1 || replicated || map.attention(layer)? == rank {
                list.extend([slots * 128 * 512, slots * 128 * 16, slots * 8].map(|n| n as u64));
            }
        }
        for (i, (owner, n)) in map.sources().into_iter().zip(pages).enumerate() {
            let local = ranks == 1 || owner == rank;
            if !local && !replicated { continue; }
            list.extend([(slots * 8) as u64, (slots * n.min(4096) * 4) as u64]);
            // A peer replica has KV only. No index, carry or export pad.
            for stride in DMABUF_PLANE_ROW_BYTES.into_iter().skip(if local { 0 } else { 2 }) {
                let bytes = n * PAGE_ROWS * stride;
                list.push(if local && dmabuf { crate::shared::memory::dmabuf_raw_bytes(bytes)? } else { bytes } as u64);
            }
            if local && i < 3 { list.extend([(slots * 2048) as u64; 2]); }
        }
        ensure!(list.iter().sum::<u64>() == expected[rank] as u64, "V4.1 cache request drift on rank {rank}");
    }
    Ok(requests)
}

/// Keep the arena tails already in the plan. Replace the old pooled-small
/// tail with a single tail over the combined live and pending requests.
pub(super) fn additional(live: Granularity, arenas: u64, pending: &[u64]) -> Result<u64> {
    let independent = (live.tail as u64).checked_sub(live.pooled_small_tail() as u64)
        .and_then(|n| n.checked_sub(arenas)).context("V4.1 arena tails exceed independent live backing")?;
    let small = pending.iter().filter(|&&n| !independent_request(n))
        .try_fold(live.small_bytes as u64, |sum, &n| sum.checked_add(n)).context("V4.1 pooled bytes")?;
    let rounded = small.checked_next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES)
        .context("V4.1 pooled backing")?;
    independent.checked_add(independent_backing_slack(pending.iter().copied())?)
        .and_then(|n| n.checked_add(rounded - small)).context("V4.1 request backing")
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(additional(Granularity::default(), 1, &[]).is_err());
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
