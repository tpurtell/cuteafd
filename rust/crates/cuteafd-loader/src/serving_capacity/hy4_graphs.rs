//! Lazy rank-local decode graphs and per-rank C1 working-set admission.

use crate::placement::graph_reserve::{self, Error, Resolved, WorkingSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy4GraphLayout {
    Exl3Min,
    Exl3Max,
    Exl3MinSpark,
    Exl3MaxSpark,
}

impl Hy4GraphLayout {
    pub fn resolve(ranks: usize, sparks: usize) -> Option<Self> {
        match (ranks, sparks) {
            (1, 0) => Some(Self::Exl3Min),
            (2, 0) => Some(Self::Exl3Max),
            (1, s) if s > 0 => Some(Self::Exl3MinSpark),
            (2, s) if s > 0 => Some(Self::Exl3MaxSpark),
            _ => None,
        }
    }

}

/// Short and 32K C1 physical graph-arena censuses on the reference cards.
/// All measured cards use DFly2. The single-GPU Spark C1 census (`Exl3MinSpark`)
/// is the maximum across zero and auto expert onboarding under C1 short+32K,
/// DFly2 on, `CORE_VIEW=k8-compact`, measurement-only `GPU_GRAPH_RESERVE=1536MiB`,
/// `GRAPH_DONOR_ALWAYS=off`, `GRAPH_PREWARM=off`: after fusing TP1 Spark-routed
/// sections (#2838), zero-onboarding measures `76.00 MiB` (491 execs, 10,823 nodes,
/// 66 decode / 425 verify misses, 0 evictions/donor/eager) identically on 1x RTX + 1
/// and 1x RTX + 4 Sparks (`v3-flash-census-{1,4}spark-cand.device-0.json`), while
/// auto-onboarding (1x RTX + 4 Sparks, onboarding layers 1..=37) measures `86.00 MiB`
/// (491 execs, 15,152 nodes, 66 decode / 425 verify misses, 0 evictions/donor/eager;
/// `v4-flash-census-4spark-auto-bf.device-0.json`). Local-expert segments carry more
/// nodes than fused Spark segments, so auto now dominates zero (`max(76, 86) = 86 MiB`,
/// resolving to 182 MiB soft / 190 MiB hard; shipping-card candidate peak is 164 MiB).
/// Target verify width growth <= 24 MiB, draft growth <= 2 MiB, single capture <= 4 MiB.
/// TP2 + Sparks (`Exl3MaxSpark`) uses its full-card census (K8 compact, DFly2,
/// 2x RTX + 4 Sparks, no onboarding, b652d62468, 2026-11-28: `baseline` + C1/C16 +
/// post-load C1 under a 2 GiB reserve, prewarm and donors as shipped): W1
/// 1,420 / 1,340 MiB, growth 28 / 26 MiB, resolving to 1,704/1,760 and 1,608/1,660 MiB
/// soft/hard. The C1-only census (116/108 MiB, #2802) churned at C1 and C16. At the
/// full-card reserve the timed bands are capture-free; replay still costs 2-3% at
/// C1/C8 versus eager (#2922), ties at C16 and 32K C8.
const CENSUS: &[(Hy4GraphLayout, usize, WorkingSet)] = &[
    (Hy4GraphLayout::Exl3Min, 0, WorkingSet { w1: 88 << 20, step_growth: 18 << 20, capture_growth: 4 << 20 }),
    (Hy4GraphLayout::Exl3Max, 0, WorkingSet { w1: 100 << 20, step_growth: 20 << 20, capture_growth: 4 << 20 }),
    (Hy4GraphLayout::Exl3Max, 1, WorkingSet { w1: 98 << 20, step_growth: 18 << 20, capture_growth: 4 << 20 }),
    (Hy4GraphLayout::Exl3MinSpark, 0, WorkingSet { w1: 86 << 20, step_growth: 26 << 20, capture_growth: 4 << 20 }),
    (Hy4GraphLayout::Exl3MaxSpark, 0, WorkingSet { w1: 1420 << 20, step_growth: 28 << 20, capture_growth: 28 << 20 }),
    (Hy4GraphLayout::Exl3MaxSpark, 1, WorkingSet { w1: 1340 << 20, step_growth: 26 << 20, capture_growth: 26 << 20 }),
];

#[cfg(test)]
fn working_set(layout: Option<Hy4GraphLayout>, rank: usize) -> Option<WorkingSet> {
    graph_reserve::census_working_set(rank, layout, CENSUS)
}

/// Use identical inputs for admission, provenance, and runtime. Any layout
/// without a census charges the Hy4-flash × ranks envelope. Explicit reserves still work.
/// `decode_graphs = false` yields `graph_reserve::disabled(rank)`.
pub fn reserve_policy(layout: Option<Hy4GraphLayout>, gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs { return Ok(graph_reserve::disabled(rank)); }
    graph_reserve::current_census(rank, layout, CENSUS, graph_reserve::GraphFamily::Hy4Flash, gpus)
}

/// Short and 32K C1 physical graph-arena census for split DFly2 on `Exl3Max`
/// (2x RTX, 0 Sparks, shipping `CORE_VIEW=original`, default `TP2_DFLASH=on`):
/// measured `100 MiB` on GPU0 and `98 MiB` on GPU1 (zero captures/misses/eager
/// runs on both timed C1 bands).
// The split-census rows are identical to the current base table's local TP2
// rows; this predicate preserves the split-only query used by the tests.
#[cfg(test)]
fn split_dfly2_working_set(layout: Option<Hy4GraphLayout>, rank: usize) -> Option<WorkingSet> {
    working_set(layout.filter(|key| *key == Hy4GraphLayout::Exl3Max), rank)
}

/// Split DFly2 and the ordinary policy currently have the same measured
/// local TP2 rows. Preserve all layout fallbacks through the common table.
pub fn reserve_policy_for(
    layout: Option<Hy4GraphLayout>,
    gpus: usize,
    rank: usize,
    _tp2_dfly2: bool,
    decode_graphs: bool,
) -> Result<Resolved, Error> {
    reserve_policy(layout, gpus, rank, decode_graphs)
}

/// [`reserve_policy_for`] scaled for explicit `decode_rows` (`<= 64` exact measured `m64`,
/// `> 64` proportional 2 MiB-aligned wide upper bound).
pub fn reserve_policy_for_rows(
    layout: Option<Hy4GraphLayout>,
    gpus: usize,
    rank: usize,
    _tp2_dfly2: bool,
    decode_rows: u32,
    decode_graphs: bool,
) -> Result<Resolved, Error> {
    if !decode_graphs { return Ok(graph_reserve::disabled(rank)); }
    graph_reserve::current_census_for_rows(rank, layout, CENSUS, graph_reserve::GraphFamily::Hy4Flash, gpus, decode_rows)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c1_census_sets_rank_local_soft_and_hard_caps() {
        use Hy4GraphLayout::*;
        for (layout, rank, w1, step, capture, soft, hard) in [
            (Exl3Min, 0, 88, 18, 4, 184, 192),
            (Exl3Max, 0, 100, 20, 4, 196, 204),
            (Exl3Max, 1, 98, 18, 4, 194, 202),
            (Exl3MinSpark, 0, 86, 26, 4, 182, 190),
            (Exl3MaxSpark, 0, 1420, 28, 28, 1704, 1760),
            (Exl3MaxSpark, 1, 1340, 26, 26, 1608, 1660),
        ] {
            let census = working_set(Some(layout), rank).unwrap();
            assert_eq!(census.w1, w1 << 20);
            assert_eq!(census.step_growth, step << 20);
            assert_eq!(census.capture_growth, capture << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, census).unwrap();
            assert_eq!(policy.base_bytes, soft << 20);
            assert_eq!(policy.bytes, hard << 20);
            assert_eq!(policy.growth_headroom, Some((2 * capture) << 20));
        }
    }

    #[test]
    fn unmeasured_ranks_do_not_borrow_graph_working_sets() {
        assert_eq!(working_set(Hy4GraphLayout::resolve(1, 0), 1), None);
        assert_eq!(working_set(Hy4GraphLayout::resolve(2, 0), 2), None);
        assert_eq!(working_set(Hy4GraphLayout::resolve(2, 6), 2), None);
        assert_eq!(working_set(Hy4GraphLayout::resolve(3, 0), 0), None);
        assert_eq!(working_set(Hy4GraphLayout::resolve(1, 1), 0),
                   working_set(Hy4GraphLayout::resolve(1, 4), 0));
        assert_eq!(working_set(Hy4GraphLayout::resolve(2, 1), 1),
                   working_set(Hy4GraphLayout::resolve(2, 6), 1));
    }

    #[test]
    fn split_dfly2_delegates_to_shared_working_set_resolver() {
        let max = Some(Hy4GraphLayout::Exl3Max);
        for (rank, expected_w1, expected_soft, expected_hard) in [
            (0, 100, 196, 204),
            (1, 98, 194, 202),
        ] {
            let census = split_dfly2_working_set(max, rank).unwrap();
            assert_eq!(census.w1, expected_w1 << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, census).unwrap();
            assert_eq!(policy.base_bytes, expected_soft << 20);
            assert_eq!(policy.bytes, expected_hard << 20);
        }
        assert_eq!(split_dfly2_working_set(Some(Hy4GraphLayout::Exl3Min), 0), None);
        assert_eq!(split_dfly2_working_set(Some(Hy4GraphLayout::Exl3MaxSpark), 0), None);
    }

    #[test]
    fn every_layout_charges_a_nonzero_default() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for gpus in [1, 2] {
                for sparks in [0, 1, 4, 6] {
                    for rank in 0..gpus {
                        assert!(reserve_policy(Hy4GraphLayout::resolve(gpus, sparks), gpus, rank, true).unwrap().bytes > 0);
                    }
                }
            }
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 0, true).unwrap().bytes, 1760 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 1, true).unwrap().bytes, 1660 << 20);
            for (gpus, sparks) in [(1, 0), (1, 4), (2, 0), (2, 4)] {
                let layout = Hy4GraphLayout::resolve(gpus, sparks);
                for rank in 0..gpus {
                    let base = reserve_policy_for_rows(layout, gpus, rank, false, 64, true).unwrap();
                    let wide = reserve_policy_for_rows(layout, gpus, rank, false, 128, true).unwrap();
                    assert_eq!(base, reserve_policy(layout, gpus, rank, true).unwrap());
                    assert!(wide.bytes > base.bytes);
                    assert_eq!(reserve_policy_for_rows(layout, gpus, rank, false, 128, false).unwrap(), graph_reserve::disabled(rank));
                }
            }
        });
    }

}
