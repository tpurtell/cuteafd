//! Lazy rank-local decode graphs and per-rank full-card working-set admission.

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

/// Full-card (C1..C16, DFly2 on) decode-graph working sets. Exact-row graphs key the
/// exact verify width (sum of 1 + draft length, up to 64) and SWA sections also key the
/// sequence count, so C1 widths 1..7 are a small part of the full-card key space.
/// `Exl3MaxSpark` (K8 compact, DFly2, 2x RTX + 4 Sparks, no onboarding, b652d62468,
/// 2026-11-28: `baseline` + C1/C16 + post-load C1 under a 2 GiB reserve, prewarm and
/// donors as shipped): W1 1,420 / 1,340 MiB, growth 28 / 26 MiB, resolving to
/// 1,704/1,760 and 1,608/1,660 MiB soft/hard. Its C1-only census (116/108 MiB, #2802)
/// churned at C1 and C16; at the full-card reserve the timed bands are capture-free
/// (replay still costs 2-3% at C1/C8 versus eager, #2922; ties at C16 and 32K C8).
/// The C1-only censuses of the other layouts (`Exl3Min` 88, `Exl3Max` 100/98,
/// `Exl3MinSpark` 86 MiB, the max of zero and auto onboarding: 491 execs, 66 decode /
/// 425 verify misses) thrashed the same way at C5..C16 (evictions == captures,
/// pass-2 C1 misses, `eager_soft_room`).
/// NOT CONVERGED: these three layouts hold a lower bound until the SWA keys drop the
/// member count (#318). Their full-card census (f0570b47c2, 2026-12-08, K8 compact,
/// DFly2, measurement-only 4 GiB reserve, C1/2/4/5/8/12/16 x 2 passes) never evicted,
/// but pass 2 still captured 290-575 new keys (+24-32%): the (rows, members) key space
/// follows the request mix, so more passes chase a moving target. Each field is the
/// larger of the scaled estimate (C1 W1 times the same rank's `Exl3MaxSpark`
/// full-card / C1 ratio, 1420/116 and 1340/108, rounded up to 2 MiB; that rank's
/// growth) and the census (all-passes charged high-water W1 962, 1,142 / 1,116 and
/// 1,036 MiB, the max of zero and auto onboarding; growth half the pass-2 margin,
/// 118, 116 / 116 and 104 MiB).
const CENSUS: &[(Hy4GraphLayout, usize, WorkingSet)] = &[
    (Hy4GraphLayout::Exl3Min, 0, WorkingSet { w1: 1078 << 20, step_growth: 118 << 20, capture_growth: 118 << 20 }),
    (Hy4GraphLayout::Exl3Max, 0, WorkingSet { w1: 1226 << 20, step_growth: 116 << 20, capture_growth: 116 << 20 }),
    (Hy4GraphLayout::Exl3Max, 1, WorkingSet { w1: 1216 << 20, step_growth: 116 << 20, capture_growth: 116 << 20 }),
    (Hy4GraphLayout::Exl3MinSpark, 0, WorkingSet { w1: 1054 << 20, step_growth: 104 << 20, capture_growth: 104 << 20 }),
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

/// Split DFly2 on `Exl3Max` (2x RTX, 0 Sparks, default `TP2_DFLASH=on`) uses the
/// same full-card working set as the base table.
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_card_census_sets_rank_local_soft_and_hard_caps() {
        use Hy4GraphLayout::*;
        for (layout, rank, w1, step, capture, soft, hard) in [
            (Exl3Min, 0, 1078, 118, 118, 1314, 1550),
            (Exl3Max, 0, 1226, 116, 116, 1472, 1704),
            (Exl3Max, 1, 1216, 116, 116, 1460, 1692),
            (Exl3MinSpark, 0, 1054, 104, 104, 1266, 1474),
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
    fn unconverged_rows_take_the_larger_of_the_scaled_estimate_and_the_census() {
        use Hy4GraphLayout::*;
        // (layout, rank, C1-only W1, census all-passes W1, census growth) in MiB;
        // Exl3MaxSpark rank r: full-card W1 / C1-only W1, and its growth.
        let ratio = [(1420u64, 116u64), (1340, 108)];
        for (layout, rank, c1, census_w1, census_growth) in [
            (Exl3Min, 0, 88u64, 962u64, 118u64), (Exl3Max, 0, 100, 1142, 116),
            (Exl3Max, 1, 98, 1116, 116), (Exl3MinSpark, 0, 86, 1036, 104),
        ] {
            let (full, base) = ratio[rank];
            let scaled = (c1 * full).div_ceil(base).next_multiple_of(2);
            let anchor = working_set(Some(Exl3MaxSpark), rank).unwrap();
            let row = working_set(Some(layout), rank).unwrap();
            assert_eq!(row.w1, scaled.max(census_w1) << 20, "{layout:?} rank {rank}");
            let growth = (anchor.step_growth >> 20).max(census_growth) << 20;
            assert_eq!((row.step_growth, row.capture_growth), (growth, growth), "{layout:?} rank {rank}");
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
            (0, 1226, 1472, 1704),
            (1, 1216, 1460, 1692),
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
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(1, 0), 1, 0, true).unwrap().bytes, 1550 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 0), 2, 1, true).unwrap().bytes, 1692 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 0, true).unwrap().bytes, 1760 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 1, true).unwrap().bytes, 1660 << 20);
        });
    }

}
