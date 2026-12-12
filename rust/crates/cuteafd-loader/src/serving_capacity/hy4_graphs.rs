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
/// exact verify width (sum of 1 + draft length, up to 64). SWA sections pad their
/// member table to `min(rows, CONCURRENCY)` and no longer key the sequence count
/// (#479), and startup prewarm captures every width, so the working set is the
/// prewarm arena and does not follow the request mix.
/// `Exl3Min`, `Exl3Max` and `Exl3MinSpark` (522068dd64, 2026-12-11, K8 compact, DFly2,
/// prewarm and donors as shipped, measurement-only 4 GiB reserve, C1/2/4/5/8/12/16 x 2
/// passes): charged 784, 976 / 948 and 764 MiB from the first window to the last, with
/// 0 captures, 0 evictions and 0 eager runs in both passes, so growth is the 2 MiB
/// floor. `Exl3MinSpark` is the max of zero (658 MiB) and auto (764 MiB) onboarding.
/// These replace the member-keyed lower bounds (1,078, 1,226 / 1,216 and 1,054 MiB,
/// growth 104-118 MiB), whose census never converged (#441).
/// `Exl3MaxSpark` (K8 compact, DFly2, 2x RTX + 4 Sparks, no onboarding, b652d62468,
/// 2026-11-28: `baseline` + C1/C16 + post-load C1 under a 2 GiB reserve, prewarm and
/// donors as shipped) predates #479 and is not re-measured here: W1 1,420 / 1,340 MiB,
/// growth 28 / 26 MiB, resolving to 1,704/1,760 and 1,608/1,660 MiB soft/hard (replay
/// still costs 2-3% at C1/C8 versus eager, #2922; ties at C16 and 32K C8).
const CENSUS: &[(Hy4GraphLayout, usize, WorkingSet)] = &[
    (Hy4GraphLayout::Exl3Min, 0, WorkingSet { w1: 784 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3Max, 0, WorkingSet { w1: 976 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3Max, 1, WorkingSet { w1: 948 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3MinSpark, 0, WorkingSet { w1: 764 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3MaxSpark, 0, WorkingSet { w1: 1420 << 20, step_growth: 28 << 20, capture_growth: 28 << 20 }),
    (Hy4GraphLayout::Exl3MaxSpark, 1, WorkingSet { w1: 1340 << 20, step_growth: 26 << 20, capture_growth: 26 << 20 }),
];

// Zero-waste bucketed decode graphs (#648, `--decode-graph-buckets`): the rank-local target
// sections key the shared rung (1/4/8/16/32/48/64); Tail, DFly2 and the local EXL3 experts
// (`LocalExperts`, one exact-row section per MoE layer: no live-row EXL3 kernel exists) keep
// exact rows. Census at db45b6fe29 (2026-12-12, same recipe and slot as an exact-row arm
// measured beside it, which reproduced the table above: 784 and 976 / 948 MiB): W1 444 MiB on
// `Exl3Min` and 444 / 416 MiB on `Exl3Max`, 0 evictions, pass 2 capture- and eager-free,
// growth at the 2 MiB floor. The Spark layouts have no bucketed census and charge the
// exact-row table (an upper bound).
const BUCKETED_CENSUS: &[(Hy4GraphLayout, usize, WorkingSet)] = &[
    (Hy4GraphLayout::Exl3Min, 0, WorkingSet { w1: 444 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3Max, 0, WorkingSet { w1: 444 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Hy4GraphLayout::Exl3Max, 1, WorkingSet { w1: 416 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
];

/// Whether `--decode-graph-buckets auto` buckets Hy4-flash (#648). Lossless, fidelity, trace
/// and census pass on the min and max cards, and 1 RTX holds the perf bar (3 pairs: C1 0.984,
/// C8 0.987, C16 0.966), but on 2 RTX the per-layer exact-row `LocalExperts` sections cost C16
/// decode beyond the 5% bar (3 pairs: C1 0.965, C8 0.962, C16 0.926), so `auto` keeps exact
/// rows; `on` buckets.
pub const BUCKETS_QUALIFIED: bool = false;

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

/// [`reserve_policy_for`] scaled for explicit `decode_rows` (`<= 64` exact measured `m64`,
/// `> 64` proportional 2 MiB-aligned wide upper bound). `buckets` (from
/// [`crate::families::hy4_common::buckets_charged`]) charges the bucketed census where one
/// was measured for the layout and rank, else the exact-row census (an upper bound).
pub fn reserve_policy_for_rows(
    layout: Option<Hy4GraphLayout>,
    gpus: usize,
    rank: usize,
    _tp2_dfly2: bool,
    decode_rows: u32,
    decode_graphs: bool,
    buckets: bool,
) -> Result<Resolved, Error> {
    if !decode_graphs { return Ok(graph_reserve::disabled(rank)); }
    let table = if buckets && graph_reserve::census_working_set(rank, layout, BUCKETED_CENSUS).is_some() {
        BUCKETED_CENSUS
    } else {
        CENSUS
    };
    graph_reserve::current_census_for_rows(rank, layout, table, graph_reserve::GraphFamily::Hy4Flash, gpus, decode_rows)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_card_census_sets_rank_local_soft_and_hard_caps() {
        use Hy4GraphLayout::*;
        for (layout, rank, w1, step, capture, soft, hard) in [
            (Exl3Min, 0, 784, 2, 2, 942, 946),
            (Exl3Max, 0, 976, 2, 2, 1172, 1176),
            (Exl3Max, 1, 948, 2, 2, 1138, 1142),
            (Exl3MinSpark, 0, 764, 2, 2, 918, 922),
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
            (0, 976, 1172, 1176),
            (1, 948, 1138, 1142),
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
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(1, 0), 1, 0, true).unwrap().bytes, 946 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 0), 2, 1, true).unwrap().bytes, 1142 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 0, true).unwrap().bytes, 1760 << 20);
            assert_eq!(reserve_policy(Hy4GraphLayout::resolve(2, 4), 2, 1, true).unwrap().bytes, 1660 << 20);
            for (gpus, sparks) in [(1, 0), (1, 4), (2, 0), (2, 4)] {
                let layout = Hy4GraphLayout::resolve(gpus, sparks);
                for rank in 0..gpus {
                    let base = reserve_policy_for_rows(layout, gpus, rank, false, 64, true, false).unwrap();
                    let wide = reserve_policy_for_rows(layout, gpus, rank, false, 128, true, false).unwrap();
                    assert_eq!(base, reserve_policy(layout, gpus, rank, true).unwrap());
                    assert!(wide.bytes > base.bytes);
                    assert_eq!(reserve_policy_for_rows(layout, gpus, rank, false, 128, false, false).unwrap(), graph_reserve::disabled(rank));
                }
            }
        });
    }


    #[test]
    fn bucketed_census_resolves_where_measured_and_falls_back_to_exact_rows() {
        for (layout, gpus, rank, w1) in [
            (Hy4GraphLayout::Exl3Min, 1, 0, 444),
            (Hy4GraphLayout::Exl3Max, 2, 0, 444),
            (Hy4GraphLayout::Exl3Max, 2, 1, 416),
        ] {
            assert_eq!(graph_reserve::census_working_set(rank, Some(layout), BUCKETED_CENSUS).unwrap().w1, w1 << 20);
            let bucketed = reserve_policy_for_rows(Some(layout), gpus, rank, false, 64, true, true).unwrap();
            let exact = reserve_policy_for_rows(Some(layout), gpus, rank, false, 64, true, false).unwrap();
            assert!(bucketed.bytes < exact.bytes, "{layout:?} rank {rank}");
        }
        for (layout, gpus, rank) in [(Hy4GraphLayout::Exl3MinSpark, 1, 0), (Hy4GraphLayout::Exl3MaxSpark, 2, 1)] {
            assert_eq!(reserve_policy_for_rows(Some(layout), gpus, rank, false, 64, true, true).unwrap(),
                reserve_policy_for_rows(Some(layout), gpus, rank, false, 64, true, false).unwrap());
        }
    }

}
