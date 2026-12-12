//! Rank-local decode graph admission for full Hy4, distinct from Hy4-flash.
use crate::placement::{
    graph_reserve::{self, Error, Resolved, WorkingSet},
    AttentionPlacement,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    SingleSpark,
    DualContextSpark,
}

impl Layout {
    pub fn resolve(gpus: usize, sparks: usize, attention: AttentionPlacement) -> Option<Self> {
        match (gpus, sparks, attention) {
            (1, 4, AttentionPlacement::Heads) => Some(Self::SingleSpark),
            (2, 6, AttentionPlacement::Context) => Some(Self::DualContextSpark),
            _ => None,
        }
    }
}

// Full-card (C1..C16) working set with DFly2 on. Exact-row graphs key the exact
// verify width (sum of 1 + draft length), so DFly2 makes rows 1..64 live. The
// earlier no-drafter census (rows 1..16, W1 160/164/158 MiB) thrashed with DFly2
// (#318 cards: evictions == captures at C8, `eager_soft_room`).
// Census at f0570b47c2 (2026-12-08, K8 compact, FP8 KV, DFly2, prewarm and donors
// as shipped, measurement-only `GPU_GRAPH_RESERVE=4GiB`, `PREFIX_CACHE_ENTRIES=0`,
// levels C1/2/4/5/8/12/16 x 2 passes, 192 tokens): no evictions, pass 2 capture-
// and eager-free. W1 is the charged high-water over both passes (966 MiB on
// 1 RTX + 4 Sparks; 1,436 / 1,446 MiB on 2 RTX + 6 Sparks); growth is half the
// pass-2 margin (0 / 22 / 24 MiB), at least 2 MiB.
const CENSUS: &[(Layout, usize, WorkingSet)] = &[
    (Layout::SingleSpark, 0, WorkingSet { w1: 966 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Layout::DualContextSpark, 0, WorkingSet { w1: 1436 << 20, step_growth: 12 << 20, capture_growth: 12 << 20 }),
    (Layout::DualContextSpark, 1, WorkingSet { w1: 1446 << 20, step_growth: 12 << 20, capture_growth: 12 << 20 }),
];

// Zero-waste bucketed decode graphs (#648, `--decode-graph-buckets`): the rank-local target
// sections key the shared rung (1/4/8/16/32/48/64) and only Tail, LocalExperts (onboarded
// layers) and DFly2 keep exact rows. Census at db45b6fe29 (2026-12-12, same recipe and same
// slot as an exact-row arm measured beside it: K8 compact, FP8 KV, DFly2, prewarm and donors
// as shipped, measurement-only `GPU_GRAPH_RESERVE=4GiB`, `PREFIX_CACHE_ENTRIES=0`, levels
// C1/2/4/5/8/12/16 x 2 passes): no evictions, pass 2 capture- and eager-free. W1 138 MiB on
// 1 RTX + 4 Sparks (exact arm 970) and 222 / 198 MiB on 2 RTX + 6 Sparks (exact arm
// 1,436 / 1,446); growth stays at the 2 MiB floor.
const BUCKETED_CENSUS: &[(Layout, usize, WorkingSet)] = &[
    (Layout::SingleSpark, 0, WorkingSet { w1: 138 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Layout::DualContextSpark, 0, WorkingSet { w1: 222 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
    (Layout::DualContextSpark, 1, WorkingSet { w1: 198 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
];

/// Whether `--decode-graph-buckets auto` buckets Hy4 (#648: lossless set, fidelity, graph
/// trace, per-level perf and the census above qualified on the min and max cards).
pub const BUCKETS_QUALIFIED: bool = true;

/// The exact census entry, else the Hy4 × ranks envelope; never 0 with graphs on.
/// `decode_graphs = false` yields `graph_reserve::disabled(rank)`.
pub fn reserve_policy(layout: Option<Layout>, gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    reserve_policy_for_rows(layout, gpus, rank, crate::placement::families::hy4::DECODE_ROWS, decode_graphs, false)
}

/// [`reserve_policy`] scaled for explicit `decode_rows` (`<= 64` exact measured `m64`,
/// `> 64` proportional 2 MiB-aligned wide upper bound). `buckets` (from
/// [`crate::families::hy4_common::buckets_charged`]) charges the bucketed census where one
/// was measured for the layout and rank, else the exact-row census (an upper bound).
pub fn reserve_policy_for_rows(
    layout: Option<Layout>,
    gpus: usize,
    rank: usize,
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
    graph_reserve::current_census_for_rows(rank, layout, table, graph_reserve::GraphFamily::Hy4, gpus, decode_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_card_census_resolves_soft_and_hard_caps() {
        for (layout, rank, w1, soft, hard) in [
            (Layout::SingleSpark, 0, 966, 1160, 1164),
            (Layout::DualContextSpark, 0, 1436, 1724, 1748),
            (Layout::DualContextSpark, 1, 1446, 1736, 1760),
        ] {
            let measured = graph_reserve::census_working_set(rank, Some(layout), CENSUS).unwrap();
            assert_eq!(measured.w1, w1 << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, measured).unwrap();
            assert_eq!(policy.base_bytes, soft << 20);
            assert_eq!(policy.bytes, hard << 20);
        }
    }

    #[test]
    fn bucketed_census_resolves_where_measured_and_falls_back_to_exact_rows() {
        for (layout, gpus, rank, w1) in [
            (Layout::SingleSpark, 1, 0, 138),
            (Layout::DualContextSpark, 2, 0, 222),
            (Layout::DualContextSpark, 2, 1, 198),
        ] {
            let measured = graph_reserve::census_working_set(rank, Some(layout), BUCKETED_CENSUS).unwrap();
            assert_eq!(measured.w1, w1 << 20);
            let bucketed = reserve_policy_for_rows(Some(layout), gpus, rank, 64, true, true).unwrap();
            let exact = reserve_policy_for_rows(Some(layout), gpus, rank, 64, true, false).unwrap();
            assert!(bucketed.bytes < exact.bytes / 4, "{layout:?} rank {rank}");
            assert_eq!(reserve_policy_for_rows(Some(layout), gpus, rank, 64, false, true).unwrap(), graph_reserve::disabled(rank));
        }
        // No bucketed census for an unmeasured shape: the exact-row charge (an upper bound).
        assert_eq!(reserve_policy_for_rows(None, 1, 0, 64, true, true).unwrap(),
            reserve_policy_for_rows(None, 1, 0, 64, true, false).unwrap());
    }

    #[test]
    fn unsupported_shapes_do_not_borrow_a_census() {
        for (gpus, sparks, attention) in [
            (1, 0, AttentionPlacement::Heads),
            (2, 0, AttentionPlacement::Context),
            (2, 6, AttentionPlacement::Heads),
            (3, 6, AttentionPlacement::Context),
        ] {
            assert_eq!(Layout::resolve(gpus, sparks, attention), None);
        }
        assert_eq!(graph_reserve::census_working_set(0, None, CENSUS), None);
        assert_eq!(graph_reserve::census_working_set(1, Some(Layout::SingleSpark), CENSUS), None);
        assert_eq!(graph_reserve::census_working_set(2, Some(Layout::DualContextSpark), CENSUS), None);
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (gpus, sparks, attention) in [(1, 0, AttentionPlacement::Heads), (2, 6, AttentionPlacement::Heads)] {
                for rank in 0..gpus {
                    let base = reserve_policy(Layout::resolve(gpus, sparks, attention), gpus, rank, true).unwrap().bytes;
                    assert_eq!(base, graph_reserve::envelope_bytes(graph_reserve::GraphFamily::Hy4, gpus, rank));
                    assert_eq!(reserve_policy_for_rows(Layout::resolve(gpus, sparks, attention), gpus, rank, 64, true, false).unwrap().bytes, base);
                    assert_eq!(reserve_policy_for_rows(Layout::resolve(gpus, sparks, attention), gpus, rank, 128, true, false).unwrap().bytes, base * 2);
                }
            }
            for (layout, gpus, rank) in [(Layout::SingleSpark, 1, 0), (Layout::DualContextSpark, 2, 0), (Layout::DualContextSpark, 2, 1)] {
                let base = reserve_policy_for_rows(Some(layout), gpus, rank, 64, true, false).unwrap();
                let wide = reserve_policy_for_rows(Some(layout), gpus, rank, 128, true, false).unwrap();
                assert!(wide.bytes > base.bytes && wide.base_bytes > base.base_bytes);
                assert_eq!(reserve_policy_for_rows(Some(layout), gpus, rank, 128, false, false).unwrap(), graph_reserve::disabled(rank));
            }
        });
    }
}
