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
// earlier census (K8 MC, FP8 KV, hy4-gr-base and hy4-gr-ab-retry, 2026-11-26)
// had no drafter: decode rows 1..16 only, W1 160/164/158 MiB (short/32K C1 alone
// 32/40/40), capture batches 34/42/40 MiB (observed margin / 2). With DFly2 it
// thrashed (#318 cards: evictions == captures at C8, `eager_soft_room`).
// PROVISIONAL until the DFly2 full-card census: that W1 (about 10 MiB per row)
// times 4 for rows 1..64, with the same growth.
const CENSUS: &[(Layout, usize, WorkingSet)] = &[
    (Layout::SingleSpark, 0, WorkingSet { w1: 640 << 20, step_growth: 34 << 20, capture_growth: 34 << 20 }),
    (Layout::DualContextSpark, 0, WorkingSet { w1: 656 << 20, step_growth: 42 << 20, capture_growth: 42 << 20 }),
    (Layout::DualContextSpark, 1, WorkingSet { w1: 632 << 20, step_growth: 40 << 20, capture_growth: 40 << 20 }),
];

/// The exact census entry, else the Hy4 × ranks envelope; never 0 with graphs on.
/// `decode_graphs = false` yields `graph_reserve::disabled(rank)`.
pub fn reserve_policy(layout: Option<Layout>, gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs { return Ok(graph_reserve::disabled(rank)); }
    graph_reserve::current_census(rank, layout, CENSUS, graph_reserve::GraphFamily::Hy4, gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_card_census_resolves_soft_and_hard_caps() {
        for (layout, rank, w1, soft, hard) in [
            (Layout::SingleSpark, 0, 640, 768, 836),
            (Layout::DualContextSpark, 0, 656, 788, 872),
            (Layout::DualContextSpark, 1, 632, 760, 840),
        ] {
            let measured = graph_reserve::census_working_set(rank, Some(layout), CENSUS).unwrap();
            assert_eq!(measured.w1, w1 << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, measured).unwrap();
            assert_eq!(policy.base_bytes, soft << 20);
            assert_eq!(policy.bytes, hard << 20);
        }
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
                    assert_eq!(reserve_policy(Layout::resolve(gpus, sparks, attention), gpus, rank, true).unwrap().bytes,
                        graph_reserve::envelope_bytes(graph_reserve::GraphFamily::Hy4, gpus, rank));
                }
            }
        });
    }
}
