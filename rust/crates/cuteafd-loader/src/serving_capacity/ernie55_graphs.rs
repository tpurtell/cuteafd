//! Measured ERNIE 5.5 Flash rank-local decode graph working sets and envelope fallback.

use crate::placement::AttentionPlacement;
use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved, WorkingSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErnieGraphLayout {
    OneRtxTwoSparks,
    TwoRtxResident,
}

impl ErnieGraphLayout {
    pub fn resolve(ranks: usize, sparks: usize, attention: AttentionPlacement) -> Option<Self> {
        match (ranks, sparks, attention) {
            (1, 2, AttentionPlacement::Layers) => Some(Self::OneRtxTwoSparks),
            (2, 0, AttentionPlacement::Layers) => Some(Self::TwoRtxResident),
            _ => None,
        }
    }
}

/// Measured K8/FP8/bundled dSpark working-set census across both qualified
/// coordinator topologies (`1x RTX + 2 Sparks`, `2x RTX + 0 Sparks`).
///
/// `TwoRtxResident` (`2x RTX PRO 6000 + 0 Sparks`, full target + dSpark
/// CUDA graphs, `PROFILE=census` + `GRAPH_TRACE`, C1..C16 + `spec_lossless` +
/// `shared_prefix`, 2026-12-03): rank 0 charged `138 MiB` (`144,703,488 B`,
/// 833 execs / 21,785 nodes), rank 1 charged `136 MiB` (`142,606,336 B`,
/// 824 execs / 22,015 nodes), largest single-step capture burst `24 MiB`
/// (`25,165,824 B`), resolving to `234/232 MiB` soft and `282/280 MiB` hard.
///
/// One census for every `DECODE_GRAPH_BUCKETS` mode: live buckets capture the
/// padded walk's own section keys at their bucket rows (only the MLA and
/// FFN-landing sections bind `*_live` twins; HCA, the tail and dSpark capture
/// their exact programs), so they need the padded arena. On the #314 round 2
/// cards (C1..C16, pass 2) off charged 134/132 MiB on max and 90 MiB on min,
/// while on, which then ran HCA, the tail and dSpark eagerly, charged 10/10 and
/// 14 MiB; with those sections graphed, on returns to off's arena.
const CENSUS: &[(ErnieGraphLayout, usize, WorkingSet)] = &[
    (
        ErnieGraphLayout::OneRtxTwoSparks,
        0,
        WorkingSet {
            w1: 84 << 20,
            step_growth: 14 << 20,
            capture_growth: 4 << 20,
        },
    ),
    (
        ErnieGraphLayout::TwoRtxResident,
        0,
        WorkingSet {
            w1: 138 << 20,
            step_growth: 24 << 20,
            capture_growth: 24 << 20,
        },
    ),
    (
        ErnieGraphLayout::TwoRtxResident,
        1,
        WorkingSet {
            w1: 136 << 20,
            step_growth: 24 << 20,
            capture_growth: 24 << 20,
        },
    ),
];

pub fn working_set(layout: Option<ErnieGraphLayout>, rank: usize) -> Option<WorkingSet> {
    graph_reserve::census_working_set(rank, layout, CENSUS)
}

/// Shared graph reserve admission policy. Unmeasured checkpoint views, KV
/// formats, row budgets, or non-speculative modes fall back to `Ernie55Flash`
/// × ranks envelope while preserving explicit `GPU_GRAPH_RESERVE` overrides.
pub fn reserve_policy(
    layout: Option<ErnieGraphLayout>,
    gpus: usize,
    rank: usize,
    decode_graphs: bool,
) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    graph_reserve::current_census(rank, layout, CENSUS, GraphFamily::Ernie55Flash, gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_census_resolves_expected_soft_and_hard_caps() {
        for (layout, rank, w1_mib, step_mib, capture_mib, soft_mib, hard_mib) in [
            (ErnieGraphLayout::OneRtxTwoSparks, 0, 84, 14, 4, 180, 188),
            (ErnieGraphLayout::TwoRtxResident, 0, 138, 24, 24, 234, 282),
            (ErnieGraphLayout::TwoRtxResident, 1, 136, 24, 24, 232, 280),
        ] {
            let ws = working_set(Some(layout), rank).unwrap();
            assert_eq!(ws.w1, w1_mib << 20);
            assert_eq!(ws.step_growth, step_mib << 20);
            assert_eq!(ws.capture_growth, capture_mib << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, ws).unwrap();
            assert_eq!(policy.source, "working-set reserve");
            assert_eq!(policy.base_bytes, soft_mib << 20);
            assert_eq!(policy.bytes, hard_mib << 20);
        }
    }

    #[test]
    fn unmeasured_layouts_fall_back_to_nonzero_family_envelope() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (gpus, sparks) in [(1, 2), (2, 0), (1, 0), (2, 2)] {
                let measured_layout = ErnieGraphLayout::resolve(gpus, sparks, AttentionPlacement::Layers);
                assert!(ErnieGraphLayout::resolve(gpus, sparks, AttentionPlacement::Context).is_none());
                for rank in 0..gpus {
                    let measured = reserve_policy(measured_layout, gpus, rank, true).unwrap();
                    assert!(measured.bytes > 0);
                    let fallback = reserve_policy(None, gpus, rank, true).unwrap();
                    assert_eq!(fallback.source, "family × ranks envelope");
                    let expect_mib = match (gpus, rank) {
                        (1, 0) => 188,
                        (2, 0) => 282,
                        (2, 1) => 280,
                        _ => unreachable!(),
                    };
                    assert_eq!(fallback.bytes, expect_mib << 20);
                    assert_eq!(
                        reserve_policy(measured_layout, gpus, rank, false).unwrap(),
                        graph_reserve::disabled(rank),
                    );
                }
            }
        });
    }
}
