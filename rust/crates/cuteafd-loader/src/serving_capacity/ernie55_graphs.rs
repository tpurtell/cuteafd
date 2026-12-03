//! Measured ERNIE 5.5 Flash rank-local decode graph working sets and envelope fallback.

use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved, WorkingSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErnieGraphLayout {
    OneRtxTwoSparks,
    TwoRtxResident,
}

impl ErnieGraphLayout {
    pub fn resolve(ranks: usize, sparks: usize) -> Option<Self> {
        match (ranks, sparks) {
            (1, 2) => Some(Self::OneRtxTwoSparks),
            (2, 0) => Some(Self::TwoRtxResident),
            _ => None,
        }
    }
}

/// Measured C-stage K8/FP8/bundled dSpark C1 working-set census across both
/// qualified coordinator topologies (`1x RTX + 2 Sparks`, `2x RTX + 0 Sparks`).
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
            w1: 84 << 20,
            step_growth: 14 << 20,
            capture_growth: 2 << 20,
        },
    ),
    (
        ErnieGraphLayout::TwoRtxResident,
        1,
        WorkingSet {
            w1: 84 << 20,
            step_growth: 14 << 20,
            capture_growth: 2 << 20,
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
        for (layout, rank, capture_mib, hard_mib) in [
            (ErnieGraphLayout::OneRtxTwoSparks, 0, 4, 188),
            (ErnieGraphLayout::TwoRtxResident, 0, 2, 184),
            (ErnieGraphLayout::TwoRtxResident, 1, 2, 184),
        ] {
            let ws = working_set(Some(layout), rank).unwrap();
            assert_eq!(ws.w1, 84 << 20);
            assert_eq!(ws.step_growth, 14 << 20);
            assert_eq!(ws.capture_growth, capture_mib << 20);
            let policy = graph_reserve::resolve_working_set(None, None, None, rank, ws).unwrap();
            assert_eq!(policy.source, "working-set reserve");
            assert_eq!(policy.base_bytes, 180 << 20);
            assert_eq!(policy.bytes, hard_mib << 20);
        }
    }

    #[test]
    fn unmeasured_layouts_fall_back_to_nonzero_family_envelope() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (gpus, sparks) in [(1, 2), (2, 0), (1, 0), (2, 2)] {
                let measured_layout = ErnieGraphLayout::resolve(gpus, sparks);
                for rank in 0..gpus {
                    let measured = reserve_policy(measured_layout, gpus, rank, true).unwrap();
                    assert!(measured.bytes > 0);
                    let fallback = reserve_policy(None, gpus, rank, true).unwrap();
                    assert_eq!(fallback.source, "family × ranks envelope");
                    assert_eq!(fallback.bytes, if gpus == 1 { 188 << 20 } else { 184 << 20 });
                    assert_eq!(
                        reserve_policy(measured_layout, gpus, rank, false).unwrap(),
                        graph_reserve::disabled(rank),
                    );
                }
            }
        });
    }
}
