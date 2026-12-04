//! Provisional bootstrap decode-graph reserve policy for LiquidAI LFM3 (`lfm3`).
//!
//! No LFM3 GPU graph-census trace has been captured yet, so these `WorkingSet`
//! defaults are conservative bootstrap estimates sized for the bucketed rank-local
//! graphs (1..=64 rows quantized via `row_bucket`, 26 layers) under the shared
//! soft-cap graph allocator. Explicit `CUTEAFD_GPU_GRAPH_RESERVE` overrides
//! them cleanly without code changes; `--decode-graphs=false` charges zero.
use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved, WorkingSet};

const MIB: u64 = 1 << 20;

/// Provisional bootstrap working set for `ranks` coordinator GPUs (`1` or `2`).
///
/// Replace these estimates with measured values once the RTX SM120 LFM3
/// `CUTEAFD_GRAPH_CENSUS=1` run is recorded.
pub fn working_set(ranks: usize, rank: usize) -> Option<WorkingSet> {
    match (ranks, rank) {
        // TP1 captures monolithic `Target` + `Head` graphs across 4 row buckets `[1, 4, 16, 64]`.
        (1, 0) => Some(WorkingSet {
            w1: 128 * MIB,
            step_growth: 8 * MIB,
            capture_growth: 4 * MIB,
        }),
        // TP2 captures rank-local `Operator(layer)` (with folded prior `finish_block`) +
        // `Ffn(layer)` + `Head` across both balanced ranks.
        (2, 0 | 1) => Some(WorkingSet {
            w1: 192 * MIB,
            step_growth: 12 * MIB,
            capture_growth: 4 * MIB,
        }),
        _ => None,
    }
}

/// Resolve LFM3's decode-graph reserve policy for `rank` of `ranks` GPUs.
/// `decode_graphs = false` returns `graph_reserve::disabled(rank)` (0 bytes).
/// With `decode_graphs = true`, this never returns 0 unless the operator
/// explicitly sets `CUTEAFD_GPU_GRAPH_RESERVE=0`.
pub fn policy(ranks: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    match working_set(ranks, rank) {
        Some(ws) => graph_reserve::current_working_set(rank, ws),
        None => graph_reserve::current_envelope(GraphFamily::Lfm3, ranks, rank),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_working_sets_resolve_soft_and_hard_caps_and_zero_when_off() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            // TP1: W1 = 128 MiB, slack = max(20% = 25.6M, 100 MB, 16 MiB) = 100 MB -> ceil2M = 96 MiB
            // soft = 224 MiB, capture headroom = 8 MiB, hard = 232 MiB.
            let tp1 = policy(1, 0, true).unwrap();
            assert_eq!(tp1.source, "working-set reserve");
            assert_eq!(tp1.base_bytes, 224 * MIB);
            assert_eq!(tp1.growth_headroom, Some(8 * MIB));
            assert_eq!(tp1.bytes, 232 * MIB);
            assert_eq!(policy(1, 0, false).unwrap(), graph_reserve::disabled(0));

            // TP2: W1 = 192 MiB, slack = 100 MB -> ceil2M = 96 MiB -> soft = 288 MiB, hard = 296 MiB.
            for rank in 0..2 {
                let tp2 = policy(2, rank, true).unwrap();
                assert_eq!(tp2.source, "working-set reserve");
                assert_eq!(tp2.base_bytes, 288 * MIB);
                assert_eq!(tp2.growth_headroom, Some(8 * MIB));
                assert_eq!(tp2.bytes, 296 * MIB);
                assert_eq!(policy(2, rank, false).unwrap(), graph_reserve::disabled(rank));
            }
        });
    }
}
