//! Measured decode-graph reserve policy for LiquidAI LFM3 (`lfm3`).
//!
//! The `WorkingSet`s come from the RTX SM120 graph census of LFM3-1.7B NVFP4
//! (2026-12-06): per TP, the max of the 32K and native-context launches, each of
//! which ran every C1-C16 window and the long multi-sequence waves with no
//! capture after ready. Explicit `CUTEAFD_GPU_GRAPH_RESERVE` overrides them
//! without code changes; `--decode-graphs=false` charges zero.
use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved, WorkingSet};

const MIB: u64 = 1 << 20;

/// Measured working set for `ranks` coordinator GPUs (`1` or `2`).
pub fn working_set(ranks: usize, rank: usize) -> Option<WorkingSet> {
    match (ranks, rank) {
        // TP1 censused monolithic `Target` + `Head` graphs across 4 row buckets `[1, 4, 16, 64]`;
        // it now captures one whole decode step per geometry. Re-census pending.
        (1, 0) => Some(WorkingSet {
            w1: 18 * MIB,
            step_growth: 4 * MIB,
            capture_growth: 4 * MIB,
        }),
        // TP2 censused rank-local `Operator(layer)` + `Ffn(layer)` + `Head` graphs; it now
        // captures one paired whole step per geometry and starting parity. Re-census
        // pending: a pair the bank cannot admit runs both ranks eager.
        (2, 0 | 1) => Some(WorkingSet {
            w1: 30 * MIB,
            step_growth: 8 * MIB,
            capture_growth: 2 * MIB,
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
    fn measured_working_sets_resolve_soft_and_hard_caps_and_zero_when_off() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            // TP1: W1 = 18 MiB, slack = max(20% = 3.6M, 100 MB, 16 MiB) = 100 MB -> ceil2M = 96 MiB
            // soft = 114 MiB, capture headroom = 8 MiB, hard = 122 MiB.
            let tp1 = policy(1, 0, true).unwrap();
            assert_eq!(tp1.source, "working-set reserve");
            assert_eq!(tp1.base_bytes, 114 * MIB);
            assert_eq!(tp1.growth_headroom, Some(8 * MIB));
            assert_eq!(tp1.bytes, 122 * MIB);
            assert_eq!(policy(1, 0, false).unwrap(), graph_reserve::disabled(0));

            // TP2: W1 = 30 MiB, slack = 100 MB -> ceil2M = 96 MiB -> soft = 126 MiB,
            // capture headroom = 4 MiB, hard = 130 MiB.
            for rank in 0..2 {
                let tp2 = policy(2, rank, true).unwrap();
                assert_eq!(tp2.source, "working-set reserve");
                assert_eq!(tp2.base_bytes, 126 * MIB);
                assert_eq!(tp2.growth_headroom, Some(4 * MIB));
                assert_eq!(tp2.bytes, 130 * MIB);
                assert_eq!(policy(2, rank, false).unwrap(), graph_reserve::disabled(rank));
            }
        });
    }
}
