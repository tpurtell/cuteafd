//! Provisional Ergo rank-local decode graph planning envelopes and shared policy lookup.
//!
//! No hardware RTX trace census exists yet for Ergo's 64-layer hybrid GQA+MoE
//! graph working set; until hardware `W1` traces are collected and replaced here,
//! `PROVISIONAL_1X` and `PROVISIONAL_2X` hold explicit 2 MiB-aligned conservative
//! pre-census planning envelopes rather than borrowing another family's envelope.

use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved};

const MIB: u64 = 1 << 20;

/// Conservative provisional 1x RTX decode-graph envelope (`1.5 GiB`) before
/// Ergo hardware `W1` trace census.
pub const PROVISIONAL_1X: [u64; 1] = [1536 * MIB];

/// Conservative provisional 2x RTX decode-graph envelope (`1.75 GiB` per rank)
/// before Ergo hardware `W1` trace census.
pub const PROVISIONAL_2X: [u64; 2] = [1792 * MIB, 1792 * MIB];

/// Shared decode-graph reserve policy for Ergo. `decode_graphs = false`
/// charges nothing (`graph_reserve::disabled(rank)`). Enabled ranks resolve
/// `GraphFamily::Ergo` via `graph_reserve::current_envelope` (reading
/// `CUTEAFD_GPU_GRAPH_RESERVE` and related overrides through shared parsing).
pub fn reserve_policy(gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    graph_reserve::current_envelope(GraphFamily::Ergo, gpus, rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provisional_envelope_resolves_nonzero_on_and_zero_off() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (gpus, expected) in [(1usize, &PROVISIONAL_1X[..]), (2usize, &PROVISIONAL_2X[..])] {
                for rank in 0..gpus {
                    let on = reserve_policy(gpus, rank, true).unwrap();
                    assert_eq!(on.bytes, expected[rank]);
                    assert_eq!(on.source, "family × ranks envelope");
                    assert_eq!(
                        reserve_policy(gpus, rank, false).unwrap(),
                        graph_reserve::disabled(rank),
                    );
                }
            }
        });
    }
}
