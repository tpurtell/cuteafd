//! Ergo rank-local decode graph reserve, shared by the planner and serving.
//!
//! Measured RTX SM120 working sets (#450, dev eea95274c6 after #596, 2026-12-12): full gate
//! cards with the shipping graph policy (`GRAPH_PREWARM=on`, dSpark verify, auto pool) and
//! `GRAPH_TRACE`, padded (`DECODE_GRAPH_BUCKETS=off`) and live (`on`) where the core view
//! has a live route, decode levels C1..C16 over two sweep passes. Prewarm captures every
//! reachable key (layer x row bucket x section); the timed bands captured nothing more.
//! Each rank keeps the maximum over the measured cards and modes: 1x over MXFP4 min, 2x
//! over EXL3 K8 compact max (padded only: its trellis core has no live route) and the
//! original view max (padded and live). The shared working-set policy then charges
//! `W1 + max(20% W1, 100 MB, 2 x step)` plus the single-capture growth headroom, with no
//! family-local margin.

use crate::placement::graph_reserve::{self, Error, Resolved, WorkingSet};

const MIB: u64 = 1 << 20;

/// `w1`: the physical graph arena high water at the end of the card; `step_growth`:
/// the largest one-bucket capture sum (an upper bound on one step's growth);
/// `capture_growth`: the largest single capture.
pub fn working_set(gpus: usize, rank: usize) -> Option<WorkingSet> {
    MEASURED.iter().find(|(g, r, _)| (*g, *r) == (gpus, rank)).map(|(_, _, ws)| *ws)
}

const MEASURED: [(usize, usize, WorkingSet); 3] = [
    // 1x: MXFP4 min padded 174 MiB, live 200 MiB (K8 compact min did not reach Ready).
    (1, 0, WorkingSet { w1: 200 * MIB, step_growth: 36 * MIB, capture_growth: 148_635 }),
    // 2x: K8 compact max padded 262/266 MiB; original max padded 220/218, live 254/254.
    (2, 0, WorkingSet { w1: 262 * MIB, step_growth: 44 * MIB, capture_growth: 2 * MIB }),
    (2, 1, WorkingSet { w1: 266 * MIB, step_growth: 46 * MIB, capture_growth: 196_608 }),
];

/// Exact program manifest digest; the private reserve census records it.
pub fn manifest_fingerprint(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    Some(format!("{:x}", Sha256::digest(bytes)))
}

/// Per-rank reserve policies shared by the planner and serving.
pub fn reserve_policies(gpus: usize, decode_graphs: bool, decode_rows: usize) -> Result<Vec<Resolved>, Error> {
    (0..gpus).map(|rank| reserve_policy_for_rows(gpus, rank, decode_graphs, decode_rows)).collect()
}

/// Ergo decode-graph reserve at `DECODE_ROWS <= 64`; `decode_graphs = false` charges nothing.
pub fn reserve_policy(gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    reserve_policy_for_rows(gpus, rank, decode_graphs, crate::plan::decode_rows::DEFAULT_DECODE_ROWS as usize)
}

/// [`reserve_policy`] for `decode_rows`: `<= 64` charges the measured working set exactly;
/// wider decode (`DECODE_ROWS=128`) scales it by `decode_rows / 64` (2 MiB aligned).
/// Explicit `GPU_GRAPH_RESERVE` totals still apply.
pub fn reserve_policy_for_rows(gpus: usize, rank: usize, decode_graphs: bool, decode_rows: usize)
    -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    let rows = u32::try_from(decode_rows).map_err(|_| Error::Overflow { key: "GPU_GRAPH_RESERVE" })?;
    match working_set(gpus, rank) {
        Some(ws) => graph_reserve::current_working_set(rank, graph_reserve::scale_working_set_for_rows(ws, rows)),
        None => {
            let base = graph_reserve::envelope_bytes(graph_reserve::GraphFamily::Ergo, gpus, rank);
            graph_reserve::current_envelope_bytes(rank, graph_reserve::scale_envelope_for_rows(base, rows))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::graph_reserve::{envelope_bytes, resolve_working_set, GraphFamily};

    #[test]
    fn measured_working_set_charges_the_shared_policy_and_the_envelope_row() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for gpus in [1usize, 2] {
                for rank in 0..gpus {
                    let ws = working_set(gpus, rank).unwrap();
                    assert!(ws.w1 > 0 && ws.w1 % graph_reserve::GRAPH_CHUNK == 0 && ws.capture_growth > 0);
                    let on = reserve_policy(gpus, rank, true).unwrap();
                    assert_eq!(on, resolve_working_set(None, None, None, rank, ws).unwrap());
                    assert_eq!(on.source, "working-set reserve");
                    // The envelope row is the measured hard cap, not a second number.
                    assert_eq!(envelope_bytes(GraphFamily::Ergo, gpus, rank), on.bytes);
                    assert_eq!(reserve_policies(gpus, true, 64).unwrap()[rank], on);
                    assert_eq!(reserve_policy(gpus, rank, false).unwrap(), graph_reserve::disabled(rank));
                    assert_eq!(reserve_policies(gpus, false, 128).unwrap()[rank], graph_reserve::disabled(rank));
                    let wide = reserve_policy_for_rows(gpus, rank, true, 128).unwrap();
                    assert_eq!(wide, resolve_working_set(None, None, None, rank,
                        graph_reserve::scale_working_set_for_rows(ws, 128)).unwrap());
                    assert!(wide.bytes > on.bytes && wide.bytes % graph_reserve::GRAPH_CHUNK == 0);
                }
            }
            assert_eq!(working_set(3, 0), None);
        });
    }
}
