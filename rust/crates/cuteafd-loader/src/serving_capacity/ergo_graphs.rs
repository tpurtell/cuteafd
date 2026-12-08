//! Provisional Ergo rank-local decode graph planning envelopes and shared policy lookup.
//!
//! No hardware RTX trace census exists yet for Ergo's 64-layer hybrid GQA+MoE
//! graph working set; until hardware `W1` traces are collected and replaced here,
//! `PROVISIONAL_1X` and `PROVISIONAL_2X` hold explicit 2 MiB-aligned conservative
//! pre-census planning envelopes rather than borrowing another family's envelope.

use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved};

const MIB: u64 = 1 << 20;
const BASE_DECODE_ROWS: usize = crate::plan::decode_rows::DEFAULT_DECODE_ROWS as usize;

/// Conservative provisional 1x RTX decode-graph envelope (`1.5 GiB`) before
/// Ergo hardware `W1` trace census.
pub const PROVISIONAL_1X: [u64; 1] = [1536 * MIB];

/// Conservative provisional 2x RTX decode-graph envelope (`1.75 GiB` per rank)
/// before Ergo hardware `W1` trace census.
pub const PROVISIONAL_2X: [u64; 2] = [1792 * MIB, 1792 * MIB];

/// Shared decode-graph reserve policy for Ergo at `DECODE_ROWS <= 64`.
/// `decode_graphs = false` charges nothing (`graph_reserve::disabled(rank)`).
pub fn reserve_policy(gpus: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    reserve_policy_for_rows(gpus, rank, decode_graphs, BASE_DECODE_ROWS)
}

/// [`reserve_policy`] scaled for `decode_rows`: `<= 64` keeps the exact
/// `GraphFamily::Ergo` provisional envelope untouched; `> 64` scales the base
/// envelope proportionally by `decode_rows / 64` rounded up to 2 MiB chunks so
/// wide decode (`DECODE_ROWS=128`) never silently reuses `m64` residency while
/// still honoring explicit `GPU_GRAPH_RESERVE*` overrides.
pub fn reserve_policy_for_rows(
    gpus: usize,
    rank: usize,
    decode_graphs: bool,
    decode_rows: usize,
) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    if decode_rows <= BASE_DECODE_ROWS {
        return graph_reserve::current_envelope(GraphFamily::Ergo, gpus, rank);
    }
    let base = graph_reserve::envelope_bytes(GraphFamily::Ergo, gpus, rank);
    let raw = (u128::from(base) * u128::from(decode_rows as u64))
        .div_ceil(u128::from(BASE_DECODE_ROWS as u64));
    let scaled = u64::try_from(raw)
        .ok()
        .and_then(|bytes| bytes.checked_next_multiple_of(graph_reserve::GRAPH_CHUNK))
        .ok_or(Error::Overflow { key: "GPU_GRAPH_RESERVE" })?;
    graph_reserve::current_envelope_bytes(rank, scaled)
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
                        reserve_policy_for_rows(gpus, rank, true, 64).unwrap(),
                        on,
                    );
                    assert_eq!(
                        reserve_policy(gpus, rank, false).unwrap(),
                        graph_reserve::disabled(rank),
                    );
                    assert_eq!(
                        reserve_policy_for_rows(gpus, rank, false, 128).unwrap(),
                        graph_reserve::disabled(rank),
                    );
                    let wide = reserve_policy_for_rows(gpus, rank, true, 128).unwrap();
                    assert_eq!(wide.bytes, expected[rank] * 2);
                    assert_eq!(wide.bytes % graph_reserve::GRAPH_CHUNK, 0);
                    assert_eq!(wide.source, "family × ranks envelope");
                }
            }
        });
    }
}
