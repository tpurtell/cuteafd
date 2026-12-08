//! Provisional Ergo rank-local decode graph planning envelopes and shared policy lookup.
//!
//! No hardware RTX trace census exists yet for Ergo's 64-layer hybrid GQA+MoE
//! graph working set; until hardware `W1` traces are collected and replaced here,
//! `PROVISIONAL_1X` and `PROVISIONAL_2X` hold explicit 2 MiB-aligned conservative
//! pre-census planning envelopes rather than borrowing another family's envelope.

use crate::placement::graph_reserve::{self, Error, GraphFamily, Resolved, WorkingSet};
use cuteafd_core::GqaRowServingLayout;

const MIB: u64 = 1 << 20;
const BASE_DECODE_ROWS: usize = crate::plan::decode_rows::DEFAULT_DECODE_ROWS as usize;

/// Conservative provisional 1x RTX decode-graph envelope (`1.5 GiB`) before
/// Ergo hardware `W1` trace census.
pub const PROVISIONAL_1X: [u64; 1] = [1536 * MIB];

/// Conservative provisional 2x RTX decode-graph envelope (`1.75 GiB` per rank)
/// before Ergo hardware `W1` trace census.
pub const PROVISIONAL_2X: [u64; 2] = [1792 * MIB, 1792 * MIB];

/// Immutable scope of a graph working-set census. A fixed pool is an exact
/// extent; None is an automatic pool policy (not a wildcard), requiring
/// qualification across its fitted extents and reachable row/stride keys.
/// One row is admitted only after both reachable graph modes, all eligible
/// intake/embedding placements and card contexts are qualified for this
/// exact shape. A change of selected checkpoint view cannot borrow a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CensusLayout<'a> {
    pub checkpoint: &'a str,
    pub programs: &'a str,
    pub physical_sms: [u32; 2],
    pub gpus: usize,
    pub sparks: usize,
    pub onboard: usize,
    pub full: GqaRowServingLayout,
    pub sliding: GqaRowServingLayout,
    pub decode_rows: u32,
    pub slots: u64,
    pub context: u64,
    pub pool_tokens: Option<u64>,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub prefill_span_rows: u64,
    pub reply_formats: cuteafd_core::spark_reply::SparkReplyFormats,
}

/// No census qualified yet. Ready/shakedown high-water alone is neither
/// the full-card W1 working set nor evidence of capture growth.
/// Add measured rows only with the matched census and qualification report.
const CENSUS: &[(CensusLayout<'static>, usize, WorkingSet)] = &[];

/// Exact full program manifest identity: an unrelated publication change may
/// conservatively cause envelope fallback; never alias measured native code.
pub fn manifest_fingerprint(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    Some(format!("{:x}", Sha256::digest(bytes)))
}

/// Do not add filesystem reads to the provisional path.
pub fn qualified_manifest(path: &std::path::Path) -> Option<String> {
    (!CENSUS.is_empty()).then(|| manifest_fingerprint(path)).flatten()
}

/// A complete rank set is required: do not combine one measured rank with
/// a provisional rank in a TP2 admission. Incomplete, duplicate or zero
/// working sets cannot reclaim any memory.
fn measured(layout: Option<CensusLayout<'_>>, gpus: usize,
    table: &[(CensusLayout<'_>, usize, WorkingSet)]) -> Option<Vec<WorkingSet>> {
    let layout = layout?;
    if layout.gpus != gpus || !(1..=2).contains(&gpus)
        || table.iter().filter(|(key, _, _)| *key == layout).count() != gpus {
        return None;
    }
    let mut rows = Vec::with_capacity(gpus);
    for rank in 0..gpus {
        let mut matches = table.iter().filter(|(key, device, _)| *key == layout && *device == rank);
        let (_, _, ws) = matches.next()?;
        if matches.next().is_some() || ws.w1 == 0 {
            return None;
        }
        rows.push(*ws);
    }
    Some(rows)
}

/// Share the exact ledger policy between planner and serving. Disabled
/// graphs charge zero; the shared override grammar applies to the chosen
/// policy, never to a family-local margin.
pub fn reserve_policies(layout: Option<CensusLayout<'_>>, gpus: usize, decode_graphs: bool, decode_rows: usize)
    -> Result<Vec<Resolved>, Error> {
    if !decode_graphs {
        return Ok((0..gpus).map(graph_reserve::disabled).collect());
    }
    match measured(layout.filter(|key| key.decode_rows as usize == decode_rows), gpus, CENSUS) {
        Some(sets) => sets.into_iter().enumerate()
            .map(|(rank, ws)| graph_reserve::current_working_set(rank, ws)).collect(),
        None => (0..gpus).map(|rank| reserve_policy_for_rows(gpus, rank, true, decode_rows)).collect(),
    }
}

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
    fn census_needs_exact_layout_and_complete_distinct_rank_rows() {
        // Numeric policy fixture, not checkpoint measurement data.
        let key = CensusLayout {
            checkpoint: "unit-test-view", programs: "unit-test-programs", physical_sms: [1, 2],
            gpus: 2, sparks: 4, onboard: 12,
            full: GqaRowServingLayout::Fp8, sliding: GqaRowServingLayout::Fp8,
            decode_rows: 64, slots: 16, context: 32768, pool_tokens: Some(32768),
            prefill_rows: 2048, prefill_waves: 1, prefill_span_rows: 2048,
            reply_formats: cuteafd_core::spark_reply::SparkReplyFormats::default(),
        };
        let a = WorkingSet { w1: 10 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 };
        let b = WorkingSet { w1: 12 << 20, ..a };
        let rows = [(key, 0, a), (key, 1, b)];
        assert_eq!(measured(Some(key), 2, &rows), Some(vec![a, b]));
        assert_eq!(measured(Some(key), 2, &rows[..1]), None);
        assert_eq!(measured(Some(key), 2, &[(key, 0, a), (key, 0, b)]), None);
        assert_eq!(measured(Some(key), 1, &rows), None);
        assert_eq!(measured(Some(key), 2, &[(key, 0, a), (key, 1, b), (key, 2, a)]), None);
        for other in [
            CensusLayout { checkpoint: "other-view", ..key },
            CensusLayout { programs: "other-programs", ..key },
            CensusLayout { physical_sms: [3, 4], ..key },
            CensusLayout { pool_tokens: None, ..key },
            CensusLayout { onboard: 13, ..key },
            CensusLayout { context: 65536, ..key },
            CensusLayout { sparks: 6, ..key },
            CensusLayout { decode_rows: 32, ..key },
        ] {
            assert_eq!(measured(Some(other), 2, &rows), None);
        }
        assert_eq!(measured(Some(key), 2, CENSUS), None);
    }

    #[test]
    fn provisional_envelope_resolves_nonzero_on_and_zero_off() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (gpus, expected) in [(1usize, &PROVISIONAL_1X[..]), (2usize, &PROVISIONAL_2X[..])] {
                for rank in 0..gpus {
                    let on = reserve_policies(None, gpus, true, 64).unwrap()[rank];
                    assert_eq!(on.bytes, expected[rank]);
                    assert_eq!(on.source, "family × ranks envelope");
                    assert_eq!(
                        reserve_policies(None, gpus, false, 64).unwrap()[rank],
                        graph_reserve::disabled(rank),
                    );
                    assert_eq!(reserve_policy_for_rows(gpus, rank, true, 64).unwrap(), on);
                    assert_eq!(reserve_policy_for_rows(gpus, rank, false, 128).unwrap(),
                        graph_reserve::disabled(rank));
                    let wide = reserve_policies(None, gpus, true, 128).unwrap()[rank];
                    assert_eq!(wide, reserve_policy_for_rows(gpus, rank, true, 128).unwrap());
                    assert_eq!(wide.bytes, expected[rank] * 2);
                    assert_eq!(wide.bytes % graph_reserve::GRAPH_CHUNK, 0);
                    assert_eq!(wide.source, "family × ranks envelope");
                    assert_eq!(reserve_policies(None, gpus, false, 128).unwrap()[rank],
                        graph_reserve::disabled(rank));
                }
            }
        });
    }
}
