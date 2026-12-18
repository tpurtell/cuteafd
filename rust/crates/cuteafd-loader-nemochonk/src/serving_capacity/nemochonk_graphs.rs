//! NemoChonk rank-local decode/verify/MTP CUDA graph reserve, shared by the planner and serving.
//!
//! Each topology shape `(coordinator_gpus, has_sparks)` carries per-rank SM120 measured
//! `WorkingSet { w1, step_growth, capture_growth }`, resolved strictly through the shared
//! `graph_reserve::current_working_set` policy (`soft = max(1.2 * W1, W1 + 100 MiB, W1 + 2 * step)`,
//! plus single-capture growth headroom; 2 MiB heap pages; donors activating only at soft cap).
use cuteafd_loader_placement::placement::graph_reserve::{
    self, Error, GraphFamily, Resolved, WorkingSet,
};

const MIB: u64 = 1 << 20;

/// Coarse topology shape for NemoChonk decode-graph working-set lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NemoChonkGraphShape {
    /// 1× RTX coordinator, 0 Sparks (all MoE blocks onboarded, fused GDP+FFN runs).
    Single0Spark,
    /// 1× RTX coordinator + Sparks (hybrid onboarded prefix + Spark MoE suffix).
    SingleSparks,
    /// 2× RTX TP2 coordinator, 0 Sparks (all MoE blocks onboarded TP2).
    Dual0Spark,
    /// 2× RTX TP2 coordinator + Sparks (hybrid onboarded TP2 prefix + Spark MoE suffix).
    DualSparks,
}

impl NemoChonkGraphShape {
    pub const ALL: [Self; 4] = [
        Self::Single0Spark,
        Self::SingleSparks,
        Self::Dual0Spark,
        Self::DualSparks,
    ];

    pub fn resolve(gpus: usize, has_sparks: bool) -> Option<Self> {
        match (gpus, has_sparks) {
            (1, false) => Some(Self::Single0Spark),
            (1, true) => Some(Self::SingleSparks),
            (2, false) => Some(Self::Dual0Spark),
            (2, true) => Some(Self::DualSparks),
            _ => None,
        }
    }

    pub const fn gpus(self) -> usize {
        match self {
            Self::Single0Spark | Self::SingleSparks => 1,
            Self::Dual0Spark | Self::DualSparks => 2,
        }
    }

    pub const fn has_sparks(self) -> bool {
        matches!(self, Self::SingleSparks | Self::DualSparks)
    }
}

/// Per-rank measured SM120 working set for `(shape, rank)`.
pub fn working_set(shape: NemoChonkGraphShape, rank: usize) -> Option<WorkingSet> {
    MEASURED
        .iter()
        .find(|(s, r, _)| (*s, *r) == (shape, rank))
        .map(|(_, _, ws)| *ws)
}

// SM120 RTX PRO 6000 W1 census (2026-12-18, #989, C=16 DECODE_ROWS=64, widths=[64, 128],
// full Decode + exact_row_shape Verify + DraftRecords + DraftStep prewarm with TP2 inter-block
// post_ffn fusion, 0 evictions, 0 steady-state captures):
// - Single0Spark (Nano 1×RTX, 0 Sparks): 940 execs, 49,988 nodes -> W1=214 MiB, max boundary growth=8 MiB (soft=310, hard=326 MiB)
// - SingleSparks (Flash 1×RTX + 2 Sparks): 3,412 execs, 49,804 nodes -> W1=468 MiB, max boundary growth=14 MiB (soft=564, hard=592 MiB)
// - Dual0Spark (Nano 2×RTX, 0 Sparks): r0 3,564 execs / 41,272 nodes -> W1=462 MiB, growth=18 MiB (soft=558, hard=594 MiB);
//   r1 3,660 execs / 43,500 nodes -> W1=478 MiB, growth=20 MiB (soft=574, hard=614 MiB)
// - DualSparks (Flash 2×RTX + 2 Sparks): r0 4,588 execs / 48,362 nodes -> W1=584 MiB, growth=24 MiB (soft=702, hard=750 MiB);
//   r1 4,208 execs / 49,034 nodes -> W1=546 MiB, growth=22 MiB (soft=656, hard=700 MiB)
//
// Note on `capture_growth`: despite the field's single-capture terminology, shared device pressure
// accounting (`shared::decode_graph::device::DeviceCache::apply_soft_pressure`) feeds the full
// settled step-boundary arena delta (`growth` across all rank-local sections captured before the
// EventCycles boundary) into `capture_growth_headroom(growth, 2 MiB)` to compute `soft.margin`.
// Recording `capture_growth = step_growth` (the measured max settled boundary growth rather than an
// isolated single-section delta) ensures `resolve_working_set` seeds `soft.margin` at or above the
// largest settled boundary burst, avoiding soft-cap shrink warnings and evictions during prewarm or
// lazy capture (same shared-accounting convention as `step5_graphs` and `muse_graphs`).
const MEASURED: [(NemoChonkGraphShape, usize, WorkingSet); 6] = [
    (
        NemoChonkGraphShape::Single0Spark,
        0,
        WorkingSet { w1: 214 * MIB, step_growth: 8 * MIB, capture_growth: 8 * MIB },
    ),
    (
        NemoChonkGraphShape::SingleSparks,
        0,
        WorkingSet { w1: 468 * MIB, step_growth: 14 * MIB, capture_growth: 14 * MIB },
    ),
    (
        NemoChonkGraphShape::Dual0Spark,
        0,
        WorkingSet { w1: 462 * MIB, step_growth: 18 * MIB, capture_growth: 18 * MIB },
    ),
    (
        NemoChonkGraphShape::Dual0Spark,
        1,
        WorkingSet { w1: 478 * MIB, step_growth: 20 * MIB, capture_growth: 20 * MIB },
    ),
    (
        NemoChonkGraphShape::DualSparks,
        0,
        WorkingSet { w1: 584 * MIB, step_growth: 24 * MIB, capture_growth: 24 * MIB },
    ),
    (
        NemoChonkGraphShape::DualSparks,
        1,
        WorkingSet { w1: 546 * MIB, step_growth: 22 * MIB, capture_growth: 22 * MIB },
    ),
];

/// Per-rank reserve policies shared verbatim by `cuteafd plan` and runtime startup.
pub fn reserve_policies(
    gpus: usize,
    has_sparks: bool,
    decode_graphs: bool,
    decode_rows: usize,
) -> Result<Vec<Resolved>, Error> {
    (0..gpus)
        .map(|rank| reserve_policy_for_rows(gpus, has_sparks, rank, decode_graphs, decode_rows))
        .collect()
}

/// NemoChonk decode-graph reserve at `DECODE_ROWS <= 64`; `decode_graphs = false` charges nothing.
pub fn reserve_policy(
    gpus: usize,
    has_sparks: bool,
    rank: usize,
    decode_graphs: bool,
) -> Result<Resolved, Error> {
    reserve_policy_for_rows(
        gpus,
        has_sparks,
        rank,
        decode_graphs,
        cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS as usize,
    )
}

/// [`reserve_policy`] for `decode_rows`: `<= 64` charges the measured working set exactly;
/// wider decode (`DECODE_ROWS=128`) scales by `decode_rows / 64` (2 MiB aligned).
pub fn reserve_policy_for_rows(
    gpus: usize,
    has_sparks: bool,
    rank: usize,
    decode_graphs: bool,
    decode_rows: usize,
) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    let rows =
        u32::try_from(decode_rows).map_err(|_| Error::Overflow { key: "GPU_GRAPH_RESERVE" })?;
    match NemoChonkGraphShape::resolve(gpus, has_sparks)
        .and_then(|shape| working_set(shape, rank))
    {
        Some(ws) => graph_reserve::current_working_set(
            rank,
            graph_reserve::scale_working_set_for_rows(ws, rows),
        ),
        None => {
            let base = graph_reserve::envelope_bytes(GraphFamily::NemoChonk, gpus, rank);
            graph_reserve::current_envelope_bytes(
                rank,
                graph_reserve::scale_envelope_for_rows(base, rows),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::placement::graph_reserve::{
        envelope_bytes, resolve_working_set,
    };

    #[test]
    fn measured_working_sets_resolve_through_shared_policy_and_stay_within_envelope() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for shape in NemoChonkGraphShape::ALL {
                let gpus = shape.gpus();
                let sparks = shape.has_sparks();
                for rank in 0..gpus {
                    let ws = working_set(shape, rank).unwrap();
                    assert!(
                        ws.w1 > 0
                            && ws.w1 % graph_reserve::GRAPH_CHUNK == 0
                            && ws.capture_growth > 0
                    );
                    let on = reserve_policy(gpus, sparks, rank, true).unwrap();
                    assert_eq!(on, resolve_working_set(None, None, None, rank, ws).unwrap());
                    assert_eq!(on.source, "working-set reserve");
                    assert!(
                        on.bytes <= envelope_bytes(GraphFamily::NemoChonk, gpus, rank),
                        "{shape:?} rank {rank} exceeds envelope"
                    );
                    assert_eq!(reserve_policies(gpus, sparks, true, 64).unwrap()[rank], on);
                    assert_eq!(
                        reserve_policy(gpus, sparks, rank, false).unwrap(),
                        graph_reserve::disabled(rank)
                    );
                    let wide = reserve_policy_for_rows(gpus, sparks, rank, true, 128).unwrap();
                    assert_eq!(
                        wide,
                        resolve_working_set(
                            None,
                            None,
                            None,
                            rank,
                            graph_reserve::scale_working_set_for_rows(ws, 128)
                        )
                        .unwrap()
                    );
                    assert!(wide.bytes > on.bytes && wide.bytes % graph_reserve::GRAPH_CHUNK == 0);
                }
            }
            assert_eq!(NemoChonkGraphShape::resolve(3, false), None);
        });
    }
}
