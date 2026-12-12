//! Muse decode prewarm: exact live rows, with a fixed admitted page-table pitch.
//! A layout without its own trace has no startup graphs or pins and charges the
//! family × ranks envelope, so its decode graphs still capture lazily.
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Entry {
    pub rows: usize,
    pub pin: bool,
    /// Physical capture shares, including capture-only siblings, by rank.
    pub capture_bytes: Vec<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Layout {
    pub ranks: usize,
    pub onboard_layers: usize,
    pub provenance: String,
    pub reserve_base_bytes: Vec<u64>,
    pub reserve_extra_bytes: Vec<u64>,
    pub entries: Vec<Entry>,
}

#[derive(Debug, Deserialize)]
struct List {
    schema_version: u32,
    family: String,
    layouts: Vec<Layout>,
}

pub fn layout(ranks: usize, onboard_layers: usize) -> Option<&'static Layout> {
    static LIST: OnceLock<List> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list: List = serde_json::from_str(include_str!("muse_prewarm.json")).expect("Muse prewarm JSON");
        assert_eq!(list.schema_version, 1);
        assert_eq!(list.family, "muse_spark");
        let mut keys = std::collections::HashSet::new();
        for layout in &list.layouts {
            assert!(matches!(layout.ranks, 1 | 2));
            assert!(layout.onboard_layers <= 62);
            assert!(keys.insert((layout.ranks, layout.onboard_layers)), "duplicate Muse capture layout");
            assert_eq!(layout.reserve_base_bytes.len(), layout.ranks);
            assert_eq!(layout.reserve_extra_bytes, vec![2 << 20; layout.ranks]);
            assert!(layout.entries.iter().all(|entry| (1..=64).contains(&entry.rows)
                && entry.capture_bytes.len() == layout.ranks));
        }
        list
    });
    list.layouts.iter().find(|layout| layout.ranks == ranks && layout.onboard_layers == onboard_layers)
}

/// Full-card working-set census of the shipping K4-MC original cards (cand
/// acc0704eb6, 2026-11-28, `baseline` + C1/C16 + post-load C1, DFlash2,
/// `GPU_GRAPH_RESERVE=3GiB`, `GRAPH_PREWARM=off`, pressure-only donors, zero
/// evictions): every exact row 1..=64 is live at ~16 MiB/row, so W1 is the
/// full-card charged high-water (the Hy4 #2803 rule) and capture/step growth
/// is half the observed growth margin.
/// - 1 RTX + 4 Sparks, onboard 0: W1 1,026 MiB, growth 18 MiB -> soft/hard 1,232/1,268 MiB.
/// - 2 RTX + 6 Sparks, onboard 0: W1 948/950 MiB, growth 16/16 MiB -> 1,138/1,170 and 1,140/1,172 MiB.
/// Residual singletons (<= 2 nodes) stay eager by design on both layouts.
const CENSUS: &[((usize, usize), usize, crate::placement::graph_reserve::WorkingSet)] = {
    use crate::placement::graph_reserve::WorkingSet;
    &[
        ((1, 0), 0, WorkingSet { w1: 1026 << 20, step_growth: 18 << 20, capture_growth: 18 << 20 }),
        ((2, 0), 0, WorkingSet { w1: 948 << 20, step_growth: 16 << 20, capture_growth: 16 << 20 }),
        ((2, 0), 1, WorkingSet { w1: 950 << 20, step_growth: 16 << 20, capture_growth: 16 << 20 }),
    ]
};

/// Bucketed decode graphs (`DECODE_GRAPH_BUCKETS=auto|on` resolving on, #649):
/// every section of a non-onboarded layer captures one graph per ladder rung
/// (`[1, 4, 8, 16, 32, 48, 64]`) instead of one per exact row count, so the
/// working set is the rung inventory plus the exact-row head (and onboarded
/// expert) keys. Measured on the K4-MC original cards with DFlash2 (#649
/// claude-muse649-step1b/step2, `baseline`+fidelity+lossless C5 and a C1-C16
/// sweep, two passes, zero evictions), W1 the resident high-water:
/// - 1 RTX + 4 Sparks, onboard 0: W1 121 MiB (exact rows: 1,020 MiB live), largest graph 2 MiB.
/// - 2 RTX + 6 Sparks, onboard 9: W1 200/207 MiB (exact rows: 1,038/1,044 MiB live under
///   the envelope), largest graph 1 MiB.
/// Layouts without a bucketed census charge the exact-row figure, an upper bound.
const BUCKET_CENSUS: &[((usize, usize), usize, crate::placement::graph_reserve::WorkingSet)] = {
    use crate::placement::graph_reserve::WorkingSet;
    &[
        ((1, 0), 0, WorkingSet { w1: 121 << 20, step_growth: 2 << 20, capture_growth: 2 << 20 }),
        ((2, 9), 0, WorkingSet { w1: 200 << 20, step_growth: 1 << 20, capture_growth: 1 << 20 }),
        ((2, 9), 1, WorkingSet { w1: 207 << 20, step_growth: 1 << 20, capture_growth: 1 << 20 }),
    ]
};

/// Widest Muse decode-row cap whose bucket ladder is qualified: the section
/// programs' live twins, the native FP8 decode stage and the non-fused trellis
/// chain all cover `<= 64` rows; wider steps keep exact-row graphs.
pub const BUCKET_MAX_ROWS: u32 = 64;

/// Whether Muse bucketed decode graphs have cleared the #300 qualification
/// (bitwise lossless set, fidelity verdict, graph VRAM and the paired card bar).
/// The engine's resolver and this planner rule read the same flag. Qualified
/// (#649): K4-MC original min and max cards with DFlash2, 10/10 lossless and
/// bitwise off/on parity, identical fidelity, graph VRAM -89%/-83%, matched
/// pairs C1-C16 within 0.981-1.034.
pub const BUCKETS_QUALIFIED: bool = true;

/// Whether a Muse launch runs bucketed decode graphs, planned from the requested
/// mode with the engine's rules (`muse_spark::live_rows::resolve`): `off` keeps
/// exact rows; `auto` buckets a qualified family when decode graphs are on with a
/// non-zero graph reserve on some of the `ranks` coordinator GPUs, the row cap
/// is within [`BUCKET_MAX_ROWS`] and the full layers are not BMS pages; `on` with
/// any of those unmet fails closed here, as at engine startup. This plan reads no
/// program package: serve admission then resolves the engine's rule on the
/// package's `*_live` twins and route edges (daemon `muse_spark::live_rows::
/// admitted_buckets`, #693), so an `auto` launch that falls back to exact rows
/// charges the exact-row census it runs.
pub fn buckets(mode: super::decode_graph_buckets::BucketsMode, decode_graphs: bool, decode_rows: u32,
    full: cuteafd_core::GqaRowServingLayout, ranks: usize) -> Result<bool, String> {
    use super::decode_graph_buckets::BucketsMode;
    if mode == BucketsMode::Off { return Ok(false); }
    // The engine sees no graph reserve (`DecodeGraphState::NoReserve`) when every
    // rank's resolved reserve is zero: an explicit GPU_GRAPH_RESERVE=0 on any layout.
    let no_reserve = decode_graphs && (0..ranks.max(1)).map(|rank| policy(ranks.max(1), 0, rank, true, false)
        .map(|policy| policy.bytes == 0)).collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Muse graph reserve: {error}"))?.into_iter().all(|zero| zero);
    let ineligible = if !decode_graphs { Some("requires --decode-graphs true".to_owned()) }
        else if no_reserve { Some("requires a non-zero GPU_GRAPH_RESERVE".to_owned()) }
        else if !(1..=BUCKET_MAX_ROWS).contains(&decode_rows) {
            Some(format!("DECODE_ROWS={decode_rows} is above the qualified {BUCKET_MAX_ROWS}-row ladder"))
        } else if full.bms_layout().is_some() { Some(format!("BMS full pages ({}) stay exact-row", full.label())) }
        else { None };
    match (mode, ineligible) {
        (BucketsMode::Off, _) => Ok(false),
        (BucketsMode::Auto, ineligible) => Ok(BUCKETS_QUALIFIED && ineligible.is_none()),
        (BucketsMode::On, Some(reason)) => Err(format!("Muse DECODE_GRAPH_BUCKETS=on: {reason}")),
        (BucketsMode::On, None) => Ok(true),
    }
}

/// The measured working set (the bucketed census when `buckets`), else the
/// traced layout's arena plus the shared extra, else the Muse × ranks envelope;
/// `decode_graphs = false` charges nothing.
pub fn policy(ranks: usize, onboard_layers: usize, rank: usize, decode_graphs: bool, buckets: bool)
    -> Result<crate::placement::graph_reserve::Resolved, crate::placement::graph_reserve::Error> {
    use crate::placement::graph_reserve::{self, GraphFamily};
    if !decode_graphs { return Ok(graph_reserve::disabled(rank)); }
    let bucketed = buckets.then(|| graph_reserve::census_working_set(rank, Some((ranks, onboard_layers)), BUCKET_CENSUS))
        .flatten();
    if let Some(measured) = bucketed.or_else(|| graph_reserve::census_working_set(rank, Some((ranks, onboard_layers)), CENSUS)) {
        return graph_reserve::current_working_set(rank, measured);
    }
    match layout(ranks, onboard_layers) {
        Some(layout) => graph_reserve::current(rank, false, layout.reserve_base_bytes[rank], layout.reserve_extra_bytes[rank]),
        None => graph_reserve::current_envelope(GraphFamily::Muse, ranks, rank),
    }
}

pub fn selected<'a>(layout: &'a Layout, bases: &[u64]) -> Vec<&'a Entry> {
    let pins = layout.entries.iter().map(|entry| entry.pin).collect::<Vec<_>>();
    crate::placement::graph_reserve::prewarm_selection(&pins, bases, |indices, bases| {
        bases.iter().enumerate().all(|(rank, &base)| {
            let sum = indices.iter().try_fold(0u64, |sum, &i|
                sum.checked_add(layout.entries[i].capture_bytes[rank]));
            sum.is_some_and(|bytes| bytes.next_multiple_of(2 << 20) <= base)
        })
    }).into_iter().map(|i| &layout.entries[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_without_trace_charges_the_envelope_and_off_charges_nothing() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (ranks, onboard) in [(1, 5), (2, 2), (2, 62)] {
                for rank in 0..ranks {
                    let charged = policy(ranks, onboard, rank, true, false).unwrap();
                    assert_eq!(charged.bytes, crate::placement::graph_reserve::envelope_bytes(
                        crate::placement::graph_reserve::GraphFamily::Muse, ranks, rank));
                    assert_eq!(policy(ranks, onboard, rank, false, false).unwrap().bytes, 0);
                }
            }
            assert_eq!(policy(1, 2, 0, true, false).unwrap().bytes, 1_559_061_760);
            // Bucketed census (#649): the measured rung inventory, far below the exact rows.
            for (ranks, onboard, rank) in [(1, 0, 0), (2, 9, 0), (2, 9, 1)] {
                let bucketed = policy(ranks, onboard, rank, true, true).unwrap();
                let exact = policy(ranks, onboard, rank, true, false).unwrap();
                assert!(bucketed.bytes < exact.bytes / 2 && bucketed.bytes > 200 << 20, "{ranks}/{onboard}/{rank}");
            }
            // Without a bucketed census the exact figure is charged.
            assert_eq!(policy(2, 0, 0, true, true).unwrap().bytes, policy(2, 0, 0, true, false).unwrap().bytes);
            // Census layouts charge their measured working set before any trace base.
            for (ranks, onboard, rank, soft, hard) in [(1, 0, 0, 1232, 1268), (2, 0, 0, 1138, 1170), (2, 0, 1, 1140, 1172)] {
                let charged = policy(ranks, onboard, rank, true, false).unwrap();
                assert_eq!((charged.base_bytes, charged.bytes), (soft << 20, hard << 20), "{ranks}x onboard {onboard} rank {rank}");
                assert!(layout(ranks, onboard).is_none_or(|layout| layout.reserve_base_bytes[rank] + (2 << 20) > charged.base_bytes));
            }
        });
    }

    #[test]
    fn untraced_layout_borrows_no_inventory_and_pins_nothing() {
        // This family had no startup graphs before this implementation.
        assert!(layout(3, 0).is_none());
        for ranks in [1, 2] {
            for onboard_layers in [0, 2, 62] {
                if let Some(layout) = layout(ranks, onboard_layers) {
                    assert_eq!(layout.reserve_base_bytes.len(), ranks);
                } else {
                    assert!(layout(ranks, onboard_layers).is_none());
                }
            }
        }
    }

    #[test]
    fn measured_min_inventory_prices_only_its_own_rows_and_pins() {
        let list = layout(1, 2).expect("measured 1 RTX/onboard 2 inventory");
        assert_eq!(list.entries.len(), 55);
        assert_eq!(list.entries.iter().filter(|entry| entry.pin).map(|entry| entry.rows)
            .collect::<Vec<_>>(), [56]);
        assert_eq!(list.reserve_base_bytes, [1_056_964_608]);
        let sum = list.entries.iter().map(|entry| entry.capture_bytes[0]).sum::<u64>();
        assert_eq!(sum.next_multiple_of(2 << 20), list.reserve_base_bytes[0]);
        assert_eq!(selected(list, &list.reserve_base_bytes).len(), list.entries.len());
        assert!(list.entries.iter().any(|entry| entry.rows == 1));
        assert!(layout(2, 2).is_none(), "untraced TP2 cannot inherit min inventory");
    }

    #[test]
    fn measured_max_inventory_is_rank_local_and_does_not_seed_onboarded_layouts() {
        let list = layout(2, 0).expect("measured 2 RTX/onboard 0 inventory");
        assert_eq!(list.entries.len(), 53);
        assert!(list.entries.iter().all(|entry| !entry.pin));
        assert_eq!(list.reserve_base_bytes, [1_287_651_328, 1_302_331_392]);
        for rank in 0..2 {
            let sum = list.entries.iter().map(|entry| entry.capture_bytes[rank]).sum::<u64>();
            assert_eq!(sum.next_multiple_of(2 << 20), list.reserve_base_bytes[rank]);
        }
        assert_eq!(selected(list, &list.reserve_base_bytes).len(), list.entries.len());
        assert!(list.entries.iter().any(|entry| entry.rows == 1));
        assert!(layout(2, 2).is_none());
    }

    #[test]
    fn smaller_base_fits_pins_as_a_set_then_a_heat_ordered_prefix() {
        let list = Layout { ranks: 1, onboard_layers: 2, provenance: "fixture".into(),
            reserve_base_bytes: vec![8 << 20], reserve_extra_bytes: vec![2 << 20],
            entries: vec![Entry { rows: 1, pin: true, capture_bytes: vec![2 << 20] },
                Entry { rows: 4, pin: false, capture_bytes: vec![4 << 20] },
                Entry { rows: 8, pin: false, capture_bytes: vec![1 << 20] }] };
        assert!(selected(&list, &[0]).is_empty());
        assert_eq!(selected(&list, &[4 << 20]).iter().map(|e| e.rows).collect::<Vec<_>>(), [1]);
        assert_eq!(selected(&list, &[6 << 20]).iter().map(|e| e.rows).collect::<Vec<_>>(), [1, 4]);
    }
}
