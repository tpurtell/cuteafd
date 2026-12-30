//! Rank-local page table widths from graph-prewarm-from-trace.py. Each entry
//! warms a whole step on all ranks. Graphs remain adaptive, including the
//! shared sections whose key ignores the stride.
use super::tables::{Layout, StepTables};
use crate::shared::{decode_graph::sections::warm_with_retry, speculation::dflash::{DraftKey, DraftProfile}};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets;
use serde::Deserialize;

#[derive(Deserialize)]
struct List {
    schema_version: usize,
    family: String,
    layouts: Vec<Proposal>,
}

#[derive(Deserialize)]
struct Proposal {
    ranks: usize,
    spark_ranks: usize,
    onboard_layers: usize,
    entries: Vec<Entry>,
    // The generator emits profiles only for measured draft replays on this layout.
    #[serde(default)]
    drafts: Vec<DraftProposal>,
}

#[derive(Deserialize)]
struct DraftProposal {
    profile: serde_json::Value,
    entries: Vec<DraftEntry>,
}

#[derive(Deserialize)]
struct DraftEntry {
    sequences: usize,
    bound: usize,
    replay_hits: u64,
}

#[derive(Deserialize)]
struct Entry {
    rows: usize,
    columns: usize,
    replay_hits: u64,
    // A request can grow the arena even if its stride never recurs.
    #[serde(default)]
    unreplayed_captures: u64,
}

fn proposal(ranks: usize, placement: Option<(usize, usize)>) -> Result<Option<Proposal>> {
    let list: List = serde_json::from_str(include_str!("prewarm.json"))?;
    ensure!(list.schema_version == 1 && list.family == "glm54", "unknown GLM-5.4 prewarm list");
    Ok(list.layouts.into_iter().find(|p| ranks == p.ranks && placement == Some((p.spark_ranks, p.onboard_layers))))
}

pub(super) fn draft_plan(ranks: usize, placement: Option<(usize, usize)>, profile: DraftProfile) -> Result<Vec<DraftKey>> {
    let expected = serde_json::to_value(profile)?;
    let fields = expected.as_object().context("missing draft graph profile")?;
    let entries = proposal(ranks, placement)?.into_iter().flat_map(|p| p.drafts)
        .find(|d| fields.iter().all(|(key, value)| d.profile.get(key) == Some(value)));
    let mut keys = Vec::new();
    for entry in entries.into_iter().flat_map(|d| d.entries) {
        if entry.replay_hits > 0 {
            if let Some(key) = profile.warm_key(entry.sequences, entry.bound) {
                if !keys.contains(&key) { keys.push(key); }
            }
        }
    }
    if keys.is_empty() {
        tracing::warn!(ranks, ?placement, ?profile, "GLM-5.4 has no matching draft replay trace, capturing lazily");
    }
    Ok(keys)
}

pub(super) fn plan(layout: &Layout, ranks: usize, placement: Option<(usize, usize)>) -> Result<Vec<(usize, usize)>> {
    let entries = select(layout, ranks, proposal(ranks, placement)?.map(|p| p.entries).unwrap_or_default());
    if entries.is_empty() {
        tracing::warn!(ranks, ?placement, "GLM-5.4 has no matching graph trace, warming minimum stride only");
    }
    Ok(with_baseline(layout, ranks, entries))
}

fn with_baseline(layout: &Layout, ranks: usize, entries: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // A trace can miss short requests or entire row buckets. Warm those first.
    let columns = StepTables::stride(layout, ranks, 1);
    let mut shapes: Vec<_> = effective_zero_waste_row_buckets(layout.decode_rows)
        .into_iter().map(|rows| (rows, columns)).collect();
    for shape in entries {
        if !shapes.contains(&shape) {
            shapes.push(shape);
        }
    }
    shapes
}

fn select(layout: &Layout, ranks: usize, entries: Vec<Entry>) -> Vec<(usize, usize)> {
    let buckets = effective_zero_waste_row_buckets(layout.decode_rows);
    entries.into_iter().filter_map(|entry| {
        let Entry { rows, columns, replay_hits, unreplayed_captures } = entry;
        // Test a fixed point of the very same rounding and caps as decode.
        // In TP2 the last rank can be one page short at the context cap.
        if (replay_hits == 0 && unreplayed_captures == 0) || !buckets.contains(&rows) || columns == 0 || columns > layout.history_pages
            || StepTables::stride(layout, ranks, columns * ranks) != columns { return None; }
        Some((rows, columns))
    }).collect()
}

/// Warms `plan` with one retry of what was deferred ([`warm_with_retry`]).
pub(super) fn record(plan: Vec<(usize, usize)>, mut warm: impl FnMut(usize, usize) -> Result<bool>) -> Result<()> {
    warm_with_retry(plan, |(rows, columns)| warm(rows, columns), |(rows, columns)| tracing::warn!(rows, columns, "GLM-5.4 graph prewarm incomplete after retry"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;

    #[test]
    fn measured_single_rank_and_deferred_baseline() {
        let layout = Layout { history_pages: 2048, context: 131072, topk: 1, decode_rows: 64 };
        let baseline = plan(&layout, 1, None).unwrap();
        assert_eq!(plan(&layout, 1, Some((2, 8))).unwrap(), baseline);
        let shapes = plan(&layout, 1, Some((2, 9))).unwrap();
        assert_eq!(shapes, [baseline.as_slice(), &[(1, 512), (1, 128), (1, 256)]].concat());
        let mut visited = Vec::new();
        record(shapes.clone(), |rows, columns| {
            visited.push((rows, columns));
            Ok((rows, columns) != (1, 64))
        }).unwrap();
        assert_eq!(visited, [shapes.as_slice(), &[(1, 64)]].concat());
    }

    #[test]
    fn four_sparks_without_onboard_layers_warm_measured_table_readers() {
        let layout = Layout { history_pages: 2048, context: 131072, topk: 1, decode_rows: 64 };
        let baseline = plan(&layout, 1, None).unwrap();
        let shapes = plan(&layout, 1, Some((4, 0))).unwrap();
        // #38980 first encountered (16, 256) during packed waves, once.
        // #42545 replayed (1, 256) as the long packed cohort drained.
        let measured = [(8, 128), (4, 128), (16, 128), (32, 128), (64, 256), (64, 128),
            (1, 128), (4, 256), (8, 256), (16, 256), (1, 256)];
        assert_eq!(shapes, [baseline.as_slice(), &measured].concat());
        assert_eq!(plan(&layout, 1, Some((4, 1))).unwrap(), baseline);
        assert_eq!(plan(&layout, 2, Some((4, 0))).unwrap(), plan(&layout, 2, None).unwrap());
        let cold = Entry { rows: 16, columns: 256, replay_hits: 0, unreplayed_captures: 0 };
        assert!(select(&layout, 1, vec![cold]).is_empty());
    }

    #[test]
    fn tp2_four_sparks_warm_reference_golden_and_long_context_strides() {
        let layout = Layout { history_pages: 2048, context: 131072, topk: 1, decode_rows: 64 };
        let baseline = plan(&layout, 2, None).unwrap();
        let shapes = plan(&layout, 2, Some((4, 11))).unwrap();
        // #40198 added (32, 64), (64, 64) and (1, 256) to the #40164 traces.
        let measured = [(8, 64), (4, 64), (1, 128), (16, 64), (32, 64), (64, 128),
            (4, 128), (64, 64), (1, 256), (1, 64), (8, 128)];
        assert_eq!(shapes, [baseline.as_slice(), &measured].concat());
        assert_eq!(plan(&layout, 2, Some((4, 10))).unwrap(), baseline);
        let short = Layout { context: 128 * PAGE_ROWS, ..layout };
        assert_eq!(plan(&short, 2, Some((4, 11))).unwrap(),
            [baseline.as_slice(), &[(8, 64), (4, 64), (16, 64), (32, 64), (64, 64), (1, 64)]].concat());
    }

    #[test]
    fn clipped_context_and_row_buckets() {
        let layout = Layout { history_pages: 200, context: 257 * PAGE_ROWS, topk: 1, decode_rows: 7 };
        let entry = |rows, columns| Entry { rows, columns, replay_hits: 1, unreplayed_captures: 0 };
        let entries = vec![entry(7, 129), entry(4, 64), entry(2, 64), entry(4, 65), entry(1, 130), entry(1, 32)];
        assert_eq!(select(&layout, 2, entries), [(7, 129), (4, 64), (1, 32)]);
        let partial = select(&layout, 2, vec![entry(7, 129), entry(7, 129), entry(1, 32)]);
        assert_eq!(with_baseline(&layout, 2, partial), [(1, 32), (4, 32), (7, 32), (7, 129)]);
        let capped = Layout { history_pages: 73, ..layout };
        assert_eq!(select(&capped, 1, vec![entry(7, 128), entry(1, 73)]), [(1, 73)]);
        assert_eq!(plan(&layout, 2, None).unwrap(), [(1, 32), (4, 32), (7, 32)]);
    }
}
