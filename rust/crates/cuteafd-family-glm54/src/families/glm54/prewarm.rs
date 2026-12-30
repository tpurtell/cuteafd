//! Rank-local page table widths from graph-prewarm-from-trace.py. Each entry
//! warms a whole step on all ranks. Graphs remain adaptive, including the
//! shared sections whose key ignores the stride.
use super::{graphs::Pass, tables::{Layout, StepTables}};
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
    #[serde(default)]
    native_mtp: bool,
    native_entries: Option<Vec<NativeEntry>>,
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
pub(super) struct NativeEntry {
    phase: NativePass,
    rows: usize,
    columns: usize,
    replay_hits: u64,
}

#[derive(Deserialize)]
enum NativePass { MtpFirst, MtpReuse, MtpUpdate }

type NativeShape = (Pass, usize, usize);

/// Before a placement has a measured inventory, bootstrap the legal shapes
/// unpinned. A measured list only warms replayed shapes that remain reachable.
pub(super) fn native_plan(legal: Vec<NativeShape>, entries: Option<Vec<NativeEntry>>) -> Vec<NativeShape> {
    let Some(entries) = entries else { return legal };
    let mut out = Vec::new();
    for NativeEntry { phase, rows, columns, replay_hits } in entries {
        let pass = match phase { NativePass::MtpFirst => Pass::First, NativePass::MtpReuse => Pass::Reuse, NativePass::MtpUpdate => Pass::Update };
        let key = (pass, rows, columns);
        if replay_hits != 0 && legal.contains(&key) && !out.contains(&key) { out.push(key); }
    }
    out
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

fn proposal(ranks: usize, placement: Option<(usize, usize)>, native_mtp: bool) -> Result<Option<Proposal>> {
    let list: List = serde_json::from_str(include_str!("prewarm.json"))?;
    ensure!(list.schema_version == 1 && list.family == "glm54", "unknown GLM-5.4 prewarm list");
    Ok(list.layouts.into_iter().find(|p| p.native_mtp == native_mtp && ranks == p.ranks && placement == Some((p.spark_ranks, p.onboard_layers))))
}

pub(super) fn draft_plan(ranks: usize, placement: Option<(usize, usize)>, profile: DraftProfile) -> Result<Vec<DraftKey>> {
    let expected = serde_json::to_value(profile)?;
    let fields = expected.as_object().context("missing draft graph profile")?;
    let entries = proposal(ranks, placement, false)?.into_iter().flat_map(|p| p.drafts)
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

/// Distinct rank-local widths, including the clipped final stride on a split context.
pub(super) fn strides(layout: &Layout, ranks: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(StepTables::stride(layout, ranks, 1)), move |&columns| {
        let next = StepTables::stride(layout, ranks, columns * ranks + 1);
        (next > columns).then_some(next)
    })
}

pub(super) fn plan(layout: &Layout, ranks: usize, placement: Option<(usize, usize)>, native_mtp: bool)
    -> Result<(Vec<(usize, usize)>, Option<Vec<NativeEntry>>, bool)> {
    let (target, native) = proposal(ranks, placement, native_mtp)?.map(|p| (p.entries, p.native_entries)).unwrap_or_default();
    let entries = select(layout, ranks, target);
    if entries.is_empty() && native_mtp {
        // Verify reads the same page table as the first predictor step. Bootstrap
        // both across context lengths until this MTP placement has a target trace.
        tracing::warn!(ranks, ?placement, "GLM-5.4 native MTP has no matching target trace, warming all target strides");
        let buckets = effective_zero_waste_row_buckets(layout.decode_rows);
        let shapes = strides(layout, ranks).flat_map(|columns| buckets.iter().map(move |&rows| (rows, columns))).collect();
        let bootstrap = native.is_none();
        return Ok((shapes, native, bootstrap));
    }
    if entries.is_empty() {
        tracing::warn!(ranks, ?placement, native_mtp, "GLM-5.4 has no matching graph trace, warming minimum target stride");
    }
    Ok((with_baseline(layout, ranks, entries), native, false))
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
        let baseline = plan(&layout, 1, None, false).unwrap().0;
        assert_eq!(plan(&layout, 1, Some((2, 8)), false).unwrap().0, baseline);
        let shapes = plan(&layout, 1, Some((2, 9)), false).unwrap().0;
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
        let baseline = plan(&layout, 1, None, false).unwrap().0;
        let shapes = plan(&layout, 1, Some((4, 0)), false).unwrap().0;
        // #38980 first encountered (16, 256) during packed waves, once.
        // #42545 replayed (1, 256) as the long packed cohort drained.
        let measured = [(8, 128), (4, 128), (16, 128), (32, 128), (64, 256), (64, 128),
            (1, 128), (4, 256), (8, 256), (16, 256), (1, 256)];
        assert_eq!(shapes, [baseline.as_slice(), &measured].concat());
        assert_eq!(plan(&layout, 1, Some((4, 1)), false).unwrap().0, baseline);
        assert_eq!(plan(&layout, 2, Some((4, 0)), false).unwrap().0, plan(&layout, 2, None, false).unwrap().0);
        let cold = Entry { rows: 16, columns: 256, replay_hits: 0, unreplayed_captures: 0 };
        assert!(select(&layout, 1, vec![cold]).is_empty());
    }

    #[test]
    fn tp2_four_sparks_warm_reference_golden_and_long_context_strides() {
        let layout = Layout { history_pages: 2048, context: 131072, topk: 1, decode_rows: 64 };
        let baseline = plan(&layout, 2, None, false).unwrap().0;
        let shapes = plan(&layout, 2, Some((4, 11)), false).unwrap().0;
        // #40198 added (32, 64), (64, 64) and (1, 256) to the #40164 traces.
        let measured = [(8, 64), (4, 64), (1, 128), (16, 64), (32, 64), (64, 128),
            (4, 128), (64, 64), (1, 256), (1, 64), (8, 128)];
        assert_eq!(shapes, [baseline.as_slice(), &measured].concat());
        assert_eq!(plan(&layout, 2, Some((4, 10)), false).unwrap().0, baseline);
        let short = Layout { context: 128 * PAGE_ROWS, ..layout };
        assert_eq!(plan(&short, 2, Some((4, 11)), false).unwrap().0,
            [baseline.as_slice(), &[(8, 64), (4, 64), (16, 64), (32, 64), (64, 64), (1, 64)]].concat());
    }

    #[test]
    fn native_mtp_without_trace_warms_target_verify_through_the_context_cap() {
        let layout = Layout { history_pages: 271, context: 257 * PAGE_ROWS, topk: 2048, decode_rows: 64 };
        for (ranks, placement) in [(1, Some((2, 9))), (2, Some((4, 11)))] {
            let (target, native, bootstrap) = plan(&layout, ranks, placement, true).unwrap();
            assert!(bootstrap && native.is_none());
            let mut expected = std::collections::BTreeSet::new();
            for pages in 1..=257 {
                for rows in effective_zero_waste_row_buckets(layout.decode_rows) {
                    expected.insert((rows, StepTables::stride(&layout, ranks, pages)));
                }
            }
            assert_eq!(target.len(), expected.len());
            assert!(target.iter().all(|key| expected.remove(key)));
        }
    }

    #[test]
    fn native_mtp_inventory_keeps_only_replayed_legal_passes() {
        let entries = serde_json::from_str(r#"[
            {"phase":"MtpUpdate","rows":4,"columns":0,"replay_hits":4},
            {"phase":"MtpFirst","rows":4,"columns":64,"replay_hits":3},
            {"phase":"MtpFirst","rows":4,"columns":128,"replay_hits":2},
            {"phase":"MtpReuse","rows":4,"columns":0,"replay_hits":0}]"#).unwrap();
        let legal = vec![(Pass::First, 4, 64), (Pass::Reuse, 4, 0), (Pass::Update, 4, 0)];
        assert_eq!(native_plan(legal.clone(), None), legal);
        assert_eq!(native_plan(legal, Some(entries)), [(Pass::Update, 4, 0), (Pass::First, 4, 64)]);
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
        assert_eq!(plan(&layout, 2, None, false).unwrap().0, [(1, 32), (4, 32), (7, 32)]);
    }
}
