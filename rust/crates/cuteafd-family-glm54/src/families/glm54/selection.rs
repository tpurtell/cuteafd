//! Writes out which tokens the attention reads (`CUTEAFD_DIAG_SELECTION_DUMP`), for a comparison with the reference.
//!
//! A list is read back from the operands of the attention launch itself, right behind that launch. Recorded are the layers with
//! an indexer, whose lists the layers behind them share, and every layer of the second pass: those take a list that was
//! built in the first pass and has waited since. Files go by logical layer, so the two passes of a looped layer are two files.
use super::{engine::Lists, schedule::{Buf, Heads, Kernel, Op, Schedule, Shape, Table}, tables::StepTables};
use crate::shared::selection_dump::{logical_tokens, Layout, Row, SelectionDump, ENV_DIR};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::{window::PAGE_ROWS, KvBank, LayerPlan, TopK};
use std::{collections::BTreeMap, sync::Arc};

/// A list that is recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    pub logical: usize,
    /// The logical layer whose indexer has selected it.
    pub source: usize,
    /// The list also names rows of the second pass's own window.
    pub second: bool,
    pub indices: Buf,
    pub lengths: Buf,
}

impl Point {
    /// In the second pass a token can be there twice, with the keys and values of either pass: `2 * token` are those of the
    /// first one, `2 * token + 1` those of the window.
    pub fn layout(&self, width: usize) -> Layout { Layout { width, unit_tokens: 1, source: self.source, heads: 1 + u32::from(self.second) } }
}

/// The lists that `list` leaves to be recorded, by the number of the launch that has read them.
pub fn points(plan: &LayerPlan, list: &Schedule) -> Result<BTreeMap<usize, Point>> {
    let mut out = BTreeMap::new();
    for layer in &list.layers {
        let planned = &plan.layers[layer.logical];
        let (source, second) = match (planned.topk, planned.kv) {
            (TopK::Indexer { .. }, _) => (layer.logical, false),
            (TopK::From { logical }, KvBank::Window { .. }) => (logical, true),
            (TopK::From { .. }, KvBank::History { .. }) => continue,
        };
        // Decode on two GPUs attends for the other one's heads first, with the same list.
        let (at, pointers) = layer.front.clone().find_map(|at| match &list.ops[at] {
            Op::Program { kernel: Kernel::Attention | Kernel::LoopAttention | Kernel::Partial(Heads::Own) | Kernel::LoopPartial(Heads::Own), pointers, .. } =>
                Some((at, pointers)),
            _ => None,
        }).with_context(|| format!("GLM-5.4's layer {} has no attention", layer.logical))?;
        let operand = |wanted| pointers.iter().find(|&&(name, _)| name == wanted).map(|&(_, buf)| buf)
            .with_context(|| format!("the attention of GLM-5.4's layer {} has no {wanted}", layer.logical));
        out.insert(at, Point { logical: layer.logical, source, second, indices: operand("indices")?, lengths: operand("lengths")? });
    }
    Ok(out)
}

/// The dump of an engine, and where its launch lists are read.
pub struct Selections {
    pub dump: Arc<SelectionDump>,
    pub decode: BTreeMap<usize, Point>,
    pub prefill: BTreeMap<usize, Point>,
}

impl Selections {
    pub fn new(dump: Arc<SelectionDump>, plan: &LayerPlan, lists: &Lists) -> Result<Self> {
        Ok(Self { dump, decode: points(plan, &lists.decode)?, prefill: points(plan, &lists.prefill)? })
    }
}

/// A graph holds many launches, and nothing can be read between them.
pub fn no_graphs() -> anyhow::Error { anyhow::anyhow!("{ENV_DIR} cannot read the lists of decode steps that run as CUDA graphs: set DECODE_GRAPHS=off") }

/// The operands of an attention launch on one GPU: `width` slots for every row, of which the first `lengths` count.
pub struct Read {
    pub indices: Vec<i32>,
    pub lengths: Vec<i32>,
}

/// How the slots of a step's lists are to be read.
#[derive(Debug, Clone, Copy)]
pub struct Slots {
    pub width: usize,
    /// Pages from this one on belong to the window.
    pub first_window: usize,
    /// Rows of the window that a row of the second pass reads, itself included.
    pub window: usize,
    /// Two GPUs hold every other page each, and the list of a row is what both read together. Otherwise every GPU reads all of it.
    pub shared: bool,
}

/// The lists of the rows whose position `wanted` takes, as tokens. `tables` and `read` are by GPU.
pub fn rows(tables: &[StepTables], read: &[Read], slots: Slots, second: bool, wanted: impl Fn(u64) -> bool) -> Result<Vec<Row>> {
    let first = tables.first().context("a step without tables")?;
    ensure!(tables.len() == read.len(), "lists of {} GPUs for {}", read.len(), tables.len());
    let mut out = Vec::new();
    for shape in &first.sequences {
        for row in shape.first..(shape.first + shape.rows).min(first.live) {
            let position = u64::try_from(first.positions[row])?;
            if !wanted(position) { continue; }
            let of = |gpu: usize| tokens(&tables[gpu], shape, row, &read[gpu], slots, if slots.shared { Some((gpu, tables.len())) } else { None }, second)
                .with_context(|| format!("the list of position {position} on GPU {gpu}"));
            let mut ids = of(0)?;
            for gpu in 1..tables.len() {
                let other = of(gpu)?;
                if slots.shared { ids.extend(other); continue; }
                let sorted = |ids: &[i32]| { let mut ids = ids.to_vec(); ids.sort_unstable(); ids };
                ensure!(sorted(&ids) == sorted(&other), "GPU 0 and GPU {gpu} have selected different tokens for position {position}");
            }
            if slots.shared && second {
                let mut window = ids.iter().filter(|&&id| id % 2 == 1).map(|&id| id as u64 / 2).collect::<Vec<_>>();
                window.sort_unstable();
                let wanted = (position + 1).saturating_sub(slots.window as u64)..=position;
                ensure!(window.iter().copied().eq(wanted.clone()), "the GPUs together read {} rows of the window of position {position}, not each of {wanted:?} once", window.len());
            }
            out.push(Row { position, frontier: i32::try_from(position + 1)?, ids });
        }
    }
    Ok(out)
}

/// The list of one row on one GPU, which with `part` has every so many pages of the sequence.
fn tokens(tables: &StepTables, shape: &Shape, row: usize, read: &Read, slots: Slots, part: Option<(usize, usize)>, second: bool) -> Result<Vec<i32>> {
    let (rank, ranks) = part.unwrap_or((0, 1));
    let length = usize::try_from(read.lengths[row]).ok().filter(|&length| length <= slots.width)
        .with_context(|| format!("a list of {} entries in a row of {}", read.lengths[row], slots.width))?;
    let list = &read.indices[row * slots.width..][..length];
    let own = |table: Table, entries| table_row(table, entries, row - shape.first);
    // A list of the second pass ends with the rows of the window in order. One whose page is on the other GPU keeps its place and is empty.
    let end = usize::try_from(tables.positions[row])? + 1;
    let last = if second && part.is_some() { slots.window.min(end) } else { 0 };
    let (chosen, recent) = list.split_at(length.checked_sub(last).with_context(|| format!("{length} entries, and {last} of them for the window"))?);
    ensure!(chosen.iter().all(|&slot| slot >= 0), "an empty slot among the first {}", chosen.len());
    for (token, &slot) in (end - last..end).zip(recent) {
        let here = own(shape.window, &tables.window_table)[token / PAGE_ROWS % shape.window.width] >= 0;
        ensure!(here || slot < 0, "slot {slot} for row {token} of the window, whose page is on the other GPU");
        ensure!(!here || slot >= 0, "an empty slot for row {token} of the window, whose page is on this GPU");
    }
    let (window, history): (Vec<i32>, Vec<i32>) = list.iter().filter(|&&slot| slot >= 0).partition(|&&slot| slot as usize / PAGE_ROWS >= slots.first_window);
    ensure!(second || window.is_empty(), "{} rows of a window that this layer does not have", window.len());
    // Behind the row's own pages the table of a decode step names the padding page.
    let pages = usize::try_from(tables.cache_lengths[row])?.div_ceil(PAGE_ROWS).min(shape.history.width);
    let history = logical_tokens(&history, &own(shape.history, &tables.page_table)[..pages], PAGE_ROWS)?.into_iter().map(|token| {
        let (page, offset) = (token as usize / PAGE_ROWS, token as usize % PAGE_ROWS);
        ((page * ranks + rank) * PAGE_ROWS + offset) as i32
    });
    if !second { return Ok(history.collect()); }
    let (last, columns) = (usize::try_from(tables.positions[row])? / PAGE_ROWS, shape.window.width);
    // Logical page `p` is in column `p % columns`, and a row reads none behind its own.
    let window = logical_tokens(&window, own(shape.window, &tables.window_table), PAGE_ROWS)?.into_iter().map(|place| {
        let (column, offset) = (place as usize / PAGE_ROWS, place as usize % PAGE_ROWS);
        let page = last.checked_sub((last + columns - column) % columns).with_context(|| format!("window page in column {column} is behind the row"))?;
        Ok((page * PAGE_ROWS + offset) as i32)
    }).collect::<Result<Vec<_>>>()?;
    Ok(history.map(|token| 2 * token).chain(window.into_iter().map(|token| 2 * token + 1)).collect())
}

/// Row `row`'s part of a table.
fn table_row(table: Table, entries: &[i32], row: usize) -> &[i32] { &entries[table.offset + row * table.stride..][..table.width] }

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;
