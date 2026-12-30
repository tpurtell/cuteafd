//! The host tables of one decode step or prefill unit.
use super::{schedule::{Shape, Table}, window::WindowPool};
use crate::shared::peer_split::context::shard_rows;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::{window::PAGE_ROWS, CacheLayout, WindowPages};
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use std::ops::Range;

/// What the tables need to know of a deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// History pages on each GPU. The page after them takes the rows that fill a step up to its bucket, and on two GPUs
    /// those that the other one stores.
    pub history_pages: usize,
    /// Tokens a sequence may have.
    pub context: usize,
    /// Positions an indexer selects.
    pub topk: usize,
    /// Rows of the largest decode step.
    pub decode_rows: usize,
}

impl Layout {
    fn padding_page(&self) -> i32 { self.history_pages as i32 }
    fn padding_slot(&self) -> i64 { (self.history_pages * PAGE_ROWS) as i64 }
    /// The first window page: they follow the history and the padding page in the same buffer.
    pub fn first_window_page(&self) -> usize { self.history_pages + 1 }
}

/// Consecutive rows of one sequence in a step.
pub struct Span<'p> {
    /// Its request slot.
    pub slot: usize,
    /// Its history pages.
    pub pages: &'p [u32],
    pub start: usize,
    pub rows: usize,
    /// The sequence's RoPE positions; without images each is the row itself on all axes.
    pub rope: &'p RopePositions,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepTables {
    /// Rows of the launches; those past `live` are padding.
    pub rows: usize,
    pub live: usize,
    pub positions: Vec<i64>,
    pub rope_positions: Vec<i32>,
    pub history_slots: Vec<i64>,
    pub window_slots: Vec<i64>,
    pub cache_lengths: Vec<i32>,
    pub topk_lengths: Vec<i32>,
    pub page_table: Vec<i32>,
    pub window_table: Vec<i32>,
    /// One launch of the programs that read a page table for each entry: one in a decode step, where every row has
    /// a table of its own, and one per sequence in a prefill unit.
    pub sequences: Vec<Shape>,
}

impl StepTables {
    /// All rows in one launch, for the programs that read no page table.
    pub fn whole(&self) -> Shape {
        Shape { first: 0, rows: self.rows, ..self.sequences[0] }
    }

    /// The rows as GPU `rank` sees them. On two GPUs each stores the rows of every other page, under half the page's id.
    fn push_rows(&mut self, layout: &Layout, ranks: usize, window: Option<&WindowPool>, span: &Span<'_>, rank: usize) -> Result<()> {
        let end = span.start.checked_add(span.rows).context("GLM-5.4 position overflow")?;
        ensure!(span.rows > 0 && end <= layout.context, "GLM-5.4 rows {}..{end} are past the context of {}", span.start, layout.context);
        for position in span.start..end {
            let page = *span.pages.get(position / PAGE_ROWS)
                .with_context(|| format!("GLM-5.4 row {position} has no history page"))? as usize;
            ensure!(page < layout.history_pages * ranks, "GLM-5.4 history page {page} of {}", layout.history_pages * ranks);
            let owner = position / PAGE_ROWS % ranks;
            ensure!(page % ranks == owner, "GLM-5.4 row {position} belongs on GPU {owner}, and its page {page} does not");
            let row = i32::try_from(position)?;
            self.positions.push(position as i64);
            self.rope_positions.extend(span.rope.at(position)?);
            self.history_slots.push(if owner == rank { (page / ranks * PAGE_ROWS + position % PAGE_ROWS) as i64 } else { layout.padding_slot() });
            let slot = window.map(|pool| pool.slot(span.slot, rank, position)).transpose()?.flatten();
            self.window_slots.push(slot.unwrap_or(layout.padding_slot()));
            self.cache_lengths.push(if ranks == 1 { row + 1 } else { shard_rows(position + 1, PAGE_ROWS, rank) as i32 });
            // On two GPUs the merge of both selections writes them.
            self.topk_lengths.push((row + 1).min(layout.topk as i32));
        }
        self.rows += span.rows;
        self.live = self.rows;
        Ok(())
    }

    /// A decode or verify step on GPU `rank`, filled up to `bucket` rows. The caller has reserved the window rows.
    pub fn decode(layout: &Layout, window: &WindowPool, spans: &[Span<'_>], bucket: usize, rank: usize) -> Result<Self> {
        Self::step(layout, window.geometry(), Some(window), spans, bucket, rank)
    }

    /// The native predictor reads only history. Its provisional rows can cross a page boundary
    /// before verify reserves target windows, or follow a prefill whose old windows have retired.
    pub(super) fn mtp(layout: &Layout, geometry: WindowPages, spans: &[Span<'_>], bucket: usize, rank: usize) -> Result<Self> {
        Self::step(layout, geometry, None, spans, bucket, rank)
    }

    /// Updating the predictor's KV and index banks is a scatter. Avoid expanding
    /// and uploading the entire history once per row of a long prompt.
    pub(super) fn mtp_update(layout: &Layout, geometry: WindowPages, spans: &[Span<'_>], bucket: usize, rank: usize) -> Result<Self> {
        ensure!(rank < geometry.ranks, "invalid native MTP rank");
        let mut out = Self::default();
        for span in spans { out.push_rows(layout, geometry.ranks, None, span, rank)?; }
        ensure!((1..=bucket).contains(&out.live) && bucket <= layout.decode_rows, "invalid native MTP update bucket");
        out.rows = bucket;
        out.sequences = Self::extents(layout, &geometry, bucket, 0).sequences;
        out.rope_positions.resize(3 * bucket, 0);
        out.history_slots.resize(bucket, layout.padding_slot());
        Ok(out)
    }

    fn step(layout: &Layout, geometry: WindowPages, window: Option<&WindowPool>, spans: &[Span<'_>], bucket: usize, rank: usize) -> Result<Self> {
        let ranks = geometry.ranks;
        ensure!(rank < ranks, "GLM-5.4 runs on {ranks} GPUs, not on GPU {rank}");
        let mut out = Self::default();
        for span in spans { out.push_rows(layout, ranks, window, span, rank)?; }
        ensure!((1..=bucket).contains(&out.live) && bucket <= layout.decode_rows,
            "GLM-5.4 decode step of {} rows in a bucket of {bucket}", out.live);
        let needed = spans.iter().map(|span| (span.start + span.rows).div_ceil(PAGE_ROWS)).max().unwrap_or(1);
        let stride = Self::stride(layout, ranks, needed);
        // The same for every step of a deployment, so it is no part of a graph's key.
        let columns = geometry.table_width(layout.decode_rows);
        out.page_table = vec![layout.padding_page(); bucket * stride];
        out.window_table = vec![-1; bucket * columns];
        let mut row = 0;
        for span in spans {
            let pages = span.pages[..(span.start + span.rows).div_ceil(PAGE_ROWS)].iter().skip(rank).step_by(ranks);
            let mut columns_of = vec![-1; columns];
            if let Some(pool) = window { pool.fill_table(span.slot, rank, &mut columns_of)?; }
            for _ in 0..span.rows {
                for (to, &page) in out.page_table[row * stride..].iter_mut().zip(pages.clone()) { *to = i32::try_from(page as usize / ranks)?; }
                out.window_table[row * columns..][..columns].copy_from_slice(&columns_of);
                row += 1;
            }
        }
        let live = out.live;
        out.positions.resize(bucket, 0);
        out.rope_positions.resize(3 * bucket, 0);
        out.history_slots.resize(bucket, layout.padding_slot());
        out.window_slots.resize(bucket, layout.padding_slot());
        out.cache_lengths.resize(bucket, 0);
        out.topk_lengths.resize(bucket, 0);
        let extents = Self::extents(layout, &geometry, bucket, stride);
        Self { rows: extents.rows, live, sequences: extents.sequences, ..out }.checked()
    }

    /// The extents of a decode step whose page table has `stride` columns, without any contents: what a graph depends on.
    pub fn extents(layout: &Layout, window: &WindowPages, bucket: usize, stride: usize) -> Self {
        let columns = window.table_width(layout.decode_rows);
        Self { rows: bucket, sequences: vec![Shape { first: 0, rows: bucket, history: Table { offset: 0, width: stride, stride },
            window: Table { offset: 0, width: columns, stride: columns } }], ..Self::default() }
    }

    /// Columns of the page table of a decode step whose longest sequence has `pages` pages with its new rows.
    pub fn stride(layout: &Layout, ranks: usize, pages: usize) -> usize {
        // A GPU's own pages stand side by side.
        decode_page_stride(pages, layout.history_pages * ranks, layout.context.div_ceil(PAGE_ROWS)).div_ceil(ranks)
    }

    /// A prefill unit on one GPU: rows of one sequence, or of several short prompts one after the other.
    pub fn prefill(layout: &Layout, window: &WindowPool, spans: &[Span<'_>]) -> Result<Self> {
        let mut out = Self::default();
        ensure!(window.geometry().ranks == 1, "GLM-5.4 on two GPUs gathers its prefill units");
        ensure!(!spans.is_empty(), "GLM-5.4 prefill unit without rows");
        for span in spans {
            let first = out.rows;
            out.push_rows(layout, 1, Some(window), span, 0)?;
            let pages = &span.pages[..(span.start + span.rows).div_ceil(PAGE_ROWS)];
            let history = Table { offset: out.page_table.len(), width: pages.len(), stride: 0 };
            for &page in pages { out.page_table.push(i32::try_from(page)?); }
            let columns = window.geometry().table_width(span.rows);
            let table = Table { offset: out.window_table.len(), width: columns, stride: 0 };
            out.window_table.resize(table.offset + columns, -1);
            window.fill_table(span.slot, 0, &mut out.window_table[table.offset..])?;
            out.sequences.push(Shape { first, rows: span.rows, history, window: table });
        }
        out.checked()
    }

    /// Refuses tables that a kernel would misread, before any launch of the step.
    fn checked(self) -> Result<Self> {
        for shape in &self.sequences {
            shape.history.check("page", shape.rows, self.page_table.len())?;
            shape.window.check("window", shape.rows, self.window_table.len())?;
        }
        Ok(self)
    }

    /// The part of the rows that belongs to sequence `n` of the step.
    pub fn sequence_rows(&self, n: usize) -> Range<usize> {
        self.sequences[n].first..self.sequences[n].first + self.sequences[n].rows
    }
}

/// A copy between the staging buffer and a GPU's own pages, in bytes from the start of either bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub from: usize,
    pub to: usize,
    pub bytes: usize,
}

/// A prefill unit on two GPUs. At every layer each GPU first copies all pages the unit reads, its own and the other's,
/// into a staging buffer, at their logical places. There the programs of one GPU run, with the same tables on both.
/// Then each stores the unit's rows that lie on its own pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gathered {
    pub tables: StepTables,
    /// Page `n` of GPU `g`'s list goes to place `2 * n + g`. A packed unit lists each member
    /// through its last row. A long prompt shares a complete list across all its units.
    pub history: [Vec<i32>; 2],
    /// How many of them lie in front of the unit as a whole, and how many have rows in front of its end.
    before: [usize; 2],
    within: [usize; 2],
    /// By owner: the window pages in front of the unit that it still reads. They go to every other place, too.
    pub window: [Vec<i32>; 2],
    window_places: [usize; 2],
    /// Partial prefix pages by member, with their history and window copies. Only read
    /// the prefix because its owner may already be writing the new rows.
    tails: Vec<(usize, [Store; 2])>,
    /// By GPU: rows of the unit on its history pages.
    pub store_history: [Vec<Store>; 2],
    /// The same for its window pages, but only of those that a later row can read.
    pub store_window: [Vec<Store>; 2],
}

/// Rows `first..first + rows` of page `from` belong on page `to`; one of the two is a place in the staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Store {
    pub from: usize,
    pub to: usize,
    pub first: usize,
    pub rows: usize,
}

impl Store {
    /// The copy for rows of `row` bytes that lie behind the first `base` bytes of a page of `page` bytes.
    pub fn block(&self, page: usize, base: usize, row: usize) -> Block {
        let at = |id: usize| id * page + base + self.first * row;
        Block { from: at(self.from), to: at(self.to), bytes: self.rows * row }
    }
}

/// What is copied of a page: its records, or its index keys and their scales. The last are the window's records.
/// Of each the size of a page, where the rows begin in it, and the size of a row.
fn planes(cache: &CacheLayout) -> [(usize, usize, usize); 4] {
    let (record, scale) = (cache.page_bytes / PAGE_ROWS, 4);
    let scales = cache.index_page_bytes - PAGE_ROWS * scale;
    [(cache.page_bytes, 0, record), (cache.index_page_bytes, 0, scales / PAGE_ROWS), (cache.index_page_bytes, scales, scale),
        (cache.page_bytes, 0, record)]
}

impl Gathered {
    /// The history pages of `owner` that a layer gathers as a whole. The second cycle (`second`) also reads what the first one
    /// has written for the unit itself, and stores nothing there.
    pub fn pages(&self, owner: usize, second: bool) -> usize { if second { self.within[owner] } else { self.before[owner] } }

    /// The copies of [`Op::Store`](super::schedule::Op::Store) on GPU `gpu`, as the program takes them: for the records, the
    /// index keys, their scales and the window's records each `limit` sources, targets and sizes. With it their numbers.
    pub fn store_table(&self, gpu: usize, cache: &CacheLayout, limit: usize) -> Result<(Vec<u64>, [usize; 4])> {
        let (mut table, mut counts) = (vec![0; 3 * limit * 4], [0; 4]);
        for (n, (page, base, row)) in planes(cache).into_iter().enumerate() {
            let stores = if n == 3 { &self.store_window[gpu] } else { &self.store_history[gpu] };
            ensure!(stores.len() <= limit, "GLM-5.4 stores {} pages of a unit, with room for {limit}", stores.len());
            counts[n] = stores.len();
            for (at, block) in stores.iter().map(|store| store.block(page, base, row)).enumerate() {
                for (list, value) in [block.from, block.to, block.bytes].into_iter().enumerate() { table[(3 * n + list) * limit + at] = value as u64; }
            }
        }
        Ok((table, counts))
    }

    /// Owner and copy for each member beginning inside a page, for one plane of [`Self::store_table`].
    pub fn tails(&self, plane: usize, cache: &CacheLayout) -> impl Iterator<Item = (usize, Block)> + '_ {
        let (page, base, row) = planes(cache)[plane];
        self.tails.iter().map(move |&(owner, stores)| (owner, stores[usize::from(plane == 3)].block(page, base, row)))
    }

    /// The place of the first of `owner`'s window pages.
    pub fn window_place(&self, owner: usize) -> usize { self.window_places[owner] }

    /// Each owner gathers complete prefix pages in one launch. The second cycle extends
    /// that same list with the pages touched by this unit. Page tables translate each
    /// member's logical positions into the resulting interleaved staging slots.
    pub fn new(layout: &Layout, window: &WindowPool, spans: &[Span<'_>], window_staging: Range<usize>) -> Result<Self> {
        let staging_pages = window_staging.start;
        let geometry = window.geometry();
        ensure!(geometry.ranks == 2 && !spans.is_empty(), "GLM-5.4 needs two GPUs and a nonempty gather");
        let mut before = [0; 2];
        let mut old_windows = [0; 2];
        for span in spans {
            let end = span.start.checked_add(span.rows).context("GLM-5.4 position overflow")?;
            ensure!(span.rows > 0 && end <= layout.context && end.div_ceil(PAGE_ROWS) <= span.pages.len(),
                "GLM-5.4 cannot gather rows {}..{end} from {} pages", span.start, span.pages.len());
            for owner in 0..2 {
                before[owner] += (span.start / PAGE_ROWS + 1 - owner) / 2;
            }
            for page in window.pages(span.slot)? {
                if page.logical < span.start / PAGE_ROWS { old_windows[page.rank] += 1; }
            }
        }
        let parity = geometry.live_pages(spans[0].start, spans[0].rows).start % 2;
        let mut out = Self { tables: StepTables::default(), history: before.map(|n| vec![-1; n]), before, within: before,
            window: Default::default(), window_places: [0, 1].map(|owner| staging_pages + (owner ^ parity)),
            tails: Vec::new(), store_history: Default::default(), store_window: Default::default() };
        let mut prefix = [0; 2];
        let mut next_window = old_windows;
        for span in spans {
            let (start, end) = (span.start, span.start + span.rows);
            let count = end.div_ceil(PAGE_ROWS);
            let history = Table { offset: out.tables.page_table.len(), width: count, stride: 0 };
            let columns = geometry.table_width(span.rows);
            let table = Table { offset: out.tables.window_table.len(), width: columns, stride: 0 };
            out.tables.window_table.resize(table.offset + columns, -1);
            let rows_on = |logical: usize| {
                let first = start.saturating_sub(logical * PAGE_ROWS);
                (first, (end - logical * PAGE_ROWS).min(PAGE_ROWS) - first)
            };
            // Consecutive units of a long prompt share one upload, including its future pages.
            let listed = if spans.len() == 1 { layout.context.div_ceil(PAGE_ROWS) } else { count };
            for (logical, &id) in span.pages.iter().take(listed).enumerate() {
                let (owner, page) = (logical % 2, id as usize / 2);
                ensure!(id as usize % 2 == owner && page < layout.history_pages, "GLM-5.4 page {logical} cannot be {id}");
                let list = &mut out.history[owner];
                let index = if logical < start / PAGE_ROWS {
                    let index = prefix[owner];
                    list[index] = i32::try_from(page)?;
                    prefix[owner] += 1;
                    index
                } else {
                    list.push(i32::try_from(page)?);
                    if logical >= count { continue; }
                    out.within[owner] += 1;
                    let (first, rows) = rows_on(logical);
                    out.store_history[owner].push(Store { from: 2 * (list.len() - 1) + owner, to: page, first, rows });
                    list.len() - 1
                };
                let place = 2 * index + owner;
                ensure!(place < staging_pages, "GLM-5.4 history exceeds {staging_pages} staging pages");
                out.tables.page_table.push(i32::try_from(place)?);
            }
            let later = geometry.live_pages(end, 0);
            let tails = out.tails.len();
            for page in window.pages(span.slot)? {
                let owner = page.rank;
                let index = if page.logical < start / PAGE_ROWS {
                    out.window[owner].push(i32::try_from(page.id)?);
                    out.window[owner].len() - 1
                } else {
                    next_window[owner] += 1;
                    next_window[owner] - 1
                };
                let place = out.window_place(owner) + 2 * index;
                ensure!(window_staging.contains(&place), "GLM-5.4 window page {place} outside staging {window_staging:?}");
                out.tables.window_table[table.offset + page.logical % columns] = i32::try_from(place)?;
                if start % PAGE_ROWS > 0 && page.logical == start / PAGE_ROWS {
                    let part = |from, to| Store { from, to, first: 0, rows: start % PAGE_ROWS };
                    let staged = out.tables.page_table[history.offset + page.logical] as usize;
                    out.tails.push((owner, [part(span.pages[page.logical] as usize / 2, staged), part(page.id as usize, place)]));
                }
                if page.logical >= start / PAGE_ROWS && later.contains(&page.logical) {
                    let (first, rows) = rows_on(page.logical);
                    out.store_window[owner].push(Store { from: place, to: page.id as usize, first, rows });
                }
            }
            ensure!(out.tails.len() - tails == usize::from(start % PAGE_ROWS > 0), "GLM-5.4 missing first window page at {start}");
            let tables = &mut out.tables;
            tables.sequences.push(Shape { first: tables.rows, rows: span.rows, history, window: table });
            for position in start..end {
                let row = i32::try_from(position)?;
                let logical = position / PAGE_ROWS;
                let slot = |page: i32| i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64;
                tables.positions.push(position as i64);
                tables.rope_positions.extend(span.rope.at(position)?);
                tables.history_slots.push(slot(tables.page_table[history.offset + logical]));
                tables.window_slots.push(slot(tables.window_table[table.offset + logical % columns]));
                tables.cache_lengths.push(row + 1);
                tables.topk_lengths.push((row + 1).min(layout.topk as i32));
            }
            tables.rows += span.rows;
        }
        out.tables.live = out.tables.rows;
        out.tables = out.tables.checked()?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;
