//! The host tables of one decode step or prefill unit.
use super::{schedule::{Shape, Table}, window::WindowPool};
use crate::shared::peer_split::context::shard_rows;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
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
    fn push_rows(&mut self, layout: &Layout, window: &WindowPool, span: &Span<'_>, rank: usize) -> Result<()> {
        let ranks = window.geometry().ranks;
        let end = span.start + span.rows;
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
            self.window_slots.push(window.slot(span.slot, rank, position)?.unwrap_or(layout.padding_slot()));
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
        let ranks = window.geometry().ranks;
        ensure!(rank < ranks, "GLM-5.4 runs on {ranks} GPUs, not on GPU {rank}");
        let mut out = Self::default();
        for span in spans { out.push_rows(layout, window, span, rank)?; }
        ensure!((1..=bucket).contains(&out.live) && bucket <= layout.decode_rows,
            "GLM-5.4 decode step of {} rows in a bucket of {bucket}", out.live);
        let needed = spans.iter().map(|span| (span.start + span.rows).div_ceil(PAGE_ROWS)).max().unwrap_or(1);
        // A GPU's own pages stand side by side.
        let stride = decode_page_stride(needed, layout.history_pages * ranks, layout.context.div_ceil(PAGE_ROWS)).div_ceil(ranks);
        // The same for every step of a deployment, so it is no part of a graph's key.
        let columns = window.geometry().table_width(layout.decode_rows);
        out.page_table = vec![layout.padding_page(); bucket * stride];
        out.window_table = vec![-1; bucket * columns];
        let mut row = 0;
        for span in spans {
            let pages = span.pages[..(span.start + span.rows).div_ceil(PAGE_ROWS)].iter().skip(rank).step_by(ranks);
            let mut columns_of = vec![-1; columns];
            window.fill_table(span.slot, rank, &mut columns_of)?;
            for _ in 0..span.rows {
                for (to, &page) in out.page_table[row * stride..].iter_mut().zip(pages.clone()) { *to = i32::try_from(page as usize / ranks)?; }
                out.window_table[row * columns..][..columns].copy_from_slice(&columns_of);
                row += 1;
            }
        }
        out.rows = bucket;
        out.positions.resize(bucket, 0);
        out.rope_positions.resize(3 * bucket, 0);
        out.history_slots.resize(bucket, layout.padding_slot());
        out.window_slots.resize(bucket, layout.padding_slot());
        out.cache_lengths.resize(bucket, 0);
        out.topk_lengths.resize(bucket, 0);
        out.sequences = vec![Shape { first: 0, rows: bucket, history: Table { offset: 0, width: stride, stride },
            window: Table { offset: 0, width: columns, stride: columns } }];
        Ok(out)
    }

    /// A prefill unit on one GPU: rows of one sequence, or of several short prompts one after the other.
    pub fn prefill(layout: &Layout, window: &WindowPool, spans: &[Span<'_>]) -> Result<Self> {
        let mut out = Self::default();
        ensure!(window.geometry().ranks == 1, "GLM-5.4 on two GPUs gathers its prefill units");
        ensure!(!spans.is_empty(), "GLM-5.4 prefill unit without rows");
        for span in spans {
            let first = out.rows;
            out.push_rows(layout, window, span, 0)?;
            let pages = &span.pages[..(span.start + span.rows).div_ceil(PAGE_ROWS)];
            let history = Table { offset: out.page_table.len(), width: pages.len(), stride: 0 };
            for &page in pages { out.page_table.push(i32::try_from(page)?); }
            let columns = window.geometry().table_width(span.rows);
            let table = Table { offset: out.window_table.len(), width: columns, stride: 0 };
            out.window_table.resize(table.offset + columns, -1);
            window.fill_table(span.slot, 0, &mut out.window_table[table.offset..])?;
            out.sequences.push(Shape { first, rows: span.rows, history, window: table });
        }
        Ok(out)
    }

    /// The part of the rows that belongs to sequence `n` of the step.
    pub fn sequence_rows(&self, n: usize) -> Range<usize> {
        self.sequences[n].first..self.sequences[n].first + self.sequences[n].rows
    }
}

/// A copy from the staging buffer into a GPU's own pages, in bytes from the start of either bank.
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
    /// By owner: its history pages in front of the unit. Page `n` of GPU `g`'s list goes to place `2 * n + g`.
    pub history: [Vec<i32>; 2],
    /// Window pages the unit still reads: owner, page there, place in the staging buffer.
    pub window: Vec<(usize, i32, usize)>,
    /// By GPU: rows of the unit on its history pages.
    pub store_history: [Vec<Store>; 2],
    /// The same for its window pages, but only of those that a later row can read.
    pub store_window: [Vec<Store>; 2],
}

/// Rows `first..first + rows` of page `from` of the staging buffer belong on page `to`.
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

impl Gathered {
    /// `staging_pages` is the staging buffer's room for history; the window's pages follow, by their column. The caller
    /// has reserved the window rows.
    pub fn new(layout: &Layout, window: &WindowPool, span: &Span<'_>, staging_pages: usize) -> Result<Self> {
        let geometry = window.geometry();
        let (start, end) = (span.start, span.start + span.rows);
        let count = end.div_ceil(PAGE_ROWS);
        ensure!(geometry.ranks == 2 && span.rows > 0 && end <= layout.context && count <= staging_pages && count <= span.pages.len(),
            "GLM-5.4 cannot gather rows {start}..{end}: {} pages, room for {staging_pages}", span.pages.len());
        let columns = geometry.table_width(span.rows);
        let place = |logical: usize| staging_pages + logical % columns;
        let mut tables = StepTables { rows: span.rows, live: span.rows, ..Default::default() };
        for position in start..end {
            let row = i32::try_from(position)?;
            tables.positions.push(position as i64);
            tables.rope_positions.extend(span.rope.at(position)?);
            tables.history_slots.push(position as i64);
            tables.window_slots.push((place(position / PAGE_ROWS) * PAGE_ROWS + position % PAGE_ROWS) as i64);
            tables.cache_lengths.push(row + 1);
            tables.topk_lengths.push((row + 1).min(layout.topk as i32));
        }
        tables.page_table = (0..count as i32).collect();
        tables.window_table = vec![-1; columns];
        tables.sequences = vec![Shape { first: 0, rows: span.rows, history: Table { offset: 0, width: count, stride: 0 },
            window: Table { offset: 0, width: columns, stride: 0 } }];

        let mut out = Self { tables, history: Default::default(), window: Vec::new(), store_history: Default::default(), store_window: Default::default() };
        let rows_on = |logical: usize| {
            let first = start.max(logical * PAGE_ROWS) - logical * PAGE_ROWS;
            (first, end.min((logical + 1) * PAGE_ROWS) - logical * PAGE_ROWS - first)
        };
        for (logical, &page) in span.pages[..count].iter().enumerate() {
            let owner = logical % 2;
            let page = page as usize;
            ensure!(page % 2 == owner && page < 2 * layout.history_pages, "GLM-5.4 page {logical} of a sequence cannot be {page}");
            // The unit may go on in the middle of a page.
            if logical * PAGE_ROWS < start { out.history[owner].push(i32::try_from(page / 2)?); }
            if (logical + 1) * PAGE_ROWS > start {
                let (first, rows) = rows_on(logical);
                out.store_history[owner].push(Store { from: logical, to: page / 2, first, rows });
            }
        }
        let later = geometry.live_pages(end, 0);
        for page in window.pages(span.slot)? {
            out.tables.window_table[page.logical % columns] = place(page.logical) as i32;
            if page.logical * PAGE_ROWS < start { out.window.push((page.rank, i32::try_from(page.id)?, place(page.logical))); }
            if (page.logical + 1) * PAGE_ROWS > start && later.contains(&page.logical) {
                let (first, rows) = rows_on(page.logical);
                out.store_window[page.rank].push(Store { from: place(page.logical), to: page.id as usize, first, rows });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;
