//! The host tables of one decode step or prefill unit.
use super::{schedule::{Shape, Table}, window::WindowPool};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use std::ops::Range;

/// What the tables need to know of a deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// History pages of the pool. The page after them takes the rows that fill a step up to its bucket.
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

    fn push_rows(&mut self, layout: &Layout, window: &WindowPool, span: &Span<'_>) -> Result<()> {
        let end = span.start + span.rows;
        ensure!(span.rows > 0 && end <= layout.context, "GLM-5.4 rows {}..{end} are past the context of {}", span.start, layout.context);
        for position in span.start..end {
            let page = *span.pages.get(position / PAGE_ROWS)
                .with_context(|| format!("GLM-5.4 row {position} has no history page"))? as usize;
            ensure!(page < layout.history_pages, "GLM-5.4 history page {page} of {}", layout.history_pages);
            let row = i32::try_from(position)?;
            self.positions.push(position as i64);
            self.rope_positions.extend(span.rope.at(position)?);
            self.history_slots.push((page * PAGE_ROWS + position % PAGE_ROWS) as i64);
            self.window_slots.push(window.slot(span.slot, 0, position)?.context("GLM-5.4 window row on the other GPU")?);
            self.cache_lengths.push(row + 1);
            self.topk_lengths.push((row + 1).min(layout.topk as i32));
        }
        self.rows += span.rows;
        self.live = self.rows;
        Ok(())
    }

    /// A decode or verify step, filled up to `bucket` rows. The caller has reserved the window rows.
    pub fn decode(layout: &Layout, window: &WindowPool, spans: &[Span<'_>], bucket: usize) -> Result<Self> {
        let mut out = Self::default();
        for span in spans { out.push_rows(layout, window, span)?; }
        ensure!((1..=bucket).contains(&out.live) && bucket <= layout.decode_rows,
            "GLM-5.4 decode step of {} rows in a bucket of {bucket}", out.live);
        let needed = spans.iter().map(|span| (span.start + span.rows).div_ceil(PAGE_ROWS)).max().unwrap_or(1);
        let stride = decode_page_stride(needed, layout.history_pages, layout.context.div_ceil(PAGE_ROWS));
        // The same for every step of a deployment, so it is no part of a graph's key.
        let columns = window.geometry().table_width(layout.decode_rows);
        out.page_table = vec![layout.padding_page(); bucket * stride];
        out.window_table = vec![-1; bucket * columns];
        let mut row = 0;
        for span in spans {
            let pages = &span.pages[..(span.start + span.rows).div_ceil(PAGE_ROWS)];
            let mut columns_of = vec![-1; columns];
            window.fill_table(span.slot, 0, &mut columns_of)?;
            for _ in 0..span.rows {
                for (to, &page) in out.page_table[row * stride..].iter_mut().zip(pages) { *to = i32::try_from(page)?; }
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

    /// A prefill unit: rows of one sequence, or of several short prompts one after the other.
    pub fn prefill(layout: &Layout, window: &WindowPool, spans: &[Span<'_>]) -> Result<Self> {
        let mut out = Self::default();
        ensure!(!spans.is_empty(), "GLM-5.4 prefill unit without rows");
        for span in spans {
            let first = out.rows;
            out.push_rows(layout, window, span)?;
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
