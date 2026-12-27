//! The host tables of one decode step or prefill unit, and of the commit after a step whose rows could be rejected.
//!
//! Every MLA layer of a GPU uses the same record pages and index pages, and both GPUs use the same ids, so one set of
//! tables serves all of them. A sequence names its units ([`pools`]); the tables have the pages behind them.
use super::{layers::{Shape, Table}, pools};
use anyhow::{ensure, Result};
use cuteafd_loader_ling33::families::ling33::cache::{INDEX_POOLS_PER_PAGE, INDEX_RATIO, PAGE_ROWS};
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_strides;

/// What the tables need to know of a deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Record pages of each MLA layer. The page after them takes the rows that fill a step up to its bucket.
    pub history_pages: usize,
    /// Index pages of each MLA layer, with one more for the same purpose.
    pub index_pages: usize,
    /// Tokens a sequence may have.
    pub context: usize,
    /// Rows of the largest decode step.
    pub decode_rows: usize,
}

impl Layout {
    fn padding_slot(&self) -> i64 { (self.history_pages * PAGE_ROWS) as i64 }
    /// Units that sequences can hold.
    pub fn units(&self) -> usize { self.history_pages / pools::UNIT_PAGES }
    /// Columns of a table that holds the record pages, and the index pages, of the longest sequence.
    fn widest(&self) -> (usize, usize) { widest(self.context) }

    /// Columns of both tables of a decode step whose longest sequence has `tokens` tokens with its new rows. Powers of
    /// two, so that few steps differ in them.
    pub fn strides(&self, tokens: usize) -> (usize, usize) {
        decode_strides(tokens.div_ceil(PAGE_ROWS), pools::pages(tokens), (self.history_pages, self.index_pages.max(1)), self.widest())
    }
}

/// Columns of a table for the record pages, and for the index pages, of a sequence of `context` tokens. A context without a
/// complete block still has a column for the launches to point at.
pub fn widest(context: usize) -> (usize, usize) { (context.div_ceil(PAGE_ROWS), pools::pages(context).max(1)) }

/// Consecutive rows of one sequence in a step.
#[derive(Clone, Copy)]
pub struct Span<'p> {
    /// Its request slot, which is also the slot of its recurrent states and open blocks.
    pub slot: usize,
    /// Its units in order: four record pages and an index page each.
    pub units: &'p [u32],
    pub start: usize,
    pub rows: usize,
    /// T, H and W of each row. H and W of an image are centred on T, so they can be negative.
    pub positions: &'p [i64],
}

impl Span<'_> {
    fn end(&self) -> usize { self.start + self.rows }
    /// The record pages of its rows so far.
    fn pages(&self) -> impl Iterator<Item = u32> + '_ { (0..self.end().div_ceil(PAGE_ROWS)).map(|page| pools::record_page(self.units, page)) }
    /// The index pages of its complete blocks.
    fn index_pages(&self) -> &[u32] { &self.units[..pools::pages(self.end())] }
}

/// T = H = W for rows of text.
pub fn text_positions(start: usize, rows: usize) -> Vec<i64> {
    (start..start + rows).flat_map(|position| [position as i64; 3]).collect()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepTables {
    /// Rows of the launches; those past `live` are padding.
    pub rows: usize,
    pub live: usize,
    pub positions_3d: Vec<i64>,
    /// A row's place in its sequence, or -1 for padding.
    pub seq_positions: Vec<i64>,
    pub kv_slots: Vec<i64>,
    /// Where the key of the block goes that a row completes, or -1.
    pub pool_slots: Vec<i64>,
    pub kda_slots: Vec<i32>,
    /// The first row of a row's sequence, counted from the first row of the launch.
    pub seq_first: Vec<i32>,
    /// Complete blocks a row selects from, its own included.
    pub pool_lengths: Vec<i32>,
    pub page_table: Vec<i32>,
    pub pool_table: Vec<i32>,
    /// One launch of the programs that take one sequence at a time for each entry: one in a decode step, where every
    /// row has tables of its own, and one per sequence in a prefill unit.
    pub sequences: Vec<Shape>,
    /// Slots of the sequences that begin here. Their recurrent states start from zero.
    pub fresh: Vec<usize>,
}

impl StepTables {
    /// All rows in one launch, for the programs that read no table.
    pub fn whole(&self) -> Shape { Shape { first: 0, rows: self.rows, ..self.sequences[0] } }

    /// The rows of `span`. `first` is the sequence's first row within its launch.
    fn push_rows(&mut self, layout: &Layout, span: &Span<'_>, first: usize) -> Result<()> {
        let end = span.end();
        ensure!(span.rows > 0 && end <= layout.context, "Ling-3.3 rows {}..{end} are past the context of {}", span.start, layout.context);
        ensure!(span.positions.len() == 3 * span.rows, "Ling-3.3 rows {}..{end} have {} positions", span.start, span.positions.len());
        ensure!(span.units.len() >= pools::units(end), "Ling-3.3 rows {}..{end} have {} units", span.start, span.units.len());
        for &unit in &span.units[..pools::units(end)] {
            ensure!((unit as usize) < layout.units(), "Ling-3.3 unit {unit} of {}", layout.units());
        }
        let (slot, first) = (i32::try_from(span.slot)?, i32::try_from(first)?);
        for position in span.start..end {
            let block = position / INDEX_RATIO;
            let completes = (position + 1) % INDEX_RATIO == 0;
            self.seq_positions.push(position as i64);
            self.kv_slots.push(i64::from(pools::record_page(span.units, position / PAGE_ROWS)) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64);
            self.pool_slots.push(if completes {
                i64::from(span.units[block / INDEX_POOLS_PER_PAGE]) * INDEX_POOLS_PER_PAGE as i64 + (block % INDEX_POOLS_PER_PAGE) as i64
            } else { -1 });
            self.kda_slots.push(slot);
            self.seq_first.push(first);
            self.pool_lengths.push(i32::try_from(pools::blocks(position + 1))?);
        }
        self.positions_3d.extend_from_slice(span.positions);
        if span.start == 0 { self.fresh.push(span.slot); }
        self.rows += span.rows;
        self.live = self.rows;
        Ok(())
    }

    /// A decode or verify step, filled up to `bucket` rows. `spec`: its rows may still be rejected.
    pub fn decode(layout: &Layout, spans: &[Span<'_>], bucket: usize, spec: bool) -> Result<Self> {
        let mut out = Self::default();
        for span in spans {
            let first = out.rows;
            out.push_rows(layout, span, first)?;
        }
        ensure!((1..=bucket).contains(&out.live) && bucket <= layout.decode_rows,
            "Ling-3.3 decode step of {} rows in a bucket of {bucket}", out.live);
        let longest = spans.iter().map(Span::end).max().unwrap_or(1);
        let (pages, index) = layout.strides(longest);
        out.page_table = vec![i32::try_from(layout.history_pages)?; bucket * pages];
        out.pool_table = vec![i32::try_from(layout.index_pages)?; bucket * index];
        let mut row = 0;
        for span in spans {
            for _ in 0..span.rows {
                fill(&mut out.page_table[row * pages..], span.pages())?;
                fill(&mut out.pool_table[row * index..], span.index_pages().iter().copied())?;
                row += 1;
            }
        }
        out.pad(layout, bucket);
        let extents = Self::extents(bucket, (pages, index), spec);
        Self { rows: bucket, sequences: extents.sequences, ..out }.checked()
    }

    /// Rows that no launch counts: no state, no record, no key, and nothing to attend to.
    fn pad(&mut self, layout: &Layout, bucket: usize) {
        for row in self.live..bucket {
            self.positions_3d.extend([0; 3]);
            self.seq_positions.push(-1);
            self.kv_slots.push(layout.padding_slot());
            self.pool_slots.push(-1);
            self.kda_slots.push(-1);
            self.seq_first.push(row as i32);
            self.pool_lengths.push(0);
        }
    }

    /// The extents of a decode step whose tables have `strides` columns, without any contents: what a graph depends on.
    pub fn extents(bucket: usize, strides: (usize, usize), spec: bool) -> Self {
        let table = |stride: usize| Table { offset: 0, width: stride, stride };
        Self { rows: bucket, sequences: vec![Shape { first: 0, rows: bucket, spec, pages: table(strides.0), pools: table(strides.1) }],
            ..Self::default() }
    }

    /// A prefill unit: rows of one sequence, or of several short prompts one after the other. Its rows are final.
    pub fn prefill(layout: &Layout, spans: &[Span<'_>]) -> Result<Self> {
        let mut out = Self::default();
        ensure!(!spans.is_empty(), "Ling-3.3 prefill unit without rows");
        for span in spans {
            let first = out.rows;
            out.push_rows(layout, span, 0)?;
            // A sequence without a complete block still has a table for the launch to point at.
            let (pages, index) = (span.end().div_ceil(PAGE_ROWS), span.index_pages());
            let tables = (Table { offset: out.page_table.len(), width: pages, stride: 0 },
                Table { offset: out.pool_table.len(), width: index.len().max(1), stride: 0 });
            out.page_table.resize(tables.0.offset + tables.0.width, 0);
            out.pool_table.resize(tables.1.offset + tables.1.width, i32::try_from(layout.index_pages)?);
            fill(&mut out.page_table[tables.0.offset..], span.pages())?;
            fill(&mut out.pool_table[tables.1.offset..], index.iter().copied())?;
            out.sequences.push(Shape { first, rows: span.rows, spec: false, pages: tables.0, pools: tables.1 });
        }
        out.checked()
    }

    /// Refuses tables that a kernel would misread, before any launch of the step.
    fn checked(self) -> Result<Self> {
        for shape in &self.sequences {
            shape.pages.check("page", shape.rows, self.page_table.len())?;
            shape.pools.check("index page", shape.rows, self.pool_table.len())?;
        }
        Ok(self)
    }
}

fn fill(table: &mut [i32], pages: impl Iterator<Item = u32>) -> Result<()> {
    for (to, page) in table.iter_mut().zip(pages) { *to = i32::try_from(page)?; }
    Ok(())
}

/// What became of one sequence's rows in a step that could be rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kept {
    pub slot: usize,
    pub first_row: usize,
    pub rows: usize,
    /// Rows that were accepted. A sequence that ends here has none, and its states stay as they are.
    pub kept: Option<usize>,
}

/// The commit's table: slots, first rows and accepted rows of the sequences that go on, a line of each.
pub fn commit(kept: &[Kept], rows: usize) -> Result<Vec<i32>> {
    let mut lines = [Vec::new(), Vec::new(), Vec::new()];
    for sequence in kept {
        ensure!(sequence.first_row + sequence.rows <= rows && sequence.kept.is_none_or(|kept| kept <= sequence.rows),
            "Ling-3.3 cannot keep {:?} of rows {}..{} in a step of {rows}", sequence.kept, sequence.first_row, sequence.first_row + sequence.rows);
        let Some(accepted) = sequence.kept else { continue };
        for (line, value) in lines.iter_mut().zip([sequence.slot, sequence.first_row, accepted]) { line.push(i32::try_from(value)?); }
    }
    Ok(lines.concat())
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;
