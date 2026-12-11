//! Joined page, ring and convolution addresses for one shared packed unit.
use crate::shared::prefill_pipeline::UnitSegment;
use anyhow::{ensure, Context, Result};
use cuteafd_core::prefix::AppendRing;
use cuteafd_loader::families::lfm3::cache::PAGE_ROWS;
use std::{collections::HashSet, ops::Range};

pub struct Placement<'a> {
    pub slot: usize,
    pub pages: &'a [u32],
}

pub struct Tables {
    pub decode: bool,
    pub positions: Vec<i64>,
    pub full_slots: Vec<i64>,
    pub ring_slots: Vec<i64>,
    pub state_slots: Vec<i32>,
    pub first: Vec<i32>,
    pub step_slots: Vec<i64>,
    pub pages: Vec<i32>,
    /// Zero broadcasts the shared page table of a singleton prefill.
    pub table_stride: usize,
}

impl Tables {
    /// Stable short-context graph strides. Broadcast singleton tables retain stride zero.
    pub fn decode_stride(&mut self, pool_pages: usize, context: usize) -> Result<()> {
        if self.table_stride == 0 {
            return Ok(());
        }
        let old = self.table_stride;
        let new = decode_table_stride(old, pool_pages, context);
        ensure!(new >= old, "LFM3 decode table exceeds admitted page width");
        if new != old {
            let rows = self.positions.len();
            self.pages.resize(
                rows.checked_mul(new)
                    .context("LFM3 decode stride overflow")?,
                -1,
            );
            for row in (0..rows).rev() {
                self.pages
                    .copy_within(row * old..(row + 1) * old, row * new);
                self.pages[row * new + old..(row + 1) * new].fill(-1);
            }
            self.table_stride = new;
        }
        Ok(())
    }
    pub fn new<'a>(
        segments: &[UnitSegment],
        padded_rows: usize,
        max_context: usize,
        ring: AppendRing,
        page_capacity: usize,
        state_capacity: usize,
        placement: impl Fn(usize) -> Result<Placement<'a>>,
    ) -> Result<Self> {
        let bounds =
            |value: usize| i32::try_from(value).context("LFM3 row or slot exceeds native int32");
        ensure!(
            !segments.is_empty() && padded_rows > 0 && padded_rows as u64 <= ring.step,
            "LFM3 unit exceeds its ring step"
        );
        bounds(padded_rows)?;
        let mut tables = Self {
            decode: false,
            positions: vec![-1; padded_rows],
            full_slots: vec![-1; padded_rows],
            ring_slots: vec![-1; padded_rows],
            state_slots: vec![-1; padded_rows],
            first: (0..padded_rows as i32).collect(),
            step_slots: vec![-1; padded_rows],
            pages: Vec::new(),
            table_stride: 0,
        };
        let stride = segments
            .iter()
            .map(|s| s.tokens.end.div_ceil(PAGE_ROWS as usize))
            .max()
            .unwrap();
        ensure!(
            stride > 0 && stride <= max_context.div_ceil(PAGE_ROWS as usize),
            "LFM3 unit exceeds max context"
        );
        bounds(stride)?;
        let table_rows = if segments.len() == 1 {
            1
        } else {
            tables.table_stride = stride;
            padded_rows
        };
        tables.pages.resize(
            stride
                .checked_mul(table_rows)
                .context("LFM3 page table overflow")?,
            -1,
        );
        let mut end = 0;
        let mut slots = HashSet::new();
        for member in segments {
            ensure!(
                member.rows.start == end
                    && !member.rows.is_empty()
                    && member.rows.len() == member.tokens.len()
                    && member.rows.end <= padded_rows
                    && member.tokens.end <= max_context,
                "invalid LFM3 packed segment"
            );
            let target = placement(member.sequence)?;
            ensure!(
                target.slot < state_capacity && slots.insert(target.slot),
                "duplicate or invalid LFM3 recurrent slot"
            );
            let needed = member.tokens.end.div_ceil(PAGE_ROWS as usize);
            ensure!(
                needed <= target.pages.len(),
                "LFM3 sequence lacks pages for its absolute positions"
            );
            let pages = target.pages[..needed]
                .iter()
                .map(|&id| {
                    ensure!(
                        (id as usize) < page_capacity,
                        "LFM3 physical page exceeds pool"
                    );
                    Ok(i32::try_from(id)?)
                })
                .collect::<Result<Vec<_>>>()?;
            let slot = bounds(target.slot)?;
            let ring_base = (target.slot as u64)
                .checked_mul(ring.rows)
                .context("LFM3 ring slot overflow")?;
            let first = bounds(member.rows.start)?;
            for (row, pos) in member.rows.clone().zip(member.tokens.clone()) {
                let page = i64::from(pages[pos / PAGE_ROWS as usize]);
                let off = (pos as u64) % PAGE_ROWS;
                tables.positions[row] = i64::try_from(pos)?;
                tables.full_slots[row] = page * (PAGE_ROWS as i64) + off as i64;
                tables.ring_slots[row] = i64::try_from(
                    ring_base
                        .checked_add(pos as u64 % ring.rows)
                        .context("LFM3 ring offset overflow")?,
                )?;
                tables.state_slots[row] = slot;
                tables.first[row] = first;
                tables.step_slots[row] = row as i64;
                if tables.table_stride > 0 || row == 0 {
                    let at = row * tables.table_stride;
                    tables.pages[at..at + needed].copy_from_slice(&pages);
                }
            }
            end = member.rows.end;
        }
        Ok(tables)
    }
}

/// Decode page-table stride of a multi-segment table whose widest member
/// needs `pages` pages, in a pool of `pool_pages` at the admitted `context`.
/// Serving (`Tables::decode_stride`) and graph prewarm both use this rule.
pub fn decode_table_stride(pages: usize, pool_pages: usize, context: usize) -> usize {
    crate::shared::decode_graph::decode_page_stride(
        pages,
        pool_pages,
        context.div_ceil(PAGE_ROWS as usize),
    )
}

/// Every multi-segment decode stride serving can produce, ascending: the
/// image of [`decode_table_stride`] over each widest-member page count that
/// fits both the admitted context and the pool and passes the
/// `Tables::decode_stride` width check.
pub fn decode_stride_ladder(pool_pages: usize, context: usize) -> Vec<usize> {
    let widest = context.div_ceil(PAGE_ROWS as usize).min(pool_pages);
    (1..=widest)
        .map(|pages| (pages, decode_table_stride(pages, pool_pages, context)))
        .filter(|&(pages, stride)| stride >= pages)
        .map(|(_, stride)| stride)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Split decisions use the absolute position of the query. Group adjacent
/// equal decisions without changing their partial reduction order. Keep each
/// launch within the product of rows and splits admitted by the program.
pub fn attention_runs(
    positions: &[i64],
    split_row_capacity: usize,
) -> Result<Vec<(Range<usize>, i32)>> {
    ensure!(split_row_capacity >= 32, "invalid LFM3 split-row workspace");
    let split_count = |position: i64| -> Result<usize> {
        ensure!(position >= -1, "invalid LFM3 query position");
        // Each split receives up to 256 keys until 32 splits are occupied.
        Ok((position.max(0) as u64 + 1).div_ceil(256).clamp(1, 32) as usize)
    };
    let mut runs = Vec::new();
    let mut first = 0;
    while first < positions.len() {
        let splits = split_count(positions[first])?;
        let limit = first
            .saturating_add(split_row_capacity / splits)
            .min(positions.len());
        let mut end = first + 1;
        while end < limit && split_count(positions[end])? == splits {
            end += 1;
        }
        runs.push((first..end, splits as i32));
        first = end;
    }
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_keep_independent_recurrent_positions_and_skip_padding() -> Result<()> {
        let unit = |sequence, rows, tokens| UnitSegment {
            sequence,
            rows,
            tokens,
            prompt_end: false,
            snapshot: false,
            head: false,
        };
        let units = [unit(0, 0..3, 319..322), unit(1, 3..5, 63..65)];
        let ring = cuteafd_core::prefix::swa_ring(256, 64, 64).unwrap();
        let a = [12, 11, 10, 9, 8, 7];
        let b = [2, 1];
        let mut table = Tables::new(&units, 8, 1024, ring, 13, 2, |id| {
            Ok(Placement {
                slot: id,
                pages: if id == 0 { &a } else { &b },
            })
        })?;
        assert_eq!(table.positions, [319, 320, 321, 63, 64, -1, -1, -1]);
        assert_eq!(table.first, [0, 0, 0, 3, 3, 5, 6, 7]);
        assert_eq!(table.full_slots, [575, 448, 449, 191, 64, -1, -1, -1]);
        assert_eq!(table.ring_slots, [319, 0, 1, 383, 384, -1, -1, -1]);
        assert_eq!(table.state_slots, [0, 0, 0, 1, 1, -1, -1, -1]);
        assert_eq!(table.step_slots, [0, 1, 2, 3, 4, -1, -1, -1]);
        assert_eq!(table.table_stride, 6);
        assert_eq!(&table.pages[18..24], &[2, 1, -1, -1, -1, -1]);
        let old_pages = table.pages.clone();
        table.decode_stride(13, 1024)?;
        assert!(table.table_stride > 6);
        for (before, after) in old_pages
            .chunks_exact(6)
            .zip(table.pages.chunks_exact(table.table_stride))
        {
            assert_eq!(before, &after[..6]);
            assert!(after[6..].iter().all(|&page| page == -1));
        }
        let mut single = Tables::new(&units[..1], 3, 1024, ring, 13, 2, |_| {
            Ok(Placement { slot: 1, pages: &a })
        })?;
        single.decode_stride(13, 1024)?;
        assert_eq!(single.table_stride, 0);
        assert_eq!(single.pages, a.map(|v| v as i32));
        assert!(Tables::new(&units, 8, 1024, ring, 13, 2, |_| Ok(Placement {
            slot: 0,
            pages: &a
        }))
        .is_err());
        Ok(())
    }

    #[test]
    fn context_splits_are_invariant_under_rebatching_and_bounded_by_shared_scratch() -> Result<()> {
        let positions = [-1, 0, 255, 256, 257, 8191, 8192, 8193];
        let runs = attention_runs(&positions, 32)?;
        let mut reassembled = Vec::new();
        for (rows, splits) in runs {
            assert!(rows.len() * splits as usize <= 32);
            for pos in &positions[rows] {
                assert_eq!(attention_runs(&[*pos], 32)?[0].1, splits);
                reassembled.push(splits);
            }
        }
        assert_eq!(reassembled, [1, 1, 1, 2, 2, 32, 32, 32]);
        Ok(())
    }
}
