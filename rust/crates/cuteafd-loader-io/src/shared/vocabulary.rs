//! Contiguous vocabulary partition preserving native output blocks.
use anyhow::{ensure, Context, Result};
use std::ops::Range;

pub fn shard(outputs: usize, align: usize, rank: usize) -> Result<Range<usize>> {
    ensure!(align > 0 && outputs.div_ceil(align) > 1 && rank < 2, "invalid vocabulary partition");
    let split = outputs.div_ceil(align).div_ceil(2).checked_mul(align).context("vocabulary boundary overflow")?;
    ensure!(split < outputs, "empty vocabulary shard");
    Ok(if rank == 0 { 0..split } else { split..outputs })
}

/// One card's workspace for a head split into equal halves over two cards: its columns of every logits row
/// (F32, rows back to back), then the best token and its score per row (U32 tokens, then F32 scores). The card
/// that selects also keeps the joined tokens and statuses of the whole rows (U32 each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfHeadLayout {
    pub rows: usize,
    /// Tokens per card; card 1 starts at token `half`.
    pub half: usize,
    pub selects: bool,
}

impl HalfHeadLayout {
    pub fn new(rows: usize, vocab: usize, selects: bool) -> Result<Self> {
        ensure!(rows > 0 && vocab > 0 && vocab % 8 == 0, "a split head needs rows and halves of whole 16-byte units");
        rows.checked_mul(vocab).and_then(|n| n.checked_mul(8)).context("split head workspace overflow")?;
        Ok(Self { rows, half: vocab / 2, selects })
    }

    pub fn logits(&self, rows: usize) -> Range<usize> {
        0..rows * self.half * 4
    }

    /// Winners of `rows` rows. The exchange sends whole 16-byte units, so an odd row count is padded.
    pub fn winners(&self, rows: usize) -> Range<usize> {
        let at = self.logits(self.rows).end;
        at..at + (rows * 8).next_multiple_of(16)
    }

    /// Joined tokens and statuses of `rows` rows on the card that selects.
    pub fn joined(&self, rows: usize) -> Range<usize> {
        let at = self.winners(self.rows).end;
        at..at + rows * 8
    }

    pub fn bytes(&self) -> usize {
        if self.selects { self.joined(self.rows).end } else { self.winners(self.rows).end }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_boundaries_cover_odd_vocab_and_preserve_aligned_padding() -> Result<()> {
        for (total, align, cut) in [(9, 1, 5), (201024, 128, 100608), (201088, 128, 100608)] {
            assert_eq!(shard(total, align, 0)?, 0..cut);
            assert_eq!(shard(total, align, 1)?, cut..total);
        }
        assert!(shard(128, 128, 0).is_err());
        assert!(shard(201088, 128, 2).is_err());
        Ok(())
    }

    #[test]
    fn half_head_regions_are_disjoint_and_fill_the_allocation() -> Result<()> {
        for rows in [1, 3, 64, 128] {
            for selects in [false, true] {
                let layout = HalfHeadLayout::new(rows, 262_144, selects)?;
                assert_eq!(layout.logits(rows), 0..rows * 131_072 * 4);
                assert_eq!(layout.winners(rows).start, layout.logits(rows).end);
                assert!(layout.winners(rows).len() >= rows * 8 && layout.winners(rows).len() % 16 == 0);
                assert_eq!(layout.joined(rows).start, layout.winners(rows).end);
                assert_eq!(layout.bytes() - layout.winners(rows).end, if selects { rows * 8 } else { 0 });
            }
        }
        assert!(HalfHeadLayout::new(0, 1024, true).is_err() && HalfHeadLayout::new(1, 1026, true).is_err());
        Ok(())
    }
}
