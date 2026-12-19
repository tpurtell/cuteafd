//! Host side of the native open-page decode protocol. The target's GDP slots
//! identify the BF16 staging rows. MTP is a separate row cache and never seals.
use super::{Kept, PAGE};
use crate::shared::{
    bms_kernels::PreparedProgramSealer,
    bms_seal::{commit_seals, BmsSeal},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{max_verify_drafts, KV_BMS_SEAL_ROWS};
use std::collections::HashSet;

const _: () = assert!(PAGE == KV_BMS_SEAL_ROWS);

struct Member {
    slot: usize,
    first: usize,
    rows: usize,
    // With the anchor included the window can only finish its current
    // page, and only if every input row survives acceptance.
    completion: Option<BmsSeal>,
}

pub(super) struct Batch(Vec<Member>);

impl Batch {
    /// Run before any table upload. Keep only the completion descriptors,
    /// independent of placement mutations between verify and acceptance.
    pub(super) fn prepare(
        sequences: &[(usize, usize, &[u32], usize)],
        slots: usize,
        pool: usize,
    ) -> Result<Self> {
        let mut writers = HashSet::new();
        let mut staging = HashSet::new();
        let mut members = Vec::with_capacity(sequences.len());
        let mut first = 0usize;
        for &(slot, start, pages, rows) in sequences {
            ensure!(
                slot < slots && staging.insert(slot),
                "invalid or repeated BMS staging slot"
            );
            ensure!(
                (1..=1 + max_verify_drafts(start)).contains(&rows),
                "BMS verify crosses page"
            );
            let end = start
                .checked_add(rows)
                .context("BMS verify frontier overflow")?;
            let page = start / PAGE;
            let unit = *pages.get(page).context("missing BMS write page")?;
            ensure!(
                (unit as usize) < pool && writers.insert(unit),
                "invalid or shared BMS write page"
            );
            members.push(Member {
                slot,
                first,
                rows,
                completion: commit_seals(i32::try_from(slot)?, pages, PAGE, start, end)?.pop(),
            });
            first = first
                .checked_add(rows)
                .context("BMS verify batch overflow")?;
        }
        // Read-only prefixes may be shared. A writer may never alias one,
        // including a sealed prefix of its own request after a restore.
        for &(_, start, pages, _) in sequences {
            ensure!(
                pages[..start / PAGE]
                    .iter()
                    .all(|p| (*p as usize) < pool && !writers.contains(p)),
                "invalid or writable BMS prefix page"
            );
        }
        Ok(Self(members))
    }

    /// Eager scoring commits every input. Scheduled decode and verify use
    /// the exact GDP replay decision, excluding any newly sampled token.
    fn completions(self, kept: Option<&[Kept]>) -> Result<Vec<BmsSeal>> {
        ensure!(
            kept.is_none_or(|k| k.len() == self.0.len()),
            "BMS accept batch mismatch"
        );
        let mut seals = Vec::new();
        for (i, member) in self.0.into_iter().enumerate() {
            if let Some(kept) = kept {
                let k = kept[i];
                ensure!(
                    (k.slot, k.first_row, k.rows) == (member.slot, member.first, member.rows)
                        && k.kept.is_none_or(|n| n <= member.rows),
                    "BMS accept differs from staged verify"
                );
                if k.kept != Some(member.rows) {
                    continue;
                }
            }
            seals.extend(member.completion);
        }
        Ok(seals)
    }

    /// Inside the terminal submission guard, after target writes and before
    /// the next producer, graph completion or prefix publication. One ordered
    /// commit upload per rank covers all accepted members on its stream.
    pub(super) fn commit(
        self,
        owner: &PreparedProgramSealer<'_>,
        kept: Option<&[Kept]>,
    ) -> Result<()> {
        let seals = self.completions(kept)?;
        if !seals.is_empty() {
            let scope = owner.issue(owner.plan_commit(&seals)?)?;
            scope.seal_commit()?;
            scope.finish()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::FROM_STAGING;

    fn batch() -> Result<Batch> {
        // Restored shared page 7 remains read-only. Each member uses its own
        // physical destination, unrelated to its staging slot or batch order.
        Batch::prepare(
            &[(3, 126, &[7, 4], 2), (0, 63, &[2], 1), (1, 125, &[7, 5], 2)],
            4,
            8,
        )
    }

    fn seal(slot: i32, unit: u32) -> BmsSeal {
        BmsSeal {
            slot,
            unit,
            row: 0,
            start: FROM_STAGING,
        }
    }

    #[test]
    fn bms_decode_seals_only_retained_input_pages() -> Result<()> {
        assert_eq!(batch()?.completions(None)?, [seal(3, 4), seal(0, 2)]);
        let mut kept = [
            Kept {
                slot: 3,
                first_row: 0,
                rows: 2,
                kept: Some(1),
            },
            Kept {
                slot: 0,
                first_row: 2,
                rows: 1,
                kept: Some(1),
            },
            Kept {
                slot: 1,
                first_row: 3,
                rows: 2,
                kept: Some(2),
            },
        ];
        assert_eq!(batch()?.completions(Some(&kept))?, [seal(0, 2)]);
        kept[1].kept = None;
        assert!(batch()?.completions(Some(&kept))?.is_empty());
        kept[0].kept = Some(2);
        assert_eq!(batch()?.completions(Some(&kept))?, [seal(3, 4)]);
        assert!(batch()?.completions(Some(&kept[..2])).is_err());
        kept[0].kept = Some(3);
        assert!(batch()?.completions(Some(&kept)).is_err());
        kept[0].kept = Some(2);
        kept.swap(0, 1);
        assert!(batch()?.completions(Some(&kept)).is_err());
        Ok(())
    }

    #[test]
    fn bms_decode_open_slot_cannot_wrap_or_overwrite_prefix() -> Result<()> {
        for before in 64..128 {
            let rows = 128 - before;
            let prepare = |count| Batch::prepare(&[(1, before, &[0, 2, 3], count)], 2, 4);
            assert_eq!(prepare(rows)?.completions(None)?, [seal(1, 2)]);
            assert!(prepare(rows + 1).is_err());
        }
        assert!(Batch::prepare(&[(1, 0, &[1], 1), (1, 0, &[0], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 0, &[1], 1), (0, 0, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[1, 0], 1), (0, 0, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[1], 1)], 2, 2).is_err());
        assert!(Batch::prepare(&[(1, 64, &[0, 2], 1)], 2, 2).is_err());
        Ok(())
    }
}
