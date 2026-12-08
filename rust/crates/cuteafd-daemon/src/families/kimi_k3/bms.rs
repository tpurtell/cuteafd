//! Kimi's CPU-only Option (a) ContextSplit plan. This describes the ordering
//! and named metadata that a future binding must execute; no GPU work is
//! enqueued and the launch/allocator refusal remains in place.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_SEAL_ROWS, require_bms_split_resume_sync};
use cuteafd_loader::families::kimi_k3::bms::KimiBmsOwners;
use crate::shared::bms_kernels::{encode, mla_staging_slots, SealLists, SealPages};
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, PrefillSealer, SealSite};
use std::{cell::RefCell, collections::BTreeSet, ops::Range};
use cuteafd_engine::prefix::RefPagePool;

const PAGE: usize = KV_BMS_SEAL_ROWS;

/// Whole-page native commit/publish coordinates. Logical is the gathered
/// page index; physical is the compact page index on its parity owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageCopy {
    pub logical: i32,
    pub physical: i32,
}

#[derive(Debug)]
pub(crate) struct RankUnit {
    pub staging_slots: Vec<i32>,
    pub commit_before: Vec<PageCopy>,
    pub commit_after: Vec<PageCopy>,
    pub before: SealLists,
    pub after: SealLists,
    /// On a final partial page, the owner zeroes its uncommitted token rows
    /// (not the four already-zero headers) before publishing the full page.
    pub zero_open_tail: Option<(i32, Range<usize>)>,
}

impl RankUnit {
    pub(crate) fn commit_metadata(copies: &[PageCopy]) -> [Vec<u8>; 2] {
        [copies.iter().flat_map(|p| p.logical.to_le_bytes()).collect(),
         copies.iter().flat_map(|p| p.physical.to_le_bytes()).collect()]
    }
}

/// Global ordering, not merely per-rank enqueue order: PublishBefore must
/// fence both gathered planes against each owner seal before either reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnitAction {
    GatherHistory,
    WriteOpenRows,
    CommitBefore,
    SealBefore,
    PublishBefore,
    Attend,
    ZeroOpenTail,
    CommitAfter,
    SealAfter,
}

#[derive(Debug)]
pub(crate) struct ContextUnit {
    pub ranks: [RankUnit; 2],
}

#[derive(Default)]
struct CollectSeals(RefCell<Vec<BmsSeal>>);
impl BmsPageSealer for CollectSeals {
    fn seal(&self, _: SealSite, seals: &[BmsSeal]) -> Result<()> {
        self.0.borrow_mut().extend_from_slice(seals);
        Ok(())
    }
}

impl ContextUnit {
    /// A gathered prefill unit starting on a page boundary. Both ranks'
    /// fused writers populate logical gathered scratch; only the parity
    /// owner stages each tail row. Before seals require the owner to first
    /// commit the new K1 rows (including RoPE) to its compact bank, seal the
    /// latent there, then publish the FULL sealed page back to both logical
    /// gathered planes. Otherwise peers would see stale open records. A
    /// final full page remains open for its 64th query and seals after
    /// attention and commit. No staged-resume sync is wired: reject eagerly.
    pub(crate) fn plan(format: MlaKvLayout, owners: [&KimiBmsOwners; 2], slot: usize,
        pages: &[u32], pool: &RefPagePool, unit: Range<usize>, call_end: usize) -> Result<Self> {
        ensure!(format.is_bms(), "Kimi ContextSplit BMS plan requires BMS layout");
        require_bms_split_resume_sync("kimi_k3", format, true, false, unit.start)?;
        ensure!(pool.is_parity() && pool.page_rows() == PAGE
            && !unit.is_empty() && unit.end <= call_end,
            "Kimi BMS unit/page extent");
        let pool_pages = pool.capacity().checked_add(pool.reserved().checked_mul(2)
            .context("Kimi BMS parity reserved page overflow")?).context("Kimi BMS pool extent")?;
        ensure!(pool_pages > 0 && pool_pages % 2 == 0 && pool_pages <= i32::MAX as usize,
            "Kimi BMS physical pool page extent");
        for (rank, owner) in owners.iter().enumerate() {
            ensure!(owner.rank == rank && owner.layout == format && slot < owner.staging.slots && unit.len() <= owner.launch_rows.rows
                && owner.commit_entries > 0, "Kimi BMS unit differs from admitted rank owner");
        }
        ensure!(owners[0].layers == owners[1].layers && owners[0].staging == owners[1].staging,
            "Kimi parity BMS ranks differ in staging/layer geometry");
        super::device::validate_sequence_pages_with_limit(
            &[super::device::SequenceRows { slot, start: unit.start, rows: unit.len(), pages }],
            owners[0].launch_rows.rows, owners[0].staging.slots, call_end, 64, pool)?;
        let mut seals = PrefillSealer::default();
        seals.member(i32::try_from(slot)?, pages, PAGE, unit.clone(), call_end, 0)?;
        let before = CollectSeals::default();
        let after = CollectSeals::default();
        seals.before_attention(&before, 0)?;
        seals.after_attention(&after, 0)?;
        let (before, after) = (before.0.into_inner(), after.0.into_inner());
        ensure!(before.iter().all(|s| s.start >= 0),
            "Kimi BMS staged resume requires exact split synchronization");
        let before_ids = before.iter().map(|s| s.unit).collect::<BTreeSet<_>>();
        let slots = mla_staging_slots([(slot, unit.clone(), Some(call_end))])?;
        let rank_plan = |rank: usize| -> Result<RankUnit> {
            let owner = owners[rank];
            let mapping = SealPages::Parity { pool_rows: PAGE, rank, ranks: 2,
                family: "kimi_k3", layout: format, sync: None };
            let before_seals = encode(&before, owner.seals.entries, &mapping)?;
            let after_seals = encode(&after, owner.seals.entries, &mapping)?;
            let (mut commit_before, mut commit_after) = (Vec::new(), Vec::new());
            for logical in (unit.start / PAGE..unit.end.div_ceil(PAGE)).filter(|p| p % 2 == rank) {
                let id = pages[logical];
                let copy = PageCopy { logical: i32::try_from(logical)?, physical: i32::try_from(id >> 1)? };
                if before_ids.contains(&id) { commit_before.push(copy); }
                else { commit_after.push(copy); }
            }
            ensure!(commit_before.len() + commit_after.len() <= owner.commit_entries
                && commit_before.len() == before_seals.launched
                && before_seals.staged.is_empty() && after_seals.launched == 0
                && after_seals.staged.len() <= commit_after.len(), "Kimi BMS commit/seal metadata differs");
            let staging_slots = unit.clone().zip(&slots).map(|(position, &stage)|
                if position / PAGE % 2 == rank { stage } else { -1 }).collect();
            let zero_open_tail = if unit.end % PAGE != 0 && unit.end / PAGE % 2 == rank {
                let start = unit.end % PAGE * format.record_bytes();
                Some((i32::try_from(unit.end / PAGE)?, start..PAGE * format.record_bytes()))
            } else { None };
            Ok(RankUnit { staging_slots, commit_before, commit_after, before: before_seals,
                after: after_seals, zero_open_tail })
        };
        Ok(Self { ranks: [rank_plan(0)?, rank_plan(1)?] })
    }

    pub(crate) fn actions(&self) -> Vec<UnitAction> {
        use UnitAction::*;
        let mut out = vec![GatherHistory, WriteOpenRows];
        if self.ranks.iter().any(|r| !r.commit_before.is_empty()) {
            out.extend([CommitBefore, SealBefore, PublishBefore]);
        }
        out.push(Attend);
        if self.ranks.iter().any(|r| r.zero_open_tail.is_some()) { out.push(ZeroOpenTail); }
        if self.ranks.iter().any(|r| !r.commit_after.is_empty()) { out.push(CommitAfter); }
        if self.ranks.iter().any(|r| !r.after.staged.is_empty()) { out.push(SealAfter); }
        out
    }
}

/// Only the parity owner of the open page has live staging rows after
/// decode. Pass this effective length to shared BmsMarkSegment::stale (and
/// eventually copy_open_page) when capturing: inactive ranks and aligned
/// frontiers zero the entire mark segment.
pub(crate) fn rank_mark_live_len(len: usize, rank: usize, parity: bool) -> usize {
    if parity && len / PAGE % 2 != rank { len - len % PAGE } else { len }
}

/// Decode or verify metadata must fit one open page: the shared scheduler
/// clamps proposal lengths, but direct golden/diagnostic callers must also
/// fail closed before any native writer runs.
pub(crate) fn decode_staging_slots(slot: usize, start: usize, rows: usize, rank: usize, parity: bool)
    -> Result<Vec<i32>> {
    ensure!(rows > 0 && rows <= 1 + cuteafd_core::max_verify_drafts(start) && rank < 2,
        "Kimi BMS decode/verify crosses a page boundary");
    let end = start.checked_add(rows).context("Kimi BMS decode frontier overflow")?;
    let slots = mla_staging_slots([(slot, start..end, None)])?;
    Ok(if parity && start / PAGE % 2 != rank { vec![-1; rows] } else { slots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{BmsSplitResumeNotSynced, BmsMarkSegment};

    fn owners(format: MlaKvLayout) -> [KimiBmsOwners; 2] {
        let cfg = cuteafd_loader::families::kimi_k3::config::KimiK3Config::from_hf(
            &cuteafd_loader::plan::testing::kimi_k3_config()).unwrap();
        let resident = cfg.attention.iter().enumerate().filter_map(|(layer, kind)|
            (*kind == cuteafd_loader::families::kimi_k3::config::KimiAttention::Mla).then_some(layer)).collect::<Vec<_>>();
        [0, 1].map(|rank| KimiBmsOwners::new(format, rank, resident.clone(), 8, 3, 64, 4096, 2, true).unwrap().unwrap())
    }

    #[test]
    fn gathered_prefill_owns_and_publishes_sealed_pages_before_attention() -> Result<()> {
        use UnitAction::*;
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let o = owners(format);
            // Four nonconsecutive parity pages; logical pages 0 and 1 seal
            // before attention, page 2 is a final open tail.
            let pages = [20, 101, 74, 33];
            let mut pool = RefPagePool::parity(128, 64, 0);
            pool.alloc_for(0..128)?; // all page IDs allocated once; deliberately nonconsecutive sequence pages
            let p = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..129, 129)?;
            assert_eq!(p.ranks[0].commit_before, [PageCopy { logical: 0, physical: 10 }]);
            assert_eq!(p.ranks[1].commit_before, [PageCopy { logical: 1, physical: 50 }]);
            for (rank, local_page) in [10, 50].into_iter().enumerate() {
                let words = p.ranks[rank].before.bytes.chunks_exact(4)
                    .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>();
                let entries = o[rank].seals.entries;
                assert_eq!(words[2 * entries], (rank * 64) as i32);
                assert_eq!(words[3 * entries], local_page);
            }
            assert_eq!(p.ranks[0].commit_after, [PageCopy { logical: 2, physical: 37 }]);
            assert!(p.ranks[1].commit_after.is_empty());
            assert_eq!(p.ranks[0].staging_slots[..128], [-1;128]);
            assert_eq!(p.ranks[0].staging_slots[128], 3);
            assert_eq!(p.ranks[1].staging_slots, [-1;129]);
            assert_eq!(p.ranks[0].zero_open_tail, Some((2, format.record_bytes()..64 * format.record_bytes())));
            assert_eq!(p.ranks[1].zero_open_tail, None);
            assert_eq!(p.actions(), [GatherHistory, WriteOpenRows, CommitBefore, SealBefore, PublishBefore, Attend, ZeroOpenTail, CommitAfter]);
            assert_eq!(RankUnit::commit_metadata(&p.ranks[1].commit_before), [1i32.to_le_bytes().to_vec(),50i32.to_le_bytes().to_vec()]);
            // Last page of a boundary-aligned call attends open, commits/then
            // seals from owner's staging. No peer staged copy is needed.
            let last = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 128..192, 192)?;
            assert_eq!(last.ranks[0].staging_slots, [3;64]);
            assert_eq!(last.ranks[1].staging_slots, [-1;64]);
            assert_eq!(last.ranks[0].after.staged, [37]);
            let words = last.ranks[0].after.bytes.chunks_exact(4)
                .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!((words[0], words[o[0].seals.entries]), (3, 37));
            assert!(last.ranks[1].after.staged.is_empty());
            assert_eq!(last.actions(), [GatherHistory, WriteOpenRows, Attend, CommitAfter, SealAfter]);
            // Intermediate complete unit: every page direct seals before
            // attention, and no final-page staging or after commit occurs.
            let mid = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..128, 256)?;
            assert!(mid.ranks.iter().all(|r| r.commit_after.is_empty()));
            assert_eq!(mid.actions(), [GatherHistory, WriteOpenRows, CommitBefore, SealBefore, PublishBefore, Attend]);
            let err = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 63..64, 128).unwrap_err();
            assert!(err.downcast_ref::<BmsSplitResumeNotSynced>().is_some());
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &[20, 100], &pool, 0..128, 128).is_err());
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &[20,101,20], &pool, 0..129, 129).is_err());
            pool.share(&pages[..1]);
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..128, 128).is_err(),
                "shared writable page requires COW before any seal/commit");
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 64..128, 128).is_ok(),
                "immutable shared sealed history is legal");
        }
        Ok(())
    }

    #[test]
    fn decode_commit_and_prefix_marks_preserve_parity_owner() -> Result<()> {
        for p in [0, 63, 64, 65, 127, 128, 8192] {
            let live = p % 64;
            let owner = p / 64 % 2;
            let segment = BmsMarkSegment { layers: 24, channels: 512 };
            for rank in 0..2 {
                let adjusted = rank_mark_live_len(p, rank, true);
                let erased = segment.stale(adjusted).map(|r| r.len()).sum::<usize>();
                assert_eq!(erased, (64 - if rank == owner { live } else { 0 }) * 24 * 1024);
                assert_eq!(decode_staging_slots(3, p, 1, rank, true)?, [if rank == owner { 3 } else { -1 }]);
            }
            assert_eq!(rank_mark_live_len(p, 0, false), p);
            assert!(decode_staging_slots(3, p, 65 - live, owner, true).is_err());
        }
        Ok(())
    }
}
