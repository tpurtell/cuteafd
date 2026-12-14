//! Retained E2 compressor projections for one exclusive physical verify wave.
//! SWA records already have per-layer staging in CacheRank. Compressed and MLA
//! writes target the request's private/COW pages, whose valid lengths are
//! published by the request owner only after all ranks have completed accept.
use super::{cache::{CacheRank, HcaBatch}, forward::Forward};
use crate::shared::memory::{HostAllocation, Tag, device::Stream, weight_arena::{DeviceArena, workspace_arena}};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::ernie55_flash::{
    Ernie55FlashConfig,
    fit::{self, DRAFT_VERIFY_ROWS, WIDE_VERIFY_ROWS},
};
use std::rc::Rc;

pub(super) struct Accepted {
    compressor: Vec<[i32; 5]>,
    swa: Vec<(i32, i32)>,
}

impl Accepted {
    pub fn new(batch: &HcaBatch, counts: &[usize]) -> Result<Self> {
        let rows = batch.positions.len();
        ensure!((1..=WIDE_VERIFY_ROWS).contains(&rows) && (1..=DRAFT_VERIFY_ROWS).contains(&counts.len()) &&
            batch.compressor.len() == rows && batch.swa_commit.len() == rows &&
            batch.sequence_ids.len() == rows, "ERNIE deferred HCA batch geometry");
        let mut compressor = Vec::with_capacity(rows);
        let mut swa = Vec::with_capacity(rows);
        let mut first = 0;
        for (seq, &keep) in counts.iter().enumerate() {
            let span = batch.compressor.get(first).context("ERNIE missing verify span")?;
            let end = usize::try_from(span[3])?;
            ensure!(first < end && end <= rows && end - first <= DRAFT_VERIFY_ROWS && keep <= end - first,
                "ERNIE deferred HCA accepted extent");
            let limit = i32::try_from(first + keep)?;
            for row in first..end {
                let mut meta = batch.compressor[row];
                ensure!(meta[1] == span[1] && meta[2] == first as i32 && meta[3] == end as i32
                    && batch.sequence_ids[row] == seq as i32, "ERNIE deferred HCA span mapping");
                meta[3] = limit;
                compressor.push(meta);
            }
            swa.extend_from_slice(&batch.swa_commit[first..first + keep]);
            first = end;
        }
        ensure!(first == rows, "ERNIE accepted counts omit physical spans");
        Ok(Self { compressor, swa })
    }
}

/// All readers of this rank share the stable, exclusive ordinary target stream.
/// The caller holds the lane and its existing per-layer SWA staging across
/// verify and accept (including cancellation).
#[derive(Default)]
struct Progress {
    capacity: usize,
    rows: usize,
    next_row: usize,
    wave_rows: usize,
    next_layer: usize,
}
impl Progress {
    fn start(&mut self, first: usize, rows: usize) -> Result<()> {
        ensure!(self.wave_rows == 0 && first == self.next_row && rows > 0
            && first.checked_add(rows).is_some_and(|end| end <= self.rows), "ERNIE deferred wave row order");
        self.wave_rows = rows;
        self.next_layer = 0;
        Ok(())
    }
    fn project(&mut self, ordinal: usize, rows: usize, buf_rows: usize, layers: usize) -> Result<usize> {
        ensure!(rows > 0 && buf_rows >= rows && self.wave_rows == rows && ordinal == self.next_layer && ordinal < layers,
            "ERNIE deferred wave layer order");
        let first = self.next_row;
        ensure!(
            first.checked_add(buf_rows).is_some_and(|end| end <= self.capacity),
            "ERNIE deferred HCA bucket exceeds wave capacity"
        );
        self.next_layer += 1;
        if self.next_layer == layers {
            self.next_row += rows;
            self.wave_rows = 0;
        }
        Ok(first)
    }
    fn complete(&self, rows: usize) -> bool { self.rows == rows && self.next_row == rows && self.wave_rows == 0 }
}

pub(super) struct DeferredHca<'a> {
    stream: Rc<Stream<'a>>,
    arena: DeviceArena<'a, arena_class::ReadWrite>,
    upload: HostAllocation<'a>,
    upload_fence: super::UploadFence<'a>,
    layers: Vec<usize>,
    capacity: usize,
    active: Option<Progress>,
    poisoned: bool,
}

impl<'a> DeferredHca<'a> {
    pub fn new(
        stream: Rc<Stream<'a>>,
        rank: usize,
        cfg: &Ernie55FlashConfig,
        capacity: usize,
        admitted: &cuteafd_loader::serving_capacity::WeightArenaLayout,
    ) -> Result<Self> {
        let layers = cfg.hca_layers();
        let capacity = capacity.max(DRAFT_VERIFY_ROWS);
        ensure!(
            *admitted == fit::deferred_hca_arena_for_rows(rank, layers.len(), capacity)?,
            "ERNIE deferred HCA admission"
        );
        let device = stream.device;
        device.run(|| {
            let arena = workspace_arena(device.library, admitted.clone(),
                ArenaTag::drafter_workspace("ernie55_flash/verify-hca"))?;
            let upload = HostAllocation::new(
                device.library,
                fit::verify_meta_bytes(capacity),
                Tag::staging("ernie55_flash/verify-hca"),
            )?;
            let upload_fence = super::UploadFence::new(device)?;
            Ok(Self { stream, arena, upload, upload_fence, layers, capacity, active: None, poisoned: false })
        })
    }

    pub fn begin(&mut self, rows: usize) -> Result<()> {
        ensure!(!self.poisoned && self.active.is_none() && (1..=self.capacity).contains(&rows), "ERNIE deferred HCA busy or unavailable");
        self.active = Some(Progress { capacity: self.capacity, rows, ..Progress::default() });
        Ok(())
    }

    pub fn start_wave(&mut self, first: usize, rows: usize) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE deferred HCA poisoned");
        self.active.as_mut().context("ERNIE missing deferred transaction")?.start(first, rows)
    }

    fn planes(&self, ordinal: usize) -> Result<[Buffer; 2]> {
        let bytes = self.capacity * 512 * 2;
        let get = |name| Ok::<_,anyhow::Error>(self.arena.view(&format!("{name}.{ordinal}"), bytes)?.buffer);
        Ok([get("kv")?, get("gate")?])
    }

    pub fn producer(&mut self, ordinal: usize, rows: usize, stream: &Stream<'_>) -> Result<[Buffer; 2]> {
        self.advance_producer(ordinal, rows, rows, stream)
    }

    /// Advance host wave cursor using `actual_rows` while returning backing
    /// plane slices wide enough for `buf_rows` (`>= actual_rows`). Calling this
    /// outside graph capture ensures capture retries and graph replays never
    /// double-advance or skip `Progress`.
    pub fn advance_producer(
        &mut self,
        ordinal: usize,
        actual_rows: usize,
        buf_rows: usize,
        stream: &Stream<'_>,
    ) -> Result<[Buffer; 2]> {
        ensure!(
            !self.poisoned
                && self.stream.device.id == stream.device.id
                && self.stream.raw == stream.raw
                && buf_rows >= actual_rows,
            "ERNIE deferred HCA producer stream"
        );
        let planes = self.planes(ordinal)?;
        let first = self
            .active
            .as_mut()
            .context("ERNIE missing deferred transaction")?
            .project(ordinal, actual_rows, buf_rows, self.layers.len())?;
        Ok(planes.map(|b| Buffer {
            ptr: b.ptr.wrapping_byte_add(first * 512 * 2),
            bytes: buf_rows * 512 * 2,
            ..b
        }))
    }

    fn check_accept(&self, accepted: &Accepted) -> Result<()> {
        ensure!(!self.poisoned && self.active.as_ref().is_some_and(|p| p.complete(accepted.compressor.len())),
            "ERNIE deferred HCA producer incomplete");
        Ok(())
    }

    unsafe fn enqueue(&mut self, accepted: &Accepted, forward: &Forward<'_, 'a>, cache: &CacheRank<'a>) -> Result<()> {
        let device = self.stream.device;
        self.upload_fence.wait_before_reuse()?;
        device.run(|| unsafe {
            let meta = self.arena.view("accepted", fit::verify_meta_bytes(self.capacity))?.buffer;
            let bytes = accepted.compressor.len() * 5 * 4;
            for (dest, word) in self.upload.bytes_mut()[..bytes].chunks_exact_mut(4).zip(accepted.compressor.iter().flatten()) {
                dest.copy_from_slice(&word.to_ne_bytes());
            }
            device.library.copy_h2d_async(meta, &self.upload.bytes()[..bytes], self.stream.raw)?;
            self.upload_fence.record(&self.stream)?;
            for (ordinal, &layer) in self.layers.iter().enumerate() {
                forward.commit_hca(layer, ordinal, self.planes(ordinal)?, meta, accepted.compressor.len(), &accepted.swa, cache, &self.stream)?;
            }
            Ok(())
        })
    }

    pub fn cancel(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE deferred HCA poisoned");
        if let Err(error) = self.stream.drain() {
            self.poisoned = true;
            return Err(error);
        }
        self.upload_fence.clear();
        self.active = None;
        Ok(())
    }
}

/// # Safety
/// The caller owns the producing rank(s), verified source spans and private
/// pages on each rank's serialized stream. No host sync occurs on success; host
/// staging is event-fenced against reuse and SWA staging stays exclusive on stream.
pub(super) unsafe fn accept<'a>(ranks: &mut [(&mut DeferredHca<'a>, &Forward<'_, 'a>, &CacheRank<'a>)],
    accepted: &Accepted, check_health: impl Fn() -> Result<()>) -> Result<()> {
    ensure!(matches!(ranks.len(), 1 | 2), "ERNIE deferred HCA rank inventory");
    for (rank, _, _) in ranks.iter() { rank.check_accept(accepted)?; }
    check_health()?;
    let result = (|| {
        for (rank, forward, cache) in ranks.iter_mut() { unsafe { rank.enqueue(accepted, forward, cache)?; } }
        check_health()
    })();
    if let Err(error) = result {
        for (rank, _, _) in ranks.iter_mut() {
            rank.poisoned = true;
            rank.stream.drain_or_abort("ERNIE partially submitted HCA commit");
            rank.upload_fence.clear();
        }
        return Err(error);
    }
    for (rank, _, _) in ranks.iter_mut() { rank.active = None; }
    Ok(())
}

impl Drop for DeferredHca<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("ERNIE verify HCA staging retirement"); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ernie55_flash::cache::Span;

    #[test]
    fn ernie_deferred_accept_matches_ordinary_commit_rows_at_group_and_page_boundaries() -> Result<()> {
        let pages_a = [19, 3];
        let pages_b = [41, 8];
        for source in [
            [Span { slot: 63, start: 126, rows: 7, pages: &pages_a },
                Span { slot: 2, start: 254, rows: 8, pages: &pages_b }],
            [Span { slot: 63, start: 120, rows: 16, pages: &pages_a },
                Span { slot: 2, start: 254, rows: 8, pages: &pages_b }],
        ] {
            let batch = HcaBatch::new(&source, 64, 2)?;
            for a in 0..=source[0].rows {
                for b in 0..=source[1].rows {
                    let counts = [a, b];
                    let accept = Accepted::new(&batch, &counts)?;
                    let mut selected = Vec::new();
                    let mut swa = Vec::new();
                    for (seq, (&keep, s)) in counts.iter().zip(&source).enumerate() {
                        if keep == 0 { continue; }
                        let ordinary = HcaBatch::new(&[Span { rows: keep, slot: s.slot, start: s.start, pages: s.pages }], 64, 2)?;
                        let offset = if seq == 0 {0} else {source[0].rows as i32};
                        for meta in ordinary.compressor { selected.push([meta[0],meta[1],meta[4]]); }
                        swa.extend(ordinary.swa_commit.iter().map(|&(src,dst)| (src+offset,dst)));
                    }
                    let active: Vec<_> = accept.compressor.iter().enumerate().filter(|(row, m)| (*row as i32) < m[3])
                        .map(|(_,m)| [m[0],m[1],m[4]]).collect();
                    assert_eq!(active, selected);
                    assert_eq!(accept.swa, swa);
                }
            }
            for invalid in [&[source[0].rows + 1, 0][..], &[0, source[1].rows + 1], &[1], &[]] {
                assert!(Accepted::new(&batch, invalid).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_deferred_progress_rejects_overflowing_bucket_without_mutating_cursor() -> Result<()> {
        let mut p = Progress { capacity: DRAFT_VERIFY_ROWS, rows: 64, ..Progress::default() };
        // First wave at offset 0 allows padded buckets up to MAX_ROWS (graphed paths require first == 0).
        p.start(0, 40)?;
        assert_eq!(p.project(0, 40, 64, 2)?, 0);
        assert_eq!(p.project(1, 40, 64, 2)?, 0);
        assert_eq!(p.next_row, 40);
        assert_eq!(p.wave_rows, 0);

        // Trailing wave at first=40 with actual=24 cannot fit a 32-row padded bucket (40+32=72 > 64).
        // Rejection must leave next_layer and next_row completely unchanged.
        p.start(40, 24)?;
        assert!(p.project(0, 24, 32, 2).is_err());
        assert_eq!(p.next_row, 40);
        assert_eq!(p.next_layer, 0);
        assert_eq!(p.wave_rows, 24);

        // Exact eager rows (buf_rows == actual_rows == 24) still complete cleanly.
        assert_eq!(p.project(0, 24, 24, 2)?, 40);
        assert_eq!(p.project(1, 24, 24, 2)?, 40);
        assert!(p.complete(64));
        Ok(())
    }
}
