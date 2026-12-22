//! Per-rank step workspaces (`nemochonk.r{g}.decode`, `.unit.{w}`, `.gdp.scratch`,
//! `nemochonk.mtp.scratch`), carved byte-for-byte from `cuteafd-loader-nemochonk`
//! (`RankStep::planes` and `workspace::mtp_planes`).
use super::state::owner;
use crate::shared::memory::{
    device::{Allocation, Device},
    HostAllocation, Tag,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::align,
    config::NemoChonkConfig,
    workspace::{self, Phase, Plane, RankStep, MTP_UPLOADS},
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::mem::ManuallyDrop;

#[derive(Debug, thiserror::Error)]
pub enum WorkspaceError {
    #[error("NemoChonk program {program} needs {needed} B of scratch but {owner} charges {charged} B")]
    Scratch {
        owner: &'static str,
        program: String,
        needed: usize,
        charged: usize,
    },
    #[error("NemoChonk {owner} has no plane {plane}")]
    Plane {
        owner: &'static str,
        plane: &'static str,
    },
    #[error("NemoChonk {owner} rows {first}+{rows} exceed its {capacity}-row planes")]
    Rows {
        owner: &'static str,
        first: usize,
        rows: usize,
        capacity: usize,
    },
}

/// Host-written planes reserved for ordered H2D uploads in a trunk step.
const UPLOADS: [&str; 11] = [
    // BMS interior sealing repurposes this plane as a staging mask after
    // embedding. Do not reread token IDs until the next token upload.
    "tokens",
    "gdp.slots",
    "gdp.first",
    "dsa.slots",
    "request_ids",
    "page_table",
    "seqlens",
    "cu_seqlens",
    "rotated_inputs",
    "gdp.tables",
    "step_header",
];

fn carve_list(planes: &[Plane]) -> Result<(Vec<(&'static str, usize, usize)>, usize)> {
    let mut offset = 0usize;
    let mut out = Vec::with_capacity(planes.len());
    for p in planes {
        let bytes = usize::try_from(p.bytes)?;
        out.push((p.name, offset, bytes));
        offset = offset
            .checked_add(usize::try_from(align(p.bytes))?)
            .context("NemoChonk workspace overflow")?;
    }
    Ok((out, offset))
}

pub fn carve(step: &RankStep<'_>, phase: Phase, rows: usize) -> Result<(Vec<(&'static str, usize, usize)>, usize)> {
    carve_list(&step.planes(phase, rows as u64)?)
}

#[derive(Clone, Copy)]
pub(super) struct BmsSingleton {
    pub start: usize,
    /// Row count of the single request validated by Batch::singleton.
    pub rows: usize,
    pub call_end: usize,
}

pub struct Workspace<'a> {
    pub owner: &'static str,
    pub phase: Phase,
    pub rows: usize,
    _allocation: Allocation<'a>,
    planes: BTreeMap<&'static str, Buffer>,
    /// Block index whose DSA FP8 indexer last populated `topk_indices` in this step.
    last_indexer_block: Cell<Option<usize>>,
    // A BMS seal list reuses dsa.slots once the last attention reader has issued.
    // Only a new physical slot upload can restore its mapping.
    dsa_mapping_rows: Cell<Option<usize>>,
    // Independent of the seal upload so launch can detect a missing list.
    pub(super) bms_singleton: Cell<Option<BmsSingleton>>,
    pub(super) interior: std::cell::RefCell<Option<crate::shared::bms_kernels::WaveSeals>>,
}

impl<'a> Workspace<'a> {
    pub fn allocate(
        device: Device<'a>,
        rank: usize,
        name: &str,
        step: &RankStep<'_>,
        phase: Phase,
        rows: usize,
    ) -> Result<Self> {
        let owner = owner(rank, name);
        let (carved, bytes) = carve(step, phase, rows)?;
        let charged = match phase {
            Phase::Decode => step.decode_bytes(rows as u64)?,
            Phase::Prefill => step.unit_bytes(rows as u64)?,
        };
        ensure!(
            bytes as u64 == charged,
            "NemoChonk {owner} carves {bytes} B of a {charged} B charge"
        );
        let allocation = Allocation::new(device, bytes, Tag::workspace(owner))?;
        let planes = carved
            .into_iter()
            .map(|(plane, offset, bytes)| {
                Ok((plane, crate::shared::prefix::view(allocation.buffer, offset, bytes)?))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            owner,
            phase,
            rows,
            _allocation: allocation,
            planes,
            last_indexer_block: Cell::new(None),
            dsa_mapping_rows: Cell::new(None),
            bms_singleton: Cell::new(None),
            interior: Default::default(),
        })
    }

    pub fn mtp(
        device: Device<'a>,
        cfg: &NemoChonkConfig,
        context: usize,
        decode_rows: usize,
        capture_rows: usize,
    ) -> Result<Self> {
        let owner = cuteafd_ffi::memory_ledger::intern("nemochonk.mtp.scratch");
        let list = workspace::mtp_planes(cfg, decode_rows as u64, capture_rows as u64, context as u64)?;
        let (carved, bytes) = carve_list(&list)?;
        let charged = workspace::mtp_bytes(cfg, decode_rows as u64, capture_rows as u64, context as u64)?;
        ensure!(
            bytes as u64 == charged,
            "NemoChonk {owner} carves {bytes} B of a {charged} B charge"
        );
        let allocation = Allocation::new(device, bytes, Tag::drafter_workspace(owner))?;
        let planes = carved
            .into_iter()
            .map(|(plane, offset, bytes)| {
                Ok((plane, crate::shared::prefix::view(allocation.buffer, offset, bytes)?))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            owner,
            phase: Phase::Decode,
            rows: decode_rows,
            _allocation: allocation,
            planes,
            last_indexer_block: Cell::new(None),
            dsa_mapping_rows: Cell::new(None),
            bms_singleton: Cell::new(None),
            interior: Default::default(),
        })
    }

    pub fn plane(&self, plane: &'static str) -> Result<Buffer> {
        Ok(*self
            .planes
            .get(plane)
            .ok_or(WorkspaceError::Plane { owner: self.owner, plane })?)
    }

    /// Clear per-step transient invariants (such as the active DSA indexer owner) at step start.
    pub fn reset_step_state(&self) {
        self.last_indexer_block.set(None);
        self.bms_singleton.set(None);
        self.interior.borrow_mut().take();
        self.dsa_mapping_rows.set(None);
    }

    pub fn last_indexer_block(&self) -> Option<usize> {
        self.last_indexer_block.get()
    }

    pub fn set_last_indexer_block(&self, block_idx: usize) {
        self.last_indexer_block.set(Some(block_idx));
    }

    pub fn restore_last_indexer_block(&self, saved: Option<usize>) {
        self.last_indexer_block.set(saved);
    }

    /// # Safety
    /// `stream` is live on this workspace's device, which is current; `self` outlives
    /// all stream work referencing the reserved upload planes.
    pub unsafe fn reserve_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in UPLOADS.iter().filter_map(|p| self.planes.get(p)) {
            // SAFETY: `*plane` is a valid sub-view of `self._allocation` on the active device,
            // and the caller guarantees `stream` is live on that same device.
            unsafe { library.reserve_h2d_ordered(*plane, stream)? };
        }
        Ok(())
    }

    /// # Safety
    /// `stream` is live on this workspace's device, which is current; `self` outlives
    /// all stream work referencing the reserved MTP upload planes.
    pub unsafe fn reserve_mtp_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in MTP_UPLOADS {
            // SAFETY: `self.plane(plane)` is a valid sub-view of `self._allocation` on the active
            // device, and the caller guarantees `stream` is live on that same device.
            unsafe { library.reserve_h2d_ordered(self.plane(plane)?, stream)? };
        }
        Ok(())
    }

    /// # Safety
    /// `stream` is live on this workspace's device (which is current), `plane` was reserved
    /// on `stream`, and every reader of `plane` is stream-ordered on `stream` before `self` drops.
    pub unsafe fn upload(
        &self,
        library: &NativeLibrary,
        plane: &'static str,
        data: &[u8],
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        // SAFETY: `self.plane(plane)` is an owned, aligned sub-view of `self._allocation`;
        // `copy_h2d_reserved` bounds-checks `data.len()` against the plane and stages onto `stream`.
        unsafe { library.copy_h2d_reserved(self.plane(plane)?, data, stream) }
            .with_context(|| format!("NemoChonk {} upload of {plane}", self.owner))?;
        if plane == "dsa.slots" {
            self.dsa_mapping_rows.set(Some(data.len() / 8));
        }
        Ok(())
    }

    pub(super) fn require_dsa_mapping(&self, rows: usize) -> Result<()> {
        ensure!(self.dsa_mapping_rows.get() == Some(rows), "BMS physical slots require a fresh upload");
        Ok(())
    }

    /// # Safety
    /// The final attention reader has issued and the reserved map remains
    /// live on its owning stream through the last seal.
    pub(super) unsafe fn upload_seals(
        &self,
        library: &NativeLibrary,
        data: &[u8],
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.dsa_mapping_rows.set(None);
        // SAFETY: the caller orders this write after the final map reader.
        unsafe { library.copy_h2d_reserved(self.plane("dsa.slots")?, data, stream) }
    }

    pub fn rows(
        &self,
        plane: &'static str,
        first: usize,
        rows: usize,
        width: usize,
        element: usize,
    ) -> Result<Buffer> {
        if first + rows > self.rows {
            return Err(WorkspaceError::Rows {
                owner: self.owner,
                first,
                rows,
                capacity: self.rows,
            }
            .into());
        }
        let stride = width * element;
        crate::shared::prefix::view(self.plane(plane)?, first * stride, rows * stride)
    }

    /// `view`, which starts a plane, with at least `rows` rows of `stride` bytes: for kernels that read whole tiles.
    pub fn widen(&self, view: Buffer, rows: usize, stride: usize) -> Result<Buffer> {
        let planes = self.planes.values().filter(|p| p.ptr == view.ptr);
        let plane = planes.max_by_key(|p| p.bytes).context("NemoChonk view does not start a plane")?;
        crate::shared::prefix::view(*plane, 0, view.bytes.max(rows * stride))
    }

    pub fn require_scratch(&self, program: &str, needed: usize) -> Result<()> {
        let charged = self.plane("scratch")?.bytes;
        if needed > charged {
            return Err(WorkspaceError::Scratch {
                owner: self.owner,
                program: program.into(),
                needed,
                charged,
            }
            .into());
        }
        Ok(())
    }

    pub fn stage(&self, rows: usize, widths: &[usize]) -> Result<Vec<Buffer>> {
        Stage::carve(self.plane("stage")?, rows.max(1), widths)
    }
}

pub struct Stage;

impl Stage {
    pub fn carve(region: Buffer, rows: usize, widths: &[usize]) -> Result<Vec<Buffer>> {
        let mut offset = 0usize;
        widths
            .iter()
            .map(|&width| {
                let bytes = rows * width;
                let v = crate::shared::prefix::view(region, offset, bytes)?;
                offset += align(bytes as u64) as usize;
                Ok(v)
            })
            .collect()
    }
}

/// Lifecycle state of [`MtpDraftStaging`]'s pinned host storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftStagingState {
    /// Quiescent: no async H2D copies from this staging are in flight; safe to reuse and free.
    Idle,
    /// At least one async H2D copy was enqueued (or attempted) in the active round and consumer
    /// stream(s) have not yet proven quiescent. Each `(step, plane)` slice is single-use, new
    /// rounds fail closed, and dropping in this state retains/quarantines the pinned storage.
    InFlight,
    /// A previous draft round failed or unwound before consumer streams drained; NO slice may be
    /// written or reused until ordered recovery drains cleanly, and dropping retains/quarantines
    /// the pinned storage rather than freeing host memory behind live GPU DMA.
    Dirty,
    /// Ordered recovery drain failed (or staging was dropped while unreleased); permanently
    /// unavailable for reuse and permanently retained (never freed).
    Retained,
}

/// Per-step pinned host staging (`nemochonk.mtp.draft.staging`) for device-side MTP
/// drafting (`step = 0..MTP_MAX_DRAFTS`): each step owns disjoint pinned slices for
/// every host-written MTP plane so depth-3 enqueue issues asynchronous H2D copies into
/// the fixed graphed device operands with zero inter-step `cudaEventSynchronize` waits.
pub struct MtpDraftStaging<'a> {
    /// Wrapped in [`ManuallyDrop`] so [`Drop`] never frees host memory while GPU DMA may still
    /// read it (`state != Idle` or library quarantined after failed drain).
    allocation: ManuallyDrop<HostAllocation<'a>>,
    step_stride: usize,
    planes: BTreeMap<&'static str, (usize, usize, u8)>,
    state: Cell<DraftStagingState>,
    used_slices: Cell<u32>,
}

impl<'a> MtpDraftStaging<'a> {
    pub fn allocate(
        library: &'a NativeLibrary,
        cfg: &NemoChonkConfig,
        context: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        let step_planes =
            workspace::mtp_draft_staging_step_planes(cfg, decode_rows as u64, context as u64)?;
        let (carved, step_stride) = carve_list(&step_planes)?;
        let expected_step =
            workspace::mtp_draft_staging_step_bytes(cfg, decode_rows as u64, context as u64)?;
        ensure!(
            step_stride as u64 == expected_step,
            "NemoChonk MTP draft staging step carves {step_stride} B of a {expected_step} B charge"
        );
        let steps = usize::try_from(workspace::MTP_MAX_DRAFTS)?;
        ensure!(
            steps
                .checked_mul(carved.len())
                .is_some_and(|bits| bits <= u32::BITS as usize),
            "NemoChonk MTP draft staging slice count ({steps} x {}) exceeds tracking bitmask",
            carved.len()
        );
        let total = step_stride
            .checked_mul(steps)
            .context("NemoChonk MTP draft staging total overflows")?;
        let charged = workspace::mtp_draft_staging_bytes(cfg, decode_rows as u64, context as u64)?;
        ensure!(
            total as u64 == charged,
            "NemoChonk MTP draft staging carves {total} B of a {charged} B charge"
        );
        let allocation =
            HostAllocation::new(library, total, Tag::staging("nemochonk.mtp.draft.staging"))?;
        let planes = carved
            .into_iter()
            .enumerate()
            .map(|(plane_idx, (name, offset, bytes))| (name, (offset, bytes, plane_idx as u8)))
            .collect();
        Ok(Self {
            allocation: ManuallyDrop::new(allocation),
            step_stride,
            planes,
            state: Cell::new(DraftStagingState::Idle),
            used_slices: Cell::new(0),
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.allocation.buffer.bytes
    }

    pub fn state(&self) -> DraftStagingState {
        self.state.get()
    }

    /// Fail closed unless this staging buffer is quiescent (`Idle`) and its native library has not
    /// been quarantined after a failed drain.
    pub fn ensure_idle(&self) -> Result<()> {
        ensure!(
            !self.allocation.library.is_quarantined_after_failed_drain(),
            "NemoChonk MTP draft staging unavailable: native library is quarantined after failed drain"
        );
        match self.state.get() {
            DraftStagingState::Idle => {
                ensure!(
                    self.used_slices.get() == 0,
                    "NemoChonk MTP draft staging has unreleased slices while Idle"
                );
                Ok(())
            }
            DraftStagingState::InFlight => bail!(
                "NemoChonk MTP draft staging is in flight and cannot be reused before consumer streams drain"
            ),
            DraftStagingState::Dirty => bail!(
                "NemoChonk MTP draft staging is unreleased after an earlier error and cannot be reused before ordered recovery drains"
            ),
            DraftStagingState::Retained => bail!(
                "NemoChonk MTP draft staging is permanently retained/quarantined after a failed drain"
            ),
        }
    }

    fn step_slot(&self, step: usize, plane: &'static str) -> Result<(usize, usize, u32)> {
        let steps = usize::try_from(workspace::MTP_MAX_DRAFTS)?;
        ensure!(
            step < steps,
            "NemoChonk MTP draft staging step {step} outside 0..{steps}"
        );
        let &(offset, bytes, plane_idx) = self.planes.get(plane).ok_or(WorkspaceError::Plane {
            owner: "nemochonk.mtp.draft.staging",
            plane,
        })?;
        let start = step
            .checked_mul(self.step_stride)
            .and_then(|base| base.checked_add(offset))
            .context("NemoChonk MTP draft staging offset overflow")?;
        ensure!(
            start
                .checked_add(bytes)
                .is_some_and(|end| end <= self.allocation.buffer.bytes),
            "NemoChonk MTP draft staging range exceeds allocation"
        );
        let bit = step * self.planes.len() + usize::from(plane_idx);
        Ok((start, bytes, 1u32 << bit))
    }

    pub fn step_range(&self, step: usize, plane: &'static str) -> Result<(usize, usize)> {
        let (start, bytes, _) = self.step_slot(step, plane)?;
        Ok((start, bytes))
    }

    /// Copy `data` into step `step`'s disjoint pinned slice for `plane` and enqueue an
    /// asynchronous H2D copy into `dst` on `stream` without host synchronization.
    ///
    /// Marks this staging buffer [`DraftStagingState::InFlight`] and claims `(step, plane)` before
    /// issuing the async copy; reusing a claimed slice before drain or writing into `Dirty` /
    /// `Retained` staging fails closed.
    ///
    /// # Safety
    /// - `dst` and `stream` belong to the current device and remain live through stream drain.
    /// - No live GPU copy reads step `step`'s `plane` slice (each step `0..MTP_MAX_DRAFTS`
    ///   is used at most once per draft round and all consumer streams drain before reuse/drop).
    /// - Prior readers of `dst` are ordered before this copy on `stream`.
    pub unsafe fn upload(
        &self,
        library: &NativeLibrary,
        step: usize,
        plane: &'static str,
        dst: Buffer,
        data: &[u8],
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        ensure!(
            !library.is_quarantined_after_failed_drain()
                && !self.allocation.library.is_quarantined_after_failed_drain(),
            "NemoChonk MTP draft staging upload refused: native library is quarantined after failed drain"
        );
        match self.state.get() {
            DraftStagingState::Idle | DraftStagingState::InFlight => {}
            DraftStagingState::Dirty => bail!(
                "NemoChonk MTP draft staging upload refused: staging is unreleased after an earlier error"
            ),
            DraftStagingState::Retained => bail!(
                "NemoChonk MTP draft staging upload refused: staging is permanently retained after failed drain"
            ),
        }
        let (start, capacity, mask) = self.step_slot(step, plane)?;
        ensure!(
            self.used_slices.get() & mask == 0,
            "NemoChonk MTP draft staging step {step} plane {plane} slice is already in flight before drain"
        );
        if data.is_empty() {
            return Ok(());
        }
        ensure!(
            data.len() <= capacity && data.len() <= dst.bytes,
            "NemoChonk MTP draft staging step {step} plane {plane} upload of {} B exceeds {capacity}/{} B",
            data.len(),
            dst.bytes
        );
        let host_ptr = self.allocation.buffer.ptr.cast::<u8>().wrapping_add(start);
        // SAFETY: `[start..start + data.len())` lies inside the live pinned allocation and is
        // disjoint from every other step/plane slice and from any live GPU reader.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), host_ptr, data.len());
        }
        let src = CuteafdHostBuffer {
            ptr: host_ptr.cast(),
            bytes: data.len(),
            ..self.allocation.buffer
        };
        // Mark the slice and buffer in-flight BEFORE issuing the async H2D copy so any enqueue
        // error or unwind keeps this pinned storage unreleased until ordered recovery drains.
        self.used_slices.set(self.used_slices.get() | mask);
        self.state.set(DraftStagingState::InFlight);
        // SAFETY: pinned `src` survives until the round (or ordered recovery) drains all consumer
        // streams; `dst` is ordered on `stream`.
        unsafe { library.copy_host_buffer_h2d_async(dst, src, data.len(), stream) }
            .with_context(|| format!("NemoChonk MTP draft step {step} staging upload of {plane}"))
    }

    /// Seal an in-flight round as `Dirty` on error/unwind so no slice may be written until
    /// ordered recovery completes cleanly. Leaves `Idle`, `Dirty`, and `Retained` unchanged.
    pub fn mark_unreleased_on_error(&self) {
        if self.state.get() == DraftStagingState::InFlight {
            self.state.set(DraftStagingState::Dirty);
        }
    }

    /// Release this staging back to [`DraftStagingState::Idle`] ONLY after all consumer GPU
    /// streams (`head` and, on TP2, `rank 0`) have drained cleanly. Refuses to clear `Retained`.
    pub fn mark_drained(&self) -> Result<()> {
        ensure!(
            !self.allocation.library.is_quarantined_after_failed_drain(),
            "NemoChonk MTP draft staging cannot be marked drained: native library is quarantined"
        );
        ensure!(
            self.state.get() != DraftStagingState::Retained,
            "NemoChonk MTP draft staging is permanently retained after failed drain"
        );
        self.used_slices.set(0);
        self.state.set(DraftStagingState::Idle);
        Ok(())
    }

    /// Permanently quarantine/retain this pinned staging storage after a failed drain or
    /// un-drained drop so host memory backing live GPU DMA is never freed or reused.
    pub fn retain(&self) {
        self.state.set(DraftStagingState::Retained);
        self.allocation.library.quarantine_module_after_failed_drain();
    }

    /// Finalize staging state at the end of ordered terminal teardown:
    /// - `drained == true` releases `InFlight` / `Dirty` staging back to `Idle` (never clearing a
    ///   previously `Retained` / quarantined buffer).
    /// - `drained == false` permanently retains/quarantines the pinned storage.
    pub fn finish_terminal(&self, drained: bool) {
        if drained
            && self.state.get() != DraftStagingState::Retained
            && !self.allocation.library.is_quarantined_after_failed_drain()
        {
            self.used_slices.set(0);
            self.state.set(DraftStagingState::Idle);
        } else {
            self.retain();
        }
    }

    #[cfg(test)]
    pub(super) fn slice(&self, step: usize, plane: &'static str, len: usize) -> Result<&[u8]> {
        let (start, capacity) = self.step_range(step, plane)?;
        ensure!(len <= capacity, "slice {len} exceeds {capacity}");
        Ok(&self.allocation.bytes()[start..start + len])
    }
}

impl Drop for MtpDraftStaging<'_> {
    fn drop(&mut self) {
        if self.state.get() != DraftStagingState::Idle
            || self.allocation.library.is_quarantined_after_failed_drain()
        {
            // Pinned staging may still feed queued async H2D copies on GPU streams.
            // Retain/quarantine it irreversibly instead of freeing host memory backing live DMA.
            self.retain();
            tracing::error!(
                bytes = self.allocation.buffer.bytes,
                "retaining unreleased NemoChonk MTP pinned draft staging instead of freeing"
            );
            return;
        }
        // SAFETY: `state == Idle` and the native library is not quarantined; no GPU copy can
        // still read this pinned allocation.
        unsafe {
            ManuallyDrop::drop(&mut self.allocation);
        }
    }
}

/// GDP decode core scratch (`nemochonk.r{g}.gdp.scratch`), checked against manifest scratch.
pub fn gdp_scratch<'a>(
    device: Device<'a>,
    rank: usize,
    step: &RankStep<'_>,
    decode_rows: usize,
    manifest: usize,
) -> Result<Allocation<'a>> {
    let owner = owner(rank, "gdp.scratch");
    let charged = usize::try_from(step.gdp.decode_scratch_bytes(decode_rows as u64)?)?;
    if manifest > charged {
        return Err(WorkspaceError::Scratch {
            owner,
            program: "GDP decode core".into(),
            needed: manifest,
            charged,
        }
        .into());
    }
    Allocation::new(device, charged, Tag::workspace(owner))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::options::tests::nano_config;
    use cuteafd_loader_nemochonk::families::nemochonk::cache::GdpLayout;

    #[test]
    fn carved_planes_tile_charged_extents_for_trunk_and_mtp() -> Result<()> {
        let cfg = nano_config();
        let step = RankStep {
            cfg: &cfg,
            gdp: GdpLayout::new(&cfg, 1)?,
            ranks: 1,
            has_dsa: true,
            context: 1_048_576,
            drafter: true,
        };
        for rows in [64usize, 128] {
            let (planes, bytes) = carve(&step, Phase::Decode, rows)?;
            assert_eq!(bytes as u64, step.decode_bytes(rows as u64)?);
            assert!(planes.windows(2).all(|w| w[0].1 + w[0].2 <= w[1].1 && w[1].1 % 256 == 0));
        }
        assert_eq!(carve(&step, Phase::Prefill, 4096)?.1 as u64, step.unit_bytes(4096)?);
        let mtp_list = workspace::mtp_planes(&cfg, 64, 4096, 1_048_576)?;
        assert_eq!(carve_list(&mtp_list)?.1 as u64, workspace::mtp_bytes(&cfg, 64, 4096, 1_048_576)?);
        let step_planes = workspace::mtp_draft_staging_step_planes(&cfg, 64, 1_048_576)?;
        let (step_carved, step_bytes) = carve_list(&step_planes)?;
        assert_eq!(step_bytes as u64, workspace::mtp_draft_staging_step_bytes(&cfg, 64, 1_048_576)?);
        assert_eq!(
            (step_bytes as u64) * workspace::MTP_MAX_DRAFTS,
            workspace::mtp_draft_staging_bytes(&cfg, 64, 1_048_576)?
        );
        assert!(step_carved.windows(2).all(|w| w[0].1 + w[0].2 <= w[1].1 && w[1].1 % 256 == 0));
        Ok(())
    }

    #[test]
    fn widened_views_stay_inside_their_plane() -> Result<()> {
        let cfg = nano_config();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let ws = Workspace::mtp(Device { library: &library, id: 0 }, &cfg, 256, 64, 64)?;
        let stride = cfg.dim * 2;
        let x = ws.rows("x", 0, 4, cfg.dim, 2)?;
        let wide = ws.widen(x, 16, stride)?;
        assert_eq!((wide.ptr, wide.bytes), (x.ptr, 16 * stride));
        assert_eq!(ws.widen(ws.rows("x", 0, 40, cfg.dim, 2)?, 16, stride)?.bytes, 40 * stride);
        assert!(ws.widen(x, 65, stride).is_err());
        assert!(ws.widen(ws.rows("x", 1, 4, cfg.dim, 2)?, 16, stride).is_err());
        Ok(())
    }

    #[test]
    fn mtp_draft_staging_drop_while_in_flight_or_dirty_retains_without_freeing() -> Result<()> {
        use crate::shared::memory::device::Stream;

        let cfg = nano_config();
        let context = 4 * 64;
        let decode_rows = 8usize;

        // 1. Dropping directly while `InFlight` (e.g. unexpected unwind) MUST retain/quarantine
        //    pinned host memory without calling `free_host_buffer`.
        for mark_dirty in [false, true] {
            let fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let ws = Workspace::mtp(device, &cfg, context, decode_rows, decode_rows)?;
            let staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
            assert_eq!(staging.state(), DraftStagingState::Idle);
            // SAFETY: fixture device 0, `ws`, `staging`, and `stream` are live; test drops
            // `staging` while `InFlight`/`Dirty` to verify quarantine retention.
            unsafe {
                staging.upload(
                    &library,
                    0,
                    "seqlens",
                    ws.plane("seqlens")?,
                    &1i32.to_le_bytes(),
                    stream.raw,
                )?;
            }
            assert_eq!(staging.state(), DraftStagingState::InFlight);
            if mark_dirty {
                staging.mark_unreleased_on_error();
                assert_eq!(staging.state(), DraftStagingState::Dirty);
            }
            assert!(!library.is_quarantined_after_failed_drain());
            let frees_before = fixture.events()?.matches('F').count();
            drop(staging);
            assert_eq!(
                fixture.events()?.matches('F').count(),
                frees_before,
                "dropping unreleased staging (dirty={mark_dirty}) must not free pinned host storage"
            );
            assert!(
                library.is_quarantined_after_failed_drain(),
                "dropping unreleased staging (dirty={mark_dirty}) must quarantine the library"
            );
        }

        // 2. Positive control: dropping after stream drain + `mark_drained()` frees cleanly.
        {
            let fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let ws = Workspace::mtp(device, &cfg, context, decode_rows, decode_rows)?;
            let staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
            // SAFETY: fixture device 0, `ws`, `staging`, and `stream` are live; `stream.drain()`
            // completes before `mark_drained()` and `drop(staging)`.
            unsafe {
                staging.upload(
                    &library,
                    0,
                    "seqlens",
                    ws.plane("seqlens")?,
                    &1i32.to_le_bytes(),
                    stream.raw,
                )?;
            }
            stream.drain()?;
            staging.mark_drained()?;
            assert_eq!(staging.state(), DraftStagingState::Idle);
            let frees_before = fixture.events()?.matches('F').count();
            drop(staging);
            assert_eq!(
                fixture.events()?.matches('F').count(),
                frees_before + 1,
                "dropping cleanly drained Idle staging must free pinned host storage"
            );
            assert!(!library.is_quarantined_after_failed_drain());
        }

        Ok(())
    }
}
