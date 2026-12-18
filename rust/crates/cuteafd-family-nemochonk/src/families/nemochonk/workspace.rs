//! Per-rank step workspaces (`nemochonk.r{g}.decode`, `.unit.{w}`, `.gdp.scratch`,
//! `nemochonk.mtp.scratch`), carved byte-for-byte from `cuteafd-loader-nemochonk`
//! (`RankStep::planes` and `workspace::mtp_planes`).
use super::state::owner;
use crate::shared::memory::{
    device::{Allocation, Device},
    HostAllocation, Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::align,
    config::NemoChonkConfig,
    workspace::{self, Phase, Plane, RankStep, MTP_UPLOADS},
};
use std::cell::Cell;
use std::collections::BTreeMap;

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

pub struct Workspace<'a> {
    pub owner: &'static str,
    pub phase: Phase,
    pub rows: usize,
    _allocation: Allocation<'a>,
    planes: BTreeMap<&'static str, Buffer>,
    /// Block index whose DSA FP8 indexer last populated `topk_indices` in this step.
    last_indexer_block: Cell<Option<usize>>,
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
    /// `stream` is live on this workspace's device, which is current.
    pub unsafe fn reserve_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in UPLOADS.iter().filter_map(|p| self.planes.get(p)) {
            unsafe { library.reserve_h2d_ordered(*plane, stream)? };
        }
        Ok(())
    }

    /// # Safety
    /// `stream` is live on this workspace's device, which is current.
    pub unsafe fn reserve_mtp_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in MTP_UPLOADS {
            unsafe { library.reserve_h2d_ordered(self.plane(plane)?, stream)? };
        }
        Ok(())
    }

    /// # Safety
    /// Every reader of `plane` is ordered on `stream`.
    pub unsafe fn upload(
        &self,
        library: &NativeLibrary,
        plane: &'static str,
        data: &[u8],
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        unsafe { library.copy_h2d_reserved(self.plane(plane)?, data, stream) }
            .with_context(|| format!("NemoChonk {} upload of {plane}", self.owner))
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

/// Per-step pinned host staging (`nemochonk.mtp.draft.staging`) for device-side MTP
/// drafting (`step = 0..MTP_MAX_DRAFTS`): each step owns disjoint pinned slices for
/// every host-written MTP plane so depth-3 enqueue issues asynchronous H2D copies into
/// the fixed graphed device operands with zero inter-step `cudaEventSynchronize` waits.
pub struct MtpDraftStaging<'a> {
    allocation: HostAllocation<'a>,
    step_stride: usize,
    planes: BTreeMap<&'static str, (usize, usize)>,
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
        let total = step_stride
            .checked_mul(steps)
            .context("NemoChonk MTP draft staging total overflows")?;
        let charged = workspace::mtp_draft_staging_bytes(cfg, decode_rows as u64, context as u64)?;
        ensure!(
            total as u64 == charged,
            "NemoChonk MTP draft staging carves {total} B of a {charged} B charge"
        );
        let allocation = HostAllocation::new(library, total, Tag::staging("nemochonk.mtp.draft.staging"))?;
        let planes = carved
            .into_iter()
            .map(|(name, offset, bytes)| (name, (offset, bytes)))
            .collect();
        Ok(Self {
            allocation,
            step_stride,
            planes,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.allocation.buffer.bytes
    }

    pub fn step_range(&self, step: usize, plane: &'static str) -> Result<(usize, usize)> {
        let steps = usize::try_from(workspace::MTP_MAX_DRAFTS)?;
        ensure!(
            step < steps,
            "NemoChonk MTP draft staging step {step} outside 0..{steps}"
        );
        let &(offset, bytes) = self.planes.get(plane).ok_or(WorkspaceError::Plane {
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
        Ok((start, bytes))
    }

    /// Copy `data` into step `step`'s disjoint pinned slice for `plane` and enqueue an
    /// asynchronous H2D copy into `dst` on `stream` without host synchronization.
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
        if data.is_empty() {
            return Ok(());
        }
        let (start, capacity) = self.step_range(step, plane)?;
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
        // SAFETY: pinned `src` survives until the round drains consumer streams; `dst` is ordered on `stream`.
        unsafe { library.copy_host_buffer_h2d_async(dst, src, data.len(), stream) }
            .with_context(|| format!("NemoChonk MTP draft step {step} staging upload of {plane}"))
    }

    #[cfg(test)]
    pub(super) fn slice(&self, step: usize, plane: &'static str, len: usize) -> Result<&[u8]> {
        let (start, capacity) = self.step_range(step, plane)?;
        ensure!(len <= capacity, "slice {len} exceeds {capacity}");
        Ok(&self.allocation.bytes()[start..start + len])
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
}
