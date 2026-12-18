//! Per-rank step workspaces (`nemochonk.r{g}.decode`, `.unit.{w}`, `.gdp.scratch`,
//! `nemochonk.mtp.scratch`), carved byte-for-byte from `cuteafd-loader-nemochonk`
//! (`RankStep::planes` and `workspace::mtp_planes`).
use super::state::owner;
use crate::shared::memory::{
    device::{Allocation, Device},
    Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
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
        Ok(())
    }
}
