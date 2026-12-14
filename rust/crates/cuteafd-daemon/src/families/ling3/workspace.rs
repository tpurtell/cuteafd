//! Per-rank step workspaces, one allocation each, sized and carved exactly as
//! the placement charges them (`loader/families/ling3/workspace.rs`
//! [`RankStep::planes`]): the decode/verify planes at `DECODE_ROWS`
//! (`ling3.r{g}.decode`), one prefill unit's per wave slot (`ling3.r{g}.unit.{w}`)
//! and the KDA decode core scratch (`ling3.r{g}.kda.scratch`).
//!
//! The `stage` plane is one region the KDA, MLA and FFN sub-steps of a layer
//! carve in turn ([`Stage`]); every other plane lives for the whole step.
//! Program scratch is checked against the bound manifests before any launch:
//! a program wider than its charged plane is refused, naming the owner.
use super::state::owner;
use crate::shared::memory::{device::{Allocation, Device}, Tag};
use anyhow::{Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader::families::ling3::{cache::{align, KdaLayout, KdaState}, workspace::{mtp_bytes, Phase, RankStep, MTP_UPLOADS},
    Ling3Config};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub(crate) enum WorkspaceError {
    #[error("Ling program {program} needs {needed} B of scratch but {owner} charges {charged} B")]
    Scratch { owner: &'static str, program: String, needed: usize, charged: usize },
    #[error("Ling {owner} has no plane {plane}")]
    Plane { owner: &'static str, plane: &'static str },
    #[error("Ling {owner} rows {first}+{rows} exceed its {capacity}-row planes")]
    Rows { owner: &'static str, first: usize, rows: usize, capacity: usize },
}

/// The planes the host writes during a step, where the owner has them.
const UPLOADS: [&str; 10] = ["tokens", "kda.slots", "kda.first", "mla.slots", "positions", "page_table", "seqlens",
    "cu_seqlens", "kda.tables", "step_header"];

/// Offsets of every plane (`(name, offset, bytes)`), each 256-aligned, and the total.
pub(crate) fn carve(step: &RankStep<'_>, phase: Phase, rows: usize) -> Result<(Vec<(&'static str, usize, usize)>, usize)> {
    let mut offset = 0usize;
    let mut out = Vec::new();
    for plane in step.planes(phase, rows as u64)? {
        let bytes = usize::try_from(plane.bytes)?;
        out.push((plane.name, offset, bytes));
        offset = offset.checked_add(usize::try_from(align(plane.bytes))?).context("Ling workspace overflow")?;
    }
    Ok((out, offset))
}

/// One phase's step workspace on one rank.
pub(crate) struct Workspace<'a> {
    pub owner: &'static str,
    pub phase: Phase,
    /// Row capacity of every activation plane.
    pub rows: usize,
    allocation: Allocation<'a>,
    planes: BTreeMap<&'static str, Buffer>,
}

impl<'a> Workspace<'a> {
    /// Allocate the `name` owner (`decode` or `unit.{w}`) of `rank`, exactly the charged extent.
    pub(crate) fn allocate(device: Device<'a>, rank: usize, name: &str, step: &RankStep<'_>, phase: Phase, rows: usize)
        -> Result<Self> {
        let owner = owner(rank, name);
        let (carved, bytes) = carve(step, phase, rows)?;
        let charged = match phase {
            Phase::Decode => step.decode_bytes(rows as u64)?,
            Phase::Prefill => step.unit_bytes(rows as u64)?,
        };
        anyhow::ensure!(bytes as u64 == charged, "Ling {owner} carves {bytes} B of a {charged} B charge");
        let allocation = Allocation::new(device, bytes, Tag::workspace(owner))?;
        let planes = carved.into_iter().map(|(plane, offset, bytes)|
            Ok((plane, crate::shared::prefix::view(allocation.buffer, offset, bytes)?))).collect::<Result<_>>()?;
        Ok(Self { owner, phase, rows, allocation, planes })
    }

    /// The NextN step owner (`ling3.mtp.scratch`, one allocation): the whole-head decode planes
    /// at `rows`, then the `capture` plane of `capture_rows` final-normed BF16 hidden rows of one
    /// prefill call; exactly the placement's `workspace::mtp_bytes`.
    pub(crate) fn mtp(device: Device<'a>, cfg: &Ling3Config, context: usize, rows: usize, capture_rows: usize)
        -> Result<Self> {
        let owner = cuteafd_ffi::memory_ledger::intern("ling3.mtp.scratch");
        let step = RankStep { cfg, kda: KdaLayout::new(cfg, 1, KdaState::F32)?, ranks: 1, mla: true,
            context: context as u64, drafter: true };
        let (mut carved, bytes) = carve(&step, Phase::Decode, rows)?;
        let capture = capture_rows.checked_mul(cfg.hidden * 2).context("Ling MTP capture overflow")?;
        carved.push(("capture", bytes, capture));
        let total = bytes + usize::try_from(align(capture as u64))?;
        let charged = mtp_bytes(cfg, rows as u64, capture_rows as u64, context as u64)?;
        anyhow::ensure!(total as u64 == charged, "Ling {owner} carves {total} B of a {charged} B charge");
        let allocation = Allocation::new(device, total, Tag::workspace(owner))?;
        let planes = carved.into_iter().map(|(plane, offset, bytes)|
            Ok((plane, crate::shared::prefix::view(allocation.buffer, offset, bytes)?))).collect::<Result<_>>()?;
        Ok(Self { owner, phase: Phase::Decode, rows, allocation, planes })
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize { self.allocation.buffer.bytes }

    pub(crate) fn plane(&self, plane: &'static str) -> Result<Buffer> {
        Ok(*self.planes.get(plane).ok_or(WorkspaceError::Plane { owner: self.owner, plane })?)
    }

    /// Reserve the pinned staging of every host-written plane at its whole extent on `stream`,
    /// before readiness: staging never grows, so the first step must not size it.
    ///
    /// # Safety
    /// `stream` is live on this workspace's device, which is current.
    pub(crate) unsafe fn reserve_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in UPLOADS.iter().filter_map(|plane| self.planes.get(plane)) {
            // SAFETY: the plane is this allocation's; nothing is queued on it yet.
            unsafe { library.reserve_h2d_ordered(*plane, stream)? };
        }
        Ok(())
    }

    /// As [`Self::reserve_uploads`], for the planes the host writes in a NextN step.
    ///
    /// # Safety
    /// As [`Self::reserve_uploads`].
    pub(crate) unsafe fn reserve_mtp_uploads(&self, library: &NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        for plane in MTP_UPLOADS {
            // SAFETY: the plane is this allocation's; nothing is queued on it yet.
            unsafe { library.reserve_h2d_ordered(self.plane(plane)?, stream)? };
        }
        Ok(())
    }

    /// Upload `data` to the start of a reserved `plane`, ordered on `stream`.
    ///
    /// # Safety
    /// As [`NativeLibrary::copy_h2d_reserved`]: every reader of the plane is ordered on `stream`.
    pub(crate) unsafe fn upload(&self, library: &NativeLibrary, plane: &'static str, data: &[u8],
        stream: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: forwarded; the plane is live for this workspace's lifetime.
        unsafe { library.copy_h2d_reserved(self.plane(plane)?, data, stream) }
            .with_context(|| format!("Ling {} upload of {plane}", self.owner))
    }

    /// Rows `first..first + rows` of a `[capacity, width]` plane of `element`-byte values.
    pub(crate) fn rows(&self, plane: &'static str, first: usize, rows: usize, width: usize, element: usize)
        -> Result<Buffer> {
        if first + rows > self.rows {
            return Err(WorkspaceError::Rows { owner: self.owner, first, rows, capacity: self.rows }.into());
        }
        let stride = width * element;
        crate::shared::prefix::view(self.plane(plane)?, first * stride, rows * stride)
    }

    /// Refuse a bound program whose manifest scratch exceeds the charged plane.
    pub(crate) fn require_scratch(&self, program: &str, needed: usize) -> Result<()> {
        let charged = self.plane("scratch")?.bytes;
        if needed > charged {
            return Err(WorkspaceError::Scratch { owner: self.owner, program: program.into(), needed, charged }.into());
        }
        Ok(())
    }

    /// The stage region carved for one sub-step at `rows` rows.
    pub(crate) fn stage(&self, rows: usize, widths: &[usize]) -> Result<Vec<Buffer>> {
        Stage::carve(self.plane("stage")?, rows.max(1), widths)
    }
}

/// Sub-planes of the shared stage region: `widths` are row byte widths, each
/// sub-plane `rows x width` 256-aligned, in order from the region start.
pub(crate) struct Stage;

impl Stage {
    pub(crate) fn carve(region: Buffer, rows: usize, widths: &[usize]) -> Result<Vec<Buffer>> {
        let mut offset = 0usize;
        widths.iter().map(|&width| {
            let bytes = rows * width;
            let view = crate::shared::prefix::view(region, offset, bytes)?;
            offset += align(bytes as u64) as usize;
            Ok(view)
        }).collect()
    }
}

/// The KDA decode core scratch owner: exactly the manifest's decode scratch.
pub(crate) fn kda_scratch<'a>(device: Device<'a>, rank: usize, step: &RankStep<'_>, decode_rows: usize,
    manifest: usize) -> Result<Allocation<'a>> {
    let owner = owner(rank, "kda.scratch");
    let charged = usize::try_from(step.kda.decode_scratch_bytes(decode_rows as u64)?)?;
    if manifest > charged {
        return Err(WorkspaceError::Scratch { owner, program: "KDA decode core".into(), needed: manifest, charged }.into());
    }
    Allocation::new(device, charged, Tag::workspace(owner))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::families::ling3::{cache::{KdaLayout, KdaState}, Ling3Config};

    fn cfg() -> Ling3Config { super::super::options::tests::config() }

    fn step(cfg: &Ling3Config, ranks: usize, drafter: bool) -> RankStep<'_> {
        RankStep { cfg, kda: KdaLayout::new(cfg, ranks, KdaState::F32).unwrap(), ranks: ranks as u64, mla: true,
            context: 262_144, drafter }
    }

    /// The carved extent is the placement's charge for every owner and width.
    #[test]
    fn carved_planes_tile_the_charged_extent() -> Result<()> {
        let cfg = cfg();
        for ranks in [1, 2] {
            for drafter in [false, true] {
                let s = step(&cfg, ranks, drafter);
                for rows in [64usize, 128] {
                    let (planes, bytes) = carve(&s, Phase::Decode, rows)?;
                    assert_eq!(bytes as u64, s.decode_bytes(rows as u64)?);
                    assert!(planes.windows(2).all(|w| w[0].1 + w[0].2 <= w[1].1 && w[1].1 % 256 == 0));
                }
                for rows in [1024usize, 2752, 4096] {
                    assert_eq!(carve(&s, Phase::Prefill, rows)?.1 as u64, s.unit_bytes(rows as u64)?);
                }
            }
        }
        Ok(())
    }

    /// The NextN owner carves the placement's charge: decode planes, then the prefill capture;
    /// its stage plane holds the `[rows, 2 x hidden]` `eh_proj` input.
    #[test]
    fn mtp_owner_carves_its_charge() -> Result<()> {
        let cfg = cfg();
        for (rows, capture) in [(64usize, 2752 * 3), (128, 4096)] {
            let s = step(&cfg, 1, true);
            let (planes, bytes) = carve(&s, Phase::Decode, rows)?;
            assert_eq!(bytes as u64 + align((capture * cfg.hidden * 2) as u64),
                mtp_bytes(&cfg, rows as u64, capture as u64, 262_144)?);
            let stage = planes.iter().find(|p| p.0 == "stage").unwrap().2;
            assert!(stage >= rows * 2 * cfg.hidden * 2);
        }
        Ok(())
    }

    /// The first serve died here: its 32-row prompt sized the staging and a 35-row prompt was refused.
    #[test]
    fn uploads_take_every_width_after_a_shorter_first_one() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 64 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let cfg = cfg();
        let s = step(&cfg, 1, true);
        let stream = 1usize as *mut std::ffi::c_void;
        for (name, phase) in [("decode", Phase::Decode), ("unit.0", Phase::Prefill)] {
            let ws = Workspace::allocate(device, 0, name, &s, phase, 64)?;
            // SAFETY: CPU fixture with a synthetic stream; every copy completes at once.
            let put = |plane, data: &[u8]| unsafe { ws.upload(&library, plane, data, stream) };
            assert!(put("tokens", &[1; 4]).is_err(), "an unreserved plane never allocates inside a step");
            // SAFETY: as above.
            unsafe { ws.reserve_uploads(&library, stream)? };
            for plane in UPLOADS.into_iter().filter(|plane| ws.planes.contains_key(plane)) {
                let extent = ws.plane(plane)?.bytes;
                for bytes in [extent / 2, (extent / 2 + 4).min(extent), 4, extent] {
                    let data: Vec<u8> = (0..bytes).map(|i| (i * 7 + bytes) as u8).collect();
                    put(plane, &data)?;
                    let mut read = vec![0; bytes];
                    library.copy_d2h_quiescent(&mut read, crate::shared::prefix::view(ws.plane(plane)?, 0, bytes)?)?;
                    assert_eq!(read, data, "{name} {plane} {bytes}");
                }
                assert!(put(plane, &vec![0; extent + 4]).is_err(), "{name} {plane}");
            }
        }
        fixture.finish_ordered_uploads(&library)
    }

    /// Each sub-step's stage carve fits the charged stage plane (the widest sub-step).
    #[test]
    fn stage_sub_planes_fit_the_charged_stage() -> Result<()> {
        let cfg = cfg();
        let s = step(&cfg, 1, false);
        let planes = s.planes(Phase::Decode, 64)?;
        let stage = planes.iter().find(|p| p.name == "stage").unwrap().bytes as usize;
        let region = Buffer { ptr: 0x1000 as *mut _, bytes: stage, device_id: 0, flags: 0 };
        for widths in [super::super::layers::kda_stage(&cfg, 1), super::super::layers::mla_stage(&cfg),
            super::super::layers::ffn_stage(&cfg, 1)] {
            let views = Stage::carve(region, 64, &widths)?;
            let end = views.last().map(|v| v.ptr as usize + v.bytes - 0x1000).unwrap();
            assert!(end <= stage, "{widths:?}");
        }
        Ok(())
    }
}
