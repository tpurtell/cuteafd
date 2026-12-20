//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the two seal programs a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs. Names, operands
//! and geometry follow the shared GQA sealers and the Qwen4 `attn_post_c` BMS writer of
//! sparkinfer `8326bdd8` (`b12x/integration/cuteafd/gqa_bms_seal.py`, RFC #402 Appendix C):
//! - its record writers and attention readers take the K1 programs' operands; a writer then
//!   [`WRITER_POINTERS`] (`staging`, `staging_slots`, `launch_rows`) and, after its K1
//!   scalars, [`writer_scalars`] (`staging_slot_stride`, `launch_rows_stride`: `C` in prefill,
//!   0 in decode, where it writes no launch rows);
//! - `{prefix}_bms_seal{suffix}` ([`SEAL_POINTERS`], `compile_gqa_bms_seal_aot`): one plane of
//!   one layer from persistent open-page staging, for decode and verify commits, the page a
//!   mid-page prefill resumes and the call's open tail page;
//! - `{prefix}_bms_seal_from{suffix}` ([`SEAL_FROM_POINTERS`],
//!   `compile_gqa_bms_seal_from_launch_rows_aot`): the complete interior pages of a prefill unit,
//!   from the packed launch rows ([`cuteafd_core::BmsLaunchRows`], `[rows, C]` BF16). One
//!   launch-rows scratch serves every layer, so a layer's seals are enqueued before the next
//!   layer's writer (the families seal around each layer's attention on its stream).
//!
//! [`BmsSeal::start`] picks the source per page ([`FROM_STAGING`] or a launch row), so the
//! choice stays in `cuteafd_core::prefill_seal_rows`.
//!
//! MLA families take the same seal launches over latent pages through [`bind_mla`]
//! ([`cuteafd_core::MlaSealOwner`], sparkinfer `mla_bms.py`): the open-page writer, the staging
//! seal and the launch-row seal of each latent page geometry, one [`RankSealer`] per rank whose
//! [`SealPages`] says which of a request's pages the rank holds.
//!
//! A family serves a BMS layout only when its manifest exports every one of them
//! ([`require_exported`]); otherwise the launch fails closed before any allocation.
//!
//! The names, operands and refusal live in `cuteafd_core` beside the page rules, so a family's
//! planner refuses the same launch its runtime would.
use super::bms_seal::{BmsPageSealer, BmsSeal, PrefillSealer, SealSite, FROM_STAGING};
use crate::shared::memory::device::Device;
use crate::shared::prefix::PrefixCopies;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, BmsPageLayout, BmsSplitResumeNotSynced, BmsStaging, GqaBmsKvLayout,
    MlaBmsProgram, MlaKvLayout, MlaSealOwner, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;

pub use cuteafd_core::{bms_seal_name as seal_name, bms_seal_names as seal_names, require_bms_exported as require_exported, KV_BMS_SEAL_FROM_POINTERS as SEAL_FROM_POINTERS,
    KV_BMS_SEAL_POINTERS as SEAL_POINTERS, KV_BMS_WRITER_POINTERS as WRITER_POINTERS};

/// The scalars a BMS record writer takes after its K1 program's: `staging_slot_stride`
/// ([`staging_slot_stride`]) and `launch_rows_stride`, `channels` BF16 elements between
/// launch rows in prefill and 0 in decode and verify (no launch rows written).
pub fn writer_scalars(staging: BmsStaging, prefill: bool) -> Result<[Scalar; 2]> {
    Ok([Scalar::I64(staging_slot_stride(staging)?), Scalar::I64(launch_rows_stride(staging, prefill)?)])
}

/// The writer's `launch_rows_stride`: one staged row's channels in prefill, 0 otherwise.
pub fn launch_rows_stride(staging: BmsStaging, prefill: bool) -> Result<i64> {
    let stride = if prefill { i64::try_from(staging.channels)? } else { 0 };
    ensure!(stride % 8 == 0, "BMS launch rows stride {stride} is not a multiple of 8 BF16");
    Ok(stride)
}

/// The `staging_slot_stride` scalar a BMS record writer takes after its K1 program's, and the
/// staging seal takes: BF16 elements between request slots of one layer's staging (a multiple
/// of 8).
pub fn staging_slot_stride(staging: BmsStaging) -> Result<i64> {
    let elements = staging.slot_bytes()? / 2;
    ensure!(elements % 8 == 0, "BMS staging slot stride {elements} is not a multiple of 8 BF16");
    Ok(i64::try_from(elements)?)
}

/// A BMS writer's operands: its K1 program's, then [`WRITER_POINTERS`].
pub fn writer_pointers(base: &[&'static str]) -> Vec<&'static str> {
    base.iter().chain(WRITER_POINTERS).copied().collect()
}

/// The geometry both seal exports of one plane bake (`gqa_bms_seal.py` `_bms_geometry_dict`),
/// checked against the family's storage before binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealGeometry {
    /// The sealed record's value: the launch value for a `[K|V]` row page (`i4m`, `i8:i4m`),
    /// `i4m` (`i4mr`) for one plane of planar pages.
    pub kv_format: &'static str,
    /// KV heads of the rank's record, and its key and value dims (`v_dim` 0: one plane).
    pub kv_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    /// The sealed plane's pages: rows, token record and header bytes.
    pub page: BmsPageLayout,
    /// BF16 channels of one staged (and launch) row: every BMS channel of the layer (a planar
    /// plane reads its own channels at its offset inside the row).
    pub channels: usize,
}

pub use cuteafd_core::{KV_BMS_SEAL_FROM_MODE as SEAL_FROM_MODE, KV_BMS_SEAL_MODE as SEAL_MODE};

/// How a family's BMS layer owns the pages its seals write; the one place a seal geometry and
/// its planes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealOwner {
    /// One `[K|V]` record per token whose page holds both header planes (Muse, MiMo): one
    /// seal per layer over its `[K|V]` (`[V]` for `i8:i4m`) staging rows.
    Rows { layout: GqaBmsKvLayout, kv_heads: usize, k_dim: usize, v_dim: usize },
    /// Independent K and V pools of `dim`-wide heads (MiniMax, Step-5 CSA): each plane with
    /// means seals as a one-plane `i4m` (`i4mr`) page (`v_dim` 0), reading its `kv_heads x dim`
    /// channels at its offset inside the `[K|V]` (`[V]`) staging rows. `named` is the format
    /// the exports' geometry names (`gqa_bms_seal.py` `geometry_kv_format`): the plane's own
    /// (MiniMax) or the pool's (Step-5).
    Planes { layout: GqaBmsKvLayout, kv_heads: usize, dim: usize, named: GqaBmsKvLayout },
}

impl SealOwner {
    /// The underlying BMS KV layout of this owner (preserves rotation for diagnostics and
    /// sealer-suffix validation).
    pub const fn layout(self) -> GqaBmsKvLayout {
        match self {
            Self::Rows { layout, .. } | Self::Planes { layout, .. } => layout,
        }
    }

    /// Map a family's BMS program suffix to its unrotated sealer cubin suffix strictly for
    /// sealer lookup (`_kv_i4mr` -> `_kv_i4m`, `_kv_i8_i4mr` -> `_kv_i8_i4m`, preserving any
    /// trailing family tag such as `_tp2`).
    ///
    /// Confined strictly to `SealOwner` cubin lookup (RFC #493 §2.3); mismatches against
    /// `self.layout()` are never rewritten and fail closed in `validate_seal_spec`.
    pub fn sealer_suffix<'s>(&self, suffix: &'s str) -> std::borrow::Cow<'s, str> {
        let layout = self.layout();
        if layout.rotated() {
            let rotated = layout.program_suffix();
            let base = layout.unrotated_sealer_base().program_suffix();
            if let Some(tail) = suffix.strip_prefix(rotated) {
                return std::borrow::Cow::Owned(format!("{base}{tail}"));
            }
        }
        std::borrow::Cow::Borrowed(suffix)
    }

    /// BF16 channels of one staged (and launch) row (`C`).
    pub const fn channels(self) -> usize {
        match self {
            Self::Rows { layout, kv_heads, k_dim, v_dim } => layout.channels(kv_heads, k_dim, v_dim),
            Self::Planes { layout, kv_heads, dim, .. } => layout.channels(kv_heads, dim, dim),
        }
    }

    /// The geometry both seal exports of this owner bake (mapping rotated layouts strictly to
    /// their exact unrotated sealer base for sealer cubin lookup only; RFC #493 §2.3).
    pub fn geometry(self) -> SealGeometry {
        let channels = self.channels();
        match self {
            Self::Rows { layout, kv_heads, k_dim, v_dim } => {
                let sealer = layout.unrotated_sealer_base();
                SealGeometry { kv_format: sealer.label(), kv_heads, k_dim, v_dim,
                    page: BmsPageLayout::gqa_rows(sealer, kv_heads, k_dim, v_dim, KV_BMS_SEAL_ROWS), channels }
            }
            Self::Planes { layout, kv_heads, dim, named } => {
                let sealer = layout.unrotated_sealer_base();
                let [_, value] = BmsPageLayout::gqa_planes(sealer, kv_heads, dim, KV_BMS_SEAL_ROWS);
                SealGeometry { kv_format: named.unrotated_sealer_base().label(), kv_heads, k_dim: dim, v_dim: 0, page: value, channels }
            }
        }
    }

    /// The first channel inside a staged row of each sealed plane, in pool order: the row
    /// record; or the K plane (when the keys carry means), then the V plane.
    pub fn plane_channels(self) -> Vec<usize> {
        match self {
            Self::Rows { .. } => vec![0],
            Self::Planes { layout, kv_heads, dim, .. } =>
                if layout.key_means() { vec![0, kv_heads * dim] } else { vec![0] },
        }
    }

    /// One BMS layer's seal planes: its staging at slot 0, the launch rows, and the pool of each
    /// sealed plane in [`Self::plane_channels`] order, every pool a whole number of pages.
    pub fn layer_planes(self, staging: *mut c_void, rows: *mut c_void, pools: &[Buffer]) -> Result<Vec<SealPlane>> {
        let channels = self.plane_channels();
        ensure!(pools.len() == channels.len(), "BMS layer of {} sealed planes given {} pools", channels.len(), pools.len());
        let stride = self.geometry().page.stride();
        channels.iter().zip(pools).map(|(&channel, pool)| {
            ensure!(pool.bytes % stride == 0, "BMS pool of {} B is not whole {stride} B pages", pool.bytes);
            Ok(SealPlane { staging: staging.wrapping_byte_add(channel * 2), cache: pool.ptr,
                pages: i64::try_from(pool.bytes / stride)?, rows: rows.wrapping_byte_add(channel * 2) })
        }).collect()
    }
}

impl SealGeometry {
    /// Whether an export's `geometry` describes exactly these pages and staging rows, for the
    /// seal of `mode` ([`SEAL_MODE`], [`SEAL_FROM_MODE`]).
    pub fn matches(&self, geometry: &serde_json::Value, mode: &str) -> bool {
        geometry["mode"] == mode
            && geometry["kv_format"] == self.kv_format && geometry["kv_cache"] == self.kv_format
            && geometry["kv_heads"] == self.kv_heads && geometry["k_dim"] == self.k_dim
            && geometry["v_dim"] == self.v_dim
            && geometry["bms_version"] == KV_BMS_PAGE_VERSION && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == self.page.rows && geometry["block_rows"] == cuteafd_core::KV_BMS_BLOCK_ROWS
            && geometry["record_bytes"] == self.page.record
            && geometry["header_bytes"] == self.page.header
            && geometry["page_stride_bytes"] == self.page.stride()
            && geometry["staging_channels"] == self.channels && geometry["staging_row_bytes"] == self.channels * 2
    }
}

/// One owner's two bound seal programs.
pub struct SealPrograms<'a> {
    pub owner: SealOwner,
    pub staging: BoundProgram<'a>,
    pub from_rows: BoundProgram<'a>,
}

/// Verify one exported seal program's `ProgramSpec` against the shared GQA seal ABI and `owner`
/// (scalars, pointers, and all 15 `_bms_geometry_dict` keys). Called by [`bind_seals`] before
/// loading modules on the device.
pub fn validate_seal_spec(
    name: &str,
    from: bool,
    owner: SealOwner,
    spec: &cuteafd_ffi::programs::ProgramSpec,
) -> Result<()> {
    let geometry = owner.geometry();
    let (pointers, scalars, mode) = cuteafd_core::bms_seal_abi(from);
    ensure!(spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied()),
        "{name}: BMS seal pointers {:?} differ from {pointers:?}", spec.pointers);
    ensure!(spec.scalar_kinds == cuteafd_core::bms_seal_scalar_kinds(from),
        "{name}: BMS seal scalars {:?} differ from {scalars:?}", String::from_utf8_lossy(&spec.scalar_kinds));
    ensure!(geometry.matches(&spec.geometry, mode),
        "{name}: BMS seal geometry differs from {geometry:?}");
    Ok(())
}

/// Bind both seal programs of `prefix` and `suffix` on `device` (its modules load in that
/// device's context) after checking their operands, scalars and geometry against the shared
/// seal ABI and `owner`: the one binding every GQA family's seals take.
pub fn bind_seals<'a>(device: Device<'a>, programs: &Programs<'a>, prefix: &str, suffix: &str,
    owner: SealOwner) -> Result<SealPrograms<'a>> {
    let sealer_suffix = owner.sealer_suffix(suffix);
    let [staging, from_rows] = seal_names(prefix, &sealer_suffix);
    for (name, from) in [(&staging, false), (&from_rows, true)] {
        validate_seal_spec(name, from, owner, programs.spec(name)?)?;
    }
    device.run(|| Ok(SealPrograms { owner, staging: programs.bound(&staging, SEAL_POINTERS)?,
        from_rows: programs.bound(&from_rows, SEAL_FROM_POINTERS)? }))
}

/// A ContextSplit family's page synchronization: the hook that orders a sealed page's transfer
/// between its owner's seal and every peer's attention ([`SealPages::Parity`]).
pub trait SplitPageSync {
    /// Called by the owner rank's [`ProgramSealer`] right after it enqueued, before the
    /// attention of BMS layer `layer`, the staged seals of `pages` (the rank's own 64-row page
    /// ids): the pages a prefill unit resumed inside. Enqueue each page's transfer to every peer
    /// whose gathered attention reads it, whole (its 64 records and four headers, as sealed) or
    /// as the exact BF16 staging rows sealed again there, ordered after this rank's seal stream
    /// and before that attention.
    fn sync(&self, layer: usize, pages: &[i32]) -> Result<()>;
}

/// How one rank's pools hold the 64-row pages a seal names ([`BmsSeal::unit`], [`BmsSeal::row`]):
/// the rank-local page map of the shared seal contract. Page ids, and the `num_pages` every seal
/// launch bounds them with, count the rank's own 64-row pages.
pub enum SealPages<'a> {
    /// The rank holds every pool page whole, `pool_rows` rows each (`pool_rows / 64` consecutive
    /// 64-row pages): every GQA family (64-row or 256-row pool pages) and every MLA launch that
    /// keeps a layer's pages on one rank.
    Whole { pool_rows: usize },
    /// ContextSplit parity shards (Kimi K3 and K3.1, Hy4 and Hy4-flash): of `ranks`, this `rank` holds the pool
    /// pages `unit % ranks == rank`, packed at its own page `unit / ranks`. A page's parity owner
    /// is the one rank that staged its open rows and wrote its launch rows, so each rank seals
    /// only the pages it holds and skips its peers'.
    ///
    /// Ordering a family must keep (codex's Kimi Wave D finding): a prefill unit that resumes
    /// inside a page seals it on its owner from the owner's staging *before* attention, and
    /// every peer whose gathered attention reads that page must see it sealed, so the owner's
    /// seal is followed by `sync` ([`SplitPageSync`]) and only then by any rank's attention. The
    /// pages a unit holds whole seal from their owner's launch rows before attention, and the
    /// call's final page after attention, on its owner alone. Without `sync` the sealer refuses
    /// the resumed page ([`BmsSplitResumeNotSynced`]): fail closed until the family wires it.
    Parity { pool_rows: usize, rank: usize, ranks: usize, family: &'static str, layout: MlaKvLayout,
        sync: Option<Box<dyn SplitPageSync + 'a>> },
}

impl SealPages<'_> {
    fn check(&self) -> Result<()> {
        let (Self::Whole { pool_rows } | Self::Parity { pool_rows, .. }) = *self;
        ensure!(pool_rows > 0 && pool_rows % KV_BMS_SEAL_ROWS == 0, "BMS seals need pool pages of whole 64-row pages, not {pool_rows} rows");
        if let Self::Parity { rank, ranks, .. } = *self { ensure!(ranks > 1 && rank < ranks, "BMS parity pages of rank {rank} of {ranks}"); }
        Ok(())
    }

    /// The rank's own 64-row page `seal` names; `None` for a page another rank holds.
    pub fn page(&self, seal: &BmsSeal) -> Result<Option<i32>> {
        let (unit, row) = (seal.unit as usize, seal.row as usize);
        let (pool_rows, local) = match *self {
            Self::Whole { pool_rows } => (pool_rows, Some(unit)),
            Self::Parity { pool_rows, rank, ranks, .. } => (pool_rows, (unit % ranks == rank).then_some(unit / ranks)),
        };
        ensure!(row % KV_BMS_SEAL_ROWS == 0 && row < pool_rows,
            "BMS seal programs take 64-row pages of {pool_rows}-row pool pages, not a page at row {row}");
        match local {
            Some(unit) => {
                let page = unit.checked_mul(pool_rows / KV_BMS_SEAL_ROWS)
                    .and_then(|base| base.checked_add(row / KV_BMS_SEAL_ROWS))
                    .context("BMS seal page id overflow")?;
                Ok(Some(i32::try_from(page)?))
            }
            None => Ok(None),
        }
    }

    /// The synchronization owed after this rank's staged seals of `staged` pages at `site`: a
    /// parity owner's seal of a page a prefill unit resumed. Refused while the family has none.
    fn resumed(&self, site: SealSite, staged: &[i32]) -> Result<Option<(&dyn SplitPageSync, usize)>> {
        match (self, site) {
            (Self::Parity { family, layout, sync, .. }, SealSite::PrefillBefore { layer }) if !staged.is_empty() => match sync {
                Some(sync) => Ok(Some((sync.as_ref(), layer))),
                None => Err(BmsSplitResumeNotSynced { family: *family, choice: layout.label() }.into()),
            },
            _ => Ok(None),
        }
    }
}

/// One launch's seal lists on one rank, as its programs read them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealLists {
    /// Four `i32` arrays, `entries` long each: the staging seals' `source_slots` and `page_ids`,
    /// then the launch-row seals' `token_starts` and `page_ids`.
    pub bytes: Vec<u8>,
    /// The rank's pages sealed from staging, in list order.
    pub staged: Vec<i32>,
    /// The number of pages sealed from the launch rows.
    pub launched: usize,
}

/// [`SealLists`] of `seals` on a rank holding `pages`: each seal of a page the rank holds, by
/// its source ([`FROM_STAGING`] or its first launch row).
pub fn encode(seals: &[BmsSeal], entries: usize, pages: &SealPages<'_>) -> Result<SealLists> {
    encode_checked(seals, entries, pages, None, None)
}

/// [`encode`] with optional host-side bounds checks against the pool's 64-row page count
/// (`max_pages`) and the packed `launch_rows` buffer capacity (`max_launch_rows`).
pub fn encode_checked(
    seals: &[BmsSeal],
    entries: usize,
    pages: &SealPages<'_>,
    max_pages: Option<i64>,
    max_launch_rows: Option<usize>,
) -> Result<SealLists> {
    pages.check()?;
    let mut arrays = vec![vec![0i32; entries]; 4];
    let (mut staged, mut launched) = (Vec::new(), 0);
    for seal in seals {
        let Some(page) = pages.page(seal)? else { continue };
        ensure!(staged.len() + launched < entries, "{} BMS seals exceed the {entries}-entry seal list", seals.len());
        if let Some(num_pages) = max_pages {
            ensure!(
                i64::from(page) < num_pages,
                "BMS seal page {page} is past the pool's {num_pages} pages"
            );
        }
        if seal.start == FROM_STAGING {
            ensure!(seal.slot >= 0, "BMS staging seal has negative slot {}", seal.slot);
            (arrays[0][staged.len()], arrays[1][staged.len()]) = (seal.slot, page);
            staged.push(page);
        } else {
            ensure!(seal.start >= 0, "BMS seal launch row {}", seal.start);
            if let Some(capacity) = max_launch_rows {
                let start = usize::try_from(seal.start)?;
                ensure!(
                    start.checked_add(KV_BMS_SEAL_ROWS).is_some_and(|end| end <= capacity),
                    "BMS launch-row seal start {start} + {KV_BMS_SEAL_ROWS} exceeds launch_rows capacity {capacity}"
                );
            }
            (arrays[2][launched], arrays[3][launched]) = (seal.start, page);
            launched += 1;
        }
    }
    let bytes = arrays.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    Ok(SealLists { bytes, staged, launched })
}

/// One BMS layer's buffers its owner seals: its staging at slot 0, the packed launch rows and
/// the pool of each sealed plane, in [`SealOwner::plane_channels`] order.
#[derive(Debug, Clone)]
pub struct SealLayer {
    pub staging: *mut c_void,
    pub rows: *mut c_void,
    pub pools: Vec<Buffer>,
}

/// One plane of one BMS layer the seal programs write ([`SealOwner::layer_planes`],
/// [`RankSealer::mla`]).
#[derive(Debug, Clone, Copy)]
pub struct SealPlane {
    /// This layer's staging at the plane's first channel of slot 0.
    pub staging: *mut c_void,
    pub cache: *mut c_void,
    /// The pool's pages (the seals skip a page id outside it).
    pub pages: i64,
    /// The packed launch rows at the plane's first channel.
    pub rows: *mut c_void,
}

/// One rank's seal launches: its two seal programs, its seal list, every BMS layer's planes and
/// the pages the rank holds. Built only by [`RankSealer::new`] (GQA) and [`RankSealer::mla`],
/// whose contract the safe [`ProgramSealer::seal`] relies on.
pub struct RankSealer<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    staging: BoundProgram<'a>,
    from_rows: BoundProgram<'a>,
    /// The seal list: `entries x 16` B, reserved for ordered uploads on `stream`.
    list: Buffer,
    /// BF16 elements between request slots of one layer's staging.
    staging_slot_stride: i64,
    /// Optional row capacity of the packed `launch_rows` scratch for host-side bounds checks.
    launch_rows: Option<usize>,
    /// Per layer (the family's layer order), its planes: none for a layer without BMS pages.
    layers: Vec<Vec<SealPlane>>,
    pages: SealPages<'a>,
}

impl<'a> RankSealer<'a> {
    /// Reserve the list's ordered upload on `stream` (startup, before readiness).
    ///
    /// Every layer's planes are its programs' owner's ([`SealOwner::layer_planes`]).
    ///
    /// # Safety
    /// `stream`, `list` and every layer's `staging`, `rows` and pools belong to `device` and
    /// stay allocated, unmoved, for this sealer's lifetime (and that of any [`ProgramSealer`]
    /// holding it). Each layer's buffers span the extents its programs' geometry (the owner's,
    /// checked by [`bind_seals`]) addresses: every request slot's staging at
    /// `staging_slot_stride`, the widest launch's `C`-channel rows, and each pool's whole pages.
    /// `programs` are bound on `device` ([`bind_seals`]).
    pub unsafe fn new(device: Device<'a>, stream: *mut c_void, programs: SealPrograms<'a>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Option<SealLayer>>) -> Result<Self> {
        // `gqa_bms_seal.py`: a non-negative multiple of 8 BF16, at least one slot's 64 `C`-channel rows.
        ensure!(staging_slot_stride % 8 == 0 && staging_slot_stride >= (KV_BMS_SEAL_ROWS * programs.owner.channels()) as i64,
            "BMS staging slot stride {staging_slot_stride} is not a multiple of 8 BF16 spanning one slot's {} rows",
            KV_BMS_SEAL_ROWS);
        let layers = layers.into_iter().map(|layer| layer.map_or(Ok(Vec::new()),
            |layer| programs.owner.layer_planes(layer.staging, layer.rows, &layer.pools))).collect::<Result<Vec<_>>>()?;
        // SAFETY: forwarded from this function's contract.
        unsafe { Self::over(device, stream, programs.staging, programs.from_rows, list, staging_slot_stride, layers,
            SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS }) }
    }

    /// As [`Self::new`], for an MLA rank's latent pages: `layers` in the family's BMS layer
    /// order (`None`: a layer whose pages this rank does not seal), `pages` the pages the rank
    /// holds of each request.
    ///
    /// # Safety
    /// As [`Self::new`]: `stream`, `list` and every layer's `staging`, `rows` and `bank` belong
    /// to `device` and outlive this sealer; a layer's `staging` spans every request slot at
    /// `staging_slot_stride`, its `rows` the widest launch's `[rows, 512]` BF16 latent rows, and
    /// its `bank` whole 64-row pages. `seals` are bound on `device` ([`bind_mla`]).
    pub unsafe fn mla(device: Device<'a>, stream: *mut c_void, seals: MlaSeals<'a>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Option<MlaSealLayer>>, pages: SealPages<'a>) -> Result<Self> {
        for layer in layers.iter().flatten() { require_local_bank(device.id, &layer.bank, "seal")?; }
        let layers = layers.into_iter().map(|layer| layer.map(|layer| (layer.staging, layer.rows, layer.bank))).collect();
        // SAFETY: forwarded from this function's contract.
        unsafe { Self::mla_planes(device, stream, seals, list, staging_slot_stride, layers, pages) }
    }

    /// As [`Self::mla`], for a rank that seals pages of a bank on its peer device by P2P (a
    /// ContextSplit layer owner sealing both parity banks: ERNIE). Every layer's `bank` is a
    /// [`PeerBank`] mapped for `device`.
    ///
    /// # Safety
    /// As [`Self::mla`], except each bank: [`PeerBank::map`]'s contract, for as long as this sealer
    /// launches and until `stream` drains after its last launch.
    pub unsafe fn mla_peer(device: Device<'a>, stream: *mut c_void, seals: MlaSeals<'a>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Option<MlaPeerSealLayer>>, pages: SealPages<'a>) -> Result<Self> {
        ensure!(layers.iter().flatten().all(|layer| layer.bank.device == device.id),
            "MLA BMS peer bank not mapped for device {}", device.id);
        let layers = layers.into_iter().map(|layer| layer.map(|layer| (layer.staging, layer.rows, layer.bank.bank))).collect();
        // SAFETY: forwarded from this function's contract.
        unsafe { Self::mla_planes(device, stream, seals, list, staging_slot_stride, layers, pages) }
    }

    /// # Safety
    /// [`Self::mla`]'s or [`Self::mla_peer`]'s contract over `(staging, rows, bank)` per layer.
    unsafe fn mla_planes(device: Device<'a>, stream: *mut c_void, seals: MlaSeals<'a>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Option<(*mut c_void, *mut c_void, Buffer)>>, pages: SealPages<'a>) -> Result<Self> {
        // `mla_bms.py`: a seal of any page takes a multiple of 8 BF16 of at least one 64 x 512 slot.
        ensure!(MlaBmsProgram::Seal.scalars_valid(&[staging_slot_stride, 0, 1]),
            "MLA BMS staging slot stride {staging_slot_stride} is not a multiple of 8 BF16 spanning one slot's {} rows",
            KV_BMS_SEAL_ROWS);
        let stride = seals.owner.page().stride();
        let layers = layers.into_iter().map(|layer| layer.map_or(Ok(Vec::new()), |(staging, rows, bank)| {
            ensure!(bank.bytes % stride == 0, "MLA BMS bank of {} B is not whole {stride} B pages", bank.bytes);
            Ok(vec![SealPlane { staging, cache: bank.ptr, pages: i64::try_from(bank.bytes / stride)?, rows }])
        })).collect::<Result<Vec<_>>>()?;
        // SAFETY: forwarded from this function's contract.
        unsafe { Self::over(device, stream, seals.staging, seals.from_rows, list, staging_slot_stride, layers, pages) }
    }

    /// # Safety
    /// [`Self::new`]'s contract, over planes already laid out.
    #[allow(clippy::too_many_arguments)]
    unsafe fn over(device: Device<'a>, stream: *mut c_void, staging: BoundProgram<'a>, from_rows: BoundProgram<'a>,
        list: Buffer, staging_slot_stride: i64, layers: Vec<Vec<SealPlane>>, pages: SealPages<'a>) -> Result<Self> {
        ensure!(!stream.is_null(), "BMS seals need a stream");
        pages.check()?;
        ensure!(layers.iter().flatten().all(|plane| plane.pages > 0 && !plane.staging.is_null()
            && !plane.cache.is_null() && !plane.rows.is_null()), "BMS seal plane without its pool, staging or launch rows");
        ensure!(list.bytes % cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES == 0 && list.bytes > 0, "BMS seal list of {} B", list.bytes);
        // SAFETY: `list` and `stream` belong to `device` and live as long as this sealer (the
        // caller's contract).
        device.run(|| unsafe { device.library.reserve_h2d_ordered(list, stream) })?;
        Ok(Self { device, stream, staging, from_rows, list, staging_slot_stride, launch_rows: None, layers, pages })
    }

    /// Configure the rows per pool allocation unit (a positive multiple of 64, e.g. 256 for
    /// Qwen4's 4-page units). Defaults to 64.
    pub fn with_pool_rows(mut self, pool_rows: usize) -> Result<Self> {
        match &mut self.pages {
            SealPages::Whole { pool_rows: current } | SealPages::Parity { pool_rows: current, .. } => {
                *current = pool_rows;
            }
        }
        self.pages.check()?;
        Ok(self)
    }

    /// Configure the packed `launch_rows` row capacity so host-side sealing checks
    /// `token_start + 64 <= launch_rows` before launching on the GPU.
    pub fn with_launch_rows(mut self, launch_rows: usize) -> Result<Self> {
        ensure!(launch_rows >= KV_BMS_SEAL_ROWS,
            "BMS rank sealer launch_rows {launch_rows} must hold at least {KV_BMS_SEAL_ROWS} rows");
        self.launch_rows = Some(launch_rows);
        Ok(self)
    }

    /// Entries of each of the list's four arrays.
    fn entries(&self) -> usize { self.list.bytes / cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES }

    /// The list's `index`th array.
    fn array(&self, index: usize) -> *mut c_void {
        self.list.ptr.cast::<u8>().wrapping_add(index * self.entries() * 4).cast()
    }
}

/// The [`BmsPageSealer`] of a family's exported seal programs, over every rank: the one seal
/// launch path of GQA and MLA pages.
pub struct ProgramSealer<'a> {
    ranks: Vec<RankSealer<'a>>,
    /// The bytes each seal list holds now, so the layers of one prefill launch upload it once.
    uploaded: RefCell<Vec<Option<Vec<u8>>>>,
    /// Per rank sealer, its list's entry in `uploaded`: sealers sharing one list (an MLA rank's
    /// RoPE and NoPE page geometries, on one stream) share one entry, so neither skips an
    /// upload the other's overwrote.
    list: Vec<usize>,
}

impl<'a> ProgramSealer<'a> {
    pub fn new(ranks: Vec<RankSealer<'a>>) -> Self {
        let list = ranks.iter().enumerate().map(|(index, rank)| ranks[..index].iter()
            .position(|other| other.list.ptr == rank.list.ptr).unwrap_or(index)).collect();
        let uploaded = RefCell::new(vec![None; ranks.len()]);
        Self { ranks, uploaded, list }
    }
}

impl BmsPageSealer for ProgramSealer<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(KV_BMS_SEAL_ROWS == 64, "BMS seal programs seal 64-row pages");
        // Every rank's lists and refusals first: nothing is enqueued for a launch any rank refuses.
        let planned = self.ranks.iter().map(|rank| {
            let layers = match site {
                SealSite::Commit => &rank.layers[..],
                SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } =>
                    std::slice::from_ref(rank.layers.get(layer).context("BMS seal of a layer past the family's BMS layers")?),
            };
            let max_pages = layers.iter().flatten().map(|plane| plane.pages).min();
            let lists = encode_checked(seals, rank.entries(), &rank.pages, max_pages, rank.launch_rows)?;
            let resumed = rank.pages.resumed(site, &lists.staged)?;
            Ok((layers, lists, resumed))
        }).collect::<Result<Vec<_>>>()?;
        for (index, (rank, (layers, lists, resumed))) in self.ranks.iter().zip(planned).enumerate() {
            let (staged, launched) = (lists.staged.len(), lists.launched);
            // A rank holding none of these pages (its peers' parity pages) launches nothing.
            if staged + launched == 0 || layers.iter().all(Vec::is_empty) { continue; }
            rank.device.run(|| {
                let mut uploaded = self.uploaded.borrow_mut();
                let list = self.list[index];
                if uploaded[list].as_deref() != Some(&lists.bytes[..]) {
                    // SAFETY: the list was reserved on this stream at startup; every seal launch
                    // reading it is ordered on the same stream (sealers sharing a list share it).
                    unsafe { rank.device.library.copy_h2d_reserved(rank.list, &lists.bytes, rank.stream)? };
                    uploaded[list] = Some(lists.bytes.clone());
                }
                drop(uploaded);
                // SAFETY: `RankSealer::new`'s contract; the list was uploaded above on
                // this stream, and all of its used entries are within the admitted extent.
                unsafe {
                    launch_seal_planes(&rank.staging, &rank.from_rows, layers,
                        [rank.array(0), rank.array(1), rank.array(2), rank.array(3)],
                        i32::try_from(staged)?, i32::try_from(launched)?,
                        rank.staging_slot_stride, rank.stream)?;
                }
                // The owner's seal, then the page's transfer, then (the family's) attention.
                if let Some((sync, layer)) = resumed { sync.sync(layer, &lists.staged)?; }
                Ok(())
            })?;
        }
        Ok(())
    }
}


/// The one seal kernel launch path, shared by the legacy and prepared list owners.
/// # Safety
/// The rank's planes and all used arrays are live in the programs' admitted extents;
/// the list's upload and all readers are ordered on the rank's stream.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_seal_planes(
    staging: &BoundProgram<'_>, from_rows: &BoundProgram<'_>, layers: &[Vec<SealPlane>],
    arrays: [*mut c_void; 4], staged: i32, launched: i32, staging_slot_stride: i64, stream: *mut c_void,
) -> Result<()> {
    for plane in layers.iter().flatten() {
        // SAFETY: the caller provides retained planes and ordered, bounded list arrays.
        unsafe {
            if staged > 0 {
                staging.launch(&[plane.staging, plane.cache, arrays[0], arrays[1]],
                    &[Scalar::I64(staging_slot_stride), Scalar::I64(plane.pages), Scalar::I32(staged)], stream)?;
            }
            if launched > 0 {
                from_rows.launch(&[plane.rows, plane.cache, arrays[2], arrays[3]],
                    &[Scalar::I64(plane.pages), Scalar::I32(launched)], stream)?;
            }
        }
    }
    Ok(())
}

/// Reserve the existing BMS staging-slot table's pinned upload separately
/// from prepared seal-list mirrors. The device allocation remains governed by
/// `Allocation::bms`; the retained pinned mirror has its admitted host owner.
///
/// # Safety
/// The table belongs to `device`, the stream is its owner stream and both
/// outlive ordered copies until the engine drains and retires the allocation.
pub unsafe fn reserve_staging_slot_upload(device: Device<'_>, table: Buffer, stream: *mut c_void) -> Result<()> {
    ensure!(table.device_id == device.id && !stream.is_null(), "BMS staging-slot table owner mismatch");
    let _owner = cuteafd_ffi::memory_ledger::owner("staging/bms-uploads");
    // SAFETY: forwarded caller contract; reservation only, no upload.
    device.run(|| unsafe { device.library.reserve_h2d_ordered(table, stream) })
}

/// Two independent ordered buffers for a rank's prepared GQA seals. They are subviews
/// of already admitted device storage, not the mutable legacy seal list. This pilot
/// only constructs Whole page maps (MiMo); changing the map or introducing parity
/// needs its own family qualification.
pub struct PreparedRankSealer<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    programs: SealPrograms<'a>,
    prefill: Buffer,
    commit: Buffer,
    staging_slot_stride: i64,
    launch_rows: usize,
    layers: Vec<Vec<SealPlane>>,
    pages: SealPages<'a>,
}

impl<'a> PreparedRankSealer<'a> {
    /// # Safety
    /// As RankSealer::new: the two banks, plane storage and stream belong to the
    /// device, remain live through queued work, and are reused only on this stream.
    /// The caller retains the bank owner until the engine proves a completed drain.
    /// Programs and their geometry have already passed the normal bind checks.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        device: Device<'a>, stream: *mut c_void, programs: SealPrograms<'a>,
        prefill: Buffer, commit: Buffer, staging_slot_stride: i64,
        layers: Vec<Option<SealLayer>>, launch_rows: usize,
    ) -> Result<Self> {
        let channels = programs.owner.channels().checked_mul(KV_BMS_SEAL_ROWS)
            .and_then(|n| i64::try_from(n).ok()).context("prepared BMS staging extent overflow")?;
        ensure!(staging_slot_stride >= channels && staging_slot_stride % 8 == 0,
            "prepared BMS staging slot stride differs from its geometry");
        ensure!(launch_rows >= KV_BMS_SEAL_ROWS, "prepared BMS launch_rows capacity too small");
        ensure!(!stream.is_null(), "prepared BMS needs a stream");
        for bank in [prefill, commit] {
            ensure!(bank.device_id == device.id, "prepared BMS bank is on the wrong device");
            ensure!(!bank.ptr.is_null() && (bank.ptr as usize) % std::mem::align_of::<i32>() == 0,
                "prepared BMS bank has null or misaligned base");
            ensure!(bank.bytes > 0 && bank.bytes % cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES == 0,
                "prepared BMS bank of {} bytes is not a whole number of entries", bank.bytes);
            (bank.ptr as usize).checked_add(bank.bytes).context("prepared BMS bank address overflow")?;
        }
        let layers = layers.into_iter().map(|layer| layer.map_or(Ok(Vec::new()), |layer| {
            ensure!(layer.pools.iter().all(|pool| pool.device_id == device.id),
                "prepared BMS pool is on the wrong device");
            programs.owner.layer_planes(layer.staging, layer.rows, &layer.pools)
        })).collect::<Result<Vec<_>>>()?;
        ensure!(layers.iter().flatten().all(|plane| plane.pages > 0 && !plane.staging.is_null()
            && !plane.cache.is_null() && !plane.rows.is_null()), "prepared BMS seal plane without its buffers");
        Ok(Self { device, stream, programs, prefill, commit, staging_slot_stride, launch_rows,
            layers, pages: SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS } })
    }

    /// Set a checked whole-pool page map before the retained ordered mirrors
    /// are reserved. Qwen4-MoE holds four seal pages in each 256-row unit.
    pub fn with_pool_rows(mut self, pool_rows: usize) -> Result<Self> {
        let pages = SealPages::Whole { pool_rows };
        pages.check()?;
        self.pages = pages;
        Ok(self)
    }

    fn bank(&self, kind: PreparedKind) -> Buffer {
        match kind { PreparedKind::Prefill => self.prefill, PreparedKind::Commit => self.commit }
    }
    fn max_pages(&self) -> Option<i64> { self.layers.iter().flatten().map(|plane| plane.pages).min() }
    fn slots(&self) -> usize { self.commit.bytes / cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedKind { Prefill, Commit }

/// Identity includes the physical device and stream: pointer equality alone cannot
/// establish ordered ownership. Matching Whole maps can share a bank, but any other
/// overlapping range (including the other bank kind) is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BankIdentity {
    device: i32,
    stream: usize,
    ptr: usize,
    bytes: usize,
    pool_rows: usize,
    kind: PreparedKind,
}

fn dedup_bank(banks: &mut Vec<BankIdentity>, bank: BankIdentity) -> Result<usize> {
    let end = bank.ptr.checked_add(bank.bytes).context("prepared BMS bank range overflow")?;
    for (i, old) in banks.iter().enumerate() {
        if *old == bank { return Ok(i); }
        let old_end = old.ptr.checked_add(old.bytes).context("prepared BMS bank range overflow")?;
        ensure!(end <= old.ptr || old_end <= bank.ptr, "overlapping or conflicting prepared BMS banks");
    }
    let index = banks.len();
    banks.push(bank);
    Ok(index)
}

/// One compact group uses two i32 arrays per *actual* page, not four arrays
/// padded to the bank capacity. The exports declare align=4 on each list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PreparedList {
    offsets: [usize; 4],
    staged: i32,
    launched: i32,
}

impl PreparedList {
    fn is_empty(self) -> bool { self.staged == 0 && self.launched == 0 }
    fn arrays(self, bank: Buffer) -> [*mut c_void; 4] {
        self.offsets.map(|offset| bank.ptr.wrapping_byte_add(offset))
    }
}

fn compact_list(
    output: &mut Vec<u8>, seals: &[BmsSeal], capacity: usize, pages: &SealPages<'_>,
    slots: usize, max_pages: Option<i64>, max_launch_rows: usize, seen: &mut std::collections::BTreeSet<i32>,
) -> Result<PreparedList> {
    ensure!(seals.len() <= capacity / cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES,
        "prepared BMS group exceeds bank extent");
    for seal in seals {
        ensure!(usize::try_from(seal.slot).is_ok_and(|slot| slot < slots), "prepared BMS seal slot outside admission");
        if let Some(page) = pages.page(seal)? {
            ensure!(seen.insert(page), "prepared BMS call seals page {page} more than once");
        }
    }
    // Preserve all existing source/page bounds checks; strip only the unused
    // trailing padding in each array when encoding into the compact bank.
    let array_bytes = seals.len().checked_mul(std::mem::size_of::<i32>())
        .context("prepared BMS array extent overflow")?;
    array_bytes.checked_mul(4).context("prepared BMS temporary list extent overflow")?;
    let fixed = encode_checked(seals, seals.len(), pages, max_pages, Some(max_launch_rows))?;
    let staged = fixed.staged.len();
    let launched = fixed.launched;
    let used = staged.checked_add(launched)
        .and_then(|n| n.checked_mul(cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES))
        .context("prepared BMS list bytes overflow")?;
    ensure!(output.len().checked_add(used).is_some_and(|end| end <= capacity),
        "prepared BMS call exceeds admitted bank extent");
    let mut offsets = [0; 4];
    for (index, count) in [staged, staged, launched, launched].into_iter().enumerate() {
        offsets[index] = output.len();
        // Each previous array contributed a whole number of i32s; no padding.
        ensure!(offsets[index] % std::mem::align_of::<i32>() == 0, "prepared BMS array alignment");
        let start = index * array_bytes;
        let end = start + count * std::mem::size_of::<i32>();
        output.extend_from_slice(fixed.bytes.get(start..end).context("prepared BMS packed array differs from plan")?);
    }
    Ok(PreparedList { offsets, staged: i32::try_from(staged)?, launched: i32::try_from(launched)? })
}

/// Single-rank commit over an immutable ordered step bank. Unlike prefill,
/// only staging can be a source and all layers seal together after the head.
pub struct CommitSeals {
    bank: Buffer,
    list: PreparedList,
}

impl CommitSeals {
    pub fn prepare(seals: &[BmsSeal], bank: Buffer, slots: usize, pool_pages: usize) -> Result<(Self, Vec<u8>)> {
        ensure!(!bank.ptr.is_null() && (bank.ptr as usize) % std::mem::align_of::<i32>() == 0,
            "BMS commit bank null or misaligned");
        let mut sources = std::collections::BTreeSet::new();
        ensure!(seals.iter().all(|s| s.start == FROM_STAGING && sources.insert(s.slot)),
            "BMS commit requires distinct staged slots");
        let mut bytes = Vec::new();
        let list = compact_list(&mut bytes, seals, bank.bytes, &SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS },
            slots, Some(i64::try_from(pool_pages)?), 0, &mut std::collections::BTreeSet::new())?;
        Ok((Self { bank, list }, bytes))
    }

    /// # Safety
    /// Upload the prepared bytes and issue all producers on this stream.
    /// Keep the bank immutable and the matching staging and pool planes live
    /// through execution. Abort the whole step on error, without publication.
    pub unsafe fn launch(self, programs: &SealPrograms<'_>, layers: &[Vec<SealPlane>],
        stride: i64, stream: *mut c_void) -> Result<()> {
        // SAFETY: compact_list checked the arrays. No launch rows are read.
        unsafe { launch_seal_planes(&programs.staging, &programs.from_rows, layers,
            self.list.arrays(self.bank), self.list.staged, 0, stride, stream) }
    }
}

/// Single-rank prefill with a separate immutable metadata bank per wave.
/// The step owner uploads both groups once alongside its other row tables.
/// No copy, reservation or host fence is needed at the per-layer sites.
pub struct WaveSeals {
    bank: Buffer,
    groups: [PreparedList; 2],
}

impl WaveSeals {
    pub fn prepare(plan: &PrefillSealer, bank: Buffer, slots: usize, pool_pages: usize,
        rows: usize) -> Result<(Self, Vec<u8>)> {
        ensure!(!bank.ptr.is_null() && (bank.ptr as usize) % std::mem::align_of::<i32>() == 0,
            "BMS wave seal bank null or misaligned");
        let pages = SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS };
        let mut bytes = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let [before, after] = plan.lists();
        // The wave reserves one staged page per slot plus at most one
        // launch-row page per complete 64 rows, across both groups.
        let mut staged = std::collections::BTreeSet::new();
        let mut launched = 0;
        for seal in before.iter().chain(after) {
            if seal.start == FROM_STAGING {
                ensure!(staged.insert(seal.slot), "BMS wave seals two staged pages for one slot");
            } else {
                launched += 1;
            }
        }
        ensure!(launched <= rows / KV_BMS_SEAL_ROWS, "BMS wave exceeds whole launch-row pages");
        let mut group = |list: &[BmsSeal]| compact_list(&mut bytes, list, bank.bytes, &pages, slots,
            Some(i64::try_from(pool_pages)?), rows, &mut seen);
        Ok((Self { bank, groups: [group(before)?, group(after)?] }, bytes))
    }

    /// # Safety
    /// A failed layer poisons the wave and its step. In particular a failed
    /// reader skips the after group. Abort and drain without publishing.
    /// Upload the exact bytes returned by prepare to the reserved bank before
    /// any layer. Keep it immutable through the last layer on this stream.
    /// The planes must match the programs, slots, pool and launch bounds used
    /// at preparation and stay live through execution on the same device.
    pub unsafe fn around_attention(&self, programs: &SealPrograms<'_>, planes: Vec<SealPlane>,
        stride: i64, stream: *mut c_void, attention: impl FnOnce() -> Result<()>) -> Result<()> {
        let launch = |list: PreparedList| {
            // SAFETY: compact_list checked the arrays, caller owns the ordered bank and planes.
            unsafe { launch_seal_planes(&programs.staging, &programs.from_rows,
                std::slice::from_ref(&planes), list.arrays(self.bank), list.staged, list.launched, stride, stream) }
        };
        launch(self.groups[0])?;
        attention()?;
        launch(self.groups[1])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedState { Idle, Issuing, Poisoned }

/// Scope state is a proof of complete host issuance, not a proof of GPU
/// completion. Existing copy_h2d_reserved retains the pinned source until
/// its recorded copy completes, while rank stream ordering protects device
/// readers. A failed or abandoned issue must never return to Idle.
struct PreparedIssue<'s> {
    state: &'s Cell<PreparedState>,
    finished: bool,
}

impl<'s> PreparedIssue<'s> {
    fn begin(state: &'s Cell<PreparedState>) -> Result<Self> {
        ensure!(state.get() == PreparedState::Idle, "prepared BMS sealer not idle");
        state.set(PreparedState::Issuing);
        Ok(Self { state, finished: false })
    }
    fn finish(mut self) -> Result<()> {
        ensure!(self.state.get() == PreparedState::Issuing, "prepared BMS issue poisoned");
        self.state.set(PreparedState::Idle);
        self.finished = true;
        Ok(())
    }
}

impl Drop for PreparedIssue<'_> {
    fn drop(&mut self) {
        if !self.finished { self.state.set(PreparedState::Poisoned); }
    }
}

struct PreparedBank<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    buffer: Buffer,
}

/// One family-wide prepared owner: no legacy ProgramSealer is present, and
/// only the scoped views implement BmsPageSealer.
pub struct PreparedProgramSealer<'a> {
    ranks: Vec<PreparedRankSealer<'a>>,
    banks: Vec<PreparedBank<'a>>,
    rank_banks: Vec<[usize; 2]>,
    state: Cell<PreparedState>,
}

struct PreparedRankPlan {
    bank: usize,
    groups: Vec<PreparedList>,
    // Track each required site's issuance; false after the successful launch.
    pending: Vec<Vec<bool>>,
}

/// The admitted geometry's CPU facts, deliberately without any upload
/// surface. Shared rank mappings have already been reconciled at startup.
struct PreparedRankShape<'p, 'a> {
    bank: usize,
    capacity: usize,
    pages: &'p SealPages<'a>,
    slots: usize,
    max_pages: Option<i64>,
    launch_rows: usize,
    layers: Vec<bool>,
}

fn plan_rank_shapes<'p, 'a>(
    kind: PreparedKind, groups: &[Vec<BmsSeal>], bank_count: usize,
    shapes: impl IntoIterator<Item = PreparedRankShape<'p, 'a>>,
) -> Result<(Vec<PreparedRankPlan>, Vec<Option<Vec<u8>>>, usize)> where 'a: 'p {
    let mut uploads = vec![None; bank_count];
    let mut planned_ranks = Vec::new();
    let mut pending = 0usize;
    for rank in shapes {
        let mut bytes = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let mut planned_groups = Vec::with_capacity(groups.len());
        let mut planned_pending = Vec::with_capacity(groups.len());
        for seals in groups {
            let list = compact_list(&mut bytes, seals, rank.capacity, rank.pages,
                rank.slots, rank.max_pages, rank.launch_rows, &mut seen)?;
            let group_pending = match kind {
                PreparedKind::Prefill => rank.layers.iter().map(|has_plane| !list.is_empty() && *has_plane).collect::<Vec<_>>(),
                PreparedKind::Commit => vec![!list.is_empty() && rank.layers.iter().any(|has_plane| *has_plane)],
            };
            pending = pending.checked_add(group_pending.iter().filter(|&&owed| owed).count())
                .context("prepared BMS visit count overflow")?;
            planned_groups.push(list);
            planned_pending.push(group_pending);
        }
        // No consumers need no upload. Shared mappings with consumers
        // must agree byte for byte, in addition to the startup identity.
        if planned_pending.iter().flatten().any(|&owed| owed) {
            let upload = uploads.get_mut(rank.bank).context("prepared BMS plan bank identity")?;
            if let Some(old) = upload.as_ref() {
                ensure!(old == &bytes, "shared prepared BMS bank has distinct plans");
            } else { *upload = Some(bytes); }
        }
        planned_ranks.push(PreparedRankPlan { bank: rank.bank, groups: planned_groups, pending: planned_pending });
    }
    Ok((planned_ranks, uploads, pending))
}

/// Pure CPU all-rank preflight. This token can only issue on its originating
/// prepared owner. A malformed rank cannot publish any earlier rank's bytes.
pub struct PreparedPlan<'s, 'a> {
    owner: &'s PreparedProgramSealer<'a>,
    kind: PreparedKind,
    groups: Vec<Vec<BmsSeal>>,
    ranks: Vec<PreparedRankPlan>,
    uploads: Vec<Option<Vec<u8>>>,
    pending: usize,
}

impl<'a> PreparedProgramSealer<'a> {
    pub fn new(ranks: Vec<PreparedRankSealer<'a>>) -> Result<Self> {
        let first = ranks.first().context("prepared BMS sealer has no ranks")?;
        ensure!(ranks.iter().all(|rank| std::ptr::eq(rank.device.library, first.device.library)
            && rank.layers.len() == first.layers.len()), "prepared BMS ranks disagree on library or layer count");
        let mut identities = Vec::new();
        let mut banks = Vec::new();
        let mut rank_banks = Vec::new();
        // Validate every identity/range before reserving any pinned source.
        for rank in &ranks {
            let SealPages::Whole { pool_rows } = rank.pages else {
                anyhow::bail!("prepared BMS pilot supports Whole maps only");
            };
            let mut indexes = [0; 2];
            for (index, kind) in [PreparedKind::Prefill, PreparedKind::Commit].into_iter().enumerate() {
                let buffer = rank.bank(kind);
                let bank = dedup_bank(&mut identities, BankIdentity {
                    device: rank.device.id, stream: rank.stream as usize, ptr: buffer.ptr as usize,
                    bytes: buffer.bytes, pool_rows, kind,
                })?;
                if bank == banks.len() { banks.push(PreparedBank { device: rank.device, stream: rank.stream, buffer }); }
                indexes[index] = bank;
            }
            rank_banks.push(indexes);
        }
        let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER);
        for bank in &banks {
            // SAFETY: the rank constructor's retained-bank contract. This startup
            // reservation owns exactly this subview's pinned source on this stream.
            bank.device.run(|| unsafe { bank.device.library.reserve_h2d_ordered(bank.buffer, bank.stream) })?;
        }
        Ok(Self { ranks, banks, rank_banks, state: Cell::new(PreparedState::Idle) })
    }

    pub fn plan_prefill(&self, members: &[&PrefillSealer]) -> Result<PreparedPlan<'_, 'a>> {
        let groups = members.iter().flat_map(|member| member.lists().map(|list| list.to_vec())).collect();
        self.plan_all_ranks(PreparedKind::Prefill, groups)
    }

    pub fn plan_commit(&self, seals: &[BmsSeal]) -> Result<PreparedPlan<'_, 'a>> {
        ensure!(seals.iter().all(|seal| seal.start == FROM_STAGING), "prepared BMS commit must seal from staging");
        self.plan_all_ranks(PreparedKind::Commit, vec![seals.to_vec()])
    }

    fn plan_all_ranks(&self, kind: PreparedKind, groups: Vec<Vec<BmsSeal>>) -> Result<PreparedPlan<'_, 'a>> {
        ensure!(self.state.get() == PreparedState::Idle, "prepared BMS sealer not idle");
        let bank_index = usize::from(kind == PreparedKind::Commit);
        let shapes = self.ranks.iter().enumerate().map(|(ri, rank)| {
            let bank = self.rank_banks[ri][bank_index];
            PreparedRankShape { bank, capacity: self.banks[bank].buffer.bytes, pages: &rank.pages,
                slots: rank.slots(), max_pages: rank.max_pages(), launch_rows: rank.launch_rows,
                layers: rank.layers.iter().map(|layer| !layer.is_empty()).collect() }
        });
        let (planned_ranks, uploads, pending) = plan_rank_shapes(kind, &groups, self.banks.len(), shapes)?;
        Ok(PreparedPlan { owner: self, kind, groups, ranks: planned_ranks, uploads, pending })
    }

    /// Must run only at the complete host producer-issuance boundary, inside
    /// the family's terminal submission guard, BEFORE new rank work is enqueued.
    /// The existing reserved-copy fence can wait there, never in a layer hook.
    pub fn issue<'s>(&'s self, plan: PreparedPlan<'s, 'a>) -> Result<PreparedScope<'s, 'a>> {
        ensure!(std::ptr::eq(self, plan.owner), "prepared BMS plan belongs to another owner");
        let issue = PreparedIssue::begin(&self.state)?;
        let scope = PreparedScope { owner: self, issue, kind: plan.kind, groups: plan.groups,
            ranks: RefCell::new(plan.ranks), pending: Cell::new(plan.pending) };
        self.upload_all_ranks(plan.uploads)?;
        Ok(scope)
    }

    fn upload_all_ranks(&self, uploads: Vec<Option<Vec<u8>>>) -> Result<()> {
        for (bank, bytes) in self.banks.iter().zip(uploads) {
            if let Some(bytes) = bytes.filter(|bytes| !bytes.is_empty()) {
                // SAFETY: startup reservation, complete prior host issuance,
                // bank remains live; source staging and every device reader
                // retain the existing stream-ordered lifetime fence.
                bank.device.run(|| unsafe {
                    bank.device.library.copy_h2d_reserved(bank.buffer, &bytes, bank.stream)
                })?;
            }
        }
        Ok(())
    }
}

/// A guarded complete call/commit. No upload API is reachable through its
/// rank/member views. Returning or unwinding without finish poisons the owner.
pub struct PreparedScope<'s, 'a> {
    owner: &'s PreparedProgramSealer<'a>,
    issue: PreparedIssue<'s>,
    kind: PreparedKind,
    groups: Vec<Vec<BmsSeal>>,
    ranks: RefCell<Vec<PreparedRankPlan>>,
    pending: Cell<usize>,
}

/// Commit visits follow production rank order (not allocation-bank order).
/// A refused launch stops the visit; the enclosing scope then poisons.
fn visit_commit_ranks(ranks: usize, mut visit: impl FnMut(usize) -> Result<()>) -> Result<()> {
    (0..ranks).try_for_each(&mut visit)
}

impl<'s, 'a> PreparedScope<'s, 'a> {
    pub fn rank_member(&self, rank: usize, member: usize) -> Result<PreparedMember<'_, 's, 'a>> {
        if self.kind != PreparedKind::Prefill || rank >= self.owner.ranks.len() || member >= self.groups.len() / 2 {
            self.owner.state.set(PreparedState::Poisoned);
            anyhow::bail!("invalid prepared BMS rank/member");
        }
        Ok(PreparedMember { scope: self, rank, member })
    }

    pub fn seal_commit(&self) -> Result<()> {
        if self.kind != PreparedKind::Commit {
            self.owner.state.set(PreparedState::Poisoned);
            anyhow::bail!("prefill scope cannot seal commits");
        }
        visit_commit_ranks(self.owner.ranks.len(), |rank| self.launch(rank, 0, SealSite::Commit, &self.groups[0]))
    }

    fn launch(&self, rank: usize, group: usize, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        let result = (|| {
            ensure!(self.owner.state.get() == PreparedState::Issuing, "prepared BMS issue poisoned");
            ensure!(self.groups.get(group).is_some_and(|expected| expected.as_slice() == seals),
                "prepared BMS launch differs from preflight plan");
            let mut plans = self.ranks.borrow_mut();
            let plan = &mut plans[rank];
            let rank = &self.owner.ranks[rank];
            let list = plan.groups[group];
            let (layers, visit) = match site {
                SealSite::Commit => (&rank.layers[..], 0),
                SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } => (
                    std::slice::from_ref(rank.layers.get(layer).context("prepared BMS layer outside preflight")?), layer),
            };
            if list.is_empty() || layers.iter().all(Vec::is_empty) { return Ok(()); }
            ensure!(plan.pending[group][visit], "prepared BMS site was already issued");
            let bank = self.owner.banks[plan.bank].buffer;
            rank.device.run(|| {
                // SAFETY: immutable bank arrays were uploaded at issue and are
                // bounded by compact_list; all plane readers share this stream.
                unsafe { launch_seal_planes(&rank.programs.staging, &rank.programs.from_rows, layers,
                    list.arrays(bank), list.staged, list.launched, rank.staging_slot_stride, rank.stream) }
            })?;
            plan.pending[group][visit] = false;
            self.pending.set(self.pending.get() - 1);
            Ok(())
        })();
        if result.is_err() { self.owner.state.set(PreparedState::Poisoned); }
        result
    }

    /// Caller must have issued every matching producer for the entire host
    /// submission; verify no planned seal site was omitted as well.
    pub fn finish(self) -> Result<()> {
        ensure!(self.pending.get() == 0, "prepared BMS issue omits planned seal sites");
        self.issue.finish()
    }
}

/// A member's immutable before/after lists on a single rank, borrowed from its
/// live prepared scope. It cannot call the old uploading sealer.
pub struct PreparedMember<'p, 's, 'a> {
    scope: &'p PreparedScope<'s, 'a>,
    rank: usize,
    member: usize,
}

impl BmsPageSealer for PreparedMember<'_, '_, '_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        let offset = match site {
            SealSite::PrefillBefore { .. } => 0,
            SealSite::PrefillAfter { .. } => 1,
            SealSite::Commit => {
                self.scope.owner.state.set(PreparedState::Poisoned);
                anyhow::bail!("prepared member cannot seal commits");
            }
        };
        self.scope.launch(self.rank, self.member * 2 + offset, site, seals)
    }
}

/// Both bound seals of one latent page geometry.
pub struct MlaSeals<'a> {
    pub owner: MlaSealOwner,
    pub staging: BoundProgram<'a>,
    pub from_rows: BoundProgram<'a>,
}

/// The bound open-page writer of one latent page geometry (sparkinfer `MlaBmsOpenWrite`): a
/// family whose record writer is not fused with BMS staging (ERNIE, Hy4, Hy4-flash) launches it
/// after its BF16 latent pre-pass.
pub struct MlaOpenWrite<'a> {
    owner: MlaSealOwner,
    /// The device the program is bound on: the writer's banks are its own ([`Self::launch`])
    /// or mapped for it ([`Self::launch_peer`]).
    device: i32,
    program: BoundProgram<'a>,
}

impl MlaOpenWrite<'_> {
    /// Write `rows` rows of one BMS layer: each row's K1 record into `bank` at its
    /// `physical_slots` entry (`i64`, the bank's 64-row page x 64 + row), and its latent into
    /// `staging` at its `staging_slots` entry ([`mla_staging_slots`]; `-1`: not staged).
    /// `staging_slot_stride` is the BF16 elements between two staging slots of the layer.
    ///
    /// # Safety
    /// Every operand is device memory of `stream`'s device, alive until the launch completes:
    /// `latent` `[rows, 512]` and `rope` `[rows, 64]` BF16 written in stream order before this
    /// launch, `bank` the layer's whole bank, `staging` the layer's staging at slot 0 spanning
    /// every slot `staging_slots` names, and both slot arrays `rows` long.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(&self, latent: *mut c_void, rope: *mut c_void, bank: Buffer, staging: *mut c_void,
        physical_slots: *mut c_void, staging_slots: *mut c_void, staging_slot_stride: i64, rows: usize, stream: *mut c_void)
        -> Result<()> {
        require_local_bank(self.device, &bank, "open-page write")?;
        // SAFETY: forwarded from this function's contract.
        unsafe { self.write(latent, rope, bank, staging, physical_slots, staging_slots, staging_slot_stride, rows, stream) }
    }

    /// As [`Self::launch`], writing the records into a bank on the peer device by P2P (a
    /// ContextSplit layer owner writing its peer's parity bank: ERNIE); the staging and every
    /// other operand stay on this writer's device.
    ///
    /// # Safety
    /// As [`Self::launch`], except `bank`: [`PeerBank::map`]'s contract.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_peer(&self, latent: *mut c_void, rope: *mut c_void, bank: &PeerBank, staging: *mut c_void,
        physical_slots: *mut c_void, staging_slots: *mut c_void, staging_slot_stride: i64, rows: usize, stream: *mut c_void)
        -> Result<()> {
        ensure!(bank.device == self.device, "MLA BMS peer bank mapped for device {}, not {}", bank.device, self.device);
        // SAFETY: forwarded from this function's contract.
        unsafe { self.write(latent, rope, bank.bank, staging, physical_slots, staging_slots, staging_slot_stride, rows, stream) }
    }

    /// # Safety
    /// [`Self::launch`]'s or [`Self::launch_peer`]'s contract.
    #[allow(clippy::too_many_arguments)]
    unsafe fn write(&self, latent: *mut c_void, rope: *mut c_void, bank: Buffer, staging: *mut c_void,
        physical_slots: *mut c_void, staging_slots: *mut c_void, staging_slot_stride: i64, rows: usize, stream: *mut c_void)
        -> Result<()> {
        let stride = self.owner.page().stride();
        ensure!(bank.bytes > 0 && bank.bytes % stride == 0, "MLA BMS bank of {} B is not whole {stride} B pages", bank.bytes);
        let (pages, rows) = (i64::try_from(bank.bytes / stride)?, i32::try_from(rows)?);
        ensure!(MlaBmsProgram::OpenWrite.scalars_valid(&[staging_slot_stride, pages, i64::from(rows)]),
            "MLA BMS open-page write of {rows} rows into {pages} pages at staging slot stride {staging_slot_stride}");
        // SAFETY: forwarded from this function's contract; the scalars passed the export's rules.
        unsafe { self.program.launch(&[latent, rope, bank.ptr, staging, physical_slots, staging_slots],
            &[Scalar::I64(staging_slot_stride), Scalar::I64(pages), Scalar::I32(rows)], stream) }
    }
}

/// A local MLA BMS launch (`launch`, a seal) on `device` takes a bank of that device: the
/// shared contract of [`MlaOpenWrite::launch`] and [`RankSealer::mla`], checked. A bank on
/// another device is refused, never written by an unmapped P2P access.
fn require_local_bank(device: i32, bank: &Buffer, launch: &str) -> Result<()> {
    ensure!(bank.device_id == device, "MLA BMS {launch} on device {device} into a bank on device {}", bank.device_id);
    Ok(())
}

/// The three bound programs of one latent page geometry ([`MlaBmsProgram::ALL`]).
pub struct MlaPrograms<'a> {
    pub open_write: MlaOpenWrite<'a>,
    pub seals: MlaSeals<'a>,
}

/// Whether `spec` is `program` for `owner`'s pages: its operands, scalar kinds and geometry.
/// The open-page writer must also take launches of `rows` rows (the seals are page-indexed).
pub fn check_mla(spec: &cuteafd_ffi::programs::ProgramSpec, name: &str, program: MlaBmsProgram, owner: MlaSealOwner, rows: usize)
    -> Result<()> {
    ensure!(spec.pointers.iter().map(String::as_str).eq(program.pointers().iter().copied()),
        "{name}: MLA BMS operands {:?} differ from {:?}", spec.pointers, program.pointers());
    ensure!(spec.scalar_kinds == program.scalar_kinds(), "{name}: MLA BMS scalars {:?} differ from {:?}",
        String::from_utf8_lossy(&spec.scalar_kinds), program.scalars());
    ensure!(owner.geometry_matches(program, &spec.geometry), "{name}: MLA BMS geometry {} differs from {}", spec.geometry,
        owner.geometry(program));
    ensure!(program != MlaBmsProgram::OpenWrite || spec.capacity_rows as usize >= rows,
        "{name}: MLA BMS open-page writer of {} rows cannot take {rows}-row launches", spec.capacity_rows);
    Ok(())
}

/// Bind the three MLA BMS programs `names` ([`MlaSealOwner::names`]) of `owner`'s pages on
/// `device` (its modules load in that device's context) after checking each export's operands,
/// scalars (`lli` for the writer and the staging seal, `li` for the launch-row seal) and
/// geometry against the shared ABI; the writer must take launches of `rows` rows. The one
/// binding every MLA family's BMS pages take.
pub fn bind_mla<'a>(device: Device<'a>, programs: &Programs<'a>, names: &[String; 3], owner: MlaSealOwner,
    rows: usize) -> Result<MlaPrograms<'a>> {
    for (name, program) in names.iter().zip(MlaBmsProgram::ALL) { check_mla(programs.spec(name)?, name, program, owner, rows)?; }
    device.run(|| {
        let [open_write, staging, from_rows] = MlaBmsProgram::ALL;
        let bound = |index: usize, program: MlaBmsProgram| programs.bound(&names[index], program.pointers());
        Ok(MlaPrograms { open_write: MlaOpenWrite { owner, device: device.id, program: bound(0, open_write)? },
            seals: MlaSeals { owner, staging: bound(1, staging)?, from_rows: bound(2, from_rows)? } })
    })
}

/// Each written row's `staging_slots` entry for an MLA writer ([`cuteafd_core::bms_mla_staging_slot`]):
/// `(request slot, rows, prefill call end)` per member; `-1` for a row its unit seals from the
/// launch's own rows.
pub fn mla_staging_slots(members: impl IntoIterator<Item = (usize, std::ops::Range<usize>, Option<usize>)>)
    -> Result<Vec<i32>> {
    let mut slots = Vec::new();
    for (slot, rows, prefill) in members {
        for position in rows.clone() {
            let staged = cuteafd_core::bms_mla_staging_slot(slot, position, prefill.map(|end| (&rows, end)));
            slots.push(match staged { Some(slot) => i32::try_from(slot)?, None => -1 });
        }
    }
    Ok(slots)
}

/// The rows of a parity rank's open page a positional mark at `len` keeps (RFC C6): only the
/// owner of the open page (`len / 64 % 2`) staged its rows; every other rank of a parity split,
/// and an aligned frontier, keeps none, so its mark segment is all zeros and one prefix always
/// yields the same bytes. Pass the result to [`BmsMarkSegment::stale`].
pub fn rank_mark_live_len(len: usize, rank: usize, parity: bool) -> usize {
    if parity && len / KV_BMS_SEAL_ROWS % 2 != rank { len - len % KV_BMS_SEAL_ROWS } else { len }
}

/// One BMS layer an MLA rank seals: its staging at slot 0, the launch's BF16 latent rows
/// `[rows, 512]` (a fused writer's `launch_rows`, or the pre-pass's `latent` an open-page writer
/// reads; one buffer serves every layer, a layer's seals being enqueued before the next layer's
/// writer) and its bank.
#[derive(Debug, Clone, Copy)]
pub struct MlaSealLayer {
    pub staging: *mut c_void,
    pub rows: *mut c_void,
    pub bank: Buffer,
}

/// A BMS bank on another device than the one whose stream writes or seals it by P2P: under
/// ContextSplit a layer's owner rank writes and seals that layer's pages in both parity banks
/// (ERNIE). The only way a launch names a remote bank ([`RankSealer::mla_peer`],
/// [`MlaOpenWrite::launch_peer`]); every local launch checks its bank is its own device's.
#[derive(Debug, Clone, Copy)]
pub struct PeerBank {
    bank: Buffer,
    /// The device whose launches write the bank.
    device: i32,
}

impl PeerBank {
    /// Map `bank`, a live allocation of another device, for launches on `device`: enable that
    /// device's peer access to the bank's device (idempotent), so the mapping exists rather than
    /// being assumed from a family's exchange.
    ///
    /// # Safety
    /// `bank` is a whole view of a live allocation of device `bank.device_id`, which outlives
    /// every launch naming it until the launching stream drains after the last one, and no other
    /// stream reads or writes the pages those launches touch without an ordering edge (the
    /// family's exchange or fence) between them.
    pub unsafe fn map(device: Device<'_>, bank: Buffer) -> Result<Self> {
        ensure!(!bank.ptr.is_null() && bank.bytes > 0 && bank.device_id >= 0 && bank.device_id != device.id,
            "BMS peer bank of {} B on device {} for device {}", bank.bytes, bank.device_id, device.id);
        device.run(|| device.library.cuda_enable_peer(bank.device_id))?;
        Ok(Self { bank, device: device.id })
    }
}

/// [`MlaSealLayer`] whose bank is on the peer device ([`RankSealer::mla_peer`]).
#[derive(Debug, Clone, Copy)]
pub struct MlaPeerSealLayer {
    pub staging: *mut c_void,
    pub rows: *mut c_void,
    pub bank: PeerBank,
}

/// Queue the open-page segment of one rank's positional mark (RFC C6, N1) on its prefix copy
/// stream: a capture copies the request slot's staging slice (`slot`) into the mark's segment
/// and zero-fills the rows past `len % 64` in every layer, so one prefix always yields the same
/// bytes; a restore copies the segment back into the slot.
///
/// # Safety
/// `slot` and `segment` are views of live allocations of rank `rank`, each
/// [`BmsMarkSegment::bytes`] long, kept until a later [`PrefixCopies::drain`].
pub unsafe fn copy_open_page(copies: &PrefixCopies<'_>, library: &cuteafd_ffi::NativeLibrary, rank: usize,
    layout: BmsMarkSegment, slot: Buffer, segment: Buffer, len: usize, capture: bool) -> Result<()> {
    let bytes = layout.checked_bytes().context("BMS mark segment bytes")?;
    ensure!(slot.bytes == bytes && segment.bytes == bytes, "BMS mark segment views are not {bytes} B");
    let (dst, src) = if capture { (segment, slot) } else { (slot, segment) };
    copies.ordered(rank, |stream| {
        // SAFETY: forwarded from this function's contract; `ordered` fences the copy stream
        // against every reader of these allocations.
        unsafe { library.copy_d2d_async(dst, src, bytes, stream)? };
        if capture {
            for range in layout.stale(len) {
                let view = crate::shared::prefix::view(segment, range.start, range.len())?;
                // SAFETY: as above; the stale range lies inside the segment.
                unsafe { library.cuda_zero_bytes_async(view, range.len(), stream)? };
            }
        }
        Ok(())
    })
}

/// The landed MLA Option (a) exports (sparkinfer-glmrt 1a2dfed64f `mla_bms.py`), as each
/// family's opt-in BMS inventory names them.
#[cfg(any(test, feature = "test-support"))]
pub fn mla_fixture() -> Vec<serde_json::Value> {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../../../cuteafd-daemon/tests/fixtures/mla_bms_programs_1a2dfed6.json")).unwrap();
    manifest["programs"].as_array().unwrap().clone()
}

/// The fixture's entry `name` as the runtime reads it from `PROGRAMS.json`.
#[cfg(any(test, feature = "test-support"))]
pub fn mla_fixture_spec(name: &str) -> cuteafd_ffi::programs::ProgramSpec {
    let entry = mla_fixture().into_iter().find(|entry| entry["name"] == name).unwrap_or_else(|| panic!("{name} not exported"));
    let kinds = entry["scalars"].as_array().unwrap().iter().map(|scalar| if scalar["type"] == "int64" { b'l' } else { b'i' }).collect();
    cuteafd_ffi::programs::ProgramSpec { name: name.into(),
        pointers: entry["pointers"].as_array().unwrap().iter().map(|pointer| pointer["name"].as_str().unwrap().into()).collect(),
        scalar_kinds: kinds, scratch: Default::default(), capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32,
        geometry: entry["geometry"].clone() }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The local MLA BMS launches (`MlaOpenWrite::launch`, `RankSealer::mla`) refuse a bank on
    /// another device: a remote bank is written only through the explicit `PeerBank` opt-in.
    #[test]
    fn local_bms_launches_refuse_a_foreign_device_bank() {
        let bank = |device_id| Buffer { ptr: 0x1000 as *mut c_void, bytes: 27712, device_id, flags: 0 };
        assert!(require_local_bank(0, &bank(0), "seal").is_ok());
        assert!(require_local_bank(1, &bank(1), "open-page write").is_ok());
        let error = require_local_bank(0, &bank(1), "seal").unwrap_err().to_string();
        assert_eq!(error, "MLA BMS seal on device 0 into a bank on device 1");
        assert!(require_local_bank(1, &bank(0), "open-page write").is_err());
    }

    /// CPU design witness for the Qwen4-MoE Phase2B complete-call migration.
    /// This does not instantiate `PreparedRankSealer` or claim runtime wiring:
    /// evaluate the actual admitted shape, shared member planner and Whole256
    /// encoder together before changing the production owner/guard lifecycle.
    #[test]
    fn qwen4_moe_phase2b_whole_call_preflight_contract() -> Result<()> {
        use cuteafd_loader_qwen4::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
        use cuteafd_loader_qwen4::{plan::families::qwen4_moe::prefill_limits, plan::families::qwen4_moe::CAPACITIES};
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        use cuteafd_core::BmsPreparedSealBanks;

        let hf = serde_json::from_str(include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let full = cfg.attention.iter().map(|&layer| layer == Qwen4Attention::Full).collect::<Vec<_>>();
        let first_full = full.iter().position(|has| *has).context("real MoE full layer")?;
        assert!(first_full > 0, "real prefix of only recurrent layers");
        let total_full = full.iter().filter(|has| **has).count();
        let whole = SealPages::Whole { pool_rows: 256 };
        whole.check()?;
        let slots = 8;
        let mut cases = 0;
        let mut extra_members = 0;
        let mut rejected_shapes = 0;
        let mut max_span = 0;
        for cap in CAPACITIES {
            for waves in 1..=4u64 {
                let Ok(resolved) = prefill_shape(6, prefill_limits(false), PrefillOverrides {
                    unit_rows: Some(u64::from(cap)), waves: Some(waves), ..Default::default()
                }) else { rejected_shapes += 1; continue; };
                let (unit_rows, span) = (usize::try_from(resolved.unit_rows)?, usize::try_from(resolved.span_rows)?);
                assert_eq!(span, unit_rows * waves as usize);
                max_span = max_span.max(span);
                let bank = BmsPreparedSealBanks::new(slots, span)?;
                let capacity = usize::try_from(bank.prefill_bytes)?;
                // The proposed planner charges full call extent, not concurrent member count.
                // A short resumed head can introduce an additional member beyond waves.
                for start in 0..64 {
                    for len in [1, 63, unit_rows, span] {
                        let end = start + len;
                        let units = (0..end.div_ceil(256) as u32).map(|unit| 7 + unit).collect::<Vec<_>>();
                        let members = crate::shared::bms_seal::call_units(true, start, len, unit_rows, 1, full.len())?;
                        extra_members += usize::from(members.len() > waves as usize);
                        let mut groups = Vec::new();
                        for member in &members {
                            let mut sealer = PrefillSealer::default();
                            sealer.member(3, &units, 256, start + member.rows.start..start + member.rows.end, end, 0)?;
                            groups.extend(sealer.lists().map(|list| list.to_vec()));
                        }
                        let sites = groups.iter().filter(|g| !g.is_empty()).count();
                        let max_pages = Some(i64::from(units.last().copied().unwrap() + 1) * 4);
                        let shape = |bank, layers| PreparedRankShape { bank, capacity, pages: &whole,
                            slots, max_pages, launch_rows: unit_rows, layers };
                        // A real all-GDN prefix cut has no prepared rank at all; a rank with
                        // that cut followed by full layers on its peer has just one retained
                        // prepared rank. The positional array retains global layer indices.
                        let (plans, uploads, pending) = plan_rank_shapes(PreparedKind::Prefill, &groups, 1,
                            [shape(0, full.clone())])?;
                        assert_eq!(plans.len(), 1);
                        assert_eq!(pending, sites * total_full);
                        let count = groups.iter().map(Vec::len).sum::<usize>();
                        let bytes = uploads[0].as_ref().map_or(0, Vec::len);
                        assert_eq!(bytes, count * 8);
                        assert!(bytes <= capacity);
                        let split = full.len() / 2;
                        let left = full.iter().enumerate().map(|(i, &f)| i < split && f).collect();
                        let right = full.iter().enumerate().map(|(i, &f)| i >= split && f).collect();
                        let (_, both, both_pending) = plan_rank_shapes(PreparedKind::Prefill, &groups, 2,
                            [shape(0, left), shape(1, right)])?;
                        assert_eq!(both_pending, pending);
                        assert_eq!(both[0], uploads[0]);
                        assert_eq!(both[1], uploads[0]);
                        // Verify each named Whole256 subpage against the independent expected
                        // record table expansion. No actual device allocation is simulated.
                        for seal in groups.iter().flatten() {
                            assert_eq!(whole.page(seal)?, Some((4 * seal.unit + seal.row / 64) as i32));
                        }
                        cases += 1;
                    }
                }
            }
        }
        assert!(extra_members > 0);
        assert!(rejected_shapes > 0);
        assert_eq!(max_span, 8256); // actual Qwen admission, not universal MiMo 16384 maximum
        eprintln!("{cases} real-shape/member plans; {extra_members} exceed live wave slots; {rejected_shapes} refused shapes; max span {max_span}");
        // Direct split with a partial resident model returns successful None
        // after the lead chunk; only its group pair is allowed to owe visits.
        let (start, end) = (63, 128);
        let mut first = PrefillSealer::default();
        first.member(3, &[7], 256, start..64, end, 0)?;
        let mut second = PrefillSealer::default();
        second.member(3, &[7], 256, 64..end, end, 0)?;
        let first_groups = first.lists().map(|list| list.to_vec());
        let full_groups = first_groups.clone().into_iter().chain(second.lists().map(|list| list.to_vec())).collect::<Vec<_>>();
        let cut = first_full + 1;
        let resident = full[..cut].to_vec();
        let shape = || PreparedRankShape { bank: 0, capacity: 8 * (slots + 2), pages: &whole,
            slots, max_pages: Some(32), launch_rows: 128, layers: resident.clone() };
        let (_, first_upload, first_pending) = plan_rank_shapes(PreparedKind::Prefill, &first_groups, 1, [shape()])?;
        let (_, both_upload, both_pending) = plan_rank_shapes(PreparedKind::Prefill, &full_groups, 1, [shape()])?;
        assert_eq!(first_pending, 1);
        assert_eq!(both_pending, 2);
        assert_eq!(first_upload[0].as_ref().unwrap().len(), 8);
        assert_eq!(both_upload[0].as_ref().unwrap().len(), 16);
        // Empty shapes can reduce to zero work in the pure planner, but that
        // alone doesn't validate the logical slot/table; an explicit
        // no-consumer runtime variant still needs that validation.
        let (none, none_upload, none_pending) = plan_rank_shapes(PreparedKind::Prefill, &first_groups, 0,
            std::iter::empty::<PreparedRankShape<'_, '_>>())?;
        assert!(none.is_empty() && none_upload.is_empty() && none_pending == 0);
        Ok(())
    }

    #[test]
    fn prepared_bms_compact_lists_keep_four_byte_alignment_and_eight_bytes_per_page() {
        let pages = SealPages::Whole { pool_rows: 64 };
        let seals = [
            BmsSeal { slot: 2, unit: 3, row: 0, start: FROM_STAGING },
            BmsSeal { slot: 0, unit: 4, row: 0, start: 0 },
            BmsSeal { slot: 2, unit: 5, row: 0, start: FROM_STAGING },
        ];
        let mut output = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let compact = compact_list(&mut output, &seals, 32, &pages, 3, Some(7), 64, &mut seen).unwrap();
        assert_eq!(compact, PreparedList { offsets: [0, 8, 16, 20], staged: 2, launched: 1 });
        assert_eq!(words(&output), [2, 2, 3, 5, 0, 4]);
        assert_eq!(output.len(), 3 * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES);
        // A second one-entry group doesn't align either array up to 8/16 bytes.
        let next = [BmsSeal { slot: 1, unit: 6, row: 0, start: 0 }];
        let compact = compact_list(&mut output, &next, 32, &pages, 3, Some(7), 64, &mut seen).unwrap();
        assert_eq!(compact.offsets, [24, 24, 24, 28]);
        assert_eq!(output.len(), 32);
        assert!(compact_list(&mut output, &[], 32, &pages, 3, Some(7), 64, &mut seen).unwrap().is_empty());
        assert_eq!(output.len(), 32);
    }

    #[test]
    fn prepared_bms_compact_narrow_units_fit_whole_call_without_padding() {
        let pages = SealPages::Whole { pool_rows: 64 };
        let capacity = (1 + 16384 / 64) * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES;
        let mut output = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        // A page-aligned 16K prompt, one admitted ring, 256 64-row units.
        // Every completed page is sealed once, even though there are 512
        // nonempty i32 subarrays across the actual units.
        let units = (0..256u32).collect::<Vec<_>>();
        for unit in 0..256 {
            let mut member = PrefillSealer::default();
            member.member(0, &units, 64, unit * 64..(unit + 1) * 64, 16384, 0).unwrap();
            for group in member.lists() {
                let list = compact_list(&mut output, group, capacity, &pages, 1, Some(256), 64, &mut seen).unwrap();
                assert!(list.offsets.into_iter().all(|n| n % 4 == 0));
            }
        }
        assert_eq!(seen.len(), 256);
        assert_eq!(output.len(), 256 * 8);
        assert!(output.len() <= capacity);
    }

    #[test]
    fn prepared_bms_preflight_refuses_bad_extent_slot_and_duplicate() {
        let pages = SealPages::Whole { pool_rows: 64 };
        let mut output = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let valid = BmsSeal { slot: 0, unit: 0, row: 0, start: FROM_STAGING };
        for bad in [
            BmsSeal { slot: 1, ..valid },
            BmsSeal { unit: 2, ..valid },
            BmsSeal { start: 1, ..valid },
        ] {
            assert!(compact_list(&mut output, &[bad], 8, &pages, 1, Some(2), 64, &mut seen).is_err());
            assert!(output.is_empty());
            seen.clear(); // a failing plan is discarded, not published
        }
        compact_list(&mut output, &[valid], 8, &pages, 1, Some(2), 64, &mut seen).unwrap();
        assert!(compact_list(&mut output, &[valid], 16, &pages, 1, Some(2), 64, &mut seen).is_err());
        assert!(compact_list(&mut output, &[BmsSeal { unit: 1, ..valid }], 8, &pages, 1, Some(2), 64, &mut seen).is_err());
        assert_eq!(output.len(), 8);
    }

    #[test]
    fn prepared_bms_all_rank_plan_is_atomic_and_empty_or_shared_uploads_are_exact() {
        let pages = SealPages::Whole { pool_rows: 64 };
        let shape = |bank, max_pages| PreparedRankShape {
            bank, capacity: 24, pages: &pages, slots: 2, max_pages: Some(max_pages),
            launch_rows: 192, layers: vec![true, false, true],
        };
        // Two legal packed members, each with launch-local start rows; the
        // second member closes a resumed page from its own staging slot.
        let mut first = PrefillSealer::default();
        first.member(0, &[0, 1], 64, 0..128, 128, 0).unwrap();
        let mut second = PrefillSealer::default();
        second.member(1, &[2], 64, 63..64, 64, 0).unwrap();
        let groups = [&first, &second].into_iter().flat_map(|member| member.lists().map(|list| list.to_vec())).collect::<Vec<_>>();

        // All-rank preflight returns no upload plan when any later rank's
        // actual pool extent rejects a page. No FFI object is needed here.
        assert!(plan_rank_shapes(PreparedKind::Prefill, &groups, 2, [shape(0, 3), shape(1, 2)]).is_err());
        let (_, uploads, pending) =
            plan_rank_shapes(PreparedKind::Prefill, &groups, 2, [shape(0, 3), shape(1, 3)]).unwrap();
        assert_eq!(uploads.iter().map(|entry| entry.as_ref().unwrap().len()).collect::<Vec<_>>(), [24, 24]);
        assert_eq!(pending, 12); // 3 nonempty sites * 2 layers * 2 ranks
        let (_, shared, pending) =
            plan_rank_shapes(PreparedKind::Prefill, &groups, 1, [shape(0, 3), shape(0, 3)]).unwrap();
        assert_eq!(shared[0], uploads[0]); // one upload, both sets of launches
        assert_eq!(pending, 12);
        let (_, empty, pending) =
            plan_rank_shapes(PreparedKind::Commit, &[Vec::new()], 2, [shape(0, 3), shape(1, 3)]).unwrap();
        assert!(empty.iter().all(Option::is_none));
        assert_eq!(pending, 0);
    }

    #[test]
    fn prepared_bms_muse_commit_visits_each_planned_rank_in_order() -> Result<()> {
        use crate::shared::bms_seal::{commit_seals, RecordingSealer};
        let pages = SealPages::Whole { pool_rows: 64 };
        let shape = |bank| PreparedRankShape {
            bank, capacity: 32, pages: &pages, slots: 4, max_pages: Some(44),
            launch_rows: 2752, layers: vec![true; 16],
        };
        let mut seals = commit_seals(0, &[40, 41], 64, 63, 64)?;
        seals.extend(commit_seals(3, &[42, 43], 64, 127, 128)?);
        // Pure actual planner/compact list, with explicit bank mapping not in
        // rank order. No native library, stream, or device memory required.
        let (plans, uploads, pending) = plan_rank_shapes(PreparedKind::Commit,
            &[seals.clone()], 2, [shape(1), shape(0)])?;
        assert_eq!(pending, 2);
        assert_eq!(uploads.iter().map(|bytes| bytes.as_ref().unwrap().len()).collect::<Vec<_>>(), [16, 16]);
        let recorders = [RecordingSealer::default(), RecordingSealer::default()];
        let mut order = Vec::new();
        visit_commit_ranks(plans.len(), |rank| {
            assert_eq!(plans[rank].bank, 1 - rank);
            assert_eq!(plans[rank].groups[0].staged, 2);
            assert_eq!(plans[rank].groups[0].launched, 0);
            assert!(plans[rank].pending[0][0]);
            order.push(rank);
            recorders[rank].seal(SealSite::Commit, &seals)
        })?;
        assert_eq!(order, [0, 1]);
        for recorder in recorders { assert_eq!(recorder.launches.into_inner(), [(SealSite::Commit, seals.clone())]); }
        // The order iterator also stops cleanly on a CPU validation refusal.
        let mut visited = Vec::new();
        let denied = visit_commit_ranks(plans.len(), |rank| {
            visited.push(rank);
            anyhow::bail!("fixture refused commit visit")
        });
        assert!(denied.is_err());
        assert_eq!(visited, [0]);
        Ok(())
    }

    #[test]
    fn prepared_bms_bank_identity_dedups_only_identical_mappings() {
        let bank = BankIdentity { device: 0, stream: 10, ptr: 0x100, bytes: 32, pool_rows: 64, kind: PreparedKind::Prefill };
        let mut banks = Vec::new();
        assert_eq!(dedup_bank(&mut banks, bank).unwrap(), 0);
        assert_eq!(dedup_bank(&mut banks, bank).unwrap(), 0);
        for conflicting in [
            BankIdentity { device: 1, ..bank },
            BankIdentity { stream: 11, ..bank },
            BankIdentity { bytes: 24, ..bank },
            BankIdentity { ptr: 0x104, ..bank },
            BankIdentity { pool_rows: 256, ..bank },
            BankIdentity { kind: PreparedKind::Commit, ..bank },
        ] {
            assert!(dedup_bank(&mut banks, conflicting).is_err());
        }
        assert_eq!(dedup_bank(&mut banks, BankIdentity { ptr: 0x120, kind: PreparedKind::Commit, ..bank }).unwrap(), 1);
        assert_eq!(banks.len(), 2);
    }

    #[test]
    fn prepared_bms_issue_requires_explicit_finish_or_latches_poison() {
        let state = Cell::new(PreparedState::Idle);
        let first = PreparedIssue::begin(&state).unwrap();
        assert_eq!(state.get(), PreparedState::Issuing);
        assert!(PreparedIssue::begin(&state).is_err());
        first.finish().unwrap();
        assert_eq!(state.get(), PreparedState::Idle);
        drop(PreparedIssue::begin(&state).unwrap());
        assert_eq!(state.get(), PreparedState::Poisoned);
        assert!(PreparedIssue::begin(&state).is_err());

        let state = Cell::new(PreparedState::Idle);
        let guard = PreparedIssue::begin(&state).unwrap();
        state.set(PreparedState::Poisoned);
        assert!(guard.finish().is_err());
        assert_eq!(state.get(), PreparedState::Poisoned);
    }

    #[test]
    fn prepared_bms_finish_closes_only_complete_producer_issue() {
        let state = Cell::new(PreparedState::Idle);
        let terminal = Cell::new(false);
        let submit = |complete: bool| -> Result<()> {
            crate::shared::experts::rtx::pair::submit(|| Ok(()),
                || { terminal.set(true); Ok(()) }, || {
                    let issue = PreparedIssue::begin(&state)?;
                    ensure!(complete, "producer phase incomplete");
                    issue.finish()?;
                    // A subsequent consumer/head error is still terminal to
                    // the engine, but the completed seal scope is closed.
                    anyhow::bail!("consumer phase refused")
                })
        };
        assert!(submit(true).is_err());
        assert!(terminal.get());
        assert_eq!(state.get(), PreparedState::Idle);
        terminal.set(false);
        assert!(submit(false).is_err());
        assert!(terminal.get());
        assert_eq!(state.get(), PreparedState::Poisoned);
        assert!(PreparedIssue::begin(&state).is_err());
    }

    #[test]
    fn absent_kernels_refuse_with_every_missing_name() {
        let names = vec!["muse_qk_norm_nope_full_kv_i4m".to_owned(), seal_name("muse", "_kv_i4m")];
        let error = require_exported("muse_spark", "GQA_KV_CACHE", "i4m", &names, |_| false).unwrap_err();
        assert_eq!(error.missing, "muse_qk_norm_nope_full_kv_i4m, muse_bms_seal_kv_i4m");
        let message = error.to_string();
        assert!(message.contains("muse_spark GQA_KV_CACHE=i4m needs BMS kernels this build does not export"), "{message}");
        assert!(message.contains("PROGRAMS.json"));
        let partial = require_exported("muse_spark", "GQA_KV_CACHE", "i4m", &names, |name| name.starts_with("muse_qk")).unwrap_err();
        assert_eq!(partial.missing, "muse_bms_seal_kv_i4m");
        assert_eq!(require_exported("muse_spark", "GQA_KV_CACHE", "i4m", &names, |_| true), Ok(()));
        // An MLA family names its own key.
        let mla = require_exported("ernie55_flash", "MLA_KV_CACHE", "i4m:i8", &[seal_name("ernie55_mla", "_i4m_i8")],
            |_| false).unwrap_err().to_string();
        assert!(mla.contains("ernie55_flash MLA_KV_CACHE=i4m:i8 needs BMS kernels")
            && mla.contains("ernie55_mla_bms_seal_i4m_i8") && mla.contains("pick another MLA_KV_CACHE value"), "{mla}");
    }

    #[test]
    fn writers_append_staging_operands_and_seal_lists_split_by_source() {
        assert_eq!(writer_pointers(&["k", "v", "slots"]), ["k", "v", "slots", "staging", "staging_slots", "launch_rows"]);
        assert_eq!(seal_names("minimax", "_kv_i8_i4m"), ["minimax_bms_seal_kv_i8_i4m", "minimax_bms_seal_from_kv_i8_i4m"]);
        let staging = cuteafd_core::BmsStaging::new(4, 3, 2048, 64).unwrap();
        assert_eq!(staging_slot_stride(staging).unwrap(), 3 * 64 * 2048);
        assert_eq!(writer_scalars(staging, true).unwrap(), [Scalar::I64(3 * 64 * 2048), Scalar::I64(2048)]);
        assert_eq!(writer_scalars(staging, false).unwrap(), [Scalar::I64(3 * 64 * 2048), Scalar::I64(0)],
            "decode writes no launch rows");
        let seals = [BmsSeal { slot: 3, unit: 7, row: 0, start: FROM_STAGING }, BmsSeal { slot: 0, unit: 1, row: 0, start: 128 },
            BmsSeal { slot: 5, unit: 9, row: 0, start: FROM_STAGING }];
        let gqa = SealPages::Whole { pool_rows: 64 };
        let lists = encode(&seals, 4, &gqa).unwrap();
        // source_slots | page_ids (staging) | token_starts | page_ids (launch rows), 4 entries each.
        assert_eq!(words(&lists.bytes), [3, 5, 0, 0, 7, 9, 0, 0, 128, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!((&lists.staged[..], lists.launched, lists.bytes.len()), (&[7, 9][..], 1, 4 * cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES));
        assert!(encode(&seals, 2, &gqa).is_err(), "more seals than entries");
        assert!(encode(&[BmsSeal { slot: 0, unit: 1, row: 64, start: FROM_STAGING }], 4, &gqa).is_err(), "seals take 64-row pages");
    }

    fn words(bytes: &[u8]) -> Vec<i32> { bytes.chunks(4).map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect() }

    #[test]
    fn encode_checked_maps_multi_page_units_and_bounds_pages_and_launch_rows() {
        // 256-row allocation units (Qwen4): unit 7 holds 64-row pages 28..32.
        let seals = [
            BmsSeal { slot: 2, unit: 7, row: 0, start: FROM_STAGING },
            BmsSeal { slot: 0, unit: 7, row: 64, start: 0 },
            BmsSeal { slot: 0, unit: 7, row: 128, start: 64 },
            BmsSeal { slot: 5, unit: 7, row: 192, start: FROM_STAGING },
        ];
        let qwen = SealPages::Whole { pool_rows: 256 };
        let lists = encode_checked(&seals, 4, &qwen, Some(32), Some(128)).unwrap();
        // source_slots | page_ids (staging) | token_starts | page_ids (launch rows)
        assert_eq!(words(&lists.bytes), [2, 5, 0, 0, 28, 31, 0, 0, 0, 64, 0, 0, 29, 30, 0, 0]);
        assert_eq!((&lists.staged[..], lists.launched), (&[28, 31][..], 2));
        // Out-of-bounds pool page fails closed.
        assert!(encode_checked(&seals, 4, &qwen, Some(31), Some(128)).is_err(), "page 31 >= num_pages 31");
        // Out-of-bounds launch_rows window (start 64 + 64 > 120) fails closed.
        assert!(encode_checked(&seals, 4, &qwen, Some(32), Some(120)).is_err(), "launch row past capacity");
        // Invalid subpage row, pool_rows, or negative staging slot fails closed.
        assert!(encode_checked(&[BmsSeal { slot: 0, unit: 0, row: 32, start: FROM_STAGING }], 4, &qwen, None, None).is_err());
        assert!(encode_checked(&[BmsSeal { slot: 0, unit: 0, row: 256, start: FROM_STAGING }], 4, &qwen, None, None).is_err());
        assert!(encode_checked(&[BmsSeal { slot: 0, unit: 0, row: 0, start: FROM_STAGING }], 4, &SealPages::Whole { pool_rows: 48 }, None, None).is_err());
        assert!(encode_checked(&[BmsSeal { slot: -1, unit: 0, row: 0, start: FROM_STAGING }], 4, &qwen, None, None).is_err());
    }

    /// Every MLA family's Option (a) exports bind through the one shared ABI: each of the 60
    /// landed manifests is exactly the program its family's [`MlaSealOwner`] names, with the
    /// shared operands, the `lli` / `li` scalars and the owner's geometry, and refuses every
    /// other owner and program.
    #[test]
    fn mla_option_a_manifests_match_the_shared_abi_and_owner_geometry() {
        use cuteafd_core::MlaBmsNames::{Kv, Tag};
        use MlaKvLayout::{I4m, I4mRopeI8};
        let programs = mla_fixture();
        assert_eq!(programs.len(), 60, "20 family page geometries, three exports each");
        // (family, prefix, naming, the latent page geometries its owners take).
        let rope = [(I4m, true), (I4mRopeI8, true)];
        let families: [(&str, &str, cuteafd_core::MlaBmsNames, &[(MlaKvLayout, bool)]); 10] = [
            ("glm5", "glm", Kv { mixed: false }, &rope),
            ("mistral_large4", "ml4", Kv { mixed: true }, &[(I4m, true), (I4mRopeI8, true), (I4mRopeI8, false)]),
            ("glm5_flash", "glmf", Kv { mixed: false }, &[(I4m, false)]),
            ("ernie55_flash", "ernie55", Tag, &rope),
            ("hy4", "hy4", Tag, &rope), ("hy4", "hy42", Tag, &rope),
            ("hy4_flash", "hy4f", Tag, &rope), ("hy4_flash", "hy4f2", Tag, &rope),
            ("kimi_k3", "kimik3", Kv { mixed: false }, &rope), ("kimi_k31", "kimik31", Kv { mixed: false }, &rope)];
        let owners: Vec<MlaSealOwner> = [(I4m, true), (I4mRopeI8, true), (I4m, false)].into_iter()
            .map(|(layout, rope)| MlaSealOwner::new(layout, rope).unwrap()).collect();
        let mut bound = std::collections::BTreeSet::new();
        for (family, prefix, naming, geometries) in families {
            for &(layout, rope) in geometries {
                let owner = MlaSealOwner::new(layout, rope).unwrap();
                for (program, name) in MlaBmsProgram::ALL.into_iter().zip(owner.names(prefix, naming)) {
                    let entry = programs.iter().find(|entry| entry["name"] == name.as_str())
                        .unwrap_or_else(|| panic!("{name} not exported"));
                    assert_eq!(entry["family"], family, "{name}");
                    let listed: Vec<_> = entry["pointers"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap()).collect();
                    assert_eq!(listed, program.pointers(), "{name}: pointers");
                    let listed: Vec<_> = entry["scalars"].as_array().unwrap().iter()
                        .map(|s| (s["name"].as_str().unwrap(), s["type"].as_str().unwrap())).collect();
                    assert_eq!(listed, program.scalars(), "{name}: scalars");
                    assert_eq!(owner.check_entry(program, entry), Ok(()), "{name}");
                    // The geometry the export bakes is the owner's, key for key (ERNIE and Hy4 add `kv_format`).
                    let mut baked = entry["geometry"].clone();
                    if let Some(format) = baked.as_object_mut().unwrap().remove("kv_format") { assert_eq!(format, baked["kv_cache"], "{name}"); }
                    assert_eq!(baked, owner.geometry(program), "{name}");
                    assert_eq!(entry["pointers"][if program == MlaBmsProgram::OpenWrite { 2 } else { 1 }]["shape"],
                        format!("[pages,{}]", owner.page().stride()), "{name}");
                    // The runtime's view of the same entry binds, with the kinds a launch passes.
                    let spec = mla_fixture_spec(&name);
                    check_mla(&spec, &name, program, owner, 4096).unwrap();
                    assert_eq!(check_mla(&spec, &name, program, owner, 4097).is_err(), program == MlaBmsProgram::OpenWrite, "{name}: capacity");
                    assert_eq!(spec.scalar_kinds, if program == MlaBmsProgram::SealFrom { b"li".to_vec() } else { b"lli".to_vec() }, "{name}");
                    for other in owners.iter().filter(|other| other.page() != owner.page()) {
                        assert!(other.check_entry(program, entry).is_err() && check_mla(&spec, &name, program, *other, 64).is_err(), "{name} as {other:?}");
                    }
                    for other in MlaBmsProgram::ALL.into_iter().filter(|other| *other != program) {
                        assert!(owner.check_entry(other, entry).is_err() && check_mla(&spec, &name, other, owner, 64).is_err(), "{name} as {other:?}");
                    }
                    // The export's own host validator agrees with the shared scalar rules.
                    let probes = entry["scalar_probes"].as_array().unwrap();
                    assert!(probes.len() >= 7, "{name}");
                    for probe in probes {
                        let scalars: Vec<i64> = probe["scalars"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                        assert_eq!(program.scalars_valid(&scalars), probe["valid"].as_bool().unwrap(), "{name} {scalars:?}");
                    }
                    assert!(bound.insert(name));
                }
            }
        }
        assert_eq!(bound.len(), programs.len(), "every exported MLA BMS program is some family's");
    }

    /// A writer stages only what a staging seal reads; the seal lists name a rank's own 64-row
    /// pages, whole pool pages or parity shards.
    #[test]
    fn mla_writers_stage_open_pages_and_seal_lists_follow_each_ranks_pages() {
        // A 200-row call in one unit: pages 0..2 seal from the launch rows (not staged), page 3
        // stays open in slot 2; a decode window of 4 rows and a resumed page stay in their slot.
        let slots = mla_staging_slots([(2, 0..200, Some(200)), (5, 60..64, None), (7, 100..128, Some(300))]).unwrap();
        let expected: Vec<i32> = (0..200).map(|p| if p >= 192 { 2 } else { -1 }).chain([5; 4]).chain([7; 28]).collect();
        assert_eq!(slots, expected);
        // 256-row pool pages (ERNIE): page ids count 64-row pages, launch-row seals keep their row.
        let seals = [BmsSeal { slot: 2, unit: 9, row: 128, start: FROM_STAGING }, BmsSeal { slot: 2, unit: 3, row: 64, start: 128 }];
        let lists = encode(&seals, 3, &SealPages::Whole { pool_rows: 256 }).unwrap();
        assert_eq!(words(&lists.bytes), [2, 0, 0, 38, 0, 0, 128, 0, 0, 13, 0, 0]);
        assert_eq!((lists.staged, lists.launched), (vec![38], 1));
        assert!(encode(&[BmsSeal { slot: 0, unit: 1, row: 256, start: FROM_STAGING }], 3, &SealPages::Whole { pool_rows: 256 }).is_err());
        assert!(encode(&[BmsSeal { slot: 0, unit: 1, row: 32, start: FROM_STAGING }], 3, &SealPages::Whole { pool_rows: 256 }).is_err());
        // Parity shards (Kimi ContextSplit): each rank seals the pages it holds, at its own ids.
        let seals = [BmsSeal { slot: 1, unit: 6, row: 0, start: FROM_STAGING }, BmsSeal { slot: 1, unit: 7, row: 0, start: 0 },
            BmsSeal { slot: 1, unit: 8, row: 0, start: 64 }, BmsSeal { slot: 4, unit: 11, row: 0, start: FROM_STAGING }];
        let parity = |rank| SealPages::Parity { pool_rows: 64, rank, ranks: 2, family: "kimi_k3", layout: MlaKvLayout::I4m, sync: None };
        let [even, odd] = [0, 1].map(|rank| encode(&seals, 4, &parity(rank)).unwrap());
        assert_eq!(words(&even.bytes), [1, 0, 0, 0, 3, 0, 0, 0, 64, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(words(&odd.bytes), [4, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0]);
        assert_eq!(((even.staged, even.launched), (odd.staged, odd.launched)), ((vec![3], 1), (vec![5], 1)));
        // A rank's list holds its own seals only: two of these four fit a two-entry list.
        assert!(encode(&seals, 2, &parity(0)).is_ok() && encode(&seals, 1, &parity(0)).is_err());
        for pages in [SealPages::Whole { pool_rows: 0 }, SealPages::Whole { pool_rows: 96 },
            SealPages::Parity { pool_rows: 64, rank: 2, ranks: 2, family: "kimi_k3", layout: MlaKvLayout::I4m, sync: None },
            SealPages::Parity { pool_rows: 64, rank: 0, ranks: 1, family: "kimi_k3", layout: MlaKvLayout::I4m, sync: None }] {
            assert!(pages.check().is_err());
        }
        parity(1).check().unwrap();
    }

    /// The ContextSplit ordering: a parity owner's staged seal of a page a prefill unit resumed
    /// is refused until the family wires the page synchronization, and with it the owner syncs
    /// exactly those pages of that layer; no other seal needs it.
    #[test]
    fn context_split_resumed_pages_are_refused_until_the_family_wires_the_sync() {
        struct Sync;
        impl SplitPageSync for Sync {
            fn sync(&self, _layer: usize, _pages: &[i32]) -> Result<()> { Ok(()) }
        }
        let parity = |sync: Option<Box<dyn SplitPageSync>>| SealPages::Parity { pool_rows: 64, rank: 0, ranks: 2, family: "kimi_k3",
            layout: MlaKvLayout::I4mRopeI8, sync };
        let (before, after) = (SealSite::PrefillBefore { layer: 3 }, SealSite::PrefillAfter { layer: 3 });
        let unwired = parity(None);
        let error = unwired.resumed(before, &[5]).err().unwrap();
        assert_eq!(error.downcast_ref::<BmsSplitResumeNotSynced>(),
            Some(&BmsSplitResumeNotSynced { family: "kimi_k3", choice: "i4m:i8" }));
        assert!(error.to_string().contains("full-page synchronization before any peer's gathered attention"), "{error}");
        // Pages sealed from the launch rows only, the call's final page and a decode commit pass.
        assert!(unwired.resumed(before, &[]).unwrap().is_none());
        assert!(unwired.resumed(after, &[5]).unwrap().is_none() && unwired.resumed(SealSite::Commit, &[5]).unwrap().is_none());
        let wired = parity(Some(Box::new(Sync)));
        assert_eq!(wired.resumed(before, &[5]).unwrap().map(|(_, layer)| layer), Some(3));
        assert!(wired.resumed(after, &[5]).unwrap().is_none());
        // A rank holding its pages whole owes no synchronization.
        assert!(SealPages::Whole { pool_rows: 256 }.resumed(before, &[5]).unwrap().is_none());
    }

    #[test]
    fn seal_exports_bind_only_their_exact_pages_and_staging() {
        let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, 8, 128, 128, KV_BMS_SEAL_ROWS);
        let geometry = SealGeometry { kv_format: "i4m", kv_heads: 8, k_dim: 128, v_dim: 128, page, channels: 2048 };
        // `gqa_bms_seal.py` `_bms_geometry_dict` of an 8 x 128 i4m page.
        let mut exported = serde_json::json!({ "kv_heads": 8, "k_dim": 128, "v_dim": 128, "kv_format": "i4m",
            "kv_cache": "i4m", "bms_version": KV_BMS_PAGE_VERSION, "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": 64, "block_rows": 16, "record_bytes": 1104, "header_bytes": 1056, "page_stride_bytes": 74_880,
            "staging_channels": 2048, "staging_row_bytes": 4096, "mode": "staging" });
        assert!(geometry.matches(&exported, SEAL_MODE));
        assert!(!geometry.matches(&exported, SEAL_FROM_MODE), "the launch-row seal is its own export");
        // A 16 x 64 record has the same staging channels: the dims tell them apart.
        for (key, value) in [("kv_format", serde_json::json!("i4")), ("page_stride_bytes", serde_json::json!(70_656)),
            ("staging_channels", serde_json::json!(1024)), ("bms_version", serde_json::json!(2)),
            ("kv_heads", serde_json::json!(16)), ("k_dim", serde_json::json!(64)), ("v_dim", serde_json::json!(0)),
            ("mode", serde_json::json!("from_kv")), ("kv_cache", serde_json::json!("i8:i4m")),
            ("block_rows", serde_json::json!(64)), ("staging_row_bytes", serde_json::json!(2048)),
            ("kv_bms_page_version", serde_json::json!(2))] {
            let saved = exported[key].clone();
            exported[key] = value;
            assert!(!geometry.matches(&exported, SEAL_MODE), "{key}");
            exported[key] = saved;
        }
    }

    /// Every Wave B GQA seal export (sparkinfer-glmrt dd15198a4f: Muse, MiMo, MiniMax, Step-5)
    /// binds through the one shared ABI: its manifest operands and scalars are the shared lists
    /// by name and type, in order, and the geometry it bakes is the one its family's
    /// [`SealOwner`] derives.
    #[test]
    fn wave_b_seal_manifests_match_the_shared_abi_and_owner_geometry() {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../cuteafd-daemon/tests/fixtures/gqa_bms_seal_programs_dd15198a.json")).unwrap();
        let programs = manifest["programs"].as_array().unwrap();
        assert_eq!(programs.len(), 36, "18 family geometries, two seal exports each");
        let mut bound = 0;
        for prefix in ["muse", "muse2", "mimof", "mimof2", "mimop", "mimop2", "minimax", "minimax_h2", "step5"] {
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
                let names = seal_names(prefix, layout.program_suffix());
                for (from, name) in [(false, &names[0]), (true, &names[1])] {
                    let entry = programs.iter().find(|entry| entry["name"] == name.as_str())
                        .unwrap_or_else(|| panic!("{name} not exported"));
                    let g = &entry["geometry"];
                    let (kv_heads, k_dim) = (g["kv_heads"].as_u64().unwrap() as usize, g["k_dim"].as_u64().unwrap() as usize);
                    let owner = if prefix.starts_with("minimax") {
                        SealOwner::Planes { layout, kv_heads, dim: k_dim, named: GqaBmsKvLayout::I4m }
                    } else if prefix == "step5" {
                        SealOwner::Planes { layout, kv_heads, dim: k_dim, named: layout }
                    } else {
                        SealOwner::Rows { layout, kv_heads, k_dim, v_dim: g["v_dim"].as_u64().unwrap() as usize }
                    };
                    let (pointers, scalars, mode) = cuteafd_core::bms_seal_abi(from);
                    assert_eq!(pointers, if from { SEAL_FROM_POINTERS } else { SEAL_POINTERS }, "{name}");
                    let listed: Vec<_> = entry["pointers"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap()).collect();
                    assert_eq!(listed, pointers, "{name}: pointers");
                    let listed: Vec<_> = entry["scalars"].as_array().unwrap().iter()
                        .map(|s| (s["name"].as_str().unwrap(), s["type"].as_str().unwrap())).collect();
                    assert_eq!(listed, scalars, "{name}: scalars");
                    assert!(cuteafd_core::bms_seal_entry_matches(from, entry), "{name}");
                    assert!(!cuteafd_core::bms_seal_entry_matches(!from, entry), "{name}: the other seal's ABI");
                    assert!(owner.geometry().matches(g, mode), "{name}: {:?} vs {g}", owner.geometry());
                    assert!(!owner.geometry().matches(g, cuteafd_core::bms_seal_abi(!from).2), "{name}: mode");
                    assert_eq!(entry["pointers"][1]["shape"], format!("[pages,{}]", owner.geometry().page.stride()), "{name}");
                    let mut wrong = entry.clone();
                    wrong["scalars"].as_array_mut().unwrap().swap(0, 1);
                    assert!(!cuteafd_core::bms_seal_entry_matches(from, &wrong), "{name}: scalar order");
                    let mut wrong = entry.clone();
                    wrong["pointers"].as_array_mut().unwrap().swap(2, 3);
                    assert!(!cuteafd_core::bms_seal_entry_matches(from, &wrong), "{name}: pointer order");
                    bound += 1;
                }
            }
        }
        assert_eq!(bound, programs.len());
    }

    /// Every Qwen4 / Qwen4-MoE / Dense Qwen (3.5 & 3.8) seal export from SparkInfer `dd15198a4f`
    /// (`gqa_bms_seal.py`) passes `bind_seals`'s `validate_seal_spec` gate via `SealOwner::Rows`,
    /// checking pointers, scalars, and all 15 `_bms_geometry_dict` keys fail-closed.
    #[test]
    fn qwen_seal_manifests_match_the_shared_abi_and_owner_geometry() {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../cuteafd-daemon/tests/fixtures/gqa_bms_seal_programs_qwen_dd15198a.json")).unwrap();
        let programs = manifest["programs"].as_array().unwrap();
        assert_eq!(programs.len(), 16, "4 Qwen prefixes x 2 unrotated BMS layouts x 2 seal exports");
        let mut bound = 0;
        for (prefix, kv_heads) in [("qwen4", 2usize), ("qwen4moe", 2), ("qwen35", 4), ("qwen38", 4)] {
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
                let owner = SealOwner::Rows { layout, kv_heads, k_dim: 256, v_dim: 256 };
                let names = seal_names(prefix, layout.program_suffix());
                for (from, name) in [(false, &names[0]), (true, &names[1])] {
                    let entry = programs.iter().find(|entry| entry["name"] == name.as_str())
                        .unwrap_or_else(|| panic!("{name} not exported"));
                    let g = &entry["geometry"];
                    assert_eq!(g.as_object().unwrap().len(), 15, "{name}: expected all 15 _bms_geometry_dict keys");
                    assert!(cuteafd_core::bms_seal_entry_matches(from, entry), "{name}");
                    assert!(!cuteafd_core::bms_seal_entry_matches(!from, entry), "{name}: opposite mode");
                    let spec = cuteafd_ffi::programs::ProgramSpec {
                        name: name.clone(),
                        pointers: entry["pointers"].as_array().unwrap().iter()
                            .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                        scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                            .map(|s| if s["type"] == "int64" { b'l' } else { b'i' }).collect(),
                        scratch: Default::default(),
                        capacity_rows: if from { 4096 } else { 64 },
                        geometry: g.clone(),
                    };
                    validate_seal_spec(name, from, owner, &spec)
                        .unwrap_or_else(|e| panic!("{name}: validate_seal_spec failed: {e:#}"));
                    assert!(validate_seal_spec(name, !from, owner, &spec).is_err(), "{name}: wrong seal kind");
                    assert_eq!(entry["pointers"][1]["shape"], format!("[pages,{}]", owner.geometry().page.stride()), "{name}");
                    // Mutating any single one of the 15 geometry keys must fail validate_seal_spec.
                    for key in g.as_object().unwrap().keys() {
                        let mut bad = spec.clone();
                        bad.geometry[key] = if g[key].is_string() { serde_json::json!("bogus") } else { serde_json::json!(999_999) };
                        assert!(validate_seal_spec(name, from, owner, &bad).is_err(), "{name}: unguarded key {key}");
                    }
                    bound += 1;
                }
            }
        }
        assert_eq!(bound, programs.len());
    }

    /// One owner's planes: a row owner seals its one `[K|V]` record at channel 0; a planar
    /// owner seals K (when the keys carry means) then V at its `kv_heads x dim` channel, both
    /// views offset inside the staging and launch rows; pools must be whole pages.
    #[test]
    fn owners_lay_out_their_planes_inside_the_staged_rows() {
        let planar = SealOwner::Planes { layout: GqaBmsKvLayout::I4m, kv_heads: 4, dim: 128, named: GqaBmsKvLayout::I4m };
        let stride = planar.geometry().page.stride();
        let pool = |at: usize, pages: usize| Buffer { ptr: at as *mut c_void, bytes: pages * stride, device_id: 0, flags: 0 };
        let planes = planar.layer_planes(0x1000 as *mut c_void, 0x9000 as *mut c_void, &[pool(10, 3), pool(20, 5)]).unwrap();
        assert_eq!(planes.iter().map(|p| (p.staging as usize, p.rows as usize, p.cache as usize, p.pages)).collect::<Vec<_>>(),
            [(0x1000, 0x9000, 10, 3), (0x1000 + 1024, 0x9000 + 1024, 20, 5)]);
        let value_only = SealOwner::Planes { layout: GqaBmsKvLayout::I8I4m, kv_heads: 4, dim: 128, named: GqaBmsKvLayout::I4m };
        assert_eq!((value_only.plane_channels(), value_only.channels()), (vec![0], 512));
        assert!(value_only.layer_planes(0x1000 as *mut c_void, 0x9000 as *mut c_void, &[pool(10, 3), pool(20, 5)]).is_err());
        let rows = SealOwner::Rows { layout: GqaBmsKvLayout::I4m, kv_heads: 4, k_dim: 192, v_dim: 128 };
        let whole = Buffer { ptr: 10 as *mut c_void, bytes: 2 * rows.geometry().page.stride(), device_id: 0, flags: 0 };
        let planes = rows.layer_planes(0x1000 as *mut c_void, 0x9000 as *mut c_void, &[whole]).unwrap();
        assert_eq!((planes.len(), planes[0].staging as usize, planes[0].pages), (1, 0x1000, 2));
        let torn = Buffer { bytes: whole.bytes + 16, ..whole };
        assert!(rows.layer_planes(0x1000 as *mut c_void, 0x9000 as *mut c_void, &[torn]).is_err());
    }

    /// Rotated BMS layouts (`i4mr`, `i8:i4mr`) reuse their exact unrotated sealer cubins strictly
    /// inside `SealOwner` (`geometry()` + `sealer_suffix()`), while preserving exact
    /// `(k_is_bms, v_is_bms, page_rows, channels, page_stride)` and failing closed on any
    /// cross-layout mismatch (RFC #493 §2.3).
    #[test]
    fn rotated_seal_owner_maps_strictly_to_exact_unrotated_sealer_base() {
        let qwen_manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../cuteafd-daemon/tests/fixtures/gqa_bms_seal_programs_qwen_dd15198a.json")).unwrap();
        let qwen_programs = qwen_manifest["programs"].as_array().unwrap();
        for (prefix, kv_heads) in [("qwen4", 2usize), ("qwen4moe", 2), ("qwen35", 4), ("qwen38", 4)] {
            for (rotated, base, other_base) in [
                (GqaBmsKvLayout::I4mr, GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m),
                (GqaBmsKvLayout::I8I4mr, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I4m),
            ] {
                let owner = SealOwner::Rows { layout: rotated, kv_heads, k_dim: 256, v_dim: 256 };
                let base_owner = SealOwner::Rows { layout: base, kv_heads, k_dim: 256, v_dim: 256 };
                assert_eq!(owner.layout(), rotated, "SealOwner retains rotated layout");
                assert_eq!(owner.geometry(), base_owner.geometry(), "exact sealer geometry + label match");
                assert_eq!(owner.sealer_suffix(rotated.program_suffix()).as_ref(), base.program_suffix());
                assert_eq!(owner.sealer_suffix(base.program_suffix()).as_ref(), base.program_suffix());
                assert_eq!(
                    owner.sealer_suffix(&format!("{}_tp2", rotated.program_suffix())).as_ref(),
                    format!("{}_tp2", base.program_suffix())
                );
                // Mismatched rotated suffix is never silently rewritten to the wrong base layout.
                let wrong_rot = if rotated == GqaBmsKvLayout::I4mr { GqaBmsKvLayout::I8I4mr } else { GqaBmsKvLayout::I4mr };
                assert_eq!(owner.sealer_suffix(wrong_rot.program_suffix()).as_ref(), wrong_rot.program_suffix());

                let names = seal_names(prefix, &owner.sealer_suffix(rotated.program_suffix()));
                assert_eq!(names, seal_names(prefix, base.program_suffix()));
                for (from, name) in [(false, &names[0]), (true, &names[1])] {
                    let entry = qwen_programs.iter().find(|entry| entry["name"] == name.as_str()).unwrap();
                    let spec = cuteafd_ffi::programs::ProgramSpec {
                        name: name.clone(),
                        pointers: entry["pointers"].as_array().unwrap().iter()
                            .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                        scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                            .map(|s| if s["type"] == "int64" { b'l' } else { b'i' }).collect(),
                        scratch: Default::default(),
                        capacity_rows: if from { 4096 } else { 64 },
                        geometry: entry["geometry"].clone(),
                    };
                    validate_seal_spec(name, from, owner, &spec).unwrap();
                    // Cross-layout spec (i4m vs i8:i4m) must fail closed.
                    let wrong_owner = SealOwner::Rows { layout: other_base, kv_heads, k_dim: 256, v_dim: 256 };
                    assert!(validate_seal_spec(name, from, wrong_owner, &spec).is_err());
                }
            }
        }

        // Planar owners also clear only rotation on both `layout` and `named`.
        let planar_rot = SealOwner::Planes {
            layout: GqaBmsKvLayout::I8I4mr,
            kv_heads: 4,
            dim: 128,
            named: GqaBmsKvLayout::I8I4mr,
        };
        let planar_base = SealOwner::Planes {
            layout: GqaBmsKvLayout::I8I4m,
            kv_heads: 4,
            dim: 128,
            named: GqaBmsKvLayout::I8I4m,
        };
        assert_eq!(planar_rot.geometry(), planar_base.geometry());
        assert_eq!(planar_rot.geometry().kv_format, "i8:i4m");
        assert_eq!(planar_rot.plane_channels(), planar_base.plane_channels());
    }
}
