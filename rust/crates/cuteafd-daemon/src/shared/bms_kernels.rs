//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the two seal programs a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs. Names, operands
//! and geometry follow the shared GQA sealers and the Qwen4 `attn_post` BMS writer of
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
//! A family serves a BMS layout only when its manifest exports every one of them
//! ([`require_exported`]); otherwise the launch fails closed before any allocation.
//!
//! The names, operands and refusal live in `cuteafd_core` beside the page rules, so a family's
//! planner refuses the same launch its runtime would.
use super::bms_seal::{BmsPageSealer, BmsSeal, SealSite, FROM_STAGING};
use crate::shared::memory::device::Device;
use crate::shared::prefix::PrefixCopies;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsEngineNotWired, BmsMarkSegment, BmsPageLayout, BmsStaging, GqaBmsKvLayout, MlaKvLayout,
    KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::cell::RefCell;
use std::ffi::c_void;

pub(crate) use cuteafd_core::{bms_seal_name as seal_name, bms_seal_names as seal_names, require_bms_exported as require_exported, KV_BMS_SEAL_FROM_POINTERS as SEAL_FROM_POINTERS,
    KV_BMS_SEAL_POINTERS as SEAL_POINTERS, KV_BMS_WRITER_POINTERS as WRITER_POINTERS};
pub(crate) use cuteafd_core::{KV_BMS_MLA_OPEN_WRITE_POINTERS as MLA_OPEN_WRITE_POINTERS,
    KV_BMS_MLA_SEAL_POINTERS as MLA_SEAL_POINTERS, KV_BMS_MLA_SCALARS as MLA_SCALARS};

/// The scalars a BMS record writer takes after its K1 program's: `staging_slot_stride`
/// ([`staging_slot_stride`]) and `launch_rows_stride`, `channels` BF16 elements between
/// launch rows in prefill and 0 in decode and verify (no launch rows written).
pub(crate) fn writer_scalars(staging: BmsStaging, prefill: bool) -> Result<[Scalar; 2]> {
    Ok([Scalar::I64(staging_slot_stride(staging)?), Scalar::I64(launch_rows_stride(staging, prefill)?)])
}

/// The writer's `launch_rows_stride`: one staged row's channels in prefill, 0 otherwise.
pub(crate) fn launch_rows_stride(staging: BmsStaging, prefill: bool) -> Result<i64> {
    let stride = if prefill { i64::try_from(staging.channels)? } else { 0 };
    ensure!(stride % 8 == 0, "BMS launch rows stride {stride} is not a multiple of 8 BF16");
    Ok(stride)
}

/// The `staging_slot_stride` scalar a BMS record writer takes after its K1 program's, and the
/// staging seal takes: BF16 elements between request slots of one layer's staging (a multiple
/// of 8).
pub(crate) fn staging_slot_stride(staging: BmsStaging) -> Result<i64> {
    let elements = staging.slot_bytes()? / 2;
    ensure!(elements % 8 == 0, "BMS staging slot stride {elements} is not a multiple of 8 BF16");
    Ok(i64::try_from(elements)?)
}

/// A BMS writer's operands: its K1 program's, then [`WRITER_POINTERS`].
pub(crate) fn writer_pointers(base: &[&'static str]) -> Vec<&'static str> {
    base.iter().chain(WRITER_POINTERS).copied().collect()
}

/// The geometry both seal exports of one plane bake (`gqa_bms_seal.py` `_bms_geometry_dict`),
/// checked against the family's storage before binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SealGeometry {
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

pub(crate) use cuteafd_core::{KV_BMS_SEAL_FROM_MODE as SEAL_FROM_MODE, KV_BMS_SEAL_MODE as SEAL_MODE};

/// How a family's BMS layer owns the pages its seals write; the one place a seal geometry and
/// its planes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SealOwner {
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
    /// BF16 channels of one staged (and launch) row (`C`).
    pub(crate) const fn channels(self) -> usize {
        match self {
            Self::Rows { layout, kv_heads, k_dim, v_dim } => layout.channels(kv_heads, k_dim, v_dim),
            Self::Planes { layout, kv_heads, dim, .. } => layout.channels(kv_heads, dim, dim),
        }
    }

    /// The geometry both seal exports of this owner bake.
    pub(crate) fn geometry(self) -> SealGeometry {
        let channels = self.channels();
        match self {
            Self::Rows { layout, kv_heads, k_dim, v_dim } => SealGeometry { kv_format: layout.label(), kv_heads, k_dim, v_dim,
                page: BmsPageLayout::gqa_rows(layout, kv_heads, k_dim, v_dim, KV_BMS_SEAL_ROWS), channels },
            Self::Planes { layout, kv_heads, dim, named } => {
                let [_, value] = BmsPageLayout::gqa_planes(layout, kv_heads, dim, KV_BMS_SEAL_ROWS);
                SealGeometry { kv_format: named.label(), kv_heads, k_dim: dim, v_dim: 0, page: value, channels }
            }
        }
    }

    /// The first channel inside a staged row of each sealed plane, in pool order: the row
    /// record; or the K plane (when the keys carry means), then the V plane.
    pub(crate) fn plane_channels(self) -> Vec<usize> {
        match self {
            Self::Rows { .. } => vec![0],
            Self::Planes { layout, kv_heads, dim, .. } =>
                if layout.key_means() { vec![0, kv_heads * dim] } else { vec![0] },
        }
    }

    /// One BMS layer's seal planes: its staging at slot 0, the launch rows, and the pool of each
    /// sealed plane in [`Self::plane_channels`] order, every pool a whole number of pages.
    pub(crate) fn layer_planes(self, staging: *mut c_void, rows: *mut c_void, pools: &[Buffer]) -> Result<Vec<SealPlane>> {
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
    pub(crate) fn matches(&self, geometry: &serde_json::Value, mode: &str) -> bool {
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
pub(crate) struct SealPrograms<'a> {
    pub owner: SealOwner,
    pub staging: BoundProgram<'a>,
    pub from_rows: BoundProgram<'a>,
}

/// Bind both seal programs of `prefix` and `suffix` on `device` (its modules load in that
/// device's context) after checking their operands, scalars and geometry against the shared
/// seal ABI and `owner`: the one binding every GQA family's seals take.
pub(crate) fn bind_seals<'a>(device: Device<'a>, programs: &Programs<'a>, prefix: &str, suffix: &str,
    owner: SealOwner) -> Result<SealPrograms<'a>> {
    let geometry = owner.geometry();
    let [staging, from_rows] = seal_names(prefix, suffix);
    for (name, from) in [(&staging, false), (&from_rows, true)] {
        let spec = programs.spec(name)?;
        ensure!(spec.scalar_kinds == cuteafd_core::bms_seal_scalar_kinds(from),
            "{name}: BMS seal scalars {:?} differ from {:?}", String::from_utf8_lossy(&spec.scalar_kinds),
            cuteafd_core::bms_seal_abi(from).1);
        ensure!(geometry.matches(&spec.geometry, cuteafd_core::bms_seal_abi(from).2),
            "{name}: BMS seal geometry differs from {geometry:?}");
    }
    device.run(|| Ok(SealPrograms { owner, staging: programs.bound(&staging, SEAL_POINTERS)?,
        from_rows: programs.bound(&from_rows, SEAL_FROM_POINTERS)? }))
}

/// One launch's seal lists as the programs read them, `entries` long each: the staging seals'
/// `source_slots` and `page_ids`, then the launch-row seals' `token_starts` and `page_ids`; and
/// the number of each. Seals are of whole 64-row pool pages.
pub(crate) fn encode(seals: &[BmsSeal], entries: usize) -> Result<(Vec<u8>, usize, usize)> {
    ensure!(seals.len() <= entries, "{} BMS seals exceed the {entries}-entry seal list", seals.len());
    let mut arrays = vec![vec![0i32; entries]; 4];
    let (mut staged, mut launched) = (0, 0);
    for seal in seals {
        ensure!(seal.row == 0, "BMS seal programs take 64-row pool pages, not a page at row {}", seal.row);
        let page = i32::try_from(seal.unit)?;
        if seal.start == FROM_STAGING {
            (arrays[0][staged], arrays[1][staged]) = (seal.slot, page);
            staged += 1;
        } else {
            ensure!(seal.start >= 0, "BMS seal launch row {}", seal.start);
            (arrays[2][launched], arrays[3][launched]) = (seal.start, page);
            launched += 1;
        }
    }
    let bytes = arrays.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    Ok((bytes, staged, launched))
}

/// One BMS layer's buffers its owner seals: its staging at slot 0, the packed launch rows and
/// the pool of each sealed plane, in [`SealOwner::plane_channels`] order.
#[derive(Debug, Clone)]
pub(crate) struct SealLayer {
    pub staging: *mut c_void,
    pub rows: *mut c_void,
    pub pools: Vec<Buffer>,
}

/// One plane of one BMS layer the seal programs write ([`SealOwner::layer_planes`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SealPlane {
    /// This layer's staging at the plane's first channel of slot 0.
    pub staging: *mut c_void,
    pub cache: *mut c_void,
    /// The pool's pages (the seals skip a page id outside it).
    pub pages: i64,
    /// The packed launch rows at the plane's first channel.
    pub rows: *mut c_void,
}

/// One rank's seal launches: its programs, its seal list and every BMS layer's planes. Built
/// only by [`RankSealer::new`], whose contract the safe [`ProgramSealer::seal`] relies on.
pub(crate) struct RankSealer<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    programs: SealPrograms<'a>,
    /// The seal list: `entries x 16` B, reserved for ordered uploads on `stream`.
    list: Buffer,
    /// BF16 elements between request slots of one layer's staging.
    staging_slot_stride: i64,
    /// Per layer (the family's layer order), its planes: none for a layer without BMS pages.
    layers: Vec<Vec<SealPlane>>,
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
    pub(crate) unsafe fn new(device: Device<'a>, stream: *mut c_void, programs: SealPrograms<'a>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Option<SealLayer>>) -> Result<Self> {
        ensure!(!stream.is_null(), "BMS seals need a stream");
        // `gqa_bms_seal.py`: a non-negative multiple of 8 BF16, at least one slot's 64 `C`-channel rows.
        ensure!(staging_slot_stride % 8 == 0 && staging_slot_stride >= (KV_BMS_SEAL_ROWS * programs.owner.channels()) as i64,
            "BMS staging slot stride {staging_slot_stride} is not a multiple of 8 BF16 spanning one slot's {} rows",
            KV_BMS_SEAL_ROWS);
        let layers = layers.into_iter().map(|layer| layer.map_or(Ok(Vec::new()),
            |layer| programs.owner.layer_planes(layer.staging, layer.rows, &layer.pools))).collect::<Result<Vec<_>>>()?;
        ensure!(layers.iter().flatten().all(|plane| plane.pages > 0 && !plane.staging.is_null()
            && !plane.cache.is_null() && !plane.rows.is_null()), "BMS seal plane without its pool, staging or launch rows");
        ensure!(list.bytes % cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES == 0 && list.bytes > 0, "BMS seal list of {} B", list.bytes);
        // SAFETY: `list` and `stream` belong to `device` and live as long as this sealer (the
        // caller's contract).
        device.run(|| unsafe { device.library.reserve_h2d_ordered(list, stream) })?;
        Ok(Self { device, stream, programs, list, staging_slot_stride, layers })
    }

    /// Entries of each of the list's four arrays.
    fn entries(&self) -> usize { self.list.bytes / cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES }

    /// The list's `index`th array.
    fn array(&self, index: usize) -> *mut c_void {
        self.list.ptr.cast::<u8>().wrapping_add(index * self.entries() * 4).cast()
    }
}

/// The [`BmsPageSealer`] of a family's exported seal programs, over every rank.
pub(crate) struct ProgramSealer<'a> {
    ranks: Vec<RankSealer<'a>>,
    /// The list each rank holds now, so the layers of one prefill launch upload it once.
    uploaded: RefCell<Vec<Option<Vec<u8>>>>,
}

impl<'a> ProgramSealer<'a> {
    pub(crate) fn new(ranks: Vec<RankSealer<'a>>) -> Self {
        let uploaded = RefCell::new(vec![None; ranks.len()]);
        Self { ranks, uploaded }
    }
}

impl BmsPageSealer for ProgramSealer<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(KV_BMS_SEAL_ROWS == 64, "BMS seal programs seal 64-row pages");
        for (index, rank) in self.ranks.iter().enumerate() {
            let (list, staged, launched) = encode(seals, rank.entries())?;
            let layers = match site {
                SealSite::Commit => &rank.layers[..],
                SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } =>
                    std::slice::from_ref(rank.layers.get(layer).context("BMS seal of a layer past the family's BMS layers")?),
            };
            rank.device.run(|| {
                let mut uploaded = self.uploaded.borrow_mut();
                if uploaded[index].as_deref() != Some(&list[..]) {
                    // SAFETY: the list was reserved on this stream at startup; every seal launch
                    // reading it is ordered on the same stream.
                    unsafe { rank.device.library.copy_h2d_reserved(rank.list, &list, rank.stream)? };
                    uploaded[index] = Some(list.clone());
                }
                let programs = &rank.programs;
                for plane in layers.iter().flatten() {
                    // SAFETY: `RankSealer::new`'s contract: the planes are views of this rank's
                    // pool, staging and launch rows at their programs' extents, live for the
                    // sealer's lifetime; the list was uploaded above on `stream`.
                    unsafe {
                        if staged > 0 {
                            programs.staging.launch(&[plane.staging, plane.cache, rank.array(0), rank.array(1)],
                                &[Scalar::I64(rank.staging_slot_stride), Scalar::I64(plane.pages), Scalar::I32(i32::try_from(staged)?)],
                                rank.stream)?;
                        }
                        if launched > 0 {
                            programs.from_rows.launch(&[plane.rows, plane.cache, rank.array(2), rank.array(3)],
                                &[Scalar::I64(plane.pages), Scalar::I32(i32::try_from(launched)?)], rank.stream)?;
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// What the ERNIE, Hy4 and Hy4-flash engines lack to serve BMS latent pages: they stage, write
/// and seal, but SparkInfer exports no BMS attention reader or BF16 latent pre-pass for them yet.
pub(crate) const MLA_ENGINE_GAP: &str =
    "its engine does not run the BMS latent pre-pass and attention readers yet (it would serve pages no reader decodes)";

/// Refuse a BMS launch of `family` ([`MLA_ENGINE_GAP`]) even with every BMS program exported;
/// called after the launch's program gate, so absent or mismatched programs are named first. A
/// non-BMS record passes.
pub(crate) fn require_mla_engine(family: &'static str, record: MlaKvLayout) -> Result<(), BmsEngineNotWired> {
    if !record.is_bms() { return Ok(()); }
    Err(BmsEngineNotWired { family, key: "MLA_KV_CACHE", choice: record.label(), gap: MLA_ENGINE_GAP })
}

/// Bind an MLA family's BMS program (`MlaBmsOpenWrite` or `MlaBmsSeal`) after checking its
/// operands, scalars and page record.
pub(crate) fn bind_mla<'a>(programs: &Programs<'a>, name: &str, pointers: &[&str], layout: MlaKvLayout)
    -> Result<BoundProgram<'a>> {
    let spec = programs.spec(name)?;
    ensure!(spec.scalar_kinds == MLA_SCALARS, "{name}: MLA BMS scalars {:?} are not (staging stride, count)",
        String::from_utf8_lossy(&spec.scalar_kinds));
    layout.require_program_record(name, &spec.geometry)?;
    programs.bound(name, pointers)
}

/// Each written row's staging slot for an MLA writer ([`cuteafd_core::bms_mla_staging_slot`]):
/// `(request slot, rows, prefill call end and first launch row)` per member, every row staged.
pub(crate) fn mla_staging_slots(request_slots: usize,
    members: impl IntoIterator<Item = (usize, std::ops::Range<usize>, Option<(usize, usize)>)>) -> Result<Vec<i32>> {
    let mut slots = Vec::new();
    for (slot, rows, prefill) in members {
        for position in rows.clone() {
            let staged = cuteafd_core::bms_mla_staging_slot(slot, request_slots, position,
                prefill.map(|(end, first_row)| (&rows, end, first_row)));
            slots.push(i32::try_from(staged)?);
        }
    }
    Ok(slots)
}

/// One BMS layer an MLA seal writes: its staging at slot 0 and its bank.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaSealLayer {
    pub staging: *mut c_void,
    pub bank: *mut c_void,
}

/// One rank's MLA seal launches (sparkinfer `MlaBmsSeal`): the seal program over its BMS
/// layers, the seal operands (`source_slots` then `page_ids`, reserved for ordered uploads on
/// `stream`) and how a seal's pool page maps to the 64-row pages of a bank.
pub(crate) struct MlaSealer<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    program: BoundProgram<'a>,
    list: Buffer,
    layers: Vec<MlaSealLayer>,
    /// BF16 elements between staging slots.
    slot_stride: i64,
    request_slots: usize,
    /// Rows of one pool page: `pool_rows / 64` consecutive 64-row pages of a bank.
    pool_rows: usize,
    uploaded: RefCell<Option<Vec<u8>>>,
}

impl<'a> MlaSealer<'a> {
    /// Reserve the list's ordered upload on `stream` (startup, before readiness).
    ///
    /// # Safety
    /// `stream`, `list` and every layer's `staging` and `bank` belong to `device` and stay
    /// allocated, unmoved, for this sealer's lifetime. `list` holds the seal list's
    /// [`cuteafd_core::KV_BMS_MLA_SEAL_ENTRY_BYTES`] per entry; each layer's `staging` spans
    /// `staging`'s slots and its `bank` every 64-row page a seal names (`pool_rows` per pool
    /// page). `program` is bound on `device`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn new(device: Device<'a>, stream: *mut c_void, program: BoundProgram<'a>, list: Buffer,
        layers: Vec<MlaSealLayer>, staging: BmsStaging, request_slots: usize, pool_rows: usize) -> Result<Self> {
        ensure!(pool_rows > 0 && pool_rows % KV_BMS_SEAL_ROWS == 0 && staging.layers == layers.len()
            && request_slots <= staging.slots, "MLA BMS sealer geometry");
        // SAFETY: `list` and `stream` belong to `device` and live as long as this sealer (the
        // caller's contract).
        device.run(|| unsafe { device.library.reserve_h2d_ordered(list, stream) })?;
        Ok(Self { device, stream, program, list, layers, slot_stride: i64::try_from(staging.slot_bytes()? / 2)?,
            request_slots, pool_rows, uploaded: RefCell::new(None) })
    }

}

/// The operands of an MLA seal of `seals`: every source slot, then every 64-row page id of a
/// bank whose pool pages hold `pool_rows` rows ([`cuteafd_core::bms_mla_seal_source`]).
pub(crate) fn mla_seal_operands(seals: &[BmsSeal], request_slots: usize, pool_rows: usize) -> Result<Vec<u8>> {
    let mut sources = Vec::with_capacity(seals.len() * 8);
    let mut pages = Vec::with_capacity(seals.len() * 4);
    for seal in seals {
        let slot = cuteafd_core::bms_mla_seal_source(usize::try_from(seal.slot)?, request_slots, seal.start)
            .context("MLA BMS seal source")?;
        let page = seal.unit as usize * (pool_rows / KV_BMS_SEAL_ROWS) + seal.row as usize / KV_BMS_SEAL_ROWS;
        sources.extend_from_slice(&i32::try_from(slot)?.to_le_bytes());
        pages.extend_from_slice(&i32::try_from(page)?.to_le_bytes());
    }
    sources.extend(pages);
    Ok(sources)
}

impl BmsPageSealer for MlaSealer<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        let operands = mla_seal_operands(seals, self.request_slots, self.pool_rows)?;
        ensure!(operands.len() <= self.list.bytes, "{} MLA BMS seals exceed the {}-entry seal list", seals.len(),
            self.list.bytes / cuteafd_core::KV_BMS_MLA_SEAL_ENTRY_BYTES);
        let layers = match site {
            SealSite::Commit => &self.layers[..],
            SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } =>
                std::slice::from_ref(self.layers.get(layer).context("MLA BMS seal of a layer past the family's BMS layers")?),
        };
        let pages = Buffer { ptr: self.list.ptr.wrapping_byte_add(seals.len() * 4), ..self.list };
        let scalars = [Scalar::I64(self.slot_stride), Scalar::I32(i32::try_from(seals.len())?)];
        self.device.run(|| {
            let mut uploaded = self.uploaded.borrow_mut();
            if uploaded.as_deref() != Some(&operands[..]) {
                // SAFETY: the list was reserved on this stream at startup; every seal launch
                // reading it is ordered on the same stream.
                unsafe { self.device.library.copy_h2d_reserved(self.list, &operands, self.stream)? };
                *uploaded = Some(operands.clone());
            }
            for layer in layers {
                // SAFETY: `MlaSealer::new`'s contract: staging and bank are views of this rank's
                // owners at the seal's extents, alive for the sealer's lifetime; the operands were
                // uploaded above on `stream`.
                unsafe { self.program.launch(&[layer.staging, layer.bank, self.list.ptr, pages.ptr], &scalars, self.stream)? };
            }
            Ok(())
        })
    }
}

/// Queue the open-page segment of one rank's positional mark (RFC C6, N1) on its prefix copy
/// stream: a capture copies the request slot's staging slice (`slot`) into the mark's segment
/// and zero-fills the rows past `len % 64` in every layer, so one prefix always yields the same
/// bytes; a restore copies the segment back into the slot.
///
/// # Safety
/// `slot` and `segment` are views of live allocations of rank `rank`, each
/// [`BmsMarkSegment::bytes`] long, kept until a later [`PrefixCopies::drain`].
pub(crate) unsafe fn copy_open_page(copies: &PrefixCopies<'_>, library: &cuteafd_ffi::NativeLibrary, rank: usize,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// ERNIE, Hy4 and Hy4-flash refuse BMS pages whatever the manifest exports, naming the gap;
    /// every other record passes.
    #[test]
    fn mla_engines_refuse_bms_pages_until_they_serve_them() {
        use cuteafd_core::PhysicalKvLayout;
        for &record in MlaKvLayout::ALL { assert_eq!(require_mla_engine("Hy4", record), Ok(())); }
        for (family, record) in [("ernie55_flash", MlaKvLayout::I4m), ("Hy4", MlaKvLayout::I4mRopeI8), ("Hy4-flash", MlaKvLayout::I4m)] {
            let error = require_mla_engine(family, record).unwrap_err().to_string();
            assert_eq!(error, format!("{family} MLA_KV_CACHE={}: this build exports the BMS programs, but {MLA_ENGINE_GAP}; \
                pick another MLA_KV_CACHE value", record.label()));
        }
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
        let (list, staged, launched) = encode(&seals, 4).unwrap();
        let words: Vec<i32> = list.chunks(4).map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect();
        // source_slots | page_ids (staging) | token_starts | page_ids (launch rows), 4 entries each.
        assert_eq!(words, [3, 5, 0, 0, 7, 9, 0, 0, 128, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!((staged, launched, list.len()), (2, 1, 4 * cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES));
        assert!(encode(&seals, 2).is_err(), "more seals than entries");
        assert!(encode(&[BmsSeal { slot: 0, unit: 1, row: 64, start: FROM_STAGING }], 4).is_err(), "seals take 64-row pages");
    }

    /// The MLA programs' operands are sparkinfer's `MlaBmsOpenWrite` and `MlaBmsSeal`, and a
    /// writer stages every row: the request slot or a launch scratch slot.
    #[test]
    fn mla_programs_take_the_exported_operands_and_stage_every_row() {
        assert_eq!(MLA_OPEN_WRITE_POINTERS, ["latent", "rope", "cache", "staging", "physical_slots", "staging_slots"]);
        assert_eq!(MLA_SEAL_POINTERS, ["staging", "cache", "source_slots", "page_ids"]);
        assert_eq!(MLA_SCALARS, b"li");
        // A 200-row call in one unit: pages 0..2 in scratch slots 16..19, page 3 in slot 2; a
        // decode window of 4 rows and a resumed page stay in their request slot.
        let slots = mla_staging_slots(16, [(2, 0..200, Some((200, 0))), (5, 60..64, None), (7, 100..128, Some((300, 204)))]).unwrap();
        let expected: Vec<i32> = (0..200).map(|p| if p >= 192 { 2 } else { 16 + p / 64 }).chain([5; 4]).chain([7; 28]).collect();
        assert_eq!(slots, expected);
        // Seals on 256-row pool pages: page ids in 64-row pages, scratch sources by launch row.
        let seals = [BmsSeal { slot: 2, unit: 9, row: 128, start: FROM_STAGING }, BmsSeal { slot: 2, unit: 3, row: 64, start: 128 }];
        let words: Vec<i32> = mla_seal_operands(&seals, 16, 256).unwrap().chunks(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect();
        assert_eq!(words, [2, 18, 38, 13]);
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
            serde_json::from_str(include_str!("../../tests/fixtures/gqa_bms_seal_programs_dd15198a.json")).unwrap();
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
}
