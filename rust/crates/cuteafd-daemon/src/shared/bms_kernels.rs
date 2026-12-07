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
use super::bms_seal::{BmsPageSealer, BmsSeal, SealSite, FROM_STAGING};
use crate::shared::memory::device::Device;
use crate::shared::prefix::PrefixCopies;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, BmsPageLayout, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::cell::RefCell;
use std::ffi::c_void;

/// Stem of the staging seal program (`{prefix}_bms_seal{suffix}`).
pub(crate) const SEAL_STEM: &str = "bms_seal";

/// The staging seal's operands (`compile_gqa_bms_seal_aot`'s): this layer's open-page staging
/// at the plane's first channel of slot 0 (`[slots, 64, C]`, BF16), the plane's page pool, and
/// the `i32` request slots and pool pages of the pages to seal. Scalars: `staging_slot_stride`
/// (BF16 elements between request slots, `i64`), `num_pages` (the pool's pages, `i64`) and
/// `count` (`i32`).
pub(crate) const SEAL_POINTERS: &[&str] = &["staging", "kv_cache", "source_slots", "page_ids"];

/// Stem of the launch-row seal program (`{prefix}_bms_seal_from{suffix}`).
pub(crate) const SEAL_FROM_STEM: &str = "bms_seal_from";

/// The launch-row seal's operands: the packed launch rows at the plane's first channel
/// (`[rows, C]` BF16), the plane's page pool, each page's first launch row and its pool page
/// (`i32`). Scalars: `num_pages` (`i64`) and `count` (`i32`).
pub(crate) const SEAL_FROM_POINTERS: &[&str] = &["launch_rows", "kv_cache", "token_starts", "page_ids"];

/// Operands a BMS record writer takes after its K1 program's: this layer's open-page staging,
/// each row's staging slot (`-1`: not staged; [`cuteafd_core::prefill_stages`]) and the packed
/// launch rows it leaves for launch-row seals.
pub(crate) const WRITER_POINTERS: &[&str] = &["staging", "staging_slots", "launch_rows"];

/// The scalars a BMS record writer takes after its K1 program's: `staging_slot_stride`
/// ([`staging_slot_stride`]) and `launch_rows_stride`, `channels` BF16 elements between
/// launch rows in prefill and 0 in decode and verify (no launch rows written).
pub(crate) fn writer_scalars(staging: cuteafd_core::BmsStaging, prefill: bool) -> Result<[Scalar; 2]> {
    Ok([Scalar::I64(staging_slot_stride(staging)?), Scalar::I64(launch_rows_stride(staging, prefill)?)])
}

/// The writer's `launch_rows_stride`: one staged row's channels in prefill, 0 otherwise.
pub(crate) fn launch_rows_stride(staging: cuteafd_core::BmsStaging, prefill: bool) -> Result<i64> {
    let stride = if prefill { i64::try_from(staging.channels)? } else { 0 };
    ensure!(stride % 8 == 0, "BMS launch rows stride {stride} is not a multiple of 8 BF16");
    Ok(stride)
}

/// The `staging_slot_stride` scalar a BMS record writer takes after its K1 program's, and the
/// staging seal takes: BF16 elements between request slots of one layer's staging (a multiple
/// of 8).
pub(crate) fn staging_slot_stride(staging: cuteafd_core::BmsStaging) -> Result<i64> {
    let elements = staging.slot_bytes()? / 2;
    ensure!(elements % 8 == 0, "BMS staging slot stride {elements} is not a multiple of 8 BF16");
    Ok(i64::try_from(elements)?)
}

/// A BMS layout this build cannot serve: the family's manifest lacks its kernels.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{family} {key}={choice} needs BMS kernels this build does not export (absent from PROGRAMS.json: {missing}); \
    pick another {key} value or a build whose kernels include the {choice} programs")]
pub(crate) struct BmsKernelsNotExported {
    pub family: &'static str,
    /// The launch key naming the BMS value (`GQA_KV_CACHE`, `MLA_KV_CACHE`).
    pub key: &'static str,
    pub choice: &'static str,
    pub missing: String,
}

/// Fail closed unless the manifest exports every program in `names` (`key`=`choice` names the launch value).
pub(crate) fn require_exported(family: &'static str, key: &'static str, choice: &'static str, names: &[String],
    exported: impl Fn(&str) -> bool) -> Result<(), BmsKernelsNotExported> {
    let missing: Vec<&str> = names.iter().map(String::as_str).filter(|name| !exported(name)).collect();
    if missing.is_empty() { return Ok(()); }
    Err(BmsKernelsNotExported { family, key, choice, missing: missing.join(", ") })
}

/// The staging seal program of a family prefix and BMS program suffix.
pub(crate) fn seal_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{SEAL_STEM}{suffix}") }

/// The launch-row seal program of a family prefix and BMS program suffix.
pub(crate) fn seal_from_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{SEAL_FROM_STEM}{suffix}") }

/// Both seal programs of a family prefix and BMS program suffix.
pub(crate) fn seal_names(prefix: &str, suffix: &str) -> [String; 2] {
    [seal_name(prefix, suffix), seal_from_name(prefix, suffix)]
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

/// The `mode` of the staging seal export.
pub(crate) const SEAL_MODE: &str = "staging";
/// The `mode` of the launch-row seal export.
pub(crate) const SEAL_FROM_MODE: &str = "launch_rows";

impl SealGeometry {
    /// Whether an export's `geometry` describes exactly these pages and staging rows, for the
    /// seal of `mode` ([`SEAL_MODE`], [`SEAL_FROM_MODE`]).
    pub(crate) fn matches(&self, geometry: &serde_json::Value, mode: &str) -> bool {
        geometry["mode"] == mode
            && geometry["kv_format"] == self.kv_format
            && geometry["kv_heads"] == self.kv_heads && geometry["k_dim"] == self.k_dim
            && geometry["v_dim"] == self.v_dim
            && geometry["bms_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == self.page.rows
            && geometry["record_bytes"] == self.page.record
            && geometry["header_bytes"] == self.page.header
            && geometry["page_stride_bytes"] == self.page.stride()
            && geometry["staging_channels"] == self.channels
    }
}

/// One plane geometry's two bound seal programs.
pub(crate) struct SealPrograms<'a> {
    pub staging: BoundProgram<'a>,
    pub from_rows: BoundProgram<'a>,
}

/// Bind both seal programs of `prefix` and `suffix` on `device` (its modules load in that
/// device's context) after checking their geometry.
pub(crate) fn bind_seals<'a>(device: Device<'a>, programs: &Programs<'a>, prefix: &str, suffix: &str,
    geometry: SealGeometry) -> Result<SealPrograms<'a>> {
    let [staging, from_rows] = seal_names(prefix, suffix);
    for (name, mode) in [(&staging, SEAL_MODE), (&from_rows, SEAL_FROM_MODE)] {
        ensure!(geometry.matches(&programs.spec(name)?.geometry, mode), "{name}: BMS seal geometry differs from {geometry:?}");
    }
    device.run(|| Ok(SealPrograms { staging: programs.bound(&staging, SEAL_POINTERS)?,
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

/// One plane of one BMS layer the seal programs write.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SealPlane {
    /// Index of its [`SealPrograms`] in [`RankSealer::programs`] (a K and a V plane of other
    /// dims are two exports).
    pub program: usize,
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
    programs: Vec<SealPrograms<'a>>,
    /// The seal list: `entries x 16` B, reserved for ordered uploads on `stream`.
    list: Buffer,
    /// BF16 elements between request slots of one layer's staging.
    staging_slot_stride: i64,
    /// Per BMS layer (the family's BMS layer order), its planes.
    layers: Vec<Vec<SealPlane>>,
}

impl<'a> RankSealer<'a> {
    /// Reserve the list's ordered upload on `stream` (startup, before readiness).
    ///
    /// # Safety
    /// `stream`, `list` and every plane's `staging`, `cache` and `rows` belong to `device` and
    /// stay allocated, unmoved, for this sealer's lifetime (and that of any [`ProgramSealer`]
    /// holding it). Each plane's views span the extents its programs' geometry
    /// ([`SealGeometry`], checked by [`bind_seals`]) addresses: every request slot's staging at
    /// `staging_slot_stride`, the widest launch's rows, and the plane's `pages` pool pages.
    /// `programs` are bound on `device` ([`bind_seals`]).
    pub(crate) unsafe fn new(device: Device<'a>, stream: *mut c_void, programs: Vec<SealPrograms<'a>>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Vec<SealPlane>>) -> Result<Self> {
        ensure!(!stream.is_null(), "BMS seals need a stream");
        ensure!(staging_slot_stride >= 0 && staging_slot_stride % 8 == 0,
            "BMS staging slot stride {staging_slot_stride} is not a non-negative multiple of 8 BF16");
        ensure!(layers.iter().flatten().all(|plane| plane.program < programs.len()), "BMS seal plane without its programs");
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
                for plane in layers.iter().flatten() {
                    let programs = &rank.programs[plane.program];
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
    use cuteafd_core::GqaBmsKvLayout;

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
            "bms_version": KV_BMS_PAGE_VERSION, "page_rows": 64, "block_rows": 16, "record_bytes": 1104,
            "header_bytes": 1056, "page_stride_bytes": 74_880, "staging_channels": 2048, "mode": "staging" });
        assert!(geometry.matches(&exported, SEAL_MODE));
        assert!(!geometry.matches(&exported, SEAL_FROM_MODE), "the launch-row seal is its own export");
        // A 16 x 64 record has the same staging channels: the dims tell them apart.
        for (key, value) in [("kv_format", serde_json::json!("i4")), ("page_stride_bytes", serde_json::json!(70_656)),
            ("staging_channels", serde_json::json!(1024)), ("bms_version", serde_json::json!(2)),
            ("kv_heads", serde_json::json!(16)), ("k_dim", serde_json::json!(64)), ("v_dim", serde_json::json!(0)),
            ("mode", serde_json::json!("from_kv"))] {
            let saved = exported[key].clone();
            exported[key] = value;
            assert!(!geometry.matches(&exported, SEAL_MODE), "{key}");
            exported[key] = saved;
        }
    }
}
