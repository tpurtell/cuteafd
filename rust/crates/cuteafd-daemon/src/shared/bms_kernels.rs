//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the one seal program a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs:
//! - its record writers and attention readers, the K1 programs' operands, a writer followed by
//!   [`WRITER_POINTERS`] (sparkinfer `pack_gqa_bms_open_kv`);
//! - `{prefix}_bms_seal{suffix}` ([`seal_name`], [`SEAL_POINTERS`]), one plane of one layer per
//!   launch over a seal list (sparkinfer `seal_gqa_bms_pages` from staging and
//!   `seal_gqa_bms_pages_from_kv` from the launch's rows, by [`BmsSeal::start`]).
//!
//! A family serves a BMS layout only when its manifest exports every one of them
//! ([`require_exported`]); otherwise the launch fails closed before any allocation.
//!
//! The names, operands and refusal live in `cuteafd_core` beside the page rules, so a family's
//! planner refuses the same launch its runtime would.
use super::bms_seal::{BmsPageSealer, BmsSeal, SealSite};
#[cfg(test)]
use super::bms_seal::FROM_STAGING;
use crate::shared::memory::device::Device;
use crate::shared::prefix::PrefixCopies;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsEngineNotWired, BmsMarkSegment, BmsPageLayout, BmsStaging, MlaKvLayout, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ENTRY_BYTES,
    KV_BMS_SEAL_ROWS};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::cell::RefCell;
use std::ffi::c_void;

pub(crate) use cuteafd_core::{bms_seal_name as seal_name, require_bms_exported as require_exported,
    KV_BMS_SEAL_POINTERS as SEAL_POINTERS, KV_BMS_WRITER_POINTERS as WRITER_POINTERS};
pub(crate) use cuteafd_core::{KV_BMS_MLA_OPEN_WRITE_POINTERS as MLA_OPEN_WRITE_POINTERS,
    KV_BMS_MLA_SEAL_POINTERS as MLA_SEAL_POINTERS, KV_BMS_MLA_SCALARS as MLA_SCALARS};

/// A BMS writer's operands: its K1 program's, then [`WRITER_POINTERS`].
pub(crate) fn writer_pointers(base: &[&'static str]) -> Vec<&'static str> {
    base.iter().chain(WRITER_POINTERS).copied().collect()
}

/// The geometry a seal export bakes, checked against the family's storage before binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SealGeometry {
    /// The launch value (`i4m`, `i8:i4m`, ...).
    pub kv_cache: &'static str,
    /// The sealed plane's pages: rows, token record and header bytes.
    pub page: BmsPageLayout,
    /// Bytes between consecutive staged (and launch) rows: `channels x 2`.
    pub row_bytes: usize,
    /// Bytes between consecutive request slots of one layer's staging.
    pub slot_bytes: usize,
}

impl SealGeometry {
    /// Whether an export's `geometry` describes exactly these pages and staging.
    pub(crate) fn matches(&self, geometry: &serde_json::Value) -> bool {
        geometry["kv_cache"] == self.kv_cache
            && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == self.page.rows
            && geometry["record_bytes"] == self.page.record
            && geometry["header_bytes"] == self.page.header
            && geometry["page_stride_bytes"] == self.page.stride()
            && geometry["staging_row_bytes"] == self.row_bytes
            && geometry["staging_slot_bytes"] == self.slot_bytes
    }
}

/// Bind the seal program `name` after checking its geometry.
pub(crate) fn bind_seal<'a>(programs: &Programs<'a>, name: &str, geometry: SealGeometry) -> Result<BoundProgram<'a>> {
    ensure!(geometry.matches(&programs.spec(name)?.geometry), "{name}: BMS seal geometry differs from {geometry:?}");
    programs.bound(name, SEAL_POINTERS)
}

/// The seal list a launch reads: one `[slot, page, row, start]` `i32` entry per seal.
pub(crate) fn encode(seals: &[BmsSeal]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(seals.len() * KV_BMS_SEAL_ENTRY_BYTES);
    for seal in seals {
        for value in [seal.slot, i32::try_from(seal.unit)?, i32::try_from(seal.row)?, seal.start] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// One plane of one BMS layer the seal program writes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SealPlane {
    /// Index of the program sealing it in [`RankSealer::programs`] (a K and a V plane of other
    /// dims are two exports).
    pub program: usize,
    pub rows: *mut c_void,
    pub staging: *mut c_void,
    pub pool: *mut c_void,
}

/// One rank's seal launches: its programs, its seal list and every BMS layer's planes. Built
/// only by [`RankSealer::new`], whose contract the safe [`ProgramSealer::seal`] relies on.
pub(crate) struct RankSealer<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    programs: Vec<BoundProgram<'a>>,
    /// The seal list: `entries x 16` B, reserved for ordered uploads on `stream`.
    list: Buffer,
    /// Per BMS layer (the family's BMS layer order), its planes.
    layers: Vec<Vec<SealPlane>>,
}

impl<'a> RankSealer<'a> {
    /// Reserve the list's ordered upload on `stream` (startup, before readiness).
    ///
    /// # Safety
    /// `stream`, `list` and every plane's `rows`, `staging` and `pool` belong to `device` and
    /// stay allocated, unmoved, for this sealer's lifetime (and that of any [`ProgramSealer`]
    /// holding it). Each plane's views span the extents its program's geometry
    /// ([`SealGeometry`], checked by [`bind_seal`]) addresses: the launch's rows, every request
    /// slot's staging, and every page of the plane's pool. `programs` are bound on `device`.
    pub(crate) unsafe fn new(device: Device<'a>, stream: *mut c_void, programs: Vec<BoundProgram<'a>>, list: Buffer,
        layers: Vec<Vec<SealPlane>>) -> Result<Self> {
        ensure!(layers.iter().flatten().all(|plane| plane.program < programs.len()), "BMS seal plane without its program");
        // SAFETY: `list` and `stream` belong to `device` and live as long as this sealer (the
        // caller's contract).
        device.run(|| unsafe { device.library.reserve_h2d_ordered(list, stream) })?;
        Ok(Self { device, stream, programs, list, layers })
    }
}

/// The [`BmsPageSealer`] of a family's exported seal program, over every rank.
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
        let list = encode(seals)?;
        let count = Scalar::I32(i32::try_from(seals.len())?);
        for (index, rank) in self.ranks.iter().enumerate() {
            ensure!(list.len() <= rank.list.bytes, "{} BMS seals exceed the {}-entry seal list", seals.len(),
                rank.list.bytes / KV_BMS_SEAL_ENTRY_BYTES);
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
                    let pointers = [plane.rows, plane.staging, plane.pool, rank.list.ptr];
                    // SAFETY: `RankSealer::new`'s contract: the planes are views of this rank's
                    // pool, staging and launch rows at their programs' extents, live for the
                    // sealer's lifetime; the list was uploaded above on `stream`.
                    unsafe { rank.programs[plane.program].launch(&pointers, &[count], rank.stream)? };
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
    fn writers_append_staging_operands_and_the_seal_list_is_i32_quads() {
        assert_eq!(writer_pointers(&["k", "v", "slots"]), ["k", "v", "slots", "bms_staging", "bms_staging_slots", "bms_rows"]);
        assert_eq!(seal_name("minimax", "_kv_i8_i4m"), "minimax_bms_seal_kv_i8_i4m");
        let list = encode(&[BmsSeal { slot: 3, unit: 7, row: 64, start: -1 }, BmsSeal { slot: 0, unit: 1, row: 0, start: 128 }]).unwrap();
        let words: Vec<i32> = list.chunks(4).map(|word| i32::from_le_bytes(word.try_into().unwrap())).collect();
        assert_eq!(words, [3, 7, 64, -1, 0, 1, 0, 128]);
        assert_eq!(list.len(), 2 * KV_BMS_SEAL_ENTRY_BYTES);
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
        let geometry = SealGeometry { kv_cache: "i4m", page, row_bytes: 4096, slot_bytes: 16 * 64 * 4096 };
        let mut exported = serde_json::json!({ "kv_cache": "i4m", "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": 64, "record_bytes": 1104, "header_bytes": 1056, "page_stride_bytes": 74_880,
            "staging_row_bytes": 4096, "staging_slot_bytes": 16 * 64 * 4096 });
        assert!(geometry.matches(&exported));
        for (key, value) in [("kv_cache", serde_json::json!("i4")), ("page_stride_bytes", serde_json::json!(70_656)),
            ("staging_slot_bytes", serde_json::json!(4096)), ("kv_bms_page_version", serde_json::json!(2))] {
            let saved = exported[key].clone();
            exported[key] = value;
            assert!(!geometry.matches(&exported), "{key}");
            exported[key] = saved;
        }
    }
}
