//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the one seal program a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs:
//! - its record writers and attention readers, the K1 programs' operands, a writer followed by
//!   [`WRITER_POINTERS`] (sparkinfer `pack_gqa_bms_open_kv`);
//! - `{prefix}_bms_seal{suffix}` ([`SEAL_STEM`], [`SEAL_POINTERS`]), one plane of one layer per
//!   launch over a seal list (sparkinfer `seal_gqa_bms_pages` from staging and
//!   `seal_gqa_bms_pages_from_kv` from the launch's rows, by [`BmsSeal::start`]).
//!
//! A family serves a BMS layout only when its manifest exports every one of them
//! ([`require_exported`]); otherwise the launch fails closed before any allocation.
use super::bms_seal::{BmsPageSealer, BmsSeal, SealSite};
use crate::shared::memory::device::Device;
use crate::shared::prefix::PrefixCopies;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, BmsPageLayout, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ENTRY_BYTES};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::cell::RefCell;
use std::ffi::c_void;

/// Stem of the seal program (`{prefix}_bms_seal{suffix}`).
pub(crate) const SEAL_STEM: &str = "bms_seal";

/// The seal program's operands: the launch's BF16 BMS rows at this plane's first channel
/// (read by seals with a launch row), this layer's open-page staging at the plane's first
/// channel of slot 0, the plane's page pool, and the `i32 [n][4]` seal list. Its one scalar is
/// `n`; strides and geometry are the export's ([`SealGeometry`]).
pub(crate) const SEAL_POINTERS: &[&str] = &["rows", "staging", "kv_cache", "seals"];

/// Operands a BMS record writer takes after its K1 program's: this layer's open-page staging,
/// each row's staging slot (`-1`: not staged; [`cuteafd_core::prefill_stages`]) and the
/// launch's BF16 BMS rows it leaves for prefill seals.
pub(crate) const WRITER_POINTERS: &[&str] = &["bms_staging", "bms_staging_slots", "bms_rows"];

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

/// The seal program of a family prefix and BMS program suffix.
pub(crate) fn seal_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{SEAL_STEM}{suffix}") }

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
    use cuteafd_core::{GqaBmsKvLayout, KV_BMS_SEAL_ROWS};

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
