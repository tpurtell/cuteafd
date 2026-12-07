//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the two seal programs a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs. Kernel names and
//! operands follow sparkinfer master `9fc58495` (`b12x/attention/_shared/kv_int_quant.py`,
//! `b12x/integration/cuteafd/mla_bms.py`):
//! - its record writers and attention readers take the K1 programs' operands; a writer then
//!   [`WRITER_POINTERS`] (`pack_gqa_bms_open_kv`'s `staging`, `staging_slots`, plus the launch's
//!   BMS rows it leaves for prefill seals);
//! - `{prefix}_bms_seal{suffix}` ([`SEAL_POINTERS`]): `seal_gqa_bms_pages` over one plane of one
//!   layer, from open-page staging, with `mla_bms_seal`'s AOT operands;
//! - `{prefix}_bms_seal_rows{suffix}` ([`SEAL_ROWS_POINTERS`]): `seal_gqa_bms_pages_from_kv`,
//!   the prefill pages a unit holds whole, from the launch's own BF16 rows.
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

/// The staging seal's operands (`mla_bms_seal`'s): this layer's open-page staging at the
/// plane's first channel of slot 0 (`[slots, 64, C]`, BF16), the plane's page pool, and the
/// `i32` request slots and pool pages of the pages to seal. Scalars: `staging_slot_stride` (BF16
/// elements between request slots, `i64`) and `count` (`i32`).
pub(crate) const SEAL_POINTERS: &[&str] = &["staging", "cache", "source_slots", "page_ids"];

/// Stem of the launch-row seal program (`{prefix}_bms_seal_rows{suffix}`).
pub(crate) const SEAL_ROWS_STEM: &str = "bms_seal_rows";

/// The launch-row seal's operands (`seal_gqa_bms_pages_from_kv`'s): the launch's BF16 keys and
/// values (`[rows, kv_heads, dim]` blocks of [`cuteafd_core::BmsLaunchRows`]; a plane without
/// means passes the other block), the plane's page pool, each page's first launch row and its
/// pool page (`i32`). Scalar: `count` (`i32`).
pub(crate) const SEAL_ROWS_POINTERS: &[&str] = &["k", "v", "cache", "token_starts", "page_ids"];

/// Operands a BMS record writer takes after its K1 program's: this layer's open-page staging,
/// each row's staging slot (`-1`: not staged; [`cuteafd_core::prefill_stages`]) and the launch's
/// BF16 BMS rows it leaves for launch-row seals.
pub(crate) const WRITER_POINTERS: &[&str] = &["staging", "staging_slots", "bms_rows"];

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
pub(crate) fn seal_rows_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{SEAL_ROWS_STEM}{suffix}") }

/// Both seal programs of a family prefix and BMS program suffix.
pub(crate) fn seal_names(prefix: &str, suffix: &str) -> [String; 2] { [seal_name(prefix, suffix), seal_rows_name(prefix, suffix)] }

/// A BMS writer's operands: its K1 program's, then [`WRITER_POINTERS`].
pub(crate) fn writer_pointers(base: &[&'static str]) -> Vec<&'static str> {
    base.iter().chain(WRITER_POINTERS).copied().collect()
}

/// The geometry both seal exports of one plane bake, checked against the family's storage
/// before binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SealGeometry {
    /// The launch value (`i4m`, `i8:i4m`, ...).
    pub kv_cache: &'static str,
    /// The sealed plane's pages: rows, token record and header bytes.
    pub page: BmsPageLayout,
    /// Bytes between consecutive staged rows: every BMS channel of the layer, `x 2`.
    pub row_bytes: usize,
}

impl SealGeometry {
    /// Whether an export's `geometry` describes exactly these pages and staging rows.
    pub(crate) fn matches(&self, geometry: &serde_json::Value) -> bool {
        geometry["kv_cache"] == self.kv_cache
            && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == self.page.rows
            && geometry["record_bytes"] == self.page.record
            && geometry["header_bytes"] == self.page.header
            && geometry["page_stride_bytes"] == self.page.stride()
            && geometry["staging_row_bytes"] == self.row_bytes
    }
}

/// One plane geometry's two bound seal programs.
pub(crate) struct SealPrograms<'a> {
    pub staging: BoundProgram<'a>,
    pub rows: BoundProgram<'a>,
}

/// Bind both seal programs of `prefix` and `suffix` after checking their geometry.
pub(crate) fn bind_seals<'a>(programs: &Programs<'a>, prefix: &str, suffix: &str, geometry: SealGeometry)
    -> Result<SealPrograms<'a>> {
    let [staging, rows] = seal_names(prefix, suffix);
    for name in [&staging, &rows] {
        ensure!(geometry.matches(&programs.spec(name)?.geometry), "{name}: BMS seal geometry differs from {geometry:?}");
    }
    Ok(SealPrograms { staging: programs.bound(&staging, SEAL_POINTERS)?, rows: programs.bound(&rows, SEAL_ROWS_POINTERS)? })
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
    /// The launch rows' keys and values blocks.
    pub k: *mut c_void,
    pub v: *mut c_void,
}

/// One rank's seal launches: its programs, its seal list and every BMS layer's planes. Built
/// only by [`RankSealer::new`], whose contract the safe [`ProgramSealer::seal`] relies on.
pub(crate) struct RankSealer<'a> {
    pub device: Device<'a>,
    pub stream: *mut c_void,
    pub programs: Vec<SealPrograms<'a>>,
    /// The seal list: `entries x 16` B, reserved for ordered uploads on `stream`.
    pub list: Buffer,
    /// BF16 elements between request slots of one layer's staging.
    pub staging_slot_stride: i64,
    /// Per BMS layer (the family's BMS layer order), its planes.
    layers: Vec<Vec<SealPlane>>,
}

impl<'a> RankSealer<'a> {
    /// Reserve the list's ordered upload on `stream` (startup, before readiness).
    pub(crate) fn new(device: Device<'a>, stream: *mut c_void, programs: Vec<SealPrograms<'a>>, list: Buffer,
        staging_slot_stride: i64, layers: Vec<Vec<SealPlane>>) -> Result<Self> {
        ensure!(layers.iter().flatten().all(|plane| plane.program < programs.len()), "BMS seal plane without its programs");
        ensure!(list.bytes % cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES == 0 && list.bytes > 0, "BMS seal list of {} B", list.bytes);
        // SAFETY: `list` and `stream` belong to `device` and live as long as this sealer.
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
                    // SAFETY: the planes are views of this rank's admitted pool, staging and launch
                    // rows, live for the sealer's lifetime; the list was uploaded above on `stream`.
                    unsafe {
                        if staged > 0 {
                            programs.staging.launch(&[plane.staging, plane.cache, rank.array(0), rank.array(1)],
                                &[Scalar::I64(rank.staging_slot_stride), Scalar::I32(i32::try_from(staged)?)], rank.stream)?;
                        }
                        if launched > 0 {
                            programs.rows.launch(&[plane.k, plane.v, plane.cache, rank.array(2), rank.array(3)],
                                &[Scalar::I32(i32::try_from(launched)?)], rank.stream)?;
                        }
                    }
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
    }

    #[test]
    fn writers_append_staging_operands_and_seal_lists_split_by_source() {
        assert_eq!(writer_pointers(&["k", "v", "slots"]), ["k", "v", "slots", "staging", "staging_slots", "bms_rows"]);
        assert_eq!(seal_names("minimax", "_kv_i8_i4m"), ["minimax_bms_seal_kv_i8_i4m", "minimax_bms_seal_rows_kv_i8_i4m"]);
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

    #[test]
    fn seal_exports_bind_only_their_exact_pages_and_staging() {
        let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, 8, 128, 128, KV_BMS_SEAL_ROWS);
        let geometry = SealGeometry { kv_cache: "i4m", page, row_bytes: 4096 };
        let mut exported = serde_json::json!({ "kv_cache": "i4m", "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": 64, "record_bytes": 1104, "header_bytes": 1056, "page_stride_bytes": 74_880,
            "staging_row_bytes": 4096 });
        assert!(geometry.matches(&exported));
        for (key, value) in [("kv_cache", serde_json::json!("i4")), ("page_stride_bytes", serde_json::json!(70_656)),
            ("staging_row_bytes", serde_json::json!(2048)), ("kv_bms_page_version", serde_json::json!(2))] {
            let saved = exported[key].clone();
            exported[key] = value;
            assert!(!geometry.matches(&exported), "{key}");
            exported[key] = saved;
        }
    }
}
