//! The program side of a family's BMS pages (RFC #402 C4, C6, C7): which exported programs a
//! BMS launch needs, the refusal while a build does not export them, the two seal programs a
//! [`BmsPageSealer`] launches, and the open-page segment a positional mark copies.
//!
//! Every family names its BMS programs with its own prefix and the layout's suffix
//! (`_kv_i4m`, `_kv_i8_i4m`, `_kv_i4mr`, `_kv_i8_i4mr`), like its K1 programs. Names, operands
//! and geometry follow the shared GQA sealers of sparkinfer `8f3cfc55`
//! (`b12x/integration/cuteafd/gqa_bms_seal.py`, the Qwen4 `attn_post` BMS writer) and the seal
//! contract locked for every GQA family (option a):
//! - its record writers and attention readers take the K1 programs' operands; a writer then
//!   [`WRITER_POINTERS`] (`staging`, `staging_slots`, and the packed launch rows it leaves for
//!   prefill seals) and, after its K1 scalars, `staging_slot_stride` (`i64`,
//!   [`staging_slot_stride`]);
//! - `{prefix}_bms_seal{suffix}` ([`SEAL_POINTERS`], `compile_gqa_bms_seal_aot`): one plane of
//!   one layer from open-page staging, for decode and verify commits and the partial leading
//!   or trailing page of a prefill call (`staging_slots[row] >= 0`);
//! - `{prefix}_bms_seal_from_kv{suffix}` ([`SEAL_FROM_KV_POINTERS`]): the complete interior
//!   pages of a prefill unit (`staging_slots[row] == -1`), from the packed launch rows
//!   ([`cuteafd_core::BmsLaunchRows`], `[rows, C]` BF16, one scratch reused by every layer).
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
/// (BF16 elements between request slots, `i64`) and `count` (`i32`).
pub(crate) const SEAL_POINTERS: &[&str] = &["staging", "kv_cache", "source_slots", "page_ids"];

/// Stem of the launch-row seal program (`{prefix}_bms_seal_from_kv{suffix}`).
pub(crate) const SEAL_FROM_KV_STEM: &str = "bms_seal_from_kv";

/// The launch-row seal's operands: the packed launch rows at the plane's first channel
/// (`[rows, C]` BF16), the plane's page pool, each page's first launch row and its pool page
/// (`i32`). Scalar: `count` (`i32`).
pub(crate) const SEAL_FROM_KV_POINTERS: &[&str] = &["bms_rows", "kv_cache", "token_starts", "page_ids"];

/// Operands a BMS record writer takes after its K1 program's: this layer's open-page staging,
/// each row's staging slot (`-1`: not staged; [`cuteafd_core::prefill_stages`]) and the packed
/// launch rows it leaves for launch-row seals.
pub(crate) const WRITER_POINTERS: &[&str] = &["staging", "staging_slots", "bms_rows"];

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
pub(crate) fn seal_from_kv_name(prefix: &str, suffix: &str) -> String { format!("{prefix}_{SEAL_FROM_KV_STEM}{suffix}") }

/// Both seal programs of a family prefix and BMS program suffix.
pub(crate) fn seal_names(prefix: &str, suffix: &str) -> [String; 2] {
    [seal_name(prefix, suffix), seal_from_kv_name(prefix, suffix)]
}

/// A BMS writer's operands: its K1 program's, then [`WRITER_POINTERS`].
pub(crate) fn writer_pointers(base: &[&'static str]) -> Vec<&'static str> {
    base.iter().chain(WRITER_POINTERS).copied().collect()
}

/// The geometry both seal exports of one plane bake (`gqa_bms_seal.py` `_bms_geometry_dict`),
/// checked against the family's storage before binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SealGeometry {
    /// The launch value (`i4m`, `i8:i4m`, ...).
    pub kv_format: &'static str,
    /// The sealed plane's pages: rows, token record and header bytes.
    pub page: BmsPageLayout,
    /// BF16 channels of one staged (and launch) row: every BMS channel of the layer.
    pub channels: usize,
}

impl SealGeometry {
    /// Whether an export's `geometry` describes exactly these pages and staging rows.
    pub(crate) fn matches(&self, geometry: &serde_json::Value) -> bool {
        geometry["kv_format"] == self.kv_format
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
    pub from_kv: BoundProgram<'a>,
}

/// Bind both seal programs of `prefix` and `suffix` after checking their geometry.
pub(crate) fn bind_seals<'a>(programs: &Programs<'a>, prefix: &str, suffix: &str, geometry: SealGeometry)
    -> Result<SealPrograms<'a>> {
    let [staging, from_kv] = seal_names(prefix, suffix);
    for name in [&staging, &from_kv] {
        ensure!(geometry.matches(&programs.spec(name)?.geometry), "{name}: BMS seal geometry differs from {geometry:?}");
    }
    Ok(SealPrograms { staging: programs.bound(&staging, SEAL_POINTERS)?,
        from_kv: programs.bound(&from_kv, SEAL_FROM_KV_POINTERS)? })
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
    /// The packed launch rows at the plane's first channel.
    pub rows: *mut c_void,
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
                            programs.from_kv.launch(&[plane.rows, plane.cache, rank.array(2), rank.array(3)],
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
        assert_eq!(seal_names("minimax", "_kv_i8_i4m"), ["minimax_bms_seal_kv_i8_i4m", "minimax_bms_seal_from_kv_kv_i8_i4m"]);
        let staging = cuteafd_core::BmsStaging::new(4, 3, 2048, 64).unwrap();
        assert_eq!(staging_slot_stride(staging).unwrap(), 3 * 64 * 2048);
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
        let geometry = SealGeometry { kv_format: "i4m", page, channels: 2048 };
        // `gqa_bms_seal.py` `_bms_geometry_dict` of an 8 x 128 i4m page.
        let mut exported = serde_json::json!({ "kv_heads": 8, "k_dim": 128, "v_dim": 128, "kv_format": "i4m",
            "bms_version": KV_BMS_PAGE_VERSION, "page_rows": 64, "block_rows": 16, "record_bytes": 1104,
            "header_bytes": 1056, "page_stride_bytes": 74_880, "staging_channels": 2048, "mode": "staging" });
        assert!(geometry.matches(&exported));
        for (key, value) in [("kv_format", serde_json::json!("i4")), ("page_stride_bytes", serde_json::json!(70_656)),
            ("staging_channels", serde_json::json!(1024)), ("bms_version", serde_json::json!(2))] {
            let saved = exported[key].clone();
            exported[key] = value;
            assert!(!geometry.matches(&exported), "{key}");
            exported[key] = saved;
        }
    }
}
