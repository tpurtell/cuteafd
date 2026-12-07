//! Step-5 BMS CSA pages (RFC #402): `GQA_KV_CACHE=i4m` and `i8:i4m` page the CSA K and V planes
//! as K1 token records followed by each BMS plane's four `sealkv_i4` block-mean headers. SWA
//! rings and the native MTP rings never take BMS pages, and the RHT-128 values (`i4mr`,
//! `i8:i4mr`) are refused: Step-5's 192-dim heads are not whole 128-point blocks.
//!
//! The family side of the shared BMS runtime:
//! - programs: the K1 plane writers its open-page records use, the BMS selected reader and the
//!   two seals, from staging and from the launch rows ([`programs`]); a launch refuses before any allocation while the manifest lacks one
//!   ([`require_programs`]);
//! - writes: the compact K1 producer writes open-page records exactly as for `i4` / `i8:i4`;
//!   the stage also zeroes a page's headers when it writes the page's row 0
//!   ([`header_pages`]), copies the BF16 rows the page seal reads into the request's
//!   open-page staging ([`staged_run`]) and, in a prefill call, into the launch rows;
//! - seals: a prefill call seals around each CSA layer's attention ([`unit_seals`]), and the
//!   shared scheduler seals after the host commit through [`crate::shared::bms_seal`];
//! - prefix: the write frontier is the last sealed page boundary, and a mark carries the
//!   open-page segment ([`cuteafd_core::BmsMarkSegment`]).
use crate::shared::bms_kernels::{bind_seals, require_exported, seal_names, staging_slot_stride, BmsKernelsNotExported,
    ProgramSealer, RankSealer, SealGeometry, SealPlane};
use crate::shared::bms_seal::PrefillSealer;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefill_stages, BmsKernelsNotExported, GqaBmsKvLayout, KV_BMS_SEAL_ROWS};
use cuteafd_loader::serving_capacity::step5::{Step5BmsRank, Step5CacheLayout, Step5KvFormats, HEAD_DIM};
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::ops::Range;

/// The namespace of every CSA program: CSA runs on a whole owner, never head-split.
const CSA_PREFIX: &str = "step5";

/// Every program a BMS CSA format needs; empty for every other format.
pub(super) fn programs(formats: Step5KvFormats) -> Vec<String> {
    let Some(bms) = formats.bms() else { return Vec::new() };
    let planes = bms.token_planes();
    let mut names = Vec::new();
    for code in [planes.k(), planes.v()] {
        let writer = format!("{CSA_PREFIX}_pack_int_kv_plane_{}", code.label());
        if !names.contains(&writer) { names.push(writer); }
    }
    names.push(format!("{CSA_PREFIX}_csa_attention{}", bms.program_suffix()));
    names.extend(seal_names(CSA_PREFIX, bms.program_suffix()));
    names
}

/// Fail closed while the manifest lacks a program of the selected BMS CSA format.
pub(super) fn require_programs(formats: Step5KvFormats, exported: impl Fn(&str) -> bool)
    -> Result<(), BmsKernelsNotExported> {
    let Some(bms) = formats.bms() else { return Ok(()) };
    require_exported("step5", "GQA_KV_CACHE", bms.label(), &programs(formats), exported)
}

/// The BMS planes of a rank's CSA layer in staging-row order, `(key plane, first staged
/// channel)`: the K plane (BMS keys only), then the V plane.
pub(super) fn plane_channels(bms: GqaBmsKvLayout, groups: usize) -> Vec<(bool, usize)> {
    let plane = groups * HEAD_DIM;
    if bms.key_means() { vec![(true, 0), (false, plane)] } else { vec![(false, 0)] }
}

/// The seal exports' geometry for one rank: every BMS plane of `i4m` and `i8:i4m` is a 192-dim
/// one-plane `i4m` page of the rank's KV heads (`v_dim` 0), read at its channel inside the
/// `[K | V]` (`[V]`) staging and launch rows, so one pair of exports seals all of them (the
/// planar seal ABI MiniMax shares).
pub(super) fn seal_geometry(cache: &Step5CacheLayout, groups: usize, storage: Step5BmsRank) -> Result<SealGeometry> {
    let bms = cache.full_format.bms_layout().context("Step-5 BMS seal without BMS CSA pages")?;
    let [key, value] = cuteafd_core::BmsPageLayout::gqa_planes(bms, groups, HEAD_DIM, KV_BMS_SEAL_ROWS);
    ensure!(!bms.key_means() || key == value, "Step-5 BMS K and V plane pages differ");
    Ok(SealGeometry { kv_format: GqaBmsKvLayout::I4m.label(), kv_heads: groups, k_dim: HEAD_DIM, v_dim: 0, page: value,
        channels: storage.staging.channels })
}

/// The units of a prefill call of `rows` rows from position `start`, relative to the call: the
/// shared wave cut, except that a call resuming mid-page first runs the rest of that page alone
/// ([`cuteafd_core::prefill_unit_end`]), so no unit runs past a page it did not start.
pub(super) fn call_units(start: usize, rows: usize, unit_rows: usize, waves: usize) -> Result<Vec<Range<usize>>> {
    let cut = |rows| crate::shared::prefill_pipeline::prefill_units(rows, unit_rows, waves, KV_BMS_SEAL_ROWS);
    if start % KV_BMS_SEAL_ROWS == 0 { return cut(rows); }
    let head = cuteafd_core::prefill_unit_end(start, start + rows, unit_rows.max(KV_BMS_SEAL_ROWS))? - start;
    let rest = if head < rows { cut(rows - head)? } else { Vec::new() };
    Ok(std::iter::once(0..head).chain(rest.into_iter().map(|unit| unit.start + head..unit.end + head)).collect())
}

/// Where a launch's writer stages one sequence's rows: `prefill` names the unit's absolute
/// positions and the end of its call; `None` (decode, verify, teacher-forced appends) stages
/// every row. The run: its first row relative to `base`, its in-page row, and its rows. A
/// request stages one open page, so the run never leaves it: a prefill unit stages its call's
/// last page or a resumed page, and an append ends in its first row's page (the verify clamp
/// and the shared scheduler's page pieces); an append crossing a page is refused.
pub(super) fn staged_run(base: usize, rows: usize, prefill: Option<(&Range<usize>, usize)>)
    -> Result<Option<(usize, usize, usize)>> {
    let mut staged = (base..base + rows).filter(|&position| prefill.is_none_or(|(unit, end)| prefill_stages(position, unit, end)));
    let Some(first) = staged.next() else { return Ok(None) };
    let last = staged.last().unwrap_or(first);
    ensure!(first / KV_BMS_SEAL_ROWS == last / KV_BMS_SEAL_ROWS,
        "Step-5 BMS write of rows {first}..{} crosses its open page", last + 1);
    Ok(Some((first - base, first % KV_BMS_SEAL_ROWS, last + 1 - first)))
}

/// Logical pages whose row 0 a write of `rows` rows from `base` holds: their headers are zeroed
/// with that write (RFC #402 C4), so an open page always reads as K1.
pub(super) fn header_pages(base: usize, rows: usize) -> Range<usize> {
    base.div_ceil(KV_BMS_SEAL_ROWS)..(base + rows).div_ceil(KV_BMS_SEAL_ROWS)
}

/// One sequence's CSA write of one layer in a launch: its request slot, the rank's CSA layer
/// index, its first row in the launch's projections, its absolute first position, its rows and
/// pages, and (prefill calls) its unit's positions and the end of its call.
pub(super) struct StageWrite {
    pub sequence: u64,
    pub at: usize,
    pub start: usize,
    pub base: usize,
    pub rows: usize,
    pub pages: Vec<u32>,
    pub prefill: Option<(Range<usize>, usize)>,
}

fn part(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes), "Step-5 BMS view outside its allocation");
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.wrapping_byte_add(offset), bytes, ..buffer })
}

/// The BMS duties of one CSA layer's writes, on the lane stream after its records landed
/// (RFC #402 C4): zero the headers of every page whose row 0 was written, copy the staged BF16
/// rows into each request's open-page staging, and in a prefill call copy every row into the
/// launch rows. Staging and launch rows hold `[K channels | V channels]` per row (V only for
/// `i8:i4m`); `projected` are the layer's BF16 K and V projections, `[rows][groups x 192]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_writes(stream: &crate::shared::memory::device::Stream<'_>, storage: &super::cache::BmsStorage<'_>,
    bms: GqaBmsKvLayout, groups: usize, planes: [CuteafdDeviceBuffer; 2], page_bytes: [u64; 2], record_bytes: [u64; 2],
    projected: [CuteafdDeviceBuffer; 2], writes: &[StageWrite]) -> Result<()> {
    let row = storage.plan.staging.channels * 2;
    let plane_row = groups * HEAD_DIM * 2;
    let library = stream.device.library;
    let pitched = |dst: CuteafdDeviceBuffer, dst_at: usize, src: CuteafdDeviceBuffer, src_at: usize, rows: usize| -> Result<()> {
        let dst = part(dst, dst_at, (rows - 1) * row + plane_row)?;
        let src = part(src, src_at, rows * plane_row)?;
        // SAFETY: checked views of the admitted staging or launch rows and of the layer's live
        // projections, ordered on the lane stream that wrote the projections and runs the seals.
        unsafe { library.copy_d2d_2d_async(dst, row, src, plane_row, plane_row, rows, stream.raw) }
    };
    stream.device.run(|| {
        for write in writes {
            for page in header_pages(write.base, write.rows) {
                let physical = *write.pages.get(page).context("Step-5 BMS page outside the request's pages")? as usize;
                for (key, _) in plane_channels(bms, groups) {
                    let plane = usize::from(!key);
                    let (page_bytes, records) = (usize::try_from(page_bytes[plane])?, 64 * usize::try_from(record_bytes[plane])?);
                    let headers = part(planes[plane], physical * page_bytes + records, page_bytes - records)?;
                    // SAFETY: a checked view of this layer's pool, ordered after the page's records.
                    unsafe { library.cuda_zero_bytes_async(headers, headers.bytes, stream.raw)? };
                }
            }
            let staging = storage.staging_layer(usize::try_from(write.sequence)?, write.at)?;
            let prefill = write.prefill.as_ref().map(|(unit, end)| (unit, *end));
            if let Some((first, in_page, count)) = staged_run(write.base, write.rows, prefill)? {
                for (key, channel) in plane_channels(bms, groups) {
                    pitched(staging, in_page * row + channel * 2, projected[usize::from(!key)],
                        (write.start + first) * plane_row, count)?;
                }
            }
            if write.prefill.is_some() {
                for (key, channel) in plane_channels(bms, groups) {
                    pitched(storage.launch_rows.buffer, write.start * row + channel * 2, projected[usize::from(!key)],
                        write.start * plane_row, write.rows)?;
                }
            }
        }
        Ok(())
    })
}

/// One prefill launch member: its request slot, its pages, its unit's absolute positions, the
/// end of its call and its first row in the launch.
pub(super) struct Member<'p> {
    pub slot: u64,
    pub pages: &'p [u32],
    pub unit: Range<usize>,
    pub end: usize,
    pub first_row: usize,
}

/// One prefill launch's seals around each CSA layer's attention.
pub(super) fn unit_seals(members: &[Member<'_>]) -> Result<PrefillSealer> {
    let mut seals = PrefillSealer::default();
    for member in members {
        seals.member(i32::try_from(member.slot)?, member.pages, KV_BMS_SEAL_ROWS, member.unit.clone(), member.end,
            member.first_row)?;
    }
    Ok(seals)
}

/// The sealer over every rank's BMS planes. Layers are indexed by model layer (a rank's
/// non-CSA layers and the CSA layers another rank owns have no planes), so a prefill seal of a
/// layer launches only on the rank that holds it.
///
/// # Safety
/// `caches` and `stages` outlive the returned sealer: it launches on their streams over their
/// seal lists, launch rows, staging and CSA pools ([`RankSealer::new`]).
pub(super) unsafe fn program_sealer<'a>(programs: &cuteafd_ffi::programs::Programs<'a>,
    caches: &[&std::cell::RefCell<super::cache::CacheRank<'a>>], stages: &[&super::transaction::Staging<'a>],
    layers: usize) -> Result<Option<ProgramSealer<'a>>> {
    ensure!(caches.len() == stages.len(), "Step-5 BMS sealer rank inventory");
    let first = caches.first().context("Step-5 BMS sealer without ranks")?.borrow();
    let Some(bms) = first.layout().full_format.bms_layout() else { return Ok(None) };
    let suffix = bms.program_suffix();
    drop(first);
    let mut ranks = Vec::with_capacity(caches.len());
    for (owner, stage) in caches.iter().zip(stages) {
        let cache = owner.borrow();
        let device = cache.stream.device;
        let mut planes = vec![Vec::new(); layers];
        let (programs, list, slot_stride) = match cache.bms() {
            Some(storage) => {
                let state = &cache.layout().ranks[cache.rank()];
                let groups = state.regions[0].query_heads / 16;
                let geometry = seal_geometry(cache.layout(), groups, storage.plan)?;
                let program = bind_seals(device, programs, CSA_PREFIX, suffix, geometry)?;
                let stride = geometry.page.stride();
                for (at, region) in state.regions.iter().enumerate() {
                    let (key, value) = cache.csa_planes(region.layer)?;
                    let layer = planes.get_mut(region.layer).context("Step-5 BMS layer outside the model")?;
                    for (is_key, channel) in plane_channels(bms, groups) {
                        let pool = if is_key { key } else { value };
                        ensure!(pool.bytes % stride == 0, "Step-5 CSA pool of {} B is not whole {stride} B pages", pool.bytes);
                        layer.push(SealPlane { program: 0,
                            staging: storage.staging_layer(0, at)?.ptr.wrapping_byte_add(channel * 2),
                            cache: pool.ptr, pages: i64::try_from(pool.bytes / stride)?,
                            rows: storage.launch_rows.buffer.ptr.wrapping_byte_add(channel * 2) });
                    }
                }
                (vec![program], storage.seal_list.buffer, staging_slot_stride(storage.plan.staging)?)
            }
            // A rank without CSA layers seals nothing; it still takes the ordered list upload.
            None => continue,
        };
        // SAFETY: the stage stream, the seal list, the launch rows, the staging and the CSA pools
        // are this rank's admitted allocations on `device`, owned by `cache` and `stage`, which
        // outlive the sealer (this function's contract). Each plane's views start at its
        // channel inside a `[K | V]` row of `storage.staging.channels` BF16 channels, so the
        // geometry's launch rows (`channels` apart), every slot's staging (`slot_stride` apart)
        // and the pool's `pages` pages stay inside their buffers; `program` was bound on
        // `device` above.
        ranks.push(unsafe { RankSealer::new(device, stage.stream.raw, programs, list, slot_stride, planes) }?);
    }
    Ok(Some(ProgramSealer::new(ranks)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::GqaPlaneServingLayout;

    fn formats(full: GqaPlaneServingLayout) -> Step5KvFormats {
        Step5KvFormats { full, sliding: GqaPlaneServingLayout::Fp8 }
    }

    #[test]
    fn bms_formats_need_their_writers_reader_and_seal_and_refuse_without_them() {
        assert_eq!(programs(formats(GqaPlaneServingLayout::I4m)), ["step5_pack_int_kv_plane_i4",
            "step5_csa_attention_kv_i4m", "step5_bms_seal_kv_i4m", "step5_bms_seal_from_kv_i4m"]);
        assert_eq!(programs(formats(GqaPlaneServingLayout::I8I4m)), ["step5_pack_int_kv_plane_i8",
            "step5_pack_int_kv_plane_i4", "step5_csa_attention_kv_i8_i4m", "step5_bms_seal_kv_i8_i4m",
            "step5_bms_seal_from_kv_i8_i4m"]);
        // Every existing format needs nothing new and is never refused here.
        for full in [GqaPlaneServingLayout::Bf16, GqaPlaneServingLayout::Fp8, GqaPlaneServingLayout::I8,
            GqaPlaneServingLayout::I8I4, GqaPlaneServingLayout::I4] {
            assert!(programs(formats(full)).is_empty());
            assert_eq!(require_programs(formats(full), |_| false), Ok(()));
        }
        // Today's manifests export the K1 writers only: i4m refuses, naming what is absent.
        let k1 = |name: &str| name.starts_with("step5_pack_int_kv_plane_");
        let error = require_programs(formats(GqaPlaneServingLayout::I4m), k1).unwrap_err();
        assert_eq!(error.missing, "step5_csa_attention_kv_i4m, step5_bms_seal_kv_i4m, step5_bms_seal_from_kv_i4m");
        let message = error.to_string();
        assert!(message.contains("step5 GQA_KV_CACHE=i4m needs BMS kernels this build does not export"), "{message}");
        assert!(message.contains("PROGRAMS.json"), "{message}");
        assert_eq!(require_programs(formats(GqaPlaneServingLayout::I8I4m), |_| true), Ok(()));
        // The selected loader's names agree with the programs the gate requires.
        for full in [GqaPlaneServingLayout::I4m, GqaPlaneServingLayout::I8I4m] {
            for name in programs(formats(full)) { assert!(formats(full).program_enabled(&name), "{name}"); }
            assert!(!formats(GqaPlaneServingLayout::I4).program_enabled(&programs(formats(full))[programs(formats(full)).len() - 1]));
        }
    }

    #[test]
    fn mid_page_calls_end_their_first_unit_at_the_page_end() {
        // Aligned calls keep the shared cut.
        assert_eq!(call_units(128, 4096, 2048, 2).unwrap(), [0..2048, 2048..4096]);
        // A call resuming at 100 runs 100..128 alone, then the aligned cut.
        assert_eq!(call_units(100, 4096, 2048, 2).unwrap(), [0..28, 28..2076, 2076..4096]);
        // A short resume that stays inside its page is one unit.
        assert_eq!(call_units(100, 20, 2048, 1).unwrap(), [0..20]);
        for units in [call_units(100, 300, 2048, 1).unwrap(), call_units(65, 8192, 2048, 4).unwrap()] {
            let start = if units[0].end == 28 { 100 } else { 65 };
            let end = start + units.last().unwrap().end;
            for unit in &units {
                cuteafd_core::prefill_seals(start + unit.start..start + unit.end, end).unwrap();
            }
        }
    }

    #[test]
    fn prefill_stages_only_the_last_and_resumed_pages_and_appends_stay_in_their_page() {
        // prompt 130 in one unit: rows of page 2 (the call's last) only.
        let run = |base, rows, prefill| staged_run(base, rows, prefill).unwrap();
        assert_eq!(run(0, 130, Some((&(0..130), 130))), Some((128, 0, 2)));
        // prompt 128: page 1 is the last page and seals after attention from staging.
        assert_eq!(run(0, 128, Some((&(0..128), 128))), Some((64, 0, 64)));
        // prompt 64 and 65.
        assert_eq!(run(0, 64, Some((&(0..64), 64))), Some((0, 0, 64)));
        assert_eq!(run(0, 65, Some((&(0..65), 65))), Some((64, 0, 1)));
        // A call resumed at 100: its first unit stages the resumed page's rows.
        assert_eq!(run(100, 28, Some((&(100..128), 300))), Some((0, 36, 28)));
        // A middle unit of a longer call stages nothing.
        assert_eq!(run(128, 64, Some((&(128..192), 300))), None);
        // Decode, verify and eager appends stage every row, within their first row's page.
        assert_eq!(run(62, 2, None), Some((0, 62, 2)));
        assert_eq!(run(5, 1, None), Some((0, 5, 1)));
        // An append crossing its open page would overwrite row 0 before that page seals.
        for (base, rows) in [(63, 2), (62, 3), (62, 4)] {
            assert_eq!(staged_run(base, rows, None).unwrap_err().to_string(),
                format!("Step-5 BMS write of rows {base}..{} crosses its open page", base + rows));
        }
    }

    /// One Step-5 prefill call from `start` of `rows` rows, cut as the backend cuts it, over two
    /// CSA layers: every seal launch, after checking that each page a seal reads from staging
    /// had all 64 rows staged and each page it reads from the launch lies whole in its unit.
    fn prefill_call(start: usize, rows: usize, unit_rows: usize, waves: usize)
        -> Vec<(crate::shared::bms_seal::SealSite, Vec<crate::shared::bms_seal::BmsSeal>)> {
        use crate::shared::bms_seal::{RecordingSealer, FROM_STAGING};
        let end = start + rows;
        let pages: Vec<u32> = (0..end.div_ceil(64) as u32).map(|page| 500 + page).collect();
        // A resumed call's open page holds rows staged before the call (decode or prefill).
        let mut staged: std::collections::BTreeSet<usize> = (start - start % 64..start).collect();
        let sealer = RecordingSealer::default();
        let mut sealed = 0;
        for unit in call_units(start, rows, unit_rows, waves).unwrap() {
            let unit = start + unit.start..start + unit.end;
            if let Some((first, _, count)) = staged_run(unit.start, unit.len(), Some((&unit, end))).unwrap() {
                staged.extend(unit.start + first..unit.start + first + count);
            }
            let seals = unit_seals(&[Member { slot: 7, pages: &pages, unit: unit.clone(), end, first_row: 0 }]).unwrap();
            for layer in [3, 7] {
                seals.before_attention(&sealer, layer).unwrap();
                seals.after_attention(&sealer, layer).unwrap();
            }
            for (_, launch) in sealer.launches.borrow().iter().skip(sealed) {
                for seal in launch {
                    let page = pages.iter().position(|&p| p == seal.unit).unwrap();
                    let rows = page * 64..page * 64 + 64;
                    if seal.start == FROM_STAGING {
                        assert!(rows.clone().all(|row| staged.contains(&row)), "page {page} sealed from unstaged rows");
                    } else {
                        assert!(unit.start <= rows.start && rows.end <= unit.end, "page {page} outside its launch");
                        assert_eq!(seal.start as usize, rows.start - unit.start);
                    }
                }
            }
            sealed = sealer.launches.borrow().len();
        }
        sealer.launches.into_inner()
    }

    #[test]
    fn prefill_seals_each_completed_page_once_at_64_65_128_and_8192() {
        use crate::shared::bms_seal::SealSite::{PrefillAfter, PrefillBefore};
        let pages = |launches: &[(crate::shared::bms_seal::SealSite, Vec<crate::shared::bms_seal::BmsSeal>)], layer| {
            launches.iter().filter(|(site, _)| matches!(site, PrefillBefore { layer: l } | PrefillAfter { layer: l } if *l == layer))
                .flat_map(|(site, seals)| seals.iter().map(move |seal| (matches!(site, PrefillAfter { .. }), seal.unit - 500)))
                .collect::<Vec<_>>()
        };
        // 64: page 0 after attention (row 63 sees it open). 65: page 0 before, page 1 stays open.
        // 128: page 0 before, page 1 after. 8192 in 2048-row units, four waves: every page once,
        // page 127 after the last unit's attention.
        for (rows, unit_rows, waves, expected) in [(64, 2048, 4, vec![(true, 0)]), (65, 2048, 4, vec![(false, 0)]),
            (128, 2048, 4, vec![(false, 0), (true, 1)]),
            (8192, 2048, 4, (0..127).map(|page| (false, page)).chain([(true, 127)]).collect())] {
            let launches = prefill_call(0, rows, unit_rows, waves);
            for layer in [3, 7] { assert_eq!(pages(&launches, layer), expected, "prompt {rows} layer {layer}"); }
        }
        // Prompts inside one page seal nothing; resumed calls seal their resumed page from staging.
        assert!(prefill_call(0, 40, 2048, 1).is_empty());
        for (start, rows) in [(100, 28), (100, 300), (65, 8192), (8191, 2), (40, 24)] {
            let launches = prefill_call(start, rows, 2048, 4);
            let end = start + rows;
            let mut sealed = pages(&launches, 3).into_iter().map(|(_, page)| page as usize).collect::<Vec<_>>();
            sealed.sort();
            assert_eq!(sealed, (start / 64..end / 64).collect::<Vec<_>>(), "resume {start}+{rows}");
        }
    }

    #[test]
    fn step5_verify_windows_end_in_the_anchor_page() {
        // Step-5 verifies at most 64 rows a step with up to 3 MTP drafts a request; the shared
        // clamp (behind `Step5Backend::bms_sealer`) keeps every window inside its page.
        for position in [0, 1, 47, 61, 62, 63, 64, 127, 8191] {
            let drafts = 3.min(crate::shared::draft::length::DraftLength::page_clamp(true, position));
            assert!(position % 64 + drafts <= 63, "window at {position}");
            assert_eq!(3.min(crate::shared::draft::length::DraftLength::page_clamp(false, position)), 3);
        }
        let backend = include_str!("backend.rs");
        assert!(backend.contains("fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> { self.bms }"));
        // Teacher-forced and verify rows are appends: staged whole, sealed by the scheduler's commit.
        for append in ["verify_kind(speculative), Call::Append", "ExpertV2SourceKind::Prefill, Call::Append, None"] {
            assert!(backend.contains(append), "{append}");
        }
    }

    #[test]
    fn row_zero_writes_zero_their_page_headers() {
        assert_eq!(header_pages(0, 1), 0..1);
        assert_eq!(header_pages(1, 63), 1..1);
        assert_eq!(header_pages(63, 2), 1..2);
        assert_eq!(header_pages(64, 129), 1..4);
        assert_eq!(header_pages(100, 300), 2..7);
    }

    #[test]
    fn seal_geometry_covers_one_i4_plane_of_the_rank_heads() {
        use cuteafd_loader::serving_capacity::step5::Step5CacheLayout;
        for (full, channels) in [(GqaPlaneServingLayout::I4m, 4 * 384), (GqaPlaneServingLayout::I8I4m, 4 * 192)] {
            let cfg = super::super::cache::tests::config();
            let layout = Step5CacheLayout::with_formats(&cfg, 1, 4096, 0, 64, 64, full, GqaPlaneServingLayout::Fp8).unwrap();
            let storage = layout.bms_rank(0, 4, 16, 64).unwrap().unwrap();
            assert_eq!(storage.staging.channels, channels);
            let geometry = seal_geometry(&layout, 4, storage).unwrap();
            assert_eq!((geometry.page.rows, geometry.page.header, geometry.channels), (64, 400, channels));
            assert_eq!(staging_slot_stride(storage.staging).unwrap(), (storage.staging.layers * 64 * channels) as i64);
            assert_eq!((geometry.kv_format, geometry.kv_heads, geometry.k_dim, geometry.v_dim), ("i4m", 4, 192, 0));
        }
    }
}
