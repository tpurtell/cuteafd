//! Design B BMS KV pages (RFC #402) in the Hy4 and Hy4-flash runtimes: the open-page writer,
//! the seal launches and the operands one rank owns, bound through the shared MLA binding
//! ([`crate::shared::bms_kernels::bind_mla`], Option (a)). Hy4 seals all 78 DSA layers; Hy4-flash its
//! full-history DSA layers only (the SWA-512 rings keep their own record, RFC C2). A family
//! binds a [`BmsRank`] only when its launch stores BMS pages, which needs the BMS programs: a
//! launch without them was refused before any allocation (`hy4_records::require_installed`).
//! BMS launches run on one GPU (two-GPU launches are refused at admission).
use std::cell::RefCell;
use std::ffi::c_void;
use std::ops::Range;
use std::rc::Rc;

use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsStaging, MlaKvLayout};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer};
use cuteafd_loader::families::hy4_bms::{BmsOwners, BmsPrograms};
use cuteafd_loader::families::hy4_common::PAGE_ROWS;

use super::weights::slice_buf;
use crate::shared::bms_kernels::{bind_mla, MlaOpenWrite, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer, SealPages};
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, PrefillSealer, SealSite};
use crate::shared::memory::device::{Allocation, Device, Event, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::{HostAllocation, Tag};
use crate::shared::prefill_pipeline::Unit;

/// What a family's cache rank lends BMS writers and seals: each BMS layer's `[pages, stride]`
/// bank (layers numbered `0..` in the family's BMS order) and the rank's open-page staging.
pub(crate) trait BmsCache {
    fn bms_bank(&self, layer: usize) -> Result<CuteafdDeviceBuffer>;
    fn bms_staging(&self) -> Option<(CuteafdDeviceBuffer, BmsStaging)>;
}

/// The end of each sequence's prefill call over `units` (RFC C4: one call's units and waves
/// together); `starts` for a sequence the call does not extend.
pub(crate) fn call_ends(units: &[Unit], starts: &[usize]) -> Vec<usize> {
    let mut ends = starts.to_vec();
    for segment in units.iter().flat_map(|unit| &unit.segments) {
        if let Some(end) = ends.get_mut(segment.sequence) { *end = (*end).max(segment.tokens.end); }
    }
    ends
}

/// One rank's BMS launch state (the shared MLA Option (a) programs): the open-page writer, the
/// staging and launch-row seals, the writer operands ([`BmsOwners`]) and their pinned upload
/// source.
pub(crate) struct BmsRank<'a> {
    /// Before the storage they write, so they drop first (`RankSealer::mla`'s contract).
    open_write: MlaOpenWrite<'a>,
    sealer: ProgramSealer<'a>,
    device: Device<'a>,
    stream: Rc<Stream<'a>>,
    cache: Rc<dyn BmsCache + 'a>,
    layers: usize,
    family: &'static str,
    gpu: usize,
    owners: BmsOwners,
    operands: Allocation<'a>,
    seal_list: Allocation<'a>,
    uploads: RefCell<HostAllocation<'a>>,
    /// The last upload into each wave's staging slots: a pinned region is rewritten only after
    /// its previous copy completed.
    uploaded: RefCell<Vec<Event<'a>>>,
}

impl<'a> BmsRank<'a> {
    /// Bind the BMS writer and seals of target `prefix` (their operands, scalars and page
    /// geometry checked by the shared MLA binding) over this rank's admitted `owners`; `family`
    /// names the owners. A launch-row seal reads the pre-pass's latent rows of the launch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(family: &'static str, prefix: &str, gpu: usize, stream: Rc<Stream<'a>>, cache: Rc<dyn BmsCache + 'a>,
        layers: usize, programs: &Programs<'a>, layout: MlaKvLayout, owners: BmsOwners) -> Result<Self> {
        let device = stream.device;
        let (staging_buffer, staging) = cache.bms_staging().context("BMS rank without open-page staging")?;
        ensure!(staging == owners.staging && staging.layers == layers,
            "{family} BMS staging {staging:?} is not the admitted {:?}", owners.staging);
        let bms = BmsPrograms::new(prefix, layout).context("BMS rank of a non-BMS record")?;
        let MlaPrograms { open_write, seals } = bind_mla(device, programs, &bms.shared, bms.owner, owners.rows)?;
        let operands = Allocation::new(device, owners.operands.bytes(), Tag::workspace("hy4/bms-operands"))?;
        let seal_list = {
            let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_SEAL_LIST_OWNER);
            Allocation::new(device, usize::try_from(owners.seal_bytes()?)?, Tag::workspace("hy4/bms-seal-list"))?
        };
        let uploads = HostAllocation::new(device.library, owners.uploads.bytes(), Tag::staging("hy4/bms-uploads"))?;
        let latent = owners.operands.view("latent").context("BMS operand view latent missing")?;
        let launch_rows = slice_buf(operands.buffer, latent.offset(), latent.bytes())?.ptr;
        let seal_layers = (0..layers).map(|layer| Ok(Some(MlaSealLayer {
            staging: staging_layer(staging_buffer, staging, layer)?.ptr, rows: launch_rows, bank: cache.bms_bank(layer)?,
        }))).collect::<Result<Vec<_>>>()?;
        // SAFETY: the seal list and the latent rows are this rank's allocations and the staging
        // and banks the cache's admitted owners, all on `device`; this rank holds both (and the
        // cache's `Rc`) for the sealer's lifetime. BMS launches keep every page on one GPU.
        let rank = unsafe { RankSealer::mla(device, stream.raw, seals, seal_list.buffer, i64::try_from(staging.slot_bytes()? / 2)?,
            seal_layers, SealPages::Whole { pool_rows: PAGE_ROWS })? };
        let sealer = ProgramSealer::new(vec![rank]);
        let uploaded = (0..owners.waves).map(|_| Event::new(device)).collect::<Result<_>>()?;
        Ok(Self { device, stream, cache, layers, family, gpu, open_write, owners, operands, seal_list, sealer,
            uploads: RefCell::new(uploads), uploaded: RefCell::new(uploaded) })
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        self.operands.inventory(inventory, self.owners.operands.id())?;
        self.seal_list.inventory(inventory, &BmsOwners::seal_list_id(self.family, self.gpu))?;
        inventory.pinned(self.owners.uploads.id(), self.uploads.borrow().buffer)?;
        let upload = self.device.library.ordered_h2d_staging_buffer(self.seal_list.buffer, self.stream.raw)?
            .context("BMS seal list without its ordered upload staging")?;
        inventory.pinned(&BmsOwners::seal_upload_id(self.family, self.gpu), upload)
    }

    fn operand(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        let view = self.owners.operands.view(name).with_context(|| format!("BMS operand view {name} missing"))?;
        slice_buf(self.operands.buffer, view.offset(), view.bytes())
    }

    /// The pre-pass's outputs: the launch's BF16 latent and RoPE rows.
    pub(crate) fn latent_rope(&self) -> Result<[*mut c_void; 2]> {
        Ok([self.operand("latent")?.ptr, self.operand("rope")?.ptr])
    }

    /// Write `rows` rows of BMS layer `layer` for wave slot `wave` into its bank from the
    /// pre-pass's rows: K1 records at `physical_slots` (`i64`), each row of an open page staged
    /// at its uploaded slot.
    pub(crate) fn open_write(&self, layer: usize, wave: usize, physical_slots: *mut c_void, rows: usize) -> Result<()> {
        ensure!(layer < self.layers && wave < self.owners.waves && (1..=self.owners.rows).contains(&rows),
            "BMS open-page write outside layer {layer}, wave {wave}, {rows} rows");
        let (buffer, staging) = self.cache.bms_staging().context("BMS rank without open-page staging")?;
        let [latent, rope] = self.latent_rope()?;
        let (stride, slots) = (i64::try_from(staging.slot_bytes()? / 2)?, self.operand(&format!("slots.{wave}"))?.ptr);
        // SAFETY: every operand is admitted device memory of this rank, alive with the engine; the
        // writer reads the pre-pass's rows and the uploaded slots in stream order.
        self.device.run(|| unsafe { self.open_write.launch(latent, rope, self.cache.bms_bank(layer)?,
            staging_layer(buffer, staging, layer)?.ptr, physical_slots, slots, stride, rows, self.stream.raw) })
    }

    /// Upload the staging slot of each row of wave slot `wave`, before the wave's writers run.
    pub(crate) fn upload_slots(&self, wave: usize, slots: &[i32]) -> Result<()> {
        ensure!(wave < self.owners.waves && slots.len() <= self.owners.rows, "BMS staging slots outside wave {wave}");
        let name = format!("slots.{wave}");
        let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect::<Vec<_>>();
        if bytes.is_empty() { return Ok(()); }
        let view = self.owners.uploads.view(&name).with_context(|| format!("BMS upload view {name} missing"))?;
        let mut events = self.uploaded.borrow_mut();
        let event = events.get_mut(wave).context("BMS upload event missing")?;
        // SAFETY: the event belongs to this rank's device; an unrecorded event completes at once.
        self.device.run(|| unsafe { self.device.library.cuda_event_synchronize(event.raw) })?;
        let mut uploads = self.uploads.borrow_mut();
        let source = uploads.buffer;
        uploads.bytes_mut()[view.offset()..view.offset() + bytes.len()].copy_from_slice(&bytes);
        let source = CuteafdHostBuffer { ptr: source.ptr.wrapping_byte_add(view.offset()), bytes: bytes.len(), ..source };
        let destination = self.operand(&name)?;
        self.device.run(|| {
            // SAFETY: the pinned region stays unchanged until `event` completes; the device view
            // is read only by launches enqueued after this copy on the same stream.
            unsafe {
                self.device.library.copy_host_buffers_h2d_batch_async(&[destination], &[source], &[bytes.len()],
                    self.stream.raw)
            }
        })?;
        event.record(&self.stream)
    }

    /// Each row's staging slot of a launch: `(request slot, rows, prefill call end)` per member
    /// ([`crate::shared::bms_kernels::mla_staging_slots`]; `-1`: a row its unit seals from the
    /// launch's own rows).
    pub(crate) fn staging_slots(&self, members: impl IntoIterator<Item = (usize, Range<usize>, Option<usize>)>)
        -> Result<Vec<i32>> {
        crate::shared::bms_kernels::mla_staging_slots(members)
    }
}

/// `layer`'s staging from slot 0.
fn staging_layer(buffer: CuteafdDeviceBuffer, staging: BmsStaging, layer: usize) -> Result<CuteafdDeviceBuffer> {
    let offset = staging.offset(0, layer).with_context(|| format!("BMS staging has no layer {layer}"))?;
    slice_buf(buffer, offset, buffer.bytes - offset)
}

impl BmsPageSealer for BmsRank<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> { self.sealer.seal(site, seals) }
}

/// One prefill launch's member: its request slot and pages, the rows it runs
/// (`tokens`), the end of its whole call and its first row in the launch.
pub(crate) struct SealMember<'p> {
    pub slot: i32,
    pub units: &'p [u32],
    pub tokens: Range<usize>,
    pub end: usize,
    pub launch_row: usize,
}

/// The seals of one prefill launch over `members` (none: nothing to seal, the launch may run
/// a captured graph).
pub(crate) fn prefill_sealer<'p>(members: impl IntoIterator<Item = SealMember<'p>>, page_rows: usize)
    -> Result<PrefillSealer> {
    let mut sealer = PrefillSealer::default();
    for member in members {
        sealer.member(member.slot, member.units, page_rows, member.tokens, member.end, member.launch_row)?;
    }
    Ok(sealer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::RecordingSealer;
    use crate::shared::prefill_pipeline::UnitSegment;

    fn unit(index: usize, segments: &[(usize, Range<usize>)]) -> Unit {
        let mut row = 0;
        let segments = segments.iter().map(|(sequence, tokens)| {
            let rows = row..row + tokens.len();
            row = rows.end;
            UnitSegment { sequence: *sequence, rows, tokens: tokens.clone(), prompt_end: false, snapshot: false, head: false }
        }).collect::<Vec<_>>();
        Unit { index, sequence: segments[0].sequence, rows: 0..row, segments, layers: 0..78, slot: index % 2, barrier: false }
    }

    /// The programs a Hy4 or Hy4-flash rank binds (TP1 and TP2 targets, both records) are the
    /// landed SparkInfer Option (a) exports (1a2dfed64f), at the shared binding's operands,
    /// `lli` / `li` scalars and page geometry.
    #[test]
    fn bms_ranks_bind_the_landed_option_a_exports() {
        use crate::shared::bms_kernels::{check_mla, mla_fixture, mla_fixture_spec};
        use cuteafd_core::MlaBmsProgram;
        let fixture = mla_fixture();
        let mut bound = 0;
        for (family, prefix) in [("hy4", "hy4"), ("hy4", "hy42"), ("hy4_flash", "hy4f"), ("hy4_flash", "hy4f2")] {
            for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
                let bms = BmsPrograms::new(prefix, layout).unwrap();
                for (name, program) in bms.shared.iter().zip(MlaBmsProgram::ALL) {
                    let entry = fixture.iter().find(|entry| entry["name"] == name.as_str()).unwrap_or_else(|| panic!("{name} not exported"));
                    assert_eq!(entry["family"], family, "{name}");
                    bms.owner.check_entry(program, entry).unwrap();
                    let spec = mla_fixture_spec(name);
                    // Hy4's widest launch: 4096 rows (the exports' capacity).
                    check_mla(&spec, name, program, bms.owner, 4096).unwrap();
                    assert_eq!(spec.pointers, program.pointers(), "{name}");
                    assert_eq!(spec.scalar_kinds, program.scalar_kinds(), "{name}");
                    // Each export also passes the record check every Hy4 KV program takes.
                    layout.require_program_record(name, &spec.geometry).unwrap();
                    bound += 1;
                }
            }
        }
        assert_eq!(bound, fixture.iter().filter(|entry| entry["family"] == "hy4" || entry["family"] == "hy4_flash").count());
    }

    /// Every BMS program a one-GPU Hy4 or Hy4-flash launch loads, with and without the DFly2
    /// drafter, is a SparkInfer Wave E export (#421) at the contract the engine binds and admits:
    /// the pre-pass, the shared writer and seals, the paged DSA reader, the drafter's flat K1 pack
    /// and attention and the recall gather that decodes sealed pages into K1 records. Each takes
    /// the engine's operands and scalar kinds, its capacity covers the engine's widest launch
    /// (4096 target rows, the drafter's 7 x 64 or 6 x 64 rows), and the two readers' split-K
    /// scratch fits what admission reserves (the target's per-row split planes, the drafter's
    /// batch scratch); every other program needs none. Each record program passes the record
    /// check its load takes, and the TP2 partials and page gathers exist for both models.
    #[test]
    fn one_gpu_bms_launches_load_the_wave_e_exports() {
        use crate::shared::bms_wave_e;
        use cuteafd_core::{check_installed_programs, MlaBmsProgram};
        use cuteafd_loader::families::hy4_bms::{LATENT_POINTERS, LATENT_STEM};
        use cuteafd_loader::families::hy4_flash::records::{record_programs as flash_programs, KvFormats};
        use cuteafd_loader::families::hy4_records::RecordScope;
        const ATTENTION: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"];
        const PACK: &[&str] = &["q_a", "kv_a", "q_norm", "kv_norm", "slots", "positions", "inv_freq", "q_resid", "kv_cache"];
        let manifest = bms_wave_e::manifest();
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let ring = if layout == MlaKvLayout::I4m { MlaKvLayout::I8 } else { MlaKvLayout::I8RopeI8 };
            for draft_tp in [None, Some(1)] {
                let scope = RecordScope { gpus: 1, context_split: false, draft_tp };
                for (prefix, programs, draft_rows, draft_scratch) in [
                    ("hy4", cuteafd_loader::families::hy4::records::record_programs(layout, scope), 7 * 64,
                        cuteafd_loader::families::hy4::draft::attention_scratch_bytes(64, 1)),
                    ("hy4f", flash_programs(KvFormats { dsa: layout, swa: ring }, scope), 6 * 64,
                        cuteafd_loader::families::hy4_flash::draft::attention_scratch_bytes(64, 1))] {
                    let bms: std::collections::BTreeMap<_, _> = programs.into_iter().filter(|(_, record)| *record == layout).collect();
                    let stem = |name: &str| name.split_once('_').unwrap().1.trim_end_matches(&format!("_{}", layout.program_tag()))
                        .to_string();
                    for name in bms.keys() {
                        let spec = bms_wave_e::spec(name);
                        // (operands, scalar kinds, least capacity, split-K scratch the engine admits
                        // per capacity row (`None`: the program takes no scratch)).
                        let (pointers, kinds, rows, scratch): (&[&str], Vec<u8>, usize, Option<usize>) = match stem(name).as_str() {
                            LATENT_STEM => (LATENT_POINTERS, b"i".to_vec(), 4096, None),
                            // The target's per-row split planes (both models admit 64 heads' worth).
                            "mla_dsa_decode" => (ATTENTION, b"iili".to_vec(), 4096,
                                Some(cuteafd_loader::families::hy4::execution::mla_split_scratch_bytes(1, 1))),
                            // The drafter's batch scratch, over its widest launch.
                            "draft_attention" => (ATTENTION, b"iili".to_vec(), draft_rows, Some(draft_scratch / draft_rows)),
                            "mla_rank_norm_pack" => (PACK, b"i".to_vec(), draft_rows, None),
                            "draft_gather" => (&["pool", "table", "staging"], b"iii".to_vec(), draft_rows, None),
                            other => {
                                let program = MlaBmsProgram::ALL.into_iter().find(|program| program.stem() == other)
                                    .unwrap_or_else(|| panic!("{name}: unexpected BMS program"));
                                // A seal is page-indexed; the writer takes the target's launches.
                                let rows = if program == MlaBmsProgram::OpenWrite { 4096 } else { 1 };
                                (program.pointers(), program.scalar_kinds(), rows, None)
                            }
                        };
                        assert!(name.starts_with(prefix), "{name}");
                        assert_eq!(spec.pointers, pointers, "{name}");
                        assert_eq!(spec.scalar_kinds, kinds, "{name}");
                        assert!(spec.capacity_rows as usize >= rows, "{name}: capacity {} < {rows}", spec.capacity_rows);
                        let capacity = spec.capacity_rows as usize;
                        match scratch {
                            None => assert!(spec.scratch.is_empty(), "{name}: {:?}", spec.scratch),
                            Some(per_row) => {
                                assert_eq!(spec.scratch.keys().collect::<Vec<_>>(), ["scratch"], "{name}");
                                let bytes = spec.scratch["scratch"] as usize;
                                assert!(bytes > 0 && bytes <= per_row * capacity, "{name}: scratch {bytes} > {per_row} x {capacity}");
                            }
                        }
                    }
                    let records = bms.into_iter().filter(|(name, _)| !name.ends_with(LATENT_STEM)).collect();
                    assert_eq!(check_installed_programs(&manifest, &records), Default::default(), "{prefix} {layout:?}");
                }
            }
            for (prefix, half) in [("hy42", 32), ("hy4f2", 16)] {
                let tag = layout.program_tag();
                for name in [format!("{prefix}_mla_dsa_partial_{tag}_h0"), format!("{prefix}_mla_dsa_partial_{tag}_h{half}"),
                    format!("{prefix}_paged_staging_gather_kv_{tag}"), format!("{prefix}_mla_dsa_decode_{tag}")] {
                    layout.require_program_record(&name, &bms_wave_e::spec(&name).geometry).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_call_ends_where_its_last_unit_of_each_sequence_ends() {
        let units = [unit(0, &[(0, 0..2048), (1, 100..300)]), unit(1, &[(0, 2048..4096)]), unit(2, &[(0, 4096..4160)])];
        assert_eq!(call_ends(&units, &[0, 100, 7]), [4160, 300, 7]);
    }

    /// Prompt lengths 64, 65, 128 and 8192 (four 2048-row units), sealed around the attention of
    /// each of 78 layers as a Hy4 prefill call does.
    #[test]
    fn prefill_launches_seal_each_page_once_by_the_call_end() -> Result<()> {
        let pages = |prompt: usize| (0..prompt.div_ceil(64) as u32).map(|page| 200 + page).collect::<Vec<_>>();
        let run = |prompt: usize, step: usize| -> Result<Vec<(SealSite, Vec<BmsSeal>)>> {
            let units = pages(prompt);
            let sealer = RecordingSealer::default();
            let mut start = 0;
            while start < prompt {
                let end = (start + step).min(prompt);
                let launch = prefill_sealer([SealMember { slot: 2, units: &units, tokens: start..end, end: prompt,
                    launch_row: 0 }], 64)?;
                for layer in 0..78 {
                    launch.before_attention(&sealer, layer)?;
                    launch.after_attention(&sealer, layer)?;
                }
                start = end;
            }
            Ok(sealer.launches.into_inner())
        };
        let sealed = |launches: &[(SealSite, Vec<BmsSeal>)]| {
            let mut pages = launches.iter().filter(|(site, _)| matches!(site,
                SealSite::PrefillBefore { layer: 0 } | SealSite::PrefillAfter { layer: 0 }))
                .flat_map(|(_, seals)| seals.iter().map(|seal| seal.unit - 200)).collect::<Vec<_>>();
            pages.sort_unstable();
            pages
        };
        // 64: page 0 after attention only (row 63 sees it open).
        let launches = run(64, 64)?;
        assert_eq!(launches.len(), 78);
        assert!(launches.iter().all(|(site, _)| matches!(site, SealSite::PrefillAfter { .. })));
        assert_eq!(sealed(&launches), [0]);
        // 65: page 0 before attention, page 1 stays open.
        let launches = run(65, 65)?;
        assert!(launches.iter().all(|(site, _)| matches!(site, SealSite::PrefillBefore { .. })));
        assert_eq!(sealed(&launches), [0]);
        // 128: page 0 before, page 1 after.
        assert_eq!(sealed(&run(128, 128)?), [0, 1]);
        // 8192 in four units: every page once, the last after attention.
        let launches = run(8192, 2048)?;
        assert_eq!(sealed(&launches), (0..128).collect::<Vec<_>>());
        assert_eq!(launches.iter().filter(|(site, _)| matches!(site, SealSite::PrefillAfter { .. })).count(), 78);
        assert_eq!(launches.len(), 5 * 78);
        // Short prompts and decode-sized launches inside one page seal nothing.
        assert!(prefill_sealer([SealMember { slot: 0, units: &[1], tokens: 0..40, end: 40, launch_row: 0 }], 64)?.is_empty());
        Ok(())
    }
}
