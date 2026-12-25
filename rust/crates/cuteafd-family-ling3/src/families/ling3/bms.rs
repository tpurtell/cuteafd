//! Device owners and commit lists for Ling MLA block-mean subtraction.
//! Public launches remain gated on end-to-end qualification.
use crate::shared::{bms_seal::{BmsSeal, FROM_STAGING}, memory::{device::{Allocation, Device}, BmsOwner, Tag}, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::{ling3::{RankNormPackBatch, RankNormPackBmsBatch}, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_placement::placement::bms::BmsCharges;

use super::scheduler::Shape;
use cuteafd_ffi::ling3::{BmsSealBatch, BmsSealFromBatch, LingMlaBmsSeal, LingMlaBmsSealFromLaunchRows};

pub(super) struct Bank<'a> {
    staging: Allocation<'a>,
    list: Allocation<'a>,
    launch: Allocation<'a>,
    tables: Allocation<'a>,
    charges: BmsCharges,
    unit: usize,
    waves: usize,
}

/// A layer's open pages and the writer operands for one launch. The seal list is shared
/// across waves, so prepare and consume each list in order on the rank stream.
#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub staging: Buffer,
    pub staging_slots: Buffer,
    pub launch_rows: Buffer,
    pub seal_list: Buffer,
    pub slots: usize,
    pub slot_stride: i64,
    pub launch_stride: i64,
}

/// Native seal takes two parallel i32 arrays. A verify cannot span pages,
/// so no two entries can name the same slot or write the same physical page.
pub(super) fn commit_list(seals: &[BmsSeal], slots: usize, pages: usize) -> Result<Vec<u8>> {
    ensure!(!seals.is_empty() && seals.len() <= slots, "Ling BMS commit count outside staging");
    let mut bytes = Vec::with_capacity(seals.len() * 8);
    for (i, seal) in seals.iter().enumerate() {
        ensure!(seal.start == FROM_STAGING && seal.row == 0, "Ling commit needs a whole staged page");
        ensure!(seal.slot >= 0 && (seal.slot as usize) < slots && (seal.unit as usize) < pages,
            "Ling BMS commit outside slots or pages");
        ensure!(!seals[..i].iter().any(|s| s.slot == seal.slot || s.unit == seal.unit),
            "Ling BMS commit aliases a slot or destination");
        bytes.extend(seal.slot.to_le_bytes());
    }
    for (index, seal) in seals.iter().enumerate() {
        let page = i32::try_from(seal.unit)
            .with_context(|| format!("Ling BMS commit seal {index} page {} exceeds i32", seal.unit))?;
        bytes.extend(page.to_le_bytes());
    }
    Ok(bytes)
}

/// One singleton wave's immutable, launch-local seals. A resumed page
/// occupies its own unit, so each list reads from just one source.
#[derive(Clone, Debug)]
pub(super) struct Prefill {
    before: Option<SealList>,
    after: Option<SealList>,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub(super) struct SealList {
    staged: bool,
    count: usize,
    data: Vec<u8>,
}

impl Prefill {
    pub(super) fn new(slot: usize, pages: &[u32], unit: std::ops::Range<usize>, end: usize,
        slots: usize, pool: usize) -> Result<Self> {
        use crate::shared::{bms_kernels::{encode_checked, SealPages}, bms_seal::PrefillSealer};
        ensure!(slot < slots, "Ling BMS prefill outside staging");
        let rows = unit.len();
        // validate_append already checked ownership across the request. Bound
        // the native writes to this unit without rescanning a long prefix per wave.
        let used = pages.get(unit.start / KV_BMS_SEAL_ROWS..unit.end.div_ceil(KV_BMS_SEAL_ROWS))
            .context("Ling BMS prefill missing pages")?;
        let mut plan = PrefillSealer::default();
        plan.member(i32::try_from(slot)?, pages, KV_BMS_SEAL_ROWS, unit, end, 0)?;
        let mut seen = std::collections::HashSet::new();
        ensure!(used.iter().all(|&p| (p as usize) < pool && seen.insert(p)), "Ling BMS prefill invalid or repeated page");
        let prepare = |seals: &[BmsSeal]| -> Result<Option<SealList>> {
            if seals.is_empty() { return Ok(None); }
            let count = seals.len();
            let encoded = encode_checked(seals, count, &SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS },
                Some(i64::try_from(pool)?), Some(rows))?;
            ensure!(encoded.launched == count || (count == 1 && encoded.staged.len() == 1),
                "Ling BMS singleton prefill mixed staging and launch rows");
            let staged = encoded.launched == 0;
            // The shared ABI packs staged and launch-row pairs consecutively.
            let offset = if staged { 0 } else { count * 8 };
            let data = encoded.bytes[offset..offset + count * 8].to_vec();
            Ok(Some(SealList { staged, count, data }))
        };
        let [before, after] = plan.lists();
        // For a full single-page wave, every query reads its own
        // open page. Sealing it before attention would change those rows
        // whenever the same prompt continues in this call. Keep the launch
        // rows as the seal source; the next wave reads on the same stream.
        if rows == KV_BMS_SEAL_ROWS && !before.is_empty() {
            ensure!(before.len() == 1 && after.is_empty(), "Ling single-page wave has extra seals");
            return Ok(Self { before: None, after: prepare(before)?, rows });
        }
        Ok(Self { before: prepare(before)?, after: prepare(after)?, rows })
    }

    pub(super) fn attention(&self, mut seal: impl FnMut(&SealList) -> Result<()>,
        attend: impl FnOnce() -> Result<()>) -> Result<()> {
        if let Some(list) = &self.before { seal(list)?; }
        attend()?;
        if let Some(list) = &self.after { seal(list)?; }
        Ok(())
    }
}

pub(super) struct PrefillLaunch<'s, 'a> {
    pub plan: &'s Prefill,
    pub seal: &'s LingMlaBmsSeal<'a>,
    pub seal_from: &'s LingMlaBmsSealFromLaunchRows<'a>,
}

impl PrefillLaunch<'_, '_> {
    /// # Safety
    /// The current rank owns the wave's operands and stream through drain.
    /// All consumers of the shared seal list run on this stream in order.
    pub(super) unsafe fn launch(&self, list: &SealList, batch: super::layers::MlaBatch,
        library: &cuteafd_ffi::NativeLibrary, stream: *mut std::ffi::c_void) -> Result<()> {
        let binding = batch.bms.context("Ling prefill seal without staging")?;
        let count = list.count;
        let source = view(binding.seal_list, 0, count * 4)?;
        let page_ids = view(binding.seal_list, count * 4, count * 4)?;
        // SAFETY: startup reserves this list on the writer stream. Prefill::new
        // checked physical pages, slot and wave-relative row extents.
        unsafe {
            library.copy_h2d_reserved(binding.seal_list, &list.data, stream)?;
            if list.staged {
                self.seal.launch(BmsSealBatch { count, num_pages: batch.cache_pages, staging_slots_count: binding.slots,
                    staging_slot_stride: binding.slot_stride, staging: binding.staging, cache: batch.cache,
                    source_slots: source, page_ids }, stream)?;
            } else {
                self.seal_from.launch(BmsSealFromBatch { count, num_pages: batch.cache_pages,
                    launch_rows_count: self.plan.rows, launch_rows: binding.launch_rows, cache: batch.cache,
                    token_starts: source, page_ids }, stream)?;
            }
        }
        Ok(())
    }
}

impl Binding {
    /// A contiguous slice of one slot's open page, for rollback or identity readback.
    pub(super) fn staged_rows(&self, slot: usize, start: usize, rows: usize) -> Result<Buffer> {
        let first = start % KV_BMS_SEAL_ROWS;
        ensure!(slot < self.slots && rows > 0 && rows <= KV_BMS_SEAL_ROWS - first,
            "Ling rows outside their staged page");
        let stride = usize::try_from(self.slot_stride)? * 2;
        let row = stride / KV_BMS_SEAL_ROWS;
        view(self.staging, slot * stride + first * row, rows * row)
    }

    pub fn writer(&self, base: RankNormPackBatch) -> Result<RankNormPackBmsBatch> {
        ensure!(base.rows > 0 && base.rows <= self.staging_slots.bytes / 4, "Ling BMS writer exceeds its bound step");
        Ok(RankNormPackBmsBatch { base, staging: self.staging, staging_slots: self.staging_slots,
            launch_rows: self.launch_rows, staging_slots_count: self.slots,
            staging_slot_stride: self.slot_stride, launch_rows_stride: self.launch_stride })
    }
}

impl<'a> Bank<'a> {
    pub(super) fn target(device: Device<'a>, rank: usize, layers: usize, shape: Shape) -> Result<Option<Self>> {
        if !shape.record.is_bms() || layers == 0 { return Ok(None); }
        Self::allocate(device, Some(rank), layers, shape.slots, shape.decode_rows, shape.unit_rows, shape.waves).map(Some)
    }

    pub(super) fn nextn(device: Device<'a>, record: MlaKvLayout, slots: usize, step: usize) -> Result<Option<Self>> {
        if !record.is_bms() { return Ok(None); }
        // Catch-up consumes the target capture one bounded step at a time.
        Self::allocate(device, None, 1, slots, step, step, 1).map(Some)
    }

    fn allocate(device: Device<'a>, rank: Option<usize>, layers: usize, slots: usize, decode: usize,
        unit: usize, waves: usize) -> Result<Self> {
        ensure!(slots > 0 && decode > 0 && unit > 0 && waves > 0, "Ling BMS needs positive capacities");
        let span = unit.checked_mul(waves).context("Ling BMS prefill span overflow")?;
        let charges = BmsCharges::new(layers as u64, slots as u64, decode as u64, span as u64)?;
        let allocate = |owner: BmsOwner, bytes: u64| -> Result<_> {
            let name = format!("bms.{}", owner.name());
            let tag = match rank {
                Some(rank) => Tag::kv(super::state::owner(rank, &name)),
                None => Tag::drafter_kv(cuteafd_ffi::memory_ledger::intern(&format!("ling3.mtp.{name}"))),
            };
            let bytes = usize::try_from(bytes)?;
            let allocation = Allocation::bms(device, owner, bytes, tag)?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Ling {} differs from its admitted extent", tag.owner);
            device.run(|| device.library.cuda_zero_bytes(allocation.buffer, bytes))?;
            Ok(allocation)
        };
        Ok(Self {
            staging: allocate(BmsOwner::OpenPages, charges.staging.bytes()?)?,
            list: allocate(BmsOwner::SealList, charges.list.bytes()?)?,
            launch: allocate(BmsOwner::LaunchRows, charges.launch.bytes()?)?,
            tables: allocate(BmsOwner::StagingSlots, charges.slot_bytes()?)?,
            charges, unit, waves,
        })
    }

    /// One table for decode and one per interleaved wave. Every MLA layer on
    /// this rank consumes the same row-to-request mapping for a given launch.
    pub(super) fn table(&self, wave: Option<usize>) -> Result<Buffer> {
        Ok(self.bind(0, wave)?.staging_slots)
    }

    /// `wave=None` selects the independent decode table and disables launch-row writes.
    pub(super) fn bind(&self, ordinal: usize, wave: Option<usize>) -> Result<Binding> {
        let shape = self.charges.staging;
        ensure!(ordinal < shape.layers, "Ling BMS layer outside its staging bank");
        // The FFI validates slots * stride bytes from each layer's base, so store
        // [layer][slot][64][512] and expose one full, contiguous layer.
        let layer = shape.layer_bytes()? * shape.slots;
        let staging = view(self.staging.buffer, ordinal * layer, layer)?;
        let decode = self.charges.slot_rows[0];
        let (start, rows, launch_rows, launch_stride) = match wave {
            Some(index) => {
                ensure!(index < self.waves, "Ling BMS wave outside its prefill span");
                let bytes = self.unit * shape.channels * 2;
                (decode + index * self.unit, self.unit, view(self.launch.buffer, index * bytes, bytes)?, shape.channels as i64)
            }
            None => (0, decode, self.launch.buffer, 0),
        };
        Ok(Binding { staging, staging_slots: view(self.tables.buffer, start * 4, rows * 4)?,
            launch_rows, seal_list: self.list.buffer, slots: shape.slots,
            slot_stride: (shape.layer_bytes()? / 2) as i64, launch_stride })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{mtp::MtpPages, options::tests::config, state::PageLayout};
    use crate::shared::memory::device::Stream;
    use cuteafd_loader_ling3::families::ling3::cache::{KdaState, MlaPages, PAGE_ROWS};
    use cuteafd_loader_placement::placement::planner as p;
    use std::rc::Rc;

    #[test]
    fn prefill_seals_use_wave_local_rows_and_preserve_the_final_page_for_attention() -> Result<()> {
        use std::cell::RefCell;
        let plan = |range, end| Prefill::new(2, &[7, 3, 5, 4, 0], range, end, 3, 8);
        let events = |unit: &Prefill| -> Result<_> {
            let log = RefCell::new(Vec::new());
            unit.attention(|list| {
                let fields = list.data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
                assert_eq!(fields.len(), list.count * 2);
                log.borrow_mut().push((if list.staged { "staging" } else { "launch" }, fields));
                Ok(())
            }, || {
                log.borrow_mut().push(("attention", vec![]));
                Ok(())
            })?;
            Ok(log.into_inner())
        };
        let attention = ("attention", vec![]);
        // A call cut immediately after this wave changes the source,
        // but must not change which records its attention sees.
        assert_eq!(events(&plan(64..128, 256)?)?, [attention.clone(), ("launch", vec![0, 3])]);
        assert_eq!(events(&plan(64..128, 128)?)?, [attention.clone(), ("staging", vec![2, 3])]);
        let resumed = plan(61..64, 256)?;
        let aligned = plan(64..256, 256)?;
        assert_eq!(events(&resumed)?, [("staging", vec![2, 7]), attention.clone()]);
        assert_eq!(events(&aligned)?, [("launch", vec![0, 64, 3, 5]), attention.clone(), ("staging", vec![2, 4])]);
        assert_eq!(events(&plan(61..64, 64)?)?, [attention.clone(), ("staging", vec![2, 7])]);
        assert_eq!(events(&plan(128..197, 197)?)?, [("launch", vec![0, 5]), attention.clone()]);
        assert_eq!(events(&plan(192..197, 197)?)?, [attention]);
        assert!(plan(61..65, 65).is_err());
        assert!(plan(61..125, 125).is_err()); // 64 rows straddling the resumed page
        assert!(plan(64..127, 192).is_err());
        assert!(Prefill::new(2, &[7, 7], 0..128, 128, 3, 8).is_err());
        assert!(Prefill::new(2, &[8], 0..1, 1, 3, 8).is_err());
        assert!(Prefill::new(3, &[0], 0..1, 1, 3, 8).is_err());
        Ok(())
    }

    #[test]
    fn prefill_aborts_before_attention_or_final_seal_on_failure() -> Result<()> {
        let plan = Prefill::new(0, &[1, 0], 0..128, 128, 1, 2)?;
        assert!(plan.attention(|_| anyhow::bail!("seal failed"), || panic!("attention after failed seal")).is_err());
        let mut count = 0;
        assert!(plan.attention(|list| {
            assert!(!list.staged, "sealed the final page after failed attention");
            count += 1;
            Ok(())
        }, || anyhow::bail!("attention failed")).is_err());
        assert_eq!(count, 1);
        Ok(())
    }

    #[test]
    fn commit_uses_only_completed_pages_and_checks_destinations() -> Result<()> {
        use crate::shared::bms_seal::commit_seals;
        assert!(commit_seals(2, &[4, 7], 64, 125, 127)?.is_empty());
        let mut seals = commit_seals(2, &[4, 7], 64, 125, 128)?;
        seals.extend(commit_seals(0, &[3], 64, 63, 64)?);
        assert_eq!(commit_list(&seals, 3, 8)?, [2i32, 0, 7, 3].map(i32::to_le_bytes).concat());
        assert!(commit_list(&seals, 2, 8).is_err());
        assert!(commit_list(&seals, 3, 7).is_err());
        let large = BmsSeal { unit: i32::MAX as u32 + 1, ..seals[1] };
        let error = commit_list(&[seals[0], large], 3, large.unit as usize + 1).unwrap_err();
        assert!(error.to_string().contains("seal 1 page 2147483648 exceeds i32"));
        for bad in [BmsSeal { slot: 2, ..seals[1] }, BmsSeal { unit: 7, ..seals[1] },
            BmsSeal { start: 0, ..seals[1] }, BmsSeal { row: 1, ..seals[1] }] {
            assert!(commit_list(&[seals[0], bad], 3, 8).is_err());
        }
        Ok(())
    }

    // Consume each solved owner once, including its coordinator location. Checking
    // BmsCharges directly would miss a recipe that supplied the wrong launch span.
    fn check_owners(bank: Option<&Bank<'_>>, planned: &mut Vec<p::Allocation>) -> Result<()> {
        if let Some(bank) = bank {
            for allocation in [&bank.staging, &bank.list, &bank.launch, &bank.tables] {
                let tag = allocation.tag().context("missing Ling BMS ledger tag")?;
                let index = planned.iter().position(|a| a.id == tag.owner)
                    .with_context(|| format!("unplanned or duplicate Ling BMS owner {}", tag.owner))?;
                let owner = planned.swap_remove(index);
                let backing = allocation.backing_buffer();
                assert_eq!(owner.location, p::Location::coordinator(u8::try_from(backing.device_id)?), "{}", tag.owner);
                assert_eq!(owner.bytes, backing.bytes as u64, "{}", tag.owner);
            }
        }
        Ok(())
    }

    #[test]
    fn bms_owners_match_placement_for_interleaved_targets_and_serial_nextn() -> Result<()> {
        use cuteafd_loader_ling3::plan::families::ling3::tests::staging_case;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        for rank in 0..2 { fixture.configure_memory(&library, rank, 95 << 30)?; }
        for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8, MlaKvLayout::Fp8] {
            for (ranks, unit_rows) in [(1, 64), (1, 2752), (2, 64), (2, 2752)] {
                let mtp = ranks == 1;
                let prefill = p::PrefillShape { rows: unit_rows as u64, waves: 3 };
                let (cfg, plan) = staging_case(ranks, record, prefill, mtp)?;
                let context = usize::try_from(plan.served_context())?;
                let pool = usize::try_from(plan.pool_tokens / PAGE_ROWS)?;
                let mut planned: Vec<_> = plan.facts.allocations.into_iter().filter(|a| a.id.contains(".bms.")).collect();
                assert_eq!(planned.is_empty(), !record.is_bms());
                let shape = Shape { bms_restore: None, unit_rows, waves: 3, slots: 16, context, decode_rows: 64,
                    record, mtp: if mtp { 3 } else { 0 }, host_prefix_bytes: 0, kda_state: KdaState::F32, rope: None };
                let device = |rank| Device { library: &library, id: rank as i32 };
                for rank in 0..ranks {
                    let pages = PageLayout::new(&cfg, rank, ranks, record, pool)?;
                    let target = pages.allocate(rank, device(rank), shape, 0)?;
                    check_owners(target.bms.as_ref(), &mut planned)?;
                }
                if mtp {
                    // Exercise the private allocation path only. Public BMS + NextN stays refused.
                    let stream = Rc::new(Stream::new(device(0))?);
                    let draft = MtpPages::allocate(&cfg, record, pool, shape.slots, context, shape.decode_rows, stream)?;
                    check_owners(draft.bms.as_ref(), &mut planned)?;
                }
                assert!(planned.is_empty(), "unused Ling BMS owners: {planned:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn bms_bindings_cover_the_full_uneven_layer_split_and_serial_nextn() -> Result<()> {
        let cfg = config();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        for rank in 0..2 { fixture.configure_memory(&library, rank, 95 << 30)?; }
        for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8, MlaKvLayout::Fp8] {
            for unit_rows in [64, 2752] {
                let shape = Shape { bms_restore: None, unit_rows, waves: 3, slots: 16, context: 4096, decode_rows: 64,
                    record, mtp: 0, host_prefix_bytes: 0, kda_state: KdaState::F32, rope: None };
                for rank in 0..2 {
                    let device = Device { library: &library, id: rank as i32 };
                    let pages = PageLayout::new(&cfg, rank, 2, record, 64)?;
                    let target = pages.allocate(rank, device, shape, 0)?;
                    let layers = MlaPages::new(&cfg, rank, 2, record).layers;
                    assert_eq!(target.bms.is_some(), record.is_bms());
                    if !record.is_bms() { continue; }
                    let first = pages.owned_layers().next().unwrap();
                    let last = pages.owned_layers().last().unwrap();
                    let decode = target.bms_binding(first, None)?;
                    assert_eq!((decode.staging_slots.bytes, decode.launch_stride), (64 * 4, 0));
                    let tail = decode.staged_rows(15, 126, 2)?;
                    assert_eq!(tail.bytes, 2 * 512 * 2);
                    assert_eq!(tail.ptr as usize + tail.bytes, decode.staging.ptr as usize + decode.staging.bytes);
                    assert!(decode.staged_rows(15, 126, 3).is_err());
                    assert!(decode.staged_rows(16, 0, 1).is_err());
                    let base = target.bms_binding(last, Some(0))?;
                    assert_eq!(base.staging.ptr as usize - decode.staging.ptr as usize,
                        (layers as usize - 1) * 16 * 64 * 512 * 2);
                    assert_eq!(base.staging.bytes, base.slots * base.slot_stride as usize * 2);
                    for wave in 0..3 {
                        let bound = target.bms_binding(last, Some(wave))?;
                        assert_eq!(bound.launch_rows.bytes, unit_rows * 512 * 2);
                        assert_eq!(bound.launch_rows.ptr as usize - base.launch_rows.ptr as usize, wave * unit_rows * 512 * 2);
                        assert_eq!(bound.staging_slots.bytes, unit_rows * 4);
                        assert_eq!(bound.staging_slots.ptr as usize - decode.staging_slots.ptr as usize, (64 + wave * unit_rows) * 4);
                    }
                    assert!(target.bms_binding(last, Some(3)).is_err());
                    assert!(target.bms_binding(0, None).is_err());
                }
            }
            let device = Device { library: &library, id: 0 };
            let stream = Rc::new(Stream::new(device)?);
            if record.is_bms() {
                assert!(MtpPages::new(&cfg, record, 1024, 16, 4096, 64, Rc::clone(&stream)).is_err());
            }
            let draft = MtpPages::allocate(&cfg, record, 1024, 16, 4096, 64, stream)?;
            assert_eq!(draft.bms.is_some(), record.is_bms());
            if record.is_bms() {
                let step = draft.bms_binding(true)?;
                assert_eq!((step.launch_rows.bytes, step.staging_slots.bytes), (64 * 512 * 2, 64 * 4));
                assert_eq!(draft.bms_binding(false)?.launch_stride, 0);
                assert!(draft.bms.as_ref().unwrap().bind(0, Some(1)).is_err());
            }
        }
        Ok(())
    }
}
