//! Device owners and commit lists for Ling MLA block-mean subtraction.
//! Prefill sealing and prefix restore still gate public launches.
use crate::shared::{bms_seal::{BmsSeal, FROM_STAGING}, memory::{device::{Allocation, Device}, BmsOwner, Tag}, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::{ling3::{RankNormPackBatch, RankNormPackBmsBatch}, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_placement::placement::bms::BmsCharges;

use super::scheduler::Shape;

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

impl Binding {
    /// Only the rejected suffix of this verify. The next proposal starts
    /// writing at this same row and a seal reads only a full committed page.
    pub(super) fn rejected(&self, slot: usize, start: usize, rows: usize) -> Result<Buffer> {
        let first = start % KV_BMS_SEAL_ROWS;
        ensure!(slot < self.slots && rows > 0 && rows <= KV_BMS_SEAL_ROWS - first,
            "Ling rejected rows outside their staged page");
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
    use cuteafd_loader_ling3::families::ling3::cache::{KdaState, MlaPages};
    use std::{collections::BTreeMap, rc::Rc};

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

    fn check(bank: Option<&Bank<'_>>, prefix: &str, record: MlaKvLayout, layers: u64, span: u64) -> Result<()> {
        let expected = BmsCharges::owners_for(record, layers, 16, 64, span)?.into_iter()
            .map(|(name, bytes)| (format!("{prefix}.bms.{name}"), bytes)).collect::<BTreeMap<_, _>>();
        let mut actual = BTreeMap::new();
        if let Some(bank) = bank {
            for allocation in [&bank.staging, &bank.list, &bank.launch, &bank.tables] {
                let tag = allocation.tag().context("missing Ling BMS ledger tag")?;
                assert!(actual.insert(tag.owner.to_owned(), allocation.buffer.bytes as u64).is_none());
            }
        }
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn bms_owners_match_placement_for_interleaved_targets_and_serial_nextn() -> Result<()> {
        let cfg = config();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        for rank in 0..2 { fixture.configure_memory(&library, rank, 95 << 30)?; }
        for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8, MlaKvLayout::Fp8] {
            for unit_rows in [64, 2752] {
                let shape = Shape { unit_rows, waves: 3, slots: 16, context: 4096, decode_rows: 64,
                    record, mtp: 0, host_prefix_bytes: 0, kda_state: KdaState::F32, rope: None };
                for rank in 0..2 {
                    let device = Device { library: &library, id: rank as i32 };
                    let pages = PageLayout::new(&cfg, rank, 2, record, 64)?;
                    let target = pages.allocate(rank, device, shape)?;
                    let layers = MlaPages::new(&cfg, rank, 2, record).layers;
                    check(target.bms.as_ref(), &format!("ling3.r{rank}"), record, layers, (3 * unit_rows) as u64)?;
                    if !record.is_bms() { continue; }
                    let first = pages.owned_layers().next().unwrap();
                    let last = pages.owned_layers().last().unwrap();
                    let decode = target.bms_binding(first, None)?;
                    assert_eq!((decode.staging_slots.bytes, decode.launch_stride), (64 * 4, 0));
                    let tail = decode.rejected(15, 126, 2)?;
                    assert_eq!(tail.bytes, 2 * 512 * 2);
                    assert_eq!(tail.ptr as usize + tail.bytes, decode.staging.ptr as usize + decode.staging.bytes);
                    assert!(decode.rejected(15, 126, 3).is_err());
                    assert!(decode.rejected(16, 0, 1).is_err());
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
            check(draft.bms.as_ref(), "ling3.mtp", record, 1, 64)?;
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
