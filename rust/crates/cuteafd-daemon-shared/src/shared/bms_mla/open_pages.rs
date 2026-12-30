//! What a card keeps beside its MLA banks for BMS records (`i4m`, `i4m:i8`) if it has whole layers and its record writers take
//! the open page themselves (GLM-5.4, Ling-3.3). While a page of 64 rows is still filling up, its rows also lie next to the
//! banks in BF16, by request slot and bank. Once it is full, a seal launch turns them into the records that stay, with a
//! header per quarter of the page.
//!
//! No graphs, one prefill unit at a time, and no step crosses the end of a page.
use super::{bms::{launch_seals, staging_slots, Member}, bms_state::allocate};
use crate::shared::{
    bms_kernels::{bind_mla, staging_slot_stride, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer, SealPages},
    bms_seal::{seal_commits, BmsSeal, PrefillSealer},
    memory::{device::{Allocation, Device}, owners::Owner, BmsOwner},
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, BmsPageLayout, BmsStaging, MlaSealOwner, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_OWNER,
    KV_BMS_STAGING_SLOTS_OWNER};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_placement::placement::bms::BmsCharges;
use std::{ffi::c_void, ops::Range, rc::Rc};

/// The BF16 rows of every request's open pages, by slot and bank. The prefix cache copies them, too.
#[derive(Clone)]
pub struct OpenPages<'a> {
    family: &'static str,
    pub staging: BmsStaging,
    rows: Rc<Allocation<'a>>,
}

impl<'a> OpenPages<'a> {
    /// Retain the storage when registering ranges for host prefix copies.
    pub fn allocation(&self) -> &Rc<Allocation<'a>> { &self.rows }

    /// Allocates an open-page BF16 staging buffer for `staging` on `device` without binding live
    /// seal programs (also used by `CardPages::new` and CPU fixture tests).
    pub fn allocate(device: Device<'a>, family: &'static str, staging: BmsStaging) -> Result<Self> {
        Ok(Self {
            family,
            staging,
            rows: Rc::new(allocate(device, BmsOwner::OpenPages, staging.bytes()?)?),
        })
    }

    /// Of `bank` in the first slot, up to the end: the programs step from slot to slot.
    pub fn bank(&self, bank: usize) -> Result<Buffer> {
        let offset = self.staging.offset(0, bank).with_context(|| format!("{} has no open page of bank {bank}", self.family))?;
        view(self.rows.buffer, offset, self.rows.buffer.bytes - offset)
    }

    pub fn segment(&self) -> BmsMarkSegment { self.staging.mark_segment() }

    /// All banks of `slot`, laid out as in a snapshot.
    pub fn slot(&self, slot: usize) -> Result<Buffer> {
        let offset = self.staging.offset(slot, 0).with_context(|| format!("{} has no open pages of slot {slot}", self.family))?;
        view(self.rows.buffer, offset, self.segment().bytes())
    }
}

/// The parts of a page that its first `rows` rows take, as offsets in the page and bytes: their records, and behind all
/// records the page's headers, which its first row clears and its last one fills.
pub fn page_parts(page: BmsPageLayout, rows: usize) -> [(usize, usize); 2] {
    [(0, rows * page.record), (page.header_offset(0), page.stride() - page.header_offset(0))]
}

/// A sequence in a prefill unit: its pages, its rows in the unit, and where the call ends.
pub struct Part<'p> {
    pub slot: usize,
    pub pages: &'p [u32],
    pub rows: Range<usize>,
    pub end: usize,
}

/// The slot of the open page for every row of a unit, -1 for the rows of pages that are complete at once.
pub fn unit_slots(parts: &[Part<'_>]) -> Result<Vec<i32>> {
    staging_slots(parts.iter().map(|part| (part.slot, part.rows.clone(), Some(part.end))))
}

/// The seals of a unit. `pages` are the pool pages of `pool_rows` rows of the n-th part, which a family may have several of.
pub fn unit_seals<'p>(parts: &[Part<'_>], pool_rows: usize, pages: impl Fn(usize) -> &'p [u32]) -> Result<PrefillSealer> {
    let mut first = 0;
    let members = parts.iter().enumerate().map(|(n, part)| {
        let first_row = first;
        first += part.rows.len();
        Member { slot: part.slot, pages: pages(n), unit: part.rows.clone(), end: part.end, first_row }
    }).collect::<Vec<_>>();
    launch_seals(&members, pool_rows)
}

/// What [`CardPages`] are made for.
pub struct Setup<'s> {
    /// For errors, and as the plan's owners begin.
    pub family: &'static str,
    pub id: &'static str,
    /// The writer of open pages, which is bound to be checked, and the two seals.
    pub names: &'s [String; 3],
    pub owner: MlaSealOwner,
    /// Bytes of a page in the banks.
    pub page_bytes: usize,
    /// Rows of the pages that a seal names, whole pages of 64.
    pub pool_rows: usize,
    pub sequences: usize,
    pub decode_rows: usize,
    pub unit_rows: usize,
}

/// The seal programs of one card and what they and the writers need besides the banks.
pub struct CardPages<'a> {
    /// First, as they hold addresses of the others.
    sealers: Vec<ProgramSealer<'a>>,
    pub open: OpenPages<'a>,
    pub launch_rows: Allocation<'a>,
    /// By sealer, with the plan's names.
    lists: Vec<(&'static str, Allocation<'a>)>,
    /// For a decode step's rows, then for a unit's.
    slots: Allocation<'a>,
    decode_rows: usize,
    id: &'static str,
}

impl<'a> CardPages<'a> {
    /// `banks` are the records that are sealed together, under the plan's name of their list. The open pages have the banks in
    /// this order. The seals run on `stream`, as everything that reads or writes the banks does.
    ///
    /// # Safety
    /// `stream` and the banks belong to `device` and outlive this, and `stream` is drained before any of it is freed. Nobody
    /// else writes the banks' open pages.
    pub unsafe fn new(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, setup: &Setup<'_>, banks: Vec<(&'static str, Vec<Buffer>)>)
        -> Result<Self> {
        let &Setup { family, id, names, owner, page_bytes, pool_rows, sequences, decode_rows, unit_rows } = setup;
        ensure!(owner.page().stride() == page_bytes, "{family}'s seals write pages of {} bytes, the cache has {page_bytes}", owner.page().stride());
        let count = banks.iter().map(|(_, banks)| banks.len()).sum::<usize>();
        let charges = BmsCharges::new(count as u64, sequences as u64, decode_rows as u64, unit_rows as u64).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let owned = charges.owners().map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let bytes = |name| owned.iter().find(|(owner, _)| *owner == name).map(|&(_, bytes)| bytes).with_context(|| format!("no size for {name}"));
        let planned_staging = bytes(KV_BMS_STAGING_OWNER)?;
        let staging_bytes = charges.staging.bytes()?;
        ensure!(
            staging_bytes == planned_staging,
            "{family}'s open pages staging is {staging_bytes} bytes, plan charged {planned_staging} for {KV_BMS_STAGING_OWNER}",
        );
        let open = OpenPages::allocate(device, family, charges.staging)?;
        ensure!(
            u64::try_from(open.rows.buffer.bytes)? == planned_staging,
            "{family}'s open pages allocated {} bytes, plan charged {planned_staging} for {KV_BMS_STAGING_OWNER}",
            open.rows.buffer.bytes,
        );
        let launch_rows = allocate(device, BmsOwner::LaunchRows, bytes(KV_BMS_LAUNCH_ROWS_OWNER)?)?;
        let (mut sealers, mut lists, mut first) = (Vec::new(), Vec::new(), 0);
        for (name, banks) in banks {
            let list = allocate(device, BmsOwner::SealList, bytes(KV_BMS_SEAL_LIST_OWNER)?)?;
            let layers = banks.iter().enumerate().map(|(n, &bank)| Ok(Some(MlaSealLayer { staging: open.bank(first + n)?.ptr, rows: launch_rows.buffer.ptr, bank })))
                .collect::<Result<Vec<_>>>()?;
            first += banks.len();
            // The writers of the records have the open pages built in, so the separate one is only checked.
            let MlaPrograms { seals, .. } = bind_mla(device, programs, names, owner, unit_rows)?;
            // SAFETY: the caller's contract; the rest is memory of `device` that lives as long as the sealers.
            let rank = unsafe { RankSealer::mla(device, stream, seals, list.buffer, staging_slot_stride(open.staging)?, layers, SealPages::Whole { pool_rows })? };
            sealers.push(ProgramSealer::new(vec![rank.with_launch_rows(charges.launch.rows)?]));
            lists.push((name, list));
        }
        let slots = allocate(device, BmsOwner::StagingSlots, bytes(KV_BMS_STAGING_SLOTS_OWNER)?)?;
        let out = Self { sealers, open, launch_rows, lists, slots, decode_rows, id };
        for decode in [true, false] {
            let table = out.slots(decode)?;
            // SAFETY: a live buffer of this device, which only this stream uses.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(table, stream) })?;
        }
        Ok(out)
    }

    /// The table of a decode step or of a prefill unit.
    pub fn slots(&self, decode: bool) -> Result<Buffer> {
        let split = self.decode_rows * 4;
        if decode { view(self.slots.buffer, 0, split) } else { view(self.slots.buffer, split, self.slots.buffer.bytes - split) }
    }

    /// The serial draft pass borrows the target list on the same stream.
    pub fn seal_list(&self, list: usize) -> Result<Buffer> {
        self.lists.get(list).map(|(_, allocation)| allocation.buffer).with_context(|| format!("no seal list {list}"))
    }

    fn sealer(&self, list: usize) -> Result<&ProgramSealer<'a>> { self.sealers.get(list).with_context(|| format!("no seal list {list}")) }

    /// In front of the attention over the `bank`-th of a list's banks the unit's full pages, or `after` it the page that ends the call.
    pub fn seal(&self, list: usize, bank: usize, seals: &PrefillSealer, after: bool) -> Result<()> {
        let sealer = self.sealer(list)?;
        if after { seals.after_attention(sealer, bank) } else { seals.before_attention(sealer, bank) }
    }

    /// The pages that accepted rows have completed, in all banks of a list.
    pub fn seal_committed(&self, list: usize, seals: &[BmsSeal]) -> Result<()> { seal_commits(self.sealer(list)?, seals) }

    /// By the names of the plan. The pinned copies of lists and tables are asked for with `pinned`.
    pub fn owners(&self, gpu: usize, pinned: impl Fn(String, Buffer) -> Result<Owner>) -> Result<Vec<Owner>> {
        let id = |name: &str| format!("{}.bms.{gpu}.{}", self.id, name.replace(' ', "_"));
        let mut out = vec![Owner::device(id(KV_BMS_STAGING_OWNER), self.open.rows.buffer),
            Owner::device(id(KV_BMS_LAUNCH_ROWS_OWNER), self.launch_rows.buffer), Owner::device(id(KV_BMS_STAGING_SLOTS_OWNER), self.slots.buffer)];
        for (name, list) in &self.lists {
            out.push(Owner::device(id(name), list.buffer));
            out.push(pinned(id(&format!("{name}.upload")), list.buffer)?);
        }
        for (name, decode) in [("slots.decode.upload", true), ("slots.prefill.upload", false)] { out.push(pinned(id(name), self.slots(decode)?)?); }
        Ok(out)
    }

    /// What tests fill with other values.
    #[cfg(any(test, feature = "test-support"))]
    pub fn buffers(&self) -> [Buffer; 2] { [self.open.rows.buffer, self.launch_rows.buffer] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::FROM_STAGING;

    /// The records of the first rows and all four headers: together the whole page once it is full, and nothing twice.
    #[test]
    fn a_page_is_its_rows_and_its_headers() {
        for (record, stride) in [(416, 27_712), (352, 23_616)] {
            let owner = [cuteafd_core::MlaKvLayout::I4m, cuteafd_core::MlaKvLayout::I4mRopeI8].into_iter().filter_map(|kv| MlaSealOwner::new(kv, true))
                .find(|owner| owner.page().record == record).unwrap();
            let page = owner.page();
            assert_eq!(page_parts(page, 64), [(0, 64 * record), (64 * record, stride - 64 * record)]);
            assert_eq!(page_parts(page, 5), [(0, 5 * record), (64 * record, 4 * 272)]);
        }
    }

    /// The same rows on pool pages of 64 rows and of 256: the same page of a bank, whichever way a seal names it.
    #[test]
    fn a_unit_seals_the_same_pages_in_pools_of_64_and_256_rows() {
        let (small, large) = ((8..12).chain(20..24).collect::<Vec<u32>>(), [2, 5]);
        let parts = |pages| [Part { slot: 3, pages, rows: 100..128, end: 128 }];
        for parts in [parts(&small[..]), [Part { slot: 3, pages: &small, rows: 128..500, end: 500 }], [Part { slot: 3, pages: &small, rows: 128..512, end: 512 }]] {
            let place = |seals: PrefillSealer, pool_rows: usize| seals.lists().map(|list| list.iter().map(|seal|
                (seal.slot, SealPages::Whole { pool_rows }.page(seal).unwrap().unwrap(), seal.start)).collect::<Vec<_>>());
            let (by_page, by_unit) = (unit_seals(&parts, 64, |_| &small[..]).unwrap(), unit_seals(&parts, 256, |_| &large[..]).unwrap());
            assert_eq!(place(by_page, 64), place(by_unit, 256));
        }
        // Rows 100 to 127 complete a page that is sealed from the open rows. Of 128 to 499 five pages are complete at once.
        let seals = unit_seals(&parts(&small), 64, |_| &small[..]).unwrap();
        assert_eq!(seals.lists().map(|list| list.iter().map(|seal| (seal.unit, seal.start)).collect::<Vec<_>>()), [vec![], vec![(9, FROM_STAGING)]]);
        let part = [Part { slot: 3, pages: &small, rows: 128..500, end: 500 }];
        let slots = unit_slots(&part).unwrap();
        assert!(slots.len() == 372 && slots[..320].iter().all(|&slot| slot == -1) && slots[320..].iter().all(|&slot| slot == 3));
    }

    /// The second sequence of a unit reads its launch rows behind those of the first.
    #[test]
    fn packed_sequences_seal_from_their_own_rows() {
        let parts = [Part { slot: 0, pages: &[4, 5], rows: 0..70, end: 70 }, Part { slot: 2, pages: &[7, 8, 9], rows: 0..130, end: 130 }];
        let seals = unit_seals(&parts, 64, |n| parts[n].pages).unwrap();
        assert_eq!(seals.lists().map(|list| list.iter().map(|seal| (seal.slot, seal.unit, seal.start)).collect::<Vec<_>>()),
            [vec![(0, 4, 0), (2, 7, 70), (2, 8, 134)], vec![]]);
    }
}
