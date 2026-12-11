//! Family-local lifecycle preparation for Small head TP1/TP2 and Mini TP1.
//! No activation: the loader's direct layouts and launch gate still refuse
//! BMS. This rank owner is constructed only after admission is wired.
use crate::shared::{
    bms_kernels::{bind_seals, copy_open_page, seal_names, staging_slot_stride, ProgramSealer,
        RankSealer, SealLayer, SealOwner},
    bms_seal::{commit_seals, seal_commits, BmsPageSealer, BmsSeal, PrefillSealer},
    memory::{device::{Allocation, Stream}, BmsOwner, Tag},
    prefix::{view, PrefixCopies},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefill_stages, prefill_unit_end, GqaBmsKvLayout};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader::families::inkling2::{bms::BmsOwners,bms_admission::RankCandidate};
pub(crate) use cuteafd_loader::families::inkling2::bms_admission::GLOBAL_VISITS;
use std::{collections::BTreeSet, ops::Range, rc::Rc};

fn global_index(layer: usize) -> Result<usize> {
    GLOBAL_VISITS.iter().position(|&visit| visit == layer).context("Inkling BMS requested for local cache visit")
}

/// Every row/pool is the caller's admitted geometry. Per-rank storage owns
/// the three named BMS allocations; the cache bank owns the global page pools.
pub(crate) struct RankBms<'a> {
    // The bound sealer must drop before its stream and dependent storage.
    sealer: ProgramSealer<'a>,
    stream: Rc<Stream<'a>>,
    pub plan: BmsOwners,
    staging: Allocation<'a>,
    rows: Allocation<'a>,
    list: Allocation<'a>,
    rank: u8,
    owner_ids: [String;3],
    upload_id: String,
    base_mark_bytes: usize,
    mark_bytes: usize,
}

/// Rejected verify rows never cross the open page or erase a completing seal.
pub(crate) fn rejected_staging_rows(start: usize, submitted: usize, kept: usize)
    -> Result<Option<Range<usize>>> {
    ensure!(submitted > 0 && kept <= submitted, "invalid BMS accepted row count");
    let end = start.checked_add(submitted).context("BMS submitted frontier overflow")?;
    ensure!(start / 64 == (end - 1) / 64, "BMS verify crosses page");
    if kept == submitted { return Ok(None); }
    let kept_end = start + kept;
    ensure!(cuteafd_core::committed_seals(start, kept_end).is_empty(),
        "rejected BMS tail would overwrite a completed page");
    Ok(Some(kept_end % 64..(end - 1) % 64 + 1))
}

impl<'a> RankBms<'a> {
    /// Construct for the exact admitted rank and bind the approved shared
    /// owner-driven sealer. Callers charge these three owners before allocation.
    ///
    /// # Safety
    /// All eight pools belong to the rank's cache bank, have the native
    /// page stride and outlive this owner and all queued uses. No unrelated
    /// producer or copy can mutate these pools while the sealed writes run.
    pub unsafe fn allocate_and_bind(programs: &Programs<'a>, stream: Rc<Stream<'a>>,
        candidate: &RankCandidate, pools: &[(usize, Buffer)]) -> Result<Self> {
        let device = stream.device;
        ensure!(std::ptr::eq(device.library,programs.library()),"Inkling BMS stream/program library differs");
        let plan = candidate.bms;
        let (mini,parts,layout,pool_pages) = (candidate.mini,candidate.parts,candidate.layout,candidate.shape.pool_pages);
        let expected = cuteafd_ffi::inkling2::records::BmsGeometry::new(mini, parts, layout)?;
        ensure!(expected == plan.geometry && plan.staging.layers == GLOBAL_VISITS.len()
            && plan.staging.channels == expected.channels && plan.staging.slots == candidate.shape.sequences
            && plan.launch_rows.channels == expected.channels && plan.launch_rows.rows == candidate.shape.prefill_rows
            && plan.seal_list.entries == cuteafd_core::BmsSealList::new(plan.staging.slots,plan.launch_rows.rows)?.entries
            && plan.mark().extend(candidate.base_mark_bytes) == Some((candidate.mark_offset,candidate.mark_bytes)),
            "Inkling BMS rank plan geometry differs");
        ensure!(pools.len() == GLOBAL_VISITS.len() && pools.iter().map(|(visit,_)| *visit).eq(GLOBAL_VISITS),
            "Inkling BMS requires eight global cache visits in order");
        let pool_bytes = expected.page.stride().checked_mul(pool_pages).context("Inkling BMS pool extent overflow")?;
        ensure!(pool_pages > 0 && pool_pages <= i32::MAX as usize && pools.iter().all(|(_,b)|
            b.bytes == pool_bytes && b.device_id == device.id && b.flags == 0 && !b.ptr.is_null() && b.ptr as usize % 16 == 0),
            "Inkling BMS physical pool extent/device differs");
        for (visit,pool) in pools {
            let id = format!("{}.kv.{visit}.{}.records",candidate.family(),candidate.rank);
            let planned = candidate.owner(&id)?;
            ensure!(planned.location == candidate.location() && planned.bytes == pool.bytes as u64,
                "Inkling BMS cache pool {id} differs from its admitted raw payload");
        }
        let owner = SealOwner::Rows { layout, kv_heads: expected.kv_heads, k_dim:128, v_dim:128 };
        ensure!(owner.geometry().page == expected.page && owner.channels() == expected.channels,
            "Inkling BMS rank seal owner differs");
        let prefix = if mini { "inkling2_mini" } else { "inkling2" };
        let suffix = format!("{}{}",layout.program_suffix(),if parts == 2 {"_tp2"} else {""});
        let bound = bind_seals(device,programs,prefix,&suffix,owner)?;
        let owner_ids = candidate.bms_owner_ids();
        let alloc = |index:usize,bms:BmsOwner,bytes:u64,tag:&'static str| -> Result<Allocation<'a>> {
            let owner = candidate.owner(&owner_ids[index])?;
            ensure!(owner.location == candidate.location() && owner.bytes == bytes,
                "Inkling BMS owner {} differs from candidate payload",owner.id);
            let name = bms.name();
            let allocation = Allocation::bms(device,bms,usize::try_from(bytes)?,Tag::kv(tag))?;
            let observed = cuteafd_ffi::memory_ledger::snapshot()
                .by_owner(cuteafd_ffi::memory_ledger::Space::Device,device.id)
                .get(name).copied().unwrap_or(0) as u64;
            ensure!(allocation.buffer.bytes as u64 == bytes && observed == bytes,
                "Inkling BMS owner {} allocated {} B, ledger {observed} B, planned {bytes} B",
                owner.id,allocation.buffer.bytes);
            Ok(allocation)
        };
        let staging = alloc(0,BmsOwner::OpenPages,plan.staging.bytes()?,"inkling/kv-bms-staging")?;
        let rows = alloc(1,BmsOwner::LaunchRows,plan.launch_rows.bytes()?,"inkling/kv-bms-launch-rows")?;
        let list = alloc(2,BmsOwner::SealList,plan.seal_list.bytes()?,"inkling/kv-bms-seal-list")?;
        let mut layers: Vec<Option<SealLayer>> = (0..48).map(|_| None).collect();
        for (index,&(visit,pool)) in pools.iter().enumerate() {
            let span = plan.layer_staging(index)?;
            layers[visit] = Some(SealLayer { staging: view(staging.buffer,span.start,span.len())?.ptr,
                rows: rows.buffer.ptr,pools:vec![pool] });
        }
        // SAFETY: the caller retains the pools; this owner retains the
        // stream, list, packed launch rows and every layer's staging slices.
        // All buffers and bound programs are on device with checked extents.
        let rank = unsafe { RankSealer::new(device,stream.raw,bound,list.buffer,
            staging_slot_stride(plan.staging)?,layers)? };
        // The shared sealer's ordered reservation owns a native pinned
        // mirror. Observe its payload; do not allocate or charge it twice.
        let upload_id = candidate.seal_upload_id();
        let upload = device.library.ordered_h2d_staging_buffer(list.buffer,stream.raw)?
            .context("Inkling BMS seal-list pinned mirror missing")?;
        let planned = candidate.owner(&upload_id)?;
        ensure!(planned.location == cuteafd_loader::placement::planner::Location::PINNED
            && planned.bytes == upload.bytes as u64 && upload.bytes == list.buffer.bytes,
            "Inkling BMS seal-list pinned mirror differs from planned payload");
        Ok(Self {sealer:ProgramSealer::new(vec![rank]),stream,plan,staging,rows,list,
            rank:candidate.rank,owner_ids,upload_id,base_mark_bytes:candidate.base_mark_bytes,mark_bytes:candidate.mark_bytes})
    }

    /// Inventory only this owner's independent allocations. The cache
    /// bank retains the global pools and mark arena, units retain metadata,
    /// and the native library owns the ordered seal-list pinned mirror.
    /// Callers must not also enumerate generic ordered uploads for this list.
    pub fn inventory(&self,inventory:&mut crate::shared::memory::receipts::Inventory<'_>)->Result<()> {
        let location = inventory.location(self.stream.device.id)?;
        ensure!(location == cuteafd_loader::placement::planner::Location::coordinator(self.rank),
            "Inkling BMS candidate rank differs from observed device");
        for (id,allocation) in self.owner_ids.iter().zip([&self.staging,&self.rows,&self.list]) {
            allocation.inventory(inventory,id)?;
        }
        let upload = self.stream.device.library.ordered_h2d_staging_buffer(self.list.buffer,self.stream.raw)?
            .context("Inkling BMS seal-list pinned mirror missing from inventory")?;
        ensure!(upload.bytes == self.list.buffer.bytes,"Inkling BMS seal-list pinned extent changed");
        inventory.pinned(&self.upload_id,upload)?;
        Ok(())
    }

    pub fn device_buffers(&self)->[Buffer;3] { [self.staging.buffer,self.rows.buffer,self.list.buffer] }
    pub fn require_stream(&self,stream:&Stream<'_>)->Result<()> {
        ensure!(stream.raw==self.stream.raw && stream.device.id==self.stream.device.id
            && std::ptr::eq(stream.device.library,self.stream.device.library),
            "Inkling BMS launch rows belong to one ordered rank stream");
        Ok(())
    }

    /// Initial staging is fully zeroed once; reset_slot handles reuse.
    /// # Safety
    /// The copy fence joins the same rank's stream and retains this owner until drain.
    pub unsafe fn initialize(&self,copies:&PrefixCopies<'_>)->Result<()> {
        copies.ordered(0,|stream| {
            // SAFETY: same ordered staging lifetime as reset_slot, whole backing.
            unsafe { self.stream.device.library.cuda_zero_bytes_async(self.staging.buffer,self.staging.buffer.bytes,stream) }
        })
    }

    /// Global writer views for this logical cache visit, with the complete
    /// slot-strided staging extent (not one layer's contiguous 64 rows alone).
    pub fn writer_buffers(&self, layer: usize) -> Result<(Buffer,Buffer)> {
        let span = self.plan.layer_staging(global_index(layer)?)?;
        Ok((view(self.staging.buffer,span.start,span.len())?,self.rows.buffer))
    }

    pub fn sealer(&self) -> &dyn BmsPageSealer { &self.sealer }

    pub fn seal_commits(&self, seals: &[BmsSeal]) -> Result<()> {
        seal_commits(&self.sealer,seals)
    }

    /// Clear only the rejected BF16 rows, on the same stream as the writer.
    /// A full keep (including a page-completing keep) never touches staging.
    pub(crate) fn clear_rejected_tail(&self, slot: usize, start: usize, submitted: usize, kept: usize) -> Result<()> {
        let Some(rows) = rejected_staging_rows(start, submitted, kept)? else { return Ok(()) };
        let shape = self.plan.staging;
        let row_bytes = shape.layer_bytes()? / 64;
        self.stream.device.run(|| {
            for layer in 0..shape.layers {
                let offset = shape.offset(slot, layer).context("rejected BMS staging slot")?;
                let buffer = view(self.staging.buffer, offset + rows.start * row_bytes, rows.len() * row_bytes)?;
                // SAFETY: the verified request owns this disjoint rejected tail,
                // and prior writes and later seals are ordered on this stream.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(buffer, buffer.bytes, self.stream.raw)?; }
            }
            Ok(())
        })
    }

    /// # Safety
    /// `copies` fences this rank's registered readers and writers; it drains
    /// before the staging allocation is dropped.
    pub unsafe fn reset_slot(&self,copies:&PrefixCopies<'_>,seq:usize) -> Result<()> {
        let span = self.plan.staging_slot(seq)?;
        let slot = view(self.staging.buffer,span.start,span.len())?;
        copies.ordered(0, |stream| {
            // SAFETY: the rank's prefix copy stream fences all registered
            // arithmetic readers and the requested slot lies inside staging.
            unsafe { self.stream.device.library.cuda_zero_bytes_async(slot,slot.bytes,stream) }
        })
    }

    /// Capture exact staged rows into the mark suffix, zeroing stale rows in
    /// each layer, or restore the exact suffix into this request slot.
    /// The caller enforces len==committed==state_len at capture.
    ///
    /// # Safety
    /// `mark` is a live allocation on this rank until copies drains; the
    /// copy stream fences all readers/writers of this mark and staging.
    pub unsafe fn copy_mark(&self,copies:&PrefixCopies<'_>,seq:usize,mark:Buffer,len:usize,capture:bool) -> Result<()> {
        let layout = self.plan.mark();
        let offset = self.base_mark_bytes;
        ensure!(layout.extend(offset) == Some((offset,self.mark_bytes)) && mark.bytes == self.mark_bytes,
            "Inkling BMS mark extent differs from candidate layout");
        let range = self.plan.staging_slot(seq)?;
        let slot = view(self.staging.buffer,range.start,range.len())?;
        let segment = view(mark,offset,layout.bytes())?;
        // SAFETY: the caller retains the mark until drain; staging lives in
        // this owner. Both views are exact extents on the same cache rank.
        unsafe { copy_open_page(copies,self.stream.device.library,0,layout,slot,segment,len,capture) }
    }
}

/// Exact seal names for the rank geometry (including both TP2 suffixes).
pub(crate) fn seal_program_names(mini: bool,parts:usize,layout:GqaBmsKvLayout) -> Result<[String;2]> {
    cuteafd_ffi::inkling2::records::BmsGeometry::new(mini,parts,layout)?;
    let prefix = if mini {"inkling2_mini"} else {"inkling2"};
    Ok(seal_names(prefix,&format!("{}{}",layout.program_suffix(),if parts==2 {"_tp2"} else {""})))
}

/// BMS prefill launches cannot cross a resumed leading partial page. The
/// family eventually consumes these call-relative spans in its shared waves.
pub(crate) fn call_spans(start:usize,span:usize,unit_rows:usize) -> Result<Vec<Range<usize>>> {
    let end = start.checked_add(span).context("Inkling BMS call end overflow")?;
    ensure!(span > 0 && (64..=4096).contains(&unit_rows),"Inkling BMS prefill extent");
    let mut units = Vec::new();
    let mut first = start;
    while first < end {
        let last = prefill_unit_end(first,end,unit_rows)?;
        units.push(first-start..last-start);
        first = last;
    }
    Ok(units)
}

pub(crate) struct PrefillMember<'p> {
    pub slot: usize,
    pub pages: &'p [u32],
    pub positions: Range<usize>,
    pub call_end: usize,
}

pub(crate) struct PrefillLaunch {
    pub staging_slots: Vec<i32>,
    seals: PrefillSealer,
}

impl PrefillLaunch {
    /// Members occupy contiguous packed launch rows in order. Each slot
    /// contributes only one unit in a launch, so its persistent staging can
    /// never be overwritten by another page ahead of its seal.
    pub fn new(members:&[PrefillMember<'_>],slots:usize,capacity:usize,pool_pages:usize) -> Result<Self> {
        let mut seen = BTreeSet::new();
        let mut written_pages = BTreeSet::new();
        let mut staging_slots = Vec::new();
        let mut seals = PrefillSealer::default();
        for member in members {
            ensure!(member.slot < slots && seen.insert(member.slot),"Inkling BMS prefill repeats or exceeds request slots");
            ensure!(!member.positions.is_empty(), "Inkling BMS prefill member has no rows");
            for logical in member.positions.start/64..=(member.positions.end-1)/64 {
                let page = *member.pages.get(logical).context("Inkling BMS prefill missing physical page")?;
                ensure!((page as usize) < pool_pages && written_pages.insert(page),
                    "Inkling BMS prefill writes an aliased/out-of-range page");
            }
            let slot = i32::try_from(member.slot)?;
            let first = staging_slots.len();
            let last = first.checked_add(member.positions.len()).context("Inkling BMS packed rows overflow")?;
            ensure!(last <= capacity && last <= 4096,"Inkling BMS prefill packed extent");
            // Shared member validation rejects a mid-page straddling unit
            // and verifies every page to be sealed has a physical owner.
            seals.member(slot,member.pages,64,member.positions.clone(),member.call_end,first)?;
            staging_slots.extend(member.positions.clone().map(|p|
                if prefill_stages(p,&member.positions,member.call_end) {slot} else {-1}));
        }
        ensure!(!staging_slots.is_empty(),"Inkling BMS prefill has no rows");
        Ok(Self {staging_slots,seals})
    }

    /// Deliberate per-global-visit order, before the shared launch rows can
    /// be overwritten by another visit. Both closures enqueue on the rank's
    /// engine stream; the same sealer is used by commit.
    pub fn global_layer(&self,layer:usize,sealer:&dyn BmsPageSealer,
        writer:impl FnOnce()->Result<()>,attention:impl FnOnce()->Result<()>) -> Result<()> {
        global_index(layer)?;
        writer()?;
        self.seals.before_attention(sealer,layer)?;
        attention()?;
        self.seals.after_attention(sealer,layer)
    }
}

/// The actual shared units of a call, restricted to one issuing wave. The
/// schedule derives call ends from all submitted token spans and validates
/// leading partial/nonfinal page boundaries before any layer writes. It
/// refuses, rather than silently reshaping, incompatible existing units.
pub(crate) struct CallSchedule {
    ends:std::collections::BTreeMap<usize,usize>,
    decode:bool,
}
impl CallSchedule {
    pub fn new(units:&[crate::shared::prefill_pipeline::Unit],decode:bool,frontiers:&[usize])->Result<Self> {
        ensure!(!units.is_empty() && (!decode || units.len()==1),"Inkling BMS candidate call extent");
        let mut spans=std::collections::BTreeMap::<usize,Vec<Range<usize>>>::new();
        for unit in units {
            ensure!(unit.slot==0,"Inkling BMS rank has exactly one issuing wave");
            let members=if unit.segments.is_empty() {
                vec![crate::shared::prefill_pipeline::UnitSegment {sequence:unit.sequence,rows:0..unit.rows.len(),
                    tokens:unit.rows.clone(),prompt_end:false,snapshot:false,head:false}]
            } else {unit.segments.clone()};
            let mut first=0;
            let mut seen=BTreeSet::new();
            for member in members {
                ensure!(member.sequence<frontiers.len() && seen.insert(member.sequence) && member.rows.start==first
                    && member.rows.len()==member.tokens.len() && !member.rows.is_empty(),"Inkling BMS shared unit member extent");
                spans.entry(member.sequence).or_default().push(member.tokens);
                first=member.rows.end;
            }
            ensure!(first==unit.rows.len(),"Inkling BMS members do not cover packed unit");
        }
        let mut ends=std::collections::BTreeMap::new();
        for (sequence,ranges) in spans {
            ensure!(ranges.first().is_some_and(|first|first.start==frontiers[sequence])
                && ranges.windows(2).all(|pair|pair[0].end==pair[1].start),
                "Inkling BMS call has a token gap, overlap or wrong committed frontier");
            let end=ranges.last().context("Inkling BMS empty call")?.end;
            for range in ranges {
                if decode {
                    ensure!(range.start/64==(range.end-1)/64,"Inkling BMS verify crosses page");
                } else {cuteafd_core::prefill_seals(range,end)?;}
            }
            ends.insert(sequence,end);
        }
        Ok(Self {ends,decode})
    }
    pub fn end(&self,sequence:usize)->Result<Option<usize>> {
        let end=*self.ends.get(&sequence).context("Inkling BMS call sequence omitted")?;
        Ok((!self.decode).then_some(end))
    }
}

/// The exact CPU metadata of one prepared candidate unit. The ordered
/// layer hook revalidates these member/page mappings against the actual
/// UnitMetadata before any native write; no unprepared segment fallback.
pub(crate) struct LaunchMember<'p> {
    pub sequence: usize,
    pub rows: Range<usize>,
    pub metadata: &'p cuteafd_loader::families::inkling2::execution::UnitMetadata,
    /// Whole call end for prefill; None for decode/verify.
    pub call_end: Option<usize>,
}

#[derive(Debug,PartialEq,Eq)]
struct MemberKey {
    sequence: usize,
    rows: Range<usize>,
    positions: Range<usize>,
    pages: Vec<u32>,
}

fn member_keys(members:&[LaunchMember<'_>],slots:usize,capacity:usize,pool_pages:usize)->Result<Vec<MemberKey>> {
    let mut first=0;
    let mut result=Vec::with_capacity(members.len());
    let mut written=BTreeSet::new();
    for member in members {
        ensure!(member.sequence<slots && member.rows.start==first && !member.rows.is_empty()
            && member.rows.end<=capacity && member.metadata.positions.len()==member.rows.len()
            && member.metadata.global_slots.len()==member.rows.len(),"Inkling BMS packed metadata extent differs");
        let start=usize::try_from(member.metadata.positions[0])?;
        let end=start.checked_add(member.rows.len()).context("Inkling BMS member position overflow")?;
        ensure!(member.metadata.positions.iter().copied().eq((start..end).map(|p|p as i64)),
            "Inkling BMS member positions are not contiguous");
        let pages=member.metadata.page_table.iter().map(|&p|u32::try_from(p)).collect::<std::result::Result<Vec<_>,_>>()?;
        ensure!(pages.len()>=end.div_ceil(64) && pages.iter().all(|&p|(p as usize)<pool_pages)
            && pages.iter().copied().collect::<BTreeSet<_>>().len()==pages.len(),"Inkling BMS invalid page table");
        for page in start/64..=(end-1)/64 {
            ensure!(written.insert(pages[page]),"Inkling BMS packed members alias writable pages");
        }
        ensure!(member.metadata.global_slots.iter().copied().eq((start..end).map(|p|i64::from(pages[p/64])*64+(p%64) as i64)),
            "Inkling BMS physical slot table differs from pages");
        result.push(MemberKey {sequence:member.sequence,rows:member.rows.clone(),positions:start..end,pages});
        first=member.rows.end;
    }
    ensure!(first>0,"Inkling BMS prepared unit has no rows");
    Ok(result)
}

pub(crate) struct PreparedLaunch {
    keys:Vec<MemberKey>,
    slots:usize,
    capacity:usize,
    pool_pages:usize,
    prefill:Option<PrefillLaunch>,
    decode_slots:Vec<i32>,
}

impl PreparedLaunch {
    pub fn new(members:&[LaunchMember<'_>],slots:usize,capacity:usize,pool_pages:usize,decode:bool)->Result<Self> {
        let keys=member_keys(members,slots,capacity,pool_pages)?;
        ensure!(members.iter().all(|m|m.call_end.is_none()==decode),"Inkling BMS prepared launch mode differs");
        let (prefill,decode_slots)=if decode {
            (None,decode_staging_slots(&keys.iter().map(|m|(m.sequence,m.positions.clone())).collect::<Vec<_>>(),slots)?)
        } else {
            let plan=keys.iter().zip(members).map(|(key,member)|PrefillMember {
                slot:key.sequence,pages:&key.pages,positions:key.positions.clone(),call_end:member.call_end.expect("prefill end")
            }).collect::<Vec<_>>();
            (Some(PrefillLaunch::new(&plan,slots,capacity,pool_pages)?),Vec::new())
        };
        Ok(Self {keys,slots,capacity,pool_pages,prefill,decode_slots})
    }
    pub fn slots(&self)->&[i32] {self.prefill.as_ref().map_or(&self.decode_slots,|p|&p.staging_slots)}
    pub fn decode(&self)->bool {self.prefill.is_none()}
    pub fn validate(&self,members:&[LaunchMember<'_>],rows:usize,decode:bool,
        slots:usize,capacity:usize,pool_pages:usize)->Result<()> {
        ensure!(self.decode()==decode && self.slots().len()==rows
            && (self.slots,self.capacity,self.pool_pages)==(slots,capacity,pool_pages)
            && self.keys==member_keys(members,slots,capacity,pool_pages)?,
            "Inkling BMS prepared metadata does not match the actual layer unit");
        Ok(())
    }

    /// Candidate layer hook: always execute on the rank's sole issuing
    /// stream. Decode writes the open record but never seals here; accept
    /// commit or rewind remains responsible for the exact committed frontier.
    pub fn global_layer(&self,layer:usize,sealer:&dyn BmsPageSealer,
        writer:impl FnOnce()->Result<()>,attention:impl FnOnce()->Result<()>)->Result<()> {
        if let Some(prefill)=&self.prefill {prefill.global_layer(layer,sealer,writer,attention)}
        else {global_index(layer)?;writer()?;attention()}
    }
}

/// Decode/verify rows all stage, but cannot cross a 64-token page within a
/// request. Acceptance must seal only completed committed pages.
pub(crate) fn decode_staging_slots(members:&[(usize,Range<usize>)],slots:usize)->Result<Vec<i32>> {
    let mut seen = BTreeSet::new();
    let mut result = Vec::new();
    for (slot,positions) in members {
        ensure!(*slot < slots && seen.insert(*slot) && !positions.is_empty()
            && positions.start/64 == (positions.end-1)/64,
            "Inkling BMS decode unit crosses a page or repeats a slot");
        ensure!(result.len().checked_add(positions.len()).is_some_and(|r| r<=64),"Inkling BMS decode rows exceed 64");
        result.extend(std::iter::repeat_n(i32::try_from(*slot)?,positions.len()));
    }
    ensure!(!result.is_empty(),"Inkling BMS decode has no rows");
    Ok(result)
}

pub(crate) fn commit_list(slot:usize,pages:&[u32],before:usize,after:usize)->Result<Vec<BmsSeal>> {
    ensure!(after >= before && (after == before || before/64 == (after-1)/64),
        "Inkling BMS commit crosses a verify page");
    commit_seals(i32::try_from(slot)?,pages,64,before,after)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{RecordingSealer,SealSite,FROM_STAGING};

    #[test]
    fn inkling_bms_rank_uses_shared_native_seal_names() -> Result<()> {
        for (mini,parts) in [(false,1),(false,2),(true,1)] {
            for layout in [GqaBmsKvLayout::I4m,GqaBmsKvLayout::I8I4m] {
                let names = seal_program_names(mini,parts,layout)?;
                let manifest: serde_json::Value = serde_json::from_str(include_str!(
                    "../../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"))?;
                for name in names {
                    assert!(manifest["programs"].as_array().unwrap().iter().any(|e| e["name"] == name));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_bms_packed_prefill_and_commit_visit_order() -> Result<()> {
        assert_eq!(call_spans(31,225,128)?,vec![0..33,33..161,161..225]);
        let leading = PrefillLaunch::new(&[
            PrefillMember {slot:1,pages:&[9,11],positions:31..64,call_end:128},
            PrefillMember {slot:3,pages:&[12,13],positions:0..64,call_end:64},
        ],4,256,97)?;
        assert_eq!(leading.staging_slots, [vec![1;33],vec![3;64]].concat());
        let sealer = RecordingSealer::default();
        let order = std::cell::RefCell::new(Vec::new());
        leading.global_layer(5,&sealer,||{order.borrow_mut().push("writer");Ok(())},||{
            assert_eq!(sealer.launches.borrow().len(),1);
            order.borrow_mut().push("attention");Ok(())
        })?;
        assert_eq!(*order.borrow(),vec!["writer","attention"]);
        let launches = sealer.launches.borrow();
        assert_eq!(launches[0].0,SealSite::PrefillBefore {layer:5});
        assert_eq!((launches[0].1[0].unit,launches[0].1[0].start),(9,FROM_STAGING));
        assert_eq!(launches[1].0,SealSite::PrefillAfter {layer:5});
        assert_eq!((launches[1].1[0].unit,launches[1].1[0].start),(12,FROM_STAGING));
        drop(launches);
        let packed = PrefillLaunch::new(&[
            PrefillMember {slot:1,pages:&[7],positions:0..17,call_end:17},
            PrefillMember {slot:2,pages:&[15,16],positions:0..128,call_end:128},
        ],4,256,97)?;
        assert_eq!(packed.staging_slots,[vec![1;17],vec![-1;64],vec![2;64]].concat());
        assert!(PrefillLaunch::new(&[
            PrefillMember {slot:1,pages:&[7],positions:0..17,call_end:17},
            PrefillMember {slot:2,pages:&[7],positions:0..64,call_end:64},
        ],4,256,97).is_err());
        assert!(PrefillLaunch::new(&[
            PrefillMember {slot:1,pages:&[97],positions:0..17,call_end:17},
        ],4,256,97).is_err());
        let sealer = RecordingSealer::default();
        packed.global_layer(47,&sealer,||Ok(()),||Ok(()))?;
        assert_eq!(sealer.launches.borrow()[0].1[0].start,17);
        assert_eq!(sealer.launches.borrow()[1].1[0].start,FROM_STAGING);
        assert!(packed.global_layer(46,&sealer,||Ok(()),||Ok(())).is_err());
        assert_eq!(decode_staging_slots(&[(0,61..64),(1,119..120)],4)?,vec![0,0,0,1]);
        assert!(decode_staging_slots(&[(0,63..65)],4).is_err());
        assert!(commit_list(0,&[9,11],63,63)?.is_empty());
        let commit = commit_list(0,&[9,11],63,64)?;
        assert_eq!((commit[0].unit,commit[0].start),(9,FROM_STAGING));
        Ok(())
    }

    #[test]
    fn inkling_bms_actual_packed_metadata_plan_and_schedule_fail_closed()->Result<()> {
        use cuteafd_loader::families::inkling2::{Inkling2Config,execution::UnitMetadata};
        use crate::shared::prefill_pipeline::{Unit,UnitSegment};
        let cfg=Inkling2Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/inkling2/fixtures/config.json"))?)?;
        let unit=|index,range:Range<usize>|Unit {index,sequence:0,rows:0..range.len(),layers:0..48,slot:0,barrier:false,
            segments:vec![UnitSegment {sequence:0,rows:0..range.len(),tokens:range,prompt_end:false,snapshot:false,head:false}]};
        let units=[unit(0,31..64),unit(1,64..192)];
        let schedule=CallSchedule::new(&units,false,&[31])?;
        assert_eq!(schedule.end(0)?,Some(192));
        assert!(CallSchedule::new(&units,false,&[30]).is_err());
        let metadata=UnitMetadata::new(&cfg,31..64,&[7,8,9],97)?;
        let member=LaunchMember {sequence:1,rows:0..33,metadata:&metadata,call_end:schedule.end(0)?};
        let prepared=PreparedLaunch::new(&[member],3,256,97,false)?;
        let actual=LaunchMember {sequence:1,rows:0..33,metadata:&metadata,call_end:None};
        prepared.validate(&[actual],33,false,3,256,97)?;
        let mut corrupt=metadata.clone();
        corrupt.global_slots[0]+=64;
        let bad=LaunchMember {sequence:1,rows:0..33,metadata:&corrupt,call_end:None};
        assert!(prepared.validate(&[bad],33,false,3,256,97).is_err());
        assert!(CallSchedule::new(&[unit(0,31..128),unit(1,128..192)],false,&[31]).is_err());
        let mut wave=unit(0,0..64);wave.slot=1;
        assert!(CallSchedule::new(&[wave],false,&[0]).is_err());
        assert!(CallSchedule::new(&[unit(0,63..65)],true,&[63]).is_err());
        Ok(())
    }
}


#[cfg(test)]
mod rejected_tail_tests {
    use super::*;
    #[test]
    fn mini_rejected_tail_never_erases_completing_page() -> Result<()> {
        for offset in [0, 47, 62, 63] {
            let start = 1536 + offset;
            for submitted in 1..=64-offset {
                for kept in 0..=submitted {
                    let range = rejected_staging_rows(start, submitted, kept)?;
                    if kept == submitted { assert!(range.is_none()); }
                    else {
                        assert_eq!(range, Some(offset+kept..offset+submitted));
                        assert!(cuteafd_core::committed_seals(start, start+kept).is_empty());
                    }
                }
            }
            assert!(rejected_staging_rows(start, 65-offset, 0).is_err());
        }
        assert!(rejected_staging_rows(1535, 1, 2).is_err());
        Ok(())
    }
}
