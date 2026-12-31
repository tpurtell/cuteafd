//! Kimi ContextSplit BMS prefill, eager decode and batched verify. Only the checked private native role may
//! bind this path. Public serving remains disabled.
mod writer;
pub use writer::{ContextWriter, WriterInputs, WriterProjection};
use super::device::SequenceRows;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_SEAL_ROWS};
use cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners;
use crate::shared::bms_kernels::{encode_checked, mla_staging_slots, SealLists, SealPages};
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, PrefillSealer, SealSite};
use std::{cell::RefCell, collections::BTreeSet, ops::Range};
use cuteafd_engine::prefix::RefPagePool;

const PAGE: usize = KV_BMS_SEAL_ROWS;

/// The scheduler splits teacher-forced scoring at each seal. A singleton
/// commits its entire piece through run_units. Packed plain decode still
/// requires exactly one token per member.
pub(super) fn validate_decode(sequences: &[SequenceRows<'_>], geometry: &crate::shared::qwen::scheduler::Geometry,
    pool: &RefPagePool, speculative: bool, graphed: bool) -> Result<()> {
    ensure!(!graphed && sequences.iter().all(|s| s.rows <= cuteafd_core::max_verify_drafts(s.start) + 1),
        "Kimi private BMS decode/verify requires one eager open page per sequence");
    ensure!(speculative || sequences.len() == 1 || sequences.iter().all(|s| s.rows == 1),
        "Kimi private BMS packed decode requires one token per sequence");
    super::device::validate_sequence_pages_with_limit(sequences, geometry.decode_rows, geometry.slots,
        geometry.max_context, geometry.decode_rows, pool)?;
    Ok(())
}

/// Records saved before gathered scratch is reused for another member or layer.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Proposal {
    pub owner: usize,
    pub gathered_offset: usize,
    pub replay: Range<usize>,
}

pub(super) fn proposal(format: MlaKvLayout, speculative: bool, rows: Range<usize>,
    first_row: usize) -> Result<Option<Proposal>> {
    if !speculative { return Ok(None); }
    ensure!(!rows.is_empty() && rows.len() <= cuteafd_core::max_verify_drafts(rows.start) + 1
        && first_row < PAGE && rows.len() <= PAGE - first_row, "Kimi BMS provisional row extent");
    let logical = rows.start / PAGE;
    Ok(Some(Proposal { owner: logical % 2,
        gathered_offset: logical * format.page_bytes(64, PAGE) + rows.start % PAGE * format.record_bytes(),
        replay: first_row..first_row + rows.len() }))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CommitCopy {
    pub replay: Range<usize>,
    pub page: u32,
    pub offset: usize,
}

#[derive(Default)]
pub(super) struct RankCommit {
    pub copies: Vec<CommitCopy>,
    pub seals: Vec<BmsSeal>,
}

/// The scheduler has already matched each selection against Provisional. Its
/// original packed row is stable even when earlier members have been removed.
pub(super) fn plan_commit(owners: [&KimiBmsOwners; 2], accepted: &[super::state::Accepted<'_>])
    -> Result<[RankCommit; 2]> {
    let mut plans = [RankCommit::default(), RankCommit::default()];
    for sequence in accepted {
        let Some(keep) = sequence.kept else { continue; };
        let start = sequence.start;
        let logical = start / PAGE;
        let placement = sequence.placement;
        let page = *placement.units.get(logical).context("Kimi BMS commit page")?;
        let owner = logical % 2;
        ensure!(page as usize % 2 == owner && (1..=sequence.rows.len()).contains(&keep)
            && sequence.rows.len() <= cuteafd_core::max_verify_drafts(start) + 1
            && sequence.first_row < PAGE && sequence.rows.len() <= PAGE - sequence.first_row
            && placement.len == start + keep, "Kimi BMS commit outside provisional page");
        plans[owner].copies.push(CommitCopy { replay: sequence.first_row..sequence.first_row + keep,
            page, offset: start % PAGE * owners[owner].layout.record_bytes() });
        plans[owner].seals.extend(crate::shared::bms_seal::commit_seals(i32::try_from(placement.slot)?,
            &placement.units, PAGE, start, placement.len)?);
    }
    for (rank, plan) in plans.iter().enumerate() {
        validate_seals(rank, owners[rank], plan)?;
    }
    Ok(plans)
}

// Parity encoding silently skips a peer's page. Match both count and
// compact IDs independently against copies reaching the last record.
fn validate_seals(rank: usize, owner: &KimiBmsOwners, plan: &RankCommit) -> Result<()> {
    let bytes = owner.layout.record_bytes();
    let completed = plan.copies.iter().filter(|copy| copy.offset + copy.replay.len() * bytes == PAGE * bytes)
        .map(|copy| (copy.page >> 1) as i32);
    if plan.seals.is_empty() {
        ensure!(completed.count() == 0, "Kimi BMS rank {rank} missing completed page seals");
        return Ok(());
    }
    let mapping = SealPages::Parity { pool_rows: PAGE, rank, ranks: 2, family: "kimi_k3",
        layout: owner.layout, sync: None };
    let encoded = encode_checked(&plan.seals, owner.seals.entries, &mapping, None, None)?;
    ensure!(encoded.launched == 0 && encoded.staged.len() == plan.seals.len()
        && encoded.staged.into_iter().eq(completed), "Kimi BMS rank {rank} seals differ from completed pages");
    Ok(())
}

/// Whole-page native commit/publish coordinates. Logical is the gathered
/// page index; physical is the compact page index on its parity owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageCopy {
    pub logical: i32,
    pub physical: i32,
}

#[derive(Debug)]
pub struct RankUnit {
    pub staging_slots: Vec<i32>,
    pub commit_before: Vec<PageCopy>,
    pub commit_after: Vec<PageCopy>,
    pub before: SealLists,
    pub after: SealLists,
    /// On a final partial page, the owner zeroes its uncommitted token rows
    /// (not the four already-zero headers) before publishing the full page.
    pub zero_open_tail: Option<(i32, Range<usize>)>,
}

impl RankUnit {
    pub fn commit_metadata(copies: &[PageCopy]) -> [Vec<u8>; 2] {
        [copies.iter().flat_map(|p| p.logical.to_le_bytes()).collect(),
         copies.iter().flat_map(|p| p.physical.to_le_bytes()).collect()]
    }
}

/// Bound before sampling free device memory. Storage attaches only after admission.
pub struct ParityBinding<'a> {
    programs: ParityPrograms<'a>,
    seals: crate::shared::bms_kernels::MlaSeals<'a>,
}

pub struct ParityPrograms<'a> {
    device: crate::shared::memory::device::Device<'a>,
    format: MlaKvLayout,
    sparse: bool,
    pub gather: cuteafd_ffi::programs::BoundProgram<'a>,
    reader: cuteafd_ffi::programs::BoundProgram<'a>,
    commit: cuteafd_ffi::programs::BoundProgram<'a>,
    writer: cuteafd_ffi::programs::BoundProgram<'a>,
    split: [cuteafd_ffi::programs::BoundProgram<'a>; 2],
}

impl ParityBinding<'_> {
    pub(super) fn sparse(&self) -> bool { self.programs.sparse }
}

impl<'a> ParityPrograms<'a> {
    pub fn bind(device: crate::shared::memory::device::Device<'a>,
        programs: &cuteafd_ffi::programs::Programs<'a>,
        role: &cuteafd_loader_kimi_k3::families::kimi_k3::records::KimiBmsCandidateRole,
        format: MlaKvLayout, sparse: bool) -> Result<ParityBinding<'a>> {
        ensure!(std::ptr::eq(device.library, programs.library()), "Kimi BMS native library differs");
        role.check_linked(programs)?;
        let owner = cuteafd_core::MlaSealOwner::new(format, true).context("Kimi BMS owner format")?;
        let family = if sparse { "kimik31" } else { "kimik3" };
        let gather = format!("{family}_paged_staging_gather{}", format.program_suffix());
        let commit = format!("{family}_bms_page_commit{}", format.program_suffix());
        let names = owner.names(family, cuteafd_core::MlaBmsNames::Kv { mixed: false });
        let seals = crate::shared::bms_kernels::bind_mla(device, programs, &names, owner, 4096)?;
        let writer = format!("{family}_mla_packed_rank_norm{}_m4096", format.program_suffix());
        let reader = if sparse { "kimik31_sparse_mla" } else { "kimik3_dense_mla_extend" };
        let reader = format!("{reader}{}_m4096", format.program_suffix());
        let split = |stride| programs.bound(
            &cuteafd_ffi::KimiMlaSplit::rank_program_name(sparse, stride, format),
            &crate::shared::bms_kernels::writer_pointers(&["q_a", "kv_a", "q_a_norm", "kv_a_norm",
                "kv_slots", "q_resid", "kv_cache", "scratch"]));
        let programs = device.run(|| Ok(Self {
            reader: programs.bound(&reader, &["query", "kv_cache", "page_table", "cache_seqlens",
                "cu_seqlens_q", "attn", "lse", "scratch"])?,
            split: [split(576)?, split(640)?],
            device, format, sparse,
            writer: programs.bound(&writer, &crate::shared::bms_kernels::writer_pointers(
                &["qkv", "q_norm", "kv_norm", "slots", "q_resid", "cache"]))?,
            gather: programs.bound(&gather, &["pool", "table", "staging"])?,
            commit: programs.bound(&commit, &["staging", "pool", "logical_pages", "physical_pages"])?,
        }))?;
        Ok(ParityBinding { programs, seals: seals.seals })
    }

    /// Copy full pages through the native Wave D commit ABI (including
    /// all header bytes). Caller uploads the exact checked rank-unit list.
    ///
    /// # Safety
    /// The live rank-local stream and buffers must belong to this layer's
    /// admitted owners. Both i32 metadata arrays contain the immutable
    /// ordered values from `copies`, with no conflicting accesses until
    /// completion. The caller must retain every buffer and arrange seals
    /// and publication before reading either gathered plane; on failure
    /// no attention may run and queued work is drained before retirement.
    pub unsafe fn commit(&self, stream: &crate::shared::memory::device::Stream<'a>,
        staging: cuteafd_ffi::CuteafdDeviceBuffer, pool: cuteafd_ffi::CuteafdDeviceBuffer,
        logical_pages: cuteafd_ffi::CuteafdDeviceBuffer, physical_pages: cuteafd_ffi::CuteafdDeviceBuffer,
        copies: &[PageCopy]) -> Result<()> {
        if copies.is_empty() { return Ok(()); }
        let stride = self.format.page_bytes(64, PAGE);
        ensure!(stream.device.id == self.device.id
            && std::ptr::eq(stream.device.library, self.device.library), "Kimi BMS commit stream device");
        for buffer in [staging, pool, logical_pages, physical_pages] {
            ensure!(buffer.device_id == self.device.id && !buffer.ptr.is_null(), "Kimi BMS commit buffer device");
        }
        ensure!(staging.bytes % stride == 0 && pool.bytes % stride == 0 && pool.bytes > 0
            && copies.len() <= 4096 / PAGE && logical_pages.bytes >= copies.len() * 4
            && physical_pages.bytes >= copies.len() * 4, "Kimi BMS commit backing extents");
        let (mut logical, mut physical) = (BTreeSet::new(), BTreeSet::new());
        for copy in copies {
            let l = usize::try_from(copy.logical)?;
            let p = usize::try_from(copy.physical)?;
            ensure!(l < staging.bytes / stride && p < pool.bytes / stride && logical.insert(l)
                && physical.insert(p), "Kimi BMS commit page coordinates");
        }
        let bank_pages = i64::try_from(pool.bytes / stride)?;
        self.device.run(|| {
            // SAFETY: actual pinned native geometry and ABI were checked at
            // binding; caller retains and orders the listed device operands.
            unsafe { self.commit.launch(&[staging.ptr, pool.ptr, logical_pages.ptr, physical_pages.ptr],
                &[cuteafd_ffi::programs::Scalar::I64(bank_pages),
                    cuteafd_ffi::programs::Scalar::I32(i32::try_from(copies.len())?)], stream.raw) }
        })
    }
}

/// Global ordering, not merely per-rank enqueue order: PublishBefore must
/// fence both gathered planes against each owner seal before either reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitAction {
    GatherHistory,
    RestoreOpenPage,
    WriteOpenRows,
    CommitBefore,
    SealBefore,
    PublishBefore,
    Attend,
    ZeroOpenTail,
    CommitAfter,
    SealAfter,
}

#[derive(Debug)]
pub struct ContextUnit {
    format: MlaKvLayout,
    pool_pages_per_rank: usize,
    rows: Range<usize>,
    staging: cuteafd_core::BmsStaging,
    before: Vec<BmsSeal>,
    after: Vec<BmsSeal>,
    ranks: [RankUnit; 2],
}

#[derive(Default)]
struct CollectSeals(RefCell<Vec<BmsSeal>>);
impl BmsPageSealer for CollectSeals {
    fn seal(&self, _: SealSite, seals: &[BmsSeal]) -> Result<()> {
        self.0.borrow_mut().extend_from_slice(seals);
        Ok(())
    }
}

impl ContextUnit {
    /// Plan the entire private ContextSplit call before either rank writes.
    /// Pipeline rows are call-relative, while page ownership and seals use
    /// absolute positions. The lead unit must see the *whole* call end so a
    /// completed resumed page is published before attention on both ranks.
    pub fn plan_call(format: MlaKvLayout, owners: [&KimiBmsOwners; 2],
        sequence: &SequenceRows<'_>, pool: &RefPagePool, waves: usize, layers: usize)
        -> Result<Vec<(crate::shared::prefill_pipeline::Unit, Self)>> {
        let end = sequence.start.checked_add(sequence.rows).context("Kimi BMS call overflow")?;
        let capacity = owners[0].launch_rows.rows;
        ensure!(sequence.rows > 0 && end <= 1_048_576 && waves > 0 && layers > 0
            && (PAGE..=4096).contains(&capacity) && owners[1].launch_rows.rows == capacity,
            "Kimi BMS call or rank geometry");
        // Private captures can own exactly a short, non-aligned tail. Only
        // round the scheduler width up when the entire call fits that owner.
        let width = if sequence.rows <= capacity { capacity.next_multiple_of(PAGE) }
            else { capacity / PAGE * PAGE };
        let units = crate::shared::bms_seal::call_units(true, sequence.start, sequence.rows,
            width, waves, layers)?;
        // A wave slot may be recycled. An immutable metadata bank may not.
        ensure!(owners.iter().all(|owner| units.len() <= owner.metadata_banks),
            "Kimi BMS call exceeds admitted metadata banks");
        units.into_iter().map(|unit| {
            let rows = sequence.start + unit.rows.start..sequence.start + unit.rows.end;
            let context = Self::plan(format, owners, sequence.slot, sequence.pages, pool, rows, end)?;
            Ok((unit, context))
        }).collect()
    }

    /// A gathered prefill unit. Both ranks'
    /// fused writers populate logical gathered scratch; only the parity
    /// owner stages each tail row. Before seals require the owner to first
    /// commit the new K1 rows (including RoPE) to its compact bank, seal the
    /// latent there, then publish the FULL sealed page back to both logical
    /// gathered planes. Otherwise peers would see stale open records. A
    /// final full page remains open for its 64th query and seals after
    /// attention and commit. A resumed unit ends by the first boundary:
    /// its owner alone has the restored BF16 rows needed for that seal.
    pub fn plan(format: MlaKvLayout, owners: [&KimiBmsOwners; 2], slot: usize,
        pages: &[u32], pool: &RefPagePool, unit: Range<usize>, call_end: usize) -> Result<Self> {
        ensure!(format.is_bms(), "Kimi ContextSplit BMS plan requires BMS layout");
        ensure!(pool.is_parity() && pool.page_rows() == PAGE
            && !unit.is_empty() && unit.len() <= 4096 && unit.end <= call_end && call_end <= 1_048_576,
            "Kimi BMS unit/page extent");
        let pool_pages = pool.capacity().checked_add(pool.reserved().checked_mul(2)
            .context("Kimi BMS parity reserved page overflow")?).context("Kimi BMS pool extent")?;
        ensure!(pool_pages > 0 && pool_pages % 2 == 0 && pool_pages <= i32::MAX as usize,
            "Kimi BMS physical pool page extent");
        for (rank, owner) in owners.iter().enumerate() {
            ensure!(owner.rank == rank && owner.layout == format && slot < owner.staging.slots && unit.len() <= owner.launch_rows.rows
                && owner.commit_entries > 0 && owner.seals == cuteafd_core::BmsSealList::new(owner.staging.slots, owner.launch_rows.rows)?,
                "Kimi BMS unit differs from admitted rank owner");
        }
        ensure!(owners[0].layers == owners[1].layers && owners[0].staging == owners[1].staging,
            "Kimi parity BMS ranks differ in staging/layer geometry");
        super::device::validate_sequence_pages_with_limit(
            &[SequenceRows { slot, start: unit.start, rows: unit.len(), pages }],
            owners[0].launch_rows.rows, owners[0].staging.slots, call_end, 64, pool)?;
        let mut seals = PrefillSealer::default();
        seals.member(i32::try_from(slot)?, pages, PAGE, unit.clone(), call_end, 0)?;
        let before = CollectSeals::default();
        let after = CollectSeals::default();
        seals.before_attention(&before, 0)?;
        seals.after_attention(&after, 0)?;
        let (before, after) = (before.0.into_inner(), after.0.into_inner());
        // The shared sealer forbids straddling a resumed page. Its completed
        // prefix therefore needs at most one staged transfer, never a mix of
        // staged and launch-row seals.
        if seals.resumes_page() {
            ensure!(unit.start % PAGE != 0 && before.len() == 1
                && before[0].unit == pages[unit.start / PAGE], "Kimi BMS resumed seal differs from writable page");
        }
        let before_ids = before.iter().map(|s| s.unit).collect::<BTreeSet<_>>();
        let slots = mla_staging_slots([(slot, unit.clone(), Some(call_end))])?;
        let rank_plan = |rank: usize| -> Result<RankUnit> {
            let owner = owners[rank];
            let mapping = SealPages::Parity { pool_rows: PAGE, rank, ranks: 2,
                family: "kimi_k3", layout: format, sync: None };
            let encode = |seals: &[BmsSeal]| encode_checked(seals, owner.seals.entries, &mapping,
                Some((pool_pages / 2) as i64), Some(unit.len()));
            let before_seals = encode(&before)?;
            let after_seals = encode(&after)?;
            let (mut commit_before, mut commit_after) = (Vec::new(), Vec::new());
            for logical in (unit.start / PAGE..unit.end.div_ceil(PAGE)).filter(|p| p % 2 == rank) {
                let id = pages[logical];
                let copy = PageCopy { logical: i32::try_from(logical)?, physical: i32::try_from(id >> 1)? };
                if before_ids.contains(&id) { commit_before.push(copy); }
                else { commit_after.push(copy); }
            }
            ensure!(commit_before.len() + commit_after.len() <= owner.commit_entries
                && commit_before.len() == before_seals.launched + before_seals.staged.len()
                && after_seals.launched == 0
                && after_seals.staged.len() <= commit_after.len(), "Kimi BMS commit/seal metadata differs");
            let staging_slots = unit.clone().zip(&slots).map(|(position, &stage)|
                if position / PAGE % 2 == rank { stage } else { -1 }).collect();
            let zero_open_tail = if unit.end % PAGE != 0 && unit.end / PAGE % 2 == rank {
                let start = unit.end % PAGE * format.record_bytes();
                Some((i32::try_from(unit.end / PAGE)?, start..PAGE * format.record_bytes()))
            } else { None };
            Ok(RankUnit { staging_slots, commit_before, commit_after, before: before_seals,
                after: after_seals, zero_open_tail })
        };
        let ranks = [rank_plan(0)?, rank_plan(1)?];
        Ok(Self { format, pool_pages_per_rank: pool_pages / 2, rows: unit, staging: owners[0].staging,
            before, after, ranks })
    }

    pub(super) fn rows(&self) -> Range<usize> { self.rows.clone() }

    pub fn rank(&self, rank: usize) -> Result<&RankUnit> {
        self.ranks.get(rank).context("Kimi BMS parity rank")
    }

    /// Derive full byte ranges (records PLUS headers) for every compact
    /// owner page rewritten by a before seal. Both readers need the same
    /// logical page; no row-only or half-page replacement is valid.
    fn publication_spans(&self, banks: [usize; 2], gathered: [usize; 2]) -> Result<Vec<(usize, usize, usize, usize)>> {
        let stride = self.format.page_bytes(64, PAGE);
        let pool = self.pool_pages_per_rank.checked_mul(stride).context("Kimi BMS compact pool bytes")?;
        ensure!(banks == [pool; 2] && gathered[0] == gathered[1]
            && gathered[0] > 0 && gathered[0] % stride == 0,
            "Kimi BMS publish backing differs from admitted full pages");
        let mut seen = BTreeSet::new();
        let mut spans = Vec::new();
        for (rank, unit) in self.ranks.iter().enumerate() {
            ensure!(unit.before.launched + unit.before.staged.len() == unit.commit_before.len()
                && (unit.before.staged.is_empty() || (unit.commit_before.len() == 1
                    && unit.before.staged == [unit.commit_before[0].physical] && self.rows.start % PAGE != 0)),
                "Kimi BMS publish differs from owner seals");
            for page in &unit.commit_before {
                let logical = usize::try_from(page.logical)?;
                let physical = usize::try_from(page.physical)?;
                ensure!(logical % 2 == rank && seen.insert(logical) && physical < self.pool_pages_per_rank
                    && logical < gathered[0] / stride, "invalid Kimi BMS publication page");
                spans.push((rank, physical * stride, logical * stride, stride));
            }
        }
        Ok(spans)
    }

    /// A resumed writer updates only the suffix. Seed both gathered planes
    /// from the private compact page, preserving all committed K1/RoPE bytes.
    fn resumed_span(&self, gathered: usize) -> Result<Option<(usize, usize, usize, usize)>> {
        if self.rows.start % PAGE == 0 { return Ok(None); }
        let logical = self.rows.start / PAGE;
        let rank = logical % 2;
        let unit = &self.ranks[rank];
        let mut copies = unit.commit_before.iter().chain(&unit.commit_after);
        let page = copies.next().context("Kimi BMS resumed page has no commit")?;
        let stride = self.format.page_bytes(64, PAGE);
        let physical = usize::try_from(page.physical)?;
        ensure!(copies.next().is_none() && usize::try_from(page.logical)? == logical
            && physical < self.pool_pages_per_rank && logical < gathered / stride,
            "Kimi BMS resumed page differs from private commit");
        Ok(Some((rank, physical * stride, logical * stride, stride)))
    }

    fn check_publication<'a>(&self,
        streams: [&crate::shared::memory::device::Stream<'a>; 2],
        banks: [cuteafd_ffi::CuteafdDeviceBuffer; 2],
        gathered: [cuteafd_ffi::CuteafdDeviceBuffer; 2],
        sealed: &[crate::shared::memory::device::Event<'a>; 2],
        published: &[crate::shared::memory::device::Event<'a>; 2]) -> Result<Vec<(usize, usize, usize, usize)>> {
        let library = streams[0].device.library;
        ensure!(streams[0].device.id != streams[1].device.id
            && std::ptr::eq(library, streams[1].device.library), "Kimi BMS publication rank devices");
        for r in 0..2 {
            let device = streams[r].device;
            for event in [&sealed[r], &published[r]] {
                ensure!(event.device.id == device.id && std::ptr::eq(event.device.library, library),
                    "Kimi BMS publication event device");
            }
            ensure!(banks[r].device_id == device.id && gathered[r].device_id == device.id
                && !banks[r].ptr.is_null() && !gathered[r].ptr.is_null(),
                "Kimi BMS publication buffer device");
            let bank_start = banks[r].ptr as usize;
            let gather_start = gathered[r].ptr as usize;
            let bank_end = bank_start.checked_add(banks[r].bytes).context("Kimi BMS bank pointer range")?;
            let gather_end = gather_start.checked_add(gathered[r].bytes).context("Kimi BMS gathered pointer range")?;
            ensure!(bank_end <= gather_start || gather_end <= bank_start,
                "Kimi BMS gathered plane aliases compact pool");
        }
        let distinct = sealed.iter().chain(published.iter()).map(|event| event.raw as usize)
            .collect::<BTreeSet<_>>();
        ensure!(distinct.len() == 4 && !distinct.contains(&0), "Kimi BMS publication event alias");
        self.publication_spans(banks.map(|b| b.bytes), gathered.map(|b| b.bytes))
    }

    /// Copy each owner page to both logical planes and join both streams
    /// before a writer can replace the source or a reader consume the result.
    ///
    /// # Safety
    /// Spans must be from check_publication, resumed_span or the private
    /// aligned_seed_span with check_publication for these exact
    /// streams/banks and layer. Both owners have queued their source writes.
    /// All buffers/events/streams are real admitted, live, same-library
    /// owners; no conflicting write/read or event reuse until these readers
    /// complete. Events are distinct preallocated rank-local events; peer
    /// access is enabled. On error, the caller must abort attention and
    /// drain both streams before reusing/dropping any owners.
    unsafe fn copy_pages<'a>(&self, spans: &[(usize, usize, usize, usize)],
        streams: [&crate::shared::memory::device::Stream<'a>; 2],
        banks: [cuteafd_ffi::CuteafdDeviceBuffer; 2],
        gathered: [cuteafd_ffi::CuteafdDeviceBuffer; 2],
        sealed: &mut [crate::shared::memory::device::Event<'a>; 2],
        published: &mut [crate::shared::memory::device::Event<'a>; 2]) -> Result<()> {
        let library = streams[0].device.library;
        if spans.is_empty() { return Ok(()); }
        for r in 0..2 { sealed[r].record(streams[r])?; }
        for r in 0..2 {
            let stream = streams[r];
            stream.device.run(|| {
                for event in sealed.iter() {
                    // SAFETY: caller owns the events and streams; both producer events
                    // were recorded above, before any consumer waits.
                    unsafe { library.cuda_stream_wait_event(stream.raw, event.raw)?; }
                }
                for &(owner, src, dst, bytes) in spans {
                    // SAFETY: publication_spans checked full page extents; the
                    // caller retains both allocations through reader completion.
                    let source = cuteafd_ffi::CuteafdDeviceBuffer {
                        ptr: banks[owner].ptr.wrapping_byte_add(src), bytes, ..banks[owner] };
                    let target = cuteafd_ffi::CuteafdDeviceBuffer {
                        ptr: gathered[r].ptr.wrapping_byte_add(dst), bytes, ..gathered[r] };
                    if owner == r {
                        unsafe { library.copy_d2d_async(target, source, bytes, stream.raw)?; }
                    } else {
                        unsafe { library.copy_peer_async(target, source, bytes, stream.raw)?; }
                    }
                }
                Ok(())
            })?;
            published[r].record(stream)?;
        }
        // Record both publications above before waiting; no circular waits.
        for stream in streams {
            stream.device.run(|| {
                for event in published.iter() {
                    unsafe { library.cuda_stream_wait_event(stream.raw, event.raw)?; }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    pub fn actions(&self) -> Vec<UnitAction> {
        use UnitAction::*;
        let mut out = vec![GatherHistory];
        if self.rows.start % PAGE != 0 { out.push(RestoreOpenPage); }
        out.push(WriteOpenRows);
        if self.ranks.iter().any(|r| !r.commit_before.is_empty()) {
            out.extend([CommitBefore, SealBefore, PublishBefore]);
        }
        out.push(Attend);
        if self.ranks.iter().any(|r| r.zero_open_tail.is_some()) { out.push(ZeroOpenTail); }
        if self.ranks.iter().any(|r| !r.commit_after.is_empty()) { out.push(CommitAfter); }
        if self.ranks.iter().any(|r| !r.after.staged.is_empty()) { out.push(SealAfter); }
        out
    }
}

pub use crate::shared::bms_kernels::rank_mark_live_len;

/// Decode or verify metadata must fit one open page: the shared scheduler
/// clamps proposal lengths, but direct golden/diagnostic callers must also
/// fail closed before any native writer runs.
pub fn decode_staging_slots(slot: usize, start: usize, rows: usize, rank: usize, parity: bool)
    -> Result<Vec<i32>> {
    ensure!(rows > 0 && rows <= 1 + cuteafd_core::max_verify_drafts(start) && rank < 2,
        "Kimi BMS decode/verify crosses a page boundary");
    let end = start.checked_add(rows).context("Kimi BMS decode frontier overflow")?;
    let slots = mla_staging_slots([(slot, start..end, None)])?;
    Ok(if parity && start / PAGE % 2 != rank { vec![-1; rows] } else { slots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{BmsMarkSegment, PhysicalKvLayout};

    fn owners(format: MlaKvLayout) -> [KimiBmsOwners; 2] {
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(
            &cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap();
        let resident = cfg.attention.iter().enumerate().filter_map(|(layer, kind)|
            (*kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla).then_some(layer)).collect::<Vec<_>>();
        [0, 1].map(|rank| KimiBmsOwners::new(format, rank, resident.clone(), 8, 3, 64, 4096, 2, true).unwrap().unwrap())
    }

    #[test]
    fn resumed_prefill_sizes_all_metadata_banks_for_the_unaligned_lead() -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::{allocation::*, config::{KimiDsaConfig, KimiK3Config}};
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        let pages = pool.alloc_for(0..128)?;
        for (rows, unit, start, span, expected) in [(256, 256, 63, 2, 2), (4096, 2048, 1, 2112, 3)] {
            let seq = SequenceRows { slot: 0, start, rows: span, pages: &pages };
            for dsa in [None, Some(KimiDsaConfig { heads: 32, head_dim: 128, topk: 2048 })] {
                cfg.dsa = dsa;
                let scratch = NativeScratch { kda: 4096, mla: [512, 0, 1024] };
                let mut lane = NativeLaneLayout::new(&cfg, rows, unit, 8192, scratch)?;
                if dsa.is_some() { lane = lane.with_dsa(&cfg, DsaScratch { producer: 1024, selector: 1024 })?; }
                assert_eq!(lane.metadata_banks(), expected - 1);
                let extended = lane.clone().with_bms_lead_unit()?.with_served_context(4096)?;
                assert_eq!(extended.metadata_banks(), expected);
                assert_eq!(extended.arena_bytes, lane.arena_bytes);
                for name in ATTENTION_METADATA.into_iter().chain(DSA_METADATA.into_iter().filter(|_| dsa.is_some())) {
                    let (_, stride) = extended.metadata_extent(name, 0)?;
                    assert_eq!(extended.metadata_extent(name, expected-1)?, ((expected-1)*stride, stride));
                    assert_eq!(extended.operands[name], stride*expected);
                }
                for &format in MlaKvLayout::BMS {
                    let owner = |rank| KimiBmsOwners::new(format, rank, vec![3], 2, 1, 64, unit,
                        extended.metadata_banks(), true)?.context("BMS owner");
                    let owners = [owner(0)?, owner(1)?];
                    let plans = ContextUnit::plan_call(format, owners.each_ref(), &seq, &pool, rows/unit, 2)?;
                    assert_eq!(plans.len(), expected);
                    assert_eq!(plans[0].1.rows, start..PAGE);
                    assert_eq!(plans.last().unwrap().1.rows.end, start + span);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn resumed_call_preflights_all_parity_units_before_dispatch() -> Result<()> {
        let mut pool = RefPagePool::parity(8, PAGE, 0);
        pool.alloc_for(0..8)?;
        let pages = [6, 5, 0, 3];
        for &format in MlaKvLayout::BMS {
            let owner = |rank, banks| KimiBmsOwners::new(format, rank, vec![1], 2, 1, 64, 128,
                banks, true)?.context("Kimi BMS test owner");
            let owners = [owner(0, 3)?, owner(1, 3)?];
            let seq = SequenceRows { slot: 1, start: 63, rows: 130, pages: &pages };
            let plan = |right, seq: &SequenceRows, pool: &RefPagePool|
                ContextUnit::plan_call(format, [&owners[0], right], seq, pool, 2, 2);
            let units = plan(&owners[1], &seq, &pool)?;
            assert_eq!(units.iter().map(|(u,c)| (u.index, u.slot, u.rows.clone(), c.rows.clone()))
                .collect::<Vec<_>>(), [(0,0,0..1,63..64), (1,1,1..129,64..192), (2,0,129..130,192..193)]);
            assert_eq!(units[0].1.ranks[0].before.staged, [3]);
            assert!(units[0].1.after.is_empty());
            assert!(units[1].1.ranks.iter().all(|r| r.before.launched == 1));
            assert_eq!(units[2].1.ranks[1].staging_slots, [1]);
            // The third unit reuses wave slot zero but keeps a distinct metadata bank.
            for (rank, owner) in owners.iter().enumerate() {
                let mut arena = vec![0; owner.metadata.bytes()];
                let upload = super::super::device::bms_prefill::metadata;
                for (unit, plan) in &units {
                    upload(owner, unit.index, plan.rank(rank)?, &mut arena)?;
                }
                let first = |name| {
                    let offset = owner.metadata.view(name).unwrap().offset();
                    i32::from_le_bytes(arena[offset..offset+4].try_into().unwrap())
                };
                if rank == 0 {
                    assert_eq!(first("commit.before.physical.0"), 3);
                    assert_eq!(first("commit.before.logical.1"), 2);
                    assert_eq!(first("staging_slots.2"), -1);
                } else {
                    assert_eq!(first("commit.before.physical.1"), 2);
                    assert_eq!(first("commit.after.logical.2"), 3);
                    assert_eq!(first("staging_slots.2"), 1);
                }
                assert!(upload(owner, 3, units[0].1.rank(rank)?, &mut arena).is_err());
            }
            let short = owner(1, 2)?;
            assert!(plan(&short, &seq, &pool).is_err());
            let last = SequenceRows { rows: 1, ..seq };
            assert_eq!(plan(&owners[1], &last, &pool)?[0].1.ranks[0].after.staged, [3]);
            pool.share(&pages[3..]);
            assert!(plan(&owners[1], &seq, &pool).is_err(), "final page needs COW before any writer");
            pool.release(&pages[3..]);
        }
        Ok(())
    }

    #[test]
    fn gathered_prefill_owns_and_publishes_sealed_pages_before_attention() -> Result<()> {
        use UnitAction::*;
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let o = owners(format);
            // Four nonconsecutive parity pages; logical pages 0 and 1 seal
            // before attention, page 2 is a final open tail.
            let pages = [20, 101, 74, 33];
            let mut pool = RefPagePool::parity(128, 64, 0);
            pool.alloc_for(0..128)?; // all page IDs allocated once; deliberately nonconsecutive sequence pages
            let p = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..129, 129)?;
            assert_eq!(p.ranks[0].commit_before, [PageCopy { logical: 0, physical: 10 }]);
            assert_eq!(p.ranks[1].commit_before, [PageCopy { logical: 1, physical: 50 }]);
            for (rank, local_page) in [10, 50].into_iter().enumerate() {
                let words = p.ranks[rank].before.bytes.chunks_exact(4)
                    .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>();
                let entries = o[rank].seals.entries;
                assert_eq!(words[2 * entries], (rank * 64) as i32);
                assert_eq!(words[3 * entries], local_page);
            }
            assert_eq!(p.ranks[0].commit_after, [PageCopy { logical: 2, physical: 37 }]);
            assert!(p.ranks[1].commit_after.is_empty());
            assert_eq!(p.ranks[0].staging_slots[..128], [-1;128]);
            assert_eq!(p.ranks[0].staging_slots[128], 3);
            assert_eq!(p.ranks[1].staging_slots, [-1;129]);
            assert_eq!(p.ranks[0].zero_open_tail, Some((2, format.record_bytes()..64 * format.record_bytes())));
            assert_eq!(p.ranks[1].zero_open_tail, None);
            assert_eq!(p.actions(), [GatherHistory, WriteOpenRows, CommitBefore, SealBefore, PublishBefore, Attend, ZeroOpenTail, CommitAfter]);
            let stride = format.page_bytes(64, PAGE);
            let bank_bytes = p.pool_pages_per_rank * stride;
            assert_eq!(p.publication_spans([bank_bytes; 2], [4 * stride; 2])?,
                [(0, 10 * stride, 0, stride), (1, 50 * stride, stride, stride)]);
            assert!(p.publication_spans([bank_bytes; 2], [4 * PAGE * format.record_bytes(); 2]).is_err(),
                "K1-only gathered bytes cannot hold BMS headers");
            assert!(p.publication_spans([bank_bytes - stride, bank_bytes], [4 * stride; 2]).is_err());
            assert_eq!(RankUnit::commit_metadata(&p.ranks[1].commit_before), [1i32.to_le_bytes().to_vec(),50i32.to_le_bytes().to_vec()]);
            // Last page of a boundary-aligned call attends open, commits/then
            // seals from owner's staging. No peer staged copy is needed.
            let last = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 128..192, 192)?;
            assert_eq!(last.ranks[0].staging_slots, [3;64]);
            assert_eq!(last.ranks[1].staging_slots, [-1;64]);
            assert_eq!(last.ranks[0].after.staged, [37]);
            let words = last.ranks[0].after.bytes.chunks_exact(4)
                .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!((words[0], words[o[0].seals.entries]), (3, 37));
            assert!(last.ranks[1].after.staged.is_empty());
            assert_eq!(last.actions(), [GatherHistory, WriteOpenRows, Attend, CommitAfter, SealAfter]);
            // Intermediate complete unit: every page direct seals before
            // attention, and no final-page staging or after commit occurs.
            let mid = ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..128, 256)?;
            assert!(mid.ranks.iter().all(|r| r.commit_after.is_empty()));
            assert_eq!(mid.actions(), [GatherHistory, WriteOpenRows, CommitBefore, SealBefore, PublishBefore, Attend]);
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 63..65, 128).is_err());
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &[20, 100], &pool, 0..128, 128).is_err());
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &[20,101,20], &pool, 0..129, 129).is_err());
            pool.share(&pages[..1]);
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 0..128, 128).is_err(),
                "shared writable page requires COW before any seal/commit");
            assert!(ContextUnit::plan(format, [&o[0], &o[1]], 3, &pages, &pool, 64..128, 128).is_ok(),
                "immutable shared sealed history is legal");
        }
        Ok(())
    }

    #[test]
    fn singleton_units_commit_only_the_owner_and_seal_after_the_last_query() -> Result<()> {
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        let pages = pool.alloc_for(0..3)?;
        for &format in MlaKvLayout::BMS {
            let owners = owners(format);
            for start in [0, 62, 63, 64, 65, 126, 127, 128] {
                let seq = SequenceRows { slot: 3, start, rows: 1, pages: &pages };
                let plans = ContextUnit::plan_call(format, owners.each_ref(), &seq, &pool, 1, 2)?;
                assert_eq!(plans.len(), 1);
                let plan = &plans[0].1;
                let logical = start / PAGE;
                let rank = logical % 2;
                let physical = (pages[logical] >> 1) as i32;
                let owner = plan.rank(rank)?;
                let peer = plan.rank(1 - rank)?;
                assert_eq!(owner.staging_slots, [3]);
                assert_eq!(peer.staging_slots, [-1]);
                assert!(plan.ranks.iter().all(|r| r.commit_before.is_empty()));
                assert!(peer.commit_after.is_empty() && peer.after.staged.is_empty());
                assert_eq!(owner.commit_after, [PageCopy { logical: logical as i32, physical }]);
                if (start + 1) % PAGE == 0 {
                    assert_eq!(owner.after.staged, [physical]);
                    assert!(owner.zero_open_tail.is_none());
                } else {
                    assert!(owner.after.staged.is_empty());
                    assert!(owner.zero_open_tail.is_some());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn bms_scoring_respects_eager_page_and_decode_limits() -> Result<()> {
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        let pages = pool.alloc_for(0..3)?;
        let other = pool.alloc_for(0..1)?;
        let mut geometry = crate::shared::qwen::scheduler::Geometry { family: "kimi_k3",
            vocab_size: 1, max_context: 192, slots: 2, prefill_rows: 256, decode_rows: 64 };
        let piece = |start, rows| SequenceRows { slot: 0, start, rows, pages: &pages };
        let second = || SequenceRows { slot: 1, start: 0, rows: 1, pages: &other };
        for start in [0, 63, 64, 65, 126, 127, 128] {
            let room = PAGE - start % PAGE;
            validate_decode(&[piece(start, room)], &geometry, &pool, false, false)?;
            assert!(validate_decode(&[piece(start, room + 1)], &geometry, &pool, false, false).is_err());
        }
        assert!(validate_decode(&[piece(65, 0)], &geometry, &pool, false, false).is_err());
        assert!(validate_decode(&[piece(65, 2)], &geometry, &pool, false, true).is_err());
        assert!(validate_decode(&[piece(65, 2), second()], &geometry, &pool, false, false).is_err());
        validate_decode(&[piece(65, 1), second()], &geometry, &pool, false, false)?;
        validate_decode(&[piece(65, 2), second()], &geometry, &pool, true, false)?;
        geometry.decode_rows = 32;
        validate_decode(&[piece(64, 32)], &geometry, &pool, false, false)?;
        assert!(validate_decode(&[piece(64, 33)], &geometry, &pool, false, false).is_err());
        Ok(())
    }

    #[test]
    fn bms_commit_rejects_missing_foreign_and_wrong_compact_seals() -> Result<()> {
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        let pages = pool.alloc_for(0..4)?;
        for &format in MlaKvLayout::BMS {
            let owners = owners(format);
            for (rank, owner) in owners.iter().enumerate() {
                let mut plan = RankCommit { copies: vec![CommitCopy { replay: 0..2, page: pages[rank],
                    offset: (PAGE - 2) * format.record_bytes() }], seals: Vec::new() };
                assert!(validate_seals(rank, owner, &plan).is_err());
                let seal = |unit| BmsSeal { slot: 0, unit, row: 0, start: crate::shared::bms_seal::FROM_STAGING };
                plan.seals.push(seal(pages[rank]));
                validate_seals(rank, owner, &plan)?;
                // Filtering this extra foreign seal leaves the correct compact ID.
                plan.seals.push(seal(pages[1 - rank]));
                assert!(validate_seals(rank, owner, &plan).is_err());
                plan.seals = vec![seal(pages[rank + 2])];
                assert!(validate_seals(rank, owner, &plan).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn packed_verify_saves_original_rows_and_commits_only_kept_owner_pages() -> Result<()> {
        use super::super::{prefix::Placement, state::{Accepted, Provisional}};
        use crate::shared::bms_seal::FROM_STAGING;
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        // (slot, start, original rows, keep). All proposals reach a seal,
        // including the shortened member and the explicitly discarded one.
        let members = [(5, 61, 0..3, Some(3)), (0, 124, 3..7, Some(4)),
            (3, 62, 7..9, Some(1)), (1, 127, 9..10, None), (4, 59, 10..15, Some(5))];
        let tokens = (0..15).collect::<Vec<u32>>();
        let mut placements = members.iter().map(|(slot, start, _, _)| Ok(Placement {
            slot: *slot, len: *start, state_len: *start, media_spans: Vec::new(), units: pool.alloc_for(0..2)?,
        })).collect::<Result<Vec<_>>>()?;
        let original = Provisional::new(&mut placements.iter_mut().zip(&members)
            .map(|(p, (_, _, span, _))| (p, &tokens[span.clone()])).collect::<Vec<_>>(), 8)?;
        for (placement, (_, _, _, keep)) in placements.iter_mut().zip(&members) {
            placement.len += keep.unwrap_or(0);
        }
        for &format in MlaKvLayout::BMS {
            let owners = owners(format);
            let stride = format.record_bytes();
            for (slot, start, span, _) in &members {
                let rows = *start..*start + span.len();
                assert_eq!(proposal(format, false, rows.clone(), span.start)?, None);
                assert_eq!(proposal(format, true, rows, span.start)?, Some(Proposal {
                    owner: usize::from(*start >= 64), replay: span.clone(),
                    gathered_offset: usize::from(*start >= 64) * format.page_bytes(64, PAGE) + start % PAGE * stride,
                }), "slot {slot}");
            }
            for cancel in [None, Some(0), Some(2), Some(4)] {
                let mut pending = Provisional { sequences: original.sequences.clone() };
                if let Some(i) = cancel { pending.cancel(&placements[i])?; }
                let accepted = placements.iter().zip(&members).enumerate().filter(|(i, _)| Some(*i) != cancel)
                    .map(|(_, (placement, (_, start, span, kept)))| Accepted { placement, start: *start,
                        first_row: span.start, rows: &tokens[span.clone()], kept: *kept }).collect::<Vec<_>>();
                pending.tables(&accepted)?;
                let plans = plan_commit(owners.each_ref(), &accepted)?;
                let mut expected = Vec::new();
                let mut seals = Vec::new();
                for (i, replay, offset) in [(0, 0..3, 61), (2, 7..8, 62), (4, 10..15, 59)] {
                    if cancel == Some(i) { continue; }
                    let p = &placements[i];
                    expected.push(CommitCopy { replay, page: p.units[0], offset: offset * stride });
                    if i != 2 {
                        seals.push(BmsSeal { slot: p.slot as i32, unit: p.units[0], row: 0, start: FROM_STAGING });
                    }
                }
                assert_eq!(plans[0].copies, expected);
                assert_eq!(plans[0].seals, seals);
                let page = placements[1].units[1];
                assert_eq!(plans[1].copies, [CommitCopy { replay: 3..7, page, offset: 60 * stride }]);
                assert_eq!(plans[1].seals, [BmsSeal { slot: 0, unit: page, row: 0, start: FROM_STAGING }]);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_decode_and_verify_index_by_first_row_and_stage_by_slot_and_owner() -> Result<()> {
        let mut pool = RefPagePool::parity(128, PAGE, 0);
        let pages = [pool.alloc_for(0..2)?, pool.alloc_for(0..2)?, pool.alloc_for(0..2)?];
        for &format in MlaKvLayout::BMS {
            let owners = owners(format);
            for (rank, owner) in owners.iter().enumerate() {
                let mut arena = vec![0; owner.metadata.bytes()];
                for (member, (slot, start, rows, first)) in [(3, 61, 3, 0), (0, 127, 1, 3), (2, 61, 2, 4)].into_iter().enumerate() {
                    let plan = ContextUnit::plan(format, owners.each_ref(), slot, &pages[member], &pool,
                        start..start+rows, start+rows)?;
                    let unit = plan.rank(rank)?;
                    super::super::device::bms_prefill::metadata_at(owner, 0, unit, &mut arena, first)?;
                    assert_eq!(unit.after.staged.len(), usize::from(member < 2 && member == rank));
                }
                let table = |name| {
                    let base = owner.metadata.view(name).unwrap().offset();
                    [0, 4, 8, 12, 16, 20].map(|offset| i32::from_le_bytes(arena[base+offset..base+offset+4].try_into().unwrap()))
                };
                assert_eq!(table("staging_slots.0"), if rank == 0 { [3, 3, 3, -1, 2, 2] } else { [-1, -1, -1, 0, -1, -1] });
                assert_eq!(table("commit.after.logical.0"), [0, 0, 0, rank as i32, 0, 0]);
                for (member, first) in [0, 3, 4].into_iter().enumerate() {
                    if member % 2 == rank {
                        assert_eq!(table("commit.after.physical.0")[first], (pages[member][rank] >> 1) as i32);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn decode_commit_and_prefix_marks_preserve_parity_owner() -> Result<()> {
        for p in [0, 63, 64, 65, 127, 128, 8192] {
            let live = p % 64;
            let owner = p / 64 % 2;
            let segment = BmsMarkSegment { layers: 24, channels: 512 };
            for rank in 0..2 {
                let adjusted = rank_mark_live_len(p, rank, true);
                let erased = segment.stale(adjusted).map(|r| r.len()).sum::<usize>();
                assert_eq!(erased, (64 - if rank == owner { live } else { 0 }) * 24 * 1024);
                assert_eq!(decode_staging_slots(3, p, 1, rank, true)?, [if rank == owner { 3 } else { -1 }]);
            }
            assert_eq!(rank_mark_live_len(p, 0, false), p);
            assert!(decode_staging_slots(3, p, 65 - live, owner, true).is_err());
        }
        Ok(())
    }
}

#[cfg(test)]
mod qualification;

#[cfg(test)]
pub(super) mod capture;
