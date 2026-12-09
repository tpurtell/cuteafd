//! Qwen4 / Qwen4-MoE Option (a) BMS runtime wiring (RFC #402, sparkinfer `gqa_bms_seal.py` &
//! `_qwen4_attention_kernels.py`):
//! - unrotated `GQA_KV_CACHE=i4m` / `i8:i4m` pages (64 K1 records + 4 `sealkv_i4` headers per
//!   page; 4 pages per 256-row allocation unit);
//! - five required AOT exports per prefix (`qwen4_` / `qwen4moe_`): `attn_post`, `sparse_gqa`
//!   (`_m64`, `_m4096` only — no `_m128`), `bms_seal` (`mode="staging"`), and `bms_seal_from`
//!   (`mode="launch_rows"`), checked early before weight load via [`require_programs`];
//! - per-rank named device owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`,
//!   `kv bms staging slots`), shared [`ProgramSealer`] (`SealOwner::Rows`), and prefix open-page marks.
use crate::shared::bms_kernels::{
    bind_seals, launch_rows_stride, staging_slot_stride, ProgramSealer, RankSealer, SealLayer, SealOwner, PreparedProgramSealer, PreparedRankSealer, PreparedScope,
};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::{BmsOwner, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    prefill_stages, BmsKernelsNotExported, BmsMarkSegment, GqaRowServingLayout,
    KV_BMS_SEAL_ROWS,
};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::families::qwen4::{config::Qwen4Architecture, Qwen4BmsRank, Qwen4Config, Qwen4SealStorage};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ops::Range;
use std::rc::Rc;

type Dev<'a> = Rc<Allocation<'a>>;

pub(super) fn arch_prefix(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen4",
        Qwen4Architecture::Moe => "qwen4moe",
    }
}

/// Every BMS program Qwen4 / Qwen4-MoE requires for `layout`; empty for non-BMS layouts.
#[cfg(test)]
pub(super) fn programs(arch: Qwen4Architecture, layout: GqaRowServingLayout) -> Vec<String> {
    cuteafd_loader::families::qwen4::bms_programs(arch_prefix(arch), layout)
}

/// Fail closed with [`BmsKernelsNotExported`] while the manifest lacks any required BMS program.
pub(super) fn require_programs(
    arch: Qwen4Architecture,
    layout: GqaRowServingLayout,
    exported: impl Fn(&str) -> bool,
) -> Result<(), BmsKernelsNotExported> {
    cuteafd_loader::families::qwen4::require_bms_programs(
        arch.family_id(),
        arch_prefix(arch),
        layout,
        exported,
    )
}

/// Canonical shared GQA seal owner for Qwen4 / Qwen4-MoE (`kv_heads=2, head_dim=256`).
pub(super) fn seal_owner(cfg: &Qwen4Config, layout: GqaRowServingLayout) -> Result<SealOwner> {
    let bms = layout.bms_layout().context("Qwen4 BMS seal owner without BMS layout")?;
    ensure!(!bms.rotated(), "Qwen4 rotated BMS layout {} is unsupported", bms.label());
    Ok(SealOwner::Rows {
        layout: bms,
        kv_heads: cfg.kv_heads,
        k_dim: cfg.head_dim,
        v_dim: cfg.head_dim,
    })
}

/// Compute `staging_slots: [rows] i32` for one `attn_post` launch (SparkInfer Option (a)):
/// - on decode/verify (`prefill == None`): every active row stages in its request slot into
///   `staging[slot, pos % 64, :]`. SparkInfer's `attn_post` ABI requires every row sharing a
///   non-negative `staging_slots[row] == slot` to lie on the same 64-token page (otherwise row 64
///   overwrites `staging[slot, 0, :]` before page 0 seals), and RFC #402 C5 (`max_verify_drafts`)
///   forbids a single verify launch from crossing a page boundary so every row at `p` sees pages
///   `< p / 64` sealed and page `p / 64` open (`spec == decode` bitwise invariance, rollback
///   safety). Serving enforces this before launch via `shared::qwen::scheduler`'s
///   `DraftLength::page_clamp` (speculative verify) and `append_pieces` + `commit_seals` (eager
///   appends), activated by `Qwen4Backend::bms_sealer()`; failing closed here catches any
///   unclamped caller.
/// - on prefill (`prefill == Some((unit, call_end))`): rows of pages sealed from staging
///   ([`prefill_stages`]) stage in their request slot; rows of interior complete pages pass `-1`
///   so `attn_post` skips `staging` and writes only `launch_rows`.
pub(super) fn staging_slots(
    positions: &[i64],
    slots: &[i32],
    prefill: Option<(&Range<usize>, usize)>,
) -> Result<Vec<i32>> {
    ensure!(positions.len() == slots.len(), "Qwen4 BMS staging_slots length mismatch");
    let mut out = Vec::with_capacity(positions.len());
    let mut active_page: Vec<(i32, usize)> = Vec::new();
    for (&pos, &slot) in positions.iter().zip(slots) {
        if pos < 0 || slot < 0 {
            out.push(-1);
            continue;
        }
        let position = usize::try_from(pos)?;
        let staged = prefill.is_none_or(|(unit, end)| prefill_stages(position, unit, end));
        if staged {
            let page = position / KV_BMS_SEAL_ROWS;
            if let Some(&(_, seen)) = active_page.iter().find(|&&(s, _)| s == slot) {
                ensure!(
                    seen == page,
                    "Qwen4 BMS launch stages slot {slot} across 64-token pages {seen} and {page}"
                );
            } else {
                active_page.push((slot, page));
            }
            out.push(slot);
        } else {
            out.push(-1);
        }
    }
    Ok(out)
}

/// Build the per-unit [`PrefillSealer`] for one prefill unit `unit` (absolute token positions)
/// of a prefill call ending at `call_end`.
pub(super) fn unit_sealer(
    slot: i32,
    units: &[u32],
    unit_rows: usize,
    unit: Range<usize>,
    call_end: usize,
) -> Result<PrefillSealer> {
    let mut sealer = PrefillSealer::default();
    sealer.member(slot, units, unit_rows, unit, call_end, 0)?;
    Ok(sealer)
}

/// Active prefill BMS context set around a prefill unit/step launch and cleared afterward.
#[derive(Debug, Clone)]
pub(super) struct ActivePrefill {
    pub unit: Range<usize>,
    pub call_end: usize,
    pub sealer: PrefillSealer,
}

/// RAII guard that installs an [`ActivePrefill`] on `slot` and unconditionally clears it on drop
/// (normal return, `?` error exit, or unwind).
pub(super) struct ActivePrefillGuard<'g> {
    slot: &'g RefCell<Option<ActivePrefill>>,
}

impl<'g> ActivePrefillGuard<'g> {
    pub(super) fn enter(slot: &'g RefCell<Option<ActivePrefill>>, active: ActivePrefill) -> Self {
        *slot.borrow_mut() = Some(active);
        Self { slot }
    }
}

impl Drop for ActivePrefillGuard<'_> {
    fn drop(&mut self) {
        *self.slot.borrow_mut() = None;
    }
}

/// One coordinator rank's admitted Option (a) BMS allocations.
pub(super) struct Qwen4BmsRankStorage<'a> {
    pub plan: Qwen4BmsRank,
    pub device: Device<'a>,
    pub stream: *mut c_void,
    pub staging: Dev<'a>,
    pub launch_rows: Dev<'a>,
    pub _seal_list: Dev<'a>,
    pub staging_slots: Dev<'a>,
    /// BF16 elements between consecutive request slots in `staging`.
    pub slot_stride: i64,
    /// BF16 elements between consecutive rows in `launch_rows` (`staging_channels`).
    pub launch_rows_stride: i64,
    /// Global layer index -> local full-attention ordinal on this rank (`None` if not owned/not full).
    pub layer_ordinals: Vec<Option<usize>>,
}

impl<'a> Qwen4BmsRankStorage<'a> {
    /// Byte offset of `(slot, local_layer)` in `self.staging`.
    pub(super) fn layer_staging_ptr(&self, global_layer: usize) -> Result<*mut c_void> {
        let ordinal = self
            .layer_ordinals
            .get(global_layer)
            .copied()
            .flatten()
            .with_context(|| format!("Qwen4 BMS layer {global_layer} is not a full layer on this rank"))?;
        let offset = self
            .plan
            .staging
            .offset(0, ordinal)
            .context("Qwen4 BMS layer staging offset overflow")?;
        Ok(self.staging.buffer.ptr.wrapping_byte_add(offset))
    }

    /// View of request `slot`'s open-page mark segment (`[owned_full_layers, 64, C]`) in `self.staging`.
    pub(super) fn slot_mark_view(&self, slot: usize) -> Result<(CuteafdDeviceBuffer, BmsMarkSegment)> {
        let segment = self.plan.mark_segment();
        let bytes = segment.checked_bytes().context("Qwen4 BMS mark bytes")?;
        let offset = self
            .plan
            .staging
            .offset(slot, 0)
            .with_context(|| format!("Qwen4 BMS slot {slot} outside staging"))?;
        let view = crate::shared::prefix::view(self.staging.buffer, offset, bytes)?;
        Ok((view, segment))
    }

    /// Upload `staging_slots` (`i32 [rows]`) stream-ordered via the startup-reserved pinned staging.
    pub(super) fn upload_staging_slots(&self, slots: &[i32]) -> Result<()> {
        let bytes = slots.len() * std::mem::size_of::<i32>();
        ensure!(
            bytes <= self.staging_slots.buffer.bytes,
            "Qwen4 BMS staging_slots ({} rows, {bytes} B) exceed admitted buffer ({} B)",
            slots.len(),
            self.staging_slots.buffer.bytes
        );
        // SAFETY: `slots` is POD `i32` viewed as bytes for stream-ordered H2D copy.
        let raw = unsafe { std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), bytes) };
        // SAFETY: `self.staging_slots` was reserved on `self.stream` at startup.
        self.device
            .run(|| unsafe { self.device.library.copy_h2d_reserved(self.staging_slots.buffer, raw, self.stream) })
    }

    /// Zero one request slot's open-page staging slice on the rank's execution stream.
    pub(super) fn zero_slot(&self, slot: usize) -> Result<()> {
        let (view, _) = self.slot_mark_view(slot)?;
        // SAFETY: `view` is a checked slice of `self.staging` live for the engine's lifetime.
        self.device
            .run(|| unsafe { self.device.library.cuda_zero_bytes_async(view, view.bytes, self.stream) })
    }
}

/// Split one admitted allocation into exact retained 4-byte-aligned seal banks.
fn seal_views(buffer: CuteafdDeviceBuffer, banks: cuteafd_core::BmsPreparedSealBanks) -> Result<[CuteafdDeviceBuffer; 2]> {
    let prefill = usize::try_from(banks.prefill_bytes)?;
    let commit = usize::try_from(banks.commit_bytes)?;
    ensure!(prefill.checked_add(commit) == Some(buffer.bytes), "Qwen BMS combined seal bank differs from admission");
    (buffer.ptr as usize).checked_add(buffer.bytes).context("Qwen BMS bank address overflow")?;
    let view = crate::shared::prefix::view;
    let views = [view(buffer, 0, prefill)?, view(buffer, prefill, commit)?];
    ensure!(views.iter().all(|v| !v.ptr.is_null() && v.ptr as usize % std::mem::align_of::<i32>() == 0),
        "Qwen BMS seal bank alignment");
    Ok(views)
}

/// Check the actual backing selected by this rank, not a process-global owner total.
fn check_backing(live: &[cuteafd_ffi::memory_ledger::AllocationRecord], address: usize, bytes: usize,
    space: cuteafd_ffi::memory_ledger::Space, device: i32, owner: &str) -> Result<()> {
    ensure!(address != 0 && bytes > 0, "Qwen BMS empty backing");
    let mut records = live.iter().filter(|r| r.address == address);
    let record = records.next().context("Qwen BMS backing missing from ledger")?;
    ensure!(records.next().is_none() && record.bytes == bytes && record.key.space == space
        && record.key.device == device && record.key.owner == Some(owner), "Qwen BMS backing differs from admission ({owner})");
    Ok(())
}

/// Map execution owner index to compact prepared sealer rank. A missing
/// consumer is legal only when the actual resident cut has no full layers there.
fn prepared_owner_map(cfg: &Qwen4Config, owners: &[usize], full: &[bool], ranks: usize) -> Result<Vec<Option<usize>>> {
    ensure!(owners.len() == full.len() && full.len() <= cfg.attention.len() && ranks > 0
        && owners.iter().all(|&owner| owner < ranks), "Qwen prepared BMS owner extent");
    ensure!(full.iter().enumerate().all(|(layer, &full)|
        full == (cfg.attention[layer] == cuteafd_loader::families::qwen4::Qwen4Attention::Full)),
        "Qwen prepared BMS actual full-layer ownership differs from config");
    let mut next = 0;
    Ok((0..ranks).map(|rank| {
        if owners.iter().zip(full).any(|(&owner, &full)| owner == rank && full) {
            let index = next;
            next += 1;
            Some(index)
        } else { None }
    }).collect())
}

pub(super) enum SealStorage<'a> {
    Legacy(ProgramSealer<'a>),
    Prepared { sealer: PreparedProgramSealer<'a>, owner_to_rank: Vec<Option<usize>> },
    /// A real partial-model diagnostic whose resident layers are all GDN.
    /// Keep page-clamping and validation; no fake rank or allocation.
    PreparedNoConsumers,
}

/// Synchronous borrowed member capability; never stored in ActivePrefill's RefCell.
pub(super) struct PreparedVisit<'p, 's, 'a> {
    pub active: &'p ActivePrefill,
    pub member: usize,
    pub scope: Option<&'p PreparedScope<'s, 'a>>,
}

pub(super) struct ProducerGuard<'p>(&'p Cell<bool>);
impl Drop for ProducerGuard<'_> {
    fn drop(&mut self) { self.0.set(false); }
}

/// Complete Option (a) BMS runtime state owned by [`super::engine::Qwen4Engine`].
pub(super) struct Qwen4Bms<'a> {
    // Drop sealer before the rank allocations whose pointers it references (`RankSealer::new`).
    pub sealer: SealStorage<'a>,
    pub ranks: Vec<Option<Qwen4BmsRankStorage<'a>>>,
    pub active_prefill: RefCell<Option<ActivePrefill>>,
    producer_active: Cell<bool>,
}

impl<'a> Qwen4Bms<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cfg: &Qwen4Config,
        layout: GqaRowServingLayout,
        ranks: &[(Device<'a>, &'a Programs<'a>, Rc<Stream<'a>>)],
        owners: &[usize],
        kv: &[Option<Dev<'a>>],
        pages: usize,
        unit_rows: usize,
        slots: usize,
        launch_rows: usize,
        prefill_span: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        let bms = layout.bms_layout().context("Qwen4Bms::new without BMS layout")?;
        let prefix = arch_prefix(cfg.architecture);
        let suffix = bms.program_suffix();
        let owner = seal_owner(cfg, layout)?;
        let expected_pool_bytes = pages
            .checked_mul(owner.geometry().page.stride())
            .context("Qwen4 BMS pool bytes overflow")?;
        let mut rank_storages = Vec::with_capacity(ranks.len());
        let mut rank_sealers = Vec::with_capacity(ranks.len());
        let mut prepared = Vec::with_capacity(ranks.len());
        let moe = cfg.architecture == Qwen4Architecture::Moe;
        let owner_to_rank = if moe {
            ensure!(unit_rows == 256, "Qwen prepared BMS needs Whole256");
            prepared_owner_map(cfg, owners, &kv.iter().map(Option::is_some).collect::<Vec<_>>(), ranks.len())?
        } else { vec![None; ranks.len()] };


        for (rank_idx, &(device, programs, ref stream)) in ranks.iter().enumerate() {
            let mut layer_ordinals = vec![None; kv.len()];
            let mut owned_full = 0usize;
            for (global_layer, kv_opt) in kv.iter().enumerate() {
                if kv_opt.is_some() && owners[global_layer] == rank_idx {
                    layer_ordinals[global_layer] = Some(owned_full);
                    owned_full += 1;
                }
            }
            let Some(plan) = Qwen4BmsRank::new(cfg, owned_full, slots, launch_rows, prefill_span, decode_rows, layout)? else {
                rank_storages.push(None);
                continue;
            };
            let _scope = device.enter()?;
            let zeroed = |owner: BmsOwner, bytes: usize, tag: Tag| -> Result<Dev<'a>> {
                let alloc = Rc::new(Allocation::bms(device, owner, bytes, tag)?);
                device.library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
                Ok(alloc)
            };
            let staging = zeroed(BmsOwner::OpenPages, usize::try_from(plan.staging_bytes()?)?, Tag::kv("qwen4/bms-open-pages"))?;
            let launch_buf = zeroed(BmsOwner::LaunchRows, usize::try_from(plan.launch_rows_bytes()?)?, Tag::workspace("qwen4/bms-launch-rows"))?;
            let seal_list = zeroed(BmsOwner::SealList, usize::try_from(plan.seal_list_bytes()?)?, Tag::workspace("qwen4/bms-seal-list"))?;
            let staging_slots = zeroed(BmsOwner::StagingSlots, usize::try_from(plan.staging_slots_bytes())?, Tag::workspace("qwen4/bms-staging-slots"))?;
            // SAFETY: `staging_slots` and `stream.raw` belong to `device` and live inside `Qwen4Bms`.
            if moe {
                // SAFETY: same startup-retained table/stream contract as legacy;
                // shared helper names its independent pinned host owner.
                unsafe { crate::shared::bms_kernels::reserve_staging_slot_upload(device, staging_slots.buffer, stream.raw)? };
            } else {
                unsafe { device.library.reserve_h2d_ordered(staging_slots.buffer, stream.raw)? };
            }

            let seal_programs = bind_seals(device, programs, prefix, suffix, owner)?;
            let mut seal_layers = vec![None; kv.len()];
            for (global_layer, &ordinal) in layer_ordinals.iter().enumerate() {
                if let Some(local_idx) = ordinal {
                    let pool = kv[global_layer].as_ref().context("Qwen4 BMS missing KV pool")?.buffer;
                    ensure!(
                        pool.bytes == expected_pool_bytes,
                        "Qwen4 BMS layer {global_layer} pool ({} B) differs from {pages} pages ({expected_pool_bytes} B)",
                        pool.bytes
                    );
                    let offset = plan.staging.offset(0, local_idx).context("Qwen4 BMS staging offset")?;
                    seal_layers[global_layer] = Some(SealLayer {
                        staging: staging.buffer.ptr.wrapping_byte_add(offset),
                        rows: launch_buf.buffer.ptr,
                        pools: vec![pool],
                    });
                }
            }
            let slot_stride = staging_slot_stride(plan.staging)?;
            let launch_stride = launch_rows_stride(plan.staging, true)?;
            // SAFETY: retained rank allocations, program bindings, KV buffers and
            // stream outlive all uses; engine retirement drains before release.
            match plan.seal_list {
                Qwen4SealStorage::Legacy(_) => {
                    let rank = unsafe { RankSealer::new(device, stream.raw, seal_programs,
                        seal_list.buffer, slot_stride, seal_layers)? }
                        .with_pool_rows(unit_rows)?.with_launch_rows(plan.launch_rows.rows)?;
                    rank_sealers.push(rank);
                }
                Qwen4SealStorage::Prepared(banks) => {
                    let [prefill, commit] = seal_views(seal_list.buffer, banks)?;
                    let rank = unsafe { PreparedRankSealer::new(device, stream.raw, seal_programs,
                        prefill, commit, slot_stride, seal_layers, plan.launch_rows.rows)? }
                        .with_pool_rows(unit_rows)?;
                    ensure!(owner_to_rank[rank_idx] == Some(prepared.len()), "Qwen prepared BMS rank mapping changed");
                    prepared.push(rank);
                }
            }
            rank_storages.push(Some(Qwen4BmsRankStorage {
                plan,
                device,
                stream: stream.raw,
                staging,
                launch_rows: launch_buf,
                _seal_list: seal_list,
                staging_slots,
                slot_stride,
                launch_rows_stride: launch_stride,
                layer_ordinals,
            }));
        }
        let sealer = if moe {
            ensure!(rank_sealers.is_empty(), "Qwen MoE must not bind a legacy sealer");
            if prepared.is_empty() {
                ensure!(kv.iter().all(Option::is_none), "Qwen no-consumer path has a full layer");
                SealStorage::PreparedNoConsumers
            } else {
                let sealer = PreparedProgramSealer::new(prepared)?;
                let live = cuteafd_ffi::memory_ledger::allocations();
                let mut mirrors = std::collections::BTreeSet::new();
                for rank in rank_storages.iter().flatten() {
                    use cuteafd_ffi::memory_ledger::Space;
                    let Qwen4SealStorage::Prepared(banks) = rank.plan.seal_list else { anyhow::bail!("Qwen prepared rank layout"); };
                    for (allocation, owner, admitted) in [(&rank.staging, BmsOwner::OpenPages, rank.plan.staging_bytes()?),
                        (&rank.launch_rows, BmsOwner::LaunchRows, rank.plan.launch_rows_bytes()?),
                        (&rank._seal_list, BmsOwner::SealList, rank.plan.seal_list_bytes()?),
                        (&rank.staging_slots, BmsOwner::StagingSlots, rank.plan.staging_slots_bytes())] {
                        ensure!(u64::try_from(allocation.buffer.bytes)? == admitted, "Qwen BMS device backing bytes differ from plan");
                        check_backing(&live, allocation.buffer.ptr as usize, usize::try_from(admitted)?,
                            Space::Device, rank.device.id, owner.name())?;
                    }
                    let [prefill, commit] = seal_views(rank._seal_list.buffer, banks)?;
                    for (dest, owner) in [(prefill, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER),
                        (commit, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER), (rank.staging_slots.buffer, "staging/bms-uploads")] {
                        let mirror = rank.device.library.ordered_h2d_staging_buffer(dest, rank.stream)?
                            .context("Qwen BMS ordered mirror missing")?;
                        ensure!(mirror.bytes == dest.bytes && mirrors.insert(mirror.ptr as usize), "Qwen BMS mirror extent/alias");
                        check_backing(&live, mirror.ptr as usize, mirror.bytes, Space::Pinned, -1, owner)?;
                    }
                }
                SealStorage::Prepared { sealer, owner_to_rank }
            }
        } else {
            SealStorage::Legacy(ProgramSealer::new(rank_sealers))
        };
        Ok(Self { sealer, ranks: rank_storages, active_prefill: RefCell::new(None), producer_active: Cell::new(false) })
    }

    pub(super) fn legacy_sealer(&self) -> Option<&dyn BmsPageSealer> {
        match &self.sealer { SealStorage::Legacy(sealer) => Some(sealer), _ => None }
    }

    pub(super) fn prepared(&self) -> bool { !matches!(&self.sealer, SealStorage::Legacy(_)) }

    pub(super) fn prepared_sealer(&self) -> Option<&PreparedProgramSealer<'a>> {
        match &self.sealer { SealStorage::Prepared { sealer, .. } => Some(sealer), _ => None }
    }

    pub(super) fn require_idle(&self) -> Result<()> {
        ensure!(!self.producer_active.get(), "Qwen prepared BMS producer already active");
        Ok(())
    }

    pub(super) fn begin_producer(&self) -> Result<ProducerGuard<'_>> {
        self.require_idle()?;
        self.producer_active.set(true);
        Ok(ProducerGuard(&self.producer_active))
    }

    pub(super) fn rank(&self, owner: usize) -> Option<&Qwen4BmsRankStorage<'a>> {
        self.ranks.get(owner).and_then(Option::as_ref)
    }

    pub(super) fn mark_regions(&self, slot: usize) -> Result<Vec<(CuteafdDeviceBuffer, BmsMarkSegment)>> {
        let mut out = Vec::new();
        for rank in self.ranks.iter().flatten() {
            out.push(rank.slot_mark_view(slot)?);
        }
        Ok(out)
    }

    pub(super) fn zero_slot(&self, slot: usize) -> Result<()> {
        for rank in self.ranks.iter().flatten() {
            rank.zero_slot(slot)?;
        }
        Ok(())
    }

    pub(super) fn enter_prefill(&self, active: ActivePrefill) -> ActivePrefillGuard<'_> {
        ActivePrefillGuard::enter(&self.active_prefill, active)
    }

    pub(super) fn attention_seals(&self, global_layer: usize, owner: usize,
        visit: Option<&PreparedVisit<'_, '_, 'a>>, before: bool) -> Result<()> {
        let run = |active: &ActivePrefill, sealer: &dyn BmsPageSealer| {
            if before { active.sealer.before_attention(sealer, global_layer) }
            else { active.sealer.after_attention(sealer, global_layer) }
        };
        match &self.sealer {
            SealStorage::Legacy(sealer) => {
                ensure!(visit.is_none(), "legacy Qwen BMS received prepared context");
                if let Some(active) = self.active_prefill.borrow().as_ref() { run(active, sealer)?; }
                Ok(())
            }
            SealStorage::Prepared { owner_to_rank, .. } => {
                let visit = visit.context("Qwen prepared BMS prefill missing member")?;
                let rank = owner_to_rank.get(owner).copied().flatten().context("Qwen prepared BMS full owner missing")?;
                let scope = visit.scope.context("Qwen prepared BMS prefill missing scope")?;
                run(visit.active, &scope.rank_member(rank, visit.member)?)
            }
            SealStorage::PreparedNoConsumers => anyhow::bail!("Qwen BMS no-consumer diagnostic reached full attention"),
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaBmsKvLayout, PhysicalKvLayout};

    #[test]
    fn qwen4_moe_prepared_bms_backing_receipts_bind_exact_owner_and_bytes() -> Result<()> {
        use cuteafd_ffi::memory_ledger::{AllocationRecord, Key, Space};
        let bank = cuteafd_core::BmsPreparedSealBanks::new(8, 8256)?;
        // These are CPU receipt metadata; never interpreted as device memory.
        let base = CuteafdDeviceBuffer { ptr: 0x10000usize as *mut c_void, bytes: 1160, device_id: 2, flags: 0 };
        let [prefill, commit] = seal_views(base, bank)?;
        assert_eq!((prefill.ptr as usize, prefill.bytes, commit.ptr as usize, commit.bytes),
            (0x10000, 1096, 0x10000 + 1096, 64));
        assert!(seal_views(CuteafdDeviceBuffer { bytes: 1164, ..base }, bank).is_err());
        let receipt = |address, bytes, space, device, owner| AllocationRecord { address, bytes, endpoint: None,
            key: Key { space, device, tag: Tag::workspace("qwen-receipt-test"), scope: "test", owner: Some(owner),
                tensor: None, format: None } };
        let r = receipt(0x20000, 1096, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER);
        let unrelated = receipt(0x30000, 42, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER);
        check_backing(&[r, unrelated], r.address, 1096, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER)?;
        assert!(check_backing(&[r], r.address, 64, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER).is_err());
        assert!(check_backing(&[r], r.address, 1096, Space::Device, 2, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER).is_err());
        assert!(check_backing(&[r], r.address, 1096, Space::Pinned, -1, "staging/bms-uploads").is_err());
        assert!(check_backing(&[r, r], r.address, 1096, Space::Pinned, -1, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_moe_prepared_rank_map_and_exact_admitted_banks() -> Result<()> {
        use cuteafd_loader::families::qwen4::Qwen4Attention;
        let hf = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let full = cfg.attention.iter().map(|&a| a == Qwen4Attention::Full).collect::<Vec<_>>();
        let cut = full.iter().position(|&full| full).context("real first full")?;
        assert_eq!(prepared_owner_map(&cfg, &vec![0; cut], &full[..cut], 1)?, [None]);
        let owners = (0..full.len()).map(|layer| usize::from(layer >= cut)).collect::<Vec<_>>();
        assert_eq!(prepared_owner_map(&cfg, &owners, &full, 2)?, [None, Some(0)]);
        let mut invalid = full.clone();
        invalid[cut] = false;
        assert!(prepared_owner_map(&cfg, &owners, &invalid, 2).is_err());
        let owners = (0..full.len()).map(|layer| usize::from(layer >= full.len() / 2)).collect::<Vec<_>>();
        assert_eq!(prepared_owner_map(&cfg, &owners, &full, 2)?, [Some(0), Some(1)]);
        for format in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            assert!(Qwen4BmsRank::new(&cfg, 0, 8, 2752, 8256, 64, format)?.is_none());
            let plan = Qwen4BmsRank::new(&cfg, full.iter().filter(|&&f| f).count(), 8, 2752, 8256, 64, format)?.unwrap();
            assert_eq!(plan.seal_list_bytes()?, 1160);
            assert_eq!(plan.staging_slots_bytes(), 11008);
            assert_eq!(plan.pinned_upload_components()?, [
                ("prefill-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, 1096),
                ("commit-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, 64),
                ("staging-slot-upload", "staging/bms-uploads", 11008),
            ]);
            assert!(Qwen4BmsRank::new(&cfg, 1, 8, 2752, 2048, 64, format).is_err());
        }
        Ok(())
    }

    #[test]
    fn qwen4_and_qwen4moe_bms_programs_match_upstream_sparkinfer_exports() {
        for (arch, prefix, family) in [
            (Qwen4Architecture::FlashNext, "qwen4", "qwen4"),
            (Qwen4Architecture::Moe, "qwen4moe", "qwen4_moe"),
        ] {
            for &layout in GqaRowServingLayout::ALL {
                assert!(programs(arch, layout).is_empty(), "{prefix} {layout}");
                assert_eq!(require_programs(arch, layout, |_| false), Ok(()));
            }
            for (layout, suffix, choice) in [
                (GqaRowServingLayout::I4m, "_kv_i4m", "i4m"),
                (GqaRowServingLayout::I8I4m, "_kv_i8_i4m", "i8:i4m"),
            ] {
                let want = vec![
                    format!("{prefix}_attn_post{suffix}"),
                    format!("{prefix}_sparse_gqa{suffix}_m64"),
                    format!("{prefix}_sparse_gqa{suffix}_m4096"),
                    format!("{prefix}_bms_seal{suffix}"),
                    format!("{prefix}_bms_seal_from{suffix}"),
                ];
                assert_eq!(programs(arch, layout), want);
                let err = require_programs(arch, layout, |_| false).unwrap_err();
                assert_eq!(err.family, family);
                assert_eq!(err.key, "GQA_KV_CACHE");
                assert_eq!(err.choice, choice);
                assert_eq!(err.missing, want.join(", "));
                assert_eq!(require_programs(arch, layout, |name| want.iter().any(|w| w == name)), Ok(()));
            }
        }
    }

    #[test]
    fn qwen4_bms_staging_slots_skip_interior_pages_and_guard_page_crossings() -> Result<()> {
        // Prefill of 200 tokens in one unit (0..200): pages 0..3 (rows 0..192) pass -1;
        // last page (192..200) stages in slot 3.
        let pos: Vec<i64> = (0..200).collect();
        let slots = vec![3i32; 200];
        let unit = 0..200;
        let out = staging_slots(&pos, &slots, Some((&unit, 200)))?;
        assert!(out[..192].iter().all(|&s| s == -1));
        assert!(out[192..].iter().all(|&s| s == 3));

        // Mid-page resume unit 100..128 of call ending at 300: every row stages in slot 2.
        let resumed_pos: Vec<i64> = (100..128).collect();
        let resumed_slots = vec![2i32; 28];
        let resumed_unit = 100..128;
        let out = staging_slots(&resumed_pos, &resumed_slots, Some((&resumed_unit, 300)))?;
        assert!(out.iter().all(|&s| s == 2));

        // Decode/verify: every active row stages in its slot; an unclamped raw launch crossing a
        // 64-token page for the same slot fails closed (SparkInfer `attn_post` ABI & RFC #402 C5).
        assert_eq!(staging_slots(&[61, 62, 63, 128, -1], &[1, 1, 1, 2, 0], None)?, vec![1, 1, 1, 2, -1]);
        assert!(staging_slots(&[63, 64], &[1, 1], None).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_bms_page_straddling_verify_and_decode_clamp_stage_and_seal_cleanly() -> Result<()> {
        use crate::shared::bms_seal::{
            append_pieces, commit_seals, seal_commits, BmsSeal, RecordingSealer, SealSite, FROM_STAGING,
        };
        use crate::shared::draft::length::DraftLength;

        // Serving backend overrides `Backend::bms_sealer` (not the default `None` trait body).
        let serve_src = include_str!("serve.rs");
        assert!(serve_src.contains("fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer>"));

        // Qwen4 allocates 256-row units (4 x 64-row BMS subpages per unit): unit 7 covers
        // positions 0..256 with subpage rows 0, 64, 128, 192.
        let units = [7u32, 9];
        for (start, expected_unit, expected_row) in [(62usize, 7u32, 0u32), (63, 7, 0), (127, 7, 64), (255, 7, 192)] {
            let sealer = RecordingSealer::default();
            let drafts = 3usize.min(DraftLength::page_clamp(true, start));
            let first_end = start + 1 + drafts;
            assert_eq!(first_end % 64, 0, "clamped verify ends on 64-token boundary for start={start}");
            let first_pos: Vec<i64> = (start..first_end).map(|p| p as i64).collect();
            let first_slots = vec![1i32; first_pos.len()];
            assert_eq!(staging_slots(&first_pos, &first_slots, None)?, first_slots);
            seal_commits(&sealer, &commit_seals(1, &units, 256, start, first_end)?)?;
            assert_eq!(
                sealer.launches.take(),
                [(SealSite::Commit, vec![BmsSeal { slot: 1, unit: expected_unit, row: expected_row, start: FROM_STAGING }])]
            );
            // Next window on the newly opened page stages cleanly without crossing.
            let next_pos: Vec<i64> = (first_end..first_end + 4).map(|p| p as i64).collect();
            let next_slots = vec![1i32; 4];
            assert_eq!(staging_slots(&next_pos, &next_slots, None)?, next_slots);
        }

        // Eager multi-row decode across 63..65 and 254..258 splits cleanly via `append_pieces`.
        for (range, expected_unit, expected_row) in [(63..65usize, 7u32, 0u32), (254..258, 7, 192)] {
            let sealer = RecordingSealer::default();
            let pieces: Vec<_> = append_pieces(range.clone(), true).collect();
            assert_eq!(pieces.len(), 2);
            for piece in &pieces {
                let pos: Vec<i64> = piece.clone().map(|p| p as i64).collect();
                let slots = vec![1i32; pos.len()];
                assert_eq!(staging_slots(&pos, &slots, None)?, slots);
                seal_commits(&sealer, &commit_seals(1, &units, 256, piece.start, piece.end)?)?;
            }
            assert_eq!(
                sealer.launches.take(),
                [(SealSite::Commit, vec![BmsSeal { slot: 1, unit: expected_unit, row: expected_row, start: FROM_STAGING }])]
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_bms_rank_geometry_and_mark_segment_bytes_match_sparkinfer() -> Result<()> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let full_layers = cfg.attention.iter().filter(|&&k| k == cuteafd_loader::families::qwen4::Qwen4Attention::Full).count();
        for (layout, bms, stride, channels) in [
            (GqaRowServingLayout::I4m, GqaBmsKvLayout::I4m, 38_016usize, 1024usize),
            (GqaRowServingLayout::I8I4m, GqaBmsKvLayout::I8I4m, 53_312, 512),
        ] {
            let geom = seal_owner(&cfg, layout)?.geometry();
            assert_eq!(geom.page.stride(), stride);
            assert_eq!(geom.channels, channels);
            assert_eq!(geom.kv_format, bms.label());
            let rank = Qwen4BmsRank::new(&cfg, full_layers, 8, 4096, 4096, 64, layout)?.unwrap();
            assert_eq!(rank.staging_bytes()?, (8 * full_layers * 64 * channels * 2) as u64);
            assert_eq!(rank.launch_rows_bytes()?, (4096 * channels * 2) as u64);
            assert_eq!(rank.seal_list_bytes()?, ((8 + 4096 / 64 + 8) * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES) as u64);
            assert_eq!(rank.staging_slots_bytes(), (4096 * 4) as u64);
            assert_eq!(rank.mark_segment().bytes(), full_layers * 64 * channels * 2);
            // DECODE_ROWS > 64 is refused fail-closed.
            assert!(Qwen4BmsRank::new(&cfg, full_layers, 8, 4096, 4096, 128, layout).is_err());
        }
        Ok(())
    }

    #[test]
    fn qwen4_bms_active_prefill_guard_clears_on_return_and_error() -> Result<()> {
        let slot = RefCell::new(None);
        let sealer = unit_sealer(0, &[0], 256, 0..64, 64)?;
        let err = (|| -> Result<()> {
            let _guard = ActivePrefillGuard::enter(
                &slot,
                ActivePrefill { unit: 0..64, call_end: 64, sealer: sealer.clone() },
            );
            assert!(slot.borrow().is_some());
            anyhow::bail!("simulated prefill failure");
        })();
        assert!(err.is_err());
        assert!(slot.borrow().is_none(), "ActivePrefillGuard must clear on early error exit");
        {
            let _guard = ActivePrefillGuard::enter(
                &slot,
                ActivePrefill { unit: 0..64, call_end: 64, sealer },
            );
            assert!(slot.borrow().is_some());
        }
        assert!(slot.borrow().is_none(), "ActivePrefillGuard must clear on normal drop");
        Ok(())
    }

    #[test]
    fn qwen4_and_qwen4moe_seal_exports_bind_through_shared_owner_and_ffi_validator() -> Result<()> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/gqa_bms_seal_programs_qwen_dd15198a.json"
        ))?;
        let entries = manifest["programs"].as_array().context("programs array")?;
        for prefix in ["qwen4", "qwen4moe"] {
            for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
                let owner = seal_owner(&cfg, layout)?;
                let names = cuteafd_core::bms_seal_names(prefix, layout.program_suffix());
                for (from, name) in [(false, &names[0]), (true, &names[1])] {
                    let entry = entries.iter().find(|e| e["name"] == name.as_str())
                        .with_context(|| format!("missing fixture entry {name}"))?;
                    let spec = cuteafd_ffi::programs::ProgramSpec {
                        name: name.clone(),
                        pointers: entry["pointers"].as_array().unwrap().iter()
                            .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                        scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                            .map(|s| if s["type"] == "int64" { b'l' } else { b'i' }).collect(),
                        scratch: Default::default(),
                        capacity_rows: if from { 4096 } else { 64 },
                        geometry: entry["geometry"].clone(),
                    };
                    crate::shared::bms_kernels::validate_seal_spec(name, from, owner, &spec)?;
                    let mut full_entry = entry.clone();
                    let cap = if from { 4096u64 } else { 64u64 };
                    full_entry["family"] = serde_json::json!(prefix);
                    full_entry["capacity_rows"] = serde_json::json!(cap);
                    if prefix == "qwen4moe" {
                        full_entry["op"] = serde_json::json!(name.strip_prefix("qwen4moe_").unwrap());
                        full_entry["params"] = serde_json::json!({
                            "max_rows": cap,
                            "kv_format": layout.label(),
                            "mode": cuteafd_core::bms_seal_abi(from).2,
                        });
                    } else {
                        full_entry["op"] = serde_json::json!(if from { "bms_seal_from" } else { "bms_seal" });
                        full_entry["params"] = serde_json::json!({
                            "kv_format": layout.label(),
                            "mode": cuteafd_core::bms_seal_abi(from).2,
                        });
                    }
                    cuteafd_ffi::qwen4::validate_record_entry(name, &full_entry)?;
                }
            }
        }
        Ok(())
    }
}
