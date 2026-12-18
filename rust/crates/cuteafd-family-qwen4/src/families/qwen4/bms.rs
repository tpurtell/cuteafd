//! Qwen4 / Qwen4-MoE Option (a) BMS runtime wiring (RFC #402, sparkinfer `gqa_bms_seal.py` &
//! `_qwen4_attention_kernels.py`):
//! - unrotated `GQA_KV_CACHE=i4m` / `i8:i4m` pages (64 K1 records + 4 `sealkv_i4` headers per
//!   page; 4 pages per 256-row allocation unit);
//! - five required AOT exports per prefix (`qwen4_` / `qwen4moe_`): `attn_post_c`, `sparse_gqa`
//!   (`_m64`, `_m4096` only — no `_m128`), `bms_seal` (`mode="staging"`), and `bms_seal_from`
//!   (`mode="launch_rows"`), checked early before weight load via [`require_programs`];
//! - per-rank named device owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`,
//!   `kv bms staging slots`), shared [`PreparedProgramSealer`] (`SealOwner::Rows`), and prefix open-page marks.
use crate::shared::bms_kernels::{
    bind_seals, launch_rows_stride, staging_slot_stride, PreparedProgramSealer, PreparedRankSealer, PreparedScope, SealLayer, SealOwner,
};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::{BmsOwner, Tag};
use crate::shared::rht128::Rht128SignArena;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    prefill_stages, rht128_identity_digest, BmsKernelsNotExported, BmsMarkSegment,
    GqaRowServingLayout, Rht128ArenaIdentity, Rht128LayerIdentity, KV_BMS_SEAL_ROWS,
};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::rht128_table_plan, families::qwen4::Qwen4Attention, families::qwen4::Qwen4BmsRank, families::qwen4::Qwen4Config};
use std::cell::Cell;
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
    cuteafd_loader_qwen4::families::qwen4::bms_programs(arch_prefix(arch), layout)
}

/// Fail closed with [`BmsKernelsNotExported`] while the manifest lacks any required BMS program.
pub(super) fn require_programs(
    arch: Qwen4Architecture,
    layout: GqaRowServingLayout,
    exported: impl Fn(&str) -> bool,
) -> Result<(), BmsKernelsNotExported> {
    cuteafd_loader_qwen4::families::qwen4::require_bms_programs(
        arch.family_id(),
        arch_prefix(arch),
        layout,
        exported,
    )
}

/// Canonical shared GQA seal owner for Qwen4 / Qwen4-MoE (`kv_heads=2, head_dim=256`).
/// Rotated `i4mr` maps strictly inside [`SealOwner`] to the reused base `i4m` sealer cubins;
/// `i8:i4mr` stays fail-closed.
pub(super) fn seal_owner(cfg: &Qwen4Config, layout: GqaRowServingLayout) -> Result<SealOwner> {
    let bms = layout.bms_layout().context("Qwen4 BMS seal owner without BMS layout")?;
    ensure!(
        bms != cuteafd_core::GqaBmsKvLayout::I8I4mr,
        "Qwen4 rotated BMS layout {} is unsupported",
        bms.label()
    );
    Ok(SealOwner::Rows {
        layout: bms,
        kv_heads: cfg.kv_heads,
        k_dim: cfg.head_dim,
        v_dim: cfg.head_dim,
    })
}

/// Compute `staging_slots: [rows] i32` for one `attn_post_c` launch (SparkInfer Option (a)):
/// - on decode/verify (`prefill == None`): every active row stages in its request slot into
///   `staging[slot, pos % 64, :]`. SparkInfer's `attn_post_c` ABI requires every row sharing a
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
///   so `attn_post_c` skips `staging` and writes only `launch_rows`.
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
    /// Single static RHT-128 sign-table arena for this rank (`0 B` when unrotated).
    pub rht128: Rht128SignArena<'a>,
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
        full == (cfg.attention[layer] == cuteafd_loader_qwen4::families::qwen4::Qwen4Attention::Full)),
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
    Prepared { sealer: PreparedProgramSealer<'a>, owner_to_rank: Vec<Option<usize>> },
    /// A real partial-model diagnostic whose resident layers are all GDN.
    /// Keep page-clamping and validation; no fake rank or allocation.
    PreparedNoConsumers,
}

/// Synchronous borrowed member capability; only available inside a prepared call.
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
    // Drop sealer before the rank allocations whose pointers it references (`PreparedRankSealer::new`).
    pub sealer: SealStorage<'a>,
    pub ranks: Vec<Option<Qwen4BmsRankStorage<'a>>>,
    /// Canonical cross-rank RHT-128 prefix identity digest (`None` when unrotated).
    pub rht128_digest: Option<[u8; 32]>,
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
        let rotated_bms = bms.rotated().then_some(bms);
        let prefix = arch_prefix(cfg.architecture);
        let suffix = bms.program_suffix();
        let owner = seal_owner(cfg, layout)?;
        let expected_pool_bytes = pages
            .checked_mul(owner.geometry().page.stride())
            .context("Qwen4 BMS pool bytes overflow")?;
        let mut rank_storages = Vec::with_capacity(ranks.len());
        let mut arena_identities = Vec::with_capacity(ranks.len());
        let mut prepared = Vec::with_capacity(ranks.len());
        ensure!(unit_rows == 256, "Qwen prepared BMS needs Whole256");
        let owner_to_rank = prepared_owner_map(cfg, owners, &kv.iter().map(Option::is_some).collect::<Vec<_>>(), ranks.len())?;

        for (rank_idx, &(device, programs, ref stream)) in ranks.iter().enumerate() {
            let mut layer_ordinals = vec![None; kv.len()];
            let mut owned_full = 0usize;
            for (global_layer, kv_opt) in kv.iter().enumerate() {
                if kv_opt.is_some() && owners[global_layer] == rank_idx {
                    layer_ordinals[global_layer] = Some(owned_full);
                    owned_full += 1;
                }
            }
            let rht_plan = rht128_table_plan(cfg, owners, rank_idx, layout)?;
            let layers_identity: Vec<Rht128LayerIdentity> = owners
                .iter()
                .enumerate()
                .map(|(layer_index, &layer_owner)| {
                    if layer_owner != rank_idx {
                        Rht128LayerIdentity::foreign(layer_index, layer_owner)
                    } else if cfg.attention[layer_index] == Qwen4Attention::Full {
                        Rht128LayerIdentity::owned_from_bms_layout(
                            layer_index,
                            rotated_bms,
                            cfg.head_dim,
                            cfg.head_dim,
                            cfg.kv_heads,
                        )
                    } else {
                        Rht128LayerIdentity::owned_unrotated(layer_index)
                    }
                })
                .collect();
            let Some(plan) = Qwen4BmsRank::for_owners(cfg, owners, rank_idx, slots, launch_rows, prefill_span, decode_rows, layout)? else {
                ensure!(rht_plan.is_empty(), "Qwen4 rank {rank_idx} has non-empty RHT-128 plan without full layers");
                arena_identities.push(Rht128ArenaIdentity::from_plan(
                    rank_idx,
                    ranks.len(),
                    owners.len(),
                    layers_identity,
                    &rht_plan,
                )?);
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
            let rht128 = Rht128SignArena::load_on_stream(device, stream.as_ref(), rht_plan)?;
            ensure!(
                rht128.bytes() as u64 == plan.rht128_bytes,
                "Qwen4 rank {rank_idx} RHT-128 arena ({} B) differs from admitted {} B",
                rht128.bytes(),
                plan.rht128_bytes
            );
            arena_identities.push(Rht128ArenaIdentity::from_plan(
                rank_idx,
                ranks.len(),
                owners.len(),
                layers_identity,
                rht128.plan(),
            )?);
            // SAFETY: `staging_slots` and `stream.raw` belong to `device` and live inside `Qwen4Bms`.
            unsafe { crate::shared::bms_kernels::reserve_staging_slot_upload(device, staging_slots.buffer, stream.raw)? };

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
            let [prefill, commit] = seal_views(seal_list.buffer, plan.seal_list)?;
            let rank = unsafe { PreparedRankSealer::new(device, stream.raw, seal_programs,
                prefill, commit, slot_stride, seal_layers, plan.launch_rows.rows)? }
                .with_pool_rows(unit_rows)?;
            ensure!(owner_to_rank[rank_idx] == Some(prepared.len()), "Qwen prepared BMS rank mapping changed");
            prepared.push(rank);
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
                rht128,
            }));
        }
        let rht128_digest = rht128_identity_digest(&arena_identities)?;
        let any_rotated = bms.rotated()
            && owners
                .iter()
                .enumerate()
                .any(|(layer_index, _)| cfg.attention[layer_index] == Qwen4Attention::Full);
        ensure!(
            rht128_digest.is_some() == any_rotated,
            "Qwen4 RHT-128 digest presence ({}) disagrees with rotated BMS layout {}",
            rht128_digest.is_some(),
            bms.label()
        );
        let sealer = if prepared.is_empty() {
            ensure!(kv.iter().all(Option::is_none), "Qwen no-consumer path has a full layer");
            SealStorage::PreparedNoConsumers
        } else {
            let sealer = PreparedProgramSealer::new(prepared)?;
            let live = cuteafd_ffi::memory_ledger::allocations();
            let mut mirrors = std::collections::BTreeSet::new();
            for rank in rank_storages.iter().flatten() {
                use cuteafd_ffi::memory_ledger::Space;
                let banks = rank.plan.seal_list;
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
        };
        Ok(Self {
            sealer,
            ranks: rank_storages,
            rht128_digest,
            producer_active: Cell::new(false),
        })
    }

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

    pub(super) fn attention_seals(&self, global_layer: usize, owner: usize,
        visit: Option<&PreparedVisit<'_, '_, 'a>>, before: bool) -> Result<()> {
        let run = |active: &ActivePrefill, sealer: &dyn BmsPageSealer| {
            if before { active.sealer.before_attention(sealer, global_layer) }
            else { active.sealer.after_attention(sealer, global_layer) }
        };
        match &self.sealer {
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
        use cuteafd_loader_qwen4::families::qwen4::Qwen4Attention;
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
    fn flashnext_prepared_owner_map_and_whole_call_accounting() -> Result<()> {
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48))?;
        let full = cfg.attention.iter().map(|&a| a == Qwen4Attention::Full).collect::<Vec<_>>();
        let first_full = full.iter().position(|&is_full| is_full).context("first full layer")?;
        let owners = (0..full.len()).map(|layer| usize::from(layer >= first_full)).collect::<Vec<_>>();
        assert_eq!(prepared_owner_map(&cfg, &owners, &full, 2)?, [None, Some(0)]);
        assert_eq!(prepared_owner_map(&cfg, &owners[..first_full], &full[..first_full], 2)?, [None, None]);
        let owners = (0..full.len()).map(|layer| usize::from(layer >= full.len() / 2)).collect::<Vec<_>>();
        assert_eq!(prepared_owner_map(&cfg, &owners, &full, 2)?, [Some(0), Some(1)]);
        for format in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let direct = Qwen4BmsRank::for_owners(&cfg, &owners, 0, 8, 4096, 4096, 64, format)?.unwrap();
            let wave = Qwen4BmsRank::for_owners(&cfg, &owners, 0, 8, 2048, 4096, 64, format)?.unwrap();
            assert_eq!(direct.seal_list, wave.seal_list);
            assert_eq!(wave.seal_list_bytes()?, (8 + 4096 / 64 + 8) * 8);
            assert_eq!(wave.launch_rows.rows, 2048);
            assert_eq!(wave.staging_slots_bytes(), 2048 * 4);
            assert!(Qwen4BmsRank::new(&cfg, 1, 8, 2048, 1024, 64, format).is_err());
            assert!(Qwen4BmsRank::new(&cfg, 1, 8, 2048, 4097, 64, format).is_err());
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
                    format!("{prefix}_attn_post_c{suffix}"),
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
        // 64-token page for the same slot fails closed (SparkInfer `attn_post_c` ABI & RFC #402 C5).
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
        let full_layers = cfg.attention.iter().filter(|&&k| k == cuteafd_loader_qwen4::families::qwen4::Qwen4Attention::Full).count();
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
    fn qwen4_and_qwen4moe_seal_exports_bind_through_shared_owner_and_ffi_validator() -> Result<()> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-daemon/tests/fixtures/gqa_bms_seal_programs_qwen_dd15198a.json"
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
            // #493 PR 1: rotated `i4mr` reuses base `i4m` sealer cubins via `SealOwner::sealer_suffix`;
            // `i8:i4mr` stays fail-closed.
            assert!(seal_owner(&cfg, GqaRowServingLayout::I8I4mr).is_err());
            let i4mr_owner = seal_owner(&cfg, GqaRowServingLayout::I4mr)?;
            let sealer_suffix = i4mr_owner.sealer_suffix(GqaRowServingLayout::I4mr.program_suffix());
            assert_eq!(sealer_suffix.as_ref(), "_kv_i4m");
            let reused_names = cuteafd_core::bms_seal_names(prefix, &sealer_suffix);
            for (from, name) in [(false, &reused_names[0]), (true, &reused_names[1])] {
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
                crate::shared::bms_kernels::validate_seal_spec(name, from, i4mr_owner, &spec)?;
            }
        }
        Ok(())
    }

    /// Characterization test verifying the existing shared BMS page-clamp (`DraftLength::page_clamp`),
    /// post-accept seal (`commit_seals`), and rejected-draft rollback machinery for Qwen4 MoE DFlash2 (#788).
    #[test]
    fn qwen4_moe_dflash2_bms_page_clamp_post_accept_seal_and_rejected_rollback() -> Result<()> {
        use crate::shared::bms_seal::{commit_seals, BmsSeal, FROM_STAGING};
        use crate::shared::draft::length::DraftLength;
        use cuteafd_core::KV_BMS_SEAL_ROWS;

        let dflash_depth = 7usize; // RadixArk/Qwen4-35B-A3B-Dflash2: block=8 => 7 draft tokens
        let units: Vec<u32> = vec![10, 21, 32, 43];

        // 1. Page-boundary draft clamp across positions 56..=68 and 120..=132:
        //    no verify round (1 anchor + drafts) ever crosses a 64-token BMS page boundary.
        for pos in (56..=68).chain(120..=132) {
            let max_draft = DraftLength::page_clamp(true, pos);
            let allowed = dflash_depth.min(max_draft);
            let verify_end = pos + 1 + allowed;
            assert_eq!(pos / KV_BMS_SEAL_ROWS, (verify_end - 1) / KV_BMS_SEAL_ROWS,
                "pos={pos} allowed={allowed} verify_end={verify_end} crossed 64-token BMS page boundary");
            if pos % KV_BMS_SEAL_ROWS == 63 {
                assert_eq!(allowed, 0, "at pos={pos} (last row of page), 0 drafts allowed");
            }
        }

        // 2. Rejected-draft rollback + post-accept seal ordering:
        //    Start at pos=60 -> clamp allows 3 drafts (verify rows 60, 61, 62, 63).
        //    Suppose only 2 rows are kept (anchor + 1 draft accepted; 2 drafts rejected).
        //    Committed frontier advances 60 -> 62: ZERO seals emitted (rejected rows 62..64
        //    must NOT trigger premature seal of page 0!).
        let start = 60usize;
        let allowed = dflash_depth.min(DraftLength::page_clamp(true, start));
        assert_eq!(allowed, 3);
        let kept_after_reject = 2usize;
        let seals_rejected = commit_seals(0, &units, KV_BMS_SEAL_ROWS, start, start + kept_after_reject)?;
        assert!(seals_rejected.is_empty(), "rejected drafts must not prematurely seal page 0: {seals_rejected:?}");

        // Next round starts at pos=62 (overwriting rejected staging rows 62..64):
        // clamp allows 1 draft (verify rows 62, 63). Both kept -> frontier 62 -> 64 -> seals page 0!
        let next_start = start + kept_after_reject;
        let next_allowed = dflash_depth.min(DraftLength::page_clamp(true, next_start));
        assert_eq!(next_allowed, 1);
        let seals_done = commit_seals(0, &units, KV_BMS_SEAL_ROWS, next_start, next_start + 2)?;
        assert_eq!(seals_done, vec![BmsSeal { slot: 0, unit: units[0], row: 0, start: FROM_STAGING }]);

        // 3. Multi-boundary parity: DFlash2 speculative sequence with mixed partial accepts
        //    and rejections across positions 58..134 emits the EXACT same ordered page seals
        //    as plain 1-token decode across 58..134.
        let mut plain_seals = Vec::new();
        for pos in 58..134 {
            plain_seals.extend(commit_seals(0, &units, KV_BMS_SEAL_ROWS, pos, pos + 1)?);
        }
        let mut spec_seals = Vec::new();
        let mut pos = 58usize;
        let mut step = 0usize;
        while pos < 134 {
            let max_draft = dflash_depth.min(DraftLength::page_clamp(true, pos));
            let verify_rows = (1 + max_draft).min(134 - pos);
            // Vary accepted count across steps (partial accept / full reject / full accept).
            let kept = match step % 3 {
                0 => 1,
                1 => verify_rows.min(3),
                _ => verify_rows,
            };
            spec_seals.extend(commit_seals(0, &units, KV_BMS_SEAL_ROWS, pos, pos + kept)?);
            pos += kept;
            step += 1;
        }
        assert_eq!(spec_seals, plain_seals);
        assert_eq!(spec_seals, vec![
            BmsSeal { slot: 0, unit: units[0], row: 0, start: FROM_STAGING },
            BmsSeal { slot: 0, unit: units[1], row: 0, start: FROM_STAGING },
        ]);
        Ok(())
    }

    /// Characterization test verifying the existing per-rank `rht128_table_plan` and
    /// `rht128_prefix_digest` machinery keys rank-1 sign words by global HF `layer_idx` (#788).
    #[test]
    fn qwen4_moe_2rtx_i4mr_global_layer_idx_sign_words_match_1rtx_and_differ_from_rank0() -> Result<()> {
        use cuteafd_loader_qwen4::{families::qwen4::rht128_prefix_digest, families::qwen4::rht128_table_plan, families::qwen4::Qwen4Attention};

        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;
        let all0 = vec![0usize; cfg.layers];
        // Balanced 2x RTX layers split (cut=20: rank 0 owns 0..20, rank 1 owns 20..40).
        let dual: Vec<usize> = (0..cfg.layers).map(|l| usize::from(l >= cfg.layers / 2)).collect();
        let single_plan = rht128_table_plan(&cfg, &all0, 0, GqaRowServingLayout::I4mr)?;
        let r0_plan = rht128_table_plan(&cfg, &dual, 0, GqaRowServingLayout::I4mr)?;
        let r1_plan = rht128_table_plan(&cfg, &dual, 1, GqaRowServingLayout::I4mr)?;

        assert_eq!(single_plan.total_bytes(), 5_120);
        assert_eq!((r0_plan.total_bytes(), r1_plan.total_bytes()), (2_560, 2_560));

        let single_bytes = single_plan.materialize_host_bytes();
        let r0_bytes = r0_plan.materialize_host_bytes();
        let r1_bytes = r1_plan.materialize_host_bytes();
        let full_layers: Vec<usize> = cfg.attention.iter().enumerate()
            .filter_map(|(i, &kind)| (kind == Qwen4Attention::Full).then_some(i))
            .collect();
        assert_eq!(full_layers, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);

        // Every rank-1 full layer (23, 27, 31, 35, 39) uses its global HF layer_idx signs,
        // matching 1x RTX bit-for-bit and differing from the corresponding rank-0 layer!
        for (&r0_layer, &r1_layer) in full_layers[..5].iter().zip(&full_layers[5..]) {
            let s1 = single_plan.layer_offsets(r1_layer)?;
            let d1 = r1_plan.layer_offsets(r1_layer)?;
            let d0 = r0_plan.layer_offsets(r0_layer)?;
            // Foreign layers stay unrotated on the opposite rank.
            assert!(r0_plan.layer_offsets(r1_layer)?.k_offset.is_none());
            assert!(r1_plan.layer_offsets(r0_layer)?.k_offset.is_none());
            let (sk, sv) = (s1.k_offset.unwrap(), s1.v_offset.unwrap());
            let (dk, dv) = (d1.k_offset.unwrap(), d1.v_offset.unwrap());
            let (rk, rv) = (d0.k_offset.unwrap(), d0.v_offset.unwrap());
            assert_eq!(&r1_bytes[dk..dk + 32], &single_bytes[sk..sk + 32], "layer {r1_layer} K must match 1x RTX");
            assert_eq!(&r1_bytes[dv..dv + 32], &single_bytes[sv..sv + 32], "layer {r1_layer} V must match 1x RTX");
            assert_ne!(&r1_bytes[dk..dk + 32], &r0_bytes[rk..rk + 32], "layer {r1_layer} K must not alias rank-0 layer {r0_layer}");
            assert_ne!(&r1_bytes[dv..dv + 32], &r0_bytes[rv..rv + 32], "layer {r1_layer} V must not alias rank-0 layer {r0_layer}");
        }

        // Prefix digests stay distinct between 1x RTX and 2x RTX i4mr.
        let d_single = rht128_prefix_digest(&cfg, &all0, 1, GqaRowServingLayout::I4mr)?.unwrap();
        let d_dual = rht128_prefix_digest(&cfg, &dual, 2, GqaRowServingLayout::I4mr)?.unwrap();
        assert_ne!(d_single, d_dual);
        Ok(())
    }
}
