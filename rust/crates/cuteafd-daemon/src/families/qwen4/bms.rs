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
    bind_seals, launch_rows_stride, staging_slot_stride, ProgramSealer, RankSealer, SealLayer, SealOwner,
};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::Tag;
use crate::shared::rht128::Rht128SignArena;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    prefill_stages, rht128_identity_digest, BmsKernelsNotExported, BmsMarkSegment,
    GqaRowServingLayout, Rht128ArenaIdentity, Rht128LayerIdentity, KV_BMS_LAUNCH_ROWS_OWNER,
    KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_ROWS, KV_BMS_STAGING_OWNER, KV_BMS_STAGING_SLOTS_OWNER,
};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::families::qwen4::{
    config::Qwen4Architecture, rht128_table_plan, Qwen4Attention, Qwen4BmsRank, Qwen4Config,
};
use std::cell::RefCell;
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

/// Complete Option (a) BMS runtime state owned by [`super::engine::Qwen4Engine`].
pub(super) struct Qwen4Bms<'a> {
    // Drop sealer before the rank allocations whose pointers it references (`RankSealer::new`).
    pub sealer: ProgramSealer<'a>,
    pub ranks: Vec<Option<Qwen4BmsRankStorage<'a>>>,
    pub active_prefill: RefCell<Option<ActivePrefill>>,
    /// Canonical cross-rank RHT-128 prefix identity digest (`None` when unrotated).
    pub rht128_digest: Option<[u8; 32]>,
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
        let mut rank_sealers = Vec::with_capacity(ranks.len());
        let mut arena_identities = Vec::with_capacity(ranks.len());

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
            let Some(plan) = Qwen4BmsRank::for_owners(cfg, owners, rank_idx, slots, launch_rows, decode_rows, layout)? else {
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
            let zeroed = |owner_name: &str, bytes: usize, tag: Tag| -> Result<Dev<'a>> {
                let _owner = cuteafd_ffi::memory_ledger::owner(owner_name);
                let alloc = Rc::new(Allocation::new(device, bytes, tag)?);
                device.library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
                Ok(alloc)
            };
            let staging = zeroed(KV_BMS_STAGING_OWNER, usize::try_from(plan.staging_bytes()?)?, Tag::kv("qwen4/bms-open-pages"))?;
            let launch_buf = zeroed(KV_BMS_LAUNCH_ROWS_OWNER, usize::try_from(plan.launch_rows_bytes()?)?, Tag::workspace("qwen4/bms-launch-rows"))?;
            let seal_list = zeroed(KV_BMS_SEAL_LIST_OWNER, usize::try_from(plan.seal_list_bytes()?)?, Tag::workspace("qwen4/bms-seal-list"))?;
            let staging_slots = zeroed(KV_BMS_STAGING_SLOTS_OWNER, usize::try_from(plan.staging_slots_bytes())?, Tag::workspace("qwen4/bms-staging-slots"))?;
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
            unsafe { device.library.reserve_h2d_ordered(staging_slots.buffer, stream.raw)? };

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
            // SAFETY: every buffer belongs to `device` and stays pinned inside `Qwen4Bms` (and
            // `Qwen4Engine::kv`, declared after `bms`) for the lifetime of `ProgramSealer`.
            let rank_sealer = unsafe {
                RankSealer::new(
                    device,
                    stream.raw,
                    seal_programs,
                    seal_list.buffer,
                    slot_stride,
                    seal_layers,
                )?
            }
            .with_pool_rows(unit_rows)?
            .with_launch_rows(plan.launch_rows.rows)?;
            rank_sealers.push(rank_sealer);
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
        Ok(Self {
            sealer: ProgramSealer::new(rank_sealers),
            ranks: rank_storages,
            active_prefill: RefCell::new(None),
            rht128_digest,
        })
    }

    pub(super) fn sealer(&self) -> &dyn BmsPageSealer {
        &self.sealer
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

    pub(super) fn before_attention(&self, global_layer: usize) -> Result<()> {
        let guard = self.active_prefill.borrow();
        if let Some(active) = guard.as_ref() {
            active.sealer.before_attention(&self.sealer, global_layer)?;
        }
        Ok(())
    }

    pub(super) fn after_attention(&self, global_layer: usize) -> Result<()> {
        let guard = self.active_prefill.borrow();
        if let Some(active) = guard.as_ref() {
            active.sealer.after_attention(&self.sealer, global_layer)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaBmsKvLayout, PhysicalKvLayout};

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
            let rank = Qwen4BmsRank::new(&cfg, full_layers, 8, 4096, 64, layout)?.unwrap();
            assert_eq!(rank.staging_bytes()?, (8 * full_layers * 64 * channels * 2) as u64);
            assert_eq!(rank.launch_rows_bytes()?, (4096 * channels * 2) as u64);
            assert_eq!(rank.seal_list_bytes()?, ((8 + 4096 / 64) * cuteafd_core::KV_BMS_SEAL_ENTRY_BYTES) as u64);
            assert_eq!(rank.staging_slots_bytes(), (4096 * 4) as u64);
            assert_eq!(rank.mark_segment().bytes(), full_layers * 64 * channels * 2);
            // DECODE_ROWS > 64 is refused fail-closed.
            assert!(Qwen4BmsRank::new(&cfg, full_layers, 8, 4096, 128, layout).is_err());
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
}
