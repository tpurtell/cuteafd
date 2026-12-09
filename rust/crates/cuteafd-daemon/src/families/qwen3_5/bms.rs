//! Dense Qwen (`qwen3_5` / `qwen3_8`) Option (a) BMS runtime wiring (RFC #402, sparkinfer
//! `gqa_bms_seal.py` & `_mimo_kernels.py`):
//! - unrotated `GQA_KV_CACHE=i4m` / `i8:i4m` pages (64 K1 records + 4 `sealkv_i4` headers per
//!   page; 1 page per 64-row allocation unit);
//! - five required AOT exports per prefix (`qwen35_` / `qwen38_`): `attn_post`, `full_gqa`
//!   (`_m64`, `_m4096`), `bms_seal` (`mode="staging"`), and `bms_seal_from`
//!   (`mode="launch_rows"`), checked early before weight load via [`require_programs`];
//! - per-rank named device owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`,
//!   `kv bms staging slots`), shared [`PreparedProgramSealer`] (`SealOwner::Rows`), and prefix open-page marks.
use crate::shared::bms_kernels::{
    bind_seals, launch_rows_stride, staging_slot_stride, PreparedPlan, PreparedProgramSealer, PreparedRankSealer, PreparedScope, SealLayer, SealOwner,
};
use crate::shared::bms_seal::{BmsSeal, PrefillSealer, FROM_STAGING};
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::Tag;
use crate::shared::rht128::Rht128SignArena;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    prefill_stages, rht128_identity_digest, BmsKernelsNotExported, BmsMarkSegment,
    GqaRowServingLayout, Rht128ArenaIdentity, Rht128LayerIdentity, KV_BMS_LAUNCH_ROWS_OWNER,
    KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_ROWS, KV_BMS_SEAL_UPLOAD_OWNER, KV_BMS_STAGING_OWNER,
    KV_BMS_STAGING_SLOTS_OWNER,
};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::families::qwen::HybridAttention;
use cuteafd_loader::families::qwen3_5::Qwen35Config;
#[cfg(test)]
use cuteafd_loader::placement::families::qwen3_5::bms_programs;
use cuteafd_loader::placement::families::qwen3_5::{
    require_bms_programs, rht128_table_plan, DenseBmsRank,
};
use std::ffi::c_void;
use std::ops::Range;
use std::rc::Rc;

type Dev<'a> = Rc<Allocation<'a>>;

/// Every BMS program dense Qwen requires for `layout`; empty for non-BMS layouts.
#[cfg(test)]
pub(super) fn programs(prefix: &'static str, layout: GqaRowServingLayout) -> Vec<String> {
    bms_programs(prefix, layout)
}

/// Fail closed with [`BmsKernelsNotExported`] while the manifest lacks any required BMS program.
pub(super) fn require_programs(
    prefix: &'static str,
    layout: GqaRowServingLayout,
    exported: impl Fn(&str) -> bool,
) -> Result<(), BmsKernelsNotExported> {
    require_bms_programs(prefix, layout, exported)
}

/// Canonical shared GQA seal owner for dense Qwen (`kv_heads=4, head_dim=256`).
/// Rotated `i4mr` maps strictly inside [`SealOwner`] to the reused base `i4m` sealer cubins;
/// `i8:i4mr` stays fail-closed.
pub(super) fn seal_owner(cfg: &Qwen35Config, layout: GqaRowServingLayout) -> Result<SealOwner> {
    let bms = layout.bms_layout().context("dense Qwen BMS seal owner without BMS layout")?;
    ensure!(
        bms != cuteafd_core::GqaBmsKvLayout::I8I4mr,
        "dense Qwen rotated BMS layout {} is unsupported",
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
///   appends), activated by `DenseBackend::bms_sealer()`; failing closed here catches any
///   unclamped caller.
/// - on prefill (`prefill == Some((unit, call_end))`): rows of pages sealed from staging
///   ([`prefill_stages`]) stage in their request slot; rows of interior complete pages pass `-1`
///   so `attn_post` skips `staging` and writes only `launch_rows`.
pub(super) fn staging_slots(
    positions: &[i64],
    slots: &[i32],
    prefill: Option<(&Range<usize>, usize)>,
) -> Result<Vec<i32>> {
    ensure!(positions.len() == slots.len(), "dense Qwen BMS staging_slots length mismatch");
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
                    "dense Qwen BMS launch stages slot {slot} across 64-token pages {seen} and {page}"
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

/// Build the per-unit [`PrefillSealer`] for one dense prefill unit `unit` (absolute positions)
/// of a prefill call ending at `call_end` (dense Qwen allocates 64-row pages).
pub(super) fn unit_sealer(
    slot: i32,
    units: &[u32],
    unit: Range<usize>,
    call_end: usize,
) -> Result<PrefillSealer> {
    let mut sealer = PrefillSealer::default();
    sealer.member(slot, units, KV_BMS_SEAL_ROWS, unit, call_end, 0)?;
    Ok(sealer)
}

/// One coordinator rank's admitted Option (a) BMS allocations.
pub(super) struct DenseBmsRankStorage<'a> {
    pub plan: DenseBmsRank,
    pub device: Device<'a>,
    pub stream: *mut c_void,
    pub staging: Dev<'a>,
    pub launch_rows: Dev<'a>,
    pub seal_list: Dev<'a>,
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

impl<'a> DenseBmsRankStorage<'a> {
    /// Device pointer to `(slot=0, local_layer)` in `self.staging`.
    pub(super) fn layer_staging_ptr(&self, global_layer: usize) -> Result<*mut c_void> {
        let ordinal = self
            .layer_ordinals
            .get(global_layer)
            .copied()
            .flatten()
            .with_context(|| format!("dense Qwen BMS layer {global_layer} is not a full layer on this rank"))?;
        let offset = self
            .plan
            .staging
            .offset(0, ordinal)
            .context("dense Qwen BMS layer staging offset overflow")?;
        Ok(self.staging.buffer.ptr.wrapping_byte_add(offset))
    }

    /// View of request `slot`'s open-page mark segment (`[owned_full_layers, 64, C]`) in `self.staging`.
    pub(super) fn slot_mark_view(&self, slot: usize) -> Result<(CuteafdDeviceBuffer, BmsMarkSegment)> {
        let segment = self.plan.mark_segment();
        let bytes = segment.checked_bytes().context("dense Qwen BMS mark bytes")?;
        let offset = self
            .plan
            .staging
            .offset(slot, 0)
            .with_context(|| format!("dense Qwen BMS slot {slot} outside staging"))?;
        let view = crate::shared::prefix::view(self.staging.buffer, offset, bytes)?;
        Ok((view, segment))
    }

    /// Upload `staging_slots` (`i32 [rows]`) stream-ordered via the startup-reserved pinned staging.
    pub(super) fn upload_staging_slots(&self, slots: &[i32]) -> Result<()> {
        let bytes = slots.len() * std::mem::size_of::<i32>();
        ensure!(
            bytes <= self.staging_slots.buffer.bytes,
            "dense Qwen BMS staging_slots ({} rows, {bytes} B) exceed admitted buffer ({} B)",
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

    /// Measured device allocation sizes `[staging, launch_rows, seal_list, staging_slots]`.
    pub(super) fn allocated_bytes(&self) -> [usize; 4] {
        [
            self.staging.buffer.bytes,
            self.launch_rows.buffer.bytes,
            self.seal_list.buffer.bytes,
            self.staging_slots.buffer.bytes,
        ]
    }
}

/// Complete Option (a) BMS runtime state owned by [`super::engine::DenseEngine`].
pub(super) struct DenseBms<'a> {
    // Drop sealer before the rank allocations whose pointers it references.
    sealer: PreparedProgramSealer<'a>,
    slots: usize,
    pub ranks: Vec<Option<DenseBmsRankStorage<'a>>>,
    /// Canonical cross-rank RHT-128 prefix identity digest (`None` when unrotated).
    pub rht128_digest: Option<[u8; 32]>,
}

impl<'a> DenseBms<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cfg: &Qwen35Config,
        prefix: &'static str,
        layout: GqaRowServingLayout,
        ranks: &[(Device<'a>, &'a Programs<'a>, &Stream<'a>)],
        owners: &[usize],
        kv: &[Option<Dev<'a>>],
        pages: usize,
        slots: usize,
    ) -> Result<Self> {
        let bms = layout.bms_layout().context("DenseBms::new without BMS layout")?;
        let rotated_bms = bms.rotated().then_some(bms);
        let suffix = bms.program_suffix();
        let owner = seal_owner(cfg, layout)?;
        let expected_pool_bytes = pages
            .checked_mul(owner.geometry().page.stride())
            .context("dense Qwen BMS pool bytes overflow")?;
        let mut rank_storages = Vec::with_capacity(ranks.len());
        let mut rank_sealers = Vec::with_capacity(ranks.len());
        let mut arena_identities = Vec::with_capacity(ranks.len());

        for (rank_idx, &(device, programs, stream)) in ranks.iter().enumerate() {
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
                    } else if cfg.attention[layer_index] == HybridAttention::Full {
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
            let Some(plan) = DenseBmsRank::for_owners(cfg, owners, rank_idx, slots, layout)? else {
                ensure!(rht_plan.is_empty(), "dense Qwen rank {rank_idx} has non-empty RHT-128 plan without full layers");
                arena_identities.push(Rht128ArenaIdentity::from_plan(
                    rank_idx,
                    ranks.len(),
                    cfg.attention.len(),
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
            let staging = zeroed(KV_BMS_STAGING_OWNER, usize::try_from(plan.staging_bytes()?)?, Tag::kv("qwen35/bms-open-pages"))?;
            let launch_buf = zeroed(KV_BMS_LAUNCH_ROWS_OWNER, usize::try_from(plan.launch_rows_bytes()?)?, Tag::workspace("qwen35/bms-launch-rows"))?;
            let seal_list = zeroed(KV_BMS_SEAL_LIST_OWNER, usize::try_from(plan.seal_list_bytes()?)?, Tag::workspace("qwen35/bms-seal-list"))?;
            let snapshot = cuteafd_ffi::memory_ledger::snapshot();
            let list_bytes = snapshot.by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id)
                .get(KV_BMS_SEAL_LIST_OWNER).copied().unwrap_or(0) as u64;
            let list_allocations: usize = snapshot.rows.iter().filter(|row|
                row.key.space == cuteafd_ffi::memory_ledger::Space::Device && row.key.device == device.id
                    && row.key.owner == Some(KV_BMS_SEAL_LIST_OWNER)).map(|row| row.allocations).sum();
            ensure!(list_bytes == plan.seal_list_bytes()? && list_allocations == 1,
                "dense Qwen BMS list on rank {rank_idx} differs from its admitted single backing");
            let prefill_bytes = usize::try_from(plan.seal_list.prefill_bytes)?;
            let prefill = crate::shared::prefix::view(seal_list.buffer, 0, prefill_bytes)?;
            let commit = crate::shared::prefix::view(seal_list.buffer, prefill_bytes, usize::try_from(plan.seal_list.commit_bytes)?)?;
            let staging_slots = zeroed(KV_BMS_STAGING_SLOTS_OWNER, usize::try_from(plan.staging_slots_bytes())?, Tag::workspace("qwen35/bms-staging-slots"))?;
            let rht128 = Rht128SignArena::load_on_stream(device, stream, rht_plan)?;
            ensure!(
                rht128.bytes() as u64 == plan.rht128_bytes,
                "dense Qwen rank {rank_idx} RHT-128 arena ({} B) differs from admitted {} B",
                rht128.bytes(),
                plan.rht128_bytes
            );
            arena_identities.push(Rht128ArenaIdentity::from_plan(
                rank_idx,
                ranks.len(),
                cfg.attention.len(),
                layers_identity,
                rht128.plan(),
            )?);
            // SAFETY: `staging_slots` and `stream.raw` belong to `device` and stay owned inside `DenseBms`.
            unsafe { device.library.reserve_h2d_ordered(staging_slots.buffer, stream.raw)? };

            let seal_programs = bind_seals(device, programs, prefix, suffix, owner)?;
            let mut seal_layers = vec![None; kv.len()];
            for (global_layer, &ordinal) in layer_ordinals.iter().enumerate() {
                if let Some(local_idx) = ordinal {
                    let pool = kv[global_layer].as_ref().context("dense Qwen BMS missing KV pool")?.buffer;
                    ensure!(
                        pool.bytes == expected_pool_bytes,
                        "dense Qwen BMS layer {global_layer} pool ({} B) differs from {pages} pages ({expected_pool_bytes} B)",
                        pool.bytes
                    );
                    let offset = plan.staging.offset(0, local_idx).context("dense Qwen BMS staging offset")?;
                    seal_layers[global_layer] = Some(SealLayer {
                        staging: staging.buffer.ptr.wrapping_byte_add(offset),
                        rows: launch_buf.buffer.ptr,
                        pools: vec![pool],
                    });
                }
            }
            let slot_stride = staging_slot_stride(plan.staging)?;
            let launch_stride = launch_rows_stride(plan.staging, true)?;
            // SAFETY: every buffer belongs to `device` and remains pinned inside `DenseBms` (and
            // `DenseEngine::kv`, declared after `bms`) for the lifetime of `ProgramSealer`.
            let rank_sealer = unsafe {
                PreparedRankSealer::new(device, stream.raw, seal_programs, prefill, commit,
                    slot_stride, seal_layers, plan.launch_rows.rows)?
            };
            rank_sealers.push(rank_sealer);
            rank_storages.push(Some(DenseBmsRankStorage {
                plan,
                device,
                stream: stream.raw,
                staging,
                launch_rows: launch_buf,
                seal_list,
                staging_slots,
                slot_stride,
                launch_rows_stride: launch_stride,
                layer_ordinals,
                rht128,
            }));
        }
        let sealer = PreparedProgramSealer::new(rank_sealers)?;
        let admitted_pinned = rank_storages.iter().flatten().try_fold(0u64, |sum, rank| {
            sum.checked_add(rank.plan.seal_list_bytes()?).context("dense Qwen BMS mirror bytes overflow")
        })?;
        let snapshot = cuteafd_ffi::memory_ledger::snapshot();
        let allocated_pinned = snapshot.by_owner(cuteafd_ffi::memory_ledger::Space::Pinned, -1)
            .get(KV_BMS_SEAL_UPLOAD_OWNER).copied().unwrap_or(0) as u64;
        let allocations: usize = snapshot.rows.iter().filter(|row|
            row.key.space == cuteafd_ffi::memory_ledger::Space::Pinned
                && row.key.owner == Some(KV_BMS_SEAL_UPLOAD_OWNER)).map(|row| row.allocations).sum();
        ensure!(allocated_pinned == admitted_pinned && allocations == 2 * rank_storages.iter().flatten().count(),
            "dense Qwen BMS pinned mirrors differ from admitted bytes/backings");
        let rht128_digest = rht128_identity_digest(&arena_identities)?;
        let any_rotated = bms.rotated() && cfg.full_layer_count() > 0;
        ensure!(
            rht128_digest.is_some() == any_rotated,
            "dense Qwen RHT-128 digest presence ({}) disagrees with rotated BMS layout {}",
            rht128_digest.is_some(),
            bms.label()
        );
        Ok(Self { sealer, slots, ranks: rank_storages, rht128_digest })
    }

    pub(super) fn plan_prefill(&self, rows: usize, slot: i32, plan: &PrefillSealer) -> Result<PreparedPlan<'_, 'a>> {
        check_prefill_extent(rows, slot, self.slots, plan)?;
        self.sealer.plan_prefill(&[plan])
    }

    pub(super) fn plan_commit(&self, seals: &[BmsSeal]) -> Result<PreparedPlan<'_, 'a>> {
        check_commit_slots(self.slots, seals)?;
        self.sealer.plan_commit(seals)
    }

    pub(super) fn issue<'s>(&'s self, plan: PreparedPlan<'s, 'a>) -> Result<PreparedScope<'s, 'a>> {
        self.sealer.issue(plan)
    }

    /// The prepared rank list omits ranks which own no full-attention layers.
    pub(super) fn prepared_rank(&self, owner: usize) -> Result<usize> {
        ensure!(self.rank(owner).is_some(), "dense Qwen BMS missing rank {owner}");
        Ok(self.ranks[..owner].iter().flatten().count())
    }

    pub(super) fn rank(&self, owner: usize) -> Option<&DenseBmsRankStorage<'a>> {
        self.ranks.get(owner).and_then(Option::as_ref)
    }

    pub(super) fn upload_staging_slots(
        &self,
        positions: &[i64],
        slots: &[i32],
        prefill: Option<(&Range<usize>, usize)>,
    ) -> Result<()> {
        self.upload_computed_slots(&staging_slots(positions, slots, prefill)?)
    }

    pub(super) fn upload_computed_slots(&self, computed: &[i32]) -> Result<()> {
        for rank in self.ranks.iter().flatten() {
            rank.upload_staging_slots(computed)?;
        }
        Ok(())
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

    pub(super) fn verify_allocated(&self, rank_idx: usize, expected: Option<DenseBmsRank>) -> Result<()> {
        match (self.rank(rank_idx), expected) {
            (None, None) => Ok(()),
            (Some(actual), Some(plan)) => {
                let expected_bytes = [
                    usize::try_from(plan.staging_bytes()?)?,
                    usize::try_from(plan.launch_rows_bytes()?)?,
                    usize::try_from(plan.seal_list_bytes()?)?,
                    usize::try_from(plan.staging_slots_bytes())?,
                ];
                ensure!(
                    actual.allocated_bytes() == expected_bytes,
                    "dense Qwen rank {rank_idx} BMS allocations {:?} differ from admitted {expected_bytes:?}",
                    actual.allocated_bytes()
                );
                ensure!(
                    actual.rht128.bytes() as u64 == plan.rht128_bytes,
                    "dense Qwen rank {rank_idx} RHT-128 arena ({} B) differs from admitted {} B",
                    actual.rht128.bytes(),
                    plan.rht128_bytes
                );
                Ok(())
            }
            (actual, expected) => anyhow::bail!(
                "dense Qwen rank {rank_idx} BMS presence mismatch: allocated={}, admitted={}",
                actual.is_some(),
                expected.is_some()
            ),
        }
    }
}

// Each dense prefill call enqueues one bounded unit and finishes all local and
// peer layer issuers before returning. Split logical prefills repeat that call.
fn check_prefill_extent(rows: usize, slot: i32, slots: usize, plan: &PrefillSealer) -> Result<()> {
    ensure!((1..=cuteafd_loader::placement::families::qwen3_5::PREFILL_ROWS).contains(&rows)
        && usize::try_from(slot).is_ok_and(|slot| slot < slots), "dense Qwen BMS prefill exceeds admitted rows/slot");
    let [before, after] = plan.lists();
    ensure!(before.iter().chain(after).all(|seal| seal.slot == slot), "dense Qwen BMS member slot mismatch");
    Ok(())
}

fn check_commit_slots(slots: usize, seals: &[BmsSeal]) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    ensure!(seals.iter().all(|seal| seal.start == FROM_STAGING
        && usize::try_from(seal.slot).is_ok_and(|slot| slot < slots)
        && seen.insert(seal.slot)), "dense Qwen BMS commit exceeds admitted per-slot page seals");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaBmsKvLayout, PhysicalKvLayout};
    use cuteafd_loader::families::qwen::{GdnGeometry, GdnOutputGate, HybridAttention};

    fn qwen38_cfg() -> Qwen35Config {
        let mut attention = Vec::with_capacity(64);
        for i in 0..64 {
            attention.push(if (i + 1) % 4 == 0 {
                HybridAttention::Full
            } else {
                HybridAttention::Gdn
            });
        }
        Qwen35Config {
            hidden: 5120,
            intermediate: 17408,
            vocab: 248320,
            attention,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            gdn: GdnGeometry {
                key_heads: 16,
                value_heads: 48,
                key_dim: 128,
                value_dim: 128,
                conv_kernel: 4,
                output_gate: GdnOutputGate::Silu,
            },
            rope_dim: 64,
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
            max_context: 262144,
            mtp_layers: 1,
            tied_embeddings: false,
        }
    }

    #[test]
    fn dense_qwen_bms_programs_match_upstream_sparkinfer_exports() {
        for prefix in ["qwen35", "qwen38"] {
            for &layout in GqaRowServingLayout::ALL {
                assert!(programs(prefix, layout).is_empty(), "{prefix} {layout}");
                assert_eq!(require_programs(prefix, layout, |_| false), Ok(()));
            }
            for (layout, suffix, choice) in [
                (GqaRowServingLayout::I4m, "_kv_i4m", "i4m"),
                (GqaRowServingLayout::I8I4m, "_kv_i8_i4m", "i8:i4m"),
            ] {
                let want = vec![
                    format!("{prefix}_attn_post{suffix}"),
                    format!("{prefix}_full_gqa{suffix}_m64"),
                    format!("{prefix}_full_gqa{suffix}_m4096"),
                    format!("{prefix}_bms_seal{suffix}"),
                    format!("{prefix}_bms_seal_from{suffix}"),
                ];
                assert_eq!(programs(prefix, layout), want);
                let err = require_programs(prefix, layout, |_| false).unwrap_err();
                assert_eq!(err.family, "qwen3_5");
                assert_eq!(err.key, "GQA_KV_CACHE");
                assert_eq!(err.choice, choice);
                assert_eq!(err.missing, want.join(", "));
                assert_eq!(require_programs(prefix, layout, |name| want.iter().any(|w| w == name)), Ok(()));
            }
        }
    }

    #[test]
    fn dense_qwen_bms_staging_slots_skip_interior_pages_and_guard_crossings() -> Result<()> {
        let pos: Vec<i64> = (0..130).collect();
        let slots = vec![1i32; 130];
        let unit = 0..130;
        let out = staging_slots(&pos, &slots, Some((&unit, 130)))?;
        assert!(out[..128].iter().all(|&s| s == -1));
        assert!(out[128..].iter().all(|&s| s == 1));

        // Mid-page resume 70..128 of call ending at 256: every row stages in slot 0.
        let rpos: Vec<i64> = (70..128).collect();
        let rslots = vec![0i32; 58];
        let runit = 70..128;
        let out = staging_slots(&rpos, &rslots, Some((&runit, 256)))?;
        assert!(out.iter().all(|&s| s == 0));

        // Decode/verify: each active row stages in its slot; an unclamped raw launch crossing a
        // 64-token page for the same slot fails closed (SparkInfer `attn_post` ABI & RFC #402 C5).
        assert_eq!(staging_slots(&[62, 63, 64, -1], &[0, 0, 1, 2], None)?, vec![0, 0, 1, -1]);
        assert!(staging_slots(&[63, 64], &[0, 0], None).is_err());
        Ok(())
    }

    #[test]
    fn dense_qwen_bms_page_straddling_verify_and_decode_clamp_stage_and_seal_cleanly() -> Result<()> {
        use crate::shared::bms_seal::{
            append_pieces, commit_seals, seal_commits, BmsSeal, RecordingSealer, SealSite, FROM_STAGING,
        };
        use crate::shared::draft::length::DraftLength;

        // 1. Serving backend overrides `Backend::bms_sealer` (not the default `None` trait body)
        //    so `shared::qwen::scheduler` activates RFC #402 C5 clamping, `append_pieces`, and seals.
        let serve_src = include_str!("serve.rs");
        assert!(serve_src.contains("fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer>"));

        // 2. Speculative verify window (draft_len=3 -> 4 rows) starting at pos=62 or pos=63:
        //    the page clamp keeps the launch inside page 0, commit seals page 0 once, and the next
        //    launch stages page 1 cleanly with zero error.
        let units = [10u32, 11];
        for start in [62usize, 63] {
            let sealer = RecordingSealer::default();
            let drafts = 3usize.min(DraftLength::page_clamp(true, start));
            let first_end = start + 1 + drafts;
            assert_eq!(first_end, 64, "clamped verify window ends on page 0 boundary for start={start}");
            let first_pos: Vec<i64> = (start..first_end).map(|p| p as i64).collect();
            let first_slots = vec![0i32; first_pos.len()];
            assert_eq!(staging_slots(&first_pos, &first_slots, None)?, first_slots);
            seal_commits(&sealer, &commit_seals(0, &units, 64, start, first_end)?)?;
            assert_eq!(
                sealer.launches.take(),
                [(SealSite::Commit, vec![BmsSeal { slot: 0, unit: 10, row: 0, start: FROM_STAGING }])]
            );
            // Subsequent verify window on page 1 (pos 64..68) stages cleanly into slot 0.
            let next_drafts = 3usize.min(DraftLength::page_clamp(true, first_end));
            assert_eq!(next_drafts, 3);
            let next_pos: Vec<i64> = (first_end..first_end + 1 + next_drafts).map(|p| p as i64).collect();
            let next_slots = vec![0i32; next_pos.len()];
            assert_eq!(staging_slots(&next_pos, &next_slots, None)?, next_slots);
        }

        // 3. Multi-row decode append across [63, 64] (and 62..66) splits at the 64-token boundary
        //    via `append_pieces`, stages each piece cleanly, and seals page 0 between pieces.
        for range in [63..65usize, 62..66] {
            let sealer = RecordingSealer::default();
            let pieces: Vec<_> = append_pieces(range.clone(), true).collect();
            assert_eq!(pieces, vec![range.start..64, 64..range.end]);
            for piece in &pieces {
                let pos: Vec<i64> = piece.clone().map(|p| p as i64).collect();
                let slots = vec![0i32; pos.len()];
                assert_eq!(staging_slots(&pos, &slots, None)?, slots);
                seal_commits(&sealer, &commit_seals(0, &units, 64, piece.start, piece.end)?)?;
            }
            assert_eq!(
                sealer.launches.take(),
                [(SealSite::Commit, vec![BmsSeal { slot: 0, unit: 10, row: 0, start: FROM_STAGING }])]
            );
        }
        Ok(())
    }

    #[test]
    fn dense_qwen_bms_rank_geometry_and_mark_bytes_match_sparkinfer() -> Result<()> {
        let cfg = qwen38_cfg();
        let full_layers = cfg.full_layer_count();
        assert_eq!(full_layers, 16);
        for (layout, bms, stride, channels) in [
            (GqaRowServingLayout::I4m, GqaBmsKvLayout::I4m, 74_880usize, 2048usize),
            (GqaRowServingLayout::I8I4m, GqaBmsKvLayout::I8I4m, 106_560, 1024),
        ] {
            let geom = seal_owner(&cfg, layout)?.geometry();
            assert_eq!(geom.page.stride(), stride);
            assert_eq!(geom.channels, channels);
            assert_eq!(geom.kv_format, bms.label());
            assert_eq!(layout.page_bytes(cfg.kv_heads, cfg.head_dim, 64), stride);
            assert_eq!(cfg.full_kv_page_bytes(layout, 64), full_layers * stride);
            let rank = DenseBmsRank::for_layers(&cfg, full_layers, 8, layout)?.unwrap();
            assert_eq!(rank.staging_bytes()?, (8 * full_layers * 64 * channels * 2) as u64);
            assert_eq!(rank.launch_rows_bytes()?, (4096 * channels * 2) as u64);
            assert_eq!(rank.seal_list_bytes()?, ((16 + 4096 / 64) * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES) as u64);
            assert_eq!(rank.staging_slots_bytes(), (4096 * 4) as u64);
            assert_eq!(rank.mark_segment().bytes(), full_layers * 64 * channels * 2);
        }
        Ok(())
    }

    #[test]
    fn dense_qwen_bms_prepared_extent_and_commit_slots() -> Result<()> {
        use crate::shared::bms_seal::commit_seals;
        let pages: Vec<u32> = (0..65).collect();
        let plan = unit_sealer(7, &pages, 0..4096, 4096)?;
        check_prefill_extent(4096, 7, 8, &plan)?;
        assert!(check_prefill_extent(4097, 7, 8, &plan).is_err());
        assert!(check_prefill_extent(4096, 8, 8, &plan).is_err());
        assert!(check_prefill_extent(4096, 6, 8, &plan).is_err());
        let seals = commit_seals(7, &pages, 64, 63, 64)?;
        check_commit_slots(8, &seals)?;
        check_commit_slots(8, &[])?;
        assert!(check_commit_slots(7, &seals).is_err());
        let duplicated = [seals[0], seals[0]];
        assert!(check_commit_slots(8, &duplicated).is_err());
        Ok(())
    }

    #[test]
    fn dense_qwen_seal_exports_bind_through_shared_owner_and_ffi_validator() -> Result<()> {
        let cfg = qwen38_cfg();
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/gqa_bms_seal_programs_qwen_dd15198a.json"
        ))?;
        let entries = manifest["programs"].as_array().context("programs array")?;
        for prefix in ["qwen35", "qwen38"] {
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
                    full_entry["family"] = serde_json::json!(prefix);
                    full_entry["op"] = serde_json::json!(if from { "bms_seal_from" } else { "bms_seal" });
                    full_entry["capacity_rows"] = serde_json::json!(if from { 4096u64 } else { 64u64 });
                    full_entry["params"] = serde_json::json!({
                        "kv_format": layout.label(),
                        "mode": cuteafd_core::bms_seal_abi(from).2,
                    });
                    cuteafd_ffi::qwen_dense::validate_record_entry(name, &full_entry)?;
                    let native = cuteafd_loader::placement::families::qwen3_5::NativeProgram {
                        name: spec.name,
                        pointers: spec.pointers,
                        scalar_kinds: spec.scalar_kinds,
                        scratch: spec.scratch,
                        capacity_rows: u64::from(spec.capacity_rows),
                        geometry: spec.geometry,
                    };
                    let op = if from { "bms_seal_from" } else { "bms_seal" };
                    cuteafd_loader::placement::families::qwen3_5::validate(&cfg, op, 0, layout, &native)?;
                    cuteafd_loader::placement::families::qwen3_5::validate_abi(op, 0, &native, layout)?;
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
