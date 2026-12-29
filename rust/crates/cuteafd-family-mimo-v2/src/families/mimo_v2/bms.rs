//! MiMo's Design B BMS pages (RFC #402) on the host side of its own serve loop: the programs a
//! BMS launch needs (and the refusal while a build lacks them), the prefill units, per-row
//! staging slots and page seals of one prefill call, the seals after a host commit, and the
//! engine's per-rank open-page staging, launch rows, seal lists and seal programs.
//!
//! Only full-attention layers hold BMS pages; sliding rings and drafters never do. Every
//! request slot is its SWA ring (`MimoPlacement::ring`), which also indexes the staging.
use super::engine::{MimoPlacement, PAGE_ROWS};
use crate::shared::bms_kernels::{bind_seals, require_exported, seal_names, PreparedPlan, PreparedProgramSealer, PreparedRankSealer, PreparedScope, SealLayer, SealOwner};
use crate::shared::bms_seal::{commit_seals, BmsSeal, PrefillSealer, FROM_STAGING};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::{BmsOwner, Tag};
use crate::shared::prefill_pipeline::{sequence_units, Unit};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefill_seals, prefill_stages, prefill_unit_end, BmsKernelsNotExported, BmsStaging, GqaBmsKvLayout,
    KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_UPLOAD_OWNER};
use cuteafd_ffi::programs::Programs;
use cuteafd_loader_mimo_v2::{families::mimo_v2::bms::prefill_span_rows, families::mimo_v2::bms::MimoBmsRank, families::mimo_v2::bms::MimoSealBanks};
use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats};
use std::ffi::c_void;
use std::ops::Range;
use std::rc::Rc;

/// The family named in refusals.
const FAMILY: &str = "mimo_v2";

/// The BMS programs of `layout`: each program family's full-attention record writer and its
/// decode and prefill readers (the P3-C staged names, `{family}_full_qkv_post{suffix}`, ...),
/// and the two page seals of the geometry family whose pages a launch seals (`seal_family`: the
/// whole family on one GPU, the head-split share's under a split). Rotated layouts (`i8:i4mr`)
/// reuse their unrotated base sealer cubins (`i8:i4m`; RFC #493 §2.3).
pub fn program_names(families: &[&str], seal_family: &str, layout: GqaBmsKvLayout) -> Vec<String> {
    let suffix = layout.program_suffix();
    let seal_suffix = layout.unrotated_sealer_base().program_suffix();
    families.iter().flat_map(|family| [format!("{family}_full_qkv_post{suffix}"),
        format!("{family}_full_attention{suffix}_decode_m64"), format!("{family}_full_attention{suffix}_prefill_m4096")])
        .chain(seal_names(seal_family, seal_suffix)).collect()
}

/// Fail closed, before any allocation, unless the manifest exports every BMS program of the
/// selected records; nothing to check for other records.
pub fn require_kernels(kv: MimoKvFormats, families: &[&str], seal_family: &str,
    exported: impl Fn(&str) -> bool) -> Result<(), BmsKernelsNotExported> {
    let Some(layout) = kv.full.bms_layout() else { return Ok(()) };
    require_exported(FAMILY, "GQA_KV_CACHE", layout.label(), &program_names(families, seal_family, layout), exported)
}

/// The prefill units of one call of `span` rows starting at position `start`: the shared plan
/// when every unit satisfies the BMS unit rule (non-final units end on page boundaries, a
/// unit resuming mid-page ends by that page's end), else page-bounded units of at most
/// `unit_rows` rows ([`prefill_unit_end`]) in the same slots. Unit rows are call-relative.
pub fn call_units(start: usize, span: usize, unit_rows: usize, waves: usize, layers: usize) -> Result<Vec<Unit>> {
    let shared = sequence_units(span, unit_rows, waves, layers)?;
    let end = start + span;
    if shared.iter().all(|unit| prefill_seals(start + unit.rows.start..start + unit.rows.end, end).is_ok()) {
        return Ok(shared);
    }
    let mut units = Vec::new();
    let mut first = start;
    while first < end {
        let last = prefill_unit_end(first, end, unit_rows)?;
        let index = units.len();
        units.push(Unit { index, sequence: 0, segments: Vec::new(), rows: first - start..last - start,
            layers: 0..layers, slot: index % waves, barrier: false });
        first = last;
    }
    Ok(units)
}

/// Each row's open-page staging slot in a prefill launch of `unit` (positions) of a call ending
/// at `end`: the request's slot where the writer stages the row, -1 elsewhere.
pub fn prefill_staging_slots(slot: i32, unit: &Range<usize>, end: usize) -> Vec<i32> {
    unit.clone().map(|position| if prefill_stages(position, unit, end) { slot } else { -1 }).collect()
}

/// The seals of one request's prefill launch of `unit` (positions) of a call ending at `end`;
/// MiMo launches each request's rows on their own, from launch row 0.
pub fn launch_seals(placement: &MimoPlacement, unit: Range<usize>, end: usize) -> Result<PrefillSealer> {
    let mut seals = PrefillSealer::default();
    seals.member(placement.ring, &placement.pages, PAGE_ROWS, unit, end, 0)?;
    Ok(seals)
}

/// The seals of every page the commits `(placement, length before)` completed.
pub fn commit_list<'p>(commits: impl IntoIterator<Item = (&'p MimoPlacement, usize)>) -> Result<Vec<BmsSeal>> {
    let mut seals = Vec::new();
    for (placement, before) in commits {
        seals.extend(commit_seals(placement.ring, &placement.pages, PAGE_ROWS, before, placement.len)?);
    }
    Ok(seals)
}

/// One rank's BMS storage, allocated with its KV pages and charged by admission under the
/// named owners (`kv bms open pages`, `kv bms seal list`, `kv bms launch rows`, and
/// `rht128-sign-tables` for rotated `i8:i4mr`).
struct RankStorage<'a> {
    staging: Rc<Allocation<'a>>,
    rows: Rc<Allocation<'a>>,
    list: Rc<Allocation<'a>>,
    /// Single static device sign-table arena for rotated `i8:i4mr` (`0 B` when unrotated).
    rht128: crate::shared::rht128::Rht128SignArena<'a>,
    /// Per BMS layer, the layer's full-attention page pool on this rank.
    pools: Vec<cuteafd_ffi::CuteafdDeviceBuffer>,
}

/// The engine's BMS pages: geometry, per-rank storage and, once bound, one seal program owner
/// per rank (each rank seals on its own stream, between its own writer and attention).
pub struct MimoBms<'a> {
    pub rank: MimoBmsRank,
    pub staging: BmsStaging,
    pub banks: MimoSealBanks,
    pub launch_rows: usize,
    prefill_span: usize,
    /// Backbone layer attention types (global HF indices `0..attention.len()`).
    attention: Vec<MimoAttention>,
    /// Static RHT-128 sign-table plan over global HF backbone layers (V-only for `i8:i4mr`).
    rht128_plan: cuteafd_core::Rht128TablePlan,
    /// Model layer to BMS layer (full-attention layers in order).
    layers: Vec<Option<usize>>,
    /// Prepared-only sealer, dropped before every referenced bank and pool.
    sealer: Option<PreparedProgramSealer<'a>>,
    storage: Vec<RankStorage<'a>>,
}

impl<'a> MimoBms<'a> {
    /// The plan for `attention` (the loaded layers) over one rank's geometry `rank`: `slots`
    /// request slots, unit launches of at most `prefill_rows` rows, a whole prefill
    /// span of at most `prefill_span` and verify steps of `decode_rows`. Exactly what
    /// capacity admission charges.
    pub fn plan(rank: MimoBmsRank, attention: &[MimoAttention], slots: usize, prefill_rows: usize,
        prefill_span: usize, decode_rows: usize)
        -> Result<Self> {
        let prefill_span = prefill_span_rows(prefill_span, prefill_rows)?;
        let launch_rows = prefill_rows.max(decode_rows);
        let mut next = 0;
        let layers = attention.iter().map(|&a| (a == MimoAttention::Full).then(|| { next += 1; next - 1 })).collect();
        ensure!(next == rank.layers, "MiMo BMS layers {next} differ from the admitted {}", rank.layers);
        let rht128_plan = MimoBmsRank::rht128_table_plan(attention, rank.v_dim, Some(rank.layout))?;
        ensure!(
            u64::try_from(rht128_plan.total_bytes())? == rank.rht128_bytes,
            "MiMo RHT_128 sign-table plan {} B differs from admitted {} B",
            rht128_plan.total_bytes(),
            rank.rht128_bytes,
        );
        Ok(Self { rank, staging: rank.staging(slots, decode_rows)?, banks: MimoSealBanks::new(slots, prefill_span)?,
            launch_rows, prefill_span, attention: attention.to_vec(), rht128_plan, layers, sealer: None, storage: Vec::new() })
    }

    /// The BMS layer of model layer `layer` (`None`: a sliding layer).
    pub fn layer(&self, layer: usize) -> Option<usize> { self.layers.get(layer).copied().flatten() }

    /// Allocate the next rank's storage on `device`, uploading any static `RHT_128` sign-table
    /// arena on the rank's existing `stream` (zero additional CUDA streams); `pools` are its
    /// full layers' page pools.
    pub fn allocate(&mut self, device: Device<'a>, stream: &crate::shared::memory::device::Stream<'a>,
        pools: Vec<cuteafd_ffi::CuteafdDeviceBuffer>) -> Result<()> {
        ensure!(pools.len() == self.rank.layers, "MiMo BMS rank needs one pool per BMS layer");
        let launch = cuteafd_core::BmsLaunchRows { rows: self.launch_rows, channels: self.rank.channels };
        let alloc = |bms: BmsOwner, bytes: u64, tag: &'static str| -> Result<Rc<Allocation<'a>>> {
            let owner = bms.name();
            let allocation = Allocation::bms(device, bms, usize::try_from(bytes)?, Tag::kv(tag))?;
            let allocated = cuteafd_ffi::memory_ledger::snapshot().by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id)
                .get(owner).copied().unwrap_or(0) as u64;
            ensure!(allocated == bytes, "MiMo {owner} on GPU {}: allocated {allocated} B != admitted {bytes} B", device.id);
            Ok(Rc::new(allocation))
        };
        let staging = alloc(BmsOwner::OpenPages, self.staging.bytes()?, "mimo/kv-bms-staging")?;
        let rows = alloc(BmsOwner::LaunchRows, launch.bytes()?, "mimo/kv-bms-launch-rows")?;
        // Exactly one backing per rank; the two disjoint views become distinct
        // reserved ordered-upload destinations and retire with this backing.
        let list = alloc(BmsOwner::SealList, self.banks.bytes()?, "mimo/kv-bms-seal-list")?;
        let allocations: usize = cuteafd_ffi::memory_ledger::snapshot().rows.iter().filter(|row|
            row.key.space == cuteafd_ffi::memory_ledger::Space::Device && row.key.device == device.id
                && row.key.owner == Some(KV_BMS_SEAL_LIST_OWNER)).map(|row| row.allocations).sum();
        ensure!(allocations == 1, "MiMo BMS list on GPU {} has {allocations} backings", device.id);
        let rht128 = crate::shared::rht128::Rht128SignArena::load_on_stream(device, stream, self.rht128_plan.clone())?;
        if self.rank.rht128_bytes > 0 {
            let owner = cuteafd_core::RHT128_SIGN_TABLES_OWNER;
            let allocated = cuteafd_ffi::memory_ledger::snapshot().by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id)
                .get(owner).copied().unwrap_or(0) as u64;
            ensure!(allocated == self.rank.rht128_bytes,
                "MiMo {owner} on GPU {}: allocated {allocated} B != admitted {} B", device.id, self.rank.rht128_bytes);
        }
        self.storage.push(RankStorage { staging, rows, list, rht128, pools });
        Ok(())
    }

    /// Resolve `v_signs` pointer for global full-attention layer `global_layer` on `rank`
    /// (`None` for unrotated BMS). Asserts MiMo `i8:i4mr` never populates `k_signs`.
    pub fn rht_v_ptr(&self, rank: usize, global_layer: usize) -> Result<Option<*mut c_void>> {
        if !self.rank.layout.rotated() {
            return Ok(None);
        }
        let storage = self.storage.get(rank).context("MiMo BMS rank without storage")?;
        let ptrs = storage.rht128.layer_ptrs(global_layer)?;
        ensure!(ptrs.k_signs.is_none(), "MiMo i8:i4mr must never rotate K on layer {global_layer}");
        Ok(Some(ptrs.require_v(global_layer)? as *mut c_void))
    }

    /// Canonical prefix-identity digest verified against every rank's loaded `Rht128SignArena`
    /// (`None` for unrotated layouts, `Some` for rotated `i8:i4mr`).
    pub fn rht128_digest(&self, expected_ranks: usize) -> Result<Option<[u8; 32]>> {
        ensure!(
            self.storage.len() == expected_ranks,
            "MiMo BMS rank storage {} differs from engine ranks {expected_ranks}",
            self.storage.len(),
        );
        let mut arenas = MimoBmsRank::rht128_arena_identities(
            &self.attention,
            expected_ranks,
            self.rank.kv_heads,
            self.rank.v_dim,
            Some(self.rank.layout),
        )?;
        for (rank, (storage, arena)) in self.storage.iter().zip(&mut arenas).enumerate() {
            let loaded_sha = (!storage.rht128.plan().is_empty()).then(|| storage.rht128.plan().host_bytes_sha256());
            ensure!(
                loaded_sha == arena.sign_table_sha256,
                "MiMo rank {rank} loaded RHT_128 sign table differs from canonical plan"
            );
            arena.sign_table_sha256 = loaded_sha;
        }
        Ok(cuteafd_core::rht128_identity_digest(&arenas)?)
    }

    /// Ranks with storage.
    pub fn ranks(&self) -> usize { self.storage.len() }

    /// The writer operands of BMS layer `layer` on `rank` after its K1 operands
    /// ([`crate::shared::bms_kernels::WRITER_POINTERS`]): the layer's staging (slot 0), the
    /// launch's per-row staging slots `slots`, and the launch rows.
    pub fn writer_operands(&self, rank: usize, layer: usize, slots: *mut c_void) -> Result<[*mut c_void; 3]> {
        let storage = self.storage.get(rank).context("MiMo BMS rank without storage")?;
        let offset = self.staging.offset(0, layer).context("MiMo BMS layer past its staging")?;
        Ok([storage.staging.buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), slots, storage.rows.buffer.ptr])
    }

    /// The staging geometry (the writers' strides, `bms_kernels::writer_scalars`).
    pub fn staging_layout(&self) -> BmsStaging { self.staging }

    /// The seal owner of every rank's pages: one `[K|V]` row record of the rank's full-attention
    /// heads per token. Checked against the loader's rank geometry.
    pub fn seal_owner(&self) -> Result<SealOwner> {
        let owner = SealOwner::Rows { layout: self.rank.layout, kv_heads: self.rank.kv_heads, k_dim: self.rank.k_dim,
            v_dim: self.rank.v_dim };
        let geometry = owner.geometry();
        ensure!(geometry.page == self.rank.page && geometry.channels == self.rank.channels,
            "MiMo BMS rank geometry differs from its seal geometry");
        Ok(owner)
    }

    /// The `staging_slot_stride` the staging seals take.
    pub fn staging_slot_stride(&self) -> Result<i64> { crate::shared::bms_kernels::staging_slot_stride(self.staging) }

    /// Bind each rank's seal program (`families[rank]`: the program family of its pages) over
    /// its storage, on its stream. Every rank's pages share one geometry.
    pub fn bind(&mut self, programs: &Programs<'a>, families: &[&str], streams: &[*mut c_void]) -> Result<()> {
        ensure!(self.sealer.is_none(), "MiMo BMS seal binding repeated");
        ensure!(families.len() == self.storage.len() && streams.len() == self.storage.len(),
            "MiMo BMS seal binding needs one family and stream per rank");
        let owner = self.seal_owner()?;
        let mut sealers = Vec::with_capacity(self.storage.len());
        for ((storage, family), &stream) in self.storage.iter().zip(families).zip(streams) {
            let device = Device { library: programs.library(), id: storage.staging.buffer.device_id };
            let program = bind_seals(device, programs, family, self.rank.layout.program_suffix(), owner)?;
            // Row pages: one pool per layer, over the packed launch rows every layer reuses.
            let layers = storage.pools.iter().enumerate().map(|(layer, pool)| {
                let offset = self.staging.offset(0, layer).context("MiMo BMS layer past its staging")?;
                Ok(Some(SealLayer { staging: storage.staging.buffer.ptr.wrapping_byte_add(offset),
                    rows: storage.rows.buffer.ptr, pools: vec![*pool] }))
            }).collect::<Result<Vec<_>>>()?;
            let prefill_bytes = usize::try_from(self.banks.prefill_bytes)?;
            let commit_bytes = usize::try_from(self.banks.commit_bytes)?;
            let prefill = crate::shared::prefix::view(storage.list.buffer, 0, prefill_bytes)?;
            let commit = crate::shared::prefix::view(storage.list.buffer, prefill_bytes, commit_bytes)?;
            // SAFETY: the rank stream and both views of its single list backing,
            // staging, launch rows and pools all belong to this device, outlive
            // the prepared sealer, and span the geometry checked above.
            let rank = unsafe { PreparedRankSealer::new(device, stream, program, prefill, commit,
                self.staging_slot_stride()?, layers, self.launch_rows)? };
            sealers.push(rank);
        }
        let sealer = PreparedProgramSealer::new(sealers)?;
        let snapshot = cuteafd_ffi::memory_ledger::snapshot();
        let admitted_pinned = self.banks.bytes()?.checked_mul(u64::try_from(self.storage.len())?)
            .context("MiMo BMS pinned bytes overflow")?;
        let allocated_pinned = snapshot.by_owner(cuteafd_ffi::memory_ledger::Space::Pinned, -1)
            .get(KV_BMS_SEAL_UPLOAD_OWNER).copied().unwrap_or(0) as u64;
        let allocations: usize = snapshot.rows.iter().filter(|row|
            row.key.space == cuteafd_ffi::memory_ledger::Space::Pinned
                && row.key.owner == Some(KV_BMS_SEAL_UPLOAD_OWNER)).map(|row| row.allocations).sum();
        ensure!(allocated_pinned == admitted_pinned && allocations == 2 * self.storage.len(),
            "MiMo BMS pinned mirrors allocated {allocated_pinned} B/{allocations} backings != admitted {admitted_pinned} B/{} mirrors",
            2 * self.storage.len());
        self.sealer = Some(sealer);
        Ok(())
    }

    fn prepared(&self) -> Result<&PreparedProgramSealer<'a>> {
        self.sealer.as_ref().context("MiMo BMS seals are not bound")
    }

    /// Preflight the whole host call, not just the current unit. A multiwave
    /// span has one admitted member across all its units; a packed call has
    /// one plan per distinct request member, with its own writer row origin.
    pub fn plan_prefill(&self, rows: usize, member_slots: &[i32], plans: &[&PrefillSealer])
        -> Result<PreparedPlan<'_, 'a>> {
        check_prefill_extent(rows, self.prefill_span, member_slots, self.staging.slots, plans)?;
        self.prepared()?.plan_prefill(plans)
    }

    /// Validate the clamp's one closed page per committed request and every rank
    /// before entering the guarded device submission.
    pub fn plan_commit(&self, seals: &[BmsSeal]) -> Result<PreparedPlan<'_, 'a>> {
        let mut slots = std::collections::BTreeSet::new();
        ensure!(seals.iter().all(|seal| seal.start == FROM_STAGING
            && usize::try_from(seal.slot).is_ok_and(|slot| slot < self.staging.slots)
            && slots.insert(seal.slot)), "MiMo BMS commit exceeds its admitted request seals");
        self.prepared()?.plan_commit(seals)
    }

    /// Only at a completed host-issue boundary. The existing reserved copy
    /// protects the pinned mirrors; every reader of the device view is on the
    /// same rank stream, and no layer hook can call the legacy uploader.
    pub fn issue<'s>(&'s self, plan: PreparedPlan<'s, 'a>) -> Result<PreparedScope<'s, 'a>> {
        self.prepared()?.issue(plan)
    }

    /// Rank `rank`'s staging slot `slot` (every BMS layer), the bytes a positional mark copies.
    pub fn staging_slot(&self, rank: usize, slot: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        let storage = self.storage.get(rank).context("MiMo BMS rank without storage")?;
        let offset = self.staging.offset(slot, 0).context("MiMo BMS slot past its staging")?;
        crate::shared::prefix::view(storage.staging.buffer, offset, self.staging.slot_bytes()?)
    }
}

/// Pure host admission guard, before either rank may upload the prepared table.
fn check_prefill_extent(rows: usize, span: usize, members: &[i32], slots: usize, plans: &[&PrefillSealer]) -> Result<()> {
    ensure!(rows > 0 && rows <= span && !members.is_empty() && !plans.is_empty(),
        "MiMo BMS prefill exceeds the admitted call span or has no member");
    ensure!(members.len() == 1 || members.len() == plans.len(),
        "MiMo BMS packed call needs one plan per member");
    let mut seen = std::collections::BTreeSet::new();
    ensure!(members.iter().all(|&slot| usize::try_from(slot).is_ok_and(|slot| slot < slots)
        && seen.insert(slot)), "MiMo BMS prefill member slots differ from admission");
    for (index, plan) in plans.iter().enumerate() {
        let slot = members[if members.len() == 1 { 0 } else { index }];
        let [before, after] = plan.lists();
        ensure!(before.iter().chain(after).all(|seal| seal.slot == slot),
            "MiMo BMS prefill plan has a different member slot");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{seal_commits, RecordingSealer, SealSite};
    use crate::shared::draft::length::DraftLength;

    /// The engine's BMS layers are the full-attention layers in model order; every sliding
    /// layer maps to none (its ring keeps its own format and never stages or seals).
    #[test]
    fn bms_layers_are_the_full_attention_layers() {
        use cuteafd_core::{MimoKvLayout, MimoServingKvLayout};
        let cfg = cuteafd_loader_mimo_v2::families::mimo_v2::MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config())
            .unwrap();
        let kv = MimoKvFormats { full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I4m), sliding: MimoKvLayout::Fp8.into() };
        let rank = MimoBmsRank::new(&cfg, kv, cfg.layers).unwrap();
        let bms = MimoBms::plan(rank, &cfg.attention[..cfg.layers], 4, 4096, 16384, 64).unwrap();
        let mut next = 0;
        for (layer, attention) in cfg.attention[..cfg.layers].iter().enumerate() {
            match attention {
                MimoAttention::Full => { assert_eq!(bms.layer(layer), Some(next)); next += 1; }
                MimoAttention::Sliding => assert_eq!(bms.layer(layer), None, "layer {layer}"),
            }
        }
        assert_eq!(next, rank.layers);
        assert!(MimoBms::plan(rank, &cfg.attention[..cfg.layers - 1], 4, 4096, 16384, 64).is_err()
            || cfg.attention[cfg.layers - 1] == MimoAttention::Sliding, "the admitted layers must match");
    }

    #[test]
    fn prepared_host_call_enforces_admitted_span_and_distinct_member_slots() -> Result<()> {
        let mut first = PrefillSealer::default();
        first.member(0, &[5], PAGE_ROWS, 0..64, 64, 0)?;
        let mut second = PrefillSealer::default();
        second.member(1, &[7, 6], PAGE_ROWS, 64..128, 128, 0)?;
        // One plan per member; the existing per-member writer origins are retained.
        let plans = [&first, &second];
        check_prefill_extent(128, 128, &[0, 1], 2, &plans)?;
        assert!(check_prefill_extent(129, 128, &[0, 1], 2, &plans).is_err());
        assert!(check_prefill_extent(128, 128, &[0, 0], 2, &plans).is_err());
        assert!(check_prefill_extent(128, 128, &[0, 2], 2, &plans).is_err());
        assert!(check_prefill_extent(128, 128, &[1, 0], 2, &plans).is_err());
        assert!(check_prefill_extent(128, 128, &[0, 1], 2, &[&first]).is_err());
        // A span may use many units of the same request; only their immutable
        // tables vary, not the admitted request slot.
        let mut later = PrefillSealer::default();
        later.member(0, &[5, 9], PAGE_ROWS, 64..128, 128, 0)?;
        check_prefill_extent(128, 128, &[0], 2, &[&first, &later])?;
        Ok(())
    }

    fn placement(len: usize, pages: usize) -> MimoPlacement {
        MimoPlacement { pages: (0..pages as u32).map(|page| 100 + page).collect(), ring: 3, context: None, len, media: None }
    }

    /// The seal launches of one prefill call of `span` rows at `start`, `layers` BMS layers,
    /// through the engine's unit plan and per-launch sealers.
    fn prefill(start: usize, span: usize, unit_rows: usize, waves: usize, layers: usize)
        -> (Vec<Range<usize>>, Vec<(SealSite, Vec<BmsSeal>)>) {
        let sealer = RecordingSealer::default();
        let at = placement(start, (start + span).div_ceil(64));
        let units = call_units(start, span, unit_rows, waves, 48).unwrap();
        for unit in &units {
            let rows = start + unit.rows.start..start + unit.rows.end;
            let seals = launch_seals(&at, rows.clone(), start + span).unwrap();
            assert_eq!(prefill_staging_slots(3, &rows, start + span).len(), rows.len());
            for layer in 0..layers {
                seals.before_attention(&sealer, layer).unwrap();
                seals.after_attention(&sealer, layer).unwrap();
            }
        }
        (units.iter().map(|unit| unit.rows.clone()).collect(), sealer.launches.into_inner())
    }

    fn from_launch(pages: Range<u32>, unit_start: u32) -> Vec<BmsSeal> {
        pages.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0, start: (64 * page - unit_start) as i32 }).collect()
    }

    fn from_staging(pages: Range<u32>) -> Vec<BmsSeal> {
        pages.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0, start: FROM_STAGING }).collect()
    }

    #[test]
    fn prefill_seals_each_bms_layer_around_its_attention() {
        use SealSite::{PrefillAfter as After, PrefillBefore as Before};
        // 64: page 0 after attention, from staging, in every layer.
        assert_eq!(prefill(0, 64, 4096, 1, 2).1, [(After { layer: 0 }, from_staging(0..1)), (After { layer: 1 }, from_staging(0..1))]);
        // 65: page 0 before attention from the launch's own rows; page 1 stays open.
        assert_eq!(prefill(0, 65, 4096, 1, 2).1, [(Before { layer: 0 }, from_launch(0..1, 0)), (Before { layer: 1 }, from_launch(0..1, 0))]);
        // 128: page 0 before, page 1 after.
        assert_eq!(prefill(0, 128, 4096, 1, 1).1, [(Before { layer: 0 }, from_launch(0..1, 0)), (After { layer: 0 }, from_staging(1..2))]);
        // 8192 in two 4096-row units: every page once; the last after attention.
        let (units, launches) = prefill(0, 8192, 4096, 2, 1);
        assert_eq!(units, [0..4096, 4096..8192]);
        assert_eq!(launches, [(Before { layer: 0 }, from_launch(0..64, 0)), (Before { layer: 0 }, from_launch(64..127, 4096)),
            (After { layer: 0 }, from_staging(127..128))]);
        // Short prompts seal nothing.
        assert!(prefill(0, 40, 4096, 1, 4).1.is_empty());
    }

    #[test]
    fn mid_page_resumes_end_their_first_unit_at_the_page_end() {
        use SealSite::{PrefillAfter as After, PrefillBefore as Before};
        // An exact restore at 100 continues with 300 rows: 100..128 finishes page 1 from staging;
        // the call ends mid-page 6, which stays open.
        let (units, launches) = prefill(100, 300, 4096, 2, 1);
        assert_eq!(units, [0..28, 28..300]);
        assert_eq!(launches, [(Before { layer: 0 }, from_staging(1..2)), (Before { layer: 0 }, from_launch(2..6, 128))]);
        // Ending on a page boundary seals the final page after attention, from staging.
        let (units, launches) = prefill(100, 348, 4096, 2, 1);
        assert_eq!(units, [0..28, 28..348]);
        assert_eq!(launches, [(Before { layer: 0 }, from_staging(1..2)), (Before { layer: 0 }, from_launch(2..6, 128)),
            (After { layer: 0 }, from_staging(6..7))]);
        // The shared plan stays when it already obeys the rule (a page-aligned call).
        assert_eq!(call_units(128, 300, 4096, 2, 48).unwrap(), sequence_units(300, 4096, 2, 48).unwrap());
        // Mid-page staging rows: the resumed page's rows, then only the call's last page.
        assert_eq!(prefill_staging_slots(3, &(100..128), 400), vec![3; 28]);
        let staged = prefill_staging_slots(3, &(128..400), 400);
        assert_eq!((staged[..256].iter().all(|&s| s == -1), staged[256..].iter().all(|&s| s == 3)), (true, true));
        // A resume shorter than its page is one unit, sealing nothing.
        assert_eq!(prefill(100, 20, 4096, 1, 1), (vec![0..20], vec![]));
    }

    #[test]
    fn verify_clamp_and_commit_seals_follow_the_host_commit() {
        // The clamp after the policy cut: no verify window crosses a page end.
        for (position, drafts) in [(0, 63), (1, 62), (47, 16), (62, 1), (63, 0), (64, 63), (127, 0)] {
            assert_eq!(DraftLength::page_clamp(true, position), drafts);
            assert_eq!(DraftLength::page_clamp(false, position), usize::MAX);
        }
        let sealer = RecordingSealer::default();
        // A round verifying 60..64 that keeps 3 rows completes nothing; the next, keeping row 63, page 0.
        let mut request = placement(63, 3);
        let other = placement(130, 3);
        let seals = commit_list([(&request, 60), (&other, 129)]).unwrap();
        assert!(seals.is_empty());
        seal_commits(&sealer, &seals).unwrap();
        request.len = 64;
        let mut other_done = other.clone();
        other_done.len = 192;
        let seals = commit_list([(&request, 63), (&other_done, 130)]).unwrap();
        seal_commits(&sealer, &seals).unwrap();
        assert_eq!(sealer.launches.into_inner(), [(SealSite::Commit, vec![BmsSeal { slot: 3, unit: 100, row: 0, start: FROM_STAGING },
            BmsSeal { slot: 3, unit: 102, row: 0, start: FROM_STAGING }])]);
        // A rewind below a page end seals nothing.
        assert!(commit_list([(&placement(70, 3), 75)]).unwrap().is_empty());
    }

    #[test]
    fn every_bms_value_refuses_until_the_manifest_exports_its_programs() {
        use cuteafd_core::{MimoKvLayout, MimoServingKvLayout};
        let formats = |full| MimoKvFormats { full, sliding: MimoKvLayout::I8.into() };
        for (layout, suffix, seal_suffix) in [
            (GqaBmsKvLayout::I4m, "_kv_i4m", "_kv_i4m"),
            (GqaBmsKvLayout::I8I4m, "_kv_i8_i4m", "_kv_i8_i4m"),
            (GqaBmsKvLayout::I8I4mr, "_kv_i8_i4mr", "_kv_i8_i4m"),
        ] {
            let kv = formats(MimoServingKvLayout::Bms(layout));
            let names = program_names(&["mimop", "mimop2"], "mimop2", layout);
            assert_eq!(names, [format!("mimop_full_qkv_post{suffix}"), format!("mimop_full_attention{suffix}_decode_m64"),
                format!("mimop_full_attention{suffix}_prefill_m4096"), format!("mimop2_full_qkv_post{suffix}"),
                format!("mimop2_full_attention{suffix}_decode_m64"), format!("mimop2_full_attention{suffix}_prefill_m4096"),
                format!("mimop2_bms_seal{seal_suffix}"), format!("mimop2_bms_seal_from{seal_suffix}")]);
            // Today's manifests export none of them: fail closed naming every one.
            let refused = require_kernels(kv, &["mimop", "mimop2"], "mimop2", |name| !name.contains("_kv_i")).unwrap_err();
            assert_eq!((refused.family, refused.choice), ("mimo_v2", layout.label()));
            assert_eq!(refused.missing, names.join(", "));
            assert!(refused.to_string().contains("PROGRAMS.json"));
            // One missing program (the seal) still refuses; all present pass the gate.
            let partial = require_kernels(kv, &["mimof"], "mimof", |name| !name.contains("bms_seal")).unwrap_err();
            assert_eq!(partial.missing, format!("mimof_bms_seal{seal_suffix}, mimof_bms_seal_from{seal_suffix}"));
            assert_eq!(require_kernels(kv, &["mimof"], "mimof", |_| true), Ok(()));
            // A MiMo staged-program inventory keeps them for this record only.
            for name in &names { assert!(kv.program_enabled(name), "{name}"); }
            assert!(names.iter().all(|name| !MimoKvFormats::default().program_enabled(name)));
        }
        // Other records never ask for BMS programs.
        assert_eq!(require_kernels(MimoKvFormats::default(), &["mimof"], "mimof", |_| false), Ok(()));
        assert_eq!(require_kernels(formats(MimoServingKvLayout::Integer(cuteafd_core::GqaRowIntKvLayout::I4)),
            &["mimof"], "mimof", |_| false), Ok(()));
    }
}
