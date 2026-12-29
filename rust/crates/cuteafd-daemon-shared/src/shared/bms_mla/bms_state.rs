//! The GLM 5.3 / Mistral Large 4 engine's BMS latent pages (#419 stage 1): one GPU's open-page
//! staging, launch rows, seal list and writer staging-slot tables (each allocated under its
//! named owner, byte-exact against admission's [`GlmBmsCharges`]), the bound seal programs of
//! each latent page geometry, and the BMS operands of the step in flight.
//!
//! Every latent owner's K1 writer is fused with BMS staging (`glm_producer_bf16`,
//! `{glm,glm2}_stage_rank_pack`, `ml4_rank_pack{,_nope}`): after its K1 operands it takes this
//! layer's staging at slot 0, the launch's per-row `staging_slots` and the launch rows
//! ([`GlmBms::writer`]). The shared open-page writer program is bound (the launch gate checks
//! it) but never launched. Seals run eagerly on the engine stream through one
//! [`ProgramSealer`] over one [`RankSealer::mla`] per page geometry (ML4: RoPE and NoPE), both
//! on that stream and sharing the seal list and launch rows: around each prefill attention
//! ([`GlmBms::seal_prefill`]) and after each decode/verify host commit ([`GlmBms::seal_commits`]).
use super::bms::{launch_seals, page_programs, staging_slots, LatentOwners, LatentSeals, LayerSeals, Member};
use super::bms_slots::{BmsSlots, SlotPool};
use crate::shared::bms_kernels::{bind_mla, writer_scalars, MlaOpenWrite, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer,
    SealPages, WRITER_POINTERS};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::{BmsOwner, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_ROWS, KV_BMS_STAGING_OWNER,
    KV_BMS_STAGING_SLOTS_OWNER};
use cuteafd_ffi::programs::{Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm5::families::glm5::GlmDsaConfig;
use cuteafd_loader_glm5::placement::families::glm5::buffers::GlmBmsCharges;
use std::cell::RefCell;
use std::ffi::c_void;
use std::ops::Range;

/// The BMS operands of one step: each row's staging slot and, in prefill, the unit's seals.
struct Step {
    slots: Vec<i32>,
    /// A prefill launch (writers fill the launch rows) with its seals.
    prefill: Option<PrefillSealer>,
}

/// One GPU's BMS pages ([`GlmBms::new`]).
pub struct GlmBms<'a> {
    /// Declared first, so it drops before the storage it seals (`RankSealer::mla`'s contract).
    sealer: ProgramSealer<'a>,
    /// The bound open-page writers: checked and loaded, never launched (the writers are fused).
    _writers: Vec<MlaOpenWrite<'a>>,
    owners: LatentOwners,
    sites: LayerSeals,
    charges: GlmBmsCharges,
    /// Per owner ordinal, its staging layer on this GPU (the held owners in order).
    staging_layer: Vec<Option<usize>>,
    /// Launch rows one prefill unit's writers fill: the first (only) wave region.
    region_rows: usize,
    staging: Allocation<'a>,
    rows: Allocation<'a>,
    _list: Allocation<'a>,
    /// The writers' staging-slot tables: a decode or verify step's, then a prefill unit's.
    tables: [Allocation<'a>; 2],
    stream: *mut c_void,
    slots: SlotPool,
    step: RefCell<Option<Step>>,
}

/// The memory tag of a BMS allocation: its shared owner name (`kv bms open pages`, `kv bms launch
/// rows`, `kv bms seal list`, `kv bms staging slots`), the names `/v1/memory` reports for every BMS
/// family, under admission's category for it (the staging-slot tables are workspace, the rest KV).
pub fn owner_tag(owner: BmsOwner) -> Tag {
    if owner == BmsOwner::StagingSlots { Tag::workspace(owner.name()) } else { Tag::kv(owner.name()) }
}

/// Allocate `bytes` on `device` under the BMS owner `owner`, zeroed (shared with GLM 5.3
/// Flash's BMS pages).
pub fn allocate<'a>(device: Device<'a>, owner: BmsOwner, bytes: u64) -> Result<Allocation<'a>> {
    let allocation = Allocation::bms(device, owner, usize::try_from(bytes)?, owner_tag(owner))?;
    device.run(|| device.library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes))?;
    Ok(allocation)
}

impl<'a> GlmBms<'a> {
    /// Allocate, bind and plan one GPU's BMS pages: `holds` its attention layers (model order;
    /// stage 1 holds every loaded layer), `pools` each model layer's latent pool, prefill units
    /// of `unit_rows` rows, `waves` of them admitted (stage 1 launches one region). Each owner's
    /// bytes are checked against admission's charges through the memory ledger.
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, cfg: &GlmDsaConfig, holds: &[bool],
        pools: &[Buffer], unit_rows: usize, waves: usize) -> Result<Self> {
        ensure!(cfg.kv_cache.is_bms(), "GLM BMS pages of a {} launch", cfg.kv_cache);
        ensure!(waves == 1, "GLM BMS stage 1 prefills one unit at a time, not {waves} waves");
        ensure!(pools.len() == holds.len(), "GLM BMS needs one latent pool per held layer");
        let owners = LatentOwners::of(cfg)?;
        let mut held = 0;
        let staging_layer: Vec<Option<usize>> = owners.view(holds, None).iter()
            .map(|layer| layer.map(|_| { held += 1; held - 1 })).collect();
        let shape = cuteafd_loader_placement::placement::planner::PrefillShape { rows: u64::try_from(unit_rows)?, waves: u64::try_from(waves)? };
        let charges = GlmBmsCharges::new(held, Some(shape)).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let region_rows = unit_rows.max(cuteafd_loader_glm5::serving_capacity::glm_graphs::DECODE_ROWS);
        ensure!(held > 0 && charges.staging.layers == held && region_rows <= charges.launch.rows,
            "GLM BMS charges for {held} latent owners and {unit_rows}-row units");
        let [staging_bytes, list_bytes, rows_bytes, slot_bytes] = match charges.owners().map_err(|error| anyhow::anyhow!("{error:?}"))?[..] {
            [(_, staging), (_, list), (_, rows), (_, slots)] => [staging, list, rows, slots],
            _ => anyhow::bail!("GLM BMS charges name four owners"),
        };
        let staging = allocate(device, BmsOwner::OpenPages, staging_bytes)?;
        let rows = allocate(device, BmsOwner::LaunchRows, rows_bytes)?;
        let list = allocate(device, BmsOwner::SealList, list_bytes)?;
        let tables = charges.slot_rows.map(|rows| allocate(device, BmsOwner::StagingSlots, rows as u64 * 4));
        let [decode, prefill] = tables;
        let tables = [decode?, prefill?];
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        let ledger = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id);
        for (owner, bytes) in [(KV_BMS_STAGING_OWNER, staging_bytes), (KV_BMS_LAUNCH_ROWS_OWNER, rows_bytes),
            (KV_BMS_SEAL_LIST_OWNER, list_bytes), (KV_BMS_STAGING_SLOTS_OWNER, slot_bytes)] {
            let allocated = ledger.get(owner).copied().unwrap_or(0) as u64;
            ensure!(allocated == bytes, "GLM {owner} on GPU {}: allocated {allocated} B != admitted {bytes} B", device.id);
        }
        for table in &tables {
            // SAFETY: a live allocation of `device`, reserved on its engine stream before any
            // upload; every reader (the writers) runs on that stream.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(table.buffer, stream) })?;
        }
        // Each page geometry's three programs, in `page_programs`' order (RoPE, then NoPE).
        let names = page_programs(cfg.program_family(), cfg.kv_cache,
            (0..owners.len()).filter_map(|ordinal| owners.owner(ordinal)).map(|(_, rope)| rope));
        let stride = crate::shared::bms_kernels::staging_slot_stride(charges.staging)?;
        let (mut writers, mut ranks) = (Vec::new(), Vec::new());
        for group in names.chunks(3) {
            let owner = group[0].owner;
            ensure!(group.len() == 3 && group.iter().all(|program| program.owner == owner), "GLM BMS programs of one page geometry");
            let names = [group[0].name.clone(), group[1].name.clone(), group[2].name.clone()];
            let MlaPrograms { open_write, seals } = bind_mla(device, programs, &names, owner, unit_rows)?;
            let layers = owners.view(holds, Some(owner.rope())).into_iter().enumerate().map(|(ordinal, layer)| layer.map(|layer| {
                let page = owner.page().stride();
                ensure!(page == cfg.page_bytes(layer), "GLM layer {layer}: BMS page of {page} B, pool page of {} B",
                    cfg.page_bytes(layer));
                Ok(MlaSealLayer { staging: Self::staging_at(&staging, charges, staging_layer[ordinal])?, rows: rows.buffer.ptr,
                    bank: pools[layer] })
            }).transpose()).collect::<Result<Vec<_>>>()?;
            // SAFETY: `stream` is the engine stream of `device`; the seal list, staging and launch
            // rows are this struct's own allocations on `device` (charged above), each layer's
            // staging a view spanning every request slot at `stride`, the rows the widest launch's
            // `[rows, 512]` BF16, and each bank the layer's whole latent pool on `device` (the
            // engine's, which outlives this struct); the sealer is declared first, so it drops
            // before the storage; the seals were bound on `device` after their geometry check.
            let rank = unsafe { RankSealer::mla(device, stream, seals, list.buffer, stride, layers,
                SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS })? }.with_launch_rows(region_rows)?;
            writers.push(open_write);
            ranks.push(rank);
        }
        ensure!(!ranks.is_empty(), "GLM BMS launch without a page geometry");
        let sites = owners.seals(holds);
        Ok(Self { sealer: ProgramSealer::new(ranks), _writers: writers, owners, sites, charges, staging_layer, region_rows,
            staging, rows, _list: list, tables, stream, slots: BmsSlots::pool(charges.slot_rows[0]), step: RefCell::new(None) })
    }

    /// Owner `layer`'s staging at slot 0 (`[slots][layer][64][512]` BF16).
    fn staging_at(staging: &Allocation<'_>, charges: GlmBmsCharges, layer: Option<usize>) -> Result<*mut c_void> {
        let offset = layer.and_then(|layer| charges.staging.offset(0, layer)).context("GLM BMS layer past its staging")?;
        Ok(staging.buffer.ptr.wrapping_byte_add(offset))
    }

    /// The request slots every placement takes from and gives back to.
    pub fn slots(&self) -> &SlotPool { &self.slots }

    /// The open-page segment a prefix mark carries: one request slot's staging, every owner's
    /// `[64][512]` BF16 rows ([`cuteafd_core::BmsStaging::mark_segment`]).
    pub fn mark_segment(&self) -> cuteafd_core::BmsMarkSegment { self.charges.staging.mark_segment() }

    /// Request slot `slot`'s staging, laid out as [`Self::mark_segment`].
    pub fn slot_staging(&self, slot: usize) -> Result<Buffer> {
        let offset = self.charges.staging.offset(slot, 0).context("GLM BMS staging slot out of range")?;
        crate::shared::prefix::view(self.staging.buffer, offset, self.mark_segment().bytes())
    }

    /// Run `body` (one step) with its BMS operands: each row's staging slot `slots`, and a prefill
    /// launch's seals. Cleared afterwards, failed or not.
    pub fn with_step<T>(&self, slots: Vec<i32>, prefill: Option<PrefillSealer>, body: impl FnOnce() -> Result<T>)
        -> Result<T> {
        let table = self.tables[usize::from(prefill.is_some())].buffer;
        ensure!(slots.len() * 4 <= table.bytes, "GLM BMS step of {} rows past its {}-row staging-slot table", slots.len(),
            table.bytes / 4);
        ensure!(self.step.borrow().is_none(), "GLM BMS steps do not nest");
        *self.step.borrow_mut() = Some(Step { slots, prefill });
        let result = body();
        *self.step.borrow_mut() = None;
        result
    }

    /// Upload the step's staging slots for a launch of `rows` rows (its tables' rows: padded rows
    /// stage nothing), in order on the engine stream with the step's other tables.
    pub fn put_slots(&self, library: &cuteafd_ffi::NativeLibrary, rows: usize) -> Result<()> {
        let step = self.step.borrow();
        let step = step.as_ref().context("GLM BMS launch without its staging slots")?;
        ensure!(step.slots.len() <= rows, "GLM BMS staging slots of {} rows for a {rows}-row launch", step.slots.len());
        let mut slots = step.slots.clone();
        slots.resize(rows, -1);
        let table = self.tables[usize::from(step.prefill.is_some())].buffer;
        ensure!(rows * 4 <= table.bytes, "GLM BMS launch of {rows} rows past its staging-slot table");
        let bytes: Vec<u8> = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
        // SAFETY: the table was reserved on this stream at startup and every writer reading it
        // runs on this stream, after this upload.
        unsafe { library.copy_h2d_reserved(table, &bytes, self.stream) }
    }

    /// The BMS operands of model layer `layer`'s fused writer, after its K1 operands
    /// ([`WRITER_POINTERS`]: its staging at slot 0, the step's staging slots, the launch rows)
    /// and its K1 scalars (`staging_slot_stride`, `launch_rows_stride`: 512 in prefill, 0 in
    /// decode and verify). Only latent owners write; outside a BMS step it fails closed.
    pub fn writer(&self, layer: usize) -> Result<([(&'static str, *mut c_void); 3], [Scalar; 2])> {
        let step = self.step.borrow();
        let step = step.as_ref().context("GLM BMS writer outside a BMS step (it would leave its rows unstaged)")?;
        let ordinal = self.owners.ordinal(layer).with_context(|| format!("GLM BMS writer of layer {layer}, which owns no latent"))?;
        let staging = Self::staging_at(&self.staging, self.charges, self.staging_layer[ordinal])?;
        let table = self.tables[usize::from(step.prefill.is_some())].buffer.ptr;
        let pointers = [staging, table, self.rows.buffer.ptr];
        Ok((std::array::from_fn(|index| (WRITER_POINTERS[index], pointers[index])),
            writer_scalars(self.charges.staging, step.prefill.is_some())?))
    }

    /// Model layer `layer`'s prefill seals `before` its attention (its own bank's completed
    /// pages) or after it (the final page of every bank it reads last); nothing in decode.
    pub fn seal_prefill(&self, layer: usize, before: bool) -> Result<()> {
        let step = self.step.borrow();
        let Some(seals) = step.as_ref().and_then(|step| step.prefill.as_ref()) else { return Ok(()) };
        self.seals().prefill(0, layer, seals, before)
    }

    /// Seal every page the commits `(slot, pages, length before, length after)` completed.
    pub fn seal_commits<'p>(&self, commits: impl IntoIterator<Item = (usize, &'p [u32], usize, usize)>) -> Result<()> {
        self.seals().commit(commits)
    }

    fn seals(&self) -> LatentSeals<'_> {
        LatentSeals { ranks: vec![(&self.sealer as &dyn BmsPageSealer, &self.sites)] }
    }

    /// Launch rows one prefill unit writes (the first wave region).
    pub fn region_rows(&self) -> usize { self.region_rows }
}

/// A prefill unit's BMS operands: its rows' staging slots and seals, a member in `slot` on
/// `pages` running `unit` (absolute positions) of a call ending at `end`, from launch row 0.
pub fn prefill_step(slot: usize, pages: &[u32], unit: Range<usize>, end: usize) -> Result<(Vec<i32>, PrefillSealer)> {
    let slots = staging_slots([(slot, unit.clone(), Some(end))])?;
    let seals = launch_seals(&[Member { slot, pages, unit, end, first_row: 0 }], super::PAGE_ROWS)?;
    Ok((slots, seals))
}

/// A decode or verify step's staging slots: each sequence's `count` rows in its request slot.
pub fn decode_slots(sequences: impl IntoIterator<Item = (Option<usize>, usize)>) -> Result<Vec<i32>> {
    let mut slots = Vec::new();
    for (slot, count) in sequences {
        let slot = slot.context("GLM BMS decode of a sequence without a staging slot")?;
        slots.extend(std::iter::repeat_n(i32::try_from(slot)?, count));
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #419: every BMS allocation of GLM 5.3 / ML4 and GLM Flash is tagged with its shared owner
    /// name (what `/v1/memory` reports and what LFM3 and MiMo use), under admission's category,
    /// and no production source of either family names a BMS tag of its own.
    #[test]
    fn bms_allocations_carry_the_shared_owner_names() {
        use crate::shared::memory::MemoryKind;
        for (owner, kind) in [(BmsOwner::OpenPages, MemoryKind::Kv), (BmsOwner::LaunchRows, MemoryKind::Kv),
            (BmsOwner::SealList, MemoryKind::Kv), (BmsOwner::StagingSlots, MemoryKind::Workspace)] {
            assert_eq!(owner_tag(owner), Tag { kind, owner: owner.name() }, "{owner:?}");
        }
        assert_eq!([KV_BMS_STAGING_OWNER, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_SLOTS_OWNER],
            ["kv bms open pages", "kv bms launch rows", "kv bms seal list", "kv bms staging slots"]);
        let shared = [KV_BMS_STAGING_OWNER, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_SLOTS_OWNER];
        let sources = [
            ("glm5/bms_state.rs", include_str!("bms_state.rs").to_owned()),
            ("glm5/bms.rs", include_str!("bms.rs").to_owned()),
            ("glm5/engine.rs", crate::shared::source_paths::read_family_source("glm5", "engine.rs")),
            ("glm5_flash/bms.rs", crate::shared::source_paths::read_family_source("glm5_flash", "bms.rs")),
            ("glm5_flash/engine.rs", crate::shared::source_paths::read_family_source("glm5_flash", "engine.rs")),
        ];
        for (path, source) in sources {
            let production = source.split("\n#[cfg(test)]").next().unwrap();
            // Every tag literal naming BMS memory is a shared owner name.
            for (at, _) in production.match_indices("Tag::") {
                let rest = &production[at..];
                let Some(open) = rest.find("(\"").filter(|open| *open < 24) else { continue };
                let name = &rest[open + 2..][..rest[open + 2..].find('"').unwrap()];
                assert!(!name.contains("bms") || shared.contains(&name), "{path}: BMS tag {name:?}");
            }
            // Every BMS allocation goes through `allocate` with a `BmsOwner`.
            for (at, _) in production.match_indices("allocate(device, ") {
                let owner = production[at + "allocate(device, ".len()..].split(',').next().unwrap();
                assert!(owner.starts_with("BmsOwner::"), "{path}: allocate({owner}, ..)");
            }
        }
    }

    /// The writers' operands follow the shared MLA ABI: the BMS pointers after the K1 operands
    /// in the open-page writer's order of the same roles (staging, then staging slots), and the
    /// staging slot stride every exported seal and writer of the fixture accepts.
    #[test]
    fn writer_operands_follow_the_shared_contract() {
        use cuteafd_core::{BmsStaging, MlaBmsProgram, KV_BMS_MLA_CHANNELS};
        assert_eq!(WRITER_POINTERS, ["staging", "staging_slots", "launch_rows"]);
        let spec = crate::shared::bms_kernels::mla_fixture_spec("glm_mla_bms_open_write_kvi4m_i8");
        let roles: Vec<&str> = spec.pointers.iter().map(String::as_str).filter(|name| WRITER_POINTERS.contains(name)).collect();
        assert_eq!(roles, ["staging", "staging_slots"]);
        let seal = crate::shared::bms_kernels::mla_fixture_spec("ml4_mla_bms_seal_nope_kvi4m");
        assert_eq!(seal.pointers[0], "staging");
        for layers in [1, 63, 78] {
            let staging = BmsStaging::new(64, layers, KV_BMS_MLA_CHANNELS, 64).unwrap();
            let stride = crate::shared::bms_kernels::staging_slot_stride(staging).unwrap();
            assert_eq!(stride, (layers * 64 * 512) as i64);
            assert!(MlaBmsProgram::OpenWrite.scalars_valid(&[stride, 1, 1]) && MlaBmsProgram::Seal.scalars_valid(&[stride, 1, 1]));
            for (prefill, rows) in [(false, 0), (true, 512)] {
                match writer_scalars(staging, prefill).unwrap() {
                    [Scalar::I64(slot), Scalar::I64(launch)] => assert_eq!((slot, launch), (stride, rows)),
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    /// The seal hooks sit where the plan puts them: each layer's before-seal after its writer
    /// and before its reader, its after-seal after the reader (I1: a bank's after-seal is listed
    /// at its last reader, [`LatentOwners::seals`]); a decode round's commit seals after its
    /// accept loop and before the drafter commit, any snapshot or release.
    #[test]
    fn seal_hooks_follow_writers_and_readers() {
        let engine = crate::shared::source_paths::read_family_source("glm5", "engine.rs");
        let body = |name: &str| engine.split(&format!("fn {name}(")).nth(1).unwrap().split("\n    }\n").next().unwrap();
        for (name, writer, reader, after) in [
            ("attention_over", "self.producer(", "glm_sparse_mla_{mode}_{cap}", "self.o_proj("),
            ("ml4_attention_over", "self.ml4_core_producer(", "_sparse_mla{tag}_{mode}_{cap}", "self.ml4_core_o_proj(")] {
            let body = body(name);
            let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("{name}: {needle}"));
            assert!(at(writer) < at("self.seal_bms(index, true)") && at("self.seal_bms(index, true)") < at(reader)
                && at(reader) < at("self.seal_bms(index, false)") && at("self.seal_bms(index, false)") < at(after), "{name}");
        }
        let backend = crate::shared::source_paths::read_family_source("glm5", "backend.rs");
        let helper = backend.split("fn accept_verified(").nth(1).unwrap().split("\n}\n").next().unwrap();
        let at = |needle: &str| helper.find(needle).unwrap_or_else(|| panic!("glm5/backend.rs accept_verified: {needle}"));
        assert!(at("seq.placement.len = seq.start + keep") < at("seal_committed(&commits)?")
            && at("seal_committed(&commits)?") < at("update_drafter(&context)?"));
        let accept = backend.split("fn accept(").nth(1).unwrap().split("\n    fn cancel(").next().unwrap();
        assert!(accept.contains("accept_verified(")
            && accept.contains("self.engine.seal_committed(commits)")
            && accept.contains(".update(context)"));
    }

    #[test]
    fn decode_and_prefill_steps_stage_in_the_request_slot() {
        assert_eq!(decode_slots([(Some(3), 2), (Some(0), 1)]).unwrap(), [3, 3, 0]);
        assert!(decode_slots([(None, 1)]).unwrap_err().to_string().contains("without a staging slot"));
        let pages: Vec<u32> = (10..20).collect();
        let (slots, seals) = prefill_step(4, &pages, 0..128, 128).unwrap();
        assert_eq!(slots, [vec![-1; 64], vec![4; 64]].concat());
        assert!(!seals.is_empty());
        let (slots, seals) = prefill_step(4, &pages, 0..40, 40).unwrap();
        assert_eq!((slots, seals.is_empty()), (vec![4; 40], true));
    }
}
