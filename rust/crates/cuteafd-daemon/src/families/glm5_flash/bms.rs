//! GLM 5.3 Flash's BMS latent pages (`MLA_KV_CACHE=i4m`; RFC #402 with the #411 page amendment,
//! #419 stage 1): one GPU's open-page staging, launch rows, seal list and writer staging-slot
//! tables (each allocated under its named owner, byte-exact against admission's
//! [`GlmfBmsCharges`]), the bound seal programs of Flash's one NoPE latent page geometry, and the
//! BMS operands of each step.
//!
//! Flash's MLA layers (11 of 45, between its KDA layers) each own their latent: a BMS page is the
//! 64-row MLA page itself (64 `i4` records, then four 272 B headers). A request stages its open
//! page in its KDA state slot ([`super::engine::GlmfPlacement::slot`]), which admission already
//! sizes the staging by, so the staging rides with the KDA state: zeroed with it, copied with it
//! and carried by every prefix mark (review I2: restores are exact, so a mark holds the open
//! page's staged rows, its stale rows zero-filled).
//!
//! Both writers are fused with BMS staging (`glmf_mla_producer` with FP8 weights and the core
//! path's `glmf_stage_rank_norm`): after their K1 operands they take this layer's staging at slot
//! 0, the step's per-row `staging_slots` and the launch rows ([`GlmfBms::writer`]). The shared
//! open-page writer program is bound (the launch gate checks it) but never launched. Seals run
//! eagerly on the engine stream through one [`ProgramSealer`] over one [`RankSealer::mla`]: around
//! each MLA layer's prefill attention ([`GlmfBms::seal_prefill`]; Flash has no shared-latent
//! reader, so a layer is its own bank's last reader) and after each decode/verify host commit
//! ([`GlmfBms::seal_commits`]).
//!
//! Stage 1 serves one GPU holding every MLA layer, graphless, one unpacked prefill unit at a
//! time, decode steps of at most 64 rows; the launch gate (`select_launch`) refuses every other
//! setup before anything is allocated and [`super::engine::GlmfEngine::bind_bms`] keeps to it.
use super::super::glm5::bms::{launch_seals, page_programs, Member};
use super::super::glm5::bms_state::allocate;
use crate::shared::bms_kernels::{bind_mla, writer_scalars, MlaOpenWrite, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer,
    SealPages, WRITER_POINTERS};
use crate::shared::bms_seal::{commit_seals, seal_commits, BmsPageSealer, BmsSeal, PrefillSealer};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::Tag;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_ROWS, KV_BMS_STAGING_OWNER,
    KV_BMS_STAGING_SLOTS_OWNER};
use cuteafd_ffi::programs::{Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::glm5_flash::{GlmNextAttention, GlmNextConfig};
use cuteafd_loader::placement::families::glm5_flash::GlmfBmsCharges;
use std::ffi::c_void;
use std::ops::Range;

/// The one global index of a launch's MLA layers (review N1): per model layer, its MLA ordinal
/// (`None` on a KDA layer), and per ordinal its model layer. A seal names a BMS layer by its
/// ordinal; a rank's view derives from this index ([`Self::view`]), never from a list compacted
/// on its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MlaOrdinals {
    ordinal: Vec<Option<usize>>,
    layers: Vec<usize>,
}

impl MlaOrdinals {
    /// Each model layer's kind (`true`: MLA).
    pub(crate) fn new(mla: impl IntoIterator<Item = bool>) -> Self {
        let (mut ordinal, mut layers) = (Vec::new(), Vec::new());
        for (layer, mla) in mla.into_iter().enumerate() {
            ordinal.push(mla.then(|| { layers.push(layer); layers.len() - 1 }));
        }
        Self { ordinal, layers }
    }

    /// The MLA layers of `cfg` (every model layer, loaded or not).
    pub(crate) fn of(cfg: &GlmNextConfig) -> Self {
        Self::new(cfg.attention.iter().map(|&attention| attention == GlmNextAttention::Mla))
    }

    /// MLA layers: the BMS layers a seal names.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize { self.layers.len() }

    /// The MLA ordinal of model layer `layer` (`None`: a KDA layer, or past the model).
    pub(crate) fn ordinal(&self, layer: usize) -> Option<usize> { self.ordinal.get(layer).copied().flatten() }

    /// The view of a rank holding the attention of layers `holds` (model order, possibly fewer
    /// than every layer): per ordinal, its model layer when the rank holds it, else `None`.
    pub(crate) fn view(&self, holds: &[bool]) -> Vec<Option<usize>> {
        self.layers.iter().map(|&layer| holds.get(layer).copied().unwrap_or(false).then_some(layer)).collect()
    }
}

/// One GPU's BMS pages ([`GlmfBms::new`]).
pub(crate) struct GlmfBms<'a> {
    /// Declared first, so it drops before the storage it seals (`RankSealer::mla`'s contract).
    sealer: ProgramSealer<'a>,
    /// The bound open-page writer: checked and loaded, never launched (the writers are fused).
    _writer: MlaOpenWrite<'a>,
    ordinals: MlaOrdinals,
    charges: GlmfBmsCharges,
    /// Per ordinal, its staging layer on this GPU (the held ordinals in order).
    staging_layer: Vec<Option<usize>>,
    staging: Allocation<'a>,
    rows: Allocation<'a>,
    _list: Allocation<'a>,
    /// The writers' staging-slot tables: a decode or verify step's, then a prefill unit's.
    tables: [Allocation<'a>; 2],
    stream: *mut c_void,
}

impl<'a> GlmfBms<'a> {
    /// Allocate, bind and plan one GPU's BMS pages: `holds` its resident MLA layers (model order;
    /// stage 1 holds every one), `pools` each model layer's record pool (`None` on KDA layers),
    /// `slots` KDA state slots, decode steps of `decode_rows` rows, prefill units of `unit_rows`
    /// rows, `waves` of them admitted (stage 1: one). Each owner's bytes are checked against
    /// admission's charges through the memory ledger.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, cfg: &GlmNextConfig, holds: &[bool],
        pools: &[Option<Buffer>], slots: usize, decode_rows: usize, unit_rows: usize, waves: usize) -> Result<Self> {
        ensure!(cfg.kv_cache.is_bms(), "GLM Flash BMS pages of a {} launch", cfg.kv_cache);
        ensure!(waves == 1, "GLM Flash BMS stage 1 prefills one unit at a time, not {waves} waves");
        ensure!(pools.len() == holds.len(), "GLM Flash BMS needs one record pool entry per loaded layer");
        let ordinals = MlaOrdinals::of(cfg);
        let mut held = 0;
        let staging_layer: Vec<Option<usize>> = ordinals.view(holds).iter()
            .map(|layer| layer.map(|_| { held += 1; held - 1 })).collect();
        ensure!(held > 0, "GLM Flash BMS launch without a resident MLA layer");
        let charges = GlmfBmsCharges::new(held as u64, slots as u64, decode_rows as u64, (unit_rows * waves) as u64)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let region_rows = unit_rows.max(decode_rows);
        ensure!(charges.staging.layers == held && charges.staging.slots == slots && region_rows <= charges.launch.rows,
            "GLM Flash BMS charges for {held} MLA layers, {slots} slots and {unit_rows}-row units");
        let [staging_bytes, list_bytes, rows_bytes, slot_bytes] = match charges.owners().map_err(|error| anyhow::anyhow!("{error:?}"))?[..] {
            [(_, staging), (_, list), (_, rows), (_, slots)] => [staging, list, rows, slots],
            _ => anyhow::bail!("GLM Flash BMS charges name four owners"),
        };
        let staging = allocate(device, KV_BMS_STAGING_OWNER, staging_bytes, Tag::kv("glmf/kv-bms-staging"))?;
        let rows = allocate(device, KV_BMS_LAUNCH_ROWS_OWNER, rows_bytes, Tag::kv("glmf/kv-bms-launch-rows"))?;
        let list = allocate(device, KV_BMS_SEAL_LIST_OWNER, list_bytes, Tag::kv("glmf/kv-bms-seal-list"))?;
        let [decode, prefill] = charges.slot_rows.map(|rows| allocate(device, KV_BMS_STAGING_SLOTS_OWNER, rows as u64 * 4,
            Tag::workspace("glmf/kv-bms-staging-slots")));
        let tables = [decode?, prefill?];
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        let ledger = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id);
        for (owner, bytes) in [(KV_BMS_STAGING_OWNER, staging_bytes), (KV_BMS_LAUNCH_ROWS_OWNER, rows_bytes),
            (KV_BMS_SEAL_LIST_OWNER, list_bytes), (KV_BMS_STAGING_SLOTS_OWNER, slot_bytes)] {
            let allocated = ledger.get(owner).copied().unwrap_or(0) as u64;
            ensure!(allocated == bytes, "GLM Flash {owner} on GPU {}: allocated {allocated} B != admitted {bytes} B", device.id);
        }
        for table in &tables {
            // SAFETY: a live allocation of `device`, reserved on its engine stream before any
            // upload; every reader (the writers) runs on that stream.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(table.buffer, stream) })?;
        }
        let names = page_programs("glmf", cfg.kv_cache, [false]);
        let owner = names.first().context("GLM Flash BMS launch without its page programs")?.owner;
        ensure!(names.len() == 3 && names.iter().all(|program| program.owner == owner), "GLM Flash BMS programs of one page geometry");
        let page = owner.page().stride();
        ensure!(page == cfg.records_bytes(KV_BMS_SEAL_ROWS), "GLM Flash BMS page of {page} B, pool page of {} B",
            cfg.records_bytes(KV_BMS_SEAL_ROWS));
        let MlaPrograms { open_write, seals } = bind_mla(device, programs,
            &[names[0].name.clone(), names[1].name.clone(), names[2].name.clone()], owner, unit_rows)?;
        let stride = crate::shared::bms_kernels::staging_slot_stride(charges.staging)?;
        let layers = ordinals.view(holds).into_iter().enumerate().map(|(ordinal, layer)| layer.map(|layer| {
            let bank = pools.get(layer).copied().flatten().with_context(|| format!("GLM Flash MLA layer {layer} without a record pool"))?;
            ensure!(bank.bytes % page == 0, "GLM Flash layer {layer}: a record pool of {} B is not whole {page} B pages", bank.bytes);
            Ok(MlaSealLayer { staging: Self::staging_at(&staging, charges, staging_layer[ordinal])?, rows: rows.buffer.ptr, bank })
        }).transpose()).collect::<Result<Vec<_>>>()?;
        // SAFETY: `stream` is the engine stream of `device`; the seal list, staging and launch rows
        // are this struct's own allocations on `device` (charged above), each layer's staging a view
        // spanning every request slot at `stride`, the rows the widest launch's `[rows, 512]` BF16,
        // and each bank the layer's whole record pool on `device` (the engine's, which outlives this
        // struct); the sealer is declared first, so it drops before the storage; the seals were
        // bound on `device` after their geometry check.
        let rank = unsafe { RankSealer::mla(device, stream, seals, list.buffer, stride, layers,
            SealPages::Whole { pool_rows: KV_BMS_SEAL_ROWS })? }.with_launch_rows(region_rows)?;
        Ok(Self { sealer: ProgramSealer::new(vec![rank]), _writer: open_write, ordinals, charges, staging_layer,
            staging, rows, _list: list, tables, stream })
    }

    /// Staging layer `layer`'s address at slot 0 (`[slots][layer][64][512]` BF16).
    fn staging_at(staging: &Allocation<'_>, charges: GlmfBmsCharges, layer: Option<usize>) -> Result<*mut c_void> {
        let offset = layer.and_then(|layer| charges.staging.offset(0, layer)).context("GLM Flash BMS layer past its staging")?;
        Ok(staging.buffer.ptr.wrapping_byte_add(offset))
    }

    /// The open-page segment a prefix mark of one slot carries (every MLA layer's staging rows).
    pub(crate) fn mark_segment(&self) -> BmsMarkSegment { self.charges.staging.mark_segment() }

    /// KDA slot `slot`'s staging: every MLA layer's 64 open-page rows, contiguous
    /// ([`BmsMarkSegment::bytes`]).
    pub(crate) fn slot_staging(&self, slot: usize) -> Result<Buffer> {
        let offset = self.charges.staging.offset(slot, 0).with_context(|| format!("GLM Flash BMS staging slot {slot}"))?;
        crate::shared::prefix::view(self.staging.buffer, offset, self.mark_segment().bytes())
    }

    /// Upload a step's staging slots (`slots`, one per row; padded rows to `rows` stage nothing)
    /// into the decode (`decode`) or prefill table, in order on the engine stream with the step's
    /// other tables.
    pub(crate) fn put_slots(&self, library: &cuteafd_ffi::NativeLibrary, slots: &[i32], decode: bool, rows: usize) -> Result<()> {
        ensure!(slots.len() <= rows, "GLM Flash BMS staging slots of {} rows for a {rows}-row launch", slots.len());
        let table = self.tables[usize::from(!decode)].buffer;
        ensure!(rows * 4 <= table.bytes, "GLM Flash BMS launch of {rows} rows past its {}-row staging-slot table", table.bytes / 4);
        let bytes: Vec<u8> = slots.iter().copied().chain(std::iter::repeat_n(-1, rows - slots.len()))
            .flat_map(i32::to_le_bytes).collect();
        // SAFETY: the table was reserved on this stream at startup and every writer reading it
        // runs on this stream, after this upload.
        unsafe { library.copy_h2d_reserved(table, &bytes, self.stream) }
    }

    /// The BMS operands of model layer `layer`'s fused writer, after its K1 operands
    /// ([`WRITER_POINTERS`]: its staging at slot 0, the step's staging slots, the launch rows) and
    /// after its K1 scalars (`staging_slot_stride`, `launch_rows_stride`: 512 in prefill, 0 in
    /// decode and verify). Only MLA layers write.
    pub(crate) fn writer(&self, layer: usize, prefill: bool) -> Result<([(&'static str, *mut c_void); 3], [Scalar; 2])> {
        let ordinal = self.ordinals.ordinal(layer).with_context(|| format!("GLM Flash BMS writer of layer {layer}, a KDA layer"))?;
        let staging = Self::staging_at(&self.staging, self.charges, self.staging_layer.get(ordinal).copied().flatten())?;
        let pointers = [staging, self.tables[usize::from(prefill)].buffer.ptr, self.rows.buffer.ptr];
        Ok((std::array::from_fn(|index| (WRITER_POINTERS[index], pointers[index])),
            writer_scalars(self.charges.staging, prefill)?))
    }

    /// Model layer `layer`'s prefill seals of a unit (`seals`), `before` its attention or after it.
    pub(crate) fn seal_prefill(&self, layer: usize, seals: &PrefillSealer, before: bool) -> Result<()> {
        seal_layer(&self.sealer, &self.ordinals, layer, seals, before)
    }

    /// Seal every page the commits `(slot, pages, length before, length after)` completed.
    pub(crate) fn seal_commits<'p>(&self, commits: impl IntoIterator<Item = (usize, &'p [u32], usize, usize)>) -> Result<()> {
        seal_commits(&self.sealer, &commit_list(commits)?)
    }
}

/// Model layer `layer`'s prefill seals through `sealer` (its BMS layer is its MLA ordinal):
/// before its attention the pages the unit completes, after it the call's final page. Nothing on
/// a KDA layer.
pub(crate) fn seal_layer(sealer: &dyn BmsPageSealer, ordinals: &MlaOrdinals, layer: usize, seals: &PrefillSealer, before: bool)
    -> Result<()> {
    let Some(ordinal) = ordinals.ordinal(layer) else { return Ok(()) };
    if before { seals.before_attention(sealer, ordinal) } else { seals.after_attention(sealer, ordinal) }
}

/// The seals of a round's host commits `(slot, pages, before, after)`: each page a commit completed.
pub(crate) fn commit_list<'p>(commits: impl IntoIterator<Item = (usize, &'p [u32], usize, usize)>) -> Result<Vec<BmsSeal>> {
    let mut seals = Vec::new();
    for (slot, pages, before, after) in commits {
        seals.extend(commit_seals(i32::try_from(slot)?, pages, KV_BMS_SEAL_ROWS, before, after)?);
    }
    Ok(seals)
}

/// A placement's 64-row MLA page ids as the seals name them.
pub(crate) fn page_ids(pages: &[i32]) -> Result<Vec<u32>> {
    pages.iter().map(|&page| u32::try_from(page).with_context(|| format!("GLM Flash MLA page {page}"))).collect()
}

/// A prefill unit's BMS operands: its rows' staging slots and seals, a request in KDA slot `slot`
/// on `pages` running `unit` (absolute positions) of a call ending at `end`, from launch row 0.
pub(crate) fn prefill_unit(slot: usize, pages: &[u32], unit: Range<usize>, end: usize) -> Result<(Vec<i32>, PrefillSealer)> {
    let slots = crate::shared::bms_kernels::mla_staging_slots([(slot, unit.clone(), Some(end))])?;
    let seals = launch_seals(&[Member { slot, pages, unit, end, first_row: 0 }], KV_BMS_SEAL_ROWS)?;
    Ok((slots, seals))
}

/// The rows of each unit a BMS prefill call of `span` rows resuming at `start` runs as, one at a
/// time, at most `unit_rows` each ([`crate::shared::bms_seal::call_units`]): a call resuming
/// inside a page finishes that page in its own first unit.
pub(crate) fn prefill_cuts(start: usize, span: usize, unit_rows: usize) -> Result<Vec<usize>> {
    Ok(super::super::glm5::bms::prefill_units(start, span, unit_rows)?.into_iter().map(|unit| unit.len()).collect())
}

/// GLM 5.3 Flash's 45-layer layer mix (11 MLA layers, every fourth) on `i4m` BMS pages (tests of
/// this family's modules).
#[cfg(test)]
pub(crate) fn tests_config() -> GlmNextConfig {
    let mut hf = cuteafd_loader::plan::testing::glm5_flash_config(45);
    hf["text_config"]["layer_types"] = (0..45)
        .map(|l| if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect();
    GlmNextConfig::from_hf(&hf).unwrap().with_kv_cache(cuteafd_core::MlaKvLayout::I4m).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{RecordingSealer, SealSite, FROM_STAGING};

    fn flash() -> GlmNextConfig { tests_config() }

    /// Review N1: one ordinal index over every model layer; a rank's view keeps every ordinal.
    #[test]
    fn one_mla_ordinal_index_with_rank_views() {
        let cfg = flash();
        let ordinals = MlaOrdinals::of(&cfg);
        let mla: Vec<usize> = (0..cfg.layers).filter(|&layer| cfg.attention[layer] == GlmNextAttention::Mla).collect();
        assert_eq!((ordinals.len(), mla.len()), (11, 11));
        for (ordinal, &layer) in mla.iter().enumerate() {
            assert_eq!(ordinals.ordinal(layer), Some(ordinal));
        }
        assert!((0..cfg.layers).filter(|layer| !mla.contains(layer)).all(|layer| ordinals.ordinal(layer).is_none()));
        assert_eq!(ordinals.ordinal(cfg.layers), None);
        let all = vec![true; cfg.layers];
        assert_eq!(ordinals.view(&all), mla.iter().copied().map(Some).collect::<Vec<_>>());
        // A partial golden holding the first 20 layers: every ordinal, none past the held layers.
        let view = ordinals.view(&vec![true; 20]);
        assert_eq!(view.len(), 11);
        assert_eq!(view.iter().flatten().copied().collect::<Vec<_>>(), mla.iter().copied().filter(|&l| l < 20).collect::<Vec<_>>());
    }

    /// The writers' operands follow the shared MLA ABI: the BMS pointers after the K1 operands in
    /// the open-page writer's order of the same roles, and a staging slot stride every exported
    /// Flash seal and writer accepts, at Flash's slots and MLA layers.
    #[test]
    fn writer_operands_follow_the_glmf_exports() {
        use cuteafd_core::MlaBmsProgram;
        assert_eq!(WRITER_POINTERS, ["staging", "staging_slots", "launch_rows"]);
        let spec = crate::shared::bms_kernels::mla_fixture_spec("glmf_mla_bms_open_write_kvi4m");
        let roles: Vec<&str> = spec.pointers.iter().map(String::as_str).filter(|name| WRITER_POINTERS.contains(name)).collect();
        assert_eq!(roles, ["staging", "staging_slots"]);
        for name in ["glmf_mla_bms_seal_kvi4m", "glmf_mla_bms_seal_from_kvi4m"] {
            let spec = crate::shared::bms_kernels::mla_fixture_spec(name);
            assert!(spec.pointers[0] == "staging" || spec.pointers[0] == "launch_rows", "{name}");
        }
        let names: Vec<String> = page_programs("glmf", cuteafd_core::MlaKvLayout::I4m, [false]).into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["glmf_mla_bms_open_write_kvi4m", "glmf_mla_bms_seal_kvi4m", "glmf_mla_bms_seal_from_kvi4m"]);
        let cfg = flash();
        let owner = page_programs("glmf", cfg.kv_cache, [false])[0].owner;
        assert_eq!(owner.page().stride(), cfg.records_bytes(64));
        for (slots, mla) in [(1, 11), (8, 11), (130, 11), (16, 5)] {
            let charges = GlmfBmsCharges::new(mla, slots, 64, 4096).unwrap();
            let stride = crate::shared::bms_kernels::staging_slot_stride(charges.staging).unwrap();
            assert_eq!(stride, (mla * 64 * 512) as i64);
            assert!(MlaBmsProgram::OpenWrite.scalars_valid(&[stride, 1, 1]) && MlaBmsProgram::Seal.scalars_valid(&[stride, 1, 1]));
            for (prefill, rows) in [(false, 0), (true, 512)] {
                match writer_scalars(charges.staging, prefill).unwrap() {
                    [Scalar::I64(slot), Scalar::I64(launch)] => assert_eq!((slot, launch), (stride, rows)),
                    other => panic!("{other:?}"),
                }
            }
            // A slot's staging is one contiguous mark segment of every MLA layer.
            let segment = charges.staging.mark_segment();
            assert_eq!(segment.bytes() as i64, stride * 2);
            assert_eq!(charges.staging.offset(slots as usize - 1, 0), Some(segment.bytes() * (slots as usize - 1)));
            assert_eq!(charges.staging.offset(slots as usize, 0), None);
        }
        assert!(GlmfBmsCharges::new(11, 8, 128, 4096).is_err(), "no wide-decode BMS writer");
    }

    /// The writers' `staging_slots` plane: a prefill row stages unless its unit seals its page from
    /// the launch rows, and every page a unit seals from staging had all its rows staged (64, 65,
    /// 128 and 8192 rows and a mid-page resume); decode and verify rows stage in their KDA slot.
    #[test]
    fn staging_slot_tables_follow_the_seal_plan() {
        let pages: Vec<u32> = (0..200).map(|page| 1000 + page).collect();
        let check = |start: usize, span: usize, unit_rows: usize| -> Vec<Vec<i32>> {
            let end = start + span;
            let mut at = start;
            prefill_cuts(start, span, unit_rows).unwrap().into_iter().map(|rows| {
                let unit = at..at + rows;
                at += rows;
                let (slots, seals) = prefill_unit(5, &pages, unit.clone(), end).unwrap();
                assert_eq!(slots.len(), unit.len());
                let (sealer, ordinals) = (RecordingSealer::default(), MlaOrdinals::new([true]));
                seal_layer(&sealer, &ordinals, 0, &seals, true).unwrap();
                seal_layer(&sealer, &ordinals, 0, &seals, false).unwrap();
                for (_, launch) in sealer.launches.take() {
                    for seal in launch {
                        let first = (seal.unit - 1000) as usize * 64;
                        let expected = if seal.start == FROM_STAGING { 5 } else { -1 };
                        assert!((first..first + 64).filter(|row| unit.contains(row)).all(|row| slots[row - unit.start] == expected),
                            "{start}+{span} {seal:?}");
                    }
                }
                slots
            }).collect()
        };
        assert_eq!(check(0, 64, 4096), [vec![5; 64]]);
        assert_eq!(check(0, 65, 4096), [[vec![-1; 64], vec![5]].concat()]);
        assert_eq!(check(0, 128, 4096), [[vec![-1; 64], vec![5; 64]].concat()]);
        assert_eq!(check(0, 8192, 4096), [vec![-1; 4096], [vec![-1; 4032], vec![5; 64]].concat()]);
        // A resume at 100 finishes page 1 from staging first; the rest stages only its last page.
        assert_eq!(prefill_cuts(100, 300, 4096).unwrap(), [28, 272]);
        assert_eq!(check(100, 300, 4096), [vec![5; 28], [vec![-1; 256], vec![5; 16]].concat()]);
        assert_eq!(check(100, 20, 4096), [vec![5; 20]]);
        assert_eq!(prefill_cuts(64, 300, 4096).unwrap(), [300]);
        assert_eq!(prefill_cuts(0, 8192, 2048).unwrap(), [2048; 4]);
        assert_eq!(page_ids(&[0, 3, 7]).unwrap(), [0, 3, 7]);
        assert!(page_ids(&[-1]).is_err());
    }

    /// RFC C4 through Flash's layer mix: every MLA layer seals each page once, around its own
    /// attention, by its ordinal; KDA layers seal nothing. 64, 65, 128 and 8192 rows (two 4096-row
    /// units), 256-row units.
    #[test]
    fn prefill_seals_each_page_once_around_each_mla_layer() {
        let cfg = flash();
        let ordinals = MlaOrdinals::of(&cfg);
        let run = |prompt: usize, unit_rows: usize| -> Vec<(SealSite, Vec<BmsSeal>)> {
            let sealer = RecordingSealer::default();
            let pages: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 500 + page).collect();
            let mut start = 0;
            for rows in prefill_cuts(0, prompt, unit_rows).unwrap() {
                let (_, seals) = prefill_unit(3, &pages, start..start + rows, prompt).unwrap();
                for layer in 0..cfg.layers {
                    seal_layer(&sealer, &ordinals, layer, &seals, true).unwrap();
                    seal_layer(&sealer, &ordinals, layer, &seals, false).unwrap();
                }
                start += rows;
            }
            sealer.launches.take()
        };
        let staged = |page: u32| vec![BmsSeal { slot: 3, unit: 500 + page, row: 0, start: FROM_STAGING }];
        let launched = |pages: Range<u32>, from: u32| pages.map(|page| BmsSeal { slot: 3, unit: 500 + page, row: 0,
            start: (64 * page - from) as i32 }).collect::<Vec<_>>();
        let every = |events: &[(SealSite, Vec<BmsSeal>)]| -> Vec<usize> {
            events.iter().map(|(site, _)| match site {
                SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } => *layer,
                SealSite::Commit => usize::MAX,
            }).collect()
        };
        let sixty_four = run(64, 4096);
        assert_eq!(every(&sixty_four), (0..11).collect::<Vec<_>>());
        assert!(sixty_four.iter().all(|(site, seals)| matches!(site, SealSite::PrefillAfter { .. }) && *seals == staged(0)));
        let sixty_five = run(65, 4096);
        assert!(sixty_five.iter().all(|(site, seals)| matches!(site, SealSite::PrefillBefore { .. }) && *seals == launched(0..1, 0)));
        assert_eq!(sixty_five.len(), 11);
        let one_two_eight = run(128, 4096);
        assert_eq!(one_two_eight.len(), 22);
        for (layer, pair) in one_two_eight.chunks(2).enumerate() {
            assert_eq!(pair, [(SealSite::PrefillBefore { layer }, launched(0..1, 0)), (SealSite::PrefillAfter { layer }, staged(1))]);
        }
        let long = run(8192, 4096);
        assert_eq!(long.len(), 33);
        assert_eq!(long[0], (SealSite::PrefillBefore { layer: 0 }, launched(0..64, 0)));
        assert_eq!(long[11], (SealSite::PrefillBefore { layer: 0 }, launched(64..127, 4096)));
        assert_eq!(long[12], (SealSite::PrefillAfter { layer: 0 }, staged(127)));
        // Every page of every MLA layer once, in 256-row units too.
        for ordinal in 0..11 {
            let pages: Vec<u32> = run(8192, 256).into_iter().filter(|(site, _)| matches!(site,
                SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } if *layer == ordinal))
                .flat_map(|(_, seals)| seals.into_iter().map(|seal| seal.unit - 500)).collect();
            assert_eq!(pages, (0..128).collect::<Vec<_>>(), "ordinal {ordinal}");
        }
        assert!(run(40, 4096).is_empty());
    }

    /// Decode and verify seal after the host commit that completed a page, once.
    #[test]
    fn commits_seal_completed_pages_once() {
        let (a, b): (Vec<u32>, Vec<u32>) = ((10..14).collect(), (20..22).collect());
        assert!(commit_list([(0, &a[..], 60, 63), (1, &b[..], 100, 101)]).unwrap().is_empty());
        assert_eq!(commit_list([(0, &a[..], 63, 64), (1, &b[..], 101, 128)]).unwrap(), [
            BmsSeal { slot: 0, unit: 10, row: 0, start: FROM_STAGING }, BmsSeal { slot: 1, unit: 21, row: 0, start: FROM_STAGING }]);
        assert_eq!(commit_list([(0, &a[..], 250, 260)]).unwrap(), [BmsSeal { slot: 0, unit: 13, row: 0, start: FROM_STAGING }]);
        assert!(commit_list([(0, &a[..], 300, 320)]).is_err(), "page past the request's pages");
        let sealer = RecordingSealer::default();
        seal_commits(&sealer, &commit_list([(4, &a[..], 127, 128)]).unwrap()).unwrap();
        seal_commits(&sealer, &commit_list([(4, &a[..], 128, 129)]).unwrap()).unwrap();
        assert_eq!(sealer.launches.take(), [(SealSite::Commit, vec![BmsSeal { slot: 4, unit: 11, row: 0, start: FROM_STAGING }])]);
    }

    /// The engine's seal hooks sit where the plan puts them: each MLA layer's producer (the fused
    /// writer) stages, its seals run before the layer's attention reader and after it, before its
    /// output projection; a decode round seals its host commits before the drafter commit; a
    /// prefill call runs its BMS units one at a time.
    #[test]
    fn seal_hooks_follow_writers_and_readers() {
        let engine = include_str!("engine.rs");
        let over = &engine[engine.find("    fn mla_over(").unwrap()..];
        let over = &over[..over.find("\n    }\n").unwrap()];
        let at = |needle: &str| over.find(needle).unwrap_or_else(|| panic!("mla_over lacks {needle}"));
        let producer = at("self.mla_producer_into(rank, w, index, layer, rows, cap, decode, cache)?");
        let before = at("self.seal_bms(index, tables, true)?");
        let prefill = at("self.library.glm_mla_prefill(");
        let sparse = at("&format!(\"sparse_mla_{mode}_{cap}\")");
        let after = at("self.seal_bms(index, tables, false)?");
        let output = at("self.mla_output(rank, w, layer, cap, rows, decode)?");
        assert!(producer < before && before < prefill && before < sparse && prefill < after && sparse < after && after < output);
        for writer in ["self.bms_writer(index, decode, &mut pointers, &mut scalars)?",
            "self.core_mla_producer(rank, w, index, layer, rows, cap, cache, decode)"] {
            assert!(engine.contains(writer), "{writer}");
        }
        assert!(include_str!("engine/core.rs").contains("self.bms_writer(index, decode, &mut norm, &mut scalars)?"));
        let serve = include_str!("serve.rs");
        let seal = serve.find("engine.seal_committed(&active.iter().zip(&starts)").unwrap();
        let commit = serve.find("lanes::commit(&mut Commit { engine, drafter, spec,").unwrap();
        let accept = serve.find("request.placement.len = start + j + 1;").unwrap();
        assert!(accept < seal && seal < commit);
        assert!(engine.contains("super::bms::prefill_cuts(start, t, self.prefill_rows)?"));
        assert!(engine.contains("if self.bms.is_some() { tables.bms_slots = tables.kda_slots.clone(); }"));
    }
}
