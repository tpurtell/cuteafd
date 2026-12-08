//! BMS latent pages of GLM 5.3, Mistral Large 4 and GLM 5.3 Flash (`MLA_KV_CACHE=i4m`, `i4m:i8`;
//! RFC #402 with the #411 page amendment, #419): the launch's program gate, its seal programs and
//! the seal plan of a prefill call and of a decode commit.
//!
//! Every latent layer of these families is sparse MLA-DSA (the #422 reader): GLM 5.3's 78 RoPE
//! layers, ML4's RoPE and NoPE latent owners (its shared-latent readers own no pages and seal
//! nothing), and GLM Flash's NoPE MLA layers between its KDA layers. None is a sliding ring. The
//! DSA indexer keys stay FP8 pages of their own and are never sealed. A BMS page is the 64-row
//! pool page itself: 64 K1 `i4` records, then four 272 B `sealkv_i4` headers.
//!
//! A BMS launch is refused, naming every absent program, until the manifest exports the BMS
//! record's readers and gathers (`_kvi4m`, `_kvi4m_i8`) and, per latent page geometry,
//! SparkInfer's three Option (a) programs: the open-page writer, the staging seal and the
//! launch-row seal ([`page_programs`], [`require_programs`]). Their names, operands, scalars and
//! geometry are the shared MLA binding's ([`cuteafd_core::MlaSealOwner`]); an export that differs
//! is refused too. Nothing is allocated before that check.
//!
//! Stage 1 (#419) serves GLM 5.3 and ML4 BMS pages on one GPU holding every attention layer,
//! graphless, one unpacked prefill unit at a time ([`Setup`]); every other setup is refused at the
//! same gate ([`require_launchable`]), which GLM 5.3 Flash's stage-1 BMS engine shares
//! (`glm5_flash::bms`). The engine side (storage, writer operands, seals)
//! is `bms_state`, the per-request staging slots `bms_slots`.
use crate::shared::bms_kernels::require_exported;
use crate::shared::bms_seal::{commit_seals, seal_commits, BmsPageSealer, BmsSeal, PrefillSealer};
use anyhow::{Context, Result};
use cuteafd_core::{BmsEngineNotWired, MlaBmsNames, MlaBmsProgram, MlaKvLayout, MlaSealOwner, KV_BMS_SEAL_ROWS};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// One BMS program a launch binds for one latent page geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PageProgram {
    pub name: String,
    pub program: MlaBmsProgram,
    /// The latent pages it writes or seals: the launch's record on RoPE or NoPE owners.
    pub owner: MlaSealOwner,
}

/// The BMS programs a launch of `record` binds: SparkInfer's open-page writer, staging seal and
/// launch-row seal for each page geometry of its latent owners (`owners`: each owner's RoPE
/// flag), named `{prefix}_{stem}{tag}` (`glm_mla_bms_seal_from_kvi4m_i8`, GLM Flash's NoPE
/// `glmf_mla_bms_open_write_kvi4m`); a family with both geometries (ML4) names its NoPE ones
/// `{prefix}_{stem}_nope{tag}`, as its other NoPE programs carry `_nope`. None for a non-BMS record.
pub(crate) fn page_programs(prefix: &str, record: MlaKvLayout, owners: impl IntoIterator<Item = bool>) -> Vec<PageProgram> {
    let kinds: BTreeSet<bool> = owners.into_iter().collect();
    let names = MlaBmsNames::Kv { mixed: kinds.len() > 1 };
    kinds.into_iter().rev().filter_map(|rope| MlaSealOwner::new(record, rope)).flat_map(|owner| MlaBmsProgram::ALL
        .map(|program| PageProgram { name: owner.name(prefix, program, names), program, owner })).collect()
}

/// The program gate of a BMS launch of `family` (`glm5`, `mistral_large4`, `glm5_flash`): the
/// raw manifest must export `record`'s own export of every record-dependent program any record
/// exports, and `programs` at SparkInfer's ABI and this record's page geometry. Fails closed
/// naming every absent program, then any export whose ABI differs; a non-BMS record passes.
pub(crate) fn require_programs(family: &'static str, record: MlaKvLayout, raw: &serde_json::Value, programs: &[PageProgram])
    -> Result<()> {
    if !record.is_bms() { return Ok(()); }
    let listed: BTreeMap<&str, &serde_json::Value> = raw["programs"].as_array().context("program manifest without programs")?
        .iter().filter_map(|entry| Some((entry["name"].as_str()?, entry))).collect();
    let mut names: Vec<String> = cuteafd_core::coordinator_programs::mla_record::record_exports(family, record,
        listed.keys().copied())?.into_iter().collect();
    names.extend(programs.iter().map(|program| program.name.clone()));
    require_exported(family, "MLA_KV_CACHE", record.label(), &names, |name| listed.contains_key(name))?;
    for program in programs { program.owner.check_entry(program.program, listed[program.name.as_str()])?; }
    Ok(())
}

/// The launch facts the GLM 5.3 / ML4 BMS engine (#419 stage 1) depends on, read from the
/// resolved engine arguments before anything is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Setup {
    /// Coordinator GPUs holding attention (2 with `--split-device`: head split, layers or
    /// context placement).
    pub gpus: usize,
    /// Captured decode/verify graphs.
    pub decode_graphs: bool,
    /// Zero-waste live-row decode graph buckets requested explicitly (`on`).
    pub graph_buckets_on: bool,
    /// Prefill units in flight.
    pub prefill_waves: usize,
    /// A drafter (GLM 5.3 DFlash2, ML4 `mtp_dspark`, GLM Flash dSpark or DFlash2) taps the
    /// target's prefill rows.
    pub drafter: bool,
}

impl Setup {
    /// What the stage-1 engine does not serve on BMS pages, if anything: it stages, writes and
    /// seals on one GPU holding every attention layer, eagerly (seals are never captured and the
    /// open page's staging slots are per-launch tables), one unpacked prefill unit at a time
    /// (one launch-rows region). Every other setup is refused before allocation.
    pub(crate) fn unsupported(self) -> Option<&'static str> {
        if self.gpus != 1 {
            Some("its BMS engine serves one GPU holding every attention layer, not a --split-device launch \
                (ATTENTION_PLACEMENT heads, layers or context)")
        } else if self.decode_graphs || self.graph_buckets_on {
            Some("its BMS engine decodes without CUDA graphs (seals and per-request staging slots are eager): \
                set DECODE_GRAPHS=off and leave DECODE_GRAPH_BUCKETS off or auto")
        } else if self.prefill_waves != 1 {
            Some("its BMS engine prefills one unit at a time: set PREFILL_WAVES=1")
        } else if self.drafter {
            // A BMS prefill splits an outer chunk resuming mid-page into several engine steps,
            // each rewriting the drafter's tap rows from zero, while serve updates the drafter
            // once per outer chunk: earlier tap positions would be wrong until the taps are
            // aggregated per BMS unit (#419 stage 2).
            Some("its BMS engine serves without a drafter (prefill taps are not aggregated per BMS unit yet): \
                set SPECULATOR=off")
        } else {
            None
        }
    }
}

/// Whether a launch of `record` may start: [`require_programs`] (absent or mismatched programs
/// are named first), then, for a BMS record, the stage-1 engine's own refusal of any `setup` it
/// does not serve ([`Setup::unsupported`]). The open-page writers are the fused K1 writers
/// (`glm_producer_bf16`, `{glm,glm2}_stage_rank_pack`, `ml4_rank_pack{,_nope}`), so the bound
/// open-page writer program is never launched; checkpoints whose plain FP8 attention weights
/// take the unstaged `glm_producer` and EXLR8 stay refused as for every integer record.
/// `setup` is `None` for an engine with no BMS wiring at all, which refuses every BMS launch.
pub(crate) fn require_launchable(family: &'static str, record: MlaKvLayout, raw: &serde_json::Value,
    programs: &[PageProgram], setup: Option<Setup>) -> Result<()> {
    require_programs(family, record, raw, programs)?;
    if !record.is_bms() { return Ok(()); }
    let gap = match setup {
        Some(setup) => setup.unsupported(),
        None => Some("its engine does not stage, write or seal BMS latent pages yet"),
    };
    match gap {
        Some(gap) => Err(BmsEngineNotWired { family, key: "MLA_KV_CACHE", choice: record.label(), gap }.into()),
        None => Ok(()),
    }
}

/// The one global index of a launch's latent owners (review N1): per model layer, the owner
/// ordinal of the latent it owns (`None` on a layer reading another's), and per owner its model
/// layer and page geometry (RoPE or NoPE). A seal names a BMS layer by its owner ordinal on
/// every rank and geometry; each rank's and geometry's view derives from this index
/// ([`Self::view`], [`Self::seals`]), never from a list compacted on its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LatentOwners {
    ordinal: Vec<Option<usize>>,
    owners: Vec<(usize, bool)>,
    sources: Vec<usize>,
}

impl LatentOwners {
    /// Each model layer's latent source (itself for an owner) and RoPE flag. A reader must read
    /// an earlier (or its own) owner's latent.
    pub(crate) fn new(layers: impl IntoIterator<Item = (usize, bool)>) -> Result<Self> {
        let layers: Vec<(usize, bool)> = layers.into_iter().collect();
        let (mut ordinal, mut owners) = (Vec::with_capacity(layers.len()), Vec::new());
        for (layer, &(source, rope)) in layers.iter().enumerate() {
            anyhow::ensure!(source <= layer && layers[source].0 == source,
                "layer {layer} reads the latent of layer {source}, which is not an earlier latent owner");
            ordinal.push((source == layer).then(|| { owners.push((layer, rope)); owners.len() - 1 }));
        }
        Ok(Self { ordinal, owners, sources: layers.into_iter().map(|(source, _)| source).collect() })
    }

    /// The owners of `cfg`'s layers (`cfg.kv_source`, `cfg.rope`).
    pub(crate) fn of(cfg: &cuteafd_loader::families::glm5::GlmDsaConfig) -> Result<Self> {
        Self::new((0..cfg.layers).map(|layer| (cfg.kv_source(layer), cfg.rope(layer))))
    }

    /// Latent owners: the BMS layers a seal names.
    pub(crate) fn len(&self) -> usize { self.owners.len() }

    /// The owner ordinal of model layer `layer` (`None`: it reads another layer's latent).
    pub(crate) fn ordinal(&self, layer: usize) -> Option<usize> { self.ordinal.get(layer).copied().flatten() }

    /// Owner `ordinal`'s model layer and RoPE flag.
    pub(crate) fn owner(&self, ordinal: usize) -> Option<(usize, bool)> { self.owners.get(ordinal).copied() }

    /// The view of a rank holding the attention of layers `holds` (model order, possibly fewer
    /// than every layer) on one page geometry (`rope`; `None`: both): per owner ordinal, its model
    /// layer when the rank holds it on that geometry, else `None`.
    pub(crate) fn view(&self, holds: &[bool], rope: Option<bool>) -> Vec<Option<usize>> {
        self.owners.iter().map(|&(layer, owner_rope)| (holds.get(layer).copied().unwrap_or(false)
            && rope.is_none_or(|rope| rope == owner_rope)).then_some(layer)).collect()
    }

    /// Where a rank's prefill seals run (review I1): before a held owner's attention its own
    /// bank's completed pages, and after the attention of a bank's last reader the rank holds
    /// (the owner itself, or a later layer reading its latent: ML4's NoPE layers 39..71 read
    /// layer 35's) the call's final page, which every reader must see open as the owner did.
    pub(crate) fn seals(&self, holds: &[bool]) -> LayerSeals {
        let held = |layer: usize| holds.get(layer).copied().unwrap_or(false);
        let mut seals = LayerSeals { before: vec![None; holds.len()], after: vec![Vec::new(); holds.len()] };
        for (ordinal, &(owner, _)) in self.owners.iter().enumerate() {
            if !held(owner) { continue; }
            seals.before[owner] = Some(ordinal);
            let last = (owner..self.sources.len().min(holds.len())).filter(|&layer| self.sources[layer] == owner && held(layer))
                .max().unwrap_or(owner);
            seals.after[last].push(ordinal);
        }
        seals
    }
}

/// One rank's prefill seal sites ([`LatentOwners::seals`]): per model layer, the bank (owner
/// ordinal) it seals before its attention and the banks it seals after.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LayerSeals {
    before: Vec<Option<usize>>,
    after: Vec<Vec<usize>>,
}

/// One prefill member of a launch: its staging slot, its pool pages, its unit of the call ending
/// at `end`, and its first row among the launch's rows.
#[derive(Debug, Clone)]
pub(crate) struct Member<'p> {
    pub slot: usize,
    pub pages: &'p [u32],
    pub unit: Range<usize>,
    pub end: usize,
    pub first_row: usize,
}

/// The seals of one prefill launch (RFC C4): the pages completing in its members' units before
/// each BMS layer's attention, the call's final page after it when the call ends on a page
/// boundary. Pool pages are 64 rows, so each BMS page is a pool page.
pub(crate) fn launch_seals(members: &[Member<'_>], page_rows: usize) -> Result<PrefillSealer> {
    let mut seals = PrefillSealer::default();
    for member in members {
        seals.member(i32::try_from(member.slot)?, member.pages, page_rows, member.unit.clone(), member.end, member.first_row)?;
    }
    Ok(seals)
}

/// Each row's `staging_slots` entry of a launch of `members` (in row order): the request's slot
/// for a row its writer stages (every decode and verify row, `None` end; the prefill rows
/// [`cuteafd_core::prefill_stages`] keeps), `-1` for a prefill row its unit seals from the
/// launch's own rows.
pub(crate) fn staging_slots(members: impl IntoIterator<Item = (usize, Range<usize>, Option<usize>)>) -> Result<Vec<i32>> {
    crate::shared::bms_kernels::mla_staging_slots(members)
}

/// The units (absolute positions) a BMS prefill call of `span` rows resuming at `start` runs as,
/// one at a time, at most `unit_rows` rows each ([`crate::shared::bms_seal::call_units`]): a call
/// resuming inside a page finishes that page in its own first unit, so no later row overwrites
/// the page's staged rows before it seals; a call from a page boundary is one unit when it fits.
pub(crate) fn prefill_units(start: usize, span: usize, unit_rows: usize) -> Result<Vec<Range<usize>>> {
    Ok(crate::shared::bms_seal::call_units(true, start, span, unit_rows, 1, 1)?.into_iter()
        .map(|unit| start + unit.rows.start..start + unit.rows.end).collect())
}

/// A launch's BMS seal launches: per rank its sealer (a rank's seals run on its own stream,
/// after that rank's writers) and its seal sites.
pub(crate) struct LatentSeals<'s> {
    pub ranks: Vec<(&'s dyn BmsPageSealer, &'s LayerSeals)>,
}

impl LatentSeals<'_> {
    /// Rank `rank`'s seals of model layer `layer` around its prefill attention (`before` it, or
    /// after): before, the completed pages of the bank it owns; after, the final page of every
    /// bank whose last reader it is. Nothing on a layer with neither.
    pub(crate) fn prefill(&self, rank: usize, layer: usize, seals: &PrefillSealer, before: bool) -> Result<()> {
        let &(sealer, sites) = self.ranks.get(rank).context("BMS seal of a rank without a sealer")?;
        if before {
            match sites.before.get(layer).copied().flatten() {
                Some(bank) => seals.before_attention(sealer, bank),
                None => Ok(()),
            }
        } else {
            sites.after.get(layer).into_iter().flatten().try_for_each(|&bank| seals.after_attention(sealer, bank))
        }
    }

    /// Seal, on every rank, each page the round's host commits completed: `commits` holds each
    /// request's staging slot, pool pages and committed length before and after the round.
    pub(crate) fn commit<'p>(&self, commits: impl IntoIterator<Item = (usize, &'p [u32], usize, usize)>) -> Result<()> {
        let mut seals: Vec<BmsSeal> = Vec::new();
        for (slot, pages, before, after) in commits {
            seals.extend(commit_seals(i32::try_from(slot)?, pages, KV_BMS_SEAL_ROWS, before, after)?);
        }
        for (sealer, _) in &self.ranks { seal_commits(*sealer, &seals)?; }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{RecordingSealer, SealSite, FROM_STAGING};
    use std::rc::Rc;

    /// Every layer owns its latent (GLM 5.3), one RoPE geometry.
    fn glm(layers: usize) -> LatentOwners { LatentOwners::new((0..layers).map(|layer| (layer, true))).unwrap() }

    /// Seal sites of a rank holding every layer of `owners`, and `ranks` recording sealers.
    fn sites(owners: &LatentOwners, layers: usize, ranks: usize) -> (LayerSeals, Vec<RecordingSealer>) {
        (owners.seals(&vec![true; layers]), (0..ranks).map(|_| RecordingSealer::default()).collect())
    }

    fn latent<'s>(sites: &'s LayerSeals, recorders: &'s [RecordingSealer]) -> LatentSeals<'s> {
        LatentSeals { ranks: recorders.iter().map(|recorder| (recorder as &dyn BmsPageSealer, sites)).collect() }
    }

    /// A prompt of `prompt` rows prefilled in `unit`-row units through every layer of `owners`
    /// (`layers` of them): each unit is a launch (its own rows first), the writer then the seals
    /// then attention.
    fn prefill(prompt: usize, unit: usize, owners: &LatentOwners, layers: usize) -> Vec<(SealSite, Vec<BmsSeal>)> {
        let (sites, recorders) = sites(owners, layers, 1);
        let latent = latent(&sites, &recorders);
        let pages: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 500 + page).collect();
        let mut start = 0;
        while start < prompt {
            let end = cuteafd_core::prefill_unit_end(start, prompt, unit).unwrap();
            let seals = launch_seals(&[Member { slot: 7, pages: &pages, unit: start..end, end: prompt, first_row: 0 }], 64).unwrap();
            for layer in 0..layers {
                latent.prefill(0, layer, &seals, true).unwrap();
                latent.prefill(0, layer, &seals, false).unwrap();
            }
            start = end;
        }
        recorders[0].launches.take()
    }

    fn launched(pages: Range<u32>, unit_start: u32) -> Vec<BmsSeal> {
        pages.map(|page| BmsSeal { slot: 7, unit: 500 + page, row: 0, start: (64 * page - unit_start) as i32 }).collect()
    }
    fn staged(page: u32) -> Vec<BmsSeal> { vec![BmsSeal { slot: 7, unit: 500 + page, row: 0, start: FROM_STAGING }] }

    /// RFC C4 at prompt lengths 64, 65, 128 and 8192 through GLM's 4096-row units, over an ML4-like
    /// layer mix whose shared-latent reader (layer 1, reading layer 0) owns no pages: bank 0's
    /// final page seals after layer 1's attention, bank 1's (layer 2) after its own.
    #[test]
    fn prefill_seals_each_page_once_around_each_owners_attention() {
        let owners = LatentOwners::new([(0, true), (0, true), (2, true)]).unwrap();
        let before = |layer| SealSite::PrefillBefore { layer };
        let after = |layer| SealSite::PrefillAfter { layer };
        // 64: the final page after attention, from staging, in both banks.
        assert_eq!(prefill(64, 4096, &owners, 3), [(after(0), staged(0)), (after(1), staged(0))]);
        // 65: page 0 before attention from the launch's rows; page 1 stays open.
        assert_eq!(prefill(65, 4096, &owners, 3), [(before(0), launched(0..1, 0)), (before(1), launched(0..1, 0))]);
        // 128: page 0 before, page 1 after.
        assert_eq!(prefill(128, 4096, &owners, 3), [(before(0), launched(0..1, 0)), (after(0), staged(1)),
            (before(1), launched(0..1, 0)), (after(1), staged(1))]);
        // 8192 in two 4096-row units: pages 0..64 in the first, 64..127 then 127 after in the second.
        assert_eq!(prefill(8192, 4096, &glm(1), 1), [(before(0), launched(0..64, 0)), (before(0), launched(64..127, 4096)),
            (after(0), staged(127))]);
        // 256-row units: every page once, the last from staging.
        let narrow = prefill(8192, 256, &glm(1), 1);
        let pages: Vec<u32> = narrow.iter().flat_map(|(_, seals)| seals.iter().map(|s| s.unit - 500)).collect();
        assert_eq!(pages, (0..128).collect::<Vec<_>>());
        assert_eq!(narrow.last().unwrap(), &(after(0), staged(127)));
        // Short prompts seal nothing.
        assert!(prefill(40, 4096, &owners, 3).is_empty());
    }

    /// A sealer logging `before {bank} {pages}` / `after {bank} {pages}` into the log the test's
    /// writer and attention stand-ins share.
    struct Logged(Rc<std::cell::RefCell<Vec<String>>>);
    impl BmsPageSealer for Logged {
        fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
            let pages = seals.iter().map(|seal| (seal.unit - 500).to_string()).collect::<Vec<_>>().join(",");
            self.0.borrow_mut().push(match site {
                SealSite::PrefillBefore { layer } => format!("before {layer} {pages}"),
                SealSite::PrefillAfter { layer } => format!("after {layer} {pages}"),
                SealSite::Commit => format!("commit {pages}"),
            });
            Ok(())
        }
    }

    /// The engine's per-layer order over `sources` (each layer's latent source): an owner's
    /// writer, the seals before its attention, the attention (every layer), the seals after it;
    /// one launch per `unit`-row unit of a `prompt`-row call.
    fn ordered(sources: &[usize], prompt: usize, unit: usize) -> Vec<String> {
        let owners = LatentOwners::new(sources.iter().map(|&source| (source, true))).unwrap();
        let sites = owners.seals(&vec![true; sources.len()]);
        let log = Rc::new(std::cell::RefCell::new(Vec::new()));
        let sealer = Logged(log.clone());
        let latent = LatentSeals { ranks: vec![(&sealer as &dyn BmsPageSealer, &sites)] };
        let pages: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 500 + page).collect();
        let mut start = 0;
        while start < prompt {
            let end = cuteafd_core::prefill_unit_end(start, prompt, unit).unwrap();
            let seals = launch_seals(&[Member { slot: 3, pages: &pages, unit: start..end, end: prompt, first_row: 0 }], 64).unwrap();
            for (layer, &source) in sources.iter().enumerate() {
                if source == layer { log.borrow_mut().push(format!("write {layer}")); }
                latent.prefill(0, layer, &seals, true).unwrap();
                log.borrow_mut().push(format!("attend {layer}"));
                latent.prefill(0, layer, &seals, false).unwrap();
            }
            start = end;
        }
        log.take()
    }

    /// Review I1: ML4's NoPE readers (here layers 3 and 5) read owner 1's latent and must see the
    /// call's final page open, as owner 1 did: its after-attention seal runs after its last
    /// reader's attention, never after the owner's, while the pages a unit completes still seal
    /// at the owner, between its writer and its attention.
    #[test]
    fn a_shared_latent_seals_its_final_page_after_its_last_reader() {
        let sources = [0, 1, 2, 1, 4, 1, 6];
        // 64: one page, the call's final one: every bank seals after its last reader.
        assert_eq!(ordered(&sources, 64, 4096), ["write 0", "attend 0", "after 0 0", "write 1", "attend 1", "write 2",
            "attend 2", "after 2 0", "attend 3", "write 4", "attend 4", "after 3 0", "attend 5", "after 1 0", "write 6",
            "attend 6", "after 4 0"]);
        // 128: page 0 seals at each owner from the launch rows; page 1 after the last reader.
        let log = ordered(&sources, 128, 4096);
        let at = |event: &str| log.iter().position(|entry| entry == event).unwrap_or_else(|| panic!("{event} in {log:?}"));
        assert!(at("write 1") < at("before 1 0") && at("before 1 0") < at("attend 1"), "{log:?}");
        assert!(at("attend 5") < at("after 1 1") && at("after 1 1") < at("write 6"), "{log:?}");
        assert!(at("attend 1") < at("attend 3") && !log.iter().any(|entry| entry == "after 1 0"), "{log:?}");
        // Two 64-row units of a 128-row call: page 0 before attention in the first unit (at each
        // owner), page 1 after the last reader in the second, before the next unit's writers.
        let log = ordered(&sources, 128, 64);
        let units: Vec<&[String]> = log.split(|entry| entry == "write 0").filter(|unit| !unit.is_empty()).collect();
        assert_eq!(units.len(), 2, "{log:?}");
        assert!(units[0].iter().any(|entry| entry == "before 1 0") && !units[0].iter().any(|entry| entry.starts_with("after")));
        let second = units[1];
        let at = |event: &str| second.iter().position(|entry| entry == event).unwrap();
        assert!(at("attend 5") < at("after 1 1") && at("after 1 1") < at("write 6"), "{second:?}");
        assert!(!second.iter().any(|entry| entry.starts_with("before")), "{second:?}");
        // Every page of every bank seals exactly once.
        for bank in 0..5 {
            let pages: Vec<&str> = log.iter().filter_map(|entry| entry.strip_prefix(&format!("before {bank} "))
                .or_else(|| entry.strip_prefix(&format!("after {bank} ")))).collect();
            assert_eq!(pages, ["0", "1"], "bank {bank}: {log:?}");
        }
    }

    /// Review N1: one owner index; per rank and geometry views of it, never compacted apart.
    #[test]
    fn one_owner_index_with_rank_and_geometry_views() {
        let ml4 = cuteafd_loader::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader::plan::testing::mistral_large4_config())
            .unwrap();
        let owners = LatentOwners::of(&ml4).unwrap();
        assert_eq!(owners.len(), 63);
        let all = vec![true; ml4.layers];
        let (rope, nope) = (owners.view(&all, Some(true)), owners.view(&all, Some(false)));
        assert_eq!((rope.len(), nope.len()), (63, 63));
        assert_eq!((rope.iter().flatten().count(), nope.iter().flatten().count()), (54, 9));
        for ordinal in 0..owners.len() {
            let (layer, is_rope) = owners.owner(ordinal).unwrap();
            assert_eq!(owners.ordinal(layer), Some(ordinal));
            assert_eq!((rope[ordinal], nope[ordinal]), if is_rope { (Some(layer), None) } else { (None, Some(layer)) });
        }
        let shared = owners.ordinal(35).unwrap();
        assert!((39..72).step_by(4).all(|layer| owners.ordinal(layer).is_none() && ml4.kv_source(layer) == 35));
        let seals = owners.seals(&all);
        assert_eq!(seals.before[35], Some(shared));
        assert!(!seals.after[35].contains(&shared) && seals.after[71].contains(&shared));
        // A rank holding layers 0..40 (a partial golden): bank 35 closes after layer 39, the last
        // reader it holds; the view keeps every ordinal and names none past the held layers.
        let partial: Vec<bool> = (0..40).map(|_| true).collect();
        let seals = owners.seals(&partial);
        assert!(seals.after[39].contains(&shared));
        let view = owners.view(&partial, None);
        assert_eq!(view.len(), 63);
        assert!(view.iter().flatten().all(|&layer| layer < 40));
        // GLM: every layer owns its own bank and seals it around its own attention.
        let glm5 = cuteafd_loader::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader::plan::testing::glm5_config()).unwrap();
        let owners = LatentOwners::of(&glm5).unwrap();
        let seals = owners.seals(&vec![true; glm5.layers]);
        assert_eq!(owners.len(), glm5.layers);
        assert!((0..glm5.layers).all(|layer| seals.before[layer] == Some(layer) && seals.after[layer] == [layer]));
        // A reader of a later layer's latent is no owner index.
        assert!(LatentOwners::new([(1, true), (1, true)]).is_err());
        assert!(LatentOwners::new([(0, true), (2, true), (1, true)]).is_err());
    }

    /// Decode and verify seal after the host commit that completed a page, once, on every rank.
    #[test]
    fn commits_seal_completed_pages_on_every_rank() {
        let owners = glm(2);
        let (sites, recorders) = sites(&owners, 2, 2);
        let latent = latent(&sites, &recorders);
        let (a, b) = ([10, 11, 12], [20, 21]);
        latent.commit([(0, &a[..], 60, 63), (1, &b[..], 100, 101)]).unwrap();
        latent.commit([(0, &a[..], 63, 64), (1, &b[..], 101, 128)]).unwrap();
        for recorder in &recorders {
            assert_eq!(recorder.launches.take(), [(SealSite::Commit, vec![BmsSeal { slot: 0, unit: 10, row: 0, start: FROM_STAGING },
                BmsSeal { slot: 1, unit: 21, row: 0, start: FROM_STAGING }])]);
        }
        assert!(latent.commit([(0, &a[..], 190, 260)]).is_err(), "page past the request's pages");
        // A layer outside the owners, and a rank without a sealer.
        let seals = launch_seals(&[Member { slot: 0, pages: &a, unit: 0..128, end: 128, first_row: 0 }], 64).unwrap();
        assert!(latent.prefill(0, 9, &seals, true).is_ok() && latent.prefill(0, 9, &seals, false).is_ok());
        assert!(recorders[0].launches.take().is_empty());
        assert!(latent.prefill(5, 0, &seals, true).is_err());
    }

    #[test]
    fn packed_members_share_a_launch_and_keep_their_rows() {
        let owners = glm(1);
        let (sites, recorders) = sites(&owners, 1, 1);
        let latent = latent(&sites, &recorders);
        let (a, b) = ([1, 2], [3, 4, 5]);
        let seals = launch_seals(&[Member { slot: 2, pages: &a, unit: 0..100, end: 100, first_row: 0 },
            Member { slot: 4, pages: &b, unit: 64..192, end: 192, first_row: 100 }], 64).unwrap();
        latent.prefill(0, 0, &seals, true).unwrap();
        latent.prefill(0, 0, &seals, false).unwrap();
        assert_eq!(recorders[0].launches.take(), [
            (SealSite::PrefillBefore { layer: 0 }, vec![BmsSeal { slot: 2, unit: 1, row: 0, start: 0 },
                BmsSeal { slot: 4, unit: 4, row: 0, start: 100 }]),
            (SealSite::PrefillAfter { layer: 0 }, vec![BmsSeal { slot: 4, unit: 5, row: 0, start: FROM_STAGING }])]);
        // A unit ending mid-page before its call's end is refused (units end on page boundaries).
        assert!(launch_seals(&[Member { slot: 0, pages: &b, unit: 0..100, end: 192, first_row: 0 }], 64).is_err());
    }

    /// The writers' `staging_slots` plane: every decode and verify row stages in its request's
    /// slot; a prefill row stages unless its unit seals its page from the launch rows, and every
    /// page a unit seals from staging had all its rows staged (64, 65, 128 and 8192 rows, and a
    /// mid-page resume).
    #[test]
    fn staging_slot_tables_follow_the_seal_plan() {
        assert_eq!(staging_slots([(5, 100..103, None), (2, 7..8, None)]).unwrap(), [5, 5, 5, 2]);
        let pages: Vec<u32> = (0..200).collect();
        let check = |start: usize, span: usize, unit_rows: usize| -> Vec<Vec<i32>> {
            let end = start + span;
            prefill_units(start, span, unit_rows).unwrap().into_iter().map(|unit| {
                let slots = staging_slots([(5, unit.clone(), Some(end))]).unwrap();
                assert_eq!(slots.len(), unit.len());
                let seals = launch_seals(&[Member { slot: 5, pages: &pages, unit: unit.clone(), end, first_row: 0 }], 64).unwrap();
                let (sealer, sites) = (RecordingSealer::default(), glm(1).seals(&[true]));
                let latent = LatentSeals { ranks: vec![(&sealer as &dyn BmsPageSealer, &sites)] };
                latent.prefill(0, 0, &seals, true).unwrap();
                latent.prefill(0, 0, &seals, false).unwrap();
                for (_, launch) in sealer.launches.take() {
                    for seal in launch {
                        let rows = (seal.unit as usize * 64..seal.unit as usize * 64 + 64).filter(|row| unit.contains(row));
                        let expected = if seal.start == FROM_STAGING { 5 } else { -1 };
                        assert!(rows.into_iter().all(|row| slots[row - unit.start] == expected), "{start}+{span} {seal:?}");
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
        assert_eq!(prefill_units(100, 300, 4096).unwrap(), [100..128, 128..400]);
        assert_eq!(check(100, 300, 4096), [vec![5; 28], [vec![-1; 256], vec![5; 16]].concat()]);
        assert_eq!(check(100, 20, 4096), [vec![5; 20]]);
        assert_eq!(prefill_units(0, 8192, 4096).unwrap(), [0..4096, 4096..8192]);
        assert_eq!(prefill_units(64, 300, 4096).unwrap(), [64..364]);
    }

    #[test]
    fn page_programs_follow_each_page_geometry() {
        use MlaKvLayout::*;
        let names = |prefix, record, owners: &[bool]| page_programs(prefix, record, owners.iter().copied())
            .into_iter().map(|program| program.name).collect::<Vec<_>>();
        assert_eq!(names("glm", I4mRopeI8, &[true; 78]),
            ["glm_mla_bms_open_write_kvi4m_i8", "glm_mla_bms_seal_kvi4m_i8", "glm_mla_bms_seal_from_kvi4m_i8"]);
        assert_eq!(names("glm", I4m, &[true; 78]), ["glm_mla_bms_open_write_kvi4m", "glm_mla_bms_seal_kvi4m", "glm_mla_bms_seal_from_kvi4m"]);
        assert_eq!(names("ml4", I4mRopeI8, &[true, false, true]), ["ml4_mla_bms_open_write_kvi4m_i8", "ml4_mla_bms_seal_kvi4m_i8",
            "ml4_mla_bms_seal_from_kvi4m_i8", "ml4_mla_bms_open_write_nope_kvi4m", "ml4_mla_bms_seal_nope_kvi4m",
            "ml4_mla_bms_seal_from_nope_kvi4m"]);
        assert_eq!(names("glmf", I4m, &[false; 6]),
            ["glmf_mla_bms_open_write_kvi4m", "glmf_mla_bms_seal_kvi4m", "glmf_mla_bms_seal_from_kvi4m"]);
        for record in [Fp8, I4] { assert!(page_programs("glm", record, [true]).is_empty()); }
    }

    /// Every program GLM 5.3, Mistral Large 4 and GLM 5.3 Flash bind is a landed SparkInfer
    /// export (1a2dfed64f) at the shared ABI: the launch gate passes the real manifests.
    #[test]
    fn page_programs_are_the_landed_option_a_exports() {
        use MlaKvLayout::*;
        let fixture = crate::shared::bms_kernels::mla_fixture();
        let mut bound = 0;
        for (family, prefix, record, owners) in [("glm5", "glm", I4m, &[true][..]), ("glm5", "glm", I4mRopeI8, &[true]),
            ("mistral_large4", "ml4", I4m, &[true, false]), ("mistral_large4", "ml4", I4mRopeI8, &[true, false]),
            ("glm5_flash", "glmf", I4m, &[false])] {
            let programs = page_programs(prefix, record, owners.iter().copied());
            assert_eq!(programs.len(), 3 * owners.len());
            // The fixture's own entries are the whole manifest: nothing else is record-dependent.
            let manifest = serde_json::json!({"programs": fixture.iter().filter(|entry| entry["family"] == family).collect::<Vec<_>>()});
            require_programs(family, record, &manifest, &programs).unwrap();
            for program in &programs {
                let spec = crate::shared::bms_kernels::mla_fixture_spec(&program.name);
                assert_eq!(spec.pointers, program.program.pointers(), "{}", program.name);
                assert_eq!(spec.scalar_kinds, program.program.scalar_kinds(), "{}", program.name);
                assert!(program.owner.geometry_matches(program.program, &spec.geometry), "{}", program.name);
                bound += 1;
            }
        }
        // 6 GLM + 9 ML4 (its NoPE programs once per launch record) + 3 GLM Flash exports.
        assert_eq!(bound, 6 + 12 + 3);
    }

    /// Today's manifests (every record's programs, no BMS export) refuse a BMS launch naming the
    /// absent programs; exporting them clears it; every other record passes untouched.
    #[test]
    fn bms_launches_are_refused_until_their_programs_are_exported() {
        let bases = ["glm_producer_m64", "glm_sparse_mla_decode_m64", "glm_sparse_mla_prefill_m4096", "glm_paged_staging_gather_kv"];
        let export = |base: &str, record: MlaKvLayout| -> String {
            let tag = record.fp8_base_program_suffix(true);
            match base.rsplit_once("_m") {
                Some((stem, rows)) if rows.bytes().all(|b| b.is_ascii_digit()) => format!("{stem}{tag}_m{rows}"),
                _ => format!("{base}{tag}"),
            }
        };
        let mut names: Vec<String> = bases.iter().map(|b| b.to_string()).collect();
        names.extend(bases.iter().flat_map(|base| [MlaKvLayout::I8, MlaKvLayout::I4RopeI8].map(|r| export(base, r))));
        let entry = |name: &str| serde_json::json!({"name": name});
        let manifest = |entries: &[serde_json::Value]| serde_json::json!({"programs": entries});
        let mut entries: Vec<serde_json::Value> = names.iter().map(|n| entry(n)).collect();
        let today = manifest(&entries);
        for &record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            require_programs("glm5", record, &today, &[]).unwrap();
        }
        let record = MlaKvLayout::I4mRopeI8;
        let programs = page_programs("glm", record, [true]);
        let error = require_programs("glm5", record, &today, &programs).unwrap_err().to_string();
        assert!(error.contains("glm5 MLA_KV_CACHE=i4m:i8 needs BMS kernels this build does not export")
            && error.contains("PROGRAMS.json") && error.contains("glm_sparse_mla_decode_kvi4m_i8_m64")
            && error.contains("glm_paged_staging_gather_kv_kvi4m_i8") && error.contains("glm_mla_bms_open_write_kvi4m_i8")
            && error.contains("glm_mla_bms_seal_kvi4m_i8") && error.contains("glm_mla_bms_seal_from_kvi4m_i8"), "{error}");
        // SparkInfer's exports (mla_bms.py at 1a2dfed64f) at i4m:i8's 23,616 B RoPE page; `other`
        // takes the i4m RoPE page's exports under these names.
        let fixture = crate::shared::bms_kernels::mla_fixture();
        let sparkinfer = |program: &PageProgram, other: bool| {
            let from = if other { program.name.replace("_kvi4m_i8", "_kvi4m") } else { program.name.clone() };
            let mut entry = fixture.iter().find(|entry| entry["name"] == from.as_str()).unwrap().clone();
            entry["name"] = program.name.clone().into();
            entry
        };
        entries.extend(bases.iter().map(|base| entry(&export(base, record))));
        let exported = |other| { let mut all = entries.clone(); all.extend(programs.iter().map(|p| sparkinfer(p, other))); manifest(&all) };
        require_programs("glm5", record, &exported(false), &programs).unwrap();
        // Every program exported: the stage-1 setup launches, every other setup is refused naming
        // what the engine does not serve (absent programs are still named first).
        let stage_one = Setup { gpus: 1, decode_graphs: false, graph_buckets_on: false, prefill_waves: 1, drafter: false };
        require_launchable("glm5", record, &exported(false), &programs, Some(stage_one)).unwrap();
        for (setup, gap) in [(Setup { gpus: 2, ..stage_one }, "not a --split-device launch"),
            (Setup { decode_graphs: true, ..stage_one }, "set DECODE_GRAPHS=off"),
            (Setup { graph_buckets_on: true, ..stage_one }, "leave DECODE_GRAPH_BUCKETS off or auto"),
            (Setup { prefill_waves: 2, ..stage_one }, "set PREFILL_WAVES=1"),
            (Setup { drafter: true, ..stage_one }, "set SPECULATOR=off")] {
            let error = require_launchable("glm5", record, &exported(false), &programs, Some(setup)).unwrap_err().to_string();
            assert!(error.contains("glm5 MLA_KV_CACHE=i4m:i8: this build exports the BMS programs, but its BMS engine")
                && error.contains(gap), "{error}");
            let error = require_launchable("glm5", record, &today, &programs, Some(setup)).unwrap_err().to_string();
            assert!(error.contains("needs BMS kernels this build does not export"), "{error}");
        }
        let error = require_launchable("glm5", record, &today, &programs, Some(stage_one)).unwrap_err().to_string();
        assert!(error.contains("needs BMS kernels this build does not export"), "{error}");
        // An engine with no BMS wiring refuses even the exported programs.
        let error = require_launchable("glm5_flash", record, &exported(false), &programs, None).unwrap_err().to_string();
        assert!(error.contains("its engine does not stage, write or seal BMS latent pages yet"), "{error}");
        // Every other record launches whatever the setup.
        for &record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            for setup in [Some(stage_one), Some(Setup { gpus: 2, decode_graphs: true, graph_buckets_on: true, prefill_waves: 4, drafter: true }), None] {
                require_launchable("glm5", record, &today, &[], setup).unwrap();
            }
        }
        // An export at another page stride (the i4m RoPE page) is refused, naming it.
        let error = require_programs("glm5", record, &exported(true), &programs).unwrap_err().to_string();
        assert!(error.contains("glm_mla_bms_open_write_kvi4m_i8: BMS page geometry") && error.contains("\"page_stride_bytes\":27712")
            && error.contains("differs from mla_bms_open_write's") && error.contains("\"page_stride_bytes\":23616"), "{error}");
        // So is one with other operands (the shared GQA seal list).
        let mut wrong = exported(false);
        let seal = wrong["programs"].as_array_mut().unwrap().iter_mut().find(|e| e["name"] == "glm_mla_bms_seal_kvi4m_i8").unwrap();
        seal["pointers"] = serde_json::json!([{"name": "rows"}, {"name": "staging"}, {"name": "kv_cache"}, {"name": "seals"}]);
        let error = require_programs("glm5", record, &wrong, &programs).unwrap_err().to_string();
        assert!(error.contains("glm_mla_bms_seal_kvi4m_i8: BMS operands differ from SparkInfer's mla_bms_seal"), "{error}");
        // So is the pre-Option (a) staging seal without `num_pages`.
        let mut wrong = exported(false);
        let seal = wrong["programs"].as_array_mut().unwrap().iter_mut().find(|e| e["name"] == "glm_mla_bms_seal_kvi4m_i8").unwrap();
        seal["scalars"] = serde_json::json!([{"name": "staging_slot_stride", "type": "int64"}, {"name": "count", "type": "int32"}]);
        let error = require_programs("glm5", record, &wrong, &programs).unwrap_err().to_string();
        assert!(error.contains("glm_mla_bms_seal_kvi4m_i8: BMS scalars differ from SparkInfer's mla_bms_seal"), "{error}");
        // The launch-row seal alone missing still refuses.
        let mut all = entries.clone();
        all.extend(programs[..2].iter().map(|program| sparkinfer(program, false)));
        let error = require_programs("glm5", record, &manifest(&all), &programs).unwrap_err().to_string();
        assert!(error.contains("absent from PROGRAMS.json: glm_mla_bms_seal_from_kvi4m_i8)"), "{error}");
    }
}
