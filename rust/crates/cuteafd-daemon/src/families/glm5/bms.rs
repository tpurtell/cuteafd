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
//! SparkInfer's open-page writer and seal ([`page_programs`], [`require_programs`]); an export
//! whose operands or page geometry differ from SparkInfer's ABI is refused too. Nothing is
//! allocated before that check.
use crate::shared::bms_kernels::require_exported;
use crate::shared::bms_seal::{commit_seals, seal_commits, BmsPageSealer, BmsSeal, PrefillSealer};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_SEAL_ROWS, MLA_ROPE_DIMS};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// The ABI of one SparkInfer BMS MLA program (`b12x/integration/cuteafd/mla_bms.py` at SparkInfer
/// 9fc58495d1): its program stem, its operands and its scalars with their types, in launch order.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BmsAbi {
    pub stem: &'static str,
    pub pointers: &'static [&'static str],
    pub scalars: &'static [(&'static str, &'static str)],
}

/// `mla_bms_open_write`: writes each row's K1 record from its BF16 `latent` and `rope` at its
/// pool slot (`physical_slots`, `i64`), keeps the latent in its open page's `staging` slot
/// (`staging_slots`, `-1`: not staged) and zeroes a recycled page's headers at row 0. One open
/// page per staging slot per launch.
pub(crate) const OPEN_WRITE: BmsAbi = BmsAbi {
    stem: "mla_bms_open_write",
    pointers: &["latent", "rope", "cache", "staging", "physical_slots", "staging_slots"],
    scalars: &[("staging_slot_stride", "int64"), ("rows", "int32")],
};

/// `mla_bms_seal`: rewrites the latent and four headers of each completed page `page_ids[i]` from
/// staging slot `source_slots[i]` (`staging_slot_stride` BF16 elements apart), stream-ordered
/// after its rows' writes.
pub(crate) const SEAL: BmsAbi = BmsAbi {
    stem: "mla_bms_seal",
    pointers: &["staging", "cache", "source_slots", "page_ids"],
    scalars: &[("staging_slot_stride", "int64"), ("count", "int32")],
};

/// One BMS program a launch binds for one latent page geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PageProgram {
    pub name: String,
    pub abi: &'static BmsAbi,
    /// The geometry's latent owners carry RoPE.
    pub rope: bool,
}

impl PageProgram {
    /// The geometry SparkInfer's export records: 64-row pages, the BMS page stride and the RoPE
    /// payload format (`bf16`, `i8`; none for NoPE).
    fn geometry(&self, record: MlaKvLayout) -> (u64, u64, serde_json::Value) {
        let stride = record.page_bytes(if self.rope { MLA_ROPE_DIMS } else { 0 }, KV_BMS_SEAL_ROWS);
        let rope_fmt = match (self.rope, record) {
            (false, _) => serde_json::Value::Null,
            (true, MlaKvLayout::I4mRopeI8) => "i8".into(),
            (true, _) => "bf16".into(),
        };
        (KV_BMS_SEAL_ROWS as u64, stride as u64, rope_fmt)
    }

    /// Whether manifest `entry` is this program at `record`'s page geometry.
    fn check(&self, record: MlaKvLayout, entry: &serde_json::Value) -> Result<()> {
        let names = |key: &str| entry[key].as_array().map(|values| values.iter().map(|v| v["name"].clone()).collect::<Vec<_>>());
        ensure!(names("pointers") == Some(self.abi.pointers.iter().map(|&p| p.into()).collect()),
            "{}: BMS operands differ from SparkInfer's {} ({:?})", self.name, self.abi.stem, self.abi.pointers);
        ensure!(entry["scalars"].as_array().is_some_and(|values| values.len() == self.abi.scalars.len()
            && values.iter().zip(self.abi.scalars).all(|(s, &(name, kind))| s["name"] == name && s["type"] == kind)),
            "{}: BMS scalars differ from SparkInfer's {} ({:?})", self.name, self.abi.stem, self.abi.scalars);
        let (rows, stride, rope_fmt) = self.geometry(record);
        let geometry = &entry["geometry"];
        ensure!(geometry["page_rows"] == rows && geometry["page_stride_bytes"] == stride && geometry["rope_fmt"] == rope_fmt,
            "{}: BMS page geometry {geometry} differs from {record}'s ({rows} rows, {stride} B pages, rope {rope_fmt})", self.name);
        Ok(())
    }
}

/// The BMS programs of one latent page geometry: `{prefix}_{stem}{tag}`
/// (`glm_mla_bms_seal_kvi4m_i8`, GLM Flash's NoPE `glmf_mla_bms_open_write_kvi4m`); a family with
/// both geometries (ML4) names its NoPE ones `{prefix}_{stem}_nope{tag}`, as its other NoPE
/// programs carry `_nope`.
fn geometry_programs(prefix: &str, record: MlaKvLayout, rope: bool, mixed: bool) -> [PageProgram; 2] {
    let tag = record.fp8_base_program_suffix(rope);
    let nope = if mixed && !rope { "_nope" } else { "" };
    [&OPEN_WRITE, &SEAL].map(|abi| PageProgram { name: format!("{prefix}_{}{nope}{tag}", abi.stem), abi, rope })
}

/// The BMS programs a launch of `record` binds: SparkInfer's open-page writer and seal for each
/// page geometry of its latent owners (`owners`: each owner's RoPE flag). None for a non-BMS record.
pub(crate) fn page_programs(prefix: &str, record: MlaKvLayout, owners: impl IntoIterator<Item = bool>) -> Vec<PageProgram> {
    if !record.is_bms() { return Vec::new(); }
    let kinds: BTreeSet<bool> = owners.into_iter().collect();
    let mixed = kinds.len() > 1;
    kinds.into_iter().rev().flat_map(|rope| geometry_programs(prefix, record, rope, mixed)).collect()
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
    for program in programs { program.check(record, listed[program.name.as_str()])?; }
    Ok(())
}

/// Whether a launch of `record` may start: [`require_programs`], then, for a BMS record, a refusal
/// even with every program exported, because the engines neither launch the open-page writer and
/// seals nor allocate staging and the marks' open-page segment yet (INVENTORY gaps 1-10, 12, 13,
/// 17, 18, 26, 27). Admission charges and the seal plan are in place, so serving BMS pages is the
/// engine wiring alone.
pub(crate) fn require_launchable(family: &'static str, record: MlaKvLayout, raw: &serde_json::Value,
    programs: &[PageProgram]) -> Result<()> {
    require_programs(family, record, raw, programs)?;
    ensure!(!record.is_bms(), "{family} MLA_KV_CACHE={record}: this build exports the BMS programs, but its engine \
        does not launch the BMS writer and seals yet (it would serve unsealed pages); pick another MLA_KV_CACHE value");
    Ok(())
}

/// The BMS layer of each model layer: latent owners in layer order (`None` for a layer reading
/// another's latent, or holding no attention on this rank).
#[allow(dead_code, reason = "the engines bind it with the BMS writer and seal exports (#404, #422)")]
pub(crate) fn bms_layers(owners: impl IntoIterator<Item = bool>) -> Vec<Option<usize>> {
    let mut next = 0;
    owners.into_iter().map(|owner| owner.then(|| { next += 1; next - 1 })).collect()
}

/// One prefill member of a launch: its staging slot, its pool pages, its unit of the call ending
/// at `end`, and its first row among the launch's rows.
#[derive(Debug, Clone)]
#[allow(dead_code, reason = "the engines bind it with the BMS writer and seal exports (#404, #422)")]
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
#[allow(dead_code, reason = "the engines bind it with the BMS writer and seal exports (#404, #422)")]
pub(crate) fn launch_seals(members: &[Member<'_>], page_rows: usize) -> Result<PrefillSealer> {
    let mut seals = PrefillSealer::default();
    for member in members {
        seals.member(i32::try_from(member.slot)?, member.pages, page_rows, member.unit.clone(), member.end, member.first_row)?;
    }
    Ok(seals)
}

/// A launch's BMS seal launches: one sealer per rank (a rank's seals run on its own stream, after
/// that rank's writers), and the BMS layer of each model layer.
#[allow(dead_code, reason = "the engines bind it with the BMS writer and seal exports (#404, #422)")]
pub(crate) struct LatentSeals<'s> {
    pub ranks: Vec<Box<dyn BmsPageSealer + 's>>,
    pub layers: Vec<Option<usize>>,
}

#[allow(dead_code, reason = "the engines bind it with the BMS writer and seal exports (#404, #422)")]
impl LatentSeals<'_> {
    /// Rank `rank`'s seals of `layer` around its prefill attention (`before` it, or after);
    /// nothing on a layer that owns no latent pages.
    pub(crate) fn prefill(&self, rank: usize, layer: usize, seals: &PrefillSealer, before: bool) -> Result<()> {
        let Some(bms) = self.layers.get(layer).copied().flatten() else { return Ok(()) };
        let sealer = self.ranks.get(rank).context("BMS seal of a rank without a sealer")?;
        if before { seals.before_attention(sealer.as_ref(), bms) } else { seals.after_attention(sealer.as_ref(), bms) }
    }

    /// Seal, on every rank, each page the round's host commits completed: `commits` holds each
    /// request's staging slot, pool pages and committed length before and after the round.
    pub(crate) fn commit<'p>(&self, commits: impl IntoIterator<Item = (usize, &'p [u32], usize, usize)>) -> Result<()> {
        let mut seals: Vec<BmsSeal> = Vec::new();
        for (slot, pages, before, after) in commits {
            seals.extend(commit_seals(i32::try_from(slot)?, pages, KV_BMS_SEAL_ROWS, before, after)?);
        }
        for sealer in &self.ranks { seal_commits(sealer.as_ref(), &seals)?; }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{RecordingSealer, SealSite, FROM_STAGING};
    use std::rc::Rc;

    /// A recording sealer shared between the family's per-rank slot and the test.
    struct Shared(Rc<RecordingSealer>);
    impl BmsPageSealer for Shared {
        fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> { self.0.seal(site, seals) }
    }

    fn latent(owners: &[bool], ranks: usize) -> (LatentSeals<'static>, Vec<Rc<RecordingSealer>>) {
        let recorders: Vec<Rc<RecordingSealer>> = (0..ranks).map(|_| Rc::default()).collect();
        let seals = LatentSeals { ranks: recorders.iter().map(|r| Box::new(Shared(r.clone())) as Box<dyn BmsPageSealer>).collect(),
            layers: bms_layers(owners.iter().copied()) };
        (seals, recorders)
    }

    /// A prompt of `prompt` rows prefilled in `unit`-row units through every layer of `owners`:
    /// each unit is a launch (its own rows first), the writer then the seals then attention.
    fn prefill(prompt: usize, unit: usize, owners: &[bool]) -> Vec<(SealSite, Vec<BmsSeal>)> {
        let (latent, recorders) = latent(owners, 1);
        let pages: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 500 + page).collect();
        let mut start = 0;
        while start < prompt {
            let end = cuteafd_core::prefill_unit_end(start, prompt, unit).unwrap();
            let seals = launch_seals(&[Member { slot: 7, pages: &pages, unit: start..end, end: prompt, first_row: 0 }], 64).unwrap();
            for layer in 0..owners.len() {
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
    /// layer mix whose shared-latent reader (layer 1) owns no pages and seals nothing.
    #[test]
    fn prefill_seals_each_page_once_around_each_owners_attention() {
        let owners = [true, false, true];
        let before = |layer| SealSite::PrefillBefore { layer };
        let after = |layer| SealSite::PrefillAfter { layer };
        // 64: the final page after attention, from staging, in both owners.
        assert_eq!(prefill(64, 4096, &owners), [(after(0), staged(0)), (after(1), staged(0))]);
        // 65: page 0 before attention from the launch's rows; page 1 stays open.
        assert_eq!(prefill(65, 4096, &owners), [(before(0), launched(0..1, 0)), (before(1), launched(0..1, 0))]);
        // 128: page 0 before, page 1 after.
        assert_eq!(prefill(128, 4096, &owners), [(before(0), launched(0..1, 0)), (after(0), staged(1)),
            (before(1), launched(0..1, 0)), (after(1), staged(1))]);
        // 8192 in two 4096-row units: pages 0..64 in the first, 64..127 then 127 after in the second.
        assert_eq!(prefill(8192, 4096, &[true]), [(before(0), launched(0..64, 0)), (before(0), launched(64..127, 4096)),
            (after(0), staged(127))]);
        // GLM Flash's 256-row units: every page once, the last from staging.
        let flash = prefill(8192, 256, &[true]);
        let pages: Vec<u32> = flash.iter().flat_map(|(_, seals)| seals.iter().map(|s| s.unit - 500)).collect();
        assert_eq!(pages, (0..128).collect::<Vec<_>>());
        assert_eq!(flash.last().unwrap(), &(after(0), staged(127)));
        // Short prompts seal nothing.
        assert!(prefill(40, 4096, &owners).is_empty());
    }

    /// Decode and verify seal after the host commit that completed a page, once, on every rank.
    #[test]
    fn commits_seal_completed_pages_on_every_rank() {
        let (latent, recorders) = latent(&[true, true], 2);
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
        assert!(latent.prefill(0, 9, &seals, true).is_ok() && recorders[0].launches.take().is_empty());
        assert!(latent.prefill(5, 0, &seals, true).is_err());
    }

    #[test]
    fn packed_members_share_a_launch_and_keep_their_rows() {
        let (latent, recorders) = latent(&[true], 1);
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

    #[test]
    fn page_programs_follow_each_page_geometry() {
        use MlaKvLayout::*;
        let names = |prefix, record, owners: &[bool]| page_programs(prefix, record, owners.iter().copied())
            .into_iter().map(|program| program.name).collect::<Vec<_>>();
        assert_eq!(names("glm", I4mRopeI8, &[true; 78]), ["glm_mla_bms_open_write_kvi4m_i8", "glm_mla_bms_seal_kvi4m_i8"]);
        assert_eq!(names("glm", I4m, &[true; 78]), ["glm_mla_bms_open_write_kvi4m", "glm_mla_bms_seal_kvi4m"]);
        assert_eq!(names("ml4", I4mRopeI8, &[true, false, true]), ["ml4_mla_bms_open_write_kvi4m_i8", "ml4_mla_bms_seal_kvi4m_i8",
            "ml4_mla_bms_open_write_nope_kvi4m", "ml4_mla_bms_seal_nope_kvi4m"]);
        assert_eq!(names("glmf", I4m, &[false; 6]), ["glmf_mla_bms_open_write_kvi4m", "glmf_mla_bms_seal_kvi4m"]);
        for record in [Fp8, I4] { assert!(page_programs("glm", record, [true]).is_empty()); }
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
            && error.contains("glm_mla_bms_seal_kvi4m_i8"), "{error}");
        // SparkInfer's exports (mla_bms.py at 9fc58495d1) at i4m:i8's 23,616 B RoPE page.
        let sparkinfer = |program: &PageProgram, stride: u64| serde_json::json!({"name": program.name,
            "pointers": program.abi.pointers.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
            "scalars": program.abi.scalars.iter().map(|(n, t)| serde_json::json!({"name": n, "type": t})).collect::<Vec<_>>(),
            "geometry": {"page_rows": 64, "page_stride_bytes": stride, "rope_fmt": "i8"}});
        entries.extend(bases.iter().map(|base| entry(&export(base, record))));
        let exported = |stride| { let mut all = entries.clone(); all.extend(programs.iter().map(|p| sparkinfer(p, stride))); manifest(&all) };
        require_programs("glm5", record, &exported(23_616), &programs).unwrap();
        // Every program exported, the launch is still refused until the engine launches them.
        let error = require_launchable("glm5", record, &exported(23_616), &programs).unwrap_err().to_string();
        assert!(error.contains("glm5 MLA_KV_CACHE=i4m:i8: this build exports the BMS programs, but its engine does not launch")
            && error.contains("unsealed"), "{error}");
        for &record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            require_launchable("glm5", record, &today, &[]).unwrap();
        }
        // An export at another page stride (the i4m RoPE page) is refused, naming it.
        let error = require_programs("glm5", record, &exported(27_712), &programs).unwrap_err().to_string();
        assert!(error.contains("glm_mla_bms_open_write_kvi4m_i8: BMS page geometry") && error.contains("23616 B pages"), "{error}");
        // So is one with other operands (the shared GQA seal list).
        let mut wrong = exported(23_616);
        let seal = wrong["programs"].as_array_mut().unwrap().iter_mut().find(|e| e["name"] == "glm_mla_bms_seal_kvi4m_i8").unwrap();
        seal["pointers"] = serde_json::json!([{"name": "rows"}, {"name": "staging"}, {"name": "kv_cache"}, {"name": "seals"}]);
        let error = require_programs("glm5", record, &wrong, &programs).unwrap_err().to_string();
        assert!(error.contains("glm_mla_bms_seal_kvi4m_i8: BMS operands differ from SparkInfer's mla_bms_seal"), "{error}");
        // The seal alone missing still refuses.
        let mut all = entries.clone();
        all.push(sparkinfer(&programs[0], 23_616));
        let error = require_programs("glm5", record, &manifest(&all), &programs).unwrap_err().to_string();
        assert!(error.contains("absent from PROGRAMS.json: glm_mla_bms_seal_kvi4m_i8)"), "{error}");
    }
}
