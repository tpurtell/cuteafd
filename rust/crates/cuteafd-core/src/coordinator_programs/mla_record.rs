//! One MLA record per launch, chosen once before any program lookup, charge or load.
//!
//! The base exports of [`super::fp8_base_record`]'s families use FP8 records; the others carry
//! `_kv{tag}`. Planning edits its manifest and the FFI edits its loaded programs, both from
//! [`select_mla_record`]'s single plan. After it, the launch's programs have their normal (base)
//! names. The FFI reads that plan from the launch's manifest and never selects again. Each
//! program keeps its real export name beside its normal one ([`EXPORT_NAME`] here,
//! `ProgramSpec::name` in the FFI). Nothing falls back to another record.
//!
//! "Once" means one record selection for each copy a launch makes, on that copy's raw export
//! names; every copy starts from the raw file and uses the launch's one record. Card plans may
//! be selected again for each device, but only on a copy whose record is already selected:
//! [`super::select_card_plans`] restores scratch and geometry from the export's own kept plans,
//! and [`super::select_core_view_plans`] then derives scratch from that geometry alone.
use crate::attention::{sparse_mla_precision_stem, AttentionPrecision};
use crate::MlaKvLayout;
#[cfg(test)]
use crate::PhysicalKvLayout;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The family whose FP8 choice is tracked too. GLM 5.3 and Mistral Large 4 also select other
/// records ([`Lane`]), which are tracked, but their FP8 launches are left exactly as they were.
/// Any other family needs its own program list, a check that its graphs cannot outlive its
/// programs, and the record in its saved memory figures, before it gets a [`Lane`].
pub const SELECTING_FAMILY: &str = "glm5_flash";
/// The export name of a manifest entry that [`select_mla_record_manifest`] renamed.
pub const EXPORT_NAME: &str = "export_name";
/// Manifest key naming the family and record already selected (FP8 only for
/// [`SELECTING_FAMILY`]). It exists only in memory, and nothing saves that copy.
pub(super) const SELECTED: &str = "selected_mla_record";
/// Records per latent KV page.
const PAGE_ROWS: u64 = 64;
/// The records GLM Flash's NoPE layers can have besides FP8. Every one has its own tag and size.
const NOPE_RECORDS: [MlaKvLayout; 3] = [MlaKvLayout::Bf16, MlaKvLayout::I8, MlaKvLayout::I4];
/// The records a layer with a RoPE key can have besides FP8 (GLM 5.3, and ML4's RoPE layers).
const ROPE_RECORDS: [MlaKvLayout; 5] = [MlaKvLayout::Bf16, MlaKvLayout::I8, MlaKvLayout::I8RopeI8,
    MlaKvLayout::I4, MlaKvLayout::I4RopeI8];
/// The BMS page records (#419): K1 `i4` records in 64-row pages that end in their block
/// headers. A NoPE layer of an `i4m:i8` launch stores `i4m`; GLM Flash takes `i4m` only. Their
/// programs carry their own tags (`_kvi4m`, `_kvi4m_i8`), and their gathers copy whole pages
/// of a stride no other record has.
const BMS_RECORDS: [MlaKvLayout; 2] = [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MlaRecordError {
    #[error("{family} has no {record} record programs: only GLM 5.3, GLM 5.3 Flash and Mistral Large 4 can select another record")]
    Family { family: String, record: MlaKvLayout },
    #[error("GLM 5.3 Flash has no {0} record: its layers have no RoPE key")]
    Record(MlaKvLayout),
    #[error("the launch's MLA record was already selected")]
    AlreadySelected,
    #[error("the launch's MLA record must be selected before its attention precision")]
    AfterPrecision,
    #[error("{record} records need the missing coordinator export {export}")]
    Missing { record: MlaKvLayout, export: String },
    #[error("program {0} appears twice")]
    Duplicate(String),
    #[error("program {0} has an unknown MLA record tag")]
    UnknownTag(String),
    #[error("{name}: expected {record} records ({field} {expected}), found {found}")]
    Metadata { name: String, record: MlaKvLayout, field: &'static str, expected: String, found: String },
    #[error("invalid program manifest")]
    Manifest,
    #[error("the launch's MLA record needs an attached manifest")]
    NoManifest,
    #[error("the saved selection does not match {0} records")]
    SelectionMismatch(MlaKvLayout),
    #[error("the {0} record selection renames no program")]
    EmptySelection(MlaKvLayout),
    #[error("no DeepSeek V4 program {0}")]
    RenameNotAttached(String),
    #[error("removed program {0} is not attached")]
    RemoveNotAttached(String),
    #[error("program {0} is both renamed and removed")]
    InBothLists(String),
    #[error("two programs would be renamed to {0}")]
    RepeatedTarget(String),
    #[error("renaming to {0} would replace an attached program")]
    TargetAttached(String),
    #[error("the raw manifest does not have the attached programs' names")]
    RawNames,
}

/// What one launch does with the programs it was given. Every name is an export name. Only this
/// module makes one.
#[derive(Debug, PartialEq, Eq)]
pub struct MlaRecordSelection {
    rename: BTreeMap<String, String>,
    remove: BTreeSet<String>,
}

impl MlaRecordSelection {
    fn empty() -> Self { Self { rename: BTreeMap::new(), remove: BTreeSet::new() } }

    /// Export name -> normal name, for the selected record's programs.
    pub fn rename(&self) -> &BTreeMap<String, String> { &self.rename }

    /// Every other record's programs, and every BF16-arithmetic alternate (of any family):
    /// these records have one reader per route, so precision selection is skipped, which
    /// would otherwise have removed the alternates.
    pub fn remove(&self) -> &BTreeSet<String> { &self.remove }
}

/// Checks a launch's saved `selection` against its attached program names, before anything changes.
/// FP8 has none, so its names aren't read. A removed program can give up its name to a renamed one.
pub(super) fn check_selection(selection: Option<&MlaRecordSelection>, record: MlaKvLayout, attached: &BTreeSet<&str>)
    -> Result<(), MlaRecordError> {
    if selection.is_some() != (record != MlaKvLayout::Fp8) { return Err(MlaRecordError::SelectionMismatch(record)); }
    let Some(MlaRecordSelection { rename, remove }) = selection else { return Ok(()) };
    if rename.is_empty() { return Err(MlaRecordError::EmptySelection(record)); }
    let missing = |name: &&String| !attached.contains(name.as_str());
    if let Some(name) = rename.keys().find(missing) { return Err(MlaRecordError::RenameNotAttached(name.clone())); }
    if let Some(name) = remove.iter().find(missing) { return Err(MlaRecordError::RemoveNotAttached(name.clone())); }
    if let Some(name) = rename.keys().find(|name| remove.contains(*name)) {
        return Err(MlaRecordError::InBothLists(name.clone()));
    }
    let mut targets = BTreeSet::new();
    if let Some(target) = rename.values().find(|target| !targets.insert(*target)) {
        return Err(MlaRecordError::RepeatedTarget(target.clone()));
    }
    match targets.into_iter().find(|target| attached.contains(target.as_str()) && !remove.contains(*target)) {
        Some(target) => Err(MlaRecordError::TargetAttached(target.clone())),
        None => Ok(()),
    }
}

/// A listed program's normal (FP8-base) name and the record it uses.
enum Listed { No, UnknownTag, Program { base: String, record: MlaKvLayout } }

fn digits(text: &str) -> bool { !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) }

/// A family that can select another record, and its own list of record-dependent programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lane { Flash, Glm, Ml4 }

impl Lane {
    /// The lane of a model family id.
    fn of(family: &str) -> Option<Self> {
        match family {
            SELECTING_FAMILY => Some(Self::Flash),
            "glm5" => Some(Self::Glm),
            "mistral_large4" => Some(Self::Ml4),
            _ => None,
        }
    }

    /// A normal program every launch in this lane needs, named when there is no listed one at all.
    fn required(self) -> &'static str {
        match self {
            Self::Flash => "glmf_mla_producer_m64",
            Self::Glm => "glm_sparse_mla_decode_m64",
            Self::Ml4 => "ml4_sparse_mla_decode_m64",
        }
    }

    /// The record-dependent programs: explicit lists, never a general suffix rule. `capped`
    /// names carry `_m{rows}`; the gathers serve any row count and have none. ML4's drafter
    /// (`ml4_draft*`) isn't listed: its ring has its own record, whatever the target's is.
    fn listed_base(self, stem: &str, capped: bool) -> bool {
        if !capped {
            return match self {
                Self::Flash => stem == "glmf_paged_staging_gather_kv",
                Self::Glm => stem == "glm_paged_staging_gather_kv",
                Self::Ml4 => matches!(stem, "ml4_paged_staging_gather_kv" | "ml4_paged_staging_gather_kv_nope"),
            };
        }
        let partial = |prefix: &str| stem.strip_prefix(prefix).and_then(|rest| rest.split_once("_s"))
            .is_some_and(|(begin, splits)| digits(begin) && digits(splits));
        match self {
            Self::Flash => matches!(stem, "glmf_mla_producer" | "glmf2_mla_producer"
                | "glmf_sparse_mla_decode" | "glmf_sparse_mla_prefill"
                | "glmf2_sparse_mla_decode" | "glmf2_sparse_mla_prefill" | "glmf_stage_rank_norm")
                || partial("glmf_sparse_mla_partial_h"),
            // `producer_bf16` takes BF16 weights: its record is still its own tag's.
            Self::Glm => matches!(stem, "glm_producer" | "glm2_producer" | "glm_producer_bf16" | "glm2_producer_bf16"
                | "glm_sparse_mla_decode" | "glm_sparse_mla_prefill"
                | "glm2_sparse_mla_decode" | "glm2_sparse_mla_prefill"
                | "glm_stage_rank_pack" | "glm2_stage_rank_pack")
                || partial("glm_sparse_mla_partial_h"),
            Self::Ml4 => matches!(stem, "ml4_rank_pack" | "ml4_rank_pack_nope"
                | "ml4_sparse_mla_decode" | "ml4_sparse_mla_prefill"
                | "ml4_sparse_mla_nope_decode" | "ml4_sparse_mla_nope_prefill"
                | "ml42_sparse_mla_decode" | "ml42_sparse_mla_prefill"
                | "ml42_sparse_mla_nope_decode" | "ml42_sparse_mla_nope_prefill")
                || partial("ml4_sparse_mla_partial_h") || partial("ml4_sparse_mla_nope_partial_h"),
        }
    }
}

/// Whether listed program `name` (normal or export name) handles records with a RoPE key.
fn has_rope(name: &str) -> bool { !name.starts_with("glmf") && !name.contains("_nope") }

/// The record a layer stores in a launch with `record`. Without a RoPE key, `i8:i8` is `i8` and
/// `i4:i8` is `i4`.
fn stored_record(record: MlaKvLayout, rope: bool) -> MlaKvLayout {
    match (record, rope) {
        (MlaKvLayout::I8RopeI8, false) => MlaKvLayout::I8,
        (MlaKvLayout::I4RopeI8, false) => MlaKvLayout::I4,
        (MlaKvLayout::I4mRopeI8, false) => MlaKvLayout::I4m,
        _ => record,
    }
}

/// Classifies one export name, without its BF16-arithmetic `_bf16` ending if it has one.
fn listed(lane: Lane, name: &str) -> Listed {
    let (core, live) = match name.strip_suffix("_live") {
        Some(core) => (core, "_live"),
        None => (name, ""),
    };
    let (stem, cap) = match core.rsplit_once("_m") {
        Some((stem, rows)) if digits(rows) => (stem, Some(rows)),
        _ => (core, None),
    };
    let base = |stem: &str| match cap {
        Some(rows) => format!("{stem}_m{rows}{live}"),
        None => format!("{stem}{live}"),
    };
    if lane.listed_base(stem, cap.is_some()) { return Listed::Program { base: base(stem), record: MlaKvLayout::Fp8 }; }
    for record in ROPE_RECORDS.into_iter().chain(BMS_RECORDS) {
        for rope in [true, false] {
            if stored_record(record, rope) != record { continue; }
            let Some(stem) = stem.strip_suffix(record.fp8_base_program_suffix(rope)) else { continue };
            if has_rope(stem) == rope && lane.listed_base(stem, cap.is_some()) {
                return Listed::Program { base: base(stem), record };
            }
        }
    }
    // Any other `_kv…` after a listed name, with or without its capacity, `_bf16`, or `_live`,
    // is a record or form this code does not know.
    let known = |name: &str| {
        let name = name.strip_suffix("_live").unwrap_or(name);
        let name = name.strip_suffix("_bf16").unwrap_or(name);
        let stem = name.rsplit_once("_m").filter(|(_, rows)| digits(rows)).map_or(name, |(stem, _)| stem);
        lane.listed_base(stem, true) || lane.listed_base(stem, false)
    };
    if name.match_indices("_kv").any(|(at, _)| known(&name[..at])) {
        return Listed::UnknownTag;
    }
    Listed::No
}

/// BMS pages verify at most 64 rows per step (one open page per request) and stage-1 BMS
/// decodes graphless (#419), so wide-decode (`_m128`) and zero-waste live (`_live`) bases are
/// never exported or required for BMS records (#419 x #436). On a BMS launch, FP8/K2 `_m128`
/// and `_live` exports are removed cleanly so they can never be launched.
fn bms_omits_base(base: &str) -> bool {
    base.ends_with("_live") || matches!(base.rsplit_once("_m"), Some((_, "128")))
}

/// The plan for a launch of `family` (its model family id) with `record`, from the export names
/// it has. `None` for FP8: that launch is unchanged and keeps its precision selection.
/// Every program that has any record's export must have the selected record's one too (except
/// wide-decode `_m128` and graphless `_live` bases on BMS launches, which are removed without
/// requiring BMS exports).
/// A `_bf16` alternate reads FP8 records, so it counts as one, even without its FP8 base.
pub(super) fn select_mla_record<'a>(family: &str, record: MlaKvLayout, names: impl IntoIterator<Item = &'a str>)
    -> Result<Option<MlaRecordSelection>, MlaRecordError> {
    if record == MlaKvLayout::Fp8 { return Ok(None); }
    let Some(lane) = Lane::of(family) else { return Err(MlaRecordError::Family { family: family.into(), record }) };
    if lane == Lane::Flash && !NOPE_RECORDS.contains(&record) && record != MlaKvLayout::I4m {
        return Err(MlaRecordError::Record(record));
    }
    let (mut seen, mut bases) = (BTreeSet::new(), BTreeSet::new());
    let mut selection = MlaRecordSelection::empty();
    let mut found = HashMap::new();
    for name in names {
        if !seen.insert(name) { return Err(MlaRecordError::Duplicate(name.into())); }
        let (stem, alternate) = match sparse_mla_precision_stem(name) {
            Some((stem, AttentionPrecision::Bf16)) => (stem, true),
            _ => (std::borrow::Cow::Borrowed(name), false),
        };
        match listed(lane, stem.as_ref()) {
            Listed::UnknownTag => return Err(MlaRecordError::UnknownTag(name.into())),
            Listed::Program { base, record: own } => {
                if record.is_bms() && bms_omits_base(&base) {
                    selection.remove.insert(name.into());
                    continue;
                }
                if alternate || own != stored_record(record, has_rope(&base)) {
                    selection.remove.insert(name.into());
                } else if found.insert(base.clone(), name).is_some() {
                    return Err(MlaRecordError::Duplicate(base));
                }
                bases.insert(base);
            }
            _ if alternate => { selection.remove.insert(name.into()); }
            _ => {}
        }
    }
    for base in &bases {
        let Some(export) = found.get(base) else {
            return Err(MlaRecordError::Missing { record, export: export_name(base, record) });
        };
        selection.rename.insert((*export).into(), base.clone());
    }
    if selection.rename.is_empty() {
        return Err(MlaRecordError::Missing { record, export: export_name(lane.required(), record) });
    }
    Ok(Some(selection))
}

/// The export names a launch of `family` with `record` needs among `names` (the raw manifest's):
/// `record`'s own export of every listed program any record exports, as [`select_mla_record`]
/// requires them. A BMS launch's program gate names the absent ones before selecting.
pub fn record_exports<'a>(family: &str, record: MlaKvLayout, names: impl IntoIterator<Item = &'a str>)
    -> Result<BTreeSet<String>, MlaRecordError> {
    let Some(lane) = Lane::of(family) else { return Err(MlaRecordError::Family { family: family.into(), record }) };
    let mut exports = BTreeSet::new();
    for name in names {
        let stem = match sparse_mla_precision_stem(name) {
            Some((stem, AttentionPrecision::Bf16)) => stem,
            _ => std::borrow::Cow::Borrowed(name),
        };
        if let Listed::Program { base, .. } = listed(lane, stem.as_ref()) {
            if !(record.is_bms() && bms_omits_base(&base)) {
                exports.insert(export_name(&base, record));
            }
        }
    }
    Ok(exports)
}

/// The export name of normal program `base` for `record`: the tag goes before `_m{rows}` (and any
/// trailing `_live`), else before `_live` / last.
fn export_name(base: &str, record: MlaKvLayout) -> String {
    let tag = record.fp8_base_program_suffix(has_rope(base));
    let (core, live) = match base.strip_suffix("_live") {
        Some(core) => (core, "_live"),
        None => (base, ""),
    };
    match core.rsplit_once("_m") {
        Some((stem, rows)) if digits(rows) => format!("{stem}{tag}_m{rows}{live}"),
        _ => format!("{core}{tag}{live}"),
    }
}

/// Checks that export `name`'s own `geometry` says it uses `record`, before it gets its normal name.
///
/// Producers, readers, partials, `rank_norm` and `rank_pack` report their record's tag and size;
/// both must match. The gathers copy whole pages and report only sizes, with no tag. That is
/// enough because each layer kind's six (RoPE) or four (NoPE) records all have different sizes,
/// and the two kinds share none (a test keeps that true); a BMS page's records are the size of
/// its K1 `i4` record, but its page stride (records then block headers) is its own. A layout
/// without that property must check a tag (or another exact fact) instead. BMS readers and
/// writers also report their page stride.
pub fn check_mla_record_geometry(name: &str, record: MlaKvLayout, geometry: &serde_json::Value)
    -> Result<(), MlaRecordError> {
    let rope = has_rope(name);
    let record = stored_record(record, rope);
    let bytes = if rope { record.record_bytes() } else { record.nope_record_bytes() } as u64;
    let check = |field: &'static str, expected: serde_json::Value| {
        let found = &geometry[field];
        (*found == expected).then_some(()).ok_or_else(|| MlaRecordError::Metadata {
            name: name.into(), record, field, expected: expected.to_string(), found: found.to_string() })
    };
    // A BMS page's 64 records end in their block headers.
    let page_bytes = record.page_bytes(if rope { crate::MLA_ROPE_DIMS } else { 0 }, PAGE_ROWS as usize) as u64;
    if name.contains("_paged_staging_gather_kv") {
        check("row_bytes", bytes.into())?;
        check("page_rows", PAGE_ROWS.into())?;
        check("page_bytes", page_bytes.into())
    } else {
        check("kv_cache", record.program_tag().into())?;
        check("record_bytes", bytes.into())?;
        if record.is_bms() { check("page_stride_bytes", page_bytes.into())?; }
        Ok(())
    }
}

/// Edits the parsed manifest that planning reads, and returns the selection that
/// `Programs::with_mla_record` later makes on the loaded programs (`None` for FP8). Call it once per copy, on the raw manifest and before precision selection, which
/// only FP8 then uses. For [`SELECTING_FAMILY`], FP8 only records the choice; FP8 in any other
/// family, GLM 5.3 and Mistral Large 4 included, changes nothing. Each renamed entry keeps its export name under [`EXPORT_NAME`]. On
/// any error the manifest is unchanged.
///
/// A manifest cannot show that precision was selected first (after FP8 precision it equals one
/// exported without alternates), so only the FFI refuses that order. It still cannot choose
/// a wrong program here: precision selection never renames, edits or removes another record's
/// export, and every FP8 program, whatever its arithmetic, is removed.
pub(super) fn select_mla_record_manifest(manifest: &mut serde_json::Value, family: &str, record: MlaKvLayout)
    -> Result<Option<MlaRecordSelection>, MlaRecordError> {
    if manifest.get(SELECTED).is_some() { return Err(MlaRecordError::AlreadySelected); }
    let marker = serde_json::json!({"family": family, "record": record.label()});
    if record == MlaKvLayout::Fp8 {
        if family == SELECTING_FAMILY {
            manifest.as_object_mut().ok_or(MlaRecordError::Manifest)?.insert(SELECTED.into(), marker);
        }
        return Ok(None);
    }
    let entries = manifest["programs"].as_array().ok_or(MlaRecordError::Manifest)?;
    let names = entries.iter().map(|entry| entry["name"].as_str().ok_or(MlaRecordError::Manifest))
        .collect::<Result<Vec<_>, _>>()?;
    let Some(selection) = select_mla_record(family, record, names)? else { return Ok(None) };
    for entry in entries {
        let Some(name) = entry["name"].as_str().filter(|name| selection.rename.contains_key(*name)) else { continue };
        check_mla_record_geometry(name, record, &entry["geometry"])?;
        for plan in entry["card_plans"].as_array().into_iter().flatten() {
            check_mla_record_geometry(name, record, &plan["geometry"])?;
        }
    }
    let entries = manifest["programs"].as_array_mut().ok_or(MlaRecordError::Manifest)?;
    entries.retain(|entry| !entry["name"].as_str().is_some_and(|name| selection.remove.contains(name)));
    for entry in entries {
        let Some(normal) = entry["name"].as_str().and_then(|name| selection.rename.get(name)) else { continue };
        let export = std::mem::replace(&mut entry["name"], normal.as_str().into());
        entry[EXPORT_NAME] = export;
    }
    manifest[SELECTED] = marker;
    Ok(Some(selection))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::listed as listed_in;
    use serde_json::{json, Value};

    /// GLM Flash's own list.
    fn listed(name: &str) -> Listed { listed_in(Lane::Flash, name) }

    /// Every listed base program, as the published GLM Flash set names them.
    const BASES: [&str; 36] = [
        "glmf_mla_producer_m64", "glmf_mla_producer_m128", "glmf_mla_producer_m4096",
        "glmf2_mla_producer_m64", "glmf2_mla_producer_m128", "glmf2_mla_producer_m4096",
        "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m128", "glmf_sparse_mla_prefill_m4096",
        "glmf2_sparse_mla_decode_m64", "glmf2_sparse_mla_decode_m128", "glmf2_sparse_mla_prefill_m4096",
        "glmf_sparse_mla_partial_h0_s1_m64", "glmf_sparse_mla_partial_h0_s1_m128",
        "glmf_sparse_mla_partial_h0_s4_m64", "glmf_sparse_mla_partial_h0_s4_m128",
        "glmf_sparse_mla_partial_h0_s9_m64", "glmf_sparse_mla_partial_h0_s9_m128",
        "glmf_sparse_mla_partial_h0_s11_m64", "glmf_sparse_mla_partial_h0_s11_m128",
        "glmf_sparse_mla_partial_h0_s33_m64", "glmf_sparse_mla_partial_h0_s33_m128",
        "glmf_sparse_mla_partial_h32_s1_m64", "glmf_sparse_mla_partial_h32_s1_m128",
        "glmf_sparse_mla_partial_h32_s4_m64", "glmf_sparse_mla_partial_h32_s4_m128",
        "glmf_sparse_mla_partial_h32_s9_m64", "glmf_sparse_mla_partial_h32_s9_m128",
        "glmf_sparse_mla_partial_h32_s11_m64", "glmf_sparse_mla_partial_h32_s11_m128",
        "glmf_sparse_mla_partial_h32_s33_m64", "glmf_sparse_mla_partial_h32_s33_m128",
        "glmf_stage_rank_norm_m64", "glmf_stage_rank_norm_m128", "glmf_stage_rank_norm_m4096",
        "glmf_paged_staging_gather_kv",
    ];
    /// Names that look close but belong to no record, with other families' programs.
    const OTHERS: [&str; 12] = [
        "glmf_kda_m64", "glmf_head_block_fp8", "glmf_stage_index_projected_c_m64", "glmf_paged_staging_gather_index",
        "glmf_index_topk_decode_m64", "glm_sparse_mla_decode_m64", "glm_sparse_mla_decode_kvi8_m64", "glm_stage_rank_pack_kvi8_m64",
        "ml4_sparse_mla_nope_decode_kvi8_m64", "mimo_full_attention_kvint8_decode_m64", "dsv4f_sparse_mla_decode_win_m64", "glmf_o_m64",
    ];
    const ALTERNATES: [&str; 4] = ["glmf_sparse_mla_decode_m64_bf16", "glmf_sparse_mla_partial_h0_s4_m64_bf16",
        "glm_sparse_mla_decode_m64_bf16", "dsv4f_sparse_mla_decode_win_m64_bf16"];

    fn geometry(name: &str, record: MlaKvLayout) -> Value {
        let bytes = record.nope_record_bytes() as u64;
        if name.contains("gather_kv") { return json!({"row_bytes": bytes, "page_rows": 64, "page_bytes": bytes * 64}); }
        if record == MlaKvLayout::Fp8 { return json!({"record_bytes": bytes}); }
        json!({"kv_cache": record.program_tag(), "record_bytes": bytes})
    }
    fn entry(name: &str, record: MlaKvLayout) -> Value {
        let g = geometry(name, record);
        let mut entry = json!({"name": name, "geometry": g, "scratch_bytes_at_capacity": {"scratch": name.len()}});
        if name.contains("sparse_mla_decode") {
            entry["card_plans"] = json!([{"sm_count": 170, "geometry": g}, {"sm_count": 188, "geometry": g}]);
        }
        entry
    }
    /// All four records of every listed program, plus everything else.
    fn mixed() -> Vec<Value> {
        let mut out = Vec::new();
        for base in BASES {
            for record in [MlaKvLayout::Fp8, MlaKvLayout::I4, MlaKvLayout::Bf16, MlaKvLayout::I8] {
                let name = if record == MlaKvLayout::Fp8 { base.to_owned() } else { export_name(base, record) };
                out.push(entry(&name, record));
            }
        }
        out.extend(OTHERS.iter().chain(&ALTERNATES).map(|name| json!({"name": name})));
        out
    }
    fn manifest(programs: Vec<Value>) -> Value { json!({"programs": programs, "families": {}}) }
    fn names(manifest: &Value) -> Vec<String> {
        manifest["programs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap().to_owned()).collect()
    }
    fn refused(manifest: &Value, family: &str, record: MlaKvLayout) -> MlaRecordError {
        let mut changed = manifest.clone();
        let error = select_mla_record_manifest(&mut changed, family, record).unwrap_err();
        assert_eq!(changed, *manifest, "an error must leave the manifest unchanged");
        error
    }

    #[test]
    fn each_record_gets_only_its_own_programs_under_their_normal_names() {
        for reverse in [false, true] {
            let mut programs = mixed();
            if reverse { programs.reverse(); }
            for record in NOPE_RECORDS {
                let mut selected = manifest(programs.clone());
                select_mla_record_manifest(&mut selected, "glm5_flash", record).unwrap();
                let mut expected: Vec<_> = BASES.iter().chain(&OTHERS).map(|n| n.to_string()).collect();
                let mut got = names(&selected);
                expected.sort();
                got.sort();
                assert_eq!(got, expected, "{record}");
                for program in selected["programs"].as_array().unwrap() {
                    let name = program["name"].as_str().unwrap();
                    if !BASES.contains(&name) {
                        assert!(program.get(EXPORT_NAME).is_none(), "{name}");
                        continue;
                    }
                    // Scratch and geometry come from the same export as the name.
                    let export = export_name(name, record);
                    assert_eq!(program[EXPORT_NAME], export.as_str());
                    assert_eq!(program["scratch_bytes_at_capacity"]["scratch"], export.len());
                    check_mla_record_geometry(&export, record, &program["geometry"]).unwrap();
                }
            }
        }
    }

    /// Each check, and the first error when two apply. No real selection can be like these.
    #[test]
    fn a_saved_selection_must_match_the_record_and_the_attached_names() {
        use MlaKvLayout::{Fp8, I8};
        let saved = |rename: &[(&str, &str)], remove: &[&str]| MlaRecordSelection {
            rename: rename.iter().map(|(export, normal)| (export.to_string(), normal.to_string())).collect(),
            remove: remove.iter().map(|name| name.to_string()).collect() };
        let check = |selection: &MlaRecordSelection, record, attached: &[&str]|
            check_selection(Some(selection), record, &attached.iter().copied().collect()).map_err(|e| (e.to_string(), e));
        let valid = saved(&[("a8", "a"), ("b8", "b")], &["a"]);
        assert_eq!(check(&valid, I8, &["a", "a8", "b8", "other"]), Ok(()), "a removed name can be reused");
        assert_eq!(check_selection(None, Fp8, &BTreeSet::new()), Ok(()));
        let error = check_selection(None, I8, &BTreeSet::new()).unwrap_err();
        assert_eq!((error.to_string().as_str(), &error), ("the saved selection does not match i8 records", &MlaRecordError::SelectionMismatch(I8)));
        for (selection, record, attached, text, error) in [
            (&valid, Fp8, &[][..], "the saved selection does not match fp8 records", MlaRecordError::SelectionMismatch(Fp8)),
            (&saved(&[], &["gone"]), I8, &[], "the i8 record selection renames no program", MlaRecordError::EmptySelection(I8)),
            (&valid, I8, &["b8"], "no DeepSeek V4 program a8", MlaRecordError::RenameNotAttached("a8".into())),
            (&valid, I8, &["a8", "b", "b8"], "removed program a is not attached", MlaRecordError::RemoveNotAttached("a".into())),
            (&saved(&[("a8", "x"), ("b8", "x")], &["a8"]), I8, &["a8", "b8"], "program a8 is both renamed and removed",
                MlaRecordError::InBothLists("a8".into())),
            (&saved(&[("a8", "x"), ("b8", "x")], &[]), I8, &["a8", "b8", "x"], "two programs would be renamed to x",
                MlaRecordError::RepeatedTarget("x".into())),
            (&valid, I8, &["a", "a8", "b", "b8"], "renaming to b would replace an attached program", MlaRecordError::TargetAttached("b".into())),
            (&saved(&[("a8", "b8"), ("b8", "b")], &[]), I8, &["a8", "b8"], "renaming to b8 would replace an attached program",
                MlaRecordError::TargetAttached("b8".into())),
        ] {
            assert_eq!(check(selection, record, attached), Err((text.to_owned(), error)));
        }
    }

    /// MiMo, Step-5 and Muse have their own record filters. Those never drop a Flash program, and a
    /// Flash selection never renames, removes or changes their programs. The names and results are
    /// written by hand.
    #[test]
    fn flash_selection_and_other_families_record_filters_leave_each_other_alone() {
        use crate::coordinator_programs::{muse_legacy_kv_program, p3c_staged_kv_program};
        const STAGED: [&str; 5] = ["mimo_full_qkv_post_kv_i8", "mimof2_swa_attention_kv_i8_decode_m64",
            "mimop_full_attention_kvfp8_prefill_m4096", "step5_csa_attention_kv_i8_i4", "step52_pack_int_kv_plane_i4"];
        const MUSE: [&str; 2] = ["muse_attention_full_decode_kv_i8", "muse2_swa_commit_kv_i8"];
        for name in STAGED { assert!(p3c_staged_kv_program(name), "{name} is staged"); }
        for name in MUSE { assert!(!muse_legacy_kv_program(name, crate::GqaRowKvLayout::Bf16), "{name} isn't a BF16 program"); }
        let others: Vec<Value> = STAGED.iter().chain(&MUSE).map(|name| json!({"name": name, "geometry": {"own": name}})).collect();
        for record in NOPE_RECORDS {
            for base in BASES {
                for name in [base.to_owned(), export_name(base, record)] {
                    assert!(!p3c_staged_kv_program(&name), "{name}");
                    assert!(muse_legacy_kv_program(&name, crate::GqaRowKvLayout::Bf16), "{name}");
                }
            }
            let mut selected = manifest(mixed().into_iter().chain(others.clone()).collect());
            let selection = select_mla_record_manifest(&mut selected, "glm5_flash", record)
                .unwrap_or_else(|error| panic!("{record}: {error}")).unwrap();
            let programs = selected["programs"].as_array().unwrap();
            for other in &others {
                let name = other["name"].as_str().unwrap();
                assert_eq!(programs.iter().filter(|p| p["name"] == name).collect::<Vec<_>>(), [other], "{record} {name}");
                assert!(!selection.rename().contains_key(name) && !selection.remove().contains(name)
                    && !selection.rename().values().any(|normal| normal == name), "{record} {name}");
            }
        }
    }

    #[test]
    fn export_names_match_the_exporter() {
        for (base, record, export) in [
            ("glmf_mla_producer_m64", MlaKvLayout::I8, "glmf_mla_producer_kvi8_m64"),
            ("glmf2_sparse_mla_prefill_m4096", MlaKvLayout::I4, "glmf2_sparse_mla_prefill_kvi4_m4096"),
            ("glmf_sparse_mla_partial_h32_s11_m64", MlaKvLayout::Bf16, "glmf_sparse_mla_partial_h32_s11_kvbf16_m64"),
            ("glmf_paged_staging_gather_kv", MlaKvLayout::I8, "glmf_paged_staging_gather_kv_kvi8"),
        ] {
            assert_eq!(export_name(base, record), export);
        }
    }

    #[test]
    fn fp8_and_its_precision_choice_do_not_change() {
        let programs = mixed();
        let without_base = programs.iter().filter(|p| !BASES.contains(&p["name"].as_str().unwrap())).cloned().collect();
        for (programs, label) in [(programs.clone(), "mixed"), (without_base, "no FP8 base"), (Vec::new(), "empty")] {
            for family in ["glm5_flash", "glm5", "mistral_large4", "deepseek_v4", "mimo_v2", "kimi_k3", "qwen4"] {
                let original = manifest(programs.clone());
                let mut selected = original.clone();
                select_mla_record_manifest(&mut selected, family, MlaKvLayout::Fp8).unwrap();
                // Only the marker, and only for the family that can select another record.
                let marker = selected.as_object_mut().unwrap().remove(SELECTED);
                assert_eq!(marker, (family == SELECTING_FAMILY).then(|| json!({"family": family, "record": "fp8"})));
                assert_eq!(selected, original, "{label} {family}");
                assert_eq!(select_mla_record(family, MlaKvLayout::Fp8, names(&original).iter().map(String::as_str)), Ok(None));
            }
        }
    }

    #[test]
    fn no_fp8_base_is_needed_and_no_alternate_is_kept() {
        let exports = BASES.iter().map(|base| entry(&export_name(base, MlaKvLayout::I8), MlaKvLayout::I8))
            .chain(ALTERNATES.iter().map(|name| json!({"name": name}))).collect();
        let mut selected = manifest(exports);
        select_mla_record_manifest(&mut selected, "glm5_flash", MlaKvLayout::I8).unwrap();
        assert_eq!(names(&selected), BASES);
    }

    /// An alternate reads FP8 records, so its route exists even with no FP8 base. The expected
    /// export names are written here, not made by the code under test.
    #[test]
    fn a_route_with_only_its_bf16_alternate_still_needs_the_selected_record() {
        for (record, tag) in [(MlaKvLayout::Bf16, "_kvbf16"), (MlaKvLayout::I8, "_kvi8"), (MlaKvLayout::I4, "_kvi4")] {
            for stem in ["glmf_sparse_mla_decode", "glmf2_sparse_mla_decode", "glmf_sparse_mla_partial_h0_s4"] {
                let (base, export) = (format!("{stem}_m64"), format!("{stem}{tag}_m64"));
                let mut programs = vec![entry(&format!("glmf_mla_producer{tag}_m64"), record), json!({"name": format!("{base}_bf16")})];
                assert_eq!(refused(&manifest(programs.clone()), "glm5_flash", record),
                    MlaRecordError::Missing { record, export: export.clone() });
                programs.push(entry(&export, record));
                let mut selected = manifest(programs);
                select_mla_record_manifest(&mut selected, "glm5_flash", record).unwrap();
                assert_eq!(names(&selected), ["glmf_mla_producer_m64".to_owned(), base]);
            }
        }
    }

    #[test]
    fn each_missing_program_is_named_and_never_replaced() {
        for record in NOPE_RECORDS {
            for base in BASES {
                let missing = export_name(base, record);
                let programs = mixed().into_iter().filter(|p| p["name"] != missing.as_str()).collect();
                assert_eq!(refused(&manifest(programs), "glm5_flash", record),
                    MlaRecordError::Missing { record, export: missing });
            }
            // Today's published set has FP8 programs only.
            let published = BASES.iter().map(|base| entry(base, MlaKvLayout::Fp8)).collect();
            assert!(matches!(refused(&manifest(published), "glm5_flash", record), MlaRecordError::Missing { .. }));
            assert!(matches!(refused(&manifest(Vec::new()), "glm5_flash", record), MlaRecordError::Missing { .. }));
        }
    }

    #[test]
    fn a_launch_selects_once_fp8_included() {
        for first in NOPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]) {
            let mut selected = manifest(mixed());
            select_mla_record_manifest(&mut selected, "glm5_flash", first).unwrap();
            for second in MlaKvLayout::ALL.iter().copied() {
                assert_eq!(refused(&selected, "glm5_flash", second), MlaRecordError::AlreadySelected, "{first} {second}");
            }
        }
        // Families that cannot select another record are not tracked: their FP8 stays a no-op.
        let mut other = manifest(mixed());
        for _ in 0..2 { select_mla_record_manifest(&mut other, "glm5", MlaKvLayout::Fp8).unwrap(); }
        assert_eq!(other, manifest(mixed()));
        assert_eq!(refused(&json!([]), "glm5_flash", MlaKvLayout::Fp8), MlaRecordError::Manifest);
    }

    /// The order the FFI refuses and a manifest cannot show: the same exports are still selected.
    #[test]
    fn selecting_precision_first_still_takes_only_the_records_own_exports() {
        use crate::attention::select_sparse_mla_manifest;
        let listed_entries = |manifest: &Value| -> Vec<Value> {
            manifest["programs"].as_array().unwrap().iter()
                .filter(|p| BASES.contains(&p["name"].as_str().unwrap())).cloned().collect()
        };
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            for record in NOPE_RECORDS {
                let mut expected = manifest(mixed());
                select_mla_record_manifest(&mut expected, "glm5_flash", record).unwrap();
                let mut wrong_order = manifest(mixed());
                select_sparse_mla_manifest(&mut wrong_order, precision);
                select_mla_record_manifest(&mut wrong_order, "glm5_flash", record).unwrap();
                assert_eq!(listed_entries(&wrong_order), listed_entries(&expected), "{precision} {record}");
                // Precision selection afterwards changes nothing either.
                let mut after = expected.clone();
                select_sparse_mla_manifest(&mut after, precision);
                assert_eq!(after, expected, "{precision} {record}");
                // With an export missing, a BF16-arithmetic FP8 reader never takes its place.
                let missing = export_name("glmf_sparse_mla_decode_m64", record);
                let mut broken = manifest(mixed().into_iter().filter(|p| p["name"] != missing.as_str()).collect());
                select_sparse_mla_manifest(&mut broken, precision);
                assert_eq!(refused(&broken, "glm5_flash", record), MlaRecordError::Missing { record, export: missing });
            }
            // FP8 then precision is the normal order, and gives what precision alone gives.
            let mut fp8 = manifest(mixed());
            select_mla_record_manifest(&mut fp8, "glm5_flash", MlaKvLayout::Fp8).unwrap();
            select_sparse_mla_manifest(&mut fp8, precision);
            fp8.as_object_mut().unwrap().remove(SELECTED);
            let mut alone = manifest(mixed());
            select_sparse_mla_manifest(&mut alone, precision);
            assert_eq!(fp8, alone, "{precision}");
        }
    }

    /// Planning selects the lead card, then each card again on a clone. Every repeat must give
    /// the selected record's own plan for that card, whatever was selected before it.
    #[test]
    fn repeated_card_plans_use_the_selected_records_own_scratch() {
        use crate::coordinator_programs::{select_card_plans, select_core_view_plans, AttentionReductionPlan};
        let plan = AttentionReductionPlan::new(64, None, None).unwrap();
        let readers: Vec<&str> = BASES.into_iter().filter(|base| base.contains("sparse_mla_decode")).collect();
        let mut programs = mixed();
        // Every reader, record, card and recipe gets its own scratch.
        let mut next = 1_000u64;
        let mut own = HashMap::new();
        for program in &mut programs {
            let name = program["name"].as_str().unwrap().to_owned();
            if !name.contains("sparse_mla_decode") || program.get("card_plans").is_none() { continue; }
            for (card, sms) in [170u32, 188].into_iter().enumerate() {
                next += 1_000;
                let mut geometry = program["geometry"].clone();
                geometry["attention_plan_capacity_rows"] = 64.into();
                geometry["attention_plan_scratch"] = json!([{"rows_cap": 64, "scratch": next + 1}]);
                program["card_plans"][card] = json!({"sm_count": sms, "geometry": geometry,
                    "scratch_bytes_at_capacity": {"scratch": next}});
                own.insert((name.clone(), sms), next + 1);
            }
        }
        let select = |manifest: &mut Value, sms: u32| {
            select_card_plans(manifest, sms).unwrap();
            select_core_view_plans(manifest, plan, |name| name.starts_with("glmf")).unwrap();
        };
        for record in NOPE_RECORDS {
            let mut selected = manifest(programs.clone());
            select_mla_record_manifest(&mut selected, "glm5_flash", record).unwrap();
            for order in [&[170][..], &[188], &[170, 170], &[188, 188], &[170, 188], &[188, 170], &[170, 188, 170]] {
                let mut card = selected.clone();
                for &sms in order { select(&mut card, sms); }
                let last = *order.last().unwrap();
                let mut fresh = selected.clone();
                select(&mut fresh, last);
                assert_eq!(card, fresh, "{record} {order:?}");
                for base in &readers {
                    let program = card["programs"].as_array().unwrap().iter().find(|p| p["name"] == *base).unwrap();
                    let export = export_name(base, record);
                    assert_eq!(program[EXPORT_NAME], export.as_str());
                    assert_eq!(program["geometry"]["kv_cache"], record.program_tag());
                    assert_eq!(program["scratch_bytes_at_capacity"]["scratch"], own[&(export.clone(), last)], "{export} {order:?}");
                }
                // A card's copy never takes a second record.
                assert_eq!(refused(&card, "glm5_flash", record), MlaRecordError::AlreadySelected);
            }
        }
    }

    #[test]
    fn duplicates_unknown_tags_and_broken_manifests_are_refused() {
        for duplicate in ["glmf_mla_producer_kvi8_m64", "glmf_mla_producer_m64", "glmf_kda_m64"] {
            let mut programs = mixed();
            programs.push(json!({"name": duplicate}));
            assert_eq!(refused(&manifest(programs), "glm5_flash", MlaKvLayout::I8), MlaRecordError::Duplicate(duplicate.into()));
        }
        for unknown in ["glmf_mla_producer_kvi2_m64", "glmf2_sparse_mla_decode_kvi8_i8_m64", "glmf_paged_staging_gather_kv_kvi2",
            "glmf_sparse_mla_decode_kvi8_m64_bf16", "glmf_stage_rank_norm_kvi8", "glmf_sparse_mla_partial_h0_s4_kv_m64"] {
            let mut programs = mixed();
            programs.push(json!({"name": unknown}));
            assert_eq!(refused(&manifest(programs), "glm5_flash", MlaKvLayout::I8), MlaRecordError::UnknownTag(unknown.into()));
        }
        for broken in [json!({}), json!({"programs": 1}), json!({"programs": [{"name": 1}]})] {
            assert_eq!(refused(&broken, "glm5_flash", MlaKvLayout::I8), MlaRecordError::Manifest);
        }
    }

    /// A tag belongs before the capacity. After it, or beside `_bf16`, it's a form this code does not
    /// know. Every case runs before the test fails.
    #[test]
    fn a_record_tag_in_the_wrong_place_is_refused() {
        let wrong = [
            // An unknown tag, a known one, and a known one after `_bf16`: for a producer, a partial and `rank_norm`.
            "glmf_mla_producer_m64_kvi2", "glmf_mla_producer_m64_kvi8", "glmf_mla_producer_m64_bf16_kvi8",
            "glmf_sparse_mla_partial_h0_s4_m64_kvi2", "glmf_sparse_mla_partial_h0_s4_m64_kvi8",
            "glmf_sparse_mla_partial_h0_s4_m64_bf16_kvi8",
            "glmf_stage_rank_norm_m128_kvi2", "glmf_stage_rank_norm_m128_kvi8", "glmf_stage_rank_norm_m128_bf16_kvi8",
            // Readers, with `_bf16` after the tag, before it, or before the tag and the capacity.
            "glmf2_sparse_mla_decode_m64_kvi4", "glmf_sparse_mla_decode_m64_kvi2_bf16", "glmf_sparse_mla_decode_m64_bf16_kvi8",
            "glmf_sparse_mla_decode_bf16_kvi8_m64",
            // A second capacity, and the gather, which has none.
            "glmf_mla_producer_m64_kvi8_m64", "glmf_paged_staging_gather_kv_m64_kvi8"];
        // These programs aren't listed, so their names are left alone.
        let unrelated = ["glmf_kda_m64_kvi8", "glm_mla_producer_m64_kvi8", "glmf_mla_producers_m64_kvi8"];
        let exports = names(&manifest(mixed()));
        let select = |record: MlaKvLayout, name: &'static str|
            select_mla_record("glm5_flash", record, exports.iter().map(String::as_str).chain([name]));
        let mut failures = Vec::new();
        for record in NOPE_RECORDS {
            for name in wrong {
                let result = select(record, name);
                if result != Err(MlaRecordError::UnknownTag(name.into())) {
                    failures.push(format!("{record} {name}: {:?}", result.map(|_| "accepted")));
                }
            }
            for name in unrelated {
                let left_alone = |plan: &MlaRecordSelection| !plan.remove.contains(name) && !plan.rename.contains_key(name);
                let result = select(record, name);
                if !matches!(&result, Ok(Some(plan)) if left_alone(plan)) {
                    failures.push(format!("{record} {name}: {:?}", result.map(|_| "accepted, but changed")));
                }
            }
        }
        // FP8 still returns before it checks any name.
        for name in wrong.into_iter().chain(unrelated) {
            assert_eq!(select(MlaKvLayout::Fp8, name), Ok(None), "{name}");
        }
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
    }

    #[test]
    fn every_other_family_and_rope_record_is_refused() {
        let all = manifest(mixed());
        for family in ["deepseek_v4", "deepseek_v41", "mimo_v2", "kimi_k3", "qwen4", "hy4", "glmf", ""] {
            for record in NOPE_RECORDS {
                assert_eq!(refused(&all, family, record), MlaRecordError::Family { family: family.into(), record });
            }
        }
        for record in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4RopeI8] {
            assert_eq!(refused(&all, "glm5_flash", record), MlaRecordError::Record(record));
        }
    }

    #[test]
    fn wrong_or_missing_metadata_is_refused_for_every_program() {
        for record in NOPE_RECORDS {
            for base in BASES {
                let export = export_name(base, record);
                let fields: &[&str] = if base.contains("gather_kv") { &["row_bytes", "page_rows", "page_bytes"] }
                    else { &["kv_cache", "record_bytes"] };
                for field in fields {
                    // Missing, then another record's value.
                    let other = NOPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]).find(|r| *r != record).unwrap();
                    let wrong = if *field == "page_rows" { json!(32) } else if *field == "kv_cache" { json!(other.program_tag()) }
                        else if *field == "page_bytes" { json!(other.nope_record_bytes() * 64) } else { json!(other.nope_record_bytes()) };
                    for value in [Value::Null, wrong] {
                        let mut programs = mixed();
                        let program = programs.iter_mut().find(|p| p["name"] == export.as_str()).unwrap();
                        program["geometry"][*field] = value;
                        assert!(matches!(refused(&manifest(programs), "glm5_flash", record),
                            MlaRecordError::Metadata { name, field: f, .. } if name == export && f == *field));
                    }
                }
            }
            // A wrong card plan is refused even when the main geometry is right.
            let mut programs = mixed();
            let export = export_name("glmf_sparse_mla_decode_m64", record);
            let program = programs.iter_mut().find(|p| p["name"] == export.as_str()).unwrap();
            program["card_plans"][1]["geometry"]["record_bytes"] = json!(1);
            assert!(matches!(refused(&manifest(programs), "glm5_flash", record), MlaRecordError::Metadata { .. }));
        }
    }

    /// The production list against the published exports, in both directions: what [`listed`] takes
    /// for a record must be exactly what has that record's page shape in the manifest. The
    /// expected names come from the manifest, never from the list. A record with no
    /// export yet has neither; a partly exported one is an error.
    #[test]
    fn the_list_is_exactly_the_published_programs_with_record_pages() {
        let path = crate::paths::placement_inputs_manifest().expect("published placement inputs path");
        let text = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let published: Value = serde_json::from_slice(&text).unwrap();
        let programs = published["programs"].as_array().unwrap();
        let logical = |name: &str| match sparse_mla_precision_stem(name) {
            Some((stem, AttentionPrecision::Bf16)) => stem.into_owned(),
            _ => name.to_owned(),
        };
        let names: BTreeSet<String> = programs.iter().map(|p| logical(p["name"].as_str().unwrap())).collect();
        for name in &names {
            assert!(!matches!(listed(name), Listed::UnknownTag), "{name}: unknown record tag");
        }
        let pages_of = |record: MlaKvLayout| -> BTreeSet<String> {
            let shape = format!("[pages,{}]", record.nope_record_bytes() as u64 * PAGE_ROWS);
            programs.iter()
                .filter(|p| p["name"].as_str().unwrap().starts_with("glmf"))
                .filter(|p| p["pointers"].as_array().unwrap().iter().any(|pointer| pointer["shape"] == shape.as_str()))
                .map(|p| logical(p["name"].as_str().unwrap())).collect()
        };
        let fp8 = pages_of(MlaKvLayout::Fp8);
        assert_eq!(fp8, BASES.iter().map(|base| base.to_string()).collect(), "this test's copy of the published bases");
        for record in NOPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]) {
            let pages = pages_of(record);
            let taken: BTreeSet<String> = names.iter()
                .filter(|name| matches!(listed(name), Listed::Program { record: own, .. } if own == record)).cloned().collect();
            let missing: Vec<_> = pages.difference(&taken).collect();
            assert!(missing.is_empty(), "{record} record pages but not listed: {missing:?}");
            let extra: Vec<_> = taken.difference(&pages).collect();
            assert!(extra.is_empty(), "{record} listed without its record pages: {extra:?}");
            if !pages.is_empty() {
                assert_eq!(pages, fp8.iter().map(|base| export_name(base, record)).collect(), "{record}");
            }
        }
        // Only after every comparison with the manifest: the names it does not publish yet. Each
        // published base's export for each record is listed as that record's own.
        for record in NOPE_RECORDS {
            let exports: BTreeSet<String> = fp8.iter().map(|base| export_name(base, record)).collect();
            assert_eq!(exports.len(), fp8.len());
            for base in &fp8 {
                let name = export_name(base, record);
                assert!(matches!(listed(&name), Listed::Program { base: b, record: own } if b == *base && own == record),
                    "{name} is not listed as {record}");
            }
        }
    }

    /// [`check_mla_record_geometry`] relies on this for the untagged gather, and only for GLM Flash.
    /// GLM 5.3, ML4 and Flash BMS launches (#419) select their `_kvi4m` / `_kvi4m_i8` exports like
    /// any record, and their gate names what a manifest without them lacks.
    #[test]
    fn bms_records_select_their_own_exports() {
        // Today's manifest: no BMS export, so every non-wide (m64/m4096/gather) listed program is
        // missing for i4m; wide m128 bases are never required for BMS (DECODE_ROWS <= 64).
        let today = manifest(mixed());
        let names: Vec<&str> = today["programs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap()).collect();
        let bms_bases: Vec<&str> = BASES.iter().copied().filter(|b| !bms_omits_base(b)).collect();
        let exports = record_exports(SELECTING_FAMILY, MlaKvLayout::I4m, names.iter().copied()).unwrap();
        assert_eq!(exports.len(), bms_bases.len());
        assert!(exports.contains("glmf_mla_producer_kvi4m_m64") && exports.contains("glmf_paged_staging_gather_kv_kvi4m"));
        assert!(!exports.iter().any(|name| name.contains("_m128")));
        assert!(exports.iter().all(|name| !names.contains(&name.as_str())));
        assert!(matches!(select_mla_record(SELECTING_FAMILY, MlaKvLayout::I4m, names.iter().copied()),
            Err(MlaRecordError::Missing { .. })));
        assert_eq!(select_mla_record(SELECTING_FAMILY, MlaKvLayout::I4mRopeI8, names.iter().copied()),
            Err(MlaRecordError::Record(MlaKvLayout::I4mRopeI8)));
        // With the non-wide BMS programs exported, i4m selects them and removes every other
        // record's exports AND every FP8/K2 wide m128 and graphless `_live` export (#419).
        let mut programs = mixed();
        let live_fp8_k2 = [
            "glmf_mla_producer_m64_live",
            "glmf_mla_producer_kvi4_m64_live",
            "glmf_sparse_mla_decode_m64_live",
            "glmf_sparse_mla_decode_m64_bf16_live",
            "glmf_mla_producer_m128_live",
        ];
        programs.extend(live_fp8_k2.iter().map(|&name| json!({"name": name})));
        programs.extend(bms_bases.iter().map(|base| {
            let bytes = MlaKvLayout::I4m.nope_record_bytes() as u64;
            let page = MlaKvLayout::I4m.page_bytes(0, 64) as u64;
            let geometry = if base.contains("gather_kv") { json!({"row_bytes": bytes, "page_rows": 64, "page_bytes": page}) }
                else { json!({"kv_cache": "i4m", "record_bytes": bytes, "page_stride_bytes": page}) };
            json!({"name": export_name(base, MlaKvLayout::I4m), "geometry": geometry})
        }));
        let live_names: Vec<&str> = programs.iter().map(|p| p["name"].as_str().unwrap()).collect();
        let live_exports = record_exports(SELECTING_FAMILY, MlaKvLayout::I4m, live_names).unwrap();
        assert_eq!(live_exports.len(), bms_bases.len());
        assert!(!live_exports.iter().any(|name| name.ends_with("_live") || name.contains("_m128")));
        let mut exported = manifest(programs);
        let selection = select_mla_record_manifest(&mut exported, SELECTING_FAMILY, MlaKvLayout::I4m).unwrap().unwrap();
        assert_eq!(selection.rename().len(), bms_bases.len());
        assert!(selection.rename().keys().all(|name| name.contains("_kvi4m") && !name.contains("_m128") && !name.ends_with("_live")));
        assert!(selection.remove().contains("glmf_mla_producer_kvi4_m64"));
        assert!(selection.remove().contains("glmf_mla_producer_m128"));
        assert!(selection.remove().contains("glmf_mla_producer_kvi4_m128"));
        for removed_live in live_fp8_k2 {
            assert!(selection.remove().contains(removed_live), "BMS launch must remove {removed_live}");
        }
        // A page stride that is the K1 i4 one is not an i4m export.
        let gather = export_name("glmf_paged_staging_gather_kv", MlaKvLayout::I4m);
        assert!(check_mla_record_geometry(&gather, MlaKvLayout::I4m,
            &json!({"row_bytes": 288, "page_rows": 64, "page_bytes": 288 * 64})).is_err());
        // ML4's NoPE layers of an i4m:i8 launch store i4m; GLM's RoPE layers i4m:i8.
        assert_eq!(export_name("ml4_sparse_mla_nope_decode_m64", MlaKvLayout::I4mRopeI8), "ml4_sparse_mla_nope_decode_kvi4m_m64");
        assert_eq!(export_name("glm_sparse_mla_decode_m64", MlaKvLayout::I4mRopeI8), "glm_sparse_mla_decode_kvi4m_i8_m64");
        assert!(matches!(listed_in(Lane::Ml4, "ml4_sparse_mla_nope_decode_kvi4m_m64"),
            Listed::Program { record: MlaKvLayout::I4m, .. }));
        assert!(check_mla_record_geometry("ml4_sparse_mla_decode_kvi4m_i8_m64", MlaKvLayout::I4mRopeI8,
            &json!({"kv_cache": "i4m_i8", "record_bytes": 352, "page_stride_bytes": 23_616})).is_ok());
        assert_eq!(record_exports("kimi_k3", MlaKvLayout::I4m, []), Err(MlaRecordError::Family {
            family: "kimi_k3".into(), record: MlaKvLayout::I4m }));
    }

    #[test]
    fn bms_page_strides_differ_from_every_record_page() {
        let pages = |rope| -> Vec<usize> { ROPE_RECORDS.into_iter().chain(BMS_RECORDS).chain([MlaKvLayout::Fp8])
            .filter(|&record| rope || stored_record(record, false) == record)
            .map(|record| record.page_bytes(if rope { 64 } else { 0 }, 64)).collect() };
        for rope in [true, false] {
            let pages = pages(rope);
            assert_eq!(pages.iter().collect::<BTreeSet<_>>().len(), pages.len(), "{pages:?}");
        }
    }

    #[test]
    fn nope_record_sizes_are_all_different() {
        let sizes: BTreeSet<_> = NOPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]).map(|r| r.nope_record_bytes()).collect();
        assert_eq!(sizes, BTreeSet::from([288, 528, 544, 1024]));
    }

    /// The same for GLM 5.3's and ML4's untagged gathers, which copy both kinds of record.
    #[test]
    fn rope_and_nope_record_sizes_are_all_different() {
        let sizes: Vec<_> = ROPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]).map(|r| r.record_bytes())
            .chain(NOPE_RECORDS.into_iter().chain([MlaKvLayout::Fp8]).map(|r| r.nope_record_bytes())).collect();
        assert_eq!(sizes.len(), 10);
        assert_eq!(sizes.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([288, 352, 416, 528, 544, 608, 656, 672, 1024, 1152]));
    }

    /// GLM 5.3 and ML4 against the published exports: what a lane lists is exactly what has that
    /// record's page shape, apart from ML4's drafter. The expected names come from the manifest.
    /// Then each record's selection: its own exports under their normal names (a NoPE program of
    /// an `i8:i8` or `i4:i8` launch is the `i8` or `i4` one), and nothing else changed or kept.
    #[test]
    fn glm_and_ml4_select_exactly_their_published_record_programs() {
        let path = crate::paths::placement_inputs_manifest().expect("published placement inputs path");
        let text = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let published: Value = serde_json::from_slice(&text).unwrap();
        let programs = published["programs"].as_array().unwrap();
        let name = |p: &Value| p["name"].as_str().unwrap().to_owned();
        let alternate = |name: &str| matches!(sparse_mla_precision_stem(name), Some((_, AttentionPrecision::Bf16)));
        // Keyed by page bytes: a BMS page ends in its block headers, so its stride is no whole
        // number of records.
        let sizes: BTreeMap<u64, MlaKvLayout> = ROPE_RECORDS.into_iter().chain(BMS_RECORDS).chain([MlaKvLayout::Fp8])
            .flat_map(|r| [(r.page_bytes(64, PAGE_ROWS as usize) as u64, r)].into_iter()
                .chain((stored_record(r, false) == r).then(|| (r.page_bytes(0, PAGE_ROWS as usize) as u64, r)))).collect();
        for (lane, family, namespaces) in [
            (Lane::Glm, "glm5", &["glm", "glm2", "glm_stage", "glm2_stage"][..]),
            (Lane::Ml4, "mistral_large4", &["ml4", "ml42"])] {
            let mut pages = BTreeMap::new();
            for program in programs {
                let name = name(program);
                assert!(!matches!(listed_in(lane, &name), Listed::UnknownTag), "{name}");
                let owned = crate::coordinator_programs::program_namespace(&name).is_some_and(|n| namespaces.contains(&n));
                // A BMS seal (`{glm,ml4}_mla_bms_*`) belongs to no listed base: every launch keeps it.
                if !owned || name.starts_with("ml4_draft") || alternate(&name) || name.contains("_mla_bms_") { continue; }
                let record = program["pointers"].as_array().unwrap().iter().find_map(|pointer| {
                    let bytes = pointer["shape"].as_str()?.strip_prefix("[pages,")?.strip_suffix(']')?.parse::<u64>().ok()?;
                    sizes.get(&bytes).copied()
                });
                if let Some(record) = record { pages.insert(name, record); }
            }
            let taken: BTreeMap<String, MlaKvLayout> = programs.iter().map(name).filter(|n| !alternate(n))
                .filter_map(|n| match listed_in(lane, &n) { Listed::Program { record, .. } => Some((n, record)), _ => None }).collect();
            assert!(!pages.is_empty());
            assert_eq!(taken, pages, "{family}");
            let bases: BTreeSet<&String> = pages.iter().filter(|(_, r)| **r == MlaKvLayout::Fp8).map(|(n, _)| n).collect();
            // Exercise the full published manifest once per family, then reuse a
            // lane-scoped slice (all lane programs + alternates + ml4_draft + unrelated
            // sentinels) for the remaining records so we do not deep-clone thousands of
            // unrelated JSON descriptors ten times.
            let mut unrelated_kept = 0usize;
            let compact_programs: Vec<Value> = programs.iter().filter(|p| {
                let n = p["name"].as_str().unwrap();
                if pages.contains_key(n) || n.starts_with("ml4_draft")
                    || crate::coordinator_programs::program_namespace(n).is_some_and(|ns| namespaces.contains(&ns))
                {
                    true
                } else if unrelated_kept < 2 {
                    unrelated_kept += 1;
                    true
                } else {
                    false
                }
            }).cloned().collect();
            let compact_manifest = json!({"programs": compact_programs});
            for (idx, record) in ROPE_RECORDS.into_iter().enumerate() {
                let base_manifest = if idx == 0 { &published } else { &compact_manifest };
                let base_programs = base_manifest["programs"].as_array().unwrap();
                let mut selected = base_manifest.clone();
                let selection = select_mla_record_manifest(&mut selected, family, record).unwrap().unwrap();
                assert_eq!(selection.rename().values().collect::<BTreeSet<_>>(), bases, "{family} {record}");
                for (export, normal) in selection.rename() {
                    let rope = has_rope(normal);
                    assert_eq!(pages[export], if rope { record } else { stored_record(record, false) }, "{export}");
                    assert_eq!(*export, export_name(normal, record));
                }
                let (kept, before): (BTreeSet<String>, BTreeSet<String>) =
                    (names(&selected).into_iter().collect(), base_programs.iter().map(name).collect());
                let others: BTreeSet<_> = before.iter().filter(|n| !pages.contains_key(*n) && !alternate(n)).cloned().collect();
                assert_eq!(kept, others.into_iter().chain(bases.iter().map(|n| n.to_string())).collect(), "{family} {record}");
                assert_eq!(kept.iter().filter(|n| n.starts_with("ml4_draft")).collect::<Vec<_>>(),
                    before.iter().filter(|n| n.starts_with("ml4_draft")).collect::<Vec<_>>(), "{family} {record}");
                // Without any one of them, the launch is refused by that export's name.
                // The full manifest was checked above. Exercise the missing-export
                // contract over the relevant name inventory, not repeated clones
                // of thousands of JSON descriptors belonging to unrelated families.
                for export in selection.rename().keys() {
                    let missing = pages.keys().filter(|name| *name != export).map(String::as_str);
                    assert_eq!(select_mla_record(family, record, missing),
                        Err(MlaRecordError::Missing { record, export: export.clone() }));
                }
            }
        }
    }

    /// Names, sizes and tags written by hand. Each lane leaves the other lanes' programs alone.
    #[test]
    fn glm_and_ml4_records_need_their_own_names_and_metadata() {
        use MlaKvLayout::{Bf16, I4, I4RopeI8, I8, I8RopeI8};
        for (base, record, export, tag, bytes) in [
            ("glm_producer_bf16_m64", Bf16, "glm_producer_bf16_kvbf16_m64", "bf16", 1152),
            ("glm2_stage_rank_pack_m4096", I8RopeI8, "glm2_stage_rank_pack_kvi8_i8_m4096", "i8_i8", 608),
            ("glm_sparse_mla_partial_h32_s11_m64", I4RopeI8, "glm_sparse_mla_partial_h32_s11_kvi4_i8_m64", "i4_i8", 352),
            ("ml42_sparse_mla_prefill_m4096", I4, "ml42_sparse_mla_prefill_kvi4_m4096", "i4", 416),
            ("ml4_sparse_mla_nope_decode_m64", I8RopeI8, "ml4_sparse_mla_nope_decode_kvi8_m64", "i8", 544),
            ("ml4_rank_pack_nope_m64", I4RopeI8, "ml4_rank_pack_nope_kvi4_m64", "i4", 288),
        ] {
            assert_eq!(export_name(base, record), export);
            let geometry = json!({"kv_cache": tag, "record_bytes": bytes});
            check_mla_record_geometry(export, record, &geometry).unwrap();
            for (field, wrong) in [("kv_cache", json!("fp8")), ("record_bytes", json!(656)), ("kv_cache", Value::Null)] {
                let mut geometry = geometry.clone();
                geometry[field] = wrong;
                assert!(matches!(check_mla_record_geometry(export, record, &geometry),
                    Err(MlaRecordError::Metadata { field: f, .. }) if f == field), "{export} {field}");
            }
        }
        for (export, record, bytes) in [("glm_paged_staging_gather_kv_kvi8", I8, 672u64),
            ("ml4_paged_staging_gather_kv_nope_kvi8", I8RopeI8, 544)] {
            let geometry = |bytes: u64| json!({"row_bytes": bytes, "page_rows": 64, "page_bytes": bytes * 64});
            check_mla_record_geometry(export, record, &geometry(bytes)).unwrap();
            assert!(check_mla_record_geometry(export, record, &geometry(656)).is_err());
        }
        // Wrong forms, including a RoPE tag on a NoPE program.
        for (lane, name) in [(Lane::Glm, "glm_producer_kvi2_m64"), (Lane::Glm, "glm_stage_rank_pack_m64_kvi8"),
            (Lane::Ml4, "ml4_rank_pack_nope_kvi8_i8_m64"), (Lane::Ml4, "ml4_sparse_mla_decode_m64_kvi8")] {
            assert!(matches!(listed_in(lane, name), Listed::UnknownTag), "{name}");
        }
        for (lane, name) in [(Lane::Glm, "glmf_mla_producer_kvi8_m64"), (Lane::Glm, "ml4_rank_pack_kvi8_m64"),
            (Lane::Ml4, "ml4_draft_producer_kvi8_m64"), (Lane::Ml4, "ml4_draft2_attention_kvbf16_m64"),
            (Lane::Ml4, "glm_producer_kvi8_m64"), (Lane::Flash, "glm_producer_kvi8_m64")] {
            assert!(matches!(listed_in(lane, name), Listed::No), "{name}");
        }
        for (family, export) in [("glm5", "glm_sparse_mla_decode_kvi8_m64"), ("mistral_large4", "ml4_sparse_mla_decode_kvi8_m64")] {
            assert_eq!(refused(&manifest(Vec::new()), family, I8), MlaRecordError::Missing { record: I8, export: export.into() });
        }
    }

    #[test]
    fn live_decode_programs_select_and_validate_every_glmf_mla_record() {
        use MlaKvLayout::{Bf16, Fp8, I4, I8};
        let live_bases = [
            "glmf_mla_producer_m64_live",
            "glmf_mla_producer_m128_live",
            "glmf2_mla_producer_m64_live",
            "glmf_sparse_mla_decode_m64_live",
            "glmf_sparse_mla_decode_m128_live",
            "glmf2_sparse_mla_decode_m64_live",
            "glmf_stage_rank_norm_m64_live",
            "glmf_stage_rank_norm_m128_live",
        ];
        let mut names: Vec<String> = Vec::new();
        for base in live_bases {
            for record in [Fp8, Bf16, I8, I4] {
                let export = export_name(base, record);
                assert!(export.ends_with("_live"), "{base} {record} -> {export}");
                assert!(matches!(listed(&export), Listed::Program { base: b, record: own } if b == base && own == record),
                    "{export} -> expected {base} {record}");
                names.push(export);
            }
            if sparse_mla_precision_stem(base).is_some() {
                names.push(crate::attention::sparse_mla_bf16_export(base));
            }
        }
        names.push("glmf_kda_m64_live".into());
        names.push("dense_trellis_k6_trellis_glmf_kv_a_mcg_k8_fused_live".into());

        for record in [Bf16, I8, I4] {
            let selection = select_mla_record("glm5_flash", record, names.iter().map(String::as_str))
                .unwrap().unwrap();
            for base in live_bases {
                let export = export_name(base, record);
                assert_eq!(selection.rename().get(&export).map(String::as_str), Some(base), "{record} {export}");
                assert!(selection.remove().contains(base), "FP8 {base} removed for {record}");
                if sparse_mla_precision_stem(base).is_some() {
                    let alt = crate::attention::sparse_mla_bf16_export(base);
                    assert!(selection.remove().contains(&alt), "BF16 alternate {alt} removed for {record}");
                }
            }
            assert!(!selection.remove().contains("glmf_kda_m64_live"));
            assert!(!selection.remove().contains("dense_trellis_k6_trellis_glmf_kv_a_mcg_k8_fused_live"));
            // Missing any single `*_kv{tag}_*_live` export fails closed by exact missing export name.
            let missing_export = export_name("glmf_stage_rank_norm_m64_live", record);
            let reduced: Vec<&str> = names.iter().map(String::as_str).filter(|n| *n != missing_export).collect();
            assert_eq!(select_mla_record("glm5_flash", record, reduced),
                Err(MlaRecordError::Missing { record, export: missing_export }));
        }
        // Unknown or malformed KV tags on `*_live` fail closed as UnknownTag.
        for bad in [
            "glmf_mla_producer_kvi2_m64_live",
            "glmf_sparse_mla_decode_kvi8_i8_m64_live",
            "glmf_sparse_mla_decode_kvi8_m64_bf16_live",
            "glmf_stage_rank_norm_m64_live_kvi8",
        ] {
            assert!(matches!(listed(bad), Listed::UnknownTag), "{bad}");
            assert_eq!(select_mla_record("glm5_flash", I8, names.iter().map(String::as_str).chain([bad])),
                Err(MlaRecordError::UnknownTag(bad.into())));
        }
    }
}
