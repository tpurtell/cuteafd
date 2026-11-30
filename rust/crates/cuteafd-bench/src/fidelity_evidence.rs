//! Evidence from one candidate/baseline run pair: one tier and one scoring shape. It adds
//! the generated-row NLL limit and block C's numbers to the unchanged paired comparison
//! and official verdicts. It is one input to a decision, never the decision.
use crate::fidelity::{compare_paired, comparison_settings, pairs, verdict, BlockC, Comparison, Pairing,
    PassConditions, Run, ScoringPolicy, Verdict, BLOCK_C_NLL_LIMIT, BLOCK_C_TRIPWIRE};
use crate::fidelity_dataset::{standard_ids, standard_windows, MINIMAX_M3_CONFIG, MINIMAX_M3_REVISION, REPOSITORY,
    STANDARD_SPLIT_SHA256, STANDARD_TIER};
use crate::reference::{Fidelity, Position, Reference};
use anyhow::{bail, ensure, Context, Result};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const MARGIN: f64 = 0.005;
pub const BOOTSTRAP: usize = 5000;
pub const SEED: u64 = 20260829;
/// Nats/token above the baseline, on the generated rows of each required panel.
pub const NLL_LIMIT: f64 = 0.005;

/// Every family name a server saves for a target run. Drafters aren't targets, and Ernie isn't served yet.
/// A test compares this list with the planner's registry, but can't find a new server that reuses a name.
/// Every family here except `minimax_m3` uses the calibrated policy. If that changes, review this rule.
const FAMILIES: [&str; 16] = ["deepseek_v4", "deepseek_v41", "glm5", "glm5_flash", "hy4", "hy4_flash", "inkling2",
    "inkling2_mini", "kimi_k3", "mimo_v2", "minimax_m3", "mistral_large4", "muse_spark", "qwen3_5", "qwen4", "step5"];
const RUN_SCHEMA: &str = "cuteafd.fidelity.run/2";
/// Top-level keys that a wrapped report can have, but a plain run can't.
const WRAPPED_ONLY: [&str; 7] = ["decode", "prefill", "per_window", "prefill_per_window", "paired", "derivation",
    "derived_from_full"];
const FIX: &str = "Make a new export, or a new run on a current server that reports its family. A rescore needs separate \
approval and verified evidence of the server that made the run, including its family. Editing the file isn't a fix";

const SCOPE: &str = "This report covers one run pair: one tier and one scoring shape. A full result needs \
a report for every required panel, and a missing report is not a pass. It is not proof that the record qualifies: \
qualification also needs separate producer proof and every other check. Without producer proof, the record is \
unproven. The outcome covers only what this report compared.";
const SOURCE_RULE: &str = "Both arms' saved fields match the sealed dataset: exact identity, kl_kind, reference and \
set hashes, reference selection, floors, tripwire limits, and every row for this tier and shape with its block, \
bucket, role, reference argmax and ref_nll. run_with saves these fields for official dataset runs, where \
score_compact sets nll from the normalized full row. Saved fields cannot show which program wrote the file.";
const NLL_RULE: &str = "Role gen rows only, saved nll, never changed or clamped. The mean is Shewchuk's exact sum, rounded once, divided by \
the row count. The difference is the exact sum of all candidate nll minus all baseline nll, rounded once, \
divided by the row count. The means are rounded separately, so subtracting them can differ from it in the last \
digits. It is within the limit when that f64 is <= the f64 limit, with no tolerance.";
const NOT_CHECKED: &[&str] = &[
    "producer provenance: each quality run needs its exact CLI and engine build, command, dataset revision and \
hashes, recorded when it ran. An old run without them needs a CPU rescore from its verified dumps, \
agreed separately; otherwise the record is unproven",
    "derived Standard (required, separate): each derived run's parent full run by hash, with identical nll values. \
saved_derivation holds only what the file says",
    "the frozen manifest hash, when manifest_pinned_in_code is false",
    "whether this dataset is the required one for the checkpoint",
    "whether a known family is the right one for its dataset (only MiniMax is tied to its exact pinned dataset), and \
servers that reuse a known family name",
    "whether a saved verdict was correct: a matching policy doesn't prove that, so the verdict is recalculated",
    "whether a plain Full run was copied out of a wrapped report, except that Standard-v2 and MiniMax must be wrapped",
    "why a run has no family (#114): the server couldn't read its settings, or it was an older server that didn't \
save one. Current writers can still save these runs. This report refuses them, but can't give back their GPU time. A \
rescore needs separate approval and verified evidence of the server that made the run, including its family; without \
that, the result is unproven",
    "whether the baseline is a valid, frozen BF16 baseline",
    "pinned settings across formats: the pairing rules let only the settings in fidelity.rs PRECISION_SETTINGS \
differ. Its KV record settings are kv-format, mla-kv-cache and gqa-kv-cache. It doesn't list swa-kv-cache or \
draft-kv-cache, so a pair that differs in either is refused (#108)",
    "record size and kv-format",
    "lossless decoding",
    "prefix restore",
    "speed",
    "long context",
    "the quick check",
    "other panels, and whether this pair's panel is a required one",
    "TJ's decision",
];

/// A run and the SHA-256 of the exact bytes it was parsed from.
pub struct LoadedRun {
    pub path: String,
    pub sha256: String,
    /// `derive-standard`'s `derivation` from a wrapped report, as saved.
    pub derivation: Option<Value>,
    pub run: Run,
}

/// Finds a repeated key anywhere in one JSON value. Keys are compared as exact text after their escapes are
/// decoded, without Unicode normalization. It keeps no values: the existing parser reads all of them.
#[derive(Clone, Copy)]
struct UniqueKeys;
impl<'de> DeserializeSeed<'de> for UniqueKeys {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, json: D) -> std::result::Result<(), D::Error> {
        json.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for UniqueKeys {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("JSON") }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<(), E> { Ok(()) }
    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<(), E> { Ok(()) }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<(), E> { Ok(()) }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<(), E> { Ok(()) }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<(), E> { Ok(()) }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<(), E> { Ok(()) }
    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> std::result::Result<(), A::Error> {
        while items.next_element_seed(self)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> std::result::Result<(), A::Error> {
        let mut seen = HashSet::new();
        while let Some(key) = entries.next_key::<String>()? {
            if seen.contains(&key) {
                let short: String = key.chars().take(40).collect();
                return Err(serde::de::Error::custom(format!("repeated JSON key {short:?}")));
            }
            seen.insert(key);
            entries.next_value_seed(self)?;
        }
        Ok(())
    }
}

/// Bad JSON, too much nesting and trailing data are errors too, so none of them can skip the check.
fn unique_keys(bytes: &[u8]) -> serde_json::Result<()> {
    let mut json = serde_json::Deserializer::from_slice(bytes);
    UniqueKeys.deserialize(&mut json)?;
    json.end()
}

/// A short value for an error. It never prints an object, an array or long text.
fn shown(value: Option<&Value>) -> String {
    match value {
        None => "missing".into(),
        Some(Value::Null) => "null".into(),
        Some(Value::Bool(_)) => "a boolean".into(),
        Some(Value::Number(_)) => "a number".into(),
        Some(Value::String(text)) => format!("{:?}", text.chars().take(40).collect::<String>()),
        Some(Value::Array(_)) => "an array".into(),
        Some(Value::Object(fields)) if fields.is_empty() => "an empty object".into(),
        Some(Value::Object(_)) => "an object".into(),
    }
}

/// Check the saved JSON itself, before any of it becomes a `Run`. A plain run has the run schema at the top. A
/// wrapped report has no top-level schema, and holds the run and its own verdict under their names for one shape.
/// Nothing here uses the other shape, or `from_verdict_value`'s defaults for old reports.
fn check_saved_file(file: &Value, score_path: &str) -> Result<()> {
    let top = file.as_object().context("missing selected scoring path")?;
    let plain = top.get("schema").is_some_and(|schema| schema == RUN_SCHEMA);
    ensure!(plain || !top.contains_key("schema"),
        "top-level schema is {}: this is neither a plain run nor a wrapped report. {FIX}", shown(top.get("schema")));
    let (verdict_key, other_key) = if score_path == "prefill" { ("prefill_verdict", "verdict") }
        else { ("verdict", "prefill_verdict") };
    if plain {
        let mixed: Vec<&str> = WRAPPED_ONLY.into_iter().filter(|key| top.contains_key(*key)).collect();
        ensure!(mixed.is_empty(), "a plain run also has {}, which only a wrapped report can have. {FIX}", mixed.join(", "));
        ensure!(!top.contains_key(other_key), "a plain {score_path} run also has {other_key}, for the other shape. {FIX}");
    }
    let run = if plain { file } else { &file[score_path] };
    ensure!(run.is_object(), "missing selected scoring path");

    let name = run["family"].as_str();
    ensure!(name.is_some_and(|name| FAMILIES.contains(&name)),
        "run.family is {}, which isn't a known family name. {FIX}", shown(run.get("family")));
    ensure!(run["settings"]["family"].as_str() == name, "settings.family is {} (settings is {}), but run.family is {}. {FIX}",
        shown(run["settings"].get("family")), shown(run.get("settings")), shown(run.get("family")));

    let policy = ScoringPolicy::for_family(name);
    let saved = top.get(verdict_key);
    if !plain || saved.is_some() {
        let expected = serde_json::to_value(policy)?;
        let found = saved.and_then(|verdict| verdict.get("scoring_policy"));
        ensure!(found == Some(&expected), "{verdict_key} is {} and {verdict_key}.scoring_policy is {}, but run.family \
            needs {}. {FIX}", shown(saved), shown(found), shown(Some(&expected)));
    }
    ensure!(!plain || !(run["tier"] == STANDARD_TIER || policy.aggregate_only()),
        "tier is {} and run.family is {}: {STANDARD_TIER} and MiniMax runs must be in a wrapped report with their verdict. {FIX}",
        shown(run.get("tier")), shown(run.get("family")));
    Ok(())
}

/// Read `path` once, then hash, check and parse those same bytes.
pub fn load(path: &Path, score_path: &str) -> Result<LoadedRun> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let value: Value = serde_json::from_slice(&bytes).with_context(|| format!("invalid JSON in {}", path.display()))?;
    unique_keys(&bytes).with_context(|| format!("repeated key or unreadable JSON in {}. {FIX}", path.display()))?;
    check_saved_file(&value, score_path).with_context(|| path.display().to_string())?;
    let derivation = value.get("derivation").cloned();
    let run = crate::fidelity_cli::selected_run(value, score_path).with_context(|| path.display().to_string())?;
    ensure!(run.path_shape == format!("{score_path}-shaped"),
        "{}: --score-path {score_path} selected a {} run", path.display(), run.path_shape);
    Ok(LoadedRun { path: path.display().to_string(), sha256: format!("{:x}", Sha256::digest(&bytes)),
        derivation, run })
}

/// A published dataset from the verified local cache; never the network.
pub struct Sealed {
    pub reference: Reference,
    pub manifest_sha256: String,
    pub identity: Value,
}

/// Load the pinned publication `run` names.
pub fn load_sealed(run: &Run, cache: Option<&Path>) -> Result<Sealed> {
    let dataset = run.dataset.as_ref().context("not an official dataset run: no saved dataset")?;
    let field = |name: &str| dataset[name].as_str().with_context(|| format!("saved dataset has no {name}"));
    let (repository, revision, config) = (field("repository")?, field("revision")?, field("config")?);
    ensure!(repository == REPOSITORY && crate::fidelity_match::PUBLICATIONS.iter()
        .any(|p| p.revision == revision && p.config == config),
        "not an official dataset run: {repository}@{revision}/{config} is not a pinned publication");
    let cache = cache.map(Path::to_owned)
        .or_else(|| std::env::var_os("CUTEAFD_FIDELITY_CACHE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/cuteafd/fidelity"));
    let (reference, manifest_sha256, identity) =
        crate::fidelity_dataset::load_cached(&cache, repository, revision, config)?
            .with_context(|| format!("sealed dataset {repository}@{revision}/{config} is not in {}", cache.display()))?;
    Ok(Sealed { reference, manifest_sha256, identity })
}

#[derive(Debug, Serialize)]
pub struct Source {
    /// Always `official_dataset`: any other source is refused.
    pub source_fields: &'static str,
    pub source_rule: &'static str,
    pub producer_provenance: &'static str,
    pub dataset: Value,
    pub manifest_sha256: String,
    pub manifest_pinned_in_code: bool,
    /// Rows in each arm, the dataset's full coverage for this tier and shape.
    pub rows: usize,
}

/// Whether this checked dataset identity is exactly MiniMax's pinned publication.
fn is_minimax_dataset(identity: &Value) -> bool {
    identity["repository"] == REPOSITORY && crate::fidelity_match::PUBLICATIONS.iter().any(|p|
        p.revision == MINIMAX_M3_REVISION && p.config == MINIMAX_M3_CONFIG && identity["revision"] == p.revision
            && identity["config"] == p.config && identity["root_checkpoint"]["id"] == p.root)
}

/// Compare every saved source field and row of both arms with the sealed dataset.
fn check_source(candidate: &Run, baseline: &Run, sealed: &Sealed) -> Result<Source> {
    let reference = &sealed.reference;
    let set_sha256 = if reference.set_sha256.is_empty() { &sealed.manifest_sha256 } else { &reference.set_sha256 };
    let kl_kind = match sealed.identity["qualification"].as_str() {
        Some("paired qualified") => "qualified-top1024-plus-tail",
        Some("reference") => "reference-top1024-plus-tail",
        other => bail!("dataset qualification {other:?} has no paired calibration"),
    };
    let (repository, revision, config) = (&sealed.identity["repository"], &sealed.identity["revision"],
        &sealed.identity["config"]);
    let root = &sealed.identity["root_checkpoint"]["id"];
    let mut rows = 0;
    for (arm, run) in [("candidate", candidate), ("baseline", baseline)] {
        let mut dataset = sealed.identity.clone();
        let windows = match run.tier.as_str() {
            "full" => reference.selected_windows(true)?,
            STANDARD_TIER => {
                let (decode, prefill) = (standard_ids(reference, "decode")?, standard_ids(reference, "prefill")?);
                // Only the split layout has both required halves; the decode-only fallback doesn't match.
                dataset["standard_subset"] = json!({"version": STANDARD_TIER, "sha256": STANDARD_SPLIT_SHA256,
                    "mode": format!("{} decode / {} prefill", decode.len(), prefill.len()),
                    "decode": decode, "prefill": prefill});
                standard_windows(reference, run.path_shape.trim_end_matches("-shaped"), true)?
            }
            // Quick never decides, and legacy Standard is not a required panel.
            tier => bail!("paired evidence needs full or {STANDARD_TIER} runs, not {tier}"),
        };
        ensure!(run.dataset.as_ref() == Some(&dataset), "{arm}: saved dataset differs from the sealed dataset");
        ensure!(run.kl_kind == kl_kind, "{arm}: kl_kind {} differs from the dataset's {kl_kind}", run.kl_kind);
        ensure!(run.reference_sha256 == sealed.manifest_sha256 && run.set_sha256 == *set_sha256,
            "{arm}: reference or set hash differs from the sealed dataset");
        ensure!(run.reference_selection.as_ref().is_some_and(|s| *root == s.reference_root
            && *revision == s.revision && *config == s.config),
            "{arm}: reference selection differs from the sealed dataset");
        ensure!(run.floor_top1 == reference.expect.top1_min && run.floor_kl == reference.expect.kl_max
            && run.tripwire_expect == reference.expect.tripwires,
            "{arm}: floors or tripwire limits differ from the sealed dataset");
        // MiniMax's policy skips checks, so it's allowed only with its exact dataset, which needs that policy.
        let minimax_dataset = is_minimax_dataset(&sealed.identity);
        ensure!(ScoringPolicy::for_family(run.family.as_deref()).aggregate_only() == minimax_dataset,
            "{arm}: run.family is {:?}, but the checked dataset {} MiniMax's pinned dataset. {FIX}", run.family,
            if minimax_dataset { "is" } else { "isn't" });
        let saved = pairs(run)?;
        rows = 0;
        for window in &windows {
            for p in &window.positions {
                let key = (window.id.clone(), p.pos);
                let row = saved.get(&key).with_context(|| format!("{arm}: missing sealed dataset row {key:?}"))?;
                ensure!(row.block == window.block && row.bucket == window.bucket && row.role == window.roles[p.pos]
                    && p.top.first().is_some_and(|t| t.id == row.reference_argmax) && row.ref_nll == -p.next_lp,
                    "{arm}: row {key:?} differs from the sealed dataset");
                rows += 1;
            }
        }
        ensure!(saved.len() == rows, "{arm}: {} rows, but the sealed dataset has {rows}", saved.len());
    }
    Ok(Source { source_fields: "official_dataset", source_rule: SOURCE_RULE,
        producer_provenance: "not_checked_by_this_report",
        manifest_pinned_in_code: crate::fidelity_dataset::pinned_manifest_sha256(
            repository.as_str().unwrap_or(""), revision.as_str().unwrap_or(""), config.as_str().unwrap_or("")).is_some(),
        dataset: candidate.dataset.clone().context("no saved dataset")?,
        manifest_sha256: sealed.manifest_sha256.clone(), rows })
}

/// How the paired comparison and both official verdicts came out. `nll_within_limit` is also
/// saved separately. Only `classify` decides this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The comparison and both official verdicts pass. The NLL can still be over its limit.
    ComparisonPassed,
    /// Block C, on `ctx` rows only, is the sole failure, and the NLL is within its limit.
    /// Never a pass: TJ decides.
    BlockCOnlyNotSettled,
    Failed,
    /// A value the result depends on is non-finite or inconsistent.
    Unproven,
}

#[derive(Debug, Serialize)]
pub struct GeneratedNll {
    pub rule: &'static str,
    pub rows: usize,
    pub windows: usize,
    pub candidate_mean: f64,
    pub baseline_mean: f64,
    /// Candidate minus baseline.
    pub difference: f64,
    pub limit: f64,
    /// Arithmetic only, for this report's panel.
    pub nll_within_limit: bool,
    /// Over every row of each arm, gen and ctx.
    pub candidate_lowest: f64,
    pub baseline_lowest: f64,
}

/// NaN is never within the limit.
fn within_limit(difference: f64) -> bool { difference <= NLL_LIMIT }

/// The lowest `nll` of every row. It reads each value itself: `finite` and `non_finite` don't cover
/// the value `score_compact` writes. `normalize` never gives a log probability above 0, so a
/// negative `nll` is never rounding.
fn lowest_nll<'a>(arm: &str, rows: impl IntoIterator<Item = &'a Position>) -> Result<f64> {
    let mut lowest = f64::INFINITY;
    for p in rows {
        let (key, nll) = ((&p.window, p.position), p.nll);
        ensure!(nll.is_finite(), "{arm}: row {key:?} has non-finite nll {nll}");
        ensure!(nll >= 0.0, "{arm}: row {key:?} has negative nll {nll:e}; its producer or file is wrong, and this is never rounding");
        if nll.total_cmp(&lowest).is_lt() { lowest = nll; }
    }
    ensure!(lowest.is_finite(), "{arm}: no rows");
    Ok(lowest)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockCCheck {
    Ran,
    NoRows,
    SkippedByPolicy,
}

#[derive(Debug, Serialize)]
pub struct BlockCArm {
    pub rows: usize,
    pub rows_by_role: BTreeMap<String, usize>,
    /// The mean `compare_paired` uses, over every block C row; absent without rows.
    pub nll: Option<f64>,
}
impl BlockCArm {
    fn new(rows: &Fidelity) -> Self {
        Self { rows: rows.positions, rows_by_role: roles(rows), nll: (rows.positions > 0).then_some(rows.nll) }
    }
}

#[derive(Debug, Serialize)]
pub struct BlockCReport {
    pub check: BlockCCheck,
    pub candidate: BlockCArm,
    pub baseline: BlockCArm,
    /// Candidate minus baseline; the check fails above `limit`.
    pub difference: Option<f64>,
    pub limit: f64,
    pub tripped: bool,
}
impl BlockCReport {
    fn new(c: &BlockC) -> Self {
        let check = if c.skipped_by_policy { BlockCCheck::SkippedByPolicy }
            else if c.ran() { BlockCCheck::Ran } else { BlockCCheck::NoRows };
        Self { check, candidate: BlockCArm::new(&c.candidate), baseline: BlockCArm::new(&c.baseline),
            difference: (c.candidate.positions > 0 && c.baseline.positions > 0).then(|| c.nll_difference()),
            limit: BLOCK_C_NLL_LIMIT, tripped: c.tripped() }
    }
}

#[derive(Debug, Serialize)]
pub struct Arm {
    pub path: String,
    pub sha256: String,
    /// The official verdict's label, when it has one.
    pub label: Option<String>,
    /// What a `derive-standard` report says about its full runs. Not checked; see `not_checked`.
    pub saved_derivation: Option<Value>,
    /// Every saved run field except `score`, including engine, build and raw settings.
    pub run: Value,
    /// The settings the pairing rules require to match.
    pub pairing_settings: Value,
    pub verdict: Verdict,
}
impl Arm {
    fn new(loaded: &LoadedRun) -> Result<Self> {
        let mut run = serde_json::to_value(&loaded.run)?;
        run.as_object_mut().context("run is not an object")?.shift_remove("score");
        let verdict = verdict(&loaded.run);
        Ok(Self { path: loaded.path.clone(), sha256: loaded.sha256.clone(), label: verdict.label.clone(),
            saved_derivation: loaded.derivation.clone(), run,
            pairing_settings: comparison_settings(&loaded.run.settings, false)?, verdict })
    }
}

#[derive(Debug, Serialize)]
pub struct Evidence {
    pub schema: &'static str,
    pub scope: &'static str,
    pub not_checked: &'static [&'static str],
    pub code: Value,
    pub pairing: &'static str,
    /// The single panel every result here is for.
    pub panel: Value,
    pub headline: &'static str,
    /// `outcome` is `comparison_passed` and the NLL is within its limit, for this pair only.
    /// It is not proof that the record qualifies.
    pub report_checks_met: bool,
    pub source: Source,
    pub outcome: Outcome,
    pub outcome_reasons: Vec<String>,
    pub generated_nll: GeneratedNll,
    pub block_c: BlockCReport,
    pub candidate: Arm,
    pub baseline: Arm,
    pub comparison: Comparison,
}

/// Shewchuk's exact sum, rounded once, half to even (Python's `math.fsum`). `None` if it overflows.
fn exact_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() { std::mem::swap(&mut x, &mut y); }
            let high = x + y;
            let low = y - (high - x);
            if low != 0.0 { partials[kept] = low; kept += 1; }
            x = high;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    let mut sum = partials.pop().unwrap_or(0.0);
    let mut low = 0.0;
    while let Some(y) = partials.pop() {
        let high = sum + y;
        low = y - (high - sum);
        sum = high;
        if low != 0.0 { break; }
    }
    // The dropped partials decide which way an exact half rounds.
    if partials.last().is_some_and(|next| (low < 0.0 && *next < 0.0) || (low > 0.0 && *next > 0.0)) {
        let twice = low * 2.0;
        let rounded = sum + twice;
        if twice == rounded - sum { sum = rounded; }
    }
    sum.is_finite().then_some(sum)
}

/// `comparison` must be `compare_paired`'s result for these runs. It has already refused missing,
/// extra, duplicate, non-finite and mismatched rows, so the keys of both maps are the same.
fn generated_nll(a: &Run, b: &Run, comparison: &Comparison) -> Result<GeneratedNll> {
    let candidate_lowest = lowest_nll("candidate", &a.score.records)?;
    let baseline_lowest = lowest_nll("baseline", &b.score.records)?;
    let gen_rows = |run| -> Result<Vec<(String, f64)>> {
        Ok(pairs(run)?.into_iter().filter(|(_, p)| p.role == "gen").map(|((window, _), p)| (window, p.nll)).collect())
    };
    let (candidate, baseline) = (gen_rows(a)?, gen_rows(b)?);
    let rows = candidate.len();
    let windows = candidate.iter().map(|(window, _)| window).collect::<std::collections::BTreeSet<_>>().len();
    ensure!(rows > 0, "no generated rows");
    ensure!(baseline.len() == rows && comparison.positions == rows && comparison.windows == windows,
        "generated rows differ from the rows compare_paired used");
    let nll = |rows: &[(String, f64)]| rows.iter().map(|(_, nll)| *nll).collect::<Vec<_>>();
    let (candidate, baseline) = (nll(&candidate), nll(&baseline));
    let mean = |sum: Option<f64>| sum.map(|s| s / rows as f64).context("generated-row NLL sum overflows");
    let difference = mean(exact_sum(candidate.iter().copied().chain(baseline.iter().map(|x| -x))))?;
    let (candidate_mean, baseline_mean) = (mean(exact_sum(candidate))?, mean(exact_sum(baseline))?);
    ensure!([difference, candidate_mean, baseline_mean].iter().all(|x| x.is_finite()), "generated-row NLL is not finite");
    Ok(GeneratedNll { rule: NLL_RULE, rows, windows, candidate_mean, baseline_mean, difference, limit: NLL_LIMIT,
        nll_within_limit: within_limit(difference), candidate_lowest, baseline_lowest })
}

fn roles(rows: &Fidelity) -> BTreeMap<String, usize> {
    rows.groups("role").into_iter().map(|(role, rows)| (role, rows.positions)).collect()
}

/// Any doubt is `Unproven`, before anything else. The reasons list every doubt, then every failure,
/// including an NLL over its limit, whatever the outcome.
fn classify(comparison: &Comparison, block_c: &BlockC, nll: &GeneratedNll, candidate: &Verdict, baseline: &Verdict)
    -> (Outcome, Vec<String>) {
    let c = comparison;
    let conditions = c.conditions();
    let verdicts = [("candidate", candidate), ("baseline", baseline)];
    let mut doubts = Vec::new();
    for (name, value) in [("discordance", c.discordance), ("top1_loss", c.top1_loss),
        ("top1_upper95", c.top1_upper95), ("top1_se_bootstrap", c.top1_se_bootstrap), ("kl_delta", c.kl_delta),
        ("kl_upper95", c.kl_upper95), ("top1_margin", c.top1_margin), ("kl_margin", c.kl_margin)] {
        if !value.is_finite() { doubts.push(format!("comparison {name} is not finite")); }
    }
    if c.pass != conditions.all() { doubts.push("comparison pass disagrees with its conditions".into()); }
    for (arm, v) in verdicts {
        if v.pass != v.reasons.is_empty() { doubts.push(format!("{arm} verdict pass disagrees with its reasons")); }
        if v.generated.positions != c.positions { doubts.push(format!("{arm} verdict covers different generated rows")); }
        if ![v.generated.top1, v.generated.kl, v.generated.top3_contained, v.top1_min, v.kl_max,
            v.confident_top1_min, v.top3_min].iter().all(|x| x.is_finite())
            || v.generated.confident_top1.is_some_and(|x| !x.is_finite()) {
            doubts.push(format!("{arm} verdict has a non-finite value"));
        }
    }
    let block_c_roles = roles(&block_c.candidate);
    if block_c_roles != roles(&block_c.baseline) { doubts.push("block C rows differ between arms".into()); }
    if block_c.ran() && !block_c.nll_difference().is_finite() { doubts.push("block C NLL difference is not finite".into()); }
    if c.tripwires.iter().filter(|t| *t == BLOCK_C_TRIPWIRE).count() != usize::from(block_c.tripped()) {
        doubts.push("the block C tripwire disagrees with the recalculated check".into());
    }

    let PassConditions { enough_windows, absolute, no_tripwires, top1, kl } = conditions;
    let mut failures = Vec::new();
    if !enough_windows { failures.push("fewer than 2 windows".to_owned()); }
    if !absolute { failures.push("absolute_pass is false".into()); }
    if !top1 { failures.push("the top-1 upper bound is not below its margin".into()); }
    if !kl { failures.push("the KL upper bound is not below its margin".into()); }
    failures.extend(c.tripwires.iter().filter(|t| *t != BLOCK_C_TRIPWIRE).map(|t| format!("tripwire: {t}")));
    for (arm, v) in verdicts { failures.extend(v.reasons.iter().map(|r| format!("{arm} verdict: {r}"))); }
    if block_c.tripped() && block_c_roles.keys().any(|role| role != "ctx") {
        failures.push("block C failed and its rows are not all ctx".into());
    }

    let outcome = match (doubts.is_empty(), failures.is_empty(), no_tripwires) {
        (false, _, _) => Outcome::Unproven,
        (true, false, _) => Outcome::Failed,
        (true, true, true) => Outcome::ComparisonPassed,
        // Every other tripwire is a failure, so this is exactly the block C one. The NLL limit has no
        // exceptions, so block C is the sole failure only when the NLL is within it.
        (true, true, false) if nll.nll_within_limit => Outcome::BlockCOnlyNotSettled,
        (true, true, false) => Outcome::Failed,
    };
    let block_c_tripwire = c.tripwires.iter().any(|t| t == BLOCK_C_TRIPWIRE);
    if block_c_tripwire { failures.push(format!("tripwire: {BLOCK_C_TRIPWIRE}")); }
    if !nll.nll_within_limit {
        let mut reason = format!("generated-row NLL difference {} is over its limit {}", nll.difference, nll.limit);
        if block_c_tripwire {
            reason.push_str(&format!(", so block C is not the only failure (tripwire: {BLOCK_C_TRIPWIRE})"));
        }
        failures.push(reason);
    }
    doubts.extend(failures);
    (outcome, doubts)
}

fn headline(outcome: Outcome, nll_within_limit: bool) -> &'static str {
    match (outcome, nll_within_limit) {
        (Outcome::ComparisonPassed, true) => "This report's checks are met, for this pair only.",
        (Outcome::ComparisonPassed, false) =>
            "CHECKS NOT MET: generated-row NLL is over its limit, although the comparison and both official verdicts pass.",
        // `classify` gives this only when the NLL is within its limit.
        (Outcome::BlockCOnlyNotSettled, _) =>
            "CHECKS NOT MET, not settled: generated rows passed; block C check failed. TJ must see the numbers and decide.",
        (Outcome::Failed, true) => "CHECKS NOT MET: the comparison or an official verdict fails.",
        (Outcome::Failed, false) =>
            "CHECKS NOT MET: the comparison or an official verdict fails, and generated-row NLL is over its limit.",
        (Outcome::Unproven, true) => "CHECKS NOT MET: the comparison result is unproven.",
        (Outcome::Unproven, false) =>
            "CHECKS NOT MET: the comparison result is unproven, and generated-row NLL is over its limit.",
    }
}

/// A pair that `compare_paired` refuses is an error, with no NLL or block C result.
fn compare_pair(a: &Run, b: &Run) -> Result<Comparison> {
    compare_paired(a, b, MARGIN, MARGIN, BOOTSTRAP, SEED, Pairing::SameCheckpoint)
}

/// Both runs must come from [`load`], which checks each file's saved policy and family.
pub fn evaluate(candidate: &LoadedRun, baseline: &LoadedRun, cache: Option<&Path>) -> Result<Evidence> {
    // compare_paired also refuses a different settings.family, but its error doesn't name the field.
    ensure!(candidate.run.family == baseline.run.family, "run.family differs: candidate is {:?}, baseline is {:?}. {FIX}",
        candidate.run.family, baseline.run.family);
    let comparison = compare_pair(&candidate.run, &baseline.run)?;
    let source = check_source(&candidate.run, &baseline.run, &load_sealed(&candidate.run, cache)?)?;
    report(candidate, baseline, comparison, source)
}

fn report(candidate: &LoadedRun, baseline: &LoadedRun, comparison: Comparison, source: Source) -> Result<Evidence> {
    let (a, b) = (&candidate.run, &baseline.run);
    let generated_nll = generated_nll(a, b, &comparison)?;
    let block_c = BlockC::new(a, b);
    let panel = json!({"tier": a.tier, "path_shape": a.path_shape, "set_sha256": a.set_sha256});
    let (candidate, baseline) = (Arm::new(candidate)?, Arm::new(baseline)?);
    let (outcome, outcome_reasons) = classify(&comparison, &block_c, &generated_nll, &candidate.verdict, &baseline.verdict);
    let (commit, dirty, version) = crate::fidelity_cli::baked_code_provenance()?;
    Ok(Evidence {
        schema: "cuteafd.fidelity.paired-evidence/1", scope: SCOPE, not_checked: NOT_CHECKED,
        code: json!({"commit": commit, "dirty": dirty, "version": version}),
        pairing: "same-checkpoint", panel,
        headline: headline(outcome, generated_nll.nll_within_limit),
        report_checks_met: outcome == Outcome::ComparisonPassed && generated_nll.nll_within_limit,
        source, outcome, outcome_reasons, generated_nll, block_c: BlockCReport::new(&block_c),
        candidate, baseline, comparison,
    })
}

impl Evidence {
    /// The report's own values. File and arm names are free text, so arms are named by hash.
    pub fn summary(&self) -> Result<String> {
        let (nll, c) = (&self.generated_nll, &self.block_c);
        let mut lines = vec![
            self.headline.to_owned(),
            format!("Panel: {} {}", self.panel["tier"].as_str().unwrap_or(""), self.panel["path_shape"].as_str().unwrap_or("")),
            format!("Candidate {}, baseline {}", self.candidate.sha256, self.baseline.sha256),
            format!("Source fields: {}, {} rows per arm. Producer provenance: {}",
                self.source.source_fields, self.source.rows, self.source.producer_provenance),
            format!("Comparison and verdicts: {}", serde_json::to_string(&self.outcome)?),
        ];
        lines.extend(self.outcome_reasons.iter().map(|reason| format!("  - {reason}")));
        lines.push(format!("Generated-row NLL: nll_within_limit {}: candidate mean {}, baseline mean {}, difference {} \
            (limit {}), {} rows, {} windows; lowest nll of any row {} and {}",
            nll.nll_within_limit, nll.candidate_mean, nll.baseline_mean, nll.difference, nll.limit,
            nll.rows, nll.windows, nll.candidate_lowest, nll.baseline_lowest));
        lines.push(format!("Block C check: {}, tripped {}: candidate {}, baseline {}, difference {} (limit {})",
            serde_json::to_string(&c.check)?, c.tripped, serde_json::to_string(&c.candidate)?,
            serde_json::to_string(&c.baseline)?, serde_json::to_string(&c.difference)?, c.limit));
        lines.push(self.scope.to_owned());
        lines.push(format!("Not checked: {}.", self.not_checked.join("; ")));
        Ok(lines.join("\n"))
    }
}

/// Write one new report and print its summary. The result is [`Evidence::report_checks_met`].
pub fn execute(a: &Path, b: &Path, score_path: &str, cache: Option<&Path>, out: &Path) -> Result<bool> {
    let (candidate, baseline) = (load(a, score_path).context("candidate")?, load(b, score_path).context("baseline")?);
    let evidence = evaluate(&candidate, &baseline, cache)?;
    let (report, summary) = (serde_json::to_vec_pretty(&evidence)?, evidence.summary()?);
    std::fs::OpenOptions::new().write(true).create_new(true).open(out)
        .and_then(|mut file| file.write_all(&report))
        .with_context(|| format!("cannot write a new report to {}", out.display()))?;
    eprintln!("{summary}");
    Ok(evidence.report_checks_met)
}

/// CONSTRUCTED TEST DATA only. No value here comes from a model, and none is quality evidence.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fidelity_dataset::{GLMF_CONFIG, GLMF_REVISION};
    use crate::fidelity_precision::Precision;
    use crate::reference::{CompactPosition, Expect, Top, TripwireExpect, Window};

    const ROOT: &str = "zai-org/GLM-5.3-Flash-BF16";
    const BLOCK_C_TEXT: &str = "human code NLL increases >0.01 nat";
    type Edit = fn(&mut Run);

    /// Four block A windows (16 gen and 4 ctx rows each) and two block C windows (1 ctx row each).
    fn reference() -> Reference {
        let window = |id: &str, block: &str, gen_rows: usize, ctx: usize| {
            let n = gen_rows + ctx;
            Window { id: id.into(), block: block.into(), bucket: "0-2K".into(), tokens: vec![1; n + 1],
                roles: (0..=n).map(|i| if i <= ctx { "ctx" } else { "gen" }.to_owned()).collect(),
                score_from: 1, top_k: 1, media: Vec::new(),
                positions: (1..=n).map(|pos| CompactPosition { pos, next: 1, next_lp: -3.0,
                    top: vec![Top { id: 1, lp: -0.25 }], tail_lp: -2.0 }).collect() }
        };
        let mut windows: Vec<_> = (0..4).map(|i| window(&format!("a0{i}"), "A", 16, 4)).collect();
        windows.extend((0..2).map(|i| window(&format!("c0{i}"), "C", 0, 1)));
        Reference { name: "constructed".into(), models: vec![], tokenizer_sha256: None, vocab: 8, tokens: vec![],
            score_from: 0, top_k: 0, ids: vec![], lps: vec![], tail_lp: vec![], next_lp: vec![], nll: 0.0,
            expect: Expect { kl_max: 0.06, top1_min: 0.9, tripwires: None },
            schema: Some("cuteafd.fidelity.reference/2".into()), checkpoint: ROOT.into(), set_sha256: "set".into(),
            quick_windows: vec![], windows }
    }

    fn sealed() -> Sealed {
        Sealed { reference: reference(), manifest_sha256: "manifest".into(), identity: json!({
            "repository": REPOSITORY, "revision": GLMF_REVISION, "config": GLMF_CONFIG,
            "qualification": "paired qualified", "root_checkpoint": {"id": ROOT}, "text_checkpoint": ROOT}) }
    }

    fn run() -> Run {
        let records = reference().windows.iter().flat_map(|w| w.positions.iter().map(|p| Position {
            window: w.id.clone(), block: w.block.clone(), bucket: w.bucket.clone(), role: w.roles[p.pos].clone(),
            position: p.pos, agree: true, confident: true, top3_contained: true, agree_text: true, finite: true,
            kl: 0.01, nll: 0.5, ref_nll: 3.0, argmax: 1, reference_argmax: 1,
        }).collect::<Vec<_>>()).collect();
        Run { schema: "cuteafd.fidelity.run/2".into(), arm: "constructed".into(), checkpoint: "checkpoint".into(),
            family: Some("glm5_flash".into()), set_sha256: "set".into(), reference_sha256: "manifest".into(), tier: "full".into(),
            path_shape: "decode-shaped".into(), kl_kind: "qualified-top1024-plus-tail".into(), verify_rows: Some(8),
            dataset: Some(sealed().identity),
            reference_selection: Some(crate::fidelity_match::Resolution { reference_match: "name".into(),
                reference_root: ROOT.into(), text_checkpoint: Some(ROOT.into()), resolved_chain: vec![],
                revision: GLMF_REVISION.into(), config: GLMF_CONFIG.into() }),
            standard_balance: None, engine: "constructed".into(),
            settings: json!({"build": {"commit": "constructed"}, "family": "glm5_flash",
                "settings": [{"name": "kv-format", "value": "bf16"}]}),
            seconds: 0.0, score: Fidelity::from_records(records), floor_top1: 0.9, floor_kl: 0.06,
            precision: Some(Precision::new(2.0, "exl3", false, "constructed").unwrap()), tripwire_expect: None }
    }

    fn gen_rows(run: &mut Run) -> impl Iterator<Item = &mut Position> {
        run.score.records.iter_mut().filter(|p| p.role == "gen")
    }
    fn block_c_nll(run: &mut Run, nll: f64) {
        run.score.records.iter_mut().filter(|p| p.block == "C").for_each(|p| p.nll = nll);
    }
    /// A candidate whose only failure is block C, and its baseline.
    fn block_c_pair() -> (Run, Run) {
        let mut a = run();
        block_c_nll(&mut a, 1.0);
        (a, run())
    }
    fn loaded(name: &str, run: &Run) -> LoadedRun {
        LoadedRun { path: name.into(), sha256: name.into(), derivation: None, run: run.clone() }
    }
    fn evidence(a: &Run, b: &Run) -> Result<Evidence> {
        let source = Source { source_fields: "official_dataset", source_rule: SOURCE_RULE,
            producer_provenance: "not_checked_by_this_report", dataset: Value::Null,
            manifest_sha256: String::new(), manifest_pinned_in_code: false, rows: 0 };
        report(&loaded("candidate", a), &loaded("baseline", b), compare_pair(a, b)?, source)
    }
    const ARMS: [&str; 2] = ["candidate", "baseline"];
    /// The error of `case`. If that case gets through, the panic names it.
    fn error<T>(case: &str, result: Result<T>) -> String {
        match result {
            Ok(_) => panic!("{case}: must be refused"),
            Err(error) => format!("{error:#}"),
        }
    }
    /// A wrong error names its case too.
    fn says(case: &str, message: &str, wanted: &str) {
        assert!(message.contains(wanted), "{case}: wrong message: {message}");
    }
    /// Apply `edit` to the candidate, then to the baseline, and return both errors.
    fn each_arm(case: &str, edit: impl Fn(&mut Run)) -> [String; 2] {
        let mut bad = run();
        edit(&mut bad);
        [error(&format!("{case}, bad candidate"), evidence(&bad, &run())),
            error(&format!("{case}, bad baseline"), evidence(&run(), &bad))]
    }

    #[test]
    fn nll_limit_is_inclusive_and_the_next_value_is_over() {
        for (candidate, within) in [(0.004, true), (0.005f64.next_down(), true), (0.005, true),
            (0.005f64.next_up(), false), (0.006, false)] {
            let (mut a, mut b) = (run(), run());
            gen_rows(&mut a).for_each(|p| p.nll = candidate);
            gen_rows(&mut b).for_each(|p| p.nll = 0.0);
            let e = evidence(&a, &b).unwrap();
            assert_eq!(e.generated_nll.difference, candidate);
            assert_eq!(e.generated_nll.nll_within_limit, within, "{candidate:e}");
            // A passing comparison never hides an NLL failure.
            assert_eq!(e.outcome, Outcome::ComparisonPassed);
            assert_eq!(e.report_checks_met, within, "{candidate:e}");
            assert_eq!(e.headline.starts_with("CHECKS NOT MET: generated-row NLL is over"), !within, "{candidate:e}");
            let over = format!("generated-row NLL difference {candidate} is over its limit 0.005");
            assert_eq!(e.outcome_reasons, if within { vec![] } else { vec![over] });
        }
        assert!(!within_limit(f64::NAN));
    }

    #[test]
    fn nll_uses_the_saved_nll_of_generated_rows_only() {
        let (mut a, b) = (run(), run());
        gen_rows(&mut a).for_each(|p| p.nll = 0.25);
        // Neither a huge ctx change, nor ref_nll (3.0), nor the saved all-row mean may count.
        a.score.records.iter_mut().filter(|p| p.role == "ctx" && p.block == "A").for_each(|p| p.nll = 1e6);
        a.score.nll = 99.0;
        let e = evidence(&a, &b).unwrap();
        let nll = &e.generated_nll;
        assert_eq!((nll.rows, nll.windows), (64, 4));
        assert_eq!((nll.candidate_mean, nll.baseline_mean, nll.difference), (0.25, 0.5, -0.25));
        assert!(nll.nll_within_limit && e.report_checks_met);
        assert_eq!((nll.candidate_lowest, nll.baseline_lowest), (0.25, 0.5));
    }

    #[test]
    fn swapped_arms_flip_the_difference() {
        let (mut a, b) = (run(), run());
        gen_rows(&mut a).for_each(|p| p.nll = 0.75);
        let (forward, swapped) = (evidence(&a, &b).unwrap(), evidence(&b, &a).unwrap());
        assert_eq!((forward.generated_nll.difference, forward.generated_nll.nll_within_limit), (0.25, false));
        assert_eq!((swapped.generated_nll.difference, swapped.generated_nll.nll_within_limit), (-0.25, true));
    }

    #[test]
    fn exact_sum_rounds_once_in_any_order() {
        let cases: [(&[f64], f64); 4] = [(&[1e16, 1.0, -1e16], 1.0), (&[0.1; 10], 1.0),
            (&[1e16, 1.0, 1e-16], 10000000000000002.0), (&[], 0.0)];
        for (i, (values, sum)) in cases.into_iter().enumerate() {
            assert_eq!(exact_sum(values.iter().copied()), Some(sum), "sum case {i}");
            assert_eq!(exact_sum(values.iter().rev().copied()), Some(sum), "sum case {i}, reversed");
        }
        assert_eq!(exact_sum([f64::MAX, f64::MAX]), None);
        assert_eq!(exact_sum([f64::NAN]), None);
        let (mut a, b) = (run(), run());
        gen_rows(&mut a).for_each(|p| p.nll = f64::MAX);
        let case = "gen nll f64::MAX, bad candidate";
        says(case, &error(case, evidence(&a, &b)), "overflows");
    }

    #[test]
    fn every_nll_must_itself_be_finite() {
        // `score_compact` can write these without clearing `finite`, so `non_finite` stays 0.
        for role in ["gen", "ctx"] {
            for nll in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let mut bad = run();
                let row = bad.score.records.iter_mut().find(|p| p.role == role && p.block == "A").unwrap();
                row.nll = nll;
                let key = format!("{:?}", (&row.window, row.position));
                assert!(row.finite && bad.score.non_finite == 0);
                let case = format!("{role} nll {nll}");
                let direct = error(&format!("{case}, lowest_nll"), lowest_nll("arm", &bad.score.records));
                for wanted in ["non-finite nll", key.as_str()] { says(&format!("{case}, lowest_nll"), &direct, wanted); }
                // The existing pairing check refuses them too.
                let messages = [error(&format!("{case}, bad candidate"), evidence(&bad, &run())),
                    error(&format!("{case}, bad baseline"), evidence(&run(), &bad))];
                for (arm, message) in ARMS.iter().zip(&messages) {
                    says(&format!("{case}, bad {arm}"), message, "nonfinite position");
                }
                // serde_json saves them as null, and no command loads that back.
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("run.json");
                std::fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
                let saved = format!("{case}, saved file");
                says(&saved, &error(&saved, load(&path, "decode")), "invalid type: null, expected f64");
                let text = serde_json::to_string(&run()).unwrap().replacen("\"nll\":0.5", "\"nll\":1e999", 1);
                std::fs::write(&path, text).unwrap();
                let saved = format!("{case}, 1e999 in the file");
                says(&saved, &error(&saved, load(&path, "decode")), "number out of range");
            }
        }
    }

    #[test]
    fn negative_nll_is_refused_but_negative_zero_is_kept() {
        for role in ["gen", "ctx"] {
            for nll in [-f64::from_bits(1), -1e-10, -0.5] {
                let case = format!("{role} nll {nll:e}");
                for (arm, message) in ARMS.iter().zip(each_arm(&case, |r| {
                    r.score.records.iter_mut().find(|p| p.role == role && p.window == "a01").unwrap().nll = nll;
                })) {
                    let position = if role == "ctx" { 1 } else { 5 };
                    for wanted in [format!("{arm}: row (\"a01\", {position}) has negative nll").as_str(), "never rounding"] {
                        says(&format!("{case}, bad {arm}"), &message, wanted);
                    }
                }
            }
        }
        let mut a = run();
        gen_rows(&mut a).next().unwrap().nll = -0.0;
        let e = evidence(&a, &run()).unwrap();
        assert_eq!(e.generated_nll.candidate_lowest.to_bits(), (-0.0f64).to_bits());
        assert_eq!(e.generated_nll.baseline_lowest, 0.5);
    }

    #[test]
    fn bad_rows_in_either_arm_are_refused() {
        let cases: [(&str, Edit); 14] = [
            ("different rows", |r| { r.score.records.pop(); r.score.positions -= 1; }),
            ("different rows", |r| { let mut p = r.score.records[0].clone(); p.position = 99;
                r.score.records.push(p); r.score.positions += 1; }),
            ("duplicate position", |r| { let p = r.score.records[0].clone();
                r.score.records.push(p); r.score.positions += 1; }),
            ("position count differs", |r| r.score.positions += 1),
            ("missing or nonfinite rows", |r| r.score.missing = 1),
            ("missing or nonfinite rows", |r| r.score.non_finite = 1),
            ("nonfinite position", |r| r.score.records[0].finite = false),
            ("nonfinite position", |r| r.score.records[0].kl = f64::NAN),
            ("unknown role", |r| r.score.records[0].role = "other".into()),
            ("row metadata differ", |r| r.score.records[0].role = "gen".into()),
            ("row metadata differ", |r| r.score.records[0].block = "D".into()),
            ("row metadata differ", |r| r.score.records[0].bucket = "2-8K".into()),
            ("row metadata differ", |r| r.score.records[0].reference_argmax = 2),
            ("row metadata differ", |r| r.score.records[0].ref_nll = 4.0),
        ];
        for (i, (wanted, edit)) in cases.into_iter().enumerate() {
            let case = format!("rows case {i}");
            for (arm, message) in ARMS.iter().zip(each_arm(&case, edit)) {
                says(&format!("{case}, bad {arm}"), &message, wanted);
            }
        }
        let mut none = run();
        none.score = Fidelity::from_records(none.score.records.into_iter().filter(|p| p.role == "ctx").collect());
        let case = "rows, no generated rows";
        says(case, &error(case, evidence(&none, &none)), "no assistant-generated positions");
        // The NLL itself also refuses rows that aren't compare_paired's.
        let mut other = compare_pair(&run(), &run()).unwrap();
        other.positions += 1;
        let case = "rows, one more position than compare_paired";
        says(case, &error(case, generated_nll(&run(), &run(), &other)), "differ from the rows compare_paired used");
    }

    /// Each case changes one field of one block A ctx row. `evidence` starts after the source check, which
    /// also compares every field here except `confident`. Nothing after it refuses these changes except
    /// compare_paired's metadata check. Role isn't here, because the generated-row count check also refuses it.
    #[test]
    fn each_row_metadata_field_except_role_must_match() {
        let cases: [(&str, fn(&mut Position)); 5] = [
            ("block", |p| p.block = "D".into()), ("bucket", |p| p.bucket = "2-8K".into()),
            ("reference_argmax", |p| p.reference_argmax = 2), ("ref_nll", |p| p.ref_nll = 4.0),
            ("confident", |p| p.confident = false)];
        let mut accepted = [Vec::new(), Vec::new()];
        for (field, edit) in cases {
            let mut bad = run();
            let row = &mut bad.score.records[0];
            assert_eq!((row.role.as_str(), row.block.as_str()), ("ctx", "A"));
            edit(row);
            for (arm, (a, b)) in [(&bad, &run()), (&run(), &bad)].into_iter().enumerate() {
                match evidence(a, b) {
                    // Only a field that meets every check has got through by name alone.
                    Ok(e) if e.report_checks_met => accepted[arm].push(field.to_owned()),
                    Ok(e) => accepted[arm].push(format!("{field} [{:?}]", e.outcome)),
                    Err(e) => says(&format!("metadata {field}, bad {}", ARMS[arm]), &format!("{e:#}"), "row metadata differ"),
                }
            }
        }
        assert!(accepted.iter().all(Vec::is_empty), "bad candidate accepted: {}; bad baseline accepted: {}",
            accepted[0].join(", "), accepted[1].join(", "));
    }

    /// This tests only `compare_pair`. In the full report, `lowest_nll` also refuses this row.
    #[test]
    fn the_pairing_check_refuses_an_infinite_nll() {
        let mut bad = run();
        let row = &mut bad.score.records[0];
        assert_eq!((row.role.as_str(), row.block.as_str()), ("ctx", "A"));
        row.nll = f64::INFINITY;
        let mut accepted = Vec::new();
        for (arm, a, b) in [("bad candidate", &bad, &run()), ("bad baseline", &run(), &bad)] {
            match compare_pair(a, b) {
                Ok(_) => accepted.push(arm),
                Err(e) => says(&format!("pairing nll inf, {arm}"), &format!("{e:#}"), "nonfinite position"),
            }
        }
        assert!(accepted.is_empty(), "pairing accepted nll inf: {}", accepted.join(", "));
    }

    #[test]
    fn refused_pairs_give_no_report() {
        let cases: [(&str, Edit); 4] = [
            ("different checkpoints", |r| r.checkpoint = "other".into()),
            ("nonprecision server settings", |r| r.settings["settings"] = json!([{"name": "prefill-rows", "value": "1"}])),
            ("different tiers", |r| r.path_shape = "prefill-shaped".into()),
            ("different tiers", |r| r.kl_kind = "full-vocabulary".into()),
        ];
        for (i, (wanted, edit)) in cases.into_iter().enumerate() {
            let case = format!("pair case {i}");
            for (arm, message) in ARMS.iter().zip(each_arm(&case, edit)) {
                says(&format!("{case}, bad {arm}"), &message, wanted);
            }
        }
        // kv-format is a precision setting, so the existing pairing rules let it differ.
        let mut a = run();
        a.settings["settings"][0]["value"] = json!("i8");
        let e = evidence(&a, &run()).unwrap();
        assert_eq!(e.candidate.pairing_settings, e.baseline.pairing_settings);
        assert_ne!(e.candidate.run["settings"], e.baseline.run["settings"]);
        assert!(e.candidate.run.get("score").is_none());
    }

    #[test]
    fn source_fields_and_rows_must_match_the_sealed_dataset() {
        let sealed = sealed();
        let source = check_source(&run(), &run(), &sealed).unwrap();
        assert_eq!((source.source_fields, source.producer_provenance, source.rows),
            ("official_dataset", "not_checked_by_this_report", 82));
        assert!(!source.manifest_pinned_in_code);
        let cases: [(&str, Edit); 15] = [
            ("saved dataset differs", |r| r.dataset = None),
            ("saved dataset differs", |r| r.dataset.as_mut().unwrap()["revision"] = json!("f".repeat(40))),
            ("saved dataset differs", |r| r.dataset.as_mut().unwrap()["extra"] = json!(1)),
            ("kl_kind full-vocabulary differs", |r| r.kl_kind = "full-vocabulary".into()),
            ("kl_kind reference-top1024-plus-tail differs", |r| r.kl_kind = "reference-top1024-plus-tail".into()),
            ("reference or set hash", |r| r.reference_sha256 = "other".into()),
            ("reference or set hash", |r| r.set_sha256 = "other".into()),
            ("reference selection", |r| r.reference_selection = None),
            ("reference selection", |r| r.reference_selection.as_mut().unwrap().reference_root = "other".into()),
            ("floors or tripwire limits", |r| r.floor_kl = 0.07),
            ("floors or tripwire limits", |r| r.tripwire_expect = Some(TripwireExpect { confident_top1_min: 0.5,
                top3_min: 0.5, confident_drop_margin: 0.01, top3_drop_margin: 0.005 })),
            ("missing sealed dataset row", |r| { r.score.records.pop(); r.score.positions -= 1; }),
            ("but the sealed dataset has", |r| { let mut p = r.score.records[0].clone(); p.position = 99;
                r.score.records.push(p); r.score.positions += 1; }),
            ("differs from the sealed dataset", |r| r.score.records[0].role = "gen".into()),
            ("differs from the sealed dataset", |r| r.score.records[0].ref_nll = 4.0),
        ];
        for (i, (wanted, edit)) in cases.into_iter().enumerate() {
            let mut bad = run();
            edit(&mut bad);
            // Both arms missing one window, or both local, still don't match the dataset.
            for (a, b, arm, which) in [(&bad, &run(), "candidate", "bad candidate"),
                (&run(), &bad, "baseline", "bad baseline"), (&bad, &bad, "candidate", "both bad")] {
                let case = format!("source case {i}, {which}");
                let message = error(&case, check_source(a, b, &sealed));
                for text in [wanted, arm] { says(&case, &message, text); }
            }
        }
        for tier in ["quick", "standard"] {
            let mut r = run();
            r.tier = tier.into();
            let case = format!("source tier {tier}");
            says(&case, &error(&case, check_source(&r, &r, &sealed)), &format!("not {tier}"));
        }
        let mut local = run();
        local.dataset = None;
        says("local run", &error("local run", load_sealed(&local, None)), "not an official dataset run");
        let mut unpinned = run();
        unpinned.dataset.as_mut().unwrap()["revision"] = json!("f".repeat(40));
        says("unpinned revision", &error("unpinned revision", load_sealed(&unpinned, None)), "not a pinned publication");
        let empty = tempfile::tempdir().unwrap();
        says("empty cache", &error("empty cache", load_sealed(&run(), Some(empty.path()))), "is not in");
    }

    /// `compare_paired` can't catch this, because both arms lack the same row. Only the sealed dataset can:
    /// the missing-row error refuses it first, and the row count would refuse it too.
    #[test]
    fn a_row_missing_from_both_arms_is_refused() {
        let (mut a, mut b) = (run(), run());
        for r in [&mut a, &mut b] {
            let row = r.score.records.pop().unwrap();
            assert_eq!((row.window.as_str(), row.position), ("c01", 1));
            r.score.positions -= 1;
        }
        assert!(compare_pair(&a, &b).expect("compare_paired must accept this pair").pass);
        let case = "source, the same row missing from both arms";
        let message = error(case, check_source(&a, &b, &sealed()));
        assert_eq!(message, "candidate: missing sealed dataset row (\"c01\", 1)", "{case}: wrong message");
    }

    /// If this fails, someone must decide whether the new or changed family belongs in `FAMILIES`. It can't find a
    /// new server that reuses a name.
    #[test]
    fn known_families_match_the_planner_registry() {
        use cuteafd_loader::plan::family::{registry, RuntimeStatus};
        let mut planner: Vec<&str> = registry().iter().map(|family| family.id()).collect();
        let mut expected = FAMILIES.to_vec();
        expected.extend(["dflash2", "dspark", "ernie55_flash"]);
        planner.sort_unstable();
        expected.sort_unstable();
        assert_eq!(planner, expected, "the planner's families changed: review FAMILIES");
        let ernie = registry().iter().find(|family| family.id() == "ernie55_flash").unwrap();
        assert_eq!(ernie.runtime(), RuntimeStatus::Planned, "Ernie's status changed: review FAMILIES");
        for name in FAMILIES {
            assert_eq!(ScoringPolicy::for_family(Some(name)).aggregate_only(), name == "minimax_m3",
                "{name}'s policy changed: review the family rules");
        }
    }

    #[test]
    fn repeated_keys_are_found_anywhere_after_decoding() {
        // Composed and decomposed letters are different keys: there's no Unicode normalization.
        for json in [r#"{"a":1,"b":{"a":2},"c":[{"a":3},{"a":4.5},null,true,-1,"a"]}"#, "[]", "null",
            r#"{"\u00e9":1,"e\u0301":2}"#] {
            unique_keys(json.as_bytes()).unwrap();
        }
        for json in [r#"{"a":1,"a":1}"#, r#"{"policy":1,"\u0070olicy":2}"#, r#"[[{"x":{"a":1,"a":2}}]]"#,
            r#"{"a":[{"b":1},{"c":1,"c":2}]}"#] {
            let message = unique_keys(json.as_bytes()).unwrap_err().to_string();
            assert!(message.contains("repeated JSON key"), "{json}: {message}");
        }
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        for (json, wanted) in [("{} {}", "trailing characters"), ("{\"a\":", "EOF"), (deep.as_str(), "recursion limit")] {
            let message = unique_keys(json.as_bytes()).unwrap_err().to_string();
            assert!(message.contains(wanted), "{wanted}: {message}");
        }
        let key = "k".repeat(500);
        let message = unique_keys(format!("{{\"{key}\":1,\"{key}\":2}}").as_bytes()).unwrap_err().to_string();
        assert!(message.len() < 150, "{message}");
    }

    #[test]
    fn a_valid_file_parses_exactly_as_before() {
        let mut saved = run();
        for (row, nll) in saved.score.records.iter_mut().zip([0.1 + 0.2, f64::from_bits(1), -0.0, 1e300, f64::MAX]) { row.nll = nll; }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.json");
        for bytes in [serde_json::to_vec(&saved).unwrap(), serde_json::to_vec_pretty(&saved).unwrap()] {
            std::fs::write(&path, &bytes).unwrap();
            let before = crate::fidelity_cli::selected_run(serde_json::from_slice(&bytes).unwrap(), "decode").unwrap();
            let now = load(&path, "decode").unwrap().run;
            assert_eq!(serde_json::to_vec(&now).unwrap(), serde_json::to_vec(&before).unwrap());
            let bits = |r: &Run| r.score.records.iter().map(|p| p.nll.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&now), bits(&before));
            assert_eq!(bits(&now), bits(&saved));
        }
    }

    /// Checks the rule on a constructed identity. The real command can't load one, because MiniMax's manifest hash is
    /// pinned and must stay that way.
    #[test]
    fn minimax_policy_and_dataset_need_each_other() {
        let root = "MiniMaxAI/MiniMax-M3.1-Flash";
        let mut sealed = sealed();
        sealed.identity = json!({"repository": REPOSITORY, "revision": MINIMAX_M3_REVISION, "config": MINIMAX_M3_CONFIG,
            "qualification": "reference", "root_checkpoint": {"id": root}, "text_checkpoint": root});
        let mut minimax = run();
        minimax.family = Some("minimax_m3".into());
        minimax.settings["family"] = json!("minimax_m3");
        minimax.kl_kind = "reference-top1024-plus-tail".into();
        minimax.dataset = Some(sealed.identity.clone());
        let selection = minimax.reference_selection.as_mut().unwrap();
        (selection.reference_root, selection.revision, selection.config) =
            (root.into(), MINIMAX_M3_REVISION.into(), MINIMAX_M3_CONFIG.into());
        check_source(&minimax, &minimax, &sealed).unwrap();
        // MiniMax's dataset needs MiniMax's family, in each arm.
        let mut other = minimax.clone();
        other.family = Some("glm5_flash".into());
        for (arm, a, b) in [("candidate", &other, &minimax), ("baseline", &minimax, &other)] {
            let case = format!("MiniMax dataset, bad {arm}");
            let message = error(&case, check_source(a, b, &sealed));
            for wanted in [arm, "run.family is Some(\"glm5_flash\")", "is MiniMax's pinned dataset"] { says(&case, &message, wanted); }
        }
        // MiniMax's family needs MiniMax's dataset, in each arm.
        let mut relabelled = run();
        relabelled.family = Some("minimax_m3".into());
        for (arm, a, b) in [("candidate", &relabelled, &run()), ("baseline", &run(), &relabelled)] {
            let case = format!("MiniMax family, bad {arm}");
            let message = error(&case, check_source(a, b, &super::tests::sealed()));
            for wanted in [arm, "run.family is Some(\"minimax_m3\")", "isn't MiniMax's pinned dataset"] { says(&case, &message, wanted); }
        }
        // Every part of the identity must match.
        assert!(is_minimax_dataset(&sealed.identity));
        for field in ["repository", "revision", "config"] {
            let mut identity = sealed.identity.clone();
            identity[field] = json!("other");
            assert!(!is_minimax_dataset(&identity), "{field}");
        }
        let mut identity = sealed.identity.clone();
        identity["root_checkpoint"]["id"] = json!("other");
        assert!(!is_minimax_dataset(&identity), "root");
    }

    /// Tests only `load`. With MiniMax's pinned manifest, the real command can't go further on constructed data.
    #[test]
    fn a_plain_minimax_run_is_refused() {
        let mut minimax = run();
        minimax.family = Some("minimax_m3".into());
        minimax.settings["family"] = json!("minimax_m3");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.json");
        std::fs::write(&path, serde_json::to_vec(&minimax).unwrap()).unwrap();
        let case = "plain MiniMax run";
        says(case, &error(case, load(&path, "decode")), "must be in a wrapped report");
    }

    #[test]
    fn a_clean_pair_passes_and_is_deterministic() {
        let e = evidence(&run(), &run()).unwrap();
        assert_eq!((e.outcome, e.report_checks_met), (Outcome::ComparisonPassed, true));
        assert!(e.outcome_reasons.is_empty() && e.comparison.pass);
        assert_eq!((e.comparison.top1_margin, e.comparison.kl_margin, e.comparison.bootstrap, e.comparison.seed),
            (0.005, 0.005, 5000, 20260829));
        assert_eq!((e.block_c.check, e.block_c.difference, e.block_c.tripped), (BlockCCheck::Ran, Some(0.0), false));
        assert_eq!(serde_json::to_vec(&e).unwrap(), serde_json::to_vec(&evidence(&run(), &run()).unwrap()).unwrap());
    }

    #[test]
    fn only_a_ctx_block_c_failure_is_not_settled() {
        let (a, b) = block_c_pair();
        let e = evidence(&a, &b).unwrap();
        assert_eq!(e.outcome, Outcome::BlockCOnlyNotSettled);
        assert_eq!(e.comparison.tripwires, [BLOCK_C_TEXT]);
        assert_eq!(e.outcome_reasons, [format!("tripwire: {BLOCK_C_TEXT}")]);
        assert!(!e.report_checks_met && !e.comparison.pass && e.generated_nll.nll_within_limit);
        assert!(e.headline.contains("not settled"));
        let c = &e.block_c;
        assert_eq!((c.check, c.tripped, c.difference, c.limit), (BlockCCheck::Ran, true, Some(0.5), 0.01));
        assert_eq!((c.candidate.nll, c.baseline.nll), (Some(1.0), Some(0.5)));
        for arm in [&c.candidate, &c.baseline] {
            assert_eq!((arm.rows, &arm.rows_by_role), (2, &BTreeMap::from([("ctx".to_owned(), 2)])));
        }
        // A block C row that isn't ctx makes it an ordinary failure. That row has the same nll in both
        // arms, so the ctx row alone trips block C and the generated-row NLL stays equal.
        let (mut a, mut b) = block_c_pair();
        for r in [&mut a, &mut b] {
            let row = r.score.records.iter_mut().rfind(|p| p.block == "C").unwrap();
            (row.role, row.nll) = ("gen".into(), 0.5);
        }
        let e = evidence(&a, &b).unwrap();
        assert_eq!(e.outcome, Outcome::Failed);
        assert_eq!((e.block_c.difference, e.block_c.tripped), (Some(0.25), true));
        assert_eq!((e.generated_nll.difference, e.generated_nll.nll_within_limit), (0.0, true));
        assert!(e.outcome_reasons.iter().any(|r| r.contains("not all ctx")), "{:?}", e.outcome_reasons);
        assert_eq!(e.block_c.candidate.rows_by_role, BTreeMap::from([("ctx".to_owned(), 1), ("gen".to_owned(), 1)]));
    }

    #[test]
    fn block_c_limit_is_inclusive_and_needs_rows() {
        for (nll, outcome) in [(0.01, Outcome::ComparisonPassed), (0.01f64.next_up(), Outcome::BlockCOnlyNotSettled)] {
            let (mut a, mut b) = (run(), run());
            block_c_nll(&mut a, nll);
            block_c_nll(&mut b, 0.0);
            let e = evidence(&a, &b).unwrap();
            assert_eq!((e.outcome, e.block_c.difference), (outcome, Some(nll)));
        }
        let mut none = run();
        none.score = Fidelity::from_records(none.score.records.into_iter().filter(|p| p.block != "C").collect());
        let e = evidence(&none, &none).unwrap();
        assert_eq!((e.outcome, e.block_c.check, e.block_c.difference, e.block_c.candidate.nll),
            (Outcome::ComparisonPassed, BlockCCheck::NoRows, None, None));
    }

    #[test]
    fn block_c_with_any_real_failure_is_failed() {
        let cases: [(&str, fn(&mut Run, &mut Run)); 9] = [
            ("top-1 upper bound", |a, _| gen_rows(a).next().unwrap().agree = false),
            ("KL upper bound", |a, _| gen_rows(a).for_each(|p| p.kl = 0.03)),
            ("absolute_pass is false", |a, b| for r in [a, b] { gen_rows(r).for_each(|p| p.kl = 0.1) }),
            ("candidate verdict: generated KL above", |a, b| for r in [a, b] { gen_rows(r).for_each(|p| p.kl = 0.1) }),
            ("baseline verdict: generated KL above", |_, b| gen_rows(b).for_each(|p| p.kl = 0.1)),
            ("candidate: reference top3 containment <99%", |a, _| gen_rows(a).next().unwrap().top3_contained = false),
            ("baseline: confident top1 <98%", |_, b| gen_rows(b).take(2).for_each(|p| p.agree = false)),
            ("verdict: missing routed-expert precision", |a, b| for r in [a, b] { r.precision = None }),
            ("insufficient windows", |a, b| for r in [a, b] {
                r.score = Fidelity::from_records(std::mem::take(&mut r.score.records).into_iter()
                    .filter(|p| p.block == "C" || p.window == "a00").collect()); }),
        ];
        for (wanted, edit) in cases {
            let (mut a, mut b) = block_c_pair();
            edit(&mut a, &mut b);
            let e = evidence(&a, &b).unwrap();
            assert_eq!(e.outcome, Outcome::Failed, "{wanted}");
            assert!(e.outcome_reasons.iter().any(|r| r.contains(wanted)), "{wanted}: {:?}", e.outcome_reasons);
            assert!(e.outcome_reasons.iter().any(|r| r.contains(BLOCK_C_TEXT)), "{wanted}");
        }
    }

    #[test]
    fn block_c_is_the_only_failure_only_when_the_nll_is_within_its_limit() {
        let pair = |nll: f64| {
            let (mut a, mut b) = block_c_pair();
            gen_rows(&mut a).for_each(|p| p.nll = nll);
            gen_rows(&mut b).for_each(|p| p.nll = 0.0);
            (a, b)
        };
        let tripwire = format!("tripwire: {BLOCK_C_TEXT}");
        for nll in [0.005f64.next_down(), 0.005] {
            let (a, b) = pair(nll);
            let e = evidence(&a, &b).unwrap();
            assert_eq!((e.outcome, e.generated_nll.difference), (Outcome::BlockCOnlyNotSettled, nll));
            assert_eq!(e.outcome_reasons, [tripwire.clone()]);
            assert!(!e.report_checks_met && e.headline.contains("not settled"));
        }
        let over = 0.005f64.next_up();
        let reason = format!("generated-row NLL difference {over} is over its limit 0.005, \
            so block C is not the only failure ({tripwire})");
        let (a, b) = pair(over);
        let e = evidence(&a, &b).unwrap();
        assert_eq!((e.outcome, e.generated_nll.difference), (Outcome::Failed, over));
        assert_eq!(e.comparison.tripwires, [BLOCK_C_TEXT]);
        assert_eq!(e.outcome_reasons, [tripwire.clone(), reason.clone()]);
        assert!(!e.report_checks_met && e.headline.starts_with("CHECKS NOT MET: ") && !e.headline.contains("not settled"));
        // Unclear evidence still comes first, and still lists both failures.
        let (mut a, b) = pair(over);
        gen_rows(&mut a).for_each(|p| p.kl = f64::MAX);
        let e = evidence(&a, &b).unwrap();
        assert!(!e.comparison.kl_delta.is_finite());
        assert_eq!(e.outcome, Outcome::Unproven);
        assert!(e.outcome_reasons.contains(&tripwire) && e.outcome_reasons.contains(&reason), "{:?}", e.outcome_reasons);
        assert!(!e.report_checks_met && e.headline.contains("unproven") && e.headline.contains("over its limit"));
    }

    #[test]
    fn each_block_c_condition_is_needed() {
        type Parts = (Comparison, BlockC, Verdict, Verdict, GeneratedNll);
        let (a, b) = block_c_pair();
        let parts = || -> Parts {
            let comparison = compare_pair(&a, &b).unwrap();
            let nll = generated_nll(&a, &b, &comparison).unwrap();
            (comparison, BlockC::new(&a, &b), verdict(&a), verdict(&b), nll)
        };
        let outcome = |p: &Parts| classify(&p.0, &p.1, &p.4, &p.2, &p.3);
        assert_eq!(outcome(&parts()).0, Outcome::BlockCOnlyNotSettled);

        let failed: [fn(&mut Parts); 8] = [
            |p| p.0.top1_upper95 = p.0.top1_margin,
            |p| p.0.kl_upper95 = p.0.kl_margin,
            |p| p.0.absolute_pass = false,
            |p| p.0.windows = 1,
            |p| { p.2.reasons.push("constructed".into()); p.2.pass = false; },
            |p| { p.3.reasons.push("constructed".into()); p.3.pass = false; },
            |p| for c in [&mut p.1.candidate, &mut p.1.baseline] { c.records[0].role = "gen".into() },
            |p| p.0.tripwires.push("constructed unknown tripwire".into()),
        ];
        for (i, edit) in failed.into_iter().enumerate() {
            let mut p = parts();
            edit(&mut p);
            assert_eq!(outcome(&p).0, Outcome::Failed, "failed case {i}: {:?}", outcome(&p).1);
        }
        for name in ["candidate: confident top1 below family calibrated minimum",
            "baseline: top3 containment below family calibrated minimum",
            "paired confident top1 drop exceeds 1 point beyond noise",
            "paired top3 containment drop exceeds 0.5 point beyond noise",
            "candidate: confident top1 <98%", "baseline: reference top3 containment <99%",
            "insufficient windows for clustered uncertainty"] {
            let mut p = parts();
            p.0.tripwires.push(name.into());
            let (result, reasons) = outcome(&p);
            assert_eq!(result, Outcome::Failed);
            assert_eq!(reasons, [format!("tripwire: {name}"), format!("tripwire: {BLOCK_C_TEXT}")]);
        }

        let unproven: [fn(&mut Parts); 19] = [
            |p| p.0.top1_upper95 = f64::NAN,
            |p| p.0.kl_upper95 = f64::NAN,
            |p| p.0.kl_upper95 = f64::NEG_INFINITY,
            |p| p.0.kl_delta = f64::INFINITY,
            |p| p.0.kl_margin = f64::INFINITY,
            |p| p.0.pass = true,
            |p| p.0.tripwires.clear(),
            |p| { p.0.tripwires.clear(); p.0.pass = true; },
            |p| p.0.tripwires.push(BLOCK_C_TRIPWIRE.into()),
            |p| (p.1.candidate.nll, p.1.baseline.nll) = (0.01, 0.0),
            |p| p.1.candidate.nll = f64::NAN,
            |p| p.1.candidate.nll = f64::INFINITY,
            |p| p.1.skipped_by_policy = true,
            |p| p.1.candidate = Fidelity::default(),
            |p| p.1.baseline = Fidelity::default(),
            |p| p.2.pass = false,
            |p| p.3.reasons.push("constructed".into()),
            |p| p.2.generated.kl = f64::NAN,
            |p| p.3.generated.positions += 1,
        ];
        for (i, edit) in unproven.into_iter().enumerate() {
            let mut p = parts();
            edit(&mut p);
            assert_eq!(outcome(&p).0, Outcome::Unproven, "unproven case {i}: {:?}", outcome(&p).1);
        }
        // Doubt comes first, and the known failures are still listed.
        let mut p = parts();
        p.0.top1_upper95 = f64::NAN;
        p.0.absolute_pass = false;
        let (result, reasons) = outcome(&p);
        assert_eq!(result, Outcome::Unproven);
        assert!(reasons.iter().any(|r| r == "absolute_pass is false"), "{reasons:?}");
    }

    #[test]
    fn minimax_keeps_its_existing_policy() {
        let (mut a, mut b) = block_c_pair();
        for r in [&mut a, &mut b] {
            r.family = Some("minimax_m3".into());
            gen_rows(r).for_each(|p| p.top3_contained = false);
        }
        let e = evidence(&a, &b).unwrap();
        assert_eq!((e.outcome, e.block_c.check, e.block_c.tripped, e.block_c.difference),
            (Outcome::ComparisonPassed, BlockCCheck::SkippedByPolicy, false, Some(0.5)));
        assert_eq!(e.block_c.candidate.rows_by_role, BTreeMap::from([("ctx".to_owned(), 2)]));
        let mut failed = a.clone();
        gen_rows(&mut failed).for_each(|p| p.kl = 0.03);
        let e = evidence(&failed, &b).unwrap();
        assert_eq!(e.outcome, Outcome::Failed);
        assert_eq!(e.outcome_reasons, ["the KL upper bound is not below its margin"]);
        // It still needs two windows.
        for r in [&mut a, &mut b] {
            r.score = Fidelity::from_records(std::mem::take(&mut r.score.records).into_iter()
                .filter(|p| p.window == "a00").collect());
        }
        assert_eq!(evidence(&a, &b).unwrap().outcome, Outcome::Failed);
    }

    #[test]
    fn comparison_pass_and_text_match_the_original_rule() {
        let edits: [fn(&mut Run); 6] = [|_| {}, |r| block_c_nll(r, 1.0),
            |r| gen_rows(r).next().unwrap().agree = false, |r| gen_rows(r).for_each(|p| p.kl = 0.03),
            |r| gen_rows(r).for_each(|p| p.kl = 0.1), |r| gen_rows(r).for_each(|p| p.top3_contained = false)];
        let mut passed = 0;
        for (i, edit) in edits.into_iter().enumerate() {
            let mut a = run();
            edit(&mut a);
            let c = compare_pair(&a, &run()).unwrap();
            // Written out again on purpose: it fails if the shared rule changes.
            assert_eq!(c.pass, c.windows >= 2 && c.absolute_pass && c.tripwires.is_empty()
                && c.top1_upper95 < c.top1_margin && c.kl_upper95 < c.kl_margin, "rule case {i}");
            passed += usize::from(c.pass);
        }
        assert_eq!(passed, 1);
        let (mut a, mut b) = block_c_pair();
        for r in [&mut a, &mut b] {
            r.score = Fidelity::from_records(std::mem::take(&mut r.score.records).into_iter()
                .filter(|p| p.block == "C" || p.window == "a00").collect());
        }
        assert_eq!(compare_pair(&a, &b).unwrap().tripwires,
            [BLOCK_C_TEXT, "insufficient windows for clustered uncertainty"]);
    }

    /// The source rule relies on this code. If it moves, recheck the rule as well as this test.
    #[test]
    fn run_with_still_sets_the_source_fields_this_report_checks() {
        let source: String = include_str!("fidelity_cli.rs").split("mod tests {").next().unwrap()
            .split_whitespace().collect::<Vec<_>>().join(" ");
        for code in ["if dataset_identity.is_some() { crate::fidelity_rows::score_compact(",
            "kl_kind: if dataset_identity.as_ref().is_some_and(|d| d[\"qualification\"] == \"reference\") { \
             \"reference-top1024-plus-tail\" }",
            "else if dataset_identity.is_some() { \"qualified-top1024-plus-tail\" }",
            "dataset: dataset_identity.clone()", "floor_top1: reference.expect.top1_min",
            "tripwire_expect: reference.expect.tripwires.clone()"] {
            assert!(source.contains(code), "run_with changed: {code}");
        }
    }

    #[test]
    fn summary_says_what_the_report_says_and_never_overclaims() {
        let clean = || (run(), run());
        let high_nll = || { let (mut a, b) = clean(); gen_rows(&mut a).for_each(|p| p.nll = 0.75); (a, b) };
        let kl = || { let (mut a, b) = block_c_pair(); gen_rows(&mut a).for_each(|p| p.kl = 0.03); (a, b) };
        let block_c_and_nll = || { let (mut a, b) = block_c_pair(); gen_rows(&mut a).for_each(|p| p.nll = 0.75); (a, b) };
        for (mut a, b) in [clean(), high_nll(), block_c_pair(), kl(), block_c_and_nll()] {
            a.arm = "approved, safe and qualified".into();
            let e = evidence(&a, &b).unwrap();
            let json = serde_json::to_value(&e).unwrap();
            let summary = e.summary().unwrap();
            let first = summary.lines().next().unwrap();
            assert_eq!(json["headline"], first);
            assert_eq!(first.starts_with("CHECKS NOT MET"), !e.report_checks_met);
            for text in [json["scope"].as_str().unwrap(), json["outcome"].as_str().unwrap(),
                "not proof that the record qualifies", "a missing report is not a pass",
                "Without producer proof, the record is unproven", "otherwise the record is unproven",
                "Producer provenance: not_checked_by_this_report", "derived Standard (required, separate)",
                &format!("difference {} (limit 0.005)", e.generated_nll.difference),
                &format!("nll_within_limit {}", e.generated_nll.nll_within_limit)] {
                assert!(summary.contains(text), "missing {text}: {summary}");
            }
            // Only a proven block C failure is called not settled, never missing producer proof.
            assert_eq!(summary.contains("not settled") || summary.contains("not_settled"),
                e.outcome == Outcome::BlockCOnlyNotSettled, "{summary}");
            for reason in &e.outcome_reasons { assert!(summary.contains(reason)); }
            for item in NOT_CHECKED { assert!(summary.contains(item)); }
            for word in ["qualified", "approved", "safe"] {
                assert!(!summary.to_lowercase().contains(word), "{word}: {summary}");
            }
        }
        for outcome in [Outcome::ComparisonPassed, Outcome::BlockCOnlyNotSettled, Outcome::Failed, Outcome::Unproven] {
            for within in [true, false] {
                let met = outcome == Outcome::ComparisonPassed && within;
                assert_eq!(headline(outcome, within).starts_with("CHECKS NOT MET"), !met);
            }
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_file_is_read_once_and_those_bytes_are_hashed() {
        use std::os::fd::AsRawFd;
        let bytes = serde_json::to_vec(&run()).unwrap();
        // The pipe holds it all, and a second read would get nothing.
        assert!(bytes.len() < 60_000);
        let (reader, mut writer) = std::io::pipe().unwrap();
        writer.write_all(&bytes).unwrap();
        drop(writer);
        let loaded = load(Path::new(&format!("/proc/self/fd/{}", reader.as_raw_fd())), "decode").unwrap();
        assert_eq!(loaded.sha256, format!("{:x}", Sha256::digest(&bytes)));
        assert_eq!(loaded.run.score, run().score);
    }
}
