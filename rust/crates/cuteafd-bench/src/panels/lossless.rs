//! Lossless speculation over a fixed prompt set: every case sends the baseline
//! check's cold probes (drafts on, then drafts off, 128 greedy tokens, rows
//! recorded with their top two) and passes only when the generated ids and
//! every recorded row hash are identical. No tie tolerance: a near-tie flip or
//! a row that differs without a flip fails, so a lucky prompt cannot pass the
//! gate. Fixed nonces make every failure replayable, and each case keeps its
//! probe pair in the pass's `evidence` (report.json only, never rendered).
//!
//! Prompts that arrive together share a prefill step, and the step's size may
//! change the last bits of a prefill (packed prefill is not batch-invariant).
//! When a case's arms already part in the prefill's own row and were prefilled
//! in steps of other sizes, the pair says nothing about speculation: its wave
//! runs again, at most [`REPEATS`] times, and a case that never becomes
//! comparable leaves the gate `incomplete`, not passed.
use super::common::{plain, table};
use super::{Ctx, Panel, Rates};
use crate::baseline::{honoured, probe_of, top_two_margin, RowNoise};
use crate::report::ServerInfo;
use anyhow::{Context, Result};
use cuteafd_api::openai::probe::{ProbeRecord, ProbeSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Greedy tokens per probe, as the baseline's single check.
pub const TOKENS: u64 = 128;
/// The versioned default set shipped with this build.
pub const DEFAULT_NAME: &str = "spec-lossless-set-v1";
const DEFAULT: &str = include_str!("../../../../../scripts/bench/fixtures/spec-lossless-set-v1.json");
const MAX_CASES: usize = 64;
/// How often a wave runs again for a case whose arms were prefilled in steps of other sizes.
const REPEATS: usize = 2;
/// Most cases in flight at once per arm.
pub const MAX_CONCURRENCY: usize = 64;
const MAX_PROMPT_BYTES: usize = 32 * 1024;
const MAX_NONCE_CHARS: usize = 128;

/// Optional cache-restore qualification; the default preserves cold probe pairs.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    #[serde(default)]
    pub warm: bool,
}

impl Options {
    pub fn parse(value: &Value) -> Result<Self> { Ok(serde_json::from_value(value.clone())?) }
}

/// One case: the request text is `[{nonce}] {prompt}`, the baseline's form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub prompt: String,
    /// The full nonce string, e.g. `7ec2b2071ff95934-0000000026` for a seeded run's 27th request.
    pub nonce: String,
    /// Where the case came from (a run that failed on it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Rebuilt from a seed rather than a stored prompt, until a run reproduces it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reconstructed: bool,
}

impl Case {
    pub fn text(&self) -> String {
        format!("[{}] {}", self.nonce, self.prompt)
    }
}

/// A validated set and where it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseSet {
    /// `spec-lossless-set-v1`, or the file name a run was given.
    pub name: String,
    /// SHA-256 of the canonical case list: which exact set ran.
    pub sha256: String,
    pub cases: Vec<Case>,
}

impl CaseSet {
    pub fn new(name: &str, cases: Vec<Case>) -> Result<Self, String> {
        validate(&cases)?;
        use sha2::{Digest, Sha256};
        let canonical = serde_json::to_vec(&cases).map_err(|e| e.to_string())?;
        let sha256 = Sha256::digest(canonical).iter().map(|b| format!("{b:02x}")).collect();
        Ok(Self { name: name.into(), sha256, cases })
    }

    /// Parses and validates a set file's JSON (`[{id, prompt, nonce}]`).
    pub fn parse(name: &str, text: &str) -> Result<Self, String> {
        let cases: Vec<Case> = serde_json::from_str(text).map_err(|e| format!("{name}: {e}"))?;
        Self::new(name, cases).map_err(|e| format!("{name}: {e}"))
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "custom".into());
        Self::parse(&name, &text).map_err(anyhow::Error::msg)
    }

    pub fn default_set() -> Self {
        Self::parse(DEFAULT_NAME, DEFAULT).expect("the shipped lossless set is valid")
    }
}

fn warm_set(set: &CaseSet, retention: u64, mut count: impl FnMut(&str) -> Result<u64>) -> Result<CaseSet> {
    let minimum = retention.checked_mul(2).context("warm retention minimum overflow")?.max(1024);
    let mut cases = Vec::with_capacity(set.cases.len());
    for case in &set.cases {
        let mut rows = minimum as usize;
        let padded = loop {
            let mut padded = case.clone();
            padded.prompt = format!("Reference context:\n{}\n\nTask:\n{}", crate::text::corpus(73, rows), case.prompt);
            anyhow::ensure!(padded.prompt.len() <= MAX_PROMPT_BYTES, "{}: warm prompt exceeds set byte limit", case.id);
            if count(&padded.text())? >= minimum { break padded; }
            rows = rows.checked_mul(2).context("warm prompt extent overflow")?;
        };
        cases.push(padded);
    }
    CaseSet::new(&format!("{}-warm", set.name), cases).map_err(anyhow::Error::msg)
}

/// A set as a client sends it with a run (`cuteafd bench --lossless-set FILE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetRequest {
    pub name: String,
    pub cases: Vec<Case>,
}

impl SetRequest {
    pub fn of(set: &CaseSet) -> Self {
        Self { name: set.name.clone(), cases: set.cases.clone() }
    }

    pub fn validated(self) -> Result<CaseSet, String> {
        if self.name.is_empty() || self.name.len() > 128 || self.name.chars().any(char::is_control) {
            return Err("set name must be 1-128 printable characters".into());
        }
        CaseSet::new(&self.name, self.cases)
    }
}

fn validate(cases: &[Case]) -> Result<(), String> {
    if cases.is_empty() || cases.len() > MAX_CASES {
        return Err(format!("a set holds 1 to {MAX_CASES} cases, not {}", cases.len()));
    }
    let mut ids = std::collections::HashSet::new();
    for case in cases {
        if case.id.is_empty() || case.id.len() > 64
            || !case.id.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
            return Err(format!("case id {:?} must be 1-64 of [A-Za-z0-9._-]", case.id));
        }
        if !ids.insert(case.id.as_str()) {
            return Err(format!("duplicate case id {}", case.id));
        }
        if case.prompt.trim().is_empty() || case.prompt.len() > MAX_PROMPT_BYTES {
            return Err(format!("{}: prompt must be non-empty and at most {MAX_PROMPT_BYTES} bytes", case.id));
        }
        if case.nonce.is_empty() || case.nonce.chars().count() > MAX_NONCE_CHARS
            || case.nonce.chars().any(|c| c.is_control() || c == '[' || c == ']') {
            return Err(format!("{}: nonce must be 1-{MAX_NONCE_CHARS} characters without brackets or control \
                characters", case.id));
        }
    }
    Ok(())
}

/// Opt-in full-vocabulary row dumps: selected cases, both arms, rows predicting
/// generated tokens `start..=end`. Written under the server's
/// `CUTEAFD_PROBE_DUMP_ROOT` (launch key `PROBE_DUMP_ROOT`) in a new
/// `spec-lossless-rows-<id>/<case>/{on,off}` leaf per probe, beside a
/// `manifest.json` naming each arm's positions and row hashes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowDump {
    pub cases: Vec<String>,
    /// First and last generated-token offset dumped (inclusive).
    pub start: usize,
    pub end: usize,
}

impl RowDump {
    pub fn validate(&self, set: &CaseSet) -> Result<(), String> {
        if self.cases.is_empty() || self.cases.len() > MAX_CASES {
            return Err(format!("row dumps name 1 to {MAX_CASES} cases"));
        }
        let mut seen = std::collections::HashSet::new();
        for id in &self.cases {
            if !seen.insert(id.as_str()) || !set.cases.iter().any(|c| &c.id == id) {
                return Err(format!("row dump case {id:?} is duplicated or not in set {}", set.name));
            }
        }
        if self.start > self.end || self.end >= TOKENS as usize {
            return Err(format!("row dump window {}-{} must lie within generated tokens 0-{}", self.start, self.end,
                TOKENS - 1));
        }
        Ok(())
    }

    /// `CASE[,CASE...]:START-END`, e.g. `code-1,code-2:45-64`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let bad = || format!("{text:?}: expected CASE[,CASE...]:START-END, e.g. code-1,code-2:45-64");
        let (cases, window) = text.rsplit_once(':').ok_or_else(bad)?;
        let (start, end) = window.split_once('-').ok_or_else(bad)?;
        let cases: Vec<String> = cases.split(',').map(|c| c.trim().to_string()).collect();
        if cases.iter().any(String::is_empty) { return Err(bad()); }
        Ok(Self { cases, start: start.trim().parse().map_err(|_| bad())?, end: end.trim().parse().map_err(|_| bad())? })
    }

    /// The dump's root on the serving host.
    pub fn root() -> Result<std::path::PathBuf, String> {
        std::env::var_os("CUTEAFD_PROBE_DUMP_ROOT").filter(|r| !r.is_empty()).map(std::path::PathBuf::from)
            .ok_or_else(|| "lossless row dumps need the server launched with PROBE_DUMP_ROOT".into())
    }
}

/// One dumped arm's manifest entry: its leaf, position range and the hashes of the rows it holds.
fn dumped_arm(leaf: &str, record: &ProbeRecord, dump: &RowDump) -> Value {
    let prompt = record.prompt_ids.len();
    let rows: Vec<Value> = record.rows.iter().filter(|r| r.position >= prompt
        && (dump.start..=dump.end).contains(&(r.position - prompt))).map(|r| json!({"position": r.position,
            "offset": r.position - prompt, "hash": r.hash, "token": record.generated.get(r.position - prompt)}))
        .collect();
    json!({"dir": leaf, "positions": [prompt + dump.start, prompt + dump.end], "offsets": [dump.start, dump.end],
        "rows": rows, "error": record.error})
}

/// One case's verdict from its drafts-on and drafts-off records.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Verdict {
    pub id: String,
    pub pass: bool,
    pub tokens: usize,
    /// Generated tokens identical from the start.
    pub identical_prefix: usize,
    /// Generated index of the first differing token, when the ids differ.
    pub first_token_divergence: Option<usize>,
    /// `[drafts on, drafts off]` token ids there.
    pub divergent_tokens: Option<[Option<u32>; 2]>,
    pub rows_compared: usize,
    pub rows_differ: usize,
    /// Generated index of the first row whose hash differs.
    pub first_row_divergence: Option<usize>,
    /// Top-two margins (nats) of the row at the first divergence (token, else row), drafts off and on.
    pub margin_off: Option<f64>,
    pub margin_on: Option<f64>,
    pub prefix_rows_compared: usize,
    pub prefix_rows_identical: usize,
    pub prefix_noise_max: f64,
    pub prefix_noise_median: f64,
    pub reason: String,
    /// `[drafts on, drafts off]` rows of the prefill steps, when they make this failing pair not comparable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomparable_steps: Option<[Vec<usize>; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_identical: Option<bool>,
}

impl Verdict {
    /// A failure that speculation has to answer for.
    fn failed(&self) -> bool { !self.pass && self.incomparable_steps.is_none() }

    /// Takes the verdict of a repeat. A failure stands whatever a repeat says, and so does a pass unless the repeat
    /// fails.
    fn superseded_by(&self, repeat: &Self) -> bool { !self.failed() && (repeat.failed() || !self.pass) }

    /// Fails a pair whose arms did not run as asked, whatever its rows and packing say.
    fn require_asked(&mut self, on: &ProbeRecord, off: &ProbeRecord, warm: bool) {
        if !self.failed() && !(on.cold == !warm && off.cold && off.no_speculation && !on.no_speculation) {
            self.pass = false;
            self.incomparable_steps = None;
            self.reason = "the engine did not honour cold / drafts-off as asked".into();
        }
    }

    fn label(&self) -> &'static str {
        if self.pass { "lossless" } else if self.failed() { "FAIL" } else { "not comparable" }
    }
}

/// What keeps a record from being judged: an error while it was recorded, or not exactly one row per generated token,
/// in order from the end of the prompt.
fn broken(record: &ProbeRecord) -> Option<String> {
    if let Some(error) = &record.error { return Some(format!("recording failed: {error}")); }
    if record.generated.is_empty() { return Some("nothing generated".into()); }
    let start = record.prompt_ids.len();
    let expected = start..start + record.generated.len();
    if record.rows.iter().map(|r| r.position).eq(expected.clone()) { return None; }
    let count = |position: usize| record.rows.iter().filter(|r| r.position == position).count();
    let of = |what: &str, wanted: fn(usize) -> bool| {
        let tokens: Vec<usize> = expected.clone().filter(|&p| wanted(count(p))).map(|p| p - start).collect();
        tokens.first().map(|first| format!("{what} for {} of {} tokens, first token {first}", tokens.len(), record.generated.len()))
    };
    Some(of("no row", |n| n == 0).or_else(|| of("more than one row", |n| n > 1))
        .unwrap_or_else(|| "rows out of order or beyond the answer".into()))
}

/// What keeps a pair from being judged. Such a pair fails, whatever its rows say.
fn broken_pair(on: &ProbeRecord, off: &ProbeRecord) -> Option<String> {
    let mut why: Vec<String> = [("on", on), ("off", off)].into_iter()
        .filter_map(|(arm, record)| broken(record).map(|why| format!("drafts {arm}: {why}"))).collect();
    if on.prompt_ids != off.prompt_ids { why.push("the two arms ran different prompts".into()); }
    (!why.is_empty()).then(|| why.join("; "))
}

/// The steps of a pair that parts because of its prefill: the row the prefill itself computed differs, and the
/// engine reports steps of other sizes for the two arms.
fn incomparable_steps(on: &ProbeRecord, off: &ProbeRecord, first_row: Option<usize>) -> Option<[Vec<usize>; 2]> {
    let steps = [&on.prefill_steps, &off.prefill_steps];
    (first_row == Some(0) && broken_pair(on, off).is_none() && steps.iter().all(|steps| !steps.is_empty()) && steps[0] != steps[1])
        .then(|| steps.map(Clone::clone))
}

/// Strict lossless judgment: two whole records of one prompt with equal ids and
/// every hash equal. Nothing is excused as a tie.
pub fn judge(id: &str, on: &ProbeRecord, off: &ProbeRecord) -> Verdict {
    let start = off.prompt_ids.len();
    let (a, b) = (&on.generated, &off.generated);
    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let ids_equal = a == b;
    let mut compared = 0;
    let mut differ = Vec::new();
    for row in &off.rows {
        if let Some(other) = on.rows.iter().find(|r| r.position == row.position) {
            compared += 1;
            if other.hash != row.hash {
                differ.push(row.position);
            }
        }
    }
    let first_row = differ.iter().min().map(|p| p.saturating_sub(start));
    let first_token = (!ids_equal).then_some(same);
    // Margins and noise where the runs first part: the flip, else the first differing row.
    let at = first_token.or(first_row);
    let noise = RowNoise::between(on, off, start + at.unwrap_or(b.len()));
    let (margin_off, margin_on) = match at {
        Some(at) => (top_two_margin(off, start + at), top_two_margin(on, start + at)),
        None => (None, None),
    };
    let broken = broken_pair(on, off);
    let pass = ids_equal && differ.is_empty() && broken.is_none();
    let margin = margin_off.or(margin_on).map(|m| format!(", top-two margin {m:.4} nats")).unwrap_or_default();
    let reason = if pass {
        format!("{} tokens and {compared} rows identical", b.len())
    } else if let Some(broken) = broken {
        broken
    } else if let Some(at) = first_token {
        format!("token {at} differs ({:?} on vs {:?} off){margin}{}", a.get(at), b.get(at), noise.describe())
    } else {
        format!("ids identical, but {} of {compared} rows differ from token {}{margin}{}", differ.len(),
            first_row.unwrap_or_default(), noise.describe())
    };
    let incomparable_steps = incomparable_steps(on, off, first_row);
    let reason = match &incomparable_steps {
        Some([on, off]) => format!("not comparable, prefilled in steps of {on:?} rows with drafts on and {off:?} off: {reason}"),
        None => reason,
    };
    Verdict { id: id.into(), pass, tokens: b.len(), identical_prefix: same, first_token_divergence: first_token,
        divergent_tokens: first_token.map(|at| [a.get(at).copied(), b.get(at).copied()]), rows_compared: compared,
        rows_differ: differ.len(), first_row_divergence: first_row, margin_off, margin_on,
        prefix_rows_compared: noise.compared, prefix_rows_identical: noise.identical, prefix_noise_max: noise.max,
        prefix_noise_median: noise.median, reason, incomparable_steps, cached_tokens: None, output_identical: None }
}

/// The probe pair as kept evidence: ids, row hashes and top two per row.
pub(crate) fn evidence(configuration: &crate::report::Configuration, case: &Case, on: &ProbeRecord, off: &ProbeRecord) -> Value {
    let record = |r: &ProbeRecord| {
        let mut value = json!({"engine": r.engine, "cold": r.cold, "no_speculation": r.no_speculation,
            "generated": r.generated, "rows": r.rows.iter().map(|row| json!({"position": row.position, "hash": row.hash,
                "top": row.top})).collect::<Vec<_>>()});
        if !r.prefill_steps.is_empty() { value["prefill_steps"] = json!(r.prefill_steps); }
        value
    };
    crate::request::thinking_off(configuration, json!({"nonce": case.nonce, "text": case.text(), "max_tokens": TOKENS, "thinking": "disabled", "temperature": 0,
        "prompt_ids": off.prompt_ids, "on": record(on), "off": record(off)}))
}

/// The pass record from the verdicts (`k/N`, a gate status and a table).
pub fn aggregate(set: &CaseSet, speculator: &str, verdicts: &[Verdict], evidence: serde_json::Map<String, Value>) -> Value {
    let passed = verdicts.iter().filter(|v| v.pass).count();
    let total = set.cases.len();
    let complete = verdicts.len() == total;
    let gate = if complete && passed == total { "pass" }
        else if complete && !verdicts.iter().any(Verdict::failed) { "incomplete" }
        else { "fail" };
    let failing: Vec<String> = verdicts.iter().filter(|v| !v.pass).map(|v| format!("{}: {}", v.id, v.reason)).collect();
    let summary = if gate == "pass" {
        format!("{speculator}: {passed}/{total} cases lossless (ids and row hashes identical)")
    } else if failing.is_empty() {
        format!("{speculator}: {passed}/{total} cases ran")
    } else {
        let incomplete = if gate == "incomplete" { ", incomplete" } else { "" };
        format!("{speculator}: {passed}/{total} lossless{incomplete}; {}", failing.join("; "))
    };
    let cases: std::collections::HashMap<&str, &Case> = set.cases.iter().map(|c| (c.id.as_str(), c)).collect();
    let rows: Vec<Value> = verdicts.iter().map(|v| {
        let mut row = serde_json::to_value(v).unwrap_or_default();
        row["name"] = json!(v.id);
        if let Some(case) = cases.get(v.id.as_str()) {
            row["nonce"] = json!(case.nonce);
            if case.reconstructed {
                row["reconstructed"] = json!(true);
            }
            if let Some(source) = &case.source {
                row["source"] = json!(source);
            }
        }
        row
    }).collect();
    let table_rows = verdicts.iter().map(|v| vec![json!(v.id), json!(v.label()),
        json!(v.first_token_divergence), json!(v.first_row_divergence), json!(v.margin_off.or(v.margin_on)),
        json!(format!("{}/{}", v.prefix_rows_identical, v.prefix_rows_compared)), json!(v.prefix_noise_max),
        json!(v.reason)]).collect();
    json!({"gate": gate, "summary": summary, "passed": passed, "total": total, "speculator": speculator,
        "set": {"name": set.name, "sha256": set.sha256, "cases": total}, "rows": rows,
        "table": table(&["case", "result", "first token", "first row", "margin", "prefix rows identical",
            "prefix noise max", "detail"], table_rows),
        "evidence": evidence})
}

pub struct LosslessSet;
pub static LOSSLESS_SET: LosslessSet = LosslessSet;

impl Panel for LosslessSet {
    fn id(&self) -> &'static str { "spec_lossless_set" }
    fn title(&self) -> &'static str { "Lossless speculation set" }
    fn description(&self) -> &'static str {
        "Speculation lossless over a fixed prompt set (default spec-lossless-set-v1): cold drafts-on vs drafts-off, \
         128 greedy tokens per case; passes only with identical token ids and row hashes in every case."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        let cases = CaseSet::default_set().cases.len() as f64;
        cases * 2.0 * rates.seconds(80.0, TOKENS as f64)
    }
    fn unavailable(&self, info: &ServerInfo) -> Option<String> {
        info.configuration.speculator.is_none().then(|| "no speculator: nothing to check".into())
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let root = ctx.lossless_dump.map(|_| RowDump::root().map_err(anyhow::Error::msg)).transpose()?;
        run_cases(ctx, ctx.lossless_dump.zip(root.as_deref()))
    }
}

fn run_cases(ctx: &Ctx<'_>, dump: Option<(&RowDump, &std::path::Path)>) -> Result<Value> {
    let default;
    let set = match ctx.lossless_set {
        Some(set) => set,
        None => { default = CaseSet::default_set(); &default }
    };
    let warm = ctx.panel_config.map(Options::parse).transpose()?.unwrap_or_default().warm;
    let retention = ctx.info.setting("host-cache-min-tokens").map(str::parse::<u64>).transpose()?
        .unwrap_or(u64::from(cuteafd_core::prefix::DEFAULT_HOST_CACHE_MIN_TOKENS));
    let padded;
    let set = if warm {
        padded = warm_set(set, retention, |text| ctx.client.count_chat_tokens(&plain(ctx.client, text, TOKENS)))?;
        &padded
    } else { set };
    let speculator = ctx.info.configuration.speculator.clone().unwrap_or_default();
    let spec = |off: bool| ProbeSpec { cold: off || !warm, no_speculation: off, pair_exempt: true, record_rows: TOKENS as usize, top_k: 2,
        ..ProbeSpec::default() };
    // A new run directory: the probes' leaves are exclusive and never overwrite an earlier run.
    let run_dir = dump.map(|(_, root)| -> Result<std::path::PathBuf> {
        let dir = root.join(format!("spec-lossless-rows-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        Ok(dir)
    }).transpose()?;
    let n = ctx.lossless_concurrency.max(1);
    let arm_spec = |case: &Case, off: bool| {
        let mut spec = spec(off);
        if let (Some((d, _)), Some(dir)) = (dump.filter(|(d, _)| d.cases.contains(&case.id)), &run_dir) {
            spec.dump_rows = Some(dir.join(&case.id).join(if off { "off" } else { "on" }));
            spec.dump_window = Some([d.start, d.end]);
        }
        spec
    };
    // All drafts-on requests in waves of `n`, then all drafts-off ones: the arms never overlap.
    let total = set.cases.len();
    let mut waves = Vec::new();
    let mut arms: [Vec<Option<crate::client::Chat>>; 2] = [vec![None; total], vec![None; total]];
    // N = 1 keeps today's order (each case's on then off); N > 1 runs the arms apart.
    let mut schedule: Vec<(bool, std::ops::Range<usize>)> = Vec::new();
    if n == 1 {
        schedule.extend((0..total).flat_map(|i| [(false, i..i + 1), (true, i..i + 1)]));
    } else {
        for off in [false, true] {
            schedule.extend((0..total).step_by(n).map(|i| (off, i..(i + n).min(total))));
        }
    }
    let steps = schedule.len();
    let mut run_wave = |w: usize, off: bool, range: std::ops::Range<usize>, repeat: usize| -> Result<Vec<crate::client::Chat>> {
        let label = if off { "off" } else { "on" };
        let wave = &set.cases[range.clone()];
        let shown = format!("lossless {label} {}-{}/{total}", range.start + 1, range.end);
        if repeat == 0 { ctx.progress.step(w as f64 / steps as f64, shown) }
        else { ctx.progress.step(1.0, format!("{shown}, repeat {repeat}")) }
        let in_flight = std::sync::atomic::AtomicUsize::new(0);
        let max = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Result<crate::client::Chat>> = std::thread::scope(|scope| {
            let handles: Vec<_> = wave.iter().map(|case| {
                let (in_flight, max, spec) = (&in_flight, &max, arm_spec(case, off));
                scope.spawn(move || -> Result<crate::client::Chat> {
                    use std::sync::atomic::Ordering::SeqCst;
                    max.fetch_max(in_flight.fetch_add(1, SeqCst) + 1, SeqCst);
                    if warm && !off {
                        let prime = ctx.client.chat(plain(ctx.client, &case.text(), TOKENS), Some(ProbeSpec {
                            cold: false, pair_exempt: true, ..ProbeSpec::default()
                        })).with_context(|| format!("{} cache prime", case.id))?;
                        let record = probe_of(&prime)?;
                        anyhow::ensure!(honoured(record) && !record.cold && !record.no_speculation,
                            "{}: engine did not honour cache-eligible speculation-on priming", case.id);
                        anyhow::ensure!(record.prompt_ids.len() as u64 >= retention.saturating_mul(2).max(1024),
                            "{}: warm prompt did not exceed retention minimum", case.id);
                    }
                    let reply = ctx.client.chat(plain(ctx.client, &case.text(), TOKENS), Some(spec));
                    in_flight.fetch_sub(1, SeqCst);
                    let reply = reply.with_context(|| format!("{} drafts {label}", case.id))?;
                    probe_of(&reply)?;
                    Ok(reply)
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("request thread panicked")))).collect()
        });
        let records = results.into_iter().map(|result| {
            let record = result?;
            if !off {
                anyhow::ensure!(honoured(probe_of(&record)?), "this engine does not run benchmark probes");
            }
            Ok(record)
        }).collect::<Result<Vec<_>>>()?;
        let mut wave = json!({"arm": label, "wave": w, "cases": wave.len(),
            "max_in_flight": max.load(std::sync::atomic::Ordering::SeqCst)});
        if repeat > 0 { wave["repeat"] = json!(repeat); }
        waves.push(wave);
        Ok(records)
    };
    for (w, (off, range)) in schedule.into_iter().enumerate() {
        for (i, record) in range.clone().zip(run_wave(w, off, range, 0)?) { arms[off as usize][i] = Some(record); }
    }
    let verdict_of = |case: &Case, on_chat: &crate::client::Chat, off_chat: &crate::client::Chat| -> Result<Verdict> {
        let (on, off) = (probe_of(on_chat)?, probe_of(off_chat)?);
        let mut verdict = judge(&case.id, on, off);
        verdict.require_asked(on, off, warm);
        if warm {
            let error = broken_pair(on, off).map(|error| format!("; {error}")).unwrap_or_default();
            let identical = on_chat.content.as_bytes() == off_chat.content.as_bytes()
                && on_chat.reasoning.as_bytes() == off_chat.reasoning.as_bytes()
                && on_chat.tool_calls == off_chat.tool_calls;
            verdict.cached_tokens = Some(on.cached_tokens);
            verdict.output_identical = Some(identical);
            if on.cached_tokens < off.prompt_ids.len() {
                verdict.pass = false;
                verdict.incomparable_steps = None;
                verdict.reason = format!("full prompt restore not exercised: cached {} of {} prompt tokens{error}",
                    on.cached_tokens, off.prompt_ids.len());
            } else if !identical {
                verdict.pass = false;
                verdict.reason = format!("restored drafts-on output bytes differ from cold drafts-off; {}", verdict.reason);
            }
        }
        Ok(verdict)
    };
    let [on, off] = arms;
    let mut pairs = on.into_iter().zip(off).map(|(on, off)| Some([on?, off?])).collect::<Option<Vec<_>>>()
        .context("a lossless wave returned no record")?;
    let mut verdicts = set.cases.iter().zip(&pairs).map(|(case, [on, off])| verdict_of(case, on, off)).collect::<Result<Vec<_>>>()?;
    // What the repeats replaced. A row dump shows one attempt, whose leaves are never written twice, so it isn't repeated.
    let mut set_aside = Vec::new();
    for repeat in 1..=if dump.is_some() { 0 } else { REPEATS } {
        for start in (0..total).step_by(n) {
            let range = start..(start + n).min(total);
            if verdicts[range.clone()].iter().all(|v| v.incomparable_steps.is_none()) { continue; }
            let on = run_wave(start / n, false, range.clone(), repeat)?;
            let off = run_wave(start / n, true, range.clone(), repeat)?;
            for (i, pair) in range.zip(on.into_iter().zip(off)) {
                let pair = [pair.0, pair.1];
                let verdict = verdict_of(&set.cases[i], &pair[0], &pair[1])?;
                if !verdicts[i].superseded_by(&verdict) { continue; }
                if let Some(steps) = &verdicts[i].incomparable_steps {
                    set_aside.push(json!({"id": verdicts[i].id, "attempt": repeat, "prefill_steps": steps}));
                }
                (verdicts[i], pairs[i]) = (verdict, pair);
            }
        }
    }
    let mut dumped = Vec::new();
    let mut kept = serde_json::Map::new();
    for (i, (case, verdict)) in set.cases.iter().zip(&verdicts).enumerate() {
        let selected = dump.filter(|(d, _)| d.cases.contains(&case.id)).map(|(d, _)| d);
        let (on, off) = (probe_of(&pairs[i][0])?, probe_of(&pairs[i][1])?);
        if let (Some(d), Some(dir)) = (selected, &run_dir) {
            dumped.push(json!({"id": case.id, "nonce": case.nonce, "prompt_tokens": off.prompt_ids.len(),
                "first_token_divergence": verdict.first_token_divergence,
                "first_row_divergence": verdict.first_row_divergence,
                "on": dumped_arm(&format!("{}/on", case.id), on, d),
                "off": dumped_arm(&format!("{}/off", case.id), off, d)}));
            let manifest = json!({"set": {"name": set.name, "sha256": set.sha256}, "speculator": speculator,
                "window": {"start": d.start, "end": d.end}, "hash": "FNV-1a 64 of the raw f32 logits row",
                "cases": dumped});
            std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
        }
        kept.insert(case.id.clone(), evidence(&ctx.info.configuration, case, on, off));
        ctx.progress.partial(aggregate(set, &speculator, &verdicts[..=i], serde_json::Map::new()));
    }
    let mut value = aggregate(set, &speculator, &verdicts, kept);
    if warm {
        value["warm"] = json!(true);
        value["table"]["columns"].as_array_mut().unwrap().extend([json!("cached tokens"), json!("identical prefix"), json!("output identical")]);
        for (row, verdict) in value["table"]["rows"].as_array_mut().unwrap().iter_mut().zip(&verdicts) {
            row.as_array_mut().unwrap().extend([json!(verdict.cached_tokens), json!(verdict.identical_prefix), json!(verdict.output_identical)]);
        }
    }
    if !set_aside.is_empty() { value["set_aside"] = json!(set_aside); }
    if n > 1 {
        value["concurrency"] = json!({"n": n, "waves": waves});
    }
    if let Some(dir) = run_dir {
        value["row_dump"] = json!({"dir": dir, "manifest": dir.join("manifest.json")});
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_api::openai::probe::ProbeRow;

    fn record(generated: &[u32], hashes: &[&str], no_speculation: bool) -> ProbeRecord {
        ProbeRecord { engine: Some("test".into()), prompt_ids: vec![9; 10], cold: true, no_speculation,
            generated: generated.to_vec(),
            rows: hashes.iter().enumerate().map(|(i, hash)| ProbeRow { position: 10 + i, hash: (*hash).into(),
                top: vec![(generated.get(i).copied().unwrap_or(0), -0.1), (99, -0.4 - i as f32 * 0.1)],
                ..ProbeRow::default() }).collect(),
            ..ProbeRecord::default() }
    }

    fn set(n: usize) -> CaseSet {
        CaseSet::new("t", (0..n).map(|i| Case { id: format!("c{i}"), prompt: "p".into(), nonce: format!("n{i}"),
            source: None, reconstructed: false }).collect()).unwrap()
    }

    /// A CPU engine on loopback: claims each probe, records 128 rows over a 4-token vocabulary
    /// (drafts on differs from offset 50), and streams one SSE answer.
    fn fake_engine(requests: usize) -> (String, std::thread::JoinHandle<Vec<ProbeSpec>>) {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let worker = std::thread::spawn(move || (0..requests).map(|_| {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            let (mut id, mut length) = (String::new(), 0usize);
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" { break; }
                let lower = line.to_lowercase();
                if let Some(v) = lower.strip_prefix(&format!("{}:", cuteafd_api::openai::probe::HEADER)) { id = v.trim().into(); }
                if let Some(v) = lower.strip_prefix("content-length:") { length = v.trim().parse().unwrap(); }
            }
            reader.read_exact(&mut vec![0; length]).unwrap();
            let probe = cuteafd_api::openai::probe::registry().claim(&id).expect("registered probe");
            probe.admitted("fake", &[9; 10], 0);
            for i in 0..TOKENS as usize {
                let lift = if !probe.spec.no_speculation && i >= 50 { 1e-3 } else { 0.0 };
                probe.row(10 + i, &[2.0 + lift, 1.0, 0.5, i as f32 * 1e-3]);
                probe.token(0);
            }
            let event = json!({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]});
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                data: {event}\n\ndata: [DONE]\n\n").unwrap();
            probe.spec.clone()
        }).collect());
        (base, worker)
    }

    /// What goes wrong in an answer: a decode fault from row 50 on, or row 70 is missing (with an error or without) or recorded twice.
    #[derive(Clone, Copy, PartialEq)]
    enum Fault { Decode, Error, Missing, Twice }

    /// An engine whose prompts arrive in waves of `wave` and are prefilled together, except those `alone` names by
    /// attempt (0 the first run of a case) and arm; a prompt prefilled alone gets other bits in every row. `fault`
    /// plants one by case, attempt and arm.
    fn packing_engine(requests: usize, alone: impl Fn(&str, usize, bool) -> bool + Send + 'static,
        fault: impl Fn(&str, usize, bool) -> Option<Fault> + Send + 'static) -> (String, std::thread::JoinHandle<Vec<(String, bool)>>) {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            let mut seen: Vec<(String, bool)> = Vec::new();
            for _ in 0..requests {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let (mut id, mut length) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    let lower = line.to_lowercase();
                    if let Some(v) = lower.strip_prefix(&format!("{}:", cuteafd_api::openai::probe::HEADER)) { id = v.trim().into(); }
                    if let Some(v) = lower.strip_prefix("content-length:") { length = v.trim().parse().unwrap(); }
                }
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let text = body["messages"][0]["content"].as_str().unwrap();
                let case = text[2..text.find(']').unwrap()].to_string(); // "[n3] p"
                let probe = cuteafd_api::openai::probe::registry().claim(&id).expect("registered probe");
                let off = probe.spec.no_speculation;
                let attempt = seen.iter().filter(|(c, o)| *c == case && *o == off).count();
                let single = alone(&case, attempt, off);
                probe.admitted("fake", &[9; 10], 0);
                probe.prefill_step(if single { 10 } else { 30 });
                let fault = fault(&case, attempt, off);
                for i in 0..TOKENS as usize {
                    let lift = if single { 1e-2 } else { 0.0 } + if i >= 50 && fault == Some(Fault::Decode) { 1e-3 } else { 0.0 };
                    match fault {
                        Some(Fault::Error) if i == 70 => probe.fail("decode row: copy failed"),
                        Some(Fault::Missing) if i == 70 => {}
                        _ => probe.row(10 + i, &[2.0 + lift, 1.0]),
                    }
                    if fault == Some(Fault::Twice) && i == 70 { probe.row(10 + i, &[2.0 + lift, 1.0]); }
                    probe.token(0);
                }
                seen.push((case, off));
                let event = json!({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]});
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                    data: {event}\n\ndata: [DONE]\n\n").unwrap();
            }
            seen
        });
        (base, worker)
    }

    fn labels(value: &Value) -> Vec<&str> {
        value["table"]["rows"].as_array().unwrap().iter().map(|row| row[1].as_str().unwrap()).collect()
    }

    #[test]
    fn a_pair_prefilled_in_steps_of_other_sizes_is_repeated_and_then_judged() {
        let s = set(6);
        // Only wave 1 (c3 to c5) runs again, both arms.
        let (base, engine) = packing_engine(12 + 6, |case, attempt, off| case == "4" && attempt == 0 && off, |_, _, _| None);
        let value = run_against(&base, &s, None, 3);
        let seen = engine.join().unwrap();
        assert_eq!((value["gate"].as_str(), value["passed"].as_u64()), (Some("pass"), Some(6)), "{value}");
        let mut again: Vec<&(String, bool)> = seen[12..].iter().collect();
        again.sort_by_key(|(case, off)| (*off, case.clone()));
        assert_eq!(again.iter().map(|(case, off)| (case.as_str(), *off)).collect::<Vec<_>>(),
            [("3", false), ("4", false), ("5", false), ("3", true), ("4", true), ("5", true)]);
        assert_eq!(value["set_aside"], json!([{"id": "c4", "attempt": 1, "prefill_steps": [[30], [10]]}]));
        assert_eq!(value["concurrency"]["waves"][4]["repeat"], 1);
        assert_eq!(value["evidence"]["c4"]["off"]["prefill_steps"], json!([30]), "the evidence is the judged pair's");
    }

    #[test]
    fn a_case_that_never_becomes_comparable_leaves_the_gate_incomplete() {
        let s = set(3);
        let (base, engine) = packing_engine(6 * (1 + REPEATS), |case, _, off| case == "1" && off, |_, _, _| None);
        let value = run_against(&base, &s, None, 3);
        engine.join().unwrap();
        assert_eq!((value["gate"].as_str(), value["passed"].as_u64()), (Some("incomplete"), Some(2)), "{value}");
        assert_eq!(labels(&value), ["lossless", "not comparable", "lossless"]);
        let summary = value["summary"].as_str().unwrap();
        assert!(summary.starts_with("dflash: 2/3 lossless, incomplete; c1: not comparable, prefilled in steps of [30] rows \
            with drafts on and [10] off: "), "{summary}");
    }

    #[test]
    fn a_decode_fault_fails_at_once_whatever_the_packing() {
        let s = set(3);
        // With the same steps in both arms nothing is repeated.
        let (base, engine) = packing_engine(6, |_, _, _| false, |case, _, off| (case == "1" && !off).then_some(Fault::Decode));
        let value = run_against(&base, &s, None, 3);
        engine.join().unwrap();
        assert_eq!((value["gate"].as_str(), labels(&value)), (Some("fail"), vec!["lossless", "FAIL", "lossless"]), "{value}");
        assert_eq!(value["rows"][1]["first_row_divergence"], 50);
        // Repeating c0's wave clears no failure and may add one: c1 fails in the first run only, c2 in the repeat only.
        let (base, engine) = packing_engine(12, |case, attempt, off| case == "0" && attempt == 0 && off,
            |case, attempt, off| (!off && (case == "1" && attempt == 0 || case == "2" && attempt == 1)).then_some(Fault::Decode));
        let value = run_against(&base, &s, None, 3);
        engine.join().unwrap();
        assert_eq!((value["gate"].as_str(), labels(&value)), (Some("fail"), vec!["lossless", "FAIL", "FAIL"]), "{value}");
    }

    #[test]
    fn a_broken_record_fails_at_once_and_no_repeat_replaces_it() {
        let s = set(3);
        for (fault, why) in [(Fault::Error, "drafts on: recording failed: decode row: copy failed"),
            (Fault::Missing, "drafts on: no row for 1 of 128 tokens, first token 70")] {
            // c1 is packed differently and its drafts-on record breaks at row 70; a repeat would be clean. Nothing is repeated.
            let (base, engine) = packing_engine(6, |case, _, off| case == "1" && off, move |case, attempt, off|
                (!off && case == "1" && attempt == 0).then_some(fault));
            let value = run_against(&base, &s, None, 3);
            engine.join().unwrap();
            assert_eq!((value["gate"].as_str(), labels(&value)), (Some("fail"), vec!["lossless", "FAIL", "lossless"]), "{value}");
            assert_eq!(value["rows"][1]["first_row_divergence"], 0);
            assert!(value["set_aside"].is_null());
            assert_eq!(value["summary"], format!("dflash: 2/3 lossless; c1: {why}"));
            // It breaks in the first repeat: that ends the case, and the second repeat never runs.
            let (base, engine) = packing_engine(12, |case, _, off| case == "1" && off, move |case, attempt, off|
                (!off && case == "1" && attempt == 1).then_some(fault));
            let value = run_against(&base, &s, None, 3);
            engine.join().unwrap();
            assert_eq!((value["gate"].as_str(), labels(&value)), (Some("fail"), vec!["lossless", "FAIL", "lossless"]), "{value}");
        }
    }

    #[test]
    fn a_repeat_whose_arms_lack_or_double_the_same_row_does_not_pass() {
        let s = set(3);
        for (fault, why) in [(Fault::Missing, "no row"), (Fault::Twice, "more than one row")] {
            // c1 is packed differently at first; its repeat packs alike and has equal ids and hashes, but both arms break at row 70.
            let (base, engine) = packing_engine(12, |case, attempt, off| case == "1" && attempt == 0 && off,
                move |case, attempt, _| (case == "1" && attempt == 1).then_some(fault));
            let value = run_against(&base, &s, None, 3);
            engine.join().unwrap();
            assert_eq!((value["gate"].as_str(), labels(&value)), (Some("fail"), vec!["lossless", "FAIL", "lossless"]), "{value}");
            let why = format!("{why} for 1 of 128 tokens, first token 70");
            assert_eq!(value["summary"], format!("dflash: 2/3 lossless; c1: drafts on: {why}; drafts off: {why}"));
        }
    }

    #[test]
    fn only_a_pair_that_parts_in_the_prefills_own_row_is_not_comparable() {
        let with = |hashes: &[&str], steps: &[usize], off: bool| ProbeRecord { prefill_steps: steps.to_vec(),
            ..record(&[1, 2, 3], hashes, off) };
        let case = |on: (&[&str], &[usize]), off: (&[&str], &[usize])| judge("a", &with(on.0, on.1, false), &with(off.0, off.1, true));
        let (plain, moved, late) = (["x", "y", "z"], ["p", "q", "r"], ["x", "y", "r"]);
        for (on, off, failed, why) in [
            ((&moved, &[942][..]), (&plain, &[64][..]), false, "other steps and another prefill row"),
            ((&moved, &[64]), (&plain, &[64]), true, "the same steps"),
            ((&late, &[942]), (&plain, &[64]), true, "the prefill came out the same, so decode parted"),
            ((&moved, &[]), (&plain, &[]), true, "an engine that reports no steps"),
            ((&moved, &[942]), (&plain, &[]), true, "one arm without steps, such as a restored prompt"),
            ((&moved, &[4096, 39]), (&plain, &[4096, 100]), false, "another last step"),
        ] {
            let verdict = case((on.0, on.1), (off.0, off.1));
            assert!(!verdict.pass && verdict.failed() == failed, "{why}: {verdict:?}");
        }
        assert!(case((&plain, &[942]), (&plain, &[64])).pass, "identical rows pass whatever the packing");
        // Every way a record can be broken, on either arm of a pair that would otherwise pass or not be comparable.
        for (why, broken) in [("a recording error", (|r| r.error = Some("copy failed".into())) as fn(&mut ProbeRecord)),
            ("a missing last row", |r| { r.rows.pop(); }), ("a missing inner row", |r| { r.rows.remove(1); }),
            ("a row twice", |r| { let row = r.rows[1].clone(); r.rows.insert(1, row); }),
            ("another prompt", |r| r.prompt_ids[0] = 1), ("no tokens", |r| r.generated.clear())] {
            for (arm, hashes) in [(0, &moved), (1, &moved), (0, &plain), (1, &plain)] {
                let mut pair = [with(hashes, &[942], false), with(&plain, &[64], true)];
                assert!(!judge("a", &pair[0], &pair[1]).failed());
                broken(&mut pair[arm]);
                let verdict = judge("a", &pair[0], &pair[1]);
                assert!(verdict.failed(), "{why}, arm {arm}: {verdict:?}");
            }
        }
        // An arm that did not run as asked, in a pair packed differently.
        for unasked in [(|on, _| on.cold = false) as fn(&mut ProbeRecord, &mut ProbeRecord), |on, _| on.no_speculation = true,
            |_, off| off.cold = false, |_, off| off.no_speculation = false] {
            let (mut on, mut off) = (with(&moved, &[942], false), with(&plain, &[64], true));
            let mut verdict = judge("a", &on, &off);
            verdict.require_asked(&on, &off, false);
            assert!(!verdict.failed(), "as asked: {verdict:?}");
            unasked(&mut on, &mut off);
            verdict.require_asked(&on, &off, false);
            assert!(verdict.failed() && verdict.reason.contains("did not honour"), "{verdict:?}");
        }
        let mut failed = with(&plain, &[64], true);
        failed.error = Some("copy failed".into());
        let verdict = judge("a", &with(&plain, &[64], false), &failed);
        assert!(verdict.failed() && verdict.reason == "drafts off: recording failed: copy failed", "identical rows don't excuse it: {verdict:?}");
    }

    fn run_fake(set: &CaseSet, dump: Option<(&RowDump, &std::path::Path)>) -> (Value, Vec<ProbeSpec>) {
        let (base, engine) = fake_engine(set.cases.len() * 2);
        let value = run_against(&base, set, dump, 1);
        (value, engine.join().unwrap())
    }

    fn run_against(base: &str, set: &CaseSet, dump: Option<(&RowDump, &std::path::Path)>, concurrency: usize) -> Value {
        run_configured(base, set, dump, concurrency, None)
    }

    fn run_configured(base: &str, set: &CaseSet, dump: Option<(&RowDump, &std::path::Path)>, concurrency: usize,
        panel_config: Option<&Value>) -> Value {
        let mut client = crate::client::Client::new(base, None, std::sync::Arc::new(Default::default())).with_local_probes();
        client.model = "fake".into();
        let mut info = ServerInfo::default();
        info.configuration.speculator = Some("dflash".into());
        let progress = crate::panels::Progress::default();
        let context_load = crate::panels::context_load::Options::default();
        let ctx = Ctx { client: &client, info: &info, baseline: None, rates: Rates::default(), progress: &progress,
            pass: 1, history: &[], max_context: 8192, max_output: 4096, lossless_set: Some(set),
            lossless_dump: dump.map(|(d, _)| d), lossless_concurrency: concurrency, context_load: &context_load, panel_config };
        run_cases(&ctx, dump).unwrap()
    }

    /// One complete cold/warm case, preserving both request bodies and probe controls.
    fn restore_fixture(warm: bool, cached: usize, bad_output: bool, bad_row: bool) -> (Value, Vec<(Value, ProbeSpec)>) {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for index in 0..if warm { 4 } else { 2 } {
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let (mut id, mut length) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    let lower = line.to_lowercase();
                    if let Some(v) = lower.strip_prefix(&format!("{}:", cuteafd_api::openai::probe::HEADER)) { id = v.trim().into(); }
                    if let Some(v) = lower.strip_prefix("content-length:") { length = v.trim().parse().unwrap(); }
                }
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                if warm && index == 0 {
                    let reply = json!({"input_tokens":1024,"exact_token_count":true}).to_string();
                    write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
                    continue;
                }
                let probe = cuteafd_api::openai::probe::registry().claim(&id).unwrap();
                let prime = warm && index == 1;
                let measured = !probe.spec.no_speculation && !prime;
                let prompt_tokens = if warm { 1024 } else { 10 };
                probe.admitted("fake", &vec![9; prompt_tokens], if measured { cached } else { 0 });
                for row in 0..TOKENS as usize {
                    let lift = if measured && bad_row && row == 7 { 0.5 } else { 0.0 };
                    probe.row(prompt_tokens + row, &[2.0 + lift, 1.0]);
                    probe.token(0);
                }
                // Prime intentionally differs: only the off arm is the oracle.
                let text = if prime { "prime only" } else if measured && bad_output { "wrong" } else { "answer" };
                let event = json!({"choices":[{"delta":{"content":text},"finish_reason":"stop"}]});
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                    data: {event}\n\ndata: [DONE]\n\n").unwrap();
                seen.push((body, probe.spec.clone()));
            }
            seen
        });
        let config = json!({"warm":warm});
        let value = run_configured(&base, &set(1), None, 1, warm.then_some(&config));
        (value, worker.join().unwrap())
    }

    #[test]
    fn warm_restores_after_cache_eligible_speculating_prime_and_compares_off_arm() {
        let (value, seen) = restore_fixture(true, 1024, false, false);
        assert_eq!(value["gate"], "pass", "{value}");
        assert_eq!(value["warm"], true);
        assert_eq!(seen.len(), 3);
        assert_eq!(seen.iter().map(|(_, s)| (s.cold, s.no_speculation)).collect::<Vec<_>>(),
            [(false, false), (false, false), (true, true)]);
        assert!(seen.windows(2).all(|w| w[0].0 == w[1].0), "prime and both arms use identical bodies");
        assert_eq!(value["rows"][0]["cached_tokens"], 1024);
        assert_eq!(value["rows"][0]["identical_prefix"], TOKENS);
        assert_eq!(value["rows"][0]["output_identical"], true);
        assert!(value["rows"][0]["first_row_divergence"].is_null());
        assert_eq!(value["evidence"]["c0"]["on"]["cold"], false);
        assert_eq!(value["evidence"]["c0"]["off"]["no_speculation"], true);
    }

    #[test]
    fn warm_prompts_are_deterministic_and_exceed_retention_before_requests() {
        let retention = u64::from(cuteafd_core::prefix::DEFAULT_HOST_CACHE_MIN_TOKENS);
        let count = |text: &str| Ok(text.split_whitespace().count() as u64);
        let first = warm_set(&set(2), retention, count).unwrap();
        let second = warm_set(&set(2), retention, count).unwrap();
        assert_eq!(first, second);
        for case in &first.cases {
            assert!(count(&case.text()).unwrap() >= (retention * 2).max(1024));
            assert!(case.prompt.ends_with("Task:\np"));
        }
        assert_ne!(first.sha256, set(2).sha256);
    }

    #[test]
    fn warm_partial_prompt_restore_fails() {
        let (value, _) = restore_fixture(true, 1023, false, false);
        assert_eq!(value["gate"], "fail");
        assert_eq!(value["rows"][0]["reason"], "full prompt restore not exercised: cached 1023 of 1024 prompt tokens");
    }

    #[test]
    fn warm_zero_cached_tokens_fails_even_with_identical_output() {
        let (value, _) = restore_fixture(true, 0, false, false);
        assert_eq!(value["gate"], "fail");
        assert_eq!(value["rows"][0]["reason"], "full prompt restore not exercised: cached 0 of 1024 prompt tokens");
        assert_eq!(value["rows"][0]["output_identical"], true);
    }

    #[test]
    fn warm_compares_output_bytes_and_first_mismatching_row_to_cold_off() {
        let (value, _) = restore_fixture(true, 1024, true, false);
        assert_eq!(value["gate"], "fail");
        assert_eq!(value["rows"][0]["output_identical"], false);
        assert_eq!(value["rows"][0]["identical_prefix"], TOKENS, "ids alone cannot prove byte equality");
        let (value, _) = restore_fixture(true, 1024, false, true);
        assert_eq!(value["gate"], "fail");
        assert_eq!(value["rows"][0]["first_row_divergence"], 7);
    }

    #[test]
    fn default_cold_request_bodies_and_probe_controls_are_unchanged() {
        let (value, seen) = restore_fixture(false, 0, false, false);
        assert_eq!(seen.len(), 2);
        assert!(value.get("warm").is_none());
        assert!(value["rows"][0].get("cached_tokens").is_none());
        for ((body, spec), off) in seen.iter().zip([false, true]) {
            let expected = json!({"messages":[{"role":"user","content":"[n0] p"}],"max_tokens":128,
                "temperature":0,"thinking":{"type":"disabled"},"model":"fake","stream":true,
                "stream_options":{"include_usage":true}});
            assert_eq!(serde_json::to_vec(body).unwrap(), serde_json::to_vec(&expected).unwrap());
            let expected = ProbeSpec { cold:true, no_speculation:off, pair_exempt:true,
                record_rows:TOKENS as usize, top_k:2, ..Default::default() };
            assert_eq!(serde_json::to_vec(spec).unwrap(), serde_json::to_vec(&expected).unwrap());
        }
    }

    /// A threaded fake engine that holds each request until `hold` are in flight (or a timeout), so
    /// overlap is observable; records the peak and, per request, the arm and the order of arrival.
    fn overlapping_engine(requests: usize, hold: usize)
        -> (String, std::thread::JoinHandle<(usize, Vec<bool>)>) {
        use std::io::{BufRead, Read, Write};
        use std::sync::{atomic::{AtomicUsize, Ordering::SeqCst}, Arc, Condvar, Mutex};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (live, peak, arms) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::new())));
        let arrivals = Arc::new((Mutex::new(0usize), Condvar::new()));
        let (p2, a2) = (peak.clone(), arms.clone());
        let join = std::thread::spawn(move || {
          let handles: Vec<_> = (0..requests).map(|_| listener.accept().unwrap().0).map(|mut socket| {
            let (live, peak, arms, arrivals) = (live.clone(), peak.clone(), arms.clone(), arrivals.clone());
            std::thread::spawn(move || {
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let (mut id, mut length) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    let lower = line.to_lowercase();
                    if let Some(v) = lower.strip_prefix(&format!("{}:", cuteafd_api::openai::probe::HEADER)) { id = v.trim().into(); }
                    if let Some(v) = lower.strip_prefix("content-length:") { length = v.trim().parse().unwrap(); }
                }
                reader.read_exact(&mut vec![0; length]).unwrap();
                let probe = cuteafd_api::openai::probe::registry().claim(&id).expect("registered probe");
                peak.fetch_max(live.fetch_add(1, SeqCst) + 1, SeqCst);
                arms.lock().unwrap().push(probe.spec.no_speculation);
                // Monotonic arrivals retain the fact that every request in
                // this wave overlapped even after the first finishes.
                let (total, changed) = &*arrivals;
                let mut total = total.lock().unwrap();
                *total += 1;
                let wave_end = total.div_ceil(hold) * hold;
                changed.notify_all();
                let (total, _) = changed.wait_timeout_while(total, std::time::Duration::from_millis(1500),
                    |n| *n < wave_end).unwrap();
                drop(total);
                probe.admitted("fake", &[9; 10], 0);
                for i in 0..TOKENS as usize {
                    probe.row(10 + i, &[2.0, 1.0, 0.5, i as f32 * 1e-3]);
                    probe.token(0);
                }
                live.fetch_sub(1, SeqCst);
                let event = json!({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]});
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                    data: {event}\n\ndata: [DONE]\n\n").unwrap();
            })
        }).collect();
          for h in handles { h.join().unwrap(); }
          (p2.load(SeqCst), a2.lock().unwrap().clone())
        });
        (base, join)
    }

    #[test]
    fn concurrency_overlaps_requests_per_arm_and_still_compares_each_case() {
        let s = set(8);
        let (base, engine) = overlapping_engine(s.cases.len() * 2, 4);
        let value = run_against(&base, &s, None, 4);
        let (peak, arms) = engine.join().unwrap();
        assert_eq!(peak, 4);
        assert_eq!(value["gate"], "pass");
        assert_eq!(value["total"], 8);
        assert_eq!(value["concurrency"]["n"], 4);
        let waves = value["concurrency"]["waves"].as_array().unwrap();
        assert_eq!(waves.len(), 4);
        assert!(waves.iter().all(|w| w["max_in_flight"] == 4 && w["cases"] == 4), "{waves:?}");
        assert_eq!(waves.iter().map(|w| w["arm"].as_str().unwrap()).collect::<Vec<_>>(), ["on", "on", "off", "off"]);
        // ON never runs alongside OFF: every on request arrives before any off one.
        assert_eq!(arms, [vec![false; 8], vec![true; 8]].concat());
        assert_eq!(value["rows"].as_array().unwrap().iter().map(|r| r["name"].as_str().unwrap()).collect::<Vec<_>>(),
            (0..8).map(|i| format!("c{i}")).collect::<Vec<_>>());
    }

    #[test]
    fn row_dumps_hold_exactly_the_requested_window_of_both_arms() {
        let s = set(3);
        let root = tempfile::tempdir().unwrap();
        let dump = RowDump::parse("c0,c2:48-52").unwrap();
        dump.validate(&s).unwrap();
        let (value, specs) = run_fake(&s, Some((&dump, root.path())));
        assert!(specs.iter().all(|s| s.pair_exempt));
        assert_eq!(value["gate"], "fail");
        let dir = std::path::PathBuf::from(value["row_dump"]["dir"].as_str().unwrap());
        assert!(dir.starts_with(root.path()) && dir.file_name().unwrap().to_str().unwrap().starts_with("spec-lossless-rows-"));
        // Only the selected cases carry a dump leaf, on both arms.
        let dumped: Vec<(bool, bool)> = specs.iter().map(|s| (s.dump_rows.is_some(), s.no_speculation)).collect();
        assert_eq!(dumped, [(true, false), (true, true), (false, false), (false, true), (true, false), (true, true)]);
        let mut entries: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        entries.sort();
        assert_eq!(entries, ["c0", "c2", "manifest.json"]);
        let manifest: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["window"], json!({"start": 48, "end": 52}));
        assert_eq!(manifest["cases"].as_array().unwrap().len(), 2);
        let case = &manifest["cases"][0];
        assert_eq!((case["id"].as_str(), case["first_row_divergence"].as_u64()), (Some("c0"), Some(50)));
        for arm in ["on", "off"] {
            let leaf = dir.join("c0").join(arm);
            let lines: Vec<Value> = std::fs::read_to_string(leaf.join("manifest.jsonl")).unwrap().lines()
                .map(|l| serde_json::from_str(l).unwrap()).collect();
            let positions: Vec<u64> = lines.iter().map(|l| l["position"].as_u64().unwrap()).collect();
            assert_eq!(positions, [58, 59, 60, 61, 62], "{arm}");
            assert_eq!(std::fs::read_dir(&leaf).unwrap().count(), 6);
            let rows = case[arm]["rows"].as_array().unwrap();
            assert_eq!(case[arm]["positions"], json!([58, 62]));
            assert_eq!(rows.iter().map(|r| r["offset"].as_u64().unwrap()).collect::<Vec<_>>(), [48, 49, 50, 51, 52]);
            // The manifest's hashes are the in-band hashes the verdict compared.
            let evidence = &value["evidence"]["c0"][arm]["rows"];
            for row in rows {
                let offset = row["offset"].as_u64().unwrap() as usize;
                assert_eq!(row["hash"], evidence[offset]["hash"]);
            }
        }
        let (on, off) = (&case["on"]["rows"], &case["off"]["rows"]);
        assert_eq!(on[1]["hash"], off[1]["hash"]);
        assert_ne!(on[2]["hash"], off[2]["hash"]);
    }

    #[test]
    fn without_row_dumps_the_probes_and_record_are_unchanged() {
        let s = set(2);
        let root = tempfile::tempdir().unwrap();
        let (value, specs) = run_fake(&s, None);
        assert!(specs.iter().all(|s| s.pair_exempt));
        assert!(specs.iter().all(|s| s.dump_rows.is_none() && s.dump_window.is_none()));
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        let mut keys: Vec<&String> = value.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["evidence", "gate", "passed", "rows", "set", "speculator", "summary", "table", "total"]);
        // The default probe serializes exactly as before.
        let spec = serde_json::to_value(&specs[0]).unwrap();
        assert!(spec.get("dump_window").is_none() && spec["dump_rows"].is_null());
    }

    #[test]
    fn row_dump_options_parse_and_validate() {
        let s = set(2);
        assert_eq!(RowDump::parse("c0, c1:0-127").unwrap(), RowDump { cases: vec!["c0".into(), "c1".into()], start: 0, end: 127 });
        for bad in ["c0", "c0:5", ":1-2", "c0,:1-2", "c0:a-2"] {
            assert!(RowDump::parse(bad).is_err(), "{bad}");
        }
        for (text, why) in [("c9:1-2", "not in set"), ("c0,c0:1-2", "duplicated"), ("c0:5-4", "window"), ("c0:0-128", "window")] {
            let error = RowDump::parse(text).unwrap().validate(&s).unwrap_err();
            assert!(error.contains(why), "{text}: {error}");
        }
    }

    #[test]
    fn identical_ids_and_hashes_pass() {
        let v = judge("a", &record(&[1, 2, 3], &["x", "y", "z"], false), &record(&[1, 2, 3], &["x", "y", "z"], true));
        assert!(v.pass, "{v:?}");
        assert_eq!((v.rows_compared, v.rows_differ, v.first_token_divergence), (3, 0, None));
    }

    #[test]
    fn a_hash_mismatch_with_equal_ids_fails() {
        let v = judge("a", &record(&[1, 2, 3], &["x", "q", "z"], false), &record(&[1, 2, 3], &["x", "y", "z"], true));
        assert!(!v.pass);
        assert_eq!((v.first_token_divergence, v.first_row_divergence, v.rows_differ), (None, Some(1), 1));
        assert!(v.reason.contains("ids identical, but 1 of 3 rows differ from token 1"), "{}", v.reason);
        // The margin is the differing row's: -0.1 - (-0.5).
        assert!((v.margin_off.unwrap() - 0.4).abs() < 1e-6, "{v:?}");
        // Row noise over the rows before it.
        assert_eq!((v.prefix_rows_compared, v.prefix_rows_identical), (1, 1));
    }

    #[test]
    fn a_token_flip_fails_with_no_tie_tolerance() {
        let mut on = record(&[1, 2, 7], &["x", "y", "w"], false);
        let off = record(&[1, 2, 3], &["x", "y", "z"], true);
        // A near tie (margin 1e-5) is still a failure here.
        on.rows[2].top = vec![(7, -0.30000), (3, -0.30001)];
        let v = judge("a", &on, &off);
        assert!(!v.pass);
        assert_eq!((v.first_token_divergence, v.divergent_tokens, v.identical_prefix), (Some(2), Some([Some(7), Some(3)]), 2));
        assert!(v.margin_on.unwrap() < 1e-4);
        assert!(v.reason.starts_with("token 2 differs (Some(7) on vs Some(3) off)"), "{}", v.reason);
    }

    #[test]
    fn missing_drafted_rows_fail() {
        let v = judge("a", &record(&[1, 2, 3], &["x", "y"], false), &record(&[1, 2, 3], &["x", "y", "z"], true));
        assert!(!v.pass);
        assert_eq!(v.reason, "drafts on: no row for 1 of 3 tokens, first token 2");
        assert!(!judge("a", &record(&[], &[], false), &record(&[], &[], true)).pass);
    }

    #[test]
    fn aggregation_reports_k_of_n_and_every_failing_case() {
        let s = set(3);
        let good = judge("c0", &record(&[1], &["x"], false), &record(&[1], &["x"], true));
        let flip = judge("c1", &record(&[2], &["y"], false), &record(&[1], &["x"], true));
        let rows = judge("c2", &record(&[1], &["q"], false), &record(&[1], &["x"], true));
        let all = aggregate(&s, "dflash", &[good.clone(), Verdict { id: "c1".into(), ..good.clone() },
            Verdict { id: "c2".into(), ..good.clone() }], serde_json::Map::new());
        assert_eq!((all["gate"].as_str(), all["passed"].as_u64(), all["total"].as_u64()), (Some("pass"), Some(3), Some(3)));
        assert_eq!(all["summary"], "dflash: 3/3 cases lossless (ids and row hashes identical)");
        let mixed = aggregate(&s, "dflash", &[good.clone(), flip, rows], serde_json::Map::new());
        assert_eq!((mixed["gate"].as_str(), mixed["passed"].as_u64()), (Some("fail"), Some(1)));
        let summary = mixed["summary"].as_str().unwrap();
        assert!(summary.starts_with("dflash: 1/3 lossless; c1: token 0 differs"), "{summary}");
        assert!(summary.contains("c2: ids identical, but 1 of 1 rows differ"), "{summary}");
        // A run cut short never passes, even when every case that ran did.
        let short = aggregate(&s, "dflash", &[good], serde_json::Map::new());
        assert_eq!(short["gate"], "fail");
    }

    #[test]
    fn report_record_schema() {
        let s = CaseSet::new("t", vec![Case { id: "glmf-v19-base".into(), prompt: "p".into(),
            nonce: "7ec2b2071ff95934-0000000026".into(), source: Some("run v19".into()), reconstructed: true }]).unwrap();
        let on = record(&[1, 2], &["x", "q"], false);
        let off = record(&[1, 2], &["x", "y"], true);
        let mut kept = serde_json::Map::new();
        kept.insert("glmf-v19-base".into(), evidence(&crate::report::Configuration::default(), &s.cases[0], &on, &off));
        let value = aggregate(&s, "dflash", &[judge("glmf-v19-base", &on, &off)], kept);
        let keys = |v: &Value| { let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect(); k.sort(); k };
        assert_eq!(keys(&value), ["evidence", "gate", "passed", "rows", "set", "speculator", "summary", "table", "total"]);
        assert_eq!(keys(&value["set"]), ["cases", "name", "sha256"]);
        assert_eq!(value["set"]["sha256"].as_str().unwrap().len(), 64);
        let row = &value["rows"][0];
        for key in ["id", "name", "pass", "first_token_divergence", "first_row_divergence", "margin_off", "margin_on",
            "prefix_rows_compared", "prefix_rows_identical", "prefix_noise_max", "reason", "nonce", "source"] {
            assert!(row.get(key).is_some(), "row lacks {key}: {row}");
        }
        assert_eq!(row["reconstructed"], true);
        let e = &value["evidence"]["glmf-v19-base"];
        assert_eq!(keys(e), ["max_tokens", "nonce", "off", "on", "prompt_ids", "temperature", "text", "thinking"]);
        assert_eq!(e["text"], "[7ec2b2071ff95934-0000000026] p");
        assert_eq!(e["prompt_ids"].as_array().unwrap().len(), 10);
        assert_eq!(keys(&e["on"]), ["cold", "engine", "generated", "no_speculation", "rows"]);
        assert_eq!(e["off"]["rows"][1], json!({"position": 11, "hash": "y", "top": [[2, -0.1f32], [99, -0.5]]}));
        assert_eq!(value["table"]["rows"][0][1], "FAIL");
        // The exports draw one mark per case and never the evidence.
        let mut report = crate::sample::report(false);
        report.panels.push(crate::report::PanelResult { id: "spec_lossless_set".into(), title: "t".into(),
            passes: vec![value], ..Default::default() });
        let svg = crate::render::report::panel_svg(&report, "spec_lossless_set");
        assert!(svg.contains("0/1") && svg.contains("glmf-v19-base") && !svg.contains("evidence"), "{svg}");
    }

    #[test]
    fn the_default_set_is_valid_versioned_and_starts_from_the_code_prompt() {
        let set = CaseSet::default_set();
        assert_eq!(set.name, DEFAULT_NAME);
        let code: Vec<&Case> = set.cases.iter().filter(|c| c.prompt == crate::baseline::CONTENT[0].1).collect();
        assert_eq!(code.len(), 8);
        let mut nonces: Vec<&str> = code.iter().map(|c| c.nonce.as_str()).collect();
        nonces.sort();
        nonces.dedup();
        assert_eq!(nonces.len(), 8);
        for (_, prompt) in &crate::baseline::CONTENT[1..] {
            assert!(set.cases.iter().any(|c| c.prompt == *prompt), "{prompt}");
        }
        let v19 = set.cases.iter().find(|c| c.id == "glmf-v19-base").unwrap();
        assert!(v19.reconstructed && v19.source.as_deref().is_some_and(|s| s.contains("drafter-efficiency-serving-v19")));
        assert_eq!(v19.text(), format!("[7ec2b2071ff95934-0000000026] {}", crate::baseline::CONTENT[0].1));
    }

    #[test]
    fn set_files_parse_and_malformed_sets_are_refused() {
        let ok = r#"[{"id": "a", "prompt": "Write code.", "nonce": "seed-0000000003"}]"#;
        let set = CaseSet::parse("mine", ok).unwrap();
        assert_eq!((set.name.as_str(), set.cases[0].text().as_str()), ("mine", "[seed-0000000003] Write code."));
        assert_ne!(set.sha256, CaseSet::parse("mine", &ok.replace("0003", "0004")).unwrap().sha256);
        for (bad, why) in [
            ("[]", "1 to 64 cases"),
            ("{}", "invalid type"),
            (r#"[{"id": "a", "prompt": "p"}]"#, "missing field `nonce`"),
            (r#"[{"id": "a", "prompt": "p", "nonce": "n", "extra": 1}]"#, "unknown field `extra`"),
            (r#"[{"id": "a b", "prompt": "p", "nonce": "n"}]"#, "case id"),
            (r#"[{"id": "a", "prompt": "p", "nonce": "n"}, {"id": "a", "prompt": "q", "nonce": "m"}]"#, "duplicate case id a"),
            (r#"[{"id": "a", "prompt": " ", "nonce": "n"}]"#, "prompt must be non-empty"),
            (r#"[{"id": "a", "prompt": "p", "nonce": ""}]"#, "nonce must be"),
            (r#"[{"id": "a", "prompt": "p", "nonce": "x]y"}]"#, "nonce must be"),
            (r#"[{"id": "a", "prompt": "p", "nonce": "x\ny"}]"#, "nonce must be"),
        ] {
            let error = CaseSet::parse("bad", bad).unwrap_err();
            assert!(error.contains(why), "{bad}: {error}");
        }
    }
}
