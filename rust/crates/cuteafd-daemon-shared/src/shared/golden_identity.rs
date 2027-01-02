//! The byte-identity checks of a family's golden: the same rows through different units, batches,
//! decode routes and retained prefixes must leave the same logits and the same cache bytes.
//!
//! Every comparison is against one reference run of the same tokens (one prefill unit in
//! flight, then one served decode row per step). A mismatch is recorded with its first
//! differing row or state part and the checks go on; only an engine error stops the run.
//! The checks drive a [`Runner`]: the mounted adapter, or a host model in the tests.
pub mod map_lossless;

use super::{golden_scores::read_u32_bin, prefill_pipeline::prefill_units};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::{collections::BTreeMap, ops::Range, path::{Path, PathBuf}};

/// The narrow step every launch also decodes at.
const NARROW_ROWS: usize = 8;

/// How a decode step runs: as the server runs it, with graphs where the launch has them, or by the eager scoring route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route { Served, Eager }

/// Where a restored prefix must come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier { Device, Host }

impl Tier {
    pub fn name(self) -> &'static str { if self == Tier::Device { "device" } else { "host" } }
}

/// One named piece of a sequence's cache state: its sha256 (hex).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part { pub name: String, pub sha256: String }

pub fn hex(hash: Sha256) -> String { format!("{:x}", hash.finalize()) }

/// Full-vocabulary logits rows.
pub type Rows = Vec<Vec<f32>>;

pub trait Runner {
    type Sequence;
    /// A cold sequence in `slot` with pages for `capacity` rows.
    fn open(&mut self, slot: usize, capacity: usize) -> Result<Self::Sequence>;
    /// Commit `tokens` with at most `waves` units in flight; the logits of the last `rows` rows.
    fn prefill(&mut self, s: &mut Self::Sequence, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows>;
    /// One committed decode step: the logits of every row, in sequence order.
    fn step(&mut self, s: &mut [(&mut Self::Sequence, &[u32])], route: Route) -> Result<Rows>;
    /// Decode sections replayed from a captured graph so far.
    fn replayed(&self) -> u64;
    /// Every recurrent state and cache record of the committed rows.
    fn state(&mut self, s: &Self::Sequence) -> Result<Vec<Part>>;
    /// Retain prefixes on `tier` alone from here on. No sequence is open.
    fn retain_on(&mut self, tier: Tier) -> Result<()>;
    /// Keep `s`, which holds exactly `tokens`, in the prefix cache with the row that follows it.
    fn retain(&mut self, s: &Self::Sequence, tokens: &[u32], last: &[f32]) -> Result<()>;
    /// As [`Runner::retain`], for a sequence whose last rows were decoded: the snapshot at the end of an answer. A launch
    /// that keeps those apart from the prompts' overrides it.
    fn retain_turn(&mut self, s: &Self::Sequence, tokens: &[u32], last: &[f32]) -> Result<()> { self.retain(s, tokens, last) }
    /// Resume `tokens` in `slot` at the deepest retained prefix of the current tier: the
    /// sequence, its committed rows and, when nothing follows the prefix, its last row.
    fn restore(&mut self, slot: usize, tokens: &[u32], capacity: usize)
        -> Result<(Self::Sequence, usize, Option<Vec<f32>>)>;
    fn close(&mut self, s: Self::Sequence) -> Result<()>;
}

/// A launch that packs several prompts into one prefill unit.
pub trait Packed: Runner {
    /// Commits the tokens of every sequence in one unit: the logits of each one's last row, in their order.
    fn prefill_packed(&mut self, s: &mut [(&mut Self::Sequence, &[u32])]) -> Result<Rows>;
    /// A whole prompt by itself, with the logits of its last row: what the same prompt in a pack must equal. In a pack a
    /// prompt is one call. A launch where the end of a call shows in the bits overrides this if its [`Runner::prefill`] makes
    /// several calls of a prompt.
    fn prefill_solo(&mut self, s: &mut Self::Sequence, tokens: &[u32]) -> Result<Rows> { self.prefill(s, tokens, 1, 1) }
}

/// A launch whose decode rows can be proposed first and rejected afterwards.
pub trait Proposer: Runner {
    /// One step over rows that may be rejected, of which the first `keep` of each sequence become final: the logits of
    /// every proposed row, in the order of the sequences.
    fn propose(&mut self, s: &mut [(&mut Self::Sequence, &[u32], usize)]) -> Result<Rows>;
    /// The most rows of a sequence that a step may propose, at least one. The scheduler ends a step of BMS records with the page.
    fn proposal_room(&self, _s: &Self::Sequence) -> usize { usize::MAX }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Check {
    pub name: String,
    pub pass: bool,
    pub gated: bool,
    pub detail: String,
    /// The ticket whose work the case needs before it can run. Such a case has proved nothing and fails nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waits_for: Option<u32>,
    /// The launch does not run the case, and `detail` says why. Such a case has proved nothing and fails nothing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub skipped: bool,
    /// The case ran and found no fault, but what it should show never came up, and `detail` says what. Such a case has proved nothing,
    /// so the run is no pass.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub not_shown: bool,
}

/// What every family's check is told beside the options of its engine.
#[derive(Debug, Clone, clap::Args)]
pub struct RunArgs {
    /// Token ids as little-endian 32-bit integers. The default is a fixed sequence of ordinary tokens.
    #[arg(long)]
    pub tokens: Option<PathBuf>,
    /// Rows of the long prompt. The default fills every prefill unit that can be in flight.
    #[arg(long)]
    pub prompt_rows: Option<usize>,
    /// Writes the checks and the digests of the reference run as JSON.
    #[arg(long)]
    pub report: Option<PathBuf>,
    /// The `--report` of an earlier run, whose digests must be the same.
    #[arg(long)]
    pub baseline: Option<PathBuf>,
}

impl RunArgs {
    /// The report of `--baseline`. Read before anything is loaded, as are the tokens.
    pub fn baseline(&self) -> Result<Option<Report>> { self.baseline.as_deref().map(Report::read).transpose() }

    /// The tokens of `--tokens`.
    pub fn tokens(&self) -> Result<Option<Vec<u32>>> { self.tokens.as_deref().map(read_u32_bin).transpose() }

    /// Writes `--report`, also of a run that an error has stopped, which leaves the checks it finished. Then the error, or the
    /// verdict of the checks.
    pub fn finish(&self, report: &Report, finished: Result<()>) -> Result<()> {
        if let Some(path) = &self.report { report.write(path)?; }
        finished?;
        report.verdict()
    }
}

/// Ordinary tokens, no two neighbours alike.
pub fn some_tokens(rows: usize) -> Vec<u32> { (0..rows as u32).map(|n| 1000 + n * 7919 % 100_000).collect() }

/// The tokens a check runs: those that were read, or ordinary ones for a launch of `context` rows. All are in a vocabulary of
/// `vocab`.
pub fn run_tokens(read: Option<Vec<u32>>, context: usize, vocab: usize) -> Result<Vec<u32>> {
    let tokens = read.unwrap_or_else(|| some_tokens(context.min(1 << 16)));
    ensure!(tokens.iter().all(|&token| (token as usize) < vocab), "--tokens has ids past the vocabulary");
    Ok(tokens)
}

/// The units of a prefill of `rows` rows as a scheduler runs it: calls that fill every unit in flight, each cut by itself.
pub fn served_units(rows: usize, unit_rows: usize, waves: usize, min_rows: usize) -> Result<Vec<Vec<Range<usize>>>> {
    let call = unit_rows * waves;
    (0..rows).step_by(call.max(1)).map(|first| Ok(prefill_units(call.min(rows - first), unit_rows, waves, min_rows)?.into_iter()
        .map(|unit| first + unit.start..first + unit.end).collect())).collect()
}

/// What one golden run proved, and the reference outputs another run can be compared with.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub checks: Vec<Check>,
    /// Reference rows and states by name (sha256).
    pub outputs: BTreeMap<String, String>,
    /// The command that runs the checks.
    #[serde(skip)]
    command: &'static str,
}

impl Report {
    pub fn new(command: &'static str) -> Self { Self { command, ..Default::default() } }

    pub fn read(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_vec_pretty(self)?).with_context(|| format!("writing {}", path.display()))
    }

    /// A case with its verdict: it passes without `differences`. Only a `gated` one can fail the run.
    pub fn push(&mut self, name: impl Into<String>, gated: bool, differences: Vec<String>) {
        let check = Check { name: name.into(), pass: differences.is_empty(), gated, waits_for: None, skipped: false, not_shown: false,
            detail: if differences.is_empty() { "ok".into() } else { differences.join("; ") } };
        println!("{} {} {}{}: {}", self.command, if check.pass { "PASS" } else { "FAIL" }, check.name,
            if gated { "" } else { " (reported, not gated)" }, check.detail);
        self.checks.push(check);
    }

    /// A case that cannot run before the work of `ticket` is there. It is listed, so that nobody reads its absence as a pass.
    pub fn waiting(&mut self, name: impl Into<String>, ticket: u32) {
        let check = Check { name: name.into(), pass: false, gated: false, detail: format!("not run: waits for #{ticket}"), waits_for: Some(ticket),
            skipped: false, not_shown: false };
        println!("{} WAIT {}: {}", self.command, check.name, check.detail);
        self.checks.push(check);
    }

    /// A case that this launch does not run, and why: a tier it has no memory for, or what its family refuses by design.
    /// It is listed, so that nobody reads its absence as a pass.
    pub fn skipped(&mut self, name: impl Into<String>, why: impl std::fmt::Display) {
        let check = Check { name: name.into(), pass: false, gated: false, detail: format!("not run: {why}"), waits_for: None, skipped: true, not_shown: false };
        println!("{} SKIP {}: {}", self.command, check.name, check.detail);
        self.checks.push(check);
    }

    /// A case that ran without a fault and could not show what it is for. The run fails, and its verdict says why in words of its own.
    pub fn not_shown(&mut self, name: impl Into<String>, why: impl std::fmt::Display) {
        let check = Check { name: name.into(), pass: false, gated: true, detail: format!("not shown: {why}"), waits_for: None, skipped: false,
            not_shown: true };
        println!("{} NOT SHOWN {}: {}", self.command, check.name, check.detail);
        self.checks.push(check);
    }

    fn output(&mut self, name: impl Into<String>, run: &Outcome) {
        let name = name.into();
        let mut rows = Sha256::new();
        for value in run.rows.iter().flatten() { rows.update(value.to_le_bytes()); }
        let mut state = Sha256::new();
        for part in &run.state { state.update(part.sha256.as_bytes()); }
        self.outputs.insert(format!("{name}: logits"), hex(rows));
        self.outputs.insert(format!("{name}: state"), hex(state));
    }

    /// This run's reference outputs against another run's (another launch of the same rows).
    pub fn compare(&mut self, other: &Report) {
        let mut differences = Vec::new();
        if self.outputs.is_empty() || !self.outputs.keys().eq(other.outputs.keys()) {
            differences.push("the two runs have different reference outputs".to_owned());
        }
        differences.extend(self.outputs.iter().filter(|(name, sha)| other.outputs.get(*name).is_some_and(|o| o != *sha))
            .map(|(name, _)| format!("{name} differs")));
        self.push("same outputs as the baseline launch", true, differences);
    }

    pub fn failed(&self) -> Vec<&str> {
        self.checks.iter().filter(|check| check.gated && !check.pass && !check.not_shown).map(|check| check.name.as_str()).collect()
    }

    /// An error that names the failed checks, or, if none failed, those that showed nothing. Otherwise the line that says how many ran, how many still wait and how many this
    /// launch does not run.
    pub fn verdict(&self) -> Result<()> {
        let (failed, command) = (self.failed(), self.command);
        ensure!(failed.is_empty(), "{command}: {} of {} checks failed: {}", failed.len(), self.ran(), failed.join("; "));
        let open = self.checks.iter().filter(|check| check.not_shown).map(|check| format!("{}: {}", check.name, check.detail)).collect::<Vec<_>>();
        ensure!(open.is_empty(), "{command}: none of {} checks failed, but {} NOT SHOWN, which is no pass: {}", self.ran(), open.len(), open.join("; "));
        println!("{}", self.summary());
        Ok(())
    }

    /// How many checks ran: not those that wait or that this launch skips.
    fn ran(&self) -> usize { self.checks.iter().filter(|check| check.waits_for.is_none() && !check.skipped).count() }

    fn summary(&self) -> String {
        let waiting = self.checks.iter().filter(|check| check.waits_for.is_some()).count();
        let skipped = self.checks.iter().filter(|check| check.skipped).count();
        let mut line = format!("{} PASS: {} checks", self.command, self.ran());
        if waiting > 0 { line += &format!("; {waiting} not run, waiting for their tickets"); }
        if skipped > 0 { line += &format!("; {skipped} not run in this launch"); }
        line
    }
}

/// Logits rows and the state after them.
struct Outcome { rows: Rows, state: Vec<Part> }

/// Empty when both are the same bits.
fn differences(actual: &Outcome, expected: &Outcome) -> Vec<String> {
    let mut out = row_differences(&actual.rows, &expected.rows);
    if actual.state.len() != expected.state.len() {
        out.push(format!("{} state parts, expected {}", actual.state.len(), expected.state.len()));
    }
    let parts = actual.state.iter().zip(&expected.state).filter(|(a, b)| a != b).map(|(a, _)| &a.name).collect::<Vec<_>>();
    if let Some(first) = parts.first() {
        out.push(format!("{} of {} state parts differ, first {first}", parts.len(), expected.state.len()));
    }
    out
}

pub fn row_differences(actual: &[Vec<f32>], expected: &[Vec<f32>]) -> Vec<String> {
    if actual.len() != expected.len() { return vec![format!("{} logits rows, expected {}", actual.len(), expected.len())]; }
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let rows = actual.iter().zip(expected).enumerate().filter(|(_, (a, b))| bits(a) != bits(b)).collect::<Vec<_>>();
    let Some((first, _)) = rows.first() else { return Vec::new() };
    let worst = rows.iter().flat_map(|(_, (a, b))| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs())).fold(0f32, f32::max);
    vec![format!("{} of {} logits rows differ, first {first}, largest difference {worst:.3e}", rows.len(), expected.len())]
}

/// By how much a row's top token must lead the second, in a logit, to count as sure.
const SURE: f64 = 1.0;

/// What other logits mean for the next token. The largest difference alone says nothing about it: it is mostly found
/// among tokens that neither run would ever choose, and in rows of a prompt's text, which the model does not predict.
/// Empty when all rows are the same bits.
fn token_differences(actual: &[Vec<f32>], expected: &[Vec<f32>]) -> Vec<String> {
    if row_differences(actual, expected).is_empty() || actual.len() != expected.len() { return Vec::new(); }
    let log_probs = |row: &[f32]| {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum = row.iter().map(|&v| (v as f64 - top).exp()).sum::<f64>().ln() + top;
        row.iter().map(|&v| v as f64 - sum).collect::<Vec<_>>()
    };
    let top = |row: &[f64]| (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)));
    let (mut kl, mut largest, mut same, mut sure, mut sure_same) = (0.0, 0f64, 0, 0, 0);
    for (a, e) in actual.iter().zip(expected) {
        let (a, e) = (log_probs(a), log_probs(e));
        let row = e.iter().zip(&a).map(|(e, a)| e.exp() * (e - a)).sum::<f64>();
        (kl, largest) = (kl + row, largest.max(row));
        let first = top(&e);
        let equal = usize::from(first == top(&a));
        same += equal;
        let leads = first.is_some_and(|first| e.iter().enumerate().all(|(i, &v)| i == first || e[first] - v > SURE));
        if leads { (sure, sure_same) = (sure + 1, sure_same + equal); }
    }
    vec![format!("KL mean {:.2e}, largest {largest:.2e}; same top token in {same} of {} rows, and in {sure_same} of the {sure} where it leads by more than {SURE}",
        kl / expected.len() as f64, expected.len())]
}

/// Without a replay since `before`, a decode with graphs only compared eager steps.
fn unreplayed<R: Runner>(runner: &R, cases: &Cases, before: u64) -> Vec<String> {
    if !cases.graphs || runner.replayed() > before { Vec::new() } else { vec!["no captured graph was replayed".to_owned()] }
}

/// What the checks run.
#[derive(Clone, Debug)]
pub struct Cases {
    /// Goes before the name of every check, to tell several runs apart.
    pub title: String,
    /// Whether the served decode runs captured graphs.
    pub graphs: bool,
    /// Rows of a cache page.
    pub page_rows: usize,
    /// Rows at the end of a prefill whose logits are compared.
    pub scored: usize,
    /// Whether a prompt in two calls, cut at a page boundary, must give the same bits. A family whose prefill programs
    /// round differently in units of different sizes only reports it.
    pub cuts_must_match: bool,
    /// With `cuts_must_match`: the rows up to which the prefill programs take one arithmetic route whatever the size of
    /// a unit (the smallest `exact_row_cap` among them, as `decode_graph::require_exact_prefill_rows` reads it). A longer
    /// prompt in two calls is then only reported, with these rows as the reason, and a prompt of this many rows is cut
    /// too and gated. `None`: the programs attest every size.
    pub one_route_rows: Option<usize>,
    /// One prompt per batched sequence: its prefilled rows, then its decode rows.
    pub prompts: Vec<Vec<u32>>,
    /// Prefilled rows of the first prompt; prompt `i` prefills `17 * i` fewer, so a batch
    /// mixes frontiers.
    pub prefill: usize,
    /// Decode rows of every sequence, at least `decode_rows` for the widest step.
    pub decode: usize,
    /// Prefill units in flight at most (the launch's waves).
    pub waves: usize,
    /// Decode/verify rows per step.
    pub decode_rows: usize,
    /// Whether the decode is compared at every row bucket up to `decode_rows`, served and eager; otherwise at 8 rows and at
    /// `decode_rows`.
    pub every_bucket: bool,
    /// Prefix lengths to retain and restore; empty without a prefix cache.
    pub resume_at: Vec<usize>,
    pub tiers: Vec<Tier>,
}

/// Rows a restored sequence prefills before it decodes, crossing a page.
const RESUME_PREFILL: usize = 100;
const RESUME_DECODE: usize = 16;
/// A section runs eagerly, then is captured, then replays: how often a decode shape is run
/// until one of its own sections replayed.
const GRAPH_RUNS: usize = 4;

impl Cases {
    /// The name of a check of this run.
    pub fn name(&self, check: impl std::fmt::Display) -> String { format!("{}{check}", self.title) }

    pub fn prefilled(&self, prompt: usize) -> usize { self.prefill.saturating_sub(17 * prompt) }

    /// What [`shapes`] needs.
    fn validate_shapes(&self) -> Result<()> {
        ensure!(!self.prompts.is_empty() && self.waves > 0 && self.decode_rows > 0,
            "the identity checks need prompts, waves and decode rows");
        // The first step is full, so the advertised width runs.
        ensure!(self.decode >= self.decode_rows, "{} decode rows do not fill one {}-row step", self.decode, self.decode_rows);
        ensure!(self.prompts.len() <= self.decode_rows, "a batch of {} prompts does not fit a step of {} rows", self.prompts.len(), self.decode_rows);
        ensure!(self.prefilled(self.prompts.len() - 1) > 0, "{} prefilled rows leave none for every prompt", self.prefill);
        for (i, prompt) in self.prompts.iter().enumerate() {
            ensure!(prompt.len() >= self.prefilled(i) + self.decode, "prompt {i} has {} tokens, the checks read {}",
                prompt.len(), self.prefilled(i) + self.decode);
        }
        Ok(())
    }

    /// Tokens of the first prompt that the restores at `at` read. Each case starts one token later in the prompt.
    pub fn restore_rows(&self, at: usize) -> usize { self.resume_at.len() * self.tiers.len() + at + RESUME_PREFILL + RESUME_DECODE }

    /// What [`restores`] needs.
    fn validate_restores(&self) -> Result<()> {
        ensure!(!self.prompts.is_empty() && self.waves > 0, "the restore checks need a prompt and waves");
        for &at in &self.resume_at {
            let rows = self.restore_rows(at);
            ensure!(at > 0 && rows <= self.prompts[0].len(), "a restore at {at} reads {rows} of {} prompt tokens",
                self.prompts[0].len());
        }
        Ok(())
    }

    pub fn validate(&self, shapes: bool) -> Result<()> {
        if shapes { self.validate_shapes()?; }
        self.validate_restores()
    }

    /// Where the second prefill call starts: on a page boundary, and off one. Prompts of up to two pages have no
    /// boundary near their middle and get only the second.
    fn cuts(&self) -> Vec<(usize, bool)> {
        let aligned = self.prefill / 2 / self.page_rows * self.page_rows;
        [(aligned, true), (aligned + self.page_rows / 2 - 1, false)].into_iter().filter(|(cut, _)| (1..self.prefill).contains(cut)).collect()
    }
}

/// Decode `tokens` alone, `width` rows per step.
fn decode<R: Runner>(runner: &mut R, s: &mut R::Sequence, tokens: &[u32], width: usize, route: Route) -> Result<Rows> {
    let mut rows = Vec::with_capacity(tokens.len());
    for step in tokens.chunks(width) { rows.extend(runner.step(&mut [(&mut *s, step)], route)?); }
    Ok(rows)
}

/// One cold prefill in slot 0, in two calls when `split` is not zero.
fn prefill<R: Runner>(runner: &mut R, tokens: &[u32], split: usize, waves: usize, rows: usize, capacity: usize)
    -> Result<(R::Sequence, Outcome)> {
    let mut s = runner.open(0, capacity)?;
    if split > 0 { runner.prefill(&mut s, &tokens[..split], waves, 0)?; }
    let rows = runner.prefill(&mut s, &tokens[split..], waves, rows)?;
    let state = runner.state(&s)?;
    Ok((s, Outcome { rows, state }))
}

/// Prefill shapes, decode shapes and batches of the same rows.
pub fn shapes<R: Runner>(runner: &mut R, cases: &Cases, report: &mut Report) -> Result<()> {
    cases.validate_shapes()?;
    let (prompt, at, capacity) = (&cases.prompts[0], cases.prefill, cases.prefill + cases.decode);
    let (head, tail) = (&prompt[..at], &prompt[at..capacity]);
    let scored = at.min(cases.scored);

    let (mut s, reference) = prefill(runner, head, 0, 1, scored, capacity)?;
    let replayed = runner.replayed();
    let rows = decode(runner, &mut s, tail, 1, Route::Served)?;
    let decoded = Outcome { rows, state: runner.state(&s)? };
    runner.close(s)?;
    if cases.graphs { report.push(cases.name("the reference decode replays captured graphs"), true, unreplayed(runner, cases, replayed)); }
    report.output(cases.name(format!("prefill of {at} rows")), &reference);
    report.output(cases.name(format!("decode of {} rows", cases.decode)), &decoded);

    if cases.waves > 1 {
        let (s, run) = prefill(runner, head, 0, cases.waves, scored, capacity)?;
        runner.close(s)?;
        report.push(cases.name(format!("prefill with {} units in flight equals one", cases.waves)), true, differences(&run, &reference));
    }
    // The scheduler cuts a prompt into calls at page boundaries; only a restored prefix starts elsewhere.
    let one_route = cases.one_route_rows.filter(|&rows| cases.cuts_must_match && rows < at);
    let why = one_route.map_or(String::new(), |rows| format!(" ({at} rows: the programs keep one route up to {rows})"));
    for (split, gated) in cases.cuts() {
        let rows = scored.min(at - split);
        let (s, run) = prefill(runner, head, split, cases.waves, rows, capacity)?;
        runner.close(s)?;
        let expected = Outcome { rows: reference.rows[scored - rows..].to_vec(), state: reference.state.clone() };
        report.push(cases.name(format!("prefill in two calls, cut at row {split}{why}")), gated && cases.cuts_must_match && one_route.is_none(),
            [differences(&run, &expected), token_differences(&run.rows, &expected.rows)].concat());
    }
    // What the gate still covers then: a prompt whose units all take the one route, cut at its last page boundary and off
    // one. A prompt of less than a page has no boundary; it is cut in its middle, where a restored prefix may end, and gated.
    if let Some(short) = one_route.filter(|&rows| rows > 1) {
        let (head, scored) = (&head[..short], scored.min(short));
        let (s, whole) = prefill(runner, head, 0, 1, scored, capacity)?;
        runner.close(s)?;
        let aligned = (short - 1) / cases.page_rows * cases.page_rows;
        for (split, gated) in [(aligned, true), (short / 2, aligned == 0)] {
            if split == 0 || (split == aligned && short / 2 == aligned && !gated) { continue; }
            let rows = scored.min(short - split);
            let (s, run) = prefill(runner, head, split, cases.waves, rows, capacity)?;
            runner.close(s)?;
            let expected = Outcome { rows: whole.rows[scored - rows..].to_vec(), state: whole.state.clone() };
            report.push(cases.name(format!("prefill of {short} rows in two calls, cut at row {split}")), gated, differences(&run, &expected));
        }
    }

    let served = if cases.graphs { "graph" } else { "served" };
    let at = |width: usize| (width, Route::Served, format!("decode at {width} rows per step equals one row per step"));
    let eager_at = |width: usize| (width, Route::Eager, format!("eager decode at {width} rows per step equals {served} decode"));
    let mut widths = vec![(1, Route::Eager, format!("eager decode equals {served} decode"))];
    if cases.every_bucket {
        let buckets = crate::shared::decode_graph::effective_zero_waste_row_buckets(cases.decode_rows);
        widths.extend(buckets.into_iter().filter(|&bucket| bucket > 1).flat_map(|bucket| [at(bucket), eager_at(bucket)]));
    } else {
        widths.extend([at(NARROW_ROWS), at(cases.decode_rows), eager_at(cases.decode_rows)]);
    }
    for (width, route, name) in widths {
        // Fewer DECODE_ROWS than that have no such step.
        if width > cases.decode_rows { continue; }
        // A wide step runs once per decode, so its graphs replay only in a later decode.
        let mut found = Vec::new();
        for attempt in 1..=GRAPH_RUNS {
            let replayed = runner.replayed();
            let (mut s, _) = prefill(runner, head, 0, cases.waves, 1, capacity)?;
            let rows = decode(runner, &mut s, tail, width, route)?;
            let run = Outcome { rows, state: runner.state(&s)? };
            runner.close(s)?;
            found.extend(differences(&run, &decoded));
            if route == Route::Eager {
                if runner.replayed() != replayed { found.push("eager steps replayed graphs".to_owned()); }
                break;
            }
            let missing = unreplayed(runner, cases, replayed);
            if missing.is_empty() { break; }
            if attempt == GRAPH_RUNS { found.extend(missing); }
        }
        report.push(cases.name(name), true, found);
    }
    batch(runner, cases, decoded, report)
}

/// Every prompt alone, then all of them in one batch, at other slots and in a row order that
/// rotates every step.
fn batch<R: Runner>(runner: &mut R, cases: &Cases, first: Outcome, report: &mut Report) -> Result<()> {
    let count = cases.prompts.len();
    if count < 2 { return Ok(()); }
    let split = |i: usize| { let at = cases.prefilled(i); (&cases.prompts[i][..at], &cases.prompts[i][at..at + cases.decode]) };
    let mut alone = vec![first];
    for i in 1..count {
        let (head, tail) = split(i);
        let (mut s, _) = prefill(runner, head, 0, cases.waves, 1, head.len() + tail.len())?;
        let rows = decode(runner, &mut s, tail, 1, Route::Served)?;
        alone.push(Outcome { rows, state: runner.state(&s)? });
        runner.close(s)?;
    }
    let mut sequences = Vec::with_capacity(count);
    for i in 0..count {
        let (head, tail) = split(i);
        // Reversed slots: sequence 0, alone in slot 0 above, runs in the last one.
        let mut s = runner.open(count - 1 - i, head.len() + tail.len())?;
        runner.prefill(&mut s, head, cases.waves, 1)?;
        sequences.push(s);
    }
    let replayed = runner.replayed();
    let mut rows: Vec<Rows> = vec![Vec::new(); count];
    for step in 0..cases.decode {
        let mut inputs = sequences.iter_mut().enumerate().map(|(i, s)| (s, &split(i).1[step..step + 1])).collect::<Vec<_>>();
        inputs.rotate_left(step % count);
        let logits = runner.step(&mut inputs, Route::Served)?;
        ensure!(logits.len() == count, "a batch of {count} rows returned {} logits rows", logits.len());
        for (position, row) in logits.into_iter().enumerate() { rows[(position + step) % count].push(row); }
    }
    if cases.graphs { report.push(cases.name(format!("a batch of {count} replays captured graphs")), true, unreplayed(runner, cases, replayed)); }
    for (i, (s, rows)) in sequences.into_iter().zip(rows).enumerate() {
        let run = Outcome { rows, state: runner.state(&s)? };
        runner.close(s)?;
        report.push(cases.name(format!("sequence {i} in a batch of {count} equals it alone")), true, differences(&run, &alone[i]));
    }
    Ok(())
}

/// The first prompt in `slot`, which nothing has used since the launch, and again after another sequence has run there.
/// What that one left in the slot must not reach the next.
pub fn reuse<R: Runner>(runner: &mut R, cases: &Cases, slot: usize, report: &mut Report) -> Result<()> {
    cases.validate_shapes()?;
    let (at, capacity) = (cases.prefill, cases.prefill + cases.decode);
    ensure!(cases.prompts.len() > 1 && cases.prompts[1].len() >= capacity, "a reused slot needs a second prompt of {capacity} tokens");
    let mut run = |prompt: &[u32]| -> Result<Outcome> {
        let mut s = runner.open(slot, capacity)?;
        let mut rows = runner.prefill(&mut s, &prompt[..at], cases.waves, 1)?;
        rows.extend(decode(runner, &mut s, &prompt[at..capacity], 1, Route::Served)?);
        let state = runner.state(&s)?;
        runner.close(s)?;
        Ok(Outcome { rows, state })
    };
    let fresh = run(&cases.prompts[0])?;
    run(&cases.prompts[1])?;
    let again = run(&cases.prompts[0])?;
    report.push(cases.name("a sequence in a reused slot equals it in a fresh one"), true, differences(&again, &fresh));
    Ok(())
}

/// The first `rows` rows of every prompt (17 fewer for each next one) alone, then all of them packed into one unit.
/// `gated`: whether a pack must give the bits of its prompts alone. A launch whose prefill programs round by the size of
/// a unit only reports the difference, with both sizes.
pub fn packed<R: Packed>(runner: &mut R, cases: &Cases, rows: usize, gated: bool, report: &mut Report) -> Result<()> {
    let count = cases.prompts.len();
    ensure!(count > 1 && rows > 17 * (count - 1), "{count} prompts of up to {rows} rows are no pack");
    let head = |i: usize| cases.prompts[i].get(..rows - 17 * i).with_context(|| format!("prompt {i} has fewer than {rows} tokens"));
    let mut alone = Vec::with_capacity(count);
    for i in 0..count {
        let mut s = runner.open(0, head(i)?.len())?;
        let rows = runner.prefill_solo(&mut s, head(i)?)?;
        alone.push(Outcome { rows, state: runner.state(&s)? });
        runner.close(s)?;
    }
    // Reversed slots: prompt 0, alone in slot 0 above, is packed in the last one.
    let mut sequences = (0..count).map(|i| runner.open(count - 1 - i, head(i)?.len())).collect::<Result<Vec<_>>>()?;
    let mut inputs = Vec::with_capacity(count);
    for (i, s) in sequences.iter_mut().enumerate() { inputs.push((s, head(i)?)); }
    let logits = runner.prefill_packed(&mut inputs)?;
    let unit = (0..count).map(|i| rows - 17 * i).sum::<usize>();
    ensure!(logits.len() == count, "a pack of {count} prompts returned {} logits rows", logits.len());
    for (i, (s, row)) in sequences.into_iter().zip(logits).enumerate() {
        let run = Outcome { rows: vec![row], state: runner.state(&s)? };
        runner.close(s)?;
        let sizes = if gated { String::new() } else { format!(" ({} rows alone, {unit} in the pack)", rows - 17 * i) };
        report.push(cases.name(format!("prompt {i} packed with {} others equals it alone{sizes}", count - 1)), gated, differences(&run, &alone[i]));
    }
    Ok(())
}

/// Decodes the prompts `set` together in steps of proposed rows, `width` for each. Every row is kept, or with `partial`
/// a number that changes from step to step, none and all among them; the rejected rows carried other tokens than the ones
/// that follow, which the next step computes.
fn proposed<R: Proposer>(runner: &mut R, cases: &Cases, set: &[usize], width: usize, partial: bool) -> Result<Vec<Outcome>> {
    let split = |i: usize| { let at = cases.prefilled(i); (&cases.prompts[i][..at], &cases.prompts[i][at..at + cases.decode]) };
    let mut sequences = Vec::with_capacity(set.len());
    for (n, &i) in set.iter().enumerate() {
        let (head, tail) = split(i);
        let mut s = runner.open(set.len() - 1 - n, head.len() + tail.len())?;
        runner.prefill(&mut s, head, cases.waves, 1)?;
        sequences.push(s);
    }
    let (mut done, mut rows) = (vec![0; set.len()], vec![Rows::new(); set.len()]);
    for step in 0.. {
        // By sequence that still has rows: its place in `set`, the proposed tokens and how many of them are kept.
        let mut turns = Vec::new();
        for (n, &i) in set.iter().enumerate() {
            let (head, tail) = split(i);
            let take = width.min(cases.decode - done[n]).min(runner.proposal_room(&sequences[n]));
            if take == 0 { continue; }
            let keep = if partial { (step + n) % (take + 1) } else { take };
            let mut tokens = tail[done[n]..done[n] + take].to_vec();
            for (j, token) in tokens.iter_mut().enumerate().skip(keep) { *token = head[(done[n] + j) % head.len()]; }
            turns.push((n, tokens, keep));
        }
        if turns.is_empty() { break; }
        let mut inputs = Vec::with_capacity(turns.len());
        let mut open = sequences.iter_mut().enumerate().collect::<Vec<_>>();
        for (n, tokens, keep) in &turns {
            let at = open.iter().position(|(m, _)| m == n).expect("a sequence of the set");
            inputs.push((open.swap_remove(at).1, tokens.as_slice(), *keep));
        }
        let mut logits = runner.propose(&mut inputs)?.into_iter();
        for (n, tokens, keep) in &turns {
            let own = logits.by_ref().take(tokens.len()).collect::<Vec<_>>();
            ensure!(own.len() == tokens.len(), "a step of proposed rows returned too few logits rows");
            rows[*n].extend(own.into_iter().take(*keep));
            done[*n] += keep;
        }
    }
    sequences.into_iter().zip(rows).map(|(s, rows)| {
        let state = runner.state(&s)?;
        runner.close(s)?;
        Ok(Outcome { rows, state })
    }).collect()
}

/// Rows that a drafter would propose: kept, they are the rows that were final at once, and rejected, they leave nothing
/// behind, in their own sequence and in its neighbours of the step.
pub fn proposals<R: Proposer>(runner: &mut R, cases: &Cases, report: &mut Report) -> Result<()> {
    cases.validate_shapes()?;
    let count = cases.prompts.len();
    let mut alone = Vec::with_capacity(count);
    for i in 0..count {
        let at = cases.prefilled(i);
        let (mut s, _) = prefill(runner, &cases.prompts[i][..at], 0, cases.waves, 1, at + cases.decode)?;
        let rows = decode(runner, &mut s, &cases.prompts[i][at..at + cases.decode], 1, Route::Served)?;
        alone.push(Outcome { rows, state: runner.state(&s)? });
        runner.close(s)?;
    }
    let width = NARROW_ROWS.min(cases.decode_rows);
    let kept = proposed(runner, cases, &[0], width, false)?;
    report.push(cases.name("proposed rows that are all kept equal the same rows as final ones"), true, differences(&kept[0], &alone[0]));
    // A step of one row has none to reject beside its first.
    if width > 1 {
        let partly = proposed(runner, cases, &[0], width, true)?;
        report.push(cases.name("rows after a partial keep equal never having proposed the rejected ones"), true, differences(&partly[0], &alone[0]));
    }
    let width = NARROW_ROWS.min(cases.decode_rows / count);
    if count > 1 && width > 1 {
        let all = (0..count).collect::<Vec<_>>();
        for (i, run) in proposed(runner, cases, &all, width, true)?.iter().enumerate() {
            report.push(cases.name(format!("sequence {i} in a batch of {count}: rows after a partial keep equal never having proposed the rejected ones")),
                true, differences(run, &alone[i]));
        }
    }
    Ok(())
}

/// Retain and restore each `resume_at` prefix from each tier. The host tier keeps every
/// snapshot, so each case reads its own tokens: no earlier prefix matches them.
pub fn restores<R: Runner>(runner: &mut R, cases: &Cases, record: cuteafd_core::MlaKvLayout,
    report: &mut Report) -> Result<()> {
    restores_behind(runner, cases, record, 0, report)
}

/// As [`restores`], with snapshots where an answer ends: the last [`RESUME_DECODE`] rows before each `resume_at` are decoded
/// one by one, so the states are the decode steps' and the snapshot is a turn's.
pub fn restores_after_decode<R: Runner>(runner: &mut R, cases: &Cases, record: cuteafd_core::MlaKvLayout,
    report: &mut Report) -> Result<()> {
    restores_behind(runner, cases, record, RESUME_DECODE, report)
}

/// The cases of [`restores`], behind a prefill whose last `decoded` rows are decode steps.
fn restores_behind<R: Runner>(runner: &mut R, cases: &Cases, record: cuteafd_core::MlaKvLayout, decoded: usize,
    report: &mut Report) -> Result<()> {
    cases.validate_restores()?;
    ensure!(cases.resume_at.iter().all(|&at| at > decoded), "a snapshot behind {decoded} decoded rows needs a prompt before them");
    // Compare the rows on both sides of every BMS seal in the continuation.
    let prefill_rows = if record.is_bms() { RESUME_PREFILL } else { 1 };
    let mut shift = 0;
    for &tier in &cases.tiers {
        runner.retain_on(tier)?;
        for &at in &cases.resume_at {
            let prompt = &cases.prompts[0][shift..];
            shift += 1;
            let behind = if decoded == 0 { String::new() } else { format!(", the end of {decoded} decoded rows,") };
            let name = format!("restore at row {at}{behind} from the {} tier", tier.name());
            let name = cases.name(if record.is_bms() { format!("{} {name}", record.label()) } else { name });
            let capacity = at + RESUME_PREFILL + RESUME_DECODE;
            let (mut source, mut retained) = prefill(runner, &prompt[..at - decoded], 0, cases.waves, 1, capacity)?;
            if decoded > 0 {
                let rows = decode(runner, &mut source, &prompt[at - decoded..at], 1, Route::Served)?;
                retained = Outcome { rows: rows.into_iter().last().into_iter().collect(), state: runner.state(&source)? };
            }
            let last = retained.rows.first().context("retained prefix has no last row")?;
            if decoded == 0 { runner.retain(&source, &prompt[..at], last)?; } else { runner.retain_turn(&source, &prompt[..at], last)?; }
            let restore = |runner: &mut R, slot: usize, tokens: usize| -> Result<(R::Sequence, Vec<String>)> {
                let (s, rows, last) = runner.restore(slot, &prompt[..tokens], capacity)
                    .with_context(|| name.clone())?;
                ensure!(rows == at, "{name}: resumed at row {rows}");
                let expected = Outcome { rows: if tokens == at { retained.rows.clone() } else { vec![] },
                    state: retained.state.clone() };
                let run = Outcome { rows: last.into_iter().collect(), state: runner.state(&s)? };
                Ok((s, differences(&run, &expected)))
            };
            // The same prompt again (its last row is served from the snapshot), then a longer one.
            let (mut restored, differs) = restore(runner, 1, at)?;
            report.push(name.clone(), true, differs);

            // The source and the restored copy continue on their own pages.
            let mut runs = Vec::with_capacity(2);
            for s in [&mut source, &mut restored] {
                let mut rows = runner.prefill(s, &prompt[at..at + RESUME_PREFILL], cases.waves, prefill_rows)?;
                rows.extend(decode(runner, s, &prompt[at + RESUME_PREFILL..capacity], 1, Route::Served)?);
                runs.push(Outcome { rows, state: runner.state(s)? });
            }
            report.push(format!("{name}, then {RESUME_PREFILL} prefilled and {RESUME_DECODE} decoded rows"), true,
                differences(&runs[1], &runs[0]));
            runner.close(source)?;
            runner.close(restored)?;

            // Neither continuation wrote into the retained snapshot.
            let (again, differs) = restore(runner, 2, capacity)?;
            runner.close(again)?;
            report.push(format!("{name}, again after both continued"), true, differs);
        }
    }
    Ok(())
}

/// Every prompt's request goes on from one snapshot of the first prompt's prefix, each with rows of its own behind it, and
/// all of them are restored before any computes a row. Each must end as it does restored alone: a restore takes nothing
/// from the others and leaves nothing in them or in the snapshot. A request runs its rows in calls of its own on both
/// sides, so the same rows run in the same units and the bits must be equal on every launch.
pub fn restores_at_once<R: Runner>(runner: &mut R, cases: &Cases, report: &mut Report) -> Result<()> {
    cases.validate_restores()?;
    let (count, rest) = (cases.prompts.len(), RESUME_PREFILL + RESUME_DECODE);
    ensure!(count > 1, "restores at once need several prompts");
    let mut shift = 0;
    for &tier in &cases.tiers {
        runner.retain_on(tier)?;
        for &at in &cases.resume_at {
            let prompt = &cases.prompts[0][shift..];
            shift += 1;
            let (name, capacity) = (cases.name(format!("{count} restores at once at row {at} from the {} tier", tier.name())), at + rest);
            ensure!(cases.prompts.iter().all(|other| other.len() >= capacity), "{name}: every prompt needs {capacity} tokens");
            // Request `i` leaves the prefix with the text of prompt `i`.
            let request = |i: usize| [&prompt[..at], &cases.prompts[i][at..capacity]].concat();
            let (source, retained) = prefill(runner, &prompt[..at], 0, cases.waves, 1, capacity)?;
            runner.retain(&source, &prompt[..at], retained.rows.first().context("retained prefix has no last row")?)?;
            runner.close(source)?;
            let restore = |runner: &mut R, slot: usize, i: usize| -> Result<R::Sequence> {
                let (s, rows, _) = runner.restore(slot, &request(i), capacity).with_context(|| name.clone())?;
                ensure!(rows == at, "{name}: request {i} resumed at row {rows}");
                Ok(s)
            };
            let go_on = |runner: &mut R, s: &mut R::Sequence, i: usize| -> Result<Outcome> {
                let tokens = request(i);
                let mut rows = runner.prefill(s, &tokens[at..at + RESUME_PREFILL], cases.waves, 1)?;
                rows.extend(decode(runner, s, &tokens[at + RESUME_PREFILL..], 1, Route::Served)?);
                Ok(Outcome { rows, state: runner.state(s)? })
            };
            let mut alone = Vec::with_capacity(count);
            for i in 0..count {
                let mut s = restore(runner, 0, i)?;
                alone.push(go_on(runner, &mut s, i)?);
                runner.close(s)?;
            }
            // Reversed slots: request 0, alone in slot 0 above, goes into the last one.
            let together = (0..count).map(|i| restore(runner, count - 1 - i, i)).collect::<Result<Vec<_>>>()?;
            // Before any of them goes on, each has the state of the snapshot.
            let kept = Outcome { rows: Vec::new(), state: retained.state };
            let mut differs = Vec::with_capacity(count);
            for s in &together { differs.push(differences(&Outcome { rows: Vec::new(), state: runner.state(s)? }, &kept)); }
            for (i, (mut s, mut differs)) in together.into_iter().zip(differs).enumerate() {
                differs.extend(differences(&go_on(runner, &mut s, i)?, &alone[i]));
                runner.close(s)?;
                report.push(format!("{name}: request {i} equals it restored alone"), true, differs);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
