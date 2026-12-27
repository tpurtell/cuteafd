//! Paired fidelity reports and window-clustered non-inferiority statistics.
//! Statistics ported from Hugh Madden's MIT glm53f-afd v1.1.0 harness/klgate.py.
use crate::reference::{Fidelity, Position};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub schema: String,
    pub arm: String,
    pub checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    pub set_sha256: String,
    pub reference_sha256: String,
    pub tier: String,
    /// Never compare decode and prefill rows, or call a compact KL full-vocabulary.
    pub path_shape: String,
    pub kl_kind: String,
    pub verify_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<serde_json::Value>,
    #[serde(default, flatten)]
    pub reference_selection: Option<crate::fidelity_match::Resolution>,
    /// Informational split balance, separate from the comparison-stable dataset identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_balance: Option<serde_json::Value>,
    pub engine: String,
    pub settings: serde_json::Value,
    pub seconds: f64,
    pub score: Fidelity,
    /// Legacy manifest expectation, retained as provenance; tier bars decide the verdict.
    pub floor_top1: f64,
    pub floor_kl: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<crate::fidelity_precision::Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tripwire_expect: Option<crate::reference::TripwireExpect>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub pass: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_verdict: Option<Verdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_verdict: Option<Verdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_arm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_arm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<Decision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_pass: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_scope: Option<DecisionScope>,
    /// The rule used to produce this result; absent on archived comparisons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_policy: Option<PairedPolicy>,
    pub positions: usize,
    pub windows: usize,
    pub baseline_only: usize,
    pub candidate_only: usize,
    pub discordance: f64,
    pub top1_loss: f64,
    pub top1_upper95: f64,
    pub top1_se_bootstrap: f64,
    pub kl_delta: f64,
    pub kl_upper95: f64,
    pub kl_se_clustered: Option<f64>,
    pub mcnemar_p: f64,
    pub top1_margin: f64,
    pub kl_margin: f64,
    pub bootstrap: usize,
    pub seed: u64,
    pub absolute_pass: bool,
    pub tripwires: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_tripwires: Option<CalibratedTripwires>,
    /// Two quants of one reference root, not a precision switch on one checkpoint.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cross_checkpoint: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoints: Option<CrossCheckpoints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout_ab: Option<LayoutComparison>,
    /// Two declared kernel backends on one build, with every setting that differs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_ab: Option<Vec<LayoutDifference>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision { Pass, Fail, Inconclusive, Unqualified }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionScope { PathDiagnostic, PrecisionQualification }

/// Operator Ask #194: relax only the Standard-v2 top-1 uncertainty gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairedPolicy { StrictBothUpper95, StandardV2PointKlUpper95 }

impl PairedPolicy {
    pub fn for_tier(tier: &str) -> Self {
        if tier == crate::fidelity_dataset::STANDARD_TIER { Self::StandardV2PointKlUpper95 }
        else { Self::StrictBothUpper95 }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::StrictBothUpper95 => "Point margins inclusive; both upper95 strict.",
            Self::StandardV2PointKlUpper95 => "Point margins inclusive; KL upper95 strict; top-1 upper95 report-only.",
        }
    }

    fn decision(self, absolute_or_tripwire_failure: bool, enough_windows: bool,
        [top1_loss, kl_delta]: [f64; 2], [top_upper, kl_upper]: [f64; 2],
        [top1_margin, kl_margin]: [f64; 2]) -> Decision {
        if absolute_or_tripwire_failure || top1_loss > top1_margin || kl_delta > kl_margin { Decision::Fail }
        else if enough_windows && kl_upper < kl_margin
            && (self == Self::StandardV2PointKlUpper95 || top_upper < top1_margin) { Decision::Pass }
        else { Decision::Inconclusive }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PairingKind { SameCheckpoint, CrossCheckpoint, CodeChange, LayoutChange, KernelChange }

pub const PAIRED_MARGIN: f64 = 0.005;
pub const PAIRED_BOOTSTRAP: usize = 5000;
pub const PAIRED_SEED: u64 = 20260829;

/// The original evidence is retained, including every permitted changed key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutComparison {
    pub candidate: serde_json::Value,
    pub baseline: serde_json::Value,
    pub differences: Vec<LayoutDifference>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutDifference {
    pub key: String,
    pub candidate: Option<serde_json::Value>,
    pub baseline: Option<serde_json::Value>,
}

/// One arm's served checkpoint: its id and the snapshot revision that served it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointIdentity {
    pub checkpoint: String,
    pub revision: String,
}

/// Both checkpoints of a cross-checkpoint pair and the reference root both resolve to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossCheckpoints {
    pub reference_root: String,
    pub candidate: CheckpointIdentity,
    pub baseline: CheckpointIdentity,
}

/// How two runs pair. `SameCheckpoint` is a precision switch on one checkpoint;
/// `CrossCheckpoint` pairs two quants of one reference root on the same pinned set,
/// resolving each checkpoint's ancestry through `fidelity_match` against `hub`;
/// `CodeChange` is a code A/B: one checkpoint and identical server settings on two builds.
#[derive(Debug, Clone, Copy)]
pub enum Pairing<'a> {
    SameCheckpoint,
    CrossCheckpoint { hub: &'a Path },
    CodeChange,
    /// Identical checkpoint, precision and scoring evidence on two explicit layouts/builds.
    LayoutChange,
    /// One checkpoint and build whose arms name different kernel backends (`KERNEL_SETTING`).
    KernelChange,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripwireMetric {
    pub baseline: f64,
    pub candidate: f64,
    pub loss: f64,
    pub lower95: f64,
    pub upper95: f64,
    pub gross_margin: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedTripwires {
    pub confident_top1: Option<TripwireMetric>,
    pub top3: TripwireMetric,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullComparison {
    /// Precision-only for checked dual comparisons. Historical diagnostic outcomes are separate.
    pub pass: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_pass: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<Decision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing: Option<PairingKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_identity: Option<CheckpointIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_identity: Option<CheckpointIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_root: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cross_checkpoint: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoints: Option<CrossCheckpoints>,
    pub decode: Comparison,
    pub prefill: Comparison,
}

/// A full precision decision requires both scoring shapes from the same arms.
#[cfg(test)]
fn compare_full(
    a_decode: &Run, b_decode: &Run, a_prefill: &Run, b_prefill: &Run,
    bootstrap: usize, seed: u64,
) -> Result<FullComparison> {
    compare_full_paired(a_decode, b_decode, a_prefill, b_prefill, bootstrap, seed, Pairing::SameCheckpoint)
}

/// [`compare_full`] under an explicit pairing; each arm still keeps one checkpoint on both paths.
#[cfg(test)]
fn compare_full_paired(
    a_decode: &Run, b_decode: &Run, a_prefill: &Run, b_prefill: &Run,
    bootstrap: usize, seed: u64, pairing: Pairing,
) -> Result<FullComparison> {
    ensure!(a_decode.tier == "full", "both paths must use the full tier");
    dual_statistics(a_decode, b_decode, a_prefill, b_prefill, bootstrap, seed, pairing)
}

/// Common within-arm identity check for scored Full and Standard-v2 paths.
pub(crate) fn ensure_dual_arm_identity(decode: &Run, prefill: &Run) -> Result<()> {
    ensure!(decode.tier == prefill.tier, "scoring paths use different tiers");
    ensure!(decode.path_shape == "decode-shaped" && prefill.path_shape == "prefill-shaped",
        "dual decision requires decode and prefill scoring paths");
    ensure!(decode.arm == prefill.arm && decode.checkpoint == prefill.checkpoint
        && decode.set_sha256 == prefill.set_sha256 && decode.reference_sha256 == prefill.reference_sha256
        && decode.engine == prefill.engine && decode.settings == prefill.settings && decode.dataset == prefill.dataset
        && decode.family == prefill.family && decode.kl_kind == prefill.kl_kind
        && decode.reference_selection == prefill.reference_selection && decode.precision == prefill.precision
        && decode.floor_top1 == prefill.floor_top1 && decode.floor_kl == prefill.floor_kl,
        "scoring paths use different arms, references or server settings");
    ensure!(decode.tripwire_expect == prefill.tripwire_expect,
        "scoring paths use different calibrated tripwire expectations");
    Ok(())
}

fn dual_statistics(
    a_decode: &Run, b_decode: &Run, a_prefill: &Run, b_prefill: &Run,
    bootstrap: usize, seed: u64, pairing: Pairing,
) -> Result<FullComparison> {
    ensure!(a_decode.tier == b_decode.tier, "scoring paths use different tiers");
    ensure_dual_arm_identity(a_decode, a_prefill)?;
    ensure_dual_arm_identity(b_decode, b_prefill)?;
    let decode = compare_paired(a_decode, b_decode, PAIRED_MARGIN, PAIRED_MARGIN, bootstrap, seed, pairing)?;
    let prefill = compare_paired(a_prefill, b_prefill, PAIRED_MARGIN, PAIRED_MARGIN, bootstrap, seed, pairing)?;
    ensure!(decode.checkpoints == prefill.checkpoints, "scoring paths resolve to different checkpoints");
    Ok(FullComparison { pass: decode.pass && prefill.pass, diagnostic_pass: Some(decode.pass && prefill.pass),
        decision: None, tier: Some(a_decode.tier.clone()), pairing: Some(match pairing {
            Pairing::SameCheckpoint => PairingKind::SameCheckpoint, Pairing::CrossCheckpoint { .. } => PairingKind::CrossCheckpoint,
            Pairing::CodeChange => PairingKind::CodeChange, Pairing::LayoutChange => PairingKind::LayoutChange,
            Pairing::KernelChange => PairingKind::KernelChange,
        }), candidate_identity: None, baseline_identity: None, reference_root: None, cross_checkpoint: decode.cross_checkpoint,
        checkpoints: decode.checkpoints.clone(), decode, prefill })
}

/// Dual precision qualification requires authenticated panel coverage; no public unchecked bypass.
pub(crate) fn compare_dual_paired(
    a_decode: &Run, b_decode: &Run, a_prefill: &Run, b_prefill: &Run,
    panel: &crate::fidelity_dataset::VerifiedPanel, pairing: Pairing,
) -> Result<FullComparison> {
    for run in [a_decode, b_decode, a_prefill, b_prefill] {
        panel.verify(run)?;
        ensure!(run.schema == "cuteafd.fidelity.run/2", "unsupported run schema");
        snapshot_revision(run)?;
        ensure!(run.settings["build"]["commit"].as_str().is_some_and(|s| !s.is_empty()),
            "missing server build commit");
        ensure!(run.settings["model"] == run.checkpoint, "recorded served model differs");
        ensure!(run.family.as_deref() == run.settings["family"].as_str(), "recorded served family differs");
        let settings = run.settings["settings"].as_array().context("missing server settings array")?;
        ensure!(settings.iter().all(|s| s["source"].as_str().is_some_and(|source|
            matches!(source, "resolved" | "default" | "cli" | "env"))), "unresolved or invalid server setting source");
        if run.tier == crate::fidelity_dataset::STANDARD_TIER {
            let settings = serde_json::from_value::<Vec<crate::report::Setting>>(run.settings["settings"].clone())?;
            ensure!(crate::fidelity_dataset::prefill_admitted(&settings), "standard-v2 prefill scoring not admitted");
        }
    }
    ensure!(a_decode.family == b_decode.family, "dual comparison requires identical family");
    ensure!(a_prefill.verify_rows.is_none() && b_prefill.verify_rows.is_none(), "prefill verify_rows must be absent");
    let mut joint = dual_statistics(a_decode, b_decode, a_prefill, b_prefill,
        PAIRED_BOOTSTRAP, PAIRED_SEED, pairing)?;
    let eligible = a_decode.kl_kind == "qualified-top1024-plus-tail"
        && matches!(pairing, Pairing::SameCheckpoint | Pairing::CrossCheckpoint { .. });
    for comparison in [&mut joint.decode, &mut joint.prefill] {
        comparison.decision_scope = Some(DecisionScope::PrecisionQualification);
        if !eligible {
            comparison.pass = false;
            comparison.decision = Some(Decision::Unqualified);
        }
    }
    joint.candidate_identity = Some(CheckpointIdentity {checkpoint:a_decode.checkpoint.clone(), revision:snapshot_revision(a_decode)?});
    joint.baseline_identity = Some(CheckpointIdentity {checkpoint:b_decode.checkpoint.clone(), revision:snapshot_revision(b_decode)?});
    joint.reference_root = a_decode.dataset.as_ref().and_then(|d| d["root_checkpoint"]["id"].as_str()).map(str::to_owned);
    joint.pass = joint.decode.pass && joint.prefill.pass;
    joint.decision = Some(if !eligible { Decision::Unqualified } else if joint.pass { Decision::Pass }
        else if [joint.decode.decision, joint.prefill.decision].contains(&Some(Decision::Fail)) { Decision::Fail }
        else { Decision::Inconclusive });
    Ok(joint)
}

/// Cluster-robust SE of a ratio-of-sums token mean, using whole windows as clusters.
pub fn clustered_se(sums: &[f64], counts: &[usize]) -> Option<f64> {
    if sums.len() < 2 || sums.len() != counts.len() { return None; }
    let n = counts.iter().sum::<usize>() as f64;
    if n == 0.0 { return None; }
    let mean = sums.iter().sum::<f64>() / n;
    let residual = sums.iter().zip(counts).map(|(t, &c)| (t - c as f64 * mean).powi(2)).sum::<f64>();
    let g = sums.len() as f64;
    Some((g / (g - 1.0) * residual).sqrt() / n)
}

pub fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let h = (sorted.len() - 1) as f64 * q;
    let lo = h.floor() as usize;
    sorted[lo] + (sorted[(lo + 1).min(sorted.len() - 1)] - sorted[lo]) * (h - lo as f64)
}

// SplitMix64; reproducible independent of platform and without a serving RNG dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index(&mut self, n: usize) -> usize {
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        loop { let x = self.next(); if x >= threshold { return (x % n) as usize; } }
    }
}

/// Hugh's ratio-of-sums window-block bootstrap; a sampled window keeps every row.
pub fn block_bootstrap(stats: &[[f64; 2]], counts: &[usize], b: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut rng = Rng(seed);
    (0..b).map(|_| {
        let (mut sums, mut n) = ([0.0; 2], 0usize);
        for _ in stats {
            let i = rng.index(stats.len());
            n += counts[i];
            sums[0] += stats[i][0]; sums[1] += stats[i][1];
        }
        [sums[0] / n as f64, sums[1] / n as f64]
    }).collect()
}

fn erfc(x: f64) -> f64 {
    // Numerical Recipes approximation (absolute error < 1.3e-7).
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let value = t * (-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x < 0.0 { 2.0 - value } else { value.min(1.0) }
}

fn pairs(run: &Run) -> Result<BTreeMap<(String, usize), &Position>> {
    ensure!(run.schema == "cuteafd.fidelity.run/2", "unknown run schema");
    ensure!(run.score.missing == 0 && run.score.non_finite == 0, "run has missing or nonfinite rows");
    ensure!(run.score.positions == run.score.records.len(), "run position count differs from records");
    let mut out = BTreeMap::new();
    for p in &run.score.records {
        ensure!(p.finite && p.kl.is_finite() && p.nll.is_finite() && p.ref_nll.is_finite(), "nonfinite position");
        ensure!(p.role == "gen" || p.role == "ctx", "unknown role");
        ensure!(out.insert((p.window.clone(), p.position), p).is_none(), "duplicate position");
    }
    ensure!(!out.is_empty(), "no scored rows");
    Ok(out)
}

/// Family-scoped absolute scoring policy. No window IDs are special-cased.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScoringPolicy {
    #[default]
    CalibratedGenerated,
    /// TJ 2026-11-13, #1779: context is unscoreable across HF/reference/native;
    /// sensitivity-floor windows remain diagnostics, not independent vetoes.
    #[serde(rename = "minimax-generated-aggregate")]
    MiniMaxGeneratedAggregate,
}
impl ScoringPolicy {
    pub fn for_family(family: Option<&str>) -> Self {
        match family {
            Some("minimax_m3") => Self::MiniMaxGeneratedAggregate,
            _ => Self::CalibratedGenerated,
        }
    }
    /// Parse `scoring_policy` from a saved `verdict` JSON value.
    /// Null verdicts and objects with omitted or null `scoring_policy` preserve
    /// legacy `CalibratedGenerated` reports; non-object verdicts and present
    /// unknown or non-string `scoring_policy` values return `None`.
    pub fn from_verdict_value(verdict: &serde_json::Value) -> Option<Self> {
        let Some(object) = verdict.as_object() else {
            return verdict.is_null().then_some(Self::CalibratedGenerated);
        };
        match object.get("scoring_policy") {
            None | Some(serde_json::Value::Null) => Some(Self::CalibratedGenerated),
            Some(value) => serde_json::from_value(value.clone()).ok(),
        }
    }
    pub fn precision_label_for_verdicts(
        verdicts: &[&serde_json::Value],
        p: &crate::fidelity_precision::Precision,
    ) -> String {
        let mut resolved = Self::CalibratedGenerated;
        for verdict in verdicts {
            if verdict.is_null() {
                continue;
            }
            match Self::from_verdict_value(verdict) {
                Some(Self::MiniMaxGeneratedAggregate) => resolved = Self::MiniMaxGeneratedAggregate,
                Some(Self::CalibratedGenerated) => {}
                None => {
                    return format!(
                        "{} bpw experts · active bars: unresolved (unknown scoring policy)",
                        p.bpw_text()
                    );
                }
            }
        }
        resolved.precision_label(p)
    }
    pub fn aggregate_only(self) -> bool { self == Self::MiniMaxGeneratedAggregate }
    pub(crate) fn precision(self, p: &crate::fidelity_precision::Precision) -> Result<crate::fidelity_precision::Precision> {
        p.validate()?;
        // MiniMax's official checkpoint is NVFP4: TJ chose its bpw tier rather
        // than the otherwise-strict reference-root override. Keep that provenance.
        Ok(if self.aggregate_only() {
            crate::fidelity_precision::Precision::new(p.expert_bpw, &p.format, false, &p.source)?
        } else { p.clone() })
    }
    /// Render the active precision/tier label for cards, baseline bodies, and fidelity panels.
    /// For MiniMax, displays the active bpw-tier bars rather than the unused reference-root strict bar.
    pub fn precision_label(self, p: &crate::fidelity_precision::Precision) -> String {
        if self.aggregate_only() {
            let bpw = p.bpw_text();
            match self.precision(p) {
                Ok(effective) => {
                    let (top1, kl) = effective.tier.bars();
                    let tier = effective.tier.name();
                    format!(
                        "{bpw} bpw experts · active bars: {tier} (top-1 ≥ {:.0}%, KL ≤ {kl:.2}) via MiniMax generated-aggregate policy",
                        top1 * 100.0
                    )
                }
                Err(_) => format!(
                    "{bpw} bpw experts · active bars: unresolved (invalid precision metadata) via MiniMax generated-aggregate policy"
                ),
            }
        } else {
            p.label()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Verdict {
    pub pass: bool,
    #[serde(default)]
    pub scoring_policy: ScoringPolicy,
    #[serde(default)]
    pub informational: Vec<String>,
    pub generated: Fidelity,
    /// Informational only, including when it disagrees with generated rows.
    #[serde(default)]
    pub context: Fidelity,
    pub top1_min: f64,
    pub kl_max: f64,
    pub confident_top1_min: f64,
    pub top3_min: f64,
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Active gating tier name applied by `scoring_policy` (e.g. "4 to <6 bpw" for MiniMax).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_tier: Option<String>,
    /// Explicit disambiguation when `scoring_policy` uses different bars from the raw checkpoint `precision` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_bar_note: Option<String>,
}

/// One calibrated absolute verdict shared by the card, CLI and dashboard.
/// Bounds apply to generated rows; context/code rows remain in the report.
pub fn verdict(run: &Run) -> Verdict {
    let scoring_policy = ScoringPolicy::for_family(run.family.as_deref());
    let mut context = Fidelity::from_records(run.score.records.iter().filter(|p| p.role == "ctx").cloned().collect());
    let mut generated = Fidelity::from_records(run.score.records.iter().filter(|p| p.role == "gen").cloned().collect());
    let precision = run.precision.as_ref().ok_or("missing routed-expert precision/tier".to_owned())
        .and_then(|p| scoring_policy.precision(p).map_err(|e| e.to_string()));
    let (top1_bar, kl_bar) = precision.as_ref().map(|p| p.tier.bars()).unwrap_or((1.0, 0.0));
    let (top1_min, kl_max) = (top1_bar, kl_bar);
    let tier = precision.as_ref().map(|p| p.tier.name()).unwrap_or("unresolved");
    let (confident_top1_min, top3_min) = run.tripwire_expect.as_ref()
        .map_or((0.98, 0.99), |e| (e.confident_top1_min, e.top3_min));
    let mut reasons = Vec::new();
    if let Err(error) = &precision { reasons.push(error.clone()); }
    if run.score.missing > 0 || run.score.non_finite > 0 { reasons.push("missing or nonfinite rows".into()); }
    if generated.positions == 0 { reasons.push("no generated rows".into()); }
    if !run.floor_top1.is_finite() || !run.floor_kl.is_finite() || !top1_min.is_finite() || !kl_max.is_finite() || !confident_top1_min.is_finite() || !top3_min.is_finite() {
        reasons.push("nonfinite expectation".into());
    }
    if generated.top1 + 1e-12 < top1_min { reasons.push(format!("generated top-1 below {tier} tier bar {top1_bar:.2}")); }
    if !generated.kl.is_finite() || generated.kl > kl_max { reasons.push(format!("generated KL above {tier} tier bar {kl_bar:.2}")); }
    if !scoring_policy.aggregate_only() && generated.confident_top1.is_some_and(|v| v + 1e-12 < confident_top1_min) {
        reasons.push("confident top-1 below calibrated tripwire".into());
    }
    if !scoring_policy.aggregate_only() && generated.top3_contained + 1e-12 < top3_min { reasons.push("top-3 below calibrated tripwire".into()); }
    if !scoring_policy.aggregate_only() && generated.groups("window").values().any(|w| w.top1 + 1e-12 < 0.80) {
        reasons.push("generated window top-1 below 80% floor".into());
    }
    if let Some(dataset) = &run.dataset {
        if let Err(error) = crate::fidelity_dataset::ensure_valid_publication(
            dataset["repository"].as_str().unwrap_or(""), dataset["revision"].as_str().unwrap_or(""),
            dataset["config"].as_str().unwrap_or("")) {
            reasons.push(error.to_string());
        }
    }
    generated.records.clear();
    context.records.clear();
    let label = if let Some(note) = run.dataset.as_ref().and_then(crate::fidelity_dataset::recipe_deviation_note) {
        Some(format!("reference; common policy floor, not engine calibration; {note}"))
    } else if run.dataset.as_ref().is_some_and(|d| d["qualification"] == "reference") {
        Some("reference; common policy floor, not engine calibration".into())
    } else if run.dataset.as_ref().is_some_and(|d| d["qualification"] == "reference-only qualified") {
        Some("reference-only qualified; common policy floor, not engine calibration".into())
    } else {
        (run.tier == crate::fidelity_dataset::STANDARD_TIER).then(||
            run.dataset.as_ref().and_then(|d| d["standard_subset"]["mode"].as_str())
                .unwrap_or("standard-v2").to_string())
    };
    let active_tier = Some(tier.to_owned());
    let precision_bar_note = match (run.precision.as_ref(), precision.as_ref().ok()) {
        (Some(raw), Some(eff)) if raw.tier != eff.tier => Some(format!(
            "active verdict bars: {} tier (top-1 >= {:.2}, KL <= {:.2}) under minimax-generated-aggregate; \
             checkpoint precision block {} ({:.2} / {:.2}) is reference-root metadata only, not gated",
            eff.tier.name(), top1_bar, kl_bar, raw.tier.name(), raw.tier_top1_min, raw.tier_kl_max
        )),
        _ => None,
    };
    Verdict { pass: reasons.is_empty(), scoring_policy, informational: if scoring_policy.aggregate_only() {
        vec!["context rows".into(), "per-window metrics (including sensitivity-floor windows)".into(),
            "confident top-1 and top-3".into()]
    } else { vec!["context rows".into()] }, generated, context, top1_min, kl_max, confident_top1_min, top3_min, reasons, label, active_tier, precision_bar_note }
}

/// Shared native-golden report and CPU-only re-verdict of retained MiniMax rows.
/// The native adapter qualifies the fixed official NVFP4 expert format (4 bpw).
pub fn minimax_golden_report(score: Fidelity, provenance: serde_json::Value) -> Result<serde_json::Value> {
    ensure!(provenance["family"] == "minimax_m3", "not a MiniMax native golden report");
    ensure!(provenance["reference_manifest_sha256"] == crate::fidelity_dataset::MINIMAX_M3_MANIFEST_SHA256,
        "native golden requires the immutable MiniMax reference");
    let mut seen = std::collections::BTreeSet::new();
    ensure!(score.records.iter().all(|p| matches!(p.role.as_str(), "gen" | "ctx")
        && seen.insert((p.window.as_str(), p.position))), "unknown role or duplicate native golden row");
    ensure!(score.positions == score.records.len() && score.positions > 0,
        "native golden record count mismatch");
    let mut recomputed = Fidelity::from_records(score.records);
    recomputed.missing = score.missing;
    recomputed.non_finite = recomputed.non_finite.max(score.non_finite);
    let reference = provenance["reference_manifest_sha256"].as_str().context("missing reference identity")?;
    let run = Run { schema: "cuteafd.fidelity.run/2".into(), arm: "native-golden".into(),
        checkpoint: provenance["snapshot"].as_str().context("missing checkpoint identity")?.into(),
        family: Some("minimax_m3".into()), set_sha256: reference.into(), reference_sha256: reference.into(),
        tier: "quick".into(), path_shape: "prefill-shaped".into(), kl_kind: "reference-only-top1024-plus-tail".into(),
        verify_rows: None, dataset: None, reference_selection: None, standard_balance: None,
        engine: "cuteafd".into(), settings: provenance.clone(), seconds: 0.0, score: recomputed,
        floor_top1: 0.95, floor_kl: 0.03,
        precision: Some(crate::fidelity_precision::Precision::new(4.0, "nvfp4", true,
            "official MiniMax native NVFP4 W4A4 experts")?), tripwire_expect: None };
    let decision = verdict(&run);
    Ok(serde_json::json!({"schema":"cuteafd.minimax.golden/1", "kl_kind":"top1024+tail",
        "provenance":provenance, "score":run.score, "qualified":decision.pass, "verdict":decision,
        "per_window":crate::panels::fidelity::window_summaries(&run)}))
}

/// Precision switches: the only settings a same-checkpoint pair may change. Scheduling,
/// layout and unknown knobs stay fixed. GLM 5.3 Flash's kda-state (its KDA recurrent
/// state's storage) and target-head (the target LM head's GEMM) change numerics only.
/// CUTEAFD_SPARK_PREFILL_REPLY_FORMAT selects the Spark expert reply's wire encoding.
/// `fp8-prefill` changes activation precision over already-resident FP8 weights;
/// `exl3-prefill` the FITQ dense core's prefill activations (A8 or exact A16), `exl3-decode` its decode activations.
const PRECISION_SETTINGS: &[&str] = &["CUTEAFD_V41_FP8_HEAD", "fp8-head", "kda-fp8", "fp8-prefill", "CUTEAFD_FP8_PREFILL",
    "exl3-prefill", "CUTEAFD_EXL3_PREFILL", "exl3-decode", "CUTEAFD_EXL3_DECODE",
    "fp8-decode", "fp8-prefill-w8a8", "fp8-scales", "fp8-o-proj", "mtp-fp8-head", "mla-kv-cache", "gqa-kv-cache", "swa-kv-cache", "kv-format", "expert-input", "kda-state", "target-head",
    "ergo-expert-input", "CUTEAFD_ERGO_EXPERT_INPUT",
    "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT", "CUTEAFD_SPARK_DECODE_REPLY_FORMAT",
    "spark-prefill-reply-format", "spark-decode-reply-format",
    "spark-prefill-reply-format-explicit", "spark-decode-reply-format-explicit",
    "CUTEAFD_SPARK_REPLY_TRANSFORM", "spark-reply-transform",
    "core-view", "core-view-fingerprint", "core-fp8-recipe", "CUTEAFD_CORE_VIEW"];

/// Quant selection: settings a cross-checkpoint pair may also change, beside the precision
/// switches. Exact names only; each one picks which weights serve, nothing else.
const QUANT_SELECTION_SETTINGS: &[&str] = &[
    // The served checkpoint snapshot (the same path as the server's top-level snapshot).
    "snapshot",
    // MC original dtype is checkpoint identity, not a same-checkpoint precision switch.
    "core-original-dtype",
    // Which published EXLR8 expert manifest (per-expert bit allocation) the native arm loads.
    "exlr8-manifest",
];

/// Top-level server fields naming the checkpoint, which differ between two checkpoints by
/// definition: the served model id and the snapshot path.
const QUANT_SELECTION_SERVER_FIELDS: &[&str] = &["model", "snapshot"];

/// Kernel backends that compute the same thing with different arithmetic. Only a declared kernel
/// A/B (`Pairing::KernelChange`) may change them. Exact name and values only.
const KERNEL_SETTING: &str = "CUTEAFD_ERGO_SPARK_EXL3";
const KERNEL_BACKENDS: &[&str] = &["grouped", "rank"];

/// Deployment-only settings any pair may change: the listen address, the console
/// unlock-link command (which embeds that port), and the memory observer context file path.
/// None of these reaches a scored row. [`DUMP_ROOT_SETTING`] names the folder the scored rows are written to
/// and read from; its path may differ, but both arms must set it or neither.
const DEPLOYMENT_SETTINGS: &[&str] = &["listen", "CUTEAFD_CONSOLE_LINK_COMMAND", "CUTEAFD_OBSERVER_CONTEXT_FILE",
    DUMP_ROOT_SETTING];
const DUMP_ROOT_SETTING: &str = "CUTEAFD_PROBE_DUMP_ROOT";

/// The Spark workers' endpoints, `host:port` separated by commas. The ports are deployment; the
/// hosts, their number and their order are the layout.
const PEERS_SETTING: &str = "peers";

/// `value` without its ports, or as it is when an entry is not `host:port`.
fn peer_hosts(value: &serde_json::Value) -> serde_json::Value {
    let hosts = value.as_str().and_then(|peers| peers.split(',').map(|peer| peer.rsplit_once(':')
        .filter(|(host, port)| !host.is_empty() && port.parse::<u16>().is_ok()).map(|(host, _)| host))
        .collect::<Option<Vec<_>>>());
    hosts.map_or_else(|| value.clone(), |hosts| serde_json::json!(hosts))
}

/// Precision settings that change how much device memory is left: a compact core view is smaller,
/// and FITQ INT8 prefill or decode needs other scratch than A16. The KV pool the server sizes from the rest
/// differs too, so `CAPACITY_SETTINGS` may change beside one of these, and only then. On its own
/// (or beside a KV format change) a pool change refuses.
const CAPACITY_CHANGING_SETTINGS: &[&str] = &["core-view", "core-view-fingerprint", "CUTEAFD_CORE_VIEW",
    "exl3-prefill", "CUTEAFD_EXL3_PREFILL", "exl3-decode", "CUTEAFD_EXL3_DECODE"];
const CAPACITY_SETTINGS: &[&str] = &["pool-tokens"];

/// The values a run's server recorded for `name` (normally one; duplicates are checked later).
fn setting_values<'a>(server: &'a serde_json::Value, name: &str) -> Vec<&'a serde_json::Value> {
    server["settings"].as_array().into_iter().flatten()
        .filter(|s| s["name"].as_str() == Some(name)).map(|s| &s["value"]).collect()
}

// Layout/topology and non-numeric endpoint metadata only. Precision, reply format,
// speculation, concurrency and unknown keys remain identical and fail closed.
const LAYOUT_SETTINGS: &[&str] = &["split-device", "rtx-gpus", "peers", "spark-count",
    "local-experts", "rtx-expert-layers", "attention-placement", "index-cache",
    "embedding-placement", "replay-records", "prefill-rows", "prefill-span-rows", "prefill-waves",
    "route-source",
    "listen", "CUTEAFD_CONSOLE_LINK_COMMAND", "CUTEAFD_OBSERVER_CONTEXT_FILE", DUMP_ROOT_SETTING];

/// `kv-format` names the records and, in its `tp=` part, how the ranks share them. Only that part
/// is layout: the name without it, or `None` unless it has exactly one part that names a [`cuteafd_core::KvSplit`].
fn kv_format_without_layout(name: &str) -> Option<String> {
    let (layout, records): (Vec<_>, Vec<_>) = name.split('/').partition(|part| part.starts_with("tp="));
    matches!(layout[..], [one] if one["tp=".len()..].parse::<cuteafd_core::KvSplit>().is_ok()).then(|| records.join("/"))
}

fn layout_settings(server: &serde_json::Value) -> Result<serde_json::Value> {
    let mut value = server.clone();
    let object = value.as_object_mut().context("missing server settings")?;
    object.remove("build");
    if let Some(settings) = object.get_mut("settings") {
        let mut fixed = BTreeMap::new();
        for setting in settings.as_array().context("server settings must be an array")? {
            let name = setting["name"].as_str().filter(|s| !s.is_empty()).context("setting name missing")?;
            let value = setting.get("value").context("setting value missing")?;
            if let Some(previous) = fixed.insert(name.to_owned(), value.clone()) {
                ensure!(previous == *value, "server setting {name} has conflicting values");
            }
        }
        *settings = serde_json::to_value(fixed)?;
    }
    Ok(value)
}

/// Target KV cache format settings whose change under `POOL_TOKENS=auto` scales
/// `pool-tokens` alongside the KV cache record encoding in `kv-format`.
/// Admitted only under explicit `--layout-ab` (`Pairing::LayoutChange`), never
/// under default same-checkpoint pairing.
const KV_CACHE_FORMAT_SETTINGS: &[&str] = &["gqa-kv-cache", "swa-kv-cache", "mla-kv-cache"];

fn is_valid_pool_tokens(value: &Option<serde_json::Value>) -> bool {
    match value {
        Some(serde_json::Value::String(s)) => !s.is_empty() && s.parse::<u64>().is_ok(),
        Some(serde_json::Value::Number(n)) => n.as_u64().is_some(),
        _ => false,
    }
}

fn kv_record_geometry(value: &str) -> Option<&str> {
    if let Some(open) = value.find('[') {
        let rest = &value[open..];
        if open == 0 || !rest.ends_with(']') || rest.len() <= 2 {
            return None;
        }
        let inner = &rest[1..rest.len() - 1];
        if inner.contains('[') || inner.contains(']') {
            return None;
        }
        Some(rest)
    } else if value.contains(']') || value.is_empty() {
        None
    } else {
        Some("")
    }
}

/// Extract the layout- and KV-encoding-invariant parts of a canonical `PrefixIdentity`
/// `kv-format` string (`schema/kv=…[/swa=…]/draft=…/tp=…[/geometry=…][/rht128=…][/companion=…]`).
/// Keeps `schema`, the `[…]` KV head geometry, `draft=…`, `geometry=…`, and `companion=…`
/// strictly fixed, while validating `tp=<KvSplit>`, optional `swa=…`, and optional 64-hex `rht128=…`.
fn kv_format_kv_ab_invariants(name: &str) -> Option<(&str, &str, &str, Option<&str>, Option<&str>)> {
    let mut parts = name.split('/');
    let schema = parts.next().filter(|s| !s.is_empty() && !s.contains('='))?;
    let mut kv_geom: Option<&str> = None;
    let mut has_swa = false;
    let mut draft: Option<&str> = None;
    let mut has_tp = false;
    let mut geometry: Option<&str> = None;
    let mut has_rht128 = false;
    let mut companion: Option<&str> = None;
    for part in parts {
        if let Some(val) = part.strip_prefix("kv=") {
            if kv_geom.is_some() { return None; }
            kv_geom = Some(kv_record_geometry(val)?);
        } else if let Some(val) = part.strip_prefix("swa=") {
            if has_swa || kv_record_geometry(val).is_none() { return None; }
            has_swa = true;
        } else if let Some(val) = part.strip_prefix("draft=") {
            if draft.is_some() || val.is_empty() { return None; }
            draft = Some(val);
        } else if let Some(val) = part.strip_prefix("tp=") {
            if has_tp || val.parse::<cuteafd_core::KvSplit>().is_err() { return None; }
            has_tp = true;
        } else if let Some(val) = part.strip_prefix("geometry=") {
            if geometry.is_some() || val.is_empty() { return None; }
            geometry = Some(val);
        } else if let Some(val) = part.strip_prefix("rht128=") {
            let valid_hex = val.len() == 64 && val.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c));
            if has_rht128 || !valid_hex { return None; }
            has_rht128 = true;
        } else if let Some(val) = part.strip_prefix("companion=") {
            if companion.is_some() || val.is_empty() { return None; }
            companion = Some(val);
        } else {
            return None;
        }
    }
    if !has_tp { return None; }
    Some((schema, kv_geom?, draft?, geometry, companion))
}

fn kv_format_layout_and_kv_compatible(a: &str, b: &str) -> bool {
    let plain = |s: &str| {
        !s.is_empty()
            && !s.contains('/')
            && s.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b':' | b'-' | b'_'))
    };
    if plain(a) && plain(b) {
        return true;
    }
    match (kv_format_kv_ab_invariants(a), kv_format_kv_ab_invariants(b)) {
        (Some(ia), Some(ib)) => ia == ib,
        _ => false,
    }
}

fn layout_comparison(a: &Run, b: &Run) -> Result<LayoutComparison> {
    let (mut candidate, mut baseline) = (layout_settings(&a.settings)?, layout_settings(&b.settings)?);
    let mut differences = Vec::new();
    if a.settings.get("build") != b.settings.get("build") {
        differences.push(LayoutDifference { key: "build".into(), candidate: a.settings.get("build").cloned(),
            baseline: b.settings.get("build").cloned() });
    }
    for key in LAYOUT_SETTINGS {
        let av = candidate.get_mut("settings").and_then(|s| s.as_object_mut()).and_then(|s| s.remove(*key));
        let bv = baseline.get_mut("settings").and_then(|s| s.as_object_mut()).and_then(|s| s.remove(*key));
        if *key == DUMP_ROOT_SETTING && (av.is_some() || bv.is_some()) {
            ensure!([&av, &bv].into_iter().all(|v| v.as_ref().and_then(serde_json::Value::as_str)
                .is_some_and(|path| !path.is_empty())), "layout A/B requires a nonempty {key} on both arms or neither");
        }
        if av != bv { differences.push(LayoutDifference { key: (*key).into(), candidate: av, baseline: bv }); }
    }
    let mut kv_cache_changed = false;
    for key in KV_CACHE_FORMAT_SETTINGS {
        let av = candidate.get("settings").and_then(|s| s.get(*key)).cloned();
        let bv = baseline.get("settings").and_then(|s| s.get(*key)).cloned();
        if av != bv {
            let valid_kv_change = match (
                av.as_ref().and_then(serde_json::Value::as_str),
                bv.as_ref().and_then(serde_json::Value::as_str),
            ) {
                (Some(a_str), Some(b_str)) => match (
                    cuteafd_core::canonical_kv_value(key, a_str),
                    cuteafd_core::canonical_kv_value(key, b_str),
                ) {
                    (Some(ca), Some(cb)) => ca != cb,
                    _ => false,
                },
                _ => false,
            };
            if valid_kv_change {
                candidate.get_mut("settings").and_then(|s| s.as_object_mut()).map(|s| s.remove(*key));
                baseline.get_mut("settings").and_then(|s| s.as_object_mut()).map(|s| s.remove(*key));
                kv_cache_changed = true;
                differences.push(LayoutDifference { key: (*key).into(), candidate: av, baseline: bv });
            }
        }
    }
    if kv_cache_changed {
        for key in CAPACITY_SETTINGS {
            let av = candidate.get("settings").and_then(|s| s.get(*key)).cloned();
            let bv = baseline.get("settings").and_then(|s| s.get(*key)).cloned();
            if av != bv && is_valid_pool_tokens(&av) && is_valid_pool_tokens(&bv) {
                candidate.get_mut("settings").and_then(|s| s.as_object_mut()).map(|s| s.remove(*key));
                baseline.get_mut("settings").and_then(|s| s.as_object_mut()).map(|s| s.remove(*key));
                differences.push(LayoutDifference { key: (*key).into(), candidate: av, baseline: bv });
            }
        }
    }
    let kv_format = |server: &serde_json::Value| server["settings"]["kv-format"].as_str().map(str::to_owned);
    if let (Some(av), Some(bv)) = (kv_format(&candidate), kv_format(&baseline)) {
        if av != bv {
            let allowed = if kv_cache_changed {
                kv_format_layout_and_kv_compatible(&av, &bv)
            } else {
                let records = kv_format_without_layout(&av);
                records.is_some() && records == kv_format_without_layout(&bv)
            };
            if allowed {
                for server in [&mut candidate, &mut baseline] { server["settings"]["kv-format"] = serde_json::Value::Null; }
                differences.push(LayoutDifference { key: "kv-format".into(), candidate: Some(av.into()), baseline: Some(bv.into()) });
            }
        }
    }
    ensure!(candidate == baseline, "layout A/B runs differ outside the explicit layout allow-list (including precision, reply or speculation settings)");
    ensure!(a.settings.get("snapshot").and_then(|v| v.as_str()).is_some_and(|v| !v.is_empty()),
        "layout A/B requires the pinned checkpoint snapshot");
    Ok(LayoutComparison { candidate: serde_json::to_value(a)?, baseline: serde_json::to_value(b)?, differences })
}

/// The one value a run's server recorded for `name`: identical duplicates are one value,
/// differing ones are refused.
fn single_setting<'a>(server: &'a serde_json::Value, name: &str) -> Result<Option<&'a serde_json::Value>> {
    let values = setting_values(server, name);
    ensure!(values.windows(2).all(|pair| pair[0] == pair[1]), "server setting {name} has conflicting values");
    Ok(values.first().copied())
}

/// The kernel change a kernel A/B declares, then every precision setting that also changed.
/// Reports record the requested backend, not the one that ran, so each arm must state it.
fn kernel_differences(a: &Run, b: &Run) -> Result<Vec<LayoutDifference>> {
    let difference = |key: &str, candidate: Option<&serde_json::Value>, baseline: Option<&serde_json::Value>|
        LayoutDifference { key: key.into(), candidate: candidate.cloned(), baseline: baseline.cloned() };
    let backend = |run: &Run| -> Result<serde_json::Value> {
        let value = single_setting(&run.settings, KERNEL_SETTING)?
            .with_context(|| format!("kernel A/B needs {KERNEL_SETTING} set explicitly on both arms"))?;
        ensure!(value.as_str().is_some_and(|v| KERNEL_BACKENDS.contains(&v)),
            "kernel A/B: unknown {KERNEL_SETTING} value {value}");
        Ok(value.clone())
    };
    let (candidate, baseline) = (backend(a)?, backend(b)?);
    ensure!(candidate != baseline, "kernel A/B runs both set {KERNEL_SETTING} to {candidate}");
    let mut differences = vec![difference(KERNEL_SETTING, Some(&candidate), Some(&baseline))];
    for key in PRECISION_SETTINGS {
        let (candidate, baseline) = (single_setting(&a.settings, key)?, single_setting(&b.settings, key)?);
        if candidate != baseline { differences.push(difference(key, candidate, baseline)); }
    }
    Ok(differences)
}

fn comparison_settings(server: &serde_json::Value, cross_checkpoint: bool) -> Result<serde_json::Value> {
    let mut normalized = server.clone();
    ensure!(normalized.is_object(), "missing server settings");
    if let Some(settings) = normalized.get_mut("settings") {
        // A name stored twice is one setting when both copies carry the same value
        // (older servers listed a launch spelling and the resolved mode). Differing
        // values are a conflict: there is no rule for which copy served.
        let mut seen = BTreeMap::new();
        let mut fixed = BTreeMap::new();
        for setting in settings.as_array().context("server settings must be an array")? {
            let name = setting.get("name").and_then(|v| v.as_str()).context("setting name missing")?;
            ensure!(!name.is_empty(), "empty server setting name");
            let value = setting.get("value").context("setting value missing")?;
            if let Some(previous) = seen.get(name) {
                ensure!(previous == value, "server setting {name} has conflicting values {previous} and {value}");
                continue;
            }
            seen.insert(name.to_owned(), value.clone());
            if name == DUMP_ROOT_SETTING && value.as_str() != Some("") { fixed.insert(name.to_owned(), true.into()); }
            // A listed name may also be absent on one arm (an option only one checkpoint takes).
            if !PRECISION_SETTINGS.contains(&name) && !DEPLOYMENT_SETTINGS.contains(&name)
                && !(cross_checkpoint && QUANT_SELECTION_SETTINGS.contains(&name)) {
                fixed.insert(name.to_owned(), if name == PEERS_SETTING { peer_hosts(value) } else { value.clone() });
            }
        }
        *settings = serde_json::to_value(fixed)?;
    }
    if cross_checkpoint {
        let object = normalized.as_object_mut().unwrap();
        for field in QUANT_SELECTION_SERVER_FIELDS { object.remove(*field); }
    }
    Ok(normalized)
}

/// The snapshot revision a run's server reports: the hub `snapshots/<revision>` leaf.
pub(crate) fn snapshot_revision(run: &Run) -> Result<String> {
    let snapshot = run.settings["snapshot"].as_str()
        .with_context(|| format!("{} records no served snapshot", run.checkpoint))?;
    let path = Path::new(snapshot);
    ensure!(path.parent().and_then(Path::file_name).is_some_and(|name| name == "snapshots"),
        "{} snapshot {snapshot} is not a hub snapshots/<revision> path", run.checkpoint);
    let revision = path.file_name().context("snapshot revision")?.to_string_lossy();
    ensure!(revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "snapshot revision must be lowercase 40-hex");
    Ok(revision.into_owned())
}

/// Both checkpoints must resolve through `fidelity_match` to one reference root, and that
/// root must be the logit root of the pinned publication both runs scored against.
fn cross_checkpoints(a: &Run, b: &Run, hub: &Path) -> Result<CrossCheckpoints> {
    let dataset = a.dataset.as_ref().context("cross-checkpoint pairing requires a pinned published dataset")?;
    let publication = crate::fidelity_match::PUBLICATIONS.iter()
        .find(|p| dataset["repository"] == crate::fidelity_dataset::REPOSITORY
            && dataset["revision"] == p.revision && dataset["config"] == p.config)
        .with_context(|| format!("cross-checkpoint pairing requires a pinned publication, not {}@{} {}",
            dataset["repository"], dataset["revision"], dataset["config"]))?;
    let mut sides = Vec::new();
    for run in [a, b] {
        let snapshot = run.settings["snapshot"].as_str().map(Path::new);
        let resolved = crate::fidelity_match::resolve_in(&run.checkpoint, snapshot, hub)
            .with_context(|| format!("cannot resolve {} through fidelity_match", run.checkpoint))?;
        if let Some(recorded) = &run.reference_selection {
            ensure!(recorded.reference_root == resolved.reference_root && recorded.revision == resolved.revision && recorded.config == resolved.config,
                "{} scored against reference root {} but resolves to {} (or revision/config differs)", run.checkpoint,
                recorded.reference_root, resolved.reference_root);
        }
        sides.push((CheckpointIdentity { checkpoint: run.checkpoint.clone(), revision: snapshot_revision(run)? },
            resolved.reference_root));
    }
    let (baseline, baseline_root) = sides.pop().unwrap();
    let (candidate, candidate_root) = sides.pop().unwrap();
    ensure!(candidate_root == publication.root && baseline_root == publication.root,
        "cross-checkpoint runs must resolve to the dataset's reference root {}: candidate {} resolves to {}, baseline {} resolves to {}",
        publication.root, candidate.checkpoint, candidate_root, baseline.checkpoint, baseline_root);
    Ok(CrossCheckpoints { reference_root: publication.root.into(), candidate, baseline })
}

pub fn compare(a: &Run, b: &Run, top1_margin: f64, kl_margin: f64, bootstrap: usize, seed: u64) -> Result<Comparison> {
    compare_paired(a, b, top1_margin, kl_margin, bootstrap, seed, Pairing::SameCheckpoint)
}

/// [`compare`] under an explicit pairing. Statistics and bars are the same for both.
pub fn compare_paired(a: &Run, b: &Run, top1_margin: f64, kl_margin: f64, bootstrap: usize, seed: u64,
    pairing: Pairing) -> Result<Comparison> {
    ensure!(top1_margin.is_finite() && top1_margin > 0.0 && kl_margin.is_finite() && kl_margin > 0.0,
        "margins must be positive and finite");
    ensure!(bootstrap >= 100, "at least 100 bootstrap replicates required");
    // A code A/B scores both arms with the same estimator against the same reference, so
    // a reference-only set's uncalibrated estimator error cancels in the paired difference.
    let code_change = matches!(pairing, Pairing::CodeChange);
    for run in [a, b] {
        ensure!(code_change || (run.kl_kind != "reference-only-top1024-plus-tail"
            && !run.dataset.as_ref().is_some_and(|d| d["qualification"] == "reference-only qualified")),
            "reference-only qualified datasets lack paired engine calibration");
        if let Some(dataset) = &run.dataset {
            crate::fidelity_dataset::ensure_valid_publication(
                dataset["repository"].as_str().unwrap_or(""),
                dataset["revision"].as_str().unwrap_or(""),
                dataset["config"].as_str().unwrap_or(""))?;
        }
    }
    ensure!(!a.checkpoint.is_empty() && !a.set_sha256.is_empty() && !a.reference_sha256.is_empty(), "missing provenance");
    let cross = matches!(pairing, Pairing::CrossCheckpoint { .. });
    if cross {
        ensure!(!b.checkpoint.is_empty() && a.set_sha256 == b.set_sha256 && a.reference_sha256 == b.reference_sha256,
            "runs use different sets or references");
    } else {
        ensure!(a.checkpoint == b.checkpoint && a.set_sha256 == b.set_sha256 && a.reference_sha256 == b.reference_sha256,
            "runs use different checkpoints, sets or references");
    }
    ensure!(ScoringPolicy::for_family(a.family.as_deref()) == ScoringPolicy::for_family(b.family.as_deref()),
        "runs use different family scoring policies");
    ensure!(a.tier == b.tier && a.path_shape == b.path_shape && a.kl_kind == b.kl_kind && a.verify_rows == b.verify_rows && a.dataset == b.dataset,
        "runs use different tiers, scoring shapes, KL estimators or verify widths");
    ensure!(cross || a.precision == b.precision, "same-checkpoint runs use different routed-expert precision/tier");
    let layout = matches!(pairing, Pairing::LayoutChange);
    let kernel = matches!(pairing, Pairing::KernelChange);
    let code = code_change || layout;
    ensure!(a.engine == b.engine && (code || a.settings.get("build") == b.settings.get("build"))
        && (cross || a.settings.get("snapshot") == b.settings.get("snapshot")), "runs use different engines, builds or snapshots");
    let checkpoints = match pairing {
        Pairing::SameCheckpoint | Pairing::CodeChange | Pairing::LayoutChange | Pairing::KernelChange => None,
        Pairing::CrossCheckpoint { hub } => Some(cross_checkpoints(a, b, hub)?),
    };
    // A kernel A/B lists every difference it allows, so its capacity stays fixed.
    let capacity_changed = !kernel && CAPACITY_CHANGING_SETTINGS.iter()
        .any(|name| setting_values(&a.settings, name) != setting_values(&b.settings, name));
    let settings = |run: &Run| -> Result<serde_json::Value> {
        let mut value = comparison_settings(&run.settings, cross)?;
        if code { value.as_object_mut().unwrap().remove("build"); }
        // The keys that change it are PRECISION_SETTINGS, already dropped above;
        // only the capacity they derive is dropped here, and only when they differ.
        if let Some(fixed) = value.get_mut("settings").and_then(|s| s.as_object_mut()).filter(|_| capacity_changed) {
            for name in CAPACITY_SETTINGS { fixed.remove(*name); }
        }
        if let Some(fixed) = value.get_mut("settings").and_then(|s| s.as_object_mut()).filter(|_| kernel) {
            fixed.remove(KERNEL_SETTING);
        }
        Ok(value)
    };
    let layout_ab = if layout { Some(layout_comparison(a, b)?) } else { None };
    let kernel_ab = if kernel { Some(kernel_differences(a, b)?) } else { None };
    ensure!(layout || settings(a)? == settings(b)?, "{}",
        if cross { "runs use different server settings outside the precision and quant-selection lists" }
        else { "runs use different nonprecision server settings" });
    ensure!(matches!(a.path_shape.as_str(), "decode-shaped" | "prefill-shaped"), "unknown scoring shape");
    ensure!(matches!(a.tier.as_str(), "full" | "standard-v2") || a.path_shape == "decode-shaped",
        "Quick and legacy Standard must be decode-shaped");
    ensure!(matches!(a.tier.as_str(), "quick" | "standard" | "standard-v2" | "full"), "unknown tier");
    if a.tier != "quick" {
        let pinned = a.dataset.as_ref().is_some_and(|d| d["revision"].as_str().is_some_and(|r|
            r.len() == 40 && r.bytes().all(|c| c.is_ascii_hexdigit())));
        ensure!(a.kl_kind == "full-vocabulary" || (pinned && (matches!(a.kl_kind.as_str(),
            "qualified-top1024-plus-tail" | "reference-top1024-plus-tail")
            || (code && a.kl_kind == "reference-only-top1024-plus-tail"))),
            "full tier requires full-vocabulary or revision-pinned qualified top1024 KL");
    }
    let (pa, pb) = (pairs(a)?, pairs(b)?);
    ensure!(pa.keys().collect::<Vec<_>>() == pb.keys().collect::<Vec<_>>(), "runs score different rows");
    let mut by_window: BTreeMap<String, ([f64; 2], usize)> = BTreeMap::new();
    let (mut a_only, mut b_only) = (0usize, 0usize);
    for (key, x) in &pa {
        let y = pb[key];
        ensure!(x.role == y.role && x.block == y.block && x.bucket == y.bucket && x.reference_argmax == y.reference_argmax
            && x.ref_nll == y.ref_nll && x.confident == y.confident, "row metadata differ at {key:?}");
        if x.role != "gen" { continue; }
        a_only += usize::from(x.agree && !y.agree);
        b_only += usize::from(!x.agree && y.agree);
        let (sums, count) = by_window.entry(key.0.clone()).or_default();
        sums[0] += f64::from(y.agree) - f64::from(x.agree);
        sums[1] += x.kl - y.kl;
        *count += 1;
    }
    ensure!(!by_window.is_empty(), "no assistant-generated positions");
    let stats: Vec<_> = by_window.values().map(|v| v.0).collect();
    let counts: Vec<_> = by_window.values().map(|v| v.1).collect();
    let n = counts.iter().sum::<usize>();
    let loss = (b_only as f64 - a_only as f64) / n as f64;
    let kl_delta = stats.iter().map(|s| s[1]).sum::<f64>() / n as f64;
    let reps = block_bootstrap(&stats, &counts, bootstrap, seed);
    let top_reps: Vec<_> = reps.iter().map(|s| s[0]).collect();
    let kl_reps: Vec<_> = reps.iter().map(|s| s[1]).collect();
    let mean = top_reps.iter().sum::<f64>() / bootstrap as f64;
    let se = (top_reps.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (bootstrap - 1) as f64).sqrt();
    let top_upper = loss + 1.6448536269514722 * se;
    let kl_upper = quantile(&kl_reps, 0.95);
    ensure!([loss, kl_delta, se, top_upper, kl_upper].iter().all(|x| x.is_finite()), "nonfinite paired statistics");
    let discordant = a_only + b_only;
    let chi2 = if discordant > 0 { ((a_only.abs_diff(b_only) as f64 - 1.0).max(0.0)).powi(2) / discordant as f64 } else { 0.0 };
    let candidate_verdict = verdict(a);
    let baseline_verdict = verdict(b);
    let absolute_pass = candidate_verdict.pass && baseline_verdict.pass;
    let mut tripwires = Vec::new();
    ensure!(a.tripwire_expect == b.tripwire_expect, "runs use different calibrated tripwire expectations");
    let aggregate_only = ScoringPolicy::for_family(a.family.as_deref()).aggregate_only();
    let calibrated_tripwires = if aggregate_only {
        None
    } else if let Some(expect) = &a.tripwire_expect {
        ensure!([expect.confident_top1_min, expect.top3_min].iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x))
            && expect.confident_drop_margin == 0.01 && expect.top3_drop_margin == 0.005,
            "invalid calibrated tripwire thresholds or gross margins");
        for (name, r) in [("candidate", a), ("baseline", b)] {
            let f = Fidelity::from_records(r.score.records.iter().filter(|p| p.role == "gen").cloned().collect());
            if f.confident_top1.is_some_and(|v| v + 1e-12 < expect.confident_top1_min) {
                tripwires.push(format!("{name}: confident top1 below family calibrated minimum"));
            }
            if f.top3_contained + 1e-12 < expect.top3_min {
                tripwires.push(format!("{name}: top3 containment below family calibrated minimum"));
            }
        }
        let metric = |confident_only: bool, margin: f64| -> Option<TripwireMetric> {
            let mut windows: BTreeMap<&str, ([f64; 2], usize)> = BTreeMap::new();
            let (mut baseline, mut candidate) = (0usize, 0usize);
            for (key, x) in &pa {
                if x.role != "gen" || (confident_only && !x.confident) { continue; }
                let y = pb[key];
                let (av, bv) = if confident_only { (x.agree, y.agree) } else { (x.top3_contained, y.top3_contained) };
                baseline += usize::from(bv); candidate += usize::from(av);
                let (sum, count) = windows.entry(&key.0).or_default();
                sum[0] += f64::from(bv) - f64::from(av);
                *count += 1;
            }
            if windows.is_empty() { return None; }
            let stats: Vec<_> = windows.values().map(|v| v.0).collect();
            let counts: Vec<_> = windows.values().map(|v| v.1).collect();
            let count = counts.iter().sum::<usize>() as f64;
            let samples: Vec<_> = block_bootstrap(&stats, &counts, bootstrap, seed).iter().map(|s| s[0]).collect();
            Some(TripwireMetric { baseline: baseline as f64 / count, candidate: candidate as f64 / count,
                loss: (baseline as f64 - candidate as f64) / count,
                lower95: quantile(&samples, 0.05), upper95: quantile(&samples, 0.95), gross_margin: margin })
        };
        let confident = metric(true, expect.confident_drop_margin);
        let top3 = metric(false, expect.top3_drop_margin).context("missing generated top3 rows")?;
        if confident.as_ref().is_some_and(|m| m.lower95 > m.gross_margin) {
            tripwires.push("paired confident top1 drop exceeds 1 point beyond noise".into());
        }
        if top3.lower95 > top3.gross_margin {
            tripwires.push("paired top3 containment drop exceeds 0.5 point beyond noise".into());
        }
        Some(CalibratedTripwires { confident_top1: confident, top3 })
    } else {
        // Frozen legacy runs retain their original constants and verdicts.
        for (name, r) in [("candidate", a), ("baseline", b)] {
            let f = Fidelity::from_records(r.score.records.iter().filter(|p| p.role == "gen").cloned().collect());
            if f.confident_top1.is_some_and(|v| v + 1e-12 < 0.98) { tripwires.push(format!("{name}: confident top1 <98%")); }
            if f.top3_contained + 1e-12 < 0.99 { tripwires.push(format!("{name}: reference top3 containment <99%")); }
        }
        None
    };
    let code = |r: &Run| Fidelity::from_records(r.score.records.iter().filter(|p| p.block == "C").cloned().collect());
    let (ac, bc) = (code(a), code(b));
    if !aggregate_only && ac.positions > 0 && ac.nll - bc.nll > 0.01 { tripwires.push("human code NLL increases >0.01 nat".into()); }
    // One cluster cannot estimate window uncertainty. Never certify by silently treating it as zero.
    let enough_windows = by_window.len() >= 2;
    let absolute_or_tripwire_failure = !absolute_pass || !tripwires.is_empty();
    if !enough_windows { tripwires.push("insufficient windows for clustered uncertainty".into()); }
    let policy = PairedPolicy::for_tier(&a.tier);
    let decision = policy.decision(absolute_or_tripwire_failure, enough_windows, [loss, kl_delta],
        [top_upper, kl_upper], [top1_margin, kl_margin]);
    let pass = decision == Decision::Pass;
    Ok(Comparison { pass, candidate_verdict: Some(candidate_verdict), baseline_verdict: Some(baseline_verdict),
        candidate_arm: Some(a.arm.clone()), baseline_arm: Some(b.arm.clone()),
        decision: Some(decision), diagnostic_pass: Some(pass), decision_scope: Some(DecisionScope::PathDiagnostic),
        paired_policy: Some(policy),
        positions: n, windows: by_window.len(), baseline_only: b_only, candidate_only: a_only,
        discordance: discordant as f64 / n as f64, top1_loss: loss, top1_upper95: top_upper,
        top1_se_bootstrap: se, kl_delta, kl_upper95: kl_upper,
        kl_se_clustered: clustered_se(&stats.iter().map(|s| s[1]).collect::<Vec<_>>(), &counts),
        mcnemar_p: if discordant == 0 { 1.0 } else { erfc((chi2 / 2.0).sqrt()) },
        top1_margin, kl_margin, bootstrap, seed, absolute_pass, tripwires, calibrated_tripwires,
        cross_checkpoint: cross, checkpoints, layout_ab, kernel_ab })
}

#[cfg(any(test, feature = "test-support"))]
pub mod test_support {
    use super::*;

    /// Shared scored-row generator for verdict and report tests.
    pub fn run(windows: usize, rows: usize) -> Run {
        let records = (0..windows).flat_map(|w| (0..rows).map(move |p| Position {
            window: w.to_string(), block: "A".into(), bucket: "0-2K".into(), role: "gen".into(), position: p,
            agree: true, confident: true, top3_contained: true, agree_text: true, finite: true,
            kl: 0.01, nll: 0.5, ref_nll: 0.5, argmax: 1, reference_argmax: 1,
        })).collect();
        Run { schema: "cuteafd.fidelity.run/2".into(), arm: "test".into(), checkpoint: "checkpoint".into(), family: None,
            set_sha256: "set".into(), reference_sha256: "reference".into(), tier: "full".into(),
            path_shape: "decode-shaped".into(), kl_kind: "full-vocabulary".into(), verify_rows: Some(8), dataset: None, reference_selection: None, standard_balance: None,
            engine: "test".into(), settings: serde_json::json!({}), seconds: 0.0,
            score: Fidelity::from_records(records), floor_top1: 0.9, floor_kl: 0.06,
            precision: Some(crate::fidelity_precision::Precision::new(2.0, "exl3", false, "test").unwrap()), tripwire_expect: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_support::run;

    fn tier_run(bpw: f64, root: bool, top1: f64, kl: f64) -> Run {
        let mut r = run(1, 10000);
        r.precision = Some(crate::fidelity_precision::Precision::new(bpw, "test", root, "test").unwrap());
        r.floor_top1 = 0.91; r.floor_kl = 0.06;
        for p in &mut r.score.records {
            p.agree = p.position < (top1 * 10000.0).round() as usize;
            p.confident = p.agree;
            // A single nonzero entry makes the mean exactly the requested KL.
            p.kl = if p.position == 0 { kl * 10000.0 } else { 0.0 };
        }
        r
    }

    #[test]
    fn minimax_aggregate_policy_does_not_relax_any_other_family() {
        let mut r = run(10, 100);
        r.precision = Some(crate::fidelity_precision::Precision::new(4.0, "nvfp4", true, "test").unwrap());
        for p in &mut r.score.records {
            p.agree = p.window != "0" || p.position < 60;
            p.top3_contained = false;
            p.kl = 0.04;
        }
        let mut ctx = r.score.records[0].clone();
        ctx.role = "ctx".into(); ctx.window = "context".into(); ctx.kl = 100.0; ctx.agree = false;
        r.score.records.push(ctx);
        r.score = Fidelity::from_records(r.score.records);
        for family in [None, Some("deepseek_v41"), Some("deepseek_v4"), Some("glm5"), Some("glm5_flash"),
            Some("kimi"), Some("mimo_v2"), Some("qwen4"), Some("qwen3_5"), Some("step5"),
            Some("muse_spark"), Some("mistral_large4"), Some("not-minimax")] {
            r.family = family.map(str::to_owned);
            let v = verdict(&r);
            assert_eq!(v.scoring_policy, ScoringPolicy::CalibratedGenerated);
            assert!(!v.pass);
            assert_eq!((v.top1_min, v.kl_max), (0.95, 0.03));
            assert_eq!(v.active_tier.as_deref(), Some("strict"));
            assert_eq!(v.precision_bar_note, None);
            assert!(v.reasons.iter().any(|s| s.contains("80% floor")));
            assert!(v.reasons.iter().any(|s| s.contains("top-3")));
        }
        r.family = Some("minimax_m3".into());
        let v = verdict(&r);
        assert!(v.pass, "{:?}", v.reasons);
        assert_eq!((v.top1_min, v.kl_max), (0.93, 0.05));
        assert_eq!(v.active_tier.as_deref(), Some("4 to <6 bpw"));
        let note = v.precision_bar_note.as_deref().expect("MiniMax verdict must disambiguate active vs precision-block bars");
        assert!(note.contains("4 to <6 bpw") && note.contains("0.93") && note.contains("0.05")
            && note.contains("strict") && note.contains("0.95") && note.contains("0.03") && note.contains("not gated"), "{note}");
        let p = r.precision.as_ref().unwrap();
        let mm_label = ScoringPolicy::MiniMaxGeneratedAggregate.precision_label(p);
        assert!(mm_label.contains("4 to <6 bpw") && mm_label.contains("93%") && mm_label.contains("0.05")
            && !mm_label.contains("strict tier") && !mm_label.contains("reference-root format"), "{mm_label}");
        assert_eq!(ScoringPolicy::CalibratedGenerated.precision_label(p), p.label());
        assert_eq!(v.context.positions, 1);
        assert_eq!(v.context.kl, 100.0);
        assert_eq!(serde_json::to_value(&v).unwrap()["scoring_policy"], "minimax-generated-aggregate");
        let panel = crate::panels::fidelity::record(&r, None);
        assert_eq!(panel["verdict"]["pass"], true);
        assert!(panel["verdict"]["informational"].as_array().unwrap().len() >= 2);
        assert!(panel["per_window"]["0"]["top1"].as_f64().unwrap() < 0.80);
        assert!(compare(&r, &r, 0.005, 0.005, 100, 1).unwrap().pass);
        for error in ["missing", "nonfinite", "precision", "aggregate", "empty"] {
            let mut bad = r.clone();
            match error {
                "missing" => bad.score.missing = 1,
                "nonfinite" => bad.score.non_finite = 1,
                "precision" => bad.precision = None,
                "aggregate" => for p in &mut bad.score.records { p.kl = 0.051; },
                _ => bad.score = Fidelity::default(),
            }
            assert!(!verdict(&bad).pass, "{error}");
        }
    }

    #[test]
    fn minimax_invalid_precision_fails_verdict_and_labels_bars_unresolved() {
        let mut r = run(10, 100);
        r.family = Some("minimax_m3".into());
        let mut bad_precision = crate::fidelity_precision::Precision::new(4.0, "nvfp4", true, "test").unwrap();
        // Mismatched tier vs reference-root / bpw identity: must fail validation.
        bad_precision.tier = crate::fidelity_precision::Tier::Low;
        r.precision = Some(bad_precision.clone());
        let v = verdict(&r);
        assert!(!v.pass);
        assert_eq!(v.active_tier.as_deref(), Some("unresolved"));
        assert_eq!(v.precision_bar_note, None);
        assert!(v.reasons.iter().any(|s| s.contains("tier disagrees")), "{:?}", v.reasons);
        let label = ScoringPolicy::MiniMaxGeneratedAggregate.precision_label(&bad_precision);
        assert!(label.contains("unresolved"), "{label}");
        for forbidden in ["93%", "0.05", "95%", "0.03", "90%", "0.08", "4 to <6 bpw", "strict tier"] {
            assert!(!label.contains(forbidden), "{forbidden} must not appear in unresolved label: {label}");
        }
    }

    #[test]
    fn from_verdict_value_preserves_legacy_default_and_marks_unknown_policy_unresolved() {
        let p = crate::fidelity_precision::Precision::new(4.0, "nvfp4", true, "test").unwrap();
        // Known variants parse cleanly.
        let calibrated = serde_json::json!({"pass": true, "scoring_policy": "calibrated-generated"});
        let minimax = serde_json::json!({"pass": true, "scoring_policy": "minimax-generated-aggregate"});
        assert_eq!(ScoringPolicy::from_verdict_value(&calibrated), Some(ScoringPolicy::CalibratedGenerated));
        assert_eq!(ScoringPolicy::from_verdict_value(&minimax), Some(ScoringPolicy::MiniMaxGeneratedAggregate));
        assert_eq!(ScoringPolicy::precision_label_for_verdicts(&[&calibrated], &p), p.label());
        assert!(ScoringPolicy::precision_label_for_verdicts(&[&minimax], &p).contains("4 to <6 bpw"));

        // Omitted or null scoring_policy preserves legacy calibrated display.
        let legacy_omitted = serde_json::json!({"pass": true});
        let legacy_null = serde_json::json!({"pass": true, "scoring_policy": null});
        assert_eq!(ScoringPolicy::from_verdict_value(&legacy_omitted), Some(ScoringPolicy::CalibratedGenerated));
        assert_eq!(ScoringPolicy::from_verdict_value(&legacy_null), Some(ScoringPolicy::CalibratedGenerated));
        assert_eq!(ScoringPolicy::precision_label_for_verdicts(&[&legacy_omitted], &p), p.label());
        assert_eq!(ScoringPolicy::precision_label_for_verdicts(&[&legacy_null], &p), p.label());
        assert_eq!(ScoringPolicy::precision_label_for_verdicts(&[], &p), p.label());

        // Present unknown string, unexpected non-string scoring_policy, or non-object non-null verdict
        // returns None and renders unresolved with no bar numbers.
        for bad in [
            serde_json::json!({"pass": true, "scoring_policy": "future_policy_v9"}),
            serde_json::json!({"pass": true, "scoring_policy": ""}),
            serde_json::json!({"pass": true, "scoring_policy": 42}),
            serde_json::json!({"pass": true, "scoring_policy": true}),
            serde_json::json!({"pass": true, "scoring_policy": ["minimax-generated-aggregate"]}),
            serde_json::json!({"pass": true, "scoring_policy": {"name": "calibrated-generated"}}),
            serde_json::json!("not-an-object"),
            serde_json::json!(42),
            serde_json::json!(true),
            serde_json::json!(["pass"]),
        ] {
            assert_eq!(ScoringPolicy::from_verdict_value(&bad), None, "{bad}");
            let label = ScoringPolicy::precision_label_for_verdicts(&[&bad], &p);
            assert!(label.contains("unresolved"), "{bad} -> {label}");
            for forbidden in ["93%", "0.05", "95%", "0.03", "strict tier", "reference-root format"] {
                assert!(!label.contains(forbidden), "{forbidden} leaked for {bad}: {label}");
            }
            // One unknown or non-object verdict among multiple verdicts also fails closed to unresolved.
            let mixed = ScoringPolicy::precision_label_for_verdicts(&[&calibrated, &bad], &p);
            assert!(mixed.contains("unresolved"), "{bad} -> {mixed}");
        }
    }

    #[test]
    fn archived_non_minimax_pairs_keep_the_default_policy() {
        let archived = run(2, 100);
        let mut current = archived.clone();
        current.family = Some("qwen4".into());
        assert!(compare(&current, &archived, 0.005, 0.005, 100, 1).unwrap().pass);
        current.family = Some("minimax_m3".into());
        assert!(compare(&current, &archived, 0.005, 0.005, 100, 1).unwrap_err()
            .to_string().contains("different family scoring policies"));
    }

    #[test]
    fn native_golden_rescore_recomputes_rows_and_rejects_wrong_family() {
        let mut r = run(2, 100);
        for p in &mut r.score.records { p.kl = 0.04; }
        let provenance = serde_json::json!({"family":"minimax_m3", "snapshot":"snapshot",
            "reference_manifest_sha256":crate::fidelity_dataset::MINIMAX_M3_MANIFEST_SHA256});
        r.score.kl = 100.0; // Stored aggregate values are never trusted on replay.
        let report = minimax_golden_report(r.score.clone(), provenance.clone()).unwrap();
        assert_eq!(report["qualified"], true);
        assert_eq!(report["verdict"]["kl_max"], 0.05);
        assert!(report["verdict"]["generated"]["kl"].as_f64().unwrap() < 0.041);
        let mut wrong = provenance.clone(); wrong["family"] = "glm5".into();
        assert!(minimax_golden_report(r.score.clone(), wrong).is_err());
        r.score.positions += 1;
        assert!(minimax_golden_report(r.score.clone(), provenance.clone()).is_err());
        r.score.positions -= 1; r.score.records[0].finite = false;
        assert_eq!(minimax_golden_report(r.score.clone(), provenance).unwrap()["qualified"], false);
    }

    #[test]
    fn every_tier_bar_is_inclusive_and_rejects_the_next_value() {
        for (bpw, top1, kl) in [(2.0, 0.90, 0.08), (3.0, 0.93, 0.06), (4.0, 0.93, 0.05), (6.0, 0.95, 0.03)] {
            let at = tier_run(bpw, false, top1, kl);
            // The expected bars and the adjacent inputs are independent of
            // Precision::bars(), the paired comparator and its preconditions.
            let v = verdict(&at);
            assert_eq!((v.top1_min, v.kl_max), (top1, kl));
            assert_eq!(v.generated.positions, 10000);
            assert!((v.generated.top1 - top1).abs() < 1e-12);
            assert!((v.generated.kl - kl).abs() < 1e-12);
            assert!(v.pass, "{:?}", v.reasons);
            let below = verdict(&tier_run(bpw, false, top1 - 0.0001, kl));
            assert!(!below.pass);
            assert_eq!(below.reasons.len(), 1);
            assert!(below.reasons[0].contains("generated top-1 below"));
            let above = verdict(&tier_run(bpw, false, top1, kl + 1e-8));
            assert!(!above.pass);
            assert_eq!(above.reasons.len(), 1);
            assert!(above.reasons[0].contains("generated KL above"));
        }
    }

    #[test]
    fn published_regressions_use_tier_bars_not_flat_era_manifest_floors() {
        for (name, bpw, root, top1, kl, pass) in [
            ("Kimi", 2.0, false, 0.926, 0.0626, true),
            ("V4 Pro", 2.0, false, 0.920, 0.0605, true),
            ("V4.1 NVFP4", 4.0, false, 0.936, 0.0655, false),
            ("GLM Flash", 3.25, false, 0.9525, 0.0389, true),
            ("Qwen4 K3", 3.0, false, 0.9525, 0.0510, true),
            ("V4 Flash", 8.0, true, 0.9658, 0.0123, true),
        ] {
            let r = tier_run(bpw, root, top1, kl);
            assert_eq!(verdict(&r).pass, pass, "{name}: {:?}", verdict(&r).reasons);
        }
        let mut r = tier_run(4.25, false, 0.94, 0.045);
        r.floor_top1 = 0.99; r.floor_kl = 0.04;
        assert!(verdict(&r).pass, "legacy manifest values are recorded, not applied");
        let saved = serde_json::to_value(&r).unwrap();
        assert_eq!(saved["precision"]["expert_bpw"], 4.25);
        assert_eq!(saved["precision"]["tier"], "mid");
        assert_eq!(saved["floor_kl"], 0.04);
        assert_eq!(serde_json::to_value(verdict(&r)).unwrap()["kl_max"], 0.05);
    }

    #[test]
    fn missing_or_inconsistent_saved_precision_fails_closed() {
        let mut r = tier_run(4.0, false, 1.0, 0.0);
        r.precision.as_mut().unwrap().tier = crate::fidelity_precision::Tier::Low;
        let v = verdict(&r);
        assert!(!v.pass);
        assert_eq!(v.active_tier.as_deref(), Some("unresolved"));
        assert_eq!(v.reasons.len(), 1);
        // All rows are good; only missing or inconsistent precision can veto.
        r.precision = None;
        let v = verdict(&r);
        assert!(!v.pass);
        assert_eq!(v.reasons, ["missing routed-expert precision/tier"]);
        assert!((v.generated.top1 - 1.0).abs() < 1e-12);
        assert_eq!(v.generated.kl, 0.0);
    }

    #[test]
    fn absolute_generated_window_floor_is_inclusive_and_isolated() {
        // A single 80% window passes; a single 79% window fails while aggregate
        // top-1, KL, confident top-1 and top-3 all remain above their bars.
        for (correct, expected) in [(80, true), (79, false)] {
            let mut r = run(10, 100);
            for p in &mut r.score.records {
                p.agree = p.window != "0" || p.position < correct;
                p.confident = p.agree;
            }
            r.score = Fidelity::from_records(r.score.records);
            let v = verdict(&r);
            assert_eq!(v.generated.positions, 1000);
            assert!((v.generated.top1 - (900.0 + correct as f64) / 1000.0).abs() < 1e-12);
            assert!((v.generated.confident_top1.unwrap() - 1.0).abs() < 1e-12);
            assert!((v.generated.top3_contained - 1.0).abs() < 1e-12);
            assert!(v.generated.kl < 0.08);
            assert_eq!(v.pass, expected, "{:?}", v.reasons);
            if expected {
                assert!(v.reasons.is_empty());
            } else {
                assert_eq!(v.reasons, ["generated window top-1 below 80% floor"]);
            }
        }
    }

    #[test]
    fn absolute_nonfinite_expectations_and_missing_rows_fail_closed() {
        // Legacy manifest floors are provenance rather than active bars, but a
        // malformed/non-finite floor must still fail an otherwise perfect run.
        let good = tier_run(4.0, false, 1.0, 0.0);
        assert!(verdict(&good).pass);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for top1 in [true, false] {
                let mut r = good.clone();
                if top1 { r.floor_top1 = value; } else { r.floor_kl = value; }
                let v = verdict(&r);
                assert!(!v.pass);
                assert_eq!(v.reasons, ["nonfinite expectation"]);
            }
        }
        for missing in [true, false] {
            let mut r = good.clone();
            if missing { r.score.missing = 1; } else { r.score.non_finite = 1; }
            let v = verdict(&r);
            assert!(!v.pass);
            assert_eq!(v.reasons, ["missing or nonfinite rows"]);
        }
    }

    #[test]
    fn standard_shares_full_decode_verdict_and_rejects_prefill() {
        let full = run(8,512);
        let mut standard = full.clone(); standard.tier = "standard".into();
        assert_eq!(verdict(&full).pass, verdict(&standard).pass);
        assert!(compare(&standard,&standard,0.005,0.005,100,1).unwrap().pass);
        standard.path_shape = "prefill-shaped".into();
        assert!(compare(&standard,&standard,0.005,0.005,100,1).is_err());
        let mut bad = full.clone(); bad.floor_top1 = f64::NAN;
        assert!(!verdict(&bad).pass);
        bad = full.clone(); bad.score.missing = 1; assert!(!verdict(&bad).pass);
        bad = full; bad.dataset = Some(serde_json::json!({"repository":crate::fidelity_dataset::REPOSITORY,
            "revision":crate::fidelity_dataset::RETIRED_FLASH_REVISION,"config":crate::fidelity_dataset::RETIRED_FLASH_CONFIG}));
        let rejected = verdict(&bad);
        assert!(!rejected.pass);
        assert!(rejected.reasons.iter().any(|reason| reason.contains(crate::fidelity_dataset::FLASH_CONFIG)));
        assert!(compare(&bad, &bad, 0.005, 0.005, 100, 1).is_err());
    }

    #[test]
    fn standard_v2_labels_fallback_and_refuses_legacy_or_other_mode_pairing() {
        let mut old = run(8,512); old.tier = "standard".into();
        let mut split = old.clone(); split.tier = crate::fidelity_dataset::STANDARD_TIER.into();
        assert!(compare(&split,&old,0.005,0.005,100,1).is_err());
        split.dataset = Some(serde_json::json!({"standard_subset":{"mode":"32 decode / 32 prefill"}}));
        assert!(compare(&split,&split,0.005,0.005,100,1).unwrap().pass);
        split.path_shape = "prefill-shaped".into();
        assert!(compare(&split,&split,0.005,0.005,100,1).unwrap().pass);
        let mut regressed = split.clone();
        for row in &mut regressed.score.records { row.kl = 0.2; }
        assert!(!verdict(&regressed).pass);
        assert!(verdict(&split).pass);
        let mut fallback = split.clone(); fallback.path_shape = "decode-shaped".into();
        fallback.dataset.as_mut().unwrap()["standard_subset"]["mode"] = serde_json::json!(crate::fidelity_dataset::STANDARD_FALLBACK);
        let verdict = verdict(&fallback);
        assert!(verdict.pass);
        assert_eq!(verdict.label.as_deref(),Some(crate::fidelity_dataset::STANDARD_FALLBACK));
        let report = crate::panels::fidelity::record(&fallback,None);
        assert_eq!(report["mode"],crate::fidelity_dataset::STANDARD_FALLBACK);
        assert_eq!(report["verdict"]["label"],crate::fidelity_dataset::STANDARD_FALLBACK);
        split.path_shape = "decode-shaped".into();
        assert!(compare(&split,&fallback,0.005,0.005,100,1).is_err());
    }

    #[test]
    fn standard_balance_is_optional_and_preserves_saved_run_comparability() {
        let mut legacy = run(8,512);
        for tier in ["quick", "standard", "full", crate::fidelity_dataset::STANDARD_TIER] {
            legacy.tier = tier.into();
            let saved = serde_json::to_value(&legacy).unwrap();
            assert!(saved.get("standard_balance").is_none());
            assert!(serde_json::from_value::<Run>(saved).unwrap().standard_balance.is_none());
        }
        legacy.dataset = Some(serde_json::json!({"standard_subset":{"mode":"32 decode / 32 prefill"}}));
        let mut current = legacy.clone();
        current.standard_balance = Some(serde_json::json!({
            "decode":{"context_buckets":{"0-2K":13,"2-8K":10,"8-16K":9},"generated_positions":8786},
            "prefill":{"context_buckets":{"0-2K":16,"2-8K":7,"8-16K":9},"generated_positions":7832}}));
        let saved = serde_json::to_value(&current).unwrap();
        assert_eq!(saved["standard_balance"], current.standard_balance.as_ref().unwrap().clone());
        assert!(saved["dataset"]["standard_subset"].get("balance").is_none());
        assert_eq!(serde_json::to_vec(&current.dataset).unwrap(), serde_json::to_vec(&legacy.dataset).unwrap());
        let restored: Run = serde_json::from_value(saved).unwrap();
        assert_eq!(restored.standard_balance, current.standard_balance);
        assert!(compare(&legacy, &restored, 0.005, 0.005, 100, 1).unwrap().pass);
    }

    #[test]
    fn reference_scores_use_policy_floors_and_support_paired_comparison() {
        for tier in ["quick", "full", crate::fidelity_dataset::STANDARD_TIER] {
            let mut scored = run(8, 512);
            scored.tier = tier.into();
            scored.kl_kind = "reference-top1024-plus-tail".into();
            scored.dataset = Some(serde_json::json!({"qualification":"reference", "revision":"a".repeat(40)}));
            assert!(verdict(&scored).label.unwrap().contains("common policy floor"));
            assert!(compare(&scored, &scored, 0.005, 0.005, 100, 1).unwrap().pass);
            if tier != "quick" {
                scored.dataset.as_mut().unwrap()["revision"] = serde_json::Value::Null;
                assert!(compare(&scored, &scored, 0.005, 0.005, 100, 1).is_err());
            }
        }
    }

    #[test]
    fn wire_free_reference_deviation_labels_without_changing_verdict() {
        let mut scored = run(8,512);
        scored.kl_kind = "reference-top1024-plus-tail".into();
        scored.dataset = Some(serde_json::json!({"qualification":"reference","revision":"a".repeat(40)}));
        let ordinary = verdict(&scored);
        scored.dataset.as_mut().unwrap()["recipe_deviation"] = serde_json::json!({
            "id":"hosted-wire-tool-free-ad/1","cross_family_incomparable_blocks":["A","D"]});
        let deviated = verdict(&scored);
        assert_eq!(ordinary.pass,deviated.pass);
        assert_eq!(ordinary.reasons,deviated.reasons);
        assert_eq!(ordinary.generated.kl,deviated.generated.kl);
        assert!(ordinary.label.unwrap().contains("common policy floor"));
        assert!(deviated.label.unwrap().contains("hosted-wire-tool-free-ad/1 (A/D cross-family non-comparable)"));
        assert!(compare(&scored,&scored,0.005,0.005,100,1).unwrap().pass);
    }

    #[test]
    fn reference_only_scores_are_not_paired_calibration() {
        for tier in ["quick", "full", crate::fidelity_dataset::STANDARD_TIER] {
            let mut scored = run(8, 512);
            scored.tier = tier.into();
            scored.kl_kind = "reference-only-top1024-plus-tail".into();
            scored.dataset = Some(serde_json::json!({"qualification":"reference-only qualified"}));
            assert!(verdict(&scored).label.unwrap().contains("common policy floor"));
            assert!(compare(&scored, &scored, 0.005, 0.005, 100, 1).unwrap_err()
                .to_string().contains("lack paired engine calibration"));
            assert!(!compare_paired(&scored, &scored, 0.005, 0.005, 100, 1, Pairing::CodeChange)
                .is_err_and(|e| e.to_string().contains("lack paired engine calibration")));
        }
    }

    #[test]
    fn fixed_mimo_publication_uses_strict_tier_and_calibrated_tripwires() {
        let mut fixed = run(8, 512);
        fixed.dataset = Some(serde_json::json!({"repository":crate::fidelity_dataset::REPOSITORY,
            "revision":crate::fidelity_dataset::FLASH_REVISION,"config":crate::fidelity_dataset::FLASH_CONFIG}));
        fixed.precision = Some(crate::fidelity_precision::Precision::new(8.0, "fp8", true, "test").unwrap());
        fixed.floor_top1 = 0.93;
        fixed.floor_kl = 0.04;
        fixed.tripwire_expect = Some(crate::reference::TripwireExpect {
            confident_top1_min:0.96,top3_min:0.97,confident_drop_margin:0.01,top3_drop_margin:0.005 });
        let result = verdict(&fixed);
        assert!(result.pass);
        assert_eq!((result.top1_min,result.kl_max,result.confident_top1_min,result.top3_min),
            (0.95,0.03,0.96,0.97));
        assert!(compare(&fixed, &fixed, 0.005, 0.005, 100, 1).unwrap().pass);
    }

    #[test]
    fn full_decision_requires_both_paths_and_fixed_arms() {
        let decode = run(12, 512);
        let mut prefill = decode.clone();
        prefill.path_shape = "prefill-shaped".into();
        prefill.verify_rows = None;
        assert!(compare_full(&decode, &decode, &prefill, &prefill, 100, 1).unwrap().pass);
        assert!(compare_full(&decode, &decode, &decode, &prefill, 100, 1).is_err());
        let mut quick = decode.clone(); quick.tier = "quick".into();
        assert!(compare_full(&quick, &decode, &prefill, &prefill, 100, 1).is_err());
        let mut changed = prefill.clone(); changed.settings = serde_json::json!({"head": "different"});
        assert!(compare_full(&decode, &decode, &changed, &prefill, 100, 1).is_err());
        changed = prefill.clone(); changed.arm = "different".into();
        assert!(compare_full(&decode, &decode, &changed, &prefill, 100, 1).is_err());
        let mut regressed = prefill.clone();
        for p in &mut regressed.score.records { if p.position < 6 { p.agree = false; } }
        let result = compare_full(&decode, &decode, &regressed, &prefill, 100, 1).unwrap();
        assert!(result.decode.pass); assert!(!result.prefill.pass); assert!(!result.pass);
    }

    #[test]
    fn clustered_se_by_hand() {
        let wanted = (1.5f64 * (1.5625 + 0.0625 + 2.25)).sqrt() / 4.0;
        assert!((clustered_se(&[1.0, 2.0, 6.0], &[1, 1, 2]).unwrap() - wanted).abs() < 1e-15);
    }
    #[test]
    fn identical_runs_pass_with_zero_delta() {
        let r = run(12, 512);
        let c = compare(&r, &r, 0.005, 0.005, 5000, 20260829).unwrap();
        assert!(c.pass); assert_eq!(c.top1_loss, 0.0); assert_eq!(c.kl_upper95, 0.0);
    }
    #[test]
    fn one_point_regression_fails_full_gate_and_small_panel_cannot_certify_it() {
        for windows in [64, 1] {
            let b = run(windows, 512);
            let mut a = b.clone();
            for p in &mut a.score.records { if p.position < 6 { p.agree = false; } }
            let c = compare(&a, &b, 0.005, 0.005, 5000, 1).unwrap();
            assert!(!c.pass); assert!(c.top1_loss > 0.01);
        }
    }
    #[test]
    fn pairing_rejects_missing_duplicates_and_changed_provenance() {
        let b = run(12, 8);
        let mut a = b.clone(); a.checkpoint = "other".into();
        assert!(compare(&a, &b, 0.01, 0.01, 100, 1).is_err());
        a = b.clone(); a.score.records.pop();
        assert!(compare(&a, &b, 0.01, 0.01, 100, 1).is_err());
        a = b.clone(); a.score.records[0] = a.score.records[1].clone();
        assert!(compare(&a, &b, 0.01, 0.01, 100, 1).is_err());
    }
    #[test]
    fn pairing_requires_same_build_and_quick_decode_shape() {
        let b = run(3, 8);
        let mut a = b.clone(); a.settings = serde_json::json!({"build": {"commit": "other"}});
        assert!(compare(&a, &b, 0.01, 0.01, 100, 1).is_err());
        a = b.clone(); a.settings = serde_json::json!({"build": {"commit": "other"}});
        assert!(compare_paired(&a, &b, 0.01, 0.01, 100, 1, Pairing::CodeChange).is_ok());
        a.settings = serde_json::json!({"build": {"commit": "other"}, "snapshot": "other"});
        assert!(compare_paired(&a, &b, 0.01, 0.01, 100, 1, Pairing::CodeChange).is_err());
        a = b.clone(); a.path_shape = "unknown".into();
        assert!(compare(&a, &a, 0.01, 0.01, 100, 1).is_err());
        a = b.clone(); a.tier = "quick".into(); a.path_shape = "prefill-shaped".into();
        assert!(compare(&a, &a, 0.01, 0.01, 100, 1).is_err());
    }
    #[test]
    fn layout_pairing_allows_only_paired_dump_paths_and_records_both() {
        use serde_json::json;
        let mut baseline = run(3, 8);
        baseline.settings = json!({"snapshot": "/hub/checkpoint/snapshots/revision", "settings": [{"name": DUMP_ROOT_SETTING, "value": "/baseline"}]});
        let mut candidate = baseline.clone();
        candidate.settings["settings"][0]["value"] = json!("/candidate");
        let compare = |a: &Run, b: &Run| compare_paired(a, b, 0.005, 0.005, 100, 1, Pairing::LayoutChange);
        let evidence = compare(&candidate, &baseline).unwrap().layout_ab.unwrap();
        assert_eq!(evidence.differences.len(), 1);
        let difference = &evidence.differences[0];
        assert_eq!(difference.key, DUMP_ROOT_SETTING);
        assert_eq!(difference.candidate, Some(json!("/candidate")));
        assert_eq!(difference.baseline, Some(json!("/baseline")));

        let mut missing = candidate.clone();
        missing.settings["settings"] = json!([]);
        assert!(compare(&missing, &baseline).is_err());
        assert!(compare(&baseline, &missing).is_err());
        assert!(compare(&missing, &missing).is_ok());
        for value in [json!(""), json!(null), json!(true), json!(42), json!(["/path"])] {
            let mut bad = candidate.clone();
            bad.settings["settings"][0]["value"] = value;
            assert!(compare(&bad, &baseline).is_err());
            assert!(compare(&bad, &bad).is_err());
        }
        for name in [DUMP_ROOT_SETTING, "exl3-decode", "unknown"] {
            let mut bad = candidate.clone();
            bad.settings["settings"].as_array_mut().unwrap().push(json!({"name": name, "value": "different"}));
            assert!(compare(&bad, &baseline).is_err());
        }
    }

    #[test]
    fn layout_pairing_preserves_evidence_and_refuses_nonlayout_changes() {
        let mut baseline = run(3, 8);
        baseline.settings = serde_json::json!({"snapshot": "/hub/checkpoint/snapshots/revision",
            "build": {"commit": "baseline"}, "settings": [
                {"name": "split-device", "value": null},
                {"name": "kda-output-shard", "value": "false"},
                {"name": "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT", "value": "bf16"}]});
        let mut candidate = baseline.clone();
        candidate.settings["build"]["commit"] = serde_json::json!("candidate");
        candidate.settings["settings"][0]["value"] = serde_json::json!("1");
        let compare = |a: &Run| compare_paired(a, &baseline, 0.005, 0.005, 100, 1, Pairing::LayoutChange);
        let result = compare(&candidate).unwrap();
        assert!(result.pass);
        let evidence = result.layout_ab.unwrap();
        assert_eq!(evidence.differences.len(), 2);
        assert_eq!(evidence.differences[1].key, "split-device");
        assert_eq!(evidence.candidate, serde_json::to_value(&candidate).unwrap());
        assert_eq!(evidence.baseline, serde_json::to_value(&baseline).unwrap());
        for name in ["kda-output-shard", "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT", "CUTEAFD_SPARK_DECODE_REPLY_FORMAT", "draft-sequences", "unknown"] {
            let mut bad = candidate.clone();
            bad.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "value": "different"}));
            assert!(compare(&bad).is_err(), "{name}");
        }
        let mut bad = candidate.clone(); bad.settings["snapshot"] = serde_json::json!("other");
        assert!(compare(&bad).is_err());
        let mut bad = candidate.clone(); bad.set_sha256 = "other".into(); assert!(compare(&bad).is_err());
        let mut bad = candidate.clone(); bad.score.records[0].window = "other".into(); assert!(compare(&bad).is_err());
    }

    #[test]
    fn layout_pairing_lets_only_the_layout_in_the_kv_format_differ() {
        let of = |name: &str| {
            let mut run = run(3, 8);
            run.settings = serde_json::json!({"snapshot": "/hub/checkpoint/snapshots/revision", "build": {"commit": "one"},
                "settings": [{"name": "kv-format", "value": name}]});
            run
        };
        let compare = |a: &str, b: &str| compare_paired(&of(a), &of(b), 0.005, 0.005, 100, 1, Pairing::LayoutChange);
        let whole = "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=whole";
        use cuteafd_core::KvSplit::{Heads, Layers, Replicated, Tokens};
        for split in [Replicated { ranks: 2 }, Layers { ranks: 2 }, Heads { ranks: 2 }, Tokens { ranks: 2 }] {
            let split = format!("qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp={split}");
            let evidence = compare(&split, whole).unwrap().layout_ab.unwrap();
            assert_eq!(evidence.differences.len(), 1);
            assert_eq!(evidence.differences[0].key, "kv-format");
            assert_eq!(evidence.differences[0].candidate, Some(split.into()));
            assert_eq!(evidence.differences[0].baseline, Some(whole.into()));
        }
        assert!(compare(whole, whole).unwrap().layout_ab.unwrap().differences.is_empty());
        for other in ["qwen4_v1/kv=gqa_rows-bf16-v1[2x256]/draft=cold/tp=heads2", "qwen4_v1/kv=gqa_rows-fp8-v1[1x256]/draft=cold/tp=heads2",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=dflash:gqa_rows-fp8-v1[2x256]/tp=heads2", "qwen4_v2/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads2",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads2/geometry=0000000000000001", "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads18446744073709551616", "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads02",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads1",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=other2", "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold/tp=heads2/tp=whole",
            "qwen4_v1/kv=gqa_rows-fp8-v1[2x256]/draft=cold"] {
            assert!(compare(other, whole).is_err(), "{other}");
            assert!(compare(whole, other).is_err(), "{other}");
        }
    }

    #[test]
    fn kernel_pairing_declares_the_backend_and_keeps_the_gate() {
        let mut rank = run(12, 64);
        rank.settings = serde_json::json!({"snapshot": "/hub/checkpoint/snapshots/revision",
            "build": {"commit": "one"}, "settings": [
                {"name": "CUTEAFD_ERGO_SPARK_EXL3", "value": "rank"},
                {"name": "spark-prefill-reply-format", "value": "i8"},
                {"name": "pool-tokens", "value": "1"}]});
        let mut grouped = rank.clone();
        grouped.settings["settings"][0]["value"] = serde_json::json!("grouped");
        let kernel = |a: &Run, b: &Run| compare_paired(a, b, 0.005, 0.005, 5000, 1, Pairing::KernelChange);
        let keys = |c: &Comparison| c.kernel_ab.as_ref().unwrap().iter().map(|d| d.key.clone()).collect::<Vec<_>>();

        // Undeclared, or declared as anything else, the pair is still refused.
        assert!(compare(&grouped, &rank, 0.005, 0.005, 100, 1).is_err());
        for other in [Pairing::CodeChange, Pairing::LayoutChange] {
            assert!(compare_paired(&grouped, &rank, 0.005, 0.005, 100, 1, other).is_err());
        }
        let same = kernel(&grouped, &rank).unwrap();
        assert!(same.pass);
        assert_eq!(keys(&same), ["CUTEAFD_ERGO_SPARK_EXL3"]);
        let shown = serde_json::to_value(&same).unwrap();
        assert_eq!((&shown["kernel_ab"][0]["candidate"], &shown["kernel_ab"][0]["baseline"]),
            (&serde_json::json!("grouped"), &serde_json::json!("rank")));
        assert!(serde_json::to_value(compare(&rank, &rank, 0.005, 0.005, 100, 1).unwrap()).unwrap().get("kernel_ab").is_none());

        // The order of the arms is free, and a reply format that also changed is listed.
        let reverse = kernel(&rank, &grouped).unwrap().kernel_ab.unwrap();
        assert_eq!((&reverse[0].candidate, &reverse[0].baseline), (&Some(serde_json::json!("rank")), &Some(serde_json::json!("grouped"))));
        let mut grouped_i6 = grouped.clone();
        grouped_i6.settings["settings"][1]["value"] = serde_json::json!("i6");
        assert_eq!(keys(&kernel(&grouped_i6, &rank).unwrap()), ["CUTEAFD_ERGO_SPARK_EXL3", "spark-prefill-reply-format"]);

        // A setting stored twice with one value is that value, for the kernel and for precision.
        let repeat = |run: &Run, index: usize| {
            let mut run = run.clone();
            let copy = run.settings["settings"][index].clone();
            run.settings["settings"].as_array_mut().unwrap().push(copy);
            run
        };
        assert_eq!(keys(&kernel(&repeat(&repeat(&grouped, 0), 1), &rank).unwrap()), ["CUTEAFD_ERGO_SPARK_EXL3"]);
        for (a, b) in [(&repeat(&rank, 0), &rank), (&rank, &repeat(&rank, 0))] {
            assert!(kernel(a, b).unwrap_err().to_string().contains("both set"));
        }
        for index in [0, 1] {
            let mut conflict = repeat(&grouped, index);
            conflict.settings["settings"][3]["value"] = serde_json::json!("other");
            for (a, b) in [(&conflict, &rank), (&rank, &conflict)] {
                assert!(kernel(a, b).unwrap_err().to_string().contains("conflicting values"));
            }
        }

        // Each arm must name a known backend: an omitted one may have served either.
        let mut omitted = grouped.clone();
        omitted.settings["settings"].as_array_mut().unwrap().remove(0);
        for known in [&rank, &grouped] {
            for (a, b) in [(&omitted, known), (known, &omitted)] {
                assert!(kernel(a, b).unwrap_err().to_string().contains("set explicitly"));
            }
        }
        for value in [serde_json::json!("other"), serde_json::json!("Grouped"), serde_json::json!(null)] {
            let mut unknown = grouped.clone();
            unknown.settings["settings"][0]["value"] = value;
            for (a, b) in [(&unknown, &rank), (&rank, &unknown)] {
                assert!(kernel(a, b).unwrap_err().to_string().contains("unknown"));
            }
        }

        // The statistics and margins are those of every other pairing.
        let mut worse = grouped.clone();
        for p in &mut worse.score.records { if p.position == 0 { p.agree = false; } }
        let mut baseline = rank.clone();
        baseline.settings = worse.settings.clone();
        let (declared, plain) = (kernel(&worse, &rank).unwrap(), compare(&worse, &baseline, 0.005, 0.005, 5000, 1).unwrap());
        assert!(!declared.pass);
        assert_eq!((declared.decision, declared.top1_loss, declared.top1_upper95, declared.kl_upper95),
            (plain.decision, plain.top1_loss, plain.top1_upper95, plain.kl_upper95));

        // Pool tokens stay fixed, also when a core view is stored twice or differs; with equal pools both pair.
        let with_view = |run: &Run, view: &str| {
            let mut run = run.clone();
            run.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": "core-view", "value": view}));
            run
        };
        let baseline = with_view(&rank, "original");
        for (candidate, expected) in [
            (repeat(&with_view(&grouped, "original"), 3), &["CUTEAFD_ERGO_SPARK_EXL3"][..]),
            (with_view(&grouped, "fp8-compact"), &["CUTEAFD_ERGO_SPARK_EXL3", "core-view"][..]),
        ] {
            assert_eq!(keys(&kernel(&candidate, &baseline).unwrap()), expected);
            let mut other_pool = candidate.clone();
            other_pool.settings["settings"][2]["value"] = serde_json::json!("2");
            for (a, b) in [(&other_pool, &baseline), (&baseline, &other_pool)] {
                assert!(kernel(a, b).unwrap_err().to_string().contains("nonprecision server settings"));
            }
        }

        // No kernel change, another build, and any other setting are refused.
        assert!(kernel(&rank, &rank).unwrap_err().to_string().contains("both set"));
        let mut bad = grouped.clone(); bad.settings["build"]["commit"] = serde_json::json!("two");
        assert!(kernel(&bad, &rank).is_err());
        let mut bad = grouped.clone(); bad.settings["settings"][2]["value"] = serde_json::json!("2");
        assert!(kernel(&bad, &rank).is_err());
        let mut bad = grouped.clone(); bad.settings["snapshot"] = serde_json::json!("other");
        assert!(kernel(&bad, &rank).is_err());
    }

    #[test]
    fn pairing_accepts_shared_fp8_policy_but_keeps_unknown_controls_fixed() {
        let mut baseline=run(3,8);
        baseline.settings=serde_json::json!({"model":"checkpoint","settings":[
            {"name":"CUTEAFD_FP8_PREFILL","value":"auto","source":"env"}]});
        let mut candidate=baseline.clone();
        candidate.settings["settings"][0]["value"]=serde_json::json!("off");
        assert!(compare(&candidate,&baseline,0.005,0.005,100,1).unwrap().pass);
        candidate.settings["settings"].as_array_mut().unwrap().push(
            serde_json::json!({"name":"CUTEAFD_UNRELATED","value":"changed","source":"env"}));
        assert!(compare(&candidate,&baseline,0.005,0.005,100,1).is_err());
    }

    #[test]
    fn pairing_allows_only_precision_switches_to_change() {
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "concurrency", "value": "1", "source": "cli"},
            {"name": "CUTEAFD_V41_FP8_HEAD", "value": "off", "source": "env"}]});
        let mut a = b.clone();
        a.settings["settings"][1]["value"] = serde_json::json!("all");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        a.settings["settings"].as_array_mut().unwrap().reverse();
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        a.settings["settings"][1]["source"] = serde_json::json!("default");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        a.settings["settings"][1]["value"] = serde_json::json!("4");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
        a = b.clone();
        a.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": "CUTEAFD_UNKNOWN_FP8", "value": "on"}));
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
        a = b.clone();
        a.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": "concurrency", "value": "1"}));
        assert!(compare(&a, &a, 0.005, 0.005, 100, 1).unwrap().pass, "same value is one setting");
        for name in ["concurrency", "CUTEAFD_V41_FP8_HEAD"] {
            a = b.clone();
            a.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "value": "other"}));
            let error = compare(&a, &a, 0.005, 0.005, 100, 1).unwrap_err().to_string();
            assert!(error.contains("conflicting values") && error.contains(name), "{error}");
        }
        a = b.clone(); a.settings["settings"][0].as_object_mut().unwrap().remove("value");
        assert!(compare(&a, &a, 0.005, 0.005, 100, 1).is_err());
        a = b.clone(); a.settings["settings"] = serde_json::json!({});
        assert!(compare(&a, &a, 0.005, 0.005, 100, 1).is_err());
        a = b.clone(); a.settings["family"] = serde_json::json!("other");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
    }

    #[test]
    fn core_views_are_precision_only_not_layout_or_code_changes() {
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"snapshot": "/snapshots/revision", "model": "checkpoint", "settings": [
            {"name": "core-view", "value": "original"},
            {"name": "core-view-fingerprint", "value": "bf16-identity"},
            {"name": "core-fp8-recipe", "value": "none"}]});
        let mut a = b.clone();
        a.settings["settings"][0]["value"] = serde_json::json!("fp8-compact");
        a.settings["settings"][1]["value"] = serde_json::json!("fp8-identity");
        a.settings["settings"][2]["value"] = serde_json::json!("recipe-v1");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        assert!(layout_comparison(&a, &b).is_err());
        assert_ne!(layout_settings(&a.settings).unwrap(), layout_settings(&b.settings).unwrap());
        a.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({
            "name": "attention-placement", "value": "context"}));
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
    }

    #[test]
    fn pairing_accepts_gqa_and_sliding_kv_precision_but_not_pool_or_scheduling() {
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "concurrency", "value": "16"},
            {"name": "pool-tokens", "value": "0"},
            {"name": "gqa-kv-cache", "value": "bf16"},
            {"name": "swa-kv-cache", "value": "bf16"}]});
        let mut a = b.clone();
        a.settings["settings"][2]["value"] = serde_json::json!("fp8");
        a.settings["settings"][3]["value"] = serde_json::json!("i8");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        for (index, value) in [(0, "8"), (1, "32768")] {
            let mut changed = a.clone();
            changed.settings["settings"][index]["value"] = serde_json::json!(value);
            assert!(compare(&changed, &b, 0.005, 0.005, 100, 1).is_err());
        }
    }

    #[test]
    fn pairing_ignores_deployment_settings_and_core_view_pool_but_not_numerics() {
        // The #610 shape: a K6 core view against the original on one sealed build, each arm on
        // its own port; the compact view frees device memory, so the derived KV pool differs too.
        let link = |port: u16| serde_json::json!(format!(
            "echo \"http://raptor:{port}/console/unlock?token=$(cat ~/.cache/cuteafd/console/secret)\""));
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "listen", "value": "0.0.0.0:8960", "source": "cli"},
            {"name": "CUTEAFD_CONSOLE_LINK_COMMAND", "value": link(8960), "source": "env"},
            {"name": "pool-tokens", "value": "5492480", "source": "resolved"},
            {"name": "core-view", "value": "original", "source": "cli"},
            {"name": "core-view-fingerprint", "value": "1fd51b2b", "source": "resolved"},
            {"name": "kv-format", "value": "fp8", "source": "resolved"},
            {"name": "draft-kv-cache", "value": "fp8", "source": "default"},
            {"name": "attention-precision", "value": "bf16", "source": "default"},
            {"name": "draft", "value": "dflash2", "source": "cli"},
            {"name": "CUTEAFD_CORE_VIEW", "value": "original", "source": "env"},
            {"name": "CUTEAFD_OBSERVER_CONTEXT_FILE", "value": "/tmp/arm-a/observer-context.json", "source": "env"}]});
        let set = |run: &mut Run, index: usize, value: serde_json::Value| run.settings["settings"][index]["value"] = value;
        // Another port (console link + observer context path) pairs with no other change.
        let mut a = b.clone();
        set(&mut a, 0, serde_json::json!("0.0.0.0:8974"));
        set(&mut a, 1, link(8974));
        set(&mut a, 10, serde_json::json!("/tmp/arm-b/observer-context.json"));
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        // So does the pool a core-view change derives, on each scoring shape and in a full decision.
        set(&mut a, 2, serde_json::json!("5598976"));
        set(&mut a, 3, serde_json::json!("k6-compact"));
        set(&mut a, 4, serde_json::json!("919ae148"));
        set(&mut a, 9, serde_json::json!("k6-compact"));
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        // Each core-view key alone is a core-view change that admits the derived pool.
        for index in [3, 4, 9] {
            let mut one = b.clone();
            set(&mut one, 2, serde_json::json!("5598976"));
            set(&mut one, index, a.settings["settings"][index]["value"].clone());
            assert!(compare(&one, &b, 0.005, 0.005, 100, 1).unwrap().pass, "{index}");
        }
        let (mut a_prefill, mut b_prefill) = (a.clone(), b.clone());
        for r in [&mut a_prefill, &mut b_prefill] {
            r.path_shape = "prefill-shaped".into();
            r.verify_rows = None;
        }
        assert!(compare_full(&a, &b, &a_prefill, &b_prefill, 100, 1).unwrap().pass);
        // A pool change without a core-view change refuses, alone or beside a KV format change.
        let mut pool = b.clone();
        set(&mut pool, 2, serde_json::json!("5598976"));
        let mut kv = pool.clone();
        set(&mut kv, 5, serde_json::json!("i8"));
        for bad in [&pool, &kv] {
            let error = compare(bad, &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
            assert!(error.contains("different nonprecision server settings"), "{error}");
        }
        // Numerics beside the core-view change still refuse: draft KV format, attention
        // precision, the speculator.
        for (index, value) in [(6, "bf16"), (7, "fp32"), (8, "mtp")] {
            let mut bad = a.clone();
            set(&mut bad, index, serde_json::json!(value));
            let error = compare(&bad, &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
            assert!(error.contains("different nonprecision server settings"), "{index}: {error}");
        }
    }

    /// The INT8 against 16-bit decode pair of one build (#1057): each arm sizes its own pool.
    #[test]
    fn pairing_accepts_a_fitq_decode_change_with_its_pool() {
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "exl3-decode", "value": "exact", "source": "env"},
            {"name": "CUTEAFD_EXL3_DECODE", "value": "exact", "source": "env"},
            {"name": "pool-tokens", "value": "6941952", "source": "resolved"},
            {"name": "prefill-rows", "value": "4096", "source": "cli"}]});
        let with = |changes: &[(usize, &str)]| {
            let mut a = b.clone();
            for (index, value) in changes { a.settings["settings"][*index]["value"] = serde_json::json!(value); }
            a
        };
        assert!(compare(&with(&[(0, "int8"), (1, "int8"), (2, "6941000")]), &b, 0.005, 0.005, 100, 1).unwrap().pass);
        for only in [&[(2, "6941000")][..], &[(0, "int8"), (1, "int8"), (3, "2752")]] {
            assert!(compare(&with(only), &b, 0.005, 0.005, 100, 1).is_err(), "{only:?}");
        }
    }

    /// Each arm of a pair may dump its scored rows into its own folder, but both or neither dump them.
    #[test]
    fn pairing_accepts_another_dump_folder_but_not_an_arm_without_one() {
        const ROOT: &str = "CUTEAFD_PROBE_DUMP_ROOT";
        let with = |settings: &[(&str, &str)]| {
            let mut run = run(3, 8);
            run.settings = serde_json::json!({"model": "checkpoint", "settings": settings.iter()
                .map(|(name, value)| serde_json::json!({"name": name, "value": value, "source": "env"})).collect::<Vec<_>>()});
            run
        };
        let b = with(&[("exl3-decode", "exact"), ("prefill-rows", "4096"), (ROOT, "/data/exact/probe-dumps")]);
        let a = with(&[("exl3-decode", "int8"), ("prefill-rows", "4096"), (ROOT, "/data/int8/probe-dumps")]);
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        // Refused: one arm without a folder, on either side, and another setting beside the folder.
        let without = with(&[("exl3-decode", "int8"), ("prefill-rows", "4096")]);
        let empty = with(&[("exl3-decode", "int8"), ("prefill-rows", "4096"), (ROOT, "")]);
        let other = with(&[("exl3-decode", "int8"), ("prefill-rows", "2752"), (ROOT, "/data/int8/probe-dumps")]);
        for (a, b) in [(&without, &b), (&b, &without), (&empty, &b), (&other, &b)] {
            let error = compare(a, b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
            assert!(error.contains("different nonprecision server settings"), "{error}");
        }
    }

    #[test]
    fn pairing_accepts_fitq_prefill_with_its_pool_and_a_worker_port_but_not_another_worker() {
        // The #830 shape: int8 against exact prefill on one build and layout, each arm with the
        // pool it sized itself and its own Spark worker ports.
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "exl3-prefill", "value": "exact", "source": "env"},
            {"name": "CUTEAFD_EXL3_PREFILL", "value": "exact", "source": "env"},
            {"name": "pool-tokens", "value": "6941952", "source": "resolved"},
            {"name": "peers", "value": "10.55.0.6:19934,10.55.0.7:19934", "source": "cli"},
            {"name": "prefill-rows", "value": "2752", "source": "cli"}]});
        let with = |changes: &[(usize, &str)]| {
            let mut a = b.clone();
            for (index, value) in changes { a.settings["settings"][*index]["value"] = serde_json::json!(value); }
            a
        };
        let int8 = [(0, "int8"), (1, "int8"), (2, "6952960"), (3, "10.55.0.6:19935,10.55.0.7:19936")];
        let a = with(&int8);
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass);
        let (mut a_prefill, mut b_prefill) = (a.clone(), b.clone());
        for r in [&mut a_prefill, &mut b_prefill] {
            r.path_shape = "prefill-shaped".into();
            r.verify_rows = None;
        }
        assert!(compare_full(&a, &b, &a_prefill, &b_prefill, 100, 1).unwrap().pass);
        // Either key alone admits the pool; another port alone needs no other change.
        for good in [&int8[..1], &[int8[0], int8[2]], &[int8[1], int8[2]], &int8[3..]] {
            assert!(compare(&with(good), &b, 0.005, 0.005, 100, 1).unwrap().pass, "{good:?}");
        }
        // Refused: the pool on its own or beside a port, and, with the int8 change, another host,
        // another order, another number of workers, an endpoint without a port, other units.
        let mut refused = vec![vec![int8[2]], vec![int8[2], int8[3]]];
        for other in [(3, "10.55.0.6:19934,10.55.0.8:19934"), (3, "10.55.0.7:19934,10.55.0.6:19934"),
            (3, "10.55.0.6:19934"), (3, "10.55.0.6,10.55.0.7"), (3, "10.55.0.6:19934,10.55.0.7:x"), (4, "4096")] {
            refused.push(vec![int8[0], int8[1], int8[2], other]);
        }
        for bad in refused {
            let error = compare(&with(&bad), &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
            assert!(error.contains("different nonprecision server settings"), "{bad:?}: {error}");
        }
    }

    #[test]
    fn pairing_accepts_glm_flash_kda_state_and_target_head_but_not_layout_or_scheduling() {
        // A GLM 5.3 Flash baseline at checkpoint precision: FP32 KDA state, exact target head.
        let mut b = run(3, 8);
        b.settings = serde_json::json!({"model": "checkpoint", "settings": [
            {"name": "concurrency", "value": "4", "source": "cli"},
            {"name": "index-cache", "value": "keys", "source": "default"},
            {"name": "kda-state", "value": "f32", "source": "default"},
            {"name": "target-head", "value": "exact", "source": "default"}]});
        let with = |kda: &str, head: &str| {
            let mut a = b.clone();
            a.settings["settings"][2] = serde_json::json!({"name": "kda-state", "value": kda, "source": "cli"});
            a.settings["settings"][3] = serde_json::json!({"name": "target-head", "value": head, "source": "cli"});
            a
        };
        // Either precision switch, or both, may differ, on each scoring shape and in a full decision.
        for (kda, head) in [("bf16", "exact"), ("bf16-tile", "exact"), ("f32", "tensor"), ("bf16", "tensor")] {
            let a = with(kda, head);
            assert!(compare(&a, &b, 0.005, 0.005, 100, 1).unwrap().pass, "{kda} / {head}");
            let (mut a_prefill, mut b_prefill) = (a.clone(), b.clone());
            for r in [&mut a_prefill, &mut b_prefill] {
                r.path_shape = "prefill-shaped".into();
                r.verify_rows = None;
            }
            assert!(compare_full(&a, &b, &a_prefill, &b_prefill, 100, 1).unwrap().pass, "{kda} / {head}");
        }
        // A nonprecision difference beside them is still refused: a cache layout ...
        let mut a = with("bf16", "tensor");
        a.settings["settings"][1]["value"] = serde_json::json!("compact");
        let error = compare(&a, &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
        assert!(error.contains("different nonprecision server settings"), "{error}");
        // ... or scheduling.
        a = with("bf16", "exact");
        a.settings["settings"][0]["value"] = serde_json::json!("16");
        let error = compare(&a, &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
        assert!(error.contains("different nonprecision server settings"), "{error}");
        // The precision settings themselves still need a value, and two different values conflict.
        a = with("bf16", "exact");
        a.settings["settings"][2].as_object_mut().unwrap().remove("value");
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
        a = with("bf16", "exact");
        a.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({"name": "kda-state", "value": "f32"}));
        assert!(compare(&a, &b, 0.005, 0.005, 100, 1).is_err());
    }

    #[test]
    fn pairing_accepts_glm_flash_attention_placement_when_both_forms_match() {
        // A GLM 5.3 Flash report from before the server kept one resolved record:
        // the env launch spelling and the resolved mode, under one name.
        let mut baseline = run(3, 8);
        baseline.settings = serde_json::json!({"model": "checkpoint", "family": "glm5_flash", "settings": [
            {"name": "concurrency", "value": "4", "source": "cli"},
            {"name": "index-cache", "value": "keys", "source": "default"},
            {"name": "kda-state", "value": "f32", "source": "default"},
            {"name": "target-head", "value": "exact", "source": "default"},
            {"name": "attention-placement", "value": "context", "source": "env", "default": "auto"},
            {"name": "attention-placement", "value": "context", "source": "resolved", "default": "context"}]});
        assert!(compare(&baseline, &baseline, 0.005, 0.005, 100, 1).unwrap().pass);
        let mut once = baseline.clone();
        once.settings["settings"].as_array_mut().unwrap().retain(|s| s["source"] != "env");
        assert!(compare(&once, &baseline, 0.005, 0.005, 100, 1).unwrap().pass, "one resolved record pairs with both forms");
        let mut conflict = baseline.clone();
        conflict.settings["settings"][4]["value"] = serde_json::json!("auto");
        let error = compare(&conflict, &baseline, 0.005, 0.005, 100, 1).unwrap_err().to_string();
        assert!(error.contains("attention-placement") && error.contains("conflicting values"), "{error}");
    }

    const EXLR8: &str = "kindlingai/glm-5.3-exlr8-k2-k3-k4";
    const EXL3: &str = "wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1";

    /// A hub snapshot with a model card, as the published quants ship it.
    fn card(hub: &Path, model: &str, revision: &str, yaml: &str) -> String {
        let path = hub.join(format!("models--{}", model.replace('/', "--"))).join("snapshots").join(revision);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("config.json"), r#"{"architectures":["GlmMoeDsaForCausalLM"]}"#).unwrap();
        std::fs::write(path.join("README.md"), format!("---\n{yaml}\n---\n# Model\n")).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// One GLM 5.3 arm scored on the pinned EXL3-K4/BF16-root set, as its server reports it.
    fn glm_arm(model: &str, snapshot: &str, native: bool) -> Run {
        let mut r = run(3, 8);
        r.checkpoint = model.into();
        r.dataset = Some(serde_json::json!({"repository": crate::fidelity_dataset::REPOSITORY,
            "revision": crate::fidelity_dataset::GLM_REVISION, "config": crate::fidelity_dataset::GLM_CONFIG,
            "qualification": "paired qualified", "text_checkpoint": "zai-org/GLM-5.3"}));
        let mut settings = vec![
            serde_json::json!({"name": "snapshot", "value": snapshot, "source": "cli"}),
            serde_json::json!({"name": "pool-tokens", "value": "0", "default": "262144", "source": "cli"}),
            serde_json::json!({"name": "attention-placement", "value": "context", "source": "resolved"}),
        ];
        if native {
            settings.push(serde_json::json!({"name": "exlr8-manifest", "value": "up1", "source": "cli"}));
        }
        r.settings = serde_json::json!({"model": model, "family": "glm5", "snapshot": snapshot,
            "build": {"version": "3.0.1", "commit": "0123abc", "dirty": false}, "settings": settings});
        r
    }

    /// The EXLR8 candidate and the EXL3 K4 baseline, each from its own local card.
    fn exlr8_exl3_pair(hub: &Path) -> (Run, Run) {
        let native = card(hub, EXLR8, "a2b599e06c59f2ccb01aaa44e6f182ba21e39f80",
            "base_model: zai-org/GLM-5.3-BF16\nbase_model_relation: quantized");
        let exl3 = card(hub, EXL3, "47af23347db743b4666d952e2eb48f2b01c3fede", "base_model: zai-org/GLM-5.3");
        (glm_arm(EXLR8, &native, true), glm_arm(EXL3, &exl3, false))
    }

    #[test]
    fn cross_checkpoint_pairs_two_quants_of_one_reference_root() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path();
        let cross = Pairing::CrossCheckpoint { hub };
        let (a, b) = exlr8_exl3_pair(hub);
        let c = compare_paired(&a, &b, 0.005, 0.005, 100, 1, cross).unwrap();
        assert!(c.pass && c.cross_checkpoint);
        let checkpoints = c.checkpoints.as_ref().unwrap();
        assert_eq!(checkpoints.reference_root, "zai-org/GLM-5.3-BF16");
        assert_eq!(checkpoints.candidate, CheckpointIdentity { checkpoint: EXLR8.into(),
            revision: "a2b599e06c59f2ccb01aaa44e6f182ba21e39f80".into() });
        assert_eq!(checkpoints.baseline, CheckpointIdentity { checkpoint: EXL3.into(),
            revision: "47af23347db743b4666d952e2eb48f2b01c3fede".into() });
        let saved = serde_json::to_value(&c).unwrap();
        assert_eq!(saved["cross_checkpoint"], true);
        assert_eq!(saved["checkpoints"]["candidate"]["checkpoint"], EXLR8);
        assert_eq!(saved["checkpoints"]["baseline"]["revision"], "47af23347db743b4666d952e2eb48f2b01c3fede");
        // The same pair as a full decision, on both scoring shapes.
        let (mut a_prefill, mut b_prefill) = (a.clone(), b.clone());
        for r in [&mut a_prefill, &mut b_prefill] { r.path_shape = "prefill-shaped".into(); r.verify_rows = None; }
        let full = compare_full_paired(&a, &b, &a_prefill, &b_prefill, 100, 1, cross).unwrap();
        assert!(full.pass && full.cross_checkpoint);
        assert_eq!(full.checkpoints.as_ref(), Some(checkpoints));
        let saved = serde_json::to_value(&full).unwrap();
        assert_eq!(saved["cross_checkpoint"], true);
        assert_eq!(saved["checkpoints"]["candidate"]["checkpoint"], EXLR8);
        // Precision switches may still differ alongside quant selection.
        let mut precision = a.clone();
        precision.settings["settings"].as_array_mut().unwrap()
            .push(serde_json::json!({"name": "expert-input", "value": "rotated"}));
        assert!(compare_paired(&precision, &b, 0.005, 0.005, 100, 1, cross).unwrap().pass);
        // The Spark reply format is a precision switch: a BF16/NVFP4 pair pairs.
        let (mut bf16, mut nvfp4) = (b.clone(), b.clone());
        for (run, value) in [(&mut bf16, "bf16"), (&mut nvfp4, "nvfp4")] {
            for name in ["CUTEAFD_SPARK_PREFILL_REPLY_FORMAT", "CUTEAFD_SPARK_DECODE_REPLY_FORMAT",
                "spark-prefill-reply-format", "spark-decode-reply-format"] {
                run.settings["settings"].as_array_mut().unwrap()
                    .push(serde_json::json!({"name": name, "value": value}));
            }
            run.settings["settings"].as_array_mut().unwrap().push(serde_json::json!({
                "name": "spark-decode-reply-format-explicit", "value": value != "bf16"}));
        }
        assert!(compare(&nvfp4, &bf16, 0.005, 0.005, 100, 1).unwrap().pass);
        // A same-checkpoint report carries no cross-checkpoint fields.
        let same = serde_json::to_value(compare(&b, &b, 0.005, 0.005, 100, 1).unwrap()).unwrap();
        assert!(same.get("cross_checkpoint").is_none() && same.get("checkpoints").is_none());
    }

    #[test]
    fn without_the_flag_a_cross_quant_pair_is_refused_as_before() {
        let tmp = tempfile::tempdir().unwrap();
        let (a, b) = exlr8_exl3_pair(tmp.path());
        let error = compare(&a, &b, 0.005, 0.005, 100, 1).unwrap_err().to_string();
        assert_eq!(error, "runs use different checkpoints, sets or references");
        let (mut a_prefill, mut b_prefill) = (a.clone(), b.clone());
        for r in [&mut a_prefill, &mut b_prefill] { r.path_shape = "prefill-shaped".into(); r.verify_rows = None; }
        let error = compare_full(&a, &b, &a_prefill, &b_prefill, 100, 1).unwrap_err().to_string();
        assert_eq!(error, "runs use different checkpoints, sets or references");
    }

    #[test]
    fn cross_checkpoint_refuses_other_roots_sets_references_builds_and_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path();
        let cross = Pairing::CrossCheckpoint { hub };
        let (a, b) = exlr8_exl3_pair(hub);
        let refused = |a: &Run, b: &Run| compare_paired(a, b, 0.005, 0.005, 100, 1, cross).unwrap_err().to_string();
        // A quant of another root, on the GLM 5.3 set: both resolved roots are named.
        let flash = "org/GLM-5.3-Flash-EXL3";
        let path = card(hub, flash, "f".repeat(40).as_str(), "base_model: zai-org/GLM-5.3-Flash\nbase_model_relation: quantized");
        let other = glm_arm(flash, &path, false);
        let error = refused(&a, &other);
        assert!(error.contains("zai-org/GLM-5.3-BF16") && error.contains("zai-org/GLM-5.3-Flash-BF16"), "{error}");
        // Both arms on another root's checkpoints still fail against this set's root.
        let error = refused(&other, &other);
        assert!(error.contains("dataset's reference root zai-org/GLM-5.3-BF16"), "{error}");
        // A different set, reference, build or unpinned dataset.
        let mut changed = a.clone(); changed.set_sha256 = "other".into();
        assert_eq!(refused(&changed, &b), "runs use different sets or references");
        changed = a.clone(); changed.reference_sha256 = "other".into();
        assert_eq!(refused(&changed, &b), "runs use different sets or references");
        changed = a.clone(); changed.settings["build"]["commit"] = serde_json::json!("4567def");
        assert_eq!(refused(&changed, &b), "runs use different engines, builds or snapshots");
        changed = a.clone(); changed.engine = "other".into();
        assert_eq!(refused(&changed, &b), "runs use different engines, builds or snapshots");
        let (mut a_set, mut b_set) = (a.clone(), b.clone());
        for r in [&mut a_set, &mut b_set] {
            r.dataset.as_mut().unwrap()["config"] = serde_json::json!(crate::fidelity_dataset::GLMF_CONFIG);
        }
        assert!(refused(&a_set, &b_set).contains("requires a pinned publication"));
        for r in [&mut a_set, &mut b_set] { r.dataset = None; }
        assert!(refused(&a_set, &b_set).contains("requires a pinned published dataset"));
        // A setting outside both lists, including one sharing a listed name's prefix.
        for (name, value) in [("pool-tokens", "32768"), ("attention-placement", "heads"), ("exlr8-manifest-extra", "x")] {
            changed = a.clone();
            let settings = changed.settings["settings"].as_array_mut().unwrap();
            settings.retain(|s| s["name"] != name);
            settings.push(serde_json::json!({"name": name, "value": value}));
            assert!(refused(&changed, &b).contains("outside the precision and quant-selection lists"), "{name}");
        }
        // A top-level server field other than the checkpoint's model id and snapshot.
        changed = a.clone(); changed.settings["family"] = serde_json::json!("glm5_flash");
        assert!(refused(&changed, &b).contains("outside the precision and quant-selection lists"));
        // A recorded reference selection that disagrees with the resolved root.
        changed = a.clone();
        changed.reference_selection = Some(crate::fidelity_match::Resolution { reference_match: "base_model".into(),
            reference_root: "zai-org/GLM-5.3-Flash-BF16".into(), text_checkpoint: None, resolved_chain: Vec::new(),
            revision: String::new(), config: String::new() });
        assert!(refused(&changed, &b).contains("scored against reference root"));
        // A local snapshot outside the hub's snapshots/<revision> layout cannot name its revision.
        let loose = hub.join("weights/exlr8");
        std::fs::create_dir_all(&loose).unwrap();
        std::fs::write(loose.join("README.md"), "---\nbase_model: zai-org/GLM-5.3-BF16\nbase_model_relation: quantized\n---\n").unwrap();
        changed = a.clone(); changed.settings["snapshot"] = serde_json::json!(loose.to_string_lossy());
        assert!(refused(&changed, &b).contains("hub snapshots/<revision> path"));
    }

    #[test]
    fn tripwires_cannot_pass_a_numerically_identical_pair() {
        let mut r = run(3, 100);
        for p in r.score.records.iter_mut().filter(|p| p.position < 3) { p.agree = false; }
        r.score = Fidelity::from_records(r.score.records);
        let c = compare(&r, &r, 0.005, 0.005, 100, 1).unwrap();
        assert!(!c.absolute_pass); assert_eq!(c.top1_loss, 0.0); assert!(!c.pass);
        assert!(c.tripwires.iter().any(|s| s.contains("confident")));
    }
    #[test]
    fn paired_uncertainty_is_distinct_from_regression() {
        let baseline = run(2, 1000);
        let mut candidate = baseline.clone();
        for p in candidate.score.records.iter_mut().filter(|p| p.window == "0" && p.position < 8) {
            p.agree = false;
        }
        let result = compare(&candidate, &baseline, PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_BOOTSTRAP, PAIRED_SEED).unwrap();
        assert_eq!(result.decision, Some(Decision::Inconclusive));
        assert_eq!(result.top1_loss, 0.004);
        assert!(result.top1_upper95 >= PAIRED_MARGIN && !result.pass && result.absolute_pass);
        let improvement = compare(&baseline, &candidate, PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_BOOTSTRAP, PAIRED_SEED).unwrap();
        assert!(improvement.top1_loss < 0.0 && improvement.pass);
        for p in candidate.score.records.iter_mut().filter(|p| p.window == "0" && p.position < 12) {
            p.agree = false;
        }
        let result = compare(&candidate, &baseline, PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_BOOTSTRAP, PAIRED_SEED).unwrap();
        assert_eq!(result.decision, Some(Decision::Fail));
        assert!(result.top1_loss > PAIRED_MARGIN && !result.pass);
    }

    #[test]
    fn tied_arms_top1_uncertainty_passes_standard_v2_only() {
        // Statistical unit test using the existing generated-row test helper, not a reference fixture.
        // Equal and opposite disagreements are correlated within each window.
        let mut baseline = run(2, 1000);
        let mut candidate = baseline.clone();
        for p in candidate.score.records.iter_mut().filter(|p| p.window == "0" && p.position < 6) {
            p.agree = false;
        }
        for p in baseline.score.records.iter_mut().filter(|p| p.window == "1" && p.position < 6) {
            p.agree = false;
        }
        for tier in ["full", "standard-v2", "standard", "quick"] {
            baseline.tier = tier.into();
            candidate.tier = tier.into();
            let comparison = compare(&candidate, &baseline, PAIRED_MARGIN, PAIRED_MARGIN,
                PAIRED_BOOTSTRAP, PAIRED_SEED).unwrap();
            assert_eq!(comparison.top1_loss, 0.0);
            assert_eq!(comparison.kl_upper95, 0.0);
            assert!((0.0065..0.0075).contains(&comparison.top1_upper95), "{:?}", comparison.top1_upper95);
            assert!(comparison.absolute_pass && comparison.tripwires.is_empty());
            assert_eq!(comparison.pass, tier == "standard-v2");
            assert_eq!(comparison.decision, Some(if tier == "standard-v2" { Decision::Pass } else { Decision::Inconclusive }));
            assert_eq!(comparison.paired_policy, Some(PairedPolicy::for_tier(tier)));
            // This is still only a single-path diagnostic.
            assert_eq!(comparison.decision_scope, Some(DecisionScope::PathDiagnostic));
        }
    }

    #[test]
    fn tier_policy_keeps_strict_kl_and_inclusive_points() {
        for policy in [PairedPolicy::StrictBothUpper95, PairedPolicy::StandardV2PointKlUpper95] {
            let decide = |hard_failure, enough_windows, top, kl| policy.decision(
                hard_failure, enough_windows, [0.0; 2], [top, kl], [PAIRED_MARGIN; 2]);
            let points = |top, kl, top_upper, kl_upper| policy.decision(
                false, true, [top, kl], [top_upper, kl_upper], [PAIRED_MARGIN; 2]);
            assert_eq!(points(PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_MARGIN), Decision::Inconclusive);
            assert_eq!(points(0.006, 0.0, 0.006, 0.0), Decision::Fail);
            assert_eq!(points(0.0, 0.006, 0.0, 0.006), Decision::Fail);
            assert_eq!(decide(false, true, 0.004, 0.004), Decision::Pass);
            assert_eq!(decide(false, true, 0.004, PAIRED_MARGIN), Decision::Inconclusive);
            assert_eq!(decide(false, true, 0.004, 0.006), Decision::Inconclusive);
            assert_eq!(decide(false, false, 0.0, 0.0), Decision::Inconclusive);
            assert_eq!(decide(true, true, 0.0, 0.0), Decision::Fail);
            assert_eq!(decide(false, true, PAIRED_MARGIN, 0.0),
                if policy == PairedPolicy::StandardV2PointKlUpper95 { Decision::Pass } else { Decision::Inconclusive });
        }

        let mut baseline = run(2, 1000);
        for tier in ["full", "standard-v2"] {
            baseline.tier = tier.into();
            let mut candidate = baseline.clone();
            for p in candidate.score.records.iter_mut().filter(|p| p.position < 5) { p.agree = false; }
            let compare_candidate = |a: &Run| compare(a, &baseline,
                PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_BOOTSTRAP, PAIRED_SEED).unwrap();
            let at_margin = compare_candidate(&candidate);
            assert_eq!(at_margin.top1_loss, PAIRED_MARGIN);
            // Exact point equality is not a hard fail. Full's strict upper bound is still decisive.
            assert_eq!(at_margin.decision, Some(if tier == "standard-v2" { Decision::Pass } else { Decision::Inconclusive }));
            for p in candidate.score.records.iter_mut().filter(|p| p.position < 6) { p.agree = false; }
            assert_eq!(compare_candidate(&candidate).decision, Some(Decision::Fail));
            let mut candidate = baseline.clone();
            // Baseline KL is 0.01; this is safely above the allowed point difference.
            for p in &mut candidate.score.records { p.kl = 0.016; }
            assert_eq!(compare_candidate(&candidate).decision, Some(Decision::Fail));
        }
    }

    fn calibrated_run() -> Run {
        let mut r = run(4, 1000);
        r.tripwire_expect = Some(crate::reference::TripwireExpect {
            confident_top1_min: 0.95, top3_min: 0.97,
            confident_drop_margin: 0.01, top3_drop_margin: 0.005,
        });
        r
    }

    #[test]
    fn family_tripwires_allow_qualified_regimes_below_legacy_constants() {
        let mut r = calibrated_run();
        for p in &mut r.score.records {
            p.agree = p.position >= 30;
            p.top3_contained = p.position >= 20;
        }
        let c = compare(&r, &r, 0.005, 0.005, 100, 1).unwrap();
        assert!(c.pass);
        let metrics = c.calibrated_tripwires.unwrap();
        let confident = metrics.confident_top1.unwrap();
        assert_eq!(confident.baseline, 0.97);
        assert_eq!(confident.candidate, 0.97);
        assert_eq!(confident.loss, 0.0);
        assert_eq!(confident.lower95, 0.0);
        assert_eq!(confident.upper95, 0.0);
        assert_eq!(metrics.top3.baseline, 0.98);
        r.tripwire_expect = None;
        let legacy = compare(&r, &r, 0.005, 0.005, 100, 1).unwrap();
        assert!(!legacy.pass);
        assert!(legacy.calibrated_tripwires.is_none());
        assert!(legacy.tripwires.iter().any(|s| s.contains("<98%")));
        assert!(legacy.tripwires.iter().any(|s| s.contains("<99%")));
    }

    #[test]
    fn family_tripwires_reject_gross_not_merely_detectable_drops() {
        let baseline = calibrated_run();
        for (flips, gross) in [(4, false), (12, true)] {
            let mut candidate = baseline.clone();
            for p in &mut candidate.score.records {
                p.agree = p.position >= flips;
                p.top3_contained = p.position >= flips;
            }
            let c = compare(&candidate, &baseline, 0.005, 0.005, 100, 1).unwrap();
            assert_eq!(c.tripwires.iter().any(|s| s.contains("paired confident")), gross);
            assert_eq!(c.tripwires.iter().any(|s| s.contains("paired top3")), gross);
            assert_eq!(c.pass, !gross);
            let m = c.calibrated_tripwires.unwrap().confident_top1.unwrap();
            assert!((m.lower95 - flips as f64 / 1000.0).abs() < 1e-12);
            assert!((m.upper95 - m.lower95).abs() < 1e-12);
        }
        let mut top3 = baseline.clone();
        for p in &mut top3.score.records { p.top3_contained = p.position >= 6; }
        let c = compare(&top3, &baseline, 0.005, 0.005, 100, 1).unwrap();
        assert!(!c.pass);
        assert!(c.tripwires.iter().any(|s| s.contains("paired top3")));
        assert!(!c.tripwires.iter().any(|s| s.contains("paired confident")));
    }

    #[test]
    fn calibrated_runs_report_absent_confident_subset_and_legacy_json_roundtrip() {
        let mut r = calibrated_run();
        for p in &mut r.score.records { p.confident = false; }
        let c = compare(&r, &r, 0.005, 0.005, 100, 1).unwrap();
        assert!(c.pass);
        assert!(c.calibrated_tripwires.unwrap().confident_top1.is_none());
        r.tripwire_expect = None;
        let value = serde_json::to_value(&r).unwrap();
        assert!(value.get("tripwire_expect").is_none());
        let legacy: Run = serde_json::from_value(value).unwrap();
        assert!(legacy.tripwire_expect.is_none());
        let c = compare(&legacy, &legacy, 0.005, 0.005, 100, 1).unwrap();
        assert!(serde_json::to_value(c).unwrap().get("calibrated_tripwires").is_none());
    }

    #[test]
    fn family_tripwire_calibration_must_match_and_be_valid() {
        let r = calibrated_run();
        let mut other = r.clone();
        other.tripwire_expect.as_mut().unwrap().top3_min = 0.96;
        assert!(compare(&r, &other, 0.005, 0.005, 100, 1).is_err());
        for value in [f64::NAN, -0.1, 1.1] {
            other = r.clone();
            other.tripwire_expect.as_mut().unwrap().confident_top1_min = value;
            assert!(compare(&other, &other, 0.005, 0.005, 100, 1).is_err());
        }
        other = r.clone();
        other.tripwire_expect.as_mut().unwrap().confident_drop_margin = 0.0;
        assert!(compare(&other, &other, 0.005, 0.005, 100, 1).is_err());
        let mut prefill = r.clone(); prefill.path_shape = "prefill-shaped".into();
        prefill.tripwire_expect = None;
        assert!(compare_full(&r, &r, &prefill, &prefill, 100, 1).is_err());
        other = r.clone();
        for p in &mut other.score.records { p.top3_contained = p.position >= 31; }
        let c = compare(&other, &other, 0.005, 0.005, 100, 1).unwrap();
        assert!(c.tripwires.iter().any(|s| s.contains("family calibrated minimum")));
        assert!(!c.pass);
    }

    #[test]
    fn bootstrap_is_reproducible_and_preserves_unequal_counts() {
        let stats = [[1.0, 2.0], [4.0, 8.0], [6.0, 12.0]];
        let a = block_bootstrap(&stats, &[1, 2, 3], 5000, 7);
        assert_eq!(a, block_bootstrap(&stats, &[1, 2, 3], 5000, 7));
        assert!(a.iter().all(|s| s[1] == 2.0 * s[0]));
        assert_eq!(quantile(&[0.0, 10.0], 0.95), 9.5);
    }

    fn kv_auto_pool_run(
        gqa_kv: &str,
        swa_kv: &str,
        pool_tokens: &str,
        kv_format: &str,
    ) -> Run {
        let mut r = run(4, 16);
        r.settings = serde_json::json!({
            "model": "meta-models/Muse-Glimmer-1.5-30B",
            "family": "muse_glimmer",
            "snapshot": "/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
            "build": {"commit": "c0cb50ee"},
            "settings": [
                {"name": "concurrency", "value": "16", "source": "cli"},
                {"name": "pool-tokens", "value": pool_tokens, "source": "resolved"},
                {"name": "gqa-kv-cache", "value": gqa_kv, "source": "resolved"},
                {"name": "swa-kv-cache", "value": swa_kv, "source": "resolved"},
                {"name": "kv-format", "value": kv_format, "source": "resolved"},
                {"name": "draft-mode", "value": "no speculation", "source": "resolved"}
            ]
        });
        r
    }

    #[test]
    fn layout_ab_allows_auto_pool_tokens_with_kv_cache_format_changes() {
        let bf16 = kv_auto_pool_run(
            "bf16",
            "bf16",
            "2892864",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-bf16-v1[2x128]/draft=cold/tp=whole",
        );
        let rht_hex = "0af26114b08700d683b2a384566215b3c592325e2257a0dae6671ba33da3c421";
        for (label, gqa, swa, pool, fmt) in [
            ("fp8", "fp8", "fp8", "5717056", "muse_glimmer_swa_windows_v1/kv=gqa_rows-fp8-v1[2x128]/draft=cold/tp=whole"),
            ("i8", "i8", "i8", "5545600", "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole"),
            ("i8:i4m", "i8:i4m", "i8", "7096896", "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8:i4m-v1[2x128]/swa=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole"),
            ("i8:i4mr", "i8:i4mr", "i8", "7096896", &format!("muse_glimmer_swa_windows_v1/kv=gqa_rows-i8:i4mr-v1[2x128]/swa=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole/rht128={rht_hex}")),
        ] {
            let cand = kv_auto_pool_run(gqa, swa, pool, fmt);
            let res = compare_paired(&cand, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange)
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            assert!(res.pass, "{label}");
            let keys: Vec<&str> = res.layout_ab.as_ref().unwrap().differences.iter().map(|d| d.key.as_str()).collect();
            for expected in ["gqa-kv-cache", "swa-kv-cache", "pool-tokens", "kv-format"] {
                assert!(keys.contains(&expected), "{label}: missing diff {expected} in {keys:?}");
            }
        }

        // MLA KV cache format change with auto-scaled pool-tokens also works under --layout-ab.
        let mut mla_base = run(4, 16);
        mla_base.settings = serde_json::json!({
            "model": "zai-org/GLM-5.3",
            "snapshot": "/hub/models--zai-org--GLM-5.3/snapshots/aaaa",
            "build": {"commit": "b1"},
            "settings": [
                {"name": "pool-tokens", "value": "1048576", "source": "resolved"},
                {"name": "mla-kv-cache", "value": "bf16", "source": "resolved"},
                {"name": "kv-format", "value": "glm5_v1/kv=mla-bf16-v1[512+64]/draft=cold/tp=whole", "source": "resolved"}
            ]
        });
        let mut mla_fp8 = mla_base.clone();
        mla_fp8.settings["settings"][0]["value"] = serde_json::json!("2097152");
        mla_fp8.settings["settings"][1]["value"] = serde_json::json!("fp8");
        mla_fp8.settings["settings"][2]["value"] = serde_json::json!("glm5_v1/kv=mla-fp8-v1[512+64]/draft=cold/tp=whole");
        let res = compare_paired(&mla_fp8, &mla_base, 0.005, 0.005, 100, 1, Pairing::LayoutChange).unwrap();
        assert!(res.pass);
    }

    #[test]
    fn layout_ab_kv_cache_and_non_layout_pool_tokens_fail_closed() {
        let bf16 = kv_auto_pool_run(
            "bf16",
            "bf16",
            "2892864",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-bf16-v1[2x128]/draft=cold/tp=whole",
        );
        let i8 = kv_auto_pool_run(
            "i8",
            "i8",
            "5545600",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole",
        );

        // 1. Without --layout-ab, mismatched pool-tokens alongside KV cache format STILL fails closed!
        for pairing in [Pairing::SameCheckpoint, Pairing::CodeChange, Pairing::KernelChange] {
            assert!(
                compare_paired(&i8, &bf16, 0.005, 0.005, 100, 1, pairing).is_err(),
                "non-layout pairing must still refuse mismatched pool-tokens"
            );
        }

        // 2. Under --layout-ab WITHOUT a KV cache format change, pool-tokens changing alone fails closed!
        let mut pool_only = bf16.clone();
        pool_only.settings["settings"][1]["value"] = serde_json::json!("5545600");
        assert!(compare_paired(&pool_only, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());

        // 3. Under --layout-ab WITH KV cache format + pool-tokens change, unintended settings still fail closed!
        for (name, value) in [
            ("concurrency", "8"),
            ("draft-kv-cache", "bf16"),
            ("attention-precision", "fp32"),
            ("fp8-head", "on"),
            ("core-view", "k6-compact"),
            ("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT", "i8"),
            ("unknown-knob", "changed"),
        ] {
            let mut bad = i8.clone();
            let settings = bad.settings["settings"].as_array_mut().unwrap();
            settings.retain(|s| s["name"] != name);
            settings.push(serde_json::json!({"name": name, "value": value, "source": "cli"}));
            assert!(
                compare_paired(&bad, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err(),
                "{name} must fail closed under --layout-ab"
            );
        }

        // 4. Invalid KV value or non-numeric pool-tokens fails closed under --layout-ab.
        let mut bad_kv = i8.clone();
        bad_kv.settings["settings"][2]["value"] = serde_json::json!("bogus");
        assert!(compare_paired(&bad_kv, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());

        let mut bad_pool = i8.clone();
        bad_pool.settings["settings"][1]["value"] = serde_json::json!("not-a-number");
        assert!(compare_paired(&bad_pool, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());

        // 5. kv-format smuggling draft, geometry, schema, companion, invalid tp, or invalid rht128 fails closed.
        for bad_fmt in [
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=dflash:gqa_rows-i8-v1[2x128]/tp=whole",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[1x128]/draft=cold/tp=whole",
            "qwen4_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole/geometry=0000000000000001",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole/companion=aaaa",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=heads",
            "muse_glimmer_swa_windows_v1/kv=gqa_rows-i8-v1[2x128]/draft=cold/tp=whole/rht128=short",
        ] {
            let bad = kv_auto_pool_run("i8", "i8", "5545600", bad_fmt);
            assert!(
                compare_paired(&bad, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err(),
                "{bad_fmt} must fail closed"
            );
        }

        // 6. Model, snapshot, and prompt/row mismatches still fail closed under --layout-ab.
        let mut wrong_ckpt = i8.clone();
        wrong_ckpt.checkpoint = "other/model".into();
        assert!(compare_paired(&wrong_ckpt, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());

        let mut wrong_snap = i8.clone();
        wrong_snap.settings["snapshot"] = serde_json::json!("/hub/other/snapshots/bbbb");
        assert!(compare_paired(&wrong_snap, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());

        let mut wrong_rows = i8.clone();
        wrong_rows.score.records[0].window = "different-window".into();
        assert!(compare_paired(&wrong_rows, &bf16, 0.005, 0.005, 100, 1, Pairing::LayoutChange).is_err());
    }
}
