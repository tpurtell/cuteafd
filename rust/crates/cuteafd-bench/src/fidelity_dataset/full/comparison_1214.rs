//! Diagnostics for the Flash 1214 EXL3 experiment. There is deliberately no
//! qualification result here: the independent replay gate is outside this layer.
use super::super::MAX_ESTIMATOR_DIFFERENCE;
use super::VerifiedFull;
use crate::fidelity::{self, CalibratedTripwires, PairedPolicy, Run, PAIRED_BOOTSTRAP, PAIRED_MARGIN, PAIRED_SEED};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub struct BothPaths<'a> {
    pub decode: &'a VerifiedFull,
    pub prefill: &'a VerifiedFull,
}

#[derive(Serialize)]
pub struct Diagnostics {
    schema: &'static str,
    compact_estimator: &'static str,
    max_estimator_difference: f64,
    policy: PairedPolicy,
    bootstrap: usize,
    seed: u64,
    top1_margin: f64,
    kl_margin: f64,
    decode: PathStats,
    prefill: PathStats,
    numerical_evidence: Evidence,
}

#[derive(Serialize)]
struct PathStats {
    baseline_job: u64,
    repeat_job: u64,
    candidate_job: u64,
    noise: Estimators,
    candidate: Estimators,
}

/// The two estimates share window, position, role, block, bucket and engine
/// predictions. KL, reference argmax and NLL, agreement, confidence and top-3
/// containment use each estimator's own reference probabilities and tie order.
#[derive(Serialize)]
struct Estimators {
    full_vocab_verified: Paired,
    compact: Paired,
    // Signed differences are compact minus direct full vocabulary.
    delta_difference: f64,
    bound_difference: f64,
    diagnostic_pass_matches: bool,
    estimators_agree: bool,
}

/// Both estimators may agree that a comparison failed. Evaluate the
/// independent default repeats before considering either candidate path.
#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Evidence {
    UnstableRepeat,
    EstimatorMismatch,
    CandidateOutsideGate,
    WithinGates,
}

#[derive(Clone, Copy)]
struct Checks {
    direct: bool,
    compact: bool,
    agree: bool,
}

impl Estimators {
    fn checks(&self) -> Checks {
        Checks {
            direct: self.full_vocab_verified.diagnostic_pass,
            compact: self.compact.diagnostic_pass,
            agree: self.estimators_agree,
        }
    }
}

fn assess(repeats: [Checks; 2], candidates: [Checks; 2]) -> Evidence {
    if repeats.iter().any(|r| !r.direct || !r.compact) {
        Evidence::UnstableRepeat
    } else if repeats.iter().chain(&candidates).any(|r| !r.agree) {
        Evidence::EstimatorMismatch
    } else if candidates.iter().any(|r| !r.direct || !r.compact) {
        Evidence::CandidateOutsideGate
    } else {
        Evidence::WithinGates
    }
}

pub(super) fn agrees(delta: f64, bound: f64, diagnostic_pass_matches: bool) -> bool {
    diagnostic_pass_matches && delta.abs() <= MAX_ESTIMATOR_DIFFERENCE && bound.abs() <= MAX_ESTIMATOR_DIFFERENCE
}

#[derive(Serialize)]
struct Paired {
    kl_delta_by_block: BTreeMap<String, f64>,
    kl_delta: f64,
    kl_upper95: f64,
    diagnostic_pass: bool,
    top1_loss: f64,
    top1_upper95: f64,
    positions: usize,
    windows: usize,
    discordance: f64,
    tripwires: Vec<String>,
    calibrated_tripwires: CalibratedTripwires,
    baseline_absolute_reasons: Vec<String>,
    candidate_absolute_reasons: Vec<String>,
}

// The resolved flag and its launch spelling must agree. Only their values
// may vary. Keep the sources, defaults, capacity, peers and deployment settings.
pub(super) fn fixed_server(server: &Value, precision: &str) -> Result<Value> {
    let mut fixed = server.clone();
    fixed.as_object_mut().context("missing server metadata")?.remove("build");
    let settings = fixed["settings"].as_array_mut().context("missing settings")?;
    for name in ["exl3-prefill", "CUTEAFD_EXL3_PREFILL"] {
        let target = settings.iter_mut().find(|s| s["name"] == name).with_context(|| format!("missing {name}"))?;
        ensure!(target["value"] == precision, "wrong {name} precision");
        target.as_object_mut().context("invalid setting")?.remove("value");
    }
    Ok(fixed)
}

fn independent(jobs: [[u64; 2]; 3]) -> Result<()> {
    // Both paths may share one launch. Never reuse a job across launches.
    for (i, arm) in jobs.iter().enumerate() {
        ensure!(
            arm.iter().all(|id| *id != 0 && !jobs[..i].iter().flatten().any(|prior| prior == id)),
            "baseline, repeat and candidate need independent jobs"
        );
    }
    Ok(())
}

impl BothPaths<'_> {
    fn jobs(&self) -> [u64; 2] {
        [self.decode.job_id(), self.prefill.job_id()]
    }

    fn check(&self, precision: &str, baseline: &VerifiedFull) -> Result<()> {
        ensure!(
            self.decode.path_shape() == "decode-shaped" && self.prefill.path_shape() == "prefill-shaped",
            "each launch needs decode and prefill measurements"
        );
        ensure!(self.decode.arm() == self.prefill.arm(), "arm label differs between paths");
        let fixed = fixed_server(baseline.server(), "exact")?;
        for measurement in [self.decode, self.prefill] {
            let a = &measurement.capture;
            let b = &baseline.capture;
            ensure!(
                a.dataset == b.dataset
                    && a.set_sha256 == b.set_sha256
                    && a.reference_sha256 == b.reference_sha256
                    && a.reference_selection == b.reference_selection
                    && a.checkpoint == b.checkpoint
                    && a.snapshot_revision == b.snapshot_revision
                    && a.engine == b.engine
                    && a.format == b.format
                    && a.verify_rows == b.verify_rows,
                "different full panels, checkpoints or engine paths"
            );
            ensure!(fixed_server(&a.server, precision)? == fixed, "different server settings outside EXL3 prefill");
        }
        Ok(())
    }
}

pub(super) fn expert_precision(
    server: &Value,
    selection: &crate::fidelity_match::Resolution,
) -> Result<crate::fidelity_precision::Precision> {
    let snapshot = Path::new(server["snapshot"].as_str().context("missing snapshot")?);
    let local = crate::fidelity_match::served_snapshot_path(super::MODEL, Some(snapshot))
        .context("missing local quant snapshot")?;
    ensure!(local.file_name().and_then(|s| s.to_str()) == Some(super::SNAPSHOT), "wrong local quant snapshot");
    let precision = crate::fidelity_precision::resolve(
        super::MODEL,
        Some(&local),
        &server["settings"],
        &selection.reference_root,
        Some(&selection),
    )?;
    ensure!(precision.format == "exl3" && !precision.reference_root_format, "unexpected expert precision");
    Ok(precision)
}

const COMPACT: &str = "reference-top1024-plus-tail";

enum Estimator {
    Direct,
    Compact,
}

/// Only authenticated rows enter the statistics engine. This temporary
/// input is never emitted or accepted from a saved run.
fn statistics_input(measurement: &VerifiedFull, estimator: Estimator) -> Result<Run> {
    let (kind, score) = match estimator {
        Estimator::Direct => ("full-vocabulary", &measurement.generated),
        Estimator::Compact => (COMPACT, &measurement.compact),
    };
    let c = &measurement.capture;
    let mut server = c.server.clone();
    server.as_object_mut().context("missing server")?.remove("build");
    let selection: crate::fidelity_match::Resolution = serde_json::from_value(c.reference_selection.clone())?;
    let precision = expert_precision(&server, &selection)?;
    Ok(Run {
        schema: "cuteafd.fidelity.run/2".into(),
        arm: c.arm.clone(),
        checkpoint: c.checkpoint.clone(),
        family: Some(c.engine.clone()),
        set_sha256: c.set_sha256.clone(),
        reference_sha256: c.reference_sha256.clone(),
        tier: c.tier.clone(),
        path_shape: c.path_shape.clone(),
        kl_kind: kind.into(),
        verify_rows: None,
        dataset: Some(c.dataset.clone()),
        reference_selection: Some(selection),
        standard_balance: None,
        engine: c.engine.clone(),
        settings: server,
        seconds: 0.,
        score: score.clone(),
        floor_top1: measurement.expect.top1_min,
        floor_kl: measurement.expect.kl_max,
        precision: Some(precision),
        tripwire_expect: Some(measurement.expect.tripwires.clone().context("missing published tripwires")?),
    })
}

fn matching_estimators(a: &str, b: &str) -> bool {
    a == b && matches!(a, "full-vocabulary" | COMPACT)
}

fn paired(a: &Run, b: &Run) -> Result<Paired> {
    ensure!(
        a.tier == "full" && b.tier == "full" && matching_estimators(&a.kl_kind, &b.kl_kind),
        "unexpected estimator or tier"
    );
    let result = fidelity::compare(a, b, PAIRED_MARGIN, PAIRED_MARGIN, PAIRED_BOOTSTRAP, PAIRED_SEED)?;
    ensure!(result.paired_policy == Some(PairedPolicy::StrictBothUpper95), "expected strict full statistics");
    let baseline = b.score.groups("block");
    let mut kl_delta_by_block = BTreeMap::new();
    for (block, score) in a.score.groups("block") {
        let base = baseline.get(&block).context("missing baseline content block")?;
        kl_delta_by_block.insert(block, score.kl - base.kl);
    }
    Ok(Paired {
        kl_delta_by_block,
        kl_delta: result.kl_delta,
        kl_upper95: result.kl_upper95,
        diagnostic_pass: result.diagnostic_pass.context("missing path diagnostic")?,
        top1_loss: result.top1_loss,
        top1_upper95: result.top1_upper95,
        positions: result.positions,
        windows: result.windows,
        discordance: result.discordance,
        tripwires: result.tripwires,
        calibrated_tripwires: result.calibrated_tripwires.context("missing full tripwires")?,
        baseline_absolute_reasons: result.baseline_verdict.context("missing baseline diagnostics")?.reasons,
        candidate_absolute_reasons: result.candidate_verdict.context("missing candidate diagnostics")?.reasons,
    })
}

fn path(baseline: &VerifiedFull, repeat: &VerifiedFull, candidate: &VerifiedFull) -> Result<PathStats> {
    let b = statistics_input(baseline, Estimator::Direct)?;
    let compact_base = statistics_input(baseline, Estimator::Compact)?;
    let compare = |arm: &VerifiedFull| -> Result<Estimators> {
        let full = paired(&statistics_input(arm, Estimator::Direct)?, &b)?;
        let compact = paired(&statistics_input(arm, Estimator::Compact)?, &compact_base)?;
        let delta_difference = compact.kl_delta - full.kl_delta;
        let bound_difference = compact.kl_upper95 - full.kl_upper95;
        let diagnostic_pass_matches = compact.diagnostic_pass == full.diagnostic_pass;
        Ok(Estimators {
            full_vocab_verified: full,
            compact,
            delta_difference,
            bound_difference,
            diagnostic_pass_matches,
            estimators_agree: agrees(delta_difference, bound_difference, diagnostic_pass_matches),
        })
    };
    Ok(PathStats {
        baseline_job: baseline.job_id(),
        repeat_job: repeat.job_id(),
        candidate_job: candidate.job_id(),
        noise: compare(repeat)?,
        candidate: compare(candidate)?,
    })
}

/// A/A and A/B use the very same default run as baseline. Both paths and all
/// three launches must be authenticated before computing any paired statistics.
pub fn measure(exact: BothPaths<'_>, repeat: BothPaths<'_>, int8: BothPaths<'_>) -> Result<Diagnostics> {
    independent([exact.jobs(), repeat.jobs(), int8.jobs()])?;
    exact.check("exact", exact.decode)?;
    repeat.check("exact", exact.decode)?;
    int8.check("int8", exact.decode)?;
    let decode = path(exact.decode, repeat.decode, int8.decode)?;
    let prefill = path(exact.prefill, repeat.prefill, int8.prefill)?;
    let numerical_evidence = assess(
        [decode.noise.checks(), prefill.noise.checks()],
        [decode.candidate.checks(), prefill.candidate.checks()],
    );
    Ok(Diagnostics {
        schema: "cuteafd.fidelity.full-1214-diagnostics/2",
        compact_estimator: COMPACT,
        max_estimator_difference: MAX_ESTIMATOR_DIFFERENCE,
        policy: PairedPolicy::StrictBothUpper95,
        bootstrap: PAIRED_BOOTSTRAP,
        seed: PAIRED_SEED,
        top1_margin: PAIRED_MARGIN,
        kl_margin: PAIRED_MARGIN,
        decode,
        prefill,
        numerical_evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn agreement_alone_never_clears_either_gate() {
        let good = Checks { direct: true, compact: true, agree: true };
        let failed = Checks { direct: false, compact: false, agree: true };
        let mismatch = Checks { agree: false, ..good };
        assert_eq!(assess([good; 2], [good; 2]), Evidence::WithinGates);
        for i in 0..2 {
            let pair = |check| {
                let mut paths = [good; 2];
                paths[i] = check;
                paths
            };
            assert_eq!(assess(pair(failed), pair(mismatch)), Evidence::UnstableRepeat);
            assert_eq!(assess(pair(mismatch), [good; 2]), Evidence::EstimatorMismatch);
            assert_eq!(assess([good; 2], pair(mismatch)), Evidence::EstimatorMismatch);
            assert_eq!(assess([good; 2], pair(failed)), Evidence::CandidateOutsideGate);
        }
    }

    #[test]
    fn paired_runs_require_the_same_supported_estimator() {
        for kind in [COMPACT, "full-vocabulary"] {
            assert!(matching_estimators(kind, kind));
        }
        assert!(!matching_estimators(COMPACT, "full-vocabulary"));
        assert!(!matching_estimators("full-vocabulary", COMPACT));
        assert!(!matching_estimators("qualified-top1024-plus-tail", "qualified-top1024-plus-tail"));
    }

    #[test]
    fn agreement_requires_both_inclusive_bounds_and_matching_path_diagnostics() {
        assert!(agrees(-1e-4, 1e-4, true));
        assert!(!agrees(0., 0., false));
        for outside in [-1.00001e-4, 1.00001e-4, f64::NAN] {
            assert!(!agrees(outside, 0., true));
            assert!(!agrees(0., outside, true));
        }
    }
    #[test]
    fn repeat_cannot_reuse_a_job_even_on_the_other_path() {
        independent([[1, 1], [2, 2], [3, 3]]).unwrap();
        independent([[1, 2], [3, 4], [5, 6]]).unwrap();
        for jobs in
            [[[1, 2], [2, 3], [4, 5]], [[1, 2], [3, 4], [5, 1]], [[1, 2], [3, 4], [4, 5]], [[0, 1], [2, 3], [4, 5]]]
        {
            assert!(independent(jobs).is_err());
        }
    }
}
