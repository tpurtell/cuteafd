//! Offline Standard-v2 diagnostic only. Never accept saved scores or upgrade
//! the immutable publication's reference-only estimator to paired status.
use super::{artifact, read_panel, Experiment, Panel, Receipt, VerifiedFull};
use crate::fidelity::{self, Run, PAIRED_BOOTSTRAP, PAIRED_MARGIN, PAIRED_SEED};
use crate::fidelity_dataset as dataset;
use crate::reference::Fidelity;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

const SERVER: &str = "7eede6a318f24aaa1c0eb7fcc4c4a58003664faf";
const CLIENT: &str = "c282bdafcaa1207a259faad990e2ca7924243adf0c092a5e4b8caf27688d9eef";
const NEMO: Experiment = Experiment {
    revision: dataset::NEMOCHONK_REVISION,
    config: dataset::NEMOCHONK_CONFIG,
    manifest: dataset::NEMOCHONK_MANIFEST_SHA256,
    validation: "59b3b489f40ad6693ed2ab09ff99f70d74518f06c582da6662e0abae80bf5eb2",
    model: "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw",
    snapshot: "6a2e33b5684de8168d2b7b1916f2088895a8d2af",
    family: "nemochonk",
    precision_setting: "exl3-decode",
    candidate: "core:exact,rtx:int8",
    vocab: 262144,
    windows: 76,
    generated: 27622,
};

fn receipts(job: u64, log: &str) -> Result<Vec<&str>> {
    let mut lines = log.lines().filter(|s| s.starts_with("nemo1167 receipt "));
    let mut hashes = Vec::new();
    for arm in ["exact", "routed"] {
        for path in ["decode", "prefill"] {
            let prefix = format!("nemo1167 receipt {job} {arm} {path} ");
            let hash = lines
                .next()
                .and_then(|line| line.strip_prefix(&prefix))
                .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .context("missing or misordered durable receipt")?;
            ensure!(!hashes.contains(&hash), "duplicate receipt");
            hashes.push(hash);
        }
    }
    ensure!(lines.next().is_none(), "ambiguous capture job");
    Ok(hashes)
}

fn fixed_server(server: &Value, routed: bool) -> Result<Value> {
    let mut fixed = server.clone();
    ensure!(
        fixed["build"]["commit"] == SERVER && (fixed["build"]["dirty"] == false || fixed["build"]["dirty"] == "0"),
        "unexpected NemoChonk build"
    );
    let settings = fixed["settings"].as_array_mut().context("missing settings")?;
    for (name, value) in [
        ("exl3-decode", if routed { NEMO.candidate } else { "exact" }),
        ("ranks", "2"),
        ("decode-rows", "64"),
        ("mtp", "3"),
        ("prefill-scoring", "streamed"),
    ] {
        ensure!(
            settings
                .iter()
                .any(|s| s["name"] == name && s["value"] == value && s["source"] == "resolved"),
            "unexpected resolved {name}"
        );
    }
    for setting in settings {
        if setting["name"] == "CUTEAFD_EXL3_DECODE" {
            ensure!(
                setting["value"] == if routed { "rtx:int8" } else { "exact" },
                "unexpected decode request"
            );
        }
        // INT8 scratch changes the automatically sized KV pool. Keep its source
        // and default fixed, and check the actual value within each launch below.
        if matches!(
            setting["name"].as_str(),
            Some("CUTEAFD_EXL3_DECODE" | "exl3-decode" | "pool-tokens")
        ) {
            setting["value"] = Value::Null;
        }
    }
    Ok(fixed)
}

fn verified_runs(panel: &Panel, path: &str, verified: &VerifiedFull) -> Result<[Run; 2]> {
    let c = &verified.capture;
    let windows = panel.windows.iter().collect::<Vec<_>>();
    dataset::validate_standard(&windows, dataset::scored_positions)?;
    let decode = dataset::split_ids(&windows, "decode")?;
    let prefill = dataset::split_ids(&windows, "prefill")?;
    let (ids, expected) = if path == "decode" {
        (&decode, 13900)
    } else {
        (&prefill, 13722)
    };
    ensure!(ids.len() == 38, "unexpected Standard split");
    let selection: crate::fidelity_match::Resolution = serde_json::from_value(c.reference_selection.clone())?;
    let snapshot = Path::new(c.server["snapshot"].as_str().context("snapshot")?);
    let precision = crate::fidelity_precision::resolve(
        NEMO.model,
        Some(snapshot),
        &c.server["settings"],
        &selection.reference_root,
        Some(&selection),
    )?;
    ensure!(
        precision.format == "fitq" && !precision.reference_root_format,
        "unexpected expert precision"
    );
    let mut identity = c.dataset.clone();
    identity["standard_subset"] = json!({"version":dataset::STANDARD_TIER,
        "sha256":dataset::STANDARD_SPLIT_SHA256,"mode":"38 decode / 38 prefill","decode":decode,"prefill":prefill});
    let metadata = Run {
        schema: "cuteafd.fidelity.run/2".into(),
        arm: c.arm.clone(),
        checkpoint: c.checkpoint.clone(),
        family: Some(c.engine.clone()),
        set_sha256: c.set_sha256.clone(),
        reference_sha256: c.reference_sha256.clone(),
        tier: dataset::STANDARD_TIER.into(),
        path_shape: c.path_shape.clone(),
        kl_kind: String::new(),
        verify_rows: None,
        dataset: Some(identity),
        reference_selection: Some(selection),
        standard_balance: None,
        engine: c.engine.clone(),
        settings: c.server.clone(),
        seconds: 0.,
        score: Fidelity::default(),
        floor_top1: verified.expect.top1_min,
        floor_kl: verified.expect.kl_max,
        precision: Some(precision),
        tripwire_expect: verified.expect.tripwires.clone(),
    };
    standard(metadata, &verified.generated, &verified.compact, ids, expected)
}

fn standard(
    mut run: Run,
    original: &Fidelity,
    compact: &Fidelity,
    ids: &[String],
    expected: usize,
) -> Result<[Run; 2]> {
    let select = |scored: &Fidelity| -> Result<Fidelity> {
        let records = scored
            .records
            .iter()
            .filter(|p| p.role == "gen" && ids.contains(&p.window))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(records.len() == expected, "wrong generated subset");
        Ok(Fidelity::from_records(records))
    };
    run.kl_kind = "full-vocabulary".into();
    let mut estimate = run.clone();
    estimate.kl_kind = "reference-top1024-plus-tail".into();
    run.score = select(original)?;
    estimate.score = select(compact)?;
    Ok([run, estimate])
}

#[derive(serde::Serialize)]
struct PathEvidence {
    original: fidelity::Comparison,
    compact: fidelity::Comparison,
    delta_difference: f64,
    bound_difference: f64,
    verdicts_agree: bool,
    estimators_agree: bool,
}

fn compare(base: &[Run; 2], arm: &[Run; 2]) -> Result<PathEvidence> {
    let paired = |i: usize| {
        fidelity::compare(
            &arm[i],
            &base[i],
            PAIRED_MARGIN,
            PAIRED_MARGIN,
            PAIRED_BOOTSTRAP,
            PAIRED_SEED,
        )
    };
    let mut original = paired(0)?;
    let mut compact = paired(1)?;
    let delta = compact.kl_delta - original.kl_delta;
    let bound = compact.kl_upper95 - original.kl_upper95;
    let verdicts_agree = matches!(
        original.decision,
        Some(fidelity::Decision::Pass | fidelity::Decision::Fail | fidelity::Decision::Inconclusive)
    ) && original.decision == compact.decision;
    let estimators_agree = super::comparison_1214::agrees(delta, bound, verdicts_agree);
    // Preserve the diagnostic verdict, but never expose a qualification pass.
    for comparison in [&mut original, &mut compact] {
        comparison.pass = false;
        comparison.decision = Some(fidelity::Decision::Unqualified);
    }
    Ok(PathEvidence {
        original,
        compact,
        delta_difference: delta,
        bound_difference: bound,
        verdicts_agree,
        estimators_agree,
    })
}

pub(crate) fn run(cache: &Path, source: &Path, root: &Path, job: u64, log: &str) -> Result<Value> {
    let hashes = receipts(job, log)?;
    let root = root.canonicalize()?.join(format!("full-{job}-probes"));
    ensure!(!root.is_symlink(), "symlinked capture root");
    let panel = Panel::load(cache, source, &NEMO)?;
    let mut runs = Vec::new();
    let mut fixed = None;
    for arm in ["exact", "routed"] {
        let dir = root.join(arm);
        for path in ["decode", "prefill"] {
            let bytes = artifact(&dir, &format!("{path}.receipt.json"), hashes[runs.len()], 1 << 20)?;
            let event: Value = serde_json::from_slice(&bytes)?;
            let shape = format!("{path}-shaped");
            let dump = dir.join(path);
            let command: Vec<String> = serde_json::from_value(event["command"].clone())?;
            ensure!(
                event["job_id"] == job
                    && event["arm"] == arm
                    && event["path_shape"] == shape
                    && event["client_sha256"] == CLIENT
                    && matches!(event["exit"].as_u64(), Some(0 | 3))
                    && command
                        .windows(2)
                        .any(|p| p[0] == "--dump-dir" && Path::new(&p[1]) == dump),
                "wrong capture job, arm, path or client"
            );
            // Check the independently recorded launch before reading 38 GiB of rows.
            let settings = &event["settings"];
            ensure!(
                settings
                    .as_array()
                    .is_some_and(|v| v.iter().any(|s| s["name"] == NEMO.precision_setting
                        && s["source"] == "resolved"
                        && s["value"] == if arm == "exact" { "exact" } else { NEMO.candidate })),
                "wrong launch settings"
            );
            let verified = read_panel(
                &panel,
                source,
                &dump,
                &Receipt {
                    manifest_sha256: event["manifest_sha256"].as_str().context("missing capture digest")?,
                    job_id: job,
                    command: &command,
                    arm,
                    precision: if arm == "exact" { "exact" } else { NEMO.candidate },
                    path_shape: &shape,
                    settings,
                },
            )?;
            let identity = (
                fixed_server(verified.server(), arm == "routed")?,
                verified.capture.reference_selection.clone(),
            );
            ensure!(
                fixed.get_or_insert_with(|| identity.clone()) == &identity,
                "server or reference changed"
            );
            runs.push(verified_runs(&panel, path, &verified)?);
        }
    }
    let mut result = report(job, &hashes, &runs)?;
    // Bind each start to its ordered durable receipts and the checked server
    // metadata without copying local paths or environment values into reports.
    for i in [0, 2] {
        let run = &runs[i][0];
        result["captures"][&run.arm] = json!({
            "decode_receipt_sha256": hashes[i],
            "prefill_receipt_sha256": hashes[i + 1],
            "server_json_sha256": dataset::digest(&serde_json::to_vec(&run.settings)?),
            "set_sha256": run.set_sha256,
            "reference_sha256": run.reference_sha256,
        });
    }
    Ok(result)
}

fn report(job: u64, hashes: &[&str], runs: &[[Run; 2]]) -> Result<Value> {
    let pool = |i: usize| -> Result<Value> {
        let server = &runs[i][0].settings;
        ensure!(
            *server == runs[i + 1][0].settings,
            "server changed between paths within a launch"
        );
        Ok(server["settings"]
            .as_array()
            .context("missing settings")?
            .iter()
            .find(|s| s["name"] == "pool-tokens")
            .map_or(Value::Null, |s| s["value"].clone()))
    };
    let decode = compare(&runs[0], &runs[2])?;
    let prefill = compare(&runs[1], &runs[3])?;
    Ok(
        json!({"schema":"cuteafd.fidelity.nemochonk-diagnostics/1","decision":"unqualified",
        "reference_note":"Agreement compares the published F16 top-1024 plus tail against the full F16 archive. It does not establish agreement with the F32 teacher.",
        "pool_tokens":{"exact":pool(0)?,"routed":pool(2)?},
        "job":job,"receipt_sha256":hashes,"server_commit":SERVER,"client_sha256":CLIENT,
        "model":NEMO.model,"snapshot":NEMO.snapshot,"manifest_sha256":NEMO.manifest,
        "validation_sha256":NEMO.validation,"dataset":runs[0][0].dataset,
        "max_estimator_difference":dataset::MAX_ESTIMATOR_DIFFERENCE,
        "both_paths_agree":decode.estimators_agree && prefill.estimators_agree,
        "decode":decode,"prefill":prefill}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    // Launch metadata only. No fake reference, capture or job receipt.
    fn server(routed: bool) -> Value {
        let settings: Vec<_> = [
            ("exl3-decode", if routed { "core:exact,rtx:int8" } else { "exact" }),
            ("ranks", "2"),
            ("decode-rows", "64"),
            ("mtp", "3"),
            ("prefill-scoring", "streamed"),
            ("pool-tokens", if routed { "999424" } else { "1000448" }),
            ("prefill-rows", "4096"),
        ]
        .into_iter()
        .map(|(name, value)| json!({"name":name,"value":value,"source":"resolved"}))
        .collect();
        json!({"build":{"commit":SERVER,"dirty":false},"settings":settings})
    }

    #[test]
    fn only_decode_and_derived_pool_may_change() -> Result<()> {
        let exact = server(false);
        let mut routed = server(true);
        assert!(fixed_server(&exact, true).is_err());
        assert!(fixed_server(&routed, false).is_err());
        let base = fixed_server(&exact, false)?;
        assert_eq!(base, fixed_server(&routed, true)?);
        routed["settings"][6]["value"] = "2048".into();
        assert_ne!(base, fixed_server(&routed, true)?);
        Ok(())
    }

    #[test]
    fn diagnostic_preserves_direction_tail_and_unqualified_status() -> Result<()> {
        let sample = crate::sample::full_report();
        let panel = sample.panel("fidelity_full").unwrap().latest().unwrap();
        let measured = |path: &str, routed: bool| -> Result<[Run; 2]> {
            let mut run: Run = serde_json::from_value(panel[path].clone())?;
            run.arm = if routed { "routed" } else { "exact" }.into();
            run.settings = server(routed);
            run.tier = dataset::STANDARD_TIER.into();
            let mut compact = std::mem::take(&mut run.score);
            let is_decode = path == "decode";
            let ids: [String; 2] = if is_decode {
                ["a00".into(), "a01".into()]
            } else {
                ["a32".into(), "a33".into()]
            };
            for p in &mut compact.records {
                if p.position == 0 {
                    p.role = "ctx".into();
                    p.kl += 1.;
                } else if routed && !is_decode {
                    p.kl += 0.00499;
                }
            }
            // Perturb the sample generator's scores only. Redistributing equal
            // tail bins by factors (1-e,1+e) adds -mass/2 * ln(1-e²) to full
            // KL while leaving the compact tail total unchanged.
            let mut original = compact.clone();
            if routed {
                let e: f64 = if is_decode { 0.05 } else { 0.01 };
                for p in &mut original.records {
                    p.kl -= (1. - (-p.ref_nll).exp()) * 0.5 * (1. - e * e).ln();
                }
            }
            let pair = standard(run, &original, &compact, &ids, 14)?;
            for r in &pair {
                assert!(r
                    .score
                    .records
                    .iter()
                    .all(|p| p.role == "gen" && ids.contains(&p.window)));
            }
            Ok(pair)
        };
        let mut runs = [
            measured("decode", false)?,
            measured("prefill", false)?,
            measured("decode", true)?,
            measured("prefill", true)?,
        ];
        let out = report(1, &[], &runs)?;
        assert_eq!(out["decision"], "unqualified");
        assert_eq!(out["both_paths_agree"], false);
        assert_eq!(out["decode"]["verdicts_agree"], true);
        assert_eq!(out["prefill"]["verdicts_agree"], false);
        assert_eq!(out["pool_tokens"], json!({"exact":"1000448","routed":"999424"}));
        for path in ["decode", "prefill"] {
            let stats = &out[path];
            assert_eq!(stats["estimators_agree"], false);
            for estimator in ["original", "compact"] {
                let result = &stats[estimator];
                assert_eq!(result["pass"], false);
                assert_eq!(result["decision"], "unqualified");
                assert_eq!(result["diagnostic_pass"], path == "decode" || estimator == "compact");
                assert_eq!(result["positions"], 14);
                assert_eq!(result["candidate_arm"], "routed");
                assert_eq!(result["baseline_arm"], "exact");
            }
        }
        let delta = out["decode"]["original"]["kl_delta"].as_f64().unwrap();
        assert!(delta > dataset::MAX_ESTIMATOR_DIFFERENCE);
        assert_eq!(out["decode"]["compact"]["kl_delta"], 0.0);
        assert_eq!(out["decode"]["delta_difference"], -delta);
        assert_eq!(out["decode"]["bound_difference"], -delta);
        // Prefill differs only by a sub-tolerance amount across the decision boundary.
        assert!(out["prefill"]["delta_difference"].as_f64().unwrap().abs() < dataset::MAX_ESTIMATOR_DIFFERENCE);
        assert!(compare(&runs[0], &runs[0])?.estimators_agree);
        runs[1][0].settings["settings"][5]["value"] = "999424".into();
        assert!(report(1, &[], &runs).is_err());
        Ok(())
    }

    #[test]
    fn missing_or_ambiguous_receipts_are_rejected() {
        let mut log = String::new();
        for (arm, path, hash) in [
            ("exact", "decode", CLIENT),
            ("exact", "prefill", NEMO.manifest),
            ("routed", "decode", NEMO.validation),
            ("routed", "prefill", dataset::STANDARD_SPLIT_SHA256),
        ] {
            assert!(receipts(1, &log).is_err());
            log.push_str(&format!("nemo1167 receipt 1 {arm} {path} {hash}\n"));
        }
        assert_eq!(receipts(1, &log).unwrap().len(), 4);
        assert!(receipts(2, &log).is_err());
        assert!(receipts(1, &log.replace(CLIENT, NEMO.manifest)).is_err());
        assert!(receipts(1, &log.repeat(2)).is_err());
    }

    #[test]
    #[ignore = "requires the local FITQ 2.0 NemoChonk snapshot"]
    fn local_nemochonk_checkpoint() -> Result<()> {
        let snapshot = crate::fidelity_match::hub()
            .join(format!("models--{}", NEMO.model.replace('/', "--")))
            .join("snapshots")
            .join(NEMO.snapshot);
        let selection = crate::fidelity_match::resolve(NEMO.model, Some(&snapshot))?;
        assert_eq!(selection.resolved_chain, [[NEMO.model, dataset::NEMOCHONK_ROOT]]);
        let precision = crate::fidelity_precision::resolve(
            NEMO.model,
            Some(&snapshot),
            &json!([]),
            &selection.reference_root,
            Some(&selection),
        )?;
        assert_eq!(precision.format, "fitq");
        assert!(!precision.reference_root_format);
        Ok(())
    }

    #[test]
    #[ignore = "requires the original NemoChonk full archive and pinned dataset cache"]
    fn retained_nemochonk_archive() -> Result<()> {
        let cache = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_HF_CACHE").unwrap());
        let source = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_VALIDATION_DIR").unwrap());
        let panel = Panel::load(&cache, &source, &NEMO)?;
        let windows = panel.windows.iter().collect::<Vec<_>>();
        dataset::validate_standard(&windows, dataset::scored_positions)?;
        for (path, expected) in [("decode", 13900), ("prefill", 13722)] {
            let ids = dataset::split_ids(&windows, path)?;
            assert_eq!(ids.len(), 38);
            let count = windows
                .iter()
                .filter(|w| ids.contains(&w.id))
                .flat_map(|w| &w.roles[w.score_from..])
                .filter(|r| *r == "gen")
                .count();
            assert_eq!(count, expected);
        }
        for r in &panel.rows.windows {
            super::super::reference_bytes(&source, r)?;
        }
        Ok(())
    }
}
