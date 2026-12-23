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
        if setting["name"] == "CUTEAFD_EXL3_DECODE" || setting["name"] == "exl3-decode" {
            setting["value"] = Value::Null;
        }
    }
    Ok(fixed)
}

fn standard(panel: &Panel, path: &str, verified: &VerifiedFull) -> Result<[Run; 2]> {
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
    let make = |kind: &str, scored: &Fidelity| -> Result<Run> {
        let records = scored
            .records
            .iter()
            .filter(|p| ids.contains(&p.window))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(
            records.len() == expected && records.iter().all(|p| p.role == "gen"),
            "wrong generated subset"
        );
        Ok(Run {
            schema: "cuteafd.fidelity.run/2".into(),
            arm: c.arm.clone(),
            checkpoint: c.checkpoint.clone(),
            family: Some(c.engine.clone()),
            set_sha256: c.set_sha256.clone(),
            reference_sha256: c.reference_sha256.clone(),
            tier: dataset::STANDARD_TIER.into(),
            path_shape: c.path_shape.clone(),
            kl_kind: kind.into(),
            verify_rows: None,
            dataset: Some(identity.clone()),
            reference_selection: Some(selection.clone()),
            standard_balance: None,
            engine: c.engine.clone(),
            settings: c.server.clone(),
            seconds: 0.,
            score: Fidelity::from_records(records),
            floor_top1: verified.expect.top1_min,
            floor_kl: verified.expect.kl_max,
            precision: Some(precision.clone()),
            tripwire_expect: verified.expect.tripwires.clone(),
        })
    };
    Ok([
        make("full-vocabulary", &verified.generated)?,
        make("reference-top1024-plus-tail", &verified.compact)?,
    ])
}

fn compare(base: &[Run; 2], arm: &[Run; 2]) -> Result<Value> {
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
    let original = paired(0)?;
    let compact = paired(1)?;
    let delta = compact.kl_delta - original.kl_delta;
    let bound = compact.kl_upper95 - original.kl_upper95;
    let agree = super::comparison_1214::agrees(
        delta,
        bound,
        original.decision.is_some() && original.decision == compact.decision,
    );
    Ok(json!({"original":original,"compact":compact,"delta_difference":delta,
        "bound_difference":bound,"estimators_agree":agree}))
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
            runs.push(standard(&panel, path, &verified)?);
        }
    }
    Ok(
        json!({"schema":"cuteafd.fidelity.nemochonk-diagnostics/1","decision":"unqualified",
        "job":job,"receipt_sha256":hashes,"server_commit":SERVER,"client_sha256":CLIENT,
        "model":NEMO.model,"snapshot":NEMO.snapshot,"manifest_sha256":NEMO.manifest,
        "validation_sha256":NEMO.validation,"dataset":runs[0][0].dataset,
        "max_estimator_difference":dataset::MAX_ESTIMATOR_DIFFERENCE,
        "decode":compare(&runs[0],&runs[2])?,"prefill":compare(&runs[1],&runs[3])?}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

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
