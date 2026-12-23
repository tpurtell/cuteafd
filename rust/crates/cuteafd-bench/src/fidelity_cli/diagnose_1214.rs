//! Resolve trusted receipts from the producer's durable jobs. Never take
//! metadata, receipt digests or transcripts from CLI overrides or the dump tree.
use crate::fidelity_dataset::full::{
    self,
    comparison_1214::{self, BothPaths, Diagnostics},
    Receipt,
};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Debug, clap::Args)]
pub struct Inputs {
    /// Recorder directory containing ARM-JOB receipts and dump/ARM-JOB paths.
    #[arg(long)]
    captures: PathBuf,
    /// Original archive with reference-validation.json and full/rows.json.
    #[arg(long)]
    source: PathBuf,
    #[arg(long)]
    dataset_cache: Option<PathBuf>,
    #[arg(long)]
    exact_job: u64,
    #[arg(long)]
    repeat_job: u64,
    #[arg(long)]
    int8_job: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    job_id: u64,
    command: Vec<String>,
    arm: String,
    precision: String,
    path_shape: String,
    settings: Value,
    manifest_sha256: String,
}

impl Evidence {
    fn receipt(&self) -> Receipt<'_> {
        Receipt {
            manifest_sha256: &self.manifest_sha256,
            job_id: self.job_id,
            command: &self.command,
            arm: &self.arm,
            precision: &self.precision,
            path_shape: &self.path_shape,
            settings: &self.settings,
        }
    }
}

fn registry(args: &[&str]) -> Result<Value> {
    let output = std::process::Command::new("peerswarm")
        .args(["--json", "job"])
        .args(args)
        .output()
        .context("PeerSwarm job registry required")?;
    ensure!(output.status.success(), "cannot authenticate completed PeerSwarm job");
    Ok(serde_json::from_slice(&output.stdout)?)
}

pub(super) fn job_log(job: u64) -> Result<String> {
    let id = job.to_string();
    let status = registry(&["wait", &id, "--timeout", "1"])?;
    let record = &status["job"];
    ensure!(
        status["timed_out"] == false
            && record["id"] == job
            && record["status"] == "succeeded"
            && record["exit_code"] == 0
            && record["host"] == "local",
        "job {job} did not complete locally"
    );
    let unit = record["unit_name"].as_str().context("missing job unit")?;
    let response = registry(&["logs", &id, "--lines", "10000"])?;
    let text = response["logs"].as_str().context("missing durable log")?;
    let tag = format!("[peerswarm-job #{job} {unit}]");
    ensure!(
        response["target"] == id
            && text.starts_with(&format!("{tag} started "))
            && text
                .lines()
                .last()
                .is_some_and(|s| s.starts_with(&format!("{tag} finished ")) && s.ends_with(" exit=0")),
        "wrong or incomplete job log for {job}"
    );
    Ok(text.to_owned())
}

fn sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn verified_receipts(root: &Path, arm: &str, job: u64, log: &str) -> Result<Vec<(PathBuf, Evidence)>> {
    let events: Vec<_> = log
        .lines()
        .filter(|s| {
            s.starts_with("capture start ") || s.starts_with("fidelity capture ") || s.starts_with("diagnostic only ")
        })
        .collect();
    ensure!(events.len() == 6, "missing or ambiguous job {job} capture events");
    let name = format!("{arm}-{job}");
    let mut result = Vec::new();
    for (path, events) in ["decode", "prefill"].into_iter().zip(events.chunks_exact(3)) {
        let mut start: Value =
            serde_json::from_str(events[0].strip_prefix("capture start ").context("missing pre-run provenance")?)?;
        ensure!(start.is_object() && start.get("manifest_sha256").is_none(), "unexpected start event");
        let manifest = events[1]
            .strip_prefix(&format!("fidelity capture job={job} capture.json sha256="))
            .filter(|s| sha256(s))
            .context("invalid producer digest")?;
        start["manifest_sha256"] = manifest.into();
        let fields: Vec<_> = events[2].split_whitespace().collect();
        let ["diagnostic", "only", shape, "compact_exit", "0" | "3", "report_sha256", report, "receipt_sha256", expected] =
            fields.as_slice()
        else {
            anyhow::bail!("malformed completion event")
        };
        ensure!(*shape == path && sha256(report) && sha256(expected), "wrong path or receipt digest");
        let receipt = root.join(&name).join(format!("{path}.receipt.json"));
        let bytes = std::fs::read(&receipt)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == *expected,
            "{arm}/{path} receipt digest differs from job {job}"
        );
        ensure!(serde_json::from_slice::<Value>(&bytes)? == start, "receipt differs from independent job events");
        let evidence: Evidence = serde_json::from_slice(&bytes)?;
        let precision = if arm == "int8" { "int8" } else { "exact" };
        ensure!(
            evidence.job_id == job
                && evidence.arm == arm
                && evidence.precision == precision
                && evidence.path_shape == format!("{path}-shaped"),
            "receipt has wrong job, arm, precision or shape"
        );
        let dump = root.join("dump").join(&name).join(path);
        ensure!(
            evidence.command.windows(2).any(|p| p[0] == "--dump-dir" && Path::new(&p[1]) == dump),
            "recorded dump location differs"
        );
        result.push((dump, evidence));
    }
    Ok(result)
}

pub(super) fn run(inputs: Inputs) -> Result<Diagnostics> {
    let root = inputs.captures.canonicalize()?;
    let jobs = [inputs.exact_job, inputs.repeat_job, inputs.int8_job];
    ensure!(
        !jobs.contains(&0) && std::collections::BTreeSet::from(jobs).len() == 3,
        "three independent capture jobs required"
    );
    let mut receipts = Vec::new();
    for (arm, job) in ["exact", "repeat", "int8"].into_iter().zip(jobs) {
        receipts.extend(verified_receipts(&root, arm, job, &job_log(job)?)?);
    }
    let cache = super::dataset_cache_path(inputs.dataset_cache);
    let measurements = receipts
        .iter()
        .map(|(dump, e)| full::read(&cache, &inputs.source, dump, &e.receipt()))
        .collect::<Result<Vec<_>>>()?;
    let pair = |i: usize| BothPaths { decode: &measurements[i], prefill: &measurements[i + 1] };
    comparison_1214::measure(pair(0), pair(2), pair(4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn receipt_protocol_binds_both_paths_to_independent_job_events() {
        // Protocol metadata only. This fixture contains no reference, dump or score.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let dir = root.join("exact-7");
        std::fs::create_dir(&dir).unwrap();
        let mut log = String::new();
        for path in ["decode", "prefill"] {
            let dump = root.join("dump/exact-7").join(path);
            let mut event = json!({"job_id":7,"arm":"exact","precision":"exact","settings":[],
                "command":["--dump-dir",dump,"--capture-manifest"],"path_shape":format!("{path}-shaped")});
            log.push_str(&format!("capture start {event}\n"));
            let digest = format!("{:x}", Sha256::digest(path));
            log.push_str(&format!("fidelity capture job=7 capture.json sha256={digest}\n"));
            event["manifest_sha256"] = digest.clone().into();
            let bytes = serde_json::to_vec(&event).unwrap();
            let receipt = format!("{:x}", Sha256::digest(&bytes));
            std::fs::write(dir.join(format!("{path}.receipt.json")), bytes).unwrap();
            log.push_str(&format!(
                "diagnostic only {path} compact_exit 3 report_sha256 {digest} receipt_sha256 {receipt}\n"
            ));
        }
        let checked = verified_receipts(root, "exact", 7, &log).unwrap();
        assert_eq!(checked[0].1.receipt().path_shape, "decode-shaped");
        assert_eq!(checked[1].1.receipt().path_shape, "prefill-shaped");
        for bad in [
            String::new(),
            format!("{log}{log}"),
            log.replacen("job=7", "job=8", 1),
            log.replacen("only decode", "only prefill", 1),
            log.replacen("compact_exit 3", "compact_exit 1", 1),
            log.replacen("exact", "int8", 1),
            log.replacen("sha256=", &format!("sha256={}", "a".repeat(64)), 1),
        ] {
            assert!(verified_receipts(root, "exact", 7, &bad).is_err());
        }
        let decode = dir.join("decode.receipt.json");
        std::fs::copy(dir.join("prefill.receipt.json"), &decode).unwrap();
        assert!(verified_receipts(root, "exact", 7, &log).is_err());
        std::fs::remove_file(decode).unwrap();
        assert!(verified_receipts(root, "exact", 7, &log).is_err());
    }
}
