//! Read-only, full-distribution evidence for pinned exact/INT8 experiments.
//! No score deserialization, estimator relabeling, or qualification decision.
use super::{
    cached_manifest, checked, dataset_identity, digest, panel_documents, tensor, REPOSITORY, V41_1214_CONFIG,
    V41_1214_MANIFEST_SHA256, V41_1214_REVISION,
};
use crate::fidelity_rows::{normalize, RowsManifest, RowsWindow};
use crate::reference::{Expect, Fidelity, Position, Window};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub mod comparison_1214;
pub(crate) mod nemochonk;

const VALIDATION: &str = "8ed923d77c6e9c9aa96ee61b19c9aafcde927d147609b78a2083fdb108e00a51";
const MODEL: &str = "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
const SNAPSHOT: &str = "deadcf390b3057d7d4b359ba26dc42fb9a071635";
const VOCAB: usize = 129280;

struct Experiment {
    revision: &'static str,
    config: &'static str,
    manifest: &'static str,
    validation: &'static str,
    model: &'static str,
    snapshot: &'static str,
    family: &'static str,
    candidate: &'static str,
    precision_setting: &'static str,
    vocab: usize,
    windows: usize,
    generated: usize,
}

const FLASH: Experiment = Experiment {
    revision: V41_1214_REVISION,
    config: V41_1214_CONFIG,
    manifest: V41_1214_MANIFEST_SHA256,
    validation: VALIDATION,
    model: MODEL,
    snapshot: SNAPSHOT,
    family: "deepseek_v41",
    candidate: "int8",
    precision_setting: "CUTEAFD_EXL3_PREFILL",
    vocab: VOCAB,
    windows: 64,
    generated: 22110,
};

/// Supply independently retained job evidence, never values copied from the input being checked.
pub struct Receipt<'a> {
    pub manifest_sha256: &'a str,
    pub job_id: u64,
    pub command: &'a [String],
    pub arm: &'a str,
    pub precision: &'a str,
    pub path_shape: &'a str,
    pub settings: &'a Value,
}

/// A complete, single-path measurement. Construction requires the original files.
pub struct VerifiedFull {
    capture: Capture,
    generated: Fidelity,
    compact: Fidelity,
    expect: Expect,
}

impl VerifiedFull {
    pub fn generated(&self) -> &Fidelity {
        &self.generated
    }
    pub fn server(&self) -> &Value {
        &self.capture.server
    }
    pub fn path_shape(&self) -> &str {
        &self.capture.path_shape
    }
    pub fn job_id(&self) -> u64 {
        self.capture.job_id
    }
    pub fn arm(&self) -> &str {
        &self.capture.arm
    }
    pub fn dataset(&self) -> &Value {
        &self.capture.dataset
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    schema: String,
    job_id: u64,
    command: Vec<String>,
    arm: String,
    checkpoint: String,
    snapshot_revision: String,
    engine: String,
    server: Value,
    dataset: Value,
    tier: String,
    reference_selection: Value,
    set_sha256: String,
    reference_sha256: String,
    path_shape: String,
    verify_rows: Value,
    format: String,
    vocab: usize,
    windows: Vec<Value>,
}

struct Panel {
    experiment: &'static Experiment,
    expect: Expect,
    identity: Value,
    windows: Vec<Window>,
    rows: RowsManifest,
}

impl Panel {
    fn load(cache: &Path, source: &Path, e: &'static Experiment) -> Result<Self> {
        let (base, _, manifest) =
            cached_manifest(cache, REPOSITORY, e.revision, e.config)?.context("missing pinned publication")?;
        let (_, qualification) = panel_documents(&base, &manifest)?;
        let identity = dataset_identity(&qualification, &manifest, REPOSITORY, e.revision, e.config)?;
        // Use the publication's checked top-1024 tensors, including its tie order
        // and rounded tail mass. Reconstructing them from FP16 would test a different estimator.
        let windows = super::load(&base, &manifest)?.windows;

        // The archived validation binds both seals and the rows.json index. The
        // immutable publication independently authenticates each original FP16 file.
        let validation: Value = serde_json::from_slice(&checked(source, "reference-validation.json", e.validation)?)?;
        let seal: Value = serde_json::from_slice(&checked(
            source,
            "full.sha256.json",
            validation["full_seal_sha256"].as_str().context("full seal")?,
        )?)?;
        checked(
            source,
            "golden-seal.json",
            validation["golden_seal_sha256"].as_str().context("golden seal")?,
        )?;
        let index = seal["files"]
            .as_array()
            .context("seal inventory")?
            .iter()
            .find(|f| f["path"] == "rows.json")
            .context("missing full index")?;
        let rows: RowsManifest = serde_json::from_slice(&checked(
            source,
            "full/rows.json",
            index["sha256"].as_str().context("full index hash")?,
        )?)?;
        ensure!(
            validation["passed"] == true
                && validation["set_sha256"] == manifest["set_sha256"]
                && rows.set_sha256 == manifest["set_sha256"]
                && identity["root_checkpoint"]["id"] == rows.checkpoint
                && identity["text_checkpoint"] == rows.checkpoint
                && rows.schema == "cuteafd.fidelity.rows/1"
                && rows.kind == "log_softmax"
                && rows.dtype == "<f2"
                && rows.vocab == e.vocab,
            "full archive identity differs"
        );
        let files = manifest["files"].as_array().context("publication files")?;
        ensure!(
            windows.len() == e.windows && rows.windows.len() == windows.len() && files.len() == windows.len(),
            "full archive coverage differs"
        );
        for ((w, r), f) in windows.iter().zip(&rows.windows).zip(files) {
            ensure!(
                r.id == w.id
                    && f["window"] == r.id
                    && f["source_full_sha256"] == r.sha256
                    && r.path == PathBuf::from(format!("{}.bin", w.id))
                    && r.shape == [512, e.vocab]
                    && r.positions.len() == 512
                    && r.positions.iter().copied().eq(w.score_from..w.tokens.len()),
                "invalid full reference window {}",
                w.id
            );
        }
        Ok(Self {
            experiment: e,
            identity,
            windows,
            rows,
            expect: serde_json::from_value(manifest["expect"].clone())?,
        })
    }
}

impl Capture {
    fn verify(&self, expected: &Receipt<'_>, panel: &Panel) -> Result<()> {
        let e = panel.experiment;
        ensure!(
            self.schema == "cuteafd.fidelity.capture/1"
                && self.tier == "full"
                && self.format == "safetensors/log_probs/f32le/1"
                && self.vocab == e.vocab
                && self.job_id > 0
                && self.job_id == expected.job_id
                && self.command == expected.command
                && self.command.iter().any(|arg| arg == "--capture-manifest")
                && !self.arm.is_empty()
                && self.arm == expected.arm
                && self.path_shape == expected.path_shape
                && matches!(self.path_shape.as_str(), "decode-shaped" | "prefill-shaped")
                && self.verify_rows.is_null(),
            "wrong capture format, job or path"
        );
        let snapshot = self.server["snapshot"].as_str().context("missing snapshot")?;
        ensure!(
            self.checkpoint == e.model
                && self.snapshot_revision == e.snapshot
                && self.server["model"] == e.model
                && self.engine == e.family
                && self.server["family"] == self.engine
                && snapshot.ends_with(&format!(
                    "/models--{}/snapshots/{}",
                    e.model.replace('/', "--"),
                    e.snapshot
                )),
            "unexpected candidate checkpoint"
        );
        let selection = &self.reference_selection;
        ensure!(
            self.reference_sha256 == e.manifest
                && self.set_sha256 == panel.rows.set_sha256
                && self.dataset == panel.identity
                && selection["reference_root"] == panel.rows.checkpoint
                && selection["text_checkpoint"] == panel.rows.checkpoint
                && selection["config"] == e.config
                && selection["revision"] == e.revision
                && matches!(selection["reference_match"].as_str(), Some("base_model" | "explicit"))
                && selection["resolved_chain"] == json!([[e.model, panel.rows.checkpoint]]),
            "capture does not bind the pinned teacher"
        );
        let settings = self.server["settings"]
            .as_array()
            .context("missing resolved settings")?;
        let mut names = std::collections::BTreeSet::new();
        ensure!(
            self.server["settings"] == *expected.settings
                && settings
                    .iter()
                    .all(|s| s["name"].as_str().is_some_and(|n| !n.is_empty() && names.insert(n))
                        && s.get("value").is_some()
                        && matches!(s["source"].as_str(), Some("cli" | "env" | "default" | "resolved")))
                && (expected.precision == "exact" || expected.precision == e.candidate)
                && settings
                    .iter()
                    .any(|s| s["name"] == e.precision_setting && s["value"] == expected.precision),
            "wrong or unresolved capture settings"
        );
        verify_windows(&self.windows, &panel.windows)
    }
}

// Reject reordered histories and mislabeled rows before opening any large tensor files.
fn verify_windows(saved: &[Value], windows: &[Window]) -> Result<()> {
    ensure!(saved.len() == windows.len(), "missing capture windows");
    for (item, w) in saved.iter().zip(windows) {
        let history: Vec<_> = w.tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
        ensure!(
            item["id"] == w.id
                && item["score_from"] == w.score_from
                && item["token_count"] == w.tokens.len()
                && item["teacher_u32le_sha256"] == digest(&history),
            "capture history differs for {}",
            w.id
        );
        let rows = item["rows"].as_array().context("missing inventory")?;
        ensure!(
            rows.len() == w.tokens.len() - w.score_from,
            "wrong row coverage in {}",
            w.id
        );
        for (j, row) in rows.iter().enumerate() {
            let pos = w.score_from + j;
            ensure!(
                row["position"] == pos
                    && row["next"] == w.tokens[pos]
                    && row["role"] == w.roles[pos]
                    && row["file"] == format!("row-{j:08}.safetensors"),
                "wrong inventory for {} at {pos}",
                w.id
            );
        }
    }
    Ok(())
}

fn artifact(dir: &Path, name: &str, hash: &str, cap: u64) -> Result<Vec<u8>> {
    let meta = dir.join(name).symlink_metadata()?;
    ensure!(
        !dir.is_symlink() && meta.is_file() && meta.len() <= cap,
        "invalid capture file {name}"
    );
    checked(dir, name, hash)
}

fn reference_bytes(source: &Path, r: &RowsWindow) -> Result<Vec<u8>> {
    let bytes = artifact(
        &source.join("full"),
        r.path.to_str().context("archive filename")?,
        &r.sha256,
        (512 * r.shape[1] * 2) as u64,
    )?;
    ensure!(bytes.len() == r.positions.len() * r.shape[1] * 2, "truncated reference");
    Ok(bytes)
}

/// Read the two complete distributions, including context for integrity only.
/// Both estimators use the same checked bytes. No network access or saved scores.
pub fn read(cache: &Path, source: &Path, dump: &Path, receipt: &Receipt<'_>) -> Result<VerifiedFull> {
    read_panel(&Panel::load(cache, source, &FLASH)?, source, dump, receipt)
}

fn read_panel(panel: &Panel, source: &Path, dump: &Path, receipt: &Receipt<'_>) -> Result<VerifiedFull> {
    let vocab = panel.rows.vocab;
    ensure!(!dump.is_symlink(), "symlinked capture directory");
    let capture: Capture = serde_json::from_slice(&artifact(dump, "capture.json", receipt.manifest_sha256, 32 << 20)?)?;
    capture.verify(receipt, panel)?;
    let mut records = Vec::new();
    let mut compact = Vec::new();
    for (i, ((w, r), saved)) in panel
        .windows
        .iter()
        .zip(&panel.rows.windows)
        .zip(&capture.windows)
        .enumerate()
    {
        let dir = dump.join(format!("window-{i:03}"));
        let index = artifact(
            &dir,
            "manifest.jsonl",
            saved["index_sha256"].as_str().context("index hash")?,
            1 << 20,
        )?;
        let lines: Vec<_> = std::str::from_utf8(&index)?.lines().collect();
        ensure!(
            saved["index_bytes"] == index.len() && lines.len() == r.positions.len(),
            "wrong row count"
        );
        let bytes = reference_bytes(source, r)?;
        for (j, (&pos, line)) in r.positions.iter().zip(lines).enumerate() {
            let row = &saved["rows"][j];
            let name = format!("row-{j:08}.safetensors");
            let entry: Value = serde_json::from_str(line)?;
            ensure!(
                entry
                    == json!({"position":pos,"file":name,
                "tensor":"log_probs","dtype":"F32","vocab_size":vocab,"byte_order":"little",
                "sha256":row["sha256"],"bytes":row["bytes"]}),
                "index differs for {} at {pos}",
                w.id
            );
            let file = artifact(
                &dir,
                &name,
                row["sha256"].as_str().context("tensor hash")?,
                (vocab * 4 + 4096) as u64,
            )?;
            ensure!(row["bytes"] == file.len(), "wrong candidate row length");
            let raw = tensor(&file, "log_probs", "F32", &[vocab])?;
            ensure!(
                file.len() == 8 + u64::from_le_bytes(file[..8].try_into()?) as usize + raw.len(),
                "unexpected tensor data"
            );
            let reference = &bytes[j * vocab * 2..(j + 1) * vocab * 2];
            if let Some((position, estimate)) = score_row(vocab, w, pos, reference, raw)? {
                records.push(position);
                compact.push(estimate);
            }
        }
    }
    ensure!(
        records.len() == panel.experiment.generated,
        "generated coverage differs"
    );
    Ok(VerifiedFull {
        capture,
        generated: Fidelity::from_records(records),
        compact: Fidelity::from_records(compact),
        expect: panel.expect.clone(),
    })
}

fn score_row(
    vocab: usize,
    w: &Window,
    pos: usize,
    reference: &[u8],
    engine: &[u8],
) -> Result<Option<(Position, Position)>> {
    ensure!(
        reference.len() == 2 * vocab && engine.len() == 4 * vocab,
        "invalid row size"
    );
    let lut = crate::fidelity_rows::half_table();
    let mut p: Vec<_> = reference
        .chunks_exact(2)
        .map(|b| lut[u16::from_le_bytes([b[0], b[1]]) as usize])
        .collect();
    let mut q: Vec<_> = engine
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect();
    ensure!(p.iter().chain(&q).all(|x| x.is_finite()), "invalid full row");
    if w.roles[pos] != "gen" {
        return Ok(None);
    }
    normalize(&mut p)?;
    normalize(&mut q)?;
    let mut kl = 0.;
    // Ascending token traversal preserves the lowest ID for equal probabilities.
    let mut top = [0usize, 1, 2];
    top.sort_by(|&l, &r| p[r].total_cmp(&p[l]));
    let mut best = 0;
    for (i, (&a, &b)) in p.iter().zip(&q).enumerate() {
        kl += a.exp() * (a - b);
        if b > q[best] {
            best = i;
        }
        if i > 2 && a > p[top[2]] {
            top[2] = i;
            if a > p[top[1]] {
                top.swap(1, 2);
            }
            if a > p[top[0]] {
                top.swap(0, 1);
            }
        }
    }
    ensure!(kl.is_finite() && kl >= -1e-10, "invalid full KL");
    let next = w.tokens[pos] as usize;
    let full = Position {
        window: w.id.clone(),
        block: w.block.clone(),
        bucket: w.bucket.clone(),
        role: w.roles[pos].clone(),
        position: pos,
        agree: best == top[0],
        confident: p[top[0]].exp() >= 0.5,
        top3_contained: top.contains(&best),
        agree_text: best == next,
        finite: true,
        kl: kl.max(0.),
        nll: -q[next],
        ref_nll: -p[next],
        argmax: best as u32,
        reference_argmax: top[0] as u32,
    };
    let reference = &w.positions[pos - w.score_from];
    ensure!(reference.pos == pos, "compact row order differs");
    let compact = Position {
        kl: crate::fidelity_rows::compact_kl(reference, &q)?,
        reference_argmax: reference.top[0].id,
        agree: reference.top[0].id == full.argmax,
        confident: reference.top[0].lp.exp() >= 0.5,
        top3_contained: reference.top.iter().take(3).any(|t| t.id == full.argmax),
        ref_nll: -reference.next_lp,
        ..full.clone()
    };
    Ok(Some((full, compact)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serialized_scores_and_legacy_dumps_cannot_be_captures() {
        let report = crate::sample::full_report();
        let run = &report.panel("fidelity").unwrap().latest().unwrap()["decode"];
        assert!(serde_json::from_value::<Capture>(run.clone()).is_err());
        let dir = tempfile::tempdir().unwrap();
        let bytes = serde_json::to_vec(run).unwrap();
        let hash = digest(&bytes);
        assert!(artifact(dir.path(), "capture.json", &hash, 32 << 20).is_err());
        let path = dir.path().join("capture.json");
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(artifact(dir.path(), "capture.json", &hash, 32 << 20).unwrap(), bytes);
        std::fs::write(&path, &bytes[1..]).unwrap();
        assert!(artifact(dir.path(), "capture.json", &hash, 32 << 20).is_err());
    }
}

#[cfg(test)]
mod full_dev_tests;
