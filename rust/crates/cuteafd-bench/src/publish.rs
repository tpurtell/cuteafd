//! `cuteafd bench publish`: the root README's results table (the published
//! matrix, each cell resolved to one accepted report) and the
//! `benchmarks/README.md` index, both rebuilt from the `report.json` files
//! under `benchmarks/<family>/<date>-<profile>-<hardware>/`.
use crate::report::{CheckStatus, Report};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const RESULTS_BEGIN: &str = "<!-- results:begin -->";
pub const RESULTS_END: &str = "<!-- results:end -->";
pub const INDEX_BEGIN: &str = "<!-- reports:begin -->";
pub const INDEX_END: &str = "<!-- reports:end -->";

/// The published matrix, relative to the repository root (`--matrix` overrides).
pub const MATRIX_FILE: &str = "benchmarks/current-matrix.json";
pub const MATRIX_SCHEMA: &str = "cuteafd.bench.matrix/1";

/// A report placed for publication.
#[derive(Debug, Clone)]
pub struct Placed {
    /// `benchmarks/<family>/<dir>` relative to the repository root.
    pub dir: PathBuf,
    pub report: Report,
}

pub fn family_title(family: &str) -> &str {
    match family {
        "deepseek_v41" => "DeepSeek V4.1",
        "deepseek_v4" => "DeepSeek V4",
        "glm5" => "GLM 5.3",
        "glm54" => "GLM-5.4",
        "mistral_large4" => "Mistral Large 4",
        "glm5_flash" => "GLM 5.3 Flash",
        "mimo_v2" => "MiMo V2",
        "muse_spark" => "Muse Spark",
        "muse_glimmer" => "Muse-Glimmer",
        "nemochonk" => "NemoChonk",
        "qwen4" => "Qwen 3.8",
        "qwen4_moe" => "Qwen4 MoE",
        "qwen3_5" => "Qwen 3.5 / 3.8 dense",
        "kimi_k3" => "Kimi K3",
        "step5" => "Step-5",
        "hy4_flash" => "Hy4-flash",
        "hy4" => "Hy4",
        "inkling2" => "Inkling 2 Small",
        "inkling2_mini" => "Inkling 2 Mini",
        "minimax_m3" => "MiniMax M3.1 Flash",
        "ernie55_flash" => "ERNIE 5.5 Flash",
        "lfm3" => "LFM3",
        "ergo" => "Ergo",
        "ling33" => "Ling-3.3-flash",
        other => other,
    }
}

/// Every `benchmarks/*/*/report.json` under `root`.
pub fn scan(root: &Path) -> Result<Vec<Placed>> {
    let mut placed = Vec::new();
    let base = root.join("benchmarks");
    let Ok(families) = std::fs::read_dir(&base) else { return Ok(placed) };
    for family in families.flatten().filter(|e| e.path().is_dir()) {
        for dir in std::fs::read_dir(family.path())?.flatten().filter(|e| e.path().is_dir()) {
            let path = dir.path().join("report.json");
            if !path.is_file() {
                continue;
            }
            let text = std::fs::read_to_string(&path)?;
            let mut report: Report = serde_json::from_str(&text).with_context(|| format!("{}", path.display()))?;
            // Publish under the rule in force now, not the one the report was
            // written under: a stored status is data, and the checkpoint's own
            // numerics decide whether absolute fidelity was a gate.
            crate::quality::reconcile(&mut report);
            let relative = dir.path().strip_prefix(root).unwrap_or(&dir.path()).to_path_buf();
            placed.push(Placed { dir: relative, report });
        }
    }
    placed.sort_by(|a, b| b.report.created.cmp(&a.report.created).then(a.dir.cmp(&b.dir)));
    Ok(placed)
}

/// The reference columns of the published table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Column {
    /// One RTX PRO 6000 with the fewest Sparks the checkpoint fits.
    OneRtx,
    /// Two RTX PRO 6000 with four or six Sparks (or none, when the GPUs hold it).
    TwoRtx,
}

impl Column {
    pub const ALL: [Column; 2] = [Column::OneRtx, Column::TwoRtx];

    /// The matrix key.
    fn key(self) -> &'static str {
        match self { Column::OneRtx => "1rtx", Column::TwoRtx => "2rtx" }
    }

    /// The README heading.
    fn title(self) -> &'static str {
        match self { Column::OneRtx => "1× RTX", Column::TwoRtx => "2× RTX" }
    }

    /// The reference layout a labelled smoke directory carries for this column.
    fn reference(self) -> Option<u8> {
        match self { Column::OneRtx => Some(1), Column::TwoRtx => Some(2) }
    }

    /// The index of this column in `MatrixRow::cells`.
    fn cell_index(self) -> usize {
        match self { Column::OneRtx => 0, Column::TwoRtx => 1 }
    }
}

/// What the matrix says about one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The column's own reference hardware.
    Current,
    /// Measured, withheld from the table; the cell renders its reason.
    Held,
    /// Not measured yet; the cell renders its reason.
    Pending,
    /// No such layout for this checkpoint; the cell renders its reason.
    Na,
}

/// One cell of the matrix.
#[derive(Debug, Clone)]
pub struct Cell {
    pub status: Status,
    /// Rendered by `held`, `pending` and `na` cells; empty otherwise.
    pub reason: String,
    /// Exact accepted report directory, relative to the repository root.
    pub report: Option<PathBuf>,
}

impl Cell {
    pub fn current() -> Self {
        Cell { status: Status::Current, reason: String::new(), report: None }
    }

    pub fn held(reason: impl Into<String>) -> Self {
        Cell { status: Status::Held, reason: reason.into(), report: None }
    }

    pub fn pending(reason: impl Into<String>) -> Self {
        Cell { status: Status::Pending, reason: reason.into(), report: None }
    }

    pub fn na(reason: impl Into<String>) -> Self {
        Cell { status: Status::Na, reason: reason.into(), report: None }
    }
}

/// A family × checkpoint row with one cell per reference column.
#[derive(Debug, Clone)]
pub struct MatrixRow {
    pub family: String,
    pub checkpoint: String,
    pub cells: [Cell; 2],
}

impl MatrixRow {
    pub fn new(family: &str, checkpoint: &str, cells: [Cell; 2]) -> Self {
        MatrixRow { family: family.into(), checkpoint: checkpoint.into(), cells }
    }
}

/// `benchmarks/current-matrix.json`: which checkpoint the README publishes in
/// each reference column, and why a cell publishes nothing.
///
/// The table is this matrix resolved against the accepted reports on disk, not
/// "whatever is newest under `benchmarks/`": a newer report on an archived
/// layout, a card from an earlier release, or a simulation where no real card
/// exists cannot take a cell the matrix gives to another card. Rows without
/// measured cells use the matrix checkpoint until a report can name them.
#[derive(Debug, Clone, Default)]
pub struct Matrix {
    pub rows: Vec<MatrixRow>,
    pub mc_views: Vec<McViews>,
    supplemental: Vec<Supplemental>,
    pub retired: Vec<Retired>,
}

/// Which reference column an `mc_views` row uses as its `k6-compact` base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum McViewColumn {
    #[serde(rename = "1rtx")]
    OneRtx,
    #[default]
    #[serde(rename = "2rtx")]
    TwoRtx,
}

impl McViewColumn {
    fn column(self) -> Column {
        match self {
            McViewColumn::OneRtx => Column::OneRtx,
            McViewColumn::TwoRtx => Column::TwoRtx,
        }
    }

    fn cell_index(self) -> usize {
        match self {
            McViewColumn::OneRtx => 0,
            McViewColumn::TwoRtx => 1,
        }
    }

    fn gpus(self) -> usize {
        match self {
            McViewColumn::OneRtx => 1,
            McViewColumn::TwoRtx => 2,
        }
    }

    fn label(self) -> &'static str {
        match self {
            McViewColumn::OneRtx => "1× RTX",
            McViewColumn::TwoRtx => "2× RTX",
        }
    }
}

/// A checkpoint's four views on one reference column (`2rtx` by default). Null means not measured yet.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McViews {
    family: String,
    checkpoint: String,
    #[serde(default)]
    column: McViewColumn,
    views: McViewReports,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct McViewReports {
    #[serde(deserialize_with = "Deserialize::deserialize")]
    original: Option<PathBuf>,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    k8_compact: Option<PathBuf>,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    k6_compact: Option<PathBuf>,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    fp8_compact: Option<PathBuf>,
}

impl McViewReports {
    fn ordered(&self) -> [(&'static str, Option<&Path>); 4] {
        [("k6-compact", self.k6_compact.as_deref()), ("original", self.original.as_deref()),
            ("k8-compact", self.k8_compact.as_deref()), ("fp8-compact", self.fp8_compact.as_deref())]
    }
}

fn validate_mc_views(rows: &[MatrixRow], entries: &[McViews]) -> Result<()> {
    let mut checkpoints = BTreeSet::new();
    for entry in entries {
        let (family, checkpoint) = (&entry.family, &entry.checkpoint);
        if !checkpoints.insert((family, checkpoint)) {
            bail!("{family}/{checkpoint}: listed twice in mc_views");
        }
        let parent = Path::new("benchmarks").join(family);
        let mut reports = BTreeSet::new();
        for (view, report) in entry.views.ordered() {
            let Some(report) = report else { continue };
            if !report_directory(report) || report.parent() != Some(parent.as_path()) {
                bail!("{checkpoint} {view}: report must be benchmarks/{family}/<directory>");
            }
            if !reports.insert(report) {
                bail!("{checkpoint} {view}: each MC view needs a distinct report");
            }
        }
        let base = rows.iter().find(|row| &row.family == family && &row.checkpoint == checkpoint)
            .map(|row| &row.cells[entry.column.cell_index()]);
        if !base.is_some_and(|cell| match cell.status {
            Status::Current => cell.report.is_some() && cell.report == entry.views.k6_compact,
            Status::Pending => entry.views.k6_compact.is_none(),
            _ => false,
        }) {
            bail!("{family}/{checkpoint}: k6-compact must match the {} cell's current report or pending status",
                entry.column.column().key());
        }
    }
    Ok(())
}

fn report_directory(path: &Path) -> bool {
    path.starts_with("benchmarks") && path.components().count() == 3
        && path.components().all(|p| matches!(p, std::path::Component::Normal(_)))
}

/// A historical card, pinned independently of the current reference columns.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Retired {
    pub name: String,
    pub config: PathBuf,
    pub report: PathBuf,
    pub release: String,
    pub release_note: String,
}

pub fn validate_retired(entries: &[Retired]) -> Result<()> {
    let mut names = BTreeSet::new();
    for entry in entries {
        if entry.name.trim().is_empty() || !names.insert(&entry.name) {
            bail!("retired cards need nonempty, unique names");
        }
        let normal = |path: &Path| path.components().all(|p| matches!(p, std::path::Component::Normal(_)));
        if !report_directory(&entry.report) {
            bail!("retired report must be benchmarks/<family>/<directory>");
        }
        if !normal(&entry.config) || entry.config.components().count() != 3
            || !entry.config.starts_with("examples/configs") || entry.config.extension().is_none_or(|e| e != "config") {
            bail!("retired config must be examples/configs/<name>.config");
        }
        if entry.release.trim().is_empty() || entry.release.chars().any(char::is_control)
            || entry.release_note.trim().is_empty() {
            bail!("retired cards need a build version label and an explicit provenance note");
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMatrix {
    schema: String,
    cells: Vec<RawRow>,
    #[serde(default)]
    mc_views: Vec<McViews>,
    #[serde(default)]
    supplemental: Vec<RawSupplemental>,
    #[serde(default)]
    retired: Vec<Retired>,
}

#[derive(Debug, Clone)]
struct Supplemental {
    family: String,
    checkpoint: String,
    column: Column,
    spark_ranks: usize,
    compare_to: Option<String>,
    cell: Cell,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSupplemental {
    family: String,
    checkpoint: String,
    spark_ranks: usize,
    #[serde(default)]
    compare_to: Option<String>,
    #[serde(rename = "1rtx", default)]
    one_rtx: Option<RawCell>,
    #[serde(rename = "2rtx", default)]
    two_rtx: Option<RawCell>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRow {
    family: String,
    checkpoint: String,
    #[serde(rename = "1rtx")]
    one_rtx: RawCell,
    #[serde(rename = "2rtx")]
    two_rtx: RawCell,
}

#[derive(Debug)]
struct RawCell {
    status: String,
    reason: Option<String>,
    report: Option<PathBuf>,
}

/// A cell is its status (`"current"`), or a status with the reason it renders.
impl<'de> Deserialize<'de> for RawCell {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Spec {
            status: String,
            #[serde(default)]
            reason: Option<String>,
            #[serde(default)]
            report: Option<PathBuf>,
        }
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(status) => Ok(RawCell { status, reason: None, report: None }),
            other => {
                let spec: Spec = serde_json::from_value(other).map_err(serde::de::Error::custom)?;
                Ok(RawCell { status: spec.status, reason: spec.reason, report: spec.report })
            }
        }
    }
}

impl Matrix {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("{} (the published matrix: \
            which checkpoint is current in each reference column)", path.display()))?;
        Self::parse(&text).with_context(|| format!("{}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let raw: RawMatrix = serde_json::from_str(text)?;
        if raw.schema != MATRIX_SCHEMA {
            bail!("matrix schema is {:?}, expected {:?}", raw.schema, MATRIX_SCHEMA);
        }
        let mut rows: Vec<MatrixRow> = Vec::new();
        for row in raw.cells {
            if row.family.trim().is_empty() || row.checkpoint.trim().is_empty() {
                bail!("every matrix cell needs a family and a checkpoint");
            }
            if rows.iter().any(|seen| seen.family == row.family && seen.checkpoint == row.checkpoint) {
                bail!("{}/{} is listed twice", row.family, row.checkpoint);
            }
            let raw = [row.one_rtx, row.two_rtx];
            let mut cells = Vec::with_capacity(2);
            for (column, raw) in Column::ALL.iter().zip(raw) {
                cells.push(cell(*column, raw, &row.family, &row.checkpoint)?);
            }
            rows.push(MatrixRow::new(&row.family, &row.checkpoint,
                cells.try_into().map_err(|_| anyhow::anyhow!("two cells per row"))?));
        }
        validate_mc_views(&rows, &raw.mc_views)?;
        validate_retired(&raw.retired)?;
        let mut supplemental = Vec::new();
        let mut layouts = BTreeSet::new();
        for RawSupplemental { family, checkpoint, spark_ranks, compare_to, one_rtx, two_rtx } in raw.supplemental {
            let (column, raw_cell) = match (one_rtx, two_rtx) {
                (Some(c), None) => (Column::OneRtx, c),
                (None, Some(c)) => (Column::TwoRtx, c),
                _ => bail!("supplemental card {family}/{checkpoint} must specify exactly one of 1rtx or 2rtx"),
            };
            anyhow::ensure!(!family.trim().is_empty() && !checkpoint.trim().is_empty(),
                "every supplemental card needs a family and a checkpoint");
            let valid_target = match &compare_to {
                Some(base) => spark_ranks <= 8 && base != &checkpoint
                    && rows.iter().any(|row| row.family == family && &row.checkpoint == base
                        && row.cells[column.cell_index()].status != Status::Na),
                None => (1..=8).contains(&spark_ranks) && column == Column::OneRtx
                    && rows.iter().any(|row| row.family == family && row.checkpoint == checkpoint
                        && row.cells[column.cell_index()].status != Status::Na),
            };
            anyhow::ensure!(valid_target
                && layouts.insert((family.clone(), checkpoint.clone(), column.key(), spark_ranks)),
                "invalid or duplicate supplemental layout: {family}/{checkpoint}, {} + {spark_ranks} Sparks",
                column.title());
            let cell = cell(column, raw_cell, &family, &checkpoint)?;
            anyhow::ensure!(cell.status != Status::Current || cell.report.is_some(),
                "{family}/{checkpoint}: current supplemental card needs a pinned report");
            supplemental.push(Supplemental { family, checkpoint, column, spark_ranks, compare_to, cell });
        }
        Ok(Matrix { rows, mc_views: raw.mc_views, supplemental, retired: raw.retired })
    }
}

fn cell(column: Column, raw: RawCell, family: &str, checkpoint: &str) -> Result<Cell> {
    let status = match raw.status.as_str() {
        "current" => Status::Current,
        "held" => Status::Held,
        "pending" => Status::Pending,
        "na" => Status::Na,
        other => bail!("{family}/{checkpoint} {}: unknown status {other:?} \
            (current, held, pending, na)", column.key()),
    };
    let reason = raw.reason.unwrap_or_default();
    let renders = matches!(status, Status::Held | Status::Pending | Status::Na);
    if renders && reason.trim().is_empty() {
        bail!("{family}/{checkpoint} {}: {:?} renders its reason, and it is empty", column.key(), raw.status);
    }
    if !renders && !reason.is_empty() {
        bail!("{family}/{checkpoint} {}: {:?} takes no reason", column.key(), raw.status);
    }
    if let Some(path) = &raw.report {
        if status != Status::Current {
            bail!("{family}/{checkpoint} {}: only current cells take a report", column.key());
        }
        if !report_directory(path) {
            bail!("report must be benchmarks/<family>/<directory>, relative to the repository");
        }
    }
    Ok(Cell { status, reason, report: raw.report })
}

/// A one-row matrix: the table and page renderers' test scaffolding.
#[cfg(test)]
pub fn one_row(family: &str, checkpoint: &str, cells: [Cell; 2]) -> Matrix {
    Matrix { rows: vec![MatrixRow::new(family, checkpoint, cells)], ..Matrix::default() }
}

/// Re-renders the images a published run already carries from its own
/// `report.json`, so a card placed under an earlier fidelity rule shows the
/// verdict the rule in force now reaches.
///
/// Exports are never edited after publication, so the images are what goes
/// stale; the data they came from does not. The set re-rendered is the one the
/// run's exports are drawn from, and only files already present are written —
/// publishing never adds an export the run did not place — and only when the
/// bytes differ, which keeps a report whose card is already current (and a
/// repeated publish) from touching the tree at all.
///
/// A re-render that fails is the publisher's error, not a run without that
/// export: publishing stops rather than leave the stale image in place.
/// The committed copy of a placed `report.json` keeps rendered measurements and
/// audit summaries, not request payloads, pool snapshots, expert histograms or
/// raw NIC counters.
/// The verdict is set once from the full rows (`slim_placed`); a slimmed report
/// keeps it (`quality::bar_met`). Run directories retain the full report.
pub fn slim(report: &mut Value) {
    fn expert_usage(value: &mut Value) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(expert_usage),
            Value::Object(object) => {
                object.remove("expert_usage");
                object.remove("expert_usage_scope");
                object.values_mut().for_each(expert_usage);
            }
            _ => {}
        }
    }
    fn fabric(phase: &mut Value) {
        if let Some(ports) = phase.get_mut("ports").and_then(Value::as_array_mut) {
            for port in ports {
                // Keep the field for old readers; rates, health and peer attribution
                // are already computed and are what the SVG and dashboard consume.
                if let Some(counters) = port.get_mut("counters") {
                    *counters = serde_json::json!({});
                }
            }
        }
    }
    fn record(value: &mut Value) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(record),
            Value::Object(object) => {
                // Fidelity panels already carry verdicts and per-window summaries.
                for path in ["decode", "prefill"] {
                    if let Some(rows) = object.get_mut(path).and_then(|run| run.pointer_mut("/score/records")) {
                        *rows = Value::Array(Vec::new());
                    }
                }
                for key in ["requests", "warm_requests", "cold_response", "completed_response",
                    "retained_prewarm", "attempted_assistant", "assistant_replay",
                    "pool_before", "pool_samples", "pool_after", "expert_usage", "expert_usage_scope"] {
                    object.remove(key);
                }
                if let Some(phase) = object.get_mut("fabric") {
                    fabric(phase);
                }
                object.values_mut().for_each(record);
            }
            _ => {}
        }
    }
    if let Some(phases) = report.get_mut("fabric").and_then(Value::as_array_mut) {
        phases.iter_mut().for_each(fabric);
    }
    if let Some(panels) = report.get_mut("panels").and_then(Value::as_array_mut) {
        for panel in panels {
            let info = matches!(panel["id"].as_str(), Some("hardware" | "configuration"));
            for key in ["passes", "history", "partial"] {
                if let Some(records) = panel.get_mut(key) {
                    record(records);
                    if info {
                        let strip = |value: &mut Value| {
                            if let Some(object) = value.as_object_mut() {
                                for key in ["hardware", "configuration", "build", "model", "family", "revision"] {
                                    object.remove(key);
                                }
                            }
                        };
                        match records {
                            Value::Array(values) => values.iter_mut().for_each(strip),
                            value => strip(value),
                        }
                    }
                }
            }
        }
    }
    if let Some(baseline) = report.get_mut("baseline") {
        // Baseline measurements are retained, but not nested sweep histograms.
        expert_usage(baseline);
    }
    if let Some(baseline) = report.get_mut("baseline").and_then(Value::as_object_mut) {
        baseline.remove("fabric");
        if let Some(checks) = baseline.get_mut("quality").and_then(|q| q.get_mut("checks")).and_then(Value::as_array_mut) {
            for check in checks {
                for rows in ["/metrics/run/score/records", "/metrics/probe/rows"] {
                    if let Some(rows) = check.pointer_mut(rows) {
                        *rows = Value::Array(Vec::new());
                    }
                }
            }
        }
    }
}

fn slim_placed(dir: &Path) -> Result<()> {
    let path = dir.join("report.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("{}", path.display()))?;
    let mut value: Value = serde_json::from_str(&text).with_context(|| format!("{}", path.display()))?;
    let before = value.clone();
    // Set the verdict from the full rows under the rule in force now, then keep it.
    let mut report: Report = serde_json::from_value(value.clone()).with_context(|| format!("{}", path.display()))?;
    crate::quality::reconcile(&mut report);
    if let (Some(graded), Some(baseline)) = (report.baseline.as_ref(), value.get_mut("baseline")) {
        baseline["quality"]["status"] = serde_json::to_value(graded.quality.status)?;
        if let Some(checks) = baseline["quality"]["checks"].as_array_mut() {
            for (check, graded) in checks.iter_mut().zip(&graded.quality.checks) {
                check["status"] = serde_json::to_value(graded.status)?;
                match &graded.note {
                    Some(note) => check["note"] = Value::String(note.clone()),
                    None => { check.as_object_mut().map(|c| c.remove("note")); }
                }
            }
        }
    }
    slim(&mut value);
    if value != before {
        crate::cli::write_if_changed(&path, &serde_json::to_string(&value)?)?;
    }
    Ok(())
}

fn rerender(dir: &Path, report: &Report) -> Result<()> {
    let mut names: Vec<String> = ["card.svg", "card.png", "report.svg", "report.png"]
        .map(str::to_string).to_vec();
    names.extend(crate::render::report::shown(report).iter().map(|id| format!("panel-{id}.svg")));
    for name in names {
        let path = dir.join(&name);
        // Only files the run already has: publishing never adds an export the
        // run did not place. `report.json` is the data, not a rendering of it.
        if !path.is_file() {
            continue;
        }
        // A re-render that fails stops the publish; a placed file the current
        // rule has no export for is that same error, not a file to skip.
        let Some((_, bytes)) = crate::http::export(report, &name)
            .with_context(|| format!("re-rendering {name}"))? else {
            bail!("the placed {name} has no export under the current rule");
        };
        crate::cli::write_bytes_if_changed(&path, &bytes)?;
    }
    Ok(())
}

fn coordinator_budget(report: &Report) -> Option<f64> {
    report.server.coordinator_budget()
}

fn short_hardware(report: &Report) -> String {
    let hw = &report.server.hardware;
    let mut out = if report.server.simulated_5090() {
        "simulated 5090".into()
    } else if report.server.column_5090() {
        "RTX 5090".into()
    } else {
        format!("{}× RTX", hw.used_gpus())
    };
    if let Some(gib) = coordinator_budget(report).filter(|_| !report.server.simulated_5090()) {
        out.push_str(&format!(" ({gib} GiB budget)"));
    }
    if !hw.sparks.is_empty() {
        out.push_str(&format!(" + {}× Spark", hw.sparks.len()));
    }
    out
}

/// `GLM-5.3-EXL3-K4-v1 (exl3)`: the checkpoint and its routed-expert format.
fn checkpoint(report: &Report) -> String {
    let checkpoint = report.server.checkpoint();
    let name = checkpoint.rsplit('/').next().unwrap_or(&checkpoint).to_string();
    let experts: Vec<String> = report.server.configuration.quant.iter().filter(|q| q.group.contains("routed"))
        .flat_map(|q| q.formats.clone()).collect();
    if experts.is_empty() { name } else { format!("{name} ({})", experts.join("+")) }
}

fn link(dir: &Path, file: &str) -> String {
    format!("{}/{file}", dir.display()).replace('\\', "/")
}

/// Family display order.
const FAMILIES: [&str; 24] = ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "glm54", "mistral_large4",
    "mimo_v2", "qwen4", "qwen4_moe", "kimi_k3", "step5", "muse_spark", "muse_glimmer", "qwen3_5", "inkling2",
    "inkling2_mini", "minimax_m3", "hy4_flash", "hy4", "ernie55_flash", "lfm3", "ergo", "ling33", "nemochonk"];

fn without_release_candidate(name: &str) -> &str {
    name.rsplit_once("-rc").filter(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .map_or(name, |(name, _)| name)
}

// Smoke matrix entry names are appended by cli::labeled_dir, not stored in report.id.
fn reference_layout(p: &Placed) -> Option<u8> {
    let name = without_release_candidate(p.dir.file_name()?.to_str()?);
    if name.ends_with("-min") { Some(1) }
    else if name.ends_with("-max") { Some(2) }
    else { None }
}

/// Whether a report may fill a cell: the basic profile, measured. A small-card
/// (5090-class) report never fills either PRO column, whether simulated or real.
fn accepted(report: &Report) -> bool {
    matches!(report.profile.as_str(), "smoke" | "share") && report.baseline.is_some()
}

fn newest<'a>(items: impl IntoIterator<Item = &'a Placed>) -> Option<&'a Placed> {
    items.into_iter().max_by(|a, b| a.report.created.cmp(&b.report.created).then(a.dir.cmp(&b.dir)))
}

/// The card a measured cell publishes: the newest accepted report on the
/// column's hardware, preferring the layout the column is defined by.
///
/// That layout (`-min` on one RTX, `-max` on two) is the cell; another layout of
/// the same checkpoint — an archived one, a vision variant, a legacy GPU count —
/// never displaces it. Simulations remain archived, never published as real cards.
fn card_for<'a>(placed: &'a [Placed], row: &MatrixRow, column: Column, pinned: Option<&Path>) -> Option<&'a Placed> {
    let candidates = || -> Vec<&'a Placed> {
        placed.iter().filter(|p| {
            let report = &p.report;
            let in_column = !report.server.column_5090() && report.server.hardware.used_gpus()
                == match column { Column::OneRtx => 1, Column::TwoRtx => 2 };
            accepted(report) && in_column
                && report.server.family.as_deref().unwrap_or("unknown") == row.family
                && report.server.checkpoint() == row.checkpoint
                && !report.server.simulated_5090()
                && pinned.is_none_or(|dir| p.dir == dir)
        }).collect()
    };
    let reports = candidates();
    if pinned.is_some() {
        return newest(reports);
    }
    if let Some(reference) = column.reference() {
        if reports.iter().any(|p| reference_layout(p) == Some(reference)) {
            return newest(reports.into_iter().filter(|p| reference_layout(p) == Some(reference)));
        }
    }
    // No reference marker: the column's extreme Spark count on its GPU count.
    let sparks = |p: &&Placed| p.report.server.hardware.sparks.len();
    let extreme = if column == Column::OneRtx {
        reports.iter().map(sparks).min()
    } else {
        reports.iter().map(sparks).max()
    }?;
    newest(reports.into_iter().filter(|p| p.report.server.hardware.sparks.len() == extreme))
}

/// A matrix row resolved against the reports on disk.
pub struct Row<'a> {
    pub family: String,
    /// `GLM-5.3-NVFP4 (nvfp4-g16)`: the checkpoint and its routed-expert format.
    pub label: String,
    pub cells: [Resolved<'a>; 2],
}

/// What one cell publishes.
pub enum Resolved<'a> {
    /// The card the matrix gives this cell.
    Card(&'a Placed),
    /// A measured cell with no accepted report: `results` refuses to publish it.
    Missing,
    Held(String),
    Pending(String),
    Na(String),
}

/// Resolves every matrix row against `placed`, in matrix order. Fails when a
/// measured cell has no accepted report.
pub fn select<'a>(placed: &'a [Placed], matrix: &Matrix) -> Result<Vec<Row<'a>>> {
    let mut rows = Vec::new();
    for row in &matrix.rows {
        let cells: [Resolved<'_>; 2] = std::array::from_fn(|i| {
            let (column, cell) = (Column::ALL[i], &row.cells[i]);
            match cell.status {
                Status::Current =>
                    card_for(placed, row, column, cell.report.as_deref())
                        .map_or(Resolved::Missing, Resolved::Card),
                Status::Held => Resolved::Held(cell.reason.clone()),
                Status::Pending => Resolved::Pending(cell.reason.clone()),
                Status::Na => Resolved::Na(cell.reason.clone()),
            }
        });
        for (column, cell) in Column::ALL.iter().zip(&cells) {
            if matches!(cell, Resolved::Missing) {
                bail!("{}/{}: the matrix publishes a {} card, but no accepted report for it is \
                    under benchmarks/", row.family, row.checkpoint, column.title());
            }
        }
        let label = cells.iter().find_map(|cell| match cell {
            Resolved::Card(p) => Some(checkpoint(&p.report)), _ => None })
            .unwrap_or_else(|| row.checkpoint.clone());
        rows.push(Row { family: row.family.clone(), label, cells });
    }
    Ok(rows)
}

// A failed quality gate stays visible under its card; a passing one is on the card.
// An informational check is no gate, but its card still names the limits it missed.
fn quality_note(p: &Placed) -> String {
    let Some(b) = p.report.baseline.as_ref() else { return String::new() };
    let escape = crate::render::svg::escape;
    let mut note = String::new();
    if b.quality.status == CheckStatus::Fail {
        note.push_str(&format!("<br><sub>⚠ <b>FAILED</b> {}</sub>", escape(&crate::render::bodies::quality_line(b))));
    }
    for check in b.quality.checks.iter().filter(|c| c.status == CheckStatus::Info) {
        let missed = check.missed_limits();
        if !missed.is_empty() {
            note.push_str(&format!("<br><sub>{}, informational: {}</sub>", escape(&check.title), escape(&missed.join("; "))));
        }
    }
    note
}

// Publication notes are report data; escape text and restrict links to archived reports.
//
// The note's stored verdict sentence leads a policy the publisher applies now:
// a calibrated W4A4 checkpoint's fidelity is informational, so its card must
// not open with "FAIL" just because the note was written while it failed. The
// verdict shown is the one the report's quality reaches under the rule in
// force now; the note keeps only its prose, its measured numbers and its links.
fn caveat(p: &Placed) -> String {
    let Some(note) = p.report.server.setting("qualification.caveat") else { return String::new() };
    let prose = crate::render::svg::escape(crate::quality::without_verdict(note));
    let mut text = match crate::quality::warning(&p.report) {
        Some(verdict) if prose.is_empty() => format!("<b>{verdict}</b>"),
        Some(verdict) => format!("<b>{verdict}</b> {prose}"),
        None => prose,
    };
    if let (Some(href), Some(label)) = (p.report.server.setting("qualification.caveat-link"),
        p.report.server.setting("qualification.caveat-link-label")) {
        if href.starts_with("benchmarks/") && !href.split('/').any(|part| part == "..") {
            text.push_str(&format!("<a href=\"{}\">{}</a>.", crate::render::svg::escape(href), crate::render::svg::escape(label)));
        }
    }
    if text.is_empty() { return String::new() }
    format!("<br><sub>{text}</sub>")
}

/// A cell that publishes a status instead of a card; the reason is escaped data.
fn status_cell(label: &str, reason: &str) -> String {
    format!("<td width=\"27%\" valign=\"top\">{label}<br><sub>{}</sub></td>", crate::render::svg::escape(reason))
}

fn grid_cell(cell: &Resolved) -> String {
    match cell {
        Resolved::Card(p) => {
            let svg = link(&p.dir, "card.svg");
            let hardware = p.report.server.setting("qualification.hardware-label").map(str::to_string)
                .unwrap_or_else(|| short_hardware(&p.report));
            format!("<td width=\"27%\" valign=\"top\"><a href=\"{svg}\"><img src=\"{svg}\" alt=\"{} on {}\"></a>\
                <br><sub>{}</sub>{}{}</td>", p.report.server.checkpoint(), p.report.server.hardware_line(),
                crate::render::svg::escape(&hardware), quality_note(p), caveat(p))
        }
        Resolved::Held(reason) => status_cell("held", reason),
        Resolved::Pending(reason) => status_cell("pending", reason),
        Resolved::Na(reason) => status_cell("n/a", reason),
        Resolved::Missing => unreachable!("select() refuses a missing cell"),
    }
}

/// The root README's results: the multi-core comparisons, the reference
/// cards, a link to the benchmarks index, and the retired cards.
pub fn results(placed: &[Placed], matrix: &Matrix) -> Result<String> {
    let rows = select(placed, matrix)?;
    render_results(placed, matrix, &rows)
}

fn render_results(placed: &[Placed], matrix: &Matrix, rows: &[Row]) -> Result<String> {
    let mut out = mc_view_results(placed, matrix)?;
    let retired = retired_results(placed, &matrix.retired)?;
    if rows.is_empty() {
        return Ok(format!("_Pending the first published run._\n{retired}"));
    }
    out.push_str("<table>\n<tr><th>Model · quant</th><th>1× RTX</th><th>2× RTX</th></tr>\n");
    for row in rows {
        let name = row.cells.iter().find_map(|cell| match cell {
            Resolved::Card(p) => Some(p.report.server.checkpoint()), _ => None })
            .unwrap_or_else(|| row.label.clone());
        let quant = row.label.rsplit_once(" (").map_or("", |(_, quant)| quant.trim_end_matches(')'));
        out.push_str(&format!("<tr>\n<td width=\"19%\" valign=\"top\"><a href=\"docs/models/{}.md\"><b>{}</b></a>\
            <br><sub>{}</sub><br><sub>{quant}</sub></td>\n", row.family, family_title(&row.family),
            crate::render::svg::escape(&name)));
        for cell in &row.cells {
            out.push_str(&grid_cell(cell));
            out.push('\n');
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table>\n\n");
    out.push_str(&supplemental_results(placed, &matrix.supplemental)?);
    out.push_str("Each card is one launch of the basic profile: tok/s for C1 decode and concurrent decode with thinking \
        off (each stream its own prompt; earlier cards sent one code prompt to every stream, which shares experts and \
        drafts and reads higher), cold exactly-8,192-token prefill, logit fidelity against the family golden reference, prefix-cache \
        restore exactness and lossless speculation. Older releases, other profiles and every report: \
        [benchmarks](benchmarks/README.md).\n");
    out.push_str(&retired);
    Ok(out)
}

fn supplemental_results(placed: &[Placed], entries: &[Supplemental]) -> Result<String> {
    if entries.is_empty() { return Ok(String::new()); }
    let escape = crate::render::svg::escape;
    let heading = if entries.iter().any(|entry| entry.compare_to.is_some()) {
        "### Supplemental comparisons"
    } else {
        "### Supplemental layouts"
    };
    let mut out = format!("{heading}\n\n<table>\n<tr><th>Model · quant</th><th>Layout</th><th>Card</th></tr>\n");
    for entry in entries {
        let gpus = match entry.column { Column::OneRtx => 1, Column::TwoRtx => 2 };
        let cell = match entry.cell.status {
            Status::Current => {
                let dir = entry.cell.report.as_ref().context("supplemental card needs a pinned report")?;
                let p = placed.iter().find(|p| &p.dir == dir && accepted(&p.report)
                    && p.report.server.hardware.used_gpus() == gpus
                    && p.report.server.hardware.sparks.len() == entry.spark_ranks
                    && !p.report.server.column_5090() && !p.report.server.simulated_5090()
                    && p.report.server.family.as_deref() == Some(entry.family.as_str())
                    && p.report.server.checkpoint() == entry.checkpoint)
                    .with_context(|| format!("{}: no measured report for the supplemental layout", dir.display()))?;
                Resolved::Card(p)
            }
            Status::Pending => Resolved::Pending(entry.cell.reason.clone()),
            Status::Held => Resolved::Held(entry.cell.reason.clone()),
            Status::Na => Resolved::Na(entry.cell.reason.clone()),
        };
        let layout = match entry.spark_ranks {
            0 => entry.column.title().to_string(),
            1 => format!("{} + 1× Spark", entry.column.title()),
            n => format!("{} + {n}× Sparks", entry.column.title()),
        };
        let model_cell = match &entry.compare_to {
            Some(base) => format!(
                "<a href=\"docs/models/{}.md\"><b>{}</b></a><br><sub>{}</sub><br><sub>vs {}</sub>",
                entry.family, family_title(&entry.family), escape(&entry.checkpoint), escape(base)),
            None => escape(&entry.checkpoint),
        };
        out.push_str(&format!("<tr><td>{model_cell}</td><td>{layout}</td>{}</tr>\n", grid_cell(&cell)));
    }
    out.push_str("</table>\n\n");
    Ok(out)
}

fn mc_view_results(placed: &[Placed], matrix: &Matrix) -> Result<String> {
    validate_mc_views(&matrix.rows, &matrix.mc_views)?;
    if matrix.mc_views.is_empty() { return Ok(String::new()); }
    let escape = crate::render::svg::escape;
    let mut out = String::from("\n### Multi-core views\n\nEach multi-core checkpoint shares one set of routed experts \
        across four core precisions selectable via `CORE_VIEW`. Each row's `k6-compact` main card is the comparison base.\n\n\
        <table>\n<tr><th>Model · quant</th><th>k6-compact</th><th>original</th><th>k8-compact</th><th>fp8-compact</th></tr>\n");
    for entry in &matrix.mc_views {
        let checkpoint = &entry.checkpoint;
        let views = entry.views.ordered();
        let mut reports = Vec::with_capacity(views.len());
        for (view, dir) in views {
            let Some(dir) = dir else { reports.push((view, None)); continue };
            let p = placed.iter().find(|p| p.dir == dir)
                .with_context(|| format!("{checkpoint} {view}: missing MC report {}", dir.display()))?;
            let report = &p.report;
            let server = &report.server;
            if report.profile != "smoke" || report.baseline.is_none() || server.hardware.used_gpus() != entry.column.gpus()
                || server.simulated_5090() || server.column_5090()
                || server.family.as_deref() != Some(entry.family.as_str()) || server.checkpoint() != *checkpoint
                || server.setting("core-view").or_else(|| server.setting("CUTEAFD_CORE_VIEW")) != Some(view) {
                bail!("{checkpoint} {view}: {} must be a measured {} Release-smoke report for this checkpoint and view",
                    dir.display(), entry.column.label());
            }
            reports.push((view, Some(p)));
        }
        let reference = reports.iter().find_map(|(_, p)| *p);
        let hardware = reference.map_or_else(|| entry.column.label().into(), |p| short_hardware(&p.report));
        out.push_str(&format!("<tr>\n<td width=\"20%\" valign=\"top\"><b>{}</b><br><sub>{}</sub></td>\n",
            escape(checkpoint), escape(&hardware)));
        for (view, p) in reports {
            let Some(p) = p else {
                out.push_str("<td width=\"20%\" valign=\"top\">pending</td>\n");
                continue;
            };
            if reference.is_some_and(|base| p.report.server.hardware.sparks.len() != base.report.server.hardware.sparks.len()) {
                bail!("{checkpoint} {view}: MC views must use the same layout");
            }
            let svg = escape(&link(&p.dir, "card.svg"));
            let alt = escape(&format!("{checkpoint} ({view}) on {hardware}"));
            out.push_str(&format!("<td width=\"20%\" valign=\"top\"><a href=\"{svg}\"><img src=\"{svg}\" alt=\"{alt}\"></a>{}{}</td>\n",
                quality_note(p), caveat(p)));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table>\n\n");
    Ok(out)
}

fn retired_results(placed: &[Placed], entries: &[Retired]) -> Result<String> {
    validate_retired(entries)?;
    if entries.is_empty() { return Ok(String::new()); }
    let escape = crate::render::svg::escape;
    let mut out = String::from("\n### Retired\n\nLast Release-smoke cards for retired configurations; no new measurements. \
        Version: the release whose card set includes this card; hover for the exact build.\n\n\
        <table>\n<tr><th>Model</th><th>Config</th><th>Version</th><th>Last card</th></tr>\n");
    for entry in entries {
        let p = placed.iter().find(|p| p.dir == entry.report)
            .with_context(|| format!("{}: missing retired report {}", entry.name, entry.report.display()))?;
        if p.report.profile != "smoke" || p.report.baseline.is_none() {
            bail!("{}: retired card must pin a measured Release-smoke report", entry.name);
        }
        let build = &p.report.server.build;
        let provenance = format!("build {}; commit {}; {}", build.label(),
            build.commit.as_deref().unwrap_or("unknown"), entry.release_note);
        let card = escape(&link(&p.dir, "card.svg"));
        out.push_str(&format!("<tr><td>{}</td><td><a href=\"{}\">{}</a><br><sub>{}</sub></td>\
            <td title=\"{}\">{}</td><td><a href=\"{card}\"><img width=\"360\" src=\"{card}\" alt=\"{}\"></a>{}{}</td></tr>\n",
            escape(&p.report.server.checkpoint()), escape(&entry.config.to_string_lossy()),
            escape(&entry.name), escape(&short_hardware(&p.report)),
            escape(&provenance), escape(&entry.release), escape(&entry.name), quality_note(p), caveat(p)));
    }
    out.push_str("</table>\n");
    Ok(out)
}

/// A family page's basic-eval cell: the cards of `family` the matrix publishes
/// among `published` (paths relative to `docs/models/`).
pub fn family_cards(rows: &[Row], published: &BTreeSet<PathBuf>, family: &str) -> String {
    rows.iter().filter(|row| row.family == family)
        .flat_map(|row| Column::ALL.iter().zip(&row.cells).map(move |(column, cell)| (row, column, cell)))
        .filter_map(|(row, column, cell)| match cell {
            Resolved::Card(p) if published.contains(&p.dir) => Some(format!(
                "<a href=\"../../{}\"><img src=\"../../{}\" width=\"360\" alt=\"{} ({})\"></a>",
                link(&p.dir, "report.svg"), link(&p.dir, "card.svg"), row.label, column.title())),
            _ => None,
        }).collect::<Vec<_>>().join(" ")
}

/// The benchmarks/README.md index: per family, newest first.
pub fn index(placed: &[Placed]) -> String {
    let mut by_family: BTreeMap<String, Vec<&Placed>> = BTreeMap::new();
    for p in placed {
        by_family.entry(p.report.server.family.clone().unwrap_or_else(|| "unknown".into())).or_default().push(p);
    }
    let mut out = String::new();
    for (family, reports) in by_family {
        out.push_str(&format!("\n## {}\n\n", family_title(&family)));
        for p in reports {
            let r = &p.report;
            let relative = p.dir.strip_prefix("benchmarks").unwrap_or(&p.dir);
            let mut line = format!("- {} · {} · {} · {} · build {} · [report]({})",
                crate::render::date(&r.created), crate::profiles::title_of(&r.profile), r.server.checkpoint(),
                r.server.hardware_line(), r.server.build.label(), link(relative, "report.svg"));
            if let Some(reason) = r.no_fit_reason() {
                line.push_str(&format!(" · doesn't fit: {reason}"));
            } else if r.quality_failed() {
                line.push_str(" · ⚠ quality gate failed");
            }
            out.push_str(&line);
            out.push('\n');
        }
    }
    if out.is_empty() {
        out.push_str("\n_No reports yet._\n");
    }
    out
}

/// Replaces the text between `begin` and `end` in `text`.
pub fn splice(text: &str, begin: &str, end: &str, body: &str) -> Result<String> {
    let start = text.find(begin).with_context(|| format!("marker {begin} missing"))? + begin.len();
    let stop = text[start..].find(end).with_context(|| format!("marker {end} missing"))? + start;
    Ok(format!("{}\n{}\n\n{}", &text[..start], body.trim_end_matches('\n'), &text[stop..]))
}

/// Release tags (v2.0.0-rc3) share a major-version changelog row (v2).
fn release_row(tag: &str) -> Option<String> {
    let major = tag.strip_prefix('v').unwrap_or(tag).split(['.', '-']).next()?;
    if major.is_empty() || !major.bytes().all(|c| c.is_ascii_digit()) { return None; }
    Some(format!("v{major}"))
}

fn report_release(p: &Placed) -> Option<String> {
    p.report.server.build.release.as_deref().and_then(release_row)
}

fn changelog_cards(text: &str, release: &str, date: &str, cards: &str) -> Result<String> {
    let row = format!("| {release} |");
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_string).collect();
    if let Some(line) = lines.iter_mut().find(|line| line.starts_with(&row)) {
        let cells: Vec<&str> = line.trim_end().trim_end_matches('|').split('|').collect();
        if cells.len() < 5 { bail!("malformed {release} changelog row"); }
        let newline = if line.ends_with("\r\n") { "\r\n" } else if line.ends_with('\n') { "\n" } else { "" };
        *line = format!("{}| {cards} |{newline}", cells[..cells.len() - 1].join("|"));
    } else {
        // Insert after the newest existing row; never borrow another release's cell.
        let newest = lines.iter().position(|line| {
            line.split('|').nth(1).is_some_and(|cell| {
                let cell = cell.trim();
                cell.starts_with('v') && release_row(cell).is_some()
            })
        });
        let after = newest.or_else(|| lines.iter().position(|line| line.starts_with("| ---")))
            .context("changelog table missing")?;
        if !lines[after].ends_with('\n') { lines[after].push('\n'); }
        lines.insert(after + 1, format!("| {release} | {date} | Published benchmarks | {cards} |\n"));
    }
    Ok(lines.concat())
}

/// Only the published release's cards update the family changelogs.
/// CUTEAFD_RELEASE_ROW remains an explicit override for manually placed reports.
fn family_pages(root: &Path, placed: &[Placed], matrix: &Matrix, release: Option<&str>) -> Result<()> {
    let override_row = std::env::var("CUTEAFD_RELEASE_ROW").ok();
    family_pages_with_row(root, placed, matrix, release, override_row.as_deref())
}

fn family_pages_with_row(root: &Path, placed: &[Placed], matrix: &Matrix, release: Option<&str>,
    override_row: Option<&str>) -> Result<()> {
    let Some(row) = override_row.or(release) else { return Ok(()) };
    let normalized_row = release_row(row);
    let selected = release.or(normalized_row.as_deref());
    let current: BTreeSet<PathBuf> = placed.iter().filter(|p| {
        selected.is_some() && report_release(p).as_deref() == selected
            || (override_row.is_some() && report_release(p).is_none())
    }).map(|p| p.dir.clone()).collect();
    // One resolution for every page: the matrix decides every card.
    let rows = select(placed, matrix)?;
    for family in FAMILIES {
        let path = root.join("docs/models").join(format!("{family}.md"));
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let newest = newest(placed.iter().filter(|p| current.contains(&p.dir)
            && p.report.server.family.as_deref() == Some(family)
            && matches!(p.report.profile.as_str(), "smoke" | "share")
            && (p.report.baseline.is_some() || p.report.no_fit_reason().is_some())));
        let Some(newest) = newest else { continue };
        let cards = family_cards(&rows, &current, family);
        if cards.is_empty() { continue; }
        let out = changelog_cards(&text, row, &crate::render::date(&newest.report.created), &cards)?;
        crate::cli::write_if_changed(&path, &out)?;
    }
    Ok(())
}

const INDEX_HEADER: &str = "# Benchmarks\n\nReports from `cuteafd bench` (profiles other than the basic one run \
    when asked). Each directory holds `report.svg`, `report.json` and the share card; `cuteafd bench publish` \
    rebuilds this index and the root README's table.\n\n";

/// Checks `dirs` are placed for publication and rebuilds both documents.
pub fn publish(root: &Path, dirs: &[PathBuf], matrix_path: &Path) -> Result<(PathBuf, PathBuf, usize)> {
    let mut releases = std::collections::BTreeSet::new();
    for dir in dirs {
        let absolute = if dir.is_absolute() { dir.clone() } else { std::env::current_dir()?.join(dir) };
        let base = root.canonicalize()?.join("benchmarks");
        let canonical = absolute.canonicalize().with_context(|| format!("{}", dir.display()))?;
        let Ok(relative) = canonical.strip_prefix(&base) else {
            bail!("{} is not under {}: published reports go in benchmarks/<family>/<date>-<profile>-<hardware>/",
                dir.display(), base.display());
        };
        if relative.components().count() != 2 || !canonical.join("report.json").is_file() {
            bail!("{} must be benchmarks/<family>/<date>-<profile>-<hardware>/ with a report.json", dir.display());
        }
        let report: Report = serde_json::from_str(&std::fs::read_to_string(canonical.join("report.json"))?)?;
        if let Some(release) = report.server.build.release.as_deref().and_then(release_row) {
            releases.insert(release);
        }
        let family = report.server.family.clone().unwrap_or_else(|| "unknown".into());
        let parent = relative.components().next().and_then(|c| c.as_os_str().to_str()).unwrap_or_default();
        if parent != family {
            bail!("{} holds a {family} report; move it under benchmarks/{family}/", dir.display());
        }
    }
    if releases.len() > 1 && std::env::var("CUTEAFD_RELEASE_ROW").is_err() {
        bail!("publish reports from one release at a time, or set CUTEAFD_RELEASE_ROW");
    }
    // The matrix is the published set, and it is read before anything is
    // written: a cell the tree cannot fill fails without touching a document.
    let matrix = Matrix::load(matrix_path)?;
    let placed = scan(root)?;
    // Resolve first: a missing pinned report must fail before any file is touched.
    // Superseded exports remain archived unchanged, including their images.
    let rows = select(&placed, &matrix)?;
    let results = render_results(&placed, &matrix, &rows)?;
    for p in &placed {
        slim_placed(&root.join(&p.dir))?;
    }
    for row in &rows {
        for cell in &row.cells {
            if let Resolved::Card(p) = cell {
                rerender(&root.join(&p.dir), &p.report)?;
            }
        }
    }
    for entry in &matrix.mc_views {
        for dir in entry.views.ordered().into_iter().filter_map(|(_, dir)| dir) {
            if let Some(p) = placed.iter().find(|p| p.dir == dir) {
                rerender(&root.join(&p.dir), &p.report)?;
            }
        }
    }
    for entry in &matrix.supplemental {
        if let Some(dir) = &entry.cell.report {
            if let Some(p) = placed.iter().find(|p| &p.dir == dir) {
                rerender(&root.join(&p.dir), &p.report)?;
            }
        }
    }
    let release = releases.into_iter().next().or_else(|| {
        dirs.is_empty().then(|| placed.iter().find_map(report_release)).flatten()
    });
    let readme = root.join("README.md");
    let text = std::fs::read_to_string(&readme).with_context(|| format!("{}", readme.display()))?;
    crate::cli::write_if_changed(&readme, &splice(&text, RESULTS_BEGIN, RESULTS_END, &results)?)?;
    let index_path = root.join("benchmarks/README.md");
    std::fs::create_dir_all(root.join("benchmarks"))?;
    let current = std::fs::read_to_string(&index_path)
        .unwrap_or_else(|_| format!("{INDEX_HEADER}{INDEX_BEGIN}\n{INDEX_END}\n"));
    crate::cli::write_if_changed(&index_path, &splice(&current, INDEX_BEGIN, INDEX_END, &index(&placed))?)?;
    family_pages(root, &placed, &matrix, release.as_deref())?;
    Ok((readme, index_path, placed.len()))
}

/// A one-row matrix for a single report: `current` in the column it fills,
/// `pending` elsewhere. Test scaffolding, so a renderer test need not restate a
/// whole matrix to see one cell.
#[cfg(test)]
pub fn one_row_of(placed: &Placed) -> Matrix {
    let report = &placed.report;
    let cell = |column: Column| {
        let in_column = !report.server.column_5090() && report.server.hardware.used_gpus()
            == match column { Column::OneRtx => 1, Column::TwoRtx => 2 };
        if !in_column { return Cell::pending("not measured on this hardware") }
        Cell::current()
    };
    let cells = [cell(Column::OneRtx), cell(Column::TwoRtx)];
    Matrix { rows: vec![MatrixRow::new(report.server.family.as_deref().unwrap_or("unknown"),
        &report.server.checkpoint(), cells)], ..Matrix::default() }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mistral_large4_is_named_and_published() {
        assert_eq!(super::family_title("mistral_large4"), "Mistral Large 4");
        assert!(super::FAMILIES.contains(&"mistral_large4"));
    }

    #[test]
    fn glm54_is_named_and_has_its_publication_page() {
        assert_eq!(super::family_title("glm54"), "GLM-5.4");
        assert!(super::FAMILIES.contains(&"glm54"));
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        assert!(root.join("docs/models/glm54.md").is_file());
    }

    #[test]
    fn ling33_is_named_and_has_its_publication_page() {
        assert_eq!(super::family_title("ling33"), "Ling-3.3-flash");
        assert!(super::FAMILIES.contains(&"ling33"));
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        assert!(root.join("docs/models/ling33.md").is_file());
    }

    #[test]
    fn nemochonk_and_muse_glimmer_are_named_and_have_publication_pages() {
        assert_eq!(super::family_title("nemochonk"), "NemoChonk");
        assert!(super::FAMILIES.contains(&"nemochonk"));
        assert_eq!(super::family_title("muse_glimmer"), "Muse-Glimmer");
        assert!(super::FAMILIES.contains(&"muse_glimmer"));
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        assert!(root.join("docs/models/nemochonk.md").is_file());
        assert!(root.join("docs/models/muse_glimmer.md").is_file());
    }

    #[test]
    fn ernie55_flash_is_named_and_has_its_publication_page() {
        assert_eq!(super::family_title("ernie55_flash"), "ERNIE 5.5 Flash");
        assert!(super::FAMILIES.contains(&"ernie55_flash"));
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        assert!(root.join("docs/models/ernie55_flash.md").is_file());
    }

    use super::*;

    #[test]
    fn qwen4_moe_named_publication_page_uses_only_its_own_family() {
        assert_eq!(family_title("qwen4_moe"), "Qwen4 MoE");
        assert_eq!(family_title("qwen4"), "Qwen 3.8");
        assert_eq!(FAMILIES.iter().filter(|&&f| f == "qwen4_moe").count(), 1);

        // Publication mechanics only, using the existing rendering fixture
        // in a private temp directory; this is not a qualification report.
        let root = tempfile::tempdir().unwrap();
        let pages = root.path().join("docs/models");
        std::fs::create_dir_all(&pages).unwrap();
        let text = "| Version | Date | Change | Basic eval |\n| --- | --- | --- | --- |\n| v1 | date | change | pending |\n";
        let page = pages.join("qwen4_moe.md");
        let other = pages.join("qwen4.md");
        std::fs::write(&page, text).unwrap();
        std::fs::write(&other, text).unwrap();
        let mut card = qwen("moe-min", 1, 0, None);
        card.dir = PathBuf::from("benchmarks/qwen4_moe/moe-min");
        card.report.server.family = Some("qwen4_moe".into());
        card.report.server.model = "Qwen/Qwen4-35B-A3B-FP8".into();
        card.report.server.build.release = Some("v2.0.0-rc1".into());
        let matrix = one_row_of(&card);
        assert!(index(std::slice::from_ref(&card)).contains("## Qwen4 MoE"));
        family_pages_with_row(root.path(), &[card], &matrix, Some("v2"), None).unwrap();
        let updated = std::fs::read_to_string(page).unwrap();
        assert!(updated.contains("moe-min/card.svg"), "{updated}");
        assert_eq!(std::fs::read_to_string(other).unwrap(), text);
    }

    #[test]
    fn release_smoke_families_have_named_publication_pages() {
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        let mut families = BTreeSet::new();
        for rel in [
            "scripts/bench/release-smoke-v7.json",
            "scripts/bench/release-smoke-v10.json",
            "scripts/bench/release-smoke-v10-supplemental.json",
        ] {
            let smoke: Value = serde_json::from_str(
                &std::fs::read_to_string(root.join(rel)).unwrap()).unwrap();
            for entry in smoke["entries"].as_array().unwrap() {
                families.insert(entry["family"].as_str().unwrap().to_owned());
            }
        }
        assert!(!families.is_empty());
        for family in &families {
            assert!(FAMILIES.contains(&family.as_str()), "{family} is missing from FAMILIES");
            assert_ne!(family_title(family), family, "{family} needs a display title");
            assert!(root.join("docs/models").join(format!("{family}.md")).is_file(),
                "{family} needs its publication page");
        }
        assert_eq!(family_title("muse_spark"), "Muse Spark");
    }

    /// A publication marker: cell selection reads report data, never a directory name.
    fn marker(p: &mut Placed, name: &str, value: &str) {
        if name == "hardware.class" && value == "5090" {
            for gpu in &mut p.report.server.hardware.gpus {
                gpu.name = "NVIDIA GeForce RTX 5090".into();
            }
        }
        p.report.server.configuration.settings.push(crate::report::Setting {
            name: name.into(), value: Some(value.into()), default: None, source: "publication".into(),
        });
    }

    /// A DeepSeek V4.1 card on `gpus` RTX with an optional marker.
    fn marked(id: &str, gpus: usize, mark: Option<(&str, &str)>) -> Placed {
        let mut report = crate::sample::report(false);
        report.id = id.into();
        let gpu = report.server.hardware.gpus[0].clone();
        report.server.hardware.gpus = (0..gpus).map(|i| {
            let mut g = gpu.clone(); g.index = i as u32; g.used = true; g
        }).collect();
        let mut placed = Placed { dir: PathBuf::from(format!("benchmarks/deepseek_v41/{id}")), report };
        if let Some((name, value)) = mark {
            marker(&mut placed, name, value);
        }
        placed
    }

    /// A Qwen card on `gpus` RTX and `sparks` Sparks, placed under its own directory.
    fn qwen(id: &str, gpus: usize, sparks: usize, budget: Option<&str>) -> Placed {
        let mut report = crate::sample::report(false);
        report.id = id.into();
        let gpu = report.server.hardware.gpus[0].clone();
        report.server.hardware.gpus = (0..gpus).map(|i| {
            let mut g = gpu.clone(); g.index = i as u32; g.used = true; g
        }).collect();
        report.server.family = Some("qwen4".into());
        report.server.model = "org/Qwen3.8-EXL3".into();
        report.server.configuration.snapshot = None;
        report.server.configuration.quant[1].formats = vec!["exl3-k4".into(), "exl3-k5".into()];
        report.server.hardware.sparks.truncate(sparks);
        if let Some(value) = budget {
            report.server.configuration.settings.push(crate::report::Setting {
                name: "coordinator-gpu-budget-gib".into(), value: Some(value.into()),
                default: None, source: "cli".into(),
            });
        }
        Placed { dir: PathBuf::from(format!("benchmarks/qwen4/{id}")), report }
    }

    /// The same card under a labelled directory (the smoke matrix entry name).
    fn labelled(mut p: Placed, label: &str) -> Placed {
        p.dir = crate::cli::labeled_dir(Path::new(""), &p.report, Some(label));
        p
    }

    /// The card each cell publishes, as report ids (empty for a status cell).
    fn cards<'a>(row: &'a Row<'a>) -> Vec<Option<&'a str>> {
        row.cells.iter().map(|cell| match cell {
            Resolved::Card(p) => Some(p.report.id.as_str()), _ => None }).collect()
    }

    /// The reference row: one-RTX current, two-RTX not measured yet.
    fn v41() -> [Cell; 2] {
        [Cell::current(), Cell::pending("no two-RTX card")]
    }

    fn v41_row(cells: [Cell; 2]) -> Matrix {
        one_row("deepseek_v41", "deepseek-ai/DeepSeek-V4.1-Flash", cells)
    }

    #[test]
    fn the_matrix_decides_every_cell_and_the_newest_accepted_report_fills_it() {
        let mut older = marked("older", 1, None);
        older.report.created = "2026-10-01T00:00:00Z".into();
        let mut newer = marked("newer", 1, None);
        newer.report.created = "2026-10-10T00:00:00Z".into();
        let reports = vec![newer, older, marked("sim", 1, Some(("hardware.class", "5090"))), marked("two", 2, None)];
        let matrix = v41_row([Cell::current(), Cell::current()]);
        let rows = select(&reports, &matrix).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(cards(&rows[0]), vec![Some("newer"), Some("two")]);
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains("<th>1× RTX</th><th>2× RTX</th>"));
        assert!(!html.contains("<th>5090</th>"), "{html}");
        assert_eq!(html.matches("<img src=").count(), 2);
        // A cell the matrix gives to another card does not publish this one.
        assert!(!html.contains("older/card.svg"));
        assert!(index(&reports).contains("older/report.svg"));
        // An empty matrix publishes nothing, and says so.
        assert_eq!(results(&reports, &Matrix::default()).unwrap(), "_Pending the first published run._\n");
    }

    #[test]
    fn a_measured_cell_without_a_report_refuses_to_publish() {
        let reports = vec![marked("one", 1, None)];
        let matrix = v41_row([Cell::current(), Cell::current()]);
        let error = results(&reports, &matrix).unwrap_err().to_string();
        assert!(error.contains("no accepted report"), "{error}");
        assert!(error.contains("2× RTX"), "{error}");
        // Pending and n/a are the ways to say a cell has no card.
        let matrix = v41_row([Cell::pending("no one-RTX split"), Cell::na("no two-GPU split")]);
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains("pending<br><sub>no one-RTX split</sub>"), "{html}");
        assert!(html.contains("n/a<br><sub>no two-GPU split</sub>"), "{html}");
        assert_eq!(html.matches("<img src=").count(), 0);
        // A row with no measured cell uses the matrix's checkpoint.
        let matrix = v41_row([Cell::pending("a"), Cell::pending("b")]);
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains("deepseek-ai/DeepSeek-V4.1-Flash"));
        assert_eq!(html.matches("pending<br>").count(), 2);
        assert!(!html.contains("<img src="));
    }

    #[test]
    fn unmeasured_row_preserves_all_status_reasons() {
        let matrix = one_row("mistral_large4", "owner/plain-k4<&>", [
            Cell::na("no fit"), Cell::held("quality < threshold")]);
        let html = results(&[], &matrix).unwrap();
        assert!(html.contains("owner/plain-k4&lt;&amp;&gt;"));
        assert!(html.contains("n/a<br><sub>no fit</sub>"));
        assert!(html.contains("quality &lt; threshold"));
        assert!(!html.contains("<img src="));
    }

    #[test]
    fn mixed_row_keeps_the_report_checkpoint_label() {
        let reports = vec![marked("one", 1, None)];
        let matrix = v41_row([Cell::current(), Cell::na("not supported")]);
        let rows = select(&reports, &matrix).unwrap();
        assert_eq!(rows[0].label, checkpoint(&reports[0].report));
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains(&reports[0].report.server.checkpoint()));
        assert_eq!(html.matches("<img src=").count(), 1);
    }

    #[test]
    fn held_cells_render_their_reason() {
        let reports = vec![marked("one", 1, None), marked("two", 2, None)];
        let held = "W4A4 small-M path costs 13% per verify row vs the rc3 W4A16 card (#233)";
        let matrix = v41_row([Cell::held(held), Cell::current()]);
        let html = results(&reports, &matrix).unwrap();
        let grid = &html;
        assert!(grid.contains(&format!("held<br><sub>{held}</sub>")), "{grid}");
        assert!(!grid.contains("one/card.svg"), "a held cell publishes no card");
        // The measured cell of the same row still publishes: holding is per cell.
        assert!(grid.contains("two/card.svg"));
        assert_eq!(html.matches("<img src=").count(), 1);
        assert!(html.contains("benchmarks/README.md"), "{html}");
        // Escaped like every other cell.
        let matrix = v41_row([Cell::held("weights < layout | over budget"), Cell::current()]);
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains("weights &lt; layout | over budget"), "{html}");
    }

    #[test]
    fn archived_layouts_never_leak_into_the_table() {
        // The reference-layout card is the cell; a newer report of another layout
        // stays in the index and out of the table.
        let reference = labelled(marked("reference", 1, None), "v41-mxfp4-min-rc3");
        let mut archived = labelled(marked("archived", 1, None), "v41-mxfp4-vision");
        archived.report.created = "2026-10-11T00:00:00Z".into();
        archived.report.server.hardware.sparks.push(archived.report.server.hardware.sparks[0].clone());
        let matrix = v41_row(v41());
        let reports = vec![archived.clone(), reference.clone()];
        let rows = select(&reports, &matrix).unwrap();
        assert_eq!(cards(&rows[0])[0], Some("reference"));
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains(&link(&reference.dir, "card.svg")), "{html}");
        assert!(!html.contains("vision"), "a supplementary layout never reaches the table");
        assert!(!html.contains(&link(&archived.dir, "report.svg")), "and no supplementary row does either");
        let published: BTreeSet<PathBuf> = reports.iter().map(|p| p.dir.clone()).collect();
        let cards = family_cards(&rows, &published, "deepseek_v41");
        assert!(cards.contains(&link(&reference.dir, "card.svg")));
        assert!(!cards.contains("vision"));
        // History stays in the index.
        assert!(index(&reports).contains("v41-mxfp4-vision/report.svg"));
    }

    #[test]
    fn the_reference_layout_wins_each_column() {
        let one = labelled(marked("one", 1, None), "model-min");
        let two = labelled(marked("two", 2, None), "model-rc2");
        let matrix = v41_row([Cell::current(), Cell::current()]);
        assert_eq!(reference_layout(&one), Some(1));
        assert_eq!(reference_layout(&two), None);
        let placed = [one.clone(), two.clone()];
        let rows = select(&placed, &matrix).unwrap();
        assert_eq!(cards(&rows[0]), vec![Some("one"), Some("two")]);
        assert_eq!(results(&[one.clone(), two.clone()], &matrix).unwrap().matches("<img src=").count(), 2);
        // Without a reference marker the column's extreme Spark count decides.
        let fewer = labelled(marked("fewer", 1, None), "model");
        let mut more = labelled(marked("more", 2, None), "model");
        more.report.server.hardware.sparks.push(more.report.server.hardware.sparks[0].clone());
        more.report.created = "2026-10-11T00:00:00Z".into();
        let placed = [more.clone(), fewer.clone()];
        let rows = select(&placed, &matrix).unwrap();
        assert_eq!(cards(&rows[0]), vec![Some("fewer"), Some("more")]);
        // The marker is per column: a one-GPU layout marked -max fills the one-RTX cell.
        let historical = labelled(marked("historical", 1, None), "model-max");
        assert_eq!(reference_layout(&historical), Some(2));
        let one_column = v41_row([Cell::current(), Cell::pending("no two-RTX card")]);
        assert_eq!(cards(&select(&[historical], &one_column).unwrap()[0])[0], Some("historical"));
    }

    #[test]
    fn small_card_reports_never_fill_a_pro_column() {
        let sim = marked("sim", 1, Some(("simulated", "5090")));
        let real = marked("real", 1, Some(("hardware.class", "5090")));
        // Neither a simulated nor a real 5090-class report is a PRO column card.
        let matrix = v41_row([Cell::current(), Cell::current()]);
        assert!(select(&[sim.clone()], &matrix).is_err());
        assert!(select(&[real.clone()], &matrix).is_err());
        let mut mislabelled = real.clone();
        mislabelled.report.server.hardware.gpus[0].name = "NVIDIA RTX PRO 6000 Blackwell".into();
        assert!(select(&[mislabelled], &matrix).is_err());
        let mut dual = real.clone();
        dual.report.server.hardware.gpus.push(dual.report.server.hardware.gpus[0].clone());
        assert!(select(&[dual], &matrix).is_err());
        // History stays in the index.
        assert!(index(&[sim]).contains("sim/report.svg"));
    }

    #[test]
    fn pinned_current_report_never_falls_back_to_another_build_or_layout() {
        let old = marked("old-min", 1, None);
        let mut newer = marked("new-min", 1, None);
        newer.report.created = "2026-10-16T00:00:00Z".into();
        let mut matrix = v41_row([Cell::current(), Cell::pending("no two-RTX card")]);
        matrix.rows[0].cells[0].report = Some(old.dir.clone());
        assert_eq!(cards(&select(&[old.clone(), newer.clone()], &matrix).unwrap()[0])[0], Some("old-min"));
        assert!(select(&[newer], &matrix).is_err());
        matrix.rows[0].cells[0].report = Some("benchmarks/deepseek_v41/wrong-gpu".into());
        let wrong = marked("wrong-gpu", 2, None);
        assert!(select(&[old, wrong], &matrix).is_err());
    }

    #[test]
    fn no_fit_cards_stay_in_the_index_and_never_fill_a_cell() {
        let mut rejection = marked("no-fit-5090", 1, Some(("hardware.class", "5090")));
        rejection.report.status = crate::report::RunStatus::Failed;
        rejection.report.baseline = None;
        marker(&mut rejection, "qualification.no-fit", "rtx0 weights < layout | over budget");
        let matrix = v41_row([Cell::current(), Cell::current()]);
        assert!(select(&[rejection.clone()], &matrix).is_err());
        let card = crate::render::card::card_svg(&rejection.report);
        assert!(card.contains("Doesn&#39;t fit"));
        assert!(!card.contains("tps"));
        let report = crate::render::report::report_svg(&rejection.report);
        assert!(report.contains("Doesn&#39;t fit"));
        assert!(!crate::render::report::shown(&rejection.report).contains(&"baseline".into()));
        assert!(index(&[rejection.clone()]).contains("no-fit-5090/report.svg"));
        // A failed run with neither a measurement nor the planner's reason fills no cell.
        let mut unmarked = rejection;
        unmarked.report.server.configuration.settings.retain(|s| s.name != "qualification.no-fit");
        assert!(select(&[unmarked], &matrix).is_err());
    }

    #[test]
    fn a_retired_checkpoint_leaves_the_matrix_but_not_the_index() {
        // A qualified replacement retires a checkpoint by dropping it from the
        // matrix; its reports stay under benchmarks/ and in the index.
        let mut old = crate::sample::report(false);
        old.server.family = Some("mimo_v2".into());
        old.server.configuration.snapshot = None;
        old.server.model = "XiaomiMiMo/MiMo-V2-Flash".into();
        let mut replacement = old.clone();
        replacement.server.model = "XiaomiMiMo/MiMo-V2.6-Flash-MOPD".into();
        let placed = vec![
            Placed { dir: "benchmarks/mimo_v2/new".into(), report: replacement },
            Placed { dir: "benchmarks/mimo_v2/old".into(), report: old },
            Placed { dir: "benchmarks/qwen4/other".into(), report: {
                let mut other = crate::sample::report(false);
                other.server.family = Some("qwen4".into());
                other
            } },
        ];
        let matrix = Matrix { rows: vec![MatrixRow::new("mimo_v2", "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
            [Cell::current(), Cell::pending("no two-RTX card")])], ..Matrix::default() };
        let rows = select(&placed, &matrix).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(!rows.iter().any(|row| row.label.contains("MiMo-V2-Flash")));
        let published: BTreeSet<PathBuf> = placed.iter().map(|p| p.dir.clone()).collect();
        let cards = family_cards(&rows, &published, "mimo_v2");
        assert!(cards.contains("/new/card.svg"));
        assert!(!cards.contains("/old/card.svg"));
        assert!(index(&placed).contains("MiMo-V2-Flash"));
        assert!(index(&placed).contains("MiMo-V2.6-Flash-MOPD"));
        assert!(index(&placed).contains("qwen4"));
    }

    #[test]
    fn matrix_minimum_beats_extra_layout_and_archived_extras_stay_in_the_index() {
        let minimum = labelled(qwen("uuid-min", 1, 2, None), "qwen38-exl3-min");
        let mut extra = labelled(qwen("uuid-extra", 1, 0, None), "qwen38-exl3-nospark-vision");
        extra.report.created = "2026-10-10T00:00:00Z".into();
        let matrix = one_row("qwen4", "org/Qwen3.8-EXL3",
            [Cell::current(), Cell::na("fits one RTX; no two-GPU split")]);
        let reports = vec![extra.clone(), minimum.clone()];
        let rows = select(&reports, &matrix).unwrap();
        assert_eq!(cards(&rows[0])[0], Some("uuid-min"));
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains(&link(&minimum.dir, "card.svg")));
        assert!(!html.contains(&link(&extra.dir, "card.svg")), "an extra layout is not the cell");
        assert!(!html.contains("nospark-vision"), "and it is not a supplementary row either");
        assert!(index(&reports).contains("nospark-vision/report.svg"));
    }

    #[test]
    fn qwen_local_minimum_is_not_displaced_by_legacy_budget_or_other_hardware() {
        let minimum = qwen("minimum", 1, 1, Some("32"));
        let mut real_5090 = qwen("real_5090", 1, 1, Some("31.8"));
        marker(&mut real_5090, "hardware.class", "5090");
        let matrix = one_row("qwen4", "org/Qwen3.8-EXL3",
            [Cell::current(), Cell::na("fits one RTX (no two-GPU split for Qwen)")]);
        let reports = vec![real_5090, minimum.clone(), qwen("maximum", 1, 0, None), qwen("legacy", 1, 4, None)];
        let rows = select(&reports, &matrix).unwrap();
        // No 5090-class report fills the PRO cell; the fewest-Spark PRO layout wins.
        assert_eq!(cards(&rows[0]), vec![Some("maximum"), None]);
        assert!(short_hardware(&minimum.report).contains("32 GiB budget"));
        assert!(crate::render::card::card_svg(&minimum.report).contains("32 GiB budget"));
        let html = results(&reports, &matrix).unwrap();
        assert!(html.contains("benchmarks/qwen4/maximum/card.svg"));
        assert!(html.contains("n/a<br><sub>fits one RTX (no two-GPU split for Qwen)</sub>"), "{html}");
        assert!(!html.contains("benchmarks/qwen4/legacy/card.svg"));
        // A two-GPU card is not a one-RTX cell, whatever the matrix says.
        let matrix = one_row("qwen4", "org/Qwen3.8-EXL3",
            [Cell::na("no one-RTX split for Qwen"), Cell::current()]);
        let reports = vec![qwen("legacy-two", 2, 4, None), qwen("max-two", 2, 0, None)];
        assert_eq!(cards(&select(&reports, &matrix).unwrap()[0]), vec![None, Some("legacy-two")]);
    }

    #[test]
    fn matrix_files_are_validated_before_use() {
        let row = r#"{"family":"glm5","checkpoint":"nvidia/GLM-5.3-NVFP4","1rtx":"current","2rtx":"current"}"#;
        let held = r##"{"family":"glm5","checkpoint":"nvidia/GLM-5.3-NVFP4","1rtx":{"status":"held","reason":"#233: +13% per verify row"},"2rtx":"current"}"##;
        let held_cell = r##""1rtx":{"status":"held","reason":"#233: +13% per verify row"}"##;
        let doc = |cells: &str| format!(r#"{{"schema":"{MATRIX_SCHEMA}","cells":[{cells}]}}"#);
        let error = |text: String| Matrix::parse(&text).unwrap_err().to_string();
        let swap = |to: &str| doc(&held.replace(held_cell, to));
        assert_eq!(Matrix::parse(&doc(row)).unwrap().rows.len(), 1);
        let matrix = Matrix::parse(&doc(held)).unwrap();
        assert_eq!(matrix.rows[0].cells[0].status, Status::Held);
        assert_eq!(matrix.rows[0].cells[0].reason, "#233: +13% per verify row");
        assert_eq!(matrix.rows[0].cells[1].status, Status::Current);
        assert!(Matrix::parse(&doc("")).unwrap().rows.is_empty());
        assert!(error(format!(r#"{{"schema":"cuteafd.bench.matrix/2","cells":[{row}]}}"#)).contains("schema"));
        assert!(error(doc(&format!("{row},{row}"))).contains("twice"));
        assert!(error(format!(r#"{{"schema":"{MATRIX_SCHEMA}","cells":[{row}],"extra":1}}"#)).contains("unknown field"));
        assert!(error(swap(r#""1rtx":"held""#)).contains("renders its reason"));
        assert!(error(swap(r#""1rtx":"maybe""#)).contains("unknown status"));
        assert!(error(swap(r#""1rtx":{"status":"held"}"#)).contains("renders its reason"));
        assert!(error(swap(r#""1rtx":{"status":"held","reason":"   "}"#)).contains("renders its reason"));
        assert!(error(swap(r#""1rtx":{"status":"held","reason":"x","extra":1}"#)).contains("unknown field"));
        assert!(error(swap(r#""1rtx":{"status":"current","reason":"x"}"#)).contains("takes no reason"));
        assert!(error(doc(&held.replace(r#""family":"glm5""#, r#""family":"""#))).contains("family and a checkpoint"));
        assert!(error(doc(&row.replace(r#""2rtx":"current""#, r#""2rtx":"simulated-5090""#))).contains("unknown status"));
        assert!(error(swap(r#""1rtx":{"status":"current","report":"../archive"}"#)).contains("relative"));
        assert!(error(swap(r#""1rtx":{"status":"held","reason":"wait","report":"benchmarks/glm5/run"}"#)).contains("only current"));
        // The retired 5090 column is no longer a matrix key.
        assert!(error(doc(&row.replace(r#""1rtx":"current""#, r#""5090":"current","1rtx":"current""#)))
            .contains("unknown field"));
        // A matrix that is not where the publisher looks is an error, not a default.
        let root = tempfile::tempdir().unwrap();
        assert!(Matrix::load(&root.path().join("absent.json")).is_err());
        assert!(Matrix::load(root.path()).is_err());
    }

    #[test]
    fn retired_schema_and_rendering_are_pinned_and_escaped() {
        let mut p = marked("old", 1, None);
        p.report.profile = "smoke".into();
        p.report.server.build.commit = Some("abc123".into());
        let entry = Retired { name: "old<&".into(), config: "examples/configs/old.config".into(),
            report: p.dir.clone(), release: "v3 dev 2026-10-14 <local>".into(), release_note: "actual <build>".into() };
        let doc = serde_json::json!({"schema": MATRIX_SCHEMA, "cells": [], "retired": [entry]});
        let matrix = Matrix::parse(&doc.to_string()).unwrap();
        let html = results(&[p.clone()], &matrix).unwrap();
        assert!(html.contains("### Retired"));
        assert!(html.contains("Version: the release whose card set includes this card; hover for the exact build."));
        assert!(html.contains("old&lt;&amp;"));
        assert!(html.contains("abc123; actual &lt;build&gt;"));
        assert!(html.contains("v3 dev 2026-10-14 &lt;local&gt;</td>"));
        let mut tagged = doc.clone();
        tagged["retired"][0]["release"] = "v3.0.0-rc5".into();
        let tagged = Matrix::parse(&tagged.to_string()).unwrap();
        assert!(results(&[p.clone()], &tagged).unwrap().contains("v3.0.0-rc5</td>"));
        assert!(html.contains("benchmarks/deepseek_v41/old/card.svg"));
        assert!(!html.contains("<th>5090</th>"));
        let newer = marked("newer", 1, None);
        assert!(results(&[newer], &matrix).unwrap_err().to_string().contains("missing retired report"));
        p.report.profile = "speed".into();
        assert!(results(&[p], &matrix).is_err());
        for (key, bad) in [("report", "../escape"), ("config", "examples/configs/../bad.config"),
            ("release", ""), ("release", " \t"), ("release", "v3\ninvalid"), ("release_note", ""), ("name", "")] {
            let mut invalid = doc.clone();
            invalid["retired"][0][key] = bad.into();
            assert!(Matrix::parse(&invalid.to_string()).is_err(), "{key}");
        }
        let mut duplicate = doc.clone();
        duplicate["retired"].as_array_mut().unwrap().push(doc["retired"][0].clone());
        assert!(Matrix::parse(&duplicate.to_string()).is_err());
        let mut unknown = doc;
        unknown["retired"][0]["typo"] = true.into();
        assert!(Matrix::parse(&unknown.to_string()).is_err());
    }

    /// One MC checkpoint with distinct report pins in the declared view order.
    fn mc_fixture() -> (Vec<Placed>, Value) {
        let mut reports: Vec<_> = ["original", "k8-compact", "k6-compact", "fp8-compact"].into_iter()
            .map(|view| {
                let mut p = marked(view, 2, Some(("core-view", view)));
                p.report.profile = "smoke".into();
                p.report.server.model = "org/MC-<&\"".into();
                p.report.server.configuration.snapshot = None;
                p
            }).collect();
        reports[2].dir = "benchmarks/deepseek_v41/k6<&\"".into();
        let doc = serde_json::json!({"schema": MATRIX_SCHEMA,
            "cells": [{"family": "deepseek_v41", "checkpoint": reports[0].report.server.checkpoint(),
                "1rtx": {"status": "na", "reason": "not measured"},
                "2rtx": {"status": "current", "report": reports[2].dir}}],
            "mc_views": [{"family": "deepseek_v41", "checkpoint": reports[0].report.server.checkpoint(),
                "views": {"original": reports[0].dir, "k8-compact": reports[1].dir,
                    "k6-compact": reports[2].dir, "fp8-compact": reports[3].dir}}],
            "retired": [{"name": "old", "config": "examples/configs/old.config", "report": reports[0].dir,
                "release": "v5.0.0", "release_note": "last release"}]});
        (reports, doc)
    }

    #[test]
    fn mc_views_precede_the_main_table_and_escape_card_links_and_labels() {
        let (reports, doc) = mc_fixture();
        let html = results(&reports, &Matrix::parse(&doc.to_string()).unwrap()).unwrap();
        let (mc, rest) = html.split_once("\n<table>\n<tr><th>Model · quant</th><th>1× RTX</th>").unwrap();
        let (main, retired) = rest.split_once("\n### Retired\n").unwrap();
        assert!(mc.trim_start().starts_with("### Multi-core views\n"));
        assert!(mc.contains("<th>k6-compact</th><th>original</th><th>k8-compact</th><th>fp8-compact</th>"));
        assert!(mc.contains("<b>org/MC-&lt;&amp;&quot;</b>"));
        assert!(mc.contains("alt=\"org/MC-&lt;&amp;&quot; (k6-compact) on "));
        assert!(mc.contains("href=\"benchmarks/deepseek_v41/k6&lt;&amp;&quot;/card.svg\""));
        assert!(mc.contains("src=\"benchmarks/deepseek_v41/k6&lt;&amp;&quot;/card.svg\""));
        assert!(!mc.contains("org/MC-<&"));
        assert_eq!(mc.matches("<img ").count(), 4);
        assert_eq!(main.matches("k6<&\"/card.svg").count(), 2);
        assert!(!main.contains("original/card.svg"));
        assert!(!main.contains("compact/card.svg"));
        assert!(retired.contains("Last card"));
    }

    #[test]
    fn mc_views_reject_missing_or_mislabeled_reports() {
        let (mut reports, doc) = mc_fixture();
        let matrix = Matrix::parse(&doc.to_string()).unwrap();
        let fp8 = reports.pop().unwrap();
        let error = results(&reports, &matrix).unwrap_err().to_string();
        assert!(error.contains("fp8-compact: missing MC report benchmarks/deepseek_v41/fp8-compact"), "{error}");
        reports.push(fp8);
        reports.swap(1, 2);
        let dir = reports[1].dir.clone();
        reports[1].dir = reports[2].dir.clone();
        reports[2].dir = dir;
        let error = results(&reports, &matrix).unwrap_err().to_string();
        assert!(error.contains("k6-compact:") && error.contains("for this checkpoint and view"), "{error}");
    }

    #[test]
    fn mc_views_schema_requires_exact_view_keys_and_distinct_paths_in_the_same_family() {
        let (_, doc) = mc_fixture();
        for bad in ["../escape", "/benchmarks/deepseek_v41/outside", "benchmarks/glm5/different-family",
            "benchmarks/deepseek_v41/nested/report.json", "benchmarks/deepseek_v41/original"] {
            let mut invalid = doc.clone();
            invalid["mc_views"][0]["views"]["k6-compact"] = bad.into();
            assert!(Matrix::parse(&invalid.to_string()).is_err(), "{bad}");
        }
        let mut missing = doc.clone();
        missing["mc_views"][0]["views"].as_object_mut().unwrap().remove("fp8-compact");
        assert!(Matrix::parse(&missing.to_string()).unwrap_err().to_string().contains("missing field"));
        let mut unknown = doc.clone();
        unknown["mc_views"][0]["views"]["bf16"] = "benchmarks/deepseek_v41/unknown".into();
        assert!(Matrix::parse(&unknown.to_string()).unwrap_err().to_string().contains("unknown field"));
        let mut free_form = doc.clone();
        free_form["mc_views"][0]["views"] = "unmeasured".into();
        assert!(Matrix::parse(&free_form.to_string()).is_err());
        let mut duplicate = doc.clone();
        duplicate["mc_views"].as_array_mut().unwrap().push(doc["mc_views"][0].clone());
        assert!(Matrix::parse(&duplicate.to_string()).unwrap_err().to_string().contains("listed twice"));
        let mut different_base = doc.clone();
        different_base["mc_views"][0]["views"]["k6-compact"] = "benchmarks/deepseek_v41/not-the-main-card".into();
        assert!(Matrix::parse(&different_base.to_string()).unwrap_err().to_string().contains("k6-compact must match"));
        let mut pending = doc;
        pending["cells"][0]["2rtx"] = serde_json::json!({"status": "pending", "reason": "not measured"});
        pending["mc_views"][0]["views"]["k6-compact"] = Value::Null;
        let matrix = Matrix::parse(&pending.to_string()).unwrap();
        assert!(mc_view_results(&mc_fixture().0, &matrix).unwrap().contains(">pending</td>"));
    }

    #[test]
    fn mc_views_support_one_rtx_column_base() {
        let mut reports: Vec<_> = ["original", "k8-compact", "k6-compact", "fp8-compact"].into_iter()
            .map(|view| {
                let mut p = marked(view, 1, Some(("core-view", view)));
                p.report.profile = "smoke".into();
                p.report.server.model = "org/MC-1rtx".into();
                p.report.server.configuration.snapshot = None;
                p
            }).collect();
        let mut doc = serde_json::json!({"schema": MATRIX_SCHEMA,
            "cells": [{"family": "deepseek_v41", "checkpoint": "org/MC-1rtx",
                "1rtx": {"status": "current", "report": reports[2].dir},
                "2rtx": {"status": "pending", "reason": "not measured"}}],
            "mc_views": [{"family": "deepseek_v41", "checkpoint": "org/MC-1rtx", "column": "1rtx",
                "views": {"original": reports[0].dir, "k8-compact": reports[1].dir,
                    "k6-compact": reports[2].dir, "fp8-compact": reports[3].dir}}]});
        let html = results(&reports, &Matrix::parse(&doc.to_string()).unwrap()).unwrap();
        assert!(html.contains("<b>org/MC-1rtx</b><br><sub>1× RTX"), "{html}");
        // A 2-RTX report is rejected for a 1rtx mc_views base.
        let gpu = reports[0].report.server.hardware.gpus[0].clone();
        reports[0].report.server.hardware.gpus.push(gpu);
        assert!(results(&reports, &Matrix::parse(&doc.to_string()).unwrap()).unwrap_err()
            .to_string().contains("measured 1× RTX"));
        // Pending 1rtx mc_views renders "1× RTX" when no views are measured yet.
        doc["cells"][0]["1rtx"] = serde_json::json!({"status": "pending", "reason": "not measured"});
        doc["mc_views"][0]["views"] = serde_json::json!({"original": null, "k8-compact": null, "k6-compact": null, "fp8-compact": null});
        let pending_html = results(&[], &Matrix::parse(&doc.to_string()).unwrap()).unwrap();
        assert!(pending_html.contains("<b>org/MC-1rtx</b><br><sub>1× RTX</sub>"), "{pending_html}");
    }

    #[test]
    fn empty_mc_views_and_supplemental_omit_their_sections_while_nonempty_supplemental_renders() {
        let mut main = marked("hy4-min", 1, None);
        main.dir = PathBuf::from("benchmarks/hy4_flash/hy4-min");
        main.report.server.family = Some("hy4_flash".into());
        main.report.server.model = "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC".into();
        main.report.server.configuration.snapshot = None;
        main.report.server.hardware.sparks.clear();
        let mut supp = marked("hy4-1spark", 1, None);
        supp.dir = PathBuf::from("benchmarks/hy4_flash/hy4-1spark");
        supp.report.server.family = Some("hy4_flash".into());
        supp.report.server.model = "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC".into();
        supp.report.server.configuration.snapshot = None;
        supp.report.server.hardware.sparks.truncate(1);

        for doc in [
            serde_json::json!({
                "schema": MATRIX_SCHEMA,
                "cells": [{"family": "hy4_flash", "checkpoint": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                    "1rtx": {"status": "current", "report": main.dir},
                    "2rtx": {"status": "na", "reason": "not measured"}}],
                "mc_views": [],
                "supplemental": [],
            }),
            serde_json::json!({
                "schema": MATRIX_SCHEMA,
                "cells": [{"family": "hy4_flash", "checkpoint": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                    "1rtx": {"status": "current", "report": main.dir},
                    "2rtx": {"status": "na", "reason": "not measured"}}],
            }),
        ] {
            let matrix = Matrix::parse(&doc.to_string()).unwrap();
            assert!(matrix.mc_views.is_empty());
            assert!(matrix.supplemental.is_empty());
            let html = results(&[main.clone()], &matrix).unwrap();
            assert!(html.starts_with("<table>\n<tr><th>Model · quant</th><th>1× RTX</th>"), "{html}");
            assert!(!html.contains("### Multi-core views"), "{html}");
            assert!(!html.contains("### Supplemental layouts"), "{html}");
        }

        let with_supp = serde_json::json!({
            "schema": MATRIX_SCHEMA,
            "cells": [{"family": "hy4_flash", "checkpoint": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                "1rtx": {"status": "current", "report": main.dir},
                "2rtx": {"status": "na", "reason": "not measured"}}],
            "mc_views": [],
            "supplemental": [{"family": "hy4_flash", "checkpoint": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                "spark_ranks": 1, "1rtx": {"status": "current", "report": supp.dir}}],
        });
        let html = results(&[main.clone(), supp], &Matrix::parse(&with_supp.to_string()).unwrap()).unwrap();
        assert!(!html.contains("### Multi-core views"), "{html}");
        assert!(html.contains("### Supplemental layouts"), "{html}");
        assert!(html.contains("1× RTX + 1× Spark"), "{html}");
        assert!(html.contains("benchmarks/hy4_flash/hy4-1spark/card.svg"), "{html}");

        // Supplemental comparisons support 0-Spark 1x RTX and 2x RTX comparison checkpoints.
        let with_comp = serde_json::json!({
            "schema": MATRIX_SCHEMA,
            "cells": [{"family": "hy4_flash", "checkpoint": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                "1rtx": {"status": "current", "report": main.dir},
                "2rtx": {"status": "na", "reason": "not measured"}}],
            "mc_views": [],
            "supplemental": [{
                "family": "hy4_flash",
                "checkpoint": "wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4",
                "compare_to": "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                "spark_ranks": 0,
                "1rtx": {"status": "pending", "reason": "v10 1x RTX comparison"}
            }],
        });
        let comp_html = results(&[main], &Matrix::parse(&with_comp.to_string()).unwrap()).unwrap();
        assert!(comp_html.contains("### Supplemental comparisons"), "{comp_html}");
        assert!(comp_html.contains("<td>1× RTX</td>"), "{comp_html}");
        assert!(comp_html.contains("vs wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC"), "{comp_html}");
    }

    #[test]
    fn supplemental_comparisons_validate_baseline_column_and_match_two_rtx_reports() {
        let base_checkpoint = "wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw";
        let comp_checkpoint = "wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw";

        // Reject a comparison when the baseline's cell in the selected column is `na`,
        // while permitting `pending` so release rosters can be staged before measurements.
        let doc = |one_rtx: Value, two_rtx: Value, supp_col: &str, spark_ranks: usize, supp_cell: Value| {
            let mut supp = serde_json::json!({
                "family": "glm54",
                "checkpoint": comp_checkpoint,
                "compare_to": base_checkpoint,
                "spark_ranks": spark_ranks,
            });
            supp.as_object_mut().unwrap().insert(supp_col.into(), supp_cell);
            serde_json::json!({
                "schema": MATRIX_SCHEMA,
                "cells": [{
                    "family": "glm54",
                    "checkpoint": base_checkpoint,
                    "1rtx": one_rtx,
                    "2rtx": two_rtx,
                }],
                "supplemental": [supp],
            })
        };
        let na = || serde_json::json!({"status": "na", "reason": "not applicable"});
        let pending = || serde_json::json!({"status": "pending", "reason": "v10 pending"});

        // 2x RTX comparison against a baseline with `2rtx: na` is rejected; `1rtx: pending` passes.
        assert!(Matrix::parse(&doc(pending(), na(), "2rtx", 4, pending()).to_string())
            .unwrap_err().to_string().contains("invalid or duplicate supplemental layout"));
        assert!(Matrix::parse(&doc(pending(), na(), "1rtx", 0, pending()).to_string()).is_ok());

        // 1x RTX comparison against a baseline with `1rtx: na` is rejected; `2rtx: pending` passes.
        assert!(Matrix::parse(&doc(na(), pending(), "1rtx", 0, pending()).to_string())
            .unwrap_err().to_string().contains("invalid or duplicate supplemental layout"));
        let pending_2rtx = Matrix::parse(&doc(na(), pending(), "2rtx", 4, pending()).to_string()).unwrap();
        let pending_html = results(&[], &pending_2rtx).unwrap();
        assert!(pending_html.contains("### Supplemental comparisons"), "{pending_html}");
        assert!(pending_html.contains("<td>2× RTX + 4× Sparks</td>"), "{pending_html}");
        assert!(pending_html.contains("vs wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw"), "{pending_html}");

        // A pinned `current` 2x RTX supplemental comparison renders its card cleanly,
        // and a 1x RTX report at the exact same pinned path is rejected.
        let mut comp_2rtx = marked("glm54-2bpw-max", 2, None);
        comp_2rtx.dir = PathBuf::from("benchmarks/glm54/glm54-2bpw-max");
        comp_2rtx.report.server.family = Some("glm54".into());
        comp_2rtx.report.server.model = comp_checkpoint.into();
        comp_2rtx.report.server.configuration.snapshot = None;
        assert_eq!(comp_2rtx.report.server.hardware.used_gpus(), 2);
        assert_eq!(comp_2rtx.report.server.hardware.sparks.len(), 4);

        let pinned_2rtx = Matrix::parse(&doc(
            na(),
            pending(),
            "2rtx",
            4,
            serde_json::json!({"status": "current", "report": comp_2rtx.dir}),
        ).to_string()).unwrap();
        let html = results(&[comp_2rtx.clone()], &pinned_2rtx).unwrap();
        assert!(html.contains("### Supplemental comparisons"), "{html}");
        assert!(html.contains("<td>2× RTX + 4× Sparks</td>"), "{html}");
        assert!(html.contains("benchmarks/glm54/glm54-2bpw-max/card.svg"), "{html}");
        assert!(html.contains("vs wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw"), "{html}");

        let mut wrong_1rtx = comp_2rtx;
        wrong_1rtx.report.server.hardware.gpus.truncate(1);
        assert_eq!(wrong_1rtx.report.server.hardware.used_gpus(), 1);
        let err = results(&[wrong_1rtx], &pinned_2rtx).unwrap_err().to_string();
        assert!(err.contains("no measured report for the supplemental layout"), "{err}");
    }

    #[test]
    fn supplemental_layout_without_compare_to_rejects_na_and_accepts_pending_one_rtx_target() {
        let checkpoint = "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC";
        let doc = |one_rtx: Value| {
            serde_json::json!({
                "schema": MATRIX_SCHEMA,
                "cells": [{
                    "family": "hy4_flash",
                    "checkpoint": checkpoint,
                    "1rtx": one_rtx,
                    "2rtx": {"status": "na", "reason": "not applicable"},
                }],
                "supplemental": [{
                    "family": "hy4_flash",
                    "checkpoint": checkpoint,
                    "spark_ranks": 1,
                    "1rtx": {"status": "pending", "reason": "v10 1x RTX + 1x Spark"},
                }],
            })
        };

        let err = Matrix::parse(
            &doc(serde_json::json!({"status": "na", "reason": "not applicable"})).to_string(),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            err,
            format!("invalid or duplicate supplemental layout: hy4_flash/{checkpoint}, 1× RTX + 1 Sparks")
        );

        let parsed = Matrix::parse(
            &doc(serde_json::json!({"status": "pending", "reason": "v10 pending"})).to_string(),
        )
        .unwrap();
        assert_eq!(parsed.supplemental.len(), 1);
        assert!(parsed.supplemental[0].compare_to.is_none());
        let html = results(&[], &parsed).unwrap();
        assert!(html.contains("### Supplemental layouts"), "{html}");
        assert!(html.contains("1× RTX + 1× Spark"), "{html}");
    }

    #[test]
    fn retired_rtx_vs_spark_matrix_field_is_rejected() {
        let doc = serde_json::json!({
            "schema": MATRIX_SCHEMA,
            "cells": [],
            "rtx_vs_spark": [],
        });
        assert!(Matrix::parse(&doc.to_string()).unwrap_err().to_string().contains("unknown field"));
    }

    #[test]
    fn current_exports_dry_render_matches_the_published_results() {
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        let matrix = Matrix::load(&root.join(MATRIX_FILE)).unwrap();
        let old: crate::smoke::Matrix = serde_json::from_str(&std::fs::read_to_string(
            root.join("scripts/bench/release-smoke-v4.json")).unwrap()).unwrap();
        // When every published current cell is explicitly pinned (the release
        // matrix invariant), load only the pinned reports rather than parsing
        // hundreds of superseded historical archives. If an unpinned current
        // cell is introduced, fall back to a full scan.
        let all_pinned = matrix.rows.iter().all(|row| row.cells.iter().all(|cell|
            cell.status != Status::Current || cell.report.is_some()));
        let placed = if all_pinned {
            let mut dirs: BTreeSet<PathBuf> = BTreeSet::new();
            for row in &matrix.rows {
                for cell in &row.cells {
                    if let Some(dir) = &cell.report { dirs.insert(dir.clone()); }
                }
            }
            for entry in &matrix.mc_views {
                for (_, path) in entry.views.ordered() {
                    if let Some(dir) = path { dirs.insert(dir.to_path_buf()); }
                }
            }
            for entry in &matrix.supplemental {
                if let Some(dir) = &entry.cell.report { dirs.insert(dir.clone()); }
            }
            for entry in &matrix.retired { dirs.insert(entry.report.clone()); }
            for entry in &old.retired {
                if matches!(entry.name.as_str(), "ml4-exl3-min" | "ml4-exl3-max") {
                    dirs.insert(entry.report.clone());
                }
            }
            let mut placed: Vec<Placed> = dirs.into_iter().map(|dir| {
                let path = root.join(&dir).join("report.json");
                let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let mut report: Report = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                crate::quality::reconcile(&mut report);
                Placed { dir, report }
            }).collect();
            placed.sort_by(|a, b| b.report.created.cmp(&a.report.created).then(a.dir.cmp(&b.dir)));
            placed
        } else {
            scan(&root).unwrap()
        };
        let rendered = results(&placed, &matrix).unwrap();
        let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
        let existing = readme.split_once(RESULTS_BEGIN).unwrap().1.split_once(RESULTS_END).unwrap().0.trim();
        assert_eq!(rendered.trim(), existing);
        // Assert the matrix's resolved statuses and family-specific pending
        // rows against the same scan, rather than rereading every card twice.
        let rows = select(&placed, &matrix).unwrap();
        assert_eq!(rows.len(), matrix.rows.len());
        for (row, source) in rows.iter().zip(&matrix.rows) {
            for (cell, expected) in row.cells.iter().zip(&source.cells) {
                match (cell, expected) {
                    (Resolved::Card(_), Cell { status: Status::Current, .. }) => {},
                    (Resolved::Pending(reason), Cell { status: Status::Pending, reason: expected, .. })
                    | (Resolved::Held(reason), Cell { status: Status::Held, reason: expected, .. })
                    | (Resolved::Na(reason), Cell { status: Status::Na, reason: expected, .. }) => {
                        assert_eq!(reason, expected);
                        assert!(!reason.is_empty());
                    },
                    _ => panic!("matrix status changed during resolution"),
                }
            }
            if !row.cells.iter().any(|cell| matches!(cell, Resolved::Card(_))) {
                assert_eq!(row.label, source.checkpoint);
            }
        }
        assert_eq!(family_title("lfm3"), "LFM3");
        assert!(FAMILIES.contains(&"lfm3"));
        assert!(root.join("docs/models/lfm3.md").is_file());
        assert!(rendered.contains("<a href=\"docs/models/lfm3.md\"><b>LFM3</b></a><br><sub>LiquidAI/LFM3-1.7B-NVFP4</sub>"));
        assert_eq!(family_title("ergo"), "Ergo");
        assert!(FAMILIES.contains(&"ergo"));
        assert!(root.join("docs/models/ergo.md").is_file());
        assert!(rendered.contains("<a href=\"docs/models/ergo.md\"><b>Ergo</b></a><br><sub>wrldsuksgo2mars/Ergo-EXL3-K4-MC</sub>"),
            "Ergo EXL3-K4-MC row missing");
        assert!(!rendered.split_once("\n### Retired").unwrap().0.contains("<sub>Amazon-FMR/Ergo</sub>"),
            "retired Ergo MXFP4 must not appear in active main table");
        assert!(matrix.mc_views.is_empty());
        assert_eq!(matrix.supplemental.len(), 5);
        assert!(rendered.starts_with("<table>\n<tr><th>Model · quant</th><th>1× RTX</th>"));
        assert!(!rendered.contains("### Multi-core views"));
        assert!(rendered.contains("### Supplemental comparisons"));
        assert!(!rendered.contains("### Supplemental layouts"));
        assert!(!rendered.contains("### RTX vs Spark expert comparison"));
        let retired = rendered.split_once("\n### Retired").unwrap().1;
        assert_eq!(retired.matches("<tr><td>").count(), matrix.retired.len());
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
        let version = |s: &str| -> Option<Vec<String>> {
            let parts = s.strip_prefix('v')?.split('.').collect::<Vec<_>>();
            (parts.len() == 3 && parts.iter().all(|part| digits(part)))
                .then(|| parts.into_iter().map(str::to_owned).collect())
        };
        let tags_out = std::process::Command::new("git").arg("-C").arg(&root)
            .args(["for-each-ref", "--format=%(refname:lstrip=2)\t%(*objectname)\t%(objectname)", "refs/tags"])
            .output().unwrap();
        assert!(tags_out.status.success(), "git for-each-ref failed");
        let tag_commits: BTreeMap<String, String> = String::from_utf8(tags_out.stdout).unwrap().lines()
            .filter_map(|line| {
                let mut parts = line.split('\t');
                let name = parts.next()?.to_owned();
                let peeled = parts.next()?;
                let direct = parts.next()?;
                let commit = if !peeled.is_empty() { peeled } else { direct };
                Some((name, commit.to_owned()))
            }).collect();
        for entry in &matrix.retired {
            let report = &placed.iter().find(|p| p.dir == entry.report).unwrap().report;
            let row = retired.lines().find(|line| line.contains(&format!("href=\"{}\"", link(&entry.report, "card.svg")))).unwrap();
            assert!(row.contains(&format!(">{}</td>", crate::render::svg::escape(&entry.release))));
            let provenance = format!("build {}; commit {};", report.server.build.label(),
                report.server.build.commit.as_deref().unwrap());
            assert!(row.contains(&format!("title=\"{}", crate::render::svg::escape(&provenance))));
            if let Some(final_version) = version(&entry.release) {
                let build = report.server.build.release.as_deref().unwrap();
                let build_version = version(build.split_once("-rc").map_or(build, |(base, _)| base)).unwrap();
                assert_eq!(&final_version[..2], &build_version[..2]);
                let commit = tag_commits.get(&entry.release)
                    .unwrap_or_else(|| panic!("{} must be a shipped tag", entry.release));
                assert!(Some(commit.as_str()) == report.server.build.commit.as_deref()
                    || build.strip_prefix(&format!("{}-rc", entry.release))
                        .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|c| c.is_ascii_digit())),
                    "{} must belong to {}", entry.name, entry.release);
            } else {
                let (major, date) = entry.release.split_once(" dev ").unwrap();
                assert!(major.strip_prefix('v').is_some_and(digits));
                let date_parts = date.split('-').collect::<Vec<_>>();
                assert_eq!(date_parts.iter().map(|part| part.len()).collect::<Vec<_>>(), [4, 2, 2]);
                assert!(date_parts.iter().all(|part| digits(part)));
                assert!(report.server.build.release.is_none());
                assert_eq!(date, &report.created[..10]);
            }
        }
        let current: crate::smoke::Matrix = serde_json::from_str(&std::fs::read_to_string(
            root.join("scripts/bench/release-smoke-v7.json")).unwrap()).unwrap();
        let pins = |entries: &[Retired]| entries.iter()
            .map(|entry| (entry.name.clone(), entry.report.clone())).collect::<BTreeMap<_, _>>();
        let archived_ml4: Vec<_> = old.retired.iter().filter(|entry|
            matches!(entry.name.as_str(), "ml4-exl3-min" | "ml4-exl3-max")).collect();
        assert_eq!(archived_ml4.len(), 2);
        for entry in archived_ml4 {
            assert_eq!(entry.release, "v5.0.0-rc1");
            assert!(placed.iter().any(|p| p.dir == entry.report));
        }
        let old_pins: BTreeMap<_, _> = pins(&old.retired).into_iter().filter(|(name, _)|
            !matches!(name.as_str(), "ml4-exl3-min" | "ml4-exl3-max")).collect();
        let current_pins = pins(&current.retired);
        let published_pins = pins(&matrix.retired);
        for (name, report) in &current_pins { assert_eq!(published_pins.get(name), Some(report)); }
        let v9_retirements = published_pins.keys().filter(|name| !current_pins.contains_key(*name))
            .map(String::as_str).collect::<BTreeSet<_>>();
        assert_eq!(v9_retirements, BTreeSet::from([
            "kimi-k3-max", "glmf-mc-k8-compact-min", "glmf-mc-k8-compact-max",
            "glmf-k325-mc-k8-compact-min", "glmf-k325-mc-k8-compact-max",
            "v41-flash-strided-min", "v41-flash-strided-max",
            "glmf-mc-fitq-k8-compact-min", "glmf-mc-fitq-k8-compact-max",
            "glm53-flash-fitqp-k4-mc-min", "glm53-flash-fitqp-k4-mc-max",
            "qwen4-35b-a3b-fitqp-k4-mc-min", "qwen4-35b-a3b-fitqp-k4-mc-max",
            "kimi-k31-exlr8-k1p5-max", "kimi-k31-mc-exlr8-k1p5-min", "kimi-k31-mc-exlr8-k1p5-max",
            "hy4-flash-exl3-k4-mc-min", "hy4-flash-exl3-k4-mc-k6-max",
            "hy4-flash-exl3-k4-mc-1rtx-1spark", "hy4-flash-exl3-k4-mc-1rtx-4spark",
            "hy4-flash-exl3-k4-mc-k8-max", "hy4-flash-exl3-k4-mc-max", "hy4-flash-exl3-k4-mc-fp8-max",
            "ml4-exl3-min", "ml4-exl3-max",
            // v10 retirements (#1625).
            "v41-flash-1214-exl3-min",
            "glmf-mc-mul1-k6-min", "glmf-mc-mul1-k6-max",
            "ergo-mxfp4-min", "ergo-mxfp4-max",
        ]));
        for (name, report) in &old_pins { assert_eq!(published_pins.get(name), Some(report)); }
        let additions = published_pins.keys().filter(|name| !old_pins.contains_key(*name))
            .map(String::as_str).collect::<BTreeSet<_>>();
        assert_eq!(additions, BTreeSet::from(["v41-flash-reference-tp4", "glm53f-exl3-5090",
            "v4-flash-reference-tp4", "glm53-exlr8-a8-max", "qwen38-27b-bf16-min-nospec",
            "qwen38-27b-fp8-min-nospec", "glm53-exl3-min", "glm53-exl3-max",
            "glm53-exl3-k6core-min", "glm53-exl3-k6core-max", "step5-exl3-k6core-min",
            "step5-exl3-k6core-max", "muse-spark-exl3-min", "muse-spark-exl3-max",
            "glm53f-exl3-k6-5090", "glm53f-exl3-k6-min", "glm53f-exl3-k6-max",
            // v6 retirements: the cells the v6 set replaces. The 5090 column retires
            // without entries: those cards share a live min/max recipe's config.
            "kimi-k3-min", "glm53-exlr8-max", "glmf-exlr8-k4-min",
            "glm53f-exl3-min", "glm53f-exl3-max",
            // v7 retirements.
            "v41-flash-min", "v41-flash-max", "v4-flash-min", "glm53-exlr8-min", "glmf-exlr8-k4-max",
            "inkling2-nvfp4-min", "inkling2-mxfp8-max", "qwen35-9b-bf16-min", "qwen38-27b-bf16-min", "qwen38-27b-fp8-min",
            // v9 retirements.
            "kimi-k3-max", "glmf-mc-k8-compact-min", "glmf-mc-k8-compact-max",
            "glmf-k325-mc-k8-compact-min", "glmf-k325-mc-k8-compact-max",
            "v41-flash-strided-min", "v41-flash-strided-max",
            "glmf-mc-fitq-k8-compact-min", "glmf-mc-fitq-k8-compact-max",
            "glm53-flash-fitqp-k4-mc-min", "glm53-flash-fitqp-k4-mc-max",
            "qwen4-35b-a3b-fitqp-k4-mc-min", "qwen4-35b-a3b-fitqp-k4-mc-max",
            "kimi-k31-exlr8-k1p5-max", "kimi-k31-mc-exlr8-k1p5-min", "kimi-k31-mc-exlr8-k1p5-max",
            "hy4-flash-exl3-k4-mc-min", "hy4-flash-exl3-k4-mc-k6-max",
            "hy4-flash-exl3-k4-mc-1rtx-1spark", "hy4-flash-exl3-k4-mc-1rtx-4spark",
            "hy4-flash-exl3-k4-mc-k8-max", "hy4-flash-exl3-k4-mc-max", "hy4-flash-exl3-k4-mc-fp8-max",
            "ml4-exl3-min", "ml4-exl3-max",
            // v10 retirements (#1625).
            "v41-flash-1214-exl3-min",
            "glmf-mc-mul1-k6-min", "glmf-mc-mul1-k6-max",
            "ergo-mxfp4-min", "ergo-mxfp4-max"]));
    }

    /// Writes `benchmarks/current-matrix.json` from rows: the real file, re-parsed by the real loader.
    fn write_matrix(root: &Path, rows: &[MatrixRow]) -> PathBuf {
        let path = root.join(MATRIX_FILE);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let raw = |cell: &Cell| match cell.status {
            Status::Current => serde_json::json!({"status": "current", "report": cell.report}),
            status => serde_json::json!({"status": match status {
                Status::Held => "held", Status::Pending => "pending", _ => "na" }, "reason": cell.reason}),
        };
        let cells: Vec<_> = rows.iter().map(|row| serde_json::json!({
            "family": row.family, "checkpoint": row.checkpoint,
            "1rtx": raw(&row.cells[0]), "2rtx": raw(&row.cells[1]),
        })).collect();
        std::fs::write(&path, serde_json::to_string_pretty(&serde_json::json!({
            "schema": MATRIX_SCHEMA, "cells": cells })).unwrap()).unwrap();
        path
    }

    #[test]
    fn fractional_budget_and_simulation_labels() {
        let mut p = marked("sim5090", 1, Some(("simulated", "5090")));
        p.report.server.hardware.gpus[0].sm_count = Some(188);
        p.report.server.configuration.settings.push(crate::report::Setting {
            name: "coordinator-gpu-budget-gib".into(), value: Some("31.8".into()),
            default: None, source: "cli".into(),
        });
        assert_eq!(coordinator_budget(&p.report), Some(31.8));
        assert!(short_hardware(&p.report).starts_with("simulated 5090"));
        assert!(p.report.server.hardware_line().contains("RTX PRO 6000 (188 SMs) capped at 31.8 GiB"));
        assert!(crate::render::card::card_svg(&p.report).contains("simulated 5090"));
        p.report.server.configuration.settings.last_mut().unwrap().value = Some("NaN".into());
        assert_eq!(coordinator_budget(&p.report), None);
        // Current servers record the memory policy's cap in bytes; it wins over
        // the name published reports from before the policy carry.
        p.report.server.configuration.settings.push(crate::report::Setting {
            name: "gpu-memory-cap".into(), value: Some((32u64 << 30).to_string()),
            default: None, source: "cli".into(),
        });
        assert_eq!(coordinator_budget(&p.report), Some(32.0));
        assert!(p.report.server.hardware_line().contains("capped at 32 GiB"), "{}", p.report.server.hardware_line());
    }

    #[test]
    fn release_candidates_share_card_identity_and_newest_wins() {
        let old = labelled(marked("older", 1, None), "model-min");
        let mut rc2 = labelled(marked("rc2", 1, None), "model-min-rc2");
        rc2.report.created = "2026-10-10T00:00:00Z".into();
        let mut rc3 = labelled(marked("rc3", 1, None), "model-min-rc3");
        rc3.report.created = "2026-10-11T00:00:00Z".into();
        assert_eq!(reference_layout(&rc3), Some(1));
        assert_eq!(without_release_candidate("model-max-rc3"), "model-max");
        assert_eq!(without_release_candidate("model-min-rcfoo"), "model-min-rcfoo");
        let matches = without_release_candidate(rc3.dir.file_name().unwrap().to_str().unwrap());
        assert_eq!(matches, without_release_candidate(rc2.dir.file_name().unwrap().to_str().unwrap()));
        let placed = [old, rc2, rc3];
        let rows = select(&placed, &v41_row(v41())).unwrap();
        assert_eq!(cards(&rows[0])[0], Some("rc3"));
    }

    #[test]
    fn publication_caveats_are_escaped_report_data_for_fit_and_no_fit() {
        let mut p = marked("with-note-min", 1, None);
        // A card that failed its gates under the rule in force now keeps the
        // verdict; the note only supplies the prose around it.
        let baseline = p.report.baseline.as_mut().unwrap();
        baseline.quality.checks.iter_mut().find(|c| c.id == "fidelity").unwrap().status = crate::report::CheckStatus::Fail;
        baseline.quality.settle();
        let setting = |name: &str, value: &str| crate::report::Setting {
            name: name.into(), value: Some(value.into()), source: "publication".into(), ..Default::default()
        };
        p.report.server.configuration.settings.extend([
            setting("qualification.caveat", "FAIL: not recommended. KL > 0.06. With vision: "),
            setting("qualification.caveat-link", "benchmarks/qwen4/vision/report.svg"),
            setting("qualification.caveat-link-label", "vision <on>"),
        ]);
        assert_eq!(caveat(&p), "<br><sub><b>FAIL: not recommended.</b> KL &gt; 0.06. With vision: <a href=\"benchmarks/qwen4/vision/report.svg\">vision &lt;on&gt;</a>.</sub>");
        assert!(results(&[p.clone()], &v41_row(v41())).unwrap().contains(&caveat(&p)));
        p.report.server.configuration.settings.iter_mut().find(|s| s.name == "qualification.caveat-link").unwrap().value = Some("javascript:bad".into());
        assert!(!caveat(&p).contains("href="));
        p.report.baseline = None;
        p.report.status = crate::report::RunStatus::Failed;
        marker(&mut p, "qualification.no-fit", "over budget");
        marker(&mut p, "hardware.class", "5090");
        // A planner rejection is an index entry only: publication never publishes
        // a no-fit card as a table cell.
        assert!(!accepted(&p.report));
        assert!(crate::render::card::card_svg(&p.report).contains("Doesn&#39;t fit"));
        // A panel a later policy reclassifies: the same note, quality that now
        // passes, so the caption drops the verdict sentence and keeps its prose.
        let mut ok = marked("reclassified-min", 1, None);
        ok.report.server.configuration.settings.push(
            setting("qualification.caveat", "FAIL: not recommended. KL 0.039, inside the calibrated quant's band."));
        let reclassified = caveat(&ok);
        assert!(reclassified.contains("KL 0.039, inside the calibrated quant&#39;s band."), "{reclassified}");
        assert!(!reclassified.contains("FAIL"), "{reclassified}");
    }

    /// Every file under `dir`, by name: what a repeat publish must leave alone.
    fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(dir).unwrap().map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name().to_string_lossy().into_owned(), std::fs::read(entry.path()).unwrap())
        }).collect()
    }

    /// A repository holding one published Qwen NVFP4 max run, with the images
    /// the rule in force at publication rendered: the failure the renderer used
    /// to bake in, and `failing` (a check id, or `""`) left failing beside it.
    /// Returns the run's directory and the file names the run placed.
    fn published_qwen_repo(root: &Path, algo: &str, failing: &str, with_pngs: bool) -> (PathBuf, Vec<String>) {
        let report = crate::sample::qwen_nvfp4_max(&root.join("hub"), algo, failing);
        let dir = root.join("benchmarks/qwen4/2026-10-14-smoke-qwen38-nvfp4-max");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("report.json"), serde_json::to_string_pretty(&report).unwrap()).unwrap();
        let card = crate::render::card::card_svg(&report);
        let full = crate::render::report::report_svg(&report);
        assert!(card.contains("QUALITY GATE FAILED"), "the fixture card is the stale one");
        let mut placed = Vec::new();
        for (name, svg) in [("card.svg", &card), ("report.svg", &full)] {
            std::fs::write(dir.join(name), svg).unwrap();
            placed.push(name.to_string());
        }
        // The rasterized exports carry the same verdict as the SVG, and are the
        // files a re-render must not leave stale.
        if with_pngs {
            type RasterCache = BTreeMap<(String, String), (Vec<u8>, Vec<u8>)>;
            static PNGS_BY_SVG: std::sync::OnceLock<std::sync::Mutex<RasterCache>> = std::sync::OnceLock::new();
            let (card_png, report_png) = if failing.is_empty() {
                // Cache the exact renderer inputs, not a presumed shared
                // quantization label or verdict. Different SVGs rasterize anew.
                let mut cache = PNGS_BY_SVG.get_or_init(Default::default).lock().unwrap();
                cache.entry((card.clone(), full.clone())).or_insert_with(|| (
                    crate::render::png::png(&card, 1.0).unwrap(),
                    crate::render::png::png(&full, 1.0).unwrap(),
                )).clone()
            } else {
                (crate::render::png::png(&card, 1.0).unwrap(), crate::render::png::png(&full, 1.0).unwrap())
            };
            for (name, bytes) in [("card.png", card_png), ("report.png", report_png)] {
                std::fs::write(dir.join(name), bytes).unwrap();
                placed.push(name.to_string());
            }
        }
        std::fs::write(dir.join("panel-baseline.svg"),
            crate::render::report::panel_svg(&report, "baseline")).unwrap();
        placed.push("panel-baseline.svg".into());
        std::fs::write(root.join("README.md"), format!("# x\n\n{RESULTS_BEGIN}\n{RESULTS_END}\n")).unwrap();
        placed.push("report.json".into());
        (dir, placed)
    }

    /// The matrix for `published_qwen_repo`: its one run uses one RTX.
    fn qwen_matrix(root: &Path) -> PathBuf {
        write_matrix(root, &[MatrixRow::new("qwen4", "nvidia/Qwen3.8-Flash-Next-NVFP4",
            [Cell::current(), Cell::pending("no two-RTX card")])])
    }

    #[test]
    fn a_calibrated_nvfp4_card_publishes_as_informational_not_as_the_stored_failure() {
        let root = tempfile::tempdir().unwrap();
        let (dir, placed) = published_qwen_repo(root.path(), "NVFP4", "", true);
        let fixture = tree(&dir);
        let (readme, _, count) = publish(root.path(), &[], &qwen_matrix(root.path())).unwrap();
        assert_eq!(count, 1);
        // The card image is re-rendered from report.json: the measured numbers
        // stay, the verdict the rule in force now reaches replaces the stored one.
        let card = std::fs::read_to_string(dir.join("card.svg")).unwrap();
        assert!(card.contains("top-1 93.7% (info: calibrated W4A4)"), "{card}");
        assert!(!card.contains("QUALITY GATE FAILED"), "{card}");
        assert!(!card.contains("✗ KL 0.039"), "the failed mark is gone: {card}");
        let panel = std::fs::read_to_string(dir.join("panel-baseline.svg")).unwrap();
        assert!(!panel.contains("FIDELITY FAILURE"), "{panel}");
        let report = std::fs::read_to_string(dir.join("report.svg")).unwrap();
        assert!(!report.contains("QUALITY GATE FAILED"), "{report}");
        // Publishing sets the verdict once and slims the data: the stored failure
        // becomes the calibrated W4A4 info status, the measured numbers stay.
        let stored: Value = serde_json::from_slice(&fixture["report.json"]).unwrap();
        let written: Value = serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
        let fidelity = |r: &Value| r["baseline"]["quality"]["checks"].as_array().unwrap().iter()
            .find(|c| c["id"] == "fidelity").unwrap().clone();
        assert_eq!(fidelity(&written)["status"], "info");
        assert_eq!(fidelity(&written)["note"], crate::quality::CALIBRATED_W4A4);
        assert_eq!(fidelity(&written)["metrics"]["kl"], fidelity(&stored)["metrics"]["kl"]);
        assert_eq!(written["baseline"]["card"], stored["baseline"]["card"]);
        assert_ne!(std::fs::read(dir.join("card.png")).unwrap(), fixture["card.png"],
            "the stale card PNG was kept");
        // The caption under its image follows: no stored failure is republished.
        let published = std::fs::read_to_string(&readme).unwrap();
        assert!(!published.contains("FAILED"), "{published}");
        assert!(published.contains("<img src=\"benchmarks/qwen4/2026-10-14-smoke-qwen38-nvfp4-max/card.svg\""), "{published}");
        assert!(!published.contains("FAIL: not recommended."), "{published}");
        assert!(!published.contains("FAILED"), "{published}");
        assert!(published.contains("KL &gt; 0.04 on a calibrated quant."), "the note keeps its prose: {published}");
        // Publishing again changes nothing, the data and the rasterized images
        // included: the exports this run placed are the ones it keeps, byte for
        // byte, `report.json` first among them.
        let before = tree(&dir);
        publish(root.path(), &[], &qwen_matrix(root.path())).unwrap();
        assert_eq!(tree(&dir), before, "a repeat publish rewrote the run");
        for name in placed {
            assert!(before.contains_key(&name), "the fixture never placed {name}");
            assert_eq!(std::fs::read(dir.join(&name)).unwrap(), before[&name], "{name} was rewritten");
        }
        assert!(before.contains_key("report.json") && before.contains_key("card.png"), "fixture files");
        assert_eq!(std::fs::read_to_string(&readme).unwrap(), published);
    }

    /// A card whose calibrated quantization the rule now treats as
    /// informational, beside a gate the bar still fails: the note loses its
    /// verdict, the aggregate does not, and no surface that shows one keeps
    /// showing the other.
    fn a_failing_gate_beside_a_reclassified_fidelity_check(failing: &str, title: &str, mark: &str) {
        let root = tempfile::tempdir().unwrap();
        let (dir, _) = published_qwen_repo(root.path(), "NVFP4", failing, false);
        let (readme, _, count) = publish(root.path(), &[], &qwen_matrix(root.path())).unwrap();
        assert_eq!(count, 1);
        // The aggregate: the fidelity check is informational, the gate is not.
        let stored: Report = serde_json::from_str(&std::fs::read_to_string(dir.join("report.json")).unwrap()).unwrap();
        assert!(stored.quality_failed(), "the fixture is a stored failure: {failing}");
        let served = crate::quality::under_current_rule(&stored);
        assert!(served.quality_failed(), "FAIL survives the reclassification: {failing}");
        let check = |id: &str| served.baseline.as_ref().unwrap().quality.checks.iter()
            .find(|check| check.id == id).unwrap().clone();
        assert_eq!(check("fidelity").status, CheckStatus::Info, "{failing}");
        assert_eq!(check("fidelity").note.as_deref(), Some(crate::quality::CALIBRATED_W4A4));
        assert_eq!(check(failing).status, CheckStatus::Fail, "{failing}");
        // The images: the watermark stands, the reclassified check takes the
        // informational note, and no failed mark is left on the reclassified
        // check. (A card's badge is width-fitted on a fixed 1200x675 card, so
        // the failing gate's name in the badge's tail is not asserted against
        // the pixels; the run image and the README cell name it in full.)
        let card = std::fs::read_to_string(dir.join("card.svg")).unwrap();
        assert!(card.contains("UNVERIFIED — QUALITY GATE FAILED"), "{card}");
        assert!(card.contains("top-1 93.7% (info: calibrated W4A4)"), "{card}");
        assert!(!card.contains("✗ KL 0.039"), "the reclassified check is not marked failed: {card}");
        // The badge the rule builds for this run does carry the failing mark.
        let badge = served.baseline.as_ref().unwrap().quality.badge();
        assert!(badge.contains(mark), "{badge}");
        assert!(!badge.contains("✗ KL 0.039"), "{badge}");
        let report = std::fs::read_to_string(dir.join("report.svg")).unwrap();
        assert!(report.contains(&format!("failed: {title}")), "{report}");
        assert!(report.contains("UNVERIFIED — QUALITY GATE FAILED"), "{report}");
        // The README: the cell names the gate that failed, never the one the
        // rule reclassified, and the caption keeps the failure sentence.
        let published = std::fs::read_to_string(&readme).unwrap();
        assert!(published.contains(&format!("⚠ <b>FAILED</b> failed: {title}")), "{published}");
        assert!(!published.contains("failed: Logit fidelity"), "{published}");
        // The caption keeps the failure sentence AND the note's prose, which
        // loses the verdict sentence it was stored with.
        assert!(published.contains("<b>FAIL: not recommended.</b> KL &gt; 0.04 on a calibrated quant."),
            "{published}");
        assert!(!published.contains("FAIL: not recommended. KL &gt; 0.04"), "{published}");
    }

    #[test]
    fn a_card_whose_cache_check_fails_keeps_its_failure_after_fidelity_is_reclassified() {
        a_failing_gate_beside_a_reclassified_fidelity_check("cache_exact", "Prefix-cache restore", "✗ cache mismatch");
    }

    #[test]
    fn a_card_whose_speculation_check_fails_keeps_its_failure_after_fidelity_is_reclassified() {
        a_failing_gate_beside_a_reclassified_fidelity_check("spec_lossless", "Speculation lossless", "✗ spec diverges");
    }

    /// A run whose card cannot be re-rendered stops the publish: an image that
    /// cannot be replaced is never kept in place of the one the rule in force
    /// calls for, and the failure names the file.
    ///
    /// Skipped for a user that can write anything (root): the write the test
    /// needs to fail cannot, and a skipped assertion is better than a test that
    /// passes without exercising the case.
    #[test]
    fn a_card_that_cannot_be_re_rendered_stops_the_publish() {
        use std::os::unix::fs::PermissionsExt;
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        if status.lines().any(|line| line.starts_with("Uid:") && line.contains("\t0\t0\t0\t0")) {
            eprintln!("a_card_that_cannot_be_re_rendered_stops_the_publish: running as root, skipped");
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let (dir, _) = published_qwen_repo(root.path(), "NVFP4", "", false);
        let card = dir.join("card.svg");
        let stale = std::fs::read(&card).unwrap();
        std::fs::set_permissions(&card, std::fs::Permissions::from_mode(0o444)).unwrap();
        let error = publish(root.path(), &[], &qwen_matrix(root.path())).unwrap_err();
        assert!(format!("{error:#}").contains("card.svg"), "{error:#}");
        assert_eq!(std::fs::read(&card).unwrap(), stale, "the stale card was left un-replaced");
    }

    #[test]
    fn a_stored_failure_the_bar_still_gates_keeps_its_verdict_everywhere() {
        let root = tempfile::tempdir().unwrap();
        // The same numbers from a checkpoint whose experts are weight-only: the
        // bar stands, so every surface keeps showing the failure it was
        // published with, byte for byte.
        let (dir, placed) = published_qwen_repo(root.path(), "W4A16_NVFP4", "", true);
        let before = tree(&dir);
        let card = std::fs::read_to_string(dir.join("card.svg")).unwrap();
        let (readme, _, _) = publish(root.path(), &[], &qwen_matrix(root.path())).unwrap();
        assert_eq!(tree(&dir), before, "a card the bar still fails is already current");
        for name in ["report.json", "card.png", "report.png"] {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), before[name], "{name} was rewritten");
        }
        assert!(placed.contains(&"card.png".to_string()));
        assert!(card.contains("QUALITY GATE FAILED"), "{card}");
        let readme = std::fs::read_to_string(readme).unwrap();
        assert!(readme.contains("<b>FAIL: not recommended.</b> KL &gt; 0.04 on a calibrated quant."), "{readme}");
        assert!(readme.contains("⚠ <b>FAILED</b> failed: Logit fidelity"), "{readme}");
    }

    #[test]
    fn the_readme_cell_the_card_and_the_report_name_every_missed_limit() {
        let root = tempfile::tempdir().unwrap();
        let (dir, _) = published_qwen_repo(root.path(), "W4A16_NVFP4", "", false);
        let mut report: Report = serde_json::from_str(&std::fs::read_to_string(dir.join("report.json")).unwrap()).unwrap();
        let quality = &mut report.baseline.as_mut().unwrap().quality;
        quality.checks.iter_mut().find(|c| c.id == "fidelity").unwrap().set("verdict", serde_json::json!({
            "generated": {"kl": 0.0953, "top1": 0.9256, "confident_top1": 0.9517, "top3_contained": 0.9612},
            "kl_max": 0.05, "top1_min": 0.93, "confident_top1_min": 0.96, "top3_min": 0.97,
            "reasons": ["generated top-1 below 4 to <6 bpw tier bar 0.93", "generated KL above 4 to <6 bpw tier bar 0.05",
                "confident top-1 below calibrated tripwire", "top-3 below calibrated tripwire"]}));
        let named = "top-1 92.56% under 93%; KL 0.0953 over 0.05; confident top-1 95.17% under 96%; top-3 96.12% under 97%";
        // All four stay uncut: on the card, and in the report's banner, which wraps.
        assert!(crate::render::card::card_svg(&report).contains(&format!("Missed limits: {named}</text>")));
        let image = crate::render::report::report_svg(&report);
        let banner: Vec<_> = image.split("failed: Logit fidelity").nth(1).unwrap().split("</text>").take(2)
            .map(|node| node.rsplit('>').next().unwrap()).collect();
        assert_eq!(banner.join(" ").trim(), format!("({named})"));
        let failed = quality_note(&Placed { dir: dir.clone(), report: report.clone() });
        assert!(failed.contains(&format!("<b>FAILED</b> failed: Logit fidelity ({named})")), "{failed}");
        let quality = &mut report.baseline.as_mut().unwrap().quality;
        quality.checks.iter_mut().find(|c| c.id == "fidelity").unwrap().status = CheckStatus::Info;
        quality.settle();
        // The longer label wraps to a second header row; nothing is cut.
        let card = crate::render::card::card_svg(&report);
        assert!(card.contains("Missed limits (informational): top-1 92.56% under 93%;") && card.contains("under 97%</text>"), "{card}");
        // No failure banner, so the report image names them in its quality panel.
        let image = crate::render::report::report_svg(&report);
        assert!(!image.contains("FIDELITY FAILURE"));
        let panel: Vec<_> = image.split("Missed limits (informational):").nth(1).unwrap().split("</text>").take(3)
            .map(|node| node.rsplit('>').next().unwrap()).collect();
        assert!(panel.join(" ").trim().starts_with(named), "{panel:?}");
        let info = quality_note(&Placed { dir, report });
        assert_eq!(info, format!("<br><sub>Logit fidelity, informational: {named}</sub>"));
    }

    #[test]
    fn publish_keeps_superseded_images_and_data_untouched() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("README.md"), format!("{RESULTS_BEGIN}\n{RESULTS_END}\n")).unwrap();
        let current = marked("current-min", 1, None);
        let old = marked("superseded-min", 1, None);
        for p in [&current, &old] {
            let dir = root.path().join(&p.dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("report.json"), serde_json::to_vec(&p.report).unwrap()).unwrap();
        }
        let archive = root.path().join(&old.dir);
        std::fs::write(archive.join("card.svg"), "archived image, not a rendering under today's rule").unwrap();
        let before = tree(&archive);
        let mut cells = v41();
        cells[0].report = Some(current.dir.clone());
        let matrix = write_matrix(root.path(), &[MatrixRow::new("deepseek_v41",
            "deepseek-ai/DeepSeek-V4.1-Flash", cells)]);
        let (readme, index, _) = publish(root.path(), &[], &matrix).unwrap();
        assert_eq!(tree(&archive), before);
        assert!(!std::fs::read_to_string(&readme).unwrap().contains("superseded-min"));
        assert!(std::fs::read_to_string(index).unwrap().contains("superseded-min"));
        // Refusing a missing pin must also leave both current and archived exports alone.
        let current_dir = root.path().join(&current.dir);
        std::fs::write(current_dir.join("card.svg"), "not yet rerendered").unwrap();
        let before_current = tree(&current_dir);
        let mut missing = v41();
        missing[0].report = Some("benchmarks/deepseek_v41/missing-min".into());
        let matrix = write_matrix(root.path(), &[MatrixRow::new("deepseek_v41",
            "deepseek-ai/DeepSeek-V4.1-Flash", missing)]);
        assert!(publish(root.path(), &[], &matrix).is_err());
        assert_eq!(tree(&current_dir), before_current);
        assert_eq!(tree(&archive), before);
    }

    #[test]
    fn publication_rows_carry_a_hardware_label() {
        let mut labelled_row = marked("labelled-min", 1, None);
        marker(&mut labelled_row, "qualification.hardware-label", "vision on RTX0, fixed pool");
        assert!(results(&[labelled_row], &v41_row(v41())).unwrap().contains("<sub>vision on RTX0, fixed pool</sub>"));
    }

    #[test]
    fn publish_v2_preserves_previous_rows_and_adds_a_missing_row() {
        assert_eq!(release_row("v2.0.0-rc3"), Some("v2".into()));
        assert_eq!(release_row("2.0.0"), Some("v2".into()));
        assert_eq!(release_row("work/p0"), None);
        assert_eq!(release_row("v"), None);
        for existing in [false, true] {
            let root = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(root.path().join("docs/models")).unwrap();
            let page_path = root.path().join("docs/models/deepseek_v41.md");
            let v0 = "| v0 | 2026-10-02 | First release | <a href=\"v0.svg\">original v0</a> |\n";
            let v1 = "| v1 | 2026-10-05 | Second release | original v1 |\n";
            let v2 = if existing { "| v2 | 2026-10-10 | Third release | pending |\n" } else { "" };
            std::fs::write(&page_path, format!("## Changelog\n\n| Version | Date | Change | Basic eval |\n| --- | --- | --- | --- |\n{v2}{v1}{v0}\nOther prose\n")).unwrap();
            std::fs::write(root.path().join("README.md"), format!("{RESULTS_BEGIN}\n{RESULTS_END}\n")).unwrap();
            let mut old = marked("old", 2, None).report;
            old.server.build.release = Some("v1.0.0".into());
            old.created = "2026-10-05T00:00:00Z".into();
            crate::cli::write_exports(&old, &crate::cli::labeled_dir(root.path(), &old, Some("old-max")), &["json".into()]).unwrap();
            let mut new = marked("new", 1, None).report;
            new.server.build.release = Some("v2.0.0-rc3".into());
            new.created = "2026-10-10T00:00:00Z".into();
            let dir = crate::cli::labeled_dir(root.path(), &new, Some("new-min"));
            crate::cli::write_exports(&new, &dir, &["json".into()]).unwrap();
            let matrix = write_matrix(root.path(), &[MatrixRow::new("deepseek_v41",
                "deepseek-ai/DeepSeek-V4.1-Flash", [Cell::current(), Cell::current()])]);
            publish(root.path(), &[dir], &matrix).unwrap();
            let page = std::fs::read_to_string(&page_path).unwrap();
            assert!(page.contains(v0), "{page}");
            assert!(page.contains(v1), "{page}");
            let row = page.lines().find(|line| line.starts_with("| v2 |")).unwrap();
            assert!(row.contains("new-min/card.svg"), "{row}");
            assert!(!row.contains("old-max"), "{row}");
            assert_eq!(page.matches("| v2 |").count(), 1);
            if !existing { assert!(page.find(v1).unwrap() < page.find(row).unwrap()); }
            publish(root.path(), &[], &matrix).unwrap();
            assert_eq!(std::fs::read_to_string(page_path).unwrap(), page);
        }
    }

    #[test]
    fn release_override_selects_destination_not_report_tag() {
        for row in ["v2-bringup", "v2.0.0-rc3", "custom-row"] {
            let root = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(root.path().join("docs/models")).unwrap();
            let path = root.path().join("docs/models/deepseek_v41.md");
            let old_row = "| v1 | date | change | old cards |\n";
            std::fs::write(&path, format!("| Version | Date | Change | Basic eval |\n| --- | --- | --- | --- |\n| {row} | date | change | pending |\n{old_row}")).unwrap();
            let mut current = marked("current-min", 1, None);
            current.report.server.build.release = Some("v2.0.0-rc3".into());
            let mut old = marked("old-max", 2, None);
            old.report.server.build.release = Some("v1.0.0".into());
            let reports = [current, old];
            let matrix = v41_row([Cell::current(), Cell::current()]);
            family_pages_with_row(root.path(), &reports, &matrix, Some("v2"), Some(row)).unwrap();
            let page = std::fs::read_to_string(&path).unwrap();
            let target = page.lines().find(|line| line.starts_with(&format!("| {row} |"))).unwrap();
            assert!(target.contains("current-min/card.svg"), "{target}");
            assert!(!target.contains("old-max"), "{target}");
            assert!(page.contains(old_row));
            if row != "custom-row" {
                family_pages_with_row(root.path(), &reports, &matrix, None, Some(row)).unwrap();
                assert_eq!(std::fs::read_to_string(&path).unwrap(), page);
            }
        }
    }

    #[test]
    fn changelog_insertion_works_without_previous_releases() {
        let page = "## Changelog\n\n| Version | Date | Change | Basic eval |\n| --- | --- | --- | --- |\n\nTail\n";
        let out = changelog_cards(page, "v2", "2026-10-10", "new cards").unwrap();
        assert!(out.contains("| --- | --- | --- | --- |\n| v2 | 2026-10-10 | Published benchmarks | new cards |\n\nTail\n"));
        let crlf = "| v1 | old | old | old |\r\n| v2 | date | change | pending |\r\n";
        let out = changelog_cards(crlf, "v2", "date", "cards").unwrap();
        assert_eq!(out, "| v1 | old | old | old |\r\n| v2 | date | change | cards |\r\n");
    }

    #[test]
    fn publish_rebuilds_the_table_and_index() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("docs/models")).unwrap();
        std::fs::write(root.path().join("docs/models/deepseek_v41.md"),
            "## Changelog\n\n| Version | Date | Change | Basic eval |\n| --- | --- | --- | --- |\n| v0 | 2026-10-02 | First release | — |\n").unwrap();
        std::fs::write(root.path().join("README.md"),
            format!("# x\n\n{RESULTS_BEGIN}\n_Pending._\n{RESULTS_END}\n\nrest\n")).unwrap();
        let mut ok = crate::sample::report(false);
        ok.created = "2026-10-02T10:00:00Z".into();
        ok.server.build.release = Some("v0.1.0".into());
        let mut older = crate::sample::report(true);
        older.created = "2026-10-01T10:00:00Z".into();
        older.id = "older".into();
        for r in [&ok, &older] {
            let dir = crate::cli::default_dir(root.path(), r);
            let dir = if r.id == "older" { dir.with_file_name("2026-10-01-smoke-deepseek-v4-1-flash-1rtx-4spark") } else { dir };
            crate::cli::write_exports(r, &dir, &["json".into(), "svg".into()]).unwrap();
        }
        let matrix = write_matrix(root.path(), &[MatrixRow::new("deepseek_v41",
            "deepseek-ai/DeepSeek-V4.1-Flash", v41())]);
        let dir = root.path().join("benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark");
        let (readme, index, count) = publish(root.path(), &[dir], &matrix).unwrap();
        assert_eq!(count, 2);
        let readme = std::fs::read_to_string(readme).unwrap();
        assert!(readme.contains("<img src=\"benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/card.svg\""), "{readme}");
        // One row per checkpoint: the newest accepted report fills it.
        assert_eq!(readme.matches("<img src=").count(), 1, "{readme}");
        assert!(!readme.contains("2026-10-01-smoke-deepseek-v4-1-flash-1rtx-4spark/card.svg"), "{readme}");
        let placed = scan(root.path()).unwrap();
        let published: BTreeSet<PathBuf> = placed.iter().map(|p| p.dir.clone()).collect();
        let rows = select(&placed, &Matrix::load(&matrix).unwrap()).unwrap();
        assert!(family_cards(&rows, &published, "deepseek_v41").contains("../../benchmarks/"));
        let page = std::fs::read_to_string(root.path().join("docs/models/deepseek_v41.md")).unwrap();
        assert!(page.contains("| v0 | 2026-10-02 | First release | <a href=\"../../benchmarks/"), "{page}");
        assert!(readme.contains("benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/card.svg"));
        assert!(readme.ends_with("rest\n"));
        let index = std::fs::read_to_string(index).unwrap();
        let first = index.find("2026-10-02").unwrap();
        assert!(first < index.find("2026-10-01").unwrap(), "newest first");
        assert!(index.contains("⚠ quality gate failed"));
        // Idempotent.
        assert_eq!(std::fs::read_to_string(publish(root.path(), &[], &matrix).unwrap().0).unwrap(), readme);
        // Misplaced reports are refused.
        let stray = root.path().join("elsewhere");
        crate::cli::write_exports(&ok, &stray, &["json".into()]).unwrap();
        assert!(publish(root.path(), &[stray], &matrix).is_err());
        // And so is a cell the tree cannot fill, without writing a document.
        let before = std::fs::read_to_string(root.path().join("README.md")).unwrap();
        let missing = write_matrix(root.path(), &[MatrixRow::new("deepseek_v41",
            "deepseek-ai/DeepSeek-V4.1-Flash", [
                Cell { status: Status::Current, reason: String::new(),
                       report: Some("benchmarks/deepseek_v41/missing".into()) },
                Cell::na("not on this layout")])]);
        assert!(publish(root.path(), &[], &missing).is_err());
        assert_eq!(std::fs::read_to_string(root.path().join("README.md")).unwrap(), before);
    }

    fn assert_slim_exports_identical(full: Value) -> Value {
        let before: Report = serde_json::from_value(full.clone()).unwrap();
        let mut slimmed = full;
        slim(&mut slimmed);
        let after: Report = serde_json::from_value(slimmed.clone()).unwrap();
        let family = before.server.family.as_deref().unwrap_or("unknown");
        let placed = |report| vec![Placed { dir: PathBuf::from(format!("benchmarks/{family}/rc1")), report }];
        let full = placed(before.clone());
        let slimmed_placed = placed(after.clone());
        let matrix = if accepted(&full[0].report) { one_row_of(&full[0]) }
            else { Matrix::default() };
        assert_eq!(results(&full, &matrix).unwrap(), results(&slimmed_placed, &matrix).unwrap());
        assert_eq!(index(&full), index(&slimmed_placed));
        let published = BTreeSet::from([full[0].dir.clone()]);
        let full_family = family_cards(&select(&full, &matrix).unwrap(), &published, family);
        if accepted(&full[0].report) {
            assert!(!full_family.is_empty(), "oracle must compare the report's family cards");
        }
        assert_eq!(full_family, family_cards(&select(&slimmed_placed, &matrix).unwrap(), &published, family));
        let mut exports = vec!["card.svg".to_string(), "report.svg".to_string()];
        exports.extend(crate::render::report::shown(&before).iter().map(|id| format!("panel-{id}.svg")));
        for name in exports {
            assert_eq!(crate::http::export(&before, &name).unwrap(),
                crate::http::export(&after, &name).unwrap(), "{name}");
        }
        assert!(serde_json::to_vec(&slimmed).unwrap().len() < 2_000_000);
        slimmed
    }

    #[test]
    fn slim_rc1_shaped_report_preserves_all_publication_exports() {
        let mut full = serde_json::to_value(crate::sample::full_report()).unwrap();
        let raw = serde_json::json!({"content": "payload".repeat(100_000)});
        let point = serde_json::json!({"kind": "cached follow-up", "c": 4, "status": "ok",
            "aggregate_tok_s": 123.0, "per_request_tok_s": 30.75, "ttft_s": 0.1,
            "end_to_end_s": 2.0, "requests": [raw.clone()], "pool_samples": [raw.clone()]});
        full["panels"].as_array_mut().unwrap().push(serde_json::json!({
            "id": "shared_prefix", "title": "Shared-prefix release guard", "status": "done",
            "passes": [{"points": [point.clone()], "identical": [point.clone()],
                "retained": {"bases": [{"cold_response": raw}], "points": [point]},
                "thermal": {"seconds": 2.0}}]
        }));
        assert!(serde_json::to_vec(&full).unwrap().len() > 2_000_000);
        assert_slim_exports_identical(full);
    }

    #[test]
    fn slim_standard_fidelity_keeps_summaries_in_passes_history_and_partial() {
        let mut full = serde_json::to_value(crate::sample::full_report()).unwrap();
        let panel = full["panels"].as_array_mut().unwrap().iter_mut()
            .find(|panel| panel["id"] == "fidelity").unwrap();
        let pass = &mut panel["passes"][0];
        for path in ["decode", "prefill"] {
            let row = pass[path]["score"]["records"][0].clone();
            pass[path]["score"]["records"] = serde_json::json!(vec![row; 8]);
        }
        pass["thermal"] = serde_json::json!({"seconds": 30, "power_cap_seconds": 12});
        panel["partial"] = pass.clone();
        panel["history"] = serde_json::json!([panel["passes"][0].clone()]);
        let mut expected = panel.clone();
        for pointer in ["/passes/0", "/partial", "/history/0"] {
            for path in ["decode", "prefill"] {
                expected.pointer_mut(pointer).unwrap()[path]["score"]["records"] = serde_json::json!([]);
            }
        }
        assert_eq!(panel["passes"][0]["decode"]["score"]["records"].as_array().unwrap().len(), 8);
        let slimmed = assert_slim_exports_identical(full);
        let panel = slimmed["panels"].as_array().unwrap().iter()
            .find(|panel| panel["id"] == "fidelity").unwrap();
        assert_eq!(panel, &expected, "only raw rows are removed from fidelity snapshots");
        let mut twice = slimmed.clone();
        slim(&mut twice);
        assert_eq!(twice, slimmed);
    }

    /// Run with CUTEAFD_TEST_SLIM_REPORT pointing at an unmodified smoke or panel report.
    #[test]
    #[ignore = "requires an external full smoke or panel report"]
    fn slim_real_rc1_report_preserves_all_publication_exports() {
        let path = std::env::var_os("CUTEAFD_TEST_SLIM_REPORT").expect("CUTEAFD_TEST_SLIM_REPORT");
        let text = std::fs::read_to_string(path).unwrap();
        let full = serde_json::from_str(&text).unwrap();
        let slimmed = assert_slim_exports_identical(full);
        let encoded = serde_json::to_vec(&slimmed).unwrap();
        eprintln!("RC1 full {} B -> slim {} B; all publication exports byte-identical", text.len(), encoded.len());
        if let Some(path) = std::env::var_os("CUTEAFD_TEST_SLIM_OUTPUT") {
            std::fs::write(path, encoded).unwrap();
        }
    }

    #[test]
    fn slim_drops_scratch_but_keeps_measurements_and_audit_summaries() {
        let mut report = serde_json::json!({
            "fabric": [{"name": "decode/code/c1"}],
            "baseline": {"fabric": [{"name": "decode/code/c1"}], "quality": {"status": "pass", "checks": [
                {"id": "fidelity", "metrics": {"kl": 0.01, "probe": {"rows": [{"position": 0}], "cold": true},
                    "run": {"score": {"kl": 0.01, "records": [{"position": 0}]}}}},
                {"id": "cache", "metrics": {"restored": 2}}]}}});
        let scratch = serde_json::json!({
            "requests": [{"content": "payload"}], "warm_requests": [{}],
            "cold_response": {}, "completed_response": {}, "retained_prewarm": {},
            "attempted_assistant": {}, "assistant_replay": {},
            "pool_before": {}, "pool_samples": [{}], "pool_after": {},
            "aggregate_tok_s": 123.0, "thermal": {"seconds": 10},
            "cache_exact": {"status": "pass"}, "expert_usage": {"rows": [1]},
            "expert_usage_scope": "whole panel pass",
            "mapped_tables": {"bytes": 12},
            "fabric": {"ports": [{"counters": {"port_xmit_data": 99}, "sent_bytes": 99,
                "peers": [{"peer": "spark", "sent_bytes": 90}], "health": {"verdict": "ok"}}]}
        });
        report["fabric"][0]["ports"] = scratch["fabric"]["ports"].clone();
        report["baseline"]["card"] = serde_json::json!({"points": [scratch.clone()]});
        report["panels"] = serde_json::json!([
            {"id": "shared_prefix", "passes": [{"points": [scratch.clone()],
                "retained": {"points": [scratch.clone()]}}], "partial": scratch.clone(), "history": [scratch.clone()]},
            {"id": "configuration", "passes": [{"configuration": {"settings": []}, "build": {},
                "model": "duplicate", "thermal": {"seconds": 10}}]},
            {"id": "hardware", "passes": [{"hardware": {}, "readiness_s": 5}]}
        ]);
        super::slim(&mut report);
        let mut expected = scratch;
        for key in ["requests", "warm_requests", "cold_response", "completed_response", "retained_prewarm",
            "attempted_assistant", "assistant_replay", "pool_before", "pool_samples", "pool_after",
            "expert_usage", "expert_usage_scope"] {
            expected.as_object_mut().unwrap().remove(key);
        }
        expected["fabric"]["ports"][0]["counters"] = serde_json::json!({});
        for path in ["/panels/0/passes/0/points/0", "/panels/0/passes/0/retained/points/0",
            "/panels/0/partial", "/panels/0/history/0"] {
            assert_eq!(report.pointer(path).unwrap(), &expected, "{path}");
        }
        assert_eq!(report["fabric"][0]["ports"], expected["fabric"]["ports"]);
        let baseline_point = &report["baseline"]["card"]["points"][0];
        assert!(baseline_point.get("expert_usage").is_none());
        assert!(baseline_point.get("expert_usage_scope").is_none());
        assert_eq!(baseline_point["aggregate_tok_s"], 123.0);
        assert_eq!(baseline_point["thermal"], expected["thermal"]);
        assert_eq!(report["panels"][1]["passes"][0], serde_json::json!({"thermal": {"seconds": 10}}));
        assert_eq!(report["panels"][2]["passes"][0], serde_json::json!({"readiness_s": 5}));
        let before = report.clone();
        super::slim(&mut report);
        assert_eq!(report, before, "slimming is idempotent");
        assert!(report["baseline"].get("fabric").is_none());
        assert_eq!(report["fabric"][0]["name"], "decode/code/c1");
        assert_eq!(report["baseline"]["quality"]["checks"][0]["metrics"]["run"]["score"]["records"], serde_json::json!([]));
        assert_eq!(report["baseline"]["quality"]["checks"][0]["metrics"]["run"]["score"]["kl"], 0.01);
        assert_eq!(report["baseline"]["quality"]["checks"][0]["metrics"]["probe"]["rows"], serde_json::json!([]));
        assert_eq!(report["baseline"]["quality"]["checks"][0]["metrics"]["probe"]["cold"], true);
        assert_eq!(report["baseline"]["quality"]["checks"][1]["metrics"]["restored"], 2);
    }

    /// Publishing over the committed reports leaves a report that needs no
    /// change byte-identical, on a host that has none of the checkpoints.
    #[test]
    fn placing_committed_reports_rewrites_nothing() {
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../../benchmarks");
        let tmp = tempfile::tempdir().unwrap();
        let mut count = 0;
        let mut stack = vec![root];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() { stack.push(path); continue; }
                if path.file_name().is_some_and(|n| n == "report.json") {
                    let copy = tmp.path().join(count.to_string());
                    std::fs::create_dir_all(&copy).unwrap();
                    std::fs::copy(&path, copy.join("report.json")).unwrap();
                    let before = std::fs::read(&path).unwrap();
                    slim_placed(&copy).unwrap();
                    assert!(std::fs::read(copy.join("report.json")).unwrap() == before,
                        "{} was rewritten", path.display());
                    count += 1;
                }
            }
        }
        assert!(count > 0);
    }
}
