//! Remote fidelity probes and local paired comparison, without a teacher service.
use crate::fidelity::{compare_full_paired, compare_paired, CrossCheckpoints, Pairing, Run};
use crate::reference::{Fidelity, Reference};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, clap::Args)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}
#[derive(Debug, clap::Subcommand)]
pub enum Action {
    /// Recompute the family verdict from a retained native golden report, CPU only.
    RescoreGolden {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Score a pinned family reference on the served engine (cold, drafts off).
    Run(RunArgs),
    /// Gate a full precision decision on both decode and prefill with fixed margins.
    CompareFull {
        #[arg(long)]
        a_decode: PathBuf,
        #[arg(long)]
        b_decode: PathBuf,
        #[arg(long)]
        a_prefill: PathBuf,
        #[arg(long)]
        b_prefill: PathBuf,
        #[arg(long, default_value_t = 5000)]
        bootstrap: usize,
        #[arg(long, default_value_t = 20260829)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Pair two quants of one reference root (same pinned set, reference and build);
        /// the checkpoints and a closed list of quant-selection settings may differ.
        #[arg(long, conflicts_with_all = ["code_ab", "layout_ab"])]
        cross_checkpoint: bool,
        /// Pair two builds of the same checkpoint and server settings (a code A/B).
        #[arg(long, conflicts_with = "layout_ab")]
        code_ab: bool,
        /// Pair explicit layouts, preserving all differences; precision and speculation stay fixed.
        #[arg(long)]
        layout_ab: bool,
    },
    /// Compare candidate A to checkpoint-precision baseline B, paired by position.
    Compare {
        a: PathBuf,
        b: PathBuf,
        /// Select a path from an automatic Standard report (also accepts standalone Run files).
        #[arg(long, value_parser = ["decode", "prefill"], default_value = "decode")]
        score_path: String,
        #[arg(long)]
        top1_margin: Option<f64>,
        #[arg(long)]
        kl_margin: Option<f64>,
        #[arg(long, default_value_t = 5000)]
        bootstrap: usize,
        #[arg(long, default_value_t = 20260829)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Pair two quants of one reference root (same pinned set, reference and build);
        /// the checkpoints and a closed list of quant-selection settings may differ.
        #[arg(long, conflicts_with_all = ["code_ab", "layout_ab"])]
        cross_checkpoint: bool,
        /// Pair two builds of the same checkpoint and server settings (a code A/B).
        #[arg(long, conflicts_with = "layout_ab")]
        code_ab: bool,
        /// Pair explicit layouts, preserving all differences; precision and speculation stay fixed.
        #[arg(long)]
        layout_ab: bool,
    },
    /// Report one candidate A / baseline B pair: comparison, verdicts, generated-row NLL and block C. CPU only.
    ///
    /// Exit 0 means only that this report's checks were met. It is not proof that the record qualifies.
    /// Qualification also needs separate producer proof, every other required panel's report and the
    /// other checks. Without producer proof, the record is unproven.
    PairedEvidence {
        a: PathBuf,
        b: PathBuf,
        /// The one scoring shape to report; both files must hold it (a Run or a wrapped report).
        #[arg(long, value_parser = ["decode", "prefill"])]
        score_path: String,
        /// New JSON report; an existing file is never replaced.
        #[arg(long)]
        out: PathBuf,
        /// Local sealed-dataset cache directory (never downloads).
        #[arg(long)]
        dataset_cache: Option<PathBuf>,
    },
    /// Derive a Standard-v2 report from matching Full decode and Full prefill runs, CPU only.
    DeriveStandard {
        #[arg(long)]
        full_decode: PathBuf,
        #[arg(long)]
        full_prefill: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional saved direct Standard-v2 JSON to cross-check derived generated rows and verdict.
        #[arg(long)]
        verify_direct: Option<PathBuf>,
        /// Optional local sealed-dataset cache directory for offline manifest verification.
        #[arg(long)]
        dataset_cache: Option<PathBuf>,
    },
}
#[derive(Debug, Clone, clap::Args)]
pub struct RunArgs {
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub url: String,
    #[arg(long, value_parser = ["quick", "standard", "full"], default_value = "quick")]
    pub tier: String,
    #[arg(long)]
    pub arm: String,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub reference: Option<PathBuf>,
    /// Root of hash-sealed first-party image fixtures for media windows.
    #[arg(long)]
    pub media_root: Option<PathBuf>,
    /// Public HF dataset repository; the verified publication is the full-tier default.
    #[arg(long, num_args = 0..=1, default_missing_value = crate::fidelity_dataset::REPOSITORY,
        conflicts_with_all = ["reference", "rows"])]
    pub dataset: Option<String>,
    /// Immutable dataset commit (defaults to the checksum-verified publication).
    #[arg(long, conflicts_with_all = ["reference", "rows"])]
    pub dataset_revision: Option<String>,
    /// Published config (otherwise select the served checkpoint's verified default).
    #[arg(long)]
    pub dataset_config: Option<String>,
    #[arg(long)]
    pub dataset_cache: Option<PathBuf>,
    /// Full-reference directory (rows.json and sealed f16 files), visible to this client.
    #[arg(long, env = "CUTEAFD_FIDELITY_ROWS")]
    pub rows: Option<PathBuf>,
    /// New directory on server-local NVMe, also visible to this client for scoring.
    #[arg(long)]
    pub dump_dir: Option<PathBuf>,
    /// Kernel shape to score; Quick uses decode, Standard automatically scores both admitted paths.
    #[arg(long, value_parser = ["decode", "prefill"], default_value = "decode")]
    pub score_path: String,
    /// Decode scoring widths, in order (for example 1,2,4,8,16).
    #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(usize))]
    pub verify_rows: Vec<usize>,
    #[arg(long, env = "CUTEAFD_API_KEY", hide_env_values = true, conflicts_with = "api_key_file")]
    pub api_key: Option<String>,
    /// Read the bearer key from this file, without putting it in argv.
    #[arg(long, conflicts_with = "api_key")]
    pub api_key_file: Option<PathBuf>,
}

#[cfg(test)]
fn dataset_source<'a>(args: &'a RunArgs, model: &str) -> Result<Option<(&'a str, &'a str, &'a str)>> {
    dataset_source_with(args, crate::fidelity_dataset::default_publication(model))
}

fn dataset_source_with<'a>(args: &'a RunArgs, publication: Option<(&'a str, &'a str)>) -> Result<Option<(&'a str, &'a str, &'a str)>> {
    let default_full = args.reference.is_none() && args.rows.is_none();
    let repo = args.dataset.as_deref().or(default_full.then_some(crate::fidelity_dataset::REPOSITORY));
    ensure!(args.dataset_revision.is_none() || repo.is_some(),
        "--dataset-revision needs --dataset or the dataset default");
    let Some(repo) = repo else { return Ok(None); };
    let config = args.dataset_config.as_deref().or(publication.map(|p| p.1))
        .context("no published family default; use --dataset-config and --dataset-revision, or --reference")?;
    let commit = args.dataset_revision.as_deref().or_else(|| {
        publication.filter(|p| repo == crate::fidelity_dataset::REPOSITORY && config == p.1).map(|p| p.0)
    }).context("explicit repository/config requires --dataset-revision")?;
    Ok(Some((repo, commit, config)))
}

fn validate_served_reference(reference: &Reference, model: &str, dataset: bool) -> Result<()> {
    let model_level = dataset && crate::fidelity_dataset::same_base_checkpoint(&reference.checkpoint, model);
    ensure!(model_level || reference.models.iter().any(|pattern| crate::reference::glob(pattern, model)),
        "reference does not match served model");
    ensure!(model_level || reference.windows.is_empty() || reference.checkpoint == model,
        "reference checkpoint differs from served checkpoint");
    Ok(())
}

/// Keep the complete identity strict; diagnostics name changes without exposing values.
fn ensure_server_identity(engine: &str, server: &Value, next_engine: &str, next_server: &Value) -> Result<()> {
    let mut changed = Vec::new();
    if engine != next_engine { changed.push("engine".to_owned()); }
    changed_identity_fields("server", server, next_server, &mut changed);
    ensure!(changed.is_empty(), "engine build/settings changed during scoring: {}", changed.join(", "));
    Ok(())
}

fn changed_identity_fields(path: &str, before: &Value, after: &Value, changed: &mut Vec<String>) {
    if before == after { return; }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let field = format!("{path}.{key}");
                match (a.get(key), b.get(key)) {
                    (Some(a), Some(b)) => changed_identity_fields(&field, a, b, changed),
                    _ => changed.push(field),
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            for i in 0..a.len().max(b.len()) {
                let field = match a.get(i).and_then(|v| v.get("name")).and_then(Value::as_str) {
                    Some(name) => format!("{path}[{i}:{name}]"),
                    None => format!("{path}[{i}]"),
                };
                match (a.get(i), b.get(i)) {
                    (Some(a), Some(b)) => changed_identity_fields(&field, a, b, changed),
                    _ => changed.push(field),
                }
            }
        }
        _ => changed.push(path.to_owned()),
    }
}

fn get(agent: &ureq::Agent, url: &str, key: &Option<String>) -> Result<Value> {
    let mut request = agent.get(url);
    if let Some(key) = key { request = request.set("authorization", &format!("Bearer {key}")); }
    Ok(request.call()?.into_json()?)
}

fn request(agent: &ureq::Agent, url: &str, key: &Option<String>, body: &Value) -> Result<Value> {
    let mut request = agent.post(url);
    if let Some(key) = key { request = request.set("authorization", &format!("Bearer {key}")); }
    match request.send_json(body) {
        Ok(response) => Ok(response.into_json()?),
        Err(ureq::Error::Status(code, response)) => bail!("HTTP {code}: {}", response.into_string().unwrap_or_default()),
        Err(error) => Err(error.into()),
    }
}

fn prepare_dump_dir(args: &RunArgs) -> Result<()> {
    if let Some(dir) = &args.dump_dir {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("cannot create --dump-dir {}", dir.display()))?;
        tempfile::NamedTempFile::new_in(dir)
            .with_context(|| format!("--dump-dir {} is not writable", dir.display()))?;
    }
    Ok(())
}

fn api_key(args: &RunArgs) -> Result<Option<String>> {
    ensure!(args.api_key.is_none() || args.api_key_file.is_none(),
        "--api-key-file conflicts with --api-key and CUTEAFD_API_KEY");
    let key = match &args.api_key_file {
        Some(path) => Some(std::fs::read_to_string(path).context("cannot read --api-key-file")?
            .trim().to_owned()),
        None => args.api_key.clone(),
    };
    if let Some(key) = &key {
        ensure!(!key.is_empty() && !key.chars().any(char::is_whitespace)
            && !key.chars().any(char::is_control), "API key must be non-empty without whitespace or control characters");
    }
    Ok(key)
}

fn validate_widths(args: &RunArgs) -> Result<()> {
    ensure!(args.verify_rows.iter().all(|&width| width > 0), "--verify-rows widths must be positive");
    let unique: std::collections::HashSet<_> = args.verify_rows.iter().collect();
    ensure!(unique.len() == args.verify_rows.len(), "--verify-rows widths must be distinct");
    ensure!(args.verify_rows.is_empty() || args.score_path == "decode", "--verify-rows requires decode scoring");
    Ok(())
}

fn run_series(args: &RunArgs, streamed_prefill: bool,
    mut score: impl FnMut(&RunArgs) -> Result<Run>) -> Result<Vec<Run>> {
    validate_widths(args)?;
    let widths = if args.verify_rows.is_empty() { vec![None] }
        else { args.verify_rows.iter().copied().map(Some).collect() };
    let mut runs = Vec::new();
    for width in widths {
        let mut one = args.clone();
        one.verify_rows = width.into_iter().collect();
        if args.verify_rows.len() > 1 {
            if let (Some(root), Some(width)) = (&args.dump_dir, width) {
                one.dump_dir = Some(root.join(format!("verify-rows-{width}")));
            }
        }
        runs.push(score(&one)?);
    }
    if args.tier == "standard" && streamed_prefill {
        let mut prefill = args.clone();
        prefill.score_path = "prefill".into();
        prefill.verify_rows.clear();
        runs.push(score(&prefill)?);
    }
    for candidate in runs.iter().skip(1) {
        ensure_server_identity(&runs[0].engine, &runs[0].settings, &candidate.engine, &candidate.settings)?;
        ensure!(runs[0].dataset == candidate.dataset && runs[0].reference_sha256 == candidate.reference_sha256,
            "Scoring paths or widths use different references or server settings");
    }
    Ok(runs)
}

fn run_output(args: &RunArgs, runs: &[Run]) -> Value {
    let aggregate_only = runs.iter().any(|r|
        crate::fidelity::ScoringPolicy::for_family(r.family.as_deref()).aggregate_only());
    if aggregate_only && args.verify_rows.len() > 1 {
        return json!({"schema":"cuteafd.fidelity.width-sweep/1", "verify_rows":args.verify_rows,
            "runs":runs, "reports":runs.iter().map(|r| crate::panels::fidelity::record(r, None)).collect::<Vec<_>>()});
    }
    if args.verify_rows.len() > 1 {
        return json!({"schema": "cuteafd.fidelity.width-sweep/1", "verify_rows": args.verify_rows,
            "runs": runs});
    }
    let mut output = if args.tier == "standard" || aggregate_only { crate::panels::fidelity::record(&runs[0], None) }
        else { json!(runs[0]) };
    if let Some(prefill) = runs.get(1) {
        for (key, value) in crate::panels::fidelity::record(prefill, None).as_object().unwrap() {
            if key.starts_with("prefill") { output[key] = value.clone(); }
        }
    }
    output
}

pub(crate) fn discovered_prefill_scoring(status: &Value) -> bool {
    status["prefill_scoring"].as_str() == Some("streamed")
}

pub fn run(args: &RunArgs) -> Result<Vec<Run>> {
    let key = api_key(args)?;
    // Validate the whole sweep before discovery or the first probe.
    validate_widths(args)?;
    prepare_dump_dir(args)?;
    ensure!(matches!(args.tier.as_str(), "quick" | "standard" | "full"), "unknown tier");
    ensure!(args.tier == "full" || args.score_path == "decode", "Quick and automatic Standard start with decode");
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(900)).build();
    let base = args.url.trim_end_matches('/');
    let models = get(&agent, &format!("{base}/v1/models"), &key)?;
    let served = models["data"][0]["id"].as_str().context("served checkpoint id")?;
    let status = get(&agent, &format!("{base}/v1/bench/status"), &key)?;
    let model = status["checkpoint"].as_str().unwrap_or(served);
    let mut model_record = models["data"][0].clone();
    model_record["prefill_scoring"] = status["prefill_scoring"].clone();
    model_record["snapshot"] = status["snapshot"].clone();
    model_record["settings"] = status["settings"].clone();
    let runs = run_series(args, discovered_prefill_scoring(&model_record), |one| {
        run_with(one, model, &model_record, |body| {
            request(&agent, &format!("{base}/v1/bench/probe"), &key, &body)
        }, |_, _, _| {})
    })?;
    std::fs::write(&args.out, serde_json::to_vec_pretty(&run_output(args, &runs))?)?;
    Ok(runs)
}

/// Shared runner for remote CLI probes and the dashboard's already-held bench slot.
pub fn run_with(args: &RunArgs, model: &str, model_record: &Value,
    mut probe_request: impl FnMut(Value) -> Result<Value>,
    mut progress: impl FnMut(usize, usize, &Run)) -> Result<Run> {
    validate_widths(args)?;
    ensure!(args.verify_rows.len() <= 1, "run_with scores one width; use run for a width sweep");
    prepare_dump_dir(args)?;
    ensure!(matches!(args.tier.as_str(), "quick" | "standard" | "full"), "unknown tier");
    ensure!(args.tier != "quick" || args.score_path == "decode", "Quick must be decode-shaped");
    let agent = ureq::AgentBuilder::new().timeout_read(Duration::from_secs(120)).build();
    let explicit = args.dataset_config.is_some() || args.dataset_revision.is_some() || args.reference.is_some();
    let snapshot = model_record["snapshot"].as_str().map(std::path::Path::new);
    let resolved = crate::fidelity_match::resolve(model, snapshot);
    // Explicit dataset choices override automatic ancestry, including a rejected card.
    let mut selection = if explicit { resolved.ok() } else { Some(resolved?) };
    let publication = selection.as_ref().map(|s| (s.revision.as_str(), s.config.as_str()))
        .or_else(|| explicit.then(|| crate::fidelity_dataset::default_publication(model)).flatten());
    let (reference, digest, mut dataset_identity) = if let Some((repo, commit, config)) = dataset_source_with(args, publication)? {
        crate::fidelity_dataset::ensure_valid_publication(repo, commit, config)?;
        // CUTEAFD_FIDELITY_CACHE lets a serving container share the host's verified cache.
        let cache = args.dataset_cache.clone()
            .or_else(|| std::env::var_os("CUTEAFD_FIDELITY_CACHE").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/cuteafd/fidelity"));
        let (reference, digest, identity) = crate::fidelity_dataset::download(&agent, &cache, repo, commit, config)?;
        (reference, digest, Some(identity))
    } else if let Some(path) = &args.reference {
        let bytes = std::fs::read(path)?;
        (serde_json::from_slice::<Reference>(&bytes)?, format!("{:x}", Sha256::digest(&bytes)), None)
    } else {
        bail!("no reference source; use a published dataset or --reference");
    };
    let ancestry_match = selection.as_ref().is_some_and(|s|
        dataset_identity.as_ref().is_some_and(|d| d["repository"] == crate::fidelity_dataset::REPOSITORY
            && d["config"] == s.config && d["revision"] == s.revision));
    if !ancestry_match { validate_served_reference(&reference, model, dataset_identity.is_some())?; }
    if explicit {
        let root = dataset_identity.as_ref().and_then(|d| d["root_checkpoint"]["id"].as_str())
            .or_else(|| dataset_identity.as_ref().filter(|d| d["repository"] == crate::fidelity_dataset::REPOSITORY)
                .and_then(|d| crate::fidelity_match::PUBLICATIONS.iter()
                    .find(|p| d["config"] == p.config && d["revision"] == p.revision)).map(|p| p.root))
            .unwrap_or(&reference.checkpoint).to_owned();
        selection = Some(crate::fidelity_match::Resolution { reference_match: "explicit".into(),
            reference_root: root, text_checkpoint: Some(reference.checkpoint.clone()),
            resolved_chain: selection.map(|s| s.resolved_chain).unwrap_or_default(),
            revision: dataset_identity.as_ref().and_then(|d| d["revision"].as_str()).unwrap_or("").into(),
            config: dataset_identity.as_ref().and_then(|d| d["config"].as_str()).unwrap_or("").into() });
    }
    if let Some(selection) = &mut selection {
        selection.text_checkpoint = Some(dataset_identity.as_ref().and_then(|d| d["text_checkpoint"].as_str())
            .unwrap_or(&reference.checkpoint).to_owned());
    }
    let precision = crate::fidelity_precision::resolve(model, snapshot, &model_record["settings"],
        selection.as_ref().map(|s| s.reference_root.as_str()).unwrap_or(&reference.checkpoint), selection.as_ref())?;
    let standard = args.tier == "standard";
    let admitted = discovered_prefill_scoring(&model_record);
    let windows = if standard {
        ensure!(dataset_identity.is_some(), "Standard-v2 requires a sealed published dataset");
        crate::fidelity_dataset::standard_windows(&reference, &args.score_path, admitted)?
    } else if args.tier == "quick" && dataset_identity.is_some() {
        crate::fidelity_dataset::quick_windows(&reference)?
    } else { reference.selected_windows(args.tier != "quick")? };
    if standard {
        let (decode_ids, prefill_ids) = (crate::fidelity_dataset::standard_ids(&reference, "decode")?,
                                         crate::fidelity_dataset::standard_ids(&reference, "prefill")?);
        let split_mode = format!("{} decode / {} prefill", decode_ids.len(), prefill_ids.len());
        dataset_identity.as_mut().unwrap()["standard_subset"] = json!({
            "version": crate::fidelity_dataset::STANDARD_TIER,
            "sha256": crate::fidelity_dataset::STANDARD_SPLIT_SHA256,
            "mode": if admitted { split_mode.as_str() } else { crate::fidelity_dataset::STANDARD_FALLBACK },
            "decode": decode_ids,
            "prefill": prefill_ids,
        });
    }
    let standard_balance = standard.then(|| crate::fidelity_dataset::standard_balance(&reference));
    if let Some(limit) = model_record["max_context"].as_u64() {
        ensure!(windows.iter().all(|w| w.tokens.len() as u64 <= limit), "fidelity windows exceed server context ({limit})");
    }
    let media_payloads: Vec<_> = windows.iter().map(|window| {
        if window.media.is_empty() { return Ok(Vec::new()); }
        let root = args.media_root.as_ref().context("media windows require --media-root")?;
        crate::reference::media_probe_payload(window, model_record, root)
    }).collect::<Result<_>>()?;
    if args.tier != "quick" || dataset_identity.is_some() {
        ensure!(args.dump_dir.is_some(), "qualified dataset scoring needs --dump-dir on server-local NVMe");
    }
    let rows = if args.tier != "quick" && dataset_identity.is_none() {
        let dir = args.rows.as_ref().context("full tier needs --rows / CUTEAFD_FIDELITY_ROWS")?;
        ensure!(args.dump_dir.is_some(), "full tier needs --dump-dir on server-local NVMe");
        let rows = crate::fidelity_rows::manifest(dir, &reference.checkpoint, &reference.set_sha256, reference.vocab)?;
        crate::fidelity_rows::coverage(&rows, &windows)?;
        Some(rows)
    } else { None };
    if args.tier == "quick" {
        if let Some(identity) = &mut dataset_identity {
            identity["quick_subset"] = json!({"version":"bench-v1", "windows":crate::fidelity_dataset::QUICK_WINDOWS});
        }
    }
    let started = Instant::now();
    let mut records = Vec::new();
    let (mut missing, mut engine, mut settings) = (0usize, String::new(), Value::Null);
    let mut shape = String::new();
    let make_run = |records: Vec<crate::reference::Position>, missing, engine: String, settings: Value, shape: String| {
        let mut score = Fidelity::from_records(records); score.missing = missing;
        Run { schema: "cuteafd.fidelity.run/2".into(), arm: args.arm.clone(), checkpoint: model.into(),
            family: settings["family"].as_str().map(str::to_owned),
            set_sha256: if reference.set_sha256.is_empty() { digest.clone() } else { reference.set_sha256.clone() },
            reference_sha256: digest.clone(), tier: if standard { crate::fidelity_dataset::STANDARD_TIER.into() } else { args.tier.clone() }, path_shape: shape,
            kl_kind: if dataset_identity.as_ref().is_some_and(|d| d["qualification"] == "reference") {
                "reference-top1024-plus-tail"
            } else if dataset_identity.as_ref().is_some_and(|d| d["qualification"] == "reference-only qualified") {
                "reference-only-top1024-plus-tail"
            } else if dataset_identity.is_some() { "qualified-top1024-plus-tail" }
                else if rows.is_some() { "full-vocabulary" } else { "top32-plus-tail" }.into(),
            dataset: dataset_identity.clone(), reference_selection: selection.clone(), standard_balance: standard_balance.clone(), verify_rows: args.verify_rows.first().copied(), engine, settings,
            seconds: started.elapsed().as_secs_f64(), score, floor_top1: reference.expect.top1_min,
            floor_kl: reference.expect.kl_max, precision: Some(precision.clone()), tripwire_expect: reference.expect.tripwires.clone() }
    };
    for (i, window) in windows.iter().enumerate() {
        let end = window.positions.last().context("empty window")?.pos + 1;
        let dump = args.dump_dir.as_ref().map(|d| d.join(if standard {
            format!("window-{}-{i:03}", args.score_path)
        } else { format!("window-{i:03}") }));
        let mut spec = json!({"prompt_ids": window.tokens[..end], "score_from": window.score_from,
            "top_k": 32, "want": window.want(), "cold": true, "no_speculation": true,
            "score_path": args.score_path});
        if !media_payloads[i].is_empty() { spec["media"] = json!(media_payloads[i]); }
        if args.tier != "quick" || dataset_identity.is_some() { spec["dump_rows"] = json!(dump); }
        if let Some(width) = args.verify_rows.first() { spec["verify_rows"] = json!(width); }
        let response = probe_request(json!({"body": {"messages": [{"role": "user", "content": "fidelity probe"}], "max_tokens": 1,
                "temperature": 0}, "spec": spec}))?;
        crate::reference::verify_media_echo(window, &response["probe"])?;
        let probe: cuteafd_api::openai::probe::ProbeRecord = serde_json::from_value(response["probe"].clone())?;
        if let Some(error) = &probe.error { bail!("window {}: {error}", window.id); }
        ensure!(probe.engine.is_some() && probe.cold && probe.no_speculation && probe.cached_tokens == 0,
            "engine did not honor cold, drafts-off scoring");
        ensure!(probe.prompt_ids == window.tokens[..end], "engine ran different prompt tokens");
        let checkpoint = response["server"]["snapshot"].as_str().and_then(crate::report::hub_repo)
            .unwrap_or_else(|| response["server"]["model"].as_str().unwrap_or("").to_string());
        ensure!(checkpoint == model, "checkpoint changed during scoring");
        let this_engine = probe.engine.clone().unwrap();
        let actual_path = probe.score_path.as_deref().context("engine did not report its scoring path")?;
        ensure!(actual_path == args.score_path, "engine did not honor requested scoring path");
        let this_shape = match actual_path {
            "prefill" => "prefill-shaped",
            "decode" => "decode-shaped",
            _ => bail!("unsupported reported scoring path: {actual_path}"),
        };
        ensure!(crate::fidelity_precision::selected_manifest(&response["server"]["settings"])
            == crate::fidelity_precision::selected_manifest(&model_record["settings"]),
            "active EXLR8 manifest changed since discovery");
        if i == 0 {
            engine = this_engine; settings = response["server"].clone(); shape = this_shape.into();
        } else {
            ensure_server_identity(&engine, &settings, &this_engine, &response["server"])?;
            ensure!(shape == this_shape, "scoring shape changed during scoring: {shape} -> {this_shape}");
        }
        let mut f = window.score(&probe.rows);
        if let Some(rows) = &rows {
            crate::fidelity_rows::score(args.rows.as_ref().unwrap(), rows, window, dump.as_ref().unwrap(), &mut f)?;
        }
        if dataset_identity.is_some() {
            crate::fidelity_rows::score_compact(reference.vocab, window, dump.as_ref().unwrap(), &mut f)?;
        }
        missing += f.missing;
        eprintln!("{}", format_window_progress_line(&window.id, &f));
        records.extend(f.records);
        progress(i + 1, windows.len(), &make_run(records.clone(), missing, engine.clone(), settings.clone(), shape.clone()));
    }
    Ok(make_run(records, missing, engine, settings, shape))
}

/// Format per-window stderr progress so generated rows (gated by `verdict()`) lead
/// and context rows are explicitly marked ungated.
fn format_window_progress_line(window_id: &str, f: &Fidelity) -> String {
    if f.records.is_empty() {
        return format!("{window_id}: {} rows, top1 {:.2}%, KL {:.6}", f.positions, 100.0 * f.top1, f.kl);
    }
    let gen_score = Fidelity::from_records(
        f.records.iter().filter(|p| p.role == "gen").cloned().collect(),
    );
    let ctx_score = Fidelity::from_records(
        f.records.iter().filter(|p| p.role == "ctx").cloned().collect(),
    );
    match (gen_score.positions, ctx_score.positions) {
        (g, c) if g > 0 && c > 0 => format!(
            "{window_id}: gen {g} rows, top1 {:.2}%, KL {:.6} | ctx {c} rows (context rows, not gated), top1 {:.2}%, KL {:.6}",
            100.0 * gen_score.top1, gen_score.kl, 100.0 * ctx_score.top1, ctx_score.kl,
        ),
        (g, 0) if g > 0 => format!(
            "{window_id}: gen {g} rows, top1 {:.2}%, KL {:.6}",
            100.0 * gen_score.top1, gen_score.kl,
        ),
        (0, c) if c > 0 => format!(
            "{window_id}: ctx {c} rows (context rows, not gated), top1 {:.2}%, KL {:.6}",
            100.0 * ctx_score.top1, ctx_score.kl,
        ),
        _ => format!("{window_id}: {} rows, top1 {:.2}%, KL {:.6}", f.positions, 100.0 * f.top1, f.kl),
    }
}

fn run_pass(run: &Run) -> bool {
    // Explicit schema-1 compact references are diagnostic context-only probes,
    // not a published assistant-row fidelity gate. Preserve their sanity verdict.
    if run.dataset.is_none() && run.tier == "quick" && run.kl_kind == "top32-plus-tail"
        && run.score.records.iter().all(|row| row.role == "ctx") {
        return run.score.positions > 0 && run.score.missing == 0 && run.score.non_finite == 0;
    }
    crate::fidelity::verdict(run).pass
}

fn pairing(cross_checkpoint: bool, code_ab: bool, layout_ab: bool, hub: &std::path::Path) -> Pairing<'_> {
    if cross_checkpoint { Pairing::CrossCheckpoint { hub } }
    else if layout_ab { Pairing::LayoutChange }
    else if code_ab { Pairing::CodeChange } else { Pairing::SameCheckpoint }
}

/// The text report's statement that this verdict pairs two checkpoints, not two precisions.
fn cross_checkpoint_line(c: &CrossCheckpoints) -> String {
    format!("Cross-checkpoint comparison (cross_checkpoint: true): candidate {}@{} vs baseline {}@{}, \
        both resolved to reference root {}; not a same-checkpoint precision verdict.",
        c.candidate.checkpoint, c.candidate.revision, c.baseline.checkpoint, c.baseline.revision, c.reference_root)
}

/// A standalone run, or the `score_path` run inside a wrapped report.
pub(crate) fn selected_run(value: Value, score_path: &str) -> Result<Run> {
    let value = if value["schema"] == "cuteafd.fidelity.run/2" { value } else { value[score_path].clone() };
    serde_json::from_value(value).context("missing selected scoring path")
}

/// Exit 0 pass / 3 gate failure / 1 error is handled at the daemon edge.
pub fn execute(args: Args) -> Result<bool> {
    match args.action {
        Action::RescoreGolden { input, out } => {
            let bytes = std::fs::read(&input)?;
            let saved: Value = serde_json::from_slice(&bytes)?;
            ensure!(saved["schema"] == "cuteafd.minimax.golden/1", "unsupported native golden schema");
            let mut report = crate::fidelity::minimax_golden_report(
                serde_json::from_value(saved["score"].clone())?, saved["provenance"].clone())?;
            report["rescore"] = json!({"input":input, "sha256":format!("{:x}", Sha256::digest(&bytes)),
                "cpu_only":true, "previous_qualified":saved["qualified"]});
            serde_json::to_writer_pretty(std::fs::OpenOptions::new().write(true).create_new(true).open(out)?, &report)?;
            eprintln!("{}", report["verdict"]);
            Ok(report["qualified"] == true)
        }
        Action::Run(args) => {
            let runs = run(&args)?;
            for run in &runs {
                eprintln!("{}: {} ({}) rows in {:.2}s; {} / {}", run.arm, run.score.positions,
                    run.score.missing, run.seconds, run.path_shape, run.kl_kind);
                if let Some(label) = crate::fidelity::verdict(run).label { eprintln!("{label}"); }
            }
            Ok(runs.iter().all(run_pass))
        }
        Action::CompareFull { a_decode, b_decode, a_prefill, b_prefill, bootstrap, seed, out, cross_checkpoint, code_ab, layout_ab } => {
            let load = |path: PathBuf| -> Result<Run> {
                Ok(cuteafd_loader::read_json_file(&path)?)
            };
            let hub = crate::fidelity_match::hub();
            let comparison = compare_full_paired(&load(a_decode)?, &load(b_decode)?,
                &load(a_prefill)?, &load(b_prefill)?, bootstrap, seed, pairing(cross_checkpoint, code_ab, layout_ab, &hub))?;
            let text = serde_json::to_string_pretty(&comparison)?;
            if let Some(path) = out { std::fs::write(path, &text)?; }
            println!("{text}");
            if let Some(checkpoints) = &comparison.checkpoints { eprintln!("{}", cross_checkpoint_line(checkpoints)); }
            eprintln!("Both full-tier statistical paths checked; separate agentic replay remains required.");
            Ok(comparison.pass)
        }
        Action::Compare { a, b, score_path, top1_margin, kl_margin, bootstrap, seed, out, cross_checkpoint, code_ab, layout_ab } => {
            let load = |path: PathBuf| selected_run(cuteafd_loader::read_json_file(&path)?, &score_path);
            let a = load(a)?;
            let b = load(b)?;
            let margin = if a.tier == "quick" { 0.01 } else { 0.005 };
            let hub = crate::fidelity_match::hub();
            let comparison = compare_paired(&a, &b, top1_margin.unwrap_or(margin), kl_margin.unwrap_or(margin),
                bootstrap, seed, pairing(cross_checkpoint, code_ab, layout_ab, &hub))?;
            let text = serde_json::to_string_pretty(&comparison)?;
            if let Some(path) = out { std::fs::write(path, &text)?; }
            println!("{text}");
            if let Some(checkpoints) = &comparison.checkpoints { eprintln!("{}", cross_checkpoint_line(checkpoints)); }
            eprintln!("This is a {}-only gate. Precision defaults require both decode and prefill full-tier results.", a.path_shape);
            Ok(comparison.pass)
        }
        Action::PairedEvidence { a, b, score_path, out, dataset_cache } =>
            crate::fidelity_evidence::execute(&a, &b, &score_path, dataset_cache.as_deref(), &out),
        Action::DeriveStandard { full_decode, full_prefill, out, verify_direct, dataset_cache } => {
            derive_standard(&DeriveStandardArgs {
                full_decode,
                full_prefill,
                out,
                verify_direct,
                dataset_cache,
            })
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeriveStandardArgs {
    pub full_decode: PathBuf,
    pub full_prefill: PathBuf,
    pub out: PathBuf,
    pub verify_direct: Option<PathBuf>,
    pub dataset_cache: Option<PathBuf>,
}

fn load_full_run(path: &std::path::Path, expected_path_shape: &str) -> Result<(Run, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid JSON in {}", path.display()))?;
    let key = if expected_path_shape == "prefill-shaped" { "prefill" } else { "decode" };
    let run_value = if value["schema"] == "cuteafd.fidelity.run/2" {
        value
    } else if value.get(key).is_some_and(|v| v["schema"] == "cuteafd.fidelity.run/2") {
        value[key].clone()
    } else {
        bail!("{} is not a cuteafd.fidelity.run/2 artifact (or wrapped {key} record)", path.display());
    };
    let run: Run = serde_json::from_value(run_value)
        .with_context(|| format!("invalid cuteafd.fidelity.run/2 run in {}", path.display()))?;
    ensure!(run.schema == "cuteafd.fidelity.run/2", "{}: unexpected schema {}", path.display(), run.schema);
    ensure!(run.tier == "full", "{}: expected tier \"full\", got {:?}", path.display(), run.tier);
    ensure!(run.path_shape == expected_path_shape,
        "{}: expected path_shape {:?}, got {:?}", path.display(), expected_path_shape, run.path_shape);
    ensure!(run.score.missing == 0, "{}: incomplete full run (missing = {})", path.display(), run.score.missing);
    ensure!(run.score.non_finite == 0, "{}: non-finite rows in full run (non_finite = {})", path.display(), run.score.non_finite);
    ensure!(!run.score.records.is_empty(), "{}: full run has no records", path.display());
    ensure!(run.score.positions == run.score.records.len(),
        "{}: score.positions ({}) != records.len() ({})", path.display(), run.score.positions, run.score.records.len());
    for p in &run.score.records {
        ensure!(p.finite && p.kl.is_finite() && p.nll.is_finite() && p.ref_nll.is_finite(),
            "{}: non-finite record at {}:{}", path.display(), p.window, p.position);
        ensure!(matches!(p.role.as_str(), "gen" | "ctx"),
            "{}: invalid role {:?} at {}:{}", path.display(), p.role, p.window, p.position);
    }
    ensure!(run.dataset.is_some(), "{}: Standard-v2 derivation requires a sealed published dataset", path.display());
    Ok((run, sha256))
}

fn ensure_full_pair_identity(decode: &Run, prefill: &Run) -> Result<()> {
    ensure!(decode.arm == prefill.arm, "full-decode and full-prefill arms differ ({} vs {})", decode.arm, prefill.arm);
    ensure!(decode.checkpoint == prefill.checkpoint,
        "full-decode and full-prefill checkpoints differ ({} vs {})", decode.checkpoint, prefill.checkpoint);
    ensure!(decode.family == prefill.family,
        "full-decode and full-prefill families differ ({:?} vs {:?})", decode.family, prefill.family);
    ensure!(decode.set_sha256 == prefill.set_sha256,
        "full-decode and full-prefill set_sha256 differ ({} vs {})", decode.set_sha256, prefill.set_sha256);
    ensure!(decode.reference_sha256 == prefill.reference_sha256,
        "full-decode and full-prefill reference_sha256 differ ({} vs {})", decode.reference_sha256, prefill.reference_sha256);
    ensure!(decode.kl_kind == prefill.kl_kind,
        "full-decode and full-prefill kl_kind differ ({} vs {})", decode.kl_kind, prefill.kl_kind);
    ensure!(decode.verify_rows == prefill.verify_rows,
        "full-decode and full-prefill verify_rows differ ({:?} vs {:?})", decode.verify_rows, prefill.verify_rows);
    ensure!(decode.dataset == prefill.dataset, "full-decode and full-prefill dataset identity differ");
    ensure!(serde_json::to_value(&decode.reference_selection)? == serde_json::to_value(&prefill.reference_selection)?,
        "full-decode and full-prefill reference_selection differ");
    ensure_server_identity(&decode.engine, &decode.settings, &prefill.engine, &prefill.settings)?;
    ensure!(decode.floor_top1.to_bits() == prefill.floor_top1.to_bits()
        && decode.floor_kl.to_bits() == prefill.floor_kl.to_bits(),
        "full-decode and full-prefill expectation floors differ");
    ensure!(serde_json::to_value(&decode.precision)? == serde_json::to_value(&prefill.precision)?,
        "full-decode and full-prefill precision metadata differ");
    ensure!(decode.tripwire_expect == prefill.tripwire_expect,
        "full-decode and full-prefill tripwire expectations differ");

    let dataset = decode.dataset.as_ref().context("missing dataset identity")?;
    let repo = dataset["repository"].as_str().context("dataset missing repository")?;
    let revision = dataset["revision"].as_str().context("dataset missing revision")?;
    let config = dataset["config"].as_str().context("dataset missing config")?;
    crate::fidelity_dataset::ensure_valid_publication(repo, revision, config)?;

    let settings_arr = decode.settings.get("settings")
        .context("full run settings missing resolved settings list")?;
    let parsed_settings: Vec<crate::report::Setting> = serde_json::from_value(settings_arr.clone())
        .context("cannot parse server settings for prefill admission check")?;
    ensure!(crate::fidelity_dataset::prefill_admitted(&parsed_settings),
        "Standard-v2 decode+prefill derivation requires streamed prefill scoring admission");
    Ok(())
}

type RowKey = (String, String, String, String, usize);

fn row_key(p: &crate::reference::Position) -> RowKey {
    (p.window.clone(), p.block.clone(), p.bucket.clone(), p.role.clone(), p.position)
}

fn load_and_verify_reference(
    args: &DeriveStandardArgs,
    full_decode: &Run,
    decode_keys: &std::collections::BTreeSet<RowKey>,
) -> Result<(Vec<String>, Vec<String>, Value)> {
    let dataset = full_decode.dataset.as_ref().context("missing dataset identity")?;
    let repo = dataset["repository"].as_str().context("dataset missing repository")?;
    let revision = dataset["revision"].as_str().context("dataset missing revision")?;
    let config = dataset["config"].as_str().context("dataset missing config")?;
    let cache = args.dataset_cache.clone()
        .or_else(|| std::env::var_os("CUTEAFD_FIDELITY_CACHE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/cuteafd/fidelity"));
    let (reference, digest, manifest_dataset) = match crate::fidelity_dataset::load_cached(&cache, repo, revision, config)? {
        Some(loaded) => loaded,
        None => bail!(
            "authentic sealed offline manifest for {repo}@{revision}/{config} not found in {} \
             (pass --dataset-cache or populate $CUTEAFD_FIDELITY_CACHE; refusing unverified derivation)",
            cache.display()
        ),
    };

    ensure!(digest == full_decode.reference_sha256,
        "reference sha256 ({digest}) differs from full runs ({})", full_decode.reference_sha256);
    let expected_set_sha256 = if reference.set_sha256.is_empty() {
        digest.as_str()
    } else {
        reference.set_sha256.as_str()
    };
    ensure!(full_decode.set_sha256 == expected_set_sha256,
        "full runs set_sha256 ({}) differs from reference ({expected_set_sha256})", full_decode.set_sha256);

    // Bind every claimed publication metadata field in the Full runs' dataset to the manifest-derived identity.
    for field in ["repository", "revision", "config", "qualification", "root_checkpoint", "text_checkpoint"] {
        ensure!(
            dataset.get(field) == manifest_dataset.get(field),
            "full runs claimed dataset.{field} differs from authentic sealed manifest"
        );
    }
    ensure!(
        dataset == &manifest_dataset,
        "full runs claimed dataset publication metadata differs from authentic sealed manifest"
    );

    let ref_decode_windows = crate::fidelity_dataset::standard_windows(&reference, "decode", true)?;
    let ref_prefill_windows = crate::fidelity_dataset::standard_windows(&reference, "prefill", true)?;
    let decode_ids = crate::fidelity_dataset::standard_ids(&reference, "decode")?;
    let prefill_ids = crate::fidelity_dataset::standard_ids(&reference, "prefill")?;
    ensure!(ref_decode_windows.len() == decode_ids.len()
        && ref_prefill_windows.len() == prefill_ids.len(),
        "reference standard window counts differ");
    let balance = crate::fidelity_dataset::standard_balance(&reference);

    let mut ref_keys = std::collections::BTreeSet::new();
    for w in &reference.windows {
        for p in &w.positions {
            let key = (w.id.clone(), w.block.clone(), w.bucket.clone(), w.roles[p.pos].clone(), p.pos);
            ensure!(ref_keys.insert(key), "duplicate reference row {}:{}", w.id, p.pos);
        }
    }
    ensure!(decode_keys == &ref_keys,
        "full runs row coverage ({} rows) differs from authentic reference ({} rows)",
        decode_keys.len(), ref_keys.len());
    Ok((decode_ids, prefill_ids, balance))
}

fn parse_baked_code_provenance(commit: Option<&str>, dirty: Option<&str>, version: &str) -> Result<(String, bool, String)> {
    let commit = commit
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "unknown")
        .context("missing or unknown baked CUTEAFD_BUILD_COMMIT; refusing derivation without binary provenance")?;
    let dirty = match dirty.map(str::trim) {
        Some("true") => true,
        Some("false") => false,
        other => bail!(
            "missing or invalid baked CUTEAFD_BUILD_DIRTY ({other:?}); refusing derivation without binary provenance"
        ),
    };
    let version = version.trim();
    ensure!(!version.is_empty(), "missing baked CARGO_PKG_VERSION");
    Ok((commit.to_string(), dirty, version.to_string()))
}

pub(crate) fn baked_code_provenance() -> Result<(String, bool, String)> {
    // Strictly compile-time baked binary identity — immune to runtime CUTEAFD_ENGINE_COMMIT overrides.
    parse_baked_code_provenance(
        option_env!("CUTEAFD_BUILD_COMMIT"),
        option_env!("CUTEAFD_BUILD_DIRTY"),
        env!("CARGO_PKG_VERSION"),
    )
}

fn extract_subset_records(records: &[crate::reference::Position], selected_ids: &[String]) -> Result<Vec<crate::reference::Position>> {
    let mut by_window: std::collections::BTreeMap<&str, Vec<&crate::reference::Position>> = std::collections::BTreeMap::new();
    for p in records {
        by_window.entry(p.window.as_str()).or_default().push(p);
    }
    let mut out = Vec::with_capacity(selected_ids.len() * 512);
    for id in selected_ids {
        let rows = by_window.get_mut(id.as_str())
            .with_context(|| format!("missing selected Standard-v2 window {id}"))?;
        rows.sort_by_key(|p| p.position);
        out.extend(rows.iter().map(|p| (*p).clone()));
    }
    Ok(out)
}

fn ensure_verdict_equivalent(path_name: &str, derived: &crate::fidelity::Verdict, direct: &crate::fidelity::Verdict) -> Result<()> {
    ensure!(derived.pass == direct.pass,
        "derived {path_name} verdict.pass ({}) differs from direct ({})", derived.pass, direct.pass);
    ensure!(derived.scoring_policy == direct.scoring_policy,
        "derived {path_name} scoring_policy differs from direct");
    ensure!(derived.informational == direct.informational,
        "derived {path_name} verdict.informational differs from direct");
    ensure!(derived.reasons == direct.reasons,
        "derived {path_name} verdict.reasons ({:?}) differs from direct ({:?})", derived.reasons, direct.reasons);
    ensure!(derived.label == direct.label,
        "derived {path_name} verdict.label ({:?}) differs from direct ({:?})", derived.label, direct.label);
    let (a, b) = (&derived.generated, &direct.generated);
    ensure!(
        a.positions == b.positions
            && a.missing == b.missing
            && a.non_finite == b.non_finite
            && a.confident_positions == b.confident_positions
            && (a.top1 - b.top1).abs() <= 1e-12
            && (a.kl - b.kl).abs() <= 1e-12
            && (a.nll - b.nll).abs() <= 1e-12
            && (a.ref_nll - b.ref_nll).abs() <= 1e-12
            && (a.top3_contained - b.top3_contained).abs() <= 1e-12
            && (a.agree_text - b.agree_text).abs() <= 1e-12
            && match (a.confident_top1, b.confident_top1) {
                (Some(x), Some(y)) => (x - y).abs() <= 1e-12,
                (None, None) => true,
                _ => false,
            },
        "derived {path_name} verdict.generated metrics differ from direct"
    );
    Ok(())
}

fn verify_direct_path(path_name: &str, derived: &Run, direct: &Run) -> Result<usize> {
    ensure!(direct.schema == "cuteafd.fidelity.run/2"
        && direct.tier == crate::fidelity_dataset::STANDARD_TIER
        && direct.path_shape == derived.path_shape,
        "direct {path_name} run has incompatible schema/tier/path_shape");
    ensure!(direct.score.missing == 0,
        "direct {path_name} run is incomplete (missing = {})", direct.score.missing);
    ensure!(direct.score.non_finite == 0,
        "direct {path_name} run has non-finite rows (non_finite = {})", direct.score.non_finite);
    ensure!(direct.score.positions == direct.score.records.len(),
        "direct {path_name} score.positions ({}) != records.len() ({})",
        direct.score.positions, direct.score.records.len());
    for p in &direct.score.records {
        ensure!(p.finite && p.kl.is_finite() && p.nll.is_finite() && p.ref_nll.is_finite(),
            "direct {path_name} has non-finite record at {}:{}", p.window, p.position);
        ensure!(matches!(p.role.as_str(), "gen" | "ctx"),
            "direct {path_name} has invalid role {:?} at {}:{}", p.role, p.window, p.position);
    }

    // Strict metadata & subset identity between derived and independent direct Standard-v2 runs.
    ensure!(direct.checkpoint == derived.checkpoint,
        "direct {path_name} checkpoint ({}) differs from derived ({})", direct.checkpoint, derived.checkpoint);
    ensure!(direct.family == derived.family,
        "direct {path_name} family ({:?}) differs from derived ({:?})", direct.family, derived.family);
    ensure!(direct.set_sha256 == derived.set_sha256,
        "direct {path_name} set_sha256 differs from derived");
    ensure!(direct.reference_sha256 == derived.reference_sha256,
        "direct {path_name} reference_sha256 differs from derived");
    ensure!(direct.kl_kind == derived.kl_kind,
        "direct {path_name} kl_kind ({}) differs from derived ({})", direct.kl_kind, derived.kl_kind);
    ensure!(direct.verify_rows == derived.verify_rows,
        "direct {path_name} verify_rows ({:?}) differs from derived ({:?})", direct.verify_rows, derived.verify_rows);
    ensure!(direct.dataset == derived.dataset,
        "direct {path_name} dataset/standard_subset identity differs from derived");
    ensure!(direct.standard_balance == derived.standard_balance,
        "direct {path_name} standard_balance differs from derived");
    ensure!(serde_json::to_value(&direct.reference_selection)? == serde_json::to_value(&derived.reference_selection)?,
        "direct {path_name} reference_selection differs from derived");
    ensure_server_identity(&derived.engine, &derived.settings, &direct.engine, &direct.settings)
        .with_context(|| format!("direct {path_name} engine/settings differ from derived"))?;
    ensure!(direct.floor_top1.to_bits() == derived.floor_top1.to_bits()
        && direct.floor_kl.to_bits() == derived.floor_kl.to_bits(),
        "direct {path_name} expectation floors differ from derived");
    ensure!(serde_json::to_value(&direct.precision)? == serde_json::to_value(&derived.precision)?,
        "direct {path_name} precision metadata differs from derived");
    ensure!(direct.tripwire_expect == derived.tripwire_expect,
        "direct {path_name} tripwire expectations differ from derived");

    // Complete row coverage (both ctx and gen rows must match the exact derived subset key set).
    let mut derived_all_keys = std::collections::BTreeSet::new();
    for p in &derived.score.records {
        ensure!(derived_all_keys.insert(row_key(p)), "duplicate derived {path_name} row {}:{}", p.window, p.position);
    }
    let mut direct_all_keys = std::collections::BTreeSet::new();
    for p in &direct.score.records {
        ensure!(direct_all_keys.insert(row_key(p)), "duplicate direct {path_name} row {}:{}", p.window, p.position);
    }
    ensure!(derived_all_keys == direct_all_keys,
        "direct {path_name} row coverage ({} rows) differs from derived ({} rows)",
        direct_all_keys.len(), derived_all_keys.len());

    let derived_verdict = crate::fidelity::verdict(derived);
    let direct_verdict = crate::fidelity::verdict(direct);
    ensure_verdict_equivalent(path_name, &derived_verdict, &direct_verdict)?;

    let mut derived_gen: std::collections::BTreeMap<RowKey, &crate::reference::Position> = std::collections::BTreeMap::new();
    for p in derived.score.records.iter().filter(|p| p.role == "gen") {
        derived_gen.insert(row_key(p), p);
    }
    let mut direct_gen: std::collections::BTreeMap<RowKey, &crate::reference::Position> = std::collections::BTreeMap::new();
    for p in direct.score.records.iter().filter(|p| p.role == "gen") {
        direct_gen.insert(row_key(p), p);
    }
    ensure!(derived_gen.len() == direct_gen.len(),
        "derived {path_name} gen rows ({}) != direct ({})", derived_gen.len(), direct_gen.len());
    for (key, a) in &derived_gen {
        let b = direct_gen.get(key)
            .with_context(|| format!("direct {path_name} missing generated row {}:{}", key.0, key.4))?;
        ensure!(
            a.agree == b.agree
                && a.argmax == b.argmax
                && a.reference_argmax == b.reference_argmax
                && a.confident == b.confident
                && a.top3_contained == b.top3_contained
                && a.agree_text == b.agree_text
                && a.finite == b.finite
                && (a.kl - b.kl).abs() <= 1e-12
                && (a.nll - b.nll).abs() <= 1e-12
                && (a.ref_nll - b.ref_nll).abs() <= 1e-12,
            "derived {path_name} generated row {}:{} differs from direct", key.0, key.4
        );
    }
    Ok(derived_gen.len())
}

pub fn derive_standard(args: &DeriveStandardArgs) -> Result<bool> {
    let (full_decode, full_decode_sha256) = load_full_run(&args.full_decode, "decode-shaped")?;
    let (full_prefill, full_prefill_sha256) = load_full_run(&args.full_prefill, "prefill-shaped")?;
    ensure_full_pair_identity(&full_decode, &full_prefill)?;

    // Require exact row-key parity between full-decode and full-prefill.
    let mut decode_keys = std::collections::BTreeSet::new();
    for p in &full_decode.score.records {
        ensure!(decode_keys.insert(row_key(p)), "duplicate row {}:{} in full-decode", p.window, p.position);
    }
    let mut prefill_keys = std::collections::BTreeSet::new();
    for p in &full_prefill.score.records {
        ensure!(prefill_keys.insert(row_key(p)), "duplicate row {}:{} in full-prefill", p.window, p.position);
    }
    ensure!(decode_keys == prefill_keys,
        "full-decode ({} rows) and full-prefill ({} rows) do not cover the exact same (window, block, bucket, role, position) set",
        decode_keys.len(), prefill_keys.len());

    // Fail-closed: always verify coverage and split against the authentic sealed offline reference.
    let (decode_ids, prefill_ids, balance) = load_and_verify_reference(args, &full_decode, &decode_keys)?;

    let split_mode = format!("{} decode / {} prefill", decode_ids.len(), prefill_ids.len());
    let mut std_dataset = full_decode.dataset.clone().unwrap();
    std_dataset["standard_subset"] = json!({
        "version": crate::fidelity_dataset::STANDARD_TIER,
        "sha256": crate::fidelity_dataset::STANDARD_SPLIT_SHA256,
        "mode": split_mode,
        "decode": decode_ids,
        "prefill": prefill_ids,
    });

    let std_decode_records = extract_subset_records(&full_decode.score.records, &decode_ids)?;
    let std_prefill_records = extract_subset_records(&full_prefill.score.records, &prefill_ids)?;

    let mut std_decode = full_decode.clone();
    std_decode.tier = crate::fidelity_dataset::STANDARD_TIER.into();
    std_decode.dataset = Some(std_dataset.clone());
    std_decode.standard_balance = Some(balance.clone());
    std_decode.score = Fidelity::from_records(std_decode_records);

    let mut std_prefill = full_prefill.clone();
    std_prefill.tier = crate::fidelity_dataset::STANDARD_TIER.into();
    std_prefill.dataset = Some(std_dataset.clone());
    std_prefill.standard_balance = Some(balance.clone());
    std_prefill.score = Fidelity::from_records(std_prefill_records);

    let decode_verdict = crate::fidelity::verdict(&std_decode);
    let prefill_verdict = crate::fidelity::verdict(&std_prefill);

    let mut verified_direct = Value::Null;
    if let Some(direct_path) = &args.verify_direct {
        let direct_bytes = std::fs::read(direct_path)
            .with_context(|| format!("cannot read --verify-direct {}", direct_path.display()))?;
        let direct_sha256 = format!("{:x}", Sha256::digest(&direct_bytes));
        let direct_val: Value = serde_json::from_slice(&direct_bytes)
            .with_context(|| format!("invalid JSON in --verify-direct {}", direct_path.display()))?;
        ensure!(direct_val.get("derived_from_full").is_none() && direct_val.get("derivation").is_none(),
            "--verify-direct {} is a derived artifact (derived_from_full/derivation present); independent direct Standard-v2 artifact required",
            direct_path.display());
        ensure!(direct_val["tier"] == crate::fidelity_dataset::STANDARD_TIER,
            "--verify-direct {} is not a {} artifact", direct_path.display(), crate::fidelity_dataset::STANDARD_TIER);
        let direct_decode: Run = serde_json::from_value(direct_val["decode"].clone())
            .context("--verify-direct missing decode run")?;
        let direct_prefill: Run = serde_json::from_value(direct_val["prefill"].clone())
            .context("--verify-direct missing prefill run")?;
        let decode_gen_rows = verify_direct_path("decode", &std_decode, &direct_decode)?;
        let prefill_gen_rows = verify_direct_path("prefill", &std_prefill, &direct_prefill)?;
        verified_direct = json!({
            "path": direct_path.display().to_string(),
            "sha256": direct_sha256,
            "decode_gen_rows": decode_gen_rows,
            "prefill_gen_rows": prefill_gen_rows,
            "exact_match": true,
        });
    }

    let (code_commit, code_dirty, code_version) = baked_code_provenance()?;
    let mut output = crate::panels::fidelity::record(&std_decode, None);
    for (key, value) in crate::panels::fidelity::record(&std_prefill, None).as_object().unwrap() {
        if key.starts_with("prefill") {
            output[key] = value.clone();
        }
    }
    output["derived_from_full"] = json!(true);
    let mut derivation = json!({
        "derived_from_full": true,
        "full_decode_path": args.full_decode.display().to_string(),
        "full_decode_sha256": full_decode_sha256,
        "full_prefill_path": args.full_prefill.display().to_string(),
        "full_prefill_sha256": full_prefill_sha256,
        "dataset": std_dataset,
        "standard_subset": std_dataset["standard_subset"],
        "code_commit": code_commit,
        "code_dirty": code_dirty,
        "code_version": code_version,
        "reference_verified": true,
    });
    if !verified_direct.is_null() {
        derivation["verified_direct"] = verified_direct;
    }
    output["derivation"] = derivation;

    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.out, serde_json::to_vec_pretty(&output)?)?;

    eprintln!(
        "derived standard-v2 (derived_from_full=true, reference_verified=true): \
         decode gen {} rows top1 {:.2}% KL {:.6} pass={} | \
         prefill gen {} rows top1 {:.2}% KL {:.6} pass={}",
        decode_verdict.generated.positions, 100.0 * decode_verdict.generated.top1,
        decode_verdict.generated.kl, decode_verdict.pass,
        prefill_verdict.generated.positions, 100.0 * prefill_verdict.generated.top1,
        prefill_verdict.generated.kl, prefill_verdict.pass,
    );
    Ok(decode_verdict.pass && prefill_verdict.pass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn parse(extra: &[&str]) -> RunArgs {
        let mut argv = vec!["fidelity", "run", "--arm", "baseline", "--out", "run.json"];
        argv.extend_from_slice(extra);
        let Action::Run(args) = Cli::try_parse_from(argv).unwrap().args.action else { panic!("run action") };
        args
    }

    #[test]
    fn strict_identity_reports_changed_fields_without_values() {
        let before = json!({"settings": [{"name": "route-source", "value": "replicated"}], "build": "old"});
        assert!(ensure_server_identity("engine", &before, "engine", &before).is_ok());
        let after = json!({"settings": [{"name": "route-source", "value": "broadcast"}], "build": "new"});
        let error = ensure_server_identity("engine", &before, "other", &after).unwrap_err().to_string();
        assert!(error.contains("engine, server.build, server.settings[0:route-source].value"), "{error}");
        assert!(!error.contains("replicated") && !error.contains("broadcast"));
        for after in [json!({}), json!({"settings": before["settings"], "build": "old", "new_field": 1}),
            json!({"settings": [{"name": "route-source", "value": "replicated", "counter": 1}], "build": "old"})] {
            assert!(ensure_server_identity("engine", &before, "engine", &after).is_err());
        }
    }

    #[test]
    fn discovery_sends_inline_api_key() { discovery_authentication(false); }

    #[test]
    fn discovery_sends_file_api_key() { discovery_authentication(true); }

    #[test]
    fn scoring_discovery_requires_an_explicit_streamed_capability() {
        for family in ["deepseek_v41", "kimi_k3", "glm5", "unknown"] {
            for capability in [Value::Null, json!(false), json!(true), json!("unknown")] {
                assert!(!discovered_prefill_scoring(&json!({"family": family, "prefill_scoring": capability})));
            }
            assert!(discovered_prefill_scoring(&json!({"family": family, "prefill_scoring": "streamed"})));
        }
        assert!(!discovered_prefill_scoring(&json!({})));
    }

    fn fixture_run(args: &RunArgs) -> Run {
        let report = crate::sample::full_report();
        let panel = report.panel("fidelity").unwrap().latest().unwrap();
        let mut run: Run = serde_json::from_value(panel["decode"].clone()).unwrap();
        run.verify_rows = args.verify_rows.first().copied();
        run.path_shape = format!("{}-shaped", args.score_path);
        run.tier = args.tier.clone();
        run
    }

    #[test]
    fn verify_widths_parse_and_validate_before_network() {
        assert!(parse(&[]).verify_rows.is_empty());
        assert_eq!(parse(&["--verify-rows", "16"]).verify_rows, [16]);
        assert_eq!(parse(&["--verify-rows", "1,2,4,8,16"]).verify_rows, [1,2,4,8,16]);
        for (widths, message) in [("0,1", "positive"), ("1,2,1", "distinct")] {
            let args = parse(&["--verify-rows", widths, "--url", "http://127.0.0.1:1"]);
            assert!(run(&args).unwrap_err().to_string().contains(message));
        }
        let args = parse(&["--tier", "full", "--score-path", "prefill", "--verify-rows", "1"]);
        assert!(run(&args).unwrap_err().to_string().contains("requires decode"));
        for widths in ["", "1,,2", "no", "-1"] {
            assert!(Cli::try_parse_from(["fidelity", "run", "--arm", "a", "--out", "r", "--verify-rows", widths]).is_err());
        }
    }

    #[test]
    fn sweep_runs_ordered_widths_and_prefill_once_with_disjoint_dumps() {
        let args = parse(&["--tier", "standard", "--verify-rows", "4,1,16", "--dump-dir", "dumps"]);
        let mut seen = Vec::new();
        let runs = run_series(&args, true, |one| {
            seen.push((one.verify_rows.clone(), one.score_path.clone(), one.dump_dir.clone()));
            Ok(fixture_run(one))
        }).unwrap();
        assert_eq!(seen, vec![
            (vec![4], "decode".into(), Some(PathBuf::from("dumps/verify-rows-4"))),
            (vec![1], "decode".into(), Some(PathBuf::from("dumps/verify-rows-1"))),
            (vec![16], "decode".into(), Some(PathBuf::from("dumps/verify-rows-16"))),
            (vec![], "prefill".into(), Some(PathBuf::from("dumps"))),
        ]);
        let output = run_output(&args, &runs);
        assert_eq!(output["schema"], "cuteafd.fidelity.width-sweep/1");
        assert_eq!(output["verify_rows"], json!([4,1,16]));
        assert_eq!(output["runs"].as_array().unwrap().len(), 4);
        assert!(output["runs"][3]["verify_rows"].is_null());
    }

    #[test]
    fn sweep_stops_on_error_and_rejects_changed_settings() {
        let args = parse(&["--verify-rows", "1,2,4"]);
        let mut seen = Vec::new();
        assert!(run_series(&args, false, |one| {
            seen.push(one.verify_rows[0]);
            if one.verify_rows == [2] { bail!("probe failed"); }
            Ok(fixture_run(one))
        }).unwrap_err().to_string().contains("probe failed"));
        assert_eq!(seen, [1,2]);
        assert!(run_series(&args, false, |one| {
            let mut run = fixture_run(one);
            run.settings = json!({"changed": one.verify_rows});
            Ok(run)
        }).unwrap_err().to_string().contains("server.changed[0]"));
    }

    #[test]
    fn legacy_single_width_keeps_output_and_dump_shape() {
        for widths in [vec![], vec!["--verify-rows", "16"]] {
            let mut args = parse(&widths);
            args.dump_dir = Some(PathBuf::from("dumps"));
            let runs = run_series(&args, false, |one| {
                assert_eq!(one.dump_dir, args.dump_dir);
                Ok(fixture_run(one))
            }).unwrap();
            assert_eq!(runs.len(), 1);
            assert_eq!(run_output(&args, &runs), json!(runs[0]));
            args.tier = "standard".into();
            let runs = run_series(&args, true, |one| Ok(fixture_run(one))).unwrap();
            let output = run_output(&args, &runs);
            assert!(output["decode"].is_object());
            assert!(output["prefill"].is_object());
            assert!(output["schema"].is_null());
        }
    }

    #[test]
    fn minimax_output_keeps_both_paths_and_explicit_policy() {
        for extra in [vec![], vec!["--verify-rows", "4,16"]] {
            let args = parse(&[vec!["--tier", "standard"], extra].concat());
            let runs = run_series(&args, true, |one| {
                let mut run = fixture_run(one);
                run.family = Some("minimax_m3".into());
                Ok(run)
            }).unwrap();
            let output = run_output(&args, &runs);
            if args.verify_rows.len() > 1 {
                let reports = output["reports"].as_array().unwrap();
                assert_eq!(reports.len(), 3);
                assert_eq!(reports[2]["prefill_verdict"]["scoring_policy"], "minimax-generated-aggregate");
            } else {
                assert!(output["decode"].is_object());
                assert!(output["prefill"].is_object());
                for key in ["verdict", "prefill_verdict"] {
                    assert_eq!(output[key]["scoring_policy"], "minimax-generated-aggregate");
                    assert!(output[key]["context"].is_object());
                }
            }
        }
    }

    #[test]
    fn api_key_file_validates_without_disclosing_contents() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("key");
        let args = parse(&["--api-key-file", path.to_str().unwrap(), "--url", "http://127.0.0.1:1"]);
        assert!(run(&args).unwrap_err().to_string().contains("cannot read --api-key-file"));
        std::fs::write(&path, "  unit-test-key\n").unwrap();
        assert_eq!(api_key(&args).unwrap().as_deref(), Some("unit-test-key"));
        for invalid in ["", " \n", "secret key", "secret\0key"] {
            std::fs::write(&path, invalid).unwrap();
            let error = run(&args).unwrap_err().to_string();
            assert!(error.contains("API key must be non-empty"));
            assert!(!error.contains("secret"));
        }
        let mut ambiguous = args.clone();
        ambiguous.api_key = Some("inline-secret".into());
        assert!(api_key(&ambiguous).unwrap_err().to_string().contains("conflicts"));
        assert!(Cli::try_parse_from(["fidelity", "run", "--arm", "a", "--out", "r",
            "--api-key", "inline-secret", "--api-key-file", "key"]).is_err());
        assert_eq!(api_key(&parse(&[])).unwrap(), None);
    }

    fn discovery_authentication(file: bool) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for path in ["/v1/models", "/v1/bench/status"] {
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                let (mut stream, _) = loop {
                    match listener.accept() {
                        Ok(connection) => break connection,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(std::time::Instant::now() < deadline, "discovery request timed out");
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(error) => panic!("{error}"),
                    }
                };
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(line.trim(), format!("GET {path} HTTP/1.1"));
                let mut authenticated = false;
                loop {
                    line.clear();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" { break; }
                    authenticated |= line.trim().eq_ignore_ascii_case("authorization: Bearer unit-test-key");
                }
                assert!(authenticated, "{path} missing API key");
                let body = if path == "/v1/models" { r#"{"data":[{"id":"test/model"}]}"# } else { "{}" };
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let temp = tempfile::tempdir().unwrap();
        let key_file = temp.path().join("key");
        std::fs::write(&key_file, "unit-test-key\n").unwrap();
        let args = if file { parse(&["--url", &url, "--api-key-file", key_file.to_str().unwrap()]) }
            else { parse(&["--url", &url, "--api-key", "unit-test-key"]) };
        let error = run(&args).unwrap_err();
        server.join().unwrap();
        assert!(error.to_string().contains("no verified published fidelity config for test/model; missing base_model card"), "{error:#}");
    }

    #[test]
    fn cli_creates_dump_parent_before_authenticated_discovery() {
        let temp = tempfile::tempdir().unwrap();
        let dump = temp.path().join("new/arm/dump");
        let args = parse(&["--dump-dir", dump.to_str().unwrap(), "--url", "http://127.0.0.1:1"]);
        assert!(run(&args).is_err());
        assert!(dump.is_dir());
        assert!(!dump.join("window-000").exists());
    }

    #[test]
    fn explicit_dataset_overrides_rejected_ancestry_but_defaults_fail_before_network() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("README.md"), "---\nbase_model: [broken\n---\n").unwrap();
        std::fs::write(temp.path().join("config.json"), "{}").unwrap();
        let model_record = json!({"snapshot":temp.path()});
        let args = parse(&[]);
        let error = run_with(&args, "test/quant", &model_record, |_| panic!("unexpected probe"), |_, _, _| {}).unwrap_err();
        assert!(error.to_string().contains("malformed model-card YAML"));
        let args = parse(&["--dataset-config", "explicit", "--dataset-revision", "not-immutable"]);
        let error = run_with(&args, "test/quant", &model_record, |_| panic!("unexpected probe"), |_, _, _| {}).unwrap_err();
        assert!(error.to_string().contains("immutable lowercase 40-hex"), "{error}");
        assert_eq!(dataset_source_with(&args, None).unwrap().unwrap().2, "explicit");
    }

    #[test]
    fn dump_parent_is_created_without_creating_or_replacing_window_leaves() {
        let temp = tempfile::tempdir().unwrap();
        let dump = temp.path().join("new/arm/dump");
        let args = parse(&["--dump-dir", dump.to_str().unwrap()]);
        prepare_dump_dir(&args).unwrap();
        assert!(dump.is_dir());
        assert_eq!(std::fs::read_dir(&dump).unwrap().count(), 0);
        let leaf = dump.join("window-000");
        std::fs::create_dir(&leaf).unwrap();
        std::fs::write(leaf.join("sealed"), b"unchanged").unwrap();
        prepare_dump_dir(&args).unwrap();
        assert_eq!(std::fs::read(leaf.join("sealed")).unwrap(), b"unchanged");
    }

    #[test]
    fn unusable_dump_parent_fails_with_path_before_any_probe_or_network_request() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("not-a-directory");
        std::fs::write(&file, b"keep").unwrap();
        let dump = file.join("dump");
        let args = parse(&["--dump-dir", dump.to_str().unwrap(), "--url", "http://127.0.0.1:1"]);
        let mut requests = 0;
        let error = run_with(&args, "test", &json!({}), |_| {
            requests += 1;
            bail!("unexpected probe")
        }, |_, _, _| {}).unwrap_err();
        assert!(error.to_string().contains(dump.to_str().unwrap()));
        assert_eq!(requests, 0);
        assert!(run(&args).unwrap_err().to_string().contains(dump.to_str().unwrap()));
        assert_eq!(std::fs::read(file).unwrap(), b"keep");
    }

    #[test]
    fn explicit_context_only_quick_references_keep_diagnostic_sanity_verdict() {
        let score = Fidelity::from_records(vec![crate::reference::Position {
            window: "legacy".into(), block: "E".into(), bucket: "0-2K".into(), role: "ctx".into(),
            position: 1, agree: true, confident: true, top3_contained: true, agree_text: true,
            finite: true, kl: 0.0, nll: 0.5, ref_nll: 0.5, argmax: 1, reference_argmax: 1,
        }]);
        let mut run = Run { schema: "cuteafd.fidelity.run/2".into(), arm: "test".into(), family: None,
            checkpoint: "test".into(), set_sha256: "set".into(), reference_sha256: "ref".into(),
            tier: "quick".into(), path_shape: "decode-shaped".into(), kl_kind: "top32-plus-tail".into(),
            verify_rows: None, dataset: None, reference_selection: None, standard_balance: None, engine: "test".into(), settings: json!({}), seconds: 0.0,
            score, floor_top1: 0.9, floor_kl: 0.06, precision: None, tripwire_expect: None };
        assert!(run_pass(&run));
        run.score.missing = 1; assert!(!run_pass(&run));
        run.score.missing = 0; run.score.non_finite = 1; assert!(!run_pass(&run));
        run.score.non_finite = 0; run.dataset = Some(json!({})); assert!(!run_pass(&run));
    }

    #[test]
    fn standard_parses_and_uses_the_same_published_default() {
        let standard = parse(&["--tier", "standard"]);
        assert_eq!(standard.tier,"standard");
        assert_eq!(dataset_source(&standard,"Qwen/Qwen3.8-Flash-Next-FP8").unwrap(),
            dataset_source(&parse(&["--tier","full"]),"Qwen/Qwen3.8-Flash-Next-FP8").unwrap());
    }

    #[test]
    fn paired_cli_accepts_both_standard_report_paths() {
        let report = crate::sample::full_report();
        let panel = report.panel("fidelity").unwrap().latest().unwrap();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("standard.json");
        std::fs::write(&path,serde_json::to_vec(panel).unwrap()).unwrap();
        for score_path in ["decode","prefill"] {
            let args = Cli::try_parse_from(["fidelity","compare",path.to_str().unwrap(),path.to_str().unwrap(),
                "--score-path",score_path,"--bootstrap","100"]).unwrap().args;
            assert!(execute(args).unwrap());
        }
    }

    #[test]
    fn verified_full_default_preserves_quick_and_local_sources() {
        let full = parse(&["--tier", "full"]);
        assert_eq!(dataset_source(&full, "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::REVISION, crate::fidelity_dataset::CONFIG)));
        assert_eq!(dataset_source(&parse(&[]), "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), dataset_source(&full, "deepseek-ai/DeepSeek-V4.1-Flash").unwrap());
        assert_eq!(dataset_source(&parse(&["--tier", "full", "--reference", "reference.json"]), "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), None);
        assert_eq!(dataset_source(&parse(&["--tier", "full", "--rows", "rows"]), "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), None);
        assert_eq!(dataset_source(&parse(&["--tier", "full", "--dataset"]), "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), dataset_source(&full, "deepseek-ai/DeepSeek-V4.1-Flash").unwrap());
    }

    #[test]
    fn flash_publication_default_is_family_specific_and_overrides_fail_closed() {
        let args = parse(&["--tier", "full"]);
        assert_eq!(dataset_source(&args, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").unwrap(),
            Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::FLASH_REVISION,
                crate::fidelity_dataset::FLASH_CONFIG)));
        assert!(dataset_source(&args, "unknown/model").is_err());
        assert_eq!(dataset_source(&parse(&[]), "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").unwrap(), dataset_source(&args, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").unwrap());
        let explicit = parse(&["--tier", "full", "--dataset", "other/repo"]);
        assert!(dataset_source(&explicit, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").is_err());
        let explicit = parse(&["--tier", "full", "--dataset-config", "other-config"]);
        assert!(dataset_source(&explicit, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").is_err());
    }

    #[test]
    fn mimo_pro_publication_is_checkpoint_specific_for_every_tier() {
        let model = "XiaomiMiMo/MiMo-V2.6-Pro-MOPD";
        for tier in ["quick", "standard", "full"] {
            let args = parse(&["--tier", tier]);
            assert_eq!(dataset_source(&args, model).unwrap(),
                Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::MIMO_PRO_REVISION,
                    crate::fidelity_dataset::MIMO_PRO_CONFIG)));
            assert_ne!(dataset_source(&args, model).unwrap(),
                dataset_source(&args, "XiaomiMiMo/MiMo-V2.6-Flash-MOPD").unwrap());
            for other in ["mimo_v2", "XiaomiMiMo/MiMo-V2.6-Pro-RL", "XiaomiMiMo/MiMo-V2.6-Pro-MOPD-speculator"] {
                assert!(dataset_source(&args, other).is_err(), "{other}");
            }
        }
        for local_flag in ["--reference", "--rows"] {
            assert_eq!(dataset_source(&parse(&[local_flag, "local"]), model).unwrap(), None);
        }
        assert!(dataset_source(&parse(&["--dataset", "other/repo"]), model).is_err());
        assert!(dataset_source(&parse(&["--dataset-config", "other-config"]), model).is_err());
        let media = parse(&["--tier", "full", "--dataset-config", crate::fidelity_dataset::MIMO_PRO_MEDIA_CONFIG,
            "--dataset-revision", crate::fidelity_dataset::MIMO_PRO_MEDIA_REVISION, "--media-root", "fixtures"]);
        assert_eq!(dataset_source(&media, model).unwrap(), Some((crate::fidelity_dataset::REPOSITORY,
            crate::fidelity_dataset::MIMO_PRO_MEDIA_REVISION, crate::fidelity_dataset::MIMO_PRO_MEDIA_CONFIG)));
    }

    #[test]
    fn glm_flash_publication_default_matches_the_base_and_quants() {
        let model = "zai-org/GLM-5.3-Flash";
        let full = parse(&["--tier", "full"]);
        assert_eq!(dataset_source(&full, model).unwrap(),
            Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::GLMF_REVISION,
                crate::fidelity_dataset::GLMF_CONFIG)));
        assert_eq!(dataset_source(&parse(&[]), model).unwrap(), dataset_source(&full, model).unwrap());
        for local_flag in ["--reference", "--rows"] {
            assert_eq!(dataset_source(&parse(&["--tier", "full", local_flag, "local"]), model).unwrap(), None);
        }
        for quant in ["zai-org/GLM-5.3-Flash-BF16", "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8",
            "wrldsuksgo2mars--GLM-5.3-Flash-EXL3-K3.25-Core-FP8"] {
            assert_eq!(dataset_source(&full, quant).unwrap(), dataset_source(&full, model).unwrap());
        }
        for other in ["zai-org/GLM-5.3-Flashlight", "RedHatAI/GLM-5.3-Flash-speculator.dspark-preview"] {
            assert!(dataset_source(&full, other).is_err());
        }
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset", "other/repo"]), model).is_err());
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset-config", "other-config"]), model).is_err());
    }

    #[test]
    fn qwen_publication_default_matches_the_base_and_quants() {
        let model = "Qwen/Qwen3.8-Flash-Next-FP8";
        let full = parse(&["--tier", "full"]);
        assert_eq!(dataset_source(&full, model).unwrap(),
            Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::QWEN_REVISION,
                crate::fidelity_dataset::QWEN_CONFIG)));
        assert_eq!(dataset_source(&parse(&[]), model).unwrap(), dataset_source(&full, model).unwrap());
        for local_flag in ["--reference", "--rows"] {
            assert_eq!(dataset_source(&parse(&["--tier", "full", local_flag, "local"]), model).unwrap(), None);
        }
        for quant in ["Qwen/Qwen3.8-Flash-Next", "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1",
            "wrldsuksgo2mars--Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1"] {
            assert_eq!(dataset_source(&full, quant).unwrap(), dataset_source(&full, model).unwrap());
        }
        for other in ["Qwen/Qwen3.8-Flash", "Qwen/Qwen3.8-Flash-NextGen", "Qwen/Qwen3.8-Flash-Next-speculator"] {
            assert!(dataset_source(&full, other).is_err());
        }
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset", "other/repo"]), model).is_err());
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset-config", "other-config"]), model).is_err());
    }

    #[test]
    fn v4_flash_publication_default_matches_the_pinned_base_and_quants() {
        let model = "deepseek-ai/DeepSeek-V4-Flash-0731";
        let full = parse(&["--tier", "full"]);
        assert_eq!(dataset_source(&full, model).unwrap(),
            Some((crate::fidelity_dataset::REPOSITORY, crate::fidelity_dataset::V4FLASH_REVISION,
                crate::fidelity_dataset::V4FLASH_CONFIG)));
        assert_eq!(dataset_source(&parse(&[]), model).unwrap(), dataset_source(&full, model).unwrap());
        for local_flag in ["--reference", "--rows"] {
            assert_eq!(dataset_source(&parse(&["--tier", "full", local_flag, "local"]), model).unwrap(), None);
        }
        for quant in ["wrldsuksgo2mars/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1",
            "wrldsuksgo2mars--DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1",
            "wrldsuksgo2mars/DeepSeek-V4-Flash-0731-NVFP4-v1"] {
            assert_eq!(dataset_source(&full, quant).unwrap(), dataset_source(&full, model).unwrap());
        }
        for other in ["deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Pro-0731",
            "deepseek-ai/DeepSeek-V4.1-Flashlight", "deepseek-ai/DeepSeek-V4-Flash-07310",
            "RedHatAI/DeepSeek-V4-Flash-0731-speculator", "other/DeepSeek-V4-Flash-0731-DFlash2"] {
            assert!(dataset_source(&full, other).is_err(), "{other}");
        }
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset", "other/repo"]), model).is_err());
        assert!(dataset_source(&parse(&["--tier", "full", "--dataset-config", "other-config"]), model).is_err());
        let reference: Reference = serde_json::from_value(json!({"name":"test", "models":[model],
            "checkpoint":model, "vocab":129280, "expect":{"top1_min":0.94,"kl_max":0.04}})).unwrap();
        let quant = "wrldsuksgo2mars/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1";
        assert!(validate_served_reference(&reference, quant, true).is_ok());
        assert!(validate_served_reference(&reference, quant, false).is_err());
        assert!(validate_served_reference(&reference, "deepseek-ai/DeepSeek-V4-Pro-0731", true).is_err());
        assert!(validate_served_reference(&reference, "deepseek-ai/DeepSeek-V4.1-Flash", true).is_err());
    }

    #[test]
    fn published_model_level_reference_accepts_quants_but_local_sources_remain_exact() {
        let qwen: Reference = serde_json::from_value(json!({"name":"test", "models":["Qwen/Qwen3.8-Flash-Next-FP8"],
            "checkpoint":"Qwen/Qwen3.8-Flash-Next-FP8", "vocab":248320,
            "expect":{"top1_min":0.94,"kl_max":0.04}})).unwrap();
        let quant = "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1";
        assert!(validate_served_reference(&qwen, quant, true).is_ok());
        assert!(validate_served_reference(&qwen, quant, false).is_err());
        assert!(validate_served_reference(&qwen, "zai-org/GLM-5.3-Flash", true).is_err());
        let glm: Reference = serde_json::from_value(json!({"name":"test", "models":["zai-org/GLM-5.3-Flash"],
            "checkpoint":"zai-org/GLM-5.3-Flash", "vocab":154880,
            "expect":{"top1_min":0.93,"kl_max":0.05}})).unwrap();
        assert!(validate_served_reference(&glm, "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8", true).is_ok());
        assert!(validate_served_reference(&glm, quant, true).is_err());
    }

    #[test]
    fn explicit_repo_and_revision_override_only_the_dataset_source() {
        let args = parse(&["--tier", "full", "--dataset", "other/repo", "--dataset-revision", "1111111111111111111111111111111111111111"]);
        assert_eq!(dataset_source(&args, "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), Some(("other/repo", "1111111111111111111111111111111111111111", crate::fidelity_dataset::CONFIG)));
        let args = parse(&["--tier", "full", "--dataset-revision", "2222222222222222222222222222222222222222"]);
        assert_eq!(dataset_source(&args, "deepseek-ai/DeepSeek-V4.1-Flash").unwrap(), Some((crate::fidelity_dataset::REPOSITORY, "2222222222222222222222222222222222222222", crate::fidelity_dataset::CONFIG)));
        assert_eq!(dataset_source(&parse(&["--dataset-revision", "main"]), "deepseek-ai/DeepSeek-V4.1-Flash").unwrap().unwrap().1, "main");
        for local_flag in ["--reference", "--rows"] {
            assert!(Cli::try_parse_from(["fidelity", "run", "--arm", "baseline", "--out", "run.json",
                "--tier", "full", "--dataset", crate::fidelity_dataset::REPOSITORY, local_flag, "local"]).is_err());
        }
    }

    fn build_synthetic_safetensors() -> Vec<u8> {
        let n = 512usize;
        let k = 1024usize;
        let mut data = Vec::with_capacity(n * (4 + 4 + 1 + k * 4 + k * 2 + 4 + 4));
        let mut header = serde_json::Map::new();
        let mut push = |name: &str, dtype: &str, shape: Value, bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}));
        };
        let positions: Vec<u8> = (1u32..=n as u32).flat_map(u32::to_le_bytes).collect();
        push("positions", "U32", json!([n]), &positions);
        let next_ids: Vec<u8> = std::iter::repeat(42u32).take(n).flat_map(u32::to_le_bytes).collect();
        push("next_token_ids", "U32", json!([n]), &next_ids);
        let roles: Vec<u8> = (1..=n).map(|pos| u8::from(pos > 256)).collect();
        push("roles", "U8", json!([n]), &roles);
        let mut top_ids = Vec::with_capacity(n * k * 4);
        for _ in 0..n {
            for id in 0u32..k as u32 {
                top_ids.extend_from_slice(&id.to_le_bytes());
            }
        }
        push("top_ids", "U32", json!([n, k]), &top_ids);
        // IEEE-754 binary16 for -8.0: sign=1, exp=18 (18-15=3 => 2^3=8), mantissa=0 => 0xc800.
        let lp_bytes = 0xc800u16.to_le_bytes();
        let mut top_lps = Vec::with_capacity(n * k * 2);
        for _ in 0..(n * k) {
            top_lps.extend_from_slice(&lp_bytes);
        }
        push("top_log_probs", "F16", json!([n, k]), &top_lps);
        let tails: Vec<u8> = std::iter::repeat(-1.0f32).take(n).flat_map(f32::to_le_bytes).collect();
        push("tail_log_mass", "F32", json!([n]), &tails);
        let next_lps: Vec<u8> = std::iter::repeat(-0.4f32).take(n).flat_map(f32::to_le_bytes).collect();
        push("next_token_log_prob", "F32", json!([n]), &next_lps);

        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        out
    }

    fn build_sealed_cache_fixture(
        dir: &std::path::Path,
    ) -> (PathBuf, String, Reference, Vec<crate::reference::Position>) {
        let split = crate::fidelity_dataset::split();
        let all_ids: Vec<&str> = split.decode.iter().chain(&split.prefill).map(String::as_str).collect();
        let set_sha256 = "a".repeat(64);
        let revision = "1".repeat(40);
        let config = "qwen4-v2_synthetic_test";
        let repo_dir = crate::fidelity_dataset::REPOSITORY.replace('/', "--");
        let cache_root = dir.join("sealed-cache");
        let base = cache_root.join(repo_dir).join(&revision).join(config);
        std::fs::create_dir_all(base.join("tensors")).unwrap();

        let tensor_bytes = build_synthetic_safetensors();
        let tensor_sha256 = format!("{:x}", Sha256::digest(&tensor_bytes));
        std::fs::write(base.join("tensors/shared.safetensors"), &tensor_bytes).unwrap();

        let mut panel_windows = Vec::with_capacity(all_ids.len());
        let mut manifest_files = Vec::with_capacity(all_ids.len());
        let mut records = Vec::with_capacity(all_ids.len() * 512);
        for (wi, &id) in all_ids.iter().enumerate() {
            let block = if id == "legacy" {
                "E"
            } else {
                match &id[..1] {
                    "a" => "A",
                    "b" => "B",
                    "c" => "C",
                    "d" => "D",
                    "e" => "E",
                    other => panic!("unexpected prefix {other}"),
                }
            };
            let bucket = match wi % 3 {
                0 => "0-2K",
                1 => "2-8K",
                _ => "8-16K",
            };
            let mut roles = vec!["ctx".to_owned(); 513];
            for pos in 1..=512 {
                // 256 ctx + 256 gen per window => 8192 gen rows per 32-window half (>= 6500).
                let role = if pos <= 256 { "ctx" } else { "gen" };
                roles[pos] = role.to_owned();
                records.push(crate::reference::Position {
                    window: id.into(),
                    block: block.into(),
                    bucket: bucket.into(),
                    role: role.into(),
                    position: pos,
                    agree: true,
                    confident: true,
                    top3_contained: true,
                    agree_text: true,
                    finite: true,
                    kl: 0.002,
                    nll: 0.4,
                    ref_nll: 0.4,
                    argmax: 42,
                    reference_argmax: 42,
                });
            }
            panel_windows.push(json!({
                "id": id,
                "block": block,
                "bucket": bucket,
                "tokens": vec![42u32; 513],
                "roles": roles,
                "score_from": 1,
            }));
            manifest_files.push(json!({
                "window": id,
                "path": "tensors/shared.safetensors",
                "sha256": tensor_sha256,
                "bytes": tensor_bytes.len(),
                "shape": [512, 1024],
            }));
        }

        let windows_val = json!({
            "set_sha256": set_sha256,
            "quick_windows": crate::fidelity_dataset::QUICK_WINDOWS,
            "windows": panel_windows,
        });
        let windows_bytes = serde_json::to_vec(&windows_val).unwrap();
        let windows_sha256 = format!("{:x}", Sha256::digest(&windows_bytes));
        std::fs::write(base.join("windows.json"), &windows_bytes).unwrap();

        let qualification_val = json!({
            "kind": "paired",
            "set_sha256": set_sha256,
            "qualifies": true,
            "shapes": {
                "decode": {
                    "qualifies": true,
                    "pass_verdict": true,
                    "original_pass": true,
                    "delta_difference": 0.0,
                    "bound_difference": 0.0,
                },
                "prefill": {
                    "qualifies": true,
                    "pass_verdict": true,
                    "original_pass": true,
                    "delta_difference": 0.0,
                    "bound_difference": 0.0,
                },
            },
        });
        let qualification_bytes = serde_json::to_vec(&qualification_val).unwrap();
        let qualification_sha256 = format!("{:x}", Sha256::digest(&qualification_bytes));
        std::fs::write(base.join("qualification.json"), &qualification_bytes).unwrap();

        let manifest_val = json!({
            "schema": "cuteafd.fidelity.dataset/1",
            "top_k": 1024,
            "kind": "reference-top1024-plus-tail",
            "config": config,
            "checkpoint": "Qwen/Qwen3.8-Flash-Next-FP8",
            "text_checkpoint": "Qwen/Qwen3.8-Flash-Next-FP8",
            "root_checkpoint": {"id": "Qwen/Qwen3.8-Flash-Next"},
            "vocab": 2048,
            "expect": {
                "kl_max": 0.04,
                "top1_min": 0.94,
                "tripwires": {
                    "confident_top1_min": 0.96,
                    "top3_min": 0.97,
                    "confident_drop_margin": 0.01,
                    "top3_drop_margin": 0.005,
                },
            },
            "set_sha256": set_sha256,
            "windows_sha256": windows_sha256,
            "qualification_sha256": qualification_sha256,
            "files": manifest_files,
        });
        let manifest_bytes = serde_json::to_vec(&manifest_val).unwrap();
        let manifest_sha256 = format!("{:x}", Sha256::digest(&manifest_bytes));
        std::fs::write(base.join("manifest.json"), &manifest_bytes).unwrap();

        let (reference, loaded_sha, _) = crate::fidelity_dataset::load_cached(
            &cache_root, crate::fidelity_dataset::REPOSITORY, &revision, config,
        ).unwrap().expect("sealed cache fixture must load");
        assert_eq!(loaded_sha, manifest_sha256);
        (cache_root, manifest_sha256, reference, records)
    }

    fn synthetic_full_run(path_shape: &str, ref_sha256: &str, records: Vec<crate::reference::Position>) -> Run {
        Run {
            schema: "cuteafd.fidelity.run/2".into(),
            arm: "shipping-kv-baseline".into(),
            checkpoint: "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1".into(),
            family: Some("qwen4".into()),
            set_sha256: "a".repeat(64),
            reference_sha256: ref_sha256.into(),
            tier: "full".into(),
            path_shape: path_shape.into(),
            kl_kind: "qualified-top1024-plus-tail".into(),
            verify_rows: None,
            dataset: Some(json!({
                "repository": crate::fidelity_dataset::REPOSITORY,
                "revision": "1".repeat(40),
                "config": "qwen4-v2_synthetic_test",
                "qualification": "paired qualified",
                "root_checkpoint": {"id": "Qwen/Qwen3.8-Flash-Next"},
                "text_checkpoint": "Qwen/Qwen3.8-Flash-Next-FP8",
            })),
            reference_selection: Some(crate::fidelity_match::Resolution {
                reference_match: "base_model".into(),
                reference_root: "Qwen/Qwen3.8-Flash-Next".into(),
                text_checkpoint: Some("Qwen/Qwen3.8-Flash-Next-FP8".into()),
                resolved_chain: Vec::new(),
                revision: "1".repeat(40),
                config: "qwen4-v2_synthetic_test".into(),
            }),
            standard_balance: None,
            engine: "qwen4".into(),
            settings: json!({
                "model": "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1",
                "family": "qwen4",
                "snapshot": "/hf/models--qwen4/snapshots/rev1",
                "build": "test-build",
                "settings": [
                    {"name": "prefill-scoring", "value": "streamed", "default": null, "source": "resolved"},
                    {"name": "kv-cache", "value": "fp8", "default": "fp8", "source": "default"}
                ]
            }),
            seconds: if path_shape == "decode-shaped" { 100.0 } else { 110.0 },
            score: Fidelity::from_records(records),
            floor_top1: 0.94,
            floor_kl: 0.04,
            precision: Some(crate::fidelity_precision::Precision {
                expert_bpw: 4.25,
                format: "exl3".into(),
                tier: crate::fidelity_precision::Tier::Mid,
                tier_top1_min: 0.93,
                tier_kl_max: 0.05,
                reference_root_format: false,
                source: "synthetic".into(),
            }),
            tripwire_expect: Some(crate::reference::TripwireExpect {
                confident_top1_min: 0.96,
                top3_min: 0.97,
                confident_drop_margin: 0.01,
                top3_drop_margin: 0.005,
            }),
        }
    }

    /// Build an independent direct Standard-v2 artifact directly via `panels::fidelity::record`
    /// (with no `derived_from_full` or `derivation` keys, as produced by `fidelity run --tier standard`).
    fn build_independent_direct_standard(
        reference: &Reference,
        ref_sha256: &str,
        records: &[crate::reference::Position],
    ) -> Value {
        let decode_ids = crate::fidelity_dataset::standard_ids(reference, "decode").unwrap();
        let prefill_ids = crate::fidelity_dataset::standard_ids(reference, "prefill").unwrap();
        let balance = crate::fidelity_dataset::standard_balance(reference);
        let mut std_dataset = synthetic_full_run("decode-shaped", ref_sha256, Vec::new()).dataset.unwrap();
        std_dataset["standard_subset"] = json!({
            "version": crate::fidelity_dataset::STANDARD_TIER,
            "sha256": crate::fidelity_dataset::STANDARD_SPLIT_SHA256,
            "mode": format!("{} decode / {} prefill", decode_ids.len(), prefill_ids.len()),
            "decode": decode_ids,
            "prefill": prefill_ids,
        });
        let mut direct_decode = synthetic_full_run(
            "decode-shaped",
            ref_sha256,
            extract_subset_records(records, &decode_ids).unwrap(),
        );
        direct_decode.tier = crate::fidelity_dataset::STANDARD_TIER.into();
        direct_decode.dataset = Some(std_dataset.clone());
        direct_decode.standard_balance = Some(balance.clone());
        direct_decode.seconds = 51.0;

        let mut direct_prefill = synthetic_full_run(
            "prefill-shaped",
            ref_sha256,
            extract_subset_records(records, &prefill_ids).unwrap(),
        );
        direct_prefill.tier = crate::fidelity_dataset::STANDARD_TIER.into();
        direct_prefill.dataset = Some(std_dataset);
        direct_prefill.standard_balance = Some(balance);
        direct_prefill.seconds = 53.0;

        let mut report = crate::panels::fidelity::record(&direct_decode, None);
        for (key, value) in crate::panels::fidelity::record(&direct_prefill, None).as_object().unwrap() {
            if key.starts_with("prefill") {
                report[key] = value.clone();
            }
        }
        assert!(report.get("derived_from_full").is_none() && report.get("derivation").is_none());
        report
    }

    fn write_json(path: &std::path::Path, value: &impl serde::Serialize) {
        std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    }

    #[test]
    fn derive_standard_happy_path_writes_provenance_and_verifies_independent_direct() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, reference, records) = build_sealed_cache_fixture(dir.path());
        let full_decode = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
        let full_prefill = synthetic_full_run("prefill-shaped", &manifest_sha256, records.clone());
        let direct_report = build_independent_direct_standard(&reference, &manifest_sha256, &records);
        let fd_path = dir.path().join("full-decode.json");
        let fp_path = dir.path().join("full-prefill.json");
        let direct_path = dir.path().join("direct-standard.json");
        let out_path = dir.path().join("derived-standard.json");
        write_json(&fd_path, &full_decode);
        write_json(&fp_path, &full_prefill);
        write_json(&direct_path, &direct_report);

        // Verify CLI parsing accepts --dataset-cache and rejects raw --reference override.
        let parsed = Cli::try_parse_from([
            "fidelity", "derive-standard",
            "--full-decode", fd_path.to_str().unwrap(),
            "--full-prefill", fp_path.to_str().unwrap(),
            "--dataset-cache", cache_root.to_str().unwrap(),
            "--verify-direct", direct_path.to_str().unwrap(),
            "--out", out_path.to_str().unwrap(),
        ]).unwrap();
        assert!(matches!(parsed.args.action, Action::DeriveStandard { .. }));
        assert!(Cli::try_parse_from([
            "fidelity", "derive-standard",
            "--full-decode", fd_path.to_str().unwrap(),
            "--full-prefill", fp_path.to_str().unwrap(),
            "--reference", "raw.json",
            "--out", out_path.to_str().unwrap(),
        ]).is_err());

        // Proving runtime CUTEAFD_ENGINE_COMMIT override cannot alter baked derivation provenance.
        struct EnvGuard(Option<std::ffi::OsString>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                match &self.0 {
                    Some(prev) => std::env::set_var("CUTEAFD_ENGINE_COMMIT", prev),
                    None => std::env::remove_var("CUTEAFD_ENGINE_COMMIT"),
                }
            }
        }
        let _guard = EnvGuard(std::env::var_os("CUTEAFD_ENGINE_COMMIT"));
        let bogus_override = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef-dirty";
        std::env::set_var("CUTEAFD_ENGINE_COMMIT", bogus_override);
        assert_eq!(
            crate::server::build_info().commit.as_deref(),
            Some("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"),
            "sanity check: build_info() honors runtime override"
        );

        let (expected_commit, expected_dirty, expected_version) = baked_code_provenance().unwrap();
        assert_ne!(expected_commit, "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef");

        let args = DeriveStandardArgs {
            full_decode: fd_path,
            full_prefill: fp_path,
            out: out_path.clone(),
            verify_direct: Some(direct_path),
            dataset_cache: Some(cache_root),
        };
        assert!(derive_standard(&args).unwrap());

        let derived: Value = serde_json::from_slice(&std::fs::read(&out_path).unwrap()).unwrap();
        assert_eq!(derived["tier"], crate::fidelity_dataset::STANDARD_TIER);
        assert_eq!(derived["derived_from_full"], true);
        assert_eq!(derived["verdict"]["pass"], true);
        assert_eq!(derived["prefill_verdict"]["pass"], true);
        assert_eq!(derived["derivation"]["derived_from_full"], true);
        assert_eq!(derived["derivation"]["reference_verified"], true);
        assert_eq!(derived["derivation"]["code_commit"], expected_commit);
        assert_eq!(derived["derivation"]["code_dirty"], expected_dirty);
        assert_eq!(derived["derivation"]["code_version"], expected_version);
        assert_eq!(derived["derivation"]["standard_subset"]["sha256"], crate::fidelity_dataset::STANDARD_SPLIT_SHA256);
        assert_eq!(derived["derivation"]["full_decode_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(derived["derivation"]["full_prefill_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(derived["derivation"]["verified_direct"]["exact_match"], true);
        assert_eq!(derived["derivation"]["verified_direct"]["decode_gen_rows"], 8192);
        assert_eq!(derived["derivation"]["verified_direct"]["prefill_gen_rows"], 8192);
    }

    /// CONSTRUCTED TEST DATA: the constructed sealed cache under a pinned name with no pinned
    /// manifest hash, and a Full run over all of its rows. Never quality evidence.
    fn constructed_publication(dir: &std::path::Path) -> (PathBuf, Run) {
        use crate::fidelity_dataset::{GLMF_CONFIG, GLMF_REVISION, REPOSITORY};
        let root = "zai-org/GLM-5.3-Flash-BF16";
        let (cache, _, _, _) = build_sealed_cache_fixture(dir);
        let repo = cache.join(REPOSITORY.replace('/', "--"));
        std::fs::create_dir(repo.join(GLMF_REVISION)).unwrap();
        let base = repo.join(GLMF_REVISION).join(GLMF_CONFIG);
        std::fs::rename(repo.join("1".repeat(40)).join("qwen4-v2_synthetic_test"), &base).unwrap();
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(base.join("manifest.json")).unwrap()).unwrap();
        manifest["config"] = json!(GLMF_CONFIG);
        manifest["root_checkpoint"]["id"] = json!(root);
        write_json(&base.join("manifest.json"), &manifest);
        let (reference, sha256, dataset) =
            crate::fidelity_dataset::load_cached(&cache, REPOSITORY, GLMF_REVISION, GLMF_CONFIG).unwrap().unwrap();
        let records = reference.windows.iter().flat_map(|w| w.positions.iter().map(|p| crate::reference::Position {
            window: w.id.clone(), block: w.block.clone(), bucket: w.bucket.clone(), role: w.roles[p.pos].clone(),
            position: p.pos, agree: true, confident: true, top3_contained: true, agree_text: true, finite: true,
            kl: 0.002, nll: 0.4, ref_nll: -p.next_lp, argmax: p.top[0].id, reference_argmax: p.top[0].id,
        })).collect();
        let mut run = synthetic_full_run("decode-shaped", &sha256, records);
        run.dataset = Some(dataset);
        let selection = run.reference_selection.as_mut().unwrap();
        (selection.reference_root, selection.revision, selection.config) =
            (root.into(), GLMF_REVISION.into(), GLMF_CONFIG.into());
        (cache, run)
    }

    #[test]
    fn paired_evidence_runs_the_real_cli_on_real_files() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| dir.path().join(name);
        let (cache, full) = constructed_publication(dir.path());
        let mut candidate = full.clone();
        candidate.arm = "candidate".into();
        candidate.score.records.iter_mut().for_each(|p| p.nll = 0.25);
        let cli = |a: &str, b: &str, path: &str, out: &str| {
            let argv = ["fidelity".into(), "paired-evidence".into(), file(a), file(b), "--score-path".into(), path.into(),
                "--dataset-cache".into(), cache.clone(), "--out".into(), file(out)];
            execute(Cli::try_parse_from(argv).unwrap().args)
        };
        write_json(&file("a.json"), &candidate);
        write_json(&file("b.json"), &full);
        std::fs::write(file("a-pretty.json"), serde_json::to_vec_pretty(&candidate).unwrap()).unwrap();

        assert!(cli("a.json", "b.json", "decode", "one.json").unwrap());
        // An existing output is never replaced.
        let first = std::fs::read(file("one.json")).unwrap();
        assert!(format!("{:#}", cli("a-pretty.json", "b.json", "decode", "one.json").unwrap_err()).contains("cannot write a new report"));
        assert_eq!(std::fs::read(file("one.json")).unwrap(), first);
        // The same run in other bytes: another hash, the same results.
        assert!(cli("a-pretty.json", "b.json", "decode", "two.json").unwrap());
        let mut one: Value = serde_json::from_slice(&first).unwrap();
        let mut two: Value = serde_json::from_slice(&std::fs::read(file("two.json")).unwrap()).unwrap();
        for (report, input) in [(&one, "a.json"), (&two, "a-pretty.json")] {
            let sha256 = format!("{:x}", Sha256::digest(std::fs::read(file(input)).unwrap()));
            assert_eq!(report["candidate"]["sha256"], sha256);
        }
        assert_ne!(one["candidate"]["sha256"], two["candidate"]["sha256"]);
        assert_eq!(one["baseline"], two["baseline"]);
        for report in [&mut one, &mut two] {
            for key in ["path", "sha256"] { report["candidate"].as_object_mut().unwrap().remove(key); }
        }
        assert_eq!(one, two);
        assert_eq!(one["source"]["source_fields"], "official_dataset");
        assert_eq!(one["source"]["rows"], 64 * 512);
        assert_eq!(one["outcome"], "comparison_passed");
        assert_eq!(one["generated_nll"]["nll_within_limit"], true);
        assert_eq!(one["candidate"]["saved_derivation"], Value::Null);

        // A comparison that passes with the NLL over its limit never exits 0.
        let mut high = full.clone();
        high.score.records.iter_mut().filter(|p| p.block != "C").for_each(|p| p.nll = 0.5);
        write_json(&file("high.json"), &high);
        assert!(!cli("high.json", "b.json", "decode", "over.json").unwrap());
        let over: Value = serde_json::from_slice(&std::fs::read(file("over.json")).unwrap()).unwrap();
        assert_eq!((&over["outcome"], &over["report_checks_met"], &over["generated_nll"]["nll_within_limit"]),
            (&json!("comparison_passed"), &json!(false), &json!(false)));
        assert!(over["headline"].as_str().unwrap().starts_with("CHECKS NOT MET: generated-row NLL is over"));

        // A derived Standard report keeps its derivation, as saved, and each half is its own panel.
        let mut prefill = full.clone();
        prefill.path_shape = "prefill-shaped".into();
        write_json(&file("p.json"), &prefill);
        assert!(derive_standard(&DeriveStandardArgs { full_decode: file("b.json"), full_prefill: file("p.json"),
            out: file("standard.json"), verify_direct: None, dataset_cache: Some(cache.clone()) }).unwrap());
        assert!(cli("standard.json", "standard.json", "prefill", "half.json").unwrap());
        let half: Value = serde_json::from_slice(&std::fs::read(file("half.json")).unwrap()).unwrap();
        let standard: Value = serde_json::from_slice(&std::fs::read(file("standard.json")).unwrap()).unwrap();
        assert_eq!(half["panel"]["path_shape"], "prefill-shaped");
        assert_eq!(half["source"]["rows"], 32 * 512);
        assert_eq!(half["candidate"]["saved_derivation"], standard["derivation"]);

        // Bad input writes nothing.
        std::fs::write(file("cut.json"), &serde_json::to_vec(&full).unwrap()[..1000]).unwrap();
        for (a, path, wanted) in [("a.json", "prefill", "selected a decode-shaped run"),
            ("cut.json", "decode", "invalid JSON"), ("none.json", "decode", "cannot read")] {
            let message = format!("{:#}", cli(a, "b.json", path, "bad.json").expect_err(wanted));
            assert!(message.contains(wanted), "{message}");
            assert!(!file("bad.json").exists());
        }
    }

    /// CONSTRUCTED TEST DATA: this sealed dataset loads from the cache (the fixture checks that), so only
    /// the pinned-publication check can refuse it.
    #[test]
    fn paired_evidence_refuses_an_unpinned_dataset_that_loads() {
        let dir = tempfile::tempdir().unwrap();
        let (cache, sha256, _, _) = build_sealed_cache_fixture(dir.path());
        let run = synthetic_full_run("decode-shaped", &sha256, Vec::new());
        match crate::fidelity_evidence::load_sealed(&run, Some(cache.as_path())) {
            Ok(_) => panic!("unpinned dataset was accepted"),
            Err(error) => {
                let message = format!("{error:#}");
                assert!(message.contains("not a pinned publication"), "unpinned dataset: wrong message: {message}");
            }
        }
    }

    /// CONSTRUCTED TEST DATA only: saved files for the real argument parser and command. Never quality evidence.
    struct Saved { dir: tempfile::TempDir, cache: PathBuf, full: Run }
    impl Saved {
        /// A Full run that passes every check, so a rule's first case can only be refused by that rule.
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let (cache, full) = constructed_publication(dir.path());
            Self { dir, cache, full }
        }
        /// Only for files that are refused before the dataset is loaded.
        fn light() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let cache = dir.path().join("no-cache");
            Self { dir, cache, full: synthetic_full_run("decode-shaped", "reference", Vec::new()) }
        }
        fn path(&self, name: &str) -> PathBuf { self.dir.path().join(name) }
        fn command(&self, a: &[u8], b: &[u8], path: &str) -> Result<bool> {
            std::fs::write(self.path("candidate.json"), a).unwrap();
            std::fs::write(self.path("baseline.json"), b).unwrap();
            let argv = ["fidelity".into(), "paired-evidence".into(), self.path("candidate.json"), self.path("baseline.json"),
                "--score-path".into(), path.into(), "--dataset-cache".into(), self.cache.clone(),
                "--out".into(), self.path("report.json")];
            execute(Cli::try_parse_from(argv).unwrap().args)
        }
        /// An error (the daemon exits 1), with every text in `wanted` and no report. If the bad files get through,
        /// the panic names the case and its result.
        fn refuses(&self, case: &str, a: &[u8], b: &[u8], path: &str, wanted: &[&str]) {
            match self.command(a, b, path) {
                Ok(met) => {
                    let report: Value = serde_json::from_slice(&std::fs::read(self.path("report.json")).unwrap()).unwrap();
                    panic!("{case}: got through: outcome {}, report_checks_met {}, exit {}", report["outcome"],
                        report["report_checks_met"], if met { 0 } else { 3 });
                }
                Err(error) => {
                    let message = format!("{error:#}");
                    for text in wanted { assert!(message.contains(*text), "{case}: wrong message: {message}"); }
                    assert!(message.len() < 1500 && !message.contains("\"records\""), "{case}: the error prints too much");
                    assert!(!self.path("report.json").exists(), "{case}: a report was written");
                }
            }
        }
        fn accepts(&self, case: &str, a: &[u8], b: &[u8], path: &str) {
            assert!(self.command(a, b, path).unwrap(), "{case}");
            let report: Value = serde_json::from_slice(&std::fs::read(self.path("report.json")).unwrap()).unwrap();
            assert_eq!((&report["outcome"], &report["report_checks_met"]), (&json!("comparison_passed"), &json!(true)), "{case}");
            std::fs::remove_file(self.path("report.json")).unwrap();
        }
        /// The real `derive-standard` output for one Full run, used for both shapes.
        fn derived(&self, decode: &Run) -> Value {
            let mut prefill = decode.clone();
            prefill.path_shape = "prefill-shaped".into();
            write_json(&self.path("full-decode.json"), decode);
            write_json(&self.path("full-prefill.json"), &prefill);
            let out = self.path("derived.json");
            derive_standard(&DeriveStandardArgs { full_decode: self.path("full-decode.json"),
                full_prefill: self.path("full-prefill.json"), out: out.clone(), verify_direct: None,
                dataset_cache: Some(self.cache.clone()) }).unwrap();
            serde_json::from_slice(&std::fs::read(out).unwrap()).unwrap()
        }
    }
    fn bytes(value: &impl serde::Serialize) -> Vec<u8> { serde_json::to_vec(value).unwrap() }
    /// The wrapped report that the normal commands write.
    fn wrapped(run: &Run) -> Value { crate::panels::fidelity::record(run, None) }
    fn edited(run: &Run, edit: impl Fn(&mut Value)) -> Vec<u8> {
        let mut value = serde_json::to_value(run).unwrap();
        edit(&mut value);
        bytes(&value)
    }
    fn small(run: &Run, shape: &str) -> Run {
        let mut run = run.clone();
        run.score.records.truncate(2);
        run.path_shape = format!("{shape}-shaped");
        run
    }
    fn with_family(run: &Run, family: &str) -> Run {
        let mut run = run.clone();
        run.family = Some(family.into());
        run.settings["family"] = json!(family);
        run
    }
    fn remove(value: &mut Value, key: &str) { value.as_object_mut().unwrap().remove(key); }
    /// The bad file in the candidate, then in the baseline, then in both.
    fn each_arm<'a>(bad: &'a [u8], good: &'a [u8]) -> [(&'static str, &'static str, &'a [u8], &'a [u8]); 3] {
        [("bad candidate", "candidate: ", bad, good), ("bad baseline", "baseline: ", good, bad),
            ("both bad", "candidate: ", bad, bad)]
    }

    #[test]
    fn paired_evidence_accepts_valid_plain_and_wrapped_files() {
        let files = Saved::new();
        let (plain, whole) = (bytes(&files.full), bytes(&wrapped(&files.full)));
        files.accepts("plain Full pair", &plain, &plain, "decode");
        files.accepts("wrapped Full decode against a plain run", &whole, &plain, "decode");
        // A plain run can have its own valid verdict.
        let own = edited(&files.full, |v| v["verdict"] = json!(crate::fidelity::verdict(&files.full)));
        files.accepts("plain run with its own verdict", &own, &plain, "decode");
        let mut prefill = files.full.clone();
        prefill.path_shape = "prefill-shaped".into();
        let whole = bytes(&wrapped(&prefill));
        files.accepts("wrapped Full prefill", &whole, &whole, "prefill");
    }

    #[test]
    fn paired_evidence_refuses_a_bad_saved_policy() {
        let files = Saved::new();
        let good = wrapped(&files.full);
        let mut bad = good.clone();
        bad["verdict"]["scoring_policy"] = json!("future_policy_v9");
        files.refuses("unknown decode policy, bad candidate", &bytes(&bad), &bytes(&good), "decode",
            &["candidate: ", "verdict.scoring_policy is \"future_policy_v9\""]);
        let edits: [(&str, fn(&mut Value, &str)); 13] = [
            (" is missing", |v, key| remove(v, key)),
            (" is null", |v, key| v[key] = Value::Null),
            (" is \"calibrated-generated\"", |v, key| v[key] = json!("calibrated-generated")),
            (" is a number", |v, key| v[key] = json!(42)),
            (" is an array", |v, key| v[key] = json!(["calibrated-generated"])),
            (".scoring_policy is missing", |v, key| remove(&mut v[key], "scoring_policy")),
            (".scoring_policy is null", |v, key| v[key]["scoring_policy"] = Value::Null),
            (".scoring_policy is \"future_policy_v9\"", |v, key| v[key]["scoring_policy"] = json!("future_policy_v9")),
            (".scoring_policy is \"Calibrated-Generated\"", |v, key| v[key]["scoring_policy"] = json!("Calibrated-Generated")),
            (".scoring_policy is \" calibrated-generated\"", |v, key| v[key]["scoring_policy"] = json!(" calibrated-generated")),
            (".scoring_policy is a number", |v, key| v[key]["scoring_policy"] = json!(42)),
            (".scoring_policy is an object", |v, key| v[key]["scoring_policy"] = json!({"name": "calibrated-generated"})),
            (".scoring_policy is \"minimax-generated-aggregate\"", |v, key| v[key]["scoring_policy"] = json!("minimax-generated-aggregate")),
        ];
        for (shape, key, other) in [("decode", "verdict", "prefill_verdict"), ("prefill", "prefill_verdict", "verdict")] {
            let mut good = wrapped(&small(&files.full, shape));
            // A valid verdict for the other shape must never be used instead.
            good[other] = good[key].clone();
            for (wanted, edit) in edits {
                let mut bad = good.clone();
                edit(&mut bad, key);
                let wanted = format!("{key}{wanted}");
                for (which, arm, a, b) in each_arm(&bytes(&bad), &bytes(&good)) {
                    files.refuses(&format!("{shape} {wanted}, {which}"), a, b, shape, &[arm, &wanted, "Editing the file isn't a fix"]);
                }
            }
            // A plain run can leave out its verdict, but a bad one is still refused.
            let plain = small(&files.full, shape);
            let bad = edited(&plain, |v| v[key] = json!({"scoring_policy": "future_policy_v9"}));
            for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                files.refuses(&format!("plain {shape} policy, {which}"), a, b, shape, &[arm, "\"future_policy_v9\""]);
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_an_unknown_family() {
        let files = Saved::new();
        let bad = bytes(&with_family(&files.full, "new_family_v9"));
        files.refuses("unknown family, both arms", &bad, &bad, "decode", &["candidate: ", "run.family is \"new_family_v9\""]);
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            for family in [json!("Qwen4"), json!(" qwen4"), json!("qwen4 "), json!(""), json!("minimax"), json!("kimi_k31"),
                json!("ernie55_flash"), json!("dflash2"), json!("dspark"), json!(42), json!(true), json!(["qwen4"]), json!({})] {
                let bad = edited(&plain, |v| { v["family"] = family.clone(); v["settings"]["family"] = family.clone(); });
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("{shape} family {family}, {which}"), a, b, shape, &[arm, "run.family is "]);
                }
            }
        }
    }

    /// Route 1 in #114: the server couldn't read its settings. These are constructed files, not a real failure.
    #[test]
    fn paired_evidence_refuses_a_run_from_unreadable_settings() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| { remove(v, "family"); v["settings"] = json!({}); });
        files.refuses("unreadable settings, both arms", &bad, &bad, "decode", &["candidate: ", "run.family is missing"]);
        let edits: [fn(&mut Value); 4] = [
            |v| v["settings"] = json!({}),
            |v| remove(v, "settings"),
            |v| v["settings"] = Value::Null,
            |v| v["settings"] = json!({"model": "constructed", "family": null, "executor": "", "snapshot": null,
                "settings": [], "build": "constructed"}),
        ];
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            for (i, edit) in edits.into_iter().enumerate() {
                let bad = edited(&plain, |v| { remove(v, "family"); edit(v); });
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("unreadable settings {shape} {i}, {which}"), a, b, shape, &[arm, "run.family is missing"]);
                }
            }
        }
    }

    /// Route 2 in #114: an older server saved normal settings but no family. These are constructed files.
    #[test]
    fn paired_evidence_refuses_an_older_server_without_a_family() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| { remove(v, "family"); v["settings"]["family"] = Value::Null; });
        files.refuses("older server, both arms", &bad, &bad, "decode", &["candidate: ", "run.family is missing"]);
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            let edits: [(&str, fn(&mut Value)); 3] = [
                ("run.family is missing", |v| { remove(v, "family"); v["settings"]["family"] = Value::Null; }),
                ("run.family is missing", |v| { remove(v, "family"); remove(&mut v["settings"], "family"); }),
                ("run.family is null", |v| { v["family"] = Value::Null; v["settings"]["family"] = Value::Null; }),
            ];
            for (i, (wanted, edit)) in edits.into_iter().enumerate() {
                let bad = edited(&plain, edit);
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("older server {shape} {i}, {which}"), a, b, shape, &[arm, wanted]);
                }
            }
        }
        // derive-standard accepts two Full runs without a family (#114), but this report must refuse its output.
        let mut missing = files.full.clone();
        missing.family = None;
        missing.settings["family"] = Value::Null;
        let derived = bytes(&files.derived(&missing));
        for shape in ["decode", "prefill"] {
            files.refuses(&format!("derived Standard {shape} without a family"), &derived, &derived, shape,
                &["candidate: ", "run.family is missing"]);
        }
    }

    #[test]
    fn paired_evidence_refuses_a_family_that_differs_from_its_settings() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| v["settings"]["family"] = json!("glm5"));
        files.refuses("settings.family differs, both arms", &bad, &bad, "decode",
            &["candidate: ", "settings.family is \"glm5\"", "run.family is \"qwen4\""]);
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            for family in [json!("glm5"), json!("Qwen4"), json!(""), Value::Null, json!(42), json!(["qwen4"])] {
                let bad = edited(&plain, |v| v["settings"]["family"] = family.clone());
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("{shape} settings.family {family}, {which}"), a, b, shape, &[arm, "settings.family is "]);
                }
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_empty_or_missing_settings() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| v["settings"] = json!({}));
        files.refuses("empty settings, both arms", &bad, &bad, "decode",
            &["candidate: ", "settings.family is missing (settings is an empty object)"]);
        let edits: [(&str, fn(&mut Value)); 5] = [
            ("(settings is an empty object)", |v| v["settings"] = json!({})),
            ("(settings is missing)", |v| remove(v, "settings")),
            ("(settings is null)", |v| v["settings"] = Value::Null),
            ("(settings is an array)", |v| v["settings"] = json!([])),
            ("settings.family is missing (settings is an object)", |v| remove(&mut v["settings"], "family")),
        ];
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            for (wanted, edit) in edits {
                let bad = edited(&plain, edit);
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("{shape} {wanted}, {which}"), a, b, shape, &[arm, wanted]);
                }
            }
        }
    }

    /// compare_paired would also refuse this pair, because settings.family differs. This check runs first and names both arms.
    #[test]
    fn paired_evidence_refuses_different_families_in_each_arm() {
        let files = Saved::light();
        for shape in ["decode", "prefill"] {
            let (a, b) = (small(&files.full, shape), with_family(&small(&files.full, shape), "glm5"));
            files.refuses(&format!("different families, {shape}"), &bytes(&a), &bytes(&b), shape,
                &["run.family differs", "candidate is Some(\"qwen4\")", "baseline is Some(\"glm5\")"]);
        }
    }

    #[test]
    fn paired_evidence_refuses_minimax_rules_on_another_dataset() {
        let files = Saved::new();
        let minimax = bytes(&wrapped(&with_family(&files.full, "minimax_m3")));
        files.refuses("MiniMax on another dataset, both arms", &minimax, &minimax, "decode",
            &["candidate: run.family is Some(\"minimax_m3\")", "isn't MiniMax's pinned dataset"]);
        // With both arms MiniMax, either saved policy (or both) being calibrated is refused.
        for (shape, key) in [("decode", "verdict"), ("prefill", "prefill_verdict")] {
            let good = wrapped(&with_family(&small(&files.full, shape), "minimax_m3"));
            assert_eq!(good[key]["scoring_policy"], "minimax-generated-aggregate");
            let mut bad = good.clone();
            bad[key]["scoring_policy"] = json!("calibrated-generated");
            for (which, arm, a, b) in each_arm(&bytes(&bad), &bytes(&good)) {
                files.refuses(&format!("MiniMax {shape} with a calibrated policy, {which}"), a, b, shape,
                    &[arm, ".scoring_policy is \"calibrated-generated\""]);
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_unwrapped_standard_and_minimax_runs() {
        let files = Saved::new();
        let standard = files.derived(&files.full);
        let whole = bytes(&standard);
        for shape in ["decode", "prefill"] {
            let plain = bytes(&standard[shape]);
            for (which, arm, a, b) in each_arm(&plain, &whole) {
                files.refuses(&format!("plain Standard {shape}, {which}"), a, b, shape, &[arm, "must be in a wrapped report"]);
            }
            let minimax = with_family(&small(&files.full, shape), "minimax_m3");
            for (which, arm, a, b) in each_arm(&bytes(&minimax), &bytes(&wrapped(&minimax))) {
                files.refuses(&format!("plain MiniMax {shape}, {which}"), a, b, shape, &[arm, "must be in a wrapped report"]);
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_a_plain_run_with_wrapped_fields() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| v["derivation"] = json!({}));
        files.refuses("plain run with derivation, both arms", &bad, &bad, "decode", &["candidate: ", "also has derivation"]);
        for shape in ["decode", "prefill"] {
            let plain = small(&files.full, shape);
            for key in ["decode", "prefill", "per_window", "prefill_per_window", "paired", "derivation", "derived_from_full"] {
                let bad = edited(&plain, |v| v[key] = Value::Null);
                for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                    files.refuses(&format!("plain {shape} with {key}, {which}"), a, b, shape, &[arm, key]);
                }
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_a_plain_run_with_the_other_shapes_verdict() {
        let files = Saved::new();
        let bad = edited(&files.full, |v| v["prefill_verdict"] = json!(crate::fidelity::verdict(&files.full)));
        files.refuses("decode run with prefill_verdict, both arms", &bad, &bad, "decode", &["candidate: ", "also has prefill_verdict"]);
        for (shape, other) in [("decode", "prefill_verdict"), ("prefill", "verdict")] {
            let plain = small(&files.full, shape);
            let bad = edited(&plain, |v| v[other] = json!(crate::fidelity::verdict(&plain)));
            for (which, arm, a, b) in each_arm(&bad, &bytes(&plain)) {
                files.refuses(&format!("{shape} run with {other}, {which}"), a, b, shape, &[arm, other]);
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_an_unknown_file_schema() {
        let files = Saved::new();
        let mut bad = wrapped(&files.full);
        bad["schema"] = json!("cuteafd.fidelity.other/1");
        let bad = bytes(&bad);
        files.refuses("wrapped report with another schema, both arms", &bad, &bad, "decode",
            &["candidate: ", "top-level schema is \"cuteafd.fidelity.other/1\""]);
        for shape in ["decode", "prefill"] {
            let good = wrapped(&small(&files.full, shape));
            for schema in [json!("cuteafd.fidelity.width-sweep/1"), json!("cuteafd.fidelity.run/1"), json!(2), Value::Null] {
                let mut bad = good.clone();
                bad["schema"] = schema.clone();
                for (which, arm, a, b) in each_arm(&bytes(&bad), &bytes(&good)) {
                    files.refuses(&format!("{shape} schema {schema}, {which}"), a, b, shape, &[arm, "top-level schema is "]);
                }
            }
            // A wrapped report without the chosen run, and files that aren't objects, keep the existing error.
            let mut bad = good.clone();
            remove(&mut bad, shape);
            for bad in [bytes(&bad), b"[]".to_vec(), b"null".to_vec()] {
                for (which, arm, a, b) in each_arm(&bad, &bytes(&good)) {
                    files.refuses(&format!("{shape} without a run, {which}"), a, b, shape, &[arm, "missing selected scoring path"]);
                }
            }
        }
    }

    #[test]
    fn paired_evidence_refuses_repeated_json_keys() {
        fn repeat(json: &str, old: &str, new: &str) -> Vec<u8> {
            let changed = json.replacen(old, new, 1);
            assert_ne!(changed, json, "{old} isn't in the file");
            changed.into_bytes()
        }
        let files = Saved::new();
        let good = serde_json::to_string(&wrapped(&files.full)).unwrap();
        // The existing parser keeps the last policy, so this bad one is hidden.
        let bad = repeat(&good, "\"verdict\":{", "\"verdict\":{\"scoring_policy\":\"future_policy_v9\",");
        files.refuses("hidden policy, both arms", &bad, &bad, "decode", &["candidate: ", "repeated JSON key \"scoring_policy\""]);
        for (shape, key, windows) in [("decode", "verdict", "per_window"), ("prefill", "prefill_verdict", "prefill_per_window")] {
            let good = serde_json::to_string(&wrapped(&small(&files.full, shape))).unwrap();
            let verdict = format!("\"{key}\":{{");
            let cases = [
                ("top level", "tier", repeat(&good, "{", "{\"tier\":\"other\",")),
                ("verdict", "scoring_policy", repeat(&good, &verdict, &format!("{verdict}\"scoring_policy\":1,"))),
                ("escaped", "scoring_policy", repeat(&good, &verdict, &format!("{verdict}\"scoring\\u005fpolicy\":1,"))),
                ("settings", "family", repeat(&good, "\"settings\":{", "\"settings\":{\"family\":\"other\",")),
                ("an object in an array", "name", repeat(&good, "\"settings\":[", "\"settings\":[{\"name\":1,\"name\":2},")),
                ("a row", "nll", repeat(&good, "\"records\":[{", "\"records\":[{\"nll\":9,")),
                ("an unused part", "unused", repeat(&good, &format!("\"{windows}\":{{"),
                    &format!("\"{windows}\":{{\"x\":{{\"unused\":1,\"unused\":2}},"))),
            ];
            for (place, name, bad) in &cases {
                let wanted = format!("repeated JSON key \"{name}\"");
                for (which, arm, a, b) in each_arm(bad, good.as_bytes()) {
                    files.refuses(&format!("{shape} repeated key in {place}, {which}"), a, b, shape, &[arm, &wanted]);
                }
            }
            let deep = format!("{{\"deep\":{}{},", "[".repeat(200), "]".repeat(200));
            for (wanted, bad) in [("trailing characters", format!("{good}{{}}").into_bytes()),
                ("recursion limit exceeded", repeat(&good, "{", &deep))] {
                for (which, arm, a, b) in each_arm(&bad, good.as_bytes()) {
                    files.refuses(&format!("{shape} {wanted}, {which}"), a, b, shape, &[arm, "invalid JSON", wanted]);
                }
            }
        }
    }

    #[test]
    fn paired_evidence_arguments_are_fixed() {
        let base = ["fidelity", "paired-evidence", "a", "b", "--out", "o"];
        let parse = |extra: &[&str]| Cli::try_parse_from(base.iter().chain(extra).copied());
        assert!(parse(&["--score-path", "decode"]).is_ok());
        assert!(parse(&[]).is_err(), "--score-path has no default");
        for flag in [["--kl-margin", "1"], ["--bootstrap", "100"], ["--seed", "1"]] {
            assert!(parse(&["--score-path", "decode", flag[0], flag[1]]).is_err());
        }
        assert!(parse(&["--score-path", "decode", "--cross-checkpoint"]).is_err());
        // The fixed values are still compare's defaults.
        let Action::Compare { bootstrap, seed, .. } =
            Cli::try_parse_from(["fidelity", "compare", "a", "b"]).unwrap().args.action else { panic!("compare action") };
        assert_eq!((bootstrap, seed), (crate::fidelity_evidence::BOOTSTRAP, crate::fidelity_evidence::SEED));
        let help = <Cli as clap::CommandFactory>::command().find_subcommand_mut("paired-evidence").unwrap()
            .render_long_help().to_string();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(help.contains("not proof that the record qualifies")
            && help.contains("Without producer proof, the record is unproven"), "{help}");
    }

    #[test]
    fn derive_standard_baked_provenance_rejects_missing_or_unknown_identity() {
        assert!(parse_baked_code_provenance(None, Some("false"), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some(""), Some("false"), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("   "), Some("false"), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("unknown"), Some("false"), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("abc123"), None, "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("abc123"), Some(""), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("abc123"), Some("maybe"), "0.1.0").is_err());
        assert!(parse_baked_code_provenance(Some("abc123"), Some("false"), "").is_err());
        assert_eq!(
            parse_baked_code_provenance(Some("abc123"), Some("true"), "0.1.0").unwrap(),
            ("abc123".to_string(), true, "0.1.0".to_string())
        );
    }

    #[test]
    fn derive_standard_refuses_missing_mismatched_or_fabricated_manifest_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, _, records) = build_sealed_cache_fixture(dir.path());
        let fd = dir.path().join("fd.json");
        let fp = dir.path().join("fp.json");
        let out = dir.path().join("out.json");
        let empty_cache = dir.path().join("empty-cache");
        std::fs::create_dir_all(&empty_cache).unwrap();

        // 1. Missing authentic offline manifest fails closed (never emits reference_verified=false).
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, records.clone()));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, records.clone()));
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out.clone(),
            verify_direct: None, dataset_cache: Some(empty_cache),
        }).unwrap_err().to_string();
        assert!(err.contains("refusing unverified derivation"), "{err}");
        assert!(!out.exists());

        // 2. Reference (manifest) SHA mismatch fails closed.
        let mut bad_sha_d = synthetic_full_run("decode-shaped", &"f".repeat(64), records.clone());
        let mut bad_sha_p = synthetic_full_run("prefill-shaped", &"f".repeat(64), records.clone());
        let (fd2, fp2) = (dir.path().join("fd2.json"), dir.path().join("fp2.json"));
        write_json(&fd2, &bad_sha_d);
        write_json(&fp2, &bad_sha_p);
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd2, full_prefill: fp2, out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("reference sha256"), "{err}");

        // 3. set_sha256 mismatch against authentic manifest fails closed.
        bad_sha_d.reference_sha256 = manifest_sha256.clone();
        bad_sha_p.reference_sha256 = manifest_sha256.clone();
        bad_sha_d.set_sha256 = "e".repeat(64);
        bad_sha_p.set_sha256 = "e".repeat(64);
        let (fd3, fp3) = (dir.path().join("fd3.json"), dir.path().join("fp3.json"));
        write_json(&fd3, &bad_sha_d);
        write_json(&fp3, &bad_sha_p);
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd3, full_prefill: fp3, out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("set_sha256"), "{err}");

        // 4. Claimed publication metadata in Full runs' dataset MUST match the sealed manifest.
        let pub_cases: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
            ("qualification", Box::new(|ds| { ds["qualification"] = json!("reference"); }), "dataset.qualification"),
            ("root_checkpoint", Box::new(|ds| { ds["root_checkpoint"]["id"] = json!("Fabricated/Root"); }), "dataset.root_checkpoint"),
            ("text_checkpoint", Box::new(|ds| { ds["text_checkpoint"] = json!("Fabricated/Text"); }), "dataset.text_checkpoint"),
            ("extra_field", Box::new(|ds| { ds["spoofed"] = json!(true); }), "dataset publication metadata"),
        ];
        for (name, mutate, expected) in pub_cases {
            let mut d = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
            let mut p = synthetic_full_run("prefill-shaped", &manifest_sha256, records.clone());
            mutate(d.dataset.as_mut().unwrap());
            mutate(p.dataset.as_mut().unwrap());
            let (fd_c, fp_c) = (dir.path().join(format!("fd-pub-{name}.json")), dir.path().join(format!("fp-pub-{name}.json")));
            write_json(&fd_c, &d);
            write_json(&fp_c, &p);
            let err = derive_standard(&DeriveStandardArgs {
                full_decode: fd_c, full_prefill: fp_c, out: out.clone(),
                verify_direct: None, dataset_cache: Some(cache_root.clone()),
            }).unwrap_err().to_string();
            assert!(err.contains(expected), "pub case {name}: {err}");
        }
    }

    #[test]
    fn derive_standard_refuses_missing_window_block_or_row() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, _, base_records) = build_sealed_cache_fixture(dir.path());
        let out_path = dir.path().join("out.json");

        // 1. Missing a single window (e08) from both runs.
        let missing_win: Vec<_> = base_records.iter().filter(|p| p.window != "e08").cloned().collect();
        assert!(missing_win.len() < base_records.len());
        let (fd, fp) = (dir.path().join("mw-d.json"), dir.path().join("mw-p.json"));
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, missing_win.clone()));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, missing_win));
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out_path.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        // 2. Missing an entire block (block D).
        let missing_block: Vec<_> = base_records.iter().filter(|p| p.block != "D").cloned().collect();
        let (fd, fp) = (dir.path().join("mb-d.json"), dir.path().join("mb-p.json"));
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, missing_block.clone()));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, missing_block));
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out_path.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        // 3. Missing a single row in one window (511 rows instead of 512).
        let missing_row: Vec<_> = base_records.iter().filter(|p| !(p.window == "a00" && p.position == 512)).cloned().collect();
        let (fd, fp) = (dir.path().join("mr-d.json"), dir.path().join("mr-p.json"));
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, missing_row.clone()));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, missing_row.clone()));
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out_path.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        // 4. Row present in decode but missing in prefill.
        let (fd, fp) = (dir.path().join("asym-d.json"), dir.path().join("asym-p.json"));
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, base_records));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, missing_row));
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out_path,
            verify_direct: None, dataset_cache: Some(cache_root),
        }).unwrap_err().to_string();
        assert!(err.contains("do not cover the exact same"), "{err}");
    }

    #[test]
    fn derive_standard_refuses_incomplete_or_wrong_tier_or_shape() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, _, records) = build_sealed_cache_fixture(dir.path());
        let clean_prefill = synthetic_full_run("prefill-shaped", &manifest_sha256, records.clone());
        let fp = dir.path().join("fp.json");
        write_json(&fp, &clean_prefill);
        let out = dir.path().join("out.json");

        // 1. missing > 0
        let mut r = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
        r.score.missing = 1;
        let fd = dir.path().join("missing.json");
        write_json(&fd, &r);
        assert!(derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp.clone(), out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string().contains("incomplete full run"));

        // 2. non_finite > 0
        let mut r = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
        r.score.non_finite = 1;
        let fd = dir.path().join("nonfinite.json");
        write_json(&fd, &r);
        assert!(derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp.clone(), out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string().contains("non-finite"));

        // 3. wrong tier
        let mut r = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
        r.tier = crate::fidelity_dataset::STANDARD_TIER.into();
        let fd = dir.path().join("tier.json");
        write_json(&fd, &r);
        assert!(derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp.clone(), out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string().contains("expected tier \"full\""));

        // 4. wrong path_shape
        let fd = dir.path().join("shape.json");
        write_json(&fd, &synthetic_full_run("prefill-shaped", &manifest_sha256, records));
        assert!(derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out,
            verify_direct: None, dataset_cache: Some(cache_root),
        }).unwrap_err().to_string().contains("expected path_shape \"decode-shaped\""));
    }

    #[test]
    fn derive_standard_refuses_metadata_mismatches() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, _, records) = build_sealed_cache_fixture(dir.path());
        let base_decode = synthetic_full_run("decode-shaped", &manifest_sha256, records.clone());
        let base_prefill = synthetic_full_run("prefill-shaped", &manifest_sha256, records);
        let fd = dir.path().join("fd.json");
        write_json(&fd, &base_decode);
        let out = dir.path().join("out.json");

        let cases: Vec<(&str, Box<dyn FnOnce(&mut Run)>, &str)> = vec![
            ("settings", Box::new(|r| { r.settings["settings"][1]["value"] = json!("int4"); }), "settings"),
            ("snapshot", Box::new(|r| { r.settings["snapshot"] = json!("/hf/models--qwen4/snapshots/rev2"); }), "snapshot"),
            ("checkpoint", Box::new(|r| { r.checkpoint = "other/checkpoint".into(); }), "checkpoints differ"),
            ("ref_sha", Box::new(|r| { r.reference_sha256 = "c".repeat(64); }), "reference_sha256 differ"),
            ("dataset", Box::new(|r| { r.dataset.as_mut().unwrap()["revision"] = json!("2".repeat(40)); }), "dataset identity differ"),
            ("engine", Box::new(|r| { r.engine = "other-engine".into(); }), "engine"),
        ];
        for (name, mutate, expected_err) in cases {
            let mut bad = base_prefill.clone();
            mutate(&mut bad);
            let fp = dir.path().join(format!("fp-{name}.json"));
            write_json(&fp, &bad);
            let err = derive_standard(&DeriveStandardArgs {
                full_decode: fd.clone(), full_prefill: fp, out: out.clone(),
                verify_direct: None, dataset_cache: Some(cache_root.clone()),
            }).unwrap_err().to_string();
            assert!(err.contains(expected_err), "case {name}: {err}");
        }
    }

    #[test]
    fn derive_standard_verify_direct_refuses_derived_metadata_coverage_row_and_verdict_mismatches() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, reference, records) = build_sealed_cache_fixture(dir.path());
        let fd = dir.path().join("fd.json");
        let fp = dir.path().join("fp.json");
        let derived_out = dir.path().join("derived-out.json");
        let direct_ok = dir.path().join("direct-ok.json");
        write_json(&fd, &synthetic_full_run("decode-shaped", &manifest_sha256, records.clone()));
        write_json(&fp, &synthetic_full_run("prefill-shaped", &manifest_sha256, records.clone()));
        let direct_base = build_independent_direct_standard(&reference, &manifest_sha256, &records);
        write_json(&direct_ok, &direct_base);

        // Produce a derived artifact, then prove passing it as --verify-direct is REFUSED (no circular proof!).
        assert!(derive_standard(&DeriveStandardArgs {
            full_decode: fd.clone(), full_prefill: fp.clone(), out: derived_out.clone(),
            verify_direct: None, dataset_cache: Some(cache_root.clone()),
        }).unwrap());
        let out_circ = dir.path().join("should-not-exist-circ.json");
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd.clone(), full_prefill: fp.clone(), out: out_circ.clone(),
            verify_direct: Some(derived_out), dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("is a derived artifact"), "{err}");
        assert!(!out_circ.exists());

        // Direct metadata mismatch (engine / settings / checkpoint / dataset) MUST fail closed.
        let meta_cases: Vec<(&str, Box<dyn FnOnce(&mut Value)>, &str)> = vec![
            ("settings", Box::new(|v| { v["decode"]["settings"]["settings"][1]["value"] = json!("int4"); }), "settings"),
            ("engine", Box::new(|v| { v["prefill"]["engine"] = json!("other-engine"); }), "engine"),
            ("checkpoint", Box::new(|v| { v["decode"]["checkpoint"] = json!("other/ckpt"); }), "checkpoint"),
            ("dataset", Box::new(|v| { v["decode"]["dataset"]["revision"] = json!("9".repeat(40)); }), "dataset/standard_subset"),
        ];
        for (name, mutate, expected) in meta_cases {
            let mut bad = direct_base.clone();
            mutate(&mut bad);
            let bad_path = dir.path().join(format!("direct-meta-{name}.json"));
            write_json(&bad_path, &bad);
            let err = derive_standard(&DeriveStandardArgs {
                full_decode: fd.clone(), full_prefill: fp.clone(), out: dir.path().join(format!("no-{name}.json")),
                verify_direct: Some(bad_path), dataset_cache: Some(cache_root.clone()),
            }).unwrap_err().to_string();
            assert!(err.contains(expected), "direct meta case {name}: {err}");
        }

        // Incomplete direct Standard coverage (dropped context row) MUST fail closed.
        let mut bad_cov = direct_base.clone();
        bad_cov["decode"]["score"]["records"].as_array_mut().unwrap().remove(0);
        let new_len = bad_cov["decode"]["score"]["records"].as_array().unwrap().len();
        bad_cov["decode"]["score"]["positions"] = json!(new_len);
        let bad_cov_path = dir.path().join("direct-bad-cov.json");
        write_json(&bad_cov_path, &bad_cov);
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd.clone(), full_prefill: fp.clone(), out: dir.path().join("no-cov.json"),
            verify_direct: Some(bad_cov_path), dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("row coverage"), "{err}");

        // Flip a single generated row's argmax/agree in the saved direct Standard JSON.
        let mut bad_row = direct_base.clone();
        let rec = bad_row["decode"]["score"]["records"].as_array_mut().unwrap()
            .iter_mut().find(|r| r["role"] == "gen").unwrap();
        rec["agree"] = json!(false);
        rec["argmax"] = json!(999);
        let direct_bad_row = dir.path().join("direct-bad-row.json");
        write_json(&direct_bad_row, &bad_row);
        let out_not_written = dir.path().join("should-not-exist-row.json");
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd.clone(), full_prefill: fp.clone(), out: out_not_written.clone(),
            verify_direct: Some(direct_bad_row), dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("differs from direct") || err.contains("differ from direct"), "{err}");
        assert!(!out_not_written.exists());

        // Make the direct Standard JSON fail its verdict (high KL on all gen rows) while derived passes.
        let mut bad_verdict = direct_base;
        for rec in bad_verdict["prefill"]["score"]["records"].as_array_mut().unwrap() {
            if rec["role"] == "gen" { rec["kl"] = json!(0.50); }
        }
        let direct_bad_verdict = dir.path().join("direct-bad-verdict.json");
        write_json(&direct_bad_verdict, &bad_verdict);
        let out_not_written2 = dir.path().join("should-not-exist-verdict.json");
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd, full_prefill: fp, out: out_not_written2.clone(),
            verify_direct: Some(direct_bad_verdict), dataset_cache: Some(cache_root),
        }).unwrap_err().to_string();
        assert!(err.contains("verdict.pass"), "{err}");
        assert!(!out_not_written2.exists());
    }

    fn test_position(role: &str, pos: usize, agree: bool, kl: f64) -> crate::reference::Position {
        crate::reference::Position {
            window: "w0".into(), block: "b0".into(), bucket: "0-2K".into(), role: role.into(),
            position: pos, agree, confident: true, top3_contained: agree, agree_text: agree,
            finite: true, kl, nll: 0.5, ref_nll: 0.5, argmax: 1, reference_argmax: if agree { 1 } else { 2 },
        }
    }

    #[test]
    fn window_progress_line_leads_with_generated_rows_and_marks_context_ungated() {
        // Mixed gen + ctx: gen rows appear first; ctx rows are explicitly labeled ungated.
        let mixed = Fidelity::from_records(vec![
            test_position("ctx", 1, false, 0.20),
            test_position("ctx", 2, false, 0.40),
            test_position("gen", 3, true, 0.01),
            test_position("gen", 4, true, 0.03),
        ]);
        let line = format_window_progress_line("w_mixed", &mixed);
        assert_eq!(
            line,
            "w_mixed: gen 2 rows, top1 100.00%, KL 0.020000 | ctx 2 rows (context rows, not gated), top1 0.00%, KL 0.300000"
        );
        assert!(line.find("gen 2 rows").unwrap() < line.find("ctx 2 rows").unwrap());

        // Gen-only window: prints only gen metrics without ctx suffix.
        let gen_only = Fidelity::from_records(vec![
            test_position("gen", 1, true, 0.01),
            test_position("gen", 2, false, 0.05),
        ]);
        assert_eq!(
            format_window_progress_line("w_gen", &gen_only),
            "w_gen: gen 2 rows, top1 50.00%, KL 0.030000"
        );

        // Context-only window (e.g., legacy or context-only probe): explicitly labeled ungated.
        let ctx_only = Fidelity::from_records(vec![
            test_position("ctx", 1, true, 0.12),
            test_position("ctx", 2, true, 0.18),
        ]);
        assert_eq!(
            format_window_progress_line("legacy", &ctx_only),
            "legacy: ctx 2 rows (context rows, not gated), top1 100.00%, KL 0.150000"
        );

        // Empty records fallback: preserves summary fields.
        let empty = Fidelity { positions: 3, top1: 0.5, kl: 0.025, ..Fidelity::default() };
        assert_eq!(
            format_window_progress_line("w_empty", &empty),
            "w_empty: 3 rows, top1 50.00%, KL 0.025000"
        );
    }
}
