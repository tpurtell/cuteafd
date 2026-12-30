//! Remote fidelity probes and local paired comparison, without a teacher service.
mod diagnose_1214;
use crate::fidelity::{compare_dual_paired, compare_paired, CrossCheckpoints, FullComparison, LayoutDifference, Pairing, Run, PAIRED_BOOTSTRAP, PAIRED_SEED};
use crate::reference::{Fidelity, Reference};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::BuildIdentity;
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
    /// Verify three durable Flash 1214 capture jobs and print diagnostics only.
    #[command(name = "diagnose-full-1214")]
    Diagnose1214(diagnose_1214::Inputs),
    /// Check Standard-v2 estimator agreement from a durable NemoChonk full capture. Diagnostic only.
    /// Exit 0 means diagnostics completed, even when estimators disagree.
    DiagnoseNemochonk {
        /// Directory containing full-JOB-probes.
        #[arg(long)] captures: PathBuf,
        /// Retained original teacher archive.
        #[arg(long)] source: PathBuf,
        #[arg(long)] dataset_cache: Option<PathBuf>,
        #[arg(long)] job: u64,
    },
    /// Gate Full on both paths: points <= margins, both upper95 strictly below margins.
    CompareFull {
        #[arg(long)]
        a_decode: PathBuf,
        #[arg(long)]
        b_decode: PathBuf,
        #[arg(long)]
        a_prefill: PathBuf,
        #[arg(long)]
        b_prefill: PathBuf,
        #[arg(long, default_value_t = PAIRED_BOOTSTRAP)]
        bootstrap: usize,
        #[arg(long, default_value_t = PAIRED_SEED)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Local sealed-dataset cache for checked dual comparisons.
        #[arg(long)]
        dataset_cache: Option<PathBuf>,
        /// Pair two quants of one reference root (same pinned set, reference and build);
        /// the checkpoints and a closed list of quant-selection settings may differ.
        #[arg(long, conflicts_with_all = ["code_ab", "layout_ab", "kernel_ab"])]
        cross_checkpoint: bool,
        /// Pair two builds of the same checkpoint and server settings (a code A/B).
        #[arg(long, conflicts_with_all = ["layout_ab", "kernel_ab"])]
        code_ab: bool,
        /// Pair explicit layouts (or KV cache formats with auto-sized pool-tokens), preserving all differences; other precision and speculation stay fixed.
        #[arg(long, conflicts_with = "kernel_ab")]
        layout_ab: bool,
        /// Pair `ERGO_SPARK_EXL3` grouped and rank on one checkpoint and build. Both arms must have
        /// set it; the verdict lists it and every precision setting that differs.
        #[arg(long)]
        kernel_ab: bool,
    },
    /// Compare candidate A to baseline B by position. Standard-v2 gates KL upper95, not top-1 upper95.
    Compare {
        a: PathBuf,
        b: PathBuf,
        /// Select a path from an automatic Standard report (also accepts standalone Run files).
        #[arg(long, value_parser = ["decode", "prefill", "both"], default_value = "decode")]
        score_path: String,
        #[arg(long)]
        top1_margin: Option<f64>,
        #[arg(long)]
        kl_margin: Option<f64>,
        #[arg(long, default_value_t = PAIRED_BOOTSTRAP)]
        bootstrap: usize,
        #[arg(long, default_value_t = PAIRED_SEED)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Local sealed-dataset cache for checked dual comparisons.
        #[arg(long)]
        dataset_cache: Option<PathBuf>,
        /// Pair two quants of one reference root (same pinned set, reference and build);
        /// the checkpoints and a closed list of quant-selection settings may differ.
        #[arg(long, conflicts_with_all = ["code_ab", "layout_ab", "kernel_ab"])]
        cross_checkpoint: bool,
        /// Pair two builds of the same checkpoint and server settings (a code A/B).
        #[arg(long, conflicts_with_all = ["layout_ab", "kernel_ab"])]
        code_ab: bool,
        /// Pair explicit layouts (or KV cache formats with auto-sized pool-tokens), preserving all differences; other precision and speculation stay fixed.
        #[arg(long, conflicts_with = "kernel_ab")]
        layout_ab: bool,
        /// Pair `ERGO_SPARK_EXL3` grouped and rank on one checkpoint and build. Both arms must have
        /// set it; the verdict lists it and every precision setting that differs.
        #[arg(long)]
        kernel_ab: bool,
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
    /// Record live full-panel dump provenance in capture.json (durable jobs only).
    #[arg(long, requires = "dump_dir", conflicts_with_all = ["reference", "rows", "api_key"])]
    pub capture_manifest: bool,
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

enum ReferenceSource<'a> {
    Published,
    Local { snapshot: Option<&'a std::path::Path>, digest: &'a str },
}

// Private BF16 vendor reference for the official NVFP4 derivative. Each digest
// seals the declared teacher revision, model list, tokenizer, windows and logits.
fn pinned_lfm3_vendor_reference(reference: &Reference, model: &str, snapshot: Option<&std::path::Path>,
    digest: &str) -> Result<bool> {
    const TARGET: &str = "LiquidAI/LFM3-1.7B-NVFP4";
    const TEACHER: &str = "LiquidAI/LFM3-1.7B";
    const REVISION: &str = "cfe4b5eabe33e828256f760f72c0af600ceff0ad";
    const TOKENIZER: &str = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701";
    if model != TARGET || reference.checkpoint != TEACHER || reference.tokenizer_sha256.as_deref() != Some(TOKENIZER)
        || !matches!(digest, "e6b644667fe3408e0aa1abf6fb083035b7dd2dc8c6053ab03ac6c7c0a9934437"
            | "4daef0e58137522715da335a113ae544723460b55cee0d00f7e468ec334afe94") {
        return Ok(false);
    }
    let Some(path) = snapshot.filter(|p| p.file_name().is_some_and(|name| name == REVISION))
        .and_then(|p| crate::fidelity_match::served_snapshot_path(model, Some(p))) else { return Ok(false) };
    for (file, hash) in [("config.json", "5185e01ebcdc0133a8ae3ad96a0eb429a4db6dcc1e9d30a2c85a89d96acefb25"),
        ("tokenizer.json", TOKENIZER)] {
        ensure!(format!("{:x}", Sha256::digest(std::fs::read(path.join(file))?)) == hash,
            "served LFM3 {file} differs from the pinned reference target");
    }
    Ok(crate::fidelity_match::lineage(model, Some(&path)).iter().any(|parent| parent == TEACHER))
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn base_model_matches_reference(candidate_base: &str, reference_checkpoint: &str) -> bool {
    if candidate_base == reference_checkpoint {
        return true;
    }
    match (
        crate::fidelity_match::official_root(candidate_base),
        crate::fidelity_match::official_root(reference_checkpoint),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

struct FitqManifestProvenance {
    weights_sha256: Option<String>,
    model_type: Option<String>,
    config_sha256: Option<String>,
    has_partial: bool,
    partial_null: bool,
    trim_null: bool,
    features_ok: bool,
}

fn read_fitq_manifest_provenance(path: &std::path::Path) -> Result<FitqManifestProvenance> {
    use cuteafd_loader_io::formats::fitq2::MANIFEST;
    use serde::de::{Deserializer, Error as _, IgnoredAny, MapAccess, Visitor};

    struct ModelMeta {
        model_type: Option<String>,
        config_sha256: Option<String>,
    }
    struct ModelMetaVisitor;
    impl<'de> Visitor<'de> for ModelMetaVisitor {
        type Value = ModelMeta;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("FITQ 2.0 meta.model object")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<ModelMeta, M::Error> {
            let mut model_type = None;
            let mut config_sha256 = None;
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(M::Error::custom(format!("{MANIFEST}: duplicate meta.model key {key}")));
                }
                match key.as_str() {
                    "model_type" => model_type = map.next_value()?,
                    "config_sha256" => config_sha256 = map.next_value()?,
                    _ => { let _: IgnoredAny = map.next_value()?; }
                }
            }
            Ok(ModelMeta { model_type, config_sha256 })
        }
    }
    struct ModelMetaSeed;
    impl<'de> serde::de::DeserializeSeed<'de> for ModelMetaSeed {
        type Value = ModelMeta;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_map(ModelMetaVisitor)
        }
    }

    struct MetaVisitor;
    impl<'de> Visitor<'de> for MetaVisitor {
        type Value = FitqManifestProvenance;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("FITQ 2.0 manifest meta object")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<FitqManifestProvenance, M::Error> {
            let mut out = FitqManifestProvenance {
                weights_sha256: None,
                model_type: None,
                config_sha256: None,
                has_partial: false,
                partial_null: false,
                trim_null: true,
                features_ok: true,
            };
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(M::Error::custom(format!("{MANIFEST}: duplicate meta key {key}")));
                }
                match key.as_str() {
                    "weights_sha256" => out.weights_sha256 = map.next_value()?,
                    "model" => {
                        let model_meta = map.next_value_seed(ModelMetaSeed)?;
                        out.model_type = model_meta.model_type;
                        out.config_sha256 = model_meta.config_sha256;
                    }
                    "partial" => {
                        let v: Value = map.next_value()?;
                        out.has_partial = true;
                        out.partial_null = v.is_null();
                    }
                    "trim" => {
                        let v: Value = map.next_value()?;
                        out.trim_null = v.is_null();
                    }
                    "required_features" => {
                        let v: Value = map.next_value()?;
                        out.features_ok = crate::fidelity_match::known_fitq_features(&v);
                    }
                    _ => { let _: IgnoredAny = map.next_value()?; }
                }
            }
            Ok(out)
        }
    }
    struct MetaSeed;
    impl<'de> serde::de::DeserializeSeed<'de> for MetaSeed {
        type Value = FitqManifestProvenance;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_map(MetaVisitor)
        }
    }

    struct Top {
        format: Option<String>,
        version: Option<u64>,
        tile_order: Option<String>,
        meta: Option<FitqManifestProvenance>,
    }
    struct TopVisitor;
    impl<'de> Visitor<'de> for TopVisitor {
        type Value = Top;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("FITQ 2.0 manifest object")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<Top, M::Error> {
            let mut format = None;
            let mut version = None;
            let mut tile_order = None;
            let mut meta = None;
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(M::Error::custom(format!("{MANIFEST}: duplicate top-level key {key}")));
                }
                match key.as_str() {
                    "format" => format = Some(map.next_value()?),
                    "version" => version = Some(map.next_value()?),
                    "tile_order" => tile_order = Some(map.next_value()?),
                    "meta" => meta = Some(map.next_value_seed(MetaSeed)?),
                    _ => { let _: IgnoredAny = map.next_value()?; }
                }
            }
            Ok(Top { format, version, tile_order, meta })
        }
    }

    let manifest_path = path.join(MANIFEST);
    let file = std::fs::File::open(&manifest_path)
        .with_context(|| format!("local FITQ 2.0 checkpoint requires readable {}", manifest_path.display()))?;
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    let top = de.deserialize_map(TopVisitor)
        .with_context(|| format!("invalid {MANIFEST}"))?;
    de.end().with_context(|| format!("invalid trailing tokens in {MANIFEST}"))?;
    ensure!(
        top.format.as_deref() == Some("FITQ")
            && top.version == Some(2)
            && top.tile_order.as_deref() == Some("input_major"),
        "{MANIFEST}: expected format=FITQ, version=2, tile_order=input_major"
    );
    let meta = top.meta.with_context(|| format!("{MANIFEST}: missing meta object"))?;
    ensure!(
        meta.has_partial && meta.partial_null && meta.trim_null,
        "{MANIFEST}: partial or trimmed FITQ checkpoint"
    );
    ensure!(meta.features_ok, "{MANIFEST}: unsupported meta.required_features");
    Ok(meta)
}

/// Verify an unpublished local quantized checkpoint (FITQ 2.0 `cuteafd.json`,
/// MC `cuteafd-mc.json`, or quantized `README.md` model card) against a local
/// `--reference` built from its base model, fail-closed on base-model,
/// tokenizer, vocabulary, family, or manifest-binding mismatches.
fn local_quant_matches_reference(
    reference: &Reference,
    model: &str,
    snapshot: Option<&std::path::Path>,
) -> Result<bool> {
    use cuteafd_loader_io::formats::fitq2::{self, ADDENDUM};

    if reference.checkpoint.is_empty() || reference.windows.is_empty() {
        return Ok(false);
    }
    let Some(raw_snapshot) = snapshot else {
        return Ok(false);
    };
    let Some(path) = crate::fidelity_match::served_snapshot_path(model, Some(raw_snapshot))
        .filter(|p| p.is_dir())
    else {
        return Ok(false);
    };
    for candidate_path in [raw_snapshot, path.as_path()] {
        if let Some(repo) = candidate_path.to_str().and_then(crate::report::hub_repo) {
            ensure!(
                repo == model,
                "served snapshot hub repository {repo} differs from served model {model}"
            );
        }
    }
    ensure!(
        reference.models.iter().any(|pattern| {
            crate::reference::glob(pattern, model)
                || crate::reference::glob(pattern, &reference.checkpoint)
        }),
        "reference does not match served model or base checkpoint"
    );

    let config_path = path.join("config.json");
    ensure!(config_path.is_file(), "served snapshot lacks config.json");
    crate::fidelity_match::check_kind(&path)?;
    let config_bytes = std::fs::read(&config_path)?;
    let config: Value = serde_json::from_slice(&config_bytes)
        .with_context(|| format!("invalid {}", config_path.display()))?;

    let Some(expected_tok) = reference
        .tokenizer_sha256
        .as_deref()
        .filter(|s| is_sha256_hex(s))
    else {
        bail!(
            "local reference lacks a valid tokenizer_sha256 to certify local quant {model}"
        );
    };
    let tok_path = if path.join("tokenizer.json").is_file() {
        path.join("tokenizer.json")
    } else if path.join("tekken.json").is_file() {
        path.join("tekken.json")
    } else {
        bail!("served snapshot lacks tokenizer.json / tekken.json to verify against reference tokenizer_sha256");
    };
    let actual_tok = format!("{:x}", Sha256::digest(std::fs::read(&tok_path)?));
    ensure!(
        actual_tok == expected_tok,
        "served snapshot {} sha256 ({actual_tok}) differs from reference tokenizer_sha256 ({expected_tok})",
        tok_path.file_name().unwrap().to_string_lossy()
    );

    let text_config = config.get("text_config").unwrap_or(&config);
    let vocab_size = text_config
        .get("vocab_size")
        .or_else(|| config.get("vocab_size"))
        .and_then(Value::as_u64);
    let unpadded_vocab = text_config
        .get("unpadded_vocab_size")
        .or_else(|| config.get("unpadded_vocab_size"))
        .and_then(Value::as_u64);
    if vocab_size.is_some() || unpadded_vocab.is_some() {
        let ref_vocab = reference.vocab as u64;
        ensure!(
            vocab_size == Some(ref_vocab) || unpadded_vocab == Some(ref_vocab),
            "served snapshot vocab_size ({vocab_size:?}, unpadded {unpadded_vocab:?}) differs from reference vocab ({ref_vocab})"
        );
    }

    let probe = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
        view: None,
        snapshot: path.clone(),
        config: config.clone(),
        quantize_config: None,
        weight_map: Default::default(),
        tensors: Vec::new(),
        missing_shards: Vec::new(),
        shard_bytes: 0,
    };
    let detected_family = cuteafd_loader::plan::family_registry::detect(&probe)
        .map(|f| f.id())
        .or_else(|| {
            cuteafd_loader::plan::family_registry::registry()
                .iter()
                .find_map(|f| f.launch_description(&config).ok().map(|_| f.id()))
        });
    if let (Some(ref_family), Some(detected)) = (reference.family.as_deref(), detected_family) {
        ensure!(
            detected == ref_family,
            "served snapshot family {detected} differs from reference family {ref_family}"
        );
    }

    let check_card_consistent = |source_repo: &str| -> Result<()> {
        if let Some(card) = crate::fidelity_match::read_card(&path)? {
            if let Some(rel) = card.relation.as_deref() {
                ensure!(
                    rel == "quantized",
                    "served snapshot README base_model_relation {rel} is not quantized"
                );
            }
            if !card.parents.is_empty() {
                ensure!(
                    card.parents.iter().all(|p| {
                        base_model_matches_reference(p, source_repo)
                            || base_model_matches_reference(p, &reference.checkpoint)
                    }),
                    "served snapshot README base_model {:?} disagrees with source {source_repo}",
                    card.parents
                );
            }
        }
        Ok(())
    };

    let addendum_path = path.join(ADDENDUM);
    if fitq2::detected(&config) || addendum_path.is_file() {
        fitq2::check_config(&config)?;
        let addendum_bytes = std::fs::read(&addendum_path).with_context(|| {
            format!("local FITQ 2.0 checkpoint requires readable {}", addendum_path.display())
        })?;
        let addendum = fitq2::unique_json(&addendum_bytes)
            .with_context(|| format!("invalid {ADDENDUM}"))?;
        ensure!(
            addendum["schema"].as_str() == Some("cuteafd-fitq-v1"),
            "unsupported {ADDENDUM} schema: {}",
            addendum["schema"]
        );
        let mut named_by_model_type = false;
        if let (Some(ref_family), Some(addendum_family)) = (
            reference.family.as_deref(),
            addendum.get("family").and_then(Value::as_str),
        ) {
            // The converter may write the checkpoint's model_type (hy_v4_flash) for the engine's family (hy4_flash).
            named_by_model_type = addendum_family != ref_family
                && detected_family == Some(ref_family)
                && config.get("model_type").and_then(Value::as_str) == Some(addendum_family);
            ensure!(
                addendum_family == ref_family || named_by_model_type,
                "served snapshot {ADDENDUM} family {addendum_family} differs from reference family {ref_family}"
            );
        }
        let source_repo = addendum
            .pointer("/source/repo")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("{ADDENDUM} missing source.repo"))?;
        let source_rev = addendum
            .pointer("/source/revision")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("{ADDENDUM} missing source.revision"))?;
        let base_weights = addendum
            .pointer("/base/weights_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("{ADDENDUM} missing base.weights_sha256"))?;
        let manifest_meta = read_fitq_manifest_provenance(&path)?;
        ensure!(
            manifest_meta.weights_sha256.as_deref() == Some(base_weights),
            "{ADDENDUM} base.weights_sha256 disagrees with fitq_manifest.json meta.weights_sha256"
        );
        if let (Some(manifest_mt), Some(cfg_mt)) = (
            manifest_meta.model_type.as_deref(),
            config.get("model_type").and_then(Value::as_str),
        ) {
            ensure!(
                manifest_mt == cfg_mt,
                "fitq_manifest.json model_type ({manifest_mt}) differs from config.json ({cfg_mt})"
            );
        }
        let arm = |key: &str| reference.generation_arm.as_ref().and_then(|g| g.get(key)).and_then(Value::as_str);
        let (manifest_cfg_sha, ref_cfg_sha) = (manifest_meta.config_sha256.as_deref(), arm("config_sha256"));
        if manifest_cfg_sha.is_none() || manifest_cfg_sha != ref_cfg_sha {
            // No checksum proves the original's config. Some packages record their own config.json,
            // which differs from it by quantization_config; for these, and for a family known only by
            // its model_type, the source revision decides.
            let own_config = manifest_cfg_sha == Some(format!("{:x}", Sha256::digest(&config_bytes)).as_str());
            let ref_rev = arm("snapshot_revision");
            let same_revision = ref_rev == Some(source_rev);
            if let (Some(manifest_cfg_sha), Some(ref_cfg_sha)) = (manifest_cfg_sha, ref_cfg_sha) {
                ensure!(
                    own_config && same_revision,
                    "fitq_manifest.json source config_sha256 ({manifest_cfg_sha}, source revision {source_rev}) differs from reference ({ref_cfg_sha}, revision {ref_rev:?})"
                );
            } else if own_config || named_by_model_type {
                // A reference with neither checksum nor revision contradicts nothing: source.repo decides below.
                ensure!(
                    same_revision || ref_rev.is_none(),
                    "{ADDENDUM} source.revision ({source_rev}) differs from reference revision {ref_rev:?}, and no config_sha256 proves the same original"
                );
            }
        }
        ensure!(
            base_model_matches_reference(source_repo, &reference.checkpoint),
            "local FITQ 2.0 source.repo ({source_repo}) differs from reference checkpoint ({})",
            reference.checkpoint
        );
        check_card_consistent(source_repo)?;
        return Ok(true);
    }

    let mc_path = path.join("cuteafd-mc.json");
    if mc_path.is_file() {
        let mc: Value = serde_json::from_slice(&std::fs::read(&mc_path)?)
            .with_context(|| format!("invalid {}", mc_path.display()))?;
        ensure!(
            mc["schema"].as_str() == Some("cuteafd-mc-v1"),
            "unsupported cuteafd-mc.json schema: {}",
            mc["schema"]
        );
        let source_repo = mc
            .pointer("/source/repo")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .context("cuteafd-mc.json missing source.repo")?;
        let _source_rev = mc
            .pointer("/source/revision")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .context("cuteafd-mc.json missing source.revision")?;
        ensure!(
            base_model_matches_reference(source_repo, &reference.checkpoint),
            "local MC source.repo ({source_repo}) differs from reference checkpoint ({})",
            reference.checkpoint
        );
        check_card_consistent(source_repo)?;
        return Ok(true);
    }

    if let Some(card) = crate::fidelity_match::read_card(&path)? {
        let relation = card
            .relation
            .as_deref()
            .context("local quant README.md requires base_model_relation: quantized")?;
        ensure!(
            relation == "quantized",
            "local quant README.md has non-quantized base_model_relation {relation}"
        );
        ensure!(
            !card.parents.is_empty(),
            "local quant README.md missing base_model"
        );
        ensure!(
            card.parents
                .iter()
                .all(|parent| base_model_matches_reference(parent, &reference.checkpoint)),
            "local quant README.md base_model {:?} differs from reference checkpoint ({})",
            card.parents,
            reference.checkpoint
        );
        let has_quant_config = config.get("quantization_config").is_some_and(|v| !v.is_null())
            || text_config.get("quantization_config").is_some_and(|v| !v.is_null());
        ensure!(
            has_quant_config,
            "local quant snapshot lacks quantization_config"
        );
        return Ok(true);
    }

    Ok(false)
}

fn validate_served_reference(reference: &Reference, model: &str, source: ReferenceSource<'_>) -> Result<()> {
    let model_level = matches!(source, ReferenceSource::Published)
        && crate::fidelity_dataset::same_base_checkpoint(&reference.checkpoint, model);
    let pinned_lfm3 = model == "LiquidAI/LFM3-1.7B-NVFP4"
        && reference.checkpoint == "LiquidAI/LFM3-1.7B";
    let local_quant = if !model_level
        && !pinned_lfm3
        && !reference.windows.is_empty()
        && reference.checkpoint != model
    {
        match source {
            ReferenceSource::Local { snapshot, .. } => {
                local_quant_matches_reference(reference, model, snapshot)?
            }
            ReferenceSource::Published => false,
        }
    } else {
        false
    };
    ensure!(
        model_level
            || local_quant
            || reference.models.iter().any(|pattern| crate::reference::glob(pattern, model)),
        "reference does not match served model"
    );
    if !model_level && !local_quant && !reference.windows.is_empty() && reference.checkpoint != model {
        let certified = match source {
            ReferenceSource::Local { snapshot, digest } => pinned_lfm3_vendor_reference(reference, model, snapshot, digest)?,
            ReferenceSource::Published => false,
        };
        ensure!(certified, "reference checkpoint differs from served checkpoint");
    }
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
    let mut capture = crate::fidelity_rows::Capture::begin(args)?;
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
    if !ancestry_match {
        let source = if dataset_identity.is_some() { ReferenceSource::Published }
            else { ReferenceSource::Local { snapshot, digest: &digest } };
        validate_served_reference(&reference, model, source)?;
    }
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
        if capture.is_some() { spec["dump_hashes"] = json!(true); }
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
            crate::fidelity_rows::score_compact_with_capture(reference.vocab, window, dump.as_ref().unwrap(),
                &mut f, capture.as_mut())?;
        }
        missing += f.missing;
        eprintln!("{}", format_window_progress_line(&window.id, &f));
        records.extend(f.records);
        progress(i + 1, windows.len(), &make_run(records.clone(), missing, engine.clone(), settings.clone(), shape.clone()));
    }
    let run = make_run(records, missing, engine, settings, shape);
    if let Some(capture) = capture {
        capture.finish(args.dump_dir.as_ref().unwrap(), &run, reference.vocab, windows.len())?;
    }
    Ok(run)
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

fn pairing(cross_checkpoint: bool, code_ab: bool, layout_ab: bool, kernel_ab: bool, hub: &std::path::Path) -> Pairing<'_> {
    if cross_checkpoint { Pairing::CrossCheckpoint { hub } }
    else if layout_ab { Pairing::LayoutChange }
    else if kernel_ab { Pairing::KernelChange }
    else if code_ab { Pairing::CodeChange } else { Pairing::SameCheckpoint }
}

/// The text report's statement that this verdict pairs two checkpoints, not two precisions.
fn cross_checkpoint_line(c: &CrossCheckpoints) -> String {
    format!("Cross-checkpoint comparison (cross_checkpoint: true): candidate {}@{} vs baseline {}@{}, \
        both resolved to reference root {}; not a same-checkpoint precision verdict.",
        c.candidate.checkpoint, c.candidate.revision, c.baseline.checkpoint, c.baseline.revision, c.reference_root)
}

/// The text report's statement of what a declared kernel A/B changes.
fn kernel_line(differences: &[LayoutDifference]) -> String {
    let value = |v: &Option<Value>| v.as_ref().map_or_else(|| "unset".into(),
        |v| v.as_str().map_or_else(|| v.to_string(), str::to_owned));
    let changed: Vec<_> = differences.iter().map(|d| format!("{} {} vs {}", d.key, value(&d.candidate), value(&d.baseline))).collect();
    format!("Kernel A/B (kernel_ab), candidate vs baseline: {}.", changed.join("; "))
}

pub(crate) fn dataset_cache_path(explicit: Option<PathBuf>) -> PathBuf {
    explicit.or_else(|| std::env::var_os("CUTEAFD_FIDELITY_CACHE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/cuteafd/fidelity"))
}

fn ensure_fixed_bootstrap(bootstrap: usize, seed: u64) -> Result<()> {
    ensure!(bootstrap == PAIRED_BOOTSTRAP && seed == PAIRED_SEED, "checked dual comparisons require 5000 bootstrap replicates and seed 20260829");
    Ok(())
}

fn checked_dual(ad: &Run, bd: &Run, ap: &Run, bp: &Run, cache: Option<PathBuf>, pairing: Pairing) -> Result<FullComparison> {
    let cache = dataset_cache_path(cache);
    let panel = crate::fidelity_dataset::load_cached_panel_metadata(&cache, ad)?
        .with_context(|| format!("authentic sealed offline metadata not found in {}", cache.display()))?;
    compare_dual_paired(ad, bd, ap, bp, &panel, pairing)
}

fn emit_dual(comparison: &FullComparison, out: Option<PathBuf>) -> Result<bool> {
    let text = serde_json::to_string_pretty(comparison)?;
    if let Some(path) = out { std::fs::write(path, &text)?; }
    println!("{text}");
    if let Some(checkpoints) = &comparison.checkpoints { eprintln!("{}", cross_checkpoint_line(checkpoints)); }
    if let Some(differences) = &comparison.decode.kernel_ab { eprintln!("{}", kernel_line(differences)); }
    if let Some(policy) = comparison.decode.paired_policy { eprintln!("Paired policy: {}", policy.description()); }
    eprintln!("Both {} statistical paths checked; separate agentic replay remains required.", comparison.tier.as_deref().unwrap_or("unknown tier"));
    Ok(comparison.pass)
}

/// Exit 0 pass / 3 gate failure / 1 error is handled at the daemon edge.
pub fn execute(args: Args) -> Result<bool> {
    match args.action {
        Action::DiagnoseNemochonk { captures, source, dataset_cache, job } => {
            let log = diagnose_1214::job_log(job)?;
            let diagnostics = crate::fidelity_dataset::full::nemochonk::run(
                &dataset_cache_path(dataset_cache), &source, &captures, job, &log)?;
            println!("{}", serde_json::to_string_pretty(&diagnostics)?);
            Ok(true) // Completion only, no qualification decision.
        }
        Action::Diagnose1214(inputs) => {
            let diagnostics = diagnose_1214::run(inputs)?;
            println!("{}", serde_json::to_string_pretty(&diagnostics)?);
            Ok(true) // Completed diagnostic, no qualification decision.
        }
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
        Action::CompareFull { a_decode, b_decode, a_prefill, b_prefill, bootstrap, seed, out, dataset_cache, cross_checkpoint, code_ab, layout_ab, kernel_ab } => {
            ensure_fixed_bootstrap(bootstrap, seed)?;
            let load = |path: PathBuf| -> Result<Run> { Ok(cuteafd_loader_io::read_json_file(&path)?) };
            let (ad, bd, ap, bp) = (load(a_decode)?, load(b_decode)?, load(a_prefill)?, load(b_prefill)?);
            ensure!(ad.tier == "full", "CompareFull requires the full tier");
            let hub = crate::fidelity_match::hub();
            let comparison = checked_dual(&ad, &bd, &ap, &bp, dataset_cache, pairing(cross_checkpoint, code_ab, layout_ab, kernel_ab, &hub))?;
            emit_dual(&comparison, out)
        }
        Action::Compare { a, b, score_path, top1_margin, kl_margin, bootstrap, seed, out, dataset_cache, cross_checkpoint, code_ab, layout_ab, kernel_ab } => {
            let a: Value = cuteafd_loader_io::read_json_file(&a)?;
            let b: Value = cuteafd_loader_io::read_json_file(&b)?;
            let hub = crate::fidelity_match::hub();
            if score_path == "both" {
                ensure!(top1_margin.is_none() && kl_margin.is_none(), "both paths require fixed margins");
                ensure_fixed_bootstrap(bootstrap, seed)?;
                let path = |value: &Value, name: &str| -> Result<Run> {
                    serde_json::from_value(value[name].clone()).with_context(|| format!("missing complete {name} scoring path"))
                };
                let comparison = checked_dual(&path(&a,"decode")?, &path(&b,"decode")?,
                    &path(&a,"prefill")?, &path(&b,"prefill")?, dataset_cache, pairing(cross_checkpoint, code_ab, layout_ab, kernel_ab, &hub))?;
                return emit_dual(&comparison, out);
            }
            let load = |value: Value| -> Result<Run> {
                let value = if value["schema"] == "cuteafd.fidelity.run/2" { value } else { value[&score_path].clone() };
                serde_json::from_value(value).context("missing selected scoring path")
            };
            let a = load(a)?;
            let b = load(b)?;
            let margin = if a.tier == "quick" { 0.01 } else { 0.005 };
            let comparison = compare_paired(&a, &b, top1_margin.unwrap_or(margin), kl_margin.unwrap_or(margin),
                bootstrap, seed, pairing(cross_checkpoint, code_ab, layout_ab, kernel_ab, &hub))?;
            let text = serde_json::to_string_pretty(&comparison)?;
            if let Some(path) = out { std::fs::write(path, &text)?; }
            println!("{text}");
            if let Some(checkpoints) = &comparison.checkpoints { eprintln!("{}", cross_checkpoint_line(checkpoints)); }
            if let Some(differences) = &comparison.kernel_ab { eprintln!("{}", kernel_line(differences)); }
            if let Some(policy) = comparison.paired_policy { eprintln!("Paired policy: {}", policy.description()); }
            eprintln!("This is a {}-only diagnostic. Precision defaults require both authenticated decode and prefill paths.", a.path_shape);
            Ok(comparison.pass)
        }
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
    ensure!(decode.reference_selection == prefill.reference_selection,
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
    let cache = dataset_cache_path(args.dataset_cache.clone());
    let (reference, digest, manifest_dataset) = match crate::fidelity_dataset::load_cached_checked(
        &cache,
        repo,
        revision,
        config,
        Some(&full_decode.reference_sha256),
    )? {
        Some(loaded) => loaded,
        None => bail!(
            "authentic sealed offline manifest for {repo}@{revision}/{config} not found in {} \
             (pass --dataset-cache or populate $CUTEAFD_FIDELITY_CACHE; refusing unverified derivation)",
            cache.display()
        ),
    };
    verify_loaded_reference(&reference, &digest, &manifest_dataset, full_decode, decode_keys)
}

fn verify_loaded_reference(
    reference: &Reference,
    digest: &str,
    manifest_dataset: &Value,
    full_decode: &Run,
    decode_keys: &std::collections::BTreeSet<RowKey>,
) -> Result<(Vec<String>, Vec<String>, Value)> {
    let dataset = full_decode.dataset.as_ref().context("missing dataset identity")?;
    ensure!(digest == full_decode.reference_sha256,
        "reference sha256 ({digest}) differs from full runs ({})", full_decode.reference_sha256);
    let expected_set_sha256 = if reference.set_sha256.is_empty() {
        digest
    } else {
        reference.set_sha256.as_str()
    };
    ensure!(full_decode.set_sha256 == expected_set_sha256,
        "full runs set_sha256 ({}) differs from reference ({expected_set_sha256})", full_decode.set_sha256);

    crate::fidelity_dataset::verify_dataset_identity(dataset, manifest_dataset)?;

    let ref_decode_windows = crate::fidelity_dataset::standard_windows(&reference, "decode", true)?;
    let ref_prefill_windows = crate::fidelity_dataset::standard_windows(&reference, "prefill", true)?;
    let decode_ids = crate::fidelity_dataset::standard_ids(&reference, "decode")?;
    let prefill_ids = crate::fidelity_dataset::standard_ids(&reference, "prefill")?;
    ensure!(ref_decode_windows.len() == decode_ids.len()
        && ref_prefill_windows.len() == prefill_ids.len(),
        "reference standard window counts differ");
    let balance = crate::fidelity_dataset::standard_balance(&reference);
    verify_reference_row_coverage(reference, decode_keys)?;
    Ok((decode_ids, prefill_ids, balance))
}

fn verify_reference_row_coverage(
    reference: &Reference,
    decode_keys: &std::collections::BTreeSet<RowKey>,
) -> Result<()> {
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
    Ok(())
}

/// Derived evidence names the source it was computed by, so an unidentified build refuses.
/// Only the packaged file counts: a runtime CUTEAFD_ENGINE_COMMIT cannot change it.
fn code_provenance(build: &BuildIdentity) -> Result<(&str, bool)> {
    build.commit.as_deref().zip(build.dirty)
        .context("unknown build commit or dirty state (no COMPILER_PROVENANCE.json beside this build); \
            refusing derivation without provenance: run it from a WIP slot")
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

// Reject circular proof artifacts independently of the expensive reference load.
fn require_independent_direct_artifact(direct_val: &Value, direct_path: &std::path::Path) -> Result<()> {
    ensure!(direct_val.get("derived_from_full").is_none() && direct_val.get("derivation").is_none(),
        "--verify-direct {} is a derived artifact (derived_from_full/derivation present); independent direct Standard-v2 artifact required",
        direct_path.display());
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
    ensure!(direct.reference_selection == derived.reference_selection,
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
    derive_standard_as(args, cuteafd_core::build_identity())
}

fn derive_standard_as(args: &DeriveStandardArgs, build: &BuildIdentity) -> Result<bool> {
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

    // Fail closed on circular/invalid --verify-direct artifacts before loading the sealed reference.
    let direct_inputs = if let Some(direct_path) = &args.verify_direct {
        let direct_bytes = std::fs::read(direct_path)
            .with_context(|| format!("cannot read --verify-direct {}", direct_path.display()))?;
        let direct_sha256 = format!("{:x}", Sha256::digest(&direct_bytes));
        let direct_val: Value = serde_json::from_slice(&direct_bytes)
            .with_context(|| format!("invalid JSON in --verify-direct {}", direct_path.display()))?;
        require_independent_direct_artifact(&direct_val, direct_path)?;
        ensure!(direct_val["tier"] == crate::fidelity_dataset::STANDARD_TIER,
            "--verify-direct {} is not a {} artifact", direct_path.display(), crate::fidelity_dataset::STANDARD_TIER);
        let direct_decode: Run = serde_json::from_value(direct_val["decode"].clone())
            .context("--verify-direct missing decode run")?;
        let direct_prefill: Run = serde_json::from_value(direct_val["prefill"].clone())
            .context("--verify-direct missing prefill run")?;
        Some((direct_path, direct_sha256, direct_decode, direct_prefill))
    } else {
        None
    };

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
    if let Some((direct_path, direct_sha256, direct_decode, direct_prefill)) = direct_inputs {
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

    let (code_commit, code_dirty) = code_provenance(build)?;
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
        "code_version": env!("CARGO_PKG_VERSION"),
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
    fn diagnose_nemochonk_requires_job_provenance() {
        let argv = ["fidelity", "diagnose-nemochonk", "--captures", ".", "--source", ".", "--job", "1"];
        assert!(Cli::try_parse_from(argv).is_ok());
        assert!(Cli::try_parse_from(&argv[..6]).is_err());
        for flag in ["--receipt", "--job-log", "--settings", "--bootstrap", "--estimator"] {
            assert!(Cli::try_parse_from(argv.into_iter().chain([flag, "override"])).is_err());
        }
    }

    #[test]
    fn diagnose_1214_requires_distinct_job_ids_without_manual_provenance() {
        let argv = ["fidelity", "diagnose-full-1214", "--captures", ".", "--source", ".",
            "--exact-job", "7", "--repeat-job", "7", "--int8-job", "9"];
        let parsed = Cli::try_parse_from(argv).unwrap();
        assert!(execute(parsed.args).unwrap_err().to_string().contains("independent"));
        for flag in ["--receipt", "--receipt-sha256", "--job-log", "--settings", "--bootstrap"] {
            assert!(Cli::try_parse_from(argv.into_iter().chain([flag,"override"])).is_err());
        }
    }

    #[test]
    fn capture_manifest_requires_a_fresh_full_published_run() {
        use crate::fidelity_rows::Capture;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_str().unwrap();
        assert!(Capture::begin(&parse(&[])).unwrap().is_none());
        let mut args = parse(&["--capture-manifest", "--dump-dir", path]);
        assert!(Capture::begin(&args).is_err());
        args.tier = "full".into();
        #[cfg(unix)]
        {
            let parent = tempfile::tempdir().unwrap();
            let link = parent.path().join("link");
            std::os::unix::fs::symlink(root.path(), &link).unwrap();
            args.dump_dir = Some(link);
            assert!(Capture::begin(&args).err().unwrap().to_string().contains("symlink"));
            args.dump_dir = Some(root.path().to_owned());
        }
        std::fs::write(root.path().join("old"), b"").unwrap();
        assert!(Capture::begin(&args).err().unwrap().to_string().contains("empty dump"));
        for flag in ["--reference", "--rows", "--api-key"] {
            assert!(Cli::try_parse_from(["fidelity", "run", "--arm", "base", "--out", "run.json",
                "--capture-manifest", "--dump-dir", path, flag, "value"]).is_err());
        }
    }

    #[test]
    fn kernel_ab_is_explicit_exclusive_and_named_in_the_text_verdict() {
        let parse = |flags: &[&str]| Cli::try_parse_from([&["fidelity", "compare", "a", "b"], flags].concat());
        let Action::Compare { kernel_ab, .. } = parse(&[]).unwrap().args.action else { panic!() };
        assert!(!kernel_ab);
        let Action::Compare { kernel_ab, .. } = parse(&["--kernel-ab"]).unwrap().args.action else { panic!() };
        assert!(kernel_ab);
        for other in ["--cross-checkpoint", "--code-ab", "--layout-ab"] { assert!(parse(&["--kernel-ab", other]).is_err(), "{other}"); }
        let line = kernel_line(&[LayoutDifference { key: "CUTEAFD_ERGO_SPARK_EXL3".into(), candidate: Some(json!("grouped")), baseline: Some(json!("rank")) },
            LayoutDifference { key: "fp8-head".into(), candidate: None, baseline: Some(json!("true")) }]);
        assert_eq!(line, "Kernel A/B (kernel_ab), candidate vs baseline: CUTEAFD_ERGO_SPARK_EXL3 grouped vs rank; fp8-head unset vs true.");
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
                let deadline = std::time::Instant::now() + Duration::from_secs(30);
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
        assert!(validate_served_reference(&reference, quant, ReferenceSource::Published).is_ok());
        assert!(validate_served_reference(&reference, quant, ReferenceSource::Local { snapshot: None, digest: "" }).is_err());
        assert!(validate_served_reference(&reference, "deepseek-ai/DeepSeek-V4-Pro-0731", ReferenceSource::Published).is_err());
        assert!(validate_served_reference(&reference, "deepseek-ai/DeepSeek-V4.1-Flash", ReferenceSource::Published).is_err());
    }

    #[test]
    #[ignore = "requires pinned LFM3 target and sealed BF16 reference"]
    fn pinned_lfm3_reference_accepts_only_the_sealed_manifest_and_served_revision() {
        let snapshot = PathBuf::from(std::env::var_os("LFM3_TEST_SNAPSHOT").unwrap());
        let root = PathBuf::from(std::env::var_os("LFM3_TEST_REFERENCE").unwrap());
        let target = "LiquidAI/LFM3-1.7B-NVFP4";
        let bytes = std::fs::read(root.join("quick.json")).unwrap();
        let reference: Reference = serde_json::from_slice(&bytes).unwrap();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        for (path, hash, expected) in [(Some(snapshot.as_path()), digest.as_str(), true),
            (Some(snapshot.as_path()), "changed", false), (None, digest.as_str(), false)] {
            assert_eq!(validate_served_reference(&reference, target,
                ReferenceSource::Local { snapshot: path, digest: hash }).is_ok(), expected);
        }
        assert!(validate_served_reference(&reference, "other/LFM3-1.7B-NVFP4",
            ReferenceSource::Local { snapshot: Some(&snapshot), digest: &digest }).is_err());
    }

    #[test]
    fn published_model_level_reference_accepts_quants_but_local_sources_remain_exact() {
        let qwen: Reference = serde_json::from_value(json!({"name":"test", "models":["Qwen/Qwen3.8-Flash-Next-FP8"],
            "checkpoint":"Qwen/Qwen3.8-Flash-Next-FP8", "vocab":248320,
            "expect":{"top1_min":0.94,"kl_max":0.04}})).unwrap();
        let quant = "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1";
        assert!(validate_served_reference(&qwen, quant, ReferenceSource::Published).is_ok());
        assert!(validate_served_reference(&qwen, quant, ReferenceSource::Local { snapshot: None, digest: "" }).is_err());
        assert!(validate_served_reference(&qwen, "zai-org/GLM-5.3-Flash", ReferenceSource::Published).is_err());
        let glm: Reference = serde_json::from_value(json!({"name":"test", "models":["zai-org/GLM-5.3-Flash"],
            "checkpoint":"zai-org/GLM-5.3-Flash", "vocab":154880,
            "expect":{"top1_min":0.93,"kl_max":0.05}})).unwrap();
        assert!(validate_served_reference(&glm, "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8", ReferenceSource::Published).is_ok());
        assert!(validate_served_reference(&glm, quant, ReferenceSource::Published).is_err());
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
    ) -> (PathBuf, String, Reference, Value, Vec<crate::reference::Position>) {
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

        let (reference, loaded_sha, manifest_dataset) = crate::fidelity_dataset::load_cached(
            &cache_root, crate::fidelity_dataset::REPOSITORY, &revision, config,
        ).unwrap().expect("sealed cache fixture must load");
        assert_eq!(loaded_sha, manifest_sha256);
        (cache_root, manifest_sha256, reference, manifest_dataset, records)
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

    // The end-to-end sealed fixture requires all 64 * 512 * 1024 entries; build and
    // verify it once, then reuse the loaded reference for every manifest-metadata and
    // row-coverage refusal check instead of decoding 64 windows a dozen times.
    #[test]
    fn derive_standard_happy_path_writes_provenance_and_verifies_independent_direct() {
        let dir = tempfile::tempdir().unwrap();
        let (cache_root, manifest_sha256, reference, manifest_dataset, records) =
            build_sealed_cache_fixture(dir.path());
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

        // A runtime CUTEAFD_ENGINE_COMMIT override cannot alter derivation provenance.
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

        let build = BuildIdentity { commit: Some("a".repeat(40)), dirty: Some(false), remote: None };

        let args = DeriveStandardArgs {
            full_decode: fd_path.clone(),
            full_prefill: fp_path.clone(),
            out: out_path.clone(),
            verify_direct: Some(direct_path),
            dataset_cache: Some(cache_root.clone()),
        };
        if cuteafd_core::build_identity().commit.is_none() {
            // Even through derive_standard() (which reads build_identity()), CUTEAFD_ENGINE_COMMIT
            // must never supply derivation provenance.
            let err = derive_standard(&args).unwrap_err().to_string();
            assert!(err.contains("unknown build commit") && !out_path.exists(), "{err}");
        }
        let err = derive_standard_as(&args, &BuildIdentity::default()).unwrap_err().to_string();
        assert!(err.contains("unknown build commit") && !out_path.exists(), "{err}");
        assert!(derive_standard_as(&args, &build).unwrap());

        let derived: Value = serde_json::from_slice(&std::fs::read(&out_path).unwrap()).unwrap();
        assert_eq!(derived["tier"], crate::fidelity_dataset::STANDARD_TIER);
        assert_eq!(derived["derived_from_full"], true);
        assert_eq!(derived["verdict"]["pass"], true);
        assert_eq!(derived["prefill_verdict"]["pass"], true);
        assert_eq!(derived["derivation"]["derived_from_full"], true);
        assert_eq!(derived["derivation"]["reference_verified"], true);
        assert_eq!(derived["derivation"]["code_commit"], "a".repeat(40));
        assert_eq!(derived["derivation"]["code_dirty"], false);
        assert_eq!(derived["derivation"]["code_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(derived["derivation"]["standard_subset"]["sha256"], crate::fidelity_dataset::STANDARD_SPLIT_SHA256);
        assert_eq!(derived["derivation"]["full_decode_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(derived["derivation"]["full_prefill_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(derived["derivation"]["verified_direct"]["exact_match"], true);
        assert_eq!(derived["derivation"]["verified_direct"]["decode_gen_rows"], 8192);
        assert_eq!(derived["derivation"]["verified_direct"]["prefill_gen_rows"], 8192);

        // Never treat another derived artifact as independent direct evidence.
        let circular_out = dir.path().join("must-not-exist-circular.json");
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: fd_path.clone(),
            full_prefill: fp_path.clone(),
            out: circular_out.clone(),
            verify_direct: Some(out_path),
            dataset_cache: Some(cache_root.clone()),
        }).unwrap_err().to_string();
        assert!(err.contains("is a derived artifact"), "{err}");
        assert!(!circular_out.exists());

        // End-to-end sealed-reference verification refusal via derive_standard leaves output absent (#1521).
        let bad_fd_path = dir.path().join("bad-ref-sha-decode.json");
        let bad_fp_path = dir.path().join("bad-ref-sha-prefill.json");
        let bad_sha = "f".repeat(64);
        std::fs::write(&bad_fd_path, serde_json::to_vec(&synthetic_full_run("decode-shaped", &bad_sha, records.clone())).unwrap()).unwrap();
        std::fs::write(&bad_fp_path, serde_json::to_vec(&synthetic_full_run("prefill-shaped", &bad_sha, records.clone())).unwrap()).unwrap();
        let bad_out = dir.path().join("must-not-exist-bad-ref.json");
        let err = derive_standard(&DeriveStandardArgs {
            full_decode: bad_fd_path,
            full_prefill: bad_fp_path,
            out: bad_out.clone(),
            verify_direct: None,
            ..args
        }).unwrap_err().to_string();
        assert!(err.contains("reference sha256"), "{err}");
        assert!(!bad_out.exists());

        // Reuse the loaded sealed reference to verify manifest-metadata and coverage refusals.
        let all_keys: std::collections::BTreeSet<RowKey> = records.iter().map(row_key).collect();

        // Reference (manifest) SHA mismatch fails closed.
        let mut bad = synthetic_full_run("decode-shaped", &"f".repeat(64), Vec::new());
        let err = verify_loaded_reference(&reference, &manifest_sha256, &manifest_dataset, &bad, &all_keys)
            .unwrap_err().to_string();
        assert!(err.contains("reference sha256"), "{err}");

        // set_sha256 mismatch against authentic manifest fails closed.
        bad.reference_sha256 = manifest_sha256.clone();
        bad.set_sha256 = "e".repeat(64);
        let err = verify_loaded_reference(&reference, &manifest_sha256, &manifest_dataset, &bad, &all_keys)
            .unwrap_err().to_string();
        assert!(err.contains("set_sha256"), "{err}");

        // Claimed publication metadata in Full runs' dataset MUST match the sealed manifest.
        let pub_cases: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
            ("qualification", Box::new(|ds| { ds["qualification"] = json!("reference"); }), "dataset.qualification"),
            ("root_checkpoint", Box::new(|ds| { ds["root_checkpoint"]["id"] = json!("Fabricated/Root"); }), "dataset.root_checkpoint"),
            ("text_checkpoint", Box::new(|ds| { ds["text_checkpoint"] = json!("Fabricated/Text"); }), "dataset.text_checkpoint"),
            ("extra_field", Box::new(|ds| { ds["spoofed"] = json!(true); }), "dataset publication metadata"),
        ];
        for (name, mutate, expected) in pub_cases {
            let mut mutated = synthetic_full_run("decode-shaped", &manifest_sha256, Vec::new());
            mutate(mutated.dataset.as_mut().unwrap());
            let err = verify_loaded_reference(&reference, &manifest_sha256, &manifest_dataset, &mutated, &all_keys)
                .unwrap_err().to_string();
            assert!(err.contains(expected), "pub case {name}: {err}");
        }

        // Missing window, missing block, and missing single row all fail closed against the reference.
        let missing_win: std::collections::BTreeSet<RowKey> =
            records.iter().filter(|p| p.window != "e08").map(row_key).collect();
        assert!(missing_win.len() < all_keys.len());
        let err = verify_reference_row_coverage(&reference, &missing_win).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        let missing_block: std::collections::BTreeSet<RowKey> =
            records.iter().filter(|p| p.block != "D").map(row_key).collect();
        let err = verify_reference_row_coverage(&reference, &missing_block).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        let missing_row: std::collections::BTreeSet<RowKey> =
            records.iter().filter(|p| !(p.window == "a00" && p.position == 512)).map(row_key).collect();
        let err = verify_reference_row_coverage(&reference, &missing_row).unwrap_err().to_string();
        assert!(err.contains("differs from authentic reference"), "{err}");

        // Reuse the preexisting generated metadata fixture for contract checks only.
        // Delete its dense fixture after the dense loader tests: the checked comparator
        // must not need any tensors, nor a locally present model snapshot.
        let dense = cache_root.join(crate::fidelity_dataset::REPOSITORY.replace('/', "--"))
            .join("1".repeat(40)).join("qwen4-v2_synthetic_test/tensors/shared.safetensors");
        std::fs::remove_file(dense).unwrap();
        let mut fd = full_decode.clone();
        let mut fp = full_prefill.clone();
        for run in [&mut fd, &mut fp] {
            run.settings["snapshot"] = json!(format!("/missing/snapshots/{}", "a".repeat(40)));
            run.settings["build"] = json!({"commit":"test-build"});
        }
        let verified = crate::fidelity_dataset::load_cached_panel_metadata(&cache_root, &fd).unwrap().unwrap();
        let full = compare_dual_paired(&fd, &fd, &fp, &fp, &verified, Pairing::SameCheckpoint).unwrap();
        assert!(full.pass && full.diagnostic_pass == Some(true));
        assert!(full.decode.candidate_verdict.as_ref().unwrap().pass);
        let mut truncated = fd.clone();
        truncated.score.records.pop();
        truncated.score = Fidelity::from_records(truncated.score.records);
        assert!(compare_dual_paired(&truncated, &truncated, &fp, &fp, &verified, Pairing::SameCheckpoint).is_err());
        let direct = build_independent_direct_standard(&reference, &manifest_sha256, &records);
        let (mut sd, mut sp): (Run, Run) = (serde_json::from_value(direct["decode"].clone()).unwrap(),
            serde_json::from_value(direct["prefill"].clone()).unwrap());
        sd.settings = fd.settings.clone();
        sp.settings = fp.settings.clone();
        sd.verify_rows = Some(16);
        let panel = crate::fidelity_dataset::load_cached_panel_metadata(&cache_root, &sd).unwrap().unwrap();
        let standard = compare_dual_paired(&sd, &sd, &sp, &sp, &panel, Pairing::SameCheckpoint).unwrap();
        assert!(standard.pass && standard.tier.as_deref() == Some(crate::fidelity_dataset::STANDARD_TIER));
        assert_eq!(standard.decode.paired_policy, Some(crate::fidelity::PairedPolicy::StandardV2PointKlUpper95));
        assert_eq!(full.decode.paired_policy, Some(crate::fidelity::PairedPolicy::StrictBothUpper95));
        let both_path = dir.path().join("checked-standard.json");
        write_json(&both_path, &json!({"decode":sd,"prefill":sp}));
        let output = dir.path().join("checked-standard-result.json");
        let cli = Cli::try_parse_from(["fidelity","compare",both_path.to_str().unwrap(),both_path.to_str().unwrap(),
            "--score-path","both","--dataset-cache",cache_root.to_str().unwrap(),"--out",output.to_str().unwrap()]).unwrap();
        assert!(execute(cli.args).unwrap());
        let saved: Value = cuteafd_loader_io::read_json_file(&output).unwrap();
        assert_eq!(saved["pass"], true);
        assert_eq!(saved["tier"], crate::fidelity_dataset::STANDARD_TIER);
        assert_eq!(saved["decode"]["bootstrap"], PAIRED_BOOTSTRAP);
        assert_eq!(saved["decode"]["paired_policy"], "standard_v2_point_kl_upper95");
        let cli = Cli::try_parse_from(["fidelity","compare",both_path.to_str().unwrap(),both_path.to_str().unwrap(),
            "--score-path","both","--dataset-cache",cache_root.to_str().unwrap(),"--top1-margin","0.01"]).unwrap();
        assert!(execute(cli.args).is_err());
        let mut bad = sd.clone();
        bad.dataset.as_mut().unwrap()["standard_subset"]["mode"] = json!(crate::fidelity_dataset::STANDARD_FALLBACK);
        assert!(panel.verify(&bad).is_err());
        let mut bad_prefill = sp.clone();
        bad_prefill.verify_rows = Some(16);
        assert!(compare_dual_paired(&sd, &sd, &bad_prefill, &bad_prefill, &panel, Pairing::SameCheckpoint).is_err());
        let mut bad = sd.clone();
        bad.reference_selection.as_mut().unwrap().text_checkpoint = Some("other/text".into());
        assert!(panel.verify(&bad).is_err());
        let mut bad = sd.clone();
        bad.settings["settings"][1]["source"] = json!("unresolved");
        assert!(compare_dual_paired(&bad, &bad, &sp, &sp, &panel, Pairing::SameCheckpoint).is_err());
        let code = compare_dual_paired(&sd, &sd, &sp, &sp, &panel, Pairing::CodeChange).unwrap();
        assert!(!code.pass && code.diagnostic_pass == Some(true));
        assert_eq!(code.decision, Some(crate::fidelity::Decision::Unqualified));

        // The same already-generated sealed fixture feeds the HTTP report path.
        // Dense tensors are still absent; both paths must use the core qualifier.
        for (id, decode, prefill) in [("fidelity", &sd, &sp), ("fidelity_full", &fd, &fp)] {
            let mut report = crate::sample::full_report();
            let mut value = crate::panels::fidelity::record(decode, None);
            for (key, field) in crate::panels::fidelity::record(prefill, None).as_object().unwrap() {
                if key.starts_with("prefill") { value[key] = field.clone(); }
            }
            report.panels = vec![crate::report::PanelResult { id: id.into(), passes: vec![value], ..Default::default() }];
            let earlier = report.clone();
            crate::http::attach_fidelity_comparison(&mut report, |id| earlier.panel(id).cloned(), "fixture",
                Pairing::SameCheckpoint, &cache_root);
            let latest = report.panel(id).unwrap().latest().unwrap();
            assert_eq!(latest["paired_joint"]["comparison"]["pass"], true);
            assert_eq!(latest["paired_joint"]["comparison"]["diagnostic_pass"], true);
            assert_eq!(latest["paired_joint"]["comparison"]["decode"]["decision_scope"], "precision_qualification");
            assert_eq!(latest["paired_prefill"]["comparison"]["decision_scope"], "path_diagnostic");
            let policy = crate::fidelity::PairedPolicy::for_tier(&decode.tier);
            assert_eq!(latest["paired_joint"]["comparison"]["decode"]["paired_policy"], json!(policy));
            assert_eq!(latest["paired_prefill"]["comparison"]["paired_policy"], json!(policy));
            for width in [320.0,960.0] {
                let svg = crate::render::report::panel_body_svg(&report,id,width);
                assert!(svg.contains("Joint precision qualification: PASS"));
                assert!(svg.contains("Paired prefill · qualification: PASS"));
                assert!(svg.contains("KL delta: +0.000000 nat"));
                assert!(svg.contains("Top-1 loss: +0.000 pp"));
                assert!(svg.contains(policy.description()));
            }
            // No partial joint pass, even from complete-looking rows on a verified cache.
            report.panels[0].partial = Some(latest.clone());
            crate::http::attach_fidelity_comparison(&mut report, |id| earlier.panel(id).cloned(), "partial",
                Pairing::SameCheckpoint, &cache_root);
            assert!(report.panel(id).unwrap().latest().unwrap()["paired_joint"]["unavailable"].is_string());
        }


    }

    #[test]
    fn derivation_needs_both_the_commit_and_the_dirty_state() {
        let build = |commit: Option<&str>, dirty| BuildIdentity { commit: commit.map(Into::into), dirty, remote: None };
        assert!(code_provenance(&build(None, Some(false))).is_err());
        assert!(code_provenance(&build(Some("abc123"), None)).is_err());
        assert_eq!(code_provenance(&build(Some("abc123"), Some(true))).unwrap(), ("abc123", true));
    }

    // Artifact and pairing guards run *before* the reference loader.  Test
    // them through their real entry points without regenerating the unrelated
    // 64-window tensor fixture for every invalid field.
    fn compact_full_run(path_shape: &str) -> Run {
        synthetic_full_run(path_shape, &"a".repeat(64), vec![
            test_position("ctx", 1, true, 0.002),
            test_position("gen", 2, true, 0.002),
        ])
    }

    #[test]
    fn derive_standard_refuses_incomplete_or_wrong_tier_or_shape() {
        let dir = tempfile::tempdir().unwrap();
        let artifact = dir.path().join("full.json");
        let clean = compact_full_run("decode-shaped");
        write_json(&artifact, &clean);
        assert!(load_full_run(&artifact, "decode-shaped").is_ok());
        let cases: Vec<(Box<dyn Fn(&mut Run)>, &str)> = vec![
            (Box::new(|r| r.score.missing = 1), "incomplete full run"),
            (Box::new(|r| r.score.non_finite = 1), "non-finite"),
            (Box::new(|r| r.tier = crate::fidelity_dataset::STANDARD_TIER.into()), "expected tier"),
            (Box::new(|r| r.path_shape = "prefill-shaped".into()), "expected path_shape"),
        ];
        for (mutate, expected) in cases {
            let mut bad = clean.clone();
            mutate(&mut bad);
            write_json(&artifact, &bad);
            let err = load_full_run(&artifact, "decode-shaped").unwrap_err().to_string();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn derive_standard_refuses_missing_cache_and_asymmetric_rows_without_output() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("empty-cache");
        std::fs::create_dir(&cache).unwrap();
        let fd = dir.path().join("full-decode.json");
        let fp = dir.path().join("full-prefill.json");
        let out = dir.path().join("must-not-exist.json");
        // Verify CLI parsing accepts --dataset-cache and rejects raw --reference override.
        let parsed = Cli::try_parse_from([
            "fidelity", "derive-standard",
            "--full-decode", fd.to_str().unwrap(),
            "--full-prefill", fp.to_str().unwrap(),
            "--dataset-cache", cache.to_str().unwrap(),
            "--verify-direct", "direct.json",
            "--out", out.to_str().unwrap(),
        ]).unwrap();
        assert!(matches!(parsed.args.action, Action::DeriveStandard { .. }));
        assert!(Cli::try_parse_from([
            "fidelity", "derive-standard",
            "--full-decode", fd.to_str().unwrap(),
            "--full-prefill", fp.to_str().unwrap(),
            "--reference", "raw.json",
            "--out", out.to_str().unwrap(),
        ]).is_err());

        let args = DeriveStandardArgs {
            full_decode: fd.clone(), full_prefill: fp.clone(), out: out.clone(),
            verify_direct: None, dataset_cache: Some(cache),
        };
        write_json(&fd, &compact_full_run("decode-shaped"));
        let mut prefill = compact_full_run("prefill-shaped");
        write_json(&fp, &prefill);
        let err = derive_standard(&args).unwrap_err().to_string();
        assert!(err.contains("refusing unverified derivation"), "{err}");
        assert!(!out.exists());
        prefill.score = Fidelity::from_records(vec![prefill.score.records[0].clone()]);
        write_json(&fp, &prefill);
        let err = derive_standard(&args).unwrap_err().to_string();
        assert!(err.contains("do not cover the exact same"), "{err}");
        assert!(!out.exists());
        prefill.score = Fidelity::from_records(vec![prefill.score.records[0].clone(); 2]);
        write_json(&fp, &prefill);
        let err = derive_standard(&args).unwrap_err().to_string();
        assert!(err.contains("duplicate row"), "{err}");
        assert!(!out.exists());
    }

    #[test]
    fn derive_standard_refuses_metadata_mismatches() {
        let base_decode = compact_full_run("decode-shaped");
        let base_prefill = compact_full_run("prefill-shaped");
        assert!(ensure_full_pair_identity(&base_decode, &base_prefill).is_ok());

        let cases: Vec<(&str, Box<dyn FnOnce(&mut Run)>, &str)> = vec![
            ("settings", Box::new(|r| { r.settings["settings"][1]["value"] = json!("int4"); }), "settings"),
            ("snapshot", Box::new(|r| { r.settings["snapshot"] = json!("/hf/models--qwen4/snapshots/rev2"); }), "snapshot"),
            ("checkpoint", Box::new(|r| { r.checkpoint = "other/checkpoint".into(); }), "checkpoints differ"),
            ("ref_sha", Box::new(|r| { r.reference_sha256 = "c".repeat(64); }), "reference_sha256 differ"),
            ("dataset", Box::new(|r| { r.dataset.as_mut().unwrap()["revision"] = json!("2".repeat(40)); }), "dataset identity differ"),
            ("engine", Box::new(|r| { r.engine = "other-engine".into(); }), "engine"),
        ];
        for (name, mutate, expected) in cases {
            let mut bad = base_prefill.clone();
            mutate(&mut bad);
            let err = ensure_full_pair_identity(&base_decode, &bad).unwrap_err().to_string();
            assert!(err.contains(expected), "case {name}: {err}");
        }
    }

    #[test]
    fn verify_direct_rejects_circular_proof_markers_without_a_full_reference() {
        let path = std::path::Path::new("direct.json");
        require_independent_direct_artifact(&json!({"tier": crate::fidelity_dataset::STANDARD_TIER}), path).unwrap();
        for value in [json!({"derived_from_full": true}), json!({"derived_from_full": false}),
            json!({"derivation": {}}), json!({"derivation": null})] {
            let error = require_independent_direct_artifact(&value, path).unwrap_err().to_string();
            assert!(error.contains("--verify-direct direct.json is a derived artifact"), "{error}");
            assert!(error.contains("independent direct Standard-v2 artifact required"), "{error}");
        }
    }

    #[test]
    fn derive_standard_verify_direct_refuses_metadata_coverage_row_and_verdict_mismatches() {
        // verify_direct_path is the exact comparison used by --verify-direct.
        // It needs one ctx and one gen row, not a full sealed reference per
        // mutation. The circular-proof / full-cache roundtrip is covered by
        // the opt-in integration test.
        let mut derived = compact_full_run("decode-shaped");
        derived.tier = crate::fidelity_dataset::STANDARD_TIER.into();
        assert!(crate::fidelity::verdict(&derived).pass);
        assert_eq!(verify_direct_path("decode", &derived, &derived).unwrap(), 1);

        let meta_cases: Vec<(&str, Box<dyn FnOnce(&mut Run)>, &str)> = vec![
            ("settings", Box::new(|r| { r.settings["settings"][1]["value"] = json!("int4"); }), "settings"),
            ("engine", Box::new(|r| { r.engine = "other-engine".into(); }), "engine"),
            ("checkpoint", Box::new(|r| { r.checkpoint = "other/ckpt".into(); }), "checkpoint"),
            ("dataset", Box::new(|r| { r.dataset.as_mut().unwrap()["revision"] = json!("9".repeat(40)); }), "dataset/standard_subset"),
        ];
        for (name, mutate, expected) in meta_cases {
            let mut bad = derived.clone();
            mutate(&mut bad);
            let err = verify_direct_path("decode", &derived, &bad).unwrap_err().to_string();
            assert!(err.contains(expected), "direct meta case {name}: {err}");
        }

        // Dropping an informational context row is still a coverage error.
        let mut bad = derived.clone();
        bad.score = Fidelity::from_records(vec![bad.score.records[1].clone()]);
        let err = verify_direct_path("decode", &derived, &bad).unwrap_err().to_string();
        assert!(err.contains("row coverage"), "{err}");

        // Changing a gen row without changing the aggregate verdict is refused.
        let mut bad = derived.clone();
        bad.score.records[1].argmax = 999;
        let err = verify_direct_path("decode", &derived, &bad).unwrap_err().to_string();
        assert!(err.contains("generated row") && err.contains("differs from direct"), "{err}");

        // A high-KL generated row fails the same calibrated verdict.
        let mut bad = derived.clone();
        bad.score.records[1].kl = 0.50;
        let err = verify_direct_path("decode", &derived, &bad).unwrap_err().to_string();
        assert!(err.contains("verdict.pass"), "{err}");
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

    fn schema2_local_reference(
        checkpoint: &str,
        models: Vec<&str>,
        family: Option<&str>,
        vocab: usize,
        tokenizer_sha256: Option<&str>,
        config_sha256: Option<&str>,
    ) -> Reference {
        let mut val = json!({
            "schema": "cuteafd.fidelity.reference/2",
            "name": checkpoint,
            "checkpoint": checkpoint,
            "models": models,
            "vocab": vocab,
            "set_sha256": "a".repeat(64),
            "expect": {"top1_min": 0.90, "kl_max": 0.06},
            "quick_windows": ["w0"],
            "windows": [{
                "id": "w0",
                "block": "A",
                "bucket": "0-2K",
                "tokens": [1, 2, 3],
                "roles": ["ctx", "ctx", "gen"],
                "score_from": 2,
                "top_k": 1,
                "positions": [{"pos": 2, "next": 3, "next_lp": -0.1, "top": [{"id": 3, "lp": -0.1}], "tail_lp": -2.3}]
            }]
        });
        if let Some(f) = family {
            val["family"] = json!(f);
        }
        if let Some(tok) = tokenizer_sha256 {
            val["tokenizer_sha256"] = json!(tok);
        }
        if let Some(cfg_sha) = config_sha256 {
            val["generation_arm"] = json!({"config_sha256": cfg_sha});
        }
        serde_json::from_value(val).unwrap()
    }

    fn seed_local_fitq2_quant(
        dir: &std::path::Path,
        source_repo: &str,
        family: &str,
        model_type: &str,
        vocab: usize,
        tokenizer_bytes: &[u8],
        weights_sha256: &str,
        source_config_sha256: &str,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tokenizer_bytes).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": model_type,
                "quantization_config": {
                    "quant_method": "fitq",
                    "version": "2.0-dev",
                    "tile_order": "input_major",
                    "manifest": "fitq_manifest.json"
                },
                "text_config": {
                    "num_hidden_layers": 2,
                    "vocab_size": vocab
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("cuteafd.json"),
            serde_json::to_vec(&json!({
                "schema": "cuteafd-fitq-v1",
                "family": family,
                "source": {"repo": source_repo, "revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"},
                "base": {"weights_sha256": weights_sha256},
                "required_features": []
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec(&json!({
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {
                    "partial": null,
                    "weights_sha256": weights_sha256,
                    "model": {
                        "model_type": model_type,
                        "config_sha256": source_config_sha256
                    }
                },
                "tensors": {}
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn local_quant_reference_accepts_verified_fitq2_mc_and_readme_quants() {
        let base = "meta-models/Muse-Glimmer-1.5-30B";
        let tok_bytes = br#"{"version":"1.0","model":{"vocab":{"a":0}}}"#;
        let tok_sha = format!("{:x}", Sha256::digest(tok_bytes));
        let weights_sha = "1".repeat(64);
        let src_cfg_sha = "3".repeat(64);

        // 1. Unpublished local FITQ 2.0 quant (no README.md), evaluated against local reference
        //    both when reference.models lists only the base model and when it lists the quant.
        let tmp = tempfile::tempdir().unwrap();
        let quant_dir = tmp.path().join("Muse-Glimmer-1.5-30B-FITQ2-K6");
        seed_local_fitq2_quant(
            &quant_dir,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        let ref_base_only = schema2_local_reference(
            base,
            vec![base],
            Some("muse_glimmer"),
            202048,
            Some(&tok_sha),
            Some(&src_cfg_sha),
        );
        let ref_with_quant = schema2_local_reference(
            base,
            vec![base, "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6"],
            Some("muse_glimmer"),
            202048,
            Some(&tok_sha),
            Some(&src_cfg_sha),
        );
        for reference in [&ref_base_only, &ref_with_quant] {
            assert!(validate_served_reference(
                reference,
                quant_dir.to_str().unwrap(),
                ReferenceSource::Local { snapshot: Some(&quant_dir), digest: "" },
            ).is_ok());
            assert!(validate_served_reference(
                reference,
                "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
                ReferenceSource::Local { snapshot: Some(&quant_dir), digest: "" },
            ).is_ok());
        }

        // 2. Same FITQ 2.0 quant staged inside a local HF hub cache layout.
        let hub_snap = tmp
            .path()
            .join("hub/models--wrldsuksgo2mars--Muse-Glimmer-1.5-30B-FITQ2-K6/snapshots")
            .join("0".repeat(39) + "1");
        seed_local_fitq2_quant(
            &hub_snap,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        assert!(validate_served_reference(
            &ref_base_only,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&hub_snap), digest: "" },
        ).is_ok());

        // 3. Local MC package (`cuteafd-mc.json`, no README.md) matching base model & tokenizer.
        let mc_dir = tmp.path().join("local-mc");
        std::fs::create_dir_all(&mc_dir).unwrap();
        std::fs::write(mc_dir.join("tokenizer.json"), tok_bytes).unwrap();
        std::fs::write(mc_dir.join("config.json"), json!({"vocab_size": 202048}).to_string()).unwrap();
        std::fs::write(
            mc_dir.join("cuteafd-mc.json"),
            json!({"schema": "cuteafd-mc-v1", "source": {"repo": base, "revision": "abc123"}}).to_string(),
        ).unwrap();
        assert!(validate_served_reference(
            &ref_base_only,
            "local/Muse-Glimmer-MC",
            ReferenceSource::Local { snapshot: Some(&mc_dir), digest: "" },
        ).is_ok());

        // 4. Local quantized checkpoint with `README.md` (`base_model_relation: quantized`) + quantized config.
        let card_dir = tmp.path().join("local-exl3");
        std::fs::create_dir_all(&card_dir).unwrap();
        std::fs::write(card_dir.join("tokenizer.json"), tok_bytes).unwrap();
        std::fs::write(
            card_dir.join("config.json"),
            json!({"vocab_size": 202048, "quantization_config": {"quant_method": "exl3", "bits": 6}}).to_string(),
        ).unwrap();
        std::fs::write(
            card_dir.join("README.md"),
            format!("---\nbase_model: {base}\nbase_model_relation: quantized\n---\n"),
        ).unwrap();
        assert!(validate_served_reference(
            &ref_base_only,
            "local/Muse-Glimmer-EXL3-K6",
            ReferenceSource::Local { snapshot: Some(&card_dir), digest: "" },
        ).is_ok());
    }

    #[test]
    fn local_hy4_fitq2_packages_match_only_their_own_original() {
        let tok_bytes = br#"{"version":"1.0","model":{"vocab":{"a":0}}}"#;
        let tok_sha = format!("{:x}", Sha256::digest(tok_bytes));
        let tmp = tempfile::tempdir().unwrap();
        let originals = [("tencent/Hy4-flash", "a".repeat(40), "4".repeat(64)), ("tencent/Hy4.1-flash", "b".repeat(40), "5".repeat(64))];
        let reference = |repo: &str, revision: Option<&str>, config: &str| {
            let mut r = schema2_local_reference(repo, vec!["*"], Some("hy4_flash"), 120832, Some(&tok_sha), Some(config));
            if let Some(revision) = revision {
                r.generation_arm.as_mut().unwrap()["snapshot_revision"] = json!(revision);
            }
            r
        };
        // As converted: cuteafd.json names the model_type, the manifest records the package's own config.json.
        let package = |name: &str, repo: &str, revision: &str, recorded: Option<&str>| {
            let dir = tmp.path().join(name);
            let seed = |sha: &str| seed_local_fitq2_quant(
                &dir, repo, "hy_v4_flash", "hy_v4_flash", 120832, tok_bytes, &"1".repeat(64), sha);
            seed("");
            let own = format!("{:x}", Sha256::digest(std::fs::read(dir.join("config.json")).unwrap()));
            seed(recorded.unwrap_or(&own));
            let mut addendum: Value = serde_json::from_slice(&std::fs::read(dir.join("cuteafd.json")).unwrap()).unwrap();
            addendum["source"]["revision"] = json!(revision);
            std::fs::write(dir.join("cuteafd.json"), addendum.to_string()).unwrap();
            dir
        };
        let check = |r: &Reference, dir: &std::path::Path| validate_served_reference(
            r, "local/quant", ReferenceSource::Local { snapshot: Some(dir), digest: "" },
        ).map(|_| ()).map_err(|e| format!("{e:#}"));

        for (i, (repo, revision, config)) in originals.iter().enumerate() {
            let right = reference(repo, Some(revision), config);
            let dir = package(&format!("own-{i}"), repo, revision, None);
            check(&right, &dir).unwrap();
            check(&right, &package(&format!("original-{i}"), repo, revision, Some(config))).unwrap();

            // The other release, in both directions: by its revision, and by its name alone.
            let (other, other_revision, other_config) = &originals[1 - i];
            let err = check(&reference(other, Some(other_revision), other_config), &dir).unwrap_err();
            assert!(err.contains("config_sha256"), "{err}");
            let err = check(&reference(other, Some(revision), config), &dir).unwrap_err();
            assert!(err.contains("source.repo"), "{err}");

            // Its own original, but nothing shows that the config is the same.
            for r in [reference(repo, Some(other_revision), config), reference(repo, None, config)] {
                assert!(check(&r, &dir).unwrap_err().contains("config_sha256"));
            }
            let foreign = package(&format!("foreign-{i}"), repo, revision, Some(&"f".repeat(64)));
            assert!(check(&right, &foreign).unwrap_err().contains("config_sha256"));

            // A reference without the config checksum: its revision decides, whatever the package recorded.
            let without_checksum = |mut r: Reference| {
                r.generation_arm.as_mut().unwrap().as_object_mut().unwrap().remove("config_sha256");
                r
            };
            let original = tmp.path().join(format!("original-{i}"));
            for dir in [&dir, &original, &foreign] {
                check(&without_checksum(reference(repo, Some(revision), config)), dir).unwrap();
                let err = check(&without_checksum(reference(repo, Some(other_revision), config)), dir).unwrap_err();
                assert!(err.contains("source.revision"), "{err}");
                // With no revision either, the repository still tells the releases apart.
                check(&without_checksum(reference(repo, None, config)), dir).unwrap();
                let err = check(&without_checksum(reference(other, None, other_config)), dir).unwrap_err();
                assert!(err.contains("source.repo"), "{err}");
            }

            // The model_type stands for the family only where the engine detects that family.
            let mut other_family = reference(repo, Some(revision), config);
            other_family.family = Some("muse_glimmer".into());
            assert!(check(&other_family, &dir).unwrap_err().contains("family"));
        }

        // Other families, named by the engine's own name with the original's checksum, are judged as before:
        // the revision doesn't matter, because a new revision may leave the config as it was.
        let base = "meta-models/Muse-Glimmer-1.5-30B";
        let dir = tmp.path().join("muse");
        seed_local_fitq2_quant(&dir, base, "muse_glimmer", "muse_glimmer", 202048, tok_bytes, &"1".repeat(64), &"3".repeat(64));
        let mut muse = schema2_local_reference(base, vec!["*"], Some("muse_glimmer"), 202048, Some(&tok_sha), Some(&"3".repeat(64)));
        muse.generation_arm.as_mut().unwrap()["snapshot_revision"] = json!("c".repeat(40));
        check(&muse, &dir).unwrap();
        muse.generation_arm.as_mut().unwrap().as_object_mut().unwrap().remove("config_sha256");
        check(&muse, &dir).unwrap();
    }

    /// Both packages of Ling-3.3-flash in their full size, headers only: the bench knows the family, the bits of the experts
    /// and with them the limits, and takes a reference of the original and none of Ling-3.2-flash.
    #[test]
    fn ling33_fitq2_packages_are_scored_against_their_original_only() {
        use cuteafd_loader_ling33::families::ling33::testing;
        let tok_bytes = br#"{"version":"1.0","model":{"vocab":{"a":0}}}"#;
        let tok_sha = format!("{:x}", Sha256::digest(tok_bytes));
        let (root, revision, weights) = (crate::fidelity_dataset::LING33_ROOT, "b".repeat(40), "1".repeat(64));
        let reference = |repo: &str, family: &str| {
            let mut r = schema2_local_reference(repo, vec!["*"], Some(family), 157184, Some(&tok_sha), Some(&"4".repeat(64)));
            r.generation_arm.as_mut().unwrap()["snapshot_revision"] = json!(revision);
            r
        };
        for (expert, bits, limits, fp8) in [(testing::expert_code_4bpw as fn(usize) -> &'static str, 3.75, (0.93, 0.06)),
            (testing::expert_code_2bpw, 1.75, (0.90, 0.08))].into_iter().flat_map(|case| [(case, false), (case, true)]).map(|((expert, bits, limits), fp8)| (expert, bits, limits, fp8)) {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            // With KDA f_proj and g_proj in BF16, and in FP8 as the original has them (#1666).
            testing::write_gated_package(dir, testing::dense_code_4bpw, expert, |name| fp8 && testing::kda_gate(name), |manifest| {
                manifest["meta"]["weights_sha256"] = json!(weights);
            });
            std::fs::write(dir.join("tokenizer.json"), tok_bytes).unwrap();
            for family in ["ling33", "bailing_moe_v3_vl"] {
                std::fs::write(dir.join("cuteafd.json"), json!({"schema": "cuteafd-fitq-v1", "family": family, "base": {"weights_sha256": weights},
                    "source": {"repo": root, "revision": revision}, "required_features": []}).to_string()).unwrap();
                let check = |r: Reference| validate_served_reference(&r, "local/Ling-3.3-flash-FITQ2",
                    ReferenceSource::Local { snapshot: Some(dir), digest: "" }).map_err(|e| format!("{e:#}"));
                check(reference(root, "ling33")).unwrap();
                assert!(check(reference(root, "ling3")).unwrap_err().contains("family"));
                assert!(check(reference("inclusionAI/Ling-3.2-flash", "ling33")).unwrap_err().contains("source.repo"));
            }
            let precision = crate::fidelity_precision::resolve("local/Ling-3.3-flash-FITQ2", Some(dir), &json!([]), root, None).unwrap();
            assert_eq!((precision.expert_bpw, precision.tier.bars()), (bits, limits));

            let path = dir.join("fitq_manifest.json");
            let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(manifest["meta"].get("required_features"), fp8.then(|| json!(["exact_block_float"])).as_ref());
            manifest["meta"]["required_features"] = json!(["exact_block_float", "future"]);
            std::fs::write(&path, manifest.to_string()).unwrap();
            let refused = validate_served_reference(&reference(root, "ling33"), "local/Ling-3.3-flash-FITQ2", ReferenceSource::Local { snapshot: Some(dir), digest: "" });
            assert!(format!("{:#}", refused.unwrap_err()).contains("required_features"));
            assert!(crate::fidelity_precision::resolve("local/Ling-3.3-flash-FITQ2", Some(dir), &json!([]), root, None).is_err());
        }
    }

    #[test]
    fn local_quant_reference_fails_closed_on_mismatches() {
        let base = "meta-models/Muse-Glimmer-1.5-30B";
        let tok_bytes = br#"{"version":"1.0","model":{"vocab":{"a":0}}}"#;
        let tok_sha = format!("{:x}", Sha256::digest(tok_bytes));
        let weights_sha = "1".repeat(64);
        let src_cfg_sha = "3".repeat(64);
        let reference = schema2_local_reference(
            base,
            vec![base],
            Some("muse_glimmer"),
            202048,
            Some(&tok_sha),
            Some(&src_cfg_sha),
        );

        let tmp = tempfile::tempdir().unwrap();
        let good_dir = tmp.path().join("good");
        seed_local_fitq2_quant(
            &good_dir,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );

        // Missing snapshot fails closed.
        assert!(validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: None, digest: "" },
        ).is_err());

        // Reference without tokenizer_sha256 fails closed.
        let no_tok_ref = schema2_local_reference(base, vec![base], Some("muse_glimmer"), 202048, None, None);
        assert!(validate_served_reference(
            &no_tok_ref,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&good_dir), digest: "" },
        ).is_err());

        // Reference whose `models` matches neither served model nor base checkpoint fails closed.
        let wrong_models_ref = schema2_local_reference(
            base,
            vec!["other/Model"],
            Some("muse_glimmer"),
            202048,
            Some(&tok_sha),
            Some(&src_cfg_sha),
        );
        assert!(validate_served_reference(
            &wrong_models_ref,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&good_dir), digest: "" },
        ).is_err());

        // Mismatched base model (`source.repo`) fails closed.
        let wrong_base = tmp.path().join("wrong-base");
        seed_local_fitq2_quant(
            &wrong_base,
            "meta-models/Other-Model-30B",
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Other-Model-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&wrong_base), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("source.repo"), "{err}");

        // Mismatched tokenizer fails closed.
        let wrong_tok = tmp.path().join("wrong-tok");
        seed_local_fitq2_quant(
            &wrong_tok,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            br#"{"version":"1.0","model":{"vocab":{"b":0}}}"#,
            &weights_sha,
            &src_cfg_sha,
        );
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&wrong_tok), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("tokenizer"), "{err}");

        // Mismatched model family (via cuteafd.json AND via registered family detection) fails closed.
        let wrong_family = tmp.path().join("wrong-family");
        seed_local_fitq2_quant(
            &wrong_family,
            base,
            "qwen3_5",
            "qwen3_5",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&wrong_family), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("family"), "{err}");

        // Mismatched vocab size fails closed.
        let wrong_vocab = tmp.path().join("wrong-vocab");
        seed_local_fitq2_quant(
            &wrong_vocab,
            base,
            "muse_glimmer",
            "muse_glimmer",
            128000,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&wrong_vocab), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("vocab"), "{err}");

        // Tampered weights_sha256 binding between cuteafd.json and fitq_manifest.json fails closed.
        let bad_binding = tmp.path().join("bad-binding");
        seed_local_fitq2_quant(
            &bad_binding,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        std::fs::write(
            bad_binding.join("cuteafd.json"),
            serde_json::to_vec(&json!({
                "schema": "cuteafd-fitq-v1",
                "family": "muse_glimmer",
                "source": {"repo": base, "revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"},
                "base": {"weights_sha256": "9".repeat(64)},
                "required_features": []
            })).unwrap(),
        ).unwrap();
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&bad_binding), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("weights_sha256"), "{err}");

        // Mismatched source config_sha256 between fitq_manifest.json and reference generation_arm fails closed.
        let wrong_src_cfg = tmp.path().join("wrong-src-cfg");
        seed_local_fitq2_quant(
            &wrong_src_cfg,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &"f".repeat(64),
        );
        let err = validate_served_reference(
            &reference,
            "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6",
            ReferenceSource::Local { snapshot: Some(&wrong_src_cfg), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("config_sha256"), "{err}");

        // Spoofed hub snapshot path fails closed.
        let hub_snap = tmp
            .path()
            .join("hub/models--wrldsuksgo2mars--Muse-Glimmer-1.5-30B-FITQ2-K6/snapshots")
            .join("0".repeat(39) + "1");
        seed_local_fitq2_quant(
            &hub_snap,
            base,
            "muse_glimmer",
            "muse_glimmer",
            202048,
            tok_bytes,
            &weights_sha,
            &src_cfg_sha,
        );
        let err = validate_served_reference(
            &reference,
            "other/Spoofed-Name",
            ReferenceSource::Local { snapshot: Some(&hub_snap), digest: "" },
        ).unwrap_err().to_string();
        assert!(err.contains("hub repository"), "{err}");

        // README.md with finetune relation or unquantized config fails closed.
        for (label, yaml, quant_cfg) in [
            ("finetune", format!("base_model: {base}\nbase_model_relation: finetune"), json!({"quant_method": "exl3", "bits": 6})),
            ("no-relation", format!("base_model: {base}"), json!({"quant_method": "exl3", "bits": 6})),
            ("unquantized", format!("base_model: {base}\nbase_model_relation: quantized"), Value::Null),
        ] {
            let d = tmp.path().join(label);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("tokenizer.json"), tok_bytes).unwrap();
            std::fs::write(
                d.join("config.json"),
                json!({"vocab_size": 202048, "quantization_config": quant_cfg}).to_string(),
            ).unwrap();
            std::fs::write(d.join("README.md"), format!("---\n{yaml}\n---\n")).unwrap();
            assert!(validate_served_reference(
                &reference,
                "local/bad-quant",
                ReferenceSource::Local { snapshot: Some(&d), digest: "" },
            ).is_err(), "{label} must fail closed");
        }
    }
}
