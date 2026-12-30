//! The dSpark drafter of a V4.1 FITQ 2.0 target. The packages store the drafter dequantized to BF16, which has no
//! loader; the official checkpoint they were made from holds the same drafter in the FP8 and MXFP4 storage the draft
//! programs run. So the drafter is a checkpoint of its own: the target supplies no draft tensor, and only the shards
//! that hold `mtp.*` have to be present in the drafter's snapshot.
use super::*;
use crate::families::deepseek_v41::v41_config::V41TextConfig;
use cuteafd_core::launch_settings::{V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION};

/// The shards of the default drafter: every `mtp.*` tensor of the official checkpoint and nothing else.
pub const SHARDS: [&str; 3] = ["model-00044-of-00048.safetensors", "model-00045-of-00048.safetensors",
    "model-00046-of-00048.safetensors"];
/// Tensors up to this size are compared with the target's own copy.
const COMPARED_BYTES: u64 = 64 << 10;

/// A FITQ 2.0 package's own draft tensors are BF16: only [`OfficialV41Catalog::draft`] of a target with an attached
/// drafter can be sized or loaded.
pub const NOT_BUNDLED: &str = "a V4.1 FITQ 2.0 package has no dSpark this engine runs; attach its drafter checkpoint";

pub fn is_draft_tensor(name: &str) -> bool { name.starts_with("mtp.") }

/// How to get drafter `model`: the whole repository, or only the files the drafter reads.
pub fn remedy(model: &str, revision: Option<&str>) -> String {
    let revision = revision.map(|revision| format!(" --revision {revision}")).unwrap_or_default();
    let files = if model == V41_FITQ_DSPARK {
        format!(" (only the drafter's files: `hf download {model} config.json model.safetensors.index.json {}{revision}`)",
            SHARDS.join(" "))
    } else { String::new() };
    format!("run `nest hf download {model}{revision}`{files} or set SPECULATOR=off")
}

/// The snapshot of `model`, or of the default drafter. The pinned revision belongs to the default model only.
pub fn resolve(model: Option<&str>, revision: Option<&str>, hf_home: Option<&Path>) -> Result<PathBuf> {
    let model = model.unwrap_or(V41_FITQ_DSPARK);
    let revision = revision.or((model == V41_FITQ_DSPARK).then_some(V41_FITQ_DSPARK_REVISION));
    cuteafd_loader_io::resolve_snapshot_at_revision(model, hf_home, revision)
        .and_then(|found| found.snapshot_path.context("no such snapshot"))
        .with_context(|| format!("drafter {model}@{} is unavailable; {}", revision.unwrap_or("main"), remedy(model, revision)))
}

/// What a launch says about its drafter: the snapshot the launcher resolved, or a repository and revision by name, and
/// the HF home to look them up in.
#[derive(Debug, Clone, Copy, Default)]
pub struct Named<'a> {
    pub snapshot: Option<&'a Path>,
    pub model: Option<&'a str>,
    pub revision: Option<&'a str>,
    pub hf_home: Option<&'a Path>,
}

/// The snapshot `target` drafts from, or `None` where it runs its own dSpark or does not draft. The planner, the
/// launcher's check before a restart and the server all decide here. Without a named HF home the drafter comes from the
/// hub cache that holds `target`.
pub fn choose(target: &Path, fitq2: bool, drafts: bool, named: Named) -> Result<Option<PathBuf>> {
    if !fitq2 || !drafts {
        // A drafter that would never run is a mistake in the config.
        ensure!(named.snapshot.is_none() && named.model.is_none() && named.revision.is_none(),
            "{} {}; unset SPECULATOR_MODEL_ID and SPECULATOR_MODEL_REVISION (--drafter-snapshot)", target.display(),
            if drafts { "drafts with its own dSpark" } else { "does not draft with SPECULATOR=off" });
        return Ok(None);
    }
    if let Some(snapshot) = named.snapshot { return Ok(Some(snapshot.to_path_buf())); }
    // A hub snapshot is HF_HOME/hub/models--ORG--NAME/snapshots/REVISION.
    let own = || crate::plan::checkpoint::companion::hub_source(target).and_then(|_| target.ancestors().nth(4));
    resolve(named.model, named.revision, named.hf_home.or_else(own)).map(Some)
}

/// Open drafter `snapshot` for `target`: complete, in a storage the draft programs run, and of the same geometry.
/// Reads configs and headers only.
pub fn open_for(target: &V41TextConfig, snapshot: &Path) -> Result<OfficialV41Catalog> {
    let drafter = open(snapshot)?;
    check_fit(target, drafter.config().text())?;
    Ok(drafter)
}

/// [`open_for`] by the `config.json` of a FITQ 2.0 target, without opening the target itself.
pub fn check(config: &serde_json::Value, snapshot: &Path) -> Result<()> {
    let target = OfficialV41Config::from_fitq2_json(&serde_json::to_vec(config)?)?;
    open_for(target.text(), snapshot).map(drop)
}

/// The files of drafter `snapshot` a launch reads.
pub fn files(snapshot: &Path) -> Result<BTreeSet<String>> {
    #[derive(Deserialize)]
    struct Index { weight_map: BTreeMap<String, String> }
    let index: Index = cuteafd_loader_io::read_json_file(&crate::plan::checkpoint::index_path(snapshot)?)?;
    let shards: BTreeSet<String> = index.weight_map.into_iter().filter(|(name, _)| is_draft_tensor(name))
        .map(|(_, shard)| shard).collect();
    ensure!(!shards.is_empty(), "{} has no dSpark tensors", snapshot.display());
    Ok(shards.into_iter().chain(["config.json".into(), "model.safetensors.index.json".into()]).collect())
}

/// Open the draft tensors of `snapshot`, a complete official checkpoint or one with only the files of [`files`].
pub fn open(snapshot: &Path) -> Result<OfficialV41Catalog> {
    let source = crate::plan::checkpoint::companion::hub_source(snapshot);
    let fix = || match &source {
        Some((model, revision)) => remedy(model, Some(revision)),
        None => remedy(V41_FITQ_DSPARK, Some(V41_FITQ_DSPARK_REVISION)),
    };
    ensure!(snapshot.join("config.json").is_file(), "drafter {} has no config.json; {}", snapshot.display(), fix());
    let config = raw_config(snapshot)?;
    ensure!(!fitq2::is_v41_fitq2(&config) && !exl3::is_v41_exl3(&config),
        "drafter {} is quantized; a FITQ 2.0 target drafts with the FP8 and MXFP4 dSpark of the official checkpoint \
        ({V41_FITQ_DSPARK})", snapshot.display());
    let missing = files(snapshot).with_context(|| fix())?.into_iter()
        .filter(|file| !snapshot.join(file).is_file()).collect::<Vec<_>>();
    ensure!(missing.is_empty(), "drafter {} lacks {}; {}", snapshot.display(), missing.join(", "), fix());
    let mut catalog = read_official_v41_role_catalog(snapshot, "drafter", is_draft_tensor)
        .with_context(|| format!("dSpark drafter {}", snapshot.display()))?;
    catalog.tensors.retain(|tensor| is_draft_tensor(&tensor.metadata.name));
    ensure!(!catalog.tensors.is_empty(), "drafter {} has no dSpark tensors", snapshot.display());
    Ok(catalog)
}

/// Whether `drafter` can draft for `target`: the drafter reads the target's hidden states, embedding and vocabulary.
pub fn check_fit(target: &V41TextConfig, drafter: &V41TextConfig) -> Result<()> {
    for (what, target, drafter) in [
        ("hidden_size", target.hidden_size, drafter.hidden_size),
        ("vocab_size", target.vocab_size, drafter.vocab_size),
        ("num_hidden_layers", target.num_hidden_layers, drafter.num_hidden_layers),
        ("num_nextn_predict_layers", target.num_nextn_predict_layers, drafter.num_nextn_predict_layers),
        ("dspark_block_size", target.dspark_block_size, drafter.dspark_block_size),
        ("dspark_noise_token_id", target.dspark_noise_token_id, drafter.dspark_noise_token_id),
        ("dspark_markov_rank", target.dspark_markov_rank, drafter.dspark_markov_rank),
        ("dspark_n_routed_experts", target.dspark_n_routed_experts, drafter.dspark_n_routed_experts),
        ("dspark_num_experts_per_tok", target.dspark_num_experts_per_tok, drafter.dspark_num_experts_per_tok),
    ] {
        ensure!(target == drafter, "drafter pairing mismatch: {what}: drafter={drafter}, target={target}");
    }
    ensure!(target.dspark_target_layer_ids == drafter.dspark_target_layer_ids,
        "drafter pairing mismatch: dspark_target_layer_ids: drafter={:?}, target={:?}",
        drafter.dspark_target_layer_ids, target.dspark_target_layer_ids);
    Ok(())
}

/// The first small draft tensor, a norm or bias, whose stored bytes differ between the target's own copy and `drafter`.
/// None when all match: the target was quantized with this drafter.
pub fn first_difference(target: &OfficialV41Catalog, drafter: &OfficialV41Catalog) -> Result<Option<String>> {
    let mut compared = 0usize;
    for tensor in drafter.tensors() {
        let ours = &tensor.metadata;
        if ours.byte_length > COMPARED_BYTES { continue; }
        // The package has no scales and stores the matrices in another format.
        let Ok(theirs) = target.tensor(&ours.name) else { continue };
        if theirs.metadata.dtype != ours.dtype { continue; }
        compared += 1;
        if theirs.metadata.shape != ours.shape || theirs.metadata.byte_length != ours.byte_length {
            return Ok(Some(ours.name.clone()));
        }
        let read = |catalog: &OfficialV41Catalog| -> Result<Vec<u8>> {
            let mut bytes = vec![0; usize::try_from(ours.byte_length)?];
            catalog.coordinator_tensor_reader(&ours.name)?.read_into(0, &mut bytes)?;
            Ok(bytes)
        };
        if read(target)? != read(drafter)? { return Ok(Some(ours.name.clone())); }
    }
    ensure!(compared > 0, "{} and {} share no dSpark tensor to compare", target.snapshot().display(),
        drafter.snapshot().display());
    Ok(None)
}

impl OfficialV41Catalog {
    /// Draft with `drafter`. The target's own draft tensors leave this catalog, so nothing reads or charges them.
    pub fn attach_drafter(&mut self, drafter: OfficialV41Catalog) -> Result<()> {
        ensure!(self.fitq2.is_some(), "{} drafts with its own dSpark", self.snapshot.display());
        check_fit(self.config().text(), drafter.config().text())?;
        self.retain_non_draft(|name| !is_draft_tensor(name))?;
        self.drafter = Some(Box::new(drafter));
        Ok(())
    }

    /// The catalog that supplies the dSpark tensors: the attached drafter, else this checkpoint.
    pub fn draft(&self) -> &OfficialV41Catalog { self.drafter.as_deref().unwrap_or(self) }

    /// The attached drafter, for loads that follow its own snapshot.
    pub fn external_drafter(&self) -> Option<&OfficialV41Catalog> { self.drafter.as_deref() }
}

#[cfg(any(test, feature = "test-support"))]
impl OfficialV41Catalog {
    /// This official checkpoint as a FITQ 2.0 package stores its drafter: matrices in BF16, no scales.
    pub fn with_test_fitq2(mut self) -> Self {
        self.fitq2 = Some(Default::default());
        self.tensors.retain(|tensor| !is_draft_tensor(&tensor.metadata.name) || !tensor.metadata.name.ends_with(".scale"));
        for tensor in self.tensors.iter_mut().filter(|tensor| is_draft_tensor(&tensor.metadata.name)) {
            let meta = &mut tensor.metadata;
            if meta.dtype == DType::F8E4M3 || meta.name.contains(".ffn.experts.") {
                let count = meta.shape.iter().product::<usize>() as u64;
                (meta.dtype, meta.byte_length) = (DType::Bf16, 2 * count);
            }
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::write_v41_snapshot;

    /// The fixture's headers over sparse payloads in the published layout: the drafter fills [`SHARDS`] alone.
    fn write_published_layout(dir: &Path) -> Result<()> {
        let source = tempfile::tempdir()?;
        write_v41_snapshot(source.path());
        let catalog = read_official_v41_catalog(source.path())?;
        let others: Vec<u32> = (1..=48).filter(|shard| !(44..=46).contains(shard)).collect();
        let mut shards: BTreeMap<String, Vec<&SafetensorsTensorMetadata>> = BTreeMap::new();
        for (index, tensor) in catalog.tensors().iter().enumerate() {
            let shard = if is_draft_tensor(&tensor.metadata.name) { SHARDS[index % 3].to_owned() }
                else { format!("model-{:05}-of-00048.safetensors", others[index % others.len()]) };
            shards.entry(shard).or_default().push(&tensor.metadata);
        }
        let mut weight_map = serde_json::Map::new();
        for (shard, tensors) in &shards {
            let (mut header, mut end) = (serde_json::Map::new(), 0);
            for meta in tensors {
                let dtype = match meta.dtype { DType::F8E4M3 => "F8_E4M3", DType::F8E8M0 => "F8_E8M0", DType::Bf16 => "BF16",
                    DType::F32 => "F32", DType::I64 => "I64", DType::U8 => "U8", DType::I8 => "I8", ref other => anyhow::bail!("fixture dtype {other:?}") };
                header.insert(meta.name.clone(), serde_json::json!({"dtype": dtype, "shape": meta.shape,
                    "data_offsets": [end, end + meta.byte_length]}));
                end += meta.byte_length;
                weight_map.insert(meta.name.clone(), shard.clone().into());
            }
            let header = serde_json::to_vec(&header)?;
            let path = dir.join(shard);
            std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header].concat())?;
            File::options().write(true).open(&path)?.set_len(8 + header.len() as u64 + end)?;
        }
        std::fs::copy(source.path().join("config.json"), dir.join("config.json"))?;
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({"weight_map": weight_map}).to_string())?;
        Ok(())
    }

    /// A snapshot with only the files a drafter reads, like a partial download of `official`.
    fn drafter_files_of(official: &Path) -> Result<tempfile::TempDir> {
        let partial = tempfile::tempdir()?;
        for file in files(official)? {
            std::fs::copy(official.join(&file), partial.path().join(&file))?;
        }
        Ok(partial)
    }

    #[test]
    fn a_snapshot_of_the_drafter_files_opens_and_a_missing_one_is_named() -> Result<()> {
        let official = tempfile::tempdir()?;
        write_published_layout(official.path())?;
        let partial = drafter_files_of(official.path())?;
        assert_eq!(files(official.path())?, SHARDS.into_iter().chain(["config.json", "model.safetensors.index.json"])
            .map(String::from).collect());
        let drafter = open(partial.path())?;
        let whole = open(official.path())?;
        let names = |catalog: &OfficialV41Catalog| catalog.tensors().iter().map(|t| t.metadata.name.clone()).collect::<Vec<_>>();
        assert_eq!((names(&drafter).len(), names(&drafter)), (2401, names(&whole)));
        assert!(names(&drafter).iter().all(|name| is_draft_tensor(name)));
        // The target's shards are not there, so opening the snapshot as a target has to fail.
        assert!(read_official_v41_catalog(partial.path()).is_err());

        let shard = drafter.tensors()[0].shard.clone();
        std::fs::remove_file(partial.path().join(&shard))?;
        let error = format!("{:#}", open(partial.path()).unwrap_err());
        assert!(error.contains(&shard) && error.contains("nest hf download") && error.contains("SPECULATOR=off"), "{error}");
        std::fs::remove_file(partial.path().join("config.json"))?;
        assert!(open(partial.path()).unwrap_err().to_string().contains("has no config.json"));
        Ok(())
    }

    #[test]
    fn a_missing_default_drafter_names_both_downloads() {
        let home = tempfile::tempdir().unwrap();
        let error = format!("{:#}", resolve(None, None, Some(home.path())).unwrap_err());
        let revision = format!("--revision {V41_FITQ_DSPARK_REVISION}");
        assert!(error.contains(&format!("`nest hf download {V41_FITQ_DSPARK} {revision}`")), "{error}");
        assert!(error.contains(&format!("`hf download {V41_FITQ_DSPARK} config.json model.safetensors.index.json \
            model-00044-of-00048.safetensors model-00045-of-00048.safetensors model-00046-of-00048.safetensors {revision}`")), "{error}");
        // The pinned revision and the shard names belong to the default repository.
        let other = format!("{:#}", resolve(Some("someone/drafter"), None, Some(home.path())).unwrap_err());
        assert!(other.contains("`nest hf download someone/drafter`") && !other.contains(V41_FITQ_DSPARK_REVISION)
            && !other.contains("model-00044"), "{other}");
    }

    /// Two hub caches: without a named home the target's own hub supplies the drafter, whatever the default home is.
    #[test]
    fn the_drafter_comes_from_the_target_s_hub_unless_something_is_named() -> Result<()> {
        let (ours, other) = (tempfile::tempdir()?, tempfile::tempdir()?);
        let hub = |home: &Path, model: &str, revision: &str| -> Result<PathBuf> {
            let snapshot = home.join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")));
            std::fs::create_dir_all(&snapshot)?;
            Ok(snapshot)
        };
        let target = hub(ours.path(), "someone/fitq", "rev")?;
        let default = |home: &Path| hub(home, V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION);
        let elsewhere = default(other.path())?;
        let missing = format!("{:#}", choose(&target, true, true, Named::default()).unwrap_err());
        assert!(missing.contains("is unavailable") && missing.contains("SPECULATOR=off"), "{missing}");
        let beside = default(ours.path())?;
        assert_eq!(choose(&target, true, true, Named::default())?, Some(beside));
        let home = Named { hf_home: Some(other.path()), ..Default::default() };
        assert_eq!(choose(&target, true, true, home)?, Some(elsewhere));
        let named = hub(ours.path(), "someone/drafter", "abc")?;
        assert_eq!(choose(&target, true, true, Named { model: Some("someone/drafter"), revision: Some("abc"), ..Default::default() })?,
            Some(named));
        let path = Path::new("/launcher");
        assert_eq!(choose(&target, true, true, Named { snapshot: Some(path), ..home })?, Some(path.to_path_buf()));
        Ok(())
    }

    #[test]
    fn a_target_with_its_own_dspark_or_without_one_takes_no_drafter() -> Result<()> {
        let target = Path::new("target");
        for (fitq2, drafts) in [(false, true), (false, false), (true, false)] {
            assert_eq!(choose(target, fitq2, drafts, Named::default())?, None);
        }
        for named in [Named { snapshot: Some(target), ..Default::default() }, Named { model: Some("a/b"), ..Default::default() },
            Named { revision: Some("abc"), ..Default::default() }] {
            for (fitq2, drafts, reason) in [(false, true, "drafts with its own dSpark"),
                (false, false, "does not draft with SPECULATOR=off"), (true, false, "does not draft with SPECULATOR=off")] {
                let error = choose(target, fitq2, drafts, named).unwrap_err().to_string();
                assert!(error.contains(reason) && error.contains("unset SPECULATOR_MODEL_ID"), "{named:?}: {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_fitq2_target_drafts_from_the_attached_checkpoint_alone() -> Result<()> {
        let official = tempfile::tempdir()?;
        write_v41_snapshot(official.path());
        let partial = drafter_files_of(official.path())?;
        let mut target = read_official_v41_catalog(official.path())?.with_test_fitq2();
        assert!(std::ptr::eq(target.draft(), &target));
        assert!(target.has_tensor_matching(is_draft_tensor));
        target.attach_drafter(open(partial.path())?)?;
        assert!(!target.has_tensor_matching(is_draft_tensor), "the package's own copy is still in the target");
        assert_eq!(target.draft().snapshot(), partial.path());
        assert_eq!(target.external_drafter().map(|drafter| drafter.tensors().len()), Some(2401));
        assert!(target.has_tensor_matching(|name| name == "layers.0.ffn.gate.weight"));

        let mut native = read_official_v41_catalog(official.path())?;
        assert!(native.attach_drafter(open(partial.path())?).unwrap_err().to_string().contains("its own dSpark"));
        Ok(())
    }

    #[test]
    fn a_drafter_of_another_geometry_is_refused_by_the_field_that_differs() -> Result<()> {
        let official = tempfile::tempdir()?;
        write_v41_snapshot(official.path());
        let config = read_official_v41_config(official.path())?;
        let text = config.text();
        check_fit(text, text)?;
        type Change = fn(&mut V41TextConfig);
        let changes: [(&str, Change); 10] = [
            ("hidden_size", |t| t.hidden_size = 4096), ("vocab_size", |t| t.vocab_size += 1),
            ("num_hidden_layers", |t| t.num_hidden_layers -= 1), ("num_nextn_predict_layers", |t| t.num_nextn_predict_layers = 2),
            ("dspark_block_size", |t| t.dspark_block_size -= 1), ("dspark_noise_token_id", |t| t.dspark_noise_token_id -= 1),
            ("dspark_markov_rank", |t| t.dspark_markov_rank += 1), ("dspark_n_routed_experts", |t| t.dspark_n_routed_experts = 64),
            ("dspark_num_experts_per_tok", |t| t.dspark_num_experts_per_tok = 2),
            ("dspark_target_layer_ids", |t| t.dspark_target_layer_ids = vec![36, 37, 38]),
        ];
        for (field, change) in changes {
            let mut other = text.clone();
            change(&mut other);
            let error = check_fit(text, &other).unwrap_err().to_string();
            assert!(error.contains(&format!("mismatch: {field}:")), "{field}: {error}");
        }
        Ok(())
    }

    #[test]
    fn the_package_s_small_tensors_tell_whether_it_was_made_with_this_drafter() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let (package, official) = (tempfile::tempdir()?, tempfile::tempdir()?);
        write_v41_snapshot(package.path());
        write_v41_snapshot(official.path());
        let target = read_official_v41_catalog(package.path())?.with_test_fitq2();
        let drafter = open(official.path())?;
        assert_eq!(first_difference(&target, &drafter)?, None);
        let changed = "mtp.1.attn_norm.weight";
        let tensor = target.tensor(changed)?;
        let shard = package.path().join(&tensor.shard);
        // A fixture may be hard-linked from a template: write to a copy.
        let copy = package.path().join("copy");
        std::fs::copy(&shard, &copy)?;
        std::fs::rename(&copy, &shard)?;
        std::fs::OpenOptions::new().write(true).open(&shard)?.write_all_at(&[1], tensor.metadata.byte_offset + 7)?;
        assert_eq!(first_difference(&target, &drafter)?.as_deref(), Some(changed));
        Ok(())
    }
}
