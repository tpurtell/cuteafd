//! One immutable dense-core view, selected before inventory or payload reads.
use super::{mc::{EngramFp8, Exl3CodebookDeclaration, Manifest, ReplyRef, MC_MANIFEST}, CoreView};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use cuteafd_loader_io::formats::fitq2;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Read, path::{Path, PathBuf}, sync::Arc};

/// Changing the converter or target/MTP selection invalidates only derived FP8 identities.
pub const FP8_RECIPE: &str = "row-major-e4m3-f32-block128-rne-amax448-qualified-mtp-v3";

#[cfg(any(test, feature = "test-support"))]
thread_local! { static OPENED: std::cell::RefCell<BTreeMap<PathBuf, usize>> = const { std::cell::RefCell::new(BTreeMap::new()) }; }

/// How often this thread has opened `snapshot`. A big package takes half a second and more each time.
#[cfg(any(test, feature = "test-support"))]
pub fn times_opened(snapshot: &Path) -> usize { OPENED.with_borrow(|opened| opened.get(snapshot).copied().unwrap_or(0)) }

#[derive(Debug, Clone)]
pub struct CheckpointView {
    snapshot: PathBuf,
    fitq2: Option<Arc<fitq2::Manifest>>,
    mode: CoreView,
    native_non128: bool,
    original_core_dtype: Option<String>,
    config_name: String,
    index_name: String,
    quant_names: Vec<String>,
    metadata_files: Vec<String>,
    fingerprint: String,
    metadata_digests: BTreeMap<String, [u8; 32]>,
    config: Arc<Value>,
    quantize_config: Option<Arc<Value>>,
    weight_map: Option<Arc<BTreeMap<String, String>>>,
    fp8_tensors: Arc<Vec<String>>,
    engram_fp8: Option<Arc<EngramFp8>>,
    exl3_codebook: Option<Exl3CodebookDeclaration>,
    reply_ref: Option<Arc<ReplyRef>>,
    companion: Option<Arc<super::Companion>>,
    /// This checkpoint's own tensors a companion's stand in for, with their shards.
    replaced: Arc<BTreeMap<String, String>>,
    /// Per-open failures. Absent files have no entry.
    pub(super) shard_errors: BTreeMap<String, String>,
    pub(super) classification_headers: Arc<Vec<super::CheckpointTensor>>,
}

pub(super) fn metadata_bytes(path: &Path) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    ensure!(file.metadata()?.len() <= super::MAX_JSON_BYTES, "{} exceeds metadata size limit", path.display());
    let mut bytes = Vec::new();
    file.take(super::MAX_JSON_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= super::MAX_JSON_BYTES, "{} exceeds metadata size limit", path.display());
    Ok(bytes)
}

fn discover_qscale_fp8_weights<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Vec<String>> {
    let all: std::collections::BTreeSet<&'a str> = names.into_iter().collect();
    let mut weights = Vec::new();
    for name in &all {
        if let Some(stem) = name.strip_suffix(".qscale_weight") {
            let weight = format!("{stem}.weight");
            ensure!(
                all.contains(weight.as_str()),
                "CORE_VIEW=fp8-compact: {name} lacks companion weight {weight}"
            );
            weights.push(weight);
        }
    }
    ensure!(
        !weights.is_empty(),
        "CORE_VIEW=fp8-compact requires qscale_weight tensors in the checkpoint; \
         none found (use CORE_VIEW=original)"
    );
    weights.sort();
    weights.dedup();
    Ok(weights)
}

fn check_references(value: &Value, quant_names: &[String], index: &str) -> Result<()> {
    match value {
        Value::Object(object) => for (key, value) in object {
            if key == "per_module_metadata" {
                let reference = value.as_str().context("per_module_metadata must name a metadata file")?;
                let (file, field) = reference.split_once(':').context("per_module_metadata must name file:field")?;
                ensure!(quant_names.iter().any(|name| name == file) && field == "tensor_storage",
                    "core view references unselected quantization metadata {reference}");
            }
            if key == "transformers_weights" && !value.is_null() {
                ensure!(value.as_str() == Some(index), "core view references unselected index {value}");
            }
            check_references(value, quant_names, index)?;
        },
        Value::Array(values) => for value in values { check_references(value, quant_names, index)?; },
        _ => (),
    }
    Ok(())
}

/// `manifest` without the records `replaced` names and those nothing reads (the input signs of encoded matrices
/// that leave), and the stored parts of both: name -> shard.
fn without_records(manifest: &fitq2::Manifest, replaced: impl Fn(&str) -> bool) -> (fitq2::Manifest, BTreeMap<String, String>) {
    fn sign_of(kind: &fitq2::Kind) -> Option<&str> {
        match kind {
            fitq2::Kind::Linear { sign_in, .. }
            | fitq2::Kind::InputRotated { sign_in, .. }
            | fitq2::Kind::Decoded { sign_in, .. }
            | fitq2::Kind::NativeVisionFq6 { sign_in, .. }
            | fitq2::Kind::Fq6Rot64 { sign_in }
            | fitq2::Kind::Plain8Rot64 { sign_in }
                if !sign_in.is_empty() =>
            {
                Some(sign_in.as_str())
            }
            _ => None,
        }
    }
    let mut dropped_signs = std::collections::BTreeSet::new();
    let mut kept_signs = std::collections::BTreeSet::new();
    for (name, record) in &manifest.records {
        if let Some(sign) = sign_of(&record.kind) {
            if replaced(name) || record.kind == fitq2::Kind::Unused {
                dropped_signs.insert(sign);
            } else {
                kept_signs.insert(sign);
            }
        }
    }
    dropped_signs.retain(|sign| !kept_signs.contains(sign));
    let (mut records, mut parts) = (BTreeMap::new(), BTreeMap::new());
    for (name, record) in &manifest.records {
        // Never strip a `Kind::Signs` record still referenced by any retained matrix,
        // even if `replaced(name)` matches its name (e.g. a `vit.*`-named shared sign record).
        let drop_record = match &record.kind {
            fitq2::Kind::Unused => true,
            fitq2::Kind::Signs => {
                !kept_signs.contains(name.as_str())
                    && (replaced(name) || dropped_signs.contains(name.as_str()))
            }
            _ => replaced(name),
        };
        if drop_record {
            parts.extend(record.parts.values().map(|part| (part.name.clone(), record.shard.clone())));
        } else {
            records.insert(name.clone(), fitq2::Record { kind: record.kind.clone(), shape: record.shape.clone(),
                layer: record.layer, role: record.role.clone(), shard: record.shard.clone(), parts: record.parts.clone() });
        }
    }
    (fitq2::Manifest {
        records,
        shards: manifest.shards.clone(),
        a8: manifest.a8,
        weights_sha256: manifest.weights_sha256.clone(),
        addendum: manifest.addendum.clone(),
        names_layers: manifest.names_layers.clone(),
        names_experts: manifest.names_experts.clone(),
        ragged: manifest.ragged.clone(),
    }, parts)
}

fn check_exl3_quantization(name: &str, quant: &Value) -> Result<()> {
    ensure!(quant["codebook"] != "fitq" && quant.get("fitq_format").is_none(),
        "{name}: EXL3 FITQ is unsupported; use a standalone FITQ 2.0 checkpoint");
    Ok(())
}

struct SelectedConfig {
    mc: Option<(Manifest, Vec<u8>)>,
    config_name: String,
    config_bytes: Vec<u8>,
    companion_params: Option<(String, Vec<u8>)>,
    config: Value,
}

fn read_selected_config(snapshot: &Path, mode: CoreView) -> Result<SelectedConfig> {
    ensure!(snapshot.extension().is_none_or(|ext| ext != "fitq") || !snapshot.is_file(),
        "FITQ 1.0 containers are not read");
    let mc = Manifest::read(snapshot)?;
    let variant = mc.as_ref().map(|(manifest, _)| manifest.select(mode)).transpose()?;
    let config_name = variant
        .map_or_else(|| super::plain_config_name(snapshot), |v| v.config.as_str())
        .to_owned();
    let config_bytes = metadata_bytes(&snapshot.join(&config_name))
        .with_context(|| format!("selecting CORE_VIEW={mode}: {config_name}"))?;
    if let Some(variant) = variant {
        variant.check_metadata(&config_name, &config_bytes)?;
    }
    let raw_config: Value = serde_json::from_slice(&config_bytes)
        .with_context(|| format!("parsing selected CORE_VIEW={mode} config {config_name}"))?;
    let (config, companion_params) = if variant.is_none() {
        super::resolve_companion_params(snapshot, &config_name, raw_config)?
    } else {
        (raw_config, None)
    };
    if fitq2::detected(&config) {
        ensure!(mode == CoreView::Original, "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW is not accepted");
        ensure!(mc.is_none() && config_name == "config.json", "FITQ 2.0 requires a standalone config.json");
        fitq2::unique_json(&config_bytes)?;
        fitq2::check_config(&config)?;
    } else {
        for quant in [&config["quantization_config"], &config["text_config"]["quantization_config"]] {
            check_exl3_quantization(&config_name, quant)?;
        }
    }
    if variant.is_none() && mode != CoreView::Original && mode != CoreView::Fp8Compact {
        anyhow::bail!(
            "CORE_VIEW={mode} requires {MC_MANIFEST}; no compact view exists in a plain checkpoint"
        );
    }
    if variant.is_none() && mode == CoreView::Fp8Compact {
        if super::header_policy::is_nemochonk_config(&config) {
            ensure!(
                super::header_policy::is_nemochonk_mxfp8_core_config(&config),
                "CORE_VIEW=fp8-compact requires OCP MXFP8 core quantization metadata (qscale_weight) \
                 in params.json, which this NemoChonk checkpoint does not declare; use CORE_VIEW=original"
            );
        } else {
            anyhow::bail!(
                "CORE_VIEW={mode} requires {MC_MANIFEST}; no compact view exists in a plain checkpoint"
            );
        }
    }
    Ok(SelectedConfig {
        mc,
        config_name,
        config_bytes,
        companion_params,
        config,
    })
}

impl CheckpointView {
    pub fn select(snapshot: &Path, mode: CoreView) -> Result<Self> {
        Self::select_with_native_non128(snapshot, mode, false)
    }

    /// Select `snapshot` with opt-in `#1405` native packed `plain8` (`rot_out=64`) and `fq6`
    /// vision (`rot_in in {16, 128}, rot_out=1`) forms for Ling-3.3 and GLM-5.4.
    pub fn select_with_native_non128(snapshot: &Path, mode: CoreView, native_non128: bool) -> Result<Self> {
        Self::select_recipe(snapshot, mode, FP8_RECIPE, native_non128, |config| {
            super::header_policy::fitq2_forms_with_native_non128(config, native_non128)
        }, None)
    }

    /// Keep the coordinator's metadata fingerprint, but verify and expose
    /// only the selected FITQ records and the signs they reference.
    pub fn select_fitq2_role(snapshot: &Path, needed: impl Fn(&str) -> bool) -> Result<Self> {
        Self::select_recipe(snapshot, CoreView::Original, FP8_RECIPE, false, super::header_policy::fitq2_forms, Some(&needed))
    }

    /// The view of an engine that takes `forms`, for tests of what no family has yet.
    #[cfg(any(test, feature = "test-support"))]
    pub fn select_with_forms(snapshot: &Path, forms: fitq2::Forms) -> Result<Self> {
        let native_non128 = forms.native_plain8_rot64 || forms.native_fq6_vision;
        Self::select_recipe(snapshot, CoreView::Original, FP8_RECIPE, native_non128, |_| forms, None)
    }

    /// Read only the selected view's config metadata (`cuteafd-mc.json` when present, plus the
    /// selected variant's config JSON with its declared metadata digest check), without opening
    /// weight indices, quantize configs, or tensor shards.
    pub fn select_config(snapshot: &Path, mode: CoreView) -> Result<Value> {
        Ok(read_selected_config(snapshot, mode)?.config)
    }

    fn select_recipe(snapshot: &Path, mode: CoreView, recipe: &str, native_non128: bool,
        forms: impl Fn(&Value) -> fitq2::Forms, role: Option<&dyn Fn(&str) -> bool>) -> Result<Self> {
        #[cfg(any(test, feature = "test-support"))]
        OPENED.with_borrow_mut(|opened| *opened.entry(snapshot.to_owned()).or_default() += 1);
        let SelectedConfig {
            mc,
            config_name,
            config_bytes,
            companion_params,
            config,
        } = read_selected_config(snapshot, mode)?;
        let variant = mc.as_ref().map(|(manifest, _)| manifest.select(mode)).transpose()?;
        let index_name = variant.map(|v| Ok(v.index.clone()))
            .unwrap_or_else(|| super::index_name_for_config(snapshot, &config_name, &config))?;
        let native_fitq = fitq2::detected(&config);
        ensure!(role.is_none() || native_fitq, "a FITQ role requires a standalone FITQ checkpoint");
        if native_fitq {
            ensure!(index_name == fitq2::INDEX, "FITQ 2.0 requires its standard safetensors index");
        }
        let quant_names: Vec<String> = if native_fitq { Vec::new() } else if let Some(variant) = variant { vec![variant.quantize.clone()] }
            else { ["quantize_config.json", "quantization_config.json", "hf_quant_config.json"].into_iter()
                .filter(|name| snapshot.join(name).is_file()).map(str::to_owned).collect() };
        let allowed_quant = if variant.is_some() { quant_names.clone() } else {
            ["quantize_config.json", "quantization_config.json", "hf_quant_config.json"].map(str::to_owned).to_vec()
        };
        let mut fp8_tensors = if mode == CoreView::Fp8Compact {
            if let Some(variant) = variant {
                variant.core_tensors.iter()
                    .filter(|name| !super::header_policy::fp8_native_tensor(&config, name))
                    .cloned().collect()
            } else {
                // Ask #301: plain NemoChonk checkpoints with declared MXFP8 core metadata
                // populate fp8_tensors from the indexed `*.qscale_weight` pairs below.
                Vec::new()
            }
        } else { Vec::new() };
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-core-view-v1\0");
        hash.update(mode.name());
        if mode == CoreView::Fp8Compact { hash.update(recipe.as_bytes()); }
        if native_fitq && native_non128 { hash.update(b"fitq2-native-non128\0"); }
        let mut metadata_digests = BTreeMap::new();
        let mut metadata_files = Vec::new();
        let mut bind = |name: &str, bytes: &[u8]| {
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name);
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
            metadata_digests.insert(name.to_owned(), Sha256::digest(bytes).into());
        };
        if let Some((_, bytes)) = &mc {
            bind(MC_MANIFEST, bytes);
            metadata_files.push(MC_MANIFEST.to_owned());
        }
        if let Some((params_name, params_bytes)) = &companion_params {
            bind(params_name, params_bytes);
            metadata_files.push(params_name.clone());
        }
        let mut quantize_config = None;
        for name in std::iter::once(config_name.as_str()).chain(quant_names.iter().map(String::as_str)) {
            let path = snapshot.join(name);
            let bytes = if name == config_name { config_bytes.clone() } else { metadata_bytes(&path)? };
            if let Some(variant) = variant { variant.check_metadata(name, &bytes)?; }
            let value = if name == config_name { config.clone() } else {
                cuteafd_loader_io::formats::exl3_storage::parse_storage_metadata(&path, &bytes, None)?
            };
            if name != config_name {
                check_exl3_quantization(name, &value)?;
            }
            check_references(&value, &allowed_quant, &index_name)?;
            bind(name, &bytes);
            metadata_files.push(name.to_owned());
            if name != config_name && quantize_config.is_none() { quantize_config = Some(Arc::new(value)); }
        }
        let mut fitq2 = None;
        let mut full_index = None;
        let weight_map = if native_fitq {
            let manifest = metadata_bytes(&snapshot.join(fitq2::MANIFEST))?;
            let index = metadata_bytes(&snapshot.join(fitq2::INDEX))?;
            bind(fitq2::MANIFEST, &manifest);
            bind(fitq2::INDEX, &index);
            metadata_files.push(fitq2::MANIFEST.to_owned());
            metadata_files.push(fitq2::INDEX.to_owned());
            let path = snapshot.join(fitq2::ADDENDUM);
            let extra = path.try_exists()?.then(|| metadata_bytes(&path)).transpose()?;
            if let Some(bytes) = &extra {
                bind(fitq2::ADDENDUM, bytes);
                metadata_files.push(fitq2::ADDENDUM.to_owned());
            }
            let parsed = if let Some(needed) = role {
                let mut parsed = fitq2::Manifest::read_role(snapshot, forms(&config), &manifest, &index, extra.as_deref(), needed)?;
                let opened = parsed.records.values().map(|r| r.shard.as_str()).collect::<std::collections::BTreeSet<_>>();
                parsed.shards.retain(|file| opened.contains(file.as_str()));
                // Addenda must still be checked against every indexed name.
                if extra.is_some() {
                    full_index = Some(serde_json::from_value(fitq2::unique_json(&index)?["weight_map"].clone())?);
                }
                parsed
            } else {
                fitq2::Manifest::read(snapshot, forms(&config), &manifest, &index, extra.as_deref())?
            };
            let weights = parsed.records.values().flat_map(|r| r.parts.values()
                .map(|part| (part.name.clone(), r.shard.clone()))).collect();
            fitq2 = Some(Arc::new(parsed));
            Some(Arc::new(weights))
        } else if snapshot.join(&index_name).is_file() {
            #[derive(Deserialize)]
            struct Index { #[serde(deserialize_with = "super::unique_map")] weight_map: BTreeMap<String, String> }
            let bytes = metadata_bytes(&snapshot.join(&index_name))?;
            let index: Index = serde_json::from_slice(&bytes).context("decoding selected weight_map")?;
            ensure!(!index.weight_map.keys().any(|key| key.ends_with(".fitq") || key.ends_with(".fitq_srow")),
                "EXL3 FITQ tensors are unsupported; use a standalone FITQ 2.0 checkpoint");
            if let Some((manifest, _)) = &mc {
                let variant = manifest.select(mode)?;
                variant.check_metadata(&index_name, &bytes)?;
                manifest.check_index(variant, &index.weight_map)?;
            }
            bind(&index_name, &bytes);
            metadata_files.push(index_name.clone());
            Some(Arc::new(index.weight_map))
        } else {
            ensure!(mc.is_none(), "MC view requires selected index {index_name}");
            None
        };
        if mode == CoreView::Fp8Compact && variant.is_none() {
            fp8_tensors = if let Some(map) = &weight_map {
                discover_qscale_fp8_weights(map.keys().map(String::as_str))?
            } else {
                let single = ["model.safetensors", "consolidated.safetensors"]
                    .into_iter()
                    .map(|name| (name, snapshot.join(name)))
                    .find(|(_, path)| path.is_file());
                let (single_name, single_path) = single.with_context(|| {
                    format!(
                        "CORE_VIEW=fp8-compact requires {index_name}, model.safetensors, or \
                         consolidated.safetensors to discover qscale_weight tensors (use CORE_VIEW=original)"
                    )
                })?;
                let headers = cuteafd_loader_io::read_safetensors_metadata(&single_path)
                    .with_context(|| format!("reading {single_name} headers for CORE_VIEW=fp8-compact"))?;
                let discovered = discover_qscale_fp8_weights(headers.iter().map(|m| m.name.as_str()))?;
                bind(single_name, discovered.join("\n").as_bytes());
                metadata_files.push(single_name.to_owned());
                discovered
            };
            bind("nemochonk-mxfp8-core", b"e4m3-ue8m0-block1x32");
        }
        metadata_files.sort();
        metadata_files.dedup();
        let addendum_index = full_index.as_ref().or(weight_map.as_deref());
        let engram_fp8 = if let Some(extra) = fitq2.as_ref().and_then(|f| f.addendum.as_ref()) {
            super::mc::EngramFp8::from_fitq(extra, addendum_index.context("missing FITQ index")?)?
        } else { mc.as_ref().and_then(|(m, _)| m.engram_fp8.clone()) }.map(Arc::new);
        let exl3_codebook = mc.as_ref().and_then(|(m, _)| m.exl3_codebook.clone());
        let reply_ref = if let Some(extra) = fitq2.as_ref().and_then(|f| f.addendum.as_ref()) {
            ReplyRef::from_fitq(extra, addendum_index.context("missing FITQ index")?)?.map(Arc::new)
        } else { mc.as_ref().and_then(|(m, _)| m.reply_ref.clone()).map(Arc::new) };
        Ok(Self { snapshot: snapshot.into(), fitq2, mode, native_non128, original_core_dtype: mc.as_ref().map(|(m, _)| m.original_core_dtype.clone()), config_name, index_name,
            quant_names, metadata_files, fingerprint: format!("{:x}", hash.finalize()), config: Arc::new(config),
            quantize_config, weight_map, fp8_tensors: Arc::new(fp8_tensors), engram_fp8, exl3_codebook,
            reply_ref, metadata_digests, companion: None, replaced: Arc::default(),
            shard_errors: BTreeMap::new(), classification_headers: Arc::default() })
    }

    /// This checkpoint without its own `replaced` tensors: nothing opens or charges them.
    pub fn without(mut self, replaced: impl Fn(&str) -> bool) -> Result<Self> {
        let mut weights = self.weight_map.as_deref().context("the checkpoint has no index")?.clone();
        let taken: BTreeMap<String, String> = if let Some(manifest) = &self.fitq2 {
            // `replaced` names FITQ 2.0 records; the index lists their parts.
            let (kept, parts) = without_records(manifest, replaced);
            self.fitq2 = Some(Arc::new(kept));
            parts
        } else {
            weights.iter().filter(|(name, _)| replaced(name)).map(|(name, shard)| (name.clone(), shard.clone())).collect()
        };
        weights.retain(|name, _| !taken.contains_key(name));
        self.weight_map = Some(Arc::new(weights));
        self.replaced = Arc::new(taken);
        Ok(self)
    }

    /// Take `companion`'s tensors into the inventory in place of this checkpoint's own `replaced`
    /// ones, which leave it: nothing opens or charges them. The fingerprint then names both sources.
    pub fn with_companion(mut self, companion: super::Companion, replaced: impl Fn(&str) -> bool) -> Result<Self> {
        ensure!(self.companion.is_none(), "a checkpoint view takes one companion");
        self = self.without(replaced)?;
        let mut weights = self.weight_map.as_deref().context("a companion needs an indexed checkpoint")?.clone();
        if let Some(engram) = companion.engram_fp8() {
            ensure!(self.engram_fp8.is_none(), "{} has its own FP8 Engram tables", self.snapshot.display());
            self.engram_fp8 = Some(engram.clone());
        }
        for (name, shard) in companion.tensors() {
            ensure!(weights.insert(name.clone(), shard.clone()).is_none(),
                "{name} is in both the checkpoint and its companion {}", companion.label());
        }
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-core-view-companion-v1\0");
        hash.update(&self.fingerprint);
        hash.update(companion.digest());
        self.fingerprint = format!("{:x}", hash.finalize());
        self.weight_map = Some(Arc::new(weights));
        self.companion = Some(Arc::new(companion));
        Ok(self)
    }

    /// The second checkpoint this view's inventory also draws on.
    pub fn companion(&self) -> Option<&super::Companion> { self.companion.as_deref() }

    /// This checkpoint's own tensors that left the inventory: name -> shard.
    pub fn replaced(&self) -> &BTreeMap<String, String> { &self.replaced }

    pub fn fitq2(&self) -> Option<&fitq2::Manifest> { self.fitq2.as_deref() }

    pub fn engram_fp8(&self) -> Option<&EngramFp8> { self.engram_fp8.as_deref() }
    /// The snapshot that holds the shards [`Self::engram_fp8`] declares.
    pub fn engram_fp8_snapshot(&self) -> &Path {
        self.companion().filter(|companion| companion.engram_fp8().is_some()).map_or(&self.snapshot, super::Companion::snapshot)
    }
    pub fn exl3_codebook(&self) -> Option<&Exl3CodebookDeclaration> { self.exl3_codebook.as_ref() }
    /// The optional reply-reference sidecar entry (#573), validated and bound to the source.
    pub fn reply_ref(&self) -> Option<&ReplyRef> { self.reply_ref.as_deref() }

    /// Original core IDs, excluding only family-declared unqualified native MTP.
    pub fn fp8_tensors(&self) -> &[String] { &self.fp8_tensors }
    pub fn converts_to_fp8(&self, name: &str) -> bool {
        self.fp8_tensors.binary_search_by(|tensor| tensor.as_str().cmp(name)).is_ok()
    }

    pub fn snapshot(&self) -> &Path { &self.snapshot }
    pub fn mode(&self) -> CoreView { self.mode }
    pub fn native_non128(&self) -> bool { self.native_non128 }
    pub fn original_core_dtype(&self) -> Option<&str> { self.original_core_dtype.as_deref() }
    pub fn is_mc(&self) -> bool { self.metadata_digests.contains_key(MC_MANIFEST) }
    /// The core view this checkpoint serves, when it declares views at all (an MC checkpoint
    /// with `cuteafd-mc.json`). A plain checkpoint has only its own core: `None`, not
    /// `original`, so nothing downstream labels it with a view it cannot switch.
    pub fn declared_view(&self) -> Option<CoreView> { self.is_mc().then_some(self.mode) }
    /// The FP8 conversion recipe of a load-time `fp8-compact` view, else `None`.
    pub fn fp8_recipe(&self) -> Option<&'static str> { (self.mode == CoreView::Fp8Compact).then_some(FP8_RECIPE) }
    pub fn config_name(&self) -> &str { &self.config_name }
    pub fn index_name(&self) -> &str { &self.index_name }
    pub fn quant_names(&self) -> &[String] { &self.quant_names }
    /// Every snapshot-relative metadata file opened and bound during view selection
    /// (e.g. `cuteafd-mc.json`, `fitq_manifest.json`, `cuteafd.json`, selected config/index/quantize
    /// files).
    pub fn metadata_files(&self) -> &[String] { &self.metadata_files }
    /// Every snapshot-relative file unconditionally opened by [`CheckpointView::select`]
    /// and [`super::identity::CheckpointIdentity::from_view`] for any role on this view.
    pub fn open_required_files(&self) -> Vec<String> {
        let mut files = self.metadata_files.clone();
        if let Some(fitq2) = &self.fitq2 {
            // A role view retains only the shards whose headers it verified.
            files.extend(fitq2.shards.iter().cloned());
        }
        files.sort();
        files.dedup();
        files
    }
    /// Snapshot-relative FP8 Engram part shards (`engram-fp8-layer-*-part-*.safetensors`)
    /// owned directly by this snapshot (not supplied by a companion checkpoint).
    pub fn primary_engram_fp8_files(&self) -> Vec<String> {
        if self.engram_fp8_snapshot() != self.snapshot {
            return Vec::new();
        }
        let mut files: Vec<String> = self.engram_fp8.iter()
            .flat_map(|engram| &engram.layers)
            .flat_map(|layer| &layer.parts)
            .map(|part| part.file.clone())
            .collect();
        files.sort();
        files.dedup();
        files
    }
    /// Optional `reply_ref` sidecar filename declared on this view (`reply-ref-00001-of-00001.safetensors`).
    pub fn reply_ref_file(&self) -> Option<&str> {
        self.reply_ref.as_deref().map(|rr| rr.file.as_str())
    }
    pub fn fingerprint(&self) -> &str { &self.fingerprint }
    pub fn metadata_sha256(&self, name: &str) -> Result<String> {
        let digest = self.metadata_digests.get(name).context("metadata was not selected")?;
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }
    pub fn config(&self) -> Result<Value> { Ok(self.config.as_ref().clone()) }
    pub(super) fn quantize_config(&self) -> Option<Value> { self.quantize_config.as_deref().cloned() }
    pub fn weight_map(&self) -> Option<&BTreeMap<String, String>> { self.weight_map.as_deref() }
    pub(super) fn native_core_names(&self) -> impl Iterator<Item = &str> {
        let config = self.config.as_ref();
        let eager_core = super::header_policy::eager_native_core_headers(config);
        // fp8-compact validates every selected conversion's BF16 header (`validate_fp8_roles`),
        // so the conversion inventory itself selects those classification headers.
        self.weight_map.iter().flat_map(|weights| weights.keys()).map(String::as_str)
            .filter(move |name| super::header_policy::eager_expert_header(config, name)
                || eager_core && self.converts_to_fp8(name)
                || eager_core && !name.contains(".experts.") && !name.contains(".mtp.")
                && (name.ends_with(".weight") || name.ends_with(".weight_scale_inv") || name.ends_with(".qscale_weight")
                    || name.ends_with(".weight_scale") || name.ends_with(".input_scale")
                    || name.ends_with(".shared_up_proj") || name.ends_with(".shared_down_proj"))
                && (name.contains(".self_attn.") || name.contains(".attention.") || name.contains(".mlp.") || name.starts_with("lm_head.")
                    || name.starts_with("language_model.lm_head.") || name.starts_with("output.")
                    || name.contains(".shared_experts.") || name.contains(".feed_forward.")
                    || name.contains(".block_sparse_moe.routed_expert_")))
    }
    pub fn check_metadata_bytes(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let expected = self.metadata_digests.get(name).context("metadata was not selected")?;
        let actual: [u8; 32] = Sha256::digest(bytes).into();
        ensure!(*expected == actual, "selected metadata {name} changed after core view selection");
        Ok(())
    }
    pub fn index_path(&self) -> PathBuf { self.snapshot.join(&self.index_name) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitq2_role_view_keeps_identity_and_opens_only_required_shards() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_io::formats::fitq2::fixture::generate(dir.path(), true);
        let full = CheckpointView::select(dir.path(), CoreView::Original)?;
        let selected = "model.layers.0.q_proj.weight";
        let absent = "model-00002-of-00002.safetensors";
        std::fs::remove_file(dir.path().join(absent))?;
        let role = CheckpointView::select_fitq2_role(dir.path(), |name| name == selected)?;
        assert_eq!(role.fingerprint(), full.fingerprint());
        assert_eq!(role.metadata_files(), full.metadata_files());
        assert!(!role.open_required_files().iter().any(|name| name == absent));
        let records = &role.fitq2().unwrap().records;
        assert_eq!(records.len(), 2);
        assert!(records.contains_key(selected) && records.contains_key("input"));
        assert!(CheckpointView::select_fitq2_role(dir.path(), |name| name == "model.norm.weight").is_err());
        Ok(())
    }

    #[test]
    fn legacy_fitq_is_refused_in_top_and_nested_configs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = crate::plan::testing::kimi_k3_config();
        for (top, nested) in [(true, false), (false, true), (true, true)] {
            for format in [2, 3] {
                let q = serde_json::json!({"quant_method":"exl3", "bits":4, "codebook":"fitq", "fitq_format":format});
                cfg["quantization_config"] = top.then_some(q.clone()).into();
                cfg["text_config"]["quantization_config"] = nested.then_some(q).into();
                std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg)?)?;
                let error = read_selected_config(dir.path(), CoreView::Original).err().unwrap();
                assert!(error.to_string().contains("standalone FITQ 2.0"), "{error:#}");
            }
        }
        Ok(())
    }

    #[test]
    fn plain_nemochonk_single_file_consolidated_discovers_qscale_and_fails_closed() -> Result<()> {
        use crate::plan::testing::{t, write_safetensors};
        let params = serde_json::json!({
            "dim": 512,
            "n_layers": 2,
            "hybrid_layer_pattern": "M*",
            "gdp": { "n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3 },
            "residual": { "wide_residual": { "num_residuals": 3 } },
            "moe": { "expert_latent_dim": 256 },
            "quantization": {
                "qformat_weight": "fp8_e4m3",
                "qscheme_weight": "BLOCK",
                "block_size_out": 1,
                "block_size_in": 32,
                "use_ue8m0_for_qscales": true
            }
        });

        // 1. Single-file `consolidated.safetensors` WITH qscale_weight pairs succeeds and populates sorted fp8_tensors.
        let with_pairs = tempfile::tempdir()?;
        std::fs::write(with_pairs.path().join("params.json"), serde_json::to_vec(&params)?)?;
        write_safetensors(
            &with_pairs.path().join("consolidated.safetensors"),
            &[
                t("layers.1.attention.wq.weight", "BF16", &[256, 512]),
                t("layers.1.attention.wq.qscale_weight", "F32", &[256, 16]),
                t("layers.1.attention.wq.t.weight", "BF16", &[256, 512]),
                t("layers.1.attention.wq.t.qscale_weight", "F32", &[256, 16]),
                t("norm.weight", "BF16", &[512]),
            ],
        );
        let orig = CheckpointView::select(with_pairs.path(), CoreView::Original)?;
        let fp8 = CheckpointView::select(with_pairs.path(), CoreView::Fp8Compact)?;
        assert_ne!(orig.fingerprint(), fp8.fingerprint());
        assert_eq!(
            fp8.fp8_tensors(),
            &[
                "layers.1.attention.wq.t.weight".to_owned(),
                "layers.1.attention.wq.weight".to_owned(),
            ]
        );
        assert!(fp8.converts_to_fp8("layers.1.attention.wq.weight"));
        assert!(fp8.converts_to_fp8("layers.1.attention.wq.t.weight"));
        assert!(!fp8.converts_to_fp8("norm.weight"));
        let opened = super::super::Checkpoint::open_view(&fp8)?;
        assert_eq!(opened.tensors.len(), 5);

        // 2. Single-file `consolidated.safetensors` WITHOUT qscale_weight pairs fails closed under fp8-compact.
        let without_pairs = tempfile::tempdir()?;
        std::fs::write(without_pairs.path().join("params.json"), serde_json::to_vec(&params)?)?;
        write_safetensors(
            &without_pairs.path().join("consolidated.safetensors"),
            &[
                t("layers.1.attention.wq.weight", "BF16", &[256, 512]),
                t("norm.weight", "BF16", &[512]),
            ],
        );
        assert!(CheckpointView::select(without_pairs.path(), CoreView::Original).is_ok());
        let err = CheckpointView::select(without_pairs.path(), CoreView::Fp8Compact).unwrap_err();
        assert!(
            err.to_string().contains("qscale_weight") && err.to_string().contains("none found"),
            "unexpected error for single-file without qscale_weight: {err:#}"
        );

        // 3. Orphan `qscale_weight` without companion `.weight` fails closed.
        let orphan = tempfile::tempdir()?;
        std::fs::write(orphan.path().join("params.json"), serde_json::to_vec(&params)?)?;
        write_safetensors(
            &orphan.path().join("consolidated.safetensors"),
            &[t("layers.1.attention.wq.qscale_weight", "F32", &[256, 16])],
        );
        let err = CheckpointView::select(orphan.path(), CoreView::Fp8Compact).unwrap_err();
        assert!(
            err.to_string().contains("lacks companion weight"),
            "unexpected error for orphan qscale_weight: {err:#}"
        );

        // 4. Config-only directory with no index and no single safetensors file fails closed under fp8-compact.
        let config_only = tempfile::tempdir()?;
        std::fs::write(config_only.path().join("params.json"), serde_json::to_vec(&params)?)?;
        assert!(CheckpointView::select(config_only.path(), CoreView::Original).is_ok());
        let err = CheckpointView::select(config_only.path(), CoreView::Fp8Compact).unwrap_err();
        assert!(
            err.to_string().contains("consolidated.safetensors"),
            "unexpected error for config-only fp8-compact: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn without_records_preserves_retained_vit_named_signs_and_strips_unreferenced_ones() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        let (s_shared, p_shared) = signs_record(256, 128, 1);
        let (s_vit_only, p_vit_only) = signs_record(256, 128, 2);
        let (s_vision_only, p_vision_only) = signs_record(256, 128, 3);
        let (text_w, p_text) = linear_record("fq6", [128, 256], [128, 128], "vit.shared_signs", 4);
        let (mut vit_q, p_vit_q) = linear_record("fq6", [128, 256], [128, 1], "vit.shared_signs", 5);
        vit_q["role"] = json!("vision");
        let (mut vit_k, p_vit_k) = linear_record("fq6", [128, 256], [128, 1], "vit.only_signs", 6);
        vit_k["role"] = json!("vision");
        let (mut vit_v, p_vit_v) = linear_record("fq6", [128, 256], [128, 1], "VISION.only_signs", 7);
        vit_v["role"] = json!("vision");

        write_package(
            dir.path(),
            json!({"model_type": "hy_v4_flash"}),
            vec![
                ("vit.shared_signs", -1, (s_shared, p_shared)),
                ("vit.only_signs", -1, (s_vit_only, p_vit_only)),
                ("VISION.only_signs", -1, (s_vision_only, p_vision_only)),
                ("model.layers.0.mlp.down_proj.weight", 0, (text_w, p_text)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (vit_q, p_vit_q)),
                ("vit.layers.0.self_attn.k_proj.weight", -1, (vit_k, p_vit_k)),
                ("vit.layers.0.self_attn.v_proj.weight", -1, (vit_v, p_vit_v)),
            ],
            |_| {},
        );

        let alone = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(alone.fitq2().unwrap().records["vit.shared_signs"].kind, fitq2::Kind::Signs);

        let stripped = alone.without(|name| name.starts_with("vit."))?;
        let kept_records = &stripped.fitq2().unwrap().records;
        assert_eq!(
            kept_records.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["model.layers.0.mlp.down_proj.weight", "vit.shared_signs"],
            "retained matrix's vit.*-named sign_in must never be stripped or left dangling"
        );
        assert_eq!(kept_records["vit.shared_signs"].kind, fitq2::Kind::Signs);
        let shared_part = &kept_records["vit.shared_signs"].parts["bits"].name;
        assert!(stripped.weight_map().unwrap().contains_key(shared_part));
        assert!(!stripped.replaced().contains_key(shared_part));
        // Unreferenced vit.* and VISION.* sign records leave with their replaced matrices.
        for dropped in ["vit.only_signs.signs", "VISION.only_signs.signs"] {
            assert!(!stripped.weight_map().unwrap().contains_key(dropped), "{dropped}");
            assert!(stripped.replaced().contains_key(dropped), "{dropped}");
        }
        // Retained checkpoint still opens cleanly with the shared sign part intact.
        let ckpt = super::super::Checkpoint::open_view(&stripped)?;
        assert!(ckpt.tensors.iter().any(|t| t.meta.name == *shared_part));
        Ok(())
    }

    #[test]
    fn companion_params_duplicate_keys_rejected_by_both_view_and_plain_config() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let hf_cfg = serde_json::json!({
            "model_type": "nemochonk",
            "architectures": ["NemoChonkForCausalLM"],
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "quantization_config": { "quant_method": "fitq", "format_version": 2 }
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&hf_cfg)?)?;

        // Both identical repeated keys and unicode-escaped duplicate keys in companion params.json
        // must be rejected consistently by BOTH `CheckpointView::select_config` and `read_plain_config`.
        for (label, dup_params) in [
            (
                "identical_key",
                r#"{"dim":256,"dim":256,"n_layers":2,"hybrid_layer_pattern":"M*","gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":64,"v_head_dim":64,"num_householder":3},"residual":{"wide_residual":{"num_residuals":3}},"moe":{"expert_latent_dim":128}}"#,
            ),
            (
                "unicode_alias",
                r#"{"dim":256,"\u0064im":256,"n_layers":2,"hybrid_layer_pattern":"M*","gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":64,"v_head_dim":64,"num_householder":3},"residual":{"wide_residual":{"num_residuals":3}},"moe":{"expert_latent_dim":128}}"#,
            ),
        ] {
            std::fs::write(dir.path().join("params.json"), dup_params)?;
            let view_err = format!(
                "{:#}",
                CheckpointView::select_config(dir.path(), CoreView::Original).unwrap_err()
            );
            let plain_err = format!(
                "{:#}",
                super::super::read_plain_config(dir.path()).unwrap_err()
            );
            assert!(
                view_err.contains("duplicate key"),
                "{label}: CheckpointView::select_config must reject duplicate keys in params.json, got: {view_err}"
            );
            assert!(
                plain_err.contains("duplicate key"),
                "{label}: read_plain_config must reject duplicate keys in params.json, got: {plain_err}"
            );
        }
        Ok(())
    }
}
