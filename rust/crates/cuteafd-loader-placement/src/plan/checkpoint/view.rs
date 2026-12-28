//! One immutable dense-core view, selected before inventory or payload reads.
use super::{mc::{EngramFp8, Exl3CodebookDeclaration, Manifest, ReplyRef, MC_MANIFEST}, CoreView};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use cuteafd_loader_io::formats::fitq2;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, io::Read, path::{Path, PathBuf}, sync::Arc};

/// Changing the converter or target/MTP selection invalidates only derived FP8 identities.
pub const FP8_RECIPE: &str = "row-major-e4m3-f32-block128-rne-amax448-qualified-mtp-v3";

#[derive(Debug, Clone)]
pub struct CheckpointView {
    snapshot: PathBuf,
    fitq2: Option<Arc<fitq2::Manifest>>,
    /// [`Self::fitq2_routed_codes`] of that manifest.
    routed_codes: Arc<std::sync::OnceLock<BTreeSet<usize>>>,
    hybrid_codec: Option<super::Exlr8Codec>,
    exlr8_v4_manifest: Option<crate::plan::exlr8::v4::V4ManifestIdentity>,
    pmul1x: Arc<std::sync::OnceLock<crate::plan::exlr8::pmul1x::Pmul1xCatalog>>,
    dense_checksums: Arc<std::sync::RwLock<BTreeMap<String, Arc<crate::plan::exlr8::v4::DenseBlockChecksums>>>>,
    mode: CoreView,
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
    let (mut records, mut parts) = (BTreeMap::new(), BTreeMap::new());
    for (name, record) in &manifest.records {
        if replaced(name) || record.kind == fitq2::Kind::Unused {
            parts.extend(record.parts.values().map(|part| (part.name.clone(), record.shard.clone())));
        } else {
            records.insert(name.clone(), fitq2::Record { kind: record.kind.clone(), shape: record.shape.clone(),
                layer: record.layer, role: record.role.clone(), shard: record.shard.clone(), parts: record.parts.clone() });
        }
    }
    (fitq2::Manifest { records, shards: manifest.shards.clone(), a8: manifest.a8, weights_sha256: manifest.weights_sha256.clone(),
        addendum: manifest.addendum.clone() }, parts)
}

/// Validated metadata-only view selection without opening weight indices,
/// quantize configs, or tensor shards.
#[derive(Debug, Clone)]
pub struct SelectedConfig {
    pub config: Value,
    pub codec: Option<super::Exlr8Codec>,
    pub exlr8_v4_manifest: Option<crate::plan::exlr8::v4::V4ManifestIdentity>,
}

fn check_exl3_quantization(name: &str, quant: &Value) -> Result<()> {
    ensure!(quant["codebook"] != "fitq" && quant.get("fitq_format").is_none(),
        "{name}: EXL3 FITQ is unsupported; use a standalone FITQ 2.0 checkpoint");
    Ok(())
}

fn read_selected_config(
    snapshot: &Path,
    mode: CoreView,
) -> Result<(Option<(Manifest, Vec<u8>)>, String, Vec<u8>, Value)> {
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
    let config: Value = serde_json::from_slice(&config_bytes)
        .with_context(|| format!("parsing selected CORE_VIEW={mode} config {config_name}"))?;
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
    Ok((mc, config_name, config_bytes, config))
}

fn check_native_v4(snapshot: &Path, has_mc: bool) -> Result<bool> {
    let is_v4 = crate::plan::exlr8::v4::recognizes(snapshot)?;
    if has_mc {
        ensure!(
            !is_v4,
            "checkpoint cannot combine {MC_MANIFEST} with native EXLR8 v4 experts"
        );
        return Ok(false);
    }
    Ok(is_v4)
}

fn validate_native_v4(
    snapshot: &Path,
    mode: CoreView,
    config: &Value,
    exlr8_manifest: Option<&str>,
) -> Result<crate::plan::exlr8::v4::V4ManifestIdentity> {
    ensure!(
        mode == CoreView::Original,
        "CORE_VIEW={mode} is unsupported on native EXLR8 v4 checkpoints; use original"
    );
    let selected = exlr8_manifest
        .context("native EXLR8 v4 Kimi checkpoint requires --exlr8-manifest k1p5")?;
    let validated = crate::plan::exlr8::v4::validate_manifest(snapshot, selected)?;
    super::routed::require_kimi_k31_release_geometry(config, "native EXLR8 v4 Kimi requires the Kimi K3.1 architecture")?;
    Ok(validated)
}

fn select_codec_and_manifest(
    snapshot: &Path,
    mode: CoreView,
    mc: Option<&Manifest>,
    config: &Value,
    exlr8_manifest: Option<&str>,
) -> Result<(
    Option<super::Exlr8Codec>,
    Option<crate::plan::exlr8::v4::V4ManifestIdentity>,
)> {
    if check_native_v4(snapshot, mc.is_some())? {
        let validated = validate_native_v4(snapshot, mode, config, exlr8_manifest)?;
        return Ok((Some(super::Exlr8Codec::Pmul1xF16K1p5), Some(validated)));
    }
    let codec = super::routed::select(config, mode, mc)?;
    if codec == Some(super::Exlr8Codec::Pmul1xF16K1p5) {
        ensure!(
            exlr8_manifest.is_none(),
            "EXLR8-v4 routed experts cannot select a v2 manifest"
        );
    } else if exlr8_manifest.is_some()
        && (mc.is_some() || !crate::plan::exlr8::recognizes(snapshot)?)
    {
        anyhow::bail!("--exlr8-manifest requires an EXLR8 checkpoint");
    }
    Ok((codec, None))
}

impl CheckpointView {
    pub fn select(snapshot: &Path, mode: CoreView) -> Result<Self> {
        Self::select_recipe(snapshot, mode, FP8_RECIPE, None, super::header_policy::fitq2_forms)
    }

    /// The view of an engine that takes `forms`, for tests of what no family has yet.
    #[cfg(any(test, feature = "test-support"))]
    pub fn select_with_forms(snapshot: &Path, forms: fitq2::Forms) -> Result<Self> {
        Self::select_recipe(snapshot, CoreView::Original, FP8_RECIPE, None, |_| forms)
    }

    pub fn select_with_manifest(snapshot: &Path, mode: CoreView, exlr8_manifest: Option<&str>) -> Result<Self> {
        Self::select_recipe(snapshot, mode, FP8_RECIPE, exlr8_manifest, super::header_policy::fitq2_forms)
    }

    /// Read only the selected view's config metadata (`cuteafd-mc.json` when present, plus the
    /// selected variant's config JSON with its declared metadata digest check), without opening
    /// weight indices, quantize configs, or tensor shards.
    pub fn select_config(snapshot: &Path, mode: CoreView) -> Result<Value> {
        Ok(Self::select_config_with_codec(snapshot, mode)?.0)
    }

    /// Return the validated routed codec alongside the same metadata-only view.
    pub fn select_config_with_codec(snapshot: &Path, mode: CoreView) -> Result<(Value, Option<super::Exlr8Codec>)> {
        let (mc, _, _, config) = read_selected_config(snapshot, mode)?;
        if check_native_v4(snapshot, mc.is_some())? {
            ensure!(mode == CoreView::Original, "CORE_VIEW={mode} is unsupported on native EXLR8 v4 checkpoints; use original");
            return Ok((config, Some(super::Exlr8Codec::Pmul1xF16K1p5)));
        }
        let codec = super::routed::select(&config, mode, mc.as_ref().map(|(manifest, _)| manifest))?;
        Ok((config, codec))
    }

    /// Return the validated metadata-only view, routed codec, and (for native EXLR8 v4)
    /// validated manifest identity, without opening weight indices, quantize configs, or
    /// tensor shards.
    pub fn select_config_with_manifest(
        snapshot: &Path,
        mode: CoreView,
        exlr8_manifest: Option<&str>,
    ) -> Result<SelectedConfig> {
        let (mc, _, _, config) = read_selected_config(snapshot, mode)?;
        let (codec, exlr8_v4_manifest) = select_codec_and_manifest(
            snapshot,
            mode,
            mc.as_ref().map(|(manifest, _)| manifest),
            &config,
            exlr8_manifest,
        )?;
        Ok(SelectedConfig {
            config,
            codec,
            exlr8_v4_manifest,
        })
    }

    fn select_recipe(snapshot: &Path, mode: CoreView, recipe: &str, exlr8_manifest: Option<&str>,
        forms: impl Fn(&Value) -> fitq2::Forms) -> Result<Self> {
        let (mc, config_name, config_bytes, config) = read_selected_config(snapshot, mode)?;
        let variant = mc.as_ref().map(|(manifest, _)| manifest.select(mode)).transpose()?;
        let (hybrid_codec, exlr8_v4_manifest) = select_codec_and_manifest(
            snapshot,
            mode,
            mc.as_ref().map(|(manifest, _)| manifest),
            &config,
            exlr8_manifest,
        )?;
        let index_name = variant.map(|v| Ok(v.index.clone()))
            .unwrap_or_else(|| super::index_name_for_config(snapshot, &config_name, &config))?;
        let native_fitq = fitq2::detected(&config);
        if native_fitq {
            ensure!(index_name == fitq2::INDEX && hybrid_codec.is_none() && exlr8_v4_manifest.is_none(),
                "FITQ 2.0 requires its standard safetensors index");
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
        if let Some(v4) = &exlr8_v4_manifest {
            bind("exlr8-v4-manifest-name", v4.name.as_bytes());
            bind("exlr8-v4-manifest-sha256", v4.sha256.as_bytes());
            metadata_files.push(format!("manifests/exlr8-manifest-{}.json", v4.name));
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
            let parsed = fitq2::Manifest::read(snapshot, forms(&config), &manifest, &index, extra.as_deref())?;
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
            super::routed::check_index(hybrid_codec, &index.weight_map)?;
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
        let engram_fp8 = if let Some(extra) = fitq2.as_ref().and_then(|f| f.addendum.as_ref()) {
            super::mc::EngramFp8::from_fitq(extra, weight_map.as_deref().context("missing FITQ index")?)?
        } else { mc.as_ref().and_then(|(m, _)| m.engram_fp8.clone()) }.map(Arc::new);
        let exl3_codebook = mc.as_ref().and_then(|(m, _)| m.exl3_codebook.clone());
        let reply_ref = if let Some(extra) = fitq2.as_ref().and_then(|f| f.addendum.as_ref()) {
            ReplyRef::from_fitq(extra, weight_map.as_deref().context("missing FITQ index")?)?.map(Arc::new)
        } else { mc.as_ref().and_then(|(m, _)| m.reply_ref.clone()).map(Arc::new) };
        Ok(Self { snapshot: snapshot.into(), fitq2, routed_codes: Arc::default(), hybrid_codec, exlr8_v4_manifest, pmul1x: Arc::default(), dense_checksums: Arc::default(), mode, original_core_dtype: mc.as_ref().map(|(m, _)| m.original_core_dtype.clone()), config_name, index_name,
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
            self.routed_codes = Arc::default();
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

    /// All codes of the backbone's routed experts. Every layer of every rank asks for them, so the records are read once.
    pub(crate) fn fitq2_routed_codes(&self) -> Result<&BTreeSet<usize>> {
        if let Some(codes) = self.routed_codes.get() { return Ok(codes); }
        let codes = crate::formats::fitq2::routed_codes(self)?;
        Ok(self.routed_codes.get_or_init(|| codes))
    }

    pub fn hybrid_codec(&self) -> Option<super::Exlr8Codec> { self.hybrid_codec }

    pub fn is_native_exlr8_v4(&self) -> bool { self.exlr8_v4_manifest.is_some() }

    pub fn exlr8_v4_manifest(&self) -> Option<&crate::plan::exlr8::v4::V4ManifestIdentity> {
        self.exlr8_v4_manifest.as_ref()
    }

    pub fn register_dense_block_checksums(
        &self,
        logical_name: String,
        checksums: Arc<crate::plan::exlr8::v4::DenseBlockChecksums>,
    ) -> Result<()> {
        let mut map = self
            .dense_checksums
            .write()
            .map_err(|_| anyhow::anyhow!("dense block checksums lock poisoned"))?;
        if let Some(existing) = map.get(&logical_name) {
            ensure!(
                existing.as_ref() == checksums.as_ref(),
                "native EXLR8 v4 dense checksums for {logical_name} changed after selection"
            );
            return Ok(());
        }
        map.insert(logical_name, checksums);
        Ok(())
    }

    pub fn dense_block_checksums(
        &self,
        logical_name: &str,
    ) -> Result<Option<Arc<crate::plan::exlr8::v4::DenseBlockChecksums>>> {
        if !self.is_native_exlr8_v4() {
            return Ok(None);
        }
        let map = self
            .dense_checksums
            .read()
            .map_err(|_| anyhow::anyhow!("dense block checksums lock poisoned"))?;
        Ok(map.get(logical_name).cloned())
    }

    /// Configuration-only planners may inspect a partial HF snapshot without a weight inventory.
    pub fn is_legacy_exlr8(&self) -> Result<bool> {
        if self.hybrid_codec.is_some() || self.mode.compact() { return Ok(false); }
        crate::plan::exlr8::recognizes(self.snapshot())
    }

    pub fn pmul1x_catalog(&self) -> Result<&crate::plan::exlr8::pmul1x::Pmul1xCatalog> {
        if let Some(catalog) = self.pmul1x.get() { return Ok(catalog); }
        anyhow::ensure!(self.hybrid_codec == Some(super::Exlr8Codec::Pmul1xF16K1p5),
            "PMUL1x catalog requires a selected native K1.5 view");
        let catalog = crate::plan::exlr8::pmul1x::Pmul1xCatalog::open(self)?;
        let _ = self.pmul1x.set(catalog);
        Ok(self.pmul1x.get().expect("validated catalog initialized"))
    }

    pub fn opened_pmul1x(&self) -> Option<&crate::plan::exlr8::pmul1x::Pmul1xCatalog> {
        self.pmul1x.get()
    }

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
    /// files, and native EXLR8 v4 manifests).
    pub fn metadata_files(&self) -> &[String] { &self.metadata_files }
    /// Every snapshot-relative file unconditionally opened by [`CheckpointView::select_with_manifest`]
    /// and [`super::identity::CheckpointIdentity::from_view`] for any role on this view.
    pub fn open_required_files(&self) -> Vec<String> {
        let mut files = self.metadata_files.clone();
        if let Some(fitq2) = &self.fitq2 {
            // `fitq2::Manifest::read` opens and verifies every shard header in `meta.shards`.
            files.extend(fitq2.shards.iter().cloned());
        }
        if self.is_native_exlr8_v4() {
            files.extend(crate::plan::exlr8::v4::dense_shard_paths());
            files.extend(crate::plan::exlr8::pmul1x::required_files(
                crate::plan::exlr8::pmul1x::Pmul1xSourceLayout::NativeExlr8V4,
            ));
        } else if self.hybrid_codec == Some(super::Exlr8Codec::Pmul1xF16K1p5) {
            files.extend(crate::plan::exlr8::pmul1x::required_files(
                crate::plan::exlr8::pmul1x::Pmul1xSourceLayout::McHybrid,
            ));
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
    fn dense_block_checksums_propagates_poisoned_lock_as_error() {
        let view = CheckpointView {
            fitq2: None,
            routed_codes: Arc::default(),
            snapshot: PathBuf::from("/unused"),
            hybrid_codec: Some(super::super::Exlr8Codec::Pmul1xF16K1p5),
            exlr8_v4_manifest: Some(crate::plan::exlr8::v4::V4ManifestIdentity {
                name: "k1p5".into(),
                sha256: "0".repeat(64),
                source: "test/source".into(),
            }),
            pmul1x: Arc::default(),
            dense_checksums: Arc::default(),
            mode: CoreView::Original,
            original_core_dtype: None,
            config_name: "config.json".into(),
            index_name: "model.safetensors.index.json".into(),
            quant_names: Vec::new(),
            metadata_files: Vec::new(),
            fingerprint: String::new(),
            metadata_digests: BTreeMap::new(),
            config: Arc::new(Value::Null),
            quantize_config: None,
            weight_map: None,
            fp8_tensors: Arc::default(),
            engram_fp8: None,
            exl3_codebook: None,
            reply_ref: None,
            companion: None,
            replaced: Arc::default(),
            shard_errors: BTreeMap::new(), classification_headers: Arc::default(),
        };
        let lock = view.dense_checksums.clone();
        let _ = std::thread::spawn(move || {
            let _guard = lock.write().unwrap();
            panic!("intentional lock poison");
        })
        .join();
        let err = view.dense_block_checksums("language_model.model.embed_tokens.weight").unwrap_err();
        assert!(err.to_string().contains("dense block checksums lock poisoned"), "{err:#}");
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
    fn select_rejects_conflicting_mc_and_native_exlr8_v4() -> Result<()> {
        use crate::plan::{
            exlr8::v4,
            testing::{t, write_mc_snapshot},
        };
        let dir = tempfile::tempdir()?;
        let mut cfg = crate::plan::testing::kimi_k3_config();
        cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        cfg["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": full_attn,
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        });
        write_mc_snapshot(
            dir.path(),
            &cfg,
            &[t("lm_head.weight", "BF16", &[128, 128])],
            &BTreeMap::from([("lm_head.weight".into(), vec![128, 128])]),
        );
        let experts = dir.path().join("experts");
        std::fs::create_dir_all(&experts)?;
        let header = serde_json::to_vec(&serde_json::json!({
            "__metadata__": {
                "format": v4::FORMAT,
                "scheme": v4::SCHEME,
                "model": v4::MODEL,
            }
        }))?;
        let mut bytes = Vec::with_capacity(8 + header.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        std::fs::write(experts.join("exlr8-layer-001.index.safetensors"), bytes)?;

        for mode in [CoreView::Original, CoreView::K8Compact] {
            for manifest in [None, Some("k1p5")] {
                let err = CheckpointView::select_config_with_manifest(dir.path(), mode, manifest)
                    .unwrap_err();
                assert!(
                    err.to_string().contains("cannot combine cuteafd-mc.json with native EXLR8 v4"),
                    "mode={mode} manifest={manifest:?}: {err:#}"
                );
                let err = CheckpointView::select_with_manifest(dir.path(), mode, manifest)
                    .unwrap_err();
                assert!(
                    err.to_string().contains("cannot combine cuteafd-mc.json with native EXLR8 v4"),
                    "select_with_manifest mode={mode} manifest={manifest:?}: {err:#}"
                );
            }
            let err = CheckpointView::select_config_with_codec(dir.path(), mode).unwrap_err();
            assert!(
                err.to_string().contains("cannot combine cuteafd-mc.json with native EXLR8 v4"),
                "select_config_with_codec mode={mode}: {err:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn select_rejects_exlr8_manifest_on_plain_non_exlr8_checkpoint() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&crate::plan::testing::kimi_k3_config())?,
        )?;
        let err = CheckpointView::select_config_with_manifest(
            dir.path(),
            CoreView::Original,
            Some("k1p5"),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("--exlr8-manifest requires an EXLR8 checkpoint"),
            "select_config_with_manifest: {err:#}"
        );
        let err = CheckpointView::select_with_manifest(
            dir.path(),
            CoreView::Original,
            Some("k1p5"),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("--exlr8-manifest requires an EXLR8 checkpoint"),
            "select_with_manifest: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn select_fails_closed_on_corrupt_experts_index_alongside_mc() -> Result<()> {
        use crate::plan::{
            checkpoint::CheckpointFormat,
            testing::{t, write_mc_snapshot},
        };
        let dir = tempfile::tempdir()?;
        let cfg = crate::plan::testing::kimi_k3_config();
        write_mc_snapshot(
            dir.path(),
            &cfg,
            &[t("lm_head.weight", "BF16", &[128, 128])],
            &BTreeMap::from([("lm_head.weight".into(), vec![128, 128])]),
        );
        let experts = dir.path().join("experts");
        std::fs::create_dir_all(&experts)?;
        // Truncated/corrupt safetensors header must propagate fail-closed from v4::recognizes.
        std::fs::write(
            experts.join("exlr8-layer-001.index.safetensors"),
            b"corrupt",
        )?;

        assert!(CheckpointFormat::detect(dir.path()).is_err());
        for mode in [CoreView::Original, CoreView::K8Compact] {
            for manifest in [None, Some("k1p5")] {
                assert!(
                    CheckpointView::select_config_with_manifest(dir.path(), mode, manifest)
                        .is_err(),
                    "select_config_with_manifest must fail closed for mode={mode} manifest={manifest:?}"
                );
                assert!(
                    CheckpointView::select_with_manifest(dir.path(), mode, manifest).is_err(),
                    "select_with_manifest must fail closed for mode={mode} manifest={manifest:?}"
                );
            }
            assert!(
                CheckpointView::select_config_with_codec(dir.path(), mode).is_err(),
                "select_config_with_codec must fail closed for mode={mode}"
            );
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
}
