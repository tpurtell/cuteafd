//! One immutable dense-core view, selected before inventory or payload reads.
use super::{mc::{EngramFp8, Exl3CodebookDeclaration, Manifest, MC_MANIFEST}, CoreView};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Read, path::{Path, PathBuf}, sync::Arc};

/// Changing the converter or target/MTP selection invalidates only derived FP8 identities.
pub const FP8_RECIPE: &str = "row-major-e4m3-f32-block128-rne-amax448-qualified-mtp-v3";

#[derive(Debug, Clone)]
pub struct CheckpointView {
    snapshot: PathBuf,
    hybrid_codec: Option<super::Exlr8Codec>,
    pmul1x: Arc<std::sync::OnceLock<crate::plan::exlr8::pmul1x::Pmul1xCatalog>>,
    mode: CoreView,
    original_core_dtype: Option<String>,
    config_name: String,
    index_name: String,
    quant_names: Vec<String>,
    fingerprint: String,
    metadata_digests: BTreeMap<String, [u8; 32]>,
    config: Arc<Value>,
    quantize_config: Option<Arc<Value>>,
    weight_map: Option<Arc<BTreeMap<String, String>>>,
    fp8_tensors: Arc<Vec<String>>,
    engram_fp8: Option<Arc<EngramFp8>>,
    exl3_codebook: Option<Exl3CodebookDeclaration>,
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

impl CheckpointView {
    pub fn select(snapshot: &Path, mode: CoreView) -> Result<Self> {
        Self::select_recipe(snapshot, mode, FP8_RECIPE)
    }

    /// Read only the selected view's config metadata (`cuteafd-mc.json` when present, plus the
    /// selected variant's config JSON with its declared metadata digest check), without opening
    /// weight indices, quantize configs, or tensor shards.
    pub fn select_config(snapshot: &Path, mode: CoreView) -> Result<Value> {
        Ok(Self::select_config_with_codec(snapshot, mode)?.0)
    }

    /// Return the validated routed codec alongside the same metadata-only view.
    pub fn select_config_with_codec(snapshot: &Path, mode: CoreView) -> Result<(Value, Option<super::Exlr8Codec>)> {
        let mc = Manifest::read(snapshot)?;
        let variant = mc.as_ref().map(|(manifest, _)| manifest.select(mode)).transpose()?;
        ensure!(
            mode == CoreView::Original || variant.is_some(),
            "CORE_VIEW={mode} requires {MC_MANIFEST}; no compact view exists in a plain checkpoint"
        );
        let config_name = variant.map_or("config.json", |v| v.config.as_str());
        let config_bytes = metadata_bytes(&snapshot.join(config_name))
            .with_context(|| format!("selecting CORE_VIEW={mode}: {config_name}"))?;
        if let Some(variant) = variant {
            variant.check_metadata(config_name, &config_bytes)?;
        }
        let config = serde_json::from_slice(&config_bytes)
            .with_context(|| format!("parsing selected CORE_VIEW={mode} config {config_name}"))?;
        let codec = super::routed::select(&config, mode, mc.as_ref().map(|(manifest, _)| manifest))?;
        Ok((config, codec))
    }

    fn select_recipe(snapshot: &Path, mode: CoreView, recipe: &str) -> Result<Self> {
        let mc = Manifest::read(snapshot)?;
        let variant = mc.as_ref().map(|(manifest, _)| manifest.select(mode)).transpose()?;
        ensure!(mode == CoreView::Original || variant.is_some(),
            "CORE_VIEW={mode} requires {MC_MANIFEST}; no compact view exists in a plain checkpoint");
        let config_name = variant.map_or("config.json", |v| v.config.as_str());
        let config_bytes = metadata_bytes(&snapshot.join(config_name))
            .with_context(|| format!("selecting CORE_VIEW={mode}: {config_name}"))?;
        let config: Value = serde_json::from_slice(&config_bytes)?;
        let hybrid_codec = super::routed::select(&config, mode, mc.as_ref().map(|(manifest, _)| manifest))?;
        let index_name = variant.map(|v| Ok(v.index.clone()))
            .unwrap_or_else(|| super::index_name_from_config(&config))?;
        let quant_names: Vec<String> = if let Some(variant) = variant { vec![variant.quantize.clone()] }
            else { ["quantize_config.json", "quantization_config.json", "hf_quant_config.json"].into_iter()
                .filter(|name| snapshot.join(name).is_file()).map(str::to_owned).collect() };
        let allowed_quant = if variant.is_some() { quant_names.clone() } else {
            ["quantize_config.json", "quantization_config.json", "hf_quant_config.json"].map(str::to_owned).to_vec()
        };
        let fp8_tensors = if mode == CoreView::Fp8Compact {
            let metadata = super::Checkpoint { view: None, snapshot: snapshot.into(),
                config: config.clone(), quantize_config: None, weight_map: BTreeMap::new(),
                tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
            let family = crate::plan::family::detect(&metadata);
            variant.context("fp8-compact requires MC original core_tensors")?.core_tensors.iter()
                .filter(|name| !family.is_some_and(|family| family.fp8_native_tensor(&config, name)))
                .cloned().collect()
        } else { Vec::new() };
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-core-view-v1\0");
        hash.update(mode.name());
        if mode == CoreView::Fp8Compact { hash.update(recipe.as_bytes()); }
        let mut metadata_digests = BTreeMap::new();
        let mut bind = |name: &str, bytes: &[u8]| {
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name);
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
            metadata_digests.insert(name.to_owned(), Sha256::digest(bytes).into());
        };
        if let Some((_, bytes)) = &mc { bind(MC_MANIFEST, bytes); }
        let mut quantize_config = None;
        for name in std::iter::once(config_name).chain(quant_names.iter().map(String::as_str)) {
            let path = snapshot.join(name);
            let bytes = if name == config_name { config_bytes.clone() } else { metadata_bytes(&path)? };
            if let Some(variant) = variant { variant.check_metadata(name, &bytes)?; }
            let value = if name == config_name { config.clone() } else {
                crate::formats::exl3_storage::parse_storage_metadata(&path, &bytes, None)?
            };
            check_references(&value, &allowed_quant, &index_name)?;
            bind(name, &bytes);
            if name != config_name && quantize_config.is_none() { quantize_config = Some(Arc::new(value)); }
        }
        let weight_map = if snapshot.join(&index_name).is_file() {
            #[derive(Deserialize)]
            struct Index { #[serde(deserialize_with = "super::unique_map")] weight_map: BTreeMap<String, String> }
            let bytes = metadata_bytes(&snapshot.join(&index_name))?;
            let index: Index = serde_json::from_slice(&bytes).context("decoding selected weight_map")?;
            if let Some((manifest, _)) = &mc {
                let variant = manifest.select(mode)?;
                variant.check_metadata(&index_name, &bytes)?;
                manifest.check_index(variant, &index.weight_map)?;
            }
            super::routed::check_index(hybrid_codec, &index.weight_map)?;
            bind(&index_name, &bytes);
            Some(Arc::new(index.weight_map))
        } else {
            ensure!(mc.is_none(), "MC view requires selected index {index_name}");
            None
        };
        let engram_fp8 = mc.as_ref().and_then(|(m, _)| m.engram_fp8.clone()).map(Arc::new);
        let exl3_codebook = mc.as_ref().and_then(|(m, _)| m.exl3_codebook.clone());
        Ok(Self { snapshot: snapshot.into(), hybrid_codec, pmul1x: Arc::default(), mode, original_core_dtype: mc.as_ref().map(|(m, _)| m.original_core_dtype.clone()), config_name: config_name.into(), index_name,
            quant_names, fingerprint: format!("{:x}", hash.finalize()), config: Arc::new(config),
            quantize_config, weight_map, fp8_tensors: Arc::new(fp8_tensors), engram_fp8, exl3_codebook,
            metadata_digests, classification_headers: Arc::default() })
    }

    pub fn hybrid_codec(&self) -> Option<super::Exlr8Codec> { self.hybrid_codec }

    /// Configuration-only planners may inspect a partial HF snapshot without a weight inventory.
    pub fn is_legacy_exlr8(&self) -> Result<bool> {
        if self.hybrid_codec.is_some() || self.mode.compact() { return Ok(false); }
        crate::plan::exlr8::recognizes(self.snapshot())
    }

    pub(crate) fn pmul1x_catalog(&self) -> Result<&crate::plan::exlr8::pmul1x::Pmul1xCatalog> {
        if let Some(catalog) = self.pmul1x.get() { return Ok(catalog); }
        anyhow::ensure!(self.hybrid_codec == Some(super::Exlr8Codec::Pmul1xF16K1p5),
            "PMUL1x catalog requires a selected native K1.5 view");
        let catalog = crate::plan::exlr8::pmul1x::Pmul1xCatalog::open(self)?;
        let _ = self.pmul1x.set(catalog);
        Ok(self.pmul1x.get().expect("validated catalog initialized"))
    }

    pub(crate) fn opened_pmul1x(&self) -> Option<&crate::plan::exlr8::pmul1x::Pmul1xCatalog> {
        self.pmul1x.get()
    }

    pub fn engram_fp8(&self) -> Option<&EngramFp8> { self.engram_fp8.as_deref() }
    pub fn exl3_codebook(&self) -> Option<&Exl3CodebookDeclaration> { self.exl3_codebook.as_ref() }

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
    pub fn fingerprint(&self) -> &str { &self.fingerprint }
    pub fn metadata_sha256(&self, name: &str) -> Result<String> {
        let digest = self.metadata_digests.get(name).context("metadata was not selected")?;
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }
    pub fn config(&self) -> Result<Value> { Ok(self.config.as_ref().clone()) }
    pub(super) fn quantize_config(&self) -> Option<Value> { self.quantize_config.as_deref().cloned() }
    pub(crate) fn weight_map(&self) -> Option<&BTreeMap<String, String>> { self.weight_map.as_deref() }
    pub(super) fn native_core_names(&self) -> impl Iterator<Item = &str> {
        // Family detection is config-only; do not open its model before these headers exist.
        let metadata = super::Checkpoint { view: None, snapshot: self.snapshot.clone(),
            config: self.config.as_ref().clone(), quantize_config: None,
            weight_map: BTreeMap::new(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
        let family = crate::plan::family::detect(&metadata);
        let eager_core = family.is_some_and(|family| family.eager_native_core_headers());
        // fp8-compact validates every selected conversion's BF16 header (`validate_fp8_roles`),
        // so the conversion inventory itself selects those classification headers.
        self.weight_map.iter().flat_map(|weights| weights.keys()).map(String::as_str)
            .filter(move |name| family.is_some_and(|family| family.eager_expert_header(name))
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
    pub(crate) fn check_metadata_bytes(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let expected = self.metadata_digests.get(name).context("metadata was not selected")?;
        let actual: [u8; 32] = Sha256::digest(bytes).into();
        ensure!(*expected == actual, "selected metadata {name} changed after core view selection");
        Ok(())
    }
    pub fn index_path(&self) -> PathBuf { self.snapshot.join(&self.index_name) }
}
