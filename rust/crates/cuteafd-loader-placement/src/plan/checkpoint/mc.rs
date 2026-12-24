//! Small, metadata-only multi-core checkpoint discovery.
use super::{view::metadata_bytes, MAX_JSON_BYTES};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize, de::IgnoredAny};
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, fmt, path::Path, str::FromStr};

pub const MC_MANIFEST: &str = "cuteafd-mc.json";
const KNOWN_FEATURES: &[&str] = &[super::routed::PMUL_FEATURE];
pub const ENGRAM_FP8_LAYOUT: &str = "fp8_e4m3_f32scale_row_interleaved_v1";
pub const ENGRAM_FP8_ROW_BYTES: usize = 100;
pub const ENGRAM_FP8_MAX_PART_BYTES: u64 = 45_000_000_000;
pub const ENGRAM_FP8_RECIPE_PREFIX: &str =
    "vendor BF16 per-row E4M3 round trip, BF16 scale held in F32, decode = BF16(F32 code*scale); reference=";
/// Optional reply-reference sidecar (#573): per routed layer and expert, the F32 mean of the
/// down_proj input over natural calibration rows, computed once per family from the source
/// checkpoint. Its own stack, listed in no view index, so view fingerprints never change.
pub const REPLY_REF_SCHEMA: &str = "cuteafd-reply-ref-v1";
pub const REPLY_REF_FILE: &str = "reply-ref-00001-of-00001.safetensors";
pub const REPLY_REF_METHOD: &str = "source-natural-down-input-mean-v1";
const REPLY_REF_MARKER: &str = ".reply_ref.";

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CoreView {
    #[default]
    Original,
    K8Compact,
    K6Compact,
    Fp8Compact,
}
impl CoreView {
    pub fn name(self) -> &'static str {
        match self {
            Self::Original => "original", Self::K8Compact => "k8-compact",
            Self::K6Compact => "k6-compact", Self::Fp8Compact => "fp8-compact",
        }
    }
    pub fn compact(self) -> bool { matches!(self, Self::K8Compact | Self::K6Compact) }
    fn files(self) -> [&'static str; 3] {
        match self {
            Self::Original | Self::Fp8Compact => ["model.safetensors.index.json", "config.json", "quantize_config.json"],
            Self::K8Compact => ["model.k8.safetensors.index.json", "config.k8.json", "quantize_config.k8.json"],
            Self::K6Compact => ["model.k6.safetensors.index.json", "config.k6.json", "quantize_config.k6.json"],
        }
    }
    fn bits(self) -> u8 {
        match self { Self::Original => 16, Self::K8Compact => 8, Self::K6Compact => 6, Self::Fp8Compact => 8 }
    }
}
impl fmt::Display for CoreView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.name()) }
}
impl FromStr for CoreView {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "original" => Ok(Self::Original), "k8-compact" => Ok(Self::K8Compact),
            "k6-compact" => Ok(Self::K6Compact), "fp8-compact" => Ok(Self::Fp8Compact),
            _ => anyhow::bail!("unknown CORE_VIEW={value:?}; expected original, k8-compact, k6-compact or fp8-compact"),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Source {
    repo: String,
    revision: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct Variant {
    name: String,
    pub index: String,
    pub config: String,
    pub quantize: String,
    core_bits: u8,
    pub(super) core_tensors: Vec<String>,
    metadata_sha256: BTreeMap<String, String>,
    fingerprint: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Exl3CodebookDeclaration {
    pub name: String,
    pub multiplier: u64,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EngramFp8Part {
    pub tensor: String,
    pub file: String,
    pub rows: u64,
    pub sha256: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EngramFp8Layer {
    pub tensor: String,
    pub sha256: String,
    pub parts: Vec<EngramFp8Part>,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

impl EngramFp8Layer {
    pub fn layer_index(&self) -> Result<usize> {
        parse_engram_layer(&self.tensor)
    }
    pub fn total_rows(&self) -> Result<u64> {
        self.parts.iter().try_fold(0u64, |sum, part| sum.checked_add(part.rows))
            .context("FP8 Engram total rows overflow")
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EngramFp8 {
    pub layout: String,
    pub row_bytes: usize,
    pub code_dtype: String,
    pub scale_dtype: String,
    pub recipe: String,
    pub layers: Vec<EngramFp8Layer>,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

impl EngramFp8 {
    pub fn layer(&self, layer: usize) -> Option<&EngramFp8Layer> {
        self.layers.iter().find(|entry| entry.layer_index().ok() == Some(layer))
    }

    pub fn total_bytes(&self) -> Result<u64> {
        let mut total = 0u64;
        for entry in &self.layers {
            let rows = entry.total_rows()?;
            let bytes = rows.checked_mul(self.row_bytes as u64)
                .context("FP8 Engram total bytes overflow")?;
            total = total.checked_add(bytes).context("FP8 Engram total bytes sum overflow")?;
        }
        Ok(total)
    }

    /// The tables a FITQ 2.0 package stores beside its own BF16 ones, declared in its `cuteafd.json` with the
    /// checkpoint they were made from.
    pub(super) fn from_fitq(extra: &serde_json::Value, weights: &BTreeMap<String, String>) -> Result<Option<Self>> {
        let entry = &extra["engram_fp8"];
        if entry.is_null() { return Ok(None); }
        let (origin, own) = (EngramFp8Origin::of_fitq(entry)?, EngramFp8Origin::of_fitq(extra)?);
        ensure!(origin == own, "cuteafd.json engram_fp8 was made from {}@{}, but the package from {}@{}",
            origin.repo, origin.revision, own.repo, own.revision);
        let engram: Self = serde_json::from_value(entry.clone()).context("cuteafd.json engram_fp8")?;
        engram.validate()?;
        engram.check_unlisted(weights)?;
        Ok(Some(engram))
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.layout == ENGRAM_FP8_LAYOUT
            && self.row_bytes == ENGRAM_FP8_ROW_BYTES
            && self.code_dtype == "F8_E4M3"
            && self.scale_dtype == "F32",
            "invalid FP8 Engram layout");
        let reference = self.recipe.strip_prefix(ENGRAM_FP8_RECIPE_PREFIX)
            .context("invalid FP8 Engram recipe or pinned reference")?;
        ensure!(is_hex(reference, 40), "invalid FP8 Engram recipe or pinned reference");
        ensure!(!self.layers.is_empty(), "FP8 Engram requires layers");
        let mut previous: Option<usize> = None;
        for layer in &self.layers {
            let number = parse_engram_layer(&layer.tensor)?;
            ensure!(previous.is_none_or(|prev| number > prev) && is_digest(&layer.sha256),
                "FP8 Engram layers must be ordered and carry BF16 tensor SHA256");
            previous = Some(number);
            ensure!(!layer.parts.is_empty() && layer.parts.len() <= 100_000,
                "FP8 Engram requires ordered row parts");
            let stem = layer.tensor.strip_suffix(".weight").context("invalid Engram BF16 tensor name")?;
            for (i, part) in layer.parts.iter().enumerate() {
                let expected_tensor = format!("{stem}.strided_{i:05}");
                let expected_file = format!("engram-fp8-layer-{number:02}-part-{i:05}.safetensors");
                ensure!(part.tensor == expected_tensor && part.file == expected_file,
                    "invalid FP8 Engram part tensor or filename order");
                let bytes = part.rows.checked_mul(ENGRAM_FP8_ROW_BYTES as u64)
                    .context("invalid FP8 Engram part extent")?;
                ensure!(bytes > 0 && bytes < ENGRAM_FP8_MAX_PART_BYTES,
                    "invalid FP8 Engram part extent");
                ensure!(is_digest(&part.sha256), "invalid FP8 Engram part SHA256");
            }
        }
        Ok(())
    }

    fn check_index(&self, weights: &BTreeMap<String, String>, core: &BTreeSet<&str>) -> Result<()> {
        for layer in &self.layers {
            parse_engram_layer(&layer.tensor)?;
            // Found through the index under any shard name; the table owns its shard.
            let shard = weights.get(&layer.tensor);
            ensure!(shard.is_some_and(|shard| weights.iter()
                    .all(|(name, other)| name == &layer.tensor || other != shard))
                && !core.contains(layer.tensor.as_str()),
                "BF16 Engram table missing from shared index");
        }
        self.check_unlisted(weights)
    }

    fn check_unlisted(&self, weights: &BTreeMap<String, String>) -> Result<()> {
        let shards: BTreeSet<&str> = weights.values().map(String::as_str).collect();
        ensure!(self.layers.iter().flat_map(|layer| &layer.parts)
            .all(|part| !weights.contains_key(&part.tensor) && !shards.contains(part.file.as_str())),
            "FP8 Engram part leaked into standard index");
        Ok(())
    }
}

/// The checkpoint FP8 Engram tables were made from.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct EngramFp8Origin {
    pub repo: String,
    pub revision: String,
}

impl EngramFp8Origin {
    /// The original of the MC package `snapshot`, with the tables it declares.
    pub fn of_mc(snapshot: &Path) -> Result<Option<(Self, EngramFp8)>> {
        Ok(Manifest::read(snapshot)?.and_then(|(manifest, _)| manifest.engram_fp8.map(|engram|
            (Self { repo: manifest.source.repo, revision: manifest.source.revision }, engram))))
    }

    /// The original of a FITQ 2.0 package, from its `cuteafd.json`.
    pub fn of_fitq(extra: &serde_json::Value) -> Result<Self> {
        serde_json::from_value(extra["source"].clone()).context("cuteafd.json source")
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplyRefSource {
    pub repo: String,
    pub revision: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplyRefDataset {
    pub repo_id: String,
    pub revision: String,
    pub sha256sums_sha256: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplyRefProducer {
    pub commit: String,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplyRefCalibration {
    pub dataset: ReplyRefDataset,
    pub tokens: u64,
    pub method: String,
    pub producer: ReplyRefProducer,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

/// The `reply_ref` manifest entry. Exposed on the view; no engine path reads the sidecar yet.
#[derive(Debug, Clone, Deserialize)]
pub struct ReplyRef {
    pub schema: String,
    pub file: String,
    pub sha256: String,
    /// The source checkpoint the means were computed from: always the manifest's own source.
    pub source: ReplyRefSource,
    /// Routed decoder layers covered, ascending (MTP layers are never included).
    pub layers: Vec<usize>,
    pub experts: usize,
    pub intermediate: usize,
    pub dtype: String,
    /// Experts with fewer natural rows take the weights-only fallback at load.
    pub min_rows: u32,
    pub calibration: ReplyRefCalibration,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

impl ReplyRef {
    pub(super) fn from_fitq(extra: &serde_json::Value, weights: &BTreeMap<String, String>) -> Result<Option<Self>> {
        if extra["reply_ref"].is_null() { return Ok(None); }
        let entry: Self = serde_json::from_value(extra["reply_ref"].clone())?;
        entry.validate(&serde_json::from_value(extra["source"].clone())?)?;
        entry.check_index(weights)?;
        Ok(Some(entry))
    }

    /// `(down_input_mean F32 [E, I], rows I32 [E])` tensor names of one routed layer.
    pub fn tensor_names(layer: usize) -> (String, String) {
        let stem = format!("model.layers.{layer}.mlp.experts.reply_ref");
        (format!("{stem}.down_input_mean"), format!("{stem}.rows"))
    }

    pub fn covers(&self, layer: usize) -> bool { self.layers.binary_search(&layer).is_ok() }

    fn validate(&self, source: &Source) -> Result<()> {
        ensure!(self.schema == REPLY_REF_SCHEMA, "unsupported reply_ref schema {}", self.schema);
        ensure!(self.file == REPLY_REF_FILE, "noncanonical reply_ref file name {:?}", self.file);
        ensure!(is_digest(&self.sha256), "invalid reply_ref SHA256");
        ensure!(self.source.repo == source.repo && self.source.revision == source.revision,
            "reply_ref was computed from a different source checkpoint");
        ensure!(!self.layers.is_empty() && self.layers.iter().all(|&layer| layer < 10_000)
            && self.layers.windows(2).all(|pair| pair[0] < pair[1]),
            "reply_ref layers must be sorted, unique and nonempty");
        ensure!((1..=1 << 20).contains(&self.experts) && (1..=1 << 20).contains(&self.intermediate)
            && self.min_rows > 0, "invalid reply_ref geometry");
        ensure!(self.dtype == "F32", "reply_ref means are F32");
        let calibration = &self.calibration;
        ensure!(safe_text(&calibration.dataset.repo_id) && safe_text(&calibration.dataset.revision)
            && is_digest(&calibration.dataset.sha256sums_sha256), "reply_ref requires a pinned dataset");
        ensure!(calibration.tokens > 0, "invalid reply_ref token count");
        ensure!(calibration.method == REPLY_REF_METHOD, "unknown reply_ref method {}", calibration.method);
        ensure!(is_hex(&calibration.producer.commit, 40), "reply_ref producer must pin a cuteafd commit");
        Ok(())
    }

    fn check_index(&self, weights: &BTreeMap<String, String>) -> Result<()> {
        ensure!(weights.iter().all(|(name, shard)| *shard != self.file && !name.contains(REPLY_REF_MARKER)),
            "reply_ref sidecar leaked into a view index");
        Ok(())
    }

    fn has_unknown_fields(&self) -> bool {
        !self.extra.is_empty() || !self.source.extra.is_empty() || !self.calibration.extra.is_empty()
            || !self.calibration.dataset.extra.is_empty() || !self.calibration.producer.extra.is_empty()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct Manifest {
    schema: String,
    #[serde(default)]
    pub(super) required_features: Vec<String>,
    source: Source,
    pub(super) original_core_dtype: String,
    shared_inventory_sha256: String,
    variants: Vec<Variant>,
    #[serde(default)]
    pub(super) engram_fp8: Option<EngramFp8>,
    #[serde(default)]
    pub(super) exl3_codebook: Option<Exl3CodebookDeclaration>,
    #[serde(default)]
    pub(super) reply_ref: Option<ReplyRef>,
    #[serde(flatten)]
    extra: BTreeMap<String, IgnoredAny>,
}

fn is_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn is_digest(value: &str) -> bool { is_hex(value, 64) }
fn parse_engram_layer(tensor: &str) -> Result<usize> {
    let rest = tensor.strip_prefix("model.layers.")
        .and_then(|s| s.strip_suffix(".engram_layer.multi_head_embedding.embedding.weight"))
        .context("invalid Engram BF16 tensor name")?;
    let valid = rest == "0" || ((1..=4).contains(&rest.len())
        && rest.as_bytes()[0].is_ascii_digit() && rest.as_bytes()[0] != b'0'
        && rest.bytes().all(|b| b.is_ascii_digit()));
    ensure!(valid, "invalid Engram BF16 tensor name");
    rest.parse().context("invalid Engram BF16 tensor name")
}
fn safe_text(value: &str) -> bool { !value.is_empty() && !value.contains(['\0', '\n', '\r']) }
fn shard_name(value: &str) -> bool {
    safe_text(value) && value.ends_with(".safetensors") && !value.starts_with('.') && !value.contains(['/', '\\'])
}

/// Canonical fingerprint binding one MC view to its shared inventory and metadata files.
pub fn variant_fingerprint(view: CoreView, shared: &str, metadata: &BTreeMap<String, String>) -> String {
    stored_fingerprint(view.name(), shared, metadata)
}

fn stored_fingerprint(view: &str, shared: &str, metadata: &BTreeMap<String, String>) -> String {
    let mut hash = Sha256::new();
    hash.update(format!("cuteafd-mc-view-v1\0{view}\0{shared}\0"));
    for (name, digest) in metadata { hash.update(format!("{name}\0{digest}\n")); }
    format!("{:x}", hash.finalize())
}

impl Variant {
    fn validate(&self, shared: &str) -> Result<()> {
        let mode: CoreView = self.name.parse()?;
        ensure!(mode != CoreView::Fp8Compact, "fp8-compact is derived at load, not a stored MC variant");
        let expected = mode.files();
        ensure!([self.index.as_str(), self.config.as_str(), self.quantize.as_str()] == expected,
            "MC {} references noncanonical metadata filenames", self.name);
        ensure!(self.core_bits == mode.bits(), "MC {} core_bits mismatch", self.name);
        ensure!(!self.core_tensors.is_empty() && self.core_tensors.iter().all(|s| safe_text(s))
            && self.core_tensors.windows(2).all(|pair| pair[0] < pair[1]),
            "MC {} core_tensors must be nonempty, sorted and unique", self.name);
        ensure!(self.metadata_sha256.len() == 3 && expected.iter().all(|name|
            self.metadata_sha256.get(*name).is_some_and(|digest| is_digest(digest))),
            "MC {} requires exactly three metadata SHA256 digests", self.name);
        ensure!(is_digest(&self.fingerprint) && self.fingerprint == self.expected_fingerprint(shared),
            "MC {} fingerprint mismatch", self.name);
        Ok(())
    }
    fn expected_fingerprint(&self, shared: &str) -> String {
        stored_fingerprint(&self.name, shared, &self.metadata_sha256)
    }
    pub(super) fn check_metadata(&self, name: &str, bytes: &[u8]) -> Result<()> {
        ensure!(self.metadata_sha256.get(name).is_some_and(|digest| *digest == format!("{:x}", Sha256::digest(bytes))),
            "MC {} metadata digest mismatch for {name}", self.name);
        Ok(())
    }
    pub(super) fn check_index(&self, weights: &BTreeMap<String, String>, shared: &str) -> Result<()> {
        let core: BTreeSet<_> = self.core_tensors.iter().map(String::as_str).collect();
        ensure!(core.iter().all(|name| weights.contains_key(*name)), "MC {} core tensor missing from selected index", self.name);
        let mut hash = Sha256::new();
        for (name, shard) in weights {
            ensure!(safe_text(name) && shard_name(shard), "MC {} invalid tensor name or shard {name:?}: {shard:?}", self.name);
            if !core.contains(name.as_str()) { hash.update(format!("{name}\0{shard}\n")); }
        }
        ensure!(format!("{:x}", hash.finalize()) == shared, "MC {} shared inventory digest mismatch", self.name);
        // The original exposes no trellis core buffers, even when a shard stores
        // other variants. Routed expert trellises belong to the shared inventory.
        if self.name == CoreView::Original.name() {
            ensure!(core.iter().all(|name| !cuteafd_loader_io::formats::exl3_storage::EXL3_SUFFIXES.iter()
                .any(|suffix| name.ends_with(&format!(".{suffix}")))),
                "MC original core contains a quantized tensor");
        }
        Ok(())
    }
}

impl Manifest {
    pub(super) fn read(snapshot: &Path) -> Result<Option<(Self, Vec<u8>)>> {
        let path = snapshot.join(MC_MANIFEST);
        let bytes = match metadata_bytes(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) => return Ok(None),
            Err(error) => return Err(error),
        };
        ensure!(bytes.len() as u64 <= MAX_JSON_BYTES, "MC manifest exceeds metadata size limit");
        let manifest: Self = serde_json::from_slice(&bytes).context("decoding cuteafd-mc.json")?;
        ensure!(manifest.schema == "cuteafd-mc-v1", "unsupported MC schema {}", manifest.schema);
        for feature in &manifest.required_features {
            ensure!(KNOWN_FEATURES.contains(&feature.as_str()),
                "checkpoint requires MC feature {feature}; this engine doesn't support it");
        }
        ensure!(safe_text(&manifest.source.repo) && safe_text(&manifest.source.revision), "MC requires a pinned source repo and revision");
        ensure!(matches!(manifest.original_core_dtype.as_str(), "BF16" | "F32"), "FP8-origin checkpoints must not be MC or contain quantized core tensors");
        ensure!(is_digest(&manifest.shared_inventory_sha256), "invalid MC shared inventory SHA256");
        ensure!((2..=3).contains(&manifest.variants.len()), "MC requires original and at least one compact view");
        let mut names = BTreeSet::new();
        for variant in &manifest.variants {
            variant.validate(&manifest.shared_inventory_sha256)?;
            ensure!(names.insert(variant.name.as_str()), "duplicate MC variant {}", variant.name);
        }
        ensure!(names.contains("original"), "MC requires an original view");
        if manifest.required_features.iter().any(|f| f == super::routed::PMUL_FEATURE) {
            ensure!(manifest.original_core_dtype == "BF16" && names.contains("k6-compact") && names.contains("k8-compact")
                && manifest.exl3_codebook.as_ref().is_some_and(|c| c.name == "mcg" && c.multiplier == 0xCBAC_1FED),
                "PMUL1x MC requires BF16 original and K6/K8 MCG core views");
            ensure!(manifest.variants.iter().all(|v| v.core_tensors.iter()
                .all(|name| !name.contains(".block_sparse_moe.experts."))),
                "PMUL1x routed tensors cannot belong to an MC core view");
        }
        if let Some(codebook) = &manifest.exl3_codebook {
            ensure!(matches!((codebook.name.as_str(), codebook.multiplier),
                ("mcg", 0xCBAC_1FED) | ("mul1", 0x83DC_D12D)),
                "invalid MC EXL3 codebook declaration");
        }
        if let Some(engram) = &manifest.engram_fp8 {
            engram.validate()?;
        }
        if let Some(reply_ref) = &manifest.reply_ref {
            reply_ref.validate(&manifest.source)?;
        }
        if !manifest.extra.is_empty() || !manifest.source.extra.is_empty()
            || manifest.variants.iter().any(|variant| !variant.extra.is_empty())
            || manifest.exl3_codebook.as_ref().is_some_and(|c| !c.extra.is_empty())
            || manifest.engram_fp8.as_ref().is_some_and(|e| !e.extra.is_empty()
                || e.layers.iter().any(|l| !l.extra.is_empty() || l.parts.iter().any(|p| !p.extra.is_empty())))
            || manifest.reply_ref.as_ref().is_some_and(ReplyRef::has_unknown_fields)
        {
            tracing::debug!(path = %path.display(), fields = ?manifest.unknown_fields(),
                "ignoring unknown MC manifest fields");
        }
        Ok(Some((manifest, bytes)))
    }
    fn unknown_fields(&self) -> Vec<String> {
        self.extra.keys().cloned()
            .chain(self.source.extra.keys().map(|key| format!("source.{key}")))
            .chain(self.variants.iter().flat_map(|variant| {
                variant.extra.keys().map(move |key| format!("variants[{}].{key}", variant.name))
            }))
            .chain(self.exl3_codebook.iter().flat_map(|c| c.extra.keys().map(|k| format!("exl3_codebook.{k}"))))
            .chain(self.engram_fp8.iter().flat_map(|e| e.extra.keys().map(|k| format!("engram_fp8.{k}"))))
            .chain(self.reply_ref.iter().flat_map(|r| r.extra.keys().map(|k| format!("reply_ref.{k}"))))
            .collect()
    }
    pub(super) fn select(&self, view: CoreView) -> Result<&Variant> {
        let selected = if view == CoreView::Fp8Compact { CoreView::Original } else { view };
        self.variants.iter().find(|variant| variant.name == selected.name())
            .with_context(|| format!("CORE_VIEW={view} is absent from cuteafd-mc.json"))
    }
    pub(super) fn check_index(&self, variant: &Variant, weights: &BTreeMap<String, String>) -> Result<()> {
        variant.check_index(weights, &self.shared_inventory_sha256)?;
        if let Some(engram) = &self.engram_fp8 {
            let core: BTreeSet<&str> = variant.core_tensors.iter().map(String::as_str).collect();
            engram.check_index(weights, &core)?;
        }
        if let Some(reply_ref) = &self.reply_ref {
            reply_ref.check_index(weights)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::checkpoint::CheckpointView;

    fn fixture() -> std::path::PathBuf {
        cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../../scripts/tests/fixtures/mc-v1")
    }
    pub(super) fn copy_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(fixture()).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dir.path().join(entry.file_name())).unwrap();
        }
        dir
    }
    #[test]
    fn cross_language_golden_vectors_and_metadata_only_discovery() -> Result<()> {
        let root = fixture();
        let (manifest, _) = Manifest::read(&root)?.unwrap();
        assert_eq!(manifest.shared_inventory_sha256,
            "1fb4551df22a63f50f22340099e2b495813979999164ec641931f466fe674655");
        for (view, expected) in [
            (CoreView::Original, "4d585770a7aee778ae778d5d7e11dd013e69efd2740654c4a852f6f232d9ed16"),
            (CoreView::K6Compact, "2c998320fea2f7f60a2c8e605ab68e85bd63cf96188b3724e4fccd3a96c2f10e"),
            (CoreView::K8Compact, "86470216c28b0b319efd25d2eba3dc7ac12c2d0a955ec0747f3d2d01558da76b"),
        ] {
            assert_eq!(manifest.select(view)?.fingerprint, expected);
            let selected = CheckpointView::select(&root, view)?;
            assert_eq!(selected.mode(), view);
            assert_eq!(selected.index_name(), view.files()[0]);
            assert!(selected.classification_headers.is_empty());
        }
        Ok(())
    }
    #[test]
    fn repaired_mtp_builder_golden_selects_variant_specific_core() -> Result<()> {
        let root = fixture().with_file_name("mc-repaired-mtp-v1");
        let headers: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("headers.json"))?)?;
        let (manifest, _) = Manifest::read(&root)?.unwrap();
        for mode in [CoreView::Original, CoreView::Fp8Compact, CoreView::K6Compact, CoreView::K8Compact] {
            let view = CheckpointView::select(&root, mode)?;
            let variant = manifest.select(mode)?;
            let weights = view.weight_map().unwrap();
            let expert = "model.layers.1.mlp.experts.0.trellis";
            assert_eq!(weights[expert], "mixed.safetensors");
            assert!(!variant.core_tensors.iter().any(|name| name == expert));
            let native = matches!(mode, CoreView::Original | CoreView::Fp8Compact);
            let name = format!("model.layers.2.eh_proj.{}", if native { "weight" } else { "trellis" });
            assert!(variant.core_tensors.contains(&name));
            let header = &headers[&weights[&name]][&name];
            assert_eq!(header["dtype"], if native { "BF16" } else { "I16" });
            assert_eq!(header["shape"], if native { serde_json::json!([128,128]) } else { serde_json::json!([8,8,64]) });
            assert_eq!(view.config()?["quantization_config"].get("mtp_bits").is_none(), native);
            assert_eq!(view.converts_to_fp8(&name), mode == CoreView::Fp8Compact);
        }
        Ok(())
    }

    #[test]
    fn selected_view_needs_no_other_metadata_or_shards() -> Result<()> {
        let dir = copy_fixture();
        for view in [CoreView::Original, CoreView::K6Compact] {
            for file in view.files() { std::fs::remove_file(dir.path().join(file))?; }
        }
        CheckpointView::select(dir.path(), CoreView::K8Compact)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original).is_err());
        Ok(())
    }
    #[test]
    fn unknown_manifest_fields_leave_selected_weights_unchanged_but_change_identity() -> Result<()> {
        let dir = copy_fixture();
        let before = CheckpointView::select(dir.path(), CoreView::K8Compact)?;
        let path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        manifest["perf_hints"] = serde_json::json!({"prefill_rows": 2048});
        manifest["source"]["license"] = "example".into();
        let variant = manifest["variants"].as_array_mut().unwrap().iter_mut()
            .find(|variant| variant["name"] == "k8-compact").unwrap();
        variant["preferred_tile"] = 128.into();
        std::fs::write(&path, manifest.to_string())?;

        let after = CheckpointView::select(dir.path(), CoreView::K8Compact)?;
        assert_eq!(before.weight_map(), after.weight_map());
        assert_ne!(before.fingerprint(), after.fingerprint());
        let (parsed, _) = Manifest::read(dir.path())?.unwrap();
        assert_eq!(parsed.unknown_fields(), ["perf_hints", "source.license", "variants[k8-compact].preferred_tile"]);
        Ok(())
    }

    // Regenerate only index/config metadata using the existing MC digest contract.
    fn pmul_mc(with_feature: bool, edit: impl Fn(&mut serde_json::Value, &mut BTreeMap<String,String>))
        -> Result<tempfile::TempDir> {
        use serde_json::{json, Value};
        let dir = copy_fixture();
        let (_, raw) = Manifest::read(dir.path())?.unwrap();
        let mut manifest: Value = serde_json::from_slice(&raw)?;
        manifest["exl3_codebook"] = json!({"name":"mcg","multiplier":0xcbac1fedu64});
        if with_feature { manifest["required_features"] = json!([super::super::routed::PMUL_FEATURE]); }
        let mut digest = None;
        for variant in manifest["variants"].as_array_mut().unwrap() {
            let bits = variant["core_bits"].as_u64().unwrap();
            fn k31_config_fixture() -> Value {
        let mut config = crate::plan::testing::kimi_k3_config();
        config["model_type"] = json!("kimi_k31");
        config["architectures"] = json!(["KimiK31ForConditionalGeneration"]);
        config["text_config"]["dsa_config"] = json!({
            "dsa_layers": config["text_config"]["linear_attn_config"]["full_attn_layers"],
            "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1,
            "index_skip_topk_offset": 1 });
        config
    }
            let mut config = k31_config_fixture();
            // Use both source-supported locations across the three physical views.
            let q = json!({
                "quant_method":"exlr8", "format":"exlr8-v4", "checkpoint_format":"exlr8-v4",
                "core_bits":bits,
                "core_quantization": if bits == 16 { json!({"format":"bf16"}) }
                    else { json!({"format":"exl3","bits":bits,"codebook":"mcg"}) },
                "routed_experts":{"format":"exlr8-v4","bits":1.5,"width":"k1p5",
                    "layout":"native-unit","codebook":"pmul1x-f16",
                    "tensor_namespace":"language_model.model.layers.{layer}.block_sparse_moe.experts.exlr8."}
            });
            config.as_object_mut().unwrap().remove("quantization_config");
            config["text_config"].as_object_mut().unwrap().remove("quantization_config");
            if bits != 6 { config["quantization_config"] = q.clone(); }
            if bits != 8 { config["text_config"]["quantization_config"] = q; }
            let mut weights = crate::plan::exlr8::pmul1x::routed_mapping();
            edit(&mut config, &mut weights);
            let mut shared = Sha256::new();
            for (name, shard) in &weights { shared.update(format!("{name}\0{shard}\n")); }
            let shared = format!("{:x}", shared.finalize());
            if let Some(previous) = digest.replace(shared.clone()) { assert_eq!(previous, shared); }
            for name in variant["core_tensors"].as_array().unwrap() {
                weights.insert(name.as_str().unwrap().into(), "core.safetensors".into());
            }
            for (kind, bytes) in [("config", serde_json::to_vec(&config)?), ("index", serde_json::to_vec(&json!({"weight_map":weights}))?)] {
                let filename = variant[kind].as_str().unwrap().to_owned();
                variant["metadata_sha256"][&filename] = format!("{:x}", Sha256::digest(&bytes)).into();
                std::fs::write(dir.path().join(filename), bytes)?;
            }
            let parsed: Variant = serde_json::from_value(variant.clone())?;
            variant["fingerprint"] = parsed.expected_fingerprint(&shared).into();
        }
        manifest["shared_inventory_sha256"] = digest.unwrap().into();
        std::fs::write(dir.path().join(MC_MANIFEST), serde_json::to_vec(&manifest)?)?;
        // Legacy v2 detection recognizes this header; MC-PMUL selection must precede it
        // while native v4 conflict checks still parse the header fail-closed.
        let v2_header = serde_json::to_vec(&json!({"__metadata__": {"format": "exlr8-v2"}}))?;
        let mut v2_index = Vec::with_capacity(8 + v2_header.len());
        v2_index.extend_from_slice(&(v2_header.len() as u64).to_le_bytes());
        v2_index.extend_from_slice(&v2_header);
        std::fs::create_dir(dir.path().join("experts"))?;
        std::fs::write(dir.path().join("experts/exlr8-layer-001.index.safetensors"), v2_index)?;
        Ok(dir)
    }

    const ALL_VIEWS: [CoreView;4] = [CoreView::Original,CoreView::K6Compact,CoreView::K8Compact,CoreView::Fp8Compact];

    #[test]
    fn pmul_all_views_precede_legacy_detection_and_require_real_headers() -> Result<()> {
        use super::super::{CheckpointFormat, Exlr8Codec, identity::CheckpointIdentity};
        let root = pmul_mc(true, |_,_| {})?;
        assert!(crate::plan::exlr8::recognizes(root.path())?);
        assert_eq!(CheckpointFormat::detect(root.path())?, CheckpointFormat::HfIndexed);
        for mode in ALL_VIEWS {
            let view = CheckpointView::select(root.path(), mode)?;
            assert_eq!(view.hybrid_codec(), Some(Exlr8Codec::Pmul1xF16K1p5));
            assert!(!view.is_legacy_exlr8()?);
            assert_eq!(CheckpointFormat::detect_view(&view)?, CheckpointFormat::HfIndexed);
            assert_eq!(view.index_name(), mode.files()[0]);
            assert!(CheckpointIdentity::from_view(&view, Some("up1")).is_err());
            assert!(format!("{:#}", view.pmul1x_catalog().unwrap_err()).contains("layer 1"));
        }
        Ok(())
    }

    #[test]
    fn pmul_all_views_require_typed_width_and_reject_conflicting_generic_bits() -> Result<()> {
        use serde_json::{Value, json};
        for (generic, typed, valid) in [
            (Some(json!(1.5)), Some(json!(1.5)), true),
            (Some(json!(2)), Some(json!(1.5)), false),
            (Some(Value::Null), Some(json!(1.5)), false),
            (Some(json!("1.5")), Some(json!(1.5)), false),
            (Some(json!(1.5)), None, false),
            (None, Some(json!(2)), false),
        ] {
            let dir = pmul_mc(true, |cfg, _| {
                for path in ["/quantization_config", "/text_config/quantization_config"] {
                    if let Some(q) = cfg.pointer_mut(path) {
                        if let Some(bits) = &generic { q["bits"] = bits.clone(); }
                        let routed = q["routed_experts"].as_object_mut().unwrap();
                        routed.remove("bits");
                        if let Some(bits) = &typed { routed.insert("bits".into(), bits.clone()); }
                    }
                }
            })?;
            for mode in ALL_VIEWS {
                assert_eq!(CheckpointView::select(dir.path(), mode).is_ok(), valid,
                           "{mode} generic {generic:?}, routed {typed:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn pmul_all_views_reject_cross_codec_incomplete_or_stale_selections() -> Result<()> {
        let missing_feature = pmul_mc(false, |_, _| {})?;
        let wrong = pmul_mc(true, |c, _| {
            if let Some(q) = c.pointer_mut("/quantization_config") {
                q["routed_experts"]["codebook"] = "mcg".into();
            }
            if let Some(q) = c.pointer_mut("/text_config/quantization_config") {
                q["routed_experts"]["codebook"] = "e4m3".into();
            }
        })?;
        let stale = pmul_mc(true, |_, weights| {
            weights.insert("language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis".into(), "retired.safetensors".into());
        })?;
        let missing_declaration = pmul_mc(true, |c,_| {
            c.as_object_mut().unwrap().remove("quantization_config");
            c["text_config"].as_object_mut().unwrap().remove("quantization_config");
        })?;
        let wrong_text_model_type = pmul_mc(true, |c, _| {
            c["text_config"]["model_type"] = "qwen3_5".into();
        })?;
        let missing_text_model_type = pmul_mc(true, |c, _| {
            c["text_config"].as_object_mut().unwrap().remove("model_type");
        })?;
        for dir in [&missing_feature, &wrong, &stale, &missing_declaration] {
            assert!(super::super::CheckpointFormat::detect(dir.path()).is_err());
            for mode in ALL_VIEWS { assert!(CheckpointView::select(dir.path(), mode).is_err(), "{mode}"); }
        }
        for (label, dir) in [
            ("wrong text_config.model_type", &wrong_text_model_type),
            ("missing text_config.model_type", &missing_text_model_type),
        ] {
            assert!(super::super::CheckpointFormat::detect(dir.path()).is_err(), "{label}");
            for mode in ALL_VIEWS {
                let err = CheckpointView::select(dir.path(), mode).unwrap_err();
                assert!(
                    err.to_string().contains("text_config.model_type=kimi_linear"),
                    "{label} {mode}: {err:#}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn required_features_must_be_supported() -> Result<()> {
        let dir = copy_fixture();
        let path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        manifest["required_features"] = serde_json::json!([]);
        std::fs::write(&path, manifest.to_string())?;
        CheckpointView::select(dir.path(), CoreView::Original)?;

        manifest["required_features"] = serde_json::json!(["example-weight-layout"]);
        std::fs::write(&path, manifest.to_string())?;
        let error = CheckpointView::select(dir.path(), CoreView::Original).unwrap_err();
        assert_eq!(error.to_string(),
            "checkpoint requires MC feature example-weight-layout; this engine doesn't support it");

        manifest["required_features"] = serde_json::json!(["exl3-codebook-fitq"]);
        std::fs::write(&path, manifest.to_string())?;
        for mode in ALL_VIEWS {
            let error = CheckpointView::select(dir.path(), mode).unwrap_err();
            assert!(error.to_string().contains("requires MC feature exl3-codebook-fitq"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn mc_fitq_without_required_feature_is_refused() -> Result<()> {
        for (field, key, value) in [
            ("config", "quantization_config", serde_json::json!({"codebook":"fitq"})),
            ("config", "text_config", serde_json::json!({"quantization_config":{"fitq_format":3}})),
            ("quantize", "codebook", serde_json::json!("fitq")),
            ("index", "weight_map", serde_json::json!({"layer.fitq_srow":"model.safetensors"})),
        ] {
            let dir = copy_fixture();
            let path = dir.path().join(MC_MANIFEST);
            let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            let shared = manifest["shared_inventory_sha256"].as_str().unwrap().to_owned();
            let variant = manifest["variants"].as_array_mut().unwrap().iter_mut()
                .find(|v| v["name"] == "k6-compact").unwrap();
            let name = variant[field].as_str().unwrap().to_owned();
            let file = dir.path().join(&name);
            let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
            doc[key] = value;
            let bytes = serde_json::to_vec(&doc)?;
            std::fs::write(file, &bytes)?;
            variant["metadata_sha256"][&name] = format!("{:x}", Sha256::digest(&bytes)).into();
            let parsed: Variant = serde_json::from_value(variant.clone())?;
            variant["fingerprint"] = parsed.expected_fingerprint(&shared).into();
            std::fs::write(path, serde_json::to_vec(&manifest)?)?;
            let error = CheckpointView::select(dir.path(), CoreView::K6Compact).unwrap_err();
            assert!(error.to_string().contains("EXL3 FITQ"), "{name}: {error:#}");
        }
        Ok(())
    }

    #[test]
    fn unknown_manifest_fields_do_not_relax_known_field_validation() -> Result<()> {
        let dir = copy_fixture();
        let path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        manifest["perf_hints"] = serde_json::json!({});
        for (field, value, expected) in [
            ("fingerprint", "bad-sha256", "fingerprint mismatch"),
            ("config", "../config.json", "noncanonical metadata filenames"),
            ("name", "k5-compact", "unknown CORE_VIEW"),
        ] {
            let mut invalid = manifest.clone();
            invalid["variants"][0][field] = value.into();
            std::fs::write(&path, invalid.to_string())?;
            let error = CheckpointView::select(dir.path(), CoreView::Original).unwrap_err();
            assert!(error.to_string().contains(expected), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn missing_view_plain_checkpoint_and_fp8_origin_refusal() -> Result<()> {
        let dir = copy_fixture();
        let path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        manifest["variants"].as_array_mut().unwrap().retain(|v| v["name"] != "k8-compact");
        std::fs::write(&path, manifest.to_string())?;
        assert!(CheckpointView::select(dir.path(), CoreView::K8Compact).unwrap_err().to_string().contains("absent"));
        manifest["original_core_dtype"] = "F8_E4M3".into();
        std::fs::write(&path, manifest.to_string())?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original).unwrap_err().to_string().contains("FP8-origin"));
        std::fs::remove_file(path)?;
        CheckpointView::select(dir.path(), CoreView::Original)?;
        assert!(CheckpointView::select(dir.path(), CoreView::K6Compact).is_err());
        Ok(())
    }
    #[test]
    fn fp8_selection_uses_exact_original_ids_without_opening_alternate_metadata() -> Result<()> {
        let dir = copy_fixture();
        let original = CheckpointView::select(dir.path(), CoreView::Original)?;
        let expected = Manifest::read(dir.path())?.unwrap().0.select(CoreView::Original)?.core_tensors.clone();
        for mode in [CoreView::K6Compact, CoreView::K8Compact] {
            for file in mode.files() { std::fs::remove_file(dir.path().join(file))?; }
        }
        let selected = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
        assert_eq!(selected.fp8_tensors(), expected);
        assert_eq!(selected.index_path(), original.index_path());
        assert_ne!(selected.fingerprint(), original.fingerprint());
        for name in selected.weight_map().unwrap().keys() {
            assert_eq!(selected.converts_to_fp8(name), expected.contains(name), "{name}");
        }
        std::fs::remove_file(dir.path().join(MC_MANIFEST))?;
        assert!(CheckpointView::select(dir.path(), CoreView::Fp8Compact).unwrap_err().to_string()
            .contains("requires cuteafd-mc.json"));
        Ok(())
    }
    #[test]
    fn restored_mtp_conversion_follows_family_executor_qualification() -> Result<()> {
        use crate::plan::testing::{t, write_mc_snapshot};
        for (architecture, model_type, prefix, layers, mtp, nested) in [
            ("GlmMoeDsaForCausalLM", "glm_moe_dsa", "model.layers.", 78, 1, false),
            ("Glm5NextForConditionalGeneration", "glm5_next_text", "model.language_model.layers.", 45, 1, true),
            ("Step5ForConditionalGeneration", "step5", "model.layers.", 92, 3, true),
        ] {
            let text = serde_json::json!({"model_type":model_type,
                "num_hidden_layers":layers, "num_nextn_predict_layers":mtp});
            let config = if nested { serde_json::json!({"architectures":[architecture], "text_config":text}) }
                else { let mut config = text; config["architectures"] = serde_json::json!([architecture]); config };
            let target = format!("{prefix}{}.self_attn.q_proj.weight", layers - 1);
            let first_mtp = format!("{prefix}{layers}.eh_proj.weight");
            let last_mtp = format!("{prefix}{}.transformer.shared_head.output.weight", layers + mtp - 1);
            let outside_mtp = format!("{prefix}{}.unknown_proj.weight", layers + mtp);
            let mut names = vec!["lm_head.weight".to_owned(), target.clone(),
                first_mtp.clone(), last_mtp.clone(), outside_mtp.clone()];
            names.sort();
            names.dedup();
            let shapes = names.iter().map(|name| (name.clone(), vec![128,128])).collect();
            let tensors = names.iter().map(|name| t(name, "BF16", &[128,128])).collect::<Vec<_>>();
            let dir = tempfile::tempdir()?;
            write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
            // View selection must remain metadata-only, including its MTP policy.
            for entry in std::fs::read_dir(dir.path())? {
                let path = entry?.path();
                if path.extension().is_some_and(|extension| extension == "safetensors") {
                    std::fs::remove_file(path)?;
                }
            }
            for mode in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact] {
                assert!(CheckpointView::select(dir.path(), mode)?.fp8_tensors().is_empty());
            }
            let selected = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
            let qualified = model_type == "step5";
            let expected = names.into_iter().filter(|name| qualified || (name != &first_mtp && name != &last_mtp)).collect::<Vec<_>>();
            assert_eq!(selected.fp8_tensors(), expected, "{model_type}");
            assert_eq!(selected.converts_to_fp8(&first_mtp), qualified);
            assert_eq!(selected.converts_to_fp8(&last_mtp), qualified);
            // This is an exact declared stage range, not a broad unknown-role filter.
            assert!(selected.converts_to_fp8(&outside_mtp));
            let checkpoint = crate::plan::Checkpoint { view: Some(selected), snapshot: dir.path().into(),
                config, quantize_config: None, weight_map: BTreeMap::new(), tensors: Vec::new(),
                missing_shards: Vec::new(), shard_bytes: 0 };
            let error = checkpoint.validate_fp8_roles(model_type, |_| crate::formats::native_attention::Fp8Role::exact("unknown", false))
                .unwrap_err().to_string();
            assert!(error.contains("cannot execute block FP8"));
        }
        Ok(())
    }
    #[test]
    #[ignore = "installed repaired Step MC selection receipt, metadata-only"]
    fn installed_step_fp8_selection_matches_served_qualification_inventory() -> Result<()> {
        let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").context("installed HF home required")?;
        let snapshot = Path::new(&home).join("hub/models--wrldsuksgo2mars--Step-5-Preview-EXL3-K4-MC/snapshots/aedda90d25bd02bb6520bcaf88e06e6c9bc932c4");
        let selected = CheckpointView::select(&snapshot, CoreView::Fp8Compact)?;
        let original = Manifest::read(&snapshot)?.unwrap().0.select(CoreView::Original)?.core_tensors.clone();
        assert_eq!(selected.fp8_tensors(), original);
        assert_eq!(selected.fp8_tensors().len(), 672);
        let mut bytes = selected.fp8_tensors().join("\n"); bytes.push('\n');
        assert_eq!(format!("{:x}", Sha256::digest(bytes.as_bytes())),
            "b58637d2336ff20d7a6e7daf1758e33296007f7d60776c9ebf2504fa42b6a94a");
        let mtp = selected.fp8_tensors().iter().filter(|name| crate::plan::names::indexed(name,"model.layers.")
            .is_some_and(|(layer,_)| (92..95).contains(&layer))).collect::<Vec<_>>();
        assert_eq!(mtp.len(), 27);
        assert!(selected.fp8_tensors().iter().all(|name| !name.contains(".experts.")));
        println!("served_step_fp8_inventory count=672 mtp=27 sha256=b58637d2336ff20d7a6e7daf1758e33296007f7d60776c9ebf2504fa42b6a94a");
        Ok(())
    }

    #[test]
    fn selected_bytes_are_authenticated_and_immutable() -> Result<()> {
        let dir = copy_fixture();
        let selected = CheckpointView::select(dir.path(), CoreView::K8Compact)?;
        std::fs::write(dir.path().join("config.k8.json"), "{}")?;
        assert!(CheckpointView::select(dir.path(), CoreView::K8Compact).unwrap_err().to_string().contains("digest"));
        assert_eq!(selected.config()?["model_type"], "kimi_k3");
        assert!(selected.check_metadata_bytes("config.k8.json", b"{}").is_err());
        Ok(())
    }

    #[test]
    fn only_mc_checkpoints_declare_a_core_view() -> Result<()> {
        let root = fixture();
        for view in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            let selected = CheckpointView::select(&root, view)?;
            assert_eq!(selected.declared_view(), Some(view));
            assert_eq!(selected.fp8_recipe().is_some(), view == CoreView::Fp8Compact);
        }
        // A plain checkpoint (no cuteafd-mc.json) has only its own core: no view, no recipe.
        let plain = tempfile::tempdir()?;
        crate::plan::testing::write_snapshot(plain.path(), &crate::plan::testing::kimi_k3_config(),
            &crate::plan::testing::kimi_k3_tensors(false), None);
        let selected = CheckpointView::select(plain.path(), CoreView::Original)?;
        assert!(!selected.is_mc());
        assert_eq!((selected.declared_view(), selected.fp8_recipe()), (None, None));
        assert!(CheckpointView::select(plain.path(), CoreView::K6Compact).is_err());
        Ok(())
    }

}

