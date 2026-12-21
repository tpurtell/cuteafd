//! Fidelity bars follow routed-expert precision, not dense/head storage.
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::checkpoint::Exlr8Codec};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unknown routed-expert quantization format: {0}")]
    UnknownFormat(String),
    #[error("invalid routed-expert precision metadata: {0}")]
    Invalid(String),
    #[error("cannot read checkpoint precision metadata: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid checkpoint precision JSON: {0}")]
    Json(#[from] serde_json::Error),
}
type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Tier {
    Strict,
    Mid,
    MidLow,
    Low,
}
impl Tier {
    pub fn bars(self) -> (f64, f64) {
        match self {
            Self::Strict => (0.95, 0.03),
            Self::Mid => (0.93, 0.05),
            Self::MidLow => (0.93, 0.06),
            Self::Low => (0.90, 0.08),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Mid => "4 to <6 bpw",
            Self::MidLow => "3 to <4 bpw",
            Self::Low => "<3 bpw",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct Precision {
    pub expert_bpw: f64,
    pub format: String,
    pub tier: Tier,
    pub tier_top1_min: f64,
    pub tier_kl_max: f64,
    pub reference_root_format: bool,
    pub source: String,
}
impl Serialize for Precision {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}
impl<'de> Deserialize<'de> for Precision {
    /// Runs recorded while `Mid` covered 3 to <6 bpw read as the tier 3 to <4 bpw
    /// has now, so they can be shown, published and compared without a rerun.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let mut p = Self::deserialize(deserializer)?;
        if p.tier == Tier::Mid && (p.tier_top1_min, p.tier_kl_max) == Tier::Mid.bars()
            && !p.reference_root_format && (3.0..4.0).contains(&p.expert_bpw) {
            p.tier = Tier::MidLow;
            (p.tier_top1_min, p.tier_kl_max) = p.tier.bars();
        }
        Ok(p)
    }
}
impl Precision {
    pub fn new(bpw: f64, format: &str, reference_root_format: bool, source: &str) -> Result<Self> {
        if !bpw.is_finite() || bpw <= 0.0 || bpw > 64.0 {
            return Err(Error::Invalid(format!("invalid bpw {bpw}")));
        }
        let tier = if reference_root_format || bpw >= 6.0 {
            Tier::Strict
        } else if bpw >= 4.0 {
            Tier::Mid
        } else if bpw >= 3.0 {
            Tier::MidLow
        } else {
            Tier::Low
        };
        let (tier_top1_min, tier_kl_max) = tier.bars();
        Ok(Self {
            expert_bpw: bpw,
            format: format.into(),
            tier,
            tier_top1_min,
            tier_kl_max,
            reference_root_format,
            source: source.into(),
        })
    }
    pub fn validate(&self) -> Result<()> {
        let expected = Self::new(
            self.expert_bpw,
            &self.format,
            self.reference_root_format,
            &self.source,
        )?;
        if self.tier != expected.tier
            || self.tier_top1_min != expected.tier_top1_min
            || self.tier_kl_max != expected.tier_kl_max
        {
            return Err(Error::Invalid(
                "tier disagrees with bpw/reference-root identity".into(),
            ));
        }
        Ok(())
    }
    pub fn bpw_text(&self) -> String {
        if self.expert_bpw.fract() == 0.0 {
            format!("{:.1}", self.expert_bpw)
        } else {
            format!("{:.4}", self.expert_bpw)
                .trim_end_matches('0')
                .to_owned()
        }
    }
    pub fn label(&self) -> String {
        let bpw = self.bpw_text();
        if self.reference_root_format {
            format!("{bpw} bpw, reference-root format -> strict tier")
        } else {
            format!("tier: {} experts ({bpw} bpw)", self.tier.name())
        }
    }
}

fn number(v: &Value) -> Result<f64> {
    if let Some(n) = v.as_f64() {
        return Ok(n);
    }
    if let Some(s) = v.as_str() {
        let parse = |s: &str| {
            s.parse::<f64>()
                .map_err(|_| Error::Invalid(format!("invalid bpw {v}")))
        };
        return if let Some((a, b)) = s.split_once('/') {
            Ok(parse(a)? / parse(b)?)
        } else {
            parse(s)
        };
    }
    Err(Error::Invalid(format!("invalid bpw {v}")))
}

fn target_bpw(v: &Value, values: &mut Vec<f64>) -> Result<()> {
    match v {
        Value::Object(map) => {
            for (key, value) in map {
                // Draft/head precision must not choose the target routed-expert tier.
                if matches!(
                    key.as_str(),
                    "mtp" | "draft" | "head" | "non_routed_quantization"
                ) {
                    continue;
                }
                if key == "target_bpw" {
                    values.push(number(value)?);
                } else {
                    target_bpw(value, values)?;
                }
            }
        }
        Value::Array(a) => {
            for value in a {
                target_bpw(value, values)?;
            }
        }
        _ => (),
    }
    Ok(())
}

/// Parameter-weighted routed-backbone bpw from `tensor_storage` (streaming, no full DOM) or
/// safetensors headers, cross-checking the checkpoint's declared rate.
fn exl3_routed_bpw(snapshot: &Path, config: &Value, declared: f64) -> Result<(f64, String)> {
    let text_config = config.get("text_config").unwrap_or(config);
    let backbone_layers = text_config
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Invalid("EXL3 num_hidden_layers missing".into()))?;

    for file in ["quantization_config.json", "quantize_config.json"] {
        let path = snapshot.join(file);
        if path.is_file() {
            if let Some(bpw) =
                exl3_routed_bpw_from_storage_map(&path, file, backbone_layers, declared)?
            {
                return Ok((
                    bpw,
                    format!("{file}: tensor_storage routed backbone experts"),
                ));
            }
        }
    }

    let bpw = exl3_routed_bpw_from_headers(snapshot, backbone_layers)?;
    Ok((bpw, "safetensors headers: routed backbone experts".into()))
}

fn exl3_routed_bpw_from_storage_map(
    path: &Path,
    file: &str,
    backbone_layers: usize,
    declared: f64,
) -> Result<Option<f64>> {
    use cuteafd_loader_io::formats::{
        exl3_contract::{mtp, routed},
        exl3_storage::declared_exl3_rate,
    };
    use serde::de::{Error as _, IgnoredAny, MapAccess, Visitor};

    #[derive(Deserialize)]
    struct StoredTensorShape {
        shape: Vec<usize>,
    }
    #[derive(Deserialize)]
    struct RoutedEntry {
        #[serde(default)]
        quant_format: Option<Value>,
        #[serde(default)]
        bits_per_weight: Option<Value>,
        #[serde(default)]
        stored_tensors: Option<std::collections::HashMap<String, StoredTensorShape>>,
    }
    struct StorageStats {
        total_tiles: u128,
        total_width_tiles: u128,
    }
    struct StorageSeed {
        file: String,
        backbone_layers: usize,
    }
    impl<'de> serde::de::DeserializeSeed<'de> for StorageSeed {
        type Value = StorageStats;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            struct StorageVisitor {
                file: String,
                backbone_layers: usize,
            }
            impl<'de> Visitor<'de> for StorageVisitor {
                type Value = StorageStats;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("EXL3 tensor_storage object")
                }
                fn visit_map<M: MapAccess<'de>>(
                    self,
                    mut map: M,
                ) -> std::result::Result<StorageStats, M::Error> {
                    let mut total_tiles = 0u128;
                    let mut total_width_tiles = 0u128;
                    let mut seen = std::collections::HashSet::new();
                    while let Some(name) = map.next_key::<String>()? {
                        if !routed(&name) || mtp(&name, self.backbone_layers) {
                            let _: IgnoredAny = map.next_value()?;
                            continue;
                        }
                        if !seen.insert(name.clone()) {
                            return Err(M::Error::custom(format!(
                                "{}: duplicate tensor_storage module {name}",
                                self.file
                            )));
                        }
                        let entry: RoutedEntry = map.next_value()?;
                        if let Some(format) = &entry.quant_format {
                            if format != "exl3" {
                                return Err(M::Error::custom(format!(
                                    "{}: {name} quant_format {format} (expected exl3)",
                                    self.file
                                )));
                            }
                        }
                        let trellis_name = format!("{name}.trellis");
                        let trellis = entry
                            .stored_tensors
                            .as_ref()
                            .and_then(|tensors| tensors.get(&trellis_name));
                        let Some(trellis) = trellis else {
                            if entry.quant_format.is_some() {
                                return Err(M::Error::custom(format!(
                                    "{}: {name} missing {trellis_name}",
                                    self.file
                                )));
                            }
                            continue;
                        };
                        let [k16, n16, w] = trellis.shape.as_slice() else {
                            return Err(M::Error::custom(format!(
                                "{}: {trellis_name} invalid trellis shape {:?}",
                                self.file, trellis.shape
                            )));
                        };
                        if *k16 == 0 || *n16 == 0 || !(16..=128).contains(w) || *w % 8 != 0 {
                            return Err(M::Error::custom(format!(
                                "{}: {trellis_name} unsupported trellis shape {:?}",
                                self.file, trellis.shape
                            )));
                        }
                        let expected_bpw = (*w as f64) / 16.0;
                        if entry
                            .bits_per_weight
                            .as_ref()
                            .and_then(Value::as_f64)
                            != Some(expected_bpw)
                        {
                            return Err(M::Error::custom(format!(
                                "{}: {name} bits_per_weight {} disagrees with trellis width {w}",
                                self.file,
                                entry.bits_per_weight.as_ref().unwrap_or(&Value::Null)
                            )));
                        }
                        let tiles = (*k16 as u128)
                            .checked_mul(*n16 as u128)
                            .ok_or_else(|| M::Error::custom("EXL3 parameter count overflow"))?;
                        total_tiles = total_tiles
                            .checked_add(tiles)
                            .ok_or_else(|| M::Error::custom("EXL3 tile sum overflow"))?;
                        total_width_tiles = total_width_tiles
                            .checked_add(
                                tiles
                                    .checked_mul(*w as u128)
                                    .ok_or_else(|| M::Error::custom("EXL3 weighted tile overflow"))?,
                            )
                            .ok_or_else(|| M::Error::custom("EXL3 weighted tile sum overflow"))?;
                    }
                    Ok(StorageStats {
                        total_tiles,
                        total_width_tiles,
                    })
                }
            }
            de.deserialize_map(StorageVisitor {
                file: self.file,
                backbone_layers: self.backbone_layers,
            })
        }
    }
    struct TopLevel {
        rate_fields: serde_json::Map<String, Value>,
        stats: Option<StorageStats>,
    }
    struct TopVisitor {
        file: String,
        backbone_layers: usize,
    }
    impl<'de> Visitor<'de> for TopVisitor {
        type Value = TopLevel;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("EXL3 quantization metadata object")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<TopLevel, M::Error> {
            let mut rate_fields = serde_json::Map::new();
            let mut stats = None;
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "bits" | "avg_bits" => {
                        let value: Value = map.next_value()?;
                        if rate_fields.insert(key.clone(), value).is_some() {
                            return Err(M::Error::custom(format!(
                                "{}: duplicate key {key}",
                                self.file
                            )));
                        }
                    }
                    "tensor_storage" => {
                        if stats.is_some() {
                            return Err(M::Error::custom(format!(
                                "{}: duplicate tensor_storage",
                                self.file
                            )));
                        }
                        stats = Some(map.next_value_seed(StorageSeed {
                            file: self.file.clone(),
                            backbone_layers: self.backbone_layers,
                        })?);
                    }
                    _ => {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
            }
            Ok(TopLevel { rate_fields, stats })
        }
    }

    let reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut de = serde_json::Deserializer::from_reader(reader);
    let top = de
        .deserialize_map(TopVisitor {
            file: file.to_owned(),
            backbone_layers,
        })
        .map_err(|e| Error::Invalid(format!("{file}: {e}")))?;
    de.end()
        .map_err(|e| Error::Invalid(format!("{file}: {e}")))?;
    let manifest_rate = declared_exl3_rate(file, &top.rate_fields).map_err(Error::Invalid)?;
    if manifest_rate != declared {
        return Err(Error::Invalid(format!(
            "{file} bits ({manifest_rate}) disagrees with config.json ({declared})"
        )));
    }
    let Some(stats) = top.stats else {
        return Ok(None);
    };
    if stats.total_tiles == 0 {
        return Err(Error::Invalid(format!(
            "{file}: tensor_storage contains no routed backbone EXL3 modules"
        )));
    }
    Ok(Some(
        (stats.total_width_tiles as f64) / (16.0 * (stats.total_tiles as f64)),
    ))
}

fn exl3_routed_bpw_from_headers(snapshot: &Path, backbone_layers: usize) -> Result<f64> {
    use cuteafd_loader_io::formats::exl3_contract::{mtp, routed};

    let index_path = snapshot.join("model.safetensors.index.json");
    let (shards, expected_tensors): (Vec<String>, Option<std::collections::HashSet<String>>) =
        if index_path.is_file() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: std::collections::BTreeMap<String, String>,
            }
            let index: Index = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            let mut shards = std::collections::BTreeSet::new();
            let mut expected = std::collections::HashSet::new();
            for (name, shard) in index.weight_map {
                let Some(stem) = name.strip_suffix(".trellis") else {
                    continue;
                };
                if !routed(stem) || mtp(stem, backbone_layers) {
                    continue;
                }
                if shard.is_empty() || shard.contains('/') || shard.contains('\\') || shard == ".."
                {
                    return Err(Error::Invalid(format!(
                        "invalid EXL3 shard filename {shard:?}"
                    )));
                }
                shards.insert(shard);
                expected.insert(name);
            }
            (shards.into_iter().collect(), Some(expected))
        } else if snapshot.join("model.safetensors").is_file() {
            (vec!["model.safetensors".into()], None)
        } else {
            return Err(Error::Invalid(
                "EXL3 avg_bits requires tensor_storage or safetensors headers to compute \
                 routed-expert bpw"
                    .into(),
            ));
        };

    let mut total_tiles = 0u128;
    let mut total_width_tiles = 0u128;
    let mut seen = std::collections::HashSet::new();
    for shard in shards {
        let headers = cuteafd_loader_io::read_safetensors_metadata(&snapshot.join(&shard))
            .map_err(|e| Error::Invalid(format!("{shard}: {e:#}")))?;
        for header in headers {
            let Some(stem) = header.name.strip_suffix(".trellis") else {
                continue;
            };
            if !routed(stem) || mtp(stem, backbone_layers) {
                continue;
            }
            if !seen.insert(header.name.clone()) {
                return Err(Error::Invalid(format!(
                    "duplicate EXL3 trellis header {}",
                    header.name
                )));
            }
            if header.dtype != cuteafd_core::DType::I16 {
                return Err(Error::Invalid(format!(
                    "{}: expected I16 trellis, found {:?}",
                    header.name, header.dtype
                )));
            }
            let [k16, n16, w] = header.shape.as_slice() else {
                return Err(Error::Invalid(format!(
                    "{}: invalid trellis shape {:?}",
                    header.name, header.shape
                )));
            };
            if *k16 == 0 || *n16 == 0 || !(16..=128).contains(w) || *w % 8 != 0 {
                return Err(Error::Invalid(format!(
                    "{}: unsupported trellis shape {:?}",
                    header.name, header.shape
                )));
            }
            let tiles = (*k16 as u128)
                .checked_mul(*n16 as u128)
                .ok_or_else(|| Error::Invalid("EXL3 parameter count overflow".into()))?;
            total_tiles = total_tiles
                .checked_add(tiles)
                .ok_or_else(|| Error::Invalid("EXL3 tile sum overflow".into()))?;
            total_width_tiles = total_width_tiles
                .checked_add(
                    tiles
                        .checked_mul(*w as u128)
                        .ok_or_else(|| Error::Invalid("EXL3 weighted tile overflow".into()))?,
                )
                .ok_or_else(|| Error::Invalid("EXL3 weighted tile sum overflow".into()))?;
        }
    }
    if let Some(expected) = expected_tensors {
        if let Some(missing) = expected.difference(&seen).next() {
            return Err(Error::Invalid(format!(
                "indexed EXL3 trellis tensor {missing} missing from shard headers"
            )));
        }
    }
    if total_tiles == 0 {
        return Err(Error::Invalid(
            "safetensors headers contain no routed backbone EXL3 modules".into(),
        ));
    }
    Ok((total_width_tiles as f64) / (16.0 * (total_tiles as f64)))
}

/// Parameter-weighted routed-backbone bpw streamed from `fitq_manifest.json`.
/// Excludes MTP/draft layers, dense core, LM head, signs, and exact tensors.
fn fitq_routed_bpw(snapshot: &Path, config: &Value) -> Result<(f64, String)> {
    use cuteafd_loader_io::formats::{
        exl3_contract::{mtp, routed},
        fitq2::{
            check_slice, fitq2_code_tile_bytes, FITQ2_PLAIN8_TILE_BYTES, MANIFEST,
        },
    };
    use serde::de::{Error as _, IgnoredAny, MapAccess, Visitor};

    let text_config = config.get("text_config").unwrap_or(config);
    let backbone_layers = text_config
        .get("num_hidden_layers")
        .or_else(|| text_config.get("n_layers"))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Invalid("FITQ 2.0 num_hidden_layers / n_layers missing".into()))?;

    #[derive(Deserialize)]
    struct FitqTensorEntry {
        kind: String,
        shape: Vec<usize>,
        layer: i64,
        #[serde(default)]
        code: Option<String>,
    }

    struct MetaCheck {
        has_partial: bool,
        partial_null: bool,
        trim_null: bool,
        features_ok: bool,
    }
    struct MetaVisitor;
    impl<'de> Visitor<'de> for MetaVisitor {
        type Value = MetaCheck;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("FITQ 2.0 manifest meta object")
        }
        fn visit_map<M: MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<MetaCheck, M::Error> {
            let mut has_partial = false;
            let mut partial_null = false;
            let mut trim_null = true;
            let mut features_ok = true;
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(M::Error::custom(format!(
                        "{MANIFEST}: duplicate meta key {key}"
                    )));
                }
                match key.as_str() {
                    "partial" => {
                        let v: Value = map.next_value()?;
                        has_partial = true;
                        partial_null = v.is_null();
                    }
                    "trim" => {
                        let v: Value = map.next_value()?;
                        trim_null = v.is_null();
                    }
                    "required_features" => {
                        let v: Value = map.next_value()?;
                        features_ok = v.as_array().is_some_and(Vec::is_empty);
                    }
                    _ => {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
            }
            Ok(MetaCheck {
                has_partial,
                partial_null,
                trim_null,
                features_ok,
            })
        }
    }
    struct MetaSeed;
    impl<'de> serde::de::DeserializeSeed<'de> for MetaSeed {
        type Value = MetaCheck;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            de.deserialize_map(MetaVisitor)
        }
    }

    struct RoutedStats {
        total_tiles: u128,
        total_tile_bytes: u128,
    }
    struct TensorsSeed {
        backbone_layers: usize,
    }
    impl<'de> serde::de::DeserializeSeed<'de> for TensorsSeed {
        type Value = RoutedStats;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            struct TensorsVisitor {
                backbone_layers: usize,
            }
            impl<'de> Visitor<'de> for TensorsVisitor {
                type Value = RoutedStats;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("FITQ 2.0 manifest tensors object")
                }
                fn visit_map<M: MapAccess<'de>>(
                    self,
                    mut map: M,
                ) -> std::result::Result<RoutedStats, M::Error> {
                    let mut total_tiles = 0u128;
                    let mut total_tile_bytes = 0u128;
                    let mut seen = std::collections::HashSet::new();
                    while let Some(name) = map.next_key::<String>()? {
                        if !seen.insert(name.clone()) {
                            return Err(M::Error::custom(format!(
                                "{MANIFEST}: duplicate tensor record {name}"
                            )));
                        }
                        if !routed(&name) || mtp(&name, self.backbone_layers) {
                            let _: IgnoredAny = map.next_value()?;
                            continue;
                        }
                        let entry: FitqTensorEntry = map.next_value()?;
                        if entry.layer < 0 || (entry.layer as usize) >= self.backbone_layers {
                            return Err(M::Error::custom(format!(
                                "{MANIFEST}: routed backbone tensor {name} has out-of-range layer {} (backbone_layers={})",
                                entry.layer, self.backbone_layers
                            )));
                        }
                        let [n, k] = entry.shape.as_slice() else {
                            return Err(M::Error::custom(format!(
                                "{MANIFEST}: {name} invalid linear shape {:?}",
                                entry.shape
                            )));
                        };
                        check_slice(*n, *k)
                            .map_err(|e| M::Error::custom(format!("{MANIFEST}: {name}: {e}")))?;
                        let tile_bytes = match entry.kind.as_str() {
                            "packed" => {
                                let code = entry.code.as_deref().ok_or_else(|| {
                                    M::Error::custom(format!(
                                        "{MANIFEST}: {name} packed routed tensor missing code"
                                    ))
                                })?;
                                if code == "plain8" {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} packed tensor cannot declare code plain8"
                                    )));
                                }
                                fitq2_code_tile_bytes(code).ok_or_else(|| {
                                    M::Error::custom(format!(
                                        "{MANIFEST}: {name} unsupported FITQ 2.0 code {code}"
                                    ))
                                })?
                            }
                            "plain8" => {
                                if entry.code.is_some() {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} plain8 tensor cannot declare packed code"
                                    )));
                                }
                                FITQ2_PLAIN8_TILE_BYTES
                            }
                            other => {
                                return Err(M::Error::custom(format!(
                                    "{MANIFEST}: {name} unsupported routed tensor kind {other}"
                                )));
                            }
                        };
                        let tiles = ((*n / 16) as u128)
                            .checked_mul((*k / 16) as u128)
                            .ok_or_else(|| M::Error::custom("FITQ 2.0 tile count overflow"))?;
                        total_tiles = total_tiles
                            .checked_add(tiles)
                            .ok_or_else(|| M::Error::custom("FITQ 2.0 tile sum overflow"))?;
                        total_tile_bytes = total_tile_bytes
                            .checked_add(
                                tiles
                                    .checked_mul(tile_bytes as u128)
                                    .ok_or_else(|| {
                                        M::Error::custom("FITQ 2.0 weighted tile overflow")
                                    })?,
                            )
                            .ok_or_else(|| {
                                M::Error::custom("FITQ 2.0 weighted tile sum overflow")
                            })?;
                    }
                    Ok(RoutedStats {
                        total_tiles,
                        total_tile_bytes,
                    })
                }
            }
            de.deserialize_map(TensorsVisitor {
                backbone_layers: self.backbone_layers,
            })
        }
    }

    struct FitqTop {
        format: Option<String>,
        version: Option<u64>,
        tile_order: Option<String>,
        meta: Option<MetaCheck>,
        stats: Option<RoutedStats>,
    }
    struct TopVisitor {
        backbone_layers: usize,
    }
    impl<'de> Visitor<'de> for TopVisitor {
        type Value = FitqTop;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("FITQ 2.0 manifest object")
        }
        fn visit_map<M: MapAccess<'de>>(
            self,
            mut map: M,
        ) -> std::result::Result<FitqTop, M::Error> {
            let mut format = None;
            let mut version = None;
            let mut tile_order = None;
            let mut meta = None;
            let mut stats = None;
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if !seen.insert(key.clone()) {
                    return Err(M::Error::custom(format!(
                        "{MANIFEST}: duplicate top-level key {key}"
                    )));
                }
                match key.as_str() {
                    "format" => format = Some(map.next_value()?),
                    "version" => version = Some(map.next_value()?),
                    "tile_order" => tile_order = Some(map.next_value()?),
                    "meta" => meta = Some(map.next_value_seed(MetaSeed)?),
                    "tensors" => {
                        stats = Some(map.next_value_seed(TensorsSeed {
                            backbone_layers: self.backbone_layers,
                        })?);
                    }
                    _ => {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
            }
            Ok(FitqTop {
                format,
                version,
                tile_order,
                meta,
                stats,
            })
        }
    }

    let path = snapshot.join(MANIFEST);
    let file = std::fs::File::open(&path).map_err(|e| {
        Error::Invalid(format!(
            "FITQ 2.0 routed-expert bpw requires readable {MANIFEST} at {}: {e}",
            path.display()
        ))
    })?;
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    let top = de
        .deserialize_map(TopVisitor { backbone_layers })
        .map_err(|e| Error::Invalid(format!("{MANIFEST}: {e}")))?;
    de.end()
        .map_err(|e| Error::Invalid(format!("{MANIFEST}: {e}")))?;

    if top.format.as_deref() != Some("FITQ")
        || top.version != Some(2)
        || top.tile_order.as_deref() != Some("input_major")
    {
        return Err(Error::Invalid(format!(
            "{MANIFEST}: expected format=FITQ, version=2, tile_order=input_major"
        )));
    }
    let meta = top
        .meta
        .ok_or_else(|| Error::Invalid(format!("{MANIFEST}: missing meta object")))?;
    if !meta.has_partial || !meta.partial_null || !meta.trim_null {
        return Err(Error::Invalid(format!(
            "{MANIFEST}: partial or trimmed FITQ checkpoint"
        )));
    }
    if !meta.features_ok {
        return Err(Error::Invalid(format!(
            "{MANIFEST}: unsupported meta.required_features"
        )));
    }
    let stats = top
        .stats
        .ok_or_else(|| Error::Invalid(format!("{MANIFEST}: missing tensors object")))?;
    if stats.total_tiles == 0 {
        return Err(Error::Invalid(format!(
            "{MANIFEST}: contains no routed backbone FITQ 2.0 experts"
        )));
    }
    // Each 16x16 tile has 256 weights = 32 bytes per bit-per-weight.
    let bpw = (stats.total_tile_bytes as f64) / (32.0 * (stats.total_tiles as f64));
    Ok((bpw, format!("{MANIFEST}: routed backbone experts")))
}

#[cfg(test)]
fn config_precision(config: &Value) -> Result<Precision> {
    config_precision_in(config, None)
}

fn config_precision_in(config: &Value, snapshot: Option<&Path>) -> Result<Precision> {
    let q = config
        .get("text_config")
        .and_then(|t| t.get("quantization_config"))
        .filter(|q| !q.is_null())
        .or_else(|| config.get("quantization_config").filter(|q| !q.is_null()));
    let Some(q) = q else {
        return Precision::new(16.0, "bf16", false, "config.json: unquantized");
    };
    let method = q["quant_method"]
        .as_str()
        .or_else(|| q["format"].as_str())
        .or_else(|| q["method"].as_str())
        .unwrap_or(if q["quant_algo"] == "NVFP4" {
            "modelopt"
        } else {
            "unspecified"
        })
        .to_ascii_lowercase();
    if let Some(algo) = q["quant_algo"].as_str() {
        if !matches!(algo, "NVFP4" | "FP8" | "MIXED_PRECISION") {
            return Err(Error::UnknownFormat(format!("{method}: quant_algo {algo}")));
        }
    }
    if let Some(algo) = q["moe_quant_algo"].as_str() {
        if !matches!(algo, "NVFP4" | "FP8") {
            return Err(Error::UnknownFormat(format!(
                "{method}: moe_quant_algo {algo}"
            )));
        }
    }
    for key in ["store_dtype", "expert_dtype"] {
        if let Some(dtype) = q[key].as_str() {
            if !matches!(
                dtype,
                "mxfp4" | "fp4" | "fp8" | "mxfp8" | "float8_e4m3fn" | "float8_e4m3fnuz"
            ) {
                return Err(Error::UnknownFormat(format!("{method}: {key} {dtype}")));
            }
        }
    }
    let mut source = "config.json: quantization_config routed experts".to_owned();
    let (bpw, format) = match method.as_str() {
        "exl3" => {
            let mut targets = Vec::new();
            target_bpw(&q["meta"], &mut targets)?;
            if let Some(first) = targets.first().copied() {
                if targets
                    .iter()
                    .any(|v| !v.is_finite() || (v - first).abs() > 1e-9)
                {
                    return Err(Error::Invalid("conflicting EXL3 target_bpw values".into()));
                }
                (first, "exl3")
            } else {
                let obj = q.as_object().ok_or_else(|| {
                    Error::Invalid("EXL3 quantization_config must be an object".into())
                })?;
                let declared = cuteafd_loader_io::formats::exl3_storage::declared_exl3_rate(
                    "config.json quantization_config",
                    obj,
                )
                .map_err(Error::Invalid)?;
                if obj.contains_key("avg_bits") {
                    let snapshot = snapshot.ok_or_else(|| {
                        Error::Invalid(
                            "EXL3 avg_bits is a model-wide average; routed-expert bpw requires \
                             snapshot tensor_storage or safetensors headers"
                                .into(),
                        )
                    })?;
                    let (routed_bpw, routed_source) = exl3_routed_bpw(snapshot, config, declared)?;
                    source = routed_source;
                    (routed_bpw, "exl3")
                } else {
                    (declared, "exl3")
                }
            }
        }
        "fitq" => {
            cuteafd_loader_io::formats::fitq2::check_config(config)
                .map_err(|e| Error::Invalid(format!("{e:#}")))?;
            let snapshot = snapshot.ok_or_else(|| {
                Error::Invalid(
                    "FITQ 2.0 routed-expert bpw requires snapshot fitq_manifest.json".into(),
                )
            })?;
            let (routed_bpw, routed_source) = fitq_routed_bpw(snapshot, config)?;
            source = routed_source;
            (routed_bpw, "fitq")
        }
        "fp8" | "mxfp8" | "mxfp4" | "modelopt" | "compressed-tensors" => {
            if q["moe_quant_algo"].as_str() == Some("NVFP4")
                || q["quant_algo"].as_str() == Some("NVFP4")
            {
                (4.0, "nvfp4")
            } else if let Some(groups) = q["config_groups"].as_object() {
                let routed = |g: &&Value| {
                    g["targets"].as_array().is_some_and(|a| {
                        a.iter()
                            .any(|t| t.as_str().is_some_and(|s| s.contains("experts")))
                    })
                };
                let mut selected: Vec<_> = groups.values().filter(routed).collect();
                if selected.is_empty() {
                    selected = groups.values().collect();
                }
                // MTP groups are auxiliary; explicit target groups take precedence.
                let layers = config["text_config"]["num_hidden_layers"]
                    .as_u64()
                    .or_else(|| config["num_hidden_layers"].as_u64());
                selected.retain(|g| {
                    !g["targets"].as_array().is_some_and(|a| {
                        !a.is_empty()
                            && a.iter().all(|t| {
                                t.as_str().is_some_and(|s| {
                                    s.contains("mtp")
                                        || layers
                                            .is_some_and(|l| s.contains(&format!("layers.{l}.")))
                                })
                            })
                    })
                });
                let widths = selected
                    .iter()
                    .map(|g| {
                        if g["weights"]["type"].as_str() != Some("float") {
                            return Err(Error::UnknownFormat(format!(
                                "{method}: {}",
                                g["weights"]
                            )));
                        }
                        number(&g["weights"]["num_bits"])
                    })
                    .collect::<Result<Vec<_>>>()?;
                if widths.iter().any(|w| !matches!(w, 4.0 | 8.0)) {
                    return Err(Error::UnknownFormat(format!(
                        "{method}: weight widths {widths:?}"
                    )));
                }
                let width = widths
                    .first()
                    .copied()
                    .ok_or_else(|| Error::Invalid("empty quantization groups".into()))?;
                if widths.iter().any(|w| *w != width) {
                    return Err(Error::UnknownFormat(format!(
                        "{method}: mixed routed weight widths {widths:?}"
                    )));
                }
                match width {
                    4.0 => (4.0, "nvfp4"),
                    8.0 => (8.0, "fp8"),
                    _ => return Err(Error::UnknownFormat(format!("{method}: {width}-bit"))),
                }
            } else if method == "mxfp4"
                || q["store_dtype"].as_str() == Some("mxfp4")
                || q["expert_dtype"].as_str() == Some("fp4")
            {
                (4.0, "mxfp4")
            } else if matches!(method.as_str(), "fp8" | "mxfp8") {
                (8.0, "fp8")
            } else {
                return Err(Error::UnknownFormat(format!(
                    "{method}: {}",
                    q["quant_algo"]
                )));
            }
        }
        _ => return Err(Error::UnknownFormat(method)),
    };
    Precision::new(bpw, format, false, &source)
}

fn manifest_precision(snapshot: &Path, config: &Value, name: &str) -> Result<Precision> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
    {
        return Err(Error::Invalid(
            "EXLR8 manifest must be a published name".into(),
        ));
    }
    let filename = format!("manifests/exlr8-manifest-{name}.json");
    let m: Value = serde_json::from_slice(&std::fs::read(snapshot.join(&filename))?)?;
    if m["format"] != "exlr8-v2-manifest" || m["name"] != name {
        return Err(Error::UnknownFormat(format!(
            "EXLR8 manifest {} / {}",
            m["format"], m["name"]
        )));
    }
    let text_config = config.get("text_config").unwrap_or(config);
    let layers = text_config["num_hidden_layers"]
        .as_u64()
        .ok_or_else(|| Error::Invalid("EXLR8 num_hidden_layers missing".into()))?;
    let mut sum = 0.0;
    let mut count = 0;
    let entries = m["layers"]
        .as_object()
        .ok_or_else(|| Error::Invalid("EXLR8 layers missing".into()))?;
    for (layer, values) in entries {
        let layer: u64 = layer
            .parse()
            .map_err(|_| Error::Invalid("EXLR8 layer id".into()))?;
        if layer >= layers {
            continue;
        }
        for projection in ["gate", "up", "down"] {
            let rows = values[projection]
                .as_array()
                .ok_or_else(|| Error::Invalid(format!("EXLR8 {projection} missing")))?;
            for row in rows {
                let widths = if projection == "down" {
                    vec![row]
                } else {
                    row.as_array()
                        .ok_or_else(|| Error::Invalid("EXLR8 unit widths missing".into()))?
                        .iter()
                        .collect()
                };
                // Each gate/up unit spans the same weights as one down unit.
                let weight = if projection == "down" {
                    values["gate"][0]
                        .as_array()
                        .map(Vec::len)
                        .filter(|n| *n > 0)
                        .ok_or_else(|| Error::Invalid("EXLR8 empty units".into()))?
                } else {
                    1
                };
                for width in widths {
                    let k = number(width)?;
                    if !matches!(k, 2.0 | 3.0 | 4.0) {
                        return Err(Error::UnknownFormat(format!("EXLR8 K{k}")));
                    }
                    sum += k * weight as f64;
                    count += weight;
                }
            }
        }
    }
    Precision::new(sum / count as f64, "exlr8", false, &filename)
}

/// Resolve the active serving manifest from launch settings, never a filename guess.
pub fn selected_manifest(settings: &Value) -> Result<Option<&str>> {
    let mut selected: Option<&str> = None;
    for entry in settings
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| s["name"] == "exlr8-manifest")
    {
        let value = match entry.get("value") {
            None | Some(Value::Null) => continue,
            Some(Value::String(s)) if s.is_empty() => continue,
            Some(Value::String(s)) => s.as_str(),
            Some(_) => {
                return Err(Error::Invalid(
                    "exlr8-manifest setting requires a string".into(),
                ));
            }
        };
        if selected
            .replace(value)
            .is_some_and(|previous| previous != value)
        {
            return Err(Error::Invalid("conflicting exlr8-manifest settings".into()));
        }
    }
    Ok(selected)
}

pub fn resolve(
    model: &str,
    snapshot: Option<&Path>,
    settings: &Value,
    reference_root: &str,
    selection: Option<&crate::fidelity_match::Resolution>,
) -> Result<Precision> {
    let snapshot = crate::fidelity_match::served_snapshot_path(model, snapshot);
    resolve_in(
        model,
        snapshot.as_deref(),
        settings,
        reference_root,
        selection,
        &crate::fidelity_match::hub(),
    )
}

fn requested_core_view(settings: &Value) -> Result<CoreView> {
    let mut selected = None;
    for entry in settings.as_array().into_iter().flatten().filter(|s| {
        matches!(s["name"].as_str(), Some("core-view" | "CUTEAFD_CORE_VIEW"))
    }) {
        let value = entry["value"].as_str()
            .ok_or_else(|| Error::Invalid("core view setting requires a string".into()))?;
        let view = value.parse().map_err(|e: anyhow::Error| Error::Invalid(e.to_string()))?;
        if selected.replace(view).is_some_and(|previous| previous != view) {
            return Err(Error::Invalid("conflicting core view settings".into()));
        }
    }
    Ok(selected.unwrap_or_default())
}

fn resolve_in(
    model: &str,
    snapshot: Option<&Path>,
    settings: &Value,
    reference_root: &str,
    selection: Option<&crate::fidelity_match::Resolution>,
    hub: &Path,
) -> Result<Precision> {
    let path = snapshot
        .map(Path::to_path_buf)
        .or_else(|| crate::fidelity_match::local_snapshot(hub, model))
        .ok_or_else(|| Error::Invalid(format!("no checkpoint config available for {model}")))?;
    let view = requested_core_view(settings)?;
    let manifest = selected_manifest(settings)?;
    let selected = CheckpointView::select_config_with_manifest(&path, view, manifest)
        .map_err(|e| Error::Invalid(format!("{e:#}")))?;
    let config = if view == CoreView::Original || selected.codec.is_some() {
        selected.config
    } else {
        // Legacy MC compact metadata describes the core. Its routed storage is in the original config.
        CheckpointView::select_config(&path, CoreView::Original)
            .map_err(|e| Error::Invalid(format!("{e:#}")))?
    };
    let mut p = if let Some(v4) = selected.exlr8_v4_manifest {
        Precision::new(
            1.5,
            "exlr8-v4/k1p5/pmul1x-f16",
            false,
            &format!("manifests/exlr8-manifest-{}.json (validated EXLR8-v4)", v4.name),
        )?
    } else if selected.codec == Some(Exlr8Codec::Pmul1xF16K1p5) {
        Precision::new(
            1.5,
            "exlr8-v4/k1p5/pmul1x-f16",
            false,
            "quantization_config.routed_experts (validated MC view)",
        )?
    } else if let Some(name) = manifest {
        manifest_precision(&path, &config, name)?
    } else if path.join("manifests").is_dir() {
        return Err(Error::Invalid(
            "EXLR8 active exlr8-manifest setting missing".into(),
        ));
    } else {
        config_precision_in(&config, Some(&path))?
    };
    let identity = model == reference_root;
    let mapped = selection.is_some_and(|s| {
        s.reference_root == reference_root
            && s.resolved_chain.iter().any(|chain| {
                chain.first().is_some_and(|id| id == model)
                    && chain.last().is_some_and(|id| id == reference_root)
            })
    });
    let root_format = if !identity && mapped {
        crate::fidelity_match::local_snapshot(hub, reference_root)
            .and_then(|root| std::fs::read(root.join("config.json")).ok().map(|b| (root, b)))
            .map(|(root, bytes)| -> Result<bool> {
                let root = config_precision_in(&serde_json::from_slice::<Value>(&bytes)?, Some(&root))?;
                Ok(root.format == p.format && (root.expert_bpw - p.expert_bpw).abs() < 1e-9)
            })
            .transpose()?
            .unwrap_or(false)
    } else {
        false
    };
    p.reference_root_format = identity || root_format;
    Precision::new(p.expert_bpw, &p.format, p.reference_root_format, &p.source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn selected_pmul_checkpoint_uses_routed_precision_and_refuses_conflicts() {
        use sha2::{Digest, Sha256};
        // Published config.k8.json is byte-exact. The MC excerpt retains each original
        // fingerprint and metadata hash, with one real core tensor name per variant.
        let config = include_bytes!("../tests/fixtures/kimi-pmul-958dfca1/config.k8.json");
        let manifest = include_bytes!("../tests/fixtures/kimi-pmul-958dfca1/cuteafd-mc.json");
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path();
        std::fs::write(path.join("config.k8.json"), config).unwrap();
        std::fs::write(path.join("cuteafd-mc.json"), manifest).unwrap();
        let settings = json!([{"name":"core-view", "value":"k8-compact"}]);
        let score = |settings: &Value| resolve_in("candidate", Some(path), settings, "root", None, path);
        let precision = score(&settings).unwrap();
        assert_eq!(precision.format, "exlr8-v4/k1p5/pmul1x-f16");
        assert_eq!(precision.expert_bpw, 1.5);
        let alias = json!([{"name":"CUTEAFD_CORE_VIEW","value":"k8-compact"}]);
        assert_eq!(score(&alias).unwrap().format, precision.format);
        assert_eq!(precision.tier, Tier::Low);
        assert_eq!(precision.tier.bars(), (0.90, 0.08));
        let mut legacy = settings.clone();
        legacy.as_array_mut().unwrap().push(json!({"name":"exlr8-manifest","value":"home"}));
        assert!(matches!(score(&legacy), Err(Error::Invalid(reason)) if reason.contains("v2 manifest")));
        let mut v4_manifest = settings.clone();
        v4_manifest.as_array_mut().unwrap().push(json!({"name":"exlr8-manifest","value":"k1p5"}));
        assert!(matches!(score(&v4_manifest), Err(Error::Invalid(reason)) if reason.contains("v2 manifest")));

        // Rebind the altered bytes in the MC metadata to exercise codec validation.
        for (pointer, wrong) in [
            ("/quantization_config/routed_experts/codebook", json!("mcg")),
            ("/text_config/quantization_config/routed_experts/width", json!("k2")),
            ("/text_config/quantization_config/routed_experts/bits", json!(2)),
        ] {
            let mut q: Value = serde_json::from_slice(config).unwrap();
            *q.pointer_mut(pointer).unwrap() = wrong;
            let bytes = serde_json::to_vec(&q).unwrap();
            std::fs::write(path.join("config.k8.json"), &bytes).unwrap();
            let mut mc: Value = serde_json::from_slice(manifest).unwrap();
            let shared = mc["shared_inventory_sha256"].as_str().unwrap().to_owned();
            let v = mc["variants"].as_array_mut().unwrap().iter_mut()
                .find(|v| v["name"] == "k8-compact").unwrap();
            v["metadata_sha256"]["config.k8.json"] = format!("{:x}", Sha256::digest(bytes)).into();
            let metadata = serde_json::from_value(v["metadata_sha256"].clone()).unwrap();
            v["fingerprint"] = cuteafd_loader_placement::plan::checkpoint::mc::variant_fingerprint(
                CoreView::K8Compact, &shared, &metadata).into();
            std::fs::write(path.join("cuteafd-mc.json"), serde_json::to_vec(&mc).unwrap()).unwrap();
            assert!(matches!(score(&settings), Err(Error::Invalid(reason)) if reason.contains("unsupported EXLR8-v4 routed codec")));
        }
    }

    #[test]
    fn score_requires_valid_consistent_core_view_settings_and_a_bound_original() {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_mc_snapshot};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path();
        let config = json!({"quantization_config":{"quant_method":"exl3","bits":2}});
        let path_config = path.join("config.json");
        std::fs::write(&path_config, serde_json::to_vec(&config).unwrap()).unwrap();
        let score = |settings: &Value| resolve_in("candidate", Some(path), settings, "root", None, path);
        let both = json!([{"name":"core-view","value":"k8-compact"},{"name":"CUTEAFD_CORE_VIEW","value":"k8-compact"}]);
        assert!(matches!(score(&both), Err(Error::Invalid(reason)) if reason.contains("requires cuteafd-mc.json")));
        for value in [json!(null), json!(8), json!("k8")] {
            assert!(matches!(score(&json!([{"name":"CUTEAFD_CORE_VIEW","value":value}])), Err(Error::Invalid(_))));
        }
        let conflict = json!([{"name":"core-view","value":"original"},{"name":"CUTEAFD_CORE_VIEW","value":"k8-compact"}]);
        assert!(matches!(score(&conflict), Err(Error::Invalid(reason)) if reason.contains("conflicting")));
        write_mc_snapshot(path, &config, &[t("lm_head.weight", "BF16", &[128, 128])],
            &std::collections::BTreeMap::from([("lm_head.weight".into(), vec![128, 128])]));
        assert_eq!(score(&both).unwrap().expert_bpw, 2.0);
        let mut config: Value = serde_json::from_slice(&std::fs::read(&path_config).unwrap()).unwrap();
        config["quantization_config"]["bits"] = json!(6);
        std::fs::write(path_config, serde_json::to_vec(&config).unwrap()).unwrap();
        assert!(matches!(score(&both), Err(Error::Invalid(reason)) if reason.contains("metadata digest mismatch")));
    }

    fn build_native_exlr8_v4_manifest_bytes(routed_width: f64) -> Vec<u8> {
        use cuteafd_loader_placement::{plan::exlr8::pmul1x, plan::exlr8::v4};
        use std::fmt::Write as _;
        let routed_row = serde_json::to_string(&vec![routed_width; pmul1x::UNITS]).unwrap();
        let mut gate_up = String::with_capacity((routed_row.len() + 1) * pmul1x::EXPERTS + 2);
        gate_up.push('[');
        for i in 0..pmul1x::EXPERTS {
            if i > 0 { gate_up.push(','); }
            gate_up.push_str(&routed_row);
        }
        gate_up.push(']');
        let down = serde_json::to_string(&vec![routed_width; pmul1x::EXPERTS]).unwrap();
        let shared_gu = serde_json::to_string(&vec![2.0f64; v4::SHARED_UNITS]).unwrap();
        let layer_body = format!(
            r#"{{"gate":{gate_up},"up":{gate_up},"down":{down},"shared":{{"gate":{shared_gu},"up":{shared_gu},"down":2.0}}}}"#
        );
        let layer_count = v4::LAYERS - v4::FIRST_MOE_LAYER;
        let mut out = String::with_capacity(layer_count * (layer_body.len() + 12) + 512);
        write!(
            out,
            r#"{{"format":"{}","name":"k1p5","version":"1","source":"moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16","requires":{{"trellis":["k1p5 pmul1x-f16","k2 pmul1x-f16"],"stores":[],"mixing":"none"}},"layers":{{"#,
            v4::MANIFEST_FORMAT
        )
        .unwrap();
        for (idx, layer) in (v4::FIRST_MOE_LAYER..v4::LAYERS).enumerate() {
            if idx > 0 { out.push(','); }
            write!(out, r#""{layer}":{layer_body}"#).unwrap();
        }
        out.push_str("}}");
        out.into_bytes()
    }

    fn seed_native_exlr8_v4_snapshot(snapshot: &Path, routed_width: f64) {
        use cuteafd_loader_placement::plan::exlr8::v4;
        use std::sync::OnceLock;
        static BASE_FILES: OnceLock<(Vec<u8>, Vec<u8>, Vec<u8>)> = OnceLock::new();
        let (cfg_bytes, index_bytes, default_manifest) = BASE_FILES.get_or_init(|| {
            let mut cfg = cuteafd_loader_placement::plan::testing::kimi_k3_config();
            cfg["architectures"] = json!(["KimiK31ForConditionalGeneration"]);
            let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
            cfg["text_config"]["dsa_config"] = json!({
                "dsa_layers": full_attn,
                "index_num_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "index_rope_dim": 0,
                "index_k_norm_type": "layernorm",
                "index_topk_freq": 1,
                "index_skip_topk_offset": 1,
            });
            let cfg_bytes = serde_json::to_vec(&cfg).unwrap();
            let header = serde_json::to_vec(&json!({
                "__metadata__": {
                    "format": v4::FORMAT,
                    "scheme": v4::SCHEME,
                    "model": v4::MODEL,
                }
            }))
            .unwrap();
            let mut index_bytes = Vec::with_capacity(8 + header.len());
            index_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            index_bytes.extend_from_slice(&header);
            let manifest_bytes = build_native_exlr8_v4_manifest_bytes(1.5);
            (cfg_bytes, index_bytes, manifest_bytes)
        });
        std::fs::write(snapshot.join("config.json"), cfg_bytes).unwrap();

        let experts = snapshot.join("experts");
        std::fs::create_dir_all(&experts).unwrap();
        std::fs::write(experts.join("exlr8-layer-001.index.safetensors"), index_bytes).unwrap();

        let manifests = snapshot.join("manifests");
        std::fs::create_dir_all(&manifests).unwrap();
        let manifest_path = manifests.join("exlr8-manifest-k1p5.json");
        if (routed_width - 1.5).abs() == 0.0 {
            std::fs::write(&manifest_path, default_manifest).unwrap();
        } else {
            std::fs::write(&manifest_path, build_native_exlr8_v4_manifest_bytes(routed_width)).unwrap();
        }
    }

    #[test]
    fn native_exlr8_v4_validates_manifest_and_core_view_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path();
        seed_native_exlr8_v4_snapshot(path, 1.5);
        let score = |settings: &Value| {
            resolve_in(
                "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5",
                Some(path),
                settings,
                "moonshotai/Kimi-K3.1-Pro",
                None,
                path,
            )
        };

        // Valid: exlr8-manifest=k1p5 with omitted core-view, core-view=original, or CUTEAFD_CORE_VIEW=original.
        for settings in [
            json!([{"name": "exlr8-manifest", "value": "k1p5"}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "core-view", "value": "original"}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "CUTEAFD_CORE_VIEW", "value": "original"}]),
        ] {
            let p = score(&settings).unwrap();
            assert_eq!(p.expert_bpw, 1.5);
            assert_eq!(p.format, "exlr8-v4/k1p5/pmul1x-f16");
            assert_eq!(p.tier, Tier::Low);
            assert_eq!(p.tier.bars(), (0.90, 0.08));
            assert!(!p.reference_root_format);
            assert_eq!(p.source, "manifests/exlr8-manifest-k1p5.json (validated EXLR8-v4)");
        }

        // Missing, empty, null, non-string, or conflicting exlr8-manifest fails closed.
        for settings in [
            json!([]),
            json!([{"name": "exlr8-manifest", "value": null}]),
            json!([{"name": "exlr8-manifest", "value": ""}]),
            json!([{"name": "exlr8-manifest", "value": 15}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "exlr8-manifest", "value": "other"}]),
        ] {
            assert!(
                matches!(score(&settings), Err(Error::Invalid(_))),
                "expected invalid for {settings}"
            );
        }

        // Invalid, nonexistent, or path-traversal exlr8-manifest fails closed.
        for bad in ["missing", "../k1p5", "a/b", "k1p5.json", "k1p5;true"] {
            let settings = json!([{"name": "exlr8-manifest", "value": bad}]);
            assert!(
                matches!(score(&settings), Err(Error::Invalid(_))),
                "expected invalid for manifest {bad:?}"
            );
        }

        // Compact core-view fails closed on native EXLR8 v4.
        for settings in [
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "core-view", "value": "k8-compact"}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "core-view", "value": "k6-compact"}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "core-view", "value": "fp8-compact"}]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}, {"name": "CUTEAFD_CORE_VIEW", "value": "k8-compact"}]),
        ] {
            assert!(
                matches!(score(&settings), Err(Error::Invalid(_))),
                "expected compact core-view refusal for {settings}"
            );
        }

        // Tampered EXLR8 v4 manifest routed width fails closed via cuteafd-loader's validator.
        let tampered = tempfile::tempdir().unwrap();
        seed_native_exlr8_v4_snapshot(tampered.path(), 2.0);
        assert!(matches!(
            resolve_in(
                "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5",
                Some(tampered.path()),
                &json!([{"name": "exlr8-manifest", "value": "k1p5"}]),
                "moonshotai/Kimi-K3.1-Pro",
                None,
                tampered.path(),
            ),
            Err(Error::Invalid(_))
        ));

        // Conflicting cuteafd-mc.json (malformed, plain MC, and MC-PMUL) fails closed with or without exlr8-manifest.
        let conflict_malformed = tempfile::tempdir().unwrap();
        seed_native_exlr8_v4_snapshot(conflict_malformed.path(), 1.5);
        std::fs::write(conflict_malformed.path().join("cuteafd-mc.json"), b"{}").unwrap();
        assert!(matches!(
            resolve_in(
                "candidate",
                Some(conflict_malformed.path()),
                &json!([{"name": "exlr8-manifest", "value": "k1p5"}]),
                "root",
                None,
                conflict_malformed.path(),
            ),
            Err(Error::Invalid(_))
        ));

        let conflict_plain_mc = tempfile::tempdir().unwrap();
        seed_native_exlr8_v4_snapshot(conflict_plain_mc.path(), 1.5);
        let v4_cfg: Value =
            serde_json::from_slice(&std::fs::read(conflict_plain_mc.path().join("config.json")).unwrap())
                .unwrap();
        cuteafd_loader_placement::plan::testing::write_mc_snapshot(
            conflict_plain_mc.path(),
            &v4_cfg,
            &[cuteafd_loader_placement::plan::testing::t("lm_head.weight", "BF16", &[128, 128])],
            &std::collections::BTreeMap::from([("lm_head.weight".into(), vec![128, 128])]),
        );
        for settings in [
            json!([]),
            json!([{"name": "exlr8-manifest", "value": "k1p5"}]),
            json!([{"name": "core-view", "value": "k8-compact"}]),
        ] {
            assert!(
                matches!(
                    resolve_in(
                        "candidate",
                        Some(conflict_plain_mc.path()),
                        &settings,
                        "root",
                        None,
                        conflict_plain_mc.path(),
                    ),
                    Err(Error::Invalid(reason)) if reason.contains("cannot combine cuteafd-mc.json with native EXLR8 v4")
                ),
                "expected MC+v4 conflict failure for {settings}"
            );
        }

        let conflict_pmul_mc = tempfile::tempdir().unwrap();
        seed_native_exlr8_v4_snapshot(conflict_pmul_mc.path(), 1.5);
        std::fs::write(
            conflict_pmul_mc.path().join("config.k8.json"),
            include_bytes!("../tests/fixtures/kimi-pmul-958dfca1/config.k8.json"),
        )
        .unwrap();
        std::fs::write(
            conflict_pmul_mc.path().join("cuteafd-mc.json"),
            include_bytes!("../tests/fixtures/kimi-pmul-958dfca1/cuteafd-mc.json"),
        )
        .unwrap();
        for settings in [
            json!([{"name": "core-view", "value": "k8-compact"}]),
            json!([{"name": "core-view", "value": "k8-compact"}, {"name": "exlr8-manifest", "value": "k1p5"}]),
        ] {
            assert!(
                matches!(
                    resolve_in(
                        "candidate",
                        Some(conflict_pmul_mc.path()),
                        &settings,
                        "root",
                        None,
                        conflict_pmul_mc.path(),
                    ),
                    Err(Error::Invalid(reason)) if reason.contains("cannot combine cuteafd-mc.json with native EXLR8 v4")
                ),
                "expected MC-PMUL+v4 conflict failure for {settings}"
            );
        }
    }

    #[test]
    fn tier_boundaries_and_invalid_widths() {
        for (bpw, tier) in [
            (2.999, Tier::Low),
            (3.0, Tier::MidLow),
            (3.25, Tier::MidLow),
            (3.999, Tier::MidLow),
            (4.0, Tier::Mid),
            (5.999, Tier::Mid),
            (6.0, Tier::Strict),
            (16.0, Tier::Strict),
        ] {
            assert_eq!(
                Precision::new(bpw, "test", false, "test").unwrap().tier,
                tier
            );
        }
        for bpw in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(Precision::new(bpw, "test", false, "test").is_err());
        }
    }

    #[test]
    fn runs_recorded_before_the_3_to_4_bpw_tier_read_under_it() {
        let recorded = |bpw: f64, tier: &str, kl: f64| serde_json::from_value::<Precision>(json!({
            "expert_bpw": bpw, "format": "exl3", "tier": tier, "tier_top1_min": 0.93, "tier_kl_max": kl,
            "reference_root_format": false, "source": "test"})).unwrap();
        for bpw in [3.0, 3.25, 3.999] {
            let p = recorded(bpw, "mid", 0.05);
            assert_eq!(p, Precision::new(bpw, "exl3", false, "test").unwrap());
            assert_eq!(serde_json::from_value::<Precision>(serde_json::to_value(&p).unwrap()).unwrap(), p);
        }
        assert_eq!(recorded(4.0, "mid", 0.05), Precision::new(4.0, "exl3", false, "test").unwrap());
        // Anything else that disagrees with its width is still rejected.
        for p in [recorded(2.999, "mid", 0.05), recorded(3.25, "mid", 0.06), recorded(3.25, "low", 0.05),
            recorded(4.0, "mid-low", 0.06)] {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    #[test]
    fn metadata_targets_routed_experts_and_rejects_unknown_formats() {
        let p = config_precision(
            &json!({"text_config":{"quantization_config":{"quant_method":"exl3","bits":3,
            "meta":{"allocation":{"target_bpw":"13/4"},"mtp":{"target_bpw":4}}}}}),
        )
        .unwrap();
        assert_eq!(p.expert_bpw, 3.25);
        let p = config_precision(
            &json!({"quantization_config":{"quant_method":"modelopt", "config_groups":{
            "dense":{"targets":["lm_head"],"weights":{"type":"float","num_bits":8}},
            "routed":{"targets":["mlp.experts"],"weights":{"type":"float","num_bits":4}}}}}),
        )
        .unwrap();
        assert_eq!(p.expert_bpw, 4.0);
        assert!(
            matches!(config_precision(&json!({"quantization_config":{"quant_method":"mystery"}})), Err(Error::UnknownFormat(s)) if s == "mystery")
        );
        assert!(config_precision(
            &json!({"quantization_config":{"quant_method":"exl3","bits":3,"meta":{
            "a":{"target_bpw":"13/4"},"b":{"target_bpw":"17/4"}}}})
        )
        .is_err());
        for q in [
            json!({"quant_method":"fp8", "store_dtype":"future-fp2"}),
            json!({"quant_method":"fp8", "moe_quant_algo":"future-fp2"}),
            json!({"quant_method":"compressed-tensors", "config_groups":{
                "routed":{"targets":["mlp.experts"],"weights":{"type":"int","num_bits":4}}}}),
        ] {
            assert!(matches!(
                config_precision(&json!({"quantization_config":q})),
                Err(Error::UnknownFormat(_))
            ));
        }
        assert_eq!(config_precision(&json!({})).unwrap().expert_bpw, 16.0);
    }

    #[test]
    fn exl3_v171_avg_bits_uses_routed_backbone_mean_and_unified_rate_rule() {
        let orig = json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
        });
        let make_entry = |stem: &str, k16: usize, n16: usize, w: usize| {
            let bpw = (w as f64) / 16.0;
            json!({
                "quant_format": "exl3",
                "bits_per_weight": bpw,
                "stored_tensors": {
                    format!("{stem}.trellis"): {"shape": [k16, n16, w], "dtype": "torch.int16"}
                }
            })
        };
        let write_mia_snapshot =
            |dir: &Path, avg_bits: f64, mtp_bits: usize, layers: usize, k2p5_layers: usize| {
                let config = json!({
                    "model_type": "deepseek_v41",
                    "text_config": {"num_hidden_layers": layers},
                    "quantization_config": {
                        "quant_method": "exl3",
                        "version": "1.7.1",
                        "head_bits": 6,
                        "calibration": {"rows": 283, "cols": 4096},
                        "out_scales": "auto",
                        "codebook": "mul1",
                        "original_quantization_config": orig,
                        "mtp_bits": mtp_bits,
                        "avg_bits": avg_bits
                    }
                });
                let mut ts = serde_json::Map::new();
                for l in 0..layers {
                    let w = if l < k2p5_layers { 40 } else { 48 };
                    for proj in ["w1", "w3", "w2"] {
                        let stem = format!("layers.{l}.ffn.experts.0.{proj}");
                        ts.insert(stem.clone(), make_entry(&stem, 320, 144, w));
                    }
                }
                // Non-routed core (K5), head (K6), and MTP (K4/K3) must be excluded from expert_bpw.
                ts.insert("layers.0.attn.wq_a".into(), make_entry("layers.0.attn.wq_a", 320, 80, 80));
                ts.insert("head".into(), make_entry("head", 320, 8080, 96));
                ts.insert(
                    "mtp.0.ffn.experts.0.w1".into(),
                    make_entry("mtp.0.ffn.experts.0.w1", 320, 144, mtp_bits * 16),
                );
                let qmap = json!({
                    "quant_method": "exl3",
                    "version": "1.7.1",
                    "bits": avg_bits,
                    "head_bits": 6,
                    "codebook": "mul1",
                    "mtp_bits": mtp_bits,
                    "tensor_storage": ts,
                });
                std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
                std::fs::write(dir.join("quantization_config.json"), qmap.to_string()).unwrap();
            };

        // 1. Mia MIN (32 K3 + 8 K2.5 = 2.900 routed vs 2.92 declared) and MAX (40 K2.5 = 2.500 vs 2.53).
        // 2. Boundary case: 38 K3 + 2 K2.5 = 2.975 routed (<3 bpw Tier::Low) vs 3.00 declared (which would misclassify as MidLow).
        for (avg_bits, mtp_bits, k2p5_layers, expected_bpw) in [
            (2.92, 4usize, 8usize, 2.9),
            (2.53, 3, 40, 2.5),
            (3.00, 4, 2, 2.975),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_mia_snapshot(dir.path(), avg_bits, mtp_bits, 40, k2p5_layers);
            let p = resolve_in("mia", Some(dir.path()), &json!([]), "root", None, dir.path()).unwrap();
            assert_eq!(p.format, "exl3");
            assert_eq!(p.expert_bpw, expected_bpw, "avg_bits={avg_bits}");
            assert_eq!(p.tier, Tier::Low, "avg_bits={avg_bits}");
            assert_eq!((p.tier_top1_min, p.tier_kl_max), (0.90, 0.08));
        }

        // 3. Parameter-weighted (not unweighted module average): [320, 144] at K3 vs [160, 144] at K2.5 -> (2*3 + 1*2.5)/3 = 17/6.
        {
            let dir = tempfile::tempdir().unwrap();
            let config = json!({
                "text_config": {"num_hidden_layers": 1},
                "quantization_config": {"quant_method": "exl3", "avg_bits": 2.9}
            });
            let mut ts = serde_json::Map::new();
            ts.insert("layers.0.ffn.experts.0.w1".into(), make_entry("layers.0.ffn.experts.0.w1", 320, 144, 48));
            ts.insert("layers.0.ffn.experts.0.w2".into(), make_entry("layers.0.ffn.experts.0.w2", 160, 144, 40));
            let qmap = json!({"quant_method": "exl3", "bits": 2.9, "tensor_storage": ts});
            std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
            std::fs::write(dir.path().join("quantization_config.json"), qmap.to_string()).unwrap();
            let p = resolve_in("weighted", Some(dir.path()), &json!([]), "root", None, dir.path()).unwrap();
            assert!((p.expert_bpw - (17.0 / 6.0)).abs() < 1e-12, "got {}", p.expert_bpw);
        }

        // 4. Header-only avg_bits snapshot (no quantization_config.json): derives exact 2.975 from safetensors headers.
        {
            let dir = tempfile::tempdir().unwrap();
            let config = json!({
                "text_config": {"num_hidden_layers": 40},
                "quantization_config": {"quant_method": "exl3", "avg_bits": 3.00}
            });
            std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
            let mut header_map = serde_json::Map::new();
            let mut weight_map = serde_json::Map::new();
            let mut offset = 0usize;
            for l in 0..40usize {
                let w = if l < 2 { 40 } else { 48 };
                let name = format!("layers.{l}.ffn.experts.0.w1.trellis");
                let bytes = 16 * 16 * w * 2;
                header_map.insert(
                    name.clone(),
                    json!({"dtype": "I16", "shape": [16, 16, w], "data_offsets": [offset, offset + bytes]}),
                );
                weight_map.insert(name, json!("shard-0.safetensors"));
                offset += bytes;
            }
            // Also include an MTP K4 expert and K6 head in the same shard to verify exclusion.
            for (name, w) in [("mtp.0.ffn.experts.0.w1.trellis", 64usize), ("head.trellis", 96usize)] {
                let bytes = 16 * 16 * w * 2;
                header_map.insert(
                    name.into(),
                    json!({"dtype": "I16", "shape": [16, 16, w], "data_offsets": [offset, offset + bytes]}),
                );
                weight_map.insert(name.into(), json!("shard-0.safetensors"));
                offset += bytes;
            }
            let header_bytes = serde_json::to_vec(&header_map).unwrap();
            let shard_path = dir.path().join("shard-0.safetensors");
            let mut shard_file = std::fs::File::create(&shard_path).unwrap();
            use std::io::Write as _;
            shard_file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            shard_file.write_all(&header_bytes).unwrap();
            shard_file.set_len((8 + header_bytes.len() + offset) as u64).unwrap();
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                json!({"weight_map": weight_map}).to_string(),
            )
            .unwrap();
            let p = resolve_in("headers-only", Some(dir.path()), &json!([]), "root", None, dir.path()).unwrap();
            assert_eq!(p.expert_bpw, 2.975);
            assert_eq!(p.tier, Tier::Low);
            assert_eq!(p.source, "safetensors headers: routed backbone experts");
        }

        // 5. Cross-check failures & unified loader+bench rate rule (exact equality, null rejected, snapshot required).
        for bad_q in [
            json!({"quant_method": "exl3"}),
            json!({"quant_method": "exl3", "bits": null, "avg_bits": 2.92}),
            json!({"quant_method": "exl3", "bits": 2.92, "avg_bits": null}),
            json!({"quant_method": "exl3", "bits": 3, "avg_bits": 2.92}),
            json!({"quant_method": "exl3", "bits": 2.9200000001, "avg_bits": 2.92}),
            json!({"quant_method": "exl3", "avg_bits": 2.92}), // avg_bits without snapshot fails closed
        ] {
            assert!(
                matches!(config_precision(&json!({"quantization_config": bad_q})), Err(Error::Invalid(_))),
                "expected failure for {bad_q}"
            );
        }
        // Disagreement between config.json avg_bits and quantization_config.json bits fails closed.
        let drift = tempfile::tempdir().unwrap();
        write_mia_snapshot(drift.path(), 2.92, 4, 40, 8);
        let mut qmap: Value =
            serde_json::from_slice(&std::fs::read(drift.path().join("quantization_config.json")).unwrap()).unwrap();
        qmap["bits"] = json!(2.53);
        std::fs::write(drift.path().join("quantization_config.json"), qmap.to_string()).unwrap();
        assert!(matches!(
            resolve_in("drift", Some(drift.path()), &json!([]), "root", None, drift.path()),
            Err(Error::Invalid(msg)) if msg.contains("disagrees with config.json")
        ));
        // Disagreement between tensor_storage bits_per_weight and trellis width fails closed.
        let bad_bpw = tempfile::tempdir().unwrap();
        write_mia_snapshot(bad_bpw.path(), 2.92, 4, 2, 1);
        let mut qmap: Value =
            serde_json::from_slice(&std::fs::read(bad_bpw.path().join("quantization_config.json")).unwrap()).unwrap();
        qmap["tensor_storage"]["layers.0.ffn.experts.0.w1"]["bits_per_weight"] = json!(3);
        std::fs::write(bad_bpw.path().join("quantization_config.json"), qmap.to_string()).unwrap();
        assert!(matches!(
            resolve_in("bad-bpw", Some(bad_bpw.path()), &json!([]), "root", None, bad_bpw.path()),
            Err(Error::Invalid(msg)) if msg.contains("disagrees with trellis width")
        ));
        // Missing storage map AND headers on avg_bits fails closed.
        let empty = tempfile::tempdir().unwrap();
        std::fs::write(
            empty.path().join("config.json"),
            json!({"text_config": {"num_hidden_layers": 2}, "quantization_config": {"quant_method": "exl3", "avg_bits": 2.92}}).to_string(),
        )
        .unwrap();
        assert!(matches!(
            resolve_in("empty", Some(empty.path()), &json!([]), "root", None, empty.path()),
            Err(Error::Invalid(msg)) if msg.contains("tensor_storage or safetensors headers")
        ));
    }

    #[test]
    fn qwen4_moe_original_and_fp8_sibling_precision_bars() {
        // Numeric config policy unit test, not a reference or publication.
        let original = config_precision(&json!({"model_type":"qwen4_moe"})).unwrap();
        let fp8 = config_precision(&json!({"model_type":"qwen4_moe",
            "quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}})).unwrap();
        assert_eq!(original.expert_bpw, 16.0);
        assert_eq!(fp8.expert_bpw, 8.0);
        assert_eq!(original.tier, Tier::Strict);
        assert_eq!(fp8.tier, Tier::Strict);
    }

    #[test]
    fn reference_root_is_strict_at_honest_four_bpw_but_requantization_is_not() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("config.json"),
            json!({"quantization_config":{"quant_method":"fp8","expert_dtype":"fp4"}}).to_string(),
        )
        .unwrap();
        let p = resolve(
            "test/root",
            Some(root.path()),
            &json!([]),
            "test/root",
            None,
        )
        .unwrap();
        assert_eq!(p.expert_bpw, 4.0);
        assert_eq!(p.tier, Tier::Strict);
        assert!(p.reference_root_format);
        assert!(p.label().contains("4.0 bpw, reference-root format"));
        std::fs::write(
            root.path().join("config.json"),
            json!({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}})
                .to_string(),
        )
        .unwrap();
        let p = resolve(
            "test/requant",
            Some(root.path()),
            &json!([]),
            "test/root",
            None,
        )
        .unwrap();
        assert_eq!(p.expert_bpw, 4.0);
        assert_eq!(p.tier, Tier::Mid);
        assert!(!p.reference_root_format);
    }

    #[test]
    fn verified_ancestry_with_root_format_is_strict_but_nvfp4_is_not() {
        let hub = tempfile::tempdir().unwrap();
        let root = hub.path().join("models--test--root/snapshots/aaaa");
        let served = hub.path().join("alias");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&served).unwrap();
        let q =
            serde_json::json!({"quantization_config":{"quant_method":"fp8","store_dtype":"mxfp4"}});
        std::fs::write(root.join("config.json"), q.to_string()).unwrap();
        std::fs::write(served.join("config.json"), q.to_string()).unwrap();
        let selection = crate::fidelity_match::Resolution {
            reference_match: "base_model".into(),
            reference_root: "test/root".into(),
            text_checkpoint: None,
            resolved_chain: vec![vec!["test/alias".into(), "test/root".into()]],
            revision: String::new(),
            config: String::new(),
        };
        let p = resolve_in(
            "test/alias",
            Some(&served),
            &json!([]),
            "test/root",
            Some(&selection),
            hub.path(),
        )
        .unwrap();
        assert_eq!(p.expert_bpw, 4.0);
        assert_eq!(p.tier, Tier::Strict);
        std::fs::write(
            served.join("config.json"),
            json!({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}})
                .to_string(),
        )
        .unwrap();
        let p = resolve_in(
            "test/alias",
            Some(&served),
            &json!([]),
            "test/root",
            Some(&selection),
            hub.path(),
        )
        .unwrap();
        assert_eq!(p.tier, Tier::Mid);
        assert!(!p.reference_root_format);
    }

    fn seed_legacy_exlr8_v2_index(snapshot: &Path) {
        let experts = snapshot.join("experts");
        std::fs::create_dir_all(&experts).unwrap();
        let header = serde_json::to_vec(&json!({"__metadata__": {"format": "exlr8-v2"}})).unwrap();
        let mut bytes = Vec::with_capacity(8 + header.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        std::fs::write(experts.join("exlr8-layer-001.index.safetensors"), bytes).unwrap();
    }

    #[test]
    fn selected_manifest_rejects_conflicting_and_non_string_settings() {
        assert_eq!(selected_manifest(&json!([])).unwrap(), None);
        assert_eq!(selected_manifest(&json!(null)).unwrap(), None);
        assert_eq!(
            selected_manifest(&json!([{"name": "exlr8-manifest", "value": null}])).unwrap(),
            None
        );
        assert_eq!(
            selected_manifest(&json!([{"name": "exlr8-manifest", "value": ""}])).unwrap(),
            None
        );
        assert_eq!(
            selected_manifest(&json!([{"name": "exlr8-manifest", "value": "k1p5"}])).unwrap(),
            Some("k1p5")
        );
        assert_eq!(
            selected_manifest(&json!([
                {"name": "exlr8-manifest", "value": "k1p5"},
                {"name": "exlr8-manifest", "value": "k1p5"}
            ]))
            .unwrap(),
            Some("k1p5")
        );
        assert!(matches!(
            selected_manifest(&json!([
                {"name": "exlr8-manifest", "value": "k1p5"},
                {"name": "exlr8-manifest", "value": "other"}
            ])),
            Err(Error::Invalid(reason)) if reason.contains("conflicting exlr8-manifest")
        ));
        assert!(matches!(
            selected_manifest(&json!([{"name": "exlr8-manifest", "value": 15}])),
            Err(Error::Invalid(reason)) if reason.contains("requires a string")
        ));
    }

    #[test]
    fn plain_checkpoint_rejects_exlr8_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap(),
        )
        .unwrap();
        let settings = json!([{"name": "exlr8-manifest", "value": "k1p5"}]);
        assert!(matches!(
            resolve_in("candidate", Some(tmp.path()), &settings, "root", None, tmp.path()),
            Err(Error::Invalid(reason)) if reason.contains("--exlr8-manifest requires an EXLR8 checkpoint")
        ));
    }

    #[test]
    fn manifest_selection_is_required_and_unknown_manifest_format_is_typed() {
        let temp = tempfile::tempdir().unwrap();
        seed_legacy_exlr8_v2_index(temp.path());
        std::fs::create_dir(temp.path().join("manifests")).unwrap();
        std::fs::write(temp.path().join("config.json"), "{\"num_hidden_layers\":2}").unwrap();
        assert!(
            matches!(resolve("test/exlr8", Some(temp.path()), &json!([]), "test/root", None), Err(Error::Invalid(s)) if s.contains("active"))
        );
        std::fs::write(
            temp.path().join("manifests/exlr8-manifest-home.json"),
            json!({"format":"future-exlr8","name":"home"}).to_string(),
        )
        .unwrap();
        assert!(
            matches!(resolve("test/exlr8", Some(temp.path()), &json!([{"name":"exlr8-manifest","value":"home"}]), "test/root", None), Err(Error::UnknownFormat(s)) if s.contains("future-exlr8"))
        );
    }

    #[test]
    fn active_manifest_weights_projection_units_and_excludes_shared_and_mtp() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("manifests")).unwrap();
        let config = json!({"num_hidden_layers":2});
        let manifest = json!({"format":"exlr8-v2-manifest","name":"test","layers":{
            "1":{"gate":[[2,4]],"up":[[3,3]],"down":[4],"shared":{"gate":[2]}},
            "2":{"gate":[[2,2]],"up":[[2,2]],"down":[2]}}});
        std::fs::write(
            temp.path().join("manifests/exlr8-manifest-test.json"),
            manifest.to_string(),
        )
        .unwrap();
        let p = manifest_precision(temp.path(), &config, "test").unwrap();
        assert_eq!(p.expert_bpw, 20.0 / 6.0);
        assert_eq!(p.tier, Tier::MidLow);
        assert!(manifest_precision(temp.path(), &config, "../test").is_err());
    }

    #[test]
    fn nested_text_config_manifest_precision_uses_backbone_layers() {
        let temp = tempfile::tempdir().unwrap();
        seed_legacy_exlr8_v2_index(temp.path());
        std::fs::create_dir(temp.path().join("manifests")).unwrap();
        // The nested text model owns the backbone depth, not the multimodal
        // wrapper. Layer 2 is MTP and must not lower the routed-expert tier.
        let config = json!({"num_hidden_layers":3,"text_config":{"num_hidden_layers":2}});
        std::fs::write(temp.path().join("config.json"), config.to_string()).unwrap();
        std::fs::write(
            temp.path().join("manifests/exlr8-manifest-k4.json"),
            json!({"format":"exlr8-v2-manifest","name":"k4","layers":{
                "1":{"gate":[[4,4]],"up":[[4,4]],"down":[4]},
                "2":{"gate":[[2,2]],"up":[[2,2]],"down":[2]}}}).to_string(),
        ).unwrap();
        let settings = json!([{"name":"exlr8-manifest","value":"k4"}]);
        let p = resolve("test/flash-exlr8", Some(temp.path()), &settings, "test/root", None).unwrap();
        assert_eq!(p.expert_bpw, 4.0);
        assert_eq!(p.tier, Tier::Mid);
        assert_eq!((p.tier_kl_max, p.tier_top1_min), (0.05, 0.93));
        std::fs::write(temp.path().join("config.json"), json!({"text_config":{"num_hidden_layers":2}}).to_string()).unwrap();
        assert_eq!(resolve("test/flash-exlr8", Some(temp.path()), &settings, "test/root", None).unwrap(), p);
        std::fs::write(temp.path().join("config.json"), json!({"num_hidden_layers":3,"text_config":{}}).to_string()).unwrap();
        assert!(matches!(resolve("test/flash-exlr8", Some(temp.path()), &settings, "test/root", None),
            Err(Error::Invalid(message)) if message.contains("num_hidden_layers missing")));
    }

    #[test]
    fn cached_checkpoint_metadata_when_available() {
        let hub = crate::fidelity_match::hub();
        for (model, bpw, root) in [
            ("wrldsuksgo2mars/Kimi-K3-EXL3-K2", 2.0, "moonshotai/Kimi-K3"),
            (
                "wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1",
                2.0,
                "deepseek-ai/DeepSeek-V4-Pro-0813",
            ),
            (
                "wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8",
                3.25,
                "zai-org/GLM-5.3-Flash-BF16",
            ),
            (
                "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1",
                4.25,
                "Qwen/Qwen3.8-Flash-Next",
            ),
            (
                "nvidia/DeepSeek-V4.1-Flash-NVFP4",
                4.0,
                "deepseek-ai/DeepSeek-V4.1-Flash",
            ),
            (
                "deepseek-ai/DeepSeek-V4.1-Flash",
                4.0,
                "deepseek-ai/DeepSeek-V4.1-Flash",
            ),
            (
                "deepseek-ai/DeepSeek-V4-Flash-0731",
                8.0,
                "deepseek-ai/DeepSeek-V4-Flash-0731",
            ),
            (
                "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
                2.9,
                "deepseek-ai/DeepSeek-V4.1-Flash",
            ),
            (
                "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000",
                2.5,
                "deepseek-ai/DeepSeek-V4.1-Flash",
            ),
            (
                "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw",
                3.0,
                "Qwen/Qwen3.5-35B-A3B",
            ),
            (
                "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw",
                4.0,
                "Qwen/Qwen3.5-35B-A3B",
            ),
            (
                "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5",
                3.5,
                "Qwen/Qwen3.5-35B-A3B",
            ),
        ] {
            let Some(path) = crate::fidelity_match::local_snapshot(&hub, model) else {
                continue;
            };
            let p = resolve(model, Some(&path), &json!([]), root, None).unwrap();
            assert_eq!(p.expert_bpw, bpw, "{model}");
            assert_eq!(
                p.tier,
                if model == root {
                    Tier::Strict
                } else if bpw < 3.0 {
                    Tier::Low
                } else if bpw < 4.0 {
                    Tier::MidLow
                } else {
                    Tier::Mid
                }
            );
        }
        if let Some(path) =
            crate::fidelity_match::local_snapshot(&hub, "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5")
        {
            let p = resolve(
                "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5",
                Some(&path),
                &json!([{"name": "exlr8-manifest", "value": "k1p5"}]),
                "moonshotai/Kimi-K3.1-Pro",
                None,
            )
            .unwrap();
            assert_eq!(p.expert_bpw, 1.5);
            assert_eq!(p.format, "exlr8-v4/k1p5/pmul1x-f16");
            assert_eq!(p.tier, Tier::Low);
            assert!(!p.reference_root_format);
            assert_eq!(p.source, "manifests/exlr8-manifest-k1p5.json (validated EXLR8-v4)");
        }
        if let Some(path) = crate::fidelity_match::local_snapshot(
            &hub,
            "wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16",
        ) {
            for view in ["original", "k8-compact"] {
                let p = resolve(
                    "wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16",
                    Some(&path),
                    &json!([{"name": "core-view", "value": view}]),
                    "moonshotai/Kimi-K3.1-Pro",
                    None,
                )
                .unwrap();
                assert_eq!(p.expert_bpw, 1.5);
                assert_eq!(p.format, "exlr8-v4/k1p5/pmul1x-f16");
                assert_eq!(p.tier, Tier::Low);
                assert!(!p.reference_root_format);
                assert_eq!(p.source, "quantization_config.routed_experts (validated MC view)");
            }
        }
    }

    fn write_fitq2_precision_fixture(
        dir: &Path,
        config: &Value,
        manifest: &Value,
    ) {
        std::fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec(manifest).unwrap(),
        )
        .unwrap();
    }

    fn fitq2_qwen_config(layers: usize) -> Value {
        json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            },
            "text_config": {
                "num_hidden_layers": layers
            }
        })
    }

    fn fitq2_manifest(tensors: Value) -> Value {
        json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "partial": null,
                "snapshot": "2.0-dev",
                "a8_block_size": 128
            },
            "tensors": tensors
        })
    }

    #[test]
    fn fitq2_single_width_mixed_pair_and_three_code_lowbit_precision() {
        let cases: &[(&str, Value, f64, Tier)] = &[
            // Single-width K3.5 (fq3p5 -> 3.500 bpw -> MidLow)
            (
                "K3.5",
                json!({
                    "lm_head.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "head", "shape": [248320, 2048]},
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [8192, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    // MTP routed expert at higher bit-width must NOT pollute backbone precision
                    "mtp.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 2, "role": "expert", "shape": [2048, 512]}
                }),
                3.5,
                Tier::MidLow,
            ),
            // Mixed-pair 3bpw (50/50 fq2p5 + fq3p5 -> 3.000 bpw -> MidLow)
            (
                "3bpw",
                json!({
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.1.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.1.down_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq6", "layer": 2, "role": "expert", "shape": [512, 2048]}
                }),
                3.0,
                Tier::MidLow,
            ),
            // Mixed-pair 4bpw (50/50 fq3p5 + fq4p5 -> 4.000 bpw -> Mid)
            (
                "4bpw",
                json!({
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq4p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    "model.language_model.layers.1.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq4p5", "layer": 1, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.1.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq4p5", "layer": 1, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.1.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 1, "role": "expert", "shape": [2048, 512]}
                }),
                4.0,
                Tier::Mid,
            ),
            // 3-code low-bit 1.5bpw with parameter weighting (unequal shapes!)
            // 256x256 @ fq1p25 (65536 * 1.25) + 512x256 @ fq1p5 (131072 * 1.5) + 256x256 @ fq1p75 (65536 * 1.75)
            // = (1.25 + 2*1.5 + 1.75) / 4 = 1.500 -> Low
            (
                "3code-1.5bpw",
                json!({
                    "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq1p25", "layer": 0, "role": "expert", "shape": [256, 256]},
                    "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq1p5", "layer": 0, "role": "expert", "shape": [512, 256]},
                    "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq1p75", "layer": 0, "role": "expert", "shape": [256, 256]}
                }),
                1.5,
                Tier::Low,
            ),
        ];

        for (label, tensors, want_bpw, want_tier) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let cfg = fitq2_qwen_config(2);
            write_fitq2_precision_fixture(tmp.path(), &cfg, &fitq2_manifest(tensors.clone()));
            let p = resolve_in(
                "candidate/fitq2",
                Some(tmp.path()),
                &json!([]),
                "upstream/ref",
                None,
                tmp.path(),
            )
            .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            assert_eq!(p.format, "fitq", "{label}");
            assert!((p.expert_bpw - *want_bpw).abs() < 1e-12, "{label}: got {}", p.expert_bpw);
            assert_eq!(p.tier, *want_tier, "{label}");
            assert_eq!(p.source, "fitq_manifest.json: routed backbone experts", "{label}");
        }

        // NemoChonk-style `n_layers` config with `mtp_layers.0.experts.*` excluded.
        let nemo_dir = tempfile::tempdir().unwrap();
        let nemo_cfg = json!({
            "n_layers": 9,
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        let nemo_manifest = fitq2_manifest(json!({
            "layers.3.experts.0.w1.weight": {"kind": "packed", "code": "fq2p5", "layer": 3, "role": "expert", "shape": [256, 128]},
            "layers.3.experts.0.w2.weight": {"kind": "packed", "code": "fq2p5", "layer": 3, "role": "expert", "shape": [128, 256]},
            "layers.5.experts.1.w1.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [256, 128]},
            "layers.5.experts.1.w2.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [128, 256]},
            "mtp_layers.0.experts.0.w1.weight": {"kind": "packed", "code": "fq6", "layer": 9, "role": "expert", "shape": [256, 128]}
        }));
        write_fitq2_precision_fixture(nemo_dir.path(), &nemo_cfg, &nemo_manifest);
        let p = resolve_in("nemo/fitq2", Some(nemo_dir.path()), &json!([]), "ref", None, nemo_dir.path()).unwrap();
        assert_eq!(p.format, "fitq");
        assert_eq!(p.expert_bpw, 3.0);
        assert_eq!(p.tier, Tier::MidLow);
    }

    #[test]
    fn fitq2_precision_fails_closed_on_missing_or_invalid_manifests() {
        let cfg = fitq2_qwen_config(2);

        // Missing snapshot path fails closed.
        assert!(config_precision_in(&cfg, None).is_err());

        // Missing fitq_manifest.json fails closed.
        let empty = tempfile::tempdir().unwrap();
        std::fs::write(empty.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert!(config_precision_in(&cfg, Some(empty.path())).is_err());

        // Bad tile_order in config.json fails closed.
        let mut bad_cfg = cfg.clone();
        bad_cfg["quantization_config"]["tile_order"] = json!("output_major");
        assert!(config_precision_in(&bad_cfg, Some(empty.path())).is_err());

        // Unknown code fails closed.
        let unknown_code = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            unknown_code.path(),
            &cfg,
            &fitq2_manifest(json!({
                "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq99", "layer": 0, "role": "expert", "shape": [256, 256]}
            })),
        );
        assert!(config_precision_in(&cfg, Some(unknown_code.path())).is_err());

        // Exact kind on a routed expert fails closed.
        let exact_routed = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            exact_routed.path(),
            &cfg,
            &fitq2_manifest(json!({
                "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "exact", "dtype": "BF16", "layer": 0, "role": "expert", "shape": [256, 256]}
            })),
        );
        assert!(config_precision_in(&cfg, Some(exact_routed.path())).is_err());

        // Partial checkpoint fails closed.
        let partial = tempfile::tempdir().unwrap();
        let mut m = fitq2_manifest(json!({
            "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]}
        }));
        m["meta"]["partial"] = json!("experts-only");
        write_fitq2_precision_fixture(partial.path(), &cfg, &m);
        assert!(config_precision_in(&cfg, Some(partial.path())).is_err());

        // Zero routed backbone experts (only core/MTP) fails closed.
        let no_routed = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            no_routed.path(),
            &cfg,
            &fitq2_manifest(json!({
                "lm_head.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "head", "shape": [256, 256]},
                "mtp.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 256]}
            })),
        );
        assert!(config_precision_in(&cfg, Some(no_routed.path())).is_err());

        // Duplicate tensor key in fitq_manifest.json fails closed.
        let dup = tempfile::tempdir().unwrap();
        std::fs::write(dup.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        std::fs::write(
            dup.path().join("fitq_manifest.json"),
            r#"{"format":"FITQ","version":2,"tile_order":"input_major","meta":{"partial":null},"tensors":{"model.layers.0.mlp.experts.0.down_proj.weight":{"kind":"packed","code":"fq3p5","layer":0,"shape":[256,256]},"model.layers.0.mlp.experts.0.down_proj.weight":{"kind":"packed","code":"fq3p5","layer":0,"shape":[256,256]}}}"#,
        )
        .unwrap();
        assert!(config_precision_in(&cfg, Some(dup.path())).is_err());
    }
}
