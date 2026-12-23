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

/// Expected FITQ 2.0 backbone coverage derived from `config.json` / `params.json`.
enum FitqExpectation {
    Routed(FitqRoutedExpectation),
    Dense(FitqDenseExpectation),
}

struct FitqDenseExpectation {
    backbone_layers: usize,
}

/// Expected routed backbone expert coverage derived from `config.json` / `params.json`
/// (reusing the registered family planner's `ModelSpec` when available, with strict
/// config-level rules otherwise).
struct FitqRoutedExpectation {
    backbone_layers: usize,
    routed_layers: std::collections::BTreeSet<usize>,
    num_experts: usize,
    gated: bool,
    /// Optional `(expert_hidden, expert_intermediate)` when both dimensions are declared.
    shape_dims: Option<(usize, usize)>,
}

fn has_moe_config_indicators(config: &Value, text_config: &Value) -> bool {
    const MOE_KEYS: &[&str] = &[
        "hybrid_layer_pattern",
        "num_experts",
        "n_routed_experts",
        "num_local_experts",
        "moe",
        "moe_intermediate_size",
        "routed_expert_hidden_size",
        "moe_latent_dim",
        "mlp_layer_types",
        "moe_layer_freq",
        "decoder_sparse_step",
        "mlp_only_layers",
        "first_k_dense_replace",
        "num_dense_blocks",
        "num_experts_per_tok",
        "top_k_experts",
        "routed_scaling_factor",
        "moe_layer_list",
    ];
    for doc in [text_config, config] {
        if MOE_KEYS
            .iter()
            .any(|k| doc.get(*k).is_some_and(|v| !v.is_null()))
        {
            return true;
        }
        if doc
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                let lower = s.to_ascii_lowercase();
                lower.contains("moe")
                    || matches!(
                        lower.as_str(),
                        "deepseek_v4"
                            | "deepseek_v41"
                            | "glm5_next"
                            | "mimo_v2"
                            | "mimo_v2_flash"
                            | "qwen4_exp"
                            | "step5"
                            | "step5_vl"
                            | "mistral_large4"
                            | "kimi_k3"
                            | "kimi_k31"
                            | "inkling2"
                            | "inkling2_loop"
                            | "minimax_m3_vl"
                            | "muse_spark"
                            | "ergo"
                            | "hy_v4_vl"
                            | "hy_v4_flash"
                            | "nemochonk"
                    )
            })
        {
            return true;
        }
        if doc
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|v| {
                    v.as_str()
                        .is_some_and(|s| s.to_ascii_lowercase().contains("moe"))
                })
            })
        {
            return true;
        }
    }
    false
}

fn backbone_name_layer(name: &str) -> Option<usize> {
    for (prefix, dot_prefix) in [
        ("layers.", ".layers."),
        ("blocks.", ".blocks."),
        ("h.", ".h."),
    ] {
        if let Some(tail) = name.strip_prefix(prefix) {
            return tail.split('.').next()?.parse().ok();
        }
        if let Some((_, tail)) = name.split_once(dot_prefix) {
            return tail.split('.').next()?.parse().ok();
        }
    }
    None
}

fn positive_usize(value: Option<&Value>, label: &str) -> Result<Option<usize>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| Error::Invalid(format!("FITQ 2.0 invalid {label}: {v}")))?;
            Ok(Some(n))
        }
    }
}

fn nonneg_usize(value: Option<&Value>, label: &str) -> Result<Option<usize>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::Invalid(format!("FITQ 2.0 invalid {label}: {v}")))?;
            Ok(Some(n))
        }
    }
}

fn nemochonk_pattern_routed_layers(
    pattern: &str,
    backbone_layers: usize,
) -> Result<std::collections::BTreeSet<usize>> {
    let bytes = pattern.as_bytes();
    if bytes.len() != backbone_layers {
        return Err(Error::Invalid(format!(
            "FITQ 2.0 hybrid_layer_pattern length {} != n_layers {backbone_layers}",
            bytes.len()
        )));
    }
    let mut routed = std::collections::BTreeSet::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !matches!(bytes[i], b'M' | b'*') {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 hybrid_layer_pattern[{i}]={:?} is not a mixer ('M' or '*')",
                bytes[i] as char
            )));
        }
        match bytes.get(i + 1) {
            Some(b'E') => {
                routed.insert(i);
                i += 2;
            }
            Some(b'-') => {
                i += 2;
            }
            Some(b'M' | b'*') | None => {
                i += 1;
            }
            Some(&other) => {
                return Err(Error::Invalid(format!(
                    "FITQ 2.0 hybrid_layer_pattern[{}]={:?} is an unknown token",
                    i + 1,
                    other as char
                )));
            }
        }
    }
    Ok(routed)
}

fn fitq_expectation(snapshot: &Path, config: &Value) -> Result<FitqExpectation> {
    use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
    use cuteafd_loader_plan::plan::spec::FfnKind;
    use std::collections::{BTreeMap, BTreeSet};

    let text_config = config.get("text_config").unwrap_or(config);
    let backbone_layers = positive_usize(
        text_config
            .get("num_hidden_layers")
            .or_else(|| text_config.get("n_layers")),
        "num_hidden_layers / n_layers",
    )?
    .ok_or_else(|| Error::Invalid("FITQ 2.0 num_hidden_layers / n_layers missing".into()))?;

    let expert_hidden = positive_usize(
        text_config
            .pointer("/moe/expert_latent_dim")
            .or_else(|| text_config.get("routed_expert_hidden_size"))
            .or_else(|| text_config.get("moe_latent_dim"))
            .or_else(|| text_config.get("hidden_size")),
        "expert hidden size",
    )?;
    let expert_inter = positive_usize(
        text_config
            .pointer("/moe/expert_hidden_dim")
            .or_else(|| text_config.get("moe_intermediate_size")),
        "moe intermediate size",
    )?;
    let shape_dims = expert_hidden.zip(expert_inter);
    let has_moe_indicators = has_moe_config_indicators(config, text_config);

    // 1. Reuse the registered planner family's canonical `ModelSpec` / `LaunchDescription`
    //    whenever the checkpoint matches a registered family.
    let probe = Checkpoint {
        view: None,
        snapshot: snapshot.to_path_buf(),
        config: config.clone(),
        quantize_config: None,
        weight_map: BTreeMap::new(),
        tensors: Vec::new(),
        missing_shards: Vec::new(),
        shard_bytes: 0,
    };
    let mut detected_registered_family: Option<&'static str> = None;
    if let Some(family) = cuteafd_loader::plan::family_registry::detect(&probe) {
        if matches!(family.id(), "dflash2" | "dspark") {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 checkpoint matches drafter family {}",
                family.id()
            )));
        }
        detected_registered_family = Some(family.id());
        if let Ok(model) = family.open(&probe) {
            let spec = model.spec();
            let Some(moe) = spec.moe.as_ref() else {
                if spec.layers.iter().any(|l| l.ffn == FfnKind::Moe) || has_moe_indicators {
                    return Err(Error::Invalid(format!(
                        "FITQ 2.0 dense family {} declares inconsistent MoE layers/config",
                        family.id()
                    )));
                }
                return Ok(FitqExpectation::Dense(FitqDenseExpectation {
                    backbone_layers,
                }));
            };
            let mut routed_layers = BTreeSet::new();
            let mut first_spec_layer = None;
            for layer in 0..backbone_layers {
                if let Some(spec_layer) = family.spark_layer_to_spec_layer(spec, layer) {
                    if spec
                        .layers
                        .get(spec_layer)
                        .is_some_and(|l| l.ffn == FfnKind::Moe)
                    {
                        routed_layers.insert(layer);
                        first_spec_layer.get_or_insert(spec_layer);
                    }
                }
            }
            if routed_layers.is_empty() || moe.experts == 0 {
                return Err(Error::Invalid(format!(
                    "FITQ 2.0 family {} resolved zero routed backbone experts",
                    family.id()
                )));
            }
            let gated = if family.id() == "nemochonk" {
                false
            } else {
                first_spec_layer
                    .and_then(|s| model.activation(s, false))
                    .map_or(true, |act| act.is_gated())
            };
            return Ok(FitqExpectation::Routed(FitqRoutedExpectation {
                backbone_layers,
                routed_layers,
                num_experts: moe.experts,
                gated,
                shape_dims,
            }));
        }
        if let Ok(desc) = family.launch_description(config) {
            if desc
                .last_expert_layer
                .is_some_and(|last| desc.first_expert_layer > last)
            {
                if has_moe_indicators {
                    return Err(Error::Invalid(format!(
                        "FITQ 2.0 dense family {} declares inconsistent MoE config fields",
                        family.id()
                    )));
                }
                return Ok(FitqExpectation::Dense(FitqDenseExpectation {
                    backbone_layers,
                }));
            }
            // Registered MoE family: must resolve routed experts via config rules below,
            // never fall back to dense.
        }
    } else if let Some((family, desc)) = cuteafd_loader::plan::family_registry::registry()
        .iter()
        .find_map(|f| f.launch_description(config).ok().map(|d| (*f, d)))
    {
        if matches!(family.id(), "dflash2" | "dspark") {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 checkpoint matches drafter family {}",
                family.id()
            )));
        }
        detected_registered_family = Some(family.id());
        if desc
            .last_expert_layer
            .is_some_and(|last| desc.first_expert_layer > last)
        {
            if has_moe_indicators {
                return Err(Error::Invalid(format!(
                    "FITQ 2.0 dense family {} declares inconsistent MoE config fields",
                    family.id()
                )));
            }
            return Ok(FitqExpectation::Dense(FitqDenseExpectation {
                backbone_layers,
            }));
        }
    }

    // 2. Unregistered dense models (no MoE indicators and not a broken registered family config).
    if !has_moe_indicators {
        if let Some(family_id) = detected_registered_family {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 registered family {family_id} config missing required geometry or MoE fields"
            )));
        }
        return Ok(FitqExpectation::Dense(FitqDenseExpectation {
            backbone_layers,
        }));
    }

    // 3. Config-driven MoE rules (covering Qwen4 MoE native FITQ 2.0 where `Family::open`
    //    defers to `Qwen4Fitq2Catalog`, minimal synthetic configs, and unregistered MoE models).
    if let Some(pattern) = text_config.get("hybrid_layer_pattern").and_then(Value::as_str) {
        let routed_layers = nemochonk_pattern_routed_layers(pattern, backbone_layers)?;
        let num_experts = positive_usize(
            text_config.pointer("/moe/num_experts"),
            "moe.num_experts",
        )?
        .ok_or_else(|| Error::Invalid("FITQ 2.0 NemoChonk config missing moe.num_experts".into()))?;
        if routed_layers.is_empty() {
            return Err(Error::Invalid(
                "FITQ 2.0 hybrid_layer_pattern declares zero MoE layers".into(),
            ));
        }
        return Ok(FitqExpectation::Routed(FitqRoutedExpectation {
            backbone_layers,
            routed_layers,
            num_experts,
            gated: false,
            shape_dims,
        }));
    }

    let num_experts = positive_usize(
        text_config
            .get("num_experts")
            .or_else(|| text_config.get("n_routed_experts"))
            .or_else(|| text_config.get("num_local_experts"))
            .or_else(|| text_config.pointer("/moe/num_experts")),
        "num_experts / n_routed_experts",
    )?
    .ok_or_else(|| {
        Error::Invalid(
            "FITQ 2.0 config missing num_experts / n_routed_experts / num_local_experts".into(),
        )
    })?;

    let first_dense = nonneg_usize(
        text_config
            .get("first_k_dense_replace")
            .or_else(|| text_config.get("num_dense_blocks")),
        "first_k_dense_replace / num_dense_blocks",
    )?;

    let mut routed_layers = BTreeSet::new();
    if let Some(mlp_types) = text_config.get("mlp_layer_types").filter(|v| !v.is_null()) {
        let arr = mlp_types
            .as_array()
            .ok_or_else(|| Error::Invalid("FITQ 2.0 mlp_layer_types must be an array".into()))?;
        if arr.len() != backbone_layers {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 mlp_layer_types length {} != num_hidden_layers {backbone_layers}",
                arr.len()
            )));
        }
        for (layer, entry) in arr.iter().enumerate() {
            match entry.as_str() {
                Some("sparse") => {
                    routed_layers.insert(layer);
                }
                Some("dense") => {}
                _ => {
                    return Err(Error::Invalid(format!(
                        "FITQ 2.0 invalid mlp_layer_types[{layer}]={entry}"
                    )));
                }
            }
        }
        if let Some(first_k) = first_dense {
            let leading_dense = arr.iter().take_while(|e| e.as_str() == Some("dense")).count();
            if leading_dense != first_k {
                return Err(Error::Invalid(format!(
                    "FITQ 2.0 mlp_layer_types ({leading_dense} dense) disagrees with first_k_dense_replace ({first_k})"
                )));
            }
        }
    } else if let Some(freq) = text_config.get("moe_layer_freq").filter(|v| !v.is_null()) {
        if let Some(arr) = freq.as_array() {
            if arr.len() != backbone_layers {
                return Err(Error::Invalid(format!(
                    "FITQ 2.0 moe_layer_freq length {} != num_hidden_layers {backbone_layers}",
                    arr.len()
                )));
            }
            for (layer, entry) in arr.iter().enumerate() {
                match entry.as_u64() {
                    Some(1) => {
                        routed_layers.insert(layer);
                    }
                    Some(0) => {}
                    _ => {
                        return Err(Error::Invalid(format!(
                            "FITQ 2.0 invalid moe_layer_freq[{layer}]={entry}"
                        )));
                    }
                }
            }
        } else if let Some(step) = freq
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
        {
            let first = first_dense.unwrap_or(0);
            for layer in first..backbone_layers {
                if layer % step == 0 {
                    routed_layers.insert(layer);
                }
            }
        } else {
            return Err(Error::Invalid(format!(
                "FITQ 2.0 invalid moe_layer_freq {freq}"
            )));
        }
    } else {
        let first = first_dense.unwrap_or(0);
        let sparse_step =
            positive_usize(text_config.get("decoder_sparse_step"), "decoder_sparse_step")?
                .unwrap_or(1);
        let mut dense_only = BTreeSet::new();
        if let Some(arr) = text_config.get("mlp_only_layers").filter(|v| !v.is_null()) {
            let list = arr.as_array().ok_or_else(|| {
                Error::Invalid("FITQ 2.0 mlp_only_layers must be an array".into())
            })?;
            for entry in list {
                let layer = entry
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        Error::Invalid(format!("FITQ 2.0 invalid mlp_only_layers entry {entry}"))
                    })?;
                dense_only.insert(layer);
            }
        }
        // HF Qwen MoE convention (`qwen2_moe`, `qwen3_moe`, `qwen3_next`,
        // `qwen3_vl_moe`, `qwen3_omni_moe`; also `nllb_moe`): layer indices are
        // 0-based in `mlp_only_layers`, while `decoder_sparse_step` tests
        // `(layer_idx + 1) % decoder_sparse_step == 0` (unlike scalar
        // `moe_layer_freq` above, which tests `layer % step == 0`).
        for layer in first..backbone_layers {
            if (layer + 1) % sparse_step == 0 && !dense_only.contains(&layer) {
                routed_layers.insert(layer);
            }
        }
    }
    if routed_layers.is_empty() {
        return Err(Error::Invalid(
            "FITQ 2.0 config declares zero routed MoE backbone layers".into(),
        ));
    }

    let model_type = text_config
        .get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let act = text_config
        .get("ffn_type")
        .or_else(|| text_config.get("moe_hidden_act"))
        .or_else(|| text_config.get("hidden_act"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let ungated = matches!(model_type.as_str(), "ergo" | "nemochonk")
        || text_config.pointer("/moe/expert_latent_dim").is_some()
        || act.contains("relu2")
        || act.contains("squared_relu");

    Ok(FitqExpectation::Routed(FitqRoutedExpectation {
        backbone_layers,
        routed_layers,
        num_experts,
        gated: !ungated,
        shape_dims,
    }))
}

/// Parameter-weighted backbone bpw streamed from `fitq_manifest.json`.
/// For MoE checkpoints, tracks routed backbone experts only (excluding MTP/draft
/// layers, dense core, LM head, signs, and exact tensors) and validates complete
/// layer, expert, and projection coverage fail-closed. For dense checkpoints,
/// tracks quantized backbone core tensors (excluding MTP/draft, LM head/non-backbone,
/// signs, and exact tensors), rejects unexpected routed expert tensors, and validates
/// complete backbone layer coverage fail-closed.
fn fitq_bpw(snapshot: &Path, config: &Value) -> Result<(f64, String)> {
    use cuteafd_loader_io::formats::{
        exl3_contract::{mtp, routed},
        fitq2::{
            check_slice, fitq2_code_tile_bytes, FITQ2_PLAIN8_TILE_BYTES, MANIFEST,
        },
    };
    use serde::de::{Error as _, IgnoredAny, MapAccess, Visitor};

    const BIT_GATE: u8 = 0b001;
    const BIT_UP: u8 = 0b010;
    const BIT_DOWN: u8 = 0b100;

    let expectation = fitq_expectation(snapshot, config)?;
    let layer_index_map: std::collections::BTreeMap<usize, usize> = match &expectation {
        FitqExpectation::Routed(expected) => expected
            .routed_layers
            .iter()
            .copied()
            .enumerate()
            .map(|(slot, layer)| (layer, slot))
            .collect(),
        FitqExpectation::Dense(_) => std::collections::BTreeMap::new(),
    };

    #[derive(Deserialize)]
    struct FitqTensorEntry {
        kind: String,
        shape: Vec<usize>,
        layer: i64,
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        role: Option<String>,
    }

    fn linear_tile_bytes(
        name: &str,
        entry: &FitqTensorEntry,
        context_label: &str,
    ) -> std::result::Result<usize, String> {
        match entry.kind.as_str() {
            "packed" => {
                let code = entry.code.as_deref().ok_or_else(|| {
                    format!("{MANIFEST}: {name} packed {context_label} tensor missing code")
                })?;
                if code == "plain8" {
                    return Err(format!(
                        "{MANIFEST}: {name} packed tensor cannot declare code plain8"
                    ));
                }
                fitq2_code_tile_bytes(code).ok_or_else(|| {
                    format!("{MANIFEST}: {name} unsupported FITQ 2.0 code {code}")
                })
            }
            "plain8" => {
                if entry.code.is_some() {
                    return Err(format!(
                        "{MANIFEST}: {name} plain8 tensor cannot declare packed code"
                    ));
                }
                Ok(FITQ2_PLAIN8_TILE_BYTES)
            }
            other => Err(format!(
                "{MANIFEST}: {name} unsupported {context_label} tensor kind {other}"
            )),
        }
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

    enum FitqStats {
        Routed {
            total_tiles: u128,
            total_tile_bytes: u128,
            coverage: Vec<Vec<u8>>,
        },
        Dense {
            total_tiles: u128,
            total_tile_bytes: u128,
            covered_layers: Vec<bool>,
        },
    }
    struct TensorsSeed<'a> {
        expectation: &'a FitqExpectation,
        layer_index_map: &'a std::collections::BTreeMap<usize, usize>,
    }
    impl<'de> serde::de::DeserializeSeed<'de> for TensorsSeed<'_> {
        type Value = FitqStats;
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<Self::Value, D::Error> {
            struct TensorsVisitor<'a> {
                expectation: &'a FitqExpectation,
                layer_index_map: &'a std::collections::BTreeMap<usize, usize>,
            }
            impl<'de> Visitor<'de> for TensorsVisitor<'_> {
                type Value = FitqStats;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("FITQ 2.0 manifest tensors object")
                }
                fn visit_map<M: MapAccess<'de>>(
                    self,
                    mut map: M,
                ) -> std::result::Result<FitqStats, M::Error> {
                    match self.expectation {
                        FitqExpectation::Routed(expected) => {
                            let mut total_tiles = 0u128;
                            let mut total_tile_bytes = 0u128;
                            let mut coverage =
                                vec![vec![0u8; expected.num_experts]; self.layer_index_map.len()];
                            let mut seen = std::collections::HashSet::new();
                            while let Some(name) = map.next_key::<String>()? {
                                if !seen.insert(name.clone()) {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: duplicate tensor record {name}"
                                    )));
                                }
                                if !routed(&name) || mtp(&name, expected.backbone_layers) {
                                    let _: IgnoredAny = map.next_value()?;
                                    continue;
                                }
                                let entry: FitqTensorEntry = map.next_value()?;
                                // Hy4-flash names an expert's input signs like the expert itself.
                                if entry.kind == "signs" {
                                    if entry.code.is_some() {
                                        return Err(M::Error::custom(format!(
                                            "{MANIFEST}: {name} signs tensor cannot declare packed code"
                                        )));
                                    }
                                    continue;
                                }
                                if entry.layer < 0
                                    || (entry.layer as usize) >= expected.backbone_layers
                                {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: routed backbone tensor {name} has out-of-range layer {} (backbone_layers={})",
                                        entry.layer, expected.backbone_layers
                                    )));
                                }
                                let layer = entry.layer as usize;
                                let name_layer = name
                                    .strip_prefix("layers.")
                                    .or_else(|| name.split_once(".layers.").map(|(_, tail)| tail))
                                    .and_then(|tail| tail.split('.').next()?.parse::<usize>().ok());
                                if name_layer != Some(layer) {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: routed tensor {name} layer field ({layer}) disagrees with tensor name ({name_layer:?})"
                                    )));
                                }
                                let Some(&layer_slot) = self.layer_index_map.get(&layer) else {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: unexpected routed tensor {name} in non-MoE layer {layer}"
                                    )));
                                };
                                let (_, tail) = name.split_once(".experts.").ok_or_else(|| {
                                    M::Error::custom(format!(
                                        "{MANIFEST}: {name} missing .experts. segment"
                                    ))
                                })?;
                                let (expert_str, proj_raw) = tail.split_once('.').ok_or_else(|| {
                                    M::Error::custom(format!(
                                        "{MANIFEST}: {name} missing expert projection"
                                    ))
                                })?;
                                let expert: usize = expert_str.parse().map_err(|_| {
                                    M::Error::custom(format!(
                                        "{MANIFEST}: {name} invalid routed expert index {expert_str:?}"
                                    ))
                                })?;
                                if expert >= expected.num_experts {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} expert {expert} >= num_experts {}",
                                        expected.num_experts
                                    )));
                                }
                                let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
                                let (proj_bits, is_down, is_fused) = if expected.gated {
                                    match proj {
                                        "gate_proj" | "gate" | "w1" => (BIT_GATE, false, false),
                                        "up_proj" | "up" | "w3" => (BIT_UP, false, false),
                                        "gate_up_proj" | "gate_up" => {
                                            (BIT_GATE | BIT_UP, false, true)
                                        }
                                        "down_proj" | "down" | "w2" => (BIT_DOWN, true, false),
                                        other => {
                                            return Err(M::Error::custom(format!(
                                                "{MANIFEST}: {name} unknown gated routed projection {other:?}"
                                            )));
                                        }
                                    }
                                } else {
                                    match proj {
                                        "up_proj" | "up" | "w1" => (BIT_UP, false, false),
                                        "down_proj" | "down" | "w2" => (BIT_DOWN, true, false),
                                        other => {
                                            return Err(M::Error::custom(format!(
                                                "{MANIFEST}: {name} unexpected ungated routed projection {other:?}"
                                            )));
                                        }
                                    }
                                };

                                let [n, k] = entry.shape.as_slice() else {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} invalid linear shape {:?}",
                                        entry.shape
                                    )));
                                };
                                check_slice(*n, *k).map_err(|e| {
                                    M::Error::custom(format!("{MANIFEST}: {name}: {e}"))
                                })?;
                                if is_fused {
                                    if *n % 2 != 0 {
                                        return Err(M::Error::custom(format!(
                                            "{MANIFEST}: {name} fused gate_up_proj has odd N={n}"
                                        )));
                                    }
                                    check_slice(*n / 2, *k).map_err(|e| {
                                        M::Error::custom(format!(
                                            "{MANIFEST}: {name} fused half: {e}"
                                        ))
                                    })?;
                                }
                                if let Some((hidden, inter)) = expected.shape_dims {
                                    let want = if is_down {
                                        [hidden, inter]
                                    } else if is_fused {
                                        [inter * 2, hidden]
                                    } else {
                                        [inter, hidden]
                                    };
                                    if [*n, *k] != want {
                                        return Err(M::Error::custom(format!(
                                            "{MANIFEST}: {name} shape [{n}, {k}] != expected {want:?}"
                                        )));
                                    }
                                }

                                let slot = &mut coverage[layer_slot][expert];
                                if (*slot & proj_bits) != 0 {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} duplicates or conflicts with another projection for layer {layer} expert {expert}"
                                    )));
                                }
                                *slot |= proj_bits;

                                let tile_bytes = linear_tile_bytes(&name, &entry, "routed")
                                    .map_err(M::Error::custom)?;
                                let tiles = ((*n / 16) as u128)
                                    .checked_mul((*k / 16) as u128)
                                    .ok_or_else(|| {
                                        M::Error::custom("FITQ 2.0 tile count overflow")
                                    })?;
                                total_tiles = total_tiles.checked_add(tiles).ok_or_else(|| {
                                    M::Error::custom("FITQ 2.0 tile sum overflow")
                                })?;
                                total_tile_bytes = total_tile_bytes
                                    .checked_add(
                                        tiles.checked_mul(tile_bytes as u128).ok_or_else(|| {
                                            M::Error::custom("FITQ 2.0 weighted tile overflow")
                                        })?,
                                    )
                                    .ok_or_else(|| {
                                        M::Error::custom("FITQ 2.0 weighted tile sum overflow")
                                    })?;
                            }
                            Ok(FitqStats::Routed {
                                total_tiles,
                                total_tile_bytes,
                                coverage,
                            })
                        }
                        FitqExpectation::Dense(dense) => {
                            let mut total_tiles = 0u128;
                            let mut total_tile_bytes = 0u128;
                            let mut covered_layers = vec![false; dense.backbone_layers];
                            let mut seen = std::collections::HashSet::new();
                            while let Some(name) = map.next_key::<String>()? {
                                if !seen.insert(name.clone()) {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: duplicate tensor record {name}"
                                    )));
                                }
                                if mtp(&name, dense.backbone_layers) {
                                    let _: IgnoredAny = map.next_value()?;
                                    continue;
                                }
                                let entry: FitqTensorEntry = map.next_value()?;
                                if routed(&name) || entry.role.as_deref() == Some("expert") {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: dense model manifest contains unexpected routed expert tensor {name}"
                                    )));
                                }
                                match entry.kind.as_str() {
                                    "exact" | "signs" => {
                                        if entry.code.is_some() {
                                            return Err(M::Error::custom(format!(
                                                "{MANIFEST}: {name} {} tensor cannot declare packed code",
                                                entry.kind
                                            )));
                                        }
                                        if entry.layer < -1 {
                                            return Err(M::Error::custom(format!(
                                                "{MANIFEST}: {name} has invalid layer {}",
                                                entry.layer
                                            )));
                                        }
                                        continue;
                                    }
                                    "packed" | "plain8" => {}
                                    other => {
                                        return Err(M::Error::custom(format!(
                                            "{MANIFEST}: {name} unsupported dense tensor kind {other}"
                                        )));
                                    }
                                }
                                let [n, k] = entry.shape.as_slice() else {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: {name} invalid linear shape {:?}",
                                        entry.shape
                                    )));
                                };
                                check_slice(*n, *k).map_err(|e| {
                                    M::Error::custom(format!("{MANIFEST}: {name}: {e}"))
                                })?;
                                let tile_bytes = linear_tile_bytes(&name, &entry, "dense")
                                    .map_err(M::Error::custom)?;
                                if entry.layer < -1 {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: dense tensor {name} has invalid layer {}",
                                        entry.layer
                                    )));
                                }
                                if entry.layer == -1 {
                                    if entry.role.as_deref() == Some("core") {
                                        return Err(M::Error::custom(format!(
                                            "{MANIFEST}: dense core tensor {name} cannot have layer -1"
                                        )));
                                    }
                                    // Non-backbone quantized tensors (e.g. lm_head or vision) do not
                                    // choose the dense backbone core tier.
                                    continue;
                                }
                                let layer = entry.layer as usize;
                                if layer >= dense.backbone_layers {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: dense backbone tensor {name} has out-of-range layer {layer} (backbone_layers={})",
                                        dense.backbone_layers
                                    )));
                                }
                                let name_layer = backbone_name_layer(&name);
                                if name_layer != Some(layer) {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: dense tensor {name} layer field ({layer}) disagrees with tensor name ({name_layer:?})"
                                    )));
                                }
                                if matches!(
                                    entry.role.as_deref(),
                                    Some("head" | "signs" | "native" | "table")
                                ) {
                                    return Err(M::Error::custom(format!(
                                        "{MANIFEST}: dense backbone quantized tensor {name} has invalid role {:?}",
                                        entry.role
                                    )));
                                }
                                covered_layers[layer] = true;
                                let tiles = ((*n / 16) as u128)
                                    .checked_mul((*k / 16) as u128)
                                    .ok_or_else(|| {
                                        M::Error::custom("FITQ 2.0 tile count overflow")
                                    })?;
                                total_tiles = total_tiles.checked_add(tiles).ok_or_else(|| {
                                    M::Error::custom("FITQ 2.0 tile sum overflow")
                                })?;
                                total_tile_bytes = total_tile_bytes
                                    .checked_add(
                                        tiles.checked_mul(tile_bytes as u128).ok_or_else(|| {
                                            M::Error::custom("FITQ 2.0 weighted tile overflow")
                                        })?,
                                    )
                                    .ok_or_else(|| {
                                        M::Error::custom("FITQ 2.0 weighted tile sum overflow")
                                    })?;
                            }
                            Ok(FitqStats::Dense {
                                total_tiles,
                                total_tile_bytes,
                                covered_layers,
                            })
                        }
                    }
                }
            }
            de.deserialize_map(TensorsVisitor {
                expectation: self.expectation,
                layer_index_map: self.layer_index_map,
            })
        }
    }

    struct FitqTop {
        format: Option<String>,
        version: Option<u64>,
        tile_order: Option<String>,
        meta: Option<MetaCheck>,
        stats: Option<FitqStats>,
    }
    struct TopVisitor<'a> {
        expectation: &'a FitqExpectation,
        layer_index_map: &'a std::collections::BTreeMap<usize, usize>,
    }
    impl<'de> Visitor<'de> for TopVisitor<'_> {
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
                            expectation: self.expectation,
                            layer_index_map: self.layer_index_map,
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
            "FITQ 2.0 precision requires readable {MANIFEST} at {}: {e}",
            path.display()
        ))
    })?;
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    let top = de
        .deserialize_map(TopVisitor {
            expectation: &expectation,
            layer_index_map: &layer_index_map,
        })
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
    match (&expectation, stats) {
        (
            FitqExpectation::Routed(expected),
            FitqStats::Routed {
                total_tiles,
                total_tile_bytes,
                coverage,
            },
        ) => {
            if total_tiles == 0 {
                return Err(Error::Invalid(format!(
                    "{MANIFEST}: contains no routed backbone FITQ 2.0 experts"
                )));
            }
            let required_mask: u8 = if expected.gated {
                BIT_GATE | BIT_UP | BIT_DOWN
            } else {
                BIT_UP | BIT_DOWN
            };
            for (&layer, &slot) in &layer_index_map {
                for (expert, &mask) in coverage[slot].iter().enumerate() {
                    if mask != required_mask {
                        let mut missing = Vec::new();
                        if expected.gated && (mask & BIT_GATE) == 0 {
                            missing.push("gate_proj");
                        }
                        if (mask & BIT_UP) == 0 {
                            missing.push(if expected.gated { "up_proj" } else { "up_proj/w1" });
                        }
                        if (mask & BIT_DOWN) == 0 {
                            missing.push(if expected.gated { "down_proj" } else { "down_proj/w2" });
                        }
                        return Err(Error::Invalid(format!(
                            "{MANIFEST}: incomplete routed backbone expert coverage at layer {layer} expert {expert} (missing {})",
                            missing.join(", ")
                        )));
                    }
                }
            }
            // Each 16x16 tile has 256 weights = 32 bytes per bit-per-weight.
            let bpw = (total_tile_bytes as f64) / (32.0 * (total_tiles as f64));
            Ok((bpw, format!("{MANIFEST}: routed backbone experts")))
        }
        (
            FitqExpectation::Dense(_),
            FitqStats::Dense {
                total_tiles,
                total_tile_bytes,
                covered_layers,
            },
        ) => {
            if total_tiles == 0 {
                return Err(Error::Invalid(format!(
                    "{MANIFEST}: contains no quantized dense backbone FITQ 2.0 tensors"
                )));
            }
            if let Some(layer) = covered_layers.iter().position(|&covered| !covered) {
                return Err(Error::Invalid(format!(
                    "{MANIFEST}: incomplete dense backbone coverage at layer {layer}"
                )));
            }
            // Each 16x16 tile has 256 weights = 32 bytes per bit-per-weight.
            let bpw = (total_tile_bytes as f64) / (32.0 * (total_tiles as f64));
            Ok((bpw, format!("{MANIFEST}: dense backbone core")))
        }
        _ => unreachable!("FITQ 2.0 stats kind always matches expectation"),
    }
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
                    "FITQ 2.0 precision requires snapshot fitq_manifest.json".into(),
                )
            })?;
            let (fitq_bpw, fitq_source) = fitq_bpw(snapshot, config)?;
            source = fitq_source;
            (fitq_bpw, "fitq")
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

    fn fitq2_qwen_config(layers: usize, experts: usize) -> Value {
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
                "num_hidden_layers": layers,
                "num_experts": experts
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
        let cases: &[(&str, usize, usize, Value, f64, Tier)] = &[
            // Single-width K3.5 (fq3p5 -> 3.500 bpw -> MidLow)
            (
                "K3.5",
                1,
                1,
                json!({
                    "lm_head.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "head", "shape": [248320, 2048]},
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [8192, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    // MTP routed expert at higher bit-width must NOT pollute backbone precision
                    "mtp.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "expert", "shape": [2048, 512]}
                }),
                3.5,
                Tier::MidLow,
            ),
            // Mixed-pair 3bpw (50/50 fq2p5 + fq3p5 -> 3.000 bpw -> MidLow)
            (
                "3bpw",
                1,
                2,
                json!({
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.1.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                    "model.language_model.layers.0.mlp.experts.1.down_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [2048, 512]},
                    "mtp.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "expert", "shape": [512, 2048]}
                }),
                3.0,
                Tier::MidLow,
            ),
            // Mixed-pair 4bpw (50/50 fq3p5 + fq4p5 -> 4.000 bpw -> Mid)
            (
                "4bpw",
                2,
                1,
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
                1,
                1,
                json!({
                    "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq1p25", "layer": 0, "role": "expert", "shape": [256, 256]},
                    "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq1p5", "layer": 0, "role": "expert", "shape": [512, 256]},
                    "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq1p75", "layer": 0, "role": "expert", "shape": [256, 256]}
                }),
                1.5,
                Tier::Low,
            ),
            // Fused gate_up_proj + down_proj covers all 3 gated projections cleanly.
            (
                "fused-gate-up",
                1,
                1,
                json!({
                    "model.layers.0.mlp.experts.0.gate_up_proj.weight": {"kind": "packed", "code": "fq3", "layer": 0, "role": "expert", "shape": [1024, 512]},
                    "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq4p5", "layer": 0, "role": "expert", "shape": [512, 512]}
                }),
                3.5,
                Tier::MidLow,
            ),
        ];

        for (label, layers, experts, tensors, want_bpw, want_tier) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let cfg = fitq2_qwen_config(*layers, *experts);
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

        // NemoChonk-style `n_layers` + `hybrid_layer_pattern` ungated config with
        // `mtp_layers.0.experts.*` excluded (MoE blocks at mixer sublayers 3 and 5).
        let nemo_dir = tempfile::tempdir().unwrap();
        let nemo_cfg = json!({
            "n_layers": 9,
            "hybrid_layer_pattern": "M-MME*E*M",
            "moe": {
                "num_experts": 2,
                "expert_latent_dim": 128,
                "expert_hidden_dim": 256
            },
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
            "layers.3.experts.1.w1.weight": {"kind": "packed", "code": "fq2p5", "layer": 3, "role": "expert", "shape": [256, 128]},
            "layers.3.experts.1.w2.weight": {"kind": "packed", "code": "fq2p5", "layer": 3, "role": "expert", "shape": [128, 256]},
            "layers.5.experts.0.w1.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [256, 128]},
            "layers.5.experts.0.w2.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [128, 256]},
            "layers.5.experts.1.w1.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [256, 128]},
            "layers.5.experts.1.w2.weight": {"kind": "packed", "code": "fq3p5", "layer": 5, "role": "expert", "shape": [128, 256]},
            "mtp_layers.0.experts.0.w1.weight": {"kind": "packed", "code": "fq6", "layer": 9, "role": "expert", "shape": [256, 128]}
        }));
        write_fitq2_precision_fixture(nemo_dir.path(), &nemo_cfg, &nemo_manifest);
        let p = resolve_in("nemo/fitq2", Some(nemo_dir.path()), &json!([]), "ref", None, nemo_dir.path()).unwrap();
        assert_eq!(p.format, "fitq");
        assert_eq!(p.expert_bpw, 3.0);
        assert_eq!(p.tier, Tier::MidLow);

        // GLM Flash-style `first_k_dense_replace` config: layer 0 is dense, layer 1 is MoE.
        let glm_dir = tempfile::tempdir().unwrap();
        let glm_cfg = json!({
            "model_type": "glm5_next",
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "n_routed_experts": 1,
            "hidden_size": 256,
            "moe_intermediate_size": 256,
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        let glm_manifest = fitq2_manifest(json!({
            "model.layers.1.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 1, "role": "expert", "shape": [256, 256]},
            "model.layers.1.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 1, "role": "expert", "shape": [256, 256]},
            "model.layers.1.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 1, "role": "expert", "shape": [256, 256]}
        }));
        write_fitq2_precision_fixture(glm_dir.path(), &glm_cfg, &glm_manifest);
        let p = resolve_in("glm/fitq2", Some(glm_dir.path()), &json!([]), "ref", None, glm_dir.path()).unwrap();
        assert_eq!(p.format, "fitq");
        assert_eq!(p.expert_bpw, 3.5);
        assert_eq!(p.tier, Tier::MidLow);

        // HF Qwen-style `decoder_sparse_step: 2` selects 1-based multiples `(layer_idx + 1) % 2 == 0`
        // (layers 1 and 3 on a 4-layer model), with `mlp_only_layers` excluding listed 0-based layers.
        let qwen_step_dir = tempfile::tempdir().unwrap();
        let qwen_step_cfg = json!({
            "model_type": "qwen3_moe",
            "num_hidden_layers": 4,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [],
            "num_experts": 1,
            "hidden_size": 256,
            "moe_intermediate_size": 256,
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        let qwen_step_manifest = fitq2_manifest(json!({
            "model.layers.1.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 1, "role": "expert", "shape": [256, 256]},
            "model.layers.1.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 1, "role": "expert", "shape": [256, 256]},
            "model.layers.1.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 1, "role": "expert", "shape": [256, 256]},
            "model.layers.3.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]},
            "model.layers.3.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]},
            "model.layers.3.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]}
        }));
        write_fitq2_precision_fixture(qwen_step_dir.path(), &qwen_step_cfg, &qwen_step_manifest);
        let p = resolve_in("qwen3/fitq2-step2", Some(qwen_step_dir.path()), &json!([]), "ref", None, qwen_step_dir.path()).unwrap();
        assert_eq!(p.format, "fitq");
        assert_eq!(p.expert_bpw, 3.0);
        assert_eq!(p.tier, Tier::MidLow);

        // Zero-based even layers {0, 2} must be rejected when `decoder_sparse_step: 2` expects {1, 3}.
        let qwen_step_wrong_dir = tempfile::tempdir().unwrap();
        let qwen_step_wrong_manifest = fitq2_manifest(json!({
            "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
            "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
            "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
            "model.layers.2.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 256]},
            "model.layers.2.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 256]},
            "model.layers.2.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 256]}
        }));
        write_fitq2_precision_fixture(qwen_step_wrong_dir.path(), &qwen_step_cfg, &qwen_step_wrong_manifest);
        assert!(config_precision_in(&qwen_step_cfg, Some(qwen_step_wrong_dir.path())).is_err());

        // `mlp_only_layers: [1]` excludes 0-based layer 1 from `decoder_sparse_step: 2`, leaving only layer 3.
        let qwen_mlp_only_dir = tempfile::tempdir().unwrap();
        let mut qwen_mlp_only_cfg = qwen_step_cfg.clone();
        qwen_mlp_only_cfg["mlp_only_layers"] = json!([1]);
        let qwen_mlp_only_manifest = fitq2_manifest(json!({
            "model.layers.3.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]},
            "model.layers.3.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]},
            "model.layers.3.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 3, "role": "expert", "shape": [256, 256]}
        }));
        write_fitq2_precision_fixture(qwen_mlp_only_dir.path(), &qwen_mlp_only_cfg, &qwen_mlp_only_manifest);
        let p = resolve_in("qwen3/fitq2-mlp-only", Some(qwen_mlp_only_dir.path()), &json!([]), "ref", None, qwen_mlp_only_dir.path()).unwrap();
        assert_eq!(p.expert_bpw, 3.5);

        // Contrast with scalar `moe_layer_freq: 2` (DeepSeek/Kimi/AXK2 convention), which selects
        // 0-based `layer % 2 == 0` (layers 0 and 2 on a 4-layer model).
        let freq_dir = tempfile::tempdir().unwrap();
        let freq_cfg = json!({
            "model_type": "custom_moe",
            "num_hidden_layers": 4,
            "moe_layer_freq": 2,
            "n_routed_experts": 1,
            "hidden_size": 256,
            "moe_intermediate_size": 256,
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        write_fitq2_precision_fixture(freq_dir.path(), &freq_cfg, &qwen_step_wrong_manifest);
        let p = resolve_in("freq/fitq2", Some(freq_dir.path()), &json!([]), "ref", None, freq_dir.path()).unwrap();
        assert_eq!(p.expert_bpw, 3.5);
    }

    #[test]
    fn fitq2_precision_fails_closed_on_missing_or_invalid_manifests() {
        let cfg = fitq2_qwen_config(1, 1);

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
                "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
                "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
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
                "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
                "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
                "model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "exact", "dtype": "BF16", "layer": 0, "role": "expert", "shape": [256, 256]}
            })),
        );
        assert!(config_precision_in(&cfg, Some(exact_routed.path())).is_err());

        // Partial checkpoint fails closed.
        let partial = tempfile::tempdir().unwrap();
        let mut m = fitq2_manifest(json!({
            "model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
            "model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [256, 256]},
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
                "mtp.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 1, "role": "expert", "shape": [256, 256]}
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

        // Regression (Review #3890 Finding 5): nonempty-but-incomplete routed set
        // (e.g. deleted wider `down_proj` on a mixed-width Qwen4 manifest) MUST fail closed
        // instead of biasing parameter-weighted BPW!
        let missing_down = tempfile::tempdir().unwrap();
        let mixed_cfg = fitq2_qwen_config(1, 2);
        write_fitq2_precision_fixture(
            missing_down.path(),
            &mixed_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                // experts.0.down_proj intentionally deleted!
                "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.1.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.1.down_proj.weight": {"kind": "packed", "code": "fq2p5", "layer": 0, "role": "expert", "shape": [2048, 512]}
            })),
        );
        let err = config_precision_in(&mixed_cfg, Some(missing_down.path()))
            .expect_err("deleted down_proj must fail closed");
        assert!(
            err.to_string().contains("layer 0 expert 0") && err.to_string().contains("down_proj"),
            "unexpected incomplete-projection error: {err}"
        );

        // Missing whole expert (expert 1 absent when num_experts=2) fails closed.
        let missing_expert = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            missing_expert.path(),
            &mixed_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]}
            })),
        );
        assert!(config_precision_in(&mixed_cfg, Some(missing_expert.path())).is_err());

        // Missing whole routed layer (layer 1 absent when num_hidden_layers=2) fails closed.
        let missing_layer = tempfile::tempdir().unwrap();
        let two_layer_cfg = fitq2_qwen_config(2, 1);
        write_fitq2_precision_fixture(
            missing_layer.path(),
            &two_layer_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.0.up_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [512, 2048]},
                "model.language_model.layers.0.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "expert", "shape": [2048, 512]}
            })),
        );
        assert!(config_precision_in(&two_layer_cfg, Some(missing_layer.path())).is_err());

        // Ungated NemoChonk rejecting missing w2 and rejecting unexpected gate_proj.
        let nemo_cfg = json!({
            "n_layers": 5,
            "hybrid_layer_pattern": "M-ME*",
            "moe": { "num_experts": 1, "expert_latent_dim": 128, "expert_hidden_dim": 256 },
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        let nemo_missing_w2 = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            nemo_missing_w2.path(),
            &nemo_cfg,
            &fitq2_manifest(json!({
                "layers.2.experts.0.w1.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 128]}
            })),
        );
        assert!(config_precision_in(&nemo_cfg, Some(nemo_missing_w2.path())).is_err());

        let nemo_unexpected_gate = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            nemo_unexpected_gate.path(),
            &nemo_cfg,
            &fitq2_manifest(json!({
                "layers.2.experts.0.gate_proj.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 128]},
                "layers.2.experts.0.w1.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [256, 128]},
                "layers.2.experts.0.w2.weight": {"kind": "packed", "code": "fq3p5", "layer": 2, "role": "expert", "shape": [128, 256]}
            })),
        );
        assert!(config_precision_in(&nemo_cfg, Some(nemo_unexpected_gate.path())).is_err());
    }

    fn fitq2_muse_glimmer_config() -> Value {
        let mut cfg = cuteafd_loader::plan::testing::muse_glimmer_config();
        cfg["quantization_config"] = json!({
            "quant_method": "fitq",
            "version": "2.0-dev",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json"
        });
        cfg
    }

    fn fitq2_dense_config(model_type: &str, layers: usize) -> Value {
        json!({
            "model_type": model_type,
            "architectures": ["FutureDenseForConditionalGeneration"],
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            },
            "text_config": {
                "model_type": format!("{model_type}_text"),
                "num_hidden_layers": layers,
                "hidden_size": 256,
                "intermediate_size": 512,
                "vocab_size": 202048
            }
        })
    }

    #[test]
    fn fitq2_dense_backbone_core_resolves_bitrate_and_excludes_head_signs_exact_mtp() {
        // 1. Registered dense Muse-Glimmer FITQ 2.0 K6 (`fq6` -> 6.0 bpw -> Strict tier),
        //    covering all 52 real backbone layers while excluding quantized lm_head
        //    (`layer: -1`), exact norms/vision, signs, and MTP.
        let dir = tempfile::tempdir().unwrap();
        let glimmer_cfg = fitq2_muse_glimmer_config();
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            "model.language_model.embed_tokens.weight".into(),
            json!({"kind": "exact", "dtype": "BF16", "layer": -1, "role": "native", "shape": [202048, 6656]}),
        );
        tensors.insert(
            "model.vision_tower.layers.0.attn.q_proj.weight".into(),
            json!({"kind": "exact", "dtype": "BF16", "layer": -1, "role": "native", "shape": [1536, 1536]}),
        );
        tensors.insert(
            "lm_head.weight".into(),
            json!({"kind": "packed", "code": "fq3", "layer": -1, "role": "head", "shape": [202112, 6656]}),
        );
        for layer in 0..52usize {
            tensors.insert(
                format!("L{layer}.in.core.k6656"),
                json!({"kind": "signs", "layer": layer, "role": "signs", "shape": [6656]}),
            );
            tensors.insert(
                format!("model.language_model.layers.{layer}.input_layernorm.weight"),
                json!({"kind": "exact", "dtype": "BF16", "layer": layer, "role": "native", "shape": [6656]}),
            );
            tensors.insert(
                format!("model.language_model.layers.{layer}.self_attn.q_proj.weight"),
                json!({"kind": "packed", "code": "fq6", "layer": layer, "role": "core", "shape": [4096, 6656]}),
            );
            tensors.insert(
                format!("model.language_model.layers.{layer}.mlp.down_proj.weight"),
                json!({"kind": "packed", "code": "fq6", "layer": layer, "role": "core", "shape": [6656, 19968]}),
            );
        }
        tensors.insert(
            "mtp.layers.0.mlp.down_proj.weight".into(),
            json!({"kind": "packed", "code": "fq2", "layer": 52, "role": "core", "shape": [6656, 19968]}),
        );
        let manifest = fitq2_manifest(Value::Object(tensors));
        write_fitq2_precision_fixture(dir.path(), &glimmer_cfg, &manifest);
        let p = resolve_in("wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6", Some(dir.path()), &json!([]), "meta-models/Muse-Glimmer-1.5-30B", None, dir.path()).unwrap();
        assert_eq!(p.format, "fitq");
        assert_eq!(p.expert_bpw, 6.0);
        assert_eq!(p.tier, Tier::Strict);
        assert_eq!((p.tier_top1_min, p.tier_kl_max), (0.95, 0.03));
        assert!(!p.reference_root_format);
        assert_eq!(p.source, "fitq_manifest.json: dense backbone core");

        // 2. Registered dense family (`lfm3` via `launch_description`) resolves dense core cleanly.
        let lfm_dir = tempfile::tempdir().unwrap();
        let lfm_cfg = json!({
            "model_type": "lfm3",
            "architectures": ["Lfm3ForCausalLM"],
            "num_hidden_layers": 2,
            "layer_types": ["conv", "full_attention"],
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });
        let lfm_manifest = fitq2_manifest(json!({
            "model.layers.0.feed_forward.w1.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [512, 256]},
            "model.layers.1.feed_forward.w1.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [512, 256]}
        }));
        write_fitq2_precision_fixture(lfm_dir.path(), &lfm_cfg, &lfm_manifest);
        let p = resolve_in("local/LFM3-FITQ2-K6", Some(lfm_dir.path()), &json!([]), "LiquidAI/LFM3-1.7B", None, lfm_dir.path()).unwrap();
        assert_eq!(p.expert_bpw, 6.0);
        assert_eq!(p.tier, Tier::Strict);
        assert_eq!(p.source, "fitq_manifest.json: dense backbone core");

        // 3. Mixed-code parameter-weighted dense core on an unregistered dense model:
        //    [256, 256] @ fq4 + [512, 256] @ fq6 -> (4 + 12)/3 = 16/3 -> Mid tier.
        let cfg = fitq2_dense_config("future_dense", 2);
        let mixed_dir = tempfile::tempdir().unwrap();
        let mixed_manifest = fitq2_manifest(json!({
            "model.language_model.layers.0.self_attn.q_proj.weight": {"kind": "packed", "code": "fq4", "layer": 0, "role": "core", "shape": [256, 256]},
            "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [512, 256]}
        }));
        write_fitq2_precision_fixture(mixed_dir.path(), &cfg, &mixed_manifest);
        let p = config_precision_in(&cfg, Some(mixed_dir.path())).unwrap();
        assert!((p.expert_bpw - (16.0 / 3.0)).abs() < 1e-12, "got {}", p.expert_bpw);
        assert_eq!(p.tier, Tier::Mid);

        // 4. Plain8 dense core resolves to 8.0 bpw (Strict tier).
        let plain8_dir = tempfile::tempdir().unwrap();
        let plain8_manifest = fitq2_manifest(json!({
            "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "plain8", "layer": 0, "role": "core", "shape": [256, 256]},
            "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "plain8", "layer": 1, "role": "core", "shape": [256, 256]}
        }));
        write_fitq2_precision_fixture(plain8_dir.path(), &cfg, &plain8_manifest);
        let p = config_precision_in(&cfg, Some(plain8_dir.path())).unwrap();
        assert_eq!(p.expert_bpw, 8.0);
        assert_eq!(p.tier, Tier::Strict);
    }

    /// The record forms of a Hy4-flash package: fused `gate_up`, one shared sign record per layer, one sign
    /// record per expert that is named like the expert, and an 8-bit table for the embedding.
    #[test]
    fn fitq2_expert_signs_and_int8_rows_do_not_count_as_weights() {
        let cfg = fitq2_qwen_config(1, 2);
        let tensors = json!({
            "in.lm_head": {"kind": "signs", "layer": -1, "role": "signs", "shape": [512]},
            "lm_head.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "proj", "shape": [1024, 512]},
            "model.embed_tokens.weight": {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [1024, 512]},
            "in.model.layers.0.mlp.experts.gate_up": {"kind": "signs", "layer": 0, "role": "signs", "shape": [512]},
            "in.model.layers.0.mlp.experts.0.down": {"kind": "signs", "layer": 0, "role": "signs", "shape": [256]},
            "in.model.layers.0.mlp.experts.1.down": {"kind": "signs", "layer": 0, "role": "signs", "shape": [256]},
            "model.layers.0.mlp.experts.0.gate_up": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "proj", "shape": [512, 512]},
            "model.layers.0.mlp.experts.0.down": {"kind": "packed", "code": "fq5p5", "layer": 0, "role": "proj", "shape": [512, 256]},
            "model.layers.0.mlp.experts.1.gate_up": {"kind": "packed", "code": "fq3p5", "layer": 0, "role": "proj", "shape": [512, 512]},
            "model.layers.0.mlp.experts.1.down": {"kind": "packed", "code": "fq5p5", "layer": 0, "role": "proj", "shape": [512, 256]}
        });
        let resolve = |config: &Value, tensors: Value| {
            let dir = tempfile::tempdir().unwrap();
            write_fitq2_precision_fixture(dir.path(), config, &fitq2_manifest(tensors));
            config_precision_in(config, Some(dir.path()))
        };
        // Two thirds of the expert weights at 3.5 bits, one third at 5.5.
        let bits = resolve(&cfg, tensors.clone()).unwrap().expert_bpw;
        assert!((bits - 12.5 / 3.0).abs() < 1e-12, "got {bits}");

        // A sign record never stands in for the expert's weights, and has no code.
        let mut missing = tensors.clone();
        missing.as_object_mut().unwrap().remove("model.layers.0.mlp.experts.1.down");
        assert!(resolve(&cfg, missing).is_err());
        let mut coded = tensors.clone();
        coded["in.model.layers.0.mlp.experts.0.down"]["code"] = json!("fq6");
        assert!(resolve(&cfg, coded).is_err());
        // Nor does an 8-bit table, whatever layer it states.
        for layer in [0, -1] {
            let mut table = tensors.clone();
            table["model.layers.0.mlp.experts.0.down"] =
                json!({"kind": "int8row", "layer": layer, "role": "embedding", "shape": [512, 256]});
            assert!(resolve(&cfg, table).is_err(), "layer {layer}");
        }

        // The loader takes 8-bit tables from no dense family (`fitq2_forms`): not as the embedding, and not
        // as a layer's weights that claim to belong to no layer.
        let dense = fitq2_dense_config("future_dense", 1);
        let core = json!({"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [512, 256]});
        let table = |name: &str, layer: i64| json!({
            "model.layers.0.mlp.down_proj.weight": core.clone(),
            name: {"kind": "int8row", "layer": layer, "role": "embedding", "shape": [1024, 256]}
        });
        for (name, layer) in [("model.embed_tokens.weight", -1), ("model.layers.0.mlp.up_proj.weight", -1),
            ("model.layers.0.mlp.up_proj.weight", 0)] {
            let error = resolve(&dense, table(name, layer)).unwrap_err().to_string();
            assert!(error.contains(&format!("{name} unsupported dense tensor kind int8row")), "{error}");
        }
    }

    #[test]
    fn fitq2_dense_and_moe_fail_closed_boundaries() {
        let dense_cfg = fitq2_dense_config("future_dense", 2);

        // 1. Dense FITQ 2.0 missing a backbone layer fails closed (both unregistered and registered).
        let missing_layer = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            missing_layer.path(),
            &dense_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]}
            })),
        );
        let err = config_precision_in(&dense_cfg, Some(missing_layer.path())).unwrap_err().to_string();
        assert!(err.contains("incomplete dense backbone coverage at layer 1"), "{err}");

        let glimmer_missing = tempfile::tempdir().unwrap();
        let glimmer_cfg = fitq2_muse_glimmer_config();
        let mut glimmer_tensors = serde_json::Map::new();
        for layer in 0..51usize {
            glimmer_tensors.insert(
                format!("model.language_model.layers.{layer}.mlp.down_proj.weight"),
                json!({"kind": "packed", "code": "fq6", "layer": layer, "role": "core", "shape": [6656, 19968]}),
            );
        }
        write_fitq2_precision_fixture(
            glimmer_missing.path(),
            &glimmer_cfg,
            &fitq2_manifest(Value::Object(glimmer_tensors)),
        );
        let err = config_precision_in(&glimmer_cfg, Some(glimmer_missing.path())).unwrap_err().to_string();
        assert!(err.contains("incomplete dense backbone coverage at layer 51"), "{err}");

        // Registered `muse_glimmer` config missing required geometry fields must fail closed.
        let truncated_glimmer_dir = tempfile::tempdir().unwrap();
        let truncated_glimmer_cfg = fitq2_dense_config("muse_glimmer", 2);
        write_fitq2_precision_fixture(
            truncated_glimmer_dir.path(),
            &truncated_glimmer_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            })),
        );
        let err = config_precision_in(&truncated_glimmer_cfg, Some(truncated_glimmer_dir.path())).unwrap_err().to_string();
        assert!(err.contains("registered family muse_glimmer config missing required geometry"), "{err}");

        // 2. Dense FITQ 2.0 with zero quantized backbone core tensors fails closed.
        let no_core = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            no_core.path(),
            &dense_cfg,
            &fitq2_manifest(json!({
                "lm_head.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "head", "shape": [256, 256]},
                "model.language_model.layers.0.input_layernorm.weight": {"kind": "exact", "dtype": "BF16", "layer": 0, "role": "native", "shape": [256]}
            })),
        );
        assert!(config_precision_in(&dense_cfg, Some(no_core.path())).is_err());

        // 3. Dense FITQ 2.0 containing unexpected routed expert tensor fails closed.
        let unexpected_routed = tempfile::tempdir().unwrap();
        write_fitq2_precision_fixture(
            unexpected_routed.path(),
            &dense_cfg,
            &fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.experts.0.down_proj.weight": {"kind": "packed", "code": "fq4", "layer": 1, "role": "expert", "shape": [256, 256]}
            })),
        );
        let err = config_precision_in(&dense_cfg, Some(unexpected_routed.path())).unwrap_err().to_string();
        assert!(err.contains("unexpected routed expert"), "{err}");

        // 4. Malformed dense FITQ 2.0 manifests (unknown code, plain8+code, exact+code,
        //    layer mismatch, core at layer -1, partial, non-128 shape) all fail closed.
        for (label, manifest) in [
            ("unknown-code", fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq99", "layer": 0, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
            ("plain8-with-code", fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "plain8", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "plain8", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
            ("exact-with-code", fitq2_manifest(json!({
                "model.language_model.layers.0.input_layernorm.weight": {"kind": "exact", "code": "fq6", "layer": 0, "role": "native", "shape": [256]},
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
            ("layer-name-mismatch", fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
            ("core-at-neg1", fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": -1, "role": "core", "shape": [256, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
            ("bad-shape", fitq2_manifest(json!({
                "model.language_model.layers.0.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [200, 256]},
                "model.language_model.layers.1.mlp.down_proj.weight": {"kind": "packed", "code": "fq6", "layer": 1, "role": "core", "shape": [256, 256]}
            }))),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_fitq2_precision_fixture(dir.path(), &dense_cfg, &manifest);
            assert!(config_precision_in(&dense_cfg, Some(dir.path())).is_err(), "{label} must fail closed");
        }

        // 5. MoE FITQ 2.0 configs NEVER fall back to dense when routed experts are missing
        //    (whether registered MoE family or unregistered MoE config).
        let core_only_manifest = fitq2_manifest(json!({
            "model.language_model.layers.0.self_attn.q_proj.weight": {"kind": "packed", "code": "fq6", "layer": 0, "role": "core", "shape": [256, 256]}
        }));
        for (label, moe_cfg) in [
            ("qwen4_moe-with-experts-missing-routed", fitq2_qwen_config(1, 2)),
            ("qwen4_moe-missing-num-experts", json!({
                "model_type": "qwen4_moe",
                "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "tile_order": "input_major", "manifest": "fitq_manifest.json"},
                "text_config": {"num_hidden_layers": 1}
            })),
            ("deepseek_v41-missing-num-experts", json!({
                "model_type": "deepseek_v41",
                "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "tile_order": "input_major", "manifest": "fitq_manifest.json"},
                "num_hidden_layers": 1
            })),
            ("glm5_flash-missing-num-experts", json!({
                "model_type": "glm5_next",
                "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "tile_order": "input_major", "manifest": "fitq_manifest.json"},
                "num_hidden_layers": 1
            })),
            ("unregistered-moe-indicators-no-num-experts", json!({
                "model_type": "future_sparse",
                "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "tile_order": "input_major", "manifest": "fitq_manifest.json"},
                "num_hidden_layers": 1,
                "moe_intermediate_size": 256
            })),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_fitq2_precision_fixture(dir.path(), &moe_cfg, &core_only_manifest);
            assert!(config_precision_in(&moe_cfg, Some(dir.path())).is_err(), "{label} must fail closed");
        }
    }
}
