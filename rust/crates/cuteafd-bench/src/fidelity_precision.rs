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

fn config_precision(config: &Value) -> Result<Precision> {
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
    let (bpw, format) = match method.as_str() {
        "exl3" => {
            let mut targets = Vec::new();
            target_bpw(&q["meta"], &mut targets)?;
            let bpw = targets
                .first()
                .copied()
                .map_or_else(|| number(&q["bits"]), Ok)?;
            if targets
                .iter()
                .any(|v| !v.is_finite() || (v - bpw).abs() > 1e-9)
            {
                return Err(Error::Invalid("conflicting EXL3 target_bpw values".into()));
            }
            (bpw, "exl3")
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
    Precision::new(
        bpw,
        format,
        false,
        "config.json: quantization_config routed experts",
    )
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
        config_precision(&config)?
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
            .and_then(|root| std::fs::read(root.join("config.json")).ok())
            .map(|bytes| -> Result<bool> {
                let root = config_precision(&serde_json::from_slice::<Value>(&bytes)?)?;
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
}
