//! Routed arithmetic belongs to the selected core view, independent of its HF envelope.
use super::{CoreView, mc::Manifest};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) const PMUL_FEATURE: &str = "exlr8-pmul1x-f16-k1p5";
const NAMESPACE: &str = "language_model.model.layers.{layer}.block_sparse_moe.experts.exlr8.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exlr8Codec {
    E4m3V2,
    Pmul1xF16K1p5,
}

pub(super) fn select(
    config: &Value,
    mode: CoreView,
    manifest: Option<&Manifest>,
) -> Result<Option<Exlr8Codec>> {
    let feature = manifest.is_some_and(|mc| mc.required_features.iter().any(|f| f == PMUL_FEATURE));
    let declared = |q: &Value| {
        q["checkpoint_format"] == "exlr8-v4"
            || q["format"] == "exlr8-v4"
            || q.get("routed_experts").is_some_and(|r| {
                r["format"] == "exlr8-v4" || r["codebook"] == "pmul1x-f16" || r["width"] == "k1p5"
            })
    };
    let declarations = [
        config.get("quantization_config"),
        config.pointer("/text_config/quantization_config"),
    ];
    let marked = declarations.iter().flatten().any(|q| declared(q));
    if !feature && !marked {
        return Ok(None);
    }
    ensure!(
        feature && marked,
        "EXLR8-v4 requires agreement between {PMUL_FEATURE} and selected quantization_config.routed_experts"
    );
    let core_bits = match mode {
        CoreView::Original | CoreView::Fp8Compact => 16,
        CoreView::K6Compact => 6,
        CoreView::K8Compact => 8,
    };
    for q in declarations.into_iter().flatten() {
        let routed = &q["routed_experts"];
        ensure!(
            q["quant_method"] == "exlr8"
                && q["checkpoint_format"] == "exlr8-v4"
                && q["format"] == "exlr8-v4"
                && q.get("bits").is_none_or(|bits| bits == &routed["bits"])
                && routed["format"] == "exlr8-v4"
                && routed["bits"].as_f64() == Some(1.5)
                && routed["width"] == "k1p5"
                && routed["codebook"] == "pmul1x-f16"
                && routed["layout"] == "native-unit"
                && routed["tensor_namespace"] == NAMESPACE,
            "unsupported EXLR8-v4 routed codec, width, or layout in selected config"
        );
        let core = &q["core_quantization"];
        ensure!(
            q["core_bits"].as_u64() == Some(core_bits)
                && (if core_bits == 16 {
                    core["format"] == "bf16"
                } else {
                    core["format"] == "exl3"
                        && core["bits"].as_u64() == Some(core_bits)
                        && core["codebook"] == "mcg"
                }),
            "EXLR8-v4 core declaration disagrees with selected view {mode}"
        );
    }
    let cfg = crate::families::kimi_k3::config::KimiK3Config::from_hf(config)?;
    cfg.release_geometry()?;
    ensure!(
        cfg.dsa.is_some(),
        "PMUL1x K1.5 requires the Kimi K3.1 architecture"
    );
    Ok(Some(Exlr8Codec::Pmul1xF16K1p5))
}

pub(super) fn check_index(codec: Option<Exlr8Codec>, map: &BTreeMap<String, String>) -> Result<()> {
    if codec == Some(Exlr8Codec::Pmul1xF16K1p5) {
        return crate::plan::exlr8::pmul1x::validate_mapping(map);
    }
    ensure!(
        !map.iter().any(
            |(name, shard)| name.contains(".block_sparse_moe.experts.exlr8.")
                || shard.starts_with("pmul1x-k1p5-layer-")
        ),
        "unmarked EXLR8-v4 routed index"
    );
    Ok(())
}
