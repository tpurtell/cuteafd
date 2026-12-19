//! Optional EXL3 publication metadata cross-checks. Tensor headers own storage;
//! declared core, vocabulary and MTP widths only verify that derived inventory.
use super::exl3_storage::{check_quantization_config, declared_exl3_rate, Exl3StorageMap};
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;

pub fn check_native_quantization_config(quant: &Value) -> Result<()> {
    let Some(value) = quant.get("native_quantization_config") else { return Ok(()); };
    let object = value.as_object().context("EXL3 native_quantization_config must be an object")?;
    for key in object.keys() {
        ensure!(matches!(key.as_str(), "quant_method" | "activation_scheme" | "weight_block_size"
            | "modules_to_not_convert" | "fmt"), "EXL3 native_quantization_config unexpected key {key}");
    }
    // Optional; official FP8 configs that carry it (Ling 3.2) name E4M3.
    ensure!(value.get("fmt").is_none_or(|fmt| fmt.as_str() == Some("e4m3")),
        "EXL3 native_quantization_config unsupported fmt: {}", value["fmt"]);
    for (key, expected) in [("quant_method", serde_json::json!("fp8")),
        ("activation_scheme", serde_json::json!("dynamic")),
        ("weight_block_size", serde_json::json!([128, 128]))] {
        ensure!(value.get(key) == Some(&expected), "EXL3 native_quantization_config unsupported {key}: {}", value[key]);
    }
    let exclusions = value["modules_to_not_convert"].as_array()
        .context("EXL3 native_quantization_config modules_to_not_convert must be a string list")?;
    let mut seen = std::collections::BTreeSet::new();
    for exclusion in exclusions {
        let name = exclusion.as_str().filter(|s| !s.is_empty())
            .context("EXL3 native_quantization_config modules_to_not_convert must be a string list")?;
        ensure!(seen.insert(name), "EXL3 native_quantization_config duplicate exclusion {name}");
    }
    Ok(())
}

fn head(name: &str) -> bool {
    // Mistral consolidated checkpoints name the vocabulary head `output`;
    // DeepSeek V4.1 native checkpoints name it `head`.
    name == "lm_head"
        || name.ends_with(".lm_head")
        || name == "head"
        || name.ends_with(".head")
        || name == "output"
}

pub fn routed(name: &str) -> bool {
    name.split_once(".experts.").is_some_and(|(_, tail)|
        tail.split_once('.').is_some_and(|(expert, _)| expert.parse::<usize>().is_ok()))
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("layers.")
        .or_else(|| name.split_once(".layers.").map(|(_, tail)| tail))
        .and_then(|tail| tail.split('.').next()?.parse().ok())
}

pub fn mtp(name: &str, backbone_layers: usize) -> bool {
    // `mtp_dspark.`: Mistral Large 4's bundled dSpark drafter; `model.dfly_layers.`: Hy4-flash DFly2 drafter;
    // `mtp_layers.`: NemoChonk's bundled native MTP drafter.
    name.starts_with("mtp.") || name.starts_with("mtp_dspark.") || name.starts_with("mtp_layers.")
        || name.starts_with("model.dfly_layers.")
        || name.contains(".mtp.") || layer_of(name).is_some_and(|layer| layer >= backbone_layers)
}

fn bits(key: &str, value: &Value, max: usize) -> Result<usize> {
    Ok(value.as_f64().filter(|v| v.fract() == 0.0 && (1.0..=max as f64).contains(v))
        .with_context(|| format!("EXL3 {key} must be an integer in 1..{max}"))? as usize)
}

/// Map an expert rate to the width inferred from tile geometry.
/// The storage map resolves codes with identical rates.
fn routed_bits(key: &str, value: &Value, book: Option<&str>) -> Result<usize> {
    use super::exl3_storage::{declares_bits, EXL3_K2P5, FITQ_STREAMS};
    if book == Some("fitq") {
        if let Some(id) = FITQ_STREAMS.into_iter().find(|&id| declares_bits(value, id)) {
            return Ok(id);
        }
    }
    if book == Some("mul1") && declares_bits(value, EXL3_K2P5) {
        return Ok(EXL3_K2P5);
    }
    bits(key, value, 8)
}

pub fn check_header_widths(
    quant: &Value, derived: &Exl3StorageMap, backbone_layers: usize,
) -> Result<()> {
    check_header_widths_with_role(quant, derived, backbone_layers, false)
}

pub fn check_routed_header_widths(
    quant: &Value, derived: &Exl3StorageMap, backbone_layers: usize,
) -> Result<()> {
    check_header_widths_with_role(quant, derived, backbone_layers, true)
}

fn check_header_widths_with_role(
    quant: &Value, derived: &Exl3StorageMap, backbone_layers: usize, routed_only: bool,
) -> Result<()> {
    use super::exl3_storage::{declares_bits, FITQ_Q3K4P5, FITQ_Q3K5P5};
    for key in ["core_bits", "head_bits", "mtp_bits", "drafter_bits"] {
        let Some(value) = quant.get(key) else { continue };
        // Preserve fractional dense FITQ rates. Normalize integral declarations
        // (e.g. 6.0) before comparing them with the stored code.
        let width = if quant["codebook"] == "fitq"
            && [FITQ_Q3K4P5, FITQ_Q3K5P5].into_iter().any(|code| declares_bits(value, code)) {
            value.clone()
        } else {
            Value::from(bits(key, value, if key == "head_bits" { 16 } else { 8 })?)
        };
        if routed_only {
            continue;
        }
        let mut modules = derived.iter().filter(|(name, _)| match key {
            // ERNIE's model.mtp stages and NemoChonk's mtp_layers.0 have routed EXL3 experts
            // alongside separately compacted (K6/K8) dense draft projections.
            // drafter_bits / mtp_bits describe only the dense draft core; routed MTP experts
            // retain their own derived per-module storage metadata.
            "drafter_bits" => mtp(name, backbone_layers)
                && !((name.starts_with("model.mtp.") || name.starts_with("mtp_layers.")) && routed(name)),
            "mtp_bits" => mtp(name, backbone_layers)
                && !(name.starts_with("mtp_layers.") && routed(name)),
            "head_bits" => head(name),
            _ => !routed(name) && !mtp(name, backbone_layers)
                && !(head(name) && quant.get("head_bits").is_some()),
        }).peekable();
        // A native BF16 head has no EXL3 header entry.
        ensure!(modules.peek().is_some() || key == "head_bits" && width == 16,
            "EXL3 {key}={width} but the headers carry no matching EXL3 modules");
        for (name, module) in modules {
            ensure!(declares_bits(&width, module.bits),
                "EXL3 {key}={width} disagrees with the headers at {name} (K{})", super::exl3_storage::bits_tag(module.bits));
        }
    }
    // Routed experts: `expert_bits_by_layer` overrides `expert_bits` per target layer.
    if quant.get("expert_bits").is_some() || quant.get("expert_bits_by_layer").is_some() {
        let book = quant.get("codebook").and_then(Value::as_str);
        let base = quant.get("expert_bits").map(|v| routed_bits("expert_bits", v, book)).transpose()?;
        let by_layer = match quant.get("expert_bits_by_layer") {
            None => BTreeMap::new(),
            Some(map) => map.as_object().context("EXL3 expert_bits_by_layer must be an object")?.iter()
                .map(|(layer, v)| Ok((layer.parse::<usize>().with_context(||
                    format!("EXL3 expert_bits_by_layer key {layer} is not a layer"))?, routed_bits("expert_bits_by_layer", v, book)?)))
                .collect::<Result<BTreeMap<_, _>>>()?,
        };
        for (name, module) in derived.iter().filter(|(name, _)| routed(name) && !mtp(name, backbone_layers)) {
            let layer = layer_of(name);
            let declared = layer.and_then(|l| by_layer.get(&l).copied()).or(base);
            if let Some(width) = declared {
                // A numeric 2.5 declaration constrains the rate, never the code.
                // The storage name and marker carry that identity.
                use super::exl3_storage::trellis_width;
                ensure!(trellis_width(module.bits) == trellis_width(width),
                    "EXL3 routed width K{} disagrees with the headers at {name} (K{})",
                    super::exl3_storage::bits_tag(width), super::exl3_storage::bits_tag(module.bits));
            }
        }
    }
    if let Some(value) = quant.get("lm_head") {
        let declared = value.as_bool().context("EXL3 lm_head must be boolean")?;
        if !routed_only {
            ensure!(declared == derived.keys().any(|name| head(name)),
                "EXL3 lm_head={declared} disagrees with the vocabulary headers");
        }
    }
    Ok(())
}

fn check_fused_expert_layout(value: &Value, derived: &Exl3StorageMap, layers: usize) -> Result<()> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Layout {
        down_shape: [usize; 3],
        gate_up_shape: [usize; 3],
        expert_axis: usize,
        input_axis: usize,
        output_axis: usize,
        gate_output_rows: [usize; 2],
        up_output_rows: [usize; 2],
        output_names: String,
    }
    let layout: Layout = serde_json::from_value(value.clone()).context("EXL3 fused_expert_layout schema")?;
    ensure!([layout.expert_axis, layout.output_axis, layout.input_axis] == [0, 1, 2],
        "EXL3 fused_expert_layout unsupported source axes (expected expert/output/input=0/1/2)");
    let [experts, outputs, input] = layout.gate_up_shape;
    let [down_experts, down_output, down_input] = layout.down_shape;
    let [gate_start, gate_end] = layout.gate_output_rows;
    let [up_start, up_end] = layout.up_output_rows;
    ensure!(experts > 0 && input > 0 && gate_start == 0 && gate_end > 0
        && up_start == gate_end && up_end == outputs && up_end > up_start
        && gate_end == up_end - up_start && down_experts == experts
        && down_output == input && down_input == gate_end,
        "EXL3 fused_expert_layout source shapes or gate/up row ranges disagree");
    let template = layout.output_names.strip_suffix(".{gate_proj,up_proj,down_proj}")
        .context("EXL3 fused_expert_layout output_names must name gate_proj,up_proj,down_proj")?;
    let (prefix, tail) = template.split_once(".N.")
        .context("EXL3 fused_expert_layout output_names missing layer placeholder N")?;
    ensure!(tail == "mlp.experts.E" && prefix.ends_with("layers"),
        "EXL3 fused_expert_layout output_names unsupported expert template");
    // These are source-fusion provenance fields: the published payload is already
    // split into independently rotated per-expert EXL3 modules, never a fused view.
    let expected = layers.checked_mul(experts).and_then(|n| n.checked_mul(3))
        .context("EXL3 fused_expert_layout module count overflow")?;
    ensure!(layers > 0 && derived.keys().filter(|name| routed(name)).count() == expected,
        "EXL3 fused_expert_layout expert/module count disagrees with emitted headers");
    for layer in 0..layers {
        for expert in 0..experts {
            for (projection, k, n) in [("gate_proj", input, gate_end),
                ("up_proj", input, up_end - up_start), ("down_proj", down_input, down_output)] {
                let name = format!("{prefix}.{layer}.mlp.experts.{expert}.{projection}");
                let module = derived.get(&name).with_context(||
                    format!("EXL3 fused_expert_layout output_names missing emitted header {name}"))?;
                ensure!(module.input_features == k && module.output_features == n,
                    "EXL3 fused_expert_layout {name}: emitted headers are {}x{}, source declares {k}x{n}",
                    module.input_features, module.output_features);
            }
        }
    }
    Ok(())
}

pub fn check_retained_native_tensors(
    manifest: &Value, derived: &Exl3StorageMap, headers: &[&crate::SafetensorsTensorMetadata],
) -> Result<()> {
    let Some(value) = manifest.get("retained_native_tensors") else { return Ok(()); };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NativeTensor { dtype: String, shape: Vec<usize> }
    let declarations: std::collections::BTreeMap<String, NativeTensor> =
        serde_json::from_value(value.clone()).context("EXL3 retained_native_tensors schema")?;
    let is_exl3 = |name: &str| name.rsplit_once('.').is_some_and(|(stem, suffix)|
        derived.get(stem).is_some_and(|module| module.tensors.contains_key(suffix)));
    let mut native = std::collections::BTreeMap::new();
    for header in headers.iter().filter(|header| !is_exl3(&header.name)) {
        ensure!(native.insert(header.name.as_str(), *header).is_none(),
            "EXL3 retained_native_tensors duplicate header {}", header.name);
    }
    for (name, declaration) in declarations {
        ensure!(!is_exl3(&name), "EXL3 retained_native_tensors {name} is an EXL3 storage member");
        let header = native.remove(name.as_str()).with_context(||
            format!("EXL3 retained_native_tensors {name} missing from native headers"))?;
        let dtype = cuteafd_core::DType::from_safetensors(&declaration.dtype);
        use cuteafd_core::DType;
        let width = match dtype {
            DType::Bf16 | DType::F16 | DType::I16 => 2u64,
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
            DType::I8 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 => 1,
            _ => anyhow::bail!("EXL3 retained_native_tensors {name} unsupported dtype {}", declaration.dtype),
        };
        let bytes = declaration.shape.iter().try_fold(width, |bytes, &dim| bytes.checked_mul(dim as u64))
            .with_context(|| format!("EXL3 retained_native_tensors {name} byte extent overflow"))?;
        ensure!(dtype == header.dtype && declaration.shape == header.shape && bytes == header.byte_length,
            "EXL3 retained_native_tensors {name} dtype/shape/bytes disagree with the safetensors header");
    }
    ensure!(native.is_empty(), "EXL3 retained_native_tensors omits native header {}",
        native.keys().next().copied().unwrap_or_default());
    Ok(())
}

pub fn check_gptqmodel_manifest(
    compact: &Value, manifest: &Value, derived: &Exl3StorageMap, backbone_layers: usize,
) -> Result<()> {
    check_gptqmodel_manifest_with_role(compact, manifest, derived, backbone_layers, false)
}

pub fn check_routed_gptqmodel_manifest(
    compact: &Value, manifest: &Value, derived: &Exl3StorageMap, backbone_layers: usize,
) -> Result<()> {
    check_gptqmodel_manifest_with_role(compact, manifest, derived, backbone_layers, true)
}

fn check_gptqmodel_manifest_with_role(
    compact: &Value, manifest: &Value, derived: &Exl3StorageMap, backbone_layers: usize, routed_only: bool,
) -> Result<()> {
    for field in ["quant_method", "method", "format", "checkpoint_format"] {
        ensure!(manifest.get(field).and_then(Value::as_str) == Some("exl3"),
            "EXL3 manifest requires {field}=exl3");
    }
    // Codebook/packing/scale fields constrain native decoder semantics; core_bits,
    // head_bits and lm_head are checked against headers below. tensor_storage is
    // consumed by parse_storage_metadata before this check; per_module_metadata
    // must point to that map. Headers, not module_include's quantizer-selection
    // regexes, determine inventory. calibration and meta record how weights were
    // produced, not runtime transforms; retain them only as publication provenance.
    // out_scales describes whether the quantizer folded scales into svh.
    // A FITQ storage entry names the code selected by the module header.
    ensure!(matches!(manifest["codebook"].as_str(), Some("mcg" | "mul1" | "fitq"))
        && matches!(manifest["out_scales"].as_str(), Some("never" | "auto"))
        && manifest["group_size"] == -1 && manifest["desc_act"] == false
        && manifest.get("pack_dtype").is_none_or(|v| v == "int32")
        && manifest.get("sym").is_none_or(|v| v == true)
        && manifest.get("calibration").is_none_or(Value::is_object),
        "unsupported EXL3 storage contract");
    // Base bits is the routed-expert width (or effective average rate for mixed FITQ pairs).
    // MCG routed decoders cover integer K2..K5; MUL1 adds 2.5. FITQ permits finite rates in
    // 2.0..=6.0 (integers, half steps, and mixed-pair rates such as 2.25..4.75). Plain8 is core-only.
    let base = manifest["bits"].as_f64().filter(|v| v.fract() == 0.0);
    if manifest["codebook"] == "fitq" {
        ensure!(
            manifest["bits"].as_f64().is_some_and(|v| v.is_finite() && (2.0..=6.0).contains(&v)),
            "EXL3 FITQ base bits must be a finite rate in 2..=6 (routed FITQ), not {}",
            manifest["bits"]
        );
    } else if manifest["codebook"] == "mul1" {
        ensure!(base.is_some_and(|v| (2.0..=5.0).contains(&v))
            || super::exl3_storage::declares_bits(&manifest["bits"], super::exl3_storage::EXL3_K2P5),
            "EXL3 MUL1 base bits must be an integer in 2..5 or 2.5, not {}", manifest["bits"]);
    } else {
        ensure!(base.is_some_and(|v| (2.0..=5.0).contains(&v)),
            "EXL3 base bits must be an integer in 2..5");
    }
    let object = manifest.as_object().context("EXL3 manifest must be an object")?;
    for key in object.keys() {
        ensure!(matches!(key.as_str(),
            "bits" | "checkpoint_format" | "codebook" | "codebook_multiplier" | "core_bits"
            | "drafter_bits" | "head_bits" | "mtp_bits" | "engram_checkpoint_dtype" | "safetensors_index"
            | "desc_act" | "format" | "group_size" | "lm_head" | "meta" | "method" | "module_include"
            | "out_scales" | "pack_dtype" | "quant_method" | "tensor_storage" | "per_module_metadata"
            | "sym" | "calibration" | "native_quantization_config" | "mcg_multiplier" | "mul1_multiplier"
            | "expert_bits" | "expert_bits_by_layer" | super::exl3_storage::FITQ_FORMAT_KEY
            | "kept_tensors" | "fused_expert_layout" | "retained_native_tensors"), "EXL3 manifest has unexpected key {key}");
    }
    if let Some(layout) = manifest.get("fused_expert_layout") {
        check_fused_expert_layout(layout, derived, backbone_layers)?;
    }
    if let Some(multiplier) = manifest.get("mcg_multiplier") {
        ensure!(manifest["codebook"] == "mcg", "EXL3 mcg_multiplier requires codebook=mcg");
        ensure!(multiplier.as_u64() == Some(super::exl3_storage::EXL3_MCG_MULTIPLIER),
            "EXL3 mcg_multiplier {multiplier} (the decoders implement 0xCBAC1FED)");
    }
    if let Some(multiplier) = manifest.get("mul1_multiplier") {
        ensure!(manifest["codebook"] == "mul1", "EXL3 mul1_multiplier requires codebook=mul1");
        ensure!(multiplier.as_u64() == Some(super::exl3_storage::EXL3_MUL1_MULTIPLIER),
            "EXL3 mul1_multiplier {multiplier} (the decoders implement 0x83DCD12D)");
    }
    if let Some(multiplier) = manifest.get("codebook_multiplier") {
        let expected = match manifest["codebook"].as_str() {
            Some("mcg") => super::exl3_storage::EXL3_MCG_MULTIPLIER,
            Some("mul1") => super::exl3_storage::EXL3_MUL1_MULTIPLIER,
            Some("fitq") => anyhow::bail!("EXL3 codebook_multiplier with codebook fitq (FITQ markers hold the width, not a multiplier)"),
            other => anyhow::bail!("EXL3 codebook_multiplier with unsupported codebook {other:?}"),
        };
        ensure!(multiplier.as_u64() == Some(expected),
            "EXL3 codebook_multiplier {multiplier} disagrees with codebook {} ({expected})", manifest["codebook"]);
    }
    // Both files state the same FITQ format (`check_fitq_format` refuses a FITQ package that states none).
    let format = manifest.get(super::exl3_storage::FITQ_FORMAT_KEY);
    ensure!(format == compact.get(super::exl3_storage::FITQ_FORMAT_KEY),
        "compact/full EXL3 metadata disagree at {}", super::exl3_storage::FITQ_FORMAT_KEY);
    ensure!(format.is_none() || manifest["codebook"] == "fitq", "EXL3 {} requires codebook=fitq", super::exl3_storage::FITQ_FORMAT_KEY);
    if let Some(dtype) = manifest.get("engram_checkpoint_dtype") {
        ensure!(dtype.as_str() == Some("BF16"),
            "EXL3 engram_checkpoint_dtype must be BF16, not {dtype}");
    }
    if let Some(index) = manifest.get("safetensors_index") {
        ensure!(index.as_str().is_some_and(|s| s.ends_with(".safetensors.index.json") && !s.contains('/') && !s.contains('\\')),
            "EXL3 safetensors_index must name a local safetensors index file, not {index}");
    }
    if let Some(declared) = manifest.get("codebook").and_then(Value::as_str) {
        if let Some(codebook) = super::exl3_storage::Exl3Codebook::from_marker(declared) {
            ensure!(derived.is_empty() || derived.values().any(|module| module.codebook.marker_book() == codebook),
                "EXL3 manifest codebook={declared:?} disagrees with the safetensors headers");
        }
    }
    if let Some(kept) = manifest.get("kept_tensors") {
        ensure!(kept.is_object(), "EXL3 kept_tensors must map tensor names to native dtypes/shapes");
    }

    check_native_quantization_config(manifest)?;
    ensure!(compact.get("native_quantization_config") == manifest.get("native_quantization_config"),
        "compact/full EXL3 metadata disagree at native_quantization_config");
    check_header_widths_with_role(manifest, derived, backbone_layers, routed_only)?;
    // MCQ writes the lowest routed width as base bits. Mixed packages may also
    // declare a target average. Only a uniform inventory fixes a unique rate.
    if format.and_then(Value::as_u64) == Some(super::exl3_storage::FITQ_FORMAT_F32)
        && manifest.get("expert_bits").is_none() && manifest.get("expert_bits_by_layer").is_none()
    {
        let mut rates = derived.iter().filter(|(name, _)| routed(name))
            .map(|(_, module)| super::exl3_storage::bits_per_weight(module.bits));
        if let Some(rate) = rates.next() {
            ensure!(!rates.all(|other| other == rate) || manifest["bits"].as_f64() == Some(rate),
                "EXL3 FITQ base bits {} disagree with uniform routed width K{rate}", manifest["bits"]);
        }
    }
    let compact = compact.as_object().context("missing compact EXL3 config")?;
    ensure!(compact.get("quant_method") == Some(&Value::from("exl3")), "config must declare EXL3 quantization");
    for (key, value) in compact {
        if key == "per_module_metadata" {
            ensure!(matches!(value.as_str(), Some("quantize_config.json:tensor_storage" | "quantize_config.k6.json:tensor_storage" | "quantize_config.k8.json:tensor_storage")),
                "EXL3 per_module_metadata must name the selected quantization tensor_storage, not {value}");
            continue;
        }
        if key == "safetensors_index" {
            ensure!(value.as_str().is_some_and(|s| s.ends_with(".safetensors.index.json") && !s.contains('/') && !s.contains('\\')),
                "EXL3 safetensors_index must name a local safetensors index file, not {value}");
            continue;
        }
        ensure!(manifest.get(key) == Some(value), "compact/full EXL3 metadata disagree at {key}");
    }
    if let Some(pointer) = manifest.get("per_module_metadata") {
        ensure!(matches!(pointer.as_str(), Some("quantize_config.json:tensor_storage" | "quantize_config.k6.json:tensor_storage" | "quantize_config.k8.json:tensor_storage"))
            && compact.get("per_module_metadata").is_none_or(|value| value == pointer),
            "EXL3 per_module_metadata must name the selected quantization tensor_storage, not {pointer}");
    }
    Ok(())
}

pub fn check_exllamav3_manifest(compact: &Value, manifest: &Value) -> Result<()> {
    let manifest = manifest.as_object().context("EXL3 storage map must be an object")?;
    let compact_object = compact.as_object().context("missing compact EXL3 config")?;
    // ExLlamaV3 v1.7.1 writes `"avg_bits"` in `config.json` and `"bits"` in
    // `quantization_config.json`; normalize those two rate keys while failing closed
    // whenever their numeric rates disagree or either side is malformed.
    let compact_rate = declared_exl3_rate("config.json quantization_config", compact_object)
        .map_err(anyhow::Error::msg)?;
    let manifest_rate = declared_exl3_rate("quantization_config.json", manifest)
        .map_err(anyhow::Error::msg)?;
    ensure!(
        compact_rate == manifest_rate,
        "compact/full EXL3 metadata disagree at bits ({compact_rate} vs {manifest_rate})"
    );
    for key in compact_object.keys().chain(manifest.keys()) {
        if matches!(key.as_str(), "tensor_storage" | "bits" | "avg_bits") {
            continue;
        }
        ensure!(
            manifest.get(key) == compact_object.get(key),
            "compact/full EXL3 metadata disagree at {key}"
        );
    }
    ensure!(!compact_object.contains_key("tensor_storage"), "config.json carries an inline tensor_storage");
    check_quantization_config(compact)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::exl3_storage::{Exl3Codebook, Exl3Module};
    use std::collections::BTreeMap;

    fn storage() -> Exl3StorageMap {
        let module = |bits| Exl3Module { codebook: Exl3Codebook::Mcg, bits,
            input_features: 128, output_features: 128, tensors: BTreeMap::new() };
        BTreeMap::from([
            ("model.layers.0.self_attn.q_a_proj".into(), module(6)),
            ("model.layers.1.mlp.shared_experts.down_proj".into(), module(6)),
            ("model.layers.1.mlp.experts.0.gate_proj".into(), module(4)),
            ("model.layers.2.self_attn.q_a_proj".into(), module(4)),
            ("model.layers.2.mlp.experts.0.gate_proj".into(), module(4)),
            ("model.layers.2.eh_proj".into(), module(4)),
            ("lm_head".into(), module(6)),
        ])
    }

    fn publication() -> (Value, Value) {
        let compact = serde_json::json!({"quant_method":"exl3", "bits":4.0,
            "core_bits":6.0, "head_bits":6.0, "mtp_bits":4.0, "checkpoint_format":"exl3",
            "format":"exl3", "per_module_metadata":"quantize_config.json:tensor_storage"});
        let mut manifest = compact.clone();
        manifest.as_object_mut().unwrap().extend(serde_json::json!({"codebook":"mcg", "method":"exl3",
            "desc_act":false, "group_size":-1, "lm_head":true, "out_scales":"auto", "sym":true,
            "calibration":{"samples":1426, "tokens":1097737}, "meta":{}, "module_include":[],
            "tensor_storage":true}).as_object().unwrap().clone());
        (compact, manifest)
    }


    #[test]
    fn published_muse_fused_source_provenance_matches_emitted_expert_headers() {
        use crate::SafetensorsTensorMetadata;
        use cuteafd_core::DType;
        use crate::formats::exl3_storage::derive_storage_map;
        // Muse 89998fb1 layer-0/expert-0 down header, copied from the published shard.
        // Gate/up emit the same geometry with independent rotations and trellises.
        let raw = serde_json::json!({
            "mcg":{"data_offsets":[16384,16388],"dtype":"I32","shape":[]},
            "suh":{"data_offsets":[16388,24580],"dtype":"F16","shape":[4096]},
            "svh":{"data_offsets":[24580,32772],"dtype":"F16","shape":[4096]},
            "trellis":{"data_offsets":[32772,8421380],"dtype":"I16","shape":[256,256,64]}
        });
        let layout = serde_json::json!({"down_shape":[256,4096,4096], "expert_axis":0,
            "gate_output_rows":[0,4096], "gate_up_shape":[256,8192,4096], "input_axis":2,
            "output_axis":1, "output_names":"model.language_model.layers.N.mlp.experts.E.{gate_proj,up_proj,down_proj}",
            "up_output_rows":[4096,8192]});
        let mut headers = Vec::new();
        for expert in 0..256 {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                for (suffix, h) in raw.as_object().unwrap() {
                    let start = h["data_offsets"][0].as_u64().unwrap();
                    headers.push(SafetensorsTensorMetadata {
                        name: format!("model.language_model.layers.0.mlp.experts.{expert}.{projection}.{suffix}"),
                        dtype: match h["dtype"].as_str().unwrap() {
                            "I32" => DType::I32, "F16" => DType::F16, "I16" => DType::I16, _ => unreachable!(),
                        },
                        shape: serde_json::from_value(h["shape"].clone()).unwrap(), byte_offset: start,
                        byte_length: h["data_offsets"][1].as_u64().unwrap() - start,
                    });
                }
            }
        }
        let mut derived = derive_storage_map(&headers).unwrap();
        check_fused_expert_layout(&layout, &derived, 1).unwrap();
        let (mut compact, mut manifest) = publication();
        for key in ["core_bits", "head_bits", "mtp_bits", "lm_head"] {
            compact.as_object_mut().unwrap().remove(key);
            manifest.as_object_mut().unwrap().remove(key);
        }
        manifest["fused_expert_layout"] = layout.clone();
        check_gptqmodel_manifest(&compact, &manifest, &derived, 1).unwrap();
        for (key, wrong) in [("expert_axis", serde_json::json!(1)),
            ("gate_output_rows", serde_json::json!([1,4096])),
            ("gate_up_shape", serde_json::json!([255,8192,4096])),
            ("down_shape", serde_json::json!([256,4096,2048])),
            ("output_names", serde_json::json!("other.layers.N.mlp.experts.E.{gate_proj,up_proj,down_proj}"))] {
            let mut bad = layout.clone(); bad[key] = wrong;
            assert!(format!("{:#}", check_fused_expert_layout(&bad, &derived, 1).unwrap_err())
                .contains("fused_expert_layout"), "accepted {key}");
        }
        let name = "model.language_model.layers.0.mlp.experts.17.up_proj";
        derived.get_mut(name).unwrap().output_features = 2048;
        assert!(check_fused_expert_layout(&layout, &derived, 1).unwrap_err().to_string().contains(name));
        derived.remove(name);
        assert!(check_fused_expert_layout(&layout, &derived, 1).unwrap_err().to_string().contains("count"));
    }

    /// `core_bits` states bits per weight: 6 for the FITQ q4k6 code (key 1046).
    #[test]
    fn core_bits_state_the_width_of_a_code_key() {
        use super::super::exl3_storage::{Exl3Codebook, Exl3Module, FITQ_Q4K6};
        let core = |bits| Exl3StorageMap::from([("model.layers.0.self_attn.q_proj".to_owned(), Exl3Module {
            codebook: Exl3Codebook::Fitq, bits, input_features: 128, output_features: 128, tensors: Default::default() })]);
        let quant = |bits: Value| serde_json::json!({"core_bits": bits});
        for bits in [FITQ_Q4K6] {
            for declared in [Value::from(6), Value::from(6.0)] { check_header_widths(&quant(declared), &core(bits), 1).unwrap(); }
        }
        let error = check_header_widths(&quant(8.into()), &core(FITQ_Q4K6), 1).unwrap_err().to_string();
        assert!(error.contains("core_bits=8") && error.contains("(Kq4k6)"), "{error}");
    }

    #[test]
    fn fitq_half_steps_apply_to_each_dense_role_only() {
        use super::super::exl3_storage::{Exl3Codebook, Exl3Module, FITQ_Q3K4P5, FITQ_Q3K5P5};
        for (key, name) in [("core_bits", "model.layers.0.self_attn.q_proj"), ("head_bits", "lm_head"),
                            ("mtp_bits", "mtp.eh_proj"), ("drafter_bits", "model.mtp.layers.0.eh_proj")] {
            for (rate, bits, wrong) in [(4.5, FITQ_Q3K4P5, 5.5), (5.5, FITQ_Q3K5P5, 4.5)] {
                let modules = Exl3StorageMap::from([(name.to_owned(), Exl3Module {
                    codebook: Exl3Codebook::FitqF32, bits, input_features: 128, output_features: 128,
                    tensors: Default::default() })]);
                let quant = |book: &str, width: f64| serde_json::json!({"codebook": book, (key): width});
                check_header_widths(&quant("fitq", rate), &modules, 1).unwrap();
                check_routed_header_widths(&quant("fitq", rate), &modules, 1).unwrap();
                assert!(check_header_widths(&quant("fitq", wrong), &modules, 1).is_err());
                for bad in [quant("fitq", 3.5), quant("fitq", 4.25), quant("mcg", rate), quant("mul1", rate)] {
                    assert!(check_routed_header_widths(&bad, &modules, 1).is_err(), "{bad}");
                }
            }
        }
    }

    #[test]
    fn published_glm_k6_core_k4_mtp_key_set_checks_header_widths() {
        let (compact, manifest) = publication();
        let storage = storage();
        check_gptqmodel_manifest(&compact, &manifest, &storage, 2).unwrap();
        check_quantization_config(&compact).unwrap();
        check_header_widths(&compact, &storage, 2).unwrap();
        for (stem, key) in [
            ("model.layers.0.self_attn.q_a_proj", "core_bits"),
            ("model.layers.1.mlp.shared_experts.down_proj", "core_bits"),
            ("model.layers.2.self_attn.q_a_proj", "mtp_bits"),
            ("model.layers.2.mlp.experts.0.gate_proj", "mtp_bits"),
            ("model.layers.2.eh_proj", "mtp_bits"),
            ("lm_head", "head_bits"),
        ] {
            let mut wrong = storage.clone();
            wrong.get_mut(stem).unwrap().bits = 3;
            let error = check_gptqmodel_manifest(&compact, &manifest, &wrong, 2).unwrap_err().to_string();
            assert!(error.contains(stem) && error.contains(key), "{error}");
            assert!(check_header_widths(&compact, &wrong, 2).is_err());
        }
    }

    #[test]
    fn fitq_uniform_base_rate_tracks_routed_markers_but_mixed_rates_can_be_targets() {
        use crate::formats::exl3_storage::{FITQ_FORMAT_F32, FITQ_Q3K4P5};
        let (mut compact, mut manifest) = publication();
        let mut modules = storage();
        for config in [&mut compact, &mut manifest] {
            config.as_object_mut().unwrap().remove("mtp_bits");
            config["codebook"] = "fitq".into();
            config["fitq_format"] = FITQ_FORMAT_F32.into();
            config["bits"] = 3.into();
        }
        for (name, module) in &mut modules {
            module.codebook = Exl3Codebook::FitqF32;
            module.bits = if routed(name) { FITQ_Q3K4P5 } else { 6 };
        }
        for reader in [check_gptqmodel_manifest, check_routed_gptqmodel_manifest] {
            let error = reader(&compact, &manifest, &modules, 3).unwrap_err();
            assert!(error.to_string().contains("uniform routed width K4.5"), "{error}");
        }
        compact["bits"] = 4.5.into();
        manifest["bits"] = 4.5.into();
        check_gptqmodel_manifest(&compact, &manifest, &modules, 3).unwrap();
        modules.get_mut("model.layers.1.mlp.experts.0.gate_proj").unwrap().bits = 4;
        for declared in [4.0, 4.25] {
            compact["bits"] = declared.into();
            manifest["bits"] = declared.into();
            check_gptqmodel_manifest(&compact, &manifest, &modules, 3).unwrap();
            check_routed_gptqmodel_manifest(&compact, &manifest, &modules, 3).unwrap();
        }
    }

    /// MCQ writes the routed-expert width as base bits (quantization/mcq/writer.py),
    /// so a K8 view of K6 routed experts still declares bits=6.
    #[test]
    fn fitq_base_bits_are_the_routed_widths() {
        use crate::formats::exl3_storage::{bits_per_weight, EXL3_K2P5, FITQ_STREAMS, FITQ_Q3K2P5, FITQ_Q4K6};
        let fitq = |bits| Exl3Module { codebook: Exl3Codebook::Fitq, bits,
            input_features: 128, output_features: 128, tensors: BTreeMap::new() };
        for routed in [4, FITQ_Q4K6].into_iter().chain(FITQ_STREAMS) {
            let rate = bits_per_weight(routed);
            let declared = if rate.fract() == 0.0 { serde_json::json!(rate as usize) } else { serde_json::json!(rate) };
            let storage = BTreeMap::from([
                ("model.layers.0.self_attn.q_a_proj".into(), fitq(8)),
                ("model.layers.1.mlp.shared_experts.down_proj".into(), fitq(8)),
                ("model.layers.1.mlp.experts.0.gate_proj".into(), fitq(routed)),
            ]);
            let (mut compact, mut manifest) = publication();
            for config in [&mut compact, &mut manifest] {
                let object = config.as_object_mut().unwrap();
                object.retain(|key, _| !matches!(key.as_str(), "head_bits" | "mtp_bits"));
                object.insert("bits".into(), declared.clone());
                object.insert("core_bits".into(), serde_json::json!(8));
            }
            manifest["codebook"] = "fitq".into();
            manifest["lm_head"] = false.into();
            check_gptqmodel_manifest(&compact, &manifest, &storage, 1).unwrap();
            // The routed width may also be declared as expert_bits: the code remains a separate identity.
            let mut expert = manifest.clone();
            expert["expert_bits"] = declared.clone();
            check_gptqmodel_manifest(&compact, &expert, &storage, 1).unwrap();
            assert_eq!(bits_per_weight(routed), declared.as_f64().unwrap());
            // The cap is per codebook: MCG stays integer K2..K5; MUL1 adds half-rate 2.5
            // FITQ supports each half step from 2 through 6.
            for codebook in ["mcg", "mul1"] {
                let mut other = manifest.clone();
                other["codebook"] = codebook.into();
                if rate > 5.0 || (rate.fract() != 0.0 && !(codebook == "mul1" && routed == FITQ_Q3K2P5)) {
                    let error = check_gptqmodel_manifest(&compact, &other, &BTreeMap::new(), 1).unwrap_err();
                    assert!(error.to_string().contains("integer in 2..5"), "{codebook} K{routed}: {error}");
                    if codebook == "mul1" {
                        assert!(error.to_string().contains(&format!("not {declared}")), "{codebook} K{routed}: {error}");
                    }
                } else if codebook == "mul1" && routed == FITQ_Q3K2P5 {
                    let mul1_storage: Exl3StorageMap = storage
                        .iter()
                        .map(|(k, v)| (k.clone(), Exl3Module { codebook: Exl3Codebook::Mul1, bits: if v.bits == FITQ_Q3K2P5 { EXL3_K2P5 } else { v.bits }, ..v.clone() }))
                        .collect();
                    check_gptqmodel_manifest(&compact, &other, &mul1_storage, 1).unwrap();
                }
            }
        }
        // A half-step rate and an integer-rate header must disagree.
        for (declared, headers) in [(serde_json::json!(2.5), 4), (serde_json::json!(4), FITQ_Q3K2P5)] {
            let storage = BTreeMap::from([("model.layers.1.mlp.experts.0.gate_proj".into(), fitq(headers))]);
            let (compact, mut manifest) = publication();
            manifest["codebook"] = "fitq".into();
            manifest["expert_bits"] = declared.clone();
            // Two backbone layers: layer 1 is a target layer, not MTP.
            let error = check_gptqmodel_manifest_with_role(&compact, &manifest, &storage, 2, true).unwrap_err();
            assert!(error.to_string().contains("routed width"), "{declared} vs K{headers}: {error}");
        }
        // expert_bits 2.5 outside FITQ is not a width.
        let (compact, mut manifest) = publication();
        manifest["expert_bits"] = serde_json::json!(2.5);
        let error = check_gptqmodel_manifest_with_role(&compact, &manifest, &BTreeMap::new(), 1, true).unwrap_err();
        assert!(error.to_string().contains("expert_bits must be an integer"), "{error}");
        let (mut compact, mut manifest) = publication();
        manifest["codebook"] = "fitq".into();
        // Quarter-step mixed FITQ declared rates (2.25..4.75) are admitted for FITQ only.
        for rate in [2.25, 2.75, 3.25, 3.75, 4.25, 4.75] {
            let mut fitq_compact = compact.clone();
            let mut fitq_manifest = manifest.clone();
            for config in [&mut fitq_compact, &mut fitq_manifest] {
                let object = config.as_object_mut().unwrap();
                object.retain(|key, _| !matches!(key.as_str(), "core_bits" | "head_bits" | "mtp_bits"));
                object.insert("bits".into(), serde_json::json!(rate));
            }
            fitq_manifest["lm_head"] = false.into();
            check_gptqmodel_manifest(&fitq_compact, &fitq_manifest, &BTreeMap::new(), 2).unwrap();
            for codebook in ["mcg", "mul1"] {
                let mut other = fitq_manifest.clone();
                other["codebook"] = codebook.into();
                let error = check_gptqmodel_manifest(&fitq_compact, &other, &BTreeMap::new(), 2).unwrap_err();
                assert!(error.to_string().contains("integer in 2..5"), "{codebook} {rate}: {error}");
            }
        }
        for bits in [serde_json::json!(1), serde_json::json!(1.75), serde_json::json!(7),
            serde_json::json!(8), serde_json::json!(6.25), serde_json::json!(6.5),
            serde_json::json!(25), serde_json::json!("3.5")] {
            compact["bits"] = bits.clone();
            manifest["bits"] = bits.clone();
            let error = check_gptqmodel_manifest(&compact, &manifest, &BTreeMap::new(), 2).unwrap_err();
            assert!(error.to_string().contains("FITQ base bits must be a finite rate in 2..=6"), "K{bits}: {error}");
        }
    }

    #[test]
    fn native_fp8_compact_and_full_claims_must_agree() {
        let official: Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/src/families/mistral_large4/official-config.json")).unwrap();
        let (mut compact, mut manifest) = publication();
        compact["native_quantization_config"] = official["quantization_config"].clone();
        manifest["native_quantization_config"] = official["quantization_config"].clone();
        check_gptqmodel_manifest(&compact, &manifest, &storage(), 2).unwrap();
        for key in ["quant_method", "activation_scheme", "weight_block_size", "modules_to_not_convert"] {
            let mut bad = manifest.clone();
            bad["native_quantization_config"].as_object_mut().unwrap().remove(key);
            assert!(check_gptqmodel_manifest(&compact, &bad, &storage(), 2).unwrap_err().to_string().contains(key));
        }
        compact.as_object_mut().unwrap().remove("native_quantization_config");
        assert!(check_gptqmodel_manifest(&compact, &manifest, &storage(), 2).unwrap_err().to_string()
            .contains("compact/full"));
    }

    #[test]
    fn native_fp8_claim_accepts_only_the_e4m3_fmt_official_ling_configs_carry() {
        let mut claim = serde_json::json!({"quantization_config": {"quant_method": "fp8",
            "activation_scheme": "dynamic", "weight_block_size": [128, 128], "fmt": "e4m3",
            "modules_to_not_convert": ["lm_head", "model.layers.4.mlp.gate"]}});
        let wrap = |claim: &Value| serde_json::json!({"native_quantization_config": claim["quantization_config"]});
        check_native_quantization_config(&wrap(&claim)).unwrap();
        claim["quantization_config"]["fmt"] = "e5m2".into();
        assert!(check_native_quantization_config(&wrap(&claim)).unwrap_err().to_string().contains("fmt"));
        claim["quantization_config"].as_object_mut().unwrap().remove("fmt");
        check_native_quantization_config(&wrap(&claim)).unwrap();
        claim["quantization_config"]["format"] = "e4m3".into();
        assert!(check_native_quantization_config(&wrap(&claim)).unwrap_err().to_string().contains("unexpected key format"));
    }

    #[test]
    fn mistral_consolidated_head_and_dspark_drafter_widths() {
        let module = |bits| Exl3Module { codebook: Exl3Codebook::Mcg, bits,
            input_features: 128, output_features: 128, tensors: BTreeMap::new() };
        let storage: Exl3StorageMap = BTreeMap::from([
            ("layers.0.attention.wq".into(), module(6)),
            ("layers.1.shared_experts.w2".into(), module(6)),
            ("layers.1.experts.0.w1".into(), module(4)),
            ("mtp_dspark.backbone.layers.0.attention.wq".into(), module(4)),
            ("output".into(), module(6)),
        ]);
        let (compact, manifest) = publication();
        check_gptqmodel_manifest(&compact, &manifest, &storage, 72).unwrap();
        let mut wrong = storage.clone();
        wrong.get_mut("output").unwrap().bits = 4;
        assert!(check_header_widths(&compact, &wrong, 72).unwrap_err().to_string().contains("head_bits"));
    }

    #[test]
    fn mtp_prefixes_and_backbone_boundary_select_only_mtp() {
        for stem in ["mtp.0.eh_proj", "mtp.layers.0.eh_proj", "model.mtp.layers.0.eh_proj",
            "language_model.model.layers.2.eh_proj", "model.language_model.layers.2.eh_proj"] {
            let mut storage = storage();
            let module = storage.remove("model.layers.2.eh_proj").unwrap();
            storage.insert(stem.into(), module);
            check_header_widths(&publication().0, &storage, 2).unwrap();
        }
    }

    #[test]
    fn mixed_width_contract_rejects_metadata_drift() {
        let (compact, manifest) = publication();
        for key in ["core_bits", "head_bits", "mtp_bits"] {
            for value in [Value::from(0), Value::from(6.5), Value::from("6"), Value::Null] {
                let mut wrong = manifest.clone();
                wrong[key] = value;
                assert!(check_gptqmodel_manifest(&compact, &wrong, &storage(), 2).is_err());
            }
            let mut wrong = compact.clone();
            wrong[key] = Value::from(3.0);
            assert!(check_gptqmodel_manifest(&wrong, &manifest, &storage(), 2).is_err());
        }
        for (key, value) in [("lm_head", Value::from(false)), ("lm_head", Value::from("true")),
            ("sym", Value::from(false)), ("calibration", Value::Null),
            ("per_module_metadata", Value::from("other.json:tensor_storage"))] {
            let mut wrong = manifest.clone();
            wrong[key] = value;
            assert!(check_gptqmodel_manifest(&compact, &wrong, &storage(), 2).is_err(), "accepted {key}");
        }
        let mut missing_head = storage();
        missing_head.remove("lm_head");
        assert!(check_header_widths(&manifest, &missing_head, 2).is_err());
        let mut native_head = manifest;
        native_head["lm_head"] = Value::from(false);
        native_head["head_bits"] = Value::from(16);
        check_header_widths(&native_head, &missing_head, 2).unwrap();
    }

    #[test]
    fn exllamav3_v171_mia_min_and_max_manifests_normalize_avg_bits_and_head() {
        use crate::formats::exl3_storage::EXL3_K2P5;
        let mul1 = |bits| Exl3Module {
            codebook: Exl3Codebook::Mul1,
            bits,
            input_features: 128,
            output_features: 128,
            tensors: BTreeMap::new(),
        };
        let orig = serde_json::json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
        });
        for (rate, mtp_bits, l0_bits) in [(2.92, 4usize, 3usize), (2.53, 3usize, EXL3_K2P5)] {
            let compact = serde_json::json!({
                "quant_method": "exl3",
                "version": "1.7.1",
                "head_bits": 6,
                "calibration": {"rows": 283, "cols": 4096},
                "out_scales": "auto",
                "codebook": "mul1",
                "original_quantization_config": orig,
                "mtp_bits": mtp_bits,
                "avg_bits": rate,
            });
            let manifest = serde_json::json!({
                "quant_method": "exl3",
                "version": "1.7.1",
                "bits": rate,
                "head_bits": 6,
                "calibration": {"rows": 283, "cols": 4096},
                "out_scales": "auto",
                "codebook": "mul1",
                "original_quantization_config": orig,
                "mtp_bits": mtp_bits,
                "tensor_storage": true,
            });
            check_exllamav3_manifest(&compact, &manifest).unwrap();

            let derived: Exl3StorageMap = BTreeMap::from([
                ("layers.0.attn.wq_a".into(), mul1(5)),
                ("layers.2.attn.indexer.wq_b".into(), mul1(6)),
                ("layers.0.ffn.experts.0.w1".into(), mul1(l0_bits)),
                ("layers.18.ffn.experts.0.w1".into(), mul1(EXL3_K2P5)),
                ("mtp.0.ffn.experts.0.w1".into(), mul1(mtp_bits)),
                ("mtp.0.main_proj".into(), mul1(mtp_bits)),
                ("mtp.0.attn.wq_a".into(), mul1(mtp_bits)),
                ("head".into(), mul1(6)),
            ]);
            check_header_widths(&compact, &derived, 40).unwrap();
            check_header_widths(&manifest, &derived, 40).unwrap();

            // `head` disagrees with `head_bits: 6` if stored at K5.
            let mut wrong_head = derived.clone();
            wrong_head.get_mut("head").unwrap().bits = 5;
            let err = check_header_widths(&compact, &wrong_head, 40).unwrap_err().to_string();
            assert!(err.contains("head_bits=6") && err.contains("head"), "{err}");

            // MTP dense module drift reports `mtp_bits`.
            let mut wrong_mtp = derived.clone();
            wrong_mtp.get_mut("mtp.0.main_proj").unwrap().bits = 6;
            let err = check_header_widths(&compact, &wrong_mtp, 40).unwrap_err().to_string();
            assert!(err.contains(&format!("mtp_bits={mtp_bits}")) && err.contains("main_proj"), "{err}");

            // Disagreement between config.json avg_bits and quantization_config.json bits fails closed.
            let mut rate_drift = manifest.clone();
            rate_drift["bits"] = serde_json::json!(rate + 0.1);
            let err = check_exllamav3_manifest(&compact, &rate_drift).unwrap_err().to_string();
            assert!(err.contains("disagree at bits"), "{err}");

            // Malformed rate in quantization_config.json blames quantization_config.json, never config.json.
            let mut bad_manifest_rate = manifest.clone();
            bad_manifest_rate["bits"] = serde_json::json!(99);
            let err = check_exllamav3_manifest(&compact, &bad_manifest_rate).unwrap_err().to_string();
            assert!(err.starts_with("quantization_config.json.bits=99") && !err.contains("config.json quantization_config"), "{err}");

            // Disagreement on original_quantization_config or mtp_bits fails closed.
            let mut mtp_drift = manifest.clone();
            mtp_drift["mtp_bits"] = serde_json::json!(mtp_bits + 1);
            assert!(check_exllamav3_manifest(&compact, &mtp_drift).unwrap_err().to_string().contains("mtp_bits"));
        }

        // Exact vocabulary head matcher checks: never false-match `markov_head` / `confidence_head`.
        assert!(head("head") && head("model.head") && head("lm_head") && head("model.lm_head") && head("output"));
        assert!(!head("mtp.2.markov_head") && !head("mtp.2.markov_head.markov_w1")
            && !head("mtp.2.confidence_head") && !head("mtp.2.confidence_head.proj")
            && !head("layers.0.attn.q_head"));
    }
}
