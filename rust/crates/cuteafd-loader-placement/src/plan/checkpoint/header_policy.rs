//! Pure config-driven checkpoint header and derived-FP8 selection policy.
//!
//! Mirrors the config-only `Family` hooks (`eager_native_core_headers`,
//! `eager_expert_header`, `fp8_native_tensor`) without requiring the Layer-3
//! family registry, so `CheckpointView` and `Checkpoint` operate identically in
//! Layer-1 crates, isolated family crates, and `cuteafd-transport`.
//! Verified 1-for-1 against `plan::family::registry()` in `cuteafd-loader`.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_io::formats::fitq2::Forms;
use serde_json::Value;

use super::opt_usize_field;
use crate::plan::names::indexed;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderFamily {
    Glm5,
    Glm5Flash,
    Glm54,
    Ling33,
    Qwen4Moe,
    Step5,
    Kimi,
    MuseSpark,
    Ergo,
    MistralLarge4,
    Inkling2,
    Inkling2Mini,
    Hy4Flash,
    Hy4,
    Ernie55Flash,
    NemoChonk,
    DeepseekV41,
}

impl HeaderFamily {
    /// Whether this family's routed MoE experts are gated (two FC1 halves: `gate` + `up`).
    /// Ungated `relu^2` / `clamped_relu2` families (`NemoChonk`, `Ergo`) return `false`.
    pub const fn routed_experts_are_gated(self) -> bool {
        !matches!(self, Self::NemoChonk | Self::Ergo)
    }
}

/// Strictly structural NemoChonk detection from consolidated `params.json` fields:
/// `hybrid_layer_pattern`, `gdp`, `residual.wide_residual`, and `moe.expert_latent_dim`.
/// Zero model-name matching and zero variant allowlists.
pub fn is_nemochonk_config(config: &Value) -> bool {
    config
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
        && config.get("gdp").and_then(Value::as_object).is_some()
        && config
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .and_then(Value::as_object)
            .is_some()
        && config
            .get("moe")
            .and_then(|m| m.get("expert_latent_dim"))
            .and_then(Value::as_u64)
            .is_some_and(|d| d > 0)
}

/// Whether a Hugging Face `config.json` declares a NemoChonk checkpoint (`model_type == "nemochonk"`
/// or `architectures` contains `"NemoChonkForCausalLM"`). FITQ 2.0 NemoChonk packages carry this
/// HF `config.json` alongside the authoritative Mistral `params.json`.
pub fn is_nemochonk_hf_config(config: &Value) -> bool {
    model_type(config) == Some("nemochonk") || has_arch(config, "NemoChonkForCausalLM")
}

fn json_values_agree(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            if let (Some(ua), Some(ub)) = (na.as_u64(), nb.as_u64()) {
                return ua == ub;
            }
            if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
                return ia == ib;
            }
            match (na.as_f64(), nb.as_f64()) {
                (Some(fa), Some(fb)) if fa.is_finite() && fb.is_finite() => {
                    let scale = fa.abs().max(fb.abs()).max(1.0);
                    (fa - fb).abs() <= 1e-6 * scale
                }
                _ => false,
            }
        }
        (Value::Array(aa), Value::Array(ab)) => {
            aa.len() == ab.len() && aa.iter().zip(ab.iter()).all(|(x, y)| json_values_agree(x, y))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            oa.len() == ob.len()
                && oa
                    .iter()
                    .all(|(k, va)| ob.get(k).is_some_and(|vb| json_values_agree(va, vb)))
        }
        _ => a == b,
    }
}

/// Verify that every shared geometry key present in `config` (`config.json`) agrees with
/// `params` (`params.json`), failing closed with the exact contradicting key name on any mismatch.
pub fn cross_check_nemochonk_config_and_params(config: &Value, params: &Value) -> Result<()> {
    ensure!(
        is_nemochonk_config(params),
        "companion params.json does not carry NemoChonk structural fields"
    );
    let check_u64 = |cfg_key: &str, params_ptr: &str, default: Option<u64>| -> Result<()> {
        let Some(val) = config.get(cfg_key).filter(|v| !v.is_null()) else {
            return Ok(());
        };
        let actual = val
            .as_u64()
            .with_context(|| format!("config.json {cfg_key} must be a non-negative integer, got {val}"))?;
        let expected = params
            .pointer(params_ptr)
            .and_then(Value::as_u64)
            .or(default)
            .with_context(|| {
                format!("config.json specifies {cfg_key}={actual} but params.json lacks {params_ptr}")
            })?;
        ensure!(
            actual == expected,
            "config.json contradicts params.json on key {cfg_key:?}: config.json has {actual}, params.json ({params_ptr}) has {expected}"
        );
        Ok(())
    };
    let check_f64 = |cfg_key: &str, params_ptr: &str, tol: f64| -> Result<()> {
        let Some(val) = config.get(cfg_key).filter(|v| !v.is_null()) else {
            return Ok(());
        };
        let actual = val
            .as_f64()
            .filter(|v| v.is_finite())
            .with_context(|| format!("config.json {cfg_key} must be a finite number, got {val}"))?;
        let expected = params
            .pointer(params_ptr)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .with_context(|| {
                format!("config.json specifies {cfg_key}={actual} but params.json lacks {params_ptr}")
            })?;
        ensure!(
            (actual - expected).abs() <= tol,
            "config.json contradicts params.json on key {cfg_key:?}: config.json has {actual}, params.json ({params_ptr}) has {expected}"
        );
        Ok(())
    };
    let check_bool = |cfg_key: &str, params_ptr: &str, default: Option<bool>| -> Result<()> {
        let Some(val) = config.get(cfg_key).filter(|v| !v.is_null()) else {
            return Ok(());
        };
        let actual = val
            .as_bool()
            .with_context(|| format!("config.json {cfg_key} must be a boolean, got {val}"))?;
        let expected = params
            .pointer(params_ptr)
            .and_then(Value::as_bool)
            .or(default)
            .with_context(|| {
                format!("config.json specifies {cfg_key}={actual} but params.json lacks {params_ptr}")
            })?;
        ensure!(
            actual == expected,
            "config.json contradicts params.json on key {cfg_key:?}: config.json has {actual}, params.json ({params_ptr}) has {expected}"
        );
        Ok(())
    };

    // HF-named geometry keys in `config.json` vs Mistral `params.json`.
    check_u64("num_hidden_layers", "/n_layers", None)?;
    check_u64("hidden_size", "/dim", None)?;
    check_u64("intermediate_size", "/hidden_dim", None)?;
    check_f64("activation_clamp", "/squared_relu_tanh_clamp_scale", 1e-6)?;
    check_u64("vocab_size", "/vocab_size", None)?;
    check_f64("rms_norm_eps", "/norm_eps", 1e-12)?;
    check_bool("tie_word_embeddings", "/tied_embeddings", Some(false))?;
    check_u64("max_position_embeddings", "/max_position_embeddings", None)?;
    check_u64("num_attention_heads", "/n_heads", None)?;
    check_u64("num_key_value_heads", "/n_kv_heads", None)?;
    check_u64("head_dim", "/head_dim", None)?;
    check_u64("index_topk", "/dsa/topk", None)?;
    check_u64("index_n_heads", "/dsa/n_heads", None)?;
    check_u64("index_head_dim", "/dsa/head_dim", None)?;
    check_f64("index_norm_eps", "/dsa/norm_eps", 1e-12)?;
    check_u64("gdp_heads", "/gdp/n_qk_heads", None)?;
    check_u64("gdp_heads", "/gdp/n_v_heads", None)?;
    check_u64("gdp_key_dim", "/gdp/qk_head_dim", None)?;
    check_u64("gdp_value_dim", "/gdp/v_head_dim", None)?;
    check_u64("gdp_rank", "/gdp/num_householder", None)?;
    check_u64("linear_conv_kernel_dim", "/gdp/conv_kernel_size", None)?;
    check_f64("gdp_decay_lower_bound", "/gdp/decay/lower_bound", 1e-6)?;
    check_u64("num_residual_streams", "/residual/wide_residual/num_residuals", None)?;
    check_f64("residual_max_forget", "/residual/wide_residual/retention/max_forget", 1e-6)?;
    check_u64("num_experts", "/moe/num_experts", None)?;
    check_u64("num_experts_per_tok", "/moe/num_experts_per_tok", None)?;
    check_u64("moe_intermediate_size", "/moe/expert_hidden_dim", None)?;
    check_u64("expert_hidden_size", "/moe/expert_latent_dim", None)?;
    check_f64("routed_scaling_factor", "/moe/routed_scale", 1e-6)?;
    check_u64("num_nextn_predict_layers", "/mtp/n_layers", Some(0))?;
    check_f64("rope_theta", "/rope_theta", 1e-6)?;

    if let Some(act_val) = config.get("hidden_act").filter(|v| !v.is_null()) {
        let act = act_val
            .as_str()
            .with_context(|| format!("config.json hidden_act must be a string, got {act_val}"))?;
        let ffn_type = params
            .get("ffn_type")
            .and_then(Value::as_str)
            .unwrap_or("squared_relu");
        ensure!(
            act == "clamped_relu2" && ffn_type == "squared_relu",
            "config.json contradicts params.json on key \"hidden_act\": config.json has {act:?}, params.json ffn_type has {ffn_type:?}"
        );
    }

    if let Some(sub_val) = config.get("sublayer_types").filter(|v| !v.is_null()) {
        let arr = sub_val.as_array().with_context(|| {
            format!("config.json sublayer_types must be an array, got {sub_val}")
        })?;
        let mut derived = String::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let kind = item.as_str().with_context(|| {
                format!("config.json sublayer_types[{idx}] must be a string, got {item}")
            })?;
            let ch = match kind {
                "linear_attention" => 'M',
                "indexed_attention" => '*',
                "feed_forward" => '-',
                "merged_experts" => 'E',
                other => bail!(
                    "config.json contradicts params.json on key \"sublayer_types\": unsupported entry {other:?} at index {idx}"
                ),
            };
            derived.push(ch);
        }
        let pattern = params
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .context("params.json lacks hybrid_layer_pattern")?;
        ensure!(
            derived == pattern,
            "config.json contradicts params.json on key \"sublayer_types\": derived pattern {derived:?} differs from params.json hybrid_layer_pattern {pattern:?}"
        );
    }

    // Cross-check EVERY non-null top-level key in `config.json` that also appears in `params.json`
    // (including Mistral-schema keys like `dim`, `n_layers`, `rope_theta`, `nope`, `yarn`, etc.)
    // so no contradicting key outside the HF-alias table is silently dropped during merge.
    let config_obj = config
        .as_object()
        .context("NemoChonk config.json root must be a JSON object")?;
    let params_obj = params
        .as_object()
        .context("NemoChonk params.json root must be a JSON object")?;
    for (key, cfg_val) in config_obj {
        if cfg_val.is_null() {
            continue;
        }
        if let Some(params_val) = params_obj.get(key) {
            ensure!(
                json_values_agree(cfg_val, params_val),
                "config.json contradicts params.json on key {key:?}: config.json has {cfg_val}, params.json has {params_val}"
            );
        }
    }
    Ok(())
}

/// Cross-check HF `config.json` against authoritative Mistral `params.json` and return a merged
/// config object combining `params.json`'s complete architecture metadata with `config.json`'s
/// quantization and HF metadata (`quantization_config`, `model_type`, `architectures`,
/// `transformers_weights`).
pub fn merge_nemochonk_config_with_params(config: &Value, params: &Value) -> Result<Value> {
    cross_check_nemochonk_config_and_params(config, params)?;
    let mut merged = params.clone();
    let obj = merged
        .as_object_mut()
        .context("NemoChonk params.json root must be a JSON object")?;
    for key in [
        "quantization_config",
        "model_type",
        "architectures",
        "transformers_weights",
    ] {
        if let Some(val) = config.get(key).filter(|v| !v.is_null()) {
            obj.insert(key.to_owned(), val.clone());
        }
    }
    Ok(merged)
}

/// Whether a NemoChonk `params.json` declares OCP MXFP8 E4M3 + UE8M0 (1x32) core
/// quantization metadata (`qscale_weight` present on Nano, absent on Flash; Ask #301).
pub fn is_nemochonk_mxfp8_core_config(config: &Value) -> bool {
    if !is_nemochonk_config(config) {
        return false;
    }
    let Some(q) = config.get("quantization").and_then(Value::as_object) else {
        return false;
    };
    q.get("qformat_weight").and_then(Value::as_str) == Some("fp8_e4m3")
        && q.get("qscheme_weight").and_then(Value::as_str) == Some("BLOCK")
        && q.get("block_size_out").and_then(Value::as_u64) == Some(1)
        && q.get("block_size_in").and_then(Value::as_u64) == Some(32)
        && q.get("use_ue8m0_for_qscales").and_then(Value::as_bool) == Some(true)
}

/// Whether a NemoChonk `params.json` / `config.json` declares EXL3/FITQ quantization metadata.
pub fn is_nemochonk_exl3_config(config: &Value) -> bool {
    is_nemochonk_config(config)
        && config
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(Value::as_str)
            == Some("exl3")
}

fn has_arch(config: &Value, target: &str) -> bool {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|archs| archs.iter().any(|a| a.as_str() == Some(target)))
}

fn model_type(config: &Value) -> Option<&str> {
    config.get("model_type").and_then(Value::as_str)
}

/// The checkpoints that share the `model_type` `bailing_moe_v3_vl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LingModel {
    /// Ling-3.3-flash.
    Flash33,
    /// Ling-3.3-flash-dspark, the drafter of Ling-3.3-flash.
    Drafter33,
}

/// Why the drafter is refused wherever a model to serve is expected.
pub const LING33_DRAFTER: &str = "this is Ling-3.3-flash-dspark, the drafter of Ling-3.3-flash and not a model to serve; \
    serve inclusionAI/Ling-3.3-flash";

/// Which Ling-3.3 checkpoint this is, `None` for any other model (including retired Ling-3.2-flash).
/// Every place that tells them apart asks here, and `family_of` in `scripts/lib/checkpoint-family.py` is the same rule.
/// The drafter comes first: it also carries the whole `text_config` of Ling-3.3-flash.
pub fn ling_model(config: &Value) -> Option<LingModel> {
    if model_type(config) != Some("bailing_moe_v3_vl") {
        return None;
    }
    if config.get("dspark_config").is_some_and(|drafter| !drafter.is_null()) {
        return Some(LingModel::Drafter33);
    }
    let text = config.get("text_config").filter(|v| v.is_object()).unwrap_or(config);
    let sparse = text.get("index_compress_ratio").and_then(Value::as_f64).is_some_and(|ratio| ratio > 1.0);
    sparse.then_some(LingModel::Flash33)
}

/// Whether `family` is the served Ling family (`ling33`).
pub fn is_ling_family(family: &str) -> bool {
    family == "ling33"
}

pub fn detect_header_family(config: &Value) -> Option<HeaderFamily> {
    if has_arch(config, "GlmMoeDsaForCausalLM") {
        return Some(HeaderFamily::Glm5);
    }
    if has_arch(config, "Glm5NextForConditionalGeneration") {
        return Some(HeaderFamily::Glm5Flash);
    }
    if model_type(config) == Some("glm_loop") {
        return Some(HeaderFamily::Glm54);
    }
    if ling_model(config) == Some(LingModel::Flash33) {
        return Some(HeaderFamily::Ling33);
    }
    if has_arch(config, "Qwen4MoeForConditionalGeneration") {
        return Some(HeaderFamily::Qwen4Moe);
    }
    if has_arch(config, "Step5ForConditionalGeneration")
        || has_arch(config, "Step5ForCausalLM")
        || matches!(model_type(config), Some("step5_vl" | "step5"))
    {
        return Some(HeaderFamily::Step5);
    }
    if has_arch(config, "KimiK3ForConditionalGeneration")
        || has_arch(config, "KimiK31ForConditionalGeneration")
        || matches!(model_type(config), Some("kimi_k3" | "kimi_k31"))
    {
        return Some(HeaderFamily::Kimi);
    }
    if config["model_type"] == "muse_spark"
        || config["text_config"]["model_type"] == "muse_spark_text"
        || has_arch(config, "MuseSparkForConditionalGeneration")
    {
        return Some(HeaderFamily::MuseSpark);
    }
    let text = config.get("text_config").filter(|v| v.is_object()).unwrap_or(config);
    if text["model_type"] == "ergo"
        || config["model_type"] == "ergo"
        || has_arch(config, "ErgoForCausalLM")
    {
        return Some(HeaderFamily::Ergo);
    }
    if has_arch(config, "MistralLarge4ForConditionalGeneration")
        || model_type(config) == Some("mistral_large4")
    {
        return Some(HeaderFamily::MistralLarge4);
    }
    if has_arch(config, "Inkling2ForConditionalGeneration")
        || model_type(config) == Some("inkling2")
    {
        return Some(HeaderFamily::Inkling2);
    }
    if has_arch(config, "Inkling2LoopForConditionalGeneration")
        || model_type(config) == Some("inkling2_loop")
    {
        return Some(HeaderFamily::Inkling2Mini);
    }
    if has_arch(config, "HYV4FlashForConditionalGeneration")
        || model_type(config) == Some("hy_v4_flash")
    {
        return Some(HeaderFamily::Hy4Flash);
    }
    if has_arch(config, "HYV4VLForConditionalGeneration")
        || model_type(config) == Some("hy_v4_vl")
    {
        return Some(HeaderFamily::Hy4);
    }
    if model_type(config) == Some("ernie5_5_moe")
        || has_arch(config, "Ernie5_5_MoeForCausalLM")
    {
        return Some(HeaderFamily::Ernie55Flash);
    }
    if is_nemochonk_config(config) {
        return Some(HeaderFamily::NemoChonk);
    }
    if has_arch(config, "DeepseekV41ForCausalLM") || model_type(config) == Some("deepseek_v41") {
        return Some(HeaderFamily::DeepseekV41);
    }
    None
}

pub fn eager_native_core_headers(config: &Value) -> bool {
    matches!(
        detect_header_family(config),
        Some(
            HeaderFamily::Glm5
                | HeaderFamily::Glm5Flash
                | HeaderFamily::Kimi
                | HeaderFamily::MuseSpark
                | HeaderFamily::Ergo
                | HeaderFamily::MistralLarge4
                | HeaderFamily::Hy4Flash
                | HeaderFamily::Hy4
                | HeaderFamily::Ernie55Flash
        )
    )
}

pub fn eager_expert_header(config: &Value, name: &str) -> bool {
    match detect_header_family(config) {
        Some(HeaderFamily::Inkling2) => {
            let Some(tail) = name.strip_prefix("model.llm.layers.") else {
                return false;
            };
            let Some((layer, tail)) = tail.split_once(".mlp.experts.") else {
                return false;
            };
            layer.parse::<usize>().is_ok()
                && matches!(
                    tail,
                    "w13_weight"
                        | "w2_weight"
                        | "0.gate_proj.trellis"
                        | "0.up_proj.trellis"
                        | "0.down_proj.trellis"
                )
        }
        Some(HeaderFamily::Inkling2Mini) => {
            let Some(tail) = name.strip_prefix("model.llm.layers.") else {
                return false;
            };
            let Some((layer, tail)) = tail.split_once(".mlp.experts.") else {
                return false;
            };
            layer.parse::<usize>().is_ok() && matches!(tail, "w13_weight" | "w2_weight")
        }
        Some(HeaderFamily::Hy4Flash) => {
            let Some(tail) = name.strip_prefix("model.layers.") else {
                return false;
            };
            let Some((layer, tail)) = tail.split_once(".mlp.experts.") else {
                return false;
            };
            layer.parse::<usize>().is_ok()
                && matches!(
                    tail,
                    "0.gate_proj.trellis"
                        | "0.gate_proj.mul1"
                        | "0.gate_proj.weight"
                        | "0.up_proj.trellis"
                        | "0.down_proj.trellis"
                )
        }
        Some(HeaderFamily::Hy4) => {
            let Some(tail) = name.strip_prefix("model.layers.") else {
                return false;
            };
            let Some((layer, tail)) = tail.split_once(".mlp.experts.") else {
                return false;
            };
            layer.parse::<usize>().is_ok()
                && matches!(
                    tail,
                    "0.gate_proj.trellis"
                        | "0.gate_proj.mul1"
                        | "0.gate_proj.weight"
                        | "0.up_proj.trellis"
                        | "0.down_proj.trellis"
                        | "gate_up_proj"
                        | "down_proj"
                )
        }
        Some(HeaderFamily::Ernie55Flash) => {
            let Some((_, tail)) = indexed(name, "model.layers.") else {
                return false;
            };
            matches!(
                tail.strip_prefix("block_sparse_moe.experts.0."),
                Some("w1.trellis" | "w1.mul1")
            )
        }
        _ => false,
    }
}

pub fn fp8_native_tensor(config: &Value, name: &str) -> bool {
    match detect_header_family(config) {
        Some(HeaderFamily::Glm5) => {
            let text = config.get("text_config").unwrap_or(config);
            let Some(first) = opt_usize_field(text, "num_hidden_layers") else {
                return false;
            };
            let Some(count) = opt_usize_field(text, "num_nextn_predict_layers") else {
                return false;
            };
            let Some(end) = first.checked_add(count) else {
                return false;
            };
            indexed(name, "model.layers.").is_some_and(|(layer, _)| (first..end).contains(&layer))
        }
        Some(HeaderFamily::Glm5Flash) => {
            let text = config.get("text_config").unwrap_or(config);
            let Some(first) = opt_usize_field(text, "num_hidden_layers") else {
                return false;
            };
            let Some(count) = opt_usize_field(text, "num_nextn_predict_layers") else {
                return false;
            };
            let Some(end) = first.checked_add(count) else {
                return false;
            };
            indexed(name, "model.language_model.layers.")
                .is_some_and(|(layer, _)| (first..end).contains(&layer))
        }
        Some(HeaderFamily::Hy4Flash | HeaderFamily::Hy4) => {
            let Some(layers) = config
                .get("dfly_num_hidden_layers")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
            else {
                return false;
            };
            layers > 0
                && indexed(name, "model.dfly_layers.")
                    .is_some_and(|(layer, _)| (0..layers).contains(&layer))
        }
        Some(HeaderFamily::Ernie55Flash) => name.starts_with("model.mtp."),
        // fp8-compact derives from original. Keep the entire bundled drafter native,
        // including the FC, attention and shared projections in newer MC manifests.
        Some(HeaderFamily::Qwen4Moe) => name.starts_with("mtp."),
        // MC NemoChonk `original` keeps MTP routed experts as native MXFP4; `fp8-compact`
        // converts BF16 core linears only and must leave `mtp_layers.0.experts.*` untouched.
        Some(HeaderFamily::NemoChonk) => name.starts_with("mtp_layers.0.experts."),
        // Step5 has fp8_mtp_core_qualified() == true, so fp8_native_tensor returns false.
        _ => false,
    }
}

/// LM head tensor stems for every recognized model family (matching `Component::LmHead`
/// in `Family::classify`), returning `None` for unrecognized architectures so callers fail closed.
pub fn lm_head_stems(config: &Value) -> Option<&'static [&'static str]> {
    if has_arch(config, "DeepseekV4ForCausalLM") || has_arch(config, "DeepseekV41ForCausalLM") {
        return Some(&["head"]);
    }
    if has_arch(config, "GlmMoeDsaForCausalLM")
        || has_arch(config, "Glm5NextForConditionalGeneration")
        || has_arch(config, "MiMoV2FlashForCausalLM")
        || has_arch(config, "MiMoV2ForCausalLM")
        || has_arch(config, "MiMoV2ProForCausalLM")
        || has_arch(config, "Qwen4ExpForConditionalGeneration")
        || has_arch(config, "Qwen4ExpForCausalLM")
        || has_arch(config, "Qwen4MoeForConditionalGeneration")
        || has_arch(config, "Qwen3_5ForConditionalGeneration")
        || model_type(config) == Some("qwen3_5")
        || has_arch(config, "Lfm3ForCausalLM")
        || model_type(config) == Some("lfm3")
        || model_type(config) == Some("glm_loop")
        || model_type(config) == Some("muse_glimmer")
        || has_arch(config, "Step5ForConditionalGeneration")
        || has_arch(config, "Step5ForCausalLM")
        || matches!(model_type(config), Some("step5_vl" | "step5"))
        || config["model_type"] == "muse_spark"
        || config["text_config"]["model_type"] == "muse_spark_text"
        || has_arch(config, "MuseSparkForConditionalGeneration")
        || has_arch(config, "HYV4FlashForConditionalGeneration")
        || model_type(config) == Some("hy_v4_flash")
        || has_arch(config, "HYV4VLForConditionalGeneration")
        || model_type(config) == Some("hy_v4_vl")
        || ling_model(config) == Some(LingModel::Flash33)
    {
        return Some(&["lm_head"]);
    }
    if model_type(config) == Some("ernie5_5_moe") || has_arch(config, "Ernie5_5_MoeForCausalLM") {
        return Some(&["lm_head", "model.lm_head"]);
    }
    if has_arch(config, "KimiK3ForConditionalGeneration")
        || has_arch(config, "KimiK31ForConditionalGeneration")
        || matches!(model_type(config), Some("kimi_k3" | "kimi_k31"))
        || has_arch(config, "MiniMaxM3SparseForConditionalGeneration")
        || (model_type(config) == Some("minimax_m3_vl") && config.get("vision_config").is_some())
    {
        return Some(&["language_model.lm_head"]);
    }
    let text = config.get("text_config").filter(|v| v.is_object()).unwrap_or(config);
    if text["model_type"] == "ergo"
        || config["model_type"] == "ergo"
        || has_arch(config, "ErgoForCausalLM")
        || has_arch(config, "MistralLarge4ForConditionalGeneration")
        || model_type(config) == Some("mistral_large4")
        || is_nemochonk_config(config)
    {
        return Some(&["output"]);
    }
    if has_arch(config, "Inkling2ForConditionalGeneration")
        || model_type(config) == Some("inkling2")
        || has_arch(config, "Inkling2LoopForConditionalGeneration")
        || model_type(config) == Some("inkling2_loop")
    {
        return Some(&["model.llm.unembed"]);
    }
    if has_arch(config, "DFlash2DraftModel")
        || config.get("speculators_model_type").and_then(Value::as_str) == Some("dspark")
        || has_arch(config, "DSparkDraftModel")
        || has_arch(config, "Qwen3DSparkModel")
    {
        return Some(&[]);
    }
    None
}

/// Family ID matching `plan::family::detect(checkpoint).map(|f| f.id())`, computed
/// purely from `config.json` without depending on Layer-3 `REGISTRY`.
pub fn detect_family_id(config: &Value) -> Option<&'static str> {
    if has_arch(config, "DeepseekV41ForCausalLM") { return Some("deepseek_v41"); }
    if has_arch(config, "DeepseekV4ForCausalLM") { return Some("deepseek_v4"); }
    if has_arch(config, "GlmMoeDsaForCausalLM") { return Some("glm5"); }
    if has_arch(config, "Glm5NextForConditionalGeneration") { return Some("glm5_flash"); }
    if model_type(config) == Some("glm_loop") { return Some("glm54"); }
    if has_arch(config, "MiMoV2FlashForCausalLM")
        || has_arch(config, "MiMoV2ForCausalLM")
        || has_arch(config, "MiMoV2ProForCausalLM")
    {
        return Some("mimo_v2");
    }
    if has_arch(config, "Qwen4ExpForConditionalGeneration")
        || has_arch(config, "Qwen4ExpForCausalLM")
    {
        return Some("qwen4");
    }
    if has_arch(config, "Qwen4MoeForConditionalGeneration") { return Some("qwen4_moe"); }
    if has_arch(config, "Qwen3_5ForConditionalGeneration") || model_type(config) == Some("qwen3_5") {
        return Some("qwen3_5");
    }
    if model_type(config) == Some("muse_glimmer") { return Some("muse_glimmer"); }
    if model_type(config) == Some("lfm3") || has_arch(config, "Lfm3ForCausalLM") {
        return Some("lfm3");
    }
    if has_arch(config, "Step5ForConditionalGeneration")
        || has_arch(config, "Step5ForCausalLM")
        || matches!(model_type(config), Some("step5_vl" | "step5"))
    {
        return Some("step5");
    }
    if has_arch(config, "KimiK3ForConditionalGeneration")
        || has_arch(config, "KimiK31ForConditionalGeneration")
        || matches!(model_type(config), Some("kimi_k3" | "kimi_k31"))
    {
        return Some("kimi_k3");
    }
    if config["model_type"] == "muse_spark"
        || config["text_config"]["model_type"] == "muse_spark_text"
        || has_arch(config, "MuseSparkForConditionalGeneration")
    {
        return Some("muse_spark");
    }
    let text = config.get("text_config").filter(|v| v.is_object()).unwrap_or(config);
    if text["model_type"] == "ergo"
        || config["model_type"] == "ergo"
        || has_arch(config, "ErgoForCausalLM")
    {
        return Some("ergo");
    }
    if has_arch(config, "MistralLarge4ForConditionalGeneration")
        || model_type(config) == Some("mistral_large4")
    {
        return Some("mistral_large4");
    }
    if has_arch(config, "MiniMaxM3SparseForConditionalGeneration")
        || (model_type(config) == Some("minimax_m3_vl") && config.get("vision_config").is_some())
    {
        return Some("minimax_m3");
    }
    if has_arch(config, "Inkling2ForConditionalGeneration") || model_type(config) == Some("inkling2") {
        return Some("inkling2");
    }
    if has_arch(config, "Inkling2LoopForConditionalGeneration")
        || model_type(config) == Some("inkling2_loop")
    {
        return Some("inkling2_mini");
    }
    if has_arch(config, "HYV4FlashForConditionalGeneration")
        || model_type(config) == Some("hy_v4_flash")
    {
        return Some("hy4_flash");
    }
    if has_arch(config, "HYV4VLForConditionalGeneration") || model_type(config) == Some("hy_v4_vl") {
        return Some("hy4");
    }
    if model_type(config) == Some("ernie5_5_moe") || has_arch(config, "Ernie5_5_MoeForCausalLM") {
        return Some("ernie55_flash");
    }
    if let Some(ling) = ling_model(config) {
        return Some(match ling {
            LingModel::Flash33 => "ling33",
            LingModel::Drafter33 => "dspark",
        });
    }
    if is_nemochonk_config(config) {
        return Some("nemochonk");
    }
    if has_arch(config, "DFlash2DraftModel") { return Some("dflash2"); }
    if config.get("speculators_model_type").and_then(Value::as_str) == Some("dspark")
        || has_arch(config, "DSparkDraftModel")
        || has_arch(config, "Qwen3DSparkModel")
    {
        return Some("dspark");
    }
    None
}

/// Per-layer routed-expert FFN activations derived purely from `checkpoint.config`,
/// matching the family config parsers without depending on Layer-2 family crates.
pub fn fp8_routed_activations(checkpoint: &super::Checkpoint) -> anyhow::Result<Vec<cuteafd_core::FfnActivation>> {
    use anyhow::{ensure, Context};
    use cuteafd_core::FfnActivation;
    let family = detect_family_id(&checkpoint.config);
    let text = checkpoint.config.get("text_config").filter(|v| v.is_object()).unwrap_or(&checkpoint.config);
    match family {
        Some(ling) if is_ling_family(ling) => {
            let layers = text["num_hidden_layers"].as_u64().context("Ling lacks num_hidden_layers")? as usize;
            let first_dense = text.get("first_k_dense_replace").and_then(Value::as_u64).unwrap_or(0) as usize;
            let routed = text["expert_swiglu_limit_list"].as_array().context("Ling lacks expert_swiglu_limit_list")?;
            let shared = text["share_expert_swiglu_limit_list"].as_array().context("Ling lacks share_expert_swiglu_limit_list")?;
            ensure!(routed.len() == layers && shared.len() == layers, "Ling swiglu_limit_list length mismatch");
            let mtp = checkpoint.contains_tensor(&format!("model.layers.{layers}.eh_proj.weight"));
            let mut out = Vec::with_capacity(layers + usize::from(mtp));
            for layer in 0..layers + usize::from(mtp) {
                let is_shared = layer < first_dense;
                let list = if is_shared { shared } else { routed };
                let limit = list.get(layer).and_then(Value::as_f64).filter(|&v| v > 0.0).map(|v| v as f32);
                out.push(match limit {
                    Some(limit) => FfnActivation::SiluPostClampFp32Product { limit },
                    None if is_shared => FfnActivation::SiluBf16Product { limit: None },
                    None => FfnActivation::SiluFp32Once,
                });
            }
            Ok(out)
        }
        Some("step5") => {
            let layers = text["num_hidden_layers"].as_u64().context("Step-5 requires num_hidden_layers")? as usize;
            let mtp = text["num_nextn_predict_layers"].as_u64().context("missing num_nextn_predict_layers")? as usize;
            let total = layers + mtp;
            let arr = text["swiglu_limits"].as_array().context("Step-5 requires swiglu_limits")?;
            ensure!(arr.len() == total, "Step-5 swiglu_limits length mismatch");
            arr.iter().map(|v| {
                let limit = v.as_f64().context("invalid SwiGLU limit")? as f32;
                FfnActivation::SiluPostClampFp32Product { limit }.validate().map_err(anyhow::Error::msg)
            }).collect()
        }
        Some("minimax_m3") => {
            let layers = text["num_hidden_layers"].as_u64().context("MiniMax M3 lacks num_hidden_layers")? as usize;
            let alpha = text["swiglu_alpha"].as_f64().filter(|x| x.is_finite() && *x > 0.0).context("MiniMax M3 swiglu_alpha")? as f32;
            let limit = text["swiglu_limit"].as_f64().filter(|x| x.is_finite() && *x > 0.0).context("MiniMax M3 swiglu_limit")? as f32;
            Ok(vec![FfnActivation::SwigluOai { alpha, beta: 1.0, limit }; layers])
        }
        Some("inkling2" | "inkling2_mini") => {
            let layers = text["num_hidden_layers"].as_u64().context("Inkling2 lacks num_hidden_layers")? as usize;
            let beta = text["mlp_gate_softcap"].as_f64().filter(|x| x.is_finite()).context("Inkling2 mlp_gate_softcap")? as f32;
            let linear_beta = text["mlp_up_softcap"].as_f64().filter(|x| x.is_finite()).context("Inkling2 mlp_up_softcap")? as f32;
            Ok(vec![FfnActivation::Situ { beta, linear_beta: Some(linear_beta) }; layers])
        }
        Some("ergo") => {
            let layers = text["num_hidden_layers"].as_u64().context("Ergo lacks num_hidden_layers")? as usize;
            Ok(vec![FfnActivation::Relu2; layers])
        }
        _ if text.get("ffn_type").and_then(Value::as_str) == Some("squared_relu")
            && text.get("squared_relu_tanh_clamp_scale").is_some()
            && text.get("moe").and_then(Value::as_object).is_some() =>
        {
            let layers = text.get("n_layers").and_then(Value::as_u64)
                .context("consolidated squared_relu MoE config lacks n_layers")? as usize;
            let mtp = text.pointer("/mtp/n_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
            let limit = text["squared_relu_tanh_clamp_scale"].as_f64()
                .context("invalid squared_relu_tanh_clamp_scale")? as f32;
            let activation = FfnActivation::ClampedRelu2 { limit }.validate().map_err(anyhow::Error::msg)?;
            Ok(vec![activation; layers.checked_add(mtp).context("layer count overflow")?])
        }
        _ => Ok(Vec::new()),
    }
}

/// External-drafter GLMs never own the original view's native MTP core.
pub fn is_unused_glm_mtp_tensor(config: &Value, name: &str) -> bool {
    if !matches!(
        detect_header_family(config),
        Some(HeaderFamily::Glm5 | HeaderFamily::Glm5Flash)
    ) {
        return false;
    }
    let text = config.get("text_config").unwrap_or(config);
    let Some(layers) = text["num_hidden_layers"].as_u64().map(|n| n as usize) else {
        return false;
    };
    let Some(stripped) = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))
    else {
        return false;
    };
    indexed(stripped, "layers.").is_some_and(|(layer, _)| layer >= layers)
}

/// The FITQ 2.0 forms a family's engine takes beyond exact and fully rotated tensors. A family without an entry
/// refuses packages that hold them.
pub fn fitq2_forms(config: &Value) -> Forms {
    fitq2_forms_with_native_non128(config, false)
}

/// Like [`fitq2_forms`], opting Ling-3.3 and GLM-5.4 into native `#1405` packed GPU execution
/// for `kv_a` (`plain8 rot_in=128, rot_out=64`) and `fq6` vision GEMMs (`rot_in in {16, 128}, rot_out=1`)
/// when `native_non128` is `true` (keeping Ling-3.3 `pos_embed.weight` as a decoded lookup table).
pub fn fitq2_forms_with_native_non128(config: &Value, native_non128: bool) -> Forms {
    match detect_header_family(config) {
        // Native #1619 packed fq6 vision GEMMs (rot_in in {16, 128}, rot_out=1) run directly
        // from the single vision arena without a dequantized BF16 cache; non-`fq6` (e.g. `fq4`,
        // `plain8`) or legacy `rot_out > 1` `vit.*` encodings stay `Kind::Unused` so they parse
        // and fall back cleanly to the companion tower via `second_source::with_source`.
        Some(HeaderFamily::Hy4Flash) => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            native_fq6_vision: true,
            native_fq6_rot64: &["model.dfly_layers.*.self_attn.kv_a_proj_with_mqa.weight"],
            unused: Some("vit."),
            ..Forms::default()
        },
        // Stock fitq v2.0.1 (--head fq6 --vision fq6 --mtp fq6): input-rotated head (rot_out=1),
        // kv_a (rot_out=64, including layer 78 MTP), and all 124 2D vision matrices (rot_out=1).
        // Default keeps Bf16Rows load decoding (#1414); opt-in native_non128 keeps kv_a and all
        // 124 vision GEMMs in native packed GPU storage (#1405).
        Some(HeaderFamily::Glm54) if native_non128 => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            native_plain8_rot64: true,
            native_fq6_vision: true,
            // Stock checkpoints that encode kv_a as fq6 (instead of plain8) still fall back to Bf16Rows;
            // plain8 rot_out=64 kv_a is handled natively by `native_plain8_rot64` before `decoded`.
            decoded: &["model.language_model.layers.*.self_attn.kv_a_proj_with_mqa.weight"],
            ..Forms::default()
        },
        Some(HeaderFamily::Glm54) => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            decoded: &[
                "model.language_model.layers.*.self_attn.kv_a_proj_with_mqa.weight",
                "model.visual.blocks.*.attn.qkv.weight",
                "model.visual.blocks.*.attn.proj.weight",
                "model.visual.blocks.*.mlp.gate_proj.weight",
                "model.visual.blocks.*.mlp.up_proj.weight",
                "model.visual.blocks.*.mlp.down_proj.weight",
                "model.visual.merger.proj.weight",
                "model.visual.merger.gate_proj.weight",
                "model.visual.merger.up_proj.weight",
                "model.visual.merger.down_proj.weight",
            ],
            ..Forms::default()
        },
        Some(HeaderFamily::Glm5Flash) => Forms { int8row_embedding: true, input_rotated_head: true, ..Forms::default() },
        // Stock fitq v2.0.1 encodes kv_a (plain8 rot_in=128 rot_out=64) and the 111 vision matrices (fq6 rot_out=1).
        // Under native_non128 (#1405), kv_a stays native plain8_rot64 and the 110 vision GEMMs stay
        // native fq6 (rot_in=16 for linear_fc2, rot_in=128 for the rest); only pos_embed.weight
        // (an interpolated lookup table, not a linear GEMM) stays decoded BF16.
        Some(HeaderFamily::Ling33) if native_non128 => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            native_plain8_rot64: true,
            native_fq6_vision: true,
            // KDA f_proj and g_proj in FP8 as the source has them (#1666).
            block_float: true,
            decoded: &["model.visual.pos_embed.weight"],
            ..Forms::default()
        },
        Some(HeaderFamily::Ling33) => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            block_float: true,
            decoded: &[
                "model.layers.*.attention.kv_a_proj_with_mqa.weight",
                "model.visual.pos_embed.weight",
                "model.visual.blocks.*.attn.qkv.weight",
                "model.visual.blocks.*.attn.proj.weight",
                "model.visual.blocks.*.mlp.linear_fc1.weight",
                "model.visual.blocks.*.mlp.linear_fc2.weight",
                "linear_proj.0.weight",
                "linear_proj.2.weight",
            ],
            ..Forms::default()
        },
        // DeepSeek V4.1 FITQ 2.0 (#1535): int8row embedding, input-rotated head, page-cache-backed
        // Engram tables (int8row / packedrow fq6), and native #1405 packed fq6 vision matrices
        // (zero persistent BF16 vision weight cache).
        Some(HeaderFamily::DeepseekV41) => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            mapped_tables: true,
            native_fq6_vision: true,
            ..Forms::default()
        },
        // NemoChonk FITQ 2.0 (#1537 / #1612): int8row embedding, input-rotated head (`Bf16Rows`),
        // native packed `fq6` Pixtral matrices, and ragged per-expert intermediate widths.
        Some(HeaderFamily::NemoChonk) => Forms {
            int8row_embedding: true,
            input_rotated_head: true,
            native_fq6_vision: true,
            ragged_experts: true,
            ..Forms::default()
        },
        _ => Forms::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::checkpoint::{CheckpointView, CoreView};
    use cuteafd_loader_io::formats::fitq2::{fixture::generate_every_form, Kind};
    use serde_json::json;

    /// Hy4-flash takes int8row embedding, input-rotated head, and native fq6 vision; GLM Flash takes
    /// those of the vocabulary. The others refuse each one for its own reason.
    #[test]
    fn fitq2_forms_are_stated_per_family() {
        const FORMS: [(&str, &str); 4] = [
            ("model.embed_tokens.weight", "storage kind int8row is not supported"),
            ("lm_head.weight", "rot_in=128 rot_out=1"),
            ("vit.layers.0.mlp.fc1.weight", "N = 144 must be a positive multiple of 128"),
            ("VIT.in.fc2", "invalid signs block or length"), // of a rotation of 16
        ];
        const FC2: &str = "vit.layers.0.mlp.fc2.weight"; // refused for both vision reasons
        // The package with every form, or with `form` alone.
        let open = |config: &Value, form: Option<&str>| {
            let dir = tempfile::tempdir().unwrap();
            generate_every_form(dir.path(), config.clone(), |root| {
                let Some(form) = form else { return };
                root["tensors"].as_object_mut().unwrap()
                    .retain(|name, _| name == form || name != FC2 && FORMS.iter().all(|(other, _)| name != other));
            });
            CheckpointView::select(dir.path(), CoreView::Original)
        };
        let hy4_flash = json!({"model_type":"hy_v4_flash"});
        assert_eq!(
            fitq2_forms(&hy4_flash),
            Forms {
                int8row_embedding: true,
                input_rotated_head: true,
                native_fq6_vision: true,
                native_fq6_rot64: &["model.dfly_layers.*.self_attn.kv_a_proj_with_mqa.weight"],
                unused: Some("vit."),
                ..Forms::default()
            }
        );
        // Hy4-flash accepts the whole legacy fixture (unused rot_out > 1 vision + 16-wide signs).
        let view = open(&hy4_flash, None).unwrap();
        assert_eq!(view.fitq2().unwrap().records["model.embed_tokens.weight"].kind, Kind::Int8Row);
        assert_eq!(view.fitq2().unwrap().records["vit.layers.0.mlp.fc1.weight"].kind, Kind::Unused);
        assert_eq!(view.fitq2().unwrap().records["vit.layers.0.mlp.fc2.weight"].kind, Kind::Unused);
        assert_eq!(view.fitq2().unwrap().records["VIT.in.fc2"].kind, Kind::Unused);
        for config in [
            json!({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}),
            json!({"model_type":"muse_glimmer"}),
            json!({"model_type":"hy_v4_vl"}),
        ] {
            assert_eq!(fitq2_forms(&config), Forms::default(), "{config}");
            for (form, reason) in FORMS {
                let error = format!("{:#}", open(&config, Some(form)).err().unwrap());
                assert!(error.contains(form) && error.contains(reason), "{config} {form}: {error}");
            }
        }
        let nemochonk = json!({"hybrid_layer_pattern":"A","gdp":{},"residual":{"wide_residual":{}},"moe":{"expert_latent_dim":128}});
        assert_eq!(
            fitq2_forms(&nemochonk),
            Forms {
                int8row_embedding: true,
                input_rotated_head: true,
                native_fq6_vision: true,
                ragged_experts: true,
                ..Forms::default()
            }
        );
        let glm_flash = json!({"architectures":["Glm5NextForConditionalGeneration"]});
        assert_eq!(fitq2_forms(&glm_flash), Forms { int8row_embedding: true, input_rotated_head: true, ..Forms::default() });
        for (form, reason) in &FORMS[2..] {
            let error = format!("{:#}", open(&glm_flash, Some(form)).err().unwrap());
            assert!(error.contains(form) && error.contains(reason), "{form}: {error}");
        }
        // Hy4-flash reads the vocabulary + unused vision records; removing other records leaves orphan weight_map entries.
        for (config, forms) in [(&hy4_flash, &FORMS[..3]), (&glm_flash, &FORMS[..2])] {
            for (form, _) in forms {
                let error = format!("{:#}", open(config, Some(form)).err().unwrap());
                assert!(error.contains("orphan weight_map entry"), "{form}: {error}");
            }
        }
    }

    #[test]
    fn hy4_flash_fitq2_forms_accept_native_fq6_vision_and_refuse_unsupported_kinds() {
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        let cfg = json!({"model_type":"hy_v4_flash"});
        let dir = tempfile::tempdir().unwrap();
        let (s128, p128) = signs_record(1152, 128, 1);
        let (s16, p16) = signs_record(4304, 16, 2);
        let (mut q, pq) = linear_record("fq6", [1152, 1152], [128, 1], "VISION.in.q", 3);
        q["role"] = json!("vision");
        let (mut fc1, pfc1) = linear_record("fq6", [4304, 1152], [128, 1], "VISION.in.q", 4);
        fc1["role"] = json!("vision");
        let (mut fc2, pfc2) = linear_record("fq6", [1152, 4304], [16, 1], "VISION.in.fc2", 5);
        fc2["role"] = json!("vision");
        write_package(
            dir.path(),
            cfg.clone(),
            vec![
                ("VISION.in.q", -1, (s128, p128)),
                ("VISION.in.fc2", -1, (s16, p16)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (q, pq)),
                ("vit.layers.0.mlp.dense_h_to_4h.weight", -1, (fc1, pfc1)),
                ("vit.layers.0.mlp.dense_4h_to_h.weight", -1, (fc2, pfc2)),
            ],
            |_| {},
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let manifest = view.fitq2().unwrap();
        assert_eq!(
            manifest.records["vit.layers.0.self_attn.q_proj.weight"].kind,
            Kind::NativeVisionFq6 { marker: 1046, rot_in: 128, sign_in: "VISION.in.q".into() }
        );
        assert_eq!(
            manifest.records["vit.layers.0.mlp.dense_4h_to_h.weight"].kind,
            Kind::NativeVisionFq6 { marker: 1046, rot_in: 16, sign_in: "VISION.in.fc2".into() }
        );
        assert_eq!(manifest.records["VISION.in.fc2"].kind, Kind::Signs);

        // Structurally valid non-fq6 `vit.*` (fq4 rot_out=1) classifies as `Kind::Unused` along
        // with its unshared signs so Hy4-flash can fall back to a companion tower instead of
        // failing checkpoint open before `second_source::tower` runs.
        let fq4 = tempfile::tempdir().unwrap();
        let (sb, psb) = signs_record(1152, 128, 7);
        let (mut q4, pq4) = linear_record("fq4", [1152, 1152], [128, 1], "VISION.in.q4", 8);
        q4["role"] = json!("vision");
        write_package(
            fq4.path(),
            cfg.clone(),
            vec![
                ("VISION.in.q4", -1, (sb, psb)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (q4, pq4)),
            ],
            |_| {},
        );
        let fq4_view = CheckpointView::select(fq4.path(), CoreView::Original).unwrap();
        let fq4_manifest = fq4_view.fitq2().unwrap();
        assert_eq!(fq4_manifest.records["vit.layers.0.self_attn.q_proj.weight"].kind, Kind::Unused);
        assert_eq!(fq4_manifest.records["VISION.in.q4"].kind, Kind::Unused);

        // Malformed native fq6 under `vit.*` (rot_out=1, invalid rot_in=32) still fails closed.
        let bad_fq6 = tempfile::tempdir().unwrap();
        let (s32, ps32) = signs_record(1152, 32, 9);
        let (mut q32, pq32) = linear_record("fq6", [1152, 1152], [32, 1], "VISION.in.q32", 10);
        q32["role"] = json!("vision");
        write_package(
            bad_fq6.path(),
            cfg,
            vec![
                ("VISION.in.q32", -1, (s32, ps32)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (q32, pq32)),
            ],
            |_| {},
        );
        let err = format!("{:#}", CheckpointView::select(bad_fq6.path(), CoreView::Original).unwrap_err());
        assert!(err.contains("native fq6 vision requires rot_in in {16, 128}"), "{err}");

        // Families with `native_fq6_vision` and no `unused` prefix still fail closed on fq4 rot_out=1.
        let v41_bad = tempfile::tempdir().unwrap();
        let (sv, psv) = signs_record(1024, 128, 11);
        let (mut v4, pv4) = linear_record("fq4", [1024, 1024], [128, 1], "VISION.in.v4", 12);
        v4["role"] = json!("vision");
        write_package(
            v41_bad.path(),
            json!({"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41"}),
            vec![
                ("VISION.in.v4", -1, (sv, psv)),
                ("visual.blocks.0.attn.qkv.weight", -1, (v4, pv4)),
            ],
            |_| {},
        );
        let v41_err = format!(
            "{:#}",
            CheckpointView::select(v41_bad.path(), CoreView::Original).unwrap_err()
        );
        assert!(
            v41_err.contains("FITQ requires rot_in=rot_out=128, found rot_in=128 rot_out=1"),
            "{v41_err}"
        );
    }

    #[test]
    fn ling33_fitq2_forms_cover_kva_and_111_vision_matrices_only() {
        let ling33 = json!({
            "architectures": ["BailingMoeV3VLForConditionalGeneration"],
            "model_type": "bailing_moe_v3_vl",
            "text_config": {
                "model_type": "bailing_hybrid",
                "index_compress_ratio": 4,
                "index_topk": 2048,
                "index_n_heads": 32,
            }
        });
        let forms = fitq2_forms(&ling33);
        assert!(forms.int8row_embedding && forms.input_rotated_head && forms.unused.is_none());
        assert_eq!(forms.decoded, &[
            "model.layers.*.attention.kv_a_proj_with_mqa.weight",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.*.attn.qkv.weight",
            "model.visual.blocks.*.attn.proj.weight",
            "model.visual.blocks.*.mlp.linear_fc1.weight",
            "model.visual.blocks.*.mlp.linear_fc2.weight",
            "linear_proj.0.weight",
            "linear_proj.2.weight",
        ]);
        let matches = |name: &str| {
            forms.decoded.iter().any(|pattern| {
                pattern.split('.').count() == name.split('.').count()
                    && pattern.split('.').zip(name.split('.')).all(|(want, part)| {
                        want == part || want == "*" && !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())
                    })
            })
        };
        for layer in [7usize, 15, 23, 31, 39, 47, 55, 63, 71] {
            assert!(matches(&format!("model.layers.{layer}.attention.kv_a_proj_with_mqa.weight")));
        }
        assert!(matches("model.visual.pos_embed.weight"));
        assert!(matches("linear_proj.0.weight"));
        assert!(matches("linear_proj.2.weight"));
        let mut vision_matches = 3usize;
        for block in 0..27 {
            for leaf in ["attn.qkv.weight", "attn.proj.weight", "mlp.linear_fc1.weight", "mlp.linear_fc2.weight"] {
                assert!(matches(&format!("model.visual.blocks.{block}.{leaf}")));
                vision_matches += 1;
            }
        }
        assert_eq!(vision_matches, 111);
        for unlisted in [
            "model.layers.0.attention.q_proj.weight",
            "model.layers.7.attention.q_a_proj.weight",
            "model.layers.4.mlp.experts.0.gate_proj.weight",
            "linear_proj.1.weight",
            "model.visual.patch_embed.proj.weight",
        ] {
            assert!(!matches(unlisted), "{unlisted} must not be Forms::decoded");
        }
    }

    #[test]
    fn glm54_fitq2_forms_cover_head_kva_and_124_vision_matrices_only() {
        let glm54 = json!({
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
        });
        let forms = fitq2_forms(&glm54);
        assert!(forms.int8row_embedding && forms.input_rotated_head && forms.unused.is_none());
        let matches = |name: &str| {
            forms.decoded.iter().any(|pattern| {
                pattern.split('.').count() == name.split('.').count()
                    && pattern.split('.').zip(name.split('.')).all(|(want, part)| {
                        want == part || want == "*" && !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())
                    })
            })
        };
        for layer in [0usize, 2, 3, 77, 78] {
            assert!(matches(&format!("model.language_model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight")));
        }
        let mut vision_matches = 0usize;
        for (leaf, shape) in cuteafd_loader_io::media::vision_contracts::glm::GLM54.tensors() {
            let full = format!("model.visual.{leaf}");
            let want = shape.len() == 2 && leaf.ends_with(".weight");
            assert_eq!(matches(&full), want, "{full}");
            if want {
                vision_matches += 1;
            }
        }
        assert_eq!(vision_matches, 124);
        for unlisted in [
            "lm_head.weight",
            "model.language_model.layers.0.self_attn.q_a_proj.weight",
            "model.language_model.layers.3.mlp.shared_experts.down_proj.weight",
            "model.language_model.layers.3.mlp.experts.0.gate_proj.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.downsample.weight",
            "model.visual.blocks.0.attn.qkv.bias",
        ] {
            assert!(!matches(unlisted), "{unlisted} must not be Forms::decoded");
        }
    }

    #[test]
    fn deepseek_v41_fitq2_forms_use_native_fq6_vision_and_mapped_tables_without_decoded_cache() {
        let v41 = json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
        });
        assert_eq!(detect_header_family(&v41), Some(HeaderFamily::DeepseekV41));
        assert!(!eager_native_core_headers(&v41));
        assert!(!eager_expert_header(&v41, "layers.0.ffn.experts.0.w1.weight"));
        assert!(!fp8_native_tensor(&v41, "mtp.0.attn.wq_a.weight"));
        let forms = fitq2_forms(&v41);
        assert!(forms.int8row_embedding);
        assert!(forms.input_rotated_head);
        assert!(forms.mapped_tables);
        assert!(forms.native_fq6_vision);
        assert!(forms.unused.is_none());
        assert!(forms.decoded.is_empty());
    }

    #[test]
    fn ling33_and_glm54_native_non128_forms_enable_packed_kva_and_vision() {
        let ling33 = json!({
            "architectures": ["BailingMoeV3VLForConditionalGeneration"],
            "model_type": "bailing_moe_v3_vl",
            "text_config": {
                "model_type": "bailing_hybrid",
                "index_compress_ratio": 4,
                "index_topk": 2048,
                "index_n_heads": 32,
            }
        });
        let ling_native = fitq2_forms_with_native_non128(&ling33, true);
        assert!(ling_native.int8row_embedding);
        assert!(ling_native.input_rotated_head);
        assert!(ling_native.native_plain8_rot64);
        assert!(ling_native.native_fq6_vision);
        assert_eq!(ling_native.decoded, &["model.visual.pos_embed.weight"]);
        // FP8 gates in either mode, and in no other family.
        assert!(ling_native.block_float && fitq2_forms(&ling33).block_float);

        let glm54 = json!({
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
        });
        let glm_native = fitq2_forms_with_native_non128(&glm54, true);
        assert!(glm_native.int8row_embedding);
        assert!(glm_native.input_rotated_head);
        assert!(glm_native.native_plain8_rot64);
        assert!(glm_native.native_fq6_vision);
        assert!(!glm_native.block_float && !fitq2_forms(&glm54).block_float);
        assert_eq!(
            glm_native.decoded,
            &["model.language_model.layers.*.self_attn.kv_a_proj_with_mqa.weight"]
        );
    }

    #[test]
    fn nemochonk_params_and_hf_config_cross_check_and_companion_binding() {
        use cuteafd_loader_io::formats::fitq2::{
            fixture::{linear_record, signs_record, write_package},
            RAGGED_FEATURE,
        };

        let base_params = json!({
            "dim": 512,
            "n_layers": 4,
            "head_dim": 64,
            "hidden_dim": 1024,
            "n_heads": 8,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 1024,
            "tied_embeddings": false,
            "max_position_embeddings": 32768,
            "rope_theta": 10000.0,
            "nope": "nope",
            "yarn": null,
            "hybrid_layer_pattern": "M-*E",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": -20.0 },
                "num_householder": 3
            },
            "dsa": {
                "topk": 128,
                "n_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-6
            },
            "moe": {
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 512,
                "expert_latent_dim": 256
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "mtp": { "n_layers": 1 }
        });
        let base_hf_cfg = json!({
            "architectures": ["NemoChonkForCausalLM"],
            "model_type": "nemochonk",
            "num_hidden_layers": 4,
            "sublayer_types": ["linear_attention", "feed_forward", "indexed_attention", "merged_experts"],
            "hidden_size": 512,
            "intermediate_size": 1024,
            "hidden_act": "clamped_relu2",
            "activation_clamp": 16.0,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false,
            "max_position_embeddings": 32768,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "index_topk": 128,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_norm_eps": 1e-6,
            "gdp_heads": 4,
            "gdp_key_dim": 128,
            "gdp_value_dim": 64,
            "gdp_rank": 3,
            "linear_conv_kernel_dim": 4,
            "gdp_decay_lower_bound": -20.0,
            "num_residual_streams": 3,
            "residual_max_forget": 0.1,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 512,
            "expert_hidden_size": 256,
            "routed_scaling_factor": 3.16,
            "num_nextn_predict_layers": 1,
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }
        });

        // 1. Exact matching pair passes cross-check & merges quantization_config cleanly.
        cross_check_nemochonk_config_and_params(&base_hf_cfg, &base_params).unwrap();
        let merged = merge_nemochonk_config_with_params(&base_hf_cfg, &base_params).unwrap();
        assert_eq!(detect_header_family(&merged), Some(HeaderFamily::NemoChonk));
        assert_eq!(merged["quantization_config"]["quant_method"], "fitq");
        assert_eq!(merged["dim"], 512);

        // 2. Every shared geometry contradiction fails closed naming the exact key,
        //    including keys outside the HF-alias table (e.g. `rope_theta`, `nope`, `yarn`).
        let mut ok_with_rope_int = base_hf_cfg.clone();
        ok_with_rope_int["rope_theta"] = json!(10000);
        cross_check_nemochonk_config_and_params(&ok_with_rope_int, &base_params).unwrap();
        for (key, bad_val) in [
            ("hidden_size", json!(4096)),
            ("num_hidden_layers", json!(92)),
            ("intermediate_size", json!(2048)),
            ("moe_intermediate_size", json!(7168)),
            ("expert_hidden_size", json!(1536)),
            ("vocab_size", json!(262144)),
            ("activation_clamp", json!(8.0)),
            ("num_nextn_predict_layers", json!(2)),
            ("num_attention_heads", json!(16)),
            ("num_key_value_heads", json!(2)),
            ("head_dim", json!(128)),
            ("gdp_heads", json!(40)),
            ("gdp_rank", json!(2)),
            ("num_residual_streams", json!(2)),
            ("num_experts", json!(512)),
            ("num_experts_per_tok", json!(10)),
            ("rope_theta", json!(123)),
            ("nope", json!("rope")),
            ("yarn", json!({"factor": 4})),
            ("sublayer_types", json!(["linear_attention", "feed_forward", "linear_attention", "merged_experts"])),
        ] {
            let mut bad = base_hf_cfg.clone();
            bad[key] = bad_val;
            let err = format!("{:#}", cross_check_nemochonk_config_and_params(&bad, &base_params).unwrap_err());
            assert!(err.contains(key), "contradiction on {key} must name key in error: {err}");
        }

        // 3. Companion params.json is bound into CheckpointView metadata_files & fingerprint,
        //    and HF config.json without companion params.json fails closed.
        let dir = tempfile::tempdir().unwrap();
        write_package(
            dir.path(),
            base_hf_cfg.clone(),
            vec![
                ("L2.in.gu", 2, signs_record(256, 128, 1)),
                ("L2.in.e0.d", 2, signs_record(384, 128, 2)),
                ("L2.in.e1.d", 2, signs_record(512, 128, 3)),
                ("layers.2.experts.0.gate_up", 2, linear_record("fq2p5", [384, 256], [128, 128], "L2.in.gu", 4)),
                ("layers.2.experts.0.down", 2, linear_record("fq2p5", [256, 384], [128, 128], "L2.in.e0.d", 5)),
                ("layers.2.experts.1.gate_up", 2, linear_record("fq3p5", [512, 256], [128, 128], "L2.in.gu", 6)),
                ("layers.2.experts.1.down", 2, linear_record("fq3p5", [256, 512], [128, 128], "L2.in.e1.d", 7)),
            ],
            |root| {
                root["meta"]["names"] = json!({
                    "embedding": "tok_embeddings.weight",
                    "head": "output.weight",
                    "layers": "layers.",
                    "experts": "experts",
                });
                root["meta"]["required_features"] = json!([RAGGED_FEATURE]);
                root["meta"][RAGGED_FEATURE] = json!({
                    "block": 128,
                    "align_blocks": 1,
                    "layers": { "2": { "full_blocks": 4, "blocks": [3, 4] } }
                });
            },
        );
        // Without params.json: fails closed naming params.json.
        let missing_err = format!("{:#}", CheckpointView::select(dir.path(), CoreView::Original).unwrap_err());
        assert!(missing_err.contains("params.json"), "{missing_err}");

        // With matching params.json: opens ragged FITQ 2.0 package and binds params.json.
        std::fs::write(dir.path().join("params.json"), serde_json::to_vec(&base_params).unwrap()).unwrap();
        let view1 = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        assert!(view1.metadata_files().iter().any(|f| f == "params.json"));
        assert!(view1.metadata_files().iter().any(|f| f == "config.json"));
        assert!(view1.fitq2().unwrap().ragged.is_some());

        // Changing a non-contradicting field in params.json changes fingerprint.
        let mut params2 = base_params.clone();
        params2["rope_theta"] = json!(50000.0);
        std::fs::write(dir.path().join("params.json"), serde_json::to_vec(&params2).unwrap()).unwrap();
        let view2 = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        assert_ne!(view1.fingerprint(), view2.fingerprint());

        // Non-NemoChonk family (e.g. qwen4_moe) refuses ragged_expert_intermediate fail-closed.
        let non_nemo = tempfile::tempdir().unwrap();
        write_package(
            non_nemo.path(),
            json!({
                "model_type": "qwen4_moe",
                "num_hidden_layers": 4,
                "quantization_config": {
                    "quant_method": "fitq",
                    "version": "2.0",
                    "tile_order": "input_major",
                    "manifest": "fitq_manifest.json"
                }
            }),
            vec![
                ("L2.in.gu", 2, signs_record(256, 128, 1)),
                ("L2.in.e0.d", 2, signs_record(384, 128, 2)),
                ("L2.in.e1.d", 2, signs_record(512, 128, 3)),
                ("layers.2.experts.0.gate_up", 2, linear_record("fq2p5", [384, 256], [128, 128], "L2.in.gu", 4)),
                ("layers.2.experts.0.down", 2, linear_record("fq2p5", [256, 384], [128, 128], "L2.in.e0.d", 5)),
                ("layers.2.experts.1.gate_up", 2, linear_record("fq3p5", [512, 256], [128, 128], "L2.in.gu", 6)),
                ("layers.2.experts.1.down", 2, linear_record("fq3p5", [256, 512], [128, 128], "L2.in.e1.d", 7)),
            ],
            |root| {
                root["meta"]["names"] = json!({
                    "embedding": "embed_tokens.weight",
                    "head": "lm_head.weight",
                    "layers": "layers.",
                    "experts": "experts",
                });
                root["meta"]["required_features"] = json!([RAGGED_FEATURE]);
                root["meta"][RAGGED_FEATURE] = json!({
                    "block": 128,
                    "align_blocks": 1,
                    "layers": { "2": { "full_blocks": 4, "blocks": [3, 4] } }
                });
            },
        );
        let non_nemo_err = format!("{:#}", CheckpointView::select(non_nemo.path(), CoreView::Original).unwrap_err());
        assert!(non_nemo_err.contains("unsupported required_features"), "{non_nemo_err}");

        // Legacy params.json-only NemoChonk checkpoint still works cleanly.
        let legacy_dir = tempfile::tempdir().unwrap();
        std::fs::write(legacy_dir.path().join("params.json"), serde_json::to_vec(&base_params).unwrap()).unwrap();
        let legacy_cfg = crate::plan::checkpoint::read_plain_config(legacy_dir.path()).unwrap();
        assert_eq!(detect_header_family(&legacy_cfg), Some(HeaderFamily::NemoChonk));
    }
}
