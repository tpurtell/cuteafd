//! The launch description of a checkpoint: its family and the decoder layers
//! whose routed experts the Spark ranks serve, derived from the same
//! canonical configuration readers the runtimes use.
//! `scripts/lib/checkpoint-family.py` prints the same line for the launch
//! scripts (which run without a cuteafd binary); both are checked against
//! `tests/fixtures/launch-families.json`.
use anyhow::{bail, Result};
use serde_json::Value;

use cuteafd_loader_glm5::families::glm5::GlmDsaConfig;
use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
use cuteafd_loader_mimo_v2::families::mimo_v2::MimoV2Config;
use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel, LING33_DRAFTER};
use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;

pub use cuteafd_loader_plan::plan::spec::LaunchDescription;

/// The launch description of `config.json` (or consolidated `params.json` for NemoChonk).
pub fn describe(config: &Value) -> Result<LaunchDescription> {
    if cuteafd_loader_nemochonk::families::nemochonk::is_nemochonk_config(config) {
        let cfg = cuteafd_loader_nemochonk::families::nemochonk::NemoChonkConfig::from_params(config)?;
        let moe = cfg.moe_blocks();
        let first = moe.first().copied().unwrap_or(cfg.blocks.len());
        let last = moe.last().copied();
        let model_type = config.get("model_type").and_then(Value::as_str).unwrap_or("nemochonk").to_owned();
        return Ok(LaunchDescription { family: "nemochonk", model_type, first_expert_layer: first, last_expert_layer: last });
    }
    let model_type = config.get("model_type").and_then(Value::as_str).unwrap_or("?").to_owned();
    let (family, first, last) = match model_type.as_str() {
        "deepseek_v41" => ("deepseek_v41", 0, None),
        "deepseek_v4" => ("deepseek_v4", 0, None),
        "glm_moe_dsa" => ("glm5", GlmDsaConfig::from_hf(config)?.first_moe_layer, None),
        "glm5_next" => {
            let cfg = GlmNextConfig::from_hf(config)?;
            let first = cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers);
            // serve-glmf does not run the MTP layer: its experts stay off the Sparks.
            ("glm5_flash", first, Some(cfg.layers - 1))
        }
        "mimo_v2_flash" | "mimo_v2" => {
            let cfg = MimoV2Config::from_hf(config)?;
            ("mimo_v2", cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers), None)
        }
        "qwen4_exp" => {
            let cfg = Qwen4Config::from_hf(config)?;
            ("qwen4", 0, Some(cfg.layers - 1))
        }
        "qwen4_moe" => {
            let cfg = Qwen4Config::from_moe_hf(config)?;
            ("qwen4_moe", 0, Some(cfg.layers - 1))
        }
        "qwen3_5" => {
            let cfg = cuteafd_loader_qwen3_5::families::qwen3_5::Qwen35Config::from_hf(config)?;
            ("qwen3_5", cfg.attention.len(), Some(cfg.attention.len() - 1))
        }
        "step5_vl" | "step5" => {
            let (first, last) = step5_routed(text_config(config))?;
            ("step5", first, Some(last))
        }
        "mistral_large4" => {
            let cfg = cuteafd_loader_glm5::families::mistral_large4::Ml4Config::from_hf(config)?;
            // The bundled mtp_dspark drafter is dense: Sparks serve backbone layers only.
            ("mistral_large4", cfg.first_moe_layer, Some(cfg.layers - 1))
        }
        "kimi_k3" | "kimi_k31" => {
            let (first, last) = kimi_routed(text_config(config))?;
            ("kimi_k3", first, Some(last))
        }
        // `text_config.moe_layer_freq` marks routed layers; the bundled DSpark
        // drafter is dense, so the Sparks serve backbone layers only.
        "inkling2" => {
            let cfg = cuteafd_loader_inkling2::families::inkling2::Inkling2Config::from_hf(config)?;
            // Every Inkling 2 layer is routed; the bundled dSpark drafter is dense.
            ("inkling2", 0, Some(cfg.layers - 1))
        }
        "inkling2_loop" => {
            let cfg = cuteafd_loader_inkling2::families::inkling2_mini::Inkling2MiniConfig::from_hf(config)?;
            // Every physical layer is routed (TP1 local); the bundled dSpark drafter is dense.
            ("inkling2_mini", 0, Some(cfg.text.layers - 1))
        }
        "minimax_m3_vl" => {
            let cfg = cuteafd_loader_minimax_m3::families::minimax_m3::MiniMaxM3Config::from_hf(config)?;
            let first = cfg.moe.iter().position(|&moe| moe).unwrap_or(cfg.layers);
            if cfg.moe[first..].iter().any(|&moe| !moe) {
                bail!("unsupported minimax_m3 MoE layer pattern: dense layer after a routed one");
            }
            ("minimax_m3", first, Some(cfg.layers - 1))
        }
        // Every Muse decoder layer is a MoE (`mlp_layer_types` all sparse).
        "glm_loop" => return cuteafd_loader_plan::plan::Family::launch_description(&cuteafd_loader_glm54::plan::GLM54, config),
        "muse_glimmer" => return cuteafd_loader_plan::plan::Family::launch_description(&cuteafd_loader_muse_glimmer::plan::MUSE_GLIMMER, config),
        "muse_spark" => {
            let cfg = cuteafd_loader_muse_spark::families::muse_spark::MuseSparkConfig::from_hf(config)?;
            ("muse_spark", 0, Some(cfg.layers - 1))
        }
        // Ergo: dense prefix (layer 0), then ungated MoE layers 1..=63.
        "ergo" => {
            let cfg = cuteafd_loader_ergo::families::ergo::ErgoConfig::from_hf(config)?;
            let first = cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers);
            ("ergo", first, Some(cfg.layers - 1))
        }
        // Hy4: dense prefix (layer 0), then direct MoE layers 1..=77; DFly2 drafter is dense.
        "hy_v4_vl" => {
            let cfg = cuteafd_loader_hy4::families::hy4::Hy4Config::from_hf(config)?;
            let first = cfg.dense_layer.iter().position(|dense| !dense).unwrap_or(cfg.layers);
            if cfg.dense_layer[first..].iter().any(|dense| *dense) {
                bail!("unsupported hy4 MoE layer pattern: dense layer after a routed one");
            }
            ("hy4", first, Some(cfg.layers - 1))
        }
        // Hy4-flash: dense prefix (layer 0), then LatentMoE layers 1..=41; DFly2 drafter is dense.
        "hy_v4_flash" => {
            let cfg = cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig::from_hf(config)?;
            let first = cfg.dense_layer.iter().position(|dense| !dense).unwrap_or(cfg.layers);
            if cfg.dense_layer[first..].iter().any(|dense| *dense) {
                bail!("unsupported hy4_flash MoE layer pattern: dense layer after a routed one");
            }
            ("hy4_flash", first, Some(cfg.layers - 1))
        }
        "ernie5_5_moe" => {
            let cfg = cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig::from_hf(config)?;
            ("ernie55_flash", cfg.first_dense, Some(cfg.layers - 1))
        }
        "bailing_moe_v3_vl" if ling_model(config) == Some(LingModel::Drafter33) => bail!(LING33_DRAFTER),
        "bailing_moe_v3_vl" if ling_model(config) == Some(LingModel::Flash33) =>
            return cuteafd_loader_plan::plan::Family::launch_description(&cuteafd_loader_ling33::plan::LING33, config),
        // Ling-3.2-flash: dense prefix (layers 0-3), then routed layers 4..=71; the NextN layer stays off the Sparks.
        "bailing_moe_v3_vl" => {
            let cfg = cuteafd_loader_ling3::families::ling3::Ling3Config::from_hf(config)?;
            ("ling3", cfg.first_dense, Some(cfg.layers - 1))
        }
        // LFM3: dense RTX-only hybrid (short conv + full/sliding GQA); no routed Spark layers.
        "lfm3" => {
            let layers = lfm3_layers(text_config(config))?;
            ("lfm3", layers, Some(layers - 1))
        }
        other => bail!("unsupported model_type {other:?}"),
    };
    Ok(LaunchDescription { family, model_type, first_expert_layer: first, last_expert_layer: last })
}

fn text_config(config: &Value) -> &Value {
    config.get("text_config").unwrap_or(config)
}

/// Step-5's routed layers: exactly 3..=90 of its 92 decoder layers, from
/// `moe_layer_list` (the full reader is `plan::families::step5::Config`).
fn step5_routed(text: &Value) -> Result<(usize, usize)> {
    let routed = text.get("moe_layer_list").and_then(Value::as_array)
        .map(|layers| layers.iter().map(Value::as_u64).collect::<Option<Vec<_>>>());
    let mut routed = match (text.get("model_type").and_then(Value::as_str), text.get("num_hidden_layers").and_then(Value::as_u64), routed) {
        (Some("step5"), Some(92), Some(Some(routed))) => routed,
        _ => bail!("unsupported Step-5 routed layer map"),
    };
    routed.sort_unstable();
    if routed != (3..91).collect::<Vec<u64>>() {
        bail!("unsupported Step-5 routed layer map");
    }
    Ok((3, 90))
}

/// Kimi K3's routed layers: a dense prefix (`first_k_dense_replace`), then every
/// layer routed (`moe_layer_freq` 1), through the last decoder layer.
fn kimi_routed(text: &Value) -> Result<(usize, usize)> {
    let layers = match text.get("num_hidden_layers").and_then(Value::as_u64) {
        Some(layers) if layers > 0 => layers as usize,
        _ => bail!("config lacks num_hidden_layers"),
    };
    let first = match text.get("first_k_dense_replace") {
        None => 0,
        Some(value) => match value.as_u64() {
            Some(first) if value.is_u64() && (first as usize) < layers => first as usize,
            _ => bail!("unsupported kimi_k3 MoE layer pattern"),
        },
    };
    if text.get("moe_layer_freq").is_some_and(|freq| freq.as_u64() != Some(1) || !freq.is_u64()) {
        bail!("unsupported kimi_k3 MoE layer pattern");
    }
    Ok((first, layers - 1))
}

/// LFM3: dense RTX-only hybrid with `layer_types` entries in `conv`, `full_attention`, or `sliding_attention`.
fn lfm3_layers(text: &Value) -> Result<usize> {
    let layers = match text.get("num_hidden_layers").and_then(Value::as_u64) {
        Some(layers) if layers > 0 => layers as usize,
        _ => bail!("config lacks num_hidden_layers"),
    };
    let Some(entries) = text.get("layer_types").and_then(Value::as_array) else {
        bail!("config lacks layer_types");
    };
    if entries.len() != layers {
        bail!("layer_types must be a list of {layers} entries");
    }
    if entries.iter().any(|entry| {
        !matches!(
            entry.as_str(),
            Some("conv" | "full_attention" | "sliding_attention")
        )
    }) {
        bail!("layer_types has an unknown entry");
    }
    Ok(layers)
}
