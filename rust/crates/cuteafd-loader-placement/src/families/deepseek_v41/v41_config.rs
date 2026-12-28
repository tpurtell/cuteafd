//! Strict contract for the official checkpoint layout; no legacy defaults.
//!
//! The family and its validity come from the snapshot's own `config.json`
//! (and, in the catalog, its tensor headers), never from the repository id:
//! every official V4.1 release that ships this exact architecture loads.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::{fs::File, io::Read, path::Path};

const OFFICIAL_CONFIG: &str = include_str!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json");
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Constructed only after every official architecture and quantization field agrees.
#[derive(Debug, Clone)]
pub struct OfficialV41Config(V41CheckpointConfig, Option<EngramStorage>);

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngramPart {
    pub tensor: String,
    pub rows: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngramStorage {
    layout: String,
    weight_bytes: usize,
    scale_bytes: usize,
    tensor_suffix: String,
    pub parts: std::collections::BTreeMap<String, Vec<EngramPart>>,
}

impl EngramStorage {
    pub fn parse(value: &Value) -> Result<Self> {
        let storage: Self = serde_json::from_value(value.clone())?;
        ensure!(storage.layout == "fp8_row_interleaved_v1" && storage.weight_bytes == 256
            && storage.scale_bytes == 8 && storage.tensor_suffix == "strided",
            "unsupported config.engram_storage");
        ensure!(storage.parts.keys().map(String::as_str).collect::<Vec<_>>() == ["1", "14"],
            "strided engram requires parts for layers 1 and 14");
        for (layer, parts) in &storage.parts {
            ensure!(!parts.is_empty() && parts.len() <= 1024, "invalid engram part count");
            let mut total = 0usize;
            for (index, part) in parts.iter().enumerate() {
                ensure!(part.tensor == format!("layers.{layer}.engram.embed.strided_{index:05}")
                    && part.rows > 0 && part.rows as u64 <= 45_000_000_000 / 264,
                    "invalid ordered engram part {}", part.tensor);
                total = total.checked_add(part.rows).context("engram row count overflow")?;
            }
        }
        Ok(storage)
    }
}


impl OfficialV41Config {
    /// The planner's canonical family for this validated configuration.
    pub fn family_id(&self) -> &'static str {
        "deepseek_v41"
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() as u64 <= MAX_CONFIG_BYTES,
            "V4.1 config exceeds one MiB"
        );
        let mut actual: Value =
            serde_json::from_slice(bytes).context("parsing official V4.1 config")?;
        let strided = actual.as_object_mut().and_then(|v| v.remove("engram_storage"))
            .map(|storage| EngramStorage::parse(&storage)).transpose()?;
        if let Some(storage) = &strided {
            for (layer, rows) in [("1", 384_006_168usize), ("14", 384_016_682)] {
                ensure!(storage.parts[layer].iter().map(|part| part.rows).sum::<usize>() == rows,
                    "strided engram total rows differ at layer {layer}");
            }
        }
        let expected: Value =
            serde_json::from_str(OFFICIAL_CONFIG).expect("embedded official config");
        validate_fields("config", &expected, &actual)?;
        Ok(Self(
            serde_json::from_value(actual).context("decoding official V4.1 config")?, strided,
        ))
    }

    /// Strict contract for a standalone FITQ 2.0 V4.1 checkpoint: every architecture, text, and
    /// vision field must agree with the embedded official V4.1 config, while `quantization_config`
    /// must satisfy `fitq2::check_config`. Rejects `engram_storage` (FITQ 2.0 Engram tables are
    /// declared in `fitq_manifest.json`, not `config.engram_storage`).
    pub fn from_fitq2_json(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() as u64 <= MAX_CONFIG_BYTES,
            "V4.1 config exceeds one MiB"
        );
        let mut actual: Value =
            serde_json::from_slice(bytes).context("parsing FITQ 2.0 V4.1 config")?;
        cuteafd_loader_io::formats::fitq2::check_config(&actual)?;
        ensure!(
            actual.get("engram_storage").is_none(),
            "FITQ 2.0 V4.1 checkpoint must not declare config.engram_storage"
        );
        let expected: Value =
            serde_json::from_str(OFFICIAL_CONFIG).expect("embedded official config");
        actual["quantization_config"] = expected["quantization_config"].clone();
        validate_fields("config", &expected, &actual)?;
        Ok(Self(
            serde_json::from_value(actual).context("decoding FITQ 2.0 V4.1 config")?,
            None,
        ))
    }

    pub fn strided_engram(&self) -> bool { self.1.is_some() }

    /// This configuration with the Engram table storage of `source`.
    pub fn with_engram_of(mut self, source: &Self) -> Self {
        self.1 = source.1.clone();
        self
    }

    pub fn engram_parts(&self, layer: usize) -> &[EngramPart] {
        self.1.as_ref().and_then(|storage| storage.parts.get(&layer.to_string()))
            .map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn architectures(&self) -> &[String] {
        &self.0.architectures
    }
    pub fn model_type(&self) -> &str {
        &self.0.model_type
    }
    pub fn dtype(&self) -> &str {
        &self.0.dtype
    }
    pub fn transformers_version(&self) -> &str {
        &self.0.transformers_version
    }
    pub fn target_compress_ratios(&self) -> &[usize] {
        &self.0.text_config.compress_ratios[..self.0.text_config.num_hidden_layers]
    }
    pub fn dspark_compress_ratios(&self) -> &[usize] {
        &self.0.text_config.compress_ratios[self.0.text_config.num_hidden_layers..]
    }
    pub fn text(&self) -> &V41TextConfig {
        &self.0.text_config
    }
    pub fn vision(&self) -> &V41VisionConfig {
        &self.0.vision_config
    }
    pub fn quantization(&self) -> &V41QuantizationConfig {
        &self.0.quantization_config
    }
    pub fn image_token_id(&self) -> usize {
        self.0.image_token_id
    }
    pub fn bos_token_id(&self) -> usize {
        self.0.bos_token_id
    }
    pub fn eos_token_id(&self) -> usize {
        self.0.eos_token_id
    }
    pub fn pad_token_id(&self) -> usize {
        self.0.pad_token_id
    }
}

pub fn read_official_v41_config(snapshot: &Path) -> Result<OfficialV41Config> {
    let path = snapshot.join("config.json");
    let mut bytes = Vec::new();
    File::open(&path)
        .with_context(|| format!("opening {}", path.display()))?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)?;
    OfficialV41Config::from_json(&bytes)
}

fn validate_fields(path: &str, expected: &Value, actual: &Value) -> Result<()> {
    if let Some(fields) = expected.as_object() {
        let supplied = actual
            .as_object()
            .with_context(|| format!("{path} must be an object"))?;
        for (key, wanted) in fields {
            let name = format!("{path}.{key}");
            let found = supplied
                .get(key)
                .with_context(|| format!("missing {name}"))?;
            // Library version is provenance metadata, not model execution geometry.
            if name == "config.transformers_version" {
                ensure!(found.is_string(), "{name} must be a string");
            } else {
                validate_fields(&name, wanted, found)?;
            }
        }
        for key in supplied.keys() {
            ensure!(fields.contains_key(key), "unsupported {path}.{key}");
        }
    } else {
        ensure!(
            expected == actual,
            "unsupported {path}: expected {expected}, got {actual}"
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41QuantizationConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: Vec<usize>,
    pub scale_fmt: String,
    pub expert_dtype: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41RopeScaling {
    pub rope_type: String,
    pub factor: usize,
    pub beta_fast: usize,
    pub beta_slow: usize,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41TextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub hidden_act: String,
    pub swiglu_limit: f64,
    pub rms_norm_eps: f64,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub use_cache: bool,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub rope_theta: usize,
    pub rope_scaling: V41RopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: usize,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: usize,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41VisionConfig {
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: usize,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct V41CheckpointConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub dtype: String,
    pub transformers_version: String,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
    pub image_token_id: usize,
    pub quantization_config: V41QuantizationConfig,
    pub text_config: V41TextConfig,
    pub vision_config: V41VisionConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_engram_requires_exact_declared_storage_without_changing_quantization() {
        let mut config: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
        assert!(!OfficialV41Config::from_json(&serde_json::to_vec(&config).unwrap()).unwrap().strided_engram());
        config["engram_storage"] = serde_json::json!({"layout": "fp8_row_interleaved_v1",
            "weight_bytes": 256, "scale_bytes": 8, "tensor_suffix": "strided", "parts": {
                "1": [{"tensor": "layers.1.engram.embed.strided_00000", "rows": 128002056},
                      {"tensor": "layers.1.engram.embed.strided_00001", "rows": 128002056},
                      {"tensor": "layers.1.engram.embed.strided_00002", "rows": 128002056}],
                "14": [{"tensor": "layers.14.engram.embed.strided_00000", "rows": 128005561},
                       {"tensor": "layers.14.engram.embed.strided_00001", "rows": 128005561},
                       {"tensor": "layers.14.engram.embed.strided_00002", "rows": 128005560}]}});
        assert!(OfficialV41Config::from_json(&serde_json::to_vec(&config).unwrap()).unwrap().strided_engram());
        let good = config["engram_storage"].clone();
        for mutation in ["rows", "order", "empty", "missing"] {
            config["engram_storage"] = good.clone();
            match mutation {
                "rows" => config["engram_storage"]["parts"]["1"][0]["rows"] = 1.into(),
                "order" => config["engram_storage"]["parts"]["1"].as_array_mut().unwrap().swap(0, 1),
                "empty" => config["engram_storage"]["parts"]["1"] = serde_json::json!([]),
                "missing" => { config["engram_storage"]["parts"].as_object_mut().unwrap().remove("14"); },
                _ => unreachable!(),
            }
            assert!(OfficialV41Config::from_json(&serde_json::to_vec(&config).unwrap()).is_err(), "{mutation}");
        }
        for bad in [Value::Null, serde_json::json!({"layout": "fp8_row_interleaved_v2"}),
            serde_json::json!({"layout": "fp8_row_interleaved_v1", "weight_bytes": 256,
                "scale_bytes": 9, "tensor_suffix": "strided"})] {
            config["engram_storage"] = bad;
            assert!(OfficialV41Config::from_json(&serde_json::to_vec(&config).unwrap()).is_err());
        }
    }

    #[test]
    fn official_nested_architecture_has_distinct_dspark_and_ced_geometry() {
        let config =
            OfficialV41Config::from_json(OFFICIAL_CONFIG.as_bytes())
                .unwrap();
        let text = config.text();
        assert_eq!((text.n_routed_experts, text.num_experts_per_tok), (384, 6));
        assert_eq!(
            (
                text.dspark_n_routed_experts,
                text.dspark_num_experts_per_tok
            ),
            (128, 3)
        );
        assert_eq!(text.dspark_target_layer_ids, [37, 38, 39]);
        assert_eq!(text.kv_source_layer_ids, [2, 8, 14, 20]);
        assert_eq!(&text.compress_ratios[..2], [0, 0]);
        assert!(text.compress_ratios[2..20].iter().all(|v| *v == 2));
        assert!(config.target_compress_ratios()[20..]
            .iter()
            .all(|v| *v == 1));
        assert_eq!(config.dspark_compress_ratios(), [0, 0, 0]);
        assert_eq!(config.quantization().weight_block_size, [32, 32]);
        assert_eq!(config.vision().patch_size, 14);
    }

    #[test]
    fn rejects_legacy_or_incomplete_architecture_instead_of_defaulting() {
        for (pointer, replacement) in [
            ("/model_type", serde_json::json!("deepseek_v4")),
            (
                "/quantization_config/weight_block_size",
                serde_json::json!([128, 128]),
            ),
            (
                "/text_config/dspark_n_routed_experts",
                serde_json::json!(384),
            ),
            (
                "/text_config/engram_num_embeddings",
                serde_json::json!([384006168]),
            ),
            ("/vision_config/num_hidden_layers", serde_json::json!(24)),
        ] {
            let mut value: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
            *value.pointer_mut(pointer).unwrap() = replacement;
            assert!(
                OfficialV41Config::from_json(&serde_json::to_vec(&value).unwrap()
                )
                .is_err(),
                "{pointer}"
            );
        }
        let mut value: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
        value["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("candidate_source_layer_id");
        let error = OfficialV41Config::from_json(&serde_json::to_vec(&value).unwrap(),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("config.text_config.candidate_source_layer_id"));
    }

    #[test]
    fn fitq2_config_accepts_2_0_and_2_0_dev_and_rejects_geometry_or_tile_order_drift() {
        for version in ["2.0", "2.0-dev"] {
            let mut value: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
            value["quantization_config"] = serde_json::json!({
                "quant_method": "fitq",
                "version": version,
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            });
            let cfg = OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&value).unwrap()).unwrap();
            assert!(!cfg.strided_engram());
            assert_eq!(cfg.text().hidden_size, 5120);
            assert_eq!(cfg.vision().num_hidden_layers, 32);
        }
        let mut bad_tile: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
        bad_tile["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "output_major",
            "manifest": "fitq_manifest.json",
        });
        assert!(OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&bad_tile).unwrap()).is_err());

        let mut bad_geom: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
        bad_geom["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        bad_geom["text_config"]["hidden_size"] = serde_json::json!(4096);
        assert!(OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&bad_geom).unwrap()).is_err());

        let mut bad_engram: Value = serde_json::from_str(OFFICIAL_CONFIG).unwrap();
        bad_engram["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        bad_engram["engram_storage"] = serde_json::json!({});
        assert!(OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&bad_engram).unwrap()).is_err());
    }
}
