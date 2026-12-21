use anyhow::{ensure, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub video_compression_ratio: usize,
    pub layer_types: Vec<String>,
    pub layer_norm_eps: f64,
    pub use_ij_pos_encoding: bool,
    pub hidden_act: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(skip)]
    pub(crate) vision_shapes: Vec<(String, Vec<usize>)>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub final_logit_softcapping: f64,
    pub output_multiplier: f64,
    pub qk_scale_factor: f64,
    pub layer_types: Vec<Layer>,
    pub layer_rope_theta: Vec<f64>,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
    pub image_token_id: usize,
    pub video_token_id: usize,
    pub vision_config: VisionConfig,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
}

impl Config {
    pub const ROPE_THETA: f32 = 500_000.;
    pub fn load(snapshot: &Path) -> Result<Self> {
        Self::parse(&cuteafd_loader_placement::plan::checkpoint::read_json(
            &snapshot.join("config.json"),
        )?)
    }
    pub fn parse(root: &serde_json::Value) -> Result<Self> {
        let text = &root["text_config"];
        ensure!(
            root["model_type"] == "muse_glimmer" && text["model_type"] == "muse_glimmer_text",
            "expected Muse-Glimmer conditional generation checkpoint"
        );
        ensure!(
            text["attention_bias"] == false
                && text["tie_word_embeddings"] == false
                && text["hidden_activation"] == "silu"
                && text["rope_parameters"]["rope_type"] == "default"
                && text["rope_parameters"]["rope_theta"].as_f64() == Some(Self::ROPE_THETA as f64)
                && root["projector_hidden_act"] == "gelu",
            "unsupported Muse-Glimmer projection or rotary configuration"
        );
        let mut flat = text.clone();
        for field in [
            "vision_config",
            "video_token_id",
            "image_token_id",
            "out_hidden_size",
            "projector_hidden_size",
        ] {
            flat[field] = root[field].clone();
        }
        let mut cfg: Self = serde_json::from_value(flat)?;
        use cuteafd_loader_io::media::muse_vision;
        muse_vision::validate_config(root).map_err(anyhow::Error::msg)?;
        cfg.vision_shapes = muse_vision::tensor_shapes_for(root).map_err(anyhow::Error::msg)?;
        ensure!(
            (
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_hidden_layers,
                cfg.vocab_size
            ) == (6656, 19968, 52, 202048)
                && (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.sliding_window
                ) == (32, 2, 128, 2048)
                && cfg.max_position_embeddings > 0,
            "unsupported Muse-Glimmer text geometry"
        );
        ensure!(
            cfg.layer_types.len() == cfg.num_hidden_layers
                && cfg.layer_rope_theta.len() == cfg.num_hidden_layers,
            "incomplete Glimmer layer schedule"
        );
        for (i, (&layer, &theta)) in cfg
            .layer_types
            .iter()
            .zip(&cfg.layer_rope_theta)
            .enumerate()
        {
            let wanted = if i % 4 == 3 {
                (Layer::FullAttention, 0.)
            } else {
                (Layer::SlidingAttention, Self::ROPE_THETA as f64)
            };
            ensure!(
                (layer, theta) == wanted,
                "layer {i}: expected {wanted:?}, found {layer:?} theta {theta}"
            );
        }
        ensure!(
            [
                cfg.rms_norm_eps,
                cfg.post_norm_eps,
                cfg.final_logit_softcapping,
                cfg.output_multiplier,
                cfg.qk_scale_factor
            ]
            .iter()
            .all(|v| *v > 0.),
            "invalid Glimmer normalization or output scales"
        );
        let v = &cfg.vision_config;
        ensure!(
            v.model_type == "muse_glimmer_vision"
                && v.hidden_act == "gelu"
                && v.use_ij_pos_encoding
                && (
                    v.hidden_size,
                    v.intermediate_size,
                    v.num_attention_heads,
                    v.num_hidden_layers
                ) == (1536, 8960, 16, 50)
                && (
                    v.patch_size,
                    v.patch_temporal,
                    v.merge_size,
                    v.video_compression_ratio
                ) == (14, 2, 2, 4)
                && (
                    v.pos_emb_height,
                    v.pos_emb_width,
                    cfg.out_hidden_size,
                    cfg.projector_hidden_size
                ) == (32, 32, 6144, 4096)
                && v.layer_types.len() == v.num_hidden_layers
                && v.layer_types.iter().enumerate().all(|(i, mode)| mode
                    == if i % 4 == 3 || i + 1 == v.num_hidden_layers {
                        "full_attention"
                    } else {
                        "window_attention"
                    }),
            "unsupported Glimmer vision tower"
        );
        Ok(cfg)
    }
}
