//! Native LiquidAI LFM3 checkpoint geometry and ModelOpt tensor contract.
pub mod cache;
pub use cache::validate_bms_decode_rows;
pub mod draft;
pub mod bms_admission;
pub mod programs;
pub mod workspace;
pub mod weights;

/// TP2 partial-sum receive slots per rank. Reductions alternate between them,
/// so a rank never needs a reverse barrier before refilling a slot its peer
/// may still read. The engine's exchange and its admission both use this count.
pub const REDUCE_SLOTS: usize = 2;

/// TP2 lead gathered-logit planes. A full decode step publishes its head into
/// the plane of its starting reduce parity, so consecutive steps alternate and
/// need no per-step reverse acknowledgement. Standalone heads keep their own.
pub const GATHER_PLANES: usize = 2;

/// The lead's gathered BF16 logit arena: `GATHER_PLANES` equal planes of
/// `head_rows` vocabulary rows each.
pub fn gathered_logit_bytes(head_rows: usize, vocab: usize) -> Option<usize> {
    head_rows.checked_mul(vocab)?.checked_mul(2)?.checked_mul(GATHER_PLANES)
}

/// The engine's TP2 receive extents: one BF16 hidden row (2048 x 2 B) per unit row in each slot.
pub fn reduce_receive_sizes(rows: usize) -> [usize; REDUCE_SLOTS] {
    [rows * 4096; REDUCE_SLOTS]
}

use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde::Deserialize;
use std::collections::BTreeMap;

use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::ModuleNumerics};
use cuteafd_loader_plan::{plan::Component, plan::TensorRole};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Conv,
    FullAttention,
    SlidingAttention,
}

#[derive(Debug, Deserialize)]
pub struct Rotary {
    pub rope_theta: f64,
    rope_type: String,
    #[serde(default = "one")]
    partial_rotary_factor: f64,
}
fn one() -> f64 {
    1.0
}

impl Rotary {
    /// The vendor rotates (j, j+D/2) over a full-width head, even for partial
    /// RoPE. The exponent denominator is D and inactive pairs have frequency 0.
    pub fn frequencies(&self, head_dim: usize) -> Vec<f32> {
        let pairs = (self.partial_rotary_factor * head_dim as f64) as usize / 2;
        (0..head_dim / 2)
            .map(|j| {
                if j < pairs {
                    1.0 / (self.rope_theta as f32).powf((2 * j) as f32 / head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect()
    }
}

#[derive(Debug, Deserialize)]
pub struct RotaryParameters {
    pub full_attention: Rotary,
    pub sliding_attention: Rotary,
}

#[derive(Debug, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub norm_eps: f64,
    #[serde(rename = "conv_L_cache")]
    pub conv_width: usize,
    pub layer_types: Vec<Layer>,
    pub rope_parameters: RotaryParameters,
    num_hidden_layers: usize,
    use_sandwich_norm: bool,
    conv_bias: bool,
    tie_word_embeddings: bool,
}

impl Config {
    pub fn parse(checkpoint: &Checkpoint) -> Result<Self> {
        let raw = &checkpoint.config;
        ensure!(
            raw["model_type"] == "lfm3"
                && checkpoint
                    .architectures()
                    .iter()
                    .any(|a| a == "Lfm3ForCausalLM"),
            "expected Lfm3ForCausalLM with model_type=lfm3"
        );
        ensure!(
            raw["quantization_config"]["quant_method"] == "modelopt"
                && raw["quantization_config"]["quant_algo"] == "NVFP4",
            "LFM3 requires native ModelOpt NVFP4"
        );
        let cfg: Self =
            serde_json::from_value(raw.clone()).context("invalid LFM3 checkpoint config")?;
        ensure!(
            cfg.num_hidden_layers == cfg.layer_types.len() && !cfg.layer_types.is_empty(),
            "invalid LFM3 layer schedule"
        );
        ensure!(
            cfg.use_sandwich_norm && !cfg.conv_bias && cfg.tie_word_embeddings,
            "expected sandwich norms, bias-free convolutions and tied embedding/head"
        );
        ensure!(
            cfg.head_dim == 128
                && cfg.hidden_size == 2048
                && cfg.intermediate_size == 7680
                && cfg.num_attention_heads == 16
                && cfg.num_key_value_heads == 4
                && cfg.conv_width == 7,
            "unsupported LFM3 native operator geometry"
        );
        ensure!(
            cfg.vocab_size == 128000
                && cfg.sliding_window == 256
                && cfg.max_position_embeddings >= cfg.sliding_window
                && cfg.norm_eps as f32 == 1e-5f32,
            "invalid context, vocabulary or RMS epsilon"
        );
        for entry in [
            &cfg.rope_parameters.full_attention,
            &cfg.rope_parameters.sliding_attention,
        ] {
            ensure!(
                entry.rope_type == "default"
                    && (entry.rope_theta as f32).is_finite()
                    && entry.rope_theta as f32 > 0.0
                    && entry.partial_rotary_factor <= 1.0
                    && entry.partial_rotary_factor * cfg.head_dim as f64 >= 2.0,
                "unsupported LFM3 rotary parameters"
            );
        }
        ensure!(
            cfg.rope_parameters.sliding_attention.partial_rotary_factor == 1.0
                && cfg.rope_parameters.full_attention.partial_rotary_factor == 0.5,
            "LFM3 requires full-attention half-pair and sliding all-pair RoPE"
        );
        Ok(cfg)
    }
}

pub struct Weight {
    pub role: TensorRole,
    pub shape: Vec<usize>,
}

pub struct ModelWeights {
    pub modules: BTreeMap<String, Weight>,
}

impl ModelWeights {
    pub fn open(cfg: &Config, checkpoint: &Checkpoint) -> Result<Self> {
        let mut modules = BTreeMap::new();
        let h = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let mut add = |stem: String, role, shape: &[usize]| {
            modules.insert(
                stem,
                Weight {
                    role,
                    shape: shape.to_vec(),
                },
            );
        };
        add(
            "model.embed_tokens".into(),
            TensorRole::new(Component::Embedding),
            &[cfg.vocab_size, h],
        );
        add(
            "model.embedding_norm".into(),
            TensorRole::new(Component::Norm),
            &[h],
        );
        for (layer, kind) in cfg.layer_types.iter().enumerate() {
            let mut module = |name: &str, component, shape: &[usize]| {
                add(
                    format!("model.layers.{layer}.{name}"),
                    TensorRole::layer(component, layer),
                    shape,
                );
            };
            for name in [
                "operator_norm",
                "post_operator_norm",
                "ffn_norm",
                "post_ffn_norm",
            ] {
                module(name, Component::Norm, &[h]);
            }
            for (name, shape) in [("w1", [f, h]), ("w3", [f, h]), ("w2", [h, f])] {
                module(&format!("feed_forward.{name}"), Component::DenseFfn, &shape);
            }
            if *kind == Layer::Conv {
                module("conv.in_proj", Component::Attention, &[3 * h, h]);
                module("conv.conv", Component::Attention, &[h, 1, cfg.conv_width]);
                module("conv.out_proj", Component::Attention, &[h, h]);
            } else {
                for (name, rows) in [
                    ("q_proj", h),
                    ("k_proj", kv),
                    ("v_proj", kv),
                    ("o_proj", h),
                    ("gate_proj", cfg.num_attention_heads),
                ] {
                    module(
                        &format!("self_attn.{name}"),
                        Component::Attention,
                        &[rows, h],
                    );
                }
                for name in ["self_attn.q_norm", "self_attn.k_norm"] {
                    module(name, Component::Attention, &[cfg.head_dim]);
                }
            }
        }
        let mut members = 0;
        for (stem, weight) in &modules {
            let mut check = |suffix, dtype, shape: &[usize]| -> Result<()> {
                let name = format!("{stem}.{suffix}");
                ensure!(
                    checkpoint.contains_tensor(&name),
                    "missing LFM3 tensor {name}"
                );
                if let Some(meta) = checkpoint.header(&name) {
                    ensure!(
                        meta.dtype == dtype && meta.shape == shape,
                        "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
                        meta.dtype,
                        meta.shape
                    );
                }
                members += 1;
                Ok(())
            };
            if weight.role.component == Component::DenseFfn {
                ensure!(
                    checkpoint.module_numerics(stem)? == ModuleNumerics::W4A4,
                    "{stem} must declare W4A4"
                );
                let [n, k] = weight.shape[..] else {
                    unreachable!()
                };
                check("weight", DType::U8, &[n, k / 2])?;
                check("weight_scale", DType::F8E4M3, &[n, k / 16])?;
                check("weight_scale_2", DType::F32, &[])?;
                check("input_scale", DType::F32, &[])?;
            } else {
                check("weight", DType::Bf16, &weight.shape)?;
            }
        }
        ensure!(
            checkpoint.tensor_names().count() == members,
            "LFM3 checkpoint includes unexpected tensors"
        );
        Ok(Self { modules })
    }
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod testing;
#[cfg(test)]
mod tests;
