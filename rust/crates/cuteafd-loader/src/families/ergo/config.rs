//! Ergo text configuration (`ErgoForCausalLM`, `model_type=ergo`), shared by
//! the planner, loader, and admission contract.
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

use crate::plan::checkpoint::read_json;

/// Per-layer attention pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErgoAttention {
    /// Local causal sliding window (512 tokens) with interleaved RoPE (`theta=1e6`).
    Sliding,
    /// Full causal attention without RoPE (every 4th layer: `3, 7, ..., 63`).
    Full,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ErgoConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    pub layers: usize,
    pub num_dense_blocks: usize,
    pub dense_intermediate: usize,
    pub attention: Vec<ErgoAttention>,
    pub dense: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub global_every: usize,
    pub window: usize,
    pub rope_theta: f64,
    pub experts: usize,
    pub topk: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub routed_scale: f64,
    pub rms_norm_eps: f64,
    pub max_position: usize,
    pub eos: Vec<u32>,
    pub bos: u32,
    pub pad: u32,
}

/// Exact FP32 residual mixing coefficients matching `ErgoResidualGate.forward`:
/// `b = sigmoid(w)`, `r = sqrt(1 + b) * exp(-0.5 * softplus(w))`.
/// Uses PyTorch's default `F.softplus(beta=1.0, threshold=20.0)` breakpoint so
/// large weights remain finite without exponential overflow.
pub fn residual_gate_factors(w: f32) -> (f32, f32) {
    let b = 1.0_f32 / (1.0_f32 + (-w).exp());
    let softplus = if w > 20.0_f32 { w } else { w.exp().ln_1p() };
    let r = (1.0_f32 + b).sqrt() * (-0.5_f32 * softplus).exp();
    (b, r)
}

impl ErgoConfig {
    pub fn family_id(&self) -> &'static str {
        crate::plan::Family::id(&crate::plan::families::ergo::ERGO)
    }

    pub fn read(snapshot: &Path) -> Result<Self> {
        Self::from_hf(&read_json(&snapshot.join("config.json"))?)
    }

    pub fn is_ergo(root: &Value) -> bool {
        let v = root.get("text_config").filter(|v| v.is_object()).unwrap_or(root);
        v["model_type"] == "ergo"
            || root["model_type"] == "ergo"
            || root["architectures"]
                .as_array()
                .is_some_and(|names| names.iter().any(|name| name == "ErgoForCausalLM"))
    }

    pub fn from_hf(root: &Value) -> Result<Self> {
        let v = root.get("text_config").filter(|v| v.is_object()).unwrap_or(root);
        ensure!(
            v["model_type"] == "ergo",
            "Ergo requires model_type=ergo, found {}",
            v["model_type"]
        );
        let int = |key: &str| -> Result<usize> {
            let n = v[key]
                .as_u64()
                .with_context(|| format!("Ergo config lacks {key}"))?;
            ensure!(n > 0 && n <= 1 << 24, "invalid Ergo {key}: {n}");
            Ok(n as usize)
        };
        let float = |key: &str| -> Result<f64> {
            v[key]
                .as_f64()
                .filter(|x| x.is_finite())
                .with_context(|| format!("Ergo config lacks {key}"))
        };
        let layers = int("num_hidden_layers")?;
        let num_dense_blocks = v["num_dense_blocks"]
            .as_u64()
            .with_context(|| "Ergo config lacks num_dense_blocks")? as usize;
        ensure!(
            num_dense_blocks < layers,
            "Ergo num_dense_blocks ({num_dense_blocks}) must leave at least one routed layer (layers={layers})"
        );
        let dense_intermediate = int("first_dense_intermediate_size")?;
        let moe_intermediate = v["moe_intermediate_size"]
            .as_u64()
            .or_else(|| v["intermediate_size"].as_u64())
            .with_context(|| "Ergo config lacks moe_intermediate_size/intermediate_size")?
            as usize;
        ensure!(
            v["intermediate_size"]
                .as_u64()
                .is_none_or(|n| n as usize == moe_intermediate),
            "Ergo intermediate_size and moe_intermediate_size disagree"
        );
        let shared_intermediate = int("shared_intermediate_size")?;
        let global_every = int("global_attention_every_n_layers")?;
        let window = int("local_attention_window")?;
        let rope_theta = float("rope_theta")?;
        ensure!(rope_theta > 0.0, "Ergo rope_theta must be positive");
        let attention: Vec<ErgoAttention> = (0..layers)
            .map(|layer| {
                if (layer + 1) % global_every == 0 {
                    ErgoAttention::Full
                } else {
                    ErgoAttention::Sliding
                }
            })
            .collect();
        if let Some(layer_types) = v.get("layer_types").and_then(Value::as_array) {
            ensure!(
                layer_types.len() == layers,
                "Ergo layer_types has {} entries for {layers} layers",
                layer_types.len()
            );
            for (layer, kind) in layer_types.iter().enumerate() {
                let expected = match attention[layer] {
                    ErgoAttention::Full => "full_attention",
                    ErgoAttention::Sliding => "sliding_attention",
                };
                ensure!(
                    kind.as_str() == Some(expected),
                    "Ergo layer_types[{layer}] = {kind} disagrees with periodic global_attention_every_n_layers={global_every}"
                );
            }
        }
        let dense: Vec<bool> = (0..layers).map(|layer| layer < num_dense_blocks).collect();
        if let Some(mlp_types) = v.get("mlp_layer_types").and_then(Value::as_array) {
            ensure!(
                mlp_types.len() == layers,
                "Ergo mlp_layer_types has {} entries for {layers} layers",
                mlp_types.len()
            );
            for (layer, kind) in mlp_types.iter().enumerate() {
                let expected = if dense[layer] { "dense" } else { "sparse" };
                ensure!(
                    kind.as_str() == Some(expected),
                    "Ergo mlp_layer_types[{layer}] = {kind} disagrees with num_dense_blocks={num_dense_blocks}"
                );
            }
        }
        ensure!(
            v.get("hidden_act")
                .and_then(Value::as_str)
                .is_none_or(|act| act == "relu2"),
            "Ergo expects relu2 FFN activation, found {}",
            v["hidden_act"]
        );
        ensure!(
            v.get("moe_routing_method").and_then(Value::as_str) == Some("sigmoid_topk"),
            "Ergo requires sigmoid_topk MoE routing, found {}",
            v["moe_routing_method"]
        );
        ensure!(
            v.get("moe_load_balance_strategy")
                .and_then(Value::as_str)
                .is_none_or(|s| s == "deepseek"),
            "Ergo expects deepseek MoE bias strategy, found {}",
            v["moe_load_balance_strategy"]
        );
        ensure!(
            v["moe_expert_output_rms_norm"].as_bool() == Some(true),
            "Ergo requires moe_expert_output_rms_norm=true"
        );
        ensure!(
            v["moe_latent_size"].as_u64().unwrap_or(0) == 0,
            "Ergo requires moe_latent_size=0 (no latent down-projection)"
        );
        ensure!(
            v["global_attention_scale"].is_null(),
            "Ergo global_attention_scale override is not supported: {}",
            v["global_attention_scale"]
        );
        ensure!(
            v["tie_word_embeddings"].as_bool() != Some(true)
                && root["tie_word_embeddings"].as_bool() != Some(true),
            "Ergo is untied (tie_word_embeddings=false)"
        );
        let token = |key: &str| {
            v[key]
                .as_u64()
                .map(|id| id as u32)
                .with_context(|| format!("Ergo config lacks {key}"))
        };
        let eos = match &v["eos_token_id"] {
            Value::Array(ids) => ids.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            Value::Number(id) => id.as_u64().map(|x| x as u32).into_iter().collect(),
            _ => Vec::new(),
        };
        let cfg = Self {
            vocab_size: int("vocab_size")?,
            hidden: int("hidden_size")?,
            layers,
            num_dense_blocks,
            dense_intermediate,
            attention,
            dense,
            heads: int("num_attention_heads")?,
            kv_heads: int("num_key_value_heads")?,
            head_dim: int("head_dim")?,
            global_every,
            window,
            rope_theta,
            experts: int("num_experts")?,
            topk: int("num_experts_per_tok")?,
            moe_intermediate,
            shared_intermediate,
            routed_scale: float("moe_routed_scaling_factor")?,
            rms_norm_eps: float("rms_norm_eps")?,
            max_position: int("max_position_embeddings")?,
            eos,
            bos: token("bos_token_id")?,
            pad: token("pad_token_id")?,
        };
        ensure!(
            cfg.heads % cfg.kv_heads == 0,
            "Ergo query heads {} are not a multiple of KV heads {}",
            cfg.heads,
            cfg.kv_heads
        );
        ensure!(cfg.head_dim % 2 == 0, "Ergo RoPE requires an even head_dim");
        ensure!(cfg.topk <= cfg.experts, "Ergo top-k exceeds experts");
        ensure!(
            cfg.routed_scale > 0.0 && cfg.rms_norm_eps > 0.0,
            "Ergo routed scale and rms_norm_eps must be positive"
        );
        Ok(cfg)
    }

    /// The executable geometry verified for Ergo serving and Spark placement.
    pub fn release_geometry(&self) -> Result<()> {
        let expected = [
            ("hidden_size", self.hidden, 8192),
            ("num_hidden_layers", self.layers, 64),
            ("num_dense_blocks", self.num_dense_blocks, 1),
            ("first_dense_intermediate_size", self.dense_intermediate, 32_768),
            ("vocab_size", self.vocab_size, 262_144),
            ("num_attention_heads", self.heads, 64),
            ("num_key_value_heads", self.kv_heads, 8),
            ("head_dim", self.head_dim, 128),
            ("global_attention_every_n_layers", self.global_every, 4),
            ("local_attention_window", self.window, 512),
            ("num_experts", self.experts, 256),
            ("num_experts_per_tok", self.topk, 8),
            ("moe_intermediate_size", self.moe_intermediate, 4096),
            ("shared_intermediate_size", self.shared_intermediate, 8192),
            ("max_position_embeddings", self.max_position, 1 << 20),
        ];
        for (key, actual, wanted) in expected {
            ensure!(
                actual == wanted,
                "unsupported Ergo {key}: {actual}, expected {wanted}"
            );
        }
        ensure!(
            (self.routed_scale - 2.0 * std::f64::consts::SQRT_2).abs() <= 1e-12,
            "unsupported Ergo moe_routed_scaling_factor {}",
            self.routed_scale
        );
        if (self.rms_norm_eps - 1e-12).abs() > 1e-18 {
            bail!("unsupported Ergo rms_norm_eps {}", self.rms_norm_eps);
        }
        Ok(())
    }

    pub fn full_layers(&self) -> usize {
        self.attention.iter().filter(|a| **a == ErgoAttention::Full).count()
    }

    pub fn sliding_layers(&self) -> usize {
        self.layers - self.full_layers()
    }

    pub fn routed_layers(&self) -> usize {
        self.layers - self.num_dense_blocks
    }

    /// Checkpoint parameter shapes per layer (`[N, K]` output-major except as noted).
    pub fn expert_geometry(&self) -> cuteafd_core::ExpertGeometry {
        cuteafd_core::ExpertGeometry {
            hidden: self.hidden as u32,
            experts: self.experts as u32,
            topk: self.topk as u32,
            intermediate: self.moe_intermediate as u32,
            layers: self.layers as u32,
            activation: cuteafd_core::ExpertActivation::Relu2,
        }
    }

    /// BF16 K+V bytes of one token in one layer.
    pub fn kv_record_bytes(&self) -> usize {
        2 * self.kv_heads * self.head_dim * 2
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn release_config() -> Value {
        crate::plan::testing::ergo_config()
    }

    #[test]
    fn release_config_parses_periodic_nope_and_dense_prefix() {
        let cfg = ErgoConfig::from_hf(&release_config()).unwrap();
        cfg.release_geometry().unwrap();
        assert_eq!((cfg.full_layers(), cfg.sliding_layers()), (16, 48));
        assert_eq!(cfg.routed_layers(), 63);
        let full: Vec<_> = (0..cfg.layers)
            .filter(|&l| cfg.attention[l] == ErgoAttention::Full)
            .collect();
        assert_eq!(&full[..4], &[3, 7, 11, 15]);
        assert_eq!(full.last(), Some(&63));
        assert!(cfg.dense[0] && cfg.dense[1..].iter().all(|&d| !d));
        assert_eq!(cfg.expert_geometry(), cuteafd_core::ExpertGeometry::ERGO);
        assert_eq!(cfg.kv_record_bytes() * cfg.full_layers(), 64 << 10);
        assert!(ErgoConfig::is_ergo(&release_config()));
    }

    #[test]
    fn residual_gate_matches_exact_f32_formula() {
        // w = 0: b = 0.5, softplus = ln(2), r = sqrt(1.5) * exp(-0.5 * ln(2)) = sqrt(0.75)
        let (b0, r0) = residual_gate_factors(0.0);
        assert_eq!(b0, 0.5_f32);
        assert!((r0 - 0.75_f32.sqrt()).abs() <= 1e-7, "b0={b0} r0={r0}");

        // Sample positive, negative, softplus-threshold (w=20), and saturated inputs.
        for &w in &[-100.0_f32, -25.0, -3.5, -0.25, 0.25, 3.5, 20.0, 20.5, 100.0] {
            let (b, r) = residual_gate_factors(w);
            assert!(b.is_finite() && r.is_finite(), "non-finite at w={w}: b={b} r={r}");
            let expected_b = 1.0_f32 / (1.0_f32 + (-w).exp());
            let expected_sp = if w > 20.0_f32 { w } else { (1.0_f32 + w.exp()).ln() };
            let expected_r = (1.0_f32 + expected_b).sqrt() * (-0.5_f32 * expected_sp).exp();
            assert_eq!(b.to_bits(), expected_b.to_bits(), "sigmoid bits differ at w={w}");
            let diff = (r - expected_r).abs();
            assert!(diff <= expected_r * 1e-6 + 1e-7, "r mismatch at w={w}: got {r}, expected {expected_r}");
        }
        // Saturation limits: w = -100 -> b = 0, r = 1; w = +100 -> small sub-1e-20 r; w = +250 -> (1, 0).
        assert_eq!(residual_gate_factors(-100.0), (0.0_f32, 1.0_f32));
        let (b100, r100) = residual_gate_factors(100.0);
        assert_eq!(b100, 1.0_f32);
        assert!(r100 > 0.0_f32 && r100 < 1e-20_f32, "unexpected r at w=100: {r100}");
        assert_eq!(residual_gate_factors(250.0), (1.0_f32, 0.0_f32));
    }

    #[test]
    fn unsupported_architecture_variants_are_refused() {
        let mut tied = release_config();
        tied["tie_word_embeddings"] = json!(true);
        let mut no_norm = release_config();
        no_norm["moe_expert_output_rms_norm"] = json!(false);
        let mut latent = release_config();
        latent["moe_latent_size"] = json!(512);
        let mut act = release_config();
        act["hidden_act"] = json!("silu");
        let mut routing = release_config();
        routing["moe_routing_method"] = json!("softmax");
        for (config, needle) in [
            (tied, "untied"),
            (no_norm, "moe_expert_output_rms_norm"),
            (latent, "moe_latent_size"),
            (act, "relu2"),
            (routing, "sigmoid_topk"),
        ] {
            let error = ErgoConfig::from_hf(&config).unwrap_err().to_string();
            assert!(error.contains(needle), "{needle}: {error}");
        }
    }
}
