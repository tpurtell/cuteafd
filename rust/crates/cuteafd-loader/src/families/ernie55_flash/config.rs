//! ERNIE 5.5 Flash (`ernie5_5_moe`, `Ernie5_5_MoeForCausalLM`) configuration
//! reader shared by `cuteafd plan` and placement admission.
//!
//! Read from the checkpoint's own `config.json` (every MC view carries the same
//! architecture keys; only `quantization_config` differs). Checked against
//! `baidu/ERNIE-5.5-Flash-Preview-BF16@33a9925b` through
//! `wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC@09ff8d43` and the
//! reference `python/reference/families/ernie55_flash/model.py` (`Config.parse`).
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;

/// `compress_ratios` entry of a heavily compressed attention (HCA) layer:
/// a C128 compressed pool beside a sliding-window ring.
pub const HCA_RATIO: i64 = 128;
/// `compress_ratios` entry of an MLA-DSA layer (64-head MLA + 64-head indexer).
pub const MLA_RATIO: i64 = -2;
/// VHA post-mix low rank (`vha_postmix_U` / `vha_postmix_V` are `[heads, 16]`).
pub const VHA_RANK: usize = 16;

/// One decoder layer's attention kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAttention {
    /// C128 compressed MQA (one 512-dim KV head) plus a sliding-window ring.
    Hca,
    /// MLA (512 latent + 64 RoPE) with an uncompressed DSA indexer.
    MlaDsa,
}

#[derive(Debug, Clone, Deserialize)]
struct Raw {
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: u64,
    compress_ratios: Vec<i64>,
    first_k_dense_replace: usize,
    intermediate_size: usize,
    moe_intermediate_size: usize,
    moe_latent_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    routed_scaling_factor: f64,
    scoring_func: String,
    n_group: usize,
    topk_group: usize,
    hc_mult: usize,
    num_attention_heads: usize,
    head_dim: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_groups: usize,
    o_lora_rank: usize,
    sliding_window: usize,
    hybrid_mla_attention: String,
    hybrid_mla_num_attention_heads: usize,
    hybrid_mla_q_lora_rank: usize,
    hybrid_mla_kv_lora_rank: usize,
    hybrid_mla_qk_nope_head_dim: usize,
    hybrid_mla_qk_rope_head_dim: usize,
    hybrid_mla_v_head_dim: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    hidden_act: String,
    activation_situ_beta: f64,
    activation_situ_linear_beta: f64,
    multimax: String,
    tie_word_embeddings: bool,
    moe_split_feature_routing: bool,
    latent_moe_use_norm: bool,
    routed_scaling_factor_learnable: bool,
    #[serde(default)]
    num_nextn_predict_layers: usize,
    #[serde(default)]
    dspark_target_layer_ids: Vec<usize>,
    #[serde(default)]
    dspark_block_size: usize,
    #[serde(default)]
    dspark_markov_rank: usize,
}

/// The validated text backbone, latent MoE and bundled dSpark geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Ernie55FlashConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub max_position: u64,
    pub attention: Vec<LayerAttention>,
    /// Layers `0..first_dense` run the dense SiTU MLP; the rest are latent MoE.
    pub first_dense: usize,
    pub dense_intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    /// Routed expert intermediate width.
    pub moe_intermediate: usize,
    /// The latent stream width routed experts see (`fc1_latent_proj` output).
    pub latent: usize,
    pub shared_experts: usize,
    pub routed_scaling_factor: f64,
    pub hc_mult: usize,
    // HCA (C128 MQA) attention.
    pub heads: usize,
    pub head_dim: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub sliding_window: usize,
    // MLA-DSA attention.
    pub mla_heads: usize,
    pub mla_q_lora_rank: usize,
    pub mla_kv_lora_rank: usize,
    pub mla_qk_nope_dim: usize,
    pub mla_qk_rope_dim: usize,
    pub mla_v_head_dim: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    // Bundled dSpark drafter (`model.mtp.*`): one stage per target tap.
    pub dspark_taps: Vec<usize>,
    pub dspark_block: usize,
    pub dspark_markov_rank: usize,
}

impl Ernie55FlashConfig {
    pub fn detect(config: &Value) -> bool {
        config.get("model_type").and_then(Value::as_str) == Some("ernie5_5_moe")
            || config.get("architectures").and_then(Value::as_array).is_some_and(|archs|
                archs.iter().any(|a| a.as_str() == Some("Ernie5_5_MoeForCausalLM")))
    }

    /// Whether the checkpoint bundles its dSpark drafter (`model.mtp.*`, one stage per tap).
    pub fn bundled_dspark(config: &Value) -> bool {
        config.get("dspark_target_layer_ids").and_then(Value::as_array).is_some_and(|taps| !taps.is_empty())
    }

    pub fn from_hf(config: &Value) -> Result<Self> {
        let raw: Raw = serde_json::from_value(config.clone()).context("ERNIE 5.5 Flash config.json")?;
        ensure!(raw.model_type == "ernie5_5_moe", "ERNIE 5.5 Flash requires model_type ernie5_5_moe, found {}", raw.model_type);
        ensure!(raw.architectures.is_empty() || raw.architectures.iter().any(|a| a == "Ernie5_5_MoeForCausalLM"),
            "ERNIE 5.5 Flash requires architecture Ernie5_5_MoeForCausalLM, found {:?}", raw.architectures);
        ensure!(raw.compress_ratios.len() == raw.num_hidden_layers,
            "compress_ratios has {} entries for {} layers", raw.compress_ratios.len(), raw.num_hidden_layers);
        let attention = raw.compress_ratios.iter().enumerate().map(|(layer, &ratio)| match ratio {
            HCA_RATIO => Ok(LayerAttention::Hca),
            MLA_RATIO => Ok(LayerAttention::MlaDsa),
            other => anyhow::bail!("layer {layer}: compress ratio {other} is neither HCA C{HCA_RATIO} nor MLA-DSA ({MLA_RATIO})"),
        }).collect::<Result<Vec<_>>>()?;
        ensure!(!raw.tie_word_embeddings, "ERNIE 5.5 Flash ships an untied lm_head");
        ensure!(raw.hidden_act == "situ" && raw.activation_situ_beta == 4.0 && raw.activation_situ_linear_beta == 25.0,
            "ERNIE 5.5 Flash experts are SiTU (beta 4, linear beta 25), found {} ({}, {})",
            raw.hidden_act, raw.activation_situ_beta, raw.activation_situ_linear_beta);
        ensure!(raw.multimax == "lm_head", "multimax must apply to lm_head, found {}", raw.multimax);
        ensure!(raw.moe_split_feature_routing && raw.latent_moe_use_norm && raw.routed_scaling_factor_learnable,
            "ERNIE 5.5 Flash latent MoE requires split-feature routing, latent_norm and learnable routed scales");
        ensure!(raw.scoring_func == "sigmoid" && raw.n_group == 1 && raw.topk_group == 1,
            "ERNIE 5.5 Flash routes ungrouped sigmoid top-k, found {} (groups {}/{})",
            raw.scoring_func, raw.n_group, raw.topk_group);
        ensure!(raw.hc_mult == 4 && raw.o_groups == 8, "unsupported hc_mult {} or o_groups {}", raw.hc_mult, raw.o_groups);
        ensure!(raw.num_nextn_predict_layers == 0, "ERNIE 5.5 Flash drafts with bundled dSpark, not nextn layers");
        // The fixed HCA record (448 E4M3 + 64 BF16 RoPE) and the 512 + 64 MLA record.
        ensure!(raw.head_dim == 512 && raw.qk_nope_head_dim + raw.qk_rope_head_dim == raw.head_dim && raw.qk_rope_head_dim == 64,
            "HCA heads must be 448 + 64 = 512 dims, found {} + {}", raw.qk_nope_head_dim, raw.qk_rope_head_dim);
        ensure!(raw.hybrid_mla_attention == "mqa_dsa"
            && raw.hybrid_mla_kv_lora_rank == cuteafd_core::MLA_LATENT_DIMS
            && raw.hybrid_mla_qk_rope_head_dim == cuteafd_core::MLA_ROPE_DIMS,
            "MLA-DSA layers must store the 512 latent + 64 RoPE record, found {} {} + {}",
            raw.hybrid_mla_attention, raw.hybrid_mla_kv_lora_rank, raw.hybrid_mla_qk_rope_head_dim);
        ensure!(raw.sliding_window > 0 && raw.num_attention_heads % raw.o_groups == 0,
            "invalid sliding window {} or heads {}", raw.sliding_window, raw.num_attention_heads);
        ensure!(raw.first_k_dense_replace < raw.num_hidden_layers, "no routed layer");
        ensure!(raw.dspark_target_layer_ids.iter().all(|&tap| tap < raw.num_hidden_layers)
            && (raw.dspark_target_layer_ids.is_empty() || (raw.dspark_block_size > 0 && raw.dspark_markov_rank > 0)),
            "invalid dSpark taps {:?} (block {}, Markov rank {})",
            raw.dspark_target_layer_ids, raw.dspark_block_size, raw.dspark_markov_rank);
        Ok(Self {
            hidden: raw.hidden_size, vocab: raw.vocab_size, layers: raw.num_hidden_layers,
            max_position: raw.max_position_embeddings, attention,
            first_dense: raw.first_k_dense_replace, dense_intermediate: raw.intermediate_size,
            experts: raw.n_routed_experts, topk: raw.num_experts_per_tok,
            moe_intermediate: raw.moe_intermediate_size, latent: raw.moe_latent_size,
            shared_experts: raw.n_shared_experts, routed_scaling_factor: raw.routed_scaling_factor,
            hc_mult: raw.hc_mult, heads: raw.num_attention_heads, head_dim: raw.head_dim,
            qk_nope_dim: raw.qk_nope_head_dim, qk_rope_dim: raw.qk_rope_head_dim,
            q_lora_rank: raw.q_lora_rank, o_groups: raw.o_groups, o_lora_rank: raw.o_lora_rank,
            sliding_window: raw.sliding_window,
            mla_heads: raw.hybrid_mla_num_attention_heads, mla_q_lora_rank: raw.hybrid_mla_q_lora_rank,
            mla_kv_lora_rank: raw.hybrid_mla_kv_lora_rank, mla_qk_nope_dim: raw.hybrid_mla_qk_nope_head_dim,
            mla_qk_rope_dim: raw.hybrid_mla_qk_rope_head_dim, mla_v_head_dim: raw.hybrid_mla_v_head_dim,
            index_heads: raw.index_n_heads, index_head_dim: raw.index_head_dim, index_topk: raw.index_topk,
            dspark_taps: raw.dspark_target_layer_ids, dspark_block: raw.dspark_block_size,
            dspark_markov_rank: raw.dspark_markov_rank,
        })
    }

    pub fn mla_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&l| self.attention[l] == LayerAttention::MlaDsa).collect()
    }

    pub fn hca_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&l| self.attention[l] == LayerAttention::Hca).collect()
    }

    pub fn routed_layers(&self) -> Vec<usize> { (self.first_dense..self.layers).collect() }

    pub fn dspark_stages(&self) -> usize { self.dspark_taps.len() }

    /// The routed-expert geometry the Spark expert service selects.
    pub fn expert_geometry(&self) -> cuteafd_core::ExpertGeometry {
        cuteafd_core::ExpertGeometry::from_wire_dims(self.latent as u32, self.experts as u32,
            self.topk as u32, self.moe_intermediate as u32, self.layers as u32)
    }

    /// Owning coordinator GPU of an MLA-DSA layer on a pair: MLA layers
    /// alternate in order, so each GPU owns half the MLA records and indexer
    /// keys (attention placement `layers`; HCA stays replicated).
    pub fn mla_owner(&self, layer: usize, gpus: usize) -> Option<usize> {
        let position = self.mla_layers().iter().position(|&l| l == layer)?;
        Some(position % gpus.max(1))
    }
}
