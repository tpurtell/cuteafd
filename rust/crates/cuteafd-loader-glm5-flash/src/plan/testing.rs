//! Family-specific test fixtures for `cuteafd-loader-glm5-flash`.
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
pub use cuteafd_loader_plan::plan::testing::*;

/// Complete coordinator headers plus one expert per routed layer; payloads stay sparse.
pub fn glm5_flash_tensors(config: &Value) -> Vec<Tensor> {
    use crate::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};
    let cfg = GlmNextConfig::from_hf(config).unwrap();
    let h = cfg.hidden;
    let mut out = vec![t("model.language_model.embed_tokens.weight", "BF16", &[cfg.vocab_size, h]),
        t("model.language_model.norm.weight", "BF16", &[h]), t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
    for layer in 0..cfg.layers {
        let p = format!("model.language_model.layers.{layer}");
        for site in ["attn", "ffn"] { for suffix in ["fn", "scale", "base"] {
            out.push(t(format!("{p}.hc_{site}_{suffix}"), "F32", &[4]));
        } }
        for norm in ["input_layernorm", "post_attention_layernorm"] { out.push(t(format!("{p}.{norm}.weight"), "BF16", &[h])); }
        let a = format!("{p}.self_attn");
        if cfg.attention[layer] == GlmNextAttention::Kda {
            for proj in ["q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj", "o_proj", "f_b_proj", "g_b_proj"] {
                out.push(t(format!("{a}.{proj}.weight"), "BF16", &[h, h]));
            }
            for proj in ["q", "k", "v"] { out.push(t(format!("{a}.{proj}_conv1d.weight"), "F32", &[h, 4])); }
            for suffix in ["A_log", "dt_bias"] { out.push(t(format!("{a}.{suffix}"), "F32", &[cfg.kda_heads])); }
            out.push(t(format!("{a}.o_norm.weight"), "BF16", &[cfg.kda_head_dim]));
        } else {
            for suffix in ["q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.wq_b.weight", "indexer.wk.weight", "indexer.weights_proj.weight", "indexer.index_kpool_compress_gate", "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.index_kpool_compress_ape"] {
                out.push(t(format!("{a}.{suffix}"), "BF16", &[128]));
            }
            for (proj, n, k) in [("q_a_proj", cfg.q_lora_rank, h), ("kv_a_proj_with_mqa", cfg.kv_lora_rank, h),
                ("q_b_proj", cfg.heads * cfg.qk_nope_dim, cfg.q_lora_rank), ("o_proj", h, cfg.heads * cfg.v_head_dim)] {
                out.extend(fp8(&format!("{a}.{proj}"), n, k, None));
            }
        }
        let mlp = if cfg.dense[layer] { format!("{p}.mlp") } else { format!("{p}.mlp.shared_experts") };
        let width = if cfg.dense[layer] { cfg.dense_intermediate } else { cfg.moe_intermediate };
        for proj in ["gate_proj", "up_proj"] { out.extend(fp8(&format!("{mlp}.{proj}"), width, h, None)); }
        out.extend(fp8(&format!("{mlp}.down_proj"), h, width, None));
        if !cfg.dense[layer] {
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[cfg.experts, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[cfg.experts]));
            for proj in ["gate_proj", "up_proj"] { out.extend(fp8(&format!("{p}.mlp.experts.0.{proj}"), cfg.moe_intermediate, h, None)); }
            out.extend(fp8(&format!("{p}.mlp.experts.0.down_proj"), h, cfg.moe_intermediate, None));
        }
    }
    out
}

/// A DFlash2 drafter of a GLM Flash target with `vocab` tokens: its config and sparse BF16 weights.
pub fn write_dflash2(dir: &Path, vocab: usize) {
    let config = json!({"hidden_size":4096, "intermediate_size":12288, "num_hidden_layers":2,
        "num_attention_heads":32, "num_key_value_heads":8, "head_dim":128, "vocab_size":vocab,
        "rms_norm_eps":1e-5, "sliding_window":2048, "rope_theta":10000,
        "dflash_config":{"target_layer_ids":[0,8], "conv_group_size":16, "conv_kernel_size":2,
            "mask_token_id":0, "selector_rank":256, "selector_top_k":16, "block_size":8}});
    write_drafter(dir, &config);
}

/// A sparse DFlash2 drafter of the shapes in `config`.
pub fn write_drafter(dir: &Path, config: &Value) {
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let draft = cuteafd_loader_plan::draft_physical::GlmDflashConfig::from_value(config).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &draft.tensor_shapes().into_iter()
        .map(|(name, shape)| t(name, "BF16", &shape)).collect::<Vec<_>>());
}

/// Complete bundled GLM Flash tower headers for cross-crate admission tests.
pub fn glm5_flash_vision_tensors() -> Vec<Tensor> {
    super::families::glm5_flash::glm_flash_vision_tensors().into_iter()
        .map(|(name, shape)| t(format!("model.visual.{name}"), "BF16", &shape)).collect()
}


