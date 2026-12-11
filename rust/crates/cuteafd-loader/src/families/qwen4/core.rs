//! The Qwen4-35B-A3B MC core keep-list (#607 contract section 5.4): the dense projections an
//! MC quant's compact views (`k8-compact`, `k6-compact`) store as EXL3 trellis. Everything
//! else (GDN `in_proj_a`/`in_proj_b`, the shared-expert gate, the router, hyper-connections,
//! norms, conv, `A_log`/`dt_bias`, PLE projections, the vision tower and the MTP dense core)
//! stays BF16 in every view.
use super::{Qwen4Attention, Qwen4Config};

/// Trellis widths a compact Qwen4 MoE core view may store.
pub const COMPACT_CORE_WIDTHS: [usize; 2] = [6, 8];

/// The logical `[out, in]` shape of `stem` when it is on the compact keep-list.
pub fn compact_core_shape(cfg: &Qwen4Config, stem: &str) -> Option<[usize; 2]> {
    let h = cfg.hidden;
    if stem == "lm_head" {
        return Some([cfg.vocab_size, h]);
    }
    let rest = stem.strip_prefix("model.language_model.layers.")?;
    let (layer, name) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let attention = *cfg.attention.get(layer)?;
    let shared = cfg.shared_intermediate;
    Some(match (attention, name) {
        (_, "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj") => [shared, h],
        (_, "mlp.shared_expert.down_proj") => [h, shared],
        (Qwen4Attention::Gdn, "linear_attn.in_proj_qkv") => [cfg.gdn_conv_width(), h],
        (Qwen4Attention::Gdn, "linear_attn.in_proj_z") => [cfg.gdn_value_width(), h],
        (Qwen4Attention::Gdn, "linear_attn.out_proj") => [h, cfg.gdn_value_width()],
        (Qwen4Attention::Full, "self_attn.q_proj") => [2 * cfg.heads * cfg.head_dim, h],
        (Qwen4Attention::Full, "self_attn.k_proj" | "self_attn.v_proj") => [cfg.kv_heads * cfg.head_dim, h],
        (Qwen4Attention::Full, "self_attn.indexer.index_qk_proj") => [(cfg.index_heads + 1) * cfg.index_head_dim, h],
        (Qwen4Attention::Full, "self_attn.o_proj") => [h, cfg.heads * cfg.head_dim],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_list_covers_the_contract_and_keeps_narrow_and_routing_tensors_bf16() -> anyhow::Result<()> {
        let config = serde_json::from_str(include_str!("../../../tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&config)?;
        let gdn = "model.language_model.layers.0";
        let full = "model.language_model.layers.3";
        for (stem, shape) in [
            (format!("{gdn}.linear_attn.in_proj_qkv"), [8192, 2048]),
            (format!("{gdn}.linear_attn.in_proj_z"), [4096, 2048]),
            (format!("{gdn}.linear_attn.out_proj"), [2048, 4096]),
            (format!("{full}.self_attn.q_proj"), [8192, 2048]),
            (format!("{full}.self_attn.k_proj"), [512, 2048]),
            (format!("{full}.self_attn.v_proj"), [512, 2048]),
            (format!("{full}.self_attn.indexer.index_qk_proj"), [640, 2048]),
            (format!("{full}.self_attn.o_proj"), [2048, 4096]),
            (format!("{gdn}.mlp.shared_expert.gate_proj"), [512, 2048]),
            (format!("{full}.mlp.shared_expert.down_proj"), [2048, 512]),
            ("lm_head".to_string(), [248320, 2048]),
        ] {
            assert_eq!(compact_core_shape(&cfg, &stem), Some(shape), "{stem}");
            // Every kept projection is a whole number of 128-wide trellis tiles.
            assert!(shape.iter().all(|n| n % 128 == 0), "{stem}");
        }
        for stem in [
            format!("{gdn}.linear_attn.in_proj_a"), format!("{gdn}.linear_attn.in_proj_b"),
            format!("{gdn}.mlp.shared_expert_gate"), format!("{gdn}.mlp.gate"),
            format!("{gdn}.attn_hyper_connection.input_mix_weight_down"), format!("{full}.linear_attn.in_proj_qkv"),
            format!("{gdn}.self_attn.q_proj"), "model.language_model.layers.1.ple.key_proj".into(),
            "mtp.layers.0.self_attn.q_proj".into(), "model.language_model.layers.40.self_attn.q_proj".into(),
            "model.language_model.embed_tokens".into(),
        ] {
            assert_eq!(compact_core_shape(&cfg, &stem), None, "{stem}");
        }
        Ok(())
    }
}
