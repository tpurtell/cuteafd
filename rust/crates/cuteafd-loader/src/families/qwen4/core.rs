//! The Qwen4-35B-A3B MC core keep-list (#607 contract section 5.4): the dense projections an
//! MC quant's compact views (`k8-compact`, `k6-compact`) store as EXL3 trellis. Everything
//! else (GDN `in_proj_a`/`in_proj_b`, the shared-expert gate, the router, hyper-connections,
//! norms, conv, `A_log`/`dt_bias`, PLE projections, the vision tower and the MTP dense core)
//! stays BF16 in every view.
use super::{Qwen4Attention, Qwen4Config};
use crate::formats::exl3_storage::Exl3Codebook;
use crate::formats::trellis_core::{read_projections, CoreContract, CoreProjection, CoreSplit};
use crate::plan::checkpoint::{Checkpoint, CoreView};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

/// Trellis widths a compact Qwen4 MoE core view may store.
pub const COMPACT_CORE_WIDTHS: &[usize] = &[6, 8];

const PREFIX: &str = "model.language_model.layers.";

/// The logical `[out, in]` shape of `stem` when it is on the compact keep-list.
pub fn compact_core_shape(cfg: &Qwen4Config, stem: &str) -> Option<[usize; 2]> {
    let h = cfg.hidden;
    if stem == "lm_head" {
        return Some([cfg.vocab_size, h]);
    }
    let rest = stem.strip_prefix(PREFIX)?;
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

/// Every keep-list projection, `{stem}.weight` to its logical `[out, in]` shape.
pub fn expected(cfg: &Qwen4Config) -> BTreeMap<String, Vec<usize>> {
    let mut stems = vec!["lm_head".to_string()];
    for layer in 0..cfg.layers {
        let root = format!("{PREFIX}{layer}");
        let attention: &[&str] = match cfg.attention[layer] {
            Qwen4Attention::Gdn => &["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"],
            Qwen4Attention::Full => &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.indexer.index_qk_proj", "self_attn.o_proj"],
        };
        for leaf in attention.iter().chain(&["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj"]) {
            stems.push(format!("{root}.{leaf}"));
        }
    }
    stems.into_iter().map(|stem| {
        let shape = compact_core_shape(cfg, &stem).expect("keep-list stem").to_vec();
        (format!("{stem}.weight"), shape)
    }).collect()
}

/// The trellis core of a compact view (`k8-compact`, `k6-compact`): every keep-list
/// projection stored as one EXL3 module at the view's width, all in the checkpoint's
/// declared codebook (`codebook`; FITQ cores carry the width-bound FITQ codes). Whole
/// projections only: every Qwen4 MoE layout places attention, GDN and the shared expert by
/// whole layer. The original view stores the keep-list in BF16 and has no trellis core.
pub fn compact_projections(cfg: &Qwen4Config, checkpoint: &Checkpoint, codebook: Exl3Codebook)
    -> Result<BTreeMap<String, CoreProjection>> {
    let view = checkpoint.core_view();
    ensure!(matches!(view, CoreView::K8Compact | CoreView::K6Compact),
        "Qwen4 MoE CORE_VIEW={} has no trellis core (compact views: k8-compact, k6-compact)", view.name());
    let expected = expected(cfg);
    let selected = |name: &str| name.starts_with("lm_head.") || name.strip_prefix(PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(layer, leaf)| layer.parse::<usize>().is_ok_and(|layer| layer < cfg.layers)
            && !leaf.contains(".experts."));
    let projections = read_projections(checkpoint, &expected, selected, |stem| {
        compact_core_shape(cfg, stem).map(|_| CoreContract { family: "Qwen4 MoE", widths: COMPACT_CORE_WIDTHS,
            split: CoreSplit::Whole, padded_outputs: false, view_varying: true })
    })?;
    for name in expected.keys() {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let projection = projections.get(stem).ok_or_else(|| anyhow::anyhow!(
            "{stem}: CORE_VIEW={} stores the whole Qwen4 MoE keep-list as trellis; this projection is not", view.name()))?;
        ensure!(projection.codebook == codebook, "{stem}: trellis core codebook {}, the checkpoint declares {}",
            projection.codebook.marker(), codebook.marker());
    }
    Ok(projections)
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
