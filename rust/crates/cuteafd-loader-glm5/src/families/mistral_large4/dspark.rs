//! The bundled `mtp_dspark` drafter of Mistral Large 4: its description from
//! the checkpoint's own `params.json:mtp` (the Mistral-format config the
//! release ships beside `config.json`, which does not describe the drafter),
//! cross-checked against the `mtp_dspark.*` tensor headers. Semantics are
//! vLLM bd4fa263's `get_mistral_large_4_dspark_config`; the PyTorch oracle is
//! `python/reference/families/mistral_large4/dspark.py`.
use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::dflash::Ml4TargetParams};
pub use cuteafd_loader_plan::{formats::dflash::Ml4DsparkConfig, formats::dflash::ML4_DSPARK_PREFIX as PREFIX};

pub fn ml4_dflash(dspark: &Ml4DsparkConfig, target: &super::Ml4Config)
    -> std::result::Result<MlaDflashConfig, cuteafd_loader_plan::formats::block_dspark::DsparkConfigError> {
    let rope = target.qk_rope_head_dim;
    let inv_freq = target.inv_freq(&vec![0.0; rope / 2])
        .map_err(|e| cuteafd_loader_plan::formats::block_dspark::DsparkConfigError::Unsupported(format!("mtp_dspark rotary: {e}")))?;
    MlaDflashConfig::ml4_from_params(dspark, &Ml4TargetParams {
        hidden: target.hidden, heads: target.heads, kv_lora_rank: target.kv_lora_rank,
        qk_nope_head_dim: target.qk_nope_head_dim, qk_rope_head_dim: rope, v_head_dim: target.v_head_dim,
        dense_intermediate: target.dense_intermediate, rms_norm_eps: target.rms_norm_eps,
        vocab_size: target.vocab_size, max_position_embeddings: target.max_position_embeddings,
        inv_freq,
    })
}

pub fn ml4_dflash_tp2(dspark: &Ml4DsparkConfig, target: &super::Ml4Config)
    -> std::result::Result<MlaDflashConfig, cuteafd_loader_plan::formats::block_dspark::DsparkConfigError> {
    let rope = target.qk_rope_head_dim;
    let inv_freq = target.inv_freq(&vec![0.0; rope / 2])
        .map_err(|e| cuteafd_loader_plan::formats::block_dspark::DsparkConfigError::Unsupported(format!("mtp_dspark rotary: {e}")))?;
    MlaDflashConfig::ml4_tp2_from_params(dspark, &Ml4TargetParams {
        hidden: target.hidden, heads: target.heads, kv_lora_rank: target.kv_lora_rank,
        qk_nope_head_dim: target.qk_nope_head_dim, qk_rope_head_dim: rope, v_head_dim: target.v_head_dim,
        dense_intermediate: target.dense_intermediate, rms_norm_eps: target.rms_norm_eps,
        vocab_size: target.vocab_size, max_position_embeddings: target.max_position_embeddings,
        inv_freq,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use serde_json::Value;

    fn official_params() -> Value {
        serde_json::json!({"mtp": {"n_layers": 3, "depth": 3, "ragged_attention": "2048,2048,2048",
            "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
            "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}}})
    }

    #[test]
    fn official_mtp_block_is_the_engines_variant() -> Result<()> {
        let cfg = Ml4DsparkConfig::from_params(&official_params(), 72)?;
        assert_eq!(cfg, Ml4DsparkConfig { layers: 3, depth: 3, taps: vec![1, 18, 36, 54, 71], window: 2048,
            markov_rank: 512 });
        assert_eq!(cfg.slots(), 2112);
        // Every tensor the official checkpoint ships under mtp_dspark., with its shape.
        let template: Vec<Value> = serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/mistral_large4/official-tensors.json"))?;
        let mut shipped = std::collections::BTreeMap::new();
        for t in &template {
            let pattern = t["pattern"].as_str().unwrap();
            if !pattern.starts_with(PREFIX) { continue; }
            let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let axes = t["axes"].as_array().unwrap();
            if axes.is_empty() { shipped.insert(pattern.to_string(), shape); continue; }
            for i in axes[0].as_array().unwrap() { shipped.insert(pattern.replacen("{}", &i.to_string(), 1), shape.clone()); }
        }
        let expected: std::collections::BTreeMap<_, _> =
            cfg.tensors(6144, 64, 128, 512, 64, 64, 128, 24576, 204800).into_iter().collect();
        assert_eq!(shipped, expected);
        Ok(())
    }

    #[test]
    fn the_shared_mla_draft_layout_admits_the_mtp_dspark_kind() -> Result<()> {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        let target = crate::families::mistral_large4::Ml4Config::from_hf(&super::super::config::tests::official())?;
        let dspark = Ml4DsparkConfig::from_params(&official_params(), target.layers)?;
        let cfg = ml4_dflash(&dspark, &target)?;
        assert_eq!((cfg.drafts(), cfg.windows.clone()), (3, vec![Some(2048); 3]));
        // The K6 target head scores the drafter's block rows: serve admits layout.block_rows
        // and binds sequences x block; the two must be one number.
        assert_eq!(cfg.block, cfg.drafts());
        // The draft's rotary is the target's at alpha 0 (no LeRoPE).
        assert_eq!(cfg.rotary.inv_freq, target.inv_freq(&[0.0; 32])?);
        assert_eq!(cfg.attention_scale(), (128f32).sqrt().recip());
        assert!(cfg.weight_layout(GlmDraftRepresentation::Fp8Only).is_err());
        let capacity = GlmDraftCapacity::new(20, 16, 3)?;
        let layout = cfg.runtime_layout(GlmDraftRepresentation::Bf16Only, capacity, 1 << 20, 1 << 21, 188, 0,
            cuteafd_core::MlaKvLayout::Fp8)?;
        assert_eq!(layout.capacity().block_rows, layout.capacity().max_batch_sequences * cfg.block);
        assert_eq!(layout.selector_workspace_bytes()?, 0);
        assert!(!layout.buffers().iter().any(|b| b.name == "topk_workspace"));
        // Every draft layer is windowed: per-slot rings (window + block, page-rounded), no pooled layers.
        assert_eq!(layout.paged_cache().full_layers, 0);
        for layer in &layout.cache().layers {
            assert_eq!((layer.window(), layer.rows_per_slot()), (Some(2048), 2112));
        }
        let names: Vec<&str> = layout.buffers().iter().map(|b| b.name.as_str()).collect();
        for name in ["inverse_frequencies", "markov_norms", "markov_workspace", "logits"] {
            assert!(names.contains(&name), "{name}");
        }
        for unused in ["conv", "dynamic", "unary", "candidates", "projected", "features", "q_residual", "topk_workspace", "unit_scale"] {
            assert!(!layout.buffers().iter().any(|b| b.name == unused), "{unused}");
        }
        assert_eq!(layout.weight_destinations().len(), 41);
        assert_eq!(layout.owners().iter().filter(|o| o.id.ends_with(".unit_scale")).count(), 3);
        let cos_sin = layout.buffers().iter().find(|b| b.name == "inverse_frequencies").unwrap();
        assert_eq!(cos_sin.bytes, (1 << 20) * 64 * 4);
        let bf16 = cfg.runtime_layout(GlmDraftRepresentation::Bf16Only, capacity, 1 << 20, 1 << 21, 188, 0,
            cuteafd_core::MlaKvLayout::Bf16)?;
        assert_eq!((layout.cache_format(), bf16.cache_format()),
            (cuteafd_core::MlaKvLayout::Fp8, cuteafd_core::MlaKvLayout::Bf16));
        assert_eq!((layout.cache_format().record_bytes(), bf16.cache_format().record_bytes()), (656, 1152));
        assert_eq!(layout.window_mark_bytes()?, 3 * 2112 * 656);
        assert_eq!(bf16.window_mark_bytes()?, 3 * 2112 * 1152);
        Ok(())
    }

    #[test]
    fn other_drafter_variants_are_refused() {
        for (path, value) in [("/mtp/dspark/head_type", "vanilla"), ("/mtp/dspark/draft_input", "shared_mask"),
            ("/mtp/ragged_attention", "2048,1024,2048"), ("/mtp/target_activation_layers", "1,72")] {
            let mut params = official_params();
            *params.pointer_mut(path).unwrap() = Value::from(value);
            assert!(Ml4DsparkConfig::from_params(&params, 72).is_err(), "{path}={value}");
        }
        let mut params = official_params();
        params["mtp"]["dspark"]["qk_norm"] = Value::from(true);
        assert!(Ml4DsparkConfig::from_params(&params, 72).is_err());
        assert!(Ml4DsparkConfig::from_params(&serde_json::json!({}), 72).is_err());
    }

    #[test]
    fn ml4_tp2_runtime_layout_shards_heads_and_ffn_and_keeps_head_on_lead() -> anyhow::Result<()> {
        use cuteafd_loader_plan::draft_representation::GlmDraftCapacity;
        use crate::families::mistral_large4::Ml4Config;
        use cuteafd_core::MlaKvLayout;
        let target = Ml4Config::from_hf(&crate::families::mistral_large4::config::tests::official())?;
        let dspark = Ml4DsparkConfig { layers: 3, depth: 3, taps: vec![1, 18, 36, 54, 71], window: 2048, markov_rank: 512 };
        let whole_cfg = ml4_dflash(&dspark, &target)?;
        let tp2_cfg = ml4_dflash_tp2(&dspark, &target)?;
        assert_eq!(tp2_cfg.kind, cuteafd_core::coordinator_programs::MlaDraftKind::Ml4DsparkTp2);
        assert_eq!((tp2_cfg.mla.heads, tp2_cfg.intermediate), (32, 12288));
        assert_eq!(tp2_cfg.tensor_shapes(), whole_cfg.tensor_shapes());
        let capacity = GlmDraftCapacity::new(20, 16, 3)?;
        let lead = tp2_cfg.ml4_tp2_runtime_layout(0, capacity, 1 << 20, 1 << 20, 188, MlaKvLayout::Fp8)?;
        let peer = tp2_cfg.ml4_tp2_runtime_layout(1, capacity, 1 << 20, 1 << 20, 188, MlaKvLayout::Fp8)?;
        assert!(lead.has_head() && !peer.has_head());
        assert_eq!(lead.window_mark_bytes()?, peer.window_mark_bytes()?);
        assert_eq!(lead.buffers().iter().find(|b| b.name == "query").unwrap().bytes, 64 * 32 * 576 * 2);
        assert_eq!(lead.buffers().iter().find(|b| b.name == "native_scratch").unwrap().bytes, 33_685_504);
        assert_eq!(lead.buffers().iter().find(|b| b.name == "reduced").unwrap().bytes, 16 * 3 * 6144 * 2);
        assert_eq!(peer.buffers().iter().find(|b| b.name == "reduced").unwrap().bytes, 16 * 3 * 6144 * 2);
        for lead_only in ["head_workspace", "logits", "markov_norms", "markov_workspace", "anchors", "ids", "tokens", "host.landing"] {
            assert!(lead.owners().iter().any(|o| o.id == lead_only), "lead missing {lead_only}");
            assert!(!peer.owners().iter().any(|o| o.id == lead_only), "peer must omit {lead_only}");
        }
        assert!(peer.weight_destinations().iter().all(|w| !w.owner.contains("autoregressive_head") && !w.owner.contains("mask_embedding")));
        assert!(lead.weights().resident_bytes()? > peer.weights().resident_bytes()?);
        // Format-driven layout selection supports both FP8 (656 B) and BF16 (1152 B) for whole & TP2.
        let whole_fp8 = whole_cfg.runtime_layout(
            cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::Bf16Only,
            capacity, 1 << 20, 1 << 20, 188, 0, MlaKvLayout::Fp8)?;
        let whole_bf16 = whole_cfg.runtime_layout(
            cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::Bf16Only,
            capacity, 1 << 20, 1 << 20, 188, 0, MlaKvLayout::Bf16)?;
        assert_eq!(whole_fp8.cache_format(), MlaKvLayout::Fp8);
        assert_eq!(whole_bf16.cache_format(), MlaKvLayout::Bf16);
        assert_eq!(whole_fp8.paged_cache().record_bytes, 656);
        assert_eq!(whole_bf16.paged_cache().record_bytes, 1152);
        let tp2_bf16_lead = tp2_cfg.ml4_tp2_runtime_layout(0, capacity, 1 << 20, 1 << 20, 188, MlaKvLayout::Bf16)?;
        assert_eq!(tp2_bf16_lead.cache_format(), MlaKvLayout::Bf16);
        assert_eq!(tp2_bf16_lead.paged_cache().record_bytes, 1152);
        assert_eq!(tp2_bf16_lead.window_mark_bytes()?, 3 * (2048 + 64) * 1152);
        assert_eq!(lead.window_mark_bytes()?, 3 * (2048 + 64) * 656);
        Ok(())
    }

}
