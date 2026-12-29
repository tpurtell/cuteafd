//! DFlash2 block drafters (`DFlash2DraftModel`): a few Qwen3-style
//! sliding-window layers that read taps of a target model's hidden states
//! and draft a block of tokens in one pass. Not a standalone model: the plan
//! describes it so a target engine can attach it as its speculator.
use anyhow::Result;
use serde_json::Value;

use cuteafd_loader_placement::{plan::checkpoint::opt_usize_field, plan::checkpoint::usize_field, plan::checkpoint::Checkpoint};
use crate::{plan::family::ConfigError, plan::family::Described, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use crate::plan::spec::*;

/// The native DFlash2 layout: the drafter's keys at the root of `config.json`, its own parameter names, and no mask
/// token (the target's pad token masks). LiquidAI/LFM3-1.7B-DFlash2.
pub const NATIVE: &str = "DFlash2DraftLfm3";

pub struct DFlash2;
pub static DFLASH2: DFlash2 = DFlash2;

impl Family for DFlash2 {
    fn id(&self) -> &'static str {
        "dflash2"
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Planned
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|arch| arch == "DFlash2DraftModel" || arch == NATIVE)
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        self.spec(checkpoint).map(|spec| Box::new(Described(spec)) as Box<dyn FamilyModel>)
            .map_err(ConfigError::from_anyhow)
    }

    fn classify(&self, _spec: &ModelSpec, _name: &str) -> Option<TensorRole> {
        // Every tensor belongs to the drafter; it runs on the coordinator.
        Some(TensorRole::new(Component::Speculator))
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        (component == Component::Speculator).then(|| Hint {
            what: "DFlash2 block drafter attached to a target engine".into(),
            how: "cuteafd branch work/glm-dflash2 drafts for GLM 5.3 (serve-glm --draft, native/families/glm5/cuda/\
                  glm_dflash.cu). This variant adds attention_conv/mlp_conv two-tap kernels and taps the mean of \
                  the target's mHC streams; license is CC-BY-NC-ND (check before shipping)."
                .into(),
        })
    }
}

impl DFlash2 {
    fn spec(&self, checkpoint: &Checkpoint) -> Result<ModelSpec> {
        let c = &checkpoint.config;
        if checkpoint.architectures().iter().any(|arch| arch == NATIVE) { return Self::native_spec(c); }
        crate::formats::dflash::validate_topk_vocab(usize_field(c, "vocab_size")? as u64)?;
        let dflash = c.get("dflash_config").cloned().unwrap_or(Value::Null);
        let causal = crate::formats::dflash::block_causal(c)?;
        let window = opt_usize_field(c, "sliding_window").unwrap_or(0);
        let layer = LayerSpec {
            rope: None,
            attention: AttentionKind::SlidingGqa {
                heads: usize_field(c, "num_attention_heads")?,
                kv_heads: opt_usize_field(c, "num_key_value_heads").unwrap_or(0),
                head_dim: opt_usize_field(c, "head_dim").unwrap_or(0),
                window,
                sinks: false,
            },
            ffn: FfnKind::Dense { intermediate: opt_usize_field(c, "intermediate_size").unwrap_or(0) },
        };
        let taps: Vec<u64> = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .map(|v| v.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        let notes = vec![
            format!(
                "block drafter: block {}, taps {taps:?} of a {}-layer target (fc input {} x hidden)",
                opt_usize_field(&dflash, "block_size").unwrap_or(0),
                opt_usize_field(c, "num_target_layers").unwrap_or(0),
                taps.len(),
            ),
            format!(
                "{} block attention, candidate selector rank {} top-{}, two-tap attention/MLP convolutions \
                 (kernel {}, groups of {}), mask token {}",
                if causal { "causal" } else { "non-causal" },
                opt_usize_field(&dflash, "selector_rank").unwrap_or(0),
                opt_usize_field(&dflash, "selector_top_k").unwrap_or(0),
                opt_usize_field(&dflash, "conv_kernel_size").unwrap_or(0),
                opt_usize_field(&dflash, "conv_group_size").unwrap_or(0),
                opt_usize_field(&dflash, "mask_token_id").unwrap_or(0),
            ),
        ];
        Ok(ModelSpec {
            family: "dflash2",
            architecture: "DFlash2DraftModel".into(),
            hidden: usize_field(c, "hidden_size")?,
            vocab: usize_field(c, "vocab_size")?,
            layers: vec![layer; usize_field(c, "num_hidden_layers")?],
            moe: None,
            speculator: None,
            tables: Vec::new(),
            vision: false,
            notes,
        })
    }
}

impl DFlash2 {
    /// The plan reads a native drafter through the loader's own reader, so both see one geometry.
    fn native_spec(config: &Value) -> Result<ModelSpec> {
        // The mask token is the target's; the plan of a drafter alone names none.
        let cfg = crate::draft_physical::GlmDflashConfig::from_native_value(config, 0)?;
        crate::formats::dflash::validate_topk_vocab(cfg.vocab as u64)?;
        let layer = LayerSpec {
            rope: None,
            attention: AttentionKind::SlidingGqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim,
                window: cfg.window, sinks: false },
            ffn: FfnKind::Dense { intermediate: cfg.intermediate },
        };
        let notes = vec![
            format!("block drafter: block {}, taps {:?} of {} (fc input {} x hidden), positions up to {}",
                cfg.block, cfg.taps, config["target_model"].as_str().unwrap_or("an unnamed target"), cfg.taps.len(),
                opt_usize_field(config, "max_position_embeddings").unwrap_or(0)),
            format!("{} block attention over the last {} context rows, {} rotary pairs, candidate selector rank {} \
                 top-{}, two-tap attention/MLP convolutions (groups of {}), masked with the target's pad token",
                if cfg.causal { "causal" } else { "non-causal" }, cfg.window,
                if cfg.interleaved_rope { "interleaved" } else { "half-split" }, cfg.rank,
                opt_usize_field(config, "selector_top_k").unwrap_or(0), cfg.group),
        ];
        Ok(ModelSpec { family: "dflash2", architecture: NATIVE.into(), hidden: cfg.hidden, vocab: cfg.vocab,
            layers: vec![layer; cfg.layers], moe: None, speculator: None, tables: Vec::new(), vision: false, notes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(config: Value) -> Checkpoint {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        crate::plan::testing::write_safetensors(&dir.path().join("model.safetensors"),
            &[crate::plan::testing::t("norm.weight", "BF16", &[2048])]);
        Checkpoint::open(dir.path()).unwrap()
    }

    /// RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55 (the fields the plan reads).
    fn qwen4_drafter() -> Value {
        serde_json::json!({"architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
            "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "sliding_window": 2048, "vocab_size": 248320, "is_causal": true,
            "layer_types": vec!["sliding_attention"; 5],
            "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16}})
    }

    #[test]
    fn plan_reads_the_native_lfm3_drafter() {
        let config = crate::draft_physical::lfm3_drafter_config();
        let checkpoint = checkpoint(config.clone());
        assert!(DFLASH2.detect(&checkpoint));
        let spec = DFLASH2.spec(&checkpoint).unwrap();
        assert_eq!((spec.architecture.as_str(), spec.hidden, spec.vocab, spec.layers.len()), (NATIVE, 2048, 128000, 5));
        assert!(matches!(spec.layers[0].attention, AttentionKind::SlidingGqa { heads: 16, kv_heads: 4, head_dim: 128,
            window: 2048, sinks: false }));
        assert!(spec.notes[0].contains("taps [2, 6, 10, 18, 22] of LiquidAI/LFM3-1.7B")
            && spec.notes[0].contains("positions up to 128000"), "{}", spec.notes[0]);
        assert!(spec.notes[1].starts_with("non-causal") && spec.notes[1].contains("interleaved rotary pairs"), "{}", spec.notes[1]);
        // A native config that lost a key is refused, not read as the Qwen3 layout.
        let mut broken = config;
        broken.as_object_mut().unwrap().remove("rope_is_neox_style");
        assert!(DFLASH2.spec(&self::checkpoint(broken)).is_err());
    }

    #[test]
    fn plan_reports_the_checkpoint_block_causality() {
        let causal = DFLASH2.spec(&checkpoint(qwen4_drafter())).unwrap();
        assert!(causal.notes[1].starts_with("causal block attention"), "{}", causal.notes[1]);
        let mut config = qwen4_drafter();
        config["is_causal"] = false.into();
        let plain = DFLASH2.spec(&checkpoint(config.clone())).unwrap();
        assert!(plain.notes[1].starts_with("non-causal block attention"), "{}", plain.notes[1]);
        config["is_causal"] = Value::Null;
        config["layer_types"] = serde_json::json!(["sliding_attention", "full_attention"]);
        assert!(DFLASH2.spec(&checkpoint(config)).is_err());
    }
}
