//! Header-native Ergo dense-core inventory covering BF16 official checkpoints
//! as well as EXL3-MC core views (`original`, `k8-compact`, `k6-compact`,
//! `fp8-compact`). Shared expert weights keep bare stems (`shared_up_proj`,
//! `shared_down_proj`) in native/FP8 views and EXL3 suffixes in compact trellis views.
use super::config::ErgoConfig;
use crate::{
    formats::trellis_core::{read_projections, CoreContract},
    plan::Checkpoint,
};
pub use crate::formats::native_attention::{NativeLayout, NativeProjection};
pub use crate::formats::trellis_core::{CoreProjection, CoreSplit};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub const PREFIX: &str = "layers.";
pub const HEAD: &str = "output";

/// TP2 ownership split of every eligible Ergo dense matrix.
pub fn split(cfg: &ErgoConfig, stem: &str) -> Option<CoreSplit> {
    if stem == HEAD {
        return Some(CoreSplit::Whole);
    }
    let (layer, leaf) = stem.strip_prefix(PREFIX)?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= cfg.layers {
        return None;
    }
    match leaf {
        "attention.wqkv" => Some(CoreSplit::Output),
        "attention.wo" => Some(CoreSplit::Input),
        "feed_forward.up" if cfg.dense[layer] => Some(CoreSplit::Output),
        "feed_forward.down" if cfg.dense[layer] => Some(CoreSplit::Input),
        "feed_forward.shared_up_proj" if !cfg.dense[layer] => Some(CoreSplit::Output),
        "feed_forward.shared_down_proj" if !cfg.dense[layer] => Some(CoreSplit::Input),
        _ => None,
    }
}

/// Canonical `[N, K]` matrix shape keyed by the checkpoint's native tensor name.
pub fn expected(cfg: &ErgoConfig) -> BTreeMap<String, Vec<usize>> {
    let h = cfg.hidden;
    let q = cfg.heads * cfg.head_dim;
    let kv = cfg.kv_heads * cfg.head_dim;
    let mut shapes = BTreeMap::from([(format!("{HEAD}.weight"), vec![cfg.vocab_size, h])]);
    for layer in 0..cfg.layers {
        let root = format!("{PREFIX}{layer}");
        shapes.insert(format!("{root}.attention.wqkv.weight"), vec![q + 2 * kv, h]);
        shapes.insert(format!("{root}.attention.wo.weight"), vec![h, q]);
        if cfg.dense[layer] {
            shapes.insert(
                format!("{root}.feed_forward.up.weight"),
                vec![cfg.dense_intermediate, h],
            );
            shapes.insert(
                format!("{root}.feed_forward.down.weight"),
                vec![h, cfg.dense_intermediate],
            );
        } else {
            shapes.insert(
                format!("{root}.feed_forward.shared_up_proj"),
                vec![cfg.shared_intermediate, h],
            );
            shapes.insert(
                format!("{root}.feed_forward.shared_down_proj"),
                vec![h, cfg.shared_intermediate],
            );
        }
    }
    shapes
}

#[derive(Debug, Default, Clone)]
pub struct CoreInventory {
    pub projections: BTreeMap<String, CoreProjection>,
    pub native: BTreeMap<String, NativeProjection>,
}

pub fn fp8_role(cfg: &ErgoConfig, name: &str) -> crate::formats::native_attention::Fp8Role {
    use crate::formats::native_attention::Fp8Role;
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    if stem == HEAD {
        Fp8Role::padded("vocabulary head", true, 128)
    } else {
        Fp8Role::exact(
            if stem.contains(".attention.") {
                "attention projection"
            } else {
                "FFN projection"
            },
            split(cfg, stem).is_some(),
        )
    }
}

impl CoreInventory {
    pub fn from_checkpoint(cfg: &ErgoConfig, checkpoint: &Checkpoint) -> Result<Self> {
        let selected = |name: &str| {
            name.starts_with("output.")
                || name
                    .strip_prefix(PREFIX)
                    .and_then(|rest| rest.split_once('.'))
                    .is_some_and(|(layer, leaf)| {
                        layer.parse::<usize>().is_ok_and(|layer| layer < cfg.layers)
                            && !leaf.starts_with("feed_forward.experts.")
                    })
        };
        checkpoint.validate_fp8_roles("Ergo", |name| fp8_role(cfg, name))?;
        let projections = read_projections(checkpoint, &expected(cfg), selected, |stem| {
            split(cfg, stem).map(|split| CoreContract {
                family: "Ergo",
                widths: &[4, 6, 8],
                split,
                view_varying: true,
                padded_outputs: stem == HEAD,
            })
        })?;
        if let Some(head) = projections.get(HEAD) {
            ensure!(
                matches!(head.bits, 6 | 8),
                "Ergo {HEAD}: target head requires K6/K8 trellis or native BF16/FP8"
            );
        } else {
            ensure!(
                !["weight_packed", "trellis"]
                    .iter()
                    .any(|suffix| checkpoint.contains_tensor(&format!("{HEAD}.{suffix}"))),
                "Ergo {HEAD}: conflicting or unsupported selected target head storage"
            );
            let name = format!("{HEAD}.weight");
            let header = if let Some(meta) = checkpoint.header(&name) {
                meta.clone()
            } else {
                let shard = checkpoint
                    .weight_map
                    .get(&name)
                    .context("Ergo selected native head is not indexed")?;
                crate::read_safetensors_metadata(&checkpoint.snapshot.join(shard))?
                    .into_iter()
                    .find(|meta| meta.name == name)
                    .context("Ergo selected native head header is missing")?
            };
            ensure!(
                header.dtype == cuteafd_core::DType::Bf16
                    && header.shape == [cfg.vocab_size, cfg.hidden],
                "Ergo {HEAD}: selected native target head must be BF16 [{}, {}]",
                cfg.vocab_size,
                cfg.hidden
            );
        }
        let mut inventory = Self {
            projections,
            native: BTreeMap::new(),
        };
        for (name, shape) in expected(cfg) {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let converted = checkpoint.converts_to_fp8(&name);
            if (stem == HEAD && !converted) || !checkpoint.contains_tensor(&name) {
                continue;
            }
            let selected = checkpoint.projection(stem)?;
            let crate::plan::checkpoint::ProjectionStorage::Native {
                ref dtype,
                shape: ref actual,
            } = selected.storage
            else {
                continue;
            };
            ensure!(
                *actual == shape,
                "{stem}: native Ergo projection shape {actual:?}, expected {shape:?}"
            );
            ensure!(
                matches!(dtype, cuteafd_core::DType::Bf16 | cuteafd_core::DType::F8E4M3),
                "{stem}: native Ergo projection requires BF16 or block E4M3"
            );
            if *dtype == cuteafd_core::DType::F8E4M3 {
                if converted {
                    return Err(crate::formats::native_attention::UnsupportedFp8Conversion {
                        tensor: name.clone(),
                        found: "E4M3".into(),
                    }
                    .into());
                }
                crate::formats::native_attention::fp8_scale(&selected, stem)?;
            }
            let stored = if converted {
                fp8_role(cfg, &name).stored_shape([shape[0], shape[1]])?
            } else {
                [shape[0], shape[1]]
            };
            inventory.native.insert(
                stem.into(),
                NativeProjection {
                    shape: stored,
                    split: split(cfg, stem).context("Ergo projection split")?,
                    fp8: *dtype == cuteafd_core::DType::F8E4M3 || converted,
                },
            );
        }
        for layer in 0..cfg.layers {
            let root = format!("{PREFIX}{layer}");
            let mut groups: Vec<(&str, &[&str])> =
                vec![("attention", &["wqkv", "wo"])];
            if cfg.dense[layer] {
                groups.push(("feed_forward", &["up", "down"]));
            } else {
                groups.push(("feed_forward", &["shared_up_proj", "shared_down_proj"]));
            }
            for (module, leaves) in groups {
                let present = leaves
                    .iter()
                    .filter(|leaf| inventory.projections.contains_key(&format!("{root}.{module}.{leaf}")))
                    .count();
                let mixed_complete = leaves.iter().all(|leaf| {
                    let stem = format!("{root}.{module}.{leaf}");
                    inventory.projections.contains_key(&stem) || inventory.native.contains_key(&stem)
                });
                ensure!(
                    present == 0 || present == leaves.len() || mixed_complete,
                    "{root}.{module}: incomplete native Ergo operator group"
                );
            }
        }
        Ok(inventory)
    }

    pub fn get_weight(&self, name: &str) -> Option<&CoreProjection> {
        self.projections.get(name.strip_suffix(".weight").unwrap_or(name))
    }

    pub fn head_outputs(&self, cfg: &ErgoConfig) -> usize {
        self.get_weight(HEAD)
            .map(|head| head.stored_outputs)
            .or_else(|| self.native.get(HEAD).map(|head| head.shape[0]))
            .unwrap_or(cfg.vocab_size)
    }

    pub fn complete(&self, cfg: &ErgoConfig) -> bool {
        (0..cfg.layers).all(|layer| {
            let ffn = if cfg.dense[layer] {
                "feed_forward.up"
            } else {
                "feed_forward.shared_up_proj"
            };
            ["attention.wqkv", ffn]
                .iter()
                .all(|leaf| self.projections.contains_key(&format!("{PREFIX}{layer}.{leaf}")))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{
        checkpoint::{CheckpointView, CoreView},
        testing,
    };

    #[test]
    fn shared_core_inventory_loads_official_and_all_mc_views() -> Result<()> {
        let config = testing::ergo_config();
        let cfg = ErgoConfig::from_hf(&config)?;
        let shapes = expected(&cfg);
        let native_tensors: Vec<_> = shapes
            .iter()
            .map(|(name, shape)| testing::t(name, "BF16", shape))
            .collect();

        // Native BF16 original
        let orig_dir = tempfile::tempdir()?;
        testing::write_snapshot(orig_dir.path(), &config, &native_tensors, None);
        let orig = CoreInventory::from_checkpoint(&cfg, &Checkpoint::open(orig_dir.path())?)?;
        assert!(!orig.complete(&cfg));
        assert!(orig.native.contains_key("layers.1.feed_forward.shared_up_proj"));
        assert!(orig.native.contains_key("layers.1.feed_forward.shared_down_proj"));

        // MC views: fp8-compact (bare-stem shared projections + .weight core), plus K8/K6 MUL1 EXL3
        let fp8_dir = tempfile::tempdir()?;
        let selected: BTreeMap<String, Vec<usize>> = shapes.clone();
        testing::write_mc_snapshot(fp8_dir.path(), &config, &native_tensors, &selected);
        let fp8_cp = Checkpoint::open_view(&CheckpointView::select(fp8_dir.path(), CoreView::Fp8Compact)?)?;
        let fp8_inv = CoreInventory::from_checkpoint(&cfg, &fp8_cp)?;
        assert!(fp8_inv.native["layers.1.feed_forward.shared_up_proj"].fp8);
        assert!(fp8_inv.native["layers.0.attention.wqkv"].fp8);
        assert!(fp8_inv.native["output"].fp8);

        for bits in [6, 8] {
            let exl3_dir = tempfile::tempdir()?;
            let mut tensors = Vec::new();
            for (name, shape) in &shapes {
                let stem = name.strip_suffix(".weight").unwrap_or(name);
                tensors.extend(testing::exl3_mul1(stem, shape[0], shape[1], bits));
            }
            let mut exl3_cfg = config.clone();
            exl3_cfg["quantization_config"] = serde_json::json!({
                "quant_method": "exl3",
                "codebook": "mul1",
                "core_bits": bits,
                "head_bits": bits,
            });
            testing::write_snapshot(exl3_dir.path(), &exl3_cfg, &tensors, None);
            let inv = CoreInventory::from_checkpoint(&cfg, &Checkpoint::open(exl3_dir.path())?)?;
            assert!(inv.complete(&cfg));
            assert_eq!(inv.get_weight(HEAD).unwrap().bits, bits);
            assert_eq!(inv.get_weight("layers.1.feed_forward.shared_up_proj").unwrap().bits, bits);
        }
        Ok(())
    }
}
