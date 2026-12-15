//! Header-native Ergo dense-core inventory covering BF16 official checkpoints
//! as well as EXL3-MC core views (`original`, `k8-compact`, `k6-compact`,
//! `fp8-compact`). Shared expert weights keep bare stems (`shared_up_proj`,
//! `shared_down_proj`) in native/FP8 views and EXL3 suffixes in compact trellis views.
use super::config::ErgoConfig;
use cuteafd_loader_placement::{formats::trellis_core::read_projections, formats::trellis_core::CoreContract};
use cuteafd_loader_placement::plan::Checkpoint;
pub use cuteafd_loader_placement::{formats::native_attention::NativeLayout, formats::native_attention::NativeProjection};
pub use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub const PREFIX: &str = "layers.";
pub const HEAD: &str = "output";

/// Official native Ergo checkpoints (`Amazon-FMR/Ergo` and `CORE_VIEW=original` /
/// `fp8-compact`) store `gate_kernel`, `shared_up_proj`, and `shared_down_proj`
/// in input-major `[in, out]` order rather than canonical `[out, in]`.
pub fn source_input_major(stem: &str) -> bool {
    let stem = stem.strip_suffix(".weight").unwrap_or(stem);
    stem.strip_prefix(PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, leaf)| {
            matches!(
                leaf,
                "feed_forward.gate_kernel"
                    | "feed_forward.shared_up_proj"
                    | "feed_forward.shared_down_proj"
            )
        })
}

/// Expected checkpoint matrix shape for a native tensor from canonical `[out, in]`.
pub fn checkpoint_shape(name: &str, canonical_out_in: [usize; 2]) -> Vec<usize> {
    if source_input_major(name) {
        vec![canonical_out_in[1], canonical_out_in[0]]
    } else {
        vec![canonical_out_in[0], canonical_out_in[1]]
    }
}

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
    /// Native projection stems whose checkpoint safetensors matrix is stored in
    /// input-major `[in, out]` order and must be transposed when mounted/sharded.
    pub input_major: std::collections::BTreeSet<String>,
}

pub fn fp8_role(cfg: &ErgoConfig, name: &str) -> cuteafd_loader_placement::formats::native_attention::Fp8Role {
    use cuteafd_loader_placement::formats::native_attention::Fp8Role;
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
            split(cfg, stem).map(|split| CoreContract { wide_inputs: false,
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
            let trellis_name = format!("{HEAD}.trellis");
            let trellis_missing = checkpoint
                .weight_map
                .get(&trellis_name)
                .is_some_and(|shard| {
                    checkpoint.missing_shards.iter().any(|s| s == shard)
                        || !checkpoint.snapshot.join(shard).is_file()
                });
            ensure!(
                !checkpoint.contains_tensor(&format!("{HEAD}.weight_packed"))
                    && (trellis_missing || !checkpoint.contains_tensor(&trellis_name)),
                "Ergo {HEAD}: conflicting or unsupported selected target head storage"
            );
            let name = format!("{HEAD}.weight");
            let header = if let Some(meta) = checkpoint.header(&name) {
                Some(meta.clone())
            } else if let Some(shard) = checkpoint.weight_map.get(&name) {
                let path = checkpoint.snapshot.join(shard);
                if !checkpoint.missing_shards.iter().any(|s| s == shard) && path.is_file() {
                    Some(
                        cuteafd_loader_io::read_safetensors_metadata(&path)?
                            .into_iter()
                            .find(|meta| meta.name == name)
                            .context("Ergo selected native head header is missing")?,
                    )
                } else {
                    None
                }
            } else if let Some(trellis_shard) = checkpoint.weight_map.get(&format!("{HEAD}.trellis")) {
                ensure!(
                    checkpoint.missing_shards.iter().any(|shard| shard == trellis_shard)
                        || !checkpoint.snapshot.join(trellis_shard).is_file(),
                    "Ergo {HEAD}: quantized target head shard {trellis_shard} lacks readable headers"
                );
                None
            } else {
                anyhow::bail!("Ergo selected native head is not indexed");
            };
            if let Some(header) = header {
                let padded_vocab = fp8_role(cfg, &name)
                    .stored_shape([cfg.vocab_size, cfg.hidden])?[0];
                let valid_bf16 = header.dtype == cuteafd_core::DType::Bf16
                    && header.shape == [cfg.vocab_size, cfg.hidden];
                let valid_fp8 = header.dtype == cuteafd_core::DType::F8E4M3
                    && (header.shape == [cfg.vocab_size, cfg.hidden]
                        || header.shape == [padded_vocab, cfg.hidden]);
                ensure!(
                    valid_bf16 || valid_fp8,
                    "Ergo {HEAD}: selected native target head must be BF16 [{0}, {1}] or E4M3 [{0}, {1}] / [{padded_vocab}, {1}], found {2:?} {3:?}",
                    cfg.vocab_size,
                    cfg.hidden,
                    header.dtype,
                    header.shape
                );
            }
        }
        let mut inventory = Self {
            projections,
            native: BTreeMap::new(),
            input_major: std::collections::BTreeSet::new(),
        };
        for (name, shape) in expected(cfg) {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let converted = checkpoint.converts_to_fp8(&name);
            if !checkpoint.contains_tensor(&name) || !checkpoint.has_header(&name) {
                continue;
            }
            let selected = checkpoint.projection(stem)?;
            let cuteafd_loader_placement::plan::checkpoint::ProjectionStorage::Native {
                ref dtype,
                shape: ref actual,
            } = selected.storage
            else {
                continue;
            };
            if stem == HEAD && !converted && *dtype != cuteafd_core::DType::F8E4M3 {
                continue;
            }
            let input_major = source_input_major(stem);
            let padded_head = if stem == HEAD {
                Some(fp8_role(cfg, &name).stored_shape([shape[0], shape[1]])?.to_vec())
            } else {
                None
            };
            let expected_source = checkpoint_shape(stem, [shape[0], shape[1]]);
            let valid_shape = *actual == expected_source
                || (*dtype == cuteafd_core::DType::F8E4M3
                    && padded_head.as_ref().is_some_and(|padded| actual == padded));
            ensure!(
                valid_shape,
                "{stem}: native Ergo projection shape {actual:?}, expected {expected_source:?}"
            );
            ensure!(
                matches!(dtype, cuteafd_core::DType::Bf16 | cuteafd_core::DType::F8E4M3),
                "{stem}: native Ergo projection requires BF16 or block E4M3"
            );
            if *dtype == cuteafd_core::DType::F8E4M3 {
                if converted {
                    return Err(cuteafd_loader_placement::formats::native_attention::UnsupportedFp8Conversion {
                        tensor: name.clone(),
                        found: "E4M3".into(),
                    }
                    .into());
                }
                cuteafd_loader_placement::formats::native_attention::fp8_scale(&selected, stem)?;
            }
            let stored = if converted || (*dtype == cuteafd_core::DType::F8E4M3 && stem == HEAD) {
                fp8_role(cfg, &name).stored_shape([shape[0], shape[1]])?
            } else {
                [shape[0], shape[1]]
            };
            if input_major {
                inventory.input_major.insert(stem.into());
            }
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
                let missing_in_absent_shard = leaves.iter().any(|leaf| {
                    let stem = format!("{root}.{module}.{leaf}");
                    [format!("{stem}.trellis"), format!("{stem}.weight"), stem]
                        .into_iter()
                        .filter_map(|tensor| checkpoint.weight_map.get(&tensor))
                        .any(|shard| {
                            checkpoint.missing_shards.contains(shard)
                                || !checkpoint.snapshot.join(shard).is_file()
                        })
                });
                if !missing_in_absent_shard {
                    ensure!(
                        present == 0 || present == leaves.len() || mixed_complete,
                        "{root}.{module}: incomplete native Ergo operator group"
                    );
                }
            }
        }
        Ok(inventory)
    }

    pub fn get_weight(&self, name: &str) -> Option<&CoreProjection> {
        self.projections.get(name.strip_suffix(".weight").unwrap_or(name))
    }

    pub fn is_source_input_major(&self, stem: &str) -> bool {
        self.input_major.contains(stem)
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
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use crate::plan::testing;

    #[test]
    fn shared_core_inventory_loads_official_and_all_mc_views() -> Result<()> {
        let config = testing::ergo_config();
        let cfg = ErgoConfig::from_hf(&config)?;
        let shapes = expected(&cfg);
        let native_tensors: Vec<_> = shapes
            .iter()
            .map(|(name, shape)| {
                testing::t(name, "BF16", &checkpoint_shape(name, [shape[0], shape[1]]))
            })
            .collect();

        // Native BF16 original
        let orig_dir = tempfile::tempdir()?;
        testing::write_snapshot(orig_dir.path(), &config, &native_tensors, None);
        let orig = CoreInventory::from_checkpoint(&cfg, &Checkpoint::open(orig_dir.path())?)?;
        assert!(!orig.complete(&cfg));
        assert!(orig.native.contains_key("layers.1.feed_forward.shared_up_proj"));
        assert!(orig.native.contains_key("layers.1.feed_forward.shared_down_proj"));
        assert!(orig.is_source_input_major("layers.1.feed_forward.shared_up_proj"));
        assert!(orig.is_source_input_major("layers.1.feed_forward.shared_down_proj"));
        assert!(!orig.is_source_input_major("layers.1.attention.wqkv"));

        // Non-square shared FFN orientation: native BF16 & fp8-compact take [in, out]
        // while K6/K8 EXL3 trellis take canonical [out, in].
        let mut nonsq_cfg_val = config.clone();
        nonsq_cfg_val["num_hidden_layers"] = 2.into();
        nonsq_cfg_val["layer_types"] = serde_json::json!(["sliding_attention", "sliding_attention"]);
        nonsq_cfg_val["mlp_layer_types"] = serde_json::json!(["dense", "sparse"]);
        nonsq_cfg_val["hidden_size"] = 128.into();
        nonsq_cfg_val["num_attention_heads"] = 2.into();
        nonsq_cfg_val["num_key_value_heads"] = 2.into();
        nonsq_cfg_val["first_dense_intermediate_size"] = 256.into();
        nonsq_cfg_val["moe_intermediate_size"] = 128.into();
        nonsq_cfg_val["intermediate_size"] = 128.into();
        nonsq_cfg_val["shared_intermediate_size"] = 256.into();
        nonsq_cfg_val["vocab_size"] = 256.into();
        let nonsq_cfg = ErgoConfig::from_hf(&nonsq_cfg_val)?;
        let nonsq_shapes = expected(&nonsq_cfg);
        let nonsq_native: Vec<_> = nonsq_shapes
            .iter()
            .map(|(name, shape)| {
                testing::t(name, "BF16", &checkpoint_shape(name, [shape[0], shape[1]]))
            })
            .collect();
        let nonsq_selected: BTreeMap<String, Vec<usize>> = nonsq_shapes
            .iter()
            .map(|(name, shape)| (name.clone(), checkpoint_shape(name, [shape[0], shape[1]])))
            .collect();
        let nonsq_dir = tempfile::tempdir()?;
        testing::write_mc_snapshot(nonsq_dir.path(), &nonsq_cfg_val, &nonsq_native, &nonsq_selected);
        let nonsq_fp8 = Checkpoint::open_view(&CheckpointView::select(nonsq_dir.path(), CoreView::Fp8Compact)?)?;
        let nonsq_inv = CoreInventory::from_checkpoint(&nonsq_cfg, &nonsq_fp8)?;
        assert_eq!(
            nonsq_inv.native["layers.1.feed_forward.shared_up_proj"].shape,
            [256, 128]
        );
        assert_eq!(
            nonsq_inv.native["layers.1.feed_forward.shared_down_proj"].shape,
            [128, 256]
        );
        assert!(nonsq_inv.is_source_input_major("layers.1.feed_forward.shared_up_proj"));
        assert!(nonsq_inv.is_source_input_major("layers.1.feed_forward.shared_down_proj"));

        // Native F8E4M3 target head (unconverted) must validate block-128 F32 scale and enter CoreInventory::native.
        let e4m3_head_tensors: Vec<_> = nonsq_shapes
            .iter()
            .flat_map(|(name, shape)| {
                if name == "output.weight" {
                    vec![
                        testing::t(name, "F8_E4M3", shape),
                        testing::t("output.weight_scale_inv", "F32", &[shape[0] / 128, shape[1] / 128]),
                    ]
                } else {
                    vec![testing::t(
                        name,
                        "BF16",
                        &checkpoint_shape(name, [shape[0], shape[1]]),
                    )]
                }
            })
            .collect();
        let e4m3_dir = tempfile::tempdir()?;
        testing::write_snapshot(e4m3_dir.path(), &nonsq_cfg_val, &e4m3_head_tensors, None);
        let e4m3_inv = CoreInventory::from_checkpoint(&nonsq_cfg, &Checkpoint::open(e4m3_dir.path())?)?;
        assert!(e4m3_inv.native[HEAD].fp8);
        assert_eq!(e4m3_inv.native[HEAD].shape, [256, 128]);
        assert_eq!(e4m3_inv.head_outputs(&nonsq_cfg), 256);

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
