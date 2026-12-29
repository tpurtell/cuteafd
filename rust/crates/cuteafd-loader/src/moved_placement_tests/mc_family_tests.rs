#[cfg(test)]
mod family_tests {
    use super::*;
    use anyhow::Context;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;
    use std::path::Path;
    fn fixture() -> std::path::PathBuf {
        cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../../scripts/tests/fixtures/mc-v1")
    }

    pub(super) fn copy_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(fixture()).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dir.path().join(entry.file_name())).unwrap();
        }
        dir
    }

    use crate::plan::testing;
    use cuteafd_loader_placement::{plan::Checkpoint, plan::checkpoint::CheckpointView};

    #[test]
    fn mc_native_classification_follows_family_capability_without_role_payloads() -> Result<()> {
        use cuteafd_loader_placement::plan::testing::t;
        use cuteafd_loader_plan::plan::family;
        for (architecture, model_type, eager) in [
            ("GlmMoeDsaForCausalLM", "glm_moe_dsa", true),
            ("Glm5NextForConditionalGeneration", "glm5_next", true),
            ("MuseSparkForConditionalGeneration", "muse_spark", true),
            ("ErgoForCausalLM", "ergo", true),
            ("Step5ForConditionalGeneration", "step5", false),
        ] {
            let dir = tempfile::tempdir()?;
            let config = serde_json::json!({"model_type":model_type,"architectures":[architecture]});
            let core = "model.language_model.layers.0.self_attn.k_proj.weight";
            let expert = "model.layers.0.mlp.experts.0.gate_proj.weight";
            let shapes = BTreeMap::from([(core.to_owned(), vec![128, 128])]);
            testing::write_mc_snapshot(dir.path(), &config,
                &[t(core, "BF16", &[128,128]), t(expert, "BF16", &[128,128])], &shapes);
            for mode in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact] {
                let selected = CheckpointView::select(dir.path(), mode)?;
                let inventory = Checkpoint::inventory_view(&selected)?;
                assert_eq!(crate::plan::family_registry::detect(&inventory).unwrap().eager_native_core_headers(), eager);
                assert!(inventory.tensors.is_empty(), "{model_type}: classification is not payload");
                let worker = Checkpoint::open_view_for_role(&selected, "experts", |name| name == expert)?;
                assert_eq!(worker.tensors.len(), 1);
                assert_eq!(worker.tensors[0].meta.name, expert);
                assert_eq!(worker.header(core).is_some(), eager && mode == CoreView::Original,
                    "{model_type}/{mode}: keep only selected native classification headers");
                assert_eq!(worker.shard_bytes, std::fs::metadata(dir.path().join("shared-and-core.safetensors"))?.len());
            }
        }
        Ok(())
    }

    #[test]
    fn kimi_original_k6_k8_reuse_native_and_width_specific_layouts() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiK3Config, families::kimi_k3::core::CoreInventory};
        let dir = tempfile::tempdir()?;
        let config = testing::kimi_k3_config();
        let tensors = testing::kimi_k3_tensors(false);
        let shapes = tensors.iter().filter(|(n, ..)| n.strip_suffix(".weight")
            .is_some_and(|s| cuteafd_loader_kimi_k3::families::kimi_k3::core::split(s).is_some()))
            .map(|(n, _, s)| (n.clone(), s.clone())).collect();
        testing::write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
        for (view, bits) in [(CoreView::Original, 16), (CoreView::K6Compact, 6), (CoreView::K8Compact, 8)] {
            let selected = CheckpointView::select(dir.path(), view)?;
            let checkpoint = Checkpoint::open_view(&selected)?;
            let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
            let expected = tensors.iter().map(|(n, _, s)| (n.clone(), s.clone())).collect();
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint, &expected)?;
            if bits == 16 {
                assert!(core.projections.is_empty() && core.native.is_empty(), "all-native uses ordinary BF16 path");
            } else {
                assert!(!core.projections.is_empty());
                assert!(core.projections.values().all(|p| p.bits == bits));
            }
            cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::LayerLayout::pair_with_core(&cfg, 1,
                cuteafd_loader_placement::placement::LayerMode::HeadSplit, &core)?;
            let role = Checkpoint::open_view_for_role(&selected, "experts", |n| n.contains(".experts."))?;
            assert!(role.tensors.iter().all(|t| t.meta.name.contains(".experts.")));
        }
        let fp8 = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        let cfg = KimiK3Config::from_hf(&fp8.config)?;
        let expected = tensors.iter().map(|(name, _, shape)| (name.clone(), shape.clone())).collect();
        let core = CoreInventory::from_checkpoint(&cfg, &fp8, &expected)?;
        assert!(core.projections.is_empty() && core.native.len() == shapes.len());
        assert!(core.native.values().all(|p| p.fp8));
        Ok(())
    }

    #[test]
    fn k31_views_preserve_native_indexer_and_charge_selected_core() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::config::tests::k31_config, families::kimi_k3::config::KimiK3Config, families::kimi_k3::core::CoreInventory, families::kimi_k3::weight_layout::LayerLayout};
        let dir = tempfile::tempdir()?;
        let config = k31_config();
        let cfg = KimiK3Config::from_hf(&config)?;
        let mut tensors = testing::kimi_k3_tensors(false);
        for (layer, kind) in cfg.attention.iter().enumerate() {
            if *kind != cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla { continue; }
            let root = format!("language_model.model.layers.{layer}.self_attn.indexer");
            for (leaf, shape) in [("wq_b.weight", vec![4096,1536]), ("wk.weight", vec![128,7168]),
                ("weights_proj.weight", vec![32,7168]), ("k_norm.weight", vec![128]), ("k_norm.bias", vec![128])] {
                tensors.push(testing::t(format!("{root}.{leaf}"), "BF16", &shape));
            }
        }
        let shapes = tensors.iter().filter(|(n, ..)| n.strip_suffix(".weight")
            .is_some_and(|s| cuteafd_loader_kimi_k3::families::kimi_k3::core::split(s).is_some()))
            .map(|(n, _, s)| (n.clone(), s.clone())).collect();
        testing::write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
        let mut bytes = Vec::new();
        let mut identities = std::collections::BTreeSet::new();
        for (view, bits) in [(CoreView::Original, 16), (CoreView::K8Compact, 8), (CoreView::K6Compact, 6)] {
            let selected = CheckpointView::select(dir.path(), view)?;
            identities.insert(selected.fingerprint().to_owned());
            let checkpoint = Checkpoint::open_view(&selected)?;
            let expected = tensors.iter().map(|(n, _, s)| (n.clone(), s.clone())).collect();
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint, &expected)?;
            if bits == 16 { assert!(core.projections.is_empty() && core.native.is_empty()); }
            else { assert!(!core.projections.is_empty() && core.projections.values().all(|p| p.bits == bits)); }
            let index: Vec<_> = checkpoint.tensors.iter().filter(|t| t.meta.name.contains(".indexer.")).collect();
            assert_eq!(index.len(), 24*5);
            assert!(index.iter().all(|t| t.meta.dtype == cuteafd_core::DType::Bf16));
            let layouts = LayerLayout::pair_with_core(&cfg, 3, cuteafd_loader_placement::placement::LayerMode::ContextSplit, &core)?;
            bytes.push(layouts.iter().map(|l| l.bytes()).collect::<Result<Vec<_>>>()?.iter().sum::<usize>());
        }
        assert_eq!(identities.len(), 3);
        assert!(bytes[0] > bytes[1] && bytes[1] > bytes[2], "{bytes:?}");
        let fp8 = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        let expected = tensors.iter().map(|(name, _, shape)| (name.clone(), shape.clone())).collect();
        let core = CoreInventory::from_checkpoint(&cfg, &fp8, &expected)?;
        let layouts = LayerLayout::pair_with_core(&cfg, 3, cuteafd_loader_placement::placement::LayerMode::ContextSplit, &core)?;
        let fp8_bytes = layouts.iter().map(|layout| layout.bytes()).collect::<Result<Vec<_>>>()?.into_iter().sum::<usize>();
        assert!(bytes[0] > fp8_bytes);
        for layout in layouts {
            assert_eq!(layout.native["mla.kv_a"].shape, [640, cfg.hidden]);
            assert!(layout.operands.contains_key("mla.indexer.kw"));
            assert!(!layout.native.contains_key("mla.indexer.kw"));
        }
        let plain = tempfile::tempdir()?;
        testing::write_snapshot(plain.path(), &config, &tensors, None);
        assert!(CheckpointView::select(plain.path(), CoreView::Fp8Compact).unwrap_err().to_string()
            .contains("requires cuteafd-mc.json"));
        assert!(CheckpointView::select(plain.path(), CoreView::K8Compact).is_err());
        Ok(())
    }

    #[test]
    fn muse_original_k6_k8_admit_distinct_exact_core_bytes() -> Result<()> {
        use cuteafd_loader_muse_spark::{families::muse_spark::config::MuseSparkConfig, families::muse_spark::core::CoreInventory, families::muse_spark::weight_layout::LayerLayout};
        let dir = tempfile::tempdir()?;
        let mut config = testing::muse_spark_config();
        config.as_object_mut().unwrap().remove("audio_config");
        config.as_object_mut().unwrap().remove("vision_config");
        let cfg = MuseSparkConfig::from_hf(&config)?;
        let (tensors, _) = testing::muse_spark_tensors(&[]);
        let shapes = cuteafd_loader_muse_spark::families::muse_spark::core::expected(&cfg);
        testing::write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
        let mut bytes = Vec::new();
        for (view, bits) in [(CoreView::Original, 16), (CoreView::K6Compact, 6), (CoreView::K8Compact, 8)] {
            let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), view)?)?;
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            assert!(core.projections.values().all(|p| p.bits == bits));
            if bits == 16 {
                assert!(core.projections.is_empty());
                assert!(!core.native.is_empty());
                assert!(core.native.values().all(|weight| !weight.fp8));
            }
            for ranks in [1, 2] {
                for layer in LayerLayout::ranks(&cfg, 0, ranks, &core)? {
                    for bridge in ["moe.pre_expert", "moe.post_expert"] {
                        assert!(layer.core.contains_key(bridge) || layer.native.contains_key(bridge),
                            "{view}: every bridge must have a bound trellis or native executor");
                        assert!(!layer.operands.contains_key(bridge), "no unbound plain bridge fallback");
                    }
                }
            }
            let pair = LayerLayout::ranks(&cfg, 0, 2, &core)?;
            bytes.push(pair.iter().map(|l| l.operands.values().sum::<usize>()
                + l.core.values().map(|c| c.bytes).sum::<usize>()
                + l.native.values().map(|n| n.bytes().unwrap() as usize).sum::<usize>()).sum::<usize>());
        }
        let selected = CheckpointView::select(dir.path(), CoreView::Original)?;
        let inventory = Checkpoint::inventory_view(&selected)?;
        let full = Checkpoint::open_view(&selected)?;
        let role = cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: 4 };
        assert_eq!(crate::plan::files::required_tensors(&inventory, role)?,
            crate::plan::files::required_tensors(&full, role)?);
        let worker = crate::plan::files::open_role_view(&selected, role)?;
        assert!(worker.tensors.iter().all(|t| t.meta.name.contains(".experts.")));
        let worker_core = CoreInventory::from_checkpoint(&cfg, &worker)?;
        assert_eq!(worker_core.native, CoreInventory::from_checkpoint(&cfg, &full)?.native);
        let name = format!("{}0.self_attn.k_proj.weight", cuteafd_loader_muse_spark::families::muse_spark::core::PREFIX);
        assert!(worker.header(&name).is_some());
        assert!(!worker.tensors.iter().any(|t| t.meta.name == name));
        assert!(bytes[0] > bytes[2] && bytes[2] > bytes[1]);
        let fp8 = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        let converted = CoreInventory::from_checkpoint(&cfg, &fp8)?;
        assert_eq!(converted.native.len(), shapes.len());
        assert!(converted.native.values().all(|p| p.fp8));
        assert_eq!(converted.head_outputs(&cfg), cfg.vocab_size.next_multiple_of(128));
        let global = cuteafd_loader_muse_spark::families::muse_spark::weight_layout::GlobalLayout::new(&cfg, &converted)?;
        assert_eq!(global.head_bf16, 0);
        assert!(global.head.is_none());
        assert_eq!(global.head_native.as_ref().unwrap().shape, [202112, 8192]);
        let admitted = cuteafd_loader_muse_spark::families::muse_spark::weight_layout::projections(&cfg, &converted, 2, 2752)?;
        assert!(admitted[0].native_head.is_none());
        assert!(admitted[1].native_head.is_some());
        assert!(admitted[1].native_programs.programs.iter().any(|n| n == "native_attention_n202112_k8192_m64_f32"));
        assert!(admitted.iter().all(|rank| rank.native_programs.programs.iter()
            .all(|name| !name.contains("n202112_k8192_m4096"))));
        for rank in 0..2 {
            let layers = (0..cfg.layers).map(|layer| LayerLayout::ranks(&cfg, layer, 2, &converted)
                .map(|v| v[rank].clone())).collect::<Result<Vec<_>>>()?;
            let arena = cuteafd_loader_muse_spark::families::muse_spark::weight_layout::coordinator_arena(rank, 2, &global,
                &layers.iter().collect::<Vec<_>>())?;
            assert!(arena.view("global.head").is_none());
            if rank == 1 {
                assert_eq!(arena.view("lm_head.values").unwrap().bytes(), 202112 * 8192);
                assert_eq!(arena.view("lm_head.scales").unwrap().bytes(), 1579 * 64 * 4);
            } else { assert!(arena.view("lm_head.values").is_none()); }
            assert_eq!(arena.bytes(), arena.payload_bytes() + arena.padding_bytes());
        }
        Ok(())
    }

    #[test]
    fn flash_original_k6_k8_keep_native_fallback_and_exact_widths() -> Result<()> {
        use cuteafd_loader_glm5_flash::{families::glm5_flash::GlmNextConfig, families::glm5_flash::core::CoreInventory};
        let dir = tempfile::tempdir()?;
        let mut config = testing::glm5_flash_config(2);
        config["text_config"]["vocab_size"] = 128.into();
        let cfg = GlmNextConfig::from_hf(&config)?;
        let tensors = testing::glm5_flash_tensors(&config);
        let shapes = cuteafd_loader_glm5_flash::families::glm5_flash::core::expected(&cfg);
        testing::write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
        for (view, bits) in [(CoreView::Original, 16), (CoreView::K6Compact, 6), (CoreView::K8Compact, 8)] {
            let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), view)?)?;
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            if bits == 16 {
                assert!(core.projections.is_empty());
                assert!(!core.native.is_empty());
                assert!(core.native.values().all(|weight| !weight.fp8));
            }
            else { assert!(core.projections.values().all(|p| p.bits == bits)); }
            for layer in 0..cfg.layers { core.layer_weights(&cfg, layer, 2, None)?; }
        }
        let selected = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
        let checkpoint = Checkpoint::open_view(&selected)?;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert!(core.projections.is_empty());
        assert_eq!(core.native.len(), shapes.len());
        assert!(core.native.iter().all(|(stem, weight)| weight.fp8 && selected.converts_to_fp8(&format!("{stem}.weight"))));
        let arenas = cuteafd_loader_glm5_flash::families::glm5_flash::weight_layout::target(&checkpoint, &cfg,
            &vec![cuteafd_loader_placement::placement::LayerMode::HeadSplit; cfg.layers], 2, false, false,
            cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfHeadFormat::Bf16, None)?;
        for (rank, arena) in arenas.iter().enumerate() {
            for layer in 0..cfg.layers {
                for layout in core.layer_native(&cfg, layer, 2, None)?[rank].values() {
                    let [n, k] = layout.shape;
                    assert_eq!(arena.view(&format!("{}.payload", layout.stem)).unwrap().bytes(), n*k);
                    assert_eq!(arena.view(&format!("{}.scales", layout.stem)).unwrap().bytes(), n/128*(k/128)*4);
                    assert!(arena.view(&format!("{}.weight", layout.stem)).is_none());
                }
            }
            assert_eq!(arena.bytes(), arena.payload_bytes() + arena.padding_bytes());
        }
        let [n, k] = core.native["lm_head"].shape;
        assert_eq!(arenas[0].view("lm_head.payload").unwrap().bytes(), n*k);
        assert_eq!(arenas[0].view("lm_head.scales").unwrap().bytes(), (n/128*(k/128)*4).max(256));
        assert!(arenas.iter().all(|arena| arena.view("lm_head.weight").is_none()));

        // Selecting only one member stages its BF16 siblings without converting them.
        let subset = std::collections::BTreeMap::from([(
            "model.language_model.layers.0.self_attn.q_proj.weight".to_owned(),
            shapes["model.language_model.layers.0.self_attn.q_proj.weight"].clone())]);
        let siblings = tensors.iter().filter_map(|(name, dtype, shape)| {
            if let Some(shape) = shapes.get(name) { return Some((name.clone(), "BF16", shape.clone())); }
            let core_scale = name.strip_suffix(".weight_scale_inv")
                .is_some_and(|stem| shapes.contains_key(&format!("{stem}.weight")));
            (!core_scale).then(|| (name.clone(), *dtype, shape.clone()))
        }).collect::<Vec<_>>();
        testing::write_mc_snapshot(dir.path(), &config, &siblings, &subset);
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert_eq!(core.native.values().filter(|weight| weight.fp8).count(), 1);
        assert!(core.native["model.language_model.layers.0.self_attn.q_proj"].fp8);
        assert!(!core.native["model.language_model.layers.0.self_attn.k_proj"].fp8);
        Ok(())
    }

    #[test]
    fn engram_fp8_and_exl3_codebook_validate_and_expose_on_all_views() -> Result<()> {
        let dir = copy_fixture();
        // Add a shared BF16 engram entry into every variant index and recompute shared digest & fingerprints.
        let bf16_tensor = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
        // Any shard name: the loader finds the table through the index (packed layout).
        let bf16_shard = "tables-00001-of-00004.safetensors";
        let fp8_part_tensor = "model.layers.1.engram_layer.multi_head_embedding.embedding.strided_00000";
        let fp8_part_file = "engram-fp8-layer-01-part-00000.safetensors";
        let manifest_path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let mut shared_digest = String::new();
        for variant in manifest["variants"].as_array_mut().unwrap() {
            let idx_name = variant["index"].as_str().unwrap().to_owned();
            let idx_path = dir.path().join(&idx_name);
            let mut idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
            idx["weight_map"][bf16_tensor] = bf16_shard.into();
            let idx_bytes = serde_json::to_vec(&idx)?;
            std::fs::write(&idx_path, &idx_bytes)?;
            let digest = format!("{:x}", Sha256::digest(&idx_bytes));
            variant["metadata_sha256"][&idx_name] = digest.into();
            let core: BTreeSet<String> = variant["core_tensors"].as_array().unwrap()
                .iter().map(|v| v.as_str().unwrap().to_owned()).collect();
            let mut map: BTreeMap<String, String> = BTreeMap::new();
            for (k, v) in idx["weight_map"].as_object().unwrap() {
                map.insert(k.clone(), v.as_str().unwrap().to_owned());
            }
            let mut h = Sha256::new();
            for (k, v) in &map {
                if !core.contains(k) { h.update(format!("{k}\0{v}\n")); }
            }
            shared_digest = format!("{:x}", h.finalize());
            let mut fp = Sha256::new();
            fp.update(format!("cuteafd-mc-view-v1\0{}\0{shared_digest}\0", variant["name"].as_str().unwrap()));
            let mut metas: BTreeMap<String, String> = BTreeMap::new();
            for (k, v) in variant["metadata_sha256"].as_object().unwrap() {
                metas.insert(k.clone(), v.as_str().unwrap().to_owned());
            }
            for (k, v) in metas { fp.update(format!("{k}\0{v}\n")); }
            variant["fingerprint"] = format!("{:x}", fp.finalize()).into();
        }
        manifest["shared_inventory_sha256"] = shared_digest.into();
        manifest["exl3_codebook"] = serde_json::json!({"name": "mul1", "multiplier": 0x83DC_D12Du64});
        let valid_engram = serde_json::json!({
            "layout": ENGRAM_FP8_LAYOUT,
            "row_bytes": ENGRAM_FP8_ROW_BYTES,
            "code_dtype": "F8_E4M3",
            "scale_dtype": "F32",
            "recipe": format!("{ENGRAM_FP8_RECIPE_PREFIX}{}", "a".repeat(40)),
            "layers": [{
                "tensor": bf16_tensor,
                "sha256": "b".repeat(64),
                "parts": [{
                    "tensor": fp8_part_tensor,
                    "file": fp8_part_file,
                    "rows": 164_994_380u64,
                    "sha256": "c".repeat(64)
                }]
            }]
        });
        manifest["engram_fp8"] = valid_engram.clone();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;

        for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let engram = view.engram_fp8().expect("engram_fp8 present");
            assert_eq!(engram.layers.len(), 1);
            assert_eq!(engram.layer(1).unwrap().total_rows()?, 164_994_380);
            assert_eq!(view.exl3_codebook().unwrap().name, "mul1");
            assert_eq!(view.exl3_codebook().unwrap().multiplier, 0x83DC_D12D);
        }

        // Malformed engram_fp8 variants must fail closed.
        for (mutator, expected) in [
            (Box::new(|e: &mut serde_json::Value| { e["row_bytes"] = 96.into(); }) as Box<dyn Fn(&mut serde_json::Value)>, "invalid FP8 Engram layout"),
            (Box::new(|e: &mut serde_json::Value| { e["recipe"] = "bad".into(); }), "invalid FP8 Engram recipe"),
            (Box::new(|e: &mut serde_json::Value| { e["layers"][0]["parts"][0]["file"] = "wrong.safetensors".into(); }), "invalid FP8 Engram part tensor or filename"),
            (Box::new(|e: &mut serde_json::Value| { e["layers"][0]["parts"][0]["rows"] = 0.into(); }), "invalid FP8 Engram part extent"),
        ] {
            let mut bad = manifest.clone();
            mutator(&mut bad["engram_fp8"]);
            std::fs::write(&manifest_path, serde_json::to_vec(&bad)?)?;
            let err = CheckpointView::select(dir.path(), CoreView::Original).unwrap_err();
            assert!(err.to_string().contains(expected), "{err:#}");
        }
        // Invalid codebook declaration fails closed.
        let mut bad_cb = manifest.clone();
        bad_cb["exl3_codebook"]["multiplier"] = 1.into();
        std::fs::write(&manifest_path, serde_json::to_vec(&bad_cb)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original).unwrap_err().to_string().contains("codebook"));
        Ok(())
    }

    fn reply_ref_entry() -> serde_json::Value {
        serde_json::json!({
            "schema": REPLY_REF_SCHEMA,
            "file": REPLY_REF_FILE,
            "sha256": "d".repeat(64),
            "source": {"repo": "example/source", "revision": "0123456789abcdef0123456789abcdef01234567"},
            "layers": [1, 2, 3],
            "experts": 4,
            "intermediate": 16,
            "dtype": "F32",
            "min_rows": 8,
            "calibration": {
                "dataset": {"repo_id": "wrldsuksgo2mars/agentic-quant-panel-v3",
                            "revision": "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99",
                            "sha256sums_sha256": "b".repeat(64)},
                "tokens": 1_797_832u64,
                "method": REPLY_REF_METHOD,
                "producer": {"commit": "e".repeat(40)}
            }
        })
    }

    /// Map one more shared tensor in every view index and rebind digests and fingerprints.
    fn add_shared_entry(dir: &Path, tensor: &str, shard: &str) -> Result<serde_json::Value> {
        let manifest_path = dir.join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let mut shared = String::new();
        for variant in manifest["variants"].as_array_mut().unwrap() {
            let index_name = variant["index"].as_str().unwrap().to_owned();
            let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(&index_name))?)?;
            index["weight_map"][tensor] = shard.into();
            let bytes = serde_json::to_vec(&index)?;
            std::fs::write(dir.join(&index_name), &bytes)?;
            variant["metadata_sha256"][&index_name] = format!("{:x}", Sha256::digest(&bytes)).into();
            let core: BTreeSet<&str> = variant["core_tensors"].as_array().unwrap().iter()
                .map(|v| v.as_str().unwrap()).collect();
            let mut hash = Sha256::new();
            let weights: BTreeMap<&str, &str> = index["weight_map"].as_object().unwrap().iter()
                .map(|(k, v)| (k.as_str(), v.as_str().unwrap())).collect();
            for (name, file) in weights {
                if !core.contains(name) { hash.update(format!("{name}\0{file}\n")); }
            }
            shared = format!("{:x}", hash.finalize());
            let metadata: BTreeMap<String, String> = variant["metadata_sha256"].as_object().unwrap().iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned())).collect();
            let view: CoreView = variant["name"].as_str().unwrap().parse()?;
            variant["fingerprint"] = variant_fingerprint(view, &shared, &metadata).into();
        }
        manifest["shared_inventory_sha256"] = shared.into();
        Ok(manifest)
    }

    #[test]
    fn reply_ref_validates_binds_to_source_and_exposes_on_all_views() -> Result<()> {
        let dir = copy_fixture();
        let manifest_path = dir.path().join(MC_MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        // Added to a published package as-is: no index, shared digest or view fingerprint changes.
        manifest["reply_ref"] = reply_ref_entry();
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let reply_ref = view.reply_ref().expect("reply_ref present");
            assert_eq!(reply_ref.layers, [1, 2, 3]);
            assert!(reply_ref.covers(2) && !reply_ref.covers(0));
            assert_eq!((reply_ref.experts, reply_ref.intermediate, reply_ref.min_rows), (4, 16, 8));
            assert_eq!(reply_ref.calibration.tokens, 1_797_832);
            assert_eq!(reply_ref.source.repo, "example/source");
        }
        assert_eq!(ReplyRef::tensor_names(7),
            ("model.layers.7.mlp.experts.reply_ref.down_input_mean".to_owned(),
             "model.layers.7.mlp.experts.reply_ref.rows".to_owned()));

        type Mutator = Box<dyn Fn(&mut serde_json::Value)>;
        let cases: Vec<(Mutator, &str)> = vec![
            (Box::new(|r| { r["schema"] = "cuteafd-reply-ref-v2".into(); }), "unsupported reply_ref schema"),
            (Box::new(|r| { r["file"] = "reply-ref.safetensors".into(); }), "noncanonical reply_ref file"),
            (Box::new(|r| { r["sha256"] = "D".repeat(64).into(); }), "invalid reply_ref SHA256"),
            (Box::new(|r| { r["source"]["revision"] = "f".repeat(40).into(); }), "different source checkpoint"),
            (Box::new(|r| { r["layers"] = serde_json::json!([2, 1]); }), "sorted, unique and nonempty"),
            (Box::new(|r| { r["layers"] = serde_json::json!([]); }), "sorted, unique and nonempty"),
            (Box::new(|r| { r["experts"] = 0.into(); }), "invalid reply_ref geometry"),
            (Box::new(|r| { r["dtype"] = "BF16".into(); }), "reply_ref means are F32"),
            (Box::new(|r| { r["calibration"]["method"] = "down-input-natural-mean-v1".into(); }), "unknown reply_ref method"),
            (Box::new(|r| { r["calibration"]["dataset"]["sha256sums_sha256"] = "x".into(); }), "pinned dataset"),
            (Box::new(|r| { r["calibration"]["tokens"] = 0.into(); }), "invalid reply_ref token count"),
            (Box::new(|r| { r["calibration"]["producer"]["commit"] = "abc".into(); }), "pin a cuteafd commit"),
        ];
        for (mutate, expected) in cases {
            let mut bad = manifest.clone();
            mutate(&mut bad["reply_ref"]);
            std::fs::write(&manifest_path, serde_json::to_vec(&bad)?)?;
            let err = CheckpointView::select(dir.path(), CoreView::Original).unwrap_err();
            assert!(err.to_string().contains(expected), "{expected}: {err:#}");
        }
        let mut missing = manifest.clone();
        missing["reply_ref"].as_object_mut().unwrap().remove("min_rows");
        std::fs::write(&manifest_path, serde_json::to_vec(&missing)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original).is_err());

        // A sidecar named by any view index fails closed, by shard or by tensor name.
        for (tensor, shard) in [("model.embed_tokens.scale", REPLY_REF_FILE),
                                ("model.layers.1.mlp.experts.reply_ref.rows", "shared.safetensors")] {
            let fresh = copy_fixture();
            let mut leaked = add_shared_entry(fresh.path(), tensor, shard)?;
            leaked["reply_ref"] = reply_ref_entry();
            std::fs::write(fresh.path().join(MC_MANIFEST), serde_json::to_vec(&leaked)?)?;
            let err = CheckpointView::select(fresh.path(), CoreView::K8Compact).unwrap_err();
            assert!(err.to_string().contains("reply_ref sidecar leaked into a view index"), "{err:#}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual archive check, install retired wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113 in CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
    fn installed_hy4_flash_mc_engram_fp8_discovery() -> Result<()> {
        let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").context("installed HF home required")?;
        let snapshot = Path::new(&home)
            .join("hub/models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d");
        for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let view = CheckpointView::select(&snapshot, mode)?;
            let engram = view.engram_fp8().context("Hy4 MC must expose engram_fp8")?;
            assert_eq!(engram.layers.len(), 4);
            let counts: Vec<(usize, u64)> = engram.layers.iter()
                .map(|l| Ok((l.layer_index()?, l.total_rows()?)))
                .collect::<Result<_>>()?;
            assert_eq!(counts, vec![
                (1, 164_994_380),
                (11, 164_999_008),
                (21, 165_004_086),
                (31, 165_008_942),
            ]);
            assert_eq!(view.exl3_codebook().unwrap().name, "mul1");
            assert_eq!(view.exl3_codebook().unwrap().multiplier, 0x83DC_D12D);
        }
        Ok(())
    }

    /// The pinned Ergo EXL3 K4 MC revision carries the family's reply-ref sidecar (#573): every
    /// view exposes the entry, bound to the package's BF16 source, and the file is the stored one.
    #[test]
    fn installed_ergo_mc_reply_ref_sidecar_at_pinned_revision() -> Result<()> {
        const REVISION: &str = "d3406adb334406347a1360670d5501c3f89fb84d";
        const SHA256: &str = "844b46e3dcfefb99f8fa943a82debb0c70936e69b7b4a850d30d26ff2f6e43cd";
        let examples = cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../../examples/configs");
        for profile in ["min", "max"] {
            let config = std::fs::read_to_string(examples.join(format!("ergo-exl3-k4-mc-{profile}.config")))?;
            assert!(config.lines().any(|line| line == format!("MODEL_REVISION={REVISION}")), "{profile} pin");
        }
        let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").context("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")?;
        let snapshot = cuteafd_loader_io::model_cache_dir(Path::new(&home), "wrldsuksgo2mars/Ergo-EXL3-K4-MC")
            .join("snapshots").join(REVISION);
        for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let view = CheckpointView::select(&snapshot, mode)?;
            let reply_ref = view.reply_ref().with_context(|| format!("{mode}: no reply_ref"))?;
            assert_eq!((reply_ref.file.as_str(), reply_ref.sha256.as_str()), (REPLY_REF_FILE, SHA256), "{mode}");
            assert_eq!((reply_ref.source.repo.as_str(), reply_ref.source.revision.as_str()),
                ("Amazon-FMR/Ergo-bf16", "f47e685ec4b5095a0880e05cc514a4026859f9ed"), "{mode}");
            assert_eq!(reply_ref.layers, (1..=63).collect::<Vec<_>>(), "{mode}");
            assert_eq!((reply_ref.experts, reply_ref.intermediate, reply_ref.min_rows), (256, 4096, 8), "{mode}");
        }
        let bytes = std::fs::read(snapshot.join(REPLY_REF_FILE))?;
        assert_eq!((bytes.len(), format!("{:x}", Sha256::digest(&bytes))), (264_320_816, SHA256.to_owned()));
        Ok(())
    }
}
