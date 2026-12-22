//! Layer-3 multi-family expert catalog entry points and draft-selection helpers.
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::MissingBundledDspark, families::deepseek_v41::v41_catalog::OfficialV41Catalog};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use crate::plan::family_registry;
use cuteafd_loader_plan::plan::spec::DraftOwnership;
use anyhow::{Context, Result};
use std::path::Path;

pub fn read_expert_catalog_view(view: &CheckpointView) -> Result<OfficialV41Catalog> {
    cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, family_registry::registry())
}

pub fn read_expert_catalog(snapshot: &Path) -> Result<OfficialV41Catalog> {
    cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(snapshot, family_registry::registry())
}

pub fn bundled_dspark_ownership(catalog: &OfficialV41Catalog, requested: bool) -> Result<DraftOwnership> {
    if !requested {
        return Ok(DraftOwnership::None);
    }
    let checkpoint = catalog.inventory()?;
    let family = family_registry::detect(&checkpoint).context("catalog family")?;
    cuteafd_loader_plan::plan::expert_catalog::bundled_dspark_ownership_with_inventory(
        catalog,
        &checkpoint,
        family,
        requested,
    )
}

pub fn select_catalog_draft(catalog: &mut OfficialV41Catalog, ownership: DraftOwnership) -> Result<()> {
    if catalog.ensure_exlr8_draft_allowed(ownership.uses_checkpoint())? {
        return Ok(());
    }
    if ownership.uses_checkpoint() {
        return Ok(());
    }
    let checkpoint = catalog.inventory()?;
    let family = family_registry::detect(&checkpoint).context("catalog family")?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_inventory(
        catalog,
        &checkpoint,
        family,
        ownership,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::*;
    use cuteafd_loader_placement::families::deepseek_v41::v41_config::OfficialV41Config;
    use cuteafd_loader_ergo::plan::families::ergo::read_ergo_spark_catalog_view;
    use cuteafd_loader_kimi_k3::plan::families::kimi::kimi_catalog_config;
    use cuteafd_loader_qwen4::plan::families::qwen::read_qwen4_mtp_expert_catalog;
    use anyhow::ensure;
    use cuteafd_core::DType;
    use std::collections::BTreeMap;

    pub(super) fn official_config() -> OfficialV41Config {
        OfficialV41Config::from_json(include_bytes!("families/deepseek_v41/official-v41-config.json")).unwrap()
    }


    #[test]
    fn minimax_dispatch_uses_native_experts_before_v41_text_config() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_snapshot};
        let dir = tempfile::tempdir()?;
        let mut config: serde_json::Value = serde_json::from_str(include_str!("families/minimax_m3/fixtures/config.json")).unwrap();
        config["text_config"]["num_hidden_layers"] = 4.into();
        config["text_config"]["num_local_experts"] = 4.into();
        config["text_config"]["moe_layer_freq"] = serde_json::json!([0, 0, 0, 1]);
        for key in ["sparse_attention_freq", "sparse_disable_index_value"] {
            config["text_config"]["sparse_attention_config"][key].as_array_mut().unwrap().truncate(4);
        }
        let norm = "language_model.model.layers.3.post_attention_layernorm.weight";
        let shared = "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight";
        let mut headers = vec![t(norm, "BF16", &[6144]), t(shared, "F8_E4M3", &[3072, 6144])];
        for expert in 0..4 {
            for (stem, n, k) in [("w1", 3072, 6144), ("w3", 3072, 6144), ("w2", 6144, 3072)] {
                let name = format!("language_model.model.layers.3.block_sparse_moe.experts.{expert}.{stem}");
                headers.extend([t(format!("{name}.weight_packed"), "U8", &[n, k / 2]),
                    t(format!("{name}.weight_scale"), "F8_E4M3", &[n, k / 16]),
                    t(format!("{name}.weight_global_scale"), "F32", &[]),
                    t(format!("{name}.input_global_scale"), "F32", &[])]);
            }
        }
        write_snapshot(dir.path(), &config, &headers, None);
        let catalog = read_expert_catalog(dir.path())?;
        assert_eq!((catalog.routed_experts().first_layer, catalog.routed_experts().layers), (3, 4));
        assert_eq!((catalog.routed_experts().hidden, catalog.routed_experts().intermediate), (6144, 3072));
        let fp8 = catalog.fp8().context("MiniMax did not select the native worker")?;
        assert_eq!(fp8.format(), cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Nvfp4);
        fp8.validate_layer(3)?;
        assert!(!fp8.has_layer(2));
        assert_eq!(catalog.tensors().len(), 2);
        assert!(catalog.tensor(norm).is_ok());
        assert!(catalog.tensor(shared).is_ok());
        assert!(catalog.tensor("language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed").is_err());
        config["text_config"]["moe_layer_freq"] = serde_json::json!([0, 1, 0, 1]);
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;
        assert!(format!("{:#}", read_expert_catalog(dir.path()).unwrap_err()).contains("not contiguous"));
        Ok(())
    }


    #[test]
    fn kimi_dispatch_uses_declared_family_before_v41_text_config() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let v41: serde_json::Value = serde_json::from_slice(include_bytes!("families/deepseek_v41/official-v41-config.json"))?;
        assert!(!kimi_catalog_config(&v41));
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&v41)?)?;
        let direct = format!("{:#}", read_official_v41_catalog(dir.path()).unwrap_err());
        let dispatched = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
        assert_eq!(dispatched, direct, "V4.1 must retain its official catalog route");
        for (model_type, architecture) in [
            ("kimi_k3", "KimiK3ForConditionalGeneration"),
            ("kimi_k31", "KimiK31ForConditionalGeneration"),
        ] {
            let mut kimi = cuteafd_loader_placement::plan::testing::kimi_k3_config();
            kimi["model_type"] = model_type.into();
            kimi["architectures"] = serde_json::json!([architecture]);
            if model_type == "kimi_k31" {
                kimi["text_config"]["dsa_config"] = serde_json::json!({
                    "dsa_layers": kimi["text_config"]["linear_attn_config"]["full_attn_layers"],
                    "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
                    "index_rope_dim": 0, "index_k_norm_type": "layernorm",
                    "index_topk_freq": 1, "index_skip_topk_offset": 1,
                });
            }
            assert!(kimi_catalog_config(&kimi), "{model_type} must route to Kimi catalog");
            kimi["quantization_config"]["quant_method"] = "unsupported".into();
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&kimi)?)?;
            let error = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
            assert!(error.contains("Kimi Spark experts require"), "{model_type}: {error}");
            kimi.as_object_mut().unwrap().remove("model_type");
            assert!(kimi_catalog_config(&kimi), "declared architecture {architecture} also identifies Kimi");
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&kimi)?)?;
            let arch_error = format!("{:#}", read_expert_catalog(dir.path()).unwrap_err());
            assert!(arch_error.contains("Kimi Spark experts require"), "{architecture}: {arch_error}");
        }
        assert!(!kimi_catalog_config(&serde_json::json!({"text_config": {"hidden_size": 7168}})),
            "nested shape alone cannot choose Kimi");
        Ok(())
    }


    #[test]
    #[ignore = "CPU-only isolated startup RSS trace; requires CUTEAFD_KIMI_EXL3_SNAPSHOT"]
    fn mounted_expert_startup_host_rss() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("checkpoint required")?;
        let snapshot = Path::new(&snapshot);
        let sample = |phase: &str| -> Result<()> {
            let status = std::fs::read_to_string("/proc/self/status")?;
            let fields = status.lines().filter(|line| line.starts_with("VmRSS:") || line.starts_with("VmHWM:"))
                .collect::<Vec<_>>().join(" ");
            eprintln!("expert startup CPU RSS: phase={phase} {fields}");
            Ok(())
        };
        sample("start")?;
        // Mirror the shared worker's host-only startup, stopping before native load.
        let inventory = cuteafd_loader_placement::plan::Checkpoint::inventory(snapshot)?;
        sample("inventory")?;
        let catalog = read_expert_catalog(snapshot)?;
        sample("catalog_before_native")?;
        let identity = cuteafd_loader_placement::plan::checkpoint::identity::CheckpointIdentity::from_snapshot(snapshot, None)?;
        assert!(!identity.fingerprint.is_empty());
        sample("identity")?;
        let status = std::fs::read_to_string("/proc/self/status")?;
        let peak_kib: u64 = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
            .context("peak RSS unavailable")?.split_whitespace().next().context("peak RSS empty")?.parse()?;
        ensure!(peak_kib < 1536 * 1024, "metadata startup exceeded 1.5 GiB peak: {peak_kib} KiB");
        assert_eq!(catalog.routed_experts().geometry()?.family(), Some("kimik3"));
        assert!(inventory.weight_map.len() > 900_000);
        drop(inventory);
        sample("inventory_dropped")?;
        drop(catalog);
        sample("catalog_dropped")?;
        Ok(())
    }


    #[test]
    #[ignore = "requires CUTEAFD_KIMI_EXL3_SNAPSHOT; reads headers and metadata, not weight payloads"]
    fn mounted_kimi_exl3_catalog_and_six_rank_residency() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("Kimi snapshot not set")?;
        let snapshot = Path::new(&snapshot);
        let mut catalog = read_expert_catalog(snapshot)?;
        select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        assert_eq!(catalog.routed_experts().geometry()?.family(), Some("kimik3"));
        let manifest = catalog.exl3().context("Kimi EXL3 manifest absent")?;
        assert_eq!(manifest.projections.len(), 92 * 896 * 3);
        assert_eq!(manifest.decoder_tiers(), &[2, 3]);
        for layer in 1..=4 {
            for rank in 0..6 {
                let plan = manifest.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 6, rank)?;
                assert_eq!((plan.experts, plan.intermediate, plan.intermediate_start), (896, 512, rank * 512));
                plan.device_arena_layout()?;
                for load in &plan.loads {
                    let tensor = catalog.tensor(&load.tensor)?;
                    ensure!(tensor.placement == V41TensorPlacement::BackboneExl3,
                        "Kimi expert was not assigned to Spark residency");
                    let stem = load.tensor.rsplit_once('.').context("missing tensor suffix")?.0;
                    manifest.projections[stem].validate_tensor(&tensor.metadata)?;
                    catalog.exl3_tensor_slice(&load.tensor, 6, rank)?;
                }
            }
        }
        let headers = crate::plan::files::open_role(snapshot, cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: 6 })?;
        let recipe = crate::plan::experts::checkpoint_spark_recipe(&headers, 6, &[1, 2, 3, 4])?;
        assert_eq!(recipe.widths, vec![512; 6]);
        let spark_manifest = std::env::var_os("CUTEAFD_KIMI_SPARK_PROGRAM_MANIFEST")
            .context("set CUTEAFD_KIMI_SPARK_PROGRAM_MANIFEST to the sealed Spark inventory")?;
        let spark_manifest = Path::new(&spark_manifest);
        let packages = std::env::var_os("CUTEAFD_KIMI_SPARK_PACKAGE")
            .context("set CUTEAFD_KIMI_SPARK_PACKAGE to the sealed Spark package")?;
        let packages = Path::new(&packages);
        cuteafd_loader_kimi_k3::families::kimi_k3::validate_expert_inventory_for_codebook(
            spark_manifest, packages, manifest.codebook(),
        )?;
        for rank in 0..6 {
            recipe.validate_installed(&packages, rank, recipe.slicing, 512)?;
        }
        eprintln!("Kimi CPU startup gate: {} projections; six ranks x four hosted layers; recipe {:?}",
            manifest.projections.len(), recipe.required_layouts);
        Ok(())
    }


    fn assert_glm_coordinator_tensors(catalog: &OfficialV41Catalog) {
        for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"] {
            let tensor = catalog.tensor(name).unwrap();
            assert_eq!(tensor.placement, V41TensorPlacement::CoordinatorRtx);
            assert_eq!(tensor.metadata.dtype, DType::Bf16);
        }
    }


    #[test]
    fn bundled_dspark_selection_keeps_all_published_ml4_names_only_when_requested() -> Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let dir = tempfile::tempdir()?;
        testing::write_mistral_large4_snapshot(dir.path(), None, true);
        let published: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/ml4-published-native-headers.json"))?;
        let names = published["headers"].as_object().unwrap().keys()
            .filter(|name| name.starts_with("mtp_dspark.")).collect::<Vec<_>>();
        assert_eq!(names.len(), 38);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::inventory(dir.path())?;
        let family = crate::plan::family_registry::detect(&checkpoint).unwrap();
        let model = family.open(&checkpoint)?;
        assert!(matches!(model.spec().speculator,
            Some(cuteafd_loader_plan::plan::spec::SpeculatorSpec::BundledDspark { layers: 3 })));
        for requested in [false, true] {
            let mut selected = read_expert_catalog(dir.path())?;
            let ownership = bundled_dspark_ownership(&selected, requested)?;
            assert_eq!(ownership, if requested { DraftOwnership::BundledDspark } else { DraftOwnership::None });
            select_catalog_draft(&mut selected, ownership)?;
            for name in &names { assert_eq!(selected.tensor(name).is_ok(), requested, "{name}"); }
        }
        let mut missing = read_expert_catalog(dir.path())?;
        missing.retain_non_draft(|name| !names.iter().any(|n| **n == name))?;
        assert!(bundled_dspark_ownership(&missing, true).unwrap_err().is::<MissingBundledDspark>());
        Ok(())
    }


    #[test]
    fn glm_fp8_catalog_keeps_coordinator_tensors_before_and_after_draft_selection() {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::glm5_config, plan::testing::t, plan::testing::write_snapshot};
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = vec![
            t("model.embed_tokens.weight", "BF16", &[64, 6144]),
            t("lm_head.weight", "BF16", &[64, 6144]),
            t("model.norm.weight", "BF16", &[6144]),
            t("model.layers.2.enorm.weight", "BF16", &[6144]),
        ];
        for layer in [1, 2] {
            for (projection, rows, cols) in [("gate_proj", 2048, 6144),
                ("up_proj", 2048, 6144), ("down_proj", 6144, 2048)] {
                tensors.extend(fp8(&format!("model.layers.{layer}.mlp.experts.0.{projection}"), rows, cols, None));
            }
        }
        let mut config = glm5_config();
        config["num_nextn_predict_layers"] = serde_json::json!(1);
        write_snapshot(dir.path(), &config, &tensors, None);
        let mut catalog = read_expert_catalog(dir.path()).unwrap();
        assert_glm_coordinator_tensors(&catalog);
        assert!(catalog.tensor("model.layers.1.mlp.experts.0.gate_proj.weight").is_err());
        assert!(catalog.tensor("model.layers.2.enorm.weight").is_ok());
        assert_eq!(bundled_dspark_ownership(&catalog, false).unwrap(), cuteafd_loader_plan::plan::spec::DraftOwnership::None,
            "external DFlash2 does not claim target checkpoint drafter tensors");
        assert!(bundled_dspark_ownership(&catalog, true).unwrap_err().is::<MissingBundledDspark>());
        let ownership = bundled_dspark_ownership(&catalog, false).unwrap();
        select_catalog_draft(&mut catalog, ownership).unwrap();
        assert_glm_coordinator_tensors(&catalog);
        assert!(catalog.tensor("model.layers.2.enorm.weight").is_err());
        assert!(catalog.fp8().unwrap().has_layer(1));
        assert!(!catalog.fp8().unwrap().has_layer(2));
    }


    #[test]
    #[ignore = "requires CUTEAFD_GLM_FP8_SNAPSHOT and CUTEAFD_GLM_EXL3_SNAPSHOT"]
    fn mounted_glm_fp8_and_exl3_keep_coordinator_tensors() {
        for key in ["CUTEAFD_GLM_FP8_SNAPSHOT", "CUTEAFD_GLM_EXL3_SNAPSHOT"] {
            let snapshot = std::env::var_os(key).expect(key);
            let mut catalog = read_expert_catalog(Path::new(&snapshot)).unwrap();
            assert_eq!(catalog.fp8().is_some(), key == "CUTEAFD_GLM_FP8_SNAPSHOT");
            assert_eq!(catalog.exl3().is_some(), key == "CUTEAFD_GLM_EXL3_SNAPSHOT");
            assert_glm_coordinator_tensors(&catalog);
            select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None).unwrap();
            assert_glm_coordinator_tensors(&catalog);
        }
    }


    #[test]
    fn selected_bundled_dspark_keeps_tensors_and_worker_selection_drops_them() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let dir = tempfile::tempdir().unwrap();
        let cfg = official_config();
        let names = ["layers.0.ffn.experts.0.w1.weight", "mtp.0.ffn.experts.0.w1.weight", "mtp.0.main_norm.weight"];
        std::fs::write(dir.path().join("config.json"), include_bytes!("families/deepseek_v41/official-v41-config.json")).unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), serde_json::json!({
            "weight_map": names.iter().map(|name| (*name, "fixture.safetensors")).collect::<BTreeMap<_, _>>()
        }).to_string()).unwrap();
        let shape = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::v41_routed_shape(&cfg);
        let mut catalog = OfficialV41Catalog::from_test_exl3(
            Some(cfg),
            shape,
            dir.path().to_path_buf(),
            names.iter().map(|name| V41Tensor {
                shard: "fixture.safetensors".into(),
                placement: v41_tensor_placement(name),
                metadata: cuteafd_loader_io::SafetensorsTensorMetadata {
                    name: (*name).into(),
                    dtype: cuteafd_core::DType::Bf16,
                    shape: vec![128],
                    byte_offset: 0,
                    byte_length: 256,
                },
            }).collect(),
            cuteafd_loader_placement::V41Exl3Manifest {
                experts: shape,
                naming: cuteafd_loader_placement::V41Exl3Naming::CheckpointNative,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                projections: names[..2].iter().map(|name| {
                    let name = name.strip_suffix(".weight").unwrap().to_owned();
                    (name.clone(), cuteafd_loader_placement::V41Exl3Projection {
                        name,
                        kind: cuteafd_loader_placement::V41Exl3ProjectionKind::Gate,
                        codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                        bits: 4,
                        input_features: 128,
                        output_features: 128,
                    })
                }).collect(),
                decoder_tiers: vec![4],
                draft_decoder_tiers: None,
                fitq2_abi: Default::default(),
                draft_fitq2_abi: Default::default(),
                storage: cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource::Headers,
                ling3: None,
                resident_bytes: Default::default(),
            },
        );
        // Keep the frozen selection after its on-disk metadata is removed.
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
        let fingerprint = view.fingerprint().to_owned();
        catalog.set_selected_source(view);
        std::fs::remove_file(dir.path().join("config.json")).unwrap();
        std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
        assert_eq!(catalog.inventory().unwrap().view.unwrap().fingerprint(), fingerprint);
        assert_eq!(bundled_dspark_ownership(&catalog, true).unwrap(), DraftOwnership::BundledDspark);
        select_catalog_draft(&mut catalog, DraftOwnership::selected("deepseek_v41", "dspark")).unwrap();
        assert_eq!(catalog.tensors().len(), 3);
        assert_eq!(catalog.exl3().unwrap().projections.len(), 2);
        assert_eq!(*catalog.routed_experts(), shape);
        select_catalog_draft(&mut catalog, DraftOwnership::None).unwrap();
        assert_eq!(catalog.tensors().len(), 1);
        assert_eq!(catalog.tensors()[0].metadata.name, names[0]);
        assert_eq!(catalog.routed_experts().draft_stages, 0);
        assert_eq!(catalog.routed_experts().draft_experts, 0);
        assert_eq!(catalog.routed_experts().layers, shape.layers);
        let manifest = catalog.exl3().unwrap();
        assert_eq!(manifest.projections.len(), 1);
        assert!(manifest.projections.keys().all(|name| !name.starts_with("mtp.")));
        assert_eq!(manifest.experts.draft_stages, 0);
        assert_eq!(manifest.experts.draft_experts, 0);
    }


    #[test]
    #[ignore = "requires CUTEAFD_NVFP4_SNAPSHOT pointing to a local ModelOpt NVFP4 publication"]
    fn nvfp4_catalog_keeps_native_draft_experts() {
        let path = std::env::var_os("CUTEAFD_NVFP4_SNAPSHOT").expect("CUTEAFD_NVFP4_SNAPSHOT");
        let catalog =
            read_official_v41_catalog(Path::new(&path))
                .unwrap();
        let contract = catalog.nvfp4().expect("NVFP4 contract");
        assert_eq!(contract.group_size, 16);
        let mut tp4 = 0usize;
        let mut replicated = 0usize;
        let mut native_mtp = 0usize;
        let mut nvfp4_scalars = 0usize;
        for tensor in catalog.tensors() {
            let name = &tensor.metadata.name;
            if name.starts_with("layers.") && name.contains(".ffn.experts.") {
                match &tensor.placement {
                    V41TensorPlacement::BackboneExpertTp4 { .. } => tp4 += 1,
                    V41TensorPlacement::BackboneExpertReplicated { .. } => {
                        replicated += 1;
                        if tensor.metadata.dtype == DType::F32 {
                            nvfp4_scalars += 1;
                        }
                    }
                    other => panic!("unexpected NVFP4 placement {other:?} for {name}"),
                }
            } else if name.starts_with("mtp.") && name.contains(".ffn.experts.") {
                native_mtp += 1;
            }
        }
        // 384 experts x 3 projections x (weight, weight_scale) per layer.
        assert_eq!(tp4, 40 * 384 * 3 * 2);
        assert_eq!(replicated, 40 * 384 * 3 * 2);
        assert_eq!(nvfp4_scalars, 40 * 384 * 3 * 2);
        assert_eq!(native_mtp, 3 * 128 * 6);
        println!(
            "NVFP4 catalog: {} tensors, {tp4} TP4 payload/scale, {replicated} replicated, {native_mtp} native draft",
            catalog.tensors().len()
        );
    }


}

#[cfg(test)]
mod expert_staging_tests {
    use super::tests::official_config;
    use super::*;
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::*;
    use cuteafd_loader_ergo::plan::families::ergo::read_ergo_spark_catalog_view;
    use cuteafd_loader_kimi_k3::plan::families::kimi::kimi_catalog_config;
    use cuteafd_loader_qwen4::plan::families::qwen::read_qwen4_mtp_expert_catalog;
    use cuteafd_loader_placement::V41ExpertSelection;
    use std::os::unix::fs::FileExt;


}
