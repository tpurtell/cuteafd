//! Checkpoint-backed Spark expert recipe validation and Ling class-bank recipes.
pub use cuteafd_loader_placement::plan::experts_core::{
    has_exported_spark_package, pre_export_ergo_policy, spark_package_recipe, spark_recipe,
    spark_serving_recipe, spark_worlds, stored_slice, InstalledSparkRecipeRefusal,
    SparkPackageRecipe, SparkRecipe, SparkRecipeRefusal, UnitLookupRecipe, TRANSPORT_WORLDS,
};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;

/// Validate every hosted routed operand against its checkpoint family and derive
/// one qualified storage recipe without inspecting any installed package tree.
pub fn checkpoint_spark_recipe(checkpoint: &Checkpoint, world: usize, layers: &[usize]) -> anyhow::Result<SparkRecipe> {
    checkpoint_spark_recipe_impl(checkpoint, world, layers, false)
}

/// Header validation for Ergo's private, source-locked native registry only.
/// The generic serving package registry remains strict. The caller must
/// subsequently bind every actual typed program before admitting storage.
pub fn checkpoint_ergo_native_recipe(checkpoint: &Checkpoint, world: usize, layers: &[usize]) -> anyhow::Result<SparkRecipe> {
    checkpoint_spark_recipe_impl(checkpoint, world, layers, true)
}

fn checkpoint_spark_recipe_impl(checkpoint: &Checkpoint, world: usize, layers: &[usize],
    ergo_native: bool) -> anyhow::Result<SparkRecipe> {
    use anyhow::Context;
    let family = super::family_registry::detect(checkpoint).context("Spark admission: unsupported checkpoint family")?;
    if ergo_native {
        cuteafd_loader_plan::plan::expert_catalog::checkpoint_ergo_native_recipe_with_family(checkpoint, family, world, layers)
    } else {
        cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(checkpoint, family, world, layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_spark_recipe(checkpoint: &Checkpoint, world: usize) -> anyhow::Result<SparkRecipe> {
        let family = super::super::family_registry::detect(checkpoint).unwrap();
        let model = family.open(checkpoint)?;
        let layers = model.spec().layers.iter().enumerate()
            .filter_map(|(layer, spec)| (spec.ffn == cuteafd_loader_plan::plan::spec::FfnKind::Moe).then_some(layer)).collect::<Vec<_>>();
        super::checkpoint_spark_recipe(checkpoint, world, &layers)
    }

    #[test]
    fn ernie55_flash_only_admits_published_mul1_spark_recipe() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let package = "ernie55f:exl3-k45-mul1";
        assert_eq!(spark_worlds(package, 2048), (1..=8).collect::<Vec<_>>());
        let eight = spark_recipe(package, 2048, 8).unwrap();
        assert_eq!(eight.slicing, Slicing::Blocks(128));
        assert_eq!(eight.widths, vec![256; 8]);
        assert_eq!(eight.stored_widths, vec![256; 8]);
        assert_eq!(eight.required_layouts, (0..8).map(|rank| format!("tp8-rank{rank}")).collect::<Vec<_>>());
        for wrong in ["ernie55f:exl3-k4", "ernie55f:exl3-k4-mul1", "ernie55f:exl3-k5-mul1", "ernie55f:fp8"] {
            assert!(matches!(spark_recipe(wrong, 2048, 8), Err(SparkRecipeRefusal::UnknownPackage(_))));
        }
        assert!(spark_recipe(package, 2048, 9).is_err());
    }

    #[test]
    fn ergo_pre_export_policy_stays_explicit_and_shared_without_claiming_exported_registry() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        assert!(!has_exported_spark_package("ergo:mxfp4"));
        assert!(has_exported_spark_package("ergo:exl3-k45-mul1"));
        assert!(has_exported_spark_package("muse:exl3-k45"));
        let muse = spark_recipe("muse:exl3-k45", 4096, 4).unwrap();
        assert!(muse.exported);
        assert_eq!(spark_serving_recipe("muse:exl3-k45", 4096, 4).unwrap(), muse);

        let (mxfp4_policy, mxfp4_worlds, intermediate) = pre_export_ergo_policy(true);
        assert_eq!(intermediate, 4096);
        assert_eq!(mxfp4_worlds, vec![2, 3, 4, 5, 6, 7, 8]);
        assert!(spark_recipe("ergo:mxfp4", 4096, 1).is_err());
        for world in mxfp4_worlds {
            assert!(mxfp4_policy.exact_storage(world));
            let recipe = spark_recipe("ergo:mxfp4", 4096, world).unwrap();
            assert_eq!(recipe.slicing, Slicing::Blocks(32));
            assert!(!recipe.exported);
            assert!(matches!(
                spark_serving_recipe("ergo:mxfp4", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
        }

        let (exl3_policy, exl3_worlds, _) = pre_export_ergo_policy(false);
        assert_eq!(exl3_worlds, vec![1, 2, 4, 6, 7, 8]);
        for world in [3, 5] {
            assert!(!exl3_policy.exact_storage(world));
            assert!(matches!(
                spark_recipe("ergo:exl3-k45-mul1", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
            assert!(matches!(
                spark_serving_recipe("ergo:exl3-k45-mul1", 4096, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })
            ));
        }
        let exported_widths = [512, 640, 768, 1024, 2048, 4096];
        for world in exl3_worlds {
            assert!(exl3_policy.exact_storage(world));
            let recipe = spark_recipe("ergo:exl3-k45-mul1", 4096, world).unwrap();
            assert_eq!(recipe.slicing, Slicing::Blocks(128));
            assert!(recipe.exported);
            assert_eq!(
                spark_serving_recipe("ergo:exl3-k45-mul1", 4096, world).unwrap(),
                recipe
            );
            assert!(recipe.widths.iter().all(|w| exported_widths.contains(w)));
            assert!(recipe.stored_widths.iter().all(|w| exported_widths.contains(w)));
        }

        // Checkpoint/worker serving admission still rejects unexported MXFP4
        // while admitting the exported EXL3 K45 MUL1 package at TP6.
        {
            let dir = tempfile::tempdir().unwrap();
            cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(dir.path());
            let headers = crate::plan::files::open_role(
                dir.path(),
                cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: 4 },
            )
            .unwrap();
            let err = format!(
                "{:#}",
                super::checkpoint_spark_recipe(&headers, 4, &[1]).unwrap_err()
            );
            assert!(err.contains("ergo:mxfp4"), "expected ergo:mxfp4 refusal, got {err}");
        }
        {
            let dir = tempfile::tempdir().unwrap();
            cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir.path());
            let headers = crate::plan::files::open_role(
                dir.path(),
                cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: 6 },
            )
            .unwrap();
            let recipe = super::checkpoint_spark_recipe(&headers, 6, &[1]).unwrap();
            assert!(recipe.exported);
            assert_eq!(recipe.widths, vec![768; 6]);
            assert_eq!(recipe.rule, cuteafd_core::tp_units::UnitRule::Rotated);
        }
    }

    #[test]
    fn minimax_nvfp4_retains_native_k16_ownership_and_h128_padding() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        assert!(spark_recipe("minimax:nvfp4a4", 3072, 1).is_err());
        for world in 2..=8 {
            let recipe = spark_recipe("minimax:nvfp4a4", 3072, world).unwrap();
            assert_eq!(recipe, spark_recipe("minimax:nvfp4", 3072, world).unwrap());
            assert!(recipe.widths.iter().sum::<usize>() >= 3072);
            assert!(recipe.widths.iter().all(|width| width % 16 == 0));
            assert!(recipe.stored_widths.iter().all(|width| width % 128 == 0));
            assert_eq!(recipe.slicing, if 3072 % (128 * world) == 0 { Slicing::Blocks(16) } else { Slicing::Padded });
        }
        let tp5 = spark_recipe("minimax:nvfp4a4", 3072, 5).unwrap();
        assert_eq!(tp5.widths, vec![640; 5]);
        assert_eq!(tp5.stored_widths, vec![640; 5]);
        assert_eq!(spark_recipe("minimax:nvfp4a4", 3072, 6).unwrap().widths, vec![512; 6]);
        assert!(spark_recipe("minimax:fp8", 3072, 4).is_err());
        assert!(spark_recipe("minimax:nvfp4a4", 3072, 9).is_err());
    }

    #[test]
    fn muse_slices_experts_like_every_exl3_family() {
        // I 4096 = 32 H128 units: TP4 even, TP6 compact (5 or 6 units per rank).
        let tp4 = spark_recipe("muse:exl3-k45", 4096, 4).unwrap();
        assert_eq!(tp4.widths, vec![1024; 4]);
        let tp6 = spark_recipe("muse:exl3-k45", 4096, 6).unwrap();
        assert!(tp6.required_layouts.iter().all(|l| l.starts_with("tp6-compact-rank")), "{:?}", tp6.required_layouts);
        // Odd worlds come from the shared range data (#941): a compact layout whose
        // stored width is the widest rank's ceil(32 / 5) = 7 blocks, rotated by layer.
        let tp5 = spark_recipe("muse:exl3-k45", 4096, 5).unwrap();
        assert_eq!(tp5.widths, vec![896; 5]);
        assert!(tp5.required_layouts.iter().all(|l| l.starts_with("tp5-compact-rank")), "{:?}", tp5.required_layouts);
    }

    #[test]
    fn balanced_mxfp4_tp6_rotates_one_exact_width_per_layer() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("mimop:fp8", 2048, 6).unwrap();
        assert_eq!(recipe.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(recipe.rule, UnitRule::LayerRotation);
        assert_eq!(recipe.widths, [352, 352, 352, 352, 320, 320]);
        assert_eq!(recipe.stored_widths, recipe.widths);
        assert_eq!(recipe.required_layouts, ["tp6-w352", "tp6-w320"]);
        for layer in [0, 3, 40, 77] {
            let widths = (0..6).map(|rank| recipe.width_for_layer(rank, layer).unwrap()).collect::<Vec<_>>();
            assert_eq!(widths.iter().sum::<usize>(), 2048);
            assert_eq!(widths.iter().filter(|&&width| width == 352).count(), 4);
            for rank in 0..6 { assert_eq!(widths[(rank + layer) % 6], recipe.widths[rank]); }
        }
        for rank in 0..6 {
            assert_eq!((0..6).map(|layer| recipe.width_for_layer(rank, layer).unwrap()).sum::<usize>(), 2048);
        }
        assert_eq!(recipe.width_for_layer(6, 1), None);
        assert_eq!(spark_recipe("mimop:fp8", 2048, 2).unwrap().rule, UnitRule::Contiguous);
    }

    #[test]
    fn balanced_mimo_flash_tp3_rotates_exact_k32_widths() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("mimof:fp8", 2048, 3).unwrap();
        assert_eq!(recipe.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(recipe.rule, UnitRule::LayerRotation);
        assert_eq!(recipe.widths, [704, 672, 672]);
        assert_eq!(recipe.required_layouts, ["tp3-w704", "tp3-w672"]);
        for layer in [0, 1, 2, 40, 77] {
            let widths = (0..3).map(|rank| recipe.width_for_layer(rank, layer).unwrap()).collect::<Vec<_>>();
            assert_eq!(widths.iter().sum::<usize>(), 2048);
            for rank in 0..3 { assert_eq!(widths[(rank + layer) % 3], recipe.widths[rank]); }
        }
        for rank in 0..3 {
            assert_eq!((0..3).map(|layer| recipe.width_for_layer(rank, layer).unwrap()).sum::<usize>(), 2048);
        }
        for world in [2, 4] {
            assert_eq!(spark_recipe("mimof:fp8", 2048, world).unwrap().rule, UnitRule::Contiguous);
        }
    }

    #[test]
    fn compact_exl3_recipe_uses_own_maximum_and_preserves_even_exports() {
        use cuteafd_core::tp_units::UnitRule;
        let recipe = spark_recipe("glm:exl3-k45", 2048, 6).unwrap();
        assert_eq!(recipe.rule, UnitRule::Rotated);
        assert_eq!(recipe.widths, [384; 6]);
        assert_eq!(recipe.required_layouts,
            (0..6).map(|rank| format!("tp6-compact-rank{rank}")).collect::<Vec<_>>());
        for (package, intermediate, world) in [("glm:exl3-k45", 2048, 4),
            ("v41:mxfp4", 2304, 6), ("step5:fp8", 1536, 6)] {
            assert_eq!(spark_recipe(package, intermediate, world).unwrap().rule, UnitRule::Contiguous);
        }
        assert_eq!(spark_recipe("glm:exl3-k34", 2048, 6).unwrap().rule, UnitRule::Rotated);
    }

    #[test]
    fn checkpoint_recipes_follow_headers_without_installed_packages() {
        use super::super::{testing as fixture, Checkpoint};
        let mut cases = vec![
            (fixture::mimo_flash_config(), fixture::mimo_flash_tensors(), "mimo:fp8", 2048, 4),
            (fixture::mimo_flash_mopd_config(), fixture::mimo_flash_mopd_tensors(), "mimof:fp8", 2048, 4),
            (fixture::mimo_pro_config(), fixture::mimo_pro_tensors(), "mimop:fp8", 2048, 6),
            (fixture::glm5_config(), fixture::glm5_tensors(|name, n, k| fixture::fp8(name, n, k, None)), "glm:fp8", 2048, 4),
            (fixture::glm5_config(), fixture::glm5_tensors(|name, n, k| fixture::exl3(name, n, k, 4)), "glm:exl3-k45", 2048, 4),
        ];
        let config = fixture::glm5_flash_config(2);
        cases.push((config.clone(), fixture::glm5_flash_tensors(&config), "glmf:fp8", 2048, 4));
        let prefix = "model.language_model.layers.0.mlp.experts.0";
        let tensors = [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)]
            .into_iter().flat_map(|(projection, n, k)| fixture::exl3(&format!("{prefix}.{projection}"), n, k, 4)).collect();
        cases.push((fixture::qwen4_config(1), tensors, "qwen4:exl3-k45", 640, 1));
        for (config, tensors, package, intermediate, world) in cases {
            let root = tempfile::tempdir().unwrap();
            fixture::write_snapshot(root.path(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(root.path()).unwrap();
            assert_eq!(checkpoint_spark_recipe(&checkpoint, world).unwrap(),
                spark_recipe(package, intermediate, world).unwrap(), "{package}");
        }
    }

    #[test]
    fn checkpoint_recipes_refuse_missing_or_malformed_headers_and_unqualified_worlds() {
        use super::super::{testing as fixture, Checkpoint};
        let root = tempfile::tempdir().unwrap();
        fixture::write_snapshot(root.path(), &fixture::mimo_flash_config(), &fixture::mimo_flash_tensors(), None);
        let mut checkpoint = Checkpoint::open(root.path()).unwrap();
        assert!(format!("{:#}", checkpoint_spark_recipe(&checkpoint, 9).unwrap_err()).contains("geometry-invalid"));
        let index = checkpoint.tensors.iter().position(|tensor| tensor.meta.name.contains(".experts.")
            && tensor.meta.name.ends_with("weight_scale_inv")).unwrap();
        let removed = checkpoint.tensors.remove(index);
        let error = format!("{:#}", checkpoint_spark_recipe(&checkpoint, 4).unwrap_err());
        assert!(error.contains("missing routed expert tensor header") && error.contains(&removed.meta.name), "{error}");
        checkpoint.tensors.insert(index, removed);
        checkpoint.tensors[index].meta.shape = vec![1, 1];
        assert!(checkpoint_spark_recipe(&checkpoint, 4).is_err());
        checkpoint.tensors.clear();
        assert!(checkpoint_spark_recipe(&checkpoint, 4).is_err());
    }

    #[test]
    fn checkpoint_recipes_refuse_conflicting_storage_layouts() {
        use super::super::{testing as fixture, Checkpoint};
        let root = tempfile::tempdir().unwrap();
        let tensors = fixture::glm5_tensors(|name, n, k| {
            if name.ends_with("down_proj") { fixture::exl3(name, n, k, 4) }
            else { fixture::fp8(name, n, k, None) }
        });
        fixture::write_snapshot(root.path(), &fixture::glm5_config(), &tensors, None);
        let error = format!("{:#}", checkpoint_spark_recipe(&Checkpoint::open(root.path()).unwrap(), 4).unwrap_err());
        assert!(error.contains("conflicting Spark recipes"), "{error}");
    }

    #[test]
    fn recipes_preserve_exact_tp6_and_legacy_nvfp4() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let step5 = spark_recipe("step5:fp8", 1536, 4).unwrap();
        assert_eq!(step5.slicing, Slicing::Blocks(128));
        assert_eq!(step5.widths, [384; 4]);
        assert_eq!(step5.required_layouts, ["tp4"]);
        let step5_tp6 = spark_recipe("step5:fp8", 1536, 6).unwrap();
        assert_eq!(step5_tp6.slicing, Slicing::Blocks(128));
        assert_eq!(step5_tp6.widths, [256; 6]);
        assert_eq!(step5_tp6.widths.iter().sum::<usize>(), 1536);
        assert_eq!(step5_tp6.required_layouts, ["tp6"]);
        assert_eq!(spark_worlds("step5:fp8", 1536), [4, 5, 6]);
        for world in 0..=8 {
            if !matches!(world, 4 | 5 | 6) { assert!(spark_recipe("step5:fp8", 1536, world).is_err()); }
            if matches!(world, 4 | 5 | 6) {
                assert_eq!(spark_recipe("step5:bf16", 1536, world).unwrap(),
                    spark_recipe("step5:fp8", 1536, world).unwrap());
            } else { assert!(spark_recipe("step5:bf16", 1536, world).is_err()); }
            if matches!(world, 4 | 6) {
                let nvfp4 = spark_recipe("step5:nvfp4", 1536, world).unwrap();
                assert_eq!(nvfp4.slicing, Slicing::Blocks(16));
                assert!(nvfp4.same_ownership(&spark_recipe("step5:fp8", 1536, world).unwrap()));
            } else { assert!(spark_recipe("step5:nvfp4", 1536, world).is_err()); }
            for format in ["nvfp4a4", "mxfp4"] {
                assert!(spark_recipe(&format!("step5:{format}"), 1536, world).is_err());
            }
            // EXL3 K4/K6 follows the shared width-class ranges (step5:exl3):
            // exact H128 slices where twelve blocks split evenly, compact
            // trellis widths elsewhere; one rank cannot hold every expert.
            let exl3 = spark_recipe("step5:exl3-k46", 1536, world);
            if (2..=6).contains(&world) {
                let recipe = exl3.unwrap();
                if 12 % world == 0 { assert_eq!(recipe.widths, vec![1536 / world; world]); }
                else { assert_eq!(recipe.widths, vec![12usize.div_ceil(world) * 128; world]); }
            } else { assert!(exl3.is_err()); }
            assert!(spark_recipe("step5:exl3-k47", 1536, world).is_err());
        }
        assert_eq!(spark_worlds("step5:exl3-k46", 1536), cuteafd_core::tp_units::spark_package_worlds("step5", "exl3"));
        assert_eq!(spark_worlds("step5:exl3-k46", 1536), [2, 3, 4, 5, 6]);
        for package in ["mimo:fp8", "glm:nvfp4", "glmf:exl3-k34", "qwen4:nvfp4"] {
            assert!(spark_recipe(package, 2048, 6).is_ok());
        }
        assert!(spark_worlds("v41:exl3-k23", 2304).is_empty());
        assert!(spark_worlds("dsv4f:exl3-k23", 2048).is_empty());
        assert_eq!(spark_worlds("v41:mxfp4", 2304), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("v41:nvfp4", 2304), [2, 3, 4, 6]);
        for package in ["qwen4:nvfp4", "qwen4:exl3-k45", "qwen4:fp8"] {
            for world in [7, 8] {
                let refusal = spark_recipe(package, 640, world).unwrap_err();
                if package == "qwen4:nvfp4" {
                    assert!(matches!(refusal, SparkRecipeRefusal::MissingPackage { .. }));
                } else {
                    assert!(matches!(refusal, SparkRecipeRefusal::GeometryInvalid { .. }));
                }
            }
            match package {
                "qwen4:fp8" => assert!(spark_recipe(package, 640, 5).is_ok()),
                "qwen4:nvfp4" => assert!(matches!(spark_recipe(package, 640, 5), Err(SparkRecipeRefusal::MissingPackage { .. }))),
                _ => assert!(matches!(spark_recipe(package, 640, 5), Err(SparkRecipeRefusal::MissingPackage { .. }))),
            }
        }
    }

    #[test]
    fn deprecated_formats_admit_exported_widths_without_a_qualification_allowlist() {
        for (family, intermediate) in [("step5", 1536), ("glm", 2048), ("glmf", 2048),
            ("qwen4", 640), ("v41", 2304)] {
            let package = format!("{family}:nvfp4");
            for world in cuteafd_core::tp_units::spark_package_worlds(family, "nvfp4") {
                assert!(spark_recipe(&package, intermediate, world).is_ok(), "{package} TP{world}");
            }
        }
        assert!(spark_recipe("step5:nvfp4", 1536, 6).is_ok());
        assert!(spark_recipe("step5:bf16 + step5:nvfp4", 1536, 6).is_ok());
        for (package, intermediate, world) in [("step5:nvfp4", 1536, 5),
            ("qwen4:nvfp4", 640, 5), ("glmf:nvfp4", 2048, 7)] {
            assert!(matches!(spark_recipe(package, intermediate, world),
                Err(SparkRecipeRefusal::MissingPackage { .. })), "{package} TP{world}");
        }
    }

    #[test]
    fn mixed_quantization_blocks_validate_every_package_and_row_range() {
        let packages = "inkling2:mxfp8 + inkling2:nvfp4a4";
        let mxfp8 = spark_recipe("inkling2:mxfp8", 2304, 6).unwrap();
        let nvfp4 = spark_recipe("inkling2:nvfp4a4", 2304, 6).unwrap();
        assert_ne!(mxfp8.slicing, nvfp4.slicing);
        assert!(mxfp8.same_ownership(&nvfp4));
        let four = spark_recipe(packages, 2304, 4).unwrap();
        assert_eq!(four.widths, vec![576; 4]);
        assert_eq!(four.stored_widths, vec![576; 4]);
        assert_eq!(four.required_layouts, vec!["tp4-w576"]);
        assert_eq!(four.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(32));
        assert_eq!(four.rule, cuteafd_core::tp_units::UnitRule::Contiguous);
        assert_eq!(spark_recipe(packages, 2304, 6).unwrap(), mxfp8);
        assert_eq!(spark_recipe("inkling2:nvfp4a4 + inkling2:mxfp8", 2304, 6).unwrap(), nvfp4);
        assert!(matches!(spark_recipe("inkling2:mxfp8 + unknown:missing", 2304, 6),
            Err(SparkRecipeRefusal::UnknownPackage(_))));
        assert!(matches!(spark_recipe(packages, 2304, 5),
            Err(SparkRecipeRefusal::IncompatiblePackages { world: 5, .. })));
    }

    #[test]
    fn mixed_native_units_require_identical_exact_source_and_storage_ranges() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        use cuteafd_core::tp_units::UnitRule;
        let nvfp4 = spark_recipe("step5:nvfp4", 1536, 6).unwrap();
        let bf16 = spark_recipe("step5:bf16", 1536, 6).unwrap();
        assert!(nvfp4.same_ownership(&bf16));
        assert!(bf16.same_ownership(&nvfp4));
        let mut incompatible = bf16.clone();
        incompatible.slicing = Slicing::Padded;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16.clone();
        incompatible.widths[0] += 128;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16.clone();
        incompatible.rule = UnitRule::LayerRotation;
        assert!(!nvfp4.same_ownership(&incompatible));
        incompatible = bf16;
        incompatible.required_layouts = vec!["tp6-w256".into()];
        assert!(!nvfp4.same_ownership(&incompatible));
        let qwen = spark_recipe("qwen4:nvfp4", 640, 2).unwrap();
        assert_eq!(qwen.slicing, Slicing::Padded);
        assert_eq!(qwen.widths, [384, 384]);
    }

    #[test]
    fn installed_packages_cannot_hide_a_padded_rank_or_incomplete_tree() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let root = tempfile::tempdir().unwrap();
        let recipe = spark_recipe("mimop:fp8", 2048, 6).unwrap();
        let put = |layout: &str, library: &str| {
            let directory = root.path().join(layout);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join(library), b"fixture").unwrap();
        };
        put("tp6", "libcuteafd_fp8moe.so");
        put("tp6-w352", "libcuteafd_fp8moe.so");
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 352),
            Err(InstalledSparkRecipeRefusal::MissingArtifact(_))));
        put("tp6-w320", "libcuteafd_fp8moe.so");
        assert!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 352).is_ok());
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Blocks(32), 384),
            Err(InstalledSparkRecipeRefusal::WidthMismatch { .. })));
        assert!(recipe.validate_installed(root.path(), 4, Slicing::Blocks(32), 320).is_ok());
        assert!(matches!(recipe.validate_installed(root.path(), 4, Slicing::Blocks(32), 352),
            Err(InstalledSparkRecipeRefusal::WidthMismatch { .. })));
        assert!(matches!(recipe.validate_installed(root.path(), 6, Slicing::Blocks(32), 320),
            Err(InstalledSparkRecipeRefusal::InvalidRank { .. })));
        assert!(matches!(recipe.validate_installed(root.path(), 0, Slicing::Padded, 384),
            Err(InstalledSparkRecipeRefusal::PaddedExactMismatch)));
        let exl3 = spark_recipe("glm:exl3-k45", 2048, 6).unwrap();
        assert!(matches!(exl3.validate_installed(root.path(), 0, Slicing::Blocks(128), 384),
            Err(InstalledSparkRecipeRefusal::MissingArtifact(_))));
        for rank in 0..6 { put(&format!("tp6-compact-rank{rank}/m16"), "libcuteafd_exl3.so"); }
        assert!(exl3.validate_installed(root.path(), 5, Slicing::Blocks(128), 384).is_ok());
    }

    #[test]
    fn native_unit_and_compact_recipes_preserve_supported_worlds() {
        for (package, intermediate, world) in [
            ("glmf:nvfp4", 2048, 5), ("glmf:nvfp4a4", 2048, 5),
            ("qwen4:nvfp4", 640, 6), ("v41:mxfp4", 2304, 4),
        ] {
            assert!(spark_recipe(package, intermediate, world).is_ok());
        }
    }

    #[test]
    fn inventory_cells_use_format_native_units_for_both_rtx_counts() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        use cuteafd_core::tp_units::{RankUnits, UnitRule};
        let cases: &[(&str, usize, &[usize])] = &[
            ("v41:mxfp4", 2304, &[2, 3, 4, 5, 6, 7, 8]),
            ("v41:nvfp4", 2304, &[2, 3, 4, 6]),
            ("dsv4f:mxfp4", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("dsv4p:mxfp4", 3072, &[2, 3, 4, 5, 6, 7, 8]),
            ("dsv4p:exl3-k23", 3072, &[2, 3, 4, 5, 6, 7, 8]),
            ("glm:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glm:nvfp4", 2048, &[2, 3, 4, 6]),
            ("glm:exl3-k45", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:nvfp4", 2048, &[2, 3, 4, 5, 6]),
            ("glmf:exl3-k34", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("glmf:exl3-k4q4k6-fitq", 2048, &[2, 4, 8]),
            ("mimo:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("mimof:fp8", 2048, &[2, 3, 4, 5, 6, 7, 8]),
            ("mimop:fp8", 2048, &[2, 6, 7, 8]),
            ("qwen4:exl3-k45", 640, &[1, 2, 3, 4]),
            ("qwen4:nvfp4", 640, &[1, 2, 3, 4, 6]),
            ("qwen4:fp8", 640, &[1, 2, 3, 4, 5]),
            ("ling33:fp8", 1280, &[1, 2, 3, 4, 5, 6, 7, 8]),
            ("ling33_post10:fp8", 1280, &[1, 2, 3, 4, 5, 6, 7, 8]),
            ("ling33:fp8 + ling33_post10:fp8", 1280, &[1, 2, 3, 4, 5, 6, 7, 8]),
            ("step5:fp8", 1536, &[4, 5, 6]),
            ("step5:bf16", 1536, &[4, 5, 6]),
            ("step5:nvfp4", 1536, &[4, 6]),
            ("kimik3:exl3-k23", 3072, &[6, 7, 8]),
        ];
        // Spark ownership is independent of the number of coordinator GPUs.
        for rtx in [1, 2] {
            for &(package, intermediate, worlds) in cases {
                for world in 1..=8 {
                    let result = spark_recipe(package, intermediate, world);
                    let context = format!("{package} I{intermediate} TP{world} RTX{rtx}");
                    assert_eq!(result.is_ok(), worlds.contains(&world), "{context}: {result:?}");
                    let Ok(recipe) = result else { continue };
                    let unit = if package.contains("nvfp4") { 16 }
                        else if package.ends_with("mxfp4") { cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world) }
                        else if matches!(package, "mimof:fp8" | "mimop:fp8") { 32 }
                        else { 128 };
                    if (intermediate / unit) % world == 0 {
                        assert_eq!(recipe.rule, UnitRule::Contiguous, "{context}");
                    }
                    for layer in 0..world {
                        let maps = (0..world).map(|rank| RankUnits::new(recipe.rule, 8,
                            intermediate, unit, layer, world, rank).unwrap()).collect::<Vec<_>>();
                        assert_eq!(maps.iter().map(RankUnits::resident_units).sum::<usize>(),
                            8 * intermediate / unit, "{context}");
                        for (rank, map) in maps.iter().enumerate() {
                            let stored = recipe.width_for_layer(rank, layer).unwrap();
                            let live = map.width_classes().keys().copied().max().unwrap();
                            assert!(stored >= live, "{context}");
                            if recipe.slicing == Slicing::Padded { assert_eq!(stored % 128, 0, "{context}"); }
                        }
                    }
                }
            }
        }
    }

    /// GLM Flash MC-FITQ routed experts run on Sparks at the worlds that split
    /// the 16 H128 units evenly, with the same exact per-rank layouts as MCG/MUL1;
    /// uneven worlds would need compact storage, which FITQ does not have.
    #[test]
    fn glm_flash_fitq_spark_recipe_takes_even_worlds_only() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let package = "glmf:exl3-k4q4k6-fitq";
        assert_eq!(spark_worlds(package, 2048), vec![2, 4, 8]);
        for world in [2, 4, 8] {
            let fitq = spark_recipe(package, 2048, world).unwrap();
            let mcg = spark_recipe("glmf:exl3-k34", 2048, world).unwrap();
            assert_eq!((fitq.slicing, &fitq.widths, &fitq.required_layouts), (Slicing::Blocks(128), &vec![2048 / world; world],
                &(0..world).map(|rank| format!("tp{world}-rank{rank}")).collect::<Vec<_>>()));
            assert_eq!((fitq.widths, fitq.rule, fitq.required_layouts), (mcg.widths, mcg.rule, mcg.required_layouts));
        }
        for world in [3, 5, 6, 7] {
            assert!(matches!(spark_recipe(package, 2048, world), Err(SparkRecipeRefusal::UnevenFitq { .. })), "TP{world}");
        }
        // Reject invalid FITQ tags and other families.
        for wrong in ["glm:exl3-k4q4k6-fitq", "glmf:exl3-k34-fitq", "glmf:exl3-k4-fitq", "dsv4p:exl3-k4q4k6-fitq"] {
            assert!(matches!(spark_recipe(wrong, 2048, 4), Err(SparkRecipeRefusal::UnknownPackage(_))), "{wrong}");
        }
    }

    /// Qwen4 MoE MC routed experts (MCG/MUL1/FITQ K4) run on Sparks only at
    /// the worlds that split the four H128 units evenly, each rank one contiguous exact slice: no
    /// codebook has compact Spark storage for this geometry.
    #[test]
    fn qwen4moe_mc_spark_recipes_take_even_worlds_only() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        for package in [
            "qwen4moe:exl3-k45",
            "qwen4moe:exl3-k45-mul1",
            "qwen4moe:exl3-k4q4k6-fitq",
        ] {
            assert_eq!(spark_worlds(package, 512), [1, 2, 4], "{package}");
            for world in [1, 2, 4] {
                let recipe = spark_serving_recipe(package, 512, world).unwrap();
                assert_eq!((recipe.slicing, &recipe.widths, recipe.rule, &recipe.required_layouts),
                    (Slicing::Blocks(128), &vec![512 / world; world], cuteafd_core::tp_units::UnitRule::Contiguous,
                        &(0..world).map(|rank| format!("tp{world}-rank{rank}")).collect::<Vec<_>>()), "{package} TP{world}");
            }
            assert!(matches!(spark_recipe(package, 512, 3), Err(SparkRecipeRefusal::UnevenWorld { .. })
                | Err(SparkRecipeRefusal::UnevenFitq { .. })), "{package}");
            for world in 5..=8 {
                assert!(matches!(spark_recipe(package, 512, world), Err(SparkRecipeRefusal::GeometryInvalid { .. })),
                    "{package} TP{world}");
            }
        }
        // The K4 experts ship on the two-tier K4/K5 package (MCG or MUL1) or the FITQ t4/q4k6 one.
        for wrong in ["qwen4moe:exl3-k34", "qwen4moe:exl3-k4", "qwen4moe:exl3-k45-fitq"] {
            assert!(matches!(spark_recipe(wrong, 512, 2), Err(SparkRecipeRefusal::UnknownPackage(_))), "{wrong}");
        }
        // MCG/MUL1 K2/K3 have no Spark layouts yet (#630): refused by name at
        // every world.
        for k23 in ["qwen4moe:exl3-k23", "qwen4moe:exl3-k23-mul1"] {
            assert!(spark_worlds(k23, 512).is_empty(), "{k23}");
            for world in [1, 2, 4] {
                assert!(matches!(spark_recipe(k23, 512, world), Err(SparkRecipeRefusal::Qwen4MoeK23Spark { .. })),
                    "{k23} TP{world}");
            }
        }
    }

    #[test]
    fn native_artifacts_match_rotated_source_and_measured_storage() {
        use cuteafd_core::tp_units::{native_spark_artifacts, LayerShard};
        for (package, hidden, intermediate) in [("v41:mxfp4", 5120, 2304),
            ("dsv4f:mxfp4", 4096, 2048), ("dsv4p:mxfp4", 7168, 3072)] {
            for world in 2..=8 {
                let recipe = spark_recipe(package, intermediate, world).unwrap();
                assert_eq!(recipe.native_artifacts, native_spark_artifacts(hidden, intermediate, world).unwrap());
                for layer in [0, 1, 17, 63] {
                    for rank in 0..world {
                        let shard = LayerShard::new(intermediate, cuteafd_core::mxfp4_layouts::ownership_unit(intermediate, world), layer, world, rank).unwrap();
                        assert_eq!(recipe.width_for_layer(rank, layer), Some(shard.width));
                        assert_eq!(recipe.stored_width_for_layer(rank, layer),
                            cuteafd_core::mxfp4_layouts::stored_width(hidden, shard.width));
                    }
                }
                assert!(matches!(recipe.validate_installed(std::path::Path::new("/nonexistent"), 0,
                    recipe.slicing, recipe.widths[0]), Err(InstalledSparkRecipeRefusal::NativeAttestationRequired)));
            }
        }
    }

    #[test]
    fn recipe_worlds_keep_family_and_format_qualification_separate() {
        for intermediate in [640, 2048, 2304, 3072] {
            for package in ["mimo:fp8", "mimof:fp8", "mimop:fp8", "glm:nvfp4",
                "glmf:nvfp4a4", "glm:exl3-k34", "glmf:exl3-k34", "v41:mxfp4",
                "dsv4p:exl3-k23", "qwen4:exl3-k45", "qwen4:nvfp4"] {
                let worlds = spark_worlds(package, intermediate);
                if package.contains("nvfp4") {
                    assert!(!worlds.iter().any(|world| matches!(world, 7 | 8)));
                    if package != "glmf:nvfp4a4" { assert!(!worlds.contains(&5)); }
                }
                for world in worlds {
                    let recipe = spark_recipe(package, intermediate, world).unwrap();
                    assert_eq!(recipe.widths.len(), world);
                    assert!(recipe.widths.iter().all(|width| *width > 0 && width % 32 == 0));
                    if recipe.rule != cuteafd_core::tp_units::UnitRule::Rotated
                        && matches!(recipe.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(_)) {
                        assert_eq!(recipe.widths.iter().sum::<usize>(), intermediate);
                    }
                }
            }
        }
        assert_eq!(spark_worlds("mimof:fp8", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert!(spark_recipe("mimof:fp8", 2048, 3).is_ok());
        assert_eq!(spark_worlds("mimop:fp8", 2048), [2, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:exl3-k45", 640), [1, 2, 3, 4]);
        assert_eq!(spark_worlds("qwen4:nvfp4", 640), [1, 2, 3, 4, 6]);
        assert!(matches!(spark_recipe("unknown:fp8", 2048, 4),
            Err(SparkRecipeRefusal::UnknownPackage(_))));
    }

    #[test]
    fn package_layouts_follow_the_packagers() {
        // Only exact-even or explicitly qualified uneven kernels are admitted.
        assert_eq!(spark_worlds("mimo:fp8", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:fp8", 640), [1, 2, 3, 4, 5]);
        assert_eq!(spark_worlds("glm:exl3-k34", 2048), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(spark_worlds("qwen4:exl3-k45", 640), [1, 2, 3, 4]);
        assert_eq!(stored_slice(2048, 128, 6), Some(384));
        assert_eq!(stored_slice(2048, 32, 6), Some(384));
        assert_eq!(stored_slice(2304, 128, 4), Some(640));
        assert_eq!(stored_slice(640, 128, 6), None);
        assert_eq!(stored_slice(2048, 128, 0), None);
        assert_eq!(spark_worlds("qwen4:nvfp4", 640), [1, 2, 3, 4, 6]);
        assert_eq!(stored_slice(640, 16, 6), Some(128));
        assert_eq!(stored_slice(2048, 16, 6), Some(384));
    }
}
