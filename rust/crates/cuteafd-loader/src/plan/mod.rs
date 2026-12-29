//! Multi-family planning coordinator (Layer 3): binds the complete family
//! registry onto `cuteafd-loader-plan` and owns multi-family dispatch.
pub mod experts;
pub mod family_registry;
pub mod files;
pub use cuteafd_loader_placement::plan::inputs;
pub mod launch;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod testing;

use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_plan::plan::{PlanError, PlanInput, PlanOptions, PlanReport};
use std::path::Path;

pub fn open(snapshot: &Path) -> anyhow::Result<PlanInput> {
    PlanInput::open_with_families(snapshot, family_registry::registry())
}

pub fn open_view(view: &CheckpointView) -> anyhow::Result<PlanInput> {
    PlanInput::open_view_with_families(view, family_registry::registry())
}

pub fn from_checkpoint(checkpoint: Checkpoint) -> PlanInput {
    PlanInput::from_checkpoint_with_families(checkpoint, family_registry::registry())
}

pub fn plan(snapshot: &Path, options: &PlanOptions) -> Result<PlanReport, PlanError> {
    open(snapshot)
        .map_err(|error| error.context(format!("reading checkpoint at {}", snapshot.display())))?
        .plan(options)
}

pub fn plan_spark_count(
    snapshot: &Path,
    options: &PlanOptions,
    available: usize,
    explicit: Option<usize>,
) -> Result<PlanReport, PlanError> {
    let input = open(snapshot)
        .map_err(|error| error.context(format!("reading checkpoint at {}", snapshot.display())))?;
    cuteafd_loader_plan::plan::plan_spark_count_of(&input, options, available, explicit)
}

pub fn plan_preferred(snapshot: &Path, options: &PlanOptions) -> Result<PlanReport, PlanError> {
    plan_spark_count(snapshot, options, options.placement.spark_ranks(), None)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod attention_precision {
    include!("../moved_plan_tests/plan_attention_precision_tests.rs");
}

#[cfg(test)]
mod checkpoint {
    mod tests {
        use anyhow::Result;
        use cuteafd_loader_placement::plan::checkpoint::*;
        use serde_json::json;
        include!("../moved_placement_tests/plan_checkpoint_tests.rs");
    }
    mod mc {
        use anyhow::Result;
        use cuteafd_loader_placement::plan::checkpoint::mc::*;
        use std::collections::BTreeMap;
        include!("../moved_placement_tests/mc_family_tests.rs");
    }
}

#[cfg(test)]
mod decode_lanes {
    include!("../moved_plan_tests/plan_decode_lanes_tests.rs");
}

#[cfg(test)]
mod decode_rows {
    include!("../moved_plan_tests/plan_decode_rows_tests.rs");
}

#[cfg(test)]
mod deployment {
    include!("../moved_plan_tests/plan_deployment_tests.rs");
}

#[cfg(test)]
mod layout {
    mod family_tests;
    mod draft_prefix_tests;
    mod mimo {
        mod program_inventory_tests {
            include!("../plan/layout/mimo_programs_tests.rs");
        }
    }
    mod spark_slots {
        include!("../moved_plan_tests/plan_layout_spark_slots_tests.rs");
    }
}

#[cfg(test)]
mod spark_executions {
    include!("../moved_plan_tests/plan_spark_executions_tests.rs");
}

#[cfg(test)]
mod spark_range {
    include!("../moved_plan_tests/plan_spark_range_tests.rs");
}

#[cfg(test)]
mod testing_template_measurements {
    use super::testing::BudgetedPlanInput;
    use cuteafd_loader_kimi_k3::plan::testing::{write_kimi_complete_headers, write_kimi_installed_inventory};
    use cuteafd_loader_placement::plan::testing::{
        install_step5_exl3_rtx_package, step5_native_manifest, write_muse_exl3_capacities,
        write_muse_spark_complete_headers, write_step5_complete_headers,
    };
    use cuteafd_loader_plan::plan::testing::SimCluster;
    use serde_json::Value;
    use std::path::Path;
    include!("../moved_plan_tests/plan_testing_template_measurements.rs");
}

#[cfg(test)]
mod policy_lockstep_tests {
    use super::{family_registry, launch};
    use cuteafd_loader_placement::plan::checkpoint::header_policy;
    use cuteafd_loader_plan::plan::family_policy;

    #[test]
    fn family_policy_matches_registry_one_for_one() {
        let mut reg_ids: Vec<&str> = family_registry::registry().iter().map(|f| f.id()).collect();
        reg_ids.sort_unstable();
        for family in family_registry::registry() {
            let policy = family_policy::FAMILY_POLICIES.iter().find(|p| p.id == family.id())
                .unwrap_or_else(|| panic!("missing FAMILY_POLICIES entry for {}", family.id()));
            assert_eq!(policy.id, family.id());
            assert_eq!(policy.decode_lanes, family.decode_lanes(), "decode_lanes drift for {}", family.id());
            assert_eq!(policy.decode_rows, family.decode_rows(), "decode_rows drift for {}", family.id());
            assert_eq!(policy.spark_decode, family.spark_decode(), "spark_decode drift for {}", family.id());
        }
        assert_eq!(family_policy::FAMILY_POLICIES.len(), reg_ids.len(), "FAMILY_POLICIES count != registry count");
        for entry in family_policy::FAMILY_POLICIES {
            assert!(reg_ids.binary_search(&entry.id).is_ok(), "orphan FAMILY_POLICIES entry {}", entry.id);
        }
    }

    #[test]
    fn header_policy_matches_registry_eager_native_core_headers() {
        for (model_type, architecture) in [
            ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
            ("glm5_next", "Glm5NextForConditionalGeneration"),
            ("glm_loop", "GlmLoopForConditionalGeneration"),
            ("muse_glimmer", "MuseGlimmerForConditionalGeneration"),
            ("muse_spark", "MuseSparkForConditionalGeneration"),
            ("ergo", "ErgoForCausalLM"),
            ("mistral_large4", "MistralLarge4ForConditionalGeneration"),
            ("step5", "Step5ForConditionalGeneration"),
            ("kimi_k3", "KimiK3ForConditionalGeneration"),
            ("deepseek_v4", "DeepseekV4ForCausalLM"),
            ("deepseek_v41", "DeepseekV41ForCausalLM"),
            ("mimo_v2_flash", "MiMoV2FlashForCausalLM"),
            ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
            ("qwen4_moe", "Qwen4MoeForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("hy_v4_vl", "HYV4VLForConditionalGeneration"),
            ("hy_v4_flash", "HYV4FlashForConditionalGeneration"),
            ("minimax_m3", "MiniMaxM3SparseForConditionalGeneration"),
            ("inkling2", "Inkling2ForConditionalGeneration"),
            ("inkling2_loop", "Inkling2LoopForConditionalGeneration"),
            ("ernie5_5_moe", "Ernie5_5_MoeForCausalLM"),
            ("lfm3", "Lfm3ForCausalLM"),
        ] {
            let cfg = serde_json::json!({"model_type": model_type, "architectures": [architecture]});
            let cp = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
                view: None,
                snapshot: std::path::PathBuf::new(),
                config: cfg.clone(),
                quantize_config: None,
                weight_map: std::collections::BTreeMap::new(),
                tensors: Vec::new(),
                missing_shards: Vec::new(),
                shard_bytes: 0,
            };
            let family = family_registry::detect(&cp)
                .unwrap_or_else(|| panic!("registry did not detect ({model_type}, {architecture})"));
            assert_eq!(
                header_policy::detect_family_id(&cfg),
                Some(family.id()),
                "header_policy::detect_family_id drift for {model_type} ({})",
                family.id(),
            );
            assert!(
                header_policy::lm_head_stems(&cfg).is_some(),
                "header_policy::lm_head_stems missing for {model_type} ({})",
                family.id(),
            );
            assert_eq!(
                header_policy::eager_native_core_headers(&cfg),
                family.eager_native_core_headers(),
                "header_policy drift for {model_type} ({})",
                family.id(),
            );
        }
        // Structural NemoChonk params.json detection (no model_type / architectures).
        let nemochonk_cfg = cuteafd_loader_nemochonk::plan::families::nemochonk::tests::tiny_params_json();
        let nemochonk_cp = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
            view: None,
            snapshot: std::path::PathBuf::new(),
            config: nemochonk_cfg.clone(),
            quantize_config: None,
            weight_map: std::collections::BTreeMap::new(),
            tensors: Vec::new(),
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        let nemochonk = family_registry::detect(&nemochonk_cp).expect("registry did not detect structural NemoChonk");
        assert_eq!(nemochonk.id(), "nemochonk");
        assert_eq!(header_policy::detect_family_id(&nemochonk_cfg), Some("nemochonk"));
        assert_eq!(header_policy::lm_head_stems(&nemochonk_cfg), Some(&["output"][..]));
        assert_eq!(header_policy::eager_native_core_headers(&nemochonk_cfg), nemochonk.eager_native_core_headers());
        // Ling-3.3-flash detection requires index_compress_ratio > 1 alongside bailing_moe_v3_vl.
        let ling33_cfg = serde_json::json!({
            "model_type": "bailing_moe_v3_vl",
            "architectures": ["BailingMoeV3VlForConditionalGeneration"],
            "text_config": {"index_compress_ratio": 4}
        });
        let ling33_cp = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
            view: None,
            snapshot: std::path::PathBuf::new(),
            config: ling33_cfg.clone(),
            quantize_config: None,
            weight_map: std::collections::BTreeMap::new(),
            tensors: Vec::new(),
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        let ling33 = family_registry::detect(&ling33_cp).expect("registry did not detect Ling-3.3-flash");
        assert_eq!(ling33.id(), "ling33");
        assert_eq!(header_policy::detect_family_id(&ling33_cfg), Some("ling33"));
        assert_eq!(header_policy::lm_head_stems(&ling33_cfg), Some(&["lm_head"][..]));
        assert_eq!(header_policy::eager_native_core_headers(&ling33_cfg), ling33.eager_native_core_headers());
    }

    #[test]
    fn launch_describe_matches_family_launch_description_for_all_fixtures() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/launch-families.json")).unwrap();
        for case in fixtures.as_array().unwrap() {
            let cfg = &case["config"];
            let expected = launch::describe(cfg);
            let from_reg = family_registry::registry()
                .iter()
                .find_map(|f| f.launch_description(cfg).ok());
            match expected {
                Ok(desc) => assert_eq!(from_reg, Some(desc), "launch_description drift for {}", case["name"]),
                Err(_) => assert!(from_reg.is_none(), "unexpected Ok for invalid fixture {}", case["name"]),
            }
        }
    }

    /// Three checkpoints share one `model_type`. Every place that tells them apart must agree on each,
    /// accepting Ling-3.3-flash and refusing retired Ling-3.2-flash and the drafter.
    #[test]
    fn every_detection_site_tells_the_ling_models_apart() {
        use cuteafd_loader_ling33::families::ling33::{testing::fixture, Ling33Config};
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel, LING33_DRAFTER};
        use cuteafd_loader_plan::plan::expert_catalog;
        for (name, model, id, served) in [
            ("Ling-3.2-flash (", None, None, false),
            ("Ling-3.3-flash @", Some(LingModel::Flash33), Some("ling33"), true),
            ("Ling-3.3-flash-dspark @", Some(LingModel::Drafter33), Some("dspark"), false),
        ] {
            let config = fixture(name);
            let checkpoint = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
                view: None,
                snapshot: std::path::PathBuf::new(),
                config: config.clone(),
                quantize_config: None,
                weight_map: std::collections::BTreeMap::new(),
                tensors: Vec::new(),
                missing_shards: Vec::new(),
                shard_bytes: 0,
            };
            assert_eq!(ling_model(&config), model, "{name}");
            assert_eq!(header_policy::detect_family_id(&config), id, "{name}");
            assert_eq!(id.is_some_and(header_policy::is_ling_family), served, "{name}");
            assert_eq!(header_policy::lm_head_stems(&config), served.then_some(&["lm_head"][..]), "{name}");
            assert_eq!(header_policy::detect_header_family(&config),
                served.then_some(header_policy::HeaderFamily::Ling33), "{name}");
            assert_eq!(header_policy::fitq2_forms(&config).input_rotated_head, served, "{name}");
            assert_eq!(Ling33Config::detect(&config), served, "{name}");
            assert_eq!(Ling33Config::from_hf(&config).is_ok(), served, "{name}");
            let detected = family_registry::registry().iter().filter(|family| family.detect(&checkpoint))
                .map(|family| family.id()).collect::<Vec<_>>();
            assert_eq!(detected, id.into_iter().collect::<Vec<_>>(), "{name}");
            // DeepSeek V4.1 takes any `text_config`, after every other family was asked.
            let catalog_owners = family_registry::registry().iter().map(|family| (family.id(), family))
                .filter(|(owner, family)| *owner != "deepseek_v41" && family.matches_expert_catalog_config(&config))
                .map(|(owner, _)| owner).collect::<Vec<_>>();
            assert_eq!(catalog_owners, id.into_iter().collect::<Vec<_>>(), "{name}");

            let activations = header_policy::fp8_routed_activations(&checkpoint).unwrap();
            assert_eq!(activations.len(), if served { 72 } else { 0 }, "{name}");
            if served {
                let cfg = Ling33Config::from_hf(&config).unwrap();
                for layer in cfg.first_dense..cfg.layers {
                    assert_eq!(Some(activations[layer]), cfg.activation(layer, false), "layer {layer}");
                }
            }

            let failed = expert_catalog::expert_catalog_from_checkpoint_with_families(
                &checkpoint, &Err("bad header".into()), family_registry::registry()).err().unwrap().to_string();
            let line = launch::describe(&config).map(|line| line.family);
            match model {
                None => {
                    assert!(family_registry::detect(&checkpoint).is_none(), "{name}");
                    assert!(line.unwrap_err().to_string().contains("Ling-3.2-flash is no longer supported"), "{name}");
                    assert!(failed.contains("Ling-3.2-flash is no longer supported"), "{failed}");
                }
                Some(LingModel::Flash33) => {
                    assert_eq!(failed, "bad header");
                    assert_eq!(line.unwrap(), "ling33");
                    let opened = family_registry::detect(&checkpoint).unwrap().open(&checkpoint).err().map(|error| error.0).unwrap();
                    assert!(opened.starts_with("the checkpoint lacks "), "{opened}");
                }
                Some(LingModel::Drafter33) => {
                    assert_eq!(failed, LING33_DRAFTER);
                    assert_eq!(line.unwrap_err().to_string(), LING33_DRAFTER);
                    let opened = family_registry::detect(&checkpoint).unwrap().open(&checkpoint).err().map(|error| error.0).unwrap();
                    assert_eq!(opened, LING33_DRAFTER);
                }
            }
        }
    }
}
