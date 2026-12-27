//! Multi-family planning coordinator (Layer 3): binds the complete family
//! registry onto `cuteafd-loader-plan` and owns multi-family dispatch.
pub mod exlr8_dispatch;
pub mod experts;
pub mod family_registry;
pub mod files;
pub use cuteafd_loader_placement::plan::inputs;
pub mod launch;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod testing;

use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_plan::plan::{
    exlr8_native_plan::NativePlan, PlanError, PlanInput, PlanOptions, PlanReport, PlanTimings,
};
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

pub fn exlr8_native_plan(
    input: &PlanInput,
    selected: &str,
    options: &PlanOptions,
    speculator: &str,
) -> anyhow::Result<NativePlan> {
    exlr8_native_plan_with_timings(input, selected, options, speculator).0
}

pub fn exlr8_native_plan_with_timings(
    input: &PlanInput,
    selected: &str,
    options: &PlanOptions,
    speculator: &str,
) -> (anyhow::Result<NativePlan>, PlanTimings) {
    input.with_timings(options, || exlr8_dispatch::native_plan_of(input, selected, options, speculator))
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
    mod identity {
        mod tests {
            use anyhow::Result;
            use cuteafd_loader_placement::plan::checkpoint::identity::*;
            use serde_json::json;
            include!("../moved_placement_tests/plan_checkpoint_identity_tests.rs");
        }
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
mod exlr8 {
    use anyhow::Result;
    use cuteafd_loader_placement::plan::exlr8::*;
    use cuteafd_loader_plan::plan::exlr8_native_plan::*;
    include!("../moved_placement_tests/exlr8_tests.rs");
    mod native_tests;
    mod v4 {
        use anyhow::Result;
        use cuteafd_loader_placement::plan::exlr8::v4::*;
        include!("../moved_placement_tests/exlr8_v4_tests.rs");
    }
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
            ("bailing_moe_v3_vl", "BailingMoeV3VlForConditionalGeneration"),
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

    /// Three checkpoints share one `model_type`. Every place that tells them apart must agree on each.
    #[test]
    fn every_detection_site_tells_the_ling_models_apart() {
        use cuteafd_loader_ling3::families::ling3::Ling3Config;
        use cuteafd_loader_ling33::families::ling33::{testing::fixture, Ling33Config};
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel, LING33_DRAFTER};
        use cuteafd_loader_plan::plan::expert_catalog;
        for (name, model, id, served) in [
            ("Ling-3.2-flash (", LingModel::Flash32, "ling3", true),
            ("Ling-3.3-flash @", LingModel::Flash33, "ling33", true),
            ("Ling-3.3-flash-dspark @", LingModel::Drafter33, "dspark", false),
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
            assert_eq!(ling_model(&config), Some(model), "{name}");
            assert_eq!(header_policy::detect_family_id(&config), Some(id), "{name}");
            assert_eq!(header_policy::is_ling_family(id), served, "{name}");
            assert_eq!(header_policy::lm_head_stems(&config), served.then_some(&["lm_head"][..]), "{name}");
            assert_eq!(header_policy::detect_header_family(&config),
                (id == "ling33").then_some(header_policy::HeaderFamily::Ling33), "{name}");
            assert_eq!(header_policy::fitq2_forms(&config).input_rotated_head, id == "ling33", "{name}");
            assert_eq!([Ling3Config::detect(&config), Ling33Config::detect(&config)], [id == "ling3", id == "ling33"], "{name}");
            assert_eq!([Ling3Config::from_hf(&config).is_ok(), Ling33Config::from_hf(&config).is_ok()],
                [id == "ling3", id == "ling33"], "{name}");
            let detected = family_registry::registry().iter().filter(|family| family.detect(&checkpoint))
                .map(|family| family.id()).collect::<Vec<_>>();
            assert_eq!(detected, [id], "{name}");
            // DeepSeek V4.1 takes any `text_config`, after every other family was asked.
            let catalog_owners = family_registry::registry().iter().map(|family| (family.id(), family))
                .filter(|(owner, family)| *owner != "deepseek_v41" && family.matches_expert_catalog_config(&config))
                .map(|(owner, _)| owner).collect::<Vec<_>>();
            assert_eq!(catalog_owners, [id], "{name}");

            let activations = header_policy::fp8_routed_activations(&checkpoint).unwrap();
            let routed = header_policy::ling_routed_meta(&config).unwrap();
            assert_eq!((activations.len(), routed.is_some()), if served { (72, true) } else { (0, false) }, "{name}");
            if id == "ling33" {
                let cfg = Ling33Config::from_hf(&config).unwrap();
                for layer in cfg.first_dense..cfg.layers {
                    assert_eq!(Some(activations[layer]), cfg.activation(layer, false), "layer {layer}");
                }
            }

            // Only a Ling model to serve stops at a header that failed its check.
            let failed = expert_catalog::expert_catalog_from_checkpoint_with_families(
                &checkpoint, &Err("bad header".into()), family_registry::registry()).err().unwrap().to_string();
            assert_eq!(failed, if served { "bad header" } else { LING33_DRAFTER }, "{name}");

            let line = launch::describe(&config).map(|line| line.family);
            let opened = family_registry::detect(&checkpoint).unwrap().open(&checkpoint).err().map(|error| error.0);
            match model {
                LingModel::Flash32 => assert_eq!(line.unwrap(), "ling3"),
                LingModel::Flash33 => {
                    assert_eq!(line.unwrap(), "ling33");
                    // The vendor's checkpoint is served, so what stops this one is that it has no headers.
                    let error = opened.unwrap();
                    assert!(error.starts_with("the checkpoint lacks "), "{error}");
                }
                LingModel::Drafter33 => {
                    assert_eq!(line.unwrap_err().to_string(), LING33_DRAFTER);
                    assert_eq!(opened.unwrap(), LING33_DRAFTER);
                }
            }
        }
    }
}
