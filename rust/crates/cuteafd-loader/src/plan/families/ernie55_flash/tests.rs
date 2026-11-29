use super::*;
use crate::plan::checkpoint::{CheckpointView, CoreView};
use crate::plan::{testing, PlanInput, PlanOptions};
use cuteafd_core::memory_layout::{DeviceKind, MemoryLayout};

const REVISION: &str = "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423";
const VIEWS: [CoreView; 4] = [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact];

/// The published MC snapshot under `CUTEAFD_DEPLOYMENT_TEST_HF_HOME` (read only).
fn snapshot() -> std::path::PathBuf {
    let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required");
    let snap = std::path::PathBuf::from(home)
        .join("hub/models--wrldsuksgo2mars--ERNIE-5.5-Flash-Preview-EXL3-K4-MC/snapshots").join(REVISION);
    assert!(snap.is_dir(), "missing {}", snap.display());
    snap
}

#[test]
fn ernie55_flash_family_descriptor() {
    let family = crate::plan::family::registry().iter().copied().find(|f| f.id() == "ernie55_flash")
        .expect("ernie55_flash is registered");
    assert_eq!(family.runtime(), RuntimeStatus::Planned);
    assert!(matches!(family.decode_lanes(), crate::plan::decode_lanes::LaneSupport::One { .. }));
    assert_eq!(family.decode_rows().max_for_gpus(2), DECODE_ROWS);
    assert_eq!(family.decode_rows().native_draft_block, 7);
    assert!(family.optional(Component::Speculator) && family.optional(Component::SpeculatorExpert));
    assert!(!family.optional(Component::RoutedExpert) && !family.optional(Component::Attention));
    assert!(family.eager_expert_header("model.layers.1.block_sparse_moe.experts.0.w1.trellis"));
    assert!(!family.eager_expert_header("model.layers.1.block_sparse_moe.experts.1.w1.trellis"));
    assert_eq!(DraftOwnership::selected("ernie55_flash", "dspark"), DraftOwnership::BundledDspark);
    // Detection is config-only and unique across the registry.
    let checkpoint = Checkpoint { view: None, snapshot: "/model".into(),
        config: crate::families::ernie55_flash::tests::published(), quantize_config: None,
        weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
    assert_eq!(crate::plan::family::detect(&checkpoint).map(|f| f.id()), Some("ernie55_flash"));
    assert_eq!(crate::plan::family::registry().iter().filter(|f| f.detect(&checkpoint)).count(), 1);
}

#[test]
fn tensor_roles_follow_the_reference_contract() {
    let cfg = Ernie55FlashConfig::from_hf(&crate::families::ernie55_flash::tests::published()).unwrap();
    let contract = weights::contract(&cfg);
    // kv_b_proj, embeddings, the head, routers, indexers and mHC never convert in fp8-compact.
    for name in ["model.layers.7.self_attn.kv_b_proj.weight", "lm_head.weight", "model.embed_tokens.weight",
        "model.layers.1.block_sparse_moe.gate.weight", "model.layers.7.self_attn.core_attention.indexer.wq_b.weight",
        "model.layers.1.mlp_hyper_connection.mapping_proj.weight", "model.mtp.markov_head.markov_w1.weight"] {
        assert!(contract.contains_key(name), "{name}");
        assert!(!weights::fp8_role(name).supported, "{name}");
        assert!(weights::core_contract(crate::plan::format::split_stem(name).0).is_none(), "{name}");
    }
    for name in ["model.layers.1.self_attn.linear_q_up_proj.weight", "model.layers.1.self_attn.linear_o_group_proj",
        "model.layers.7.self_attn.kv_a_proj_with_mqa.weight", "model.layers.1.block_sparse_moe.shared_experts.w2.weight"] {
        assert!(weights::fp8_role(name).supported, "{name}");
    }
    // The dSpark drafter core stays native in fp8-compact: never derived, refused if named.
    for name in ["model.mtp.feature_projection.weight", "model.mtp.2.block_sparse_moe.shared_experts.w2.weight",
        "model.mtp.0.self_attn.linear_o_group_proj"] {
        assert!(ERNIE55_FLASH.fp8_native_tensor(&serde_json::Value::Null, name), "{name}");
        assert!(!weights::fp8_role(name).supported, "{name}");
    }
    for stem in ["model.mtp.feature_projection", "model.mtp.0.self_attn.linear_o_group_proj.groups.7"] {
        assert!(weights::core_contract(stem).is_some(), "{stem} is compact-view core");
    }
    assert!(!ERNIE55_FLASH.fp8_native_tensor(&serde_json::Value::Null, "model.layers.1.self_attn.linear_q_up_proj.weight"));
    assert_eq!(weights::fp8_role("model.layers.7.self_attn.kv_a_proj_with_mqa.weight").stored_shape([576, 4096]).unwrap(), [640, 4096]);
    use weights::Share;
    assert_eq!(weights::share(&cfg, "model.layers.14.self_attn.kv_b_proj.weight", 2), Share::Owner(1));
    assert_eq!(weights::share(&cfg, "model.layers.7.self_attn.core_attention.indexer.wk.weight", 2), Share::Owner(0));
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_kv_proj.weight", 2), Share::Replicated);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_q_up_proj.weight", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_o_group_proj.groups.3.trellis", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.layers.7.self_attn.core_attention.indexer.linear_gate.weight", 2), Share::Optional);
    assert_eq!(weights::share(&cfg, "model.embed_tokens.weight", 2), Share::Entry);
    assert_eq!(weights::share(&cfg, "lm_head.weight", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "lm_head.weight", 1), Share::Owner(0));
}

fn plan_view(view: CoreView, rtx: usize, sparks: usize) -> crate::plan::PlanReport {
    plan_view_onboard(view, rtx, sparks, None)
}

fn plan_view_onboard(view: CoreView, rtx: usize, sparks: usize, onboard: Option<crate::placement::OnboardSetting>)
    -> crate::plan::PlanReport {
    let selected = CheckpointView::select(&snapshot(), view).unwrap();
    let input = testing::BudgetedPlanInput::from_checkpoint(Checkpoint::open_view(&selected).unwrap());
    let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.host_cache_bytes = Some(0);
    layout.onboard = onboard;
    input.plan(&options).unwrap()
}

fn gib(bytes: u64) -> f64 { bytes as f64 / (1u64 << 30) as f64 }

/// Every device fits its capacity; returns per-device used GiB.
fn device_fit(layout: &MemoryLayout) -> Vec<(String, f64)> {
    layout.devices.iter().map(|device| {
        assert!(device.used_bytes() <= device.capacity_bytes, "{} over capacity: {:?}", device.name(), device.items);
        (device.name(), gib(device.used_bytes()))
    }).collect()
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_views_classify_every_tensor() {
    for view in VIEWS {
        let selected = CheckpointView::select(&snapshot(), view).unwrap();
        let input = PlanInput::open_view(&selected).unwrap();
        let checkpoint = input.checkpoint();
        let model = Model::open(checkpoint).unwrap();
        // kv_b_proj is native BF16 in every view and never converted.
        for layer in model.cfg.mla_layers() {
            let name = format!("model.layers.{layer}.self_attn.kv_b_proj.weight");
            assert_eq!(checkpoint.header(&name).unwrap().dtype, cuteafd_core::DType::Bf16, "{view} {name}");
            assert!(!checkpoint.converts_to_fp8(&name), "{view} {name}");
        }
        let core_bits: std::collections::BTreeSet<_> = model.core.values().map(|p| p.bits).collect();
        match view {
            CoreView::K8Compact => assert_eq!(core_bits, [8].into()),
            CoreView::K6Compact => assert_eq!(core_bits, [6].into()),
            _ => assert!(model.core.is_empty()),
        }
        // The MC manifest's 3,412 compact core members are 853 EXL3 projections
        // (o-groups split 8 ways); the original lists 573 native matrices.
        if view.compact() { assert_eq!(model.core.len(), 853, "{view}"); }
        // fp8-compact converts the target's 539 original core matrices; the 34
        // dSpark drafter core matrices stay at checkpoint precision.
        let converted = checkpoint.view.as_ref().unwrap().fp8_tensors().iter()
            .filter(|name| checkpoint.converts_to_fp8(name)).count();
        assert_eq!(converted, if view == CoreView::Fp8Compact { 539 } else { 0 }, "{view}");
        let drafter = ["model.mtp.feature_projection.weight", "model.mtp.0.self_attn.linear_q_up_proj.weight",
            "model.mtp.1.self_attn.linear_o_group_proj", "model.mtp.2.block_sparse_moe.shared_experts.w2.weight"];
        for name in drafter {
            assert!(!checkpoint.converts_to_fp8(name), "{view} {name}");
            let stem = crate::plan::format::split_stem(name).0;
            if view.compact() {
                // The stored compact views keep their own drafter trellis core.
                let bits = if view == CoreView::K8Compact { 8 } else { 6 };
                let exl3 = stem.strip_suffix(".linear_o_group_proj")
                    .map_or_else(|| stem.to_owned(), |a| format!("{a}.linear_o_group_proj.groups.0"));
                assert_eq!(model.core.get(&exl3).map(|p| p.bits), Some(bits), "{view} {name}");
            } else {
                // original and fp8-compact read the same native BF16 drafter tensor.
                assert_eq!(checkpoint.header(name).unwrap().dtype, cuteafd_core::DType::Bf16, "{view} {name}");
            }
        }
        if view.compact() {
            assert_eq!(model.core.keys().filter(|stem| stem.starts_with("model.mtp.")).count(), 55, "{view}");
        }
        let target = "model.layers.1.self_attn.linear_q_up_proj.weight";
        assert_eq!(checkpoint.converts_to_fp8(target), view == CoreView::Fp8Compact, "{view}");
        assert_eq!(model.expert_bits, 4);
        assert_eq!(model.experts.target.len(), 42);
        assert_eq!(model.experts.draft.len(), 3);
        assert_eq!(model.experts.target_bytes() + 42 * 512 * 3 * 4, 135_820_210_176, "{view}");

        let report = input.plan(&PlanOptions::default()).unwrap();
        assert_eq!(report.family.as_deref(), Some("ernie55_flash"));
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(report.config_error.is_none(), "{view}: {:?}", report.config_error);
        assert!(report.unclassified.is_empty(), "{view}: {:?}", report.unclassified);
        for component in &report.components {
            assert_eq!(component.rejected, 0, "{view} {:?}: {:?}", component.component, component.rejections);
        }
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_two_rtx_zero_sparks_fit_each_view() {
    for view in VIEWS {
        let report = plan_view(view, 2, 0);
        let layout = report.memory_layout.as_ref().unwrap();
        assert!(!layout.devices.is_empty(), "{view}: {:?}", report.hints);
        let used = device_fit(layout);
        eprintln!("ernie55 2x RTX + 0 Sparks {view}: pool {} tokens, {used:?}", layout.pool_tokens);
        assert_eq!(report.attention_placement, crate::placement::AttentionPlacement::Layers);
        assert_eq!(report.onboard_layers, Some(42));
        if view != CoreView::Original { assert!(layout.pool_tokens >= 2 << 20, "{view}: {}", layout.pool_tokens); }
        // Planned: a layout, never a serving claim.
        assert!(!report.fits && !report.placement_supported);
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_one_rtx_one_to_eight_sparks_fit() {
    for sparks in 1..=8 {
        let report = plan_view(CoreView::K8Compact, 1, sparks);
        let layout = report.memory_layout.as_ref().unwrap();
        assert!(!layout.devices.is_empty(), "{sparks} Sparks: {:?}", report.hints);
        let used = device_fit(layout);
        eprintln!("ernie55 1x RTX + {sparks} Sparks k8: pool {}, onboarded {:?}, {used:?}",
            layout.pool_tokens, report.onboard_layers);
        assert!(layout.pool_tokens >= 2 << 20);
        let ranks = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).count();
        assert_eq!(ranks, sparks);
        let onboarded = report.onboard_layers.unwrap();
        assert!(onboarded > 0 && onboarded < 42, "{onboarded}");
        // The Spark ranks hold exactly the slices of every layer the RTX does not.
        let model = Model::open(&Checkpoint::open_view(&CheckpointView::select(&snapshot(), CoreView::K8Compact).unwrap()).unwrap()).unwrap();
        let spark: u64 = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark)
            .flat_map(|d| &d.items).filter(|i| i.category == cuteafd_core::memory_layout::Category::Experts)
            .map(|i| i.bytes).sum();
        let left: Vec<_> = model.cfg.routed_layers()[onboarded..].to_vec();
        let expected: u64 = left.iter().map(|l| { let e = model.experts.target[l]; e.sliced + sparks as u64 * e.replicated }).sum();
        assert_eq!(spark, expected, "{sparks} Sparks rank sum");
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_spark_only_experts_need_two_sparks() {
    // RTX_EXPERT_LAYERS=0: every routed layer on the Sparks (Spark-scaling cards).
    let zero = Some(crate::placement::OnboardSetting::Layers(0));
    let one = plan_view_onboard(CoreView::K8Compact, 1, 1, zero);
    let layout = one.memory_layout.as_ref().unwrap();
    assert!(layout.devices.iter().any(|d| d.kind == DeviceKind::Spark && d.used_bytes() > d.capacity_bytes),
        "126.49 GiB of routed experts cannot fit one Spark");
    for sparks in 2..=8 {
        let report = plan_view_onboard(CoreView::K8Compact, 1, sparks, zero);
        let used = device_fit(report.memory_layout.as_ref().unwrap());
        eprintln!("ernie55 1x RTX + {sparks} Sparks k8, RTX_EXPERT_LAYERS=0: {used:?}");
        assert_eq!(report.onboard_layers, Some(0));
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_refuses_unplanned_layouts() {
    for (rtx, sparks, needle) in [(1, 0, "one RTX cannot hold"), (2, 2, "2 RTX + 2 Sparks")] {
        let report = plan_view(CoreView::K8Compact, rtx, sparks);
        assert!(report.memory_layout.as_ref().unwrap().devices.is_empty());
        assert!(report.hints.iter().any(|h| h.what.contains(needle)), "{rtx}x{sparks}: {:?}", report.hints);
    }
    let mut options = testing::SimCluster::rtx_pro(2, 0).plan_options();
    options.attention_placement = Some(crate::placement::AttentionPlacement::Heads);
    let input = testing::BudgetedPlanInput::open(&snapshot()).unwrap();
    let report = input.plan(&options).unwrap();
    assert!(report.hints.iter().any(|h| h.what.contains("attention placement heads")), "{:?}", report.hints);
}
