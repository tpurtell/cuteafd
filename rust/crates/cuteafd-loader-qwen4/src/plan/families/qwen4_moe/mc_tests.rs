//! MC EXL3 quants of Qwen4-35B-A3B over a synthetic checkpoint in the #607 contract: MCG,
//! MUL1 and FITQ K4 experts, MCG and MUL1 K2, each with the MTP routed experts in
//! source BF16 fused stacks (no engine path: DFlash2 speculates). The loader, catalog,
//! plan and the QwenMoe recipe's EXL3 routed owners at CORE_VIEW=original on 1 and 2 RTX,
//! the K8/K6 compact trellis core views' header inventory and plan acceptance, and
//! fp8-compact's block-FP8 keep-list (#613).
use super::*;
use crate::{families::qwen4::moe_fp8::InventoryError, families::qwen4::moe_fp8::Publication, families::qwen4::moe_fp8::Qwen4MoeMc};
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use cuteafd_loader_plan::{plan::PlanInput, plan::PlanOptions};
use crate::plan::testing;

const CODEBOOKS: [&str; 3] = ["mcg", "mul1", "fitq"];

/// One MC quant: codebook, target-layer routed width, the decoder tiers the catalog
/// resolves and the routed package the plan selects.
pub(super) struct Quant {
    pub(super) codebook: &'static str,
    pub(super) bits: usize,
    pub(super) tiers: [usize; 2],
    pub(super) package: &'static str,
}

pub(super) const QUANTS: [Quant; 9] = [
    Quant { codebook: "mcg", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45-mul1" },
    Quant { codebook: "fitq", bits: 4, tiers: [4, 1046], package: "qwen4moe:exl3-k4q4k6-fitq" },
    Quant { codebook: "mcg", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23" },
    Quant { codebook: "mul1", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    // Uniform MCG/MUL1 K3 on the K2/K3 package's K3 tier (#796 C4), and uniform K5 on the K4/K5
    // package's K5 tier: the preferred pair follows the stored bits (review #2870).
    Quant { codebook: "mcg", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23" },
    Quant { codebook: "mul1", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    Quant { codebook: "mcg", bits: 5, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 5, tiers: [4, 5], package: "qwen4moe:exl3-k45-mul1" },
];

/// Representative distinct code paths for the standard merge tier: covers all three codebooks
/// (MCG, MUL1, FITQ), both K4/K5 and K2/K3 tier families, Spark-admitted vs `#630`-refused
/// packages, and FITQ A8-capable `t4/q4k6` storage.
/// Exhaustive all-9-quant Cartesian sweeps live in `mc_dev_tests.rs` (`--dev`).
const STANDARD_QUANTS: [Quant; 3] = [
    Quant { codebook: "mcg", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    Quant { codebook: "fitq", bits: 4, tiers: [4, 1046], package: "qwen4moe:exl3-k4q4k6-fitq" },
];

pub(super) fn spark_layouts(quant: &Quant) -> bool {
    matches!(quant.bits, 4 | 5)
}

pub(super) fn snapshot(codebook: &'static str, bits: usize) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, bits);
    dir
}

/// The K4 quants' decoder tiers: FITQ t4/q4k6, MCG/MUL1 K4/K5.
fn k4_tiers(codebook: &str) -> [usize; 2] {
    if codebook == "fitq" { [4, 1046] } else { [4, 5] }
}

#[test]
fn mc_configs_open_as_exl3_publications_and_keep_the_official_geometry() {
    for codebook in CODEBOOKS {
        let config = testing::qwen4_moe_mc_config(codebook, 4);
        assert_eq!(Qwen4MoeFp8::publication(&config).unwrap(), Publication::Exl3);
        let model = QWEN4_MOE.open(&Checkpoint { view: None, snapshot: "/model".into(), config: config.clone(),
            quantize_config: None, weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(),
            shard_bytes: 0 }).unwrap();
        assert_eq!((model.spec().family, model.spec().layers.len()), ("qwen4_moe", 40));
        assert!(model.spec().notes[0].contains("MC EXL3 K2/K3/K4"), "{:?}", model.spec().notes);
        // Unknown quantization methods and codebooks are refused before any header.
        let mut other = config.clone();
        other["quantization_config"]["codebook"] = "mcg2".into();
        assert!(Qwen4MoeFp8::configuration(&other).unwrap_err().to_string().contains("codebook"));
        other["quantization_config"] = serde_json::json!({"quant_method": "awq"});
        assert!(Qwen4MoeFp8::configuration(&other).unwrap_err().to_string().contains("quant_method"));
    }
}

#[test]
fn mc_original_view_inventory_accepts_the_contract_and_refuses_breaks() -> anyhow::Result<()> {
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook, 4);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let open = || Checkpoint::open_view(&view);
        let checkpoint = open()?;
        let mc = Qwen4MoeMc::from_checkpoint(&checkpoint)?;
        assert_eq!((mc.geometry.layers, mc.geometry.experts, mc.ple_table_rows), (40, 256, 160_003_584));
        assert!(mc.source_bytes.target_experts > 0 && mc.source_bytes.mtp_experts > 0, "{codebook}");
        assert_eq!(mc.source_bytes.ple_table_and_scale, mc.ple_table_bytes + 2);
        // The official FP8 inventory is not this publication.
        assert!(matches!(Qwen4MoeFp8::from_checkpoint(&checkpoint), Err(InventoryError::Config(m)) if m.contains("MC EXL3")));
        // A missing expert projection, a stray tensor beside the experts and a BF16 PLE table
        // (the only table qwen4moe_ple_fp8 reads is E4M3) are refused.
        let trellis = "model.language_model.layers.7.mlp.experts.200.down_proj.trellis";
        let mut broken = open()?;
        broken.tensors.retain(|t| t.meta.name != trellis);
        broken.weight_map.remove(trellis);
        assert!(matches!(Qwen4MoeMc::from_checkpoint(&broken), Err(InventoryError::Missing(n)) if n == trellis));
        let stray = "model.language_model.layers.7.mlp.experts.200.down_proj.weight";
        let mut broken = open()?;
        let mut extra = broken.tensors[0].clone();
        extra.meta.name = stray.into();
        broken.weight_map.insert(stray.into(), extra.shard.clone());
        broken.tensors.push(extra);
        broken.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        assert!(matches!(Qwen4MoeMc::from_checkpoint(&broken), Err(InventoryError::Unexpected(n)) if n == stray));
        let shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let mut broken = open()?;
        let at = broken.tensors.iter().position(|t| t.meta.name == shard).unwrap();
        broken.tensors[at].meta.dtype = cuteafd_core::DType::Bf16;
        assert!(matches!(Qwen4MoeMc::from_checkpoint(&broken), Err(InventoryError::Header { name, .. }) if name == shard));
        // The original view stores the whole keep-list in BF16.
        assert!(mc.core.is_empty() && mc.core_view == CoreView::Original);
    }
    Ok(())
}

/// K8/K6 compact views: the whole keep-list (lm_head, GDN qkv/z/out, attention q/k/v/index/o,
/// shared gate/up/down on every layer; 261 projections) is one trellis module per projection
/// at the view's width in the routed codebook, and everything else stays exactly as at the
/// original view. Missing, wrong-width and wrong-codebook core modules are refused.
#[test]
fn mc_compact_views_inventory_the_trellis_keep_list_and_refuse_breaks() -> anyhow::Result<()> {
    use crate::families::qwen4::core;
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
    for (codebook, declared) in [("mcg", cuteafd_loader_io::Exl3Codebook::Mcg), ("mul1", cuteafd_loader_io::Exl3Codebook::Mul1),
        ("fitq", cuteafd_loader_io::Exl3Codebook::Fitq)] {
        let dir = snapshot(codebook, 4);
        let original = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&CheckpointView::select(dir.path(),
            CoreView::Original)?)?)?;
        assert_eq!(core::expected(&original.geometry).len(), 1 + 30 * 6 + 10 * 8);
        let mut targets = Vec::new();
        for (compact, bits) in [(CoreView::K8Compact, 8), (CoreView::K6Compact, 6)] {
            let view = CheckpointView::select(dir.path(), compact)?;
            let open = || Checkpoint::open_view(&view);
            let mc = Qwen4MoeMc::from_checkpoint(&open()?)?;
            assert_eq!((mc.core_view, mc.codebook), (compact, declared));
            assert_eq!(mc.core.len(), 261, "{codebook} {compact}");
            let key = |width| if declared.is_fitq() && width == 6 { FITQ_Q4K6 } else { width };
            for (stem, projection) in &mc.core {
                assert_eq!((projection.bits, projection.codebook), (key(bits), declared), "{stem}");
                assert_eq!(Some(projection.shape), core::compact_core_shape(&mc.geometry, stem), "{stem}");
                assert_eq!(projection.split, cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole, "{stem}");
            }
            // Only the target core shrinks; experts, MTP, PLE and vision are the same bytes.
            assert!(mc.source_bytes.target < original.source_bytes.target, "{codebook} {compact}");
            assert_eq!((mc.source_bytes.target_experts, mc.source_bytes.mtp, mc.source_bytes.vision),
                (original.source_bytes.target_experts, original.source_bytes.mtp, original.source_bytes.vision));
            targets.push(mc.source_bytes.target);
            // A missing keep-list module is refused by name.
            let stem = "model.language_model.layers.3.self_attn.indexer.index_qk_proj";
            let mut broken = open()?;
            broken.tensors.retain(|t| !t.meta.name.starts_with(&format!("{stem}.")));
            broken.weight_map.retain(|name, _| !name.starts_with(&format!("{stem}.")));
            let error = Qwen4MoeMc::from_checkpoint(&broken).unwrap_err().to_string();
            assert!(error.contains(stem), "{error}");
            // A module at the other view's width is refused.
            let trellis = "model.language_model.layers.0.linear_attn.in_proj_z.trellis";
            let mut broken = open()?;
            let at = broken.tensors.iter().position(|t| t.meta.name == trellis).unwrap();
            let other = 14 - bits;
            broken.tensors[at].meta.shape[2] = 16 * other;
            broken.tensors[at].meta.byte_length = broken.tensors[at].meta.shape.iter().product::<usize>() as u64 * 2;
            if declared.is_fitq() {
                // A changed header first conflicts with its declared FITQ code.
                let stem = trellis.strip_suffix(".trellis").unwrap();
                let error = Qwen4MoeMc::from_checkpoint(&broken).unwrap_err().to_string();
                assert!(error.contains(stem) && error.contains("storage codebook") && error.contains("disagrees"), "{error}");
                // Make the code agree with the changed header to isolate the view guard.
                broken.quantize_config.as_mut().unwrap()["tensor_storage"][stem]["codebook"] =
                    declared.native_name(key(other)).into();
            }
            let error = Qwen4MoeMc::from_checkpoint(&broken).unwrap_err().to_string();
            assert!(error.contains(&format!("requires K{bits}")), "{error}");
            // The core shares the codebook the checkpoint declares for its experts.
            let mut broken = open()?;
            broken.config["quantization_config"]["codebook"] = if codebook == "mul1" { "mcg" } else { "mul1" }.into();
            let error = Qwen4MoeMc::from_checkpoint(&broken).unwrap_err().to_string();
            assert!(error.contains("trellis core codebook"), "{error}");
            // Header acceptance: a keep-list module at K6/K8 in the declared codebook, nothing else.
            let checkpoint = open()?;
            let model = QWEN4_MOE.open(&checkpoint)?;
            let members = checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with("lm_head.")).cloned()
                .collect::<Vec<_>>();
            let mut operand = cuteafd_loader_placement::plan::format::detect(cuteafd_loader_placement::plan::format::group_by_stem(&members).values().next()
                .unwrap()).unwrap();
            let role = QWEN4_MOE.classify(model.spec(), "lm_head.weight").unwrap();
            model.accepts(&role, "lm_head", &mut operand).map_err(anyhow::Error::msg)?;
            let mut narrow = operand.clone();
            narrow.encoding = cuteafd_loader_placement::plan::format::Encoding::Exl3 { bits: 4 };
            assert!(model.accepts(&role, "lm_head", &mut narrow).unwrap_err().contains("K6 or K8"));
            // Review #2008: the plan census holds the view's width. The other compact width,
            // and a BF16 keep-list operand, are refused in this view.
            let mut other = operand.clone();
            other.encoding = cuteafd_loader_placement::plan::format::Encoding::Exl3 { bits: key(14 - bits) };
            let error = model.accepts(&role, "lm_head", &mut other).unwrap_err();
            assert!(error.contains(&format!("requires K{bits}")), "{error}");
            let mut native = operand.clone();
            native.encoding = cuteafd_loader_placement::plan::format::Encoding::Bf16;
            native.container = "BF16".into();
            native.companions.clear();
            let error = model.accepts(&role, "lm_head", &mut native).unwrap_err();
            assert!(error.contains(&format!("K{bits} trellis")), "{error}");
            // The original view's model refuses trellis on the keep-list.
            let original = QWEN4_MOE.open(&Checkpoint::open_view(&CheckpointView::select(dir.path(),
                CoreView::Original)?)?)?;
            let error = original.accepts(&role, "lm_head", &mut operand.clone()).unwrap_err();
            assert!(error.contains("CORE_VIEW=original"), "{error}");
            let gate = "model.language_model.layers.0.linear_attn.in_proj_a";
            let role = QWEN4_MOE.classify(model.spec(), &format!("{gate}.weight")).unwrap();
            assert!(model.accepts(&role, gate, &mut operand.clone()).unwrap_err().contains("keep-list"));
            // The QwenMoe recipe holds the view's whole trellis keep-list.
            let priced = crate::placement::families::qwen4::moe_plan::Model::from_checkpoint(open()?)?;
            assert_eq!(priced.compact_core().map(|core| core.len()), Some(261), "{codebook} {compact}");
        }
        assert!(targets[1] < targets[0], "{codebook}: K6 is smaller than K8");
    }
    Ok(())
}

pub(super) fn check_mc_views_classified(quant: &Quant) -> anyhow::Result<()> {
    let codebook = format!("{} K{}", quant.codebook, quant.bits);
    let dir = snapshot(quant.codebook, quant.bits);
    for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), view)?, crate::FAMILIES)?;
        let report = input.plan(&cuteafd_loader_plan::plan::PlanOptions::default())?;
        assert!(report.unclassified.is_empty(), "{codebook} {view:?}: {:?}", report.unclassified);
        let head = report.components.iter().find(|c| c.component == Component::LmHead)
            .unwrap_or_else(|| panic!("{codebook} {view:?}: no lm_head component"));
        assert_eq!(head.rejected, 0, "{codebook} {view:?}: {:?}", head.rejections);
        // The BF16 fused native MTP experts are refused (DFlash2 speculates).
        let rejected = report.components.iter()
            .filter(|c| c.rejected > 0 && c.component != Component::SpeculatorExpert)
            .map(|c| (c.component, c.rejections.first())).collect::<Vec<_>>();
        assert!(rejected.is_empty(), "{codebook} {view:?}: {rejected:?}");
    }
    Ok(())
}

#[test]
fn mc_views_plan_with_every_tensor_classified() -> anyhow::Result<()> {
    // Every view's whole checkpoint goes through the planner's census: the compact views'
    // trellis head (`lm_head.{trellis, suh, svh, <codebook>}`) once matched no rule and
    // refused every k8/k6-compact launch, while the per-tensor contract tests passed.
    for quant in &STANDARD_QUANTS {
        check_mc_views_classified(quant)?;
    }
    Ok(())
}

/// Each quant's target-layer widths select its package's decoder tiers; the MTP layer's
/// BF16 fused experts are no EXL3 module, so the catalog holds no draft stage (#615).
#[test]
fn mc_expert_catalog_selects_the_qwen4moe_package_per_quant() -> anyhow::Result<()> {
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = snapshot(codebook, bits);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let exl3 = catalog.exl3().expect("EXL3 routed catalog");
        assert_eq!((exl3.codebook().marker(), exl3.decoder_tiers()), (codebook, &quant.tiers[..]), "{codebook} K{bits}");
        assert_eq!(exl3.package_name("qwen4moe"), quant.package.replace("qwen4moe:exl3-", "exl3-qwen4moe-"));
        let shape = catalog.routed_experts();
        assert_eq!((shape.layers, shape.first_layer, shape.experts, shape.topk, shape.hidden, shape.intermediate),
            (40, 0, 256, 8, 2048, 512));
        assert!(shape.geometry()?.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE));
        assert_eq!(shape.geometry()?.family(), Some("qwen4moe"));
        let widths = |prefix: &str| exl3.projections.values().filter(|p| p.name.starts_with(prefix))
            .map(|p| p.bits).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(widths("model.language_model.layers."), std::collections::BTreeSet::from([bits]));
        assert!(widths("mtp.").is_empty() && shape.draft_stages == 0, "{codebook} K{bits}");
        if codebook == "fitq" {
            let code = cuteafd_loader_io::Exl3Codebook::Fitq.native_name(bits);
            assert!(exl3.projections.values().filter(|p| p.name.starts_with("model.")).all(|p|
                p.codebook.native_name(p.bits) == code));
        }
    }
    Ok(())
}

/// The routed packages the plan names, per stored expert width and codebook.
#[test]
fn mc_package_follows_the_routed_width_family() {
    use cuteafd_loader_io::{Exl3Codebook::Fitq, Exl3Codebook::Mcg, Exl3Codebook::Mul1};
    for (bits, codebook, package) in [(4, Mcg, Some("qwen4moe:exl3-k45")), (5, Mul1, Some("qwen4moe:exl3-k45-mul1")),
        (2, Mcg, Some("qwen4moe:exl3-k23")), (2, Mul1, Some("qwen4moe:exl3-k23-mul1")),
        // Uniform MCG/MUL1 K3 runs on the K2/K3 package's K3 tier (#796 C4).
        (3, Mcg, Some("qwen4moe:exl3-k23")), (3, Mul1, Some("qwen4moe:exl3-k23-mul1")),
        (4, Fitq, Some("qwen4moe:exl3-k4q4k6-fitq")), (1046, Fitq, Some("qwen4moe:exl3-k4q4k6-fitq")), (6, Fitq, None),
        (2, Fitq, None), (3, Fitq, None), (25, Fitq, None),
        (6, Mcg, None), (5, Fitq, None), (8, Fitq, None),
        (25, Mcg, None), (25, Mul1, None)] {
        assert_eq!(mc_package(Some([4, 1046]), bits, codebook).as_deref(), package, "K{bits} {codebook:?}");
    }
}

pub(super) fn check_mc_plan_routes_experts(quant: &Quant) -> anyhow::Result<()> {
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = snapshot(codebook, bits);
    let report = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?.plan(&PlanOptions::default())?;
    assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
    let contract = report.experts.as_ref().expect("routed expert contract");
    assert_eq!(contract.package, quant.package, "{codebook} K{bits}");
    // Spark ranks take the even worlds only for K4/K5 and t4/q4k6.
    let worlds: &[usize] = if spark_layouts(quant) { &[1, 2, 4] } else { &[] };
    assert!(contract.spark_worlds == worlds && contract.local.is_ok(), "{codebook} K{bits}: {contract:?}");
    let routed = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
    assert_eq!(routed.rejected, 0, "{codebook} K{bits}: {:?}", routed.rejections);
    // The native MTP layer's BF16 fused experts have no engine path (optional; DFlash2 speculates).
    let mtp = report.components.iter().find(|c| c.component == Component::SpeculatorExpert).unwrap();
    assert!(mtp.rejections.iter().any(|r| r.reason.contains("DFlash2")), "{:?}", mtp.rejections);
    // Compact views: every keep-list trellis module is accepted at every routed width; only
    // the native MTP experts (optional, not run) are rejected, exactly as at the original view.
    for compact in [CoreView::K8Compact, CoreView::K6Compact] {
        let view = CheckpointView::select(dir.path(), compact)?;
        let report = PlanInput::open_view_with_families(&view, crate::FAMILIES)?.plan(&PlanOptions::default())?;
        assert_eq!(report.experts.as_ref().map(|c| c.package.as_str()), Some(quant.package), "{codebook} K{bits} {compact}");
        for component in &report.components {
            assert!(component.component == Component::SpeculatorExpert || component.rejected == 0,
                "{codebook} {compact} {:?}: {:?}", component.component, component.rejections);
        }
    }
    Ok(())
}

#[test]
fn mc_plan_routes_experts_to_the_quant_package_and_accepts_compact_views() -> anyhow::Result<()> {
    for quant in &STANDARD_QUANTS {
        check_mc_plan_routes_experts(quant)?;
    }
    Ok(())
}

pub(super) fn check_mc_layout_admits_exl3_owners(quant: &Quant) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode};
    let options = |rtx: usize, manifest: &std::path::Path, fitq: Request| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = fitq;
        PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = snapshot(codebook, bits);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    // No installed package: the refusal names the quant's export.
    let missing = input.plan(&options(1, &manifest, Default::default()))?;
    assert!(!missing.native_serving_admitted);
    let export = quant.package.replace("qwen4moe:exl3-", "exl3-qwen4moe-");
    assert!(missing.hints.iter().any(|h| h.what.contains(&export) || h.how.contains(&export)),
        "{codebook} K{bits}: {:?}", missing.hints.iter().map(|h| (&h.what, &h.how))
            .filter(|(w, _)| !w.contains("other than")).collect::<Vec<_>>());
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
    // MCG/MUL1 K2 has no FITQ prefill to compare: one policy keeps the sweep short.
    let policies = if codebook == "fitq" || bits == 4 { &[Request::Auto, Request::Exact][..] } else { &[Request::Auto] };
    let mut workspace = Vec::new();
    for &policy in policies {
        for rtx in [1usize, 2] {
            let report = input.plan(&options(rtx, &manifest, policy))?;
            assert!(report.fits && report.placement_supported && report.native_serving_admitted,
                "{codebook} K{bits} {rtx} RTX {policy}: {:?}", report.hints);
            assert_eq!(report.onboard_layers, Some(40));
            assert!(report.executable());
            let layout = report.memory_layout.as_ref().unwrap();
            assert_eq!(layout.devices.len(), rtx);
            let workspace_bytes = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
                .filter(|item| item.group == "EXL3 routed workspace").map(|item| item.bytes).sum::<u64>();
            for device in &layout.devices {
                let arena = device.items.iter().any(|item| item.group == "weight arena"
                    && item.category == cuteafd_core::memory_layout::Category::Experts);
                assert!(arena && workspace_bytes(device) > 0, "{codebook} K{bits} {rtx} RTX: {:?}",
                    device.items.iter().map(|i| (&i.group, i.bytes)).collect::<Vec<_>>());
            }
            if rtx == 1 {
                workspace.push(workspace_bytes(&layout.devices[0]));
            }
        }
    }
    // Asking for int8 is refused exactly where auto runs exact: no int8 programs in this package.
    let asked = input.plan(&options(1, &manifest, Request::Int8))?;
    let a8 = codebook == "fitq";
    assert_eq!(asked.native_serving_admitted, a8, "{codebook} K{bits}: {:?}", asked.hints);
    assert!(a8 || asked.hints.iter().any(|h| h.what.contains(": EXL3_PREFILL=int8 needs int8 prefill programs")),
        "{codebook} K{bits}: {:?}", asked.hints);
    // A kit without the compact-core stage programs refuses the compact views by name.
    let compact = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::K8Compact)?, crate::FAMILIES)?
        .plan(&options(1, &manifest, Default::default()))?;
    assert!(!compact.native_serving_admitted && compact.hints.iter().any(|h| h.what.contains("compact-core stage")),
        "{codebook} K{bits}: {:?}", compact.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    // Auto sizes FITQ A8 prefill exports. Other codebooks stay exact.
    if workspace.len() == 2 {
        assert_eq!(workspace[0] != workspace[1], codebook == "fitq",
            "{codebook} K{bits}: {workspace:?}");
    }
    Ok(())
}

/// The offline `--layout` plan prices every routed layer as the shared EXL3 executor's owners
/// (one packed arena and the installed package's workspace per rank) on 1 RTX (whole) and
/// 2 RTX (TP2 halves), and fails closed without the quant's package. `EXL3_PREFILL=int8`
/// sizes the FITQ A8 prefill exports (t4/q4k6); MCG and MUL1 price
/// the A16 workspace whatever it says.
#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx() -> anyhow::Result<()> {
    for quant in &STANDARD_QUANTS[..2] {
        check_mc_layout_admits_exl3_owners(quant)?;
    }
    Ok(())
}

#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx_fitq() -> anyhow::Result<()> {
    check_mc_layout_admits_exl3_owners(&STANDARD_QUANTS[2])
}

pub(super) fn check_mc_compact_layout_for_quant(quant: &Quant) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit_with;
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode};
    use cuteafd_core::memory_layout::Category;
    let options = |rtx: usize, manifest: &std::path::Path, fitq: cuteafd_loader_placement::plan::fitq_prefill::Request| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = fitq;
        PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = snapshot(codebook, bits);
    let mut arenas = Vec::new();
    for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
        let input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), view)?, crate::FAMILIES)?;
        let mc = Qwen4MoeMc::from_checkpoint(input.checkpoint())?;
        let compact_core = (!mc.core.is_empty()).then_some(&mc.core);
        let dense = compact_core.map(testing::qwen4_moe_compact_programs);
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
        if codebook == "fitq" && view != CoreView::Original {
            let refused = input.plan(&options(1, &manifest, cuteafd_loader_placement::plan::fitq_prefill::Request::Int8))?;
            assert!(!refused.native_serving_admitted && refused.hints.iter()
                .any(|h| h.what.contains("int8 prefill: the package has no FITQ A8 prefill")), "{view}: {:?}", refused.hints);
        }
        for rtx in [1usize, 2] {
            let report = input.plan(&options(rtx, &manifest, cuteafd_loader_placement::plan::fitq_prefill::Request::Exact))?;
            assert!(report.fits && report.native_serving_admitted, "{codebook} {view} {rtx} RTX: {:?}", report.hints);
            let layout = report.memory_layout.as_ref().unwrap();
            for device in &layout.devices {
                let bytes = device.items.iter().filter(|item| item.group == "compact core")
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(bytes > 0, view != CoreView::Original, "{codebook} {view} {rtx} RTX");
            }
            // One RTX: exactly the rank's named requests (and their request tails).
            if let (1, Some(core)) = (rtx, compact_core) {
                let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
                let charges = crate::families::qwen4::core_admission::CoreCharges::from_package(&mc.geometry,
                    crate::families::qwen4::core_admission::SplitCore::Trellis(core), &vec![0; 40], 1, 64, 2048,
                    None, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188, 188], &manifest)?;
                let expected = charges.ranks[0].requests()?.iter().map(|(_, bytes)| bytes).sum::<u64>();
                let charged = layout.devices[0].items.iter().filter(|item| item.group == "compact core")
                    .map(|item| item.bytes).sum::<u64>();
                assert!(charged >= expected && expected > 0, "{codebook} {view}: {charged} < {expected}");
            }
            if rtx == 1 {
                arenas.push(layout.devices[0].items.iter().filter(|item| item.group == "weight arena"
                    && item.category != Category::Experts).map(|item| item.bytes).sum::<u64>());
            }
        }
    }
    // The trellis keep-list shrinks the core arena: original > K8 > K6.
    assert!(arenas[0] > arenas[1] && arenas[1] > arenas[2], "{codebook} K{bits}: {arenas:?}");
    Ok(())
}

/// Compact views (#610) price the trellis keep-list in the core arenas and the compact core's
/// own owners (each rank's decode/prefill projection scratch and stage planes, rank 0's head
/// scratch) from the dense trellis package beside a kit carrying the stage programs, on 1 and
/// 2 RTX for every codebook; EXL3_PREFILL=int8 needs the package's A8 programs.
#[test]
fn mc_compact_layouts_price_the_trellis_core_on_one_and_two_rtx() -> anyhow::Result<()> {
    check_mc_compact_layout_for_quant(&STANDARD_QUANTS[0])
}

#[test]
fn mc_compact_layouts_price_the_trellis_core_mul1() -> anyhow::Result<()> {
    check_mc_compact_layout_for_quant(&STANDARD_QUANTS[1])
}

#[test]
fn mc_compact_layouts_price_the_trellis_core_fitq() -> anyhow::Result<()> {
    check_mc_compact_layout_for_quant(&STANDARD_QUANTS[2])
}

/// K6 uses q4k6, and a stale t6 entry must fail closed.
#[test]
fn mc_k6_core_runs_the_code_its_storage_map_names() -> anyhow::Result<()> {
    use crate::families::qwen4::core_admission::{CoreCharges, SplitCore};
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
    use cuteafd_loader_placement::plan::{checkpoint::mc::MC_MANIFEST, fitq_prefill::Policy};
    use sha2::{Digest, Sha256};
    let dir = snapshot("fitq", 4);
    let (path, manifest) = (dir.path().join("quantize_config.k6.json"), dir.path().join(MC_MANIFEST));
    // Replaces the K6 view's storage map and reseals the view in the MC manifest.
    let store = |map: &str| -> anyhow::Result<()> {
        std::fs::write(&path, map)?;
        let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
        let shared = document["shared_inventory_sha256"].as_str().unwrap().to_owned();
        let view = document["variants"].as_array_mut().unwrap().iter_mut()
            .find(|view| view["quantize"] == "quantize_config.k6.json").unwrap();
        view["metadata_sha256"]["quantize_config.k6.json"] = format!("{:x}", Sha256::digest(map.as_bytes())).into();
        let mut seal = format!("cuteafd-mc-view-v1\0{}\0{shared}\0", view["name"].as_str().unwrap());
        for (name, digest) in view["metadata_sha256"].as_object().unwrap().iter().collect::<std::collections::BTreeMap<_, _>>() {
            seal += &format!("{name}\0{}\n", digest.as_str().unwrap());
        }
        view["fingerprint"] = format!("{:x}", Sha256::digest(seal.as_bytes())).into();
        Ok(std::fs::write(&manifest, document.to_string())?)
    };
    let open = |view| anyhow::Ok(Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&CheckpointView::select(dir.path(), view)?)?)?);
    let mc = open(CoreView::K6Compact)?;
    assert_eq!(mc.core.len(), 261);
    for (stem, projection) in &mc.core {
        assert_eq!((projection.bits, projection.width()), (FITQ_Q4K6, 6), "{stem}");
    }
    assert!(open(CoreView::K8Compact)?.core.values().all(|p| p.codebook.native_name(p.bits) == "fitq_plain8"));
    let report = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::K6Compact)?, crate::FAMILIES)?
        .plan(&PlanOptions::default())?;
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    let charge = |core, manifest: &serde_json::Value| CoreCharges::from_package(&mc.geometry, SplitCore::Trellis(core),
        &vec![0; 40], 1, 64, 2048, None, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188, 188], manifest);
    let own = testing::qwen4_moe_compact_programs(&mc.core);
    let other = testing::qwen4_moe_compact_programs(&open(CoreView::K8Compact)?.core);
    let charges = charge(&mc.core, &own)?;
    assert!(!charges.programs.is_empty() && charges.programs.iter().all(|name| name.contains("_fitq_q4k6_b6_")), "{:?}", charges.programs);
    assert!(format!("{:#}", charge(&mc.core, &other).unwrap_err()).contains("no installed dense trellis program (fitq_q4k6"));
    // One module left at t6.
    let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    document["tensor_storage"]["lm_head"]["codebook"] = "fitq_t6".into();
    store(&serde_json::to_string(&document)?)?;
    let error = format!("{:#}", open(CoreView::K6Compact).unwrap_err());
    assert!(error.contains("fitq_t6"), "{error}");
    Ok(())
}

/// DECODE_ROWS=128 readiness of the MC routed path: the exl3-qwen4moe packages carry an
/// m128 export, and the 128-row decode/verify bucket binds A16 even under
/// EXL3_PREFILL=int8 (A8 siblings start above it), so a 128-row decode slot prices the
/// same EXL3 owners in both FITQ policies; the 1 and 2 RTX owners bind at 128 rows.
#[test]
fn mc_routed_owners_bind_128_decode_rows_on_a16() -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit, placement::families::qwen4::moe_plan::Exl3Experts};
    use cuteafd_loader_placement::{plan::fitq_prefill::Request, plan::fitq_prefill::ROUTED_DECODE_ROWS};
    assert_eq!(ROUTED_DECODE_ROWS, 128);
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook, 4);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
        for gpus in [1, 2] {
            let read = |rows, policy| Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, rows, policy);
            let decode = read(128, Request::Auto)?;
            assert_eq!(decode.ranks, read(128, Request::Exact)?.ranks, "{codebook} {gpus} RTX");
            assert!(decode.ranks.iter().all(|rank| rank.workspace.iter().any(|(_, bytes)| *bytes > 0)));
            // A FITQ prefill wider than the decode bucket binds the A8 siblings.
            assert_eq!(read(2048, Request::Auto)?.ranks != read(2048, Request::Exact)?.ranks, codebook == "fitq",
                "{codebook} {gpus} RTX");
        }
    }
    Ok(())
}

/// K4 packages take 1, 2 or 4 Spark ranks. MCG/MUL1 K2 have no Spark layouts.
#[test]
fn mc_spark_placement_takes_k4_and_refuses_k2_k3_until_their_layouts_exist() -> anyhow::Result<()> {
    for quant in &QUANTS {
        let dir = snapshot(quant.codebook, quant.bits);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        for ranks in [1usize, 2, 4] {
            let options = PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks }, ..Default::default() };
            let report = input.plan(&options)?;
            let refusal = report.hints.iter().find(|hint| hint.what.contains("no Spark layouts yet"));
            if spark_layouts(quant) {
                assert!(refusal.is_none(), "{} K{} {ranks} Sparks: {:?}", quant.codebook, quant.bits, report.hints);
                continue;
            }
            assert!(!report.placement_supported && refusal.is_some_and(|hint|
                hint.what.starts_with(&format!("{} TP{ranks}:", quant.package)) && hint.what.contains("#630")),
                "{} K{} {ranks} Sparks: {:?}", quant.codebook, quant.bits, report.hints);
        }
    }
    Ok(())
}

pub(super) fn check_mc_routed_int8_prefill(quant: &Quant) -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit, placement::families::qwen4::moe_plan::Exl3Experts};
    use cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8;
    use cuteafd_loader_placement::plan::fitq_prefill::{Policy, Request};
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = snapshot(codebook, bits);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
    let package = manifest.parent().unwrap().join("exl3")
        .join(quant.package.replace("qwen4moe:exl3-", "exl3-qwen4moe-"));
    let read = |gpus, policy| Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 2048, policy);
    let a8 = codebook == "fitq";
    for gpus in [1usize, 2] {
        let root = package.join(format!("rtx-tp{gpus}"));
        assert_eq!(package_ships_a8(&root)?, a8, "{codebook} K{bits} {gpus} RTX");
        let int8 = read(gpus, Request::Auto)?;
        assert_eq!(int8.fitq_prefill, if a8 { Policy::Int8 } else { Policy::Exact },
            "{codebook} K{bits} {gpus} RTX");
        assert_eq!(read(gpus, Request::Exact)?.fitq_prefill, Policy::Exact);
        assert_eq!(read(gpus, Request::Int8).map(|asked| asked.fitq_prefill).ok(), a8.then_some(Policy::Int8));
    }
    if !a8 {
        return Ok(());
    }
    // Every retained capacity must agree with the checkpoint, even if
    // the directory name and all other A16/A8 manifests are correct.
    let path = package.join("rtx-tp1/m2048-a8/v41_exl3.json");
    let original: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    for (field, wrong, reason) in [
        ("bits", serde_json::json!([1046, 4]), "m2048-a8 FITQ decoder tiers"),
        ("fitq_srow_bytes", serde_json::json!(4), "differs from checkpoint"),
    ] {
        let mut bad = original.clone();
        bad[field] = wrong;
        std::fs::write(&path, serde_json::to_vec(&bad)?)?;
        let error = read(1, Request::Int8).unwrap_err();
        assert!(format!("{error:#}").contains(reason), "{error:#}");
    }
    // Drop the A8 siblings: the package now ships A16 programs only and auto resolves exact; int8 is refused.
    for gpus in [1usize, 2] {
        let root = package.join(format!("rtx-tp{gpus}"));
        for entry in std::fs::read_dir(&root)? {
            let path = entry?.path();
            if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("-a8")) {
                std::fs::remove_dir_all(path)?;
            }
        }
        assert!(!package_ships_a8(&root)?);
        let int8 = read(gpus, Request::Auto)?;
        assert_eq!(int8.fitq_prefill, Policy::Exact, "K{bits} {gpus} RTX without A8 programs");
        assert_eq!(int8.ranks, read(gpus, Request::Exact)?.ranks, "K{bits} {gpus} RTX");
        assert!(format!("{:#}", read(gpus, Request::Int8).err().unwrap()).contains("needs int8 prefill programs"));
    }
    Ok(())
}

/// EXL3_PREFILL follows the installed package's A8 prefill programs, not a width list
/// The FITQ package binds its A8 siblings when present. The same package without them
/// resolves exact and prices the A16 owners, and MCG/MUL1 resolve exact whatever is installed.
#[test]
fn mc_routed_int8_prefill_follows_the_package_a8_programs() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8;
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    // The fixture ships A8 siblings only for the FITQ tier sets the packager builds them for
    // (t4/q4k6): any other FITQ tier set installs A16 programs only (review #2396).
    let other = tempfile::tempdir()?;
    let (other_manifest, _) = build_union_program_kit(other.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&other_manifest, "fitq", [2, 5]);
    assert!(!package_ships_a8(&other_manifest.parent().unwrap().join("exl3/exl3-qwen4moe-k25-fitq/rtx-tp1"))?);
    for quant in &STANDARD_QUANTS {
        check_mc_routed_int8_prefill(quant)?;
    }
    // The refusal names the model and the way out.
    let cache = tempfile::tempdir()?;
    let dir = cache.path().join("models--org--Qwen-MUL1-K4-MC/snapshots/0123");
    std::fs::create_dir_all(&dir)?;
    testing::write_qwen4_moe_mc_snapshot(&dir, "mul1", 4);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(&dir, CoreView::Original)?, crate::FAMILIES)?;
    assert_eq!(catalog.routed_prefill(Request::Int8, false).unwrap_err().to_string(), "org/Qwen-MUL1-K4-MC: EXL3_PREFILL=int8 \
        needs int8 prefill programs, and the MUL1 expert package this layout runs has none; leave EXL3_PREFILL at auto or set it \
        to exact to prefill at 16 bits");
    Ok(())
}

/// fp8-compact (#613) reads the original view's BF16 keep-list and converts exactly the MC
/// manifest's original `core_tensors` (the 261 keep-list projections, the head included):
/// every narrow and routing tensor stays BF16, the inventory charges no trellis core, and a
/// keep-list source that is not BF16 is refused before any weight is read.
#[test]
fn mc_fp8_compact_inventory_converts_exactly_the_keep_list() -> anyhow::Result<()> {
    use crate::{families::qwen4::core::expected, families::qwen4::core::fp8_projections};
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook, 4);
        let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let mc = Qwen4MoeMc::from_checkpoint(&checkpoint)?;
        assert_eq!(mc.core_view, CoreView::Fp8Compact);
        assert!(mc.core.is_empty(), "{codebook}: fp8-compact stores no trellis core");
        let cfg = &mc.geometry;
        let keep = expected(cfg);
        assert_eq!((mc.fp8_core.len(), keep.len()), (261, 261), "{codebook}");
        for (name, shape) in &keep {
            let stem = name.strip_suffix(".weight").unwrap();
            assert_eq!(mc.fp8_core.get(stem).map(|s| s.to_vec()), Some(shape.clone()), "{codebook} {stem}");
            assert!(checkpoint.converts_to_fp8(name), "{codebook} {name}");
        }
        assert_eq!(mc.fp8_core["lm_head"], [cfg.vocab_size, cfg.hidden]);
        for kept in ["model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.3.mlp.shared_expert_gate.weight", "model.language_model.layers.3.mlp.gate.weight",
            "mtp.layers.0.self_attn.q_proj.weight", "model.language_model.embed_tokens.weight"] {
            assert!(!checkpoint.converts_to_fp8(kept), "{codebook}: {kept} stays BF16");
        }
        // The same keep-list and source bytes as the original view; nothing else changes.
        let original = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&CheckpointView::select(dir.path(),
            CoreView::Original)?)?)?;
        assert_eq!(original.source_bytes.target, mc.source_bytes.target, "{codebook}");
        assert!(original.fp8_core.is_empty());
        // An already-E4M3 (or otherwise non-BF16) keep-list source is refused.
        let mut broken = Checkpoint::open_view(&view)?;
        let name = "model.language_model.layers.3.self_attn.o_proj.weight";
        let at = broken.tensors.iter().position(|t| t.meta.name == name).unwrap();
        broken.tensors[at].meta.dtype = cuteafd_core::DType::F8E4M3;
        let error = format!("{:#}", fp8_projections(cfg, &broken).unwrap_err());
        assert!(error.contains("o_proj") && error.contains("BF16"), "{codebook}: {error}");
        // Other views convert nothing.
        assert!(fp8_projections(cfg, &Checkpoint::open_view(&CheckpointView::select(dir.path(),
            CoreView::K8Compact)?)?).is_err());
    }
    Ok(())
}

/// The planner classifier at fp8-compact: every keep-list operand is the BF16 original it
/// converts (the head included); trellis or a mis-shaped source is refused by name.
#[test]
fn mc_fp8_compact_classifier_accepts_the_bf16_keep_list_only() -> anyhow::Result<()> {
    let dir = snapshot("mcg", 4);
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
    let model = QWEN4_MOE.open(&checkpoint)?;
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?, crate::FAMILIES)?;
    let report = input.plan(&cuteafd_loader_plan::plan::PlanOptions::default())?;
    let head = report.components.iter().find(|c| c.component == Component::LmHead).unwrap();
    assert_eq!(head.rejected, 0, "{:?}", head.rejections);
    let role = QWEN4_MOE.classify(model.spec(), "lm_head.weight").unwrap();
    let members = checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with("lm_head.")).cloned()
        .collect::<Vec<_>>();
    let mut operand = cuteafd_loader_placement::plan::format::detect(cuteafd_loader_placement::plan::format::group_by_stem(&members).values().next()
        .unwrap()).unwrap();
    assert_eq!(operand.encoding, cuteafd_loader_placement::plan::format::Encoding::Bf16);
    model.accepts(&role, "lm_head", &mut operand).map_err(anyhow::Error::msg)?;
    let mut wrong = operand.clone();
    wrong.logical = vec![248320, 1024];
    let error = model.accepts(&role, "lm_head", &mut wrong).unwrap_err();
    assert!(error.contains("fp8-compact") && error.contains("BF16"), "{error}");
    let mut trellis = operand.clone();
    trellis.encoding = cuteafd_loader_placement::plan::format::Encoding::Exl3 { bits: 8 };
    let error = model.accepts(&role, "lm_head", &mut trellis).unwrap_err();
    assert!(error.contains("fp8-compact"), "{error}");
    Ok(())
}

/// fp8-compact (#613) end to end through the offline `--layout` plan on 1 and 2 RTX for one
/// codebook: the converted keep-list prices E4M3 values plus 128x128 block scales in the core
/// arenas (smaller than the original BF16 core, larger than K6), and the split core's owners
/// (each rank's 256-byte FP8 scratch plane and stage planes per slot, rank 0's head plane) come
/// from the installed native FP8 projections beside a kit carrying the stage programs. Without
/// those projections the plan refuses by name.
fn check_mc_fp8_compact_layout(codebook: &'static str) -> anyhow::Result<()> {
    use crate::{families::qwen4::core_admission::CoreCharges, families::qwen4::core_admission::CoreWeight, families::qwen4::core_admission::SplitCore};
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit_with, placement::families::qwen4::moe_plan::CompactCore, placement::families::qwen4::moe_plan::Model};
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode};
    use cuteafd_core::memory_layout::Category;
    let options = |rtx: usize, manifest: &std::path::Path| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    let core_arena = |report: &cuteafd_loader_plan::plan::PlanReport| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
        .filter(|item| item.group == "weight arena" && item.category != Category::Experts).map(|item| item.bytes)
        .sum::<u64>();
    let dir = snapshot(codebook, 4);
    let model = Model::open_view(dir.path(), CoreView::Fp8Compact)?;
    let fp8 = model.fp8_core().expect("fp8-compact keep-list");
    assert!(model.compact_core().is_none() && matches!(model.split_core(), Some(SplitCore::Fp8(_))));
    let input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?, crate::FAMILIES)?;
    // A kit with the stage programs but without the native FP8 projections refuses by name.
    let bare = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit_with(bare.path(), false,
        Some(&serde_json::json!({"families": {}, "programs": []})))?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
    let refused = input.plan(&options(1, &manifest))?;
    assert!(!refused.native_serving_admitted && refused.hints.iter().any(|h| h.what.contains("native FP8")),
        "{codebook}: {:?}", refused.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    let kit = tempfile::tempdir()?;
    let programs = testing::qwen4_moe_fp8_programs(fp8, false);
    let (manifest, _) = build_union_program_kit_with(kit.path(), false, Some(&programs))?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
    let installed: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
    let kit_handle = super::placement::program_kit(Some(&manifest)).expect("installed kit");
    let (expert, core) = kit_handle.open(false)?;
    let mut fp8_arena = None;
    for rtx in [1usize, 2] {
        let opts = options(rtx, &manifest);
        let report = input.plan(&opts)?;
        assert!(report.fits && report.native_serving_admitted, "{codebook} {rtx} RTX: {:?}", report.hints);
        if rtx == 1 {
            fp8_arena = Some(core_arena(&report));
        }
        let layout = report.memory_layout.as_ref().unwrap();
        // Each rank's loaded-code forecast counts the native FP8 projections it loads beside
        // the selected stage programs (the daemon's pending code adds the same names).
        let shape = super::placement::build_shape(model.geometry(), opts.layout.as_ref().unwrap(), 0, 2048, 1);
        let compact = CompactCore::read(&model, &kit_handle.manifest()?, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT,
            vec![188, 188], None)?.expect("fp8-compact split core");
        let names = compact.programs(model.geometry(), &shape)?;
        assert_eq!((compact.program_family(), names.len()), ("native_attention", 13));
        for (rank, device) in layout.devices.iter().take(rtx).enumerate() {
            let bare = super::placement::rank_programs(&model, &shape, &expert, &core, rank, None, None)?;
            let set = super::placement::rank_programs(&model, &shape, &expert, &core, rank, None, Some(&compact))?;
            assert!(names.iter().all(|name| set.names.contains(name)) && set.families.iter().any(|f| f == "native_attention"));
            assert_eq!(set.names.len(), bare.names.len() + names.len());
            assert!(set.module_bytes() > bare.module_bytes(), "{codebook} {rtx} RTX rank {rank}: the projections change the forecast");
            let pending = device.items.iter()
                .filter(|item| item.group == format!("qwen4moe.rtx{rank}.pending-code (selected module forecast)"))
                .map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(pending, [set.module_bytes()], "{codebook} {rtx} RTX rank {rank}");
        }
        let owners = if rtx == 1 { vec![0; 40] } else { (0..40).map(|layer| usize::from(layer >= 20)).collect() };
        let charges = CoreCharges::from_package(model.geometry(), SplitCore::Fp8(fp8), &owners, rtx, 64, 2048,
            None, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188, 188], &installed)?;
        assert!(charges.fp8() && charges.ranks.iter().all(|rank| rank.body.iter().all(|w| matches!(w, CoreWeight::Fp8(_)))));
        // Six BF16 shapes at m64 + m4096 and the F32 head at m64.
        assert_eq!(charges.programs.len(), 13, "{:?}", charges.programs);
        assert!(charges.programs.contains(&"native_attention_n248320_k2048_m64_f32".to_owned()));
        for (rank, device) in layout.devices.iter().enumerate() {
            let charged = device.items.iter().filter(|item| item.group == "compact core").map(|item| item.bytes)
                .sum::<u64>();
            let expected = charges.ranks.get(rank).map_or(0, |rank| rank.requests().unwrap().iter()
                .map(|(_, bytes)| bytes).sum::<u64>());
            assert!(expected > 0 && charged >= expected, "{codebook} {rtx} RTX rank {rank}: {charged} < {expected}");
            let projection = charges.ranks[rank].requests()?.into_iter()
                .filter(|(name, _)| name.contains(".projection.")).collect::<Vec<_>>();
            assert_eq!(projection, vec![("decode.projection.fp8".into(), 256), ("prefill.projection.fp8".into(), 256)]);
        }
    }
    // The converted keep-list: smaller than the original BF16 core, larger than K6 trellis.
    let fp8_arena = fp8_arena.expect("1 RTX fp8-compact arena");
    let original_report = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?
        .plan(&options(1, &manifest))?;
    let k6_input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::K6Compact)?, crate::FAMILIES)?;
    let k6_mc = Qwen4MoeMc::from_checkpoint(k6_input.checkpoint())?;
    let k6_kit = tempfile::tempdir()?;
    let (k6_manifest, _) = build_union_program_kit_with(k6_kit.path(), false,
        (!k6_mc.core.is_empty()).then_some(&k6_mc.core).map(testing::qwen4_moe_compact_programs).as_ref())?;
    testing::install_qwen4_moe_exl3_rtx_package(&k6_manifest, codebook, k4_tiers(codebook));
    let k6_report = k6_input.plan(&options(1, &k6_manifest))?;
    let (original, k6) = (core_arena(&original_report), core_arena(&k6_report));
    // E4M3 halves each keep-list projection's BF16 bytes, plus its FP32 block scales.
    let bf16 = fp8.values().map(|[n, k]| (n * k * 2) as u64).sum::<u64>();
    let converted = fp8.values().map(|[n, k]| (n * k + n / 128 * (k / 128) * 4) as u64).sum::<u64>();
    assert!(original > fp8_arena && fp8_arena > k6, "{codebook}: {original} {fp8_arena} {k6}");
    let saved = original - fp8_arena;
    assert!(saved.abs_diff(bf16 - converted) < 64 << 20, "{codebook}: saved {saved}, expected {}", bf16 - converted);
    Ok(())
}

#[test]
fn mc_fp8_compact_layouts_price_the_block_fp8_core_on_one_and_two_rtx() -> anyhow::Result<()> {
    check_mc_fp8_compact_layout(CODEBOOKS[0])
}

#[test]
fn mc_fp8_compact_layouts_price_the_block_fp8_core_on_one_and_two_rtx_mul1() -> anyhow::Result<()> {
    check_mc_fp8_compact_layout(CODEBOOKS[1])
}

#[test]
fn mc_fp8_compact_layouts_price_the_block_fp8_core_on_one_and_two_rtx_fitq() -> anyhow::Result<()> {
    check_mc_fp8_compact_layout(CODEBOOKS[2])
}

/// DECODE_ROWS above 64 binds the canonical m128 GEMV stage for decode and the head (never the
/// prefill stage), and a package without it refuses.
#[test]
fn mc_fp8_compact_wide_decode_binds_the_m128_gemv_stage() -> anyhow::Result<()> {
    use crate::{families::qwen4::core_admission::fp8_head_rows, families::qwen4::core_admission::CoreCharges, families::qwen4::core_admission::SplitCore};
    let dir = snapshot("mcg", 4);
    let model = crate::placement::families::qwen4::moe_plan::Model::open_view(dir.path(), CoreView::Fp8Compact)?;
    let fp8 = model.fp8_core().unwrap();
    let charge = |programs: &serde_json::Value, decode| CoreCharges::from_package(model.geometry(),
        SplitCore::Fp8(fp8), &vec![0; 40], 1, decode, 2048, Some(128), cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188, 188],
        programs);
    let narrow = testing::qwen4_moe_fp8_programs(fp8, false);
    assert!(format!("{:#}", charge(&narrow, 128).unwrap_err()).contains("native FP8 decode"));
    let wide = testing::qwen4_moe_fp8_programs(fp8, true);
    let charges = charge(&wide, 128)?;
    assert!(charges.programs.contains(&"native_attention_n248320_k2048_m128_f32".to_owned())
        && charges.programs.contains(&"native_attention_n8192_k2048_m128".to_owned())
        && charges.programs.contains(&"native_attention_n8192_k2048_m4096".to_owned())
        && !charges.programs.iter().any(|name| name.ends_with("_m64") || name.ends_with("_m64_f32")),
        "{:?}", charges.programs);
    assert_eq!((fp8_head_rows(64)?, fp8_head_rows(65)?, fp8_head_rows(128)?), (64, 128, 128));
    let head = charges.ranks[0].target_head.as_ref().unwrap();
    assert_eq!((head.rows, charges.draft_head.as_ref().unwrap().rows), (128, 128));
    Ok(())
}

/// The three real MC publications' headers at fp8-compact, planned end to end: nothing
/// unclassified, the whole 261-projection keep-list converted from BF16, and only the native
/// MTP experts (source BF16 fused stacks, no engine path) rejected, exactly as at the original view.
#[test]
#[ignore = "requires CUTEAFD_QWEN4_MC_SNAPSHOTS: colon-separated installed Qwen4-35B-A3B MC snapshots"]
fn installed_mc_snapshots_plan_fp8_compact() -> anyhow::Result<()> {
    let paths = std::env::var("CUTEAFD_QWEN4_MC_SNAPSHOTS").expect("CUTEAFD_QWEN4_MC_SNAPSHOTS");
    for path in paths.split(':').filter(|p| !p.is_empty()) {
        let snapshot = std::path::Path::new(path);
        let view = CheckpointView::select(snapshot, CoreView::Fp8Compact)?;
        let mc = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&view)?)?;
        assert_eq!(mc.fp8_core.len(), 261, "{path}");
        let report = PlanInput::open_view_with_families(&view, crate::FAMILIES)?.plan(&PlanOptions::default())?;
        assert!(report.unclassified.is_empty(), "{path}: {:?}", report.unclassified);
        let rejected = report.components.iter()
            .filter(|c| c.rejected > 0 && c.component != Component::SpeculatorExpert)
            .map(|c| (c.component, c.rejections.first())).collect::<Vec<_>>();
        assert!(rejected.is_empty(), "{path}: {rejected:?}");
        let model = crate::placement::families::qwen4::moe_plan::Model::open_view(snapshot, CoreView::Fp8Compact)?;
        assert_eq!(model.fp8_core().map(|core| core.len()), Some(261), "{path}");
    }
    Ok(())
}

fn drafter_snapshot(codebook: &'static str, bits: usize) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_qwen4_moe_mc_snapshot_with_drafter(dir.path(), codebook, bits);
    dir
}

/// Match MCQ pilot #13908's full MCG K4 inventory and exercise the same
/// gate/up/down geometry with K2 routed experts in both compact views.
#[test]
fn mc_drafter_fixture_follows_the_pilot_and_package_width() -> anyhow::Result<()> {
    use cuteafd_core::DType::{Bf16, F16, I16, I32};
    const PREFIX: &str = "mtp.layers.0.mlp.experts.";
    for bits in [4, 2] {
        let dir = drafter_snapshot("mcg", bits);
        let mut compact_shard = None;
        for view in [CoreView::Original, CoreView::Fp8Compact, CoreView::K8Compact, CoreView::K6Compact] {
            let selected = CheckpointView::select(dir.path(), view)?;
            let cp = Checkpoint::open_view(&selected)?;
            let experts = cp.tensors.iter().filter_map(|t| t.meta.name.strip_prefix(PREFIX)
                .map(|key| (key, t))).collect::<std::collections::BTreeMap<_, _>>();
            if !view.compact() {
                assert_eq!(experts.len(), 2);
                for (name, shape) in [("gate_up_proj", [256, 1024, 2048]), ("down_proj", [256, 2048, 512])] {
                    let meta = &experts[name].meta;
                    assert!(!cp.converts_to_fp8(&meta.name));
                    assert_eq!(meta.dtype, Bf16);
                    assert_eq!(meta.shape, shape);
                }
                continue;
            }
            assert_eq!(experts.len(), 256 * 3 * 4);
            for expert in 0..256 {
                for (proj, n, k) in [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)] {
                    for (suffix, dtype, shape) in [("trellis", I16, vec![k / 16, n / 16, 16 * bits]),
                        ("suh", F16, vec![k]), ("svh", F16, vec![n]), ("mcg", I32, vec![])] {
                        let key = format!("{expert}.{proj}_proj.{suffix}");
                        let tensor = experts[key.as_str()];
                        assert_eq!(tensor.meta.dtype, dtype, "{key}");
                        assert_eq!(tensor.meta.shape, shape, "{key}");
                        assert_eq!(compact_shard.get_or_insert_with(|| tensor.shard.clone()), &tensor.shard);
                    }
                }
            }
        }
    }
    Ok(())
}

fn mtp_layout_options(rtx: usize, manifest: &std::path::Path, mtp: bool)
    -> PlanOptions {
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::spec::DraftOwnership, plan::MediaMode};
    let mut layout = LayoutOptions::default();
    layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
    layout.head_split = rtx == 2;
    layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
    layout.native_mtp_layers = usize::from(mtp);
    layout.concurrency = 16;
    layout.prefill_rows = 2048;
    layout.decode_graphs = false;
    layout.workspace_manifest = Some(manifest.to_path_buf());
    layout.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
    PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
        draft_ownership: Some(if mtp { DraftOwnership::NativeMtp } else { DraftOwnership::None }),
        layout: Some(layout), ..Default::default() }
}

pub(super) fn check_mc_native_mtp_compact(quant: &Quant, views: &[CoreView]) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit_with;
    use cuteafd_core::memory_layout::{Category, DeviceLayout};
    let group = |device: &DeviceLayout, name: &str| device.items.iter()
        .filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>();
    let drafter = |device: &DeviceLayout| device.items.iter()
        .filter(|item| item.group == "weight arena" && item.category == Category::Drafter)
        .map(|item| item.bytes).sum::<u64>();
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = drafter_snapshot(codebook, bits);
    let mut workspace_bytes = None;
    for &view in views {
        let selected = CheckpointView::select(dir.path(), view)?;
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
        let catalog = input.expert_catalog()?;
        let exl3 = catalog.exl3().unwrap();
        assert_eq!(catalog.routed_experts().draft_stages, 1);
        assert_eq!(exl3.decoder_tiers(), &quant.tiers[..]);
        let mut draft = exl3.projections.values().filter(|p| p.name.starts_with("mtp.layers.0.mlp.experts."));
        assert_eq!(draft.clone().count(), 768);
        assert!(draft.all(|p| p.bits == bits));
        let arena = |layer| -> anyhow::Result<u64> {
            Ok(exl3.residency(layer, 1, 0)?.device_arena_layout()?.1 as u64)
        };
        let draft_bytes = arena(cuteafd_loader_placement::V41Exl3Layer::Dspark(0))?;
        assert_eq!(draft_bytes, arena(cuteafd_loader_placement::V41Exl3Layer::Backbone(39))?);
        assert!(exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(1), 1, 0).is_err());

        let mc = Qwen4MoeMc::from_checkpoint(input.checkpoint())?;
        let dense = (!mc.core.is_empty()).then(|| testing::qwen4_moe_compact_programs(&mc.core));
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
        for rtx in [1usize, 2] {
            let off = input.plan(&mtp_layout_options(rtx, &manifest, false))?;
            let on = input.plan(&mtp_layout_options(rtx, &manifest, true))?;
            for plan in [&off, &on] {
                assert!(plan.fits && plan.placement_supported && plan.native_serving_admitted,
                    "{codebook} K{bits} {view} {rtx} RTX: {:?}", plan.hints);
                assert_eq!(plan.onboard_layers, Some(40));
            }
            let (off, on) = (off.memory_layout.unwrap(), on.memory_layout.unwrap());
            assert!(drafter(&on.devices[0]) > draft_bytes);
            let workspace = group(&on.devices[0], "EXL3 MTP workspace");
            assert!(workspace > 0);
            assert_eq!(*workspace_bytes.get_or_insert(workspace), workspace);
            for rank in 0..rtx {
                let (a, b) = (&off.devices[rank], &on.devices[rank]);
                assert_eq!((drafter(a), group(a, "EXL3 MTP workspace")), (0, 0));
                assert_eq!(group(a, "EXL3 routed workspace"), group(b, "EXL3 routed workspace"));
                if rank != 0 {
                    assert_eq!((drafter(b), group(b, "EXL3 MTP workspace")), (0, 0));
                }
            }
        }
    }
    Ok(())
}

/// The compact drafter is one unsplit expert layer in the target package,
/// including when K2/K3 is the only installed tier family (#727).
#[test]
fn mc_native_mtp_compact_uses_package_width_and_rank_zero() -> anyhow::Result<()> {
    // MCG K4 checks both compact views (cross-view workspace invariance).
    check_mc_native_mtp_compact(&STANDARD_QUANTS[0], &[CoreView::K6Compact, CoreView::K8Compact])
}

#[test]
fn mc_native_mtp_compact_mul1_k2() -> anyhow::Result<()> {
    // MUL1 K2 covers K2/K3-only tier family (#727).
    check_mc_native_mtp_compact(&STANDARD_QUANTS[1], &[CoreView::K6Compact])
}

#[test]
fn mc_native_mtp_compact_fitq() -> anyhow::Result<()> {
    check_mc_native_mtp_compact(&STANDARD_QUANTS[2], &[CoreView::K6Compact, CoreView::K8Compact])
}

#[test]
fn mc_native_mtp_rejects_incomplete_packed_experts() -> anyhow::Result<()> {
    let dir = drafter_snapshot("mcg", 2);
    let selected = CheckpointView::select(dir.path(), CoreView::K8Compact)?;
    for name in ["mtp.layers.0.mlp.experts.0.gate_proj.trellis", "mtp.layers.0.mlp.experts.9.up_proj.trellis"] {
        let mut cp = Checkpoint::open_view(&selected)?;
        Qwen4MoeMc::from_checkpoint(&cp)?;
        cp.tensors.retain(|t| t.meta.name != name);
        cp.weight_map.remove(name);
        assert!(matches!(Qwen4MoeMc::from_checkpoint(&cp), Err(InventoryError::Missing(n)) if n == name));
    }
    Ok(())
}

/// Installed FITQ packages: `CUTEAFD_TEST_FITQ_SNAPSHOTS` lists their snapshots, every matrix rotating in 128.
#[test]
#[ignore = "reads installed packages named by CUTEAFD_TEST_FITQ_SNAPSHOTS"]
fn installed_fitq_packages_plan() -> anyhow::Result<()> {
    for path in std::env::var("CUTEAFD_TEST_FITQ_SNAPSHOTS")?.split(',') {
        let path = std::path::Path::new(path);
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let selected = CheckpointView::select(path, view)?;
            let mc = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&selected)?)?;
            let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
            let catalog = input.expert_catalog()?;
            let exl3 = catalog.exl3().unwrap();
            println!("{} {view}: {} core matrices, routed tiers {:?}", path.display(), mc.core.len(), exl3.decoder_tiers());
            // A kit with the programs of exactly this core takes the package on one RTX.
            if view == CoreView::Original { continue; }
            let kit = tempfile::tempdir()?;
            let programs = testing::qwen4_moe_compact_programs(&mc.core);
            let (manifest, _) = crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit_with(
                kit.path(), false, Some(&programs))?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", exl3.decoder_tiers().try_into()?);
            let plan = input.plan(&mtp_layout_options(1, &manifest, false))?;
            assert!(plan.fits && plan.placement_supported && plan.native_serving_admitted, "{} {view}: {:?}", path.display(), plan.hints);
        }
    }
    Ok(())
}

/// Neither a legacy BF16-only compact view nor original-backed views of the
/// dual publication admit native MTP. The target remains usable without it.
#[test]
fn mc_native_mtp_refuses_bf16_stacks_without_blocking_target() -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit_with, placement::families::qwen4::moe_plan::Model};
    let legacy = snapshot("mcg", 2);
    let dual = drafter_snapshot("mcg", 2);
    for (dir, view) in [(&legacy, CoreView::K8Compact), (&legacy, CoreView::K6Compact),
        (&dual, CoreView::Original), (&dual, CoreView::Fp8Compact)] {
        let input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), view)?, crate::FAMILIES)?;
        let model = Model::open_view(dir.path(), view)?;
        let dense = model.compact_core().map(testing::qwen4_moe_compact_programs)
            .or_else(|| model.fp8_core().map(|core| testing::qwen4_moe_fp8_programs(core, false)));
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [2, 3]);
        let off = input.plan(&mtp_layout_options(1, &manifest, false))?;
        assert!(off.fits && off.native_serving_admitted, "{view}: {:?}", off.hints);
        let on = input.plan(&mtp_layout_options(1, &manifest, true))?;
        assert!(!on.native_serving_admitted);
        for reason in ["BF16 fused", "DFlash2"] {
            assert!(on.hints.iter().any(|h| h.what.contains(reason) || h.how.contains(reason)),
                "{view}: {:?}", on.hints);
        }
    }
    Ok(())
}

/// Explicit CPU replay of installed MC headers. The original always preserves the
/// BF16 source. Compact views may carry either that copy or one complete draft stage.
#[test]
#[ignore = "requires CUTEAFD_QWEN4_MC_SNAPSHOTS with installed MC checkpoints"]
fn installed_qwen4_mc_native_mtp_inventory() -> anyhow::Result<()> {
    let paths = std::env::var("CUTEAFD_QWEN4_MC_SNAPSHOTS")?;
    let mut checked = 0;
    for snapshot in std::env::split_paths(&paths) {
        let mut compact = None;
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let selected = CheckpointView::select(&snapshot, view)?;
            let inventory = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&selected)?)?;
            let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
            let catalog = input.expert_catalog()?;
            let shape = catalog.routed_experts();
            let exl3 = catalog.exl3().unwrap();
            let draft = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0);
            if shape.draft_stages == 0 {
                assert!(draft.is_err());
                assert_eq!(inventory.source_bytes.mtp_experts, 1_610_612_736);
            } else {
                assert_ne!(view, CoreView::Original);
                assert_eq!((shape.draft_stages, shape.draft_experts), (1, 256));
                draft?.device_arena_layout()?;
            }
            if view != CoreView::Original {
                assert_eq!(*compact.get_or_insert(shape.draft_stages), shape.draft_stages);
            }
            println!("{} {view} tiers={:?} draft_stages={}", snapshot.display(),
                exl3.decoder_tiers(), shape.draft_stages);
            checked += 1;
        }
    }
    assert!(checked > 0);
    Ok(())
}

/// Regression for #792 on MC/EXL3 + compact core (`k8-compact`): 1× RTX, 2× RTX,
/// and 1× RTX + 1 Spark (`2752×3`) all charge exact SM120 sub-MiB pool rounding,
/// `token selector`, TP2 exchange tails, and Spark intake tails with zero
/// `Forecast` double-rounding on workspace backings.
#[test]
fn mc_compact_granularity_includes_sub_mib_pool_tp2_and_spark_intake_tails() -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit_with, placement::families::qwen4::moe_plan::Model};
    use cuteafd_loader_placement::{placement::planner::ALLOCATION_GRANULARITY_GROUP, placement::planner::SUB_MIB_POOL_GROUP};
    use cuteafd_loader_placement::plan::fitq_prefill::Request as FitqPrefill;
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::spec::DraftOwnership, plan::ExpertPlacement, plan::MediaMode};

    let dir = drafter_snapshot("fitq", 4);
    let view = CoreView::K8Compact;
    let selected = CheckpointView::select(dir.path(), view)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let model = Model::open_view(dir.path(), view)?;
    let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", k4_tiers("fitq"));

    let has_gran = |items: &[cuteafd_core::memory_layout::Item], needle: &str| {
        items.iter().any(|item| item.group == ALLOCATION_GRANULARITY_GROUP && item.format.contains(needle))
    };

    // 1. 1× RTX + 1 Spark at 2752×3 (same topology as `coordinator_int8.log`).
    let mut spark_layout = LayoutOptions::default();
    spark_layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES];
    spark_layout.spark_bytes = 128 << 30;
    spark_layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
    spark_layout.concurrency = 16;
    spark_layout.decode_graphs = false;
    spark_layout.prefill_unit_rows = Some(2752);
    spark_layout.prefill_waves = 3;
    spark_layout.fitq_prefill = FitqPrefill::Exact;
    spark_layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    spark_layout.workspace_manifest = Some(manifest.clone());
    let spark_opts = PlanOptions {
        placement: ExpertPlacement::Sparks { ranks: 1 },
        vision: MediaMode::Off,
        audio: MediaMode::Off,
        draft_ownership: Some(DraftOwnership::None),
        layout: Some(spark_layout),
        ..Default::default()
    };
    let spark_plan = input.plan(&spark_opts)?;
    assert!(spark_plan.fits && spark_plan.native_serving_admitted, "1×RTX+1Spark k8-compact: {:?}", spark_plan.hints);
    let rtx0_items = &spark_plan.memory_layout.unwrap().devices[0].items;
    assert!(has_gran(rtx0_items, "qwen4moe.rtx0.spark-intake.tail"), "missing spark-intake.tail");
    assert!(rtx0_items.iter().any(|i| i.group.starts_with(SUB_MIB_POOL_GROUP)), "missing sub-MiB pool on 1×RTX+Spark");
    assert!(rtx0_items.iter().any(|i| i.group == "token selector" && i.bytes == 64 * 12), "missing token selector");
    assert!(has_gran(rtx0_items, "qwen4moe.rtx0.decode.workspace-backing")
        && rtx0_items.iter().filter(|i| i.group == ALLOCATION_GRANULARITY_GROUP
            && i.format.contains("workspace-backing"))
            .all(|i| i.format.contains("exact request list, large requests only")),
        "workspace-backing must use IndependentLarge, not Forecast");

    // 2. 2× RTX (MTP on and off) with k8-compact at 2048 rows (EXL3 FP32 receive is
    //    exact 16 MiB -> 0 tail while expert send carries its SM120 tail) and 2752 rows
    //    (nonzero expert receive, expert send, expert reduction, and residual-hops tails).
    for mtp in [false, true] {
        for rows in [2048u64, 2752] {
            let mut opts = mtp_layout_options(2, &manifest, mtp);
            opts.layout.as_mut().unwrap().prefill_rows = rows;
            let dual_plan = input.plan(&opts)?;
            assert!(dual_plan.fits && dual_plan.native_serving_admitted,
                "2×RTX mtp={mtp} rows={rows}: {:?}", dual_plan.hints);
            let layout = dual_plan.memory_layout.unwrap();
            for rank in 0..2 {
                let items = &layout.devices[rank].items;
                assert!(items.iter().any(|i| i.group.starts_with(SUB_MIB_POOL_GROUP)),
                    "2×RTX rtx{rank} rows={rows} sub-MiB pool");
                assert!(has_gran(items, &format!("qwen4moe.tp2.rtx{rank}.expert send.0.tail")),
                    "2×RTX rtx{rank} rows={rows} missing expert send.0.tail");
                if rows == 2752 {
                    for suffix in ["expert receive.0.tail", "expert receive.1.tail", "expert reduction.0.tail"] {
                        assert!(has_gran(items, &format!("qwen4moe.tp2.rtx{rank}.{suffix}")),
                            "2×RTX rtx{rank} rows=2752 missing {suffix}");
                    }
                    assert!(has_gran(items, &format!("qwen4moe.rtx{rank}.residual-hops.tail")),
                        "2×RTX rtx{rank} rows=2752 missing residual-hops.tail");
                }
            }
            assert!(!has_gran(&layout.devices[0].items, "qwen4moe.rtx0.mtp.drafts.tail"),
                "16 KiB mtp.drafts must never claim a 2 MiB Forecast tail");
        }
    }
    Ok(())
}

fn check_mc_fitq2_catalog_and_rtx_cases(cases: &[([usize; 2], [usize; 2], f64, bool)]) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    use cuteafd_loader_io::formats::exl3_storage::{
        tier_tag, Exl3Codebook, FITQ_FORMAT_F32, FITQ_FORMAT_ROTATION,
    };
    use cuteafd_loader_placement::{plan::fitq_prefill::{Policy, Request}, V41Exl3Layer};

    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    for &pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
        testing::install_qwen4_moe_exl3_rtx_package_with_srow(&manifest, "fitq", pair, Some(4), true);
    }
    let fp16_kit = tempfile::tempdir()?;
    let (fp16_manifest, _) = build_union_program_kit(fp16_kit.path(), false)?;
    for &pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
        testing::install_qwen4_moe_exl3_rtx_package_with_srow(&fp16_manifest, "fitq", pair, Some(2), true);
    }

    for &(stored, canonical, rate, allows_fp16) in cases {
        let flat = stored[0] == stored[1];
        let tag = tier_tag(&canonical);
        let expected_pkg = format!("qwen4moe:exl3-k{tag}-fitq");
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_fitq_snapshot(dir.path(), stored, rate, FITQ_FORMAT_F32);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            &view, crate::FAMILIES,
        )?;
        let exl3 = catalog.exl3().expect("FITQ Format 3 EXL3 catalog");
        assert_eq!(exl3.codebook(), Exl3Codebook::FitqF32, "{stored:?} rate={rate}");
        assert_eq!(exl3.decoder_tiers(), &canonical[..], "{stored:?} rate={rate}");
        assert_eq!(exl3.package_name("qwen4moe"), format!("exl3-qwen4moe-k{tag}-fitq"));

        // Verify residency + arena layout on 1× RTX (TP1) and 2× RTX (TP2 ranks 0 and 1),
        // including exact empty-tier projection_counts for flat checkpoints.
        for (world, rank) in [(1, 0), (2, 0), (2, 1)] {
            let res = exl3.residency(V41Exl3Layer::Backbone(0), world, rank)?;
            assert_eq!(res.codebook, Exl3Codebook::FitqF32);
            assert_eq!(res.tiers, canonical);
            if flat {
                let empty_tier = usize::from(canonical[0] == stored[0]);
                let active_tier = 1 - empty_tier;
                assert_eq!(res.projection_counts[empty_tier], [0, 0, 0], "{stored:?} empty tier {empty_tier}");
                assert_eq!(res.projection_counts[active_tier], [256, 256, 256], "{stored:?} active tier");
            } else {
                assert_eq!(res.projection_counts[0], [128, 128, 128], "{stored:?} tier 0");
                assert_eq!(res.projection_counts[1], [128, 128, 128], "{stored:?} tier 1");
            }
            let (_, arena_bytes) = res.device_arena_layout()?;
            assert!(arena_bytes > 0, "{stored:?} TP{world} rank {rank}");
        }

        // Planner census accepts every tensor (0 unclassified, 0 non-MTP rejections) and names the package.
        let report = PlanInput::open_view_with_families(&view, crate::FAMILIES)?.plan(&PlanOptions::default())?;
        assert!(report.unclassified.is_empty(), "{stored:?}: {:?}", report.unclassified);
        assert_eq!(report.experts.as_ref().map(|c| c.package.as_str()), Some(expected_pkg.as_str()));
        let rejected = report.components.iter()
            .filter(|c| c.rejected > 0 && c.component != Component::SpeculatorExpert)
            .collect::<Vec<_>>();
        assert!(rejected.is_empty(), "{stored:?}: {rejected:?}");

        // 1× and 2× RTX EXL3 admission with Format 3 package (A8 + A16) and fail-closed on FP16 package.
        for gpus in [1usize, 2] {
            let auto_plan = Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 2048, Request::Auto)?;
            assert_eq!(auto_plan.fitq_prefill, Policy::Int8, "{stored:?} {gpus} RTX auto");
            assert_eq!(auto_plan.codebook, Exl3Codebook::FitqF32);
            assert_eq!(auto_plan.tiers, canonical);
            let exact_plan = Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 2048, Request::Exact)?;
            assert_eq!(exact_plan.fitq_prefill, Policy::Exact);
            assert_ne!(auto_plan.ranks, exact_plan.ranks, "{stored:?} {gpus} RTX A8 vs A16 workspace");
            assert_eq!(
                Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 2048, Request::Int8)?.fitq_prefill,
                Policy::Int8
            );
            // Mismatched FP16 package (`fitq_srow_bytes: 2`) must fail closed for Format 3 checkpoint.
            let mismatch = Exl3Experts::read(&catalog, Some(&fp16_manifest), 40, gpus, 2048, Request::Auto);
            assert!(mismatch.is_err(), "{stored:?} {gpus} RTX must refuse fitq_srow_bytes=2 package");
        }

        // Format 2 (FP16 row scales): admitted ONLY on the legacy pairs ([4, 1046] & [2020, 2030]),
        // refused fail-closed on all 10 new pairs and 4 flat half steps.
        let fp16_dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_fitq_snapshot(fp16_dir.path(), stored, rate, FITQ_FORMAT_ROTATION);
        let fp16_view = CheckpointView::select(fp16_dir.path(), CoreView::Original)?;
        let fp16_cat = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            &fp16_view, crate::FAMILIES,
        );
        if allows_fp16 {
            let fp16_cat = fp16_cat?;
            let exl3 = fp16_cat.exl3().expect("FP16 FITQ catalog");
            assert_eq!(exl3.codebook(), Exl3Codebook::Fitq, "{stored:?} FP16");
            assert_eq!(exl3.decoder_tiers(), &canonical[..], "{stored:?} FP16");
        } else {
            let err = format!("{:#}", fp16_cat.err().expect("new FITQ pairs/half-steps must reject FP16 format 2"));
            assert!(err.contains("FP32 row scales") || err.contains("fitq_format: 3"), "{stored:?}: {err}");
        }
    }
    Ok(())
}

/// #929: all 12 FITQ pairs (11 Q pairs + t4/q4k6), quarter-step declared `bits`, Format 3 FP32
/// row scales, A16/A8 prefill dispatch, and fail-closed FP16 rejection on the 10 new pairs.
#[test]
fn mc_fitq2_all_pairs_catalog_and_rtx_admission() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{
        FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q4K6,
    };
    check_mc_fitq2_catalog_and_rtx_cases(&[
        ([FITQ_FQ2, FITQ_Q3K2P5], [FITQ_FQ2, FITQ_Q3K2P5], 2.25, false),
        ([FITQ_FQ2, FITQ_FQ3], [FITQ_FQ2, FITQ_FQ3], 2.5, true),
        ([FITQ_Q3K2P5, FITQ_FQ3], [FITQ_Q3K2P5, FITQ_FQ3], 2.75, false),
        ([FITQ_Q3K2P5, FITQ_Q2K3P5], [FITQ_Q3K2P5, FITQ_Q2K3P5], 3.0, false),
        ([FITQ_FQ3, FITQ_Q2K3P5], [FITQ_FQ3, FITQ_Q2K3P5], 3.25, false),
        ([FITQ_FQ3, 4], [FITQ_FQ3, 4], 3.5, false),
        ([FITQ_Q2K3P5, 4], [FITQ_Q2K3P5, 4], 3.75, false),
        ([FITQ_Q2K3P5, FITQ_Q3K4P5], [FITQ_Q2K3P5, FITQ_Q3K4P5], 4.0, false),
        ([4, FITQ_Q3K4P5], [4, FITQ_Q3K4P5], 4.25, false),
        ([4, FITQ_Q3K5], [4, FITQ_Q3K5], 4.5, false),
        ([FITQ_Q3K4P5, FITQ_Q3K5], [FITQ_Q3K4P5, FITQ_Q3K5], 4.75, false),
        ([4, FITQ_Q4K6], [4, FITQ_Q4K6], 4.5, true),
    ])
}

/// #929: all 4 flat half steps (2.5, 3.5, 4.5, 5) and flat integer rates (2, 3, 4, 6) map to
/// their canonical exported pairs with an empty second tier on 1× and 2× RTX.
#[test]
fn mc_fitq2_flat_half_steps_and_integer_rates_catalog_and_rtx_admission() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{
        FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q4K6,
    };
    check_mc_fitq2_catalog_and_rtx_cases(&[
        ([FITQ_Q3K2P5, FITQ_Q3K2P5], [FITQ_Q3K2P5, FITQ_FQ3], 2.5, false),
        ([FITQ_Q2K3P5, FITQ_Q2K3P5], [FITQ_Q2K3P5, 4], 3.5, false),
        ([FITQ_Q3K4P5, FITQ_Q3K4P5], [4, FITQ_Q3K4P5], 4.5, false),
        ([FITQ_Q3K5, FITQ_Q3K5], [4, FITQ_Q3K5], 5.0, false),
        ([FITQ_FQ2, FITQ_FQ2], [FITQ_FQ2, FITQ_FQ3], 2.0, true),
        ([FITQ_FQ3, FITQ_FQ3], [FITQ_FQ2, FITQ_FQ3], 3.0, true),
        ([4, 4], [4, FITQ_Q4K6], 4.0, true),
        ([FITQ_Q4K6, FITQ_Q4K6], [4, FITQ_Q4K6], 6.0, true),
    ])
}

fn check_mc_fitq2_f32_full_matrix(stored: [usize; 2], canonical: [usize; 2], rate: f64) -> anyhow::Result<()> {
    use crate::families::qwen4::core_admission::{CoreCharges, SplitCore};
    use crate::placement::families::qwen4::moe_plan::{
        tests::build_union_program_kit_with, CompactCore, Exl3Experts, Model, MoeDrafter, QwenMoe, Shape,
    };
    use cuteafd_core::{
        memory_layout::Category, memory_policy::DeviceKind, GqaPlaneKvLayout, GqaRowServingLayout,
    };
    use cuteafd_loader_io::formats::{
        dense_trellis::TrellisSide,
        exl3_storage::{Exl3Codebook, FITQ_FORMAT_F32},
    };
    use cuteafd_loader_placement::{
        formats::trellis_core::CoreWeightLayout,
        placement::{
            inventory::PRO_TOTAL_BYTES,
            planner::{serving::BlasHead, Baseline, Budget, EmbeddingHome, Location, Phase},
            reserve,
        },
        plan::fitq_prefill::{Policy, Request},
    };
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::spec::DraftOwnership, plan::MediaMode};

    let draft_dir = tempfile::tempdir()?;
    std::fs::write(
        draft_dir.path().join("config.json"),
        include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
    )?;
    let parsed_drafter = crate::families::qwen4::draft_prefix::ParsedDrafter::read(draft_dir.path())?;

    let check_zero_other = |label: &str, layout: &cuteafd_core::memory_layout::MemoryLayout| {
        for (rank, device) in layout.devices.iter().enumerate() {
            assert!(
                device.items.iter().all(|i| i.group != "other"),
                "{label} rtx{rank} had unexpected other item: {:?}",
                device.items.iter().filter(|i| i.group == "other").collect::<Vec<_>>()
            );
            let bd = reserve::breakdown(
                format!("rtx{rank}"), DeviceKind::Gpu, PRO_TOTAL_BYTES, 0, &device.items,
            );
            assert_eq!(bd.other_bytes, 0, "{label} rtx{rank} other_bytes != 0");
        }
    };

    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_fitq_snapshot(dir.path(), stored, rate, FITQ_FORMAT_F32);

    let mut core_arenas = std::collections::BTreeMap::<String, u64>::new();
    for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let selected = CheckpointView::select(dir.path(), view)?;
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
        let mc = Qwen4MoeMc::from_checkpoint(input.checkpoint())?;
        assert_eq!(mc.codebook, Exl3Codebook::Fitq, "{stored:?} {view}");

        let dense = match view {
            CoreView::K8Compact | CoreView::K6Compact => {
                assert_eq!(mc.core.len(), 261, "{stored:?} {view}");
                for (stem, proj) in &mc.core {
                    assert_eq!(proj.codebook, Exl3Codebook::FitqF32, "{stem}");
                    let layout = CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?;
                    let expected_payload = cuteafd_loader_io::formats::exl3_storage::trellis_bytes(
                        proj.shape[1], proj.shape[0], proj.bits,
                    ) + proj.shape[0] * 4;
                    assert_eq!(layout.payload_bytes()?, expected_payload, "{stem} FP32 srow payload");
                }
                Some(testing::qwen4_moe_compact_programs(&mc.core))
            }
            CoreView::Fp8Compact => Some(testing::qwen4_moe_fp8_programs(&mc.fp8_core, false)),
            CoreView::Original => None,
        };

        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package_with_srow(&manifest, "fitq", canonical, Some(4), true);

        // Compact trellis views: verify CoreCharges accepts fitq_srow_bytes=4 and refuses fitq_srow_bytes=2.
        if matches!(view, CoreView::K8Compact | CoreView::K6Compact) {
            let mut f32_manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
            CoreCharges::from_package(
                &mc.geometry, SplitCore::Trellis(&mc.core), &vec![0; 40], 1, 64, 2048,
                None, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188], &f32_manifest,
            )?;
            f32_manifest["families"]["dense_trellis_k6"]["fitq_srow_bytes"] = serde_json::json!(2);
            let err = CoreCharges::from_package(
                &mc.geometry, SplitCore::Trellis(&mc.core), &vec![0; 40], 1, 64, 2048,
                None, cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, &[188], &f32_manifest,
            ).unwrap_err();
            assert!(format!("{err:#}").contains("FITQ row-scale width differs from checkpoint"), "{err:#}");
        }

        for rtx in [1usize, 2] {
            for (kv, with_draft) in [
                (GqaRowServingLayout::Fp8, false),
                (GqaRowServingLayout::Bf16, false),
                (GqaRowServingLayout::Fp8, true),
            ] {
                // Only run the full KV + drafter matrix on Original & K6Compact to keep test runtime brisk.
                if matches!(view, CoreView::K8Compact | CoreView::Fp8Compact)
                    && (kv != GqaRowServingLayout::Fp8 || with_draft)
                {
                    continue;
                }
                let mut layout = LayoutOptions::default();
                layout.rtx_bytes = vec![PRO_TOTAL_BYTES; rtx];
                layout.head_split = rtx == 2;
                layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
                layout.native_mtp_layers = 0;
                layout.concurrency = 16;
                layout.prefill_rows = 2048;
                layout.decode_graphs = false;
                layout.qwen_kv = kv;
                layout.draft_kv_cache = GqaPlaneKvLayout::Fp8;
                layout.qwen4_moe_drafter_snapshot = with_draft.then(|| draft_dir.path().to_path_buf());
                layout.workspace_manifest = Some(manifest.clone());
                layout.fitq_prefill = Request::Exact;
                let opts = PlanOptions {
                    placement: cuteafd_loader_plan::plan::ExpertPlacement::Local,
                    vision: MediaMode::Off,
                    audio: MediaMode::Off,
                    draft_ownership: Some(DraftOwnership::None),
                    layout: Some(layout),
                    ..Default::default()
                };
                let report = input.plan(&opts)?;
                assert!(
                    report.fits && report.placement_supported && report.native_serving_admitted,
                    "{stored:?} {view} {rtx}xRTX kv={kv:?} draft={with_draft}: {:?}",
                    report.hints
                );
                assert_eq!(report.onboard_layers, Some(40));
                let mem = report.memory_layout.as_ref().unwrap();
                check_zero_other(&format!("{stored:?} {view} {rtx}xRTX kv={kv:?} draft={with_draft}"), mem);
                let draft_arena: u64 = mem.devices[0].items.iter()
                    .filter(|i| i.category == Category::Drafter)
                    .map(|i| i.bytes).sum();
                assert_eq!(draft_arena > 0, with_draft, "{stored:?} {view} {rtx}xRTX draft={with_draft}");
                if rtx == 1 && kv == GqaRowServingLayout::Fp8 && !with_draft {
                    let core_bytes: u64 = mem.devices[0].items.iter()
                        .filter(|i| i.group == "weight arena" && i.category != Category::Experts)
                        .map(|i| i.bytes).sum();
                    core_arenas.insert(view.to_string(), core_bytes);
                }
            }
        }

        // On Original & K6Compact, also verify BMS KV formats (`i4m`, `i4mr`) with and without
        // DFlash2 on 1× and 2× RTX via public `QwenMoe::new` with BMS+RHT128 core exports,
        // plus A8-present vs A16-only `EXL3_PREFILL` dispatch.
        if matches!(view, CoreView::Original | CoreView::K6Compact) {
            let model = Model::open_view(dir.path(), view)?;
            let catalog = input.expert_catalog()?;
            let kit_handle = super::placement::program_kit(Some(&manifest)).expect("installed kit");
            let (expert, base_core) = kit_handle.open(false)?;
            let core_bms = base_core.with_bms_rht128_exports();

            // Verify A16-only package behavior (Auto -> Exact, Int8 -> fail closed).
            let a16_kit = tempfile::tempdir()?;
            let (a16_manifest, _) = build_union_program_kit_with(a16_kit.path(), false, dense.as_ref())?;
            testing::install_qwen4_moe_exl3_rtx_package_with_srow(&a16_manifest, "fitq", canonical, Some(4), false);
            assert_eq!(
                Exl3Experts::read(&catalog, Some(&a16_manifest), 40, 1, 2048, Request::Auto)?.fitq_prefill,
                Policy::Exact
            );
            assert!(
                format!("{:#}", Exl3Experts::read(&catalog, Some(&a16_manifest), 40, 1, 2048, Request::Int8).unwrap_err())
                    .contains("needs int8 prefill programs")
            );

            for rtx in [1usize, 2] {
                let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, rtx, 2048, Request::Auto)?;
                assert_eq!(experts.fitq_prefill, Policy::Int8);
                let compact = CompactCore::read(&model, &kit_handle.manifest()?,
                    cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT, vec![188; rtx], None)?;
                for kv in [GqaRowServingLayout::I4m, GqaRowServingLayout::I4mr] {
                    for with_draft in [false, true] {
                        let shape = Shape {
                            embedding_home: EmbeddingHome::Device(0),
                            rtx,
                            sparks: 0,
                            onboard: Some(40),
                            mtp: false,
                            mtp_on_sparks: false,
                            live_core: false,
                            graphs: false,
                            prefill_rows: 2048,
                            prefill_waves: 1,
                            decode_rows: 64,
                            separate_prefill_slot: false,
                            context_pin: Some(32_768),
                            sequences: 16,
                            retained_marks: 2,
                            pool_pin: None,
                            resident_weight_limit: None,
                            host_cache_bytes: None,
                            mount_mode: Default::default(),
                            kv_format: kv,
                        };
                        let mut budgets = vec![Budget {
                            id: "host".into(),
                            locations: vec![Location::HOST, Location::PINNED],
                            physical_bytes: 256 << 30,
                            logical_bytes: 256 << 30,
                            headroom: 26 << 30,
                            baseline: Baseline::Sampled {
                                free: 220 << 30,
                                phase: Phase::Load,
                                source: "measured host sample".into(),
                            },
                        }];
                        for gpu in 0..rtx {
                            budgets.push(Budget {
                                id: format!("rtx{gpu}"),
                                locations: vec![Location::coordinator(gpu as u8)],
                                physical_bytes: PRO_TOTAL_BYTES,
                                logical_bytes: PRO_TOTAL_BYTES,
                                headroom: 0,
                                baseline: Baseline::Sampled {
                                    free: PRO_TOTAL_BYTES - (1u64 << 30),
                                    phase: Phase::Load,
                                    source: format!("measured rtx{gpu} pre-weight sample"),
                                },
                            });
                        }
                        let blas_head = if model.split_core().is_some() {
                            BlasHead::Native
                        } else {
                            BlasHead::TensorLt
                        };
                        let mut plan = QwenMoe::new(
                            &model, &shape, budgets, &expert, &core_bms, vec![0; rtx], blas_head,
                        )?
                        .with_exl3_experts(experts.clone())?;
                        if let Some(c) = &compact {
                            plan = plan.with_compact_core(c.clone())?;
                        }
                        if with_draft {
                            let drafter = MoeDrafter::new(
                                model.geometry(), &parsed_drafter, 16, 16, 188, GqaPlaneKvLayout::Fp8,
                            )?;
                            plan = plan.with_drafter(drafter)?;
                        }
                        let solved = plan.admit()?;
                        for rank in 0..rtx {
                            let items = solved.items(Location::coordinator(rank as u8))?;
                            let bd = reserve::breakdown(
                                format!("rtx{rank}"), DeviceKind::Gpu, PRO_TOTAL_BYTES, 0, &items,
                            );
                            assert_eq!(bd.other_bytes, 0, "{stored:?} {view} {rtx}xRTX {kv:?} draft={with_draft}");
                        }
                    }
                }
            }
        }
    }
    // Core arena monotonicity: Original > K8Compact > K6Compact and Original > Fp8Compact > K6Compact.
    assert!(core_arenas[&CoreView::Original.to_string()] > core_arenas[&CoreView::K8Compact.to_string()]);
    assert!(core_arenas[&CoreView::K8Compact.to_string()] > core_arenas[&CoreView::K6Compact.to_string()]);
    assert!(core_arenas[&CoreView::Original.to_string()] > core_arenas[&CoreView::Fp8Compact.to_string()]);
    assert!(core_arenas[&CoreView::Fp8Compact.to_string()] > core_arenas[&CoreView::K6Compact.to_string()]);
    Ok(())
}

/// #929: FITQ 2.0 Format 3 mixed Q pair (`3.5+4`, quarter-step `bits = 3.75`) across all 4 core
/// views, 1× & 2× RTX, exact FP32 row-scale core & workspace accounting (0 `"other"` bytes), all 4
/// KV formats (`bf16`, `fp8`, `i4m`, `i4mr`), DFlash2 drafter admission, and `EXL3_PREFILL` A8/A16.
#[test]
fn mc_fitq2_f32_compact_cores_kv_dflash2_mixed_pair() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q2K3P5;
    check_mc_fitq2_f32_full_matrix([FITQ_Q2K3P5, 4], [FITQ_Q2K3P5, 4], 3.75)
}

/// #929: FITQ 2.0 Format 3 flat half step `2.5` (empty Q tier 1 in `[10325, 2030]`) across all 4
/// core views, 1× & 2× RTX, KV formats, DFlash2 drafter, and 0 `"other"` accounting.
#[test]
fn mc_fitq2_f32_compact_cores_kv_dflash2_flat_2p5() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ3, FITQ_Q3K2P5};
    check_mc_fitq2_f32_full_matrix([FITQ_Q3K2P5, FITQ_Q3K2P5], [FITQ_Q3K2P5, FITQ_FQ3], 2.5)
}

/// #929: FITQ 2.0 Format 3 flat half step `4.5` (empty `t4` tier 0 in `[4, 10345]`) across all 4
/// core views, 1× & 2× RTX, KV formats, DFlash2 drafter, and 0 `"other"` accounting.
#[test]
fn mc_fitq2_f32_compact_cores_kv_dflash2_flat_4p5() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K4P5;
    check_mc_fitq2_f32_full_matrix([FITQ_Q3K4P5, FITQ_Q3K4P5], [4, FITQ_Q3K4P5], 4.5)
}

/// #930 (Review #3727 Finding 1): native FITQ 2.0 (`Publication::Fitq2`) is rejected by the
/// generic HF/MC `Family::open` path (directing callers to `Qwen4Fitq2Catalog::open` /
/// `fitq_manifest.json`), and MC compact-core branches (`fp8-compact`, `k6-compact`, `k8-compact`)
/// are explicitly gated on `Publication::Exl3` so `Publication::Fitq2` never accepts MC views.
#[test]
fn fitq2_refuses_generic_open_and_mc_compact_core_views() -> anyhow::Result<()> {
    use crate::families::qwen4::fitq2::{
        test_fixture::{qwen4_moe_fitq2_config, write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec},
        QWEN4_FITQ2_3BPW_PAIR,
    };
    use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;

    let config = qwen4_moe_fitq2_config();
    assert_eq!(Qwen4MoeFp8::publication(&config)?, Publication::Fitq2);

    // 1. Generic `Family::open` rejects native FITQ 2.0 and directs callers to `Qwen4Fitq2Catalog`.
    let cp = Checkpoint {
        view: None,
        snapshot: "/model".into(),
        config: config.clone(),
        quantize_config: None,
        weight_map: Default::default(),
        tensors: Vec::new(),
        missing_shards: Vec::new(),
        shard_bytes: 0,
    };
    let err = match QWEN4_MOE.open(&cp) {
        Ok(_) => anyhow::bail!("expected QWEN4_MOE.open to refuse Publication::Fitq2"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("Qwen4Fitq2Catalog::open") && err.contains("fitq_manifest.json"),
        "expected manifest catalog guidance, got: {err}"
    );

    // 2. Defense-in-depth: even if a `Model` carries `Publication::Fitq2` (and even with
    //    `codebook: Some(FitqF32)`), every MC core view branch refuses keep-list operands.
    let cfg = Qwen4MoeFp8::geometry(&config)?;
    let spec = ModelSpec {
        family: "qwen4_moe",
        architecture: "Qwen4MoeForConditionalGeneration".into(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers: Vec::new(),
        moe: None,
        speculator: None,
        tables: Vec::new(),
        vision: false,
        notes: Vec::new(),
    };
    let head_role = TensorRole::new(Component::LmHead);
    let make_bf16_head = || QuantOperand {
        logical: vec![cfg.vocab_size, cfg.hidden],
        stored: vec![cfg.vocab_size, cfg.hidden],
        encoding: Encoding::Bf16,
        container: "BF16".into(),
        scale: None,
        global_scale: None,
        input_scale: None,
        companions: Vec::new(),
        expert_scale: None,
    };
    let make_trellis_head = |bits: usize| QuantOperand {
        logical: vec![cfg.vocab_size, cfg.hidden],
        stored: vec![cfg.vocab_size / 16, cfg.hidden / 16, bits * 16],
        encoding: Encoding::Exl3 { bits },
        container: "U16".into(),
        scale: None,
        global_scale: None,
        input_scale: None,
        companions: vec!["suh".into(), "svh".into(), "fitq".into()],
        expert_scale: None,
    };

    for core_view in [CoreView::Fp8Compact, CoreView::K6Compact, CoreView::K8Compact] {
        let model = Model {
            fitq_pair: Ok(Some(QWEN4_FITQ2_3BPW_PAIR)),
            cfg: cfg.clone(),
            spec: spec.clone(),
            publication: Publication::Fitq2,
            codebook: Some(Exl3Codebook::FitqF32),
            core_view,
        };
        let bf16_err = model.accepts(&head_role, "lm_head", &mut make_bf16_head()).unwrap_err();
        assert!(
            bf16_err.contains("MC EXL3") && bf16_err.contains(core_view.name()),
            "{core_view:?} BF16 keep-list should fail on Fitq2, got: {bf16_err}"
        );
        let trellis_bits = if core_view == CoreView::K8Compact { 8 } else { 6 };
        let trellis_err = model
            .accepts(&head_role, "lm_head", &mut make_trellis_head(trellis_bits))
            .unwrap_err();
        assert!(
            trellis_err.contains("MC EXL3") && trellis_err.contains("fitq_manifest.json"),
            "{core_view:?} trellis keep-list should fail on Fitq2, got: {trellis_err}"
        );
    }

    // 3. Planner `PlanInput::plan` still inspects native FITQ 2.0 via `fitq2_dense_slices`
    //    without entering `Family::open`.
    let fitq_dir = tempfile::tempdir()?;
    write_qwen4_fitq2_snapshot(
        fitq_dir.path(),
        &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
    )?;
    let input = PlanInput::open_view_with_families(
        &CheckpointView::select(fitq_dir.path(), CoreView::Original)?,
        crate::FAMILIES,
    )?;
    let report = input.plan(&PlanOptions {
        placement: cuteafd_loader_plan::plan::ExpertPlacement::Local,
        ..PlanOptions::default()
    })?;
    let fitq_inv = report.fitq2.expect("native FITQ 2.0 inventory present in PlanReport");
    assert!(fitq_inv.dense_slices.is_some());
    Ok(())
}

/// #1093 / Review #4024 regression:
/// - `CORE_VIEW=original` (BF16 `lm_head`): `BlasHead::TensorLt` / `BlasHead::Gemm` charges
///   `2 MiB` BLAS initialization on rank 0 and `64 MiB` `cuBLAS handles` when `head.gemm()` OR
///   external DFlash2 (`TargetProjection::Bf16` -> `HeadMode::Gemm`) is active (0 B on rank 1).
/// - Split/compact core views (`k6-compact`, `k8-compact`, `fp8-compact`, where `lm_head` is
///   `Qwen4Head::Trellis` or `Qwen4Head::BlockFp8` and `Qwen4Dflash::load` selects
///   `TargetProjection::Native`): both offline planning (`PlanInput::plan`) and direct `QwenMoe`
///   admission pass `BlasHead::Native`, refuse `BlasHead::TensorLt`/`BlasHead::Gemm` fail-closed,
///   and charge **0 B** `cuBLAS handles` and **0 B** `BLAS device initialization` across ALL
///   phases on rank 0 & rank 1 with or without DFlash2 — while RTX bundled vision still
///   independently charges its `qwen4/blas/media` handle (`64 MiB`) + BLAS init (`2 MiB`).
#[test]
fn mc_compact_views_charge_zero_serving_blas_with_and_without_dflash2() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::{
        encoder::{qwen_vision_scratch_bytes, qwen_vision_weight_bytes, QwenEncoders, QWEN4_MOE_VISION_OUTPUT_WIDTH},
        moe_plan::{tests::build_union_program_kit_with, CompactCore, Exl3Experts, Model, MoeDrafter, QwenMoe, Shape},
    };
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
    use cuteafd_loader_placement::{
        placement::{
            inventory::PRO_TOTAL_BYTES,
            planner::{
                serving::{BlasHead, BLAS_INITIALIZATION_OWNER, CUBLAS_HANDLE_OWNER},
                Baseline, Budget, EmbeddingHome, Location, Phase, PhaseOrder,
            },
        },
        plan::fitq_prefill::{CorePrefill, Request},
    };
    use cuteafd_loader_plan::plan::{
        encoder::{EncoderKind, EncoderPlacement},
        layout::LayoutOptions,
        spec::DraftOwnership,
        ExpertPlacement, MediaMode,
    };

    let draft_dir = tempfile::tempdir()?;
    std::fs::write(
        draft_dir.path().join("config.json"),
        include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
    )?;
    let parsed_drafter = crate::families::qwen4::draft_prefix::ParsedDrafter::read(draft_dir.path())?;
    let dir = snapshot("mul1", 4);

    for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let selected = CheckpointView::select(dir.path(), view)?;
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
        let mc = Qwen4MoeMc::from_checkpoint(input.checkpoint())?;
        let dense = match view {
            CoreView::K8Compact | CoreView::K6Compact => Some(testing::qwen4_moe_compact_programs(&mc.core)),
            CoreView::Fp8Compact => Some(testing::qwen4_moe_fp8_programs(&mc.fp8_core, false)),
            CoreView::Original => None,
        };
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mul1", [4, 5]);
        let is_split = view != CoreView::Original;

        // 1. Offline planner (`PlanInput::plan`): covers 1x/2x RTX x TensorLt/Gemm x DFlash2 off/on.
        for rtx in [1usize, 2] {
            for (bf16_head, with_draft) in [
                (BlasHead::TensorLt, false),
                (BlasHead::TensorLt, true),
                (BlasHead::Gemm, false),
                (BlasHead::Gemm, true),
            ] {
                let mut layout = LayoutOptions::default();
                layout.rtx_bytes = vec![PRO_TOTAL_BYTES; rtx];
                layout.head_split = rtx == 2;
                layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
                layout.native_mtp_layers = 0;
                layout.concurrency = 16;
                layout.prefill_rows = 2048;
                layout.decode_graphs = false;
                layout.qwen_kv = GqaRowServingLayout::Fp8;
                layout.draft_kv_cache = GqaPlaneKvLayout::Fp8;
                layout.qwen4_moe_drafter_snapshot = with_draft.then(|| draft_dir.path().to_path_buf());
                layout.workspace_manifest = Some(manifest.clone());
                layout.bf16_target_head = bf16_head;
                let opts = PlanOptions {
                    placement: ExpertPlacement::Local,
                    vision: MediaMode::Off,
                    audio: MediaMode::Off,
                    draft_ownership: Some(DraftOwnership::None),
                    layout: Some(layout),
                    ..Default::default()
                };
                let report = input.plan(&opts)?;
                assert!(
                    report.fits && report.placement_supported && report.native_serving_admitted,
                    "{view} {rtx}xRTX {bf16_head:?} draft={with_draft}: {:?}",
                    report.hints
                );
                let mem = report.memory_layout.as_ref().unwrap();
                for rank in 0..rtx {
                    let items = &mem.devices[rank].items;
                    let owner_bytes = |prefix: &str| {
                        items.iter().filter(|i| i.group.starts_with(prefix)).map(|i| i.bytes).collect::<Vec<_>>()
                    };
                    let expect_init = !is_split && rank == 0;
                    let expect_handle = !is_split && rank == 0 && (bf16_head.gemm() || with_draft);
                    assert_eq!(
                        owner_bytes(BLAS_INITIALIZATION_OWNER),
                        if expect_init { vec![2 << 20] } else { vec![] },
                        "{view} {rtx}xRTX rank{rank} {bf16_head:?} draft={with_draft}: BLAS init"
                    );
                    assert_eq!(
                        owner_bytes(CUBLAS_HANDLE_OWNER),
                        if expect_handle { vec![64 << 20] } else { vec![] },
                        "{view} {rtx}xRTX rank{rank} {bf16_head:?} draft={with_draft}: cuBLAS handles"
                    );
                }
            }
        }

        // 2. Direct `QwenMoe::new` solver contract: fail-closed `BlasHead` direction, phase-by-phase
        //    zero serving BLAS on split views with DFlash2, and preserved RTX vision media BLAS.
        let model = Model::open_view(dir.path(), view)?;
        let catalog = input.expert_catalog()?;
        let kit_handle = super::placement::program_kit(Some(&manifest)).expect("installed kit");
        let (expert, core) = kit_handle.open(false)?;
        let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, Request::Exact)?;
        let drafter = MoeDrafter::new(model.geometry(), &parsed_drafter, 16, 16, 188, GqaPlaneKvLayout::Fp8)?;
        let draft_rows = crate::placement::families::qwen4::moe_plan::draft_head_rows(
            parsed_drafter.config().block,
            16,
        )?;
        let compact = CompactCore::read(&model, &kit_handle.manifest()?, CorePrefill::EXACT, vec![188], Some(draft_rows))?;
        let shape = Shape {
            embedding_home: EmbeddingHome::Device(0),
            rtx: 1,
            sparks: 0,
            onboard: Some(40),
            mtp: false,
            mtp_on_sparks: false,
            live_core: false,
            graphs: false,
            prefill_rows: 2048,
            prefill_waves: 1,
            decode_rows: 64,
            separate_prefill_slot: false,
            context_pin: Some(32_768),
            sequences: 16,
            retained_marks: 2,
            pool_pin: Some(32_768),
            resident_weight_limit: None,
            host_cache_bytes: None,
            mount_mode: Default::default(),
            kv_format: GqaRowServingLayout::Fp8,
        };
        let make_budgets = || {
            vec![
                Budget {
                    id: "host".into(),
                    locations: vec![Location::HOST, Location::PINNED],
                    physical_bytes: 256 << 30,
                    logical_bytes: 256 << 30,
                    headroom: 26 << 30,
                    baseline: Baseline::Sampled {
                        free: 220 << 30,
                        phase: Phase::Load,
                        source: "measured host sample".into(),
                    },
                },
                Budget {
                    id: "rtx0".into(),
                    locations: vec![Location::coordinator(0)],
                    physical_bytes: PRO_TOTAL_BYTES,
                    logical_bytes: PRO_TOTAL_BYTES,
                    headroom: 0,
                    baseline: Baseline::Sampled {
                        free: PRO_TOTAL_BYTES - (1u64 << 30),
                        phase: Phase::Load,
                        source: "measured rtx0 pre-weight sample".into(),
                    },
                },
            ]
        };
        if is_split {
            for wrong in [BlasHead::TensorLt, BlasHead::Gemm] {
                assert!(
                    QwenMoe::new(&model, &shape, make_budgets(), &expert, &core, vec![0], wrong).is_err(),
                    "{view} must refuse {wrong:?}"
                );
            }
            let mut plan = QwenMoe::new(&model, &shape, make_budgets(), &expert, &core, vec![0], BlasHead::Native)?
                .with_exl3_experts(experts.clone())?
                .with_drafter(drafter.clone())?;
            plan = plan.with_compact_core(compact.clone().expect("split compact core"))?;
            let solved = plan.admit()?;
            for &phase in PhaseOrder::TARGET_THEN_DRAFT.phases() {
                let items = solved.items_at(Location::coordinator(0), phase)?;
                assert!(
                    items.iter().all(|i| !i.group.starts_with(CUBLAS_HANDLE_OWNER)
                        && !i.group.starts_with(BLAS_INITIALIZATION_OWNER)),
                    "{view} + DFlash2 without vision must have 0 B serving BLAS at {phase:?}"
                );
            }
            // With RTX0 vision enabled beside compact DFlash2, `qwen4/blas/media` still charges 64 MiB + 2 MiB.
            let vision = QwenEncoders {
                candidates: vec![EncoderPlacement {
                    kind: EncoderKind::Rtx { gpu: 0 },
                    weights: qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
                    scratch: qwen_vision_scratch_bytes(
                        cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
                        QWEN4_MOE_VISION_OUTPUT_WIDTH,
                    ),
                    replicas: vec![],
                    reason: "test".into(),
                    shortfall: 0,
                }],
                media_cache: 0,
                spark_budgets: vec![],
            };
            let with_vision = QwenMoe::new(&model, &shape, make_budgets(), &expert, &core, vec![0], BlasHead::Native)?
                .with_encoders(vision)
                .with_exl3_experts(experts)?
                .with_compact_core(compact.expect("split compact core"))?
                .with_drafter(drafter)?
                .admit()?;
            let ready_items = with_vision.items_at(Location::coordinator(0), Phase::Ready)?;
            let media_handles: Vec<_> = ready_items
                .iter()
                .filter(|i| i.group.starts_with(CUBLAS_HANDLE_OWNER))
                .map(|i| (i.group.as_str(), i.bytes))
                .collect();
            assert_eq!(media_handles.len(), 1, "{view} + vision + DFlash2: {media_handles:?}");
            assert!(media_handles[0].0.contains("qwen4/blas/media") && media_handles[0].1 == 64 << 20);
            let media_init: Vec<_> = ready_items
                .iter()
                .filter(|i| i.group.starts_with(BLAS_INITIALIZATION_OWNER))
                .map(|i| i.bytes)
                .collect();
            assert_eq!(media_init, vec![2 << 20]);
        } else {
            assert!(
                QwenMoe::new(&model, &shape, make_budgets(), &expert, &core, vec![0], BlasHead::Native).is_err(),
                "original view must refuse BlasHead::Native"
            );
        }
    }
    Ok(())
}
