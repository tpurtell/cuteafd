//! MC EXL3 quants of Qwen4-35B-A3B over a synthetic checkpoint in the #607 contract: MCG,
//! MUL1 and FITQ K4 experts (#610), MCG and MUL1 K2 and FITQ SyAv K2/K3 (#619)
//! and K2.5 (t2p5, width key 25, #631), each with the MTP module's routed experts in
//! source BF16 fused stacks (no engine path: DFlash2 speculates). The loader, catalog,
//! plan and the QwenMoe recipe's EXL3 routed owners at CORE_VIEW=original on 1 and 2 RTX,
//! the K8/K6 compact trellis core views' header inventory and plan acceptance, and
//! fp8-compact's block-FP8 keep-list (#613).
use super::*;
use crate::families::qwen4::moe_fp8::{InventoryError, Publication, Qwen4MoeMc};
use crate::plan::checkpoint::{CheckpointView, CoreView};
use crate::plan::{testing, PlanInput, PlanOptions};

const CODEBOOKS: [&str; 3] = ["mcg", "mul1", "fitq"];

/// One MC quant: codebook, target-layer routed width, the decoder tiers the catalog
/// resolves and the routed package the plan selects.
struct Quant {
    codebook: &'static str,
    bits: usize,
    tiers: [usize; 2],
    package: &'static str,
}

const QUANTS: [Quant; 8] = [
    Quant { codebook: "mcg", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45-mul1" },
    Quant { codebook: "fitq", bits: 4, tiers: [4, 6], package: "qwen4moe:exl3-k46-fitq" },
    Quant { codebook: "mcg", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23" },
    Quant { codebook: "mul1", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    Quant { codebook: "fitq", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-fitq" },
    Quant { codebook: "fitq", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23-fitq" },
    Quant { codebook: "fitq", bits: FITQ_T2P5, tiers: [FITQ_T2P5, 3], package: "qwen4moe:exl3-k2p53-fitq" },
];

use crate::formats::exl3_storage::FITQ_T2P5;

/// Whether a quant's package is FITQ t2p5/t3 (#631): cooperative A16, no A8 prefill.
fn t2p5(quant: &Quant) -> bool { quant.tiers[0] == FITQ_T2P5 }

fn snapshot(codebook: &'static str, bits: usize) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, bits);
    dir
}

/// The K4 quants' decoder tiers: FITQ t4/t6, MCG/MUL1 K4/K5.
fn k4_tiers(codebook: &str) -> [usize; 2] {
    if codebook == "fitq" { [4, 6] } else { [4, 5] }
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
    for (codebook, declared) in [("mcg", crate::Exl3Codebook::Mcg), ("mul1", crate::Exl3Codebook::Mul1),
        ("fitq", crate::Exl3Codebook::Fitq)] {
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
            for (stem, projection) in &mc.core {
                assert_eq!((projection.bits, projection.codebook), (bits, declared), "{stem}");
                assert_eq!(Some(projection.shape), core::compact_core_shape(&mc.geometry, stem), "{stem}");
                assert_eq!(projection.split, crate::formats::trellis_core::CoreSplit::Whole, "{stem}");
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
            let mut operand = crate::plan::format::detect(crate::plan::format::group_by_stem(&members).values().next()
                .unwrap()).unwrap();
            let role = QWEN4_MOE.classify(model.spec(), "lm_head.weight").unwrap();
            model.accepts(&role, "lm_head", &mut operand).map_err(anyhow::Error::msg)?;
            let mut narrow = operand.clone();
            narrow.encoding = crate::plan::format::Encoding::Exl3 { bits: 4 };
            assert!(model.accepts(&role, "lm_head", &mut narrow).unwrap_err().contains("K6 or K8"));
            // Review #2008: the plan census holds the view's width. The other compact width,
            // and a BF16 keep-list operand, are refused in this view.
            let mut other = operand.clone();
            other.encoding = crate::plan::format::Encoding::Exl3 { bits: 14 - bits };
            let error = model.accepts(&role, "lm_head", &mut other).unwrap_err();
            assert!(error.contains(&format!("requires K{bits}")), "{error}");
            let mut native = operand.clone();
            native.encoding = crate::plan::format::Encoding::Bf16;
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

#[test]
fn mc_views_plan_with_every_tensor_classified() -> anyhow::Result<()> {
    // Every view's whole checkpoint goes through the planner's census: the compact views'
    // trellis head (`lm_head.{trellis, suh, svh, <codebook>}`) once matched no rule and
    // refused every k8/k6-compact launch, while the per-tensor contract tests passed.
    for quant in &QUANTS {
        let codebook = format!("{} K{}", quant.codebook, quant.bits);
        let dir = snapshot(quant.codebook, quant.bits);
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let input = crate::plan::PlanInput::open_view(&CheckpointView::select(dir.path(), view)?)?;
            let report = input.plan(&crate::plan::PlanOptions::default())?;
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
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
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
        // FITQ SyAv projections are the t2/t2p5/t3 codes, with their row scales.
        if codebook == "fitq" {
            let code = if bits == FITQ_T2P5 { "fitq_t2p5".to_owned() } else { format!("fitq_t{bits}") };
            assert!(exl3.projections.values().filter(|p| p.name.starts_with("model.")).all(|p|
                p.codebook.native_name(p.bits) == code));
        }
    }
    Ok(())
}

/// The routed packages the plan names, per stored expert width and codebook.
#[test]
fn mc_package_follows_the_routed_width_family() {
    use crate::Exl3Codebook::{Fitq, Mcg, Mul1};
    for (bits, codebook, package) in [(4, Mcg, Some("qwen4moe:exl3-k45")), (5, Mul1, Some("qwen4moe:exl3-k45-mul1")),
        (2, Mcg, Some("qwen4moe:exl3-k23")), (2, Mul1, Some("qwen4moe:exl3-k23-mul1")),
        (4, Fitq, Some("qwen4moe:exl3-k46-fitq")), (6, Fitq, Some("qwen4moe:exl3-k46-fitq")),
        (2, Fitq, Some("qwen4moe:exl3-k23-fitq")), (3, Fitq, Some("qwen4moe:exl3-k23-fitq")),
        (FITQ_T2P5, Fitq, Some("qwen4moe:exl3-k2p53-fitq")),
        // No shipped package: uniform MCG/MUL1 K3 resolves k34, FITQ K5/plain8 has no routed tier,
        // and 2.5 is FITQ's alone.
        (3, Mcg, None), (3, Mul1, None), (6, Mcg, None), (5, Fitq, None), (8, Fitq, None),
        (FITQ_T2P5, Mcg, None), (FITQ_T2P5, Mul1, None)] {
        assert_eq!(mc_package(bits, codebook, false).as_deref(), package, "K{bits} {codebook:?}");
    }
    // Beside t2p5 routed experts, t3 projections decode in the t2p5/t3 package (#631); the
    // split and MCG/MUL1 packages do not move.
    for (bits, codebook, package) in [(3, Fitq, Some("qwen4moe:exl3-k2p53-fitq")),
        (FITQ_T2P5, Fitq, Some("qwen4moe:exl3-k2p53-fitq")), (4, Fitq, Some("qwen4moe:exl3-k46-fitq")),
        (2, Mcg, Some("qwen4moe:exl3-k23"))] {
        assert_eq!(mc_package(bits, codebook, true).as_deref(), package, "K{bits} {codebook:?} beside t2p5");
    }
}

#[test]
fn mc_plan_routes_experts_to_the_quant_package_and_accepts_compact_views() -> anyhow::Result<()> {
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = snapshot(codebook, bits);
        let report = PlanInput::open(dir.path())?.plan(&PlanOptions::default())?;
        assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
        let contract = report.experts.as_ref().expect("routed expert contract");
        assert_eq!(contract.package, quant.package, "{codebook} K{bits}");
        // Spark ranks take the K4 packages' even worlds only (no compact storage); the K2/K3
        // packages have no Spark layouts yet (#630). RTX runs every layer locally either way.
        let worlds: &[usize] = if bits == 4 { &[1, 2, 4] } else { &[] };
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
            let report = PlanInput::open_view(&view)?.plan(&PlanOptions::default())?;
            assert_eq!(report.experts.as_ref().map(|c| c.package.as_str()), Some(quant.package), "{codebook} K{bits} {compact}");
            for component in &report.components {
                assert!(component.component == Component::SpeculatorExpert || component.rejected == 0,
                    "{codebook} {compact} {:?}: {:?}", component.component, component.rejections);
            }
        }

    }
    Ok(())
}

/// The offline `--layout` plan prices every routed layer as the shared EXL3 executor's owners
/// (one packed arena and the installed package's workspace per rank) on 1 RTX (whole) and
/// 2 RTX (TP2 halves), and fails closed without the quant's package. `FITQ_PREFILL=int8`
/// sizes the FITQ A8 prefill exports (t4/t6, and SyAv t2/t3 since #629); MCG and MUL1 price
/// the A16 workspace whatever it says.
#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use crate::plan::fitq_prefill::Policy;
    use crate::plan::{layout::LayoutOptions, MediaMode};
    let options = |rtx: usize, manifest: &std::path::Path, fitq: Policy| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = fitq;
        PlanOptions { placement: crate::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(crate::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = snapshot(codebook, bits);
        let input = PlanInput::open(dir.path())?;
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
        let policies = if codebook == "fitq" || bits == 4 { &[Policy::Int8, Policy::Exact][..] } else { &[Policy::Int8] };
        let mut workspace = Vec::new();
        for &policy in policies {
            for rtx in [1usize, 2] {
                let report = input.plan(&options(rtx, &manifest, policy))?;
                assert!(report.fits && report.placement_supported && report.native_serving_admitted,
                    "{codebook} K{bits} {rtx} RTX {policy}: {:?}", report.hints);
                assert_eq!(report.onboard_layers, Some(40));
                assert!(report.wip_launchable() && !report.executable());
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
        // A kit without the compact-core stage programs refuses the compact views by name.
        let compact = PlanInput::open_view(&CheckpointView::select(dir.path(), CoreView::K8Compact)?)?
            .plan(&options(1, &manifest, Default::default()))?;
        assert!(!compact.native_serving_admitted && compact.hints.iter().any(|h| h.what.contains("compact-core stage")),
            "{codebook} K{bits}: {:?}", compact.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
        // FITQ_PREFILL=int8 sizes the FITQ A8 prefill exports; other codebooks, and the
        // cooperative-only FITQ t2p5/t3 package (#631), ignore it.
        if workspace.len() == 2 {
            assert_eq!(workspace[0] != workspace[1], codebook == "fitq" && !t2p5(quant),
                "{codebook} K{bits}: {workspace:?}");
        }
    }
    Ok(())
}

/// Compact views (#610) price the trellis keep-list in the core arenas and the compact core's
/// own owners (each rank's decode/prefill projection scratch and stage planes, rank 0's head
/// scratch) from the dense trellis package beside a kit carrying the stage programs, on 1 and
/// 2 RTX for every codebook; FITQ_PREFILL=int8 needs the package's A8 programs.
#[test]
fn mc_compact_layouts_price_the_trellis_core_on_one_and_two_rtx() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit_with, Model};
    use crate::plan::{layout::LayoutOptions, MediaMode};
    use cuteafd_core::memory_layout::Category;
    let options = |rtx: usize, manifest: &std::path::Path, fitq: crate::plan::fitq_prefill::Policy| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = fitq;
        PlanOptions { placement: crate::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(crate::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = snapshot(codebook, bits);
        let mut arenas = Vec::new();
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let input = PlanInput::open_view(&CheckpointView::select(dir.path(), view)?)?;
            let model = Model::open_view(dir.path(), view)?;
            let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
            let kit = tempfile::tempdir()?;
            let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
            if codebook == "fitq" && view != CoreView::Original {
                let refused = input.plan(&options(1, &manifest, crate::plan::fitq_prefill::Policy::Int8))?;
                assert!(!refused.native_serving_admitted && refused.hints.iter()
                    .any(|h| h.what.contains("FITQ_PREFILL=int8")), "{view}: {:?}", refused.hints);
            }
            for rtx in [1usize, 2] {
                let report = input.plan(&options(rtx, &manifest, crate::plan::fitq_prefill::Policy::Exact))?;
                assert!(report.fits && report.native_serving_admitted, "{codebook} {view} {rtx} RTX: {:?}", report.hints);
                let layout = report.memory_layout.as_ref().unwrap();
                for device in &layout.devices {
                    let bytes = device.items.iter().filter(|item| item.group == "compact core")
                        .map(|item| item.bytes).sum::<u64>();
                    assert_eq!(bytes > 0, view != CoreView::Original, "{codebook} {view} {rtx} RTX");
                }
                // One RTX: exactly the rank's named requests (and their request tails).
                if let (1, Some(core)) = (rtx, model.compact_core()) {
                    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
                    let charges = crate::families::qwen4::core_admission::CoreCharges::from_package(model.geometry(),
                        crate::families::qwen4::core_admission::SplitCore::Trellis(core), &vec![0; 40], 1, 64, 2048,
                        None, crate::plan::fitq_prefill::Policy::Exact, &manifest)?;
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
    }
    Ok(())
}

/// DECODE_ROWS=128 readiness of the MC routed path: the exl3-qwen4moe packages carry an
/// m128 export, and the 128-row decode/verify bucket binds A16 even under
/// FITQ_PREFILL=int8 (A8 siblings start above it), so a 128-row decode slot prices the
/// same EXL3 owners in both FITQ policies; the 1 and 2 RTX owners bind at 128 rows.
#[test]
fn mc_routed_owners_bind_128_decode_rows_on_a16() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    use crate::plan::fitq_prefill::{Policy, ROUTED_DECODE_ROWS};
    assert_eq!(ROUTED_DECODE_ROWS, 128);
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook, 4);
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
        for gpus in [1, 2] {
            let read = |rows, policy| Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, rows, policy);
            let decode = read(128, Policy::Int8)?;
            assert_eq!(decode.ranks, read(128, Policy::Exact)?.ranks, "{codebook} {gpus} RTX");
            assert!(decode.ranks.iter().all(|rank| rank.workspace.iter().any(|(_, bytes)| *bytes > 0)));
            // A FITQ prefill wider than the decode bucket binds the A8 siblings.
            assert_eq!(read(2048, Policy::Int8)?.ranks != read(2048, Policy::Exact)?.ranks, codebook == "fitq",
                "{codebook} {gpus} RTX");
        }
    }
    Ok(())
}

/// Spark placement by format: the K4 packages take Spark ranks at 1, 2 or 4 (#614,
/// spark_tests), while the K2/K3 packages (MCG/MUL1 K2 and the FITQ SyAv t2/t3 package whose
/// SM121 kernels exist, #630) are refused by name until their Spark layouts exist.
#[test]
fn mc_spark_placement_takes_k4_and_refuses_k2_k3_until_their_layouts_exist() -> anyhow::Result<()> {
    for quant in &QUANTS {
        let dir = snapshot(quant.codebook, quant.bits);
        let input = PlanInput::open(dir.path())?;
        for ranks in [1usize, 2, 4] {
            let options = PlanOptions { placement: crate::plan::ExpertPlacement::Sparks { ranks }, ..Default::default() };
            let report = input.plan(&options)?;
            let refusal = report.hints.iter().find(|hint| hint.what.contains("no Spark layouts yet"));
            if quant.bits == 4 {
                assert!(refusal.is_none(), "{} K4 {ranks} Sparks: {:?}", quant.codebook, report.hints);
                continue;
            }
            assert!(!report.placement_supported && refusal.is_some_and(|hint|
                hint.what.starts_with(&format!("{} TP{ranks}:", quant.package)) && hint.what.contains("#630")),
                "{} K{} {ranks} Sparks: {:?}", quant.codebook, quant.bits, report.hints);
        }
    }
    Ok(())
}

/// FITQ_PREFILL=int8 follows the installed package's A8 prefill programs, not a width list
/// (#680): every FITQ package that ships `m<capacity>-a8` siblings (t4/t6 and SyAv t2/t3)
/// binds them, the same package without them (cooperative A16 only, as t2p5 ships, #631)
/// resolves exact and prices the A16 owners, and MCG/MUL1 resolve exact whatever is installed.
#[test]
fn mc_routed_int8_prefill_follows_the_package_a8_programs() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    use crate::placement::rtx_onboard::package_ships_a8;
    use crate::plan::fitq_prefill::Policy;
    // The fixture ships A8 siblings only for the FITQ tier sets the packager builds them for
    // (t4/t6, t2/t3): any other FITQ tier set installs A16 programs only (review #2396).
    let other = tempfile::tempdir()?;
    let (other_manifest, _) = build_union_program_kit(other.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&other_manifest, "fitq", [2, 5]);
    assert!(!package_ships_a8(&other_manifest.parent().unwrap().join("exl3/exl3-qwen4moe-k25-fitq/rtx-tp1"))?);
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = snapshot(codebook, bits);
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, quant.tiers);
        let package = manifest.parent().unwrap().join("exl3")
            .join(quant.package.replace("qwen4moe:exl3-", "exl3-qwen4moe-"));
        let read = |gpus, policy| Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 2048, policy);
        // The t2p5/t3 package (#631) is cooperative A16 only: installed without A8 siblings.
        let a8 = codebook == "fitq" && !t2p5(quant);
        for gpus in [1usize, 2] {
            let root = package.join(format!("rtx-tp{gpus}"));
            assert_eq!(package_ships_a8(&root)?, a8, "{codebook} K{bits} {gpus} RTX");
            let int8 = read(gpus, Policy::Int8)?;
            assert_eq!(int8.fitq_prefill, if a8 { Policy::Int8 } else { Policy::Exact },
                "{codebook} K{bits} {gpus} RTX");
            assert_eq!(read(gpus, Policy::Exact)?.fitq_prefill, Policy::Exact);
        }
        if !a8 {
            continue;
        }
        // Drop the A8 siblings: the package now ships A16 programs only and int8 resolves exact.
        for gpus in [1usize, 2] {
            let root = package.join(format!("rtx-tp{gpus}"));
            for entry in std::fs::read_dir(&root)? {
                let path = entry?.path();
                if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("-a8")) {
                    std::fs::remove_dir_all(path)?;
                }
            }
            assert!(!package_ships_a8(&root)?);
            let int8 = read(gpus, Policy::Int8)?;
            assert_eq!(int8.fitq_prefill, Policy::Exact, "K{bits} {gpus} RTX without A8 programs");
            assert_eq!(int8.ranks, read(gpus, Policy::Exact)?.ranks, "K{bits} {gpus} RTX");
        }
    }
    Ok(())
}

/// fp8-compact (#613) reads the original view's BF16 keep-list and converts exactly the MC
/// manifest's original `core_tensors` (the 261 keep-list projections, the head included):
/// every narrow and routing tensor stays BF16, the inventory charges no trellis core, and a
/// keep-list source that is not BF16 is refused before any weight is read.
#[test]
fn mc_fp8_compact_inventory_converts_exactly_the_keep_list() -> anyhow::Result<()> {
    use crate::families::qwen4::core::{expected, fp8_projections};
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
    let input = crate::plan::PlanInput::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
    let report = input.plan(&crate::plan::PlanOptions::default())?;
    let head = report.components.iter().find(|c| c.component == Component::LmHead).unwrap();
    assert_eq!(head.rejected, 0, "{:?}", head.rejections);
    let role = QWEN4_MOE.classify(model.spec(), "lm_head.weight").unwrap();
    let members = checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with("lm_head.")).cloned()
        .collect::<Vec<_>>();
    let mut operand = crate::plan::format::detect(crate::plan::format::group_by_stem(&members).values().next()
        .unwrap()).unwrap();
    assert_eq!(operand.encoding, crate::plan::format::Encoding::Bf16);
    model.accepts(&role, "lm_head", &mut operand).map_err(anyhow::Error::msg)?;
    let mut wrong = operand.clone();
    wrong.logical = vec![248320, 1024];
    let error = model.accepts(&role, "lm_head", &mut wrong).unwrap_err();
    assert!(error.contains("fp8-compact") && error.contains("BF16"), "{error}");
    let mut trellis = operand.clone();
    trellis.encoding = crate::plan::format::Encoding::Exl3 { bits: 8 };
    let error = model.accepts(&role, "lm_head", &mut trellis).unwrap_err();
    assert!(error.contains("fp8-compact"), "{error}");
    Ok(())
}

/// fp8-compact (#613) end to end through the offline `--layout` plan on 1 and 2 RTX for every
/// codebook: the converted keep-list prices E4M3 values plus 128x128 block scales in the core
/// arenas (smaller than the original BF16 core, larger than K6), and the split core's owners
/// (each rank's 256-byte FP8 scratch plane and stage planes per slot, rank 0's head plane) come
/// from the installed native FP8 projections beside a kit carrying the stage programs. Without
/// those projections the plan refuses by name.
#[test]
fn mc_fp8_compact_layouts_price_the_block_fp8_core_on_one_and_two_rtx() -> anyhow::Result<()> {
    use crate::families::qwen4::core_admission::{CoreCharges, CoreWeight, SplitCore};
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit_with, CompactCore, Model};
    use crate::plan::{layout::LayoutOptions, MediaMode};
    use cuteafd_core::memory_layout::Category;
    let options = |rtx: usize, manifest: &std::path::Path| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = false;
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.fitq_prefill = crate::plan::fitq_prefill::Policy::Exact;
        PlanOptions { placement: crate::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
            draft_ownership: Some(crate::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
    };
    let core_arena = |report: &crate::plan::PlanReport| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
        .filter(|item| item.group == "weight arena" && item.category != Category::Experts).map(|item| item.bytes)
        .sum::<u64>();
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook, 4);
        let model = Model::open_view(dir.path(), CoreView::Fp8Compact)?;
        let fp8 = model.fp8_core().expect("fp8-compact keep-list");
        assert!(model.compact_core().is_none() && matches!(model.split_core(), Some(SplitCore::Fp8(_))));
        let input = PlanInput::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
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
        for rtx in [1usize, 2] {
            let opts = options(rtx, &manifest);
            let report = input.plan(&opts)?;
            assert!(report.fits && report.native_serving_admitted, "{codebook} {rtx} RTX: {:?}", report.hints);
            let layout = report.memory_layout.as_ref().unwrap();
            // Each rank's loaded-code forecast counts the native FP8 projections it loads beside
            // the selected stage programs (the daemon's pending code adds the same names).
            let shape = super::placement::build_shape(model.geometry(), opts.layout.as_ref().unwrap(), 0, 2048, 1);
            let compact = CompactCore::read(&model, &kit_handle.manifest()?, crate::plan::fitq_prefill::Policy::Exact,
                None)?.expect("fp8-compact split core");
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
                None, crate::plan::fitq_prefill::Policy::Exact, &installed)?;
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
        let fp8_arena = core_arena(&input.plan(&options(1, &manifest))?);
        let original_report = PlanInput::open_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?
            .plan(&options(1, &manifest))?;
        let k6_model = Model::open_view(dir.path(), CoreView::K6Compact)?;
        let k6_kit = tempfile::tempdir()?;
        let (k6_manifest, _) = build_union_program_kit_with(k6_kit.path(), false,
            k6_model.compact_core().map(testing::qwen4_moe_compact_programs).as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&k6_manifest, codebook, k4_tiers(codebook));
        let k6_report = PlanInput::open_view(&CheckpointView::select(dir.path(), CoreView::K6Compact)?)?
            .plan(&options(1, &k6_manifest))?;
        let (original, k6) = (core_arena(&original_report), core_arena(&k6_report));
        // E4M3 halves each keep-list projection's BF16 bytes, plus its FP32 block scales.
        let bf16 = fp8.values().map(|[n, k]| (n * k * 2) as u64).sum::<u64>();
        let converted = fp8.values().map(|[n, k]| (n * k + n / 128 * (k / 128) * 4) as u64).sum::<u64>();
        assert!(original > fp8_arena && fp8_arena > k6, "{codebook}: {original} {fp8_arena} {k6}");
        let saved = original - fp8_arena;
        assert!(saved.abs_diff(bf16 - converted) < 64 << 20, "{codebook}: saved {saved}, expected {}", bf16 - converted);
    }
    Ok(())
}

/// DECODE_ROWS above 64 binds the canonical m128 GEMV stage for decode and the head (never the
/// prefill stage), and a package without it refuses.
#[test]
fn mc_fp8_compact_wide_decode_binds_the_m128_gemv_stage() -> anyhow::Result<()> {
    use crate::families::qwen4::core_admission::{fp8_head_rows, CoreCharges, SplitCore};
    let dir = snapshot("mcg", 4);
    let model = crate::placement::families::qwen4::moe_plan::Model::open_view(dir.path(), CoreView::Fp8Compact)?;
    let fp8 = model.fp8_core().unwrap();
    let charge = |programs: &serde_json::Value, decode| CoreCharges::from_package(model.geometry(),
        SplitCore::Fp8(fp8), &vec![0; 40], 1, decode, 2048, Some(128), crate::plan::fitq_prefill::Policy::Exact,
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
        let report = PlanInput::open_view(&view)?.plan(&PlanOptions::default())?;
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

/// Only target routed experts select the t2p5/t3 package (review #2590): a 40-int16 tile in
/// the native MTP layer's experts (a draft stage the expert catalog leaves out of the decoder
/// tiers) leaves a t3 target on its K2/K3 package.
#[test]
fn mtp_experts_never_select_the_fitq_t2p5_package() {
    use crate::formats::exl3_storage::trellis_width;
    let header = |name: &str, bits: usize| crate::plan::checkpoint::CheckpointTensor {
        shard: "model.safetensors".into(),
        meta: crate::catalog::SafetensorsTensorMetadata { name: name.into(),
            dtype: cuteafd_core::DType::from_safetensors("I16"), shape: vec![128, 32, trellis_width(bits)],
            byte_offset: 0, byte_length: 0 },
    };
    let checkpoint = |target: usize, mtp: usize| Checkpoint { view: None, snapshot: "/model".into(),
        config: serde_json::Value::Null, quantize_config: None, weight_map: Default::default(),
        tensors: vec![header("model.language_model.layers.0.mlp.experts.0.down_proj.trellis", target),
            header("mtp.layers.0.mlp.experts.0.down_proj.trellis", mtp)],
        missing_shards: Vec::new(), shard_bytes: 0 };
    assert!(!routed_fitq_t2p5(&checkpoint(3, FITQ_T2P5)));
    assert!(routed_fitq_t2p5(&checkpoint(FITQ_T2P5, 4)));
    assert!(!routed_fitq_t2p5(&checkpoint(3, 4)));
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
    use crate::plan::{layout::LayoutOptions, spec::DraftOwnership, MediaMode};
    let mut layout = LayoutOptions::default();
    layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx];
    layout.head_split = rtx == 2;
    layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
    layout.native_mtp_layers = usize::from(mtp);
    layout.concurrency = 16;
    layout.prefill_rows = 2048;
    layout.decode_graphs = false;
    layout.workspace_manifest = Some(manifest.to_path_buf());
    layout.fitq_prefill = crate::plan::fitq_prefill::Policy::Exact;
    PlanOptions { placement: crate::plan::ExpertPlacement::Local, vision: MediaMode::Off, audio: MediaMode::Off,
        draft_ownership: Some(if mtp { DraftOwnership::NativeMtp } else { DraftOwnership::None }),
        layout: Some(layout), ..Default::default() }
}

/// The compact drafter is one unsplit expert layer in the target package,
/// including when K2/K3 is the only installed tier family (#727).
#[test]
fn mc_native_mtp_compact_uses_package_width_and_rank_zero() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit_with, Model};
    use cuteafd_core::memory_layout::{Category, DeviceLayout};
    let group = |device: &DeviceLayout, name: &str| device.items.iter()
        .filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>();
    let drafter = |device: &DeviceLayout| device.items.iter()
        .filter(|item| item.group == "weight arena" && item.category == Category::Drafter)
        .map(|item| item.bytes).sum::<u64>();
    for quant in &QUANTS {
        let (codebook, bits) = (quant.codebook, quant.bits);
        let dir = drafter_snapshot(codebook, bits);
        let mut workspace_bytes = None;
        for view in [CoreView::K6Compact, CoreView::K8Compact] {
            let selected = CheckpointView::select(dir.path(), view)?;
            let input = PlanInput::open_view(&selected)?;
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
            let draft_bytes = arena(crate::V41Exl3Layer::Dspark(0))?;
            assert_eq!(draft_bytes, arena(crate::V41Exl3Layer::Backbone(39))?);
            assert!(exl3.residency(crate::V41Exl3Layer::Dspark(1), 1, 0).is_err());

            let model = Model::open_view(dir.path(), view)?;
            let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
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
    }
    Ok(())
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

/// Neither a legacy BF16-only compact view nor original-backed views of the
/// dual publication admit native MTP. The target remains usable without it.
#[test]
fn mc_native_mtp_refuses_bf16_stacks_without_blocking_target() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit_with, Model};
    let legacy = snapshot("mcg", 2);
    let dual = drafter_snapshot("mcg", 2);
    for (dir, view) in [(&legacy, CoreView::K8Compact), (&legacy, CoreView::K6Compact),
        (&dual, CoreView::Original), (&dual, CoreView::Fp8Compact)] {
        let input = PlanInput::open_view(&CheckpointView::select(dir.path(), view)?)?;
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
            let input = PlanInput::open_view(&selected)?;
            let catalog = input.expert_catalog()?;
            let shape = catalog.routed_experts();
            let exl3 = catalog.exl3().unwrap();
            let draft = exl3.residency(crate::V41Exl3Layer::Dspark(0), 1, 0);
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
