//! MC EXL3 quants of Qwen4-35B-A3B (MCG, MUL1, FITQ K4 experts; #610 milestone 1) over a
//! synthetic checkpoint in the #607 contract: the loader, catalog, plan and the QwenMoe
//! recipe's EXL3 routed owners at CORE_VIEW=original on 1 and 2 RTX.
use super::*;
use crate::families::qwen4::moe_fp8::{InventoryError, Publication, Qwen4MoeMc};
use crate::plan::checkpoint::{CheckpointView, CoreView};
use crate::plan::{testing, PlanInput, PlanOptions};

const CODEBOOKS: [&str; 3] = ["mcg", "mul1", "fitq"];

fn snapshot(codebook: &'static str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook);
    dir
}

fn package(codebook: &str) -> &'static str {
    match codebook { "fitq" => "qwen4moe:exl3-k46-fitq", "mul1" => "qwen4moe:exl3-k45-mul1", _ => "qwen4moe:exl3-k45" }
}

#[test]
fn mc_configs_open_as_exl3_publications_and_keep_the_official_geometry() {
    for codebook in CODEBOOKS {
        let config = testing::qwen4_moe_mc_config(codebook);
        assert_eq!(Qwen4MoeFp8::publication(&config).unwrap(), Publication::Exl3);
        let model = QWEN4_MOE.open(&Checkpoint { view: None, snapshot: "/model".into(), config: config.clone(),
            quantize_config: None, weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(),
            shard_bytes: 0 }).unwrap();
        assert_eq!((model.spec().family, model.spec().layers.len()), ("qwen4_moe", 40));
        assert!(model.spec().notes[0].contains("MC EXL3 K4"), "{:?}", model.spec().notes);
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
        let dir = snapshot(codebook);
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
        // Compact core views carry trellis cores the BF16 coordinator programs cannot run (M2).
        for compact in [CoreView::K8Compact, CoreView::K6Compact] {
            let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), compact)?)?;
            let error = Qwen4MoeMc::from_checkpoint(&checkpoint).unwrap_err().to_string();
            assert!(error.contains(compact.name()) && error.contains("CORE_VIEW=original"), "{error}");
        }
    }
    Ok(())
}

#[test]
fn mc_expert_catalog_selects_the_qwen4moe_package_per_codebook() -> anyhow::Result<()> {
    for (codebook, expected, tiers, name) in [
        ("mcg", crate::Exl3Codebook::Mcg, [4, 5], "exl3-qwen4moe-k45"),
        ("mul1", crate::Exl3Codebook::Mul1, [4, 5], "exl3-qwen4moe-k45-mul1"),
        ("fitq", crate::Exl3Codebook::Fitq, [4, 6], "exl3-qwen4moe-k46-fitq"),
    ] {
        let dir = snapshot(codebook);
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let exl3 = catalog.exl3().expect("EXL3 routed catalog");
        assert_eq!((exl3.codebook(), exl3.decoder_tiers()), (expected, &tiers[..]), "{codebook}");
        assert_eq!(exl3.package_name("qwen4moe"), name);
        let shape = catalog.routed_experts();
        assert_eq!((shape.layers, shape.first_layer, shape.experts, shape.topk, shape.hidden, shape.intermediate),
            (40, 0, 256, 8, 2048, 512));
        assert!(shape.geometry()?.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE));
        assert_eq!(shape.geometry()?.family(), Some("qwen4moe"));
    }
    Ok(())
}

#[test]
fn mc_plan_routes_experts_to_the_codebook_package_and_refuses_compact_views() -> anyhow::Result<()> {
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook);
        let report = PlanInput::open(dir.path())?.plan(&PlanOptions::default())?;
        assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
        let contract = report.experts.as_ref().expect("routed expert contract");
        assert_eq!(contract.package, package(codebook));
        // Spark EXL3 layouts are a follow-up: every routed layer stays on the RTX coordinators.
        assert!(contract.spark_worlds.is_empty() && contract.local.is_ok(), "{contract:?}");
        let routed = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
        assert_eq!(routed.rejected, 0, "{codebook}: {:?}", routed.rejections);
        // The native MTP layer's EXL3 experts are not run (optional; DFlash2 speculates).
        let mtp = report.components.iter().find(|c| c.component == Component::SpeculatorExpert).unwrap();
        assert!(mtp.rejections.iter().any(|r| r.reason.contains("DFlash2")), "{:?}", mtp.rejections);
        for compact in [CoreView::K8Compact, CoreView::K6Compact] {
            let view = CheckpointView::select(dir.path(), compact)?;
            let report = PlanInput::open_view(&view)?.plan(&PlanOptions::default())?;
            let refused = report.components.iter().flat_map(|c| c.rejections.iter())
                .find(|r| r.reason.contains("milestone 2"));
            assert!(refused.is_some_and(|r| r.reason.contains("CORE_VIEW=original")),
                "{codebook} {compact}: {:?}", report.components.iter().map(|c| &c.rejections).collect::<Vec<_>>());
        }
    }
    Ok(())
}

/// The offline `--layout` plan prices every routed layer as the shared EXL3 executor's owners
/// (one packed arena and the installed package's workspace per rank) on 1 RTX (whole) and
/// 2 RTX (TP2 halves), and fails closed without the codebook's package.
#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use crate::plan::{layout::LayoutOptions, MediaMode};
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
    for codebook in CODEBOOKS {
        let dir = snapshot(codebook);
        let input = PlanInput::open(dir.path())?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        // No installed package: the refusal names the codebook's export.
        let missing = input.plan(&options(1, &manifest, Default::default()))?;
        assert!(!missing.native_serving_admitted);
        let export = package(codebook).replace("qwen4moe:exl3-", "exl3-qwen4moe-");
        assert!(missing.hints.iter().any(|h| h.what.contains(&export) || h.how.contains(&export)),
            "{codebook}: {:?}", missing.hints.iter().map(|h| (&h.what, &h.how)).filter(|(w, _)| !w.contains("other than"))
                .collect::<Vec<_>>());
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook);
        let mut workspace = Vec::new();
        for policy in [crate::plan::fitq_prefill::Policy::Int8, crate::plan::fitq_prefill::Policy::Exact] {
            for rtx in [1usize, 2] {
                let report = input.plan(&options(rtx, &manifest, policy))?;
                assert!(report.fits && report.placement_supported && report.native_serving_admitted,
                    "{codebook} {rtx} RTX {policy}: {:?}", report.hints);
                assert_eq!(report.onboard_layers, Some(40));
                assert!(report.wip_launchable() && !report.executable());
                let layout = report.memory_layout.as_ref().unwrap();
                assert_eq!(layout.devices.len(), rtx);
                let workspace_bytes = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
                    .filter(|item| item.group == "EXL3 routed workspace").map(|item| item.bytes).sum::<u64>();
                for device in &layout.devices {
                    let arena = device.items.iter().any(|item| item.group == "weight arena"
                        && item.category == cuteafd_core::memory_layout::Category::Experts);
                    assert!(arena && workspace_bytes(device) > 0, "{codebook} {rtx} RTX: {:?}",
                        device.items.iter().map(|i| (&i.group, i.bytes)).collect::<Vec<_>>());
                }
                if rtx == 1 {
                    workspace.push(workspace_bytes(&layout.devices[0]));
                }
            }
        }
        // FITQ_PREFILL=int8 sizes FITQ's A8 prefill exports; other codebooks ignore it.
        assert_eq!(workspace[0] != workspace[1], codebook == "fitq", "{codebook}: {workspace:?}");
    }
    Ok(())
}
