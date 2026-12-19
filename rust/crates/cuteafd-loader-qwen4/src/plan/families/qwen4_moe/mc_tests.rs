//! MC EXL3 quants of Qwen4-35B-A3B over a synthetic checkpoint in the #607 contract: MCG,
//! MUL1 and FITQ K4 experts (#610), MCG and MUL1 K2 and FITQ SyAv K2/K3 (#619)
//! and K2.5 (t2p5, width key 25, #631), each with the MTP module's routed experts in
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

pub(super) const QUANTS: [Quant; 14] = [
    Quant { codebook: "mcg", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45-mul1" },
    Quant { codebook: "fitq", bits: 4, tiers: [4, 6], package: "qwen4moe:exl3-k46-fitq" },
    Quant { codebook: "mcg", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23" },
    Quant { codebook: "mul1", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    // Uniform MCG/MUL1 K3 on the K2/K3 package's K3 tier (#796 C4), and uniform K5 on the K4/K5
    // package's K5 tier: the preferred pair follows the stored bits (review #2870).
    Quant { codebook: "mcg", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23" },
    Quant { codebook: "mul1", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    Quant { codebook: "mcg", bits: 5, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 5, tiers: [4, 5], package: "qwen4moe:exl3-k45-mul1" },
    Quant { codebook: "fitq", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-fitq" },
    Quant { codebook: "fitq", bits: 3, tiers: [2, 3], package: "qwen4moe:exl3-k23-fitq" },
    Quant { codebook: "fitq", bits: FITQ_T2P5, tiers: [FITQ_T2P5, 3], package: "qwen4moe:exl3-k2p53-fitq" },
    // FITQp (#796/#797): the Q3 codes at K2 / K3, named by their storage codes.
    Quant { codebook: "fitq", bits: FITQ_Q3K2, tiers: FITQ_Q3_TIERS, package: "qwen4moe:exl3-k23q3-fitq" },
    Quant { codebook: "fitq", bits: FITQ_Q3K3, tiers: FITQ_Q3_TIERS, package: "qwen4moe:exl3-k23q3-fitq" },
];

/// Representative distinct code paths for the standard merge tier: covers all three codebooks
/// (MCG, MUL1, FITQ), both K4/K5 and K2/K3 tier families, Spark-admitted vs `#630`-refused
/// packages, FITQ A8-capable vs cooperative-A16-only (`t2p5`), and FITQ Q (`codes.json`) storage.
/// Exhaustive all-14-quant Cartesian sweeps live in `mc_dev_tests.rs` (`--dev`).
const STANDARD_QUANTS: [Quant; 5] = [
    Quant { codebook: "mcg", bits: 4, tiers: [4, 5], package: "qwen4moe:exl3-k45" },
    Quant { codebook: "mul1", bits: 2, tiers: [2, 3], package: "qwen4moe:exl3-k23-mul1" },
    Quant { codebook: "fitq", bits: 4, tiers: [4, 6], package: "qwen4moe:exl3-k46-fitq" },
    Quant { codebook: "fitq", bits: FITQ_T2P5, tiers: [FITQ_T2P5, 3], package: "qwen4moe:exl3-k2p53-fitq" },
    Quant { codebook: "fitq", bits: FITQ_Q3K2, tiers: FITQ_Q3_TIERS, package: "qwen4moe:exl3-k23q3-fitq" },
];

use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q3K2, FITQ_Q3K3, FITQ_Q3_TIERS, FITQ_T2P5};

/// The packages with Spark layouts: k45 (MCG/MUL1 K4 or K5) and every FITQ one but t2p5.
pub(super) fn spark_layouts(quant: &Quant) -> bool {
    matches!(quant.bits, 4 | 5) || (quant.codebook == "fitq" && quant.tiers[0] != FITQ_T2P5)
}

/// Whether a quant's RTX package is FITQ t2p5/t3 (#631) or a FITQ Q pair (#796): cooperative A16,
/// no A8 prefill.
pub(super) fn t2p5(quant: &Quant) -> bool { quant.tiers[0] == FITQ_T2P5 || cuteafd_loader_io::formats::exl3_storage::fitq_q(quant.tiers[0]) }

pub(super) fn snapshot(codebook: &'static str, bits: usize) -> tempfile::TempDir {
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
            for (stem, projection) in &mc.core {
                assert_eq!((projection.bits, projection.codebook), (bits, declared), "{stem}");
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
            other.encoding = cuteafd_loader_placement::plan::format::Encoding::Exl3 { bits: 14 - bits };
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
        // FITQ projections are the width's code (t2/t2p5/t3/t4, or the Q code the storage map names).
        if codebook == "fitq" {
            let code = cuteafd_loader_io::Exl3Codebook::Fitq.native_name(bits);
            assert!(exl3.projections.values().filter(|p| p.name.starts_with("model.")).all(|p|
                p.codebook.native_name(p.bits) == code));
        }
    }
    Ok(())
}

/// The routed packages the plan names, per stored expert width and codebook.
/// #802: a Q package's units are data of the package. Each Q tier's row-scale tables open with a
/// 16-byte header whose last word is `fp32(unit) / 2` from its `codes.json`, the rows follow it, and
/// the empty tier of a uniform package keeps its header too. No file, no entry for a tier, or a bad
/// entry refuses the checkpoint: there is no built-in unit.
#[test]
fn mc_fitq_q_units_come_from_the_packages_codes_json() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::FITQ_CODES_JSON;
    let dir = snapshot("fitq", FITQ_Q3K2);
    let read = || cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
        &CheckpointView::select(dir.path(), CoreView::Original)?,
        crate::FAMILIES,
    );
    let fingerprint = || CheckpointView::select(dir.path(), CoreView::Original).unwrap().fingerprint().to_owned();
    let mut seen = std::collections::BTreeSet::new();
    for (k2, k3) in [(0.1328258514404297, 0.11967027932405472), (0.1265008151531219, 0.11967027932405472), (0.3, 7.0)] {
        testing::write_fitq_codes(dir.path(), &[(FITQ_Q3K2, k2), (FITQ_Q3K3, k3)]);
        assert!(seen.insert(fingerprint()), "codes.json is part of the view's identity");
        let catalog = read()?;
        let exl3 = catalog.exl3().expect("EXL3 routed catalog");
        let plan = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 1, 0)?;
        assert_eq!(plan.tiers, FITQ_Q3_TIERS);
        assert_eq!(plan.projection_counts, [[256; 3], [0; 3]]);
        for (tier, unit) in [(0, k2), (1, k3)] {
            for (plane, rows) in [("w13", 512 * 512 * 2), ("w2", 256 * 2048 * 2)] {
                let name = format!("tier{tier}_{plane}_srow");
                let index = plan.buffers.iter().position(|b| b.name == name).unwrap();
                let buffer = &plan.buffers[index];
                assert_eq!(buffer.initial_words, [0, 0, 0, (unit as f32 * 0.5).to_bits() as i32], "{name}");
                assert_eq!(buffer.bytes, 16 + if tier == 0 { rows } else { 16 }, "{name}");
                // The rows tile the buffer after the header.
                let mut spans = plan.loads.iter().flat_map(|load| load.destinations.iter()
                    .filter(|d| d.0 == index).map(|d| (d.1, d.1 + load.bytes))).collect::<Vec<_>>();
                spans.sort_unstable();
                let end = spans.iter().fold(16, |cursor, &(start, end)| { assert_eq!(start, cursor, "{name}"); end });
                assert_eq!(end, if tier == 0 { buffer.bytes } else { 16 }, "{name}");
            }
        }
        assert_eq!(exl3.resident_arena_bytes(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 1, 0, false)?, plan.device_arena_layout()?.1 as u64);
    }
    let refused = || format!("{:#}", read().err().expect("a Q package without its units must be refused"));
    testing::write_fitq_codes(dir.path(), &[(FITQ_Q3K2, 0.25)]);
    assert!(refused().contains("has no unit for fitq_q3k3"), "{}", refused());
    testing::write_fitq_codes(dir.path(), &[(1022, 0.25), (1023, 0.25)]);
    assert!(refused().contains("has no unit for fitq_q3k2"), "{}", refused());
    testing::write_fitq_codes(dir.path(), &[(FITQ_Q3K2, 0.0), (FITQ_Q3K3, 0.25)]);
    assert!(refused().contains("no positive finite FP32 factor"), "{}", refused());
    std::fs::remove_file(dir.path().join(FITQ_CODES_JSON))?;
    assert!(refused().contains("units are data of the package") && refused().contains(FITQ_CODES_JSON), "{}", refused());
    // SyAv packages need none, and their tables carry no header.
    let syav = snapshot("fitq", 2);
    assert!(!syav.path().join(FITQ_CODES_JSON).exists());
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
        &CheckpointView::select(syav.path(), CoreView::Original)?,
        crate::FAMILIES,
    )?;
    let plan = catalog.exl3().unwrap().residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 1, 0)?;
    assert!(plan.buffers.iter().filter(|b| b.name.ends_with("_srow")).all(|b| b.initial_words.is_empty()));
    // A stray codes.json there is not read and does not change the view's identity.
    let identity = || CheckpointView::select(syav.path(), CoreView::Original).map(|view| (view.fingerprint().to_owned(), view.fitq_codes().is_some()));
    let plain = identity()?;
    std::fs::write(syav.path().join(FITQ_CODES_JSON), b"not json")?;
    assert_eq!((identity()?, plain.1), (plain.clone(), false));
    Ok(())
}

#[test]
fn mc_package_follows_the_routed_width_family() {
    use cuteafd_loader_io::{Exl3Codebook::Fitq, Exl3Codebook::Mcg, Exl3Codebook::Mul1};
    for (bits, codebook, package) in [(4, Mcg, Some("qwen4moe:exl3-k45")), (5, Mul1, Some("qwen4moe:exl3-k45-mul1")),
        (2, Mcg, Some("qwen4moe:exl3-k23")), (2, Mul1, Some("qwen4moe:exl3-k23-mul1")),
        // Uniform MCG/MUL1 K3 runs on the K2/K3 package's K3 tier (#796 C4).
        (3, Mcg, Some("qwen4moe:exl3-k23")), (3, Mul1, Some("qwen4moe:exl3-k23-mul1")),
        (4, Fitq, Some("qwen4moe:exl3-k46-fitq")), (6, Fitq, Some("qwen4moe:exl3-k46-fitq")),
        (2, Fitq, Some("qwen4moe:exl3-k23-fitq")), (3, Fitq, Some("qwen4moe:exl3-k23-fitq")),
        (FITQ_T2P5, Fitq, None),
        // No shipped package: FITQ K5/plain8 has no routed tier, and 2.5 is FITQ's alone.
        (6, Mcg, None), (5, Fitq, None), (8, Fitq, None),
        (FITQ_T2P5, Mcg, None), (FITQ_T2P5, Mul1, None)] {
        assert_eq!(mc_package(bits, codebook, false, None).as_deref(), package, "K{bits} {codebook:?}");
    }
    // Beside t2p5 routed experts, t3 projections decode in the t2p5/t3 package (#631); the
    // split and MCG/MUL1 packages do not move.
    for (bits, codebook, package) in [(3, Fitq, Some("qwen4moe:exl3-k2p53-fitq")),
        (FITQ_T2P5, Fitq, Some("qwen4moe:exl3-k2p53-fitq")), (4, Fitq, Some("qwen4moe:exl3-k46-fitq")),
        (2, Mcg, Some("qwen4moe:exl3-k23"))] {
        assert_eq!(mc_package(bits, codebook, true, None).as_deref(), package, "K{bits} {codebook:?} beside t2p5");
    }
    // FITQ Q storage codes (#796) move K2/K3 FITQ projections onto their Q pair; t4/t6 and the
    // MCG/MUL1 packages do not move, and t2p5 has no Q package.
    for (q, tag) in [(3, "k23q3"), (2, "k23q2")] {
        for (bits, codebook, package) in [(2, Fitq, Some(format!("qwen4moe:exl3-{tag}-fitq"))),
            (3, Fitq, Some(format!("qwen4moe:exl3-{tag}-fitq"))), (4, Fitq, Some("qwen4moe:exl3-k46-fitq".into())),
            (3, Mul1, Some("qwen4moe:exl3-k23-mul1".into())), (FITQ_T2P5, Fitq, None)] {
            assert_eq!(mc_package(bits, codebook, false, Some(q)), package, "K{bits} {codebook:?} Q{q}");
        }
    }
}

pub(super) fn check_mc_plan_routes_experts(quant: &Quant) -> anyhow::Result<()> {
    let (codebook, bits) = (quant.codebook, quant.bits);
    let dir = snapshot(codebook, bits);
    let report = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?.plan(&PlanOptions::default())?;
    assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
    let contract = report.experts.as_ref().expect("routed expert contract");
    assert_eq!(contract.package, quant.package, "{codebook} K{bits}");
    // Spark ranks take the K4/K5 (k45, k46) and FITQ K2/K3 (SyAv or Q) packages' even worlds only
    // (no compact storage); MCG/MUL1 K2/K3 and FITQ t2p5 have no Spark layouts yet (#630, #631).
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
    let a8 = codebook == "fitq" && !t2p5(quant);
    assert_eq!(asked.native_serving_admitted, a8, "{codebook} K{bits}: {:?}", asked.hints);
    assert!(a8 || asked.hints.iter().any(|h| h.what.contains(": EXL3_PREFILL=int8 needs int8 prefill programs")),
        "{codebook} K{bits}: {:?}", asked.hints);
    // A kit without the compact-core stage programs refuses the compact views by name.
    let compact = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::K8Compact)?, crate::FAMILIES)?
        .plan(&options(1, &manifest, Default::default()))?;
    assert!(!compact.native_serving_admitted && compact.hints.iter().any(|h| h.what.contains("compact-core stage")),
        "{codebook} K{bits}: {:?}", compact.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    // EXL3_PREFILL=auto sizes the FITQ A8 prefill exports; other codebooks, and the
    // cooperative-only FITQ t2p5/t3 package (#631), stay exact.
    if workspace.len() == 2 {
        assert_eq!(workspace[0] != workspace[1], codebook == "fitq" && !t2p5(quant),
            "{codebook} K{bits}: {workspace:?}");
    }
    Ok(())
}

/// The offline `--layout` plan prices every routed layer as the shared EXL3 executor's owners
/// (one packed arena and the installed package's workspace per rank) on 1 RTX (whole) and
/// 2 RTX (TP2 halves), and fails closed without the quant's package. `EXL3_PREFILL=int8`
/// sizes the FITQ A8 prefill exports (t4/t6, and SyAv t2/t3 since #629); MCG and MUL1 price
/// the A16 workspace whatever it says.
#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx() -> anyhow::Result<()> {
    for quant in &STANDARD_QUANTS[..2] {
        check_mc_layout_admits_exl3_owners(quant)?;
    }
    Ok(())
}

#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx_fitq_syav() -> anyhow::Result<()> {
    check_mc_layout_admits_exl3_owners(&STANDARD_QUANTS[2])
}

#[test]
fn mc_layout_admits_exl3_owners_on_one_and_two_rtx_fitq_t2p5_and_q() -> anyhow::Result<()> {
    for quant in &STANDARD_QUANTS[3..] {
        check_mc_layout_admits_exl3_owners(quant)?;
    }
    Ok(())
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
                    None, cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact, &manifest)?;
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

/// The K6 view's core in the second 6-bit FITQ code: only its storage map names it. The experts' Q
/// codes, the K8 core and the t6 core's bytes do not move; the core binds that code's programs
/// alone, and a map that names it for part of the core is refused.
#[test]
fn mc_k6_core_runs_the_code_its_storage_map_names() -> anyhow::Result<()> {
    use crate::families::qwen4::core_admission::{CoreCharges, SplitCore};
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
    use cuteafd_loader_placement::plan::{checkpoint::mc::MC_MANIFEST, fitq_prefill::Policy};
    use sha2::{Digest, Sha256};
    let dir = snapshot("fitq", FITQ_Q3K2);
    let (path, manifest) = (dir.path().join("quantize_config.k6.json"), dir.path().join(MC_MANIFEST));
    let t6_map = std::fs::read_to_string(&path)?;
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
    let t6 = open(CoreView::K6Compact)?;
    assert!(t6.core.values().all(|p| p.codebook.native_name(p.bits) == "fitq_t6"));
    store(&t6_map.replace("\"fitq_t6\"", "\"fitq_q4k6\""))?;
    let mc = open(CoreView::K6Compact)?;
    assert_eq!(mc.core.len(), 261);
    for (stem, projection) in &mc.core {
        assert_eq!((projection.bits, projection.width()), (FITQ_Q4K6, 6), "{stem}");
        assert_eq!(projection.resident_bytes(1)?, t6.core[stem].resident_bytes(1)?, "{stem}");
        assert_eq!(projection.residency(), t6.core[stem].residency(), "{stem}");
    }
    assert!(open(CoreView::K8Compact)?.core.values().all(|p| p.codebook.native_name(p.bits) == "fitq_plain8"));
    let report = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::K6Compact)?, crate::FAMILIES)?
        .plan(&PlanOptions::default())?;
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    let charge = |core, manifest: &serde_json::Value| CoreCharges::from_package(&mc.geometry, SplitCore::Trellis(core),
        &vec![0; 40], 1, 64, 2048, None, Policy::Exact, manifest);
    let (own, other) = (testing::qwen4_moe_compact_programs(&mc.core), testing::qwen4_moe_compact_programs(&t6.core));
    let (charges, t6_charges) = (charge(&mc.core, &own)?, charge(&t6.core, &other)?);
    assert!(!charges.programs.is_empty() && charges.programs.iter().all(|name| name.contains("_fitq_q4k6_b6_")), "{:?}", charges.programs);
    assert_eq!((&charges.ranks[0].projections, &charges.ranks[0].target_head),
        (&t6_charges.ranks[0].projections, &t6_charges.ranks[0].target_head));
    assert!(format!("{:#}", charge(&mc.core, &other).unwrap_err()).contains("no installed dense trellis program (fitq_q4k6"));
    // One module left at t6.
    let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    document["tensor_storage"]["lm_head"]["codebook"] = "fitq_t6".into();
    store(&serde_json::to_string(&document)?)?;
    let error = format!("{:#}", open(CoreView::K6Compact).unwrap_err());
    assert!(error.contains("the K6 core mixes trellis codes"), "{error}");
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

/// Spark placement by format: the K4 packages (#614), FITQ SyAv K2/K3 (#726) and the FITQ Q
/// pairs (#830) take Spark ranks at 1, 2 or 4, while MCG/MUL1 K2 and FITQ t2p5 remain refused by name until their Spark
/// layouts exist (#630, #631).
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
    // The t2p5/t3 package (#631) is cooperative A16 only: installed without A8 siblings.
    let a8 = codebook == "fitq" && !t2p5(quant);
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
/// (#680): every FITQ package that ships `m<capacity>-a8` siblings (t4/t6 and SyAv t2/t3)
/// binds them, the same package without them (cooperative A16 only, as t2p5 ships, #631)
/// resolves exact and prices the A16 owners, and MCG/MUL1 resolve exact whatever is installed.
#[test]
fn mc_routed_int8_prefill_follows_the_package_a8_programs() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8;
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    // The fixture ships A8 siblings only for the FITQ tier sets the packager builds them for
    // (t4/t6, t2/t3): any other FITQ tier set installs A16 programs only (review #2396).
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
        let compact = CompactCore::read(&model, &kit_handle.manifest()?, cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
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
            None, cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact, &installed)?;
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
        SplitCore::Fp8(fp8), &vec![0; 40], 1, decode, 2048, Some(128), cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact,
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

/// Only target routed FITQ experts select the t2p5/t3 package (review #2590): a 40-int16 tile in
/// the native MTP layer's experts (a draft stage the expert catalog leaves out of the decoder
/// tiers) or on a non-FITQ (`.mul1`) module must never select the FITQ t2p5 package.
#[test]
fn mtp_experts_never_select_the_fitq_t2p5_package() {
    use cuteafd_loader_io::formats::exl3_storage::trellis_width;
    let header = |name: &str, dtype: &str, shape: Vec<usize>| cuteafd_loader_placement::plan::checkpoint::CheckpointTensor {
        shard: "model.safetensors".into(),
        meta: cuteafd_loader_io::catalog::SafetensorsTensorMetadata { name: name.into(),
            dtype: cuteafd_core::DType::from_safetensors(dtype), shape,
            byte_offset: 0, byte_length: 0 },
    };
    let checkpoint = |target: usize, mtp: usize, marker: &str| {
        let mut tensors = vec![
            header("model.language_model.layers.0.mlp.experts.0.down_proj.trellis", "I16", vec![128, 32, trellis_width(target)]),
            header(&format!("model.language_model.layers.0.mlp.experts.0.down_proj.{marker}"), "I32", vec![]),
            header("mtp.layers.0.mlp.experts.0.down_proj.trellis", "I16", vec![128, 32, trellis_width(mtp)]),
            header(&format!("mtp.layers.0.mlp.experts.0.down_proj.{marker}"), "I32", vec![]),
        ];
        tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        Checkpoint { view: None, snapshot: "/model".into(),
            config: serde_json::Value::Null, quantize_config: None, weight_map: Default::default(),
            tensors, missing_shards: Vec::new(), shard_bytes: 0 }
    };
    let mut draft = checkpoint(3, FITQ_T2P5, "fitq");
    let mut target = checkpoint(FITQ_T2P5, 4, "fitq");
    assert!(routed_fitq_t2p5(&target).is_err());
    for code in ["fitq_t2p5", "fitq_q3k2p5"] {
        let config = serde_json::json!({"tensor_storage": {
            "model.language_model.layers.0.mlp.experts.0.down_proj": {"codebook": code},
            "mtp.layers.0.mlp.experts.0.down_proj": {"codebook": code},
        }});
        draft.quantize_config = Some(config.clone());
        target.quantize_config = Some(config);
        if code == "fitq_t2p5" {
            assert!(!routed_fitq_t2p5(&draft).unwrap());
            assert!(routed_fitq_t2p5(&target).unwrap());
        } else {
            assert!(routed_fitq_t2p5(&draft).is_err());
            assert!(routed_fitq_t2p5(&target).is_err());
        }
    }
    assert!(!routed_fitq_t2p5(&checkpoint(3, 4, "fitq")).unwrap());
    assert!(!routed_fitq_t2p5(&checkpoint(FITQ_T2P5, 4, "mul1")).unwrap());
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
fn mc_native_mtp_compact_fitq_syav_and_t2p5() -> anyhow::Result<()> {
    check_mc_native_mtp_compact(&STANDARD_QUANTS[2], &[CoreView::K8Compact])?;
    check_mc_native_mtp_compact(&STANDARD_QUANTS[3], &[CoreView::K6Compact])?;
    Ok(())
}

#[test]
fn mc_native_mtp_compact_fitq_q3() -> anyhow::Result<()> {
    check_mc_native_mtp_compact(&STANDARD_QUANTS[4], &[CoreView::K8Compact])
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

pub(super) fn check_mc_fitq_wide_inputs(bits: usize, tiers: [usize; 2], views: &[CoreView]) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::{build_union_program_kit_with, build_union_program_kit_without};
    use cuteafd_loader_placement::{V41Exl3Layer, INPUT_MIX_SIGNS};
    let (wide, flat) = (snapshot("fitq-wide", bits), snapshot("fitq", bits));
    for &view in views {
        let flat_input = PlanInput::open_view_with_families(&CheckpointView::select(flat.path(), view)?, crate::FAMILIES)?;
        let wide_input = PlanInput::open_view_with_families(&CheckpointView::select(wide.path(), view)?, crate::FAMILIES)?;
        let mut programs = Vec::new();
        for (input, rotation) in [(&flat_input, 128), (&wide_input, 2048)] {
            let mc = Qwen4MoeMc::from_checkpoint(input.checkpoint())?;
            let core = &mc.core;
            assert!(!core.is_empty());
            assert!(core.values().all(|p| p.rotation == if p.shape[1] == 2048 { rotation } else { 128 }));
            assert_eq!(core.values().filter(|p| p.rotation == 2048).count(), if rotation == 128 { 0 } else { 261 - 80 });
            programs.push(testing::qwen4_moe_compact_programs(core));
            let catalog = input.expert_catalog()?;
            let exl3 = catalog.exl3().unwrap();
            let layer = exl3.residency(V41Exl3Layer::Backbone(3), 1, 0)?;
            let mix = layer.buffers.iter().position(|buffer| buffer.name == INPUT_MIX_SIGNS);
            assert_eq!((layer.input_rotation, mix.is_some()), (rotation, rotation != 128));
            if let Some(mix) = mix {
                assert_eq!(layer.buffers[mix].bytes, 2048 * 2);
                let sources = layer.loads.iter().filter(|load| load.destinations.iter().any(|&(buffer, _)| buffer == mix))
                    .map(|load| load.tensor.as_str()).collect::<Vec<_>>();
                assert_eq!(sources, ["model.language_model.layers.3.mlp.experts.0.gate_proj.suh"]);
            }
            // Every rank of two RTX and of 1, 2 or 4 Sparks holds the same signs: each mixes the whole rows.
            for (world, rank) in [(1, 0), (2, 0), (2, 1), (4, 0), (4, 3)] {
                for (index, width) in [(3, rotation), (testing::FITQ_WIDE_NARROW_LAYER, 128)] {
                    let layer = V41Exl3Layer::Backbone(index);
                    for part in [exl3.residency(layer, world, rank)?, exl3.balanced_residency(layer, world, rank)?] {
                        let signs = part.buffers.iter().filter(|buffer| buffer.name == INPUT_MIX_SIGNS)
                            .map(|buffer| buffer.bytes).collect::<Vec<_>>();
                        assert_eq!((part.input_rotation, signs), (width, vec![2048 * 2; usize::from(width != 128)]),
                            "layer {index} TP{world} rank {rank}");
                    }
                }
            }
        }
        for (input, kit_programs, fits) in [(&flat_input, &programs[0], true), (&wide_input, &programs[1], true), (&wide_input, &programs[0], false)] {
            let kit = tempfile::tempdir()?;
            let (manifest, _) = build_union_program_kit_with(kit.path(), false, Some(kit_programs))?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", tiers);
            for rtx in [1, 2] {
                let plan = input.plan(&mtp_layout_options(rtx, &manifest, false));
                let served = plan.as_ref().is_ok_and(|plan| plan.fits && plan.placement_supported && plan.native_serving_admitted);
                assert_eq!(served, fits, "K{bits} {view} {rtx} RTX: {:?}", plan.map(|plan| plan.hints));
            }
        }
        // A kit with the wide core but without the routed input mix is refused when planning, by the
        // program's name; format 1.0 does not ask for it.
        let name = cuteafd_loader_placement::input_mix_program(2048, 2048);
        for (input, kit_programs, wide) in [(&flat_input, &programs[0], false), (&wide_input, &programs[1], true)] {
            let kit = tempfile::tempdir()?;
            let (manifest, _) = build_union_program_kit_without(kit.path(), false, Some(kit_programs), Some(&name))?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", tiers);
            let catalog = input.expert_catalog()?;
            for tp in [1, 2] {
                let found = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(&catalog, Some(&manifest), tp);
                assert_eq!(found.as_ref().err().map(|error| error.to_string().contains(&name)), wide.then_some(true), "{found:?}");
            }
            for rtx in [1, 2] {
                let reason = match input.plan(&mtp_layout_options(rtx, &manifest, false)) {
                    Ok(plan) => { assert!(!wide || !plan.native_serving_admitted); format!("{:?}", plan.hints) }
                    Err(error) => format!("{error:#}"),
                };
                assert_eq!(reason.contains(&name), wide, "K{bits} {view} {rtx} RTX: {reason}");
            }
        }
    }
    Ok(())
}

/// FITQ format 2 (#843): the core's 2048-wide inputs and the routed gate / up inputs rotate in one block.
/// The core plan takes each matrix's width from the package and asks for that width's programs; a whole
/// routed layer carries its mix signs on every rank of every layout, and a 128-wide layer beside it none; a
/// kit without the wide programs is refused; and the same package in format 1.0 plans as before.
#[test]
fn mc_fitq_wide_inputs_plan_on_one_and_two_rtx_with_their_own_programs() -> anyhow::Result<()> {
    check_mc_fitq_wide_inputs(4, [4, 6], &[CoreView::K8Compact])
}

#[test]
fn mc_fitq_wide_inputs_plan_q3_on_k6_compact() -> anyhow::Result<()> {
    check_mc_fitq_wide_inputs(FITQ_Q3K2, FITQ_Q3_TIERS, &[CoreView::K6Compact])
}

/// Without an explicit manifest the packages come from the installed image, and so does the kit whose programs are
/// checked: a wide package is refused there too, for RTX and Spark layouts. Only the installed manifest may be
/// missing; one that was named must be readable.
#[test]
fn mc_fitq_wide_inputs_check_the_installed_kit_without_an_explicit_manifest() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit_without;
    use cuteafd_loader_placement::placement::rtx_onboard::exl3_layout_package_in;
    let name = cuteafd_loader_placement::input_mix_program(2048, 2048);
    for (codebook, wide) in [("fitq", false), ("fitq-wide", true)] {
        let dir = snapshot(codebook, 4);
        let input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let catalog = input.expert_catalog()?;
        for omitted in [None, Some(name.as_str())] {
            let kit = tempfile::tempdir()?;
            let (installed, _) = build_union_program_kit_without(kit.path(), false, None, omitted)?;
            testing::install_qwen4_moe_exl3_rtx_package(&installed, "fitq", [4, 6]);
            let asked = cuteafd_loader_placement::placement::rtx_onboard::require_input_mixes(&catalog, Some(&installed));
            assert_eq!(asked.is_err(), wide && omitted.is_some(), "{codebook}: {asked:?}");
            // Only the RTX package is installed: the Spark layout is absent, never found.
            for (layout, present) in [("rtx-tp1", true), ("rtx-tp2", true), ("tp2-rank0", false)] {
                let found = exl3_layout_package_in(&catalog, None, &installed, layout);
                if wide && omitted.is_some() {
                    assert!(found.unwrap_err().to_string().contains(&name), "{layout}");
                } else {
                    assert_eq!(found?.is_some(), present, "{codebook} {layout}");
                }
            }
            std::fs::remove_file(&installed)?;
            assert!(exl3_layout_package_in(&catalog, None, &installed, "rtx-tp1")?.is_some());
            let named = exl3_layout_package_in(&catalog, Some(&installed), &installed, "rtx-tp1");
            assert_eq!(named.as_ref().err().map(|error| error.to_string().contains(&format!("read {}", installed.display()))),
                wide.then_some(true), "{codebook}: {named:?}");
            assert_eq!(cuteafd_loader_placement::placement::rtx_onboard::require_input_mixes(&catalog, Some(&installed)).is_err(), wide);
        }
    }
    Ok(())
}

/// Installed FITQ packages in both formats: `CUTEAFD_TEST_FITQ_SNAPSHOTS` lists `<input rotation>=<snapshot>`,
/// 128 for a 1.0 package. Every stored core matrix and every routed layer states that width.
#[test]
#[ignore = "reads installed packages named by CUTEAFD_TEST_FITQ_SNAPSHOTS"]
fn installed_fitq_packages_state_their_input_rotation() -> anyhow::Result<()> {
    use cuteafd_loader_placement::V41Exl3Layer;
    for item in std::env::var("CUTEAFD_TEST_FITQ_SNAPSHOTS")?.split(',') {
        let (rotation, path) = item.split_once('=').unwrap();
        let (rotation, path) = (rotation.parse::<usize>()?, std::path::Path::new(path));
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let selected = CheckpointView::select(path, view)?;
            let mc = Qwen4MoeMc::from_checkpoint(&Checkpoint::open_view(&selected)?)?;
            assert!(mc.core.values().all(|p| p.rotation == if p.shape[1] == 2048 { rotation } else { 128 }));
            let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
            let catalog = input.expert_catalog()?;
            let exl3 = catalog.exl3().unwrap();
            let widths = (0..40).map(|layer| Ok(exl3.residency(V41Exl3Layer::Backbone(layer), 1, 0)?.input_rotation))
                .collect::<anyhow::Result<std::collections::BTreeSet<_>>>()?;
            assert_eq!(widths, [rotation].into(), "{}", path.display());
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
