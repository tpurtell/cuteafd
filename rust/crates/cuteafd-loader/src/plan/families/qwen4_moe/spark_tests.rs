//! Spark layouts of the Qwen4-35B-A3B MC quants (#614): the K4 routed experts past the
//! onboarded prefix run on GB10 Spark ranks at an even world (1, 2 or 4; no compact storage),
//! as the recipe and package say. The `QwenMoe` contract prices the RTX coordinators' owners
//! only, so these layouts are refused by name until the Spark side is priced (#691).
use crate::placement::OnboardSetting;
use crate::plan::checkpoint::{CheckpointView, CoreView};
use crate::plan::{testing, ExpertPlacement, PlanInput, PlanOptions};

const CODEBOOKS: [&str; 3] = ["mcg", "mul1", "fitq"];

/// The K4 quants' decoder tiers: FITQ t4/t6, MCG/MUL1 K4/K5.
fn k4_tiers(codebook: &str) -> [usize; 2] {
    if codebook == "fitq" { [4, 6] } else { [4, 5] }
}

fn options(rtx: usize, sparks: usize, onboard: Option<usize>, manifest: &std::path::Path) -> PlanOptions {
    use crate::plan::{layout::LayoutOptions, MediaMode};
    let mut layout = LayoutOptions::default();
    layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx];
    layout.head_split = rtx == 2;
    layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
    layout.native_mtp_layers = 0;
    layout.concurrency = 16;
    layout.decode_graphs = false;
    layout.spark_bytes = 128 << 30;
    layout.onboard = onboard.map(OnboardSetting::Layers);
    layout.workspace_manifest = Some(manifest.to_path_buf());
    PlanOptions { placement: ExpertPlacement::from_spark_ranks(sparks), vision: MediaMode::Off, audio: MediaMode::Off,
        draft_ownership: Some(crate::plan::spec::DraftOwnership::None), layout: Some(layout), ..Default::default() }
}

/// Min (1 RTX + 2 Sparks) and max (2 RTX + 4 Sparks), with every routed layer on the Sparks or
/// a partial onboarded prefix, and the K8/K6 compact views: the K4 Spark recipe resolves (the
/// expert contract still lists the package's even worlds), but the QwenMoe contract prices no
/// Spark-side EXL3 owner yet, so every such layout is refused by name rather than admitted with
/// the Spark ranks' routed arenas missing from their ledgers (#691, review #2396).
#[test]
fn mc_spark_layouts_are_refused_until_their_spark_owners_are_priced() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    let refused = |report: &crate::plan::PlanReport, label: &str| {
        let hints = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>();
        assert!(!report.native_serving_admitted
            && hints.iter().any(|h| h.contains("not priced yet") && h.contains("#691")), "{label}: {hints:?}");
    };
    for codebook in CODEBOOKS {
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, 4);
        let input = PlanInput::open(dir.path())?;
        let kit = tempfile::tempdir()?;
        // No SM121 FP8 role in the kit: MC Spark ranks run their own EXL3 package.
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
        for (rtx, sparks) in [(1usize, 2usize), (1, 1), (2, 4), (1, 4)] {
            for onboard in [0usize, 12] {
                let report = input.plan(&options(rtx, sparks, Some(onboard), &manifest))?;
                let label = format!("{codebook} {rtx} RTX + {sparks} Sparks, onboard {onboard}");
                refused(&report, &label);
                if let Some(contract) = report.experts.as_ref() {
                    assert_eq!(contract.spark_worlds, [1, 2, 4], "{label}");
                }
            }
        }
        // The same quant without Sparks still plans: the refusal is the Spark side only.
        let report = input.plan(&options(1, 0, None, &manifest))?;
        assert!(report.fits && report.native_serving_admitted, "{codebook} RTX-only: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
        for view in [CoreView::K8Compact, CoreView::K6Compact] {
            use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit_with, Model};
            let model = Model::open_view(dir.path(), view)?;
            let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
            let kit = tempfile::tempdir()?;
            let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
            let mut options = options(1, 2, Some(0), &manifest);
            options.layout.as_mut().unwrap().fitq_prefill = crate::plan::fitq_prefill::Policy::Exact;
            let report = PlanInput::open_view(&CheckpointView::select(dir.path(), view)?)?.plan(&options)?;
            refused(&report, &format!("{codebook} {view}"));
        }
    }
    Ok(())
}

/// Three Sparks split the four H128 blocks unevenly, which would need compact EXL3 storage;
/// no Qwen4 MoE codebook has it, so the plan refuses the world by name.
#[test]
fn mc_spark_layouts_refuse_uneven_worlds() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    for codebook in CODEBOOKS {
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, 4);
        let input = PlanInput::open(dir.path())?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
        let report = input.plan(&options(1, 3, Some(0), &manifest))?;
        assert!(!report.native_serving_admitted, "{codebook}");
        assert!(report.hints.iter().any(|h| h.what.contains("TP3") && h.what.contains("unevenly")),
            "{codebook}: {:?}", report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    }
    Ok(())
}

/// Review #2364: the Spark recipe is the exact package of the checkpoint (codebook and routed
/// width, and the FITQ trellis family), never the codebook's K4 package. Each quant resolves
/// its own package; the K4 packages resolve their Spark recipe (then stop at the unpriced
/// Spark owners, #691), while MCG-K2, MUL1-K2, FITQ-K2 and
/// FITQ-K3 are refused by name on the layout path too (#630), at every even world.
#[test]
fn mc_spark_layouts_use_each_quants_own_package() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    for (codebook, bits, tiers, package) in [("mcg", 4, [4, 5], "qwen4moe:exl3-k45"),
        ("mul1", 4, [4, 5], "qwen4moe:exl3-k45-mul1"), ("fitq", 4, [4, 6], "qwen4moe:exl3-k46-fitq"),
        ("mcg", 2, [2, 3], "qwen4moe:exl3-k23"), ("mul1", 2, [2, 3], "qwen4moe:exl3-k23-mul1"),
        ("fitq", 2, [2, 3], "qwen4moe:exl3-k23-fitq"), ("fitq", 3, [2, 3], "qwen4moe:exl3-k23-fitq")] {
        let label = format!("{codebook} K{bits}");
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, bits);
        let input = PlanInput::open(dir.path())?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, tiers);
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, Default::default(), false)?;
        assert_eq!((experts.package(), experts.tiers.as_slice()), (package.to_string(), &tiers[..]), "{label}");
        for sparks in [1usize, 2, 4] {
            let report = input.plan(&options(1, sparks, Some(0), &manifest))?;
            let refusal = report.hints.iter().find(|h| h.what.contains("no Spark layouts yet"));
            if bits == 4 {
                // The K4 recipe resolves; the layout is then refused as unpriced (#691).
                assert!(!report.native_serving_admitted && refusal.is_none()
                    && report.hints.iter().any(|h| h.what.contains(package) && h.what.contains("#691")),
                    "{label} {sparks} Sparks: {:?}", report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
            } else {
                assert!(!report.native_serving_admitted && refusal.is_some_and(|h| h.what.contains(package)
                    && h.what.contains("#630")), "{label} {sparks} Sparks: {:?}",
                    report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
            }
        }
    }
    Ok(())
}
