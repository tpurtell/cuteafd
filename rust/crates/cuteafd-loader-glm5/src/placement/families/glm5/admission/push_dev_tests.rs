//! Pinned hardware receipts from the v9-rc1 cards (3e7e1b9e), before offers.
//! Compare dense_bytes only. The registered rings and local experts are separate.
use super::*;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_plan::draft_physical::GlmDflashConfig;
use cuteafd_loader_plan::draft_representation::{GlmDraftCapacity, GlmDraftRepresentation};

#[test]
#[ignore = "dev-tier: requires installed GLM-5.3 K6 and DFlash2 snapshots"]
fn installed_dense_push_matches_group_receipts() -> anyhow::Result<()> {
    let home = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")).join("hub");
    let dflash = home.join("models--incoai--GLM-5.3-DFlash2/snapshots/425aa615ce320caac34400208b30808c8f14f76c");
    let draft = GlmDflashConfig::read(&dflash)?;
    let capacity = GlmDraftCapacity::new(20, 16, draft.block)?;
    // ML4 K4 was retired (#1370). Its GLM dense operands are the unchanged
    // original tower, target and bundled dSpark headers from the repo generator.
    let ml4_dir = tempfile::tempdir()?;
    crate::plan::testing::write_mistral_large4_snapshot(ml4_dir.path(), Some(&[]), false);
    for (root, mode, whole, split) in [
        (home.join("models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-MC/snapshots/2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e"),
            CoreView::K6Compact, 11_049_655_296u64, [9_904_610_304u64, 9_902_751_744]),
        (ml4_dir.path().to_owned(),
            CoreView::Original, 1_019_215_872, [509_607_936, 509_607_936]),
    ] {
        let view = CheckpointView::select(&root, mode)?;
        let ml4 = mode == CoreView::Original;
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(
            crate::FAMILIES, &view, false, ml4)?;
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config)?;
        for ranks in [1, 2] {
            let target = TargetFacts::checkpoint(&checkpoint, cfg.layers, ranks, None, true,
                &[EmbeddingHome::Device(0)], None, LocalStorage::Push)?;
            let draft = match (ml4, ranks) {
                (false, 1) => DraftFacts::gqa(&dflash, GlmDraftRepresentation::Fp8Only, capacity,
                    188, 0, cuteafd_core::GqaPlaneKvLayout::Fp8, LocalStorage::Push)?,
                (false, _) => DraftFacts::gqa_tp2(&dflash, GlmDraftRepresentation::Fp8Only, capacity,
                    188, 0, cuteafd_core::GqaPlaneKvLayout::Fp8, LocalStorage::Push)?,
                (true, 1) => DraftFacts::ml4(&super::super::ml4_draft_layout(
                    &checkpoint.snapshot, 20, 16, 1 << 20, 188, cuteafd_core::MlaKvLayout::Fp8)?, Some(&checkpoint))?,
                (true, _) => DraftFacts::ml4_tp2(&super::super::ml4_tp2_draft_layouts(
                    &checkpoint.snapshot, 20, 16, 1 << 20, 188, cuteafd_core::MlaKvLayout::Fp8)?, Some(&checkpoint))?,
            };
            let predicted = push::limits(&target.push[..ranks], &draft, (ranks == 1).then_some(0))?;
            let recorded = if ranks == 1 { vec![whole] } else { split.to_vec() };
            eprintln!("{mode:?} TP{ranks} predicted {predicted:?}, recorded {recorded:?}");
            assert_eq!(predicted, recorded);
        }
    }
    Ok(())
}
