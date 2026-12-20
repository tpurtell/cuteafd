//! TP1 and TP2 target prefill for qualification. The serving policy still uses the
//! legacy chain until per-family fidelity and device measurements are in.
use super::HEAD_STEM;
use anyhow::{ensure, Result};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::formats::{
    mul1_prefill::{self, Dense, Output, OwnerLayout, Precision},
    trellis_core::CoreWeightLayout,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct TargetPrefill(OwnerLayout);

fn matrices(core: &BTreeMap<String, CoreWeightLayout>) -> Result<Vec<Dense>> {
    let mut body = Vec::new();
    for (stem, w) in core {
        if stem == HEAD_STEM {
            continue;
        }
        ensure!(
            w.codebook == Exl3Codebook::Mul1
                && matches!(w.ranks, 1 | 2)
                && (w.side == TrellisSide::Output || w.ranks == 2)
                && matches!(w.width(), 6 | 8),
            "{stem}: Hy4 target prefill requires MUL1 K6/K8 over H128"
        );
        let (side, output) = match w.side {
            TrellisSide::Output => (1, Output::Bf16),
            TrellisSide::Input => (2, Output::CallerRawF32),
        };
        body.push(Dense::new(
            w.shape[1],
            w.shape[0],
            w.width(),
            side,
            output,
        )?);
    }
    body.sort();
    body.dedup();
    Ok(body)
}

impl TargetPrefill {
    /// Explicit qualification only. The head and DFly2 retain their own owners.
    /// TP2 leaves raw results in its existing rank and wave reduction planes.
    pub fn qualify(
        core: &BTreeMap<String, CoreWeightLayout>,
        rows: usize,
        sms: usize,
        precision: Precision,
        manifest: &serde_json::Value,
    ) -> Result<Self> {
        let layout = OwnerLayout::new(matrices(core)?, rows, sms, precision)?;
        ensure!(
            mul1_prefill::package_has(manifest, &layout),
            "Hy4 target lacks the requested SM120 MUL1 prefill programs"
        );
        Ok(Self(layout))
    }

    pub fn owner(&self) -> &OwnerLayout {
        &self.0
    }

    pub fn check_target(&self, core: &BTreeMap<String, CoreWeightLayout>) -> Result<()> {
        ensure!(
            matrices(core)? == self.0.matrices,
            "Hy4 target differs from the admitted MUL1 prefill geometry"
        );
        Ok(())
    }

    /// Golden qualification and placement must agree on each rank's complete target,
    /// the retained static chain and the separately allocated route owners.
    pub fn admit_rank(
        &self,
        core: &BTreeMap<String, CoreWeightLayout>,
        has_fp8: bool,
        ranks: usize,
        unit: usize,
        decode: usize,
    ) -> Result<(usize, mul1_prefill::SlotStorage)> {
        ensure!(!has_fp8, "Hy4 MUL1 prefill cannot serve an FP8 target");
        self.check_target(core)?;
        Ok((self.chain_rows(ranks, unit, decode)?, self.owner().slot(None)?))
    }

    /// A8 routes every prefill row. A16 can still use the chain for an
    /// entire unit (for example on a down projection).
    pub fn chain_rows(&self, ranks: usize, unit: usize, decode: usize) -> Result<usize> {
        let split = self.0.matrices.iter().any(|m| m.output == Output::CallerRawF32);
        ensure!(
            ranks == (if split { 2 } else { 1 }) && unit == self.0.capacity && decode > 0,
            "Hy4 MUL1 prefill owner does not match rank, unit and decode capacities"
        );
        Ok(match self.0.precision {
            Precision::A8 => decode,
            Precision::A16 => unit.max(decode),
        })
    }
}

#[test]
#[ignore = "reads installed Hy4 and Hy4 Flash MC headers and the corresponding SM120 AOT manifest"]
fn installed_hy4_mul1_prefill_uses_the_rank_and_wave_tp2_outputs() -> Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    let home = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?).join("hub");
    let package: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?,
    )?;
    let names: std::collections::BTreeSet<_> = package["programs"].as_array().unwrap().iter()
        .map(|entry| entry["name"].as_str().unwrap()).collect();
    let verify = |tp: usize, a: &BTreeMap<String, CoreWeightLayout>, b: &BTreeMap<String, CoreWeightLayout>| -> Result<()> {
        for precision in [Precision::A8, Precision::A16] {
            let plan = TargetPrefill::qualify(a, 2048, 188, precision, &package)?;
            let (chain, slot) = plan.admit_rank(b, false, tp, 2048, 128)?;
            assert_eq!(chain, if precision == Precision::A8 { 128 } else { 2048 });
            assert_eq!(slot.owners, plan.owner().bytes()?);
            assert!(plan.admit_rank(b, true, tp, 2048, 128).is_err());
            assert!(plan.admit_rank(b, false, tp, 1024, 128).is_err());
            assert_eq!(plan.owner().bytes()?.iter().map(|item| item.0).collect::<Vec<_>>(),
                [mul1_prefill::SCRATCH, mul1_prefill::COUNTERS]);
            for stem in plan.owner().programs() {
                assert!(names.contains(format!("dense_trellis_k6_{stem}").as_str()), "{stem}");
            }
            for m in &plan.owner().matrices {
                use cuteafd_ffi::dense_trellis::{TrellisDType, validate_package_geometry_bits};
                validate_package_geometry_bits(&package, m.k, m.n, m.side, m.bits, "mul1", 2048, TrellisDType::Bf16)?;
            }
            if tp == 1 { continue; }
            for stem in [
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.down_proj",
                "model.layers.1.mlp.shared_experts.down_proj",
            ] {
                let w = &a[stem];
                let raw = Dense::new(w.shape[1], w.shape[0], w.width(), 2, Output::CallerRawF32)?;
                assert!(plan.owner().matrices.contains(&raw), "{stem}");
                assert_eq!(plan.owner().runs(raw, 2048), raw.routes(precision, 2048));
            }
        }
        Ok(())
    };
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let snapshot = home.join("models--wrldsuksgo2mars--Hy4-EXL3-K4-MC/snapshots/67346c4bdee2d8694606b4b4db9a96442e8667b7");
        let cp = Checkpoint::open_view(&CheckpointView::select(&snapshot, view)?)?;
        let model = crate::plan::families::hy4::Model::open(&cp)?;
        for tp in [1, 2] {
            let modes = crate::placement::families::hy4::layer_modes(&model.cfg, tp, AttentionPlacement::Context);
            let ranks = crate::families::hy4::weight_layout::target_arenas(&cp, &model.cfg, &model.core, &modes, tp)?;
            verify(tp, &ranks[0].core, &ranks[tp - 1].core)?;
        }

        let snapshot = home.join("models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d");
        let cp = Checkpoint::open_view(&CheckpointView::select(&snapshot, view)?)?;
        let model = crate::plan::families::hy4_flash::Model::open(&cp)?;
        for tp in [1, 2] {
            let modes = crate::placement::families::hy4_flash::layer_modes(&model.cfg, tp, AttentionPlacement::Context);
            let ranks = crate::families::hy4_flash::weight_layout::target_arenas(&cp, &model.cfg, &model.core, &modes, tp)?;
            verify(tp, &ranks[0].core, &ranks[tp - 1].core)?;
        }
    }
    Ok(())
}
