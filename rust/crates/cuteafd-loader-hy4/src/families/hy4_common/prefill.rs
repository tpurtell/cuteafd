//! TP1 target prefill for qualification. The serving policy still uses the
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
                && w.rotation == 128
                && w.ranks == 1
                && w.side == TrellisSide::Output
                && matches!(w.width(), 6 | 8),
            "{stem}: Hy4 target prefill requires TP1 MUL1 K6/K8 over H128"
        );
        body.push(Dense::new(
            w.shape[1],
            w.shape[0],
            w.width(),
            1,
            Output::Bf16,
        )?);
    }
    body.sort();
    body.dedup();
    Ok(body)
}

impl TargetPrefill {
    /// Explicit qualification only. The head and DFly2 retain their own owners.
    /// TP2 needs the raw result in its wave's existing reduction plane.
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

    /// A8 routes every prefill row. A16 can still use the chain for an
    /// entire unit (for example on a down projection).
    pub fn chain_rows(&self, ranks: usize, unit: usize, decode: usize) -> Result<usize> {
        ensure!(
            ranks == 1 && unit == self.0.capacity && decode > 0,
            "Hy4 MUL1 prefill owner does not match TP1 unit and decode capacities"
        );
        Ok(match self.0.precision {
            Precision::A8 => decode,
            Precision::A16 => unit.max(decode),
        })
    }
}
