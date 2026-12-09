//! Inkling arithmetic and operands on shared ownership/execution mechanisms.
mod graph_sites;
mod graphs;
pub(crate) mod weights;
pub(crate) mod owners;
pub(crate) mod cache;
pub(crate) mod bms;
pub(crate) mod experts;
pub(crate) mod layers;
pub(crate) mod head;
pub(crate) mod admission;
pub(crate) mod golden;
pub(crate) mod width_invariance;
pub(crate) mod prefill;
pub(crate) mod startup;
pub(crate) mod engine;
pub(crate) mod backend;
pub(crate) mod serve;
pub(crate) mod draft_taps;
pub(crate) mod verify;
pub(crate) mod draft;
pub(crate) mod verify_target;

fn vocab_span(cfg: &cuteafd_loader::families::inkling2::Inkling2Config, rank: usize) -> anyhow::Result<std::ops::Range<usize>> {
    let rows = cuteafd_loader::shared::vocabulary::shard(cfg.vocab_size, 128, rank)?;
    anyhow::ensure!(rows.start < cfg.unpadded_vocab_size, "Inkling rank owns no valid tokens");
    Ok(rows.start..rows.end.min(cfg.unpadded_vocab_size))
}

/// Direct serving, golden runs and planning validate the same physical layout.
pub(crate) fn parse_global_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    use cuteafd_core::{GqaRowServingLayout, KvFormatSet, PhysicalKvLayout};
    let layout = if family == "inkling2_mini" {
        GqaRowServingLayout::parse_unrotated_bms(value)
    } else { value.parse::<GqaRowServingLayout>() }.map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &KvFormatSet {
        gqa: Some(layout.format()), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    Ok(layout)
}

pub(crate) fn parse_swa_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    let swa = value.parse::<cuteafd_core::KvPrecision>().map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &cuteafd_core::KvFormatSet {
        swa: Some(swa), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    cuteafd_loader::families::inkling2::execution::swa_layout(swa).map_err(|e| e.to_string())
}


// The ordinary command-line option and serving/planner gates remain closed.
// Only explicit diagnostic golden or test-only scheduler preparation may name this candidate.
pub(crate) fn qualify_fp8_swa_candidate(family: &str, mini: bool, parts: usize, decode_rows: usize,
    global: cuteafd_core::GqaRowServingLayout, swa: &mut cuteafd_core::GqaRowServingLayout,
    manifest: &std::path::Path, qualify: bool) -> anyhow::Result<()> {
    use cuteafd_core::GqaRowServingLayout as Layout;
    cuteafd_core::require_p3d_row_serving(family, global, Some(*swa))?;
    if qualify {
        anyhow::ensure!(*swa == Layout::I8 && global.bms_layout().is_none(),
            "private FP8 SWA qualification requires the i8 SWA baseline and a non-BMS global record");
        let raw = serde_json::from_slice(&std::fs::read(manifest)?)?;
        cuteafd_loader::families::inkling2::validate_fp8_swa_target_records(Some(&raw), mini, parts, decode_rows)?;
        *swa = Layout::Fp8;
    }
    Ok(())
}

pub(crate) fn validate_startup_swa(family: &str, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout, qualify: bool) -> anyhow::Result<()> {
    use cuteafd_core::GqaRowServingLayout as Layout;
    if qualify {
        anyhow::ensure!(swa == Layout::Fp8 && global.bms_layout().is_none(),
            "private FP8 SWA qualification requires the exact FP8 ring and non-BMS global pages");
        cuteafd_core::require_p3d_row_serving(family, global, Some(Layout::I8))?;
    } else {
        cuteafd_core::require_p3d_row_serving(family, global, Some(swa))?;
    }
    Ok(())
}

/// The normal binary has no private scheduler qualification constructor.
/// The ignored integration test uses the identical worker in-process.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SchedulerMode {
    Public,
    #[cfg(test)]
    Fp8SwaQualification,
}
impl SchedulerMode {
    pub(crate) fn qualifies_fp8_swa(self) -> bool {
        match self {
            Self::Public => false,
            #[cfg(test)]
            Self::Fp8SwaQualification => true,
        }
    }
}

#[cfg(test)]
pub(crate) mod fp8_swa_lossless;
