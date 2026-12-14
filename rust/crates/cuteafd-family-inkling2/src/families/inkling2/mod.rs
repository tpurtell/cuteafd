//! Inkling arithmetic and operands on shared ownership/execution mechanisms.
mod graph_sites;
mod graphs;
pub mod live;
pub mod weights;
pub mod owners;
pub mod cache;
pub mod bms;
pub mod experts;
pub mod layers;
pub mod head;
pub mod admission;
pub mod golden;
pub mod width_invariance;
pub mod prefill;
pub mod startup;
pub mod engine;
pub mod backend;
pub mod serve;
pub mod draft_taps;
pub mod verify;
pub mod draft;
pub mod verify_target;

fn vocab_span(cfg: &cuteafd_loader::families::inkling2::Inkling2Config, rank: usize) -> anyhow::Result<std::ops::Range<usize>> {
    let rows = cuteafd_loader::shared::vocabulary::shard(cfg.vocab_size, 128, rank)?;
    anyhow::ensure!(rows.start < cfg.unpadded_vocab_size, "Inkling rank owns no valid tokens");
    Ok(rows.start..rows.end.min(cfg.unpadded_vocab_size))
}

/// Direct serving, golden runs and planning validate the same physical layout.
pub fn parse_global_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    use cuteafd_core::{GqaRowServingLayout, KvFormatSet, PhysicalKvLayout};
    let layout = if family == "inkling2_mini" {
        GqaRowServingLayout::parse_unrotated_bms(value)
    } else { value.parse::<GqaRowServingLayout>() }.map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &KvFormatSet {
        gqa: Some(layout.format()), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    Ok(layout)
}

pub fn parse_swa_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    let swa = value.parse::<cuteafd_core::KvPrecision>().map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &cuteafd_core::KvFormatSet {
        swa: Some(swa), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    cuteafd_loader::families::inkling2::execution::swa_layout(swa).map_err(|e| e.to_string())
}
