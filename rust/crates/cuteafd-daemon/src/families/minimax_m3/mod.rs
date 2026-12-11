//! Vendor MiniMax target operands. Serving is not yet wired.
mod graph_sites;
pub(crate) mod weights;
pub(crate) mod dense;
pub(crate) mod attention;
pub(crate) mod layer;
mod experts;
pub(crate) mod cache;
mod bms;
pub(crate) mod prefix;
pub(crate) mod prefill;
pub(crate) mod head;
mod graphs;
mod live_rows;
mod engine;
mod heads;
mod owners;
mod backend;
pub(crate) mod startup;
pub(crate) mod serve;
pub(crate) mod admission;
pub(crate) mod golden;

/// Select MiniMax's native API contract before allocating device storage.
pub(crate) fn encoding(snapshot: &std::path::Path) -> anyhow::Result<cuteafd_api::openai::ModelEncoding> {
    Ok(cuteafd_api::openai::ModelEncoding::MiniMax(std::sync::Arc::new(
        cuteafd_api::openai::chat::minimax::MiniMaxEncoding::from_snapshot(snapshot)?,
    )))
}

/// Check whether this build serves `layout`: unrotated BMS pages (`i4m`, `i8:i4m`) pass into
/// the manifest gate; rotated `i4mr` fails closed publicly (`NeedsBmsRollout`) and unlocks only
/// under `--features bms-rht128-candidate`; `i8:i4mr` stays refused everywhere.
pub(crate) fn require_serving_kv(layout: cuteafd_ffi::minimax_m3::KvLayout) -> anyhow::Result<()> {
    #[cfg(feature = "bms-rht128-candidate")]
    if layout == cuteafd_ffi::minimax_m3::KvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I4mr) {
        return Ok(());
    }
    layout.require_serving()
}

/// `GQA_KV_CACHE`: every MiniMax record, BMS pages included; unrotated BMS values are gated
/// where the program manifest is read, while rotated `i4mr` is fail-closed publicly until
/// Wave 2 promotion (candidate builds unlock `i4mr`; `i8:i4mr` stays refused everywhere).
fn parse_target_kv(value: &str) -> Result<cuteafd_ffi::minimax_m3::KvLayout, String> {
    let gqa = value.parse::<cuteafd_core::GqaKvFormat>().map_err(|e| e.to_string())?;
    let layout = cuteafd_ffi::minimax_m3::KvLayout::resolve(gqa).map_err(|e| e.to_string())?;
    require_serving_kv(layout).map_err(|e| e.to_string())?;
    Ok(layout)
}
