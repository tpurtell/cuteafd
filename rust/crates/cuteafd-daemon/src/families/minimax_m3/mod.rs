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

/// Check whether this build serves `layout`: unrotated BMS pages (`i4m`, `i8:i4m`) and Wave 2
/// opt-in rotated `i4mr` pass into the manifest gate; rotated `i8:i4mr` stays refused everywhere.
pub(crate) fn require_serving_kv(layout: cuteafd_ffi::minimax_m3::KvLayout) -> anyhow::Result<()> {
    layout.require_serving()
}

/// Enforce the BMS open-page seal width cap (`KV_BMS_SEAL_ROWS = 64`) at every public input
/// boundary (`plan`, `serve`, and `startup`) before resolving capacity or allocating storage.
pub(crate) fn validate_bms_decode_rows(
    layout: cuteafd_ffi::minimax_m3::KvLayout,
    decode_rows: Option<u32>,
) -> anyhow::Result<()> {
    if layout.bms().is_some() {
        if let Some(rows) = decode_rows.filter(|&rows| rows as usize > cuteafd_core::KV_BMS_SEAL_ROWS) {
            return Err(cuteafd_core::BmsError::DecodeRows(rows as usize).into());
        }
    }
    Ok(())
}

/// `GQA_KV_CACHE`: every MiniMax record, BMS pages (`i4m`, `i8:i4m`, and Wave 2 rotated `i4mr`)
/// included, gated where the program manifest is read; `i8:i4mr` stays refused everywhere.
fn parse_target_kv(value: &str) -> Result<cuteafd_ffi::minimax_m3::KvLayout, String> {
    let gqa = value.parse::<cuteafd_core::GqaKvFormat>().map_err(|e| e.to_string())?;
    let layout = cuteafd_ffi::minimax_m3::KvLayout::resolve(gqa).map_err(|e| e.to_string())?;
    require_serving_kv(layout).map_err(|e| e.to_string())?;
    Ok(layout)
}
