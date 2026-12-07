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

/// `GQA_KV_CACHE`: every MiniMax record, BMS pages included; a BMS value is refused later,
/// where the program manifest is read, unless its kernels are exported.
fn parse_target_kv(value: &str) -> Result<cuteafd_ffi::minimax_m3::KvLayout, String> {
    let gqa = value.parse::<cuteafd_core::GqaKvFormat>().map_err(|e| e.to_string())?;
    let layout = cuteafd_ffi::minimax_m3::KvLayout::resolve(gqa).map_err(|e| e.to_string())?;
    layout.require_serving().map_err(|e| e.to_string())?;
    Ok(layout)
}
