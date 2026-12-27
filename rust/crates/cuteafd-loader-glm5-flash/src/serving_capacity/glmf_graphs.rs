//! GLM Flash decode graph geometry and admission (exact-row and zero-waste `*d_live_rows` buckets).
pub const DECODE_ROWS: usize = 64;

/// Shared zero-waste `*d_live_rows` bucket ladders re-exported for GLM Flash admission.
pub use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::WIDE_ZERO_WASTE_ROW_BUCKETS, serving_capacity::decode_graph_buckets::ZERO_WASTE_ROW_BUCKETS};

pub fn verify_budget(decode_rows: usize, sms: usize) -> usize {
    if decode_rows <= DECODE_ROWS { decode_rows } else { (3 * sms / 4).clamp(DECODE_ROWS, decode_rows) }
}

/// Lag-8 exact-row C1 census, short and 32K, on GLM Flash K4-MC K8 compact.
/// TP2 also matches the K4-MC original max W1 from #2645. No shape met the
/// one-half-of-band-cycles pin bar, so all captures are lazy.
/// Retained as the conservative working-set admission reserve after flipping
/// `--decode-graph-buckets` to `auto` (Phase 2b measured `-78 MiB` VRAM under buckets).
pub fn working_set(gpus: usize, split_draft: bool, rank: usize) -> cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
    use cuteafd_loader_placement::placement::graph_reserve::WorkingSet;
    let (w1_mib, step_growth) = match (gpus, split_draft, rank) {
        (1, _, _) => (74, 8_339_064),
        // Explicit TP2 DFlash A-on census (short and 32K C1).
        (2, true, 0) => (94, 9_789_077),
        (2, true, _) => (94, 9_629_699),
        (_, _, 0) => (94, 9_755_762),
        _ => (92, 9_566_036),
    };
    WorkingSet { w1: w1_mib << 20, step_growth, capture_growth: 4 << 20 }
}

/// [`working_set`] scaled for explicit `decode_rows`: `<= 64` returns the exact measured
/// `m64` census; wider modes (`> 64`, e.g., `DECODE_ROWS=128`) scale `w1` (2 MiB aligned)
/// and `step_growth` proportionally by `decode_rows / 64` so wide decode graph reserves
/// never silently reuse unscaled `m64` residency.
pub fn working_set_for_rows(
    gpus: usize,
    split_draft: bool,
    rank: usize,
    decode_rows: u64,
) -> cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
    if decode_rows <= DECODE_ROWS as u64 {
        return working_set(gpus, split_draft, rank);
    }
    const CHUNK: u64 = 2 << 20;
    let base = working_set(gpus, split_draft, rank);
    let denom = DECODE_ROWS as u64;
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: (base.w1 * decode_rows).div_ceil(denom).next_multiple_of(CHUNK),
        step_growth: (base.step_growth * decode_rows).div_ceil(denom),
        capture_growth: base.capture_growth,
    }
}

pub fn bootstrap_bytes(gpus: usize, sparks: bool, rank: usize) -> u64 {
    // Initial per-executable estimates from the old traced layouts, unchanged
    // from #2645. The device controller replaces these with observed topology.
    let bootstrap: &[u64] = match (gpus, sparks) {
        (1, true) => &[175_849],
        (2, true) => &[156_746, 154_122],
        _ => &[195_387, 186_414],
    };
    bootstrap[rank.min(bootstrap.len() - 1)]
}

pub use cuteafd_loader_placement::{serving_capacity::decode_graph_key::GraphGeometry, serving_capacity::decode_graph_key::MIN_PAGE_STRIDE, serving_capacity::decode_graph_key::decode_page_stride, serving_capacity::decode_graph_key::decode_strides};

/// Bytes per value of the BF16 rows a core split at its input receives behind the ordinary partials.
pub const CORE_PARTIAL_BYTES: u64 = 2;

/// Receive slots of the exchange between two cards: four per prefill lane, six with the KDA output shard.
pub fn peer_slots(lanes: u64, output_shard: bool) -> u64 { lanes * if output_shard { 6 } else { 4 } }

/// Bytes per value in one receive slot: the partial itself (BF16, or FP32 for KDA partials kept at FP32), and
/// behind it [`CORE_PARTIAL_BYTES`] where a core matrix is split at its input.
pub fn peer_value_bytes(kda_fp32_partials: bool, core_split_input: bool) -> u64 {
    (if kda_fp32_partials { 4 } else { 2 }) + if core_split_input { CORE_PARTIAL_BYTES } else { 0 }
}

/// Bytes of `rows` rows at `value_bytes` ([`peer_value_bytes`]) in one receive slot.
pub fn peer_slot_bytes(rows: u64, hidden: u64, value_bytes: u64) -> u64 { rows * hidden * value_bytes }

/// The receive slots one card allocates for the exchange, in bytes.
pub fn peer_receive_slots(lanes: u64, rows: u64, hidden: u64, value_bytes: u64, output_shard: bool) -> anyhow::Result<Vec<usize>> {
    Ok(vec![usize::try_from(peer_slot_bytes(rows, hidden, value_bytes))?; usize::try_from(peer_slots(lanes, output_shard))?])
}

/// Every device request of one card's exchange: its [`peer_receive_slots`] and the completion words. The driver rounds
/// each of them by itself. The abort word is an owner of its own.
pub fn peer_exchange_requests(lanes: u64, rows: u64, hidden: u64, value_bytes: u64, output_shard: bool) -> anyhow::Result<Vec<u64>> {
    use cuteafd_loader_placement::serving_capacity::{PeerStorageLayout, peer_wait_diagnostics};
    let slots = peer_receive_slots(lanes, rows, hidden, value_bytes, output_shard)?;
    let peer = PeerStorageLayout::new(slots.len(), slots.first().copied().unwrap_or(0), peer_wait_diagnostics())?;
    Ok(slots.iter().map(|_| peer.receive_bytes).chain([peer.control_bytes, peer.progress_bytes]).filter(|&bytes| bytes > 0)
        .map(|bytes| bytes as u64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_set_for_rows_scales_wide_decode_without_changing_m64() {
        const CHUNK: u64 = 2 << 20;
        for gpus in [1usize, 2] {
            for split_draft in [false, true] {
                for rank in 0..gpus {
                    let base = working_set(gpus, split_draft, rank);
                    assert_eq!(working_set_for_rows(gpus, split_draft, rank, 64), base);
                    let wide = working_set_for_rows(gpus, split_draft, rank, 128);
                    assert_eq!(wide.w1, base.w1 * 2);
                    assert_eq!(wide.w1 % CHUNK, 0);
                    assert_eq!(wide.step_growth, base.step_growth * 2);
                    assert_eq!(wide.capture_growth, base.capture_growth);
                }
            }
        }
    }
}
