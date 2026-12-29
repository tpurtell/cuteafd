//! Qwen4 persistent cache geometry.
use cuteafd_loader_placement::{serving_capacity::product, serving_capacity::index_tail_bytes, serving_capacity::selected, serving_capacity::sum, serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
use crate::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
use cuteafd_core::GqaRowServingLayout;

/// One sequence's index tail in one full-attention layer: BF16 raw index keys of 128 channels.
pub const QWEN_INDEX_TAIL_BYTES: u64 = index_tail_bytes(QWEN_INDEX_KEY_BYTES);
const QWEN_INDEX_KEY_BYTES: u64 = 256;

/// The index tails and their speculative records of one owner with `full` full-attention layers,
/// each its own device request.
pub fn qwen_index_tail_requests(full: u64, slots: u64, decode_rows: u64) -> Option<[u64; 2]> {
    Some([full.checked_mul(QWEN_INDEX_TAIL_BYTES)?.checked_mul(slots)?,
        full.checked_mul(decode_rows)?.checked_mul(QWEN_INDEX_KEY_BYTES)?])
}

/// The MTP layer's tails per sequence: the canonical one and the copy its chained drafts advance.
pub const QWEN_MTP_INDEX_TAIL_BYTES: u64 = 2 * QWEN_INDEX_TAIL_BYTES;

pub fn qwen_cache_geometry(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    qwen_cache_geometry_rows(cfg, layers, mtp, kv_format, crate::families::qwen4::VERIFY_ROWS)
}

pub fn qwen_cache_geometry_rows(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    qwen_cache_geometry_rows_inner(cfg, layers, mtp, kv_format, decode_rows, false)
}

/// Qwen4 MoE cache geometry honoring `moe_plan::is_public_rht128_i4mr(rtx, sparks, kv_format)`.
/// Admits uniform `i4mr` on `1..=2` RTX and `0..=8` Sparks while keeping `i8:i4mr`, out-of-range
/// topologies, native MTP, and `decode_rows > 64` fail-closed.
pub fn qwen_cache_geometry_rows_for_moe_rht128(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
    rtx: usize,
    sparks: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    let allow_rotated_i4mr =
        cfg.architecture == crate::families::qwen4::config::Qwen4Architecture::Moe
            && crate::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(rtx, sparks, kv_format);
    qwen_cache_geometry_rows_inner(cfg, layers, mtp, kv_format, decode_rows, allow_rotated_i4mr)
}

/// Crate-private BMS candidate geometry admitting rotated `i4mr` while keeping `i8:i4mr`,
/// native MTP, and `decode_rows > 64` fail-closed. Public callers must use
/// [`qwen_cache_geometry_rows`].
pub fn qwen_cache_geometry_rows_bms_candidate(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    qwen_cache_geometry_rows_inner(cfg, layers, mtp, kv_format, decode_rows, true)
}

/// Both GPUs' cache of the head split (`ATTENTION_PLACEMENT=heads`): each holds half the KV heads and
/// half the GDN state of every layer and the whole index (pooled keys and tails). GPU 0 alone holds the PLE state and the
/// MTP layer, whose records keep both KV heads. Pool units are shared: one unit id names both halves.
pub fn qwen_cache_geometry_heads_rows(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    let unsupported = |what| CacheGeometryError::Unsupported { family: cfg.family_id(), what };
    if !matches!(kv_format, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8) {
        return Err(unsupported("integer or BMS KV cache with ATTENTION_PLACEMENT=heads (use fp8 or bf16)"));
    }
    if decode_rows > crate::families::qwen4::VERIFY_ROWS {
        return Err(unsupported("ATTENTION_PLACEMENT=heads with DECODE_ROWS above 64"));
    }
    let entry = cfg.tp2_half().map_err(|_| unsupported("ATTENTION_PLACEMENT=heads on this architecture"))?;
    let peer = Qwen4Config { ple_layers: Vec::new(), ..entry.clone() };
    let one = |cfg: &Qwen4Config, mtp| qwen_cache_geometry_rows(cfg, layers, mtp, kv_format, decode_rows).map(|g| g.ranks[0]);
    let (mut entry, peer) = (one(&entry, false)?, one(&peer, false)?);
    if mtp {
        let (with, without) = (one(cfg, true)?, one(cfg, false)?);
        entry.persistent_unit_bytes += with.persistent_unit_bytes - without.persistent_unit_bytes;
        entry.active_state_per_sequence_bytes += with.active_state_per_sequence_bytes - without.active_state_per_sequence_bytes;
        entry.retained_mark_bytes += with.retained_mark_bytes - without.retained_mark_bytes;
        entry.fixed_state_bytes += with.fixed_state_bytes - without.fixed_state_bytes;
    }
    Ok(FamilyCacheGeometry { logical_unit_rows: 256, placement: KvPlacement::PartitionedHeads, ranks: vec![entry, peer] })
}

/// One prefix unit and one retained mark `[unit, mark]` as the host tier and the mark arenas store them:
/// one owner's whole cache, or with `heads` (`ATTENTION_PLACEMENT=heads`) both GPUs' halves together,
/// whose snapshots also hold each GPU's copy of the index keys and tails.
pub fn qwen_prefix_strides(cfg: &Qwen4Config, layers: usize, mtp: bool, kv_format: GqaRowServingLayout,
    decode_rows: usize, heads: bool) -> Result<[u64; 2], CacheGeometryError> {
    let geometry = if heads { qwen_cache_geometry_heads_rows(cfg, layers, mtp, kv_format, decode_rows)? }
        else { qwen_cache_geometry_rows(cfg, layers, mtp, kv_format, decode_rows)? };
    let ranks = if heads { &geometry.ranks[..] } else { &geometry.ranks[..1] };
    let total = |of: fn(&RankCacheGeometry) -> u64| ranks.iter().map(of).try_fold(0u64, u64::checked_add)
        .ok_or(CacheGeometryError::Overflow("Qwen prefix stride"));
    Ok([total(|rank| rank.persistent_unit_bytes)?, total(|rank| rank.retained_mark_bytes)?])
}

fn qwen_cache_geometry_rows_inner(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
    allow_rotated_i4mr: bool,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    selected("qwen4", cfg.layers, layers)?;
    if !(1..=crate::families::qwen4::MAX_DECODE_ROWS).contains(&decode_rows) {
        return Err(CacheGeometryError::Unsupported {
            family: "qwen4",
            what: "decode rows outside Qwen4 compiled capacity (1..=128)",
        });
    }
    if let Some(bms) = kv_format.bms_layout() {
        let rotated_allowed = allow_rotated_i4mr && bms == cuteafd_core::GqaBmsKvLayout::I4mr;
        if bms.rotated() && !rotated_allowed {
            return Err(CacheGeometryError::Unsupported {
                family: "qwen4",
                what: "rotated BMS KV cache (i4mr / i8:i4mr)",
            });
        }
        if mtp {
            return Err(CacheGeometryError::Unsupported {
                family: "qwen4",
                what: "native MTP with BMS KV cache (RFC #402 C2; set SPECULATOR=off)",
            });
        }
        if decode_rows > cuteafd_core::KV_BMS_SEAL_ROWS {
            return Err(CacheGeometryError::Unsupported {
                family: "qwen4",
                what: "BMS KV cache requires DECODE_ROWS <= 64",
            });
        }
    }
    let cap = crate::families::qwen4::decode_capacity(decode_rows) as u64;
    if cfg.kv_heads != 2 && !cfg.is_tp2_half()
        || cfg.head_dim != 256
        || cfg.index_head_dim != 128
        || cfg.index_block != 4
        || cfg.conv_kernel == 0
        || cfg.attention.len() != cfg.layers
        || mtp && cfg.mtp_layers == 0
    {
        return Err(CacheGeometryError::Unsupported {
            family: "qwen4",
            what: "GQA/GDN/index or optional MTP geometry",
        });
    }
    let full = cfg.attention[..layers]
        .iter()
        .filter(|&&a| a == Qwen4Attention::Full)
        .count() as u64;
    let gdn = layers as u64 - full;
    let conv_channels = product(
        "GDN conv channels",
        &[
            sum(
                "GDN heads",
                &[
                    product("GDN key heads", &[2, cfg.gdn_key_heads as u64])?,
                    cfg.gdn_value_heads as u64,
                ],
            )?,
            cfg.gdn_head_dim as u64,
        ],
    )?;
    let state = sum(
        "GDN state",
        &[
            product(
                "GDN recurrent state",
                &[
                    cfg.gdn_value_heads as u64,
                    cfg.gdn_head_dim as u64,
                    cfg.gdn_head_dim as u64,
                    4,
                ],
            )?,
            product(
                "GDN conv state",
                &[(cfg.conv_kernel - 1) as u64, conv_channels, 2],
            )?,
        ],
    )?;
    let hc_width = product(
        "Qwen hyperconnection width",
        &[cfg.hc_count as u64, cfg.hidden as u64],
    )?;
    let ple = if cfg.ple_layers.first().is_some_and(|&first| first < layers) {
        product("PLE state", &[9, hc_width, 2])?
    } else {
        0
    };
    let mark = sum(
        "Qwen mark",
        &[product("Qwen GDN mark", &[gdn, state])?, ple, product("Qwen index tails", &[full, QWEN_INDEX_TAIL_BYTES])?],
    )?;
    let mtp_pending = if mtp {
        sum("MTP pending rows", &[product("MTP pending rows", &[64, hc_width, 2])?, QWEN_MTP_INDEX_TAIL_BYTES])?
    } else {
        0
    };
    let replay_row = sum(
        "GDN replay row",
        &[
            product(
                "GDN keys",
                &[cfg.gdn_key_heads as u64, cfg.gdn_head_dim as u64, 4],
            )?,
            product(
                "GDN values",
                &[cfg.gdn_value_heads as u64, cfg.gdn_head_dim as u64, 4],
            )?,
            product("GDN decay/beta", &[cfg.gdn_value_heads as u64, 2, 4])?,
            product("GDN conv input", &[conv_channels, 2])?,
        ],
    )?;
    let replay_layer = product("GDN replay", &[cap, replay_row])?
        .div_ceil(1024)
        .checked_mul(1024)
        .ok_or(CacheGeometryError::Overflow("GDN replay padding"))?;
    let ple_replay = if ple > 0 {
        product("PLE replay", &[cap, hc_width, 2])?
    } else {
        0
    };
    let retained_base = sum("Qwen retained marks", &[mark, if mtp { hc_width * 2 + QWEN_INDEX_TAIL_BYTES } else { 0 }])?;
    let retained_mark_bytes = match kv_format.bms_layout() {
        Some(bms) if full > 0 => {
            let base = usize::try_from(retained_base)
                .map_err(|_| CacheGeometryError::Overflow("Qwen mark bytes"))?;
            let (_, end) = cuteafd_core::BmsMarkSegment {
                layers: full as usize,
                channels: bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim),
            }
            .extend(base)
            .ok_or(CacheGeometryError::Overflow("Qwen BMS mark segment"))?;
            u64::try_from(end)
                .map_err(|_| CacheGeometryError::Overflow("Qwen BMS mark segment"))?
        }
        Some(_) | None => retained_base,
    };
    // One 256-row Qwen4 unit holds four 64-row KV pages (each 64 records plus any BMS block headers)
    // plus 64 pooled block-key rows (256 B). The open block's raw keys are per-sequence state.
    let kv_unit_bytes = product(
        "Qwen KV unit",
        &[4, cfg.kv_page_bytes(kv_format) as u64],
    )?;
    let pool_unit_bytes = sum("Qwen pool unit", &[kv_unit_bytes, 64 * 256])?;
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 256,
        placement: KvPlacement::SingleDevice,
        ranks: vec![RankCacheGeometry {
            persistent_unit_bytes: product(
                "Qwen full/MTP pools",
                &[full + u64::from(mtp), pool_unit_bytes],
            )?,
            pool_metadata_unit_bytes: 0,
            active_state_per_sequence_bytes: sum("Qwen active state", &[mark, mtp_pending])?,
            retained_mark_bytes,
            speculative_replay_bytes: sum(
                "Qwen replay storage",
                &[
                    product("Qwen GDN replay", &[gdn, replay_layer])?,
                    ple_replay,
                    product("Qwen index replay", &[full, cap, QWEN_INDEX_KEY_BYTES])?,
                ],
            )?,
            // Commit tables plus the deferred MTP id buffer allocated only when MTP is enabled
            // (`Qwen4Engine::new_placed_with_decode_rows_inner`).
            fixed_state_bytes: 3 * cap * 4 + if mtp { 64 * cap * 4 } else { 0 },
            context_table_bytes_per_token: 0,
        }],
    })
}

/// Rows in one MiMo sliding-window ring (the target layers' SWA rings, every
/// MTP stage's ring and its hidden-history ring), matching

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::qwen4_config;
    use cuteafd_loader_placement::serving_capacity::CacheOptions;
    use serde_json::json;

    #[test]
    fn qwen_optional_mtp_adds_its_paged_history_and_pending_rows() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let plain = qwen_cache_geometry(&cfg, 48, false, GqaRowServingLayout::Bf16).unwrap();
        let mtp = qwen_cache_geometry(&cfg, 48, true, GqaRowServingLayout::Bf16).unwrap();
        assert_eq!(plain.ranks[0].persistent_unit_bytes / 256, 12 * 2112);
        assert_eq!(plain.ranks[0].pool_metadata_unit_bytes, 0);
        assert_eq!(mtp.ranks[0].pool_metadata_unit_bytes, 0);
        assert_eq!(
            mtp.ranks[0].persistent_unit_bytes - plain.ranks[0].persistent_unit_bytes,
            256 * 2112
        );
        assert_eq!(
            mtp.ranks[0].active_state_per_sequence_bytes
                - plain.ranks[0].active_state_per_sequence_bytes,
            64 * cfg.hc_width() as u64 * 2 + 2 * 784
        );
        assert_eq!(
            mtp.ranks[0].retained_mark_bytes,
            plain.ranks[0].retained_mark_bytes + cfg.hc_width() as u64 * 2 + 784
        );
        // `qwen4/mtp-drafts` (`64 * cap * 4`) is allocated only when MTP is enabled (`engine.rs`).
        assert_eq!(plain.ranks[0].fixed_state_bytes, 3 * 64 * 4);
        assert_eq!(mtp.ranks[0].fixed_state_bytes, 3 * 64 * 4 + 64 * 64 * 4);
        let plain128 = qwen_cache_geometry_rows(&cfg, 48, false, GqaRowServingLayout::Bf16, 128).unwrap();
        let mtp128 = qwen_cache_geometry_rows(&cfg, 48, true, GqaRowServingLayout::Bf16, 128).unwrap();
        assert_eq!(plain128.ranks[0].fixed_state_bytes, 3 * 128 * 4);
        assert_eq!(mtp128.ranks[0].fixed_state_bytes, 3 * 128 * 4 + 64 * 128 * 4);
    }

    #[test]
    fn qwen_bms_retained_mark_uses_aligned_bms_mark_segment_extend() {
        let mut cfg = Qwen4Config::from_hf(&qwen4_config(4)).unwrap();
        // Force a non-16-byte-aligned base GDN mark (1 * 1 * 1 * 4 + 1 * 3 * 2 = 10 B per GDN layer,
        // 3 GDN layers -> 30 B; PLE empty), then one 784 B index tail, so BmsMarkSegment::extend
        // must align 814 -> 816 B.
        cfg.gdn_key_heads = 1;
        cfg.gdn_value_heads = 1;
        cfg.gdn_head_dim = 1;
        cfg.conv_kernel = 2;
        cfg.ple_layers.clear();
        let fp8 = qwen_cache_geometry(&cfg, 4, false, GqaRowServingLayout::Fp8).unwrap();
        assert_eq!(fp8.ranks[0].retained_mark_bytes, 814);
        for (format, bms) in [
            (GqaRowServingLayout::I4m, cuteafd_core::GqaBmsKvLayout::I4m),
            (GqaRowServingLayout::I8I4m, cuteafd_core::GqaBmsKvLayout::I8I4m),
        ] {
            let geom = qwen_cache_geometry(&cfg, 4, false, format).unwrap();
            let seg = cuteafd_core::BmsMarkSegment {
                layers: 1,
                channels: bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim),
            };
            let (offset, expected) = seg.extend(814).unwrap();
            assert_eq!(offset, 816, "16-byte aligned mark segment offset");
            assert_eq!(geom.ranks[0].retained_mark_bytes, expected as u64);
            // Zero full layers (layers = 3, all GDN) adds no BMS segment or alignment padding.
            let gdn_only = qwen_cache_geometry(&cfg, 3, false, format).unwrap();
            assert_eq!(gdn_only.ranks[0].retained_mark_bytes, 30);

            // Native MTP with BMS KV is currently refused up front per RFC #402 C2; retained_base
            // still includes the MTP term unconditionally so lifting that guard cannot under-count.
            let err = qwen_cache_geometry(&cfg, 4, true, format).unwrap_err();
            assert!(
                matches!(err, CacheGeometryError::Unsupported { family: "qwen4", .. }),
                "expected RFC #402 C2 refusal for BMS + MTP, got {err:?}"
            );
            let err_gdn = qwen_cache_geometry(&cfg, 3, true, format).unwrap_err();
            assert!(
                matches!(err_gdn, CacheGeometryError::Unsupported { family: "qwen4", .. }),
                "expected RFC #402 C2 refusal for GDN-only BMS + MTP, got {err_gdn:?}"
            );
        }
    }

    #[test]
    fn head_split_halves_records_and_state_and_repeats_the_index() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        config["text_config"]["ple_layer_ids"] = json!([2]);
        config["text_config"]["ple_embed_dim"] = json!(2560);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(cfg.ple_layers, [1]);
        // Both GPUs keep every pooled block key, 64 per unit, and an index tail per full layer and sequence.
        let (index, tails) = (12 * 64 * 256, 12 * QWEN_INDEX_TAIL_BYTES);
        // (format, one GPU's record, the MTP layer's whole record)
        for (format, half, whole) in [(GqaRowServingLayout::Fp8, 528, 1040), (GqaRowServingLayout::Bf16, 1024, 2048)] {
            let one = qwen_cache_geometry(&cfg, 48, false, format).unwrap().ranks[0];
            let split = qwen_cache_geometry_heads_rows(&cfg, 48, false, format, 64).unwrap();
            assert_eq!(split.placement, KvPlacement::PartitionedHeads);
            let [entry, peer] = split.ranks[..] else { panic!("two ranks") };
            assert_eq!([entry, peer].map(|r| r.persistent_unit_bytes), [12 * 256 * half + index; 2]);
            // GDN state, conv state and replay halve; only GPU 0 has the PLE state.
            let ple = 9 * cfg.hc_width() as u64 * 2;
            assert_eq!(entry.active_state_per_sequence_bytes, peer.active_state_per_sequence_bytes + ple);
            assert_eq!(2 * peer.active_state_per_sequence_bytes + ple, one.active_state_per_sequence_bytes + tails);
            assert_eq!((entry.retained_mark_bytes, peer.retained_mark_bytes),
                (entry.active_state_per_sequence_bytes, peer.active_state_per_sequence_bytes));
            assert_eq!(entry.speculative_replay_bytes - peer.speculative_replay_bytes, 64 * cfg.hc_width() as u64 * 2);
            assert_eq!((entry.fixed_state_bytes, peer.fixed_state_bytes), (3 * 64 * 4, 3 * 64 * 4));

            let mtp = qwen_cache_geometry_heads_rows(&cfg, 48, true, format, 64).unwrap();
            assert_eq!(mtp.ranks[1], peer, "the MTP layer is GPU 0's");
            assert_eq!(mtp.ranks[0].persistent_unit_bytes - entry.persistent_unit_bytes, 256 * (whole + 64));
            assert_eq!(mtp.ranks[0].active_state_per_sequence_bytes - entry.active_state_per_sequence_bytes,
                64 * cfg.hc_width() as u64 * 2 + QWEN_MTP_INDEX_TAIL_BYTES);
            assert_eq!(mtp.ranks[0].retained_mark_bytes - entry.retained_mark_bytes, cfg.hc_width() as u64 * 2 + QWEN_INDEX_TAIL_BYTES);
            assert_eq!(mtp.ranks[0].fixed_state_bytes - entry.fixed_state_bytes, 64 * 64 * 4);
        }
        for format in [GqaRowServingLayout::I8, GqaRowServingLayout::I8I4, GqaRowServingLayout::I4, GqaRowServingLayout::I4m] {
            assert!(qwen_cache_geometry_heads_rows(&cfg, 48, false, format, 64).unwrap_err().to_string().contains("fp8 or bf16"));
        }
        assert!(qwen_cache_geometry_heads_rows(&cfg, 48, false, GqaRowServingLayout::Fp8, 128).unwrap_err()
            .to_string().contains("DECODE_ROWS above 64"));
    }

    #[test]
    fn qwen4_moe_head_split_halves_kv_to_1_head_and_keeps_ple_and_mtp_on_gpu0() {
        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))
        .unwrap();
        let cfg = Qwen4Config::from_moe_hf(&hf).unwrap();
        assert_eq!((cfg.layers, cfg.kv_heads, cfg.head_dim), (40, 2, 256));
        assert_eq!(cfg.ple_layers, [1]);
        // 10 full-attention layers + 30 GDN layers; both GPUs keep all pooled block keys (64 per unit).
        let (index, tails) = (10 * 64 * 256, 10 * QWEN_INDEX_TAIL_BYTES);
        for (format, half_rec, whole_rec) in [(GqaRowServingLayout::Fp8, 528u64, 1040u64), (GqaRowServingLayout::Bf16, 1024, 2048)] {
            let one = qwen_cache_geometry(&cfg, 40, false, format).unwrap().ranks[0];
            let split = qwen_cache_geometry_heads_rows(&cfg, 40, false, format, 64).unwrap();
            assert_eq!(split.placement, KvPlacement::PartitionedHeads);
            let [entry, peer] = split.ranks[..] else { panic!("two ranks") };
            assert_eq!([entry, peer].map(|r| r.persistent_unit_bytes), [10 * 256 * half_rec + index; 2]);
            let ple = 9 * cfg.hc_width() as u64 * 2;
            assert_eq!(entry.active_state_per_sequence_bytes, peer.active_state_per_sequence_bytes + ple);
            assert_eq!(2 * peer.active_state_per_sequence_bytes + ple, one.active_state_per_sequence_bytes + tails);
            assert_eq!(entry.speculative_replay_bytes - peer.speculative_replay_bytes, 64 * cfg.hc_width() as u64 * 2);

            let mtp = qwen_cache_geometry_heads_rows(&cfg, 40, true, format, 64).unwrap();
            assert_eq!(mtp.ranks[1], peer, "MTP stays on GPU 0");
            assert_eq!(mtp.ranks[0].persistent_unit_bytes - entry.persistent_unit_bytes, 256 * (whole_rec + 64));
            assert_eq!(mtp.ranks[0].fixed_state_bytes - entry.fixed_state_bytes, 64 * 64 * 4);
        }
        for format in [
            GqaRowServingLayout::I8,
            GqaRowServingLayout::I8I4,
            GqaRowServingLayout::I4,
            GqaRowServingLayout::I4m,
            GqaRowServingLayout::I4mr,
        ] {
            let err = qwen_cache_geometry_heads_rows(&cfg, 40, false, format, 64).unwrap_err();
            assert!(
                matches!(err, CacheGeometryError::Unsupported { family: "qwen4_moe", .. }),
                "expected qwen4_moe refusal for {format:?}, got {err:?}"
            );
        }
        let err128 = qwen_cache_geometry_heads_rows(&cfg, 40, false, GqaRowServingLayout::Fp8, 128).unwrap_err();
        assert!(matches!(err128, CacheGeometryError::Unsupported { family: "qwen4_moe", .. }));
    }

    #[test]
    fn qwen_kv_changes_only_paged_records_including_mtp() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(CacheOptions::default().qwen_kv, GqaRowServingLayout::Fp8);
        assert_eq!(cuteafd_loader_plan::plan::layout::LayoutOptions::default().qwen_kv, GqaRowServingLayout::Fp8);
        assert_eq!(GqaRowServingLayout::Bf16.record_bytes(2, 256), 2048);
        assert_eq!(GqaRowServingLayout::Fp8.record_bytes(2, 256), 1040);
        for mtp in [false, true] {
            let bf16 = qwen_cache_geometry(&cfg, 48, mtp, GqaRowServingLayout::Bf16).unwrap();
            let layers = 12 + u64::from(mtp);
            assert_eq!(bf16.ranks[0].persistent_unit_bytes, layers * 256 * 2112);
            for format in [GqaRowServingLayout::Fp8, GqaRowServingLayout::I8,
                GqaRowServingLayout::I8I4, GqaRowServingLayout::I4] {
                let mut selected = qwen_cache_geometry(&cfg, 48, mtp, format).unwrap();
                let record = if let Some(layout) = format.integer() {
                    layout.record_bytes(2, 256, 256)
                } else { 1040 };
                assert_eq!(selected.ranks[0].persistent_unit_bytes, layers * 256 * (record as u64 + 64));
                selected.ranks[0].persistent_unit_bytes = bf16.ranks[0].persistent_unit_bytes;
                assert_eq!(selected, bf16, "state, marks, tables and replay independent of {format}");
            }
        }
    }

    #[test]
    fn qwen_fixed_byte_pool_capacity_single_and_whole_layer_owners() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        // A 24/24 layer cut puts six full-attention layers on each owner.
        // The head owner also owns the optional MTP pool. Other fixed storage
        // has already been deducted from these identical 16 GiB pool budgets.
        let expected = [
            (false, false, [677632, 1296128]),
            (false, true, [625408, 1196288]),
            (true, false, [1355008, 2591232]),
            (true, true, [1161472, 2221312]),
        ];
        for (dual, mtp, capacities) in expected {
            for (format, capacity) in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8].into_iter().zip(capacities) {
                let all = qwen_cache_geometry(&cfg, 48, mtp, format).unwrap();
                let first = qwen_cache_geometry(&cfg, 24, false, format).unwrap();
                let records = if dual {
                    vec![first.ranks[0].persistent_unit_bytes,
                        all.ranks[0].persistent_unit_bytes - first.ranks[0].persistent_unit_bytes]
                } else {
                    vec![all.ranks[0].persistent_unit_bytes]
                };
                // Pool metadata and prefill/decode tables are charged on every
                // owner using the same conservative per-token admission rounding.
                let tables = (1 + crate::serving_capacity::qwen_graphs::QWEN_DECODE_ROWS as u64) * 5 * 4;
                let rates: Vec<_> = records.iter().map(|&bytes|
                    (bytes + all.ranks[0].pool_metadata_unit_bytes + tables).div_ceil(256)).collect();
                let tokens = rates.iter().map(|rate| (16_u64 << 30) / rate / 256 * 256).min().unwrap();
                assert_eq!(tokens, capacity, "dual={dual} mtp={mtp} format={format}");
                assert!(rates.iter().all(|rate| tokens * rate <= 16_u64 << 30));
                assert!(rates.iter().any(|rate| (tokens + 256) * rate > 16_u64 << 30));
            }
        }
    }

}
