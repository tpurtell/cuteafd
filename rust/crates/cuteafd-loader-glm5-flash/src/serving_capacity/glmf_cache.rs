//! GLM 5.3 Flash persistent cache geometry.
use cuteafd_loader_placement::{serving_capacity::product, serving_capacity::selected, serving_capacity::sum, serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::GlmfIndexCache, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry, serving_capacity::GLMF_INDEX_TAIL_BYTES};
use crate::{serving_capacity::GLMF_DECODE_ROWS, serving_capacity::GLMF_WIDE_DECODE_ROWS};
use crate::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};

pub fn glm_flash_cache_geometry(
    cfg: &GlmNextConfig,
    layers: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    glm_flash_rank_cache_geometry(cfg, layers, 1, GlmfIndexCache::Keys, 4)
}

/// MLA records remain replicated; recurrent KDA state and replay follow each
/// coordinator's head partition, as in the GLM Flash engine's Caches. The
/// compact index cache drops the per-token index keys from the units and adds
/// each sequence's index tails to its state and marks (replicated on both GPUs
/// under a head split, matching each rank's replicated MLA pool keys).
/// The recurrent state takes `state_bytes` per element: 4 (FP32) or 2 (BF16).
pub fn glm_flash_rank_cache_geometry(
    cfg: &GlmNextConfig,
    layers: usize,
    ranks: usize,
    index: GlmfIndexCache,
    state_bytes: u64,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    glm_flash_rank_cache_geometry_rows(cfg, layers, ranks, index, state_bytes, GLMF_DECODE_ROWS)
}

/// Logical retained frontier bytes for the device mark-slot budget. KDA heads
/// partition across ranks; context and heads attention replicate the compact
/// MLA index tails, whereas layer ownership partitions them. Count each tail
/// once. Physical cache/mark arena charges still use the placed geometry.
pub fn glm_flash_budget_mark_bytes(cfg: &GlmNextConfig, layers: usize, index: GlmfIndexCache,
    state_bytes: u64) -> Result<u64, CacheGeometryError> {
    Ok(glm_flash_rank_cache_geometry(cfg, layers, 1, index, state_bytes)?.ranks[0].retained_mark_bytes)
}

/// [`glm_flash_rank_cache_geometry`] for decode and verify steps of up to `decode_rows` rows
/// (`--decode-rows`: the 64-row programs' 64, or 128 with the wide `_m128` programs): every KDA
/// layer's speculative replay record, the compact index cache's key | gate records and the commit
/// tables hold that many rows. Units, state and marks do not depend on it.
pub fn glm_flash_rank_cache_geometry_rows(
    cfg: &GlmNextConfig,
    layers: usize,
    ranks: usize,
    index: GlmfIndexCache,
    state_bytes: u64,
    decode_rows: u64,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    glm_flash_placed_cache_geometry_rows(cfg, layers, ranks, index, state_bytes, decode_rows,
        cuteafd_loader_placement::placement::AttentionPlacement::Heads, 0)
}

/// Storage for a candidate attention placement, not an executor capability.
/// KDA always partitions heads. Context owns alternate 256-token units, while
/// layers owns alternate MLA layers; compact tails/replay follow those owners.
/// One KDA layer's recurrent state per sequence on one rank: `channels` (its share of
/// the heads x head dim) x head dim x `state_bytes`. The caches allocate it separately
/// from the short-conv state (`glmf/kda-state`, `glmf/kda-conv`).
fn gmf_kda_recurrent(cfg: &GlmNextConfig, channels: u64, state_bytes: u64) -> Result<u64, CacheGeometryError> {
    product("KDA recurrent state", &[channels, cfg.kda_head_dim as u64, state_bytes])
}

/// One KDA layer's BF16 short-conv state per sequence on one rank: three taps of
/// `3 x channels` BF16 values.
fn gmf_kda_conv(channels: u64) -> Result<u64, CacheGeometryError> {
    product("KDA short-conv state", &[3, 3, channels, 2])
}

/// One KDA layer's recurrent and short-conv state per sequence on one rank, which the
/// caches allocate as two independent device requests.
pub fn glm_flash_kda_state_pieces(cfg: &GlmNextConfig, ranks: usize, state_bytes: u64)
    -> Result<(u64, u64), CacheGeometryError> {
    let channels = product("KDA channels", &[(cfg.kda_heads / ranks) as u64, cfg.kda_head_dim as u64])?;
    Ok((gmf_kda_recurrent(cfg, channels, state_bytes)?, gmf_kda_conv(channels)?))
}

/// One unit's pool storage in one resident MLA layer, split by the physical
/// allocation that owns it: the 256 latent records ([`GlmNextConfig::records_bytes`], FP8 528 B each, a BMS
/// page's headers after its 64), the full index
/// cache's 256 key | gate rows (512 B each, absent when the cache is compact) and
/// the 64-entry pool-key page (132 B each). The engine allocates one request per
/// piece and MLA layer, so each piece carries its own driver granularity.
pub fn glm_flash_mla_unit_pieces(cfg: &GlmNextConfig, index: GlmfIndexCache,
    attention: cuteafd_loader_placement::placement::AttentionPlacement) -> [(&'static str, u64); 3] {
    let half = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Context { 2 } else { 1 };
    [("records", cfg.records_bytes(256) as u64 / half),
        ("pool-keys", 64 * 132 / half),
        ("index-keys", if index == GlmfIndexCache::Keys { 256 * 512 / half } else { 0 })]
}

/// The open-page segment of a GLM Flash mark over `mla` resident MLA layers: 64 BF16 latent rows
/// per layer for BMS pages (`i4m`), none for every other record.
pub fn glm_flash_bms_mark_segment(cfg: &GlmNextConfig, mla: u64) -> u64 {
    if !cfg.kv_cache.is_bms() { return 0; }
    cuteafd_core::BmsMarkSegment { layers: mla as usize, channels: cuteafd_core::KV_BMS_MLA_CHANNELS }.bytes() as u64
}

pub fn glm_flash_placed_cache_geometry_rows(
    cfg: &GlmNextConfig,
    layers: usize,
    ranks: usize,
    index: GlmfIndexCache,
    state_bytes: u64,
    decode_rows: u64,
    attention: cuteafd_loader_placement::placement::AttentionPlacement,
    first_owner: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    selected("glm5_flash", cfg.layers, layers)?;
    if first_owner >= ranks || (attention != AttentionPlacement::Heads && ranks != 2)
        || (attention == AttentionPlacement::Context && index != GlmfIndexCache::Compact) {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5_flash", what: "owned/context attention cache geometry",
        });
    }
    if ![GLMF_DECODE_ROWS, GLMF_WIDE_DECODE_ROWS].contains(&decode_rows) {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5_flash",
            what: "decode rows other than the programs' 64 or 128",
        });
    }
    if ![1, 2].contains(&ranks)
        || ![2, 4].contains(&state_bytes)
        || cfg.kv_lora_rank != 512
        || cfg.kda_head_dim != 128
        || cfg.kda_heads == 0
        || cfg.kda_heads % ranks != 0
        || cfg.heads % ranks != 0
        || cfg.index_kpool != 4
        || cfg.attention.len() != cfg.layers
    {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5_flash",
            what: "KDA/MLA record or pool geometry",
        });
    }
    let mla = cfg.attention[..layers]
        .iter()
        .filter(|&&a| a == GlmNextAttention::Mla)
        .count() as u64;
    let kda = layers as u64 - mla;
    let channels = product(
        "KDA channels",
        &[(cfg.kda_heads / ranks) as u64, cfg.kda_head_dim as u64],
    )?;
    let state = sum(
        "KDA state",
        &[gmf_kda_recurrent(cfg, channels, state_bytes)?, gmf_kda_conv(channels)?],
    )?;
    let replay = sum(
        "KDA replay",
        &[
            product(
                "KDA recurrent replay",
                &[decode_rows, (cfg.kda_heads / ranks) as u64, 3, 128, 4],
            )?,
            product("KDA beta replay", &[decode_rows, (cfg.kda_heads / ranks) as u64, 4])?,
            product("KDA conv replay", &[decode_rows, 3, channels, 2])?,
        ],
    )?;
    let compact = index == GlmfIndexCache::Compact;
    // Per unit and MLA layer: the latent records, the pool-key page and, unless compact,
    // the per-token index keys; see [`glm_flash_mla_unit_pieces`].
    let per_layer_unit: u64 = glm_flash_mla_unit_pieces(cfg, index, attention).iter()
        .map(|&(_, bytes)| bytes).sum();
    let kda_state = product("GLM Flash active KDA", &[kda, state])?;
    let ranks = (0..ranks).map(|rank| {
        let resident_mla = if attention == AttentionPlacement::Layers {
            mla / 2 + u64::from(rank == first_owner) * (mla % 2)
        } else { mla };
        let tails = if compact { product("GLM Flash index tails", &[resident_mla, GLMF_INDEX_TAIL_BYTES])? } else { 0 };
        let index_replay = if compact { product("GLM Flash index replay", &[resident_mla, decode_rows, 512])? } else { 0 };
        Ok(RankCacheGeometry {
            persistent_unit_bytes: product("GLM Flash MLA pools", &[resident_mla, per_layer_unit])?,
            pool_metadata_unit_bytes: 4,
            active_state_per_sequence_bytes: sum("GLM Flash active state", &[kda_state, tails])?,
            // A BMS launch's marks also carry each MLA layer's open-page staging rows (RFC #402 C6).
            retained_mark_bytes: sum("GLM Flash mark", &[kda_state, tails, glm_flash_bms_mark_segment(cfg, resident_mla)])?,
            speculative_replay_bytes: sum("GLM Flash replay",
                &[product("GLM Flash KDA replay", &[kda, replay])?, index_replay])?,
            fixed_state_bytes: product("GLM Flash commit tables", &[3, decode_rows, 4])?,
            context_table_bytes_per_token: 0,
        })
    }).collect::<Result<Vec<_>, CacheGeometryError>>()?;
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 256,
        placement: if ranks.len() == 1 { KvPlacement::SingleDevice } else { match attention {
            AttentionPlacement::Heads => KvPlacement::Replicated,
            AttentionPlacement::Context => KvPlacement::PartitionedContext,
            AttentionPlacement::Layers => KvPlacement::PartitionedLayers,
        } },
        ranks,
    })
}

/// GLM 5.3 Flash's KDA speculative replay records on one GPU (`ranks` 1) or on each GPU of a
/// head split: every KDA layer's 64-row record (k | decay | v and beta FP32 per row and head, the
/// q/k/v in-projection row BF16). The KDA part of the geometry's `speculative_replay_bytes` (the
/// compact index cache adds its key | gate records); what the engine places in the prefill lanes'
/// scratch with `--replay-records shared`.
pub fn glm_flash_kda_replay_bytes(cfg: &GlmNextConfig, layers: usize, ranks: usize)
    -> Result<u64, CacheGeometryError> {
    glm_flash_kda_replay_bytes_rows(cfg, layers, ranks, GLMF_DECODE_ROWS)
}

/// [`glm_flash_kda_replay_bytes`] for decode and verify steps of up to `decode_rows` rows
/// (`--decode-rows`, 64 or 128): every KDA layer's record holds that many rows, as
/// [`glm_flash_rank_cache_geometry_rows`]'s do.
pub fn glm_flash_kda_replay_bytes_rows(cfg: &GlmNextConfig, layers: usize, ranks: usize, decode_rows: u64)
    -> Result<u64, CacheGeometryError> {
    selected("glm5_flash", cfg.layers, layers)?;
    if ![GLMF_DECODE_ROWS, GLMF_WIDE_DECODE_ROWS].contains(&decode_rows) {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5_flash",
            what: "decode rows other than the programs' 64 or 128",
        });
    }
    if ![1, 2].contains(&ranks) || cfg.kda_heads % ranks != 0 || cfg.attention.len() != cfg.layers {
        return Err(CacheGeometryError::Unsupported { family: "glm5_flash", what: "KDA replay geometry" });
    }
    let kda = cfg.attention[..layers].iter().filter(|&&a| a == GlmNextAttention::Kda).count() as u64;
    let heads = (cfg.kda_heads / ranks) as u64;
    let channels = product("KDA channels", &[heads, cfg.kda_head_dim as u64])?;
    let replay = sum("KDA replay", &[
        product("KDA recurrent replay", &[decode_rows, heads, 3, 128, 4])?,
        product("KDA beta replay", &[decode_rows, heads, 4])?,
        product("KDA conv replay", &[decode_rows, 3, channels, 2])?,
    ])?;
    product("GLM Flash KDA replay", &[kda, replay])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::glm5_flash_config;
    use cuteafd_loader_placement::serving_capacity::CacheOptions;
    use serde_json::json;

    #[test]
    fn flash_kda_state_and_mla_pool_include_index_records() {
        let mut config = glm5_flash_config(45);
        config["text_config"]["layer_types"] = json!((0..45)
            .map(|i| if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let geometry = glm_flash_cache_geometry(&cfg, 45).unwrap();
        assert_eq!(geometry.logical_unit_rows, 256);
        assert_eq!(geometry.ranks[0].persistent_unit_bytes / 256, 11803);
        assert_eq!(geometry.ranks[0].retained_mark_bytes, 147619840);
        assert_eq!(
            geometry.ranks[0].active_state_per_sequence_bytes,
            geometry.ranks[0].retained_mark_bytes
        );
        let split = glm_flash_rank_cache_geometry(&cfg, 45, 2, GlmfIndexCache::Keys, 4).unwrap();
        assert_eq!(split.placement, KvPlacement::Replicated);
        assert_eq!(split.ranks[0], split.ranks[1]);
        assert_eq!(split.ranks[0].persistent_unit_bytes, geometry.ranks[0].persistent_unit_bytes);
        assert_eq!(split.ranks[0].pool_metadata_unit_bytes, geometry.ranks[0].pool_metadata_unit_bytes);
        assert_eq!(split.ranks[0].fixed_state_bytes, geometry.ranks[0].fixed_state_bytes);
        assert_eq!(split.ranks[0].retained_mark_bytes * 2, geometry.ranks[0].retained_mark_bytes);
        assert_eq!(split.ranks[0].speculative_replay_bytes * 2, geometry.ranks[0].speculative_replay_bytes);
        for ranks in [0, 3] {
            assert!(glm_flash_rank_cache_geometry(&cfg, 45, ranks, GlmfIndexCache::Keys, 4).is_err());
        }
        // A BF16 recurrent state: 34 KDA layers x (64 x 128 x 128 x 2 + the BF16 conv windows)
        // per sequence and per mark; the MLA pools and the FP32 replay records are unchanged.
        let bf16 = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Keys, 2).unwrap();
        assert_eq!(bf16.ranks[0].retained_mark_bytes, 76_316_672);
        assert_eq!(bf16.ranks[0].active_state_per_sequence_bytes, 76_316_672);
        assert_eq!(geometry.ranks[0].retained_mark_bytes - bf16.ranks[0].retained_mark_bytes, 34 * 64 * 128 * 128 * 2);
        assert_eq!(bf16.ranks[0].persistent_unit_bytes, geometry.ranks[0].persistent_unit_bytes);
        assert_eq!(bf16.ranks[0].speculative_replay_bytes, geometry.ranks[0].speculative_replay_bytes);
        assert!(glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Keys, 8).is_err());
        // Both: the BF16 state with the compact cache's 11 index tails in every slot and mark, the
        // compact units and the index key records.
        let compact = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Compact, 4).unwrap();
        let both = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Compact, 2).unwrap();
        assert_eq!(both.ranks[0].retained_mark_bytes, 76_316_672 + 11 * GLMF_INDEX_TAIL_BYTES);
        assert_eq!(both.ranks[0].active_state_per_sequence_bytes, both.ranks[0].retained_mark_bytes);
        assert_eq!((both.ranks[0].persistent_unit_bytes, both.ranks[0].speculative_replay_bytes),
            (compact.ranks[0].persistent_unit_bytes, compact.ranks[0].speculative_replay_bytes));
    }

    #[test]
    fn flash_kda_only_owner_reserves_full_state_per_pool_mark_unit() {
        use cuteafd_loader_placement::placement::AttentionPlacement::Layers;
        let cfg = GlmNextConfig::from_hf(&glm5_flash_config(2)).unwrap();
        for first in [0, 1] {
            let geometry = glm_flash_placed_cache_geometry_rows(&cfg, 2, 2,
                GlmfIndexCache::Compact, 4, 64, Layers, first).unwrap();
            let owner = &geometry.ranks[first];
            let kda_only = &geometry.ranks[1 - first];
            assert!(owner.persistent_unit_bytes > 0);
            assert_eq!(owner.glmf_pool_mark_backing_unit_bytes(true), 0);
            assert_eq!(kda_only.persistent_unit_bytes, 0);
            assert!(kda_only.retained_mark_bytes > 0);
            assert_eq!(kda_only.glmf_pool_mark_backing_unit_bytes(true), kda_only.retained_mark_bytes);
            assert_eq!(kda_only.glmf_pool_mark_backing_unit_bytes(false), 0);
            assert_eq!(owner.retained_mark_bytes - kda_only.retained_mark_bytes, GLMF_INDEX_TAIL_BYTES);
        }
    }

    #[test]
    fn flash_candidate_context_and_layers_store_each_mla_unit_once() {
        use cuteafd_loader_placement::{placement::AttentionPlacement::Context, placement::AttentionPlacement::Heads, placement::AttentionPlacement::Layers};
        let mut config = glm5_flash_config(45);
        config["text_config"]["layer_types"] = json!((0..45).map(|i|
            if i % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let single = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Compact, 4).unwrap();
        let kda = glm_flash_rank_cache_geometry(&cfg, 45, 2, GlmfIndexCache::Keys, 4).unwrap().ranks[0];
        let unit = 256 * 528 + 64 * 132;
        let placed = |mode, first| glm_flash_placed_cache_geometry_rows(&cfg, 45, 2,
            GlmfIndexCache::Compact, 4, 64, mode, first).unwrap();
        let context = placed(Context, 0);
        assert_eq!(context.placement, KvPlacement::PartitionedContext);
        assert_eq!(context.ranks[0], context.ranks[1]);
        for rank in &context.ranks {
            assert_eq!(rank.persistent_unit_bytes, 11 * unit / 2);
            assert_eq!(rank.retained_mark_bytes, kda.retained_mark_bytes + 11 * GLMF_INDEX_TAIL_BYTES);
            assert_eq!(rank.speculative_replay_bytes, kda.speculative_replay_bytes + 11 * 64 * 512);
        }
        for first in [0, 1] {
            let owned = placed(Layers, first);
            assert_eq!(owned.placement, KvPlacement::PartitionedLayers);
            assert_eq!(owned.ranks[first].persistent_unit_bytes, 6 * unit);
            assert_eq!(owned.ranks[1 - first].persistent_unit_bytes, 5 * unit);
            for (rank, mla) in [(first, 6), (1 - first, 5)] {
                assert_eq!(owned.ranks[rank].retained_mark_bytes, kda.retained_mark_bytes + mla * GLMF_INDEX_TAIL_BYTES);
                assert_eq!(owned.ranks[rank].speculative_replay_bytes, kda.speculative_replay_bytes + mla * 64 * 512);
                assert_eq!(owned.ranks[rank].pool_metadata_unit_bytes, 4);
                assert_eq!(owned.ranks[rank].fixed_state_bytes, 3 * 64 * 4);
            }
            assert_eq!(owned.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>(), single.ranks[0].retained_mark_bytes);
            assert_eq!(owned.ranks.iter().map(|r| r.speculative_replay_bytes).sum::<u64>(), single.ranks[0].speculative_replay_bytes);
            for geometry in [&context, &owned] {
                assert_eq!(geometry.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(), single.ranks[0].persistent_unit_bytes);
            }
        }
        let heads_compact = placed(Heads, 0);
        assert_eq!(heads_compact.placement, KvPlacement::Replicated);
        assert_eq!(heads_compact.ranks[0], heads_compact.ranks[1]);
        for rank in &heads_compact.ranks {
            assert_eq!(rank.persistent_unit_bytes, 11 * unit);
            assert_eq!(rank.retained_mark_bytes, kda.retained_mark_bytes + 11 * GLMF_INDEX_TAIL_BYTES);
            assert_eq!(rank.speculative_replay_bytes, kda.speculative_replay_bytes + 11 * 64 * 512);
            assert_eq!(rank.pool_metadata_unit_bytes, 4);
            assert_eq!(rank.fixed_state_bytes, 3 * 64 * 4);
        }
        for (ranks, cache, rows, mode, first) in [(1, GlmfIndexCache::Compact, 64, Context, 0),
            (2, GlmfIndexCache::Keys, 64, Context, 0), (2, GlmfIndexCache::Compact, 256, Context, 0),
            (2, GlmfIndexCache::Compact, 256, Heads, 0), (2, GlmfIndexCache::Keys, 256, Layers, 0),
            (2, GlmfIndexCache::Compact, 64, Layers, 2)] {
            assert!(glm_flash_placed_cache_geometry_rows(&cfg, 45, ranks, cache, 4, rows, mode, first).is_err());
        }
        // Track A (#436): 2-GPU Context, Heads & Layers also support DECODE_ROWS=128 (scaling replay & commit tables).
        let ctx128 = glm_flash_placed_cache_geometry_rows(&cfg, 45, 2, GlmfIndexCache::Compact, 4, 128, Context, 0).unwrap();
        assert_eq!(ctx128.ranks[0].fixed_state_bytes, 3 * 128 * 4);
        assert_eq!(ctx128.ranks[0].speculative_replay_bytes, 2 * context.ranks[0].speculative_replay_bytes);
        let heads128 = glm_flash_placed_cache_geometry_rows(&cfg, 45, 2, GlmfIndexCache::Compact, 4, 128, Heads, 0).unwrap();
        assert_eq!(heads128.placement, KvPlacement::Replicated);
        assert_eq!(heads128.ranks[0], heads128.ranks[1]);
        assert_eq!(heads128.ranks[0].persistent_unit_bytes, heads_compact.ranks[0].persistent_unit_bytes);
        assert_eq!(heads128.ranks[0].fixed_state_bytes, 3 * 128 * 4);
        assert_eq!(heads128.ranks[0].speculative_replay_bytes, 2 * heads_compact.ranks[0].speculative_replay_bytes);
        let layers128 = glm_flash_placed_cache_geometry_rows(&cfg, 45, 2, GlmfIndexCache::Keys, 4, 128, Layers, 0).unwrap();
        assert_eq!(layers128.ranks[0].fixed_state_bytes, 3 * 128 * 4);
        let keys = glm_flash_placed_cache_geometry_rows(&cfg, 45, 2, GlmfIndexCache::Keys, 4, 64, Layers, 1).unwrap();
        let full = glm_flash_cache_geometry(&cfg, 45).unwrap();
        assert_eq!(keys.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(), full.ranks[0].persistent_unit_bytes);
    }

    /// The KDA records alone: every geometry's replay bytes less the compact index's key | gate
    /// records (34 KDA layers x 9,453,568 B on one GPU, half each under a head split).
    #[test]
    fn flash_kda_replay_bytes_are_the_geometry_s_kda_records() {
        // GLM 5.3 Flash's layout: every fourth layer MLA (11), the other 34 KDA.
        let mut config = glm5_flash_config(45);
        config["text_config"]["layer_types"] = json!((0..45)
            .map(|i| if i % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" })
            .collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        for (ranks, bytes) in [(1, 321_421_312u64), (2, 160_710_656)] {
            assert_eq!(glm_flash_kda_replay_bytes(&cfg, 45, ranks).unwrap(), bytes);
            let caches: &[(GlmfIndexCache, u64)] = &[(GlmfIndexCache::Keys, 0), (GlmfIndexCache::Compact, 11 * 64 * 512)];
            for &(index, records) in caches {
                for state_bytes in [4, 2] {
                    let geometry = glm_flash_rank_cache_geometry(&cfg, 45, ranks, index, state_bytes).unwrap();
                    assert_eq!(geometry.ranks[0].speculative_replay_bytes, bytes + records);
                }
            }
        }
        assert!(glm_flash_kda_replay_bytes(&cfg, 45, 3).is_err());
    }

    #[test]
    fn flash_compact_index_cache_drops_token_keys_and_carries_tails() {
        let mut config = glm5_flash_config(45);
        config["text_config"]["layer_types"] = json!((0..45)
            .map(|i| if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let keys = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Keys, 4).unwrap();
        assert_eq!(keys, glm_flash_cache_geometry(&cfg, 45).unwrap());
        let compact = glm_flash_rank_cache_geometry(&cfg, 45, 1, GlmfIndexCache::Compact, 4).unwrap();
        let (k, c) = (&keys.ranks[0], &compact.ranks[0]);
        // 11 MLA layers x (256 x 528 + 64 x 132) per 256-token unit.
        assert_eq!(c.persistent_unit_bytes, 1_579_776);
        assert_eq!(k.persistent_unit_bytes - c.persistent_unit_bytes, 11 * 256 * 512);
        // The admission rate: units and their 4-byte pool-page entry, rounded up per token.
        assert_eq!((c.persistent_unit_bytes + c.pool_metadata_unit_bytes).div_ceil(256), 6_172);
        assert_eq!((k.persistent_unit_bytes + k.pool_metadata_unit_bytes).div_ceil(256), 11_804);
        // Tails ride with the sequence's state and its marks; the speculative record per layer.
        assert_eq!(c.active_state_per_sequence_bytes - k.active_state_per_sequence_bytes, 11 * 1_552);
        assert_eq!(c.retained_mark_bytes - k.retained_mark_bytes, 11 * 1_552);
        assert_eq!(c.speculative_replay_bytes - k.speculative_replay_bytes, 11 * 64 * 512);
        assert_eq!(c.fixed_state_bytes, k.fixed_state_bytes);
        // Two-GPU head split with compact index cache: drops per-token index keys on BOTH ranks
        // (47.72% KV unit reduction: 3,021,568 -> 1,579,776 B/unit = 11,804 -> 6,172 B/tok) while
        // replicating the 11 compact index tails and replay records beside each rank's half of KDA.
        let split_keys = glm_flash_rank_cache_geometry(&cfg, 45, 2, GlmfIndexCache::Keys, 4).unwrap();
        let split_compact = glm_flash_rank_cache_geometry(&cfg, 45, 2, GlmfIndexCache::Compact, 4).unwrap();
        assert_eq!(split_compact.placement, KvPlacement::Replicated);
        assert_eq!(split_compact.ranks[0], split_compact.ranks[1]);
        let (sk, sc) = (&split_keys.ranks[0], &split_compact.ranks[0]);
        assert_eq!(sc.persistent_unit_bytes, 1_579_776);
        assert_eq!(sk.persistent_unit_bytes, 3_021_568);
        assert_eq!(sk.persistent_unit_bytes - sc.persistent_unit_bytes, 11 * 256 * 512);
        // 47.72% (~48%) reduction per GPU; at 2M tokens (8,192 units), saves 11.00 GiB/GPU
        // (23.05 -> 12.05 GiB/GPU total; +17.03 -> +6.03 GiB/GPU over Context, +1.51 GiB/GPU @ 512K).
        let saved_pct = (sk.persistent_unit_bytes - sc.persistent_unit_bytes) as f64 / sk.persistent_unit_bytes as f64;
        assert!((0.47..=0.48).contains(&saved_pct), "unexpected compact KV reduction: {saved_pct:.4}");
        let units_2m = (2u64 << 20) / 256;
        assert_eq!(sk.persistent_unit_bytes * units_2m - sc.persistent_unit_bytes * units_2m, 11_811_160_064);
        assert_eq!(sc.active_state_per_sequence_bytes - sk.active_state_per_sequence_bytes, 11 * 1_552);
        assert_eq!(sc.retained_mark_bytes - sk.retained_mark_bytes, 11 * 1_552);
        assert_eq!(sc.speculative_replay_bytes - sk.speculative_replay_bytes, 11 * 64 * 512);
        assert_eq!(sc.fixed_state_bytes, sk.fixed_state_bytes);
        // Logical mark budget still counts the replicated compact tails once.
        assert_eq!(glm_flash_budget_mark_bytes(&cfg, 45, GlmfIndexCache::Compact, 4).unwrap(),
            c.retained_mark_bytes);
        assert!(glm_flash_rank_cache_geometry(&cfg, 45, 3, GlmfIndexCache::Compact, 4).is_err());
    }

    /// `--decode-rows 128`: every KDA layer's replay record (9,453,568 B at 64 rows over 64 heads),
    /// the compact index cache's key | gate records and the commit tables double; units, state and
    /// marks do not move. 64 rows is the default geometry exactly.
    #[test]
    fn flash_wide_decode_rows_double_the_replay_records() {
        let mut config = glm5_flash_config(45);
        config["text_config"]["layer_types"] = json!((0..45)
            .map(|i| if i % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" })
            .collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        for (index, state) in [(GlmfIndexCache::Keys, 4), (GlmfIndexCache::Compact, 4), (GlmfIndexCache::Keys, 2)] {
            let narrow = glm_flash_rank_cache_geometry(&cfg, 45, 1, index, state).unwrap();
            assert_eq!(glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, index, state, GLMF_DECODE_ROWS).unwrap(), narrow);
            let wide = glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, index, state, GLMF_WIDE_DECODE_ROWS).unwrap();
            let (n, w) = (&narrow.ranks[0], &wide.ranks[0]);
            assert_eq!((w.persistent_unit_bytes, w.pool_metadata_unit_bytes, w.active_state_per_sequence_bytes,
                w.retained_mark_bytes), (n.persistent_unit_bytes, n.pool_metadata_unit_bytes,
                n.active_state_per_sequence_bytes, n.retained_mark_bytes));
            let index_records = if index == GlmfIndexCache::Compact { 11 * 64 * 512 } else { 0 };
            assert_eq!(n.speculative_replay_bytes, 34 * 9_453_568 + index_records);
            assert_eq!(w.speculative_replay_bytes, 2 * n.speculative_replay_bytes);
            assert_eq!((n.fixed_state_bytes, w.fixed_state_bytes), (3 * 64 * 4, 3 * 128 * 4));
        }
        // The 5090 arithmetic: +321,421,312 B of KDA records, +360,448 B of compact index records, +768 B
        // of commit tables.
        let keys = |rows| glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, GlmfIndexCache::Keys, 4, rows).unwrap();
        let compact = |rows| glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, GlmfIndexCache::Compact, 4, rows).unwrap();
        assert_eq!(keys(128).ranks[0].speculative_replay_bytes - keys(64).ranks[0].speculative_replay_bytes, 321_421_312);
        assert_eq!(compact(128).ranks[0].speculative_replay_bytes - compact(64).ranks[0].speculative_replay_bytes,
            321_421_312 + 360_448);
        assert_eq!(keys(128).ranks[0].fixed_state_bytes - keys(64).ranks[0].fixed_state_bytes, 768);
        // The KDA records alone (what `--replay-records shared` places in the prefill scratch) hold the
        // same rows: the geometry's records less the compact index's, 34 x 18,907,136 B at 128 rows.
        for (rows, bytes) in [(GLMF_DECODE_ROWS, 321_421_312u64), (GLMF_WIDE_DECODE_ROWS, 642_842_624)] {
            assert_eq!(glm_flash_kda_replay_bytes_rows(&cfg, 45, 1, rows).unwrap(), bytes);
            assert_eq!(keys(rows).ranks[0].speculative_replay_bytes, bytes);
            assert_eq!(compact(rows).ranks[0].speculative_replay_bytes, bytes + 11 * rows * 512);
        }
        assert_eq!(glm_flash_kda_replay_bytes(&cfg, 45, 1).unwrap(),
            glm_flash_kda_replay_bytes_rows(&cfg, 45, 1, GLMF_DECODE_ROWS).unwrap());
        // Only the programs' row counts.
        for rows in [0, 32, 65, 127, 256] {
            assert!(glm_flash_rank_cache_geometry_rows(&cfg, 45, 1, GlmfIndexCache::Keys, 4, rows).is_err(), "{rows}");
            assert!(glm_flash_kda_replay_bytes_rows(&cfg, 45, 1, rows).is_err(), "{rows}");
        }
        // The family model passes the option through.
        let wide = CacheOptions { decode_rows: GLMF_WIDE_DECODE_ROWS, ..Default::default() };
        assert_eq!(CacheOptions::default().decode_rows, GLMF_DECODE_ROWS);
        assert_eq!(wide.decode_rows, 128);
    }

}
