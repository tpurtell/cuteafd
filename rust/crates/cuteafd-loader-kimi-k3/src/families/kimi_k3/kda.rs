//! Kimi K3 tensor names onto the shared KDA packer's roles (`cuteafd_loader_placement::kda`).
use cuteafd_core::DType;

use super::config::{KimiAttention, KimiK3Config};
use cuteafd_loader_placement::{kda::KdaError, kda::KdaGeometry, kda::KdaOperand, kda::KdaOutputGate, kda::KdaRole, kda::KdaTensor};

/// The shared KDA geometry of a Kimi K3 checkpoint: full-rank output gate,
/// F32 `o_norm` as shipped.
pub fn geometry(cfg: &KimiK3Config) -> KdaGeometry {
    KdaGeometry { hidden: cfg.hidden, heads: cfg.kda_heads, head_dim: cfg.kda_head_dim, conv_kernel: cfg.kda_conv,
        output_gate: KdaOutputGate::FullRank, o_norm_dtype: DType::F32 }
}

/// Exact physical host snapshot segments: both KDA shards and every resident
/// MLA copy. Head-split MLA keeps two copies, so neither may be deduplicated.
pub fn cache_geometry(cfg: &KimiK3Config, mla_layers: [usize; 2], cache_format: cuteafd_core::MlaKvLayout)
    -> Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
    cache_geometry_for_ranks(cfg, &mla_layers, cache_format, false)
}

/// Common logical host-prefix page geometry. For context split, each rank
/// has every MLA layer but owns alternating complete 64-row pages. Charge
/// half a logical unit to each rank, not two physical copies. KDA marks
/// remain the sum of both rank-local recurrent-state shards.
pub fn cache_geometry_for_ranks(cfg: &KimiK3Config, mla_layers: &[usize],
    cache_format: cuteafd_core::MlaKvLayout, context_split: bool)
    -> Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
    use cuteafd_loader_placement::{serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
    if !matches!(mla_layers.len(), 1 | 2) || cfg.kda_heads != 96 || cfg.kda_head_dim != 128 || cfg.kda_conv != 4
        || cfg.layers != cfg.attention.len() || cfg.mla_record_values() != 576
        || mla_layers.iter().any(|&n| n > cfg.mla_layers())
        || (context_split && (mla_layers.len() != 2 || mla_layers.iter().any(|&n| n != cfg.mla_layers()))) {
        return Err(CacheGeometryError::Unsupported { family: "kimi_k3", what: "native single/dual-rank cache geometry" });
    }
    let mark = (cfg.kda_state_bytes() + cfg.kda_conv_bytes()) / mla_layers.len() as u64 * cfg.kda_layers() as u64;
    let divisor = if context_split { 2 } else { 1 };
    let ranks = mla_layers.iter().map(|&layers| {
        let stage = if cache_format.is_bms() {
            cuteafd_core::BmsMarkSegment { layers, channels: cuteafd_core::KV_BMS_MLA_CHANNELS }
                .checked_bytes().ok_or(CacheGeometryError::Overflow("Kimi BMS open-page segment"))? as u64
        } else { 0 };
        let state = mark.checked_add(stage).ok_or(CacheGeometryError::Overflow("Kimi BMS mark"))?;
        Ok(RankCacheGeometry {
            persistent_unit_bytes: layers as u64 * (cache_format.page_bytes(64, 64)
                + 64 * cfg.dsa.map_or(0, |index| index.head_dim + 4)) as u64 / divisor,
            active_state_per_sequence_bytes: state, retained_mark_bytes: state, ..Default::default()
        })
    }).collect::<Result<Vec<_>, CacheGeometryError>>()?;
    Ok(FamilyCacheGeometry { logical_unit_rows: 64,
        placement: if context_split { KvPlacement::PartitionedContext } else { KvPlacement::PartitionedLayers }, ranks })
}

/// The checkpoint tensor holding `role` of KDA layer `layer` (0-based), or
/// `None` for roles Kimi K3 does not ship (the low-rank output gate).
pub fn tensor_name(layer: usize, role: KdaRole) -> Option<String> {
    let leaf = match role {
        KdaRole::Q => "q_proj.weight", KdaRole::K => "k_proj.weight", KdaRole::V => "v_proj.weight",
        KdaRole::Fa => "f_a_proj.weight", KdaRole::Fb => "f_b_proj.weight", KdaRole::G => "g_proj.weight",
        KdaRole::Beta => "b_proj.weight", KdaRole::ConvQ => "q_conv1d.weight", KdaRole::ConvK => "k_conv1d.weight",
        KdaRole::ConvV => "v_conv1d.weight", KdaRole::ALog => "A_log", KdaRole::DtBias => "dt_bias",
        KdaRole::ONorm => "o_norm.weight", KdaRole::O => "o_proj.weight",
        KdaRole::Ga | KdaRole::Gb => return None,
    };
    Some(format!("language_model.model.layers.{layer}.self_attn.{leaf}"))
}

/// Pack one KDA layer's `operand` for `ranks` coordinator GPUs. `read` returns
/// a checkpoint tensor's dtype, shape and bytes by name.
pub fn pack(cfg: &KimiK3Config, layer: usize, operand: KdaOperand, ranks: usize,
    mut read: impl FnMut(&str) -> anyhow::Result<KdaTensor>) -> Result<Vec<KdaTensor>, KdaError> {
    if cfg.attention.get(layer) != Some(&KimiAttention::Kda) {
        return Err(KdaError::Source(format!("Kimi K3 layer {layer} is not a KDA layer")));
    }
    geometry(cfg).pack(operand, ranks, |role| {
        let name = tensor_name(layer, role)
            .ok_or_else(|| KdaError::Source(format!("Kimi K3 ships no {role:?} (full-rank output gate)")))?;
        read(&name).map_err(|error| KdaError::Source(format!("{name}: {error:#}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::kimi_k3::config::tests::release_config, families::kimi_k3::config::tests::k31_config};

    #[test]
    fn single_owner_cache_contains_full_state_and_each_mla_layer_once() {
        let cfg = KimiK3Config::from_hf(&release_config()).unwrap();
        for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            let single = cache_geometry_for_ranks(&cfg, &[cfg.mla_layers()], format, false).unwrap();
            let pair = cache_geometry(&cfg, [12, 12], format).unwrap();
            assert_eq!(single.ranks.len(), 1);
            assert_eq!(single.ranks[0].retained_mark_bytes,
                pair.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>());
            assert_eq!(single.ranks[0].persistent_unit_bytes,
                pair.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>());
            assert!(cache_geometry_for_ranks(&cfg, &[], format, false).is_err());
            assert!(cache_geometry_for_ranks(&cfg, &[0, 0, 0], format, false).is_err());
        }
    }

    #[test]
    fn context_prefix_charges_one_parity_owned_page_and_both_kda_marks() {
        use cuteafd_loader_placement::serving_capacity::KvPlacement;
        for source in [release_config(), k31_config()] {
            let cfg = KimiK3Config::from_hf(&source).unwrap();
            let layers = cfg.mla_layers();
            for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
                let one = cache_geometry_for_ranks(&cfg, &[layers], format, false).unwrap();
                let context = cache_geometry_for_ranks(&cfg, &[layers, layers], format, true).unwrap();
                let heads = cache_geometry_for_ranks(&cfg, &[layers, layers], format, false).unwrap();
                let page = layers as u64 * 64 * (format.record_bytes()
                    + cfg.dsa.map_or(0, |index| index.head_dim + 4)) as u64;
                assert_eq!(context.placement, KvPlacement::PartitionedContext);
                assert_eq!(context.logical_unit_rows, 64);
                assert_eq!(context.ranks[0], context.ranks[1]);
                assert_eq!(context.ranks[0].persistent_unit_bytes, page / 2);
                assert_eq!(context.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>(), page);
                assert_eq!(one.ranks[0].persistent_unit_bytes, page);
                assert_eq!(heads.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>(), 2 * page);
                assert_eq!(context.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>(),
                    one.ranks[0].retained_mark_bytes);
                assert!(cache_geometry_for_ranks(&cfg, &[layers], format, true).is_err());
                assert!(cache_geometry_for_ranks(&cfg, &[layers, layers - 1], format, true).is_err());
            }
        }
    }

    #[test]
    fn bms_persistent_pages_include_headers_without_changing_dsa_index_bytes() {
        use cuteafd_core::MlaKvLayout;
        for source in [release_config(), k31_config()] {
            let cfg = KimiK3Config::from_hf(&source).unwrap();
            let layers = cfg.mla_layers();
            for (format, page_bytes) in [(MlaKvLayout::I4m, 27_712), (MlaKvLayout::I4mRopeI8, 23_616)] {
                let page = layers as u64 * (page_bytes
                    + 64 * cfg.dsa.map_or(0, |index| index.head_dim + 4)) as u64;
                let one = cache_geometry_for_ranks(&cfg, &[layers], format, false).unwrap();
                let context = cache_geometry_for_ranks(&cfg, &[layers, layers], format, true).unwrap();
                assert_eq!(one.ranks[0].persistent_unit_bytes, page);
                assert_eq!(context.ranks[0].persistent_unit_bytes, page / 2);
                assert_eq!(context.ranks[1].persistent_unit_bytes, page / 2);
                let k1 = cache_geometry_for_ranks(&cfg, &[layers, layers], MlaKvLayout::Fp8, true).unwrap();
                let mark = (layers * 65536) as u64;
                let budget = crate::placement::families::kimi::prefix_budget_geometry(&cfg, 2,
                    cuteafd_loader_placement::placement::AttentionPlacement::Context, format, None).unwrap();
                let plain = k1.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>();
                assert_eq!(budget.mark_bytes, plain + 2 * mark);
                assert_eq!(cuteafd_core::prefix::mark_slots_with_host(1, 20, budget.mark_bytes, 2 * plain, false), 1);
                for rank in 0..2 {
                    assert_eq!(context.ranks[rank].retained_mark_bytes, k1.ranks[rank].retained_mark_bytes + mark);
                    assert_eq!(context.ranks[rank].active_state_per_sequence_bytes, k1.ranks[rank].active_state_per_sequence_bytes + mark);
                }
            }
        }
    }

    #[test]
    fn release_layer_packs_from_kimi_names_with_native_dtypes() {
        let cfg = KimiK3Config::from_hf(&release_config()).unwrap();
        let (h, d) = (cfg.hidden, cfg.kda_heads * cfg.kda_head_dim);
        let read = |name: &str| -> anyhow::Result<KdaTensor> {
            let leaf = name.rsplit_once("self_attn.").unwrap().1;
            let (dtype, shape): (DType, Vec<usize>) = match leaf {
                "q_proj.weight" | "k_proj.weight" | "v_proj.weight" | "g_proj.weight" => (DType::Bf16, vec![d, h]),
                "f_a_proj.weight" => (DType::Bf16, vec![128, h]),
                "f_b_proj.weight" => (DType::Bf16, vec![d, 128]),
                "b_proj.weight" => (DType::Bf16, vec![96, h]),
                "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => (DType::F32, vec![d, 1, 4]),
                "A_log" => (DType::F32, vec![128]),
                "dt_bias" => (DType::F32, vec![d]),
                "o_norm.weight" => (DType::F32, vec![128]),
                "o_proj.weight" => (DType::Bf16, vec![h, d]),
                other => anyhow::bail!("unexpected {other}"),
            };
            let element = if dtype == DType::F32 { 4 } else { 2 };
            let count: usize = shape.iter().product();
            let mut bytes = vec![0u8; count * element];
            if leaf == "A_log" {
                for (i, chunk) in bytes.chunks_exact_mut(4).take(96).enumerate() { chunk.copy_from_slice(&(i as f32 + 1.0).to_le_bytes()); }
            }
            Ok(KdaTensor { dtype, shape, bytes })
        };
        // Layer 0 is KDA; layer 3 (1-based 4) is MLA.
        let w_in = pack(&cfg, 0, KdaOperand::WIn, 2, read).unwrap();
        assert_eq!(w_in[0].shape, vec![3 * 6144 + 128 + 6144 + 48, h]);
        let a_log = pack(&cfg, 0, KdaOperand::ALog, 2, read).unwrap();
        assert_eq!(a_log[1].bytes[..4], 49.0f32.to_le_bytes());
        let o_norm = pack(&cfg, 0, KdaOperand::ONorm, 2, read).unwrap();
        assert_eq!(o_norm[0].dtype, DType::F32);
        assert!(pack(&cfg, 3, KdaOperand::WIn, 2, read).unwrap_err().to_string().contains("not a KDA layer"));
    }
}
