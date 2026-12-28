//! Canonical family cache storage geometry, before any CUDA allocation.
//! These costs cover persistent records/state, not the model's weights,
//! lane workspaces, graphs, transport or external drafter reservations.
use crate::family_options::{ErgoKvFormats, ErnieKvFormats, Hy4FlashKvFormats, Lfm3KvFormats, MimoKvFormats, MuseKvFormats, Step5KvFormats, HY4_FLASH_DEFAULT_KV, STEP5_DEFAULT_KV};
use cuteafd_core::GqaRowServingLayout;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod spark_memory;
pub mod spark_intake;
pub mod spark_waves;
pub mod prefill_waves;
pub mod step_layout;
pub mod owner_tp2;
pub use owner_tp2::OwnerTp2Rows;
pub mod fp8moe_workspace;
pub use fp8moe_workspace::fp8moe_tp2_workspace;
pub mod weight_storage;
pub use weight_storage::{fp8_expert_regions, PackedWeightRegions, WeightArenaLayout, WeightArenaView};

/// Stable physical owner ID for one independently retired expert selection.
/// Both admission planners and runtime loaders pass the same ordered final views.
pub fn expert_weight_arena_id(format: &str, device: i32,
    regions: &[(String, usize)]) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    anyhow::ensure!(!format.is_empty() && device >= 0, "invalid expert arena identity");
    let selection = format!("{:x}", Sha256::digest(serde_json::to_vec(regions)?));
    Ok(format!("experts.{format}.gpu.{device}.{selection}"))
}

#[cfg(test)]
mod expert_weight_arena_id_tests {
    use super::*;

    #[test]
    fn planner_runtime_ids_match_tp1_tp2_and_independent_draft() -> anyhow::Result<()> {
        for device in 0..2 {
            for shard in ["BackboneFull", "BackboneTp2"] {
                let target = vec![(format!("{shard}.layer.3.0"), 4097),
                    (format!("{shard}.layer.7.0"), 8193)];
                let draft = vec![("Dspark.stage.0.0".into(), 2049)];
                let planner = expert_weight_arena_id("exl3", device, &target)?;
                let runtime = WeightArenaLayout::new(
                    expert_weight_arena_id("exl3", device, &target)?, target.clone())?;
                assert_eq!(planner, runtime.id());
                assert_ne!(planner, expert_weight_arena_id("exl3", device, &draft)?);
                assert_ne!(planner, expert_weight_arena_id("exl3", 1 - device, &target)?);
                let combined = target.into_iter().chain(draft).collect::<Vec<_>>();
                assert_ne!(planner, expert_weight_arena_id("exl3", device, &combined)?);
            }
        }
        Ok(())
    }
}

pub mod peer_storage;
pub use peer_storage::{
    drop_peer_push_fault_armed, peer_graph_host_hooks, peer_wait_diagnostics, PackedRoutes, PeerStorageLayout,
    DROP_PEER_PUSH_FAULT, PEER_WAIT_DIAGNOSTIC,
};
pub use spark_intake::{prefill_return_bytes, prefill_return_bytes_with_format,
    prefill_return_requests_with_format, spark_intake_bytes, spark_intake_requests, PrefillShape};
pub mod exl3_workspace;
pub use exl3_workspace::{
    exl3_buffer_align_64k, exl3_rtx_output_bytes, exl3_workspace_bytes,
    exl3_workspace_bytes_from_refs, exl3_workspace_bytes_from_refs_with_align,
    exl3_workspace_bytes_with_align, ErgoPartialOwners, Exl3Epilogue, Exl3WorkspaceAlign,
    Exl3WorkspaceBinding, Exl3WorkspaceLayout, Exl3WorkspaceOwner,
};
pub mod decode_graph_buckets;
pub mod decode_graph_key;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPlacement {
    SingleDevice,
    Replicated,
    PartitionedHeads,
    PartitionedLayers,
    PartitionedContext,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankCacheGeometry {
    /// Record and index storage of one logical allocation unit on this rank.
    /// Pool-sized tables and workspaces are separate reservations.
    pub persistent_unit_bytes: u64,
    /// Shared unit-index metadata, excluding per-workspace page tables.
    pub pool_metadata_unit_bytes: u64,
    pub active_state_per_sequence_bytes: u64,
    pub retained_mark_bytes: u64,
    pub speculative_replay_bytes: u64,
    pub fixed_state_bytes: u64,
    pub context_table_bytes_per_token: u64,
}

impl RankCacheGeometry {
    /// A KDA-only owner has no MLA pages in which to retain recurrent marks.
    /// Pool marks reserve its full state beside each logical allocation unit.
    pub fn glmf_pool_mark_backing_unit_bytes(&self, pool_marks: bool) -> u64 {
        if pool_marks && self.persistent_unit_bytes == 0 { self.retained_mark_bytes } else { 0 }
    }
}

/// GLM 5.3 Flash's DSA index cache layout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmfIndexCache {
    /// Every token's BF16 key | gate row (512 B per MLA layer) beside its latent record.
    #[default]
    Keys,
    /// The pooled keys alone, plus per sequence and MLA layer a tail of at most three BF16
    /// key | gate rows (`GLMF_INDEX_TAIL_BYTES`) and a speculative record of the decode rows.
    Compact,
}

/// One sequence's compact index tail in one layer: an i32 row count, 12 zero bytes and the at most
/// three index rows of `row_bytes` of its open four-token block.
pub const fn index_tail_bytes(row_bytes: u64) -> u64 { 16 + 3 * row_bytes }

/// GLM Flash's tail: BF16 key | gate rows of 512 B.
pub const GLMF_INDEX_TAIL_BYTES: u64 = index_tail_bytes(512);

/// Units GLM 5.3 Flash keeps out of every allocation when its prefix marks live in pool units
/// (`--prefix-marks pool`), beside the pool the admission sizes: unit 0, whose first MLA
/// record (slot 0) the decode sparse MLA reads for every masked candidate and weights by zero.
/// A mark there would put arbitrary bytes in it, and 0 x NaN is NaN; reserved, it stays zero.
pub const GLMF_POOL_MARK_RESERVED_UNITS: u64 = 1;

#[derive(Debug, Clone, Copy)]
pub struct CacheOptions {
    /// Selected physical attention layout where a family supports multiple owners.
    pub attention_placement: Option<crate::placement::AttentionPlacement>,
    pub coordinator_ranks: usize,
    pub native_mtp_layers: usize,
    pub mimo_kv: MimoKvFormats,
    pub minimax_kv: cuteafd_ffi::minimax_m3::KvLayout,
    pub dense_qwen_kv: cuteafd_core::GqaRowServingLayout,
    pub qwen_kv: GqaRowServingLayout,
    pub step5_kv: Step5KvFormats,
    pub lfm3_kv: Lfm3KvFormats,
    pub nemochonk_kv: crate::family_options::NemoChonkKvFormats,
    pub muse_kv: MuseKvFormats,
    pub glimmer_kv: MuseKvFormats,
    pub ergo_kv: ErgoKvFormats,
    pub mla_kv: cuteafd_core::MlaKvLayout,
    /// ERNIE MLA-DSA record; independent of other MLA families (default i8).
    pub ernie_mla_kv: cuteafd_core::MlaKvLayout,
    /// Hy4-flash DSA and SWA-512 ring records (`MLA_KV_CACHE` and `SWA_KV_CACHE`, default `i8`/`i8`).
    pub hy4_flash_kv: Hy4FlashKvFormats,
    /// One staged prefill unit (one wave's rows): the largest step a shared
    /// prefill kernel reads at once. Rings sized by the whole multi-wave span
    /// are oversized ([`cuteafd_core::prefix::swa_ring`]).
    pub prefill_rows: u64,
    /// The whole admitted prefill span (`waves * prefill_rows`), for state a
    /// step publishes for later steps to read (Step-5's target hidden history).
    /// Zero means "no wider than one unit".
    pub prefill_span_rows: u64,
    /// GLM 5.3 Flash's DSA index cache.
    pub glmf_index: GlmfIndexCache,
    /// Retain the rounding mode until the family validates its KDA kernels.
    pub kda_state: crate::family_options::KdaStateStorage,
    /// Per-lane verify/decode rows (`DECODE_ROWS` / `--decode-rows`, default 64).
    pub decode_rows: u64,
}

impl Default for CacheOptions {
    fn default() -> Self {
        Self {
            attention_placement: None,
            coordinator_ranks: 1,
            native_mtp_layers: 0,
            mimo_kv: MimoKvFormats::default(),
            minimax_kv: cuteafd_ffi::minimax_m3::KvLayout::Fp8,
            dense_qwen_kv: cuteafd_core::GqaRowServingLayout::I8,
            qwen_kv: GqaRowServingLayout::Fp8,
            step5_kv: STEP5_DEFAULT_KV.into(),
            lfm3_kv: Default::default(),
            nemochonk_kv: Default::default(),
            muse_kv: MuseKvFormats::DEFAULT,
            glimmer_kv: crate::family_options::GLIMMER_DEFAULT_KV,
            ergo_kv: ErgoKvFormats::DEFAULT,
            mla_kv: cuteafd_core::MlaKvLayout::Fp8,
            ernie_mla_kv: ErnieKvFormats::DEFAULT.mla,
            hy4_flash_kv: HY4_FLASH_DEFAULT_KV,
            prefill_rows: 4096,
            prefill_span_rows: 0,
            glmf_index: GlmfIndexCache::Keys,
            kda_state: Default::default(),
            decode_rows: 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyCacheGeometry {
    pub logical_unit_rows: u64,
    pub placement: KvPlacement,
    /// Logical coordinator ranks; runtime maps these to physical GPU ids.
    pub ranks: Vec<RankCacheGeometry>,
}

impl FamilyCacheGeometry {
    /// How the ranks split the records a prefix snapshot copies ([`cuteafd_core::PrefixIdentity`]).
    pub fn kv_split(&self) -> cuteafd_core::KvSplit {
        use cuteafd_core::KvSplit;
        let ranks = self.ranks.len();
        match self.placement {
            _ if ranks <= 1 => KvSplit::Whole,
            KvPlacement::SingleDevice => KvSplit::Whole,
            KvPlacement::Replicated => KvSplit::Replicated { ranks },
            KvPlacement::PartitionedHeads => KvSplit::Heads { ranks },
            KvPlacement::PartitionedLayers => KvSplit::Layers { ranks },
            KvPlacement::PartitionedContext => KvSplit::Tokens { ranks },
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CacheGeometryError {
    #[error("checkpoint max_position_embeddings must be a positive integer")]
    InvalidContext,
    #[error("cache geometry arithmetic overflows: {0}")]
    Overflow(&'static str),
    #[error("GLM decode rows must be between 1 and 64, got {0}")]
    InvalidGlmDecodeRows(usize),
    #[error("MiMo DECODE_ROWS must be between 1 and 128 (the widest mimo*_m128 decode programs; no m256 export), got {0}")]
    InvalidMimoDecodeRows(usize),
    #[error("resident tensor {name}: {what}")]
    ResidentTensor { name: String, what: String },
    #[error("{family} cache geometry unsupported: {what}")]
    Unsupported {
        family: &'static str,
        what: &'static str,
    },
    #[error("graph reserve: {0}")]
    GraphReserve(#[source] crate::placement::graph_reserve::Error),
    #[error("dma-buf alignment failed for {0}: {1}")]
    Dmabuf(&'static str, #[source] cuteafd_core::remote_arena::DmabufAlignmentError),
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PoolContextError {
    #[error("explicit context {context} > admitted pool supports {pool}; set POOL_TOKENS/MAX_CONTEXT_TOKENS to change")]
    Explicit { context: usize, pool: usize },
    #[error("admitted pool {pool} cannot hold one request")]
    TooSmall { pool: usize },
}

/// Resolve the serving extent before sizing pool-dependent startup inventories.
pub fn pool_context(context: crate::placement::planner::Context, pool: usize) -> Result<usize, PoolContextError> {
    if pool == 0 { return Err(PoolContextError::TooSmall { pool }); }
    if context.required() > pool as u64 {
        return Err(PoolContextError::Explicit { context: context.required() as usize, pool });
    }
    Ok(context.served(pool as u64) as usize)
}

/// Shared scalar/WMMA draft-attention arena. WMMA capacity partitions are
/// sized for one sequence; the scalar floor admits 128-key chunks for up to
/// 16 queries and 1024 resident keys, including the new block. Dim64 retains
/// the original 32-row scalar stride; dim128 uses a compact 16-row stride.
#[allow(clippy::too_many_arguments)]
pub fn draft_attention_workspace_bytes(sequences: u64, kv_heads: u64, slices: u64,
    max_keys: u64, head_dim: u64, sms: u64) -> Result<u64, CacheGeometryError> {
    if [sequences, kv_heads, slices, max_keys, sms].contains(&0)
        || !matches!(head_dim, 64 | 128) {
        return Err(CacheGeometryError::Unsupported {
            family: "draft attention", what: "invalid arena geometry",
        });
    }
    let overflow = || CacheGeometryError::Overflow("draft attention workspace");
    let base = kv_heads.checked_mul(slices).ok_or_else(overflow)?;
    let partitions = max_keys.div_ceil(32).min(sms.checked_mul(2).ok_or_else(overflow)?.div_ceil(base));
    let wmma_rows = slices.checked_mul(partitions).and_then(|n| n.checked_mul(32))
        .ok_or_else(overflow)?;
    let scalar_stride = if head_dim == 64 { 32 } else { 16 };
    let scalar_rows = max_keys.min(1024 + 16).div_ceil(128) * scalar_stride;
    [kv_heads, wmma_rows.max(scalar_rows), head_dim + 2, 4].into_iter()
        .try_fold(sequences, |bytes, n| bytes.checked_mul(n).ok_or_else(overflow))
}



#[cfg(test)]
mod draft_attention_tests {
    use super::*;

    #[test]
    fn capacity_covers_every_sm_sized_smaller_launch() {
        for sms in [170u64, 188, 48] {
            for (heads, slices, dim) in [(8u64, 2u64, 128u64), (8, 4, 128), (64, 1, 64)] {
                for keys in [8u64, 31, 32, 33, 1024, 1032, 1040, 1041, 2056] {
                    let arena = draft_attention_workspace_bytes(16, heads, slices, keys, dim, sms).unwrap();
                    for sequences in 1u64..=16 {
                        let tiles = keys.div_ceil(32);
                        let capacity = tiles.min((2 * sms).div_ceil(heads * slices));
                        let wanted = capacity.min((2 * sms).div_ceil(sequences * heads * slices).max(1));
                        let partitions = tiles.div_ceil(tiles.div_ceil(wanted));
                        let used = sequences * heads * slices * partitions * 32 * (dim + 2) * 4;
                        assert!(used <= arena);
                        // A capacity-sized arena also covers every skinny scalar launch.
                        for launch_keys in [1u64, 32, 128, 129, 1032, 1040] {
                            if launch_keys > keys { continue; }
                            let scalar_stride = if dim == 64 { 32 } else { 16 };
                            let scalar_used = sequences * heads * launch_keys.div_ceil(128)
                                * scalar_stride * (dim + 2) * 4;
                            assert!(scalar_used <= arena);
                        }
                    }
                }
            }
        }
        assert_eq!(draft_attention_workspace_bytes(8, 8, 2, 2056, 128, 188).unwrap(),
            8 * 8 * 2 * 24 * 32 * 130 * 4);
        for sms in [48, 170, 188] {
            assert_eq!(draft_attention_workspace_bytes(8, 64, 1, 1032, 64, sms).unwrap(),
                8 * 64 * 9 * 32 * 66 * 4);
        }
    }

    #[test]
    fn invalid_or_overflowing_arenas_are_named_errors() {
        assert!(draft_attention_workspace_bytes(0, 8, 2, 1024, 128, 188).is_err());
        assert!(draft_attention_workspace_bytes(1, 8, 2, 1024, 80, 188).is_err());
        assert!(draft_attention_workspace_bytes(u64::MAX, 8, 2, 1024, 128, 188).is_err());
    }
}

/// Read the text checkpoint's limit once. A missing limit is not replaced
/// with a small engine literal; automatic capacity planning must name it.
pub fn checkpoint_context_limit(root: &Value) -> Result<Option<u64>, CacheGeometryError> {
    let text = root.get("text_config").unwrap_or(root);
    match text.get("max_position_embeddings") {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .filter(|&v| v > 0)
            .map(Some)
            .ok_or(CacheGeometryError::InvalidContext),
    }
}

pub fn product(label: &'static str, values: &[u64]) -> Result<u64, CacheGeometryError> {
    values
        .iter()
        .try_fold(1u64, |n, &v| n.checked_mul(v))
        .ok_or(CacheGeometryError::Overflow(label))
}
pub fn sum(label: &'static str, values: &[u64]) -> Result<u64, CacheGeometryError> {
    values
        .iter()
        .try_fold(0u64, |n, &v| n.checked_add(v))
        .ok_or(CacheGeometryError::Overflow(label))
}
pub fn selected(
    family: &'static str,
    available: usize,
    layers: usize,
) -> Result<(), CacheGeometryError> {
    if layers == 0 || layers > available {
        return Err(CacheGeometryError::Unsupported {
            family,
            what: "selected layer count outside checkpoint",
        });
    }
    Ok(())
}

pub const GLM_PAGE_ROWS: usize = 64;

pub fn glm_decode_table_width(pages: usize, context: usize, pool_pages: usize) -> usize {
    let table_pages = context.div_ceil(GLM_PAGE_ROWS).max(1);
    decode_graph_key::decode_page_stride(pages, pool_pages.max(1), table_pages)
}

pub fn glm_decode_table_widths(context: usize, pool_pages: usize) -> Vec<usize> {
    let cap = context.div_ceil(GLM_PAGE_ROWS).min(pool_pages).max(1);
    let mut widths = vec![glm_decode_table_width(1, context, pool_pages)];
    while *widths.last().unwrap() < cap {
        widths.push(widths.last().unwrap().saturating_mul(2).min(cap));
    }
    widths
}


#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn glm_decode_table_widths_are_powers_of_two_capped_by_pool_and_context() {
        let short = glm_decode_table_widths(131_072, 32_768);
        assert_eq!(short, vec![64, 128, 256, 512, 1024, 2048]);
        let long = glm_decode_table_widths(1_048_576, 32_768);
        assert_eq!(&long[..short.len()], short.as_slice());
        assert_eq!(long, vec![64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]);
        assert_eq!(glm_decode_table_widths(1_048_576, 3000), vec![64, 128, 256, 512, 1024, 2048, 3000]);
        assert_eq!(glm_decode_table_width(1, 131_072, 32_768), decode_graph_key::MIN_PAGE_STRIDE);
        assert_eq!(glm_decode_table_width(17, 131_072, 32_768), decode_graph_key::MIN_PAGE_STRIDE);
        assert_eq!(glm_decode_table_width(65, 131_072, 32_768), 128);
        assert_eq!(glm_decode_table_width(1, 131_072, 32), 32);
    }


    #[test]
    fn checkpoint_context_reader_preserves_absent_limits_and_rejects_invalid_ones() {
        assert_eq!(
            checkpoint_context_limit(&json!({"text_config": {"max_position_embeddings": 1048576}})),
            Ok(Some(1048576))
        );
        assert_eq!(checkpoint_context_limit(&json!({})), Ok(None));
        for value in [json!(0), json!(-1), json!(null), json!("262144")] {
            assert_eq!(
                checkpoint_context_limit(&json!({"max_position_embeddings": value})),
                Err(CacheGeometryError::InvalidContext)
            );
        }
    }

}

/// Coordinator host Spark transport bytes: registered rings, egress request
/// slots and the host-mode intake upper bound. `v4_decode` adds V4's separate
/// decode request slot instead of multiplying egress by endpoints.
#[allow(clippy::too_many_arguments)]
pub fn spark_host_transport(geometry: cuteafd_core::ExpertGeometry, endpoints: usize, ranks: usize,
    native: bool, bf16: bool, compact_bf16: bool, unit_rows: u64, intake_rows: u64, waves: u64,
    v4_decode: Option<u64>) -> anyhow::Result<[u64; 3]> {
    use anyhow::Context;
    use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
    let ingress = if native { SparkIngress::Fp8K32 } else if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
    let endpoint = SparkEndpoint { ring_depth: None, capacity: u32::try_from(unit_rows)?, ingress, partial_reply_bytes: None };
    let (request, response) = endpoint.wire_bytes(geometry).context("host wire size overflow")?;
    let rings = SparkRings { max_frame_bytes: (64 << 20).max(request).max(response),
        ..spark_rings_for_ranks(ranks)? };
    let bytes = (endpoint.ring_bytes(geometry, rings).context("host ring geometry overflow")? as u64)
        .checked_mul(endpoints as u64).and_then(|n| n.checked_mul(ranks as u64))
        .context("coordinator host rings overflow")?;
    let egress_request = geometry.compact_wire_bytes(u32::try_from(unit_rows)?, compact_bf16)
        .context("host egress geometry overflow")?.0 as u64;
    let egress = match v4_decode {
        Some(decode) => {
            let decode_request = geometry.compact_wire_bytes(u32::try_from(decode)?, false)
                .context("V4 decode egress geometry overflow")?.0 as u64;
            egress_request.checked_mul(waves).and_then(|bytes| bytes.checked_add(decode_request))
                .context("V4 registered egress overflow")?
        }
        None => egress_request.checked_mul(waves).and_then(|n| n.checked_mul(endpoints as u64))
            .context("coordinator registered egress overflow")?,
    };
    let intake = intake_rows.checked_mul(geometry.hidden as u64).and_then(|n| n.checked_mul(if native { 4 } else { 2 }))
        .and_then(|n| n.checked_mul(ranks as u64)).and_then(|n| n.checked_mul(endpoints as u64))
        .context("coordinator intake overflow")?;
    Ok([bytes, egress, intake])
}

/// Shared 4 MiB cuBLAS/cuBLASLt workspace for native target-head GEMM.
pub const GLMF_HEAD_WORKSPACE: u64 = 4 << 20;

pub const DEFAULT_SPARK_RINGS: cuteafd_core::SparkRings = cuteafd_core::SparkRings {
    max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096,
};

/// Fixed-depth links allocate both roles from the sealed endpoint contract.
/// Refuse generic verbs overrides that would otherwise be silently ignored.
pub fn check_fixed_spark_rings(family: &str, ranks: usize) -> Result<(), crate::placement::planner::Refusal> {
    if ranks == 0 { return Ok(()); }
    for key in ["CUTEAFD_VERBS_HOST_RING_DEPTH", "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES"] {
        if std::env::var_os(key).is_some_and(|value| !value.to_string_lossy().trim().is_empty()) {
            return Err(crate::placement::planner::Refusal::InvalidFact(format!(
                "{key} is unsupported for {family} Spark links. Unset it to use the admitted ring geometry."
            )));
        }
    }
    Ok(())
}

/// Verbs host ring overrides shared by offline placement and worker admission.
/// Callers with a different frame budget or transport alignment supply those separately.
pub fn configured_spark_rings() -> anyhow::Result<cuteafd_core::SparkRings> {
    use anyhow::Context as _;
    let defaults = DEFAULT_SPARK_RINGS;
    let configured = |name: &str, default| -> anyhow::Result<usize> {
        match std::env::var(name) {
            // The verbs allocator treats a blank environment entry as unset.
            Ok(value) if value.trim().is_empty() => Ok(default),
            Ok(value) => value.parse().with_context(|| format!("invalid {name}")),
            Err(std::env::VarError::NotPresent) => Ok(default),
            Err(error) => Err(error).with_context(|| format!("invalid {name}")),
        }
    };
    let depth = configured("CUTEAFD_VERBS_HOST_RING_DEPTH", defaults.depth)?;
    let slot_bytes = configured("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", defaults.slot_bytes)?;
    anyhow::ensure!((1..=8).contains(&depth), "invalid CUTEAFD_VERBS_HOST_RING_DEPTH: expected 1..=8");
    anyhow::ensure!(slot_bytes > 0, "invalid CUTEAFD_VERBS_HOST_RING_SLOT_BYTES: expected positive bytes");
    Ok(cuteafd_core::SparkRings { depth, slot_bytes, ..defaults })
}

/// Local and tower-only placements do not open expert links.
pub fn spark_rings_for_ranks(ranks: usize) -> anyhow::Result<cuteafd_core::SparkRings> {
    if ranks > 0 { configured_spark_rings() } else { Ok(DEFAULT_SPARK_RINGS) }
}
