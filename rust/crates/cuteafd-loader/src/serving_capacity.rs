//! Canonical family cache storage geometry, before any CUDA allocation.
//! These costs cover persistent records/state, not the model's weights,
//! lane workspaces, graphs, transport or external drafter reservations.
use crate::families::glm5::{GlmDsaConfig, GlmIndexer};
use crate::families::glm5_flash::{GlmNextAttention, GlmNextConfig};
use crate::families::mimo_v2::{MimoAttention, MimoKvFormats, MimoV2Config};
#[cfg(test)]
use cuteafd_core::MimoKvLayout;
use crate::families::qwen4::{Qwen4Attention, Qwen4Config};
use cuteafd_core::GqaRowServingLayout;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod spark_memory;
mod deepseek;
pub mod step5;
pub mod step5_graphs;
pub mod hy4_graphs;
pub mod ernie55_graphs;
pub mod ergo_graphs;
pub mod inkling2_graphs;
pub mod inkling2_mini_graphs;
pub mod lfm3_graphs;
mod spark_intake;
pub mod spark_waves;
pub mod prefill_waves;
mod owner_tp2;
pub use owner_tp2::OwnerTp2Rows;
mod fp8moe_workspace;
pub use fp8moe_workspace::fp8moe_tp2_workspace;
mod weight_storage;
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

mod peer_storage;
pub use peer_storage::{
    drop_peer_push_fault_armed, peer_graph_host_hooks, peer_wait_diagnostics, PeerStorageLayout,
    DROP_PEER_PUSH_FAULT, PEER_WAIT_DIAGNOSTIC,
};
pub use spark_intake::{prefill_return_bytes, prefill_return_bytes_with_format,
    prefill_return_requests_with_format, spark_intake_bytes, spark_intake_requests, PrefillShape};
mod exl3_workspace;
pub(crate) use exl3_workspace::exl3_workspace_bytes_from_refs;
pub use exl3_workspace::{exl3_rtx_output_bytes, exl3_workspace_bytes, ErgoPartialOwners, Exl3Epilogue, Exl3WorkspaceBinding, Exl3WorkspaceLayout, Exl3WorkspaceOwner};
pub mod glm_graphs;
pub mod decode_graph_buckets;
pub mod decode_graph_key;
pub mod v41_graphs;
pub mod v41_workspace;
pub mod mimo_graphs;
pub mod muse_graphs;
pub mod glm_graph_nodes;
pub mod glmf_graphs;
pub mod kimi_prewarm;
mod glmf_workspace;
pub use glmf_workspace::{glmf_expert_rows, glmf_lane_bytes, glmf_manifest_scratch, glmf_selector_bytes,
    glmf_step_scratch, glmf_core_step_scratch, glmf_step_request_pairs, GlmfCoreScratch,
    glmf_step_workspaces, glmf_table_pages, glmf_temporary_bytes, GlmfKdaState, GlmfLaneBytes, GlmfMissingProgram,
    GlmfScratch, GlmfScratchOptions, GlmfStepShape, GlmfStepWorkspaces, GlmfTemporaryBytes, GLMF_DECODE_ROWS,
    GLMF_HEAD_WORKSPACE, GLMF_SPARSE_TOPK, GLMF_WIDE_DECODE_ROWS};
pub mod qwen_graphs;
pub mod qwen35_graphs;
pub mod v4_graphs;
mod v4_placement;
pub use v4_placement::{deepseek_v4_expert_cost, deepseek_v4_native_workspace, deepseek_v4_tp2_expert_cost, deepseek_v4_tp2_native_workspace, deepseek_v4_tp2_workspace, V4ExpertCost};
mod v4_kv;
pub use v4_kv::V4KvLayout;
mod v4_workspace;
pub use v4_workspace::{V4_PACKED_MEMBERS, V4_PACKED_TABLE_EXTRA_ROWS, deepseek_v4_tap_rows, compiled_c128_width, deepseek_v4_expert_exchange_bytes, deepseek_v4_peer_exchange_bytes, deepseek_v4_tp2_payload_bytes, deepseek_v4_workspace_geometry, deepseek_v4_workspace_scratch, deepseek_v4_lane_page_tables, V4LanePageTable, V4WorkspaceRank, V4WorkspaceScratch};
pub use deepseek::{deepseek_v41_cache_bytes, deepseek_v41_cache_geometry, deepseek_v41_pool_groups,
    deepseek_v4_cache_geometry, deepseek_v4_layer_unit_bytes};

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

/// One sequence's compact index tail in one MLA layer: an i32 count, 12 reserved bytes and
/// three BF16 key | gate rows of 512 B.
pub const GLMF_INDEX_TAIL_BYTES: u64 = 16 + 3 * 512;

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
    pub step5_kv: step5::Step5KvFormats,
    pub lfm3_kv: crate::families::lfm3::cache::KvFormats,
    pub muse_kv: crate::families::muse_spark::cache::MuseKvFormats,
    pub ergo_kv: crate::families::ergo::cache::ErgoKvFormats,
    pub mla_kv: cuteafd_core::MlaKvLayout,
    /// ERNIE MLA-DSA record; independent of other MLA families (default i8).
    pub ernie_mla_kv: cuteafd_core::MlaKvLayout,
    /// Hy4-flash DSA and SWA-512 ring records (`MLA_KV_CACHE` and `SWA_KV_CACHE`, default `i8`/`i8`).
    pub hy4_flash_kv: crate::families::hy4_flash::records::KvFormats,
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
    /// Bytes of one GLM Flash KDA recurrent-state element: 4 (FP32) or 2 (`--kda-state bf16`).
    pub kda_state_bytes: u64,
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
            step5_kv: crate::plan::families::step5::DEFAULT_KV.into(),
            lfm3_kv: Default::default(),
            muse_kv: crate::families::muse_spark::cache::MuseKvFormats::DEFAULT,
            ergo_kv: crate::families::ergo::cache::ErgoKvFormats::DEFAULT,
            mla_kv: cuteafd_core::MlaKvLayout::Fp8,
            ernie_mla_kv: crate::families::ernie55_flash::KvFormats::DEFAULT.mla,
            hy4_flash_kv: crate::families::hy4_flash::records::DEFAULT_KV,
            prefill_rows: 4096,
            prefill_span_rows: 0,
            glmf_index: GlmfIndexCache::Keys,
            kda_state_bytes: 4,
            decode_rows: GLMF_DECODE_ROWS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheRequirements {
    pub checkpoint_max_context_tokens: Option<u64>,
    /// Indexed families require the concrete serving manifest, not a guessed
    /// exporter default. This storage-only report does not inspect that file.
    pub compiled_index_extent_required: bool,
    pub requested_kv_floor_tokens: Option<u64>,
    pub concurrency: u32,
    pub state_slots: u32,
    /// Target-only caches; native/external drafters are opt-in reservations.
    pub target_only_layouts: Vec<FamilyCacheGeometry>,
    pub unavailable_layouts: Vec<CacheLayoutFailure>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLayoutFailure {
    pub coordinator_ranks: usize,
    pub reason: String,
}

pub fn cache_requirements(
    model: &dyn crate::plan::FamilyModel,
    checkpoint: &Value,
) -> Result<Option<CacheRequirements>, CacheGeometryError> {
    cache_requirements_with(model, checkpoint, CacheOptions::default())
}

pub(crate) fn cache_requirements_with(
    model: &dyn crate::plan::FamilyModel,
    checkpoint: &Value,
    options: CacheOptions,
) -> Result<Option<CacheRequirements>, CacheGeometryError> {
    let mut layouts = Vec::new();
    let mut failures = Vec::new();
    for coordinator_ranks in [1, 2] {
        match model.cache_geometry(CacheOptions {
            coordinator_ranks,
            ..options
        }) {
            Ok(Some(layout)) => layouts.push(layout),
            Ok(None) => return Ok(None),
            Err(error) => failures.push(CacheLayoutFailure {
                coordinator_ranks,
                reason: error.to_string(),
            }),
        }
    }
    let checkpoint_max = checkpoint_context_limit(checkpoint)?;
    let requested_floor = Some(cuteafd_core::serving_capacity::DEFAULT_GPU_KV_TOKENS);
    Ok(Some(CacheRequirements {
        checkpoint_max_context_tokens: checkpoint_max,
        compiled_index_extent_required: matches!(
            model.spec().family,
            "glm5" | "glm5_flash" | "qwen4" | "deepseek_v4" | "mistral_large4"
        ),
        requested_kv_floor_tokens: requested_floor,
        concurrency: cuteafd_core::serving_capacity::CapacityPolicy::default().concurrency,
        state_slots: cuteafd_core::concurrency::state_slots(u64::from(cuteafd_core::serving_capacity::CapacityPolicy::default().concurrency)) as u32,
        target_only_layouts: layouts,
        unavailable_layouts: failures,
    }))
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
mod fixed_record_tests {
    /// Every fixed-format family's record sizes derive from its layout and keep today's bytes;
    /// the GLM families' FP8 default keeps its records.
    #[test]
    fn fixed_family_records_keep_their_bytes() {
        use crate::families::inkling2::execution::RING_LAYOUT;
        let glm = crate::families::glm5::GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap();
        assert_eq!((glm.kv_cache, glm.record_bytes(0)), (cuteafd_core::MlaKvLayout::Fp8, 656));
        assert_eq!(crate::placement::families::glm5::record_page_bytes(&glm), 64 * 656);
        let glmf = crate::families::glm5_flash::GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        assert_eq!((glmf.kv_cache, glmf.record_bytes()), (cuteafd_core::MlaKvLayout::Fp8, 528));
        assert_eq!(super::glm_flash_mla_unit_pieces(&glmf, super::GlmfIndexCache::Keys,
            crate::placement::AttentionPlacement::Heads)[0], ("records", 256 * 528));
        // Inkling 2 Small/Mini local rings: BF16 K and V of 8 heads x 128 dims.
        assert_eq!(RING_LAYOUT.record_bytes(8, 128), 4096);
        assert_eq!(RING_LAYOUT.record_bytes(4, 128), 2048);
    }

    /// GLM 5.3, Mistral Large 4 and GLM 5.3 Flash pools charge the launch's latent records
    /// (`MLA_KV_CACHE`): the K1 integer records at their frozen sizes on RoPE and NoPE layers,
    /// the DSA index records unchanged.
    #[test]
    fn glm_family_pools_charge_the_launch_records() {
        use cuteafd_core::MlaKvLayout::{self, *};
        use crate::placement::AttentionPlacement;
        let layouts: [(MlaKvLayout, u64, u64); 6] = [(Fp8, 656, 528), (Bf16, 1152, 1024), (I8, 672, 544),
            (I8RopeI8, 608, 544), (I4, 416, 288), (I4RopeI8, 352, 288)];
        // GLM 5.3: every layer RoPE, 21 full indexers (132-byte keys).
        let glm = crate::families::glm5::GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap();
        let indexers = glm.indexers.iter().filter(|&&kind| kind == crate::families::glm5::GlmIndexer::Full).count() as u64;
        for (layout, rope, _) in layouts {
            let cfg = glm.clone().with_kv_cache(layout);
            assert_eq!(cfg.record_bytes(0) as u64, rope, "{layout}");
            let geometry = super::glm_cache_geometry(&cfg, cfg.layers, 1).unwrap();
            assert_eq!(geometry.ranks[0].persistent_unit_bytes, 64 * (cfg.layers as u64 * rope + indexers * 132), "{layout}");
            assert_eq!(crate::placement::families::glm5::record_page_bytes(&cfg), 64 * rope, "{layout}");
        }
        // Mistral Large 4: RoPE and NoPE latent owners each store their own record; shared readers none.
        let ml4 = crate::families::glm5::GlmDsaConfig::from_hf(&crate::plan::testing::mistral_large4_config()).unwrap();
        let ml4_cfg = ml4.variant.ml4().unwrap().clone();
        let owners = |rope: bool| ml4_cfg.kv_owners().filter(|&layer| ml4_cfg.rope[layer] == rope).count() as u64;
        let (rope_owners, nope_owners) = (owners(true), owners(false));
        assert!(rope_owners > 0 && nope_owners > 0);
        let ml4_indexers = ml4_cfg.indexers.iter().filter(|&&kind| kind == crate::families::mistral_large4::Ml4Indexer::Full).count() as u64;
        for (layout, rope, nope) in layouts {
            let cfg = ml4.clone().with_kv_cache(layout);
            let geometry = super::mistral_large4_cache_geometry(&ml4_cfg, cfg.kv_cache, 2).unwrap();
            assert_eq!(geometry.ranks.len(), 2);
            assert_eq!(geometry.ranks[1].persistent_unit_bytes,
                64 * (rope_owners * rope + nope_owners * nope + ml4_indexers * 132), "{layout}");
            let first_rope = (0..cfg.layers).find(|&l| cfg.rope(l)).unwrap();
            let first_nope = (0..cfg.layers).find(|&l| !cfg.rope(l)).unwrap();
            assert_eq!((cfg.record_bytes(first_rope) as u64, cfg.record_bytes(first_nope) as u64), (rope, nope), "{layout}");
        }
        // GLM 5.3 Flash: NoPE records only; a RoPE storage choice names a key the records lack.
        let glmf = crate::families::glm5_flash::GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        for (layout, _, nope) in layouts {
            let Ok(cfg) = glmf.clone().with_kv_cache(layout) else {
                assert!(matches!(layout, I8RopeI8 | I4RopeI8), "{layout}");
                continue;
            };
            assert_eq!(cfg.record_bytes() as u64, nope, "{layout}");
            for (attention, half) in [(AttentionPlacement::Heads, 1), (AttentionPlacement::Context, 2)] {
                assert_eq!(super::glm_flash_mla_unit_pieces(&cfg, super::GlmfIndexCache::Compact, attention)[0],
                    ("records", 256 * nope / half), "{layout}");
            }
            let base = super::glm_flash_rank_cache_geometry(&glmf, glmf.layers, 1, super::GlmfIndexCache::Keys, 4).unwrap();
            let geometry = super::glm_flash_rank_cache_geometry(&cfg, cfg.layers, 1, super::GlmfIndexCache::Keys, 4).unwrap();
            let mla = cfg.attention.iter().filter(|&&a| a == crate::families::glm5_flash::GlmNextAttention::Mla).count() as u64;
            assert_eq!(geometry.ranks[0].persistent_unit_bytes + 256 * 528 * mla,
                base.ranks[0].persistent_unit_bytes + 256 * nope * mla, "{layout}");
            assert_eq!(geometry.ranks[0].retained_mark_bytes, base.ranks[0].retained_mark_bytes, "{layout}");
        }
    }

    /// #419 BMS pages (`i4m`, `i4m:i8`): every 64 records end in four 272 B headers, in GLM 5.3's
    /// and ML4's 64-row pages and in each of the four 64-row pages of a GLM Flash 256-row unit;
    /// Flash's marks gain each MLA layer's 64 BF16 open-page rows (RFC #402 C6), and its GPUs
    /// charge the staging, seal list and launch rows under their named owners.
    #[test]
    fn glm_family_pools_charge_bms_pages_and_flash_marks_their_open_page() {
        use cuteafd_core::MlaKvLayout::{I4m, I4mRopeI8};
        let headers = 4 * 272;
        let glm = crate::families::glm5::GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap();
        let indexers = glm.indexers.iter().filter(|&&kind| kind == crate::families::glm5::GlmIndexer::Full).count() as u64;
        for (layout, rope) in [(I4m, 416), (I4mRopeI8, 352)] {
            let cfg = glm.clone().with_kv_cache(layout);
            let geometry = super::glm_cache_geometry(&cfg, cfg.layers, 1).unwrap();
            assert_eq!(geometry.ranks[0].persistent_unit_bytes,
                cfg.layers as u64 * (64 * rope + headers) + indexers * 64 * 132, "{layout}");
            assert_eq!(crate::placement::families::glm5::record_page_bytes(&cfg), 64 * rope + headers);
        }
        let ml4 = crate::families::glm5::GlmDsaConfig::from_hf(&crate::plan::testing::mistral_large4_config()).unwrap();
        let ml4_cfg = ml4.variant.ml4().unwrap().clone();
        let owners = |rope: bool| ml4_cfg.kv_owners().filter(|&layer| ml4_cfg.rope[layer] == rope).count() as u64;
        let ml4_indexers = ml4_cfg.indexers.iter().filter(|&&kind| kind == crate::families::mistral_large4::Ml4Indexer::Full).count() as u64;
        let geometry = super::mistral_large4_cache_geometry(&ml4_cfg, I4mRopeI8, 1).unwrap();
        assert_eq!(geometry.ranks[0].persistent_unit_bytes,
            owners(true) * (64 * 352 + headers) + owners(false) * (64 * 288 + headers) + ml4_indexers * 64 * 132);
        let glmf = crate::families::glm5_flash::GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let cfg = glmf.clone().with_kv_cache(I4m).unwrap();
        assert!(glmf.clone().with_kv_cache(I4mRopeI8).is_err(), "Flash records are NoPE");
        assert_eq!(cfg.records_bytes(256) as u64, 4 * (64 * 288 + headers));
        assert_eq!(super::glm_flash_mla_unit_pieces(&cfg, super::GlmfIndexCache::Compact,
            crate::placement::AttentionPlacement::Context)[0], ("records", 2 * (64 * 288 + headers) as u64));
        let mla = cfg.attention.iter().filter(|&&a| a == crate::families::glm5_flash::GlmNextAttention::Mla).count() as u64;
        let plain = super::glm_flash_rank_cache_geometry(&glmf.clone().with_kv_cache(cuteafd_core::MlaKvLayout::I4).unwrap(),
            glmf.layers, 1, super::GlmfIndexCache::Keys, 4).unwrap();
        let bms = super::glm_flash_rank_cache_geometry(&cfg, cfg.layers, 1, super::GlmfIndexCache::Keys, 4).unwrap();
        assert_eq!(bms.ranks[0].persistent_unit_bytes, plain.ranks[0].persistent_unit_bytes + mla * 4 * headers as u64);
        assert_eq!(bms.ranks[0].retained_mark_bytes, plain.ranks[0].retained_mark_bytes + mla * 64 * 512 * 2);
        assert_eq!(super::glm_flash_bms_mark_segment(&glmf, mla), 0);
        let owners = crate::placement::families::glm5_flash::glmf_bms_owners(&cfg, mla, 8, 64, 3 * 4096).unwrap();
        assert_eq!(owners, [(cuteafd_core::KV_BMS_STAGING_OWNER, 8 * mla * 64 * 512 * 2),
            (cuteafd_core::KV_BMS_SEAL_LIST_OWNER, (8 + 3 * 4096 / 64) * 16),
            (cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, 3 * 4096 * 512 * 2),
            // The writers' staging-slot tables: one decode step's 64 rows and the launch rows.
            (cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, (64 + 3 * 4096) * 4)]);
        // The engine allocates from the same charges.
        let charges = crate::placement::families::glm5_flash::GlmfBmsCharges::new(mla, 8, 64, 3 * 4096).unwrap();
        assert_eq!(charges.owners().unwrap(), owners);
        assert_eq!((charges.slot_rows, charges.launch.rows, charges.staging.slots, charges.staging.layers),
            ([64, 3 * 4096], 3 * 4096, 8, mla as usize));
        assert_eq!(crate::placement::families::glm5_flash::GlmfBmsCharges::new(mla, 8, 64, 0).unwrap().slot_rows, [64, 64],
            "no prefill: one decode step's launch rows");
        assert!(crate::placement::families::glm5_flash::glmf_bms_owners(&glmf, mla, 8, 64, 4096).unwrap().is_empty());
        assert!(crate::placement::families::glm5_flash::glmf_bms_owners(&cfg, mla, 8, 128, 4096).is_err(),
            "BMS pages need DECODE_ROWS of at most 64");
    }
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

fn product(label: &'static str, values: &[u64]) -> Result<u64, CacheGeometryError> {
    values
        .iter()
        .try_fold(1u64, |n, &v| n.checked_mul(v))
        .ok_or(CacheGeometryError::Overflow(label))
}
fn sum(label: &'static str, values: &[u64]) -> Result<u64, CacheGeometryError> {
    values
        .iter()
        .try_fold(0u64, |n, &v| n.checked_add(v))
        .ok_or(CacheGeometryError::Overflow(label))
}
fn selected(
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

/// GLM keeps the complete latent/index pools on every head-split GPU.
pub fn glm_cache_geometry(
    cfg: &GlmDsaConfig,
    layers: usize,
    ranks: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    selected("glm5", cfg.layers, layers)?;
    if ![1, 2].contains(&ranks)
        || cfg.kv_lora_rank != 512
        || cfg.qk_rope_head_dim != 64
        || cfg.index_head_dim != 128
        || cfg.indexers.len() != cfg.layers
    {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5",
            what: "record/index or coordinator rank geometry",
        });
    }
    let indexers = cfg.indexers[..layers]
        .iter()
        .filter(|&&kind| kind == GlmIndexer::Full)
        .count() as u64;
    let page_bytes = sum(
        "GLM pages",
        &[
            product("GLM latent pages", &[layers as u64, cfg.page_bytes(0) as u64])?,
            product("GLM index pages", &[indexers, 64 * 132])?,
        ],
    )?;
    let cost = RankCacheGeometry {
        persistent_unit_bytes: page_bytes,
        context_table_bytes_per_token: product(
            "GLM RoPE table",
            &[cfg.qk_rope_head_dim as u64, 4],
        )?,
        ..Default::default()
    };
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 {
            KvPlacement::SingleDevice
        } else {
            KvPlacement::Replicated
        },
        ranks: vec![cost; ranks],
    })
}

/// Mistral Large 4: the GLM record layout per latent-cache owner in `kv` (`MLA_KV_CACHE`).
/// FP8 RoPE owners hold E4M3 latent + 4 FP32 group scales + BF16 RoPE key (656 B), NoPE
/// owners the latent part only (528 B); the K1 integer records are RoPE `i8` 672 / `i8:i8`
/// 608 / `i4` 416 / `i4:i8` 352 and NoPE `i8` 544 / `i4` 288. Shared-KV readers
/// (39..71 <- 35) hold none. Every full indexer layer keeps its own 132-byte FP8 index key record.
pub fn mistral_large4_cache_geometry(
    cfg: &crate::families::mistral_large4::Ml4Config,
    kv: cuteafd_core::MlaKvLayout,
    ranks: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    use crate::families::mistral_large4::Ml4Indexer;
    if ![1, 2].contains(&ranks) || cfg.kv_lora_rank != 512 || cfg.qk_rope_head_dim != 64 || cfg.index_head_dim != 128 {
        return Err(CacheGeometryError::Unsupported {
            family: "mistral_large4",
            what: "record/index or coordinator rank geometry",
        });
    }
    let owners = |rope: bool| cfg.kv_owners().filter(|&layer| cfg.rope[layer] == rope).count() as u64;
    let indexers = cfg.indexers.iter().filter(|&&kind| kind == Ml4Indexer::Full).count() as u64;
    let page = |rope: usize| kv.page_bytes(rope, 64) as u64;
    let page_bytes = sum("Mistral Large 4 pages", &[
        product("Mistral Large 4 RoPE latent pages", &[owners(true), page(64)])?,
        product("Mistral Large 4 NoPE latent pages", &[owners(false), page(0)])?,
        product("Mistral Large 4 index pages", &[indexers, 64 * 132])?,
    ])?;
    let cost = RankCacheGeometry {
        persistent_unit_bytes: page_bytes,
        context_table_bytes_per_token: product("Mistral Large 4 RoPE table", &[cfg.qk_rope_head_dim as u64, 4])?,
        ..Default::default()
    };
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 { KvPlacement::SingleDevice } else { KvPlacement::Replicated },
        ranks: vec![cost; ranks],
    })
}

pub fn glm_flash_cache_geometry(
    cfg: &GlmNextConfig,
    layers: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    glm_flash_rank_cache_geometry(cfg, layers, 1, GlmfIndexCache::Keys, 4)
}

/// MLA records remain replicated; recurrent KDA state and replay follow each
/// coordinator's head partition, as in the GLM Flash engine's Caches. The
/// compact index cache drops the per-token index keys from the units and adds
/// each sequence's index tails to its state and marks (one GPU only for now).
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
/// partition across ranks; context attention replicates the compact MLA index
/// tails, whereas layer ownership partitions them. Count each tail once.
/// Physical cache/mark arena charges still use the placed geometry.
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
        crate::placement::AttentionPlacement::Heads, 0)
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
    attention: crate::placement::AttentionPlacement) -> [(&'static str, u64); 3] {
    let half = if attention == crate::placement::AttentionPlacement::Context { 2 } else { 1 };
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
    attention: crate::placement::AttentionPlacement,
    first_owner: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    use crate::placement::AttentionPlacement;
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
    if compact && ranks != 1 && attention == AttentionPlacement::Heads {
        return Err(CacheGeometryError::Unsupported {
            family: "glm5_flash",
            what: "compact index cache under a head split",
        });
    }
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
pub(crate) fn qwen_cache_geometry_rows_bms_candidate(
    cfg: &Qwen4Config,
    layers: usize,
    mtp: bool,
    kv_format: GqaRowServingLayout,
    decode_rows: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    qwen_cache_geometry_rows_inner(cfg, layers, mtp, kv_format, decode_rows, true)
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
    if cfg.kv_heads != 2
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
        &[product("Qwen GDN mark", &[gdn, state])?, ple],
    )?;
    let mtp_pending = if mtp {
        product("MTP pending rows", &[64, hc_width, 2])?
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
    let retained_base = sum("Qwen retained marks", &[mark, if mtp { hc_width * 2 } else { 0 }])?;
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
    // plus 256 token-key rows (128 BF16 = 256 B) and 64 pooled block-key rows (256 B).
    let kv_unit_bytes = product(
        "Qwen KV unit",
        &[4, kv_format.page_bytes(cfg.kv_heads, cfg.head_dim, cuteafd_core::KV_BMS_SEAL_ROWS) as u64],
    )?;
    let pool_unit_bytes = sum("Qwen pool unit", &[kv_unit_bytes, 256 * 256, 64 * 256])?;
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
                ],
            )?,
            // Commit tables plus the deferred MTP id buffer allocated even with MTP off.
            fixed_state_bytes: 3 * cap * 4 + 64 * cap * 4,
            context_table_bytes_per_token: 0,
        }],
    })
}

/// Rows in one MiMo sliding-window ring (the target layers' SWA rings, every
/// MTP stage's ring and its hidden-history ring), matching
/// `MimoEngine::RING_ROWS`.
pub const MIMO_RING_ROWS: u64 = 256;

pub fn mimo_cache_geometry(
    cfg: &MimoV2Config,
    layers: usize,
    ranks: usize,
    kv: MimoKvFormats,
    mtp_stages: usize,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    mimo_cache_geometry_for(cfg, layers, ranks, kv, mtp_stages, Default::default())
}

/// [`mimo_cache_geometry`] at a boot decode capacity (#438): the SWA window must leave the
/// capacity's rows free in each 256-row ring (as `MimoEngine::new` checks), and the MTP
/// drafter's per-row scratch, ids and index buffers are as wide as the capacity.
pub fn mimo_cache_geometry_for(
    cfg: &MimoV2Config,
    layers: usize,
    ranks: usize,
    kv: MimoKvFormats,
    mtp_stages: usize,
    decode: crate::families::mimo_v2::decode_graph::MimoDecodeCapacity,
) -> Result<FamilyCacheGeometry, CacheGeometryError> {
    selected("mimo_v2", cfg.layers, layers)?;
    let decode_rows = decode.rows() as u64;
    if cfg.window as u64 > MIMO_RING_ROWS - decode_rows {
        return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
            what: "sliding window leaves fewer than DECODE_ROWS free rows in its 256-row ring" });
    }
    if ![1, 2].contains(&ranks)
        || cfg.attention.len() != cfg.layers
        || cfg.head_dim != 192
        || cfg.v_head_dim != 128
        || cfg.rope_dim != 64
        || cfg.program_family().is_err()
    {
        return Err(CacheGeometryError::Unsupported {
            family: "mimo_v2",
            what: "attention or coordinator rank geometry",
        });
    }
    if !kv.sliding.allowed_in_sliding() {
        return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
            what: "sliding-window records may not contain i4" });
    }
    let share = cfg
        .head_split(ranks)
        .map_err(|_| CacheGeometryError::Unsupported {
            family: "mimo_v2",
            what: "KV/query heads or dense MLP cannot be partitioned over selected ranks",
        })?;
    let full = cfg.attention[..layers]
        .iter()
        .filter(|&&a| a == MimoAttention::Full)
        .count() as u64;
    let swa = layers as u64 - full;
    let swa_record = share.record_bytes(MimoAttention::Sliding, kv) as u64;
    // A page holds 64 records, plus its block-mean headers when the records are BMS pages.
    let full_page = kv.full.page_bytes(share.full_kv_heads, share.head_dim, share.v_head_dim, 64) as u64;
    let base = RankCacheGeometry {
        persistent_unit_bytes: product("MiMo full KV pages", &[full, full_page])?,
        active_state_per_sequence_bytes: product("MiMo SWA rings", &[swa, MIMO_RING_ROWS, swa_record])?,
        retained_mark_bytes: product("MiMo SWA marks", &[swa, cfg.window as u64, swa_record])?,
        context_table_bytes_per_token: 0,
        speculative_replay_bytes: 0,
        ..Default::default()
    };
    let mut costs = vec![base; ranks];
    if mtp_stages > 0 {
        let mtp_rows = cfg
            .window
            .checked_add(mtp_stages)
            .and_then(|v| v.checked_add(1))
            .filter(|&v| v <= 256)
            .ok_or(CacheGeometryError::Unsupported {
                family: "mimo_v2",
                what: "MTP hidden history exceeds its 256-row ring",
            })?;
        let stage_ring = product(
            "MiMo MTP stage rings",
            &[
                mtp_stages as u64,
                MIMO_RING_ROWS,
                cfg.record_bytes(MimoAttention::Sliding, kv) as u64,
            ],
        )?;
        let hidden_ring = product("MiMo MTP hidden ring", &[MIMO_RING_ROWS, cfg.hidden as u64, 2])?;
        costs[0].active_state_per_sequence_bytes = sum(
            "MiMo MTP active state",
            &[
                costs[0].active_state_per_sequence_bytes,
                stage_ring,
                hidden_ring,
            ],
        )?;
        costs[0].retained_mark_bytes = sum(
            "MiMo MTP hidden mark",
            &[
                costs[0].retained_mark_bytes,
                product(
                    "MiMo MTP kept hidden rows",
                    &[mtp_rows as u64, cfg.hidden as u64, 2],
                )?,
            ],
        )?;
        // Four [rows,H] BF16 buffers and one [rows,2H], plus the ids/index allocations,
        // each at the decode capacity's rows (every allocation at least 256 bytes).
        costs[0].fixed_state_bytes = sum(
            "MiMo MTP scratch",
            &[
                product("MiMo MTP hidden scratch", &[12, decode_rows, cfg.hidden as u64])?,
                product("MiMo MTP ids", &[mtp_stages as u64 + 1, decode_rows, 4])?.max(256),
                product("MiMo MTP index", &[decode_rows, 4])?.max(256),
            ],
        )?;
    }
    // BMS pages: every rank's mark also carries its open-page segment (RFC #402 C6), after the
    // ring rows, before any drafter state.
    if let Some(bms) = crate::families::mimo_v2::bms::MimoBmsRank::new(&share, kv, layers) {
        for rank in &mut costs { rank.retained_mark_bytes = bms.mark_bytes(rank.retained_mark_bytes)?; }
    }
    Ok(FamilyCacheGeometry {
        logical_unit_rows: 64,
        placement: if ranks == 1 {
            KvPlacement::SingleDevice
        } else {
            KvPlacement::PartitionedHeads
        },
        ranks: costs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::{
        glm5_config, glm5_flash_config, mimo_flash_config, mimo_pro_config, qwen4_config,
    };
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
    fn real_glm_indexer_schedule_and_replica_cost_are_exact() {
        let mut config = glm5_config();
        config["num_hidden_layers"] = json!(78);
        config["indexer_types"] = json!((0..78)
            .map(|i| if i < 21 { "full" } else { "shared" })
            .collect::<Vec<_>>());
        config["mlp_layer_types"] = json!((0..78)
            .map(|i| if i == 0 { "dense" } else { "sparse" })
            .collect::<Vec<_>>());
        let cfg = GlmDsaConfig::from_hf(&config).unwrap();
        let geometry = glm_cache_geometry(&cfg, 78, 2).unwrap();
        assert_eq!(geometry.placement, KvPlacement::Replicated);
        assert_eq!(geometry.ranks[0], geometry.ranks[1]);
        assert_eq!(geometry.ranks[0].persistent_unit_bytes / 64, 53940);
        assert_eq!(geometry.ranks[0].context_table_bytes_per_token, 256);
    }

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
        use crate::placement::AttentionPlacement::Layers;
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
        use crate::placement::AttentionPlacement::{Context, Heads, Layers};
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
        for (ranks, cache, rows, mode, first) in [(1, GlmfIndexCache::Compact, 64, Context, 0),
            (2, GlmfIndexCache::Keys, 64, Context, 0), (2, GlmfIndexCache::Compact, 256, Context, 0),
            (2, GlmfIndexCache::Compact, 64, Heads, 0), (2, GlmfIndexCache::Keys, 256, Layers, 0),
            (2, GlmfIndexCache::Compact, 64, Layers, 2)] {
            assert!(glm_flash_placed_cache_geometry_rows(&cfg, 45, ranks, cache, 4, rows, mode, first).is_err());
        }
        // Track A (#436): 2-GPU Context & Layers also support DECODE_ROWS=128 (scaling replay & commit tables).
        let ctx128 = glm_flash_placed_cache_geometry_rows(&cfg, 45, 2, GlmfIndexCache::Compact, 4, 128, Context, 0).unwrap();
        assert_eq!(ctx128.ranks[0].fixed_state_bytes, 3 * 128 * 4);
        assert_eq!(ctx128.ranks[0].speculative_replay_bytes, 2 * context.ranks[0].speculative_replay_bytes);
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
            let caches: &[(GlmfIndexCache, u64)] = if ranks == 1 {
                &[(GlmfIndexCache::Keys, 0), (GlmfIndexCache::Compact, 11 * 64 * 512)]
            } else { &[(GlmfIndexCache::Keys, 0)] };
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
        assert!(glm_flash_rank_cache_geometry(&cfg, 45, 2, GlmfIndexCache::Compact, 4).is_err());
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

    #[test]
    fn qwen_optional_mtp_adds_its_paged_history_and_pending_rows() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let plain = qwen_cache_geometry(&cfg, 48, false, GqaRowServingLayout::Bf16).unwrap();
        let mtp = qwen_cache_geometry(&cfg, 48, true, GqaRowServingLayout::Bf16).unwrap();
        assert_eq!(plain.ranks[0].persistent_unit_bytes / 256, 28416);
        assert_eq!(plain.ranks[0].pool_metadata_unit_bytes, 0);
        assert_eq!(mtp.ranks[0].pool_metadata_unit_bytes, 0);
        assert_eq!(
            mtp.ranks[0].persistent_unit_bytes - plain.ranks[0].persistent_unit_bytes,
            256 * 2368
        );
        assert_eq!(
            mtp.ranks[0].active_state_per_sequence_bytes
                - plain.ranks[0].active_state_per_sequence_bytes,
            64 * cfg.hc_width() as u64 * 2
        );
        assert_eq!(
            mtp.ranks[0].retained_mark_bytes,
            plain.ranks[0].retained_mark_bytes + cfg.hc_width() as u64 * 2
        );
    }

    #[test]
    fn qwen_bms_retained_mark_uses_aligned_bms_mark_segment_extend() {
        let mut cfg = Qwen4Config::from_hf(&qwen4_config(4)).unwrap();
        // Force a non-16-byte-aligned base GDN mark (1 * 1 * 1 * 4 + 1 * 3 * 2 = 10 B per GDN layer,
        // 3 GDN layers -> 30 B; PLE empty) so BmsMarkSegment::extend must align 30 -> 32 B.
        cfg.gdn_key_heads = 1;
        cfg.gdn_value_heads = 1;
        cfg.gdn_head_dim = 1;
        cfg.conv_kernel = 2;
        cfg.ple_layers.clear();
        let fp8 = qwen_cache_geometry(&cfg, 4, false, GqaRowServingLayout::Fp8).unwrap();
        assert_eq!(fp8.ranks[0].retained_mark_bytes, 30);
        for (format, bms) in [
            (GqaRowServingLayout::I4m, cuteafd_core::GqaBmsKvLayout::I4m),
            (GqaRowServingLayout::I8I4m, cuteafd_core::GqaBmsKvLayout::I8I4m),
        ] {
            let geom = qwen_cache_geometry(&cfg, 4, false, format).unwrap();
            let seg = cuteafd_core::BmsMarkSegment {
                layers: 1,
                channels: bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim),
            };
            let (offset, expected) = seg.extend(30).unwrap();
            assert_eq!(offset, 32, "16-byte aligned mark segment offset");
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
    fn qwen_kv_changes_only_paged_records_including_mtp() {
        let mut config = qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(CacheOptions::default().qwen_kv, GqaRowServingLayout::Fp8);
        assert_eq!(crate::plan::layout::LayoutOptions::default().qwen_kv, GqaRowServingLayout::Fp8);
        assert_eq!(GqaRowServingLayout::Bf16.record_bytes(2, 256), 2048);
        assert_eq!(GqaRowServingLayout::Fp8.record_bytes(2, 256), 1040);
        for mtp in [false, true] {
            let bf16 = qwen_cache_geometry(&cfg, 48, mtp, GqaRowServingLayout::Bf16).unwrap();
            let layers = 12 + u64::from(mtp);
            assert_eq!(bf16.ranks[0].persistent_unit_bytes, layers * 256 * 2368);
            for format in [GqaRowServingLayout::Fp8, GqaRowServingLayout::I8,
                GqaRowServingLayout::I8I4, GqaRowServingLayout::I4] {
                let mut selected = qwen_cache_geometry(&cfg, 48, mtp, format).unwrap();
                let record = if let Some(layout) = format.integer() {
                    layout.record_bytes(2, 256, 256)
                } else { 1040 };
                assert_eq!(selected.ranks[0].persistent_unit_bytes, layers * 256 * (record as u64 + 320));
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
            (false, false, [604416, 1052160]),
            (false, true, [557824, 971264]),
            (true, false, [1208576, 2103808]),
            (true, true, [1036032, 1803264]),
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
                let tables = (1 + qwen_graphs::QWEN_DECODE_ROWS as u64) * 5 * 4;
                let rates: Vec<_> = records.iter().map(|&bytes|
                    (bytes + all.ranks[0].pool_metadata_unit_bytes + tables).div_ceil(256)).collect();
                let tokens = rates.iter().map(|rate| (16_u64 << 30) / rate / 256 * 256).min().unwrap();
                assert_eq!(tokens, capacity, "dual={dual} mtp={mtp} format={format}");
                assert!(rates.iter().all(|rate| tokens * rate <= 16_u64 << 30));
                assert!(rates.iter().any(|rate| (tokens + 256) * rate > 16_u64 << 30));
            }
        }
    }

    fn full_mimo(mut config: Value, full: usize, swa: usize) -> MimoV2Config {
        config["num_hidden_layers"] = json!(full + swa);
        config["hybrid_layer_pattern"] = json!((0..full + swa)
            .map(|i| usize::from(i >= full))
            .collect::<Vec<_>>());
        config["moe_layer_freq"] = json!((0..full + swa)
            .map(|i| usize::from(i > 0))
            .collect::<Vec<_>>());
        MimoV2Config::from_hf(&config).unwrap()
    }

    #[test]
    fn mimo_native_full_records_keep_legacy_swa_and_mtp_owner_bytes() {
        use cuteafd_core::{GqaRowIntKvLayout, MimoServingKvLayout::Integer};
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        let old = MimoKvFormats::default();
        for ranks in [1, 2] {
            let legacy = mimo_cache_geometry(&cfg, 70, ranks, old, 1).unwrap();
            let mixed = MimoKvFormats { full: Integer(GqaRowIntKvLayout::I8I4), sliding: old.sliding };
            let native = mimo_cache_geometry(&cfg, 70, ranks, mixed, 1).unwrap();
            let record = mixed.full.record_bytes(cfg.full_kv_heads / ranks, 192, 128) as u64;
            for rank in 0..ranks {
                assert_eq!(native.ranks[rank].persistent_unit_bytes, 10 * 64 * record);
                assert!(native.ranks[rank].persistent_unit_bytes < legacy.ranks[rank].persistent_unit_bytes);
                assert_eq!(native.ranks[rank].active_state_per_sequence_bytes, legacy.ranks[rank].active_state_per_sequence_bytes);
                assert_eq!(native.ranks[rank].retained_mark_bytes, legacy.ranks[rank].retained_mark_bytes);
            }
            assert_ne!(mixed.prefix_identity(&cfg, ranks, Some(1), None), old.prefix_identity(&cfg, ranks, Some(1), None));
            let invalid = MimoKvFormats { sliding: Integer(GqaRowIntKvLayout::I4), ..mixed };
            assert!(mimo_cache_geometry(&cfg, 70, ranks, invalid, 1).is_err());
        }
    }

    #[test]
    fn mimo_bms_pages_add_headers_and_marks_carry_the_open_page_segment() {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, MimoServingKvLayout::Bms};
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        let old = MimoKvFormats::default();
        for ranks in [1, 2] {
            let legacy = mimo_cache_geometry(&cfg, 70, ranks, old, 1).unwrap();
            let heads = cfg.full_kv_heads / ranks;
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr] {
                let kv = MimoKvFormats { full: Bms(layout), sliding: old.sliding };
                let bms = mimo_cache_geometry(&cfg, 70, ranks, kv, 1).unwrap();
                let page = BmsPageLayout::gqa_rows(layout, heads, 192, 128, 64);
                let segment = 10 * 64 * 2 * layout.channels(heads, 192, 128) as u64;
                for rank in 0..ranks {
                    // Pool slope: the page stride (records + 4 headers) per BMS layer, per 64 rows.
                    assert_eq!(bms.ranks[rank].persistent_unit_bytes, 10 * page.stride() as u64);
                    assert_eq!(bms.ranks[rank].active_state_per_sequence_bytes, legacy.ranks[rank].active_state_per_sequence_bytes);
                    // Ring rows are 16 B records: the segment follows them with no padding.
                    assert_eq!(bms.ranks[rank].retained_mark_bytes, legacy.ranks[rank].retained_mark_bytes + segment);
                }
                assert_ne!(kv.prefix_identity(&cfg, ranks, Some(1), None), old.prefix_identity(&cfg, ranks, Some(1), None));
                let swa = MimoKvFormats { sliding: Bms(layout), ..kv };
                assert!(mimo_cache_geometry(&cfg, 70, ranks, swa, 1).is_err(), "sliding rings never hold BMS pages");
                // The split is per layer: BMS pages on the 10 full layers only, every ring in its own
                // format, charged exactly as with that ring beside a K1 full record.
                for sliding in [MimoKvLayout::Bf16, MimoKvLayout::Fp8, MimoKvLayout::I8] {
                    let ring = |full| mimo_cache_geometry(&cfg, 70, ranks, MimoKvFormats { full, sliding: sliding.into() }, 1).unwrap();
                    let (bms, k1) = (ring(Bms(layout)), ring(cuteafd_core::MimoServingKvLayout::Integer(layout.token_rows())));
                    for rank in 0..ranks {
                        assert_eq!(bms.ranks[rank].active_state_per_sequence_bytes, k1.ranks[rank].active_state_per_sequence_bytes,
                            "{sliding:?} rings");
                        assert_eq!(bms.ranks[rank].persistent_unit_bytes, 10 * page.stride() as u64, "full layers only");
                        assert_eq!(k1.ranks[rank].persistent_unit_bytes, 10 * 64 * page.record as u64);
                    }
                }
            }
        }
    }

    #[test]
    fn mimo_pro_records_partition_heads_while_rings_and_marks_keep_the_exact_window() {
        let cfg = full_mimo(mimo_pro_config(), 10, 60);
        for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
            (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
            let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
            let one = mimo_cache_geometry(&cfg, 70, 1, kv, 0).unwrap();
            let split = mimo_cache_geometry(&cfg, 70, 2, kv, 0).unwrap();
            assert_eq!(one.ranks[0].persistent_unit_bytes / 64, 28800);
            assert_eq!(split.placement, KvPlacement::PartitionedHeads);
            assert_eq!(
                split
                    .ranks
                    .iter()
                    .map(|r| r.persistent_unit_bytes)
                    .sum::<u64>(),
                one.ranks[0].persistent_unit_bytes
            );
            assert_eq!(one.ranks[0].active_state_per_sequence_bytes, 60 * 256 * record);
            assert_eq!(one.ranks[0].retained_mark_bytes, 60 * 128 * record);
            assert_eq!(
                mimo_cache_geometry(&cfg, 70, 1, MimoKvFormats::legacy(MimoKvLayout::Bf16, MimoKvLayout::Bf16), 0)
                    .unwrap()
                    .ranks[0]
                    .persistent_unit_bytes
                    / 64,
                51200
            );
        }
    }

    /// #438: the MTP drafter's per-row scratch, ids and index follow the boot decode capacity
    /// (as `MimoEngine` allocates them), and the SWA window must leave the capacity's rows free
    /// in its 256-row ring before any weight loads.
    #[test]
    fn mimo_mtp_owners_and_window_follow_the_decode_capacity() {
        use crate::families::mimo_v2::decode_graph::MimoDecodeCapacity::{M128, M64};
        let cfg = full_mimo(mimo_flash_config(), 9, 39);
        let kv = MimoKvFormats::legacy(MimoKvLayout::I8, MimoKvLayout::I8);
        let h = cfg.hidden as u64;
        for (decode, rows) in [(M64, 64u64), (M128, 128)] {
            let plain = mimo_cache_geometry_for(&cfg, 48, 2, kv, 0, decode).unwrap();
            let mtp = mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, decode).unwrap();
            assert_eq!(mtp.ranks[0].fixed_state_bytes - plain.ranks[0].fixed_state_bytes,
                12 * rows * h + (4 * rows * 4).max(256) + (rows * 4).max(256), "{rows}");
            // Only the drafter's fixed scratch widens; rings, marks and pages do not.
            let narrow = mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, M64).unwrap();
            assert_eq!(mtp.ranks[0].active_state_per_sequence_bytes, narrow.ranks[0].active_state_per_sequence_bytes);
            assert_eq!(mtp.ranks[0].retained_mark_bytes, narrow.ranks[0].retained_mark_bytes);
            assert_eq!(mtp.ranks[1], narrow.ranks[1]);
        }
        assert_eq!(mimo_cache_geometry(&cfg, 48, 2, kv, 3).unwrap(), mimo_cache_geometry_for(&cfg, 48, 2, kv, 3, M64).unwrap());
        // MiMo's programs fix a 128-row window, which leaves exactly 128 ring rows free: any
        // wider window is refused at planning time under `_m128` for its ring, before the
        // generic program-geometry check that `_m64` reports.
        assert_eq!(cfg.window, 128);
        let mut wide_window = cfg.clone();
        wide_window.window = 129;
        let narrow = mimo_cache_geometry_for(&wide_window, 48, 2, kv, 0, M64).unwrap_err();
        assert!(!narrow.to_string().contains("DECODE_ROWS"), "{narrow}");
        let error = mimo_cache_geometry_for(&wide_window, 48, 2, kv, 0, M128).unwrap_err();
        assert!(error.to_string().contains("DECODE_ROWS free rows"), "{error}");
    }

    #[test]
    fn mimo_flash_and_native_mtp_keep_lead_rank_only_history_costs() {
        let cfg = full_mimo(mimo_flash_config(), 9, 39);
        for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
            (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
            let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
            let plain = mimo_cache_geometry(&cfg, 48, 2, kv, 0).unwrap();
            let mtp = mimo_cache_geometry(&cfg, 48, 2, kv, 3).unwrap();
            assert_eq!(
                plain
                    .ranks
                    .iter()
                    .map(|r| r.persistent_unit_bytes)
                    .sum::<u64>()
                    / 64,
                12960
            );
            assert!(
                mtp.ranks[0].active_state_per_sequence_bytes
                    > plain.ranks[0].active_state_per_sequence_bytes
            );
            assert_eq!(mtp.ranks[1], plain.ranks[1]);
            assert_eq!(
                mtp.ranks[0].retained_mark_bytes - plain.ranks[0].retained_mark_bytes,
                (128 + 3 + 1) * cfg.hidden as u64 * 2
            );
            assert_eq!(
                mtp.ranks[0].active_state_per_sequence_bytes
                    - plain.ranks[0].active_state_per_sequence_bytes,
                3 * 256 * record + 256 * cfg.hidden as u64 * 2
            );
            assert_eq!(mtp.ranks[0].fixed_state_bytes, (3 << 20) + 1280);
        }
    }

    #[test]
    fn mimo_compact_swa_and_mtp_keep_hidden_history_bf16() {
        for config in [mimo_flash_config(), mimo_pro_config()] {
            let cfg = full_mimo(config, 2, 3);
            let mut identities = std::collections::HashSet::new();
            for (sliding, record) in [(MimoKvLayout::Bf16, 5120u64),
                (MimoKvLayout::I8, 2880), (MimoKvLayout::Fp8, 2720)] {
                let kv = MimoKvFormats::legacy(MimoKvLayout::I8, sliding);
                assert!(identities.insert(kv.prefix_identity(&cfg, 1, None, None)));
                for ranks in [1, 2] {
                    let target = mimo_cache_geometry(&cfg, cfg.layers, ranks, kv, 0).unwrap();
                    let mtp = mimo_cache_geometry(&cfg, cfg.layers, ranks, kv, 3).unwrap();
                    let rank_record = record / ranks as u64;
                    for rank in 0..ranks {
                        let a = target.ranks[rank];
                        assert_eq!(a.persistent_unit_bytes, 2 * 64 * cfg.full_kv_heads as u64 * 360 / ranks as u64);
                        assert_eq!(a.active_state_per_sequence_bytes, 3 * 256 * rank_record);
                        assert_eq!(a.retained_mark_bytes, 3 * 128 * rank_record);
                        if rank == 0 {
                            assert_eq!(mtp.ranks[rank].active_state_per_sequence_bytes - a.active_state_per_sequence_bytes,
                                3 * 256 * record + 256 * cfg.hidden as u64 * 2);
                            assert_eq!(mtp.ranks[rank].retained_mark_bytes - a.retained_mark_bytes,
                                (128 + 3 + 1) * cfg.hidden as u64 * 2);
                            assert_eq!(mtp.ranks[rank].fixed_state_bytes, 12 * 64 * cfg.hidden as u64 + 1280);
                        } else { assert_eq!(mtp.ranks[rank], a); }
                    }
                }
            }
        }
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

    #[test]
    fn plan_reports_target_cache_costs_without_inventing_context_or_serving_fit() {
        use crate::plan::testing::write_snapshot;
        use crate::plan::{plan, render, PlanOptions};
        let dir = tempfile::tempdir().unwrap();
        let mut config = mimo_pro_config();
        config["max_position_embeddings"] = json!(1 << 20);
        write_snapshot(dir.path(), &config, &[], Some(8));
        let report = plan(dir.path(), &PlanOptions::default()).unwrap();
        let requirements = report.cache_requirements.as_ref().unwrap();
        assert_eq!(requirements.checkpoint_max_context_tokens, Some(1 << 20));
        assert_eq!(requirements.requested_kv_floor_tokens, Some(2 << 20));
        assert_eq!(
            (requirements.concurrency, requirements.state_slots),
            (16, 16)
        );
        assert!(!requirements.compiled_index_extent_required);
        assert_eq!(requirements.target_only_layouts.len(), 2);
        assert!(requirements.unavailable_layouts.is_empty());
        let text = render(&report);
        assert!(text.contains("partitioned KV heads"));
        assert!(text.contains("storage costs only"));
        assert!(text.contains("runtime admission must also reserve actual weights"));

        let mut flash = glm5_flash_config(4);
        flash["text_config"]["max_position_embeddings"] = json!(1 << 20);
        write_snapshot(dir.path(), &flash, &[], None);
        let indexed = plan(dir.path(), &PlanOptions::default()).unwrap();
        let requirements = indexed.cache_requirements.as_ref().unwrap();
        assert!(requirements.compiled_index_extent_required);
        assert_eq!(requirements.target_only_layouts.len(), 2);
        assert!(requirements.unavailable_layouts.is_empty());
        assert!(
            render(&indexed).contains("serving manifest must provide the compiled index extent")
        );

        config
            .as_object_mut()
            .unwrap()
            .remove("max_position_embeddings");
        write_snapshot(dir.path(), &config, &[], Some(8));
        let absent = plan(dir.path(), &PlanOptions::default())
            .unwrap()
            .cache_requirements
            .unwrap();
        assert_eq!(absent.checkpoint_max_context_tokens, None);
        assert_eq!(absent.requested_kv_floor_tokens, Some(2 << 20));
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
        depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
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
