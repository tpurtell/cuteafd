/// Physical Spark world ceiling shared by planning, protocols and rank storage.
pub const MAX_SPARK_WORLD: usize = 8;
/// Alternating receive slots used by one serialized head-reduction sequence.
pub const HEAD_REDUCTION_PARITY_SLOTS: usize = 2;
// WaveReceipt uses one bit per physical rank.
const _: () = assert!(MAX_SPARK_WORLD <= u8::BITS as usize);

pub mod aot_sources;
pub mod tap_site;
pub use tap_site::TapSite;
pub mod paths;
#[cfg(target_os = "linux")]
pub mod aot_lock;
#[cfg(target_os = "linux")]
pub mod aot_gc;
#[cfg(target_os = "linux")]
pub mod aot_pin;
#[cfg(target_os = "linux")]
pub mod aot_publish;
#[cfg(target_os = "linux")]
pub mod aot_package;
pub mod safetensors;
mod prompt_limit;
pub use prompt_limit::PromptTooLong;
mod build_identity;
pub use build_identity::{build_identity, BuildIdentity};
pub mod aligned_device;
pub mod remote_arena;
pub mod test_tracing;
pub mod unqualified_work;
pub mod tp_units;
pub mod mxfp4_layouts;
pub mod dense_attention;
pub mod attention;
pub mod ffn_activation;
pub use ffn_activation::FfnActivation;
pub mod router;
pub use router::{
    router_select_grouped_cpu, router_select_grouped_live_cpu, validate_router_groups,
    RouterError, RouterGroupConfig, RouterScoreKind, RouterSelection, ROUTER_MAX_EXPERTS,
    ROUTER_MAX_ROWS, ROUTER_MAX_TOPK, ROUTER_NORM_EPS,
};
pub mod coordinator_programs;
pub mod expert_balance;
pub mod expert_cache;
pub mod expert_geometry;
pub mod expert_packages;
pub mod expert_usage;
pub mod spark_executions;
pub mod i6_row;
pub mod i8_row;
pub mod nvfp4_row;
pub mod reply_ref;
pub mod reply_ref_table;
pub mod spark_reply;
pub use spark_reply::SparkReplyFormat;
pub use spark_executions::{covering_export, DecodeExecution, ExecutionAdmissionError, ExecutionOwner,
    OwnerBytes, OwnerExtent, PrefillExecution, SparkExecutions, MAX_BUFFERED_PREFILL_UNITS, MAX_SPARK_DECODE_LANES};
pub use expert_packages::{ExpertPackage, ExpertPackageError};
pub use expert_geometry::{ergo_expert_input, ergo_spark_exl3_mode, expert_geometry, selected_expert_geometry, set_ergo_expert_input, ErgoExpertInput, requested_ergo_spark_exl3_mode, resolve_ergo_spark_exl3_mode, set_ergo_spark_exl3_mode, set_expert_geometry, spark_worker_intake_row_bytes, ErgoSparkExl3Mode, ErgoSparkExl3ModeError, ExpertActivation, ExpertGeometry, Exl3RowPolicy, Mxfp4SparkPackage, EXL3_CAPACITIES,
    NATIVE_EXPERT_HIDDEN_SIZES,
    ModelAdmissionResponse, RemoteEngramAdmissionOutcome, RuntimeSample, SparkEndpoint, SparkIngress, SparkRings, SparkRuntimeInventory, SparkSlice,
    nvfp4_wire_row_bytes, RouteStagingError, RouteStagingSize};
mod draft_history;
pub use draft_history::{clamped, CutRule, RoundCost, DraftControl, DraftHistory, DraftHistoryStats, DraftOutcome, DrafterSpec, HeadScore, PositionTrace,
    RequestTrace, RoundTrace, Track, TruncatedSource, TruncationReason, COPY_COLD_RATE, KEEP_CUT, NEURAL_COLD_RATE, PRIOR_STRENGTH, REQUEST_WINDOW,
    SERVER_WINDOW};
mod dspark_rng;
pub use dspark_rng::{DsparkRng, DsparkRngReservation};
mod target_sampling;
pub use target_sampling::{
    allocations as target_sampler_allocations, device_bytes as target_sampler_device_bytes,
    receipt_key as target_sampler_receipt_key, SamplerAllocation,
    TargetSamplingError, TargetSamplingParams, GREEDY_TEMPERATURE_EPS, MAX_TARGET_TEMPERATURE,
};
mod stop_policy;
pub use stop_policy::StopPolicy;
mod dspark_verify;
pub use dspark_verify::{verify_dspark_greedy, verify_dspark_greedy_policy, verify_dspark_greedy_vocab, GreedyVerification, MAX_DSPARK_PROPOSALS, V41_VERIFY_ROWS, V41_DECODE_CAPACITIES, V41_SPARK_DECODE_ROWS, V41_SPARK_MAX_DECODE_ROWS, V41_TARGET_CAPACITIES, V41_DRAFT_LEGACY_ROWS, V41_DRAFT_WIDE_ROWS, V41_MAX_REQUESTS, V41_MAX_DRAFT_MEMBERS, v41_lane_members, v41_draft_members, V41_VOCAB_ROWS, V41_WRITE_DESCRIPTOR_BYTES, V41_READ_DESCRIPTOR_BYTES};
mod engram;
pub mod kv_tier_sizing;
pub mod prefix;
pub mod serving_capacity;
pub mod concurrency;
pub mod launch_settings;
pub mod thermal;
pub mod push_outcome;
pub mod memory_layout;
pub mod memory_policy;
pub mod packed_head;
pub mod media;
pub use media::{AudioKey, ImageKey, MediaKey, MediaSpan};
pub use engram::{
    engram_column_primes, engram_column_ranges, EngramBatch, EngramError, EngramHashes,
    EngramHistory, EngramPrefillCursor, ENGRAM_COMPRESSED_VOCAB, ENGRAM_LAYERS, ENGRAM_ROWS,
};
mod attention_geometry;
mod constants;
mod debug_expert;
mod errors;
mod expert_batch;
mod expert_host_batch;
mod expert_route_plan;
mod ids;
mod kv_cache;
mod layerwave;
mod model;
mod node;
mod placement;
mod transport_metrics;

pub use attention_geometry::{
    DeepseekV4AttentionGeometry, DeepseekV4AttentionLayerPlan, DeepseekV4AttentionLayerSource,
    DeepseekV4AttentionPlan, DeepseekV4CompressedSelection,
};
pub use constants::{
    COORDINATOR_HOST, DEFAULT_MODEL_ID, DS4_COMPRESS_ROPE_THETA, DS4_DSPARK_BLOCK_SIZE,
    DS4_DSPARK_NOISE_TOKEN_ID, DS4_EXPERT_TP_WORLD_SIZE, DS4_FLASH_COMPRESS_RATIOS,
    DS4_FLASH_DSPARK_MARKOV_RANK, DS4_FLASH_HIDDEN_BF16_BYTES, DS4_FLASH_HIDDEN_SIZE,
    DS4_FLASH_MODEL_ID, DS4_FLASH_MOE_INTERMEDIATE_SIZE, DS4_FLASH_NUM_HIDDEN_LAYERS,
    DS4_FLASH_Q_LORA_RANK, DS4_FLASH_ROUTED_EXPERTS, DS4_FLASH_TOP_K, DS4_HC_EPS, DS4_HC_MULT,
    DS4_HC_SINKHORN_ITERS, DS4_HEAD_DIM, DS4_INDEX_HEADS, DS4_INDEX_HEAD_DIM, DS4_KV_HEADS,
    DS4_NUM_HASH_LAYERS, DS4_NUM_SHARED_EXPERTS, DS4_ORIGINAL_MAX_POSITION_EMBEDDINGS,
    DS4_O_LORA_RANK, DS4_PRO_COMPRESS_RATIOS, DS4_PRO_DSPARK_MARKOV_RANK,
    DS4_PRO_HIDDEN_BF16_BYTES, DS4_PRO_HIDDEN_SIZE, DS4_PRO_MOE_INTERMEDIATE_SIZE,
    DS4_PRO_NUM_HIDDEN_LAYERS, DS4_PRO_PREVIEW_MODEL_ID, DS4_PRO_Q_LORA_RANK,
    DS4_PRO_ROUTED_EXPERTS, DS4_PRO_TOP_K, DS4_QK_ROPE_HEAD_DIM, DS4_ROPE_BETA_FAST,
    DS4_ROPE_BETA_SLOW, DS4_ROPE_SCALING_FACTOR, DS4_ROPE_THETA, DS4_SLIDING_WINDOW, EXPERT_HOSTS,
    GLM52_COMPRESSED_DSA_BF16_BYTES_PER_TOKEN, GLM52_COMPRESSED_KV_BF16_BYTES_PER_TOKEN,
    GLM52_COMPRESSED_MAIN_MLA_BF16_BYTES_PER_TOKEN, GLM52_DSA_INDEXER_LAYERS,
    GLM52_DSA_INDEXER_LAYER_IDS, GLM52_DSA_INDEXER_LAYER_IDS_WITH_MTP, GLM52_DSA_INDEX_HEAD_DIM,
    GLM52_EXPANDED_DEBUG_KV_BF16_BYTES_PER_TOKEN, GLM52_FIRST_K_DENSE_REPLACE,
    GLM52_HIDDEN_BF16_BYTES, GLM52_HIDDEN_SIZE, GLM52_MLA_FP8_DS_BYTES_PER_TOKEN,
    GLM52_MLA_FP8_DS_SCALE_BYTES_PER_TOKEN, GLM52_MLA_KV_LORA_RANK, GLM52_MLA_MXFP4_BLOCK_SIZE,
    GLM52_MLA_MXFP4_CODE_BYTES_PER_TOKEN, GLM52_MLA_MXFP4_DS_BYTES_PER_TOKEN,
    GLM52_MLA_MXFP4_PADDING_BYTES_PER_TOKEN, GLM52_MLA_MXFP4_SCALE_BYTES_PER_TOKEN,
    GLM52_MLA_QK_ROPE_HEAD_DIM, GLM52_MLA_ROPE_THETA, GLM52_MTP_LAYER_ID, GLM52_NUM_HIDDEN_LAYERS,
    GLM52_NUM_MTP_LAYERS, GLM52_ROUTED_EXPERTS, GLM52_ROUTED_SCALING_FACTOR, GLM52_TOP_K,
    GLM52_TOTAL_LAYERS_WITH_MTP, SUPPORTED_MODEL_IDS,
};
pub use debug_expert::{
    ExpertRequest, ExpertRequestHeader, ExpertResponse, ExpertResponseHeader, ExpertRow,
    ExpertWaveMetadata, RouteEntry,
};
pub use errors::CuteafdError;
pub use expert_batch::{ExpertBatch, ExpertBatchRow};
pub use expert_host_batch::{
    ExpertBatchRoute, ExpertHostBatch, ExpertHostBatchRow, ExpertHostBatchSet,
    ExpertHostBatchSetAccumulation, HostRowToGlobalRowMap, PartialReconstructionPlan,
};
pub use expert_route_plan::{
    plan_completion_first_routes, plan_rolling_expert_row_packs, CompletionFirstRouteGroup,
    CompletionFirstRoutePlan, CompletionRoutePlanEntry, RollingExpertRowPackAccumulator,
    RollingExpertRowPackConfig, RollingExpertRowPackEmission, RollingExpertRowPackPlan,
};
pub use ids::{LayerId, PlacementVersion, PositionId, Priority, RequestId};
pub use kv_cache::{
    KvBackedBlock, KvCacheAllocator, KvCacheBackingStore, KvCacheConfig, KvCacheDType,
    KvCacheSnapshot, KvLayout, KvReservation, KvReservationState, KvWriteRecord, KvWriteState,
    MlaKvCacheRepresentation, canonical_kv_value, parse_single_kv, resolve_active_mla_draft_kv, ResolvedMlaDrafter,
    DsparkRingKvLayout, GqaKvFormat, GqaPagePlaneKvLayout,
    GqaPlaneKvLayout, GqaPlaneServingLayout, WindowedPlaneKvLayout, GqaRowKvLayout, GqaRowServingLayout, KvFormatError, MlaProgramRecordError, KvFormatSet,
    check_installed_programs, InstalledProgramErrors,
    KvPrecision, MimoKvLayout, MimoServingKvLayout, MlaKvFormat, MlaKvLayout, PhysicalKvLayout, MLA_FP8_SCALE_GROUP,
    MLA_LATENT_DIMS, MLA_ROPE_DIMS, DSPARK_RING_DIMS, DSPARK_RING_SCALE_GROUP, K2_MLA_KV_SERVING, GLM_FLASH_K2_MLA_KV_SERVING, require_p3c_kv_serving,
    KIMI_K2_MLA_KV_SERVING, HY4_K2_MLA_KV_SERVING, HY4_FLASH_K2_MLA_KV_SERVING, require_p3d_row_serving, require_p3d_kv_serving,
    geometry_fingerprint, DraftRecords, DraftSpecies, KvRecords, KvSplit, PrefixIdentity,
};
pub use kv_cache::{
    bms_mla_program_geometry, bms_mla_rope_fmt, bms_mla_staging_slot, require_bms_split_resume_sync,
    BmsSplitResumeNotSynced, MlaBmsAbiError, MlaBmsNames, MlaBmsProgram, MlaSealOwner, bms_seal_abi, bms_seal_entry_matches, bms_seal_from_name, bms_seal_name, bms_seal_names, bms_seal_scalar_kinds, bms_write_frontier, committed_seals, max_verify_drafts, prefill_seal_rows,
    prefill_seals, prefill_stages, prefill_unit_end, require_bms_exported, seal_page, BmsError, BmsEngineNotWired, BmsKernelsNotExported,
    BmsLaunchRows, BmsMarkSegment, BmsPreparedSealBanks, BmsSealList, KV_BMS_SEAL_FROM_MODE, KV_BMS_SEAL_FROM_POINTERS, KV_BMS_SEAL_FROM_SCALARS, KV_BMS_SEAL_FROM_STEM, KV_BMS_SEAL_MODE, KV_BMS_SEAL_POINTERS, KV_BMS_SEAL_SCALARS, KV_BMS_SEAL_STEM, KV_BMS_STAGING_SLOTS_OWNER, KV_BMS_WRITER_POINTERS,
    KV_BMS_MLA_OPEN_WRITE_POINTERS, KV_BMS_MLA_OPEN_WRITE_SCALARS, KV_BMS_MLA_OPEN_WRITE_STEM, KV_BMS_MLA_SEAL_FROM_POINTERS,
    KV_BMS_MLA_SEAL_FROM_STEM, KV_BMS_MLA_SEAL_POINTERS, KV_BMS_MLA_SEAL_STEM, KV_BMS_MLA_SLOT_ELEMENTS,
    bms_block_mean, BmsHeaderPlane, BmsPageLayout, BmsStaging, GqaBmsHeader, GqaBmsKvLayout, PrefillSeals, SealKvI4,
    KV_BMS_BLOCK_ROWS,
    KV_BMS_MLA_CHANNELS,
    KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ENTRY_BYTES, KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_UPLOAD_OWNER, KV_BMS_PREPARED_SEAL_ENTRY_BYTES, KV_BMS_SEAL_ROWS, KV_BMS_STAGING_OWNER,
};
pub use kv_cache::{
    KvByteRange, DraftIntKvLayout, DraftRing, GqaIntPlaneRecord, GqaIntRowRecord, GqaIntSection, GqaPlaneIntKvLayout,
    GqaRowIntKvLayout, KvIntCode, MlaIntKvLayout, MlaIntRecord, MlaIntRope, SwaIntKvLayout, KV_INT_GROUP,
    KV_INT_LAYOUT_VERSION, KV_INT_RECORD_ALIGN, KV_INT_ROPE_PAIR_ALIGN,
};
pub use kv_cache::{
    bms_rotates_k, bms_rotates_v, rht128_identity_digest, rht128_seed, rht128_sign_table_bytes,
    rht128_sign_words, rht128_sign_words_for_seed, Rht128ArenaIdentity, Rht128Error,
    Rht128LayerIdentity, Rht128LayerOffsets, Rht128LayerOwnership, Rht128LayerSpec, Rht128Role,
    Rht128TablePlan, RHT128_IDENTITY_DOMAIN, RHT128_SIGN_TABLES_OWNER, RHT128_SLICE_ALIGN,
    RHT128_UPSTREAM_OPERAND_ALIGN, RHT_BLOCK, RHT_LAYOUT_VERSION, RHT_SCALE_BITS, RHT_SEED_BASE,
    RHT_SEED_LAYER_STRIDE,
};
pub use layerwave::{
    admit_layerwaves_for_iteration, plan_prefill_chunks, plan_prefill_chunks_with_model,
    DecodeStep, GraphBucket, HiddenShape, KvBlockDescriptor, LayerWave, LayerWaveAdmission,
    LayerWaveMode, MtpVerifyBlock, PrefillChunk, PrefillChunkPolicy, RouteMetadataPlaceholder,
    RowSource, RowSourceKind,
};
pub use model::{
    AttentionKind, DType, ModelFacts, ModelVariant, TensorCatalog, TensorInfo, TensorRole,
};
pub use node::NodeRole;
pub use placement::{
    owner_for_expert, ExpertOwnerLookup, LoadPlan, PlacementPolicy, TensorAssignment,
};
pub use transport_metrics::{
    TransportCapabilities, TransportPrefillBandwidthMeasurement, TransportRttMeasurement,
};

#[cfg(test)]
mod tests;
