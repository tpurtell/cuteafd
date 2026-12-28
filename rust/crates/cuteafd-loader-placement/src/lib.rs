//! Layer 1B: checkpoint parsing, admission placement solver, push-load,
//! EXL3/NVFP4/FP8 expert catalogs & residency, and shared serving-capacity geometry.

pub mod families;
pub mod family_options;
pub mod formats;
pub mod kda;
pub mod media;
pub mod placement;
pub mod plan;
pub mod push_load;
pub mod serving_capacity;
pub mod shared;

pub use families::deepseek_v41::engram_gather::{
    EngramGatherLease, EngramGatherPoll, EngramGatherTicket, EngramGatherTiming, EngramGatherer,
    EngramStagingError, EngramStagingShape, ENGRAM_DEVICE_ROW_BYTES,
};
pub use families::deepseek_v41::engram_lookahead::EngramLookahead;
pub use families::deepseek_v41::engram_pipeline::{
    configure_engram_tables_with_placement, EngramPipeline, EngramRequestTokens, EngramWave,
    SparkEngramReaderFactory,
};
pub use families::deepseek_v41::engram_prefetch::{
    EngramEncoding, EngramTable, SparkEngramRead, SparkEngramReader, SpotCheckTable,
};
pub use families::deepseek_v41::engram_staging::{EngramBatchStaging, EngramGatherView};
pub use families::deepseek_v41::v41_catalog::{
    fitq2::{V41Fitq2Catalog, V41Fitq2VisionMatrix},
    fp8_catalog_with_checkpoint, read_official_v41_catalog, read_official_v41_engram_catalog,
    read_official_v41_role_catalog, read_official_v41_spark_catalog, OfficialV41Catalog,
    V41CoordinatorTensorReader, V41StorageBudget, V41Tensor, V41TensorPlacement,
};
/// Family-neutral alias for the shared routed-expert catalog used across all MoE families
/// (historically named [`OfficialV41Catalog`] when DeepSeek V4.1 was the sole consumer).
pub type ExpertCatalog = OfficialV41Catalog;
pub use families::deepseek_v41::v41_config::{
    read_official_v41_config, OfficialV41Config, V41QuantizationConfig, V41RopeScaling,
    V41TextConfig, V41VisionConfig,
};
pub use families::deepseek_v41::v41_exl3::{
    fitq_decoder_pair, V41Exl3Manifest, V41Exl3Naming, V41Exl3Projection, V41Exl3ProjectionKind,
};
pub use families::deepseek_v41::v41_exl3_residency::{
    ExpertOutputNormDescriptor, V41Exl3Layer, V41Exl3Load, V41Exl3Residency,
    V41Exl3ResidentBuffer,
};
pub use families::deepseek_v41::v41_exl3_staging::{V41Exl3TensorGather, V41Exl3TensorSlice};
pub use families::deepseek_v41::v41_expert_staging::{V41ExpertSelection, V41ExpertStaging};
pub use families::deepseek_v41::v41_nvfp4::{
    is_v41_nvfp4_publication, read_v41_nvfp4_contract, V41Nvfp4Contract, V41Nvfp4ExpertLayout,
};
pub use families::deepseek_v41::v41_nvfp4_staging::{V41Nvfp4Staging, V41_NVFP4_STAGING_SLOTS};
