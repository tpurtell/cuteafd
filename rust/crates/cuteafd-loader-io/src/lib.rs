//! Layer 1A: checkpoint I/O, safetensors metadata, tokenizer, media preprocessing,
//! and format primitives. Independent of placement, planning, and model families.

pub mod catalog;
pub mod engram_tokenizer;
pub mod expert_reader;
pub mod formats;
pub mod media;
pub mod published_blob;
pub mod qwen;
pub mod routed_shape;
pub mod shared;
pub mod snapshot;
pub mod tensors;
pub mod tokenizer;
pub mod v41_image;

pub use catalog::{
    build_catalog, build_catalog_for_snapshot, classification_summary_markdown, read_json_file,
    read_model_facts, read_safetensors_metadata, JsonFileError, SafetensorsTensorMetadata,
};
pub use expert_reader::{
    EXL3_READ_BANKS, EXL3_READ_SCRATCH_FACTOR, EXPERT_READ_LANES, EXPERT_READ_WINDOW_BYTES,
};
pub use formats::attention_format::{
    native_deepseek_v4_attention_tensor_specs, validate_native_deepseek_v4_attention_catalog,
    NativeDeepseekV4AttentionCatalogSummary, NativeDeepseekV4AttentionTensorFamily,
    NativeDeepseekV4AttentionTensorSpec, NATIVE_ATTENTION_FP8_BLOCK,
};
pub use formats::dspark_format::{
    native_deepseek_v4_dspark_tensor_specs, validate_native_deepseek_v4_dspark_catalog,
    NativeDeepseekV4DsparkCatalogSummary, NativeDeepseekV4DsparkTensorSpec,
};
pub use formats::exl3_format::{
    exl3_expert, exl3_expert_trellis_bits, exl3_projection_trellis_bits,
    exl3_trellis_bits_for_recipe, is_deepseek_v4_exl3_recipe, is_deepseek_v4_mixed_exl3_recipe,
    validate_exl3_expert_catalog, Exl3CatalogSummary, Exl3Expert, Exl3Projection,
    Exl3ProjectionKind, Exl3Tp4ResidentGeometry, DEEPSEEK_V4_EXL3_CODEBOOK,
    DEEPSEEK_V4_EXL3_RECIPE, DEEPSEEK_V4_EXL3_RECIPE_K3_V4,
    DEEPSEEK_V4_EXL3_RECIPE_MIXED_K2_K3_V1, DEEPSEEK_V4_EXL3_RECIPE_V2, DEEPSEEK_V4_EXL3_RECIPE_V3,
    DEEPSEEK_V4_EXL3_RECIPE_V4, DEEPSEEK_V4_EXL3_SCHEMA, DEEPSEEK_V4_EXL3_SCHEMA_VERSION,
    DEEPSEEK_V4_EXL3_SOURCE_FORMAT, DEEPSEEK_V4_EXL3_T12_LUT_BYTES,
    DEEPSEEK_V4_EXL3_TENSOR_FORMAT, DEEPSEEK_V4_EXL3_TRELLIS_BITS, EXLLAMAV3_REPOSITORY,
    EXLLAMAV3_REVISION, EXLLAMAV3_SOURCE_TREE_SHA256,
};
pub use formats::exl3_storage::Exl3Codebook;
pub use formats::expert_format::{
    native_fp4_expert, validate_native_fp4_expert_catalog, NativeFp4CatalogSummary,
    NativeFp4Expert, NativeFp4Projection, NativeFp4ProjectionKind, NativeFp4TpExpertShard,
    NativeFp4TpProjectionShard, NativeFp4TpTensorWindow, NATIVE_FP4_K_BLOCK,
};
pub use formats::mapped_table::lookahead::{LookaheadHandle, UnitPlan as TableUnitPlan};
pub use formats::mapped_table::{
    mapped_table_stats, mapped_table_stats_with_intervals, Fitq2MappedTableEncoding, GatherFailure,
    GatherLease, GatherPool, GatherPoll, GatherReport, GatherTicket, GatherTiming, GatherWorker,
    MappedFitq2Table, MappedRows, MappedTable, MappedTableError, MappedTableStatsReader,
    PendingGather, RowFormat, SparkTableRead, SparkTableReader, SpotCheckTable, TablePart,
    TableStats, TableStatsSnapshot, WarmReport,
};
pub use routed_shape::RoutedExpertShape;
pub use snapshot::{
    default_hf_home, empty_catalog_for_snapshot, installed_drafter_snapshot, model_cache_dir,
    resolve_snapshot, resolve_snapshot_at_revision, SnapshotResolution,
};
pub use tensors::{
    dtype_byte_width, load_tensor_bytes, load_tensor_bytes_with_options, load_tensor_rows,
    load_tensor_rows_with_options, read_tensor_bytes_into, read_tensor_bytes_into_with_options,
    read_tensor_row_prefix_into, read_tensor_row_prefix_into_with_options,
    read_tensor_row_window_into, read_tensor_row_window_into_with_options, read_tensor_rows_into,
    read_tensor_rows_into_with_options, LoadedTensor, LoadedTensorRows, LoadedTensorRowsSummary,
    LoadedTensorSummary, TensorLoadOptions,
};
pub use tokenizer::{
    cached_tokenizer, decode_tokenizer_ids, encode_tokenizer_prompt, encode_tokenizer_text,
    streaming_token_decoder, LiteralSpans, LiteralTokens, LoadedTokenizer, PromptEncodingError,
    StreamingTokenDecoder, TokenizerDecodeSummary, TokenizerEncodingSummary,
};
pub use v41_image::{
    V41Image, V41ImageGrid, V41ImageSpan, V41ImageTokenType, V41VisionPrompt, V41_IMAGE_TOKEN_ID,
    V41_MAX_IMAGES,
};

pub use engram_tokenizer::EngramTokenMap;
