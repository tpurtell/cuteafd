//! Frozen shared contracts, exact checkpoint metadata validation, byte-exact extent planning,
//! `MagiMoeV1` C-ABI descriptors, `M2AF` wire framing, exact `other_bytes == 0` memory ledger,
//! and pure-Rust reference oracle math for the experimental `#1605` MAGI-2 482B NVFP4 AFD engine.

pub mod abi;
pub mod config;
pub mod extent_plan;
pub mod m2af;
pub mod memory_ledger;
pub mod oracle_math;
pub mod quant_attn;
pub mod safetensors_meta;

pub use abi::{
    required_scratch_bytes, AbiError, MagiMoeV1Descriptor, MagiMoeV1DeviceStatus,
    MagiMoeV1HeadRecord, MagiMoeV1RowSpan, MAGI_MOE_V1_ABI_VERSION, MAGI_MOE_VEC_ALIGN,
    MAGI_MOE_WEIGHT_ALIGN,
};
pub use config::{
    ArchConfig, CheckpointIndex, CoreError, DataProxyConfig, EvaluationConfig, IndexMetadata,
    Magi2Config, MhcConfig, MoeConfig, QuantizationConfig,
};
pub use extent_plan::{
    align_up_u64, ArenaKind, CopyExtent, DeviceRank, ExtentPlan, ExtentPlanError, HeadArenaLayout,
    HeadAssignment, RankArenaSummary,
};
pub use m2af::{
    M2afError, M2afExpectedFrame, M2afFifoValidator, M2afFrameKind, M2afHeader, M2afTrailer,
    M2AF_HEADER_BYTES, M2AF_MAGIC, M2AF_TRAILER_BYTES, M2AF_TRAILER_SENTINEL, M2AF_VERSION,
};
pub use memory_ledger::{
    AspectRatio, CompanionMode, DeviceMemoryLedger, HeadsRtxPolicy, MemoryCategory, NamedOwner,
    PlanError, PlacementRequest, ReconciliationReport, ResolutionPreset, Shard1Mode,
    StaticPlacementPlan, TrafficEstimate, WaveSchedule, WaveSlice, WorkloadSpec,
};
pub use quant_attn::{
    compute_smooth_k_mean_bf16, compute_smooth_k_sink_shift_f32, dequantize_qkv_fp8_e4m3_bf16,
    dequantize_qkv_nvfp4_bf16, quantize_qkv_fp8_e4m3_bf16, quantize_qkv_nvfp4_bf16,
    AttentionPrecision, Fp8PackedQkv, Nvfp4PackedQkv, QuantAttnError, FP8_DEFAULT_BLOCK_SIZE,
    NVFP4_ATTN_GROUP_SIZE, QUANT_ATTN_ABI_VERSION,
};
pub use safetensors_meta::{
    expected_shard1_schema, parse_header_from_path, parse_header_from_reader,
    validate_checkpoint_dir, validate_routed_shard_header, validate_shard1_header,
    CheckpointVerificationReport, ExpectedTensorSpec, SafetensorsDType, SafetensorsHeader,
    ShardDigestReport, TensorEntry, MAX_SAFETENSORS_HEADER_BYTES,
};
