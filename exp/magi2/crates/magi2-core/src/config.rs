//! Exact architecture, quantization, and shard-index configuration parsers and strict validators
//! for `DAGroup-PKU/RBA-MAGI-2-NVFP4` (`rev ddf6826bc5e078ad756cc45f6f259a1f2b8b8ed3`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use thiserror::Error;

// === Exact verified MAGI-2 & RBA-MAGI-2-NVFP4 architectural constants ===

pub const NUM_LAYERS: usize = 40;
pub const HIDDEN_SIZE: usize = 6144;
pub const HEAD_DIM: usize = 128;
pub const ROPE_DIM: usize = 96;
pub const ROPE_UNROTATED_DIM: usize = HEAD_DIM - ROPE_DIM; // 32
pub const NUM_HEADS_Q: usize = 64;
pub const NUM_HEADS_KV: usize = 8;
pub const NUM_STREAM: usize = 4;
pub const WIDE_HIDDEN_SIZE: usize = HIDDEN_SIZE * NUM_STREAM; // 24,576
pub const INTERMEDIATE_SIZE: usize = 16_384;
pub const VIDEO_IN_CHANNELS: usize = 48;
pub const AUDIO_IN_CHANNELS: usize = 64;
pub const TEXT_IN_CHANNELS: usize = 5120;
pub const NUM_MODALITIES: usize = 3;

pub const MM_LAYERS: [usize; 4] = [0, 1, 38, 39];
pub const MOE_LAYER_START: usize = 2;
pub const MOE_LAYER_END: usize = 37;
pub const NUM_MOE_LAYERS: usize = 36;

pub const NUM_MOE_HEADS: usize = 16;
pub const MOE_HEAD_DIM: usize = 512;
pub const EXPERTS_PER_HEAD: usize = 256;
pub const HEADS_PER_PART: usize = 2;
pub const EXPERTS_PER_PART: usize = EXPERTS_PER_HEAD * HEADS_PER_PART; // 512
pub const PARTS_PER_MOE_LAYER: usize = NUM_MOE_HEADS / HEADS_PER_PART; // 8
pub const TOP_K: usize = 8;
pub const ROUTE_SCALE: f32 = 5.16;
pub const EXPERT_INTERMEDIATE_SIZE: usize = 2048;
pub const SHARED_EXPERT_INTERMEDIATE_SIZE: usize = 2048;
pub const MODALITY_EXPERT_INTERMEDIATE_SIZE: usize = 2048;
pub const SPLIT_MERGE_INTERMEDIATE_SIZE: usize = 8192;

pub const GLOBAL_GAIN: f64 = 1024.0;
pub const NVFP4_GROUP_SIZE: usize = 16;
pub const NVFP4_BITS: u32 = 4;
pub const NUM_SHARDS: u16 = 37;

pub const EXPECTED_MODEL_TYPE: &str = "magi2";
pub const EXPECTED_TORCH_DTYPE: &str = "bfloat16";
pub const EXPECTED_QUANT_METHOD: &str = "nvfp4";
pub const EXPECTED_CONFIG_QUANT_FORMAT: &str = "nvfp4_e2m1_e4m3fn_swizzled_b16";
pub const EXPECTED_CONFIG_QUANT_VERSION: &str = "v1";
pub const EXPECTED_ELEMENT_FORMAT: &str = "ieee_e2m1_rne";
pub const EXPECTED_SCALE_FORMAT: &str = "float8_e4m3fn_cute_32x4x4_swizzled_as_uint8";
pub const EXPECTED_INDEX_FORMAT: &str = "magi2_nvfp4_v1";
pub const EXPECTED_SHARD_HEADER_FORMAT: &str = "rba_sm120_nvfp4_v1";
pub const EXPECTED_SHARD_HEADER_VARIANT: &str = "regular";
pub const EXPECTED_SHARD_HEADER_SCALE_LAYOUT: &str = "cute_32x4x4_swizzled";
pub const EXPECTED_SHARD_HEADER_SCALE_DTYPE: &str = "float8_e4m3fn_as_uint8";

// === Exact byte-level payload constants ===

pub const SHARD1_TENSOR_COUNT: usize = 784;
pub const SHARD1_F32_TENSOR_COUNT: usize = 480;
pub const SHARD1_BF16_TENSOR_COUNT: usize = 304;
pub const SHARD1_PAYLOAD_BYTES: u64 = 37_373_183_488;
pub const SHARD1_BF16_BYTES: u64 = 36_238_786_560; // 33.75 GiB exact
pub const SHARD1_F32_BYTES: u64 = 1_134_396_928;

pub const ROUTED_TENSORS_PER_LAYER: usize = PARTS_PER_MOE_LAYER * 4; // 32
pub const ROUTED_TENSOR_COUNT: usize = NUM_MOE_LAYERS * ROUTED_TENSORS_PER_LAYER; // 1,152
pub const TOTAL_INDEX_TENSOR_COUNT: usize = SHARD1_TENSOR_COUNT + ROUTED_TENSOR_COUNT; // 1,936

pub const GATE_UP_N: usize = 4096;
pub const GATE_UP_K: usize = 512;
pub const DOWN_N: usize = 512;
pub const DOWN_K: usize = 2048;

pub const GATE_UP_QWEIGHT_EXPERT_BYTES: u64 = (GATE_UP_N * (GATE_UP_K / 2)) as u64; // 1,048,576
pub const GATE_UP_SCALES_EXPERT_BYTES: u64 = (GATE_UP_N * (GATE_UP_K / 16)) as u64; // 131,072
pub const DOWN_QWEIGHT_EXPERT_BYTES: u64 = (DOWN_N * (DOWN_K / 2)) as u64; // 524,288
pub const DOWN_SCALES_EXPERT_BYTES: u64 = (DOWN_N * (DOWN_K / 16)) as u64; // 65,536

pub const ROUTED_EXPERT_BYTES: u64 = GATE_UP_QWEIGHT_EXPERT_BYTES
    + GATE_UP_SCALES_EXPERT_BYTES
    + DOWN_QWEIGHT_EXPERT_BYTES
    + DOWN_SCALES_EXPERT_BYTES; // 1,769,472 B

pub const GATE_UP_QWEIGHT_HEAD_BYTES: u64 = GATE_UP_QWEIGHT_EXPERT_BYTES * EXPERTS_PER_HEAD as u64; // 268,435,456
pub const GATE_UP_SCALES_HEAD_BYTES: u64 = GATE_UP_SCALES_EXPERT_BYTES * EXPERTS_PER_HEAD as u64; // 33,554,432
pub const DOWN_QWEIGHT_HEAD_BYTES: u64 = DOWN_QWEIGHT_EXPERT_BYTES * EXPERTS_PER_HEAD as u64; // 134,217,728
pub const DOWN_SCALES_HEAD_BYTES: u64 = DOWN_SCALES_EXPERT_BYTES * EXPERTS_PER_HEAD as u64; // 16,777,216

pub const ROUTED_HEAD_LAYER_BYTES: u64 = ROUTED_EXPERT_BYTES * EXPERTS_PER_HEAD as u64; // 452,984,832 (432 MiB)
pub const ROUTED_HEAD_ALL_LAYERS_BYTES: u64 = ROUTED_HEAD_LAYER_BYTES * NUM_MOE_LAYERS as u64; // 16,307,453,952 (15.1875 GiB)
pub const ROUTED_PART_LAYER_BYTES: u64 = ROUTED_HEAD_LAYER_BYTES * HEADS_PER_PART as u64; // 905,969,664 (864 MiB)
pub const ROUTED_PART_ALL_LAYERS_BYTES: u64 = ROUTED_PART_LAYER_BYTES * NUM_MOE_LAYERS as u64; // 32,614,907,904 (30.375 GiB)
pub const ROUTED_LAYER_BYTES: u64 = ROUTED_PART_LAYER_BYTES * PARTS_PER_MOE_LAYER as u64; // 7,247,757,312 (6.75 GiB)
pub const ROUTED_TOTAL_BYTES: u64 = ROUTED_LAYER_BYTES * NUM_MOE_LAYERS as u64; // 260,919,263,232 (243.0000 GiB)
pub const TOTAL_CHECKPOINT_PAYLOAD_BYTES: u64 = SHARD1_PAYLOAD_BYTES + ROUTED_TOTAL_BYTES; // 298,292,446,720 B

pub const ROUTER_WEIGHT_HEAD_LAYER_BYTES: u64 = (EXPERTS_PER_HEAD * MOE_HEAD_DIM * 4) as u64; // 524,288 B
pub const ROUTER_BIAS_HEAD_LAYER_BYTES: u64 = (EXPERTS_PER_HEAD * 4) as u64; // 1,024 B
pub const ROUTER_HEAD_LAYER_BYTES: u64 =
    ROUTER_WEIGHT_HEAD_LAYER_BYTES + ROUTER_BIAS_HEAD_LAYER_BYTES; // 525,312 B
pub const ROUTER_HEAD_ALL_LAYERS_BYTES: u64 = ROUTER_HEAD_LAYER_BYTES * NUM_MOE_LAYERS as u64; // 18,911,232 B (18.03515625 MiB)
pub const ROUTER_ALL_HEADS_ALL_LAYERS_BYTES: u64 =
    ROUTER_HEAD_ALL_LAYERS_BYTES * NUM_MOE_HEADS as u64; // 302,579,712 B

/// Returns true iff `layer_idx` is one of the 4 multimodal boundary dense layers `[0, 1, 38, 39]`.
pub const fn is_mm_layer(layer_idx: usize) -> bool {
    matches!(layer_idx, 0 | 1 | 38 | 39)
}

/// Returns true iff `layer_idx` is one of the 36 routed MultiHeadMoE layers `2..=37`.
pub const fn is_moe_layer(layer_idx: usize) -> bool {
    layer_idx >= MOE_LAYER_START && layer_idx <= MOE_LAYER_END
}

/// Returns the canonical shard filename for 1-based shard index `1..=37`.
pub fn shard_filename(shard_1based: u16) -> String {
    format!("model-{shard_1based:05}-of-{NUM_SHARDS:05}.safetensors")
}

/// Returns the canonical shard filename for routed MoE layer `L in 2..=37`.
pub fn routed_layer_shard_filename(layer_idx: usize) -> String {
    shard_filename(layer_idx as u16)
}

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("config validation failed: {0}")]
    InvalidConfig(String),
    #[error("quant_config disagreement: {0}")]
    QuantConfigMismatch(String),
    #[error("index validation failed: {0}")]
    InvalidIndex(String),
    #[error("safetensors header error in {shard}: {detail}")]
    InvalidSafetensors { shard: String, detail: String },
    #[error("checked u64 arithmetic overflow: {0}")]
    Overflow(&'static str),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Magi2Config {
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub base_model: String,
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub torch_dtype: String,
    pub arch_config: ArchConfig,
    #[serde(default)]
    pub evaluation_config: Option<EvaluationConfig>,
    pub quantization_config: QuantizationConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArchConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub intermediate_size: usize,
    pub mm_layers: Vec<usize>,
    pub use_multimodal_rope: bool,
    pub mhc_config: MhcConfig,
    pub moe_config: MoeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MhcConfig {
    pub num_stream: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub route_scale: f64,
    pub num_heads: usize,
    pub moe_layers: Vec<usize>,
    pub expert_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub modality_specific_expert_intermediate_size: usize,
    pub split_merge_intermediate_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationConfig {
    pub vae_stride: [usize; 3],
    pub z_dim: usize,
    pub num_inference_steps: usize,
    pub shift: f64,
    pub audio_shift: f64,
    pub data_proxy_config: DataProxyConfig,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub video_decoder: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DataProxyConfig {
    pub time_channel_dim: usize,
    pub audio_latent_fps: f64,
    pub time_pos_fps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub format: String,
    pub version: String,
    pub bits: u32,
    pub group_size: usize,
    pub element_format: String,
    pub scale_format: String,
    pub global_gain: f64,
    pub moe_layers_quantized: Vec<usize>,
    pub parts_per_moe_layer: usize,
    pub experts_per_part: usize,
    pub heads_per_part: usize,
    #[serde(default)]
    pub num_shards: u16,
    #[serde(default)]
    pub non_expert_shard: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckpointIndex {
    pub metadata: IndexMetadata,
    pub weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IndexMetadata {
    pub total_size: u64,
    pub format: String,
    pub quant_method: String,
    pub bits: u32,
    pub group_size: usize,
    pub global_gain: f64,
}

impl Magi2Config {
    /// Returns the canonical `DAGroup-PKU/RBA-MAGI-2-NVFP4` configuration for offline planning/tests.
    pub fn canonical() -> Self {
        let moe_layers: Vec<usize> = (MOE_LAYER_START..=MOE_LAYER_END).collect();
        Self {
            model_name: "RBA-MAGI-2-NVFP4".into(),
            base_model: "sand-ai/MAGI-2".into(),
            model_type: EXPECTED_MODEL_TYPE.into(),
            architectures: vec!["Magi2Transformer".into()],
            torch_dtype: EXPECTED_TORCH_DTYPE.into(),
            arch_config: ArchConfig {
                num_layers: NUM_LAYERS,
                hidden_size: HIDDEN_SIZE,
                head_dim: HEAD_DIM,
                num_heads_q: NUM_HEADS_Q,
                num_heads_kv: NUM_HEADS_KV,
                video_in_channels: VIDEO_IN_CHANNELS,
                audio_in_channels: AUDIO_IN_CHANNELS,
                text_in_channels: TEXT_IN_CHANNELS,
                intermediate_size: INTERMEDIATE_SIZE,
                mm_layers: MM_LAYERS.to_vec(),
                use_multimodal_rope: true,
                mhc_config: MhcConfig {
                    num_stream: NUM_STREAM,
                },
                moe_config: MoeConfig {
                    num_experts: EXPERTS_PER_HEAD,
                    top_k: TOP_K,
                    route_scale: ROUTE_SCALE as f64,
                    num_heads: NUM_MOE_HEADS,
                    moe_layers: moe_layers.clone(),
                    expert_intermediate_size: EXPERT_INTERMEDIATE_SIZE,
                    shared_expert_intermediate_size: SHARED_EXPERT_INTERMEDIATE_SIZE,
                    modality_specific_expert_intermediate_size: MODALITY_EXPERT_INTERMEDIATE_SIZE,
                    split_merge_intermediate_size: SPLIT_MERGE_INTERMEDIATE_SIZE,
                },
            },
            evaluation_config: Some(EvaluationConfig {
                vae_stride: [4, 16, 16],
                z_dim: VIDEO_IN_CHANNELS,
                num_inference_steps: 16,
                shift: 7.0,
                audio_shift: 3.0,
                data_proxy_config: DataProxyConfig {
                    time_channel_dim: 64,
                    audio_latent_fps: 43.066,
                    time_pos_fps: 5.0,
                },
                seed: 42,
                video_decoder: "turbo".into(),
            }),
            quantization_config: QuantizationConfig {
                quant_method: EXPECTED_QUANT_METHOD.into(),
                format: EXPECTED_CONFIG_QUANT_FORMAT.into(),
                version: EXPECTED_CONFIG_QUANT_VERSION.into(),
                bits: NVFP4_BITS,
                group_size: NVFP4_GROUP_SIZE,
                element_format: EXPECTED_ELEMENT_FORMAT.into(),
                scale_format: EXPECTED_SCALE_FORMAT.into(),
                global_gain: GLOBAL_GAIN,
                moe_layers_quantized: moe_layers,
                parts_per_moe_layer: PARTS_PER_MOE_LAYER,
                experts_per_part: EXPERTS_PER_PART,
                heads_per_part: HEADS_PER_PART,
                num_shards: NUM_SHARDS,
                non_expert_shard: shard_filename(1),
            },
        }
    }

    pub fn from_path(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|source| CoreError::Json {
            path: path.display().to_string(),
            source,
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Strict validation against all verified `RBA-MAGI-2-NVFP4` architectural and quantization contracts.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.model_type != EXPECTED_MODEL_TYPE {
            return Err(CoreError::InvalidConfig(format!(
                "expected model_type={EXPECTED_MODEL_TYPE:?}, got {:?}",
                self.model_type
            )));
        }
        if self.torch_dtype != EXPECTED_TORCH_DTYPE {
            return Err(CoreError::InvalidConfig(format!(
                "expected torch_dtype={EXPECTED_TORCH_DTYPE:?}, got {:?}",
                self.torch_dtype
            )));
        }
        let a = &self.arch_config;
        let expected_moe: Vec<usize> = (MOE_LAYER_START..=MOE_LAYER_END).collect();
        if a.num_layers != NUM_LAYERS
            || a.hidden_size != HIDDEN_SIZE
            || a.head_dim != HEAD_DIM
            || a.num_heads_q != NUM_HEADS_Q
            || a.num_heads_kv != NUM_HEADS_KV
            || a.video_in_channels != VIDEO_IN_CHANNELS
            || a.audio_in_channels != AUDIO_IN_CHANNELS
            || a.text_in_channels != TEXT_IN_CHANNELS
            || a.intermediate_size != INTERMEDIATE_SIZE
            || a.mm_layers != MM_LAYERS
            || !a.use_multimodal_rope
            || a.mhc_config.num_stream != NUM_STREAM
        {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported arch_config geometry: layers={} hidden={} head_dim={} q={} kv={} mm={:?} streams={}",
                a.num_layers, a.hidden_size, a.head_dim, a.num_heads_q, a.num_heads_kv, a.mm_layers, a.mhc_config.num_stream
            )));
        }
        // Verify partial 96/128 RoPE invariant: hidden_size / num_heads_q == 96
        if a.hidden_size / a.num_heads_q != ROPE_DIM {
            return Err(CoreError::InvalidConfig(format!(
                "expected FourierRope width hidden_size/num_heads_q={ROPE_DIM}, got {}",
                a.hidden_size / a.num_heads_q
            )));
        }
        let m = &a.moe_config;
        if m.num_experts != EXPERTS_PER_HEAD
            || m.top_k != TOP_K
            || (m.route_scale - ROUTE_SCALE as f64).abs() > 1e-6
            || m.num_heads != NUM_MOE_HEADS
            || m.moe_layers != expected_moe
            || m.expert_intermediate_size != EXPERT_INTERMEDIATE_SIZE
            || m.shared_expert_intermediate_size != SHARED_EXPERT_INTERMEDIATE_SIZE
            || m.modality_specific_expert_intermediate_size != MODALITY_EXPERT_INTERMEDIATE_SIZE
            || m.split_merge_intermediate_size != SPLIT_MERGE_INTERMEDIATE_SIZE
        {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported moe_config: experts={} top_k={} scale={} heads={} layers_len={}",
                m.num_experts, m.top_k, m.route_scale, m.num_heads, m.moe_layers.len()
            )));
        }
        self.quantization_config.validate()?;
        if let Some(eval) = &self.evaluation_config {
            if eval.vae_stride != [4, 16, 16] || eval.z_dim != VIDEO_IN_CHANNELS {
                return Err(CoreError::InvalidConfig(format!(
                    "expected vae_stride=[4,16,16] z_dim=48, got {:?} {}",
                    eval.vae_stride, eval.z_dim
                )));
            }
            if eval.data_proxy_config.time_channel_dim != 64 {
                return Err(CoreError::InvalidConfig(format!(
                    "expected time_channel_dim=64, got {}",
                    eval.data_proxy_config.time_channel_dim
                )));
            }
        }
        Ok(())
    }
}

impl QuantizationConfig {
    pub fn from_path(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let qc: Self = serde_json::from_str(&raw).map_err(|source| CoreError::Json {
            path: path.display().to_string(),
            source,
        })?;
        qc.validate()?;
        Ok(qc)
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        let expected_moe: Vec<usize> = (MOE_LAYER_START..=MOE_LAYER_END).collect();
        if self.quant_method != EXPECTED_QUANT_METHOD {
            return Err(CoreError::InvalidConfig(format!(
                "expected quant_method={EXPECTED_QUANT_METHOD:?}, got {:?}",
                self.quant_method
            )));
        }
        if self.format != EXPECTED_CONFIG_QUANT_FORMAT {
            return Err(CoreError::InvalidConfig(format!(
                "expected quant format={EXPECTED_CONFIG_QUANT_FORMAT:?}, got {:?}",
                self.format
            )));
        }
        if self.version != EXPECTED_CONFIG_QUANT_VERSION {
            return Err(CoreError::InvalidConfig(format!(
                "expected quant version={EXPECTED_CONFIG_QUANT_VERSION:?}, got {:?}",
                self.version
            )));
        }
        if self.bits != NVFP4_BITS || self.group_size != NVFP4_GROUP_SIZE {
            return Err(CoreError::InvalidConfig(format!(
                "expected bits={NVFP4_BITS} group_size={NVFP4_GROUP_SIZE}, got bits={} group_size={}",
                self.bits, self.group_size
            )));
        }
        if self.element_format != EXPECTED_ELEMENT_FORMAT {
            return Err(CoreError::InvalidConfig(format!(
                "expected element_format={EXPECTED_ELEMENT_FORMAT:?}, got {:?}",
                self.element_format
            )));
        }
        if self.scale_format != EXPECTED_SCALE_FORMAT {
            return Err(CoreError::InvalidConfig(format!(
                "expected scale_format={EXPECTED_SCALE_FORMAT:?}, got {:?}",
                self.scale_format
            )));
        }
        if (self.global_gain - GLOBAL_GAIN).abs() > 1e-9 {
            return Err(CoreError::InvalidConfig(format!(
                "expected global_gain={GLOBAL_GAIN}, got {}",
                self.global_gain
            )));
        }
        if self.moe_layers_quantized != expected_moe
            || self.parts_per_moe_layer != PARTS_PER_MOE_LAYER
            || self.experts_per_part != EXPERTS_PER_PART
            || self.heads_per_part != HEADS_PER_PART
        {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported MoE part layout: parts={} experts_per_part={} heads_per_part={}",
                self.parts_per_moe_layer, self.experts_per_part, self.heads_per_part
            )));
        }
        if self.num_shards != 0 && self.num_shards != NUM_SHARDS {
            return Err(CoreError::InvalidConfig(format!(
                "expected num_shards={NUM_SHARDS}, got {}",
                self.num_shards
            )));
        }
        if !self.non_expert_shard.is_empty() && self.non_expert_shard != shard_filename(1) {
            return Err(CoreError::InvalidConfig(format!(
                "expected non_expert_shard={}, got {}",
                shard_filename(1),
                self.non_expert_shard
            )));
        }
        Ok(())
    }

    pub fn validate_matches(&self, other: &Self) -> Result<(), CoreError> {
        if self.quant_method != other.quant_method
            || self.format != other.format
            || self.version != other.version
            || self.bits != other.bits
            || self.group_size != other.group_size
            || self.element_format != other.element_format
            || self.scale_format != other.scale_format
            || (self.global_gain - other.global_gain).abs() > 1e-9
            || self.moe_layers_quantized != other.moe_layers_quantized
            || self.parts_per_moe_layer != other.parts_per_moe_layer
            || self.experts_per_part != other.experts_per_part
            || self.heads_per_part != other.heads_per_part
        {
            return Err(CoreError::QuantConfigMismatch(
                "quant_config.json disagrees with config.json quantization_config".into(),
            ));
        }
        Ok(())
    }
}

impl CheckpointIndex {
    pub fn from_path(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let idx: Self = serde_json::from_str(&raw).map_err(|source| CoreError::Json {
            path: path.display().to_string(),
            source,
        })?;
        idx.validate()?;
        Ok(idx)
    }

    /// Strict validation of index-level `magi2_nvfp4_v1` metadata, 784 Shard-1 entries, and
    /// 1,152 routed entries across Shards 2..=37.
    pub fn validate(&self) -> Result<(), CoreError> {
        let m = &self.metadata;
        if m.format != EXPECTED_INDEX_FORMAT {
            return Err(CoreError::InvalidIndex(format!(
                "expected index metadata.format={EXPECTED_INDEX_FORMAT:?}, got {:?}",
                m.format
            )));
        }
        if m.quant_method != EXPECTED_QUANT_METHOD
            || m.bits != NVFP4_BITS
            || m.group_size != NVFP4_GROUP_SIZE
            || (m.global_gain - GLOBAL_GAIN).abs() > 1e-9
        {
            return Err(CoreError::InvalidIndex(format!(
                "unexpected index quant metadata: method={} bits={} group={} gain={}",
                m.quant_method, m.bits, m.group_size, m.global_gain
            )));
        }
        if m.total_size != TOTAL_CHECKPOINT_PAYLOAD_BYTES {
            return Err(CoreError::InvalidIndex(format!(
                "expected total_size={TOTAL_CHECKPOINT_PAYLOAD_BYTES}, got {}",
                m.total_size
            )));
        }
        if self.weight_map.len() != TOTAL_INDEX_TENSOR_COUNT {
            return Err(CoreError::InvalidIndex(format!(
                "expected {TOTAL_INDEX_TENSOR_COUNT} weight_map entries, got {}",
                self.weight_map.len()
            )));
        }

        let shard1 = shard_filename(1);
        let expected_s1 = crate::safetensors_meta::expected_shard1_schema();
        for name in expected_s1.keys() {
            match self.weight_map.get(name) {
                Some(shard) if shard == &shard1 => {}
                Some(shard) => {
                    return Err(CoreError::InvalidIndex(format!(
                        "Shard-1 tensor {name} mapped to wrong shard {shard}"
                    )));
                }
                None => {
                    return Err(CoreError::InvalidIndex(format!(
                        "missing Shard-1 tensor {name} in weight_map"
                    )));
                }
            }
        }

        for layer in MOE_LAYER_START..=MOE_LAYER_END {
            let expected_shard = routed_layer_shard_filename(layer);
            for part in 0..PARTS_PER_MOE_LAYER {
                for matrix in ["W_gate_up", "W_down"] {
                    for suffix in ["qweight", "scales_swizzled"] {
                        let key = format!(
                            "block.layers.{layer}.mlp.moe_mlp.{matrix}.part_{part}.{suffix}"
                        );
                        match self.weight_map.get(&key) {
                            Some(shard) if shard == &expected_shard => {}
                            Some(shard) => {
                                return Err(CoreError::InvalidIndex(format!(
                                    "routed tensor {key} mapped to {shard}, expected {expected_shard}"
                                )));
                            }
                            None => {
                                return Err(CoreError::InvalidIndex(format!(
                                    "missing routed tensor {key} in weight_map"
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_config_validates_and_byte_identities_hold() {
        let cfg = Magi2Config::canonical();
        cfg.validate().expect("canonical config must validate");
        assert_eq!(SHARD1_BF16_BYTES + SHARD1_F32_BYTES, SHARD1_PAYLOAD_BYTES);
        assert_eq!(SHARD1_PAYLOAD_BYTES, 37_373_183_488);
        assert_eq!(ROUTED_EXPERT_BYTES, 1_769_472);
        assert_eq!(ROUTED_HEAD_LAYER_BYTES, 452_984_832);
        assert_eq!(ROUTED_TOTAL_BYTES, 243u64 * (1u64 << 30));
        assert_eq!(TOTAL_CHECKPOINT_PAYLOAD_BYTES, 298_292_446_720);
        assert_eq!(ROUTER_HEAD_ALL_LAYERS_BYTES, 18_911_232);
        assert!(
            ((ROUTER_HEAD_ALL_LAYERS_BYTES as f64) / (1024.0 * 1024.0) - 18.03515625).abs()
                < 1e-12
        );
    }

    #[test]
    fn config_rejects_bad_gain_and_bad_format() {
        let mut cfg = Magi2Config::canonical();
        cfg.quantization_config.global_gain = 512.0;
        assert!(cfg.validate().is_err());

        let mut cfg2 = Magi2Config::canonical();
        cfg2.quantization_config.format = "mxfp4".into();
        assert!(cfg2.validate().is_err());

        let mut cfg3 = Magi2Config::canonical();
        cfg3.arch_config.num_heads_q = 32;
        assert!(cfg3.validate().is_err());
    }
}
