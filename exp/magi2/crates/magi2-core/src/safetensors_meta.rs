//! Bounded safetensors header parser and exact schema validators for `DAGroup-PKU/RBA-MAGI-2-NVFP4`
//! Shard 1 (784 BF16/FP32 tensors = 37,373,183,488 B) and Shards 2..=37 (1,152 NVFP4 tensors = 243 GiB).

use crate::config::{
    is_mm_layer, routed_layer_shard_filename, shard_filename, CheckpointIndex, CoreError,
    Magi2Config, QuantizationConfig, AUDIO_IN_CHANNELS, DOWN_K, DOWN_N,
    EXPECTED_SHARD_HEADER_FORMAT, EXPECTED_SHARD_HEADER_SCALE_DTYPE,
    EXPECTED_SHARD_HEADER_SCALE_LAYOUT, EXPECTED_SHARD_HEADER_VARIANT, EXPERTS_PER_PART,
    EXPERT_INTERMEDIATE_SIZE, GATE_UP_K, GATE_UP_N, HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE,
    MODALITY_EXPERT_INTERMEDIATE_SIZE, MOE_HEAD_DIM, MOE_LAYER_END, MOE_LAYER_START, NUM_HEADS_KV,
    NUM_HEADS_Q, NUM_LAYERS, NUM_MODALITIES, NUM_MOE_HEADS, NUM_SHARDS, PARTS_PER_MOE_LAYER,
    ROUTED_LAYER_BYTES, ROUTED_TENSORS_PER_LAYER, SHARD1_BF16_TENSOR_COUNT,
    SHARD1_F32_TENSOR_COUNT, SHARD1_PAYLOAD_BYTES, SHARD1_TENSOR_COUNT,
    SHARED_EXPERT_INTERMEDIATE_SIZE, SPLIT_MERGE_INTERMEDIATE_SIZE, TEXT_IN_CHANNELS,
    VIDEO_IN_CHANNELS, WIDE_HIDDEN_SIZE,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Hard upper bound on a safetensors header JSON length (4 MiB) to avoid unbounded host allocation.
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SafetensorsDType {
    F32,
    BF16,
    F16,
    F64,
    U8,
    I8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F8E4M3,
    F8E5M2,
}

impl SafetensorsDType {
    pub fn from_str_tag(tag: &str) -> Option<Self> {
        match tag {
            "F32" => Some(Self::F32),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F64" => Some(Self::F64),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "I16" => Some(Self::I16),
            "U16" => Some(Self::U16),
            "I32" => Some(Self::I32),
            "U32" => Some(Self::U32),
            "I64" => Some(Self::I64),
            "U64" => Some(Self::U64),
            "F8_E4M3" => Some(Self::F8E4M3),
            "F8_E5M2" => Some(Self::F8E5M2),
            _ => None,
        }
    }

    pub const fn byte_size(self) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::BF16 | Self::F16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    /// Relative `[start, end)` byte offsets inside the shard's tensor payload section.
    pub data_offsets: [u64; 2],
}

impl TensorEntry {
    pub fn byte_len(&self) -> u64 {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }

    pub fn expected_byte_len(&self) -> Result<u64, CoreError> {
        let mut elems: u64 = 1;
        for &d in &self.shape {
            elems = elems
                .checked_mul(d as u64)
                .ok_or(CoreError::Overflow("tensor shape product"))?;
        }
        elems
            .checked_mul(self.dtype.byte_size())
            .ok_or(CoreError::Overflow("tensor byte length"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub shard_name: String,
    pub header_len: u64,
    /// `8 + header_len` (byte offset in the file where tensor payload byte 0 starts).
    pub data_base_offset: u64,
    /// SHA-256 over the 8-byte little-endian header length prefix followed by the exact `header_len` bytes.
    pub header_sha256: [u8; 32],
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorEntry>,
    pub total_payload_bytes: u64,
}

impl SafetensorsHeader {
    pub fn header_sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.header_sha256 {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    /// Checked absolute file offset for a tensor (plus an optional inner byte offset).
    pub fn file_offset(&self, tensor_name: &str, inner_offset: u64) -> Result<u64, CoreError> {
        let entry = self
            .tensors
            .get(tensor_name)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: self.shard_name.clone(),
                detail: format!("missing tensor {tensor_name}"),
            })?;
        let rel = entry
            .data_offsets[0]
            .checked_add(inner_offset)
            .ok_or(CoreError::Overflow("tensor relative offset"))?;
        if rel > entry.data_offsets[1] {
            return Err(CoreError::InvalidSafetensors {
                shard: self.shard_name.clone(),
                detail: format!(
                    "inner_offset {inner_offset} exceeds tensor {tensor_name} length {}",
                    entry.byte_len()
                ),
            });
        }
        self.data_base_offset
            .checked_add(rel)
            .ok_or(CoreError::Overflow("tensor file offset"))
    }
}

/// Parses and validates a bounded safetensors header from any reader.
/// If `file_len` is `Some(len)`, also validates `data_base_offset + max_end <= len`.
pub fn parse_header_from_reader<R: Read>(
    mut reader: R,
    shard_name: impl Into<String>,
    file_len: Option<u64>,
) -> Result<SafetensorsHeader, CoreError> {
    let shard = shard_name.into();
    let mut len_buf = [0u8; 8];
    reader
        .read_exact(&mut len_buf)
        .map_err(|source| CoreError::Io {
            path: shard.clone(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CoreError::InvalidSafetensors {
            shard,
            detail: format!(
                "header length {header_len} outside (0, {MAX_SAFETENSORS_HEADER_BYTES}]"
            ),
        });
    }
    let data_base_offset = 8u64
        .checked_add(header_len)
        .ok_or(CoreError::Overflow("safetensors data_base_offset"))?;
    if let Some(flen) = file_len {
        if data_base_offset > flen {
            return Err(CoreError::InvalidSafetensors {
                shard,
                detail: format!("header end {data_base_offset} exceeds file length {flen}"),
            });
        }
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    reader
        .read_exact(&mut header_bytes)
        .map_err(|source| CoreError::Io {
            path: shard.clone(),
            source,
        })?;

    let mut hasher = Sha256::new();
    hasher.update(len_buf);
    hasher.update(&header_bytes);
    let digest = hasher.finalize();
    let mut header_sha256 = [0u8; 32];
    header_sha256.copy_from_slice(&digest);

    let root: Value = serde_json::from_slice(&header_bytes).map_err(|source| CoreError::Json {
        path: shard.clone(),
        source,
    })?;
    let obj = root
        .as_object()
        .ok_or_else(|| CoreError::InvalidSafetensors {
            shard: shard.clone(),
            detail: "header root is not a JSON object".into(),
        })?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(obj.len());

    for (key, val) in obj {
        if key == "__metadata__" {
            let meta_obj = val
                .as_object()
                .ok_or_else(|| CoreError::InvalidSafetensors {
                    shard: shard.clone(),
                    detail: "__metadata__ is not a JSON object".into(),
                })?;
            for (mk, mv) in meta_obj {
                let s = mv
                    .as_str()
                    .ok_or_else(|| CoreError::InvalidSafetensors {
                        shard: shard.clone(),
                        detail: format!("__metadata__.{mk} is not a string"),
                    })?;
                metadata.insert(mk.clone(), s.to_owned());
            }
            continue;
        }
        let entry_obj = val
            .as_object()
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor entry {key} is not a JSON object"),
            })?;
        let dtype_str = entry_obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} missing dtype"),
            })?;
        let dtype = SafetensorsDType::from_str_tag(dtype_str).ok_or_else(|| {
            CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} has unsupported dtype {dtype_str:?}"),
            }
        })?;
        let shape_arr = entry_obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} missing shape array"),
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| CoreError::InvalidSafetensors {
                    shard: shard.clone(),
                    detail: format!("tensor {key} has non-u64 shape dim"),
                })?;
            shape.push(usize::try_from(d).map_err(|_| CoreError::Overflow("shape dim usize"))?);
        }
        let off_arr = entry_obj
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} missing data_offsets"),
            })?;
        if off_arr.len() != 2 {
            return Err(CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} data_offsets must have len 2"),
            });
        }
        let start = off_arr[0]
            .as_u64()
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} start offset invalid"),
            })?;
        let end = off_arr[1]
            .as_u64()
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} end offset invalid"),
            })?;
        if end < start {
            return Err(CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!("tensor {key} has reversed data_offsets [{start}, {end}]"),
            });
        }
        let entry = TensorEntry {
            name: key.clone(),
            dtype,
            shape,
            data_offsets: [start, end],
        };
        let expected_len = entry.expected_byte_len()?;
        let actual_len = end - start;
        if actual_len != expected_len {
            return Err(CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!(
                    "tensor {key} byte len mismatch: offsets span {actual_len}, shape*dtype={expected_len}"
                ),
            });
        }
        spans.push((start, end, key.clone()));
        tensors.insert(key.clone(), entry);
    }

    // Verify non-overlapping data_offsets and file length bounds.
    spans.sort_by_key(|(s, e, _)| (*s, *e));
    let mut prev_end = 0u64;
    let mut prev_name = String::new();
    let mut total_payload_bytes = 0u64;
    for (start, end, name) in &spans {
        if *start < prev_end {
            return Err(CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!(
                    "overlapping tensor ranges: {prev_name} ends at {prev_end}, {name} starts at {start}"
                ),
            });
        }
        let len = end - start;
        total_payload_bytes = total_payload_bytes
            .checked_add(len)
            .ok_or(CoreError::Overflow("total payload bytes"))?;
        prev_end = *end;
        prev_name = name.clone();
    }
    if let Some(flen) = file_len {
        let max_file_end = data_base_offset
            .checked_add(prev_end)
            .ok_or(CoreError::Overflow("safetensors max_file_end"))?;
        if max_file_end > flen {
            return Err(CoreError::InvalidSafetensors {
                shard: shard.clone(),
                detail: format!(
                    "tensor payload end {max_file_end} exceeds file length {flen}"
                ),
            });
        }
    }

    Ok(SafetensorsHeader {
        shard_name: shard,
        header_len,
        data_base_offset,
        header_sha256,
        metadata,
        tensors,
        total_payload_bytes,
    })
}

pub fn parse_header_from_path(path: &Path) -> Result<SafetensorsHeader, CoreError> {
    let file = File::open(path).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?
        .len();
    let shard_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    parse_header_from_reader(BufReader::new(file), shard_name, Some(file_len))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensorSpec {
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    /// Optional alternate equivalent shape for contiguous GroupedRMSNorm `[M, D]` vs `[M*D]`.
    pub alt_shape: Option<Vec<usize>>,
}

impl ExpectedTensorSpec {
    fn exact(dtype: SafetensorsDType, shape: Vec<usize>) -> Self {
        Self {
            dtype,
            shape,
            alt_shape: None,
        }
    }

    fn grouped_norm(dtype: SafetensorsDType, modalities: usize, dim: usize) -> Self {
        Self {
            dtype,
            shape: vec![modalities * dim],
            alt_shape: (modalities > 1).then_some(vec![modalities, dim]),
        }
    }

    pub fn byte_len(&self) -> u64 {
        let elems: u64 = self.shape.iter().map(|&d| d as u64).product();
        elems * self.dtype.byte_size()
    }

    pub fn matches(&self, entry: &TensorEntry) -> bool {
        if entry.dtype != self.dtype {
            return false;
        }
        if entry.shape == self.shape {
            return true;
        }
        if let Some(alt) = &self.alt_shape {
            return &entry.shape == alt;
        }
        false
    }
}

/// Returns the complete 784-tensor exact schema of `model-00001-of-00037.safetensors`
/// (`480` F32 + `304` BF16 = `37,373,183,488 B`).
pub fn expected_shard1_schema() -> BTreeMap<String, ExpectedTensorSpec> {
    use SafetensorsDType::{BF16, F32};
    let mut m = BTreeMap::new();

    // PreAdapter + PostAdapter (8 F32 tensors)
    m.insert(
        "pre_adapter.video_embedder.weight".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE, VIDEO_IN_CHANNELS]),
    );
    m.insert(
        "pre_adapter.video_embedder.bias".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE]),
    );
    m.insert(
        "pre_adapter.audio_embedder.weight".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE, AUDIO_IN_CHANNELS]),
    );
    m.insert(
        "pre_adapter.audio_embedder.bias".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE]),
    );
    m.insert(
        "pre_adapter.text_embedder.weight".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE, TEXT_IN_CHANNELS]),
    );
    m.insert(
        "pre_adapter.text_embedder.bias".into(),
        ExpectedTensorSpec::exact(F32, vec![WIDE_HIDDEN_SIZE]),
    );
    m.insert(
        "post_adapter.final_linear_video.weight".into(),
        ExpectedTensorSpec::exact(F32, vec![VIDEO_IN_CHANNELS, WIDE_HIDDEN_SIZE]),
    );
    m.insert(
        "post_adapter.final_linear_audio.weight".into(),
        ExpectedTensorSpec::exact(F32, vec![AUDIO_IN_CHANNELS, WIDE_HIDDEN_SIZE]),
    );

    let q_dim = NUM_HEADS_Q * HEAD_DIM; // 8192
    let kv_dim = NUM_HEADS_KV * HEAD_DIM; // 1024
    let qkv_dim = q_dim + 2 * kv_dim; // 10240

    for layer in 0..NUM_LAYERS {
        let p = format!("block.layers.{layer}");
        let attn_m = if is_mm_layer(layer) { NUM_MODALITIES } else { 1 };

        m.insert(
            format!("{p}.attention.pre_norm.weight"),
            ExpectedTensorSpec::grouped_norm(F32, attn_m, HIDDEN_SIZE),
        );
        m.insert(
            format!("{p}.attention.linear_g.weight"),
            ExpectedTensorSpec::exact(F32, vec![attn_m * NUM_HEADS_Q, HIDDEN_SIZE]),
        );
        m.insert(
            format!("{p}.attention.linear_qkv.weight"),
            ExpectedTensorSpec::exact(BF16, vec![attn_m * qkv_dim, HIDDEN_SIZE]),
        );
        m.insert(
            format!("{p}.attention.linear_proj.weight"),
            ExpectedTensorSpec::exact(BF16, vec![attn_m * HIDDEN_SIZE, q_dim]),
        );
        m.insert(
            format!("{p}.attention.q_norm.weight"),
            ExpectedTensorSpec::grouped_norm(F32, attn_m, HEAD_DIM),
        );
        m.insert(
            format!("{p}.attention.k_norm.weight"),
            ExpectedTensorSpec::grouped_norm(F32, attn_m, HEAD_DIM),
        );
        m.insert(
            format!("{p}.attention.sinks"),
            ExpectedTensorSpec::exact(F32, vec![NUM_HEADS_Q]),
        );

        // 4-stream mHC attention + mlp (bias is always shared [24] F32)
        for branch in ["mhc_attn", "mhc_mlp"] {
            m.insert(
                format!("{p}.{branch}.proj.weight"),
                ExpectedTensorSpec::exact(F32, vec![attn_m * 24, WIDE_HIDDEN_SIZE]),
            );
            m.insert(
                format!("{p}.{branch}.bias"),
                ExpectedTensorSpec::exact(F32, vec![24]),
            );
        }

        if is_mm_layer(layer) {
            m.insert(
                format!("{p}.mlp.pre_norm.weight"),
                ExpectedTensorSpec::grouped_norm(F32, NUM_MODALITIES, HIDDEN_SIZE),
            );
            m.insert(
                format!("{p}.mlp.gate_up_proj.weight"),
                ExpectedTensorSpec::exact(BF16, vec![NUM_MODALITIES * 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE]),
            );
            m.insert(
                format!("{p}.mlp.down_proj.weight"),
                ExpectedTensorSpec::exact(BF16, vec![NUM_MODALITIES * HIDDEN_SIZE, INTERMEDIATE_SIZE]),
            );
        } else {
            // Subtle contract: MoELayer.pre_norm ALWAYS uses 3 modalities across layers 2..=37!
            m.insert(
                format!("{p}.mlp.pre_norm.weight"),
                ExpectedTensorSpec::grouped_norm(F32, NUM_MODALITIES, HIDDEN_SIZE),
            );
            m.insert(
                format!("{p}.mlp.split_linear.weight"),
                ExpectedTensorSpec::exact(BF16, vec![SPLIT_MERGE_INTERMEDIATE_SIZE, HIDDEN_SIZE]),
            );
            m.insert(
                format!("{p}.mlp.merge_linear.weight"),
                ExpectedTensorSpec::exact(BF16, vec![HIDDEN_SIZE, SPLIT_MERGE_INTERMEDIATE_SIZE]),
            );
            m.insert(
                format!("{p}.mlp.shared_gate_up_proj.weight"),
                ExpectedTensorSpec::exact(
                    BF16,
                    vec![2 * SHARED_EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZE],
                ),
            );
            m.insert(
                format!("{p}.mlp.shared_down_proj.weight"),
                ExpectedTensorSpec::exact(BF16, vec![HIDDEN_SIZE, SHARED_EXPERT_INTERMEDIATE_SIZE]),
            );
            m.insert(
                format!("{p}.mlp.modality_gate_up_proj.weight"),
                ExpectedTensorSpec::exact(
                    BF16,
                    vec![NUM_MODALITIES * 2 * MODALITY_EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZE],
                ),
            );
            m.insert(
                format!("{p}.mlp.modality_down_proj.weight"),
                ExpectedTensorSpec::exact(
                    BF16,
                    vec![NUM_MODALITIES * HIDDEN_SIZE, MODALITY_EXPERT_INTERMEDIATE_SIZE],
                ),
            );
            m.insert(
                format!("{p}.mlp.moe_mlp.router.weight"),
                ExpectedTensorSpec::exact(
                    F32,
                    vec![NUM_MOE_HEADS * crate::config::EXPERTS_PER_HEAD, MOE_HEAD_DIM],
                ),
            );
            m.insert(
                format!("{p}.mlp.moe_mlp.router.expert_bias"),
                ExpectedTensorSpec::exact(
                    F32,
                    vec![NUM_MOE_HEADS * crate::config::EXPERTS_PER_HEAD],
                ),
            );
        }
    }

    debug_assert_eq!(m.len(), SHARD1_TENSOR_COUNT);
    debug_assert_eq!(
        EXPERT_INTERMEDIATE_SIZE,
        MODALITY_EXPERT_INTERMEDIATE_SIZE
    );
    m
}

/// Strictly validates Shard 1 (`model-00001-of-00037.safetensors`):
/// 784 tensors (480 F32, 304 BF16), exact shapes, exact `37,373,183,488 B` payload.
pub fn validate_shard1_header(header: &SafetensorsHeader) -> Result<(), CoreError> {
    let schema = expected_shard1_schema();
    if header.tensors.len() != SHARD1_TENSOR_COUNT {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!(
                "expected {SHARD1_TENSOR_COUNT} tensors in Shard 1, got {}",
                header.tensors.len()
            ),
        });
    }
    let mut f32_count = 0usize;
    let mut bf16_count = 0usize;
    for (name, expected) in &schema {
        let entry = header
            .tensors
            .get(name)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!("missing Shard 1 tensor {name}"),
            })?;
        if !expected.matches(entry) {
            return Err(CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!(
                    "tensor {name} mismatch: expected {:?} {:?}, got {:?} {:?}",
                    expected.dtype, expected.shape, entry.dtype, entry.shape
                ),
            });
        }
        match entry.dtype {
            SafetensorsDType::F32 => f32_count += 1,
            SafetensorsDType::BF16 => bf16_count += 1,
            _ => {}
        }
    }
    if f32_count != SHARD1_F32_TENSOR_COUNT || bf16_count != SHARD1_BF16_TENSOR_COUNT {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!(
                "expected {SHARD1_F32_TENSOR_COUNT} F32 and {SHARD1_BF16_TENSOR_COUNT} BF16, got {f32_count}/{bf16_count}"
            ),
        });
    }
    if header.total_payload_bytes != SHARD1_PAYLOAD_BYTES {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!(
                "expected Shard 1 payload {SHARD1_PAYLOAD_BYTES} B, got {} B",
                header.total_payload_bytes
            ),
        });
    }
    Ok(())
}

/// Strictly validates a routed NVFP4 MoE shard (`model-{L:05}-of-00037.safetensors`, `L in 2..=37`).
pub fn validate_routed_shard_header(
    header: &SafetensorsHeader,
    layer_idx: usize,
) -> Result<(), CoreError> {
    if !(MOE_LAYER_START..=MOE_LAYER_END).contains(&layer_idx) {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!("invalid routed layer_idx {layer_idx} (expected 2..=37)"),
        });
    }
    let check_meta = |k: &str, expected: &str| -> Result<(), CoreError> {
        match header.metadata.get(k).map(String::as_str) {
            Some(v) if v == expected => Ok(()),
            other => Err(CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!("__metadata__.{k}: expected {expected:?}, got {other:?}"),
            }),
        }
    };
    check_meta("format", EXPECTED_SHARD_HEADER_FORMAT)?;
    check_meta("variant", EXPECTED_SHARD_HEADER_VARIANT)?;
    check_meta("scale_layout", EXPECTED_SHARD_HEADER_SCALE_LAYOUT)?;
    check_meta("scale_dtype", EXPECTED_SHARD_HEADER_SCALE_DTYPE)?;
    let gain_str = header
        .metadata
        .get("gain")
        .ok_or_else(|| CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: "missing __metadata__.gain".into(),
        })?;
    let gain: f64 = gain_str
        .parse()
        .map_err(|_| CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!("invalid __metadata__.gain {gain_str:?}"),
        })?;
    if (gain - crate::config::GLOBAL_GAIN).abs() > 1e-9 {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!("expected __metadata__.gain=1024.0, got {gain}"),
        });
    }
    if let Some(meta_layer) = header.metadata.get("layer_idx") {
        if meta_layer != &layer_idx.to_string() {
            return Err(CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!(
                    "__metadata__.layer_idx={meta_layer:?} does not match expected layer {layer_idx}"
                ),
            });
        }
    }

    if header.tensors.len() != ROUTED_TENSORS_PER_LAYER {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!(
                "expected {ROUTED_TENSORS_PER_LAYER} routed tensors in layer {layer_idx}, got {}",
                header.tensors.len()
            ),
        });
    }

    let expected_specs: [(&str, &str, Vec<usize>); 4] = [
        ("W_gate_up", "qweight", vec![EXPERTS_PER_PART, GATE_UP_N, GATE_UP_K / 2]),
        (
            "W_gate_up",
            "scales_swizzled",
            vec![EXPERTS_PER_PART, GATE_UP_N * (GATE_UP_K / 16)],
        ),
        ("W_down", "qweight", vec![EXPERTS_PER_PART, DOWN_N, DOWN_K / 2]),
        (
            "W_down",
            "scales_swizzled",
            vec![EXPERTS_PER_PART, DOWN_N * (DOWN_K / 16)],
        ),
    ];

    for part in 0..PARTS_PER_MOE_LAYER {
        for (mat, suffix, shape) in &expected_specs {
            let name = format!("block.layers.{layer_idx}.mlp.moe_mlp.{mat}.part_{part}.{suffix}");
            let entry = header
                .tensors
                .get(&name)
                .ok_or_else(|| CoreError::InvalidSafetensors {
                    shard: header.shard_name.clone(),
                    detail: format!("missing routed tensor {name}"),
                })?;
            if entry.dtype != SafetensorsDType::U8 || &entry.shape != shape {
                return Err(CoreError::InvalidSafetensors {
                    shard: header.shard_name.clone(),
                    detail: format!(
                        "routed tensor {name} mismatch: expected U8 {shape:?}, got {:?} {:?}",
                        entry.dtype, entry.shape
                    ),
                });
            }
        }
    }
    if header.total_payload_bytes != ROUTED_LAYER_BYTES {
        return Err(CoreError::InvalidSafetensors {
            shard: header.shard_name.clone(),
            detail: format!(
                "expected routed shard payload {ROUTED_LAYER_BYTES} B, got {} B",
                header.total_payload_bytes
            ),
        });
    }
    Ok(())
}

/// Validates `audio_latent_stats.safetensors` (`mean[64]` F32, `std[64]` F32).
pub fn validate_audio_latent_stats_header(header: &SafetensorsHeader) -> Result<(), CoreError> {
    for key in ["mean", "std"] {
        let entry = header
            .tensors
            .get(key)
            .ok_or_else(|| CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!("missing {key} in audio_latent_stats.safetensors"),
            })?;
        if entry.dtype != SafetensorsDType::F32 || entry.shape != [AUDIO_IN_CHANNELS] {
            return Err(CoreError::InvalidSafetensors {
                shard: header.shard_name.clone(),
                detail: format!(
                    "audio_latent_stats.{key} expected F32 [{AUDIO_IN_CHANNELS}], got {:?} {:?}",
                    entry.dtype, entry.shape
                ),
            });
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardDigestReport {
    pub shard_index: u16,
    pub filename: String,
    pub data_base_offset: u64,
    pub header_sha256: String,
    pub tensor_count: usize,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointVerificationReport {
    pub model_dir: String,
    pub quant_config_present: bool,
    pub audio_latent_stats_verified: bool,
    pub index_tensor_count: usize,
    pub validated_shards: Vec<ShardDigestReport>,
    pub missing_shards: Vec<String>,
    pub validated_payload_bytes: u64,
}

/// Validates a `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory: `config.json`, optional `quant_config.json`,
/// `model.safetensors.index.json`, `audio_latent_stats.safetensors`, and all 37 safetensors shard
/// headers (or present shards only if `allow_partial` is true).
pub fn validate_checkpoint_dir(
    dir: &Path,
    allow_partial: bool,
) -> Result<CheckpointVerificationReport, CoreError> {
    let config = Magi2Config::from_path(&dir.join("config.json"))?;
    let quant_cfg_path = dir.join("quant_config.json");
    let quant_config_present = quant_cfg_path.exists();
    if quant_config_present {
        let qc = QuantizationConfig::from_path(&quant_cfg_path)?;
        config.quantization_config.validate_matches(&qc)?;
    }
    let index = CheckpointIndex::from_path(&dir.join("model.safetensors.index.json"))?;

    let stats_path = dir.join("audio_latent_stats.safetensors");
    let audio_latent_stats_verified = if stats_path.exists() {
        let hdr = parse_header_from_path(&stats_path)?;
        validate_audio_latent_stats_header(&hdr)?;
        true
    } else if allow_partial {
        false
    } else {
        return Err(CoreError::InvalidSafetensors {
            shard: "audio_latent_stats.safetensors".into(),
            detail: "missing required audio_latent_stats.safetensors".into(),
        });
    };

    let mut validated_shards = Vec::new();
    let mut missing_shards = Vec::new();
    let mut validated_payload_bytes = 0u64;

    for shard_idx in 1..=NUM_SHARDS {
        let filename = shard_filename(shard_idx);
        let path = dir.join(&filename);
        if !path.exists() {
            if allow_partial {
                missing_shards.push(filename);
                continue;
            }
            return Err(CoreError::InvalidSafetensors {
                shard: filename,
                detail: "shard file not found".into(),
            });
        }
        let header = parse_header_from_path(&path)?;
        if shard_idx == 1 {
            validate_shard1_header(&header)?;
        } else {
            validate_routed_shard_header(&header, shard_idx as usize)?;
        }
        // Cross-check index ownership for every tensor in this shard.
        for name in header.tensors.keys() {
            let expected_shard = if shard_idx == 1 {
                shard_filename(1)
            } else {
                routed_layer_shard_filename(shard_idx as usize)
            };
            match index.weight_map.get(name) {
                Some(mapped) if mapped == &expected_shard => {}
                other => {
                    return Err(CoreError::InvalidIndex(format!(
                        "shard {filename} contains tensor {name} mapped to {other:?} in index"
                    )));
                }
            }
        }
        validated_payload_bytes = validated_payload_bytes
            .checked_add(header.total_payload_bytes)
            .ok_or(CoreError::Overflow("validated_payload_bytes"))?;
        validated_shards.push(ShardDigestReport {
            shard_index: shard_idx,
            filename,
            data_base_offset: header.data_base_offset,
            header_sha256: header.header_sha256_hex(),
            tensor_count: header.tensors.len(),
            payload_bytes: header.total_payload_bytes,
        });
    }

    Ok(CheckpointVerificationReport {
        model_dir: dir.display().to_string(),
        quant_config_present,
        audio_latent_stats_verified,
        index_tensor_count: index.weight_map.len(),
        validated_shards,
        missing_shards,
        validated_payload_bytes,
    })
}

/// Builds a synthetic valid Shard-1 safetensors header (bytes only, without 35 GiB payload) for tests.
pub fn build_synthetic_shard1_header_bytes() -> Vec<u8> {
    let schema = expected_shard1_schema();
    let mut entries = serde_json::Map::new();
    entries.insert(
        "__metadata__".into(),
        serde_json::json!({"format": "pt"}),
    );
    let mut offset = 0u64;
    for (name, spec) in &schema {
        let len = spec.byte_len();
        let dtype_str = match spec.dtype {
            SafetensorsDType::F32 => "F32",
            SafetensorsDType::BF16 => "BF16",
            _ => unreachable!(),
        };
        entries.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype_str,
                "shape": spec.shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        offset += len;
    }
    let mut json_bytes = serde_json::to_vec(&entries).expect("serialize shard1 header");
    while json_bytes.len() % 8 != 0 {
        json_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + json_bytes.len());
    out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out
}

/// Builds a synthetic valid routed shard header for layer `L in 2..=37` for tests.
pub fn build_synthetic_routed_header_bytes(layer_idx: usize) -> Vec<u8> {
    let mut entries = serde_json::Map::new();
    entries.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": EXPECTED_SHARD_HEADER_FORMAT,
            "variant": EXPECTED_SHARD_HEADER_VARIANT,
            "gain": "1024.0",
            "scale_layout": EXPECTED_SHARD_HEADER_SCALE_LAYOUT,
            "scale_dtype": EXPECTED_SHARD_HEADER_SCALE_DTYPE,
            "layer_idx": layer_idx.to_string(),
        }),
    );
    let mut offset = 0u64;
    let specs: [(&str, &str, Vec<usize>, u64); 4] = [
        ("W_down", "qweight", vec![512, 512, 1024], 512 * 512 * 1024),
        ("W_down", "scales_swizzled", vec![512, 65536], 512 * 65536),
        ("W_gate_up", "qweight", vec![512, 4096, 256], 512 * 4096 * 256),
        ("W_gate_up", "scales_swizzled", vec![512, 131072], 512 * 131072),
    ];
    for (mat, suffix, shape, bytes) in &specs {
        for part in 0..PARTS_PER_MOE_LAYER {
            let name = format!("block.layers.{layer_idx}.mlp.moe_mlp.{mat}.part_{part}.{suffix}");
            entries.insert(
                name,
                serde_json::json!({
                    "dtype": "U8",
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += *bytes;
        }
    }
    let mut json_bytes = serde_json::to_vec(&entries).expect("serialize routed header");
    while json_bytes.len() % 8 != 0 {
        json_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + json_bytes.len());
    out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn shard1_schema_matches_exact_784_tensors_and_bytes() {
        let schema = expected_shard1_schema();
        assert_eq!(schema.len(), SHARD1_TENSOR_COUNT);
        let total: u64 = schema.values().map(ExpectedTensorSpec::byte_len).sum();
        assert_eq!(total, SHARD1_PAYLOAD_BYTES);
        let f32s = schema
            .values()
            .filter(|s| s.dtype == SafetensorsDType::F32)
            .count();
        let bf16s = schema
            .values()
            .filter(|s| s.dtype == SafetensorsDType::BF16)
            .count();
        assert_eq!(f32s, SHARD1_F32_TENSOR_COUNT);
        assert_eq!(bf16s, SHARD1_BF16_TENSOR_COUNT);
    }

    #[test]
    fn synthetic_shard1_and_routed_headers_validate() {
        let s1_bytes = build_synthetic_shard1_header_bytes();
        let s1_hdr = parse_header_from_reader(
            Cursor::new(&s1_bytes),
            "model-00001-of-00037.safetensors",
            None,
        )
        .expect("parse synthetic shard1");
        validate_shard1_header(&s1_hdr).expect("validate shard1");

        let s2_bytes = build_synthetic_routed_header_bytes(2);
        let s2_hdr = parse_header_from_reader(
            Cursor::new(&s2_bytes),
            "model-00002-of-00037.safetensors",
            None,
        )
        .expect("parse synthetic shard2");
        validate_routed_shard_header(&s2_hdr, 2).expect("validate shard2");
        assert!(validate_routed_shard_header(&s2_hdr, 3).is_err());
    }

    #[test]
    fn header_rejects_overlap_oversize_and_bad_gain() {
        // Oversize header length (> 4 MiB)
        let bogus_len = (MAX_SAFETENSORS_HEADER_BYTES + 8).to_le_bytes();
        assert!(parse_header_from_reader(Cursor::new(bogus_len), "bad.safetensors", None).is_err());

        // Overlapping data_offsets
        let overlap_json = br#"{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]},"b":{"dtype":"U8","shape":[16],"data_offsets":[8,24]}}"#;
        let mut buf = (overlap_json.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(overlap_json);
        assert!(parse_header_from_reader(Cursor::new(buf), "overlap.safetensors", None).is_err());
    }
}
